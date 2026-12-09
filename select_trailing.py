"""Offline choice of a trailing rule. NEVER imported by the live path: it only reads logs and writes a report.

    python select_trailing.py --since 2026-12-09            # BTCUSD#, every agent pooled
    python select_trailing.py --since 2026-12-09 --symbol "BTCUSD#" --min-days 6 --min-pairs 300

PRE-REGISTERED RULES (change them only before looking at results, and write the change down):
  1. Compared: the five shadow variants in config.trail_variants against the REAL book (the agent's fixed stop), trade by
     trade on the SAME decisions: diff = variant net bps - real net bps (net of cost, same entry).
  2. Split by whole DAYS: the first half of the days chooses, the second half confirms. Nothing is chosen on the second half.
  3. Not enough data (fewer than --min-days days or --min-pairs paired trades): no decision, keep fixed stops.
  4. GLOBAL (all agents pooled): winner = the variant with the best mean diff in the first half, only if that is > 0.
     ACCEPT it only if its mean diff is at least --min-gain bps in BOTH halves. Otherwise: keep fixed stops.
  5. PER AGENT: an agent gets its own variant only if it has at least --min-agent-half pairs in each half, its own best
     first-half variant differs from the global setting, beats fixed stops by --min-gain in both halves, and beats the global
     setting for that agent in both halves. Otherwise the agent uses the global setting.
  6. Pooled agents trade the same market, so the interval is a day-block bootstrap on the confirm half (information only).
Shadow trailing is bar-based: it cannot see the order of moves inside a bar. An ACCEPT is a candidate for demo fills, not a result.
"""
import argparse
import glob
import json
import math
import os

import numpy as np
import pandas as pd

import store
from config import CFG
from report import day_block_bootstrap

VARIANT_KEYS = tuple(k for k, *_ in CFG.trail_variants)
INFO_KEYS = tuple(f"agent_stop{int(b)}" for b in CFG.variant_stops_bps)      # fixed wider stops: shown, never chosen


def _agent_files(log_dir, symbol):
    pre = store.safe(symbol.lower()) + "_"
    out = {}
    for f in glob.glob(os.path.join(log_dir, pre + "*_trades.jsonl")):
        name = os.path.basename(f)
        if name.endswith("_baseline_trades.jsonl"):
            continue
        out[name[len(pre):-len("_trades.jsonl")]] = f
    return out


def load_pairs(log_dir, symbol, since=None):
    """[{agent, day, key, diff}] one row per (real trade, variant). diff = variant net - real net, in bps."""
    pairs = []
    for agent, f in _agent_files(log_dir, symbol).items():
        real = {(r.get("section_id"), r["id"]): r for r in store.read_rows(f) if r.get("net_bps") is not None}
        base = store.path(log_dir, symbol, agent, "baseline_trades")
        for r in store.read_rows(base):
            k = r.get("strategy")
            if k not in VARIANT_KEYS + INFO_KEYS or r.get("net_bps") is None:
                continue
            rt = real.get((r.get("section_id"), str(r["id"])[: -len(k) - 1]))
            if rt is None:
                continue
            ts = pd.Timestamp(rt["entry_ts"])
            if since is not None:
                lim = pd.Timestamp(since)
                lim = lim.tz_localize(ts.tzinfo) if ts.tzinfo is not None and lim.tzinfo is None else lim
                if ts < lim:
                    continue
            pairs.append({"agent": agent, "ts": ts, "day": ts.date(), "key": k, "diff": float(r["net_bps"]) - float(rt["net_bps"])})
    return pairs


def _mean(xs):
    return float(np.mean(xs)) if len(xs) else float("nan")


def _split_days(pairs):
    days = sorted({p["day"] for p in pairs})
    cut = math.ceil(len(days) / 2)
    return set(days[:cut]), set(days[cut:])


def _half_means(rows, tune, conf):
    return (_mean([p["diff"] for p in rows if p["day"] in tune]), _mean([p["diff"] for p in rows if p["day"] in conf]),
            sum(p["day"] in tune for p in rows), sum(p["day"] in conf for p in rows))


def select(pairs, min_days=6, min_pairs=300, min_gain=1.0, min_agent_half=40):
    """Returns the decision dict (see the module docstring for the rules)."""
    rules = {"min_days": min_days, "min_pairs": min_pairs, "min_gain_bps": min_gain, "min_agent_half": min_agent_half}
    cand = [p for p in pairs if p["key"] in VARIANT_KEYS]
    days = sorted({p["day"] for p in cand})
    n_trades = len({(p["agent"], p["ts"]) for p in cand})
    out = {"rules": rules, "days": len(days), "paired_trades": n_trades, "global": None, "per_agent": {}, "table": {}}
    if len(days) < min_days or n_trades < min_pairs:
        out["decision"] = (f"NO DECISION: {len(days)} days / {n_trades} paired trades, need {min_days} days and {min_pairs}. "
                           "Keep fixed stops and keep collecting.")
        return out
    tune, conf = _split_days(cand)
    out["tune_days"], out["confirm_days"] = sorted(map(str, tune)), sorted(map(str, conf))
    for k in VARIANT_KEYS + INFO_KEYS:
        rows = [p for p in pairs if p["key"] == k]
        t, c, nt, nc = _half_means(rows, tune, conf)
        lo = day_block_bootstrap([{"entry_ts": p["ts"], "net_bps": p["diff"]} for p in rows if p["day"] in conf])[1] if nc else float("nan")
        out["table"][k] = {"tune_mean_diff": t, "confirm_mean_diff": c, "n_tune": nt, "n_confirm": nc,
                           "confirm_lo95": lo, "candidate": k in VARIANT_KEYS}
    best = max(VARIANT_KEYS, key=lambda k: (out["table"][k]["tune_mean_diff"] if out["table"][k]["n_tune"] else -1e9))
    bt = out["table"][best]
    if bt["tune_mean_diff"] >= min_gain and bt["confirm_mean_diff"] >= min_gain:
        out["global"] = best
        out["decision"] = f"ACCEPT global candidate {best} (beats fixed stops by >= {min_gain} bps in both halves). Confirm on demo fills before live."
    else:
        out["decision"] = (f"REJECT: best first-half variant {best} (tune {bt['tune_mean_diff']:+.2f}, confirm {bt['confirm_mean_diff']:+.2f} bps) "
                           f"does not beat fixed stops by {min_gain} bps in both halves. Keep fixed stops.")
    for agent in sorted({p["agent"] for p in cand}):
        arows = [p for p in cand if p["agent"] == agent]
        per = {}
        for k in VARIANT_KEYS:
            t, c, nt, nc = _half_means([p for p in arows if p["key"] == k], tune, conf)
            per[k] = (t, c, nt, nc)
        if min(per[VARIANT_KEYS[0]][2], per[VARIANT_KEYS[0]][3]) < min_agent_half:
            out["per_agent"][agent] = {"setting": out["global"], "why": "too few trades for its own setting; uses global"}
            continue
        a_best = max(VARIANT_KEYS, key=lambda k: per[k][0] if per[k][2] else -1e9)
        g = out["global"]
        gt, gc = (per[g][0], per[g][1]) if g else (0.0, 0.0)
        at, ac = per[a_best][0], per[a_best][1]
        ok = (a_best != g and at >= min_gain and ac >= min_gain and at > gt and ac > gc)
        out["per_agent"][agent] = ({"setting": a_best, "why": f"own best: tune {at:+.2f}, confirm {ac:+.2f} vs global {gt:+.2f}/{gc:+.2f}"} if ok
                                   else {"setting": g, "why": "no consistent gain over the global setting; uses global"})
    return out


def render(res):
    lines = [f"Trailing selection: {res['days']} days, {res['paired_trades']} paired trades", res["decision"], ""]
    if res["table"]:
        lines.append(f"{'variant':14s} {'tune diff':>10s} {'confirm diff':>13s} {'n tune':>7s} {'n conf':>7s} {'confirm lo95':>13s}")
        for k, v in res["table"].items():
            lines.append(f"{k:14s} {v['tune_mean_diff']:+10.2f} {v['confirm_mean_diff']:+13.2f} {v['n_tune']:7d} {v['n_confirm']:7d} "
                         f"{v['confirm_lo95']:+13.2f}" + ("" if v["candidate"] else "   (info only)"))
        lines += ["", "per agent:"] + [f"  {a}: {d['setting'] or 'fixed stop'}  ({d['why']})" for a, d in res["per_agent"].items()]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--symbol", default=CFG.symbol)
    ap.add_argument("--since", default=None, help="ignore trades before this date (use the day the p4.5 prompt went live)")
    ap.add_argument("--log-dir", default=CFG.log_dir)
    ap.add_argument("--report-dir", default=CFG.report_dir)
    ap.add_argument("--min-days", type=int, default=6)
    ap.add_argument("--min-pairs", type=int, default=300)
    ap.add_argument("--min-gain", type=float, default=1.0)
    ap.add_argument("--min-agent-half", type=int, default=40)
    a = ap.parse_args(argv)
    res = select(load_pairs(a.log_dir, a.symbol, a.since), a.min_days, a.min_pairs, a.min_gain, a.min_agent_half)
    print(render(res))
    os.makedirs(a.report_dir, exist_ok=True)
    path = os.path.join(a.report_dir, f"{store.safe(a.symbol.lower())}_trailing_selection.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    print(f"\nwritten: {path}")
    return res


if __name__ == "__main__":
    main()
