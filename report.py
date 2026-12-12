"""Per-run statistics: non-overlapping trades, day-block bootstrap, t-stat, drawdown."""
import json
import os
import numpy as np
import pandas as pd

import store
from config import CFG


def non_overlapping(trades):
    out, last_exit = [], None
    for t in sorted(trades, key=lambda x: x["entry_ts"]):
        if last_exit is None or t["entry_ts"] >= last_exit:
            out.append(t)
            last_exit = t["exit_ts"]
    return out


def day_block_bootstrap(trades, n_boot=2000, seed=0):
    """Resample whole days with replacement; return (mean, lo95, hi95)."""
    if not trades:
        return (float("nan"),) * 3
    byday = {}
    for t in trades:
        byday.setdefault(t["entry_ts"].date(), []).append(t["net_bps"])
    days = list(byday.values())
    rng = np.random.default_rng(seed)
    sums = np.array([sum(d) for d in days], dtype=float)
    cnts = np.array([len(d) for d in days], dtype=float)
    pick = rng.integers(0, len(days), (n_boot, len(days)))       # all resamples at once (was a 2000-step python loop)
    means = sums[pick].sum(1) / cnts[pick].sum(1)
    allv = np.concatenate(days)
    return float(allv.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def trade_stats(trades):
    nov = non_overlapping(trades)
    v = np.array([t["net_bps"] for t in nov])
    mean, lo, hi = day_block_bootstrap(nov)
    tstat = float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))) if len(v) > 2 and v.std(ddof=1) > 0 else float("nan")
    ordered = sorted(trades, key=lambda x: x["exit_ts"])
    cum = np.cumsum([t["net_bps"] for t in ordered]) if ordered else np.array([0.0])
    dd = float((np.maximum.accumulate(cum) - cum).max())
    byday = {}
    for t in trades:
        byday[t["exit_ts"].date()] = byday.get(t["exit_ts"].date(), 0) + t["net_bps"]
    gross = [t["gross_bps"] for t in nov if t.get("gross_bps") is not None]
    return {"n_trades_all": len(trades), "n_trades_nonoverlap": len(nov),
            "mean_gross_bps": float(np.mean(gross)) if gross else float("nan"),
            "mean_net_bps": mean, "ci95_lo": lo, "ci95_hi": hi, "t_stat": tstat,
            "win_rate": float((v > 0).mean()) if len(v) else float("nan"),
            "worst_day_bps": float(min(byday.values())) if byday else 0.0,
            "max_drawdown_bps": dd}


def build_report(run_id, agent_trades, baseline_trades, decisions, meta, cfg, variant_trades=None):
    ag = trade_stats(agent_trades)
    bl = {"always_wait": {"n_trades_all": 0, "n_trades_nonoverlap": 0, "mean_net_bps": 0.0}}
    for k, tr in baseline_trades.items():
        bl[k] = trade_stats(tr)
    n = len(decisions)
    lat = [d["latency_s"] for d in decisions if d.get("latency_s") is not None]
    agent_mean = ag["mean_net_bps"]
    beats = {k: (agent_mean > v["mean_net_bps"]) if ag["n_trades_nonoverlap"] else False for k, v in bl.items()}
    rep = {"run_id": run_id, "model_id": meta["model_id"], "prompt_version": meta["prompt_version"],
           "decisions": n,
           "wait_rate": sum(d["action"] == "wait" for d in decisions) / n if n else None,
           "json_validity": sum(d["valid_json"] for d in decisions) / n if n else None,
           "mean_latency_s": float(np.mean(lat)) if lat else None,
           "p95_latency_s": float(np.percentile(lat, 95)) if lat else None,
           "risk_rejections": {}, "agent": ag, "baselines": bl, "beats_baseline_point_est": beats,
           "ci_excludes_zero": bool(ag["ci95_lo"] > 0) if ag["n_trades_nonoverlap"] else False,
           "round_trip_cost_bps": cfg.round_trip_cost_bps}
    for d in decisions:
        if d.get("gate_reason") not in (None, "ok"):
            rep["risk_rejections"][d["gate_reason"]] = rep["risk_rejections"].get(d["gate_reason"], 0) + 1
    # same agent decisions with fixed wider stops: informational only, never part of the verdict
    rep["agent_stop_variants"] = {k: trade_stats(tr) for k, tr in (variant_trades or {}).items()}
    rep["verdict"] = _verdict(rep)
    return rep


def _verdict(r):
    n = r["agent"]["n_trades_nonoverlap"]
    if n < 30:
        return f"INSUFFICIENT DATA ({n} non-overlapping trades). Pipeline check only; not evidence."
    need = CFG.min_trades_for_verdict
    if n < need:
        return f"UNDERPOWERED ({n} non-overlapping trades, need {need}). Not evidence of an edge or of no edge."
    if all(r["beats_baseline_point_est"].values()) and r["ci_excludes_zero"]:
        return "PROMISING: beats all baselines on point estimate and CI excludes 0. Extend run; do not go live."
    return "NOT PASSING: does not clear the pass bar. Per the kill rule, stop before paying for an API key if this holds after the shadow phase."


def _f(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


def write_report(rep, report_dir, symbol=None, agent=None, section_id=None):
    """section_id given: ONE report file per symbol+agent (a row per run, replaced when the run reports again)
    plus the latest readable .md. Otherwise the old one-file-per-run naming."""
    os.makedirs(report_dir, exist_ok=True)
    single = section_id is not None
    if single:
        jp = store.path(report_dir, symbol, agent, "report")
        store.upsert(jp, section_id, {"symbol": symbol, "agent": agent, **rep})
    else:
        jp = os.path.join(report_dir, f"{rep['run_id']}.json")
        json.dump(rep, open(jp, "w"), indent=2, default=str)
    a = rep["agent"]
    lines = [f"# Shadow run {rep['run_id']}", "",
             f"Model `{rep['model_id']}` · prompt `{rep['prompt_version']}` · cost assumption {rep['round_trip_cost_bps']} bps RT", "",
             f"**Verdict:** {rep['verdict']}", "",
             f"- Decisions: {rep['decisions']} · wait rate {_f(rep['wait_rate'])} · JSON validity {_f(rep['json_validity'])}",
             f"- Latency mean/p95 (s): {_f(rep['mean_latency_s'])} / {_f(rep['p95_latency_s'])}",
             f"- Risk-gate rejections: {rep['risk_rejections']}", "",
             "| Strategy | Trades (non-overlap) | Mean net bps | 95% day-block CI | t-stat |", "|---|---|---|---|---|",
             f"| Agent | {a['n_trades_nonoverlap']} | {_f(a['mean_net_bps'])} | [{_f(a['ci95_lo'])}, {_f(a['ci95_hi'])}] | {_f(a['t_stat'])} |"]
    for k, v in rep["baselines"].items():
        lines.append(f"| {k} | {v['n_trades_nonoverlap']} | {_f(v['mean_net_bps'])} | "
                     f"[{_f(v.get('ci95_lo'))}, {_f(v.get('ci95_hi'))}] | {_f(v.get('t_stat'))} |")
    if rep.get("agent_stop_variants"):
        lines += ["", "**Same agent decisions, different stops** (shadow-only comparison; not part of the verdict)", "",
                  "| Variant | Trades (non-overlap) | Mean net bps | 95% day-block CI | t-stat | Win rate |", "|---|---|---|---|---|---|",
                  f"| agent as traded (stop 20-60) | {a['n_trades_nonoverlap']} | {_f(a['mean_net_bps'])} | [{_f(a['ci95_lo'])}, {_f(a['ci95_hi'])}] | {_f(a['t_stat'])} | {_f(a['win_rate'])} |"]
        for k, v in rep["agent_stop_variants"].items():
            lines.append(f"| {k} | {v['n_trades_nonoverlap']} | {_f(v['mean_net_bps'])} | "
                         f"[{_f(v.get('ci95_lo'))}, {_f(v.get('ci95_hi'))}] | {_f(v.get('t_stat'))} | {_f(v.get('win_rate'))} |")
    lines += ["", f"Gross edge {_f(a.get('mean_gross_bps'))} bps per trade vs cost assumption {rep['round_trip_cost_bps']} bps (net {_f(a['mean_net_bps'])})."]
    lines += ["", f"Worst day {_f(a['worst_day_bps'])} bps · max drawdown {_f(a['max_drawdown_bps'])} bps · win rate {_f(a['win_rate'])}",
              "", "_Demo/shadow only. Not financial advice. Small samples cannot show a 2–3 bps edge (SE ≈ 4 bps at 150 trades)._"]
    mp = store.path(report_dir, symbol, agent, "report", "md") if single else os.path.join(report_dir, f"{rep['run_id']}.md")
    with open(mp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return jp, mp
