"""Arm bookkeeping: one ARM = prompt version x risk (gate) version of one model.

Used by run_shadow.py (logging), dashboard.py (By arm table) and compare_arms.py (offline). Nothing here touches orders or
books, and every logging helper swallows its own errors: a logging failure must never stop the live loop.
"""
import os
import subprocess
import time

import numpy as np
import pandas as pd

import gates
import store

ERROR_CLASSES = ("ok", "timeout", "http_429", "http_503", "http_401", "keys_exhausted", "truncated", "parse_error")
BASELINES_SHOWN = ("ema_rsi", "random")
ENOUGH_TRADES = 150
MIXED_WINDOW = 150


# ---------------------------------------------------------------- ids and snapshots
def arm_id(prompt_version, risk_version) -> str:
    return f"{prompt_version}|{risk_version}"


def risk_values(cfg) -> dict:
    """snapshot of every gate value (gates.KEYS) of this config"""
    return {k: getattr(cfg, k, None) for k in gates.KEYS}


def git_commit(root=None):
    """short commit hash of the code folder, or None (no git, no repo, git not installed)"""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root or os.path.dirname(os.path.abspath(__file__)),
                             capture_output=True, text=True, timeout=3)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None


def error_class(llm_error=None, parse_error=None) -> str:
    """One of ERROR_CLASSES from the llm_error / parse_error text of a call (a failed request puts the same text in both).
    Auth / credit problems (401, 402, 403, missing key) -> http_401; any other 5xx or a connection exception -> http_503;
    empty answers and everything else that is not usable JSON -> parse_error."""
    e, p = str(llm_error or "").lower(), str(parse_error or "").lower()
    if not e and not p:
        return "ok"
    t = f"{e} {p}"
    if "truncated" in t or "finish_reason=length" in t or "cut off" in t:
        return "truncated"
    if "keys_exhausted" in t:
        return "keys_exhausted"
    if "http_429" in t:
        return "http_429"
    if any(x in t for x in ("http_401", "http_402", "http_403", "missing_api_key")):
        return "http_401"
    if "timeout" in t or "timed out" in t:
        return "timeout"
    if "http_5" in t or "exc_" in t:
        return "http_503"
    return "parse_error"


# ---------------------------------------------------------------- arms.jsonl (append-only)
def arms_path(log_dir) -> str:
    return os.path.join(log_dir, "arms.jsonl")


def log_arm(log_dir, row) -> bool:
    """append one row to logs/arms.jsonl; never raises"""
    try:
        store.append(arms_path(log_dir), row.get("section_id"), row.get("symbol"), row.get("agent"), row)
        return True
    except Exception as e:
        print(f"[arms] could not write arms.jsonl: {type(e).__name__}: {e}", flush=True)
        return False


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())


# ---------------------------------------------------------------- deriving the arm of old rows
def section_versions(decision_rows) -> dict:
    """section_id -> prompt version, from the decisions log (the first non-empty prompt_version of the section)"""
    out = {}
    for r in decision_rows:
        v = r.get("prompt_version")
        if v and str(r.get("section_id", "")) not in out:
            out[str(r.get("section_id", ""))] = str(v)
    return out


def row_arm(r, sec_pv=None) -> str:
    """arm of any log row: its own arm_id, else prompt_version (own, else from its section's decisions) | risk_version ('?' = unknown)"""
    if r.get("arm_id"):
        return str(r["arm_id"])
    pv = r.get("prompt_version") or (sec_pv or {}).get(str(r.get("section_id", "")), "") or "?"
    return arm_id(pv, r.get("risk_version") or "?")


def _split_arm(a):
    pv, _, rv = str(a).partition("|")
    return pv, rv


# ---------------------------------------------------------------- mixed-arm warning
def mixed_arms(trade_rows, current_arm, sec_pv=None, n=MIXED_WINDOW):
    """-> (counts of arms among the last n closed trades, mixed?). Mixed = those trades or the arm that is active now are not one arm."""
    rows = [r for r in trade_rows if r.get("net_bps") is not None and not r.get("is_stub")]
    rows.sort(key=lambda r: str(r.get("exit_ts")))
    counts = {}
    for r in rows[-n:]:
        a = row_arm(r, sec_pv)
        counts[a] = counts.get(a, 0) + 1
    return counts, len(set(counts) | {current_arm}) > 1


def mixed_arm_warning(agent, symbol, trade_rows, current_arm, sec_pv=None, n=MIXED_WINDOW):
    counts, mixed = mixed_arms(trade_rows, current_arm, sec_pv, n)
    if not mixed:
        return None
    parts = ", ".join(f"{a}: {c}" for a, c in sorted(counts.items(), key=lambda x: -x[1]))
    return (f"[{agent}/{symbol}] WARNING mixed arms: the last {sum(counts.values())} trades (window {n}) ran under [{parts}] "
            f"and the active arm is {current_arm}. A clean {n}-trade baseline needs ONE arm; the By arm table keeps them apart.")


# ---------------------------------------------------------------- statistics per arm
def _num(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def _mean(v):
    return float(np.mean(v)) if len(v) else None


def ci95(trades, n_boot=2000, seed=0):
    """(mean, lo, hi) of net bps with a day-block bootstrap (whole days resampled). lo / hi are None with fewer than 2 days."""
    byday = {}
    for t in trades:
        v = _num(t.get("net_bps"))
        if v is None:
            continue
        try:
            d = pd.Timestamp(t.get("entry_ts")).date()
        except Exception:
            d = None
        byday.setdefault(d, []).append(v)
    if not byday:
        return None, None, None
    days = list(byday.values())
    allv = np.concatenate([np.asarray(d, dtype=float) for d in days])
    if len(days) < 2:
        return float(allv.mean()), None, None
    rng = np.random.default_rng(seed)
    sums = np.array([sum(d) for d in days], dtype=float)
    cnts = np.array([len(d) for d in days], dtype=float)
    pick = rng.integers(0, len(days), (n_boot, len(days)))
    means = sums[pick].sum(1) / cnts[pick].sum(1)
    return float(allv.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def decision_error_class(r) -> str:
    if r.get("error_class") in ERROR_CLASSES:
        return r["error_class"]
    if r.get("valid_json", True) and not r.get("llm_error"):
        return "ok"
    ec = error_class(r.get("llm_error"), r.get("parse_error"))
    return "parse_error" if ec == "ok" else ec       # invalid answer without any error text


def build_arm_table(model, trades, decisions, baselines, sec_pv=None, min_trades=ENOUGH_TRADES, n_boot=2000):
    """One row per arm of ONE model.
    trades / decisions: log rows (dicts) of that model; baselines: baseline rows (dicts with 'strategy').
    Win = net > 0, loss = net <= 0; payoff = avg win / |avg loss|. Mean, win %, CI use ALL closed trades of the arm (CI: day-block bootstrap
    on entry day). Baseline edge = arm mean - mean of that baseline's trades: baseline rows that carry the same arm_id, or - for old rows
    without arm_id - the baseline rows of the same section(s)."""
    if sec_pv is None:
        sec_pv = section_versions(decisions)
    g = {}
    new = lambda: {"trades": [], "decs": [], "sections": set()}
    for r in decisions:
        a = g.setdefault(row_arm(r, sec_pv), new())
        a["decs"].append(r)
        a["sections"].add(str(r.get("section_id", "")))
    for t in trades:
        if _num(t.get("net_bps")) is None:
            continue
        a = g.setdefault(row_arm(t, sec_pv), new())
        a["trades"].append(t)
        a["sections"].add(str(t.get("section_id", "")))
    base = {k: [] for k in BASELINES_SHOWN}
    for b in baselines:
        if b.get("strategy") in base and _num(b.get("net_bps")) is not None:
            base[b["strategy"]].append(b)
    out = []
    for aid, a in g.items():
        pv, rv = _split_arm(aid)
        tr = a["trades"]
        net = [float(t["net_bps"]) for t in tr]
        wins, losses = [x for x in net if x > 0], [x for x in net if x <= 0]
        avg_win, avg_loss = _mean(wins), _mean(losses)
        mean, lo, hi = ci95(tr, n_boot=n_boot) if tr else (None, None, None)
        errs = {}
        valid = 0
        for d in a["decs"]:
            c = decision_error_class(d)
            valid += c == "ok"
            if c != "ok":
                errs[c] = errs.get(c, 0) + 1
        bm = {}
        for k, rows in base.items():
            sel = [float(b["net_bps"]) for b in rows
                   if (str(b["arm_id"]) == aid if b.get("arm_id") else str(b.get("section_id", "")) in a["sections"])]
            bm[k] = _mean(sel)
        side = lambda s: [float(t["net_bps"]) for t in tr if t.get("side") == s]
        longs, shorts = side("long"), side("short")
        out.append({"model": model, "arm_id": aid, "prompt_version": pv, "risk_version": rv,
                    "calls": len(a["decs"]), "valid_pct": (valid / len(a["decs"])) if a["decs"] else None, "errors": errs,
                    "trades": len(tr), "mean_bps": mean, "total_bps": float(sum(net)) if net else 0.0,
                    "win_pct": (len(wins) / len(net)) if net else None, "avg_win": avg_win, "avg_loss": avg_loss,
                    "payoff": (avg_win / abs(avg_loss)) if avg_win is not None and avg_loss not in (None, 0) else None,
                    "ema_rsi_mean": bm["ema_rsi"], "random_mean": bm["random"],
                    "edge_ema_rsi": (mean - bm["ema_rsi"]) if mean is not None and bm["ema_rsi"] is not None else None,
                    "edge_random": (mean - bm["random"]) if mean is not None and bm["random"] is not None else None,
                    "ci_lo": lo, "ci_hi": hi,
                    "long_mean": _mean(longs), "long_n": len(longs), "short_mean": _mean(shorts), "short_n": len(shorts),
                    "enough": len(tr) >= min_trades})
    out.sort(key=lambda r: (r["model"], -r["trades"], r["arm_id"]))
    return out
