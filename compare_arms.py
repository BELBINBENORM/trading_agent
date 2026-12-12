"""Offline arm comparison: reads logs/ only (no live loop, no network, no orders).

  python compare_arms.py                               # BTCUSD#, all history -> reports/arm_compare.csv
  python compare_arms.py --symbol "BTCUSD#" --since 2026-12-01
  python compare_arms.py --agents gpt-oss-120b,glm-4.7-flash --min-trades 150

Same table as the dashboard "By arm" (arms.build_arm_table): rows = model x arm_id. Rows written before arm_id existed get their
prompt version from the decisions log of the same section_id (and the risk version from their own risk_version, '?' if missing).
"""
import argparse
import csv
import glob
import os

import pandas as pd

import arms
import store

COLUMNS = ("model", "arm_id", "prompt_version", "risk_version", "calls", "valid_pct", "err_timeout", "err_http_429", "err_http_503",
           "err_http_401", "err_keys_exhausted", "err_truncated", "err_parse_error", "trades", "mean_bps", "total_bps", "win_pct",
           "avg_win", "avg_loss", "payoff", "ema_rsi_mean", "random_mean", "edge_ema_rsi", "edge_random", "ci_lo", "ci_hi",
           "long_mean", "long_n", "short_mean", "short_n", "enough")


def find_agents(log_dir, symbol):
    """agent names that have a decisions or trades file for this symbol"""
    pre, names = store.stem(symbol, "") , set()           # 'btcusd#_'
    for kind in ("decisions", "trades"):
        for f in glob.glob(os.path.join(log_dir, f"{pre}*_{kind}.jsonl")):
            name = os.path.basename(f)[len(pre): -len(f"_{kind}.jsonl")]
            if kind == "trades" and name.endswith("_baseline"):
                continue                                   # <agent>_baseline_trades.jsonl is the baseline file
            if name:
                names.add(name)
    return sorted(names)


def _since(rows, key, since):
    if since is None:
        return rows
    keep = []
    for r in rows:
        try:
            if pd.Timestamp(r.get(key)).tz_localize(None) >= since:
                keep.append(r)
        except Exception:
            pass                                           # a row without a usable time cannot be placed in the window
    return keep


def compare(log_dir, symbol, since=None, agents=None, min_trades=arms.ENOUGH_TRADES):
    """-> list of arm rows (all models). since: pandas Timestamp (naive UTC) or None."""
    out = []
    for name in (agents or find_agents(log_dir, symbol)):
        rd = lambda kind: [r for r in store.read_rows(store.path(log_dir, symbol, name, kind)) if not r.get("is_stub")]
        decs, trades, base = rd("decisions"), rd("trades"), rd("baseline_trades")
        sec_pv = arms.section_versions(decs)               # from ALL decisions, so a section that started before --since keeps its version
        out += arms.build_arm_table(name, _since(trades, "exit_ts", since), _since(decs, "ts", since), _since(base, "exit_ts", since),
                                    sec_pv, min_trades=min_trades)
    return out


def flat(r):
    row = {k: r.get(k) for k in COLUMNS if not k.startswith("err_")}
    row.update({f"err_{c}": (r.get("errors") or {}).get(c, 0) for c in arms.ERROR_CLASSES if c != "ok"})
    return {k: row.get(k) for k in COLUMNS}


def write_csv(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow(flat(r))
    return path


def _n(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"


def text_table(rows):
    head = ("model", "arm", "calls", "valid%", "errors", "trades", "mean", "total", "win%", "avgW", "avgL", "payoff", "edgeEMA", "edgeRnd",
            "95% CI", "long", "short", "data")
    lines = [head]
    for r in rows:
        e = ",".join(f"{k}:{v}" for k, v in (r["errors"] or {}).items()) or "-"
        lines.append((r["model"], r["arm_id"], str(r["calls"]), _n(None if r["valid_pct"] is None else r["valid_pct"] * 100, 0), e,
                      str(r["trades"]), _n(r["mean_bps"]), _n(r["total_bps"], 1), _n(None if r["win_pct"] is None else r["win_pct"] * 100, 0),
                      _n(r["avg_win"], 1), _n(r["avg_loss"], 1), _n(r["payoff"]), _n(r["edge_ema_rsi"]), _n(r["edge_random"]),
                      "-" if r["ci_lo"] is None else f"[{r['ci_lo']:.1f},{r['ci_hi']:.1f}]",
                      f"{_n(r['long_mean'], 1)} ({r['long_n']})", f"{_n(r['short_mean'], 1)} ({r['short_n']})",
                      "ENOUGH" if r["enough"] else f"{r['trades']}/{arms.ENOUGH_TRADES}"))
    w = [max(len(x[i]) for x in lines) for i in range(len(head))]
    return "\n".join("  ".join(c.ljust(w[i]) for i, c in enumerate(x)) for x in lines)


def main(argv=None):
    from config import CFG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default=CFG.symbol)
    ap.add_argument("--since", help="only rows from this date / time on (UTC), e.g. 2026-12-01 or 2026-12-01T08:00")
    ap.add_argument("--agents", help="comma-separated agent names (default: every agent with a log file for the symbol)")
    ap.add_argument("--log-dir", default=CFG.log_dir)
    ap.add_argument("--out", default=os.path.join(CFG.report_dir, "arm_compare.csv"))
    ap.add_argument("--min-trades", type=int, default=arms.ENOUGH_TRADES, help="trades an arm needs to count as 'enough data'")
    a = ap.parse_args(argv)
    since = None
    if a.since:
        since = pd.Timestamp(a.since)
        since = since.tz_convert("UTC").tz_localize(None) if since.tzinfo else since
    rows = compare(a.log_dir, a.symbol, since, [x.strip() for x in a.agents.split(",")] if a.agents else None, a.min_trades)
    if not rows:
        print(f"no rows for {a.symbol} in {a.log_dir}" + (f" since {a.since}" if a.since else ""))
    else:
        print(text_table(rows))
    print(f"\nwritten: {write_csv(rows, a.out)}")
    return rows


if __name__ == "__main__":
    main()
