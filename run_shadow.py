"""Shadow runner: agent decides, nothing is ordered. Replay (csv/synthetic) or live MT5 polling.

  python run_shadow.py --source synthetic --days 5
  python run_shadow.py --source csv --csv bars.csv
  python run_shadow.py --source mt5 --live        # Windows + MetaTrader5, polls for new closed bars
"""
import argparse
import os
import time
from dataclasses import replace

import numpy as np
import pandas as pd

import baselines as bl
import shadow_scorer as sc
from agent import decide
from config import CFG, PROMPT_VERSION
from context import build_context
from data import mt5_feed
from journal import Journal
from llm_client import make_client
from report import build_report, write_report
from risk import DailyState, gate
from triggers import TriggerEngine

WARMUP = 1500


class Book:
    """Open positions + closed trades for one strategy."""
    def __init__(self):
        self.open, self.trades = [], []

    def advance(self, ts, bar):
        still = []
        for p in self.open:
            t = sc.advance(p, ts, bar)
            if t:
                self.trades.append(t)
                yield t
            else:
                still.append(p)
        self.open = still


class ShadowRunner:
    def __init__(self, cfg=CFG, run_id=None, client=None, executor=None):
        assert cfg.shadow_only, "Phase 1 is shadow only"
        self.cfg = cfg
        self.run_id = run_id or time.strftime("%Y%m%d_%H%M%S")
        self.client = client or make_client(cfg)
        self.executor = executor     # DemoExecutor or None (shadow only)
        os.makedirs(cfg.state_dir, exist_ok=True)
        self.state = DailyState(cfg, os.path.join(cfg.state_dir, f"{self.run_id}_daily.json"))
        self.journal = Journal(self.run_id, cfg)
        self.trig = TriggerEngine(cfg)
        self.agent_book = Book()
        self.base_books = {k: Book() for k in bl.BASELINES}
        self.variant_stops = {f"agent_stop{int(b)}": b for b in cfg.variant_stops_bps}
        self.variant_books = {k: Book() for k in self.variant_stops}   # same decisions, wider fixed stops
        self.rng = np.random.default_rng(cfg.shadow_seed)
        self.decisions, self.pid, self.meta = [], 0, {"model_id": cfg.model_id, "prompt_version": PROMPT_VERSION}

    def step(self, df, i):
        """Process closed bar i: settle positions on it, then maybe wake the agent."""
        ts, bar = df.index[i], df.iloc[i]
        # 1) settle positions using this bar (fills pending entries at its open)
        for t in self.agent_book.advance(ts, bar):
            self.state.record_trade(t["net_bps"], ts)
            self.journal.log_trade(t)
            if self.executor:
                self.executor.settle(t["id"], t["exit_reason"])
        for k, b in self.base_books.items():
            for t in b.advance(ts, bar):
                self.journal.log_baseline(k, t)
        for k, b in self.variant_books.items():
            for t in b.advance(ts, bar):
                self.journal.log_baseline(k, t)
        # 2) decisions as of this bar's close
        ctx = build_context(df, i, self.agent_book.open, self.cfg)
        names = self.trig.check(df, i, ctx, self.agent_book.open)
        if not names:
            return
        for p in self.agent_book.open:   # live positions get fresh marks for the prompt
            if p["entry_px"] is not None:
                sc.mark(p, ctx["price"], ts)
        d, meta = decide(self.client, ctx, self.agent_book.open, self.journal.recent(20), names)
        self.meta.update({k: meta[k] for k in ("model_id", "prompt_version")})
        approved, reason, d2, sb = gate(d, ctx, self.agent_book.open, self.state, ts, self.cfg)
        if approved and d2.action in ("long", "short"):
            self.pid += 1
            pos = sc.new_position(f"P{self.pid}", d2.action, ctx["price"], sb, d2.horizon_min,
                                  d2.thesis, names[0], ts, self.cfg)
            self.agent_book.open.append(pos)
            for k, vb in self.variant_books.items():     # shadow-only mirror with a wider stop
                vb.open.append(sc.new_position(f"{pos['id']}_{k}", d2.action, ctx["price"], self.variant_stops[k],
                                               d2.horizon_min, d2.thesis, names[0], ts, self.cfg))
            if self.executor:
                self.executor.open(pos["id"], d2.action, sb)
        elif approved and d2.action == "close":
            for p in self.agent_book.open:
                if p["id"] == d2.position_id:
                    p["close_requested"] = True
                    for k, vb in self.variant_books.items():
                        for vp in vb.open:
                            if vp["id"] == f"{p['id']}_{k}":
                                vp["close_requested"] = True
                    if self.executor:
                        self.executor.settle(p["id"], "agent_close")
        for n in names:
            if n.startswith("review_"):
                for p in self.agent_book.open:
                    if n == f"review_{p['id']}":
                        p["reviewed"] = True
        self.journal.log_decision({"ts": ts, "triggers": names, "action": d.action, "valid_json": d.valid_json,
                                   "confidence": d.confidence, "thesis": d.thesis, "gate_approved": approved,
                                   "gate_reason": reason, "parse_error": d.error, **meta,
                                   "summary_stretch_bps": ctx["stretch_bps_ema100"], "spread_bps": ctx["spread_bps"]})
        self.decisions.append({"action": d.action, "valid_json": d.valid_json, "latency_s": meta["latency_s"],
                               "gate_reason": reason if d.action in ("long", "short") else None})
        # 3) baselines on the same trigger event
        for k, fn in bl.BASELINES.items():
            side = fn(ctx, self.rng)
            b = self.base_books[k]
            if side is None or ctx["spread_bps"] > self.cfg.max_spread_bps:
                continue
            if len(b.open) >= self.cfg.max_open_positions or any(p["side"] != side for p in b.open):
                continue
            self.pid += 1
            b.open.append(sc.new_position(f"B{self.pid}", side, ctx["price"], bl.BASELINE_STOP_BPS,
                                          bl.BASELINE_HORIZON_MIN, k, names[0], ts, self.cfg))

    def finish(self):
        rep = build_report(self.run_id, self.agent_book.trades,
                           {k: b.trades for k, b in self.base_books.items() if k != "always_wait"},
                           self.decisions, self.meta, self.cfg,
                           variant_trades={k: b.trades for k, b in self.variant_books.items()})
        return rep, write_report(rep, self.cfg.report_dir)


def load(args):
    if args.source == "synthetic":
        return mt5_feed.synthetic(days=args.days, seed=args.seed)
    if args.source == "csv":
        return mt5_feed.from_csv(args.csv)
    return mt5_feed.from_mt5(WARMUP + 200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "csv", "mt5"], default="synthetic")
    ap.add_argument("--csv"); ap.add_argument("--days", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--live", action="store_true", help="poll MT5 for new closed bars until Ctrl-C")
    ap.add_argument("--provider"); ap.add_argument("--model")
    ap.add_argument("--hedge", action="store_true", help="allow long and short open at the same time")
    ap.add_argument("--execute-demo", action="store_true",
                    help="also send real orders to the MT5 DEMO account (needs --live --source mt5)")
    a = ap.parse_args()
    if a.execute_demo and not (a.live and a.source == "mt5"):
        ap.error("--execute-demo needs --live --source mt5")
    cfg = CFG
    if a.hedge: cfg = replace(cfg, hedge_enabled=True)
    if a.provider: cfg = replace(cfg, provider=a.provider)
    if a.model: cfg = replace(cfg, model_id=a.model)
    executor = None
    if a.execute_demo:
        from executor import DemoExecutor
        rid = time.strftime("%Y%m%d_%H%M%S")
        executor = DemoExecutor(cfg, rid)
        r = ShadowRunner(cfg, run_id=rid, executor=executor)
    else:
        r = ShadowRunner(cfg)
    print(f"hedge={'ON' if cfg.hedge_enabled else 'off'} | demo orders={'ON' if executor else 'off (shadow only)'}")
    df = load(a)
    if a.live:
        last = df.index[-1]          # skip history: only act on bars that close from now on
        print(f"live from {last}; Ctrl-C to stop and write the report")
        last_report = time.time()
        try:
            while True:
                time.sleep(20)
                try:
                    df = mt5_feed.from_mt5(WARMUP + 200)
                except Exception as e:
                    print("feed error, retrying:", e)
                    continue
                for i in range(len(df)):
                    if df.index[i] > last:
                        r.step(df, i)
                        last = df.index[i]
                if time.time() - last_report > 3600:
                    r.finish(); last_report = time.time()
        except KeyboardInterrupt:
            pass
        finally:
            if executor:
                executor.close_all("shutdown")
                print(executor.summary())
    else:
        for i in range(min(WARMUP, len(df) - 1), len(df)): r.step(df, i)
    rep, (jp, mp) = r.finish()
    print(open(mp).read()); print(f"\nwritten: {jp}, {mp}")


if __name__ == "__main__":
    main()
