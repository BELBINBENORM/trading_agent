"""Shadow runner: agent decides, nothing is ordered. Replay (csv/synthetic) or live MT5 polling.

  python run_shadow.py --source synthetic --days 5
  python run_shadow.py --source csv --csv bars.csv
  python run_shadow.py --source mt5 --live        # Windows + MetaTrader5, polls for new closed bars

Default = 5 agents (config.AGENTS), each with its own book/journal/risk state/magic number:
  python run_shadow.py --source mt5 --live --agents gpt-oss-120b,clairic
  python run_shadow.py --source synthetic --provider stub      # offline: 5 stub agents
  python run_shadow.py --source mt5 --live --dashboard --execute-demo     # BTC + gold at the same time, 5 agents each
  python run_shadow.py --source mt5 --live --symbols "GOLD24-7.i#"        # one symbol only
  python run_shadow.py --single                                # old single-agent mode (.env LLM_*)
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
    def __init__(self, cfg=CFG, run_id=None, client=None, executor=None, agent_name=None):
        assert cfg.shadow_only, "Phase 1 is shadow only"
        self.cfg = cfg
        self.agent_name = agent_name
        base = run_id or time.strftime("%Y%m%d_%H%M%S")
        # one agent = its own run id, so its journal, daily-loss file, trades and report are separate
        self.run_id = f"{base}_{agent_name}" if agent_name else base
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

    # ------------------------------------------------------------------ helpers for step()
    def _path(self, df, i, p):
        """price path since entry in bps for the prompt: signed so that positive = in profit"""
        try:
            seg = df["close"].iloc[: i + 1].loc[p["opened_at"]:]
            sgn = 1 if p["side"] == "long" else -1
            rel = ((seg / p["entry_px"] - 1) * 1e4 * sgn).round(1).tolist()
            idx = np.linspace(0, len(rel) - 1, min(len(rel), 10)).astype(int)
            p["_path"] = {"samples_oldest_first": [rel[k] for k in idx], "best_bps": max(rel), "worst_bps": min(rel),
                          "minutes": len(rel)}
        except Exception:
            p["_path"] = None

    def _limits(self, ctx):
        s = self.state.s
        return {"open_positions": len(self.agent_book.open), "max_open_positions": self.cfg.max_open_positions,
                "daily_loss_left_bps": round(self.cfg.daily_loss_limit_bps + s["realised_bps"], 1),
                "trading_halted": s["halted"], "cooldown_until": s["cooldown_until"],
                "spread_bps": ctx["spread_bps"], "max_spread_bps": self.cfg.max_spread_bps}

    def _log_review(self, p, ts, action, why):
        p.setdefault("reviews", []).append({"at": str(ts)[5:16], "model": self.cfg.model_id, "action": action,
                                            "why": (why or "")[:160]})

    def _apply(self, d2, sb, approved, ctx, ts, names):
        """carry out ONE approved decision of the model's answer"""
        px = ctx["price"]
        nxt = (ts + pd.Timedelta(minutes=d2.next_check_min)) if d2.next_check_min else None
        if approved and d2.action in ("long", "short"):
            self.pid += 1
            pos = sc.new_position(f"P{self.pid}", d2.action, px, sb, self.cfg.max_hold_min, d2.thesis, names[0], ts,
                                  self.cfg, target_px=d2.target_price, expected_min=d2.horizon_min, next_check_at=nxt)
            pos["reviews"] = []
            self.agent_book.open.append(pos)
            for k, vb in self.variant_books.items():     # shadow-only mirror with a wider stop
                vb.open.append(sc.new_position(f"{pos['id']}_{k}", d2.action, px, self.variant_stops[k],
                                               self.cfg.max_hold_min, d2.thesis, names[0], ts, self.cfg,
                                               target_px=d2.target_price, expected_min=d2.horizon_min))
            if self.executor:
                self.executor.open(pos["id"], d2.action, sb)
            return
        if not approved or d2.action not in ("close", "update", "hold"):
            return
        for p in self.agent_book.open:
            if p["id"] != d2.position_id:
                continue
            self._log_review(p, ts, d2.action, d2.thesis)
            p["reviewed"] = True
            p["next_check_at"] = nxt if (d2.next_check_min and d2.action in ("hold", "update")) else None
            if d2.action == "close":
                p["close_requested"] = True
                for k, vb in self.variant_books.items():
                    for vp in vb.open:
                        if vp["id"] == f"{p['id']}_{k}":
                            vp["close_requested"] = True
                if self.executor:
                    self.executor.settle(p["id"], "agent_close")
            elif d2.action == "update" and p["entry_px"] is not None:
                sgn = 1 if p["side"] == "long" else -1
                if d2.target_price > 0 and sgn * (d2.target_price / px - 1) * 1e4 >= self.cfg.min_target_bps:
                    p["target_px"] = d2.target_price
                p["expected_min"] = p["age_min"] + d2.horizon_min
                ns = d2.invalidation_price
                # the stop may only TIGHTEN: closer to price than now, still on the losing side of price
                if ns > 0 and sgn * (ns - p["stop_px"]) > 0 and sgn * (px - ns) > 0:
                    p["stop_px"] = ns
                    p["stop_bps"] = abs(ns / p["entry_px"] - 1) * 1e4

    def _store_wake(self, plan, ts, px):
        """the model's own wake-up conditions replace the old ones (only if its answer was valid)"""
        exp = ts + pd.Timedelta(minutes=self.cfg.wake_expire_min)
        if not plan.valid_json:        # failed call (rate limit, bad answer): old conditions are cleared too, retry soon
            self.trig.wake[:] = [{"type": "after_minutes", "value": self.cfg.retry_min, "why": "retry after a failed call",
                                  "src": "safety", "at": ts + pd.Timedelta(minutes=self.cfg.retry_min), "expires": exp}]
            return
        new = []
        for w in plan.wake:
            if (w["type"] == "price_above" and w["value"] <= px) or (w["type"] == "price_below" and w["value"] >= px):
                continue                                   # already true: would wake the model again at once
            c = dict(w, expires=exp)
            if w["type"] == "after_minutes":
                c["at"] = ts + pd.Timedelta(minutes=w["value"])
            new.append(c)
        if plan.next_check_min and not any(w["type"] == "after_minutes" for w in new):
            new.append({"type": "after_minutes", "value": plan.next_check_min, "why": "next check you asked for",
                        "at": ts + pd.Timedelta(minutes=plan.next_check_min), "expires": exp})
        self.trig.wake[:] = new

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
        for p in self.agent_book.open:   # live positions get fresh marks and a price path for the prompt
            if p["entry_px"] is not None:
                sc.mark(p, ctx["price"], ts)
                self._path(df, i, p)
        plan, meta = decide(self.client, ctx, self.agent_book.open, names, symbol=self.cfg.symbol,
                            wake=self.trig.wake, limits=self._limits(ctx))
        self.meta.update({k: meta[k] for k in ("model_id", "prompt_version")})
        results = []
        for d in plan.decisions:
            approved, reason, d2, sb = gate(d, ctx, self.agent_book.open, self.state, ts, self.cfg)
            self._apply(d2, sb, approved, ctx, ts, names)
            results.append((d2, approved, reason))
        decided = {d2.position_id for d2, _, _ in results if d2.position_id}
        for n in names:                                   # review calls where the model said nothing about the trade
            for p in self.agent_book.open:
                if n.endswith(f"_{p['id']}") and not n.startswith("move_") and p["id"] not in decided:
                    self._log_review(p, ts, "hold", "(no comment)")
                    p["reviewed"] = True
                    p["next_check_at"] = None
        self._store_wake(plan, ts, ctx["price"])
        prim = plan.primary()
        pr = next(((d2, ok, why) for d2, ok, why in results if d2.action == prim.action), (prim, True, None))
        act = "wait" if prim.action == "hold" else prim.action
        self.journal.log_decision({"ts": ts, "called_at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
                                   "triggers": names, "action": act, "valid_json": plan.valid_json,
                                   "confidence": prim.confidence, "thesis": prim.thesis, "target_price": prim.target_price,
                                   "expected_minutes": prim.horizon_min, "invalidation_price": prim.invalidation_price,
                                   "gate_approved": pr[1], "gate_reason": pr[2], "parse_error": plan.error,
                                   "decisions": [{"action": d2.action, "position_id": d2.position_id, "approved": ok,
                                                  "gate": why} for d2, ok, why in results],
                                   "wake_when": [{k: str(v) if k in ("expires", "at") else v for k, v in w.items()}
                                                 for w in self.trig.wake],
                                   "next_check_min": plan.next_check_min, **meta,
                                   "summary_stretch_bps": ctx["stretch_bps_ema100"], "spread_bps": ctx["spread_bps"]})
        self.decisions.append({"action": act, "valid_json": plan.valid_json, "latency_s": meta["latency_s"],
                               "gate_reason": pr[2] if act in ("long", "short") else None})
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


class MultiShadowRunner:
    """N agents (one model each) on the same bars. Every agent has its OWN book, journal, daily-loss
    state, trigger budget, baselines and (with --execute-demo) its own MT5 magic number. Nothing is
    shared between agents except the market data, so an agent only ever sees its own trades."""

    def __init__(self, cfg=CFG, run_id=None, names=None, provider=None, model=None, executors=None):
        self.cfg = cfg
        self.base_id = run_id or time.strftime("%Y%m%d_%H%M%S")
        roster = [a for a in cfg.agents if not names or a[0] in names]
        if names and len(roster) != len(names):
            raise ValueError(f"unknown agent in {names}; known: {[a[0] for a in cfg.agents]}")
        self.agents = {}
        for idx, (name, prov, mid) in enumerate(roster):
            c = replace(cfg, agent_name=name, provider=provider or prov, model_id=model or (f"stub-{name}" if provider == "stub" else mid),
                        magic=cfg.magic + idx)
            ex = (executors or {}).get(name)
            self.agents[name] = ShadowRunner(c, self.base_id, executor=ex, agent_name=name)

    def step(self, df, i):
        for name, r in self.agents.items():      # sequential: MT5 calls are not thread-safe
            try:
                r.step(df, i)
            except Exception as e:               # one broken agent never stops the others
                print(f"[{name}] step error: {type(e).__name__}: {e}")

    def finish(self):
        reps, rows = {}, []
        for name, r in self.agents.items():
            rep, paths = r.finish()
            reps[name] = (rep, paths)
            a = rep["agent"]
            rows.append(f"| {name} | {rep['model_id']} | {a['n_trades_nonoverlap']} | {_n(a['mean_net_bps'])} | "
                        f"[{_n(a['ci95_lo'])}, {_n(a['ci95_hi'])}] | {_n(a['win_rate'])} | {_n(a['worst_day_bps'])} | "
                        f"{_n(rep['json_validity'])} | {rep['verdict'].split(':')[0]} |")
        os.makedirs(self.cfg.report_dir, exist_ok=True)
        lp = os.path.join(self.cfg.report_dir, f"{self.base_id}_leaderboard.md")
        with open(lp, "w", encoding="utf-8") as f:
            f.write("\n".join([f"# Leaderboard {self.base_id}", "",
                               "Each agent traded its own book (non-overlapping trades, net of cost).", "",
                               "| Agent | Model | Trades | Mean net bps | 95% day-block CI | Win rate | Worst day | JSON valid | Verdict |",
                               "|---|---|---|---|---|---|---|---|---|", *rows, "",
                               "_Demo/shadow only. Not financial advice. Compare against each agent's own baselines in its report._"]))
        return reps, lp


def _n(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


def load(args, cfg=CFG):
    if args.source == "synthetic":
        return mt5_feed.synthetic(days=args.days, seed=args.seed)
    if args.source == "csv":
        return mt5_feed.from_csv(args.csv)
    return mt5_feed.from_mt5(WARMUP + 200, symbol=cfg.symbol)


def symbol_cfg(base, symbol, settings):
    """config for one symbol: own log/report folders, own block of magic numbers (5 agents = 5 consecutive)."""
    import re, zlib
    c = base
    if symbol != CFG.symbol:                       # BTC keeps the old folders so earlier history still shows
        safe = re.sub(r"[^A-Za-z0-9]+", "_", symbol).strip("_")
        c = replace(c, log_dir=os.path.join(base.log_dir, safe), report_dir=os.path.join(base.report_dir, safe),
                    magic=base.magic + 5 * (1 + zlib.crc32(symbol.encode()) % 1000))
    cost, stretch = settings.get(symbol, (None, None))
    c = replace(c, symbol=symbol)
    if cost:
        c = replace(c, round_trip_cost_bps=cost, spread_bps_default=max(0.1, cost - c.slippage_bps))
    if stretch:
        c = replace(c, stretch_bps=stretch)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "csv", "mt5"], default="synthetic")
    ap.add_argument("--csv"); ap.add_argument("--days", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--live", action="store_true", help="poll MT5 for new closed bars until Ctrl-C")
    ap.add_argument("--provider"); ap.add_argument("--model")
    ap.add_argument("--agents", help="comma-separated agent names (default: all 5 in config.AGENTS)")
    ap.add_argument("--symbols", help='comma-separated MT5 symbols traded at the same time (default: BTCUSD# only; gold: --symbols "BTCUSD#,GOLD24-7.i#")')
    ap.add_argument("--symbol", help="one symbol only (same as --symbols with one name)")
    ap.add_argument("--cost-bps", type=float, help="round-trip cost override (only when one symbol is traded)")
    ap.add_argument("--stretch-bps", type=float, help="EMA100 stretch trigger override (only when one symbol is traded)")
    ap.add_argument("--dashboard", action="store_true", help="serve the live HTML dashboard (symbols, trades, candles, P&L, calls, scores)")
    ap.add_argument("--port", type=int, default=8070)
    ap.add_argument("--single", action="store_true",
                    help="old behaviour: ONE agent from LLM_PROVIDER / LLM_MODEL in .env (first symbol only)")
    ap.add_argument("--hedge", action="store_true", help="allow long and short open at the same time")
    ap.add_argument("--execute-demo", action="store_true",
                    help="also send real orders to the MT5 DEMO account (needs --live --source mt5)")
    a = ap.parse_args()
    if a.execute_demo and not (a.live and a.source == "mt5"):
        ap.error("--execute-demo needs --live --source mt5")
    base = CFG
    if a.hedge: base = replace(base, hedge_enabled=True)
    if a.provider: base = replace(base, provider=a.provider)
    if a.model: base = replace(base, model_id=a.model)
    settings = {s[0]: (s[1], s[2]) for s in base.symbols}
    if a.symbols:
        symbols = [x.strip() for x in a.symbols.split(",") if x.strip()]
    elif a.symbol:
        symbols = [a.symbol]
    else:
        symbols = list(base.default_symbols)
    if a.source != "mt5" or a.single:          # synthetic/csv replay and the old single mode: first symbol only
        symbols = symbols[:1]
    if len(symbols) == 1 and (a.cost_bps or a.stretch_bps):
        c0, s0 = settings.get(symbols[0], (None, None))
        settings[symbols[0]] = (a.cost_bps or c0, a.stretch_bps or s0)
    rid = time.strftime("%Y%m%d_%H%M%S")
    names = [x.strip() for x in a.agents.split(",")] if a.agents else None
    markets = {}                                # symbol -> dict(cfg, r, df, last, executors)
    for k, sym in enumerate(symbols):
        cfg = symbol_cfg(base, sym, settings)
        executors = {}
        if a.single:
            ex = None
            if a.execute_demo:
                from executor import DemoExecutor
                ex = DemoExecutor(cfg, rid); executors = {"single": ex}
            r = ShadowRunner(cfg, run_id=rid, executor=ex)
        else:
            if a.execute_demo:                  # one executor per agent AND symbol, each with its own magic number
                from executor import DemoExecutor
                roster = [x for x in cfg.agents if not names or x[0] in names]
                for idx, (name, _, _) in enumerate(roster):
                    executors[name] = DemoExecutor(replace(cfg, magic=cfg.magic + idx), f"{rid}_{name}")
            r = MultiShadowRunner(cfg, rid, names=names, provider=a.provider, model=a.model, executors=executors)
        df = load(a, cfg)
        markets[sym] = dict(cfg=cfg, r=r, df=df, last=df.index[-1], executors=executors)
        print(f"[{sym}] agents={'single' if a.single else list(r.agents)} | cost {cfg.round_trip_cost_bps} bps | "
              f"stretch {cfg.stretch_bps} bps | hedge={'ON' if cfg.hedge_enabled else 'off'} | "
              f"demo orders={'ON' if executors else 'off (shadow only)'}")
    hub = None
    if a.dashboard:
        from dashboard import Hub
        hub = Hub()
        for sym, m in markets.items():
            hub.add(sym, m["r"].agents if not a.single else {"single": m["r"]}, m["cfg"], rid)
            hub.update(sym, m["df"])
        hub.start(a.port)
    if a.live:
        print(f"live on {list(markets)}; Ctrl-C to stop and write the reports")
        last_report = time.time()
        try:
            while True:
                time.sleep(20)
                for sym, m in markets.items():
                    try:
                        df = mt5_feed.from_mt5(WARMUP + 200, symbol=sym)
                    except Exception as e:
                        print(f"[{sym}] feed error, retrying:", e)
                        continue
                    for i in range(len(df)):
                        if df.index[i] > m["last"]:
                            try:
                                m["r"].step(df, i)
                            except Exception as e:      # one symbol failing never stops the other
                                print(f"[{sym}] step error: {type(e).__name__}: {e}")
                            m["last"] = df.index[i]
                    m["df"] = df
                    if hub:
                        hub.update(sym, df)
                if time.time() - last_report > 3600:
                    for m in markets.values(): m["r"].finish()
                    last_report = time.time()
        except KeyboardInterrupt:
            pass
        finally:
            for sym, m in markets.items():
                for ex in m["executors"].values():
                    ex.close_all("shutdown")
                    print(f"[{sym}]", ex.summary())
    else:
        for sym, m in markets.items():
            df, r = m["df"], m["r"]
            for i in range(min(WARMUP, len(df) - 1), len(df)):
                r.step(df, i)
                if hub and i % 50 == 0:
                    hub.update(sym, df.iloc[:i + 1])
            if hub:
                hub.update(sym, df)
    for sym, m in markets.items():
        r = m["r"]
        if a.single:
            rep, (jp, mp) = r.finish()
            print(f"[{sym}]"); print(open(mp).read()); print(f"\nwritten: {jp}, {mp}")
        else:
            reps, lp = r.finish()
            print(f"[{sym}]"); print(open(lp, encoding="utf-8").read())
            for name, (rep, (jp, mp)) in reps.items():
                print(f"[{sym}/{name}] {mp}")
    if hub:
        print("Replay finished. Dashboard stays up; Ctrl-C to exit.")
        try:
            while True: time.sleep(3600)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
