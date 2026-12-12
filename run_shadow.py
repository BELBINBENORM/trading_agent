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

import arms
import baselines as bl
import gates
import shadow_scorer as sc
from agent import decide
import store
from config import AGENT_OPTS, CFG, PROMPT_VERSION
from context import build_context
from health import Health
from data import mt5_feed
from journal import Journal
from llm_client import make_client
from report import build_report, write_report
import risk
from risk import DailyState, gate, stop_source
from triggers import TriggerEngine

WARMUP = 1500
DIAG = ("raw", "http_body", "finish_reason", "retry_after_s")     # logged for every INVALID call
# fields set on a position when it opens (see ShadowRunner._apply) and copied onto its closed trade row
TRADE_META = ("prompt_version", "model_id", "arm_id", "dev_mode", "entry_trigger", "confidence_at_entry", "call_latency_s",
              "spread_bps_entry", "risk_values")


def _spread(bar):
    try:
        v = float(bar["spread_bps"])
        return v if v == v else None
    except Exception:
        return None


def _stamp_trade(t, p, bar):
    """copy the open-time metadata of position p onto its closed trade row t, plus the spread of the exit bar. Never raises."""
    try:
        for k in TRADE_META:
            if k in p:
                t[k] = p[k]
        t["spread_bps_exit"] = _spread(bar)
    except Exception:
        pass


class Book:
    """Open positions + closed trades for one strategy."""
    def __init__(self):
        self.open, self.trades = [], []
        self.stale_bps, self.cancelled = 0.0, []      # stale-signal gate: an entry that fills this far from the call price is cancelled (0 = off)

    def advance(self, ts, bar):
        still = []
        for p in self.open:
            if p["entry_px"] is None and self.stale_bps and p.get("decision_px"):
                if abs(float(bar["open"]) / p["decision_px"] - 1) * 1e4 > self.stale_bps:
                    self.cancelled.append(p)           # never filled: no trade, no cost
                    continue
            if p["entry_px"] is None:
                p["spread_bps_entry"] = _spread(bar)        # the entry fills at this bar's open
            t = sc.advance(p, ts, bar)
            if t:
                _stamp_trade(t, p, bar)
                self.trades.append(t)
                yield t
            else:
                still.append(p)
        self.open = still


class ShadowRunner:
    def __init__(self, cfg=CFG, run_id=None, client=None, executor=None, agent_name=None):
        assert cfg.shadow_only, "Phase 1 is shadow only"
        self.base_cfg = cfg                          # config.py values = the "default" gate version
        self.gates = gates.GateStore(cfg.state_dir, agent_name or "single", cfg)
        cfg = gates.apply(cfg, self.gates.values())   # the saved (active) gate version of this model
        self.cfg = cfg
        self.agent_name = agent_name
        self._open_ver = {}                          # trade id -> gate version it was opened under
        self._call_meta = None                       # meta of the model call being processed (prompt version, latency): read by _apply
        self._arm_last = None                        # (prompt_version, risk_version) last written to logs/arms.jsonl
        base = run_id or time.strftime("%Y%m%d_%H%M%S")
        self.section_id = base                       # the run: written into every row of every file
        self.agent = agent_name or "single"
        self.run_id = f"{base}_{agent_name}" if agent_name else base
        self.client = client or make_client(cfg)
        self.executor = executor     # DemoExecutor or None (shadow only)
        os.makedirs(cfg.state_dir, exist_ok=True)
        # ONE file per symbol + agent for logs, state and reports; rows carry section_id
        self.state = DailyState(cfg, store.path(cfg.state_dir, cfg.symbol, self.agent, "state", "json"), section_id=base)
        self.journal = Journal(self.run_id, cfg, section_id=base, symbol=cfg.symbol, agent=self.agent)
        # user Start / Stop: running | stopping (winding down open trades) | stopped | cooling (start requested, waiting)
        self.mode, self.cool_until, self.cool_min, self._cmd = ("stopped" if cfg.start_stopped else "running"), None, None, None
        self.trig = TriggerEngine(cfg)
        self.agent_book = Book()
        self.base_books = {k: Book() for k in bl.BASELINES}
        self.variant_stops = {f"agent_stop{int(b)}": b for b in cfg.variant_stops_bps}
        # same agent decisions replayed: a fixed stop of NN bps (agent_stopNN) and the agent's own stop + one shadow trailing rule
        # (config.trail_variants). The real book uses the agent's own stop and NEVER trails.
        self.variant_trails = {k: (m, st, lk) for k, m, st, lk in cfg.trail_variants}
        self.variant_books = {k: Book() for k in (*self.variant_stops, *self.variant_trails)}
        self.closed_pending = []                 # trades closed by code that still need their closed_<id> call
        self.retry_seq, self._stop_pending, self._retry_delay_s = 0, False, None
        self.blocked = None                      # text while model calls are paused because no new trade could be approved
        self.health = Health(cfg)
        self.rng = np.random.default_rng(cfg.shadow_seed)
        self.decisions, self.pid, self.meta = [], 0, {"model_id": cfg.model_id, "prompt_version": self.gates.prompt_version or PROMPT_VERSION}
        if not self.enabled:
            self.mode = "stopped"
        self._push_cfg()

    # ------------------------------------------------------------------ per-model gates (dashboard popup)
    @property
    def enabled(self):
        return self.gates.enabled

    @property
    def prompt_version(self):
        """prompt version of THIS model (chosen in the dashboard popup; empty = config.PROMPT_VERSION)"""
        return self.gates.prompt_version or PROMPT_VERSION

    def _push_cfg(self):
        """hand the current cfg to every part that reads gate values (takes effect from the next bar)"""
        self.state.cfg = self.trig.cfg = self.cfg
        for b in (self.agent_book, *self.variant_books.values()):
            b.stale_bps = 0 if self.cfg.dev_mode else self.cfg.max_stale_bps
        self._track_arm()

    def _track_arm(self):
        """run start and every change of this model's prompt or risk version: one row in logs/arms.jsonl + the mixed-arm warning.
        Logging only: any error is printed and swallowed."""
        try:
            cur = (self.prompt_version, self.gates.active_id)
            if cur == self._arm_last:
                return
            first, old = self._arm_last is None, self._arm_last
            self._arm_last = cur
            note = []
            if first:
                note.append("run start")
            if first or old[0] != cur[0]:
                note.append(self.gates.prompt_note)
            if first or old[1] != cur[1]:
                note.append(self.gates.active_note())
            arms.log_arm(self.cfg.log_dir, {
                "ts": arms.now_iso(), "symbol": self.cfg.symbol, "agent": self.agent, "model_id": self.cfg.model_id,
                "arm_id": arms.arm_id(*cur), "prompt_version": cur[0], "risk_version": cur[1],
                "risk_values": arms.risk_values(self.cfg), "note": " | ".join(x for x in note if x),
                "dev_mode": bool(self.cfg.dev_mode), "section_id": self.section_id})
            self._warn_mixed(arms.arm_id(*cur))
        except Exception as e:
            print(f"[{self.agent}] arm logging failed: {type(e).__name__}: {e}", flush=True)

    def _warn_mixed(self, current_arm):
        """print a warning when this model's last 150 trades ran under another arm than the one active now (or under several)"""
        try:
            rows = store.read_rows(self.journal.trades_path)
            msg = arms.mixed_arm_warning(self.agent, self.cfg.symbol, rows, current_arm,
                                         arms.section_versions(store.read_rows(self.journal.decisions_path)))
            if msg:
                print(msg, flush=True)
        except Exception as e:
            print(f"[{self.agent}] mixed-arm check failed: {type(e).__name__}: {e}", flush=True)

    def reload_gates(self):
        """re-read the gate file (written by the dashboard) and use the active version"""
        self.gates.load()
        self.cfg = gates.apply(self.base_cfg, self.gates.values())
        self._push_cfg()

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

    def _new_entries(self, ctx, ts):
        """NEW_ENTRIES block of LIMITS: can a new trade be approved at all right now, and the smallest stop / target code accepts"""
        c, px = self.cfg, ctx["price"]
        lo, hi = risk.min_possible_stop_bps(px, ctx, c), risk.usable_max_stop_bps(px, c)
        blk = risk.entry_blocker(self.agent_book.open, self.state, ts, c, ctx) if ts is not None else None
        out = {"allowed": blk is None, "min_stop_bps": round(lo, 1), "max_stop_bps": round(hi, 1),
               "min_target_bps": round(max(c.min_target_bps, c.min_reward_risk * lo), 1)}
        if c.min_confidence:
            out["min_confidence"] = c.min_confidence
        if blk:
            out["blocked_by"] = blk[1]
        return out

    def _limits(self, ctx, ts=None):
        s = self.state.s
        return {"open_positions": len(self.agent_book.open), "max_open_positions": self.cfg.max_open_positions,
                "NEW_ENTRIES": self._new_entries(ctx, ts),
                "daily_loss_left_bps": round(self.cfg.daily_loss_limit_bps + s["realised_bps"], 1),
                "trading_halted": s["halted"], "cooldown_until": s["cooldown_until"],
                "spread_bps": ctx["spread_bps"], "max_spread_bps": self.cfg.max_spread_bps,
                "PRICE_LEVELS": self._levels(ctx["price"], ctx)}

    def _levels(self, px, ctx):
        """ready-made price distances so the model does not do the arithmetic (small models got target / stop distances wrong)"""
        c = self.cfg
        lo = max(c.min_stop_bps, c.vol_stop_mult * float(ctx.get("realized_vol_60m_bps") or 0.0))
        hi = risk.usable_max_stop_bps(px, c)             # what the smallest lot can carry inside the $ risk budget
        lo = min(lo, hi)
        usd = lambda b: round(px * b / 1e4, 1)
        return {"price": round(px, 2), "stop_min_usd": usd(lo), "stop_max_usd": usd(hi),
                "long_stop_between": [round(px - usd(hi), 1), round(px - usd(lo), 1)],
                "short_stop_between": [round(px + usd(lo), 1), round(px + usd(hi), 1)]}

    def _closed_rows(self):
        """this agent's own closed trades on this stock (single trades file, survives restarts), oldest first, with
        duplicates removed (same side + entry + exit time = the same trade, e.g. a row written twice) and limited to
        the last loss_history_max_age_h hours before the newest trade."""
        seen, rows = set(), []
        for r in store.read_rows(self.journal.trades_path):
            if r.get("net_bps") is None:
                continue
            k = (r.get("side"), str(r.get("entry_ts")), str(r.get("exit_ts")))
            if k in seen:
                continue
            seen.add(k)
            rows.append(r)
        rows.sort(key=lambda r: str(r.get("exit_ts")))
        if rows:
            newest = pd.Timestamp(rows[-1]["exit_ts"])
            lim = pd.Timedelta(hours=self.cfg.loss_history_max_age_h)
            rows = [r for r in rows if newest - pd.Timestamp(r["exit_ts"]) <= lim]
        return rows

    def _losses(self):
        """Up to loss_history_n DISTINCT kinds of the agent's own recent big losses, newest first. A kind = side + how the
        trade ended (stop / agent_close / horizon). Scratch losses (smaller than loss_history_min_loss_bps) are skipped.
        Five losses of the same kind are not sent five times: the newest is listed and repeats_in_window counts the rest."""
        c = self.cfg
        if c.loss_history_n <= 0:
            return []
        losses = [r for r in self._closed_rows() if float(r["net_bps"]) <= -c.loss_history_min_loss_bps][::-1]
        rd = lambda v: None if v is None else round(float(v), 2)
        groups, order = {}, []
        for r in losses:
            k = (r.get("side"), r.get("exit_reason"))
            if k not in groups:
                groups[k] = []
                order.append(k)
            groups[k].append(r)
        out = []
        for k in order[: c.loss_history_n]:
            g = groups[k]
            for r in g[: max(1, c.loss_history_max_per_pattern)]:
                out.append({"side": r.get("side"), "opened": str(r.get("entry_ts"))[5:16], "entry": rd(r.get("entry_raw")),
                            "target": rd(r.get("target_px")), "exit": rd(r.get("exit_raw")), "result_bps": round(float(r["net_bps"]), 1),
                            "ended_by": r.get("exit_reason"), "repeats_in_window": len(g) - 1,
                            "why_opened": (r.get("thesis") or "")[:120]})
        return out

    def _form(self):
        """TRACK_RECORD: counts and means over the last form_window_n closed trades, wins and losses together, so the
        model does not see only its failures. Code-computed; the model never counts."""
        rows = self._closed_rows()[-self.cfg.form_window_n:]
        if not rows:
            return {}
        net = [float(r["net_bps"]) for r in rows]
        by = lambda key, vals: {v: {"n": sum(1 for r in rows if r.get(key) == v),
                                    "mean_net_bps": round(sum(float(r["net_bps"]) for r in rows if r.get(key) == v) / max(1, sum(1 for r in rows if r.get(key) == v)), 1)}
                                for v in vals if any(r.get(key) == v for r in rows)}
        return {"last_trades": len(rows), "wins": sum(x > 0 for x in net), "losses": sum(x <= 0 for x in net),
                "mean_net_bps": round(sum(net) / len(net), 1),
                "by_side": by("side", ("long", "short")),
                "by_ended": by("exit_reason", sorted({r.get("exit_reason") for r in rows if r.get("exit_reason")}))}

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
                                  self.cfg, target_px=d2.target_price, expected_min=d2.horizon_min, next_check_at=nxt,
                                  lots=d2.lots or None)
            pos["reviews"] = []
            src = stop_source(d2, px, self.cfg, ctx)          # model | vol_floor | clamp
            pos["stop_src"] = src
            try:                                              # open-time snapshot for the trade row (later gate edits must not change it)
                m = self._call_meta or {}
                self._stamp_arm(pos)
                pos.update(model_id=self.cfg.model_id, dev_mode=bool(self.cfg.dev_mode), entry_trigger=names[0] if names else None,
                           confidence_at_entry=d2.confidence, call_latency_s=m.get("latency_s"), risk_values=arms.risk_values(self.cfg))
            except Exception as e:
                print(f"[{self.agent}] trade metadata failed: {type(e).__name__}: {e}", flush=True)
            self.agent_book.open.append(pos)
            self.state.record_entry(ts)                  # counts toward max_trades_per_day
            self._open_ver[pos["id"]] = self.gates.active_id
            for k, vb in self.variant_books.items():     # shadow-only mirrors: the same trade with a fixed stop
                vp = sc.new_position(f"{pos['id']}_{k}", d2.action, px, self.variant_stops.get(k, sb),
                                     self.cfg.max_hold_min, d2.thesis, names[0], ts, self.cfg,
                                     target_px=d2.target_price, expected_min=d2.horizon_min,
                                     trail=self.variant_trails.get(k),
                                     stop_src="code" if k in self.variant_stops else src, lots=pos["lots"])
                self._stamp_arm(vp)
                vb.open.append(vp)
            if self.executor:
                self.executor.open(pos["id"], d2.action, sb, pos["lots"])
            return
        if not approved or d2.action not in ("close", "update", "hold"):
            return
        for p in self.agent_book.open:
            if p["id"] != d2.position_id:
                continue
            if d2.action == "close" and self.cfg.min_close_hold_min and not self.cfg.dev_mode and (p.get("age_min") or 0) < self.cfg.min_close_hold_min:
                self._log_review(p, ts, "hold", f"model close ignored by code: trade is {(p.get('age_min') or 0):.0f} min old, minimum {self.cfg.min_close_hold_min} min")
                p["reviewed"], p["next_check_at"] = True, None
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
                    p["stop_by"], p["stop_src"] = "stop", "model"
                    p["stop_bps"] = abs(ns / p["entry_px"] - 1) * 1e4
                    if self.executor:                      # the real order must carry the tighter stop too
                        self.executor.modify_stop(p["id"], ns)

    def _finish_trade_row(self, t):
        """the analysis columns of a closed trade row (arm, open-time snapshot, age). Missing pieces become None; never raises."""
        try:
            t.setdefault("prompt_version", self.prompt_version)
            t.setdefault("model_id", self.cfg.model_id)
            t.setdefault("dev_mode", bool(self.cfg.dev_mode))
            t["arm_id"] = arms.arm_id(t["prompt_version"], t["risk_version"])
            t.setdefault("entry_trigger", t.get("setup"))
            t["age_min"] = round((pd.Timestamp(t["exit_ts"]) - pd.Timestamp(t["entry_ts"])).total_seconds() / 60, 2)
            for k in ("confidence_at_entry", "call_latency_s", "spread_bps_entry", "spread_bps_exit", "risk_values",
                      "mfe_bps", "mae_bps", "stop_src", "lots"):
                t.setdefault(k, None)
        except Exception as e:
            print(f"[{self.agent}] trade row columns failed: {type(e).__name__}: {e}", flush=True)

    def _stamp_arm(self, pos):
        """prompt version and arm of the call that opened this (agent / variant / baseline) position"""
        try:
            pv = (self._call_meta or {}).get("prompt_version") or self.prompt_version
            pos["prompt_version"], pos["arm_id"] = pv, arms.arm_id(pv, self.gates.active_id)
        except Exception:
            pass

    def _store_wake(self, plan, ts, px, delay_s=None):
        """the model's own wake-up conditions replace the old ones (only if its answer was valid)"""
        exp = ts + pd.Timedelta(minutes=self.cfg.wake_expire_min)
        if not plan.valid_json:        # failed call: old conditions are cleared; ONE retry condition at the backoff time
            d = float(delay_s or 60.0)
            self.trig.wake[:] = [{"type": "after_minutes", "value": d / 60, "why": "retry after a failed call", "retry": True,
                                  "src": "safety", "at": ts + pd.Timedelta(seconds=d), "expires": exp + pd.Timedelta(seconds=d)}]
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

    # ------------------------------------------------------------------ user Start / Stop
    def _resume(self):
        self.mode, self.cool_until, self.cool_min = "running", None, None
        self.trig.first_done = False                 # a fresh first call, without any condition
        self.trig.wake[:] = []

    def handle_command(self, df, i):
        """Start / Stop pressed on the dashboard (runs on the main thread)."""
        cmd, self._cmd = self._cmd, None
        if cmd == "stop" and self.mode in ("running", "cooling"):
            self.trig.wake[:] = []
            if self.mode == "cooling" or not self.agent_book.open:
                self.mode = "stopped"                # nothing open: just stop calling this model
                return
            self.mode = "stopping"                   # open trades: ask the model how to end them
            self._stop_call(df, i)
        elif cmd == "start":
            if not self.enabled:
                return                               # LLM disabled in the dashboard: never starts until enabled again
            if self.mode == "stopping":
                self.mode = "running"                # stop cancelled
            elif self.mode == "stopped":
                if self.cool_until is not None and df.index[i] < self.cool_until:
                    self.mode = "cooling"            # resumes by itself when the cooling time is over
                else:
                    self._resume()

    def _stop_call(self, df, i):
        """ask the model how to end the open trades; if the agent is backing off, the call waits for the next allowed bar"""
        if not self.cfg.dev_mode and not self.health.can_call(df.index[i]):
            self._stop_pending = True
            return
        self._stop_pending = False
        ctx = build_context(df, i, self.agent_book.open, self.cfg)
        ctx["call_notes"] = ["the user pressed STOP: no new trades; end the open trades and give a cooling time"]
        self._run_call(df, i, ctx, ["user_stop"])

    # ------------------------------------------------------------------ one call to the model
    @staticmethod
    def _retryable(err):
        return bool(err) and not str(err).startswith(("http_401", "http_402", "http_403", "http_429", "http_5", "exc_", "missing_api_key"))

    @staticmethod
    def _gain_bps(d, px):
        """signed target distance from the price the gate sees, in bps (None if not a trade with a target)"""
        if d.action not in ("long", "short") or not d.target_price or not px:
            return None
        return round((d.target_price / px - 1) * 1e4 * (1 if d.action == "long" else -1), 1)

    @staticmethod
    def _stop_bps(d, px):
        if d.action not in ("long", "short") or not d.invalidation_price or not px:
            return None
        return round(abs(d.invalidation_price / px - 1) * 1e4, 1)

    def _arm_fields(self, plan, prim, meta):
        """arm columns of a decision row (arm_id, dev_mode, risk_values, error_class). Never raises."""
        try:
            f = {"arm_id": arms.arm_id(meta.get("prompt_version") or self.prompt_version, self.gates.active_id),
                 "dev_mode": bool(self.cfg.dev_mode), "risk_values": arms.risk_values(self.cfg),
                 "error_class": arms.error_class(meta.get("llm_error"), plan.error)}
            return f
        except Exception as e:
            print(f"[{self.agent}] decision arm fields failed: {type(e).__name__}: {e}", flush=True)
            return {}

    def _log_call(self, ts, names, plan, meta, results, ctx, attempt, retry_note=None):
        prim = plan.primary()
        pr = next(((d2, ok, why) for d2, ok, why in results if d2.action == prim.action), (prim, True, None))
        act = "wait" if prim.action == "hold" else prim.action
        af = self._arm_fields(plan, prim, meta)
        if prim.action in ("long", "short"):         # proposed entry (rejected or not): the numbers the gate judged
            af.update(proposed_side=prim.action, stop_bps_requested=self._stop_bps(prim, ctx["price"]),
                      gain_bps=self._gain_bps(prim, ctx["price"]), confidence=prim.confidence)
        self.journal.log_decision({"ts": ts, "called_at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
                                   "triggers": names, "attempt": attempt, "action": act, "valid_json": plan.valid_json,
                                   "confidence": prim.confidence, "thesis": prim.thesis, "target_price": prim.target_price,
                                   "expected_minutes": prim.horizon_min, "invalidation_price": prim.invalidation_price,
                                   "gate_approved": pr[1], "gate_reason": pr[2], "parse_error": plan.error,
                                   "decisions": [{"action": d2.action, "position_id": d2.position_id, "approved": ok,
                                                  "gate": why} for d2, ok, why in results],
                                   "wake_when": [{k: str(v) if k in ("expires", "at") else v for k, v in w.items()}
                                                 for w in self.trig.wake],
                                   "next_check_min": plan.next_check_min, "cooldown_min": plan.cooldown_min,
                                   **{k: v for k, v in meta.items() if plan.valid_json is False or k not in DIAG},
                                   "health_fails": self.health.fails, "retry_note": retry_note, "key_slot": meta.get("key_slot"),
                                   "summary_stretch_bps": ctx["stretch_bps_ema100"], "spread_bps": ctx["spread_bps"],
                                   "risk_version": self.gates.active_id, "call_price": ctx["price"], "gain_bps": self._gain_bps(prim, ctx["price"]),
                                   "stop_bps_requested": self._stop_bps(prim, ctx["price"]), **af})
        self.decisions.append({"action": act, "valid_json": plan.valid_json, "latency_s": meta["latency_s"],
                               "gate_reason": pr[2] if act in ("long", "short") else None, "section_id": self.section_id,
                               "arm_id": af.get("arm_id"), "error_class": af.get("error_class"),
                               "prompt_version": meta.get("prompt_version"), "risk_version": self.gates.active_id})

    def _run_call(self, df, i, ctx, names):
        ts = df.index[i]
        for p in self.agent_book.open:   # live positions get fresh marks and a price path for the prompt
            if p["entry_px"] is not None:
                sc.mark(p, ctx["price"], ts)
                self._path(df, i, p)
        stopping = self.mode == "stopping"
        attempt, prev_err, t_step = 0, None, time.time()
        while True:                      # first failure of a streak: repeated at once, with a DIFFERENT prompt (error note + temperature 0.3)
            attempt += 1
            note = prev_err or (self.health.last_error if self.health.fails else None)
            if note:
                self.retry_seq += 1
            plan, meta = decide(self.client, ctx, self.agent_book.open, names, symbol=self.cfg.symbol,
                                wake=self.trig.wake, limits=self._limits(ctx, ts), stop_request=stopping,
                                losses=self._losses(), form=self._form(), retry_error=note, retry_n=self.retry_seq, prompt_version=self.prompt_version)
            if (plan.valid_json or attempt > self.cfg.retry_now or not self._retryable(plan.error)
                    or self.health.fails > 0 or time.time() - t_step > self.cfg.llm_max_seconds_per_step):
                break
            prev_err = plan.error
            self._log_call(ts, names, plan, meta, [], ctx, attempt, note)
        self.meta.update({k: meta[k] for k in ("model_id", "prompt_version")})
        self._call_meta = meta
        results = []
        for d in plan.decisions:
            if self.mode != "running" and d.action in ("long", "short"):
                results.append((d, False, "user_stop"))          # no new trades while stopping / stopped
                continue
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
        if stopping and plan.cooldown_min is not None:
            self.cool_min = plan.cooldown_min
        delay = None
        if plan.valid_json:
            self.health.ok()
        else:
            delay = self.health.fail(ts, plan.error, meta.get("retry_after_s"))
        self._store_wake(plan, ts, ctx["price"], delay)
        self._log_call(ts, names, plan, meta, results, ctx, attempt, note)
        entry_names = [n for n in names if not n.startswith("closed_")]     # code-exit calls are not entry events
        if self.mode != "running" or "user_stop" in names or not entry_names:
            return
        # baselines on the same call event
        for k, fn in bl.BASELINES.items():
            side = fn(ctx, self.rng)
            b = self.base_books[k]
            if side is None or ctx["spread_bps"] > self.cfg.max_spread_bps:
                continue
            if len(b.open) >= self.cfg.max_open_positions or any(p["side"] != side for p in b.open):
                continue
            self.pid += 1
            bp = sc.new_position(f"B{self.pid}", side, ctx["price"], bl.BASELINE_STOP_BPS,
                                 bl.BASELINE_HORIZON_MIN, k, entry_names[0], ts, self.cfg)
            self._stamp_arm(bp)
            b.open.append(bp)

    def step(self, df, i):
        """Process closed bar i: settle positions on it, then maybe wake the agent."""
        ts, bar = df.index[i], df.iloc[i]
        # 1) settle positions using this bar (fills pending entries at its open)
        for t in self.agent_book.advance(ts, bar):
            t["risk_version"] = self._open_ver.pop(t["id"], self.gates.active_id)
            self._finish_trade_row(t)
            self.state.record_trade(t["net_bps"], ts, t["side"], t["exit_reason"])
            self.journal.log_trade(t)
            if self.executor:
                self.executor.settle(t["id"], t["exit_reason"])
            if t["exit_reason"] != "agent_close":        # closed by code (stop / target / time): the model is called at once
                self.closed_pending.append(t)
                self.trig.wake[:] = [w for w in self.trig.wake if w.get("trade") != t["id"]]
        for p in self.agent_book.cancelled:           # stale-signal gate: the entry never filled
            self._open_ver.pop(p["id"], None)
            print(f"[{self.agent}/{self.cfg.symbol}] entry {p['id']} cancelled: price moved more than {self.cfg.max_stale_bps:g} bps since the call", flush=True)
            if self.executor:
                try:
                    self.executor.settle(p["id"], "stale_cancel")
                except Exception as e:
                    print(f"[{self.agent}] stale cancel on MT5 failed: {type(e).__name__}: {e}", flush=True)
        self.agent_book.cancelled.clear()
        for vb in self.variant_books.values():
            vb.cancelled.clear()
        for books in (self.base_books, self.variant_books):
            for k, b in books.items():
                for t in b.advance(ts, bar):
                    self.journal.log_baseline(k, t, prompt_version=t.get("prompt_version") or self.prompt_version,
                                              arm_id=t.get("arm_id") or arms.arm_id(self.prompt_version, self.gates.active_id))
        if self._cmd:
            self.handle_command(df, i)
        # 2) user Start / Stop states
        if self.mode == "cooling" and self.cool_until is not None and ts >= self.cool_until:
            self._resume()
        if self.mode in ("stopped", "cooling"):
            return
        if self.mode == "stopping" and not self.agent_book.open:      # every trade is closed: now stopped
            self.mode = "stopped"
            self.cool_until = ts + pd.Timedelta(minutes=self.cool_min if self.cool_min is not None else self.cfg.stop_cooldown_min)
            return
        # 3) decisions as of this bar's close
        if self.mode != "running":
            self.closed_pending.clear()                   # no re-entry calls while winding down
        self.closed_pending = [t for t in self.closed_pending
                               if (ts - t["exit_ts"]).total_seconds() / 60 <= self.cfg.closed_call_max_age_min]
        if not self.cfg.dev_mode and not self.health.can_call(ts):                  # backing off / DEGRADED / key problem: no call (probe time not reached)
            return
        if self._stop_pending and self.mode == "stopping":
            return self._stop_call(df, i)
        ctx = build_context(df, i, self.agent_book.open, self.cfg)
        if self.cfg.skip_blocked_calls:
            if self._skip_blocked(ctx, ts):
                return
        else:
            self.trig.entry_blocked = False
        names = self.trig.check(df, i, ctx, self.agent_book.open)
        if self.closed_pending:
            names = self.trig.closed_call(ts, ctx, self.closed_pending, float(bar["close"]), names)
            self.closed_pending = []
        if names:
            self._run_call(df, i, ctx, names)

    SKIP_BLOCKS = ("daily_loss_limit", "cooldown", "total_risk_over_limit", "max_trades_per_day", "outside_session")

    def _skip_blocked(self, ctx, ts):
        """True = do not call the model on this bar: code could not approve ANY new trade right now (cooldown, today's loss
        allowance used up, no budget left for even the smallest stop) and nothing is open, so a call could only ask for an entry
        that is rejected. Trades and results are identical; only wasted calls disappear.
        With an open trade the model is still called to MANAGE it (review calls: adverse / overdue / scheduled / trade wake
        conditions), but every entry-type call is dropped while the block lasts (wake conditions, heartbeat, first call,
        closed_<id> re-entry calls): TriggerEngine.entry_blocked. Before this, an open trade switched the skip off, and the model
        kept asking for entries that came back as total_risk_over_limit because the open trade itself used the budget."""
        b = risk.entry_blocker(self.agent_book.open, self.state, ts, self.cfg, ctx)
        if b is None or b[0] not in self.SKIP_BLOCKS:
            self.blocked = None
            self.trig.entry_blocked = False
            return False
        self.closed_pending.clear()          # a closed_<id> call could only ask for a re-entry that code would reject
        has_open = bool(self.agent_book.open)
        self.trig.entry_blocked = has_open
        if self.blocked != b[1]:
            print(f"[{self.agent}/{self.cfg.symbol}] new entries blocked: {b[1]}; "
                  + ("entry calls paused, reviews of open trades continue" if has_open else "model calls paused")
                  + " until it clears", flush=True)
        self.blocked = b[1]
        return not has_open

    def finish(self):
        rep = build_report(self.run_id, self.agent_book.trades,
                           {k: b.trades for k, b in self.base_books.items() if k != "always_wait"},
                           self.decisions, self.meta, self.cfg,
                           variant_trades={k: b.trades for k, b in self.variant_books.items()})
        return rep, write_report(rep, self.cfg.report_dir, symbol=self.cfg.symbol, agent=self.agent, section_id=self.section_id)


def agent_roster(cfg, names=None):
    """agents that trade this symbol: AGENTn_STOCK in .env limits an agent to one symbol (default: all symbols)"""
    return [a for a in cfg.agents if (not names or a[0] in names)
            and AGENT_OPTS.get(a[0], {}).get("stock") in (None, "", cfg.symbol)]


class MultiShadowRunner:
    """N agents (one model each) on the same bars. Every agent has its OWN book, journal, daily-loss
    state, trigger budget, baselines and (with --execute-demo) its own MT5 magic number. Nothing is
    shared between agents except the market data, so an agent only ever sees its own trades."""

    def __init__(self, cfg=CFG, run_id=None, names=None, provider=None, model=None, executors=None):
        self.cfg = cfg
        self.base_id = run_id or time.strftime("%Y%m%d_%H%M%S")
        roster = agent_roster(cfg, names)
        if names and any(n not in [a[0] for a in cfg.agents] for n in names):
            raise ValueError(f"unknown agent in {names}; known: {[a[0] for a in cfg.agents]}")
        self.agents = {}
        for idx, (name, prov, mid) in enumerate(roster):
            c = replace(cfg, agent_name=name, provider=provider or prov, model_id=model or (f"stub-{name}" if provider == "stub" else mid),
                        magic=cfg.magic + idx)
            ex = (executors or {}).get(name)
            self.agents[name] = ShadowRunner(c, self.base_id, executor=ex, agent_name=name)

    # ---- dashboard Start / Stop for this symbol (the HTTP thread only sets a flag; the main thread acts on it)
    def request(self, action, agent=None):
        """action start | stop for every agent of this symbol, or only for `agent` (the per-model On / Off button)"""
        if action not in ("start", "stop"):
            return False
        if agent is not None and agent not in self.agents:
            return False
        for n, r in self.agents.items():
            if (agent is None or n == agent) and not (action == "start" and not r.enabled):
                r._cmd = action
        return True

    def handle_commands(self, df):
        for name, r in self.agents.items():
            if r._cmd:
                try:
                    r.handle_command(df, len(df) - 1)
                except Exception as e:
                    print(f"[{name}] command error: {type(e).__name__}: {e}")

    def status(self):
        modes = {n: r.mode for n, r in self.agents.items()}
        vals = set(modes.values())
        state = ("stopping" if "stopping" in vals else "running" if "running" in vals
                 else "cooling" if "cooling" in vals else "stopped")
        cool = [r.cool_until for r in self.agents.values() if r.cool_until is not None]
        return {"state": state, "agents": modes, "blocked": {n: r.blocked for n, r in self.agents.items() if r.blocked},
                "open": sum(len(r.agent_book.open) for r in self.agents.values()),
                "cool_until": int(max(cool).value // 10 ** 9) if cool else None,
                "pending": any(r._cmd for r in self.agents.values())}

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
        lp = os.path.join(self.cfg.report_dir, f"{store.safe(self.cfg.symbol.lower())}_leaderboard.md")   # one file per symbol
        with open(lp, "w", encoding="utf-8") as f:
            f.write("\n".join([f"# Leaderboard {self.cfg.symbol} (run {self.base_id})", "",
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
    """config for one symbol: own block of magic numbers (5+ agents = consecutive numbers). Logs, state and reports
    share the same folders: the symbol is part of every file name."""
    import zlib
    c = base
    if symbol != CFG.symbol:
        c = replace(c, magic=base.magic + 5 * (1 + zlib.crc32(symbol.encode()) % 1000))
    cost, stretch = settings.get(symbol, (None, None))
    c = replace(c, symbol=symbol, contract_size=dict(base.contract_sizes).get(symbol, base.contract_size))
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
    skipped = [s for s in symbols if s in base.inactive_symbols]
    if skipped:
        print(f"[config] inactive in .env (BTCUSD / GOLD = inactive), NOT loaded: {skipped}")
    symbols = [s for s in symbols if s not in base.inactive_symbols]
    if not symbols:
        ap.error("no active symbol: set BTCUSD=active in .env")
    if a.source != "mt5" or a.single:          # synthetic/csv replay and the old single mode: first symbol only
        symbols = symbols[:1]
    if len(symbols) == 1 and (a.cost_bps or a.stretch_bps):
        c0, s0 = settings.get(symbols[0], (None, None))
        settings[symbols[0]] = (a.cost_bps or c0, a.stretch_bps or s0)
    rid = time.strftime("%Y%m%d_%H%M%S")
    import hashlib
    from config import PROMPT_VERSION
    print(f"[run] prompt {PROMPT_VERSION} | experiment {base.experiment_id or '-'} | config {hashlib.sha1(repr(base).encode()).hexdigest()[:8]}"
          f" | risk/trade ${base.risk_per_trade_usd:g} | stops {base.min_stop_bps:g}-{base.max_stop_bps:g} bps | all agents start STOPPED (press Start)")
    if base.frozen_prompt_version and base.frozen_prompt_version != PROMPT_VERSION:
        print(f"[run] WARNING: prompt {PROMPT_VERSION} is NOT the frozen version {base.frozen_prompt_version}: results are not comparable")
    print(f"[run] symbols ACTIVE: {list(symbols)} | INACTIVE (.env): {list(base.inactive_symbols) or '-'}")
    if any(str(sy).upper().startswith("GOLD") for sy in symbols):
        print("[run] WARNING: gold values in config.symbols (cost 3.0, stretch 8.0) and contract size 100 are PLACEHOLDERS, unverified")
    names = [x.strip() for x in a.agents.split(",")] if a.agents else None
    markets = {}                                # symbol -> dict(cfg, r, df, last, executors)
    for k, sym in enumerate(symbols):
        cfg = symbol_cfg(base, sym, settings)
        executors = {}
        if a.single:
            ex = None
            if a.execute_demo:
                from executor import DemoExecutor
                ex = DemoExecutor(cfg, rid, agent="single", section_id=rid); executors = {"single": ex}
            r = ShadowRunner(cfg, run_id=rid, executor=ex)
        else:
            if a.execute_demo:                  # one executor per agent AND symbol, each with its own magic number
                from executor import DemoExecutor
                for idx, (name, _, _) in enumerate(agent_roster(cfg, names)):
                    executors[name] = DemoExecutor(replace(cfg, magic=cfg.magic + idx), f"{rid}_{name}", agent=name, section_id=rid)
            r = MultiShadowRunner(cfg, rid, names=names, provider=a.provider, model=a.model, executors=executors)
        df = load(a, cfg)
        markets[sym] = dict(cfg=cfg, r=r, df=df, last=df.index[-1], executors=executors)
        print(f"[{sym}] agents={'single' if a.single else list(r.agents)} | cost {cfg.round_trip_cost_bps} bps | "
              f"stretch {cfg.stretch_bps} bps | hedge={'ON' if cfg.hedge_enabled else 'off'} | "
              f"demo orders={'ON' if executors else 'off (shadow only)'}")
    runs_file = os.path.join(base.log_dir, "runs.jsonl")      # when this run started and how long it has been running
    t_start = time.time()

    commit = arms.git_commit()                                # once: None when there is no git repo

    def enabled_agents():
        out = []
        for m in markets.values():
            for n, ag in ({"single": m["r"]} if a.single else m["r"].agents).items():
                if ag.enabled and n not in out:
                    out.append(n)
        return out

    def save_run():
        try:                                                   # a logging failure never stops the live loop
            store.upsert(runs_file, rid, {"started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t_start)),
                                          "ended": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": int(time.time() - t_start),
                                          "symbols": list(markets), "dev_mode": bool(base.dev_mode), "git_commit": commit,
                                          "agents": enabled_agents()})
        except Exception as e:
            print(f"[run] could not write runs.jsonl: {type(e).__name__}: {e}", flush=True)
    save_run()
    hub = None
    if a.dashboard:
        from dashboard import Hub
        hub = Hub(started=t_start)
        hub.inactive = list(base.inactive_symbols)
        for sym, m in markets.items():
            hub.add(sym, m["r"].agents if not a.single else {"single": m["r"]}, m["cfg"], rid,
                    runner=None if a.single else m["r"])
            hub.update(sym, m["df"])
        hub.start(a.port)
    if a.live:
        print(f"live on {list(markets)}; Ctrl-C to stop and write the reports")
        last_report = time.time()
        feed_errs = {sym: 0 for sym in markets}          # consecutive feed errors per symbol
        try:
            from data import mt5_session
            mt5_session.ensure()                          # connect ONCE; the session stays open for the whole run
            print(f"[mt5] connected: {mt5_session.account_text()}")
        except Exception as e:
            print(f"[mt5] initial connect failed ({e}); will retry in the loop")
        try:
            while True:
                for _ in range(20):                      # poll MT5 every 20 s, but react to Start / Stop at once
                    time.sleep(1)
                    for m in markets.values():
                        if not a.single and any(r._cmd for r in m["r"].agents.values()):
                            m["r"].handle_commands(m["df"])
                for sym, m in markets.items():
                    try:
                        df = mt5_feed.from_mt5(WARMUP + 200, symbol=sym)
                    except Exception as e:
                        feed_errs[sym] += 1
                        n = feed_errs[sym]
                        if n == 1 or n % base.feed_error_print_every == 0:
                            print(f"[{sym}] feed error (#{n} in a row), retrying:", e)
                        time.sleep(base.feed_error_wait_s)
                        continue
                    if feed_errs[sym]:
                        print(f"[{sym}] feed recovered after {feed_errs[sym]} errors")
                        feed_errs[sym] = 0
                    for ex in m["executors"].values():       # retry any demo close that failed earlier
                        try: ex.retry_pending()
                        except Exception as e: print(f"[{sym}] retry_pending error: {e}")
                    for i in range(len(df)):
                        if df.index[i] > m["last"]:
                            try:
                                m["r"].step(df, i)
                            except Exception as e:      # one symbol failing never stops the other
                                print(f"[{sym}] step error: {type(e).__name__}: {e}")
                            m["last"] = df.index[i]
                    m["df"] = df
                    if not a.single:
                        m["r"].handle_commands(df)          # dashboard Start / Stop
                    if hub:
                        hub.update(sym, df)
                save_run()
                if time.time() - last_report > 3600:
                    for m in markets.values(): m["r"].finish()
                    last_report = time.time()
        except KeyboardInterrupt:
            pass
        finally:
            save_run()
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
