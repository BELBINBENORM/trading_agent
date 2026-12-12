"""Portfolio-level risk gate. Code only; the agent cannot override it."""
import json
import math
import os
from datetime import date
from dataclasses import replace

import pandas as pd

from agent import Decision
from config import CFG
from gates import hours_allowed


class DailyState:
    """Persisted to a file so the daily loss limit survives restarts."""

    def __init__(self, cfg=CFG, path=None, section_id=None):
        self.cfg = cfg
        self.section_id = section_id
        os.makedirs(cfg.state_dir, exist_ok=True)
        self.path = path or os.path.join(cfg.state_dir, "daily_state.json")
        self.s = {"day": None, "realised_bps": 0.0, "consec_losses": 0, "cooldown_until": None, "halted": False,
                  "stopouts": [], "entries_today": 0}
        if os.path.exists(self.path):
            try:
                self.s = json.load(open(self.path))
            except Exception:
                pass

    def _save(self):
        if self.section_id is not None:
            self.s["section_id"] = self.section_id
        json.dump(self.s, open(self.path, "w"))

    def roll(self, ts):
        d = str(ts.date())
        if self.s["day"] != d:
            self.s.update(day=d, realised_bps=0.0, halted=False, entries_today=0)  # cooldown/consec persist across days
            self._save()

    def record_entry(self, ts):
        """a new trade was opened: counts toward cfg.max_trades_per_day"""
        self.roll(ts)
        self.s["entries_today"] = int(self.s.get("entries_today", 0)) + 1
        self._save()

    def record_trade(self, net_bps, ts, side=None, exit_reason=None):
        self.roll(ts)
        if side and exit_reason == "stop" and net_bps < 0:       # a losing CODE stop-out (feeds the re-entry guard)
            self.s.setdefault("stopouts", []).append([pd.Timestamp(ts).isoformat(), side])
            self.s["stopouts"] = self.s["stopouts"][-20:]
        self.s["realised_bps"] += net_bps
        self.s["consec_losses"] = self.s["consec_losses"] + 1 if net_bps < 0 else 0
        if self.s["consec_losses"] >= self.cfg.cooldown_after_losses:
            self.s["cooldown_until"] = (ts + pd.Timedelta(minutes=self.cfg.cooldown_minutes)).isoformat()
            self.s["consec_losses"] = 0
        if self.s["realised_bps"] <= -self.cfg.daily_loss_limit_bps:
            self.s["halted"] = True
        self._save()

    def reentry_blocked(self, decision, ts):
        """True when this new trade must be rejected: N losing code stop-outs in the same direction within the
        window, and the new trade is not confident (>= reentry_min_conf) with a thesis that says what changed."""
        c = self.cfg
        lo = pd.Timestamp(ts) - pd.Timedelta(minutes=c.reentry_window_min)
        n = sum(1 for t, sd in self.s.get("stopouts", []) if sd == decision.action and pd.Timestamp(t) >= lo)
        if n < c.reentry_stopouts:
            return False
        th = (decision.thesis or "").lower() + " "
        says_changed = len(th.strip()) >= c.reentry_thesis_min_chars and any(w in th for w in c.reentry_thesis_words)
        return not (decision.confidence >= c.reentry_min_conf and says_changed)

    def in_cooldown(self, ts):
        cu = self.s.get("cooldown_until")
        return bool(cu) and ts < pd.Timestamp(cu)


def _raw_stop_bps(decision, price, cfg):
    return abs(decision.invalidation_price / price - 1) * 1e4 if decision.invalidation_price > 0 else cfg.max_stop_bps


def stop_bps_from(decision: Decision, price: float, cfg=CFG, ctx=None) -> float:
    """stop = clamp(max(model stop, vol floor), min_stop, max_stop); vol floor = vol_stop_mult x 60-min realised vol"""
    if cfg.dev_mode:                          # developer mode: no stop gate, the model's own stop is used as it is
        return _raw_stop_bps(decision, price, cfg)
    floor = cfg.vol_stop_mult * float((ctx or {}).get("realized_vol_60m_bps") or 0.0)
    return min(max(_raw_stop_bps(decision, price, cfg), floor, cfg.min_stop_bps), usable_max_stop_bps(price, cfg))


def usable_max_stop_bps(price: float, cfg=CFG) -> float:
    """widest stop (bps) that the smallest lot can still carry inside the per-trade risk budget, never above cfg.max_stop_bps.
    A wider stop used to be rejected as min_lot_exceeds_risk (BTC at 50.8k: a 0.01 lot at 60 bps risks about $3.05 > $3);
    now the gate narrows it to this value instead. Never below cfg.min_stop_bps."""
    cap = cfg.risk_per_trade_usd / (cfg.volume_min * cfg.contract_size * price) * 1e4 * 0.995
    return max(cfg.min_stop_bps, min(cfg.max_stop_bps, cap))


def min_possible_stop_bps(price: float, ctx: dict, cfg=CFG) -> float:
    """the smallest stop (bps) the gate can end up with for ANY proposal: max(min_stop, volatility floor), capped by what the smallest lot can carry"""
    if cfg.dev_mode:
        return 0.0
    floor = cfg.vol_stop_mult * float((ctx or {}).get("realized_vol_60m_bps") or 0.0)
    return min(max(cfg.min_stop_bps, floor), usable_max_stop_bps(price, cfg))


def entry_blocker(open_positions: list, state, ts, cfg, ctx: dict):
    """Why NO new trade can be approved right now, whatever the model proposes: (code, text), or None when entries are open.
    Same checks and order as gate() for everything that does not depend on the proposal itself (so not re-entry guard, hedge,
    averaging down, target or stop prices)."""
    state.roll(ts)
    if state.s["halted"]:
        return "daily_loss_limit", "today's loss limit is used up (resets at 00:00 UTC)"
    if state.in_cooldown(ts) and not cfg.dev_mode:
        return "cooldown", f"cooldown until {str(state.s.get('cooldown_until'))[11:16]} UTC (after {cfg.cooldown_after_losses} losing trades in a row)"
    if cfg.max_trades_per_day and not cfg.dev_mode and int(state.s.get("entries_today", 0)) >= cfg.max_trades_per_day:
        return "max_trades_per_day", f"{state.s.get('entries_today', 0)} trades opened today, the maximum is {cfg.max_trades_per_day}"
    if not cfg.dev_mode and not hours_allowed(cfg.session_hours_utc, ts.hour):
        return "outside_session", f"entries only in UTC hours {cfg.session_hours_utc}"
    if ctx["spread_bps"] > cfg.max_spread_bps:
        return "spread_too_wide", f"spread {ctx['spread_bps']:g} bps is above the {cfg.max_spread_bps:g} bps limit"
    if in_news_window(ts, cfg) and not cfg.allow_news_entries:
        return "news_window", "news window"
    if len(open_positions) >= cfg.max_open_positions:
        return "max_positions", f"{len(open_positions)} positions open, the maximum is {cfg.max_open_positions}"
    lo = min_possible_stop_bps(ctx["price"], ctx, cfg)
    left = cfg.daily_loss_limit_bps + state.s["realised_bps"] - sum(open_risk_bps(p) for p in open_positions)
    if lo > left:
        return "total_risk_over_limit", f"today's loss allowance left ({max(left, 0):.0f} bps) is below the smallest stop ({lo:.0f} bps)"
    return None


def stop_source(decision: Decision, price: float, cfg=CFG, ctx=None) -> str:
    """who set the stop: model (its own stop was used), vol_floor (volatility floor widened it), clamp (min/max limit)"""
    raw = _raw_stop_bps(decision, price, cfg)
    if cfg.dev_mode:
        return "model"
    floor = cfg.vol_stop_mult * float((ctx or {}).get("realized_vol_60m_bps") or 0.0)
    if cfg.min_stop_bps <= raw <= cfg.max_stop_bps and raw >= floor:
        return "model"
    return "vol_floor" if floor > raw and floor >= cfg.min_stop_bps and floor <= cfg.max_stop_bps else "clamp"


def lots_for(stop_bps: float, price: float, cfg=CFG):
    """lots so that a stop-out loses about cfg.risk_per_trade_usd (rounded DOWN to the volume step, capped).
    None when even the minimum volume risks more than the budget (e.g. gold at 0.01 lot)."""
    per_lot = price * stop_bps / 1e4 * cfg.contract_size
    if per_lot <= 0:
        return None
    lots = math.floor(cfg.risk_per_trade_usd / per_lot / cfg.volume_step + 1e-9) * cfg.volume_step
    if lots < cfg.volume_min - 1e-12:
        return None
    return round(min(lots, cfg.size_hard_cap_lots), 8)


def open_risk_bps(p) -> float:
    """bps still at risk on an open trade = distance from entry to its CURRENT stop on the losing side.
    A stop the model tightened past entry (locking profit) leaves 0 risk, so it no longer blocks an overlapping trade.
    A trade not filled yet uses its planned stop distance."""
    if p.get("entry_raw") and p.get("stop_px"):
        sgn = 1 if p["side"] == "long" else -1
        return max(0.0, -sgn * (p["stop_px"] / p["entry_raw"] - 1) * 1e4)
    return p["stop_bps"]


def in_news_window(ts, cfg=CFG):
    return any(pd.Timestamp(s) <= ts <= pd.Timestamp(e) for s, e in cfg.news_windows_utc)


def gate(decision: Decision, ctx: dict, open_positions: list, state: DailyState, ts, cfg=CFG):
    """Returns (approved: bool, reason: str, decision_with_clamped_fields, stop_bps | None)."""
    state.roll(ts)
    if decision.action in ("wait", "close", "update", "hold"):
        return True, "ok", decision, None
    if state.s["halted"]:
        return False, "daily_loss_limit", decision, None
    if state.in_cooldown(ts) and not cfg.dev_mode:
        return False, "cooldown", decision, None
    if cfg.max_trades_per_day and not cfg.dev_mode and int(state.s.get("entries_today", 0)) >= cfg.max_trades_per_day:
        return False, "max_trades_per_day", decision, None
    if not cfg.dev_mode and not hours_allowed(cfg.session_hours_utc, ts.hour):
        return False, "outside_session", decision, None
    if cfg.min_confidence and decision.confidence < cfg.min_confidence:
        return False, "confidence_too_low", decision, None
    if not cfg.dev_mode and state.reentry_blocked(decision, ts):
        return False, "reentry_guard", decision, None
    if ctx["spread_bps"] > cfg.max_spread_bps:
        return False, "spread_too_wide", decision, None
    if in_news_window(ts, cfg) and not cfg.allow_news_entries:
        return False, "news_window", decision, None
    if len(open_positions) >= cfg.max_open_positions:
        return False, "max_positions", decision, None
    side = decision.action
    for p in open_positions:
        if p["side"] == side and p.get("unrealised_bps", 0) < 0:
            return False, "no_averaging_down", decision, None
        if p["side"] != side and not cfg.hedge_enabled:
            return False, "hedge_disabled", decision, None
    px = ctx["price"]
    if side == "long" and decision.invalidation_price >= px:
        return False, "invalidation_wrong_side", decision, None
    if side == "short" and decision.invalidation_price <= px:
        return False, "invalidation_wrong_side", decision, None
    gain_bps = (decision.target_price / px - 1) * 1e4 * (1 if side == "long" else -1)
    if gain_bps <= 0:
        return False, "target_wrong_side", decision, None
    if gain_bps < cfg.min_target_bps:
        return False, "target_too_small", decision, None
    sb = stop_bps_from(decision, px, cfg, ctx)
    if gain_bps < cfg.min_reward_risk * sb:
        return False, "reward_risk_too_low", decision, None
    open_risk = sum(open_risk_bps(p) for p in open_positions)
    budget = cfg.daily_loss_limit_bps + state.s["realised_bps"]
    if open_risk + sb > budget:
        return False, "total_risk_over_limit", decision, None
    lots = lots_for(sb, px, cfg)
    if lots is None:
        return False, "min_lot_exceeds_risk", decision, None
    lots = round(min(lots, cfg.size_hard_cap_lots), 8)       # max lot (per model, default 0.01): fixed cap, never raised after a loss
    hz = int(min(max(decision.horizon_min, cfg.min_horizon_min), cfg.max_hold_min))
    return True, "ok", replace(decision, horizon_min=hz, lots=lots), sb
