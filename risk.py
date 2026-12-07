"""Portfolio-level risk gate. Code only; the agent cannot override it."""
import json
import os
from datetime import date
from dataclasses import replace

import pandas as pd

from agent import Decision
from config import CFG


class DailyState:
    """Persisted to a file so the daily loss limit survives restarts."""

    def __init__(self, cfg=CFG, path=None, section_id=None):
        self.cfg = cfg
        self.section_id = section_id
        os.makedirs(cfg.state_dir, exist_ok=True)
        self.path = path or os.path.join(cfg.state_dir, "daily_state.json")
        self.s = {"day": None, "realised_bps": 0.0, "consec_losses": 0, "cooldown_until": None, "halted": False,
                  "stopouts": []}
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
            self.s.update(day=d, realised_bps=0.0, halted=False)  # cooldown/consec persist across days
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


def stop_bps_from(decision: Decision, price: float, cfg=CFG) -> float:
    raw = abs(decision.invalidation_price / price - 1) * 1e4 if decision.invalidation_price > 0 else cfg.max_stop_bps
    return min(max(raw, cfg.min_stop_bps), cfg.max_stop_bps)


def open_risk_bps(p) -> float:
    """bps still at risk on an open trade = distance from entry to its CURRENT stop on the losing side.
    A trailing / tightened stop that already locks profit leaves 0 risk, so it no longer blocks an overlapping trade.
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
    if state.in_cooldown(ts):
        return False, "cooldown", decision, None
    if state.reentry_blocked(decision, ts):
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
    sb = stop_bps_from(decision, px, cfg)
    open_risk = sum(open_risk_bps(p) for p in open_positions)
    budget = cfg.daily_loss_limit_bps + state.s["realised_bps"]
    if open_risk + sb > budget:
        return False, "total_risk_over_limit", decision, None
    hz = int(min(max(decision.horizon_min, cfg.min_horizon_min), cfg.max_hold_min))
    return True, "ok", replace(decision, horizon_min=hz), sb
