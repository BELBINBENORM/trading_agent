"""Event checks that wake the agent. Pure functions of bars up to i.

trigger_mode="move" (default): CODE watches the last N minutes. A move much bigger than that symbol's own
normal N-minute move wakes the model for an ENTRY call. An open trade that goes against the prediction
(adverse) or runs past the model's expected time (overdue) wakes it for a REVIEW call.
trigger_mode="legacy": the old stretch / volatility / level / session events.
"""
import numpy as np
import pandas as pd
from config import CFG
from context import ema, key_levels


class TriggerEngine:
    def __init__(self, cfg=CFG):
        self.cfg = cfg
        self.last_fire = None
        self.fired_today = {}
        self.fired_hour = {}
        self.rev = {}
        self.armed = True
        self.first_ts = None
        self.status = {}

    def _news(self, ts):
        for s, e in self.cfg.news_windows_utc:
            if pd.Timestamp(s) <= ts <= pd.Timestamp(e):
                return True
        return False

    def check(self, df, i, ctx, open_positions=None) -> list:
        if self.cfg.trigger_mode == "legacy":
            return self._legacy(df, i, ctx, open_positions)
        return self._move_mode(df, i, ctx, open_positions)

    # ---------------------------------------------------------------- move mode
    def _move(self, df, i):
        cfg, w = self.cfg, self.cfg.move_window_min
        c = df["close"].iloc[max(0, i - cfg.move_lookback_min - w): i + 1].to_numpy(dtype=float)
        if len(c) < w + 200:
            return None, None
        r = (c[w:] / c[:-w] - 1.0) * 1e4
        return float(r[-1]), float(np.sqrt(np.mean(r ** 2)))

    def _reviews(self, ts, px, open_positions):
        cfg, out = self.cfg, []
        for p in (open_positions or []):
            if p.get("entry_px") is None or p.get("stop_px") is None:      # entry not filled yet
                continue
            st = self.rev.setdefault(p["id"], {"n": 0, "last": None})
            if st["n"] >= cfg.review_max_per_position:
                continue
            if st["last"] is not None and (ts - st["last"]).total_seconds() / 60 < cfg.review_gap_min:
                continue
            sgn = 1 if p["side"] == "long" else -1
            pnl = sgn * (px / p["entry_px"] - 1.0) * 1e4
            stop_bps = abs(p["entry_px"] - p["stop_px"]) / p["entry_px"] * 1e4
            age = (ts - p["opened_at"]).total_seconds() / 60
            if pnl <= -cfg.review_adverse_frac * stop_bps:
                out.append(("adverse", p["id"]))
            elif age >= (p.get("expected_min") or p["horizon_min"]):
                out.append(("overdue", p["id"]))
            elif p.get("next_check_at") is not None and ts >= p["next_check_at"]:
                out.append(("scheduled", p["id"]))
        return out

    def _move_mode(self, df, i, ctx, open_positions):
        cfg = self.cfg
        ts = df.index[i]
        px = float(df["close"].iloc[i])
        move, sigma = self._move(df, i)
        ctx["move_bps"], ctx["move_sigma_bps"], ctx["move_trigger"] = move, sigma, False
        if self.first_ts is None:
            self.first_ts = ts
        entry = []
        if move is not None:
            thr = max(cfg.move_mult * sigma, cfg.move_min_bps)
            if not self.armed and abs(move) < cfg.move_rearm_frac * thr:
                self.armed = True
            if self.armed and abs(move) >= thr:
                entry.append("move_up" if move > 0 else "move_down")
        ref = self.last_fire if self.last_fire is not None else self.first_ts
        if not entry and cfg.heartbeat_min > 0 and (ts - ref).total_seconds() / 60 >= cfg.heartbeat_min:
            entry.append("heartbeat")
        reviews = self._reviews(ts, px, open_positions)
        day, hour = ts.date(), ts.floor("h")
        used = self.fired_today.get(day, 0)
        cool_left = 0.0 if self.last_fire is None else max(0.0, cfg.trigger_cooldown_min - (ts - self.last_fire).total_seconds() / 60)
        self.status = dict(ts=str(ts), move=move, sigma=sigma, thr=(max(cfg.move_mult * sigma, cfg.move_min_bps) if move is not None else None),
                           armed=self.armed, calls_hour=self.fired_hour.get(hour, 0), calls_day=used,
                           cooldown_left_min=cool_left, open=len(open_positions or []))
        if entry and (used >= cfg.max_triggers_per_day
                      or self.fired_hour.get(hour, 0) >= cfg.max_calls_per_hour
                      or (self.last_fire is not None
                          and (ts - self.last_fire).total_seconds() / 60 < cfg.trigger_cooldown_min)):
            entry = []                                     # entry limits hit (the move may still be there later)
        if reviews and used >= cfg.max_triggers_per_day + cfg.review_reserve_calls:
            reviews = []
        if not entry and not reviews:
            return []
        if entry:
            self.last_fire = ts
            self.fired_hour[hour] = self.fired_hour.get(hour, 0) + 1
            ctx["move_trigger"] = True
            if entry[0] != "heartbeat":
                self.armed = False                         # needs the move to fade before it can fire again
        for kind, pid in reviews:
            self.rev[pid]["n"] += 1
            self.rev[pid]["last"] = ts
        self.fired_today[day] = used + 1
        return entry + [f"{k}_{pid}" for k, pid in reviews]

    # ---------------------------------------------------------------- legacy mode
    def _legacy(self, df, i, ctx, open_positions=None) -> list:
        """Return list of trigger names (empty = do not wake the agent)."""
        cfg = self.cfg
        ts = df.index[i]
        names = []
        if abs(ctx["stretch_bps_ema100"]) >= cfg.stretch_bps:
            names.append("stretch")
        if ctx["volatility_pctile"] >= cfg.vol_spike_pctile:
            names.append("vol_spike")
        elif ctx["volatility_pctile"] <= cfg.vol_squeeze_pctile:
            names.append("vol_squeeze")
        for k, d in ctx["levels_distance_bps"].items():
            if abs(d) <= cfg.level_touch_bps:
                names.append(f"level_{k}")
        hhmm = ts.strftime("%H:%M")
        if hhmm in cfg.session_opens_utc:
            names.append("session_open")
        if self._news(ts):
            names.append("news_window")
        for p in (open_positions or []):
            if (ts - p["opened_at"]).total_seconds() / 60 >= p["horizon_min"] * 0.5 and not p.get("reviewed"):
                names.append(f"review_{p['id']}")
        if not names:
            return []
        # rate limit / call budget
        day = ts.date()
        if self.fired_today.get(day, 0) >= cfg.max_triggers_per_day:
            return []
        if self.last_fire is not None and (ts - self.last_fire).total_seconds() / 60 < cfg.trigger_cooldown_min:
            return []
        self.last_fire = ts
        self.fired_today[day] = self.fired_today.get(day, 0) + 1
        return names
