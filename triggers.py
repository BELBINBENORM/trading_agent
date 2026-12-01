"""Event checks that wake the agent. Pure functions of bars up to i."""
import pandas as pd
from config import CFG
from context import ema, key_levels


class TriggerEngine:
    def __init__(self, cfg=CFG):
        self.cfg = cfg
        self.last_fire = None
        self.fired_today = {}

    def _news(self, ts):
        for s, e in self.cfg.news_windows_utc:
            if pd.Timestamp(s) <= ts <= pd.Timestamp(e):
                return True
        return False

    def check(self, df, i, ctx, open_positions=None) -> list:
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
