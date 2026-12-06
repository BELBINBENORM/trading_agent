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
        self.wake = []          # conditions the model asked for (list shared with the runner)
        self.last_any = None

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
        """(latest N-minute move in bps, normal N-minute move in bps).
        Normal = median-based (robust) so a few spikes or a feed gap cannot inflate it. Windows that span
        missing bars are ignored, and no signal is given while the latest window itself spans a gap."""
        cfg, w = self.cfg, self.cfg.move_window_min
        lo = max(0, i - cfg.move_lookback_min - w)
        c = df["close"].iloc[lo: i + 1].to_numpy(dtype=float)
        if len(c) < w + 200:
            return None, None
        idx = df.index[lo: i + 1]
        mins = np.asarray((idx - idx[0]).total_seconds(), dtype=float) / 60.0      # independent of the datetime unit
        ok = np.isclose(mins[w:] - mins[:-w], w)
        if not ok[-1]:
            return None, None
        r = (c[w:] / c[:-w] - 1.0) * 1e4
        rr = np.abs(r[ok])
        if len(rr) < 200:
            return None, None
        return float(r[-1]), float(np.median(rr) / 0.6745)

    def _thr(self, sigma):
        cfg = self.cfg
        return min(max(cfg.move_mult * sigma, cfg.move_min_bps), cfg.move_max_bps)

    def _reviews(self, ts, px, open_positions):
        """(kind, position id, note) for open trades that need a review call."""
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
                out.append(("adverse", p["id"], f"trade {p['id']} is {pnl:+.1f} bps, {abs(pnl) / stop_bps * 100:.0f}% of the way to its stop"))
            elif age >= (p.get("expected_min") or p["horizon_min"]):
                out.append(("overdue", p["id"], f"trade {p['id']} is past its expected close time ({age:.0f} min old, now {pnl:+.1f} bps)"))
            elif p.get("next_check_at") is not None and ts >= p["next_check_at"]:
                out.append(("scheduled", p["id"], f"trade {p['id']}: the check time you asked for has come (now {pnl:+.1f} bps)"))
        return out

    def _wake_hits(self, ts, px, df, i, open_positions):
        """Conditions the MODEL asked for (self.wake, set by the runner). Expired ones are dropped here."""
        cfg, hits = self.cfg, []
        pos = {p["id"]: p for p in (open_positions or []) if p.get("entry_px") is not None}
        keep = []
        for w in self.wake:
            if w.get("expires") is not None and ts >= w["expires"]:
                continue
            t, v, hit = w["type"], w.get("value"), False
            if t == "price_above":
                hit = px >= v
            elif t == "price_below":
                hit = px <= v
            elif t == "after_minutes":
                hit = ts >= w["at"]
            elif t == "move_bps":
                k = int(w.get("window_min") or 10)
                if i >= k:
                    hit = abs((px / float(df["close"].iloc[i - k]) - 1) * 1e4) >= v
            else:
                for pid, p in pos.items():
                    if w.get("trade") not in (None, pid):
                        continue
                    sgn = 1 if p["side"] == "long" else -1
                    pnl = sgn * (px / p["entry_px"] - 1) * 1e4
                    if t == "trade_pnl_below_bps":
                        hit = hit or pnl <= v
                    elif t == "trade_pnl_above_bps":
                        hit = hit or pnl >= v
                    elif t == "near_target" and p.get("target_px"):
                        hit = hit or abs(p["target_px"] / px - 1) * 1e4 <= v
                    elif t == "near_stop":
                        hit = hit or abs(p["stop_px"] / px - 1) * 1e4 <= v
            if hit:
                hits.append(w)
            else:
                keep.append(w)
        return hits, keep

    def _move_mode(self, df, i, ctx, open_positions):
        cfg = self.cfg
        ts = df.index[i]
        px = float(df["close"].iloc[i])
        move, sigma = self._move(df, i)
        ctx["move_bps"] = None if move is None else round(move, 1)
        ctx["move_sigma_bps"] = None if sigma is None else round(sigma, 1)
        ctx["move_trigger"] = False
        if self.first_ts is None:
            self.first_ts = ts
        notes, entry = [], []
        thr = None
        if move is not None:
            thr = self._thr(sigma)
            if not self.armed and abs(move) < cfg.move_rearm_frac * thr:
                self.armed = True
            if self.armed and abs(move) >= thr:
                entry.append("move_up" if move > 0 else "move_down")
                notes.append(f"price moved {move:+.1f} bps in {cfg.move_window_min} minutes (normal {sigma:.1f}, trigger level {thr:.1f})")
        ref = self.last_any if self.last_any is not None else self.first_ts
        reviews = self._reviews(ts, px, open_positions)
        wake_hits, wake_keep = ([], list(self.wake)) if not self.wake else self._wake_hits(ts, px, df, i, open_positions)
        heartbeat = (not entry and not wake_hits and cfg.heartbeat_min > 0
                     and (ts - ref).total_seconds() / 60 >= cfg.heartbeat_min)
        day, hour = ts.date(), ts.floor("h")
        used = self.fired_today.get(day, 0)
        cool_left = 0.0 if self.last_fire is None else max(0.0, cfg.trigger_cooldown_min - (ts - self.last_fire).total_seconds() / 60)
        self.status = dict(ts=str(ts), move=move, sigma=sigma, thr=thr, armed=self.armed,
                           calls_hour=self.fired_hour.get(hour, 0), calls_day=used, cooldown_left_min=cool_left,
                           open=len(open_positions or []),
                           wake=[f"{w['type']} {w.get('value')}" + (f" ({w['why']})" if w.get("why") else "") for w in self.wake])
        budget_ok = used < cfg.max_triggers_per_day and self.fired_hour.get(hour, 0) < cfg.max_calls_per_hour
        if entry and (not budget_ok or cool_left > 0):
            entry = []                                     # entry limits hit (the move may still be there later)
            notes = []
        gap_ok = self.last_any is None or (ts - self.last_any).total_seconds() / 60 >= cfg.wake_gap_min
        if wake_hits and not (budget_ok and gap_ok):
            wake_keep += wake_hits                         # not now: keep them for a later bar
            wake_hits = []
        if heartbeat and not budget_ok:
            heartbeat = False
        if reviews and used >= cfg.max_triggers_per_day + cfg.review_reserve_calls:
            reviews = []
        if not entry and not reviews and not wake_hits and not heartbeat:
            return []
        names = list(entry)
        if entry:
            self.last_fire = ts
            ctx["move_trigger"] = True
            self.armed = False                             # needs the move to fade before it can fire again
        for w in wake_hits:
            names.append(f"wake_{w['type']}")
            notes.append(f"you asked to be woken: {w['type']} {w.get('value')}" + (f" - your reason: {w['why']}" if w.get("why") else ""))
        if heartbeat:
            names.append("heartbeat")
            notes.append(f"routine check: nothing woke you for {cfg.heartbeat_min} minutes")
        for kind, pid, note in reviews:
            self.rev[pid]["n"] += 1
            self.rev[pid]["last"] = ts
            names.append(f"{kind}_{pid}")
            notes.append(note)
        if entry or wake_hits or heartbeat:
            self.fired_hour[hour] = self.fired_hour.get(hour, 0) + 1
        self.fired_today[day] = used + 1
        self.last_any = ts
        self.wake[:] = wake_keep                           # fired conditions are consumed
        ctx["call_notes"] = notes
        return names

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
