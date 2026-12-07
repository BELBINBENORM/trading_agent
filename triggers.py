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
        self.first_done = False   # the first call after start is made without any condition
        self.wake = []          # conditions the model asked for (list shared with the runner)
        self.last_any = None

    def _news(self, ts):
        for s, e in self.cfg.news_windows_utc:
            if pd.Timestamp(s) <= ts <= pd.Timestamp(e):
                return True
        return False

    def check(self, df, i, ctx, open_positions=None) -> list:
        names = (self._legacy(df, i, ctx, open_positions) if self.cfg.trigger_mode == "legacy"
                 else self._move_mode(df, i, ctx, open_positions))
        if not self.first_done:
            # The very first call after start: no trigger, no cooldown, no time rule. The model just looks and decides.
            self.first_done = True
            if "first_call" not in names:
                ts = df.index[i]
                if not names:
                    self.fired_today[ts.date()] = self.fired_today.get(ts.date(), 0) + 1
                    self.last_any = ts
                names = ["first_call"] + list(names)
            ctx["call_notes"] = ["first call after start: nothing woke you. Look at the candles and decide freely: "
                                 "open a trade or not, and tell me when to wake you next"] + list(ctx.get("call_notes") or [])
        return names

    # ---------------------------------------------------------------- call after a code exit
    CLOSE_WHY = {"stop": "its stop-loss was hit", "trail": "its trailing stop was hit (profit locked)",
                 "target": "its target was reached", "horizon": "its maximum hold time ran out"}

    def closed_call(self, ts, ctx, closed, px, names) -> list:
        """Trades closed by CODE (stop, trail, target, time): call the model now with trigger closed_<id>. Ignores the
        minimum gap and the hourly cap, counts toward the daily budget (the review reserve still applies), and clears the
        wake conditions tied to those trades. `names` = what check() already returned for this bar."""
        cfg, notes, cn = self.cfg, [], []
        day = ts.date()
        if not names and self.fired_today.get(day, 0) >= cfg.max_triggers_per_day + cfg.review_reserve_calls:
            return list(names)
        for t in closed:
            pid = t["id"]
            cn.append(f"closed_{pid}")
            self.wake[:] = [w for w in self.wake if w.get("trade") != pid]
            sgn = 1 if t["side"] == "long" else -1
            mv = (px / t["exit_raw"] - 1) * 1e4
            ago = (ts - t["exit_ts"]).total_seconds() / 60
            notes.append(f"your {t['side']} trade {pid} was closed by code: {self.CLOSE_WHY.get(t['exit_reason'], t['exit_reason'])}. "
                         f"Exit price {t['exit_raw']:.2f}, result {t['net_bps']:+.1f} bps net ({t['gross_bps']:+.1f} gross). "
                         f"Since the exit ({ago:.0f} min ago) price moved {mv:+.1f} bps (up = +; {sgn * mv:+.1f} in the direction of "
                         f"your closed trade). Decide: re-enter the same direction, reverse, or wait? "
                         f"Wake conditions tied to {pid} were cleared.")
        if not names:
            self.fired_today[day] = self.fired_today.get(day, 0) + 1
            self.last_any = ts
        ctx["call_notes"] = notes + list(ctx.get("call_notes") or [])
        return cn + list(names)

    # ---------------------------------------------------------------- call after CODE moved a trailing stop
    def trail_call(self, ts, ctx, moved, names, slots=None) -> list:
        """CODE tightened the trailing stop of one or more open trades: call the model now with trigger trail_<id>.
        `moved` = [{id, side, old_stop, new_stop, entry, pnl_bps, locked_bps, peak_bps}]. Like closed_call: ignores any
        minimum gap and the hourly cap, counts toward the daily budget (the review reserve still applies), keeps the wake
        conditions. The note tells the model what moved and asks about the next trade WITHOUT waiting for these to close."""
        cfg, notes, tn = self.cfg, [], []
        day = ts.date()
        if not moved or (not names and self.fired_today.get(day, 0) >= cfg.max_triggers_per_day + cfg.review_reserve_calls):
            return list(names)
        for m in moved:
            tn.append(f"trail_{m['id']}")
            notes.append(f"CODE moved the trailing stop of your {m['side']} trade {m['id']}: {m['old_stop']:,.2f} -> {m['new_stop']:,.2f} "
                         f"(it only tightens; it now locks {m['locked_bps']:+.1f} bps of profit; the trade is {m['pnl_bps']:+.1f} bps, "
                         f"best so far {m['peak_bps']:+.1f}). Decide for this trade: hold, update or close.")
        free = "" if slots is None else f" {slots[0]} of {slots[1]} trade slots are open."
        notes.append("Then decide about the NEXT trade: you do not have to wait for the open trade(s) to close. If you see another "
                     "good setup now (same direction while the open trade is in profit; the gate rejects averaging down), open it as an "
                     f"overlapping trade, or say wait.{free}")
        if not names:
            self.fired_today[day] = self.fired_today.get(day, 0) + 1
            self.last_any = ts
        ctx["call_notes"] = notes + list(ctx.get("call_notes") or [])
        return tn + list(names)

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

    def _cond_rows(self, ts, px, df, i, open_positions, blocked, ref):
        """Every condition that can wake the model (safety + the model's own), with its current value."""
        cfg, rows = self.cfg, []

        def row(src, name, now, need, state):
            rows.append({"src": src, "name": name, "now": now, "need": need, "state": state})

        if cfg.heartbeat_min > 0:
            idle = (ts - ref).total_seconds() / 60
            row("safety", "no call for too long", f"{idle:.0f} min since last call", f">= {cfg.heartbeat_min} min",
                "met" if idle >= cfg.heartbeat_min else f"waiting: {cfg.heartbeat_min - idle:.0f} min left")
        pos = {p["id"]: p for p in (open_positions or []) if p.get("entry_px") is not None}
        for w in self.wake:
            t, v = w["type"], w.get("value")
            nm = f"{t}" + (f" ({w['trade']})" if w.get("trade") else "") + (f" - {w['why']}" if w.get("why") else "")
            if t in ("price_above", "price_below"):
                gap = (v / px - 1) * 1e4
                ok = px >= v if t == "price_above" else px <= v
                row(w.get("src", "model"), nm, f"{px:,.2f}", f"{'>=' if t == 'price_above' else '<='} {v:,.2f}",
                    "met" if ok else f"waiting: {abs(gap):.1f} bps away")
            elif t == "after_minutes":
                left = (w["at"] - ts).total_seconds() / 60
                row(w.get("src", "model"), nm, f"{max(left, 0):.0f} min left", f"{v:g} min after the call", "met" if left <= 0 else "waiting")
            elif t == "move_bps":
                k = int(w.get("window_min") or 10)
                m = abs((px / float(df["close"].iloc[i - k]) - 1) * 1e4) if i >= k else 0.0
                row("model", nm, f"{m:.1f} bps in {k} min", f">= {v:g} bps", "met" if m >= v else f"waiting: {v - m:.1f} bps short")
            else:
                shown = False
                for pid, p in pos.items():
                    if w.get("trade") not in (None, pid):
                        continue
                    sgn = 1 if p["side"] == "long" else -1
                    pnl = sgn * (px / p["entry_px"] - 1) * 1e4
                    if t == "trade_pnl_below_bps":
                        now, need, ok = f"{pid}: {pnl:+.1f} bps", f"<= {v:g} bps", pnl <= v
                    elif t == "trade_pnl_above_bps":
                        now, need, ok = f"{pid}: {pnl:+.1f} bps", f">= {v:g} bps", pnl >= v
                    elif t == "near_target" and p.get("target_px"):
                        d = abs(p["target_px"] / px - 1) * 1e4
                        now, need, ok = f"{pid}: {d:.1f} bps from target", f"<= {v:g} bps", d <= v
                    elif t == "near_stop":
                        d = abs(p["stop_px"] / px - 1) * 1e4
                        now, need, ok = f"{pid}: {d:.1f} bps from stop", f"<= {v:g} bps", d <= v
                    else:
                        continue
                    row("model", nm, now, need, "met" if ok else "waiting")
                    shown = True
                if not shown:
                    row("model", nm, "no matching open trade", f"{v:g}", "waiting")
        for pid, p in pos.items():
            sgn = 1 if p["side"] == "long" else -1
            pnl = sgn * (px / p["entry_px"] - 1) * 1e4
            stop_bps = abs(p["entry_px"] - p["stop_px"]) / p["entry_px"] * 1e4
            age = (ts - p["opened_at"]).total_seconds() / 60
            exp = p.get("expected_min") or p["horizon_min"]
            n = self.rev.get(pid, {}).get("n", 0)
            tag = "" if n < cfg.review_max_per_position else " (review limit used)"
            row("safety", f"trade {pid} going against you{tag}", f"{pnl:+.1f} bps", f"<= {-cfg.review_adverse_frac * stop_bps:.1f} bps",
                "met" if pnl <= -cfg.review_adverse_frac * stop_bps else "waiting")
            row("safety", f"trade {pid} past its expected time{tag}", f"{age:.0f} min old", f">= {exp:.0f} min", "met" if age >= exp else f"waiting: {exp - age:.0f} min left")
        if blocked:
            for r in rows:
                if r["state"] == "met" and r["src"] in ("model", "safety"):
                    r["state"] = f"met, but {blocked}"
        return rows

    def _move_mode(self, df, i, ctx, open_positions):
        """Calls come ONLY from: the first call, the model's own wake conditions, safety (maximum time without a
        call, reviews of open trades). There is no code price-move trigger any more. The 10-minute move is still
        measured and shown to the model as a fact (move_bps)."""
        cfg = self.cfg
        ts = df.index[i]
        px = float(df["close"].iloc[i])
        move, sigma = self._move(df, i)
        ctx["move_bps"] = None if move is None else round(move, 1)
        ctx["move_sigma_bps"] = None if sigma is None else round(sigma, 1)
        ctx["move_trigger"] = False
        if self.first_ts is None:
            self.first_ts = ts
        ref = self.last_any if self.last_any is not None else self.first_ts
        reviews = self._reviews(ts, px, open_positions)
        wake_hits, wake_keep = ([], list(self.wake)) if not self.wake else self._wake_hits(ts, px, df, i, open_positions)
        heartbeat = (not wake_hits and cfg.heartbeat_min > 0 and (ts - ref).total_seconds() / 60 >= cfg.heartbeat_min)
        day, hour = ts.date(), ts.floor("h")
        used = self.fired_today.get(day, 0)
        gap_left = 0.0 if self.last_any is None else max(0.0, cfg.wake_gap_min - (ts - self.last_any).total_seconds() / 60)
        blocked = None
        if used >= cfg.max_triggers_per_day:
            blocked = "daily call budget used"
        elif self.fired_hour.get(hour, 0) >= cfg.max_calls_per_hour:
            blocked = "hourly call cap reached"
        elif gap_left > 0:
            blocked = f"minimum gap between calls ({gap_left:.0f} min left)"
        self.status = dict(ts=str(ts), move=move, sigma=sigma, calls_hour=self.fired_hour.get(hour, 0), calls_day=used,
                           cooldown_left_min=gap_left, open=len(open_positions or []),
                           conditions=self._cond_rows(ts, px, df, i, open_positions, blocked, ref))
        if wake_hits and blocked:
            forced = [w for w in wake_hits if w.get("retry") and used < cfg.max_triggers_per_day + cfg.review_reserve_calls]
            wake_keep += [w for w in wake_hits if w not in forced]      # not now: keep them for a later bar
            wake_hits = forced                                           # a retry after a failed call never waits
        if heartbeat and blocked:
            heartbeat = False
        if reviews and used >= cfg.max_triggers_per_day + cfg.review_reserve_calls:
            reviews = []
        if not reviews and not wake_hits and not heartbeat:
            return []
        names, notes = [], []
        for w in wake_hits:
            names.append(f"wake_{w['type']}")
            notes.append(f"you asked to be woken: {w['type']} {w.get('value')}" + (f" - your reason: {w['why']}" if w.get("why") else ""))
        if heartbeat:
            names.append("heartbeat")
            notes.append(f"safety check: nothing woke you for {cfg.heartbeat_min} minutes")
        for kind, pid, note in reviews:
            self.rev[pid]["n"] += 1
            self.rev[pid]["last"] = ts
            names.append(f"{kind}_{pid}")
            notes.append(note)
        if wake_hits or heartbeat:
            self.fired_hour[hour] = self.fired_hour.get(hour, 0) + 1
            ctx["move_trigger"] = True                     # baselines enter on the same call events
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
