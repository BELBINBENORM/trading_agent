"""Scores hypothetical trades net of cost. Nothing is ordered.

Model: decision at close of bar i -> fill at OPEN of bar i+1. Each leg pays half that bar's
spread plus half the round-trip slippage. Stops fill at the stop price (or the open if gapped
through) with the same leg cost. Horizon exit and agent 'close' fill at the next bar open.
"""
import pandas as pd
from config import CFG


def _leg_cost_bps(bar, cfg):
    return float(bar["spread_bps"]) / 2 + cfg.slippage_bps / 2


def new_position(pid, side, decision_px, stop_bps, horizon_min, thesis, setup, decided_ts, cfg=CFG,
                 target_px=None, expected_min=None, next_check_at=None, trail=None, stop_src="code", lots=None):
    sgn = 1 if side == "long" else -1
    return {"id": pid, "side": side, "decision_px": decision_px, "stop_bps": stop_bps,
            "stop_px": decision_px * (1 - sgn * stop_bps / 1e4), "horizon_min": horizon_min,
            "thesis": thesis, "setup": setup, "decided_at": decided_ts,
            "opened_at": None, "entry_px": None, "entry_raw": None,
            "unrealised_bps": 0.0, "age_min": 0.0, "close_requested": False, "reviewed": False,
            "target_px": target_px, "expected_min": expected_min, "next_check_at": next_check_at,
            "trail": trail, "stop_by": "stop", "stop_src": stop_src,   # stop_src: who set the stop: model | vol_floor | clamp | code (fixed variant)
            "mfe_bps": 0.0, "mae_bps": 0.0, "peak_ts": None, "lots": lots or cfg.size_lots}


def mark(pos, price, ts):
    if pos["entry_raw"] is None:
        return
    sgn = 1 if pos["side"] == "long" else -1
    pos["unrealised_bps"] = sgn * (price / pos["entry_raw"] - 1) * 1e4
    pos["age_min"] = (ts - pos["opened_at"]).total_seconds() / 60


def _finish(pos, exit_raw, exit_ts, bar, reason, cfg):
    sgn = 1 if pos["side"] == "long" else -1
    leg = _leg_cost_bps(bar, cfg)
    lots = pos.get("lots") or cfg.size_lots
    exit_fill = exit_raw * (1 - sgn * leg / 1e4)
    net = sgn * (exit_fill / pos["entry_px"] - 1) * 1e4
    gross = sgn * (exit_raw / pos["entry_raw"] - 1) * 1e4
    return {"id": pos["id"], "side": pos["side"], "setup": pos["setup"], "thesis": pos["thesis"],
            "entry_ts": pos["opened_at"], "exit_ts": exit_ts, "entry_raw": pos["entry_raw"],
            "exit_raw": exit_raw, "gross_bps": gross, "net_bps": net, "exit_reason": reason,
            "stop_bps": pos["stop_bps"], "horizon_min": pos["horizon_min"],
            "target_px": pos.get("target_px"), "expected_min": pos.get("expected_min"),
            # mfe_bps >= 0: best excursion in favour; mae_bps <= 0: worst excursion against (bar highs / lows vs entry)
            "mfe_bps": pos.get("mfe_bps", 0.0), "mae_bps": pos.get("mae_bps", 0.0),
            "peak_ts": pos.get("peak_ts"),
            "lots": lots,
            "invested_usd": pos["entry_raw"] * cfg.contract_size * lots / cfg.leverage,   # margin put in
            "pnl_usd": net / 1e4 * pos["entry_raw"] * cfg.contract_size * lots,   # net result in USD
            "stop_src": pos.get("stop_src"),          # who set the stop in force at exit: model | vol_floor | clamp | code (fixed variant)
            "stop_final_bps": sgn * (pos["stop_px"] / pos["entry_raw"] - 1) * 1e4}   # <0 risk left, >0 profit locked


def advance(pos, ts, bar, cfg=CFG):
    """Process one closed bar. Returns a trade row if the position exited on this bar, else None."""
    sgn = 1 if pos["side"] == "long" else -1
    if pos["entry_px"] is None:  # pending: fill at this bar's open
        leg = _leg_cost_bps(bar, cfg)
        pos["entry_raw"] = float(bar["open"])
        pos["entry_px"] = pos["entry_raw"] * (1 + sgn * leg / 1e4)
        pos["opened_at"] = ts
    held_min = (ts - pos["opened_at"]).total_seconds() / 60
    if pos["close_requested"] and ts > pos["opened_at"]:
        return _finish(pos, float(bar["open"]), ts, bar, "agent_close", cfg)
    if held_min >= pos["horizon_min"]:
        return _finish(pos, float(bar["open"]), ts, bar, "horizon", cfg)
    # excursions of this bar (after the exits at the open, so a bar we left at its open adds nothing)
    fav = float(bar["high"]) if sgn == 1 else float(bar["low"])
    adv = float(bar["low"]) if sgn == 1 else float(bar["high"])
    fav_bps = sgn * (fav / pos["entry_raw"] - 1) * 1e4
    if fav_bps > pos["mfe_bps"]:
        pos["mfe_bps"], pos["peak_ts"] = fav_bps, ts
    pos["mae_bps"] = min(pos["mae_bps"], sgn * (adv / pos["entry_raw"] - 1) * 1e4)
    stop = pos["stop_px"]                           # the stop in force BEFORE this bar
    reason = "trail" if pos.get("stop_by") == "trail" else "stop"
    if pos["side"] == "long" and bar["low"] <= stop:
        return _finish(pos, min(stop, float(bar["open"])), ts, bar, reason, cfg)
    if pos["side"] == "short" and bar["high"] >= stop:
        return _finish(pos, max(stop, float(bar["open"])), ts, bar, reason, cfg)
    tp = pos.get("target_px")                       # target is checked after the stop (stop first if both are in one bar)
    if tp is not None:
        if pos["side"] == "long" and bar["high"] >= tp:
            return _finish(pos, max(tp, float(bar["open"])), ts, bar, "target", cfg)
        if pos["side"] == "short" and bar["low"] <= tp:
            return _finish(pos, min(tp, float(bar["open"])), ts, bar, "target", cfg)
    _trail(pos, cfg)
    mark(pos, float(bar["close"]), ts)
    return None


def _trail(pos, cfg):
    """SHADOW-ONLY trailing variants. pos["trail"] = (mode, start, lock) or None (the real book: never trails).
    Runs after the bar's exits, so a stop set here acts from the NEXT bar; only tightens; the locked profit must exceed the
    round-trip cost, otherwise the rule is not armed. See config.trail_variants for the modes."""
    spec = pos.get("trail")
    if not spec:
        return
    mode, start, lock = spec
    peak = pos["mfe_bps"]
    sgn = 1 if pos["side"] == "long" else -1
    if mode == "half_target":
        if pos.get("target_px") is None:
            return
        thr = start * abs(pos["target_px"] / pos["entry_raw"] - 1) * 1e4
    elif mode == "stop_scaled":
        thr = start * pos["stop_bps"]
    else:                                                   # peak, breakeven
        thr = start
    if peak < thr:
        return
    locked = (cfg.round_trip_cost_bps + cfg.trail_be_margin_bps) if mode == "breakeven" else lock * peak
    if locked <= cfg.round_trip_cost_bps:
        return
    new = pos["entry_raw"] * (1 + sgn * locked / 1e4)
    if sgn * (new - pos["stop_px"]) > 0:                    # never loosen
        pos["stop_px"], pos["stop_by"], pos["stop_src"] = new, "trail", "shadow_trail"
