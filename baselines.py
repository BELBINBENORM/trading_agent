"""Baselines evaluated on the same trigger events. Always-wait = zero trades, 0 bps."""
import numpy as np
from config import CFG

BASELINE_STOP_BPS = 40.0
BASELINE_HORIZON_MIN = 60


def always_wait(ctx, rng=None):
    return None


def ema_rsi_rule(ctx, rng=None, cfg=CFG):
    """Mean reversion: >=20 bps above EMA100 and RSI>70 -> short; <=-20 and RSI<30 -> long."""
    if ctx["stretch_bps_ema100"] >= cfg.stretch_bps and ctx["rsi14"] > 70:
        return "short"
    if ctx["stretch_bps_ema100"] <= -cfg.stretch_bps and ctx["rsi14"] < 30:
        return "long"
    return None


def random_entry(ctx, rng):
    """Random side on every ENTRY trigger event (in move mode: only when a move trigger fired)."""
    if ctx.get("move_trigger") is False:
        return None
    return "long" if rng.random() < 0.5 else "short"


def follow_move(ctx, rng=None):
    """Move mode only: trade in the direction of the move that woke the agent."""
    m = ctx.get("move_bps")
    return None if not ctx.get("move_trigger") or m is None or abs(m) < 6 else ("long" if m > 0 else "short")


def fade_move(ctx, rng=None):
    """Move mode only: trade against the move that woke the agent."""
    m = ctx.get("move_bps")
    return None if not ctx.get("move_trigger") or m is None or abs(m) < 6 else ("short" if m > 0 else "long")


BASELINES = {"always_wait": always_wait, "ema_rsi": ema_rsi_rule, "random": random_entry,
             "follow_move": follow_move, "fade_move": fade_move}
