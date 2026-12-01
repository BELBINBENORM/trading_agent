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
    """Random side on every trigger event (always trades)."""
    return "long" if rng.random() < 0.5 else "short"


BASELINES = {"always_wait": always_wait, "ema_rsi": ema_rsi_rule, "random": random_entry}
