"""Closed 1-minute bars with UTC index. Sources: live MT5 (Windows), CSV, or synthetic.

Columns: open, high, low, close, tick_volume, spread_bps. Index: tz-aware UTC, bar OPEN time.
Only CLOSED bars are returned (the forming bar is dropped).
"""
from datetime import timedelta
import numpy as np
import pandas as pd

from config import CFG


def server_to_utc(index: pd.DatetimeIndex, offset_hours: int = None) -> pd.DatetimeIndex:
    """MT5 returns 'server time' as epoch seconds that are really server-local clock values.
    Subtract the server offset to get true UTC. NOTE: XM server time follows US DST rules
    (GMT+2 winter, GMT+3 summer); pass a per-timestamp offset if the sample spans a change."""
    off = CFG.server_utc_offset_hours if offset_hours is None else offset_hours
    idx = index.tz_localize(None) if index.tz is not None else index
    return (idx - timedelta(hours=off)).tz_localize("UTC")


def from_mt5(n_bars: int = 6000, symbol: str = None) -> pd.DataFrame:
    import MetaTrader5 as mt5  # type: ignore
    if not mt5.initialize():
        raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")
    sym = symbol or CFG.symbol
    try:
        if not mt5.symbol_select(sym, True):
            names = [s.name for s in (mt5.symbols_get("*BTC*") or [])]
            raise RuntimeError(f"Symbol '{sym}' not found. BTC symbols on this server: {names}")
        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M1, 0, n_bars + 1)
        info = mt5.symbol_info(sym)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"No bars for {sym}: {mt5.last_error()}. "
                               "Open a BTC M1 chart once so MT5 downloads history, then retry.")
    finally:
        mt5.shutdown()
    df = pd.DataFrame(rates)
    df.index = pd.to_datetime(df["time"], unit="s")
    df.index = server_to_utc(df.index)
    df = df.iloc[:-1]  # drop forming bar
    df["spread_bps"] = df["spread"] * info.point / df["close"] * 1e4
    df["spread_bps"] = df["spread_bps"].where(df["spread_bps"] > 0).ffill().fillna(CFG.spread_bps_default)
    return df[["open", "high", "low", "close", "tick_volume", "spread_bps"]]

def from_csv(path: str, utc: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["time"], index_col="time")
    df.index = df.index.tz_localize("UTC") if (utc and df.index.tz is None) else df.index
    if not utc:
        df.index = server_to_utc(df.index)
    if "spread_bps" not in df:
        df["spread_bps"] = CFG.spread_bps_default
    return df[["open", "high", "low", "close", "tick_volume", "spread_bps"]]


def synthetic(days: int = 3, seed: int = 1, start="2026-11-20", p0=90000.0) -> pd.DataFrame:
    """Mean-reverting-ish random walk with vol clustering. For plumbing tests only."""
    rng = np.random.default_rng(seed)
    n = days * 1440
    idx = pd.date_range(start, periods=n, freq="1min", tz="UTC")
    vol = 0.0004 * np.exp(0.5 * np.cumsum(rng.normal(0, 0.02, n)) * 0.2)
    r = rng.normal(0, 1, n) * vol
    px = p0 * np.exp(np.cumsum(r))
    o = np.r_[p0, px[:-1]]
    spread = np.clip(rng.normal(2.44, 0.6, n), 0.8, 8.0)
    hi = np.maximum(o, px) * (1 + np.abs(rng.normal(0, vol / 2)))
    lo = np.minimum(o, px) * (1 - np.abs(rng.normal(0, vol / 2)))
    return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": px,
                         "tick_volume": rng.integers(50, 500, n), "spread_bps": spread}, index=idx)
