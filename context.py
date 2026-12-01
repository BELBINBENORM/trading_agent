"""Builds labelled facts from closed 1-min bars. Code computes; the agent reads labels."""
import numpy as np
import pandas as pd

from config import CFG


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def resample(df, rule):
    o = df.resample(rule, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last",
         "tick_volume": "sum", "spread_bps": "mean"}).dropna()
    return o


def session_label(ts: pd.Timestamp) -> str:
    h = ts.hour + ts.minute / 60
    if 0 <= h < 7: return "asia"
    if 7 <= h < 13.5: return "london"
    if 13.5 <= h < 21: return "new_york"
    return "late_us"


def _tf_summary(df1m, rule, ema_len=20):
    b = resample(df1m, rule)
    if len(b) < ema_len + 2:
        return {"trend": "unknown"}
    c = b["close"]
    e = ema(c, ema_len)
    slope_bps = (e.iloc[-1] / e.iloc[-4] - 1) * 1e4 if len(e) > 4 else 0.0
    dev = (c.iloc[-1] / e.iloc[-1] - 1) * 1e4
    trend = "up" if slope_bps > 5 else "down" if slope_bps < -5 else "flat"
    return {"trend": trend, "dev_from_ema20_bps": round(float(dev), 1),
            "rsi14": round(float(rsi(c).iloc[-1]), 0),
            "range_bps_last_bar": round(float((b["high"].iloc[-1] - b["low"].iloc[-1]) / c.iloc[-1] * 1e4), 1)}


def vol_pctile(df, window=1440, lookback_bars=60):
    """Percentile of current 60-min realised vol vs trailing history of the same measure."""
    r = np.log(df["close"]).diff()
    rv = r.rolling(lookback_bars).std() * 1e4
    hist = rv.dropna().iloc[-window:]
    if len(hist) < 100:
        return 50.0
    return float((hist < hist.iloc[-1]).mean() * 100)


def key_levels(df, ts):
    day = ts.normalize()
    prev = df[(df.index >= day - pd.Timedelta(days=1)) & (df.index < day)]
    today = df[df.index >= day]
    lv = {}
    if len(prev):
        lv["prev_day_high"], lv["prev_day_low"] = float(prev["high"].max()), float(prev["low"].min())
    if len(today):
        lv["day_open"] = float(today["open"].iloc[0])
    return lv


def build_context(df: pd.DataFrame, i: int, open_positions=None, cfg=CFG) -> dict:
    """Facts as of the close of bar i (uses bars <= i only: no lookahead)."""
    w = df.iloc[max(0, i - 1500): i + 1]
    ts = w.index[-1]
    px = float(w["close"].iloc[-1])
    e100 = float(ema(w["close"], cfg.ema_len).iloc[-1])
    stretch = (px / e100 - 1) * 1e4
    r14 = float(rsi(w["close"], 14).iloc[-1])
    sp = float(w["spread_bps"].iloc[-1])
    vp = vol_pctile(w)
    lv = key_levels(w, ts)
    levels_bps = {k: round((px / v - 1) * 1e4, 1) for k, v in lv.items()}
    open_positions = open_positions or []
    return {
        "time_utc": ts.isoformat(),
        "session": session_label(ts),
        "price": px,
        "stretch_bps_ema100": round(stretch, 1),
        "rsi14": round(r14, 0),
        "volatility_pctile": round(vp, 0),
        "volatility_state": "high" if vp >= 80 else "low" if vp <= 20 else "normal",
        "spread_bps": round(sp, 2),
        "spread_state": "wide" if sp > cfg.max_spread_bps else "normal",
        "levels_distance_bps": levels_bps,
        "timeframes": {"5m": _tf_summary(w, "5min"), "15m": _tf_summary(w, "15min"),
                       "1h": _tf_summary(w, "1h"), "4h": _tf_summary(w, "4h")},
        "has_open_positions_full": len(open_positions) >= cfg.max_open_positions,
    }


def facts_sentence(c: dict) -> str:
    return (f"{c['stretch_bps_ema100']:+.0f} bps vs EMA100, RSI14 = {c['rsi14']:.0f}, "
            f"volatility {c['volatility_state']} ({c['volatility_pctile']:.0f}th pctile), "
            f"spread {c['spread_state']} ({c['spread_bps']} bps), session {c['session']}")
