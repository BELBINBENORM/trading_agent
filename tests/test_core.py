import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from dataclasses import replace
import pandas as pd, numpy as np
import pytest

from agent import parse_decision, Decision
from config import CFG
from risk import gate, DailyState, stop_bps_from
import shadow_scorer as sc
from report import non_overlapping, day_block_bootstrap
from data import mt5_feed
from context import build_context

TS = pd.Timestamp("2026-11-25 10:00", tz="UTC")
CTX = {"price": 90000.0, "spread_bps": 2.4}


def st(tmp_path):
    return DailyState(replace(CFG, state_dir=str(tmp_path)), str(tmp_path / "s.json"))


# ---- parser: everything bad becomes wait
@pytest.mark.parametrize("txt", ["", "hello", '{"action":"buy"}', '{"action":"long"}',
                                 '{"action":"long","invalidation_price":1,"confidence":2}',
                                 '{"action":"close","position_id":"nope"}'])
def test_bad_json_becomes_wait(txt):
    d = parse_decision(txt, open_ids={"P1"})
    assert d.action == "wait" and not d.valid_json

def test_good_json():
    d = parse_decision('```{"action":"short","confidence":0.6,"horizon_min":45,"thesis":"x","invalidation_price":90300}```')
    assert d.action == "short" and d.valid_json


# ---- risk gate
def dec(side="long", inv=89800.0, hz=60):
    return Decision(action=side, confidence=.6, horizon_min=hz, invalidation_price=inv, thesis="t")

def test_stop_clamped(tmp_path):
    ok, _, d, sb = gate(dec(inv=89990.0), CTX, [], st(tmp_path), TS)   # ~1 bp -> clamp to 20
    assert ok and sb == 20.0
    ok, _, d, sb = gate(dec(inv=80000.0), CTX, [], st(tmp_path), TS)   # huge -> clamp to 60
    assert ok and sb == 60.0

def test_horizon_clamped(tmp_path):
    _, _, d, _ = gate(dec(hz=500), CTX, [], st(tmp_path), TS)
    assert d.horizon_min == 120

def test_spread_filter(tmp_path):
    ok, r, *_ = gate(dec(), {"price": 90000.0, "spread_bps": 4.5}, [], st(tmp_path), TS)
    assert not ok and r == "spread_too_wide"

def test_max_positions(tmp_path):
    ps = [{"side": "long", "stop_bps": 20, "unrealised_bps": 5}] * 3
    ok, r, *_ = gate(dec(), CTX, ps, st(tmp_path), TS)
    assert not ok and r == "max_positions"

def test_no_averaging_down_and_hedge_off(tmp_path):
    ok, r, *_ = gate(dec("long"), CTX, [{"side": "long", "stop_bps": 20, "unrealised_bps": -3}], st(tmp_path), TS)
    assert r == "no_averaging_down"
    ok, r, *_ = gate(dec("long"), CTX, [{"side": "short", "stop_bps": 20, "unrealised_bps": 3}], st(tmp_path), TS)
    assert r == "hedge_disabled"

def test_wrong_side_invalidation(tmp_path):
    ok, r, *_ = gate(dec("long", inv=90500.0), CTX, [], st(tmp_path), TS)
    assert r == "invalidation_wrong_side"

def test_total_risk_cap(tmp_path):
    ps = [{"side": "long", "stop_bps": 60, "unrealised_bps": 5}] * 2   # 120 of 150 used
    ok, r, *_ = gate(dec(inv=89500.0), CTX, ps, st(tmp_path), TS)       # +55 > 150
    assert not ok and r == "total_risk_over_limit"

def test_daily_limit_persists_across_restart(tmp_path):
    s = st(tmp_path); s.roll(TS); s.record_trade(-160, TS)
    s2 = st(tmp_path)                                                      # "restart"
    ok, r, *_ = gate(dec(), CTX, [], s2, TS + pd.Timedelta(minutes=5))
    assert not ok and r == "daily_loss_limit"
    ok, *_ = gate(dec(), CTX, [], s2, TS + pd.Timedelta(days=1))           # next day resets
    assert ok

def test_cooldown_after_3_losses(tmp_path):
    s = st(tmp_path)
    for _ in range(3): s.record_trade(-5, TS)
    ok, r, *_ = gate(dec(), CTX, [], s, TS + pd.Timedelta(minutes=10))
    assert r == "cooldown"
    ok, *_ = gate(dec(), CTX, [], s, TS + pd.Timedelta(minutes=61))
    assert ok


# ---- scorer
def bar(o, h, l, c, sp=2.44):
    return pd.Series({"open": o, "high": h, "low": l, "close": c, "tick_volume": 1, "spread_bps": sp})

def test_flat_trade_costs_about_round_trip():
    p = sc.new_position("P1", "long", 100.0, 40, 15, "t", "s", TS)
    t0 = TS
    assert sc.advance(p, t0, bar(100, 100, 100, 100)) is None
    t = sc.advance(p, t0 + pd.Timedelta(minutes=15), bar(100, 100, 100, 100))
    assert t["exit_reason"] == "horizon"
    assert t["net_bps"] == pytest.approx(-(2.44 + 0.5), abs=0.05)         # ~ -2.94 bps

def test_stop_hit_long_and_short():
    p = sc.new_position("P1", "long", 100.0, 40, 60, "t", "s", TS)          # stop 99.6
    sc.advance(p, TS, bar(100, 100.1, 99.9, 100))
    t = sc.advance(p, TS + pd.Timedelta(minutes=1), bar(100, 100, 99.0, 99.5))
    assert t["exit_reason"] == "stop" and t["net_bps"] < -40
    p = sc.new_position("P2", "short", 100.0, 40, 60, "t", "s", TS)         # stop 100.4
    sc.advance(p, TS, bar(100, 100.1, 99.9, 100))
    t = sc.advance(p, TS + pd.Timedelta(minutes=1), bar(100, 101, 100, 100.5))
    assert t["exit_reason"] == "stop"

def test_gap_through_stop_fills_at_open():
    p = sc.new_position("P1", "long", 100.0, 40, 60, "t", "s", TS)
    sc.advance(p, TS, bar(100, 100, 100, 100))
    t = sc.advance(p, TS + pd.Timedelta(minutes=1), bar(98, 98, 97, 97))
    assert t["exit_raw"] == 98


# ---- no lookahead in context
def test_context_uses_only_past():
    df = mt5_feed.synthetic(days=3, seed=3)
    i = 2000
    a = build_context(df, i)
    df2 = df.copy(); df2.iloc[i + 1:, df2.columns.get_loc("close")] *= 5    # corrupt the future
    b = build_context(df2, i)
    assert a == b


# ---- stats
def test_non_overlap_and_bootstrap():
    mk = lambda a, b, n: {"entry_ts": TS + pd.Timedelta(minutes=a), "exit_ts": TS + pd.Timedelta(minutes=b), "net_bps": n}
    tr = [mk(0, 60, 1), mk(30, 90, 2), mk(60, 120, 3)]
    assert [t["net_bps"] for t in non_overlapping(tr)] == [1, 3]
    m, lo, hi = day_block_bootstrap([mk(i * 1500, i * 1500 + 30, 5.0) for i in range(5)])
    assert m == 5.0 and lo == 5.0 == hi

def test_server_time_to_utc():
    idx = pd.DatetimeIndex(["2026-11-25 12:00"])
    assert str(mt5_feed.server_to_utc(idx, 2)[0]) == "2026-11-25 10:00:00+00:00"

def test_shadow_only_enforced():
    from run_shadow import ShadowRunner
    with pytest.raises(AssertionError):
        ShadowRunner(replace(CFG, shadow_only=False))

def test_stub_pipeline_runs(tmp_path):
    from run_shadow import ShadowRunner
    #cfg = replace(CFG, state_dir=str(tmp_path / "st"), log_dir=str(tmp_path / "lg"), report_dir=str(tmp_path / "rp"))
    cfg = replace(CFG, provider="stub", model_id="stub-v1", state_dir=str(tmp_path / "st"), log_dir=str(tmp_path / "lg"), report_dir=str(tmp_path / "rp"))
    r = ShadowRunner(cfg, "t")
    df = mt5_feed.synthetic(days=3, seed=5)
    for i in range(1500, len(df)): r.step(df, i)
    rep, (jp, mp) = r.finish()
    assert os.path.exists(jp) and rep["decisions"] > 0 and rep["json_validity"] == 1.0
