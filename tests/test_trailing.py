"""Shadow-only trailing variants + the offline selection rules (select_trailing.py)."""
import datetime as dt

import pandas as pd
import pytest

import shadow_scorer as sc
import select_trailing as st
import store
from config import CFG

TS = pd.Timestamp("2026-12-09 10:00:00")


def bar(o, h, l, c):
    return pd.Series({"open": o, "high": h, "low": l, "close": c, "spread_bps": 2.44})


def run(p, bars):
    for k, b in enumerate(bars):
        t = sc.advance(p, TS + pd.Timedelta(minutes=k), b)
        if t:
            return t
    return None


def pos(spec, side="long", stop_bps=40, target=None):
    return sc.new_position("P1", side, 100.0, stop_bps, 60, "t", "s", TS, target_px=target, trail=spec)


def test_peak_mode_arms_only_after_start_and_locks_half_the_peak():
    p = pos(("peak", 20.0, 0.5))
    run(p, [bar(100, 100.15, 99.99, 100.1)])                      # peak 15 < 20: not armed
    assert p["stop_by"] == "stop" and p["stop_px"] == pytest.approx(99.6)
    run(p, [bar(100.1, 100.3, 100.05, 100.25)])                   # peak 30 -> stop = entry + 15 bps
    assert p["stop_by"] == "trail" and p["stop_px"] == pytest.approx(100.15) and p["stop_src"] == "shadow_trail"
    t = run(p, [bar(100.2, 100.21, 100.1, 100.12)])               # low touches the trail stop on the NEXT bar
    assert t["exit_reason"] == "trail" and t["net_bps"] > 5


def test_breakeven_mode_locks_cost_plus_margin_once_and_never_loosens():
    p = pos(("breakeven", 15.0, 0.0))
    run(p, [bar(100, 100.18, 99.99, 100.1)])                      # peak 18 >= 15
    assert p["stop_px"] == pytest.approx(100 * (1 + (CFG.round_trip_cost_bps + CFG.trail_be_margin_bps) / 1e4))
    first = p["stop_px"]
    run(p, [bar(100.1, 100.5, 100.05, 100.4)])                    # bigger peak: break-even mode does not trail further
    assert p["stop_px"] == pytest.approx(first)


def test_half_target_mode_needs_a_target_and_half_the_distance():
    p = pos(("half_target", 0.5, 0.5), target=100.4)              # target 40 bps away -> arms at 20 bps
    run(p, [bar(100, 100.15, 99.99, 100.1)])
    assert p["stop_by"] == "stop"
    run(p, [bar(100.1, 100.22, 100.05, 100.2)])
    assert p["stop_by"] == "trail" and p["stop_px"] == pytest.approx(100.11)      # lock 50% of peak 22 = 11 bps
    q = pos(("half_target", 0.5, 0.5), target=None)
    run(q, [bar(100, 100.5, 99.99, 100.4)])
    assert q["stop_by"] == "stop"                                  # no target: never armed


def test_stop_scaled_mode_scales_with_the_trade_stop():
    wide, tight = pos(("stop_scaled", 0.5, 0.5), stop_bps=60), pos(("stop_scaled", 0.5, 0.5), stop_bps=40)
    for p in (wide, tight):
        run(p, [bar(100, 100.25, 99.99, 100.2)])                  # peak 25: arms at 20 (stop 40) but not at 30 (stop 60)
    assert tight["stop_by"] == "trail" and wide["stop_by"] == "stop"


def test_short_side_trails_downward():
    p = pos(("peak", 20.0, 0.5), side="short")
    run(p, [bar(100, 100.01, 99.7, 99.75)])                       # peak 30 bps in favour -> stop = entry - 15 bps
    assert p["stop_by"] == "trail" and p["stop_px"] == pytest.approx(99.85)


def test_no_spec_never_trails():
    p = pos(None)
    run(p, [bar(100, 100.6, 99.99, 100.5)])
    assert p["stop_by"] == "stop" and p["stop_px"] == pytest.approx(99.6)


# ---------------------------------------------------------------- selection rules
def _pairs(n_days, per_day, gains, agents=("a", "b"), conf_override=None):
    """gains: {key: (tune_diff, confirm_diff)}; every agent trades per_day trades a day"""
    rows, days = [], [dt.date(2026, 12, 1) + dt.timedelta(days=i) for i in range(n_days)]
    for i, d in enumerate(days):
        for ag in agents:
            for j in range(per_day):
                ts = pd.Timestamp(d) + pd.Timedelta(minutes=10 * j)
                for k in st.VARIANT_KEYS + st.INFO_KEYS:
                    g = gains.get((ag, k), gains.get(k, (-1.0, -1.0)))
                    rows.append({"agent": ag, "ts": ts, "day": d, "key": k, "diff": g[0] if i < (n_days + 1) // 2 else g[1]})
    return rows


def test_not_enough_data_means_no_decision():
    r = st.select(_pairs(3, 20, {"trlate20": (5.0, 5.0)}))
    assert r["decision"].startswith("NO DECISION") and r["global"] is None


def test_accepts_only_when_both_halves_beat_fixed_stops():
    r = st.select(_pairs(8, 20, {"trlate20": (3.0, 2.5)}))
    assert r["global"] == "trlate20" and r["decision"].startswith("ACCEPT")


def test_rejects_when_the_confirm_half_disagrees():
    r = st.select(_pairs(8, 20, {"trlate20": (4.0, -0.5)}))
    assert r["global"] is None and r["decision"].startswith("REJECT")


def test_rejects_a_tiny_gain_below_min_gain():
    r = st.select(_pairs(8, 20, {"trlate20": (0.4, 0.4)}))
    assert r["global"] is None


def test_choice_uses_only_the_first_half_not_the_confirm_half():
    # trlate30 looks best in the confirm half only; trlate20 is best in the first half and must be the one tested
    r = st.select(_pairs(8, 20, {"trlate20": (3.0, 1.5), "trlate30": (2.0, 9.0)}))
    assert r["global"] == "trlate20"


def test_agent_override_needs_a_consistent_gain_over_global():
    gains = {"trlate20": (3.0, 3.0), ("b", "trbe15"): (6.0, 6.0), ("a", "trbe15"): (-1.0, -1.0)}
    r = st.select(_pairs(8, 20, gains))
    assert r["global"] == "trlate20"
    assert r["per_agent"]["b"]["setting"] == "trbe15" and r["per_agent"]["a"]["setting"] == "trlate20"
    # an agent with too few trades per half keeps the global setting
    thin = st.select(_pairs(8, 20, gains) + [], min_agent_half=10_000)
    assert thin["per_agent"]["b"]["setting"] == "trlate20"


def test_load_pairs_matches_variants_to_the_real_trade_and_honours_since(tmp_path):
    log = str(tmp_path)
    real = {"id": "P1", "side": "long", "net_bps": -10.0, "entry_ts": "2026-12-09 10:00:00", "exit_ts": "2026-12-09 10:30:00"}
    old = dict(real, id="P0", entry_ts="2026-12-01 10:00:00", exit_ts="2026-12-01 10:30:00")
    store.append(store.path(log, "BTCUSD#", "ag", "trades"), "s1", "BTCUSD#", "ag", real)
    store.append(store.path(log, "BTCUSD#", "ag", "trades"), "s1", "BTCUSD#", "ag", old)
    for pid, key, net in (("P1", "trlate20", 4.0), ("P1", "agent_stop60", -3.0), ("P0", "trlate20", 9.0)):
        store.append(store.path(log, "BTCUSD#", "ag", "baseline_trades"), "s1", "BTCUSD#", "ag",
                     {"id": f"{pid}_{key}", "strategy": key, "net_bps": net, "entry_ts": "x"})
    pairs = st.load_pairs(log, "BTCUSD#", since="2026-12-05")
    assert sorted((p["key"], round(p["diff"], 1)) for p in pairs) == [("agent_stop60", 7.0), ("trlate20", 14.0)]
    assert len(st.load_pairs(log, "BTCUSD#")) == 3


# ---------------------------------------------------------------- LLM call limits
def test_timeouts_and_server_errors_are_not_retried_at_once_but_bad_json_is():
    from run_shadow import ShadowRunner
    r = ShadowRunner._retryable
    assert not r("exc_ReadTimeout") and not r("http_503") and not r("http_429") and not r(None)
    assert r("Expecting property name enclosed in double quotes: line 1 column 2 (char 1)")


def test_gain_and_stop_bps_for_the_log():
    from types import SimpleNamespace as N
    from run_shadow import ShadowRunner
    d = N(action="short", target_price=99.0, invalidation_price=100.5)
    assert ShadowRunner._gain_bps(d, 100.0) == pytest.approx(100.0) and ShadowRunner._stop_bps(d, 100.0) == pytest.approx(50.0)
    assert ShadowRunner._gain_bps(N(action="wait", target_price=None, invalidation_price=None), 100.0) is None


# ---------------------------------------------------------------- backup API key + reward/risk gate
def test_backup_key_only_on_daily_limit(monkeypatch):
    import llm_client as lc
    from dataclasses import replace
    monkeypatch.setenv("BTCUSD#_GROQ_API_KEY", "k1-btc-key")
    monkeypatch.setenv("GOLD24-7.i#_GROQ_API_KEY", "k2-gold-key")
    monkeypatch.setenv("BTCUSD#_BACKUP_KEY_SYMBOLS", "GOLD24-7.i#")
    c = lc.OpenAICompatClient(replace(CFG, symbol="BTCUSD#", provider="groq", model_id="m"))
    assert [k.value for k in c.pool.keys] == ["k1-btc-key", "k2-gold-key"]
    seen = []
    replies = [lc.LLMResult("", "m", 0, error="http_429", http_body="Rate limit reached ... on tokens per minute (TPM)", body_full="tokens per minute (TPM)"),
               lc.LLMResult("", "m", 0, error="http_429", http_body="Rate limit reached ... on tokens per day (TPD)", body_full="tokens per day (TPD)"),
               lc.LLMResult("{}", "m", 0)]
    def fake(s, u, t, key):
        seen.append(key.value)
        return replies.pop(0)
    c._complete_once = fake
    assert c.complete("s", "u").error == "http_429" and seen == ["k1-btc-key"]            # per-minute limit: no switch
    assert c.complete("s", "u").error is None and seen == ["k1-btc-key", "k1-btc-key", "k2-gold-key"]   # daily limit: second key, same call


def test_reward_risk_gate_blocks_tiny_target_with_wide_stop():
    import risk
    assert CFG.min_reward_risk == pytest.approx(0.4)
    src = open(risk.__file__, encoding="utf8").read()
    assert "reward_risk_too_low" in src and "gain_bps < cfg.min_reward_risk * sb" in src


def test_wide_stop_is_narrowed_to_what_the_min_lot_can_carry():
    import risk
    from dataclasses import replace
    c = replace(CFG, contract_size=1.0, risk_per_trade_usd=3.0, volume_min=0.01, max_stop_bps=60.0)
    assert risk.usable_max_stop_bps(50775.0, c) < 59.5 and risk.lots_for(risk.usable_max_stop_bps(50775.0, c), 50775.0, c) == pytest.approx(0.01)
    assert risk.usable_max_stop_bps(47900.0, c) == pytest.approx(60.0)       # cheaper BTC: the normal 60 bps cap applies
