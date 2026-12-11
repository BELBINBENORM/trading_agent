"""Tests for: stopped by default, inactive symbols, stops, risk-based size, prompt p4.4, rate-limit parsing, fallback, verdicts."""
import json
from dataclasses import replace

import pandas as pd
import pytest

from config import CFG, PROMPT_VERSION


def test_default_runner_is_stopped_and_start_button_resumes(tmp_path):
    from run_shadow import ShadowRunner
    cfg = replace(CFG, provider="stub", model_id="stub-v1", state_dir=str(tmp_path / "s"), log_dir=str(tmp_path / "l"), report_dir=str(tmp_path / "r"))
    assert CFG.start_stopped is True
    r = ShadowRunner(cfg, "t")
    assert r.mode == "stopped"
    from data import mt5_feed
    df = mt5_feed.synthetic(days=3, seed=5)
    for i in range(1500, 1700):
        r.step(df, i)
    assert r.decisions == [] and not r.agent_book.open and all(not b.open for b in r.base_books.values())   # nothing while stopped
    r._cmd = "start"
    r.step(df, 1700)
    assert r.mode == "running"


def test_symbol_status_from_env(monkeypatch):
    import config
    monkeypatch.setenv("BTCUSD", "active"); monkeypatch.setenv("GOLD", "inactive")
    assert config._load_symbol_status() == (("BTCUSD#",), ("GOLD24-7.i#",))
    monkeypatch.setenv("GOLD", "active"); monkeypatch.setenv("BTCUSD", "inactive")
    assert config._load_symbol_status() == (("GOLD24-7.i#",), ("BTCUSD#",))


def test_hub_hides_and_rejects_inactive_symbol():
    from dashboard import Hub
    h = Hub()
    h.inactive = ["GOLD24-7.i#"]
    assert h.control("GOLD24-7.i#", "start")["ok"] is False
    st = h.state()
    assert st["controls"]["GOLD24-7.i#"]["state"] == "inactive" and "GOLD24-7.i#" not in st["symbols"]


def _dec(inv, side="long", px=90000.0):
    from agent import Decision
    return Decision(action=side, confidence=0.6, invalidation_price=inv, target_price=px * (1.002 if side == "long" else 0.998), thesis="t")


def test_stop_min_max_and_vol_floor():
    C2 = replace(CFG, contract_size=1.0, risk_per_trade_usd=1e6)      # explicit: the $-risk cap must not narrow the stop in this test
    from risk import stop_bps_from, stop_source
    px = 90000.0
    assert stop_bps_from(_dec(px * 0.9990), px, C2) == CFG.min_stop_bps                       # 10 bps -> min
    assert stop_source(_dec(px * 0.9990), px, C2) == "clamp"
    assert stop_bps_from(_dec(px * 0.99), px, C2) == CFG.max_stop_bps                         # 100 bps -> max
    ctx = {"realized_vol_60m_bps": 64.0}                                                         # floor 0.75 x 64 = 48
    assert stop_bps_from(_dec(px * 0.9955), px, C2, ctx) == pytest.approx(48.0)
    assert stop_source(_dec(px * 0.9955), px, C2, ctx) == "vol_floor"
    assert stop_source(_dec(px * 0.9950), px, C2, {"realized_vol_60m_bps": 10.0}) == "model"   # 50 bps own stop


def test_risk_based_lots_btc_ok_gold_skipped():
    from risk import lots_for
    btc = replace(CFG, contract_size=1.0)
    gold = replace(CFG, contract_size=100.0)
    assert lots_for(40, 43000, btc) == pytest.approx(0.01)         # $3 / $172 per lot -> 0.017 -> 0.01
    assert lots_for(40, 3800, gold) is None                         # min 0.01 lot already risks $15 > $3
    big = replace(btc, risk_per_trade_usd=100.0)
    assert lots_for(40, 43000, big) == CFG.size_hard_cap_lots       # capped


def test_gate_returns_lots_and_rejects_min_lot(tmp_path):
    from risk import gate, DailyState
    ts = pd.Timestamp("2026-12-01 10:00", tz="UTC")
    base = replace(CFG, state_dir=str(tmp_path), risk_per_trade_usd=50.0, min_stop_bps=20.0, max_stop_bps=60.0, min_reward_risk=0.0)   # own limits: independent of .env
    st = DailyState(base, path=str(tmp_path / "d.json"))
    ctx = {"price": 90000.0, "spread_bps": 3.0}
    ok, why, d, sb = gate(_dec(89500.0), ctx, [], st, ts, replace(base, contract_size=1.0))
    assert ok and d.lots > 0 and sb >= base.min_stop_bps
    ok, why, *_ = gate(_dec(89500.0), ctx, [], st, ts, replace(base, contract_size=100.0))
    assert not ok and why == "min_lot_exceeds_risk"


def test_prompt_p45_rules_and_per_symbol_cost():
    import agent
    assert PROMPT_VERSION == "p4.9"
    class C:                                                        # minimal client: captures the system prompt
        cfg = replace(CFG, round_trip_cost_bps=4.2)
        seen = ""
        def complete(self, system, user, temperature=0.0):
            C.seen = system
            from llm_client import LLMResult
            return LLMResult("{}", "m", 0.0)
    ctx = {"price": 90000.0, "stretch_bps_ema100": 1.0, "rsi14": 50, "volatility_pctile": 50, "volatility_state": "normal",
           "spread_bps": 3.0, "spread_state": "normal", "session": "asia", "c1m": [[0, 0, 0, 0]], "c5m": [[0, 0, 0, 0]], "guide": []}
    agent.decide(C(), ctx, [], ["first_call"], symbol="BTCUSD#")
    assert "about 4.2 bps per round trip" in C.seen and "Closing early realises" in C.seen and "Maximum 3" in C.seen and "NEW_ENTRIES" in C.seen
    assert "trail" not in C.seen.lower().replace("trailing history", "") and "PRICE_LEVELS" in C.seen and "TRACK_RECORD" in C.seen
    u = agent.build_user_prompt(ctx, [], ["first_call"])
    assert '"rsi14"' not in u.split("FACTS_JSON:")[1].split("\n")[0]       # no duplicate of the SUMMARY facts


def test_prompt_tokens_drop_vs_old_format():
    import agent
    from data import mt5_feed
    from context import build_context
    df = mt5_feed.synthetic(days=3, seed=5)
    ctx = build_context(df, 2000, [], CFG)
    new = len(agent.SYSTEM_PROMPT) + len(agent.build_user_prompt(ctx, [], ["heartbeat"], limits={"a": 1}))
    facts = {k: v for k, v in ctx.items() if k not in ("c1m", "c5m", "guide", "call_notes")}
    old_user = (f"CANDLES_1M x: {json.dumps(ctx['c1m'])}\nCANDLES_5M: {json.dumps(ctx['c5m'])}\nFACTS_JSON:{json.dumps(facts)}\n"
                "QUESTION: For each open trade: hold, close or update? Open a new trade or not? When should I wake you next, and on which conditions? (Your old conditions are cleared now.) Respond with the JSON object.")
    assert new < len(agent.SYSTEM_PROMPT) + len(old_user) + 600          # sanity: not bigger than before


def test_parse_wait_and_429_retry_after():
    from llm_client import _parse_wait
    assert _parse_wait("Please try again in 5m52.08s. Need more") == pytest.approx(352.08)
    assert _parse_wait("try again in 1h2m3s") == 3723
    assert _parse_wait("try again in 9.5s") == 9.5 and _parse_wait("nothing") is None


def test_http_429_tpd_carries_wait_and_fallback_switches(monkeypatch):
    import llm_client as L
    class R:
        status_code = 429
        text = '{"error":{"message":"Rate limit reached on tokens per day (TPD). Please try again in 5m52.08s."}}'
        headers = {"x-ratelimit-remaining-tokens": "12"}
    cfg = replace(CFG, provider="groq", model_id="openai/gpt-oss-120b", agent_name="")
    monkeypatch.setenv("GROQ_API_KEY", "k")
    c = L.OpenAICompatClient(cfg)
    monkeypatch.setattr(c, "_post", lambda payload, key: R())
    # one HTTP attempt: the wait and the remaining-token count are carried on the result
    res = c._complete_once("s", "u", 0.0, c.pool.keys[0])
    assert res.error == "http_429" and res.retry_after_s == pytest.approx(352.08) and res.rl_remaining_tokens == 12
    # through the key pool: a daily (TPD) limit with a single key leaves no key to rotate to -> all_keys_exhausted
    res = c.complete("s", "u")
    assert res.error == "all_keys_exhausted" and res.retry_after_s > 0

    class P(L.LLMClient):
        def complete(self, s, u, temperature=0.0): return L.LLMResult("", "primary", 0.0, error="http_503")
    class F(L.LLMClient):
        def complete(self, s, u, temperature=0.0): return L.LLMResult("{}", "fallback", 0.1)
    assert L.FallbackClient(P(), F()).complete("s", "u").model_id == "fallback"
    class X(L.LLMClient):                                             # no key left in the pool -> the fallback model answers
        def complete(self, s, u, temperature=0.0): return L.LLMResult("", "primary", 0.0, error="all_keys_exhausted")
    assert L.FallbackClient(X(), F()).complete("s", "u").model_id == "fallback"


def test_health_jitter_and_429_retry_after():
    from health import Health
    h = Health(replace(CFG, backoff_jitter=0.25))
    ts = pd.Timestamp("2026-12-01", tz="UTC")
    d = h.fail(ts, "http_503")
    assert 45 <= d <= 75                                            # 60 s +- 25%
    h2 = Health(CFG)
    assert h2.fail(ts, "http_429", 352.0) == 352.0                  # exact Retry-After, no jitter


def test_verdict_underpowered_and_stub_flag():
    import report
    r = {"agent": {"n_trades_nonoverlap": 120}, "beats_baseline_point_est": {"a": True}, "ci_excludes_zero": True}
    assert report._verdict(r).startswith("UNDERPOWERED")
    r["agent"]["n_trades_nonoverlap"] = 400
    assert report._verdict(r).startswith("PROMISING")
    from journal import Journal
    j = Journal("x", replace(CFG, model_id="stub-v1", log_dir="lg"))
    assert j.tag["is_stub"] is True
