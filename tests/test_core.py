import os, json
from dataclasses import replace
import pandas as pd, numpy as np
import pytest

from agent import parse_plan, decide, Decision
from config import CFG
from risk import gate as _gate, DailyState, stop_bps_from
import shadow_scorer as sc
from report import non_overlapping, day_block_bootstrap
from data import mt5_feed
from context import build_context

TS = pd.Timestamp("2026-11-25 10:00", tz="UTC")
CTX = {"price": 90000.0, "spread_bps": 2.4}

# The gate tests use their OWN limits, so they do not change when the live config (or .env) is retuned:
# stop clamp 20-60 bps, and a $50 risk budget so the smallest lot (0.01 BTC at 90k) can carry any stop in that range.
TCFG = replace(CFG, min_stop_bps=20.0, max_stop_bps=60.0, risk_per_trade_usd=50.0, contract_size=1.0,
               min_reward_risk=0.4, max_hold_min=120, min_horizon_min=15)


def gate(decision, ctx, open_positions, state, ts, cfg=TCFG):
    return _gate(decision, ctx, open_positions, state, ts, cfg)


def st(tmp_path):
    return DailyState(replace(TCFG, state_dir=str(tmp_path)), str(tmp_path / "s.json"))


# ---- parser (new answer format: trades[] + new_trade + wake_when): everything bad becomes an invalid plan = wait
@pytest.mark.parametrize("txt", ["", "hello",
                                 '{"trades":[{"position_id":"nope","action":"close"}],"new_trade":{"action":"none"}}',
                                 '{"new_trade":{"action":"long"}}',
                                 '{"new_trade":{"action":"long","invalidation_price":1,"target_price":2,"confidence":2}}'])
def test_bad_json_becomes_wait(txt):
    p = parse_plan(txt, open_ids={"P1"})
    assert not p.valid_json and p.error and p.primary().action == "wait"

def test_good_json():
    p = parse_plan('```{"trades":[{"position_id":"P1","action":"hold","thesis":"ok"}],'
                   '"new_trade":{"action":"short","confidence":0.6,"expected_minutes":45,"thesis":"x","invalidation_price":90300,'
                   '"target_price":89700},"wake_when":[{"type":"price_above","value":90500,"why":"w"}],"next_check_min":10}```', {"P1"})
    assert p.valid_json and p.primary().action == "short" and len(p.decisions) == 2 and p.wake and p.next_check_min == 10
    # a longer wish is clamped to cfg.next_check_max_min (15)
    p = parse_plan('{"trades":[],"new_trade":{"action":"none"},"next_check_min":20}', set())
    assert p.next_check_min == CFG.next_check_max_min


# ---- risk gate
def dec(side="long", inv=89800.0, hz=60, conf=.6, thesis="t"):
    tgt = 90300.0 if side == "long" else 89700.0
    return Decision(action=side, confidence=conf, horizon_min=hz, invalidation_price=inv, target_price=tgt, thesis=thesis)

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


def test_reentry_guard(tmp_path):
    s = st(tmp_path)
    s.record_trade(-45, TS, "long", "stop"); s.record_trade(-45, TS + pd.Timedelta(minutes=5), "long", "stop")
    now = TS + pd.Timedelta(minutes=10)
    ok, r, *_ = gate(dec("long", conf=.6, thesis="t"), CTX, [], s, now)
    assert not ok and r == "reentry_guard"
    ok, r, *_ = gate(dec("long", conf=.8, thesis="t"), CTX, [], s, now)                       # confident but no thesis
    assert r == "reentry_guard"
    ok, r, *_ = gate(dec("long", conf=.8, thesis="Price reclaimed the broken level after the flush, momentum changed"), CTX, [], s, now)
    assert ok
    ok, *_ = gate(dec("short", inv=90200.0), CTX, [], s, now)                                  # other direction is free
    assert ok
    ok, *_ = gate(dec("long"), CTX, [], s, TS + pd.Timedelta(minutes=45))                      # stop-outs older than 30 min
    assert ok

def test_stopouts_persist_and_profit_stops_do_not_count(tmp_path):
    s = st(tmp_path)
    s.record_trade(+5, TS, "long", "stop"); s.record_trade(-5, TS, "long", "target"); s.record_trade(-5, TS, "long", "agent_close")
    assert not s.s["stopouts"]
    s.record_trade(-45, TS, "long", "stop")
    assert len(st(tmp_path).s["stopouts"]) == 1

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


# ---- fixed stop (there is no trailing stop)
def run_bars(p, bars):
    for k, b in enumerate(bars):
        t = sc.advance(p, TS + pd.Timedelta(minutes=k), b)
        if t:
            return t
    return None

def test_fixed_stop_reason_and_no_trailing():
    p = sc.new_position("P1", "long", 100.0, 40, 60, "t", "s", TS)
    t = run_bars(p, [bar(100, 100.5, 100, 100.4), bar(100.4, 100.4, 99.0, 99.2)])
    assert t["exit_reason"] == "stop" and t["mfe_bps"] > 40
    assert p["stop_by"] == "stop" and p["stop_px"] == pytest.approx(99.6)     # stop never moved although price ran +40 bps

# ---- closed_<id> call after a code exit
def test_closed_call_notes_budget_and_clears_wake():
    from triggers import TriggerEngine
    e = TriggerEngine(CFG)
    e.wake = [{"type": "near_stop", "trade": "P1", "value": 3.0}, {"type": "price_above", "value": 1.0}]
    t = {"id": "P1", "side": "long", "exit_reason": "stop", "exit_raw": 100.0, "net_bps": -44.0, "gross_bps": 6.9, "exit_ts": TS}
    ctx = {}
    names = e.closed_call(TS + pd.Timedelta(minutes=2), ctx, [t], 100.1, [])
    assert names == ["closed_P1"] and [w["type"] for w in e.wake] == ["price_above"]
    assert e.fired_today[TS.date()] == 1
    assert "re-enter the same direction, reverse, or wait" in ctx["call_notes"][0] and "stop-loss was hit" in ctx["call_notes"][0]
    assert e.closed_call(TS, {}, [t], 100.1, ["heartbeat"]) == ["closed_P1", "heartbeat"] and e.fired_today[TS.date()] == 1

# ---- agent health / backoff
def test_backoff_degraded_and_reset():
    from health import Health
    h = Health(replace(CFG, backoff_jitter=0.0))          # jitter off: exact steps
    waits = [h.fail(TS, "http_500") / 60 for _ in range(5)]
    assert waits == [1, 2, 5, 15, 30] and h.degraded and not h.can_call(TS + pd.Timedelta(minutes=29))
    assert h.can_call(TS + pd.Timedelta(minutes=30))
    h.ok()
    assert h.fails == 0 and not h.degraded and h.can_call(TS)

def test_429_waits_retry_after_and_key_errors_pause():
    from health import Health
    h = Health(CFG)
    assert h.fail(TS, "http_429", 42.0) == 42.0
    h = Health(CFG)
    h.fail(TS, "http_401")
    assert h.paused and "http_401" in h.paused and h.snapshot()["paused"]

# ---- LLM client
class FakeResp:
    def __init__(self, code, body=None, text="", headers=None):
        self.status_code, self._b, self.text, self.headers = code, body, text, headers or {}
    def json(self): return self._b

def groq_client(monkeypatch, responses, model="openai/gpt-oss-120b"):
    from llm_client import OpenAICompatClient
    monkeypatch.setenv("GROQ_API_KEY", "k")
    c = OpenAICompatClient(replace(CFG, provider="groq", model_id=model, agent_name="t"))
    c.min_gap, sent = 0.0, []
    def post(url, headers=None, json=None, timeout=None):
        sent.append(json); return responses.pop(0)
    monkeypatch.setattr("llm_client.requests.post", post)
    return c, sent

def ok_body(txt, fin="stop"): return {"choices": [{"message": {"content": txt}, "finish_reason": fin}]}

def test_400_drops_optional_params_for_that_retry_only(monkeypatch):
    c, sent = groq_client(monkeypatch, [FakeResp(400, text="bad param"), FakeResp(200, ok_body("{}")),
                                         FakeResp(200, ok_body("{}"))])
    r = c.complete("s", "u")
    assert r.error is None and "response_format" in sent[0] and "response_format" not in sent[1]
    c.complete("s", "u", temperature=0.3)
    assert "response_format" in sent[2] and sent[2]["temperature"] == 0.3     # params are back for the next call
    assert sent[0]["max_tokens"] == 3000 and sent[0]["include_reasoning"] is False

def test_error_details_are_kept(monkeypatch):
    c, _ = groq_client(monkeypatch, [FakeResp(429, text="slow down" * 100, headers={"retry-after": "17"}),
                                      FakeResp(200, ok_body("", "length")), FakeResp(200, ok_body("", "length")),   # empty JSON-mode answer -> one retry without JSON mode (also empty)
                                      FakeResp(200, ok_body("hi" * 400))])
    r = c.complete("s", "u")
    assert r.error == "http_429" and r.retry_after_s == 17.0 and len(r.http_body) == 300
    c.pool.keys[0].cool_until = 0.0              # the 429 put the only key to sleep for 17 s; wake it for the next call
    r = c.complete("s", "u")
    assert r.error == "truncated_length" and r.finish_reason == "length"
    r = c.complete("s", "u")
    assert r.error is None and len(r.raw) == 300

def test_retry_prompt_differs_from_first_try():
    class Rec:
        model_id = "m"
        def __init__(self): self.calls = []
        def complete(self, system, user, temperature=0.0):
            self.calls.append((user, temperature))
            from llm_client import LLMResult
            return LLMResult("nope", "m", 0.1, raw="nope")
    df = mt5_feed.synthetic(days=3, seed=3)
    ctx = build_context(df, 2000)
    c = Rec()
    p1, m1 = decide(c, ctx, [], ["first_call"])
    p2, m2 = decide(c, ctx, [], ["first_call"], retry_error=p1.error, retry_n=1)
    (u1, t1), (u2, t2) = c.calls
    assert u1 != u2 and t1 == 0.0 and t2 == 0.3
    assert f"Your previous answer was invalid: {p1.error}. Reply with ONE valid JSON object only." in u2
    assert m1["raw"] == "nope" and not p1.valid_json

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
    cfg = replace(CFG, start_stopped=False, risk_per_trade_usd=50.0, min_reward_risk=0.0, contract_size=1.0, provider="stub", model_id="stub-v1", state_dir=str(tmp_path / "st"), log_dir=str(tmp_path / "lg"), report_dir=str(tmp_path / "rp"))
    r = ShadowRunner(cfg, "t")
    df = mt5_feed.synthetic(days=3, seed=5)
    for i in range(1500, len(df)): r.step(df, i)
    rep, (jp, mp) = r.finish()
    assert os.path.exists(jp) and rep["decisions"] > 0 and rep["json_validity"] == 1.0
    import store
    assert os.path.exists(store.path(cfg.log_dir, cfg.symbol, "single", "decisions"))      # single-file log, inside tmp_path
    assert str(tmp_path) in jp and not os.path.exists("logs") and not os.path.exists("state")


# ---- request cap: max 10 per minute, no fixed gap
def test_rate_limiter_caps_requests_per_window(monkeypatch):
    from llm_client import RateLimiter
    now, slept = [1000.0], []
    monkeypatch.setattr("llm_client.time.time", lambda: now[0])
    def fake_sleep(s): slept.append(s); now[0] += s
    monkeypatch.setattr("llm_client.time.sleep", fake_sleep)
    rl = RateLimiter(10, 60.0)
    for _ in range(10):
        assert rl.acquire() == 0.0               # first 10 go out at once: no minimum gap
    assert slept == []
    w = rl.acquire()                             # the 11th waits until the oldest leaves the 60 s window
    assert 59.9 < w < 60.1 and len(slept) == 1
    times = list(rl.t)
    assert all(b - a < 61 for a, b in zip(times, times[1:])) and len(times) <= 10
    assert RateLimiter(0).acquire() == 0.0       # 0 = cap off


def test_clients_have_no_default_gap_and_share_the_cap(monkeypatch):
    c, sent = groq_client(monkeypatch, [FakeResp(400, text="bad"), FakeResp(200, ok_body("{}"))])
    c.min_gap = None                             # the real default
    slept = []
    monkeypatch.setattr("llm_client.time.sleep", lambda s: slept.append(s))
    c.complete("s", "u")
    assert slept == [] and len(c.limiter.t) == 2  # the 400 fallback is a second request and is counted
    assert CFG.max_requests_per_min == 10 and CFG.heartbeat_min == 30 and CFG.wake_gap_min == 0


def test_open_risk_ignores_locked_profit_so_trades_can_overlap(tmp_path):
    from risk import open_risk_bps
    locked = {"side": "long", "entry_raw": 100.0, "stop_px": 100.2, "stop_bps": 60.0, "unrealised_bps": 30.0}
    assert open_risk_bps(locked) == 0.0
    losing = {"side": "short", "entry_raw": 100.0, "stop_px": 100.4, "stop_bps": 40.0}
    assert open_risk_bps(losing) == pytest.approx(40.0)
    assert open_risk_bps({"side": "long", "entry_raw": None, "stop_px": 99.0, "stop_bps": 55.0}) == 55.0
    # three trades with 60 bps stops would use 180 > 150 budget; with locked profit a 4th-slot-style new trade is still allowed
    opens = [dict(locked, id="P1"), dict(locked, id="P2")]
    d = Decision(action="long", target_price=90200.0, invalidation_price=89800.0, confidence=0.6, thesis="x")
    ok, why, _, _ = gate(d, CTX, opens, st(tmp_path), TS)
    assert ok, why


def test_runner_has_no_trailing_and_no_trail_calls(tmp_path):
    """stub model over 3 synthetic days: no trade ever exits by 'trail', no call is named trail_*, stops only move by model update"""
    import store
    from run_shadow import ShadowRunner
    cfg = replace(CFG, start_stopped=False, risk_per_trade_usd=50.0, min_reward_risk=0.0, contract_size=1.0, provider="stub", model_id="stub-v1", state_dir=str(tmp_path / "st"),
                  log_dir=str(tmp_path / "lg"), report_dir=str(tmp_path / "rp"))
    r = ShadowRunner(cfg, "tc")
    df = mt5_feed.synthetic(days=3, seed=5)
    for i in range(1500, len(df)):
        r.step(df, i)
    rows = store.read_rows(r.journal.decisions_path)
    assert not [d for d in rows if any(n.startswith("trail_") for n in d["triggers"])]
    assert r.agent_book.trades and all(t["exit_reason"] != "trail" for t in r.agent_book.trades)


def _runner_with_trades(tmp_path, trades):
    import store
    from run_shadow import ShadowRunner
    cfg = replace(CFG, start_stopped=False, risk_per_trade_usd=50.0, min_reward_risk=0.0, contract_size=1.0, provider="stub", model_id="stub-v1", state_dir=str(tmp_path / "st"),
                  log_dir=str(tmp_path / "lg"), report_dir=str(tmp_path / "rp"))
    r = ShadowRunner(cfg, "lh")
    for t in trades:
        store.append(r.journal.trades_path, "s1", cfg.symbol, "single", t)
    return r


def _tr(i, side, reason, net, hour=10):
    return {"id": f"P{i}", "side": side, "exit_reason": reason, "net_bps": net, "entry_raw": 100.0 + i, "exit_raw": 99.0,
            "target_px": 101.0, "thesis": f"t{i}", "entry_ts": f"2026-12-08 {hour:02d}:{i:02d}:00", "exit_ts": f"2026-12-08 {hour:02d}:{i + 20:02d}:00"}


def test_loss_history_is_distinct_deduped_and_skips_scratch(tmp_path):
    # five identical long stop-outs, one duplicate row, one scratch (-5) and one different loss (short agent_close)
    rows = [_tr(i, "long", "stop", -44.0) for i in range(5)] + [_tr(4, "long", "stop", -44.0)]
    rows += [_tr(6, "long", "stop", -5.0), _tr(7, "short", "agent_close", -25.0)]
    r = _runner_with_trades(tmp_path, rows)
    out = r._losses()
    kinds = [(x["side"], x["ended_by"]) for x in out]
    assert len(kinds) == len(set(kinds)) == 2                  # two kinds, not five copies
    longs = [x for x in out if x["side"] == "long"][0]
    assert longs["repeats_in_window"] == 4 and longs["opened"].endswith(":04")    # duplicate row not counted; newest listed
    assert all(x["result_bps"] <= -10 for x in out)            # the -5 scratch never appears
    form = r._form()
    assert form["last_trades"] == 7 and form["wins"] == 0 and "long" in form["by_side"] and "short" in form["by_side"]


def test_loss_history_drops_old_rows_and_form_includes_wins(tmp_path):
    old = dict(_tr(1, "long", "stop", -50.0), entry_ts="2026-12-01 10:00:00", exit_ts="2026-12-01 10:30:00")
    r = _runner_with_trades(tmp_path, [old, _tr(2, "short", "target", 12.0), _tr(3, "long", "stop", -40.0)])
    assert [x["result_bps"] for x in r._losses()] == [-40.0]   # the week-old loss is ignored
    f = r._form()
    assert f["wins"] == 1 and f["losses"] == 1 and f["last_trades"] == 2


def test_price_levels_in_limits(tmp_path):
    r = _runner_with_trades(tmp_path, [])
    lv = r._levels(50000.0, {"realized_vol_60m_bps": 30.0})
    assert "min_target_usd" not in lv and "long_target_at_least" not in lv and lv["stop_min_usd"] == pytest.approx(200.0) and lv["stop_max_usd"] == pytest.approx(300.0, abs=0.5)
    assert abs(lv["short_stop_between"][0] - 50200.0) < 0.1 and abs(lv["short_stop_between"][1] - 50300.0) < 0.5
