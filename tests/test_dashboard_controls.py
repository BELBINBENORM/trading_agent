"""Per-model On / Off, the 30-minute safety call, and the Variants view (grouped columns, one cell per prompt version)."""
import json
from dataclasses import replace

import pandas as pd

from config import CFG


def _hub(tmp_path, agents=(("a", "stub", "x"), ("b", "stub", "y"))):
    from dashboard import Hub
    from data import mt5_feed
    from run_shadow import MultiShadowRunner
    cfg = replace(CFG, provider="stub", model_id="stub-v1", agents=agents, state_dir=str(tmp_path / "st"), log_dir=str(tmp_path / "lg"),
                  report_dir=str(tmp_path / "rp"), risk_per_trade_usd=50.0, min_reward_risk=0.0, contract_size=1.0)
    m = MultiShadowRunner(cfg, "run1", provider="stub")
    h = Hub()
    h.add(cfg.symbol, m.agents, cfg, "run1", runner=m)
    return h, m, cfg, mt5_feed


def test_safety_call_is_30_minutes():
    assert CFG.heartbeat_min == 30


def test_every_model_starts_off_and_switches_one_at_a_time(tmp_path):
    h, m, cfg, _ = _hub(tmp_path)
    assert {n: r.mode for n, r in m.agents.items()} == {"a": "stopped", "b": "stopped"}      # default OFF
    res = h.control(None, "start", "a")                          # per model, every active symbol
    assert res["ok"] and res["status"][cfg.symbol]["pending"] is True
    assert m.agents["a"]._cmd == "start" and m.agents["b"]._cmd is None
    for r in m.agents.values():
        r._cmd = None
    assert h.control(cfg.symbol, "stop", "b")["ok"] and m.agents["b"]._cmd == "stop" and m.agents["a"]._cmd is None
    for r in m.agents.values():
        r._cmd = None
    assert h.control(cfg.symbol, "start")["ok"] and {r._cmd for r in m.agents.values()} == {"start"}     # old per-symbol button still works
    assert h.control(None, "start", "nobody")["ok"] is False and h.control(cfg.symbol, "start", "nobody")["ok"] is False
    assert h.control(None, "start")["ok"] is False and h.control(cfg.symbol, "pause", "a")["ok"] is False


def test_variant_columns_come_from_config_in_group_order():
    from dashboard import VARIANTS
    keys = [k for k, _l, _g in VARIANTS]
    assert keys[0] == "none" and set(keys[1:]) == {f"agent_stop{int(b)}" for b in CFG.variant_stops_bps} | {k for k, *_ in CFG.trail_variants}
    groups = [g for _k, _l, g in VARIANTS]
    seen = []
    for g in groups:                                              # every group is one contiguous block
        assert g not in seen[:-1]
        if not seen or seen[-1] != g:
            seen.append(g)


def test_variants_are_split_by_prompt_version(tmp_path):
    h, m, cfg, feed = _hub(tmp_path)
    for r in m.agents.values():
        r._cmd = "start"
    df = feed.synthetic(days=3, seed=5)
    m.handle_commands(df)
    for i in range(1500, len(df)):
        m.step(df, i)
    h.update(cfg.symbol, df)
    st = h.state()
    json.dumps(st, default=str)
    assert st["versions"] == [h.prompt_version]
    a = st["agents"][0]
    v = a["variants_v"]
    assert set(v) == {"__all__", h.prompt_version}
    cell = v[h.prompt_version][cfg.symbol]
    assert cell["none"]["n"] > 0 and cell["none"]["n"] == v["__all__"][cfg.symbol]["none"]["n"]
    assert {k for k, _l, _g in st["variant_cols"]} <= set(cell)
    assert cell["mfe"][1] > 0 and cell["trbe10"]["n"] > 0 and cell["agent_stop80"]["n"] > 0
    assert abs(cell["none"]["total"] - sum(t["net_bps"] for t in m.agents[a["name"]].agent_book.trades)) < 1e-6
    # why-counters for the Calls table exist (they explain a model that never trades)
    assert "gate_why" in a["calls"]["cur"] and "err_why" in a["calls"]["cur"]


def test_old_runs_of_another_version_get_their_own_bucket(tmp_path):
    from dashboard import variants_by_version
    row = lambda nb: {"net_bps": nb, "mfe_bps": 10.0, "mae_bps": -5.0}
    out = variants_by_version({"p1": {"none": [row(2.0), row(4.0)], "trbe10": [row(5.0), row(5.0)]},
                               "p2": {"none": [row(-1.0)], "trbe10": [row(0.0)]}})
    assert out["p1"]["none"] == {"n": 2, "total": 6.0, "mean": 3.0} and out["p1"]["trbe10"]["mean"] == 5.0
    assert out["p2"]["none"]["n"] == 1 and out["__all__"]["none"]["n"] == 3 and out["__all__"]["none"]["total"] == 5.0
    assert out["__all__"]["mfe"] == [30.0, 3] and out["p1"]["agent_stop30"]["n"] == 0


def test_key_pool_lists_labels_and_key_ignore_removes_one(monkeypatch):
    from llm_client import build_keys
    for k in list(__import__("os").environ):
        if k.endswith("_GEMINI_API_KEY") or k == "GEMINI_API_KEY":
            monkeypatch.delenv(k)
    monkeypatch.setenv("1_GEMINI_API_KEY", "key-one-aaaa")
    monkeypatch.setenv("2_GEMINI_API_KEY", "key-two-bbbb")
    monkeypatch.setenv("GEMINI_API_KEY", "key-plain-cccc")          # a plain key left in the environment is the usual 3rd key
    cfg = replace(CFG, symbol="BTCUSD#")
    assert [k.label for k in build_keys(cfg, {}, "GEMINI_API_KEY")] == ["1_GEMINI_API_KEY", "2_GEMINI_API_KEY", "GEMINI_API_KEY"]
    monkeypatch.setenv("KEY_IGNORE", "GEMINI_API_KEY")
    assert [k.label for k in build_keys(cfg, {}, "GEMINI_API_KEY")] == ["1_GEMINI_API_KEY", "2_GEMINI_API_KEY"]


# ---------------------------------------------------------------- p4.9: NEW_ENTRIES, paused calls, version multi-select
def _risk_inputs(tmp_path):
    from risk import DailyState
    cfg = replace(CFG, contract_size=1.0, risk_per_trade_usd=1e6, state_dir=str(tmp_path))
    ts = pd.Timestamp("2026-12-11 10:00", tz="UTC")
    return cfg, ts, DailyState(cfg, path=str(tmp_path / "d.json")), {"price": 90000.0, "spread_bps": 3.0}


def test_entry_blocker_agrees_with_the_gate(tmp_path):
    from agent import Decision
    from risk import entry_blocker, gate
    cfg, ts, st, ctx = _risk_inputs(tmp_path)
    d = Decision(action="long", confidence=0.6, invalidation_price=90000.0 * 0.995, target_price=90000.0 * 1.006, thesis="t")
    assert entry_blocker([], st, ts, cfg, ctx) is None and gate(d, ctx, [], st, ts, cfg)[0] is True
    st.s["realised_bps"] = -(cfg.daily_loss_limit_bps - cfg.min_stop_bps + 5)           # less than one minimum stop of allowance left
    code, text = entry_blocker([], st, ts, cfg, ctx)
    assert code == "total_risk_over_limit" and "smallest stop" in text
    assert gate(d, ctx, [], st, ts, cfg)[1] == "total_risk_over_limit"
    st.s["realised_bps"] = 0.0
    st.s["cooldown_until"] = (ts + pd.Timedelta(minutes=20)).isoformat()
    assert entry_blocker([], st, ts, cfg, ctx)[0] == "cooldown" and gate(d, ctx, [], st, ts, cfg)[1] == "cooldown"
    assert entry_blocker([], st, ts + pd.Timedelta(minutes=21), cfg, ctx) is None


def test_limits_tell_the_model_when_entries_are_blocked(tmp_path):
    from data import mt5_feed
    from context import build_context
    h, m, cfg, _ = _hub(tmp_path, agents=(("a", "stub", "x"),))
    r = m.agents["a"]
    df = mt5_feed.synthetic(days=1, seed=5)
    ctx = build_context(df, len(df) - 1, [], r.cfg)
    ne = r._limits(ctx, df.index[-1])["NEW_ENTRIES"]
    assert ne["allowed"] is True and "blocked_by" not in ne
    assert ne["min_target_bps"] == max(r.cfg.min_target_bps, r.cfg.min_reward_risk * ne["min_stop_bps"]) >= 8
    r.state.s["cooldown_until"] = (df.index[-1] + pd.Timedelta(minutes=30)).isoformat()
    ne = r._limits(ctx, df.index[-1])["NEW_ENTRIES"]
    assert ne["allowed"] is False and ne["blocked_by"].startswith("cooldown until")


def test_no_model_call_while_no_trade_could_be_approved(tmp_path):
    from data import mt5_feed
    h, m, cfg, _ = _hub(tmp_path, agents=(("a", "stub", "x"),))
    r = m.agents["a"]
    r._cmd = "start"
    df = mt5_feed.synthetic(days=2, seed=5)
    m.handle_commands(df)
    calls = []
    real = r._run_call
    r._run_call = lambda *a, **k: (calls.append(a[1]), real(*a, **k))[1]
    r.state.s["cooldown_until"] = (df.index[-1] + pd.Timedelta(days=2)).isoformat()      # blocked for the whole test
    for i in range(1500, len(df)):
        r.step(df, i)
    assert calls == [] and r.blocked and "cooldown" in r.blocked and m.status()["blocked"]["a"] == r.blocked
    r.cfg = replace(r.cfg, skip_blocked_calls=False)                                      # switch off: the model is called again
    for i in range(len(df) - 200, len(df)):
        r.step(df, i)
    assert calls


def test_score_adds_up_the_ticked_prompt_versions(tmp_path):
    from data import mt5_feed
    h, m, cfg, _ = _hub(tmp_path, agents=(("a", "stub", "x"),))
    r = m.agents["a"]
    r._cmd = "start"
    df = mt5_feed.synthetic(days=3, seed=5)
    m.handle_commands(df)
    for i in range(1500, len(df)):
        m.step(df, i)
    h.update(cfg.symbol, df)
    cur = h.prompt_version
    a = h.state()["agents"][0]
    assert a["score"]["agent"]["n_trades_all"] == len(r.agent_book.trades) > 0 and a["score"]["runs"] == 1
    assert h.state()["score_versions"] == [cur]
    other = h.state(None, ["p0.0"])
    assert other["agents"][0]["score"]["agent"]["n_trades_all"] == 0 and other["score_versions"] == ["p0.0"]
    both = h.state(None, [cur, "p0.0"])["agents"][0]
    assert both["score"]["agent"]["n_trades_all"] == len(r.agent_book.trades) and both["score_by"][cfg.symbol]["runs"] == 1
    assert h.state(None, ["__all__"])["agents"][0]["score"]["total"] == a["score"]["total"]


def test_dashboard_ui_version_tracks_web_and_api(tmp_path, monkeypatch):
    import urllib.request
    import dashboard
    h, _m, _cfg, _ = _hub(tmp_path, agents=(("a", "stub", "x"),))
    f = tmp_path / "index.html"
    f.write_text("<h1>v1</h1>", encoding="utf-8")
    monkeypatch.setattr(dashboard, "WEB", str(f))
    srv = h.start(port=0)
    try:
        port = srv.server_address[1]
        v1 = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/version").read())["version"]
        st1 = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state").read())
        assert st1["ui_version"] == v1
        assert urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode() == "<h1>v1</h1>"
        import time, os
        os.utime(f, ns=(time.time_ns() + 1_000_000_000, time.time_ns() + 1_000_000_000))
        v2 = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/version").read())["version"]
        assert v2 != v1
    finally:
        srv.shutdown()
        srv.server_close()
