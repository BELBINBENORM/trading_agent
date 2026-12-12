"""Per-model gate versions (dashboard popup): saved, restored after a restart, new gates, enable / disable."""
from dataclasses import replace

import pandas as pd

import gates
from agent import Decision
from config import CFG
from risk import DailyState, gate
from tests.test_dashboard_controls import _hub


def test_validate_rejects_bad_values_and_unknown_keys():
    ok, err = gates.validate({"min_reward_risk": "1.0", "max_open_positions": 2})
    assert err is None and ok["min_reward_risk"] == 1.0 and ok["max_open_positions"] == 2 and isinstance(ok["max_open_positions"], int)
    assert gates.validate({"nope": 1})[1].startswith("unknown")
    assert "between" in gates.validate({"min_confidence": 1.5})[1]
    assert "Min stop" in gates.validate({"min_stop_bps": 80, "max_stop_bps": 50})[1]
    assert gates.validate({"session_hours_utc": "11-15,3-7"})[1] is None
    assert gates.validate({"session_hours_utc": "abc"})[1] and gates.validate({"session_hours_utc": "5-25"})[1]


def test_hours_allowed_incl_wrap():
    assert gates.hours_allowed("", 3) and gates.hours_allowed("11-15", 11) and gates.hours_allowed("11-15", 15)
    assert not gates.hours_allowed("11-15", 16) and gates.hours_allowed("3-7,11-15", 5)
    assert gates.hours_allowed("22-2", 23) and gates.hours_allowed("22-2", 1) and not gates.hours_allowed("22-2", 12)


def test_versions_are_kept_and_survive_a_restart(tmp_path):
    g = gates.GateStore(str(tmp_path), "m1", CFG)
    assert g.active_id == "default" and g.values() == gates.defaults(CFG) and g.enabled
    v1, _ = g.save_version({"min_reward_risk": 1.0}, "first")
    v2, _ = g.save_version({"max_open_positions": 1}, "second")
    assert (v1, v2) == ("v1", "v2") and g.active_id == "v2"
    assert g.values()["min_reward_risk"] == 1.0 and g.values()["max_open_positions"] == 1     # v2 builds on the active values
    g2 = gates.GateStore(str(tmp_path), "m1", CFG)                                            # "restart"
    assert g2.active_id == "v2" and g2.values() == g.values()
    assert [v["id"] for v in g2.view()["versions"]] == ["default", "v2", "v1"]               # default first, then newest first
    assert g2.get("v1")["max_open_positions"] == CFG.max_open_positions                       # old version unchanged
    assert g2.select("default") and g2.values() == gates.defaults(CFG) and not g2.select("v9")
    assert g2.save_version({"min_confidence": 9})[0] is None and len(g2.d["versions"]) == 2    # a bad save writes nothing
    g2.set_enabled(False)
    assert gates.GateStore(str(tmp_path), "m1", CFG).enabled is False


def _d(conf=0.8):
    px = 90000.0
    return Decision(action="long", confidence=conf, invalidation_price=px * 0.995, target_price=px * 1.01, thesis="t"), {"price": px, "spread_bps": 2.0}


def test_new_gates_in_the_risk_gate(tmp_path):
    ts = pd.Timestamp("2026-12-11 10:00", tz="UTC")
    base = replace(CFG, contract_size=1.0, risk_per_trade_usd=1e6, state_dir=str(tmp_path))
    d, ctx = _d(0.5)
    st = DailyState(base, path=str(tmp_path / "s.json"))
    assert gate(d, ctx, [], st, ts, base)[0] is True                                           # all new gates off: unchanged
    assert gate(d, ctx, [], st, ts, replace(base, min_confidence=0.65))[1] == "confidence_too_low"
    assert gate(_d(0.7)[0], ctx, [], st, ts, replace(base, min_confidence=0.65))[0] is True
    assert gate(d, ctx, [], st, ts, replace(base, session_hours_utc="11-15"))[1] == "outside_session"
    assert gate(d, ctx, [], st, ts, replace(base, session_hours_utc="9-11"))[0] is True
    cap = replace(base, max_trades_per_day=2)
    st.record_entry(ts); st.record_entry(ts)
    assert gate(d, ctx, [], st, ts, cap)[1] == "max_trades_per_day"
    assert gate(d, ctx, [], st, ts + pd.Timedelta(days=1), cap)[0] is True                     # a new UTC day resets the count


def test_saved_version_is_used_after_restart_and_disabled_model_never_starts(tmp_path):
    h, m, cfg, _ = _hub(tmp_path, agents=(("a", "stub", "x"), ("b", "stub", "y")))
    r = m.agents["a"]
    res = h.gates_op({"agent": "a", "op": "save", "values": {"min_reward_risk": 1.0, "max_open_positions": 1}, "note": "plan"})
    assert res["ok"] and res["gates"]["agents"]["a"]["active"] == "v1"
    assert r.cfg.min_reward_risk == 1.0 and r.cfg.max_open_positions == 1 and r.state.cfg.max_open_positions == 1 and r.trig.cfg.max_open_positions == 1
    assert m.agents["b"].cfg.max_open_positions == cfg.max_open_positions                      # only model "a" changed
    from run_shadow import MultiShadowRunner                                                  # restart: new process, same state dir
    m2 = MultiShadowRunner(cfg, "run2", provider="stub")
    assert m2.agents["a"].cfg.min_reward_risk == 1.0 and m2.agents["a"].gates.active_id == "v1"
    assert m2.agents["b"].gates.active_id == "default"
    assert h.gates_op({"agent": "a", "op": "save", "values": {"min_confidence": 7}})["ok"] is False
    # disable: persisted, Start is refused, header Start skips it
    assert h.gates_op({"agent": "a", "op": "disable"})["ok"]
    assert h.control(None, "start", "a")["ok"] is False
    assert m.agents["a"]._cmd == "stop"                                                       # disabling winds the model down
    for x in m.agents.values():
        x._cmd = None
    h.control(cfg.symbol, "start")
    assert m.agents["a"]._cmd is None and m.agents["b"]._cmd == "start"
    assert MultiShadowRunner(cfg, "run3", provider="stub").agents["a"].mode == "stopped"
    assert h.gates_op({"agent": "a", "op": "enable"})["ok"] and h.control(None, "start", "a")["ok"]
    assert h.gates_op({"agent": "a", "op": "select", "version": "default"})["ok"] and r.cfg.min_reward_risk == cfg.min_reward_risk
    assert h.gates_op({"agent": "zzz", "op": "save"})["ok"] is False


def test_stale_entry_is_cancelled_and_close_gate_holds(tmp_path):
    from data import mt5_feed
    import shadow_scorer as sc
    from run_shadow import Book
    ts = pd.Timestamp("2026-12-11 10:00", tz="UTC")
    bar = pd.Series({"open": 90100.0, "high": 90200.0, "low": 90000.0, "close": 90150.0, "spread_bps": 2.0})
    for stale, filled in ((0.0, True), (20.0, True), (5.0, False), (10.0, False), (12.0, True)):   # the open is 11.1 bps above the call price
        b = Book(); b.stale_bps = stale
        b.open.append(sc.new_position("P1", "long", 90000.0, 50.0, 60, "t", "s", ts))
        list(b.advance(ts + pd.Timedelta(minutes=1), bar))
        assert bool(b.cancelled) == (not filled) and bool(b.open) == filled, stale
    # close gate
    h, m, cfg, _ = _hub(tmp_path, agents=(("a", "stub", "x"),))
    r = m.agents["a"]
    h.gates_op({"agent": "a", "op": "save", "values": {"min_close_hold_min": 20}})
    px = 90000.0
    r.agent_book.open.append(sc.new_position("P9", "long", px, 50.0, 60, "t", "s", ts))
    p = r.agent_book.open[0]
    p.update(entry_px=px, entry_raw=px, opened_at=ts, age_min=5.0)
    ctx = {"price": px}
    r._apply(Decision(action="close", position_id="P9", thesis="x"), None, True, ctx, ts, ["x"])
    assert p["close_requested"] is False and "ignored by code" in p["reviews"][-1]["why"]
    p["age_min"] = 25.0
    r._apply(Decision(action="close", position_id="P9", thesis="x"), None, True, ctx, ts, ["x"])
    assert p["close_requested"] is True


def test_decisions_and_trades_carry_the_gate_version(tmp_path):
    import json
    from data import mt5_feed
    h, m, cfg, _ = _hub(tmp_path, agents=(("a", "stub", "x"),))
    h.gates_op({"agent": "a", "op": "save", "values": {"min_reward_risk": 0.0}, "note": "t"})
    m.agents["a"]._cmd = "start"
    df = mt5_feed.synthetic(days=3, seed=5)
    m.handle_commands(df)
    for i in range(1500, len(df)):
        m.step(df, i)
    r = m.agents["a"]
    assert r.agent_book.trades and all(t["risk_version"] == "v1" for t in r.agent_book.trades)
    rows = [json.loads(x) for x in open(r.journal.decisions_path, encoding="utf-8")]
    assert rows and all(x["risk_version"] == "v1" for x in rows)
    assert h.state()["agents"][0]["risk_version"] == "v1" and h.state()["agents"][0]["enabled"] is True


def test_max_lot_gate_default_001_editable_per_model_and_never_raised_by_losses(tmp_path):
    ts = pd.Timestamp("2026-12-11 10:00", tz="UTC")
    assert CFG.size_hard_cap_lots == 0.01 and gates.defaults(CFG)["size_hard_cap_lots"] == 0.01
    assert any(f["key"] == "size_hard_cap_lots" and f["group"] == "Risk gates" for f in gates.schema())      # shown in the dashboard popup
    assert "between" in gates.validate({"size_hard_cap_lots": 0})[1] and "between" in gates.validate({"size_hard_cap_lots": 5})[1]
    base = replace(CFG, contract_size=1.0, risk_per_trade_usd=1e6, state_dir=str(tmp_path), cooldown_after_losses=99)
    st = DailyState(base, path=str(tmp_path / "s.json"))
    d, ctx = _d(0.7)
    assert gate(d, ctx, [], st, ts, base)[2].lots == 0.01
    st.record_trade(-5, ts); st.record_trade(-5, ts)                                    # losses: the next entry is still 0.01
    assert gate(d, ctx, [], st, ts, base)[2].lots == 0.01
    # per model: model A keeps 0.01, model B is saved with Max lot 0.03 and gets 0.03
    a = gates.GateStore(str(tmp_path), "a", CFG)
    b = gates.GateStore(str(tmp_path), "b", CFG)
    assert a.save_version({"risk_per_trade_usd": 100}, "risk")[1] is None                # a big $ budget, so only Max lot limits the size
    assert b.save_version({"size_hard_cap_lots": 0.03, "risk_per_trade_usd": 100}, "bigger")[1] is None
    ca, cb = gates.apply(base, gates.GateStore(str(tmp_path), "a", CFG).values()), gates.apply(base, gates.GateStore(str(tmp_path), "b", CFG).values())   # b reloaded = "restart"
    assert gate(d, ctx, [], st, ts, ca)[2].lots == 0.01 and gate(d, ctx, [], st, ts, cb)[2].lots == 0.03
