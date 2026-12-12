"""Arm logging: trade / decision columns, logs/arms.jsonl, error_class, mixed-arm warning, By arm table, compare_arms.py,
and the budget skip for entry calls while a trade is open."""
import csv
import json
from dataclasses import replace

import pandas as pd
import pytest

import arms
import gates
import store
from agent import PROMPTS, Decision, Plan
from config import CFG, PROMPT_VERSION
from tests.test_dashboard_controls import _hub

TRADE_COLS = ("prompt_version", "model_id", "arm_id", "dev_mode", "entry_trigger", "confidence_at_entry", "call_latency_s",
              "spread_bps_entry", "spread_bps_exit", "mfe_bps", "mae_bps", "age_min", "stop_src", "lots", "risk_values")


def _started(tmp_path, days=3, agents=(("a", "stub", "x"),)):
    h, m, cfg, feed = _hub(tmp_path, agents=agents)
    for r in m.agents.values():
        r._cmd = "start"
    df = feed.synthetic(days=days, seed=5)
    m.handle_commands(df)
    return h, m, cfg, df


# ------------------------------------------------------------------ A1 / A2: rows
def test_trade_and_baseline_rows_carry_the_arm_columns(tmp_path):
    h, m, cfg, df = _started(tmp_path)
    for i in range(1500, len(df)):
        m.step(df, i)
    r = m.agents["a"]
    rows = store.read_rows(r.journal.trades_path)
    assert rows
    for t in rows:
        assert all(k in t for k in TRADE_COLS), [k for k in TRADE_COLS if k not in t]
        assert t["prompt_version"] == PROMPT_VERSION and t["risk_version"] == "default"
        assert t["arm_id"] == f"{PROMPT_VERSION}|default"
        assert t["model_id"] == r.cfg.model_id and t["dev_mode"] is bool(cfg.dev_mode)
        assert set(t["risk_values"]) == set(gates.KEYS) and t["risk_values"]["max_open_positions"] == cfg.max_open_positions
        assert t["entry_trigger"] and t["confidence_at_entry"] is not None and t["call_latency_s"] is not None
        assert t["spread_bps_entry"] is not None and t["spread_bps_exit"] is not None and t["age_min"] >= 0
    base = store.read_rows(r.journal.baseline_path)
    assert base and all(b["arm_id"] == f"{PROMPT_VERSION}|default" and b["prompt_version"] == PROMPT_VERSION for b in base)
    dec = store.read_rows(r.journal.decisions_path)
    assert dec and all(d["arm_id"] == f"{PROMPT_VERSION}|default" and d["error_class"] == "ok" and "dev_mode" in d
                       and set(d["risk_values"]) == set(gates.KEYS) for d in dec)


def test_risk_values_are_snapshotted_when_the_trade_opens(tmp_path):
    h, m, cfg, df = _started(tmp_path, days=1)
    r = m.agents["a"]
    assert h.gates_op({"agent": "a", "op": "save", "values": {"min_reward_risk": 1.0}, "note": "first"})["ok"]
    ts, px = pd.Timestamp("2026-12-11 10:00", tz="UTC"), 90000.0
    d = Decision(action="long", confidence=0.7, invalidation_price=px * 0.995, target_price=px * 1.01, thesis="t", horizon_min=1, lots=0.01)
    r._call_meta = {"prompt_version": PROMPT_VERSION, "latency_s": 1.25}
    r._apply(d, 50.0, True, {"price": px}, ts, ["heartbeat"])
    pos = r.agent_book.open[0]
    assert pos["risk_values"]["min_reward_risk"] == 1.0 and pos["arm_id"] == f"{PROMPT_VERSION}|v1"
    assert h.gates_op({"agent": "a", "op": "save", "values": {"min_reward_risk": 2.0}, "note": "second"})["ok"]
    assert r.cfg.min_reward_risk == 2.0 and pos["risk_values"]["min_reward_risk"] == 1.0         # a later gate edit changes nothing
    pos["horizon_min"] = 1
    bar = lambda sp: pd.Series({"open": px, "high": px, "low": px, "close": px, "spread_bps": sp})
    assert list(r.agent_book.advance(ts + pd.Timedelta(minutes=1), bar(1.5))) == []             # entry fills here
    out = list(r.agent_book.advance(ts + pd.Timedelta(minutes=2), bar(2.5)))                     # horizon exit
    assert len(out) == 1
    t = out[0]
    t["risk_version"] = r._open_ver.pop(t["id"])
    r._finish_trade_row(t)
    assert t["risk_values"]["min_reward_risk"] == 1.0 and t["arm_id"] == f"{PROMPT_VERSION}|v1"
    assert (t["spread_bps_entry"], t["spread_bps_exit"], t["call_latency_s"], t["confidence_at_entry"]) == (1.5, 2.5, 1.25, 0.7)
    assert t["entry_trigger"] == "heartbeat" and t["age_min"] == 1.0 and t["lots"] == 0.01 and t["stop_src"]
    assert "mfe_bps" in t and "mae_bps" in t


def test_rejected_entry_row_has_side_stop_gain_confidence_and_error_class(tmp_path):
    h, m, cfg, df = _started(tmp_path, days=1)
    r = m.agents["a"]
    px, ts = 90000.0, df.index[-1]
    d = Decision(action="long", confidence=0.66, invalidation_price=px * 0.994, target_price=px * 1.012, thesis="t")
    ctx = {"price": px, "spread_bps": 1.0, "stretch_bps_ema100": 0.0}
    meta = {"latency_s": 0.5, "llm_error": None, "prompt_version": PROMPT_VERSION}
    r._log_call(ts, ["heartbeat"], Plan(decisions=[d]), meta, [(d, False, "total_risk_over_limit")], ctx, 1)
    row = store.read_rows(r.journal.decisions_path)[-1]
    assert row["gate_approved"] is False and row["gate_reason"] == "total_risk_over_limit" and row["proposed_side"] == "long"
    assert row["stop_bps_requested"] == pytest.approx(60.0, abs=0.1) and row["gain_bps"] == pytest.approx(120.0, abs=0.1)
    assert row["confidence"] == 0.66 and row["error_class"] == "ok" and row["arm_id"] == f"{PROMPT_VERSION}|default"
    bad = Plan(valid_json=False, error="http_429")
    r._log_call(ts, ["heartbeat"], bad, dict(meta, llm_error="http_429"), [], ctx, 1)
    assert store.read_rows(r.journal.decisions_path)[-1]["error_class"] == "http_429"


def test_error_class_mapping():
    ec = arms.error_class
    assert ec(None, None) == "ok" and ec("", "") == "ok"
    assert ec("exc_ReadTimeout", "exc_ReadTimeout") == "timeout" and ec("exc_ConnectTimeout") == "timeout"
    assert ec("http_429", "http_429") == "http_429"
    assert ec("http_503") == "http_503" and ec("http_502") == "http_503" and ec("exc_ConnectionError") == "http_503"
    assert ec("http_401") == "http_401" and ec("http_403") == "http_401" and ec("missing_api_key") == "http_401"
    assert ec("all_keys_exhausted", "all_keys_exhausted") == "keys_exhausted"
    assert ec("truncated_length") == "truncated"
    assert ec(None, "Expecting value: line 1 column 1 (char 0) (answer cut off: finish_reason=length)") == "truncated"
    assert ec(None, "Expecting value: line 1 column 1 (char 0)") == "parse_error" and ec("empty_content") == "parse_error"
    assert all(ec(e) in arms.ERROR_CLASSES for e in ("http_500", "exc_JSONDecodeError", "prompt_parse_failed", "weird"))


# ------------------------------------------------------------------ A3 / A5: arms.jsonl and the mixed-arm warning
def test_arms_jsonl_gets_a_row_at_start_and_on_every_version_change(tmp_path, monkeypatch):
    h, m, cfg, _ = _hub(tmp_path, agents=(("a", "stub", "x"), ("b", "stub", "y")))
    path = arms.arms_path(cfg.log_dir)
    rows = store.read_rows(path)
    assert sorted(x["agent"] for x in rows) == ["a", "b"]
    first = next(x for x in rows if x["agent"] == "a")
    assert first["arm_id"] == f"{PROMPT_VERSION}|default" and first["note"] == "run start" and first["model_id"] == "stub-a"
    assert {"ts", "symbol", "agent", "model_id", "arm_id", "prompt_version", "risk_version", "risk_values", "note", "dev_mode",
            "section_id"} <= set(first)
    assert set(first["risk_values"]) == set(gates.KEYS) and first["section_id"] == "run1"
    assert h.gates_op({"agent": "a", "op": "save", "values": {"min_reward_risk": 1.0}, "note": "tight rr"})["ok"]
    rows = store.read_rows(path)
    assert len(rows) == 3 and rows[-1]["agent"] == "a" and rows[-1]["arm_id"] == f"{PROMPT_VERSION}|v1"
    assert rows[-1]["note"] == "tight rr" and rows[-1]["risk_values"]["min_reward_risk"] == 1.0
    other = "p9.9"                                                              # only p4.9 exists in agent.PROMPTS: add a test one
    monkeypatch.setitem(PROMPTS, other, PROMPTS[PROMPT_VERSION])
    assert h.gates_op({"agent": "a", "op": "prompt", "version": other, "note": "try other"})["ok"]
    rows = store.read_rows(path)
    assert len(rows) == 4 and rows[-1]["arm_id"] == f"{other}|v1" and rows[-1]["prompt_version"] == other and rows[-1]["note"] == "try other"
    assert h.gates_op({"agent": "a", "op": "enable"})["ok"]                         # no version change: no row
    assert len(store.read_rows(path)) == 4


def test_mixed_arm_warning(tmp_path, capsys):
    mk = lambda i, a: {"net_bps": 1.0, "exit_ts": f"2026-12-01 10:{i:02d}:00", "arm_id": a}
    one = [mk(i, "p4.9|default") for i in range(5)]
    assert arms.mixed_arm_warning("a", "BTCUSD#", one, "p4.9|default") is None
    assert "mixed arms" in arms.mixed_arm_warning("a", "BTCUSD#", one, "p4.9|v1")                          # active arm differs
    assert "mixed arms" in arms.mixed_arm_warning("a", "BTCUSD#", one + [mk(9, "p5.0|default")], "p5.0|default")
    old = arms.mixed_arm_warning("a", "BTCUSD#", [{"net_bps": 1.0, "exit_ts": "2026-12-01 10:00:00", "section_id": "s1", "risk_version": "default"}],
                                 "p4.9|default", {"s1": "p4.9"})                                              # old row: version from its section
    assert old is None
    # only the last 150 trades count
    many = [mk(0, "p0|default")] + [mk(1, "p4.9|default") for _ in range(150)]
    assert arms.mixed_arm_warning("a", "BTCUSD#", many, "p4.9|default") is None
    # in the runner: trades of another arm already in the file, then a version change prints the warning
    h, m, cfg, _ = _hub(tmp_path, agents=(("a", "stub", "x"),))
    r = m.agents["a"]
    store.append(r.journal.trades_path, "old", cfg.symbol, "a", dict(mk(1, f"{PROMPT_VERSION}|default"), side="long"))
    capsys.readouterr()
    assert h.gates_op({"agent": "a", "op": "save", "values": {"min_reward_risk": 1.0}, "note": "x"})["ok"]
    assert "WARNING mixed arms" in capsys.readouterr().out


def test_a_logging_failure_never_stops_the_loop(tmp_path, monkeypatch):
    h, m, cfg, df = _started(tmp_path, days=2)
    r = m.agents["a"]

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(store, "append", boom)
    r.journal.log_decision({"x": 1})
    r.journal.log_trade({"net_bps": 1.0})
    r.journal.log_baseline("random", {"net_bps": 1.0}, prompt_version="p", arm_id="p|d")
    assert r.journal.write_errors == 3 and r.journal.recent(1) == [{"net_bps": 1.0}]
    assert arms.log_arm(cfg.log_dir, {"agent": "a"}) is False
    assert h.gates_op({"agent": "a", "op": "save", "values": {"min_reward_risk": 1.0}})["ok"]         # arm row fails inside, no exception
    for i in range(1500, 1600):
        m.step(df, i)


# ------------------------------------------------------------------ A6: budget skip
def test_entry_calls_are_skipped_while_the_budget_is_used_but_reviews_continue(tmp_path):
    import shadow_scorer as sc
    h, m, cfg, df = _started(tmp_path, days=2)
    r = m.agents["a"]
    r.trig.first_done = True
    i = next(k for k in range(1600, len(df)) if df["spread_bps"].iloc[k] <= 3.0)
    ts, px = df.index[i], float(df["close"].iloc[i])
    calls = []
    r._run_call = lambda df_, i_, ctx, names: calls.append(list(names))
    pos = sc.new_position("P1", "long", px, 200.0, 600, "t", "s", ts - pd.Timedelta(minutes=5), r.cfg, lots=0.01)   # its stop uses more than the 150 bps allowance
    pos.update(entry_px=px, entry_raw=px, opened_at=ts - pd.Timedelta(minutes=5))
    r.agent_book.open.append(pos)
    r.state.s.update(day=str(ts.date()), realised_bps=0.0)
    wake = {"type": "after_minutes", "value": 1.0, "why": "w", "at": ts - pd.Timedelta(minutes=1), "expires": ts + pd.Timedelta(minutes=60)}
    r.trig.wake[:] = [dict(wake)]
    r.trig.last_any = ts - pd.Timedelta(minutes=100)                  # the 30-minute safety call is due too
    # 1) open trade + budget used: heartbeat and the model's own wake condition are entry-type calls -> none, wake stays armed
    r.step(df, i)
    assert calls == [] and r.blocked and "loss allowance" in r.blocked and r.trig.entry_blocked is True
    assert len(r.trig.wake) == 1 and r.trig.fired_today.get(ts.date(), 0) == 0         # nothing consumed, nothing counted
    # 2) the skip switched off: the same bar calls the model (this is what used to happen with a trade open)
    r.cfg = replace(r.cfg, skip_blocked_calls=False)
    r.step(df, i)
    assert len(calls) == 1 and r.trig.entry_blocked is False
    # 3) skip on, trade going against us: the REVIEW call is still made, and only that
    calls.clear()
    r.cfg = replace(r.cfg, skip_blocked_calls=True)
    r.trig.wake[:] = [dict(wake)]
    r.trig.last_any = ts - pd.Timedelta(minutes=100)
    pos.update(entry_px=px * 1.01, entry_raw=px * 1.01, stop_px=px * 1.01 * 0.98)
    r.step(df, i)
    assert calls == [["adverse_P1"]]
    # 4) nothing open and budget used: no call at all (unchanged behaviour)
    calls.clear()
    r.agent_book.open.clear()
    r.trig.last_any = ts - pd.Timedelta(minutes=100)
    r.state.s["realised_bps"] = -200.0                                # allowance below zero: blocked even with DEVELOPER_MODE=1 (smallest stop is 0 there)
    r.step(df, i)
    assert calls == [] and r.blocked


# ------------------------------------------------------------------ A7 / A8: By arm table and compare_arms.py
def _fixture_logs(log_dir, agent="m1"):
    sym = CFG.symbol
    for d in ({"ts": "2026-12-01 10:00:00+00:00", "valid_json": True, "action": "wait"},
              {"ts": "2026-12-02 09:00:00+00:00", "valid_json": False, "action": "wait", "llm_error": "http_429", "parse_error": "http_429"}):
        store.append(store.path(log_dir, sym, agent, "decisions"), "s1", sym, agent,
                     dict(d, prompt_version="p4.9", risk_version="default", model_id="m1"))
    trades = ((10.0, "long", "2026-12-01 10:00:00+00:00"), (-4.0, "short", "2026-12-01 12:00:00+00:00"), (6.0, "long", "2026-12-02 09:00:00+00:00"))
    for net, side, ts in trades:                                       # old rows: no arm_id, no prompt_version
        store.append(store.path(log_dir, sym, agent, "trades"), "s1", sym, agent,
                     {"net_bps": net, "side": side, "entry_ts": ts, "exit_ts": ts, "risk_version": "default"})
    for strat, net in (("ema_rsi", 2.0), ("ema_rsi", 4.0), ("random", -1.0)):
        store.append(store.path(log_dir, sym, agent, "baseline_trades"), "s1", sym, agent,
                     {"strategy": strat, "net_bps": net, "entry_ts": "2026-12-01 11:00:00+00:00", "exit_ts": "2026-12-01 11:30:00+00:00"})


def test_compare_arms_on_a_three_trade_fixture(tmp_path):
    import compare_arms
    logs = tmp_path / "lg"
    _fixture_logs(str(logs))
    out = tmp_path / "reports" / "arm_compare.csv"
    rows = compare_arms.main(["--log-dir", str(logs), "--out", str(out)])
    assert len(rows) == 1
    r = rows[0]
    assert r["model"] == "m1" and r["arm_id"] == "p4.9|default"                                     # version derived from the decisions log
    assert r["trades"] == 3 and r["mean_bps"] == pytest.approx(4.0) and r["total_bps"] == pytest.approx(12.0)
    assert r["win_pct"] == pytest.approx(2 / 3) and r["avg_win"] == pytest.approx(8.0) and r["avg_loss"] == pytest.approx(-4.0)
    assert r["payoff"] == pytest.approx(2.0)
    assert r["ema_rsi_mean"] == pytest.approx(3.0) and r["edge_ema_rsi"] == pytest.approx(1.0)
    assert r["random_mean"] == pytest.approx(-1.0) and r["edge_random"] == pytest.approx(5.0)
    assert r["long_mean"] == pytest.approx(8.0) and r["long_n"] == 2 and r["short_mean"] == pytest.approx(-4.0) and r["short_n"] == 1
    assert r["calls"] == 2 and r["valid_pct"] == pytest.approx(0.5) and r["errors"] == {"http_429": 1}
    assert r["ci_lo"] is not None and r["ci_lo"] <= 4.0 <= r["ci_hi"] and r["enough"] is False
    csv_rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert len(csv_rows) == 1 and csv_rows[0]["arm_id"] == "p4.9|default" and csv_rows[0]["err_http_429"] == "1" and csv_rows[0]["trades"] == "3"
    since = compare_arms.main(["--log-dir", str(logs), "--out", str(out), "--since", "2026-12-02"])
    assert since[0]["trades"] == 1 and since[0]["mean_bps"] == pytest.approx(6.0) and since[0]["calls"] == 1
    assert compare_arms.find_agents(str(logs), CFG.symbol) == ["m1"]                                # the baseline file is not an agent


def test_by_arm_table_splits_arms_and_flags_enough_data():
    mk = lambda i, a, net: {"net_bps": net, "side": "long", "arm_id": a, "entry_ts": f"2026-12-{1 + i % 5:02d} 10:00:00", "section_id": "s"}
    trades = [mk(i, "p4.9|default", 1.0) for i in range(150)] + [mk(i, "p4.9|v1", -1.0) for i in range(10)]
    dec = [{"arm_id": "p4.9|default", "valid_json": True}, {"arm_id": "p4.9|v1", "valid_json": False, "error_class": "timeout"}]
    t = {x["arm_id"]: x for x in arms.build_arm_table("m", trades, dec, [])}
    assert t["p4.9|default"]["enough"] is True and t["p4.9|v1"]["enough"] is False
    assert t["p4.9|v1"]["errors"] == {"timeout": 1} and t["p4.9|v1"]["valid_pct"] == 0.0 and t["p4.9|default"]["edge_ema_rsi"] is None


def test_dashboard_state_has_the_by_arm_table_only_when_asked(tmp_path):
    h, m, cfg, df = _started(tmp_path)
    for i in range(1500, len(df)):
        m.step(df, i)
    h.update(cfg.symbol, df)
    assert h.state()["agents"][0]["arms"] is None                                                   # not built on a normal poll
    rows = h.state(arms=True)["agents"][0]["arms"]
    assert rows and rows[0]["arm_id"] == f"{PROMPT_VERSION}|default" and rows[0]["trades"] == len(m.agents["a"].agent_book.trades)
    assert rows[0]["calls"] == len(m.agents["a"].decisions) and rows[0]["model"] == "a"
    json.dumps(h.state(arms=True), default=str)
