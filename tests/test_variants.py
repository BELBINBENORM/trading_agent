import os
from dataclasses import replace

import store
from config import CFG
from data import mt5_feed


def test_variants_mirror_agent_decisions_and_closed_calls(tmp_path):
    from run_shadow import ShadowRunner
    cfg = replace(CFG, start_stopped=False, skip_blocked_calls=False, risk_per_trade_usd=50.0, min_reward_risk=0.0, contract_size=1.0, provider="stub", model_id="stub-v1", state_dir=str(tmp_path / "st"),
                  log_dir=str(tmp_path / "lg"), report_dir=str(tmp_path / "rp"))
    r = ShadowRunner(cfg, "v")
    df = mt5_feed.synthetic(days=3, seed=5)
    for i in range(1500, len(df)): r.step(df, i)
    rep, (jp, mp) = r.finish()
    agent = {t["id"]: t for t in r.agent_book.trades}
    assert agent, "stub run should produce agent trades"
    keys = {f"agent_stop{int(b)}" for b in CFG.variant_stops_bps} | {k for k, *_ in CFG.trail_variants}     # every variant in config
    assert len(keys) == 17 and {"agent_stop40", "agent_stop60", "trlate20", "trlate30", "trbe15", "trhalftgt", "trstopscaled"} <= keys
    assert set(r.variant_books) == keys and set(rep["agent_stop_variants"]) == keys
    for k in keys:
        vt = r.variant_books[k].trades
        assert vt
        for t in vt:
            base = agent.get(t["id"][: -len(k) - 1])
            if base:                                   # same side and same entry as the agent trade
                assert base["side"] == t["side"] and base["entry_ts"] == t["entry_ts"]
            assert {"mfe_bps", "mae_bps", "peak_ts", "exit_reason"} <= set(t)
    assert all(t["exit_reason"] in ("stop", "target", "horizon", "agent_close", "trail") for k in keys for t in r.variant_books[k].trades)
    assert all(t["exit_reason"] != "trail" for t in r.agent_book.trades)          # the real book never trails
    assert all(t["exit_reason"] != "trail" for k in keys if k.startswith("agent_stop") for t in r.variant_books[k].trades)
    assert "agent_stop40" not in rep["beats_baseline_point_est"]    # variants never affect the verdict
    assert "Same agent decisions, different stops" in open(mp, encoding="utf-8").read()
    # variant trades are in the baseline trades file (single file, section_id on every row)
    strategies = {row.get("strategy") for row in store.read_rows(r.journal.baseline_path)}
    assert keys <= strategies
    # every code exit (everything except agent_close) was followed by a closed_<id> call
    called = {n for d in store.read_rows(r.journal.decisions_path) for n in d["triggers"]}
    exits = [t for t in r.agent_book.trades if t["exit_reason"] != "agent_close"]
    assert exits and all(f"closed_{t['id']}" in called for t in exits)
