import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from dataclasses import replace
from config import CFG
from data import mt5_feed


def test_variants_mirror_agent_decisions(tmp_path):
    from run_shadow import ShadowRunner
    cfg = replace(CFG, provider="stub", model_id="stub-v1", state_dir=str(tmp_path / "st"),
                  log_dir=str(tmp_path / "lg"), report_dir=str(tmp_path / "rp"))
    r = ShadowRunner(cfg, "v")
    df = mt5_feed.synthetic(days=3, seed=5)
    for i in range(1500, len(df)): r.step(df, i)
    rep, (jp, mp) = r.finish()
    agent = {t["id"]: t for t in r.agent_book.trades}
    assert agent, "stub run should produce agent trades"
    for k, stop in (("agent_stop40", 40.0), ("agent_stop60", 60.0)):
        vt = r.variant_books[k].trades
        assert vt and all(t["stop_bps"] == stop for t in vt)
        for t in vt:
            base = agent.get(t["id"].rsplit("_", 2)[0])
            if base:                                   # same side and same entry as the agent trade
                assert base["side"] == t["side"] and base["entry_ts"] == t["entry_ts"]
    assert set(rep["agent_stop_variants"]) == {"agent_stop40", "agent_stop60"}
    assert "Same agent decisions, different stops" in open(mp, encoding="utf-8").read()
    assert "agent_stop40" not in rep["beats_baseline_point_est"]    # variants never affect the verdict
