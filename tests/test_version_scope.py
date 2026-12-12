"""'Current prompt version only' score range: past runs written with another prompt version are excluded."""
import json
from types import SimpleNamespace as NS

import pandas as pd

import store
from config import CFG


def _write(cfg, name, kind, rows):
    p = store.path(cfg.log_dir, cfg.symbol, name, kind)
    for r in rows:
        store.append(p, r.pop("section_id"), cfg.symbol, name, r)


def _trade(sid, i, net):
    ts = pd.Timestamp("2026-12-01 10:00", tz="UTC") + pd.Timedelta(hours=i)
    return dict(section_id=sid, id=f"{sid}-{i}", side="long", net_bps=net, gross_bps=net + 1, entry_raw=90000.0,
                exit_raw=90100.0, entry_ts=str(ts), exit_ts=str(ts + pd.Timedelta(minutes=5)))


def _dec(sid, ver):
    return dict(section_id=sid, ts="2026-12-01 10:00", action="wait", valid_json=True, model_id="m", prompt_version=ver)


def _setup(tmp_path):
    from dataclasses import replace
    from dashboard import Dashboard
    cfg = replace(CFG, log_dir=str(tmp_path / "logs"), model_id="m")
    _write(cfg, "a", "trades", [_trade("old1", 0, 10.0), _trade("old2", 1, 100.0), _trade("same1", 2, 1.0), _trade("noVer", 3, 1000.0)])
    _write(cfg, "a", "decisions", [_dec("old1", "p0.1"), _dec("old2", "p0.1"), _dec("same1", "p9.9"), _dec("noVer", "")])
    return cfg, Dashboard({}, cfg, "cur")


def test_past_runs_carry_version_and_filter(tmp_path):
    from dashboard import Dashboard
    cfg, d = _setup(tmp_path)
    runs = d.past_runs("a", "cur", "m")
    assert {r["run"]: r["version"] for r in runs} == {"old1": "p0.1", "old2": "p0.1", "same1": "p9.9", "noVer": ""}
    assert [r["run"] for r in Dashboard.same_version(runs, "p9.9")] == ["same1"]


def test_hub_version_set_excludes_other_versions(tmp_path):
    from dashboard import Hub
    cfg, d = _setup(tmp_path)
    book = lambda tr: NS(trades=tr, open=[])
    cur = [dict(_trade("cur", 9, 5.0), entry_ts=pd.Timestamp(_trade("cur", 9, 5)["entry_ts"]),
                exit_ts=pd.Timestamp(_trade("cur", 9, 5)["exit_ts"]), exit_reason="t", setup="s", thesis="t")]
    runner = NS(agent_book=book(cur), base_books={}, variant_books={}, decisions=[], section_id="cur", cfg=cfg,
                trig=NS(status={}), health=None, mode="running", cool_until=None,
                enabled=True, gates=NS(active_id="v1"))
    d.agents = {"a": runner}
    h = Hub()
    h.prompt_version = "p9.9"
    h.views[cfg.symbol] = d
    a = h.state()["agents"][0]
    assert a["version"]["total"] == 1.0 + 5.0          # same1 + current run only (not 10 / 100 / unknown-version 1000)
    assert a["version"]["runs"] == 2
    assert a["version_by"][cfg.symbol]["total"] == 6.0 and a["version_by"][cfg.symbol]["runs"] == 2
    assert a["overall"]["total"] == 10 + 100 + 1 + 1000 + 5.0 and a["overall"]["runs"] == 5
    assert a["version"]["agent"]["n_trades_all"] == 2
    json.dumps(a["version"], default=str)
    assert h.state()["prompt_version"] == "p9.9"
