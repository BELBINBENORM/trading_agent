"""Append-only JSONL log of decisions and outcomes, plus code-computed stats."""
import json
import os
from collections import defaultdict

import store
from config import CFG


class Journal:
    def __init__(self, run_id: str, cfg=CFG, section_id=None, symbol=None, agent=None):
        """section_id given: single-file mode (one file per symbol+agent, rows carry section_id).
        Without it: the old one-file-per-run naming."""
        os.makedirs(cfg.log_dir, exist_ok=True)
        self.section_id, self.symbol, self.agent = section_id, symbol, agent
        self.tag = {"experiment_id": cfg.experiment_id, "is_stub": str(cfg.model_id).startswith("stub")}
        if section_id is not None:
            self.decisions_path = store.path(cfg.log_dir, symbol, agent, "decisions")
            self.trades_path = store.path(cfg.log_dir, symbol, agent, "trades")
            self.baseline_path = store.path(cfg.log_dir, symbol, agent, "baseline_trades")
        else:
            self.decisions_path = os.path.join(cfg.log_dir, f"{run_id}_decisions.jsonl")
            self.trades_path = os.path.join(cfg.log_dir, f"{run_id}_trades.jsonl")
            self.baseline_path = os.path.join(cfg.log_dir, f"{run_id}_baseline_trades.jsonl")
        self.trades = []
        self.write_errors = 0

    def _w(self, path, row):
        """append one row. A logging failure (disk full, locked file, odd value) is printed and NEVER raised: the live loop goes on."""
        try:
            row = {**self.tag, **row}
            if self.section_id is not None:
                store.append(path, self.section_id, self.symbol, self.agent, row)
            else:
                with open(path, "a") as f:
                    f.write(json.dumps(row, default=str) + "\n")
        except Exception as e:
            self.write_errors += 1
            if self.write_errors == 1 or self.write_errors % 100 == 0:
                print(f"[journal] WARNING could not write {os.path.basename(str(path))} (#{self.write_errors}): {type(e).__name__}: {e}", flush=True)

    def log_decision(self, row: dict):
        self._w(self.decisions_path, row)

    def log_trade(self, row: dict):
        self.trades.append(row)
        self._w(self.trades_path, row)

    def recent(self, n=20):
        return self.trades[-n:]

    def stats_by(self, key: str):
        """win rate and mean net bps per group, with trade count beside each number."""
        g = defaultdict(list)
        for t in self.trades:
            g[t.get(key)].append(t["net_bps"])
        return {k: {"n": len(v), "win_rate": sum(x > 0 for x in v) / len(v), "mean_net_bps": sum(v) / len(v)}
                for k, v in g.items()}

    def log_baseline(self, strategy: str, row: dict, prompt_version=None, arm_id=None):
        """baseline / variant trade row; prompt_version and arm_id say which arm was active when it was opened"""
        extra = {k: v for k, v in (("prompt_version", prompt_version), ("arm_id", arm_id)) if v is not None and not row.get(k)}
        self._w(self.baseline_path, {"strategy": strategy, **row, **extra})
