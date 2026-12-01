"""Append-only JSONL log of decisions and outcomes, plus code-computed stats."""
import json
import os
from collections import defaultdict

from config import CFG


class Journal:
    def __init__(self, run_id: str, cfg=CFG):
        os.makedirs(cfg.log_dir, exist_ok=True)
        self.decisions_path = os.path.join(cfg.log_dir, f"{run_id}_decisions.jsonl")
        self.trades_path = os.path.join(cfg.log_dir, f"{run_id}_trades.jsonl")
        self.trades = []

    def log_decision(self, row: dict):
        with open(self.decisions_path, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    def log_trade(self, row: dict):
        self.trades.append(row)
        with open(self.trades_path, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    def recent(self, n=20):
        return self.trades[-n:]

    def stats_by(self, key: str):
        """win rate and mean net bps per group, with trade count beside each number."""
        g = defaultdict(list)
        for t in self.trades:
            g[t.get(key)].append(t["net_bps"])
        return {k: {"n": len(v), "win_rate": sum(x > 0 for x in v) / len(v), "mean_net_bps": sum(v) / len(v)}
                for k, v in g.items()}

        def log_baseline(self, strategy: str, row: dict):
        path = os.path.join(os.path.dirname(self.trades_path), os.path.basename(self.trades_path).replace("_trades", "_baseline_trades"))
        with open(path, "a") as f:
            f.write(json.dumps({"strategy": strategy, **row}, default=str) + "\n")
