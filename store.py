"""Single-file storage. ONE file per (symbol, agent, kind); every row carries a section_id (= the run that wrote it).

  logs/btcusd#_glm-4.7-flash_decisions.jsonl         logs/gold24-7.i#_glm-4.7-flash_trades.jsonl
  logs/gold24-7.i#_glm-4.7-flash_baseline_trades.jsonl   state/btcusd#_glm-4.7-flash_state.json
  reports/btcusd#_glm-4.7-flash_report.jsonl         logs/runs.jsonl (when each run started / how long it ran)
"""
import json
import os
import re


def safe(s: str) -> str:
    return re.sub(r'[<>:"/\\|?*\s]+', "_", s)


def stem(symbol: str, agent: str) -> str:
    return f"{safe(symbol.lower())}_{safe(agent)}"


def path(directory: str, symbol: str, agent: str, kind: str, ext: str = "jsonl") -> str:
    return os.path.join(directory, f"{stem(symbol, agent)}_{kind}.{ext}")


def append(file: str, section_id: str, symbol: str, agent: str, row: dict):
    os.makedirs(os.path.dirname(file) or ".", exist_ok=True)
    with open(file, "a", encoding="utf-8") as f:
        f.write(json.dumps({"section_id": section_id, "symbol": symbol, "agent": agent, **row}, default=str) + "\n")


def read_rows(file: str) -> list:
    rows = []
    try:
        with open(file, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    except OSError:
        pass
    return rows


def upsert(file: str, section_id: str, row: dict):
    """replace the row of this section (or add it) without touching the other sections"""
    rows = [r for r in read_rows(file) if r.get("section_id") != section_id]
    rows.append({"section_id": section_id, **row})
    os.makedirs(os.path.dirname(file) or ".", exist_ok=True)
    tmp = file + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    os.replace(tmp, file)
