"""Per-model risk / stop / block gates, editable from the dashboard and saved as VERSIONS.

One file per model: state/gates_<model>.json
  {"agent": ..., "enabled": true, "active": "v3" | "default", "seq": 3,
   "versions": [{"id": "v1", "ts": "...", "note": "...", "values": {<every field>}}, ...]}

- "default" is virtual: always the values in config.py (so a changed default in code is followed).
- Save = a NEW version (history is never overwritten) and it becomes the active one.
- On start-up every model loads its active version, so what you saved is what runs after a restart.
- enabled=false: the model never starts (header Start skips it) until you enable it again.
Every new gate defaults to OFF (0 / empty), so nothing changes until you set it.
"""
import json
import os
import re
import time
from dataclasses import replace

import store
from config import CFG

# (key, label, group, kind, min, max, step, help). key = Config field name. kind: int | float | text
FIELDS = (
    # ---- risk gates
    ("min_reward_risk", "Min reward / risk", "Risk gates", "float", 0, 5, 0.1, "target distance must be at least this x the stop distance (0 = off)"),
    ("min_target_bps", "Min target (bps)", "Risk gates", "float", 0, 200, 1, "target must be at least this far from price"),
    ("min_confidence", "Min confidence", "Risk gates", "float", 0, 1, 0.05, "NEW: reject a trade whose confidence is below this (0 = off)"),
    ("size_hard_cap_lots", "Max lot", "Risk gates", "float", 0.01, 1, 0.01, "NEW: hard maximum lot of every trade of this model (default 0.01); the lot is never above this, also after losses"),
    ("max_open_positions", "Max open positions", "Risk gates", "int", 1, 10, 1, ""),
    ("daily_loss_limit_bps", "Daily loss limit (bps)", "Risk gates", "float", 10, 1000, 5, "sum of stops must stay under this"),
    ("risk_per_trade_usd", "Risk per trade (USD)", "Risk gates", "float", 0.1, 100, 0.5, "USD lost if the stop is hit (sets the lot size)"),
    ("max_spread_bps", "Max spread (bps)", "Risk gates", "float", 0.5, 50, 0.5, "no entry when the spread is wider"),
    ("max_hold_min", "Max hold (min)", "Risk gates", "int", 10, 1440, 5, "time exit"),
    # ---- stop gates
    ("min_stop_bps", "Min stop (bps)", "Stop gates", "float", 5, 300, 1, "the stop is never tighter than this"),
    ("max_stop_bps", "Max stop (bps)", "Stop gates", "float", 5, 500, 1, "the stop is never wider than this"),
    ("vol_stop_mult", "Volatility stop floor (x)", "Stop gates", "float", 0, 3, 0.05, "stop floor = this x 60-min realised volatility"),
    ("min_close_hold_min", "Min hold before model close (min)", "Stop gates", "int", 0, 240, 1, "NEW close gate: a model-initiated close is ignored until the trade is this old (0 = off)"),
    ("max_stale_bps", "Stale-signal limit (bps)", "Stop gates", "float", 0, 100, 1, "NEW: cancel an entry whose fill price is more than this far from the price at the call (0 = off)"),
    # ---- block / health gates
    ("cooldown_after_losses", "Cooldown after N losses", "Block gates", "int", 1, 20, 1, ""),
    ("cooldown_minutes", "Cooldown length (min)", "Block gates", "int", 1, 1440, 5, ""),
    ("max_trades_per_day", "Max new trades / day", "Block gates", "int", 0, 500, 1, "NEW: no new entry after this many today, UTC (0 = off)"),
    ("reentry_stopouts", "Re-entry guard: stop-outs", "Block gates", "int", 1, 20, 1, ""),
    ("reentry_window_min", "Re-entry guard: window (min)", "Block gates", "int", 1, 600, 5, ""),
    ("reentry_min_conf", "Re-entry guard: min confidence", "Block gates", "float", 0, 1, 0.05, ""),
    ("session_hours_utc", "Allowed UTC hours", "Block gates", "text", None, None, None, 'NEW: e.g. "11-15" or "3-7,11-15"; empty = all day'),
    ("max_calls_per_hour", "Max LLM calls / hour", "Health gates", "int", 1, 200, 1, "entry-call cap per hour"),
    ("max_triggers_per_day", "Max LLM calls / day", "Health gates", "int", 1, 2000, 10, "daily call budget"),
)
KEYS = tuple(f[0] for f in FIELDS)
_KIND = {f[0]: f for f in FIELDS}
_HOURS = re.compile(r"^\s*\d{1,2}\s*-\s*\d{1,2}\s*(,\s*\d{1,2}\s*-\s*\d{1,2}\s*)*$")


def schema():
    return [dict(key=k, label=l, group=g, kind=kd, min=lo, max=hi, step=st, help=h) for k, l, g, kd, lo, hi, st, h in FIELDS]


def defaults(cfg=CFG):
    return {k: getattr(cfg, k) for k in KEYS}


def hours_allowed(spec, hour):
    """True when `hour` (0-23) is inside an 'a-b,c-d' spec; an empty spec = every hour; a-b with a>b wraps midnight"""
    spec = (spec or "").strip()
    if not spec:
        return True
    for part in spec.split(","):
        a, b = (int(x) for x in part.split("-"))
        if (a <= hour <= b) if a <= b else (hour >= a or hour <= b):
            return True
    return False


def validate(values, base=None):
    """-> (clean full dict, error text | None). Unknown keys are an error; numbers are range-checked, never silently clamped."""
    base = dict(base or defaults())
    out = dict(base)
    for k, v in (values or {}).items():
        if k not in _KIND:
            return None, f"unknown setting: {k}"
        _k, label, _g, kind, lo, hi, _st, _h = _KIND[k]
        if kind == "text":
            s = "" if v is None else str(v).strip()
            if s and not _HOURS.match(s):
                return None, f'{label}: use the form "11-15" or "3-7,11-15"'
            if s and any(not (0 <= int(x) <= 23) for x in re.findall(r"\d+", s)):
                return None, f"{label}: hours are 0 to 23"
            out[k] = s
            continue
        try:
            n = float(v)
        except (TypeError, ValueError):
            return None, f"{label}: not a number"
        if n != n or n < lo or n > hi:
            return None, f"{label}: must be between {lo:g} and {hi:g}"
        out[k] = int(round(n)) if kind == "int" else n
    if out["min_stop_bps"] > out["max_stop_bps"]:
        return None, "Min stop cannot be above Max stop"
    return out, None


def apply(cfg, values):
    """a config with these gate values (cfg is frozen: returns a new one)"""
    return replace(cfg, **{k: values[k] for k in KEYS if k in values})


class GateStore:
    def __init__(self, state_dir, agent, base_cfg=CFG):
        self.path = os.path.join(state_dir, f"gates_{store.safe(agent)}.json")
        self.agent, self.base = agent, base_cfg
        self.d = {"agent": agent, "enabled": True, "active": "default", "seq": 0, "versions": []}
        self.load()

    def load(self):
        try:
            d = json.load(open(self.path, encoding="utf-8"))
            if isinstance(d, dict) and isinstance(d.get("versions"), list):
                self.d.update(d)
        except (OSError, ValueError):
            pass

    def _save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.d, f, indent=1)
        os.replace(tmp, self.path)

    # ---- reading
    @property
    def enabled(self):
        return bool(self.d.get("enabled", True))

    @property
    def active_id(self):
        a = self.d.get("active", "default")
        return a if a == "default" or any(v["id"] == a for v in self.d["versions"]) else "default"

    def get(self, vid):
        if vid == "default":
            return defaults(self.base)
        for v in self.d["versions"]:
            if v["id"] == vid:
                return {**defaults(self.base), **v["values"]}      # a field added later falls back to its default
        return None

    def values(self):
        return self.get(self.active_id)

    @property
    def prompt_version(self):
        """prompt version chosen for THIS model in the dashboard ("" = the default prompt of config.PROMPT_VERSION)"""
        return str(self.d.get("prompt_version") or "")

    def set_prompt_version(self, vid, note=""):
        self.d["prompt_version"] = str(vid or "")
        self.d["prompt_note"] = str(note or "")[:120]          # the popup note typed with this prompt change (goes into logs/arms.jsonl)
        self._save()

    @property
    def prompt_note(self):
        return str(self.d.get("prompt_note") or "")

    def active_note(self):
        """note of the active risk version ("" for the default)"""
        a = self.active_id
        return next((str(v.get("note", "")) for v in self.d["versions"] if v["id"] == a), "") if a != "default" else ""

    def view(self):
        return {"enabled": self.enabled, "prompt_version": self.prompt_version, "active": self.active_id, "defaults": defaults(self.base), "values": self.values(),
                "versions": [{"id": "default", "ts": None, "note": "defaults from config.py", "values": defaults(self.base)}]
                + [{"id": v["id"], "ts": v["ts"], "note": v.get("note", ""), "values": {**defaults(self.base), **v["values"]}}
                   for v in reversed(self.d["versions"])]}

    # ---- writing
    def save_version(self, values, note=""):
        """validate, append as a NEW version, make it active. -> (version id, None) or (None, error)"""
        clean, err = validate(values, self.values())
        if err:
            return None, err
        self.d["seq"] = int(self.d.get("seq", 0)) + 1
        vid = f"v{self.d['seq']}"
        self.d["versions"].append({"id": vid, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "note": str(note or "")[:120], "values": clean})
        self.d["active"] = vid
        self._save()
        return vid, None

    def select(self, vid):
        if vid != "default" and not any(v["id"] == vid for v in self.d["versions"]):
            return False
        self.d["active"] = vid
        self._save()
        return True

    def set_enabled(self, on):
        self.d["enabled"] = bool(on)
        self._save()
