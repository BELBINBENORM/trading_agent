"""Live HTML dashboard for the shadow runner.

  python run_shadow.py --source mt5 --live --dashboard        # then open http://127.0.0.1:8070

One page for ALL symbols: candles have a symbol dropdown, everything else (scores, profit/loss, trades,
calls) is combined across symbols per model. Read-only: it never touches orders, books or risk state.
"""
import glob
import importlib
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd

import arms as armlib
import gates
import store
from baselines import BASELINES

from config import CFG, PROMPT_VERSION
from agent import PROMPTS
from report import _verdict, day_block_bootstrap, non_overlapping

# Variants view: key in the baseline-trades file / variant books -> (label, group). "none" = the agent's real trades (the default).
# Built from config, so a variant added there shows up here without touching this file.
_TR_GROUP = {"breakeven": "Breakeven", "peak": "Peak trail", "half_target": "Half-target trail", "stop_scaled": "Stop-scaled trail"}


def _variant_table():
    """columns in display order: default, fixed stops, then trailing rules grouped by kind (each group by its start value)"""
    cols = [("none", "Agent stop", "Default")]
    for b in sorted(CFG.variant_stops_bps):
        cols.append((f"agent_stop{int(b)}", f"{b:g}", "Fixed stop (bps)"))
    order = list(_TR_GROUP)
    for key, mode, start, lock in sorted(CFG.trail_variants, key=lambda x: (order.index(x[1]) if x[1] in order else 99, x[2])):
        lbl = {"peak": f"≥{start:g} lock {lock:.0%}", "breakeven": f"at {start:g}",
               "half_target": f"{start:.0%} of target", "stop_scaled": f"{start:g}×stop"}.get(mode, key)
        cols.append((key, lbl, _TR_GROUP.get(mode, mode)))
    return tuple(cols)


VARIANTS = _variant_table()


def _usd(net_bps, entry, cfg, lots=None):
    """net bps -> USD: bps/1e4 x entry price x contract size x lots (cfg.contract_size, cfg.size_lots)"""
    if net_bps is None or not entry:
        return None
    return net_bps / 1e4 * entry * cfg.contract_size * (lots or cfg.size_lots)


def _inv(entry, cfg, lots=None):
    """invested amount (margin) in USD: entry price x contract size x lots / leverage"""
    return entry * cfg.contract_size * (lots or cfg.size_lots) / cfg.leverage if entry else None


def _variant_cell(trades):
    v = [t["net_bps"] for t in trades]
    return {"n": len(v), "total": sum(v), "mean": (sum(v) / len(v)) if v else None}


def _excursion(trades, key):
    """(sum, count) of the trades that carry key (mfe_bps / mae_bps): lets the page combine stocks and versions exactly"""
    v = [t[key] for t in trades if t.get(key) is not None]
    return [sum(v), len(v)]


def variants_by_version(buckets):
    """buckets: {version: {variant key: [trade rows]}} (key "none" = the agent's own stop) -> {version: cell, "__all__": cell}.
    One stock; the page adds the stocks up. Every cell: {key: {n, total, mean}, "mfe": [sum, n], "mae": [sum, n]}."""
    out, allb = {}, {}
    for ver, b in buckets.items():
        for k, rows in b.items():
            allb.setdefault(k, []).extend(rows)
    for ver, b in list(buckets.items()) + [("__all__", allb)]:
        cell = {key: _variant_cell(b.get(key, [])) for key, _l, _g in VARIANTS}
        cell["mfe"], cell["mae"] = _excursion(b.get("none", []), "mfe_bps"), _excursion(b.get("none", []), "mae_bps")
        out[ver] = cell
    return out


def _avg(trades, key):
    v = [t[key] for t in trades if t.get(key) is not None]
    return (sum(v) / len(v)) if v else None


WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "index.html")


def _stat_ns(path):
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return 0


_FILE_MTIME = _stat_ns(__file__)
_FAILED_MTIME = 0


def _clean(o):
    """JSON cannot hold NaN/inf (the browser rejects it): turn them into null; numpy scalars into python."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        try:
            o = o.item()
        except Exception:
            pass
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    return o


def _ep(x):
    return int(pd.Timestamp(x).value // 10 ** 9)


def read_rows(path):
    return _read_jsonl(path)


def _read_jsonl(path):
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    except OSError:
        pass
    return rows


def _fix(t):
    """trade row from a jsonl file -> timestamps back to pd.Timestamp."""
    t = dict(t)
    t["entry_ts"], t["exit_ts"] = pd.Timestamp(t["entry_ts"]), pd.Timestamp(t["exit_ts"])
    return t


def _stats(by_sym):
    """Same numbers as report.trade_stats, but the non-overlap filter runs PER SYMBOL (two different markets
    may legitimately be open at the same time)."""
    allt = [t for tr in by_sym.values() for t in tr]
    nov = [t for tr in by_sym.values() for t in non_overlapping(tr)]
    v = np.array([t["net_bps"] for t in nov])
    mean, lo, hi = day_block_bootstrap(nov)
    tstat = float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))) if len(v) > 2 and v.std(ddof=1) > 0 else float("nan")
    ordered = sorted(allt, key=lambda x: x["exit_ts"])
    cum = np.cumsum([t["net_bps"] for t in ordered]) if ordered else np.array([0.0])
    byday = {}
    for t in allt:
        byday[t["exit_ts"].date()] = byday.get(t["exit_ts"].date(), 0) + t["net_bps"]
    return {"n_trades_all": len(allt), "n_trades_nonoverlap": len(nov), "mean_net_bps": mean, "ci95_lo": lo,
            "ci95_hi": hi, "t_stat": tstat, "win_rate": float((v > 0).mean()) if len(v) else float("nan"),
            "worst_day_bps": float(min(byday.values())) if byday else 0.0,
            "max_drawdown_bps": float((np.maximum.accumulate(cum) - cum).max())}


def _combined_report(by_sym_trades, by_sym_base, decisions):
    ag = _stats(by_sym_trades)
    bl = {"always_wait": {"n_trades_all": 0, "n_trades_nonoverlap": 0, "mean_net_bps": 0.0}}
    keys = {k for d in by_sym_base.values() for k in d}
    for k in sorted(keys):
        bl[k] = _stats({s: d.get(k, []) for s, d in by_sym_base.items()})
    n = len(decisions)
    beats = {k: (ag["mean_net_bps"] > v["mean_net_bps"]) if ag["n_trades_nonoverlap"] else False for k, v in bl.items()}
    rep = {"agent": ag, "baselines": bl, "beats_baseline_point_est": beats,
           "ci_excludes_zero": bool(ag["ci95_lo"] > 0) if ag["n_trades_nonoverlap"] else False,
           "decisions": n,
           "wait_rate": sum(d["action"] == "wait" for d in decisions) / n if n else None,
           "json_validity": sum(d["valid_json"] for d in decisions) / n if n else None}
    rep["verdict"] = _verdict(rep)
    return rep


def _merge_calls(parts):
    acts = {"long": 0, "short": 0, "close": 0, "wait": 0}
    for p in parts:
        for k, v in p["acts"].items():
            acts[k] = acts.get(k, 0) + v
    lat = [(p["avg_latency"], p["calls"]) for p in parts if p["avg_latency"] is not None]
    tot = sum(n for _, n in lat)
    stamped = [p for p in parts if p["last_called"] or p["last_bar"]]
    last = max(stamped, key=lambda p: (p["last_called"] or 0, p["last_bar"] or 0), default=None)
    errs = [p for p in parts if p["last_error"]]
    gw, ew = {}, {}
    for p in parts:
        for k, v in p.get("gate_why", {}).items():
            gw[k] = gw.get(k, 0) + v
        for k, v in p.get("err_why", {}).items():
            ew[k] = ew.get(k, 0) + v
    return dict(calls=sum(p["calls"] for p in parts), failed=sum(p["failed"] for p in parts), acts=acts,
                gate_why=gw, err_why=ew,
                gate_rejected=sum(p["gate_rejected"] for p in parts),
                avg_latency=(sum(a * n for a, n in lat) / tot) if tot else None,
                last_called=last["last_called"] if last else None, last_bar=last["last_bar"] if last else None,
                last_triggers=last["last_triggers"] if last else None, last_answer=last["last_answer"] if last else None,
                last_error=errs[-1]["last_error"] if errs else None)


class Dashboard:
    """Helper for ONE symbol: its agents (runners), latest bars and log files."""

    def __init__(self, agents: dict, cfg, base_id):
        self.agents, self.cfg, self.base_id = agents, cfg, base_id
        self.df = None
        self._cache = {}

    def update(self, df):
        self.df = df

    def _rows(self, name, kind):
        """all rows of the ONE file of this agent and kind (cached by file size)"""
        path = store.path(self.cfg.log_dir, self.cfg.symbol, name, kind)
        if not os.path.exists(path):
            return {}                      # new agent, no log file yet (callers expect a dict by section_id)
        key = (path, os.path.getsize(path))
        if key not in self._cache:
            self._cache = {k: v for k, v in self._cache.items() if k[0] != path}
            rows = {}
            for r in read_rows(path):
                if r.get("is_stub"):
                    continue                # stub / synthetic rows never count
                rows.setdefault(str(r.get("section_id", "")), []).append(r)
            self._cache[key] = rows
        return self._cache[key]

    @staticmethod
    def _is_stub(dec_rows):
        return bool(dec_rows) and str(dec_rows[0].get("model_id", "")).startswith("stub")

    def past_runs(self, name, cur_section, model_id=None):
        """earlier runs (sections) of this agent: same model id only, offline stub runs are ignored"""
        trades, decs, base = self._rows(name, "trades"), self._rows(name, "decisions"), self._rows(name, "baseline_trades")
        ck = (name, cur_section, model_id, id(trades), id(decs), id(base))     # _rows objects change only when a file grows
        pc = self.__dict__.setdefault("_past", {})
        if ck in pc:
            return pc[ck]
        for k in [k for k in pc if k[:3] == ck[:3]]:
            del pc[k]
        runs = []
        for sid in sorted(trades):
            if sid == cur_section:
                continue
            dec = decs.get(sid, [])
            if self._is_stub(dec) or (model_id and dec and str(dec[0].get("model_id", "")) != model_id):
                continue
            by = {}
            for row in base.get(sid, []):
                by.setdefault(row.get("strategy", "?"), []).append(_fix(row))
            runs.append(dict(run=sid, trades=[_fix(t) for t in trades[sid]], decisions=dec, base=by,
                             version=self._run_version(dec, trades[sid], base.get(sid, []))))
        pc[ck] = runs
        return runs

    @staticmethod
    def _run_version(dec, *other):
        """prompt version of a run: the decisions log carries it (decisions rows have prompt_version); trade / baseline
        rows are only a fallback. Empty string = unknown (a run from before the version was logged)."""
        for rows in (dec,) + other:
            for r in rows:
                v = r.get("prompt_version")
                if v:
                    return str(v)
        return ""

    @staticmethod
    def same_version(runs, version):
        """only the past runs written with this prompt version (unknown-version runs are NOT assumed to match)"""
        return [p for p in runs if p.get("version") == version]

    @staticmethod
    def _summ(rows):
        acts = {"long": 0, "short": 0, "close": 0, "wait": 0}
        for r in rows:
            acts[r.get("action", "wait")] = acts.get(r.get("action", "wait"), 0) + 1
        lat = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
        errs = [r for r in rows if r.get("llm_error") or r.get("parse_error")]
        stamped = [r["called_at"] for r in rows if r.get("called_at")]
        gate_why, err_why = {}, {}
        for r in rows:
            if r.get("gate_approved") is False and r.get("gate_reason"):
                gate_why[str(r["gate_reason"])[:40]] = gate_why.get(str(r["gate_reason"])[:40], 0) + 1
            e = r.get("llm_error") or r.get("parse_error")
            if e:
                err_why[str(e)[:40]] = err_why.get(str(e)[:40], 0) + 1
        return dict(calls=len(rows), failed=sum(not r.get("valid_json", True) for r in rows), acts=acts,
                    gate_why=gate_why, err_why=err_why,
                    gate_rejected=sum(r.get("gate_approved") is False for r in rows),
                    avg_latency=(sum(lat) / len(lat)) if lat else None,
                    last_called=_ep(max(stamped)) if stamped else None,
                    last_bar=_ep(rows[-1]["ts"]) if rows else None,
                    last_triggers=rows[-1].get("triggers") if rows else None,
                    last_answer=(rows[-1].get("thesis") or "")[:140] if rows else None,
                    last_error=(errs[-1].get("llm_error") or errs[-1].get("parse_error")) if errs else None)

    def calls(self, name, cur_section, model_id, day):
        """the model's calls in three ranges: current run, overall (all runs of this model), today (UTC day of the
        price feed, which is the time zone of the API data)"""
        cur, allr, today = [], [], []
        for sid, dec in self._rows(name, "decisions").items():
            mine = [r for r in dec if not model_id or r.get("model_id") == model_id]
            is_cur = sid == cur_section
            if is_cur:
                cur = mine
            if is_cur or not self._is_stub(dec):
                allr += mine
                today += [r for r in mine if str(r.get("ts", ""))[:10] == day]
        return {"cur": self._summ(cur), "all": self._summ(allr), "today": self._summ(today)}


class Hub:
    """One server, one page, all symbols."""

    def __init__(self, started=None):
        self.views, self.base_id, self.runners, self.log_dir = {}, "", {}, "logs"
        self.inactive = []                  # symbols switched off in .env: no view, no rows, controls shown faded
        self._rep = {}
        self.prompt_version = PROMPT_VERSION
        self.started = started or time.time()
        self._reload_lock = threading.Lock()
        self._state_lock, self._state_c = threading.Lock(), {}
        self._boot_id = str(time.time_ns())

    def add(self, symbol, agents, cfg, base_id, runner=None):
        self.views[symbol] = Dashboard(agents, cfg, base_id)
        self.base_id, self.log_dir = base_id, cfg.log_dir
        if runner is not None:
            self.runners[symbol] = runner

    def control(self, symbol, action, agent=None):
        """Start / Stop for one symbol (all its models), or - with `agent` - for one model only (the On / Off button).
        agent given and symbol empty: that model on every active symbol."""
        if action not in ("start", "stop"):
            return {"ok": False, "error": "unknown action"}
        if symbol in self.inactive:
            return {"ok": False, "error": f"{symbol} is inactive (set BTCUSD / GOLD in .env)"}
        if agent and action == "start" and any(not r.enabled for r in self._runners_of(agent)):
            return {"ok": False, "error": f"{agent} is disabled: enable it in its settings first"}
        if symbol:
            targets = [symbol] if symbol in self.runners else []
        else:
            targets = [s for s in self.runners if s not in self.inactive] if agent else []
        done = [s for s in targets if self.runners[s].request(action, agent) is not False]
        if not done:
            return {"ok": False, "error": "unknown symbol, model or action"}
        st = {s: self.runners[s].status() for s in done}
        return {"ok": True, "status": st[symbol] if symbol else st}      # one symbol: its status (as before); all symbols: by symbol

    # ---- per-model gates: popup in the dashboard
    def _runners_of(self, agent):
        """the ShadowRunner of this model on every loaded symbol (each symbol has its own, all share ONE gate file)"""
        return [v.agents[agent] for v in self.views.values() if agent in v.agents]

    def gates_view(self):
        out = {}
        for v in self.views.values():
            for name, r in v.agents.items():
                if name not in out:
                    r.gates.load()
                    out[name] = dict(r.gates.view(), model_id=r.cfg.model_id, provider=r.cfg.provider,
                                     prompt_version=r.prompt_version, prompt_versions=list(PROMPTS))
        return {"fields": gates.schema(), "agents": out}

    def gates_op(self, req):
        """req: {agent, op: save | select | enable | disable | prompt, values, note, version}"""
        agent, op = req.get("agent"), req.get("op")
        rs = self._runners_of(agent)
        if not rs:
            return {"ok": False, "error": "unknown model"}
        g, err = rs[0].gates, None
        g.load()
        if op == "save":
            _vid, err = g.save_version(req.get("values") or {}, req.get("note", ""))
        elif op == "select":
            err = None if g.select(str(req.get("version"))) else "unknown version"
        elif op in ("enable", "disable"):
            g.set_enabled(op == "enable")
        elif op == "prompt":                      # prompt version of this model (takes effect from its next call)
            pv = str(req.get("version") or "")
            if pv not in PROMPTS:
                err = "unknown prompt version"
            else:
                g.set_prompt_version(pv, req.get("note", ""))
        else:
            err = "unknown op"
        if err:
            return {"ok": False, "error": err}
        for r in rs:
            r.reload_gates()                      # every symbol's runner picks up the new version from the next bar
        if op == "disable":
            self.control(None, "stop", agent)     # an open trade is wound down exactly as with the Off button
        return {"ok": True, "gates": self.gates_view(), "controls": {s: r.status() for s, r in self.runners.items()}}

    def cfg_any(self):
        v = next(iter(self.views.values()), None)
        return v.cfg if v else None

    def _prev_seconds(self):
        p = os.path.join(self.log_dir, "runs.jsonl")
        key = (_stat_ns(p), os.path.getsize(p) if os.path.exists(p) else 0, self.base_id)
        c = getattr(self, "_prev_c", None)
        if c and c[0] == key:
            return c[1]
        v = self._prev_seconds_raw()
        self._prev_c = (key, v)
        return v

    def _prev_seconds_raw(self):
        return sum(int(r.get("seconds") or 0) for r in read_rows(os.path.join(self.log_dir, "runs.jsonl"))
                   if r.get("section_id") != self.base_id)

    def update(self, symbol, df):
        self.views[symbol].update(df)

    def _cached(self, key, fn):
        c = self._rep.get(key[0])
        if not c or c[0] != key[1]:
            self._rep[key[0]] = c = (key[1], fn())
        return c[1]

    def _arm_rows(self, name, runners, past, cur_tr, cur_dec_n, cur_base):
        """By arm table of one model (all shown stocks): built from the rows the Score page already holds in memory (past runs are
        cached by Dashboard.past_runs, the current run lives in the runners), never from a fresh file read. Recomputed only when the
        row counts change (Hub._cached)."""
        sig = (tuple((s, id(past[s]), len(cur_tr[s])) for s in past), cur_dec_n,
               tuple(sum(len(b) for b in d.values()) for d in cur_base.values()))

        def build():
            sec_pv, trades, decs, bases = {}, [], [], []
            for s, v, r in runners:
                for p in past[s]:
                    if p.get("version"):
                        sec_pv[p["run"]] = p["version"]
                    trades += p["trades"]
                    decs += p["decisions"]
                    for rows in p["base"].values():
                        bases += rows
                trades += [dict(t, section_id=r.section_id, symbol=s) for t in cur_tr[s]]
                decs += [dict(d, section_id=r.section_id) for d in list(r.decisions)]
                for k, lst in cur_base[s].items():
                    bases += [dict(b, strategy=k, section_id=r.section_id) for b in lst]
                sec_pv.setdefault(r.section_id, getattr(r, "prompt_version", "") or self.prompt_version)
            return armlib.build_arm_table(name, trades, decs, bases, sec_pv)
        return self._cached(((name, "arms"), sig), build)

    def state(self, symbol=None, versions=None, arms=False):
        """versions: prompt versions the Score table adds up ("unknown" = runs without a version, "__all__" = every one);
        None = the current prompt version only. arms: also build the By arm table (only asked for while the Score page is open)"""
        sel = {str(v) for v in versions if str(v)} if versions else {self.prompt_version}

        views = {symbol: self.views[symbol]} if symbol in self.views else self.views      # global Stock dropdown
        out = dict(now=time.time(), dev_mode=bool(getattr(self.cfg_any(), "dev_mode", False)), run=self.base_id, symbols=list(views), all_symbols=list(self.views), agents=[],
                   trades=[], trades_hist=[], bars={}, prices={}, last_bar={}, days={}, started=self.started,
                   prev_seconds=self._prev_seconds(), prompt_version=self.prompt_version, ui_version=self._ui_version(),
                   variant_cols=[list(x) for x in VARIANTS], versions=[], score_versions=sorted(sel),
                   controls={s: r.status() for s, r in self.runners.items()}, inactive=list(self.inactive))
        out["controls"].update({s: {"state": "inactive", "agents": {}, "open": 0, "cool_until": None, "pending": False}
                                for s in self.inactive})
        for sym, v in views.items():
            df = v.df
            if df is None or not len(df):
                continue
            tail = df.iloc[-720:]
            out["bars"][sym] = [[_ep(ts), float(r.open), float(r.high), float(r.low), float(r.close)]
                                for ts, r in zip(tail.index, tail.itertuples())]
            out["prices"][sym] = float(df["close"].iloc[-1])
            out["last_bar"][sym] = _ep(df.index[-1])
            out["days"][sym] = str(df.index[-1].date())
            for name, r in list(v.agents.items()):
                for t in list(r.agent_book.trades):
                    out["trades"].append(dict(agent=name, symbol=sym, id=t["id"], side=t["side"], setup=t["setup"],
                                              thesis=t["thesis"], entry_ts=_ep(t["entry_ts"]), exit_ts=_ep(t["exit_ts"]),
                                              entry=t["entry_raw"], exit=t["exit_raw"], gross=t["gross_bps"],
                                              target=t.get("target_px"), net=t["net_bps"], reason=t["exit_reason"],
                                              stop_bps=t.get("stop_bps"), stop_final=t.get("stop_final_bps"), stop_by=t.get("stop_src"),
                                              usd=t.get("pnl_usd"), lots=t.get("lots", r.cfg.size_lots),
                                              inv=t.get("invested_usd", _inv(t["entry_raw"], r.cfg)), status="closed"))
                for p in list(r.agent_book.open):
                    if p.get("entry_px") is not None:
                        out["trades"].append(dict(agent=name, symbol=sym, id=p["id"], side=p["side"], setup=p["setup"],
                                                  thesis=p["thesis"], entry_ts=_ep(p["opened_at"]), exit_ts=None,
                                                  entry=p["entry_raw"], exit=None, gross=None, target=p.get("target_px"),
                                                  net=p.get("unrealised_bps"), reason="open", status="open",
                                                  stop=p["stop_px"], stop_bps=p.get("stop_bps"), stop_by=p.get("stop_src"),
                                                  usd=_usd(p.get("unrealised_bps"), p["entry_raw"], r.cfg), lots=r.cfg.size_lots, inv=_inv(p["entry_raw"], r.cfg),
                                                  stop_final=(1 if p["side"] == "long" else -1) * (p["stop_px"] / p["entry_raw"] - 1) * 1e4))
        names = list(dict.fromkeys(n for v in views.values() for n in v.agents))     # agents of any symbol, in order
        v_cfg = {s: v.cfg for s, v in views.items()}
        for name in names:
            runners = [(sym, v, v.agents[name]) for sym, v in views.items() if name in v.agents]
            if not runners:
                continue
            r0 = runners[0][2]
            cur_pv = getattr(r0, "prompt_version", None) or self.prompt_version      # this model's own prompt version
            cur_tr = {s: list(r.agent_book.trades) for s, v, r in runners}
            cur_base = {s: {k: list(b.trades) for k, b in r.base_books.items() if k != "always_wait"} for s, v, r in runners}
            cur_dec = [d for s, v, r in runners for d in list(r.decisions)]
            past = {s: v.past_runs(name, r.section_id, r.cfg.model_id) for s, v, r in runners}
            all_tr = {s: [t for p in past[s] for t in p["trades"]] + cur_tr[s] for s in cur_tr}
            all_base = {}
            for s in cur_tr:
                d = {k: list(v_) for k, v_ in cur_base[s].items()}
                for p in past[s]:
                    for k, lst in p["base"].items():
                        if k not in BASELINES:            # agent_stopNN are variants, not baselines (see Variants view)
                            continue
                        d.setdefault(k, [])
                        d[k] = list(lst) + d[k]
                all_base[s] = d
            pastv = {s: Dashboard.same_version(past[s], cur_pv) for s in past}     # current prompt version only
            ver_tr = {s: [t for p in pastv[s] for t in p["trades"]] + cur_tr[s] for s in cur_tr}
            ver_base = {}
            for s in cur_tr:
                d = {k: list(v_) for k, v_ in cur_base[s].items()}
                for p in pastv[s]:
                    for k, lst in p["base"].items():
                        if k not in BASELINES:
                            continue
                        d.setdefault(k, [])
                        d[k] = list(lst) + d[k]
                ver_base[s] = d
            ver_dec = [d for s in pastv for p in pastv[s] for d in p["decisions"]] + cur_dec
            want = lambda ver: "__all__" in sel or ver in sel
            cur_in = want(cur_pv)                 # the current run is written with the current prompt version
            psel = {s: [p for p in past[s] if want(p.get("version") or "unknown")] for s in past}
            sel_tr = {s: [t for p in psel[s] for t in p["trades"]] + (cur_tr[s] if cur_in else []) for s in cur_tr}
            sel_base = {}
            for s in cur_tr:
                d = {k: list(v_) for k, v_ in cur_base[s].items()} if cur_in else {}
                for p in psel[s]:
                    for k, lst in p["base"].items():
                        if k in BASELINES:
                            d[k] = list(lst) + d.get(k, [])
                sel_base[s] = d
            sel_dec = [d for s in psel for p in psel[s] for d in p["decisions"]] + (cur_dec if cur_in else [])
            sel_key = tuple(sorted(sel))
            all_dec = [d for s in past for p in past[s] for d in p["decisions"]] + cur_dec
            k1 = (name, "cur", tuple(cur_tr), tuple(len(x) for x in cur_tr.values()), len(cur_dec),
                  tuple(sum(len(b) for b in d.values()) for d in cur_base.values()))
            k2 = (name, "all", tuple(all_tr), tuple(len(x) for x in all_tr.values()), len(all_dec),
                  tuple(sum(len(b) for b in d.values()) for d in all_base.values()))
            k3 = (name, "ver", cur_pv, tuple(ver_tr), tuple(len(x) for x in ver_tr.values()), len(ver_dec),
                  tuple(sum(len(b) for b in d.values()) for d in ver_base.values()))
            rep_ver = self._cached((k3[:2], k3), lambda: _combined_report(ver_tr, ver_base, ver_dec))
            k4 = (name, "sel", sel_key, cur_pv, tuple(sel_tr), tuple(len(x) for x in sel_tr.values()), len(sel_dec),
                  tuple(sum(len(b) for b in d.values()) for d in sel_base.values()))
            rep_sel = self._cached((k4[:2], k4), lambda: _combined_report(sel_tr, sel_base, sel_dec))
            rep = self._cached((k1[:2], k1), lambda: _combined_report(cur_tr, cur_base, cur_dec))
            rep_all = self._cached((k2[:2], k2), lambda: _combined_report(all_tr, all_base, all_dec))
            for s in past:
                for p in past[s]:
                    for t in p["trades"]:
                        out["trades_hist"].append(dict(agent=name, symbol=s, id=t["id"], side=t["side"], setup=t.get("setup"),
                                                       thesis=t.get("thesis"), entry_ts=_ep(t["entry_ts"]), exit_ts=_ep(t["exit_ts"]),
                                                       entry=t.get("entry_raw"), exit=t.get("exit_raw"), gross=t.get("gross_bps"),
                                                       target=t.get("target_px"), net=t["net_bps"], reason=t.get("exit_reason"),
                                                       stop_bps=t.get("stop_bps"), stop_final=t.get("stop_final_bps"), stop_by=t.get("stop_src"),
                                                       usd=t.get("pnl_usd") if t.get("pnl_usd") is not None else _usd(t["net_bps"], t.get("entry_raw"), v_cfg[s]),
                                                       lots=t.get("lots", v_cfg[s].size_lots),
                                                       inv=t.get("invested_usd", _inv(t.get("entry_raw"), v_cfg[s])), status="closed", run=p["run"]))
            rep_by, all_by, ver_by, sel_by = {}, {}, {}, {}
            for s, v, r in runners:                      # the same scores per stock (used when the Stock column is shown)
                d_cur = list(r.decisions)
                d_all = [x for p in past[s] for x in p["decisions"]] + d_cur
                nb = lambda dd: sum(len(b) for b in dd.values())
                a1 = self._cached(((name, s, "cur"), (len(cur_tr[s]), len(d_cur), nb(cur_base[s]))),
                                  lambda s=s, d_cur=d_cur: _combined_report({s: cur_tr[s]}, {s: cur_base[s]}, d_cur))
                a2 = self._cached(((name, s, "all"), (len(all_tr[s]), len(d_all), nb(all_base[s]))),
                                  lambda s=s, d_all=d_all: _combined_report({s: all_tr[s]}, {s: all_base[s]}, d_all))
                d_ver = [x for p in pastv[s] for x in p["decisions"]] + d_cur
                a3 = self._cached(((name, s, "ver"), (cur_pv, len(ver_tr[s]), len(d_ver), nb(ver_base[s]))),
                                  lambda s=s, d_ver=d_ver: _combined_report({s: ver_tr[s]}, {s: ver_base[s]}, d_ver))
                pick = lambda z: dict(agent=z["agent"], baselines=z["baselines"], verdict=z["verdict"], wait_rate=z["wait_rate"],
                                      json_validity=z["json_validity"], decisions=z["decisions"])
                d_sel = [x for p in psel[s] for x in p["decisions"]] + (d_cur if cur_in else [])
                a4 = self._cached(((name, s, "sel"), (sel_key, cur_pv, len(sel_tr[s]), len(d_sel), nb(sel_base[s]))),
                                  lambda s=s, d_sel=d_sel: _combined_report({s: sel_tr[s]}, {s: sel_base[s]}, d_sel))
                sel_by[s] = dict(pick(a4), total=sum(t["net_bps"] for t in sel_tr[s]), runs=len(psel[s]) + (1 if cur_in else 0))
                rep_by[s] = dict(pick(a1), total=sum(t["net_bps"] for t in cur_tr[s]))
                all_by[s] = dict(pick(a2), total=sum(t["net_bps"] for t in all_tr[s]), runs=len(past[s]) + 1)
                ver_by[s] = dict(pick(a3), total=sum(t["net_bps"] for t in ver_tr[s]), runs=len(pastv[s]) + 1)
            tot_cur = sum(t["net_bps"] for x in cur_tr.values() for t in x)
            tot_all = sum(t["net_bps"] for x in all_tr.values() for t in x)
            tot_ver = sum(t["net_bps"] for x in ver_tr.values() for t in x)
            parts = [v.calls(name, r.section_id, r.cfg.model_id, out["days"].get(s, "")) for s, v, r in runners]
            calls = {k: _merge_calls([p_[k] for p_ in parts]) for k in ("cur", "all", "today")}
            arm_rows = self._arm_rows(name, runners, past, cur_tr, len(cur_dec), cur_base) if arms else None
            variants_v = {}                                  # {version: {stock: cell}}; "__all__" = every version
            for s_, v_, r_ in runners:
                bk = {}
                for p in past[s_]:
                    b = bk.setdefault(p.get("version") or "unknown", {})
                    b.setdefault("none", []).extend(p["trades"])
                    for key, _l, _g in VARIANTS[1:]:
                        b.setdefault(key, []).extend(p["base"].get(key, []))
                b = bk.setdefault(cur_pv, {})      # the current run is written with the current prompt version
                b.setdefault("none", []).extend(cur_tr[s_])
                for key, _l, _g in VARIANTS[1:]:
                    vb = getattr(r_, "variant_books", {}).get(key)
                    b.setdefault(key, []).extend(list(vb.trades) if vb is not None else [])
                for ver, cell in variants_by_version(bk).items():
                    variants_v.setdefault(ver, {})[s_] = cell
            quiet = []
            for s, v, r in runners:
                st = dict(getattr(r.trig, "status", {}) or {})
                st.update(symbol=s, max_per_hour=r.cfg.max_calls_per_hour, max_per_day=r.cfg.max_triggers_per_day,
                          mode=r.cfg.trigger_mode, window=r.cfg.move_window_min, agent_mode=getattr(r, "mode", "running"),
                          cool_until=_ep(r.cool_until) if getattr(r, "cool_until", None) is not None else None,
                          health=r.health.snapshot() if getattr(r, "health", None) else None,
                          block_reason=getattr(r, "blocked", None))
                ks = getattr(getattr(r, "client", None), "key_status", lambda: None)()
                wk = [w for w in getattr(r.trig, "wake", []) if w.get("at") is not None]
                nw = min(wk, key=lambda w: w["at"]) if wk else None
                st.update(keys=ks, next_wake=_ep(nw["at"]) if nw else None, wake_why=nw.get("why") if nw else None)
                quiet.append(st)
            out["agents"].append(dict(
                name=name, model_id=r0.cfg.model_id, provider=r0.cfg.provider,
                enabled=r0.enabled, risk_version=r0.gates.active_id, prompt_version=cur_pv,
                open=sum(len(r.agent_book.open) for s, v, r in runners),
                report=dict(agent=rep["agent"], baselines=rep["baselines"], verdict=rep["verdict"],
                            wait_rate=rep["wait_rate"], json_validity=rep["json_validity"], decisions=rep["decisions"]),
                overall=dict(agent=rep_all["agent"], baselines=rep_all["baselines"], verdict=rep_all["verdict"],
                             wait_rate=rep_all["wait_rate"], json_validity=rep_all["json_validity"],
                             decisions=rep_all["decisions"], runs=max(len(p) for p in past.values()) + 1, total=tot_all),
                version=dict(agent=rep_ver["agent"], baselines=rep_ver["baselines"], verdict=rep_ver["verdict"],
                             wait_rate=rep_ver["wait_rate"], json_validity=rep_ver["json_validity"],
                             decisions=rep_ver["decisions"], runs=max(len(p) for p in pastv.values()) + 1, total=tot_ver),
                score=dict(agent=rep_sel["agent"], baselines=rep_sel["baselines"], verdict=rep_sel["verdict"],
                           wait_rate=rep_sel["wait_rate"], json_validity=rep_sel["json_validity"], decisions=rep_sel["decisions"],
                           runs=max((len(x) for x in psel.values()), default=0) + (1 if cur_in else 0),
                           total=sum(t["net_bps"] for x in sel_tr.values() for t in x)),
                score_by=sel_by,
                current=dict(n=sum(len(x) for x in cur_tr.values()), total=tot_cur),
                pnl_current=sorted([[_ep(t["exit_ts"]), t["net_bps"]] for x in cur_tr.values() for t in x], key=lambda z: z[0]),
                pnl_history=sorted([[_ep(t["exit_ts"]), t["net_bps"]] for s in past for p in past[s] for t in p["trades"]],
                                   key=lambda z: z[0]),
                calls=calls, calls_by={runners[k][0]: parts[k] for k in range(len(runners))},
                report_by=rep_by, overall_by=all_by, version_by=ver_by, quiet=quiet, variants_v=variants_v, arms=arm_rows))
        out["trades_hist"] = sorted(out["trades_hist"], key=lambda z: -z["exit_ts"])[:1000]
        vs = {v for a in out["agents"] for v in a["variants_v"] if v != "__all__"}
        out["versions"] = sorted(vs, key=lambda v: (v == "unknown", v))      # dropdown: every prompt version that has data
        return out

    def _ui_version(self):
        return f"{getattr(self, '_boot_id', '')}:{_FILE_MTIME}:{_stat_ns(WEB)}"

    def _maybe_reload(self):
        """Hot-reload dashboard.py when edited on disk without restarting the running shadow/live loop."""
        global _FAILED_MTIME
        cur = _stat_ns(__file__)
        if not cur or cur == _FILE_MTIME or cur == _FAILED_MTIME:
            return
        lock = getattr(self, "_reload_lock", None)
        if lock is None:
            lock = self._reload_lock = threading.Lock()
        with lock:
            cur = _stat_ns(__file__)
            if not cur or cur == _FILE_MTIME or cur == _FAILED_MTIME:
                return
            try:
                mod = importlib.reload(sys.modules[__name__])
            except Exception as e:
                _FAILED_MTIME = cur
                print(f"[dashboard] hot-reload failed (keeping previous code): {e}", flush=True)
                return
            self.__class__ = mod.Hub
            for v in self.views.values():
                v.__class__ = mod.Dashboard
                v._cache.clear()
            self._rep.clear()
            self.prompt_version = mod.PROMPT_VERSION

    def _http_get(self, req):
        try:
            path = req.path.split("?")[0]
            if path == "/api/version":
                body = json.dumps({"version": self._ui_version()}).encode()
                kind = "application/json"
            elif path == "/api/state":
                from urllib.parse import parse_qs, urlparse
                q = parse_qs(urlparse(req.path).query)
                sym = (q.get("symbol") or [None])[0]
                vers = [v for v in (q.get("versions") or [""])[0].split(",") if v] or None
                want_arms = (q.get("arms") or [""])[0] == "1"
                ck = (sym, tuple(vers or ()), want_arms)
                with self._state_lock:                   # one compute at a time; polls within 3s share the answer
                    c = self._state_c.get(ck)
                    if c and time.time() - c[0] < 3:
                        body = c[1]
                    else:
                        body = json.dumps(_clean(self.state(sym, vers, want_arms)), default=str, allow_nan=False).encode()
                        self._state_c = {ck: (time.time(), body)}
                kind = "application/json"
            elif path == "/api/gates":
                body = json.dumps(_clean(self.gates_view()), default=str, allow_nan=False).encode()
                kind = "application/json"
            elif path in ("/", "/index.html"):
                body, kind = open(WEB, "rb").read(), "text/html; charset=utf-8"
            else:
                return req.send_error(404)
        except Exception as e:
            return req.send_error(500, str(e)[:200])
        req.send_response(200)
        req.send_header("Content-Type", kind)
        req.send_header("Cache-Control", "no-store")
        req.end_headers()
        try:
            req.wfile.write(body)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass                                   # the browser tab closed / refreshed mid-response: nothing to report

    def _http_post(self, req):
        try:
            path = req.path.split("?")[0]
            if path not in ("/api/control", "/api/gates"):
                return req.send_error(404)
            n = int(req.headers.get("Content-Length") or 0)
            body_req = json.loads(req.rfile.read(n) or b"{}")
            if path == "/api/gates":
                body = json.dumps(_clean(self.gates_op(body_req)), default=str, allow_nan=False).encode()
            else:
                body = json.dumps(self.control(body_req.get("symbol"), body_req.get("action"), body_req.get("agent"))).encode()
        except Exception as e:
            return req.send_error(500, str(e)[:200])
        req.send_response(200)
        req.send_header("Content-Type", "application/json")
        req.send_header("Cache-Control", "no-store")
        req.end_headers()
        req.wfile.write(body)

    def start(self, port=8070):
        hub = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                hub._maybe_reload()
                hub._http_get(self)

            def do_POST(self):
                hub._maybe_reload()
                hub._http_post(self)

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", port), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"Dashboard: http://127.0.0.1:{port}")
        return srv
