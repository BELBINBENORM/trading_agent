"""Live HTML dashboard for the shadow runner.

  python run_shadow.py --source mt5 --live --dashboard        # then open http://127.0.0.1:8070

One page for ALL symbols: candles have a symbol dropdown, everything else (scores, profit/loss, trades,
calls) is combined across symbols per model. Read-only: it never touches orders, books or risk state.
"""
import glob
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd

from report import _verdict, day_block_bootstrap, non_overlapping

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "index.html")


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
    return dict(calls=sum(p["calls"] for p in parts), failed=sum(p["failed"] for p in parts), acts=acts,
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

    def _paths(self, name, kind="trades"):
        pat = (rf"^\d{{8}}_\d{{6}}_{re.escape(name)}_{kind}\.jsonl$" if name != "single"
               else rf"^\d{{8}}_\d{{6}}_{kind}\.jsonl$")
        return sorted(p for p in glob.glob(os.path.join(self.cfg.log_dir, "*.jsonl"))
                      if re.match(pat, os.path.basename(p)))

    def _rows(self, path):
        """jsonl rows, cached by (path, size) so a 10 s poll does not re-read unchanged files."""
        key = (path, os.path.getsize(path))
        if key not in self._cache:
            self._cache[key] = _read_jsonl(path)
        return self._cache[key]

    @staticmethod
    def _is_stub(dec_rows):
        return bool(dec_rows) and str(dec_rows[0].get("model_id", "")).startswith("stub")

    def past_runs(self, name, cur_run, model_id=None):
        """earlier runs of this agent in log_dir (same model id only; offline stub runs are ignored)."""
        runs = []
        for p in self._paths(name):
            run = os.path.basename(p)[: -len("_trades.jsonl")]
            if run == cur_run:
                continue
            dec_p = p.replace("_trades.jsonl", "_decisions.jsonl")
            dec = self._rows(dec_p) if os.path.exists(dec_p) else []
            if self._is_stub(dec) or (model_id and dec and str(dec[0].get("model_id", "")) != model_id):
                continue
            base = {}
            bp = p.replace("_trades.jsonl", "_baseline_trades.jsonl")
            if os.path.exists(bp):
                for row in self._rows(bp):
                    base.setdefault(row.get("strategy", "?"), []).append(_fix(row))
            runs.append(dict(run=run, trades=[_fix(t) for t in self._rows(p)], decisions=dec, base=base))
        return runs

    @staticmethod
    def _summ(rows):
        acts = {"long": 0, "short": 0, "close": 0, "wait": 0}
        for r in rows:
            acts[r.get("action", "wait")] = acts.get(r.get("action", "wait"), 0) + 1
        lat = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
        errs = [r for r in rows if r.get("llm_error") or r.get("parse_error")]
        stamped = [r["called_at"] for r in rows if r.get("called_at")]
        return dict(calls=len(rows), failed=sum(not r.get("valid_json", True) for r in rows), acts=acts,
                    gate_rejected=sum(r.get("gate_approved") is False for r in rows),
                    avg_latency=(sum(lat) / len(lat)) if lat else None,
                    last_called=_ep(max(stamped)) if stamped else None,
                    last_bar=_ep(rows[-1]["ts"]) if rows else None,
                    last_triggers=rows[-1].get("triggers") if rows else None,
                    last_answer=(rows[-1].get("thesis") or "")[:140] if rows else None,
                    last_error=(errs[-1].get("llm_error") or errs[-1].get("parse_error")) if errs else None)

    def calls(self, name, run_id, model_id, day):
        """the model's calls in three ranges: current run, overall (all runs of this model), today (UTC day of the
        price feed, which is the time zone of the API data)"""
        cur, allr, today = [], [], []
        for p in self._paths(name, "decisions"):
            dec = self._rows(p)
            mine = [r for r in dec if not model_id or r.get("model_id") == model_id]
            is_cur = os.path.basename(p)[: -len("_decisions.jsonl")] == run_id
            if is_cur:
                cur = mine
            if is_cur or not self._is_stub(dec):
                allr += mine
                today += [r for r in mine if str(r.get("ts", ""))[:10] == day]
        return {"cur": self._summ(cur), "all": self._summ(allr), "today": self._summ(today)}


class Hub:
    """One server, one page, all symbols."""

    def __init__(self):
        self.views, self.base_id = {}, ""
        self._rep = {}

    def add(self, symbol, agents, cfg, base_id):
        self.views[symbol] = Dashboard(agents, cfg, base_id)
        self.base_id = base_id

    def update(self, symbol, df):
        self.views[symbol].update(df)

    def _cached(self, key, fn):
        c = self._rep.get(key[0])
        if not c or c[0] != key[1]:
            self._rep[key[0]] = c = (key[1], fn())
        return c[1]

    def state(self, symbol=None):
        views = self.views
        out = dict(now=time.time(), run=self.base_id, symbols=list(views), agents=[], trades=[], trades_hist=[],
                   bars={}, prices={}, last_bar={}, days={})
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
                                              status="closed"))
                for p in list(r.agent_book.open):
                    if p.get("entry_px") is not None:
                        out["trades"].append(dict(agent=name, symbol=sym, id=p["id"], side=p["side"], setup=p["setup"],
                                                  thesis=p["thesis"], entry_ts=_ep(p["opened_at"]), exit_ts=None,
                                                  entry=p["entry_raw"], exit=None, gross=None, target=p.get("target_px"),
                                                  net=p.get("unrealised_bps"), reason="open", status="open",
                                                  stop=p["stop_px"]))
        names = list(next(iter(views.values())).agents) if views else []
        for name in names:
            runners = [(sym, v, v.agents[name]) for sym, v in views.items() if name in v.agents]
            if not runners:
                continue
            r0 = runners[0][2]
            cur_tr = {s: list(r.agent_book.trades) for s, v, r in runners}
            cur_base = {s: {k: list(b.trades) for k, b in r.base_books.items() if k != "always_wait"} for s, v, r in runners}
            cur_dec = [d for s, v, r in runners for d in list(r.decisions)]
            past = {s: v.past_runs(name, r.run_id, r.cfg.model_id) for s, v, r in runners}
            all_tr = {s: [t for p in past[s] for t in p["trades"]] + cur_tr[s] for s in cur_tr}
            all_base = {}
            for s in cur_tr:
                d = {k: list(v_) for k, v_ in cur_base[s].items()}
                for p in past[s]:
                    for k, lst in p["base"].items():
                        d.setdefault(k, [])
                        d[k] = list(lst) + d[k]
                all_base[s] = d
            all_dec = [d for s in past for p in past[s] for d in p["decisions"]] + cur_dec
            k1 = (name, "cur", tuple(len(x) for x in cur_tr.values()), len(cur_dec),
                  tuple(sum(len(b) for b in d.values()) for d in cur_base.values()))
            k2 = (name, "all", tuple(len(x) for x in all_tr.values()), len(all_dec),
                  tuple(sum(len(b) for b in d.values()) for d in all_base.values()))
            rep = self._cached((k1[:2], k1), lambda: _combined_report(cur_tr, cur_base, cur_dec))
            rep_all = self._cached((k2[:2], k2), lambda: _combined_report(all_tr, all_base, all_dec))
            for s in past:
                for p in past[s]:
                    for t in p["trades"]:
                        out["trades_hist"].append(dict(agent=name, symbol=s, id=t["id"], side=t["side"], setup=t.get("setup"),
                                                       thesis=t.get("thesis"), entry_ts=_ep(t["entry_ts"]), exit_ts=_ep(t["exit_ts"]),
                                                       entry=t.get("entry_raw"), exit=t.get("exit_raw"), gross=t.get("gross_bps"),
                                                       target=t.get("target_px"), net=t["net_bps"], reason=t.get("exit_reason"),
                                                       status="closed", run=p["run"]))
            tot_cur = sum(t["net_bps"] for x in cur_tr.values() for t in x)
            tot_all = sum(t["net_bps"] for x in all_tr.values() for t in x)
            parts = [v.calls(name, r.run_id, r.cfg.model_id, out["days"].get(s, "")) for s, v, r in runners]
            calls = {k: _merge_calls([p_[k] for p_ in parts]) for k in ("cur", "all", "today")}
            quiet = []
            for s, v, r in runners:
                st = dict(getattr(r.trig, "status", {}) or {})
                st.update(symbol=s, max_per_hour=r.cfg.max_calls_per_hour, max_per_day=r.cfg.max_triggers_per_day,
                          mode=r.cfg.trigger_mode, window=r.cfg.move_window_min)
                quiet.append(st)
            out["agents"].append(dict(
                name=name, model_id=r0.cfg.model_id, provider=r0.cfg.provider,
                open=sum(len(r.agent_book.open) for s, v, r in runners),
                report=dict(agent=rep["agent"], baselines=rep["baselines"], verdict=rep["verdict"],
                            wait_rate=rep["wait_rate"], json_validity=rep["json_validity"], decisions=rep["decisions"]),
                overall=dict(agent=rep_all["agent"], baselines=rep_all["baselines"], verdict=rep_all["verdict"],
                             wait_rate=rep_all["wait_rate"], json_validity=rep_all["json_validity"],
                             decisions=rep_all["decisions"], runs=max(len(p) for p in past.values()) + 1, total=tot_all),
                current=dict(n=sum(len(x) for x in cur_tr.values()), total=tot_cur),
                pnl_current=sorted([[_ep(t["exit_ts"]), t["net_bps"]] for x in cur_tr.values() for t in x], key=lambda z: z[0]),
                pnl_history=sorted([[_ep(t["exit_ts"]), t["net_bps"]] for s in past for p in past[s] for t in p["trades"]],
                                   key=lambda z: z[0]),
                calls=calls, quiet=quiet))
        out["trades_hist"] = sorted(out["trades_hist"], key=lambda z: -z["exit_ts"])[:1000]
        return out

    def start(self, port=8070):
        hub = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                try:
                    path = self.path.split("?")[0]
                    if path == "/api/state":
                        body = json.dumps(_clean(hub.state()), default=str, allow_nan=False).encode()
                        kind = "application/json"
                    elif path in ("/", "/index.html"):
                        body, kind = open(WEB, "rb").read(), "text/html; charset=utf-8"
                    else:
                        return self.send_error(404)
                except Exception as e:
                    return self.send_error(500, str(e)[:200])
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", port), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"Dashboard: http://127.0.0.1:{port}")
        return srv
