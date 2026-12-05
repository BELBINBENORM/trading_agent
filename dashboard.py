"""Live HTML dashboard for the shadow runner (same idea as plan 2's app.py + web/index.html).

  python run_shadow.py --source mt5 --live --dashboard        # then open http://127.0.0.1:8070

Shows, per agent/model: trade history, 1-minute candles with that agent's entries and exits,
profit/loss chart, model calls today (UTC day), score of the current run and of past runs.
Read-only: it never touches orders, books or risk state.
"""
import glob
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd

from report import build_report, trade_stats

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


def _clean_status(st, cfg):
    st = dict(st or {})
    st["max_per_hour"], st["max_per_day"] = cfg.max_calls_per_hour, cfg.max_triggers_per_day
    st["min_move_bps"], st["mult"], st["window"] = cfg.move_min_bps, cfg.move_mult, cfg.move_window_min
    st["mode"] = cfg.trigger_mode
    return st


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
    """trade row from a jsonl file -> timestamps back to pd.Timestamp so report.trade_stats works."""
    t = dict(t)
    t["entry_ts"], t["exit_ts"] = pd.Timestamp(t["entry_ts"]), pd.Timestamp(t["exit_ts"])
    return t


def _light(trades):
    """cheap score for past runs (no bootstrap): n, total, mean, win rate, worst day, drawdown."""
    if not trades:
        return dict(n=0, total=0.0, mean=None, win=None, worst_day=0.0, dd=0.0)
    v = [t["net_bps"] for t in trades]
    cum, peak, dd, byday = 0.0, 0.0, 0.0, {}
    for t in sorted(trades, key=lambda x: x["exit_ts"]):
        cum += t["net_bps"]; peak = max(peak, cum); dd = max(dd, peak - cum)
        d = t["exit_ts"].date(); byday[d] = byday.get(d, 0) + t["net_bps"]
    return dict(n=len(v), total=sum(v), mean=sum(v) / len(v), win=sum(x > 0 for x in v) / len(v),
                worst_day=min(byday.values()), dd=dd)


class Dashboard:
    def __init__(self, agents: dict, cfg, base_id):
        self.agents, self.cfg, self.base_id = agents, cfg, base_id
        self.df = None
        self._rep_cache = {}
        self._hist_cache = {}

    def update(self, df):
        self.df = df

    # ---------- per-agent pieces ----------
    def _paths(self, name, kind="trades"):
        pat = (rf"^\d{{8}}_\d{{6}}_{re.escape(name)}_{kind}\.jsonl$" if name != "single"
               else rf"^\d{{8}}_\d{{6}}_{kind}\.jsonl$")
        return sorted(p for p in glob.glob(os.path.join(self.cfg.log_dir, "*.jsonl"))
                      if re.match(pat, os.path.basename(p)))

    def _rows(self, path):
        """jsonl rows, cached by (path, size) so a 10 s poll does not re-read unchanged files."""
        key = (path, os.path.getsize(path))
        if key not in self._hist_cache:
            self._hist_cache[key] = _read_jsonl(path)
        return self._hist_cache[key]

    @staticmethod
    def _is_stub(dec_rows):
        return bool(dec_rows) and str(dec_rows[0].get("model_id", "")).startswith("stub")

    def _past_runs(self, name, cur_run, model_id=None):
        """earlier runs of this agent found in log_dir. Offline stub test runs are ignored."""
        runs = []
        for p in self._paths(name):
            run = os.path.basename(p)[: -len("_trades.jsonl")]
            if run == cur_run:
                continue
            dec_p = p.replace("_trades.jsonl", "_decisions.jsonl")
            dec = self._rows(dec_p) if os.path.exists(dec_p) else []
            if self._is_stub(dec):
                continue
            if model_id and dec and str(dec[0].get("model_id", "")) != model_id:
                continue                                   # a different model used this slot: not this model's history
            base = {}
            bp = p.replace("_trades.jsonl", "_baseline_trades.jsonl")
            if os.path.exists(bp):
                for row in self._rows(bp):
                    base.setdefault(row.get("strategy", "?"), []).append(_fix(row))
            runs.append(dict(run=run, trades=[_fix(t) for t in self._rows(p)], decisions=dec, base=base))
        return runs

    def _calls_today(self, name, day, model_id=None):
        rows = []
        for p in self._paths(name, "decisions"):
            dec = self._rows(p)
            if not self._is_stub(dec):
                rows += [r for r in dec if str(r.get("ts", ""))[:10] == day
                         and (not model_id or r.get("model_id") == model_id)]
        acts = {"long": 0, "short": 0, "close": 0, "wait": 0}
        for r in rows:
            acts[r.get("action", "wait")] = acts.get(r.get("action", "wait"), 0) + 1
        lat = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
        errs = [r for r in rows if r.get("llm_error") or r.get("parse_error")]
        last = errs[-1] if errs else None
        stamped = [r["called_at"] for r in rows if r.get("called_at")]
        return dict(calls=len(rows), failed=sum(not r.get("valid_json", True) for r in rows),
                    acts=acts, gate_rejected=sum(r.get("gate_approved") is False for r in rows),
                    avg_latency=(sum(lat) / len(lat)) if lat else None,
                    last_called=_ep(max(stamped)) if stamped else None,
                    last_bar=_ep(rows[-1]["ts"]) if rows else None,
                    last_triggers=rows[-1].get("triggers") if rows else None,
                    last_error=(last.get("llm_error") or last.get("parse_error")) if last else None)

    def _report(self, r):
        key = (len(r.agent_book.trades), len(r.decisions), sum(len(b.trades) for b in r.base_books.values()))
        c = self._rep_cache.get(r.run_id)
        if not c or c[0] != key:
            rep = build_report(r.run_id, list(r.agent_book.trades),
                               {k: list(b.trades) for k, b in r.base_books.items() if k != "always_wait"},
                               list(r.decisions), r.meta, r.cfg,
                               variant_trades={k: list(b.trades) for k, b in r.variant_books.items()})
            self._rep_cache[r.run_id] = c = (key, rep)
        return c[1]

    def _overall(self, r, name, past):
        """score over ALL history + the current run, same columns as the current-run score."""
        tr = [t for p in past for t in p["trades"]] + list(r.agent_book.trades)
        dec = [d for p in past for d in p["decisions"]] + list(r.decisions)
        base = {}
        for p in past:
            for k, v in p["base"].items():
                base.setdefault(k, []).extend(v)
        for k, b in r.base_books.items():
            if k != "always_wait":
                base.setdefault(k, []).extend(list(b.trades))
        key = (name, len(tr), len(dec), sum(len(v) for v in base.values()))
        c = self._rep_cache.get(("all", name))
        if not c or c[0] != key:
            rep = build_report("all", tr, base, dec, r.meta, r.cfg)
            self._rep_cache[("all", name)] = c = (key, rep)
        rep = c[1]
        return dict(agent=rep["agent"], baselines=rep["baselines"], verdict=rep["verdict"],
                    wait_rate=rep["wait_rate"], json_validity=rep["json_validity"], decisions=rep["decisions"],
                    runs=len(past) + 1, total=sum(t["net_bps"] for t in tr))

    # ---------- full state for the page ----------
    def state(self):
        df = self.df
        out = dict(now=time.time(), run=self.base_id, symbol=self.cfg.symbol, agents=[], bars=[], trades=[])
        if df is None or not len(df):
            return out
        last_ts = df.index[-1]
        day = str(last_ts.date())
        out["day"] = day
        out["last_bar"] = _ep(last_ts)
        tail = df.iloc[-720:]
        out["bars"] = [[_ep(ts), float(r.open), float(r.high), float(r.low), float(r.close)]
                       for ts, r in zip(tail.index, tail.itertuples())]
        out["max_triggers_per_day"] = self.cfg.max_triggers_per_day
        for name, r in list(self.agents.items()):
            tr = list(r.agent_book.trades)
            op = list(r.agent_book.open)
            for t in tr:
                out["trades"].append(dict(agent=name, id=t["id"], side=t["side"], setup=t["setup"], thesis=t["thesis"],
                                          entry_ts=_ep(t["entry_ts"]), exit_ts=_ep(t["exit_ts"]),
                                          entry=t["entry_raw"], exit=t["exit_raw"], gross=t["gross_bps"], target=t.get("target_px"),
                                          net=t["net_bps"], reason=t["exit_reason"], status="closed"))
            for p in op:
                if p.get("entry_px") is not None:
                    out["trades"].append(dict(agent=name, id=p["id"], side=p["side"], setup=p["setup"],
                                              thesis=p["thesis"], entry_ts=_ep(p["opened_at"]), exit_ts=None,
                                              entry=p["entry_raw"], exit=None, gross=None, target=p.get("target_px"),
                                              net=p.get("unrealised_bps"), reason="open", status="open",
                                              stop=p["stop_px"]))
            rep = self._report(r)
            past = self._past_runs(name, r.run_id, r.cfg.model_id)
            cur_light = _light(tr)
            out["agents"].append(dict(
                name=name, model_id=r.cfg.model_id, provider=r.cfg.provider, run_id=r.run_id,
                open=len(op), report=dict(agent=rep["agent"], baselines=rep["baselines"], verdict=rep["verdict"],
                                          wait_rate=rep["wait_rate"], json_validity=rep["json_validity"],
                                          decisions=rep["decisions"], mean_latency_s=rep["mean_latency_s"],
                                          risk_rejections=rep["risk_rejections"]),
                current=cur_light, overall=self._overall(r, name, past),
                pnl_current=[[_ep(t["exit_ts"]), t["net_bps"]] for t in sorted(tr, key=lambda x: x["exit_ts"])],
                pnl_history=sorted([[_ep(t["exit_ts"]), t["net_bps"]] for p in past for t in p["trades"]],
                                   key=lambda x: x[0]),
                calls=self._calls_today(name, day, r.cfg.model_id),
                quiet=_clean_status(getattr(r.trig, "status", {}), self.cfg)))
        return out

    # ---------- server ----------
    def start(self, port=8070):
        dash = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                try:
                    if self.path.startswith("/api/state"):
                        body, kind = json.dumps(_clean(dash.state()), default=str, allow_nan=False).encode(), "application/json"
                    elif self.path in ("/", "/index.html"):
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


class Hub:
    """One server, one page, several symbols. Each symbol has its own Dashboard view (own agents, books, logs)."""

    def __init__(self):
        self.views = {}

    def add(self, symbol, agents, cfg, base_id):
        self.views[symbol] = Dashboard(agents, cfg, base_id)

    def update(self, symbol, df):
        self.views[symbol].update(df)

    def _summary(self):
        out = []
        for sym, v in self.views.items():
            ags = list(v.agents.values())
            out.append(dict(symbol=sym, total=sum(t["net_bps"] for r in ags for t in list(r.agent_book.trades)),
                            open=sum(len(r.agent_book.open) for r in ags),
                            trades=sum(len(r.agent_book.trades) for r in ags)))
        return out

    def state(self, symbol=None):
        symbol = symbol if symbol in self.views else next(iter(self.views))
        st = self.views[symbol].state()
        st["symbol"] = symbol
        st["symbols"] = self._summary()
        return st

    def start(self, port=8070):
        from urllib.parse import urlparse, parse_qs
        hub = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                try:
                    u = urlparse(self.path)
                    if u.path == "/api/state":
                        sym = (parse_qs(u.query).get("symbol") or [None])[0]
                        body = json.dumps(_clean(hub.state(sym)), default=str, allow_nan=False).encode()
                        kind = "application/json"
                    elif u.path in ("/", "/index.html"):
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
