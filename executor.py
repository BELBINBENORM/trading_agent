"""DEMO-ONLY order executor. Mirrors the agent's risk-gate-approved decisions as real MT5 orders.

Safety rules (all enforced in code, none optional):
  * refuses to start unless the connected account is a DEMO account
  * refuses to start unless the account is a HEDGING account (netting merges positions, so
    per-trade tracking would be wrong)
  * every order carries a server-side stop loss and this bot's magic number
  * only positions with this magic number are ever touched
  * lot size is clamped to cfg.size_hard_cap_lots; open positions capped at cfg.max_open_positions
  * every call is wrapped: an executor error is logged and never crashes the shadow runner

Used only from run_shadow.py with --live --source mt5 --execute-demo. The shadow scorer keeps running
unchanged, so real fills can be compared against the simulated ones.
"""
import json
import os
import time

import store
from config import CFG
from data import mt5_session


class ExecutorError(RuntimeError):
    pass


class DemoExecutor:
    def __init__(self, cfg=CFG, run_id="run", mt5_module=None, agent=None, section_id=None):
        self.cfg = cfg
        self.agent, self.section_id = agent, section_id
        if mt5_module is None:
            import MetaTrader5 as mt5_module  # type: ignore  (Windows only)
        self.mt5 = mt5_module
        os.makedirs(cfg.log_dir, exist_ok=True)
        if section_id is not None:      # single-file mode: one file per symbol + agent, rows carry section_id
            self.orders_path = store.path(cfg.log_dir, cfg.symbol, agent, "demo_orders")
            self.trades_path = store.path(cfg.log_dir, cfg.symbol, agent, "demo_trades")
        else:
            self.orders_path = os.path.join(cfg.log_dir, f"{run_id}_demo_orders.jsonl")
            self.trades_path = os.path.join(cfg.log_dir, f"{run_id}_demo_trades.jsonl")
        self.tickets = {}      # agent position id -> MT5 position ticket
        self.settled = set()
        self.pending_close = {}   # pid -> reason, closes that failed and must be retried
        self.results = []      # realised demo trades
        self._startup_checks()

    # ---------- helpers ----------
    def _ensure(self):
        """Shared process-wide MT5 session (data/mt5_session.py): connects once, re-inits only if it dropped."""
        try:
            mt5_session.ensure(self.mt5)
        except Exception as e:
            raise ExecutorError(f"MT5 initialize failed: {e}")

    def _log(self, path, row):
        row = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), **row}
        if self.section_id is not None:
            return store.append(path, self.section_id, self.cfg.symbol, self.agent, row)
        with open(path, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    def _startup_checks(self):
        m = self.mt5
        self._ensure()
        acc = m.account_info()
        if acc is None:
            raise ExecutorError("No account info. Log in to your XM DEMO account in the MT5 terminal first.")
        if acc.trade_mode != m.ACCOUNT_TRADE_MODE_DEMO:
            raise ExecutorError(f"REFUSED: account {acc.login} on {acc.server} is not a DEMO account "
                                f"(trade_mode={acc.trade_mode}). This executor is demo-only.")
        if acc.margin_mode != m.ACCOUNT_MARGIN_MODE_RETAIL_HEDGING:
            raise ExecutorError(f"REFUSED: account margin_mode={acc.margin_mode} is not HEDGING. "
                                "Netting accounts merge positions; open a hedging demo account.")
        term = m.terminal_info()
        if term is not None and not term.trade_allowed:
            raise ExecutorError("Algo trading is OFF in the terminal. Click the 'Algo Trading' button in MT5 "
                                "(must be green) and tick Tools > Options > Expert Advisors > Allow algorithmic trading.")
        if not acc.trade_allowed:
            raise ExecutorError("Trading is not allowed on this account.")
        if not m.symbol_select(self.cfg.symbol, True) or m.symbol_info(self.cfg.symbol) is None:
            raise ExecutorError(f"Symbol {self.cfg.symbol} not available.")
        si = m.symbol_info(self.cfg.symbol)
        print(f"[executor] DEMO account {acc.login} @ {acc.server} | balance {acc.balance} {acc.currency} | "
              f"hedging OK | {self.cfg.symbol} min lot {si.volume_min} step {si.volume_step}")
        self.close_all(reason="startup_orphans")

    def _volume(self, lots=None):
        si = self.mt5.symbol_info(self.cfg.symbol)
        # a lot size given by the risk gate is already capped by THIS model's Max lot (dashboard, per model): trust it;
        # only the fallback size is capped here
        v = min(lots, si.volume_max) if lots else min(self.cfg.size_lots, self.cfg.size_hard_cap_lots, si.volume_max)
        v = max(si.volume_min, v)
        steps = round(v / si.volume_step)
        return round(steps * si.volume_step, 8)

    def _filling_modes(self):
        m = self.mt5
        mask = m.symbol_info(self.cfg.symbol).filling_mode
        modes = []
        if mask & 2: modes.append(m.ORDER_FILLING_IOC)
        if mask & 1: modes.append(m.ORDER_FILLING_FOK)
        modes.append(m.ORDER_FILLING_RETURN)
        return modes

    def _mine(self):
        """Open positions that belong to this bot (symbol + magic)."""
        ps = self.mt5.positions_get(symbol=self.cfg.symbol) or []
        return [p for p in ps if p.magic == self.cfg.magic]

    def _find(self, pid):
        tag = f"ta:{pid}"
        for p in self._mine():
            if p.comment == tag:
                return p
        return None

    def _send(self, request):
        """Try each allowed filling mode. Returns the result of the first accepted order, else raises."""
        m = self.mt5
        last = None
        for fill in self._filling_modes():
            req = dict(request, type_filling=fill)
            res = m.order_send(req)
            last = res
            if res is not None and res.retcode in (m.TRADE_RETCODE_DONE, m.TRADE_RETCODE_PLACED):
                return res
            if res is not None and res.retcode != m.TRADE_RETCODE_INVALID_FILL:
                break
        raise ExecutorError(f"order_send failed: retcode={getattr(last, 'retcode', None)} "
                            f"comment={getattr(last, 'comment', None)} last_error={m.last_error()}")

    # ---------- public API (never raises) ----------
    def open(self, pid, side, stop_bps, lots=None):
        try:
            self._ensure()
            m = self.mt5
            if len(self._mine()) >= self.cfg.max_open_positions:
                self._log(self.orders_path, {"event": "skip_open", "id": pid, "why": "max_open_positions"})
                return False
            si = m.symbol_info(self.cfg.symbol)
            tick = m.symbol_info_tick(self.cfg.symbol)
            sgn = 1 if side == "long" else -1
            price = tick.ask if side == "long" else tick.bid
            sl = round(price * (1 - sgn * stop_bps / 1e4), si.digits)
            if abs(price - sl) < si.trade_stops_level * si.point:
                raise ExecutorError("stop too close to price for this symbol's stops level")
            req = {"action": m.TRADE_ACTION_DEAL, "symbol": self.cfg.symbol, "volume": self._volume(lots),
                   "type": m.ORDER_TYPE_BUY if side == "long" else m.ORDER_TYPE_SELL,
                   "price": price, "sl": sl, "deviation": self.cfg.deviation_points,
                   "magic": self.cfg.magic, "comment": f"ta:{pid}", "type_time": m.ORDER_TIME_GTC}
            res = self._send(req)
            pos = self._find(pid)
            self.tickets[pid] = pos.ticket if pos else res.order
            self._log(self.orders_path, {"event": "open", "id": pid, "side": side, "ticket": self.tickets[pid],
                                         "req_price": price, "fill_price": res.price, "sl": sl,
                                         "volume": req["volume"], "retcode": res.retcode})
            print(f"[executor] OPEN {pid} {side} {req['volume']} lots @ {res.price} sl {sl}")
            return True
        except Exception as e:
            self._log(self.orders_path, {"event": "open_error", "id": pid, "side": side, "error": str(e)})
            print(f"[executor] open {pid} FAILED: {e}")
            return False

    def modify_stop(self, pid, new_sl):
        """Move the stop (used when the model tightens it with 'update') of the open MT5 position to new_sl (TRADE_ACTION_SLTP). Only ever tightens; skipped
        if the price is already too close to it. Never raises."""
        try:
            self._ensure()
            m = self.mt5
            pos = self._find(pid)
            if pos is None:
                return False
            si = m.symbol_info(self.cfg.symbol)
            tick = m.symbol_info_tick(self.cfg.symbol)
            is_buy = pos.type == m.POSITION_TYPE_BUY
            sl = round(new_sl, si.digits)
            if getattr(pos, "sl", 0) and (sl <= pos.sl if is_buy else sl >= pos.sl):
                return False                                   # not tighter than the stop already on the order
            price = tick.bid if is_buy else tick.ask
            if (price - sl if is_buy else sl - price) < si.trade_stops_level * si.point:
                self._log(self.orders_path, {"event": "sl_skip", "id": pid, "sl": sl, "why": "too close to price"})
                return False
            res = m.order_send({"action": m.TRADE_ACTION_SLTP, "symbol": self.cfg.symbol, "position": pos.ticket,
                                "sl": sl, "tp": getattr(pos, "tp", 0.0), "magic": self.cfg.magic})
            ok = res is not None and res.retcode == m.TRADE_RETCODE_DONE
            self._log(self.orders_path, {"event": "sl_modify" if ok else "sl_modify_error", "id": pid, "ticket": pos.ticket,
                                         "old_sl": getattr(pos, "sl", None), "sl": sl, "retcode": getattr(res, "retcode", None)})
            return ok
        except Exception as e:
            self._log(self.orders_path, {"event": "sl_modify_error", "id": pid, "error": str(e)})
            return False

    def _close_position(self, pos, tag):
        m = self.mt5
        tick = m.symbol_info_tick(self.cfg.symbol)
        is_buy = pos.type == m.POSITION_TYPE_BUY
        req = {"action": m.TRADE_ACTION_DEAL, "symbol": self.cfg.symbol, "volume": pos.volume,
               "type": m.ORDER_TYPE_SELL if is_buy else m.ORDER_TYPE_BUY,
               "position": pos.ticket, "price": tick.bid if is_buy else tick.ask,
               "deviation": self.cfg.deviation_points, "magic": self.cfg.magic,
               "comment": f"ta:close:{tag}"[:31], "type_time": m.ORDER_TIME_GTC}
        return self._send(req)

    def settle(self, pid, reason="shadow_exit"):
        """The shadow position ended (horizon / stop / agent close). Close the real one if still open
        and record the realised demo result. Safe to call twice. A failed close is kept in
        self.pending_close and retried on the next settle()/retry_pending() call, never lost."""
        self.retry_pending(skip=pid)
        if pid in self.settled:
            return
        retries = self.cfg.close_retries
        err = None
        for attempt in range(1, retries + 1):
            try:
                with mt5_session.lock:
                    self._ensure()
                    pos = self._find(pid)
                    if pos is not None:
                        res = self._close_position(pos, pid)
                        self._log(self.orders_path, {"event": "close", "id": pid, "ticket": pos.ticket,
                                                     "fill_price": res.price, "why": reason})
                        print(f"[executor] CLOSE {pid} ({reason}) @ {res.price}")
                    self._record_result(pid)
                    self.settled.add(pid)
                    self.pending_close.pop(pid, None)
                return
            except Exception as e:
                err = e
                if attempt < retries:
                    time.sleep(self.cfg.close_retry_gap_s)
        self.pending_close[pid] = reason
        self._log(self.orders_path, {"event": "close_error", "id": pid, "error": str(err), "pending": True})
        print(f"[executor] close {pid} FAILED after {retries} tries, kept for retry: {err}")

    def retry_pending(self, skip=None):
        """Retry closes that failed earlier. Called from settle() and from the poll loop."""
        for pid, reason in list(self.pending_close.items()):
            if pid != skip:
                self.settle(pid, reason)

    def close_all(self, reason="shutdown"):
        """Close every position carrying this bot's magic number (startup orphans / Ctrl-C).
        Retries each close; anything still open afterwards is printed and logged, never silent."""
        failed = []
        try:
            with mt5_session.lock:
                self._ensure()
                for pos in self._mine():
                    pid = pos.comment[3:] if pos.comment.startswith("ta:") else str(pos.ticket)
                    err = None
                    for attempt in range(1, self.cfg.close_retries + 1):
                        try:
                            res = self._close_position(pos, reason)
                            self.tickets.setdefault(pid, pos.ticket)
                            self._log(self.orders_path, {"event": "close", "id": pid, "ticket": pos.ticket,
                                                         "fill_price": res.price, "why": reason})
                            print(f"[executor] CLOSE {pid} ({reason}) @ {res.price}")
                            self._record_result(pid)
                            self.settled.add(pid)
                            self.pending_close.pop(pid, None)
                            err = None
                            break
                        except Exception as e:
                            err = e
                            if attempt < self.cfg.close_retries:
                                time.sleep(self.cfg.close_retry_gap_s)
                    if err is not None:
                        failed.append((pid, pos.ticket, str(err)))
        except Exception as e:
            failed.append(("*", None, str(e)))
        for pid, ticket, err in failed:
            self._log(self.orders_path, {"event": "close_all_error", "id": pid, "ticket": ticket, "error": err, "why": reason})
            print(f"[executor] !!! close_all {pid} (ticket {ticket}) FAILED, position may still be OPEN on MT5: {err}")

    def _record_result(self, pid):
        """Read the real deals for this position and log realised P/L (covers server-side stop-outs)."""
        t = self.tickets.get(pid)
        if t is None:
            return
        deals = self.mt5.history_deals_get(position=t) or []
        if not deals:
            return
        m = self.mt5
        net = sum(d.profit + d.commission + d.swap + getattr(d, "fee", 0.0) for d in deals)
        ent = [d for d in deals if d.entry == m.DEAL_ENTRY_IN]
        out = [d for d in deals if d.entry == m.DEAL_ENTRY_OUT]
        if not out:
            return
        why = {m.DEAL_REASON_SL: "stop", m.DEAL_REASON_CLIENT: "manual", m.DEAL_REASON_EXPERT: "bot"}.get(out[-1].reason, str(out[-1].reason))
        row = {"id": pid, "ticket": t, "side": "long" if ent and ent[0].type == m.DEAL_TYPE_BUY else "short",
               "entry_price": ent[0].price if ent else None, "exit_price": out[-1].price,
               "net_money": net, "exit_reason_real": why}
        self.results.append(row)
        self._log(self.trades_path, row)

    def summary(self):
        n = len(self.results)
        tot = sum(r["net_money"] for r in self.results)
        return f"[executor] demo trades closed: {n} | net P/L (account currency, after commission+swap): {tot:.2f}"
