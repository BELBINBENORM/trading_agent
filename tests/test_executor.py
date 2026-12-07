from dataclasses import replace
from types import SimpleNamespace as NS
import pytest

from config import CFG
from executor import DemoExecutor, ExecutorError


class FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO = 0; ACCOUNT_MARGIN_MODE_RETAIL_HEDGING = 2
    TRADE_ACTION_DEAL = 1; TRADE_ACTION_SLTP = 6; ORDER_TYPE_BUY = 0; ORDER_TYPE_SELL = 1; ORDER_TIME_GTC = 0
    ORDER_FILLING_FOK = 0; ORDER_FILLING_IOC = 1; ORDER_FILLING_RETURN = 2
    TRADE_RETCODE_DONE = 10009; TRADE_RETCODE_PLACED = 10008; TRADE_RETCODE_INVALID_FILL = 10030
    POSITION_TYPE_BUY = 0; DEAL_ENTRY_IN = 0; DEAL_ENTRY_OUT = 1; DEAL_TYPE_BUY = 0
    DEAL_REASON_SL = 4; DEAL_REASON_CLIENT = 0; DEAL_REASON_EXPERT = 3

    def __init__(self, trade_mode=0, margin_mode=2, algo=True, reject_fills=0, always_fail=False):
        self.acc = NS(login=1, server="XM-Demo", balance=1000, currency="USD",
                      trade_mode=trade_mode, margin_mode=margin_mode, trade_allowed=True)
        self.algo, self.reject_fills, self.always_fail = algo, reject_fills, always_fail
        self.positions, self.deals, self.sent, self._t = [], [], [], 100
    def initialize(self): return True
    def last_error(self): return (1, "ok")
    def account_info(self): return self.acc
    def terminal_info(self): return NS(trade_allowed=self.algo)
    def symbol_select(self, s, on): return True
    def symbol_info(self, s): return NS(volume_min=0.01, volume_max=10, volume_step=0.01, digits=2, point=0.01,
                                       trade_stops_level=10, filling_mode=3)
    def symbol_info_tick(self, s): return NS(bid=60000.0, ask=60002.0)
    def positions_get(self, symbol=None): return list(self.positions)
    def order_send(self, req):
        self.sent.append(req)
        if req.get("action") == self.TRADE_ACTION_SLTP:
            p = [x for x in self.positions if x.ticket == req["position"]][0]
            p.sl = req["sl"]
            return NS(retcode=10009, comment="", price=0, order=0)
        if self.always_fail: return NS(retcode=10006, comment="rejected", price=0, order=0)
        if self.reject_fills > 0:
            self.reject_fills -= 1; return NS(retcode=10030, comment="fill", price=0, order=0)
        if "position" in req:
            p = [x for x in self.positions if x.ticket == req["position"]][0]
            self.positions.remove(p)
            self.deals.append(NS(position=p.ticket, entry=1, type=1, price=req["price"], profit=-1.5,
                                 commission=-0.1, swap=0, fee=0, reason=3))
            return NS(retcode=10009, comment="", price=req["price"], order=0)
        self._t += 1
        self.positions.append(NS(ticket=self._t, magic=req["magic"], comment=req["comment"], volume=req["volume"],
                                 type=req["type"], sl=req["sl"]))
        self.deals.append(NS(position=self._t, entry=0, type=req["type"], price=req["price"], profit=0,
                             commission=-0.1, swap=0, fee=0, reason=3))
        return NS(retcode=10009, comment="", price=req["price"], order=self._t)
    def history_deals_get(self, position=None): return [d for d in self.deals if d.position == position]


def ex(tmp_path, **kw):
    cfg = replace(CFG, log_dir=str(tmp_path))
    return DemoExecutor(cfg, "t", mt5_module=FakeMT5(**kw)), cfg


def test_refuses_real_account(tmp_path):
    with pytest.raises(ExecutorError, match="not a DEMO"):
        ex(tmp_path, trade_mode=2)

def test_refuses_netting(tmp_path):
    with pytest.raises(ExecutorError, match="HEDGING"):
        ex(tmp_path, margin_mode=0)

def test_refuses_algo_off(tmp_path):
    with pytest.raises(ExecutorError, match="Algo trading"):
        ex(tmp_path, algo=False)

def test_open_long_and_short_sl_and_volume(tmp_path):
    e, cfg = ex(tmp_path)
    assert e.open("P1", "long", 20.0) and e.open("P2", "short", 30.0)
    l, s = e.mt5.sent
    assert l["type"] == 0 and l["price"] == 60002.0 and l["sl"] == round(60002 * (1 - 20 / 1e4), 2)
    assert s["type"] == 1 and s["price"] == 60000.0 and s["sl"] == round(60000 * (1 + 30 / 1e4), 2)
    assert l["volume"] == 0.01 and l["magic"] == cfg.magic and l["comment"] == "ta:P1"
    assert len(e.mt5.positions) == 2          # long and short open together (hedging)

def test_max_open_positions(tmp_path):
    e, cfg = ex(tmp_path)
    for i in range(cfg.max_open_positions): assert e.open(f"P{i}", "long", 20)
    assert e.open("PX", "long", 20) is False

def test_lot_hard_cap(tmp_path):
    cfg = replace(CFG, log_dir=str(tmp_path), size_lots=9.0)
    e = DemoExecutor(cfg, "t", mt5_module=FakeMT5())
    assert e._volume() == cfg.size_hard_cap_lots

def test_settle_closes_and_records(tmp_path):
    e, _ = ex(tmp_path)
    e.open("P1", "long", 20)
    e.settle("P1", "horizon")
    assert e.mt5.positions == [] and len(e.results) == 1 and e.results[0]["side"] == "long"
    n = len(e.mt5.sent); e.settle("P1")      # second call is a no-op
    assert len(e.mt5.sent) == n

def test_stopped_out_server_side_still_recorded(tmp_path):
    e, _ = ex(tmp_path)
    e.open("P1", "short", 20)
    p = e.mt5.positions.pop()                # broker stop fired before the shadow exit
    e.mt5.deals.append(NS(position=p.ticket, entry=1, type=0, price=60100, profit=-5, commission=-0.1,
                          swap=0, fee=0, reason=4))
    e.settle("P1", "stop")
    assert e.results[0]["exit_reason_real"] == "stop"

def test_fill_mode_fallback(tmp_path):
    e, _ = ex(tmp_path, reject_fills=1)
    assert e.open("P1", "long", 20) and len(e.mt5.sent) == 2

def test_order_failure_never_raises(tmp_path):
    e, _ = ex(tmp_path, always_fail=True)
    assert e.open("P1", "long", 20) is False

def test_orphans_closed_at_startup(tmp_path):
    m = FakeMT5()
    m.positions.append(NS(ticket=7, magic=CFG.magic, comment="ta:P9", volume=0.01, type=0, sl=1))
    m.positions.append(NS(ticket=8, magic=999, comment="manual", volume=0.01, type=0, sl=1))  # not ours
    DemoExecutor(replace(CFG, log_dir=str(tmp_path)), "t", mt5_module=m)
    assert [p.ticket for p in m.positions] == [8]


def test_modify_stop_only_tightens(tmp_path):
    e, _ = ex(tmp_path)
    assert e.open("P1", "long", 40.0)                      # long, sl ~ 59,882
    old = e.mt5.positions[0].sl
    assert e.modify_stop("P1", old - 50) is False          # looser: refused
    assert e.modify_stop("P1", 59990.0) is True            # tighter: TRADE_ACTION_SLTP sent
    assert e.mt5.positions[0].sl == 59990.0
    assert e.mt5.sent[-1]["action"] == FakeMT5.TRADE_ACTION_SLTP
    assert e.modify_stop("P1", 60000.0) is False           # too close to the price (stops level): refused
    assert e.modify_stop("NOPE", 59990.0) is False
