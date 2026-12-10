"""One process-wide MetaTrader5 session. initialize() once, keep it open, never shutdown per poll.

Every MT5 call in the process (feed polls, executor orders) must hold `lock`.
Optional .env: MT5_PATH, MT5_LOGIN, MT5_PASSWORD, MT5_SERVER (only passed to initialize() if set).
"""
import os
import threading
import time

lock = threading.RLock()
RETRY_SLEEPS = (2, 5, 10)        # seconds before retry 1, 2, 3
SETTLE_WAIT_S = 2                # wait after shutdown() before initialize() again


def _mt5():
    import MetaTrader5 as mt5  # type: ignore  (Windows only)
    return mt5


def _kwargs():
    kw = {}
    if os.getenv("MT5_PATH", "").strip():
        kw["path"] = os.getenv("MT5_PATH").strip()
    if os.getenv("MT5_LOGIN", "").strip():
        kw["login"] = int(os.getenv("MT5_LOGIN").strip())
    if os.getenv("MT5_PASSWORD", "").strip():
        kw["password"] = os.getenv("MT5_PASSWORD").strip()
    if os.getenv("MT5_SERVER", "").strip():
        kw["server"] = os.getenv("MT5_SERVER").strip()
    return kw


def _alive(mt5):
    return mt5.terminal_info() is not None and mt5.account_info() is not None


def ensure(mt5_module=None):
    """Return the connected mt5 module. Only (re)initializes when terminal/account info is None.
    Call while holding `lock` (it is re-entrant, so taking it again here is safe)."""
    mt5 = mt5_module or _mt5()
    with lock:
        if _alive(mt5):
            return mt5
        last = None
        for attempt in range(len(RETRY_SLEEPS) + 1):
            try:
                mt5.shutdown()
            except Exception:
                pass
            time.sleep(SETTLE_WAIT_S)
            if mt5.initialize(**_kwargs()) and _alive(mt5):
                return mt5
            last = mt5.last_error()
            if attempt < len(RETRY_SLEEPS):
                time.sleep(RETRY_SLEEPS[attempt])
        raise RuntimeError(f"MT5 init failed after {len(RETRY_SLEEPS) + 1} tries: {last}")


def account_text(mt5_module=None):
    mt5 = mt5_module or _mt5()
    with lock:
        a = mt5.account_info()
        return f"login {a.login} @ {a.server}" if a else "no account info"
