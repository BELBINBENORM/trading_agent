"""Per-agent LLM health: backoff on failed calls, DEGRADED state, key/credit pause. One failed CALL = one failure
(a call's own immediate retries do not count extra). Reset on the first valid answer."""
import pandas as pd

HARD = ("http_401", "http_402", "http_403", "missing_api_key")


class Health:
    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.fails, self.last_error, self.next_ok = 0, None, None
        self.degraded, self.paused = False, None

    def can_call(self, ts) -> bool:
        return self.next_ok is None or ts >= self.next_ok

    def ok(self):
        self.reset()

    def fail(self, ts, error, retry_after_s=None) -> float:
        """register one failed call; returns the wait in seconds before the next call (also stored as next_ok)"""
        c = self.cfg
        self.fails += 1
        self.last_error = str(error)
        probe = c.probe_min * 60.0
        if str(error).startswith(HARD):
            self.paused = f"key / credit problem: {error}"
            delay = probe
        else:
            steps = c.backoff_min
            delay = steps[min(self.fails, len(steps)) - 1] * 60.0
            if str(error) == "http_429" and retry_after_s:
                delay = min(float(retry_after_s), c.max_retry_after_s)      # wait what the server asked, not the next bar
        if self.fails >= c.degraded_after:
            self.degraded = True
            delay = max(delay, probe)
        self.next_ok = ts + pd.Timedelta(seconds=delay)
        return delay

    def snapshot(self):
        return {"fails": self.fails, "last_error": self.last_error, "degraded": self.degraded, "paused": self.paused,
                "next_ok": None if self.next_ok is None else int(self.next_ok.value // 10 ** 9)}
