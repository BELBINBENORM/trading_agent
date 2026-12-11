"""One interface over Groq / Cloudflare / OpenRouter chat models, two forecast models
(Clairic, Gemini Decision 1) and a deterministic stub. Never raises: errors are returned.

Chat models return the decision JSON themselves. Forecast models return numbers; CODE turns
them into the same decision JSON (long / short / close / wait), so agent.py, risk.py and the
shadow scorer treat all five agents identically.
"""
import json
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests

from config import AGENT_OPTS, CFG, Config, SYMBOL_ALIAS, SYMBOL_KEY_PREFIX


@dataclass
class LLMResult:
    text: str
    model_id: str
    latency_s: float
    error: Optional[str] = None
    raw: str = ""                           # first 300 chars of the answer
    http_body: str = ""                     # first 300 chars of an error body
    finish_reason: Optional[str] = None
    retry_after_s: Optional[float] = None   # from the Retry-After header (or the "try again in 5m52s" text)
    rl_remaining_tokens: Optional[int] = None   # x-ratelimit-remaining-tokens header when the provider sends it
    key_slot: Optional[int] = None          # which key of the pool answered (1 = primary); never the key itself
    body_full: str = ""                     # first 4000 chars of an error body, only used to classify quota errors


def _retry_after(r) -> Optional[float]:
    try:
        return float(r.headers.get("retry-after"))
    except (TypeError, ValueError, AttributeError):
        return None


def _parse_wait(text) -> Optional[float]:
    """Groq-style 'Please try again in 5m52.08s' / '1h2m3s' / '9.5s' -> seconds"""
    m = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m(?!s))?(\d+(?:\.\d+)?)s", text or "")
    if not m:
        g = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', text or "")      # Google: "retryDelay": "34s"
        return float(g.group(1)) if g else None
    h, mi, s = m.groups()
    return int(h or 0) * 3600 + int(mi or 0) * 60 + float(s)


def _rl_tokens(r) -> Optional[int]:
    try:
        return int(float(r.headers.get("x-ratelimit-remaining-tokens")))
    except (TypeError, ValueError, AttributeError):
        return None


class RateLimiter:
    """Sliding window: at most `max_per_window` HTTP requests in any `window_s` seconds (default 10 per 60 s).
    acquire() blocks only when the cap is reached, and only until the oldest request leaves the window.
    max_per_window <= 0 turns the cap off."""

    def __init__(self, max_per_window: int = 10, window_s: float = 60.0):
        self.n, self.window = int(max_per_window), float(window_s)
        self.t = deque()
        self._lock = threading.Lock()

    def acquire(self) -> float:
        """reserve one request slot; returns the seconds waited"""
        if self.n <= 0:
            return 0.0
        waited = 0.0
        while True:
            with self._lock:
                now = time.time()
                while self.t and now - self.t[0] >= self.window:
                    self.t.popleft()
                if len(self.t) < self.n:
                    self.t.append(now)
                    return waited
                w = self.window - (now - self.t[0]) + 0.01
            time.sleep(w)
            waited += w


class LLMClient:
    def complete(self, system: str, user: str, temperature: float = 0.0) -> LLMResult:
        raise NotImplementedError

    def key_status(self) -> Optional[dict]:       # clients without an API key pool (stub)
        return None


# ---------------------------------------------------------------- API-key pool
@dataclass
class ApiKey:
    value: str
    label: str                  # env var name of the key, e.g. 1_GEMINI_API_KEY (shown in logs, never the key)
    acct: str = ""              # Cloudflare account id: rotates together with the token
    cool_until: float = 0.0
    last_error: str = ""
    quiet: bool = False         # set while the primary is probed again: a failed probe prints nothing


def _env(cfg: Config, name: str) -> str:
    """per-symbol first (1_GROQ_API_KEY, then the legacy BTCUSD#_GROQ_API_KEY), then the plain one (GROQ_API_KEY)"""
    own = SYMBOL_KEY_PREFIX.get(cfg.symbol, cfg.symbol)
    return os.getenv(f"{own}_{name}") or os.getenv(f"{cfg.symbol}_{name}") or os.getenv(name, "")


def build_keys(cfg: Config, o: dict, suffix: str, acct_suffix: str = "") -> list:
    """Keys for provider (env name `suffix`) and cfg.symbol: [own key, every other symbol's key found in the environment
    (or only the ones in <SYMBOL>_BACKUP_KEY_SYMBOLS, in that order), plain key], de-duplicated. With acct_suffix (Cloudflare)
    token and account id are taken from the SAME prefix and travel as a pair. AGENTn_API_KEY = one fixed key, no pool."""
    if o.get("api_key"):
        acct = (o.get("account_id") or _env(cfg, acct_suffix)) if acct_suffix else ""
        return [ApiKey(o["api_key"], "AGENT_API_KEY", acct)] if (acct or not acct_suffix) else []
    sym = cfg.symbol
    own = SYMBOL_KEY_PREFIX.get(sym, sym)
    known = set(SYMBOL_KEY_PREFIX.values()) | set(SYMBOL_ALIAS.values())
    found = {}
    for name, val in os.environ.items():
        if name.endswith("_" + suffix) and val.strip():
            p = name[:-len(suffix) - 1]
            if p.isdigit() or "#" in p or p in known:          # only symbol prefixes: no AZURE_OPENAI_API_KEY leaking in
                found[p.casefold()] = (p, val.strip())         # Windows upper-cases env names (GOLD24-7.i# -> GOLD24-7.I#): match case-insensitively
    order = [own, sym]
    bk = os.getenv(f"{own}_BACKUP_KEY_SYMBOLS") or os.getenv(f"{sym}_BACKUP_KEY_SYMBOLS", "")
    if bk.strip():                                             # optional: orders / limits the backups
        others = [q for x in bk.split(",") if x.strip() for q in (SYMBOL_KEY_PREFIX.get(x.strip(), x.strip()), x.strip())]
    else:
        ofold = {x.casefold() for x in order}
        others = sorted((v[0] for k, v in found.items() if k not in ofold), key=lambda p: (len(p), p))
    out, seen = [], set()
    skip = {x.strip() for x in os.getenv("KEY_IGNORE", "").split(",") if x.strip()}      # e.g. KEY_IGNORE=GEMINI_API_KEY: leave that key out of every pool
    for p in order + others + [""]:
        if p:
            hit = found.get(p.casefold())
            v, p = (hit[1], hit[0]) if hit else (None, p)
        else:
            v = os.getenv(suffix, "").strip()
        if not v or (f"{p}_{suffix}" if p else suffix) in skip:
            continue
        acct = ""
        if acct_suffix:
            acct = ((os.getenv(f"{p}_{acct_suffix}") if p else os.getenv(acct_suffix)) or "").strip()
            if not acct:
                continue
        if (v, acct) not in seen:
            seen.add((v, acct))
            out.append(ApiKey(v, f"{p}_{suffix}" if p else suffix, acct))
    return out


class KeyPool:
    """Ordered API keys of one provider, shared in this process (one pool per provider + key set), so when one agent finds
    a key dead the others skip it. A cooling key is not used until `cool_until`; the primary (slot 1) is probed again
    every cfg.key_primary_retry_s. Per-key state: cool_until, last_error."""
    _shared, _shared_lock = {}, threading.Lock()

    @classmethod
    def shared(cls, provider: str, keys: list, cfg: Config = CFG):
        sig = (provider, tuple((k.value, k.acct) for k in keys))
        with cls._shared_lock:
            if sig not in cls._shared:
                cls._shared[sig] = cls(keys, cfg)
                print(f"[keys] {provider}: {len(keys)} key(s) in the pool: " + (", ".join(k.label for k in keys) or "none"), flush=True)
            return cls._shared[sig]

    def __init__(self, keys: list, cfg: Config = CFG):
        self.keys, self.cfg, self.last_probe = list(keys), cfg, 0.0
        self._lock = threading.Lock()

    def next_reset(self, now: float) -> float:
        d = datetime.fromtimestamp(now, timezone.utc)
        r = d.replace(hour=self.cfg.key_reset_hour_utc, minute=0, second=0, microsecond=0)
        return (r if r > d else r + timedelta(days=1)).timestamp()

    def pick(self, now: float, skip=()) -> Optional[int]:
        """index of the first key that is not cooling, else None"""
        with self._lock:
            k0 = self.keys[0] if self.keys else None
            if k0 and 0 not in skip and k0.cool_until > now and now - self.last_probe >= self.cfg.key_primary_retry_s:
                self.last_probe, k0.cool_until, k0.quiet = now, 0.0, True      # time to try the primary again
            for i, k in enumerate(self.keys):
                if i not in skip and k.cool_until <= now:
                    return i
            return None

    def cool(self, i: int, now: float, until: float, reason: str) -> bool:
        """put key i to sleep; True when it was awake and not a failed probe (= worth one printed line)"""
        with self._lock:
            k = self.keys[i]
            fresh = k.cool_until <= now and not k.quiet
            k.cool_until, k.last_error = until, reason
            if i == 0:
                self.last_probe = now
            return fresh

    def ok(self, i: int):
        k = self.keys[i]
        k.last_error, k.quiet = "", False

    def ready_in(self, now: float) -> float:
        return max(1.0, min((k.cool_until for k in self.keys), default=now) - now)

    def status(self, now: float) -> dict:
        return {"n": len(self.keys), "cooling": sum(1 for k in self.keys if k.cool_until > now),
                "keys": [{"label": k.label, "cooling_s": max(0, int(k.cool_until - now)), "last_error": k.last_error}
                         for k in self.keys]}

    def redact(self, text: str) -> str:
        for k in self.keys:
            for v in (k.value, k.acct):
                if v and len(v) > 5 and v in (text or ""):
                    text = text.replace(v, "***")
        return text


def _classify(res: "LLMResult", cfg: Config, pool: KeyPool, now: float):
    """-> (kind, cooling seconds). kind: 'auth' (401/403), 'quota' (daily / quota 429), 'minute' (short 429), or None"""
    if res.error in ("http_401", "http_403"):
        return "auth", cfg.key_auth_cool_s
    if res.error == "http_503":
        return "busy", cfg.key_busy_cool_s
    if res.error != "http_429":
        return None, 0.0
    ra = res.retry_after_s
    if ra is not None and ra < cfg.key_short_retry_after_s:
        return "minute", float(ra)
    if re.search(cfg.key_rotate_regex, res.body_full or res.http_body or "", re.I):
        if ra and ra > cfg.key_long_retry_after_s:
            return "quota", float(ra)
        return "quota", pool.next_reset(now) - now
    return None, 0.0


class PooledMixin:
    """pool + calls/failures of the last hour for one client; pooled_call() does the rotation"""

    def _init_pool(self, provider: str, keys: list):
        self.pool = KeyPool.shared(provider, keys, CFG)
        self.stats, self._slot = deque(), 1

    def key_status(self) -> dict:
        now = time.time()
        while self.stats and now - self.stats[0][0] > CFG.key_stats_window_s:
            self.stats.popleft()
        return dict(self.pool.status(now), slot=self._slot, calls_hour=len(self.stats),
                    fails_hour=sum(1 for _, ok in self.stats if not ok))

    def pooled_call(self, once) -> "LLMResult":
        """once(ApiKey) -> LLMResult (ONE http attempt, counted by the limiter). On quota / dead key the next key is used
        at once for the same call (one extra attempt); a short per-minute 429 uses an idle spare key if there is one."""
        pool, cfg, mid, now = self.pool, CFG, self.cfg.model_id, time.time()
        i = pool.pick(now)
        if i is None:
            return LLMResult("", mid, 0.0, error="all_keys_exhausted", retry_after_s=pool.ready_in(now))
        res = self._attempt(once, i)
        kind, secs = _classify(res, cfg, pool, now)
        if kind:
            fresh = pool.cool(i, now, now + secs, f"{res.error} ({kind})")
            j = pool.pick(now)
            if j is None:
                if kind not in ("minute", "busy"):
                    res = LLMResult("", mid, res.latency_s, error="all_keys_exhausted", retry_after_s=pool.ready_in(now))
            else:
                if fresh and kind not in ("minute", "busy"):
                    why = "rejected (" + res.error + ")" if kind == "auth" else "quota used up"
                    print(f"[{self.cfg.symbol}/{mid}] key {i + 1} {why} -> using key {j + 1} ({pool.keys[j].label})", flush=True)
                elif fresh and kind == "busy":
                    print(f"[{self.cfg.symbol}/{mid}] key {i + 1} got 503 -> trying key {j + 1} ({pool.keys[j].label})", flush=True)
                res, i = self._attempt(once, j), j
                kind2, secs2 = _classify(res, cfg, pool, time.time())
                if kind2 in ("auth", "quota"):               # the spare is dead too: it sleeps, no third attempt
                    pool.cool(i, time.time(), time.time() + secs2, f"{res.error} ({kind2})")
        if not res.error:
            pool.ok(i)
        res.key_slot, self._slot = i + 1, i + 1
        res.http_body, res.raw, res.body_full = pool.redact(res.http_body), pool.redact(res.raw), ""
        return res

    def _attempt(self, once, i: int) -> "LLMResult":
        res = once(self.pool.keys[i])
        self.stats.append((time.time(), not res.error))
        return res


# ---------------------------------------------------------------- stub
class StubClient(LLMClient):
    """Deterministic fake: fades stretches >= 20 bps, else waits. Lets the pipeline run offline."""

    def __init__(self, model_id="stub-v1"):
        self.model_id = model_id

    def complete(self, system: str, user: str, temperature: float = 0.0) -> LLMResult:
        t0 = time.time()
        try:
            facts = json.loads(user.split("FACTS_JSON:")[1].split("\nOPEN_POSITIONS")[0])
            opens = json.loads(user.split("OPEN_POSITIONS:")[1].split("\nWAKE_CONDITIONS_YOU_SET")[0])
            px, dev = facts["price"], facts["stretch_bps_ema100"]
            if "USER_REQUEST:" in user:      # the user pressed Stop: close everything, cooling time 10 minutes
                text = json.dumps({"trades": [{"position_id": p["id"], "action": "close", "thesis": "user stop"} for p in opens],
                                   "new_trade": {"action": "none"}, "wake_when": [], "next_check_min": 0, "cooldown_min": 10})
                return LLMResult(text, self.model_id, time.time() - t0)
            out = {"trades": [{"position_id": p["id"], "action": "hold", "thesis": "plan unchanged"} for p in opens],
                   "new_trade": {"action": "none"}, "next_check_min": 30,
                   "wake_when": [{"type": "price_above", "value": px * 1.002, "why": "breakout up"},
                                 {"type": "price_below", "value": px * 0.998, "why": "breakout down"}]}
            if abs(dev) >= 20 and not facts["has_open_positions_full"]:
                act = "short" if dev > 0 else "long"
                sgn = 1 if act == "long" else -1
                out["new_trade"] = {"action": act, "confidence": 0.55, "expected_minutes": 40,
                                    "target_price": px * (1 + sgn * 0.0012), "invalidation_price": px * (1 - sgn * 0.003),
                                    "thesis": f"Price {dev:.0f} bps from EMA100; fade stretch."}
            text = json.dumps(out)
        except Exception:  # pragma: no cover
            text = "not json"
        return LLMResult(text, self.model_id, time.time() - t0)


def _opts(cfg: Config) -> dict:
    """AGENTn_ options from .env for this agent (api_key, base_url, account_id, min_gap_s, extra)."""
    return AGENT_OPTS.get(cfg.agent_name, {})


# ---------------------------------------------------------------- chat models
# optional per-model parameters; if the API answers 400 that ONE retry is sent without them (they are never dropped for good)
EXTRA_PARAMS = {
    "openai/gpt-oss-120b": {"reasoning_effort": "low", "response_format": {"type": "json_object"}},
    "openai/gpt-oss-20b": {"reasoning_effort": "low", "response_format": {"type": "json_object"}},
    # Groq: gpt-oss reasoning is hidden so the content is never empty (added in __init__ for provider groq)
    "qwen/qwen3.8-27b": {"reasoning_effort": "none", "response_format": {"type": "json_object"}},
    "@cf/zai-org/glm-4.7-flash": {"chat_template_kwargs": {"enable_thinking": False}},
}
# No fixed gap between requests any more: the only limit is cfg.max_requests_per_min (RateLimiter, 10 per minute).
# AGENTn_MIN_GAP_S in .env still works if you ever want a gap for one agent; the default is none.
MIN_GAP_S = {}


class OpenAICompatClient(PooledMixin, LLMClient):
    """Groq, Cloudflare, OpenRouter, OpenAI and any 'custom' OpenAI-compatible endpoint.
    Per agent (.env AGENTn_API_KEY / AGENTn_BASE_URL / AGENTn_MIN_GAP_S / AGENTn_EXTRA_JSON) you can
    switch to a paid key or another endpoint without touching code."""
    URLS = {
        "groq": "https://api.groq.com/openai/v1/chat/completions",
        "openrouter": "https://openrouter.ai/api/v1/chat/completions",
        "openai": "https://api.openai.com/v1/chat/completions",
        "cloudflare": "https://api.cloudflare.com/client/v4/accounts/{acct}/ai/v1/chat/completions",
        "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",   # Google AI Studio chat models
        "custom": "",
    }
    KEYS = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY", "openai": "OPENAI_API_KEY",
            "cloudflare": "CLOUDFLARE_API_TOKEN", "custom": "CUSTOM_API_KEY", "gemini": "GEMINI_API_KEY"}

    def __init__(self, cfg: Config):
        self.cfg = cfg
        o = _opts(cfg)
        self.url_tpl = o.get("base_url") or self.URLS[cfg.provider]
        keys = build_keys(cfg, o, self.KEYS[cfg.provider], "CLOUDFLARE_ACCOUNT_ID" if cfg.provider == "cloudflare" else "")
        if not keys and "generativelanguage.googleapis.com" in self.url_tpl:
            keys = build_keys(cfg, o, "GEMINI_API_KEY")       # Google AI Studio models: same keys as the gemini agent
        self._init_pool(cfg.provider, keys if self.url_tpl else [])      # no url -> reported as missing_api_key
        self.key = keys[0].value if keys and self.url_tpl else ""
        self.min_gap = o.get("min_gap_s")
        self.limiter = RateLimiter(cfg.max_requests_per_min)
        self.extra = dict(o["extra"] if "extra" in o else EXTRA_PARAMS.get(cfg.model_id, {}))
        if cfg.provider == "groq" and "gpt-oss" in cfg.model_id and "extra" not in o:
            self.extra["include_reasoning"] = False          # hidden reasoning: content is never empty
        # AGENTn_MAX_TOKENS; default 3000 for gpt-oss (reasoning tokens count), else 1500
        self_default = 3000 if "gpt-oss" in cfg.model_id else 900 if (cfg.provider == "groq" and "qwen" in cfg.model_id) else 1500   # qwen on Groq: OTPM limit 1000
        self.max_tokens = int(o.get("max_tokens") or self_default)
        self.timeout = float(o.get("timeout_s") or cfg.llm_timeout_s)
        self._last = 0.0

    def complete(self, system: str, user: str, temperature: float = 0.0) -> LLMResult:
        if not self.pool.keys:
            return LLMResult("", self.cfg.model_id, 0.0, error="missing_api_key")
        return self.pooled_call(lambda k: self._complete_once(system, user, temperature, k))

    def _post(self, payload, key):
        self.limiter.acquire()               # every HTTP request (retries and the 400 fallbacks too) counts toward the 10/min cap
        return requests.post(self.url_tpl.format(acct=key.acct), headers={"Authorization": f"Bearer {key.value}"},
                             json=payload, timeout=self.timeout)

    def _complete_once(self, system: str, user: str, temperature: float, key: ApiKey) -> LLMResult:
        """ONE attempt. Retries (different prompt, backoff, Retry-After) are decided by the runner, never here."""
        mid = self.cfg.model_id
        min_gap = self.min_gap or 0.0         # no default gap; only the 10 requests/min cap
        wait = self._last + min_gap - time.time()
        if wait > 0:
            time.sleep(wait)
        t0 = time.time()
        base = {"model": mid, "temperature": temperature, "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        r = None
        self._last = time.time()
        try:
            r = self._post({**base, **self.extra}, key)
            if r.status_code == 400 and self.extra:         # optional params rejected: retry once WITHOUT them, only now
                self._last = time.time()
                r = self._post(base, key)
            if (r.status_code == 400 and self.cfg.provider == "gemini"
                    and re.search(r"instruction|system|developer", r.text or "", re.I)):
                # some Gemma models on Google AI Studio reject a system message: ONE retry with it folded into the user message
                self._last = time.time()
                r = self._post({**base, "messages": [{"role": "user", "content": f"{system}\n\n{user}"}]}, key)
            def _answer(r):
                j = r.json()
                j = j.get("result", j)
                ch = j["choices"][0]
                txt = ch["message"].get("content") or ""
                txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S)
                return txt, ch.get("finish_reason")

            if r.status_code == 200:
                txt, fin = _answer(r)
                if not txt.strip() and "response_format" in self.extra:      # empty answer: ONE retry without JSON mode
                    self._last = time.time()
                    r = self._post({**base, **{k: v for k, v in self.extra.items() if k != "response_format"}}, key)
                    if r.status_code == 200:
                        txt, fin = _answer(r)
                err = None if txt.strip() else ("truncated_length" if fin == "length" else "empty_content")
                return LLMResult(txt, mid, time.time() - t0, error=err, raw=txt[:300], finish_reason=fin,
                                 http_body="" if err is None else (r.text or "")[:300], rl_remaining_tokens=_rl_tokens(r))
            return LLMResult("", mid, time.time() - t0, error=f"http_{r.status_code}",
                             http_body=(r.text or "")[:300], retry_after_s=_retry_after(r) or _parse_wait(r.text),
                             rl_remaining_tokens=_rl_tokens(r), body_full=(r.text or "")[:4000])
        except Exception as e:
            body = (r.text if r is not None else str(e)) or ""
            return LLMResult("", mid, time.time() - t0, error=f"exc_{type(e).__name__}", http_body=body[:300])


class AnthropicClient(PooledMixin, LLMClient):
    """Claude models through the Anthropic Messages API (.env: provider=anthropic, ANTHROPIC_API_KEY)."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        o = _opts(cfg)
        self.url = o.get("base_url") or "https://api.anthropic.com/v1/messages"
        self._init_pool("anthropic", build_keys(cfg, o, "ANTHROPIC_API_KEY"))
        self.min_gap = o.get("min_gap_s", 0.0)
        self.limiter = RateLimiter(cfg.max_requests_per_min)
        self._last = 0.0

    def complete(self, system: str, user: str, temperature: float = 0.0) -> LLMResult:
        if not self.pool.keys:
            return LLMResult("", self.cfg.model_id, 0.0, error="missing_api_key")
        return self.pooled_call(lambda k: self._once(system, user, temperature, k))

    def _once(self, system: str, user: str, temperature: float, key: ApiKey) -> LLMResult:
        mid = self.cfg.model_id
        wait = self._last + self.min_gap - time.time()
        if wait > 0:
            time.sleep(wait)
        self.limiter.acquire()
        t0 = time.time()
        r = None
        self._last = time.time()
        try:
            r = requests.post(self.url, timeout=self.cfg.llm_timeout_s,
                              headers={"x-api-key": key.value, "anthropic-version": "2023-06-01"},
                              json={"model": mid, "max_tokens": 1000, "temperature": temperature,
                                    "system": system, "messages": [{"role": "user", "content": user}]})
            if r.status_code == 200:
                j = r.json()
                txt = "".join(b.get("text", "") for b in j.get("content", []) if b.get("type") == "text")
                return LLMResult(txt, mid, time.time() - t0, error=None if txt.strip() else "empty_content",
                                 raw=txt[:300], finish_reason=j.get("stop_reason"))
            return LLMResult("", mid, time.time() - t0, error=f"http_{r.status_code}",
                             http_body=(r.text or "")[:300], retry_after_s=_retry_after(r) or _parse_wait(r.text),
                             body_full=(r.text or "")[:4000])
        except Exception as e:
            return LLMResult("", mid, time.time() - t0, error=f"exc_{type(e).__name__}",
                             http_body=((r.text if r is not None else str(e)) or "")[:300])


# ---------------------------------------------------------------- forecast models
def _cdf(points, x):
    """points: increasing [(value, cumulative prob)]; linear interpolation."""
    if x <= points[0][0]:
        return 0.0
    for (x0, c0), (x1, c1) in zip(points, points[1:]):
        if x <= x1:
            return c1 if x1 == x0 else c0 + (c1 - c0) * (x - x0) / (x1 - x0)
    return 1.0


def forecast_to_decision(fc: dict, facts: dict, open_positions: list, cfg: Config, name: str) -> dict:
    """fc = {p_up, p_down, exp_bps}. Code-only rule (same thresholds as the 60m plan):
    long/short when p >= fc_min_prob and |expected move| >= fc_min_move_bps; an open position
    whose side is opposed by such a signal is closed; otherwise wait."""
    px = float(facts["price"])
    p_up, p_down, exp = fc["p_up"], fc["p_down"], fc["exp_bps"]
    side = None
    if p_up >= cfg.fc_min_prob and exp >= cfg.fc_min_move_bps:
        side = "long"
    elif p_down >= cfg.fc_min_prob and exp <= -cfg.fc_min_move_bps:
        side = "short"
    thesis = f"{name}: p_up {p_up:.2f}, p_down {p_down:.2f}, expected {exp:+.0f} bps over 60m."
    conf = round(max(p_up, p_down), 3)
    if side:
        for p in open_positions:                       # signal flipped against an open position
            if p["side"] != side:
                return {"action": "close", "position_id": p["id"], "confidence": conf,
                        "horizon_min": cfg.fc_horizon_min, "thesis": thesis + " Signal flipped.",
                        "invalidation_price": 0.0}
        if not facts.get("has_open_positions_full"):
            sgn = 1 if side == "long" else -1
            return {"action": side, "confidence": conf, "horizon_min": cfg.fc_horizon_min,
                    "expected_minutes": cfg.fc_horizon_min, "next_check_min": 30,
                    "target_price": px * (1 + exp / 1e4),            # the model's own expected 60-minute move
                    "thesis": thesis, "invalidation_price": px * (1 - sgn * cfg.fc_stop_bps / 1e4)}
    return {"action": "wait", "confidence": conf, "horizon_min": cfg.fc_horizon_min, "next_check_min": 20,
            "thesis": thesis + " No trade.", "invalidation_price": 0.0}


class ForecastClient(PooledMixin, LLMClient):
    """Base for models that output a 60-minute forecast instead of a decision."""
    NAME = "forecast"
    PROVIDER, KEY_SUFFIX, ACCT_SUFFIX = "", "", ""
    MIN_GAP = 0.0                      # no fixed gap; only the 10 requests/min cap

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.limiter = RateLimiter(cfg.max_requests_per_min)
        self._last = 0.0
        self._init_pool(self.PROVIDER, build_keys(cfg, _opts(cfg), self.KEY_SUFFIX, self.ACCT_SUFFIX))

    def keys_ok(self) -> bool:
        return bool(self.pool.keys)

    def forecast(self, facts: dict, summary: str, key: ApiKey) -> dict:
        raise NotImplementedError

    def complete(self, system: str, user: str, temperature: float = 0.0) -> LLMResult:   # temperature unused
        mid = self.cfg.model_id
        if not self.keys_ok():
            return LLMResult("", mid, 0.0, error="missing_api_key")
        try:
            summary = user.split("SUMMARY:")[1].split("\nCANDLES_1M")[0].strip()
            facts = json.loads(user.split("FACTS_JSON:")[1].split("\nOPEN_POSITIONS")[0])
            opens = json.loads(user.split("OPEN_POSITIONS:")[1].split("\nWAKE_CONDITIONS_YOU_SET")[0])
        except Exception:
            return LLMResult("", mid, 0.0, error="prompt_parse_failed")
        return self.pooled_call(lambda k: self._once(k, facts, summary, opens))

    def _once(self, key: ApiKey, facts: dict, summary: str, opens: list) -> LLMResult:
        mid = self.cfg.model_id
        wait = self._last + self.MIN_GAP - time.time()
        if wait > 0:
            time.sleep(wait)
        self.limiter.acquire()
        t0 = time.time()
        self._last = time.time()
        try:
            fc = self.forecast(facts, summary, key)
            out = forecast_to_decision(fc, facts, opens, self.cfg, self.NAME)
            txt = json.dumps(out)
            return LLMResult(txt, mid, time.time() - t0, raw=txt[:300])
        except requests.HTTPError as e:
            return LLMResult("", mid, time.time() - t0, error=f"http_{e.response.status_code}",
                             http_body=(e.response.text or "")[:300], body_full=(e.response.text or "")[:4000],
                             retry_after_s=_retry_after(e.response) or _parse_wait(e.response.text))
        except Exception as e:
            return LLMResult("", mid, time.time() - t0, error=f"exc_{type(e).__name__}", http_body=str(e)[:300])


def _state_text(facts, summary):
    return f"{summary}\nFACTS_JSON:{json.dumps(facts)}"


class ClairicClient(ForecastClient):
    NAME = "clairic"
    BOUND = 300
    STEPS, STEP_MIN = 12, 5
    PROVIDER, KEY_SUFFIX, ACCT_SUFFIX = "cloudflare", "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"   # same pool as the cloudflare chat agent

    def forecast(self, facts, summary, key):
        b = self.BOUND
        payload = {"model": self.cfg.model_id.split("/")[-1], "state": _state_text(facts, summary), "fields": {"path": {
            "type": "forecast", "horizon": self.STEPS, "interval": "step", "min": -b, "max": b, "unit": "bps",
            "instructions": f"BTCUSD price change in basis points from the current price at the end of each of the "
                            f"next {self.STEPS} steps of {self.STEP_MIN} minutes. Step 1 is {self.STEP_MIN} minutes "
                            f"ahead, the last step is {self.STEPS * self.STEP_MIN} minutes ahead."}}}
        url = f"https://api.cloudflare.com/client/v4/accounts/{key.acct}/ai/run/{self.cfg.model_id}"
        r = requests.post(url, headers={"Authorization": f"Bearer {key.value}"},
                          json=payload, timeout=self.cfg.llm_timeout_s)
        r.raise_for_status()
        j = r.json()
        j = j.get("result", j)
        last = j["answers"]["path"]["steps"][-1]
        q10, q50, q90 = sorted((float(last["p10"]), float(last["median"]), float(last["p90"])))
        exp = float(last["mean"]) if last.get("mean") is not None else q50
        pts = [(-b, 0.0), (q10, 0.1), (q50, 0.5), (q90, 0.9), (b, 1.0)]
        f = self.cfg.fc_flat_bps
        down, up = _cdf(pts, -f), 1 - _cdf(pts, f)
        return {"p_up": up, "p_down": down, "exp_bps": exp}


class GeminiClient(ForecastClient):
    """Gemini Decision 1 picks probabilities over move buckets for the 60-minute point only."""
    NAME = "gemini-decision-1"
    URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
    PROVIDER, KEY_SUFFIX = "gemini", "GEMINI_API_KEY"

    def _buckets(self):
        f = self.cfg.fc_flat_bps
        # name: (representative bps, description)
        return {"d4": (-80, "down more than 60 bps"), "d3": (-43, "down 30 to 60 bps"),
                "d2": (-21, "down 15 to 30 bps"), "d1": (-9, f"down {f:g} to 15 bps"),
                "flat": (0, f"within {f:g} bps of the current price"), "u1": (9, f"up {f:g} to 15 bps"),
                "u2": (21, "up 15 to 30 bps"), "u3": (43, "up 30 to 60 bps"), "u4": (80, "up more than 60 bps")}

    def forecast(self, facts, summary, key):
        bk = self._buckets()
        payload = {"model": self.cfg.model_id, "input": _state_text(facts, summary), "questions": {"m60": {
            "type": "choice", "criteria": {k: v[1] for k, v in bk.items()},
            "instructions": "Where will BTCUSD be 60 minutes from now, compared with the current price?"}}}
        r = requests.post(self.URL, headers={"x-goog-api-key": key.value},
                          json=payload, timeout=self.cfg.llm_timeout_s)
        r.raise_for_status()
        p = r.json()["answers"]["m60"]["probabilities"]
        d = {k: float(p.get(k, 0.0)) for k in bk}
        s = sum(d.values())
        if not 0.9 <= s <= 1.1:
            raise ValueError("bucket probabilities do not sum to 1")
        d = {k: v / s for k, v in d.items()}
        return {"p_up": sum(d[k] for k in ("u1", "u2", "u3", "u4")),
                "p_down": sum(d[k] for k in ("d1", "d2", "d3", "d4")),
                "exp_bps": sum(d[k] * bk[k][0] for k in bk)}


class FallbackClient(LLMClient):
    """Primary model; when it is rate-limited / overloaded / timing out, ONE call goes to the fallback model
    (AGENTn_FALLBACK_PROVIDER / _MODEL). The result carries the model_id that really answered."""
    SWITCH = ("http_429", "http_503", "http_500", "http_502", "http_504", "exc_ReadTimeout", "exc_ConnectTimeout", "empty_content", "all_keys_exhausted")

    def __init__(self, primary: LLMClient, fallback: LLMClient):
        self.primary, self.fallback, self.cfg = primary, fallback, getattr(primary, "cfg", None)

    def key_status(self):
        return self.primary.key_status()

    def complete(self, system: str, user: str, temperature: float = 0.0) -> LLMResult:
        res = self.primary.complete(system, user, temperature)
        if res.error in self.SWITCH:
            res2 = self.fallback.complete(system, user, temperature)
            if not res2.error:
                return res2
        return res


def make_client(cfg: Config = CFG) -> LLMClient:
    primary = _make_one(cfg)
    o = _opts(cfg)
    if o.get("fallback_provider") and o.get("fallback_model") and cfg.provider != "stub":
        from dataclasses import replace as _rep
        fb = _rep(cfg, provider=o["fallback_provider"], model_id=o["fallback_model"], agent_name="")   # own keys, no primary options
        return FallbackClient(primary, _make_one(fb))
    return primary


def _make_one(cfg: Config) -> LLMClient:
    if cfg.provider == "stub":
        return StubClient(cfg.model_id)
    if cfg.provider == "gemini" and cfg.model_id.startswith("gemini-decision"):
        return GeminiClient(cfg)               # forecast model (Decisions API)
    if cfg.provider in OpenAICompatClient.URLS:   # includes provider=gemini for Google AI Studio chat models (gemma, gemini-*-flash-lite)
        return OpenAICompatClient(cfg)
    if cfg.provider == "anthropic":
        return AnthropicClient(cfg)
    if cfg.provider == "clairic":
        return ClairicClient(cfg)
    raise ValueError(f"unknown provider {cfg.provider}")
