"""One interface over Groq / OpenRouter / a deterministic stub. Never raises: errors are returned."""
import json
import os
import time
from dataclasses import dataclass
from typing import Optional

import requests

from config import CFG, Config


@dataclass
class LLMResult:
    text: str
    model_id: str
    latency_s: float
    error: Optional[str] = None


class LLMClient:
    def complete(self, system: str, user: str) -> LLMResult:
        raise NotImplementedError


class StubClient(LLMClient):
    """Deterministic fake: fades stretches >= 20 bps, else waits. Lets the pipeline run offline."""

    def __init__(self, model_id="stub-v1"):
        self.model_id = model_id

    def complete(self, system: str, user: str) -> LLMResult:
        t0 = time.time()
        try:
            facts = json.loads(user.split("FACTS_JSON:")[1].split("\nOPEN_POSITIONS")[0])
            dev = facts["stretch_bps_ema100"]
            if abs(dev) >= 20 and not facts["has_open_positions_full"]:
                act = "short" if dev > 0 else "long"
                inv = facts["price"] * (1 + (0.003 if act == "short" else -0.003))
                out = {"action": act, "confidence": 0.55, "horizon_min": 60,
                       "thesis": f"Price {dev:.0f} bps from EMA100; fade stretch.",
                       "invalidation_price": inv}
            else:
                out = {"action": "wait", "confidence": 0.5, "horizon_min": 30,
                       "thesis": "No clear edge.", "invalidation_price": 0.0}
            text = json.dumps(out)
        except Exception as e:  # pragma: no cover
            text = "not json"
        return LLMResult(text, self.model_id, time.time() - t0)


class OpenAICompatClient(LLMClient):
    """Groq and OpenRouter both speak the OpenAI chat-completions protocol."""
    URLS = {
        "groq": "https://api.groq.com/openai/v1/chat/completions",
        "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    }
    KEYS = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.url = self.URLS[cfg.provider]
        self.key = os.getenv(self.KEYS[cfg.provider], "")
        self._last = 0.0

    def complete(self, system: str, user: str) -> LLMResult:
        if not self.key:
            return LLMResult("", self.cfg.model_id, 0.0, error="missing_api_key")
        # throttle: minimum gap between calls (Groq free tier has an 8K tokens/min cap)
        min_gap = 60.0 / self.cfg.openrouter_rpm if self.cfg.provider == "openrouter" else 15.0
        wait = self._last + min_gap - time.time()
        if wait > 0:
            time.sleep(wait)
        t0 = time.time()
        err = None
        for attempt in range(self.cfg.llm_max_retries + 1):
            self._last = time.time()
            try:
                r = requests.post(
                    self.url,
                    headers={"Authorization": f"Bearer {self.key}"},
                    json={"model": self.cfg.model_id, "temperature": 0,
                          "messages": [{"role": "system", "content": system},
                                       {"role": "user", "content": user}]},
                    timeout=self.cfg.llm_timeout_s)
                if r.status_code == 200:
                    txt = r.json()["choices"][0]["message"]["content"]
                    return LLMResult(txt, self.cfg.model_id, time.time() - t0)
                err = f"http_{r.status_code}"
                if r.status_code == 429 and attempt < self.cfg.llm_max_retries:
                    time.sleep(min(float(r.headers.get("retry-after", 20)), 60))
            except Exception as e:
                err = f"exc_{type(e).__name__}"
        return LLMResult("", self.cfg.model_id, time.time() - t0, error=err)


def make_client(cfg: Config = CFG) -> LLMClient:
    if cfg.provider == "stub":
        return StubClient(cfg.model_id)
    if cfg.provider in OpenAICompatClient.URLS:
        return OpenAICompatClient(cfg)
    raise ValueError(f"unknown provider {cfg.provider}")
