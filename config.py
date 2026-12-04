"""All thresholds, limits and provider settings. Nothing trades from here: Phase 1 is shadow only."""
import os
from dataclasses import dataclass, field
from dotenv import load_dotenv
load_dotenv()

PROMPT_VERSION = "p1.0"


@dataclass(frozen=True)
class Config:
    # --- mode ---
    shadow_only: bool = True               # executor.py does not exist until Phase 4
    symbol: str = "BTCUSD#"

    # --- LLM provider (provider-agnostic; pin ONE model id, never a router) ---
    provider: str = os.getenv("LLM_PROVIDER", "stub")   # stub | groq | openrouter
    model_id: str = os.getenv("LLM_MODEL", "stub-v1")
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 1               # failed requests count against free limits
    openrouter_rpm: int = 20

    # --- multi-agent: each agent = one model, its own book, journal, daily-loss file, magic number ---
    # (name, provider, model_id). providers: groq | cloudflare (chat), clairic | gemini (forecast models)
    agents: tuple = (
        ("gpt-oss-120b",      "groq",       "openai/gpt-oss-120b"),
        ("qwen3.8-27b",       "groq",       "qwen/qwen3.8-27b"),
        ("glm-4.7-flash",     "cloudflare", "@cf/zai-org/glm-4.7-flash"),
        ("clairic",           "clairic",    "@cf/cloudflare/clairic"),
        ("gemini-decision-1", "gemini",     "gemini-decision-1"),
    )
    # forecast models (clairic, gemini) are turned into long/short/wait by CODE with these thresholds
    fc_min_prob: float = 0.58              # p_up (long) or p_down (short) at least this
    fc_min_move_bps: float = 6.0           # expected 60-min move at least ~2x the 2.9 bps cost
    fc_stop_bps: float = 40.0              # stop distance for forecast-model entries (risk gate still clamps 20-60)
    fc_flat_bps: float = 5.0               # |move| below this counts as "flat" when reading distributions
    fc_horizon_min: int = 60

    # --- costs (plan: 2.9 bps round trip until live-account check) ---
    spread_bps_default: float = 2.44
    slippage_bps: float = 0.5              # ROUND-TRIP total (half per leg); spread 2.44 + 0.5 ~ 2.9 bps
    round_trip_cost_bps: float = 2.9

    # --- filters ---
    max_spread_bps: float = 4.0
    news_windows_utc: tuple = ()           # ((start_iso, end_iso), ...) high-impact windows
    allow_news_entries: bool = False

    # --- triggers ---
    ema_len: int = 100
    stretch_bps: float = 20.0
    vol_spike_pctile: float = 90.0
    vol_squeeze_pctile: float = 10.0
    level_touch_bps: float = 5.0
    session_opens_utc: tuple = ("00:00", "07:00", "13:30")  # Asia, London, NY (approx)
    trigger_cooldown_min: int = 15         # min gap between agent calls
    max_triggers_per_day: int = 40         # call budget

    # --- risk gate ---
    min_stop_bps: float = 20.0
    max_stop_bps: float = 60.0
    max_open_positions: int = 3
    max_hold_min: int = 120
    min_horizon_min: int = 15
    daily_loss_limit_bps: float = 150.0     # sum of stops must stay under this
    cooldown_after_losses: int = 3
    cooldown_minutes: int = 60
    size_lots: float = 0.01
    size_hard_cap_lots: float = 0.05
    hedge_enabled: bool = False             # allow long+short open together (run_shadow.py --hedge)

    # --- shadow-only A/B: the SAME agent decisions replayed with fixed wider stops (report only) ---
    variant_stops_bps: tuple = (40.0, 60.0)

    # --- demo execution (executor.py; DEMO accounts only; run_shadow.py --execute-demo) ---
    magic: int = 26120201                   # tags this bot's orders; only these are ever touched
    deviation_points: int = 100             # max slippage accepted on market orders

    # --- paths ---
    state_dir: str = "state"
    log_dir: str = "logs"
    report_dir: str = "reports"

    # --- shadow ---
    shadow_seed: int = 7
    server_utc_offset_hours: int = 2        # XM MT5 server time; verify (DST shifts it). Reuse notebook value.


CFG = Config()
