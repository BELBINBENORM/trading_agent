"""All thresholds, limits and provider settings. Nothing trades from here: Phase 1 is shadow only."""
import os
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv
load_dotenv()


def _load_symbol_env():
    """python-dotenv cannot read keys that contain '#' (BTCUSD#_GROQ_API_KEY): read those lines ourselves."""
    try:
        for line in open(".env", encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            if "#" in k:
                os.environ.setdefault(k, v.strip().strip("\"'"))
    except OSError:
        pass


_load_symbol_env()

# BTCUSD / GOLD default to active; set BTCUSD=inactive or GOLD=inactive in .env to switch one off. An inactive symbol is not loaded at all (no feed, no agents, no LLM calls).
SYMBOL_ALIAS = {"BTCUSD": "BTCUSD#", "GOLD": "GOLD24-7.i#"}


def _load_symbol_status():
    act, inact = [], []
    for env, sym in SYMBOL_ALIAS.items():
        v = os.getenv(env, "active").strip().lower()     # both symbols default to active; only .env BTCUSD= / GOLD= can switch one off
        (act if v == "active" else inact).append(sym)
    return tuple(act), tuple(inact)


ACTIVE_SYMBOLS, INACTIVE_SYMBOLS = _load_symbol_status()

# API-key env prefix per symbol: 1_GROQ_API_KEY (BTCUSD#), 2_GROQ_API_KEY (GOLD24-7.i#). Legacy "<SYMBOL>_GROQ_API_KEY" names still work.
SYMBOL_KEY_PREFIX = {"BTCUSD#": os.getenv("BTCUSD_KEY_PREFIX", "1"), "GOLD24-7.i#": os.getenv("GOLD_KEY_PREFIX", "2")}

PROMPT_VERSION = "p4.9"     # p4.9: NEW_ENTRIES in LIMITS + a rule that explains it (see agent.py)


def _env_file_values():
    """the values written in the .env FILE (a variable already set in the shell never overrides the file for AGENTn_ENABLED)"""
    try:
        from dotenv import dotenv_values
        return {k: (v or "") for k, v in dotenv_values().items()}
    except Exception:
        return {}


def _is_off(v):
    return str(v).strip().strip("\"'").lower() in ("0", "false", "no", "off", "n", "disabled", "disable")


DISABLED_AGENTS = []       # names switched off with AGENTn_ENABLED=0 (never loaded, never shown in the dashboard)


def _load_agents_from_env():
    """AGENT1_..AGENT19_ in .env define the agents (any provider/model, change any time).
    Returns (agents tuple of (name, provider, model_id), options dict by agent name).
    No AGENTn_PROVIDER set -> the built-in default roster of 5."""
    import json as _json
    import re as _re
    agents, opts, any_defined = [], {}, False
    filevals = _env_file_values()
    for n in range(1, 20):
        g = lambda k, d="": os.getenv(f"AGENT{n}_{k}", d).strip()
        prov, model = g("PROVIDER").lower(), g("MODEL")
        if not prov:
            continue
        any_defined = True
        name = g("NAME") or _re.sub(r"[^A-Za-z0-9._-]+", "-", model.split("/")[-1] or prov).strip("-")
        en = filevals.get(f"AGENT{n}_ENABLED")             # the .env file wins over a stale shell variable
        en = g("ENABLED", "1") if en is None else en
        if _is_off(en):
            DISABLED_AGENTS.append(name)
            continue
        o = {"api_key": g("API_KEY"), "base_url": g("BASE_URL"), "account_id": g("ACCOUNT_ID"), "stock": g("STOCK")}
        if g("MIN_GAP_S"):
            o["min_gap_s"] = float(g("MIN_GAP_S"))
        if g("TIMEOUT_S"):
            o["timeout_s"] = float(g("TIMEOUT_S"))
        if g("FALLBACK_PROVIDER") and g("FALLBACK_MODEL"):
            o["fallback_provider"], o["fallback_model"] = g("FALLBACK_PROVIDER").lower(), g("FALLBACK_MODEL")
        if g("MAX_TOKENS"):
            o["max_tokens"] = int(g("MAX_TOKENS"))
        if g("EXTRA_JSON"):
            o["extra"] = _json.loads(g("EXTRA_JSON"))
        agents.append((name, prov, model))
        opts[name] = {k: v for k, v in o.items() if v not in ("", None)}
    if DISABLED_AGENTS:
        print(f"[agents] disabled in .env (AGENTn_ENABLED=0), not loaded: {', '.join(DISABLED_AGENTS)}", flush=True)
    if not agents and not any_defined:                      # built-in roster ONLY when .env defines no agent at all (all disabled = no agents)
        agents = [("gpt-oss-120b", "groq", "openai/gpt-oss-120b"),
                  ("glm-4.7-flash", "cloudflare", "@cf/zai-org/glm-4.7-flash"),
                  ("clairic", "clairic", "@cf/cloudflare/clairic"),
                  ("gemini-decision-1", "gemini", "gemini-decision-1")]   # qwen3.8-27b / gpt-oss-20b / gemma: disabled (unreliable in the logs)
    return tuple(agents), opts


_AGENTS, AGENT_OPTS = _load_agents_from_env()


@dataclass(frozen=True)
class Config:
    # --- mode ---
    shadow_only: bool = True               # executor.py does not exist until Phase 4
    start_stopped: bool = True             # every agent starts STOPPED; trading begins only after Start on the dashboard
    experiment_id: str = os.getenv("EXPERIMENT_ID", "")
    frozen_prompt_version: str = os.getenv("FROZEN_PROMPT", "")   # WARN at startup when PROMPT_VERSION differs
    min_trades_for_verdict: int = 300      # fewer non-overlapping trades = UNDERPOWERED, never PASS
    backoff_jitter: float = 0.25           # +- fraction on failure backoff (not on Retry-After)
    symbol: str = "BTCUSD#"

    # --- LLM provider (provider-agnostic; pin ONE model id, never a router) ---
    provider: str = os.getenv("LLM_PROVIDER", "stub")   # stub | groq | openrouter
    model_id: str = os.getenv("LLM_MODEL", "stub-v1")
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 1               # failed requests count against free limits
    # HARD cap on HTTP requests per agent (per model client) in any rolling 60 s, retries included. The client waits
    # when the cap is reached. There is NO fixed minimum gap between two requests any more (0 = cap off).
    max_requests_per_min: int = int(os.getenv("MAX_REQUESTS_PER_MIN", "10"))
    openrouter_rpm: int = 20
    # --- API-key pool (llm_client.KeyPool): rotation on quota / dead key, see .env.example
    key_rotate_regex: str = os.getenv("KEY_ROTATE_REGEX", r"per ?day|perday|daily|rpd|tpd|quota|resource_exhausted|exceeded your current quota")
    key_reset_hour_utc: int = int(os.getenv("KEY_RESET_HOUR_UTC", "7"))          # daily quota comes back at the next HH:00 UTC
    key_auth_cool_s: float = float(os.getenv("KEY_AUTH_COOL_S", str(6 * 3600)))   # 401/403: key cooling time
    key_long_retry_after_s: float = float(os.getenv("KEY_LONG_RETRY_AFTER_S", "600"))   # Retry-After above this replaces the reset time
    key_short_retry_after_s: float = float(os.getenv("KEY_SHORT_RETRY_AFTER_S", "120"))  # below this a 429 is per-minute: no rotation
    key_primary_retry_s: float = float(os.getenv("KEY_PRIMARY_RETRY_S", "1800"))        # primary key is tried again this often
    key_busy_cool_s: float = float(os.getenv("KEY_BUSY_COOL_S", "60"))                  # 503 (model overloaded): this key rests this long, the next key is tried at once
    key_stats_window_s: float = float(os.getenv("KEY_STATS_WINDOW_S", "3600"))          # dashboard "last hour"

    # --- symbols traded at the same time in ONE process: (symbol, round-trip cost bps, EMA100 stretch trigger bps)
    # BTC values are the measured ones. The GOLD numbers are PLACEHOLDERS: set gold's real spread and a trigger
    # that fits its (lower) volatility before trusting any result.
    symbols: tuple = (("BTCUSD#", 3.7, 20.0), ("GOLD24-7.i#", 3.0, 8.0))   # BTC 3.7 bps = realised round-trip cost in the shadow logs
    # USD per 1.0 lot per 1.00 price move (contract size). ASSUMED: BTC 1 lot = 1 BTC, gold 1 lot = 100 oz.
    # Check each symbol's trade_contract_size in MT5 (Market Watch > Specification) and correct it here.
    contract_sizes: tuple = (("BTCUSD#", 1.0), ("GOLD24-7.i#", 100.0))
    leverage: float = 100.0                # ASSUMED account leverage: invested amount (margin) = price x contract size x lots / leverage
    contract_size: float = 1.0             # set per symbol at runtime from contract_sizes
    default_symbols: tuple = ACTIVE_SYMBOLS   # BTCUSD=active in .env; traded when --symbols is not given
    inactive_symbols: tuple = INACTIVE_SYMBOLS   # GOLD=inactive in .env: never loaded, dashboard shows it faded
    # --- multi-agent: each agent = one model, its own book, journal, daily-loss file, magic number ---
    # (name, provider, model_id). providers: groq | cloudflare (chat), clairic | gemini (forecast models)
    agents: tuple = _AGENTS               # from AGENT1_.. in .env (see .env.example), else the 5 defaults
    agent_name: str = ""                   # set per agent at runtime; selects its AGENTn_ options
    # forecast models (clairic, gemini) are turned into long/short/wait by CODE with these thresholds
    fc_min_prob: float = 0.58              # p_up (long) or p_down (short) at least this
    fc_min_move_bps: float = 6.0           # expected 60-min move at least ~2x the 2.9 bps cost
    fc_stop_bps: float = 40.0              # stop distance for forecast-model entries (risk gate still clamps 20-60)
    fc_flat_bps: float = 5.0               # |move| below this counts as "flat" when reading distributions
    fc_horizon_min: int = 60

    # --- costs (plan: 2.9 bps round trip until live-account check) ---
    spread_bps_default: float = 2.44
    slippage_bps: float = 0.5              # ROUND-TRIP total (half per leg); spread 2.44 + 0.5 ~ 2.9 bps
    round_trip_cost_bps: float = 3.7       # realised BTC cost in the shadow logs (spread ~3 + slippage)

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
    trigger_cooldown_min: int = 10         # min gap between ENTRY calls (reviews of open trades ignore it)
    max_triggers_per_day: int = 400        # call budget per model and symbol (UTC day)
    # --- call rules (trigger_mode="move": first call + the model's own wake conditions + safety; "legacy" = old events) ---
    # move_* values below only feed the 10-minute move shown to the model as a fact; they no longer trigger calls
    trigger_mode: str = "move"
    move_window_min: int = 10              # code measures the move over the last N minutes
    move_lookback_min: int = 1440          # "normal move" = RMS of N-minute moves over this many minutes
    move_mult: float = 1.5                 # fire when |move| >= move_mult x normal move ...
    move_max_bps: float = 50.0             # threshold never goes above this, so a wild day or a bad bar cannot silence the model
    move_min_bps: float = 6.0              # ... and |move| >= this (about 2x the round-trip cost)
    move_rearm_frac: float = 0.6           # after firing, wait until |move| falls below 0.6 x threshold
    max_calls_per_hour: int = 20           # entry-call cap per hour so the daily budget is not spent early
    review_adverse_frac: float = 0.4       # re-ask the model when the trade is this share of the way to its stop
    review_max_per_position: int = 6       # at most N re-asks per open trade
    review_gap_min: int = 3                # min minutes between re-asks of the same trade
    review_reserve_calls: int = 120        # extra daily calls that only reviews / closed_ calls of open trades may use
    heartbeat_min: int = int(os.getenv("HEARTBEAT_MIN", "30"))   # safety call: call when nothing has woken the model for N minutes (0 = off)
    wake_gap_min: int = 0                  # min minutes between calls when the model's own wake condition fires (0 = none; the 10 requests/min cap still applies)
    wake_expire_min: int = 240             # wake conditions the model sets expire after this long
    wake_max_conditions: int = 5
    next_check_max_min: int = 15           # the model may ask to be called again in [next_check_min_min, next_check_max_min] minutes
    next_check_min_min: int = 2            # (an after_minutes wake value is clamped to the same range)
    loss_history_n: int = 5                # up to N DISTINCT kinds of the model's own recent big losses are sent with every call; 0 = off
    loss_history_min_loss_bps: float = 10.0   # only trades that lost at least this much count (scratch exits of a few bps are noise)
    loss_history_max_per_pattern: int = 1     # a pattern = side + how it ended; repeats are counted, not listed again
    loss_history_max_age_h: float = 48.0      # ignore losses older than this (vs the newest trade): old market, old prompt
    form_window_n: int = 20                   # TRACK_RECORD summary covers the model's last N closed trades (wins AND losses)
    llm_max_seconds_per_step: float = 45.0   # stop immediate retries once one agent's call has used this long (a slow model must not delay the others)
    retry_now: int = 2                     # first failure of a streak is repeated at once, up to N times (different prompt, temperature 0.3)
    retry_temperature: float = 0.3         # temperature of every retry
    # failure backoff per agent: a failed CALL (after its immediate retries) waits 1, 2, 5, 15, 30, 60 min; 429 waits Retry-After
    backoff_min: tuple = (1, 2, 5, 15, 30, 60)
    degraded_after: int = 5                # failed calls in a row -> DEGRADED: no calls except one probe every probe_min
    probe_min: int = 30                    # probe interval when DEGRADED, and pause interval after 401 / 402 / 403 (key or credit problem)
    max_retry_after_s: float = 3600.0      # upper limit for a Retry-After wait
    dev_mode: bool = os.getenv("DEVELOPER_MODE", "0").strip().lower() in ("1", "true", "yes", "on")   # ON = skip the stop, block and health gates; only the risk gates stay
    skip_blocked_calls: bool = os.getenv("SKIP_BLOCKED_CALLS", "1") != "0"   # no model call while code could not approve ANY new trade anyway (cooldown / daily loss used up) and nothing is open
    closed_call_max_age_min: int = 30      # a closed_<id> call that could not be made (agent backing off) is dropped after N minutes
    stop_cooldown_min: int = 15            # default cooling time after a user Stop when the model gives none

    # --- risk gate ---
    min_reward_risk: float = 0.4           # target distance must be at least this x the stop distance (50 bps stop -> target >= 20 bps); 0 = off
    min_target_bps: float = 8.0            # target must be at least this far from price (about 2x the 3.7 bps cost)
    min_stop_bps: float = float(os.getenv("MIN_STOP_BPS", "40"))   # logs: stops <= 25 bps lost -3.7 bps/trade, 60 bps replay +2.95
    max_stop_bps: float = float(os.getenv("MAX_STOP_BPS", "60"))
    vol_stop_mult: float = 0.75            # stop floor = this x 60-minute realised vol (bps); the gate never goes below it (<= max_stop)
    max_open_positions: int = 3
    max_hold_min: int = 120
    # --- NEW per-model gates (dashboard > model popup). ALL OFF by default: nothing changes until a value is set.
    min_confidence: float = 0.0            # reject a new trade whose confidence is below this (0 = off)
    max_trades_per_day: int = 0            # max NEW entries per UTC day for one model + symbol (0 = off)
    min_close_hold_min: int = 0            # a model-initiated close is ignored until the trade is this many minutes old (0 = off)
    max_stale_bps: float = 0.0             # cancel an entry whose fill is more than this many bps from the price at the call (0 = off)
    session_hours_utc: str = ""            # entries only in these UTC hours, e.g. "11-15" or "3-7,11-15" (empty = all day)
    min_horizon_min: int = 15
    daily_loss_limit_bps: float = 150.0     # sum of stops must stay under this
    cooldown_after_losses: int = 3
    cooldown_minutes: int = 60
    size_lots: float = 0.01                # fallback only; real size = risk_per_trade_usd (see risk.lots_for)
    size_hard_cap_lots: float = float(os.getenv("MAX_LOT", "0.01"))   # MAX LOT of every trade (risk gate); editable per model in the dashboard (Risk gates). A loss never raises it
    risk_per_trade_usd: float = float(os.getenv("RISK_PER_TRADE_USD", "3.0"))   # USD lost if the stop is hit
    volume_min: float = 0.01
    volume_step: float = 0.01
    hedge_enabled: bool = False             # allow long+short open together (run_shadow.py --hedge)

    # --- re-entry guard: after N losing CODE stop-outs in one direction within the window, a new trade in that
    # direction needs confidence >= reentry_min_conf and a thesis that says what changed (else gate reason "reentry_guard")
    reentry_stopouts: int = 2
    reentry_window_min: int = 30
    reentry_min_conf: float = 0.7
    reentry_thesis_min_chars: int = 30
    reentry_thesis_words: tuple = ("chang", "now ", "since", "new ", "broke", "reclaim", "after", "because", "instead")

    # --- shadow-only trailing variants (NEVER used by the real book, which keeps the agent's fixed stop). Each replays the SAME
    # agent trades with the agent's own stop plus one trailing rule. PRE-REGISTERED: do not retune after results are seen (the 2026-12-11 additions were made after results, see below).
    # (key, mode, start, lock)   peak = best bar high/low vs entry in bps; a locked stop only tightens and acts from the next bar
    #   peak         : once peak >= start bps, stop = entry +/- lock x peak
    #   breakeven    : once peak >= start bps, stop = entry +/- (round-trip cost + trail_be_margin_bps), no further trailing
    #   half_target  : once peak >= start x (entry->target distance), stop = entry +/- lock x peak
    #   stop_scaled  : once peak >= start x (the trade's stop distance), stop = entry +/- lock x peak   (volatility-scaled: the stop already is)
    trail_variants: tuple = (("trlate20", "peak", 20.0, 0.50),
                             ("trlate30", "peak", 30.0, 0.60),
                             ("trbe15", "breakeven", 15.0, 0.0),
                             ("trhalftgt", "half_target", 0.5, 0.50),
                             ("trstopscaled", "stop_scaled", 0.5, 0.50),
                             # added 2026-12-11 (after first results, so treat the best of 17 as a candidate, not a finding):
                             ("trlate15", "peak", 15.0, 0.40),
                             ("trlate40", "peak", 40.0, 0.70),
                             ("trbe10", "breakeven", 10.0, 0.0),
                             ("trbe25", "breakeven", 25.0, 0.0),
                             ("trhalftgt75", "half_target", 0.75, 0.60),
                             ("trstop33", "stop_scaled", 0.33, 0.40),
                             ("trstop100", "stop_scaled", 1.0, 0.60))
    trail_be_margin_bps: float = 1.0       # breakeven mode locks cost + this many bps

    # --- shadow-only A/B: the SAME agent decisions replayed with fixed wider stops (report only) ---
    variant_stops_bps: tuple = (30.0, 40.0, 50.0, 60.0, 80.0)     # 30 / 50 / 80 added 2026-12-11

    # --- demo execution (executor.py; DEMO accounts only; run_shadow.py --execute-demo) ---
    close_retries: int = int(os.getenv("CLOSE_RETRIES", "3"))        # demo close attempts before close_error + pending retry
    close_retry_gap_s: float = float(os.getenv("CLOSE_RETRY_GAP_S", "2"))
    feed_error_print_every: int = int(os.getenv("FEED_ERROR_PRINT_EVERY", "10"))   # print the 1st feed error, then every Nth
    feed_error_wait_s: float = float(os.getenv("FEED_ERROR_WAIT_S", "5"))          # extra wait after a feed error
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
