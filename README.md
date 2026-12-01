# trading_agent: BTCUSD LLM agent (Phase 1, shadow mode only)

Implements Phase 1 of "BTCUSD AI Trading Agent: Full Plan". **No order code exists** (`executor.py` is Phase 4).
`Config.shadow_only=True` is asserted at startup.

Code builds facts and enforces limits; the agent only picks `long | short | wait | close`.

| File | Role |
|---|---|
| `config.py` | provider, pinned model, thresholds, limits, `PROMPT_VERSION` |
| `llm_client.py` | stub / Groq / OpenRouter behind one interface, capped retries, never raises |
| `data/mt5_feed.py` | closed 1-min bars, server time to UTC; MT5 / CSV / synthetic sources |
| `context.py` | labelled facts: EMA100 stretch, RSI, vol percentile, 5m/15m/1h/4h, levels, session |
| `triggers.py` | stretch, vol spike/squeeze, level touch, session open, news window, position review; rate-limited |
| `agent.py` | versioned prompt, strict JSON validator (any failure becomes `wait`) |
| `risk.py` | portfolio gate: stop clamp 20-60 bps, max 3 positions, total-risk cap, no averaging down, hedge off, spread filter, news window, cooldown, persisted daily loss limit |
| `journal.py` | JSONL decisions/trades + stats by group with counts |
| `shadow_scorer.py` | fills at next-bar open, half spread + half 0.5 bps slippage per leg, stop and horizon exits |
| `baselines.py` | always-wait, EMA/RSI (20 bps, RSI 30/70), random on the same triggers |
| `report.py` | non-overlapping trades, day-block bootstrap, t-stat, drawdown, verdict |
| `run_shadow.py` | replay or live polling runner |

## Run
```
pip install -r requirements.txt
pytest -q
python run_shadow.py --source synthetic --days 6        # plumbing check with the stub LLM
python run_shadow.py --source csv --csv bars.csv        # columns: time,open,high,low,close,tick_volume[,spread_bps]
# Windows, MT5 terminal logged in to the XM demo (pip install MetaTrader5):
set LLM_PROVIDER=openrouter & set LLM_MODEL=<one pinned model id> & set OPENROUTER_API_KEY=...
python run_shadow.py --source mt5 --live
```
Synthetic data is a random walk: its results show the pipeline works, not that anything has edge.

## Open items before relying on results
- `server_utc_offset_hours` in `config.py` is a placeholder (2). Set it from the notebooks' server-time handling; XM follows US DST (+2/+3).
- Read `account_info().margin_mode` (netting vs hedging) before Phase 4.
- Verify XM swap units, and busy-hour spread/slippage, before demo trading.
- Hedge A/B shadow variants are not built (not in the Phase 1 order).
- Freeze the prompt after the first days; then treat later data as the real test.
- Lessons need your approval; nothing writes itself into the prompt.
