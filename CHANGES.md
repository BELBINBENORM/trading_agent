# Changed files (copy over trading_agent-main, same paths)
Not run through pytest. Syntax-checked only.

1 Gold off + stopped by default: config.py, run_shadow.py, dashboard.py, web/index.html, .env.example
2 LLM reliability: llm_client.py, health.py, config.py, .env.example, agent.py (token logging)
3 Stops 40-60 bps + volatility floor: config.py, risk.py, context.py
4 Prompt p4.4: agent.py, config.py
5 Risk-based sizing: risk.py, shadow_scorer.py, executor.py, run_shadow.py, agent.py
6 Freeze/measure: journal.py, report.py, run_shadow.py, config.py
tests: tests/test_changes.py (new), tests/test_core.py, tests/test_variants.py (start_stopped=False)
After copying: existing gate tests that assert the old 20 bps minimum stop need updating to 40.
