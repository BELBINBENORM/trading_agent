# Per-model gates in the dashboard (what changed)

Files changed/added (copy over the repo, same paths): `gates.py` (new), `config.py`, `risk.py`, `run_shadow.py`, `dashboard.py`, `web/index.html`, `tests/test_gates.py` (new).

Dashboard: fixed header (Trading Agent | RUNNING/STOPPED | Start | Stop), one row of model buttons (faded = not running, struck through = LLM disabled in the popup;
models with AGENTn_ENABLED=0 in .env are not shown). Click a model -> popup: LLM enable/disable, Version dropdown (Default + every saved version),
all gate fields, "Save as new version". Saved to `state/gates_<model>.json` and loaded again on every restart.

New risk gate: **Max lot** (`size_hard_cap_lots`, default 0.01, `MAX_LOT` in .env) - editable per model in the popup under Risk gates.
New gates (all OFF by default): min_confidence, max_trades_per_day, min_close_hold_min (close gate), max_stale_bps (stale-signal), session_hours_utc.
Decisions and trades logs now carry `risk_version`.
