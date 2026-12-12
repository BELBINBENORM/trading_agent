"""Every test runs inside its own temporary folder, so nothing can ever write to the real logs/, state/ or reports/
(this is what produced the stray btcusd#_single_* files). Tests that need paths still pass tmp_path-based dirs explicitly."""
import os
import sys

# The tests assume the normal risk gates. DEVELOPER_MODE=1 in the developer's .env switches off the stop, cooldown, session,
# re-entry and blocked-call checks, so it is forced OFF here, before config.py is imported (load_dotenv() never overrides
# a variable that is already set).
os.environ["DEVELOPER_MODE"] = "0"

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    yield


@pytest.fixture(autouse=True)
def _clean_key_env(monkeypatch):
    """The developer's real .env (loaded when config is imported) puts API keys such as 1_GROQ_API_KEY into os.environ and the
    key pool is shared per process. Tests must see ONLY the keys they set themselves, and a fresh pool."""
    for name in list(os.environ):
        if name.endswith(("_API_KEY", "_API_TOKEN", "_ACCOUNT_ID", "_BACKUP_KEY_SYMBOLS")) or name == "KEY_IGNORE":
            monkeypatch.delenv(name, raising=False)
    try:
        from llm_client import KeyPool
        KeyPool._shared.clear()
    except Exception:
        pass
    yield
