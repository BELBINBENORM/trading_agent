"""Every test runs inside its own temporary folder, so nothing can ever write to the real logs/, state/ or reports/
(this is what produced the stray btcusd#_single_* files). Tests that need paths still pass tmp_path-based dirs explicitly."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    yield
