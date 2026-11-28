from __future__ import annotations

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


_TESTS_DIR = Path(__file__).resolve().parent


def pytest_collection_modifyitems(config, items):
    # Every funding_fee_avoidance test is offline; tag them for `-m unit`.
    for item in items:
        if _TESTS_DIR in Path(item.path).resolve().parents:
            item.add_marker(pytest.mark.unit)
