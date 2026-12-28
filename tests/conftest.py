"""Test configuration: add src layout and provide session fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from atomic_physics_engine.he_i import load_model  # noqa: E402

MODEL_JSON = ROOT / "data" / "he_i_10830_atomic_model.json"


@pytest.fixture(scope="session")
def built_model():
    return load_model(MODEL_JSON)
