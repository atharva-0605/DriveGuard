"""Pytest configuration for backend test suite."""

import os
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.security.biometric_crypto import encode_biometric_key, generate_biometric_key

_TEST_BIOMETRIC_KEY_B64 = encode_biometric_key(generate_biometric_key())


@pytest.fixture(autouse=True)
def _isolate_test_biometric_key(monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated ephemeral test encryption key unless a test sets its own."""
    if not os.environ.get("BIOMETRIC_ENCRYPTION_KEY") and not os.environ.get("BIOMETRIC_ENCRYPTION_KEY_PATH"):
        monkeypatch.setenv("BIOMETRIC_ENCRYPTION_KEY", _TEST_BIOMETRIC_KEY_B64)
    yield
