"""Shared test setup."""
import pytest

import entsoe


@pytest.fixture(autouse=True)
def no_real_token(monkeypatch, tmp_path):
    """Tests must give the same result on every computer, so they never use a real token."""
    monkeypatch.delenv(entsoe.TOKEN_NAME, raising=False)
    monkeypatch.setattr(entsoe, "ENV_FILE", tmp_path / ".env")
