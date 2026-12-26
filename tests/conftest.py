"""Shared by every test file: nothing may start book2audio again at the real login."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import book2audio as b  # noqa: E402


@pytest.fixture(autouse=True)
def no_login_item(tmp_path_factory, monkeypatch):
    monkeypatch.setattr(b, "LAUNCH_AGENT", tmp_path_factory.mktemp("agents") / "com.book2audio.resume.plist")
