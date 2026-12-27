"""Shared by every test file: nothing may touch the real home folder, nor start book2audio again at the real login."""
import atexit
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import book2audio as b  # noqa: E402

# Every file the app keeps under the home folder is located when it is imported. They are all moved here at once,
# the ones added later too: a list kept by hand forgot .timings.json, and the tests wrote in the real one.
REAL_HOME = Path.home()
TEST_HOME = Path(tempfile.mkdtemp(prefix="book2audio-tests-"))
atexit.register(shutil.rmtree, TEST_HOME, ignore_errors=True)
for _name, _value in list(vars(b).items()):
    if isinstance(_value, Path) and _value.is_relative_to(REAL_HOME):
        setattr(b, _name, TEST_HOME / _value.relative_to(REAL_HOME))


@pytest.fixture(autouse=True)
def no_login_item(monkeypatch):
    monkeypatch.setattr(b, "LAUNCH_AGENT", Path(tempfile.mkdtemp(dir=TEST_HOME)) / "com.book2audio.resume.plist")
