"""The tests write nothing in the real home folder: they once added fake readings to its .timings.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import book2audio as b  # noqa: E402
from conftest import REAL_HOME, TEST_HOME  # noqa: E402


def test_no_file_of_the_app_is_in_the_real_home():
    paths = {name: value for name, value in vars(b).items() if isinstance(value, Path)}
    assert {"QUEUE_FILE", "SPEEDS_FILE", "LOAD_FILE", "TIMINGS_FILE", "VOICE_DIR", "MY_VOICES", "ICLOUD", "NOTIFIER"} <= set(paths)
    assert not [name for name, value in paths.items() if value.is_relative_to(REAL_HOME) and not value.is_relative_to(TEST_HOME)]
