"""The list of libraries, written in two places, and the one Japanese installs on first use."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

import book2audio as b

try:
    import tomllib
except ImportError:                                  # Python 3.10: pytest brings the same reader
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent


def test_both_lists_of_libraries_are_the_same():
    """uv run reads the one at the top of book2audio.py, the installer reads pyproject.toml."""
    header = re.search(r"(?m)^# /// script$\n((?:#.*\n)+?)# ///$", (ROOT / "book2audio.py").read_text()).group(1)
    script = tomllib.loads("".join(line[2:] if line[1:2] == " " else line[1:] for line in header.splitlines(True)))
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert script["dependencies"] == project["dependencies"] and len(project["dependencies"]) >= 10
    assert script["requires-python"] == project["requires-python"]


@pytest.fixture
def japanese(tmp_path, monkeypatch):
    """No library installed, a uv that only notes what it was asked, and nothing left behind."""
    asked = []

    def run(command, **_):
        asked.append(command)
        target = Path(command[command.index("--target") + 1])
        target.mkdir()
        (target / "partial.py").write_text("")
        return subprocess.CompletedProcess(command, run.code, "", run.error)
    run.code, run.error, run.asked = 0, "", asked
    monkeypatch.setattr(b, "JAPANESE_DIR", tmp_path / "japanese")
    monkeypatch.setattr(b.subprocess, "run", run)
    monkeypatch.setattr(b.shutil, "which", lambda name: "/bin/uv")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "pyopenjtalk", raising=False)
    yield run
    sys.modules.pop("pyopenjtalk", None)


def test_japanese_is_installed_once_and_after_the_libraries_of_the_app(japanese):
    before = list(sys.path)
    b.japanese_reader()
    b.japanese_reader()
    assert len(japanese.asked) == 1 and japanese.asked[0][-len(b.JAPANESE):] == b.JAPANESE
    assert sys.path[:-1] == before and Path(sys.path[-1]).parent == b.JAPANESE_DIR
    assert "pyopenjtalk" in sys.modules                 # misaki.ja imports it without using it


@pytest.mark.parametrize("error, said", [("error sending request for url (https://pypi.org/simple/)", b.NO_NETWORK),
                                         ("No solution found", b.VOICE_DID_NOT_START)])
def test_japanese_cut_short_is_said_and_starts_again(japanese, error, said):
    japanese.code, japanese.error = 1, error
    with pytest.raises((ConnectionError, RuntimeError)) as failure:
        b.japanese_reader()
    voice = b.VoiceCouldNotStart("x")
    voice.__cause__ = failure.value
    assert b.plain_failure(voice) == said
    assert list(b.JAPANESE_DIR.iterdir()) == []         # nothing half installed is taken for the real thing
    japanese.code = 0
    b.japanese_reader()
    assert len(japanese.asked) == 2


def test_only_a_japanese_voice_installs_japanese(monkeypatch):
    asked = []
    monkeypatch.setattr(b, "japanese_reader", lambda: asked.append(1))
    synth = object.__new__(b.Synth)
    synth.model_id, synth.speed, synth.lang_code = b.DEFAULT_MODEL, 1.0, None
    for language in ("en", "fr", "zh"):
        synth.set_voice(None, language)
    assert not asked
    synth.set_voice(None, "ja")
    assert asked and synth.kwargs["lang_code"] == "j"
