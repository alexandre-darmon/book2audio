"""Reading through the night with nobody watching: starting again at login, sleep on battery."""
import plistlib
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import book2audio as b  # noqa: E402


def test_the_login_item_starts_the_app_again_the_same_way(tmp_path, monkeypatch):
    script = tmp_path / "book2audio.py"
    script.write_text("")
    monkeypatch.setattr(sys, "argv", [str(script), "--ui", "--port", "8800"])
    monkeypatch.setattr(b.shutil, "which", lambda name: "/opt/uv" if name == "uv" else None)
    assert b.relaunch_command() == ["/opt/uv", "run", str(script), "--ui", "--port", "8800"]
    command = tmp_path / "book2audio"                    # the installed command
    command.write_text("#!/usr/bin/env python\n")
    command.chmod(0o755)
    monkeypatch.setattr(sys, "argv", [str(command), "--ui"])
    assert b.relaunch_command() == [str(command), "--ui"]
    monkeypatch.setattr(sys, "argv", ["-c"])
    assert b.relaunch_command() is None


def test_the_login_item_is_written_and_taken_away(tmp_path, monkeypatch):
    script = tmp_path / "book2audio.py"
    script.write_text("")
    monkeypatch.setattr(sys, "argv", [str(script), "--ui"])
    monkeypatch.setattr(b.sys, "platform", "darwin")
    monkeypatch.setattr(b.shutil, "which", lambda name: None)
    b.resume_at_login(True)
    agent = plistlib.loads(b.LAUNCH_AGENT.read_bytes())
    assert agent["RunAtLoad"] is True and agent["Label"] == "com.book2audio.resume"
    assert agent["ProgramArguments"] == [sys.executable, str(script), "--ui"]
    assert agent["EnvironmentVariables"]["BOOK2AUDIO_RESTARTED"] == "queue"     # carries on reading, without opening the page
    assert "KeepAlive" not in agent                    # started once at login, never again if it is quit
    b.resume_at_login(False)
    assert not b.LAUNCH_AGENT.exists()
    b.resume_at_login(False)                           # already gone: nothing to say


def test_no_login_item_outside_a_mac(tmp_path, monkeypatch):
    monkeypatch.setattr(b.sys, "platform", "linux")
    b.resume_at_login(True)
    assert not b.LAUNCH_AGENT.exists()


@pytest.mark.parametrize("out, battery", [
    ("Now drawing from 'Battery Power'\n -InternalBattery-0 (id=123)\t80%; discharging", True),
    ("Now drawing from 'AC Power'\n -InternalBattery-0 (id=123)\t100%; charged", False),
    ("Now drawing from 'AC Power'\n", False),          # a Mac without a battery
])
def test_on_battery(monkeypatch, out, battery):
    monkeypatch.setattr(b.sys, "platform", "darwin")
    monkeypatch.setattr(b.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, out, ""))
    assert b.on_battery() is battery


def test_on_battery_never_fails(monkeypatch):
    monkeypatch.setattr(b.sys, "platform", "darwin")
    def missing(*a, **k):
        raise FileNotFoundError("pmset")
    monkeypatch.setattr(b.subprocess, "run", missing)
    assert b.on_battery() is False


def test_on_battery_the_reader_is_told_to_plug_in_once(monkeypatch):
    logs = []
    monkeypatch.setattr(b.REPORT, "log", logs.append)
    monkeypatch.setattr(b.sys, "platform", "darwin")
    monkeypatch.setattr(b.shutil, "which", lambda name: "/usr/bin/caffeinate")
    monkeypatch.setattr(b.subprocess, "Popen", lambda *a, **k: type("P", (), {"terminate": lambda self: None})())
    monkeypatch.setattr(b, "on_battery", lambda: True)
    monkeypatch.setattr(b, "_warned_battery", [])
    for _ in range(2):
        with b.keep_awake():
            pass
    assert len(logs) == 1 and "plug it in and leave the lid open" in logs[0]
