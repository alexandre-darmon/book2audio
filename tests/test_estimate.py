"""The time estimate shown while the voice model loads and in the first minutes of reading."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import book2audio as b  # noqa: E402


def test_estimate_from_known_speed_before_any_passage():
    tracker = b.Tracker(27_000, speed=2.0)          # 27,000 characters = 30 min of audio, read at 2x: 15 min
    assert round(tracker.seconds_left()) == 900
    assert tracker.left_text().startswith("about 15 min left")
    assert b.Tracker(27_000).seconds_left() is None   # nothing known: no guess


def test_estimate_moves_to_the_measured_pace():
    tracker = b.Tracker(100_000, speed=1.0)
    tracker.t0 = time.time() - 100
    tracker.add(10_000)                               # 100 characters a second: much faster than 1x
    measured = 90_000 / 100
    assert abs(tracker.seconds_left() - measured) < 2


def test_page_state_while_the_model_loads():
    report = b.WebReport()
    report.plan([{"n": 1, "title": "One", "chars": 900, "done": False}])
    report.loading(30, b.Tracker(9_000, speed=1.0))
    state = report.waiting_for_model()
    assert 29 <= state["load_left"] <= 30 and round(state["book_left"]) == 600
    report.progress(1, 4, 0.1, b.Tracker(9_000))
    assert report.waiting_for_model() == {}           # reading: the usual "about ... left" takes over


class FakeSynth:
    key, sample_rate = "fake", 8000

    def say(self, text):
        return np.zeros(80, dtype=np.float32)


def test_run_book_reports_and_remembers_the_load(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "LOAD_FILE", tmp_path / "load.json")
    monkeypatch.setattr(b, "SPEEDS_FILE", tmp_path / "speeds.json")
    monkeypatch.setattr(b, "_synth_cache", {})

    def slow_load(args, language):
        time.sleep(1.2)
        return FakeSynth()
    monkeypatch.setattr(b, "make_synth", slow_load)
    seen = []
    monkeypatch.setattr(b.REPORT, "loading", lambda seconds, tracker: seen.append((seconds, tracker.seconds_left())))
    book = b.Book("Test", "", "fr", [b.Chapter("Un", ["Une phrase. " * 80])])
    args = argparse.Namespace(model="pocket", lang_code=None, speed=1.0, format="wav", no_titles=False, plain=False,
                              no_m4b=True, iphone=False)
    b.run_book(book, [1], "fr", args, tmp_path / "out")
    assert seen and seen[0][0] is None and seen[0][1] > 0          # first load: no load time known, book time from the known speed
    assert json.loads((tmp_path / "load.json").read_text())["pocket"] >= 1
