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
    monkeypatch.setattr(b.REPORT, "loading", lambda seconds, tracker, ready=False: seen.append((seconds, tracker.seconds_left(), ready)))
    book = b.Book("Test", "", "fr", [b.Chapter("Un", ["Une phrase. " * 80])])
    args = argparse.Namespace(model="pocket", lang_code=None, speed=1.0, format="wav", no_titles=False, plain=False,
                              no_m4b=True, iphone=False)
    b.run_book(book, [1], "fr", args, tmp_path / "out")
    assert seen and seen[0][0] is None and seen[0][1] > 0          # first load: no load time known, book time from the known speed
    assert json.loads((tmp_path / "load.json").read_text())["pocket"] >= 1
    assert not seen[0][2]

    # The same model again, already in memory: nothing to load, only the book's time is shown.
    monkeypatch.setattr(b, "synth_key", lambda args, language: "kept")
    monkeypatch.setattr(b, "_synth_cache", {"kept": FakeSynth()})
    seen.clear()
    b.run_book(book, [1], "fr", args, tmp_path / "again")
    assert seen[0][0] is None and seen[0][2] is True


def test_load_time_follows_shorter_loads_at_once(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "LOAD_FILE", tmp_path / "load.json")
    b.save_load_time("voxtral", 300)                  # a first use that downloaded and installed
    b.save_load_time("voxtral", 20)
    assert b.load_times()["voxtral"] == 20
    b.save_load_time("voxtral", 30)                   # one slower load only moves it halfway
    assert b.load_times()["voxtral"] == 25


def test_page_says_starting_when_the_model_is_already_loaded():
    report = b.WebReport()
    report.plan([{"n": 1, "title": "One", "chars": 900, "done": False}])
    report.loading(None, b.Tracker(9_000, speed=1.0), ready=True)
    assert report.waiting_for_model()["model_ready"] is True


def test_percentage_counts_the_chapters_already_done(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "LOAD_FILE", tmp_path / "load.json")
    monkeypatch.setattr(b, "SPEEDS_FILE", tmp_path / "speeds.json")
    monkeypatch.setattr(b, "_synth_cache", {})
    monkeypatch.setattr(b, "make_synth", lambda args, language: FakeSynth())
    seen = []
    monkeypatch.setattr(b.REPORT, "loading", lambda seconds, tracker, ready=False: seen.append((tracker.percent, tracker)))
    book = b.Book("Test", "", "fr", [b.Chapter(f"Chapitre {i}", ["Une phrase. " * 80]) for i in (1, 2, 3, 4)])
    args = argparse.Namespace(model="pocket", lang_code=None, speed=1.0, format="wav", no_titles=False, plain=False,
                              no_m4b=True, iphone=False)
    out = tmp_path / "out"
    out.mkdir()
    for n in (1, 2):                                  # read in an earlier run
        b.chapter_target(out, n, book.chapters[n - 1], "wav").write_bytes(b"")
    b.run_book(book, [1, 2, 3, 4], "fr", args, out)
    assert 45 <= seen[0][0] <= 55                     # half the book was already done
    assert seen[0][1].percent == 100                  # and all of it at the end


# ---- the whole queue: the book being read, then the books waiting

def test_queue_time_adds_each_waiting_book():
    # 27,000 characters = 30 min of audio, read at 2x: 15 min after the 10 min left of the current book
    assert b.queue_seconds_left(600, [{"model": "pocket", "chars": 27_000}], {"pocket": 2.0}, {}, loaded="pocket") == 1500


def test_queue_time_counts_a_model_load_when_the_model_changes():
    books = [{"model": "pocket", "chars": 27_000}, {"model": "voxtral", "chars": 13_500}]
    speeds, loads = {"pocket": 2.0, "voxtral": 1.0}, {"voxtral": 40, "pocket": 10}
    assert b.queue_seconds_left(0, books, speeds, loads, loaded="pocket") == 900 + 40 + 900
    assert b.queue_seconds_left(0, books, speeds, loads, loaded="") == 10 + 900 + 40 + 900   # nothing loaded yet


def test_queue_time_is_none_when_a_part_is_unknown():
    book = {"model": "pocket", "chars": 9_000}
    assert b.queue_seconds_left(0, [book], {}, {}) is None                       # speed never measured
    assert b.queue_seconds_left(0, [book], {"pocket": 0}, {}) is None
    assert b.queue_seconds_left(0, [{"model": "pocket", "chars": None}], {"pocket": 1.0}, {}) is None   # size unknown
    assert b.queue_seconds_left(None, [book], {"pocket": 1.0}, {}) is None       # the current book's time unknown
    assert b.queue_seconds_left(300, [], {}, {}) == 300


def test_web_report_keeps_the_seconds_left():
    report = b.WebReport()
    report.plan([{"n": 1, "title": "One", "chars": 900, "done": False}])
    report.progress(1, 4, 0.1, b.Tracker(27_000, speed=2.0))
    assert abs(report.current_seconds_left() - 900) < 2
    report.chapter(2)                                 # between two chapters: the last time is kept
    assert abs(report.current_seconds_left() - 900) < 2
    report.plan([{"n": 1, "title": "One", "chars": 900, "done": False}])
    assert report.current_seconds_left() is None      # the next book: not known yet
    report.loading(30, b.Tracker(9_000, speed=1.0))   # the model, then the book
    assert 628 <= report.current_seconds_left() <= 630
    report.plan([])
    assert report.current_seconds_left() is None


def test_web_report_measures_the_pace_of_this_run():
    report = b.WebReport()
    tracker = b.Tracker(100_000)
    tracker.t0 = time.time() - 100
    tracker.add(10_000)
    report.progress(1, 4, 0.1, tracker)
    assert 95 <= report.pace <= 100                   # characters a second
