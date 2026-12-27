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
    tracker = b.Tracker(27_000, speed=2.0)          # 27,000 characters = 30 min at 900 a minute, read at 2x: 15 min
    assert round(tracker.seconds_left()) == 900
    assert tracker.left_text().startswith("about 15 min left")
    assert b.Tracker(27_000).seconds_left() is None   # nothing known: no guess


def test_the_listening_time_follows_the_voice_and_the_language():
    assert b.chars_per_minute("fr", "voxtral-4bit") == b.chars_per_minute("fr-FR", b.MODEL_ALIASES["voxtral-4bit"])
    assert b.chars_per_minute("fr", "pocket") > b.chars_per_minute("fr", "voxtral-4bit")     # Pocket reads quicker
    assert b.chars_per_minute("ja", "kokoro") < b.chars_per_minute("fr", "kokoro") / 2       # a character says more there
    assert b.chars_per_minute("xx") == 900 and b.chars_per_minute("fr", "some/other-model") == b.PACE["fr"]


def test_the_reading_speed_shortens_the_book_only_with_kokoro():
    normal = b.chars_per_minute("fr", "kokoro")
    assert b.chars_per_minute("fr", b.MODEL_ALIASES["kokoro"], 1.5) == round(1.5 * normal)
    assert b.chars_per_minute("fr", "kokoro", None) == normal
    assert b.chars_per_minute("fr", "voxtral-4bit", 1.5) == b.chars_per_minute("fr", "voxtral-4bit")


def test_a_real_novel_lasts_what_was_announced():
    # measured: 1,508,757 characters of French read by Voxtral 4-bit gave 23 h 44 min; 28 h were announced before
    hours = 1_508_757 / b.chars_per_minute("fr", "voxtral-4bit") / 60
    assert abs(hours - 23.73) < 0.05 * 23.73


def test_the_time_to_create_a_book_does_not_move_with_the_listening_time():
    # the speeds kept on this Mac are counted at 900 characters a minute: that unit must stay
    assert b.CHARS_PER_SECOND == 15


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


SMALL = {"chip": "Apple M1", "memory_gb": 8, "cores": 8, "apple_silicon": True}
BIG = {"chip": "Apple M6", "memory_gb": 32, "cores": 12, "apple_silicon": True}


def test_a_small_mac_starts_from_its_own_speeds(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "SPEEDS_FILE", tmp_path / "speeds.json")
    small, big = b.load_speeds(SMALL), b.load_speeds(BIG)
    assert small["pocket"] == 0.7 and small["kokoro"] == 2.4      # an 8 GB Mac: about 7 times slower than the M6
    assert big["pocket"] == 6.8 and big["kokoro"] == 24.0         # measured on the M6
    (tmp_path / "speeds.json").write_text(json.dumps({"pocket": 1.3}))
    assert b.load_speeds(SMALL)["pocket"] == 1.3                    # a measure on this Mac wins
    assert b.load_speeds(BIG)["pocket"] == 1.3


def test_a_bad_night_does_not_spoil_the_speed(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "SPEEDS_FILE", tmp_path / "speeds.json")
    b.save_speed("pocket", 1.0)                                     # the first measure replaces the starting value
    assert b.load_speeds(BIG)["pocket"] == 1.0
    b.save_speed("pocket", 0.2)                                     # the Mac slept: halfway only
    assert b.load_speeds(BIG)["pocket"] == 0.6


def test_recommend_gives_its_order(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "SPEEDS_FILE", tmp_path / "speeds.json")
    r = b.recommend("fr", SMALL)
    assert r["recommended"] == "pocket"
    assert r["order"][0] == "voxtral-4bit" and "kokoro" in r["order"] and "clone" not in r["order"]
