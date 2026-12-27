"""Reading several passages at a time: same book, same order, and never more than the memory allows."""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import book2audio as b  # noqa: E402

FRAME = 100                                           # samples made by one frame of the fake voice
BIG = {"chip": "Apple M6", "memory_gb": 32, "cores": 12, "apple_silicon": True}
SMALL = {"chip": "Apple M1", "memory_gb": 8, "cores": 8, "apple_silicon": True}


class FakeCache:
    """Remembers which passages it holds, to check that it always follows the ones being read."""

    def __init__(self, padding):
        self.held = []

    def extend(self, other):
        self.held += other.held

    def filter(self, keep):
        self.held = [self.held[int(k)] for k in keep]


class FakeVoxtral:
    """The parts of the model that ReadAhead uses. "7 12" is passage 7, 12 frames long."""
    layers = [0, 1]
    config = types.SimpleNamespace(audio_token_id=24)

    def __init__(self):
        self.language_model = types.SimpleNamespace(model=types.SimpleNamespace(model=self))
        self.acoustic_transformer = types.SimpleNamespace(decode_one_frame=self.decode_one_frame)
        self.audio_tokenizer = types.SimpleNamespace(decode=self.decode)
        self.audio_codebook_embeddings = {"embeddings": lambda codes: codes[:, None, 1:] - np.array([0, 1])}
        self.together, self.fail_above = [], 99

    def _encode_text(self, text, voice):
        if text.startswith("<"):
            raise ValueError("Speech input is empty after sanitization")
        return [int(x) for x in text.split()[:2]]

    def _build_input_embeddings(self, ids, voice):
        return np.array(ids)[:, None, :]

    def _codes_to_global_indices(self, codes):
        return codes

    def __call__(self, ids, cache, input_embeddings):
        for c in cache:
            if not c.held:
                c.held = input_embeddings[:, 0, 0].tolist()
            assert c.held == input_embeddings[:, 0, 0].tolist()
        return input_embeddings

    def decode_one_frame(self, hidden):
        self.together.append(len(hidden))
        if len(hidden) > self.fail_above:
            raise RuntimeError("[METAL] Insufficient Memory")
        return np.array([[1 if left == 0 else 5, n, left] for n, left in hidden.tolist()])

    def decode(self, codes):
        return np.full((1, codes.shape[1] * FRAME), codes[0, 0, 1] / 100, dtype=np.float32)


class FakeSynth:
    key, sample_rate, kwargs, model_id = "fake", 8000, {"voice": "fr_female"}, "voxtral"

    def __init__(self, batch=4):
        self.model, self.size, self.alone = FakeVoxtral(), batch, []
        self.reading_by, self.reading_size, self.batch = 1, 0, None
        self.new_book()

    new_book = b.Synth.new_book

    def passages_at_once(self):
        return min(self.size, self.batch_limit)

    def say(self, text):
        self.alone.append(text)
        if text.startswith("<"):
            raise ValueError("Speech input is empty after sanitization")
        n, frames = [int(x) for x in text.split()[:2]]
        return np.full(min(frames, 50) * FRAME, n / 100, dtype=np.float32)


@pytest.fixture(autouse=True)
def fake_mlx(monkeypatch, tmp_path):
    core = types.ModuleType("mlx.core")
    core.array, core.concatenate, core.stack, core.full = np.array, np.concatenate, np.stack, np.full
    core.clear_cache = lambda: None
    cache = types.ModuleType("mlx_audio.lm.models.cache")
    cache.BatchKVCache = FakeCache
    mlx = types.ModuleType("mlx")
    mlx.core = core
    for name in ("mlx_audio", "mlx_audio.lm", "mlx_audio.lm.models"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setitem(sys.modules, "mlx_audio.lm.models.cache", cache)
    monkeypatch.setattr(b, "_machine", dict(BIG))
    monkeypatch.setattr(b, "memory_now", lambda: (20.0, 0.0))
    monkeypatch.setattr(b, "SPEEDS_FILE", tmp_path / "speeds.json")
    monkeypatch.setattr(b, "_synth_cache", {})
    monkeypatch.setattr(b, "_expected", {})
    monkeypatch.setattr(b, "REPORT", b.WebReport())
    b.SKIPPED.clear()


def book(lengths):
    """One passage per length, each saying its own number."""
    return [(f"{n} {frames} " + "x" * 40, 0.01) for n, frames in enumerate(lengths, 1)]


LENGTHS = [30, 3, 12, 8, 40, 2, 25, 9, 9, 17, 5]


def test_together_or_alone_the_same_book_is_written(tmp_path):
    one, many = FakeSynth(1), FakeSynth(4)
    b.render_chapter(one, book(LENGTHS), tmp_path / "one.pcm")
    b.render_chapter(many, book(LENGTHS), tmp_path / "many.pcm")
    assert len(one.alone) == len(LENGTHS) and not many.alone
    assert (tmp_path / "one.pcm").read_bytes() == (tmp_path / "many.pcm").read_bytes()
    assert max(many.model.together) == 4
    assert many.model.together.count(4) > len(many.model.together) / 2        # a finished passage is replaced at once
    assert many.reading_by == 4 and one.reading_by == 1


def test_a_passage_that_never_ends_is_read_again_alone(tmp_path):
    synth = FakeSynth(4)
    lengths = [5, 5000, 7, 6, 4]
    _, seconds, _ = b.render_chapter(synth, book(lengths), tmp_path / "a.pcm")
    assert [t.split()[0] for t in synth.alone] == ["2"]
    assert len(synth.model.together) < 400                                    # it did not hold the others for long
    assert seconds == pytest.approx((5 + 50 + 7 + 6 + 4) * FRAME / 8000 + 5 * 0.01)


def test_short_of_memory_reads_fewer_then_alone(tmp_path):
    synth = FakeSynth(8)
    synth.model.fail_above = 2
    b.render_chapter(synth, book(LENGTHS), tmp_path / "a.pcm")
    assert synth.batch_limit == 2 and not synth.alone                         # 8, 4, then 2: that one works
    broken = FakeSynth(8)
    broken.model.fail_above = 0
    b.render_chapter(broken, book(LENGTHS), tmp_path / "b.pcm")
    assert broken.batch_limit == 1 and len(broken.alone) == len(LENGTHS)      # as before, one by one
    assert (tmp_path / "a.pcm").read_bytes() == (tmp_path / "b.pcm").read_bytes()


@pytest.mark.parametrize("later, fewer", [
    ((20.0, 5.0), False),        # another app's memory went to the disk, there is plenty left: nothing to do
    ((6.0, 0.05), False),
    ((6.0, 0.5), True),          # the disk is being used and the memory is short
    ((2.0, 0.0), True),          # not on the disk yet, but close to it
    ((None, None), False),
])
def test_stays_off_the_disk(tmp_path, monkeypatch, later, fewer):
    synth, calls = FakeSynth(8), []

    def memory():
        calls.append(1)
        return (20.0, 0.0) if len(calls) < 3 else later
    monkeypatch.setattr(b, "memory_now", memory)
    b.render_chapter(synth, book([60] * 60), tmp_path / "a.pcm")
    assert (synth.model.together[len(synth.model.together) // 2] < 8) is fewer
    assert synth.reading_by == 8                      # its speed is that of a reading that began by 8
    assert len(synth.model.together) > 60


def test_a_mac_that_used_its_disk_stays_careful_until_the_next_book(tmp_path, monkeypatch):
    synth, disk = FakeSynth(4), [0.0]

    def memory():                                     # more than two at a time is too much for this Mac
        if synth.model.together and synth.model.together[-1] > 2:
            disk[0] += 0.05
        return 1.5, disk[0]
    monkeypatch.setattr(b, "_machine", dict(SMALL))
    monkeypatch.setattr(b, "memory_now", memory)
    b.render_chapter(synth, book([60] * 40), tmp_path / "a.pcm")
    assert synth.batch_limit == 2
    before = len(synth.model.together)
    b.render_chapter(synth, book([60] * 40), tmp_path / "b.pcm")
    assert max(synth.model.together[before:]) == 2
    synth.new_book()
    assert synth.passages_at_once() == 4


def test_no_new_passage_without_room_for_it(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "_machine", dict(SMALL))
    monkeypatch.setattr(b, "memory_now", lambda: (1.05, 0.0))     # does not move until the first frame is computed
    synth = FakeSynth(16)                                         # as with --batch 16
    b.render_chapter(synth, book([60] * 20), tmp_path / "a.pcm")
    assert synth.model.together[0] == 3               # a fourth would take from the share of macOS


def test_says_so_once_when_one_passage_is_already_too_much(tmp_path, monkeypatch):
    disk = [0.0]

    def memory():
        disk[0] += 0.06
        return 1.0, disk[0]
    monkeypatch.setattr(b, "_machine", dict(SMALL))
    monkeypatch.setattr(b, "memory_now", memory)
    synth = FakeSynth(1)
    for name in ("a", "b"):
        b.render_chapter(synth, book([5] * 10), tmp_path / f"{name}.pcm")
    assert sum("uses its disk" in line for line in b.REPORT.lines) == 1


def test_a_passage_with_nothing_to_say_does_not_slow_the_book(tmp_path):
    synth, script = FakeSynth(4), book(LENGTHS)
    script[4] = ("<br/>", 0.01)
    b.render_chapter(synth, script, tmp_path / "a.pcm")
    assert synth.batch_limit == 16 and set(synth.alone) == {"<br/>"}


def test_stop_does_not_wait_for_the_passages(tmp_path):
    synth = FakeSynth(4)
    b.REPORT.stop = True
    with pytest.raises(b.Stopped):
        b.render_chapter(synth, book([5000] * 6), tmp_path / "a.pcm")
    assert not synth.model.together


def test_a_chapter_stopped_and_resumed_is_whole(tmp_path):
    whole, cut = FakeSynth(4), FakeSynth(4)
    b.render_chapter(whole, book(LENGTHS), tmp_path / "whole.pcm")

    class StopAfterFive(b.Report):
        def progress(self, i, n, minutes, tracker=None):
            if i == 5:
                raise b.Stopped()
    report, b.REPORT = b.REPORT, StopAfterFive()
    with pytest.raises(b.Stopped):
        b.render_chapter(cut, book(LENGTHS), tmp_path / "cut.pcm")
    b.REPORT = report
    assert json.loads((tmp_path / "cut.json").read_text())["done"] == 5
    b.render_chapter(cut, book(LENGTHS), tmp_path / "cut.pcm")
    assert (tmp_path / "cut.pcm").read_bytes() == (tmp_path / "whole.pcm").read_bytes()


def test_how_many_follows_the_free_memory():
    assert b.batch_for(20, 32) == 16
    assert [b.batch_for(free, 16) for free in (6, 3.0, 2.3, 2.1, 1.9)] == [16, 8, 4, 2, 1]
    assert b.batch_for(6, 8) == 4                     # never more on the smallest Macs
    assert b.batch_for(1.0, 8) == 1                   # and one by one when the memory is short
    assert b.batch_for(None, 32) == b.batch_for(20, 0) == 1


def test_estimates_follow_how_the_mac_will_read(monkeypatch):
    alone = b.DEFAULT_SPEEDS["voxtral-4bit"]
    assert b.load_speeds(BIG)["voxtral-4bit"] == round(alone * b.BATCH_GAIN[16], 2)
    b._expected.clear()
    monkeypatch.setattr(b, "memory_now", lambda: (6.0, 0.0))      # 3.5 GB for the model, 2.5 left: one by one
    assert b.load_speeds(BIG)["voxtral-4bit"] == alone
    assert b.load_speeds(SMALL)["voxtral-4bit"] == b.SMALL_MAC_SPEEDS["voxtral-4bit"]    # no gain promised there


def test_a_speed_is_remembered_with_the_passages_at_a_time(monkeypatch):
    b.save_speed(b.speed_name("voxtral-4bit", 1), 2.8)
    b.save_speed(b.speed_name("voxtral-4bit", 16), 9.0)
    speeds = b.load_speeds(BIG)
    assert speeds["voxtral-4bit"] == 9.0 and "voxtral-4bit x16" not in speeds
    b._expected.clear()
    b.SPEEDS_FILE.write_text(json.dumps({"voxtral-4bit": 0.4, "voxtral-4bit x4": 0.6}))
    monkeypatch.setattr(b, "memory_now", lambda: (6.5, 0.0))
    assert b.load_speeds(SMALL)["voxtral-4bit"] == 0.6            # measured on this small Mac: now it counts


def test_time_left_counts_what_is_read_ahead():
    tracker = b.Tracker(10_000)
    tracker.t0 = b.time.time() - 100
    tracker.add(1_000, ahead=1_000)                   # 2,000 characters in 100 s, though only 1,000 are written
    assert tracker.seconds_left() == pytest.approx(400, abs=2)
    assert tracker.percent == 10


def test_one_by_one_is_never_announced_faster_than_together():
    b.save_speed(b.speed_name("voxtral-4bit", 16), 2.0)           # a Mac slower than the M6
    alone = b.load_speeds(BIG, batch=1)["voxtral-4bit"]
    assert alone == pytest.approx(2.0 / b.BATCH_GAIN[16], abs=0.01) and b.load_speeds(BIG, batch=16)["voxtral-4bit"] == 2.0
    b.save_speed("voxtral-4bit", 0.7)
    assert b.load_speeds(BIG, batch=1)["voxtral-4bit"] == 0.7     # measured: no longer deduced


def test_a_short_chapter_does_not_change_the_estimate(tmp_path):
    synth = FakeSynth(16)
    b._synth_cache[("voxtral-4bit", None)] = synth
    before = b.load_speeds(BIG)["voxtral-4bit"]
    b.render_chapter(synth, book([5, 5]), tmp_path / "a.pcm")       # a dedication, a voice sample
    assert synth.reading_by == 2 and b.load_speeds(BIG)["voxtral-4bit"] == before


def test_the_time_announced_does_not_follow_every_change_of_the_memory(monkeypatch):
    before = b.load_speeds(BIG)
    monkeypatch.setattr(b, "memory_now", lambda: (6.0, 0.0))
    assert b.load_speeds(BIG) == before


def test_the_batch_asked_for_is_the_one_estimated():
    assert b.load_speeds(BIG, batch=1)["voxtral-4bit"] == b.DEFAULT_SPEEDS["voxtral-4bit"]
    assert b.speed_name("mlx-community/Voxtral-4B-TTS-2603-mlx-4bit", 16) == "voxtral-4bit x16"


def test_speeds_counted_on_the_audio_serve_until_the_first_new_measure():
    b.SPEEDS_FILE.with_name(b.OLD_SPEEDS).write_text(json.dumps({"pocket": 5.29}))
    assert b.load_speeds(BIG)["pocket"] == 5.29
    b.save_speed("pocket", 6.8)
    assert b.load_speeds(BIG)["pocket"] == 6.8        # replaced, not averaged with another unit


@pytest.mark.skipif(sys.platform != "darwin", reason="reads the memory of a Mac")
def test_the_memory_of_this_mac_is_read(monkeypatch):
    monkeypatch.undo()
    free, swap = b.memory_now()
    assert 0 <= free < b.machine_info()["memory_gb"] and swap >= 0
