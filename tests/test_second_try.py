"""A passage with invented words is read again, a few times. Any other passage is written exactly as before."""
import json

import numpy as np
import pytest

import book2audio as b
from test_read_ahead import FRAME, FakeSynth, book, fake_mlx  # noqa: F401  (the fake voice and the fake MLX)

LONG = 110                                            # frames of 0.1 s: eleven seconds, far too long for "2 110"


def short(lengths):
    return [(f"{n} {frames}", 0.01) for n, frames in enumerate(lengths, 1)]


class Rambling(FakeSynth):
    """Invents words in the passages of LONG frames; read again on its own, it says what `second` gives."""

    def __init__(self, batch=4, second=lambda n: np.full(6 * FRAME, n / 100, dtype=np.float32)):
        super().__init__(batch)
        self.second = second

    def say(self, text):
        n, frames = [int(x) for x in text.split()[:2]]
        self.alone.append(text)
        if frames == LONG and (self.size > 1 or self.alone.count(text) > 1):
            return self.second(n)
        return np.full(frames * FRAME, n / 100, dtype=np.float32)


@pytest.fixture(autouse=True)
def few_characters_are_short(monkeypatch):            # the figures of the fake texts are commands, not words to say
    monkeypatch.setattr(FakeSynth, "sample_rate", 1000)
    real = b.too_long
    monkeypatch.setattr(b, "too_long", lambda text, audio, rate: real("x" * len(text), audio, rate))


@pytest.fixture
def journal(monkeypatch):
    lines = []
    monkeypatch.setattr(b.REPORT, "log", lines.append)
    return lines


@pytest.mark.parametrize("batch", [1, 4])
def test_invented_words_are_read_again_and_nothing_else_changes(tmp_path, journal, batch):
    synth, good = Rambling(batch), FakeSynth(batch)
    b.render_chapter(synth, short([5, LONG, 7, 4, LONG, 9]), tmp_path / "a.pcm")
    b.render_chapter(good, short([5, 6, 7, 4, 6, 9]), tmp_path / "b.pcm")
    assert (tmp_path / "a.pcm").read_bytes() == (tmp_path / "b.pcm").read_bytes()
    assert len(synth.alone) == (0 if batch > 1 else 6) + 2 * b.SECOND_TRIES     # only those two
    assert [line for line in journal if "read again" in line] == [
        "   2 passages came out far too long for the text, with words that are not in it: read again"]
    assert json.loads((tmp_path / "a.json").read_text())["done"] == 6


def fails(_):
    raise RuntimeError("no")


@pytest.mark.parametrize("second, kept", [
    (lambda n: np.full(80 * FRAME, n / 100, dtype=np.float32), 80),         # too long again: the shorter of the two
    (lambda n: np.full(120 * FRAME, n / 100, dtype=np.float32), LONG),
    (lambda n: np.zeros(0, dtype=np.float32), LONG),
    (lambda n: None, LONG),
    (fails, LONG),
])
def test_the_better_reading_is_kept(tmp_path, journal, second, kept):
    synth = Rambling(4, second)
    _, seconds, _ = b.render_chapter(synth, short([5, LONG, 7]), tmp_path / "a.pcm")
    assert set(synth.alone) == {f"2 {LONG}"} and len(synth.alone) <= b.SECOND_TRIES
    assert seconds == pytest.approx((5 + kept + 7) * FRAME / 1000 + 3 * 0.01)
    assert not b.SKIPPED and not any("Left out" in line for line in journal)


@pytest.mark.parametrize("lengths, kept", [
    ([5, 100, 6, 3, 90], 6),                          # two still ramble and one is clipped: the middle one is natural
    ([6, 5, None, 0, 7], 6),                          # what gave nothing does not count
    ([7, 5, "fails"], 5),                             # with two left, the shorter
])
def test_the_reading_of_middle_length_is_kept(tmp_path, lengths, kept):
    left = list(lengths)

    def second(n):
        frames = left.pop(0)
        if frames == "fails":
            raise RuntimeError("no")
        return None if frames is None else np.full(frames * FRAME, n / 100, dtype=np.float32)
    with b.ReadAhead(Rambling(4, second), ["1 5", f"2 {LONG}"]) as voice:
        voice.say()
        assert len(voice.say()) == kept * FRAME


def test_stop_during_the_second_reading(tmp_path):
    def stop(_):
        raise b.Stopped
    with pytest.raises(b.Stopped):
        b.render_chapter(Rambling(4, stop), short([5, LONG, 7]), tmp_path / "a.pcm")
    assert json.loads((tmp_path / "a.json").read_text())["done"] == 1          # it is read when the book goes on
    b.render_chapter(Rambling(4), short([5, LONG, 7]), tmp_path / "a.pcm")
    b.render_chapter(FakeSynth(4), short([5, 6, 7]), tmp_path / "b.pcm")
    assert (tmp_path / "a.pcm").read_bytes() == (tmp_path / "b.pcm").read_bytes()


def test_the_other_voices_are_left_alone(tmp_path):
    synth = Rambling(1)
    synth.model_id = "kokoro"
    b.render_chapter(synth, short([5, LONG, 7]), tmp_path / "a.pcm")
    assert len(synth.alone) == 3


def test_the_passages_after_it_get_the_same_random_numbers(monkeypatch):
    import sys
    import types
    state = [np.array([3, 7], dtype=np.uint32)]

    def seed(n):
        state[0] = np.array([n >> 32, n & 0xFFFFFFFF], dtype=np.uint32)
    monkeypatch.setattr(sys.modules["mlx.core"], "random", types.SimpleNamespace(state=state, seed=seed), raising=False)

    def second(n):
        seed(99)                                      # reading uses up random numbers
        return np.full(6 * FRAME, n / 100, dtype=np.float32)
    with b.ReadAhead(Rambling(1, second), [f"2 {LONG}", "3 5"]) as voice:
        assert len(voice.say()) == 6 * FRAME
        assert state[0].tolist() == [3, 7]


@pytest.mark.parametrize("text, seconds, flagged", [          # measured with Voxtral 4-bit (bench/FIDELITE.md)
    ("Trois.", 0.48, False), ("Trois.", 5.76, True), ("Quatre.", 9.2, True), ("Huit.", 4.08, True), ("Dix-huit.", 3.52, True),
    ("—Quand?", 0.96, False), ("Dix-neuf.", 1.2, False), ("1793.", 3.92, False), ("2 decembre 1851.", 3.36, False),
    ("Sncf.", 2.32, False), ("A, B, C, D.", 2.96, False), ("Oh! oh! oh!", 2.4, False), ("x" * 195, 16.88, False),
    ("x" * 349, 24.24, False), ("x" * 350, 35.0, False),      # the slowest voice: 10 characters a second
])
def test_what_counts_as_too_long(text, seconds, flagged, monkeypatch):
    monkeypatch.undo()
    assert b.too_long(text, np.zeros(int(seconds * 24000)), 24000) is flagged
