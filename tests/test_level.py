"""Passages made one by one come out at the same loudness, and a chapter begun before keeps its own level."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import book2audio as b  # noqa: E402

RATE = 24000


def speech(amplitude, seconds=2.0, silence=1.0):
    t = np.arange(int(RATE * seconds)) / RATE
    voice = amplitude * np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    return np.concatenate([voice, np.zeros(int(RATE * silence))]).astype(np.float32)


def loudness(audio):
    voiced = audio[np.abs(audio) > 1e-3]
    return float(np.sqrt(np.mean(voiced ** 2)))


def test_quiet_and_loud_passages_end_up_alike():
    quiet, loud = b.level(speech(0.05), RATE), b.level(speech(0.5), RATE)
    assert abs(loudness(quiet) / loudness(loud) - 1) < 0.1
    assert abs(loudness(quiet) - b.LEVEL_RMS) < 0.02
    assert np.abs(quiet).max() <= 0.97 and np.abs(loud).max() <= 0.97
    # a long silence after a short sentence does not make it count as quiet
    assert abs(loudness(b.level(speech(0.2, seconds=1, silence=8), RATE)) / loudness(b.level(speech(0.2), RATE)) - 1) < 0.1


def test_a_whisper_is_raised_but_not_beyond_12_db():
    whisper = speech(0.002)
    assert np.allclose(b.level(whisper, RATE), whisper * b.LEVEL_MAX_GAIN)
    assert not b.level(np.zeros(RATE, dtype=np.float32), RATE).any()


class Voice:
    sample_rate, key = RATE, "test"

    def __init__(self, amplitudes):
        self.amplitudes = iter(amplitudes)

    def say(self, text):
        return speech(next(self.amplitudes), seconds=0.5, silence=0)


def test_resume_keeps_the_way_the_chapter_was_begun(tmp_path):
    script = [("Un.", 0.0), ("Deux.", 0.0), ("Trois.", 0.0)]
    pcm = tmp_path / "ch.pcm"
    b.render_chapter(Voice([0.05, 0.5, 0.3]), script, pcm, resume=False)
    passages = np.fromfile(pcm, dtype="<i2").astype(np.float32).reshape(3, -1) / 32767
    assert max(map(loudness, passages)) / min(map(loudness, passages)) < 1.1
    assert json.loads(pcm.with_suffix(".json").read_text())["levelled"] is True

    # a chapter half made by the previous version: the rest is not levelled, so no jump in loudness
    state = json.loads(pcm.with_suffix(".json").read_text())
    raw = speech(0.05, seconds=0.5, silence=0)
    pcm.write_bytes((raw * 32767).astype("<i2").tobytes())
    pcm.with_suffix(".json").write_text(json.dumps({"key": state["key"], "done": 1, "bytes": 2 * len(raw), "rate": RATE}))
    b.render_chapter(Voice([0.05, 0.05]), script, pcm)
    passages = np.fromfile(pcm, dtype="<i2").astype(np.float32).reshape(3, -1) / 32767
    assert all(abs(loudness(p) / loudness(raw) - 1) < 0.05 for p in passages)


def test_a_click_does_not_turn_the_passage_down():
    quiet = speech(0.05, seconds=5, silence=0)
    clicked = quiet.copy()
    clicked[RATE: RATE + RATE // 50] = 0.9            # 20 ms pop, as a model sometimes makes
    clicked[3 * RATE] = 0.95                         # and one sample near full scale
    plain, out = b.level(quiet, RATE), b.level(clicked, RATE)
    rest = np.r_[0:RATE, RATE + RATE // 50:3 * RATE, 3 * RATE + 1:len(out)]
    assert abs(loudness(out[rest]) / loudness(plain[rest]) - 1) < 0.05
    assert loudness(out[rest]) > 1.5 * loudness(quiet[rest])
    assert np.abs(out).max() <= 0.97


def test_a_longer_burst_does_not_turn_a_short_passage_down():
    quiet = speech(0.05, seconds=5, silence=0)
    plain = b.level(quiet, RATE)
    for ms in (60, 100, 200):
        burst = quiet.copy()
        burst[RATE: RATE + RATE * ms // 1000] = 0.9
        out = b.level(burst, RATE)
        rest = np.r_[0:RATE, RATE + RATE * ms // 1000:len(out)]
        assert abs(loudness(out[rest]) / loudness(plain[rest]) - 1) < 0.15, ms
