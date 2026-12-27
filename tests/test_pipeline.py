"""The audio pipeline with a fake voice: passages to raw audio, resuming, encoding, the .m4b, and a whole book."""
import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
import imageio_ffmpeg
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import book2audio as b  # noqa: E402
import pdf_fixtures  # noqa: E402

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
RATE = 8000          # low rate: short files, fast encodes, still real audio


class FakeVoice:
    """Stands in for a voice model: a short tone per passage, its pitch and length taken from the text,
    so the same text always gives the same samples. Can stop the job at a given passage, as the page does."""

    def __init__(self, key="fake|estelle", stop_at=None, rate=RATE):
        self.key, self.stop_at, self.sample_rate = key, stop_at, rate
        self.said: list[str] = []

    def say(self, text):
        if self.stop_at is not None and len(self.said) + 1 == self.stop_at:
            self.stop_at = None
            raise b.Stopped()
        self.said.append(text)
        seconds = 0.05 + 0.0008 * len(text)
        freq = 200 + sum(map(ord, text)) % 300            # not hash(): it changes from one run to the next
        t = np.arange(int(seconds * self.sample_rate)) / self.sample_rate
        return (0.05 + 0.002 * (len(text) % 50)) * np.sin(2 * math.pi * freq * t).astype(np.float32)


class Recorder(b.Report):
    """Keeps every message sent from the test's own thread instead of printing it.

    Other test files leave page servers running in daemon threads, whose fake jobs keep
    calling b.REPORT: their messages land here too and must not count."""

    def __init__(self):
        self.logs, self.plans, self.chapters, self.steps, self.loads = [], [], [], [], []
        self.thread = threading.get_ident()

    def _mine(self):
        return threading.get_ident() == self.thread

    def log(self, message):
        if self._mine():
            self.logs.append(message)

    def progress(self, i, n, minutes, tracker=None):
        if self._mine():
            self.steps.append((i, n, minutes, tracker.percent if tracker else None))

    def plan(self, chapters):
        if self._mine():
            self.plans.append(chapters)

    def chapter(self, n, finished=False):
        if self._mine():
            self.chapters.append((n, finished))

    def loading(self, seconds, tracker, ready=False):
        if self._mine():
            self.loads.append((seconds, ready))


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    """Nothing reaches the real home folder, iCloud or the voice models; ffmpeg is the one CI installs."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(b, "SPEEDS_FILE", home / "Audiobooks" / ".speeds.json")
    monkeypatch.setattr(b, "LOAD_FILE", home / "Audiobooks" / ".load_times.json")
    monkeypatch.setattr(b, "QUEUE_FILE", home / "Audiobooks" / ".queue.json")
    monkeypatch.setattr(b, "TIMINGS_FILE", home / "Audiobooks" / ".timings.json")
    monkeypatch.setattr(b, "ICLOUD", home / "Library/Mobile Documents/com~apple~CloudDocs")
    monkeypatch.setattr(b, "_ffmpeg", [FFMPEG])
    monkeypatch.setattr(b, "_synth_cache", {})
    report = Recorder()
    monkeypatch.setattr(b, "REPORT", report)
    return report


SENTENCE = "Le fleuve montait doucement sous le pont de pierre, et personne ne regardait. "


def script_of(n=6):
    chapter = b.Chapter("Chapitre premier", [SENTENCE * (2 + i % 3) for i in range(n)])
    return b.build_script(chapter, read_title=True, language="fr")


def ffmpeg_info(path: Path) -> str:
    return subprocess.run([FFMPEG, "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr


def m4b_chapters(path: Path) -> list[dict]:
    """The chapter markers of an audiobook file, as ffmpeg reads them back."""
    out = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-f", "ffmetadata", "-"],
                         capture_output=True, text=True, check=True).stdout
    chapters = []
    for block in out.split("[CHAPTER]")[1:]:
        fields = {}
        for line in re.split(r"(?<!\\)\n", block):
            key, sep, value = line.partition("=")
            if sep and key in ("TIMEBASE", "START", "END", "title"):
                fields[key] = value if key != "title" else re.sub(r"\\(.)", r"\1", value, flags=re.S)
        num, den = fields["TIMEBASE"].split("/")
        scale = int(num) / int(den)
        chapters.append({"title": fields.get("title", ""), "start": int(fields["START"]) * scale,
                         "end": int(fields["END"]) * scale})
    return chapters


@pytest.fixture(scope="session")
def cover_png(tmp_path_factory):
    path = tmp_path_factory.mktemp("cover") / "cover.png"
    subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=32x32", "-frames:v", "1", str(path)], check=True)
    return path.read_bytes()


def write_pcm(path: Path, seconds: float, freq=330) -> None:
    t = np.arange(int(seconds * RATE)) / RATE
    (0.3 * np.sin(2 * math.pi * freq * t) * 32767).astype("<i2").tofile(path)


# --------------------------------------------------------------------------
# render_chapter: passage by passage, and picking up where it stopped
# --------------------------------------------------------------------------
def test_render_writes_every_passage_and_its_pauses(tmp_path):
    script = script_of()
    pcm = tmp_path / "ch.pcm"
    voice = FakeVoice()
    total, this_run, rate = b.render_chapter(voice, script, pcm)
    assert voice.said == [text for text, _ in script]
    assert rate == RATE and total == this_run
    # the file is exactly the voice plus each pause: nothing lost, nothing doubled
    expected = sum(len(FakeVoice().say(text)) + int(pause * RATE) for text, pause in script)
    assert pcm.stat().st_size == 2 * expected
    assert total == pytest.approx(expected / RATE)
    state = json.loads(pcm.with_suffix(".json").read_text())
    assert state["done"] == len(script) and state["bytes"] == pcm.stat().st_size and state["rate"] == RATE


@pytest.mark.parametrize("k", [1, 3, 5])
def test_resume_after_stop_gives_the_same_audio(tmp_path, k, sandbox):
    script = script_of()
    whole = tmp_path / "whole.pcm"
    b.render_chapter(FakeVoice(), script, whole)

    cut = tmp_path / "cut.pcm"
    with pytest.raises(b.Stopped):                   # the user pauses while passage k+1 is being read
        b.render_chapter(FakeVoice(stop_at=k + 1), script, cut)
    state = json.loads(cut.with_suffix(".json").read_text())
    assert state["done"] == k and cut.stat().st_size == state["bytes"]   # the position of the last finished passage

    second = FakeVoice()
    tracker = b.Tracker(b.script_chars(script))
    total, this_run, _ = b.render_chapter(second, script, cut, tracker)
    assert second.said == [text for text, _ in script[k:]]       # only what was left is read again
    assert cut.read_bytes() == whole.read_bytes()
    assert this_run < total
    assert tracker.done == b.script_chars(script) and tracker.percent == 100
    assert any(f"continuing at passage {k + 1}" in m for m in sandbox.logs)


def test_passage_cut_mid_write_is_dropped(tmp_path):
    script = script_of()
    whole = tmp_path / "whole.pcm"
    b.render_chapter(FakeVoice(), script, whole)

    cut = tmp_path / "cut.pcm"
    with pytest.raises(b.Stopped):
        b.render_chapter(FakeVoice(stop_at=4), script, cut)
    with open(cut, "ab") as f:                        # the Mac went to sleep half way through passage 4
        f.write(b"\x11\x22" * 777)
    b.render_chapter(FakeVoice(), script, cut)
    assert cut.read_bytes() == whole.read_bytes()


def test_shorter_audio_than_saved_starts_over(tmp_path):
    script = script_of()
    pcm = tmp_path / "ch.pcm"
    with pytest.raises(b.Stopped):
        b.render_chapter(FakeVoice(stop_at=4), script, pcm)
    with open(pcm, "r+b") as f:                       # the audio lost its end: the saved position cannot be trusted
        f.truncate(100)
    voice = FakeVoice()
    b.render_chapter(voice, script, pcm)
    assert len(voice.said) == len(script)


def test_another_voice_starts_the_chapter_again(tmp_path):
    script = script_of()
    pcm = tmp_path / "ch.pcm"
    with pytest.raises(b.Stopped):
        b.render_chapter(FakeVoice(stop_at=3), script, pcm)
    other = FakeVoice(key="fake|juergen")
    b.render_chapter(other, script, pcm)
    assert len(other.said) == len(script)            # never half one voice, half another
    fresh = tmp_path / "fresh.pcm"
    b.render_chapter(FakeVoice(key="fake|juergen"), script, fresh)
    assert pcm.read_bytes() == fresh.read_bytes()


def test_changed_text_starts_the_chapter_again(tmp_path):
    pcm = tmp_path / "ch.pcm"
    with pytest.raises(b.Stopped):
        b.render_chapter(FakeVoice(stop_at=3), script_of(6), pcm)
    voice = FakeVoice()
    b.render_chapter(voice, script_of(7), pcm)       # e.g. read again with --plain or another title setting
    assert len(voice.said) == len(script_of(7))


@pytest.mark.parametrize("damage", ["garbage", "missing key", "no state"])
def test_damaged_state_starts_over(tmp_path, damage):
    script = script_of()
    pcm = tmp_path / "ch.pcm"
    with pytest.raises(b.Stopped):
        b.render_chapter(FakeVoice(stop_at=3), script, pcm)
    state = pcm.with_suffix(".json")
    if damage == "garbage":
        state.write_text("{not json")
    elif damage == "missing key":
        state.write_text(json.dumps({"key": "x"}))
    else:
        state.unlink()
    voice = FakeVoice()
    b.render_chapter(voice, script, pcm)
    assert len(voice.said) == len(script)
    whole = tmp_path / "whole.pcm"
    b.render_chapter(FakeVoice(), script, whole)
    assert pcm.read_bytes() == whole.read_bytes()


def test_resume_off_reads_everything_again(tmp_path):
    script = script_of()
    pcm = tmp_path / "ch.pcm"
    b.render_chapter(FakeVoice(), script, pcm)
    size = pcm.stat().st_size
    voice = FakeVoice()
    b.render_chapter(voice, script, pcm, resume=False)
    assert len(voice.said) == len(script) and pcm.stat().st_size == size   # rewritten, not appended


def test_finished_chapter_is_not_read_again(tmp_path):
    script = script_of()
    pcm = tmp_path / "ch.pcm"
    first = b.render_chapter(FakeVoice(), script, pcm)
    voice = FakeVoice()
    again = b.render_chapter(voice, script, pcm)
    assert voice.said == [] and again[0] == pytest.approx(first[0]) and again[1] == 0


def test_state_is_saved_after_each_passage_and_atomically(tmp_path, monkeypatch):
    script = script_of()
    folder = tmp_path / "book"                       # away from the sandbox's home folder
    folder.mkdir()
    pcm = folder / "ch.pcm"
    state = pcm.with_suffix(".json")
    seen = []

    class Checking(Recorder):
        def progress(self, i, n, minutes, tracker=None):
            if not self._mine():
                return
            # when a passage is reported, its position is already on disk, whole, with no temp file left over
            saved = json.loads(state.read_text())
            seen.append(saved["done"])
            assert saved["bytes"] == pcm.stat().st_size
            assert sorted(p.name for p in folder.iterdir()) == ["ch.json", "ch.pcm"]
    monkeypatch.setattr(b, "REPORT", Checking())
    b.render_chapter(FakeVoice(), script, pcm)
    assert seen == list(range(1, len(script) + 1))


def test_crash_while_saving_the_position_keeps_the_previous_one(tmp_path, monkeypatch):
    script = script_of()
    pcm = tmp_path / "ch.pcm"
    real = Path.write_text
    calls = []

    def flaky(self, data, *a, **k):
        if self.parent == tmp_path:                  # the position (or its temp copy) is the only text written here
            calls.append(1)
            if len(calls) == 3:                      # the disk fills up while the third position is written
                real(self, data[: len(data) // 2], *a, **k)
                raise OSError("No space left on device")
        return real(self, data, *a, **k)
    monkeypatch.setattr(Path, "write_text", flaky)
    with pytest.raises(OSError):
        b.render_chapter(FakeVoice(), script, pcm)
    monkeypatch.setattr(Path, "write_text", real)
    assert json.loads(pcm.with_suffix(".json").read_text())["done"] == 2
    voice = FakeVoice()
    b.render_chapter(voice, script, pcm)
    assert voice.said == [text for text, _ in script[2:]]
    whole = tmp_path / "whole.pcm"
    b.render_chapter(FakeVoice(), script, whole)
    assert pcm.read_bytes() == whole.read_bytes()


def test_passages_are_clipped_not_wrapped(tmp_path):
    """A voice that overshoots full scale must not wrap around to the other sign (a loud crack)."""
    class Loud(FakeVoice):
        def say(self, text):
            return np.full(800, 3.0, dtype=np.float32)
    pcm = tmp_path / "ch.pcm"
    b.render_chapter(Loud(), [("Bonjour.", 0.0)], pcm)
    samples = np.fromfile(pcm, dtype="<i2")
    assert samples.min() > 0


def test_progress_reports_every_passage_in_minutes(tmp_path, sandbox):
    script = script_of()
    pcm = tmp_path / "ch.pcm"
    total, _, _ = b.render_chapter(FakeVoice(), script, pcm, b.Tracker(b.script_chars(script)))
    assert [s[0] for s in sandbox.steps] == list(range(1, len(script) + 1))
    assert all(s[1] == len(script) for s in sandbox.steps)
    minutes = [s[2] for s in sandbox.steps]
    assert minutes == sorted(minutes) and minutes[-1] == pytest.approx(total / 60)
    assert sandbox.steps[-1][3] == 100


# --------------------------------------------------------------------------
# encode: raw audio to the file the user keeps
# --------------------------------------------------------------------------
@pytest.mark.parametrize("fmt", ["m4a", "mp3", "wav"])
def test_encode_each_format(tmp_path, fmt):
    tmp_path = tmp_path / "out"                      # away from the sandbox's home folder
    tmp_path.mkdir()
    pcm = tmp_path / ".tmp-01.pcm"
    write_pcm(pcm, 2.5)
    pcm.with_suffix(".json").write_text("{}")
    target = tmp_path / f"01 - Chapitre.{fmt}"
    b.encode(pcm, RATE, target, {"title": "Le départ", "album": "Livre", "artist": "", "track": "1"})
    assert target.exists() and target.stat().st_size > 1000
    assert b.audio_seconds(target) == pytest.approx(2.5, abs=0.12)
    assert not pcm.exists() and not pcm.with_suffix(".json").exists()     # the raw audio is gone once the file is whole
    assert [p.name for p in tmp_path.iterdir()] == [target.name]
    if fmt != "wav":
        assert "Le départ" in ffmpeg_info(target)


def test_encode_wav_keeps_the_samples(tmp_path):
    pcm = tmp_path / "a.pcm"
    write_pcm(pcm, 1.0)
    raw = np.fromfile(pcm, dtype="<i2")
    target = tmp_path / "a.wav"
    b.encode(pcm, RATE, target, {})
    data, rate = sf.read(str(target), dtype="int16")
    assert rate == RATE and np.array_equal(data, raw)


def test_encode_failure_leaves_no_file_and_keeps_the_raw_audio(tmp_path, monkeypatch):
    """ffmpeg dies half way: no chapter file may look finished, and the work done is not thrown away."""
    fake = tmp_path / "ffmpeg"
    fake.write_text('#!/bin/sh\nfor last; do :; done\necho half > "$last"\nexit 1\n')
    fake.chmod(0o755)
    monkeypatch.setattr(b, "_ffmpeg", [str(fake)])
    pcm = tmp_path / ".tmp-01.pcm"
    write_pcm(pcm, 1.0)
    pcm.with_suffix(".json").write_text("{}")
    target = tmp_path / "01 - Chapitre.m4a"
    with pytest.raises(subprocess.CalledProcessError):
        b.encode(pcm, RATE, target, {"title": "x"})
    assert not target.exists()                       # run_book would otherwise skip it as already done
    assert pcm.exists() and pcm.with_suffix(".json").exists()

    monkeypatch.setattr(b, "_ffmpeg", [FFMPEG])
    b.encode(pcm, RATE, target, {"title": "x"})      # the next try finishes the job
    assert b.audio_seconds(target) == pytest.approx(1.0, abs=0.12)


def test_audio_seconds_on_a_file_that_is_not_audio(tmp_path):
    bad = tmp_path / "bad.m4a"
    bad.write_bytes(b"not audio at all")
    with pytest.raises(RuntimeError, match="bad.m4a"):
        b.audio_seconds(bad)


# --------------------------------------------------------------------------
# build_m4b: one file with chapter markers
# --------------------------------------------------------------------------
def chapter_files(folder: Path, lengths, titles=None):
    files = []
    for i, seconds in enumerate(lengths, 1):
        pcm = folder / f".tmp-{i:02d}.pcm"
        write_pcm(pcm, seconds, freq=220 + 40 * i)
        target = folder / f"{i:02d}.m4a"
        b.encode(pcm, RATE, target, {})
        files.append(((titles or [f"Chapitre {i}"] * len(lengths))[i - 1], target))
    return files


def book_named(title="La Maison du quai", author="Jeanne Exemple"):
    return b.Book(title, author, "fr", [])


def test_m4b_chapter_markers(tmp_path):
    lengths = [1.0, 2.5, 1.5]
    files = chapter_files(tmp_path, lengths, ["Un", "Deux", "Trois"])
    target = tmp_path / "book.m4b"
    b.build_m4b(files, target, book_named())
    marks = m4b_chapters(target)
    assert [m["title"] for m in marks] == ["Un", "Deux", "Trois"]
    assert marks[0]["start"] == 0
    for before, after in zip(marks, marks[1:]):      # one after the other, no gap, no overlap
        assert after["start"] == before["end"]
    for mark, seconds in zip(marks, lengths):
        assert mark["end"] - mark["start"] == pytest.approx(seconds, abs=0.12)
    assert b.audio_seconds(target) == pytest.approx(sum(lengths), abs=0.3)
    info = ffmpeg_info(target)
    assert "La Maison du quai" in info and "Jeanne Exemple" in info


def test_m4b_chapters_are_read_back(tmp_path, monkeypatch):
    # what the page's player shows: the titles as written, and where each chapter starts
    monkeypatch.setattr(b, "_ffmpeg", [FFMPEG])
    files = chapter_files(tmp_path, [1.0, 0.8], ["Le départ", "Deux = b;c"])
    target = tmp_path / "book.m4b"
    b.build_m4b(files, target, book_named())
    marks = b.m4b_chapters(target)
    assert [m["title"] for m in marks] == ["Le départ", "Deux = b;c"]
    assert marks[0]["start"] == 0 and marks[1]["start"] == pytest.approx(1.0, abs=0.12)
    bad = tmp_path / "bad.m4b"
    bad.write_bytes(b"not audio at all")
    assert b.m4b_chapters(bad) == []
    monkeypatch.setattr(b, "_ffmpeg", [None])
    assert b.m4b_chapters(target) == []
    monkeypatch.setattr(b, "_ffmpeg", [str(tmp_path / "no-ffmpeg")])
    assert b.m4b_chapters(target) == []


def m4b_tags(path: Path) -> dict[str, str]:
    """The tags of an audiobook file, from the ffmetadata header ffmpeg reads back."""
    out = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-f", "ffmetadata", "-"],
                         capture_output=True, text=True, check=True).stdout
    tags = {}
    for line in re.split(r"(?<!\\)\n", out.split("[CHAPTER]")[0])[1:]:
        key, sep, value = line.partition("=")
        if sep:
            tags[key] = re.sub(r"\\(.)", r"\1", value, flags=re.S)
    return tags


def test_m4b_tags_carry_series_volume_summary_and_year(tmp_path):
    files = chapter_files(tmp_path, [0.6, 0.6], ["Un", "Deux"])
    target = tmp_path / "book.m4b"
    summary = "Hari Seldon prévoit la chute de l'Empire. " * 12
    book = b.Book("Fondation et Empire", "Isaac Asimov", "fr", [], series="Fondation", volume="2", summary=summary.strip(), year="1952")
    b.build_m4b(files, target, book)
    tags = m4b_tags(target)
    assert tags["show"] == "Fondation" and tags["grouping"] == "Fondation #2"
    assert tags["episode_id"] == "2" and tags["track"].split("/")[0] == "2"
    assert tags["date"] == "1952" and tags["comment"] == summary.strip() and tags["synopsis"] == summary.strip()
    assert tags["album"] == "Fondation et Empire" and tags["album_artist"] == "Isaac Asimov"
    assert len(tags["description"]) <= 256 and tags["description"].endswith("…")
    assert [m["title"] for m in m4b_chapters(target)] == ["Un", "Deux"]


def test_m4b_tags_with_special_characters_and_a_fractional_volume(tmp_path):
    files = chapter_files(tmp_path, [0.6])
    target = tmp_path / "book.m4b"
    book = b.Book("T", "A", "fr", [], series="A = B ; C # D", volume="1.5", summary="Un ; deux # trois = quatre \\ fin")
    b.build_m4b(files, target, book)
    tags = m4b_tags(target)
    assert tags["show"] == "A = B ; C # D" and tags["grouping"] == "A = B ; C # D #1.5"
    assert tags["episode_id"] == "1.5" and "track" not in tags      # trkn holds whole numbers only
    assert tags["comment"] == "Un ; deux # trois = quatre \\ fin"


def test_m4b_tags_of_a_book_without_extras(tmp_path):
    files = chapter_files(tmp_path, [0.6])
    target = tmp_path / "book.m4b"
    b.build_m4b(files, target, book_named())
    tags = m4b_tags(target)
    assert not {"show", "grouping", "date", "comment", "episode_id"} & set(tags)
    assert (tags["title"], tags["artist"], tags["album"]) == ("La Maison du quai", "Jeanne Exemple", "La Maison du quai")
    assert set(b.book_tags(book_named())) == {"title", "artist", "album_artist", "album", "genre"}


def test_book_tags_short_description():
    tags = b.book_tags(b.Book("T", "A", "fr", [], summary="x" * 600))
    assert len(tags["description"]) <= 256 and tags["comment"] == "x" * 600


def test_m4b_titles_with_special_characters(tmp_path):
    titles = ["A = B ; C # D", "Back\\slash", "Été « déjà » — l'été", "100 % #1"]
    files = chapter_files(tmp_path, [0.6] * len(titles), titles)
    target = tmp_path / "book.m4b"
    b.build_m4b(files, target, book_named("Titre = ; # spécial", "O'Brien"))
    assert [m["title"] for m in m4b_chapters(target)] == titles
    assert "Titre = ; # spécial" in ffmpeg_info(target)


def test_m4b_from_a_folder_with_a_quote_in_its_name(tmp_path):
    folder = tmp_path / "L'Étranger"
    folder.mkdir()
    files = chapter_files(folder, [0.7, 0.7])
    target = folder / "L'Étranger.m4b"
    b.build_m4b(files, target, book_named("L'Étranger"))
    assert len(m4b_chapters(target)) == 2


def test_m4b_with_cover(tmp_path, cover_png):
    files = chapter_files(tmp_path, [0.8, 0.8])
    cover = tmp_path / "cover.png"
    cover.write_bytes(cover_png)
    target = tmp_path / "book.m4b"
    b.build_m4b(files, target, book_named(), cover)
    info = ffmpeg_info(target)
    assert "attached pic" in info
    assert len(m4b_chapters(target)) == 2


def test_m4b_with_broken_cover_is_still_made(tmp_path):
    files = chapter_files(tmp_path, [0.8, 0.8])
    cover = tmp_path / "cover.jpg"
    cover.write_bytes(b"\xff\xd8 this is not a picture")
    target = tmp_path / "book.m4b"
    b.build_m4b(files, target, book_named(), cover)
    assert "attached pic" not in ffmpeg_info(target)
    assert [m["title"] for m in m4b_chapters(target)] == ["Chapitre 1", "Chapitre 2"]
    assert b.audio_seconds(target) == pytest.approx(1.6, abs=0.3)


# --------------------------------------------------------------------------
# run_book: a whole book, with a fake voice
# --------------------------------------------------------------------------
def make_epub(path: Path, titles, cover: bytes = b"", title="Le Livre", author="Auteur"):
    text = "<p>" + SENTENCE * 8 + "</p>"
    items = "".join(f'<item id="c{i}" href="c{i}.xhtml" media-type="application/xhtml+xml"/>' for i in range(len(titles)))
    if cover:
        items += '<item id="cover" href="cover.png" media-type="image/png" properties="cover-image"/>'
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml", '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                   '<rootfiles><rootfile full-path="book.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        z.writestr("book.opf", '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
                   f'<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>{title}</dc:title><dc:creator>{author}</dc:creator>'
                   f'<dc:language>fr</dc:language></metadata><manifest>{items}</manifest><spine>'
                   + "".join(f'<itemref idref="c{i}"/>' for i in range(len(titles))) + '</spine></package>')
        for i, t in enumerate(titles):
            z.writestr(f"c{i}.xhtml", f"<html><body><h1>{t}</h1>{text}{text}</body></html>")
        if cover:
            z.writestr("cover.png", cover)
    return b.open_book(path, 500)


def visible(folder: Path) -> list[Path]:
    """The files Finder shows: not the hidden record of what made each chapter."""
    return [p for p in folder.iterdir() if not p.name.startswith(".")]


def make_args(**over):
    args = argparse.Namespace(model="pocket", voice=None, speed=1.0, lang_code=None, format="m4a", no_m4b=False,
                              iphone=False, no_titles=False, plain=False)
    for k, v in over.items():
        setattr(args, k, v)
    return args


@pytest.fixture
def voices(monkeypatch):
    """Every voice run_book asks for, in order."""
    made = []

    def fake_make_synth(args, language):
        voice = FakeVoice(key=f"fake|{args.voice}|{language}", stop_at=fake_make_synth.stop_at)
        fake_make_synth.stop_at = None
        made.append((voice, language))
        return voice
    fake_make_synth.stop_at = None
    monkeypatch.setattr(b, "make_synth", fake_make_synth)
    fake_make_synth.made = made
    return fake_make_synth


TITLES = ["Le départ", "La lettre", "Le fleuve"]


def test_whole_book_to_m4b(tmp_path, voices, sandbox, cover_png):
    book = make_epub(tmp_path / "book.epub", TITLES, cover_png)
    out = tmp_path / "out"
    b.run_book(book, [1, 2, 3], "fr", make_args(), out)
    names = sorted(p.name for p in out.iterdir() if p.suffix in (".m4a", ".m4b"))   # a cover image may sit beside them
    assert names == ["01 - Le départ.m4a", "02 - La lettre.m4a", "03 - Le fleuve.m4a", "Le Livre.m4b"]
    assert not list(out.glob(".tmp-*"))              # no raw audio or position left behind
    assert [m["title"] for m in m4b_chapters(out / "Le Livre.m4b")] == TITLES
    assert "attached pic" in ffmpeg_info(out / "Le Livre.m4b")
    assert len(voices.made) == 1 and voices.made[0][1] == "fr"       # one voice for the whole book
    # the chapter titles are read aloud first
    said = voices.made[0][0].said
    assert said[0].startswith("Le départ")
    # the page is told the plan, then each chapter as it starts and ends
    assert len(sandbox.plans) == 1
    assert [(c["n"], c["title"], c["chars"], c["done"]) for c in sandbox.plans[0]] == \
        [(n, t, book.chapters[n - 1].chars, False) for n, t in enumerate(TITLES, 1)]
    # a chapter is encoded while the next one is read, so it is finished once that one has started
    events = sandbox.chapters
    assert sorted(events) == [(1, False), (1, True), (2, False), (2, True), (3, False), (3, True)]
    assert [n for n, done in events if not done] == [1, 2, 3] and [n for n, done in events if done] == [1, 2, 3]
    assert all(events.index((n, False)) < events.index((n, True)) for n in (1, 2, 3))
    assert sandbox.steps[-1][3] == 100
    assert any("Audiobook written" in m and "3 of 3" in m for m in sandbox.logs)


def test_chapter_files_carry_their_tags(tmp_path, voices):
    book = make_epub(tmp_path / "book.epub", TITLES, author="Jeanne Exemple")
    out = tmp_path / "out"
    b.run_book(book, [2], "fr", make_args(no_m4b=True), out)
    info = ffmpeg_info(out / "02 - La lettre.m4a")
    assert "La lettre" in info and "Le Livre" in info and "Jeanne Exemple" in info
    assert not list(out.glob("*.m4b"))


def test_chapters_already_done_are_skipped(tmp_path, voices, sandbox, monkeypatch):
    book = make_epub(tmp_path / "book.epub", TITLES)
    out = tmp_path / "out"
    b.run_book(book, [1, 3], "fr", make_args(), out)
    assert [m["title"] for m in m4b_chapters(out / "Le Livre.m4b")] == ["Le départ", "Le fleuve"]
    first = (out / "01 - Le départ.m4a").stat().st_mtime_ns

    sandbox.plans.clear()
    b.run_book(book, [1, 2, 3], "fr", make_args(), out)
    assert (out / "01 - Le départ.m4a").stat().st_mtime_ns == first       # not read again
    assert [c["done"] for c in sandbox.plans[0]] == [True, False, True]
    assert any("already done, skipping" in m and "Le départ" in m for m in sandbox.logs)
    second_voice = voices.made[1][0]
    assert second_voice.said[0].startswith("La lettre")
    # the audiobook now holds the three chapters, in the book's order
    assert [m["title"] for m in m4b_chapters(out / "Le Livre.m4b")] == TITLES


def test_nothing_left_to_read_loads_no_voice(tmp_path, voices, sandbox):
    book = make_epub(tmp_path / "book.epub", TITLES)
    out = tmp_path / "out"
    b.run_book(book, [1, 2], "fr", make_args(), out)
    m4b = out / "Le Livre.m4b"
    m4b.unlink()
    sandbox.loads.clear()
    b.run_book(book, [1, 2], "fr", make_args(), out)
    assert len(voices.made) == 1                     # the model is not even loaded
    assert sandbox.loads == []
    assert m4b.exists() and len(m4b_chapters(m4b)) == 2


def test_stopped_book_resumes_to_the_same_files(tmp_path, voices):
    book = make_epub(tmp_path / "book.epub", TITLES)
    whole = tmp_path / "whole"
    b.run_book(book, [1, 2, 3], "fr", make_args(format="wav"), whole)

    out = tmp_path / "out"
    passages_1 = len(b.build_script(book.chapters[0], True, "fr"))
    voices.stop_at = passages_1 + 2                  # stopped during the second passage of chapter 2
    with pytest.raises(b.Stopped):
        b.run_book(book, [1, 2, 3], "fr", make_args(format="wav"), out)
    assert (out / "01 - Le départ.wav").exists() and not (out / "02 - La lettre.wav").exists()
    assert (out / ".tmp-02.pcm").exists() and json.loads((out / ".tmp-02.json").read_text())["done"] == 1

    b.run_book(book, [1, 2, 3], "fr", make_args(format="wav"), out)
    resumed = voices.made[-1][0].said
    assert resumed[0] == b.build_script(book.chapters[1], True, "fr")[1][0]     # passage 2 of chapter 2, not the title
    for name in ("01 - Le départ.wav", "02 - La lettre.wav", "03 - Le fleuve.wav"):
        assert (out / name).read_bytes() == (whole / name).read_bytes()
    assert not list(out.glob(".tmp-*"))


def test_iphone_copy_goes_to_icloud(tmp_path, voices, sandbox):
    b.ICLOUD.mkdir(parents=True)
    book = make_epub(tmp_path / "book.epub", TITLES[:2])
    out = tmp_path / "out"
    b.run_book(book, [1, 2], "fr", make_args(iphone=True), out)
    copy = b.ICLOUD / "Audiobooks" / "Le Livre.m4b"
    assert copy.read_bytes() == (out / "Le Livre.m4b").read_bytes()
    assert any("Copied to iCloud Drive" in m for m in sandbox.logs)
    b.run_book(book, [1, 2], "fr", make_args(iphone=True), out)      # a second time: the folder is already there
    assert copy.exists()


def test_iphone_without_icloud_says_so(tmp_path, voices, sandbox):
    book = make_epub(tmp_path / "book.epub", TITLES[:1])
    out = tmp_path / "out"
    b.run_book(book, [1], "fr", make_args(iphone=True), out)
    assert not b.ICLOUD.exists()
    assert any("iCloud Drive is not enabled" in m for m in sandbox.logs)
    assert (out / "Le Livre.m4b").exists()


@pytest.mark.parametrize("fmt", ["mp3", "wav"])
def test_other_formats_make_no_m4b(tmp_path, voices, sandbox, fmt):
    book = make_epub(tmp_path / "book.epub", TITLES[:2])
    out = tmp_path / "out"
    b.run_book(book, [1, 2], "fr", make_args(format=fmt, iphone=True), out)
    assert sorted(p.name for p in visible(out)) == [f"01 - Le départ.{fmt}", f"02 - La lettre.{fmt}"]
    assert any("needs the m4a format" in m for m in sandbox.logs)
    for p in visible(out):
        assert b.audio_seconds(p) > 1


def test_without_ffmpeg_writes_wav(tmp_path, voices, sandbox, monkeypatch):
    monkeypatch.setattr(b, "_ffmpeg", [None])
    book = make_epub(tmp_path / "book.epub", TITLES[:1])
    out = tmp_path / "out"
    b.run_book(book, [1], "fr", make_args(), out)
    assert [p.name for p in visible(out)] == ["01 - Le départ.wav"]
    assert any("ffmpeg not found" in m for m in sandbox.logs)
    data, rate = sf.read(str(out / "01 - Le départ.wav"))
    assert rate == RATE and len(data) > RATE


def test_titles_not_read_when_asked(tmp_path, voices):
    book = make_epub(tmp_path / "book.epub", TITLES[:1])
    b.run_book(book, [1], "fr", make_args(no_titles=True, no_m4b=True), tmp_path / "out")
    assert not voices.made[0][0].said[0].startswith("Le départ")
    assert voices.made[0][0].said[0].startswith("Le fleuve montait")


def test_titles_unsafe_for_file_names(tmp_path, voices):
    book = make_epub(tmp_path / "book.epub", ["Partie 1/2 : « Où ? »", "Fin*"], title="Livre: 1/2")
    out = tmp_path / "out"
    b.run_book(book, [1, 2], "fr", make_args(), out)
    assert sorted(p.name for p in visible(out)) == ["01 - Partie 1 2 « Où ».m4a", "02 - Fin.m4a", "Livre 1 2.m4b"]
    m4b = out / "Livre 1 2.m4b"
    assert [m["title"] for m in m4b_chapters(m4b)] == ["Partie 1/2 : « Où ? »", "Fin*"]   # the real titles in the player


def test_pdf_book_end_to_end(tmp_path, voices, sandbox):
    path = tmp_path / "book.pdf"
    pdf_fixtures.make(str(path), outline=True, chapters=2)
    book = b.open_book(path, 500)
    out = tmp_path / "out"
    b.run_book(book, [1, 2], book.language, make_args(), out)
    m4b = out / f"{b.safe_name(book.title)}.m4b"
    assert [m["title"] for m in m4b_chapters(m4b)] == [c.title for c in book.chapters]
    assert voices.made[0][1] == "fr"
    assert book.cover                                # the first page of the PDF is its cover
    assert "attached pic" in ffmpeg_info(m4b)


def test_run_book_remembers_the_load_time_in_the_sandbox(tmp_path, voices):
    book = make_epub(tmp_path / "book.epub", TITLES[:1])
    b.run_book(book, [1], "fr", make_args(no_m4b=True), tmp_path / "out")
    assert "pocket" in json.loads(b.LOAD_FILE.read_text())
    assert not b.SPEEDS_FILE.exists()                # a few seconds of audio say nothing about this Mac's speed


# --------------------------------------------------------------------------
# A night without anyone watching: a voice that fails, a full disk, a broken copy
# --------------------------------------------------------------------------
class PickyVoice(FakeVoice):
    """Cannot read any text holding one of its bad words: as a model choking on one odd sentence."""

    def __init__(self, bad=("Xyzzy",), **kw):
        super().__init__(**kw)
        self.bad, self.tries = bad, []

    def say(self, text):
        self.tries.append(text)
        if any(w in text for w in self.bad):
            raise ValueError("cannot read this")
        return super().say(text)


def test_a_sentence_the_voice_cannot_read_is_left_out_not_the_passage(sandbox):
    voice = PickyVoice()
    audio = b.say_safely(voice, "Il partit tôt. Xyzzy cria. Puis il revint.")
    assert voice.said == ["Il partit tôt.", "Puis il revint."]
    assert len(audio) == len(FakeVoice().say("Il partit tôt.")) + len(FakeVoice().say("Puis il revint."))
    assert any("Xyzzy" in m for m in sandbox.logs)


def test_a_voice_that_fails_once_is_tried_again():
    class Flaky(FakeVoice):
        def say(self, text):
            if not getattr(self, "failed", False):
                self.failed = True
                raise RuntimeError("worker stopped")
            return super().say(text)
    voice = Flaky()
    assert b.say_safely(voice, "Une phrase.") is not None and voice.said == ["Une phrase."]


def test_stop_is_never_taken_for_a_failure():
    with pytest.raises(b.Stopped):
        b.say_safely(FakeVoice(stop_at=1), "Une phrase. Une autre.")


def test_a_passage_the_voice_cannot_read_does_not_stop_the_chapter(tmp_path, sandbox):
    script = script_of()
    script[2] = ("Xyzzy", 0.4)
    b.SKIPPED.clear()
    pcm = tmp_path / "ch.pcm"
    voice = PickyVoice()
    total, _, rate = b.render_chapter(voice, script, pcm)
    assert voice.said == [t for t, _ in script if t != "Xyzzy"]
    assert b.SKIPPED == ["Xyzzy"]
    # its pause is still there, so the next paragraph does not run into the one before
    expected = sum(len(FakeVoice().say(t)) for t, _ in script if t != "Xyzzy") + sum(int(p * RATE) for _, p in script)
    assert pcm.stat().st_size == 2 * expected
    assert json.loads(pcm.with_suffix(".json").read_text())["done"] == len(script)


def test_a_voice_that_reads_nothing_stops_the_book(tmp_path):
    script = script_of()
    with pytest.raises(b.ReadingError, match="3 passages in a row"):
        b.render_chapter(PickyVoice(bad=("",)), script, tmp_path / "ch.pcm")
    with pytest.raises(b.ReadingError, match="in a row"):            # a short chapter where nothing at all could be read
        b.render_chapter(PickyVoice(bad=("",)), script[:1], tmp_path / "short.pcm")


def test_a_book_with_a_passage_left_out_says_so(tmp_path, voices, sandbox, monkeypatch):
    book = make_epub(tmp_path / "book.epub", TITLES)
    monkeypatch.setattr(b, "make_synth", lambda args, language: PickyVoice(bad=("La lettre",)))
    notes = b.run_book(book, [1, 2, 3], "fr", make_args(), tmp_path / "out")
    assert notes == ["1 passage the voice could not read was left out."]
    assert (tmp_path / "out" / "Le Livre.m4b").exists()


def test_a_failing_book_still_gets_the_chapters_already_read(tmp_path, voices, sandbox, monkeypatch):
    book = make_epub(tmp_path / "book.epub", TITLES)
    out = tmp_path / "out"
    class Broken(FakeVoice):                         # reads the first chapter, then nothing at all
        def say(self, text):
            self.broken = getattr(self, "broken", False) or "La lettre" in text
            if self.broken:
                raise ValueError("the voice is broken")
            return super().say(text)
    monkeypatch.setattr(b, "make_synth", lambda args, language: Broken())
    with pytest.raises(b.ReadingError, match="in a row"):
        b.run_book(book, [1, 2, 3], "fr", make_args(), out)
    assert (out / "01 - Le départ.m4a").exists()
    assert [m["title"] for m in m4b_chapters(out / "Le Livre.m4b")] == ["Le départ"]


def test_a_good_audiobook_is_never_replaced_by_a_broken_one(tmp_path):
    target = tmp_path / "Livre.m4b"
    target.write_bytes(b"the good one")
    book = b.Book("Livre", "Auteur", "fr", [])
    with pytest.raises((subprocess.CalledProcessError, RuntimeError)):
        b.build_m4b([("Un", tmp_path / "missing.m4a")], target, book)
    assert target.read_bytes() == b"the good one"
    assert not list(tmp_path.glob(".tmp-*"))


def test_not_enough_space_is_said_before_reading(tmp_path, voices, sandbox, monkeypatch):
    book = make_epub(tmp_path / "book.epub", TITLES)
    monkeypatch.setattr(b.shutil, "disk_usage", lambda p: argparse.Namespace(total=10**12, used=0, free=50_000_000))
    with pytest.raises(SystemExit, match="Not enough free space on the disk: this book needs about"):
        b.run_book(book, [1, 2, 3], "fr", make_args(), tmp_path / "out")
    assert not voices.made                           # no voice loaded for nothing


def test_space_needed_counts_the_files_the_raw_audio_and_the_audiobook():
    hour = 15 * 3600                                 # an hour of reading, in characters
    need = b.space_needed(10 * hour, hour, 10 * hour, "m4a", True)
    assert need == 10 * 3600 * 8000 + 3600 * 48000 + 10 * 3600 * 8000 + 200_000_000
    assert b.space_needed(10 * hour, hour, 10 * hour, "m4a", True, per_minute=1200) == need      # never less than before
    # a language where one character is a whole syllable: three times the audio, three times the room
    assert b.space_needed(hour, 0, 0, "m4a", False, per_minute=300) == 3 * 3600 * 8000 + 200_000_000
    assert b.size_text(1_520_000_000) == "1.5 GB" and b.size_text(12_345_678) == "12 MB"


def test_a_full_disk_is_said_plainly(tmp_path, voices, sandbox, monkeypatch):
    book = make_epub(tmp_path / "book.epub", TITLES)
    def full(*a, **k):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(b, "encode", full)
    with pytest.raises(SystemExit, match="The disk is full"):
        b.run_book(book, [1, 2, 3], "fr", make_args(), tmp_path / "out")


def test_a_failed_icloud_copy_does_not_fail_the_book(tmp_path, voices, sandbox, monkeypatch):
    book = make_epub(tmp_path / "book.epub", TITLES)
    b.ICLOUD.mkdir(parents=True)
    def broken(src, dst):
        Path(dst).write_bytes(b"half")
        raise OSError(5, "Input/output error")
    monkeypatch.setattr(b.shutil, "copyfile", broken)
    notes = b.run_book(book, [1], "fr", make_args(iphone=True), tmp_path / "out")
    assert notes == ["Not copied to iCloud Drive: the copy failed. The audiobook is in its folder on this Mac."]
    assert not list((b.ICLOUD / "Audiobooks").iterdir())          # no half-copied file for the iPhone
    assert (tmp_path / "out" / "Le Livre.m4b").exists()


# --------------------------------------------------------------------------
# A voice in its own process: it stops, or it stops answering
# --------------------------------------------------------------------------
WORKER = r"""
import json, os, sys, time, struct
mode = sys.argv[1]
count = os.path.join(sys.argv[2], "starts")
starts = int(open(count).read()) + 1 if os.path.exists(count) else 1
open(count, "w").write(str(starts))
out = sys.stdout.buffer
out.write(b'{"rate": 8000}\n'); out.flush()
for line in sys.stdin:
    text = json.loads(line)["text"]
    if text == "crash" and starts == 1:
        os._exit(1)
    if text == "hang" and starts == 1:
        time.sleep(60)
    out.write((json.dumps({"samples": 4}) + "\n").encode()); out.write(struct.pack("<4f", .1, .2, .3, .4)); out.flush()
"""


class LocalWorker(b.WorkerSynth):
    def _command(self):
        return [sys.executable, "-u", str(self._script), *self._argv]


def worker(tmp_path, mode):
    return LocalWorker("Fake TTS", "fake|{voice}", WORKER, [], [mode, str(tmp_path), "v"])


def test_a_voice_process_that_stopped_is_started_again(tmp_path, sandbox):
    w = worker(tmp_path, "x")
    try:
        assert list(w.say("Bonjour")) == pytest.approx([.1, .2, .3, .4])
        with pytest.raises(RuntimeError, match="stopped"):
            w.say("crash")
        assert list(w.say("Encore")) == pytest.approx([.1, .2, .3, .4])   # started again, at the next passage
        assert (tmp_path / "starts").read_text() == "2"
        assert any("starting it again" in m for m in sandbox.logs)
    finally:
        w.close()


def test_a_voice_process_that_hangs_is_given_up_on(tmp_path, monkeypatch, sandbox):
    monkeypatch.setattr(b, "WORKER_TIMEOUT", 1)
    w = worker(tmp_path, "x")
    try:
        started = time.monotonic()
        assert b.say_safely(w, "hang") is None        # stopped after its time, and not tried again for minutes more
        assert time.monotonic() - started < 15
        assert list(w.say("Encore")) == pytest.approx([.1, .2, .3, .4])   # a new process reads the next passage
        assert (tmp_path / "starts").read_text() == "2"
    finally:
        w.close()


GRANDCHILD = r"""
import json, os, subprocess, sys, time
# like `uv run`: the process started is not the one that reads, which is its child
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
open(os.path.join(sys.argv[1], "child"), "w").write(str(child.pid))
sys.stdout.buffer.write(b'{"rate": 8000}\n'); sys.stdout.buffer.flush()
for line in sys.stdin:
    time.sleep(60)
"""


def test_a_stopped_voice_takes_its_children_with_it(tmp_path, monkeypatch):
    import os
    monkeypatch.setattr(b, "WORKER_TIMEOUT", 1)
    w = LocalWorker("Fake TTS", "fake|{voice}", GRANDCHILD, [], [str(tmp_path), "v"])
    child = int((tmp_path / "child").read_text())
    try:
        with pytest.raises(b.VoiceHung):
            w.say("a")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                os.kill(child, 0)
                stat = Path(f"/proc/{child}/stat")   # Linux only
                if stat.exists() and stat.read_text().split()[2] == "Z":
                    break                            # killed, waiting for its parent to collect it
            except (ProcessLookupError, FileNotFoundError):
                break                                # gone, perhaps between two of the lines above
            time.sleep(0.05)
        else:
            pytest.fail("the model process was left running")
    finally:
        w.close()


def test_after_a_crash_the_next_passage_always_gets_a_new_process(tmp_path, sandbox):
    for _ in range(5):
        (tmp_path / "starts").unlink(missing_ok=True)
        w = worker(tmp_path, "x")
        try:
            assert b.say_safely(w, "crash") is not None    # the retry already reads it, in a new process
            assert w.say("Encore") is not None
        finally:
            w.close()


def test_a_broken_voice_loses_no_passage_for_the_next_run(tmp_path, sandbox):
    script = [(f"p{i}.", 0.1) for i in range(1, 7)]
    pcm = tmp_path / "ch.pcm"
    b.SKIPPED.clear()

    class Dies(FakeVoice):                           # reads p1, then nothing
        def say(self, text):
            if text != "p1.":
                raise ValueError("broken")
            return super().say(text)
    with pytest.raises(b.ReadingError):
        b.render_chapter(Dies(), script, pcm)
    assert b.SKIPPED == []                           # read again next time, so not counted as left out
    again = FakeVoice()
    b.render_chapter(again, script, pcm)
    assert again.said == ["p2.", "p3.", "p4.", "p5.", "p6."]
    whole = tmp_path / "whole.pcm"
    b.render_chapter(FakeVoice(), script, whole)
    assert pcm.read_bytes() == whole.read_bytes()


def test_a_full_disk_said_by_ffmpeg_is_recognised(tmp_path, monkeypatch):
    def full(command, capture_output=False, **k):
        return subprocess.CompletedProcess(command, 1, b"", b"Error writing trailer: No space left on device")
    monkeypatch.setattr(b.subprocess, "run", full)
    with pytest.raises(OSError) as e:
        b.run_ffmpeg(["ffmpeg"])
    assert b.disk_full(e.value, tmp_path)
    other = lambda command, capture_output=False, **k: subprocess.CompletedProcess(command, 1, b"", b"Invalid data")
    monkeypatch.setattr(b.subprocess, "run", other)
    with pytest.raises(subprocess.CalledProcessError):
        b.run_ffmpeg(["ffmpeg"])


def test_a_full_disk_while_writing_wav_leaves_nothing_behind(tmp_path, monkeypatch):
    pcm = tmp_path / "a.pcm"
    write_pcm(pcm, 0.5)
    def half(path, *a, **k):
        Path(path).write_bytes(b"half")
        raise RuntimeError("System error")
    monkeypatch.setattr(sf, "write", half)
    monkeypatch.setattr(b.shutil, "disk_usage", lambda p: argparse.Namespace(total=1, used=1, free=0))
    with pytest.raises(OSError) as e:
        b.encode(pcm, RATE, tmp_path / "01 - Un.wav", {})
    assert b.disk_full(e.value, tmp_path)
    assert not list(tmp_path.glob(".tmp-*")) and pcm.exists()


def test_the_space_of_a_chapter_begun_is_not_asked_again(tmp_path, voices, sandbox, monkeypatch):
    book = make_epub(tmp_path / "book.epub", TITLES)
    out = tmp_path / "out"
    out.mkdir()
    asked = []
    monkeypatch.setattr(b, "check_space", lambda folder, need: asked.append(need))
    b.run_book(book, [1], "fr", make_args(no_m4b=True), out)
    (out / ".tmp-02.pcm").write_bytes(b"\0" * 1_000_000)
    monkeypatch.setattr(b, "render_chapter", lambda *a, **k: (_ for _ in ()).throw(b.Stopped()))
    with pytest.raises(b.Stopped):
        b.run_book(book, [2], "fr", make_args(no_m4b=True), out)
    full = b.space_needed(sum(b.script_chars(b.build_script(book.chapters[1], True, "fr")) for _ in [0]),
                          b.script_chars(b.build_script(book.chapters[1], True, "fr")), book.chapters[1].chars, "m4a", False)
    assert asked[-1] == full - 1_000_000


# --------------------------------------------------------------------------
# Faster: where the time goes, and encoding while the next chapter is read
# --------------------------------------------------------------------------
def test_where_the_time_goes_is_said_and_kept(tmp_path, voices, sandbox):
    book = make_epub(tmp_path / "book.epub", TITLES)
    b.run_book(book, [1, 2, 3], "fr", make_args(), tmp_path / "out")
    said = next(m for m in sandbox.logs if m.startswith("Where the time went: "))
    assert "encoding runs while the next chapter is read" in said
    kept = json.loads(b.TIMINGS_FILE.read_text())["pocket"]
    assert len(kept) == 1 and {"total", "audio", "voice", "encode", "m4b"} <= set(kept[0])
    for _ in range(25):                              # only the last readings are kept
        b.save_timings("pocket", 1, 1)
    assert len(json.loads(b.TIMINGS_FILE.read_text())["pocket"]) == 20


def test_waiting_for_the_encoding_does_not_slow_the_voice_down(tmp_path, voices, sandbox, monkeypatch):
    # A short chapter after a long one waits for the long one to be encoded: counted as reading, it made the
    # saved speed two times too low on a real book.
    book = make_epub(tmp_path / "book.epub", TITLES)
    real_encode = b.encode

    def slow_encode(*a):
        time.sleep(1)
        real_encode(*a)

    def quick_chapter(synth, script, pcm, tracker=None, resume=True, between=None):
        pcm.write_bytes(b"\0" * 2 * RATE)
        tracker.add(3000)
        return 200.0, 200.0, RATE
    monkeypatch.setattr(b, "encode", slow_encode)
    monkeypatch.setattr(b, "render_chapter", quick_chapter)
    b.run_book(book, [1, 2, 3], "fr", make_args(no_m4b=True), tmp_path / "out")
    assert b.TIMINGS.seconds["wait"] > 1.5                               # it did wait
    assert json.loads(b.SPEEDS_FILE.read_text()) == {"pocket": 600.0}    # 9,000 characters in less than a second


def test_timings_summary():
    t = b.Timings()
    t.add("voice", 90)
    t.add("encode", 30)
    t.add("level", 0.1)                              # too small to say
    assert t.summary(100) == "Where the time went: voice 2 min (90%), encoding 30 s, encoding runs while the next chapter is read."
    assert b.Timings().summary(10) == ""


def test_the_voice_does_not_wait_for_encoding(tmp_path, voices, sandbox, monkeypatch):
    book = make_epub(tmp_path / "book.epub", TITLES)
    events = []
    slow = threading.Event()
    real_encode, real_render = b.encode, b.render_chapter

    def encode(pcm, rate, target, tags):
        events.append(("encode starts", tags["track"]))
        if tags["track"] == "1":
            slow.wait(10)                            # held until the second chapter has been read
        real_encode(pcm, rate, target, tags)
        events.append(("encoded", tags["track"]))

    def render(synth, script, pcm, tracker=None, resume=True, between=None):
        events.append(("read", pcm.name))
        result = real_render(synth, script, pcm, tracker, resume, between)
        if pcm.name == ".tmp-02.pcm":
            slow.set()
        return result
    monkeypatch.setattr(b, "encode", encode)
    monkeypatch.setattr(b, "render_chapter", render)
    b.run_book(book, [1, 2, 3], "fr", make_args(), tmp_path / "out")
    assert events.index(("read", ".tmp-02.pcm")) < events.index(("encoded", "1"))
    assert [e for e in events if e[0] == "encoded"] == [("encoded", "1"), ("encoded", "2"), ("encoded", "3")]
    assert len(list((tmp_path / "out").glob("*.m4a"))) == 3


def test_stop_while_reading_still_writes_the_chapter_before(tmp_path, voices, sandbox, monkeypatch):
    book = make_epub(tmp_path / "book.epub", TITLES)
    out = tmp_path / "out"
    real_encode = b.encode

    def slow_encode(*a):
        time.sleep(0.3)                              # still encoding when Stop comes
        real_encode(*a)
    monkeypatch.setattr(b, "encode", slow_encode)
    script = b.build_script(book.chapters[0], True, "fr")
    voices.stop_at = len(script) + 2                 # chapter 1 is read, then Stop in chapter 2
    with pytest.raises(b.Stopped):
        b.run_book(book, [1, 2, 3], "fr", make_args(), out)
    assert (out / "01 - Le départ.m4a").exists()
    assert not list(out.glob(".tmp-01*"))


def test_an_encoding_error_is_not_lost(tmp_path, voices, sandbox, monkeypatch):
    book = make_epub(tmp_path / "book.epub", TITLES)
    def broken(pcm, rate, target, tags):
        raise subprocess.CalledProcessError(1, ["ffmpeg"])
    monkeypatch.setattr(b, "encode", broken)
    with pytest.raises(subprocess.CalledProcessError):
        b.run_book(book, [1, 2], "fr", make_args(), tmp_path / "out")


def test_the_page_stays_on_the_chapter_being_read_when_the_one_before_is_written():
    report = b.WebReport()
    report.segments = [{"n": 1, "p": 99}, {"n": 2, "p": 0}]
    report.chapter(2)
    report.progress(3, 10, 1.0)
    report.chapter(1, finished=True)
    assert report.now == 2 and report.i == 3
    assert [s["p"] for s in report.segments] == [100, 30]


def test_a_failed_encoding_stops_the_reading_at_once(tmp_path, voices, sandbox, monkeypatch):
    book = make_epub(tmp_path / "book.epub", TITLES)
    def full(pcm, rate, target, tags):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(b, "encode", full)
    with pytest.raises(SystemExit, match="The disk is full"):
        b.run_book(book, [1, 2, 3], "fr", make_args(), tmp_path / "out")
    said = voices.made[0][0].said
    script = b.build_script(book.chapters[1], True, "fr")
    assert len(said) < len(b.build_script(book.chapters[0], True, "fr")) + len(script)   # chapter 2 not read to its end


def test_a_chapter_written_is_said_finished_while_the_next_is_read(tmp_path, voices, sandbox):
    book = make_epub(tmp_path / "book.epub", TITLES)
    b.run_book(book, [1, 2], "fr", make_args(), tmp_path / "out")
    # chapter 1 is written in a moment: it is said finished well before chapter 2 ends
    progress_before_1_done = sandbox.chapters.index((1, True))
    assert sandbox.chapters[:progress_before_1_done + 1][-1] == (1, True) and (2, False) in sandbox.chapters[:progress_before_1_done]


def test_after_stop_the_chapter_written_meanwhile_is_said_finished(tmp_path, voices, sandbox, monkeypatch):
    book = make_epub(tmp_path / "book.epub", TITLES)
    real_encode = b.encode
    def slow_encode(*a):
        time.sleep(0.3)
        real_encode(*a)
    monkeypatch.setattr(b, "encode", slow_encode)
    voices.stop_at = len(b.build_script(book.chapters[0], True, "fr")) + 2
    with pytest.raises(b.Stopped):
        b.run_book(book, [1, 2, 3], "fr", make_args(), tmp_path / "out")
    assert (1, True) in sandbox.chapters


def test_pocket_keeps_a_tokenizers_it_can_start_with(monkeypatch):
    """pocket-tts accepts any recent tokenizers, but 1.x removed a method it calls: the voice then never started."""
    asked = {}
    monkeypatch.setattr(b, "WorkerSynth", lambda label, key, worker, packages, argv: asked.update(packages=packages))
    b.worker_synth("pocket", "fr", None)
    assert asked["packages"] == ["pocket-tts", "tokenizers<1"]


# --------------------------------------------------------------------------
# Two books with the same title: a folder and an audiobook file each
# --------------------------------------------------------------------------
def tome(key="a", author="Anne A", chapters=("Premier",)):
    return b.Book("Tome 1", author, "fr", [b.Chapter(t, ["x"]) for t in chapters], key=key * 16)


def mark(folder: Path, key: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / b.MARKER).write_text(json.dumps({"key": key * 16}))


def test_default_out_keeps_the_title_when_free():
    assert b.default_out(tome()) == Path.home() / "Audiobooks" / "Tome 1"


def test_default_out_second_book_same_title_gets_the_author():
    root = Path.home() / "Audiobooks"
    mark(root / "Tome 1", "a")
    assert b.default_out(tome()) == root / "Tome 1"                          # its own folder
    assert b.default_out(tome("b", "Jeanne Dupont")) == root / "Tome 1 - Jeanne Dupont"
    mark(root / "Tome 1 - Jeanne Dupont", "b")
    assert b.default_out(tome("c", "Jeanne Dupont")) == root / "Tome 1 (cccccc)"
    mark(root / "Tome 1 (cccccc)", "d")                                       # never in practice: a number then
    assert b.default_out(tome("c", "Jeanne Dupont")) == root / "Tome 1 (cccccc) 2"
    long = b.Book("T" * 200, "A" * 200, "fr", [], key="e" * 16)
    names = [b.safe_name(long.title), b.safe_name(f"{b.safe_name(long.title)} - {long.author}")]
    assert names[0] == names[1]                      # the cut title: the author never makes it in
    out = b.default_out(long)
    assert out.name == "T" * 80 and len(out.name) <= 81
    mark(out, "f")
    assert b.default_out(long).name == "T" * 70 + " (eeeeee)"


def test_default_out_resumes_an_old_page_folder(tmp_path):
    root = Path.home() / "Audiobooks"
    first = make_epub(tmp_path / "b.epub", ["Premier"], title="Tome 1", author="Bruno B")
    (root / "Tome 1").mkdir(parents=True)
    shutil.copy2(tmp_path / "b.epub", root / "Tome 1" / ".source.epub")      # no mark: made before it existed
    assert b.default_out(b.open_book(tmp_path / "b.epub", 500)) == root / "Tome 1"
    other = make_epub(tmp_path / "a.epub", ["Autre"], title="Tome 1", author="Anne A")
    assert other.key != first.key
    assert b.default_out(other) == root / "Tome 1 - Anne A"


def tagged(path: Path, album: str, artist: str) -> None:
    """A short audio file tagged as the command line tags a chapter."""
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono", "-t", "0.2",
                    "-c:a", "aac", *(x for k, v in (("album", album), ("artist", artist)) if v for x in ("-metadata", f"{k}={v}")),
                    "-f", "mp4", str(path)], check=True)


def test_default_out_old_command_line_folder():
    root = Path.home() / "Audiobooks"
    tagged(root / "Tome 1" / "01 - Premier.m4a", "Tome 1", "Anne A")
    (root / "Tome 1" / "Tome 1.m4b").write_bytes(b"x")
    assert b.default_out(tome(chapters=("Premier", "Second"))) == root / "Tome 1"
    assert b.default_out(tome("b", chapters=("Autre",))) == root / "Tome 1 - Anne A"
    (root / "Tome 2").mkdir()
    (root / "Tome 2" / "preview.m4a").write_bytes(b"x")                       # a preview only: free
    assert b.default_out(b.Book("Tome 2", "Anne A", "fr", [], key="b" * 16)) == root / "Tome 2"


def test_an_old_command_line_folder_of_another_book_is_never_taken(tmp_path, voices, sandbox):
    # same title, generic chapter names ("Chapitre 1"): the names alone do not tell whose folder it is
    titles = ["Chapitre 1", "Chapitre 2", "Chapitre 3"]
    dupont = make_epub(tmp_path / "a.epub", titles[:2], title="Tome 1", author="Dupont")
    martin = make_epub(tmp_path / "b.epub", titles, title="Tome 1", author="Martin")
    old = Path.home() / "Audiobooks" / "Tome 1"
    b.run_book(dupont, [1, 2], "fr", make_args(), old)
    for name in (b.MARKER, ".made-with.json"):           # read before the mark and the record existed
        (old / name).unlink()
    before = {p.name: p.read_bytes() for p in old.iterdir()}
    assert b.folder_owner(old, martin) is False
    out = b.default_out(martin)
    assert out != old
    b.run_book(martin, [1, 2, 3], "fr", make_args(), out)
    assert {p.name: p.read_bytes() for p in old.iterdir()} == before          # Dupont's audio untouched
    assert b.folder_owner(old, dupont) is True and b.default_out(dupont) == old   # its own book still finds it
    # tags that cannot be read (WAV, a damaged file): in doubt, the folder is not reused
    for p in old.glob("0*.m4a"):
        p.write_bytes(b"not audio")
    assert b.folder_owner(old, dupont) is False and b.default_out(dupont) != old


def test_two_long_titles_never_share_an_audiobook_name():
    title = "Le grand livre des histoires extraordinaires racontees aux enfants sages du soir"    # 81 characters
    root = Path.home() / "Audiobooks"
    for author in ("", "Anne A"):
        first, second = (b.Book(title, author, "fr", [], key=k * 16) for k in "ab")
        mark(b.default_out(first), "a")
        out = b.default_out(second)
        assert out != b.default_out(first)
        assert b.m4b_name(title, out) != b.m4b_name(title, b.default_out(first)), out
        mark(out, "b")
        third = b.Book(title, author, "fr", [], key="a" + "c" * 15)          # its key starts like the first's
        assert b.m4b_name(title, b.default_out(third)) not in {b.m4b_name(title, b.default_out(x)) for x in (first, second)}
        for folder in root.iterdir():
            for name in folder.iterdir():
                name.unlink()
            folder.rmdir()
    assert b.m4b_name(title, Path("/elsewhere/any")) == b.safe_name(title) + ".m4b"     # a folder chosen with -o


def test_default_out_reserved():
    root = Path.home() / "Audiobooks"
    assert b.default_out(tome(), {str(root / "Tome 1"): "z" * 16}) == root / "Tome 1 - Anne A"
    assert b.default_out(tome(), {str(root / "Tome 1"): "a" * 16}) == root / "Tome 1"


def test_open_book_sets_the_file_key(tmp_path):
    make_epub(tmp_path / "book.epub", TITLES[:1])
    pdf_fixtures.make(str(tmp_path / "book.pdf"), chapters=2)
    for name in ("book.epub", "book.pdf"):
        (tmp_path / "copy").mkdir(exist_ok=True)
        copy = shutil.copy2(tmp_path / name, tmp_path / "copy" / name)
        key = b.open_book(tmp_path / name, 500).key
        assert re.fullmatch(r"[0-9a-f]{16}", key) and key == b.file_key(Path(copy))


def test_two_books_same_title_two_audiobooks(tmp_path, voices):
    b.ICLOUD.mkdir(parents=True)
    books = [make_epub(tmp_path / f"{i}.epub", [f"Chapitre {i}"], title="Tome 1", author=who)
             for i, who in ((1, "Anne A"), (2, "Bruno B"))]
    outs = []
    for book in books:
        out = b.default_out(book)
        b.run_book(book, [1], "fr", make_args(iphone=True), out)
        outs.append(out)
    assert [o.name for o in outs] == ["Tome 1", "Tome 1 - Bruno B"]
    assert (outs[0] / "Tome 1.m4b").exists() and (outs[1] / "Tome 1 - Bruno B.m4b").exists()
    assert sorted(p.name for p in (b.ICLOUD / "Audiobooks").iterdir()) == ["Tome 1 - Bruno B.m4b", "Tome 1.m4b"]
    for out, book in zip(outs, books):
        assert json.loads((out / b.MARKER).read_text())["key"] == book.key
    assert b.default_out(books[0]) == outs[0] and b.default_out(books[1]) == outs[1]     # each goes back to its own


def test_run_book_claims_an_unclaimed_folder(tmp_path, voices):
    book = make_epub(tmp_path / "book.epub", TITLES[:1])
    out = Path.home() / "Audiobooks" / "Le Livre"
    out.mkdir(parents=True)
    b.run_book(book, [1], "fr", make_args(no_m4b=True), out)
    assert json.loads((out / b.MARKER).read_text())["key"] == book.key
    other = Path.home() / "Audiobooks" / "Autre"
    mark(other, "z")
    b.run_book(book, [1], "fr", make_args(no_m4b=True), other)
    assert json.loads((other / b.MARKER).read_text())["key"] == "z" * 16     # never rewritten
    b.run_book(book, [1], "fr", make_args(no_m4b=True), tmp_path / "out")   # a folder chosen with -o stays as it is
    assert not (tmp_path / "out" / b.MARKER).exists()


# --------------------------------------------------------------------------
# Another voice: the book is read again, never mixed with the chapters of the old one
# --------------------------------------------------------------------------
def trash() -> Path:
    return Path.home() / ".Trash"


def made_with(out: Path) -> dict:
    return json.loads((out / ".made-with.json").read_text())["files"]


CHAPTER_FILES = ["01 - Le départ.m4a", "02 - La lettre.m4a", "03 - Le fleuve.m4a"]


def chapters_said(book, voice) -> list[int]:
    """The chapters a fake voice began, by their title read aloud."""
    titles = {b.build_script(c, True, "fr")[0][0]: n for n, c in enumerate(book.chapters, 1)}
    return [titles[t] for t in voice.said if t in titles]


def test_another_voice_reads_the_whole_book_again(tmp_path, voices, sandbox):
    book = make_epub(tmp_path / "book.epub", TITLES)
    out = tmp_path / "out"
    b.run_book(book, [1, 2, 3], "fr", make_args(voice="a"), out)
    assert {k: v["voice"] for k, v in made_with(out).items()} == dict.fromkeys(CHAPTER_FILES, "a")
    notes = b.run_book(book, [1, 2, 3], "fr", make_args(voice="b"), out)
    assert chapters_said(book, voices.made[-1][0]) == [1, 2, 3]       # every chapter read with voice b
    assert [m["title"] for m in m4b_chapters(out / "Le Livre.m4b")] == TITLES
    assert {k: v["voice"] for k, v in made_with(out).items()} == dict.fromkeys(CHAPTER_FILES, "b")
    assert notes and notes[0].startswith("Read again with this voice")
    assert any(m.startswith("Another voice was used before: 3 chapters moved to the Trash") for m in sandbox.logs)
    assert set(CHAPTER_FILES) | {"Le Livre.m4b"} <= {p.name for p in trash().iterdir()}


def test_same_voice_keeps_the_chapters_done(tmp_path, voices, sandbox):
    book = make_epub(tmp_path / "book.epub", TITLES)
    out = tmp_path / "out"
    b.run_book(book, [1, 3], "fr", make_args(voice="a"), out)
    times = [(out / CHAPTER_FILES[i]).stat().st_mtime_ns for i in (0, 2)]
    notes = b.run_book(book, [1, 2, 3], "fr", make_args(voice="a"), out)
    assert [(out / CHAPTER_FILES[i]).stat().st_mtime_ns for i in (0, 2)] == times
    assert chapters_said(book, voices.made[-1][0]) == [2]
    assert not trash().exists() or not list(trash().iterdir())
    assert notes == []


def test_another_voice_also_reads_again_chapters_not_chosen(tmp_path, voices, sandbox):
    book = make_epub(tmp_path / "book.epub", TITLES)
    out = tmp_path / "out"
    b.run_book(book, [1, 2], "fr", make_args(voice="a"), out)
    b.run_book(book, [3], "fr", make_args(voice="b"), out)
    assert set(CHAPTER_FILES[:2]) | {"Le Livre.m4b"} <= {p.name for p in trash().iterdir()}
    # the chapters moved to the Trash are read again with voice b: never a book of only the chapter ticked now,
    # never two voices in one book
    assert chapters_said(book, voices.made[-1][0]) == [1, 2, 3]
    assert [m["title"] for m in m4b_chapters(out / "Le Livre.m4b")] == TITLES
    assert {k: v["voice"] for k, v in made_with(out).items()} == dict.fromkeys(CHAPTER_FILES, "b")


def test_chapters_to_read_again_survive_a_stop(tmp_path, voices, sandbox):
    # another voice, only chapter 3 ticked: 1-2 go to the Trash and are read again; Stop during chapter 2,
    # then the queue resumes with its own selection, [3]: chapter 2 must still be read again
    book = make_epub(tmp_path / "book.epub", TITLES)
    out = tmp_path / "out"
    b.run_book(book, [1, 2], "fr", make_args(voice="a"), out)
    voices.stop_at = len(b.build_script(book.chapters[0], True, "fr")) + 2
    with pytest.raises(b.Stopped):
        b.run_book(book, [3], "fr", make_args(voice="b"), out)
    assert b.load_read_again(out) >= {2}
    b.run_book(book, [3], "fr", make_args(voice="b"), out)
    assert [m["title"] for m in m4b_chapters(out / "Le Livre.m4b")] == TITLES
    assert {k: v["voice"] for k, v in made_with(out).items()} == dict.fromkeys(CHAPTER_FILES, "b")
    assert b.load_read_again(out) == set()


@pytest.mark.parametrize("change", [{"speed": 1.2}, {"model": "kyutai"}])
def test_another_speed_or_model_starts_again(tmp_path, voices, sandbox, change):
    book = make_epub(tmp_path / "book.epub", TITLES[:2])
    out = tmp_path / "out"
    b.run_book(book, [1, 2], "fr", make_args(voice="a"), out)
    b.run_book(book, [1, 2], "fr", make_args(voice="a", **change), out)
    assert chapters_said(book, voices.made[-1][0]) == [1, 2]
    assert {p.name for p in trash().iterdir()} >= set(CHAPTER_FILES[:2])


def test_default_voice_and_the_same_voice_named_are_the_same(tmp_path, voices, sandbox):
    book = make_epub(tmp_path / "book.epub", TITLES[:2])
    out = tmp_path / "out"
    b.run_book(book, [1, 2], "fr", make_args(model="pocket", voice=None), out)
    named = b.default_voice("pocket", "fr")
    assert named == "estelle"
    b.run_book(book, [1, 2], "fr", make_args(model="pocket", voice=named), out)
    assert len(voices.made) == 1                     # nothing read again: no voice even loaded
    assert not trash().exists()


def test_a_book_stopped_then_resumed_with_its_voice_continues(tmp_path, voices, sandbox):
    book = make_epub(tmp_path / "book.epub", TITLES)
    out = tmp_path / "out"
    voices.stop_at = len(b.build_script(book.chapters[0], True, "fr")) + 2      # inside chapter 2
    with pytest.raises(b.Stopped):
        b.run_book(book, [1, 2, 3], "fr", make_args(voice="a"), out)
    first = (out / CHAPTER_FILES[0]).stat().st_mtime_ns
    assert (out / ".tmp-02.pcm").exists()
    b.run_book(book, [1, 2, 3], "fr", make_args(voice="a"), out)
    assert (out / CHAPTER_FILES[0]).stat().st_mtime_ns == first
    assert voices.made[-1][0].said[0] == b.build_script(book.chapters[1], True, "fr")[1][0]   # the raw audio of chapter 2 is used
    assert not trash().exists()


def test_another_voice_drops_the_half_read_chapter(tmp_path, voices, sandbox, monkeypatch):
    book = make_epub(tmp_path / "book.epub", TITLES)
    out = tmp_path / "out"
    voices.stop_at = len(b.build_script(book.chapters[0], True, "fr")) + 2
    with pytest.raises(b.Stopped):
        b.run_book(book, [1, 2, 3], "fr", make_args(voice="a"), out)
    assert (out / ".tmp-02.pcm").exists()
    asked = []
    monkeypatch.setattr(b, "check_space", lambda folder, need: asked.append((need, sorted(p.name for p in folder.glob(".tmp-*")))))
    b.run_book(book, [1, 2, 3], "fr", make_args(voice="b"), out)
    b.run_book(book, [1, 2, 3], "fr", make_args(voice="b"), tmp_path / "fresh")
    assert asked[0] == asked[1] == (asked[1][0], [])   # the old raw audio is gone first, and its space is asked for again
    assert chapters_said(book, voices.made[-2][0]) == [1, 2, 3]


def test_chapters_without_a_record_are_kept(tmp_path, voices, sandbox):
    book = make_epub(tmp_path / "book.epub", TITLES[:2])
    out = tmp_path / "out"
    b.run_book(book, [1], "fr", make_args(voice="a", no_m4b=True), out)
    (out / ".made-with.json").unlink()               # a folder made before the record existed
    first = (out / CHAPTER_FILES[0]).stat().st_mtime_ns
    notes = b.run_book(book, [1, 2], "fr", make_args(voice="b"), out)
    assert (out / CHAPTER_FILES[0]).stat().st_mtime_ns == first
    assert notes == [] and not trash().exists()
    assert list(made_with(out)) == [CHAPTER_FILES[1]]


@pytest.mark.parametrize("content", ["{", "[]", '{"files": 3}', '{"files": {"01 - Le départ.m4a": "a"}}'])
def test_a_damaged_record_is_ignored(tmp_path, voices, sandbox, content):
    book = make_epub(tmp_path / "book.epub", TITLES[:2])
    out = tmp_path / "out"
    out.mkdir()
    (out / ".made-with.json").write_text(content)
    b.run_book(book, [1, 2], "fr", make_args(voice="a"), out)
    assert {k: v["voice"] for k, v in made_with(out).items()} == dict.fromkeys(CHAPTER_FILES[:2], "a")


def test_a_region_in_the_language_is_the_same_reading(tmp_path, voices, sandbox):
    # the command line reads "fr-fr" from dc:language fr-FR, the page sends "fr": the same voice, nothing thrown away
    book = make_epub(tmp_path / "book.epub", TITLES)
    out = tmp_path / "out"
    b.run_book(book, [1, 2], "fr-fr", make_args(voice="estelle"), out)
    assert {v["lang"] for v in made_with(out).values()} == {"fr"}
    notes = b.run_book(book, [3], "fr", make_args(voice="estelle"), out)
    assert notes == [] and not trash().exists()
    assert chapters_said(book, voices.made[-1][0]) == [3]
    assert [m["title"] for m in m4b_chapters(out / "Le Livre.m4b")] == TITLES
    # a record written before the language was cut to two letters is the same reading too
    b.save_made_with(out, {k: {**v, "lang": "fr-fr"} for k, v in made_with(out).items()})
    assert b.run_book(book, [1, 2, 3], "fr", make_args(voice="estelle"), out) == [] and not trash().exists()
    assert b.reading_key(make_args(voice="bf_emma", model="kokoro"), "en-gb")["lang"] == "en"


def test_trash_falls_back_to_delete(tmp_path, voices, sandbox, monkeypatch):
    book = make_epub(tmp_path / "book.epub", TITLES[:2])
    out = tmp_path / "out"
    b.run_book(book, [1], "fr", make_args(voice="a", no_m4b=True), out)
    real = b.os.replace

    def no_trash(src, dst):
        if ".Trash" in str(dst):
            raise OSError(18, "Invalid cross-device link")
        real(src, dst)
    monkeypatch.setattr(b.os, "replace", no_trash)
    b.run_book(book, [2], "fr", make_args(voice="b", no_m4b=True), out)
    assert not list(trash().iterdir())                                        # deleted, not in the Trash
    # the chapter deleted is read again with this voice, never left out of the book
    assert {k: v["voice"] for k, v in made_with(out).items()} == dict.fromkeys(CHAPTER_FILES[:2], "b")
    assert chapters_said(book, voices.made[-1][0]) == [1, 2]


def test_the_reading_key_names_a_model_as_the_page_does():
    full = b.MODEL_ALIASES["voxtral-4bit"]
    args = make_args(model=full, voice=None)
    assert b.reading_key(args, "fr") == b.reading_key(make_args(model="voxtral-4bit", voice="fr_female"), "fr") == \
        {"model": "voxtral-4bit", "voice": "fr_female", "lang": "fr", "speed": 1.0, "lang_code": ""}
    assert b.default_voice("kokoro", "en-gb") == "bf_emma" and b.default_voice(b.DEFAULT_MODEL, "fr") == "ff_siwis"
    assert b.default_voice("kyutai", "xx") == b.KYUTAI_VOICES["en"] and b.default_voice("some/other-model", "fr") == ""


# --------------------------------------------------------------------------
# A failure said in plain words, its technical side kept for the log
# --------------------------------------------------------------------------
class LocalEntryNotFoundError(Exception):            # named as huggingface_hub's: matched by name, never imported
    pass


class ConnectError(Exception):                       # named as httpx's
    pass


def caused_by(error, cause):
    try:
        raise error from cause
    except type(error) as e:
        return e


@pytest.mark.parametrize("error, kwargs, expected", [
    (OSError(28, "No space left on device"), {}, "DISK_FULL"),
    (MemoryError(), {}, "NO_MEMORY"),
    (RuntimeError("[metal::malloc] Attempting to allocate 9000000000 bytes"), {}, "NO_MEMORY"),
    (LocalEntryNotFoundError("cannot find the requested files in the local cache"), {}, "NO_NETWORK"),
    (caused_by(RuntimeError("could not load"), ConnectError("[Errno 8] nodename nor servname")), {}, "NO_NETWORK"),
    (FileNotFoundError(2, "No such file or directory", "/opt/homebrew/bin/ffmpeg"), {}, "NO_FFMPEG"),
    (FileNotFoundError(2, "No such file or directory", "/x/.source.epub"), {"opening": True}, "BOOK_GONE"),
    (ValueError("bad mobi"), {"opening": True}, "BOOK_UNREADABLE"),
    (b.VoiceCouldNotStart("x"), {}, "VOICE_DID_NOT_START"),
    (b.VoiceHung("x"), {}, "VOICE_STUCK"),
    (SystemExit("plain words"), {}, "plain words"),
    (b.ReadingError("plain"), {}, "plain"),
    (BrokenPipeError(), {}, "SOMETHING_WENT_WRONG"),               # the pipe to a voice process, not the internet
    (ValueError("odd"), {}, "SOMETHING_WENT_WRONG"),
])
def test_plain_failure_maps_the_common_failures(error, kwargs, expected):
    assert b.plain_failure(error, **kwargs) == getattr(b, expected, expected)


def test_a_full_disk_outside_the_reading_is_still_said_plainly(tmp_path, monkeypatch):
    monkeypatch.setattr(b.shutil, "disk_usage", lambda p: argparse.Namespace(total=10**12, used=0, free=10_000_000))
    assert b.plain_failure(subprocess.CalledProcessError(1, ["ffmpeg"]), tmp_path) == b.DISK_FULL


def test_the_detail_of_a_plain_failure_is_its_cause():
    assert b.failure_detail(ValueError("odd")) == "ValueError: odd"
    assert b.failure_detail(caused_by(SystemExit(b.DISK_FULL), OSError(28, "No space left on device"))).startswith("OSError: [Errno 28]")
    assert b.failure_detail(SystemExit("plain words")) == ""


def failing_voice(error):
    class Failing(FakeVoice):                        # reads the first chapter, then fails on every passage
        def say(self, text):
            self.broken = getattr(self, "broken", False) or "La lettre" in text
            if self.broken:
                raise error
            return super().say(text)
    return Failing()


def test_a_voice_that_keeps_getting_stuck_says_so(tmp_path, voices, sandbox, monkeypatch):
    book = make_epub(tmp_path / "book.epub", TITLES)
    out = tmp_path / "out"
    monkeypatch.setattr(b, "make_synth", lambda args, language: failing_voice(b.VoiceHung("Fake did not answer")))
    with pytest.raises(b.ReadingError) as caught:
        b.run_book(book, [1, 2, 3], "fr", make_args(), out)
    assert str(caught.value) == b.VOICE_STUCK
    assert [m["title"] for m in m4b_chapters(out / "Le Livre.m4b")] == ["Le départ"]    # what was read is kept
    assert any("Technical detail: VoiceHung" in m for m in sandbox.logs)


def test_a_voice_out_of_memory_says_so(tmp_path, voices, sandbox, monkeypatch):
    book = make_epub(tmp_path / "book.epub", TITLES)
    error = RuntimeError("[metal::malloc] Attempting to allocate 9000000000 bytes")
    monkeypatch.setattr(b, "make_synth", lambda args, language: failing_voice(error))
    with pytest.raises(b.ReadingError) as caught:
        b.run_book(book, [1, 2, 3], "fr", make_args(), tmp_path / "out")
    assert str(caught.value) == b.NO_MEMORY


def test_a_voice_that_cannot_load_says_what_to_do(tmp_path, voices, sandbox, monkeypatch):
    book = make_epub(tmp_path / "book.epub", TITLES)
    for error, expected in ((RuntimeError("boom"), b.VOICE_DID_NOT_START), (ConnectError("no route"), b.NO_NETWORK)):
        def cannot_load(args, language):
            raise error
        monkeypatch.setattr(b, "make_synth", cannot_load)
        with pytest.raises(b.VoiceCouldNotStart) as caught:
            b.run_book(book, [1], "fr", make_args(), tmp_path / "out")
        assert b.plain_failure(caught.value) == expected


def test_a_voice_that_cannot_load_in_a_comparison_or_a_preview_says_so(tmp_path, voices, sandbox, monkeypatch):
    # not "An unexpected problem stopped this book": no book is read, the voice model did not start
    def cannot_load(args, language):
        raise ValueError("weights missing")
    monkeypatch.setattr(b, "make_synth", cannot_load)
    book = make_epub(tmp_path / "book.epub", TITLES)
    rows = b.run_compare(book.chapters[0], "fr", make_args(), tmp_path / "cmp", models=["pocket"])
    assert rows[0]["error"] == b.VOICE_DID_NOT_START
    with pytest.raises(b.VoiceCouldNotStart) as caught:
        b.run_preview(book, 1, "fr", make_args(), tmp_path / "pre")
    assert b.plain_failure(caught.value) == b.VOICE_DID_NOT_START
    shown = []
    monkeypatch.setattr(b, "VOICE_DIR", tmp_path / "voices")
    monkeypatch.setattr(b.REPORT, "voices", lambda *a: shown.append(a))
    b.run_voice_samples("pocket", "fr", ["alba"], make_args())
    assert any(len(a) > 4 and a[4].startswith("VoiceCouldNotStart") and "weights missing" in a[4] for a in shown), shown


@pytest.mark.parametrize("ending, expected", [("os._exit(1)", b.VoiceCouldNotStart), ("os.kill(os.getpid(), signal.SIGKILL)", MemoryError)])
def test_a_voice_process_that_ends_before_answering_says_why(tmp_path, ending, expected):
    # killed outright, as macOS does when memory runs out, it is not just "stopped"
    with pytest.raises(expected):
        LocalWorker("Fake TTS", "fake|{voice}", f"import os, signal\n{ending}\n", [], ["v"])
