"""The web page's server, through HTTP as the page uses it: books dropped, tabs, the queue, its file, and what it refuses."""
import argparse
import http.client
import io
import json
import socket
import tempfile
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import soundfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import book2audio as b  # noqa: E402
import pdf_fixtures  # noqa: E402

REAL_NOTIFY = b.notify                               # the app fixture replaces it while the server runs

PNG = bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010806000000"
                    "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082")
TEXT = "<p>" + "Il était une fois une maison sur le quai, et personne ne savait qui l'habitait. " * 30 + "</p>"


def epub_bytes(title="Le Quai", author="Jeanne Exemple", chapters=("Premier", "Second", "Troisième"), cover=True, extra_meta=""):
    """A small EPUB in memory, with its cover when asked, and extra_meta inside its <metadata>."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml", '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                   '<rootfiles><rootfile full-path="book.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        items = "".join(f'<item id="c{i}" href="c{i}.xhtml" media-type="application/xhtml+xml"/>' for i in range(len(chapters)))
        if cover:
            items += '<item id="cover" href="cover.png" media-type="image/png" properties="cover-image"/>'
            z.writestr("cover.png", PNG)
        z.writestr("book.opf", '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
                   f'<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>{title}</dc:title><dc:creator>{author}</dc:creator>'
                   f'<dc:language>fr</dc:language>{extra_meta}</metadata><manifest>{items}</manifest><spine>'
                   + "".join(f'<itemref idref="c{i}"/>' for i in range(len(chapters))) + '</spine></package>')
        for i, name in enumerate(chapters):
            z.writestr(f"c{i}.xhtml", f"<html><body><h1>{name}</h1>{TEXT}</body></html>")
    return buf.getvalue()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_until(check, timeout=10.0):
    """Polls instead of sleeping a fixed time: the queue runs in another thread."""
    end = time.time() + timeout
    while time.time() < end:
        value = check()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("timed out")


def start_server(port):
    args = argparse.Namespace(out=None, lang=None, model="pocket", voice=None, iphone=False, min_chars=500, speed=1.0,
                              lang_code=None, no_titles=False, plain=False, format="m4a", no_m4b=False)
    thread = threading.Thread(target=b.serve_ui, args=(args, port, False), daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"

    def up():
        try:
            return urllib.request.urlopen(url + "/status", timeout=1).status == 200
        except OSError:
            return False
    wait_until(up)
    return url, thread


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    home = tmp_path_factory.mktemp("home")
    patch = pytest.MonkeyPatch()
    patch.setenv("HOME", str(home))
    patch.setenv("BOOK2AUDIO_NO_CALIBRE", "1")
    # every file the app keeps under the home folder was located at import: point them all at the test home
    patch.setattr(b, "QUEUE_FILE", home / "Audiobooks" / ".queue.json")
    patch.setattr(b, "SPEEDS_FILE", home / "Audiobooks" / ".speeds.json")
    patch.setattr(b, "LOAD_FILE", home / "Audiobooks" / ".load_times.json")
    patch.setattr(b, "VOICE_DIR", home / "Audiobooks" / ".voices")
    patch.setattr(b, "MY_VOICES", home / "Audiobooks" / ".voices" / "mine")
    patch.setattr(b, "ICLOUD", home / "Library" / "Mobile Documents" / "com~apple~CloudDocs")
    patch.setattr(b, "load_published", lambda: None)        # no network
    patch.setattr(b, "notify", lambda message: None)
    login: list[bool] = []                                   # what the app asked of the login item, in order
    patch.setattr(b, "resume_at_login", login.append)

    def fake_run_book(book, selection, language, args, out_dir):     # reads nothing, until it is stopped
        b.REPORT.plan([{"n": n, "title": book.chapters[n - 1].title, "chars": 1000, "done": False} for n in selection])
        while True:
            b.REPORT.progress(1, 100, 0.1)
            time.sleep(0.02)
    patch.setattr(b, "run_book", fake_run_book)
    url, thread = start_server(free_port())
    pdf = home / "book.pdf"
    pdf_fixtures.make(str(pdf), outline=True, title="Le Livre")
    yield {"url": url, "home": home, "pdf": pdf.read_bytes(), "epub": epub_bytes(), "login": login,
           "bare": epub_bytes(title="Sans couverture", cover=False)}
    # stop and close the server before the real home folder comes back, so it never writes there
    idle(url)
    call(url, "/quit")
    thread.join(10)
    patch.undo()


def call(url, path, data=None, headers=None, raw=None):
    body = raw if raw is not None else (json.dumps(data or {}).encode() if data is not None or path != "/status" else None)
    req = urllib.request.Request(url + path, data=body, headers=headers or {}, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def get(url, path, headers=None):
    req = urllib.request.Request(url + path, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def open_book(app, kind="pdf", name=None, background=False):
    headers = {"X-Name": name or ("livre.pdf" if kind == "pdf" else "livre.epub")}
    if background:
        headers["X-Background"] = "1"
    status, reply = call(app["url"], "/open", headers=headers, raw=app[kind])
    assert status == 200, reply
    return reply


def alive(url):
    return call(url, "/status")[0] == 200


def idle(url):
    call(url, "/stop")
    wait_until(lambda: not call(url, "/status")[1]["running"])


def clear_queue(url):
    idle(url)
    for q in call(url, "/status")[1]["queue"]:
        call(url, "/queue/remove", {"id": q["id"]})
    assert call(url, "/status")[1]["queue"] == []


# ---- what the page reads ----

def test_status_has_what_the_page_reads(app):
    status, s = call(app["url"], "/status")
    assert status == 200
    for key in ("running", "lines", "i", "total", "error", "percent", "left", "current", "preview", "queue", "compare",
                "segments", "speeds", "machine", "samples", "sample_errors", "my_voices", "boot", "kind", "title", "book_done", "book_made"):
        assert key in s, key
    assert isinstance(s["queue"], list) and isinstance(s["lines"], list) and isinstance(s["boot"], str)
    assert {"chip", "memory_gb"} <= set(s["machine"])
    assert s["speeds"] and all(v > 0 for v in s["speeds"].values())
    # the page tells a restart from the boot value: it must not change between two looks
    assert call(app["url"], "/status")[1]["boot"] == s["boot"]


def test_the_page_itself_is_served(app):
    status, headers, body = get(app["url"], "/")
    assert status == 200 and headers["Content-Type"].startswith("text/html")
    assert int(headers["Content-Length"]) == len(body)
    assert body.lstrip().lower().startswith(b"<!doctype html") and b"</html>" in body
    # the page as a query string too (a reload with ?something)
    assert get(app["url"], "/?x=1")[0] == 200


def test_tab_icons_are_png(app):
    for path in ("/favicon.ico", "/apple-touch-icon.png"):
        status, headers, body = get(app["url"], path)
        assert status == 200 and headers["Content-Type"] == "image/png" and body.startswith(b"\x89PNG")


def test_unknown_paths_answer_404_in_json(app):
    assert call(app["url"], "/nothing-here")[0] == 404           # POST
    status, headers, body = get(app["url"], "/nothing-here")
    assert status == 404 and json.loads(body)["error"]


def test_status_is_not_shared_with_other_sites(app):
    # no CORS header: a page from elsewhere cannot read what is being read
    _, headers, _ = get(app["url"], "/status", headers={"Origin": "http://evil.example"})
    assert not any(h.lower() == "access-control-allow-origin" for h in headers)


# ---- books dropped on the page ----

def test_open_a_pdf(app):
    book = open_book(app, "pdf")
    assert book["title"] == "Le Livre" and book["author"] == "Jeanne Exemple" and book["id"]
    assert len(book["chapters"]) == 4
    assert [c["n"] for c in book["chapters"]] == [1, 2, 3, 4]
    for c in book["chapters"]:
        assert {"n", "title", "chars", "done", "skip"} <= set(c) and c["done"] is False
    assert book["out"].startswith("~")                     # the home folder is not spelled out on the page
    assert "languages" in book["catalog"] and "voices" in book["catalog"]
    # the order the page goes through for a faster model: the recommended one is in it
    assert isinstance(book["catalog"]["order"]["fr"], list)
    # the listening time is worked out on the page, for the model and the language chosen there
    pace = book["catalog"]["pace"]
    assert set(pace) == set(b.MODELS) and all(set(p) == set(b.LANGUAGES) and all(p.values()) for p in pace.values())
    assert book["catalog"]["recommended"]["fr"] in book["catalog"]["order"]["fr"]


def test_open_an_epub_with_its_cover(app):
    book = open_book(app, "epub")
    assert (book["title"], book["author"], book["language"]) == ("Le Quai", "Jeanne Exemple", "fr")
    assert [c["title"] for c in book["chapters"]] == ["Premier", "Second", "Troisième"]
    assert book["cover"] is True
    status, headers, body = get(app["url"], "/cover")      # the cover of the book shown
    assert status == 200 and headers["Content-Type"] == "image/png" and body == PNG


def test_file_name_with_accents_and_spaces(app):
    # the page sends the name percent-encoded: HTTP headers cannot carry it as is
    book = open_book(app, "epub", name="Le%20Livre%20d%27%C3%A9t%C3%A9.epub")
    assert book["title"] == "Le Quai"


def test_file_name_cannot_climb_out_of_the_upload_folder(app):
    # uploads go to a temporary folder of the app (book2audio-*/<draft>/name): the name is kept, the ../ dropped
    tmp = Path(tempfile.gettempdir())
    for leftover in (tmp / "escaped.pdf", tmp.parent / "escaped.pdf"):
        leftover.unlink(missing_ok=True)
    open_book(app, "pdf", name="..%2F..%2F..%2Fescaped.pdf")
    assert list(tmp.glob("book2audio-*/*/escaped.pdf"))
    assert not (tmp / "escaped.pdf").exists() and not (tmp.parent / "escaped.pdf").exists()
    assert alive(app["url"])


@pytest.mark.parametrize("name,data", [
    ("broken.pdf", b"%PDF-1.4\nthis is not really a pdf"),
    ("broken.epub", b"PK\x03\x04 not a zip at all"),
    ("empty.epub", b""),
    ("notes.txt", b"Just some text, not an ebook."),
    ("archive.epub", None),                                   # a real zip, but no EPUB inside
    ("empty.pdf", b""),
    ("report.docx", None),                                    # not an ebook format
])
def test_a_broken_file_gives_a_clear_error_and_the_server_lives_on(app, name, data):
    if data is None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("readme.txt", "hello")
        data = buf.getvalue()
    status, reply = call(app["url"], "/open", headers={"X-Name": name}, raw=data)
    # a message for the user, naming the file, not a crash report
    assert status == 400 and name in reply["error"], reply
    assert alive(app["url"])
    open_book(app, "pdf")                                     # and the next book still opens


def test_open_tells_the_series_and_volume(app):
    series = '<meta name="calibre:series" content="Fondation"/><meta name="calibre:series_index" content="2.0"/>'
    status, reply = call(app["url"], "/open", headers={"X-Name": "fondation.epub", "X-Background": "1"},
                         raw=epub_bytes(title="Fondation et Empire", extra_meta=series))
    assert status == 200 and (reply["series"], reply["volume"]) == ("Fondation", "2")
    plain = call(app["url"], "/open", headers={"X-Name": "quai.epub", "X-Background": "1"}, raw=epub_bytes())[1]
    assert (plain["series"], plain["volume"]) == ("", "")
    for draft in (reply, plain):
        call(app["url"], "/discard", {"id": draft["id"]})


def test_broken_epub_says_so(app):
    status, reply = call(app["url"], "/open", headers={"X-Name": "broken.epub"}, raw=b"PK\x03\x04 garbage")
    assert status == 400 and "broken.epub" in reply["error"] and "EPUB" in reply["error"]


def test_many_books_dropped_at_once_do_not_crash(app):
    # the page sends every dropped file at the same time: PDFs read in parallel once crashed the PDF library
    jobs = [("pdf", f"b{i}.pdf") for i in range(6)] + [("epub", f"b{i}.epub") for i in range(6)]
    with ThreadPoolExecutor(12) as pool:
        replies = list(pool.map(lambda j: call(app["url"], "/open", headers={"X-Name": j[1], "X-Background": "1"}, raw=app[j[0]]), jobs))
    assert all(s == 200 for s, _ in replies), [r for s, r in replies if s != 200]
    assert len({r["id"] for _, r in replies}) == 12
    assert all(len(r["chapters"]) in (3, 4) for _, r in replies)
    assert call(app["url"], "/discard", {"ids": [r["id"] for _, r in replies]})[0] == 200
    assert alive(app["url"])


# ---- tabs ----

def test_select_and_discard(app):
    shown = open_book(app, "bare")                        # an EPUB without a cover
    other = open_book(app, "epub", background=True)
    # the book in the background did not replace the shown one
    assert get(app["url"], "/cover")[0] == 404
    assert call(app["url"], "/select", {"id": other["id"]})[0] == 200
    assert get(app["url"], "/cover")[2] == PNG
    assert call(app["url"], "/select", {"id": "no-such-tab"})[0] == 404
    assert call(app["url"], "/discard", {"id": other["id"]})[0] == 200
    assert get(app["url"], "/cover")[0] == 404              # the shown book was the one closed
    assert call(app["url"], "/discard", {"id": other["id"]})[0] == 200    # twice is harmless
    assert call(app["url"], "/discard", raw=b"")[0] == 200                # the page leaving, nothing to say
    call(app["url"], "/discard", {"id": shown["id"]})


def test_nothing_shown_means_choose_a_book(app):
    book = open_book(app, "pdf")
    call(app["url"], "/discard", {"id": book["id"]})
    for path in ("/queue/add", "/preview", "/compare"):
        status, reply = call(app["url"], path, {"chapters": [1]})
        assert status == 400 and "Choose a book" in reply["error"], path
    assert not call(app["url"], "/status")[1]["running"]


# ---- the queue ----

def test_add_then_remove(app):
    url = app["url"]
    clear_queue(url)
    book = open_book(app, "pdf")
    # chapters the book does not have are left out, not read
    assert call(url, "/queue/add", {"id": book["id"], "chapters": [0, 3, 2, 99, -1], "model": "pocket", "lang": "fr"})[0] == 200
    s = call(url, "/status")[1]
    assert len(s["queue"]) == 1
    item = s["queue"][0]
    assert (item["title"], item["status"], item["chapters"], item["done"]) == ("Le Livre", "waiting", 2, 0)
    saved = json.loads(b.QUEUE_FILE.read_text())
    assert saved[0]["chapters"] == [2, 3] and Path(saved[0]["epub"]).is_file()   # the book is kept for later
    # the tab is gone once its book is queued
    assert call(url, "/select", {"id": book["id"]})[0] == 404
    assert call(url, "/queue/remove", {"id": "not-in-the-queue"})[0] == 200
    assert len(call(url, "/status")[1]["queue"]) == 1
    assert call(url, "/queue/remove", {"id": item["id"]})[0] == 200
    assert call(url, "/status")[1]["queue"] == [] and json.loads(b.QUEUE_FILE.read_text()) == []


def test_adding_the_same_book_again_replaces_it(app):
    url = app["url"]
    clear_queue(url)
    call(url, "/queue/add", {"id": open_book(app, "pdf")["id"], "chapters": [1]})
    time.sleep(0.002)                                      # ids are milliseconds
    call(url, "/queue/add", {"id": open_book(app, "pdf")["id"], "chapters": [1, 2, 3]})
    queue = call(url, "/status")[1]["queue"]
    assert len(queue) == 1 and queue[0]["chapters"] == 3
    clear_queue(url)


def test_queued_epub_keeps_its_cover(app):
    url = app["url"]
    clear_queue(url)
    call(url, "/queue/add", {"id": open_book(app, "epub")["id"], "chapters": [1]})
    item = call(url, "/status")[1]["queue"][0]
    assert item["cover"] is True
    status, headers, body = get(url, f"/cover?id={item['id']}")
    assert status == 200 and body == PNG
    clear_queue(url)


def test_running_book_cannot_be_removed_and_start_twice_is_refused(app):
    url = app["url"]
    clear_queue(url)
    for kind in ("pdf", "epub"):
        call(url, "/queue/add", {"id": open_book(app, kind)["id"], "chapters": [1, 2]})
    assert call(url, "/queue/start")[0] == 200
    assert call(url, "/queue/start")[0] == 409
    # the book is marked running a moment before its chapters are planned: wait for both
    s = wait_until(lambda: (lambda s: s if s["segments"] and any(q["status"] == "running" for q in s["queue"]) else None)(call(url, "/status")[1]))
    running = next(q for q in s["queue"] if q["status"] == "running")
    assert s["running"] and s["kind"] == "Book 1 of 2" and s["title"] == running["title"]
    assert [seg["n"] for seg in s["segments"]] == [1, 2]
    assert json.loads(b.QUEUE_FILE.read_text())[0]["status"] == "running"
    # removing the book being read does nothing
    assert call(url, "/queue/remove", {"id": running["id"]})[0] == 200
    assert any(q["id"] == running["id"] for q in call(url, "/status")[1]["queue"])
    # queueing it again while it is read is refused too
    status, reply = call(url, "/queue/add", {"id": open_book(app, "pdf")["id"], "chapters": [1]})
    assert status == 409 and "being read" in reply["error"]
    # nothing else may start meanwhile
    assert call(url, "/preview", {"chapters": [1]})[0] == 409
    assert call(url, "/compare", {"chapters": [1]})[0] == 409
    assert call(url, "/voices", {"model": "pocket", "lang": "fr", "voices": ["x"]})[0] == 409
    assert call(url, "/myvoice/delete", {"id": "x"})[0] == 409
    # Stop: the book goes back to waiting, at its place, and the page sees nothing running
    idle(url)
    s = call(url, "/status")[1]
    assert [q["status"] for q in s["queue"]] == ["waiting", "waiting"] and s["segments"] == []
    assert [q["status"] for q in json.loads(b.QUEUE_FILE.read_text())] == ["waiting", "waiting"]
    assert any("Stopped" in line for line in s["lines"])
    clear_queue(url)


def test_a_book_that_cannot_be_opened_does_not_block_the_next(app):
    url = app["url"]
    clear_queue(url)
    call(url, "/queue/add", {"id": open_book(app, "epub")["id"], "chapters": [1]})
    call(url, "/queue/add", {"id": open_book(app, "pdf")["id"], "chapters": [1]})
    first = json.loads(b.QUEUE_FILE.read_text())[0]
    Path(first["epub"]).unlink()                           # the kept copy was deleted meanwhile
    call(url, "/queue/start")
    s = wait_until(lambda: (lambda s: s if [q["status"] for q in s["queue"]] == ["error", "running"] else None)(call(url, "/status")[1]))
    # what to do, in plain words; the technical cause is kept beside it, and saved with the queue
    assert s["queue"][0]["note"] == b.BOOK_GONE
    assert "FileNotFoundError" in s["queue"][0]["detail"]
    assert json.loads(b.QUEUE_FILE.read_text())[0]["detail"] == s["queue"][0]["detail"]
    assert s["queue"][1]["detail"] == ""
    idle(url)
    # an explicit start is also a retry: the book in error is waiting again
    call(url, "/queue/start")
    wait_until(lambda: call(url, "/status")[1]["queue"][1]["status"] == "running")
    again = call(url, "/status")[1]["queue"][0]
    assert again["status"] == "error" and again["note"] == b.BOOK_GONE   # tried again, still missing
    assert "FileNotFoundError" in again["detail"]
    clear_queue(url)


def test_an_unexpected_failure_is_said_plainly_and_kept_in_the_log(app, monkeypatch):
    url = app["url"]
    clear_queue(url)
    def broken(book, selection, language, args, out_dir):
        raise ValueError("odd thing")
    monkeypatch.setattr(b, "run_book", broken)
    call(url, "/queue/add", {"id": open_book(app, "pdf")["id"], "chapters": [1]})
    call(url, "/queue/start")
    s = wait_until(lambda: (lambda s: s if not s["running"] and s["queue"][0]["status"] == "error" else None)(call(url, "/status")[1]))
    assert s["queue"][0]["note"] == b.SOMETHING_WENT_WRONG
    assert s["queue"][0]["detail"] == "ValueError: odd thing"
    assert any("Technical detail: ValueError: odd thing" in line for line in s["lines"])
    clear_queue(url)


def test_a_missing_ffmpeg_fails_the_book_plainly(app, monkeypatch):
    # without ffmpeg there would only be WAV files and no audiobook: the book fails, saying what to do
    url = app["url"]
    clear_queue(url)
    monkeypatch.setattr(b, "ffmpeg_exe", lambda: None)
    call(url, "/queue/add", {"id": open_book(app, "pdf")["id"], "chapters": [1]})
    call(url, "/queue/start")
    s = wait_until(lambda: (lambda s: s if not s["running"] and s["queue"][0]["status"] != "waiting" else None)(call(url, "/status")[1]))
    assert s["queue"][0]["status"] == "error" and s["queue"][0]["note"] == b.NO_FFMPEG
    clear_queue(url)


def test_start_with_an_empty_queue_finishes_at_once(app, monkeypatch):
    url = app["url"]
    clear_queue(url)
    sent = []
    monkeypatch.setattr(b, "notify", sent.append)
    assert call(url, "/queue/start")[0] == 200
    s = wait_until(lambda: (lambda s: s if not s["running"] else None)(call(url, "/status")[1]))
    assert not s["error"] and "The queue is finished." in s["lines"]
    assert sent == []                            # nothing read: nothing to tell


def test_a_stopped_queue_sends_no_notification(app, monkeypatch):
    url = app["url"]
    clear_queue(url)
    sent = []
    monkeypatch.setattr(b, "notify", sent.append)
    call(url, "/queue/add", {"id": open_book(app, "epub")["id"], "chapters": [1]})
    assert call(url, "/queue/start")[0] == 200
    wait_until(lambda: call(url, "/status")[1]["queue"][0]["status"] == "running")
    idle(url)
    assert sent == []                            # paused, not finished


@pytest.mark.parametrize("kind, lang, done, failed, expected", [
    ("queue", "en", 3, 0, "The queue is finished: 3 books ready."),
    ("queue", "en", 1, 0, "The queue is finished: 1 book ready."),
    ("queue", "en", 0, 2, "The queue is finished: no book ready, 2 could not be finished."),
    ("queue", "en", 2, 1, "The queue is finished: 2 books ready, 1 could not be finished."),
    ("queue", "fr", 3, 0, "La file d'attente est terminée : 3 livres prêts."),
    ("queue", "fr", 1, 0, "La file d'attente est terminée : 1 livre prêt."),
    ("queue", "fr", 0, 1, "La file d'attente est terminée : aucun livre prêt, 1 n'a pas pu être terminé."),
    ("queue", "fr", 2, 2, "La file d'attente est terminée : 2 livres prêts, 2 n'ont pas pu être terminés."),
    ("queue", "de", 2, 0, "The queue is finished: 2 books ready."),
    ("done", "en", 0, 0, "Le Quai is ready to listen to."),
    ("error", "en", 0, 0, "Le Quai could not be finished."),
    ("done", "fr", 0, 0, "Le livre audio « Le Quai » est prêt."),
    ("error", "fr", 0, 0, "Le livre « Le Quai » n'a pas pu être terminé."),
    ("done", "de", 0, 0, "Le Quai is ready to listen to."),
])
def test_notice_text_plurals(kind, lang, done, failed, expected):
    assert b.notice_text(kind, lang, title="Le Quai", done=done, failed=failed) == expected


def test_a_french_notification_without_the_helper_app_reaches_applescript_as_text(tmp_path, monkeypatch):
    # AppleScript reads no \u escape: the text is passed to osascript as an argument, word for word
    calls = []

    class Done:
        returncode = 0
    monkeypatch.setattr(b.sys, "platform", "darwin")
    monkeypatch.setattr(b, "NOTIFIER", tmp_path / "missing.app")
    monkeypatch.setattr(b.subprocess, "run", lambda command, **k: calls.append(command) or Done())
    for message, shown in ((b.notice_text("done", "fr", title='Les "Misérables"\n\\'), 'Le livre audio « Les "Misérables" \\ » est prêt.'),
                           ("-e quoi", "\u200b-e quoi")):
        calls.clear()
        REAL_NOTIFY(message)
        (command,) = calls
        assert command[0] == "osascript" and command[-1] == shown
        script = "\n".join(command[2:-1:2])
        assert "\\u" not in script and "Mis" not in script and "argv" in script


def test_system_language(monkeypatch):
    class Done:
        stdout = '(\n    "fr-FR",\n    "en-FR"\n)\n'
    monkeypatch.setattr(b.sys, "platform", "darwin")
    monkeypatch.setattr(b.subprocess, "run", lambda *a, **k: Done())
    b.system_language.cache_clear()
    try:
        assert b.system_language() == "fr"

        def missing(*a, **k):
            raise FileNotFoundError("defaults")
        monkeypatch.setattr(b.subprocess, "run", missing)
        b.system_language.cache_clear()
        assert b.system_language() == "en"
        monkeypatch.setattr(b.sys, "platform", "linux")
        monkeypatch.setenv("LANG", "fr_FR.UTF-8")
        b.system_language.cache_clear()
        assert b.system_language() == "fr"
    finally:
        b.system_language.cache_clear()           # the next test reads the real one again


def test_one_notification_at_the_end_of_the_queue_in_the_page_language(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "REPORT", b.REPORT)
    sent = []
    monkeypatch.setattr(b, "notify", sent.append)
    monkeypatch.setattr(b, "system_language", lambda: "en")      # the page's language wins over the Mac's
    monkeypatch.setattr(b, "resume_at_login", lambda on: None)
    monkeypatch.setattr(b, "load_published", lambda: None)
    monkeypatch.setattr(b, "run_book", lambda book, selection, language, args, out_dir: [])
    queue = [{"id": "0", "title": "Ancien", "epub": str(tmp_path / "ancien.epub"), "out": str(tmp_path / "ancien"),
              "chapters": [1], "status": "done", "note": ""}]          # read in an earlier run: not counted
    for i, title in enumerate(("Un", "Deux", "Trois"), 1):
        source = tmp_path / f"{title}.epub"
        if title != "Trois":                                         # Trois is missing: it ends in error
            source.write_bytes(epub_bytes(title=title))
        queue.append({"id": str(i), "title": title, "epub": str(source), "out": str(tmp_path / title),
                      "chapters": [1], "status": "waiting", "note": ""})
    queue_file = tmp_path / ".queue.json"
    queue_file.write_text(json.dumps(queue))
    monkeypatch.setattr(b, "QUEUE_FILE", queue_file)
    url, thread = start_server(free_port())
    try:
        assert get(url, "/status?lang=fr")[0] == 200            # the page, open in French
        assert call(url, "/queue/start")[0] == 200
        wait_until(lambda: len(sent) == 3)
        s = wait_until(lambda: (lambda s: s if not s["running"] else None)(call(url, "/status")[1]))
        assert sent == ["Le livre audio « Un » est prêt.", "Le livre audio « Deux » est prêt.",
                        "La file d'attente est terminée : 2 livres prêts, 1 n'a pas pu être terminé."]
        assert "The queue is finished." in s["lines"]
    finally:
        call(url, "/quit")
        thread.join(10)


def test_queue_order_validation(app):
    url = app["url"]
    clear_queue(url)
    for kind in ("pdf", "epub"):
        call(url, "/queue/add", {"id": open_book(app, kind)["id"], "chapters": [1]})
        time.sleep(0.002)
    a, c = [q["id"] for q in call(url, "/status")[1]["queue"]]
    assert call(url, "/queue/order", {"ids": [c, a]})[0] == 200
    assert [q["id"] for q in call(url, "/status")[1]["queue"]] == [c, a]
    assert [q["id"] for q in json.loads(b.QUEUE_FILE.read_text())] == [c, a]
    # an order that does not name exactly the waiting books is refused, and changes nothing
    for wrong in ([c], [c, a, "ghost"], [c, c], [], None):
        status, reply = call(url, "/queue/order", {"ids": wrong})
        assert status == 409 and "changed" in reply["error"], wrong
        assert [q["id"] for q in call(url, "/status")[1]["queue"]] == [c, a]
    # a body that is not JSON is an error, not a crash
    status, reply = call(url, "/queue/order", raw=b"{not json")
    assert status in (400, 500) and reply["error"]
    assert alive(url)
    clear_queue(url)


def test_order_of_an_empty_queue(app):
    url = app["url"]
    clear_queue(url)
    assert call(url, "/queue/order", {"ids": []})[0] == 200


# ---- the queue file ----

def test_queue_file_comes_back_after_a_restart(app, tmp_path, monkeypatch):
    # a second server, as after a crash: the book that was being read is waiting again, at its place
    monkeypatch.setattr(b, "REPORT", b.REPORT)              # the second server replaces it: give it back after
    queue_file = tmp_path / ".queue.json"
    out = tmp_path / "Livre"
    out.mkdir()
    (out / "01 - Premier.m4a").write_bytes(b"x")
    rows = [{"id": "1", "title": "Un", "epub": str(out / ".source.epub"), "out": str(out), "chapters": [1, 2],
             "status": "running", "note": ""},
            {"id": "2", "title": "Deux", "epub": str(out / ".source.epub"), "out": str(tmp_path / "Deux"), "chapters": [1],
             "status": "done", "note": ""},
            {"id": "3", "title": "Trois", "epub": str(out / ".source.epub"), "out": str(tmp_path / "Trois"), "chapters": [1],
             "status": "error", "note": "boom"}]
    queue_file.write_text(json.dumps(rows))
    monkeypatch.setattr(b, "QUEUE_FILE", queue_file)
    url, thread = start_server(free_port())
    try:
        # it was interrupted, so it carries on by itself: here its book file is gone, so it fails at once
        deadline = time.time() + 10
        while (queue := call(url, "/status")[1]["queue"])[0]["status"] in ("waiting", "running") and time.time() < deadline:
            time.sleep(0.05)
        assert [(q["id"], q["status"]) for q in queue] == [("1", "error"), ("2", "done"), ("3", "error")]
        assert queue[0]["done"] == 1 and queue[0]["chapters"] == 2        # the chapter already made is counted
        assert queue[0]["note"] == b.BOOK_GONE
        assert queue[2]["note"] == "boom" and queue[2]["detail"] == ""     # a row saved before details were kept
    finally:
        call(url, "/quit")
        thread.join(10)
    assert not thread.is_alive()


def test_a_queued_book_resumes_in_the_folder_it_was_given(app, tmp_path, monkeypatch):
    # queued before folders were chosen by book: its folder is used as saved, never chosen again
    old = app["home"] / "Audiobooks" / "Vieux nom"
    old.mkdir(parents=True)
    (old / ".source.epub").write_bytes(epub_bytes(title="Tome 9"))
    queue_file = tmp_path / ".queue.json"
    queue_file.write_text(json.dumps([{"id": "1", "title": "Tome 9", "epub": str(old / ".source.epub"), "out": str(old),
                                       "chapters": [1], "status": "running", "note": ""}]))
    given = []
    monkeypatch.setattr(b, "run_book", lambda book, selection, language, args, out_dir: given.append(out_dir) or [])
    url, thread, errors = start_on(queue_file, monkeypatch)
    try:
        assert not errors, errors
        wait_until(lambda: call(url, "/status")[1]["queue"][0]["status"] == "done")
        assert given == [old]
    finally:
        stop_server(url, thread, errors)


def start_on(queue_file, monkeypatch):
    """A second server on its own queue file; whatever it raises while starting is returned, not lost in its thread."""
    monkeypatch.setattr(b, "REPORT", b.REPORT)              # the second server replaces it: give it back after
    monkeypatch.setattr(b, "QUEUE_FILE", queue_file)
    port = free_port()
    args = argparse.Namespace(out=None, lang=None, model="pocket", voice=None, iphone=False, min_chars=500, speed=1.0,
                              lang_code=None, no_titles=False, plain=False, format="m4a", no_m4b=False)
    errors = []

    def run():
        try:
            b.serve_ui(args, port, False)
        except BaseException as e:                          # noqa: BLE001  the test reports it
            errors.append(e)
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    wait_until(lambda: errors or alive_quietly(url))
    return url, thread, errors


def stop_server(url, thread, errors):
    if not errors:
        call(url, "/quit")
    thread.join(10)
    assert not thread.is_alive()


@pytest.mark.parametrize("content", ["{not json", "", "[{\"id\": \"1\", \"tit"])   # a write cut short, an empty file
def test_a_damaged_queue_file_does_not_stop_the_app(app, tmp_path, monkeypatch, content):
    queue_file = tmp_path / ".queue.json"
    queue_file.write_text(content)
    url, thread, errors = start_on(queue_file, monkeypatch)
    try:
        assert not errors, errors
        assert call(url, "/status")[1]["queue"] == []
    finally:
        stop_server(url, thread, errors)


@pytest.mark.parametrize("content", ["null", "{\"books\": []}", "[1]"])
def test_a_queue_file_of_the_wrong_shape_does_not_stop_the_app(app, tmp_path, monkeypatch, content):
    queue_file = tmp_path / ".queue.json"
    queue_file.write_text(content)
    url, thread, errors = start_on(queue_file, monkeypatch)
    try:
        assert not errors, errors
        assert call(url, "/status")[1]["queue"] == []
    finally:
        stop_server(url, thread, errors)


def alive_quietly(url):
    try:
        return alive(url)
    except OSError:
        return False


# ---- who may drive the app ----

@pytest.mark.parametrize("origin", ["http://evil.example", "null", "http://localhost.evil.example",
                                    "https://127.0.0.1.evil.example"])
def test_another_site_cannot_drive_the_app(app, origin):
    url = app["url"]
    clear_queue(url)
    call(url, "/queue/add", {"id": open_book(app, "pdf")["id"], "chapters": [1]})
    status, reply = call(url, "/queue/start", headers={"Origin": origin})
    assert status == 403 and reply["error"] == "forbidden"
    assert call(url, "/open", headers={"Origin": origin, "X-Name": "x.pdf"}, raw=app["pdf"])[0] == 403
    assert call(url, "/quit", headers={"Origin": origin})[0] == 403
    assert not call(url, "/status")[1]["running"] and alive(url)
    clear_queue(url)


def test_the_page_itself_may_drive_the_app(app):
    url = app["url"]
    assert call(url, "/stop", headers={"Origin": url})[0] == 200
    # and requests sent without an Origin (the command line, curl) are allowed
    assert call(url, "/stop")[0] == 200


def test_a_rebound_host_cannot_drive_the_app(app):
    port = app["url"].rsplit(":", 1)[1]
    conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=10)
    conn.request("POST", "/stop", body=b"{}", headers={"Host": f"evil.example:{port}", "Origin": f"http://evil.example:{port}"})
    status = conn.getresponse().status
    conn.close()
    assert status == 403


# ---- files served ----

def test_audio_is_served_in_ranges_and_never_outside_the_book(app):
    url = app["url"]
    open_book(app, "pdf")
    out = app["home"] / "Audiobooks" / "Le Livre"
    out.mkdir(parents=True, exist_ok=True)
    data = bytes(range(256)) * 4
    (out / "01 - Premier.m4a").write_bytes(data)
    (out.parent / "secret.m4a").write_bytes(b"secret")
    (app["home"] / "secret.wav").write_bytes(b"secret")

    status, headers, body = get(url, "/audio?f=01%20-%20Premier.m4a")
    assert status == 200 and body == data and headers["Content-Type"] == "audio/mp4" and headers["Accept-Ranges"] == "bytes"
    # Safari asks for parts of the file
    status, headers, body = get(url, "/audio?f=01%20-%20Premier.m4a", headers={"Range": "bytes=10-19"})
    assert status == 206 and body == data[10:20] and headers["Content-Range"] == f"bytes 10-19/{len(data)}"
    status, headers, body = get(url, "/audio?f=01%20-%20Premier.m4a", headers={"Range": "bytes=1000-"})
    assert status == 206 and body == data[1000:]
    status, headers, body = get(url, "/audio?f=01%20-%20Premier.m4a", headers={"Range": "bytes=-24"})
    assert status == 206 and body == data[-24:]
    status, headers, body = get(url, "/audio?f=01%20-%20Premier.m4a", headers={"Range": "bytes=0-99999"})
    assert status == 206 and body == data                 # an end past the file is the end of the file

    for name in ("../secret.m4a", "..%2Fsecret.m4a", "../../secret.wav", "%2e%2e/%2e%2e/secret.wav",
                 str(app["home"] / "secret.wav"), "", ".", ".."):
        status, _, body = get(url, f"/audio?f={name}")
        assert status == 404 and b"secret" not in body, name


def test_audio_range_past_the_end(app):
    url = app["url"]
    # the folder the app chose: not "Le Livre" when the test above left a chapter there that is not this book's
    out = Path(open_book(app, "pdf")["out"]).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    (out / "short.m4a").write_bytes(b"0123456789")
    port = int(url.rsplit(":", 1)[1])
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", "/audio?f=short.m4a", headers={"Range": "bytes=100-200"})
    status = conn.getresponse().status
    conn.close()
    assert status == 416


# ---- a finished book played in the page ----

def queue_of(tmp_path, *rows):
    """A queue file with these books (id, title, status), each in its own folder under tmp_path."""
    queue_file = tmp_path / ".queue.json"
    items = []
    for id_, title, status in rows:
        out = tmp_path / id_ / title
        out.mkdir(parents=True)
        items.append({"id": id_, "title": title, "epub": str(out / ".source.epub"), "out": str(out), "chapters": [1, 2],
                      "status": status, "note": ""})
    queue_file.write_text(json.dumps(items))
    return queue_file, [Path(q["out"]) for q in items]


def head(url, path):
    conn = http.client.HTTPConnection("127.0.0.1", int(url.rsplit(":", 1)[1]), timeout=10)
    conn.request("HEAD", path)
    r = conn.getresponse()
    try:
        return r.status, dict(r.getheaders()), r.read()
    finally:
        conn.close()


def listen(url, id_):
    status, _, body = get(url, f"/listen?id={id_}")
    return status, json.loads(body)


def test_queued_audiobook_is_served_in_ranges(app, tmp_path, monkeypatch):
    queue_file, (out,) = queue_of(tmp_path, ("1", "Le Livre", "done"))
    data = bytes(range(256)) * 4000                       # about 1 MB
    (out / "Le Livre.m4b").write_bytes(data)
    (out / "01 - Un.mp3").write_bytes(b"ID3 not really")
    size, path = len(data), "/audio?id=1&f=Le%20Livre.m4b"
    url, thread, errors = start_on(queue_file, monkeypatch)
    try:
        assert not errors, errors
        status, headers, body = get(url, path)
        assert status == 200 and body == data and headers["Content-Type"] == "audio/mp4"
        assert headers["Accept-Ranges"] == "bytes" and headers["Cache-Control"] == "no-store"
        status, headers, body = get(url, path, headers={"Range": "bytes=1000-1999"})
        assert status == 206 and body == data[1000:2000] and headers["Content-Range"] == f"bytes 1000-1999/{size}"
        status, _, body = get(url, path, headers={"Range": "bytes=-24"})
        assert status == 206 and body == data[-24:]
        for wrong in ("bytes=20-10", f"bytes={size}-", "bytes=-0"):        # backwards, past the end, nothing
            status, headers, _ = get(url, path, headers={"Range": wrong})
            assert status == 416 and headers["Content-Range"] == f"bytes */{size}", wrong
        status, _, body = get(url, path, headers={"Range": "bytes=0-1,5-6"})   # several ranges: the whole file
        assert status == 200 and body == data
        status, headers, body = head(url, path)
        assert status == 200 and headers["Content-Length"] == str(size) and body == b""
        assert head(url, "/audio?id=1&f=missing.m4b")[0] == 404 and head(url, "/status")[0] == 404
        assert get(url, "/audio?id=1&f=01%20-%20Un.mp3")[1]["Content-Type"] == "audio/mpeg"
    finally:
        stop_server(url, thread, errors)


def test_queued_audio_never_leaves_its_folder(app, tmp_path, monkeypatch):
    queue_file, (out,) = queue_of(tmp_path, ("1", "Le Livre", "done"))
    (out / "Le Livre.m4b").write_bytes(b"the book")
    for name in ("secret.m4a", "secret.wav"):
        (tmp_path / name).write_bytes(b"secret")
        (out.parent / name).write_bytes(b"secret")
    for name in (".tmp-Le Livre.m4b", "cover.jpg", ".queue.json", ".made_with.json"):
        (out / name).write_bytes(b"secret")
    (out / "lien.m4a").symlink_to(tmp_path / "secret.m4a")   # a link in the folder that leads out of it
    url, thread, errors = start_on(queue_file, monkeypatch)
    try:
        assert not errors, errors
        for query in ("id=1&f=../secret.m4a", "id=1&f=..%2Fsecret.m4a", "id=1&f=%2e%2e/secret.wav",
                      f"id=1&f={tmp_path / 'secret.wav'}", "id=1&f=.tmp-Le%20Livre.m4b", "id=1&f=cover.jpg",
                      "id=1&f=.queue.json", "id=1&f=.made_with.json", "id=1&f=", "id=1&f=.", "id=1&f=..", "id=1",
                      "id=9&f=Le%20Livre.m4b", "id=../x&f=Le%20Livre.m4b", "id=&f=Le%20Livre.m4b", "id=1&f=lien.m4a"):
            status, _, body = get(url, "/audio?" + query)
            assert status == 404 and b"secret" not in body, query
        assert get(url, "/audio?id=1&f=Le%20Livre.m4b")[2] == b"the book"
    finally:
        stop_server(url, thread, errors)


def test_audio_streams_and_survives_a_dropped_connection(app, tmp_path, monkeypatch, capsys):
    queue_file, (out,) = queue_of(tmp_path, ("1", "Le Livre", "done"))
    data = bytes(range(256)) * 32000                      # 8 MB: more than a socket holds
    (out / "Le Livre.m4b").write_bytes(data)
    url, thread, errors = start_on(queue_file, monkeypatch)
    try:
        assert not errors, errors

        def whole_file_in_memory(self):
            raise AssertionError(f"{self} read whole")
        monkeypatch.setattr(Path, "read_bytes", whole_file_in_memory)
        status, _, body = get(url, "/audio?id=1&f=Le%20Livre.m4b", headers={"Range": "bytes=100-"})
        assert status == 206 and body == data[100:]
        port = int(url.rsplit(":", 1)[1])
        for _ in range(3):                                # the browser drops a range when the player seeks
            with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
                sock.sendall(f"GET /audio?id=1&f=Le%20Livre.m4b HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode())
                assert sock.recv(12).startswith(b"HTTP/1.0 200")
        time.sleep(0.5)
        assert alive(url)
        assert "Traceback" not in capsys.readouterr().err
    finally:
        monkeypatch.undo()
        stop_server(url, thread, errors)


def test_status_says_when_a_book_can_be_played(app, tmp_path, monkeypatch):
    queue_file, outs = queue_of(tmp_path, ("1", "Le Livre", "done"), ("2", "Sans livre", "done"), ("3", "Attend", "waiting"),
                                ("4", "Rien", "done"), ("5", "Raté", "error"))
    (outs[0] / "Le Livre.m4b").write_bytes(b"not audio")
    (outs[1] / "01 - Premier.wav").write_bytes(b"x")
    (outs[1] / ".tmp-02 - Second.wav").write_bytes(b"x")
    (outs[2] / "Attend.m4b").write_bytes(b"x")
    (outs[3] / "cover.jpg").write_bytes(b"x")
    (outs[4] / "Raté.m4b").write_bytes(b"x")
    url, thread, errors = start_on(queue_file, monkeypatch)
    try:
        assert not errors, errors
        assert [q["listen"] for q in call(url, "/status")[1]["queue"]] == [True, True, False, False, True]
        assert listen(url, "1") == (200, {"title": "Le Livre", "file": "Le Livre.m4b", "chapters": []})
        assert listen(url, "2") == (200, {"title": "Sans livre", "file": "",
                                          "chapters": [{"title": "Premier", "file": "01 - Premier.wav"}]})
        for wanted in ("9", "4", "3", ""):
            assert listen(url, wanted) == (404, {"error": "No audio yet for this book."}), wanted
    finally:
        stop_server(url, thread, errors)


def test_a_finished_book_added_again_cannot_be_played_while_waiting_or_read(app, tmp_path, monkeypatch):
    # the same book added again (another voice): its finished row shares the folder that will be rewritten or trashed
    queue_file, (out,) = queue_of(tmp_path, ("1", "Le Quai", "done"))
    (out / "Le Quai.m4b").write_bytes(b"old audiobook, about to be rewritten")
    items = json.loads(queue_file.read_text())
    queue_file.write_text(json.dumps(items + [{**items[0], "id": "2", "status": "waiting"}]))
    url, thread, errors = start_on(queue_file, monkeypatch)
    try:
        assert not errors, errors
        assert [q["listen"] for q in call(url, "/status")[1]["queue"]] == [False, False]
        assert listen(url, "1")[0] == 404
        assert get(url, "/audio?id=1&f=Le%20Quai.m4b")[0] == 404
    finally:
        stop_server(url, thread, errors)


def test_chapters_from_100_on_are_offered_in_order(app, tmp_path, monkeypatch):
    queue_file, (out,) = queue_of(tmp_path, ("1", "Long", "done"))
    for name in ("100 - Cent.m4a", "11 - Onze.m4a", "99 - Fin - ou presque.m4a", "101 - Cent un.m4a", "02 - Deux.m4a"):
        (out / name).write_bytes(b"x")
    url, thread, errors = start_on(queue_file, monkeypatch)
    try:
        assert not errors, errors
        status, found = listen(url, "1")
        assert status == 200 and found["chapters"] == [
            {"title": "Deux", "file": "02 - Deux.m4a"}, {"title": "Onze", "file": "11 - Onze.m4a"},
            {"title": "Fin - ou presque", "file": "99 - Fin - ou presque.m4a"},
            {"title": "Cent", "file": "100 - Cent.m4a"}, {"title": "Cent un", "file": "101 - Cent un.m4a"}]
        assert get(url, "/audio?id=1&f=100%20-%20Cent.m4a")[0] == 200
    finally:
        stop_server(url, thread, errors)


def test_a_book_being_read_cannot_be_played(app):
    url = app["url"]
    clear_queue(url)
    shown = open_book(app, "epub")
    call(url, "/queue/add", {"id": shown["id"], "chapters": [1]})
    call(url, "/queue/start")
    q = wait_until(lambda: (lambda q: q if q["status"] == "running" else None)(call(url, "/status")[1]["queue"][0]))
    out = app["home"] / "Audiobooks" / "Le Quai"
    (out / "Le Quai.m4b").write_bytes(b"being written")
    assert not call(url, "/status")[1]["queue"][0]["listen"]
    assert listen(url, q["id"])[0] == 404
    assert get(url, f"/audio?id={q['id']}&f=Le%20Quai.m4b")[0] == 404
    clear_queue(url)


def test_cover_and_voice_refuse_paths(app):
    url = app["url"]
    secret = app["home"] / "secret.png"
    secret.write_bytes(b"secret")
    book = open_book(app, "bare")                         # shown, and without a cover
    # the id only ever names a book of the queue, never a path
    for path in ("/cover?id=../secret.png", f"/cover?id={secret}", "/cover?id=..%2F..%2Fsecret.png",
                 "/voice?s=../../secret", f"/voice?s={secret.with_suffix('')}", "/voice?s="):
        status, _, body = get(url, path)
        assert status == 404 and b"secret" not in body, path
    call(url, "/discard", {"id": book["id"]})


def test_a_voice_sample_made_earlier_is_played(app):
    url = app["url"]
    voices = app["home"] / "Audiobooks" / ".voices"
    voices.mkdir(parents=True, exist_ok=True)
    (voices / "pocket--fr--alba.wav").write_bytes(b"RIFF....WAVE")
    status, headers, body = get(url, "/voice?s=pocket--fr--alba")
    assert status == 200 and headers["Content-Type"] == "audio/wav" and body == b"RIFF....WAVE"
    assert "pocket--fr--alba" in call(url, "/status")[1]["samples"]


# ---- the user's own voice ----

def wav(seconds):
    buf = io.BytesIO()
    t = np.arange(int(24000 * seconds)) / 24000
    soundfile.write(buf, (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), 24000, format="WAV")
    return buf.getvalue()


def test_my_voice_needs_consent(app):
    url = app["url"]
    for headers in ({}, {"X-Consent": "no"}, {"X-Consent": "YES "}):
        status, reply = call(url, "/myvoice", headers={"X-Name": "Moi", "X-Ext": "wav", **headers}, raw=wav(8))
        assert status == 400 and "Confirm" in reply["error"]
    mine = app["home"] / "Audiobooks" / ".voices" / "mine"
    assert not mine.exists() or not list(mine.iterdir())   # nothing was kept
    assert call(url, "/status")[1]["my_voices"] == []


def test_my_voice_kept_then_deleted(app):
    url = app["url"]
    idle(url)
    consent = {"X-Consent": "yes", "X-Ext": "wav"}
    status, reply = call(url, "/myvoice", headers={"X-Name": "..%2F..%2FMa%20voix%20%C3%A0%20moi", **consent}, raw=wav(8))
    assert status == 200, reply
    voice = reply["voice"]
    assert voice["id"] == "ma-voix-a-moi" and voice["name"] == "../../Ma voix à moi"   # the file name is made safe
    mine = app["home"] / "Audiobooks" / ".voices" / "mine"
    assert (mine / "ma-voix-a-moi.wav").is_file() and not list(mine.glob(".tmp-*"))
    assert {"id": "ma-voix-a-moi", "name": "../../Ma voix à moi"} in call(url, "/status")[1]["my_voices"]
    # a second voice with the same name does not replace the first
    assert call(url, "/myvoice", headers={"X-Name": "Ma%20voix%20%C3%A0%20moi", **consent}, raw=wav(6))[1]["voice"]["id"] == "ma-voix-a-moi-2"
    # deleting something that is not a voice name does nothing
    assert call(url, "/myvoice/delete", {"id": "../mine/ma-voix-a-moi"})[0] == 200
    assert (mine / "ma-voix-a-moi.wav").is_file()
    assert call(url, "/myvoice/delete", {"id": "ma-voix-a-moi"})[0] == 200
    assert not (mine / "ma-voix-a-moi.wav").exists() and not (mine / "ma-voix-a-moi.json").exists()
    call(url, "/myvoice/delete", {"id": "ma-voix-a-moi-2"})     # leave no voice behind for the other tests
    assert call(url, "/status")[1]["my_voices"] == []


@pytest.mark.parametrize("data,words", [(b"not a sound at all", "not a recording"), (None, "lasts 2 seconds")])
def test_my_voice_that_cannot_be_used(app, data, words):
    data = wav(2) if data is None else data
    status, reply = call(app["url"], "/myvoice", headers={"X-Consent": "yes", "X-Name": "Court", "X-Ext": "wav"}, raw=data)
    assert status == 400 and words in reply["error"]
    mine = app["home"] / "Audiobooks" / ".voices" / "mine"
    assert not list(mine.glob("court*")) and not list(mine.glob(".tmp-*"))   # nothing half made is left


def test_voices_unknown_are_refused(app):
    url = app["url"]
    idle(url)
    for job in ({"model": "pocket", "lang": "fr", "voices": ["nobody"]}, {"model": "nope", "lang": "fr", "voices": ["x"]},
                {"model": "clone", "lang": "fr", "voices": ["not-mine"]}, {}):
        status, reply = call(url, "/voices", job)
        assert status == 400 and reply["error"], job
    assert not call(url, "/status")[1]["running"]


# ---- a night without anyone watching ----

def test_the_queue_starts_again_by_itself_at_login_only_while_books_wait(app):
    url = app["url"]
    clear_queue(url)
    app["login"].clear()
    call(url, "/queue/add", {"id": open_book(app, "pdf")["id"], "chapters": [1]})
    call(url, "/queue/start")
    wait_until(lambda: call(url, "/status")[1]["queue"][0]["status"] == "running")
    assert app["login"] == [True]                          # reading: a power cut or a restart would carry on
    idle(url)
    assert app["login"][-1] is False                       # stopped on purpose: nothing starts at login
    clear_queue(url)
    app["login"].clear()
    call(url, "/queue/start")
    wait_until(lambda: not call(url, "/status")[1]["running"])
    assert app["login"] == [True, False]                   # the queue finished: taken away


@pytest.mark.parametrize("at_login", [False, True])
def test_an_interrupted_reading_carries_on_by_itself(tmp_path, monkeypatch, at_login):
    # after a crash the app is opened again by hand: the page opens and the reading carries on;
    # at login it is started by the system: the reading carries on, and no page pops up
    monkeypatch.setattr(b, "REPORT", b.REPORT)
    sent = []
    monkeypatch.setattr(b, "notify", sent.append)
    monkeypatch.setattr(b, "system_language", lambda: "fr")      # no page asked: the Mac's language
    monkeypatch.setattr(b, "resume_at_login", lambda on: None)
    monkeypatch.setattr(b, "load_published", lambda: None)
    if at_login:
        monkeypatch.setenv("BOOK2AUDIO_RESTARTED", "queue")
    opened, read = [], []
    monkeypatch.setattr(b.webbrowser, "open", opened.append)

    def fake_run_book(book, selection, language, args, out_dir):
        read.append(book.title)
        return ["1 passage the voice could not read was left out."]
    monkeypatch.setattr(b, "run_book", fake_run_book)
    source = tmp_path / "livre.epub"
    source.write_bytes(epub_bytes(title="Le Quai"))
    queue_file = tmp_path / ".queue.json"
    queue_file.write_text(json.dumps([{"id": "1", "title": "Le Quai", "epub": str(source), "out": str(tmp_path / "out"),
                                       "chapters": [1], "status": "running", "note": ""}]))
    monkeypatch.setattr(b, "QUEUE_FILE", queue_file)
    port = free_port()
    args = argparse.Namespace(out=None, lang=None, model="pocket", voice=None, iphone=False, min_chars=500, speed=1.0,
                              lang_code=None, no_titles=False, plain=False, format="m4a", no_m4b=False)
    thread = threading.Thread(target=b.serve_ui, args=(args, port, True), daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    try:
        q = wait_until(lambda: (lambda q: q if q[0]["status"] == "done" else None)(call(url, "/status")[1]["queue"])
                       if _up(url) else None)
        assert read == ["Le Quai"]
        assert q[0]["note"] == "1 passage the voice could not read was left out."
        assert opened == ([] if at_login else [f"{url}/"])
        wait_until(lambda: sent)
        assert sent == ["Le livre audio « Le Quai » est prêt."]    # a single book: its own message, no summary
    finally:
        call(url, "/quit")
        thread.join(10)


def _up(url):
    try:
        return urllib.request.urlopen(url + "/status", timeout=1).status == 200
    except OSError:
        return False


# ---- two books with the same title ----

def test_two_books_with_the_same_title_do_not_share_a_folder(app):
    url = app["url"]
    clear_queue(url)
    first = epub_bytes(title="Tome 1", author="Anne A", chapters=("Chapitre 1", "Chapitre 2"))
    second = epub_bytes(title="Tome 1", author="Bruno B", chapters=("Chapitre 1", "Chapitre 2"), cover=False)
    a = call(url, "/open", headers={"X-Name": "tome1.epub"}, raw=first)[1]
    b2 = call(url, "/open", headers={"X-Name": "tome1.epub", "X-Background": "1"}, raw=second)[1]
    assert a["out"] == "~/Audiobooks/Tome 1" and b2["out"] == "~/Audiobooks/Tome 1 - Bruno B"
    assert call(url, "/queue/add", {"id": a["id"], "chapters": [1]})[1]["out"] == "~/Audiobooks/Tome 1"
    assert call(url, "/queue/start")[0] == 200
    wait_until(lambda: call(url, "/status")[1]["queue"][0]["status"] == "running")
    # the other "Tome 1" is not the one being read: it is queued beside it, not refused or replaced
    status, reply = call(url, "/queue/add", {"id": b2["id"], "chapters": [1, 2]})
    assert status == 200 and reply["out"] == "~/Audiobooks/Tome 1 - Bruno B"
    queue = call(url, "/status")[1]["queue"]
    assert len(queue) == 2 and [q["cover"] for q in queue] == [True, False]
    saved = json.loads(b.QUEUE_FILE.read_text())
    assert [Path(q["epub"]).read_bytes() for q in saved] == [first, second]
    idle(url)
    # a chapter made for the first book is done for it, not for the second
    (app["home"] / "Audiobooks" / "Tome 1" / "01 - Chapitre 1.m4a").write_bytes(b"x")
    again = call(url, "/open", headers={"X-Name": "tome1.epub"}, raw=first)[1]
    other = call(url, "/open", headers={"X-Name": "tome1.epub", "X-Background": "1"}, raw=second)[1]
    assert again["out"] == "~/Audiobooks/Tome 1" and other["out"] == "~/Audiobooks/Tome 1 - Bruno B"
    assert [c["done"] for c in again["chapters"]] == [True, False]
    assert [c["done"] for c in other["chapters"]] == [False, False]
    call(url, "/discard", {"ids": [again["id"], other["id"]]})
    clear_queue(url)


# ---- chapters made with another voice ----

def reading(voice, model="pocket", lang="fr"):
    return b.reading_key(argparse.Namespace(model=model, voice=voice, speed=1.0, lang_code=None), lang)


def made_folder(app, title, voice, data: bytes):
    """A book's folder, made by the page from this EPUB (its .source), holding its first chapter, made with this voice."""
    out = app["home"] / "Audiobooks" / title
    out.mkdir(parents=True, exist_ok=True)
    (out / ".source.epub").write_bytes(data)
    (out / "01 - Premier.m4a").write_bytes(b"x")
    b.save_made_with(out, {"01 - Premier.m4a": reading(voice)})
    return out


def test_open_says_which_voice_made_each_chapter(app):
    url = app["url"]
    data = epub_bytes(title="Faite avant")
    made_folder(app, "Faite avant", "juergen", data)
    book = call(url, "/open", headers={"X-Name": "faite.epub"}, raw=data)[1]
    assert book["out"] == "~/Audiobooks/Faite avant"
    assert [c["done"] for c in book["chapters"]] == [True, False, False]
    assert book["chapters"][0]["made"] == {"model": "pocket", "voice": "juergen", "lang": "fr", "same": True}
    assert book["chapters"][1]["made"] is None
    assert call(url, "/status")[1]["book_made"] == {"1": {"model": "pocket", "voice": "juergen", "lang": "fr", "same": True}}
    call(url, "/discard", {"ids": [book["id"]]})


def test_the_server_says_whether_a_chapter_is_the_same_reading(app):
    # the page shows "done" only for what run_book keeps: decided by the server, with every part of the reading key
    url = app["url"]
    data = epub_bytes(title="Faite ailleurs")
    out = made_folder(app, "Faite ailleurs", "juergen", data)
    files = {"01 - Premier.m4a": {**reading("juergen"), "lang": "fr-fr"},     # the command line, dc:language fr-FR
             "02 - Second.m4a": {**reading("juergen"), "speed": 1.2},         # --speed 1.2: the page cannot choose it
             "03 - Troisième.m4a": {**reading("juergen"), "lang_code": "f"}}   # --lang-code
    for name in files:
        (out / name).write_bytes(b"x")
    b.save_made_with(out, files)
    book = call(url, "/open", headers={"X-Name": "ailleurs.epub"}, raw=data)[1]
    assert [c["made"] for c in book["chapters"]] == [
        {"model": "pocket", "voice": "juergen", "lang": "fr", "same": True},
        {"model": "pocket", "voice": "juergen", "lang": "fr", "same": False},
        {"model": "pocket", "voice": "juergen", "lang": "fr", "same": False}]
    assert [m["same"] for m in call(url, "/status")[1]["book_made"].values()] == [True, False, False]
    call(url, "/discard", {"ids": [book["id"]]})


def test_queue_count_ignores_chapters_of_another_voice(app, tmp_path, monkeypatch):
    url = app["url"]
    clear_queue(url)
    data = epub_bytes(title="Autre voix")
    out = made_folder(app, "Autre voix", "a", data)
    book = call(url, "/open", headers={"X-Name": "autre.epub"}, raw=data)[1]
    call(url, "/queue/add", {"id": book["id"], "chapters": [1, 2], "model": "pocket", "voice": "b", "lang": "fr"})
    assert call(url, "/status")[1]["queue"][0]["done"] == 0                  # chapter 1 will be read again with voice b
    assert json.loads(b.QUEUE_FILE.read_text())[0]["key"] == reading("b")
    book = call(url, "/open", headers={"X-Name": "autre.epub"}, raw=data)[1]
    call(url, "/queue/add", {"id": book["id"], "chapters": [1, 2], "model": "pocket", "voice": "a", "lang": "fr"})
    assert call(url, "/status")[1]["queue"][0]["done"] == 1                  # the same voice: chapter 1 is done
    clear_queue(url)
    # a queue saved before the record existed has no key: its count is the files, as before
    queue_file = tmp_path / ".queue.json"
    queue_file.write_text(json.dumps([{"id": "1", "title": "Autre voix", "epub": str(out / ".source.epub"), "out": str(out),
                                       "chapters": [1, 2], "model": "pocket", "voice": "b", "lang": "fr", "status": "done", "note": ""}]))
    url2, thread, errors = start_on(queue_file, monkeypatch)
    try:
        assert not errors, errors
        assert call(url2, "/status")[1]["queue"][0]["done"] == 1
    finally:
        stop_server(url2, thread, errors)


# ---- the time of the whole queue

def queue_book(app, title, chapters, model="pocket"):
    book = call(app["url"], "/open", headers={"X-Name": f"{title}.epub"}, raw=epub_bytes(title=title))[1]
    assert call(app["url"], "/queue/add", {"id": book["id"], "chapters": chapters, "model": model, "lang": "fr"})[0] == 200
    return next(q for q in json.loads(b.QUEUE_FILE.read_text()) if q["title"] == title)


def test_queued_book_keeps_its_chapter_sizes(app):
    clear_queue(app["url"])
    item = queue_book(app, "Les Tailles", [2, 3])
    assert item["chapters"] == [2, 3] and len(item["sizes"]) == 2 and all(n > 1000 for n in item["sizes"])
    clear_queue(app["url"])


def test_status_gives_the_time_for_the_waiting_queue(app, monkeypatch):
    url = app["url"]
    clear_queue(url)
    monkeypatch.setattr(b, "_synth_cache", {})                # no model loaded: the first load counts
    b.SPEEDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    b.SPEEDS_FILE.write_text(json.dumps({"pocket": 2.0}))
    b.LOAD_FILE.write_text(json.dumps({"pocket": 7}))
    try:
        one, two = queue_book(app, "Premier tome", [1, 2]), queue_book(app, "Second tome", [1, 2, 3])
        expected = 7 + (sum(one["sizes"]) + sum(two["sizes"])) / 15 / 2.0
        assert abs(call(url, "/status")[1]["queue_left"] - expected) < 0.01
        call(url, "/queue/remove", {"id": two["id"]})
        assert abs(call(url, "/status")[1]["queue_left"] - (7 + sum(one["sizes"]) / 15 / 2.0)) < 0.01
        queue_book(app, "Sans vitesse", [1], model="kyutai")    # never measured anywhere: no time rather than a wrong one
        assert call(url, "/status")[1]["queue_left"] is None
        clear_queue(url)
        assert call(url, "/status")[1]["queue_left"] is None
    finally:
        b.SPEEDS_FILE.unlink()
        b.LOAD_FILE.unlink()


def test_an_old_queue_file_gets_its_sizes(app, tmp_path, monkeypatch):
    folder = tmp_path / "Ancien"
    folder.mkdir()
    (folder / ".source.epub").write_bytes(epub_bytes(title="Ancien"))
    queue_file = tmp_path / ".queue.json"
    queue_file.write_text(json.dumps([{"id": "1", "title": "Ancien", "epub": str(folder / ".source.epub"), "out": str(folder),
                                       "chapters": [1, 3], "model": "pocket", "lang": "fr", "status": "waiting", "note": ""}]))
    url, thread, errors = start_on(queue_file, monkeypatch)
    try:
        assert not errors, errors
        wait_until(lambda: call(url, "/status")[1]["queue_left"] is not None)
        assert len(json.loads(queue_file.read_text())[0]["sizes"]) == 2       # measured once, and kept
    finally:
        stop_server(url, thread, errors)
