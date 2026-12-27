"""Several books dropped at once, and the order of the queue, through the page's own requests."""
import json
import socket
import sys
import threading
import time
import argparse
import urllib.error
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import book2audio as b  # noqa: E402
import pdf_fixtures  # noqa: E402


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    home = tmp_path_factory.mktemp("home")
    patch = pytest.MonkeyPatch()
    patch.setenv("HOME", str(home))
    patch.setattr(b, "QUEUE_FILE", home / "Audiobooks" / ".queue.json")

    def fake_run_book(book, selection, language, args, out_dir):     # reads nothing, until it is paused
        b.REPORT.plan([{"n": n, "title": book.chapters[n - 1].title, "chars": 1000, "done": False} for n in selection])
        while True:
            b.REPORT.progress(1, 100, 0.1)
            time.sleep(0.05)
    patch.setattr(b, "run_book", fake_run_book)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    args = argparse.Namespace(out=None, lang=None, model="pocket", voice=None, iphone=False, min_chars=500, speed=1.0,
                              lang_code=None, no_titles=False, plain=False, format="m4a", no_m4b=False)
    threading.Thread(target=b.serve_ui, args=(args, port, False), daemon=True).start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            urllib.request.urlopen(url + "/status", timeout=1)
            break
        except OSError:
            time.sleep(0.1)
    books = {}
    for name in ("Un", "Deux", "Trois"):
        path = home / f"{name}.pdf"
        pdf_fixtures.make(str(path), outline=True, title=name)
        books[name] = path.read_bytes()
    yield url, books
    patch.undo()


def call(url, path, data=None, headers=None, raw=None):
    body = raw if raw is not None else (json.dumps(data or {}).encode() if data is not None or path != "/status" else None)
    req = urllib.request.Request(url + path, data=body, headers=headers or {}, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_several_books_then_reorder_the_queue(app):
    url, books = app
    _, one = call(url, "/open", headers={"X-Name": "un.pdf"}, raw=books["Un"])
    _, two = call(url, "/open", headers={"X-Name": "deux.pdf", "X-Background": "1"}, raw=books["Deux"])
    _, three = call(url, "/open", headers={"X-Name": "trois.pdf", "X-Background": "1"}, raw=books["Trois"])
    assert len({one["id"], two["id"], three["id"]}) == 3 and two["title"] == "Deux"

    # each tab queues its own book, with its own chapters, whichever one the page shows
    assert call(url, "/queue/add", {"id": one["id"], "chapters": [1, 3], "model": "pocket", "lang": "fr"})[0] == 200
    assert call(url, "/queue/start")[0] == 200
    assert call(url, "/select", {"id": two["id"]})[0] == 200
    assert call(url, "/queue/add", {"id": three["id"], "chapters": [2], "model": "pocket", "lang": "fr"})[0] == 200
    assert call(url, "/queue/add", {"id": two["id"], "chapters": [1, 2, 3, 4], "model": "pocket", "lang": "fr"})[0] == 200
    assert call(url, "/queue/add", {"id": two["id"], "chapters": [1]})[0] == 400        # already queued: its tab is gone

    for _ in range(50):                                # the first one is being read
        _, s = call(url, "/status")
        if any(q["status"] == "running" for q in s["queue"]):
            break
        time.sleep(0.1)
    queue = {q["title"]: q for q in s["queue"]}
    assert [q["title"] for q in s["queue"]] == ["Un", "Trois", "Deux"] and queue["Un"]["status"] == "running"
    assert queue["Un"]["chapters"] == 2 and queue["Trois"]["chapters"] == 1
    assert s["kind"] == "Book 1 of 3"

    # the waiting books change places; the one being read cannot be part of a new order
    assert call(url, "/queue/order", {"ids": [queue["Deux"]["id"], queue["Trois"]["id"]]})[0] == 200
    assert [q["title"] for q in call(url, "/status")[1]["queue"]] == ["Un", "Deux", "Trois"]
    status, reply = call(url, "/queue/order", {"ids": [queue["Trois"]["id"], queue["Un"]["id"], queue["Deux"]["id"]]})
    assert status == 409
    assert [q["title"] for q in call(url, "/status")[1]["queue"]] == ["Un", "Deux", "Trois"]
    call(url, "/stop")


def test_a_closed_tab_cannot_be_queued(app):
    url, books = app
    _, book = call(url, "/open", headers={"X-Name": "un.pdf"}, raw=books["Un"])
    assert call(url, "/discard", {"id": book["id"]})[0] == 200
    assert call(url, "/select", {"id": book["id"]})[0] == 404
    assert call(url, "/queue/add", {"id": book["id"], "chapters": [1]})[0] == 400


def test_tabs_left_behind_are_freed_together(app):
    url, books = app
    ids = [call(url, "/open", headers={"X-Name": f"{n}.pdf", "X-Background": "1"}, raw=books[n])[1]["id"] for n in ("Un", "Deux")]
    assert call(url, "/discard", {"ids": ids})[0] == 200          # what the page sends when it is left
    assert all(call(url, "/select", {"id": i})[0] == 404 for i in ids)


def test_queue_time_while_a_book_is_read(app, tmp_path, monkeypatch):
    url, books = app
    monkeypatch.setattr(b, "SPEEDS_FILE", tmp_path / "speeds.json")
    monkeypatch.setattr(b, "LOAD_FILE", tmp_path / "load.json")
    (tmp_path / "speeds.json").write_text(json.dumps({"pocket": 2.0}))

    def run_book(book, selection, language, args, out_dir):     # 10 min left in this book, until it is paused
        b.REPORT.plan([{"n": n, "title": book.chapters[n - 1].title, "chars": 1000, "done": False} for n in selection])
        while True:
            b.REPORT.progress(1, 100, 0.1, b.Tracker(9000, speed=1.0))
            time.sleep(0.05)
    monkeypatch.setattr(b, "run_book", run_book)

    def queue_left_while_reading():
        for _ in range(100):
            _, s = call(url, "/status")
            if s["running"] and s["queue_left"] is not None or s["running"] and s["total"]:
                return s
            time.sleep(0.05)
        raise AssertionError("not reading")

    def stop_and_clear():
        call(url, "/stop")
        for _ in range(100):
            if not call(url, "/status")[1]["running"]:
                break
            time.sleep(0.05)
        for q in call(url, "/status")[1]["queue"]:
            call(url, "/queue/remove", {"id": q["id"]})

    stop_and_clear()
    _, one = call(url, "/open", headers={"X-Name": "un.pdf"}, raw=books["Un"])
    _, two = call(url, "/open", headers={"X-Name": "deux.pdf", "X-Background": "1"}, raw=books["Deux"])
    assert call(url, "/queue/add", {"id": one["id"], "chapters": [1], "model": "pocket", "lang": "fr"})[0] == 200
    assert call(url, "/queue/start")[0] == 200
    assert queue_left_while_reading()["queue_left"] is None        # one book: its own time is shown, not the queue's
    assert call(url, "/queue/add", {"id": two["id"], "chapters": [1, 2], "model": "pocket", "lang": "fr"})[0] == 200
    second = next(q for q in json.loads(b.QUEUE_FILE.read_text()) if q["title"] == "Deux")
    own = sum(second["sizes"]) / 15 / 2.0
    left = queue_left_while_reading()["queue_left"]
    assert left is not None and abs(left - (600 + own)) < 5        # 10 min for this book, then the next one
    stop_and_clear()
