"""The web page itself: its script parses, the French interface leaves nothing in English, and a real browser can set up several books and order the queue."""
import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import book2audio as b  # noqa: E402

NODE = shutil.which("node")
REAL_HOME = Path.home()                              # read before any test puts another one in its place
# On a developer's machine a missing tool skips these tests; in CI it fails them, so they never stop running unseen.
IN_CI = bool(os.environ.get("CI"))
if IN_CI and not NODE:
    raise RuntimeError("node is needed in CI for the page tests")
needs_node = pytest.mark.skipif(not NODE, reason="node is not installed")


def skip_or_fail(message):
    (pytest.fail if IN_CI else pytest.skip)(message)


def playwright_api():
    try:
        import playwright.sync_api as api
        return api
    except ImportError:
        skip_or_fail("the playwright package is not installed")

HTML_PART, SCRIPT_REST = b.PAGE.split("<script>", 1)
SCRIPT = SCRIPT_REST.split("</script>", 1)[0]


# ---- helpers

def french_of(texts, label=False):
    """Runs the page's own french() in node, on many texts at once (one node start is ~50 ms)."""
    # Everything the translation needs is defined before KEEP; the rest of the script wants a DOM.
    code = SCRIPT[:SCRIPT.index("const KEEP")] + """
const input = JSON.parse(require("fs").readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(input.texts.map(t => french(t, input.label))));
"""
    out = subprocess.run([NODE, "-e", code], input=json.dumps({"texts": list(texts), "label": label}),
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


_cache = {}


def fr(text, label=False):
    if (text, label) not in _cache:
        _cache[(text, label)] = french_of([text], label)[0]
    return _cache[(text, label)]


def still_english(text, label=False):
    return fr(text, label) == text


class PageText(HTMLParser):
    """The text and spoken labels of the page as it is first drawn, outside the parts kept as the book wrote them."""
    KEEP_IDS = {"log", "title", "tabs", "cscript", "chapters"}
    VOID = {"meta", "link", "input", "img", "br", "hr", "source"}

    def __init__(self):
        super().__init__()
        self.stack, self.texts, self.attrs, self.data_labels = [], [], [], []

    def kept(self):
        return any(tag in ("script", "style", "title") or i in self.KEEP_IDS for tag, i in self.stack)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("data-label"):
            self.data_labels.append(attrs["data-label"])
        if not self.kept():
            self.attrs += [attrs[a] for a in ("title", "aria-label", "placeholder") if attrs.get(a)]
        if tag not in self.VOID:
            self.stack.append((tag, attrs.get("id")))

    def handle_endtag(self, tag):
        for k in range(len(self.stack) - 1, -1, -1):
            if self.stack[k][0] == tag:
                del self.stack[k:]
                break

    def handle_data(self, data):
        if data.strip() and not self.kept():
            self.texts.append(data)


def page_text():
    p = PageText()
    p.feed(HTML_PART)
    return p


# ---- (1) the script itself

@needs_node
def test_the_page_script_parses(tmp_path):
    # a syntax error anywhere in the script leaves the whole page blank and dead
    js = tmp_path / "page.js"
    js.write_text(SCRIPT, encoding="utf-8")
    out = subprocess.run([NODE, "--check", str(js)], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr


def test_one_script_and_the_page_is_closed():
    assert b.PAGE.count("<script>") == 1 and b.PAGE.count("</script>") == 1
    assert b.PAGE.rstrip().endswith("</html>")


def test_every_element_the_script_uses_is_on_the_page():
    # $("x") on a missing id throws on the first click or poll, and the page stops updating
    used = set(re.findall(r'\$\("([\w-]+)"\)', SCRIPT)) | set(re.findall(r'getElementById\("([\w-]+)"\)', SCRIPT))
    ids = set(re.findall(r'\bid="([\w-]+)"', HTML_PART))
    assert used and not used - ids, sorted(used - ids)


def test_ids_are_unique():
    ids = re.findall(r'\bid="([\w-]+)"', HTML_PART)
    assert len(ids) == len(set(ids)), sorted({i for i in ids if ids.count(i) > 1})


def test_no_word_is_translated_twice():
    # a key written twice in WORDS: JavaScript silently keeps the last one
    words = SCRIPT[SCRIPT.index("const WORDS"):SCRIPT.index("Object.keys(LANGS)")]
    keys = re.findall(r'"((?:[^"\\]|\\.)*)"\s*:', words)
    assert len(keys) > 50 and len(keys) == len(set(keys))


# ---- (2) French: the text drawn by the HTML

SAME_IN_FRENCH = {"book2audio", "Pause", "Hindi"}      # written the same way in both languages

@needs_node
def test_every_text_of_the_page_is_french():
    p = page_text()
    texts = [t for t in p.texts if re.search(r"[A-Za-z]{2}", t) and t.strip() not in SAME_IN_FRENCH]
    out = french_of(texts)
    left = [t.strip() for t, f in zip(texts, out) if f == t]
    assert len(texts) > 30 and not left, left


@needs_node
def test_every_spoken_label_of_the_page_is_french():
    # titles, aria-labels and placeholders are read by VoiceOver: they are translated as labels
    p = page_text()
    labels = [a for a in p.attrs if a != "book2audio"]
    out = french_of(labels, label=True)
    left = [a for a, f in zip(labels, out) if f == a]
    assert len(labels) > 8 and not left, left


@needs_node
def test_every_model_name_is_french():
    # one named option per model the server knows, each shown in French
    labels = page_text().data_labels
    models = re.search(r'<select id="model">(.*?)</select>', HTML_PART).group(1)
    assert sorted(re.findall(r'value="([^"]+)"', models)) == sorted(b.MODELS) and len(labels) == len(b.MODELS)
    assert not [m for m, f in zip(labels, french_of(labels)) if f == m]


@needs_node
@pytest.mark.parametrize("tail, expected", [
    (", recommended", "Rapide (Kokoro), recommandé"),
    (", too big for this Mac", "Rapide (Kokoro), trop gros pour ce Mac"),
    (", tight on this Mac", "Rapide (Kokoro), juste sur ce Mac"),
    (", no Japanese voice", "Rapide (Kokoro), pas de voix en japonais"),
])
def test_model_choices_with_their_note(tail, expected):
    # what fillModels() writes in each option of the model list
    assert fr("Fast (Kokoro)" + tail) == expected


@needs_node
def test_every_language_is_french():
    # the language list comes from the server's catalog
    names = [n for n in b.LANGUAGES.values() if n not in SAME_IN_FRENCH]
    assert not [n for n, f in zip(names, french_of(names)) if f == n]
    assert fr("Japanese") == "Japonais"


def voice_notes():
    """The line under each voice, from the server's catalog."""
    notes = sorted({n for m in b.VOICE_CATALOG.values() for rows in m.values() for _, _, n in rows if n})
    return notes


@needs_node
@pytest.mark.parametrize("note", voice_notes())
def test_every_voice_note_is_french(note):
    assert not still_english(note)


@needs_node
def test_a_voice_note_with_several_parts():
    assert fr("Woman, French, default") == "Femme, français, par défaut"
    assert fr("Man, foreign accent") == "Homme, accent étranger"


# ---- (2) French: what the script writes as the reading goes on

SCRIPT_TEXTS = [
    # queue: statuses, links, buttons, notes
    "Waiting", "Reading now", "Ready", "Failed", "Start reading", "Resume reading", "Open folder", "Remove",
    "Move up", "Move down", "Drag to change the order. The book being read stays where it is.",
    "1 book waiting", "3 books waiting", "2 of 4 chapters", "Everything in the queue has been read.",
    "Whole queue: about 5 h 20 min left (done around 23:40)", "Whole queue: about 27 h 10 min left (done tomorrow around 03:10)",
    "Whole queue: about 60 h 00 min left (done in 3 days)", "1 book waiting, about 45 min of reading",
    "3 books waiting, about 5 h 20 min of reading",
    "Copied to iCloud Drive. On your iPhone: Files, iCloud Drive, Audiobooks, then open the .m4b file in an audiobook player.",
    "The audiobook is the .m4b file in its folder.",
    "This audiobook could not be played here. Open its folder to find the .m4b file.", "No audio yet for this book.",
    # tabs and the drop zone
    "Add another ebook", "Reading 3 books...", "Reading la maison.pdf...",
    "3 books to set up. Each one goes into the queue when you click Create the audiobook; the reading starts with the first.",
    "2 books to set up. Each one goes into the queue when you click Add to the queue.",
    # the book panel
    "Create the audiobook", "Add to the queue", "Hide options", "Change", "To record", "done", "front matter", "other voice",
    "Some chapters were made with another voice. With this voice the book is read again, and the old chapters go to the Trash.",
    "Read again with this voice: the chapters made with the previous voice were moved to the Trash.",
    "Another voice was used before: 2 chapters moved to the Trash, the book is read again from the start.",
    "Another voice was used before: 1 chapter moved to the Trash, the book is read again from the start.",
    "4 chapters, 2.5 h of audio.", "1 chapter, 12 min of audio.", " About 3 h to create on this Mac with this model.",
    " Its speed on this Mac is not known yet: run a comparison to measure it.", " Tick at least one chapter.",
    " That is more than a night.", "Read with Fast (Kokoro) instead: about 4.2 h.",
    " It carries on over the next nights: stop it in the morning and start it again in the evening, it resumes where it was.",
    ", French according to the book", "Jeanne Exemple, saved in ~/Audiobooks/La Maison du quai",
    "Series: Fondation, volume 2", "Series: Fondation",
    # the reading panel
    "Working", "Stopped on an error", "Show details", "Hide details", "Book 2 of 3", "Getting ready", "Preview",
    "Comparing models", "Creating voice samples", "Creating a voice sample", "finishing", "estimating the time left...",
    "About 1 h 05 min left (done around 14:30)", "37% of this chapter", "12% of this passage", "3 of 7 chapters done",
    "Getting the voice model ready...", "Getting the voice model ready, about 30 s...", "Starting the reading...",
    "About 2 h 10 min for the book (done around 21:05).", "Kokoro, voice 2 of 9",
    # toasts
    "Reading started: La Maison du quai", "Added to the queue: Deux", "The queue is finished.",
    "Pausing after this passage. The position is saved.", "Voice saved: Marie. Press play to hear it read.",
    "The sample of Marie is ready: press play.", "Deleted: Marie",
    # comparison rows, voices, the Mac
    "1.8x real time: 60 s of audio in 33 s", "Failed: This model is too big for this Mac.", "on Apple M2, 16 GB",
    "Create all 9 samples, about 4 min", "Create the missing 3 samples", "Creating samples...", "Sample failed",
    "No voice yet: add one below.", "Press play to hear a voice.", "14 s, that is enough",
    "This recording lasts 45 seconds. 10 to 20 seconds of speech work best.", "Record again", "Stop",
    # the page when the app is off or restarting
    "Off", "On", "book2audio (off)",
]


@needs_node
def test_text_written_by_the_script_is_french():
    out = french_of(SCRIPT_TEXTS)
    left = [t for t, f in zip(SCRIPT_TEXTS, out) if f == t]
    assert not left, left


@needs_node
@pytest.mark.parametrize("text", ["Play Marie", "Stop Marie", "Move La Maison du quai up", "Move Deux down",
                                  "Create and play the sample of Marie", "Creating the sample of Marie"])
def test_button_labels_are_french(text):
    assert not still_english(text, label=True)


@needs_node
@pytest.mark.parametrize("text, label, expected", [("Play the audiobook", False, "Écouter le livre audio"),
                                                   ("Play Le Quai", True, "Écouter Le Quai"), ("Chapter", False, "Chapitre"),
                                                   ("Starts again where you stopped listening.", False, "Reprend là où vous vous étiez arrêté.")])
def test_the_player_of_a_finished_book_is_french(text, label, expected):
    assert fr(text, label) == expected


@needs_node
def test_the_series_is_said_in_french():
    assert fr("Series: Fondation, volume 1.5") == "Série : Fondation, tome 1,5"
    assert fr("Series: Le Volume, volume 2") == "Série : Le Volume, tome 2"
    assert fr("Series: Fondation") == "Série : Fondation"


@needs_node
def test_label_rules_leave_page_text_alone():
    # "Play ..." is a button's spoken name; a chapter or a sentence on the page that starts with Play stays as it is
    assert fr("Play it again, Sam") == "Play it again, Sam"
    assert fr("Play it again, Sam", label=True).startswith("Écouter")


@needs_node
def test_numbers_and_spaces_follow_french_use():
    assert fr("4 chapters, 2.5 h of audio.") == "4 chapitres, 2,5 h d'audio."
    assert fr("1 chapter, 12 min of audio.") == "1 chapitre, 12 min d'audio."
    assert fr("37% of this chapter") == "37 % de ce chapitre"
    # the spaces around a sentence join it to the one before: they are kept
    assert fr(" Tick at least one chapter.") == " Cochez au moins un chapitre."
    assert fr("  Queue\n") == "  File d'attente\n"


@needs_node
def test_the_time_of_the_whole_queue_is_french():
    assert fr("Whole queue: about 5 h 20 min left (done tomorrow around 03:10)") == "Toute la file : encore environ 5 h 20 min (fin demain vers 03:10)"
    assert fr("Whole queue: about 45 min left (done around 23:40)") == "Toute la file : encore environ 45 min (fin vers 23:40)"
    assert fr("Whole queue: about 60 h 00 min left (done in 3 days)") == "Toute la file : encore environ 60 h 00 min (fin dans 3 jours)"
    assert fr("1 book waiting, about 45 min of reading") == "1 livre en attente, environ 45 min de lecture"
    assert fr("3 books waiting, about 5 h 20 min of reading") == "3 livres en attente, environ 5 h 20 min de lecture"


@needs_node
def test_the_quicker_model_is_french():
    assert fr("Read with Fast (Kokoro) instead: about 4.2 h.") == "Lire avec Rapide (Kokoro) à la place : environ 4,2 h."
    assert fr(" That is more than a night.") == " C'est plus d'une nuit."


@needs_node
def test_an_error_inside_failed_is_translated_too():
    assert fr("Failed: Already working.") == "Échec : Déjà en cours."
    assert fr("Failed: something only the book knows") == "Échec : something only the book knows"


@needs_node
@pytest.mark.parametrize("text", ["", "   ", "La Maison du quai", "Chapitre IV. La nuit", "50", "Neutral, Wizard"])
def test_what_is_not_english_is_left_as_it_is(text):
    # a book title, a number, or a list with an unknown word is not rewritten
    assert fr(text) == text


def server_errors():
    """Every error message the server sends to the page, as written in book2audio.py."""
    found = sorted(set(re.findall(r'self\.reply\(\{"error": "([^"]+)"\}', Path(b.__file__).read_text(encoding="utf-8"))))
    internal = {"not found", "forbidden", "no cover"}       # never shown: the page asks only for what exists
    return [e for e in found if e not in internal]


@needs_node
@pytest.mark.parametrize("error", server_errors())
def test_every_server_error_is_french(error):
    # these reach the page through fail() or "Failed: ..." in the queue
    assert not still_english(error)
    assert not still_english("Failed: " + error)


def test_the_server_errors_are_found():
    assert len(server_errors()) >= 10


@needs_node
def test_the_model_being_compared_is_french():
    assert not still_english(f"Comparing models: {b.MODEL_LABELS['kokoro']}")


@needs_node
def test_a_comparison_row_being_read_is_french():
    assert not still_english("Reading...")


@needs_node
def test_a_book_that_cannot_be_read_says_why_in_french():
    # what upload() puts in #err for a scanned PDF
    assert not still_english("scan.pdf: scan.pdf has no text to read aloud: its pages are scanned images. Run it through OCR first.")


# ---- (3) the page in a real browser

def launch_browser(p):
    """The default Chromium, else the one named by B2A_CHROMIUM or found under /opt/pw-browsers, else skip."""
    try:
        return p.chromium.launch()
    except Exception as first:
        candidates = [os.environ.get("B2A_CHROMIUM", "")] + sorted(str(x) for x in Path("/opt/pw-browsers").glob("chromium-*/chrome-linux*/chrome"))
        for exe in filter(None, candidates):
            if Path(exe).exists():
                try:
                    return p.chromium.launch(executable_path=exe)
                except Exception:
                    continue
        skip_or_fail(f"no browser for Playwright: {first}")


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    playwright_api()                                     # no browser driver: no server to start either
    import pdf_fixtures
    home = tmp_path_factory.mktemp("uihome")
    patch = pytest.MonkeyPatch()
    if "PLAYWRIGHT_BROWSERS_PATH" not in os.environ:     # Playwright finds its browser under the real home, not the test's
        cache = REAL_HOME / ("Library/Caches" if sys.platform == "darwin" else ".cache") / "ms-playwright"
        patch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(cache))
    patch.setenv("HOME", str(home))
    patch.setattr(b, "QUEUE_FILE", home / "Audiobooks" / ".queue.json")
    patch.setattr(b, "load_published", lambda: None)            # no network
    patch.setattr(b, "REPORT", b.REPORT)                         # serve_ui replaces it; later tests get the old one back
    read = []

    def fake_run_book(book, selection, language, args, out_dir):     # reads nothing, until it is paused
        read.append((book.title, list(selection)))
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
    books = []
    for name in ("Un", "Deux", "Trois"):
        path = home / f"{name.lower()}.pdf"
        pdf_fixtures.make(str(path), outline=True, title=name)
        books.append(str(path))
    yield url, books, read
    # The reading thread saves the queue once it stops: wait for it, so that it never writes to the real
    # ~/Audiobooks after HOME and QUEUE_FILE are put back. Then /quit ends serve_ui and frees the port.
    try:
        urllib.request.urlopen(urllib.request.Request(url + "/stop", data=b"{}", method="POST"), timeout=5)
        for _ in range(100):
            if not status(url)["running"]:
                break
            time.sleep(0.05)
        urllib.request.urlopen(urllib.request.Request(url + "/quit", data=b"{}", method="POST"), timeout=5)
    except OSError:
        pass
    patch.undo()


def status(url):
    return json.loads(urllib.request.urlopen(url + "/status", timeout=5).read())


def test_several_books_in_a_browser_in_french(server):
    sync_api = playwright_api()
    url, books, read = server
    with sync_api.sync_playwright() as p:
        browser = launch_browser(p)
        try:
            ctx = browser.new_context(locale="fr-FR")
            page = ctx.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            asked = []                                  # the page tells the server its language, for the notifications
            page.on("request", lambda r: asked.append(r.url))
            page.goto(url)
            expect = sync_api.expect
            expect(page.locator("#drop strong")).to_have_text("Déposez un livre numérique ici, ou cliquez pour en choisir un")
            assert page.evaluate("document.documentElement.lang") == "fr"

            # three books chosen at once: one tab each, the first one shown
            page.set_input_files("#file", books)
            tabs = page.locator("#tabs button")
            expect(tabs).to_have_count(3)
            expect(page.locator("#tabs button:not([disabled])")).to_have_count(3, timeout=20000)
            expect(tabs).to_have_text(["Un", "Deux", "Trois"])          # book titles are not translated
            expect(page.locator("#title")).to_have_text("Un")
            expect(page.locator("#tabnote")).to_contain_text("3 livres à paramétrer")
            expect(page.locator("#add")).to_have_text("Créer le livre audio")

            # a chapter unticked on the first tab is still unticked after a look at another tab
            boxes = page.locator("#chapters input")
            ticked = [i + 1 for i in range(boxes.count()) if boxes.nth(i).is_checked()]
            assert len(ticked) >= 2
            dropped = ticked[1]
            page.locator(f'#chapters input[value="{dropped}"]').uncheck()
            tabs.nth(1).click()
            expect(page.locator("#title")).to_have_text("Deux")
            expect(page.locator(f'#chapters input[value="{dropped}"]')).to_be_checked()   # each tab has its own choice
            tabs.nth(0).click()
            expect(page.locator("#title")).to_have_text("Un")
            expect(page.locator(f'#chapters input[value="{dropped}"]')).not_to_be_checked()

            # Create: the reading starts, and the next tab opens
            page.locator("#add").click()
            expect(page.locator("#toast")).to_have_text("Lecture lancée : Un")
            expect(page.locator("#title")).to_have_text("Deux")
            expect(tabs).to_have_count(2)
            expect(page.locator("#add")).to_have_text("Ajouter à la file")
            page.locator("#add").click()
            expect(page.locator("#toast")).to_have_text("Ajouté à la file : Deux")
            expect(page.locator("#title")).to_have_text("Trois")
            expect(page.locator("#tabs")).to_be_hidden()            # one book left: no tabs
            page.locator("#add").click()
            expect(page.locator("#book")).to_be_hidden()

            # the queue, in French, the book being read first and fixed in place
            rows = page.locator("#qlist .q")
            expect(rows).to_have_count(3)
            expect(rows.locator(".t")).to_have_text(["Un", "Deux", "Trois"])
            expect(rows.nth(0)).to_have_class(re.compile(r"\brunning\b"), timeout=10000)
            expect(rows.nth(0).locator(".what")).to_have_text("Lecture en cours")
            expect(rows.nth(1).locator(".what")).to_have_text("En attente")
            assert rows.nth(0).get_attribute("draggable") is None
            expect(rows.nth(0).locator(".grip, .mv, .rm")).to_have_count(0)
            expect(rows.nth(1)).to_have_attribute("draggable", "true")
            expect(rows.nth(1).locator(".mv")).to_have_text(["Descendre"])
            expect(rows.nth(2).locator(".mv")).to_have_text(["Monter"])
            assert rows.nth(2).locator(".mv").get_attribute("aria-label") == "Monter Trois"
            expect(page.locator("#nowkind")).to_have_text("Livre 1 sur 3")
            # the row turns "running" just before the book is opened: run_book is called a moment later
            for _ in range(100):
                if read:
                    break
                time.sleep(0.05)
            assert read and read[0] == ("Un", [n for n in ticked if n != dropped])

            # a drag puts Trois before Deux
            rows.nth(2).drag_to(rows.nth(1), target_position={"x": 20, "y": 3})
            expect(rows.locator(".t")).to_have_text(["Un", "Trois", "Deux"])
            assert [q["title"] for q in status(url)["queue"]] == ["Un", "Trois", "Deux"]

            # and the Move links put it back
            rows.nth(1).locator(".mv", has_text="Descendre").click()
            expect(rows.locator(".t")).to_have_text(["Un", "Deux", "Trois"])
            assert [q["title"] for q in status(url)["queue"]] == ["Un", "Deux", "Trois"]
            expect(rows.nth(0).locator(".grip, .mv")).to_have_count(0)     # still not movable

            # nothing on the page stayed in English
            body = page.locator("main").inner_text()
            for english in ("Waiting", "Reading now", "Move up", "Move down", "Remove", "Open folder", "Add another ebook", "Start reading"):
                assert english not in body, english
            # the time of the whole queue: none here while reading (the fake reading tells no time), in French once paused
            note = page.locator("#qnote").inner_text()
            assert note == "" or note.startswith("Toute la file"), note
            urllib.request.urlopen(urllib.request.Request(url + "/stop", data=b"{}", method="POST"), timeout=5)
            expect(page.locator("#qnote")).to_have_text(re.compile(r"^3 livres en attente, environ \d.* de lecture$"), timeout=10000)
            assert not errors, errors
            assert any(u.endswith("/status?lang=fr") for u in asked)

            # in English, the page says so too
            english = browser.new_context(locale="en-US").new_page()
            with english.expect_request(lambda r: "/status?" in r.url) as polled:
                english.goto(url)
            assert polled.value.url.endswith("/status?lang=en")
        finally:
            browser.close()


def test_two_books_with_the_same_title_show_two_folders(server, tmp_path):
    import pdf_fixtures
    sync_api = playwright_api()
    url = server[0]
    books = []
    for who in ("Anne A", "Bruno B"):
        path = tmp_path / f"{who[0]}.pdf"
        pdf_fixtures.make(str(path), outline=True, title="Tome 1", author=who)
        books.append(str(path))
    with sync_api.sync_playwright() as p:
        browser = launch_browser(p)
        try:
            page = browser.new_context(locale="fr-FR").new_page()
            page.goto(url)
            expect = sync_api.expect
            page.set_input_files("#file", books)
            tabs = page.locator("#tabs button")
            expect(page.locator("#tabs button:not([disabled])")).to_have_count(2, timeout=20000)
            expect(page.locator("#meta")).to_have_text("Anne A, enregistré dans ~/Audiobooks/Tome 1")
            expect(page.locator("#series")).to_be_hidden()            # a PDF has no series
            tabs.nth(1).click()
            expect(page.locator("#meta")).to_have_text("Bruno B, enregistré dans ~/Audiobooks/Tome 1 - Bruno B")
        finally:
            browser.close()

def test_the_series_shows_under_the_title(server, tmp_path):
    from test_server import epub_bytes
    sync_api = playwright_api()
    path = tmp_path / "fondation.epub"
    path.write_bytes(epub_bytes(title="Fondation et Empire", extra_meta='<meta name="calibre:series" content="Fondation"/>'
                                                                      '<meta name="calibre:series_index" content="2.0"/>'))
    with sync_api.sync_playwright() as p:
        browser = launch_browser(p)
        try:
            page = browser.new_context(locale="fr-FR").new_page()
            page.goto(server[0])
            page.set_input_files("#file", [str(path)])
            sync_api.expect(page.locator("#series")).to_have_text("Série : Fondation, tome 2", timeout=20000)
            sync_api.expect(page.locator("#title")).to_have_text("Fondation et Empire")
        finally:
            browser.close()


def test_a_chapter_made_at_another_speed_is_not_done(server, tmp_path):
    # the page cannot choose the speed (--speed on the command line): the server's verdict decides, not the page's own guess
    import pdf_fixtures
    sync_api = playwright_api()
    path = tmp_path / "vite.pdf"
    pdf_fixtures.make(str(path), outline=True, title="Vite")
    book = b.open_book(path, 500)
    out = b.default_out(book)
    out.mkdir(parents=True)
    b.claim_folder(out, book)
    names = [b.chapter_target(out, n, book.chapters[n - 1], "m4a").name for n in (1, 2)]
    for name in names:
        (out / name).write_bytes(b"x")
    alba = {"model": "pocket", "voice": "alba", "lang": "fr-fr", "speed": 1.0, "lang_code": ""}     # fr-FR: the same
    b.save_made_with(out, {names[0]: alba, names[1]: {**alba, "speed": 1.2}})
    with sync_api.sync_playwright() as p:
        browser = launch_browser(p)
        try:
            page = browser.new_context(locale="fr-FR").new_page()
            page.goto(server[0])
            expect = sync_api.expect
            page.set_input_files("#file", [str(path)])
            expect(page.locator("#title")).to_have_text("Vite", timeout=20000)
            page.locator("#change").click()
            page.select_option("#lang", "fr")
            page.select_option("#model", "pocket")
            page.locator('#voices .v[data-id="alba"]').click()
            rows = page.locator("#chapters .ch")
            expect(rows.nth(0).locator(".tagk")).to_have_text("fait")
            expect(rows.nth(0).locator("input")).not_to_be_checked()
            expect(rows.nth(1).locator(".tagk")).to_have_text("autre voix")
            expect(rows.nth(1).locator("input")).to_be_checked()
            expect(page.locator("#again")).to_be_visible()
        finally:
            browser.close()


def test_chapters_made_with_another_voice_are_read_again(server, tmp_path):
    import pdf_fixtures
    sync_api = playwright_api()
    url = server[0]
    path = tmp_path / "relu.pdf"
    pdf_fixtures.make(str(path), outline=True, title="Relu")
    book = b.open_book(path, 500)
    out = b.default_out(book)
    out.mkdir(parents=True)
    b.claim_folder(out, book)                        # its folder: fake chapter files carry no tags to tell whose they are
    names = [b.chapter_target(out, n, book.chapters[n - 1], "m4a").name for n in (1, 2)]
    for name in names:
        (out / name).write_bytes(b"x")
    alba = {"model": "pocket", "voice": "alba", "lang": "fr", "speed": 1.0, "lang_code": ""}
    b.save_made_with(out, dict.fromkeys(names, alba))
    with sync_api.sync_playwright() as p:
        browser = launch_browser(p)
        try:
            page = browser.new_context(locale="fr-FR").new_page()
            page.goto(url)
            expect = sync_api.expect
            page.set_input_files("#file", [str(path)])
            expect(page.locator("#title")).to_have_text("Relu", timeout=20000)
            page.locator("#change").click()             # the options: language, model, voice
            page.select_option("#lang", "fr")
            page.select_option("#model", "pocket")
            expect(page.locator("#voices .v.sel")).to_have_attribute("data-id", "estelle")
            rows = page.locator("#chapters .ch")
            for k in (0, 1):                             # made with Alba: read again with Estelle
                expect(rows.nth(k).locator(".tagk")).to_have_text("autre voix")
                expect(rows.nth(k).locator("input")).to_be_checked()
            expect(page.locator("#again")).to_be_visible()
            expect(page.locator("#again")).to_have_text(fr("Some chapters were made with another voice. With this voice the book is read again, "
                                                           "and the old chapters go to the Trash."))
            page.locator('#voices .v[data-id="alba"]').click()     # the voice they were made with: done
            for k in (0, 1):
                expect(rows.nth(k).locator(".tagk")).to_have_text("fait")
                expect(rows.nth(k).locator("input")).not_to_be_checked()
            expect(rows.nth(2).locator("input")).to_be_checked()
            expect(page.locator("#again")).to_be_hidden()
        finally:
            browser.close()


@needs_node
def test_night_messages_are_french():
    texts = [b.DISK_FULL, "Not copied to iCloud Drive: it is not enabled on this Mac.",
             "Not copied to iCloud Drive: the copy failed. The audiobook is in its folder on this Mac.",
             "1 passage the voice could not read was left out.", "4 passages the voice could not read were left out.",
             "Failed: Not enough free space on the disk: this book needs about 1.2 GB, and 350 MB are free. Free up some space, then start again.",
             "Failed: The voice could not read 3 passages in a row. Start the queue again; if it fails at the same place, try another voice or model."]
    texts += [getattr(b, name) for name in FAILURES]
    out = french_of(texts)
    assert all(f != t for t, f in zip(texts, out)), out
    assert out[3] == "Un passage que la voix n'a pas su lire a été omis."
    assert "1,2 Go" in out[5] and "350 Mo" in out[5] and out[5].startswith("Échec : Pas assez de place")


FAILURES = ["NO_MEMORY", "NO_NETWORK", "VOICE_DID_NOT_START", "VOICE_STUCK", "NO_FFMPEG", "BOOK_UNREADABLE", "BOOK_GONE",
            "SOMETHING_WENT_WRONG", "NO_TEXT"]


@needs_node
@pytest.mark.parametrize("name", FAILURES)
def test_failure_messages_are_french(name):
    # in the queue as "Failed: ...", and alone under "Stopped on an error"
    text = getattr(b, name)
    assert not still_english(text)
    assert not still_english("Failed: " + text)


def test_every_failure_constant_is_found():
    # each plain answer of plain_failure is a WORDS key, word for word: a new English text cannot lose its French
    import inspect
    returned = set(re.findall(r"\b([A-Z][A-Z_]{3,})\b", inspect.getsource(b.plain_failure))) - {"ENOSPC", "EDQUOT"}
    assert returned <= set(FAILURES) | {"DISK_FULL"}, returned
    for name in returned | set(FAILURES):
        assert json.dumps(getattr(b, name), ensure_ascii=False) + ":" in SCRIPT, name


def test_every_message_a_book_can_stop_with_is_in_french():
    # what sys.exit() or SystemExit() says becomes the queue's note, "Failed: ...": never left in English
    import ast
    import inspect
    samples = {"path.name": "Livre.epub", "path.suffix": ".azw3", "self.label": "Kyutai TTS", "size_text(need)": "2.1 GB",
               "size_text(free)": "0.4 GB", "hint": "", "result.stderr[-500:]": "", "type(e).__name__": "ValueError",
               "str(e)[:120]": "bad header", "e": "bad header"}
    command_line = {"args.book", "args.chapters", "len(book.chapters)", "port"}   # said in the terminal, never in the page

    def texts(node):
        if isinstance(node, ast.IfExp):
            return texts(node.body) + texts(node.orelse)
        if isinstance(node, ast.Constant):
            return [node.value] if isinstance(node.value, str) else []
        if isinstance(node, ast.JoinedStr):
            holes = [ast.unparse(v.value) for v in node.values if not isinstance(v, ast.Constant)]
            if set(holes) & command_line:
                return []
            assert set(holes) <= set(samples), f"give a sample for {set(holes) - set(samples)}"
            return ["".join(v.value if isinstance(v, ast.Constant) else samples[ast.unparse(v.value)] for v in node.values)]
        return []
    found = [t for n in ast.walk(ast.parse(inspect.getsource(b))) if isinstance(n, ast.Call) and n.args
             and ast.unparse(n.func) in ("sys.exit", "SystemExit") for t in texts(n.args[0])]
    assert "Kyutai TTS needs uv to install itself (https://docs.astral.sh/uv/)." in found and len(found) >= 12
    alone = french_of(found)
    assert not [t for t, f in zip(found, alone) if f == t]
    assert french_of(["Failed: " + t for t in found]) == ["Échec : " + f for f in alone]


def test_a_failed_book_shows_what_to_do_and_keeps_the_detail(server):
    sync_api = playwright_api()
    detail = "RuntimeError: [metal::malloc] Attempting to allocate 9000000000 bytes"

    def with_a_failed_book(route):                     # the queue as the server would send it after the failure
        reply = status(server[0])
        reply["queue"] = [{"id": "x1", "title": "Le Livre", "status": "error", "note": b.NO_MEMORY, "detail": detail,
                           "cover": False, "iphone": False, "chapters": 3, "done": 1}]
        route.fulfill(json=reply)
    with sync_api.sync_playwright() as p:
        browser = launch_browser(p)
        try:
            page = browser.new_context(locale="fr-FR").new_page()
            page.route("**/status?*", with_a_failed_book)     # the page tells its language: /status?lang=fr
            page.goto(server[0])
            what = page.locator("#qlist .q .note")           # the status of a failed book takes the look of a note
            sync_api.expect(what).to_have_text(re.compile(r"^Échec : Ce Mac a manqué de mémoire"), timeout=10000)
            assert what.get_attribute("title") == detail    # the cause, in English, when the failure is hovered
        finally:
            browser.close()


def test_a_finished_book_plays_in_the_page(server, tmp_path, monkeypatch):
    import imageio_ffmpeg
    import pdf_fixtures
    sync_api = playwright_api()
    url = server[0]
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    def read_quickly(book, selection, language, args, out_dir):     # two short real chapters, joined as the reading does
        files = []
        for n in selection:
            target = b.chapter_target(out_dir, n, book.chapters[n - 1], "m4a")
            subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency={300 + 100 * n}:duration=1.5",
                            "-c:a", "aac", str(target)], check=True)
            files.append((book.chapters[n - 1].title, target))
        b.build_m4b(files, out_dir / b.m4b_name(book.title, out_dir), book)
        return []
    monkeypatch.setattr(b, "run_book", read_quickly)

    def post(path, data=None, headers=None, raw=None):
        body = raw if raw is not None else json.dumps(data or {}).encode()
        return json.loads(urllib.request.urlopen(urllib.request.Request(url + path, data=body, headers=headers or {}), timeout=20).read())
    post("/stop")
    for q in status(url)["queue"]:                       # the books of the tests before: only this one is read
        post("/queue/remove", {"id": q["id"]})
    path = tmp_path / "listen.pdf"
    pdf_fixtures.make(str(path), outline=True, chapters=2, title="Listen")      # an English word: the title stays as it is
    shown = post("/open", headers={"X-Name": "listen.pdf"}, raw=path.read_bytes())
    post("/queue/add", {"id": shown["id"], "chapters": [1, 2]})
    post("/queue/start")
    for _ in range(200):
        row = next(iter(status(url)["queue"]), {})
        if row.get("status") in ("done", "error"):
            break
        time.sleep(0.05)
    assert row["status"] == "done" and row["listen"], row
    with sync_api.sync_playwright() as p:
        browser = launch_browser(p)
        try:
            page = browser.new_context(locale="fr-FR").new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url)
            if not page.evaluate("""new Audio().canPlayType('audio/mp4; codecs="mp4a.40.2"')"""):
                skip_or_fail("this Chromium cannot play AAC")
            expect = sync_api.expect
            play = page.locator("#qlist .q .play")
            expect(play).to_have_text("Écouter le livre audio", timeout=10000)
            assert play.get_attribute("aria-label").startswith("Écouter ")
            play.click()
            expect(page.locator("#listen")).to_be_visible()
            expect(page.locator("#ltitle")).to_have_text("Listen")
            expect(page.locator("#lnote")).to_have_text("Reprend là où vous vous étiez arrêté.")
            expect(page.locator("#lchap option")).to_have_count(2)
            assert "/audio?id=" in page.evaluate("$('lplayer').src")
            page.wait_for_function("$('lplayer').readyState >= 1")

            # chapter 2: the player goes to where it starts in the .m4b
            second = float(page.locator("#lchap option").nth(1).get_attribute("value"))
            assert second == pytest.approx(1.5, abs=0.15)
            page.select_option("#lchap", index=1)
            page.wait_for_function(f"Math.abs($('lplayer').currentTime - {second}) < 0.6")
            page.wait_for_function("localStorage.getItem('book2audio.listen.' + listenId)")   # kept, to start there next time

            # the queue is drawn again on every poll: the player is not
            page.evaluate("window.kept = $('lplayer')")
            for _ in range(2):
                with page.expect_response(lambda r: "/status?" in r.url):
                    page.evaluate("poll()")
            assert page.evaluate("$('lplayer') === window.kept && $('lplayer').src.includes('/audio?id=')")
            assert page.evaluate("$('lplayer').currentTime") > 1          # still in chapter 2, or at its end
            expect(page.locator("#listen")).to_be_visible()

            # the book removed from the queue: its player goes with it
            page.locator("#qlist .q .rm").click()
            expect(page.locator("#listen")).to_be_hidden()
            assert not errors, errors
        finally:
            browser.close()


def test_the_listening_time_follows_the_model_and_the_time_to_create_does_not(server, tmp_path, monkeypatch):
    import pdf_fixtures
    sync_api = playwright_api()
    url = server[0]
    monkeypatch.setattr(b, "_machine", {"chip": "Apple M6", "memory_gb": 32, "cores": 12, "apple_silicon": True})
    speeds = tmp_path / "speeds.json"
    speeds.write_text(json.dumps({"voxtral-4bit x16": 0.01, "voxtral-4bit": 0.01, "pocket": 0.01, "kokoro": 0.01}))
    monkeypatch.setattr(b, "SPEEDS_FILE", speeds)
    monkeypatch.setattr(b, "expected_batch", lambda *a, **k: 1)      # the same speed for every model
    path = tmp_path / "duree.pdf"
    pdf_fixtures.make(str(path), outline=True, title="Duree")
    with sync_api.sync_playwright() as p:
        browser = launch_browser(p)
        try:
            page = browser.new_context(locale="en-US").new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url)
            page.wait_for_function("speeds.pocket === 0.01")
            page.set_input_files("#file", [str(path)])
            sync_api.expect(page.locator("#title")).to_have_text("Duree", timeout=20000)
            page.evaluate("book.chapters.forEach(c => c.chars = 90000); countSelected()")     # a longer book than the PDF
            page.locator("#change").click()
            page.select_option("#lang", "fr")
            shown = {}
            for model in ("voxtral-4bit", "pocket"):
                page.select_option("#model", model)
                shown[model] = (page.locator("#chapters .m").first.inner_text(), page.locator("#summary b").inner_text(),
                                page.locator("#summary").inner_text().split(" About ")[1].split(" to create")[0])
                minutes = 90000 / b.chars_per_minute("fr", model)
                assert shown[model][0] == f"{round(minutes)} min"
                ticked = page.locator("#chapters input:checked").count()
                assert f"{ticked * minutes / 60:.1f} h of audio" in shown[model][1]
            assert shown["pocket"][:2] != shown["voxtral-4bit"][:2]
            assert shown["pocket"][2] == shown["voxtral-4bit"][2] == f"{round(ticked * 100 / 60 / 0.01)} h"
            assert not errors, errors
        finally:
            browser.close()


def test_the_offer_of_a_quicker_model_holds_while_a_book_is_read(server, tmp_path, monkeypatch):
    # the page asks for the status every second while a book is read: the offer must not be drawn again each time
    import pdf_fixtures
    sync_api = playwright_api()
    url, books, read = server
    monkeypatch.setattr(b, "_machine", {"chip": "Apple M1", "memory_gb": 8, "cores": 8, "apple_silicon": True})
    speeds = tmp_path / "speeds.json"
    speeds.write_text(json.dumps({"voxtral-4bit": 0.001, "voxtral": 0.001, "pocket": 0.001, "kokoro": 1000}))
    monkeypatch.setattr(b, "SPEEDS_FILE", speeds)
    path = tmp_path / "nuit.pdf"
    pdf_fixtures.make(str(path), outline=True, title="Nuit")

    def post(path, data=None, headers=None, raw=None):
        body = raw if raw is not None else json.dumps(data or {}).encode()
        return json.loads(urllib.request.urlopen(urllib.request.Request(url + path, data=body, headers=headers or {}), timeout=20).read())
    post("/stop")
    for q in status(url)["queue"]:
        post("/queue/remove", {"id": q["id"]})
    shown = post("/open", headers={"X-Name": "un.pdf", "X-Background": "1"}, raw=Path(books[0]).read_bytes())
    post("/queue/add", {"id": shown["id"], "chapters": [1]})
    post("/queue/start")
    with sync_api.sync_playwright() as p:
        browser = launch_browser(p)
        try:
            page = browser.new_context(locale="fr-FR").new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url)
            expect = sync_api.expect
            page.wait_for_function("Object.keys(speeds).length > 0")
            assert status(url)["running"]
            page.set_input_files("#file", [str(path)])
            expect(page.locator("#title")).to_have_text("Nuit", timeout=20000)
            page.locator("#change").click()
            page.select_option("#lang", "fr")
            offer = page.locator("#summary button")
            expect(offer).to_have_count(1)
            offer.focus()
            button = page.evaluate_handle("document.querySelector('#summary button')")
            page.wait_for_timeout(2500)                  # two polls at least
            assert status(url)["running"]
            assert page.evaluate("b => b.isConnected && document.activeElement === b", button)
            box = offer.bounding_box()                   # a click held across a poll still lands
            page.mouse.move(box["x"] + 5, box["y"] + 5)
            page.mouse.down()
            page.wait_for_timeout(1200)
            page.mouse.up()
            assert page.locator("#model").input_value() == "kokoro"
            assert not errors, errors
        finally:
            browser.close()
            post("/stop")
            for q in status(url)["queue"]:
                post("/queue/remove", {"id": q["id"]})


def test_a_book_longer_than_a_night_offers_a_quicker_model(server, tmp_path, monkeypatch):
    import pdf_fixtures
    sync_api = playwright_api()
    url = server[0]
    # an 8 GB Mac where only Kokoro is fast: whatever the length of the book, Pocket and Voxtral take more than a night
    monkeypatch.setattr(b, "_machine", {"chip": "Apple M1", "memory_gb": 8, "cores": 8, "apple_silicon": True})
    speeds = tmp_path / "speeds.json"
    speeds.write_text(json.dumps({"voxtral-4bit": 0.001, "voxtral": 0.001, "pocket": 0.001, "kokoro": 1000}))
    monkeypatch.setattr(b, "SPEEDS_FILE", speeds)
    path = tmp_path / "nuit.pdf"
    pdf_fixtures.make(str(path), outline=True, title="Nuit")
    with sync_api.sync_playwright() as p:
        browser = launch_browser(p)
        try:
            page = browser.new_context(locale="fr-FR").new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url)
            expect = sync_api.expect
            page.wait_for_function("Object.keys(speeds).length > 0")
            page.set_input_files("#file", [str(path)])
            expect(page.locator("#title")).to_have_text("Nuit", timeout=20000)
            page.locator("#change").click()
            page.select_option("#lang", "fr")
            expect(page.locator("#planmodel")).to_contain_text("Pocket")       # the recommended model stays the default
            summary = page.locator("#summary")
            expect(summary).to_contain_text("C'est plus d'une nuit.")
            offer = summary.locator("button")
            expect(offer).to_contain_text("Lire avec Rapide (Kokoro) à la place : environ")
            offer.click()
            assert page.locator("#model").input_value() == "kokoro"
            expect(page.locator("#planmodel")).to_contain_text("Kokoro")
            expect(summary.locator("button")).to_have_count(0)
            expect(summary).not_to_contain_text("plus d'une nuit")

            # a chapter already made: no offer, one book stays in one voice
            page.select_option("#model", "pocket")
            expect(summary.locator("button")).to_have_count(1)
            page.evaluate("book.chapters[0].done = true; countSelected()")
            expect(summary.locator("button")).to_have_count(0)
            expect(summary).to_contain_text("nuits suivantes")
            assert not errors, errors
        finally:
            browser.close()
