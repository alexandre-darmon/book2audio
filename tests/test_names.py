"""How to say the names of a book: finding them, correcting them just before the voice, and never throwing a book away for one."""
import json
from pathlib import Path

import pytest

from test_pipeline import (CHAPTER_FILES, SENTENCE, FakeVoice, chapters_said, m4b_chapters, made_with, make_args, make_epub,  # noqa: F401
                           sandbox, trash, voices)
from test_page_ui import french_of, launch_browser, needs_node, playwright_api, server  # noqa: F401
from test_server import app, call, clear_queue, epub_bytes, get, idle, wait_until  # noqa: F401
import book2audio as b


# ---- finding the names

def names(*texts, **kw):
    return dict(b.find_names(list(texts), **kw))


def test_names_are_found_inside_sentences_most_frequent_first():
    text = "Hier Locke riait. Puis Locke vit Sabetha, et Locke se tut. " * 3 + "Alors Sabetha partit. " * 3
    assert b.find_names([text]) == [("Locke", 9), ("Sabetha", 6)]


def test_a_capital_at_the_start_of_a_sentence_is_not_a_name():
    assert names("Demain viendra. Demain ira. « Demain ? » — Demain ! Oui : Demain. " * 5) == {}
    # but a name counts there too, once it has been seen inside sentences
    assert names("Ged dormait. " * 4 + "Alors Ged dormait. " * 3) == {"Ged": 7}


def test_an_ordinary_word_of_the_book_is_not_a_name():
    assert names("Voici le Roi, dit-il. " * 4 + "Un roi est un roi, un autre roi aussi. " * 4) == {}


def test_elisions_hyphens_and_apostrophes():
    found = names("Il vit l’Archipel et d'Erreth-Akbe, puis O’Brien et Locke-là. L’Archipel est grand. " * 3)
    assert found == {"Archipel": 6, "Erreth-Akbe": 3, "O’Brien": 3, "Locke": 3}


def test_titles_numerals_headings_and_rare_names_are_left_out():
    assert names("Hier Monsieur vint avec Mme et II, au XXe siècle. " * 5, "LOCKE LAMORA " * 3, "Il vit Calo. Il vit Calo.") == {}
    assert names("Je crois que M. Lambert dort. " * 3) == {"Lambert": 3}         # the dot of "M." ends no sentence


def test_english_names():
    assert names("Then I saw Locke's house, and I'm sure Didn't is none. " * 3).keys() >= {"Locke"}
    assert "I" not in names("Then I'm here and I think. " * 5)


# ---- saying them

WORDS = {"Locke": "Loque", "Locke Lamora": "Loque Lamorra", "Erreth-Akbe": "Érète Akbé", "O'Brien": "Obraïeune", "Rose": "Rauze"}


@pytest.mark.parametrize("text, said", [
    ("Locke, dit Locke.", "Loque, dit Loque."),
    ("Locke Lamora dort.", "Loque Lamorra dort."),                 # the longest first
    ("Locke\u00a0Lamora dort.", "Loque Lamorra dort."),
    ("Lockes et Blocke restent.", "Lockes et Blocke restent."),    # whole words only
    ("d’Erreth-Akbe, Locke-là", "d’Érète Akbé, Loque-là"),
    ("O’Brien parle.", "Obraïeune parle."),                        # either apostrophe
    ("LOCKE ! cria-t-il.", "Loque ! cria-t-il."),
    ("Une rose pour Rose.", "Une rose pour Rauze."),               # capitals count
])
def test_whole_words_only(text, said):
    assert b.say_names(text, WORDS) == said


def test_what_is_put_in_is_not_corrected_again():
    assert b.say_names("Calo et Galdo", {"Calo": "Galdo", "Galdo": "Calo"}) == "Galdo et Calo"
    assert b.say_names("Ged", {"Ged": r"G\1 [d]"}) == r"G\1 [d]"           # taken as written, not as a pattern


def test_accents_typed_another_way_are_the_same_name():
    assert b.say_names("E\u0301pervier vole", {"Épervier": "Éperviée"}) == "Éperviée vole"
    text = "E\u0301pervier vole"
    assert b.say_names(text, {"Ged": "Guède"}) == text                      # nothing to say: not even the accents are touched


def test_clean_words_keeps_only_what_says_something():
    assert b.clean_words({"Locke": " Loque\n", "Ged": "", "Roke": "Roke", "...": "x", "Calo": 3, "Jean  Tannen": "Jan"}) == \
        {"Locke": "Loque", "Jean Tannen": "Jan"}
    assert b.clean_words(None) == b.clean_words(["a"]) == {}


# ---- the script: same passages, same silences, other sounds

def chapter(title="Locke arrive"):
    return b.Chapter(title, ["Hier, Locke riait. " * 40, "* * *", "— Viens, Locke ! — Jamais. " + SENTENCE])


@pytest.mark.parametrize("plain", [False, True])
def test_the_script_keeps_its_passages_and_silences(plain):
    raw = b.build_script(chapter(), True, "fr", plain)
    used = set()
    said = b.build_script(chapter(), True, "fr", plain, words={"Locke": "Un très long Loque", "Ged": "Guède"}, used=used)
    assert [p for _, p in raw] == [p for _, p in said] and len(raw) == len(said) > 3
    assert "Locke" not in " ".join(t for t, _ in said) and used == {"Locke"}
    assert b.build_script(chapter(), True, "fr", plain, words={}) == raw


def test_a_heading_in_capitals_is_corrected_too():
    # prepare_text puts it in small letters: "L'anneau d'erreth-akbe"
    c = b.Chapter("L'ANNEAU D'ERRETH-AKBE", ["LA MORT DE LOCKE", SENTENCE])
    said = [t for t, _ in b.build_script(c, True, "fr", words=WORDS)]
    assert said[0] == "L'anneau d'Érète Akbé." and said[1] == "La mort de Loque"


# ---- a whole book

TITLES = ["Le départ", "La lettre", "Le fleuve"]
SAYS = {"Locke": "Loque"}                                     # as many letters: the count of characters does not change


def named_book(path, titles=TITLES, where=(2,), title="Le Livre", author="Auteur"):
    """Locke is named only in some chapters, near their start."""
    book = make_epub(path, titles, title=title, author=author)
    for n in where:
        book.chapters[n - 1].paragraphs.insert(0, "Ce soir-là, Locke riait.")
    return book


def files(out):
    return {p.name: p.read_bytes() for p in out.iterdir() if p.suffix in (".m4a", ".m4b")}


def test_without_corrections_nothing_changes(tmp_path, voices, sandbox):
    book, out = named_book(tmp_path / "book.epub"), tmp_path / "out"
    voices.stop_at = 4
    with pytest.raises(b.Stopped):
        b.run_book(book, [1, 2, 3], "fr", make_args(), out)
    state = json.loads((out / ".tmp-01.json").read_text())
    assert set(state) == {"key", "done", "bytes", "rate", "levelled"}
    b.run_book(book, [1, 2, 3], "fr", make_args(), out)
    assert set(json.loads((out / b.MADE_WITH).read_text())) == {"version", "files", "again"}
    said = [t for v, _ in voices.made for t in v.said]
    assert said == [t for c in book.chapters for t, _ in b.build_script(c, True, "fr")]
    assert not (out / b.WORDS_FILE).exists() and not any("old way" in m for m in sandbox.logs)


def test_corrections_reach_the_voice_not_the_titles(tmp_path, voices):
    titles = ["Le départ", "Locke", "Le fleuve"]
    book, out = named_book(tmp_path / "book.epub", titles), tmp_path / "out"
    b.save_words(out, book, SAYS)
    b.run_book(book, [1, 2, 3], "fr", make_args(), out)
    said = voices.made[0][0].said
    assert "Loque." in said and "Ce soir-là, Loque riait." in " ".join(said) and "Locke" not in " ".join(said)
    assert [m["title"] for m in m4b_chapters(out / "Le Livre.m4b")] == titles
    assert (out / "02 - Locke.m4a").exists() and "Locke" in book.chapters[1].paragraphs[0]
    assert b.load_said(out) == {"02 - Locke.m4a": SAYS}
    assert set(made_with(out)["02 - Locke.m4a"]) == {"model", "voice", "lang", "speed", "lang_code"}     # not in the reading key


def test_a_correction_never_throws_the_book_away(tmp_path, voices, sandbox):
    book, out = named_book(tmp_path / "book.epub"), tmp_path / "out"
    b.run_book(book, [1, 2, 3], "fr", make_args(), out)
    before = files(out)
    b.save_words(out, book, SAYS)
    assert b.read_the_old_way(book, out, "fr", make_args(), SAYS) == [2]
    assert b.run_book(book, [1, 2, 3], "fr", make_args(), out) == []
    assert len(voices.made) == 1 and not trash().exists()                  # nothing read, nothing moved
    assert {k: v for k, v in files(out).items() if k.endswith("m4a")} == {k: v for k, v in before.items() if k.endswith("m4a")}
    assert any(m.startswith("1 finished chapter says a corrected name the old way, and is kept: 2.") for m in sandbox.logs)


@pytest.mark.parametrize("how", [{"say_again": True}, {"reread": [1, 2]}])
def test_only_the_chapters_concerned_are_read_again(tmp_path, voices, sandbox, how):
    book, out = named_book(tmp_path / "book.epub"), tmp_path / "out"
    b.run_book(book, [1, 2, 3], "fr", make_args(), out)
    before = files(out)
    b.save_words(out, book, SAYS)
    b.run_book(book, [1, 2, 3], "fr", make_args(**how), out)
    after = files(out)
    assert chapters_said(book, voices.made[-1][0]) == [2]                  # 1 was asked for, but says no corrected name
    assert before[CHAPTER_FILES[0]] == after[CHAPTER_FILES[0]] and before[CHAPTER_FILES[1]] != after[CHAPTER_FILES[1]]
    assert [p.name for p in trash().iterdir()] == [CHAPTER_FILES[1]]       # the old version of that chapter alone
    assert (trash() / CHAPTER_FILES[1]).read_bytes() == before[CHAPTER_FILES[1]]
    assert [m["title"] for m in m4b_chapters(out / "Le Livre.m4b")] == TITLES
    assert b.read_the_old_way(book, out, "fr", make_args(), SAYS) == []
    b.run_book(book, [1, 2, 3], "fr", make_args(**how), out)               # asked again: nothing left to do
    assert len(voices.made) == 2


def test_the_old_chapter_stays_until_the_new_one_is_ready(tmp_path, voices):
    book, out = named_book(tmp_path / "book.epub"), tmp_path / "out"
    b.run_book(book, [1, 2, 3], "fr", make_args(), out)
    before = files(out)
    b.save_words(out, book, SAYS)
    voices.stop_at = 3
    with pytest.raises(b.Stopped):
        b.run_book(book, [1, 2, 3], "fr", make_args(say_again=True), out)
    assert files(out) == before and not trash().exists()
    b.run_book(book, [1, 2, 3], "fr", make_args(say_again=True), out)      # goes on where it stopped
    whole = [t for t, _ in b.build_script(book.chapters[1], True, "fr", words=SAYS)]
    assert voices.made[-1][0].said == whole[2:]


def test_a_correction_changed_or_removed_concerns_the_same_chapters(tmp_path, voices):
    book, out = named_book(tmp_path / "book.epub", where=(1, 3)), tmp_path / "out"
    b.save_words(out, book, {**SAYS, "Ged": "Guède"})
    b.run_book(book, [1, 2, 3], "fr", make_args(), out)
    old = lambda words: b.read_the_old_way(book, out, "fr", make_args(), words)
    assert old({**SAYS, "Ged": "Jède"}) == old(SAYS) == []                 # Ged is in no chapter
    assert old({"Locke": "Lok"}) == old({}) == [1, 3]


def test_another_voice_still_reads_everything_again_with_the_names(tmp_path, voices):
    book, out = named_book(tmp_path / "book.epub"), tmp_path / "out"
    b.run_book(book, [1, 2, 3], "fr", make_args(voice="a"), out)
    b.save_words(out, book, SAYS)
    b.run_book(book, [1, 2, 3], "fr", make_args(voice="b"), out)
    assert chapters_said(book, voices.made[-1][0]) == [1, 2, 3]
    assert b.load_said(out) == {CHAPTER_FILES[1]: SAYS}


# ---- a chapter begun

def begun(tmp_path, words_before, words_after, stop_at):
    """A chapter with Locke in its third passage, stopped, then gone on with other corrections: what the second voice says."""
    c = b.Chapter("Un", [SENTENCE * 3, "Puis Locke riait. " + SENTENCE * 2, SENTENCE * 4, SENTENCE * 5])
    raw = b.build_script(c, True, "fr")
    say = lambda words: [t for t, _ in b.build_script(c, True, "fr", words=words)]
    pcm = tmp_path / "c.pcm"
    with pytest.raises(b.Stopped):
        b.render_chapter(FakeVoice(stop_at=stop_at), raw, pcm, said=say(words_before))
    voice = FakeVoice()
    b.render_chapter(voice, raw, pcm, said=say(words_after))
    return voice.said, say(words_after)


def test_a_chapter_begun_goes_on_when_the_name_was_not_read_yet(tmp_path):
    said, whole = begun(tmp_path, {}, SAYS, stop_at=3)
    assert said == whole[2:] and "Loque" in said[0]


@pytest.mark.parametrize("before, after", [({}, SAYS), (SAYS, {}), (SAYS, {"Locke": "Lauqe"})])
def test_a_chapter_begun_starts_again_when_the_name_was_already_read(tmp_path, sandbox, before, after):
    # same number of characters each time: the key of the saved position cannot tell
    said, whole = begun(tmp_path, before, after, stop_at=4)
    assert said == whole and any("starts again" in m for m in sandbox.logs)


def test_a_chapter_begun_goes_on_with_the_same_corrections(tmp_path):
    said, whole = begun(tmp_path, SAYS, SAYS, stop_at=4)
    assert said == whole[3:]


# ---- kept with the book, offered to the others

def other_book(title, author="Scott Lynch", series="", text="Alors Locke vit Sabetha."):
    return b.Book(title, author, "fr", [b.Chapter("Un", [text])], key=title * 3, series=series)


def test_corrections_are_kept_with_the_book(tmp_path):
    book = other_book("Tome 1")
    out = Path.home() / "Audiobooks" / "Tome 1"
    assert b.load_words(out) == {}
    assert b.save_words(out, book, {"Locke": "Loque", "Ged": ""}) == SAYS == b.load_words(out)
    assert b.default_out(book) == out and b.folder_owner(out, book) is True      # its folder from now on
    b.save_words(out, book, {})
    assert not (out / b.WORDS_FILE).exists()
    for damaged in ("{", "[]", '{"words": 3}', '{"words": {"Locke": 3}}'):
        (out / b.WORDS_FILE).write_text(damaged)
        assert b.load_words(out) == {}


def test_other_volumes_offer_the_names_this_book_has():
    root = Path.home() / "Audiobooks"
    b.save_words(root / "T1", other_book("T1", "Lynch, Scott", "Salauds Gentilshommes"), {**SAYS, "Calo": "Kalo"})
    b.save_words(root / "Autre", other_book("Autre", "Ursula Le Guin", "Terremer"), {"Sabetha": "Non"})
    t3 = other_book("T3", "Lynch Scott", "salauds gentilshommes")
    assert b.words_of_other_volumes(t3, root / "T3", {}) == (SAYS, ["T1"])            # Calo is not in it
    assert b.words_of_other_volumes(t3, root / "T3", {"Locke": "Lok"}) == ({}, [])    # what is corrected here wins
    assert b.words_of_other_volumes(other_book("Seul"), root / "Seul", {}) == (SAYS, ["T1"])     # no series: the author
    assert b.words_of_other_volumes(other_book("X", "", "Salauds Gentilshommes"), root / "X", {})[0] == SAYS
    # two series with one name, by two authors
    assert b.words_of_other_volumes(other_book("Y", "Quelqu'un", "Terremer"), root / "Y", {}) == ({}, [])
    assert b.words_of_other_volumes(other_book("T1", "Lynch, Scott"), root / "T1", {}) == ({}, [])      # never itself


def test_the_series_comes_before_the_author():
    root = Path.home() / "Audiobooks"
    b.save_words(root / "A", other_book("A", series="Saga"), {"Locke": "Loque"})
    b.save_words(root / "B", other_book("B", series="Autre"), {"Locke": "Lokeu", "Sabetha": "Sabéta"})
    assert b.words_of_other_volumes(other_book("C", series="Saga"), root / "C", {}) == \
        ({"Locke": "Loque", "Sabetha": "Sabéta"}, ["A", "B"])


# ---- the command line

def test_the_command_line(tmp_path, voices, capsys):
    path, out = tmp_path / "book.epub", tmp_path / "out"
    named_book(path)
    run = lambda *more: b.main([str(path), "-o", str(out), "--model", "pocket", *more])
    assert run("--say", "fleuve=fleuve doux", "--say", "Ged=Guède", "--names") == 0
    assert "fleuve → fleuve doux, Ged → Guède" in capsys.readouterr().out and not voices.made
    assert run("--say", "Ged=") == 0
    assert b.load_words(out) == {"fleuve": "fleuve doux"}
    assert "Le fleuve doux montait" in " ".join(voices.made[0][0].said)
    run("--say", "fleuve=fleuve lent")
    assert len(voices.made) == 1                                           # kept as they are
    run("--say-again")
    assert "Le fleuve lent montait" in " ".join(voices.made[1][0].said)


def test_the_command_line_reuses_the_series(tmp_path, voices, capsys):
    b.save_words(tmp_path / "un", other_book("Un", "Auteur"), {"fleuve": "fleuve doux"})
    path, out = tmp_path / "book.epub", tmp_path / "out"
    named_book(path)
    b.main([str(path), "-o", str(out), "--names"])
    assert "Already corrected in Un: fleuve → fleuve doux. Add --say-series" in capsys.readouterr().out
    assert b.load_words(out) == {}
    b.main([str(path), "-o", str(out), "--names", "--say-series"])
    assert b.load_words(out) == {"fleuve": "fleuve doux"}


@pytest.mark.parametrize("argv", [["book.epub", "--say", "Locke"], ["book.epub", "--say", "=Loque"], ["--say", "Locke=Loque"], ["--names"]])
def test_the_command_line_says_how_to_write_a_correction(argv, capsys):
    with pytest.raises(SystemExit):
        b.main(argv)
    assert 'Locke=Loque' in capsys.readouterr().err


def test_preview_says_the_corrected_names(tmp_path, voices):
    book = named_book(tmp_path / "book.epub")
    b.save_words(tmp_path / "out", book, SAYS)
    b.run_preview(book, 2, "fr", make_args(), tmp_path / "out")
    assert "Loque" in " ".join(voices.made[0][0].said)


def test_a_name_is_heard_in_a_sentence_of_the_book(tmp_path, voices):
    book = other_book("T", text="Locke ! " + SENTENCE + "Ce matin, Locke traversa la ville sans parler. Et voilà.")
    sentence = b.name_sentence(book, "Locke")
    assert sentence == "Ce matin, Locke traversa la ville sans parler."
    assert b.name_sentence(book, "Ged") == "Ged."
    b.run_name("Locke", sentence, SAYS, "fr", make_args(), tmp_path / "n" / "x.m4a")
    assert voices.made[0][0].said == ["Ce matin, Loque traversa la ville sans parler."]
    assert [p.name for p in (tmp_path / "n").iterdir()] == ["x.m4a"]


# ---- the page's server

def open_named(app, title):
    url = app["url"]
    return url, call(url, "/open", headers={"X-Name": "noms.epub"}, raw=epub_bytes(title=title, chapters=("Premier", "Second")))[1]


def test_the_server_keeps_the_corrections(app):
    url, book = open_named(app, "Les Noms")
    code, r = call(url, "/words", {"id": book["id"], "words": {"maison": "mézon", "quai": "ké"}})
    assert code == 200 and r["words"] == {"maison": "mézon", "quai": "ké"} and r["old"] == []
    assert call(url, "/words", {"id": book["id"], "words": {"quai": ""}})[1]["words"] == {"maison": "mézon"}
    call(url, "/discard", {"ids": [book["id"]]})
    url, again = open_named(app, "Les Noms")                               # the tab was closed: they are still there
    code, _, body = get(url, f"/names?id={again['id']}")
    assert code == 200 and json.loads(body)["words"] == {"maison": "mézon"}
    url, other = open_named(app, "Les Noms, tome 2")
    state = json.loads(get(url, f"/names?id={other['id']}")[2])
    assert state["words"] == {} and state["offer"] == {"maison": "mézon"} and state["offer_from"] == ["Les Noms"]
    for path, data in (("/words", {"id": "x", "words": {}}), ("/name", {"id": "x", "name": "a"})):
        assert call(url, path, data)[0] == 404
    assert get(url, "/names?id=x")[0] == 404
    call(url, "/discard", {"ids": [again["id"], other["id"]]})


def test_a_name_is_heard_once_made(app, monkeypatch):
    url, book = open_named(app, "Entendre")
    made = []

    def fake_run_name(name, sentence, words, language, args, target):
        made.append((name, words, args.voice))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"audio")
    monkeypatch.setattr(b, "run_name", fake_run_name)
    ask = {"id": book["id"], "name": "maison", "say": "mézon", "model": "pocket", "voice": "estelle", "lang": "fr"}
    stem = call(url, "/name", ask)[1]["heard"]
    wait_until(lambda: stem in call(url, "/status")[1]["heard"])
    idle(url)
    assert get(url, f"/name?s={stem}")[2] == b"audio"
    assert call(url, "/name", ask)[1]["heard"] == stem and made == [("maison", {"maison": "mézon"}, "estelle")]
    assert call(url, "/name", {**ask, "say": ""})[1]["heard"] != stem      # as printed: another sound
    idle(url)
    assert call(url, "/name", {**ask, "name": " "})[0] == 400
    assert get(url, "/name?s=../../.queue")[0] == 404
    call(url, "/discard", {"ids": [book["id"]]})


def test_a_ticked_chapter_said_the_old_way_is_queued_to_be_read_again(app):
    clear_queue(app["url"])
    url, book = open_named(app, "Relire")
    out = Path.home() / "Audiobooks" / "Relire"
    out.mkdir(parents=True, exist_ok=True)
    key = {"model": "pocket", "voice": "estelle", "lang": "fr", "speed": 1.0, "lang_code": ""}
    chapters = ["01 - Premier.m4a", "02 - Second.m4a"]
    for name in chapters:
        (out / name).write_bytes(b"x")
    b.save_made_with(out, dict.fromkeys(chapters, key))
    assert call(url, "/words", {"id": book["id"], "words": {"maison": "mézon"}})[1]["old"] == [1, 2]
    call(url, "/queue/add", {"id": book["id"], "chapters": [2], "model": "pocket", "voice": "estelle", "lang": "fr"})
    row = call(url, "/status")[1]["queue"][0]
    assert (row["done"], row["chapters"]) == (0, 1)                        # still to be read
    assert json.loads(b.QUEUE_FILE.read_text())[0]["reread"] == [2]
    assert (out / chapters[1]).exists()
    clear_queue(url)


# ---- the page

@needs_node
def test_the_names_are_french():
    texts = ["1 name corrected", "3 names corrected", "1 finished chapter says a corrected name the old way. It is kept.",
             "2 finished chapters say a corrected name the old way. They are kept.", "Read them again", "Read it again", "Read all 3 again",
             "Keep them as they are", "Keep it as it is", "old pronunciation", "Looking for the names...",
             "1 chapter will be read again with the new pronunciation. The old version goes to the Trash once the new one is ready.",
             "2 chapters will be read again with the new pronunciation. The old version goes to the Trash once the new one is ready.",
             "No name comes back often in this book. You can add one below.", "This name is ready: press play.", "Saying a name",
             "Names corrected in another book can be reused.", "Correct how names are said.", "said as written",
             "Press play to hear a name in a sentence of the book, with the chosen voice."]
    assert not [t for t, f in zip(texts, french_of(texts)) if t == f]
    assert french_of(["Hear Locke", "How to say Locke"], label=True) == ["Écouter Locke", "Comment dire Locke"]


def test_correcting_a_name_in_a_browser(server, tmp_path, monkeypatch):
    sync_api = playwright_api()
    text = "<p>" + "Hier, Locke vit Sabetha et Locke riait. " * 30 + "</p>"
    import test_server
    monkeypatch.setattr(test_server, "TEXT", text)
    path = tmp_path / "locke.epub"
    path.write_bytes(epub_bytes(title="Locke", chapters=("Premier", "Second")))
    book = b.open_book(path, 500)
    out = b.default_out(book)
    out.mkdir(parents=True)
    b.claim_folder(out, book)
    files = [b.chapter_target(out, n, c, "m4a").name for n, c in enumerate(book.chapters, 1)]
    (out / files[0]).write_bytes(b"x")
    b.save_made_with(out, {files[0]: {"model": "pocket", "voice": "estelle", "lang": "fr", "speed": 1.0, "lang_code": ""}})
    said = []

    def fake_run_name(name, sentence, words, language, args, target):
        said.append((name, words))
        import imageio_ffmpeg
        import subprocess
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "lavfi", "-i", "sine=d=1", str(target)], check=True)
    monkeypatch.setattr(b, "run_name", fake_run_name)
    with sync_api.sync_playwright() as p:
        browser = launch_browser(p)
        try:
            page = browser.new_context(locale="fr-FR").new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(server[0])
            expect = sync_api.expect
            page.set_input_files("#file", [str(path)])
            expect(page.locator("#title")).to_have_text("Locke", timeout=20000)
            page.locator("#change").click()
            page.select_option("#model", "pocket")
            page.locator('#voices .v[data-id="estelle"]').click()
            expect(page.locator("#nlist")).to_be_hidden()                  # folded
            page.locator("#names > summary").click()
            rows = page.locator("#nlist .nm")
            expect(rows.locator(".nn")).to_have_text(["Locke", "Sabetha"])
            expect(rows.nth(0).locator(".nc")).to_have_text("× 120")
            tag, box = page.locator("#chapters .ch").nth(0).locator(".tagk"), page.locator("#chapters .ch").nth(0).locator("input")
            expect(tag).to_have_text("fait")
            rows.nth(0).locator("input").fill("Loque")
            rows.nth(0).locator("input").press("Enter")                    # saved and heard
            expect(page.locator("#ncount")).to_have_text("1 nom corrigé")
            expect(tag).to_have_text("ancienne prononciation")
            expect(box).not_to_be_checked()                                # offered, never decided for the reader
            expect(page.locator("#oldsaytext")).to_have_text("Un chapitre terminé dit encore un nom à l'ancienne façon. Il est gardé.")
            page.wait_for_function("nplayer.src.includes('/name?s=')")
            assert said == [("Locke", {"Locke": "Loque"})] and b.load_words(out) == {"Locke": "Loque"}
            page.locator("#oldsaybtn").click()
            expect(box).to_be_checked()
            expect(page.locator("#oldsaybtn")).to_have_text("Le garder tel quel")
            page.locator("#oldsaybtn").click()
            expect(box).not_to_be_checked()
            rows.nth(0).locator("input").fill("")                          # taken back: the chapter is done again
            rows.nth(0).locator("input").blur()
            expect(tag).to_have_text("fait")
            expect(page.locator("#oldsay")).to_be_hidden()
            page.fill("#nname", "hier")
            page.fill("#nsay", "hière")
            page.locator("#nsave").click()
            expect(rows.locator(".nn")).to_have_text(["hier", "Locke", "Sabetha"])
            page.locator("#closebook").click()
            assert not errors, errors
        finally:
            browser.close()
