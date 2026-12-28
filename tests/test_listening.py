"""What the listener hears: chapters cut where the contents say, notes, titles, dialogue, pauses, numbers, extra pages."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import book2audio as b  # noqa: E402
from test_formats import SENTENCE, TEXT, epub, xhtml  # noqa: E402

XHTML = "application/xhtml+xml"


def nav(links):
    """An EPUB 3 table of contents: links is a list of (href, label), nested lists for parts."""
    def items(entries):
        out = ""
        for e in entries:
            if isinstance(e, list):
                out = out[:-5] + f"<ol>{items(e)}</ol></li>"
            else:
                out += f'<li><a href="{e[0]}">{e[1]}</a></li>'
        return out
    return f'<html><body><nav epub:type="toc"><ol>{items(links)}</ol></nav></body></html>'


def book_with(tmp_path, files, links, spine=None, ncx=False):
    files = dict(files)
    manifest = [(n.split(".")[0], n, XHTML, "") for n in files]
    if ncx:
        points = "".join(f'<navPoint><navLabel><text>{label}</text></navLabel><content src="{href}"/></navPoint>' for href, label in links)
        files["toc.ncx"] = f'<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><navMap>{points}</navMap></ncx>'
        manifest.append(("ncx", "toc.ncx", "application/x-dtbncx+xml", ""))
    else:
        files["nav.xhtml"] = nav(links)
        manifest.append(("nav", "nav.xhtml", XHTML, "nav"))
    return b.read_epub(epub(tmp_path / "b.epub", files, manifest, spine or [n.split(".")[0] for n in files if n.endswith(".xhtml") and n != "nav.xhtml"]), 500)


# ---- Chapters that share a file ----

@pytest.mark.parametrize("ncx", [False, True])
def test_chapters_sharing_a_file_are_cut_at_their_anchors(tmp_path, ncx):
    body = f'<h1 id="c1">Chapitre 1</h1>{TEXT}<h1 id="c2">Chapitre 2</h1>{TEXT}<h1 id="c3">Chapitre 3</h1>{TEXT}'
    book = book_with(tmp_path, {"f0.xhtml": f"<html><body>{body}</body></html>"},
                     [("f0.xhtml#c1", "Chapitre 1"), ("f0.xhtml#c2", "Chapitre 2"), ("f0.xhtml#c3", "Chapitre 3")], ncx=ncx)
    assert [c.title for c in book.chapters] == ["Chapitre 1", "Chapitre 2", "Chapitre 3"]
    for c in book.chapters:                          # each holds its own text, and its title is not read twice
        assert c.paragraphs == [SENTENCE.strip() * 1 + (" " + SENTENCE.strip()) * 11]


def test_an_anchor_inside_the_heading_or_a_paragraph_starts_the_chapter_there(tmp_path):
    body = (f'<div><h2><a id="c1"/>Un</h2>{TEXT}</div><div><h2><a name="c2"></a>Deux</h2>{TEXT}</div>'
            f'<p>Fin du deux.</p><p><span id="c3"></span>Trois commence ici.</p>{TEXT}')
    book = book_with(tmp_path, {"f.xhtml": f"<html><body>{body}</body></html>"},
                     [("f.xhtml#c1", "Un"), ("f.xhtml#c2", "Deux"), ("f.xhtml#c3", "Trois")])
    assert [c.title for c in book.chapters] == ["Un", "Deux", "Trois"]
    assert book.chapters[1].paragraphs[-1] == "Fin du deux."
    assert book.chapters[2].paragraphs[0] == "Trois commence ici."


def test_mixed_files_text_before_the_first_anchor_and_files_out_of_the_contents(tmp_path):
    files = {"a.xhtml": xhtml("Chapitre 1"),
             "b.xhtml": f'<html><body><p>Suite du un.</p>{TEXT}<h1 id="x">Chapitre 2</h1>{TEXT}</body></html>',
             "c.xhtml": xhtml("", TEXT)}                # not in the contents: the rest of chapter 2
    book = book_with(tmp_path, files, [("a.xhtml", "Chapitre 1"), ("b.xhtml#x", "Chapitre 2")])
    assert [c.title for c in book.chapters] == ["Chapitre 1", "Chapitre 2"]
    assert "Suite du un." in book.chapters[0].paragraphs
    assert len(book.chapters[1].paragraphs) == 2


def test_a_missing_anchor_keeps_the_file_as_one_chapter(tmp_path):
    book = book_with(tmp_path, {"f.xhtml": xhtml("Chapitre 1")}, [("f.xhtml#nowhere", "Chapitre 1")])
    assert [c.title for c in book.chapters] == ["Chapitre 1"]


def test_a_part_title_alone_is_said_with_the_first_chapter(tmp_path):
    body = f'<h1 id="p1">Première partie</h1><h2 id="c1">Chapitre 1</h2>{TEXT}<h2 id="c2">Chapitre 2</h2>{TEXT}'
    book = book_with(tmp_path, {"f.xhtml": f"<html><body>{body}</body></html>"},
                     [("f.xhtml#p1", "Première partie"), [("f.xhtml#c1", "Chapitre 1"), ("f.xhtml#c2", "Chapitre 2")]])
    assert [c.title for c in book.chapters] == ["Première partie. Chapitre 1", "Chapitre 2"]
    assert b.build_script(book.chapters[0], True)[0] == ("Première partie. Chapitre 1.", b.PAUSE_TITLE)


def test_a_part_page_in_a_file_of_its_own_is_said_with_the_next_chapter(tmp_path):
    files = {"p.xhtml": xhtml("Livre I"), "c.xhtml": xhtml("Chapitre 1")}
    files["p.xhtml"] = "<html><body><h1>Livre I</h1></body></html>"
    book = book_with(tmp_path, files, [("p.xhtml", "Livre I"), ("c.xhtml", "Chapitre 1")])
    assert [c.title for c in book.chapters] == ["Livre I. Chapitre 1"]


# ---- Titles ----

@pytest.mark.parametrize("label, heading, title, first", [
    ("Chapitre 1 : Le départ", "<h1>Chapitre 1<br/>Le départ</h1>", "Chapitre 1 : Le départ", SENTENCE.strip()[:10]),
    ("Chapitre 2. La fuite", "<p>CHAPITRE 2</p><p>La fuite</p>", "Chapitre 2. La fuite", SENTENCE.strip()[:10]),
    ("La fuite", "<h1>Chapitre 2</h1><h2>La fuite</h2>", "Chapitre 2. La fuite", SENTENCE.strip()[:10]),
    ("Chapitre 3 : Le retour", "<h1>Chapitre 3</h1>", "Chapitre 3 : Le retour", SENTENCE.strip()[:10]),
    ("Chapitre 4", "<h1>CHAPITRE 4</h1>", "Chapitre 4", SENTENCE.strip()[:10]),
    ("Le soir", "<h1>Un matin</h1>", "Le soir", "Un matin"),   # another heading is text: kept
])
def test_the_heading_is_not_read_again_after_the_title(tmp_path, label, heading, title, first):
    book = book_with(tmp_path, {"c.xhtml": f"<html><body>{heading}{TEXT}</body></html>"}, [("c.xhtml", label)])
    assert book.chapters[0].title == title
    assert book.chapters[0].paragraphs[0].startswith(first)


def test_heading_with_a_line_break_becomes_a_spoken_title_without_contents(tmp_path):
    files = {"c.xhtml": f"<html><body><h1>Chapitre 1<br/>Le départ</h1>{TEXT}</body></html>"}
    manifest = [("c", "c.xhtml", XHTML, "")]
    book = b.read_epub(epub(tmp_path / "b.epub", files, manifest, ["c"]), 500)
    assert book.chapters[0].title == "Chapitre 1. Le départ"
    assert book.chapters[0].paragraphs[0].startswith("Il marchait")


def test_made_up_titles_are_not_read(tmp_path):
    files = {"c.xhtml": f"<html><body>{TEXT}</body></html>"}
    book = b.read_epub(epub(tmp_path / "b.epub", files, [("c", "c.xhtml", XHTML, "")], ["c"]), 500)
    assert book.chapters[0].title == "Section 1" and not book.chapters[0].named
    assert b.build_script(book.chapters[0], True)[0][0].startswith("Il marchait")
    assert b.build_script(b.Chapter("Pages 1–12", ["Texte."], False), True) == [("Texte.", b.PAUSE_CHAPTER)]


def test_a_title_ending_in_a_question_gets_no_extra_period():
    assert b.build_script(b.Chapter("Qui est là ?", ["Oui."]), True)[0] == ("Qui est là ?", b.PAUSE_TITLE)
    assert b.build_script(b.Chapter("Enfin !", ["Oui."]), True)[0] == ("Enfin !", b.PAUSE_TITLE)
    assert b.build_script(b.Chapter("Le départ :", ["Oui."]), True)[0] == ("Le départ.", b.PAUSE_TITLE)


@pytest.mark.parametrize("title, said, lang", [("II", "Chapitre deux.", "fr"), ("XIV.", "Chapitre quatorze.", "fr"), ("IV", "4.", "en"),
                                               ("I", "Chapitre un.", "fr"), ("Ivan", "Ivan.", "fr"),
                                               ("8", "Chapitre huit.", "fr"), ("Huit", "Chapitre huit.", "fr"),
                                               ("— 21 —", "Chapitre vingt et un.", "fr"), ("VINGT-DEUX", "Chapitre vingt-deux.", "fr"),
                                               ("Chapitre 8", "Chapitre 8.", "fr"), ("Huit jours", "Huit jours.", "fr"),
                                               ("I. Le départ", "Un. Le départ.", "fr"), ("1793", "1793.", "fr"),
                                               ("8", "8.", "en")])
def test_a_title_in_roman_figures_is_said_as_a_number(title, said, lang):
    assert b.build_script(b.Chapter(title, ["Texte."]), True, lang)[0] == (said, b.PAUSE_TITLE)


# ---- Footnotes ----

@pytest.mark.parametrize("html", [
    '<p>Il partit<a epub:type="noteref" href="#n1">1</a> vers le nord.</p><aside epub:type="footnote" id="n1"><p>1. Voir la note.</p></aside>',
    '<p>Il partit<a role="doc-noteref" href="#n1">[1]</a> vers le nord.</p><div role="doc-endnotes"><p id="n1">1. Voir la note.</p></div>',
    '<p>Il partit<a href="#ftn1" id="r1">1</a> vers le nord.</p><p id="ftn1"><a href="#r1">1</a> Voir la note.</p>',
    '<p>Il partit<a class="noteref" href="notes.xhtml#n1">*</a> vers le nord.</p>',
    '<p>Il partit<sup><a href="#n1">1</a></sup> vers le nord.</p><div class="footnotes"><p>1. Voir la note.</p></div>',
    '<p>Il partit<a href="#fn1">1</a> vers le nord.</p><ol class="notes"><li id="fn1">Voir la note.</li></ol>',
])
def test_footnote_calls_and_notes_are_not_read(html):
    assert b._html_to_paragraphs(f"<html><body>{html}</body></html>".encode())[1] == ["Il partit vers le nord."]


def test_links_that_are_not_notes_are_kept():
    html = ('<p>Voir le chapitre <a href="#c3">3</a> pour la suite.</p><p id="c3">Chapitre trois.</p>'
            '<p>Le <a href="https://example.org">site</a> ferme.</p><p class="note">Note de l\'auteur : ceci est vrai.</p>')
    paragraphs = b._html_to_paragraphs(f"<html><body>{html}</body></html>".encode())[1]
    assert paragraphs[:3] == ["Voir le chapitre 3 pour la suite.", "Chapitre trois.", "Le site ferme."]


# ---- Dialogue ----

def test_each_line_of_dialogue_is_its_own_passage():
    script = b.build_script(b.Chapter("T", ["— Viens ! cria-t-il. — Jamais. — Pourquoi ?"]), False)
    assert script == [("Viens ! cria-t-il.", b.PAUSE_PARAGRAPH), ("Jamais.", b.PAUSE_PARAGRAPH), ("Pourquoi ?", b.PAUSE_CHAPTER)]
    script = b.build_script(b.Chapter("T", ["Il dit : « Non. » — Pourquoi ? demanda-t-elle."]), False)
    assert [t for t, _ in script] == ["Il dit : « Non. »", "Pourquoi ? demanda-t-elle."]


def test_a_dash_inside_a_sentence_is_still_a_breath():
    script = b.build_script(b.Chapter("T", ["Il vint — il était tard — et repartit."]), False)
    assert script == [("Il vint, il était tard, et repartit.", b.PAUSE_CHAPTER)]
    assert b.prepare_text("« Non. » — Pourquoi ?") == "« Non. » Pourquoi ?"


# ---- Pauses ----

def test_a_chapter_ends_on_a_longer_silence():
    assert b.PAUSE_CHAPTER > b.PAUSE_SCENE > b.PAUSE_PARAGRAPH
    assert b.build_script(b.Chapter("T", ["Un.", "Deux."]), True)[-1] == ("Deux.", b.PAUSE_CHAPTER)


@pytest.mark.parametrize("break_html", ["<hr/>", '<hr class="scene"/>', "<p>&#160;</p>", '<p class="blanc"> </p>'])
def test_a_rule_or_a_blank_line_is_a_scene_break(break_html):
    html = f"<p>Un.</p><p>Deux.</p>{break_html}<p>Trois.</p><p>Quatre.</p>"
    paragraphs = b._html_to_paragraphs(f"<html><body>{html}</body></html>".encode())[1]
    assert paragraphs == ["Un.", "Deux.", "* * *", "Trois.", "Quatre."]
    assert [p for _, p in b.build_script(b.Chapter("T", paragraphs), False)][1] == b.PAUSE_SCENE


def test_blank_lines_between_every_paragraph_are_only_spacing():
    html = "".join(f"<p>Phrase {i}.</p><p>&#160;</p>" for i in range(6))
    assert b._html_to_paragraphs(f"<html><body>{html}</body></html>".encode())[1] == [f"Phrase {i}." for i in range(6)]


def test_a_blank_line_after_the_heading_does_not_hide_it(tmp_path):
    book = book_with(tmp_path, {"c.xhtml": f"<html><body><p>&#160;</p><h1>Chapitre 1</h1><hr/>{TEXT}<p>Fin.</p></body></html>"},
                     [("c.xhtml", "Chapitre 1")])
    assert book.chapters[0].paragraphs[0].startswith("Il marchait")


# ---- Extra pages ----

@pytest.mark.parametrize("title", ["Achevé d'imprimer", "Notes", "À propos de l'auteur", "Bibliographie", "Index",
                                   "Du même auteur", "Dans la même collection", "Glossaire", "Épigraphe", "Notes :"])
def test_pages_outside_the_story_are_left_out(title):
    assert b.is_front_matter(b.Chapter(title, ["x" * 100]))


def test_long_notes_are_left_out_but_a_long_presentation_is_kept():
    assert b.is_front_matter(b.Chapter("Notes", ["x" * 20000]))
    assert not b.is_front_matter(b.Chapter("Présentation", ["x" * 20000]))
    assert not b.is_front_matter(b.Chapter("Notes de voyage à Rome", ["x"]))


def test_the_command_line_leaves_out_extra_pages_unless_chapters_are_chosen(tmp_path, capsys, monkeypatch):
    files = {"cr.xhtml": xhtml("Copyright", "<p>Tous droits réservés, 2026. " + "x" * 600 + "</p>"),
             "c1.xhtml": xhtml("Chapitre 1"), "n.xhtml": xhtml("Notes", TEXT * 4)}
    path = epub(tmp_path / "b.epub", files, [(n[:-6], n, XHTML, "") for n in files], ["cr", "c1", "n"])
    monkeypatch.setattr(b, "run_book", lambda book, selection, *a: print("READ", selection))
    b.main([str(path), "--model", "kokoro"])
    out = capsys.readouterr().out
    assert "READ [2]" in out and "Not read" in out and "Copyright, Notes" in out
    b.main([str(path), "--model", "kokoro", "--chapters", "1-3"])
    assert "READ [1, 2, 3]" in capsys.readouterr().out


# ---- Short chapters ----

def test_a_short_chapter_inside_the_book_is_kept(tmp_path):
    files = {"c1.xhtml": xhtml("Chapitre 1"), "l.xhtml": xhtml("La lettre", "<p>Cher ami, je pars demain.</p>"),
             "c2.xhtml": xhtml("Chapitre 2")}
    book = b.read_epub(epub(tmp_path / "b.epub", files, [(n[:-6], n, XHTML, "") for n in files], ["c1", "l", "c2"]), 500)
    assert [c.title for c in book.chapters] == ["Chapitre 1", "La lettre", "Chapitre 2"]


def test_a_short_prologue_and_epilogue_are_kept_but_not_a_title_page(tmp_path):
    short = "<p>" + "Tout commença par une nuit sans lune, au bord du fleuve. " * 4 + "</p>"
    files = {"t.xhtml": "<html><body><p>Le Livre</p><p>Jeanne Exemple</p></body></html>",
             "cr.xhtml": xhtml("Copyright", "<p>© 2026, tous droits réservés pour tous pays.</p>" * 4),
             "p.xhtml": xhtml("Prologue", short), "c1.xhtml": xhtml("Chapitre 1"), "e.xhtml": xhtml("Épilogue", short),
             "fin.xhtml": xhtml("", "<p>FIN</p>")}
    book = b.read_epub(epub(tmp_path / "b.epub", files, [(n[:-6], n, XHTML, "") for n in files], [n[:-6] for n in files]), 500)
    assert [c.title for c in book.chapters] == ["Prologue", "Chapitre 1", "Épilogue"]


# ---- Numbers and abbreviations ----

@pytest.mark.parametrize("written, said", [
    ("3 000 hommes", "trois mille hommes"),
    ("3\u202f000 hommes", "trois mille hommes"),
    ("80 000 francs, 200 000 livres", "quatre-vingt mille francs, deux cent mille livres"),
    ("1 200 000 âmes", "un million deux cent mille âmes"),
    ("25 % des voix", "vingt-cinq pour cent des voix"),
    ("12 km à pied", "douze kilomètres à pied"),
    ("1,5 kg de farine", "un virgule cinq kilo de farine"),
    ("10 000 €", "dix mille euros"),
    ("1 €", "un euro"),
    ("0,05 %", "zéro virgule zéro cinq pour cent"),
    ("90 km/h", "quatre-vingt-dix kilomètres à l'heure"),
    ("30 °C", "trente degrés"),
    ("2 m de haut", "deux mètres de haut"),
    ("la IIIe République", "la troisième République"),
    ("le IIe Empire, le Ve siècle", "le deuxième Empire, le cinquième siècle"),
    ("Me Dupont plaida", "Maître Dupont plaida"),
    ("vol. 2, chap. 3, fig. 4", "volume 2, chapitre 3, figure 4"),
])
def test_numbers_units_and_abbreviations_are_said_in_words(written, said):
    assert b.prepare_text(written) == said


@pytest.mark.parametrize("text", ["en 1914, 200 hommes", "Ce matin, De Gaulle, Le Monde", "1,2,3 partez", "il avait 7 ans",
                                  "un m'a dit", "Me voici", "la page 3 000"[:9]])
def test_other_numbers_and_words_are_left_alone(text):
    assert b.prepare_text(text) == text


def test_fr_number_large_numbers():
    assert b.fr_number(80_000) == "quatre-vingt mille"
    assert b.fr_number(200_000) == "deux cent mille"
    assert b.fr_number(2_000_000) == "deux millions"
    assert b.fr_number(1_000_000_000) == "un milliard"
    assert b.fr_number(3_500_021) == "trois millions cinq cent mille vingt et un"


def test_english_percent():
    assert b.prepare_text("25% of 3,000", "en") == "25 percent of 3,000"


# ---- Cases found in review: the story's text is never moved, lost or garbled ----

def test_a_number_line_or_an_epigraph_above_the_anchored_heading_opens_its_chapter(tmp_path):
    files = {"c1.xhtml": xhtml("Chapitre 1"),
             "c2.xhtml": f'<html><body><p class="num">Chapitre 2</p><h1 id="t2">La fuite</h1>{TEXT}</body></html>',
             "c3.xhtml": f'<html><body><p>« Rien ne sert de courir. »</p><p>La Fontaine</p><h1 id="t3">Le retour</h1>{TEXT}</body></html>'}
    book = book_with(tmp_path, files, [("c1.xhtml", "Chapitre 1"), ("c2.xhtml#t2", "La fuite"), ("c3.xhtml#t3", "Le retour")])
    assert [c.title for c in book.chapters] == ["Chapitre 1", "Chapitre 2. La fuite", "Le retour"]
    assert book.chapters[0].paragraphs[-1].endswith("ce soir-là.")
    assert book.chapters[1].paragraphs[0].startswith("Il marchait")
    assert book.chapters[2].paragraphs[:2] == ["« Rien ne sert de courir. »", "La Fontaine"]


def test_calibre_anchors_in_a_wrapper_div(tmp_path):
    body = (f'<div class="calibre1"><a id="filepos100"></a><h2>Chapitre 1</h2>{TEXT}'
            f'<a id="filepos900"></a><h2>Chapitre 2</h2>{TEXT}</div>')
    book = book_with(tmp_path, {"index_split_000.html": f"<html><body>{body}</body></html>"},
                     [("index_split_000.html#filepos100", "Chapitre 1"), ("index_split_000.html#filepos900", "Chapitre 2")],
                     spine=["index_split_000"])
    assert [c.title for c in book.chapters] == ["Chapitre 1", "Chapitre 2"]
    assert all(len(c.paragraphs) == 1 for c in book.chapters)


def test_an_anchor_at_the_end_of_a_paragraph_leaves_it_in_its_chapter(tmp_path):
    body = f'<h2>Chapitre 1</h2>{TEXT}<p>Fin du un.<a id="c2"></a></p><h2>Chapitre 2</h2>{TEXT}'
    book = book_with(tmp_path, {"a.xhtml": f"<html><body>{body}</body></html>"}, [("a.xhtml", "Chapitre 1"), ("a.xhtml#c2", "Chapitre 2")])
    assert book.chapters[0].paragraphs[-1] == "Fin du un."
    assert book.chapters[1].paragraphs[0].startswith("Il marchait")


def test_an_anchor_on_the_body_starts_the_file(tmp_path):
    files = {"a.xhtml": xhtml("Chapitre 1"),
             "b.xhtml": f'<html><body id="ch2"><h1>Chapitre 2</h1>{TEXT}<h2 id="c3">Chapitre 3</h2>{TEXT}</body></html>'}
    book = book_with(tmp_path, files, [("a.xhtml", "Chapitre 1"), ("b.xhtml#ch2", "Chapitre 2"), ("b.xhtml#c3", "Chapitre 3")])
    assert [c.title for c in book.chapters] == ["Chapitre 1", "Chapitre 2", "Chapitre 3"]


def test_text_before_the_first_anchor_is_not_named_after_a_later_heading(tmp_path):
    body = f'<p>Avertissement au lecteur.</p>{TEXT}<h2 id="c1">Chapitre 1</h2>{TEXT}<h2 id="c2">Chapitre 2</h2>{TEXT}'
    book = book_with(tmp_path, {"a.xhtml": f"<html><body>{body}</body></html>"}, [("a.xhtml#c1", "Chapitre 1"), ("a.xhtml#c2", "Chapitre 2")])
    assert [(c.title, c.named) for c in book.chapters] == [("Section 1", False), ("Chapitre 1", True), ("Chapitre 2", True)]


def test_pages_out_of_the_contents_after_a_part_title_belong_to_that_part(tmp_path):
    files = {"pre.xhtml": xhtml("Préface"), "p1.xhtml": "<html><body><h1>Première partie</h1></body></html>",
             "epi.xhtml": "<html><body><p>« Le cœur a ses raisons. »</p><p>Pascal</p></body></html>", "c1.xhtml": xhtml("Chapitre 1")}
    book = book_with(tmp_path, files, [("pre.xhtml", "Préface"), ("p1.xhtml", "Première partie"), ("c1.xhtml", "Chapitre 1")])
    assert [c.title for c in book.chapters] == ["Préface", "Première partie", "Chapitre 1"]
    assert book.chapters[1].paragraphs == ["« Le cœur a ses raisons. »", "Pascal"]


def test_chapter_openers_in_the_contents_name_the_text_that_follows(tmp_path):
    files = {}
    for n in (1, 2, 3):
        files[f"i{n}.xhtml"] = f'<html><body><div><img src="ch{n}.jpg"/></div></body></html>'
        files[f"c{n}.xhtml"] = xhtml("", TEXT)
    book = book_with(tmp_path, files, [(f"i{n}.xhtml", f"Chapitre {n}") for n in (1, 2, 3)])
    assert [c.title for c in book.chapters] == ["Chapitre 1", "Chapitre 2", "Chapitre 3"]


@pytest.mark.parametrize("label", ["Couverture", "Carte", "Cover"])
def test_a_picture_page_in_the_contents_is_not_said_with_the_next_title(tmp_path, label):
    files = {"cover.xhtml": '<html><body><img src="c.jpg"/></body></html>',
             "copy.xhtml": xhtml("Copyright", "<p>© 2026 Éditions du Quai, tous droits réservés.</p>" * 12),
             "c1.xhtml": xhtml("Chapitre 1")}
    book = book_with(tmp_path, files, [("cover.xhtml", label), ("copy.xhtml", "Copyright"), ("c1.xhtml", "Chapitre 1")])
    assert [c.title for c in book.chapters] == ["Copyright", "Chapitre 1"]
    assert b.outside_story(book.chapters) == {1}


def test_a_story_page_out_of_the_contents_is_not_hidden_in_the_title_page(tmp_path):
    files = {"title.xhtml": "<html><body><p>Le Livre</p></body></html>", "pro.xhtml": xhtml("Prologue", TEXT * 3),
             "c1.xhtml": xhtml("Chapitre 1")}
    book = book_with(tmp_path, files, [("title.xhtml", "Titre"), ("c1.xhtml", "Chapitre 1")])
    assert [c.title for c in book.chapters] == ["Prologue", "Chapitre 1"]
    assert not b.outside_story(book.chapters)


@pytest.mark.parametrize("title, paragraphs, kept", [
    ("Maman", ["— Maman !", "Il marchait."], ["— Maman !", "Il marchait."]),
    ("Marie", ["— Marie", "— Quoi ?"], ["— Marie", "— Quoi ?"]),
    ("La mer", ["La mer, la mer, toujours recommencée", "Paul Valéry", "Il marchait."],
     ["La mer, la mer, toujours recommencée", "Paul Valéry", "Il marchait."]),
    ("Il était une fois", ["Il était", "une fois un roi qui avait trois filles."], ["Il était", "une fois un roi qui avait trois filles."]),
    ("Enfin !", ["Enfin !", "Il marchait."], ["Il marchait."]),
    ("Chapitre 2", ["Chapitre 2 commence mal.", "Il marchait."], ["Chapitre 2 commence mal.", "Il marchait."]),
])
def test_a_first_line_that_only_looks_like_the_title_is_kept(title, paragraphs, kept):
    assert b._strip_title(title, paragraphs) == (title, kept)


@pytest.mark.parametrize("html, said", [
    ('<p class="note">« Je reviendrai. »</p>', ["« Je reviendrai. »"]),
    ('<div class="note"><p>Rendez-vous ce soir au vieux moulin.</p></div>', ["Rendez-vous ce soir au vieux moulin."]),
    ('<div class="notes"><p>Je relis mes notes du voyage.</p></div>', ["Je relis mes notes du voyage."]),
    ('<p>Relisez la règle n°<a href="#r12">12</a>.</p><p id="r12">12 hommes partirent.</p>',
     ["Relisez la règle n°12.", "12 hommes partirent."]),
    ('<p>Voir au chap.<a href="#c3">3</a>, puis.</p><p id="c3">3 jours passèrent.</p>', ["Voir au chap.3, puis.", "3 jours passèrent."]),
])
def test_author_text_that_looks_like_a_note_is_kept(html, said):
    assert b._html_to_paragraphs(f"<html><body>{html}</body></html>".encode())[1] == said


@pytest.mark.parametrize("html", [
    '<p>Il partit<span class="c5"><a href="#n1" id="r1">1</a></span>.</p><p id="n1"><a href="#r1">1</a>. Voir la lettre.</p>',
    '<p>Il partit<a epub:type="noteref" href="#n1">1</a>.</p><ol><li id="n1">Voir la lettre.</li></ol>',
    '<p>Il partit<a epub:type="noteref" href="#n1">1</a>.</p><aside epub:type="note" id="n1"><p>Voir la lettre.</p></aside>',
])
def test_more_kinds_of_notes_are_left_out(html):
    assert b._html_to_paragraphs(f"<html><body>{html}</body></html>".encode())[1] == ["Il partit."]


def test_a_note_call_after_italics_is_left_out():
    html = '<p>Il lut <i>Les Misérables</i><a href="#n1" id="r1">1</a>.</p><p id="n1"><a href="#r1">1</a> Roman de Hugo.</p>'
    assert b._html_to_paragraphs(f"<html><body>{html}</body></html>".encode())[1] == ["Il lut Les Misérables."]


@pytest.mark.parametrize("text", ["Les 2 m’ont vu.", "Ils étaient 2 l'un contre l'autre.", "le 5 m'importe peu",
                                  "1° les hommes ; 2° les femmes.", "Un certain Jean X, ouvrier.", "Son numéro : 06 123 456 789.",
                                  "Il avait 7 ans 3 mois."])
def test_more_text_left_as_it_is(text):
    assert b.prepare_text(text) == text


@pytest.mark.parametrize("written, said", [
    ("env. 3 000 hommes, p. 1 200", "environ trois mille hommes, page mille deux cents"),
    ("Le 2 m² et 4 cm³", "Le deux mètres carrés et quatre centimètres cubes"),
    ("1 000 000 € et 2 000 000 m", "un million d'euros et deux millions de mètres"),
    ("Il fait 30°.", "Il fait trente degrés."),
    ("Charles X et Pie V", "Charles dix et Pie cinq"),
])
def test_more_numbers_said_in_words(written, said):
    assert b.prepare_text(written) == said


@pytest.mark.parametrize("title, said", [("DIX", "Chapitre dix."), ("C", "C."), ("M.", "M."), ("MIX", "Mix."), ("— Chapitre 3 —", "Chapitre 3.")])
def test_word_titles_are_not_taken_for_numbers(title, said):
    assert b.build_script(b.Chapter(title, ["Texte."]), True)[0] == (said, b.PAUSE_TITLE)


def test_a_chapter_titled_notes_in_the_middle_of_the_book_is_read():
    chapters = [b.Chapter("Copyright", ["x"]), b.Chapter("Chapitre 1", ["x" * 900]), b.Chapter("Notes", ["x" * 1500]),
                b.Chapter("Chapitre 3", ["x" * 900]), b.Chapter("Notes", ["x" * 3000]), b.Chapter("Index", ["x"])]
    assert b.outside_story(chapters) == {1, 5, 6}


def test_publisher_pages_at_the_edges_are_left_out():
    chapters = [b.Chapter("Résumé", ["Un jeune homme part à la recherche de son père. " * 4]),
                b.Chapter("Chapitre 1", ["x" * 900]),
                b.Chapter("Achevé de numériser", ["Numérisé par Nord Compo. Dépôt légal : mars 2026. ISBN 978-2-07-012345-6. " * 2]),
                b.Chapter("Colophon des amis", ["Cet ouvrage a été composé par la maison. ISBN 978-2-07-012345-6, tous droits réservés."])]
    assert [c.title for c in b.keep_chapters(chapters, 500)] == ["Chapitre 1"]


def test_a_book_of_short_poems_opens(tmp_path):
    poem = "<p>" + "Sous le pont Mirabeau coule la Seine, et nos amours. " * 4 + "</p>"
    files = {f"p{i}.xhtml": xhtml(f"Poème {i}", poem) for i in range(1, 7)}
    book = b.read_epub(epub(tmp_path / "b.epub", files, [(n[:-6], n, XHTML, "") for n in files], [n[:-6] for n in files]), 500)
    assert [c.title for c in book.chapters] == [f"Poème {i}" for i in range(1, 7)]


def test_a_one_line_heading_that_says_more_becomes_the_title():
    assert b._strip_title("Chapitre 2", ["Chapitre 2 Le retour", "Il marchait."]) == ("Chapitre 2 Le retour", ["Il marchait."])


# ---- Second review ----

@pytest.mark.parametrize("html", [
    '<section><h2><a href="toc.xhtml#t3">3</a></h2><p>Il pleuvait sur la ville.</p><p>Marie attendait.</p></section>',
    '<div class="calibre1"><h2><a href="toc.xhtml#t1">1</a></h2><p>Il pleuvait sur la ville.</p><p>Marie attendait.</p></div>',
])
def test_a_heading_number_linking_to_the_contents_keeps_the_chapter(html):
    assert b._html_to_paragraphs(f"<html><body>{html}</body></html>".encode())[1][-2:] == ["Il pleuvait sur la ville.", "Marie attendait."]


def test_a_note_anchored_in_the_chapter_wrapper_does_not_take_the_chapter_with_it():
    html = ('<div class="calibre1"><h2>Chapitre 1</h2><p>Il partit<sup><a id="r1" href="#n1" epub:type="noteref">1</a></sup> vite.</p>'
            '<p>Suite.</p><a id="n1"></a><p><a href="#r1">1</a>. Voir la lettre.</p></div>')
    assert b._html_to_paragraphs(f"<html><body>{html}</body></html>".encode())[1] == ["Chapitre 1", "Il partit vite.", "Suite."]
    html = ('<div class="calibre1"><p>Il partit<sup><a href="#n1" id="r1">1</a></sup> vite.</p><p>Marie suivit.</p>'
            '<a id="n1" href="#r1">1</a> La note.</div>')
    assert b._html_to_paragraphs(f"<html><body>{html}</body></html>".encode())[1][:2] == ["Il partit vite.", "Marie suivit."]


@pytest.mark.parametrize("html", [
    '<p>Il partit<a href="#fn1" id="fnref1">1</a> vite.</p><p class="note" id="fn1"><a href="#fnref1" class="noteref">1</a> La note.</p>',
    '<p>Il partit<a id="FNanchor_1" href="#Footnote_1" class="fnanchor">[1]</a> vite.</p><div class="footnote"><p>'
    '<a id="Footnote_1" href="#FNanchor_1"><span class="label">[1]</span></a> La note.</p></div>',
    '<p>Il partit<a id="FNanchor_A" href="#Footnote_A" class="fnanchor">[A]</a> vite.</p><div class="footnote"><p>'
    '<a id="Footnote_A" href="#FNanchor_A"><span class="label">[A]</span></a> La note.</p></div>',
    '<p>Il partit<a href="#_ftn1" name="_ftnref1">1</a> vite.</p><div id="ftn1"><p><a href="#_ftnref1" name="_ftn1">1</a> La note.</p></div>',
])
def test_gutenberg_word_and_named_notes_are_left_out(html):
    assert b._html_to_paragraphs(f"<html><body>{html}</body></html>".encode())[1] == ["Il partit vite."]


@pytest.mark.parametrize("html", ['<h1>Notes</h1><p id="fn1"><a href="c1.xhtml#r1">1</a>. Voir la lettre du 3 mai.</p>',
                                  '<p class="calibre"><a id="filepos9"></a><a href="index_split_003.html#filepos12">1</a> Voir la lettre.</p>'])
def test_notes_in_a_file_of_notes_are_left_out(html):
    assert "Voir la lettre" not in " ".join(b._html_to_paragraphs(f"<html><body>{html}</body></html>".encode())[1])


def test_a_page_anchor_paragraph_is_not_a_scene_break():
    html = '<p>Il dit encore que la</p><p class="calibre"><a id="page_12"></a></p><p>route était longue.</p>' * 3
    assert "* * *" not in b._html_to_paragraphs(f"<html><body>{html}</body></html>".encode())[1]


def test_a_square_metre_written_with_sup():
    paragraphs = b._html_to_paragraphs("<html><body><p>Une chambre de 20 m<sup>2</sup> au 3<sup>e</sup>.</p></body></html>".encode())[1]
    assert b.prepare_text(paragraphs[0]) == "Une chambre de vingt mètres carrés au troisième."


def test_raw_nul_characters_do_not_break_reading(tmp_path):
    files = {"a.xhtml": f'<html><body><h1 id="c1">Un</h1><p>\x005\x00</p>{TEXT}<h1 id="c2">Deux</h1>{TEXT}</body></html>'}
    book = book_with(tmp_path, files, [("a.xhtml#c1", "Un"), ("a.xhtml#c2", "Deux")])
    assert [c.title for c in book.chapters] == ["Un", "Deux"]
    assert not any("\x00" in p for c in book.chapters for p in c.paragraphs)


def test_number_lines_above_anchored_headings_go_with_their_chapter(tmp_path):
    body = "".join(f'<p class="num">{n}</p><h2 id="c{n}">{t}</h2>{TEXT}' for n, t in ((1, "Le départ"), (2, "Le retour"), (3, "La fin")))
    book = book_with(tmp_path, {"a.xhtml": f"<html><body>{body}</body></html>"},
                     [("a.xhtml#c1", "1. Le départ"), ("a.xhtml#c2", "2. Le retour"), ("a.xhtml#c3", "3. La fin")])
    assert [c.title for c in book.chapters] == ["1. Le départ", "2. Le retour", "3. La fin"]
    assert all(len(c.paragraphs) == 1 for c in book.chapters)


def test_the_same_title_for_a_file_and_its_first_anchor_is_said_once(tmp_path):
    files = {"a.xhtml": f'<html><body><h2 id="h1">Chapitre 1</h2>{TEXT}</body></html>'}
    book = book_with(tmp_path, files, [("a.xhtml", "Chapitre 1"), ("a.xhtml#h1", "Chapitre 1")])
    assert [c.title for c in book.chapters] == ["Chapitre 1"]


def test_a_number_line_under_the_title_is_not_read(tmp_path):
    assert b._strip_title("Chapitre 12", ["12", "Il marchait."]) == ("Chapitre 12", ["Il marchait."])
    assert b._strip_title("Chapitre 12", ["3", "Il marchait."]) == ("Chapitre 12", ["3", "Il marchait."])


@pytest.mark.parametrize("title, paragraphs", [
    ("Silence", ["Elle ne répondit pas.", "Il attendit.", "Silence.", "Puis la porte claqua."]),
    ("I", ["I wandered lonely as a cloud", "That floats on high", "x"]),
    ("LA MER", ["La mer qu'on voit danser", "Le long des golfes clairs"]),
])
def test_story_lines_and_verses_are_not_taken_for_the_title(title, paragraphs):
    assert b._strip_title(title, paragraphs) == (title, paragraphs)


@pytest.mark.parametrize("written, said", [
    ("Il faisait -5 °C.", "Il faisait moins cinq degrés."),
    ("Il était à −10°.", "Il était à moins dix degrés."),
    ("Il paya 3,50 € le café.", "Il paya trois euros cinquante le café."),
    ("Le prix était de 1,50 €.", "Le prix était de un euro cinquante."),
    ("Le 180e régiment", "Le cent quatre-vingtième régiment"),
    ("Au Ier siècle apr. J.-C. Rome dominait.", "Au premier siècle après Jésus-Christ. Rome dominait."),
    ("Il était 2 h 30 m.", "Il était 2 heures 30."),
    ("la plaidoirie de Me Dupont fut longue.", "la plaidoirie de Maître Dupont fut longue."),
])
def test_second_review_numbers(written, said):
    assert b.prepare_text(written) == said


@pytest.mark.parametrize("text", ["Le mouvement Me Too a tout changé.", "Elle fredonnait « Love Me Tender ».",
                                  "Il cita Jean 3,16 de mémoire.", "Elle avait les 1001 nuits.", "Me Voici"])
def test_second_review_left_alone(text):
    assert b.prepare_text(text) == text


def test_roman_parts_of_a_title_are_said_as_numbers():
    assert b.spoken_title("Première partie. I") == "Première partie. Un"
    assert b.spoken_title("I. Le départ") == "Un. Le départ"


# ---- A table of contents that lists only the prologue (a Calibre conversion) ----

def sparse_book(tmp_path, as_ncx=True, anchor=False):
    files = {
        "front.xhtml": '<html><body><p class="auteur">Jeanne Exemple</p><p>Le Quai</p><p>Titre original : The Quay</p>'
                       '<p>Copyright © Jeanne Exemple 2013</p><p>ISBN : 978-2-0000-0000-0</p>'
                       + "<p>Ce roman est dédié à tous ceux qui attendent sur les quais, longtemps, sans savoir.</p>" * 4 + "</body></html>",
        "c0.xhtml": '<html><body><h2 id="toc_2">Prologue<br/><br/><span>L</span><span>e</span><span> </span><span>maître du quai</span></h2>'
                    f'<h3>1</h3>{TEXT}<h3>2</h3>{TEXT}</body></html>',
    }
    titles = [("Chapitre premier", "Le départ"), ("Interlude", "La lettre"), ("Chapitre 2", "Le fleuve"), ("Épilogue", "Les ailes")]
    for k, (a, t) in enumerate(titles, 1):
        files[f"c{k}.xhtml"] = f'<html><body><h2>{a}<br/>{t}</h2><h3>1</h3>{TEXT}<h3>2</h3>{TEXT}</body></html>'
    link = "c0.xhtml#toc_2" if anchor else "c0.xhtml"
    return book_with(tmp_path, files, [(link, "Prologue Le maître du quai")], ncx=as_ncx)


@pytest.mark.parametrize("as_ncx, anchor", [(True, False), (True, True), (False, False)])
def test_chapters_left_out_of_the_contents_are_found_by_their_headings(tmp_path, as_ncx, anchor):
    book = sparse_book(tmp_path, as_ncx, anchor)
    assert [c.title for c in book.chapters] == ["Prologue. Le maître du quai", "Chapitre premier. Le départ",
                                                "Interlude. La lettre", "Chapitre 2. Le fleuve", "Épilogue. Les ailes"]


def test_scene_numbers_are_pauses_not_words(tmp_path):
    book = sparse_book(tmp_path)
    for chapter in book.chapters:
        assert chapter.paragraphs[0] != "1" and "1" not in chapter.paragraphs and "2" not in chapter.paragraphs
        assert chapter.paragraphs.count(b.SCENE_BREAK) == 1          # before "2"; the "1" under the title is dropped


def test_title_and_copyright_pages_run_together_are_not_read(tmp_path):
    book = sparse_book(tmp_path)
    assert not any("Copyright" in p for c in book.chapters for p in c.paragraphs)


def test_a_drop_cap_does_not_split_the_first_word_of_a_heading():
    heading, _ = b._html_to_paragraphs('<html><body><h2>Prologue<br/><span>L</span><span>e</span> maître</h2></body></html>'.encode())
    assert heading == "Prologue. Le maître"


def test_a_contents_listing_every_chapter_still_joins_the_parts_of_a_long_chapter(tmp_path):
    # a long chapter split into files, the next ones without a heading: one chapter, as before
    files = {"a1.xhtml": f"<html><body><h2>Un</h2>{TEXT}</body></html>", "a2.xhtml": f"<html><body>{TEXT}</body></html>",
             "b1.xhtml": f"<html><body><h2>Deux</h2>{TEXT}</body></html>", "b2.xhtml": f"<html><body><h3>Une lettre</h3>{TEXT}</body></html>"}
    book = book_with(tmp_path, files, [("a1.xhtml", "Un"), ("b1.xhtml", "Deux")])
    assert [c.title for c in book.chapters] == ["Un", "Deux"]


def test_a_chapter_numbered_by_its_heading_keeps_its_number(tmp_path):
    files = {f"c{k}.xhtml": f"<html><body><h2>{k}</h2>{TEXT}</body></html>" for k in (1, 2, 3)}
    book = book_with(tmp_path, files, [])
    assert [c.title for c in book.chapters] == ["1", "2", "3"]


@pytest.mark.parametrize("opener", ["<h2>{s}</h2>", "<h3>Lundi {s} mai</h3>", "<h2>Section {s}</h2>"])
def test_a_complete_contents_is_not_taken_for_a_sparse_one(tmp_path, opener):
    files, links = {}, []
    for c in range(1, 4):
        files[f"c{c}.xhtml"] = f"<html><body><h1>Chapitre {c}</h1>{TEXT}</body></html>"
        links.append((f"c{c}.xhtml", f"Chapitre {c}"))
        for s in range(2, 5):
            files[f"c{c}s{s}.xhtml"] = f"<html><body>{opener.format(s=s)}{TEXT}</body></html>"
    assert [c.title for c in book_with(tmp_path, files, links).chapters] == ["Chapitre 1", "Chapitre 2", "Chapitre 3"]


def test_numbers_that_are_the_chapters_own_are_kept(tmp_path):
    files = {"a.xhtml": f"<html><body><h1>Odes</h1><h3>I</h3>{TEXT}<h3>II</h3>{TEXT}</body></html>",
             "b.xhtml": f"<html><body><h1>Livre I</h1><h2>1</h2>{TEXT}<h2>2</h2>{TEXT}</body></html>",
             "c.xhtml": f"<html><body><h2>Chapitre</h2><h2>3</h2>{TEXT}</body></html>"}
    book = book_with(tmp_path, files, [("a.xhtml", "Odes"), ("b.xhtml", "Livre I"), ("c.xhtml", "Chapitre 3")])
    odes, livre, chapitre = book.chapters
    assert "II" in odes.paragraphs and "2" in livre.paragraphs and chapitre.title == "Chapitre 3"


@pytest.mark.parametrize("heading, label", [("La nuit<br/>des longs couteaux", "La nuit des longs couteaux"),
                                            ("LE<br/>DÉPART", "Le départ")])
def test_a_title_the_heading_wraps_keeps_the_contents_form(tmp_path, heading, label):
    book = book_with(tmp_path, {"a.xhtml": f"<html><body><h1>{heading}</h1>{TEXT}</body></html>"}, [("a.xhtml", label)])
    assert book.chapters[0].title == label


@pytest.mark.parametrize("html, title", [('<span>1</span><span>Le départ</span>', "1 Le départ"),
                                         ('Chapitre 1<span>Le départ</span>', "Chapitre 1 Le départ"),
                                         ('<span>D</span><span>u sang</span>', "Du sang")])
def test_heading_pieces_are_kept_apart_but_a_drop_cap_is_joined(html, title):
    heading, _ = b._html_to_paragraphs(f"<html><body><h1>{html}</h1><p>{SENTENCE}</p></body></html>".encode())
    assert heading == title


def test_story_that_ends_with_a_colophon_is_still_read(tmp_path):
    files = {f"c{k}.xhtml": f"<html><body>{TEXT}</body></html>" for k in (1, 2)}
    files["c3.xhtml"] = f"<html><body><p>Le dernier soir. {SENTENCE * 12}</p><p>© Éditions Exemple, 2020. Tous droits réservés.</p></body></html>"
    book = book_with(tmp_path, files, [])
    assert any("Le dernier soir" in " ".join(c.paragraphs) for c in book.chapters)
