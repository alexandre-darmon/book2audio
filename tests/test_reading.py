"""Reading books: PDF and EPUB, on files made here so nothing has to be downloaded."""
import re
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

import pytest
from reportlab.lib import pdfencrypt
from reportlab.lib.pagesizes import A5
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import book2audio as b  # noqa: E402
import pdf_fixtures  # noqa: E402

TITLES = ["Chapitre I. La lettre", "Chapitre II. Le fleuve", "Chapitre III. Le retour", "Chapitre IV. La nuit"]


@pytest.mark.parametrize("outline", ["outline", "none"])
def test_pdf_book(tmp_path, outline):
    path = tmp_path / "book.pdf"
    pdf_fixtures.make(str(path), outline=outline == "outline")
    book = b.open_book(path, 500)
    assert (book.title, book.author, book.language) == ("La Maison du quai", "Jeanne Exemple", "fr")
    assert [c.title for c in book.chapters] == TITLES
    for chapter in book.chapters:
        # no running head, page number or table of contents line, words cut at line ends joined again
        assert chapter.paragraphs == pdf_fixtures.PARAS * 3
    assert book.cover.startswith(b"\xff\xd8") and book.cover_ext == ".jpg"


def test_pdf_without_headings_is_cut_into_parts(tmp_path):
    path = tmp_path / "report.pdf"
    c = canvas.Canvas(str(path), pagesize=A5)
    y, page = 550, 1
    para = "This is a plain report without any heading, to check that a long document is still cut into parts. " * 4
    for _ in range(120):
        for line in textwrap.wrap(para, 70):
            if y < 60:
                c.drawString(200, 30, str(page))
                c.showPage()
                page, y = page + 1, 550
            c.drawString(40, y, line)
            y -= 14
        y -= 8
    c.save()
    book = b.open_book(path, 500)
    assert book.language == "en" and book.author == ""
    assert len(book.chapters) >= 3
    assert all(c.title.startswith("Pages ") for c in book.chapters)
    assert not any(p.strip().isdigit() for c in book.chapters for p in c.paragraphs)


def test_scanned_pdf(tmp_path):
    path = tmp_path / "scan.pdf"
    c = canvas.Canvas(str(path), pagesize=A5)
    for _ in range(3):
        c.rect(20, 20, 380, 550, fill=1)
        c.showPage()
    c.save()
    with pytest.raises(SystemExit, match="scanned"):
        b.open_book(path, 500)


def test_password_pdf(tmp_path):
    path = tmp_path / "locked.pdf"
    c = canvas.Canvas(str(path), pagesize=A5, encrypt=pdfencrypt.StandardEncryption("secret"))
    c.drawString(50, 500, "hidden text " * 5)
    c.showPage()
    c.save()
    with pytest.raises(SystemExit, match="password"):
        b.open_book(path, 500)


def test_epub_book(tmp_path):
    path = tmp_path / "book.epub"
    text = "<p>" + "Il était une fois une maison sur le quai. " * 30 + "</p>"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml", '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                   '<rootfiles><rootfile full-path="book.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        z.writestr("book.opf", '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
                   '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Test</dc:title><dc:creator>Auteur</dc:creator>'
                   '<dc:language>fr</dc:language></metadata><manifest>'
                   '<item id="a" href="a.xhtml" media-type="application/xhtml+xml"/><item id="b" href="b.xhtml" media-type="application/xhtml+xml"/>'
                   '</manifest><spine><itemref idref="a"/><itemref idref="b"/></spine></package>')
        for name, title in (("a.xhtml", "Premier"), ("b.xhtml", "Second")):
            z.writestr(name, f"<html><body><h1>{title}</h1>{text}</body></html>")
    book = b.open_book(path, 500)
    assert (book.title, book.author, book.language) == ("Test", "Auteur", "fr")
    assert [c.title for c in book.chapters] == ["Premier", "Second"]


@pytest.mark.parametrize("text,lang", [
    ("Le chat est dans la maison et il ne veut pas sortir pour la pluie.", "fr"),
    ("The cat was in the house and it did not want to go out in the rain.", "en"),
    ("Der Hund ist nicht in dem Haus und er will auch nicht hinaus.", "de"),
    ("El perro está en la casa pero no quiere salir con la lluvia.", "es"),
])
def test_guess_language(text, lang):
    assert b.guess_language(text) == lang


def test_command_line_lists_pdf_chapters(tmp_path):
    path = tmp_path / "book.pdf"
    pdf_fixtures.make(str(path), outline=True)
    result = subprocess.run([sys.executable, str(ROOT / "book2audio.py"), str(path), "--list"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "Chapitre IV. La nuit" in result.stdout


def _epub(path, pages, numbers_alone=False):
    """An EPUB whose chapters carry the printed book's page numbers, marked or as lines of their own."""
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml", '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                   '<rootfiles><rootfile full-path="book.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        z.writestr("book.opf", '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
                   '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Pages</dc:title><dc:language>fr</dc:language></metadata><manifest>'
                   + "".join(f'<item id="c{i}" href="c{i}.xhtml" media-type="application/xhtml+xml"/>' for i in range(len(pages)))
                   + '</manifest><spine>' + "".join(f'<itemref idref="c{i}"/>' for i in range(len(pages))) + '</spine></package>')
        for i, body in enumerate(pages):
            z.writestr(f"c{i}.xhtml", f'<html xmlns:epub="http://www.idpf.org/2007/ops"><body><h1>Chapitre {i + 1}</h1>{body}</body></html>')


SENTENCE = "Il marchait le long du fleuve sans savoir où aller ce soir-là. "


def test_epub_page_numbers_are_not_read(tmp_path):
    path = tmp_path / "marked.epub"
    _epub(path, [
        f'<p>{SENTENCE * 8}<span epub:type="pagebreak" id="page12" title="12">12</span>{SENTENCE * 8}</p>'
        f'<p>{SENTENCE * 6}<span class="pagenum"><a id="Page_13">[13]</a></span> {SENTENCE * 6}</p>'
        f'<div role="doc-pagebreak" aria-label="14">14</div><p>{SENTENCE * 6}<a id="page15" class="calibre">15</a></p>',
    ])
    text = " ".join(b.open_book(path, 100).chapters[0].paragraphs)
    assert not any(n in text for n in ("12", "13", "14", "15")), text

    path = tmp_path / "alone.epub"                    # converted books: the number on a line of its own
    # the page ends in the middle of a sentence, which goes on after the number
    _epub(path, [f"<p>{SENTENCE * 25}Il marchait</p><p>{n}</p><p>le long du fleuve. {SENTENCE * 25}Il marchait</p><p>- {n + 1} -</p><p>le long du fleuve.</p>"
                 for n in (21, 23, 25)])
    for chapter in b.open_book(path, 100).chapters:
        assert not any(re.search(r"\d", p) for p in chapter.paragraphs), chapter.paragraphs


def test_section_numbers_are_kept(tmp_path):
    path = tmp_path / "sections.epub"                 # 1, 2, 3 in every chapter: the author's own sections
    _epub(path, ["".join(f"<p>{n}</p><p>{SENTENCE * 10}</p>" for n in (1, 2, 3)) for _ in range(3)])
    for chapter in b.open_book(path, 100).chapters:
        assert [p for p in chapter.paragraphs if p.isdigit()] == ["1", "2", "3"]


def test_numbers_that_are_not_pages_are_kept(tmp_path):
    years = [[SENTENCE * 60, str(y), SENTENCE * 60] for y in (1940, 1941, 1942, 1943)]      # a memoir, a year per part
    chapters = [b.Chapter(f"Partie {i}", list(p)) for i, p in enumerate(years, 1)]
    b._drop_page_numbers(chapters)
    assert [p for c in chapters for p in c.paragraphs if p.isdigit()] == ["1940", "1941", "1942", "1943"]

    # sections starting again at 1 in each chapter, among page numbers on lines of their own: only the pages go
    mixed, page = [], 101
    for _ in range(3):
        paras = []
        for section in (1, 2, 3):
            paras += [str(section), SENTENCE * 25 + "Il marchait", str(page), "le long du fleuve. " + SENTENCE * 25]
            page += 1
        mixed.append(b.Chapter("Chapitre", paras))
    b._drop_page_numbers(mixed)
    assert all([p for p in c.paragraphs if p.isdigit()] == ["1", "2", "3"] for c in mixed)

    for html, kept in ((b'<h1 class="chapter pagebreak">IV</h1><p>Texte.</p>', "IV"),       # a heading asking for a new page
                       (b'<p id="p3" class="center">II</p><p id="p4">Vers.</p>', "II"),       # ids that number paragraphs
                       (b'<p id="p3">Mil</p><p>Vers.</p>', "Mil")):
        heading, paras = b._html_to_paragraphs(html)
        assert kept in (heading, *paras)
    assert b._html_to_paragraphs(b'<p>Il dit<span class="pagenum"><a id="Page_vii">[Pg vii]</a></span> oui.</p>')[1] == ["Il dit oui."]


def test_page_numbers_run_on_through_gaps_and_volumes():
    chapters, page = [], 1
    for volume in range(2):                          # two volumes in one file: the pages start again
        page = 1
        for _ in range(6):
            paras = []
            for _ in range(10):
                paras += [SENTENCE * 30 + "et puis", str(page), "il partit. "]
                page += 1
            page += 4                                # a plate or a part title without a number
            chapters.append(b.Chapter("Chapitre", paras))
    b._drop_page_numbers(chapters)
    assert not any(p.isdigit() for c in chapters for p in c.paragraphs)

    one = [b.Chapter("Nouvelle", [x for n in range(1, 10) for x in (SENTENCE * 30 + "et puis", str(n), "il partit.")])]
    b._drop_page_numbers(one)                        # a short story in one file
    assert not any(p.isdigit() for p in one[0].paragraphs)

    sonnets = [b.Chapter("Sonnets", [x for n in range(1, 155) for x in (str(n), SENTENCE * 9)])]
    b._drop_page_numbers(sonnets)                    # numbered poems, each a complete text
    assert sum(p.isdigit() for p in sonnets[0].paragraphs) == 154


def test_old_mobi_page_numbers_are_not_read(tmp_path):
    # an old MOBI unpacks to one HTML page: it goes through the EPUB reader, page numbers included
    html = tmp_path / "book.html"
    body = "".join(f"<mbp:pagebreak/><h2>Chapitre {c}</h2>"
                   + "".join(f"<p>{SENTENCE * 30}et puis</p><p>{p}</p><p>il partit. {SENTENCE * 5}</p>" for p in range(c * 10, c * 10 + 6))
                   for c in range(1, 4))
    html.write_text(f"<html><body>{body}</body></html>", encoding="utf-8")
    out = tmp_path / "book.epub"
    b.html_to_epub(html, out, "Livre")
    book = b.open_book(out, 100)
    assert len(book.chapters) == 3
    assert not any(p.isdigit() for c in book.chapters for p in c.paragraphs)
    assert all("et puis il partit." in " ".join(c.paragraphs) for c in book.chapters)


def test_pdf_page_numbers_left_in_the_text_are_not_read(tmp_path):
    # numbers the running-head check cannot see (printed at varying places) are caught by the same rule as in an EPUB
    chapters = [b.Chapter("Chapitre", [x for n in range(c * 8, c * 8 + 8) for x in (SENTENCE * 30 + "et puis", str(n), "il partit.")])
                for c in range(1, 4)]
    b._drop_page_numbers(chapters)
    assert not any(p.isdigit() for c in chapters for p in c.paragraphs)
    assert chapters[0].paragraphs[0].endswith("et puis il partit.")


def test_pdfs_opened_at_the_same_time_do_not_crash(tmp_path):
    # the page opens a dropped PDF while the queue opens another: the PDF library is not made for that
    import threading
    paths = []
    for i in range(4):
        paths.append(tmp_path / f"b{i}.pdf")
        pdf_fixtures.make(str(paths[-1]), outline=bool(i % 2))
    books = []
    threads = [threading.Thread(target=lambda p=p: books.append(b.read_pdf(p, 500))) for p in paths * 3]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(books) == 12 and all(len(x.chapters) == 4 for x in books)
