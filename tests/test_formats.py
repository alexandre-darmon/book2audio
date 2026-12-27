"""Reading books of every format, and the command line: EPUB edge cases, old MOBI files, Kindle dispatch, PDF metadata, errors."""
import os
import re
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pytest
from reportlab.lib.pagesizes import A5
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import book2audio as b  # noqa: E402
import pdf_fixtures  # noqa: E402

SENTENCE = "Il marchait le long du fleuve sans savoir où aller ce soir-là. "
TEXT = f"<p>{SENTENCE * 12}</p>"                       # about 750 characters: above the default min_chars
CONTAINER = ('<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
             '<rootfiles><rootfile full-path="{}" media-type="application/oebps-package+xml"/></rootfiles></container>')
JPEG = b"\xff\xd8\xff\xe0" + b"\0" * 20 + b"\xff\xd9"
PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 20


def epub(path, files, manifest, spine, opf="book.opf", metadata=None, extra_meta="", container=True):
    """An EPUB made of the given files: manifest is a list of (id, href, media-type, properties)."""
    if metadata is None:
        metadata = "<dc:title>Le Livre</dc:title><dc:creator>Jeanne Exemple</dc:creator><dc:language>fr</dc:language>"
    items = "".join(f'<item id="{i}" href="{h}" media-type="{t}"' + (f' properties="{p}"' if p else "") + "/>"
                    for i, h, t, p in manifest)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        if container:
            z.writestr("META-INF/container.xml", CONTAINER.format(opf))
        z.writestr(opf, '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
                        f'<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">{metadata}{extra_meta}</metadata>'
                        f'<manifest>{items}</manifest><spine>'
                        + "".join(f'<itemref idref="{s}"/>' for s in spine) + "</spine></package>")
        for name, data in files.items():
            z.writestr(name, data)
    return path


def xhtml(heading, body=TEXT):
    return f"<html><body>{f'<h1>{heading}</h1>' if heading else ''}{body}</body></html>"


def chapters_epub(path, n=3, **kw):
    """A plain EPUB 2 book of n chapters, no table of contents."""
    files = {f"c{i}.xhtml": xhtml(f"Chapitre {i}") for i in range(1, n + 1)}
    manifest = [(f"c{i}", f"c{i}.xhtml", "application/xhtml+xml", "") for i in range(1, n + 1)]
    return epub(path, files, manifest, [m[0] for m in manifest], **kw)


def cli(*args, home):
    """The command line as a user runs it, in a home of its own, without Calibre."""
    scratch = Path(home) / "tmp"                      # KindleUnpack's temporary folders stay in the test's folder too
    scratch.mkdir(exist_ok=True)
    env = {**os.environ, "HOME": str(home), "BOOK2AUDIO_NO_CALIBRE": "1", "TMPDIR": str(scratch)}
    return subprocess.run([sys.executable, str(ROOT / "book2audio.py"), *map(str, args)],
                          capture_output=True, text=True, env=env, timeout=60)


# ---------------------------------------------------------------- EPUB: chapters and tables of contents
def test_epub3_nav_titles_win_and_nav_page_is_not_read(tmp_path):
    nav = ('<html xmlns:epub="http://www.idpf.org/2007/ops"><body>'
           '<nav epub:type="page-list"><ol><li><a href="a.xhtml#p1">1</a></li></ol></nav>'    # page list first: not the toc
           '<nav epub:type="toc"><h1>Sommaire</h1><ol><li><a href="a.xhtml">Un départ</a></li>'
           '<li><a href="b.xhtml#top">Un retour</a></li></ol></nav>' + TEXT + "</body></html>")
    path = epub(tmp_path / "nav.epub",
                {"nav.xhtml": nav, "a.xhtml": xhtml("Chapitre 1"), "b.xhtml": xhtml("Chapitre 2")},
                [("nav", "nav.xhtml", "application/xhtml+xml", "nav"),
                 ("a", "a.xhtml", "application/xhtml+xml", ""), ("b", "b.xhtml", "application/xhtml+xml", "")],
                ["nav", "a", "b"])
    book = b.read_epub(path, 500)
    # the nav page is in the spine (EPUB 3 allows it) but it is a menu, not a chapter
    assert [c.title for c in book.chapters] == ["Un départ", "Un retour"]
    # the heading that differs from the toc label stays in the text: it is part of the page
    assert book.chapters[0].paragraphs[0] == "Chapitre 1"


def test_epub2_ncx_titles(tmp_path):
    ncx = ('<?xml version="1.0"?><ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1"><navMap>'
           '<navPoint id="n1"><navLabel><text>Première  partie</text></navLabel><content src="a.xhtml#start"/></navPoint>'
           '<navPoint id="n2"><navLabel><text>Seconde partie</text></navLabel><content src="b.xhtml"/>'
           '<navPoint id="n3"><navLabel><text>Sous-partie</text></navLabel><content src="b.xhtml#sub"/></navPoint></navPoint>'
           "</navMap></ncx>")
    path = epub(tmp_path / "ncx.epub", {"toc.ncx": ncx, "a.xhtml": xhtml(None), "b.xhtml": xhtml("Seconde partie")},
                [("ncx", "toc.ncx", "application/x-dtbncx+xml", ""),
                 ("a", "a.xhtml", "application/xhtml+xml", ""), ("b", "b.xhtml", "application/xhtml+xml", "")],
                ["a", "b"])
    book = b.read_epub(path, 500)
    # white space in labels is tidied; a nested entry pointing into the same file does not rename it
    assert [c.title for c in book.chapters] == ["Première partie", "Seconde partie"]
    # the heading equal to the title is announced once, not read twice
    assert book.chapters[1].paragraphs[0].startswith("Il marchait")


def test_split_chapter_files_continue_the_chapter(tmp_path):
    # publishers cut long chapters into several files: only the first is in the table of contents
    ncx = ('<?xml version="1.0"?><ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><navMap>'
           '<navPoint><navLabel><text>Chapitre 1</text></navLabel><content src="c1.xhtml"/></navPoint>'
           '<navPoint><navLabel><text>Chapitre 2</text></navLabel><content src="c2.xhtml"/></navPoint></navMap></ncx>')
    files = {"toc.ncx": ncx, "c1.xhtml": xhtml("Chapitre 1"), "c1b.xhtml": xhtml(None, "<p>La suite du premier chapitre.</p>"),
             "c2.xhtml": xhtml("Chapitre 2")}
    manifest = [("ncx", "toc.ncx", "application/x-dtbncx+xml", "")] + \
               [(n[:-6], n, "application/xhtml+xml", "") for n in ("c1.xhtml", "c1b.xhtml", "c2.xhtml")]
    book = b.read_epub(epub(tmp_path / "split.epub", files, manifest, ["c1", "c1b", "c2"]), 500)
    assert [c.title for c in book.chapters] == ["Chapitre 1", "Chapitre 2"]
    assert book.chapters[0].paragraphs[-1] == "La suite du premier chapitre."


def test_files_before_the_first_toc_entry_are_their_own_chapter(tmp_path):
    # a foreword left out of the table of contents comes before any chapter: nothing to append it to
    ncx = ('<?xml version="1.0"?><ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><navMap>'
           '<navPoint><navLabel><text>Chapitre 1</text></navLabel><content src="c1.xhtml"/></navPoint></navMap></ncx>')
    files = {"toc.ncx": ncx, "pre.xhtml": xhtml("Avant-propos"), "c1.xhtml": xhtml("Chapitre 1")}
    manifest = [("ncx", "toc.ncx", "application/x-dtbncx+xml", ""),
                ("pre", "pre.xhtml", "application/xhtml+xml", ""), ("c1", "c1.xhtml", "application/xhtml+xml", "")]
    book = b.read_epub(epub(tmp_path / "pre.epub", files, manifest, ["pre", "c1"]), 500)
    assert [c.title for c in book.chapters] == ["Avant-propos", "Chapitre 1"]


def test_short_sections_are_skipped_by_min_chars(tmp_path):
    files = {"cover.xhtml": xhtml("Couverture", "<p>Éditions du Quai</p>"), "c1.xhtml": xhtml("Chapitre 1"),
             "c2.xhtml": xhtml("Chapitre 2", "<p>Court.</p>")}
    manifest = [(n[:-6], n, "application/xhtml+xml", "") for n in files]
    path = epub(tmp_path / "short.epub", files, manifest, [m[0] for m in manifest])
    assert [c.title for c in b.read_epub(path, 500).chapters] == ["Chapitre 1"]
    assert [c.title for c in b.read_epub(path, 1).chapters] == ["Couverture", "Chapitre 1", "Chapitre 2"]


def test_missing_and_non_html_spine_items_are_skipped(tmp_path):
    files = {"c1.xhtml": xhtml("Chapitre 1"), "c3.xhtml": xhtml("Chapitre 3"), "img.jpg": JPEG}
    manifest = [("c1", "c1.xhtml", "application/xhtml+xml", ""), ("c2", "c2.xhtml", "application/xhtml+xml", ""),
                ("img", "img.jpg", "image/jpeg", ""), ("c3", "c3.xhtml", "application/xhtml+xml", "")]
    # c2 is listed but not in the zip, "ghost" is not in the manifest at all, an image sits in the spine
    path = epub(tmp_path / "holes.epub", files, manifest, ["c1", "c2", "ghost", "img", "c3"])
    assert [c.title for c in b.read_epub(path, 500).chapters] == ["Chapitre 1", "Chapitre 3"]


def test_sections_without_heading_or_toc_are_numbered(tmp_path):
    files = {f"s{i}.xhtml": xhtml(None) for i in range(3)}
    manifest = [(f"s{i}", f"s{i}.xhtml", "application/xhtml+xml", "") for i in range(3)]
    book = b.read_epub(epub(tmp_path / "bare.epub", files, manifest, [m[0] for m in manifest]), 500)
    assert [c.title for c in book.chapters] == ["Section 1", "Section 2", "Section 3"]


def test_nested_folders_and_url_encoded_hrefs(tmp_path):
    nav = ('<html><body><nav epub:type="toc" xmlns:epub="http://www.idpf.org/2007/ops"><ol>'
           '<li><a href="../Text/chapitre%201.xhtml">L\'été</a></li>'
           '<li><a href="../Text/chapitre%202.xhtml#debut">L\'hiver</a></li></ol></nav></body></html>')
    files = {"OEBPS/Nav/nav.xhtml": nav, "OEBPS/Text/chapitre 1.xhtml": xhtml("Un"),
             "OEBPS/Text/chapitre 2.xhtml": xhtml("Deux"), "OEBPS/Images/la couverture.jpg": JPEG}
    manifest = [("nav", "Nav/nav.xhtml", "application/xhtml+xml", "nav"),
                ("c1", "Text/chapitre%201.xhtml", "application/xhtml+xml", ""),
                ("c2", "Text/chapitre%202.xhtml", "application/xhtml+xml", ""),
                ("img", "Images/la%20couverture.jpg", "image/jpeg", "cover-image")]
    book = b.read_epub(epub(tmp_path / "nested.epub", files, manifest, ["c1", "c2"], opf="OEBPS/content.opf"), 500)
    assert [c.title for c in book.chapters] == ["L'été", "L'hiver"]
    assert book.cover == JPEG and book.cover_ext == ".jpg"


def test_non_utf8_xhtml(tmp_path):
    latin = ('<?xml version="1.0" encoding="iso-8859-1"?><html><body><h1>Été</h1><p>'
             + "Ça déçoit à peine, où qu'il aille. " * 25 + "</p></body></html>").encode("latin-1")
    cp1252 = ('<html><head><meta charset="windows-1252"/></head><body><h1>Œuvre</h1><p>'
              + "« Bientôt », dit-il… c’était l’œuvre. " * 25 + "</p></body></html>").encode("cp1252")
    files = {"a.xhtml": latin, "b.xhtml": cp1252}
    manifest = [("a", "a.xhtml", "application/xhtml+xml", ""), ("b", "b.xhtml", "application/xhtml+xml", "")]
    book = b.read_epub(epub(tmp_path / "latin.epub", files, manifest, ["a", "b"]), 500)
    assert [c.title for c in book.chapters] == ["Été", "Œuvre"]
    assert "Ça déçoit à peine" in book.chapters[0].paragraphs[0]
    assert "c’était l’œuvre" in book.chapters[1].paragraphs[0]
    assert "\ufffd" not in " ".join(p for c in book.chapters for p in c.paragraphs)


# ---------------------------------------------------------------- EPUB: metadata and cover
def test_metadata_defaults(tmp_path):
    path = chapters_epub(tmp_path / "Mon_livre.epub", metadata="<dc:language>FR-ca</dc:language>")
    book = b.read_epub(path, 500)
    # no title: the file name; no author: empty; language as given, in lower case
    assert (book.title, book.author, book.language) == ("Mon_livre", "", "fr-ca")
    assert b.read_epub(chapters_epub(tmp_path / "x.epub", metadata=""), 500).language == "en"


@pytest.mark.parametrize("index, volume", [("2.0", "2"), ("1.5", "1.5"), ("", ""), ("abc", ""), ("0", "")])
def test_calibre_series_and_volume(tmp_path, index, volume):
    extra = '<meta name="calibre:series" content="Fondation"/>' + (f'<meta name="calibre:series_index" content="{index}"/>' if index else "")
    book = b.read_epub(chapters_epub(tmp_path / "s.epub", extra_meta=extra), 500)
    assert (book.series, book.volume) == ("Fondation", volume)


def test_epub3_collection_is_a_series_unless_it_is_a_set(tmp_path):
    series = ('<meta property="belongs-to-collection" id="c1">Les Rougon-Macquart</meta>'
              '<meta refines="#c1" property="collection-type">series</meta><meta refines="#c1" property="group-position">7</meta>')
    book = b.read_epub(chapters_epub(tmp_path / "a.epub", extra_meta=series), 500)
    assert (book.series, book.volume) == ("Les Rougon-Macquart", "7")
    a_set = ('<meta property="belongs-to-collection" id="c2">Romans du XIXe</meta>'
             '<meta refines="#c2" property="collection-type">set</meta>')
    assert b.read_epub(chapters_epub(tmp_path / "b.epub", extra_meta=a_set), 500).series == ""


def test_no_series_no_volume_and_a_plain_book_has_no_extras(tmp_path):
    # Calibre writes series_index 1.0 into every book: alone it is not a volume
    book = b.read_epub(chapters_epub(tmp_path / "i.epub", extra_meta='<meta name="calibre:series_index" content="1.0"/>'), 500)
    assert (book.series, book.volume) == ("", "")
    book = b.read_epub(chapters_epub(tmp_path / "p.epub"), 500)
    assert (book.series, book.volume, book.summary, book.year) == ("", "", "", "")


def test_description_becomes_plain_text_and_is_cut(tmp_path):
    html = "&lt;p&gt;Un  roman &amp;amp; une &lt;b&gt;histoire&lt;/b&gt;.&lt;/p&gt;"
    book = b.read_epub(chapters_epub(tmp_path / "d.epub", extra_meta=f"<dc:description>{html}</dc:description>"), 500)
    assert book.summary == "Un roman & une histoire."
    long = "mot " * 1500
    book = b.read_epub(chapters_epub(tmp_path / "l.epub", extra_meta=f"<dc:description>{long}</dc:description>"), 500)
    assert book.summary.endswith("…") and 3900 < len(book.summary) <= 4001 and "mot…" in book.summary


@pytest.mark.parametrize("dates, year", [
    ('<dc:date>2015-03-12T00:00:00+00:00</dc:date>', "2015"),
    ('<dc:date>0101-01-01T00:00:00+00:00</dc:date>', ""),       # Calibre's "unknown"
    ('<dc:date>1862</dc:date>', "1862"),
    ('<dc:date>2999-01-01</dc:date>', ""),
    ('<dc:date opf:event="modification" xmlns:opf="http://www.idpf.org/2007/opf">2020-05-01</dc:date>'
     '<dc:date opf:event="publication" xmlns:opf="http://www.idpf.org/2007/opf">1998</dc:date>', "1998"),
])
def test_publication_year(tmp_path, dates, year):
    assert b.read_epub(chapters_epub(tmp_path / "y.epub", extra_meta=dates), 500).year == year


def test_series_kept_in_a_comment_by_kindleunpack(tmp_path):
    comment = ('<!-- Extra MetaData from RESC\n<meta name="calibre:series" content="Dune"/>'
               '<meta name="calibre:series_index" content="3.0"/>\n-->')
    book = b.read_epub(chapters_epub(tmp_path / "k.epub", extra_meta=comment), 500)
    assert (book.series, book.volume) == ("Dune", "3")


def test_book_metadata_never_raises():
    assert b.book_metadata(None, "") == {"series": "", "volume": "", "summary": "", "year": ""}


@pytest.mark.parametrize("how", ["properties", "meta", "id", "href"])
def test_cover_is_found(tmp_path, how):
    manifest = [("c1", "c1.xhtml", "application/xhtml+xml", ""), ("pic", "pic.jpg", "image/jpeg", "")]
    extra = ""
    if how == "properties":
        manifest.append(("img9", "images/i9.jpg", "image/jpeg", "cover-image"))
    elif how == "meta":
        manifest.append(("img9", "images/i9.jpg", "image/jpeg", ""))
        extra = '<meta name="cover" content="img9"/>'
    elif how == "id":
        manifest.append(("cover", "images/i9.jpg", "image/jpeg", ""))
    else:
        manifest.append(("img9", "images/cover.jpg", "image/jpeg", ""))
    files = {"c1.xhtml": xhtml("Chapitre 1"), "pic.jpg": b"\xff\xd8 not the cover", "images/i9.jpg": JPEG, "images/cover.jpg": JPEG}
    book = b.read_epub(epub(tmp_path / "cover.epub", files, manifest, ["c1"], extra_meta=extra), 500)
    assert book.cover == JPEG and book.cover_ext == ".jpg"


def test_png_cover(tmp_path):
    manifest = [("c1", "c1.xhtml", "application/xhtml+xml", ""), ("cov", "cov.png", "image/png", "cover-image")]
    book = b.read_epub(epub(tmp_path / "png.epub", {"c1.xhtml": xhtml("Un"), "cov.png": PNG}, manifest, ["c1"]), 500)
    assert book.cover == PNG and book.cover_ext == ".png"


def test_cover_listed_but_missing_or_absent(tmp_path):
    manifest = [("c1", "c1.xhtml", "application/xhtml+xml", ""), ("cov", "cov.jpg", "image/jpeg", "cover-image")]
    book = b.read_epub(epub(tmp_path / "nocov.epub", {"c1.xhtml": xhtml("Un")}, manifest, ["c1"]), 500)
    assert (book.cover, book.cover_ext) == (b"", "")         # listed but not in the zip: no cover, no crash
    book = b.read_epub(chapters_epub(tmp_path / "plain.epub"), 500)
    assert (book.cover, book.cover_ext) == (b"", "")


def test_cover_meta_pointing_to_a_page_still_finds_the_image(tmp_path):
    # some converters point the cover meta at the cover page, not its image: the image named "cover" is still there
    manifest = [("titlepage", "titlepage.xhtml", "application/xhtml+xml", ""), ("c1", "c1.xhtml", "application/xhtml+xml", ""),
                ("cover", "cover.jpg", "image/jpeg", "")]
    files = {"titlepage.xhtml": "<html><body><img src='cover.jpg'/></body></html>", "c1.xhtml": xhtml("Un"), "cover.jpg": JPEG}
    book = b.read_epub(epub(tmp_path / "metapage.epub", files, manifest, ["titlepage", "c1"],
                            extra_meta='<meta name="cover" content="titlepage"/>'), 500)
    assert book.cover == JPEG


def test_encrypted_parts_warn(tmp_path, capsys):
    path = chapters_epub(tmp_path / "drm.epub")
    with zipfile.ZipFile(path, "a") as z:
        z.writestr("META-INF/encryption.xml", '<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                   '<EncryptedData xmlns="http://www.w3.org/2001/04/xmlenc#"/></encryption>')
    book = b.read_epub(path, 500)
    assert "encrypted" in capsys.readouterr().err
    assert len(book.chapters) == 3                    # the readable parts are still read

    # an encryption.xml that lists nothing encrypted: no warning
    path = chapters_epub(tmp_path / "fonts.epub")
    with zipfile.ZipFile(path, "a") as z:
        z.writestr("META-INF/encryption.xml", '<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container"/>')
    b.read_epub(path, 500)
    assert "encrypted" not in capsys.readouterr().err


# ---------------------------------------------------------------- open_book: broken files
@pytest.mark.parametrize("damage", ["not a zip", "no container", "no rootfile", "bad opf xml", "opf missing"])
def test_broken_epub_exits_with_a_message(tmp_path, damage):
    path = tmp_path / "broken.epub"
    if damage == "not a zip":
        path.write_bytes(b"%PDF-1.4 this is not an EPUB at all")
    elif damage == "no container":
        chapters_epub(path, container=False)
    else:
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("mimetype", "application/epub+zip")
            if damage == "no rootfile":
                z.writestr("META-INF/container.xml", '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"/>')
            else:
                z.writestr("META-INF/container.xml", CONTAINER.format("book.opf"))
            if damage == "bad opf xml":
                z.writestr("book.opf", "<package><metadata></package")
    with pytest.raises(SystemExit, match="broken.epub is not a readable EPUB file"):
        b.open_book(path, 500)


def test_book_without_readable_text_exits(tmp_path):
    files = {"c1.xhtml": "<html><body><img src='scan1.jpg'/></body></html>", "c2.xhtml": xhtml("Deux", "<p>Trop court.</p>")}
    manifest = [("c1", "c1.xhtml", "application/xhtml+xml", ""), ("c2", "c2.xhtml", "application/xhtml+xml", "")]
    with pytest.raises(SystemExit, match="No readable text"):
        b.open_book(epub(tmp_path / "images.epub", files, manifest, ["c1", "c2"]), 500)


# ---------------------------------------------------------------- old MOBI: one HTML page, cut again
def mobi_folder(tmp_path, body, opf="", ncx=""):
    """What KindleUnpack leaves for an old MOBI: book.html, and beside it content.opf and toc.ncx."""
    folder = tmp_path / "mobi7"
    folder.mkdir()
    (folder / "book.html").write_text(f"<html><head><guide></guide></head><body>{body}</body></html>", encoding="utf-8")
    if opf:
        (folder / "content.opf").write_text(opf, encoding="utf-8")
    if ncx:
        (folder / "toc.ncx").write_text(ncx, encoding="utf-8")
    return folder / "book.html"


def test_old_mobi_chapters_from_ncx_and_contents_page_skipped(tmp_path):
    body = ('<p><a id="toc"/>Table des matières</p><p>Chapitre premier ..... 1</p><p>Chapitre deux ..... 9</p>'
            '<mbp:pagebreak/><p><a id="c1"/><b>CHAPITRE PREMIER</b></p><p>' + SENTENCE * 15 + "</p>"
            '<mbp:pagebreak/><h2><a id="c2"/>CHAPITRE DEUX</h2><p>' + SENTENCE * 15 + "</p>")
    opf = ('<package><metadata><dc:title>Le  Quai</dc:title><dc:creator>Jeanne Exemple</dc:creator><dc:language>fr</dc:language>'
           '</metadata><guide><reference type="toc" title="Sommaire" href="book.html#toc"/></guide></package>')
    ncx = ('<ncx><navMap><navPoint><navLabel><text>Chapitre premier</text></navLabel><content src="book.html#c1"/></navPoint>'
           '<navPoint><navLabel><text>Chapitre deux</text></navLabel><content src="book.html#c2"/></navPoint></navMap></ncx>')
    out = tmp_path / "book.epub"
    b.html_to_epub(mobi_folder(tmp_path, body, opf, ncx), out, "Repli")
    book = b.read_epub(out, 100)
    assert book.title == "Le Quai" and book.author == "Jeanne Exemple" and book.language == "fr"
    assert [c.title for c in book.chapters] == ["Chapitre premier", "Chapitre deux"]
    # the book's own contents page is not read aloud
    assert not any("Table des matières" in p for c in book.chapters for p in c.paragraphs)


def test_old_mobi_without_opf_or_ncx(tmp_path):
    body = "".join(f"<mbp:pagebreak/><h2>Partie {i}</h2><p>{SENTENCE * 15}</p>" for i in (1, 2, 3)) + "<mbp:pagebreak/>"
    out = tmp_path / "book.epub"
    b.html_to_epub(mobi_folder(tmp_path, body), out, "Titre de repli")
    book = b.read_epub(out, 100)
    assert (book.title, book.author, book.language) == ("Titre de repli", "", "en")
    # each page break starts a piece; with no table of contents each piece takes its heading; the empty last piece is dropped
    assert [c.title for c in book.chapters] == ["Partie 1", "Partie 2", "Partie 3"]


def test_old_mobi_drop_caps_and_cp1252(tmp_path):
    folder = tmp_path / "mobi7"
    folder.mkdir()
    html = ('<html><body><h2>Chapitre</h2><p><font size="7">L&nbsp;</font>orsque l’été vint, '
            + "il ne pleuvait plus. " * 30 + "</p></body></html>")
    (folder / "book.html").write_bytes(html.encode("cp1252"))          # old files are not always UTF-8
    out = tmp_path / "book.epub"
    b.html_to_epub(folder / "book.html", out, "Livre")
    text = b.read_epub(out, 100).chapters[0].paragraphs[0]
    # the large first letter is glued back to its word: "Lorsque", not "L orsque"
    assert text.startswith("Lorsque l’été vint"), text


def test_old_mobi_keeps_description_date_and_series(tmp_path):
    body = f"<h2>Un</h2><p>{SENTENCE * 15}</p>"
    opf = ('<package><metadata><dc:title>T</dc:title><dc:description>&lt;p&gt;Un été &amp;amp; un hiver.&lt;/p&gt;</dc:description>'
           '<dc:date>1957-04-01</dc:date><meta name="calibre:series" content="L&apos;&quot;Été&quot; &amp; co"/>'
           '<meta name="calibre:series_index" content="4.0"/></metadata></package>')
    out = tmp_path / "book.epub"
    b.html_to_epub(mobi_folder(tmp_path, body, opf), out, "T")
    book = b.read_epub(out, 100)
    assert (book.series, book.volume, book.summary, book.year) == ('L\'"Été" & co', "4", "Un été & un hiver.", "1957")


def test_old_mobi_cover_from_opf(tmp_path):
    body = f"<h2>Un</h2><p>{SENTENCE * 15}</p>"
    opf = ('<package><metadata><dc:title>T</dc:title><meta name="cover" content="img1"/></metadata>'
           '<manifest><item id="img1" media-type="image/jpeg" href="Images/image00001.jpeg"/></manifest></package>')
    html = mobi_folder(tmp_path, body, opf)
    (html.parent / "Images").mkdir()
    (html.parent / "Images/image00001.jpeg").write_bytes(JPEG)
    out = tmp_path / "book.epub"
    b.html_to_epub(html, out, "T")
    book = b.read_epub(out, 100)
    assert book.cover == JPEG and book.cover_ext == ".jpg"


# ---------------------------------------------------------------- Kindle files: a real tiny MOBI, and the dispatch
def make_mobi(path, html, title="Petit livre", author="Jeanne Exemple", encrypted=False):
    """A minimal MOBI 6 file (the old Kindle format), uncompressed, with an EXTH block for the author."""
    chunks = [html[i:i + 4096] for i in range(0, len(html), 4096)]
    mobi = bytearray(b"\xff" * 232)                   # unused indexes are 0xFFFFFFFF
    mobi[0:4] = b"MOBI"
    struct.pack_into(">IIIII", mobi, 4, 232, 2, 65001, 1234, 6)       # header length, book, UTF-8, id, version 6
    tb = title.encode()
    items = [(100, author.encode()), (503, tb)]
    exth_body = b"".join(struct.pack(">II", i, len(v) + 8) + v for i, v in items)
    exth = b"EXTH" + struct.pack(">II", 12 + len(exth_body), len(items)) + exth_body
    exth += b"\0" * (-len(exth) % 4)

    def at(offset, fmt, *values):                     # offsets counted from the start of record 0
        struct.pack_into(fmt, mobi, offset - 16, *values)
    at(0x50, ">I", len(chunks) + 1)                   # first record after the text
    at(0x54, ">II", 16 + 232 + len(exth), len(tb))    # full title
    at(0x5C, ">I", 9)
    at(0x60, ">II", 0, 0)
    at(0x68, ">I", 6)
    at(0x70, ">II", 0, 0)
    at(0x80, ">I", 0x40)                              # an EXTH block follows
    at(0xC0, ">HH", 1, len(chunks))
    at(0xF0, ">I", 0)                                 # no trailing bytes after each text record
    palmdoc = struct.pack(">HHIHHHH", 1, 0, len(html), len(chunks), 4096, 2 if encrypted else 0, 0)
    records = [palmdoc + bytes(mobi) + exth + tb + b"\0\0"] + chunks + [b"\xe9\x8e\r\n"]
    header = b"Petit_livre".ljust(32, b"\0") + bytes(28) + b"BOOKMOBI" + bytes(8) + struct.pack(">H", len(records))
    offset = len(header) + 8 * len(records) + 2
    table = b""
    for i, r in enumerate(records):
        table += struct.pack(">II", offset, 2 * i)
        offset += len(r)
    path.write_bytes(header + table + b"\0\0" + b"".join(records))
    return path


MOBI_HTML = ("<html><head><guide></guide></head><body>"
             + "".join(f"<mbp:pagebreak/><h2>Chapitre {c}</h2><p>{SENTENCE * 15}</p>" for c in (1, 2, 3))
             + "</body></html>").encode()


@pytest.fixture
def no_calibre(tmp_path, monkeypatch):
    """Calibre is never used, and KindleUnpack's temporary folders land in tmp_path."""
    monkeypatch.setenv("BOOK2AUDIO_NO_CALIBRE", "1")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    return scratch


def test_real_mobi_file_is_read(tmp_path, no_calibre):
    path = make_mobi(tmp_path / "petit.mobi", MOBI_HTML)
    book = b.open_book(path, 100)
    assert (book.title, book.author) == ("Petit livre", "Jeanne Exemple")
    assert [c.title for c in book.chapters] == ["Chapitre 1", "Chapitre 2", "Chapitre 3"]
    # the unpacked files are cleaned up
    assert list(no_calibre.iterdir()) == []


def test_mobi_title_with_ampersand(tmp_path, no_calibre):
    # KindleUnpack writes the metadata as XML, "&" escaped: it must not be escaped a second time
    path = make_mobi(tmp_path / "tj.mobi", MOBI_HTML, title="Tom & Jerry", author="Laurel & Hardy")
    book = b.open_book(path, 100)
    assert (book.title, book.author) == ("Tom & Jerry", "Laurel & Hardy")


def test_drm_mobi_says_so(tmp_path, no_calibre):
    path = make_mobi(tmp_path / "locked.azw3", MOBI_HTML, encrypted=True)
    with pytest.raises(SystemExit, match="locked.azw3 is DRM-protected"):
        b.open_book(path, 100)


def test_failed_kindle_unpack_leaves_no_temporary_folder(tmp_path, no_calibre):
    # mobi.extract makes its folder before it fails, and only returns its name on success
    for path in (make_mobi(tmp_path / "locked.azw3", MOBI_HTML, encrypted=True), tmp_path / "broken.mobi"):
        if not path.exists():
            path.write_bytes(b"BOOKMOBI" * 20)
        with pytest.raises(SystemExit):
            b.open_book(path, 100)
    assert list(no_calibre.iterdir()) == []


def test_garbage_kindle_file(tmp_path, no_calibre):
    path = tmp_path / "broken.mobi"
    path.write_bytes(b"\0" * 10)
    with pytest.raises(SystemExit, match="broken.mobi could not be opened .*Calibre may work"):
        b.open_book(path, 100)


def test_kindle_file_holding_a_pdf_or_an_epub(tmp_path, monkeypatch, no_calibre):
    import mobi
    unpacked = tmp_path / "unpacked"
    unpacked.mkdir()
    inner = chapters_epub(unpacked / "inner.epub")
    pdf = unpacked / "x.001.pdf"
    pdf.write_bytes(b"%PDF")
    monkeypatch.setattr(mobi, "extract", lambda p: (str(unpacked), str(inner)))
    book = b.open_book(tmp_path / "new.azw3", 500)   # a KF8 book unpacks straight to an EPUB
    assert [c.title for c in book.chapters] == ["Chapitre 1", "Chapitre 2", "Chapitre 3"]
    assert not unpacked.exists()                     # the unpacked folder is removed afterwards

    unpacked.mkdir()
    pdf.write_bytes(b"%PDF")
    monkeypatch.setattr(mobi, "extract", lambda p: (str(unpacked), str(pdf)))
    with pytest.raises(SystemExit, match="pages as images or a PDF"):
        b.open_book(tmp_path / "print.azw3", 500)


def test_to_epub_dispatch(tmp_path, monkeypatch):
    path = chapters_epub(tmp_path / "Book.EPUB")
    assert b.to_epub(path, tmp_path) == path         # an EPUB is used as is, whatever the case of its extension

    # with Calibre installed it does the conversion; when it fails, its DRM hint reaches the user
    bindir = tmp_path / "bin"
    bindir.mkdir()
    tool = bindir / "ebook-convert"
    tool.write_text("#!/bin/sh\necho 'This file is locked by DRM'\nexit 1\n")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("BOOK2AUDIO_NO_CALIBRE", raising=False)
    with pytest.raises(SystemExit, match="Calibre could not convert this file. The file is DRM-protected"):
        b.to_epub(tmp_path / "x.azw3", tmp_path)

    tool.write_text(f"#!/bin/sh\ncp '{path}' \"$2\"\n")             # a working Calibre: its EPUB is read
    out = b.to_epub(tmp_path / "x.azw3", tmp_path)
    assert out == tmp_path / "x.epub" and out.exists()


# ---------------------------------------------------------------- PDF
@pytest.mark.parametrize("title,author,expected_title,expected_author", [
    ("Microsoft Word - memoire_final.docx", "Unknown", "memoire final", ""),
    ("rapport.pdf", "admin", "memoire final", ""),
    ("", "Anonymous", "memoire final", ""),
    ("Untitled", "Jeanne Exemple", "memoire final", "Jeanne Exemple"),
    ("Le Vrai Titre", "Paul", "Le Vrai Titre", "Paul"),
])
def test_pdf_title_and_author_metadata(tmp_path, title, author, expected_title, expected_author):
    # word processors write the file name as the title: the file name the user gave is better
    path = tmp_path / "memoire_final.pdf"
    pdf_fixtures.make(str(path), outline=True, title=title, author=author)
    book = b.read_pdf(path, 500)
    assert (book.title, book.author) == (expected_title, expected_author)


def test_not_a_pdf(tmp_path):
    path = tmp_path / "fake.pdf"
    path.write_bytes(b"PK\x03\x04 a zip renamed to pdf")
    with pytest.raises(SystemExit, match="fake.pdf is not a readable PDF file"):
        b.open_book(path, 500)


def test_pdf_whose_first_page_is_text_has_no_cover(tmp_path):
    path = tmp_path / "plain.pdf"
    c = canvas.Canvas(str(path), pagesize=A5)
    for page in range(2):
        y = 550
        for _ in range(36):
            c.drawString(40, y, SENTENCE[:60])
            y -= 14
        c.showPage()
    c.save()
    book = b.read_pdf(path, 100)
    assert (book.cover, book.cover_ext) == (b"", "")


# ---------------------------------------------------------------- the command line
def test_cli_help(tmp_path):
    result = cli("--help", home=tmp_path)
    assert result.returncode == 0
    for option in ("--list", "--chapters", "--min-chars", "--format"):
        assert option in result.stdout


def test_cli_lists_epub_with_selection(tmp_path):
    path = chapters_epub(tmp_path / "book.epub", n=4)
    result = cli(path, "--list", "--chapters", "2-3", home=tmp_path)
    assert result.returncode == 0, result.stderr
    lines = [l for l in result.stdout.splitlines() if re.match(r"\s*[ -]\s*\d+\.", l)]
    assert len(lines) == 4
    # chosen chapters are marked with a space, the others with "-"
    assert [l.lstrip()[0] == "-" for l in lines] == [True, False, False, True]
    assert "Le Livre, Jeanne Exemple" in result.stdout and "[fr]" in result.stdout
    assert "Selected: 2 chapters" in result.stdout
    assert not (tmp_path / "Audiobooks").exists()    # --list writes nothing


@pytest.mark.parametrize("model", ["voxtral-4bit", "pocket"])
def test_cli_list_gives_the_listening_time_of_the_voice(tmp_path, model):
    path = chapters_epub(tmp_path / "book.epub", n=60)
    chars = [c.chars for c in b.open_book(path, 500).chapters]
    pace = b.chars_per_minute("fr", model)
    out = cli(path, "--list", "--model", model, home=tmp_path).stdout
    assert f"~{chars[0] / pace:4.0f} min" in out and f"about {sum(chars) / pace / 60:.1f} hours" in out, out
    assert f"{sum(chars) / pace / 60:.1f}" != f"{sum(chars) / 900 / 60:.1f}"         # long enough to tell them apart


def test_cli_lang_and_min_chars(tmp_path):
    path = chapters_epub(tmp_path / "book.epub", n=2)
    result = cli(path, "--list", "--lang", "EN-GB", "--min-chars", "100000", home=tmp_path)
    # every chapter is now too short: the user is told, no traceback
    assert result.returncode == 1 and "No readable text" in result.stderr and "Traceback" not in result.stderr
    result = cli(path, "--list", "--lang", "EN-GB", home=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "[en-gb]" in result.stdout                 # --lang wins over the book's "fr", lower-cased


def test_cli_lists_old_mobi(tmp_path):
    path = make_mobi(tmp_path / "petit.mobi", MOBI_HTML)
    result = cli(path, "--list", home=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "Petit livre, Jeanne Exemple" in result.stdout and "Chapitre 3" in result.stdout


@pytest.mark.parametrize("name", ["missing.epub", "missing.pdf"])
def test_cli_missing_file(tmp_path, name):
    result = cli(tmp_path / name, "--list", home=tmp_path)
    assert result.returncode == 1
    assert f"File not found: {tmp_path / name}" in result.stderr and "Traceback" not in result.stderr


def test_cli_broken_files_fail_cleanly(tmp_path):
    for name, data in (("bad.epub", b"nope"), ("bad.pdf", b"nope"), ("bad.mobi", b"nope"), ("notes.txt", b"Some notes.")):
        (tmp_path / name).write_bytes(data)
        result = cli(tmp_path / name, "--list", home=tmp_path)
        assert result.returncode == 1, name
        assert "Traceback" not in result.stderr and name in result.stderr, (name, result.stderr)


def test_cli_unsupported_extension_names_the_supported_formats(tmp_path):
    (tmp_path / "notes.docx").write_bytes(b"PK\x03\x04 a Word file")
    result = cli(tmp_path / "notes.docx", "--list", home=tmp_path)
    assert result.returncode == 1
    assert "PDF" in result.stderr and "unpack_from" not in result.stderr, result.stderr


def test_cli_bad_chapter_selection_is_explained(tmp_path):
    path = chapters_epub(tmp_path / "book.epub")
    result = cli(path, "--list", "--chapters", "abc", home=tmp_path)
    assert "Traceback" not in result.stderr, result.stderr


def test_cli_selection_out_of_range_is_explained(tmp_path):
    path = chapters_epub(tmp_path / "book.epub")
    result = cli(path, "--preview", "--chapters", "9", "-o", tmp_path / "out", home=tmp_path)
    assert "Traceback" not in result.stderr, result.stderr


@pytest.mark.parametrize("spec,expected", [
    (None, [1, 2, 3, 4, 5]), ("", [1, 2, 3, 4, 5]), ("2", [2]), ("1-3,5", [1, 2, 3, 5]),
    (" 4 , 2-3 ", [2, 3, 4]), ("3,3,1-3", [1, 2, 3]), ("0,6,9", []), ("4-9", [4, 5]),
])
def test_parse_selection(spec, expected):
    assert b.parse_selection(spec, 5) == expected
