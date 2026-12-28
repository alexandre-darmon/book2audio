#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "mlx-audio; sys_platform == 'darwin' and platform_machine == 'arm64'",
#   "misaki[en]; sys_platform == 'darwin' and platform_machine == 'arm64'",
#   "mistral-common[audio]; sys_platform == 'darwin' and platform_machine == 'arm64'",   # needed by Voxtral
#   "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl ; sys_platform == 'darwin' and platform_machine == 'arm64'",   # Kokoro's English needs it, and cannot fetch it by itself
#   "mobi",                    # reads Kindle files (AZW3, MOBI) without Calibre
#   "pypdfium2>=5",            # reads PDF files: text, where it sits on the page, bookmarks
#   "beautifulsoup4",
#   "imageio-ffmpeg",          # brings its own ffmpeg, so nothing else has to be installed
#   "soundfile",
#   "numpy",
# ]
# ///
"""book2audio: turn an ebook (EPUB, AZW3, MOBI or PDF without DRM) into one audio
file per chapter, using a local text-to-speech model on Apple Silicon.

    uv run book2audio.py book.epub --list        # see the chapters
    uv run book2audio.py book.epub --preview     # ~1 minute sample
    uv run book2audio.py book.epub               # whole book
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import functools
import hashlib
import json
import math
import os
import posixpath
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import webbrowser
import xml.etree.ElementTree as ET
import zipfile
from contextlib import contextmanager
from html import escape, unescape
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

DEFAULT_MODEL = "mlx-community/Kokoro-82M-bf16"

# Kokoro: language -> (lang_code, default voice)
KOKORO = {
    "en": ("a", "af_heart"),
    "en-gb": ("b", "bf_emma"),
    "fr": ("f", "ff_siwis"),
    "es": ("e", "ef_dora"),
    "it": ("i", "if_sara"),
    "pt": ("p", "pf_dora"),
    "hi": ("h", "hf_alpha"),
    "ja": ("j", "jf_alpha"),
    "zh": ("z", "zf_xiaobei"),
}
MODEL_ALIASES = {
    "kokoro": DEFAULT_MODEL,                                   # small and fast, best in English
    "voxtral": "mlx-community/Voxtral-4B-TTS-2603-mlx-bf16",   # 8 GB, natural in French, non-commercial licence
    "voxtral-4bit": "mlx-community/Voxtral-4B-TTS-2603-mlx-4bit",   # 2.5 GB, same voices, about 2.5x faster: default for French
    "clone": "mlx-community/chatterbox-fp16",                  # reads with a voice recorded by the user (Chatterbox, MIT)
}
VOXTRAL = {"fr": "fr_female", "en": "casual_female", "es": "es_female", "de": "de_female",
           "it": "it_female", "pt": "pt_female", "nl": "nl_female", "ar": "ar_male", "hi": "hi_female"}
# Other models (Qwen3-TTS...) take the language as a plain name.
LANG_NAMES = {
    "en": "English", "fr": "French", "es": "Spanish", "it": "Italian",
    "pt": "Portuguese", "de": "German", "ja": "Japanese", "zh": "Chinese",
    "ko": "Korean", "ru": "Russian", "nl": "Dutch", "hi": "Hindi", "ar": "Arabic",
}

ICLOUD = Path.home() / "Library/Mobile Documents/com~apple~CloudDocs"

PAUSE_SENTENCE = 0.15   # seconds of silence between chunks of one paragraph
PAUSE_PARAGRAPH = 0.55  # between paragraphs
PAUSE_TITLE = 1.0       # after the chapter title
PAUSE_SCENE = 1.4       # at a scene break ("* * *")
PAUSE_CHAPTER = 2.5     # at the end of a chapter, before the next title
MAX_CHARS = 350         # max characters sent to the model at once


# --------------------------------------------------------------------------
# 1. Read the book
# --------------------------------------------------------------------------
@dataclass
class Chapter:
    title: str
    paragraphs: list[str] = field(default_factory=list)
    named: bool = True          # False for a title made up here ("Section 3", "Pages 12–45"): it is not read aloud

    @property
    def chars(self) -> int:
        return sum(len(p) for p in self.paragraphs)


@dataclass
class Book:
    title: str
    author: str
    language: str
    chapters: list[Chapter]
    cover: bytes = b""          # the cover image found inside the ebook, if any
    cover_ext: str = ""
    key: str = ""               # a hash of the book file: tells apart two books with the same title
    series: str = ""            # from the ebook, written into the .m4b tags
    volume: str = ""            # its number in the series: "2", or "1.5"
    summary: str = ""
    year: str = ""


BLOCKS = ["p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote",
          "section", "article", "tr", "dt", "dd", "figcaption", "pre"]


def _clean(text: str) -> str:
    text = text.replace("­", "")              # soft hyphens
    text = re.sub(r"[​‌‍﻿]", "", text)
    return re.sub(r"\s+", " ", text).strip()


# A page number of the printed book on a line of its own: "12", "[12]", "- 12 -", "p. 12". Not "12.": that numbers a list.
_PAGE_NUMBER = re.compile(r"[\[(\-–—\s]*(?:p(?:age|g)?\.?\s*)?(\d{1,4})[\])\-–—\s]*", re.I)
# The same inside a marked element, where it may be roman, as front matter pages are: "[Pg vii]".
_PAGE_MARK = re.compile(r"[\[(\-–—\s]*(?:p(?:age|g)?\.?\s*)?(?:\d{1,4}|[ivxlcdm]{1,7})[\])\-–—.\s]*", re.I)


def _is_page_marker(tag) -> bool:
    """<span epub:type="pagebreak" title="12">12</span>, <span class="pagenum">[12]</span>, <a id="page_12">12</a>...
    A heading is never one, nor a class that only asks for a new page ("page-break")."""
    if tag.name in ("h1", "h2", "h3", "h4", "h5", "h6"):
        return False
    kind = f"{tag.get('epub:type') or ''} {tag.get('role') or ''}".lower()
    names = [*(tag.get("class") or []), tag.get("id") or ""]
    if "pagebreak" not in kind and not any(re.search(r"page.?(?:num|number|no\b|marker)|^(?:page|pg)[_-]?[\divxlcdm]+$", n, re.I) for n in names):
        return False
    if "pagebreak" not in kind and tag.name not in ("span", "a") and not any(re.search(r"page.?(?:num|number|no\b|marker)", n, re.I) for n in names):
        return False                                 # <p id="page_12">II</p>: the page starts on a real line
    text = tag.get_text().strip()                    # a block holding the whole page is not a marker: only its number is
    return not text or bool(_PAGE_MARK.fullmatch(text))


def _drop_page_numbers(chapters: list["Chapter"]) -> None:
    """Page numbers left as paragraphs of their own, as converted books often have them.

    They are told apart from the author's own numbers (sections, years, numbered poems)
    by two things: they run up one page at a time, a page of text apart, and the page
    often ends in the middle of a sentence, which the author's numbers never do."""
    found = []                                       # (chapter, paragraph, value, characters read before it, cuts a sentence)
    read = 0
    for ci, c in enumerate(chapters):
        for pi, p in enumerate(c.paragraphs):
            if m := _PAGE_NUMBER.fullmatch(p):
                before = c.paragraphs[pi - 1] if pi else ""
                after = c.paragraphs[pi + 1] if pi + 1 < len(c.paragraphs) else ""
                # the sentence goes on after the number: "il marchait" 12 "le long du fleuve", "trans-" 12 "port"
                # (a poem without punctuation ends a line without a stop too, but the next one starts with a capital)
                cut = bool(before) and (after[:1].islower() or bool(re.search(r"[,\-–]\s*$", before)))
                found.append((ci, pi, int(m.group(1)), read, cut))
            read += len(p)
    drop: set[tuple[int, int]] = set()
    join: set[tuple[int, int]] = set()               # a number between two halves of one sentence
    for _ in range(100):                             # chain after chain: a book may start its pages again, or skip some
        best: dict[int, tuple[int, int]] = {}        # value -> (length of the chain ending there, its index in found)
        links: list[int] = []
        for i, (_, _, v, _, _) in enumerate(found):  # each number 1 to 6 more than the one before (plates, blank pages)
            before = max((best[v - d] for d in range(1, 7) if v - d in best), default=(0, -1))
            links.append(before[1])
            if before[0] + 1 >= best.get(v, (0, -1))[0]:
                best[v] = (before[0] + 1, i)
        length, i = max(best.values(), default=(0, -1))
        if length < 3:
            break
        chain = []
        while i >= 0:
            chain.append(found[i])
            i = links[i]
        chain.reverse()
        per_page = sorted((b[3] - a[3]) / (b[2] - a[2]) for a, b in zip(chain, chain[1:]))
        if 300 <= per_page[len(per_page) // 2] <= 6000 and sum(c[4] for c in chain) >= 0.3 * len(chain):
            drop |= {(ci, pi) for ci, pi, *_ in chain}
            join |= {(ci, pi) for ci, pi, _, _, cut in chain if cut}
        taken = {id(c) for c in chain}
        found = [f for f in found if id(f) not in taken]
    for ci, c in enumerate(chapters):
        kept: list[str] = []
        glue = False
        for pi, p in enumerate(c.paragraphs):
            if (ci, pi) in drop:
                glue = (ci, pi) in join and bool(kept)
                continue
            if glue:
                word = re.match(r"[^\W\d_]+", p)
                if re.search(r"[^\W\d_]-$", kept[-1]) and word and p[:1].islower():   # "trans-" "port", but "dit-" "elle"
                    kept[-1] = kept[-1] + p if word.group().lower() in KEEP_HYPHEN else kept[-1][:-1] + p
                else:
                    kept[-1] = kept[-1] + " " + p
            else:
                kept.append(p)
            glue = False
        c.paragraphs = kept


_NOTE_KIND = re.compile(r"\b(?:doc-)?(?:footnotes?|endnotes?|rearnotes?)\b", re.I)
_NOTE_NAME = re.compile(r"note|fn\d|ftn|foot|_fn|^fn", re.I)
_NOTE_CALL = re.compile(r"[\[(]?(?:\d{1,3}|[*†‡§]{1,3}|[a-z])[\])]?\.?|\[[A-Z]\]")
_NOTE_START = re.compile(r"\s*[\[(]?(?:\d{1,3}|[*†‡§]{1,3}|[a-zA-Z])[\]).]?\s")
_LEAVES = ("p", "li", "dd", "dt", "aside", "div", "section", "blockquote")
_HEADINGS = ("h1", "h2", "h3", "h4", "h5", "h6")


def _leaf(block) -> bool:
    """A block small enough to be one note: never a wrapper holding a chapter, a heading or many paragraphs."""
    return block is not None and block.name in _LEAVES and not block.find(_HEADINGS) \
        and len(block.find_all(BLOCKS)) <= 2 and len(block.get_text()) < 3000


def _starts(a, block) -> bool:
    """The link is the first thing in its block, empty anchors aside: "<p><a href=...>1</a>. Voir..."."""
    for x in block.descendants:
        if x is a:
            return True
        if isinstance(x, str) and x.strip():
            return False
    return False


def _note_of(body, anchor: str):
    """The block holding the note an anchor names, or None if no small block holds only it."""
    tag = body.find(id=anchor) or body.find(attrs={"name": anchor})
    if tag is None:
        return None
    if tag.name not in _LEAVES and not tag.get_text().strip():  # <a id="n1"/>: the note is the block it opens, or the next one
        parent = tag.find_parent(_LEAVES)
        if parent is not None and _leaf(parent) and _starts(tag, parent) and parent.get_text().strip():
            return parent
        nxt = tag.find_next_sibling(True)
        return nxt if nxt is not None and _leaf(nxt) else None
    block = tag if tag.name in _LEAVES else tag.find_parent(_LEAVES)
    return block if _leaf(block) else None


def _drop_notes(body) -> None:
    """Footnotes are not read: neither the call in the text ("partit1") nor the note itself.

    A link is a note call when the book says so (epub:type="noteref", a class or an anchor
    named after notes), or when it is a number glued to a word ("partit1"). Its target is
    left out only when it is a small block that is clearly the note: it links back to the
    call, starts with the same number, or the book marks it as a note."""
    has_calls = any(sup.find("a", href=True) for sup in body.find_all("sup"))
    calls, notes, call_ids = [], [], set()
    for a in body.find_all("a"):
        text = a.get_text().strip()
        if not _NOTE_CALL.fullmatch(text) or a.find_parent(_HEADINGS):
            continue                                 # a number in a heading links to the contents: it is the chapter's number
        block = a.find_parent(BLOCKS)
        if block is not None and _starts(a, block):
            continue                                 # the back-link at the start of a note, not a call
        kind = f"{a.get('epub:type') or ''} {a.get('role') or ''}".lower()
        names = " ".join([*(a.get("class") or []), a.get("id") or ""])
        href = a.get("href") or ""
        target = unquote(href.partition("#")[2])
        sure = "noteref" in kind or bool(_NOTE_NAME.search(names)) or bool(target and _NOTE_NAME.search(target))
        before = a.find_previous(string=True)        # the word before it, even across <span> or <i>
        glued = bool(before) and before.find_parent(BLOCKS) is block and re.search(r"[^\W\d_][»”’)]?$", before) is not None
        mark = text.strip("[]().")
        if not sure and not (glued and mark.isdigit() and "#" in href):
            continue                                 # "règle n°12", "chap.3": a number after a sign is not glued to a word
        calls.append(a)
        call_ids |= {a.get("id"), a.get("name")} - {None}
        if href.startswith("#") and target:
            notes.append((target, mark, sure))
    doomed = []
    for target, mark, sure in notes:
        note = _note_of(body, target)
        if note is None or any(c in note.descendants or c is note for c in calls):
            continue
        links_back = any((x.get("href") or "").partition("#")[2] in call_ids for x in note.find_all("a"))
        same_number = re.match(rf"\s*[\[(]?{re.escape(mark)}[\]).]?\s", note.get_text() + " ")
        if links_back or same_number or sure and (note.name in ("li", "aside", "dd") or _NOTE_START.match(note.get_text() + " ")):
            doomed.append(note)
    for a in body.find_all("a", href=re.compile("#")):   # a note in a file of notes: "<a href="c1.xhtml#r1">1</a>. Voir..."
        block = a.find_parent(_LEAVES)
        if block is not None and _NOTE_CALL.fullmatch(a.get_text().strip()) and not a.find_parent(_HEADINGS) \
                and _leaf(block) and _starts(a, block) and len(block.get_text().strip()) > len(a.get_text().strip()) + 1:
            doomed.append(block)
    for a in calls:
        wrapper = a.parent
        a.decompose()
        if wrapper is not None and wrapper.name in ("span", "sup", "small") and not wrapper.get_text().strip():
            wrapper.decompose()
    for tag in doomed:
        if not tag.decomposed:
            tag.decompose()
    for tag in body.find_all(True):                  # notes the book marks as notes
        if tag.decomposed or tag.name in ("body", "html"):
            continue
        kind = f"{tag.get('epub:type') or ''} {tag.get('role') or ''}"
        if (_NOTE_KIND.search(kind) or tag.name == "aside" and re.search(r"\bnote\b", kind)) and not tag.find(_HEADINGS[:3]):
            tag.decompose()
    for tag in body.find_all(["div", "section", "aside", "ol", "ul", "dl"]):   # <div class="footnotes"> under a text with calls
        if not tag.decomposed and (calls or has_calls) and not tag.find(_HEADINGS) and _NOTE_START.match(tag.get_text() + " ") \
                and any(re.fullmatch(r"(?:foot|end)-?notes?|notes|fn|ftn|footnotes?-?(?:area|section|block)", c, re.I) for c in tag.get("class") or []):
            tag.decompose()
    for tag in body.find_all(["div", "section", "ol", "ul", "dl", "aside"]):   # a block of notes left empty
        if not tag.decomposed and not tag.get_text().strip() and not tag.find(["img", "svg", "image"]) \
                and re.search(r"note|fn|foot", " ".join(tag.get("class") or []), re.I):
            tag.decompose()


SPLIT = "\x00"                  # marks where a chapter starts inside a file: "\x00" + its number + "\x00"
SCENE_BREAK = "* * *"


def _html_to_paragraphs(html: bytes, anchors: list[str] = ()) -> tuple[str | None, list[str]]:
    """Return (first heading, paragraphs) of one XHTML document.

    anchors are the ids where the table of contents starts a chapter inside this file:
    a paragraph SPLIT + i + SPLIT is put where the i-th one starts."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html.replace(b"\x00", b""), "html.parser")
    body = soup.body or soup
    for i, anchor in enumerate(anchors):
        mark = f"\n\n{SPLIT}{i}{SPLIT}\n\n"
        if anchor in (body.get("id"), body.get("name")) or soup.html is not None and anchor == soup.html.get("id"):
            body.insert(0, mark)                     # <body id="ch2">: the chapter is the whole file
            continue
        tag = body.find(id=anchor) or body.find(attrs={"name": anchor})
        if tag is not None:                          # right where the anchor is: <a id="c2"/> in a wrapper, at the end of a paragraph...
            tag.insert_before(mark)
    # An empty paragraph left as a blank line, found before page numbers are taken out:
    # <p><a id="page_12"/></p> is a page, not a blank line.
    blank = [p for p in body.find_all("p") if not p.get_text().strip()
             and all(t.name == "br" or t.name == "span" and not t.get("id") for t in p.find_all(True))]
    # Things nobody wants read aloud: code, footnote markers, menus, tables.
    for tag in body.find_all(["script", "style", "nav", "table", "svg", "head"]):
        tag.decompose()
    for tag in body.find_all(_is_page_marker):        # the printed book's page numbers
        tag.decompose()
    _drop_notes(body)
    for tag in body.find_all("sup"):
        mark = tag.get_text().strip()
        before = tag.find_previous(string=True)
        if mark in ("2", "3") and not tag.find("a") and before and re.search(r"\d\s?[kcm]?m$", before):
            tag.replace_with("²" if mark == "2" else "³")    # 20 m<sup>2</sup>
            continue
        if tag.find("a") or not mark or re.fullmatch(r"[\d*†‡\[\]().,\s]+", mark):
            tag.decompose()                          # a footnote mark
        else:
            tag.unwrap()                             # part of a word: XIX<sup>e</sup>, 1<sup>er</sup>, M<sup>me</sup>
    # A scene break: a rule, or an empty paragraph left as a blank line. Some books put an empty
    # paragraph between all their paragraphs: those are only spacing, not breaks.
    for hr in body.find_all("hr"):
        hr.replace_with(f"\n\n{SCENE_BREAK}\n\n")
    spacers = [p for p in blank if not p.decomposed]
    if spacers and 4 * len(spacers) <= sum(1 for p in body.find_all("p") if p.get_text().strip()):
        for p in spacers:
            p.replace_with(f"\n\n{SCENE_BREAK}\n\n")
    for heading in body.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]):
        for br in heading.find_all("br"):            # "Chapitre 1<br/>Le départ": two lines of the title
            br.replace_with("\n\n")
    heading = body.find(["h1", "h2", "h3"])
    heading_text = _title_lines(re.split(r"\n\s*\n", re.sub(f"{SPLIT}\\d+{SPLIT}", "", _heading_words(heading)))) if heading else None
    # A heading that is only a number, below a chapter's full title ("1", "2"... between the scenes
    # of "Chapitre 3. Le départ"), marks a new scene: a pause, not "Un", "Deux" read aloud. Under a
    # bare "Chapitre" or "Livre I", or at the title's own level, the number is the chapter's: it stays.
    level = int(heading.name[1]) if heading else 0
    lines = [l for l in re.split(r"\n\s*\n", _heading_words(heading)) if re.search(r"\w", l)] if heading else []
    bare = len(lines) < 2 and (not lines or _label_line(lines[0].strip()) or re.match(rf"\s*(?:{_PARTS})\b", lines[0], re.I))
    if heading is not None and not bare:
        for tag in heading.find_all_next(["h1", "h2", "h3", "h4", "h5", "h6"]):
            if int(tag.name[1]) > level and re.fullmatch(r"\s*\d{1,3}\s*\.?\s*", tag.get_text()) \
                    and not tag.find(attrs={"id": lambda v: v in anchors}) and tag.get("id") not in anchors:
                tag.replace_with(f"\n\n{SCENE_BREAK}\n\n")
    for br in body.find_all("br"):
        br.replace_with("\n")
    for tag in body.find_all(BLOCKS):
        tag.insert_before("\n\n")
        tag.append("\n\n")
    paragraphs = [_clean(p) for p in re.split(r"\n\s*\n", body.get_text())]
    return heading_text or None, [p for p in paragraphs if p]


def _heading_words(heading) -> str:
    """A heading's text. Pieces set apart by the book's styling are kept apart ("1" "Le départ"),
    except a drop cap: "<span>L</span><span>e</span> départ" is "Le départ"."""
    out = ""
    for piece in heading.find_all(string=True):
        if out[-1:].isupper() and (len(out) == 1 or not out[-2].isalnum()) and piece[:1].islower():
            out += piece                             # the big first letter, then the rest of its word
        else:
            out += " " + piece if out and not out[-1:].isspace() and not piece[:1].isspace() else piece
    return out


def _title_lines(lines: list[str]) -> str:
    """The lines of a title as one: "Chapitre 1", "Le départ" -> "Chapitre 1. Le départ"."""
    out = ""
    for line in (_clean(l) for l in lines):
        if re.search(r"\w", line):
            out = f"{out}{'' if not out or re.search(r'[.:;!?…—–-]$', out) else '.'} {line}".strip()
    return out


def _words(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def _label_line(line: str) -> bool:
    """A line that numbers a chapter: "Chapitre 2", "II", "PREMIÈRE PARTIE", "1."."""
    return len(line) <= 40 and not re.search(r"[!?…»”]$", line) and (
        bool(re.search(r"\d", line)) or roman(line.strip(" .")) is not None
        or bool(re.search(rf"\b(?:{_PARTS})\b", line, re.I)) or line.isupper())


_OPENERS = r"prologue|épilogue|epilogue|interlude|prélude|prelude|préface|preface|postface|introduction|avant-propos|foreword|afterword"


def _strip_title(title: str, paragraphs: list[str]) -> tuple[str, list[str]]:
    """The chapter's own heading at the start of its text is not read again after its title.

    The table of contents and the heading often differ a little: "Chapitre 1 : Le départ" and
    "CHAPITRE 1" then "Le départ", or only "Le départ" in the contents. When the heading says
    more than the contents ("Chapitre 2" above "La fuite"), the heading becomes the title.
    An epigraph above the heading stays in the text, and a line of dialogue is never taken
    for the heading: "— Maman !" in a chapter called "Maman"."""
    wanted = _words(title)
    if not wanted:
        return title, paragraphs
    lines = []
    for p in paragraphs[:4]:
        if len(p) > 150:
            break
        lines.append(p)
    end = title.strip()[-1:]

    def heading_like(line: str) -> bool:
        return not re.match(r"\s*[—–\-«“\"]", line) and (not re.search(r"[!?…»”]$", line) or line.strip()[-1:] == end)
    for j in range(len(lines)):
        for k in (1, 2, 3):
            part = lines[j:j + k]
            if len(part) < k or not all(heading_like(l) for l in part):
                break
            if _words(" ".join(part)) == wanted:
                before = lines[:j]
                if before and all(_label_line(l) for l in before):
                    return _title_lines([*before, title]), paragraphs[j + k:]
                if not before or all(re.match(r"\s*[«“\"]", l) or not re.search(r"[.!?…]$", l) for l in before) \
                        and any(re.match(r"\s*[«“\"]", l) for l in before):
                    first_line, last_line = part[0].strip(), part[-1].strip(" .")
                    if k > 1 and not re.search(r"[.:;!?—–]", title) and roman(last_line) is None and not last_line.isdigit() \
                            and (re.fullmatch(_OPENERS, first_line, re.I) or re.match(rf"(?:{_PARTS})\b", first_line, re.I)
                                 or re.search(r"\d", first_line) or roman(first_line.strip(" .")) is not None):
                        title = _title_lines(part)   # "Prologue Le maître..." in the contents: the heading's lines are clearer
                    return title, paragraphs[:j] + paragraphs[j + k:]   # an epigraph above the heading stays
                return title, paragraphs
    if lines and re.fullmatch(r"[\dIVXLC]{1,6}\.?", lines[0].strip()) and _words(lines[0]) in wanted.split():
        return title, paragraphs[1:]                 # "1" above the text of "Chapitre 1"
    if lines and _label_line(title) and re.match(rf"\s*(?:(?:{_PARTS})\b|\d)", lines[0], re.I) and len(lines[0]) <= 60 and heading_like(lines[0]) and not re.search(r"[.!?…]$", lines[0]) \
            and _words(lines[0]).startswith(wanted + " "):
        return lines[0], paragraphs[1:]              # "Chapitre 2 Le retour" for "Chapitre 2": the heading says more
    said, cut = "", 0
    for k, line in enumerate(lines, 1):              # "Chapitre 1" for "Chapitre 1 : Le départ": a part of the title
        said = f"{said} {_words(line)}".strip()
        if not (_label_line(line) and heading_like(line) and wanted.startswith(said + " ")):
            break
        cut = k
    return title, paragraphs[cut:]


def _toc_labels(z: zipfile.ZipFile, manifest: list[dict], base: str) -> dict[str, list[tuple[str, str]]]:
    """Map 'path of a file inside the epub' -> [(anchor, chapter title from the table of contents)], in order.
    The anchor is "" for a link to the file itself: converted books often hold several chapters per file."""
    from bs4 import BeautifulSoup

    labels: dict[str, list[tuple[str, str]]] = {}

    def add(toc_path: str, href: str, label: str) -> None:
        href, _, anchor = href.partition("#")
        href, label = unquote(href), _clean(label)
        if not href or not label:
            return
        path = posixpath.normpath(posixpath.join(posixpath.dirname(toc_path), href))
        entries = labels.setdefault(path, [])
        anchor = unquote(anchor)
        if all(a != anchor and _words(l) != _words(label) for a, l in entries):   # the file and its first anchor, named alike
            entries.append((anchor, label))

    for item in manifest:  # EPUB 3 navigation document
        if "nav" in (item.get("properties") or "").split():
            path = posixpath.normpath(posixpath.join(base, unquote(item["href"])))
            try:
                soup = BeautifulSoup(z.read(path), "html.parser")
            except KeyError:
                continue
            navs = soup.find_all("nav")
            nav = next((n for n in navs if "toc" in (n.get("epub:type") or "")), navs[0] if navs else None)
            for a in (nav.find_all("a") if nav else []):
                add(path, a.get("href") or "", a.get_text(" "))
    if labels:
        return labels
    for item in manifest:  # EPUB 2 NCX
        if item.get("media-type") == "application/x-dtbncx+xml":
            path = posixpath.normpath(posixpath.join(base, unquote(item["href"])))
            try:
                ncx = ET.fromstring(z.read(path))
            except (KeyError, ET.ParseError):
                continue
            for point in ncx.findall(".//{*}navPoint"):
                text = point.find("{*}navLabel/{*}text")
                content = point.find("{*}content")
                if text is not None and content is not None:
                    add(path, content.get("src") or "", text.text or "")
    return labels


def _volume(text: str) -> str:
    """A series index as players show it: "2.0" is "2"; nonsense or a placeholder gives ""."""
    try:
        v = float(text.strip().replace(",", "."))
    except (ValueError, AttributeError):
        return ""
    if not math.isfinite(v) or v <= 0 or v > 9999:
        return ""
    return str(int(v)) if v == int(v) else f"{v:g}"


def _year(dates: list[tuple[str, str]]) -> str:
    """The year the book came out. A modification or creation date is the file's, not the book's;
    Calibre writes 0101-01-01 when it does not know, which no pattern below matches."""
    order = [t for e, t in dates if e == "publication"] + [t for e, t in dates if not e]
    for text in order:
        found = re.search(r"\b(1[5-9]\d\d|20\d\d)\b", text)
        if found and int(found.group(1)) <= time.localtime().tm_year + 1:
            return found.group(1)
    return ""


def _summary(text: str) -> str:
    """Calibre keeps the description as HTML, sometimes pages long: plain text, cut at about 4000 characters."""
    text = re.sub(r"</?(?:p|div|br|li|h\d|tr|td)\b[^>]*>", " ", text, flags=re.I)   # blocks part words; <b> or <i> do not
    text = _clean(unescape(re.sub(r"<[^>]+>", "", text)))
    return _cut(text, 4000) if len(text) > 4000 else text


def _cut(text: str, size: int) -> str:
    """At most size characters and "…", cut at a word when there is one."""
    at = text.rfind(" ", 0, size)
    return text[:at if at > 0 else size].rstrip(" ,;:") + "…"


def book_metadata(opf: ET.Element | None, raw: str) -> dict[str, str]:
    """Series, volume, summary and year from an ebook's OPF. raw is the same OPF as text, for what
    KindleUnpack leaves inside an XML comment. A missing field is ""; never raises."""
    empty = {"series": "", "volume": "", "summary": "", "year": ""}
    if opf is None:
        return empty
    try:
        metas = opf.findall(".//{*}metadata/{*}meta")
        named = {m.get("name"): m.get("content") or "" for m in metas if m.get("name")}
        series, volume = named.get("calibre:series", ""), named.get("calibre:series_index", "")
        if not series.strip():                       # EPUB 3: a collection, refined as a series
            refines = lambda i, p: next(((m.text or "").strip() for m in metas
                                         if m.get("refines") == "#" + i and m.get("property") == p), "")
            for m in metas:
                if m.get("property") == "belongs-to-collection" and (m.text or "").strip() \
                        and refines(m.get("id", ""), "collection-type") in ("", "series"):
                    series, volume = m.text, refines(m.get("id", ""), "group-position")
                    break
        if not series.strip():                       # Calibre's data that KindleUnpack keeps in a comment
            found = lambda n: re.search(rf'<meta\b(?=[^>]*\bname="{n}")[^>]*\bcontent="([^"]*)"', raw)
            series = unescape(found("calibre:series").group(1)) if found("calibre:series") else ""
            volume = unescape(found("calibre:series_index").group(1)) if found("calibre:series_index") else ""
        series = _clean(series)
        description = opf.find(".//{*}metadata/{*}description")
        dates = [(d.get("{http://www.idpf.org/2007/opf}event") or d.get("event") or "", d.text or "")
                 for d in opf.findall(".//{*}metadata/{*}date")]
        return {"series": series, "volume": _volume(volume) if series else "",   # Calibre gives every book index 1.0
                "summary": _summary(description.text or "") if description is not None else "", "year": _year(dates)}
    except (ValueError, AttributeError, TypeError):
        return empty


def read_epub(path: Path, min_chars: int = 500) -> Book:
    with zipfile.ZipFile(path) as z:
        if "META-INF/encryption.xml" in z.namelist() and b"EncryptedData" in z.read("META-INF/encryption.xml"):
            print("Warning: this EPUB contains encrypted parts (DRM?). Text may be unreadable.", file=sys.stderr)
        container = ET.fromstring(z.read("META-INF/container.xml"))
        opf_path = container.find(".//{*}rootfile").get("full-path")
        raw_opf = z.read(opf_path)
        opf = ET.fromstring(raw_opf)
        base = posixpath.dirname(opf_path)

        def meta(name: str, default: str) -> str:
            el = opf.find(f".//{{*}}metadata/{{*}}{name}")
            return _clean(el.text) if el is not None and el.text else default

        manifest = [dict(i.attrib) for i in opf.findall(".//{*}manifest/{*}item")]
        by_id = {i["id"]: i for i in manifest if "id" in i}

        # The cover is already in the book: no need to look for it anywhere else.
        cover, cover_ext = b"", ""
        named = opf.find(".//{*}metadata/{*}meta[@name='cover']")
        images = [i for i in manifest if i.get("media-type", "") in ("image/jpeg", "image/png")]
        pick = next((i for i in images if "cover-image" in (i.get("properties") or "").split()), None) \
            or next((i for i in images if named is not None and i.get("id") == named.get("content")), None) \
            or next((i for i in images if "cover" in (i.get("id", "") + i.get("href", "")).lower()), None)
        if pick and pick.get("media-type") in ("image/jpeg", "image/png"):
            try:
                cover = z.read(posixpath.normpath(posixpath.join(base, unquote(pick["href"]))))
                cover_ext = ".png" if pick["media-type"] == "image/png" else ".jpg"
            except KeyError:
                cover = b""
        labels = _toc_labels(z, manifest, base)

        parsed = []                                  # each file of the book, in reading order
        for ref in opf.findall(".//{*}spine/{*}itemref"):
            item = by_id.get(ref.get("idref"))
            if not item or "html" not in item.get("media-type", ""):
                continue
            if "nav" in (item.get("properties") or "").split():
                continue
            doc = posixpath.normpath(posixpath.join(base, unquote(item["href"])))
            entries = labels.get(doc, [])
            inside = [(a, label) for a, label in entries if a]
            try:
                heading, paragraphs = _html_to_paragraphs(z.read(doc), [a for a, _ in inside])
            except KeyError:
                continue
            parsed.append((entries, inside, heading, paragraphs))
        # A table of contents that lists only a few of the chapters ("Prologue" alone, and the book
        # has forty files that each open on their own heading): those headings are the chapters.
        def chapter_heading(heading: str | None) -> bool:
            return bool(heading) and not re.fullmatch(r"\s*(?:\d{1,3}|[IVXL]{1,6})\s*\.?\s*", heading)

        headed = sum(1 for entries, _, heading, _ in parsed if chapter_heading(heading) and not entries)
        sparse = bool(labels) and sum(1 for entries, *_ in parsed if entries) <= 2 and headed >= 3

        chapters: list[Chapter] = []
        carried = ""                                 # a title with no text of its own ("Première partie"), said with the next one
        for entries, inside, heading, paragraphs in parsed:
            whole = next((label for a, label in entries if not a), None)
            marks = {int(p.strip(SPLIT)) for p in paragraphs if p.startswith(SPLIT) and p.endswith(SPLIT)}
            if inside and not whole and 0 not in marks:
                whole = inside[0][1]                 # the first anchor is gone: the file starts with that chapter
            # Cut the file where the table of contents starts its chapters.
            pieces: list[list] = [[whole, []]]
            for p in paragraphs:
                if p.startswith(SPLIT) and p.endswith(SPLIT):
                    pieces.append([inside[int(p.strip(SPLIT))][1], []])
                else:
                    pieces[-1][1].append(p)
            for k in range(1, len(pieces)):          # "CHAPITRE 2" above the anchored heading "Le retour"
                prev = pieces[k - 1][1]
                while prev and _label_line(prev[-1]) and len(prev) > 1:
                    pieces[k][1].insert(0, prev.pop())
            first = pieces[0][1]
            if not pieces[0][0] and len(pieces) > 1 and first and sum(map(len, first)) < 400 and max(map(len, first)) < 200 \
                    and (any(_label_line(l) for l in first) or re.match(r"\s*[«“\"]", first[0])) \
                    and not re.search(r"[.!?…]$", first[-1]) or not pieces[0][0] and len(pieces) > 1 and first and all(_label_line(l) for l in first):
                pieces[1][1][:0] = first             # a number line or an epigraph above the chapter's heading
                pieces[0][1] = []
            for i, (label, text) in enumerate(pieces):
                while text and not re.search(r"\w", text[0]):
                    text = text[1:]                  # a scene break before the title is only spacing
                if not label:
                    if not text:
                        continue
                    # A file missing from the table of contents is the continuation of the previous
                    # chapter (publishers often split long chapters), unless that one is a page
                    # outside the story or only a title is waiting for its text.
                    if labels and chapters and not carried and not FRONT_MATTER.match(_title_key(chapters[-1].title)) \
                            and not (sparse and i == 0 and chapter_heading(heading)
                                     and _words(heading).startswith(_words(text[0]) or "-")):   # the file opens on it
                        chapters[-1].paragraphs += text
                        continue
                title = label or (heading if i == 0 and not inside else None)
                named = bool(title)
                title, text = _strip_title(title, text) if title else (f"Section {len(chapters) + 1}", text)
                while text and not re.search(r"\w", text[0]):
                    text = text[1:]
                if not text:
                    # "Première partie", or "Chapitre 3" above a picture: said with the text that follows.
                    # A cover, a map or another picture page in the contents is not.
                    if named and (re.search(rf"\b(?:{_PARTS})\b", title, re.I) or roman(title.strip(" .")) is not None):
                        carried = _title_lines([carried, title]) if carried else title
                    continue
                if carried:
                    joined = carried if not named or _words(title) in _words(carried) else _title_lines([carried, title])
                    title, named, carried = joined, True, ""
                chapters.append(Chapter(title, text, named))

    _drop_page_numbers(chapters)
    chapters = keep_chapters(chapters, min_chars)
    return Book(meta("title", path.stem), meta("creator", ""), meta("language", "en").lower(), chapters, cover, cover_ext,
                **book_metadata(opf, raw_opf.decode("utf-8", "replace")))


def html_to_epub(html: Path, out: Path, fallback_title: str) -> None:
    """Old MOBI files unpack to one long HTML page, with a list of chapter positions beside it.
    Cut the page at its chapters and page breaks, and wrap the pieces as an EPUB with its table of contents."""
    raw = html.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    opf = next(iter(html.parent.glob("*.opf")), None)
    meta = opf.read_text(encoding="utf-8", errors="replace") if opf else ""
    ncx = next(iter(html.parent.glob("*.ncx")), None)
    toc = ncx.read_text(encoding="utf-8", errors="replace") if ncx else ""

    def field(name: str, default: str = "") -> str:
        found = re.search(rf"<dc:{name}[^>]*>(.*?)</dc:{name}>", meta, re.S | re.I)
        return unescape(re.sub(r"\s+", " ", found.group(1)).strip()) if found else default   # it is XML: "&amp;" is "&"

    def position(anchor: str) -> int:
        """Where the block holding this anchor starts, or -1."""
        found = re.search(rf'<a\s[^>]*id="{re.escape(anchor)}"', text)
        if not found:
            return -1
        start = found.start()
        window = max(0, start - 600)
        opened = None
        for opened in re.finditer(r"<(?:p|div|h[1-6]|blockquote)\b[^>]*>", text[window:start]):
            pass
        if opened:                                   # the anchor sits at the start of a block: cut before that block
            before = text[window + opened.start():start]
            if not re.search(r"</(?:p|div|h[1-6]|blockquote)>", before) and not re.search(r"\w", re.sub(r"<[^>]+>", " ", before)):
                return window + opened.start()
        return start

    body = re.search(r"<body[^>]*>", text, re.I)
    begin = body.end() if body else 0
    end = text.lower().rfind("</body>")
    end = end if end > begin else len(text)
    titles: dict[int, str] = {}                      # cut position -> chapter title
    for label, anchor in re.findall(r"<navLabel>\s*<text>(.*?)</text>\s*</navLabel>\s*<content src=\"[^\"#]*#([^\"]+)\"", toc, re.S):
        at = position(anchor)
        if at >= begin:
            titles.setdefault(at, re.sub(r"\s+", " ", label).strip())
    contents = re.search(r'<reference[^>]*type="toc"[^>]*href="[^"#]*#([^"]+)"', meta)
    contents_at = position(contents.group(1)) if contents else -1
    cuts = sorted({begin, *titles, *(m.end() for m in re.finditer(r"<mbp:pagebreak\s*/?>", text, re.I) if begin <= m.end() < end)})
    pieces = []                                      # (title or "", html)
    for start, stop in zip(cuts, cuts[1:] + [end]):
        part = re.sub(r"<mbp:pagebreak\s*/?>", "", text[start:stop], flags=re.I)
        if start <= contents_at < stop and contents_at >= 0:
            continue                                 # the book's own table of contents page: not to be read aloud
        if re.search(r"\w", re.sub(r"<[^>]+>", " ", part)):
            pieces.append((titles.get(start, ""), part))
    names = [f"part{i:04d}.xhtml" for i in range(1, len(pieces) + 1)]
    esc = lambda t: t.replace("&", "&amp;").replace("<", "&lt;")
    extra = "".join(f"<dc:{name}>{esc(field(name))}</dc:{name}>" for name in ("description", "date") if field(name))
    for name in ("calibre:series", "calibre:series_index"):      # kept for the audiobook's tags
        found = re.search(rf'<meta\b(?=[^>]*\bname="{name}")[^>]*\bcontent="([^"]*)"', meta)
        if found:
            extra += f'<meta name="{name}" content="{escape(unescape(found.group(1)), quote=True)}"/>'
    cover = re.search(r'<meta name="cover" content="([^"]+)"', meta)
    cover = re.search(rf'<item[^>]*id="{re.escape(cover.group(1))}"[^>]*href="([^"]+)"', meta) if cover else None
    cover_file = html.parent / cover.group(1) if cover else None
    cover_item = ""
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml", '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                   '<rootfiles><rootfile full-path="book.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        if cover_file and cover_file.is_file() and cover_file.suffix.lower() in (".jpg", ".jpeg", ".png"):
            kind = "image/png" if cover_file.suffix.lower() == ".png" else "image/jpeg"
            z.write(cover_file, "cover" + cover_file.suffix.lower())
            cover_item = f'<item id="cover" href="cover{cover_file.suffix.lower()}" media-type="{kind}" properties="cover-image"/>'
        z.writestr("book.opf", '<?xml version="1.0" encoding="utf-8"?><package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
                   '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
                   f'<dc:title>{esc(field("title", fallback_title))}</dc:title><dc:creator>{esc(field("creator"))}</dc:creator>'
                   f'<dc:language>{esc(field("language", "en"))}</dc:language>{extra}</metadata><manifest>'
                   '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>' + cover_item
                   + "".join(f'<item id="p{i}" href="{n}" media-type="application/xhtml+xml"/>' for i, n in enumerate(names))
                   + '</manifest><spine toc="ncx">' + "".join(f'<itemref idref="p{i}"/>' for i in range(len(names))) + "</spine></package>")
        z.writestr("toc.ncx", '<?xml version="1.0" encoding="utf-8"?><ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1"><navMap>'
                   + "".join(f'<navPoint id="n{i}" playOrder="{i + 1}"><navLabel><text>{esc(title)}</text></navLabel><content src="{name}"/></navPoint>'
                             for i, (name, (title, _)) in enumerate(zip(names, pieces)) if title) + "</navMap></ncx>")
        for name, (_, part) in zip(names, pieces):
            # a large first letter followed by a space ("L orsque") would be read as a separate word
            part = re.sub(r"(<font[^>]*>\s*\w)(?:\xa0|&nbsp;|&#160;|\s)+(</font>)(?=\w)", r"\1\2", part)
            z.writestr(name, f"<html><head><title></title></head><body>{part}</body></html>")


def kindle_to_epub(path: Path, out: Path) -> None:
    """AZW3 and MOBI without Calibre, with the KindleUnpack code of the 'mobi' package."""
    try:
        import mobi
        from loguru import logger
        logger.disable("mobi")                       # it is talkative
    except ImportError:
        sys.exit(f"{path.suffix} files need Calibre to be converted first.\nInstall it with:  brew install --cask calibre")
    folder = ""
    before = set(Path(tempfile.gettempdir()).glob("mobiex*"))     # on failure the unpacker does not say where it worked
    try:
        folder, found = mobi.extract(str(path))
        found = Path(found)
        if found.suffix == ".epub":
            shutil.copy2(found, out)
        elif found.suffix == ".html":
            html_to_epub(found, out, path.stem)
        else:
            sys.exit(f"{path.name} holds pages as images or a PDF, not text that can be read aloud.")
    except SystemExit:
        raise
    except Exception as e:
        drm = re.search(r"drm|encrypt", str(e), re.I)
        sys.exit(f"{path.name} is DRM-protected and cannot be read." if drm else
                 f"{path.name} could not be opened ({type(e).__name__}: {str(e)[:120]}). Converting it to EPUB with Calibre may work.")
    finally:
        if folder:
            shutil.rmtree(folder, ignore_errors=True)
        else:
            for left in set(Path(tempfile.gettempdir()).glob("mobiex*")) - before:
                shutil.rmtree(left, ignore_errors=True)


def to_epub(path: Path, workdir: Path) -> Path:
    """EPUB is used as is. Kindle formats are converted: with Calibre when it is installed, without it otherwise."""
    if path.suffix.lower() == ".epub":
        return path
    if path.suffix.lower() not in (".azw3", ".azw", ".mobi", ".prc"):
        sys.exit(f"{path.name} is not a book this app can read: use an EPUB, AZW3, MOBI or PDF file.")
    out = workdir / (path.stem + ".epub")
    tool = shutil.which("ebook-convert") or "/Applications/calibre.app/Contents/MacOS/ebook-convert"
    if not Path(tool).exists() or os.environ.get("BOOK2AUDIO_NO_CALIBRE"):
        print(f"Reading {path.name}...")
        kindle_to_epub(path, out)
        return out
    print(f"Converting {path.name} to EPUB with Calibre...")
    result = subprocess.run([tool, str(path), str(out)], capture_output=True, text=True)
    if result.returncode != 0 or not out.exists():
        hint = " The file is DRM-protected: Calibre cannot open it." if "DRM" in result.stdout + result.stderr else ""
        sys.exit(f"Calibre could not convert this file.{hint}\n{result.stderr[-500:]}")
    return out


# ---- PDF: the text has no paragraphs and no chapters, only lines placed on pages ----
PDF_HEADING = re.compile(r"^(?:(?:chapitre|chapter|partie|part|livre|book|cap[íi]tulo|capitolo|kapitel|hoofdstuk)\s+"
                         r"(?:[IVXLC]+|\d+|premi[eè]re?|un|une|deux|trois|one|two|three)\b|prologue|[ée]pilogue|epilogue|"
                         r"pr[ée]face|preface|introduction|avant-propos|postface|conclusion|foreword|afterword)", re.I)
# A word cut at the end of a line keeps its hyphen when the second part is one of these: "répondit-elle", "peut-être".
KEEP_HYPHEN = {"il", "ils", "elle", "elles", "on", "je", "tu", "nous", "vous", "le", "la", "les", "lui", "leur", "leurs",
               "moi", "toi", "en", "y", "ce", "là", "ci", "t", "même", "mêmes", "être", "dire", "delà", "dessus", "dessous",
               "deçà", "huit", "neuf", "dix", "sept", "six", "cinq", "quatre", "trois", "deux", "vingt", "cents"}
STOPWORDS = {
    "fr": "le la les des est une dans que qui pas pour sur avec il elle nous vous ce cette mais au aux du était sont",
    "en": "the and of to is was that with for his her you not but had they this have from which were",
    "es": "el los las que del por una con para está pero como más sus muy fue era ella también",
    "de": "der die das und ist nicht ein eine mit den dem sich auch auf für war ich sie",
    "it": "il che di della non per una sono con gli nel anche come più questo era delle",
    "pt": "os que não uma com para por mais como mas foi ele ela são também uma muito",
    "nl": "de het een van en niet dat is op te zijn met voor maar ook die",
}


def guess_language(text: str) -> str:
    """The language of a text that came without any: its script, then its most common little words."""
    sample = text[:200_000]
    scripts = {"hi": r"[ऀ-ॿ]", "ar": r"[؀-ۿ]", "ja": r"[぀-ヿ]", "zh": r"[一-鿿]"}
    counts = {lang: len(re.findall(pattern, sample)) for lang, pattern in scripts.items()}
    if max(counts.values()) > len(sample) / 10:
        return "ja" if counts["ja"] > len(sample) / 50 else max(counts, key=counts.get)
    words = re.findall(r"[^\W\d_]+", sample.lower())
    scores = {lang: 0 for lang in STOPWORDS}
    sets = {lang: set(w.split()) for lang, w in STOPWORDS.items()}
    for word in words:
        for lang, stop in sets.items():
            if word in stop:
                scores[lang] += 1
    best = max(scores, key=scores.get)
    return best if scores[best] else "en"


@dataclass(eq=False)
class PdfLine:
    page: int
    text: str
    x0: float = 0.0
    x1: float = 0.0
    y: float = 0.0              # baseline, from the bottom of the page
    size: float = 0.0


def _pdf_lines(pdf, raw) -> tuple[list[list[PdfLine]], list[tuple[float, float]]]:
    """Every line of every page, with where it sits and its font size."""
    pages, sizes = [], []
    for i in range(len(pdf)):
        page = pdf[i]
        sizes.append(tuple(page.get_size()))
        tp = page.get_textpage()
        text = tp.get_text_range()
        placed = len(text) == tp.count_chars()      # characters outside the BMP would shift the positions
        lines = []
        for m in re.finditer(r"[^\r\n]+", text):
            line = m.group()
            if not line.strip():
                continue
            if not placed:
                lines.append(PdfLine(i, line))
                continue
            first = m.start() + len(line) - len(line.lstrip())
            last = m.start() + len(line.rstrip()) - 1
            size = max(raw.FPDFText_GetFontSize(tp, first), raw.FPDFText_GetFontSize(tp, (first + last) // 2))
            # footnote marks: digits set smaller than the line around them
            kept = [ch for k, ch in enumerate(line) if not (ch.isdigit() or ch in "*†‡")
                    or raw.FPDFText_GetFontSize(tp, m.start() + k) >= 0.8 * size]
            x, y = ctypes.c_double(), ctypes.c_double()
            raw.FPDFText_GetCharOrigin(tp, first, ctypes.byref(x), ctypes.byref(y))
            right = tp.get_charbox(last)[2]
            lines.append(PdfLine(i, "".join(kept), x.value, right, y.value, round(size * 2) / 2))
        tp.close()
        page.close()
        pages.append(lines)
    return pages, sizes


def _pdf_text(line: str) -> str:
    # PDFium joins a word cut at the end of a line and marks the cut: "enve￾loppe", but "répondit￾elle"
    line = re.sub(r"[\x02￾]\s*([^\W\d_]*)", lambda m: ("-" if m.group(1).lower() in KEEP_HYPHEN else "") + m.group(1), line)
    for lig, plain in (("ﬀ", "ff"), ("ﬁ", "fi"), ("ﬂ", "fl"), ("ﬃ", "ffi"), ("ﬄ", "ffl"), ("ﬅ", "st"), ("ﬆ", "st")):
        line = line.replace(lig, plain)
    return re.sub(r"[\x00-\x08\x0b-\x1f]", "", line)


def _pdf_render_cover(page) -> bytes:
    """The first page as a JPEG, through the ffmpeg that comes with the app."""
    ffmpeg = ffmpeg_exe()
    if not ffmpeg:
        return b""
    scale = 1000 / max(page.get_size()[0], 1)
    image = page.render(scale=scale, rev_byteorder=True).to_numpy()[:, :, :3]
    h, w = image.shape[:2]
    result = subprocess.run([ffmpeg, "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-i", "-",
                             "-frames:v", "1", "-c:v", "mjpeg", "-q:v", "3", "-f", "image2pipe", "-"],
                            input=image.tobytes(), capture_output=True)
    return result.stdout if result.returncode == 0 else b""


_PDFIUM = threading.Lock()


def read_pdf(path: Path, min_chars: int = 500) -> Book:
    """A PDF book: drop running heads, page numbers and footnotes, glue lines back into paragraphs,
    and find the chapters in the PDF's bookmarks, or in its headings when it has none."""
    # The PDF library crashes the whole app if two threads use it at once, and the page
    # can open a dropped PDF while the queue opens the next one.
    with _PDFIUM:
        return _read_pdf(path, min_chars)


def _read_pdf(path: Path, min_chars: int) -> Book:
    try:
        import pypdfium2 as pdfium
        import pypdfium2.raw as raw
    except ImportError:
        sys.exit("Reading PDF files needs the pypdfium2 package. Update book2audio, or run:  uv tool install --force book2audio")
    try:
        pdf = pdfium.PdfDocument(str(path))
    except pdfium.PdfiumError as e:
        locked = "password" in str(e).lower()
        sys.exit(f"{path.name} is password-protected and cannot be read." if locked else f"{path.name} is not a readable PDF file ({e}).")
    pages, page_sizes = _pdf_lines(pdf, raw)
    for lines in pages:
        for line in lines:
            line.text = _pdf_text(line.text)
    everything = [line for lines in pages for line in lines]
    if sum(len(line.text) for line in everything) < 200 * max(1, min(len(pages), 5)):
        sys.exit(f"{path.name} has no text to read aloud: its pages are scanned images. Run it through OCR first.")
    placed = any(line.size for line in everything)

    # The size of the body text, and the usual distance between two of its lines.
    weight: dict[float, int] = {}
    for line in everything:
        weight[line.size] = weight.get(line.size, 0) + len(line.text)
    body = max(weight, key=weight.get) or 10.0
    gaps = sorted(a.y - b.y for lines in pages for a, b in zip(lines, lines[1:])
                  if a.size == b.size == body and 0.8 * body < a.y - b.y < 3 * body)
    leading = gaps[len(gaps) // 2] if gaps else 1.2 * body

    def numbered(text: str) -> bool:                 # a page number, alone or dressed up
        return bool(re.fullmatch(r"[-–—\s]*(?:page\s*)?(?:\d{1,4}|[ivxlc]{1,7})(?:\s*/\s*\d+)?[-–—\s]*", text.strip(), re.I))

    # Running heads and page numbers: the outermost lines of a page that repeat, or carry only a number.
    if placed:
        def shape(text: str) -> str:
            return re.sub(r"[\d\s]+", " ", text.lower()).strip()
        margins: dict[int, list[PdfLine]] = {}
        for i, lines in enumerate(pages):
            height = page_sizes[i][1]
            by_y = sorted(lines, key=lambda l: -l.y)
            margins[i] = [l for l in by_y[:2] if l.y > 0.85 * height] + [l for l in by_y[-2:] if l.y < 0.15 * height]
        seen: dict[str, int] = {}
        for found in margins.values():
            for s in {shape(l.text) for l in found}:
                seen[s] = seen.get(s, 0) + 1
        for i, lines in enumerate(pages):
            others = [l for l in lines if l not in margins[i]]
            drop = []
            for l in margins[i]:
                gap = min((abs(l.y - o.y) for o in others), default=float("inf")) / leading
                small = l.size < 0.93 * body
                title = PDF_HEADING.match(l.text.strip()) and not small    # a chapter that starts at the top of the page
                if numbered(l.text) or (l.size <= 1.05 * body and len(l.text) < 90 and not title
                                        and (small or gap > 1.8 or (gap > 1.2 and seen.get(shape(l.text), 0) >= 3))):
                    drop.append(l)
            # Footnotes: small lines at the bottom of the page, under a gap or starting with their number.
            rest = sorted((l for l in lines if l not in drop), key=lambda l: -l.y)
            notes = []
            for l in reversed(rest):
                if l.size >= 0.93 * body or l.y > 0.4 * page_sizes[i][1]:
                    break
                notes.insert(0, l)
            if notes:
                above = rest[len(rest) - len(notes) - 1] if len(rest) > len(notes) else None
                if re.match(r"\s*[\d*†‡]", notes[0].text) or (above and above.y - notes[0].y > 1.5 * leading):
                    drop += notes
            pages[i] = [l for l in lines if l not in drop]
    else:
        pages = [[l for l in lines if not numbered(l.text)] for lines in pages]

    # A table of contents page is not read aloud: most of its lines end with a page number.
    def contents_page(lines: list[PdfLine]) -> bool:
        ending = [l for l in lines if re.search(r"\D[\s.…]\s*\d{1,4}$", l.text.strip())]
        return len(ending) >= 3 and len(ending) >= 0.5 * len(lines)
    skipped = {i for i, lines in enumerate(pages) if contents_page(lines)}

    # Lines back into paragraphs.
    def edges(lines: list[PdfLine], line: PdfLine) -> tuple[float, float]:
        column = [l for l in lines if l.size == body and l.x0 < line.x1 and l.x1 > line.x0] or [line]
        lefts, rights = sorted(l.x0 for l in column), sorted(l.x1 for l in column)
        return lefts[len(lefts) // 5], rights[len(rights) * 9 // 10]

    paragraphs: list[tuple[int, float, list[PdfLine]]] = []   # (page, y of the first line, lines)
    previous: PdfLine | None = None
    for i, lines in enumerate(pages):
        if i in skipped:
            previous = None
            continue
        for line in lines:
            new = previous is None
            if previous is not None and placed:
                left, right = edges(lines, line)
                p_left, p_right = edges(pages[previous.page], previous)
                centered = previous.x0 > p_left + 2 * body and previous.x1 < p_right - 2 * body
                new = (abs(line.size - previous.size) > 0.15 * body
                       or (line.page == previous.page and previous.y - line.y > 1.4 * leading)
                       or line.x0 > left + 0.6 * body
                       or centered
                       or (p_right - previous.x1 > 2 * body and re.search(r"[.!?…:»\"”)]$", previous.text.rstrip()) is not None))
                if (len(previous.text.strip()) == 1 and previous.size > 1.5 * body and line.text[:1].islower()):
                    new = False                      # a drop cap: "L" then "e matin"
            elif previous is not None:
                new = re.search(r"[.!?…:»\"”]$", previous.text.rstrip()) is not None and len(previous.text) < 60
            if new:
                paragraphs.append((i, line.y, [line]))
            else:
                paragraphs[-1][2].append(line)
            previous = line

    def joined(lines: list[PdfLine]) -> str:
        text = lines[0].text.strip()
        for line in lines[1:]:
            part = line.text.strip()
            word = re.match(r"[^\W\d_]+", part)
            if re.search(r"[^\W\d_]-$", text) and word and part[:1].islower():
                # a word cut at the end of the line: "exem-" "ple", but "répondit-" "elle"
                text = text + part if word.group().lower() in KEEP_HYPHEN else text[:-1] + part
            elif re.search(r"\S[-/]$", text):
                text += part                         # "1914-" "1918", "http://" "..."
            elif text == lines[0].text.strip() and len(text) == 1 and lines[0].size > 1.5 * body and part[:1].islower():
                text += part                         # a drop cap: "L" "e matin"
            else:
                text += " " + part
        return _clean(text)

    blocks = []                                       # (page, y, text, heading)
    ends = []                                         # the page each block ends on
    for page, y, lines in paragraphs:
        text = joined(lines)
        if not text:
            continue
        big = placed and min(l.size for l in lines) >= 1.2 * body and len(text) <= 150
        named = len(text) <= 60 and bool(PDF_HEADING.match(text)) and len(lines) <= 2
        blocks.append((page, y, text, big or named))
        ends.append(lines[-1].page)

    # Chapters: the bookmarks when there are some, otherwise the headings found in the text.
    starts: list[tuple[int, float, str]] = []         # (page, y of the top of the chapter, title)
    for mark in pdf.get_toc(max_depth=2):
        dest = mark.get_dest()
        if dest is None:
            action = raw.FPDFBookmark_GetAction(mark)
            dest = pdfium.PdfDest(raw.FPDFAction_GetDest(pdf, action), pdf=pdf) if action and raw.FPDFAction_GetDest(pdf, action) else None
        index = dest.get_index() if dest is not None else None
        title = _clean(mark.get_title() or "")
        if index is None or not title or not 0 <= index < len(pages):
            continue
        top = float("inf")
        if dest is not None:
            has = [ctypes.c_int() for _ in range(3)]
            where = [ctypes.c_float() for _ in range(3)]
            if raw.FPDFDest_GetLocationInPage(dest, *[ctypes.byref(h) for h in has], *[ctypes.byref(w) for w in where]) and has[1].value:
                top = where[1].value + 0.3 * body
        starts.append((index, top, title))
    starts.sort(key=lambda s: (s[0], -s[1]))

    chapters: list[Chapter] = []
    if len(starts) >= 2:
        current = -1
        lead_in: list[str] = []
        for page, y, text, heading in blocks:
            while current + 1 < len(starts) and (starts[current + 1][0], -starts[current + 1][1]) <= (page, -y):
                current += 1
                chapters.append(Chapter(starts[current][2]))
            if current < 0:
                lead_in.append(text)
                continue
            chapter = chapters[-1]
            title_words = set(re.findall(r"\w+", chapter.title.lower()))
            if not chapter.paragraphs and heading and set(re.findall(r"\w+", text.lower())) <= title_words:
                continue                              # the title is announced separately
            chapter.paragraphs.append(text)
        if sum(len(p) for p in lead_in) >= min_chars:
            chapters.insert(0, Chapter(next((t for t in lead_in if len(t) < 80), "") or path.stem, lead_in))
    else:
        found = []                                    # (title, paragraphs, first page, last page)
        title, paragraphs, first, last, in_heading = "", [], 0, 0, False
        for (page, y, text, heading), end in zip(blocks, ends):
            if heading and in_heading and page == last and len(title) + len(text) < 150:
                title = title.rstrip(".") + ". " + text      # "Chapitre I" then "La lettre"
            elif heading:
                if title or paragraphs:
                    found.append((title, paragraphs, first, last))
                title, paragraphs, first, last = text, [], page, page
            else:
                if not title and not paragraphs:
                    first = page
                paragraphs.append(text)
                last = end
            in_heading = heading
        found.append((title, paragraphs, first, last))
        if sum(1 for title, *_ in found if title) >= 2:
            for title, paragraphs, first, last in found:
                chapters.append(Chapter(title or f"Pages {first + 1}–{last + 1}", paragraphs, bool(title)))
        else:
            # No chapters to be found: parts of about twenty minutes, cut between paragraphs.
            part: list[str] = []
            first = None
            for (page, y, text, heading), end in zip(blocks, ends):
                first = page if first is None else first
                part.append(text)
                if sum(len(p) for p in part) >= 18_000:
                    chapters.append(Chapter(f"Pages {first + 1}–{end + 1}", part, False))
                    part, first = [], None
            if part and chapters and sum(len(p) for p in part) < 6000:   # the last pages: the end of the last part
                chapters[-1].paragraphs += part
                chapters[-1].title = re.sub(r"–\d+$", f"–{ends[-1] + 1}", chapters[-1].title)
            elif part:
                chapters.append(Chapter(f"Pages {(first or 0) + 1}–{ends[-1] + 1}", part, False))

    meta = pdf.get_metadata_dict()
    title = _clean(meta.get("Title") or "")
    if not title or re.search(r"^(untitled|sans titre|microsoft word)|\.(docx?|odt|pdf|indd|tex)$", title, re.I):
        title = path.stem.replace("_", " ")
    author = _clean(meta.get("Author") or "")
    author = "" if re.fullmatch(r"anonymous|unknown|inconnu|user|admin", author, re.I) else author
    cover = b""
    if len(pages) > 1 and sum(len(l.text) for l in pages[0]) < 400:
        try:
            cover = _pdf_render_cover(pdf[0])
        except Exception:
            cover = b""
    pdf.close()
    language = guess_language(" ".join(text for _, _, text, _ in blocks))
    _drop_page_numbers(chapters)                     # one the running heads missed: printed inside the text, or on few pages
    chapters = keep_chapters(chapters, min_chars)
    return Book(title, author, language, chapters, cover, ".jpg" if cover else "")


# --------------------------------------------------------------------------
# 2. Cut the text into pieces the model reads well
# --------------------------------------------------------------------------
NOT_A_SENTENCE_END = re.compile(r"(?:^|[\s(«“\"'-])(?:[A-ZÀ-Ý]|MM|Mr|Mrs|Ms|Dr|Pr|St|Ste|Mgr|Jr|Sr|vs|cf|vol|chap|art|fig|env|av|apr)\.$")


# ---- Reading rules: turn what is written for the eye into what should be said ----
_UNITS = ["zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze", "douze",
          "treize", "quatorze", "quinze", "seize", "dix-sept", "dix-huit", "dix-neuf"]
_TENS = {20: "vingt", 30: "trente", 40: "quarante", 50: "cinquante", 60: "soixante", 80: "quatre-vingt"}


def fr_number(n: int) -> str:
    """A whole number in French words."""
    if n < 20:
        return _UNITS[n]
    if n < 100:
        ten, unit = (60, n - 60) if 70 <= n < 80 else (80, n - 80) if n >= 80 else (n // 10 * 10, n % 10)
        if unit == 0:
            return "quatre-vingts" if ten == 80 else _TENS[ten]
        if unit in (1, 11) and ten != 80:
            return f"{_TENS[ten]} et {_UNITS[unit]}"
        return f"{_TENS[ten]}-{_UNITS[unit]}"
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        head = "cent" if hundreds == 1 else f"{_UNITS[hundreds]} cent"
        return head + ("s" if hundreds > 1 and rest == 0 else "") + (f" {fr_number(rest)}" if rest else "")
    if n < 1_000_000:
        thousands, rest = divmod(n, 1000)
        head = "mille" if thousands == 1 else re.sub(r"(cent|vingt)s$", r"\1", fr_number(thousands)) + " mille"   # quatre-vingt mille
        return head + (f" {fr_number(rest)}" if rest else "")
    for size, word in ((10**9, "milliard"), (10**6, "million")):
        if n >= size:
            big, rest = divmod(n, size)
            return f"{fr_number(big)} {word}{'s' if big > 1 else ''}" + (f" {fr_number(rest)}" if rest else "")


def fr_ordinal(n: int, feminine: bool = False) -> str:
    if n == 1:
        return "première" if feminine else "premier"
    word = fr_number(n)
    if word.endswith(("vingts", "cents")):
        word = word[:-1]
    if word.endswith("e"):
        word = word[:-1]
    elif word.endswith("cinq"):
        word += "u"
    elif word.endswith("neuf"):
        word = word[:-1] + "v"
    return word + "ième"


def roman(text: str) -> int | None:
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    if not text or not re.fullmatch(r"M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})", text):
        return None
    total = 0
    for a, b in zip(text, text[1:] + " "):
        total += -values[a] if b != " " and values[a] < values[b] else values[a]
    return total


_FR_WORDS = [(r"\bMM\.", "Messieurs"), (r"\bMmes\b\.?", "Mesdames"), (r"\bMme\b\.?", "Madame"), (r"\bMlles\b\.?", "Mesdemoiselles"),
             (r"\bMlle\b\.?", "Mademoiselle"), (r"\bM\.(?=\s+(?:[A-ZÀ-Ý]|(?:de|du|des|le|la|les|van|von)\b|[dl]['’]))", "Monsieur"), (r"\bDr\b\.?(?=\s+[A-ZÀ-Ý])", "Docteur"),
             (r"\bPr\b\.?(?=\s+[A-ZÀ-Ý])", "Professeur"), (r"\bMgr\b\.?", "Monseigneur"), (r"\bSte\b\.?(?=[\s-]+[A-ZÀ-Ý])", "Sainte"),
             (r"\bSt\b\.?(?=[\s-]+[A-ZÀ-Ý])", "Saint"), (r"\b[Nn]°\s*", "numéro "), (r"\bcf\.", "voir"), (r"\bp\.\s*(?=\d)", "page "),
             (r"\bav\. J\.-C\.(?=\s+[A-ZÀ-Ý«—–]|\s*$)", "avant Jésus-Christ."), (r"\bapr\. J\.-C\.(?=\s+[A-ZÀ-Ý«—–]|\s*$)", "après Jésus-Christ."),
             (r"\bav\. J\.-C\.", "avant Jésus-Christ"), (r"\bapr\. J\.-C\.", "après Jésus-Christ"), (r"\bc\.-à-d\.", "c'est-à-dire"),
             (r"\bvol\.\s*(?=\d|[IVX]+\b)", "volume "),
             (r"\bchap\.\s*(?=\d|[IVX]+\b)", "chapitre "), (r"\bfig\.\s*(?=\d)", "figure "),
             (r"\bart\.\s*(?=\d)", "article "), (r"\benv\.\s*(?=\d)", "environ ")]
# Units after a number: (written, singular, plural). Below two it is singular: "1,5 kilomètre".
_FR_UNITS = [("km/h", "kilomètre à l'heure", "kilomètres à l'heure"), ("%", "pour cent", "pour cent"),
             ("km²", "kilomètre carré", "kilomètres carrés"), ("m²", "mètre carré", "mètres carrés"),
             ("cm²", "centimètre carré", "centimètres carrés"), ("m³", "mètre cube", "mètres cubes"),
             ("cm³", "centimètre cube", "centimètres cubes"),
             ("€", "euro", "euros"), ("$", "dollar", "dollars"), ("£", "livre", "livres"), ("°C", "degré", "degrés"),
             ("°", "degré", "degrés"), ("km", "kilomètre", "kilomètres"), ("cm", "centimètre", "centimètres"),
             ("mm", "millimètre", "millimètres"), ("m", "mètre", "mètres"), ("kg", "kilo", "kilos"), ("g", "gramme", "grammes"),
             ("ha", "hectare", "hectares"), ("cl", "centilitre", "centilitres"), ("ml", "millilitre", "millilitres"),
             ("l", "litre", "litres"), ("L", "litre", "litres"), ("min", "minute", "minutes")]
# Kings and popes who had a fifth or a tenth: "Charles V", "Pie X". Not "Jean X", who is someone unnamed.
_RULERS = {"V": "Charles|Louis|Henri|Philippe|Jean|Pie|Paul|Grégoire|Clément|Léon|Sixte|Urbain|Boniface|Innocent|Nicolas|"
                "Martin|Alexandre|Édouard|Guillaume|Ferdinand|Alphonse|Frédéric|Christian|Gustave|George|Georges|Constantin",
           "X": "Charles|Louis|Pie|Léon|Grégoire|Clément|Benoît|Innocent|Boniface|Urbain|Alphonse|Christian|Étienne"}
_FR_UNIT = "|".join(re.escape(u) for u, *_ in sorted(_FR_UNITS, key=lambda u: -len(u[0])) if u != "°")
_EN_WORDS = [(r"\b(Mr|Mrs|Ms|Dr|St|Jr|Sr|vs)\.", r"\1"), (r"\be\.g\.,?", "for example,"), (r"\bi\.e\.,?", "that is,")]
_PARTS = r"chapitre|livre|partie|tome|acte|scène|volume|chant|chapter|book|part|act|scene"


def in_capitals(text: str) -> bool:
    return len(text) < 120 and bool(re.search(r"[A-ZÀ-Ý]{2}", text)) and not re.search(r"[a-zà-ÿ]", text)


def prepare_text(text: str, language: str = "fr") -> str:
    """Rewrite nothing: only spell out what a narrator would say differently from what is printed."""
    french, english = language.startswith("fr"), language.startswith("en")
    text = re.sub(r"(?<=[\w»”\"'.,;:!?])\s?\[\d+\]", "", text)          # [12] footnote calls
    text = re.sub(r"(?<![\d\s]m)(?<![\d\s]km)(?<![\d\s]cm)(?<=[^\W\d])[¹²³⁴⁵⁶⁷⁸⁹⁰]+|(?<=\w)\*+", "", text)   # word¹, word*, not 2 m²
    text = text.replace("...", "…")
    if in_capitals(text):
        # A line in capitals is a heading, not an acronym to spell out. Roman numerals keep their capitals.
        text = " ".join(w if re.fullmatch(r"[IVXL]{2,}", w.strip(".,:;")) and roman(w.strip(".,:;")) or w in ("I", "V", "X") else w.lower()
                        for w in text.split())
        text = text[:1].upper() + text[1:]

    def part_number(m):
        n = roman(m.group(2))
        if n is None:
            return m.group(0)
        if not french:
            return f"{m.group(1)} {n}"
        return f"{m.group(1)} {'premier' if n == 1 else fr_number(n)}"
    if french:
        text = re.sub(rf"\b({_PARTS})\s+([IVXL]+)\b", part_number, text, flags=re.I)
    elif english:                                    # never the pronoun: "the book I read"
        text = re.sub(r"\b(Chapter|Book|Part|Act|Scene|Volume)\s+([IVXL]{2,}|V|X)\b", part_number, text)

    if french:
        def century(m):
            n = roman(m.group(1))
            return f"{fr_ordinal(n)} siècle" if n else m.group(0)
        text = re.sub(r"\b([IVX]+)\s?(?:e|ème|ᵉ|er)?\s+siècle", century, text)
        text = re.sub(r"\bIer\b", "premier", text)
        text = re.sub(r"\bIre\b", "première", text)

        def regnal(m):
            n = roman(m.group(2))
            return f"{m.group(1)} {fr_number(n)}" if n else m.group(0)
        text = re.sub(r"\b([A-ZÀ-Ý][a-zà-ÿ]+(?:-[A-ZÀ-Ý][a-zà-ÿ]+)?)\s+((?=[IVX]{2,})(?:X{0,3})(?:IX|IV|V?I{0,3}))\b", regnal, text)
        text = re.sub(r"\b(\d{1,2})\s?h\s?(\d{2})(?:\s?min\b|\s?mn\b|\s?m\b(?!['’]))?", r"\1 heures \2", text)   # 7 h 12, 2 h 30 m
        text = re.sub(r"\b(\d{1,2})\s?h\b(?!')", r"\1 heures", text)                    # 7 h
        text = re.sub(r"\b1 heures\b", "1 heure", text)
        text = re.sub(r"\b1(?:er|ᵉʳ)\b", "premier", text)
        text = re.sub(r"\b1(?:re|ère)\b", "première", text)
        text = re.sub(r"\b(\d{1,3})(?:e|ème|ᵉ)\b", lambda m: fr_ordinal(int(m.group(1))), text)
        # IIIe République, IIe Empire (one letter only for V and X: "Ce", "De", "Le" are words)
        text = re.sub(r"\b((?=[IVX])[IVXLC]{2,6}|V|X)(?:e|ème|ᵉ)\b", lambda m: fr_ordinal(roman(m.group(1))) if roman(m.group(1)) else m.group(0), text)
        # Charles V, Pie X: a king or a pope, but not an initial ("Pierre V. Martin")
        for numeral, names in _RULERS.items():
            text = re.sub(rf"\b({names})\s+({numeral})\b(?!\.\s*[A-ZÀ-Ý])(?![-'’])",
                          lambda m: f"{m.group(1)} {fr_number(roman(m.group(2)))}", text)
        text = re.sub(r"\betc\.(?=\s+[A-ZÀ-Ý«—–]|\s*$)", "et cetera.", text)
        text = re.sub(r"\betc\.", "et cetera", text)
        for pattern, word in _FR_WORDS:
            text = re.sub(pattern, word, text)
        text = re.sub(r"\bMe\b\.?(?=\s+[A-ZÀ-Ý][a-zà-ÿ])", _maitre, text)
        text = _fr_numbers(text)                     # after "env." and "p.", which want a digit after them
    elif english:
        text = re.sub(r"\betc\.(?=\s+[A-Z“\"]|\s*$)", "et cetera.", text)
        text = re.sub(r"\betc\.", "et cetera", text)
        for pattern, word in _EN_WORDS:
            text = re.sub(pattern, word, text)
        text = re.sub(r"(?<=\d)\s?%", " percent", text)

    text = re.sub(r"^\s*[—–-]\s+", "", text)                               # a line of dialogue: the dash is not said
    text = re.sub(r"\s+[—–]\s+|\s+-\s+", ", ", text)                       # a dash inside a sentence is a breath
    text = re.sub(r",\s*([,.;:!?…])", r"\1", text)
    text = re.sub(r"([.!?…](?:\s?[»”\"’'])?)\s*,", r"\1", text)                  # « Non. », Pourquoi: the sentence has ended
    return re.sub(r"\s+", " ", text).strip()


def _fr_decimal(whole: str, decimals: str = "") -> str:
    said = fr_number(int(whole))
    if decimals:                                     # 0,05: zéro virgule zéro cinq
        zeros = len(decimals) - len(decimals.lstrip("0"))
        said += " virgule" + " zéro" * zeros + (f" {fr_number(int(decimals))}" if decimals.strip("0") else "")
    return said


def _maitre(m) -> str:
    """Me Dupont is Maître Dupont, but not "Love Me Tender" or "Me Too"."""
    before = m.string[:m.start()].rstrip().split()[-1:]
    after = m.string[m.end():].split()[:1]
    words = m.string[m.end():].split()
    if not before and not (len(words) > 1 and words[1][:1].islower()):
        return m.group(0)                            # "Me Voici", a title; but "Me Dupont plaida"
    if before and before[0][:1].isupper() or after and after[0].strip(",.;:!?") in ("Too", "Tender", "Up", "Down", "Out", "Again", "Back", "Now", "Home"):
        return m.group(0)
    return "Maître"


class _Unit:
    """A match with its unit put back: "30°" is degrees only at the end of a phrase ("1° les hommes" is a list)."""
    def __init__(self, m, unit):
        self.m, self.unit = m, unit

    def group(self, i):
        return self.unit if i == 3 else self.m.group(i)


def _fr_numbers(text: str) -> str:
    """3 000, 1,5 kg, 25 %, 10 000 € in words: a voice reads "3 000" as three, then zero zero zero."""
    grouped = r"[1-9]\d{0,2}(?:[ \u00a0\u202f]\d{3})+"   # 3 000; not a phone number "06 123 456"
    number = rf"(?<![\d,.])(?<!\d[ \u00a0\u202f])({grouped}|\d+)(?:,(\d+))?(?![\d,]\d)(?![ \u00a0\u202f]\d)"

    def with_unit(m):
        whole, decimals, unit = re.sub(r"\D", "", m.group(1)), m.group(2) or "", m.group(3)
        _, one, many = next(u for u in _FR_UNITS if u[0] == unit)
        value = int(whole) + (int(decimals) / 10 ** len(decimals) if decimals else 0)
        if unit in "€$£" and decimals and len(decimals) <= 2:       # 3,50 €: trois euros cinquante
            return f"{fr_number(int(whole))} {one if int(whole) < 2 else many} {fr_number(int(decimals.ljust(2, '0')))}"
        said = _fr_decimal(whole, decimals)
        word = one if value < 2 else many
        if not decimals and re.search(r"(?:million|milliard)s?$", said) and unit != "%":   # un million d'euros
            return f"{said} {'d’' if word[0] in 'aeéiouh' else 'de '}{word}".replace("d’", "d'")
        return f"{said} {word}"
    text = re.sub(rf"(?<![\w\d])[-−](?=\d[\d \u00a0\u202f,]*\s?(?:{_FR_UNIT}|°))", "moins ", text)   # -5 °C
    # a letter alone is a unit only before a space or a stop: "2 m de haut", not "2 m'ont vu"
    text = re.sub(number + rf"\s?({_FR_UNIT})(?![\w/'’²³])(?!(?<=[^\W\d_])[^\s.,;:!?…)»])", with_unit, text)
    text = re.sub(number + r"\s?°(?![\w'’])(?=\s*(?:[.,;:!?…)»]|$))", lambda m: with_unit(_Unit(m, "°")), text)
    def grouped_number(m):
        whole = re.sub(r"\D", "", m.group(1))
        if not m.group(2) and whole.endswith("1") and not whole.endswith("11"):
            return whole                             # 1 001 nuits: "mille et une", which only the noun tells
        return _fr_decimal(whole, m.group(2) or "")
    # a decimal alone stays as written: "Jean 3,16" is a verse
    return re.sub(rf"(?<![\d,.])(?<!\d[ \u00a0\u202f])({grouped})(?:,(\d+))?(?![\d,]\d)", grouped_number, text)


def split_paragraph(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Cut on sentence ends first, then commas, so the voice never stops mid-phrase."""
    sentences = re.findall(r".+?(?:[.!?…]+[\"'”’»)\]]*(?=\s|$)|$)", text, flags=re.S) or [text]
    merged: list[str] = []                           # "J. R. R. Tolkien", "M. Dupont": not sentence ends
    for part in sentences:
        if merged and NOT_A_SENTENCE_END.search(merged[-1].rstrip()):
            merged[-1] += part
        else:
            merged.append(part)
    sentences = merged
    pieces: list[str] = []
    for s in (s.strip() for s in sentences):
        if not s:
            continue
        if len(s) <= max_chars:
            pieces.append(s)
            continue
        part = ""
        for clause in re.split(r"(?<=[,;:—–])\s+", s):
            while len(clause) > max_chars:            # no punctuation at all: cut on a space
                cut = clause.rfind(" ", 0, max_chars)
                cut = cut if cut > 0 else max_chars
                if part:
                    pieces.append(part)
                    part = ""
                pieces.append(clause[:cut].strip())
                clause = clause[cut:].strip()
            if part and len(part) + 1 + len(clause) > max_chars:
                pieces.append(part)
                part = clause
            else:
                part = f"{part} {clause}".strip()
        if part:
            pieces.append(part)
    chunks: list[str] = []                           # pack short sentences together
    for p in pieces:
        if chunks and len(chunks[-1]) + 1 + len(p) <= max_chars:
            chunks[-1] += " " + p
        else:
            chunks.append(p)
    return chunks


# ---- Names: what the reader wrote about how to say them. The book itself is never rewritten ----
_NAME = re.compile(r"(?:(?<=[^\W\d_]['’])|(?<![\w'’]))[A-ZÀ-Ý][^\W\d_]*(?:(?:-(?=[A-ZÀ-Ý])|['’](?=[^\W\d_]{3}))[^\W\d_]+)*")
_ELISION = re.compile(r"(?:[LDJMTSNC]|Qu|Jusqu|Lorsqu|Puisqu|Quoiqu)['’](?=[^\W\d_])")
_NOT_NAMES = set("Monsieur Messieurs Madame Mesdames Mademoiselle Mesdemoiselles Monseigneur Mme Mmes Mlle Mlles Mgr Dr Pr Me St Ste "
                 "Ier Ire Mr Mrs Ms Jr Sr Mister".split())
MAX_NAMES = 80                   # shown in the page: past the most frequent ones, a name is hardly heard


def find_names(texts: list[str], at_least: int = 3) -> list[tuple[str, int]]:
    """The names said often in these paragraphs, most frequent first, with how many times.

    A capital says nothing at the start of a sentence, so a word counts as a name when it has one inside
    a sentence too, and is not mostly an ordinary word of the book ("le Roi", when "roi" is everywhere)."""
    inside: dict[str, int] = {}
    total: dict[str, int] = {}
    lower: dict[str, int] = {}
    for text in texts:
        text = unicodedata.normalize("NFC", text)
        for word in re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)*", text):
            if word[0].islower():
                lower[word] = lower.get(word, 0) + 1
        if in_capitals(text):                        # a heading: everything has a capital
            continue
        for m in _NAME.finditer(text):
            name, at = m.group(), m.start()
            if elided := _ELISION.match(name):       # "L'Empire", "D'Artagnan": the name comes after
                name, at = name[elided.end():], at + elided.end()
            if len(name) < 2 or name.isupper() or not name[0].isupper() or name in _NOT_NAMES or re.fullmatch(r"[IVXLC]+e", name):
                continue
            total[name] = total.get(name, 0) + 1
            before = text[:at].rstrip()
            if before and (before[-1] not in ".!?…:;«»“”\"—–-*•([" or before[-1] == "." and NOT_A_SENTENCE_END.search(before)):
                inside[name] = inside.get(name, 0) + 1
    names = [(name, n) for name, n in total.items()
             if inside.get(name, 0) >= at_least and lower.get(name.lower(), 0) < inside[name]]
    return sorted(names, key=lambda x: (-x[1], x[0]))


def clean_words(words) -> dict[str, str]:
    """Corrections as they may be used: {the name as printed: how to say it}. What says nothing is left out."""
    kept = {}
    for name, said in (words.items() if isinstance(words, dict) else ()):
        if not isinstance(name, str) or not isinstance(said, str):
            continue
        name, said = (_clean(unicodedata.normalize("NFC", re.sub(r"[\x00-\x1f]", " ", t)))[:200].strip() for t in (name, said))
        if re.search(r"\w", name) and re.search(r"\w", said) and name != said:
            kept[name] = said
    return kept


@functools.lru_cache(maxsize=16)
def _words_pattern(names: tuple[str, ...], any_case: bool) -> re.Pattern:
    """One group per name, tried in the order given: "Locke Lamora" must come before "Locke"."""
    def one(name: str) -> str:
        body = r"\s+".join(re.sub(r"['’]", "['’]", re.escape(part)) for part in name.split())
        return (r"(?<!\w)" if re.match(r"\w", name) else "") + body + (r"(?!\w)" if re.search(r"\w$", name) else "")
    return re.compile("|".join(f"({one(n)})" for n in names), re.I if any_case else 0)


def say_names(text: str, words: dict[str, str], heading: bool = False, used: set[str] | None = None) -> str:
    """The passage as the voice must say it: each corrected name, as a whole word, replaced by how to say it.

    Capitals count, so that a correction for Rose leaves a rose alone; LOCKE, shouted, is still Locke. In a
    heading printed in capitals (prepare_text gives it in small letters) they say nothing and do not count.
    One pass: what is put in is not corrected again."""
    if not words:
        return text
    spelled = {name: name for name in words}         # as it may be printed: the name it is in words
    if not heading:
        for name in words:
            if sum(c.isalpha() for c in name) > 1:
                spelled.setdefault(name.upper(), name)
    order = sorted(spelled, key=lambda n: (-len(n), n))
    pattern = _words_pattern(tuple(order), heading)

    def said(m):
        name = spelled[order[m.lastindex - 1]]
        if used is not None:
            used.add(name)
        return words[name]
    out, n = pattern.subn(said, unicodedata.normalize("NFC", text))
    return out if n else text


# --------------------------------------------------------------------------
# 3. Speak
# --------------------------------------------------------------------------
class Stopped(Exception):
    pass


class Timings:
    """Where the time of a reading goes: loading the voice, the voice itself, levelling, writing,
    encoding... Measured on every reading, so that what to speed up is known instead of guessed."""

    STEPS = {"load": "loading the voice", "voice": "voice", "level": "levelling", "write": "writing",
             "encode": "encoding", "wait": "waiting for encoding", "m4b": "audiobook file"}

    def __init__(self):
        self.seconds: dict[str, float] = {}

    def add(self, step: str, seconds: float) -> None:
        self.seconds[step] = self.seconds.get(step, 0.0) + seconds

    @contextmanager
    def time(self, step: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.add(step, time.perf_counter() - t0)

    def summary(self, total: float) -> str:
        parts = []
        for step, name in self.STEPS.items():
            if self.seconds.get(step, 0) >= 0.5:
                share = f" ({100 * self.seconds[step] / total:.0f}%)" if total > 0 and step != "encode" else ""
                parts.append(f"{name} {fmt_seconds(self.seconds[step])}{share}")
        if "encode" in self.seconds:
            parts.append("encoding runs while the next chapter is read")
        return "Where the time went: " + ", ".join(parts) + "." if parts else ""


TIMINGS = Timings()


class VoiceHung(RuntimeError):
    """The voice stopped answering: it was stopped, and is started again at the next passage."""


class VoiceCouldNotStart(RuntimeError):
    """The voice model could not be loaded or started: said plainly, the cause is kept as its __cause__."""


class ReadingError(Exception):
    """A failure said in plain words to the reader, unlike an error of the program."""


SKIPPED: list[str] = []                              # passages left out of the book being read, for its note in the queue


class Report:
    """Where messages go. The command line prints them, the web page shows them."""

    def log(self, message: str) -> None:
        print(message)

    def progress(self, i: int, n: int, minutes: float, tracker: "Tracker | None" = None) -> None:
        extra = f" | {tracker.percent}% of the book, {tracker.left_text()}" if tracker else ""
        print(f"\r   {i}/{n} passages, {minutes:.1f} min of audio{extra}   ", end="\n" if i == n else "", flush=True)


    def plan(self, chapters: list[dict]) -> None:
        """Called once per book with its chapters: {n, title, chars, done}."""

    def loading(self, seconds: float | None, tracker: "Tracker", ready: bool = False) -> None:
        """Called before a book is read: how long its voice model took to load last time, if known,
        or ready=True when the model is already loaded."""
        book = tracker.seconds_left()
        if ready:
            if book:
                print(f"About {fmt_duration(book)} for the book.")
        elif seconds or book:
            print("Getting the voice model ready" + (f", about {fmt_seconds(seconds)}" if seconds else "")
                  + (f". About {fmt_duration(book)} for the book." if book else "."))

    def chapter(self, n: int, finished: bool = False) -> None:
        """Called when a chapter starts, and again when it is finished."""

    def compare(self, results: list[dict], running: str) -> None:
        """Called as a model comparison moves on."""

    def check_stop(self) -> None:
        """Called several times a second while passages are read together. May raise Stopped."""

    def voices(self, done: int, total: int, label: str, stem: str, error: str = "") -> None:
        """Called before each voice sample, and when one could not be made."""
        if error:
            print(f"   {label}: {error}")


def fmt_seconds(seconds: float) -> str:
    return f"{max(1, round(seconds))} s" if seconds < 60 else fmt_duration(seconds)


def fmt_duration(seconds: float) -> str:
    minutes = int(round(seconds / 60))
    if minutes < 1:
        return "1 min"
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60:02d} min"


CHARS_PER_SECOND = 15       # the unit of the speeds kept on this Mac: 900 characters count as one minute
# How long a book lasts, on the other hand, depends on the voice: characters it reads in a minute of audio, pauses included.
# Measured on a whole novel in French (23 h 44 min), and on short texts elsewhere, so within about 10%: two voices of the
# same language differ as much. "ja" is an estimate, never measured. A language not listed counts 900.
PACE = {"fr": 1040, "en": 950, "es": 800, "de": 950, "it": 830, "pt": 810, "nl": 960, "hi": 650, "ar": 620, "ja": 300, "zh": 250}
PACE_OF = {"pocket": {"fr": 1165, "en": 1110, "de": 1090, "es": 850, "it": 910, "pt": 1030},     # where a model differs
           "kokoro": {"es": 970, "it": 960, "pt": 980}}


def chars_per_minute(language: str, model: str = "", speed: float | None = 1.0) -> int:
    """What a voice reads in a minute of audio. For the listening time only: the time to create a book is
    counted from the speeds, in their own unit. speed: --speed, which only Kokoro is known to follow."""
    code = (language or "").lower().split("-")[0]
    pace = PACE_OF.get(model_name(model), {}).get(code) or PACE.get(code, 60 * CHARS_PER_SECOND)
    return max(1, round(pace * (speed or 1.0))) if "kokoro" in model.lower() else pace


class Tracker:
    """Progress of a whole job, counted in characters of text: a few additions per passage, no cost."""

    def __init__(self, total_chars: int, speed: float | None = None):
        self.total = max(total_chars, 1)
        self.done = 0          # characters finished, including those found on disk
        self.read = 0          # characters read aloud in this run
        self.ahead = 0         # characters read before their turn, not written yet
        self.t0 = 0.0
        self.speed = speed     # "times real time" measured on this Mac before: an estimate before the first passages

    def start_clock(self) -> None:
        self.t0 = self.t0 or time.time()

    def skip(self, chars: int) -> None:
        self.done += chars

    def add(self, chars: int, ahead: int = 0) -> None:
        self.done += chars
        self.read += chars
        self.ahead = ahead

    @property
    def percent(self) -> int:
        return min(100, int(100 * self.done / self.total))

    def seconds_left(self) -> float | None:
        """From the speed known for this model at first, then more and more from this run's own pace."""
        remaining, read = max(0, self.total - self.done - self.ahead), self.read + self.ahead
        known = remaining / CHARS_PER_SECOND / self.speed if self.speed else None
        if not self.t0 or read < 400:       # too early to measure
            return known
        measured = max(0.0, remaining * (time.time() - self.t0) / read)
        if known is None:
            return measured
        weight = min(1.0, read / 5000)
        return weight * measured + (1 - weight) * known

    def left_text(self) -> str:
        left = self.seconds_left()
        if self.done >= self.total:
            return "finishing"
        if left is None:
            return "estimating the time left..."
        return f"about {fmt_duration(left)} left (done around {time.strftime('%H:%M', time.localtime(time.time() + left))})"


def queue_seconds_left(current: float | None, books: list[dict], speeds: dict, loads: dict, loaded: str = "") -> float | None:
    """The whole queue: the book being read (current), then each waiting book ({"model", "chars"}, in order),
    with a model load each time the model changes. None when a part is unknown: no end time that is too early."""
    if current is None:
        return None
    total, previous = current, loaded
    for book in books:
        speed = speeds.get(book["model"])
        if book["chars"] is None or not speed or speed <= 0:
            return None
        if book["model"] != previous:
            total += loads.get(book["model"], 0)
        total += book["chars"] / CHARS_PER_SECOND / speed
        previous = book["model"]
    return total


REPORT = Report()


DOWNLOADED: set[str] = set()      # models downloaded in this run: their load time says nothing about the next one


def load_local_first(model_id: str, load_model):
    """Models are kept on disk after the first download (~/.cache/huggingface).
    When a copy is there, load it without contacting Hugging Face at all."""
    root = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface") / "hub")
    snapshots = root / ("models--" + model_id.replace("/", "--")) / "snapshots"
    if not (Path(model_id).exists() or any(snapshots.glob("*/*"))):
        REPORT.log("First use of this model: downloading it once, it is then kept on this Mac.")
        DOWNLOADED.add(model_id)
        return load_model(model_id)
    try:
        import huggingface_hub.constants as hub
    except ImportError:
        return load_model(model_id)
    previous = hub.HF_HUB_OFFLINE
    hub.HF_HUB_OFFLINE = True
    try:
        return load_model(model_id)
    except Exception:
        hub.HF_HUB_OFFLINE = previous        # local copy incomplete: let it download what is missing
        return load_model(model_id)
    finally:
        hub.HF_HUB_OFFLINE = previous


class Synth:
    """Thin wrapper around mlx-audio. The model is loaded once and reused."""

    def __init__(self, model_id: str, language: str, voice: str | None, speed: float, lang_code: str | None):
        try:
            from mlx_audio.tts.utils import load_model
        except ImportError:
            sys.exit("The voice models need a Mac with Apple Silicon (M1 or later): mlx-audio is not available here.")
        self.model_id = MODEL_ALIASES.get(model_id.lower(), model_id)
        self.speed, self.lang_code = speed, lang_code
        self.kwargs: dict = {}
        self.reference: Path | None = None           # a recording of the voice to imitate (Chatterbox)
        self._conds = None
        if "kokoro" in self.model_id.lower() and language.split("-")[0] not in KOKORO:
            REPORT.log(f"Warning: Kokoro has no '{language}' voice, reading with an English voice.")
        self.set_voice(voice, language)
        try:
            from importlib.metadata import version
            library = f", mlx-audio {version('mlx-audio')}"
        except Exception:
            library = ""
        REPORT.log(f"Loading {self.model_id} ({', '.join(f'{k}={v}' for k, v in self.kwargs.items())}{library})")
        self.model = load_local_first(self.model_id, load_model)
        self.sample_rate = int(getattr(self.model, "sample_rate", 0) or 24000)
        self.batch: int | None = None                # --batch: how many passages at a time, None to choose from the memory
        self.reading_by = 1                          # how many at a time in the last chapter, for its speed
        self.reading_size = 0                        # how many this Mac allows, while a chapter is read
        self.new_book()
        keep_less_memory(self.model_id)

    def new_book(self) -> None:
        """What was learned about the memory during the last book may not be true any more."""
        self.batch_limit = MAX_BATCH                 # lowered when this Mac could not follow
        self.swap_seen: float | None = None          # GB on the disk when the book began
        self.warned = False

    def passages_at_once(self) -> int:
        """How many passages to read together now: 1 when the model cannot, or when the memory is short."""
        if "voxtral" not in self.model_id.lower() or not can_read_together(self.model):
            return 1
        if self.batch:
            return min(self.batch, self.batch_limit)
        free, _ = memory_now()
        return min(batch_for(free, machine_info().get("memory_gb", 0)), self.batch_limit)

    def set_voice(self, voice: str | None, language: str) -> None:
        """Change the voice. The model stays loaded: only what is passed to it changes."""
        short, name = language.split("-")[0], self.model_id.lower()
        if "kokoro" in name:
            code = (KOKORO.get(language) or KOKORO.get(short) or KOKORO["en"])[0]
            voice = voice or default_voice(self.model_id, language)
            if re.fullmatch(r"[a-z][fm]_\w+", voice):      # a Kokoro voice carries its language: bf_emma is British
                code = voice[0]
            self.kwargs = {"voice": voice, "lang_code": self.lang_code or code, "speed": self.speed}
        elif "voxtral" in name:
            # Voxtral picks the language from the voice: fr_female, fr_male, casual_female...
            self.kwargs = {"voice": voice or default_voice(self.model_id, language)}
            if self.lang_code:
                self.kwargs["lang_code"] = self.lang_code
        elif "chatterbox" in name:
            # Chatterbox has no voice of its own: it imitates the one in a short recording.
            path = my_voice_path(voice or "")
            if not path:
                raise RuntimeError("This model reads with a voice you give it: record or choose one first.")
            if path != self.reference:
                self.reference, self._conds = path, None
            self.kwargs = {"lang_code": self.lang_code or short, "verbose": False}
            self.key = f"{self.model_id}|{short}|{path.stem}|{path.stat().st_size}"
            return
        else:
            self.kwargs = {"lang_code": self.lang_code or LANG_NAMES.get(short, "English")}
            if voice:
                self.kwargs["voice"] = voice
            if self.speed != 1.0:
                self.kwargs["speed"] = self.speed
        self.reference, self._conds = None, None
        self.key = f"{self.model_id}|{sorted(self.kwargs.items())}"

    def say(self, text: str):
        import numpy as np

        parts = []
        extra = {}
        if self.reference is not None:
            if hasattr(self.model, "prepare_conditionals"):
                if self._conds is None:              # the recording is analysed once, not for every passage
                    self._conds = self.model.prepare_conditionals(str(self.reference), 24000)
                extra = {"conds": self._conds}
            else:                                    # another version of the library: hand it the recording each time
                extra = {"ref_audio": str(self.reference)}
        for result in self.model.generate(text=text, **self.kwargs, **extra):
            parts.append(np.array(result.audio, dtype=np.float32).reshape(-1))
            self.sample_rate = int(getattr(result, "sample_rate", 0) or self.sample_rate)
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


# --------------------------------------------------------------------------
# Several passages at a time
# --------------------------------------------------------------------------
# Voxtral spends its time moving its weights through the memory: once they are there, computing one
# more passage costs little. Measured on an M6: 2.7x real time alone, 6x by 4, 7.2x by 8, 10.2x by 16.
BATCH_GAIN = {16: 3.6, 8: 2.7, 4: 2.2, 2: 1.3, 1: 1.0}
FULL_SIZE_GAIN = {16: 6.0, 8: 5.0, 4: 3.5, 2: 2.1, 1: 1.0}    # the full-size Voxtral, slowed even more by its weights
MAX_BATCH = 16
PASSAGE_GB = 0.08                # what one more passage takes while it is read: 60 MB measured
SMALL_MAC_BATCH = 4              # with 8 GB, where it has not been measured: most of the memory gain, little of the risk
MLX_RESERVE = 256 * 2**20        # what MLX may keep of the memory it has finished with. Without a limit it kept
#                                  up to 5 GB, enough to push a small Mac to its disk; with it, nothing is slower.
_mlx_reserve: list = []          # the library's own limit, put back for the models this was not measured with


def keep_less_memory(model_id: str) -> None:
    try:
        import mlx.core as mx
        measured = any(name in model_id.lower() for name in ("voxtral", "kokoro"))
        if measured:
            before = mx.set_cache_limit(MLX_RESERVE)
            if not _mlx_reserve:
                _mlx_reserve.append(before)
        elif _mlx_reserve:
            mx.set_cache_limit(_mlx_reserve.pop())
    except Exception:
        pass                                         # another version of the library: as before


def _sysctl(name: str, size: int) -> bytes | None:
    data, length = ctypes.create_string_buffer(size), ctypes.c_size_t(size)
    try:
        if ctypes.CDLL(None).sysctlbyname(name.encode(), data, ctypes.byref(length), None, ctypes.c_size_t(0)):
            return None
    except (AttributeError, OSError):
        return None
    return data.raw[: length.value]


def memory_now() -> tuple[float | None, float | None]:
    """(GB of memory available without moving anything to the disk, GB already moved there). None: unknown, not a Mac.

    Available: the free pages, and the copies of files that macOS can drop at once. The other apps' own memory is
    not: macOS can only compress it, then write it to the disk. (macOS's "memory level" counts it as free.)
    What is on the disk stays there long after the memory is free again: only its growth says something."""
    if sys.platform != "darwin":
        return None, None

    def number(name: str) -> int | None:
        raw = _sysctl(name, 8)
        return int.from_bytes(raw, "little") if raw else None
    free, files, purgeable, page = (number(f"vm.{n}") for n in (
        "page_free_count", "page_pageable_external_count", "page_purgeable_count", "pagesize"))
    available = None
    if None not in (free, files, page):
        available = (free + files + (purgeable or 0)) * page / 2**30
    if (number("kern.memorystatus_vm_pressure_level") or 1) > 1:
        available = 0.0                              # macOS itself says that it is short
    swap = _sysctl("vm.swapusage", 32)
    return available, int.from_bytes(swap[16:24], "little") / 2**30 if swap and len(swap) >= 24 else None


def batch_for(free_gb: float | None, total_gb: float) -> int:
    """How many passages fit in the free memory, the model being loaded."""
    if not free_gb or free_gb < 0 or not total_gb:
        return 1
    spare = free_gb - kept_free(total_gb)
    most = SMALL_MAC_BATCH if total_gb <= 8 else MAX_BATCH
    return next((n for n in BATCH_GAIN if n <= most and spare >= 0.3 + PASSAGE_GB * n), 1)


def kept_free(total_gb: float) -> float:
    """What is left to macOS and the other apps, in GB."""
    return max(0.8, 0.1 * total_gb)


def can_read_together(model) -> bool:
    """The parts of mlx-audio that ReadAhead puts together: another version may not have them."""
    try:
        from mlx_audio.lm.models.cache import BatchKVCache
    except ImportError:
        return False
    return (all(hasattr(BatchKVCache, x) for x in ("extend", "filter")) and hasattr(model, "audio_codebook_embeddings")
            and all(hasattr(model, x) for x in ("_encode_text", "_build_input_embeddings", "_codes_to_global_indices",
                                                "acoustic_transformer", "audio_tokenizer", "language_model")))


USING_THE_DISK = ("This Mac is short of memory for this voice and uses its disk instead, which is much slower. "
                  "Quit the other apps, or choose a lighter voice model such as Pocket TTS.")


class ReadAhead:
    """The passages of a chapter, read several at a time when the voice and the memory allow it.

    They are given back one by one in the order of the book, so what is written, saved and resumed does not
    change. A passage that goes wrong here is read again on its own, as if it had never been in a group."""

    def __init__(self, synth, texts: list[str]):
        self.synth, self.texts = synth, texts
        self.at = 0                                  # the passage asked for
        self.ready: dict[int, object] = {}           # read before its turn; None: to be read again on its own
        self.rows: list[dict] = []                   # being read now
        self.again = 0                               # came out far too long for their text, and read a second time
        if hasattr(synth, "passages_at_once"):
            self._give_back()                        # what MLX keeps from the last chapter is not in use
        self.size = synth.passages_at_once() if hasattr(synth, "passages_at_once") else 1
        # From the start of the book, not of the chapter: many small growths are seen too.
        self.swap = getattr(synth, "swap_seen", None)
        if self.swap is None:
            self.swap = memory_now()[1]
        self.stream = self._read(range(len(texts))) if self.size > 1 and len(texts) > 1 else None
        if hasattr(synth, "passages_at_once"):
            # For the speed to be remembered with it: seven passages by 16 are a reading by 4. Kept as it began, even
            # if the memory runs short on the way: this is what a reading that begins like this one takes here.
            synth.reading_by = next((n for n in BATCH_GAIN if n <= min(self.size, len(texts))), 1)
            synth.reading_size = self.size
        if self.stream:
            REPORT.log(f"   reading up to {self.size} passages at a time")

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None:
        self._stop()
        if self.again:
            REPORT.log(f"   {self.again} passage{'s' if self.again > 1 else ''} came out far too long for the text, "
                       "with words that are not in it: read again")
        if hasattr(self.synth, "passages_at_once"):
            self.synth.reading_size, self.synth.swap_seen = 0, self.swap

    def say(self):
        """The next passage, or None if the voice cannot read it."""
        i = self.at
        while i not in self.ready and self.stream is not None:
            try:
                j, audio = next(self.stream)
                self.ready[j] = audio
            except StopIteration:
                self.stream = None
            except (Stopped, KeyboardInterrupt, SystemExit):
                raise
            except Exception as e:
                self._fewer(f"{type(e).__name__}: {str(e)[:120]}")
        audio = self.ready.pop(i, None)
        self.at += 1
        if self.size <= 1:
            self._watch_memory()
        if audio is None or not len(audio):
            audio = say_safely(self.synth, self.texts[i])
        return self._second_try(self.texts[i], audio)

    def _second_try(self, text: str, audio):
        """Voxtral sometimes invents words, mostly around a very short passage: "Quatre." became nine seconds of
        made-up speech. Such a passage is read again SECOND_TRIES times and the reading of middle length is kept: "Trois."
        goes wrong one time in ten, and the shortest reading is often clipped. Any other passage is given back untouched."""
        if "voxtral" not in str(getattr(self.synth, "model_id", "")).lower() or not too_long(text, audio, self.synth.sample_rate):
            return audio
        self.again += 1
        others = []
        dice = _dice()
        try:
            for _ in range(SECOND_TRIES):
                REPORT.check_stop()
                other = self.synth.say(text)
                if other is not None and len(other):
                    others.append(other)
        except (Stopped, KeyboardInterrupt, SystemExit):
            raise
        except Exception:                            # what was read is still there
            pass
        finally:
            _dice(dice)                              # the passages after this one are read as if nothing had happened
        middle = sorted(others, key=len)[(len(others) - 1) // 2] if others else audio
        return middle if len(middle) < len(audio) else audio

    def chars_ahead(self) -> int:
        """Text already read, or partly read, but not given back yet: without it the pace looks too slow."""
        begun = sum(min(len(self.texts[r["i"]]), int(len(r["codes"]) * CHARS_PER_FRAME)) for r in self.rows)
        return begun + sum(len(self.texts[j]) for j, audio in self.ready.items() if audio is not None)

    def _stop(self) -> None:
        if self.stream is not None:
            self.stream.close()
        self.stream, self.rows = None, []

    def _fewer(self, why: str) -> None:
        """It failed, for lack of memory or because of the library: half as many, then one at a time as before."""
        self._stop()
        self.size //= 2
        self.synth.batch_limit = self.synth.reading_size = max(1, self.size)
        REPORT.log(f"   {why}. Reading {'up to ' + str(self.size) + ' passages' if self.size > 1 else 'one passage'} at a time.")
        self._give_back()
        if self.size > 1:
            self.stream = self._read([j for j in range(self.at, len(self.texts)) if j not in self.ready])

    def _room(self) -> bool:
        """One more passage would still leave macOS its share: otherwise it waits for one to finish.
        The ones just added have not taken their memory yet: MLX computes them with the next frame."""
        free, _ = memory_now()
        added = sum(not r["codes"] for r in self.rows)
        return free is None or free - PASSAGE_GB * (added + 1) >= kept_free(machine_info().get("memory_gb", 0))

    def _watch_memory(self) -> None:
        """Fewer passages at a time as soon as the memory runs short: before this Mac uses its disk as memory,
        or at the first sign that it does. The passages begun are finished; no new one takes their place."""
        free, swap = memory_now()
        total = machine_info().get("memory_gb", 0)
        if swap is None or free is None or not hasattr(self.synth, "passages_at_once"):
            return
        if self.swap is None or swap < self.swap or len(self.rows) > max(1, self.size):
            self.swap = swap                         # the last: already fewer, the passages begun before are ending
        # growth with plenty of memory left is another app's: nothing to do about it here
        on_disk = swap - self.swap > 0.1 and free < 0.25 * total
        if self.size <= 1:
            if on_disk and not self.synth.warned:
                self.synth.warned = True
                REPORT.log("   " + USING_THE_DISK)
        elif (on_disk or free < kept_free(total)) and len(self.rows) <= self.size:   # one step at a time
            self.size //= 2
            self.synth.reading_size = self.size
            if on_disk:                              # not again at the next chapter: until the end of the book
                self.synth.batch_limit = self.size
                self.swap = swap
            self._give_back()
            REPORT.log("   the memory is getting short: reading "
                       + (f"up to {self.size} passages" if self.size > 1 else "one passage") + " at a time to stay off the disk")

    @staticmethod
    def _give_back() -> None:
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass

    def _read(self, order):
        """Yields (number, audio) as soon as a passage is finished; the next one takes its place at once."""
        import mlx.core as mx
        import numpy as np
        from mlx_audio.lm.models.cache import BatchKVCache

        model, voice = self.synth.model, self.synth.kwargs["voice"]
        language, head = model.language_model.model.model, model.acoustic_transformer
        todo, self.rows = list(order), []
        rows = self.rows
        cache = hidden = None
        frames = 0
        while todo or rows:
            # not too far ahead of the passage asked for: what is read ahead is lost when the reading is stopped
            while todo and len(rows) < self.size and todo[0] < self.at + 3 * self.size and (not rows or self._room()):
                i = todo.pop(0)
                try:
                    ids = model._encode_text(self.texts[i], voice)
                except Exception:                    # nothing to say in it ("<br/>"): left out in its turn, the others go on
                    yield i, None
                    continue
                ids = mx.array(ids)[None, :]
                new = [BatchKVCache([0]) for _ in language.layers]
                last = language(ids, cache=new, input_embeddings=model._build_input_embeddings(ids, voice))[:, -1, :]
                if cache is None:
                    cache, hidden = new, last
                else:
                    for mine, its in zip(cache, new):
                        mine.extend(its)
                    hidden = mx.concatenate([hidden, last])
                rows.append({"i": i, "codes": []})
            REPORT.check_stop()
            codes = head.decode_one_frame(hidden)
            ended = [k for k, code in enumerate(codes[:, 0].tolist()) if code <= 1]
            # a passage that never ends would hold the others and fill the memory: read again on its own
            lost = [k for k, r in enumerate(rows) if k not in ended and len(r["codes"]) > 100 + 3 * len(self.texts[r["i"]])]
            if ended or lost:
                over = [(rows[k], k in lost) for k in ended + lost]
                keep = [k for k in range(len(rows)) if k not in ended and k not in lost]
                rows[:] = [rows[k] for k in keep]
                if rows:
                    for mine in cache:
                        mine.filter(mx.array(keep))
                    codes = codes[mx.array(keep)]
                else:
                    cache = hidden = None
            for r, code in zip(rows, codes):
                r["codes"].append(code)
            if rows:
                heard = model.audio_codebook_embeddings["embeddings"](model._codes_to_global_indices(codes))
                hidden = language(mx.full((len(rows), 1), model.config.audio_token_id), cache=cache,
                                  input_embeddings=heard.sum(axis=1, keepdims=True))[:, -1, :]
            if ended or lost:
                for r, bad in over:
                    audio = None if bad or not r["codes"] else np.array(
                        model.audio_tokenizer.decode(mx.stack(r["codes"])[None]).squeeze(0), dtype=np.float32)
                    yield r["i"], audio
            frames += 1
            if frames % 10 == 0:
                self._watch_memory()
            if frames % 50 == 0:
                mx.clear_cache()


SECOND_TRIES = 5                 # too long again: 4% of the titles with one more reading, 0.1% with the middle one of 5


def too_long(text: str, audio, rate: int) -> bool:
    """Did the voice say more than the text? Two seconds, plus one for every 7 characters: it says 10 to 18 a second.
    Measured on 2,364 passages of a book: none was flagged by mistake (bench/FIDELITE.md). A figure is said in several words."""
    if audio is None or not rate:
        return False
    return len(audio) / rate > 2.0 + (len(text) + 7 * sum(c.isdigit() for c in text)) / 7


def _dice(put_back: int | None = None) -> int | None:
    """Where MLX is in its random numbers, or put it back there. Its state is the seed itself, in two halves."""
    try:
        import mlx.core as mx
        if put_back is not None:
            mx.random.seed(put_back)
            return None
        high, low = mx.random.state[0].tolist()
        return high << 32 | low
    except Exception:
        return None


CHARS_PER_FRAME = 1.4            # Voxtral makes 12.5 frames a second and says about 17 characters


def build_script(chapter: Chapter, read_title: bool, language: str = "fr", plain: bool = False,
                 max_chars: int = MAX_CHARS, words: dict[str, str] | None = None, used: set[str] | None = None) -> list[tuple[str, float]]:
    """The chapter as a list of (passage to read, silence after it).

    words: how to say some names. The passages are cut before they are replaced, so the script has the same
    passages and silences with and without them. used: receives the names found in the chapter."""
    say = (lambda t: t) if plain else (lambda t: prepare_text(t, language))
    named = lambda passage, printed: say_names(passage, words or {}, in_capitals(printed) and not plain, used)
    script: list[tuple[str, float]] = []
    if read_title and chapter.named:
        title = say(spoken_title(chapter.title, language) if not plain else chapter.title).strip()
        if re.search(r"\w", title):
            title = title if re.search(r"[.!?…]$", title) else title.rstrip(".:;,—–- ") + "."
            script.append((named(title, chapter.title), PAUSE_TITLE))
    for paragraph in chapter.paragraphs:
        if not re.search(r"\w", paragraph):          # "* * *": a scene break is a longer silence, not words
            if script:
                script[-1] = (script[-1][0], max(script[-1][1], PAUSE_SCENE))
            continue
        # "— Viens ! cria-t-il. — Jamais." : another character speaks, a pause as between paragraphs
        for line in ([paragraph] if plain else re.split(DIALOGUE_TURN, paragraph)):
            chunks = [c for c in split_paragraph(say(line), max_chars) if re.search(r"\w", c)]
            for i, chunk in enumerate(chunks):
                script.append((named(chunk, line), PAUSE_PARAGRAPH if i == len(chunks) - 1 else PAUSE_SENTENCE))
    if script:                                       # the chapter ends: a longer silence before the next one
        script[-1] = (script[-1][0], max(script[-1][1], PAUSE_CHAPTER))
    return script


# A dash after the end of a sentence, before a capital: the next character speaks.
DIALOGUE_TURN = re.compile(r"(?<=[.!?…»”])\s+[—–]\s+(?=[«“\"A-ZÀ-Ý¡¿])")


def _bare_number(title: str) -> int | None:
    """8 for a title that is nothing but "8", "VIII." or "Huit". A year ("1793") is a title of its own."""
    bare = title.strip(" .:\u00a0—–-")
    if re.fullmatch(r"[1-9]\d?", bare):
        return int(bare)
    if re.fullmatch(r"[IVXL]{2,}|[IVX]", bare):
        return roman(bare)
    word = re.sub(r"[\s-]+", " ", bare).lower()
    return next((n for n in range(1, 100) if fr_number(n).replace("-", " ") == word), None)


def spoken_title(title: str, language: str = "fr") -> str:
    """A title that is only a number in roman figures ("II") is said as a number, after "Chapitre" in French:
    alone, "Huit." is too short for Voxtral, which lost its last letter 1 time in 4 or added words (bench/FIDELITE.md)."""
    if language.startswith("fr") and (n := _bare_number(title)) is not None:
        return f"Chapitre {fr_number(n)}"
    def say(part: str) -> str:
        bare = part.strip().strip(".:")
        n = roman(bare) if re.fullmatch(r"[IVXL]{2,}|[IVX]", bare) else None    # not "DIX", "C" or "M."
        if n is None:
            return part
        word = (fr_number(n) if language.startswith("fr") else str(n)).capitalize()
        return part.replace(bare, word, 1)
    return ". ".join(say(part) for part in title.split(". "))     # "Première partie. I"


def said_mark(passages: list[str]) -> str:
    return hashlib.sha256("\n".join(passages).encode("utf-8", "surrogatepass")).hexdigest()[:16]


def script_chars(script: list[tuple[str, float]]) -> int:
    return sum(len(text) for text, _ in script)


LEVEL_RMS = 0.1                 # -20 dBFS while speaking: the usual level of an audiobook
LEVEL_MAX_GAIN = 4.0            # at most 12 dB up or down: a whisper stays a whisper


def level(audio, rate: int):
    """Bring one passage to the same loudness as the others.

    The voice model makes each passage on its own, and some come out quieter than
    the rest. Only the moments with speech are measured, so a long silence does
    not count as quiet, and a click or a pop is not taken for the voice."""
    import numpy as np

    if not len(audio) or not rate:
        return audio
    frame = max(1, rate // 50)                       # 20 ms
    n = len(audio) // frame
    if not n:
        return audio
    energy = np.sqrt(np.mean(audio[: n * frame].astype(np.float64).reshape(n, frame) ** 2, axis=1))
    # speech: within 20 dB of the voice at its loudest, so pauses, breaths and a noise floor are left out
    speaking = energy > max(1e-4, 0.1 * float(np.percentile(energy, 90)))
    if not speaking.any():
        return audio
    # a pop: a short run, at most 200 ms, more than 12 dB above the typical moment of speech. A raised
    # voice lasts longer than that and is kept.
    loud = speaking & (energy > 4 * float(np.median(energy[speaking])))
    edges = np.flatnonzero(np.diff(np.r_[0, loud.astype(np.int8), 0]))
    runs = list(zip(edges[::2], edges[1::2]))
    if loud.sum() <= 0.05 * speaking.sum() and all(stop - start <= 10 for start, stop in runs):   # rare and brief
        speaking &= ~loud
    rms = float(np.sqrt(np.mean(energy[speaking] ** 2))) if speaking.any() else 0.0
    if rms < 1e-4:
        return audio
    gain = min(LEVEL_MAX_GAIN, max(1 / LEVEL_MAX_GAIN, LEVEL_RMS / rms))
    frames = np.abs(audio[: n * frame].reshape(n, frame)[speaking])
    gain = min(gain, 0.8 / max(float(np.percentile(frames, 99.9)), 1e-9))   # the voice itself stays clear of full scale
    out = audio.astype(np.float32) * gain
    over = np.abs(out) > 0.8
    if over.any():                                   # a pop is rounded off below full scale, not clipped
        out[over] = np.sign(out[over]) * (0.8 + 0.17 * np.tanh((np.abs(out[over]) - 0.8) / 0.17))
    return out.astype(np.float32)


GIVE_UP_AFTER = 3        # passages in a row the voice cannot read: then it is the voice that is broken, not the text
LAST_VOICE_ERROR: list[BaseException | None] = [None]   # why the voice last failed: said when it gives up


def say_safely(synth, text: str):
    """The passage read aloud, or None if the voice cannot read it.

    One odd sentence must not stop a whole book in the night: the passage is tried again
    (a voice in its own process restarts if it stopped), then sentence by sentence,
    leaving out only what cannot be read."""
    error: BaseException | None = None
    for _ in range(2):
        try:
            return synth.say(text)
        except (Stopped, KeyboardInterrupt, SystemExit):
            raise
        except VoiceHung as e:                       # each try would cost minutes: left out at once
            LAST_VOICE_ERROR[0] = e
            REPORT.log(f"   Left out a passage the voice got stuck on: {text[:80]}")
            return None
        except Exception as e:
            error = e
    import numpy as np

    sentences = [x for x in re.split(r"(?<=[.!?…;:»])\s+", text) if x.strip()]
    if len(sentences) > 1:
        pieces = []
        for sentence in sentences:
            try:
                pieces.append(np.asarray(synth.say(sentence), dtype=np.float32).reshape(-1))
            except (Stopped, KeyboardInterrupt, SystemExit):
                raise
            except VoiceHung as e:
                error = e
                REPORT.log(f"   Left out a sentence the voice got stuck on: {sentence[:80]}")
                break
            except Exception as e:
                error = e
                REPORT.log(f"   Left out a sentence the voice could not read: {sentence[:80]}")
        if pieces:
            return np.concatenate(pieces)
    LAST_VOICE_ERROR[0] = error
    REPORT.log(f"   Left out a passage the voice could not read ({type(error).__name__}: {str(error)[:120]}): {text[:80]}")
    return None


def voice_gave_up(failed: int) -> str:
    """Why the voice gave up, in words that say what to do: stuck, out of memory, or just unable to read."""
    last = LAST_VOICE_ERROR[0]
    if last is not None:
        REPORT.log(f"The voice gave up. Technical detail: {technical(last)}")
    why = plain_failure(last) if last is not None else ""
    if why in (VOICE_STUCK, NO_MEMORY):
        return why
    return (f"The voice could not read {failed} passages in a row. Start the queue again; if it fails "
            "at the same place, try another voice or model.")


def render_chapter(synth, script: list[tuple[str, float]], pcm: Path, tracker: Tracker | None = None, resume: bool = True,
                   between=None, said: list[str] | None = None):
    """Read one chapter into a raw audio file, passage by passage.

    said: the same passages with the corrected names, as the voice must say them.

    After every passage the position is saved next to the audio, so an
    interrupted chapter continues where it stopped instead of starting over.
    Returns (chapter seconds, seconds read in this run, sample rate)."""
    import numpy as np

    state_file = pcm.with_suffix(".json")
    key = f"{getattr(synth, 'key', '')}|{len(script)}|{script_chars(script)}"
    start, size, rate = 0, 0, 0
    levelled = True
    printed = [text for text, _ in script]
    said = said or printed

    def position(done: int) -> dict:
        """Where the reading is. The key counts characters, and "Loque" has as many as "Locke": what was really
        said so far is kept too, but only when a name was corrected in it."""
        state = {"key": key, "done": done, "bytes": size, "rate": rate or synth.sample_rate, "levelled": levelled}
        return {**state, "said": said_mark(said[:done])} if said[:done] != printed[:done] else state
    if resume and pcm.exists() and state_file.exists():
        try:
            saved = json.loads(state_file.read_text())
            if saved["key"] == key and pcm.stat().st_size >= saved["bytes"]:   # same text, same voice
                done = saved["done"]
                if saved.get("said") == (said_mark(said[:done]) if said[:done] != printed[:done] else None):
                    start, size, rate = done, saved["bytes"], saved["rate"]
                    levelled = saved.get("levelled", False)     # begun before passages were levelled: go on the same way
                else:
                    REPORT.log("   a name already read in this chapter is now said another way: the chapter starts again")
        except (ValueError, KeyError, OSError):
            pass
    if start:
        REPORT.log(f"   continuing at passage {start + 1} of {len(script)}")
        if tracker:
            tracker.skip(script_chars(script[:start]))
    new_samples = 0
    failed = 0                                       # passages in a row the voice could not read
    before_failing = (start, size)                   # where the run of failures began
    with open(pcm, "r+b" if start else "wb") as out, ReadAhead(synth, said[start:]) as voice:
        out.truncate(size)                           # drop a passage that was cut mid-write
        out.seek(size)
        for i, (text, pause) in enumerate(script[start:], start + 1):
            if between:
                between()                            # the chapter before, written meanwhile: said, or its error raised
            if tracker:
                tracker.start_clock()
            with TIMINGS.time("voice"):
                audio = voice.say()
            rate = synth.sample_rate
            if audio is None:
                if not failed:
                    before_failing = (i - 1, size)
                failed += 1
                SKIPPED.append(text)
                if failed >= GIVE_UP_AFTER or i == len(script) and failed == i:
                    # The voice is broken, not the text: the passages it just missed are read again next time.
                    done, size = before_failing
                    out.truncate(size)
                    tmp = state_file.with_suffix(".json.tmp")
                    tmp.write_text(json.dumps(position(done)))
                    tmp.replace(state_file)
                    del SKIPPED[-failed:]
                    raise ReadingError(voice_gave_up(failed))
                audio = np.zeros(0, dtype=np.float32)
            else:
                failed = 0
                LAST_VOICE_ERROR[0] = None
            if levelled and len(audio):
                with TIMINGS.time("level"):
                    audio = level(audio, rate)
            with TIMINGS.time("write"):
                data = np.concatenate([np.clip(audio, -1.0, 1.0), np.zeros(int(pause * rate), dtype=np.float32)])
                out.write((data * 32767).astype("<i2").tobytes())
                out.flush()
                size += 2 * len(data)
                new_samples += len(data)
                tmp = state_file.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(position(i)))
                tmp.replace(state_file)
            if tracker:
                tracker.add(len(text), voice.chars_ahead())
            REPORT.progress(i, len(script), size / 2 / rate / 60, tracker)
    if not rate:
        return 0.0, 0.0, 0
    return size / 2 / rate, new_samples / rate, rate


# --------------------------------------------------------------------------
# 4. Encode and package
# --------------------------------------------------------------------------
_ffmpeg: list = []


def ffmpeg_exe() -> str | None:
    """The ffmpeg already on this Mac if there is one, otherwise the copy that comes with the app."""
    if not _ffmpeg:
        found = shutil.which("ffmpeg")
        if not found:
            try:
                import imageio_ffmpeg
                found = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                found = None
        _ffmpeg.append(found)
    return _ffmpeg[0]


def audio_seconds(path: Path) -> float:
    """Length of an audio file, read from ffmpeg's own description of it."""
    out = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    found = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", out)
    if not found:
        raise RuntimeError(f"Could not read the length of {path.name}")
    h, m, sec = found.groups()
    return int(h) * 3600 + int(m) * 60 + float(sec)


AUDIO_TYPES = {".m4b": "audio/mp4", ".m4a": "audio/mp4", ".mp3": "audio/mpeg", ".wav": "audio/wav"}


def m4b_chapters(path: Path) -> list[dict]:
    """The chapter markers of an audiobook file, for the page's player: [{"title", "start"}], start in seconds.
    Empty when ffmpeg is missing or says nothing it can be read from: the whole book still plays."""
    exe = ffmpeg_exe()
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "-hide_banner", "-i", str(path)], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=20).stderr
    except (OSError, subprocess.TimeoutExpired):
        return []
    found = re.finditer(r"Chapter #\d+:\d+: start (\d+(?:\.\d+)?), end \d+(?:\.\d+)?(?:[ \t]*\n\s*Metadata:[ \t]*\n\s*title\s*: ([^\n]*))?", out)
    return [{"title": (m.group(2) or "").strip() or str(k), "start": float(m.group(1))} for k, m in enumerate(found, 1)]


def run_ffmpeg(command: list[str]) -> None:
    """ffmpeg, with a full disk turned into the error that says so: ffmpeg only says it in its own words."""
    # its own session: Ctrl+C or a closed Terminal stops the reading, not the chapter being written meanwhile
    # (an exception in this thread still stops it: subprocess.run kills its process then)
    done = subprocess.run(command, capture_output=True, start_new_session=True)
    if done.returncode:
        if b"No space left on device" in done.stderr:
            raise OSError(errno.ENOSPC, "No space left on device")
        sys.stderr.write(done.stderr.decode(errors="replace"))
        raise subprocess.CalledProcessError(done.returncode, command, stderr=done.stderr)


def encode(pcm: Path, rate: int, target: Path, tags: dict[str, str], keep_old: bool = False) -> None:
    """Raw audio -> final file. The raw file and its saved position are removed once the file is complete.
    keep_old: the file it replaces goes to the Trash, and only once the new one is ready."""
    tmp = target.with_name(".tmp-" + target.name)
    if target.suffix == ".wav":
        import numpy as np
        import soundfile as sf

        try:
            sf.write(str(tmp), np.fromfile(pcm, dtype="<i2"), rate, subtype="PCM_16", format="WAV")
        except BaseException as e:
            full = shutil.disk_usage(tmp.parent).free < 1_000_000    # measured before the half-written file goes
            tmp.unlink(missing_ok=True)
            if full and not isinstance(e, (KeyboardInterrupt, OSError)):
                raise OSError(errno.ENOSPC, "No space left on device") from e
            raise
    else:
        codec = ["-c:a", "aac", "-b:a", "64k"] if target.suffix == ".m4a" else ["-c:a", "libmp3lame", "-q:a", "5"]
        meta = [x for k, v in tags.items() if v for x in ("-metadata", f"{k}={v}")]
        fmt = "mp4" if target.suffix == ".m4a" else "mp3"
        try:
            run_ffmpeg([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "s16le", "-ar", str(rate), "-ac", "1", "-i", str(pcm),
                        *codec, *meta, "-f", fmt, str(tmp)])
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    if keep_old and target.exists():
        to_trash(target)
    tmp.replace(target)                              # a half-written file is never left behind
    pcm.unlink()
    pcm.with_suffix(".json").unlink(missing_ok=True)


def on_battery() -> bool:
    """The Mac runs on its battery (macOS pmset): it can then sleep, or run out, during the night."""
    if sys.platform != "darwin":
        return False
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "'Battery Power'" in out


_warned_battery: list[bool] = []


@contextmanager
def keep_awake():
    """Stop the Mac from going to sleep while a book is being read (macOS caffeinate).

    caffeinate keeps it awake on battery too, but nothing keeps a Mac awake with its lid
    closed: the reading then waits until it wakes. Said once, when the Mac is on battery."""
    proc = None
    if sys.platform == "darwin" and shutil.which("caffeinate"):
        proc = subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(os.getpid())])
        if not _warned_battery and on_battery():
            _warned_battery.append(True)
            REPORT.log("This Mac is on battery. To read through the night, plug it in and leave the lid open: "
                       "a closed Mac goes to sleep, and the reading waits until it wakes.")
    try:
        yield
    finally:
        if proc:
            proc.terminate()


def book_tags(book: Book) -> dict[str, str]:
    """The audiobook's tags. ffmpeg's mp4 writer drops keys it does not know ("series"), so the series goes
    into the standard ones players read: show, grouping "Name #2" and episode_id. The album stays the
    title: a series there would merge the volumes into one album."""
    tags = {"title": book.title, "artist": book.author, "album_artist": book.author, "album": book.title,
            "genre": "Audiobook", "date": book.year}
    if book.series:
        tags.update(show=book.series, grouping=f"{book.series} #{book.volume}" if book.volume else book.series,
                    episode_id=book.volume, track=book.volume if book.volume.isdigit() else "")   # trkn holds whole numbers only
    if book.summary:
        short = book.summary if len(book.summary) <= 255 else _cut(book.summary, 255)
        tags.update(comment=book.summary, description=short, synopsis=book.summary)   # desc is limited to 255 characters
    return {k: v for k, v in tags.items() if v}


def build_m4b(files: list[tuple[str, Path]], target: Path, book: Book, cover: Path | None = None) -> None:
    """Join the chapter files into one audiobook file with chapter markers."""
    def esc(s: str) -> str:
        return re.sub(r"([=;#\\\n])", r"\\\1", s)

    tmp_target = target.with_name(".tmp-" + target.name)   # a good file is only replaced by a complete one
    meta = [";FFMETADATA1", *(f"{k}={esc(v)}" for k, v in book_tags(book).items())]
    start = 0
    with tempfile.TemporaryDirectory() as tmp:
        listing = Path(tmp) / "list.txt"
        lines = []
        for title, f in files:
            end = start + int(audio_seconds(f) * 1000)
            meta += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={start}", f"END={end}", f"title={esc(title)}"]
            start = end
            quoted = str(f.resolve()).replace("'", "'\\''")
            lines.append(f"file '{quoted}'")
        listing.write_text("\n".join(lines), encoding="utf-8")
        meta_file = Path(tmp) / "meta.txt"
        meta_file.write_text("\n".join(meta), encoding="utf-8")
        base = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-i", str(meta_file)]
        try:
            done = False
            if cover and cover.exists():             # the cover shows up in audiobook players
                with_cover = subprocess.run([*base, "-i", str(cover), "-map_metadata", "1", "-map", "0:a", "-map", "2:v", "-c", "copy",
                                             "-disposition:v:0", "attached_pic", "-f", "mp4", str(tmp_target)], capture_output=True)
                done = with_cover.returncode == 0
                if b"No space left on device" in with_cover.stderr:
                    raise OSError(errno.ENOSPC, "No space left on device")
            if not done:
                run_ffmpeg([*base, "-map_metadata", "1", "-map", "0:a", "-c", "copy", "-f", "mp4", str(tmp_target)])
            tmp_target.replace(target)
        finally:
            tmp_target.unlink(missing_ok=True)


# --------------------------------------------------------------------------
# 5. Command line
# --------------------------------------------------------------------------
def parse_selection(spec: str | None, total: int) -> list[int]:
    if not spec:
        return list(range(1, total + 1))
    chosen: set[int] = set()
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        lo, hi = int(a), int(b or a)
        chosen.update(range(lo, hi + 1))
    return sorted(n for n in chosen if 1 <= n <= total)


def safe_name(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r'[\\/:*?"<>|\x00-\x1f]', " ", text)).strip()[:80].strip() or "untitled"


def pick_format(wanted: str) -> str:
    if wanted != "wav" and not ffmpeg_exe():
        REPORT.log("ffmpeg not found: writing WAV files, no audiobook file (install it with: brew install ffmpeg).")
        return "wav"
    return wanted


# Pocket TTS (Kyutai) runs on the CPU and needs PyTorch. To keep its libraries from
# ever clashing with the main ones, it runs in its own small process with its own
# environment, created by uv on first use. Text goes in, raw audio comes back.
POCKET = {"fr": ("french_24l", "estelle"), "en": ("english", "alba"), "de": ("german_24l", "juergen"),
          "es": ("spanish_24l", "lola"), "it": ("italian_24l", "giovanni"), "pt": ("portuguese_24l", "rafael")}
POCKET_WORKER = r"""
import json, os, sys
proto = os.fdopen(os.dup(1), "wb")      # keep the real output for audio...
os.dup2(2, 1)                           # ...and send anything the libraries print to the log
from pocket_tts import TTSModel
model = TTSModel.load_model(language=sys.argv[1])
name, voice = sys.argv[2], model.get_state_for_audio_prompt(sys.argv[2])
proto.write((json.dumps({"rate": int(model.sample_rate)}) + "\n").encode()); proto.flush()
for line in sys.stdin:
    job = json.loads(line)
    try:
        if job.get("voice") and job["voice"] != name:      # another voice of the same model: no reload
            voice = model.get_state_for_audio_prompt(job["voice"]); name = job["voice"]
        audio = model.generate_audio(voice, job["text"]).detach().cpu().numpy().astype("<f4").reshape(-1)
    except Exception as e:                                 # say what went wrong and stay ready for the next passage
        proto.write((json.dumps({"error": f"{type(e).__name__}: {e}"}) + "\n").encode()); proto.flush()
        continue
    proto.write((json.dumps({"samples": int(audio.size)}) + "\n").encode()); proto.write(audio.tobytes()); proto.flush()
"""


# Kyutai TTS 1.6B (French and English) through Kyutai's own MLX code. It needs an older
# version of MLX than the other models, one more reason to give it its own environment.
KYUTAI_VOICES = {"fr": "cml-tts/fr/10087_11650_000028-0002_enhanced.wav",
                 "en": "expresso/ex03-ex01_happy_001_channel1_334s.wav"}
KYUTAI_WORKER = r"""
import json, os, sys
proto = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)
import mlx.core as mx
import numpy as np
import sentencepiece
from moshi_mlx import models
from moshi_mlx.models.tts import DEFAULT_DSM_TTS_REPO, DEFAULT_DSM_TTS_VOICE_REPO, TTSModel
from moshi_mlx.utils.loaders import hf_get

mx.random.seed(299792458)
raw_config = hf_get("config.json", DEFAULT_DSM_TTS_REPO)
with open(hf_get(raw_config), "r") as f:
    raw_config = json.load(f)
mimi_weights = hf_get(raw_config["mimi_name"], DEFAULT_DSM_TTS_REPO)
moshi_weights = hf_get(raw_config.get("moshi_name", "model.safetensors"), DEFAULT_DSM_TTS_REPO)
tokenizer = hf_get(raw_config["tokenizer_name"], DEFAULT_DSM_TTS_REPO)
lm_config = models.LmConfig.from_config_dict(raw_config)
lm_config.transformer.max_seq_len = lm_config.transformer.context
model = models.Lm(lm_config)
model.set_dtype(mx.bfloat16)
model.load_pytorch_weights(str(moshi_weights), lm_config, strict=True)
text_tokenizer = sentencepiece.SentencePieceProcessor(str(tokenizer))
audio_tokenizer = models.mimi.Mimi(models.mimi_202407(lm_config.generated_codebooks))
audio_tokenizer.load_pytorch_weights(str(mimi_weights), strict=True)
tts = TTSModel(model, audio_tokenizer, text_tokenizer, voice_repo=DEFAULT_DSM_TTS_VOICE_REPO, temp=0.6, cfg_coef=1,
               max_padding=8, initial_padding=2, final_padding=2, padding_bonus=0, raw_config=raw_config)
cfg = None
no_text = no_prefix = True
if tts.valid_cfg_conditionings:
    cfg, tts.cfg_coef, no_text, no_prefix = tts.cfg_coef, 1.0, False, False
name = sys.argv[2]
attributes = [tts.make_condition_attributes([tts.get_voice_path(name)] if tts.multi_speaker else [], cfg)]
proto.write((json.dumps({"rate": int(tts.mimi.sample_rate)}) + "\n").encode()); proto.flush()
for line in sys.stdin:
    job = json.loads(line)
    if job.get("voice") and job["voice"] != name and tts.multi_speaker:
        try:
            attributes = [tts.make_condition_attributes([tts.get_voice_path(job["voice"])], cfg)]; name = job["voice"]
        except Exception as e:
            proto.write((json.dumps({"error": f"{type(e).__name__}: {e}"}) + "\n").encode()); proto.flush()
            continue
    chunks = []
    def on_frame(frame):
        if (frame == -1).any():
            return
        pcm = tts.mimi.decode_step(frame[:, :, None])
        chunks.append(np.array(mx.clip(pcm[0, 0], -1, 1)))
    tts.mimi.reset_state()
    tts.generate([tts.prepare_script([job["text"]])], attributes,
                 cfg_is_no_prefix=no_prefix, cfg_is_no_text=no_text, on_frame=on_frame)
    audio = (np.concatenate(chunks, -1) if chunks else np.zeros(0)).astype("<f4").reshape(-1)
    proto.write((json.dumps({"samples": int(audio.size)}) + "\n").encode()); proto.write(audio.tobytes()); proto.flush()
"""


class WorkerSynth:
    """A model that lives in its own process and environment. Text goes in, raw audio comes back.

    If the process stops, it is started again at the next passage; if it stops answering,
    it is stopped after a while instead of holding the whole night."""

    def __init__(self, label: str, key: str, worker: str, packages: list[str], argv: list[str]):
        self.label, self._key, self.default_voice = label, key, argv[-1]
        self._packages, self._argv = packages, argv
        self.proc = None
        self.set_voice(None)
        self._dir = tempfile.mkdtemp(prefix="book2audio-worker-")
        self._script = Path(self._dir) / "worker.py"
        self._script.write_text(worker)
        self._command()                              # no uv: said now, before anything is read
        REPORT.log(f"Loading {label} ({', '.join(argv)}). The first use installs it and downloads the model.")
        try:
            self._start()
        except BaseException:
            shutil.rmtree(self._dir, ignore_errors=True)    # never started: nobody will close it
            raise

    def _command(self) -> list[str]:
        uv = shutil.which("uv")
        if not uv:
            sys.exit(f"{self.label} needs uv to install itself (https://docs.astral.sh/uv/).")
        with_args = [x for name in self._packages for x in ("--with", name)]
        return [uv, "run", "--no-project", "--python", "3.12", *with_args, "python", "-u", str(self._script), *self._argv]

    def _start(self, limit: float | None = None) -> None:
        # its own process group: uv starts python as a child, and both must go when it is stopped
        self.proc = subprocess.Popen(self._command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
                                     start_new_session=True)
        # the first start installs and downloads, so it has no time limit; a restart has one
        self.sample_rate = int(self._header(None if limit is None else time.monotonic() + limit)["rate"])

    def set_voice(self, voice: str | None, language: str = "") -> None:
        self.voice = voice or self.default_voice
        self.key = self._key.format(voice=self.voice)

    def _read(self, size: int, deadline: float | None, line: bool = False) -> bytes:
        """Bytes from the process, giving up at the deadline. A line ends at its newline."""
        import select

        fd, data = self.proc.stdout.fileno(), bytearray()
        while len(data) < size and not (line and data.endswith(b"\n")):
            wait = None if deadline is None else deadline - time.monotonic()
            if wait is not None and (wait <= 0 or not select.select([fd], [], [], wait)[0]):
                self._kill()
                raise VoiceHung(f"{self.label} did not answer for {int(WORKER_TIMEOUT // 60)} minutes: it will be started again.")
            part = os.read(fd, 1 if line else min(size - len(data), 1 << 20))
            if not part:
                break
            data += part
        return bytes(data)

    def _header(self, deadline: float | None) -> dict:
        line = self._read(1 << 16, deadline, line=True)
        if not line.strip():
            try:                                     # how it ended, before it is stopped for good below
                code = self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                code = None
            self._kill()                             # so that the next passage starts a new one
            if code in (-9, 137):                    # killed outright, not by us: what macOS does when memory runs out
                raise MemoryError(f"{self.label} was stopped by macOS, most likely for lack of memory.")
            raise VoiceCouldNotStart(f"{self.label} stopped.")
        header = json.loads(line)
        if header.get("error"):
            raise RuntimeError(header["error"])
        return header

    def say(self, text: str):
        import numpy as np

        if self.proc is None or self.proc.poll() is not None:
            REPORT.log(f"   {self.label} had stopped: starting it again.")
            self._start(2 * WORKER_TIMEOUT)
        deadline = time.monotonic() + WORKER_TIMEOUT + len(text)
        try:
            self.proc.stdin.write((json.dumps({"text": text, "voice": self.voice}) + "\n").encode())
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            self._kill()
            raise RuntimeError(f"{self.label} stopped.")
        size = 4 * int(self._header(deadline)["samples"])
        data = self._read(size, deadline)
        if len(data) < size:
            self._kill()
            raise RuntimeError(f"{self.label} stopped in the middle of a passage.")
        return np.frombuffer(data, dtype="<f4").copy()

    def _kill(self) -> None:
        """Stop the process and its children, and wait for it, so that the next passage starts a new one."""
        import signal

        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            self.proc.kill()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        for pipe in (self.proc.stdin, self.proc.stdout):
            try:
                pipe.close()
            except (OSError, ValueError, AttributeError):
                pass

    def close(self) -> None:
        if self.proc is not None:
            self._kill()
        shutil.rmtree(self._dir, ignore_errors=True)


WORKER_TIMEOUT = 300     # seconds a voice in its own process may stay silent on one passage (plus one per character)


def worker_synth(model: str, language: str, voice: str | None) -> WorkerSynth:
    short = language.split("-")[0]
    if model == "pocket":
        name = (POCKET.get(short) or POCKET["en"])[0]
        voice = voice or default_voice(model, language)
        # tokenizers 1.x dropped get_vocab_size, which pocket-tts 4.0.1 still calls while allowing any later version
        return WorkerSynth("Pocket TTS", "pocket|" + name + "|{voice}", POCKET_WORKER, ["pocket-tts", "tokenizers<1"],
                           [name, voice])
    voice = voice or default_voice(model, language)
    return WorkerSynth("Kyutai TTS", "kyutai|{voice}", KYUTAI_WORKER, ["moshi_mlx==0.2.12", "numpy", "sentencepiece"],
                       [short, voice])


WORKER_MODELS = ("pocket", "kyutai")

_synth_cache: dict = {}


def default_model(language: str) -> str:
    """The best model this machine can run for this language (see recommend)."""
    return recommend(language)["recommended"]


def make_synth(args, language: str):
    """The model stays loaded between two jobs, whatever the voice. Only one is kept in memory."""
    key = synth_key(args, language)
    model = key[0]
    if key not in _synth_cache:
        for old in _synth_cache.values():
            if hasattr(old, "close"):
                old.close()
        _synth_cache.clear()
        import gc
        gc.collect()                                 # give the previous model's memory back first
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass
        _synth_cache[key] = (worker_synth(model.lower(), language, args.voice) if model.lower() in WORKER_MODELS
                             else Synth(model, language, args.voice, args.speed, args.lang_code))
    synth = _synth_cache[key]
    synth.set_voice(args.voice, language)
    if hasattr(synth, "passages_at_once"):
        synth.batch = getattr(args, "batch", None)
        synth.new_book()
    return synth


# How fast each model reads, in "times real time", counted on the text: 900 characters are a minute, as in
# the estimates that use it. (A voice says a little more than that in a minute, so counting its audio made
# every estimate too long.) Voxtral's are for one passage at a time. The starting values were measured on a
# MacBook Pro M6; each real run on this machine replaces them, so estimates become its own.
DEFAULT_SPEEDS = {"voxtral": 1.1, "voxtral-4bit": 3.1, "pocket": 6.8, "kokoro": 24.0}
# Measured on a MacBook Pro M1 with 8 GB, about 7 times slower for Pocket: an 8 GB Mac starts from
# these, so that its first estimate is not a night too short.
SMALL_MAC_SPEEDS = {"pocket": 0.7, "voxtral-4bit": 0.4, "kokoro": 2.4, "voxtral": 0.3}
SPEEDS_FILE = Path.home() / "Audiobooks" / ".reading-speeds.json"
OLD_SPEEDS = ".speeds.json"                          # counted on the audio: used until this Mac measures again


def saved_speeds(path: Path) -> dict:
    try:
        return {k: v for k, v in json.loads(path.read_text()).items() if isinstance(v, (int, float)) and v > 0}
    except (OSError, ValueError, AttributeError):
        return {}


def load_speeds(machine: dict | None = None, batch: int | None = None) -> dict:
    """The speed to expect from each model on this Mac now, with as many passages at a time as it would read."""
    machine = machine or machine_info()
    small = 0 < machine.get("memory_gb", 0) <= 8         # memory as a rough sign of an entry-level chip
    base = dict(SMALL_MAC_SPEEDS) if small else {**SMALL_MAC_SPEEDS, **DEFAULT_SPEEDS}
    known = {**saved_speeds(SPEEDS_FILE.with_name(OLD_SPEEDS)), **saved_speeds(SPEEDS_FILE)}
    speeds = {**base, **{k: v for k, v in known.items() if " x" not in k}}
    for model, gain in (("voxtral", FULL_SIZE_GAIN), ("voxtral-4bit", BATCH_GAIN)):
        n = expected_batch(model, machine, batch)
        if n > 1 or speed_name(model, 1) not in known:
            measured = [k for k in gain if k > 1 and speed_name(model, k) in known]
            if measured:
                near = min(measured, key=lambda k: abs(k.bit_length() - n.bit_length()))
                speeds[model] = round(known[speed_name(model, near)] * gain[n] / gain[near], 2)
            elif n > 1 and not small:                    # on a small Mac the gain is not known: promise nothing
                speeds[model] = round(speeds[model] * gain[n], 2)
    return speeds


def speed_name(model: str, batch: int) -> str:
    """A speed is remembered with the number of passages read at a time: "voxtral-4bit x16"."""
    name = model_name(model) if model_name(model) in MODELS else model
    return f"{name} x{batch}" if batch > 1 else name


_expected: dict = {}                                 # (model, loaded, memory) -> (when, passages at a time)


def expected_batch(model: str, machine: dict, batch: int | None = None) -> int:
    """How many passages at a time this model would read now, loaded or not. Kept a few minutes while it is
    not reading: the free memory moves all the time, the time announced must not."""
    loaded = {model_name(key[0]): synth for key, synth in list(_synth_cache.items())}
    synth = loaded.get(model)
    if synth is not None and getattr(synth, "reading_size", 0):
        return synth.reading_size
    if batch:
        return batch
    key = (model, synth is not None, machine.get("memory_gb", 0))
    when, n = _expected.get(key, (0.0, 0))
    if not n or time.time() - when > 300:
        if hasattr(synth, "passages_at_once"):
            n = synth.passages_at_once()
        else:                                        # the model loaded now, if any, is dropped before this one loads
            free, _ = memory_now()
            free = free and free + sum(MODELS.get(m, {}).get("need", 0) for m in loaded) - MODELS[model]["need"]
            n = batch_for(free, machine.get("memory_gb", 0))
        _expected[key] = (time.time(), n)
    return n


def save_speed(model: str, speed: float) -> None:
    known = saved_speeds(SPEEDS_FILE)
    # halfway from the last measure: one night where the Mac slept does not ruin the estimate
    before = known.get(model)
    known[model] = round((before + speed) / 2 if isinstance(before, (int, float)) and before > 0 else speed, 2)
    try:
        SPEEDS_FILE.parent.mkdir(parents=True, exist_ok=True)
        SPEEDS_FILE.write_text(json.dumps(known))
    except OSError:
        pass


LOAD_FILE = Path.home() / "Audiobooks" / ".load_times.json"


def load_times() -> dict:
    """How long each model took to get ready on this Mac, the last time: shown while it loads."""
    try:
        return json.loads(LOAD_FILE.read_text())
    except (OSError, ValueError):
        return {}


def save_load_time(model: str, seconds: float) -> None:
    known = load_times()
    # A shorter load replaces the last one at once (a first use also installed and downloaded);
    # a longer one only moves it halfway, so one slow load does not spoil the next estimate.
    old = known.get(model)
    known[model] = round(seconds if old is None or seconds < old else (old + seconds) / 2)
    try:
        LOAD_FILE.parent.mkdir(parents=True, exist_ok=True)
        LOAD_FILE.write_text(json.dumps(known))
    except OSError:
        pass


def synth_key(args, language: str) -> tuple:
    model = args.model or default_model(language)
    return (model, language.split("-")[0], args.speed, args.lang_code)    # the voice is not part of it: it can change


def default_voice(model: str, language: str) -> str:
    """The voice a model reads with when none is chosen: Synth.set_voice and worker_synth use it too."""
    short, name = language.split("-")[0], model.lower()
    if name == "pocket":
        return (POCKET.get(short) or POCKET["en"])[1]
    if name == "kyutai":
        return KYUTAI_VOICES.get(short) or KYUTAI_VOICES["en"]
    name = MODEL_ALIASES.get(name, name).lower()
    if "kokoro" in name:
        return (KOKORO.get(language) or KOKORO.get(short) or KOKORO["en"])[1]
    if "voxtral" in name:
        return VOXTRAL.get(short, "casual_female")
    return ""


def model_name(model: str) -> str:
    """The page's short name of a model: the command line's full id and the page's alias compare equal."""
    return next((alias for alias, full in MODEL_ALIASES.items() if full.lower() == model.lower()), model.lower())


def reading_lang(language: str) -> str:
    """The language of a reading key: its two letters. The region changes nothing in the sound once the voice is
    chosen (a Kokoro voice carries its own: bf_emma is British), and the command line writes "fr-fr" where the page
    writes "fr": the same reading must be told the same on both sides."""
    return (language or "").lower().split("-")[0]


def same_reading(made, key: dict) -> bool:
    """Whether a chapter recorded with `made` was read as `key` would read it. Records written before the language
    was cut to two letters ("fr-fr") still compare equal."""
    return isinstance(made, dict) and ({**made, "lang": reading_lang(str(made.get("lang", "")))}
                                       == {**key, "lang": reading_lang(key.get("lang", ""))})


def reading_key(args, language: str) -> dict:
    """What makes a chapter sound the way it does. Chapters made with another key are not mixed in one book."""
    model = args.model or default_model(language)
    voice = getattr(args, "voice", None) or default_voice(model, language)
    key = {"model": model_name(model), "voice": voice, "lang": reading_lang(language),
           "speed": float(args.speed or 1.0), "lang_code": args.lang_code or ""}
    path = my_voice_path(voice) if "chatterbox" in MODEL_ALIASES.get(key["model"], key["model"]) else None
    if path:
        key["ref"] = path.stat().st_size          # a voice recorded again under the same name is another voice
    return key


MADE_WITH = ".made-with.json"                    # in a book's folder: the reading key of each finished chapter file


def _made_record(out_dir: Path) -> dict:
    try:
        record = json.loads((out_dir / MADE_WITH).read_text())
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def load_made_with(out_dir: Path) -> dict[str, dict]:
    files = _made_record(out_dir).get("files")
    return {k: v for k, v in files.items() if isinstance(v, dict)} if isinstance(files, dict) else {}


def load_read_again(out_dir: Path) -> set[int]:
    """Chapters moved to the Trash for another voice and not read again yet: a Stop must not lose them."""
    again = _made_record(out_dir).get("again")
    return {n for n in again if isinstance(n, int) and not isinstance(n, bool)} if isinstance(again, list) else set()


def load_said(out_dir: Path) -> dict[str, dict[str, str]]:
    """The corrected names each finished chapter file was read with. Not in its reading key: another key sends
    the whole book to the Trash, which a name must never do."""
    said = _made_record(out_dir).get("words")
    return {k: clean_words(v) for k, v in said.items()} if isinstance(said, dict) else {}


def save_made_with(out_dir: Path, files: dict[str, dict], again: set[int] | None = None,
                   said: dict[str, dict[str, str]] | None = None) -> None:
    if again is None:
        again = load_read_again(out_dir)
    if said is None:
        said = load_said(out_dir)
    said = {k: v for k, v in said.items() if v and k in files}
    tmp = out_dir / (MADE_WITH + ".tmp")
    tmp.write_text(json.dumps({"version": 1, "files": files, "again": sorted(again), **({"words": said} if said else {})},
                              ensure_ascii=False, indent=1))
    tmp.replace(out_dir / MADE_WITH)


WORDS_FILE = ".pronunciation.json"               # in a book's folder: how to say its names, {"Locke": "Loque"}


def load_words(folder: Path) -> dict[str, str]:
    try:
        saved = json.loads((folder / WORDS_FILE).read_text(encoding="utf-8"))
        return clean_words(saved.get("words"))
    except (OSError, ValueError, AttributeError):
        return {}


def save_words(folder: Path, book: Book, words: dict[str, str]) -> dict[str, str]:
    """Kept with the book, with what it takes to offer them for the other volumes of its series."""
    words = clean_words(words)
    if not words:
        (folder / WORDS_FILE).unlink(missing_ok=True)
        return words
    folder.mkdir(parents=True, exist_ok=True)
    claim_folder(folder, book)
    tmp = folder / (WORDS_FILE + ".tmp")
    tmp.write_text(json.dumps({"version": 1, "title": book.title, "author": book.author, "series": book.series, "words": words},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(folder / WORDS_FILE)
    return words


def _plain_words(text) -> list[str]:
    """"Lynch, Scott" and "Scott Lynch" are one author, "L'Assassin Royal" and "L’assassin royal" one series."""
    text = unicodedata.normalize("NFD", str(text or "").lower())
    return sorted(re.findall(r"[^\W_]+", "".join(c for c in text if not unicodedata.combining(c))))


def words_of_other_volumes(book: Book, folder: Path, words: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """The corrections made for other books of the same series, or of the same author (few ebooks name their series),
    for the names that are in this book and not corrected yet. Returns them with the titles they come from."""
    author, series = _plain_words(book.author), _plain_words(book.series)
    found = []
    for path in {p for root in (Path.home() / "Audiobooks", folder.parent) for p in root.glob(f"*/{WORDS_FILE}")}:
        try:
            other = json.loads(path.read_text(encoding="utf-8"))
            its_author, its_series = _plain_words(other.get("author")), _plain_words(other.get("series"))
            same_author = bool(author) and author == its_author
            same_series = bool(series) and series == its_series and (same_author or not author or not its_author)
            if path.parent != folder and (same_series or same_author):
                found.append((not same_series, -path.stat().st_mtime, str(other.get("title") or path.parent.name), clean_words(other.get("words"))))
        except (OSError, ValueError, AttributeError):
            continue
    offered: dict[str, str] = {}
    titles: list[str] = []
    text = None
    for _, _, title, its in sorted(found, key=lambda f: f[:3]):      # the series first, then the last corrected
        its = {n: s for n, s in its.items() if n not in words and n not in offered}
        if its and text is None:
            text = "\n".join(p for c in book.chapters for p in [c.title, *c.paragraphs])
        used: set[str] = set()
        say_names(text or "", its, used=used)
        if used:
            offered.update({n: s for n, s in its.items() if n in used})
            titles.append(title)
    return offered, titles


def read_the_old_way(book: Book, out_dir: Path, language: str, args, words: dict[str, str], fmt: str = "m4a") -> list[int]:
    """The finished chapters whose names are not said as they would be now: corrected, or corrected otherwise, since."""
    said = load_said(out_dir)
    if not words and not said:
        return []
    old = []
    for n, chapter in enumerate(book.chapters, 1):
        path = chapter_target(out_dir, n, chapter, fmt)
        if path.exists() and said.get(path.name, {}) != words_in(chapter, language, args, words):
            old.append(n)
    return old


def words_in(chapter: Chapter, language: str, args, words: dict[str, str]) -> dict[str, str]:
    """The corrections that change something in this chapter."""
    used: set[str] = set()
    if any(say_names(t, words, heading=True) != t for t in [chapter.title, *chapter.paragraphs]):     # quick: most have none
        build_script(chapter, not args.no_titles, language, args.plain, words=words, used=used)
    return {n: s for n, s in words.items() if n in used}


def to_trash(path: Path) -> None:
    """Hours of audio stay recoverable: into the Trash, or deleted if the Trash cannot take it (another disk)."""
    trash = Path.home() / ".Trash"
    try:
        trash.mkdir(exist_ok=True)
        dest = trash / path.name
        if dest.exists():
            dest = trash / f"{path.stem} {time.strftime('%H.%M.%S')}{path.suffix}"
        os.replace(path, dest)
    except OSError:
        path.unlink(missing_ok=True)


FRONT_MATTER = re.compile(r"^(copyright|page de copyright|pr[ée]sentation|(ouvrages |livres )?du m[êe]me auteur|des m[êe]mes auteurs|"
                          r"chez le m[êe]me [ée]diteur|dans la m[êe]me collection|table( des mati[èe]res)?|sommaire|d[ée]dicace|"
                          r"[ée]pigraphe|exergue|remerciements|mentions l[ée]gales|(premi[èe]re |quatri[èe]me |4e )?(de )?couverture|"
                          r"identit[ée]|page de titre|titre|faux[- ]titre|[àa] propos (de l['’]auteur|du livre|de ce livre|de l['’][ée]diteur)|"
                          r"l['’]auteur|biographie( de l['’]auteur)?|cr[ée]dits?|colophon|isbn|"
                          r"title page|half title|cover|back cover|contents|table of contents|also by.*|other books by.*|praise for.*|"
                          r"about the (author|publisher|book)|dedication|epigraph|acknowledg(e)?ments|copyright page|credits)$", re.I)
# Pages at the back of the book, which can be long: they are never part of the story.
BACK_MATTER = re.compile(r"^(achev[ée] d['’]imprimer|achev[ée] de num[ée]riser|num[ée]risation|d[ée]p[ôo]t l[ée]gal|"
                         r"notes?( et r[ée]f[ée]rences)?|notes de fin|bibliographie|glossaire|lexique|index|"
                         r"r[ée]sum[ée]|quatri[èe]me de couverture|note de l['’][ée]diteur|"
                         r"endnotes|bibliography|glossary|references|r[ée]f[ée]rences|sources|"
                         r"dans la m[êe]me s[ée]rie|du m[êe]me auteur.*)$", re.I)
PUBLISHER = re.compile(r"ISBN|d[ée]p[ôo]t l[ée]gal|©|tous droits (de .{0,40})?r[ée]serv[ée]s|all rights reserved", re.I)


def _title_key(title: str) -> str:
    return re.sub(r"[\s.:;]+$", "", title.strip())


def is_front_matter(chapter: Chapter) -> bool:
    """Pages nobody wants read aloud: copyright, table of contents, other titles, notes, index..."""
    title = _title_key(chapter.title)
    return bool(BACK_MATTER.match(title)) or chapter.chars < 4500 and bool(FRONT_MATTER.match(title))


def keep_chapters(chapters: list[Chapter], min_chars: int) -> list[Chapter]:
    """Leave out the short pages before the book starts and after it ends (cover, title page,
    copyright), but never a short chapter of the story itself: a prologue, a letter, an epilogue."""
    def words(c: Chapter) -> bool:
        return bool(re.search(r"[^\W\d_]", "".join(c.paragraphs)))
    def story(c: Chapter) -> bool:
        """Long enough, and not the title, copyright and dedication pages run together: once the
        publisher's lines and the short ones around them are set aside, too little is left."""
        if c.named or c.chars < min_chars or not PUBLISHER.search(" ".join(c.paragraphs)):
            return c.chars >= min_chars
        return sum(len(p) for p in c.paragraphs if len(p) >= 120 and not PUBLISHER.search(p)) >= min_chars
    long = [i for i, c in enumerate(chapters) if story(c)]
    if not long:                                     # poems, short stories: every piece is short, but not the book
        kept = [c for c in chapters if words(c) and not is_front_matter(c) and not PUBLISHER.search(" ".join(c.paragraphs))]
        return kept if sum(c.chars for c in kept) >= min_chars else []
    first, last = long[0], long[-1]
    return [c for i, c in enumerate(chapters)
            if story(c) or c.chars and words(c)
            and (first < i < last or c.named and c.chars >= min(150, min_chars) and not is_front_matter(c)
                 and not PUBLISHER.search(" ".join(c.paragraphs)))]


def outside_story(chapters: list[Chapter]) -> set[int]:
    """The numbers (from 1) of the pages before the story starts and after it ends that nobody
    wants read aloud: copyright, contents, notes, index... A chapter in the middle of the book
    is part of the story, whatever its title."""
    extra = [is_front_matter(c) for c in chapters]
    story = [i for i, e in enumerate(extra) if not e]
    if not story:
        return set()
    return {i + 1 for i, e in enumerate(extra) if e and (i < story[0] or i > story[-1])}


def file_key(path: Path) -> str:
    """A short hash of the file's bytes ("" if it cannot be read). Not hashlib.file_digest: Python 3.11 only."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
    except OSError:
        return ""
    return h.hexdigest()[:16]


MARKER = ".book2audio.json"                          # in a book's folder: which book it belongs to (hidden in Finder)
OLD_CHAPTER = re.compile(r"^\d{2,} - .+\.(m4a|mp3|wav)$")


def claim_folder(out: Path, book: Book) -> None:
    """Mark a folder of ~/Audiobooks as this book's. Never rewrites a mark, and leaves a folder chosen with -o as it is."""
    if not book.key or out.parent != Path.home() / "Audiobooks" or (out / MARKER).exists():
        return
    try:
        (out / MARKER).write_text(json.dumps({"key": book.key, "title": book.title, "author": book.author}, ensure_ascii=False))
    except OSError:
        pass


def folder_owner(folder: Path, book: Book) -> bool | None:
    """True: this book's folder. False: another book's, or it may be (never written over). None: free."""
    if not folder.is_dir():
        return None
    try:
        key = json.loads((folder / MARKER).read_text()).get("key")
        if book.key and isinstance(key, str):
            return key == book.key
    except (OSError, ValueError, AttributeError):
        pass                                         # no mark, or a damaged one: look at what the folder holds
    source = next(folder.glob(".source.*"), None)    # made by the page before the mark existed
    if source is not None:
        return file_key(source) == book.key
    # made by the command line before the mark existed: its chapter files are this book's only if their names all are,
    # and if the book named in their tags is this one. Names alone are not enough ("Chapitre 1" is in many books):
    # when the tags cannot tell, the folder counts as another book's, so that no audio is ever written over.
    chapters = sorted(p.name for p in folder.iterdir() if OLD_CHAPTER.match(p.name))
    if not chapters:
        return None
    mine = {chapter_target(folder, n, c, ext).name for n, c in enumerate(book.chapters, 1) for ext in ("m4a", "mp3", "wav")}
    if not set(chapters) <= mine:
        return False
    tags = next((t for name in chapters if (t := audio_tags(folder / name))), None)
    return bool(tags and book.author and tags.get("album", "").strip() == book.title.strip()
                and tags.get("artist", "").strip() == book.author.strip())


def audio_tags(path: Path) -> dict[str, str]:
    """The tags of an audio file (album, artist...), read by ffmpeg. Empty when there are none or they cannot be read."""
    try:
        done = subprocess.run([ffmpeg_exe(), "-v", "error", "-i", str(path), "-f", "ffmetadata", "-"],
                              capture_output=True, timeout=30)
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        return {}
    if done.returncode:
        return {}
    tags: dict[str, str] = {}
    unescape = lambda t: re.sub(r"\\(.)", r"\1", t, flags=re.S)          # a backslash escapes = ; # \ and a line end
    for line in re.findall(r"(?:\\.|[^\\\n])+", done.stdout.decode("utf-8", errors="replace"), flags=re.S):
        if line.startswith("["):                     # a chapter or a stream: only the file's own tags
            break
        pair = re.fullmatch(r"((?:\\.|[^\\=])*)=(.*)", line, flags=re.S)
        if pair and not line.startswith((";", "#")):
            tags.setdefault(unescape(pair[1]).lower(), unescape(pair[2]))
    return tags


def default_out(book: Book, reserved: dict[str, str] | None = None) -> Path:
    """~/Audiobooks/<title>, unless another book holds it: then <title> - <author>, then <title> (<hash>).
    `reserved`: folders already promised to other open books (folder -> their key)."""
    root = Path.home() / "Audiobooks"
    base = safe_name(book.title)
    names = [base]
    if book.author:
        names.append(safe_name(f"{base} - {book.author}"))
    if book.key:
        names.append(f"{base[:70].strip()} ({book.key[:6]})")
    names = list(dict.fromkeys(names))               # a title cut at 80 characters may make two names the same
    for name in names:                               # a folder already holding this book: carry on there
        if folder_owner(root / name, book) is True:
            return root / name
    reserved = reserved or {}

    def free(p: Path) -> bool:
        return folder_owner(p, book) is None and reserved.get(str(p), book.key) == book.key
    for name in names:
        if free(root / name):
            return root / name
    n = 2                                            # every name taken: hardly ever happens
    while not free(root / f"{names[-1]} {n}") and folder_owner(root / f"{names[-1]} {n}", book) is not True:
        n += 1
    return root / f"{names[-1]} {n}"


def m4b_name(title: str, out_dir: Path) -> str:
    """The audiobook is named like its folder ("Tome 1 - Dupont.m4b"), so two books never share a name in iCloud."""
    base = safe_name(title)
    # the names default_out gives: <title>, <title> - <author>, and <title cut at 70> (<key>), with a number at worst
    mine = out_dir.parent == Path.home() / "Audiobooks" and (
        out_dir.name.startswith(base) or re.fullmatch(re.escape(base[:70].strip()) + r" \([0-9a-f]{6}\)( \d+)?", out_dir.name))
    return (out_dir.name if mine else base) + ".m4b"


def chapter_target(out_dir: Path, n: int, chapter: Chapter, fmt: str) -> Path:
    return out_dir / f"{n:02d} - {safe_name(chapter.title)}.{fmt}"


def run_preview(book: Book, chapter_number: int, language: str, args, out_dir: Path) -> Path:
    """About one minute of one chapter, to judge the voice."""
    fmt = pick_format(args.format)
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = sample_of(book, chapter_number)
    target = out_dir / f"preview.{fmt}"
    pcm = out_dir / ".tmp-preview.pcm"
    script = build_script(sample, not args.no_titles, language, args.plain, words=load_words(out_dir))
    synth = start_voice(args, language)
    _, _, rate = render_chapter(synth, script, pcm, Tracker(script_chars(script)), resume=False)
    encode(pcm, rate, target, {"title": "Preview"})
    REPORT.log(f"Preview written to {target}")
    return target


def name_sentence(book: Book, name: str) -> str:
    """A sentence of the book with this name in it. A voice says a word alone badly, and not as it will in the book."""
    best = ""
    for text in (p for c in book.chapters for p in c.paragraphs):
        if say_names(text, {name: "\x00"}) == text:
            continue
        for sentence in re.split(r"(?<=[.!?…»])\s+(?=[«“\"—–A-ZÀ-Ý])", text):
            if "\x00" in say_names(sentence, {name: "\x00"}) and len(sentence) <= 200:
                if 30 <= len(sentence) <= 110:
                    return sentence
                best = best if best and abs(len(best) - 70) <= abs(len(sentence) - 70) else sentence
    return best or name + "."


def run_name(name: str, sentence: str, words: dict[str, str], language: str, args, target: Path) -> None:
    """One name, in a sentence of the book, as the voice will say it."""
    target.parent.mkdir(parents=True, exist_ok=True)
    script = build_script(Chapter("", [sentence]), False, language, args.plain, words=words)
    synth = start_voice(args, language)
    pcm = target.with_name(f".tmp-{target.stem}.pcm")
    _, _, rate = render_chapter(synth, script, pcm, None, resume=False)
    encode(pcm, rate, target, {"title": name})


# The voices offered for each model and language: (id for the model, name shown, short note).
def _kokoro(*ids: str) -> list[tuple[str, str, str]]:
    accent = {"a": ", American", "b": ", British"}
    return [(v, v[3:].capitalize(), ("Woman" if v[1] == "f" else "Man") + accent.get(v[0], "")) for v in ids]


def _voxtral(*ids: str) -> list[tuple[str, str, str]]:
    return [(v, "Woman" if v.endswith("female") else "Man", "" if re.match(r"[a-z]{2}_", v) else v.split("_")[0].capitalize())
            for v in ids]


# Pocket TTS ships 27 voices. Six are offered per language: the one recorded in that language, then five
# of the original English voices, which keep a foreign accent outside English (heard in French).
POCKET_ENGLISH = {"alba": "Woman", "cosette": "Woman", "fantine": "Woman", "marius": "Man", "javert": "Man", "jean": "Man"}
POCKET_NATIVE = {"estelle": "Woman", "lola": "Woman", "juergen": "Man", "giovanni": "Man", "rafael": "Man"}


def _pocket(code: str, first: str) -> list[tuple[str, str, str]]:
    if code == "en":
        return [(v, v.capitalize(), who + (", default" if v == first else "")) for v, who in POCKET_ENGLISH.items()]
    others = [(v, v.capitalize(), f"{who}, foreign accent") for v, who in list(POCKET_ENGLISH.items())[:6] if v != "jean"]
    return [(first, first.capitalize(), f"{POCKET_NATIVE[first]}, {LANG_NAMES_UI[code]}, default")] + others


LANG_NAMES_UI = {"fr": "French", "de": "German", "es": "Spanish", "it": "Italian", "pt": "Portuguese"}
_VOX = {**{code: _voxtral(f"{code}_female", f"{code}_male") for code in ("fr", "es", "de", "it", "pt", "nl", "hi")},
        "en": _voxtral("neutral_female", "neutral_male", "casual_female", "casual_male", "cheerful_female"),
        "ar": _voxtral("ar_male")}
VOICE_CATALOG = {
    "voxtral-4bit": _VOX,
    "voxtral": _VOX,
    "kyutai": {code: [(voice, "Kyutai voice", "Default")] for code, voice in KYUTAI_VOICES.items()},
    "pocket": {code: _pocket(code, default) for code, (_, default) in POCKET.items()},
    "kokoro": {
        "fr": _kokoro("ff_siwis"),
        "en": _kokoro("af_heart", "af_bella", "af_nicole", "af_sarah", "af_aoede", "af_kore", "af_nova", "af_sky",
                      "am_michael", "am_adam", "am_fenrir", "am_puck", "am_echo", "am_eric", "am_liam", "am_onyx",
                      "bf_emma", "bf_isabella", "bf_alice", "bf_lily", "bm_george", "bm_fable", "bm_lewis", "bm_daniel"),
        "es": _kokoro("ef_dora", "em_alex"),
        "it": _kokoro("if_sara", "im_nicola"),
        "pt": _kokoro("pf_dora", "pm_alex"),
        "hi": _kokoro("hf_alpha", "hf_beta", "hm_omega", "hm_psi"),
        "ja": _kokoro("jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro", "jm_kumo"),
        "zh": _kokoro("zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi", "zm_yunjian", "zm_yunxi", "zm_yunxia", "zm_yunyang"),
    },
}

# What every voice says in its sample: the same two sentences, so that only the voice differs.
SAMPLE_TEXT = {
    "fr": ("Bonjour, je suis l'une des voix de Book to Audio.",
           "Je lis vos livres numériques à voix haute, chapitre après chapitre, pour que vous puissiez les écouter où vous voulez."),
    "en": ("Hello, I am one of the voices of Book to Audio.",
           "I read your ebooks aloud, chapter by chapter, so you can listen to them wherever you like."),
    "es": ("Hola, soy una de las voces de Book to Audio.",
           "Leo tus libros electrónicos en voz alta, capítulo a capítulo, para que puedas escucharlos donde quieras."),
    "de": ("Hallo, ich bin eine der Stimmen von Book to Audio.",
           "Ich lese Ihre E-Books laut vor, Kapitel für Kapitel, damit Sie sie hören können, wo immer Sie möchten."),
    "it": ("Ciao, sono una delle voci di Book to Audio.",
           "Leggo i tuoi ebook ad alta voce, capitolo dopo capitolo, così puoi ascoltarli dove vuoi."),
    "pt": ("Olá, sou uma das vozes do Book to Audio.",
           "Leio os seus livros digitais em voz alta, capítulo a capítulo, para que os possa ouvir onde quiser."),
    "nl": ("Hallo, ik ben een van de stemmen van Book to Audio.",
           "Ik lees je e-books hardop voor, hoofdstuk voor hoofdstuk, zodat je ernaar kunt luisteren waar je maar wilt."),
    "hi": ("नमस्ते, यह Book to Audio की आवाज़ों में से एक है।",
           "यह ऐप आपकी ई-किताबें अध्याय दर अध्याय पढ़कर सुनाता है, ताकि आप उन्हें कहीं भी सुन सकें।"),
    "ar": ("مرحباً، أنا أحد أصوات Book to Audio.",
           "أقرأ كتبك الإلكترونية بصوت عالٍ، فصلاً بعد فصل، لتستمع إليها أينما شئت."),
    "ja": ("こんにちは、Book to Audio の声のひとつです。",
           "電子書籍を一章ずつ読み上げますので、お好きな場所でお聴きいただけます。"),
    "zh": ("你好，我是 Book to Audio 的声音之一。",
           "我会一章一章地朗读你的电子书，让你随时随地都能收听。"),
}
VOICE_DIR = Path.home() / "Audiobooks" / ".voices"       # samples are made once on this Mac, then kept


MY_VOICES = VOICE_DIR / "mine"                           # recordings given by the user, never sent anywhere


def my_voices() -> list[dict]:
    rows = []
    for path in sorted(MY_VOICES.glob("*.wav")) if MY_VOICES.is_dir() else []:
        try:
            name = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["name"]
        except Exception:
            name = path.stem
        rows.append({"id": path.stem, "name": name})
    return rows


def my_voice_path(voice_id: str) -> Path | None:
    path = MY_VOICES / f"{voice_id}.wav"
    return path if re.fullmatch(r"[a-z0-9-]+", voice_id or "") and path.is_file() else None


def save_my_voice(name: str, data: bytes, ext: str) -> dict:
    """Keep a recording as a voice: mono, 24 kHz, 30 seconds at most. The model listens to the first 10."""
    import unicodedata
    name = " ".join(name.split())[:40] or "My voice"
    base = re.sub(r"[^a-z0-9]+", "-", unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()).strip("-") or "voice"
    slug, n = base, 2
    while (MY_VOICES / f"{slug}.wav").exists():
        slug, n = f"{base}-{n}", n + 1
    MY_VOICES.mkdir(parents=True, exist_ok=True)
    source = MY_VOICES / f".tmp-{slug}.{re.sub(r'[^a-z0-9]', '', ext.lower()) or 'bin'}"
    target = MY_VOICES / f"{slug}.wav"
    source.write_bytes(data)
    try:
        done = subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(source), "-vn", "-ac", "1", "-ar", "24000",
                               "-t", "30", str(target)], capture_output=True, text=True)
        if done.returncode != 0 or not target.exists():
            raise ValueError("This file is not a recording that can be read.")
        seconds = audio_seconds(target)
        if seconds < 5:
            raise ValueError(f"This recording lasts {seconds:.0f} seconds. 10 to 20 seconds of speech work best.")
    except Exception:
        target.unlink(missing_ok=True)
        raise
    finally:
        source.unlink(missing_ok=True)
    target.with_suffix(".json").write_text(json.dumps({"name": name, "seconds": round(seconds, 1)}, ensure_ascii=False), encoding="utf-8")
    return {"id": slug, "name": name}


def delete_my_voice(voice_id: str) -> None:
    path = my_voice_path(voice_id)
    if not path:
        return
    path.unlink(missing_ok=True)
    path.with_suffix(".json").unlink(missing_ok=True)
    for sample in VOICE_DIR.glob(f"clone--*--{voice_id}.*"):
        sample.unlink(missing_ok=True)


def voice_stem(model: str, language: str, voice: str) -> str:
    """The file name of a voice sample, without its extension."""
    name = re.sub(r"[^A-Za-z0-9]+", "-", voice.rsplit("/", 1)[-1].removesuffix(".wav")).strip("-")
    return f"{model}--{language.split('-')[0]}--{name}"


def voice_samples() -> dict[str, Path]:
    """The samples already made, by stem."""
    if not VOICE_DIR.is_dir():
        return {}
    return {p.stem: p for p in VOICE_DIR.iterdir() if p.suffix in (".m4a", ".wav") and not p.name.startswith(".")}


# Samples already made for the main models are published with the project: the page plays them
# straight away, without loading any model. Each one is fetched the first time it is played.
SAMPLES_URL = os.environ.get("BOOK2AUDIO_SAMPLES_URL", "https://raw.githubusercontent.com/alexandre-darmon/book2audio/main/voices/")
_published: dict[str, str] = {}                          # stem -> file name


def load_published() -> None:
    """The list of published samples. Without a network there are simply none."""
    import urllib.request
    try:
        names = json.loads(urllib.request.urlopen(SAMPLES_URL + "index.json", timeout=6).read())
        _published.update({Path(n).stem: Path(n).name for n in names if re.fullmatch(r"[\w.-]+\.(m4a|wav)", str(n))})
    except Exception:
        pass


def fetch_published(stem: str) -> Path | None:
    import urllib.request
    name = _published.get(stem)
    if not name:
        return None
    try:
        data = urllib.request.urlopen(SAMPLES_URL + name, timeout=15).read()
    except Exception:
        _published.pop(stem, None)                   # not reachable: the page will offer to create it on this Mac
        return None
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = VOICE_DIR / (".tmp-" + name)
    tmp.write_bytes(data)
    tmp.replace(VOICE_DIR / name)
    return VOICE_DIR / name


def run_all_voice_samples(args) -> None:
    """Every voice of every model that fits this Mac, in French and English (or --lang, --model).
    With -o, the samples are also copied to that folder with their list: this is what gets published."""
    languages = [args.lang.split("-")[0].lower()] if args.lang else ["fr", "en"]
    models = [args.model] if args.model else [m for m in MODELS if m != "kyutai" and model_fit(m) != "no"]
    for model in models:
        for language in languages:
            rows = VOICE_CATALOG.get(model, {}).get(language, [])
            todo = [v for v, _, _ in rows if voice_stem(model, language, v) not in voice_samples()]
            if todo:
                REPORT.log(f"{MODEL_LABELS.get(model, model)}, {LANGUAGES.get(language, language)}: {len(todo)} sample(s) to make")
                run_voice_samples(model, language, todo, args)
    done = voice_samples()
    REPORT.log(f"{len(done)} samples in {VOICE_DIR}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for path in done.values():
            shutil.copy2(path, args.out / path.name)
        (args.out / "index.json").write_text(json.dumps(sorted(p.name for p in done.values()), indent=1) + "\n")
        REPORT.log(f"Copied to {args.out}, with index.json")


def run_voice_samples(model: str, language: str, voices: list[str], args) -> None:
    """One short sample per voice. The model is loaded once for all of them."""
    short = language.split("-")[0]
    first, second = SAMPLE_TEXT.get(short) or SAMPLE_TEXT["en"]
    script = [(first, PAUSE_PARAGRAPH), (second, 0.0)]
    fmt = "wav" if pick_format("m4a") == "wav" else "m4a"
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    names = {v: name for v, name, _ in VOICE_CATALOG.get(model, {}).get(short, [])}
    names.update({v["id"]: v["name"] for v in my_voices()} if model == "clone" else {})
    label = MODEL_LABELS.get(model, model)
    for k, voice in enumerate(voices):
        stem = voice_stem(model, short, voice)
        REPORT.voices(k, len(voices), label, stem)
        try:
            synth = start_voice(argparse.Namespace(**{**vars(args), "model": model, "voice": voice}), short)
            pcm = VOICE_DIR / f".tmp-{stem}.pcm"
            _, _, rate = render_chapter(synth, script, pcm, None, resume=False)
            encode(pcm, rate, VOICE_DIR / f"{stem}.{fmt}", {"title": f"{names.get(voice, voice)} ({label})", "artist": "book2audio"})
        except (Stopped, KeyboardInterrupt, SystemExit):
            raise
        except Exception as e:                       # one voice that fails must not stop the others
            REPORT.voices(k, len(voices), f"{label}, {names.get(voice, voice)}", stem, f"{type(e).__name__}: {e}"[:160])
            worker = next(iter(_synth_cache.values()), None)
            if isinstance(worker, WorkerSynth):
                try:
                    worker.proc.wait(timeout=0.5)
                    worker.close()
                    _synth_cache.clear()             # its process died: a fresh one starts for the next voice
                except subprocess.TimeoutExpired:
                    pass                             # still alive: only this voice failed
    REPORT.voices(len(voices), len(voices), label, "")


# What each model needs while it reads: memory in GB (model plus working room), and whether it uses the
# Apple Silicon GPU. Memory figures are estimates, refined as people report their own machines.
MODELS = {
    "voxtral-4bit": {"label": "Voxtral 4-bit", "need": 3.5, "gpu": True, "langs": "fr en es de it pt nl ar hi"},
    "voxtral": {"label": "Voxtral", "need": 9.0, "gpu": True, "langs": "fr en es de it pt nl ar hi"},
    "kyutai": {"label": "Kyutai TTS", "need": 5.0, "gpu": True, "langs": "fr en"},
    "pocket": {"label": "Pocket TTS", "need": 1.5, "gpu": False, "langs": "fr en de es it pt"},
    "kokoro": {"label": "Kokoro", "need": 1.5, "gpu": True, "langs": "en fr es it pt hi ja zh"},
    # Never picked automatically: it needs a recording first. Its memory figure is an estimate.
    "clone": {"label": "Your own voice", "need": 4.0, "gpu": True, "langs": "fr en es de it pt nl hi ar ja zh"},
}
MODEL_LABELS = {k: v["label"] for k, v in MODELS.items()}
# Voxtral 4-bit comes first wherever it speaks the language: it is the model confirmed on a real Mac.
PREFERENCE = {"fr": ["voxtral-4bit", "voxtral", "pocket", "kokoro"], "en": ["voxtral-4bit", "kokoro", "pocket", "voxtral"]}
LANGUAGES = {"fr": "French", "en": "English", "es": "Spanish", "de": "German", "it": "Italian", "pt": "Portuguese",
             "nl": "Dutch", "hi": "Hindi", "ar": "Arabic", "ja": "Japanese", "zh": "Chinese"}
_machine: dict = {}


def machine_info() -> dict:
    """The chip and the memory of this computer."""
    if _machine:
        return _machine
    import platform

    chip, memory = platform.processor() or platform.machine(), 0.0
    try:
        if sys.platform == "darwin":
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or chip
            memory = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip()) / 2**30
        else:
            memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (OSError, ValueError):
        pass
    _machine.update(chip=chip, memory_gb=round(memory), cores=os.cpu_count() or 1,
                    apple_silicon=sys.platform == "darwin" and platform.machine() == "arm64")
    return _machine


def model_fit(model: str, machine: dict | None = None) -> str:
    """'fits', 'tight' or 'no'. The rule keeps 20% of the memory free, plus 4 GB for macOS and other apps."""
    machine = machine or machine_info()
    spec = MODELS.get(model)
    if not spec or not machine.get("memory_gb"):
        return "fits"                                # unknown model or machine: do not block anything
    if spec["gpu"] and not machine.get("apple_silicon"):
        return "no"
    room = machine["memory_gb"] * 0.8
    return "fits" if spec["need"] <= room - 4 else "tight" if spec["need"] <= room - 2 else "no"


def recommend(language: str, machine: dict | None = None) -> dict:
    """Which models suit this machine for this language, and the one to pick."""
    machine = machine or machine_info()
    short = language.split("-")[0]
    speeds = load_speeds(machine)
    rows = []
    for model, spec in MODELS.items():
        fit = model_fit(model, machine)
        rows.append({"model": model, "label": spec["label"], "fit": fit, "speaks": short in spec["langs"].split(),
                     "where": "GPU" if spec["gpu"] else "CPU", "need_gb": spec["need"], "speed": speeds.get(model)})
    order = PREFERENCE.get(short) or [m for m, v in MODELS.items() if short in v["langs"].split()] or PREFERENCE["en"]
    order = [m for m in order if m != "clone"]
    usable = {r["model"]: r for r in rows if r["speaks"]}
    best = next((m for m in order if m in usable and usable[m]["fit"] == "fits"), None) \
        or next((m for m in order if m in usable and usable[m]["fit"] == "tight"), None) or "pocket"
    return {"chip": machine["chip"], "memory_gb": machine["memory_gb"], "models": rows, "recommended": best, "order": order}


def print_check(language: str) -> None:
    r = recommend(language)
    print(f"This computer: {r['chip']}, {r['memory_gb']} GB of memory")
    print(f"For books in '{language}':")
    words = {"fits": "fits", "tight": "tight, close other apps", "no": "does not fit"}
    for row in r["models"]:
        if row["speaks"]:
            speed = f"about {row['speed']}x real time" if row["speed"] else "speed not measured yet"
            star = "  <- recommended" if row["model"] == r["recommended"] else ""
            print(f"  {row['label']:14s} {row['where']}  needs ~{row['need_gb']} GB  {words[row['fit']]:24s} {speed}{star}")


def compare_list(language: str) -> list[str]:
    short = language.split("-")[0]
    wanted = ["voxtral", "voxtral-4bit", "kyutai", "pocket"] if short == "fr" else ["kokoro", "voxtral-4bit", "kyutai", "pocket"]
    return [m for m in wanted if short in MODELS[m]["langs"].split() and model_fit(m) != "no"]


def sample_of(book: Book, chapter_number: int) -> Chapter:
    """About one minute from the start of a chapter."""
    first = book.chapters[chapter_number - 1]
    sample, size = Chapter(first.title), 0
    for p in first.paragraphs:
        sample.paragraphs.append(p)
        size += len(p)
        if size > 900:
            break
    return sample


# A short text written for this purpose, free to use, that touches what a narrator must get right:
# titles, abbreviations, a century, a clock time, dialogue, a question, an exclamation.
DEMO = {
    "fr": Chapter("Chapitre III", [
        "Le train de 7 h 12 entra en gare avec onze minutes de retard. M. Lambert replia son journal, consulta sa montre, "
        "puis regarda Mme Roche, qui dormait encore contre la vitre.",
        "— Nous arrivons, dit-il doucement.",
        "Elle ouvrit les yeux — lentement, comme on remonte d'un puits — et sourit.",
        "— Déjà ? J'ai rêvé que nous étions revenus au XIXe siècle. Il y avait des fiacres, des becs de gaz, etc. "
        "Vous portiez un chapeau ridicule !",
        "— Je n'en doute pas.",
        "Dehors, la pluie avait cessé. Sur le quai n° 4, un enfant courait après un ballon rouge, et personne, "
        "absolument personne, ne semblait pressé.",
    ]),
    "en": Chapter("Chapter III", [
        "The 7:12 train pulled in eleven minutes late. Mr. Lambert folded his newspaper, checked his watch, "
        "and looked at Mrs. Roche, still asleep against the window.",
        "“We're here,” he said quietly.",
        "She opened her eyes - slowly, like someone climbing out of a well - and smiled.",
        "“Already? I dreamed we had gone back to the nineteenth century. There were cabs, gas lamps, etc. "
        "You were wearing a ridiculous hat!”",
        "“I don't doubt it.”",
        "Outside, the rain had stopped. On platform 4, a child was chasing a red ball, and nobody, "
        "absolutely nobody, seemed to be in a hurry.",
    ]),
}


def best_for(model: str) -> str:
    """The Macs a model suits, from the same memory rule as the recommendation."""
    sizes = [8, 16, 24, 32]
    fits = {gb: model_fit(model, {"memory_gb": gb, "apple_silicon": True}) for gb in sizes}
    ok = next((gb for gb in sizes if fits[gb] == "fits"), None)
    tight = next((gb for gb in sizes if fits[gb] == "tight"), None)
    if ok is None:
        return "more than 32 GB"
    text = f"{ok} GB and up"
    return f"{tight} GB if other apps are closed, {text}" if tight and tight < ok else text


def write_benchmark(rows: list[dict], language: str, out_dir: Path, prefix: str) -> Path:
    machine = machine_info()
    lines = [f"# Benchmark ({language})", "",
             f"Measured on: {machine['chip']}, {machine['memory_gb']} GB of memory, on {time.strftime('%Y-%m-%d')}.",
             "Same text for every model, about one minute of audio. Speed includes the model's warm-up.", "",
             "| Model | Listen | Speed here | Characters per second | Runs on | Memory needed | Suits a Mac with |",
             "|---|---|---|---|---|---|---|"]
    for row in rows:
        spec = MODELS.get(row["model"], {})
        if row.get("file"):
            lines.append(f"| {row['label']} | [{row['file']}]({row['file']}) | {row['speed']}x real time | {row['chars_s']} | "
                         f"{'GPU' if spec.get('gpu') else 'CPU'} | about {spec.get('need', '?')} GB | {best_for(row['model'])} |")
        else:
            lines.append(f"| {row['label']} | failed here | | | | | |")
    lines += ["", "How to read it: 2x real time means one hour of audio takes half an hour to create.",
              "Memory figures are estimates. Quality is for your ears: listen to the files.", ""]
    target = out_dir / f"BENCHMARK-{prefix.split('-')[-1]}.md"
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def run_demo(args) -> None:
    """Read the built-in sample (or --demo-text) with every model that fits, for the README."""
    language = (args.lang or "fr").lower()
    short = language.split("-")[0]
    if args.demo_text:
        blocks = [_clean(b) for b in re.split(r"\n\s*\n", Path(args.demo_text).read_text(encoding="utf-8")) if _clean(b)]
        sample = Chapter(blocks[0], blocks[1:]) if len(blocks) > 1 else Chapter("", blocks)
    else:
        sample = DEMO.get(short) or DEMO["en"]
    in_repo = (Path.cwd() / "book2audio.py").exists()
    out_dir = args.out or (Path.cwd() / "demo" if in_repo else Path.home() / "Audiobooks" / "demo")
    if not sample.title:
        args.no_titles = True
    rows = run_compare(sample, language, args, out_dir, [args.model] if args.model else None, prefix=f"demo-{short}")
    for row in rows:                                 # a small video of the waveform, the only audio GitHub plays inline
        if row["file"].endswith(".m4a"):
            audio = out_dir / row["file"]
            video = audio.with_suffix(".mp4")
            done = subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(audio), "-filter_complex",
                                   "color=c=0x0a0a0c:s=1280x320:r=25[bg];[0:a]showwaves=s=1280x320:mode=cline:rate=25:colors=0x8C52EE[w];"
                                   "[bg][w]overlay=shortest=1,format=yuv420p[v]", "-map", "[v]", "-map", "0:a",
                                   "-c:v", "libx264", "-preset", "fast", "-c:a", "copy", "-movflags", "+faststart", str(video)],
                                  capture_output=True)
            if done.returncode != 0:
                video.unlink(missing_ok=True)
    report = write_benchmark(rows, language, out_dir, f"demo-{short}")
    print("\n" + report.read_text(encoding="utf-8"))
    print(f"Files and {report.name} are in {out_dir}")


def run_compare(sample: Chapter, language: str, args, out_dir: Path, models: list[str] | None = None,
                prefix: str = "compare") -> list[dict]:
    """Read the same one-minute passage with several models, and time each one on this machine."""
    fmt = pick_format(args.format)
    out_dir.mkdir(parents=True, exist_ok=True)
    script = build_script(sample, not args.no_titles, language, args.plain, words=load_words(out_dir))
    results: list[dict] = []
    for model in models or compare_list(language):
        row = {"model": model, "label": MODEL_LABELS.get(model, model), "file": "", "error": ""}
        results.append(row)
        REPORT.compare(results, model)
        REPORT.log(f"=== {row['label']} ===")
        try:
            opts = argparse.Namespace(**{**vars(args), "model": model, "voice": None})
            lang = "en" if model == "kokoro" and language.startswith("en") else language
            started = time.time()
            synth = start_voice(opts, lang)
            row["load_s"] = round(time.time() - started, 1)
            pcm = out_dir / f".tmp-{prefix}-{model}.pcm"
            started = time.time()
            audio_s, _, rate = render_chapter(synth, script, pcm, Tracker(script_chars(script)), resume=False)
            row["compute_s"] = round(time.time() - started, 1)
            row["audio_s"] = round(audio_s, 1)
            row["speed"] = round(audio_s / max(row["compute_s"], 0.1), 2)
            save_speed(speed_name(model, getattr(synth, "reading_by", 1)),
                       script_chars(script) / CHARS_PER_SECOND / max(row["compute_s"], 0.1))
            row["chars_s"] = round(script_chars(script) / max(row["compute_s"], 0.1), 1)
            target = out_dir / f"{prefix}-{model}.{fmt}"
            encode(pcm, rate, target, {"title": f"{row['label']}"})
            row["file"] = target.name
            REPORT.log(f"{row['label']}: {row['audio_s']} s of audio in {row['compute_s']} s = {row['speed']}x real time "
                       f"({row['chars_s']} characters per second), model loaded in {row['load_s']} s")
        except Stopped:
            raise
        except KeyboardInterrupt:
            raise
        except BaseException as e:                   # one model failing must not hide the others
            row["error"], detail = plain_failure(e), failure_detail(e)
            REPORT.log(f"{row['label']} failed: {row['error']}" + (f" Technical detail: {detail}" if detail else ""))
        REPORT.compare(results, "")
    REPORT.log(f"Listen to the {prefix}-*.{fmt} files in {out_dir}")
    return results


BYTES_PER_SECOND = {"m4a": 8000, "mp3": 16000, "wav": 48000}
PCM_BYTES_PER_SECOND = 48000                         # the raw audio of the chapter being read, before it is encoded
DISK_FULL = "The disk is full. Free up some space, then start the queue again: everything read so far is kept."
# What a failure means for the reader, and what to do. The page has each one in French: same text, word for word.
NO_MEMORY = ("This Mac ran out of memory for this voice. Quit the other apps, then try again: everything read so far is kept. "
             "If it happens again, choose a lighter voice model.")
NO_NETWORK = ("The voice model could not be downloaded. Check that this Mac is connected to the internet, then try again. "
              "It is downloaded only once.")
VOICE_DID_NOT_START = ("The voice could not start. Restart book2audio, then try again: everything read so far is kept. "
                       "If it fails again, choose another voice model.")
VOICE_STUCK = ("The voice got stuck several times in a row. Restart book2audio, then try again: it goes on where it stopped. "
               "If it gets stuck at the same place, choose another voice or model.")
NO_FFMPEG = ("A part of book2audio that writes the audio files (ffmpeg) is missing. Install book2audio again, as the first "
             "time, then try again: everything read so far is kept.")
BOOK_UNREADABLE = ("This book file could not be opened: it may be damaged or protected (DRM). Try another copy of the book, "
                   "ideally an EPUB without DRM.")
BOOK_GONE = "The copy of this book that book2audio keeps is missing. Remove the book from the queue, then drop it again."
SOMETHING_WENT_WRONG = ("An unexpected problem stopped this book. Try again: everything read so far is kept. If it fails "
                        "again, restart book2audio, then try another voice model.")
NO_TEXT = ("No readable text found in this book: it is protected (DRM) or made of scanned images. Use an EPUB without DRM, "
           "or a PDF whose text can be selected.")


def size_text(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{max(1, round(n / 1e6))} MB"


def space_needed(chars_todo: int, chars_biggest: int, chars_book: int, fmt: str, m4b: bool,
                 per_minute: int = 60 * CHARS_PER_SECOND) -> int:
    """Bytes a reading needs on the disk: the chapter files left, the raw audio of the
    longest chapter while it is read, the audiobook file, and some room to spare.
    per_minute: characters the voice reads in a minute. A quick voice changes nothing: better too much room than too little."""
    seconds = lambda chars: chars / min(CHARS_PER_SECOND, per_minute / 60)
    need = seconds(chars_todo) * BYTES_PER_SECOND.get(fmt, 48000) + seconds(chars_biggest) * PCM_BYTES_PER_SECOND
    if m4b:
        need += seconds(chars_book) * BYTES_PER_SECOND["m4a"]
    return int(need) + 200_000_000


def check_space(folder: Path, need: int) -> None:
    free = shutil.disk_usage(folder).free
    if free < need:
        raise SystemExit(f"Not enough free space on the disk: this book needs about {size_text(need)}, and {size_text(free)} "
                         "are free. Free up some space, then start again.")


def disk_full(error: BaseException, folder: Path) -> bool:
    if isinstance(error, OSError) and error.errno == errno.ENOSPC:
        return True
    try:                                             # ffmpeg says it in its own words: look at the disk instead
        return isinstance(error, subprocess.CalledProcessError) and shutil.disk_usage(folder).free < 50_000_000
    except OSError:
        return False


# Network failures of huggingface_hub, requests, httpx and urllib, known by name so that none of them need be imported.
NETWORK_ERRORS = {"ConnectionError", "ConnectError", "ConnectTimeout", "ReadTimeout", "Timeout", "MaxRetryError",
                  "NewConnectionError", "NameResolutionError", "LocalEntryNotFoundError", "OfflineModeIsEnabled",
                  "URLError", "gaierror"}
MEMORY_WORDS = ("[metal::malloc]", "insufficient memory", "out of memory", "outofmemory")


def failure_chain(error: BaseException) -> list[BaseException]:
    """The error and what caused it, cause first then context, at most 10 deep."""
    chain: list[BaseException] = []
    while error is not None and len(chain) < 10 and all(error is not e for e in chain):
        chain.append(error)
        error = error.__cause__ or error.__context__
    return chain


def out_of_memory(e: BaseException) -> bool:
    return (isinstance(e, MemoryError) or isinstance(e, OSError) and e.errno == errno.ENOMEM
            or any(w in str(e).lower() for w in MEMORY_WORDS))


def network_down(e: BaseException) -> bool:
    if isinstance(e, (BrokenPipeError, ConnectionResetError)):     # the pipe to a voice process, not the internet
        return False
    text = str(e).lower()
    return (any(c.__name__ in NETWORK_ERRORS for c in type(e).__mro__)
            or any(w in text for w in ("huggingface.co", "check your connection", "name resolution")))


def plain_failure(error: BaseException, folder: Path | None = None, opening: bool = False) -> str:
    """What a failure means for the reader and what to do, in plain words. The technical
    detail goes to the log: the most useful answer comes first, the generic one last."""
    if isinstance(error, ReadingError) or isinstance(error, SystemExit) and isinstance(error.code, str):
        return str(error)[:300]                      # already plain (Calibre's own words may follow)
    chain = failure_chain(error)
    full = (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC))
    if any(isinstance(e, OSError) and e.errno in full or folder is not None and disk_full(e, folder) for e in chain):
        return DISK_FULL
    if any(out_of_memory(e) for e in chain):
        return NO_MEMORY
    if any(isinstance(e, (FileNotFoundError, PermissionError)) and "ffmpeg" in str(e.filename or "")
           or isinstance(e, TypeError) and not ffmpeg_exe() for e in chain):
        return NO_FFMPEG
    if any(network_down(e) for e in chain):
        return NO_NETWORK
    if opening:
        return BOOK_GONE if any(isinstance(e, FileNotFoundError) for e in chain) else BOOK_UNREADABLE
    if any(isinstance(e, VoiceCouldNotStart) for e in chain):
        return VOICE_DID_NOT_START
    if any(isinstance(e, VoiceHung) for e in chain):
        return VOICE_STUCK
    return SOMETHING_WENT_WRONG


def technical(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"[:500]


def failure_detail(error: BaseException) -> str:
    """The technical side of a failure, for the log: its cause when the failure is already said
    plainly (the disk is full, from an OSError), and nothing when the plain words are all there is."""
    if isinstance(error, (SystemExit, ReadingError)):
        cause = error.__cause__ or error.__context__
        return technical(cause) if cause is not None else ""
    return technical(error)


def copy_to_icloud(target: Path) -> str:
    """Copy the audiobook to iCloud Drive. Returns what went wrong, if anything: the book itself is fine either way."""
    if not ICLOUD.exists():
        REPORT.log("iCloud Drive is not enabled on this Mac: AirDrop the .m4b file to your iPhone instead.")
        return "Not copied to iCloud Drive: it is not enabled on this Mac."
    dest = ICLOUD / "Audiobooks"
    tmp = dest / (".tmp-" + target.name)
    try:
        dest.mkdir(exist_ok=True)
        shutil.copyfile(target, tmp)                 # the iPhone never sees a half-copied file
        tmp.replace(dest / target.name)
    except OSError as e:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        REPORT.log(f"Could not copy the audiobook to iCloud Drive ({e.strerror or e}). It is in its folder on this Mac.")
        return "Not copied to iCloud Drive: the copy failed. The audiobook is in its folder on this Mac."
    REPORT.log(f"Copied to iCloud Drive/Audiobooks. On the iPhone: Files app > iCloud Drive > Audiobooks > {target.name}")
    return ""


def start_again_if_another_voice(book: Book, out_dir: Path, key: dict) -> tuple[str, list[int]]:
    """Chapters made with another voice, model or speed are never mixed with this reading in one audiobook:
    they go to the Trash, with the audiobook built from them, and the book is read again.
    Returns the note to show and the chapters moved to the Trash, which must be read again with this voice."""
    made, waiting = load_made_with(out_dir), load_read_again(out_dir)
    waiting = {n for n in waiting if 1 <= n <= len(book.chapters)}
    # A file with no record (a folder made before the record existed, or copied in) counts as this voice:
    # audio is never thrown away on a guess.
    old = [out_dir / name for name, k in made.items() if not same_reading(k, key) and (out_dir / name).exists()]
    if not old:
        return "", sorted(waiting)                   # chapters trashed by an earlier run that was stopped
    numbers = {chapter_target(out_dir, n, c, ext).name: n for n, c in enumerate(book.chapters, 1) for ext in ("m4a", "mp3", "wav")}
    trashed = sorted({numbers[p.name] for p in old if p.name in numbers} | waiting)
    books = {out_dir / m4b_name(book.title, out_dir), out_dir / f"{safe_name(book.title)}.m4b"}
    for path in old + [p for p in books if p.exists()]:
        to_trash(path)
    for path in [*out_dir.glob(".tmp-*.pcm"), *out_dir.glob(".tmp-*.json")]:
        path.unlink(missing_ok=True)                 # raw audio of a chapter begun with the other voice: of no use
    save_made_with(out_dir, {name: k for name, k in made.items() if same_reading(k, key)}, set(trashed))
    REPORT.log(f"Another voice was used before: {len(old)} chapter{'s' if len(old) > 1 else ''} moved to the Trash, "
               "the book is read again from the start.")
    return "Read again with this voice: the chapters made with the previous voice were moved to the Trash.", trashed


def start_voice(args, language: str):
    """The voice, or VoiceCouldNotStart: a model that cannot load is said plainly, its cause kept for the log."""
    try:
        return make_synth(args, language)
    except (Stopped, KeyboardInterrupt, SystemExit):
        raise
    except Exception as e:
        raise VoiceCouldNotStart(technical(e)) from e


def run_book(book: Book, selection: list[int], language: str, args, out_dir: Path) -> list[str]:
    """Read the chosen chapters and build the audiobook. Returns notes on what went less well."""
    fmt = pick_format(args.format)
    out_dir.mkdir(parents=True, exist_ok=True)
    claim_folder(out_dir, book)                      # from now on, another book with this title goes elsewhere
    read_titles = not args.no_titles
    key = reading_key(args, language)
    again, trashed = start_again_if_another_voice(book, out_dir, key)
    # The chapters just moved to the Trash are read again too: a book is never rebuilt from only the chapters ticked now.
    if trashed:
        selection = sorted(set(selection) | set(trashed))
    # A name corrected since: the chapters already read are kept, unless they were asked for again.
    words = load_words(out_dir)
    old_way = read_the_old_way(book, out_dir, language, args, words, fmt)
    asked = selection if getattr(args, "say_again", False) else getattr(args, "reread", None) or []
    reread = {n for n in old_way if n in asked and n in selection}
    if kept := [n for n in old_way if n not in reread]:
        REPORT.log(f"{len(kept)} finished chapter{'s say' if len(kept) > 1 else ' says'} a corrected name the old way, and "
                   f"{'are' if len(kept) > 1 else 'is'} kept: {', '.join(map(str, kept))}. To read "
                   f"{'them' if len(kept) > 1 else 'it'} again: --say-again, or tick {'them' if len(kept) > 1 else 'it'} in the page.")
    todo = [n for n in selection if n in reread or not chapter_target(out_dir, n, book.chapters[n - 1], fmt).exists()]
    for n in selection:
        if n not in todo:
            REPORT.log(f"[{n}/{len(book.chapters)}] {book.chapters[n - 1].title}: already done, skipping")
    scripts = {n: build_script(book.chapters[n - 1], read_titles, language, args.plain) for n in todo}
    used: dict[int, set[str]] = {n: set() for n in todo}
    said = {n: [t for t, _ in build_script(book.chapters[n - 1], read_titles, language, args.plain, words=words, used=used[n])]
            for n in todo} if words else {}
    REPORT.plan([{"n": n, "title": book.chapters[n - 1].title, "chars": book.chapters[n - 1].chars, "done": n not in todo}
                 for n in selection])
    model = args.model or default_model(language)
    if todo:
        begun = sum(p.stat().st_size for n in todo if (p := out_dir / f".tmp-{n:02d}.pcm").exists())   # a chapter begun
        check_space(out_dir, space_needed(sum(script_chars(s) for s in scripts.values()), max(map(script_chars, scripts.values())),
                                          sum(book.chapters[n - 1].chars for n in selection),
                                          fmt, not args.no_m4b and fmt == "m4a", chars_per_minute(language, model, args.speed)) - begun)
    SKIPPED.clear()
    # The percentage is of all the chapters chosen, those already done included, so that it
    # carries on after a pause instead of starting again from 0. The time left counts only what remains.
    already = sum(book.chapters[n - 1].chars for n in selection if n not in todo)
    tracker = Tracker(sum(script_chars(s) for s in scripts.values()) + already, load_speeds(batch=getattr(args, "batch", None)).get(speed_name(model, 1)))
    tracker.skip(already)
    started = time.time()
    audio_seconds = 0.0
    paces: dict[int, list[float]] = {}               # passages at a time: [characters read, seconds taken]
    loaded = synth_key(args, language) in _synth_cache
    if todo:
        REPORT.loading(None if loaded else load_times().get(model), tracker, ready=loaded)
    DOWNLOADED.clear()
    def assemble() -> Path | None:
        """The audiobook holds every chapter finished so far, from this run and earlier ones."""
        done = [(c.title, chapter_target(out_dir, n, c, fmt)) for n, c in enumerate(book.chapters, 1)
                if chapter_target(out_dir, n, c, fmt).exists()]
        if args.no_m4b or fmt != "m4a" or not done:
            return None
        target = out_dir / m4b_name(book.title, out_dir)
        cover = None
        if book.cover:
            cover = out_dir / f"cover{book.cover_ext}"
            cover.write_bytes(book.cover)
        build_m4b(done, target, book, cover)
        REPORT.log(f"Audiobook written to {target} ({len(done)} of {len(book.chapters)} chapters)")
        return target

    # A finished chapter is encoded by ffmpeg, in its own process, while the voice reads the
    # next one: the voice never waits for it. Only one encoding at a time, so the order holds.
    from concurrent.futures import ThreadPoolExecutor
    encoder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="encode")
    pending: list = []                               # (chapter number, its encoding)

    def encode_timed(pcm, rate, target, tags, its_words):
        with TIMINGS.time("encode"):
            # a chapter read again for a name: the old one is kept until the new one is ready, then goes to the Trash
            encode(pcm, rate, target, tags, **({"keep_old": True} if target.exists() else {}))
        # Only this one encoding thread writes the record during a run; a failed encoding records nothing.
        made = load_made_with(out_dir)
        made[target.name] = key
        number = target.name.split(" - ", 1)[0]       # "02 - Le fleuve.m4a": chapter 2 is read again
        save_made_with(out_dir, made, load_read_again(out_dir) - ({int(number)} if number.isdigit() else set()),
                       {**load_said(out_dir), target.name: its_words})

    def finish_pending(wait: bool = True) -> None:
        """The chapters written so far are said to be finished; an encoding that failed stops the reading now."""
        while pending and (wait or pending[0][1].done()):
            n, job = pending[0]
            with TIMINGS.time("wait"):
                job.result()                         # its error, if any, is raised here, in the reading thread
            pending.pop(0)
            REPORT.chapter(n, finished=True)

    def settle() -> BaseException | None:
        """After a stop or an error: wait for the chapter being written. Returns its error, if any."""
        error = None
        for n, job in pending:
            try:
                job.result()
                REPORT.chapter(n, finished=True)
            except Exception as e:
                error = error or e
        pending.clear()
        return error

    TIMINGS.seconds.clear()
    reading_from = time.time()
    with keep_awake():
        try:
            with TIMINGS.time("load"):
                synth = start_voice(args, language) if todo else None
            if hasattr(synth, "passages_at_once"):
                tracker.speed = load_speeds(batch=synth.batch).get(speed_name(model, 1)) or tracker.speed   # the memory left, now known
            reading_from = time.time()
            if todo and not loaded and not DOWNLOADED:
                save_load_time(model, reading_from - started)    # shown the next time this model loads
            for n in todo:
                chapter = book.chapters[n - 1]
                REPORT.log(f"[{n}/{len(book.chapters)}] {chapter.title}")
                REPORT.chapter(n)
                pcm = out_dir / f".tmp-{n:02d}.pcm"
                chapter_from, read_before = time.time(), tracker.read
                _, seconds, rate = render_chapter(synth, scripts[n], pcm, tracker, between=lambda: finish_pending(wait=False),
                                                  **({"said": said[n]} if words else {}))
                audio_seconds += seconds
                pace = paces.setdefault(getattr(synth, "reading_by", 1), [0, 0.0])
                pace[0] += tracker.read - read_before
                pace[1] += time.time() - chapter_from    # before waiting for the last chapter's encoding: not the voice's time
                finish_pending()
                pending.append((n, encoder.submit(encode_timed, pcm, rate, chapter_target(out_dir, n, chapter, fmt),
                                                  {"title": chapter.title, "album": book.title, "artist": book.author,
                                                   "track": str(n), "genre": "Audiobook", "date": book.year,
                                                   "album_artist": book.author},
                                                  {w: words[w] for w in sorted(used[n])})))
            finish_pending()
        except (Stopped, KeyboardInterrupt):
            settle()                                 # the chapter read just before is still written
            raise
        except Exception as e:
            written = settle()
            if written is not None and disk_full(written, out_dir) and not disk_full(e, out_dir):
                e = written                          # the disk filled while a chapter was written: that is what to say
            # The chapters already read are not lost: the audiobook is built with them before giving up.
            if not disk_full(e, out_dir):
                try:
                    assemble()
                except Exception as again:
                    REPORT.log(f"The audiobook could not be built with the chapters read so far either: {again}")
            if disk_full(e, out_dir):
                raise SystemExit(DISK_FULL) from e
            raise
        finally:
            encoder.shutdown(wait=False)             # nothing is left to encode: every job was waited for above
            for voice in list(_synth_cache.values()):
                if hasattr(voice, "new_book"):
                    voice.new_book()                 # a limit of this book must not lengthen the time announced for the next
            _expected.clear()

    elapsed = time.time() - started
    if audio_seconds:
        REPORT.log(f"Done: {fmt_duration(audio_seconds)} of audio in {fmt_duration(elapsed)} ({audio_seconds / max(elapsed, 1):.1f}x real time).")
        if audio_seconds > 120:                      # long enough to be a fair measure of this machine
            # the reading pace alone: the model load is shown, and counted, on its own
            for batch, (chars, seconds) in paces.items():
                if chars >= 120 * CHARS_PER_SECOND:
                    save_speed(speed_name(model, batch), chars / CHARS_PER_SECOND / max(seconds, 1))
    notes = [again]
    if SKIPPED:
        notes.append(f"{len(SKIPPED)} passage{'s' if len(SKIPPED) > 1 else ''} the voice could not read "
                     f"{'were' if len(SKIPPED) > 1 else 'was'} left out.")
    try:
        with TIMINGS.time("m4b"):
            target = assemble()
    except Exception as e:
        if disk_full(e, out_dir):
            raise SystemExit(DISK_FULL) from e
        raise
    if target and args.iphone:
        notes.append(copy_to_icloud(target))
    elif args.iphone:
        REPORT.log("The iPhone copy needs the m4a format (with ffmpeg) to build the audiobook file.")
    if todo and TIMINGS.summary(time.time() - started):
        REPORT.log(TIMINGS.summary(time.time() - started))
        save_timings(model, time.time() - started, audio_seconds)
    REPORT.log(f"Files are in {out_dir}")
    return [n for n in notes if n]


TIMINGS_FILE = Path.home() / "Audiobooks" / ".timings.json"


def save_timings(model: str, total: float, audio: float) -> None:
    """The last readings' measures, by model, to know where the time goes on this Mac."""
    try:
        known = json.loads(TIMINGS_FILE.read_text())
        known = known if isinstance(known, dict) else {}
    except (OSError, ValueError):
        known = {}
    runs = known.get(model) if isinstance(known.get(model), list) else []
    runs.append({"total": round(total, 1), "audio": round(audio, 1),
                 **{k: round(v, 1) for k, v in TIMINGS.seconds.items()}})
    known[model] = runs[-20:]
    try:
        TIMINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = TIMINGS_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(known, indent=1))
        tmp.replace(TIMINGS_FILE)
    except OSError:
        pass


def open_book(path: Path, min_chars: int) -> Book:
    try:
        with tempfile.TemporaryDirectory() as tmp:
            book = read_pdf(path, min_chars) if path.suffix.lower() == ".pdf" else read_epub(to_epub(path, Path(tmp)), min_chars)
    except (zipfile.BadZipFile, KeyError, ET.ParseError, AttributeError):
        sys.exit(f"{path.name} is not a readable EPUB file.")
    if not book.chapters:
        sys.exit(NO_TEXT)
    book.key = file_key(path)                        # of the file as given: its .source copy in the folder has the same
    return book


def change_names(book: Book, out_dir: Path, args) -> None:
    """The command line's --say, --say-series and --names."""
    words = before = load_words(out_dir)
    offered, titles = words_of_other_volumes(book, out_dir, words)
    if args.say_series:
        words = {**words, **offered}
    for name, said in (pair.split("=", 1) for pair in args.say or []):
        words = {n: s for n, s in words.items() if n != _clean(name)} | {name: said}
    if clean_words(words) != before:
        words = save_words(out_dir, book, words)
    if words:
        print("Names said another way: " + ", ".join(f"{n} → {s}" for n, s in words.items()))
    if offered and not args.say_series:
        print(f"Already corrected in {', '.join(titles)}: " + ", ".join(f"{n} → {s}" for n, s in offered.items())
              + ". Add --say-series to reuse them.")
    if args.names:
        for name, n in find_names([p for c in book.chapters for p in c.paragraphs])[:MAX_NAMES]:
            print(f"  {n:5d}  {name}" + (f" → {words[name]}" if name in words else ""))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Turn an ebook into one audio file per chapter, with a local voice model.")
    ap.add_argument("book", type=Path, nargs="?", help="EPUB, AZW3, MOBI or PDF file without DRM")
    ap.add_argument("--ui", action="store_true", help="open the simple web page instead of using the command line")
    ap.add_argument("-o", "--out", type=Path, help="output folder (default: ~/Audiobooks/<book title>, or <book title> - <author> if another book has that title)")
    ap.add_argument("--list", action="store_true", help="show the chapters and stop")
    ap.add_argument("--chapters", help='which chapters to read, e.g. "1-3,7" (numbers from --list)')
    ap.add_argument("--preview", action="store_true", help="read only about one minute, to judge the voice")
    ap.add_argument("--compare", action="store_true", help="read the same minute with each model and time them on this machine")
    ap.add_argument("--check", action="store_true", help="show this computer's chip and memory, and the models that suit it")
    ap.add_argument("--demo", action="store_true", help="read a built-in sample text with each model (no book needed)")
    ap.add_argument("--voice-samples", action="store_true",
                    help="make the short sample of every voice (French and English, or --lang; every model that fits, or --model). "
                         "With -o, also copy them to that folder")
    ap.add_argument("--demo-text", help="with --demo: a text file to read instead of the built-in sample")
    ap.add_argument("--lang", help="book language, e.g. en, en-gb, fr (default: read from the book)")
    ap.add_argument("--voice", help="voice name (default: a good voice for the language)")
    ap.add_argument("--speed", type=float, default=1.0, help="reading speed, 1.0 = normal")
    ap.add_argument("--model", help="kokoro, voxtral, voxtral-4bit, pocket, kyutai, or any mlx-audio TTS model id (default: the best one this machine can run)")
    ap.add_argument("--batch", type=int, choices=sorted(BATCH_GAIN),
                    help="Voxtral only: how many passages to read at a time (default: chosen from the free memory; 1 = one by one)")
    ap.add_argument("--lang-code", help="advanced: language value passed as is to the model")
    ap.add_argument("--format", choices=["m4a", "mp3", "wav"], default="m4a")
    ap.add_argument("--no-m4b", action="store_true", help="do not build the single audiobook file (.m4b with chapter markers)")
    ap.add_argument("--iphone", action="store_true", help="copy the audiobook to iCloud Drive/Audiobooks, to open it on the iPhone")
    ap.add_argument("--min-chars", type=int, default=500, help="skip sections shorter than this (cover, copyright...)")
    ap.add_argument("--no-titles", action="store_true", help="do not read chapter titles aloud")
    ap.add_argument("--plain", action="store_true", help="read the text exactly as printed, without the reading rules (abbreviations, Roman numerals...)")
    ap.add_argument("--names", action="store_true", help="show the names said often in the book, and how they are said, and stop")
    ap.add_argument("--say", action="append", metavar="NAME=SOUND",
                    help='how to say a name, e.g. --say "Locke=Loque"; can be repeated, kept with the book; "Locke=" removes it')
    ap.add_argument("--say-series", action="store_true",
                    help="reuse the names corrected in the other books of the series, or of the author")
    ap.add_argument("--say-again", action="store_true",
                    help="read again the finished chapters that say a corrected name the old way (otherwise they are kept)")
    args = ap.parse_args(argv)
    for pair in args.say or []:
        if not re.search(r"\w[^=]*=", pair):
            ap.error(f'--say "{pair}": write the name, an equals sign, and how to say it, e.g. --say "Locke=Loque".')

    if args.check:
        print_check((args.lang or "fr").lower())
        return 0
    if args.demo:
        run_demo(args)
        return 0
    if args.voice_samples:
        run_all_voice_samples(args)
        return 0
    if (args.ui or args.book is None) and (args.say or args.names or args.say_series or args.say_again):
        ap.error('--say, --names, --say-series and --say-again go with a book: book2audio book.epub --say "Locke=Loque".')
    if args.ui or args.book is None:
        return serve_ui(args)
    if not args.book.exists():
        sys.exit(f"File not found: {args.book}")
    book = open_book(args.book, args.min_chars)

    try:
        selection = parse_selection(args.chapters, len(book.chapters))
    except ValueError:
        sys.exit(f'--chapters "{args.chapters}" is not a list of chapters: write numbers and ranges, e.g. "1-3,7".')
    if not args.chapters:                            # as the web page does: copyright, notes, index... are not read
        extra = outside_story(book.chapters)
        story = [n for n in selection if n not in extra]
        if story and len(story) < len(selection):
            print("Not read (use --chapters to choose): "
                  + ", ".join(book.chapters[n - 1].title for n in selection if n not in story))
            selection = story
    language = (args.lang or book.language or "en").lower()
    total_chars = sum(book.chapters[n - 1].chars for n in selection)
    print(f"{book.title}" + (f", {book.author}" if book.author else "") + f"  [{language}]")
    if book.series:
        print(f"Series: {book.series}" + (f", volume {book.volume}" if book.volume else ""))
    pace = chars_per_minute(language, args.model or default_model(language), args.speed)
    for n, c in enumerate(book.chapters, 1):
        mark = " " if n in selection else "-"
        print(f" {mark}{n:3d}. {c.title[:70]:70s} ~{c.chars / pace:4.0f} min")
    print(f"Selected: {len(selection)} chapters, about {total_chars / pace / 60:.1f} hours of audio.")
    if args.list:
        return 0
    if not selection:
        sys.exit(f"No chapter matches --chapters {args.chapters}: this book has chapters 1 to {len(book.chapters)}.")
    out_dir = args.out or default_out(book)
    change_names(book, out_dir, args)
    if args.names:
        return 0
    if args.compare:
        run_compare(sample_of(book, selection[0]), language, args, out_dir, [args.model] if args.model else None)
    elif args.preview:
        run_preview(book, selection[0], language, args, out_dir)
    else:
        run_book(book, selection, language, args, out_dir)
    return 0


# --------------------------------------------------------------------------
# 6. The simple web page (uv run book2audio.py --ui)
# --------------------------------------------------------------------------
PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>book2audio</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" type="image/png" sizes="64x64" href="/favicon.png">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Cstyle%3E.t%7Bfill:%23111113;stroke:%2326262B%7D.g%7Bstroke:%23F7F7F7%7D@media (prefers-color-scheme:light)%7B.t%7Bfill:%23F7F7F7;stroke:%23E3E3E3%7D.g%7Bstroke:%230A0A0A%7D%7D%3C/style%3E%3Crect class='t' x='.5' y='.5' width='63' height='63' rx='13'/%3E%3Cpath class='g' d='M13 30V34M22 26V38M42 26V38M51 30V34' fill='none' stroke-width='6' stroke-linecap='square'/%3E%3Crect x='28' y='20' width='8' height='24' fill='%238C52EE'/%3E%3C/svg%3E">
<style>
  :root { color-scheme: dark;       /* dark or light follows the Mac's own setting */
    --bg:#0a0a0c; --panel:#111113; --raise:#17171a; --line:#232327; --ink:#ededef; --soft:#8b8b93; --faint:#5c5c66;
    --accent:#8C52EE; --accent-ink:#b392f5; --accent-wash:rgba(140,82,238,.14); --tile:#111113; --tile-line:#26262B; --glyph:#F7F7F7;
    --danger:#f2777a; --ok:#58c98b; }
  @media (prefers-color-scheme: light) { :root { color-scheme: light;
    --bg:#ffffff; --panel:#fafafa; --raise:#f1f1f3; --line:#E3E3E3; --ink:#0A0A0A; --soft:#62626b; --faint:#9a9aa3;
    --accent:#8C52EE; --accent-ink:#7a3fe0; --accent-wash:rgba(140,82,238,.10); --tile:#F7F7F7; --tile-line:#E3E3E3; --glyph:#0A0A0A;
    --danger:#c62f33; --ok:#1f8f55; } }
  * { box-sizing:border-box; }
  html { -webkit-text-size-adjust:100%; }
  body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.5 -apple-system, BlinkMacSystemFont, "SF Pro Text", Inter, "Helvetica Neue", sans-serif;
         -webkit-font-smoothing:antialiased; font-variant-numeric:tabular-nums; }
  .hide { display:none !important; }
  .soft { color:var(--soft); }
  a { color:var(--accent-ink); cursor:pointer; text-decoration:none; } a:hover { text-decoration:underline; }
  h2, h3 { margin:0; font-weight:650; letter-spacing:-0.015em; }
  h2 { font-size:20px; line-height:1.25; } h3 { font-size:14px; }

  /* Top bar */
  header { border-bottom:1px solid var(--line); position:sticky; top:0; background:color-mix(in srgb, var(--bg) 88%, transparent); backdrop-filter:blur(10px); z-index:5; }
  header > div { max-width:780px; margin:0 auto; padding:12px 24px; display:flex; align-items:center; gap:10px; }
  header svg { display:block; flex:none; }
  .word { font-weight:650; letter-spacing:-0.02em; font-size:15px; }
  #mac { color:var(--soft); font-size:13px; margin-left:6px; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .bar-actions { margin-left:auto; display:flex; gap:2px; flex:none; align-items:center; }
  #power { display:flex; align-items:center; gap:7px; font-size:13px; color:var(--soft); margin-right:8px; }
  #power i { width:8px; height:8px; border-radius:50%; background:var(--ok); box-shadow:0 0 0 3px color-mix(in srgb, var(--ok) 22%, transparent); }
  #power.off i { background:var(--danger); box-shadow:0 0 0 3px color-mix(in srgb, var(--danger) 22%, transparent); }
  button.icon { width:32px; padding:0; display:grid; place-items:center; } button.icon svg { display:block; }

  /* Controls */
  button { font:inherit; font-size:13px; font-weight:500; height:32px; padding:0 12px; border-radius:6px; border:1px solid var(--line); background:var(--raise); color:var(--ink); cursor:pointer;
           transition:background .12s, border-color .12s, color .12s; white-space:nowrap; }
  button:hover:not(:disabled) { border-color:var(--faint); }
  button.main { background:var(--accent); border-color:var(--accent); color:#fff; font-weight:600; }
  button.main:hover:not(:disabled) { background:#7a3fe0; border-color:#7a3fe0; }
  button.quiet { background:transparent; border-color:transparent; color:var(--soft); padding:0 10px; }
  button.quiet:hover:not(:disabled) { background:var(--raise); color:var(--ink); border-color:transparent; }
  button:disabled { opacity:.4; cursor:default; }
  button:focus-visible, select:focus-visible, a:focus-visible, #drop:focus-visible, .ch:focus-within { outline:2px solid var(--accent); outline-offset:2px; }
  select { font:inherit; font-size:13px; height:32px; padding:0 28px 0 10px; border:1px solid var(--line); border-radius:6px; background:var(--raise); color:var(--ink); max-width:100%; }
  input[type=checkbox] { accent-color:var(--accent); width:14px; height:14px; margin:0; flex:none; }
  label.field { display:grid; grid-template-columns:minmax(0, 1fr); gap:4px; font-size:12px; color:var(--soft); min-width:0; }
  label.field select { width:100%; min-width:0; }
  label.check { display:flex; align-items:center; gap:8px; font-size:13px; cursor:pointer; }

  main { max-width:780px; margin:0 auto; padding:28px 24px 96px; display:grid; grid-template-columns:minmax(0, 1fr); gap:16px; }
  .panel { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:20px; }
  .panel > h3 { margin-bottom:12px; }

  /* Now reading: the one loud element of the page */
  #now { padding:24px; border-color:color-mix(in srgb, var(--accent) 45%, var(--line)); }
  .now-top { display:flex; align-items:flex-end; justify-content:space-between; gap:20px; }
  .now-top > div:first-child { min-width:0; }
  #nowkind { font-size:13px; color:var(--soft); }
  #nowtitle { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  #pct { font-size:44px; line-height:1; font-weight:650; letter-spacing:-0.04em; flex:none; }
  #pct small { font-size:18px; font-weight:500; color:var(--soft); letter-spacing:0; margin-left:2px; }
  #left { margin-top:6px; color:var(--soft); font-size:13px; }
  /* The chapters as a row of bars, like the mark: height is the chapter's length, the fill is how much is read */
  #segs { display:flex; align-items:flex-end; gap:3px; height:72px; margin:22px 0 10px; }
  #segs div { flex:1 1 0; max-width:34px; min-width:3px; background:var(--line); border-radius:2px; position:relative; overflow:hidden; }
  #segs i { position:absolute; left:0; right:0; bottom:0; height:0; background:var(--accent); transition:height .5s; }
  #segs div.now { background:var(--accent-wash); box-shadow:0 0 0 1px var(--accent-ink); }
  .now-line { display:flex; justify-content:space-between; gap:16px; font-size:13px; }
  .now-line span:first-child { min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  #chbar { height:4px; background:var(--line); border-radius:2px; overflow:hidden; margin-top:8px; } #chbar div { height:100%; width:0; background:var(--accent); transition:width .4s; }
  .now-actions { display:flex; align-items:center; gap:8px; margin-top:18px; }
  #log { font:12px/1.6 "SF Mono", ui-monospace, Menlo, monospace; color:var(--soft); white-space:pre-wrap; max-height:150px; overflow:auto; margin:14px 0 0; padding:12px; background:var(--bg); border:1px solid var(--line); border-radius:6px; }
  #nowerr { color:var(--danger); font-size:13px; margin-top:12px; }

  /* Queue */
  #qlist { border:1px solid var(--line); border-radius:8px; background:var(--bg); overflow:hidden; }
  .q { display:grid; grid-template-columns:20px minmax(0, 1fr) auto; gap:4px 12px; padding:12px 14px; border-bottom:1px solid var(--line); align-items:center; }
  .q:last-child { border-bottom:0; }
  .q .dot { width:8px; height:8px; border-radius:50%; background:var(--faint); justify-self:center; }
  .q.running .dot { background:var(--accent); box-shadow:0 0 0 4px var(--accent-wash); } .q.done .dot { background:var(--ok); } .q.error .dot { background:var(--danger); }
  .q .t { font-weight:600; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .q .links { display:flex; gap:14px; font-size:13px; }
  .q .meta { grid-column:2 / 4; display:flex; align-items:center; gap:12px; font-size:13px; color:var(--soft); }
  .q .mini { flex:1; max-width:160px; height:4px; background:var(--line); border-radius:2px; overflow:hidden; } .q .mini i { display:block; height:100%; background:var(--accent); } .q.done .mini i { background:var(--ok); }
  .q.error .note { color:var(--danger); }
  .q .hint { grid-column:2 / 4; font-size:13px; color:var(--soft); } .q .hint.warn { color:var(--danger); }
  .row { display:flex; gap:10px; flex-wrap:wrap; align-items:center; margin-top:14px; }
  #listen { display:grid; gap:8px; margin-top:14px; padding:12px 14px; border:1px solid var(--line); border-radius:8px; background:var(--bg); }
  #listen .lhead { display:flex; gap:12px; align-items:baseline; } #listen .t { flex:1; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  #lclose, #lnote { font-size:13px; } #lplayer { width:100%; }

  /* Add a book */
  #drop { border:1px dashed var(--faint); border-radius:10px; text-align:center; padding:44px 20px; cursor:pointer; color:var(--soft); transition:border-color .12s, background .12s; }
  #drop strong { display:block; color:var(--ink); font-weight:600; font-size:15px; margin-bottom:2px; }
  #drop:hover, #drop.over { border-color:var(--accent); background:var(--accent-wash); }
  #drop.small { padding:14px 20px; } #drop.small strong { font-size:13px; display:inline; margin:0; } #drop.small span { display:none; }
  #steps { list-style:none; counter-reset:s; display:grid; grid-template-columns:repeat(3, 1fr); gap:12px; padding:0; margin:0; }
  #steps li { counter-increment:s; padding:0 4px; color:var(--soft); font-size:13px; }
  #steps li::before { content:counter(s); display:grid; place-items:center; width:22px; height:22px; border-radius:50%; background:var(--raise); border:1px solid var(--line); color:var(--ink); font-size:12px; font-weight:600; margin-bottom:8px; }
  #steps b { display:block; color:var(--ink); font-weight:600; }
  #err { color:var(--danger); font-size:13px; margin:0; } #err:empty { display:none; }

  /* The book being set up */
  .book-head { display:flex; justify-content:space-between; gap:16px; align-items:flex-start; }
  .book-head > div { min-width:0; }
  #meta, #series { color:var(--soft); font-size:13px; margin-top:2px; }
  .settings { display:grid; grid-template-columns:minmax(0, 1fr) minmax(0, 1.5fr); gap:12px; margin-top:18px; align-items:end; }
  .vhead { display:flex; gap:4px 14px; align-items:baseline; flex-wrap:wrap; margin-top:14px; font-size:12px; color:var(--soft); }
  .vhead a { margin-left:auto; font-size:13px; }
  #voices { display:grid; grid-template-columns:repeat(auto-fill, minmax(172px, 1fr)); gap:6px; margin-top:6px; max-height:216px; overflow:auto; padding:1px; }
  .v { display:flex; align-items:center; gap:10px; padding:6px 10px 6px 6px; border:1px solid var(--line); border-radius:8px; background:var(--bg); cursor:pointer; min-width:0; }
  .v:hover { border-color:var(--faint); } .v:focus-visible { outline:2px solid var(--accent); outline-offset:1px; }
  .v.sel { border-color:var(--accent); background:color-mix(in srgb, var(--accent) 9%, var(--bg)); }
  .v .play { width:28px; height:28px; padding:0; border-radius:50%; flex:none; display:grid; place-items:center; }
  .v:not(.ready) .play { border-style:dashed; color:var(--soft); background:transparent; }
  .v.playing .play { background:var(--accent); border-color:var(--accent); color:#fff; }
  .v.busy .play svg { animation:turn .9s linear infinite; }
  .v .who { display:grid; min-width:0; line-height:1.25; }
  .v .vn { font-size:13px; color:var(--ink); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .v .vd { font-size:11px; color:var(--soft); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; } .v .vd:empty { display:none; }
  .v.bad .vd { color:var(--danger); }
  @keyframes turn { to { transform:rotate(360deg); } }
  .v .del { margin-left:auto; height:22px; padding:0 6px; font-size:11px; color:var(--soft); background:transparent; border-color:transparent; }
  .v .del:hover:not(:disabled) { color:var(--danger); border-color:var(--line); }
  #clonebox { margin-top:12px; padding:14px 16px; border:1px solid var(--line); border-radius:8px; background:var(--bg); display:grid; gap:10px; }
  #clonebox.hide { display:none; }
  #clonebox h3 { margin:0; font-size:13px; font-weight:600; } #clonebox p { margin:0; font-size:13px; color:var(--soft); max-width:68ch; }
  #clonebox blockquote { margin:0; padding:10px 14px; border-left:2px solid var(--accent); background:var(--panel); font-size:15px; line-height:1.55; max-width:68ch; }
  .crow { display:flex; align-items:center; gap:12px; flex-wrap:wrap; font-size:13px; color:var(--soft); }
  #crec.on { background:var(--danger); border-color:var(--danger); color:#fff; }
  #cname { font:inherit; font-size:13px; height:32px; padding:0 10px; border:1px solid var(--line); border-radius:6px; background:var(--raise); color:var(--ink); width:min(100%, 260px); }
  #cname:focus-visible { outline:2px solid var(--accent); outline-offset:2px; }
  #cplay { height:32px; max-width:100%; } #cplay.hide { display:none; }
  .cover { width:52px; height:74px; object-fit:cover; border-radius:4px; border:1px solid var(--line); flex:none; background:var(--raise); }
  .cover.ph { display:grid; place-items:center; background:var(--tile); border-color:var(--tile-line); }   /* no cover in the book: the mark, in the Mac's light or dark */
  .with-cover { display:flex; gap:14px; align-items:center; min-width:0; } .with-cover > div { min-width:0; }
  #summary { margin-top:16px; padding:12px 14px; border-radius:8px; background:var(--raise); font-size:13px; }
  #summary b { font-weight:600; }
  #again { margin:8px 0 0; font-size:13px; color:var(--danger); }
  #plan { display:flex; gap:10px 34px; align-items:end; flex-wrap:wrap; margin-top:18px; padding:12px 16px; border:1px solid var(--line); border-radius:8px; background:var(--bg); }
  #plan div { display:grid; gap:2px; min-width:0; } #plan span { font-size:12px; color:var(--soft); } #plan b { font-size:14px; font-weight:600; overflow-wrap:anywhere; }
  #plan a { margin-left:auto; font-size:13px; }
  #opts { margin-top:4px; padding:2px 16px 16px; border:1px solid var(--line); border-top:0; border-radius:0 0 8px 8px; background:var(--panel); }
  #opts.hide { display:none; } #plan.open { border-radius:8px 8px 0 0; }
  .optrow { display:flex; gap:8px; flex-wrap:wrap; margin-top:14px; }
  .actions #add { margin-left:auto; }
  .pick { display:flex; gap:14px; align-items:center; margin-top:18px; font-size:13px; flex-wrap:wrap; }
  .pick h3 { margin-right:auto; }
  #chapters { max-height:308px; overflow:auto; margin-top:10px; border:1px solid var(--line); border-radius:8px; background:var(--bg); }
  .ch { display:grid; grid-template-columns:14px 26px minmax(0, 1fr) auto; gap:10px; padding:8px 12px; border-bottom:1px solid var(--line); align-items:center; font-size:13px; cursor:pointer; }
  .ch:last-child { border-bottom:0; } .ch:hover { background:var(--raise); }
  .ch .n { color:var(--faint); text-align:right; } .ch .t { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; } .ch .m { color:var(--soft); }
  .ch.done .t, .ch.skip .t { color:var(--soft); }
  #tabs { display:flex; gap:6px; flex-wrap:wrap; margin:0 0 16px; }
  #tabs button { max-width:220px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-size:13px; height:30px; padding:0 12px; }
  #tabs button[aria-selected="true"] { border-color:var(--accent); background:var(--accent-wash); color:var(--ink); font-weight:600; }
  #tabs button.loading { color:var(--soft); font-style:italic; }
  #tabnote { font-size:13px; color:var(--soft); margin:-8px 0 14px; }
  .q.movable { cursor:grab; } .q .grip { color:var(--faint); justify-self:center; cursor:grab; user-select:none; }
  .q.dragging { opacity:.45; } .q.before { box-shadow:inset 0 2px 0 var(--accent); } .q.after { box-shadow:inset 0 -2px 0 var(--accent); }
  .q .mv { font-size:13px; }
  .tagk { color:var(--soft); font-size:11px; margin-left:8px; border:1px solid var(--line); border-radius:4px; padding:1px 6px; }
  .ch.done .tagk { color:var(--ok); border-color:color-mix(in srgb, var(--ok) 40%, var(--line)); }
  #names { margin-top:16px; border:1px solid var(--line); border-radius:8px; background:var(--bg); font-size:13px; }
  #names > summary { padding:10px 14px; cursor:pointer; border-radius:8px; } #names > summary:focus-visible { outline:2px solid var(--accent); outline-offset:2px; }
  #names > summary b { font-weight:600; margin-right:8px; } #names > summary span, #names p { color:var(--soft); }
  #nbody { padding:0 14px 14px; display:grid; gap:10px; } #nbody p { margin:0; max-width:68ch; }
  #noffer { display:flex; gap:8px 12px; align-items:center; flex-wrap:wrap; padding:10px 12px; border-radius:8px; background:var(--raise); } #noffer.hide { display:none; }
  #nofferlist { flex:1 1 240px; min-width:0; overflow-wrap:anywhere; }
  #nlist { max-height:308px; overflow:auto; border:1px solid var(--line); border-radius:8px; } #nlist:empty { display:none; }
  .nm { display:grid; grid-template-columns:28px minmax(0, 1fr) 52px minmax(0, 1.2fr); gap:10px; align-items:center; padding:5px 10px; border-bottom:1px solid var(--line); } .nm:last-child { border-bottom:0; }
  .nm .play { width:28px; height:28px; padding:0; border-radius:50%; display:grid; place-items:center; }
  .nm.playing .play { background:var(--accent); border-color:var(--accent); color:#fff; } .nm.busy .play svg { animation:turn .9s linear infinite; }
  .nm .nn { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; } .nm.on .nn { font-weight:600; color:var(--accent-ink); } .nm .nc { color:var(--faint); font-size:12px; text-align:right; white-space:nowrap; }
  #names input { font:inherit; font-size:13px; height:30px; padding:0 10px; border:1px solid var(--line); border-radius:6px; background:var(--raise); color:var(--ink); width:100%; min-width:0; }
  #names input:focus-visible { outline:2px solid var(--accent); outline-offset:1px; } .nm.on input { border-color:var(--accent); }
  #nadd { display:grid; grid-template-columns:minmax(0, 1fr) minmax(0, 1fr) auto; gap:8px; }
  #oldsay { margin-top:10px; font-size:13px; } #oldsay button { margin-left:6px; }
  .icloud { display:flex; align-items:center; gap:8px; margin-top:14px; } .icloud.hide { display:none; }
  .info { position:relative; display:inline-flex; }
  .i { width:18px; height:18px; padding:0; border-radius:50%; font-size:11px; font-weight:700; font-style:italic; font-family:Georgia, serif; line-height:1; color:var(--soft); background:transparent; border-color:var(--faint); }
  #tip { position:absolute; left:50%; bottom:calc(100% + 10px); transform:translateX(-50%); width:300px; padding:12px 14px; border-radius:8px; background:var(--ink); color:var(--bg);
         font-size:13px; line-height:1.45; opacity:0; visibility:hidden; transition:opacity .12s; z-index:6; pointer-events:none; }
  #tip::after { content:""; position:absolute; left:50%; top:100%; margin-left:-6px; border:6px solid transparent; border-top-color:var(--ink); }
  .info:hover #tip, .info:focus-within #tip { opacity:1; visibility:visible; }
  @media (max-width:640px) { #tip { position:fixed; left:16px; right:16px; bottom:16px; width:auto; transform:none; } #tip::after { display:none; } }
  .actions { display:flex; gap:8px; flex-wrap:wrap; margin-top:16px; align-items:center; }
  .actions .main { margin-left:auto; }
  audio { width:100%; height:36px; margin-top:14px; }
  #cmprows { border:1px solid var(--line); border-radius:8px; background:var(--bg); margin-top:10px; }
  .c { display:grid; grid-template-columns:130px minmax(0, 1fr); gap:6px 14px; padding:12px 14px; border-bottom:1px solid var(--line); align-items:center; font-size:13px; }
  .c:last-child { border-bottom:0; } .c b { font-weight:600; } .c audio { margin:0; height:32px; grid-column:2; } .c .bad { color:var(--danger); } .c .m { color:var(--soft); }

  #toast { position:fixed; left:50%; bottom:28px; transform:translate(-50%, 20px); background:var(--ink); color:var(--bg); padding:9px 16px; border-radius:8px; font-size:13px; font-weight:500;
           opacity:0; pointer-events:none; transition:opacity .2s, transform .2s; z-index:10; }
  #toast.on { opacity:1; transform:translate(-50%, 0); }
  .center { max-width:480px; margin:72px auto; text-align:center; } .center p { color:var(--soft); margin:8px 0 0; }

  @media (max-width:640px) {
    header > div, main { padding-left:16px; padding-right:16px; } #mac { display:none; }
    .settings, #steps { grid-template-columns:1fr; } #powertext { display:none; } #pct { font-size:34px; } .panel, #now { padding:16px; } #nowtitle { white-space:normal; }
    .now-line { flex-wrap:wrap; gap:2px 16px; } .now-actions { flex-wrap:wrap; } .actions .main { margin-left:0; flex:1 1 100%; order:-1; }
    .q { grid-template-columns:20px minmax(0, 1fr); } .q .links { grid-column:2; } .q .meta, .q .hint { grid-column:2; }
  }
  @media (prefers-reduced-motion: reduce) { * { transition:none !important; } }
</style></head><body>
<header><div>
  <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="28" height="28" role="img" aria-label="book2audio"><rect x="0.5" y="0.5" width="63" height="63" rx="13" fill="var(--tile)" stroke="var(--tile-line)"/><path d="M13 30 V34 M22 26 V38 M42 26 V38 M51 30 V34" fill="none" stroke="var(--glyph)" stroke-width="6" stroke-linecap="square"/><rect x="28" y="20" width="8" height="24" fill="#8C52EE"/></svg>
  <span class="word">book2audio</span><span id="mac"></span>
  <span class="bar-actions">
    <span id="power" class="on"><i></i><span id="powertext">On</span></span>
    <button id="restart" class="quiet icon" aria-label="Restart book2audio" title="Restart, for example after an update. A book being read goes on where it stopped.">
      <svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M16 10a6 6 0 1 1-1.9-4.4"/><path d="M16.2 3.2v3.4h-3.4"/></svg></button>
    <button id="quit" class="quiet icon" aria-label="Turn book2audio off" title="Turn book2audio off. Everything read so far is kept.">
      <svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M10 3v7"/><path d="M6 5.3a6 6 0 1 0 8 0"/></svg></button>
  </span>
</div></header>

<div id="gone" class="hide center"><h2>book2audio is off</h2><p>Everything read so far is kept, and the queue will be there next time. To turn it on again, open book2audio from your Applications folder. This page reconnects by itself.</p></div>
<div id="back" class="hide center"><h2>Restarting</h2><p>This page comes back by itself in a few seconds. Nothing read so far is lost.</p></div>

<main>
  <section id="now" class="panel hide" aria-live="polite">
    <div class="now-top">
      <div class="with-cover"><img id="nowcover" class="cover hide" alt=""><span id="nowph" class="cover ph" aria-hidden="true"><svg viewBox="0 0 64 64" width="30" height="30"><path d="M13 30 V34 M22 26 V38 M42 26 V38 M51 30 V34" fill="none" stroke="var(--glyph)" stroke-width="6" stroke-linecap="square"/><rect x="28" y="20" width="8" height="24" fill="#8C52EE"/></svg></span><div><div id="nowkind"></div><h2 id="nowtitle"></h2></div></div>
      <div id="pct"></div>
    </div>
    <div id="left"></div>
    <div id="segs" aria-label="Chapters of this book"></div>
    <div class="now-line"><span id="chname"></span><span id="chpct" class="soft"></span></div>
    <div id="chbar" role="progressbar" aria-label="Current chapter" aria-valuemin="0" aria-valuemax="100"><div></div></div>
    <div id="nowerr" class="hide"></div>
    <div class="now-actions">
      <button id="stop">Pause</button>
      <span id="segnote" class="soft" style="font-size:13px"></span>
      <a id="more" style="margin-left:auto;font-size:13px">Show details</a>
    </div>
    <pre id="log" class="hide"></pre>
  </section>

  <section id="queue" class="panel hide">
    <h3>Queue</h3>
    <div id="qlist"></div>
    <div id="listen" class="hide">
      <div class="lhead"><b class="t" id="ltitle"></b><a id="lclose" href="#">Close</a></div>
      <label class="field" id="lchapwrap">Chapter<select id="lchap"></select></label>
      <audio id="lplayer" controls preload="metadata"></audio>
      <span class="soft" id="lnote">Starts again where you stopped listening.</span>
    </div>
    <div class="row">
      <button id="qstart" class="main">Start reading</button>
      <span id="qnote" class="soft" style="font-size:13px"></span>
    </div>
  </section>

  <div id="drop" tabindex="0" role="button"><strong>Drop an ebook here, or click to choose one</strong><span>EPUB, AZW3, MOBI or PDF, without DRM.</span></div>
  <input id="file" type="file" accept=".epub,.azw3,.azw,.mobi,.pdf" multiple class="hide">
  <p id="err" role="alert"></p>
  <ol id="steps"><li><b>Drop a book</b>Its language is detected and a voice is chosen for your Mac.</li><li><b>Keep the whole book, or pick chapters</b>One click starts the reading.</li><li><b>Listen</b>The audiobook is ready when the reading ends. It can be paused at any time.</li></ol>

  <section id="book" class="panel hide">
    <div id="tabs" role="tablist" aria-label="Books to set up" class="hide"></div>
    <p id="tabnote" class="hide"></p>
    <div class="book-head">
      <div class="with-cover"><img id="bookcover" class="cover hide" alt=""><span id="bookph" class="cover ph" aria-hidden="true"><svg viewBox="0 0 64 64" width="30" height="30"><path d="M13 30 V34 M22 26 V38 M42 26 V38 M51 30 V34" fill="none" stroke="var(--glyph)" stroke-width="6" stroke-linecap="square"/><rect x="28" y="20" width="8" height="24" fill="#8C52EE"/></svg></span><div><h2 id="title"></h2><div id="series" class="hide"></div><div id="meta"></div></div></div>
      <button id="closebook" class="quiet" aria-label="Close this book">Close</button>
    </div>
    <div id="plan"><div><span>Language</span><b id="planlang"></b></div><div><span>Voice</span><b id="planvoice"></b></div><div><span>Model</span><b id="planmodel"></b></div><a id="change" aria-expanded="false" aria-controls="opts">Change</a></div>
    <div id="opts" class="hide">
    <div class="settings">
      <label class="field"><span>Language<span id="langnote"></span></span><select id="lang"></select></label>
      <label class="field">Voice model<select id="model"><option value="voxtral-4bit" data-label="Natural (Voxtral 4-bit)"></option><option value="voxtral" data-label="Natural, full size (Voxtral, slower)"></option><option value="kyutai" data-label="Kyutai TTS (experimental)"></option><option value="pocket" data-label="Light, on the CPU (Pocket TTS)"></option><option value="kokoro" data-label="Fast (Kokoro)"></option><option value="clone" data-label="Your own voice (experimental)"></option></select></label>
    </div>
    <div class="vhead"><span id="vlabel">Voice</span><span id="vnote"></span><a id="vall" class="hide"></a></div>
    <div id="voices" role="radiogroup" aria-labelledby="vlabel"></div><input type="hidden" id="voice">
    <div id="clonebox" class="hide">
      <h3>Add a voice</h3>
      <p>Read this aloud in a quiet room, at your normal pace. About 15 seconds are enough. A recording you already have works too.</p>
      <blockquote id="cscript"></blockquote>
      <div class="crow"><button type="button" id="crec">Record</button><span id="ctime"></span><a id="cfile">Choose a recording</a><input type="file" id="cpick" accept="audio/*,.m4a,.wav,.mp3,.aac" hidden></div>
      <audio id="cplay" controls class="hide"></audio>
      <div class="crow"><input type="text" id="cname" placeholder="Name of this voice" maxlength="40" aria-label="Name of this voice"></div>
      <label class="check"><input type="checkbox" id="cok"> This is my own voice, or the person has agreed to this use</label>
      <div class="crow"><button type="button" class="main" id="csave" disabled>Save this voice</button><span id="cnote">The recording stays on this Mac.</span></div>
    </div>
      <div class="optrow"><button id="compare">Compare models</button><button id="folder" class="quiet">Open folder</button></div>
    </div>
    <div id="summary"></div>
    <p id="again" class="hide">Some chapters were made with another voice. With this voice the book is read again, and the old chapters go to the Trash.</p>
    <div id="oldsay" class="hide"><span id="oldsaytext"></span><button type="button" id="oldsaybtn"></button></div>
    <details id="names"><summary><b>Pronunciation</b><span id="ncount"></span></summary><div id="nbody">
      <p>If the voice says a name badly, write it the way it sounds: Loque for Locke. Only the voice changes: the book's text and the chapter titles stay as they are.</p>
      <div id="noffer" class="hide"><span>Already corrected in another book:</span><span id="nofferlist"></span><button type="button" id="nreuse">Reuse them</button></div>
      <p id="nnote"></p>
      <div id="nlist"></div>
      <div id="nadd"><input type="text" id="nname" maxlength="100" placeholder="Another name or word" aria-label="Another name or word"><input type="text" id="nsay" maxlength="100" placeholder="How it sounds" aria-label="How it sounds"><button type="button" id="nsave">Add</button></div>
    </div></details>
    <div class="pick"><h3>Chapters</h3><a id="all">All chapters</a><a id="todo">Only those not done</a><a id="none">None</a></div>
    <div id="chapters"></div>
    <div class="icloud" id="icloud"><label class="check"><input type="checkbox" id="iphone" checked> Also send it to my iPhone (iCloud Drive)</label>
      <span class="info"><button type="button" class="i" aria-label="What does this do?" aria-describedby="tip">i</button>
        <span id="tip" role="tooltip">When the book is finished, its audiobook file (.m4b) is copied to iCloud Drive, in a folder named Audiobooks. From there it appears on your iPhone and your other Apple devices: open the Files app, then iCloud Drive, then Audiobooks. The original stays on this Mac.</span></span></div>
    <div class="actions">
      <button id="preview" class="quiet">Hear one minute first</button>
      <button id="add" class="main">Create the audiobook</button>
    </div>
    <audio id="player" controls class="hide"></audio>
    <div id="cmp" class="hide"><h3 style="margin-top:20px">Same passage, each model, timed on this Mac</h3><div id="cmprows"></div></div>
  </section>
</main>
<div id="toast" role="status"></div>

<script>
// ---- French interface when the browser is in French. English otherwise, and whenever the language cannot be read.
// The page is written in English. In French, every piece of text is swapped as it reaches the screen:
// whole sentences from WORDS, sentences with a name or a number in them from RULES.
let FR = false;
try { FR = String(navigator.language || (navigator.languages || [])[0] || "").toLowerCase().startsWith("fr"); } catch (e) { FR = false; }
const LANGS = { French:"français", English:"anglais", Spanish:"espagnol", German:"allemand", Italian:"italien", Portuguese:"portugais",
  Dutch:"néerlandais", Hindi:"hindi", Arabic:"arabe", Japanese:"japonais", Chinese:"chinois" };
const NOTES = { Woman:"Femme", Man:"Homme", American:"américain", British:"britannique", default:"par défaut", Default:"Par défaut",
  "foreign accent":"accent étranger", Casual:"Décontracté", Cheerful:"Enjoué", Neutral:"Neutre", ...LANGS };
const MODELS_FR = { "Natural (Voxtral 4-bit)":"Naturel (Voxtral 4-bit)", "Natural, full size (Voxtral, slower)":"Naturel, taille complète (Voxtral, plus lent)",
  "Kyutai TTS (experimental)":"Kyutai TTS (expérimental)", "Light, on the CPU (Pocket TTS)":"Léger, sur le processeur (Pocket TTS)",
  "Fast (Kokoro)":"Rapide (Kokoro)", "Your own voice (experimental)":"Votre propre voix (expérimental)" };
const WORDS = { ...MODELS_FR,
  "The voice models need a Mac with Apple Silicon (M1 or later): mlx-audio is not available here.":
    "Les modèles de voix demandent un Mac avec une puce Apple (M1 ou plus récent) : mlx-audio n'est pas disponible ici.",
  "Reading PDF files needs the pypdfium2 package. Update book2audio, or run:  uv tool install --force book2audio":
    "La lecture des fichiers PDF demande le module pypdfium2. Mettez book2audio à jour, ou lancez :  uv tool install --force book2audio",
  "The disk is full. Free up some space, then start the queue again: everything read so far is kept.":
    "Le disque est plein. Libérez de la place, puis relancez la file : tout ce qui a déjà été lu est gardé.",
  "Not copied to iCloud Drive: it is not enabled on this Mac.": "Pas copié dans iCloud Drive : il n'est pas activé sur ce Mac.",
  "Not copied to iCloud Drive: the copy failed. The audiobook is in its folder on this Mac.":
    "Pas copié dans iCloud Drive : la copie a échoué. Le livre audio est dans son dossier sur ce Mac.",
  "On":"Allumé", "Off":"Éteint", "book2audio is off":"book2audio est éteint", "book2audio (off)":"book2audio (éteint)",
  "Everything read so far is kept, and the queue will be there next time. To turn it on again, open book2audio from your Applications folder. This page reconnects by itself.":
    "Tout ce qui a été lu est conservé, et la file d'attente sera là la prochaine fois. Pour le rallumer, ouvrez book2audio depuis votre dossier Applications. Cette page se reconnecte toute seule.",
  "Restarting":"Redémarrage", "This page comes back by itself in a few seconds. Nothing read so far is lost.":"Cette page revient toute seule dans quelques secondes. Rien de ce qui a été lu n'est perdu.",
  "Restart book2audio":"Redémarrer book2audio", "Restart, for example after an update. A book being read goes on where it stopped.":"Redémarrer, par exemple après une mise à jour. Un livre en cours reprend là où il s'est arrêté.",
  "Turn book2audio off":"Éteindre book2audio", "Turn book2audio off. Everything read so far is kept.":"Éteindre book2audio. Tout ce qui a été lu est conservé.",
  "Pause":"Pause", "Books to set up":"Livres à paramétrer", "Move up":"Monter", "Move down":"Descendre",
  "Drag to change the order. The book being read stays where it is.":"Glissez pour changer l'ordre. Le livre en cours de lecture reste à sa place.", "Show details":"Afficher les détails", "Hide details":"Masquer les détails", "Queue":"File d'attente",
  "Start reading":"Lancer la lecture", "Resume reading":"Reprendre la lecture",
  "Drop an ebook here, or click to choose one":"Déposez un livre numérique ici, ou cliquez pour en choisir un", "Add another ebook":"Ajouter un autre livre",
  "EPUB, AZW3, MOBI or PDF, without DRM.":"EPUB, AZW3, MOBI ou PDF, sans DRM.",
  "Drop a book":"Déposez un livre", "Its language is detected and a voice is chosen for your Mac.":"Sa langue est détectée et une voix est choisie pour votre Mac.",
  "Keep the whole book, or pick chapters":"Gardez tout le livre, ou choisissez des chapitres", "One click starts the reading.":"Un clic lance la lecture.",
  "Listen":"Écoutez", "The audiobook is ready when the reading ends. It can be paused at any time.":"Le livre audio est prêt à la fin de la lecture. Elle peut être mise en pause à tout moment.",
  "Model":"Modèle", "Change":"Modifier", "Hide options":"Masquer les options", "To record":"À enregistrer",
  "Hear one minute first":"Écouter une minute d'abord", "Create the audiobook":"Créer le livre audio",
  "Close":"Fermer", "Close this book":"Fermer ce livre", "Language":"Langue", "Voice model":"Modèle de voix", "Voice":"Voix",
  "Chapters of this book":"Chapitres de ce livre", "Current chapter":"Chapitre en cours",
  "Add a voice":"Ajouter une voix",
  "Read this aloud in a quiet room, at your normal pace. About 15 seconds are enough. A recording you already have works too.":
    "Lisez ce texte à voix haute dans une pièce calme, à votre rythme habituel. Une quinzaine de secondes suffisent. Un enregistrement que vous avez déjà convient aussi.",
  "Record":"Enregistrer", "Record again":"Recommencer", "Stop":"Arrêter", "Choose a recording":"Choisir un enregistrement",
  "Name of this voice":"Nom de cette voix", "My voice":"Ma voix",
  "This is my own voice, or the person has agreed to this use":"C'est ma propre voix, ou la personne a donné son accord pour cet usage",
  "Save this voice":"Enregistrer cette voix", "The recording stays on this Mac.":"L'enregistrement reste sur ce Mac.",
  "Your recording":"Votre enregistrement", "Kyutai voice":"Voix Kyutai", "Delete":"Supprimer", "Delete for good?":"Supprimer définitivement ?", "Sample failed":"Échantillon en échec",
  "No voice yet: add one below.":"Aucune voix pour l'instant : ajoutez-en une ci-dessous.", "Creating samples...":"Création des échantillons...",
  "Press play to hear a voice.":"Appuyez sur lecture pour écouter une voix.",
  "Press play to hear a voice. A dashed button creates its sample first.":"Appuyez sur lecture pour écouter une voix. Un bouton en pointillés crée d'abord son échantillon.",
  "Press play to hear a voice. Its sample is created the first time, then kept on this Mac.":"Appuyez sur lecture pour écouter une voix. Son échantillon est créé la première fois, puis conservé sur ce Mac.",
  "This sample could not be fetched. Press play again to create it on this Mac.":"Cet échantillon n'a pas pu être téléchargé. Appuyez de nouveau sur lecture pour le créer sur ce Mac.",
  "This browser cannot record. Choose a recording instead.":"Ce navigateur ne peut pas enregistrer. Choisissez plutôt un enregistrement.",
  "The microphone is not available. Allow it for this page, or choose a recording instead.":"Le micro n'est pas disponible. Autorisez-le pour cette page, ou choisissez plutôt un enregistrement.",
  "Chapters":"Chapitres", "All chapters":"Tous les chapitres", "Only those not done":"Seulement ceux qui restent", "None":"Aucun",
  "done":"fait", "front matter":"pages liminaires", "other voice":"autre voix",
  "Some chapters were made with another voice. With this voice the book is read again, and the old chapters go to the Trash.":"Certains chapitres ont été faits avec une autre voix. Avec cette voix, le livre est relu et les anciens chapitres vont à la corbeille.",
  "Read again with this voice: the chapters made with the previous voice were moved to the Trash.":"Relu avec cette voix : les chapitres faits avec la voix précédente ont été mis à la corbeille.",
  "Its speed on this Mac is not known yet: run a comparison to measure it.":"Sa vitesse sur ce Mac n'est pas encore connue : lancez une comparaison pour la mesurer.",
  "That is more than a night.":"C'est plus d'une nuit.",
  "It carries on over the next nights: stop it in the morning and start it again in the evening, it resumes where it was.":
    "La lecture continue les nuits suivantes : arrêtez-la le matin et relancez-la le soir, elle reprend là où elle en était.",
  "Pronunciation":"Prononciation", "Correct how names are said.":"Corriger la façon de dire les noms.", "Another name or word":"Un autre nom ou mot", "How it sounds":"Comment ça se dit",
  "If the voice says a name badly, write it the way it sounds: Loque for Locke. Only the voice changes: the book's text and the chapter titles stay as they are.":
    "Si la voix dit mal un nom, écrivez-le comme il se prononce : Loque pour Locke. Seule la voix change : le texte du livre et les titres des chapitres restent tels quels.",
  "Already corrected in another book:":"Déjà corrigés dans un autre livre :", "Reuse them":"Les reprendre", "Names corrected in another book can be reused.":"Des noms corrigés dans un autre livre peuvent être repris.",
  "Add":"Ajouter", "said as written":"dit comme écrit", "Looking for the names...":"Recherche des noms...", "No name comes back often in this book. You can add one below.":"Aucun nom ne revient souvent dans ce livre. Vous pouvez en ajouter un ci-dessous.",
  "Names can be heard when nothing else is being read.":"Les noms s'écoutent quand rien d'autre n'est en cours de lecture.", "Saying a name":"Lecture d'un nom", "Write a name first.":"Écrivez d'abord un nom.", "This name is ready: press play.":"Ce nom est prêt : appuyez sur lecture.",
  "Press play to hear a name in a sentence of the book, with the chosen voice.":"Appuyez sur lecture pour entendre un nom dans une phrase du livre, avec la voix choisie.",
  "old pronunciation":"ancienne prononciation", "Read it again":"Le relire", "Read them again":"Les relire", "Keep it as it is":"Le garder tel quel", "Keep them as they are":"Les garder tels quels",
  "1 finished chapter says a corrected name the old way. It is kept.":"Un chapitre terminé dit encore un nom à l'ancienne façon. Il est gardé.",
  "Tick at least one chapter.":"Cochez au moins un chapitre.", "Add a voice first: this model reads with a voice you give it.":"Ajoutez d'abord une voix : ce modèle lit avec une voix que vous lui donnez.",
  "Also send it to my iPhone (iCloud Drive)":"L'envoyer aussi sur mon iPhone (iCloud Drive)", "What does this do?":"À quoi ça sert ?",
  "When the book is finished, its audiobook file (.m4b) is copied to iCloud Drive, in a folder named Audiobooks. From there it appears on your iPhone and your other Apple devices: open the Files app, then iCloud Drive, then Audiobooks. The original stays on this Mac.":
    "Quand le livre est terminé, son fichier de livre audio (.m4b) est copié dans iCloud Drive, dans un dossier nommé Audiobooks. Il apparaît alors sur votre iPhone et vos autres appareils Apple : ouvrez l'app Fichiers, puis iCloud Drive, puis Audiobooks. L'original reste sur ce Mac.",
  "Play a 1-minute preview":"Écouter un aperçu d'une minute", "Compare models":"Comparer les modèles", "Open folder":"Ouvrir le dossier", "Remove":"Retirer",
  "Play the audiobook":"Écouter le livre audio", "Chapter":"Chapitre", "Starts again where you stopped listening.":"Reprend là où vous vous étiez arrêté.",
  "This audiobook could not be played here. Open its folder to find the .m4b file.":"Ce livre audio n'a pas pu être lu ici. Ouvrez son dossier pour trouver le fichier .m4b.",
  "No audio yet for this book.":"Pas encore d'audio pour ce livre.",
  "Add to the queue":"Ajouter à la file", "Same passage, each model, timed on this Mac":"Même passage, chaque modèle, chronométré sur ce Mac",
  "Waiting":"En attente", "Reading now":"Lecture en cours", "Ready":"Prêt", "Failed":"Échec",
  "Copied to iCloud Drive. On your iPhone: Files, iCloud Drive, Audiobooks, then open the .m4b file in an audiobook player.":
    "Copié dans iCloud Drive. Sur votre iPhone : Fichiers, iCloud Drive, Audiobooks, puis ouvrez le fichier .m4b dans un lecteur de livres audio.",
  "The audiobook is the .m4b file in its folder.":"Le livre audio est le fichier .m4b dans son dossier.",
  "Everything in the queue has been read.":"Toute la file d'attente a été lue.", "The queue is finished.":"La file d'attente est terminée.",
  "Working":"En cours", "Stopped on an error":"Arrêté sur une erreur", "Getting the voice model ready...":"Préparation du modèle de voix...",
  "Starting the reading...":"Début de la lecture...",
  "Getting ready":"Préparation", "Preview":"Aperçu", "Comparing models":"Comparaison des modèles", "Creating voice samples":"Création des échantillons de voix",
  "Creating a voice sample":"Création d'un échantillon de voix", "Finishing":"Finalisation", "finishing":"Finalisation",
  "Estimating the time left...":"Estimation du temps restant...", "estimating the time left...":"Estimation du temps restant...",
  "Pausing after this passage. The position is saved.":"Pause après ce passage. La position est enregistrée.",
  "Already working. Stop it first.":"Déjà en cours. Arrêtez d'abord.", "Already working.":"Déjà en cours.", "Choose a book first.":"Choisissez d'abord un livre.",
  "Confirm first that this is your voice, or that the person agrees.":"Confirmez d'abord que c'est votre voix, ou que la personne est d'accord.",
  "This recording is too big. 10 to 20 seconds are enough.":"Cet enregistrement est trop gros. 10 à 20 secondes suffisent.",
  "This file is not a recording that can be read.":"Ce fichier n'est pas un enregistrement lisible.",
  "Wait until nothing is being read.":"Attendez que plus rien ne soit en cours de lecture.",
  "Voice samples can be created when nothing else is being read.":"Les échantillons de voix se créent quand rien d'autre n'est en cours de lecture.",
  "This model has no such voice in this language.":"Ce modèle n'a pas cette voix dans cette langue.", "This model is too big for this Mac.":"Ce modèle est trop gros pour ce Mac.",
  "This book is being read right now.":"Ce livre est en cours de lecture.",
  "This model reads with a voice you give it: record or choose one first.":"Ce modèle lit avec une voix que vous lui donnez : enregistrez-en ou choisissez-en une d'abord." };
Object.keys(LANGS).forEach(k => { WORDS[k] = LANGS[k][0].toUpperCase() + LANGS[k].slice(1); });
Object.assign(WORDS, { Woman:"Femme", Man:"Homme", Casual:"Décontracté", Cheerful:"Enjoué", Default:"Par défaut", Neutral:"Neutre",
  "Reading...":"Lecture...", "This book is no longer open. Drop it again.":"Ce livre n'est plus ouvert. Déposez-le à nouveau.",
  "The queue has just changed. Try again.":"La file vient de changer. Réessayez.",
  "No readable text found in this book: it is protected (DRM) or made of scanned images. Use an EPUB without DRM, or a PDF whose text can be selected.":
    "Aucun texte lisible dans ce livre : il est protégé (DRM) ou fait d'images scannées. Utilisez un EPUB sans DRM, ou un PDF dont le texte peut être sélectionné.",
  // why a book failed, and what to do (NO_MEMORY, NO_NETWORK... in the Python code: the same words)
  "This Mac ran out of memory for this voice. Quit the other apps, then try again: everything read so far is kept. If it happens again, choose a lighter voice model.":
    "Ce Mac a manqué de mémoire pour cette voix. Quittez les autres applications, puis réessayez : tout ce qui a déjà été lu est gardé. Si cela recommence, choisissez un modèle de voix plus léger.",
  "The voice model could not be downloaded. Check that this Mac is connected to the internet, then try again. It is downloaded only once.":
    "Le modèle de voix n'a pas pu être téléchargé. Vérifiez que ce Mac est connecté à Internet, puis réessayez. Il n'est téléchargé qu'une seule fois.",
  "The voice could not start. Restart book2audio, then try again: everything read so far is kept. If it fails again, choose another voice model.":
    "La voix n'a pas pu démarrer. Redémarrez book2audio, puis réessayez : tout ce qui a déjà été lu est gardé. Si l'échec revient, choisissez un autre modèle de voix.",
  "The voice got stuck several times in a row. Restart book2audio, then try again: it goes on where it stopped. If it gets stuck at the same place, choose another voice or model.":
    "La voix s'est bloquée plusieurs fois de suite. Redémarrez book2audio, puis réessayez : la lecture reprend là où elle s'est arrêtée. Si elle se bloque au même endroit, choisissez une autre voix ou un autre modèle.",
  "A part of book2audio that writes the audio files (ffmpeg) is missing. Install book2audio again, as the first time, then try again: everything read so far is kept.":
    "Un composant de book2audio qui écrit les fichiers audio (ffmpeg) est manquant. Réinstallez book2audio comme la première fois, puis réessayez : tout ce qui a déjà été lu est gardé.",
  "This book file could not be opened: it may be damaged or protected (DRM). Try another copy of the book, ideally an EPUB without DRM.":
    "Ce fichier de livre n'a pas pu être ouvert : il est peut-être abîmé ou protégé (DRM). Essayez une autre copie du livre, de préférence un EPUB sans DRM.",
  "The copy of this book that book2audio keeps is missing. Remove the book from the queue, then drop it again.":
    "La copie de ce livre gardée par book2audio a disparu. Retirez le livre de la file, puis déposez-le à nouveau.",
  "An unexpected problem stopped this book. Try again: everything read so far is kept. If it fails again, restart book2audio, then try another voice model.":
    "Un problème inattendu a arrêté ce livre. Réessayez : tout ce qui a déjà été lu est gardé. Si l'échec revient, redémarrez book2audio, puis essayez un autre modèle de voix." });
const num = s => String(s).replace(".", ",");
const RULES = [
  [/^([^:]+) needs uv to install itself \((https:\/\/docs\.astral\.sh\/uv\/)\)\.$/, (m, label, url) => `${MODELS_FR[label] || label} a besoin de uv pour s'installer (${url}).`],
  [/^(.+?), (recommended|too big for this Mac|tight on this Mac|no (\w+) voice)$/, (m, label, tail, lang) => !MODELS_FR[label] ? m :
    MODELS_FR[label] + (tail === "recommended" ? ", recommandé" : tail.startsWith("too") ? ", trop gros pour ce Mac" : tail.startsWith("tight") ? ", juste sur ce Mac" : `, pas de voix en ${LANGS[lang] || lang}`)],
  [/^, (\w+) according to the book$/, (m, lang) => `, ${LANGS[lang] || lang} d'après le livre`],
  [/^(.*), saved in (~?\/.*)$/, (m, who, where) => `${who}, enregistré dans ${where}`],
  [/^(\d+) chapters?, (.+) of audio\.$/, (m, n, d) => `${n} chapitre${n === "1" ? "" : "s"}, ${num(d)} d'audio.`],
  [/^About (.+) to create on this Mac with this model\.$/, (m, d) => `Environ ${num(d)} à créer sur ce Mac avec ce modèle.`],
  [/^Read with (.+) instead: about (.+)\.$/, (m, label, d) => `Lire avec ${MODELS_FR[label] || label} à la place : environ ${num(d)}.`],
  [/^About (.+) left \(done around (.+)\)$/i, (m, d, t) => `Encore environ ${d} (fin vers ${t})`],
  [/^Getting the voice model ready, about (.+)\.\.\.$/, (m, d) => `Préparation du modèle de voix, environ ${d}...`],
  [/^About (.+) for the book \(done around (.+)\)\.$/, (m, d, t) => `Environ ${d} pour le livre (fin vers ${t}).`],
  [/^Reading (\d+) books\.\.\.$/, (m, n) => `Lecture de ${n} livres...`],
  [/^Reading (.+)\.\.\.$/, (m, f) => `Lecture de ${f}...`],
  [/^(\d+) books to set up\. Each one goes into the queue when you click Create the audiobook; the reading starts with the first\.$/,
    (m, n) => `${n} livres à paramétrer. Chacun rejoint la file quand vous cliquez sur Créer le livre audio ; la lecture commence dès le premier.`],
  [/^(\d+) books to set up\. Each one goes into the queue when you click Add to the queue\.$/,
    (m, n) => `${n} livres à paramétrer. Chacun rejoint la file quand vous cliquez sur Ajouter à la file.`],
  [/^Move (.+) up$/, (m, t) => `Monter ${t}`, true], [/^Move (.+) down$/, (m, t) => `Descendre ${t}`, true],
  [/^(\d+) of (\d+) chapters$/, (m, a, b) => `${a} sur ${b} chapitres`],
  [/^(\d+) of (\d+) chapters done$/, (m, a, b) => `${a} chapitres terminés sur ${b}`],
  [/^(\d+)% of this (chapter|passage)$/, (m, p, w) => `${p} % de ce ${w === "chapter" ? "chapitre" : "passage"}`],
  [/^(\d+) books? waiting$/, (m, n) => `${n} livre${n === "1" ? "" : "s"} en attente`],
  [/^(\d+) books? waiting, about (.+) of reading$/, (m, n, d) => `${n} livre${n === "1" ? "" : "s"} en attente, environ ${d} de lecture`],
  [/^Whole queue: about (.+) left \(done (tomorrow )?around (.+)\)$/, (m, d, t, c) => `Toute la file : encore environ ${d} (fin ${t ? "demain " : ""}vers ${c})`],
  [/^Whole queue: about (.+) left \(done in (\d+) days\)$/, (m, d, n) => `Toute la file : encore environ ${d} (fin dans ${n} jours)`],
  [/^Book (\d+) of (\d+)$/, (m, a, b) => `Livre ${a} sur ${b}`],
  [/^Failed: (.*)$/s, (m, why) => `Échec : ${french(why)}`],
  [/^Another voice was used before: (\d+) chapters? moved to the Trash, the book is read again from the start\.$/,
    (m, n) => `Une autre voix avait été utilisée : ${n} chapitre${n === "1" ? " mis" : "s mis"} à la corbeille, le livre est relu depuis le début.`],
  [/^(\d+) passages? the voice could not read (?:was|were) left out\.$/, (m, n) => n === "1" ? "Un passage que la voix n'a pas su lire a été omis." : `${n} passages que la voix n'a pas su lire ont été omis.`],
  [/^Not enough free space on the disk: this book needs about ([\d.]+) (GB|MB), and ([\d.]+) (GB|MB) are free\. Free up some space, then start again\.$/,
    (m, a, u, b, v) => `Pas assez de place sur le disque : ce livre a besoin d'environ ${num(a)} ${u === "GB" ? "Go" : "Mo"}, et ${num(b)} ${v === "GB" ? "Go" : "Mo"} sont libres. Libérez de la place, puis relancez.`],
  [/^The voice could not read (\d+) passages in a row\. Start the queue again; if it fails at the same place, try another voice or model\.$/,
    (m, n) => `La voix n'a pas su lire ${n} passages de suite. Relancez la file ; si l'échec revient au même endroit, essayez une autre voix ou un autre modèle.`],
  [/^(.+) did not answer for (\d+) minutes: it will be started again\.$/, (m, v, n) => `${v} n'a pas répondu pendant ${n} minutes : il va être relancé.`],
  [/^Comparing models: (.+)$/, (m, model) => `Comparaison des modèles : ${french(model)}`],
  // why a dropped book cannot be read: "scan.pdf: scan.pdf has no text..."
  [/^(.+) holds pages as images or a PDF, not text that can be read aloud\.$/, (m, f) => `${f} contient des pages en images ou un PDF, pas un texte à lire à voix haute.`],
  [/^(.+) is DRM-protected and cannot be read\.$/, (m, f) => `${f} est protégé par DRM et ne peut pas être lu.`],
  [/^(.+) could not be opened \((.*)\)\. Converting it to EPUB with Calibre may work\.$/s, (m, f, e) => `${f} n'a pas pu être ouvert (${e}). Le convertir en EPUB avec Calibre peut marcher.`],
  [/^(.+) is not a book this app can read: use an EPUB, AZW3, MOBI or PDF file\.$/, (m, f) => `${f} n'est pas un livre que l'app sait lire : utilisez un fichier EPUB, AZW3, MOBI ou PDF.`],
  [/^(.+) is password-protected and cannot be read\.$/, (m, f) => `${f} est protégé par un mot de passe et ne peut pas être lu.`],
  [/^(.+) is not a readable PDF file \((.*)\)\.$/s, (m, f, e) => `${f} n'est pas un fichier PDF lisible (${e}).`],
  [/^(.+) has no text to read aloud: its pages are scanned images\. Run it through OCR first\.$/, (m, f) => `${f} n'a pas de texte à lire : ses pages sont des images scannées. Passez-le d'abord dans un logiciel de reconnaissance de texte (OCR).`],
  [/^(.+) is not a readable EPUB file\.$/, (m, f) => `${f} n'est pas un fichier EPUB lisible.`],
  [/^(\.\w+) files need Calibre to be converted first\.\s*Install it with:\s*(.+)$/s, (m, ext, how) => `Les fichiers ${ext} doivent d'abord être convertis avec Calibre. Installez-le avec : ${how}`],
  [/^Calibre could not convert this file\.( The file is DRM-protected: Calibre cannot open it\.)?(.*)$/s, (m, drm, rest) => `Calibre n'a pas pu convertir ce fichier.${drm ? " Le fichier est protégé par DRM : Calibre ne peut pas l'ouvrir." : ""}${rest}`],
  [/^([^:\n]+\.\w{2,5}): (.+)$/s, (m, f, why) => { const t = french(why); return t === why ? m : `${f} : ${t}`; }],
  [/^(.+), voice (\d+) of (\d+)$/, (m, model, a, b) => `${model}, voix ${a} sur ${b}`],
  [/^Create (all|the missing) (\d+) samples(?:, about (\d+) min)?$/, (m, which, n, min) => `Créer les ${n} échantillons${which === "all" ? "" : " manquants"}${min ? `, environ ${min} min` : ""}`],
  [/^Creating the sample of (.+)$/, (m, v) => `Création de l'échantillon de ${french(v)}`],
  [/^Create and play the sample of (.+)$/, (m, v) => `Créer et écouter l'échantillon de ${french(v)}`],
  [/^Play (.+)$/, (m, v) => `Écouter ${french(v)}`, "label"], [/^Stop (.+)$/, (m, v) => `Arrêter ${french(v)}`, "label"],
  [/^Hear (.+)$/, (m, v) => `Écouter ${v}`, "label"], [/^How to say (.+)$/, (m, v) => `Comment dire ${v}`, "label"],
  [/^Read all (\d+) again$/, (m, n) => `Relire les ${n}`],
  [/^(\d+) names? corrected$/, (m, n) => n === "1" ? "1 nom corrigé" : `${n} noms corrigés`],
  [/^(\d+) finished chapters say a corrected name the old way\. They are kept\.$/, (m, n) => `${n} chapitres terminés disent encore un nom à l'ancienne façon. Ils sont gardés.`],
  [/^(\d+) chapters? will be read again with the new pronunciation\. The old version goes to the Trash once the new one is ready\.$/,
    (m, n) => `${n === "1" ? "Un chapitre sera relu" : `${n} chapitres seront relus`} avec la nouvelle prononciation. L'ancienne version va à la corbeille une fois la nouvelle prête.`],
  [/^Deleted: (.+)$/, (m, v) => `Supprimé : ${v}`],
  [/^Voice saved: (.+)\. Press play to hear it read\.$/, (m, v) => `Voix enregistrée : ${v}. Appuyez sur lecture pour l'entendre lire.`],
  [/^The sample of (.+) is ready: press play\.$/, (m, v) => `L'échantillon de ${v} est prêt : appuyez sur lecture.`],
  [/^Added to the queue: (.+)$/s, (m, v) => `Ajouté à la file : ${v}`],
  [/^Reading started: (.+)$/s, (m, v) => `Lecture lancée : ${v}`],
  [/^(\d+) s, that is enough$/, (m, n) => `${n} s, c'est suffisant`],
  [/^([\d.]+)x real time: (\d+) s of audio in (\d+) s$/, (m, x, a, c) => `${num(x)}x le temps réel : ${a} s d'audio en ${c} s`],
  [/^on (.+), (\d+) GB$/, (m, chip, gb) => `sur ${chip}, ${gb} Go`],
  [/^This recording lasts (\d+) seconds\. 10 to 20 seconds of speech work best\.$/, (m, n) => `Cet enregistrement dure ${n} secondes. 10 à 20 secondes de parole donnent le meilleur résultat.`],
  [/^Series: (.+?)(?:, volume ([\d.]+))?$/s, (m, s, v) => `Série : ${s}` + (v ? `, tome ${num(v)}` : "")],
  [/^([A-Za-z ]+(?:, [A-Za-z ]+)+)$/, (m, list) => { const parts = list.split(", "); return parts.every(p => NOTES[p]) ? parts.map(p => NOTES[p]).join(", ") : m; }],
];
function french(s, label) {                          // label: the text is a button's spoken label, not text on the page
  const core = s.trim(); if (!core) return s;
  let out = Object.prototype.hasOwnProperty.call(WORDS, core) ? WORDS[core] : null;
  if (out === null) for (const [re, fn, only] of RULES) { if (only && !label) continue; const m = core.match(re); if (m) { out = fn(...m); break; } }
  return out === null || out === core ? s : s.replace(core, () => out);
}
const KEEP = "#log, #title, #chapters .t, .q .t, #ltitle, #lchap option, #tabs, #cscript, .nn, #nofferlist, script, style";      // the book's own words stay as they are
const ATTRS = ["title", "aria-label", "placeholder"];
const labels = node => ATTRS.forEach(a => { const v = node.getAttribute(a); if (v) { const t = french(v, true); if (t !== v) node.setAttribute(a, t); } });
function translate(node) {
  if (node.nodeType === 3) { const box = node.parentElement; if (!box) return;
    if (box.closest(KEEP) && !box.closest(".tagk")) return;
    if (box.closest("#nowtitle") && !/, voice \d+ of \d+$/.test(node.nodeValue)) return;      // a book title, or a model and its voice
    const t = french(node.nodeValue); if (t !== node.nodeValue) node.nodeValue = t; return; }
  if (node.nodeType !== 1 || node.matches("script, style, #log")) return;
  labels(node); node.childNodes.forEach(translate);
}
if (FR) try {
  document.documentElement.lang = "fr"; translate(document.body);
  new MutationObserver(list => list.forEach(m => { if (m.type === "childList") m.addedNodes.forEach(translate); else if (m.type === "attributes") labels(m.target); else translate(m.target); }))
    .observe(document.documentElement, { childList:true, subtree:true, characterData:true, attributes:true, attributeFilter:ATTRS });
} catch (e) { FR = false; }
const $ = id => document.getElementById(id);
const STATUS = { waiting:"Waiting", running:"Reading now", done:"Ready", error:"Failed" };
let book = null, lastPreview = 0, timer = null, speeds = {}, quitting = false, restarting = false, offline = false, boot = "", wasRunning = false, toastTimer = null;
const api = (path, opts) => fetch(path, opts).then(async r => { const j = await r.json(); if (!r.ok) throw new Error(j.error || r.statusText); return j; });
const post = (path, data) => api(path, { method:"POST", body:JSON.stringify(data || {}) });
const fail = e => { $("err").textContent = e.message || e; };
const dur = h => h < 1 ? `${Math.max(1, Math.round(h * 60))} min` : `${h >= 10 ? Math.round(h) : h.toFixed(1)} h`;
const NIGHT_HOURS = 10;                                // longer than this, a book does not finish overnight
function quickerModel(hours) {                        // the best model, in the server's order, that reads the book in one night
  const c = book.catalog, cur = $("model").value;
  return ((c.order || {})[$("lang").value] || []).map(m => $("model").querySelector(`option[value="${m}"]`))
    .find(o => o && !o.disabled && o.value !== cur && speeds[o.value] && hours / speeds[o.value] <= NIGHT_HOURS) || null;
}
function toast(text) { $("toast").textContent = text; $("toast").classList.add("on"); clearTimeout(toastTimer); toastTimer = setTimeout(() => $("toast").classList.remove("on"), 2600); }

const ICON = { play:'<svg viewBox="0 0 12 12" width="11" height="11" aria-hidden="true"><path d="M3 1.5v9l7.5-4.5z" fill="currentColor"/></svg>',
               pause:'<svg viewBox="0 0 12 12" width="11" height="11" aria-hidden="true"><path d="M3.5 2v8M8.5 2v8" stroke="currentColor" stroke-width="2.4" fill="none"/></svg>',
               wait:'<svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true"><path d="M6 1.2a4.8 4.8 0 1 1-4.8 4.8" stroke="currentColor" stroke-width="1.6" fill="none" stroke-linecap="round"/></svg>' };
const vplayer = new Audio();
let samples = new Set(), sampleErrors = {}, sampling = "", wantPlay = "", playing = "", working = false;
let myVoices = [];
const READ_ALOUD = { fr:"Il y a des livres que l'on garde longtemps près de soi. On les ouvre le soir, quand la maison est calme, et l'on retrouve aussitôt les mêmes voix, les mêmes lieux, comme si rien n'avait changé depuis la dernière page. Voilà pourquoi j'aime tant qu'on me lise une histoire.",
  en:"Some books stay close to us for a long time. We open them in the evening, when the house is quiet, and we find the same voices and the same places at once, as if nothing had changed since the last page. That is why I love being read a story." };
const cloning = () => $("model").value === "clone";
const voiceList = () => cloning() ? myVoices.map(v => ({ id:v.id, name:v.name, note:"Your recording", stem:`clone--${$("lang").value}--${v.id}`, mine:true }))
  : ((book && book.catalog.voices[$("model").value]) || {})[$("lang").value] || [];
function fillVoices() {                               // one row per voice: click to choose it, play to hear it
  const list = voiceList(), keep = $("voice").value;
  $("voice").value = list.some(v => v.id === keep) ? keep : (list[0] || {}).id || "";
  vplayer.pause(); $("voices").innerHTML = "";
  $("clonebox").classList.toggle("hide", !cloning()); $("cscript").textContent = READ_ALOUD[$("lang").value] || READ_ALOUD.en;
  list.forEach(v => {
    const row = document.createElement("div"); row.className = "v"; row.tabIndex = 0; row.setAttribute("role", "radio"); row.dataset.id = v.id;
    row.innerHTML = '<button type="button" class="play"></button><span class="who"><span class="vn"></span><span class="vd"></span></span>';
    row.querySelector(".vn").textContent = v.name;
    row.onclick = () => { $("voice").value = v.id; paintVoices(); };
    row.onkeydown = e => { if (e.target === row && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); row.click(); } };
    row.querySelector(".play").onclick = e => { e.stopPropagation(); playVoice(v); };
    if (v.mine) { const del = document.createElement("button"); del.type = "button"; del.className = "del"; del.textContent = "Delete";
      del.onclick = e => { e.stopPropagation();
        if (del.dataset.sure) api("/myvoice/delete", { method:"POST", body:JSON.stringify({ id:v.id }) }).then(r => { myVoices = r.my_voices; fillVoices(); toast(`Deleted: ${v.name}`); }).catch(fail);
        else { del.dataset.sure = 1; del.textContent = "Delete for good?"; setTimeout(() => { delete del.dataset.sure; del.textContent = "Delete"; }, 4000); } };
      row.append(del); }
    $("voices").append(row);
  });
  paintVoices();
}
function paintVoices() {                              // only classes and labels change, so a sample that is playing keeps playing
  const list = voiceList(), missing = list.filter(v => !samples.has(v.stem));
  list.forEach((v, k) => { const row = $("voices").children[k]; if (!row) return;
    const ready = samples.has(v.stem), busy = sampling === v.stem, on = playing === v.stem && !vplayer.paused, bad = sampleErrors[v.stem];
    row.className = "v" + (v.id === $("voice").value ? " sel" : "") + (ready ? " ready" : "") + (busy ? " busy" : "") + (on ? " playing" : "") + (bad && !ready ? " bad" : "");
    row.setAttribute("aria-checked", v.id === $("voice").value);
    row.querySelector(".vd").textContent = bad && !ready ? "Sample failed" : v.note; row.title = bad && !ready ? bad : "";
    const b = row.querySelector(".play"), state = busy ? "wait" : on ? "pause" : "play";
    if (b.dataset.state !== state) { b.dataset.state = state; b.innerHTML = ICON[state]; }
    b.disabled = !ready && working;
    b.setAttribute("aria-label", busy ? `Creating the sample of ${v.name}` : on ? `Stop ${v.name}` : ready ? `Play ${v.name}` : `Create and play the sample of ${v.name}`); });
  const speed = speeds[$("model").value], secs = missing.length * 12 / (speed || 1) + 40;
  $("vnote").textContent = !list.length ? (cloning() ? "No voice yet: add one below." : "") : working && sampling ? "Creating samples..." : !missing.length ? "Press play to hear a voice."
    : samples.size && missing.length < list.length ? "Press play to hear a voice. A dashed button creates its sample first."
    : "Press play to hear a voice. Its sample is created the first time, then kept on this Mac.";
  $("vall").classList.toggle("hide", working || missing.length < 2);
  $("vall").textContent = `Create ${missing.length === list.length ? "all" : "the missing"} ${missing.length} samples` + (speed ? `, about ${Math.max(1, Math.round(secs / 60))} min` : "");
  showPlan(); markDone(); if (cloning() && !list.length) showOptions(true);
}
function startSample(v) { playing = v.stem; vplayer.src = "/voice?s=" + encodeURIComponent(v.stem); return vplayer.play(); }
vplayer.addEventListener("error", () => { playing = ""; poll(); toast("This sample could not be fetched. Press play again to create it on this Mac."); });
function playVoice(v) {
  if (playing === v.stem && !vplayer.paused) { vplayer.pause(); return; }
  if (samples.has(v.stem)) { startSample(v).catch(fail); return; }
  wantPlay = v.stem; makeSamples([v.id]);
}
function makeSamples(ids) { $("err").textContent = ""; post("/voices", { model:$("model").value, lang:$("lang").value, voices:ids }).then(poll).catch(e => { wantPlay = ""; fail(e); }); }
["play", "pause", "ended"].forEach(n => vplayer.addEventListener(n, paintVoices));
// ---- a voice of your own: record it in the page, or pick a file
let take = null, recorder = null, recTimer = null;
const canSave = () => { $("csave").disabled = !(take && $("cok").checked); };
function setTake(blob, ext) { take = { blob, ext }; $("cplay").src = URL.createObjectURL(blob); $("cplay").classList.remove("hide"); canSave(); }
function stopRecording() { if (recorder && recorder.state !== "inactive") recorder.stop(); }
$("crec").onclick = () => {
  if (recorder && recorder.state === "recording") return stopRecording();
  if (!navigator.mediaDevices || !window.MediaRecorder) return fail("This browser cannot record. Choose a recording instead.");
  navigator.mediaDevices.getUserMedia({ audio:true }).then(stream => {
    const chunks = [], started = Date.now(); recorder = new MediaRecorder(stream);
    recorder.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
    recorder.onstop = () => { clearInterval(recTimer); stream.getTracks().forEach(t => t.stop()); $("crec").classList.remove("on"); $("crec").textContent = "Record again";
      const type = recorder.mimeType || "audio/webm"; setTake(new Blob(chunks, { type }), type.includes("mp4") ? "m4a" : type.includes("ogg") ? "ogg" : "webm"); };
    recorder.start(); $("crec").classList.add("on"); $("crec").textContent = "Stop"; $("err").textContent = "";
    recTimer = setInterval(() => { const sec = Math.floor((Date.now() - started) / 1000); $("ctime").textContent = `${sec} s` + (sec < 10 ? "" : ", that is enough"); if (sec >= 30) stopRecording(); }, 250);
  }).catch(() => fail("The microphone is not available. Allow it for this page, or choose a recording instead."));
};
$("cfile").onclick = () => $("cpick").click();
$("cpick").onchange = e => { const f = e.target.files[0]; e.target.value = ""; if (!f) return;
  setTake(f, (f.name.split(".").pop() || "wav").toLowerCase()); $("ctime").textContent = f.name; if (!$("cname").value) $("cname").value = f.name.replace(/\.[^.]+$/, "").slice(0, 40); };
$("cok").onchange = canSave;
$("csave").onclick = () => { if (!take) return; $("csave").disabled = true; $("err").textContent = "";
  api("/myvoice", { method:"POST", headers:{ "X-Name":encodeURIComponent($("cname").value || "My voice"), "X-Ext":take.ext, "X-Consent":"yes" }, body:take.blob })
    .then(r => { myVoices = r.my_voices; take = null; $("cplay").classList.add("hide"); $("cplay").removeAttribute("src"); $("cname").value = ""; $("ctime").textContent = ""; $("cok").checked = false; $("crec").textContent = "Record";
      fillVoices(); $("voice").value = r.voice.id; paintVoices(); toast(`Voice saved: ${r.voice.name}. Press play to hear it read.`); })
    .catch(fail).finally(canSave); };
function showPlan() {                                   // what will be used, in three words
  if (!book) return;
  const opt = $("model").selectedOptions[0], v = voiceList().find(x => x.id === $("voice").value);
  $("planlang").textContent = book.catalog.languages[$("lang").value] || $("lang").value;
  $("planvoice").textContent = v ? v.name : cloning() ? "To record" : "";
  $("planmodel").textContent = opt ? opt.textContent : "";
  $("add").textContent = working ? "Add to the queue" : "Create the audiobook";
}
function showOptions(open) { $("opts").classList.toggle("hide", !open); $("plan").classList.toggle("open", open);
  $("change").textContent = open ? "Hide options" : "Change"; $("change").setAttribute("aria-expanded", open); }
$("iphone").onchange = () => { try { localStorage.setItem("book2audio.iphone", $("iphone").checked ? "yes" : "no"); } catch (e) {} };
$("change").onclick = () => showOptions($("opts").classList.contains("hide"));
function showVoices(s) {
  if (JSON.stringify(s.my_voices || []) !== JSON.stringify(myVoices)) { myVoices = s.my_voices || []; if (book && cloning()) fillVoices(); }
  samples = new Set(s.samples || []); sampleErrors = s.sample_errors || {}; sampling = s.sampling || ""; working = s.running;
  const v = wantPlay && voiceList().find(x => x.stem === wantPlay);
  if (v && samples.has(v.stem)) { wantPlay = ""; startSample(v).catch(() => toast(`The sample of ${v.name} is ready: press play.`)); }
  if (!s.running) wantPlay = "";
  paintVoices();
}
function fillModels() {                                // only the models that speak this language and fit this Mac can be picked
  const c = book.catalog, lang = $("lang").value, best = c.recommended[lang];
  [...$("model").options].forEach(o => { const fit = c.fits[o.value] || "fits", speaks = (c.speaks[o.value] || []).includes(lang);
    o.disabled = !speaks || fit === "no";
    o.textContent = o.dataset.label + (!speaks ? `, no ${c.languages[lang]} voice` : o.value === best ? ", recommended" : fit === "no" ? ", too big for this Mac" : fit === "tight" ? ", tight on this Mac" : ""); });
  $("model").value = best; fillVoices();
}
function countSelected() {
  const boxes = [...document.querySelectorAll("#chapters input:checked")];
  // Two different times: how long the audio lasts depends on the voice; the speeds are counted on the text, 900 characters a minute.
  const pace = (book.catalog.pace[$("model").value] || {})[$("lang").value] || 900, speed = speeds[$("model").value];
  const chars = boxes.reduce((s, b) => s + book.chapters[b.value - 1].chars, 0), hours = chars / 900 / 60;
  document.querySelectorAll("#chapters .m").forEach((m, k) => { m.textContent = `${Math.round(book.chapters[k].chars / pace)} min`; });
  $("summary").innerHTML = "";
  const b = document.createElement("b"); b.textContent = `${boxes.length} chapter${boxes.length === 1 ? "" : "s"}, ${dur(chars / pace / 60)} of audio.`;
  $("summary").append(b, boxes.length ? (speed ? ` About ${dur(hours / speed)} to create on this Mac with this model.` : " Its speed on this Mac is not known yet: run a comparison to measure it.") : " Tick at least one chapter.");
  if (boxes.length && speed && hours / speed > NIGHT_HOURS) nightTooShort(hours);
  $("add").disabled = !boxes.length; paintOld();
  return boxes.map(b => +b.value);
}
function nightTooShort(hours) {                       // offer a faster model; never switch by itself: the chosen one reads better
  $("summary").append(" That is more than a night.");
  const o = !book.chapters.some(c => c.done) && quickerModel(hours);     // chapters already made: one book, one voice
  if (!o) return $("summary").append(" It carries on over the next nights: stop it in the morning and start it again in the evening, it resumes where it was.");
  const btn = Object.assign(document.createElement("button"), { type:"button", className:"quiet",
    textContent:`Read with ${o.dataset.label} instead: about ${dur(hours / speeds[o.value])}.` });
  btn.onclick = () => { $("model").value = o.value; fillVoices(); countSelected(); showPlan(); };
  $("summary").append(" ", btn);
}
// A chapter made with another voice, model or language is not done for the one chosen: the book is read again with it.
// The server tells whether the choice a chapter was made with keeps it (`same`): the page only checks that it is the one chosen.
const sameReading = m => !m || (m.same && m.model === $("model").value && m.voice === $("voice").value && m.lang === $("lang").value);
function markDone() {
  const rows = [...$("chapters").children];
  if (!book || rows.length !== book.chapters.length) return;        // the rows of the book shown are not drawn yet
  let other = false, changed = false;
  rows.forEach((row, k) => { const c = book.chapters[k], was = row.dataset.state;
    const state = c.done ? (!sameReading(c.made) ? "other" : book.old && book.old.has(c.n) ? "old" : "done") : c.skip ? "skip" : "";
    other = other || state === "other";
    if (state === was) return;
    row.dataset.state = state; changed = true;
    row.classList.toggle("done", state === "done" || state === "old"); row.classList.toggle("skip", state === "skip");
    const box = row.querySelector("input");                         // only a change ticks or unticks: a choice made by hand stays
    if (state === "done" || state === "old" && was === "other") box.checked = false; else if (state === "other" && (was === "done" || was === "old") && !c.skip) box.checked = true;
    let tag = row.querySelector(".tagk");
    if (!state) { if (tag) tag.remove(); return; }
    tag = tag || row.querySelector(".t").appendChild(Object.assign(document.createElement("span"), { className:"tagk" }));
    tag.textContent = { done:"done", old:"old pronunciation", other:"other voice", skip:"front matter" }[state]; });
  $("again").classList.toggle("hide", !other);
  if (changed) countSelected();
}
// ---- Names: how to say them. Kept with the book on the server at each change; the book's own text is never changed.
const nplayer = new Audio();
let names = null, namePlaying = "", nameWanted = "", nameWaiting = "";      // the name playing; the audio awaited, and its name
const oldRows = () => [...$("chapters").children].filter(r => r.dataset.state === "old");
function paintOld() {                                 // chapters read before a name was corrected: kept, unless asked for
  const rows = oldRows(), n = rows.length, ticked = rows.filter(r => r.querySelector("input").checked).length, again = n > 0 && ticked === n;
  $("oldsay").classList.toggle("hide", !n); if (!n) return;
  const text = ticked ? `${ticked} chapter${ticked > 1 ? "s" : ""} will be read again with the new pronunciation. The old version goes to the Trash once the new one is ready.`
    : n > 1 ? `${n} finished chapters say a corrected name the old way. They are kept.` : "1 finished chapter says a corrected name the old way. It is kept.";
  const button = again ? (n > 1 ? "Keep them as they are" : "Keep it as it is") : ticked ? `Read all ${n} again` : n > 1 ? "Read them again" : "Read it again";
  if ($("oldsay").dataset.en === text + button) return;     // drawn again only when it changes
  $("oldsay").dataset.en = text + button; $("oldsaytext").textContent = text; $("oldsaybtn").textContent = button;
}
$("oldsaybtn").onclick = () => { const rows = oldRows(), on = !rows.every(r => r.querySelector("input").checked);
  rows.forEach(r => { r.querySelector("input").checked = on; }); countSelected(); };
function loadNames() {
  const id = current; names = null; nameWanted = nameWaiting = ""; nplayer.pause(); $("names").open = false; $("nname").value = $("nsay").value = ""; drawNames();
  api("/names?id=" + encodeURIComponent(id)).then(r => { if (id !== current) return; gotNames(r); drawNames(); }).catch(() => {});
}
function gotNames(r) { names = r; if (book) { book.old = new Set(r.old); markDone(); } paintNames(); }
function drawNames() {                                // one row per name: the ones added by hand first, then the most frequent
  $("nlist").innerHTML = "";
  if (names) { const known = new Set(names.names.map(n => n[0]));
    [...Object.keys(names.words).filter(n => !known.has(n)).map(n => [n, 0]), ...names.names].forEach(([name, count]) => {
      const row = document.createElement("div"); row.className = "nm"; row.dataset.name = name;
      row.innerHTML = '<button type="button" class="play"></button><span class="nn"></span><span class="nc"></span><input type="text" maxlength="100" placeholder="said as written" autocomplete="off" spellcheck="false">';
      row.querySelector(".nn").textContent = row.querySelector(".nn").title = name; row.querySelector(".nc").textContent = count ? `× ${count}` : "";
      const box = row.querySelector("input"); box.value = names.words[name] || ""; box.setAttribute("aria-label", `How to say ${name}`);
      box.onchange = () => saveNames({ [name]:box.value });
      box.onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); box.blur(); hearName(name, box.value); } };
      row.querySelector(".play").onclick = () => hearName(name, box.value);
      $("nlist").append(row); }); }
  paintNames();
}
function paintNames() {                               // classes and labels only: what is being typed stays
  const count = names ? Object.keys(names.words).length : 0, offer = names ? Object.entries(names.offer) : [];
  $("ncount").textContent = count ? `${count} name${count > 1 ? "s" : ""} corrected` : offer.length ? "Names corrected in another book can be reused." : "Correct how names are said.";
  $("noffer").classList.toggle("hide", !offer.length);
  $("nofferlist").textContent = offer.map(([n, s]) => `${n} → ${s}`).join(", ") + (offer.length ? ` (${names.offer_from.join(", ")})` : "");
  $("nnote").textContent = !names ? "Looking for the names..." : working && !nameWaiting ? "Names can be heard when nothing else is being read."
    : !names.names.length ? "No name comes back often in this book. You can add one below." : "Press play to hear a name in a sentence of the book, with the chosen voice.";
  [...$("nlist").children].forEach(row => { const name = row.dataset.name, busy = nameWaiting === name, on = namePlaying === name && !nplayer.paused;
    row.className = "nm" + (names.words[name] ? " on" : "") + (busy ? " busy" : "") + (on ? " playing" : "");
    const b = row.querySelector(".play"), state = busy ? "wait" : on ? "pause" : "play";
    if (b.dataset.state !== state) { b.dataset.state = state; b.innerHTML = ICON[state]; b.setAttribute("aria-label", (on ? "Stop " : "Hear ") + name); }
    b.disabled = working; });
}
function saveNames(words) {
  const id = current;
  return post("/words", { id, words }).then(r => { if (id === current) gotNames(r); }).catch(fail);
}
function hearName(name, say) {
  if (namePlaying === name && !nplayer.paused) { nplayer.pause(); return; }
  if (cloning() && !$("voice").value) return fail("Add a voice first: this model reads with a voice you give it.");
  $("err").textContent = "";
  post("/name", { id:current, name, say, lang:$("lang").value, model:$("model").value, voice:$("voice").value })
    .then(r => { nameWanted = r.heard; nameWaiting = name; poll(); }).catch(fail);
}
function showNames(s) {
  if (nameWanted && (s.heard || []).includes(nameWanted)) {
    namePlaying = nameWaiting; nplayer.src = "/name?s=" + nameWanted; nameWanted = nameWaiting = "";
    nplayer.play().catch(() => toast("This name is ready: press play."));
  } else if (!s.running) nameWanted = nameWaiting = "";
  if (book) paintNames();
}
["play", "pause", "ended"].forEach(n => nplayer.addEventListener(n, () => { if (book) paintNames(); }));
$("nreuse").onclick = () => saveNames(names.offer).then(drawNames);
$("nsave").onclick = () => { const name = $("nname").value.trim(), say = $("nsay").value.trim(); if (!name || !say) return $(name ? "nsay" : "nname").focus();
  saveNames({ [name]:say }).then(() => { $("nname").value = $("nsay").value = ""; drawNames(); $("nlist").scrollTop = 0; }); };
$("nsay").onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); $("nsave").click(); } };
function showBook(b) {
  book = b; $("err").textContent = "";
  $("title").textContent = b.title; $("meta").textContent = [b.author, b.out].filter(Boolean).join(", saved in ");
  const s = b.series ? `Series: ${b.series}` + (b.volume ? `, volume ${b.volume}` : "") : "";
  $("series").textContent = s; $("series").classList.toggle("hide", !s);
  $("lang").innerHTML = "";
  const short = b.language.slice(0, 2);
  Object.entries(b.catalog.languages).forEach(([code, name]) => { const o = document.createElement("option"); o.value = code; o.textContent = name; $("lang").append(o); });
  $("langnote").textContent = b.catalog.languages[short] ? `, ${b.catalog.languages[short]} according to the book` : "";
  $("lang").value = b.catalog.languages[short] ? short : "en"; fillModels();
  $("bookcover").classList.toggle("hide", !b.cover); $("bookph").classList.toggle("hide", !!b.cover); if (b.cover) $("bookcover").src = "/cover?t=" + Date.now();
  $("chapters").innerHTML = "";
  b.chapters.forEach(c => {
    const row = document.createElement("label"); row.className = "ch" + (c.done ? " done" : c.skip ? " skip" : ""); row.dataset.state = c.done ? "done" : c.skip ? "skip" : "";
    row.innerHTML = `<input type="checkbox" value="${c.n}" ${c.done || c.skip ? "" : "checked"}><span class="n">${c.n}</span><span class="t"></span><span class="m"></span>`;
    row.querySelector(".t").textContent = c.title;
    if (c.done || c.skip) { const k = document.createElement("span"); k.className = "tagk"; k.textContent = c.done ? "done" : "front matter"; row.querySelector(".t").append(k); }
    $("chapters").append(row);
  });
  $("book").classList.remove("hide"); $("player").classList.add("hide"); $("cmp").classList.add("hide"); showOptions(false);
  $("icloud").classList.toggle("hide", !b.catalog.icloud);          // offered only where iCloud Drive is on; the last choice is kept
  let last = null; try { last = localStorage.getItem("book2audio.iphone"); } catch (e) {}
  $("iphone").checked = last !== "no";
  markDone(); layout(); countSelected(); loadNames(); $("book").scrollIntoView({ behavior:"smooth", block:"start" });
}
// ---- Several books at once: one tab each. Each one is set up, then queued with its own click.
let drafts = [], current = "", draftKey = 0;           // {key, name, id, b: what the server read, state: the choices made}
function snapshot() {
  return { lang:$("lang").value, model:$("model").value, voice:$("voice").value, iphone:$("iphone").checked, open:!$("opts").classList.contains("hide"),
           chapters:[...document.querySelectorAll("#chapters input")].map(i => i.checked) };
}
function restore(st) {                                 // back on a tab: the choices made there before
  $("lang").value = st.lang; fillModels();
  const m = [...$("model").options].find(o => o.value === st.model && !o.disabled); if (m) $("model").value = st.model;
  $("voice").value = st.voice; fillVoices();
  document.querySelectorAll("#chapters input").forEach((i, k) => { if (k < st.chapters.length) i.checked = st.chapters[k]; });
  $("iphone").checked = st.iphone; showOptions(st.open); countSelected(); showPlan();
}
function renderTabs() {
  const show = drafts.length > 1;
  $("tabs").classList.toggle("hide", !show); $("tabnote").classList.toggle("hide", !show);
  $("tabs").innerHTML = "";
  drafts.forEach(d => {
    const t = document.createElement("button"); t.type = "button"; t.setAttribute("role", "tab");
    t.setAttribute("aria-selected", d.id !== "" && d.id === current); t.className = d.b ? "" : "loading";
    t.textContent = d.b ? d.b.title : d.name + "..."; t.title = d.b ? d.b.title : d.name; t.disabled = !d.b;
    t.onclick = () => { if (d.id !== current) openDraft(d); };
    $("tabs").append(t);
  });
  $("tabnote").textContent = `${drafts.length} books to set up. Each one goes into the queue when you click ${working ? "Add to the queue." : "Create the audiobook; the reading starts with the first."}`;
}
function openDraft(d, selected) {                      // selected: the server already works on it
  const was = drafts.find(x => x.id === current); if (was && book) was.state = snapshot();
  return (selected ? Promise.resolve() : post("/select", { id:d.id })).then(() => {
    current = d.id; showBook(d.b); if (d.state) restore(d.state); renderTabs();
  }).catch(fail);
}
function nextDraft(gone) {                             // the tab after the one just queued or closed, or the panel closes
  const k = drafts.findIndex(x => x.id === gone); if (k >= 0) drafts.splice(k, 1);
  const next = drafts.filter(x => x.b)[Math.max(0, Math.min(k, drafts.filter(x => x.b).length - 1))];
  if (next) { book = null; return openDraft(next); }
  current = ""; vplayer.pause(); nplayer.pause(); book = null; $("book").classList.add("hide"); renderTabs(); layout();
  return Promise.resolve();
}
function closeBook() { const id = current; if (id) post("/discard", { id }).catch(() => {}); nextDraft(id); }
function upload(files) {
  files = [...(files || [])].filter(Boolean); if (!files.length) return;
  $("err").textContent = "";
  $("drop").querySelector("strong").textContent = files.length > 1 ? `Reading ${files.length} books...` : "Reading " + files[0].name + "...";
  const errors = [];
  let chain = Promise.resolve();
  files.forEach(f => {
    const d = { key:++draftKey, name:f.name, id:"", b:null, state:null }; drafts.push(d);
    chain = chain.then(() => {
      const background = !!book;                       // a book is on screen: it stays there, this one waits in its tab
      return api("/open", { method:"POST", headers:{ "X-Name":encodeURIComponent(f.name), ...(background ? { "X-Background":"1" } : {}) }, body:f })
        .then(b => { d.id = b.id; d.b = b; if (!background) return openDraft(d, true); if (!book) return openDraft(d); })   // the shown one was queued meanwhile
        .catch(e => { errors.push(`${f.name}: ${e.message || e}`); drafts.splice(drafts.indexOf(d), 1); });
    }).finally(renderTabs);
  });
  renderTabs();
  chain.finally(() => { if (errors.length) $("err").replaceChildren(...errors.map(t => Object.assign(document.createElement("div"), { textContent:t }))); layout(); });   // one line each, each translated
}
function settings() {
  const chapters = countSelected(); if (!chapters.length) { fail("Tick at least one chapter."); return null; }
  if (cloning() && !$("voice").value) { fail("Add a voice first: this model reads with a voice you give it."); return null; }
  $("err").textContent = "";
  return { chapters, lang:$("lang").value, model:$("model").value, voice:$("voice").value, iphone:!!book.catalog.icloud && $("iphone").checked };
}
let hasQueue = false;
function layout() {                                   // the drop zone shrinks once there is something else to look at
  const busy = !!book || hasQueue;
  $("drop").classList.toggle("small", busy); $("steps").classList.toggle("hide", busy);
  $("drop").querySelector("strong").textContent = busy ? "Add another ebook" : "Drop an ebook here, or click to choose one";
}
let dragId = "", lastQueue = [];
const movable = (q, k, all) => (q.status === "waiting" || q.status === "error")     // the book being read, finished ones, and those before it stay put
  && k > all.findIndex(x => x.status === "running");
function moveTo(id, targetId, after) {                // the new order of the books that can move, sent to the server
  const ids = lastQueue.filter(movable).map(q => q.id).filter(x => x !== id);
  let k = ids.indexOf(targetId); if (k < 0) return; if (after) k += 1;
  ids.splice(k, 0, id);
  post("/queue/order", { ids }).then(poll).catch(e => { fail(e); poll(); });
}
function showQueue(s) {
  hasQueue = s.queue.length > 0; $("queue").classList.toggle("hide", !hasQueue);
  lastQueue = s.queue;
  if (dragId) return;                                  // a book is being moved: the list is redrawn once it is dropped
  $("qlist").innerHTML = "";
  const order = s.queue.filter(movable);
  s.queue.forEach(q => {
    const row = document.createElement("div"); row.className = "q " + q.status;
    const k = order.indexOf(q), canMove = k >= 0 && order.length > 1;
    row.innerHTML = `${canMove ? '<span class="grip" aria-hidden="true">⋮⋮</span>' : '<span class="dot"></span>'}<span class="t"></span><span class="links">${q.listen ? '<a class="play" href="#">Play the audiobook</a>' : ""}<a class="open">Open folder</a>${q.status === "running" ? "" : `<a class="rm">Remove</a>`}</span>
      <span class="meta"><span class="what"></span><span class="mini"><i style="width:${q.chapters ? 100 * q.done / q.chapters : 0}%"></i></span><span>${q.done} of ${q.chapters} chapters</span></span>`;
    row.querySelector(".t").textContent = q.title;
    const what = row.querySelector(".what"); what.textContent = q.status === "error" && q.note ? "Failed: " + q.note : STATUS[q.status]; if (q.status === "error") { what.className = "note"; what.title = q.detail || ""; }
    if (q.status === "done" && q.note) q.note.split("\n").forEach(t => { const n = document.createElement("span"); n.className = "hint warn"; n.textContent = t; row.append(n); });
    if (q.status === "done") { const h = document.createElement("span"); h.className = "hint";
      h.textContent = q.iphone && !(q.note || "").includes("Not copied to iCloud Drive") ? "Copied to iCloud Drive. On your iPhone: Files, iCloud Drive, Audiobooks, then open the .m4b file in an audiobook player."
                               : "The audiobook is the .m4b file in its folder."; row.append(h); }
    if (canMove) {
      row.classList.add("movable"); row.draggable = true; row.title = "Drag to change the order. The book being read stays where it is.";
      const links = row.querySelector(".links");
      [["up", k > 0, order[k - 1]], ["down", k < order.length - 1, order[k + 1]]].forEach(([dir, ok, other]) => { if (!ok) return;
        const a = document.createElement("a"); a.className = "mv"; a.href = "#"; a.textContent = dir === "up" ? "Move up" : "Move down";
        a.setAttribute("aria-label", `Move ${q.title} ${dir}`);
        a.onclick = e => { e.preventDefault(); moveTo(q.id, other.id, dir === "down"); }; links.prepend(a); });
      row.ondragstart = e => { dragId = q.id; e.dataTransfer.effectAllowed = "move"; e.dataTransfer.setData("text/plain", q.id); setTimeout(() => row.classList.add("dragging"), 0); };
      row.ondragend = () => { row.classList.remove("dragging"); document.querySelectorAll(".q.before, .q.after").forEach(r => r.classList.remove("before", "after"));
        if (dragId) { dragId = ""; showQueue({ ...s, queue:lastQueue }); } };
      row.ondragover = e => { if (!dragId || dragId === q.id) return; e.preventDefault(); e.dataTransfer.dropEffect = "move";
        const r = row.getBoundingClientRect(), after = e.clientY > r.top + r.height / 2;
        row.classList.toggle("after", after); row.classList.toggle("before", !after); };
      row.ondragleave = () => row.classList.remove("before", "after");
      row.ondrop = e => { if (!dragId || dragId === q.id) return; e.preventDefault();
        const id = dragId, r = row.getBoundingClientRect(), after = e.clientY > r.top + r.height / 2; dragId = ""; moveTo(id, q.id, after); };
    }
    row.querySelector(".open").onclick = () => post("/folder", { id:q.id }).catch(fail);
    const play = row.querySelector(".play");
    if (play) { play.setAttribute("aria-label", `Play ${q.title}`); play.onclick = e => { e.preventDefault(); openListen(q.id); }; }
    const a = row.querySelector(".rm"); if (a) a.onclick = () => post("/queue/remove", { id:q.id }).then(poll).catch(fail);
    $("qlist").append(row);
  });
  if (listenId && !s.queue.some(q => q.id === listenId && q.listen)) closeListen();     // removed, or being read again
  const todo = s.queue.filter(q => q.status === "waiting" || q.status === "error").length;
  const started = s.queue.some(q => q.done > 0 && q.status !== "done");
  $("qstart").textContent = started ? "Resume reading" : "Start reading";
  $("qstart").classList.toggle("hide", s.running || !todo);
  const ql = s.queue_left, note = s.running ? (ql != null ? `Whole queue: about ${hm(ql)} left (done ${until(ql)})` : "")
    : todo ? `${todo} book${todo > 1 ? "s" : ""} waiting` + (ql != null ? `, about ${hm(ql)} of reading` : "")
    : hasQueue ? "Everything in the queue has been read." : "";
  if ($("qnote").dataset.en !== note) { $("qnote").dataset.en = note; $("qnote").textContent = note; }   // not translated again every second
  layout();
}
// Same wording as the server's fmt_duration, so one French rule covers both.
const hm = secs => { const m = Math.max(1, Math.round(secs / 60)); return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, "0")} min`; };
const clock = secs => { const d = new Date(Date.now() + 1000 * secs); return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`; };
// A queue easily runs past midnight: "around 03:10" alone would not say which night.
const until = secs => { const end = new Date(Date.now() + 1000 * secs), day = d => new Date(d.getFullYear(), d.getMonth(), d.getDate());
  const days = Math.round((day(end) - day(new Date())) / 86400000);
  return days === 0 ? `around ${clock(secs)}` : days === 1 ? `tomorrow around ${clock(secs)}` : `in ${days} days`; };
function loadingText(s) {                             // two sentences, each translated on its own
  // counted down in steps of 10 s, so the panel, read aloud as it changes, does not speak every second
  const load = s.load_left, model = s.model_ready ? "Starting the reading..."
    : load == null || load < 5 ? "Getting the voice model ready..."
    : `Getting the voice model ready, about ${load < 60 ? Math.max(10, Math.round(load / 10) * 10) + " s" : hm(load)}...`;
  const parts = [document.createTextNode(model)];
  if (s.book_left != null) {
    const end = (load || 0) + s.book_left;
    const b = document.createElement("span"); b.textContent = `About ${hm(s.book_left)} for the book (done around ${clock(end)}).`;
    parts.push(document.createTextNode(" "), b);
  }
  return parts;
}
function showNow(s) {
  const show = s.running || !!s.error;
  $("now").classList.toggle("hide", !show); if (!show) { document.title = "book2audio"; return; }
  const segs = s.running ? s.segments : [], cur = segs.find(g => g.n === s.now), reading = s.running && s.total > 0;
  $("nowkind").textContent = s.running ? (s.kind || "Working") : "Stopped on an error";
  $("nowtitle").textContent = s.title || "";
  const cover = s.book_id && (s.queue.find(q => q.id === s.book_id) || {}).cover ? "/cover?id=" + s.book_id : "";
  $("nowcover").classList.toggle("hide", !cover); $("nowph").classList.toggle("hide", !!cover); if (cover && !$("nowcover").src.endsWith(cover)) $("nowcover").src = cover;
  $("pct").innerHTML = reading || "book_left" in s ? `${s.percent}<small>%</small>` : "";   // a resumed book shows where it is already
  if (reading || !s.running) { $("left").textContent = reading ? s.left.replace(/^about/, "About") : ""; delete $("left").dataset.en; }
  else { const parts = loadingText(s), text = parts.map(n => n.textContent).join("");
    if ($("left").dataset.en !== text) { $("left").dataset.en = text; $("left").replaceChildren(...parts); } }
  document.title = reading ? `${s.percent}% ${s.title || "book2audio"}` : "book2audio";
  const box = $("segs"); box.classList.toggle("hide", segs.length < 2);
  if (box.children.length !== segs.length) box.innerHTML = segs.map(() => "<div><i></i></div>").join("");
  const tallest = Math.max(1, ...segs.map(g => g.w));
  segs.forEach((g, k) => { const d = box.children[k];
    d.style.height = Math.max(8, Math.round(100 * Math.sqrt(g.w / tallest))) + "%"; d.className = g.n === s.now ? "now" : "";
    d.title = `${g.title}: ${g.p}%`; d.firstChild.style.height = g.p + "%"; });
  const cp = reading ? Math.floor(100 * s.i / s.total) : 0;
  $("chname").textContent = cur ? cur.title : "";
  $("chpct").textContent = reading ? `${cp}% of this ${segs.length ? "chapter" : "passage"}` : "";
  $("chbar").firstElementChild.style.width = cp + "%"; $("chbar").setAttribute("aria-valuenow", cp);
  const done = segs.filter(g => g.p === 100).length;
  $("segnote").textContent = segs.length > 1 ? `${done} of ${segs.length} chapters done` : "";
  $("stop").classList.toggle("hide", !s.running);
  $("nowerr").classList.toggle("hide", !s.error); $("nowerr").textContent = s.error || "";
  $("log").textContent = s.lines.join("\n"); if (s.error) $("log").classList.remove("hide");
  $("more").textContent = $("log").classList.contains("hide") ? "Show details" : "Hide details"; $("log").scrollTop = 1e9;
}
let cmpSeen = "";
function showCompare(s) {
  const rows = s.compare || []; $("cmp").classList.toggle("hide", !rows.length || !book || s.sample_id !== current);   // made from another tab's book
  const sig = JSON.stringify(rows) + s.comparing; if (sig === cmpSeen) return; cmpSeen = sig;   // do not restart players that are playing
  $("cmprows").innerHTML = "";
  rows.forEach(r => {
    const d = document.createElement("div"); d.className = "c";
    d.innerHTML = `<b></b><span class="m"></span>` + (r.file ? `<audio controls preload="none" src="/audio?f=${encodeURIComponent(r.file)}&t=${Date.now()}"></audio>` : "");
    d.querySelector("b").textContent = r.label;
    const m = d.querySelector(".m");
    if (r.error) { m.textContent = "Failed: " + r.error; m.classList.add("bad"); }
    else if (!r.file) m.textContent = s.comparing === r.model ? "Reading..." : "Waiting";
    else m.textContent = `${r.speed}x real time: ${r.audio_s} s of audio in ${r.compute_s} s`;
    $("cmprows").append(d);
  });
}
function poll() {
  clearTimeout(timer);
  api(`/status?lang=${FR ? "fr" : "en"}`).then(s => {
    if ((restarting || offline) && s.boot !== boot) { location.reload(); return; }     // it is back: start from a clean page
    if (restarting) { timer = setTimeout(poll, 700); return; }             // the old one is still closing
    boot = s.boot;
    // the summary is drawn again only when a speed changed: drawn every second, its button would lose a click and the focus
    const ns = s.speeds || {}; if (JSON.stringify(ns) !== JSON.stringify(speeds)) { speeds = ns; if (book) countSelected(); }
    if (s.machine && s.machine.memory_gb) $("mac").textContent = `on ${s.machine.chip}, ${s.machine.memory_gb} GB`;
    showQueue(s); showNow(s); showCompare(s); showVoices(s); showNames(s);
    $("preview").disabled = $("compare").disabled = s.running;
    if (s.preview && s.preview_at !== lastPreview && s.sample_id === current) { lastPreview = s.preview_at; $("player").src = "/audio?f=" + encodeURIComponent(s.preview) + "&t=" + s.preview_at; $("player").classList.remove("hide"); $("player").play().catch(() => {}); }
    if (book && s.book_done) { s.book_done.forEach(n => { const c = book.chapters[n - 1]; if (c) { c.done = true; c.made = (s.book_made || {})[n] || c.made; } }); markDone(); }
    if (wasRunning && !s.running && !s.error && s.kind && s.kind.startsWith("Book") && s.queue.every(q => q.status !== "waiting")) toast("The queue is finished.");
    wasRunning = s.running;
    if (s.running) timer = setTimeout(poll, 1000);
  }).catch(() => { if (restarting) { timer = setTimeout(poll, 700); return; }
    offline = true; boot = boot || "?";                // turned off, closed or crashed: say so, and keep listening for its return
    document.querySelector("main").classList.add("hide"); $("gone").classList.remove("hide");
    $("power").className = "off"; $("powertext").textContent = "Off"; $("restart").disabled = $("quit").disabled = true; document.title = "book2audio (off)";
    timer = setTimeout(poll, 2000); });
}
$("drop").onclick = () => $("file").click();
$("drop").onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); } };
$("file").onchange = e => { upload(e.target.files); e.target.value = ""; };   // so the same book can be chosen again
const carriesFiles = e => !!e.dataTransfer && [...(e.dataTransfer.types || [])].includes("Files");     // not a book of the queue being moved
["dragover","dragenter"].forEach(n => document.addEventListener(n, e => { if (!carriesFiles(e)) return; e.preventDefault(); $("drop").classList.add("over"); }));
["dragleave","drop"].forEach(n => document.addEventListener(n, e => { if (!carriesFiles(e)) return; e.preventDefault(); $("drop").classList.remove("over"); }));
document.addEventListener("drop", e => { if (carriesFiles(e)) upload(e.dataTransfer.files); });     // books can be dropped anywhere on the page
$("lang").onchange = () => { fillModels(); countSelected(); };
$("model").onchange = () => { fillVoices(); countSelected(); }; $("chapters").onchange = countSelected;
const setAll = fn => { document.querySelectorAll("#chapters .ch").forEach(r => r.querySelector("input").checked = fn(r)); countSelected(); };
$("all").onclick = () => setAll(r => !r.classList.contains("skip")); $("none").onclick = () => setAll(() => false);
$("todo").onclick = () => setAll(r => !r.classList.contains("done") && !r.classList.contains("skip"));
$("closebook").onclick = closeBook;

// The player of a finished book. It sits outside the queue list, which is drawn again on every poll.
// An .m4b plays whole and its chapters are times in it; without one, each chapter file plays in turn.
const lplayer = $("lplayer");
let listenId = "", listenM4b = false, listenSeek = 0, listenSaved = 0;
const listenKey = () => "book2audio.listen." + listenId;
function closeListen() { listenId = ""; lplayer.pause(); lplayer.removeAttribute("src"); lplayer.load(); $("listen").classList.add("hide"); }
function listenTo(file) { lplayer.dataset.f = file; lplayer.src = `/audio?id=${encodeURIComponent(listenId)}&f=${encodeURIComponent(file)}`; if (!listenM4b) $("lchap").value = file; }
function openListen(id) {
  api("/listen?id=" + encodeURIComponent(id)).then(r => {
    listenId = id; listenM4b = !!r.file;
    $("ltitle").textContent = r.title; $("lchap").innerHTML = "";
    r.chapters.forEach(c => { const o = document.createElement("option"); o.value = listenM4b ? c.start : c.file; o.textContent = c.title; $("lchap").append(o); });
    $("lchapwrap").classList.toggle("hide", r.chapters.length < 2);
    let at = null; try { at = JSON.parse(localStorage.getItem(listenKey())); } catch (e) {}     // where it was left last time
    const file = listenM4b ? r.file : at && r.chapters.some(c => c.file === at.f) ? at.f : r.chapters[0].file;
    listenSeek = at && at.f === file ? +at.t || 0 : 0;
    listenTo(file);
    $("listen").classList.remove("hide"); $("listen").scrollIntoView({ behavior:"smooth", block:"nearest" });
  }).catch(e => toast(e.message));
}
lplayer.addEventListener("loadedmetadata", () => { if (listenSeek) lplayer.currentTime = listenSeek; listenSeek = 0; lplayer.play().catch(() => {}); });
lplayer.addEventListener("timeupdate", () => {
  if (!listenId) return;
  if (listenM4b) { const now = [...$("lchap").options].filter(o => +o.value <= lplayer.currentTime + 0.5).pop();   // the chapter being heard
    if (now && $("lchap").value !== now.value) $("lchap").value = now.value; }
  if (Date.now() - listenSaved < 5000) return;
  listenSaved = Date.now();
  try { localStorage.setItem(listenKey(), JSON.stringify({ f:lplayer.dataset.f, t:lplayer.currentTime })); } catch (e) {}
});
lplayer.addEventListener("ended", () => {
  const next = !listenM4b && $("lchap").selectedOptions[0] && $("lchap").selectedOptions[0].nextElementSibling;
  if (next) { listenSeek = 0; listenTo(next.value); return; }
  try { localStorage.removeItem(listenKey()); } catch (e) {}     // heard to the end: next time starts at the beginning
});
lplayer.addEventListener("error", () => { if (!listenId) return; closeListen(); toast("This audiobook could not be played here. Open its folder to find the .m4b file."); });
$("lchap").onchange = () => { if (listenM4b) { lplayer.currentTime = +$("lchap").value; lplayer.play().catch(() => {}); } else { listenSeek = 0; listenTo($("lchap").value); } };
$("lclose").onclick = e => { e.preventDefault(); closeListen(); };
// one sound at a time: the book, a voice sample, the preview or a comparison
lplayer.addEventListener("play", () => { vplayer.pause(); nplayer.pause(); document.querySelectorAll("audio").forEach(a => { if (a !== lplayer) a.pause(); }); });
document.addEventListener("play", e => { nplayer.pause(); if (e.target !== lplayer) lplayer.pause(); }, true);
vplayer.addEventListener("play", () => { lplayer.pause(); nplayer.pause(); });
nplayer.addEventListener("play", () => { vplayer.pause(); document.querySelectorAll("audio").forEach(a => a.pause()); });
addEventListener("pagehide", () => { const ids = drafts.map(d => d.id).filter(Boolean);    // a reload starts with no tab: free them
  if (ids.length) navigator.sendBeacon("/discard", new Blob([JSON.stringify({ ids })], { type:"application/json" })); });
$("vall").onclick = () => makeSamples(voiceList().filter(v => !samples.has(v.stem)).map(v => v.id));
$("preview").onclick = () => { const d = settings(); if (d) post("/preview", d).then(poll).catch(fail); };
$("compare").onclick = () => { const d = settings(); if (d) post("/compare", d).then(poll).catch(fail); };
$("add").onclick = () => { const d = settings(); if (!d) return; const title = book.title, start = !working, id = current;   // one click: queued, and started if nothing else is being read
  $("add").disabled = true;
  post("/queue/add", { ...d, id }).then(() => start ? post("/queue/start") : null)
    .then(() => { toast(start ? `Reading started: ${title}` : `Added to the queue: ${title}`); working = working || start;
      const more = drafts.some(x => x.id !== id && x.b); nextDraft(id); poll();
      if (more) $("book").scrollIntoView({ behavior:"smooth", block:"start" }); else window.scrollTo({ top:0, behavior:"smooth" }); })
    .catch(fail).finally(() => { $("add").disabled = false; if (book) countSelected(); }); };
$("qstart").onclick = () => post("/queue/start").then(poll).catch(fail);
$("stop").onclick = () => { $("stop").disabled = true; post("/stop").then(() => toast("Pausing after this passage. The position is saved.")).catch(fail).finally(() => { setTimeout(() => { $("stop").disabled = false; }, 3000); poll(); }); };
$("folder").onclick = () => post("/folder").catch(fail);
$("more").onclick = () => { $("log").classList.toggle("hide"); $("more").textContent = $("log").classList.contains("hide") ? "Show details" : "Hide details"; $("log").scrollTop = 1e9; };
$("restart").onclick = () => { restarting = true; clearTimeout(timer);
  document.querySelector("main").classList.add("hide"); $("back").classList.remove("hide");
  post("/restart").catch(() => {}).finally(() => { timer = setTimeout(poll, 700); }); };
$("quit").onclick = () => { quitting = true; post("/quit").catch(() => {}).finally(() => setTimeout(poll, 1200)); };
layout(); poll();
</script></body></html>
"""

QUEUE_FILE = Path.home() / "Audiobooks" / ".queue.json"
# The tab icon as plain PNG files (64 and 180 pixels): some browsers do not draw an SVG one.
ICON_64 = "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAAABmJLR0QA/wD/AP+gvaeTAAAEF0lEQVR4nO2bz28bRRTH33s7s57Nxk7jH0UqiJORpSAnov0LOBXEhQOCcoQeOPIHILUCFPVYTi0HxJEiIY5IhQP5CxBNIqdKolZBQj3UzcZN6nh2vTuPgxuURm4StfFO6t3PzTsz3u98/Xb0Zj0P4QgajUYRQFw0xnzKDLOIVEXkEgDSUWPThQ0zbjObR4i4SIQ/CwG3W63Wk8NG4fMams3mtNbxVQD8Io77kda9Uhz3wRgDxjAA8Eim8eIgECEQEQghQSlvWwjpMvP3nie+WV5e3ho+agiNxszHzPCD1j3R7T7xjDEjlz8KiAh8v6iVUn1EuLy6uvLLwT7Ogc9Yr8/MA/C1TieY1LonmU/bL318mBmiKBRRFBaknPigUqn5QdBe2N/nGQPq9Zl5Y5IvO51NP0mS1AWPCmMMhGFPFgrqfKXymh8E7T/32v434GnYX+t0Nv1XNeQPg5khDLWrlH+hUjm7FgTtFdhbA5rN5nQYJv9sbW0W4zi2rXWkCCFgerqyE0XumxsbdzoEAKB1fFXrnhj3yQMAxHEMWmspRHgFAAAbjUbRGOdhELTVOIb+MIgIyuWadl2sEYDzfhxHUVYmD08XxTjuR1EEF8kY/kRrXbItKm201kUAvkQAOBfHfdt6UidJ+sjMcwSA1SyF/x5JkgAi1QiRi4PcPlsYw4DIJRrs6rJnwGDOSKdsS5s+uQG2BdgmN8C2ANuItG/41bvrh7bPL7yVmhbIIyA34GQfgQcP/h16/dy5N07F9w0j8xGQG2BbgG2OvQak8Ty+CC+rK/MRkBtgW4BtcgNsC7BNboBtAbbJDbAtwDbHzgRtZ3zP42V1ZT4CcgNsC7DNib4ROul1Io11J/MRkHkDUv9fIO33/keR+QjIDbAtwDa5AbYF2IYA2BxSNzHGIACwIWbcJsqeAUQEzLBNzOaR4xysmxh/BgbwQ0KEJccRmTsnJ4RkRFwiIrqllLdjW1DaKKV2EOknEgJuCyFdytCRwUFlmSuVoj+cdrsdlcvVKhHNRVEobYtLg8nJUs9x6Mbdu63fCAAgjgtfe54XC5H63ih1pJSglOob438Le4nQxsadDiJcnpqqdMf5UUAkKBbLu8z02f37fz2G/VVjm5vtlXK55hcK6nwYanfcDlAjEpw5U+5K6VxfW2vd2Lv+TAIQBO2FavWs53kTF/r90B2XOgIpJUxNVXeldL5bXW1d2d82NAWs19/+iIh/1FqLbnfnVS+d7Sml+sz4+fp669eDfYamgEHQXikWX78pJU5MTPjvuG5hFwAKiAO/Tmc17aBw2nEEuK7iycniju+XjOOIm0nifXjv3uLfw0cdwezsrN/rJe8B8CVmnkOkGiJPAeAp20AwM+NjZtNGxEUAuuV59PvS0lL3sFH/Ae2yjAgONgbYAAAAAElFTkSuQmCC"
ICON_180 = "iVBORw0KGgoAAAANSUhEUgAAALQAAAC0CAYAAAA9zQYyAAAABmJLR0QA/wD/AP+gvaeTAAANLElEQVR4nO3dW2ycV4EH8P8533xz83h8AZJVmqWBuhkbJ0VNty70LaCuAkgUUQR9IC/lIrSLhHYlXtoKeGgqrVZaHhZ2F3GRENEKBCwVDzQBUcQDhN6c4lw8Y09aB7XQJE1ij+3xzHc5Zx9mvslnZ+rMeO4n/9+LZ77LmfPwz8mZc853RqAHpqenU56HGUBkADWplMgA4g4h9BCAUQApAHYv6kYNcwGsAVjWWqwD+g0AWSlFDtC5WMx6fm5ubr3blRLd+pxMZvpBAEe0xmEAMwys8VwAzwN4TkpxMps9ewqA7vSHdjTQExMH7pISRwF9FMB7t79aQykNrXXtNfUvKQUAASFE7fUtXADEcaXwo3z+7IVO1asjgd6/f3oGwOMAPl7vM3zfh+s68DwXnudDKQ++73eiKtQllmVByggiEQuRiA3bjsKyrHqXagC/BHBsYeHci+2uR1sDvX//9P0AjgF4aOs513VRKhXhug7De5uwLAu2HUU8noRt39zD1BonpRRP5nJnX2rXZ7Yl0AcPHhwrlfynhRBfBCCD41orbGwUUSptMMS3OcuKIB6PIx5PQkoZPqUA/E8sJp88c+bM9VY/p+VAZzLv+7TW4j8B7KrVUPkoFtexsbHRje8BNFAEEokkkskkpNzUJbkshP5yLnf+p62VvkP79u2L23bym0KIL904qrG+vo6NjfXqlzui+oQAEokUhoaGNsVQa/y3667/69LSUmlH5e7kpsrohf45gPcHxxynjLW1ArsW1BTLiiCVGkY0GgsffgWQjywsnHm12fKaDvTU1NQB35cnAexB5V8UisVVFItdH0Mng8TjCQwPp8ORvKSU/kg+f/50M+U0FehMZvqw1ngGQBrV4bdC4To8z2umGKK6bNvG8PBoeLivIAQ+kcud+12jZTQc6GqYfwUgDgCe52Jl5TqUUjuoOlF9Ukqk02PhYb6SEPhoo6FuKNCZzIF7tNa/r66zgOM4KBSu84sfdYQQAun0aLhfXVBKHc7n52dvee+tLqh+AfwDgN0A4LplrKwsM8zUUUIAIyPjsO1ocOhNIawHc7m517a7T253ct++fXEp9U+DMFe6GQwzdZ7WwPLydXieExz6O639Z/bu/WBiu/u2DbRtJ78J4F5UvwCurLCbQd2ksbKyHB4KvieZLPz7dnfUXT2C6gwgIP4teL+yco1jzNR1Wmt4notYLAlR6SDPjI/vOnvt2pX5etfX7UMfPHhwrFxW2WA6e22tgI2NYmdrTrSNRCKJVCodvL3kOPbk0tIry1uvq9vlKJX8p4MwO06ZYaae29gownFq/end0aj7VL3rbmqhq0tA/1QJu8a1a2+xq0F9wbIsjI+/M4itL6V8IJs983L4mnot9LHg+Pr6GsNMfcP3/fASC0spdVMrvSnQ1SdNHkJ1CSi7GtRvisU1KFVrZI9kMgf+IXx+U6C1xhM3buQSUOo/WmNTQ6u1fjx8vtaHvuuu6QnLwgIAobXCW29d4eJ86lMC73jHu4InXzQgJ4KlprUW2rJwNAh45V8Aw0z9SodbaQGozwZv5I2DqB0slTa6XUOippTLmzJaa4wlKktDHwz2zXBdlyMb1PeCrTCqJiYmph5AqIU+EpwplTiyQYOhXL7x2KGU1hEEgdYaHwpOuK7bm9oRNclxyuG3hwFATE9Pp1wX1wDYSvm4evVKzypI1Kzx8XcFj2w58bg1Liu7gFY2TgzNlRMNhFA/Ouo46n6pNSaDI57H7gYNFt/3Qq9VRgqhM8EBz+PoBg2W8I4DQoiMrGw2XhFOO9Eg2DzELDISEHeg+mRAaNEH0UCoNMLBrLb+eymlTqMaaKJBFMrusNQaqerhHlaJaOc2Bbr6Az1soWlgbQ10FNV1pkSDKJTd6Lb7chANGgaajMJAk1EYaDIKA01GYaDJKAw0GYWBJqMw0GQUBpqMwkCTURhoMgoDTUZhoMkoDDQZhYEmozDQZJRIryswqHanpvDQ3U92pOzfLD6FS2t1f4aPboGB3qG4ncadozMdK5t2hl0OMgoDTUZhoMkoDDQZhYEmozDQZBQjh+2mpqZw553vbqmM2dnTuHz5ctvq1E67du3CoUP3tlTGxYt/wfy8eWPdRgb60Uc/gy984fMtlfHYY5/DiRMn21andjp06F784Affb6mM7373e/j617/Rtjr1C3Y5yCgMNBmFgSajMNBkFAaajMJAk1EYaDIKA01GYaDJKF2fKRweHoYQoqUyCoVC2+pDby+dbu3JGa01VldX21afRnQ90L/97W+wd+/elsrYs6e1+6kx2ez5lu5//fXXMTPzgbbVpxHscpBRGGgyCgNNRmGgySgMNBmFgSajMNBkFAaajMJAk1EYaDIKA01GYaDJKAw0GYWBJqMw0GQUBpqMwkCTURhoMgoDTUZhoMkoDDQZhYEmozDQZBQGmozCQJNRGGgyCgNNRun63nYf/vBDLW/WSN0xOfm+lu7XWretLo3qeqC7vRsl7dwg7vLKLgcZhYEmozDQZBQGmozCQJNRGGgyCgNNRmGgySgMNBml6zOF3fDjH/8Ep06daqmM2dnTbatPu83OnsZjj32upTIuXvxL2+rTT4wM9Pz8PObn53tdjY65fPkyTpw42etq9CV2OcgoDDQZhYEmozDQZBQGmozCQJNRjBy264aSW8DF5Rc6VjbtjNi/f1oDgOd5uH79rV7Xh6hpY2PvRCRSaZvZ5SCjMNBkFAaajMJAk1EYaDIKA01GYaDJKAw0GYWBJqMw0GQUBpqMwkCTURhoMgoDTUZhoMkoDDQZhYEmo0gADgDwh6loUIWy60gAa5WDTDQNplB2V6UQlUADDDQNplCgC1IpUQBbaBpgm1poQL8RHJTS6mnFiJplWVaodyFel1Lq3I2T3KaDBsvmzOqc1FrUAh2JsIWmwRLsx4HKb4vnpBCYv3HS7lW9iHYk3EJrbWXl6mr8+WAsOhqN9rJuRE0LZdZJJsVL8q9/fbkI4EUAkNKqdrKJ+p9lWbWBDCFwam5ubl0CgNZ4LrjItmM9rCJR46LRG1nVWv8OwVoOyxInghPxeKI3tSNqUiwWr73WGicQBDqbPftHAAsAYNs2ux3U9yzLgm1X+s9aY3Fx8fwL2LzaTv9v8IqtNPW7WOxGRqXEjwBohAOtlDweHEwkklzbQX1MVDMKAFCAdTx4Uwt0Pn/2AoBfAoAQEokEW2nqT4lEElJWoisEfpHLzb0WnNu6wP9Y8CKZHOIaaepLyWStdda+r54On9sU6IWFcy8KgV+jOiadSKS6WE2iWxsaSoUW0Yln8/n52fD5Oo9giScA+JWbh7hgifqGZVlIJmuNrK+UenLrNTcFOpc7+xKA71TeCaRSwx2vKFEjUql06J34r3z+/Omt19R9SNbz4o8D+BuqszGhb5REPZFMDoVnBi85TuRr9a6rG+hXX315RQj9leD90FB60zI9om6KROxwVwNai39aWnplud61bzslePXqlfPj47t2C4H7hai01OVyCVrrDlWb6GZCSIyOjoWfpvrW4uK5/3i767fdl0Pr8r8IIWZR7ZCn02N89pC6RgiB0dHx8MDEnOOsf3W7e7YNdD6fLwPyUwDeRHWdx8jIGMenqeOEAEZGxsJd3b9J6T+8tLRU2u6+W+6clMvNvSal/EcAywBg21Gk0+NsqaljhBBIp8dqi48AFJTSH8tms0u3urehrcCy2TNnhMAnAZRQfUpgZGS8Nv1I1C5SSoyMjIdHNEpKyY/XG6Krp6lmNpOZPqw1fgFgBAB838fq6jJc191B1Yk2s20bw8Mj4T7zilLy4Xz+zO8bLaPpfsPU1NQB35cnANyBylpUFIurKBbXmy2KqCYeTyCVGgl/P3tTa3xkcfHcK82Us6OOcCZzz3sA9TOt9aHgmOM4WFsrwPe9nRRJtynLspBKpTc9TgXgZSn9TzXSZ76pvJ1U4urVS8tjY+kfChEZAzATVCyRSEAIAc9zdlIs3WaGhlJIp0e3rhf6llLlRxcWFq7upMyWhyruvnv6ESHwbQC7g2NK+djYKKJYLAbPDBAB1RGMRCJZXdO8qT19U2vxz4uLZ/+vlfJbfnjw2rUr88PDd3zPstQwgPsASCFkbQ2IEAJK+ZxhvM1V/gcfQjo9ilgsDiFqI2Q+IL7tefFHLlz4c1P95XraOpg8OXnwPqXUUwCObD3nug7K5RJctwzP89v5sdSnIhELth1DLBYPjymHPauUfqLRIblGdGR2pBrsJwA8XG+sWykfjuPA9z14ngff9/llcsBZVgSWZSESicCyIohGo2+3m60C8IxS6tjWxfnt0NHpvkzmnvdo7R8FcBTAxK2uV0oB0NBaQyl2UfqZlKI6WywanWBbEALHAet4+BnAduva/PXExNQHpLSOAPpDAB4AwI30zFYGxPOAeg4Qzy4snHuhGx/akwUZe/bcl0ynyzO+j0kh9H4Ak9WJmhSAsepfboXa39zq7/Ncr/59A0BWa53T2soWi9EXq/smdtX/A4AeJZP0EvviAAAAAElFTkSuQmCC"


NOTIFIER = Path.home() / "Library" / "Application Support" / "book2audio" / "book2audio.app"
LAUNCH_AGENT = Path.home() / "Library" / "LaunchAgents" / "com.book2audio.resume.plist"


def relaunch_command() -> list[str] | None:
    """The command that started this program, to start it again the same way at the next login."""
    first = Path(sys.argv[0]).resolve() if sys.argv and sys.argv[0] not in ("", "-c", "-m") else None
    if first is None or not first.is_file():
        return None
    if first.suffix == ".py":                        # uv run book2audio.py: uv finds its libraries again
        uv = shutil.which("uv")
        return [uv, "run", str(first), *sys.argv[1:]] if uv else [sys.executable, str(first), *sys.argv[1:]]
    if os.access(first, os.X_OK):                    # the installed `book2audio` command
        return [str(first), *sys.argv[1:]]
    return [sys.executable, str(first), *sys.argv[1:]]


def resume_at_login(on: bool) -> None:
    """While books wait in the queue, book2audio starts again by itself at the next login, after
    a power cut or a restart, and carries on reading, without opening the page. Taken away once the
    queue is finished or stopped. Never an error: without it, the queue only waits to be started."""
    if sys.platform != "darwin":
        return
    try:
        if not on:
            LAUNCH_AGENT.unlink(missing_ok=True)
            return
        command = relaunch_command()
        if not command:
            return
        import plistlib
        LAUNCH_AGENT.parent.mkdir(parents=True, exist_ok=True)
        logs = Path.home() / "Library" / "Logs" / "book2audio.log"
        tmp = LAUNCH_AGENT.with_suffix(".tmp")
        tmp.write_bytes(plistlib.dumps({
            "Label": "com.book2audio.resume", "ProgramArguments": command, "RunAtLoad": True,
            "WorkingDirectory": os.getcwd(), "StandardOutPath": str(logs), "StandardErrorPath": str(logs),
            "EnvironmentVariables": {"BOOK2AUDIO_RESTARTED": "queue", "PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        }))
        tmp.replace(LAUNCH_AGENT)                    # written only: launchd reads it at the next login, not now
    except OSError:
        pass


def notify(message: str) -> None:
    """A macOS notification, for when the page is not in front. Never an error if it cannot be shown.
    The installer makes a small helper app for it, so that the notification carries the book2audio icon."""
    if sys.platform != "darwin":
        return
    try:
        if NOTIFIER.is_dir():
            (NOTIFIER.parent / "notification.txt").write_text(f"book2audio\n{' '.join(message.split())}\n", encoding="utf-8")
            if subprocess.run(["open", "-g", str(NOTIFIER)], capture_output=True, timeout=5).returncode == 0:
                return
        # The text is passed as an argument, never written into the script: AppleScript reads no \u escape, and a
        # French notice is never ASCII (« é »). A zero-width space keeps a text starting with "-" from being an option.
        text = " ".join(message.split())
        subprocess.run(["osascript", "-e", "on run argv", "-e", 'display notification (item 1 of argv) with title "book2audio"',
                        "-e", "end run", ("\u200b" if text.startswith("-") else "") + text], capture_output=True, timeout=5)
    except Exception:
        pass


# The notifications speak the language of the page, or of the Mac when no page has been opened
NOTICES = {
    "en": {"done": "{title} is ready to listen to.", "error": "{title} could not be finished."},
    "fr": {"done": "Le livre audio « {title} » est prêt.", "error": "Le livre « {title} » n'a pas pu être terminé."}}


def notice_text(kind: str, lang: str, title: str = "", done: int = 0, failed: int = 0) -> str:
    """A notification: one book done or failed ("done", "error"), or the end of the queue ("queue")."""
    fr = lang == "fr"
    if kind != "queue":
        return NOTICES["fr" if fr else "en"][kind].format(title=title)
    if fr:
        ready = "aucun livre prêt" if not done else "1 livre prêt" if done == 1 else f"{done} livres prêts"
        lost = "" if not failed else ", 1 n'a pas pu être terminé" if failed == 1 else f", {failed} n'ont pas pu être terminés"
        return f"La file d'attente est terminée : {ready}{lost}."
    ready = "no book ready" if not done else "1 book ready" if done == 1 else f"{done} books ready"
    lost = f", {failed} could not be finished" if failed else ""
    return f"The queue is finished: {ready}{lost}."


@functools.lru_cache(maxsize=None)
def system_language() -> str:
    """"fr" or "en": the Mac's first preferred language. Read once: a change is seen at the next launch."""
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["defaults", "read", "-g", "AppleLanguages"], capture_output=True, text=True, timeout=3).stdout
            found = re.search(r"[a-z]{2}", out)
            code = found.group(0) if found else ""
        else:
            code = os.environ.get("LANG", "")[:2]
    except Exception:                                # no defaults command, a timeout: English
        code = ""
    return "fr" if code == "fr" else "en"


class WebReport(Report):
    def __init__(self):
        self.lines: list[str] = []
        self.i = self.total = 0
        self.running = False
        self.stop = False
        self.error = ""
        self.preview = ""
        self.preview_at = 0
        self.sample_id = ""                   # the tab whose book the preview and the comparison were made from
        self.percent = 0
        self.left = ""
        self.left_s: float | None = None   # the same, in seconds: for the time of the whole queue
        self.pace: float | None = None     # characters read per second in this run, for a model with no known speed
        self.load_s: float | None = None   # how long the voice model took to load last time
        self.load_t0 = 0.0                 # when it started loading; 0 when nothing is loading
        self.book_s: float | None = None   # time to read the book once the model is ready
        self.model_ready = False           # the model was already loaded, for the book before
        self.current = ""
        self.kind = ""                     # "Book 1 of 3", "Preview", "Comparing models"
        self.title = ""                    # the book being read
        self.book_id = ""
        self.results: list[dict] = []      # model comparison, shown under the book
        self.comparing = ""
        self.segments: list[dict] = []     # one per chapter of the book being read
        self.now = 0                       # number of the chapter being read
        self.sampling = ""                 # the voice sample being made
        self.sample_errors: dict[str, str] = {}

    def log(self, message: str) -> None:
        print(message)
        self.lines = (self.lines + [message])[-200:]

    def loading(self, seconds: float | None, tracker: Tracker, ready: bool = False) -> None:
        self.load_s, self.load_t0, self.book_s, self.model_ready = seconds, time.time(), tracker.seconds_left(), ready
        self.percent = tracker.percent

    def waiting_for_model(self) -> dict:
        """For the page while the model loads: seconds left for the model, and for the book after it."""
        if not self.load_t0 or self.total:
            return {}
        return {"load_left": None if self.load_s is None else max(0.0, self.load_s - (time.time() - self.load_t0)),
                "book_left": self.book_s, "model_ready": self.model_ready}

    def current_seconds_left(self) -> float | None:
        """Seconds until the book being read is done, the model load included while it loads."""
        if self.load_t0 and not self.total:
            wait = self.waiting_for_model()
            return None if wait["book_left"] is None else (wait["load_left"] or 0) + wait["book_left"]
        return self.left_s                   # kept between two chapters, when nothing is reported for a moment

    def plan(self, chapters: list[dict]) -> None:
        self.load_t0 = 0.0
        self.left_s = self.pace = None
        self.segments = [{"n": c["n"], "title": c["title"], "w": max(c["chars"], 1), "p": 100 if c["done"] else 0} for c in chapters]
        self.now, self.i, self.total = 0, 0, 0

    def compare(self, results: list[dict], running: str) -> None:
        self.results, self.comparing = [dict(r) for r in results], running
        self.load_t0 = 0.0
        self.i = self.total = 0
        if running:
            self.current = f"Comparing models, {MODEL_LABELS.get(running, running)}"
            self.kind = f"Comparing models: {MODEL_LABELS.get(running, running)}"

    def voices(self, done: int, total: int, label: str, stem: str, error: str = "") -> None:
        if error:
            self.sample_errors[stem] = error
            self.log(f"{label}: {error}")
            return
        self.sampling, self.i, self.total = stem, 0, 0
        self.load_t0 = 0.0
        self.percent, self.left = int(100 * done / max(total, 1)), ""
        if stem:
            self.sample_errors.pop(stem, None)
            self.title = f"{label}, voice {done + 1} of {total}" if total > 1 else label

    def chapter(self, n: int, finished: bool = False) -> None:
        if not finished:                             # finished: written while the next one is already being read
            self.now, self.i, self.total = n, 0, 0
        for seg in self.segments:
            if seg["n"] == n:
                seg["p"] = 100 if finished else 0

    def progress(self, i: int, n: int, minutes: float, tracker: Tracker | None = None) -> None:
        self.i, self.total, self.load_t0 = i, n, 0.0
        for seg in self.segments:
            if seg["n"] == self.now:
                seg["p"] = min(99, int(100 * i / n))     # 100 only once the file is written
        if tracker:
            self.percent, self.left, self.left_s = tracker.percent, tracker.left_text(), tracker.seconds_left()
            if tracker.t0 and tracker.read >= 400:
                self.pace = (tracker.read + tracker.ahead) / max(time.time() - tracker.t0, 1.0)
        self.check_stop()

    def check_stop(self) -> None:
        if self.stop:
            raise Stopped()


def serve_ui(args, port: int = 8765, open_browser: bool = True) -> int:
    global REPORT
    state = REPORT = WebReport()
    jobs: queue.Queue = queue.Queue()
    session: dict = {"book": None, "out": None, "epub": None, "id": "", "restart": "", "ui_lang": ""}    # the book shown in the page
    drafts: dict[str, dict] = {}                     # every book dropped and not yet queued: one tab each in the page
    uploads = Path(tempfile.mkdtemp(prefix="book2audio-"))
    heard = uploads / "names"                        # names already heard in this session: played again at once
    words_lock = threading.Lock()
    boot = str(int(time.time() * 1000))              # lets the page tell a fresh start from the old one
    restarted = os.environ.pop("BOOK2AUDIO_RESTARTED", "")
    lock = threading.Lock()

    # The queue is a small file on disk, rewritten at every change: whatever
    # happens (Stop, crash, reboot), the next launch finds it as it was.
    try:
        items: list[dict] = json.loads(QUEUE_FILE.read_text())
    except (OSError, ValueError):
        items = []
    if not isinstance(items, list):                  # a file of another shape (edited, or from another version): set aside
        items = []
    items = [q for q in items if isinstance(q, dict) and all(isinstance(q.get(k), str) for k in ("id", "title", "epub", "out", "status"))]
    interrupted = False
    for item in items:
        if item.get("status") == "running":          # interrupted last time: a crash, a power cut, a restart
            item["status"], interrupted = "waiting", True

    def save_queue() -> None:
        QUEUE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = QUEUE_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(items, indent=1))
        tmp.replace(QUEUE_FILE)

    def files_done(out: Path, chapters: list[int], book: Book | None = None, key: dict | None = None) -> list[int]:
        if book is not None:                         # number and title: a book cut differently is not mistaken for done
            return [n for n in chapters if chapter_target(out, n, book.chapters[n - 1], "m4a").exists()]
        made = load_made_with(out) if key else {}    # key: the queued reading; another voice's chapters will be read again
        return [n for n in chapters if out.exists() and (p := next(iter(out.glob(f"{n:02d} - *.m4a")), None))
                and (made.get(p.name) is None or same_reading(made[p.name], key))]

    def audiobook_of(item: dict) -> Path | None:
        """The .m4b a queued book was given: the very name assemble() writes, never a guess among the files."""
        out = Path(item["out"])
        for name in (m4b_name(item["title"], out), f"{safe_name(item['title'])}.m4b"):   # the second: books made before
            if (out / name).is_file():
                return out / name
        return None

    def chapter_files(out: Path) -> list[str]:
        """The chapter files of a book with no .m4b (WAV or MP3, or no ffmpeg), in reading order: 9, 10, ... 100."""
        try:
            return sorted((f.name for f in out.iterdir() if re.fullmatch(r"\d{2,} - .+\.(m4a|mp3|wav)", f.name)),
                          key=lambda name: int(name.split(" ", 1)[0]))
        except OSError:
            return []

    def can_listen(item: dict) -> bool:
        """A finished or failed book, which no book waiting or being read in the same folder may rewrite or move to
        the Trash (the same book added again, with another voice). Called with the lock held."""
        return item["status"] in ("done", "error") and not any(
            q["out"] == item["out"] and q["status"] in ("waiting", "running") for q in items)

    def audio_file(query: str) -> Path | None:
        """The audio file the page asks for, from a queued book's folder (by its id) or the book being set up.
        Only a plain audio file name, inside that folder: never a path, a hidden file (.tmp- files, the queue),
        nor the audio of a book waiting or being read, which may be rewritten."""
        asked = parse_qs(query)
        name = Path(asked.get("f", [""])[0]).name
        if "id" in asked:                            # before the book being set up: the id names the folder
            with lock:
                item = next((q for q in items if q["id"] == asked["id"][0]), None)
                ended = bool(item) and can_listen(item)
            if not ended or name.startswith(".") or Path(name).suffix.lower() not in AUDIO_TYPES:
                return None
            folder = Path(item["out"])
        elif session["out"]:
            folder = session["out"]
        else:
            return None
        path = folder / name
        if not name or not path.is_file() or path.resolve().parent != folder.resolve():    # a link that leads out
            return None
        return path

    def made_by(out: Path, book: Book, chapters: list[int]) -> dict[int, dict]:
        """For the page: the model, voice and language each finished chapter was made with, when it is known,
        as the page would send them. `same`: a book queued with that choice would keep the chapter. It is decided
        here, as run_book decides it (the speed, the language code, a recording made again count too), so the page
        never says "done" for a chapter the reading will move to the Trash."""
        made = load_made_with(out)
        found = {}
        for n in chapters:
            m = made.get(chapter_target(out, n, book.chapters[n - 1], "m4a").name)
            if not m:
                continue
            choice = {"model": m.get("model"), "voice": m.get("voice"), "lang": reading_lang(str(m.get("lang") or ""))}
            try:
                opts = options(choice)
                choice["same"] = same_reading(m, reading_key(opts, language_for(book, opts)))
            except Exception:                        # a model or voice this Mac no longer knows: not the same
                choice["same"] = False
            found[n] = choice
        return found

    def reread_of(item: dict) -> set[int]:
        """The finished chapters of a queued book to read again for a name, and not read again yet."""
        wanted = item.get("reread")
        wanted = {n for n in wanted if isinstance(n, int)} if isinstance(wanted, list) else set()
        if state.running and state.book_id == item["id"] and state.kind.startswith("Book"):
            wanted -= {seg["n"] for seg in state.segments if seg["p"] == 100}
        return wanted

    def old_chapters(draft: dict, job: dict) -> list[int]:
        opts = options(job)
        return read_the_old_way(draft["book"], draft["out"], language_for(draft["book"], opts), opts, load_words(draft["out"]))

    def names_of(draft: dict) -> dict:
        """For the page: the names of a book, how they are said, what other volumes offer, the chapters read before."""
        book, words = draft["book"], load_words(draft["out"])
        if "names" not in draft:
            draft["names"] = find_names([p for c in book.chapters for p in c.paragraphs])[:MAX_NAMES]
        offered, titles = words_of_other_volumes(book, draft["out"], words)
        return {"names": draft["names"], "words": words, "offer": offered, "offer_from": titles, "old": old_chapters(draft, {})}

    def options(job: dict):
        return argparse.Namespace(**{**vars(args), "model": job.get("model") or args.model, "lang": job.get("lang") or args.lang,
                                     "voice": job.get("voice") or args.voice, "iphone": bool(job.get("iphone")),
                                     "reread": job.get("reread")})

    def sizes_of(book: Book, chapters: list[int]) -> list[int] | None:
        """The length of each queued chapter, kept with the book: the time of the whole queue needs it before it is opened."""
        return [book.chapters[n - 1].chars for n in chapters] if all(1 <= n <= len(book.chapters) for n in chapters) else None

    def has_sizes(q: dict) -> bool:
        return isinstance(q.get("sizes"), list) and len(q["sizes"]) == len(q["chapters"])

    def measure_old_items() -> None:
        """Books queued by an older version have no sizes: measured once, in the background."""
        with lock:
            todo = [(q, list(q["chapters"])) for q in items if q["status"] != "done" and not has_sizes(q)]
        for q, chapters in todo:
            try:
                sizes = sizes_of(open_book(Path(q["epub"]), args.min_chars), chapters)
                with lock:
                    if sizes and any(x is q for x in items) and q["chapters"] == chapters and not has_sizes(q):
                        q["sizes"] = sizes
                        save_queue()
            except (Exception, SystemExit):          # a book that cannot be opened now: it just has no estimate
                pass

    def queue_left(on_disk: dict[str, list[int]]) -> float | None:
        """Seconds until the whole queue is read, for the page: None when there is nothing to add or a part is unknown."""
        models: dict[str, str] = {}

        def model_of(q: dict) -> str:                # as options() and run_book choose it
            lang = (q.get("lang") or args.lang or "en").lower()
            if not (q.get("model") or args.model) and lang not in models:
                models[lang] = default_model(lang)
            return q.get("model") or args.model or models[lang]

        def book(q: dict) -> dict:
            left = [c for n, c in zip(q["chapters"], q["sizes"]) if n not in on_disk.get(q["id"], ())] if has_sizes(q) else None
            return {"model": model_of(q), "chars": None if left is None else sum(left)}
        with lock:
            queued = [dict(q) for q in items]        # copied: the models are found outside the lock
        running = next((q for q in queued if q["status"] == "running"), None)
        reading = state.running and state.kind.startswith("Book") and running is not None
        if state.running and not reading:
            return None                              # a preview, a comparison: the queue is not being read
        after = [book(q) for q in queued if q["status"] == "waiting" or not reading and q["status"] == "error"]
        if not after:
            return None                              # the book being read is the last: its own time is already shown
        speeds = load_speeds(batch=getattr(args, "batch", None))
        if reading:
            now_model = model_of(running)
            if not speeds.get(now_model) and state.pace:
                speeds[now_model] = state.pace / CHARS_PER_SECOND     # this run's pace, for the books after with this model
            return queue_seconds_left(state.current_seconds_left(), after, speeds, load_times(), loaded=now_model)
        loaded = next(iter(list(_synth_cache)), ("",))[0]
        return queue_seconds_left(0.0, after, speeds, load_times(), loaded=loaded)

    def language_for(book: Book, opts) -> str:
        if "kokoro" in (opts.model or "") and (opts.voice or "").startswith("b"):
            return "en-gb"
        return (opts.lang or book.language or "en").lower()

    def catalog() -> dict:
        """For the page: which models speak which language on this Mac, and the one to pick for each."""
        picks = {code: recommend(code) for code in LANGUAGES}
        return {"languages": LANGUAGES,
                "speaks": {m: v["langs"].split() for m, v in MODELS.items()},
                "fits": {m: model_fit(m) for m in MODELS},
                "recommended": {code: r["recommended"] for code, r in picks.items()},
                # best first: the page offers the first model fast enough for one night
                "order": {code: r["order"] for code, r in picks.items()},
                # the listening time: characters read in a minute of audio, by model and language
                "pace": {m: {code: chars_per_minute(code, m, args.speed) for code in LANGUAGES} for m in MODELS},
                "icloud": ICLOUD.exists(),             # no iCloud Drive on this Mac: the page does not offer the copy
                "voices": {m: {code: [{"id": v, "name": name, "note": note, "stem": voice_stem(m, code, v)} for v, name, note in rows]
                               for code, rows in by_lang.items()} for m, by_lang in VOICE_CATALOG.items()}}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):          # keep the terminal quiet
            pass

        def reply(self, data, status: int = 200):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_file(self, data: bytes, kind: str, cache: bool = False):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            if cache:
                self.send_header("Cache-Control", "max-age=86400")
            self.end_headers()
            self.wfile.write(data)

        def send_audio(self, path: Path, head: bool = False):
            """Streamed from the file, in the range asked: a whole audiobook is hundreds of MB, and a player
            seeking in it asks for many ranges. Several ranges at once, or a range not understood: the whole file."""
            size = path.stat().st_size
            start, end = 0, size - 1
            rng = re.fullmatch(r"bytes=(\d*)-(\d*)", (self.headers.get("Range") or "").strip())
            if rng and (rng.group(1) or rng.group(2)):       # Safari only plays audio served in ranges
                first, last = rng.groups()
                if first:
                    start, end = int(first), min(int(last), size - 1) if last else size - 1
                else:
                    start = max(0, size - int(last))
                if start >= size or (first and last and int(first) > int(last)):   # past the end, or backwards
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", AUDIO_TYPES.get(path.suffix.lower(), "audio/wav"))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(max(0, end - start + 1)))
            self.send_header("Cache-Control", "no-store")    # a book read again rewrites its .m4b under the same name
            self.end_headers()
            if head:
                return
            try:
                with path.open("rb") as f:
                    f.seek(start)
                    left = end - start + 1
                    while left > 0 and (chunk := f.read(min(65536, left))):
                        self.wfile.write(chunk)
                        left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                return                               # the browser dropped this range: it does on every seek

        def from_elsewhere(self) -> bool:
            """Only this Mac may use the app: a web page renamed to point at it (DNS rebinding) is refused."""
            host = (self.headers.get("Host") or "").lower()
            if host and host not in (f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"):
                self.reply({"error": "forbidden"}, 403)
                return True
            return False

        def do_GET(self):
            if self.from_elsewhere():
                return
            url = urlparse(self.path)
            if url.path == "/":
                body = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif url.path == "/status":
                book = session["book"]
                if (lang := parse_qs(url.query).get("lang", [""])[0]) in ("fr", "en"):
                    session["ui_lang"] = lang        # the page's language, for the notifications
                with lock:
                    # chapters on disk, per book: counted once, for the list and for the time of the whole queue
                    on_disk = {q["id"]: [n for n in files_done(Path(q["out"]), q["chapters"], key=q.get("key")) if n not in reread_of(q)]
                               for q in items}
                    view = [{"id": q["id"], "title": q["title"], "status": q["status"], "note": q.get("note", ""),
                             "detail": q.get("detail", ""),
                             "cover": Path(q["out"]).exists() and any(Path(q["out"]).glob("cover.*")),
                             "iphone": bool(q.get("iphone")) and ICLOUD.exists(),
                             "chapters": len(q["chapters"]), "done": len(on_disk[q["id"]]),
                             # a finished or failed book can be heard in the page, from its .m4b or its chapters
                             "listen": can_listen(q) and bool(audiobook_of(q) or chapter_files(Path(q["out"])))}
                            for q in items]
                self.reply({"running": state.running, "lines": state.lines[-12:], "i": state.i, "total": state.total,
                            "error": state.error, "percent": state.percent, "left": state.left, "current": state.current,
                            "queue_left": queue_left(on_disk), **(state.waiting_for_model() if state.running else {}),
                            "preview": state.preview, "preview_at": state.preview_at, "queue": view,
                            "compare": state.results, "comparing": state.comparing, "sample_id": state.sample_id,
                            "segments": state.segments if state.running else [], "now": state.now,
                            "speeds": load_speeds(batch=getattr(args, "batch", None)), "machine": {"chip": machine_info()["chip"], "memory_gb": machine_info()["memory_gb"]},
                            "samples": sorted(set(voice_samples()) | set(_published)), "sampling": state.sampling if state.running else "",
                            "sample_errors": state.sample_errors, "my_voices": my_voices(),
                            "heard": sorted(p.stem for p in heard.glob("[0-9a-f]*.*")),
                            "boot": boot, "kind": book_kind(), "title": state.title, "book_id": state.book_id if state.kind.startswith("Book") else "",
                            "book_done": (done := files_done(session["out"], list(range(1, len(book.chapters) + 1)), book) if book else []),
                            "book_made": {str(n): m for n, m in made_by(session["out"], book, done).items()} if book else {}})
            elif url.path == "/cover":                # the cover of the book being set up, or of a queued one
                wanted = parse_qs(url.query).get("id", [""])[0]
                data, kind = b"", "image/jpeg"
                with lock:
                    folder = next((Path(q["out"]) for q in items if q["id"] == wanted), None) if wanted else None
                if folder:
                    found = next(iter(sorted(folder.glob("cover.*"))), None) if folder.exists() else None
                    if found:
                        data, kind = found.read_bytes(), "image/png" if found.suffix == ".png" else "image/jpeg"
                elif session["book"] and session["book"].cover:
                    data, kind = session["book"].cover, "image/png" if session["book"].cover_ext == ".png" else "image/jpeg"
                if not data:
                    return self.reply({"error": "no cover"}, 404)
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif url.path == "/audio":
                path = audio_file(url.query)
                if not path:
                    return self.reply({"error": "not found"}, 404)
                self.send_audio(path)
            elif url.path == "/listen":               # what the page's player can play of a queued book
                wanted = parse_qs(url.query).get("id", [""])[0]
                with lock:
                    item = next((dict(q) for q in items if q["id"] == wanted), None)
                    ended = bool(item) and can_listen(item)      # a book waiting or being read may be rewritten
                m4b = audiobook_of(item) if ended else None
                if m4b:                              # one file: its chapters are times in it
                    return self.reply({"title": item["title"], "file": m4b.name, "chapters": m4b_chapters(m4b)})
                files = chapter_files(Path(item["out"])) if ended else []
                if not files:
                    return self.reply({"error": "No audio yet for this book."}, 404)
                self.reply({"title": item["title"], "file": "",
                            "chapters": [{"title": Path(f).stem.split(" - ", 1)[1], "file": f} for f in files]})
            elif url.path == "/names":
                draft = drafts.get(parse_qs(url.query).get("id", [""])[0])
                if not draft:
                    return self.reply({"error": "This book is no longer open. Drop it again."}, 404)
                self.reply(names_of(draft))
            elif url.path == "/name":                 # a name said by the chosen voice
                stem = parse_qs(url.query).get("s", [""])[0]
                path = next(heard.glob(f"{stem}.*"), None) if re.fullmatch(r"[0-9a-f]{16}", stem) else None
                if not path:
                    return self.reply({"error": "not found"}, 404)
                self.send_audio(path)
            elif url.path == "/voice":                # a voice sample made earlier on this Mac
                stem = parse_qs(url.query).get("s", [""])[0]
                path = voice_samples().get(stem) or fetch_published(stem)
                if not path:
                    return self.reply({"error": "not found"}, 404)
                self.send_audio(path)
            elif url.path in ("/favicon.ico", "/favicon.png", "/apple-touch-icon.png"):
                import base64
                self.send_file(base64.b64decode(ICON_180 if "apple" in url.path else ICON_64), "image/png", cache=True)
            else:
                self.reply({"error": "not found"}, 404)

        def do_HEAD(self):                        # a player may ask for the size of the audio first
            if self.from_elsewhere():
                return
            url = urlparse(self.path)
            path = audio_file(url.query) if url.path == "/audio" else None
            if not path:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_audio(path, head=True)

        def do_POST(self):
            if self.from_elsewhere():
                return
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                return self.reply({"error": "forbidden"}, 403)   # only this page may drive the app
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                if self.path == "/open":
                    name = Path(unquote(self.headers.get("X-Name", "book.epub"))).name
                    draft_id = f"{time.time_ns()}"
                    path = uploads / draft_id / name      # a folder each: two books may have the same file name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(body)
                    book = open_book(path, args.min_chars)
                    others = {str(d["out"]): d["book"].key for d in drafts.values()}   # two tabs "Tome 1": two folders
                    drafts[draft_id] = {"book": book, "out": args.out or default_out(book, others), "epub": path, "id": draft_id}
                    if not self.headers.get("X-Background"):     # several books dropped: the one shown stays the one shown
                        session.update(drafts[draft_id])
                        state.preview, state.results = "", []
                    everything = list(range(1, len(book.chapters) + 1))
                    done = files_done(drafts[draft_id]["out"], everything, book)
                    extra = outside_story(book.chapters)
                    made = made_by(drafts[draft_id]["out"], book, done)
                    self.reply({"id": draft_id, "title": book.title, "author": book.author, "language": (args.lang or book.language or "en").lower(),
                                "out": str(drafts[draft_id]["out"]).replace(str(Path.home()), "~"),
                                "catalog": catalog(), "cover": bool(book.cover), "series": book.series, "volume": book.volume,
                                "chapters": [{"n": n, "title": c.title, "chars": c.chars, "done": n in done,
                                              "made": made.get(n), "skip": n in extra}
                                             for n, c in enumerate(book.chapters, 1)]})
                elif self.path == "/compare":
                    if state.running:
                        return self.reply({"error": "Already working. Stop it first."}, 409)
                    if not session["book"]:
                        return self.reply({"error": "Choose a book first."}, 400)
                    state.sample_id = session["id"]
                    state.running, state.stop, state.error, state.lines, state.current = True, False, "", [], "Comparing models"
                    state.kind, state.title = "Comparing models", session["book"].title
                    state.percent, state.left, state.segments, state.now, state.results = 0, "", [], 0, []
                    state.load_t0 = 0.0
                    jobs.put({"kind": "compare", **json.loads(body)})
                    self.reply({"ok": True})
                elif self.path == "/myvoice":
                    if self.headers.get("X-Consent") != "yes":
                        return self.reply({"error": "Confirm first that this is your voice, or that the person agrees."}, 400)
                    if len(body) > 60_000_000:
                        return self.reply({"error": "This recording is too big. 10 to 20 seconds are enough."}, 400)
                    try:
                        voice = save_my_voice(unquote(self.headers.get("X-Name", "")), body, self.headers.get("X-Ext", ""))
                    except ValueError as e:
                        return self.reply({"error": str(e)}, 400)
                    self.reply({"ok": True, "voice": voice, "my_voices": my_voices()})
                elif self.path == "/myvoice/delete":
                    if state.running:
                        return self.reply({"error": "Wait until nothing is being read."}, 409)
                    delete_my_voice(str(json.loads(body).get("id", "")))
                    self.reply({"ok": True, "my_voices": my_voices()})
                elif self.path == "/voices":
                    if state.running:
                        return self.reply({"error": "Voice samples can be created when nothing else is being read."}, 409)
                    job = json.loads(body)
                    model, lang = str(job.get("model", "")), str(job.get("lang", ""))
                    known = [v for v, _, _ in VOICE_CATALOG.get(model, {}).get(lang, [])]
                    if model == "clone" and lang in MODELS["clone"]["langs"].split():
                        known = [v["id"] for v in my_voices()]
                    wanted = [v for v in job.get("voices", []) if v in known]
                    if not wanted:
                        return self.reply({"error": "This model has no such voice in this language."}, 400)
                    if model_fit(model) == "no":
                        return self.reply({"error": "This model is too big for this Mac."}, 400)
                    state.running, state.stop, state.error, state.lines, state.current = True, False, "", [], "Voice samples"
                    state.kind, state.title = "Creating voice samples" if len(wanted) > 1 else "Creating a voice sample", MODEL_LABELS.get(model, model)
                    state.percent, state.left, state.segments, state.now = 0, "", [], 0
                    state.load_t0 = 0.0
                    jobs.put({"kind": "voices", "model": model, "lang": lang, "voices": wanted})
                    self.reply({"ok": True})
                elif self.path == "/preview":
                    if state.running:
                        return self.reply({"error": "Already working. Stop it first."}, 409)
                    if not session["book"]:
                        return self.reply({"error": "Choose a book first."}, 400)
                    state.sample_id = session["id"]
                    state.running, state.stop, state.error, state.lines, state.current = True, False, "", [], "Preview"
                    state.kind, state.title = "Preview", session["book"].title
                    state.percent, state.left, state.segments, state.now = 0, "", [], 0
                    state.load_t0 = 0.0
                    jobs.put({"kind": "preview", **json.loads(body)})
                    self.reply({"ok": True})
                elif self.path == "/words":                # names corrected: kept with the book at once
                    job = json.loads(body)
                    draft = drafts.get(job.get("id"))
                    if not draft:
                        return self.reply({"error": "This book is no longer open. Drop it again."}, 404)
                    changed = job.get("words") if isinstance(job.get("words"), dict) else {}
                    with words_lock:
                        words = load_words(draft["out"])
                        for name, said in changed.items():
                            words.pop(_clean(unicodedata.normalize("NFC", name)), None)     # nothing written: said as printed
                            words[name] = said
                        save_words(draft["out"], draft["book"], words)
                    self.reply(names_of(draft))
                elif self.path == "/name":                 # hear a name as it would be said, saved or not
                    job = json.loads(body)
                    draft = drafts.get(job.get("id"))
                    if not draft:
                        return self.reply({"error": "This book is no longer open. Drop it again."}, 404)
                    book, opts, name = draft["book"], options(job), _clean(str(job.get("name") or ""))
                    language, words = language_for(book, opts), load_words(draft["out"])
                    if not re.search(r"\w", name):
                        return self.reply({"error": "Write a name first."}, 400)
                    words.pop(name, None)
                    words = clean_words({**words, name: str(job.get("say") or "")})
                    sentence = name_sentence(book, name)
                    stem = hashlib.sha256(json.dumps([reading_key(opts, language), language, say_names(sentence, words)],
                                                     sort_keys=True).encode()).hexdigest()[:16]
                    if any(heard.glob(f"{stem}.*")):
                        return self.reply({"ok": True, "heard": stem})
                    if state.running:
                        return self.reply({"error": "Names can be heard when nothing else is being read."}, 409)
                    state.running, state.stop, state.error, state.lines, state.current = True, False, "", [], "A name"
                    state.kind, state.title = "Saying a name", name
                    state.percent, state.left, state.segments, state.now = 0, "", [], 0
                    state.load_t0 = 0.0
                    jobs.put({"kind": "name", "name": name, "sentence": sentence, "words": words, "language": language, "opts": opts, "stem": stem})
                    self.reply({"ok": True, "heard": stem})
                elif self.path == "/select":               # another tab: that book is the one the page works on
                    draft = drafts.get(json.loads(body).get("id"))
                    if not draft:
                        return self.reply({"error": "This book is no longer open. Drop it again."}, 404)
                    session.update(draft)
                    self.reply({"ok": True})
                elif self.path == "/discard":              # tabs closed without making their audiobook, or the page left
                    wanted = json.loads(body or b"{}")
                    for i in wanted.get("ids") or [wanted.get("id")]:
                        draft = drafts.pop(i, None)
                        if not draft:
                            continue
                        if session["book"] is draft["book"]:
                            session.update(book=None, out=None, epub=None, id="")
                        shutil.rmtree(draft["epub"].parent, ignore_errors=True)
                    self.reply({"ok": True})
                elif self.path == "/queue/add":
                    job = json.loads(body)
                    draft = drafts.get(job.get("id")) if job.get("id") else session
                    if not draft or not draft["book"]:
                        return self.reply({"error": "Choose a book first."}, 400)
                    book, out, epub = draft["book"], draft["out"], draft["epub"]
                    chapters = sorted(n for n in job.get("chapters", []) if 1 <= n <= len(book.chapters))
                    if not args.out:                       # chosen again: the command line may have taken that folder meanwhile
                        out = draft["out"] = default_out(book, {str(d["out"]): d["book"].key for d in drafts.values() if d is not draft})
                    out.mkdir(parents=True, exist_ok=True)
                    claim_folder(out, book)
                    opts = options(job)
                    key = reading_key(opts, language_for(book, opts))    # its row counts only the chapters this voice made
                    # ticked although they are done: read again, for the names they say the old way
                    reread = [n for n in old_chapters({"book": book, "out": out}, job) if n in chapters]
                    source = out / (".source" + epub.suffix.lower())   # kept so the queue survives a restart
                    shutil.copy2(epub, source)
                    if book.cover:
                        (out / f"cover{book.cover_ext}").write_bytes(book.cover)
                    with lock:
                        if any(q["out"] == str(out) and q["status"] == "running" for q in items):
                            return self.reply({"error": "This book is being read right now."}, 409)
                        items[:] = [q for q in items if not (q["out"] == str(out) and q["status"] != "done")]
                        items.append({"id": str(int(time.time() * 1000)), "title": book.title, "epub": str(source), "out": str(out),
                                      "chapters": chapters, "sizes": sizes_of(book, chapters),   # for the time of the whole queue
                                      "model": job.get("model"), "voice": job.get("voice"), "lang": job.get("lang"),
                                      **({"reread": reread} if reread else {}), "key": key, "iphone": bool(job.get("iphone")), "status": "waiting", "note": ""})
                        save_queue()
                    if drafts.pop(job.get("id"), None):    # its copy is in the book's folder now
                        shutil.rmtree(epub.parent, ignore_errors=True)
                    self.reply({"ok": True, "out": str(out).replace(str(Path.home()), "~")})
                elif self.path == "/queue/order":          # books dragged in the list: the next one read is the first waiting
                    # Only the books not started yet move, among the places they hold: the one being read,
                    # and those finished, stay where they are.
                    wanted = json.loads(body).get("ids") or []
                    with lock:
                        running = max((k for k, q in enumerate(items) if q["status"] == "running"), default=-1)
                        slots = [k for k, q in enumerate(items) if k > running and q["status"] in ("waiting", "error")]
                        by_id = {items[k]["id"]: items[k] for k in slots}
                        if sorted(wanted) != sorted(by_id):
                            return self.reply({"error": "The queue has just changed. Try again."}, 409)
                        for k, i in zip(slots, wanted):
                            items[k] = by_id[i]
                        save_queue()
                    self.reply({"ok": True})
                elif self.path == "/queue/remove":
                    wanted = json.loads(body).get("id")
                    with lock:
                        items[:] = [q for q in items if q["id"] != wanted or q["status"] == "running"]
                        save_queue()
                    self.reply({"ok": True})
                elif self.path == "/queue/start":
                    if state.running:
                        return self.reply({"error": "Already working."}, 409)
                    with lock:
                        for q in items:
                            if q["status"] == "error":       # an explicit start is also a retry
                                q["status"], q["note"], q["detail"] = "waiting", "", ""
                        save_queue()
                    state.running, state.stop, state.error, state.lines, state.current = True, False, "", [], ""
                    state.kind, state.title = "Getting ready", ""
                    state.percent, state.left = 0, ""
                    state.load_t0 = 0.0
                    jobs.put({"kind": "queue"})
                    self.reply({"ok": True})
                elif self.path == "/stop":
                    state.stop = True
                    resume_at_login(False)           # stopped on purpose: not to be started again at login
                    self.reply({"ok": True})
                elif self.path == "/folder":
                    wanted = (json.loads(body) if body else {}).get("id")
                    with lock:
                        folder = next((Path(q["out"]) for q in items if q["id"] == wanted), None) if wanted else session["out"]
                    if folder:
                        folder.mkdir(parents=True, exist_ok=True)
                        subprocess.run(["open", str(folder)], check=False)
                    self.reply({"ok": True})
                elif self.path == "/quit":
                    state.stop = True
                    resume_at_login(False)
                    jobs.put(None)
                    self.reply({"ok": True})
                elif self.path == "/restart":
                    session["restart"] = "queue" if state.running and state.current.startswith("Book ") else "idle"
                    state.stop = True
                    jobs.put(None)
                    self.reply({"ok": True})
                else:
                    self.reply({"error": "not found"}, 404)
            except SystemExit as e:                  # friendly errors raised while reading the book
                self.reply({"error": str(e)}, 400)
            except Exception as e:
                self.reply({"error": f"{type(e).__name__}: {e}"}, 500)

    def book_kind() -> str:
        """"Book 2 of 5": counted again at every look, since books can be added and moved while one is read."""
        if not state.kind.startswith("Book ") or not state.running:
            return state.kind
        with lock:
            ids = [q["id"] for q in items]
        return f"Book {ids.index(state.book_id) + 1} of {len(ids)}" if state.book_id in ids else state.kind

    def notice_lang() -> str:
        return session["ui_lang"] or system_language()

    def run_queue() -> None:
        """Read the waiting books one after the other, in the order of the list."""
        if state.stop:                               # stopped before it began
            return
        resume_at_login(True)
        ready = failed = 0                           # only the books read in this run: older done ones are not news
        last = None
        while not state.stop:
            with lock:
                item = next((q for q in items if q["status"] == "waiting"), None)
                if not item:
                    break
                item["status"] = "running"
                position = sum(1 for q in items if q["status"] in ("done", "running", "error"))
                save_queue()
            state.current = f"Book {position} of {len(items)}, {item['title']}"
            state.kind, state.title, state.book_id = f"Book {position} of {len(items)}", item["title"], item["id"]
            state.percent, state.left, state.segments, state.now = 0, "", [], 0
            state.left_s = state.pace = None
            state.load_t0 = 0.0
            state.log(f"=== {item['title']} ===")
            status, note, detail, opening = "done", "", "", False
            try:
                if not ffmpeg_exe():                 # the page wants an audiobook file: WAV files alone are not one
                    raise SystemExit(NO_FFMPEG)
                opening = True
                book = open_book(Path(item["epub"]), args.min_chars)
                opening = False
                if not has_sizes(item):              # queued by an older version: the book is open, measuring is free
                    item["sizes"] = sizes_of(book, item["chapters"])
                opts = options(item)
                note = "\n".join(run_book(book, item["chapters"], language_for(book, opts), opts, Path(item["out"])) or [])
            except (Stopped, KeyboardInterrupt):
                status = "waiting"                   # its position is kept: it goes on from there next time
                raise
            except BaseException as e:               # one bad book must not block the ones behind it
                status, note, detail = "error", plain_failure(e, Path(item["out"]), opening), failure_detail(e)
                state.log(f"Could not finish this book: {note}")
                if detail:                           # the plain words for the page, the cause for the log
                    state.log(f"Technical detail: {detail}")
                import traceback
                traceback.print_exc()                # to ~/Library/Logs/book2audio.log when started from the app
            finally:
                left = sorted(reread_of(item))
                with lock:
                    item["status"], item["note"], item["detail"] = status, note, detail
                    if "reread" in item:
                        item["reread"] = left
                    try:
                        save_queue()
                    except OSError as e:             # a full disk: what went wrong with the book matters more
                        state.log(f"Could not save the queue: {e}")
            ready += status == "done"
            failed += status == "error"
            with lock:
                more = any(q["status"] == "waiting" for q in items)
            if more:
                notify(notice_text(status, notice_lang(), title=item["title"]))
            else:                                    # folded into the end of the queue: two notifications close together get lost
                last = (status, item["title"])
        if not state.stop:
            resume_at_login(False)
            state.log("The queue is finished.")
            if ready + failed == 1 and last:         # a single book keeps its own message
                notify(notice_text(last[0], notice_lang(), title=last[1]))
            elif ready + failed > 1:
                notify(notice_text("queue", notice_lang(), done=ready, failed=failed))

    url = f"http://127.0.0.1:{port}/"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError:
        try:                                         # already running: just show it
            import urllib.request
            json.loads(urllib.request.urlopen(url + "status", timeout=3).read())["queue"]
        except Exception:
            sys.exit(f"Port {port} is used by another program, so book2audio cannot start.")
        print("book2audio is already running: opening its page.")
        if open_browser:
            webbrowser.open(url)
        return 0
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=load_published, daemon=True).start()
    threading.Thread(target=measure_old_items, daemon=True).start()
    print(f"book2audio is running at {url}  (close this window or press Ctrl+C to quit)")
    if open_browser and not restarted:
        webbrowser.open(url)
    if restarted == "queue" or interrupted and any(q["status"] == "waiting" for q in items):
        # it was reading when asked to restart, or when the Mac or the program stopped: carry on
        state.running, state.stop, state.kind = True, False, "Getting ready"
        if interrupted and restarted != "queue":
            state.log("The reading had been interrupted: it carries on where it stopped.")
        jobs.put({"kind": "queue"})

    # Closing the Terminal window is quitting, as Ctrl+C is: the reading does not start again at login.
    import signal
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGHUP"):
        def hang_up(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGHUP, hang_up)
    # The voice model runs here, in the main thread: the web server only hands over jobs.
    while True:
        job = jobs.get()
        if job is None:
            break
        try:
            if job["kind"] == "compare":
                book, opts = session["book"], options(job)
                first = min(n for n in job.get("chapters", [1]) if 1 <= n <= len(book.chapters))
                run_compare(sample_of(book, first), language_for(book, opts), opts, session["out"])
            elif job["kind"] == "voices":
                run_voice_samples(job["model"], job["lang"], job["voices"], args)
            elif job["kind"] == "name":
                run_name(job["name"], job["sentence"], job["words"], job["language"], job["opts"], heard / f"{job['stem']}.{pick_format('m4a')}")
            elif job["kind"] == "preview":
                book, opts = session["book"], options(job)
                first = min(n for n in job.get("chapters", [1]) if 1 <= n <= len(book.chapters))
                target = run_preview(book, first, language_for(book, opts), opts, session["out"])
                state.preview, state.preview_at = target.name, int(time.time())
            else:
                run_queue()
        except Stopped:
            state.log("Stopped. The samples already made are kept." if job["kind"] == "voices"
                      else "Stopped. Everything read so far is kept: resume the queue to continue.")
        except KeyboardInterrupt:
            resume_at_login(False)                   # Ctrl+C: stopped on purpose
            raise
        except BaseException as e:
            if job["kind"] == "queue" and not session["restart"]:
                resume_at_login(False)               # the queue broke down: starting it at login would only break again
            state.error = plain_failure(e)
            if failure_detail(e):                    # the plain words on the page, the cause in its log
                state.log(f"Technical detail: {failure_detail(e)}")
            import traceback
            traceback.print_exc()
        finally:
            state.running = False
            state.i = state.total = 0
            state.sampling = ""
    server.shutdown()
    server.server_close()
    if session["restart"]:
        # Start again in place: same command, same window, with whatever version is now installed.
        for old in _synth_cache.values():
            if hasattr(old, "close"):
                old.close()
        os.environ["BOOK2AUDIO_RESTARTED"] = session["restart"]
        print("Restarting book2audio...")
        sys.stdout.flush()
        os.execv(sys.executable, [sys.executable, *sys.argv])
    return 0


def cli() -> None:
    """Entry point of the `book2audio` command."""
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to continue where it left off.")
        sys.exit(130)


if __name__ == "__main__":
    cli()
