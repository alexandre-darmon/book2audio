"""What the voice is given to say: printed text turned into spoken text, cut into passages, and the small helpers around it."""
import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import book2audio as b  # noqa: E402


def fr(text):
    return b.prepare_text(text, "fr")


def en(text):
    return b.prepare_text(text, "en")


# ---- Numbers in French words ----

def test_fr_number_follows_french_spelling():
    cases = {0: "zéro", 1: "un", 16: "seize", 17: "dix-sept", 21: "vingt et un", 22: "vingt-deux",
             70: "soixante-dix", 71: "soixante et onze", 72: "soixante-douze", 80: "quatre-vingts",
             81: "quatre-vingt-un", 91: "quatre-vingt-onze", 99: "quatre-vingt-dix-neuf", 100: "cent",
             101: "cent un", 200: "deux cents", 201: "deux cent un", 1000: "mille", 1001: "mille un",
             2000: "deux mille", 1984: "mille neuf cent quatre-vingt-quatre"}
    for n, word in cases.items():
        assert b.fr_number(n) == word, n


def test_fr_number_covers_its_whole_range_with_words_only():
    # every number a book may print up to 9999 comes out as letters, never digits or an error
    for n in range(10000):
        word = b.fr_number(n)
        assert word and not re.search(r"\d", word), n
    assert b.fr_number(9999) == "neuf mille neuf cent quatre-vingt-dix-neuf"


def test_fr_ordinal():
    cases = {1: "premier", 2: "deuxième", 4: "quatrième", 5: "cinquième", 9: "neuvième", 11: "onzième",
             19: "dix-neuvième", 20: "vingtième", 21: "vingt et unième", 71: "soixante et onzième",
             80: "quatre-vingtième", 100: "centième", 200: "deux centième", 1000: "millième"}
    for n, word in cases.items():
        assert b.fr_ordinal(n) == word, n
    assert b.fr_ordinal(1, feminine=True) == "première"
    # only the first changes with gender
    assert b.fr_ordinal(3, feminine=True) == "troisième"


def test_roman_reads_valid_numerals_and_rejects_the_rest():
    assert [b.roman(x) for x in ["I", "IV", "IX", "XIV", "XL", "XC", "MCMLXXXIV", "MMMCMXCIX"]] == [
        1, 4, 9, 14, 40, 90, 1984, 3999]
    # malformed numerals and ordinary words must not be taken for numbers
    for text in ["", "IIII", "VX", "IC", "iv", "ABC", "MIX ", "LIVRE"]:
        assert b.roman(text) is None, text


# ---- prepare_text, French ----

def test_french_titles_of_address_are_spelled_out():
    assert fr("M. Dupont et Mme Durand.") == "Monsieur Dupont et Madame Durand."
    assert fr("MM. Dupont, Mlle Rose et Mlles Lili.") == "Messieurs Dupont, Mademoiselle Rose et Mesdemoiselles Lili."
    assert fr("Le Dr Watson et le Pr Martin.") == "Le Docteur Watson et le Professeur Martin."
    assert fr("Mgr Myriel à St Louis et Ste Anne.") == "Monseigneur Myriel à Saint Louis et Sainte Anne."
    # a saint inside a place name keeps its hyphen
    assert fr("Il alla à St-Malo.") == "Il alla à Saint-Malo."


def test_monsieur_before_a_particle_is_spelled_out():
    # Stendhal, Balzac, Proust: "M. de ..." is everywhere in French novels
    assert fr("M. de Rênal sortit.") == "Monsieur de Rênal sortit."


def test_french_abbreviations():
    assert fr("Il partit, etc.") == "Il partit, et cetera."
    assert fr("Des pommes, etc. Puis il partit.") == "Des pommes, et cetera. Puis il partit."
    # in the middle of a sentence "etc." is not a full stop
    assert fr("des pommes etc. et des poires") == "des pommes et cetera et des poires"
    assert fr("cf. le texte, c.-à-d. ceci") == "voir le texte, c'est-à-dire ceci"
    assert fr("voir p. 12, le N° 5") == "voir page 12, le numéro 5"
    assert fr("Au Ve siècle av. J.-C.") == "Au cinquième siècle avant Jésus-Christ."   # the period also ends the sentence


def test_centuries_kings_and_parts_become_words():
    assert fr("Au XIXe siècle, Louis XIV régnait.") == "Au dix-neuvième siècle, Louis quatorze régnait."
    assert fr("Le XXe siècle et le Ier siècle") == "Le vingtième siècle et le premier siècle"
    assert fr("Napoléon Ier et la Ire République") == "Napoléon premier et la première République"
    assert fr("Le chapitre VI, le livre I") == "Le chapitre six, le livre premier"
    assert fr("Chapitre X, le roi Louis XVI") == "Chapitre dix, le roi Louis seize"


def test_a_lone_capital_letter_is_not_taken_for_a_king():
    # V and X alone are read only after a king's or a pope's name, and never as an initial
    assert fr("Henri IV et Charles V") == "Henri quatre et Charles cinq"
    assert fr("Pie X était là") == "Pie dix était là"
    assert fr("Charles V. Martin vint") == "Charles V. Martin vint"
    assert fr("Malcolm X parla") == "Malcolm X parla"
    assert fr("Paul V") == "Paul cinq"


def test_french_ordinals_in_digits():
    assert fr("Le 1er mai, la 1re fois, la 2e fois, le 21e jour, le 100e") == \
        "Le premier mai, la première fois, la deuxième fois, le vingt et unième jour, le centième"


def test_french_clock_times():
    assert fr("Il est 7 h 12, puis 1 h.") == "Il est 7 heures 12, puis 1 heure."
    assert fr("à 3h") == "à 3 heures"
    assert fr("Il est 12 h 30 et 21 h") == "Il est 12 heures 30 et 21 heures"
    # "21 heures" must not lose its s through the "1 heure" rule
    assert "21 heure " not in fr("21 h ce soir")


def test_dialogue_and_inner_dashes():
    assert fr("— Bonjour, dit-il.") == "Bonjour, dit-il."
    assert fr("– Oui.") == "Oui."
    assert fr("Il vint — enfin — me voir.") == "Il vint, enfin, me voir."
    assert fr("- Oui, dit-il - peut-être.") == "Oui, dit-il, peut-être."
    # hyphenated words are untouched, and a dash before a full stop leaves no ", ."
    assert fr("Viens-tu ? Peut-être.") == "Viens-tu ? Peut-être."
    assert fr("Il hésita — .") == "Il hésita."


def test_footnote_marks_are_not_read():
    assert fr("Une note[12] ici¹ et là*.") == "Une note ici et là."
    assert fr("Paris[3]. Rome") == "Paris. Rome"
    assert en("word¹² next") == "word next"


def test_a_heading_in_capitals_is_not_spelled_letter_by_letter():
    assert fr("CHAPITRE IV") == "Chapitre quatre"
    assert fr("PARIS EN 1900") == "Paris en 1900"
    # a long line in capitals is not a heading: it is left alone
    shout = "IL CRIA " * 20
    assert b.prepare_text(shout, "fr") == shout.strip()


def test_ellipsis_and_whitespace():
    assert fr("Il a dit...   rien\n") == "Il a dit… rien"
    assert fr("") == ""
    assert fr("   ") == ""


# ---- prepare_text, English ----

def test_english_abbreviations_lose_their_dot():
    assert en("Mr. Smith met Dr. Jones.") == "Mr Smith met Dr Jones."
    assert en("Fruit, e.g. apples, i.e. food, etc.") == "Fruit, for example, apples, that is, food, et cetera."
    assert en("e.g., this") == "for example, this"


def test_english_parts_but_never_the_pronoun_i():
    assert en("Chapter IV") == "Chapter 4"
    assert en("Part X and Act V") == "Part 10 and Act 5"
    assert en("CHAPTER II THE NIGHT") == "Chapter 2 the night"
    assert en("the book I read") == "the book I read"
    # kings keep their numeral in English: "Louis the Fourteenth" is beyond these rules
    assert en("Louis XIV") == "Louis XIV"


def test_french_rules_stay_out_of_other_languages():
    assert en("At 7 h the 2e") == "At 7 h the 2e"
    assert b.prepare_text("M. Dupont", "de") == "M. Dupont"
    # a regional code still counts as French
    assert b.prepare_text("M. Dupont", "fr-CA") == "Monsieur Dupont"


# ---- split_paragraph ----

WORDS = ["le", "chat", "dort", "anticonstitutionnellement", "et", "il", "rêve", "M.", "Dupont", "dit", "oui",
         "bonjour.", "vraiment ?", "non !", "enfin,", "puis;", "—", "«", "»", "J.", "R.", "Tolkien", "etc.", "a"]


def random_paragraph(rng):
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 200)))


def test_split_paragraph_never_exceeds_never_cuts_a_word_and_keeps_all_text():
    rng = random.Random(1)
    for _ in range(400):
        text, limit = random_paragraph(rng), rng.randint(30, 400)
        chunks = b.split_paragraph(text, limit)
        assert all(0 < len(c) <= limit for c in chunks), (text, limit)
        # every word is still there, whole and in order: no passage starts or ends inside a word
        assert " ".join(chunks).split() == text.split(), (text, limit)


def test_split_paragraph_prefers_sentence_ends():
    assert b.split_paragraph("Bonjour. Ça va ? Oui !", 10) == ["Bonjour.", "Ça va ?", "Oui !"]
    # short sentences are packed together up to the limit, so the voice is not cut too often
    assert b.split_paragraph("Un. Deux. Trois.", 350) == ["Un. Deux. Trois."]


def test_split_paragraph_then_commas():
    text = "un, deux, trois, quatre, cinq, six, sept"
    chunks = b.split_paragraph(text, 12)
    assert all(c.endswith(",") for c in chunks[:-1])
    assert " ".join(chunks) == text


def test_split_paragraph_without_punctuation_cuts_on_spaces():
    chunks = b.split_paragraph("mot " * 50, 20)
    assert all(c == "mot mot mot mot mot" for c in chunks) and len(chunks) == 10


def test_split_paragraph_cuts_a_single_over_long_word_and_loses_nothing():
    word = "a" * 25
    chunks = b.split_paragraph(word, 10)
    assert all(len(c) <= 10 for c in chunks)
    assert "".join(chunks) == word


def test_split_paragraph_in_japanese_and_chinese_keeps_all_text_in_short_passages():
    """Kokoro drops what goes past 510 sounds in a passage, about 125 Chinese characters."""
    for sentence in ("吾輩は猫である。名前はまだ無い。「どこで生れたか、とんと見当がつかぬ。」", "很久以前，在一个小村子里住着一位老人！他每天早上都去河边打水。"):
        chunks = b.split_paragraph(sentence * 20)
        assert "".join(chunks) == sentence * 20
        assert all(len(c) <= b.CJK_MAX_CHARS for c in chunks)
        assert all(c[-1] in "。！」" for c in chunks), chunks          # whole sentences
    assert "".join(b.split_paragraph("字" * 250)) == "字" * 250        # no punctuation at all
    french = "Il écrivit 中文 sur la page, " * 8                       # one foreign word changes nothing
    assert b.split_paragraph(french) == [french.strip()]


def test_abbreviations_and_initials_are_not_sentence_ends():
    # cut "M." from "Dupont" and the voice pauses after "Monsieur"
    assert b.split_paragraph("M. Dupont arriva. Il dit bonjour.", 20) == ["M. Dupont arriva.", "Il dit bonjour."]
    assert b.split_paragraph("J. R. R. Tolkien écrivit. Fin.", 25) == ["J. R. R. Tolkien écrivit.", "Fin."]
    assert b.split_paragraph("Voir chap. Deux pour cela. Fin.", 26) == ["Voir chap. Deux pour cela.", "Fin."]


def test_split_paragraph_of_nothing():
    assert b.split_paragraph("", 10) == []
    assert b.split_paragraph("   ", 10) == []


# ---- build_script ----

def test_build_script_reads_the_title_then_the_paragraphs():
    chapter = b.Chapter("CHAPITRE IV.", ["M. Dupont arriva.", "— Oui, dit-il."])
    assert b.build_script(chapter, True) == [("Chapitre quatre.", b.PAUSE_TITLE),
                                            ("Monsieur Dupont arriva.", b.PAUSE_PARAGRAPH),
                                            ("Oui, dit-il.", b.PAUSE_CHAPTER)]
    assert b.build_script(chapter, False)[0] == ("Monsieur Dupont arriva.", b.PAUSE_PARAGRAPH)


def test_build_script_scene_break_is_a_longer_silence_not_words():
    chapter = b.Chapter("Titre", ["Avant.", "* * *", "Après.", "⁂", "Fin."])
    script = b.build_script(chapter, False)
    assert [t for t, _ in script] == ["Avant.", "Après.", "Fin."]
    assert [p for _, p in script] == [b.PAUSE_SCENE, b.PAUSE_SCENE, b.PAUSE_CHAPTER]
    # a scene break at the very start has nothing before it to lengthen, and is not said
    assert b.build_script(b.Chapter("T", ["* * *", "Bonjour."]), False) == [("Bonjour.", b.PAUSE_CHAPTER)]


def test_build_script_short_pause_inside_a_paragraph_long_one_after():
    paragraph = " ".join(f"Phrase numéro {i} assez longue pour remplir." for i in range(30))
    script = b.build_script(b.Chapter("T", [paragraph]), False, max_chars=100)
    assert len(script) > 2
    assert all(p == b.PAUSE_SENTENCE for _, p in script[:-1]) and script[-1][1] == b.PAUSE_CHAPTER
    assert all(len(t) <= 100 for t, _ in script)


def test_build_script_plain_mode_reads_the_text_as_printed():
    chapter = b.Chapter("CHAPITRE IV", ["M. Dupont, au XIXe siècle."])
    assert b.build_script(chapter, True, plain=True) == [("CHAPITRE IV.", b.PAUSE_TITLE),
                                                         ("M. Dupont, au XIXe siècle.", b.PAUSE_CHAPTER)]


def test_build_script_uses_the_book_language():
    chapter = b.Chapter("Chapter II", ["Mr. Smith arrived at 7 h."])
    assert b.build_script(chapter, True, "en") == [("Chapter 2.", b.PAUSE_TITLE),
                                                   ("Mr Smith arrived at 7 h.", b.PAUSE_CHAPTER)]


def test_build_script_never_sends_a_passage_without_words():
    chapter = b.Chapter("Titre", ["…", "— ", "Oui.", "!!!"])
    script = b.build_script(chapter, True)
    assert all(re.search(r"\w", t) for t, _ in script)


def test_script_chars_counts_what_is_read():
    assert b.script_chars([("abc", 1.0), ("de", 0.5)]) == 5
    assert b.script_chars([]) == 0


# ---- small helpers ----

def test_clean_removes_invisible_characters_and_squeezes_spaces():
    assert b._clean("a\u00adb\u200b c\n\n d\ufeff  \t") == "ab c d"
    assert b._clean("   ") == ""


def test_guess_language():
    assert b.guess_language("Le chat est dans la maison et il ne veut pas sortir") == "fr"
    assert b.guess_language("The cat is in the house and it does not want to go out") == "en"
    assert b.guess_language("Der Hund ist nicht in dem Haus und die Katze auch") == "de"
    assert b.guess_language("これは日本語の文章です。ひらがなとカタカナ") == "ja"
    assert b.guess_language("这是中文文本") == "zh"
    # nothing to go on: English, the safest default
    assert b.guess_language("") == "en"
    assert b.guess_language("12345 678") == "en"


def test_is_front_matter():
    assert b.is_front_matter(b.Chapter("Copyright", ["x" * 100]))
    assert b.is_front_matter(b.Chapter("  Table des matières ", ["x"]))
    assert b.is_front_matter(b.Chapter("TABLE OF CONTENTS", []))
    assert b.is_front_matter(b.Chapter("Also by Jane Doe", ["x"]))
    # a long chapter is read whatever its title, and a real chapter is never skipped
    assert not b.is_front_matter(b.Chapter("Copyright", ["x" * 5000]))
    assert not b.is_front_matter(b.Chapter("Chapitre 1", ["x"]))


def test_parse_selection():
    assert b.parse_selection(None, 3) == [1, 2, 3]
    assert b.parse_selection("", 3) == [1, 2, 3]
    assert b.parse_selection("1-3,5", 10) == [1, 2, 3, 5]
    assert b.parse_selection(" 2 , 4 ", 10) == [2, 4]
    assert b.parse_selection("3,1-2,2", 10) == [1, 2, 3]
    # chapters the book does not have are dropped, not an error
    assert b.parse_selection("0,1,99", 10) == [1]
    assert b.parse_selection("8-20", 10) == [8, 9, 10]


def test_parse_selection_bad_input_is_an_error_not_a_silent_choice():
    for spec in ["x", "1-a", "1;2"]:
        with pytest.raises(ValueError):
            b.parse_selection(spec, 10)


def test_safe_name():
    assert b.safe_name("AC/DC: live") == "AC DC live"
    assert b.safe_name('Qu?i* <est> "là" |\\') == "Qu i est là"
    assert b.safe_name("con\x00trol\nline") == "con trol line"
    assert b.safe_name("Les Misérables — Tome I") == "Les Misérables — Tome I"
    assert len(b.safe_name("a" * 200)) == 80
    for empty in ["", "   ", "///", ":::"]:
        assert b.safe_name(empty) == "untitled"


def test_safe_name_never_ends_with_a_space():
    name = b.safe_name("a" * 79 + " suite du titre")
    assert name == name.strip()


def test_chapter_target_and_default_out(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    book = b.Book("Le Rouge / le Noir", "Stendhal", "fr", [])
    assert b.default_out(book) == tmp_path / "Audiobooks" / "Le Rouge le Noir"
    out = tmp_path / "out"
    first = b.chapter_target(out, 1, b.Chapter("Chapitre 1: début"), "m4a")
    assert first == out / "01 - Chapitre 1 début.m4a"
    # two chapters with the same title never overwrite each other, and files sort in reading order
    same = [b.chapter_target(out, n, b.Chapter("Notes"), "m4a") for n in (2, 10, 100)]
    assert len(set(same)) == 3 and [p.name for p in same] == sorted(p.name for p in same)
    assert b.chapter_target(out, 3, b.Chapter(""), "mp3").name == "03 - untitled.mp3"


def test_fmt_seconds_and_duration():
    assert [b.fmt_seconds(x) for x in [0, 0.2, 1.6, 59]] == ["1 s", "1 s", "2 s", "59 s"]
    assert [b.fmt_seconds(x) for x in [60, 90, 3600, 3660]] == ["1 min", "2 min", "1 h 00 min", "1 h 01 min"]
    assert [b.fmt_duration(x) for x in [0, 29, 90, 3570, 3659, 7200, 86400]] == [
        "1 min", "1 min", "2 min", "1 h 00 min", "1 h 01 min", "2 h 00 min", "24 h 00 min"]
