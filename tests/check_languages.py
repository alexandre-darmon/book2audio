"""Turn a sentence into sounds in each language of Kokoro, with the libraries really installed (see mac.yml).

    uv run --no-project --python 3.12 --with-requirements book2audio.py python tests/check_languages.py

No voice model is needed. Japanese installs its dictionary in a temporary folder."""
import sys
import tempfile
import traceback
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import book2audio as b  # noqa: E402


# The same calls as mlx_audio/tts/models/kokoro/pipeline.py
def english(british):
    from misaki import en, espeak
    return en.G2P(trf=False, british=british, fallback=espeak.EspeakFallback(british=british), unk="")


def espeak(language):
    from misaki import espeak
    return espeak.EspeakG2P(language=language)


def japanese():
    b.japanese_reader()
    from misaki import ja
    return ja.JAG2P()


def chinese():
    from misaki import zh
    return zh.ZHG2P()


# language: (what turns text into sounds, a sentence, sounds that must be in the result)
CHECKS = {
    "en": (lambda: english(False), "The cat sleeps near the window.", "kˈæt"),
    "en-gb": (lambda: english(True), "The cat sleeps near the window.", "kˈat"),
    "fr": (lambda: espeak("fr-fr"), "Le chat dort près de la fenêtre.", "ʃˈa"),
    "es": (lambda: espeak("es"), "El gato duerme cerca de la ventana.", "ˈato"),
    "it": (lambda: espeak("it"), "Il gatto dorme vicino alla finestra.", "ɡˈat"),
    "pt": (lambda: espeak("pt-br"), "O gato dorme perto da janela.", "ɡˈatʊ"),
    "hi": (lambda: espeak("hi"), "बिल्ली सो रही है।", "bˈɪlli"),
    "ja": (japanese, "猫が窓のそばで寝ています。", "neko"),
    "zh": (chinese, "猫在窗边睡觉。", "mau"),
}


def main() -> int:
    print(", ".join(f"{name} {version(name)}" for name in ("mlx-audio", "misaki", "spacy", "torch")))
    failed = [language for language in b.KOKORO if language not in CHECKS]
    with tempfile.TemporaryDirectory() as tmp:
        b.JAPANESE_DIR = Path(tmp)
        for language, (make, sentence, expected) in CHECKS.items():
            try:
                sounds = make()(sentence)
                sounds = sounds[0] if isinstance(sounds, tuple) else sounds
                ok = expected in sounds
                print(f"{'ok  ' if ok else 'FAIL'} {language}: {sentence} -> {sounds}" + ("" if ok else f" (no {expected})"))
            except (Exception, SystemExit):
                ok = False
                print(f"FAIL {language}:")
                traceback.print_exc(file=sys.stdout)
            if not ok:
                failed.append(language)
    print(f"Not read: {', '.join(failed)}" if failed else "Every language is read.")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
