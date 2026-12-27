"""Compare la transcription au texte envoyé à la voix : mots manquants, répétés, ajoutés.

    python bench/fidelite_comparer.py --travail /tmp/x lotauto-g1 ...

Les différences d'orthographe qui se prononcent (presque) pareil sont écartées ; le reste est à écouter ou relire."""
from __future__ import annotations

import argparse
import difflib
import json
import re
import unicodedata
from pathlib import Path

from commun import b2a


def mots(texte: str) -> list[str]:
    texte = re.sub(r"\besq\b\.?", "esquire", b2a.prepare_text(texte, "fr"), flags=re.I)      # « M. », « 11h30 », « etc. » en toutes lettres
    texte = texte.lower().replace("œ", "oe").replace("æ", "ae").replace("’", "'")
    texte = re.sub(r"(\d)[\s\u202f\u00a0](?=\d{3}\b)", r"\1", texte)
    texte = re.sub(r"\d+", lambda m: " " + b2a.fr_number(int(m.group())) + " ", texte)
    texte = "".join(c for c in unicodedata.normalize("NFD", texte) if not unicodedata.combining(c))
    texte = re.sub(r"\bheures? trente\b", "heures et demie", " ".join(re.findall(r"[a-z]+", texte)))
    return texte.split()


def son(m: str) -> str:
    """Une orthographe grossière du son : « quant »/« quand », « et »/« est », « Fogg »/« Fog » se confondent."""
    for motif, par in ((r"eaux?|aux?", "o"), (r"ph", "f"), (r"qu|q|ck|k", "c"), (r"c(?=[eiy])", "s"), (r"ge(?=[ao])", "j"), (r"g(?=[eiy])", "j"),
                       (r"(ai|ei|e)(s|t|nt|z|r|x)?$", "e"), (r"ai|ei", "e"), (r"[ae][nm](?![aeiouy])", "an"),
                       (r"y", "i"), (r"h", ""), (r"(.)\1+", r"\1"), (r"(?<=.)[sxtdpz]$", ""), (r"(?<=..)e$", "")):
        m = re.sub(motif, par, m)
    return m


def ecarts(attendu: str, entendu: str) -> list[dict]:
    a, b = mots(attendu), mots(entendu)
    sa, sb = [son(m) for m in a], [son(m) for m in b]
    trouves = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, sa, sb, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        x, y = "".join(sa[i1:i2]), "".join(sb[j1:j2])
        pareil = difflib.SequenceMatcher(None, x, y, autojunk=False).ratio() if x and y else 0.0
        if x == y or pareil >= 0.6:                    # le même son découpé ou écrit autrement
            continue
        genre = "manquant" if not y else "ajouté" if not x else "remplacé"
        if genre == "ajouté" and (sb[j1:j2] == sb[max(0, j1 - (j2 - j1)):j1] or sb[j1:j2] == sb[j2:j2 + j2 - j1]):
            genre = "répété"
        trouves.append({"genre": genre, "attendu": " ".join(a[i1:i2]), "entendu": " ".join(b[j1:j2]),
                        "autour": " ".join(a[max(0, i1 - 4):i1]) + " [" + " ".join(a[i1:i2]) + "] " + " ".join(a[i2:i2 + 4]),
                        "position": round(i1 / max(1, len(a)), 2)})
    return trouves


def confirmes(attendu: str, transcriptions: list[str]) -> list[dict]:
    """Les écarts vus au même endroit par toutes les transcriptions."""
    listes = [ecarts(attendu, t) for t in transcriptions]
    return [e for e in listes[0] if all(any(abs(e["position"] - f["position"]) <= 0.03 for f in l) for l in listes[1:])]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--travail", type=Path, required=True)
    ap.add_argument("noms", nargs="+")
    a = ap.parse_args()
    tout, total = [], 0
    for nom in a.noms:
        lus = json.loads((a.travail / f"{nom}.json").read_text())["passages"]
        dits = json.loads((a.travail / f"{nom}.whisper.json").read_text())["passages"]
        total += len(lus)
        for k, (p, w) in enumerate(zip(lus, dits)):
            for e in confirmes(p["texte"], w):
                tout.append({"tirage": nom, "k": k, **e, "entendus": w, "audio_s": p["audio_s"]})
    groupes: dict = {}
    for e in tout:
        groupes.setdefault((e["k"], e["genre"], e["attendu"]), []).append(e)
    print(f"{total} passages, {len({(e['tirage'], e['k']) for e in tout})} avec un écart, {len(groupes)} écarts différents")
    for (k, genre, attendu), l in sorted(groupes.items()):
        print(f"{k:3} {genre:9} x{len(l):<2} {l[0]['autour'][:90]!r} -> {sorted({e['entendu'] for e in l})[:6]} "
              f"{','.join(e['tirage'].split('-g')[-1] for e in l)}")
    (a.travail / "ecarts.json").write_text(json.dumps(tout, ensure_ascii=False, indent=1))
