"""Textes très courts qui se disent longuement (dates, sigles, interjections), avec d'autres voix : la règle « trop long »
ne doit pas les signaler.  python bench/fidelite_pieges.py --travail /tmp/x"""
import argparse
import json
from pathlib import Path

import numpy as np

from commun import b2a, rediriger_etat

ap = argparse.ArgumentParser()
ap.add_argument("--travail", type=Path, required=True)
ap.add_argument("--fois", type=int, default=6)
a = ap.parse_args()
rediriger_etat(a.travail / "etat")
FR = ["1793.", "1984.", "En 1872.", "1er janvier 1900.", "2 decembre 1851.", "XIX.", "SNCF.", "La C.G.T.", "O.N.U.", "W.C.", "Ah!", "Oh! oh! oh!",
      "Hum…", "Non…", "—Euh… oui.", "Ha! ha! ha! ha!", "Brrr!", "Chut!", "—Hein?", "—Moi?", "Eh bien?", "100 000 F.", "25 %.", "14 h 30.",
      "3,14.", "Fin.", "Prologue.", "Épilogue.", "I. II. III.", "A, B, C, D."]
EN = ["1793.", "In 1984.", "One.", "Seven.", "Eleven.", "USA.", "F.B.I.", "Oh!", "Ha! ha! ha!", "Hmm…", "No…", "Prologue.", "4 July 1776.", "$25.", "Well?"]
import mlx.core as mx  # noqa: E402

args = argparse.Namespace(model="voxtral-4bit", voice=None, speed=1.0, lang_code=None, batch=None)
synth, tout = b2a.make_synth(args, "fr"), []
for voix, langue, base in (("fr_female", "fr", FR), ("fr_male", "fr", FR), ("casual_female", "en", EN), ("neutral_male", "en", EN)):
    synth.set_voice(voix, langue)
    mx.random.seed(3)
    dits = [b2a.prepare_text(t, langue) for t in base for _ in range(a.fois)]
    with b2a.ReadAhead(synth, dits) as v:
        for t in dits:
            son = v.say()
            tout.append({"voix": voix, "texte": t, "audio_s": round(len(son) / 24000, 2)})
            tout[-1]["son"] = son
np.savez(a.travail / "pieges.npz", *[p.pop("son") for p in tout])
(a.travail / "pieges.json").write_text(json.dumps({"passages": tout}, ensure_ascii=False, indent=1))
groupes: dict = {}
for p in tout:
    groupes.setdefault((p["voix"], p["texte"]), []).append(p["audio_s"])
for (v, t), l in groupes.items():
    n = len(t) + 7 * sum(c.isdigit() for c in t)
    print(f"{v:14} {t:42} plafond {0.9 + n / 10:.1f}  {sorted(l)}" + ("   <<<" if max(l) > 0.9 + n / 10 else ""))
