"""Quand un titre est à relire : une relecture, la plus courte de trois, ou celle de durée médiane ?

    python bench/fidelite_relectures.py --travail /tmp/x

Lit chaque titre seul, comme le fait une relecture, puis compare les trois choix sur des groupes de trois lectures."""
import argparse
import json
import random
from pathlib import Path

import numpy as np

from commun import b2a, rediriger_etat

ap = argparse.ArgumentParser()
ap.add_argument("--travail", type=Path, required=True)
ap.add_argument("--fois", type=int, default=30)
ap.add_argument("--titres", type=int, nargs="+", default=[1, 3, 4, 7, 8, 11, 14, 18])
a = ap.parse_args()
rediriger_etat(a.travail / "etat")
import mlx.core as mx  # noqa: E402

synth = b2a.make_synth(argparse.Namespace(model="voxtral-4bit", voice=None, speed=1.0, lang_code=None, batch=1), "fr")
mx.random.seed(21)
textes = [b2a.fr_number(n).capitalize() + "." for n in a.titres for _ in range(a.fois)]
sons = [synth.say(t) for t in textes]
np.savez(a.travail / "relectures.npz", *sons)
(a.travail / "relectures.json").write_text(json.dumps({"passages": [
    {"texte": t, "audio_s": round(len(s) / 24000, 3)} for t, s in zip(textes, sons)]}, ensure_ascii=False, indent=1))
hasard, trop = random.Random(1), {"une seule": 0, "la plus courte de 3": 0, "la médiane de 3": 0}
court = dict(trop)
for t in dict.fromkeys(textes):
    d = [len(s) / 24000 for s, u in zip(sons, textes) if u == t]
    normal = float(np.median(d))
    print(f"{t:10} médiane {normal:.2f}  {[round(x, 2) for x in sorted(d)]}")
    for _ in range(2000):
        trois = sorted(hasard.sample(d, 3))
        for nom, x in (("une seule", hasard.choice(trois)), ("la plus courte de 3", trois[0]), ("la médiane de 3", trois[1])):
            trop[nom] += x > 1.5 * normal
            court[nom] += x < 0.8 * normal
total = 2000 * len(set(textes))
for nom in trop:
    print(f"{nom:20} trop longue {100 * trop[nom] / total:.2f} %   trop courte {100 * court[nom] / total:.2f} %")
