"""Relit de nombreuses fois les passages fragiles, par lots de 16 et un par un : la lecture par lots crée-t-elle les défauts ?

    python bench/fidelite_fragiles.py --travail /tmp/x --lot auto      # puis --lot 1

Titres d'un seul mot (« Trois. ») et passages où un mot a été avalé dans fidelite_lire.py, mélangés comme dans un livre."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from commun import b2a, livre, rediriger_etat

ap = argparse.ArgumentParser()
ap.add_argument("--travail", type=Path, required=True)
ap.add_argument("--lot", default="auto")
ap.add_argument("--titres", type=int, default=16, help="lectures de chaque titre, « Un. » à « Vingt. »")
ap.add_argument("--autres", type=int, default=32, help="lectures de chaque passage fragile")
a = ap.parse_args()
rediriger_etat(a.travail / "etat")
script = [t for c in livre("complet").chapters for t, _ in b2a.build_script(c, True, "fr")]
textes = [b2a.fr_number(n).capitalize() + "." for n in range(1, 21) for _ in range(a.titres)]
textes += [script[k] for k in (66, 163) for _ in range(a.autres)]
random.Random(1).shuffle(textes)

import mlx.core as mx  # noqa: E402

synth = b2a.make_synth(argparse.Namespace(model="voxtral-4bit", voice=None, speed=1.0, lang_code=None,
                                          batch=None if a.lot == "auto" else int(a.lot)), "fr")
mx.random.seed(7)
t0, sons = time.perf_counter(), []
with b2a.ReadAhead(synth, textes) as voix:
    for _ in textes:
        son = voix.say()
        sons.append(np.zeros(0, np.float32) if son is None else son)
nom = f"fragiles-lot{a.lot}"
np.savez(a.travail / f"{nom}.npz", *sons)
passages = [{"texte": t, "audio_s": round(len(s) / 24000, 3)} for t, s in zip(textes, sons)]
(a.travail / f"{nom}.json").write_text(json.dumps({"passages": passages}, ensure_ascii=False, indent=1))
titres = sorted((p["audio_s"], p["texte"]) for p in passages if len(p["texte"]) < 15)
print(nom, f"{time.perf_counter() - t0:.0f} s, {len(titres)} titres, médiane {np.median([s for s, _ in titres]):.2f} s, les plus longs", titres[-12:], flush=True)
