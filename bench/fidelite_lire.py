"""Lit l'extrait plusieurs fois avec Voxtral, comme l'application, et garde l'audio brut de chaque passage.

Un tirage du hasard = une graine. Un seul tirage (197 passages) est trop court pour compter des défauts rares.

    python bench/fidelite_lire.py --travail /tmp/x --graines 1 2 3 --lot auto"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from commun import Sonde, b2a, livre, rediriger_etat

ap = argparse.ArgumentParser()
ap.add_argument("--travail", type=Path, required=True)
ap.add_argument("--graines", type=int, nargs="+", default=[1])
ap.add_argument("--lot", default="auto", help="auto, ou le nombre de passages lus ensemble")
ap.add_argument("--texte", default="complet")
a = ap.parse_args()
rediriger_etat(a.travail / "etat")

import mlx.core as mx  # noqa: E402

args = argparse.Namespace(model="voxtral-4bit", voice=None, speed=1.0, lang_code=None, batch=None if a.lot == "auto" else int(a.lot))
synth = b2a.make_synth(args, "fr")
synth.batch = args.batch
seuls = []                                            # passages que l'application a dû relire seuls
dire_seul = b2a.say_safely


def compter(s, texte):
    seuls.append(texte)
    return dire_seul(s, texte)


b2a.say_safely = compter
for graine in a.graines:
    nom = f"lot{a.lot}-g{graine}"
    if (a.travail / f"{nom}.json").exists():
        continue
    mx.random.seed(graine)
    synth.new_book()
    seuls.clear()
    sonde = Sonde()
    sonde.start()
    t0, passages, sons = time.perf_counter(), [], []
    for c, chapitre in enumerate(livre(a.texte).chapters, 1):
        textes = [t for t, _ in b2a.build_script(chapitre, True, "fr")]
        with b2a.ReadAhead(synth, textes) as voix:
            for i, texte in enumerate(textes):
                avant = len(seuls)
                son = voix.say()
                son = np.zeros(0, np.float32) if son is None else son
                sons.append(son)
                passages.append({"chapitre": c, "i": i, "texte": texte, "audio_s": round(len(son) / synth.sample_rate, 3),
                                 "relu_seul": len(seuls) > avant})
    duree = time.perf_counter() - t0
    np.savez(a.travail / f"{nom}.npz", *sons)
    bilan = {"nom": nom, "lecture_s": round(duree, 1), "audio_s": round(sum(p["audio_s"] for p in passages), 1),
             "lot_retenu": synth.reading_by, **sonde.arreter(), "passages": passages}
    (a.travail / f"{nom}.json").write_text(json.dumps(bilan, ensure_ascii=False, indent=1))
    print({k: v for k, v in bilan.items() if k != "passages"}, "relus seuls :", sum(p["relu_seul"] for p in passages), flush=True)
