"""Lit l'extrait avec run_book, tel quel, et relève temps, vitesse, mémoire et étapes.

    /usr/bin/time -l python bench/reference.py --modele voxtral-4bit --nom ref-voxtral-4bit --travail /tmp/x
"""
import argparse
import os
import shutil
import time
from pathlib import Path

import numpy as np

from commun import Sonde, b2a, graine, livre, lufs, noter, rediriger_etat

ap = argparse.ArgumentParser()
ap.add_argument("--modele", required=True)
ap.add_argument("--texte", default="complet")
ap.add_argument("--nom", required=True)
ap.add_argument("--travail", type=Path, required=True)
ap.add_argument("--sequentiel", action="store_true", help="encode chaque chapitre avant de lire le suivant (avant la PR 8)")
ap.add_argument("--max-chars", type=int, default=b2a.MAX_CHARS)
ap.add_argument("--cache-mo", type=int, help="plafonne la mémoire que MLX garde en réserve")
ap.add_argument("--lot", default="1", help="passages lus ensemble par book2audio.py : 1 (comme avant), 2 à 16, ou auto")
a = ap.parse_args()
if a.cache_mo is not None:
    import mlx.core as _mx
    _mx.set_cache_limit(a.cache_mo * 2**20)

sortie = a.travail / a.nom
shutil.rmtree(sortie, ignore_errors=True)
rediriger_etat(a.travail / "etat")

if a.sequentiel:
    import concurrent.futures as cf

    vrai = cf.ThreadPoolExecutor

    class Immediat:
        def __init__(self, *_, **__): pass
        def shutdown(self, wait=True): pass
        def submit(self, f, *args):
            futur = cf.Future()
            with b2a.TIMINGS.time("wait"):           # la voix attend tout l'encodage
                try:
                    futur.set_result(f(*args))
                except BaseException as e:
                    futur.set_exception(e)
            return futur

    cf.ThreadPoolExecutor = lambda *x, **k: Immediat() if k.get("thread_name_prefix") == "encode" else vrai(*x, **k)

if a.max_chars != b2a.MAX_CHARS:
    construire = b2a.build_script
    b2a.build_script = lambda c, t, l="fr", p=False, max_chars=0: construire(c, t, l, p, a.max_chars)

passages, morceaux = [], []
creer = b2a.make_synth


def make_synth(args, langue):
    synth = creer(args, langue)
    dire = synth.say

    def say(texte):
        if isinstance(synth, b2a.Synth):
            import mlx.core as mx
            mx.random.seed(graine(texte))
        t0 = time.perf_counter()
        audio = dire(texte)
        passages.append({"n": len(texte), "calcul": round(time.perf_counter() - t0, 3),
                         "audio": round(len(audio) / synth.sample_rate, 3), "texte": texte})
        morceaux.append(audio)
        return audio

    if a.lot == "1":
        synth.say = say
    else:
        import mlx.core as mx
        mx.random.seed(1)
        if a.cache_mo is not None:
            mx.set_cache_limit(a.cache_mo * 2**20)
    return synth


if a.lot != "1":                                     # les passages arrivent par groupes : seule leur durée a un sens ici
    rendre = b2a.ReadAhead.say

    def rendu(self):
        texte, t0 = self.texts[self.at], time.perf_counter()
        audio = rendre(self)
        passages.append({"n": len(texte), "calcul": round(time.perf_counter() - t0, 3),
                         "audio": round(len(audio) / self.synth.sample_rate, 3), "texte": texte})
        morceaux.append(audio)
        return audio

    b2a.ReadAhead.say = rendu


b2a.make_synth = make_synth
args = argparse.Namespace(format="m4a", no_titles=False, plain=False, model=a.modele, voice=None, speed=1.0, lang_code=None,
                          no_m4b=False, iphone=False, batch=None if a.lot == "auto" else int(a.lot))
livre_ = livre(a.texte)
journal = []
b2a.REPORT.log = lambda m: (print(m), journal.append(m))
charge = os.getloadavg()[0]
sonde = Sonde()
sonde.start()
t0 = time.time()
b2a.run_book(livre_, list(range(1, len(livre_.chapters) + 1)), "fr", args, sortie)
total = time.time() - t0
conso = sonde.arreter()
for s in b2a._synth_cache.values():
    if hasattr(s, "close"):
        s.close()
etapes = {k: round(v, 2) for k, v in b2a.TIMINGS.seconds.items()}
m4b = next(sortie.glob("*.m4b"))
son = lufs(m4b)
np.savez(sortie / "morceaux.npz", *morceaux)
try:
    import mlx.core as mx
    conso["mlx_pic_go"] = round(mx.get_peak_memory() / 2**30, 2)
except ImportError:
    pass
noter(a.nom, {"charge_avant": round(charge, 1), "modele": a.modele, "texte": a.texte, "max_chars": a.max_chars, "cache_mo": a.cache_mo,
              "lot": a.lot, "lot_retenu": max((getattr(s, "reading_by", 1) for s in b2a._synth_cache.values()), default=1),
              "journal": [m for m in journal if "at a time" in m], "encodage": "sequentiel" if a.sequentiel else "parallele",
              "caracteres": sum(p["n"] for p in passages), "nb_passages": len(passages), "sautes": len(b2a.SKIPPED),
              "total_s": round(total, 1), "lecture_s": round(total - etapes.get("load", 0), 1),
              "vitesse": round(son["duree_s"] / (total - etapes.get("load", 0)), 2),
              "etapes": etapes, **son, **conso, "passages": passages})
