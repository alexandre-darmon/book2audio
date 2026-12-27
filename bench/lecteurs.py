"""Hypothèse C : plusieurs lecteurs (WorkerSynth) en parallèle, chacun dans son processus.

Les passages sont distribués dans l'ordre, lus en avance, et rendus dans l'ordre du livre : render_chapter
les demande un par un comme aujourd'hui, donc l'ordre et la reprise ne changent pas (voir --reprise).

    python bench/lecteurs.py --modele pocket --lecteurs 3 --texte chapitre2 --nom C-pocket-3 --travail /tmp/x
"""
import argparse
import os
import queue
import statistics
import subprocess
import sys
import time
from concurrent.futures import Future
from pathlib import Path
from threading import Thread

import numpy as np

from commun import Sonde, b2a, livre, lufs, noter, rediriger_etat

# Un petit travail toutes les 100 ms, comme une application au premier plan : s'il ralentit, la machine se sent chargée.
TEMOIN = r"""
import sys, time
def travail():
    t = time.perf_counter(); s = 0
    for i in range(60000): s += i * i
    return time.perf_counter() - t
while True:
    prevu = time.perf_counter() + 0.1
    time.sleep(0.1)
    retard = time.perf_counter() - prevu
    print(f"{1000 * (retard + travail()):.2f}", flush=True)
"""


def ressenti(secondes: float | None = None):
    p = subprocess.Popen([sys.executable, "-c", TEMOIN], stdout=subprocess.PIPE, text=True)

    def finir() -> dict:
        p.terminate()
        v = sorted(float(x) for x in p.communicate()[0].split())
        return {"temoin_median_ms": round(statistics.median(v), 1), "temoin_p95_ms": round(v[int(0.95 * (len(v) - 1))], 1)}

    if secondes:
        time.sleep(secondes)
        return finir()
    return finir


class Lecteurs:
    """Se comporte comme un seul lecteur : say() rend le prochain passage, déjà lu ou presque."""

    def __init__(self, synths, textes: list[str], avance: int = 2):
        self.synths, self.key, self.sample_rate = synths, synths[0].key, synths[0].sample_rate
        self.textes, self.donnes, self.pris = textes, 0, 0
        self.futurs = {i: Future() for i in range(len(textes))}
        self.travail: queue.Queue = queue.Queue()
        self.fenetre = avance * len(synths)           # borne la mémoire et ce qui est perdu à une interruption
        for s in synths:
            Thread(target=self._lire, args=(s,), daemon=True).start()
        self._avancer()

    def _avancer(self) -> None:
        while self.donnes < min(len(self.textes), self.pris + self.fenetre):
            self.travail.put(self.donnes)
            self.donnes += 1

    def _lire(self, synth) -> None:
        while (i := self.travail.get()) is not None:
            try:
                self.futurs[i].set_result(synth.say(self.textes[i]))
            except Exception as e:
                self.futurs[i].set_exception(e)

    def say(self, texte: str):
        i = self.pris
        assert texte == self.textes[i]
        audio = self.futurs.pop(i).result()
        self.pris += 1
        self._avancer()
        return audio

    def close(self) -> None:
        for _ in self.synths:
            self.travail.put(None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele", default="pocket")
    ap.add_argument("--lecteurs", type=int, required=True)
    ap.add_argument("--texte", default="chapitre2")
    ap.add_argument("--passages", type=int, help="seulement les N premiers passages")
    ap.add_argument("--nom", required=True)
    ap.add_argument("--travail", type=Path, required=True)
    ap.add_argument("--reprise", action="store_true", help="coupe au milieu, reprend, et compare octet par octet")
    a = ap.parse_args()
    rediriger_etat(a.travail / "etat")
    script = [x for c in livre(a.texte).chapters for x in b2a.build_script(c, True, "fr")][: a.passages]
    textes = [t for t, _ in script]
    repos = ressenti(5)
    t0 = time.perf_counter()
    synths = [b2a.worker_synth(a.modele, "fr", None) for _ in range(a.lecteurs)]
    charge_s = time.perf_counter() - t0
    for s in synths:
        s.say("Bonjour.")                              # mise en route, hors mesure
    sortie = a.travail / a.nom
    sortie.mkdir(parents=True, exist_ok=True)
    pcm, cible = sortie / ".tmp.pcm", sortie / f"{a.nom}.m4a"
    charge = os.getloadavg()[0]
    sonde, temoin = Sonde(), ressenti()
    sonde.start()
    lecteurs = Lecteurs(synths, textes)
    audios = []
    dire = lecteurs.say
    lecteurs.say = lambda t: audios.append(dire(t)) or audios[-1]
    t0 = time.perf_counter()
    b2a.render_chapter(lecteurs, script, pcm, resume=False)
    calcul = time.perf_counter() - t0
    conso, charge_ressentie = sonde.arreter(), temoin()
    plus = {}
    if a.reprise:
        entier = pcm.read_bytes()
        coupe = len(textes) // 2

        class Coupe(Exception):
            pass

        un = Lecteurs(synths, textes)
        dire1 = un.say

        def jusqu_a(t):
            if un.pris == coupe:
                raise KeyboardInterrupt
            return dire1(t)

        un.say = jusqu_a
        try:
            b2a.render_chapter(un, script, pcm, resume=False)
        except KeyboardInterrupt:
            pass
        un.close()
        time.sleep(1)
        while any(not f.done() for i, f in un.futurs.items() if i < un.donnes):
            time.sleep(0.5)                            # les passages lus en avance finissent avant que les lecteurs resservent
        fait = b2a.json.loads(pcm.with_suffix(".json").read_text())["done"]
        b2a.render_chapter(Lecteurs(synths, textes[fait:]), script, pcm)
        repris = pcm.read_bytes()
        n = min(len(entier), len(repris)) // 2 * 2
        ecart = np.abs(np.frombuffer(entier[:n], "<i2").astype(int) - np.frombuffer(repris[:n], "<i2").astype(int))
        plus = {"reprise_au_passage": fait + 1, "reprise_meme_longueur": len(entier) == len(repris),
                "reprise_identique": entier == repris, "reprise_ecart_max_sur_32768": int(ecart.max())}
    b2a.encode(pcm, lecteurs.sample_rate, cible, {"title": a.nom})
    for s in synths:
        s.close()
    np.savez(sortie / "morceaux.npz", *audios)
    son = lufs(cible)
    parole = sum(map(len, audios)) / lecteurs.sample_rate
    noter(a.nom, {"charge_avant": round(charge, 1), "modele": a.modele, "texte": a.texte, "lecteurs": a.lecteurs,
                  "nb_passages": len(textes), "caracteres": sum(map(len, textes)), "chargement_s": round(charge_s, 1),
                  "lecture_s": round(calcul, 1), "parole_s": round(parole, 1), "vitesse_parole": round(parole / calcul, 2),
                  **son, **conso, "repos": repos, **charge_ressentie, **plus})


if __name__ == "__main__":
    main()
