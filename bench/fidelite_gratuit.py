"""Les contrôles gratuits, sur l'audio seul : débit, silence trop long, son coupé net à la fin.

    python bench/fidelite_gratuit.py --travail /tmp/x lotauto-g1 ... [--vrais vrais.json]

vrais.json : [["lotauto-g3", 41], ...], les passages dont le défaut a été confirmé."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from analyse import traits

ap = argparse.ArgumentParser()
ap.add_argument("--travail", type=Path, required=True)
ap.add_argument("--vrais", type=Path)
ap.add_argument("noms", nargs="+")
a = ap.parse_args()
vrais = {tuple(v) for v in json.loads(a.vrais.read_text())} if a.vrais else set()
lignes, t_calcul = [], 0.0
for nom in a.noms:
    z = np.load(a.travail / f"{nom}.npz")
    for k, (p, f) in enumerate(zip(json.loads((a.travail / f"{nom}.json").read_text())["passages"], z.files)):
        x = z[f]
        t0 = time.perf_counter()
        t = traits(x)
        t_calcul += time.perf_counter() - t0
        n = len(p["texte"])
        lignes.append({"id": (nom, k), "n": n, "debit": n / max(p["audio_s"], 0.01), "pause": t.get("pause_max_s", 0),
                       "fin": t.get("fin_relative", 0), "vide": "vide" in t, "texte": p["texte"][:60]})
longs = [r for r in lignes if r["n"] >= 60]
d = np.array([r["debit"] for r in longs])
med = float(np.median(d))
print(f"{len(lignes)} passages, {len(longs)} de 60 caractères ou plus ; calcul {1000 * t_calcul / len(lignes):.2f} ms par passage")
print(f"débit : médiane {med:.1f}, écart-type {d.std():.2f}, min {d.min():.1f}, max {d.max():.1f}")
print("pause la plus longue (s), centiles 50/95/99/100 :", np.round(np.percentile([r["pause"] for r in lignes], [50, 95, 99, 100]), 2))
print("énergie de fin, centiles 50/95/99/100 :", np.round(np.percentile([r["fin"] for r in lignes], [50, 95, 99, 100]), 3))
regles = {f"débit à ±{int(100 * s)} % (60 car. et +)": lambda r, s=s: r["n"] >= 60 and abs(r["debit"] / med - 1) > s for s in (0.15, 0.2, 0.25, 0.35)}
regles |= {f"silence de plus de {s} s": lambda r, s=s: r["pause"] > s for s in (0.8, 1.0, 1.5)}
regles |= {f"fin au-dessus de {s}": lambda r, s=s: r["fin"] > s for s in (0.1, 0.2, 0.3)}
regles["aucun son"] = lambda r: r["vide"]
for nom, regle in regles.items():
    pris = [r for r in lignes if regle(r)]
    bons = sum(r["id"] in vrais for r in pris)
    print(f"{nom:32} signalés {len(pris):4} ({100 * len(pris) / len(lignes):.1f} %)" + (f", vrais défauts {bons}/{len(vrais)}, fausses alertes {len(pris) - bons}" if vrais else ""))
    for r in pris[:6]:
        print(f"      {r['id'][0]}:{r['id'][1]} débit {r['debit']:.1f} pause {r['pause']:.2f} fin {r['fin']:.2f} {r['texte']}")
