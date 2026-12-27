"""Contrôles automatiques de qualité : durée, débit, silences et fins de passage, face à une référence.

    python bench/analyse.py <morceaux.npz référence> <morceaux.npz variante>      # mêmes passages
    python bench/analyse.py --debit <resultats/x.json>...                         # passages différents"""
import json
import sys

import numpy as np

RATE = 24000


def charger(f):
    z = np.load(f)
    return [z[k] for k in z.files]


def traits(x) -> dict:
    """Ce qui trahit un accident : longue pause interne, fin coupée net, écrêtage."""
    n = len(x) // 480
    if not n:
        return {"vide": True}
    e = np.sqrt(np.mean(x[: n * 480].reshape(n, 480).astype(float) ** 2, axis=1))
    parle = e > 0.05 * np.percentile(e, 90)
    idx = np.flatnonzero(parle)
    dedans = parle[idx[0]: idx[-1] + 1] if len(idx) else parle
    plus_long = max((len(s) for s in "".join("1" if p else "0" for p in dedans).split("1")), default=0)
    fin = float(np.sqrt(np.mean(x[-480:].astype(float) ** 2)) / max(np.percentile(e, 90), 1e-9))
    return {"pause_max_s": plus_long * 0.02, "fin_relative": fin, "rms_db": 20 * np.log10(np.sqrt(np.mean(e[parle] ** 2)))}


def comparer(ref, var) -> dict:
    a, b = charger(ref), charger(var)
    b, a = b[: len(a)], a[: len(b)]
    identiques = sum(len(x) == len(y) and np.array_equal(x, y) for x, y in zip(a, b))
    proches = sum(len(x) == len(y) and float(np.sqrt(np.mean((x - y) ** 2))) < 0.1 * float(np.sqrt(np.mean(x ** 2)))
                  for x, y in zip(a, b))
    ecarts = [len(y) / len(x) - 1 for x, y in zip(a, b)]
    ta, tb = [traits(x) for x in a], [traits(y) for y in b]
    return {"passages": len(a), "identiques_au_bit": identiques, "quasi_identiques": proches,
            "duree_totale_pct": round(100 * (sum(map(len, b)) / sum(map(len, a)) - 1), 2),
            "ecart_duree_max_pct": round(100 * max(map(abs, ecarts)), 1),
            "niveau_moyen_db": round(float(np.mean([y["rms_db"] - x["rms_db"] for x, y in zip(ta, tb)])), 2),
            "pause_max_s": [round(max(t["pause_max_s"] for t in l), 2) for l in (ta, tb)],
            "fins_abruptes": [sum(t["fin_relative"] > 0.3 for t in l) for l in (ta, tb)]}


if __name__ == "__main__":
    if sys.argv[1] == "--debit":
        for f in sys.argv[2:]:
            r = json.load(open(f))
            d = np.array([p["n"] / p["audio"] for p in r["passages"] if p["n"] >= 60 and p["audio"]])
            print(r["nom"], "car./s médian", round(float(np.median(d)), 1), "min", round(d.min(), 1), "max", round(d.max(), 1),
                  "écart-type", round(d.std(), 2), "suspects", [p["texte"][:60] for p in r["passages"]
                  if p["n"] >= 60 and abs(p["n"] / p["audio"] / np.median(d) - 1) > 0.35])
    else:
        print(json.dumps(comparer(sys.argv[1], sys.argv[2]), ensure_ascii=False))
