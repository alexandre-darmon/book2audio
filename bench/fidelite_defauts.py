"""Fabrique des passages au défaut connu (un mot retiré, un mot répété, la fin coupée) pour savoir ce que voient les contrôles.

    <env whisper>/bin/python bench/fidelite_defauts.py --travail /tmp/x --source lotauto-g1

Écrit defaut-saut, defaut-repetition et defaut-fin, au même format que fidelite_lire.py."""
import argparse
import json
import random
import re
from pathlib import Path

import mlx_whisper
import numpy as np
from scipy.signal import resample_poly

ap = argparse.ArgumentParser()
ap.add_argument("--travail", type=Path, required=True)
ap.add_argument("--source", required=True)
ap.add_argument("--nombre", type=int, default=60)
a = ap.parse_args()
RATE, hasard = 24000, random.Random(1)
passages = json.loads((a.travail / f"{a.source}.json").read_text())["passages"]
z = np.load(a.travail / f"{a.source}.npz")
longs = [k for k, p in enumerate(passages) if len(p["texte"]) >= 60]
faits = {"saut": [], "repetition": [], "fin": []}
for k in sorted(hasard.sample(longs, min(a.nombre, len(longs)))):
    x = z[z.files[k]]
    r = mlx_whisper.transcribe(resample_poly(x, 2, 3).astype(np.float32), path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
                               language="fr", word_timestamps=True, condition_on_previous_text=False)
    mots = [m for s in r["segments"] for m in s["words"]]
    milieu = [m for m in mots[1:-1] if len(re.findall(r"\w", m["word"])) >= 4 and 0.15 < m["end"] - m["start"] < 1.2]
    if not milieu:
        continue
    m = hasard.choice(milieu)
    d, f = int(m["start"] * RATE), int(m["end"] * RATE)
    for genre, son, mot in (("saut", np.concatenate([x[:d], x[f:]]), m), ("repetition", np.concatenate([x[:f], x[d:]]), m),
                            ("fin", x[:int(mots[-1]["start"] * RATE)], mots[-1])):
        faits[genre].append((k, son, mot["word"].strip()))
for genre, l in faits.items():
    np.savez(a.travail / f"defaut-{genre}.npz", *[son for _, son, _ in l])
    (a.travail / f"defaut-{genre}.json").write_text(json.dumps({"passages": [
        {**passages[k], "source": k, "mot": mot, "audio_s": round(len(son) / RATE, 3)} for k, son, mot in l]}, ensure_ascii=False, indent=1))
    print(genre, len(l))
