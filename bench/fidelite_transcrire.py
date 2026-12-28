"""Transcrit chaque passage gardé par fidelite_lire.py avec Whisper, dans un environnement à part.

    <env whisper>/bin/python bench/fidelite_transcrire.py --travail /tmp/x lotauto-g1 lotauto-g2

Les passages (30 s au plus) sont décodés par lots, sans texte précédent : une erreur ne se propage pas."""
import argparse
import json
import re
import resource
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_whisper import audio as wa
from mlx_whisper.decoding import DecodingOptions, decode
from mlx_whisper.load_models import load_model
from scipy.signal import resample_poly

from fidelite_comparer import ecarts

ap = argparse.ArgumentParser()
ap.add_argument("--travail", type=Path, required=True)
ap.add_argument("--modele", default="mlx-community/whisper-large-v3-turbo")
ap.add_argument("--lot", type=int, default=16)
ap.add_argument("noms", nargs="+")
a = ap.parse_args()
t0 = time.perf_counter()
modele = load_model(a.modele, dtype=mx.float16)
print(f"chargement {time.perf_counter() - t0:.1f} s")


AMORCE = "Le 3 mai 1850, à 10 h 25, M. Durand sortit. « Où va-t-il ? » demanda-t-elle."


def transcrire(sons: list, silence: float, amorce: str | None = AMORCE, horodate: bool = False) -> list[str]:
    """Sans silence devant, Whisper saute souvent les premiers mots ; sans amorce ponctuée, il oublie des nombres."""
    sortie = [""] * len(sons)
    ordre = sorted(range(len(sons)), key=lambda i: len(sons[i]))              # des lots de longueurs proches
    for d in range(0, len(ordre), a.lot):
        mels = []
        for i in ordre[d:d + a.lot]:
            x = np.concatenate([np.zeros(int(silence * wa.SAMPLE_RATE), np.float32), sons[i]])
            assert len(x) <= wa.N_SAMPLES, "plus de 30 s"
            mels.append(wa.log_mel_spectrogram(wa.pad_or_trim(mx.array(x), wa.N_SAMPLES), n_mels=modele.dims.n_mels))
        for i, r in zip(ordre[d:d + a.lot], decode(modele, mx.stack(mels).astype(mx.float16), DecodingOptions(
                language="fr", without_timestamps=not horodate, temperature=0.0, prompt=amorce))):
            sortie[i] = re.sub(r"<\|[^|]*\|>", " ", r.text).strip()
        mx.clear_cache()
    return sortie


for nom in a.noms:
    z, passages = np.load(a.travail / f"{nom}.npz"), json.loads((a.travail / f"{nom}.json").read_text())["passages"]
    t0 = time.perf_counter()
    sons = [resample_poly(z[f], 2, 3).astype(np.float32) if len(z[f]) else np.zeros(1600, np.float32) for f in z.files]
    textes = [[t] for t in transcrire(sons, 0.5)]
    premiere = time.perf_counter() - t0
    # un écart ne compte que si quatre transcriptions différentes le voient : le reste est une erreur de Whisper
    douteux = [k for k, p in enumerate(passages) if ecarts(p["texte"], textes[k][0])]
    for variante in ((0.0, None), (1.0, None), (0.3, AMORCE, True)):
        for k, t in zip(douteux, transcrire([sons[k] for k in douteux], *variante)):
            textes[k].append(t)
    duree = time.perf_counter() - t0
    (a.travail / f"{nom}.whisper.json").write_text(json.dumps({"premiere_s": round(premiere, 1), "total_s": round(duree, 1),
                                                               "passages": textes}, ensure_ascii=False, indent=1))
    print(nom, f"une transcription {premiere:.1f} s, {len(douteux)} passages retranscrits, total {duree:.1f} s, "
          f"mlx {mx.get_peak_memory() / 2**30:.2f} Go, processus {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30:.2f} Go", flush=True)
