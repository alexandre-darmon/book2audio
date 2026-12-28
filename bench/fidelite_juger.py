"""Tranche un cas : le son ressemble-t-il plus au texte prévu, ou au texte tel qu'il a été entendu ?

    <env whisper>/bin/python bench/fidelite_juger.py --travail /tmp/x cas.json

cas.json : [{"tirage": "lotauto-g2", "k": 97, "avant": "moins vingt", "apres": "vingt"}, ...]
Un score positif veut dire que le défaut est réel (log-vraisemblance du texte modifié moins celle du texte prévu). Les autres
tirages du même passage servent de témoins : le mot y est, leur score doit être négatif. Whisper préfère d'instinct la phrase
correcte, donc un score positif est un signe fort."""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_whisper import audio as wa
from mlx_whisper.load_models import load_model
from mlx_whisper.tokenizer import get_tokenizer
from scipy.signal import resample_poly

ap = argparse.ArgumentParser()
ap.add_argument("--travail", type=Path, required=True)
ap.add_argument("cas", type=Path)
a = ap.parse_args()
modele = load_model("mlx-community/whisper-large-v3-turbo", dtype=mx.float16)
tok = get_tokenizer(True, num_languages=modele.num_languages, language="fr", task="transcribe")
debut = list(tok.sot_sequence_including_notimestamps)


def scores(son, textes: list[str]) -> list[float]:
    x = np.concatenate([np.zeros(8000, np.float32), resample_poly(son, 2, 3).astype(np.float32)])
    vu = modele.embed_audio(wa.log_mel_spectrogram(wa.pad_or_trim(mx.array(x), wa.N_SAMPLES), n_mels=modele.dims.n_mels)[None].astype(mx.float16))
    sortie = []
    for t in textes:
        ids = debut + tok.encode(" " + t) + [tok.eot]
        logits = modele.logits(mx.array(ids)[None], vu).astype(mx.float32)
        lp = nn.log_softmax(logits[0], axis=-1)
        sortie.append(float(sum(lp[i - 1, ids[i]] for i in range(len(debut), len(ids)))))
    return sortie


temoins = sorted(p.stem for p in a.travail.glob("lot*-g*.npz"))
for c in json.loads(a.cas.read_text()):
    ligne = {}
    for nom in temoins:
        if not (a.travail / f"{nom}.json").exists():
            continue
        texte = json.loads((a.travail / f"{nom}.json").read_text())["passages"][c["k"]]["texte"]
        assert c["avant"] in texte, (c, texte)
        z = np.load(a.travail / f"{nom}.npz")
        prevu, change = scores(z[z.files[c["k"]]], [texte, texte.replace(c["avant"], c["apres"], 1)])
        ligne[nom] = change - prevu
    print(f"{c['k']:<3} « {c['avant']} » -> « {c['apres']} », signalé dans {c['tirage']}\n     "
          + "  ".join(f"{'**' if v > 0 else ''}{n.replace('lotauto-', '')} {v:+.1f}" for n, v in ligne.items()), flush=True)
