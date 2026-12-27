"""Hypothèse B : Voxtral lit plusieurs passages à la fois sur le GPU.

mlx-audio 0.6.5 ne sait lire qu'un texte par appel (voxtral_tts.py, Model.generate), mais ses briques
acceptent un lot : le modèle de langue (avec BatchKVCache), decode_one_frame, et le décodeur audio.
Ce prototype les assemble. Chaque passage garde son propre tirage de bruit, celui qu'il aurait eu
seul : une différence avec la lecture d'aujourd'hui vient donc du lot, pas du hasard.

    python bench/lots.py --lot 4 --texte chapitre2 --nom B-lot4 --travail /tmp/x
"""
import argparse
import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from commun import Sonde, b2a, graine, livre, noter, rediriger_etat, monter


DECALAGE = 0                                          # autre tirage : la variation naturelle, pour comparer


class Ligne:
    def __init__(self, i: int, texte: str):
        self.i, self.cle, self.codes = i, mx.random.key(graine(texte) + DECALAGE), []

    def bruit(self, taille: int) -> mx.array:         # la suite que donnerait mx.random.seed(graine) puis normal()
        self.cle, tirage = mx.random.split(self.cle)
        return mx.random.normal((1, taille), key=tirage)


def une_trame(tete, h: mx.array, bruit: mx.array) -> mx.array:
    """FlowMatchingAudioTransformer.decode_one_frame, avec le bruit fourni ligne par ligne."""
    a, B = tete.args, h.shape[0]
    semantique = tete._predict_semantic(h)
    x = (bruit * a.sigma_max).astype(h.dtype)
    n = a.n_denoising_steps
    temps = [i / (n - 1) for i in range(n)]
    sans = mx.zeros_like(h)
    for pas in range(n - 1):
        t = mx.full((2 * B,), temps[pas])
        v = tete._predict_velocity(mx.concatenate([x, x]), t, mx.concatenate([h, sans]))
        x = x + (a.cfg_alpha * v[:B] + (1.0 - a.cfg_alpha) * v[B:]) * (temps[pas + 1] - temps[pas])
    m = a.acoustic_codebook_size - 1
    acoustique = mx.clip(mx.round((mx.clip(x, -1.0, 1.0) + 1.0) * m / 2.0), 0, m).astype(mx.int32) + 2
    return mx.concatenate([semantique[:, None], acoustique], axis=-1)


def lire(modele, textes: list[str], voix: str, lot: int, max_trames: int = 4096):
    """Rend (numéro, audio) dès qu'un passage est fini. Une place libérée est aussitôt reprise par le suivant."""
    from mlx_audio.lm.models.cache import BatchKVCache

    coeur, tete = modele.language_model.model.model, modele.acoustic_transformer
    attente = [Ligne(i, t) for i, t in enumerate(textes)]
    lignes: list[Ligne] = []
    cache, cache_h, tour = None, None, 0

    def entrer(ligne: Ligne):
        ids = mx.array(modele._encode_text(textes[ligne.i], voix))[None, :]
        neuf = [BatchKVCache([0]) for _ in coeur.layers]
        h = coeur(ids, cache=neuf, input_embeddings=modele._build_input_embeddings(ids, voix))
        return neuf, h[:, -1, :]

    while attente or lignes:
        while attente and len(lignes) < lot:
            ligne = attente.pop(0)
            neuf, h = entrer(ligne)
            if cache is None:
                cache, cache_h = neuf, h
            else:
                for c, n in zip(cache, neuf):
                    c.extend(n)
                cache_h = mx.concatenate([cache_h, h])
            lignes.append(ligne)
        codes = une_trame(tete, cache_h, mx.concatenate([l.bruit(tete.args.n_acoustic_codebook) for l in lignes]))
        semantiques = codes[:, 0].tolist()
        finies = [k for k, s in enumerate(semantiques) if s <= 1 or len(lignes[k].codes) >= max_trames]
        if finies:
            for k in finies:
                if lignes[k].codes:
                    tout = mx.stack(lignes[k].codes)[None]
                    audio = np.array(modele.audio_tokenizer.decode(tout).squeeze(0), dtype=np.float32)
                    yield lignes[k].i, audio, np.array(tout[0, :, 0])
                else:
                    yield lignes[k].i, np.zeros(0, np.float32), np.zeros(0, int)
            reste = [k for k in range(len(lignes)) if k not in finies]
            lignes = [lignes[k] for k in reste]
            if not lignes:
                cache = cache_h = None
                continue
            garder = mx.array(reste)
            for c in cache:
                c.filter(garder)
            codes = codes[garder]
        for k, l in enumerate(lignes):
            l.codes.append(codes[k])
        suite = modele.audio_codebook_embeddings["embeddings"](modele._codes_to_global_indices(codes)).sum(axis=1, keepdims=True)
        vide = mx.full((len(lignes), 1), modele.config.audio_token_id)
        cache_h = coeur(vide, cache=cache, input_embeddings=suite)[:, -1, :]
        tour += 1
        if tour % 50 == 0:
            mx.clear_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lot", type=int, required=True)
    ap.add_argument("--texte", default="chapitre2")
    ap.add_argument("--nom", required=True)
    ap.add_argument("--modele", default="voxtral-4bit")
    ap.add_argument("--travail", type=Path, required=True)
    ap.add_argument("--decalage", type=int, default=0, help="change la graine de tous les passages")
    ap.add_argument("--cache-mo", type=int, help="plafonne la mémoire que MLX garde en réserve")
    a = ap.parse_args()
    DECALAGE = a.decalage
    rediriger_etat(a.travail / "etat")
    script = [x for c in livre(a.texte).chapters for x in b2a.build_script(c, True, "fr")]
    textes = [t for t, _ in script]
    synth = b2a.Synth(a.modele, "fr", None, 1.0, None)
    next(iter(lire(synth.model, ["Bonjour."], synth.kwargs["voice"], 1)))      # mise en route, hors mesure
    if a.cache_mo is not None:
        mx.set_cache_limit(a.cache_mo * 2**20)
    mx.reset_peak_memory()
    charge = os.getloadavg()[0]
    sonde = Sonde()
    sonde.start()
    audios, codes = [None] * len(textes), [None] * len(textes)
    t0 = time.perf_counter()
    for i, audio, sem in lire(synth.model, textes, synth.kwargs["voice"], a.lot):
        audios[i], codes[i] = audio, sem
    calcul = time.perf_counter() - t0
    conso = sonde.arreter()
    sortie = a.travail / a.nom
    son = monter(script, audios, synth.sample_rate, sortie, a.nom)
    np.savez(sortie / "morceaux.npz", *audios)
    np.savez(sortie / "codes.npz", *codes)
    parole = sum(map(len, audios)) / synth.sample_rate
    noter(a.nom, {"charge_avant": round(charge, 1), "modele": a.modele, "texte": a.texte, "lot": a.lot, "decalage": a.decalage, "cache_mo": a.cache_mo,
                  "nb_passages": len(textes), "caracteres": sum(map(len, textes)), "lecture_s": round(calcul, 1),
                  "parole_s": round(parole, 1), "vitesse_parole": round(parole / calcul, 2), **son, **conso,
                  "mlx_pic_go": round(mx.get_peak_memory() / 2**30, 2),
                  "passages": [{"n": len(t), "audio": round(len(x) / synth.sample_rate, 3), "texte": t}
                               for t, x in zip(textes, audios)]})
