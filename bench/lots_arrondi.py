"""Hypothèse B, contrôle : l'écart entre lot et lecture seule est-il un arrondi, ou une erreur de masque ?

Compare l'état du modèle après le texte et après 3 trames imposées : seul, et dans un lot de 4 longueurs
différentes, donc avec remplissage à gauche et masque. Un contrôle fausse le masque exprès."""
import mlx.core as mx

from commun import b2a, livre
from mlx_audio.lm.models.cache import BatchKVCache

textes = [t for t, _ in b2a.build_script(livre("court").chapters[0], True, "fr")][6:10]
s = b2a.Synth("voxtral-4bit", "fr", None, 1.0, None)
m, voix = s.model, s.kwargs["voice"]
coeur = m.language_model.model.model


def entrer(t):
    ids = mx.array(m._encode_text(t, voix))[None]
    c = [BatchKVCache([0]) for _ in coeur.layers]
    return c, coeur(ids, cache=c, input_embeddings=m._build_input_embeddings(ids, voix))[:, -1, :]


def trame(c, B, code):
    e = m.audio_codebook_embeddings["embeddings"](m._codes_to_global_indices(mx.full((B, 37), code))).sum(axis=1, keepdims=True)
    return coeur(mx.full((B, 1), 24), cache=c, input_embeddings=e)[:, -1, :]


def ecart(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return (mx.linalg.norm(a - b, axis=-1) / mx.linalg.norm(a, axis=-1)).tolist()


seuls = []
for t in textes:
    c, h = entrer(t)
    for k in (5, 9, 12):
        h = trame(c, 1, k)
    seuls.append(h)
seuls = mx.concatenate(seuls)
for faux in (False, True):
    lot, _ = entrer(textes[0])
    for t in textes[1:]:
        for c, n in zip(lot, entrer(t)[0]):
            c.extend(n)
    if faux:
        for c in lot:
            c.left_padding = mx.zeros_like(c.left_padding)
            c.offset = mx.full(c.offset.shape, c._idx)
    for k in (5, 9, 12):
        h = trame(lot, 4, k)
    print("masque faussé " if faux else "lot de 4      ", "écart relatif :", [f"{x:.4f}" for x in ecart(seuls, h)],
          "même code choisi :", (m.acoustic_transformer._predict_semantic(seuls) == m.acoustic_transformer._predict_semantic(h)).tolist())
print("type des calculs :", h.dtype)
