"""Les titres d'un seul nombre, écrits de plusieurs façons : dérapages, et « t » final de « huit » et « sept ».

    python bench/fidelite_titres.py --travail /tmp/x --formes "{}." "{}!" "Chapitre {}."

Le « t » se reconnaît à une courte coupure suivie d'un souffle aigu. Témoins : « Un. », « Deux. », « Trois. » n'en ont jamais (0 sur 152),
« Sept. » presque toujours (56 sur 58)."""
import argparse
import random
from pathlib import Path

import numpy as np

from commun import b2a, rediriger_etat


def t_final(x, r=24000):
    """(coupure en ms, souffle aigu en dB sous la voix) dans la fin du mot  ; None s'il n'y a pas de coupure suivie d'un souffle."""
    h=120; w=240; n=(len(x)-w)//h
    F=np.abs(np.fft.rfft(np.stack([x[i*h:i*h+w]*np.hanning(w) for i in range(n)]),axis=1)); f=np.fft.rfftfreq(w,1/r)
    e=np.sqrt((F**2).sum(1)); a=np.sqrt((F[:,f>2500]**2).sum(1)); g=np.sqrt((F[:,(f>100)&(f<1500)]**2).sum(1)); top=np.percentile(e,95)
    v=np.flatnonzero(g>.25*np.percentile(g,95))          # la voyelle
    if not len(v): return None
    fin=v[-1]; apres=a[fin+1:]
    if len(apres)<4: return None
    k=int(np.argmax(apres[2:]))+2; creux=e[fin+1:fin+1+k].min() if k else e[fin]
    if apres[k]<.02*top or apres[k]<2.5*creux: return None
    return k*5, round(20*np.log10(apres[k]/top),1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--travail", type=Path, required=True)
    ap.add_argument("--formes", nargs="+", default=["{}.", "Chapitre {}."])
    ap.add_argument("--fois", type=int, default=12)
    a = ap.parse_args()
    rediriger_etat(a.travail / "etat")
    import mlx.core as mx

    synth = b2a.make_synth(argparse.Namespace(model="voxtral-4bit", voice=None, speed=1.0, lang_code=None, batch=None), "fr")
    mx.random.seed(9)
    b2a.ReadAhead._second_try = lambda self, texte, son: son        # la voix seule, sans la relecture
    nombres = [b2a.fr_number(n) for n in range(1, 21)]
    essais = [(f, n) for f in a.formes for n in nombres for _ in range(a.fois)]
    random.Random(1).shuffle(essais)
    textes = [f.format(n)[0].upper() + f.format(n)[1:] for f, n in essais]
    with b2a.ReadAhead(synth, textes) as voix:
        sons = [voix.say() for _ in textes]
    for f in a.formes:
        par = {n: [s for s, e in zip(sons, essais) if e == (f, n)] for n in nombres}
        trop = [(n, round(len(s) / 24000, 2)) for n, l in par.items() for s in l if len(s) > 1.5 * np.median([len(x) for x in l])]
        print(f, "trop longues :", len(trop), "sur", sum(map(len, par.values())), trop, "| « t » final sur", a.fois, ":",
              {n: sum(t_final(s) is not None for s in par[n]) for n in ("sept", "huit", "dix-sept", "dix-huit")})
