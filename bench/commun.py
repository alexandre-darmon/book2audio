"""Ce que les scripts de mesure partagent. Rien ici ne modifie book2audio.py.

Les fichiers d'état de l'utilisateur (~/Audiobooks/.speeds.json, .load_times.json, .timings.json)
ne sont jamais écrits : ils sont redirigés vers le dossier de travail de la mesure."""
from __future__ import annotations

import ctypes
import json
import os
import re
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI.parent))
sys.dont_write_bytecode = True
os.environ.setdefault("HF_HUB_OFFLINE", "1")          # rien n'est téléchargé pendant une mesure

import book2audio as b2a  # noqa: E402

RESULTATS = ICI / "resultats"


def rediriger_etat(dossier: Path) -> None:
    dossier.mkdir(parents=True, exist_ok=True)
    b2a.SPEEDS_FILE = dossier / ".speeds.json"
    b2a.LOAD_FILE = dossier / ".load_times.json"
    b2a.TIMINGS_FILE = dossier / ".timings.json"


def livre(nom: str) -> "b2a.Book":
    """L'extrait fixe : « # titre » ouvre un chapitre, une ligne vide sépare les paragraphes."""
    chapitres = []
    for bloc in (ICI / "extrait" / f"{nom}.txt").read_text().split("\n\n"):
        bloc = bloc.strip()
        if bloc.startswith("#"):
            chapitres.append(b2a.Chapter(bloc[1:].strip(), []))
        elif bloc:
            chapitres[-1].paragraphs.append(bloc)
    return b2a.Book(title=f"Extrait {nom}", author="Jules Verne", language="fr", chapters=chapitres)


def graine(texte: str) -> int:
    """La même pour un même passage, quel que soit l'ordre ou le processus qui le lit."""
    return zlib.crc32(texte.encode())


# Pocket et Kyutai tirent leur bruit dans leur propre processus : la graine y est posée par passage.
b2a.POCKET_WORKER = b2a.POCKET_WORKER.replace(
    "        audio = model.generate_audio(",
    "        import torch, zlib; torch.manual_seed(zlib.crc32(job['text'].encode()))\n        audio = model.generate_audio(")
b2a.KYUTAI_WORKER = b2a.KYUTAI_WORKER.replace(
    "    tts.mimi.reset_state()\n", "    import zlib; mx.random.seed(zlib.crc32(job['text'].encode()))\n    tts.mimi.reset_state()\n")
assert "manual_seed" in b2a.POCKET_WORKER and "random.seed(zlib" in b2a.KYUTAI_WORKER

# pocket-tts 4.0.1 ne démarre pas avec tokenizers 1.x (get_vocab_size a disparu). Corrigé dans book2audio.py par
# une PR à part ; en attendant qu'elle soit dans main, la même contrainte est posée ici. Sans effet une fois corrigé.
_init = b2a.WorkerSynth.__init__
b2a.WorkerSynth.__init__ = lambda self, label, key, worker, packages, argv: _init(
    self, label, key, worker, [*packages, "tokenizers<1"] if packages == ["pocket-tts"] else packages, argv)


# --------------------------------------------------------------------------
# Mémoire, processeur et GPU, sans mot de passe administrateur
# --------------------------------------------------------------------------
_libc = ctypes.CDLL("/usr/lib/libSystem.dylib")


class _Base(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


_base = _Base()
_libc.mach_timebase_info(ctypes.byref(_base))


def usage(pid: int) -> tuple[int, float] | None:
    """(empreinte mémoire en octets, secondes de processeur) : proc_pid_rusage, la source du Moniteur d'activité."""
    tampon = (ctypes.c_uint64 * 128)()
    if _libc.proc_pid_rusage(pid, 4, ctypes.byref(tampon)):
        return None
    champs = tampon[2:]                                # après les 16 octets de l'identifiant
    return champs[7], (champs[0] + champs[1]) * _base.numer / _base.denom / 1e9


def descendance(racine: int) -> list[int]:
    lignes = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout.split("\n")
    enfants: dict[int, list[int]] = {}
    for ligne in lignes:
        if ligne.strip():
            pid, parent = map(int, ligne.split())
            enfants.setdefault(parent, []).append(pid)
    tous, pile = [], [racine]
    while pile:
        pid = pile.pop()
        tous.append(pid)
        pile += enfants.get(pid, [])
    return tous


def gpu() -> int | None:
    sortie = subprocess.run(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"], capture_output=True, text=True).stdout
    trouve = re.search(r'"Device Utilization %"=(\d+)', sortie)
    return int(trouve.group(1)) if trouve else None


def swap_mo() -> float:
    sortie = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(re.search(r"used = ([\d.]+)M", sortie).group(1))


def libre_pct() -> int | None:
    sortie = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout
    trouve = re.search(r"free percentage: (\d+)", sortie)
    return int(trouve.group(1)) if trouve else None


class Sonde(threading.Thread):
    """Relève chaque seconde ce que consomme ce processus et tous ses enfants."""

    def __init__(self, pas: float = 1.0):
        super().__init__(daemon=True)
        self.pas, self.fin = pas, threading.Event()
        self.pic = 0
        self.cpu: dict[int, float] = {}
        self.gpus: list[int] = []
        self.libre: list[int] = []
        self.swap0, self.t0 = swap_mo(), time.perf_counter()

    def run(self) -> None:
        while not self.fin.wait(self.pas):
            total = 0
            for pid in descendance(os.getpid()):
                u = usage(pid)
                if u:
                    total += u[0]
                    self.cpu[pid] = max(self.cpu.get(pid, 0), u[1])
            self.pic = max(self.pic, total)
            g, l = gpu(), libre_pct()
            if g is not None:
                self.gpus.append(g)
            if l is not None:
                self.libre.append(l)

    def arreter(self) -> dict:
        self.fin.set()
        self.join()
        duree = time.perf_counter() - self.t0
        return {"memoire_pic_go": round(self.pic / 2**30, 2), "coeurs_occupes": round(sum(self.cpu.values()) / duree, 2),
                "gpu_moyen_pct": round(sum(self.gpus) / len(self.gpus)) if self.gpus else None,
                "memoire_libre_min_pct": min(self.libre) if self.libre else None,
                "swap_ajoute_mo": round(swap_mo() - self.swap0, 1)}


def lufs(fichier: Path) -> dict:
    """Niveau intégré (LUFS), crête vraie et durée, mesurés par ffmpeg (ebur128)."""
    err = subprocess.run([b2a.ffmpeg_exe(), "-hide_banner", "-nostats", "-i", str(fichier), "-af", "ebur128=peak=true",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    resume = err[err.rindex("Summary:"):]
    return {"lufs": float(re.search(r"I:\s+(-?[\d.]+) LUFS", resume).group(1)),
            "crete_dbfs": float(re.search(r"Peak:\s+(-?[\d.]+) dBFS", resume).group(1)),
            "duree_s": round(b2a.audio_seconds(fichier), 1)}


def noter(nom: str, mesure: dict) -> None:
    RESULTATS.mkdir(exist_ok=True)
    mesure = {"nom": nom, "quand": time.strftime("%Y-%m-%d %H:%M"), "charge_avant": None, **mesure}
    (RESULTATS / f"{nom}.json").write_text(json.dumps(mesure, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in mesure.items() if k != "passages"}, ensure_ascii=False), flush=True)


def monter(script, audios, rate: int, sortie: Path, nom: str) -> dict:
    """Passe des passages déjà lus par la vraie chaîne (niveau, silences, encodage) et mesure le résultat."""
    class DejaLu:
        key, sample_rate = nom, rate
        suite = iter(audios)

        def say(self, _):
            return next(self.suite)

    sortie.mkdir(parents=True, exist_ok=True)
    pcm, cible = sortie / ".tmp.pcm", sortie / f"{nom}.m4a"
    b2a.render_chapter(DejaLu(), script, pcm, resume=False)
    b2a.encode(pcm, rate, cible, {"title": nom})
    return lufs(cible)
