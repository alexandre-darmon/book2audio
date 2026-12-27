"""Hypothèse C, explication : pourquoi des lecteurs Pocket en parallèle ne vont-ils pas plus vite ?

1 à 4 processus font le même travail pendant 4 s : du calcul ordinaire (Python), puis des produits de matrices
par torch sur un fil, comme Pocket. Si le premier monte avec le nombre de processus et pas le second, la limite
est l'unité de calcul matriciel que les cœurs d'un même groupe se partagent, pas le nombre de cœurs.

    uv run --no-project --python 3.12 --with pocket-tts --with "tokenizers<1" python bench/coeurs.py"""
import subprocess
import sys
import time

TRAVAIL = {
    "calcul ordinaire": "def f():\n    s = 0\n    for i in range(20000): s += i * i\n",
    "matrices, grandes": "import torch; torch.set_num_threads(1); a = torch.randn(1024, 1024); b = torch.randn(1024, 256)\ndef f(): a @ b\n",
    "matrice x vecteur": "import torch; torch.set_num_threads(1); a = torch.randn(4096, 1024); b = torch.randn(1024, 1)\ndef f(): a @ b\n",
}
BOUCLE = """
import sys, time
f(); print("pret", flush=True); sys.stdin.readline()
n, t = 0, time.perf_counter()
while time.perf_counter() - t < 4: f(); n += 1
print(n, flush=True)
"""
for nom, code in TRAVAIL.items():
    base = None
    for n in (1, 2, 3, 4):
        ps = [subprocess.Popen([sys.executable, "-c", code + BOUCLE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for _ in range(n)]
        for p in ps:
            p.stdout.readline()
        for p in ps:
            p.stdin.write("\n"); p.stdin.flush()
        total = sum(int(p.stdout.readline()) for p in ps)
        for p in ps:
            p.wait()
        base = base or total
        print(f"{nom:18s} {n} processus : x{total / base:.2f}", flush=True)
        time.sleep(0.5)
