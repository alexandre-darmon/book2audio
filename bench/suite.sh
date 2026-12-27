#!/bin/zsh
# Toutes les mesures B (contrôles), C et D, l'une après l'autre. Environ 25 minutes sur un M6.
#   bench/suite.sh <dossier de travail>
cd "$(dirname "$0")/.." || exit 1
PY=$(uv python find --script book2audio.py); W=$1
lance() { nom=$1; shift; "$PY" "$@" --nom "$nom" --travail "$W" > "$W/$nom.log" 2>&1; echo "$nom : $?"; }
for n in 1 2 3 4; do lance C-pocket-$n bench/lecteurs.py --modele pocket --lecteurs $n $([ $n = 3 ] && echo --reprise); done
lance B-autre-tirage bench/lots.py --lot 1 --decalage 1
lance B-voxtral-4bit-lot4-cache512 bench/lots.py --lot 4 --cache-mo 512
lance B-voxtral-4bit-lot8-cache512 bench/lots.py --lot 8 --cache-mo 512
for n in 1 2 3; do lance C-kyutai-$n bench/lecteurs.py --modele kyutai --lecteurs $n --passages 6; done
for m in 175 700; do
  for v in kokoro pocket voxtral-4bit; do lance D-$v-$m bench/reference.py --modele $v --texte chapitre2 --max-chars $m; done
done
lance A-kokoro-sequentiel-2 bench/reference.py --modele kokoro --sequentiel
lance A-kokoro-parallele-2 bench/reference.py --modele kokoro
