#!/bin/zsh
# Réglages de la lecture par lots : réserve mémoire de MLX, lot de 16, Voxtral complet. Environ 8 minutes.
cd "$(dirname "$0")/.." || exit 1
PY=$(uv python find --script book2audio.py); W=$1
lance() { nom=$1; shift; "$PY" "$@" --nom "$nom" --travail "$W" > "$W/$nom.log" 2>&1; echo "$nom : $?"; }
lance E-voxtral-4bit-lot8-cache128 bench/lots.py --lot 8 --cache-mo 128
lance E-voxtral-4bit-lot16-cache512 bench/lots.py --lot 16 --cache-mo 512
lance E-kokoro bench/reference.py --modele kokoro --texte chapitre2
lance E-kokoro-cache512 bench/reference.py --modele kokoro --texte chapitre2 --cache-mo 512
lance E-kokoro-cache128 bench/reference.py --modele kokoro --texte chapitre2 --cache-mo 128
lance E-voxtral-seul-cache128 bench/reference.py --modele voxtral-4bit --texte court --cache-mo 128
lance E-voxtral-complet-lot1 bench/lots.py --modele voxtral --texte court --lot 1 --cache-mo 512
lance E-voxtral-complet-lot8 bench/lots.py --modele voxtral --texte court --lot 8 --cache-mo 512
lance E-voxtral-4bit-court-lot8 bench/lots.py --texte court --lot 8 --cache-mo 512
