#!/bin/zsh
# L'application telle que livrée : l'extrait complet en lot automatique, l'extrait court en lots choisis. Environ 5 minutes.
cd "$(dirname "$0")/.." || exit 1
W=$1
bench/lancer.sh "$W" F-voxtral-4bit-auto --modele voxtral-4bit --lot auto
bench/lancer.sh "$W" F-voxtral-4bit-court-1 --modele voxtral-4bit --texte court
bench/lancer.sh "$W" F-voxtral-4bit-court-auto --modele voxtral-4bit --texte court --lot auto
for l in 2 4 16; do bench/lancer.sh "$W" F-voxtral-court-$l --modele voxtral --texte court --lot $l; done
