#!/bin/zsh
# Lance bench/reference.py avec les bibliothèques exactes de l'application, sous /usr/bin/time -l.
#   bench/lancer.sh <dossier de travail> <nom> <arguments de reference.py...>
cd "$(dirname "$0")/.." || exit 1
PY=$(uv python find --script book2audio.py)
W=$1; NOM=$2; shift 2
mkdir -p "$W"
/usr/bin/time -l "$PY" bench/reference.py --travail "$W" --nom "$NOM" "$@" > "$W/$NOM.log" 2>&1
code=$?
grep -E "Where the time|real |maximum resident|peak memory|Error" "$W/$NOM.log"
exit $code
