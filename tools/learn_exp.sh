#!/usr/bin/env bash
# Does lifetime learning pay?  The key experiment: the same brains in a world that changes and in one that does not.
#   changing world (default): one plant colour is poisonous and which one flips at random moments
#   static world (control)  : both colours are always food, so there is nothing to learn
# Runs NP worlds (MPI ranks, independent seeds) per mode, then tools/plot_learning.py draws the figure + table.
#
#   bash tools/learn_exp.sh                 # -> learn/<mode>/{stats,brain}_rank*.csv, learn/learning.png, learn/senses.png
#   NP=6 TICKS=20000 THREADS=1 OUT=learn MODES="off baldwin lamarck" bash tools/learn_exp.sh
# A finished mode (it has a DONE file) is skipped, so it can be re-launched after an interruption.
set -u
cd "$(dirname "$0")/.."
BIN=${BIN:-./ecosim}
NP=${NP:-6}; TICKS=${TICKS:-20000}; THREADS=${THREADS:-1}; OUT=${OUT:-learn}
MODES=${MODES:-"off baldwin lamarck"}
EXTRA=${EXTRA:-}                       # e.g. EXTRA="--preset big --rabbits 4000 --foxes 100"
[ -x "$BIN" ] || { echo "binary $BIN not found (run make first)"; exit 1; }

one() {   # name, flags...
    local name=$1; shift
    local d="$OUT/$name"
    if [ -f "$d/DONE" ]; then echo "skip $d (done)"; return; fi
    rm -rf "$d"; mkdir -p "$d"
    echo "=== $(date +%T)  $name"
    OMP_NUM_THREADS=$THREADS mpirun --oversubscribe --bind-to none -np "$NP" "$BIN" "$@" $EXTRA --ticks "$TICKS" \
        --quiet --out "$d" | tail -n 1 && touch "$d/DONE"
}
args=""
one rule --brain rule && args="$args rule=$OUT/rule"
for m in $MODES; do
    one "$m" --brain nn --learn "$m";               args="$args $m=$OUT/$m"
done
for m in $MODES; do
    one "static_$m" --brain nn --learn "$m" --env static; args="$args static_$m=$OUT/static_$m"
done
echo; echo "python3 tools/plot_learning.py$args"
python3 tools/plot_learning.py $args --out "$OUT/learning.png"
sargs=""                                   # what the neural animals learned their senses mean (changing world)
for m in $MODES; do sargs="$sargs $m=$OUT/$m"; done
echo; echo "python3 tools/plot_senses.py$sargs"
python3 tools/plot_senses.py $sargs --out "$OUT/senses.png"
