#!/usr/bin/env bash
# Runs every learning mode x seed into its own folder, so nothing is overwritten:
#   exp/<mode>_s<seed>/out/   stats_rank*.csv   (what compare_runs.py reads)
#   exp/<mode>_s<seed>/pop/    checkpoints + final .pop files
#   exp/<mode>_s<seed>/run.log full console output
# A finished run (it has a DONE file) is skipped, so you can re-launch after an interruption.
#
# Usage:  ./run_all.sh                      # modes off baldwin lamarck, seeds 1 2 3
#         MODES="off lamarck" SEEDS="1 2" ./run_all.sh
#         TICKS=50000 NP=5 THREADS=2 ./run_all.sh
set -u
BIN=${BIN:-./ecosim}
MODES=${MODES:-"off baldwin lamarck"}
SEEDS=${SEEDS:-"1 2 3"}
TICKS=${TICKS:-50000}
NP=${NP:-5}
THREADS=${THREADS:-2}
EXP=${EXP:-exp}
# keep the SAME extra flags for every mode, so the comparison is fair
# (only flags the current CLI accepts: see ./ecosim --help; foxes are always present from tick 0)
COMMON=${COMMON:-"--preset big --brain nn --rabbits 6000 --foxes 100 --checkpoint-every 5000"}

[ -x "$BIN" ] || { echo "binary $BIN not found (build first)"; exit 1; }
for seed in $SEEDS; do
  for mode in $MODES; do
    d="$EXP/${mode}_s${seed}"
    if [ -f "$d/DONE" ]; then echo "skip $d (already done)"; continue; fi
    rm -rf "$d"; mkdir -p "$d/out" "$d/pop"
    echo "=== $(date +%T)  $mode  seed $seed  ->  $d"
    OMP_NUM_THREADS=$THREADS mpirun --use-hwthread-cpus --bind-to none -np "$NP" "$BIN" \
        $COMMON --learn "$mode" --seed "$seed" --ticks "$TICKS" \
        --out "$d/out" --save-pop "$d/pop/pop" 2>&1 | tee "$d/run.log" \
      && touch "$d/DONE"
  done
done

# build the compare command from whatever finished
args=""
for mode in $MODES; do for seed in $SEEDS; do
  d="$EXP/${mode}_s${seed}"; [ -f "$d/DONE" ] && args="$args ${mode}=$d/out"
done; done
[ -n "$args" ] || { echo "no finished runs to compare"; exit 0; }
echo; echo "python3 tools/compare_runs.py $args --burn 5000"
python3 tools/compare_runs.py $args --burn 5000
