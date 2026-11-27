#!/usr/bin/env bash
# Scaling benchmarks + determinism check. Writes CSVs that tools/plot_bench.py turns into figures.
#
#   tools/bench.sh threads            # OpenMP strong scaling: ONE world, 1..N threads      -> bench/threads.csv
#   tools/bench.sh mpi                # MPI weak scaling: 1..N ranks, one world each, 1 thread -> bench/mpi.csv
#   tools/bench.sh hybrid             # fixed core budget split as ranks x threads          -> bench/hybrid.csv
#   tools/bench.sh all                # all three
#
# Knobs (environment):  TICKS=1500  REPS=3  THREADS="1 2 4 6 8 10 12"  RANKS="1 2 4 6"  CORES=12  OUT=bench
#                       WORK="--preset big --brain nn --learn baldwin --rabbits 6000 --foxes 100"
# Every row is the BEST of REPS runs (least disturbed by the OS), the usual practice for timing on a shared machine.
# Determinism: the stats CSV of every thread count must be byte-identical to the 1-thread run (it is checked and
# reported: the parallel phases only write the creature's own slot, everything order-dependent is serial).
set -u
cd "$(dirname "$0")/.."
TICKS=${TICKS:-1500}
REPS=${REPS:-3}
NCPU=$(nproc 2>/dev/null || echo 4)
THREADS=${THREADS:-"$(seq -s ' ' 1 "$NCPU")"}
RANKS=${RANKS:-"1 2 4 $((NCPU / 2))"}
CORES=${CORES:-$NCPU}
OUT=${OUT:-bench}
WORK=${WORK:-"--preset big --brain nn --learn baldwin --rabbits 6000 --foxes 100"}
mkdir -p "$OUT/tmp"

# run once, print "wall updates_per_s serial_share_percent"
one() {   # $1 = output dir, rest = command
    local od=$1; shift
    "$@" $WORK --ticks "$TICKS" --quiet --profile --out "$od" 2>/dev/null |
        awk '/serial share/ {gsub("%","",$5); f=$5} /^wall/ {w=$2; sub("s","",w); u=$4} END {print w, u, f}'
}
best() {  # best of REPS: smallest wall time
    local od=$1; shift; local b=""
    for r in $(seq "$REPS"); do
        local res; res=$(one "$od" "$@")
        if [ -z "$b" ] || awk -v a="${res%% *}" -v c="${b%% *}" 'BEGIN{exit !(a < c)}'; then b=$res; fi
    done
    echo "$b"
}

bench_threads() {
    local bin=./ecosim_serial; [ -x $bin ] || { echo "build first: make serial"; exit 1; }
    local csv=$OUT/threads.csv base="" ref="" ok=1
    echo "threads,wall_s,speedup,efficiency,updates_per_s,serial_share_pct,identical" > "$csv"
    echo "== OpenMP strong scaling: one world, $TICKS ticks, best of $REPS  ($WORK)"
    for t in $THREADS; do
        read -r wall ups ser < <(best "$OUT/tmp/t$t" env OMP_NUM_THREADS="$t" $bin)
        [ -z "$base" ] && base=$wall
        local sum; sum=$(md5sum < "$OUT/tmp/t$t/stats_rank0.csv")
        [ -z "$ref" ] && ref=$sum
        local same=yes; [ "$sum" = "$ref" ] || { same=NO; ok=0; }
        awk -v t="$t" -v w="$wall" -v b="$base" -v u="$ups" -v f="$ser" -v s="$same" 'BEGIN {
            sp = b / w; printf "%d,%.3f,%.3f,%.3f,%s,%s,%s\n", t, w, sp, sp / t, u, f, s }' >> "$csv"
        tail -n1 "$csv"
    done
    [ $ok = 1 ] && echo "determinism: OK (stats identical for every thread count)" || echo "determinism: MISMATCH (see identical column)"
}

bench_mpi() {
    local bin=./ecosim; [ -x $bin ] || { echo "build first: make"; exit 1; }
    local csv=$OUT/mpi.csv base=""
    echo "ranks,wall_s,updates_per_s,throughput_speedup,weak_efficiency" > "$csv"
    echo "== MPI weak scaling: R independent worlds x 1 thread, $TICKS ticks, best of $REPS"
    for r in $RANKS; do
        read -r wall ups ser < <(best "$OUT/tmp/r$r" env OMP_NUM_THREADS=1 mpirun --oversubscribe --bind-to none -np "$r" $bin)
        [ -z "$base" ] && base=$ups
        awk -v r="$r" -v w="$wall" -v u="$ups" -v b="$base" 'BEGIN {
            sp = u / b; printf "%d,%.3f,%s,%.3f,%.3f\n", r, w, u, sp, sp / r }' >> "$csv"
        tail -n1 "$csv"
    done
}

bench_hybrid() {
    local bin=./ecosim; [ -x $bin ] || { echo "build first: make"; exit 1; }
    local csv=$OUT/hybrid.csv
    echo "ranks,threads,wall_s,updates_per_s" > "$csv"
    echo "== hybrid: $CORES cores split as ranks x threads (each rank one world), $TICKS ticks, best of $REPS"
    for r in 1 2 3 4 6 12; do
        [ $((CORES % r)) -eq 0 ] && [ "$r" -le "$CORES" ] || continue
        local t=$((CORES / r))
        read -r wall ups ser < <(best "$OUT/tmp/h$r" env OMP_NUM_THREADS="$t" mpirun --oversubscribe --bind-to none -np "$r" $bin)
        echo "$r,$t,$wall,$ups" >> "$csv"; tail -n1 "$csv"
    done
}

case "${1:-threads}" in
    threads) bench_threads ;;
    mpi)     bench_mpi ;;
    hybrid)  bench_hybrid ;;
    all)     bench_threads; bench_mpi; bench_hybrid ;;
    *) echo "usage: $0 threads|mpi|hybrid|all"; exit 1 ;;
esac
rm -rf "$OUT/tmp"
echo "CSV files in $OUT/  ->  python3 tools/plot_bench.py $OUT"
