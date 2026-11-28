#!/usr/bin/env bash
# Quick correctness checks (about a minute):  make check   (or: bash tools/check.sh)
#   1. determinism   : same stats CSV for 1 thread and N threads, in every brain/learning mode (poison switched on early)
#   2. checkpoint    : save -> load -> save gives a byte-identical population file; a resumed run sees exactly the same
#                      sequence of poisonous colours as an uninterrupted one
#   3. MPI           : island migration runs, and --time-limit stops every rank at the SAME tick (no deadlock)
set -u
cd "$(dirname "$0")/.."
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
N=$(nproc 2>/dev/null || echo 4); [ "$N" -gt 8 ] && N=8
fail=0; pass() { echo "  PASS  $*"; }; bad() { echo "  FAIL  $*"; fail=1; }
SMALL="--rabbits 400 --foxes 10 --ticks 400 --env-start 100 --quiet"

echo "1. determinism (1 vs $N threads)"
for mode in "--brain rule" "--brain nn" "--brain nn --learn baldwin" "--brain nn --learn lamarck"; do
    OMP_NUM_THREADS=1  ./ecosim_serial $mode $SMALL --out "$T/a" >/dev/null
    OMP_NUM_THREADS=$N ./ecosim_serial $mode $SMALL --out "$T/b" >/dev/null
    cmp -s "$T/a/stats_rank0.csv" "$T/b/stats_rank0.csv" && pass "$mode" || bad "$mode: stats differ"
done

echo "2. checkpoint round trip"
OMP_NUM_THREADS=$N ./ecosim_serial --brain nn --learn baldwin $SMALL --out "$T/c" --save-pop "$T/c/p1" >/dev/null
OMP_NUM_THREADS=$N ./ecosim_serial --brain nn --learn baldwin $SMALL --out "$T/c" --load-pop "$T/c/p1" --save-pop "$T/c/p2" >/dev/null
cmp -s "$T/c/p1_rank0.pop" "$T/c/p2_rank0.pop" && pass "save -> load -> save is byte-identical" || bad "population files differ"
FLIP="--brain nn --learn baldwin --rabbits 400 --foxes 10 --env-start 100 --quiet"
OMP_NUM_THREADS=$N ./ecosim_serial $FLIP --ticks 3000 --out "$T/f1" >/dev/null
OMP_NUM_THREADS=$N ./ecosim_serial $FLIP --ticks 1500 --out "$T/f2" --save-pop "$T/f2/p" >/dev/null
OMP_NUM_THREADS=$N ./ecosim_serial $FLIP --ticks 3000 --out "$T/f2" --load-pop "$T/f2/p" >/dev/null
col() { awk -F, 'NR == 1 { for (k = 1; k <= NF; k++) if ($k == "good_plant") c = k; next } { print $1, $c }' "$1"; }
[ "$(col "$T/f1/stats_rank0.csv")" = "$(col "$T/f2/stats_rank0.csv")" ] && [ "$(col "$T/f1/stats_rank0.csv" | wc -l)" = 60 ] \
    && pass "resumed run sees the same poisonous-colour schedule" || bad "poison schedule differs after a resume"

echo "3. MPI"
if [ -x ./ecosim ] && command -v mpirun >/dev/null; then
    OMP_NUM_THREADS=1 timeout 120 mpirun --oversubscribe --bind-to none -np 3 ./ecosim --brain nn --rabbits 400 --foxes 10 \
        --ticks 400 --migrate-every 20 --quiet --out "$T/m" >/dev/null 2>&1 && [ "$(ls "$T"/m/stats_rank*.csv | wc -l)" = 3 ] \
        && pass "3 ranks with ring migration" || bad "migration run failed"
    OMP_NUM_THREADS=1 timeout 120 mpirun --oversubscribe --bind-to none -np 3 ./ecosim --brain nn --rabbits 400 --foxes 10 \
        --ticks 10000000 --migrate-every 20 --time-limit 2 --out "$T/s" > "$T/s.log" 2>&1
    rc=$?; ticks=$(grep -o "stopped early at tick [0-9]*" "$T/s.log" | awk '{print $NF}' | sort -u)
    [ $rc = 0 ] && [ "$(echo "$ticks" | wc -l)" = 1 ] && [ -n "$ticks" ] \
        && pass "--time-limit with migration: all ranks stopped together at tick $ticks" || bad "time-limit stop (rc=$rc, ticks: $ticks)"
else
    echo "  skip  (build with make; needs mpirun)"
fi
[ $fail = 0 ] && echo "all checks passed" || { echo "SOME CHECKS FAILED"; exit 1; }
