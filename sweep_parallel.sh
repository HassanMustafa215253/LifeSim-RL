#!/bin/bash
# Run many INDEPENDENT training jobs at once, one per CPU core. Does not touch the
# learning algorithm at all: each job is the normal single-threaded headless trainer.
#
# usage: ./sweep_parallel.sh HIDDEN EPISODES "LR1 LR2 ..." "SEED1 SEED2 ..." [JOBS]
#   e.g. ./sweep_parallel.sh 128 300 "0.005 0.01 0.02" "1 2 3 4 5 6 7 8 9 10"
# Each (lr, seed) trains EPISODES, then a 40-episode frozen evaluation on seed 999.
# Per-job folders and weights: sweep_par/h<H>_lr<LR>_s<SEED>/ ; table: sweep_par/summary.txt
H=$1; EPS=$2; LRS=$3; SEEDS=$4; JOBS=${5:-$(nproc)}
mkdir -p build sweep_par
for LR in $LRS; do
  gcc -O2 -fopenmp ecosystem_headless.c ecosystem_sim.c genann.c \
      -DRL_HIDDEN_NEURONS=$H -DRL_LEARNING_RATE=$LR -o build/sp_h${H}_lr${LR} -lm || exit 1
done
job() {
  LR=$1; S=$2; D=sweep_par/h${H}_lr${LR}_s${S}; rm -rf $D; mkdir -p $D; cd $D
  export OMP_NUM_THREADS=1
  ../../build/sp_h${H}_lr${LR} --episodes $EPS --report $EPS --seed $S > train.log
  ../../build/sp_h${H}_lr${LR} --eval --episodes 40 --seed 999 --report 40 > eval.log
  echo "lr=$LR seed=$S $(head -1 eval.log | sed 's/^ep *[0-9]* eps=0.00 | //')"
}
export -f job; export H EPS
for LR in $LRS; do for S in $SEEDS; do echo "$LR $S"; done; done \
  | xargs -P $JOBS -L1 bash -c 'job $0 $1' | sort > sweep_par/summary.txt
python3 - <<'PY'
import re, collections
d = collections.defaultdict(list)
for line in open('sweep_par/summary.txt'):
    lr = re.search(r'lr=(\S+)', line).group(1)
    g = lambda p: float(re.search(p, line).group(1))
    d[lr].append((g(r'PREY life ([\d.]+)'), g(r'drinks/prey ([\d.]+)'), g(r'PREDATORS life ([\d.]+)'),
                  g(r'meals/predator ([\d.]+)'), g(r'avg reward (-?[\d.]+)')))
print("\nmean over seeds (frozen-network eval)")
print("lr        n  preyLife drinks predLife meals  reward  (min..max reward)")
for lr in sorted(d, key=float):
    r = d[lr]; n = len(r); m = [sum(x[i] for x in r) / n for i in range(5)]
    rw = [x[4] for x in r]
    print(f"{lr:<9} {n:<2} {m[0]:8.1f} {m[1]:6.2f} {m[2]:8.1f} {m[3]:5.2f} {m[4]:7.2f}  ({min(rw):.1f}..{max(rw):.1f})")
PY
