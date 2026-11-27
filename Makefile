CFLAGS  ?= -O3 -march=native -fopenmp -std=gnu11 -Wall -Wextra
SRC      = src/main.c src/world.c src/brain.c
HDR      = src/sim.h src/record.h

all: ecosim                       # MPI + OpenMP (what you run for experiments)
ecosim: $(SRC) $(HDR)
	mpicc $(CFLAGS) -DUSE_MPI $(SRC) -o $@ -lm
serial: $(SRC) $(HDR)             # OpenMP only, no MPI needed -> ecosim_serial
	gcc $(CFLAGS) $(SRC) -o ecosim_serial -lm
check: ecosim serial              # determinism, checkpoint round trip, MPI migration + agreed stop (~1 min)
	bash tools/check.sh
bench: ecosim serial              # scaling benchmarks -> bench/*.csv, then: python3 tools/plot_bench.py bench
	bash tools/bench.sh all
clean:
	rm -f ecosim ecosim_serial; rm -rf out
.PHONY: all serial check bench clean
