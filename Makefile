CFLAGS  ?= -O3 -march=native -fopenmp -std=gnu11 -Wall -Wextra
SRC      = src/main.c src/world.c src/brain.c
VSRC     = $(SRC) src/view.c
HDR      = src/sim.h src/view.h
# raylib: pkg-config if available, else the usual desktop link line
RL_CFLAGS = $(shell pkg-config --cflags raylib 2>/dev/null)
RL_LIBS   = $(shell pkg-config --libs raylib 2>/dev/null) -lGL -lm -lpthread -ldl -lrt -lX11

all: ecosim                       # headless MPI + OpenMP (what you run for experiments)
ecosim: $(SRC) $(HDR)
	mpicc $(CFLAGS) -DUSE_MPI $(SRC) -o $@ -lm
serial: $(SRC) $(HDR)             # headless, OpenMP only, no MPI needed
	gcc $(CFLAGS) $(SRC) -o ecosim_serial -lm
view: $(VSRC) $(HDR)              # live viewer, single process (needs raylib)
	gcc $(CFLAGS) $(RL_CFLAGS) -DUSE_VIEW $(VSRC) -o ecosim_view $(RL_LIBS)
mpiview: $(VSRC) $(HDR)           # MPI build whose rank 0 can show the viewer (needs raylib + MPI)
	mpicc $(CFLAGS) $(RL_CFLAGS) -DUSE_MPI -DUSE_VIEW $(VSRC) -o ecosim_mpiview $(RL_LIBS)
check: ecosim serial              # determinism, checkpoint round trip, MPI migration + agreed stop (~1 min)
	bash tools/check.sh
bench: ecosim serial              # scaling benchmarks -> bench/*.csv, then: python3 tools/plot_bench.py bench
	bash tools/bench.sh all
clean:
	rm -f ecosim ecosim_serial ecosim_view ecosim_mpiview; rm -rf out
.PHONY: all serial view mpiview check bench clean
