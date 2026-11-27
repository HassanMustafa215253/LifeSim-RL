# Ecosim — predator/prey evolution sim in C (MPI + OpenMP)

Replicates the mechanics of the Weinreich AI video (rabbits and foxes, inherited genes, mutation, mate choice, gestation
trade-off, predators released into a running world) and adds a swappable brain so learning agents can be added later.

## Build and run (WSL / Ubuntu)
    sudo apt install build-essential libopenmpi-dev openmpi-bin
    make                 # MPI + OpenMP build -> ./ecosim
    make serial          # OpenMP only, no MPI needed -> ./ecosim_serial

    ./ecosim_serial --ticks 20000                         # one world, all cores
    OMP_NUM_THREADS=4 mpirun --bind-to none -np 2 ./ecosim --ticks 20000   # 2 worlds x 4 threads
    OMP_NUM_THREADS=2 mpirun --bind-to none -np 3 ./ecosim --migrate-every 100   # 3 islands exchanging migrants
    python3 tools/plot_stats.py out                       # needs pandas + matplotlib

    make check           # ~1 min: determinism (1 vs N threads, all brains), checkpoint round trip, MPI migration + stop
    make bench           # scaling benchmarks -> bench/*.csv;  then  python3 tools/plot_bench.py bench

`--bind-to none` matters: OpenMPI otherwise pins a rank to one core and all its threads share it.
Total cores used = ranks x threads. With more ranks than cores add `--oversubscribe`.
Options (`./ecosim --help`): `--ticks --seed --brain rule|nn --learn off|baldwin|lamarck --preset big --rabbits --foxes
--out --threads --record --save-pop --checkpoint-every --load-pop --time-limit --migrate-every --migrate-k --no-migration --profile
--view --quiet`. Everything else (world size, plants, lakes, costs, mutation, learning rates, cap) is a constant in
`params_default()` in src/world.c; foxes are always present from tick 0.

## How it is parallelised
* OpenMP inside a world: uniform spatial grid (cell >= max sense radius), then
  A) perceive+decide in parallel (reads frozen state, writes only own slot),
  B) move/metabolism/aging in parallel (own slot),
  then a serial, index-ordered resolve (eating, kills, mating, births) so there are no races.
  Results are bit-identical for any thread count (`make check` verifies 1 vs N threads in all four brain modes).
* Granularity: a parallel loop costs a fork/join + barrier, and a whole OS time slice whenever one thread has been
  descheduled. Loops whose body is a few nanoseconds (grid cell ids, plant regrow, plant count) therefore only go
  parallel above 200k elements (`PAR_MIN_CHEAP`); measured at 12 threads this cut grid build from 1.47 to 0.15 ms/tick
  and plant regrow from 1.3 to 0.04 ms/tick. Phase B uses `schedule(dynamic)` so fast cores take over the chunks of
  slow ones (hybrid P/E-core CPUs, preempted threads). Neither change alters any result (checked: byte-identical CSVs
  vs the previous version in rule, nn+lamarck and 3-rank MPI runs).
* MPI across worlds: each rank runs an independent world with its own seed (evolution is stochastic, so replicates
  are what you want); every `--migrate-every` ticks each rank sends `--migrate-k` random creatures (with genomes)
  to the next rank in a ring (island model, `MPI_Sendrecv`). `--migrate-every 0` (default) = fully independent runs.
  With migration the ranks run in lock-step, so they must also stop together: at every migration tick they agree with
  one `MPI_Allreduce(MAX)` whether anyone got Ctrl+C / SIGTERM or hit `--time-limit`, and then all stop at that same tick
  (before, one rank leaving early could leave its neighbour blocked in `MPI_Sendrecv` forever).
* Hybrid: `MPI_Init_thread(MPI_THREAD_FUNNELED)`, only the master thread of each rank calls MPI.
* Serial parts per tick are O(n) array scans (resolve, housekeeping/births). `--profile` measures them: about 1% of the
  time at 1 thread, 3-5% at 8-12 threads, so they are not what limits the speedup on this machine (see Performance).

## Genes and rules (see src/world.c, src/brain.c)
speed, sense radius, reproductive urge rate, gestation length, desirability (male). Per-gene crossover from either parent,
Gaussian mutation. Costs: energy per tick = base + speed^2 term + sense term (+ pregnancy). Shorter gestation = weaker
newborns. Water, plants (regrow), lakes. Rule priority: flee (rabbits) > strongest of hunger / thirst / mating drive.
Contact reflexes (eat, drink, mate) are shared by all brains. Mate acceptance probability = male desirability.

## Brains
`--brain rule`  hand-written rules, only the numbers evolve (the video).
`--brain nn`    recurrent neural net per creature; all weights live in the genome and evolve (neuroevolution from scratch).

The neural brain (src/brain.c, layout in src/sim.h):
* Vision: 5 contiguous egocentric rays (200 degree field, blind behind), 4 channels each (food, threat, mate, water),
  value = 1 - distance/sense radius. Sense radius is still an evolving gene, so better eyes cost energy.
* Inputs (24): 20 ray values + energy, water, urge, pregnant.
* Hidden: 16 tanh units, Elman-recurrent (each unit also sees last tick's hidden state = short-term memory).
* Outputs (2): turn (tanh x 0.6 rad/tick) and speed fraction (sigmoid). Eating/drinking/mating stay contact reflexes.
* 690 weights per genome. Children inherit the whole brain block from one parent, then each weight mutates with
  probability 0.04 (sigma 0.15). Hidden state resets at birth.

Within-lifetime RL (`--learn baldwin|lamarck`): reward-modulated REINFORCE with eligibility traces on the readout layer.
Gaussian exploration noise is added to the output pre-activations; each creature keeps an eligibility trace of
noise x hidden activity, and every tick applies  dW += lr * (reward - baseline) * trace.  Reward = energy change
(+food, -metabolic cost, small bonus for drinking, -10 on death). `baldwin`: learned changes live in a per-creature
delta that dies with it (evolution + learning interact, children start untrained). `lamarck`: learned changes are
written into the genome so children inherit them. Knobs: `lr`, `explore`, `elig_decay` in `params_default()`.

Hooks for a heavier RL setup: `world_observe(w,i,obs)` returns the 24-float observation and `w->reward[i]` the per-tick
reward. Next steps: species-shared policy trained with PPO/DQN (actors on MPI ranks, learner rank), learning in the
recurrent layers too, evolving architecture. Add genes by extending the `G_*` enum and `GENE_LO/HI`.

## Performance (measured)
Machine: Intel Core i7-1255U laptop (15 W), **2 performance cores (hyper-threaded) + 8 efficiency cores = 12 hardware
threads**, Ubuntu under WSL2, gcc 15, OpenMPI. Workload: `--preset big --brain nn --learn baldwin --rabbits 6000
--foxes 100`, 1500 ticks, best of 3 runs per point. Reproduce with `make bench && python3 tools/plot_bench.py bench`
(raw numbers in `bench/*.csv`, figure `bench/scaling.png`).

![scaling](bench/scaling.png)

**OpenMP strong scaling** (one world, more threads):

| threads | wall (s) | speedup | efficiency | Karp-Flatt e | serial share (`--profile`) | output identical |
|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 24.08 | 1.00 | 1.00 | - | 1.0% | yes |
| 2 | 12.39 | 1.94 | 0.97 | 0.029 | 1.5% | yes |
| 4 | 8.50 | 2.83 | 0.71 | 0.137 | 2.5% | yes |
| 6 | 5.79 | 4.16 | 0.69 | 0.089 | 3.4% | yes |
| 8 | 5.24 | 4.59 | 0.57 | 0.106 | 4.2% | yes |
| 10 | 4.56 | **5.28** | 0.53 | 0.099 | 4.7% | yes |
| 12 | 7.25 | 3.32 | 0.28 | 0.238 | 3.0% | yes |

**MPI weak scaling** (one world per rank, 1 thread each; throughput = creature-updates per second):

| ranks | creature-updates/s | throughput vs 1 rank | weak efficiency |
|---:|---:|---:|---:|
| 1 | 0.76 M | 1.00 | 1.00 |
| 2 | 1.31 M | 1.72 | 0.86 |
| 4 | 1.83 M | 2.41 | 0.60 |
| 6 | 1.97 M | 2.59 | 0.43 |

**Hybrid**, all 12 hardware threads split as ranks x threads: 1x12 1.77 M/s, 2x6 2.04 M/s, 3x4 2.64 M/s, 4x3 2.33 M/s,
6x2 2.60 M/s, 12x1 2.80 M/s. For one world as fast as possible use 1 rank x 10 threads; for many replicates
(throughput) use several ranks with a few threads each.

What the numbers say:
* **Correctness:** the statistics are byte-identical for every thread count (last column), as designed.
* **It is not Amdahl's serial code.** `--profile` measures the serial phases (resolve, births, output) at only 1-5% of a
  tick, which by Amdahl's law would still allow 9-11x on 12 threads. An Amdahl fit to the measured curve gives f = 13.9%, and the Karp-Flatt
  metric stays at about 0.1 from 4 to 10 threads instead of tracking the 1-5% serial share. The missing speedup is
  hardware, not code: the 8 efficiency cores run at roughly half the speed of the 2 performance cores, and the 15 W
  power limit lowers every core's clock as more cores become busy. Counting an E-core as about half a P-core, 10 threads
  are worth about 6 P-cores, so 5.3x is near what the chip can deliver (the E-core ratio is an estimate, not measured).
* **12 threads is slower than 10:** threads 11 and 12 share the two P-cores through hyper-threading, and every parallel
  loop ends with a barrier that waits for the slowest thread (Karp-Flatt jumps to 0.24). `OMP_WAIT_POLICY=passive` helped
  at 12 threads and hurt at 8 in a quick test, so it is left to the user.
* **MPI throughput** grows to 2.6x on 6 ranks. Each rank uses one core and the ranks never talk (no migration here),
  so the drop in weak efficiency comes from the same sources: later ranks land on E-cores, the power budget is shared,
  and every world streams its neural weights (2.8 KB per creature, 17-36 MB per world here) through the shared 12 MB
  L3 cache and memory every tick.
* **Timing noise:** on this laptop the same 1-thread run took between 15 and 24 s on different occasions (heat, power
  state), so only compare numbers taken in the same session; each table above comes from one session.

`--preset big` = world 400, 8000 plants, 24 lakes, 1500 rabbits, 110 foxes, cap 80000 (about 0.5 GB with the neural brain).

## Presenting a run (showcase page, no raylib needed)
    mpirun --bind-to none -np 5 ./ecosim --brain nn --learn lamarck --rabbits 4000 --foxes 100 --ticks 50000 \
        --threads 2 --record --out results                 # also writes series_rankN.csv + frames_rankN.txt
    python3 tools/stand_alone.py results/series_rank0.csv results/frames_rank0.txt ecosim_demo.html

`ecosim_demo.html` is one self-contained file (opens offline in any browser): a replay of the world (individuals or
density), population and speed-gene charts, the predator-prey phase loop, and a plain-language "What the run shows"
box. Extinct periods are shaded on the charts and the gene line breaks there instead of dropping to 0; if a species
returns through MPI migration, the box says when. If `bench/` exists, its results are baked in as a fifth card,
"How it runs in parallel" (speedup charts + plain-language summary). Pick the rank with the best story; open
`tools/showcase.html` and drop a rank's two files (and `bench/*.csv`) onto it to compare ranks quickly.
About 60 replay frames are recorded per run, so frame files stay small.

## Live viewer (raylib)
Headless builds never need raylib. For the viewer:

    # one-time: build raylib (if you do not have it already)
    sudo apt install build-essential git cmake libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev libgl1-mesa-dev
    git clone --depth 1 --branch 5.0 https://github.com/raysan5/raylib.git
    cd raylib && mkdir build && cd build && cmake .. -DBUILD_EXAMPLES=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5 && make -j && sudo  make install && sudo ldconfig
    make view                                   # -> ./ecosim_view   (single process)
    ./ecosim_view --view --foxes 40             # rule brain, default world
    ./ecosim_view --view --brain nn --learn baldwin --rabbits 3000 --foxes 0
    make mpiview                                # -> ./ecosim_mpiview (MPI; rank 0 shows its world)

WSL needs WSLg (Windows 11, or Windows 10 with a recent `wsl --update`) so GUI windows work; check `echo $DISPLAY`.
If the window fails with an OpenGL error try `LIBGL_ALWAYS_SOFTWARE=1 ./ecosim_view --view ...`.

Controls: SPACE pause - N / RIGHT single tick (paused) - UP/DOWN speed x1..x200 - T turbo - C colour mode - P plants off/alive/alive+dead
- O selected-creature overlay - F follow selected - mouse wheel zoom - right-drag pan - R reset view - left-click select
- ESC deselect - S screenshot (to the output folder) - H help - Q quit viewer.

What you see: circles = rabbits, triangles = foxes (pointing along their heading), white ring = pregnant, blue discs = lakes,
green squares = plants (dim = eaten, regrowing). Default colour = what the creature is doing: red fleeing, yellow eating,
cyan drinking, pink mating, bright green/blue/pink = heading to a visible food/water/mate, dark green/blue/pink =
hungry/thirsty/ready to mate but nothing in sight (searching), gray = no strong drive. Other colour modes: species and
sex, energy, speed gene, sense gene, age. The side panel has live behaviour counts, mean genes, population and mean-speed
charts (the whole run, auto-compressing), and an inspector for the clicked creature (state, energy, water, genes, what
it currently sees). With `--brain nn` the selected creature's five vision beams are drawn, shaded by what each sees.
Note: eating, drinking and mating reflexes work in all directions, but the neural brain's vision is a 200 degree cone
blind behind, so a creature can have a mate right behind it that the net cannot see. For the neural brain the behaviour
labels come from the body's drives and what is in range, not from the net's intent.

Viewer and MPI: only rank 0 draws. While paused, other ranks wait at the next migration. If you close the window
with several ranks, rank 0 finishes the remaining ticks headless so the others can complete; with one rank it just stops.
Press S in the viewer to save a screenshot into the output folder. `--time-limit` is ignored with `--view`.

## Saving, resuming and stopping
Nothing is lost any more when a run ends. A population file stores every living creature: body state, genome (trait genes
and all neural weights), the stored father genome of pregnant mothers, and for the neural brain the hidden state, eligibility
trace, learned readout delta (Baldwin learning) and reward baseline, plus lakes, plants and the world RNG.

    # train 50000 ticks on 9 worlds, checkpoint every 5000, safe to Ctrl+C at any time
    OMP_NUM_THREADS=1 mpirun --use-hwthread-cpus --bind-to none -np 9 ./ecosim --preset big --brain nn --learn lamarck \
        --rabbits 6000 --foxes 0 --ticks 50000 --checkpoint-every 5000 --save-pop runs/lam
    # continue where it stopped, up to a TOTAL of 100000 ticks (same --brain/--preset flags; stats CSVs are appended)
    ... same flags ... --load-pop runs/lam --save-pop runs/lam --ticks 100000

* `--save-pop PREFIX` writes PREFIX_rankN.pop at the end, on Ctrl+C / SIGTERM, on `--time-limit`, and every `--checkpoint-every` ticks.
* `--load-pop PREFIX` loads PREFIX_rankN.pop for each rank (or use `%d` for the rank, or one file shared by all ranks, e.g. to
  start 9 replicates from one trained population). Settings that change the genome shape must match: the loader refuses
  a file saved with a different `--brain` or `--preset` (genome length, world size, plant and lake counts are checked).
  The saved population must fit the internal cap (40000, or 80000 with `--preset big`).
* save -> load -> save gives a byte-identical file (incl. the world RNG stream; `make check` tests it). A resumed run is
  statistically equivalent to an uninterrupted one, not bit-identical (creature slots are compacted on load).
* Testing what was learned: load a Baldwin checkpoint with `--learn off`; the learned readout deltas are still applied but
  frozen. Load the same file with `--learn baldwin` to keep learning, or with `--learn lamarck` to continue with
  Lamarckian inheritance. Learned deltas belong to living creatures: children in a Baldwin run start unlearned (that is the
  point of Baldwin); Lamarck writes learning into the genome, so it persists through inheritance and through the file.
* Ctrl+C stops every rank cleanly (also through mpirun), saves, and prints the summary table. `--time-limit S` does the same
  after S wall seconds. Without migration ranks then end at different ticks; with `--migrate-every T` they agree at the
  next migration tick and all stop there (so up to T more ticks run after Ctrl+C). Files are written atomically
  (temp file, then rename).
* Each rank now prints its own progress lines and a finished/stopped line, stdout is line-buffered, and the CSV is flushed
  every row, so `tail -n1 out/stats_rank*.csv` always shows the true tick of every rank.

## If a multi-rank run seems stuck
With `--migrate-every 0` the ranks never wait on each other during the run; the only synchronisation is the final summary
gather, which waits for the slowest rank. So "7 ranks done, 2 not" most likely means those two worlds are just slower
(efficiency cores, two ranks sharing one physical core, thermal throttling, or a bigger population), not a deadlock. I could
not reproduce a hang. Before this fix, output was block-buffered under mpirun, so progress could stay invisible for a very
long time. Check real progress with `tail -n1 out/stats_rank*.csv` (columns: tick, rabbits, ..., max_cell) and the per-rank
`finished` lines. Rough cost: about 30 ticks/s per fast core at 13,000 rabbits (big preset, nn+baldwin), so 50,000 ticks is
about 30 minutes per world on a fast core and longer on a slow one (not measured on your CPU). `max_cell` is the most creatures
in one grid cell; if it grows into the hundreds, crowding is making ticks expensive (in my 9,800-tick test it stayed under 60).
`scan_cap` (64, in `params_default()`) bounds how many creatures one creature examines per cell, with a random start per
creature and tick so there is no bias toward low slot numbers; 0 disables it.

## Reading the output / known model quirks
* **Energy is now conserved at birth** (v2 fix). Before, a newborn appeared with `newborn_energy * (0.4 + 0.6q)` energy from nowhere
  while the mother paid only `birth_cost`, and mating needed no energy. Lineages with long gestation, high urge and cheap bodies
  (low speed and sense) could therefore breed WITHOUT eating: that produced the 12k -> 80k (= the cap) rabbit explosion with
  speed 0.8 -> 0.25 and sense 5 -> 2.7, and the same leak let foxes keep breeding while rabbits crashed. Now the mother pays the
  newborn's energy, only well-fed animals conceive (`mate_energy`, female >= 60% of max energy, male >= 30%), and a mother too weak
  for another young bears fewer. Zero-plant test: old code doubled 600 -> 1230 rabbits with no food, new code just dies out.
* Males pay upkeep `desir_cost * desirability` so the desirability gene can settle instead of drifting to 1.
* A flat line at the cap in the plots means births are being refused; the run now prints a WARNING when that happens.
* Fox density matters a lot. Rough guide: about 7e-4 foxes per unit^2 persists in a 240x240 world (about 40 foxes). 500 foxes with
  3000 rabbits is about 12x that density, so a crash is expected; ~150 now oscillates and coexists, 500 still wipes the rabbits out
  and then starves. Foxes (speed 0.7, sense 7) are faster and see further than rabbits (speed 0.5, sense 5) at the start; if you want
  more balanced hunts, lower `p_kill`, fox init speed, or raise rabbit init speed in `params_default()`.
* Rabbit speed still climbs towards its upper bound even with no foxes (scramble competition for plants); that is expected.