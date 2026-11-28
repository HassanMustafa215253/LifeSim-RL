# Ecosim — predator/prey evolution sim in C (MPI + OpenMP)

Replicates the mechanics of the Weinreich AI video (rabbits and foxes, inherited genes, mutation, mate choice, gestation
trade-off, predators released into a running world) and adds a swappable brain with within-lifetime reinforcement
learning. The world changes during an animal's life: one plant colour is poisonous, and which one flips at random
moments. Genes cannot know which colour is safe today; an animal has to find out by experience. That is what makes
learning worth having (see "A changing world").

## Build and run (WSL / Ubuntu)
    sudo apt install build-essential libopenmpi-dev openmpi-bin
    make                 # MPI + OpenMP build -> ./ecosim
    make serial          # OpenMP only, no MPI needed -> ./ecosim_serial

    ./ecosim_serial --ticks 20000                         # one world, all cores
    OMP_NUM_THREADS=4 mpirun --bind-to none -np 2 ./ecosim --ticks 20000   # 2 worlds x 4 threads
    OMP_NUM_THREADS=2 mpirun --bind-to none -np 3 ./ecosim --migrate-every 100   # 3 islands exchanging migrants

    make check           # ~1 min: determinism (1 vs N threads, all brains), checkpoint round trip, MPI migration + stop
    make bench           # scaling benchmarks -> bench/*.csv;  then  python3 tools/plot_bench.py bench
    bash tools/learn_exp.sh   # does learning pay? changing vs static world, every brain -> learn/learning.png

`--bind-to none` matters: OpenMPI otherwise pins a rank to one core and all its threads share it.
Total cores used = ranks x threads. With more ranks than cores add `--oversubscribe`.
Options (`./ecosim --help`): `--ticks --seed --brain rule|nn --learn off|baldwin|lamarck --env changing|static
--env-start --preset big --rabbits --foxes
--out --threads --record --save-pop --checkpoint-every --load-pop --time-limit --migrate-every --migrate-k --no-migration --profile
--quiet`. Everything else (world size, plants, lakes, costs, mutation, learning rates, cap) is a constant in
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
  are what you want); every `--migrate-every` ticks each rank sends `--migrate-k` random creatures (with genome, age,
  water and, for a learning brain, what it has learned) to the next rank in a ring (island model, `MPI_Sendrecv`). `--migrate-every 0` (default) = fully independent runs.
  With migration the ranks run in lock-step, so they must also stop together: at every migration tick they agree with
  one `MPI_Allreduce(MAX)` whether anyone got Ctrl+C / SIGTERM or hit `--time-limit`, and then all stop at that same tick
  (before, one rank leaving early could leave its neighbour blocked in `MPI_Sendrecv` forever).
* Hybrid: `MPI_Init_thread(MPI_THREAD_FUNNELED)`, only the master thread of each rank calls MPI.
* Serial parts per tick are O(n) array scans (resolve, housekeeping/births). `--profile` measures them: about 1% of the
  time at 1 thread, 3-5% at 8-12 threads, so they are not what limits the speedup on this machine (see Performance).

## Genes and rules (see src/world.c, src/brain.c)
speed, sense radius, reproductive urge rate, gestation length, desirability (male). Per-gene crossover from either parent,
Gaussian mutation. Costs: energy per tick = base + speed^2 term + sense term (+ pregnancy). Shorter gestation = weaker
newborns. Water, lakes, and plants of two colours that regrow 70 ticks after being eaten (a meal is 12 energy; in the
changing world the poisonous colour costs 4 instead). Rule priority: flee (rabbits) > strongest of hunger / thirst / mating drive;
when the strongest drive has nothing in sight, the animal serves the strongest other need (>= 0.25) whose target is in
sight (a hungry fox passing a lake drinks; before, 11-14 of the ~13 rule-brain foxes per world died of thirst).
Contact reflexes (eat, drink, mate) are shared by all brains. Mate acceptance probability = male desirability.

## A changing world: why learning matters
If the world never changes, evolution can build the right behaviour into the genes, and learning during a life has
nothing left to add. Measured: in the static world, learners and non-learners end up with the same number of rabbits.
So the world now contains something genes cannot anticipate:

* Plants come in two colours (A and B, half each). In the changing world (`--env changing`, the default) one colour is
  nutritious (+12 energy) and the other is poisonous (-4 energy).
* Which colour is poisonous flips at random moments, on average every 1000 ticks (each gap 500-1500), about one rabbit
  lifetime. Every MPI rank has its own independent schedule, so a migrant may arrive with the wrong belief. The
  schedule comes from a private seeded stream: deterministic, and replayed exactly after a checkpoint load.
* For the first 5000 ticks (`--env-start`) both colours are food. The founders have random brains and first have to
  evolve into competent foragers; poison from tick 0 wiped out every neural population before evolution or learning
  could act.
* A rabbit sees the two colours as separate vision channels and tastes the plant within reach. Whether it swallows is
  its own decision, based on what it believes each colour is worth (see Brains). That belief can only come from its own
  meals, from its parents (`lamarck`), or from evolution, which cannot keep up with a flip every lifetime.
* `--env static` is the control: both colours are always food.

`bash tools/learn_exp.sh` runs the experiment: 6 worlds per mode, 20000 ticks, every brain in both worlds. Then
`tools/plot_learning.py` draws `learn/learning.png` and prints the table.

![learning](bench/learning.png)

Measured (default world, 6 worlds per row, mean +- sd across worlds, ticks 7000-20000; poison starts at 5000):

| brain | rabbits, static world | rabbits, changing world | poisonous share of plant meals | same, 500+ ticks after a flip | worlds with foxes left at the end (changing) |
|---|---:|---:|---:|---:|---:|
| rule (hand-written) | - | 1290 +- 70 | 50% | 50% | 0/6 |
| nn, no learning | 3260 +- 800 | 580 +- 160 | 50% | 50% | 2/6 |
| nn + Baldwin learning | 3540 +- 840 | **1150 +- 200** | **27%** | **21%** | 3/6 |
| nn + Lamarck learning | 2860 +- 840 | 856 +- 290 | **21%** | **11%** | 4/6 |

What it shows:
* **Static world: learning adds nothing.** All three neural modes end up with the same number of rabbits (the
  differences are well inside the spread between worlds). Genes already encode everything there is to know.
* **Changing world: learning doubles the population.** The same neural brain with learning keeps 1150 rabbits, against
  580 without, and eats half as much poison. Without learning the poisonous share stays at 50% forever (left panel).
* **The learning curve:** right after a flip, learners still trust the colour that just turned poisonous (about 50%).
  Within 200-400 ticks, a few bad meals, they switch. What is left is mostly the cost of learning itself: every
  Baldwin newborn starts naive and has to be poisoned about once. Lamarck children are born knowing what their parents
  learned, so they eat the least poison, until the next flip makes that inheritance wrong.
* Lamarck worlds have fewer rabbits than Baldwin worlds despite less poison. They also had more foxes (45 vs 32 on
  average) eating more rabbits (0.27 vs 0.14 per 1000 rabbit-ticks). With 6 worlds and a spread of +-290, that
  population difference is not significant; the poison difference is.
* The rule brain eats 50% poison yet keeps 1290 rabbits: its hand-written foraging (go straight to the nearest plant,
  flee every fox) is still better than what evolution has found for the neural brain. The comparison that isolates
  learning is the same neural brain with and without it.

Design choices that were measured, not assumed (6 worlds each):
* **Poison from tick 0:** every neural population collapsed (to 2-40 rabbits) before evolution or learning could act.
  Hence the warm-up.
* **Big meals** (35 energy, regrowing every 400 ticks): only about 10 meals per life. Learning one bad meal at birth and
  1-2 per flip left learners at about 40% poison. Smaller meals (12 energy, 70 ticks) give about 3x more lessons per
  life.
* The plant supply is set so that a rabbit eating only the safe colour (half the plants) has the same food as before
  the colours existed. With less food, foxes died out in most changing worlds.

## Brains
`--brain rule`  hand-written rules, only the numbers evolve (the video).
`--brain nn`    recurrent neural net per creature; all weights live in the genome and evolve (neuroevolution from scratch).

The neural brain (src/brain.c, layout in src/sim.h):
* Vision: 5 contiguous egocentric rays (200 degree field, blind behind), 4 channels each: plant colour A, plant
  colour B, *an animal*, water. Value = 1 - distance/sense radius. Sight shows shapes, not identities: a rabbit, a fox
  and a deer all look like "an animal". Sense radius is still an evolving gene, so better eyes cost energy.
* Smell: five odours, each with a strength and an egocentric direction (ahead / left): fox, rabbit, deer, and the
  in-heat pheromones of the animal's own species, female and male. Body odours come from animals within the sense
  radius. The pheromones carry far: every mate-ready animal leaves scent on a coarse 40-unit grid (rebuilt each tick,
  as a deterministic parallel integer reduction), smelled from the 3x3 coarse cells around, about 60 units. Long-range
  pheromones were added because vision ends at 12 units in a world 240-400 wide, and well-fed foxes died out for lack of
  mates. Which input slot carries which odour is shuffled per island (see "Learning what the senses mean").
* Deer (`--deer N`, default 60): harmless wanderers with no brain or genes. They look like an animal and smell of deer,
  and they never matter, so animals have to learn which animal-like things do.
* Inputs (41): 20 ray values + energy, water, urge, pregnant, female + 3 per odour + taste (+1 if only a colour-A plant
  is within reach, -1 if only colour B, 0 otherwise). One inherited brain serves both sexes, and only males start a
  mating, so the brain is told which sex it is in.
* Hidden: 16 tanh units, Elman-recurrent (each unit also sees last tick's hidden state = short-term memory).
* Steering outputs: turn (tanh x 0.6 rad/tick) and speed fraction (sigmoid).
* Eat decision: each animal holds a value for each colour, Q(A) = eat_b + eat_w and Q(B) = eat_b - eat_w. With plants
  within reach it takes the better-valued colour and swallows it if that value is positive. The innate values are
  genes. Drinking and mating stay contact reflexes, and the rule brain and foxes eat whatever they reach.
* Taxis by learned value (see "Learning what the senses mean"): animals turn toward the cues they value and away from
  the cues they fear.
* 976 numbers per brain genome: 964 network weights, plus 12 instinct genes (the innate value of each cue, how strongly
  values steer, and two learning rates). Children inherit the whole brain block from one parent. Each weight mutates
  with probability 0.04 (sigma 0.15); each instinct gene with probability 0.2 (sigma 0.2), because there are few of
  them and they are decisive. Hidden state resets at birth.

Within-lifetime RL (`--learn baldwin|lamarck`). Two learners share one reward signal, each matched to its problem:
* **Eating, by value learning.** After every plant meal, the value of the colour just eaten moves toward what the meal
  actually did: `Q += eat_alpha * (reward - Q)`. This is the delta rule (Rescorla-Wagner, the classic model of
  conditioned taste aversion), so one or two bad meals make an aversion. A lesson about one colour also shifts the
  other the opposite way (`eat_split` = 0.2), because in this world exactly one colour is safe at a time. When the safe
  colour turns poisonous, the first bad meal therefore makes the other colour look worth trying. Learned values fade
  slowly back to the innate ones (`eat_forget`, time constant 1000 ticks).
  Why not a policy gradient here too: tried first, and it stalls. Its update is proportional to (choice - probability),
  so once an animal is sure it likes a colour, a poisonous meal of that colour teaches it almost nothing. A sampled
  (random) eat choice was also tried. It is re-drawn every tick an animal stands next to a plant, so "rarely" became
  "eventually": half the poison was eaten by animals that knew better. The choice is therefore greedy.
* **Steering, by policy gradient.** Reward-modulated REINFORCE with eligibility traces on the turn and speed readout,
  because where you walk pays off many ticks later. Gaussian exploration noise is added to the output pre-activations;
  each creature keeps an eligibility trace of noise x hidden activity, and learns into a per-creature delta on top of
  its inherited readout: `dW = (1 - forget) * dW + lr * (reward - baseline) * trace` every tick.

What the animal is rewarded for:
* **Homeostasis:** `drive_k` x the drop of its deficit D = |(hunger, thirst)| (homeostatic RL, Keramati & Gutkin 2014).
  This puts metabolism, dehydration, meals and drinking on one scale, and the scarcer need counts more. Before, a meal
  paid +10 and a whole drink about +3, although each buys about 400 ticks of life, and dehydration damage was missing
  from the reward entirely. Learners got better at eating and died of thirst more often.
* **Events:** `mate_reward` to both partners for a successful mating, and `-near_miss` to a rabbit a fox attacked and
  missed. The energy a mother gives her young is cancelled out (it is not a loss to learn to avoid). Death is no learning
  signal: a dead animal learns nothing more.
* Tried and dropped: potential-based shaping from the rays (credit for approaching food, water or a mate and for moving
  away from a fox). Across 6 worlds it made no measurable difference, with foxes or without.

**Forgetting** (`forget` = 0.002/tick, time constant 500 ticks): learned steering changes fade back toward the
inherited weights. Without it, the updates (mostly noise, since steering rewards are rare and late) pile up as a random
walk. In an earlier version, 4.5x fewer learners than non-learners lived to old age in rabbit-only worlds. A control
with the same exploration noise but `lr = 0` matched the non-learners exactly, so the updates, not the noise, did the
damage.

`baldwin`: the learned delta (steering and colour values) dies with the creature, so children start from the plain
genome. `lamarck`: a parent's current delta is added into the genome it passes on (the father's at conception, the
mother's at birth), so children are born knowing what their parents learned. That helps until the next flip, then
it misleads them. Knobs: `lr`, `explore`, `elig_decay`, `forget`, `drive_k`, `mate_reward`, `eat_alpha`,
`eat_split`, `eat_forget` in `params_default()`.

Stats CSV columns, besides populations, deaths and mean genes:
* `r_move` / `f_move`: the mean fraction of its top speed (speed gene) an animal actually uses (behaviour).
* `good_plant`: the colour that is safe right now (-1 before the poison starts, and in the static world).
* `meals_good` / `meals_poison`: plant meals in the interval. Their ratio is how well rabbits are doing at the
  learning task.

Hooks for a heavier RL setup: `world_observe(w,i,obs)` returns the 33-float observation. The learning reward is
`w->reward[i]` (the events) plus the homeostatic term computed in `nn_step()`. Next steps: species-shared policy
trained with PPO/DQN (actors on MPI ranks, learner rank), learning in the recurrent layers too, evolving the learning
rule itself (`eat_alpha`, `eat_split` as genes), evolving architecture. Add genes by extending the `G_*` enum and
`GENE_LO/HI`.

## Performance (measured)
Machine: Intel Core i7-1255U laptop (15 W), **2 performance cores (hyper-threaded) + 8 efficiency cores = 12 hardware
threads**, Ubuntu under WSL2, gcc 15, OpenMPI. Workload: `--preset big --brain nn --learn baldwin --rabbits 6000
--foxes 100`, 1500 ticks, best of 3 runs per point. Reproduce with `make bench && python3 tools/plot_bench.py bench`
(raw numbers in `bench/*.csv`, figure `bench/scaling.png`).

These tables were measured on an earlier version (24-input brain, 690 weights, one plant colour, slower regrowth).
Two later changes, each re-measured against the version before it in one session, interleaved:
* Smell and the learning fixes (27 inputs): per-creature throughput within noise (medians 1-3% lower), serial share
  unchanged. The scent grid is built inside the perception parallel region as an integer (fixed-point) array reduction,
  so it adds no serial work and stays bit-identical for any thread count.
* The changing world (33 inputs, 5 vision channels, two plant colours, plants regrow 70 instead of 400 ticks): at equal
  population (first 400 ticks, about 11,200 animals) about 15% fewer creature-updates per second at 1 thread (450-460k
  vs 520-550k). The bigger brain and the larger number of live plants each rabbit scans account for it. The serial share is unchanged (0.7-1% at 1 thread,
  3-5% at 10). Over longer runs the richer world also holds about twice as many animals, so a run of the same length
  takes longer.

Re-run `make bench` to refresh the tables.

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

`--preset big` = world 400, 8000 plants, 24 lakes, 1500 rabbits, 110 foxes, cap 80000 (about 0.6 GB with the neural brain).

## Presenting a run (showcase page)
    mpirun --bind-to none -np 5 ./ecosim --brain nn --learn lamarck --rabbits 4000 --foxes 100 --ticks 50000 \
        --threads 2 --record --out results                 # also writes series_rankN.csv + frames_rankN.txt
    python3 tools/stand_alone.py results ecosim_demo.html      # every world (rank) in results/ + bench/ results

`ecosim_demo.html` is one self-contained file that opens offline in any browser, with three tabs:
* **This world**: a replay of the map (animals or density, play / step / scrub) next to a plain-language summary,
  rabbit and fox populations on a shared time axis, the evolving speed or sensing gene, and the predator-prey loop.
  Hover any chart to read the numbers; click it to move the replay to that moment. Extinct periods are shaded and the
  gene line breaks there; if a species returns through MPI migration, the summary says when.
* **Compare worlds**: one row per rank (outcome, average and peak populations, gene change, cycles), sortable, with
  a suggestion of which world tells the clearest story; hover a row to highlight that world in the four overlaid
  charts, click it to open it.
* **Parallel performance** (when `bench/` exists): the measured speedups with plain-language explanations.

Keys: Space play/pause, arrow keys step, 1-9 pick a world. Light and dark themes (light reads better on a projector).
Link straight to a tab with `ecosim_demo.html#compare` or `#performance`. A single world also works:
`python3 tools/stand_alone.py results/series_rank0.csv results/frames_rank0.txt one_world.html`. To look at files
without building, open `tools/showcase.html` and drop all of a run's files onto it at once.
About 60 replay frames are recorded per run, so frame files stay small.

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