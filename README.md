# Ecosim

A predator--prey evolution simulator written in C, using **OpenMP** for
parallelism within each world and **MPI** for running independent worlds
across processes.

Ecosim models rabbits, foxes, inherited traits, mutation, mate choice,
gestation costs, and a changing food environment. Animals can use either
a hand-written rule-based controller or an evolved recurrent neural
network. Neural animals can also learn during their lifetimes through
reinforcement-learning mechanisms.

The changing environment gives learning a purpose: plants have two
colours, and the poisonous colour changes over time. Animals cannot rely
on a permanently correct genetic preference; they must learn from
experience.

## Contents

-   [Build and run](#build-and-run)
-   [Command-line options](#command-line-options)
-   [Simulation model](#simulation-model)
-   [Brains and learning](#brains-and-learning)
-   [Parallel execution](#parallel-execution)
-   [Output and analysis](#output-and-analysis)
-   [Saving and resuming](#saving-and-resuming)
-   [Implementation notes](#implementation-notes)

## Build and run

On WSL or Ubuntu, install the compiler and MPI dependencies:

``` bash
sudo apt install build-essential libopenmpi-dev openmpi-bin
```

Build the MPI + OpenMP version:

``` bash
make
```

Build the OpenMP-only version (no MPI dependency):

``` bash
make serial
```

### Run examples

Run one world using the serial executable and all available OpenMP
threads:

``` bash
./ecosim_serial --ticks 20000
```

Run two independent worlds, with four threads per world:

``` bash
OMP_NUM_THREADS=4 mpirun --bind-to none -np 2 ./ecosim --ticks 20000
```

Run three worlds that exchange migrants every 100 ticks:

``` bash
OMP_NUM_THREADS=2 mpirun --bind-to none -np 3 ./ecosim --migrate-every 100
```

`--bind-to none` prevents OpenMPI from pinning each MPI process to a
single core, which could otherwise cause all OpenMP threads belonging to
that process to compete for the same core. The total requested thread
count is:

``` text
MPI ranks × OpenMP threads per rank
```

If this exceeds the available CPU cores, use `--oversubscribe` with
`mpirun`.

### Preferred simulation command

For a larger run using the neural brain with Lamarckian learning, five MPI
worlds, and two OpenMP threads per world, use:

```bash
mpirun --bind-to none -np 5 ./ecosim \\
    --preset big \\
    --brain nn \\
    --learn lamarck \\
    --rabbits 3000 \\
    --foxes 100 \\
    --ticks 100000 \\
    --threads 2 \\
    --checkpoint-every 5000 \\
    --save-pop runs/pop \\
    --out results \\
    --record
```

This configuration requests **5 MPI ranks × 2 OpenMP threads = 10 threads**
in total. It runs each world with the `big` preset, records replay data,
writes output under `results/`, and periodically checkpoints the population
every 5,000 ticks.

### Useful development commands

``` bash
make check
make bench
python3 tools/plot_bench.py bench
bash tools/learn_exp.sh
```

-   `make check` runs correctness checks, including thread-count
    determinism, checkpoint round trips, and MPI migration/shutdown
    tests.
-   `make bench` runs performance benchmarks and writes CSV files under
    `bench/`.
-   `tools/plot_bench.py` plots benchmark results.
-   `tools/learn_exp.sh` runs the learning experiment configured by that
    script. Its results should be treated as experiment output, not as
    permanent project constants.

## Command-line options

Run:

``` bash
./ecosim --help
```

The main options are:

  -----------------------------------------------------------------------
  Option                              Purpose
  ----------------------------------- -----------------------------------
  `--ticks N`                         Number of simulation ticks

  `--seed N`                          Random seed

  `--brain rule\|nn`                  Select the rule-based or neural
                                      controller

  `--learn off\|baldwin\|lamarck`     Select the learning and inheritance
                                      mode

  `--env changing\|static`            Select the changing or static plant
                                      environment

  `--env-start N`                     Tick at which the changing
                                      environment begins

  `--preset big`                      Use the larger built-in world
                                      preset

  `--rabbits N` / `--foxes N`         Set initial rabbit and fox
                                      populations

  `--threads N`                       Set OpenMP threads per MPI rank

  `--out DIR`                         Set the output directory

  `--record`                          Record replay data

  `--save-pop`                        Save the population

  `--checkpoint-every N`              Set the checkpoint interval

  `--load-pop FILE`                   Load a saved population

  `--time-limit N`                    Set a run time limit

  `--migrate-every N`                 Set the interval between migration
                                      events

  `--migrate-k N`                     Set the number of migrants
                                      exchanged

  `--no-migration`                    Disable migration

  `--profile`                         Print timing information

  `--quiet`                           Reduce console output
  -----------------------------------------------------------------------

World dimensions, plant and lake counts, energy costs, mutation
settings, learning parameters, and population limits are configured in
`params_default()` in `src/world.c`. Foxes are present from the
beginning of a run.

## Simulation model

### Species and environment

-   **Rabbits** forage, drink, avoid predators, and reproduce.
-   **Foxes** hunt rabbits, drink, and reproduce.
-   **Deer** are harmless wandering animals. They have no brain or
    evolving genes; they provide an animal-like visual and a distinct
    smell that other animals can learn to ignore.

The world contains water, lakes, and plants of two colours. Plants
regrow after being eaten.

In the default **changing** environment:

-   One plant colour provides `+12` energy; the other is poisonous and
    costs `4` energy.
-   The poisonous colour changes at random intervals averaging 1,000
    ticks (individual intervals range from 500 to 1,500 ticks).
-   The first 5,000 ticks are a warm-up period in which both colours are
    edible. This allows populations to develop before poison is
    introduced.
-   Each MPI rank has its own deterministic environment-change schedule.

The **static** environment is a control condition in which both plant
colours remain edible.

### Inherited traits and reproduction

The main evolving traits include:

-   Movement speed
-   Sense radius
-   Reproductive urge
-   Gestation length
-   Male desirability

Offspring inherit genes through per-gene crossover and Gaussian
mutation. Energy use includes a base cost and additional costs
associated with speed, sensing, and pregnancy. Shorter gestation
produces weaker newborns.

Reproduction has energy requirements. Mothers pay the energy cost of
newborns, and animals must meet minimum energy conditions to conceive.
Male desirability also has an upkeep cost.

### Tick processing

Each tick is divided into phases:

1.  Animals perceive the current world and choose actions.
2.  Animals move, metabolise energy, and age.
3.  A serial, index-ordered resolution phase handles interactions such
    as eating, kills, mating, and births.

The rule-based controller uses a priority system: rabbits flee from
foxes first, then animals respond to their strongest hunger, thirst, or
mating drive. If the strongest drive has no visible target, another
sufficiently strong need with a visible target can be served.

Eating, drinking, and mating at contact are handled by shared
interaction rules.

## Brains and learning

Choose a controller with `--brain`:

### Rule-based controller

``` bash
--brain rule
```

A hand-written behavioural system. The numerical traits still evolve,
but the decision rules are predefined.

### Recurrent neural controller

``` bash
--brain nn
```

Each creature has its own recurrent neural network. Its weights are part
of its inherited genome and evolve through mutation and selection.

The current neural controller includes:

-   **Vision:** five egocentric rays covering a 200-degree field of
    view. Each ray detects plant colour A, plant colour B, animals, and
    water. Visual input identifies an animal only as an animal, not as a
    species.
-   **Smell:** five odour types---fox, rabbit, deer, and the two in-heat
    pheromones of the animal's own species. Odours include strength and
    direction information.
-   **Pheromones:** mate-ready animals leave scent on a coarse spatial
    grid, allowing potential mates to be detected beyond normal vision
    range.
-   **Internal state:** energy, water, reproductive urge, pregnancy,
    sex, and plant taste information.
-   **Memory:** 16 recurrent hidden units retain information from the
    previous tick.
-   **Outputs:** steering direction and movement speed.

The network has 41 inputs and 16 recurrent hidden units. Its inherited
brain genome contains 976 values: 964 network weights and 12
instinct-related genes. Hidden state is reset when an animal is born.

### Learning modes

Learning is enabled with `--learn`:

  -----------------------------------------------------------------------
  Mode                                Behaviour
  ----------------------------------- -----------------------------------
  `off`                               No within-lifetime learning.
                                      Behaviour is determined by
                                      inherited genes and network
                                      weights.

  `baldwin`                           Animals learn during life, but
                                      learned changes are not passed to
                                      offspring.

  `lamarck`                           Learned changes are incorporated
                                      into the genome passed to
                                      offspring.
  -----------------------------------------------------------------------

The neural learning system has three related parts:

1.  **Plant-colour preference:** after eating, an animal updates its
    estimate of the value of that plant colour based on the meal's
    outcome. This allows it to develop an aversion to a colour that
    becomes poisonous.
2.  **Cue learning and attention:** animals learn what odours and
    environmental cues predict. A cue's value changes according to
    prediction error; attention increases for informative cues and
    decreases for cues that provide little information.
3.  **Steering:** an actor-critic-style update adjusts movement in
    response to learned cue values and rewards. Learned steering changes
    gradually fade toward inherited weights.

The reward signal combines changes in hunger and thirst deficits with
relevant events, such as successful mating, a missed attack, or an alarm
from a nearby attack. Death itself is not a learning signal.

The two inheritance modes have different consequences:

-   In **Baldwin** learning, learned preferences and steering changes
    disappear when the animal dies. Offspring inherit the genome, not
    the parent's learned state.
-   In **Lamarck** learning, learned changes are incorporated into the
    inherited brain. This can help offspring when the environment
    remains similar, but can also pass on outdated information after an
    environmental change.
-   Migrants carry their learned state to another MPI rank. Because
    odour input slots are permuted between islands, a migrant may
    initially interpret unfamiliar scent channels incorrectly.

Learning parameters---including learning rates, discount factors,
attention, habituation, surprise adaptation, and fear responses---are
defined in `params_default()` in `src/world.c`.

## Parallel execution

Ecosim uses two levels of parallelism.

### OpenMP: parallel work within a world

Each world uses OpenMP for independent animal updates. The spatial grid
is used to limit nearby-object searches.

The main parallel phases are:

-   Perception and action selection: reads a frozen world state and
    writes each animal's own action data.
-   Movement, metabolism, and ageing: updates each animal's own state.

Interactions that could cause conflicts---such as eating, kills, mating,
and births---are resolved serially in a fixed index order. This design
avoids write races and makes results deterministic across OpenMP thread
counts for the same seed and configuration.

Small loops are kept serial when the overhead of starting parallel work
would outweigh the benefit. The movement phase uses dynamic scheduling
to better distribute work when thread speeds differ.

### MPI: independent worlds

Each MPI rank runs its own world with its own random seed. By default,
ranks are independent replicates.

With migration enabled, ranks form a ring. At each migration interval, a
rank sends a configurable number of randomly selected creatures to the
next rank. Migrants carry their genomes and relevant individual state,
including learned state when applicable.

Migration requires ranks to remain synchronised. At migration points,
ranks coordinate shutdown so that a signal or time limit on one rank
does not leave another rank waiting indefinitely.

MPI calls are made only by the master thread of each rank
(`MPI_THREAD_FUNNELED`).

## Output and analysis

A run writes its output to the directory specified by `--out`.

Depending on the selected options, output can include:

-   Population and simulation statistics in `stats_rankN.csv`
-   Neural-brain diagnostics in `brain_rankN.csv`
-   Replay time series and frame data when recording is enabled
-   Saved population or checkpoint files

### Statistics

In addition to population counts, deaths, and average inherited traits,
the statistics CSV includes:

  -----------------------------------------------------------------------
  Column                              Meaning
  ----------------------------------- -----------------------------------
  `r_move` / `f_move`                 Average fraction of each species'
                                      maximum speed actually used

  `good_plant`                        Currently safe plant colour; `-1`
                                      before poison is introduced or in
                                      the static environment

  `meals_good` / `meals_poison`       Counts of safe and poisonous plant
                                      meals during the reporting interval
  -----------------------------------------------------------------------

### Neural diagnostics

`brain_rankN.csv` records neural-brain behaviour and learned cue values
at statistics intervals. It includes, by species and odour:

-   `_innate`: inherited cue value
-   `_value`: combined innate and learned cue value
-   `_attn`: attention assigned to the cue
-   `_toward`: whether movement tends toward or away from the cue

It also records learning-rate factors, taxis strength, and the recent
surprise factor.

Plot these diagnostics with:

``` bash
python3 tools/plot_senses.py off=DIR baldwin=DIR lamarck=DIR
```

### Replay showcase

To record a run and generate a self-contained HTML showcase:

``` bash
mpirun --bind-to none -np 5 ./ecosim \
    --brain nn --learn lamarck \
    --rabbits 4000 --foxes 100 \
    --ticks 50000 --threads 2 \
    --record --out results

python3 tools/stand_alone.py results ecosim_demo.html
```

The generated HTML file can be opened offline in a browser. It includes:

-   **This world:** a replay of the map in which every plant is drawn
    green (food) or violet (poisonous right now) and swaps colour at
    each switch; a timeline strip of the poison periods that jumps the
    replay when clicked; population charts; the poisonous share of the
    rabbits' meals (their learning curve); causes of death; trait trends;
    and a summary of the run.
-   **Compare worlds:** a comparison of the MPI ranks in the run,
    including how much poison each world's rabbits ate.
-   **Parallel performance:** benchmark charts when benchmark data is
    available.

Use the space bar to play or pause, the arrow keys to step through the
replay, and number keys 1--9 to select a world. The page can also be
opened directly at a tab using `#compare` or `#performance`.

The showcase reads `stats_rankN.csv` when it exists (it also has the
poison, meal and death counts) and otherwise `series_rankN.csv`. Plants
are drawn individually only for runs recorded with the current build;
older frame files show a plant-density grid instead.

To generate a showcase from a single world's CSV and frame files:

``` bash
python3 tools/stand_alone.py results/stats_rank0.csv \
    results/frames_rank0.txt one_world.html
```

For a browser-based viewer without generating a new showcase, open
`tools/showcase.html` and drop the run's files onto the page.

## Saving and resuming

Population saves preserve living creatures and the state needed to
continue a run. This includes body state, inherited genes and neural
weights, pregnancy-related inherited data, neural hidden state, learning
traces and learned changes, as well as world state such as plants,
lakes, and the random-number generator.

Use `--save-pop`, `--checkpoint-every`, and `--load-pop` to control
saving and resuming. Check `./ecosim --help` for the exact arguments
supported by the current build.

## Implementation notes

-   **Source files:** the main simulation parameters are in
    `src/world.c`; neural-network implementation is in `src/brain.c`;
    shared structures and brain layout are in `src/sim.h`.
-   **Determinism:** `make check` tests that results are identical
    across OpenMP thread counts and checks checkpoint and MPI migration
    behaviour.
-   **Performance:** hardware, population size, brain type, and
    environment complexity all affect throughput. Run `make bench` on
    the target machine to obtain current measurements rather than
    relying on benchmark figures from an earlier build.
-   **Model limitations:** this is an experimental simulation, not a
    biologically complete ecosystem model. Behavioural rules and
    learning mechanisms are simplified abstractions.
