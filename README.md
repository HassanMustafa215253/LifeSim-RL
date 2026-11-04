# Ecosystem RL simulation

Animals (rabbits, deer, foxes, wolves, hawks) learn online with Q-learning. One
network per kind, shared by all animals of that kind, saved to `rl_weights.dat`.

## Build
GUI (needs raylib):
    gcc -O2 -fopenmp ecosystem_main.c ecosystem_sim.c ecosystem_render.c genann.c -o ecosystem_raylib -lraylib -lm
Headless trainer (no window, no raylib):
    gcc -O2 -fopenmp ecosystem_headless.c ecosystem_sim.c genann.c -o ecosystem_headless -lm
(On Windows/MinGW add the usual raylib link libs: -lopengl32 -lgdi32 -lwinmm.)

## GUI
- **T** toggles turbo (ignores the tick delay, shows ticks/s). The slider sets the tick delay.
- Closing the window or pressing Ctrl+C in the terminal saves the weights; they are also
  autosaved every 10 episodes. Each finished episode appends a row to `episode_stats.csv`.
- If `rl_weights.dat` was made by an older version of the code it is ignored automatically
  (`RL_WEIGHTS_VERSION` in `ecosystem_types.h`). Delete it any time to start from scratch.

## Train fast, then check they learned
    ./ecosystem_headless --episodes 500                       # trains, saves weights
    ./ecosystem_headless --eval --episodes 100                # frozen trained network
    ./ecosystem_headless --eval --epsilon 1 --episodes 100    # random baseline
The headless output splits prey from predators: prey life, drinks per prey, the share of prey
deaths caused by predators (the rest are thirst/hunger), predator life and meals per predator.
Learning shows up as more drinks per prey and longer predator life; average life alone can stay
flat because predators live by eating prey.

## Main knobs (`ecosystem_types.h`)
| Setting | Meaning |
|---|---|
| `NUM_RABBITS`, `NUM_DEER`, `NUM_FOXES`, `NUM_WOLVES`, `NUM_HAWKS` | population. Default is 18 prey : 4 predators; the old 14 : 12 starved everyone (see the comment in `ecosystem_types.h`). Changing them needs a rebuild; old weights still load (network inputs are unchanged) |
| `RL_WALL_SENSE` | 1 = animals perceive the nearest world edge, 0 = off. Effect was small in tests; kept on |
| `MAX_EPISODE_TICKS` | episode length (also ends early when everyone is dead) |
| `LAKE_RANDOMIZE` | re-roll the lake every episode (0 = fixed lake) |
| `EAT_RANGE` | predator kill radius |
| `RL_SHAPING_K`, `RL_FEAR_K` | reward-shaping strength for water/food seeking and prey fear; set both to 0 for pure environment reward |
| `RL_LEARNING_RATE`, `RL_REPLAY_BATCH`, `RL_REPLAY_CAPACITY` | learning speed / stability / memory |
| `RL_HIDDEN_NEURONS` | neurons per hidden layer (32 now). 128 learned a bit better in a 150-episode test but trains ~7x slower; saved weights record the network shape, so changing it starts fresh automatically |
| `RL_EPSILON_DECAY` | how quickly random exploration fades per episode |

## Using many cores (without changing how it learns)
One training run is inherently sequential: all animals of a kind update one shared network, one replay
sample after another, so extra cores cannot speed up a single run without changing the learning rule.
Spend spare cores on independent runs instead (hyperparameter sweeps, several seeds, longer runs):
    ./sweep_parallel.sh 128 300 "0.005 0.01 0.02" "1 2 3 4 5 6 7 8 9 10"
It runs one headless trainer per core and prints mean reward per learning rate across seeds, with the
min..max spread. Compare settings on the seed average, not on a single seed: run-to-run variation is large.

## Watching the trained network in the GUI without changing it
    ./ecosystem_raylib --eval                  # frozen network, greedy actions
    ./ecosystem_raylib --eval --epsilon 0.05   # same, with a little exploration
In `--eval` mode nothing is learned and `rl_weights.dat` is never written (no autosave, no save on exit).
Episode stats go to `episode_stats_eval.csv` so your training log stays clean. A trajectory log path can
still be given as a normal argument. Without `--eval` the GUI keeps training and saving as before.
