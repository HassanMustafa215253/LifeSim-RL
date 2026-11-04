/* ============================================================================
 * ecosystem_main.c
 *
 * PDC ecosystem simulation -- entry point.
 *
 *   ecosystem_sim.c     -- pure simulation: terrain/perception, the RL
 *                           observation/policy/action pipeline, eating,
 *                           drinking, stats, reward. No raylib.
 *   ecosystem_render.c  -- all raylib drawing.
 *
 * RL PIPELINE PER TICK: for each living species, we
 *   1. species_decide_action()  -- build an Observation (lock-free, reads
 *                                   a frozen per-tick snapshot -- see
 *                                   world_snapshot_capture below), run it
 *                                   through species.policy (every species
 *                                   defaults to policy_rl: one neural net
 *                                   PER KIND, shared by every individual of
 *                                   that kind and learning online from
 *                                   scratch -- see ecosystem_sim.c), apply
 *                                   the resulting Action.
 *   2. species_try_drink() / species_try_graze() / species_try_eat() --
 *                                   the actual environment transition:
 *                                   drink from the lake, graze a nearby
 *                                   GrassPatch (trophic 2), or eat prey
 *                                   (trophic 3) -- with success flags.
 *   3. species_apply_tick_stats() -- hunger/thirst rise, starvation, aging.
 *   4. species_compute_reward() -- turns the before/after snapshot + the
 *                                   success flags into a scalar reward.
 *   5. species_rl_feedback()    -- pushes that reward as part of a
 *                                   transition into the individual's kind's
 *                                   shared replay buffer and triggers a
 *                                   minibatch training step against that
 *                                   kind's target network (see
 *                                   ecosystem_sim.c).
 *   6. rl_log_transition()      -- optionally appended to a CSV file too,
 *                                   e.g. for offline analysis (`argv[1]`).
 * Steps 1-4 are exactly the reset/step/reward loop of a Gym/PettingZoo-
 * style environment; step 5 is that environment's online training step.
 *
 * EPISODES: an episode ends after MAX_EPISODE_TICKS ticks (see
 * ecosystem_types.h), matching Gym/PettingZoo's `max_episode_steps` /
 * `max_cycles`. When it ends, the whole world (species positions,
 * obstacles, stats, memory) is reseeded and reset, and a fresh episode
 * begins -- this is what makes the simulation usable as a training loop
 * instead of a single indefinitely-running scene.
 *
 * RENDERING VS. SIMULATION RATE, SMOOTH MOVEMENT, and THREADING NOTES are
 * unchanged from before -- see the comments inside the parallel region
 * below.
 *
 * Build (Linux):
 *   gcc -Wall -Wextra -O2 -fopenmp \
 *       ecosystem_main.c ecosystem_sim.c ecosystem_render.c genann.c \
 *       -o ecosystem_raylib -lraylib -lGL -lm -lpthread -ldl -lrt -lX11
 *
 * Build (Windows, MSYS2 UCRT64 shell):
 *   pacman -S mingw-w64-ucrt-x86_64-raylib
 *   gcc -Wall -Wextra -O2 -fopenmp \
 *       ecosystem_main.c ecosystem_sim.c ecosystem_render.c genann.c \
 *       -o ecosystem_raylib.exe -lraylib -lopengl32 -lgdi32 -lwinmm
 *
 * Build (macOS, Homebrew):
 *   brew install raylib
 *   gcc -Wall -Wextra -O2 -Xpreprocessor -fopenmp \
 *       ecosystem_main.c ecosystem_sim.c ecosystem_render.c genann.c \
 *       -o ecosystem_raylib -lraylib -lomp \
 *       -framework CoreVideo -framework IOKit -framework Cocoa \
 *       -framework GLUT -framework OpenGL
 *
 * genann.c/genann.h (vendored, zlib license, https://github.com/codeplea/genann)
 * is the "premade library" behind policy_rl's neural networks -- a tiny,
 * dependency-free feedforward net + backprop implementation in plain C.
 * Every individual's learned weights are saved to RL_WEIGHTS_FILE on clean
 * shutdown and reloaded on the next run, so learning accumulates across
 * separate program runs, not just across episodes within one run.
 *
 * Run:
 *   ./ecosystem_raylib                     (no trajectory logging)
 *   ./ecosystem_raylib trajectories.csv    (logs every decision to CSV)
 *   Drag the "Tick delay" slider to slow down or speed up the simulation.
 *   Close the window (or press ESC) to end.
 * ============================================================================
 */

#ifndef _WIN32
    #define _POSIX_C_SOURCE 200809L
#endif

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>
#include "raylib.h"
#include "ecosystem_types.h"
#include "ecosystem_sim.h"
#include "ecosystem_render.h"

static Environment g_env;
static Species     g_species[NUM_SPECIES];

/* Reseeds obstacles + every species (position, stats, memory, policy) and
 * resets the tick counter -- the RL "reset()" for a fresh episode. Only
 * ever called from the master thread, inside a barrier-guarded section so
 * every other thread observes a fully-reset world before reading it again. */
/* Ctrl+C in the terminal used to kill the process before the weights were
 * written. Now it only sets this flag; the main loop sees it, exits cleanly
 * through the normal barrier path, and species_rl_shutdown_and_save() runs. */
static volatile sig_atomic_t g_interrupted = 0;
static void on_sigint(int sig) { (void)sig; g_interrupted = 1; }

#define AUTOSAVE_EVERY_EPISODES 10   /* also write rl_weights.dat every N episodes */

/* --eval: watch the trained network with NOTHING changing on disk -- no
 * learning, no autosave, no save on exit (rl_weights.dat stays untouched),
 * greedy actions unless --epsilon is given. Stats go to episode_stats_eval.csv. */
static int   g_eval     = 0;
static int   g_have_eps = 0;
static float g_eval_eps = 0.0f;

static void start_new_episode(int episode_num, unsigned int *world_seed) {
    *world_seed = (*world_seed) * 2654435761u + 1u;
    environment_init(&g_env, world_seed);
    species_init_all(g_species, NUM_SPECIES, &g_env, *world_seed);
    /* applied AFTER species_init_all: the first call loads the weights file,
     * whose stored epsilon would otherwise override ours (same order as the
     * headless trainer) */
    if (g_eval) { rl_set_learning(0); rl_set_epsilon(g_have_eps ? g_eval_eps : 0.0f); }
    log_event("Episode %d started (epsilon=%.2f)", episode_num, rl_get_epsilon());
}

/* Appends one row per finished episode to episode_stats.csv and updates the
 * on-screen summary. Master thread only, called just before the reset while
 * the finished episode's Species data is still intact.
 *   avg_life  = mean ticks each animal stayed alive (higher = learning to
 *               find water/food), survivors = alive at the last tick,
 *   drinks/meals = total successful drinks / grazes+kills, avg_reward =
 *               mean cumulative reward per animal. */
static void record_episode_stats(int episode_num, int ticks) {
    double life = 0.0, reward = 0.0, prey_life = 0.0, pred_life = 0.0;
    int survivors = 0, drinks = 0, meals = 0, n_prey = 0, n_pred = 0;
    for (int i = 0; i < NUM_SPECIES; i++) {
        if (g_species[i].trophic_level >= 3) { pred_life += g_species[i].age; n_pred++; }
        else                                  { prey_life += g_species[i].age; n_prey++; }
        life   += g_species[i].age;
        reward += g_species[i].episode_reward;
        survivors += g_species[i].alive;
        drinks += g_species[i].drinks;
        meals  += g_species[i].meals;
    }
    double avg_life = life / NUM_SPECIES, avg_reward = reward / NUM_SPECIES;
    prey_life = n_prey ? prey_life / n_prey : 0.0;
    pred_life = n_pred ? pred_life / n_pred : 0.0;

    g_last_episode = episode_num; g_last_avg_life = (float)avg_life;
    g_last_survivors = survivors; g_last_drinks = drinks; g_last_meals = meals;

    const char *stats_file = g_eval ? "episode_stats_eval.csv" : "episode_stats.csv";
    FILE *f = fopen(stats_file, "r");
    int need_header = (f == NULL);
    if (f) fclose(f);
    f = fopen(stats_file, "a");
    if (f) {
        if (need_header) fprintf(f, "episode,epsilon,ticks,avg_life,prey_life,predator_life,survivors,drinks,meals,avg_reward\n");
        fprintf(f, "%d,%.3f,%d,%.2f,%.2f,%.2f,%d,%d,%d,%.3f\n", episode_num, rl_get_epsilon(), ticks,
                avg_life, prey_life, pred_life, survivors, drinks, meals, avg_reward);
        fclose(f);
    }
    printf("Episode %d: eps=%.2f life=%.1f (prey %.1f, predators %.1f) survivors=%d drinks=%d meals=%d avg_reward=%.2f\n",
           episode_num, rl_get_epsilon(), avg_life, prey_life, pred_life, survivors, drinks, meals, avg_reward);
}

int main(int argc, char **argv) {
    unsigned int world_seed = (unsigned int)time(NULL);

    /* Optional: `./ecosystem_raylib trajectories.csv` records every
     * species' (observation, action, reward) each tick to a CSV, ready to
     * train a policy offline. Omit the argument to run with no logging. */
    /* Flags: --eval (frozen network, nothing saved), --epsilon X (exploration
     * rate to use with --eval, default 0). The first non-flag argument is the
     * trajectory log path as before. */
    const char *log_path = NULL;
    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i], "--eval")) g_eval = 1;
        else if (!strcmp(argv[i], "--epsilon") && i + 1 < argc) { g_eval_eps = (float)atof(argv[++i]); g_have_eps = 1; }
        else if (argv[i][0] != '-' && !log_path) log_path = argv[i];
        else { fprintf(stderr, "unknown option %s (usage: ecosystem_raylib [--eval] [--epsilon X] [trajectory.csv])\n", argv[i]); return 1; }
    }
    if (log_path) rl_log_open(log_path);

    signal(SIGINT, on_sigint);

    int episode = 1;
    start_new_episode(episode, &world_seed);

    /* InitWindow (inside render_init) MUST be called on this thread -- the
     * same thread that will later run every drawing call inside
     * #pragma omp master. */
    render_init();

    int   tick          = 0;
    int   should_close  = 0;
    int   do_tick       = 0;
    int   do_reset       = 0;    /* set by master when an episode boundary is hit */
    float tick_accum_ms = 0.0f;
    float move_dt       = 0.0f;   /* simulated seconds to glide this frame (set by master) */
    int   do_draw       = 1;      /* master: draw this iteration? (always, except in turbo) */
    double last_draw_t  = 0.0;
    double rate_t0      = 0.0;    /* for the ticks/sec readout */
    int    rate_ticks   = 0;

    #pragma omp parallel num_threads(NUM_SPECIES)
    {
        int      id   = omp_get_thread_num();
        Species *self = &g_species[id];

        /* NOTE: `for (;;)` + a break AFTER the barrier, not `while (!should_close)`.
         * With the while-condition, a slow thread could re-read should_close
         * after the master had already set it in the next iteration, leave the
         * loop early, and never reach the barrier -- deadlocking the master (the
         * hang on window close, and why rl_weights.dat was never written). */
        for (;;) {

            /* --- Phase 1 (master only): is this frame a sim tick? --- */
            #pragma omp master
            {
                if (WindowShouldClose() || g_interrupted) should_close = 1;

                if (g_turbo) {
                    /* TURBO: one full tick per iteration, no waiting on the
                     * tick delay and no vsync. Each animal glides a whole
                     * tick's worth of distance per tick (same distance as
                     * at any slider setting), so behaviour is unchanged --
                     * only the wall-clock speed differs. */
                    move_dt = TICK_SIM_SECONDS;
                    do_tick = 1;
                    tick_accum_ms = 0.0f;
                    world_snapshot_capture(g_species, NUM_SPECIES, &g_env);
                } else {
                    float frame_ms = GetFrameTime() * 1000.0f;
                    tick_accum_ms += frame_ms;

                    /* Glide by the fraction of a tick this frame covers, so the
                     * distance travelled per tick is independent of the slider. */
                    float frac = frame_ms / (float)g_tick_delay_ms;
                    if (frac > 1.0f) frac = 1.0f;
                    move_dt = frac * TICK_SIM_SECONDS;
                    do_tick = 0;
                    if (tick_accum_ms >= (float)g_tick_delay_ms) {
                        tick_accum_ms -= (float)g_tick_delay_ms;
                        do_tick = 1;
                        /* Freeze this tick's world state once, single-threaded,
                         * BEFORE any species' thread is released to decide/act
                         * -- this is what lets species_decide_action run with
                         * no lock at all (see world_snapshot_capture's doc
                         * comment in ecosystem_sim.h). */
                        world_snapshot_capture(g_species, NUM_SPECIES, &g_env);
                    }
                }
            }
            #pragma omp barrier
            if (should_close) break;

            /* --- Phase 2a (tick-rate): the RL step, per species --- */
            if (do_tick && self->alive) {
                Observation obs;
                Action      act;
                species_decide_action(self, &g_env, NUM_SPECIES, &obs, &act);

                StatSnapshot before = species_snapshot(self);
                int drank  = species_try_drink(self, &g_env);
                int grazed = species_try_graze(self, &g_env);   /* trophic 2: eats from a GrassPatch */
                int ate    = species_try_eat(self, g_species, NUM_SPECIES); /* trophic 3: eats trophic 2 */
                species_apply_tick_stats(self);

                if (drank) self->drinks++;
                if (ate || grazed) self->meals++;
                float reward = species_compute_reward(&before, self, ate || grazed, drank);
                self->episode_reward += reward;
                species_rl_feedback(self, reward);
                rl_log_transition(tick, self, &obs, &act, reward);
            }

            /* --- Phase 2b (frame-rate): glide toward the current heading
             * every frame, independent of tick rate --- */
            if (self->alive) {
                species_advance(self, &g_env, move_dt);
            }

            #pragma omp barrier

            /* --- Phase 3 (master only): draw, then check episode end --- */
            #pragma omp master
            {
                if (do_tick) {
                    /* every thread has finished this tick: hand the -10 death
                     * penalty to anyone who was eaten (see the doc comment) */
                    species_rl_flush_deaths(g_species, NUM_SPECIES);
                    tick++; rate_ticks++; environment_regrow_patches(&g_env);
                }

                /* ticks/sec readout, refreshed once a second */
                double now = GetTime();
                if (now - rate_t0 >= 1.0) {
                    g_ticks_per_sec = (int)((double)rate_ticks / (now - rate_t0) + 0.5);
                    rate_ticks = 0;
                    rate_t0 = now;
                }

                /* Normal mode draws every iteration (SetTargetFPS paces it).
                 * Turbo draws only ~60x/s so drawing doesn't throttle ticks. */
                do_draw = !g_turbo || (now - last_draw_t >= 1.0 / 60.0);
                if (do_draw) { draw_frame(&g_env, g_species, NUM_SPECIES, tick); last_draw_t = now; }

                do_reset = 0;
                if (do_tick) {
                    /* End the episode at the tick limit OR as soon as every
                     * animal is dead -- ticking an empty world teaches
                     * nothing and just burns wall-clock time. */
                    int alive_count = 0;
                    for (int i = 0; i < NUM_SPECIES; i++) alive_count += g_species[i].alive;
                    if (tick >= MAX_EPISODE_TICKS || alive_count == 0) {
                        log_event("Episode %d ended at tick %d (%d alive)", episode, tick, alive_count);
                        record_episode_stats(episode, tick);
                        do_reset = 1;
                    }
                }
            }
            #pragma omp barrier

            /* Every thread must finish reading `self` for this frame
             * before the master overwrites the whole species array. */
            #pragma omp master
            {
                if (do_reset) {
                    episode++;
                    rl_end_episode();   /* decay exploration between episodes, not before the first */
                    if (!g_eval && episode % AUTOSAVE_EVERY_EPISODES == 0) rl_save_weights();
                    start_new_episode(episode, &world_seed);
                    tick = 0;
                    tick_accum_ms = 0.0f;
                }
            }
            #pragma omp barrier
        }
    }

    rl_log_close();
    species_rl_shutdown_and_save();   /* persist learned weights to RL_WEIGHTS_FILE */
    render_close();
    return 0;
}
