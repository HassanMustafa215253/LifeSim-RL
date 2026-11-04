#ifndef ECOSYSTEM_SIM_H
#define ECOSYSTEM_SIM_H

#include <stdio.h>
#include "ecosystem_types.h"

/* ============================================================================
 * ecosystem_sim.h
 *
 * Pure simulation logic: terrain, perception, species behaviour, stats,
 * and the RL observation/action/reward pipeline. No raylib.
 *
 * THE RL PIPELINE, per species, per tick (see species_decide_action):
 *
 *     Environment  --\
 *     other Species ---> species_build_observation() --> Observation
 *                                                             |
 *                                                             v
 *                                                s->policy(obs, s->policy_data)
 *                                                             |
 *                                                             v
 *                                                          Action
 *                                                             |
 *                                                             v
 *                                              species_apply_action() --> sets
 *                                              s->move_angle / s->speed_scale
 *
 * species_advance() (called every render frame, not just every tick) then
 * turns that heading+speed into actual motion. Everything left of
 * `species_apply_action` is perception; everything right of it is
 * physics. A trained policy only ever replaces `s->policy`.
 * ============================================================================
 */

/* --- small numeric helpers (used by sim + render) ------------------------ */
int          clampi(int v, int lo, int hi);
float        clampf(float v, float lo, float hi);
unsigned int xorshift32(unsigned int *seed);
float        randf(unsigned int *seed);      /* uniform float in [0, 1) */

/* --- event log (rendered in the side panel by ecosystem_render.c) -------- */
extern char g_log[LOG_LINES][128];
extern int  g_log_count;
void        log_event(const char *fmt, ...);

/* --- terrain: lake rectangle + obstacles + grass patches, continuous
 * coordinates -------------------------------------------------------------- */
/* Consumes randomness from *seed (advances it) to scatter obstacles and
 * grass patches (patches spawn full, at GRASS_PATCH_MAX_FOOD). */
void  environment_init(Environment *env, unsigned int *seed);
int   point_in_lake(const Environment *env, float x, float y);
float dist_to_lake(const Environment *env, float x, float y);
/* True if nothing in `env->obstacles` blocks the straight segment between
 * the two points. This is what makes "visible" mean something more than
 * "within radius". */
int   has_line_of_sight(const Environment *env, float x0, float y0, float x1, float y1);
/* Regrows every patch by its regrow_rate, clamped to max_amount. Call
 * exactly once per tick (not once per species!) -- patches are shared
 * world state, so ecosystem_main.c calls this from the master thread. */
void  environment_regrow_patches(Environment *env);

/* Freezes a read-only copy of every species' x/y/trophic_level/alive and
 * every patch's food level for the WHOLE tick's perception to read (see
 * species_build_observation) -- this is what lets building an Observation
 * and running a policy's network happen with no lock at all, even though
 * position/alive/food-level are all things other threads mutate mid-tick.
 * Call exactly once per tick, single-threaded, BEFORE releasing any
 * species' thread to decide/act this tick -- ecosystem_main.c calls this
 * from the master thread, before the barrier that starts the tick. */
void  world_snapshot_capture(const Species species[], int count, const Environment *env);

/* --- species lifecycle --------------------------------------------------- */
/* `seed` makes a whole episode's initial spawn points AND obstacle layout
 * (via environment_init, called separately) reproducible -- pass the same
 * seed to get the same episode, the way Gym/PettingZoo's `reset(seed=...)`
 * does. Every species is wired to `policy_rl` by default; assign a
 * different `species[i].policy` afterwards to swap in something else. */
void species_init_all(Species species[], int count, const Environment *env, unsigned int seed);

/* --- perception / policy / action pipeline -------------------------------- */
/* Builds a fixed-size Observation for `s`. Takes a non-const Species*
 * because spotting the lake for the first time updates that species'
 * persistent memory (knows_lake / known_lake_x / known_lake_y) -- this is
 * where "I have now seen the lake" gets recorded. Reads every OTHER
 * species'/patch's state from the frozen per-tick snapshot (see
 * world_snapshot_capture), not live shared state -- needs no lock. */
Observation species_build_observation(Species *s, const Environment *env, int count);

/* The old scripted policy: seeks water once it knows where the lake is,
 * else hunts the nearest visible prey once hungry, else wanders. Kept
 * only as an optional baseline to compare a trained policy against
 * (nothing is wired to it by default any more) -- see policy_rl below. */
Action policy_heuristic(const Observation *obs, void *user_data);

/* The default policy: a small neural network trained from scratch. Every
 * individual of one KIND (all rabbits, all wolves, ...) shares one
 * network (see the RL agent bookkeeping comment in ecosystem_sim.c) --
 * `user_data` must point at that individual's RLAgent, which
 * species_init_all sets up; do not point two individuals at the same
 * RLAgent. It starts out knowing nothing -- no innate sense of where
 * water is or what to do when hungry -- and only ever acts on what
 * species_build_observation() actually lets it perceive. */
Action policy_rl(const Observation *obs, void *user_data);

/* Call once, right after computing this tick's reward for `s` (i.e. right
 * after species_compute_reward), so its kind's shared network can learn
 * from it. If `s` died this tick, this pushes an immediate terminal
 * transition (no bootstrap) into that kind's replay buffer; otherwise the
 * transition is queued and pushed at the start of `s`'s next policy_rl()
 * call, once the next observation is available to bootstrap from. Either
 * way, pushing a transition also triggers a replay-minibatch training
 * step for that kind -- see ecosystem_sim.c. */
void species_rl_feedback(Species *s, float reward);

/* Call once per tick AFTER every species' thread has finished its step
 * (master thread, after the barrier). Gives the -10 death penalty to any
 * animal that was killed by someone else's thread this tick (predation),
 * which its own species_rl_feedback() call could never reliably see. */
void species_rl_flush_deaths(Species species[], int count);

/* Multiplies the shared exploration rate (epsilon) by RL_EPSILON_DECAY,
 * floored at RL_EPSILON_MIN. Call exactly once per completed episode
 * (not before the very first one) so exploration tapers off as agents
 * accumulate experience across episodes. */
void  rl_end_episode(void);
float rl_get_epsilon(void);

/* Evaluation helpers. rl_set_epsilon(0)+rl_set_learning(0) = a frozen network
 * acting greedily (what "did they actually learn?" should be measured with).
 * rl_save_weights() writes RL_WEIGHTS_FILE now (autosave). */
void  rl_set_epsilon(float e);
void  rl_set_learning(int on);
void  rl_save_weights(void);

/* Writes every kind's learned network to RL_WEIGHTS_FILE and frees them
 * (along with their target-network copies). Call once at program
 * shutdown, after the render loop ends. species_init_all() automatically
 * loads this file back in (if present and compatible with the current
 * number of kinds/RL_INPUT_DIM/RL_NUM_ACTIONS) the next time the program
 * starts, so learning persists across runs. */
void species_rl_shutdown_and_save(void);

void species_apply_action(Species *s, Action action);

/* Runs one full tick's decide step for one species: build observation ->
 * s->policy(obs) -> apply_action. Writes the Observation/Action it used
 * into *obs_out / *action_out (pass NULL for either you don't need) so a
 * caller can log them for offline training. Needs no lock of its own --
 * see world_snapshot_capture and species_build_observation's doc comments
 * for why; policy_rl takes its own kind-specific lock internally only for
 * the moment it actually touches its kind's shared network. */
void species_decide_action(Species *s, const Environment *env, int count,
                            Observation *obs_out, Action *action_out);

/* Called every render frame: turns (move_angle, speed_scale) into actual
 * motion, refusing to step into the lake. */
void species_advance(Species *s, const Environment *env, float dt);

/* Both return 1 on success, 0 otherwise -- the success flags feed
 * species_compute_reward(). species_try_eat is predator-eats-prey (trophic
 * 3 eats trophic 2, among the Species array); species_try_graze is
 * herbivore-grazes-patch (trophic 2 eats from a nearby GrassPatch with
 * food left -- there is no trophic-1 Species any more). A trophic-2
 * individual only ever calls the latter; a trophic-3 individual only the
 * former -- call both unconditionally each tick and let the trophic-level
 * check inside each decide whether it applies, the same way
 * species_try_drink already no-ops for a species that isn't thirsty. */
int  species_try_eat(Species *s, Species species[], int count);
int  species_try_graze(Species *s, Environment *env);
int  species_try_drink(Species *s, const Environment *env);
void species_apply_tick_stats(Species *s);

/* --- reward (for RL training) --------------------------------------------- */
typedef struct { int health, hunger, thirst, alive; } StatSnapshot;
StatSnapshot species_snapshot(const Species *s);
/* `before` must be a snapshot taken before this tick's try_drink/try_eat/
 * apply_tick_stats calls; `after` is the species' current (post-tick)
 * state. `ate`/`drank` are the success flags from this tick. */
float species_compute_reward(const StatSnapshot *before, const Species *after, int ate, int drank);

/* --- trajectory logging (optional, for offline RL training data) --------- */
/* Opens a CSV file to record (observation, action, reward) rows -- pass
 * NULL to leave logging disabled (the default; all other rl_log_* calls
 * become no-ops). Call rl_log_close() once at shutdown. */
void rl_log_open(const char *path);
void rl_log_close(void);
void rl_log_transition(int tick, const Species *s, const Observation *obs,
                        const Action *action, float reward);

#endif /* ECOSYSTEM_SIM_H */
