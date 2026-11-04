/* ============================================================================
 * ecosystem_sim.c
 *
 * All of the "what happens in the world" logic, plus the RL scaffolding:
 * a fixed-size Observation builder, a pluggable Action-producing policy,
 * a reward function, and optional CSV trajectory logging. Nothing here
 * knows raylib exists.
 *
 * PERCEPTION MODEL (this is the answer to "how do characters navigate"):
 *   - There is exactly ONE perception radius, SIGHT_RANGE, used for BOTH
 *     spotting prey and spotting the lake. Nothing is omniscient anymore.
 *   - A species only "knows" where the lake is after it has actually been
 *     within SIGHT_RANGE of it with a clear line of sight at least once.
 *     That knowledge then persists (Species.knows_lake / known_lake_x/y)
 *     for the rest of its life -- it doesn't need to re-spot the lake
 *     every time it gets thirsty, but it DOES have to discover it first,
 *     which means a freshly spawned/reset animal wanders (explores) until
 *     it happens to pass near the lake.
 *   - Both prey-spotting and lake-spotting are gated by has_line_of_sight()
 *     against the static obstacles in Environment.obstacles -- a rock
 *     between two animals genuinely blocks them from seeing each other.
 *
 * THREADING (reworked -- see the "WORLD SNAPSHOT" and "RL agent
 * bookkeeping" sections below for the details):
 *   - Perception is lock-free: once per tick, before any thread acts, the
 *     master thread freezes everyone's position/alive/trophic state and
 *     every patch's food level into a snapshot. species_build_observation
 *     reads only that frozen snapshot, so building an Observation and
 *     running a policy's neural net never needs a lock at all, even
 *     though it used to be the single biggest source of lock contention.
 *   - The actual environment transitions that mutate another thread's
 *     data -- a kill (species_try_eat) or depleting a shared grass patch
 *     (species_try_graze) -- still need real synchronization, so they
 *     keep their own narrow, purpose-specific critical sections
 *     (`critical(predation)`, `critical(grazing)`) instead of one global
 *     `critical(world)` that used to serialize everything.
 *   - Individuals of the same kind (all rabbits, all wolves, ...) share
 *     one Q-network (see "parameter sharing" below), so any access to it
 *     -- action selection or training -- is guarded by that kind's own
 *     dedicated critical section (`critical(kind_rabbit)`, etc.). Species
 *     of different kinds never contend with each other.
 * ============================================================================
 */

#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <stdio.h>
#include <math.h>
#include "ecosystem_sim.h"
#include "genann.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ---------------------------------------------------------------------- */
/* Small numeric helpers                                                   */
/* ---------------------------------------------------------------------- */

int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

unsigned int xorshift32(unsigned int *seed) {
    unsigned int x = *seed;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *seed = x;
    return x;
}

float randf(unsigned int *seed) {
    return (float)(xorshift32(seed) >> 8) / (float)(1u << 24);
}

/* ---------------------------------------------------------------------- */
/* Event log                                                                */
/* ---------------------------------------------------------------------- */

char g_log[LOG_LINES][128];
int  g_log_count = 0;

/* Self-locking: every call site can just call this directly, without
 * wrapping it in its own critical section -- see the THREADING note
 * above. (Before the locking rework below, callers had to wrap this in
 * `critical(world)` themselves; now that different kinds of state
 * mutation use their own distinct locks, the shared log buffer needs its
 * own dedicated one so unrelated locks can't race on it.) */
void log_event(const char *fmt, ...) {
    #pragma omp critical(log)
    {
        for (int i = LOG_LINES - 1; i > 0; i--) strcpy(g_log[i], g_log[i - 1]);
        va_list args;
        va_start(args, fmt);
        vsnprintf(g_log[0], sizeof(g_log[0]), fmt, args);
        va_end(args);
        if (g_log_count < LOG_LINES) g_log_count++;
    }
}

/* ---------------------------------------------------------------------- */
/* Terrain: lake rectangle + obstacles                                      */
/* ---------------------------------------------------------------------- */

static void nearest_lake_point(const Environment *env, float x, float y,
                                float *out_x, float *out_y) {
    *out_x = clampf(x, env->lake_x0, env->lake_x0 + env->lake_w);
    *out_y = clampf(y, env->lake_y0, env->lake_y0 + env->lake_h);
}

int point_in_lake(const Environment *env, float x, float y) {
    return x >= env->lake_x0 && x <= env->lake_x0 + env->lake_w &&
           y >= env->lake_y0 && y <= env->lake_y0 + env->lake_h;
}

float dist_to_lake(const Environment *env, float x, float y) {
    if (point_in_lake(env, x, y)) return 0.0f;
    float nx, ny;
    nearest_lake_point(env, x, y, &nx, &ny);
    float dx = x - nx, dy = y - ny;
    return sqrtf(dx * dx + dy * dy);
}

/* A point just outside the lake's edge, offset SHORE_STAND_DIST away from
 * the boundary, roughly along the line from the lake's center through the
 * nearest edge point. */
static void nearest_shore_stand_point(const Environment *env, float fx, float fy,
                                       float *out_x, float *out_y) {
    float ex, ey;
    nearest_lake_point(env, fx, fy, &ex, &ey);

    float cx = env->lake_x0 + env->lake_w * 0.5f;
    float cy = env->lake_y0 + env->lake_h * 0.5f;
    float dx = ex - cx, dy = ey - cy;
    float len = sqrtf(dx * dx + dy * dy);
    if (len < 0.001f) { dx = 0.0f; dy = -1.0f; len = 1.0f; }

    *out_x = ex + dx / len * SHORE_STAND_DIST;
    *out_y = ey + dy / len * SHORE_STAND_DIST;
}

/* Shortest distance from point p to segment ab -- the building block of
 * segment-vs-circle intersection used by has_line_of_sight(). */
static float point_segment_distance(float px, float py, float ax, float ay, float bx, float by) {
    float abx = bx - ax, aby = by - ay;
    float apx = px - ax, apy = py - ay;
    float ab_len2 = abx * abx + aby * aby;
    float t = ab_len2 > 0.0001f ? (apx * abx + apy * aby) / ab_len2 : 0.0f;
    t = clampf(t, 0.0f, 1.0f);
    float cx = ax + abx * t, cy = ay + aby * t;
    float dx = px - cx, dy = py - cy;
    return sqrtf(dx * dx + dy * dy);
}

int has_line_of_sight(const Environment *env, float x0, float y0, float x1, float y1) {
    for (int i = 0; i < NUM_OBSTACLES; i++) {
        const Obstacle *o = &env->obstacles[i];
        if (point_segment_distance(o->x, o->y, x0, y0, x1, y1) < o->radius) return 0;
    }
    return 1;
}

/* True if a body of SPECIES_RADIUS centred at (x,y) overlaps any obstacle. */
static int point_in_obstacle(const Environment *env, float x, float y) {
    for (int i = 0; i < NUM_OBSTACLES; i++) {
        const Obstacle *o = &env->obstacles[i];
        float dx = x - o->x, dy = y - o->y, r = o->radius + SPECIES_RADIUS;
        if (dx * dx + dy * dy < r * r) return 1;
    }
    return 0;
}

/* Pushes (x,y) out of every overlapping obstacle (slides along the rim). */
static void push_out_of_obstacles(const Environment *env, float *x, float *y) {
    for (int pass = 0; pass < 2; pass++) {   /* 2 passes handles touching obstacles */
        for (int i = 0; i < NUM_OBSTACLES; i++) {
            const Obstacle *o = &env->obstacles[i];
            float dx = *x - o->x, dy = *y - o->y;
            float min_d = o->radius + SPECIES_RADIUS;
            float d2 = dx * dx + dy * dy;
            if (d2 >= min_d * min_d) continue;
            float d = sqrtf(d2);
            if (d < 0.001f) { dx = 1.0f; dy = 0.0f; d = 1.0f; }
            *x = o->x + dx / d * min_d;
            *y = o->y + dy / d * min_d;
        }
    }
}

void environment_init(Environment *env, unsigned int *seed) {
#if LAKE_RANDOMIZE
    /* Random size, then a random position that keeps the lake AND its
     * drawn shore band fully inside the world. */
    {
        float edge = SHORE_MARGIN + 10.0f;
        env->lake_w  = LAKE_MIN_W + randf(seed) * (LAKE_MAX_W - LAKE_MIN_W);
        env->lake_h  = LAKE_MIN_H + randf(seed) * (LAKE_MAX_H - LAKE_MIN_H);
        env->lake_x0 = edge + randf(seed) * (WORLD_W - env->lake_w - 2.0f * edge);
        env->lake_y0 = edge + randf(seed) * (WORLD_H - env->lake_h - 2.0f * edge);
    }
#else
    env->lake_x0 = LAKE_X0;
    env->lake_y0 = LAKE_Y0;
    env->lake_w  = LAKE_W;
    env->lake_h  = LAKE_H;
#endif

    for (int i = 0; i < NUM_OBSTACLES; i++) {
        float ox, oy;
        int tries = 0;
        do {
            ox = randf(seed) * WORLD_W;
            oy = randf(seed) * WORLD_H;
            tries++;
        } while (tries < 50 &&
                 (point_in_lake(env, ox, oy) || dist_to_lake(env, ox, oy) < SHORE_MARGIN));
        env->obstacles[i].x = ox;
        env->obstacles[i].y = oy;
        env->obstacles[i].radius = 22.0f + randf(seed) * 18.0f;
    }

    for (int i = 0; i < NUM_GRASS_PATCHES; i++) {
        float px, py;
        int tries = 0;
        do {
            px = randf(seed) * WORLD_W;
            py = randf(seed) * WORLD_H;
            tries++;
        } while (tries < 50 &&
                 (point_in_lake(env, px, py) || dist_to_lake(env, px, py) < SHORE_MARGIN));
        GrassPatch *p = &env->patches[i];
        p->x = px;
        p->y = py;
        p->radius      = GRASS_PATCH_MIN_RADIUS + randf(seed) * (GRASS_PATCH_MAX_RADIUS - GRASS_PATCH_MIN_RADIUS);
        p->max_amount  = GRASS_PATCH_MAX_FOOD;
        p->amount      = GRASS_PATCH_MAX_FOOD;   /* every patch starts full each episode */
        p->regrow_rate = GRASS_REGROW_PER_TICK;
    }
}

void environment_regrow_patches(Environment *env) {
    for (int i = 0; i < NUM_GRASS_PATCHES; i++) {
        GrassPatch *p = &env->patches[i];
        if (p->amount < p->max_amount) p->amount = clampf(p->amount + p->regrow_rate, 0.0f, p->max_amount);
    }
}

/* ---------------------------------------------------------------------- */
/* World snapshot: what makes perception lock-free                         */
/*                                                                          */
/* species_build_observation() needs every OTHER individual's position/    */
/* alive state and every patch's food level -- but those are exactly the   */
/* fields that change mid-tick as other threads run species_try_eat() /    */
/* species_try_graze() / species_advance() concurrently. Reading them live */
/* and unsynchronized would be a genuine data race.                        */
/*                                                                          */
/* The fix: once per tick, before releasing any thread to act, the master  */
/* thread (see ecosystem_main.c's Phase 1) takes a plain read-only copy of */
/* that state into these module-static arrays. Every thread's perception   */
/* for that whole tick reads only this frozen copy, so it needs no lock at */
/* all -- the same way every other multi-agent tick simulation treats a    */
/* tick as "everyone observes the same instant, then everyone acts". The   */
/* actual state-changing transitions (a kill, a graze) still act on live   */
/* data and still need their own locks -- see species_try_eat/graze below. */
/* ---------------------------------------------------------------------- */

typedef struct {
    float x, y;
    int   trophic_level;
    int   alive;
} SpeciesSnap;

static SpeciesSnap g_species_snap[NUM_SPECIES];
static float       g_patch_amount_snap[NUM_GRASS_PATCHES];

void world_snapshot_capture(const Species species[], int count, const Environment *env) {
    for (int i = 0; i < count && i < NUM_SPECIES; i++) {
        g_species_snap[i].x             = species[i].x;
        g_species_snap[i].y             = species[i].y;
        g_species_snap[i].trophic_level = species[i].trophic_level;
        g_species_snap[i].alive         = species[i].alive;
    }
    for (int i = 0; i < NUM_GRASS_PATCHES; i++) {
        g_patch_amount_snap[i] = env->patches[i].amount;
    }
}

/* ---------------------------------------------------------------------- */
/* Species lifecycle                                                        */
/* ---------------------------------------------------------------------- */

/* Per-species scripted-policy state: its own RNG stream plus how long
 * it's committed to its current wander heading. Lives here (not in the
 * Species struct / public header) because it's private to policy_heuristic
 * -- a trained policy would keep whatever state IT needs behind its own
 * `policy_data` pointer instead. */
typedef struct {
    unsigned int seed;
    int          wander_ticks_left;
    float        wander_angle;
} HeuristicState;

static HeuristicState g_heuristic_state[NUM_SPECIES];

/* ---------------------------------------------------------------------- */
/* RL agent bookkeeping (see the big comment block above policy_rl below   */
/* for the full training-loop explanation). Two big changes from the      */
/* original per-individual design:                                        */
/*                                                                          */
/* PARAMETER SHARING: every individual of the same *kind* (all rabbits,    */
/* all wolves, ...) learns into and acts from ONE shared Q-network per     */
/* kind, not one network each. An individual RLAgent below only keeps the  */
/* small amount of state that's genuinely personal to it -- where it is in */
/* its own tick-to-tick transition, and its own exploration coin-flip      */
/* stream. This pools all 8 rabbits' experience into one network that      */
/* trains ~8x as often per tick as any single rabbit alone would, at the   */
/* cost of every rabbit behaving identically once trained (no individual   */
/* specialization). If you want individuals to diverge again, give each   */
/* one back its own genann* here instead of sharing g_kind_net[].          */
/*                                                                          */
/* TARGET NETWORK: rl_kind_train_on() bootstraps max_a' Q(s', a') from a    */
/* separate, slower-moving copy of the network (g_kind_target_net),        */
/* refreshed once per episode (see species_init_all) instead of the live   */
/* network being trained every tick. This is the standard DQN fix for      */
/* "chasing a moving target" instability in Q-learning with function       */
/* approximation.                                                          */
/* ---------------------------------------------------------------------- */

typedef enum { KIND_RABBIT, KIND_DEER, KIND_FOX, KIND_WOLF, KIND_HAWK, KIND_COUNT } Kind;

/* One transition (s, a, r, s') for the replay buffer below. */
typedef struct {
    double s[RL_INPUT_DIM];
    int    a;
    float  r;
    double s_next[RL_INPUT_DIM];
    int    terminal; /* 1 => s_next is unused (this individual died) */
} RLTransition;

/* Everything below is indexed by Kind, i.e. shared by every individual of
 * that kind, and is only ever touched from inside that kind's own
 * critical section (rl_with_kind_lock) -- see policy_rl/species_rl_feedback. */
static genann      *g_kind_net[KIND_COUNT];         /* the network actually trained + acted from */
static genann      *g_kind_target_net[KIND_COUNT];  /* frozen copy, refreshed once per episode */
static RLTransition g_kind_replay[KIND_COUNT][RL_REPLAY_CAPACITY];
static int          g_kind_replay_count[KIND_COUNT];
static int          g_kind_replay_next[KIND_COUNT]; /* ring-buffer write cursor */
static unsigned int g_kind_sample_seed[KIND_COUNT]; /* replay-sampling RNG, one per kind */

/* Per-individual: just enough to track where THIS individual currently is
 * in its own tick-to-tick transition. Everything it learns from/acts on
 * lives in the shared g_kind_* arrays above, keyed by `kind`. */
typedef struct {
    Kind         kind;
    int          has_prev;      /* prev_input/prev_action hold a transition awaiting a reward */
    int          reward_ready;  /* that transition's reward has arrived; ready to push+train */
    int          prev_action;
    double       prev_input[RL_INPUT_DIM];
    float        prev_reward;
    unsigned int rng_seed;      /* private exploration RNG stream, one per individual */
    int          explore_left;  /* ticks left of the current held random action */
    int          explore_action;
} RLAgent;

static RLAgent g_rl_agents[NUM_SPECIES];
static int     g_rl_agents_ready = 0;   /* nets allocated/loaded already? (persist across episodes) */
static float   g_rl_epsilon = RL_EPSILON_START;
static int     g_rl_learning = 1;   /* 0 = frozen network (evaluation): no replay pushes, no training */

/* Runs `fn(k, ctx)` with kind `k`'s dedicated lock held -- the one and
 * only place that shared g_kind_net[k]/g_kind_target_net[k]/replay buffer
 * may be touched from. OpenMP critical-section names must be compile-time
 * tokens, not runtime values, so with only 5 kinds this is spelled out as
 * a fixed switch rather than an indexed lock array; every other function
 * in this file that needs a kind-locked section goes through here instead
 * of writing its own switch. */
typedef void (*KindLockedFn)(Kind k, void *ctx);

static void rl_with_kind_lock(Kind k, KindLockedFn fn, void *ctx) {
    switch (k) {
        case KIND_RABBIT:
            #pragma omp critical(kind_rabbit)
            { fn(k, ctx); }
            break;
        case KIND_DEER:
            #pragma omp critical(kind_deer)
            { fn(k, ctx); }
            break;
        case KIND_FOX:
            #pragma omp critical(kind_fox)
            { fn(k, ctx); }
            break;
        case KIND_WOLF:
            #pragma omp critical(kind_wolf)
            { fn(k, ctx); }
            break;
        default:
            #pragma omp critical(kind_hawk)
            { fn(k, ctx); }
            break;
    }
}

/* Tries to open RL_WEIGHTS_FILE and validate its header against the
 * current build's shape (one entry per KIND now, not per individual). On
 * success leaves the file open (positioned right after the header) for
 * rl_kinds_load_or_init() to read each kind's network from in turn; on
 * any mismatch or missing file, closes it and every kind starts from a
 * freshly-randomized network instead (this is exactly the "knows nothing
 * at first" case). */
static FILE *rl_open_weights_for_read(void) {
    FILE *f = fopen(RL_WEIGHTS_FILE, "r");
    if (!f) return NULL;
    int n = 0, in = 0, out = 0, ver = 0, hl = 0, hn = 0;
    float eps = 0.0f;
    if (fscanf(f, "%d %d %d %d %d %d %f", &n, &in, &out, &ver, &hl, &hn, &eps) != 7 ||
        n != KIND_COUNT || in != RL_INPUT_DIM || out != RL_NUM_ACTIONS ||
        ver != RL_WEIGHTS_VERSION ||
        hl != RL_HIDDEN_LAYERS || hn != RL_HIDDEN_NEURONS) {   /* network SHAPE must match too, or the weights would be misread */
        fclose(f);
        return NULL;
    }
    /* Resume exploration where the last run stopped, instead of restarting
     * at 1.0 and mostly ignoring the network that was just loaded. */
    if (eps < RL_EPSILON_MIN) eps = RL_EPSILON_MIN;
    if (eps > RL_EPSILON_START) eps = RL_EPSILON_START;
    g_rl_epsilon = eps;
    return f;
}

/* First-time-only (program start, not episode reset): allocate or load
 * each kind's shared network, and give it an initial target-network copy. */
static void rl_kinds_load_or_init(void) {
    FILE *f = rl_open_weights_for_read();
    for (int k = 0; k < KIND_COUNT; k++) {
        genann *net = f ? genann_read(f) : NULL;
        if (!net) net = genann_init(RL_INPUT_DIM, RL_HIDDEN_LAYERS, RL_HIDDEN_NEURONS, RL_NUM_ACTIONS);
        /* Q-values are unbounded real numbers, not probabilities -- a
         * sigmoid output would clip them into (0, 1). */
        net->activation_output = genann_act_linear;
        g_kind_net[k]        = net;
        g_kind_target_net[k] = genann_copy(net);
        g_kind_sample_seed[k] = (0x9e3779b9u ^ ((unsigned int)k * 2654435761u + 1u)) | 1u;
        g_kind_replay_count[k] = 0;
        g_kind_replay_next[k]  = 0;
    }
    if (f) fclose(f);
}

/* Per-episode: refresh every kind's frozen target network from its
 * (by-now further-trained) online network. Doing this once per episode is
 * a simple, easy-to-reason-about cadence; syncing more often (e.g. every
 * N ticks) is a reasonable knob to turn if training looks unstable. */
static void rl_kinds_sync_target_networks(void) {
    for (int k = 0; k < KIND_COUNT; k++) {
        if (g_kind_target_net[k]) genann_free(g_kind_target_net[k]);
        g_kind_target_net[k] = genann_copy(g_kind_net[k]);
    }
}

/* GCC can't prove per-row bounds through a stack array-of-arrays indexed
 * by a loop variable here (it sees the flattened total size instead), so
 * it flags a false-positive truncation warning on the name copy below --
 * every row is written via snprintf with its own correct 32-byte bound. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-truncation"
#endif
void species_init_all(Species species[], int count, const Environment *env, unsigned int seed) {
    char  names[NUM_SPECIES][32];
    int   levels[NUM_SPECIES];
    float base_speed[NUM_SPECIES];
    Kind  kinds[NUM_SPECIES];

    int idx = 0;
    for (int i = 0; i < NUM_RABBITS; i++) { snprintf(names[idx], 32, "Rabbit%d", i + 1); levels[idx] = 2; base_speed[idx] = 100.0f; kinds[idx] = KIND_RABBIT; idx++; }
    for (int i = 0; i < NUM_DEER; i++)    { snprintf(names[idx], 32, "Deer%d",   i + 1); levels[idx] = 2; base_speed[idx] = 90.0f;  kinds[idx] = KIND_DEER;   idx++; }
    for (int i = 0; i < NUM_FOXES; i++)   { snprintf(names[idx], 32, "Fox%d",    i + 1); levels[idx] = 3; base_speed[idx] = 120.0f; kinds[idx] = KIND_FOX;    idx++; }
    for (int i = 0; i < NUM_WOLVES; i++)  { snprintf(names[idx], 32, "Wolf%d",   i + 1); levels[idx] = 3; base_speed[idx] = 130.0f; kinds[idx] = KIND_WOLF;   idx++; }
    for (int i = 0; i < NUM_HAWKS; i++)   { snprintf(names[idx], 32, "Hawk%d",   i + 1); levels[idx] = 3; base_speed[idx] = 155.0f; kinds[idx] = KIND_HAWK;   idx++; }
    /* idx == NUM_SPECIES here */

    unsigned int local_seed = seed | 1u;

    /* Only the very first call (program start) allocates/loads the shared
     * per-kind networks -- every later call is an episode reset, which
     * instead just refreshes each kind's target network from its online
     * one (see rl_kinds_sync_target_networks doc comment above). */
    if (!g_rl_agents_ready) rl_kinds_load_or_init();
    else                    rl_kinds_sync_target_networks();

    for (int i = 0; i < count && i < NUM_SPECIES; i++) {
        Species *s = &species[i];
        s->id = i;
        snprintf(s->name, sizeof(s->name), "%s", names[i]);

        float px, py;
        do {
            px = randf(&local_seed) * WORLD_W;
            py = randf(&local_seed) * WORLD_H;
        } while (point_in_lake(env, px, py) || point_in_obstacle(env, px, py));

        s->x = px;
        s->y = py;
        s->move_angle = 0.0f;
        s->speed_scale = 0.0f;
        s->health = MAX_STAT;
        s->thirst = (int)(randf(&local_seed) * 30.0f);
        s->hunger = (int)(randf(&local_seed) * 30.0f);
        s->trophic_level = levels[i];
        s->alive = 1;
        s->speed = base_speed[i];
        s->age = 0;
        s->knows_lake = 0;
        s->known_lake_x = 0.0f;
        s->known_lake_y = 0.0f;
        s->episode_reward = 0.0f;
        s->drinks = 0;
        s->eaten  = 0;
        s->meals  = 0;

        /* Kept around only so policy_heuristic still works as an optional
         * baseline someone could point a species.policy at manually. */
        g_heuristic_state[i].seed = (local_seed ^ ((unsigned int)i * 2654435761u)) | 1u;
        g_heuristic_state[i].wander_ticks_left = 0;
        g_heuristic_state[i].wander_angle = 0.0f;

        RLAgent *ag = &g_rl_agents[i];
        ag->kind = kinds[i];
        if (!g_rl_agents_ready) ag->rng_seed = (local_seed ^ ((unsigned int)i * 2246822519u)) | 1u;
        ag->has_prev     = 0;
        ag->reward_ready = 0;
        ag->explore_left = 0;

        s->policy      = policy_rl;
        s->policy_data = ag;
    }

    g_rl_agents_ready = 1;
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

/* ---------------------------------------------------------------------- */
/* Perception: build a fixed-size Observation                              */
/* ---------------------------------------------------------------------- */

/* Shared nearest-K insertion used by species_build_observation() for both
 * real Species and GrassPatch "pseudo-entities" -- see below. Keeps
 * `obs->visible[]` sorted nearest-first, dropping whichever entry (if
 * any) falls off the far end past MAX_VISIBLE. */
static void visible_try_insert(Observation *obs, float best_dist[MAX_VISIBLE], float d,
                                float dx, float dy, float trophic_norm, float is_prey) {
    int slot = -1;
    for (int k = 0; k < MAX_VISIBLE; k++) { if (d < best_dist[k]) { slot = k; break; } }
    if (slot < 0) return;
    for (int k = MAX_VISIBLE - 1; k > slot; k--) {
        best_dist[k] = best_dist[k - 1];
        obs->visible[k] = obs->visible[k - 1];
    }
    best_dist[slot] = d;
    obs->visible[slot].dx = dx / SIGHT_RANGE;
    obs->visible[slot].dy = dy / SIGHT_RANGE;
    obs->visible[slot].trophic = trophic_norm;
    obs->visible[slot].is_prey = is_prey;
}

Observation species_build_observation(Species *s, const Environment *env, int count) {
    Observation obs;
    memset(&obs, 0, sizeof(obs));

    obs.health = (float)s->health / (float)MAX_STAT;
    obs.hunger = (float)s->hunger / (float)MAX_STAT;
    obs.thirst = (float)s->thirst / (float)MAX_STAT;
    obs.pos_x  = s->x / WORLD_W;
    obs.pos_y  = s->y / WORLD_H;

    /* --- lake perception: gated by the same SIGHT_RANGE as everything
     * else, remembered once discovered (suggestions 1 + 2) ------------- */
    float shore_x, shore_y;
    nearest_shore_stand_point(env, s->x, s->y, &shore_x, &shore_y);
    float ldx = shore_x - s->x, ldy = shore_y - s->y;
    float ldist = sqrtf(ldx * ldx + ldy * ldy);
    if (ldist <= SIGHT_RANGE && has_line_of_sight(env, s->x, s->y, shore_x, shore_y)) {
        s->knows_lake   = 1;
        s->known_lake_x = shore_x;
        s->known_lake_y = shore_y;
    }
    obs.knows_lake = s->knows_lake ? 1.0f : 0.0f;
    if (s->knows_lake) {
        /* normalize both axes by the SAME divisor (the world diagonal) so
         * the direction (the angle) survives normalization intact */
        float norm = sqrtf(WORLD_W * WORLD_W + WORLD_H * WORLD_H);
        obs.lake_dx = clampf((s->known_lake_x - s->x) / norm, -1.0f, 1.0f);
        obs.lake_dy = clampf((s->known_lake_y - s->y) / norm, -1.0f, 1.0f);
    }

    /* --- nearby entities: distance AND line-of-sight gated (suggestion 3),
     * nearest MAX_VISIBLE kept, nearest-first. Read entirely from the
     * frozen per-tick snapshot (see world_snapshot_capture above), not
     * live species[]/env->patches[].amount -- that's what makes this
     * whole function safe to call without any lock. Grass patches with
     * food left are folded into this exact same nearest-K perception as
     * "another visible thing" -- a herbivore has to actually spot one
     * (within SIGHT_RANGE, unoccluded) the same way it would spot prey;
     * there's no separate "sense food" channel. --------------------- */
    float best_dist[MAX_VISIBLE];
    for (int k = 0; k < MAX_VISIBLE; k++) best_dist[k] = 1e30f;
    int found = 0;

    for (int i = 0; i < count && i < NUM_SPECIES; i++) {
        if (i == s->id || !g_species_snap[i].alive) continue;
        const SpeciesSnap *other = &g_species_snap[i];

        float dx = other->x - s->x, dy = other->y - s->y;
        float d = sqrtf(dx * dx + dy * dy);
        if (d > SIGHT_RANGE) continue;
        if (!has_line_of_sight(env, s->x, s->y, other->x, other->y)) continue;

        found++;
        visible_try_insert(&obs, best_dist, d, dx, dy,
                            (float)other->trophic_level / 3.0f,
                            (other->trophic_level == s->trophic_level - 1) ? 1.0f : 0.0f);
    }

    for (int i = 0; i < NUM_GRASS_PATCHES; i++) {
        float amount = g_patch_amount_snap[i];
        if (amount <= 0.0f) continue;
        const GrassPatch *p = &env->patches[i]; /* x/y/radius are set once at
                                                  * episode start and never
                                                  * mutated after -- safe to
                                                  * read live */

        float dx = p->x - s->x, dy = p->y - s->y;
        float d = sqrtf(dx * dx + dy * dy);
        if (d > SIGHT_RANGE) continue;
        if (!has_line_of_sight(env, s->x, s->y, p->x, p->y)) continue;

        found++;
        /* Grass patches stand in for the extinct trophic-1 "species": a
         * trophic-2 individual (rabbit/deer) sees them as food (is_prey),
         * a trophic-3 predator does not. */
        visible_try_insert(&obs, best_dist, d, dx, dy,
                            1.0f / 3.0f,
                            (s->trophic_level == 2) ? 1.0f : 0.0f);
    }
    obs.visible_count = found < MAX_VISIBLE ? found : MAX_VISIBLE;

    return obs;
}

/* ---------------------------------------------------------------------- */
/* Default scripted policy (the RL baseline)                                */
/* ---------------------------------------------------------------------- */

Action policy_heuristic(const Observation *obs, void *user_data) {
    HeuristicState *st = (HeuristicState *)user_data;
    Action a = { 0.0f, 0.0f, 0 };

    float thirst_threshold = (float)SEEK_THRESHOLD / (float)MAX_STAT;
    float hunger_threshold = (float)SEEK_THRESHOLD / (float)MAX_STAT;

    if (obs->thirst >= thirst_threshold && obs->knows_lake > 0.5f) {
        a.move_angle = atan2f(obs->lake_dy, obs->lake_dx);
        a.move_speed = 1.0f;
        a.reactive = 1;
        st->wander_ticks_left = 0;
        return a;
    }

    if (obs->hunger >= hunger_threshold) {
        for (int i = 0; i < obs->visible_count; i++) {
            if (obs->visible[i].is_prey > 0.5f) {
                a.move_angle = atan2f(obs->visible[i].dy, obs->visible[i].dx);
                a.move_speed = 1.0f;
                a.reactive = 1;
                st->wander_ticks_left = 0;
                return a;
            }
        }
    }

    /* nothing urgent visible (or nothing urgently needed): explore. Hold
     * the current heading for a few ticks before picking a new random
     * one, so wandering reads as gliding, not jittering. */
    if (st->wander_ticks_left <= 0) {
        st->wander_angle = randf(&st->seed) * 2.0f * (float)M_PI;
        st->wander_ticks_left = WANDER_MIN_TICKS + (int)(randf(&st->seed) * WANDER_MAX_EXTRA);
    }
    st->wander_ticks_left--;
    a.move_angle = st->wander_angle;
    a.move_speed = 0.5f;
    a.reactive = 0;
    return a;
}

/* ---------------------------------------------------------------------- */
/* policy_rl: a from-scratch-learned policy                                */
/*                                                                          */
/* Every individual of one kind (all rabbits, all wolves, ...) shares one  */
/* small neural net (see g_kind_net above) mapping an Observation to       */
/* RL_NUM_ACTIONS Q-values -- one per discretized move: 8 compass headings */
/* at full speed, plus "rest". There is nothing here that hard-codes "go   */
/* toward water" or "go toward prey"; all the network is ever told is a    */
/* reward number after the fact (species_compute_reward /                 */
/* species_rl_feedback), and it has to work out for itself, purely from    */
/* trial and error, which actions in which situations tend to lead to      */
/* higher reward. On tick 1 of a fresh run the weights are random, so      */
/* behaviour is indistinguishable from random wandering; the "knowing      */
/* where the lake is" that obs.knows_lake exposes is still gated by        */
/* actual perception (species_build_observation) -- the network just gets */
/* to *use* that bit once it's set, exactly like every other observation   */
/* feature, if and only if it has learned that doing so pays off.          */
/*                                                                          */
/* TRAINING LOOP (Q-learning with a target network + experience replay --  */
/* the "DQN-lite" version of Mnih et al. 2015, minus the convolutional     */
/* front-end and minus a GPU, neither of which this state/action space     */
/* needs):                                                                 */
/*   at tick t: agent picked a_t from Q(s_t, .) (epsilon-greedy), applied  */
/*   it, and the environment produced reward r_t. At tick t+1, once s_{t+1}*/
/*   is available, the transition (s_t, a_t, r_t, s_{t+1}) is pushed into  */
/*   its kind's shared replay buffer, and a small random minibatch from    */
/*   that buffer (not just this one transition) is trained on, each toward*/
/*       y = r + gamma * max_a' Q_target(s', a')                          */
/*   using the FROZEN target network for the bootstrap term -- see         */
/*   rl_kind_train_on(). Dying ends the episode for that individual, so    */
/*   species_rl_feedback() pushes a *terminal* transition (s_next unused,  */
/*   y = r alone) immediately instead of waiting for a next observation    */
/*   that will never come this episode.                                    */
/* ---------------------------------------------------------------------- */

/* Turns an Observation into the network's input vector.
 *
 * REPRESENTATION, not behaviour: every direction is a UNIT vector (so the
 * network sees "which way", at full strength, instead of a tiny offset
 * that shrinks with distance) and every distance is its own separate
 * feature in [0,1]. Nothing here says "go to the lake when thirsty" --
 * that mapping still has to be learned. */
static void dir_and_dist(float dx, float dy, float unit_scale, double *ux, double *uy, double *dist01) {
    float len = sqrtf(dx * dx + dy * dy);
    if (len < 1e-6f) { *ux = 0.0; *uy = 0.0; *dist01 = 0.0; return; }
    *ux = dx / len;
    *uy = dy / len;
    float d = len * unit_scale / RL_DIST_NORM;
    *dist01 = d > 1.0f ? 1.0 : d;
}

static void obs_to_vector(const Observation *obs, double *out) {
    int k = 0;
    out[k++] = obs->health;
    out[k++] = obs->hunger;
    out[k++] = obs->thirst;
    out[k++] = obs->pos_x;
    out[k++] = obs->pos_y;
    out[k++] = obs->knows_lake;

    double ux, uy, d;
    if (obs->knows_lake > 0.5f) {
        /* lake_dx/dy were normalised by the world diagonal -- undo that */
        float diag = sqrtf(WORLD_W * WORLD_W + WORLD_H * WORLD_H);
        dir_and_dist(obs->lake_dx, obs->lake_dy, diag, &ux, &uy, &d);
    } else { ux = 0.0; uy = 0.0; d = 1.0; }   /* unknown = "far away, no direction" */
    out[k++] = ux; out[k++] = uy; out[k++] = d;

    for (int i = 0; i < MAX_VISIBLE; i++) {
        if (i < obs->visible_count) {
            dir_and_dist(obs->visible[i].dx, obs->visible[i].dy, SIGHT_RANGE, &ux, &uy, &d);
            out[k++] = ux; out[k++] = uy; out[k++] = d;
            out[k++] = obs->visible[i].trophic;
            out[k++] = obs->visible[i].is_prey;
        } else {
            out[k++] = 0.0; out[k++] = 0.0; out[k++] = 1.0; out[k++] = 0.0; out[k++] = 0.0;
        }
    }
    /* Dedicated "nearest predator" slot: the same visible list, but with the
     * threat pulled out to a fixed position so the network doesn't have to
     * learn the same "if it's a predator, keep away" rule separately for
     * each of the 4 list slots. (unit direction, distance, seen-flag) --
     * no information the list didn't already contain. */
    {
        int found = 0;
        for (int i = 0; i < obs->visible_count; i++) {
            if (obs->visible[i].trophic > 0.9f) {
                dir_and_dist(obs->visible[i].dx, obs->visible[i].dy, SIGHT_RANGE, &ux, &uy, &d);
                out[k++] = ux; out[k++] = uy; out[k++] = d; out[k++] = 1.0;
                found = 1;
                break;
            }
        }
        if (!found) { out[k++] = 0.0; out[k++] = 0.0; out[k++] = 1.0; out[k++] = 0.0; }
    }
    /* Wall sense: how close the nearest edge is (1 = touching, 0 = beyond
     * WALL_SENSE) and the unit direction pointing AWAY from it. A fleeing
     * animal can then tell "there is no room behind me" from "open ground".
     * Perception only -- it says nothing about what to do. */
    {
        float px = obs->pos_x * WORLD_W, py = obs->pos_y * WORLD_H;
        float dl = px, dr = WORLD_W - px, dt = py, db = WORLD_H - py;
        float m = dl; float nx = 1.0f, ny = 0.0f;
        if (dr < m) { m = dr; nx = -1.0f; ny = 0.0f; }
        if (dt < m) { m = dt; nx = 0.0f;  ny = 1.0f; }
        if (db < m) { m = db; nx = 0.0f;  ny = -1.0f; }
        float prox = 1.0f - m / WALL_SENSE;
        if (prox < 0.0f) { prox = 0.0f; nx = 0.0f; ny = 0.0f; }
        if (!RL_WALL_SENSE) { prox = 0.0f; nx = 0.0f; ny = 0.0f; }
        out[k++] = prox; out[k++] = nx; out[k++] = ny;
    }
    /* k == RL_INPUT_DIM here */
}

/* Indices into the input vector, for the shaping potential below. */
#define IN_HUNGER   1
#define IN_THIRST   2
#define IN_KNOWS    5
#define IN_LAKE_D   8
#define IN_VIS0     9
#define VIS_STRIDE  5
#define IN_THREAT   (IN_VIS0 + MAX_VISIBLE * VIS_STRIDE)   /* ux, uy, dist, seen */

/* POTENTIAL-BASED SHAPING (Ng, Harada & Russell 1999). Phi(s) is "how far
 * am I from what I currently need": thirst-weighted distance to the lake
 * plus hunger-weighted distance to the nearest edible thing in view
 * ("nothing known/visible" counts as the maximum distance, so discovering
 * the lake or spotting food is itself progress). The bonus for a
 * transition is gamma*Phi(s') - Phi(s): it pays for moving toward what you
 * need and takes it back if you wander off, so it adds a learning signal
 * without changing which policy is actually best. */
static double shaping_potential(const double *v, int is_prey_kind) {
    double lake_d = v[IN_KNOWS] > 0.5 ? v[IN_LAKE_D] : 1.0;
    double food_d = 1.0;
    for (int i = 0; i < MAX_VISIBLE; i++) {
        const double *e = v + IN_VIS0 + i * VIS_STRIDE;
        if (e[4] > 0.5) { food_d = e[2]; break; }     /* is_prey, nearest first */
    }
    /* Fear: for prey kinds, being close to a visible predator (trophic 3,
     * nearest first) lowers the potential, so stepping away from one earns
     * a small bonus and stepping toward it costs one. It only helps the
     * -10 death penalty reach the moves that led up to it. */
    double fear = 0.0;
    if (is_prey_kind && RL_FEAR_K > 0.0f && v[IN_THREAT + 3] > 0.5) {
        double d = v[IN_THREAT + 2] * RL_DIST_NORM / SIGHT_RANGE;   /* 0 = touching, 1 = edge of sight */
        fear = 1.0 - (d > 1.0 ? 1.0 : d);
    }
    return -(double)RL_SHAPING_K * (v[IN_THIRST] * lake_d + v[IN_HUNGER] * food_d) - (double)RL_FEAR_K * fear;
}

static Action rl_action_from_index(int idx) {
    Action a = { 0.0f, 0.0f, 1 };
    if (idx == RL_NUM_ACTIONS - 1) { a.move_speed = 0.0f; return a; } /* "rest" */
    a.move_angle = (2.0f * (float)M_PI * (float)idx) / (float)(RL_NUM_ACTIONS - 1);
    a.move_speed = 1.0f;
    return a;
}

/* Everything below this point (rl_kind_*) touches g_kind_net[k] /
 * g_kind_target_net[k] / g_kind_replay[k] and must ONLY ever be called
 * from inside rl_with_kind_lock(k, ...) -- see that function's doc
 * comment above for why a per-kind lock is unavoidable once individuals
 * of a kind share one network. */

static int rl_kind_select_action(Kind k, RLAgent *ag, const double *s_vec) {
    /* Held random action: exploring by re-rolling EVERY tick is just
     * jitter (the animal barely leaves where it started, so it almost never
     * stumbles on the lake or food). Instead a random action, once chosen,
     * is held for RL_EXPLORE_HOLD ticks. The start probability is set so
     * the FRACTION of time spent exploring still equals epsilon. */
    if (ag->explore_left > 0) {
        ag->explore_left--;
        return ag->explore_action;
    }
    float H = (float)RL_EXPLORE_HOLD;
    float p_start = g_rl_epsilon / (H - g_rl_epsilon * (H - 1.0f));
    if (randf(&ag->rng_seed) < p_start) {
        ag->explore_action = (int)(randf(&ag->rng_seed) * RL_NUM_ACTIONS);
        if (ag->explore_action >= RL_NUM_ACTIONS) ag->explore_action = RL_NUM_ACTIONS - 1;
        ag->explore_left   = RL_EXPLORE_HOLD - 1;
        return ag->explore_action;
    }
    const double *q = genann_run(g_kind_net[k], s_vec);
    int best = 0;
    double best_v = q[0];
    for (int i = 1; i < RL_NUM_ACTIONS; i++) {
        if (q[i] > best_v) { best_v = q[i]; best = i; }
    }
    return best;
}

static void rl_kind_replay_push(Kind k, const double *s, int a, float r,
                                 const double *s_next, int terminal) {
    if (!g_rl_learning) return;
    RLTransition *t = &g_kind_replay[k][g_kind_replay_next[k]];
    memcpy(t->s, s, sizeof(t->s));
    t->a = a;
    t->r = r;
    t->terminal = terminal;
    if (!terminal) memcpy(t->s_next, s_next, sizeof(t->s_next));

    g_kind_replay_next[k] = (g_kind_replay_next[k] + 1) % RL_REPLAY_CAPACITY;
    if (g_kind_replay_count[k] < RL_REPLAY_CAPACITY) g_kind_replay_count[k]++;
}

/* One SGD step of Q-learning toward `t`, bootstrapping off the frozen
 * target network (or the online network itself, before the first sync,
 * so training can start immediately rather than waiting an episode). */
static void rl_kind_train_on(Kind k, const RLTransition *t) {
    genann *net  = g_kind_net[k];
    genann *tnet = g_kind_target_net[k] ? g_kind_target_net[k] : net;

    const double *q_now = genann_run(net, t->s);
    double target[RL_NUM_ACTIONS];
    for (int i = 0; i < RL_NUM_ACTIONS; i++) target[i] = q_now[i];

    double bootstrap = 0.0;
    if (!t->terminal) {
        const double *q_next = genann_run(tnet, t->s_next);
        double best = q_next[0];
        for (int i = 1; i < RL_NUM_ACTIONS; i++) if (q_next[i] > best) best = q_next[i];
        bootstrap = (double)RL_GAMMA * best;
    }
    double y = (double)t->r + bootstrap;
if (RL_TD_CLIP > 0) {
    /* Error clipping (as in DQN): one -10 death penalty must not throw the
     * weights around; large errors are approached over several updates. */
    double err = y - q_now[t->a];
    if (err >  RL_TD_CLIP) err =  RL_TD_CLIP;
    if (err < -RL_TD_CLIP) err = -RL_TD_CLIP;
    y = q_now[t->a] + err;
    }
    target[t->a] = y;
    genann_train(net, t->s, target, RL_LEARNING_RATE);
}

/* Samples RL_REPLAY_BATCH random past transitions from this kind's shared
 * buffer and trains on each -- this is what decorrelates training from
 * the strict tick-by-tick order individuals actually experience things
 * in, and lets 8 rabbits' worth of experience train one network instead
 * of each rabbit only ever training on its own single latest transition. */
static int g_kind_train_calls[KIND_COUNT];
static void rl_kind_replay_train(Kind k) {
    if (!g_rl_learning) return;
    if (g_kind_replay_count[k] < RL_REPLAY_MIN_SIZE) return;
    /* Refresh the frozen target network mid-episode too: with only a
     * per-episode sync, a value learned at one step reaches the step before
     * it just once per episode, which is far too slow for "predator close
     * -> danger" to propagate back to the moves that caused it. */
    if (RL_TARGET_SYNC_CALLS > 0 && ++g_kind_train_calls[k] >= RL_TARGET_SYNC_CALLS) {
        g_kind_train_calls[k] = 0;
        if (g_kind_target_net[k]) genann_free(g_kind_target_net[k]);
        g_kind_target_net[k] = genann_copy(g_kind_net[k]);
    }
    for (int b = 0; b < RL_REPLAY_BATCH; b++) {
        int idx = (int)(randf(&g_kind_sample_seed[k]) * (float)g_kind_replay_count[k]);
        if (idx >= g_kind_replay_count[k]) idx = g_kind_replay_count[k] - 1;
        rl_kind_train_on(k, &g_kind_replay[k][idx]);
    }
}

typedef struct { RLAgent *ag; const double *s_vec; int action; } KindStepCtx;

static void rl_kind_step_cb(Kind k, void *ctx_) {
    KindStepCtx *ctx = (KindStepCtx *)ctx_;
    RLAgent *ag = ctx->ag;
    if (ag->has_prev && ag->reward_ready) {
        float shaped = ag->prev_reward;
        { int pk = (k == KIND_RABBIT || k == KIND_DEER);
          shaped += (float)((double)RL_GAMMA * shaping_potential(ctx->s_vec, pk) - shaping_potential(ag->prev_input, pk)); }
        rl_kind_replay_push(k, ag->prev_input, ag->prev_action, shaped, ctx->s_vec, 0);
        rl_kind_replay_train(k);
    }
    ctx->action = rl_kind_select_action(k, ag, ctx->s_vec);
}

Action policy_rl(const Observation *obs, void *user_data) {
    RLAgent *ag = (RLAgent *)user_data;
    double s_vec[RL_INPUT_DIM];
    obs_to_vector(obs, s_vec);

    /* Resolve last tick's transition (now that this tick's observation is
     * available as s_{t+1}) and pick this tick's action, both under this
     * individual's kind's lock, in one lock acquisition. */
    KindStepCtx ctx = { ag, s_vec, 0 };
    rl_with_kind_lock(ag->kind, rl_kind_step_cb, &ctx);
    ag->has_prev     = 0;
    ag->reward_ready = 0;

    memcpy(ag->prev_input, s_vec, sizeof(s_vec));
    ag->prev_action  = ctx.action;
    ag->has_prev     = 1;

    return rl_action_from_index(ctx.action);
}

typedef struct { RLAgent *ag; float reward; } KindTerminalCtx;

static void rl_kind_terminal_cb(Kind k, void *ctx_) {
    KindTerminalCtx *ctx = (KindTerminalCtx *)ctx_;
    rl_kind_replay_push(k, ctx->ag->prev_input, ctx->ag->prev_action, ctx->reward, NULL, 1);
    rl_kind_replay_train(k);
}

void species_rl_feedback(Species *s, float reward) {
    RLAgent *ag = (RLAgent *)s->policy_data;
    if (!ag || !ag->has_prev) return;

    if (!s->alive) {
        /* Terminal: this life is over, so there is no s_{t+1} to bootstrap
         * from -- push a terminal transition (y = r alone) right now. */
        KindTerminalCtx ctx = { ag, reward };
        rl_with_kind_lock(ag->kind, rl_kind_terminal_cb, &ctx);
        ag->has_prev     = 0;
        ag->reward_ready = 0;
    } else {
        ag->prev_reward  = reward;
        ag->reward_ready = 1;
    }
}

/* Deaths this tick that the victim's own thread never saw -- i.e. being
 * eaten. species_try_eat() kills prey from the PREDATOR's thread, so the
 * prey's own species_rl_feedback() either ran before it died (and saw it
 * alive) or was skipped; either way the -10 death penalty never reached
 * its replay buffer, so prey could never learn to avoid predators. Called
 * once per tick after every thread has finished (single-threaded). */
void species_rl_flush_deaths(Species species[], int count) {
    for (int i = 0; i < count; i++) {
        Species *s = &species[i];
        RLAgent *ag = (RLAgent *)s->policy_data;
        if (s->alive || !ag || !ag->has_prev) continue;
        KindTerminalCtx ctx = { ag, REWARD_DEATH_PENALTY };
        rl_with_kind_lock(ag->kind, rl_kind_terminal_cb, &ctx);
        s->episode_reward += REWARD_DEATH_PENALTY;
        ag->has_prev     = 0;
        ag->reward_ready = 0;
    }
}

void rl_end_episode(void) {
    if (!g_rl_learning) return;   /* evaluation: keep the epsilon that was set */
    g_rl_epsilon *= RL_EPSILON_DECAY;
    if (g_rl_epsilon < RL_EPSILON_MIN) g_rl_epsilon = RL_EPSILON_MIN;
}

float rl_get_epsilon(void) { return g_rl_epsilon; }

/* Writes the current weights + epsilon to RL_WEIGHTS_FILE. Safe to call
 * mid-run (main() autosaves every few episodes so a crash or Ctrl+C never
 * loses hours of training). Master thread only, between ticks. */
void rl_save_weights(void) {
    FILE *f = fopen(RL_WEIGHTS_FILE, "w");
    if (f) {
        fprintf(f, "%d %d %d %d %d %d %.4f\n", KIND_COUNT, RL_INPUT_DIM, RL_NUM_ACTIONS, RL_WEIGHTS_VERSION, RL_HIDDEN_LAYERS, RL_HIDDEN_NEURONS, g_rl_epsilon);
        for (int k = 0; k < KIND_COUNT; k++) {
            if (g_kind_net[k]) genann_write(g_kind_net[k], f);
            fprintf(f, "\n");
        }
        fclose(f);
    }
}

void rl_set_epsilon(float e) { g_rl_epsilon = e < 0.0f ? 0.0f : (e > 1.0f ? 1.0f : e); }
void rl_set_learning(int on) { g_rl_learning = on ? 1 : 0; }

void species_rl_shutdown_and_save(void) {
    if (g_rl_learning) rl_save_weights();   /* an evaluation run must not overwrite trained weights */
    for (int k = 0; k < KIND_COUNT; k++) {
        if (g_kind_net[k])        genann_free(g_kind_net[k]);
        if (g_kind_target_net[k]) genann_free(g_kind_target_net[k]);
        g_kind_net[k] = NULL;
        g_kind_target_net[k] = NULL;
    }
    g_rl_agents_ready = 0;
}

/* ---------------------------------------------------------------------- */
/* Applying an action / advancing physics                                  */
/* ---------------------------------------------------------------------- */

void species_apply_action(Species *s, Action action) {
    s->move_angle  = action.move_angle;
    s->speed_scale = clampf(action.move_speed, 0.0f, 1.0f);
    /* `reactive` only matters to policy_heuristic's own wander-commitment
     * logic (see above) -- physics doesn't care how the heading was
     * chosen, just what it currently is. */
}

void species_decide_action(Species *s, const Environment *env, int count,
                            Observation *obs_out, Action *action_out) {
    /* Always hand back a well-defined (if empty) observation/action, even
     * for species that don't act (rooted plants, or the dead) -- callers
     * like main.c's trajectory logger read obs_out/action_out
     * unconditionally after this call, so an early return must never
     * leave them uninitialized. */
    if (obs_out)    memset(obs_out, 0, sizeof(*obs_out));
    if (action_out) { action_out->move_angle = 0.0f; action_out->move_speed = 0.0f; action_out->reactive = 0; }

    if (!s->alive || s->speed <= 0.0f) return;

    /* No lock: species_build_observation reads only the frozen per-tick
     * snapshot + this individual's own fields, s->policy touches only
     * this individual's own RLAgent/network-of-its-kind (each guarded by
     * its own lock internally where that's actually needed -- see
     * policy_rl), and species_apply_action touches only `s`. Nothing here
     * is shared, mutable, unsynchronized state. */
    Observation obs = species_build_observation(s, env, count);
    Action act = s->policy ? s->policy(&obs, s->policy_data) : policy_heuristic(&obs, s->policy_data);
    species_apply_action(s, act);
    if (obs_out)    *obs_out    = obs;
    if (action_out) *action_out = act;
}

void species_advance(Species *s, const Environment *env, float dt) {
    if (!s->alive || s->speed <= 0.0f) return;

    /* `dt` is SIMULATED seconds (see main's move_dt), not wall-clock time.
     * No lock: only this individual's own x/y is written, plus read-only
     * terrain. The move is cut into sub-steps no longer than half a body
     * radius so a fast animal can never tunnel through a rock in one step. */
    float step = s->speed * s->speed_scale * dt;
    if (step <= 0.0f) return;

    int nsub = (int)ceilf(step / (SPECIES_RADIUS * 0.5f));
    if (nsub < 1)  nsub = 1;
    if (nsub > 64) nsub = 64;
    float sub = step / (float)nsub;
    float cx = cosf(s->move_angle) * sub, cy = sinf(s->move_angle) * sub;

    for (int i = 0; i < nsub; i++) {
        float nx = s->x + cx, ny = s->y + cy;
        if (point_in_lake(env, nx, ny)) break;          /* lake: stop for this frame */
        push_out_of_obstacles(env, &nx, &ny);           /* rocks: slide around them */
        if (point_in_lake(env, nx, ny)) break;          /* pushed into the lake: stay put */
        s->x = clampf(nx, SPECIES_RADIUS, WORLD_W - SPECIES_RADIUS);   /* the BODY stops at the edge, */
        s->y = clampf(ny, SPECIES_RADIUS, WORLD_H - SPECIES_RADIUS);   /* not its centre */
    }
}

/* ---------------------------------------------------------------------- */
/* Eating / drinking / stats                                                */
/* ---------------------------------------------------------------------- */

int species_try_eat(Species *s, Species species[], int count) {
    if (!s->alive || s->hunger < SEEK_THRESHOLD) return 0;
    int ate = 0;
    /* Reads/writes LIVE species[] (not the snapshot) -- this is the actual
     * transactional transition, so it must see the current truth (e.g. if
     * two predators go for the same prey the same tick, whichever gets
     * the lock first should make the other's scan see it's already dead).
     * Its own lock, disjoint from grazing/kind-network locks, so a
     * predator eating never blocks a herbivore grazing or anyone's
     * network training. */
    #pragma omp critical(predation)
    {
        for (int i = 0; i < count; i++) {
            Species *other = &species[i];
            if (other == s || !other->alive) continue;
            if (other->trophic_level != s->trophic_level - 1) continue;
            float dx = other->x - s->x, dy = other->y - s->y;
            if (sqrtf(dx * dx + dy * dy) <= EAT_RANGE) {
                s->hunger = clampi(s->hunger - EAT_GAIN, 0, MAX_STAT);
                other->health = 0;
                other->alive = 0;
                other->eaten = 1;
                log_event("%s ate %s at (%.0f,%.0f)", s->name, other->name, other->x, other->y);
                ate = 1;
                break;
            }
        }
    }
    return ate;
}

/* Herbivore-grazes-patch: the trophic-2 counterpart to species_try_eat.
 * No-ops for a predator (trophic 3) or anything not hungry enough, the
 * same way species_try_eat no-ops when there's no valid prey in range. */
int species_try_graze(Species *s, Environment *env) {
    if (!s->alive || s->trophic_level != 2 || s->hunger < SEEK_THRESHOLD) return 0;
    int grazed = 0;
    /* Own lock, disjoint from predation/kind-network locks -- see
     * species_try_eat's comment above. */
    #pragma omp critical(grazing)
    {
        for (int i = 0; i < NUM_GRASS_PATCHES; i++) {
            GrassPatch *p = &env->patches[i];
            if (p->amount <= 0.0f) continue;
            float dx = p->x - s->x, dy = p->y - s->y;
            if (sqrtf(dx * dx + dy * dy) <= GRAZE_RANGE) {
                float bite = p->amount < GRAZE_BITE ? p->amount : GRAZE_BITE;
                p->amount -= bite;
                s->hunger = clampi(s->hunger - EAT_GAIN, 0, MAX_STAT);
                log_event("%s grazed at (%.0f,%.0f)", s->name, p->x, p->y);
                grazed = 1;
                break;
            }
        }
    }
    return grazed;
}

int species_try_drink(Species *s, const Environment *env) {
    if (!s->alive || s->thirst < SEEK_THRESHOLD) return 0;
    if (dist_to_lake(env, s->x, s->y) <= DRINK_RANGE) {
        s->thirst = clampi(s->thirst - DRINK_GAIN, 0, MAX_STAT);
        return 1;
    }
    return 0;
}

void species_apply_tick_stats(Species *s) {
    if (!s->alive) return;
    s->age++;

    if (s->speed > 0.0f) {
        s->hunger = clampi(s->hunger + HUNGER_PER_TICK, 0, MAX_STAT);
        s->thirst = clampi(s->thirst + THIRST_PER_TICK, 0, MAX_STAT);
    }

    if (s->hunger >= MAX_STAT || s->thirst >= MAX_STAT) {
        s->health = clampi(s->health - STARVE_DAMAGE, 0, MAX_STAT);
    }
    if (s->health <= 0) {
        s->alive = 0;
        log_event("%s died at (%.0f,%.0f)", s->name, s->x, s->y);
    }
}

/* ---------------------------------------------------------------------- */
/* Reward (for RL training)                                                 */
/* ---------------------------------------------------------------------- */

StatSnapshot species_snapshot(const Species *s) {
    StatSnapshot sn = { s->health, s->hunger, s->thirst, s->alive };
    return sn;
}

float species_compute_reward(const StatSnapshot *before, const Species *after, int ate, int drank) {
    if (!before->alive) return 0.0f; /* already dead entering this tick: nothing to score */
    if (!after->alive) return REWARD_DEATH_PENALTY;

    float r = REWARD_SURVIVE_TICK;

    if (drank) {
        int recovered = before->thirst - after->thirst;
        if (recovered > 0) r += recovered * REWARD_DRINK_SCALE;
    }
    if (ate) {
        r += REWARD_EAT_BONUS;
        int recovered = before->hunger - after->hunger;
        if (recovered > 0) r += recovered * REWARD_HUNGER_SCALE;
    }
    return r;
}

/* ---------------------------------------------------------------------- */
/* Trajectory logging (optional)                                            */
/* ---------------------------------------------------------------------- */

static FILE *g_rl_log = NULL;

void rl_log_open(const char *path) {
    if (!path) return;
    g_rl_log = fopen(path, "w");
    if (g_rl_log) {
        fprintf(g_rl_log,
            "tick,species_id,name,health,hunger,thirst,pos_x,pos_y,knows_lake,"
            "lake_dx,lake_dy,visible_count,move_angle,move_speed,reward\n");
    }
}

void rl_log_close(void) {
    if (g_rl_log) { fclose(g_rl_log); g_rl_log = NULL; }
}

void rl_log_transition(int tick, const Species *s, const Observation *obs,
                        const Action *action, float reward) {
    if (!g_rl_log) return;
    #pragma omp critical(rl_log)
    {
        fprintf(g_rl_log, "%d,%d,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.0f,%.3f,%.3f,%d,%.4f,%.3f,%.4f\n",
                tick, s->id, s->name, obs->health, obs->hunger, obs->thirst,
                obs->pos_x, obs->pos_y, obs->knows_lake, obs->lake_dx, obs->lake_dy,
                obs->visible_count, action->move_angle, action->move_speed, reward);
        fflush(g_rl_log);
    }
}
