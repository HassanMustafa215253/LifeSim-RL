#ifndef ECOSYSTEM_TYPES_H
#define ECOSYSTEM_TYPES_H

/* ============================================================================
 * ecosystem_types.h
 *
 * Shared constants and structs used by the simulation layer
 * (ecosystem_sim.*), the rendering layer (ecosystem_render.*), and now the
 * RL scaffolding built into the simulation layer itself.
 *
 * COORDINATE SYSTEM: everything lives on a continuous plane, in
 * floating-point "world units" (the renderer treats these as pixels 1:1).
 * There is no grid.
 *
 * RL ARCHITECTURE (the "template"): every species carries a `policy`
 * function pointer. Each simulation tick, the perception layer builds a
 * fixed-size Observation for a species, hands it to that function, gets
 * back an Action (a heading + speed), and applies it. Every species now
 * uses `policy_rl` (a real, from-scratch-learned policy: a small neural
 * network, one per individual, trained online with one-step Q-learning --
 * see ecosystem_sim.c / genann.h) as its default. The old hand-written
 * `policy_heuristic` (scripted "walk straight at water/prey" AI) is kept
 * in the source only as an optional baseline to compare against -- no
 * species is wired to it by default any more, so nothing starts out
 * already knowing where the lake is or what to do when hungry. Swapping
 * in a different policy means writing a new function with the same
 * signature and pointing `species.policy` (and `policy_data`, its opaque
 * context/weights pointer) at it -- nothing else in the program needs to
 * change.
 *
 * This header must stay free of any raylib types (Color, Vector2, ...) --
 * that's what keeps ecosystem_sim.c a pure, renderer-agnostic simulation.
 * ============================================================================
 */

/* ---------------------------------------------------------------------- */
/* World configuration (continuous plane, in world units)                  */
/* ---------------------------------------------------------------------- */

#define WORLD_W         2400.0f
#define WORLD_H         1200.0f

/* Population, by trophic role. One OS/OpenMP thread is spawned per
 * individual (see ecosystem_main.c's `#pragma omp parallel
 * num_threads(NUM_SPECIES)`), and each individual gets its own
 * independently-learned neural-network policy -- there is no weight
 * sharing between individuals, even of the same kind. Grass is NOT here:
 * it isn't an agent any more, just regenerating food areas on the map --
 * see GrassPatch / NUM_GRASS_PATCHES below. */
/* POPULATION: 18 prey to 4 predators. It used to be 14 prey to 12 predators --
 * an upside-down food chain: every predator needs a meal about every 30 ticks,
 * so 12 of them wanted ~70 kills per episode from 14 prey and everything
 * starved by about tick 60 whatever it learned. Headless tests (400 episodes
 * of training, then a frozen 60-episode evaluation) with 18:4 vs 14:12:
 * prey life 86 vs 62, drinks per prey 2.7 vs 1.4, predator life 82 vs 73. */
#ifndef NUM_RABBITS
#define NUM_RABBITS      10   /* trophic 2, grazes GrassPatches */
#endif
#ifndef NUM_DEER
#define NUM_DEER         8   /* trophic 2, grazes GrassPatches */
#endif
#ifndef NUM_FOXES
#define NUM_FOXES        2   /* trophic 3, eats trophic 2 */
#endif
#ifndef NUM_WOLVES
#define NUM_WOLVES       1   /* trophic 3, eats trophic 2 */
#endif
#ifndef NUM_HAWKS
#define NUM_HAWKS        1   /* trophic 3, eats trophic 2 */
#endif

#define NUM_SPECIES     (NUM_RABBITS + NUM_DEER + NUM_FOXES + NUM_WOLVES + NUM_HAWKS)

/* The lake is RE-ROLLED every episode (size and position, from the episode
 * seed, so a given seed still reproduces the same world). A fixed lake let
 * the network simply memorise where it is from its own x/y position, which
 * made "knows_lake" / exploring for water pointless. With LAKE_RANDOMIZE 1
 * the only way to find water is to look for it. Set to 0 to get the old
 * fixed lake (LAKE_X0/Y0/W/H) back. */
#define LAKE_RANDOMIZE  1
#define LAKE_MIN_W      450.0f
#define LAKE_MAX_W      800.0f
#define LAKE_MIN_H      280.0f
#define LAKE_MAX_H      500.0f
#define LAKE_X0         850.0f   /* fixed-lake fallback (LAKE_RANDOMIZE 0) */
#define LAKE_Y0         390.0f
#define LAKE_W          700.0f
#define LAKE_H          420.0f

#define SHORE_MARGIN        55.0f   /* width of the drawn "damp" band around the lake */
#define SHORE_STAND_DIST    22.0f   /* how far outside the lake's edge a thirsty species stands */
#define DRINK_RANGE         45.0f   /* how close counts as "close enough to drink" */

/* Static circular obstacles (rocks/thickets). They block BOTH movement
 * (species_advance() slides animals around them) and line of sight -- see
 * has_line_of_sight() in ecosystem_sim.c. */
#define NUM_OBSTACLES   16
#define SPECIES_RADIUS  18.0f
#ifndef RL_WALL_SENSE
#define RL_WALL_SENSE   1       /* 1 = feed the nearest-wall proximity/direction to the network, 0 = zeros */
#endif
#define WALL_SENSE      240.0f  /* animals sense the world edge within this distance (see obs_to_vector) */   /* body radius used for obstacle collision */

/* How much simulated time one tick represents. Movement per tick is
 * speed * TICK_SIM_SECONDS no matter what the "Tick delay" slider says, so
 * the slider only changes how fast the simulation plays, not how far an
 * animal travels between two decisions. */
#define TICK_SIM_SECONDS 1.0f

/* Grass: scattered map areas (like the lake, but many small ones) that
 * hold a depleting/regrowing amount of food, not an agent. A herbivore
 * that grazes one eats into `amount`; it slowly regrows on its own every
 * tick, whether or not anything is standing on it. Perception-wise a
 * patch with food left is just another thing species_build_observation()
 * can spot within SIGHT_RANGE + line of sight, exactly like a nearby
 * animal -- see the VisibleEntity loop in ecosystem_sim.c. */
#define NUM_GRASS_PATCHES       16
#define GRASS_PATCH_MIN_RADIUS  45.0f
#define GRASS_PATCH_MAX_RADIUS  85.0f
#define GRASS_PATCH_MAX_FOOD    100.0f
#define GRASS_REGROW_PER_TICK   0.12f  /* full regrow from empty takes ~800 ticks */
#define GRAZE_RANGE             70.0f  /* how close a herbivore must be to graze */
#define GRAZE_BITE              40.0f  /* food removed from a patch per successful graze */

#define MAX_STAT        100
#ifndef HUNGER_PER_TICK
#define HUNGER_PER_TICK 2
#endif
#ifndef THIRST_PER_TICK
#define THIRST_PER_TICK 3
#endif
#define STARVE_DAMAGE   4
#define EAT_GAIN        60
#define DRINK_GAIN      70
#define SIGHT_RANGE     190.0f  /* world units a species can perceive out to -- used for BOTH
                                  * spotting prey and spotting the lake, so there is exactly
                                  * one perception radius in the whole simulation */
/* Kill/eat radius. It was 80 units -- over four times a sprite's radius --
 * so prey were removed with a predator still visibly far away, and a prey
 * that first spotted a predator (sight is 190) usually had a single
 * decision before dying. 45 is still generous (two body radii touch at 36)
 * but leaves prey several ticks to react to a chase. */
#define EAT_RANGE       45.0f

/* A wandering species commits to one random heading for a few ticks
 * (rather than re-rolling every single tick) so motion reads as
 * purposeful gliding instead of jitter. This lives at the *policy* level
 * (see HeuristicState in ecosystem_sim.c) -- it's a property of the
 * scripted baseline AI, not of the environment itself. */
#define WANDER_MIN_TICKS    3
#define WANDER_MAX_EXTRA    5

#define SEEK_THRESHOLD  40      /* hunger/thirst level at which a species stops wandering and acts */

#define DEFAULT_TICK_DELAY_MS 999
#define MIN_TICK_DELAY_MS     50
#define MAX_TICK_DELAY_MS     1000

#define LOG_LINES       8

/* One episode (for RL purposes) ends after this many ticks even if
 * nothing has gone extinct, so training data comes in bounded-length
 * rollouts -- the same reason Gym/PettingZoo envs expose a
 * `max_episode_steps` / `max_cycles`. */
#define MAX_EPISODE_TICKS   174    /* random-acting animals are all dead by ~tick 176, so one
                                    * episode is about "how long can you survive" */

/* --- reward shaping (for RL training) ------------------------------------ */
#define REWARD_SURVIVE_TICK   0.01f   /* small "still alive" bonus, every tick */
#define REWARD_DRINK_SCALE    0.02f   /* * thirst points recovered by drinking */
#define REWARD_HUNGER_SCALE   0.01f   /* * hunger points recovered by eating */
#define REWARD_EAT_BONUS      5.0f    /* flat bonus for a successful kill/eat */
#define REWARD_DEATH_PENALTY (-10.0f) /* one-off penalty the tick a species dies */

/* --- policy_rl hyperparameters (one-step online Q-learning, see
 * ecosystem_sim.c) -------------------------------------------------------- */
#define RL_HIDDEN_LAYERS    2        /* hidden layers in each individual's Q-network */
#ifndef RL_HIDDEN_NEURONS
#define RL_HIDDEN_NEURONS   32       /* neurons per hidden layer */
#endif
#define RL_NUM_ACTIONS      9        /* 8 compass headings @ full speed + "rest" */
#ifndef RL_LEARNING_RATE
#define RL_LEARNING_RATE    0.005   /* was 0.05: with 32 replay updates per tick that was too aggressive */
#endif
#ifndef RL_GAMMA
#define RL_GAMMA            0.95f
#endif
#define RL_EPSILON_START    1.0f     /* fully random exploration at the very first episode */
#define RL_EPSILON_MIN      0.05f    /* always keep a little exploration */
#ifndef RL_EPSILON_DECAY
#define RL_EPSILON_DECAY    0.97f    /* multiplied into epsilon once per completed episode (~100 episodes to reach the minimum) */
#endif
#define RL_WEIGHTS_FILE     "rl_weights.dat"  /* learned weights persist across program runs */
#define RL_WEIGHTS_VERSION  4   /* bump when the world/observation changes so stale weights are ignored (2 = randomised lake, 3 = kill radius 45 + predator slot) */

/* Experience replay (per kind, shared by every individual of that kind --
 * see the RL agent bookkeeping comment in ecosystem_sim.c). Training off
 * a random past minibatch instead of only the single latest transition
 * decorrelates training samples and reuses experience instead of
 * discarding each transition right after it's seen once. */
#ifndef RL_REPLAY_CAPACITY
#define RL_REPLAY_CAPACITY   8192  /* transitions kept per kind (was 512, i.e. barely one episode of memory) */
#endif
#ifndef RL_REPLAY_BATCH
#define RL_REPLAY_BATCH      32    /* transitions trained on per resolved transition */
#endif
#ifndef RL_REPLAY_MIN_SIZE
#define RL_REPLAY_MIN_SIZE   256   /* don't sample until the buffer has at least this many */
#endif

/* --- training aids (all are representation / credit-assignment fixes; none
 * tells an animal WHAT to do) --------------------------------------------- */
#ifndef RL_SHAPING_K
#define RL_SHAPING_K        2.0f   /* strength of the potential-based "getting closer to what I need" bonus; 0 = off */
#endif
#ifndef RL_TD_CLIP
#define RL_TD_CLIP          1.0    /* |target - Q| is clipped to this before backprop (stability); 0 = off */
#endif
#ifndef RL_EXPLORE_HOLD
#define RL_EXPLORE_HOLD     5      /* a random exploratory action is held this many ticks (1 = old jitter) */
#endif
#ifndef RL_FEAR_K
#define RL_FEAR_K           6.0f   /* prey only: potential-based bonus for keeping distance from a visible predator (0 = off) */
#endif
#ifndef RL_TARGET_SYNC_CALLS
#define RL_TARGET_SYNC_CALLS 200   /* also refresh a kind's target network every this many training calls (0 = once per episode only) */
#endif
#define RL_DIST_NORM        1000.0f /* distances fed to the network are divided by this (then clamped to 1) */

/* ---------------------------------------------------------------------- */
/* Terrain                                                                  */
/* ---------------------------------------------------------------------- */

typedef struct {
    float x, y, radius;
} Obstacle;

/* A grazing area, not an agent: `amount` (0..max_amount) depletes when a
 * herbivore grazes it (species_try_graze) and regrows on its own every
 * tick (environment_regrow_patches), whether or not anything visits. */
typedef struct {
    float x, y, radius;
    float amount;
    float max_amount;
    float regrow_rate;
} GrassPatch;

typedef struct {
    float lake_x0, lake_y0, lake_w, lake_h;
    Obstacle   obstacles[NUM_OBSTACLES];
    GrassPatch patches[NUM_GRASS_PATCHES];
} Environment;

/* ---------------------------------------------------------------------- */
/* RL scaffolding: Observation / Action / Policy                           */
/* ---------------------------------------------------------------------- */

/* Nearest-K visible entities included in an observation. Fixed size (like
 * `predator_observe_count` / `prey_observe_count` in marl-aquarium, or the
 * fixed per-agent state vector in MPE) so the observation is a constant
 * shape regardless of how many other species exist -- required for almost
 * every RL library's fixed-size input assumption. */
#define MAX_VISIBLE     4

/* Flattened length of the vector policy_rl feeds into its neural network:
 * health, hunger, thirst, pos_x, pos_y, knows_lake, lake_dx, lake_dy, then
 * (dx, dy, trophic, is_prey) for each of the MAX_VISIBLE nearest entities.
 * Fixed-size for the same reason Observation itself is fixed-size. */
#define RL_INPUT_DIM    (3 + 2 + 1 + 3 + MAX_VISIBLE * 5 + 4 + 3)   /* + nearest-predator slot + wall sense */

typedef struct {
    float dx, dy;      /* offset to the entity, normalized by SIGHT_RANGE, in [-1, 1] */
    float trophic;      /* entity's trophic level / 3, in (0, 1] */
    float is_prey;       /* 1.0 if this entity is edible by the observer, else 0.0 */
} VisibleEntity;

typedef struct {
    /* Own body state, normalized to [0, 1] so nothing here is affected by
     * MAX_STAT or world-size tuning later. */
    float health, hunger, thirst;
    float pos_x, pos_y;

    /* Persistent memory of the lake (see build_observation): 0 until the
     * species has actually been within sight of it at least once. */
    float knows_lake;
    float lake_dx, lake_dy;   /* direction to the remembered lake point, normalized, [-1,1] */

    /* Nearest visible entities (distance AND line-of-sight gated), nearest
     * first. Unused slots are zeroed. */
    int visible_count;
    VisibleEntity visible[MAX_VISIBLE];
} Observation;

/* A velocity command: "head this way, at this fraction of my max speed" --
 * a continuous action space, matching the "acceleration/velocity" style
 * action used in MPE/`simple_tag` rather than a small discrete action set.
 * `reactive` isn't something a policy needs to think hard about: 1 means
 * "this is an urgent decision, apply it exactly"; 0 just tells the casual
 * wander behaviour it's allowed to hold its current heading a while
 * longer. A learned policy can always just leave it at 1. */
typedef struct {
    float move_angle;   /* radians, any value */
    float move_speed;   /* fraction of the species' max speed, clamped to [0, 1] */
    int   reactive;
} Action;

/* The seam a trained policy plugs into. `user_data` is whatever opaque
 * context the policy needs (an RNG state for a scripted policy, a
 * pointer to loaded network weights for a trained one, etc). */
typedef Action (*PolicyFn)(const Observation *obs, void *user_data);

/* ---------------------------------------------------------------------- */
/* Species                                                                  */
/* ---------------------------------------------------------------------- */

typedef struct {
    int         id;
    char        name[32];

    float       x, y;              /* continuous world position */
    float       move_angle;        /* current commanded heading (radians) */
    float       speed_scale;       /* current commanded speed, fraction of `speed`, [0,1] */

    int         health, thirst, hunger;
    int         trophic_level;     /* 1 = lowest ... 3 = highest */
    int         alive;
    float       speed;             /* world units per second at speed_scale = 1; 0 = doesn't move */
    int         age;

    /* Perception memory: has this individual ever seen the lake, and
     * where. Persists until the species dies / the episode resets. */
    int         knows_lake;
    float       known_lake_x, known_lake_y;

    /* RL bookkeeping */
    PolicyFn    policy;            /* decision function; defaults to policy_heuristic */
    void       *policy_data;       /* opaque context passed back to `policy` untouched */
    float       episode_reward;    /* cumulative reward this life, for logging/analysis */
    int         drinks, meals;     /* successful drinks / grazes+kills this episode (progress stats) */
    int         eaten;             /* 1 if this animal was killed by a predator (vs. starving/thirst), for stats */
} Species;

#endif /* ECOSYSTEM_TYPES_H */

