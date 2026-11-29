/* ecosim: rule-based + evolving-brain predator/prey ecosystem. C11, OpenMP + MPI. */
#ifndef SIM_H
#define SIM_H
#include <stdint.h>
#include <stddef.h>
#include <math.h>

/* ---------- compile-time layout ---------- */
#define SENSE_MAX      12.0f   /* max sense radius == min grid cell size (3x3 cells cover any query) */
#define URGE_THR       0.5f    /* reproductive urge needed to seek / accept a mate */
#define EAT_REACH_PLANT 1.2f
#define EAT_REACH_PREY  1.8f
#define MATE_REACH     2.0f
#define LAKE_EDGE      0.5f
#define WATER_RATE     0.0005f /* water lost per tick: a full drink lasts 2000 ticks. Was 0.001 (1000 ticks): lakes are
                                * ~30 units apart and animals see 5-11, so finding one is luck, and thirst killed 30-40% of
                                * rabbits and more foxes than hunger did. Real rabbits and foxes also get water from food. */
#define DRINK_RATE     0.08f
#define DEHYDRATION_COST 0.4f  /* extra energy loss per tick at zero water */
#define GEST_LO        50.0f
#define GEST_HI        400.0f

/* ---- mate scent: long-range, omnidirectional, no line of sight ----
 * Vision ends at the sense radius (<= 12) but the world is 240-400 wide, so a sparse species (the predators) could
 * almost never find a mate: well-fed foxes died out because they met too rarely. Every mate-ready animal now leaves
 * scent on a coarse grid; others smell ready animals of the opposite sex in the 3x3 coarse cells around them. */
#define SCENT_CELL     40.0f   /* coarse grid cell (>= 3x SENSE_MAX): range of smell is about 1.5 cells */
#define SCENT_LEN      25.0f   /* scent strength of one animal at distance d: 1 / (1 + (d/SCENT_LEN)^2) */
#define SCENT_FIX      256.0f  /* positions are summed as integers in 1/256 units (exact, order-independent) */

/* ---- a changing world: which plant is poisonous ----
 * Plants come in two colours (A = even index, B = odd index). In the changing world (default, --env changing) one
 * colour is nutritious and the other poisonous, and which is which flips at random moments (on average every
 * env_period ticks, about one rabbit lifetime, on an independent schedule per island). A genome cannot know which
 * colour is safe today; only an animal's own experience can. In --env static both colours are always nutritious. */
enum { ENV_STATIC = 0, ENV_CHANGING = 1 };
static inline int plant_type(int p) { return p & 1; }

/* ---- senses without labels (neural brain) ----
 * Sight shows shapes, not identities: plant colour A, plant colour B, "an animal" (rabbit, fox or harmless deer look
 * alike), water. Identity is in the smell: five odours (fox, rabbit, deer, and the in-heat pheromones of the animal's
 * own species, female and male), each with a strength and a direction. Which input slot carries which odour is shuffled
 * per island (World.perm), so an island's genes can come to "know" its code (instinct) but a migrant's do not.
 * Nothing tells an animal what an odour means: it finds out from what follows it. */
enum { CH_PLANT_A = 0, CH_PLANT_B, CH_ANIMAL, CH_WATER, NN_CH };          /* vision channels */
enum { OD_FOX = 0, OD_RABBIT, OD_DEER, OD_HEAT_F, OD_HEAT_M, N_ODOUR };   /* odour types (inputs use perm slots) */
extern const char *ODOUR_NAME[N_ODOUR];

/* ---- anticipation: what each animal expects from what it senses ----
 * A linear critic over cue features: V = sum_j (innate_j + learned_j) * phi_j, with phi = [odour strength per slot,
 * sight of plant A, sight of plant B, sight of water, 1]. Learned by TD(lambda); its prediction error (dopamine-like)
 * also trains the steering. The values of the cues double as their valence: animals turn toward cues they value and
 * away from cues they fear, and fear makes them run (an innate rule; WHICH cues and HOW MUCH is learned). */
#define NF (N_ODOUR + 4)
enum { F_PLANT_A = N_ODOUR, F_PLANT_B, F_WATER, F_BIAS };
/* per-creature learning state (not inherited unless Lamarck): learned values, TD trace, attention, last features,
 * habituation level of each cue (sensory adaptation), running mean square of each trace (per-cue step size),
 * fast / slow average surprise, last prediction */
#define LS_DV   0
#define LS_Z    (LS_DV + NF)
#define LS_ATT  (LS_Z + NF)
#define LS_PHI  (LS_ATT + NF)
#define LS_MU   (LS_PHI + NF)
#define LS_N    (LS_MU + NF)
#define LS_SF   (LS_N + NF)
#define LS_SS   (LS_SF + 1)
#define LS_VP   (LS_SS + 1)
#define NN_LS   (LS_VP + 1)

/* ---- neural brain: senses -> recurrent (Elman) hidden layer -> [turn, speed] + eat decision + valence taxis ----
 * inputs : NN_RAYS rays x NN_CH sight channels (value = 1 - dist/sense)
 *          + energy, water, urge, pregnant, female
 *          + per odour slot: strength, ahead, left
 *          + taste (+1 only plant A within reach / -1 only plant B / 0 none or both)     (NN_IN = 41)
 * hidden : NN_H tanh units fed by the inputs AND their own previous state (memory)
 * steering: turn (tanh * NN_MAX_TURN rad/tick), speed fraction (sigmoid), read out from the hidden units, plus the
 *          taxis toward / away from valued cues
 * eat    : the animal's value of swallowing a plant of colour A or B, Q(A) = eat_b + eat_w, Q(B) = eat_b - eat_w.
 *          Among the plants within reach it picks the better-valued colour and swallows it if that value is positive.
 *          Innate values are genes; the learned correction follows the delta rule (Rescorla-Wagner, the classic
 *          model of conditioned taste aversion), so one or two bad meals are enough.
 * genome layout after the N_GENES trait genes: Wx[H][IN] Wh[H][H] bh[H] Wo[STEER][H] bo[STEER] eat_b eat_w
 *          | innate cue values v0[NF] | taxis gain gene | critic learning-rate gene | steering learning-rate gene */
#define NN_RAYS 5
#define IN_SMELL (NN_RAYS*NN_CH + 5)             /* first smell input (after rays and the 5 body inputs) */
#define NN_IN   (IN_SMELL + 3*N_ODOUR + 1)
#define IN_TASTE (NN_IN - 1)
#define NN_H    16
enum { OUT_TURN = 0, OUT_SPEED, NN_STEER };
#define NN_OUTW (NN_STEER*NN_H + NN_STEER + 2)   /* the part that learns in a lifetime: steering readout + eat values */
#define RO_EAT_B (NN_STEER*NN_H + NN_STEER)      /* (index inside that block) innate value of any plant */
#define RO_EAT_W (RO_EAT_B + 1)                  /* value difference between colour A (+) and B (-) */
#define OFF_WX  0
#define OFF_WH  (OFF_WX + NN_H*NN_IN)
#define OFF_BH  (OFF_WH + NN_H*NN_H)
#define OFF_WO  (OFF_BH + NN_H)
#define OFF_BO  (OFF_WO + NN_STEER*NN_H)
#define OFF_V0  (OFF_WO + NN_OUTW)               /* innate value of each cue (instinct; evolves) */
#define OFF_GTAX (OFF_V0 + NF)                   /* log taxis gain: how strongly values steer */
#define OFF_GLV (OFF_GTAX + 1)                   /* log learning rate of the cue values ("how much to learn") */
#define OFF_GLA (OFF_GLV + 1)                    /* log learning rate of the steering */
#define NN_NW   (OFF_GLA + 1)
#define NN_MAX_TURN    0.6f
#define NN_RAY_SPACING 0.6981317f                /* 40 degrees: 5 contiguous beams = 200 degree field, blind behind */
#define NN_WCLIP       4.0f

enum { RABBIT = 0, FOX = 1, N_SPECIES = 2 };
enum { G_SPEED = 0, G_SENSE, G_URGE, G_GEST, G_DESIR, N_GENES };
enum { ACT_NONE = 0, ACT_EAT_PLANT, ACT_EAT_PREY, ACT_MATE, ACT_DRINK };
enum { BRAIN_RULE = 0, BRAIN_NN = 1 };
enum { LEARN_OFF = 0, LEARN_BALDWIN = 1, LEARN_LAMARCK = 2 };
enum { DEAD_NONE = 0, DEAD_STARVE, DEAD_THIRST, DEAD_AGE, DEAD_EATEN, N_DEATH };
enum { MALE = 0, FEMALE = 1 };
/* what a creature is doing right now (debugging label, set by decide()) */
enum { ST_WANDER = 0, ST_FLEE, ST_SEEK_FOOD, ST_SEEK_WATER, ST_SEEK_MATE, ST_EATING, ST_DRINKING, ST_MATING,
       ST_SEARCH_FOOD, ST_SEARCH_WATER, ST_SEARCH_MATE, N_STATE };
extern const char *STATE_NAME[N_STATE];
/* tick phases timed for the profile (--profile): which are parallel and which are serial is the Amdahl story */
enum { PH_GRID = 0, PH_SENSE, PH_MOVE, PH_RESOLVE, PH_HOUSE, PH_PLANTS, PH_STATS, PH_COMM, N_PHASE };
extern const char *PHASE_NAME[N_PHASE];

extern const float GENE_LO[N_GENES], GENE_HI[N_GENES];
extern const char *GENE_NAME[N_GENES];

/* ---------- parameters ---------- */
typedef struct {
    float max_energy, food_gain, newborn_energy;
    float base_cost, speed_cost, sense_cost, preg_cost, birth_cost;
    int   litter, max_age, mature_age;
    float init_gene[N_GENES];
} SpeciesParams;

typedef struct {
    float world;                 /* side length of the square world */
    int   cap;                   /* max creature slots */
    int   n_plants, n_lakes;
    float lake_r, plant_regrow;
    int   init[N_SPECIES];
    int   fox_release;           /* tick at which predators are released (0 = at start) */
    int   ticks;
    uint64_t seed;
    int   brain;                 /* BRAIN_RULE or BRAIN_NN */
    int   learn;                 /* LEARN_*: within-lifetime RL on the readout layer */
    int   env;                   /* ENV_CHANGING (one plant colour poisonous, flips) or ENV_STATIC (both nutritious) */
    float env_period;            /* mean ticks between flips of the poisonous colour (each gap uniform in 0.5-1.5x) */
    int   env_start;             /* tick the poison starts (before it both colours are food: founders evolve to forage) */
    float poison;                /* energy a rabbit loses by eating the poisonous colour */
    float lr, explore, elig_decay; /* learning rate (steering), exploration noise sigma, eligibility-trace decay */
    float eat_alpha;             /* eat decision: delta-rule learning rate of a colour's value */
    float eat_forget;            /* per tick, learned taste values fade back toward the innate ones (retry old aversions) */
    float eat_split;             /* share of a taste lesson that goes to "plants in general" (0.5 = colours independent) */
    float drive_k;               /* learning reward = drive_k * (drop of the homeostatic deficit, see drive_deficit) */
    float forget;                /* per tick, learned changes decay back toward the inherited weights by this fraction */
    float mate_reward;          /* learning reward to both partners when a mating succeeds */
    /* anticipation (critic), attention, when to learn, innate warnings, harmless deer */
    float td_gamma, td_lambda;   /* critic: discount per tick, eligibility-trace decay */
    float alpha_v;               /* base learning rate of the cue values (times the gene factor and the surprise factor) */
    float val_forget;            /* per tick, learned cue values fade back to the innate ones (extinction) */
    float att_eta, att_init;     /* attention: learning rate (Mackintosh), starting attention of a newborn */
    float habituate;             /* per tick, how fast a cue's "usual level" follows it (sensory adaptation) */
    float surprise_fast, surprise_slow; /* averaging rates of |prediction error|: their ratio speeds learning up or down */
    float taxis_k, fear_gain;    /* how strongly cue values steer (times the gene factor); how much fear speeds running */
    float alarm, alarm_r;        /* innate warning: rabbits within alarm_r of a rabbit being killed feel -alarm */
    int   n_deer;                /* harmless wanderers: look like an animal, smell of their own, never matter */
    float mut_rate, mut_sigma;   /* trait genes: prob per gene, sigma as fraction of range */
    float w_mut_rate, w_mut_sigma; /* brain weights */
    float inst_mut_rate, inst_mut_sigma; /* instinct genes (innate cue values, taxis gain, learning rates) */
    float p_kill;                /* fox catch success when in reach */
    int   n_refuges;             /* thicket refuges: discs where rabbits are hard to catch */
    float refuge_r, refuge_safety; /* radius; catch-probability multiplier for a rabbit inside a refuge */
    float near_miss;             /* reward penalty a prey gets when a predator attacks it and fails (learning signal) */
    float desir_cost;            /* extra energy per tick for males = desir_cost * desirability gene */
    float mate_energy;           /* female needs this fraction of max energy to conceive (male needs half of it) */
    int   migrate_every, migrate_k;
    int   stats_every, snap_every;
    char  outdir[256];
    int   scan_cap;              /* max creatures examined per grid cell per perception (0 = unlimited): crowding safeguard */
    int   checkpoint_every;      /* write the population file every T ticks (0 = only at the end) */
    float time_limit;            /* stop cleanly after this many wall seconds (0 = none) */
    char  save_path[256], load_path[256];   /* population checkpoint prefix / file */
    SpeciesParams sp[N_SPECIES];
} Params;

Params params_default(void);

/* ---------- world (struct of arrays) ---------- */
typedef struct {
    Params P;
    int GL;                        /* genome length = N_GENES (+ NN_NW) */
    int n_slots, n_free, *free_list;
    /* creature state: alive 0=free 1=alive 2=dead-pending */
    uint8_t *alive, *species, *sex, *act, *dead_cause, *birth_flag, *state;
    float *x, *y, *vx, *vy, *heading, *spd, *energy, *water, *urge, *preg;
    int   *age, *act_target;
    float *genome;                 /* cap * GL */
    float *pgenome;                /* father genome stored while pregnant, cap * GL */
    uint64_t *rng;                 /* per-creature RNG state */
    float *reward;                 /* per-tick EVENT reward (mating, near miss, ...); the learner adds the homeostatic part */
    /* neural brain state (allocated only for BRAIN_NN) */
    float *hid, *elig, *dW, *rbase; /* hidden state, eligibility trace, learned readout delta, reward baseline */
    float *dprev;                 /* last tick's homeostatic deficit (PHI_NONE = not yet known) */
    float *ls;                    /* cap * NN_LS learning state (see LS_*) */
    float *sense_rd;              /* cap * 2 * N_ODOUR, per odour TYPE: strength sensed, cos(movement, odour direction) */
    int   perm[N_ODOUR];          /* this island's smell code: odour type -> input slot */
    /* deer: harmless wanderers (no brain, no genes, never born or die), and their grid (same cells as creatures) */
    float *deer_x, *deer_y, *deer_h;
    int *dcell_start, *dcell_items, *dcell_of;
    uint64_t deer_rng;
    /* spatial grid over creatures */
    int gnx; float cell;
    int *cell_of, *cell_start, *cell_cursor, *cell_items;
    /* mate scent: coarse grid, per (species, sex, cell): count, sum x, sum y of mate-ready animals; rebuilt every tick */
    int snx; float scell;
    float *scent;
    int64_t *scent_acc;            /* fixed-point accumulator for the parallel build (see world_step) */
    /* plants (static positions, regrow) + their grid */
    float *px, *py, *p_timer; uint8_t *p_alive;
    int *pcell_start, *pcell_items;
    /* lakes */
    float *lx, *ly;
    /* refuges (static, same positions on every rank / after a checkpoint load) */
    float *rx, *ry;
    /* bookkeeping */
    long tick;
    int  pop[N_SPECIES];
    long births[N_SPECIES], deaths[N_SPECIES][N_DEATH];
    long cap_hits;                 /* births refused because the population cap was full */
    long meals[2];                 /* plant meals since the last stats row: [0] nutritious, [1] poisonous */
    int  env_good;                 /* changing world: the colour that is nutritious right now */
    long env_next;                 /* tick of the next flip */
    uint64_t env_rng;              /* private stream for the flip schedule (replayed exactly after a checkpoint load) */
    uint64_t rng_world;
    double t_phase[N_PHASE];       /* accumulated wall seconds per tick phase (profiling, see PHASE_NAME) */
} World;

typedef struct {
    long tick; int pop[N_SPECIES]; int plants;
    long births[N_SPECIES], deaths[N_SPECIES][N_DEATH];
    double mean[N_SPECIES][N_GENES];
    double energy[N_SPECIES];
    double move[N_SPECIES];        /* mean fraction of its top speed (speed gene) an animal actually uses: behaviour */
    int max_cell;                  /* most creatures in one grid cell (crowding diagnostic) */
    int good_plant;                /* colour that is nutritious now (-1 in the static world) */
    long meals[2];                 /* plant meals in this interval: nutritious, poisonous */
} Stats;

/* what the neural animals believe and do, per species and odour TYPE (means over living animals; NaN if none) */
typedef struct {
    double innate[N_SPECIES][N_ODOUR];   /* inherited value of the odour (instinct) */
    double value[N_SPECIES][N_ODOUR];    /* innate + learned */
    double attn[N_SPECIES][N_ODOUR];     /* attention */
    double toward[N_SPECIES][N_ODOUR];   /* cos(movement, direction of the odour) among animals that smell it (> 0.2):
                                          * +1 = walks straight to it, -1 = runs straight away */
    double lr_v[N_SPECIES], lr_a[N_SPECIES], taxis[N_SPECIES]; /* gene factors: value / steering learning rate, taxis */
    double surprise[N_SPECIES];          /* fast / slow average |prediction error| (> 1: learning is sped up) */
} BrainStats;
void world_brain_stats(const World *w, BrainStats *b);

World *world_create(const Params *p, int rank);
void   world_init(World *w);
void   world_destroy(World *w);
void   world_step(World *w);
void   world_stats(World *w, Stats *s, int reset_counters);
void   world_snapshot(const World *w, const char *path);
/* population checkpoints: genomes (incl. neural weights), learned deltas, bodies, plants. 0 = ok */
int    world_save(const World *w, const char *path);
int    world_load(World *w, const char *path);
/* migration (island model): buf layout = [count, then count records of
 * (species, sex, energy, age, water, genome..., learned readout delta, learned cue values (neural brain only))] */
int    world_migrant_buflen(const World *w, int k);
void   world_pack_migrants(World *w, int k, float *buf);
void   world_unpack_migrants(World *w, const float *buf);

/* ---------- brains / perception ---------- */
typedef struct {
    int   has_thr, has_food, has_mate, has_water, in_lake;
    int   food_id, mate_id, food_kind;
    int   plant_id[2];                 /* nearest plant of each colour (-1 none) and its squared distance */
    float plant_d2[2];
    float thr_dx, thr_dy, thr_d, food_dx, food_dy, food_d;
    float mate_dx, mate_dy, mate_d, w_dx, w_dy, w_d;
    float ray[NN_RAYS * NN_CH];      /* egocentric vision, filled only for BRAIN_NN */
    /* smell per odour TYPE (neural brain only): summed source weight, and summed unit direction (world frame) */
    float sw[N_ODOUR], sx[N_ODOUR], sy[N_ODOUR];
} Percept;
static inline float smell_strength(const Percept *P, int o) { return P->sw[o] / (1.0f + P->sw[o]); }

void perceive(const World *w, int i, Percept *P);
void decide(World *w, int i, const Percept *P);          /* sets act, target, vx, vy, spd */
void world_observe(const World *w, int i, float *obs);   /* NN_IN floats: the observation vector (RL / NN input) */

/* ---------- small helpers ---------- */
static inline uint64_t rng_next(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline float rng_f(uint64_t *s) { return (float)(rng_next(s) >> 40) * (1.0f / 16777216.0f); }
static inline float rng_gauss(uint64_t *s) {
    float a = rng_f(s) + rng_f(s) + rng_f(s) + rng_f(s);
    return (a - 2.0f) * 1.7320508f;
}
static inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
static inline int cell_coord(const World *w, float v) {
    int c = (int)(v / w->cell);
    return c < 0 ? 0 : (c >= w->gnx ? w->gnx - 1 : c);
}
static inline int scent_coord(const World *w, float v) {
    int c = (int)(v / w->scell);
    return c < 0 ? 0 : (c >= w->snx ? w->snx - 1 : c);
}
/* ready to mate right now: mature, urge above threshold, and (female) not already pregnant */
static inline int mate_ready(const World *w, int j) {
    if (w->age[j] < w->P.sp[w->species[j]].mature_age || w->urge[j] < URGE_THR) return 0;
    return (w->sex[j] == FEMALE) ? (w->preg[j] < 0.0f) : 1;
}
#define PHI_NONE (-1e30f)
static inline int env_poison_on(const World *w) { return w->P.env == ENV_CHANGING && w->tick >= w->P.env_start; }
static inline int plant_good(const World *w, int p) { return !env_poison_on(w) || plant_type(p) == w->env_good; }
/* homeostatic deficit (Keramati & Gutkin 2014): distance of the body from "full and watered", D = |(hunger, thirst)|.
 * The learning reward is its drop. Food and water are on the same scale (fractions of capacity), the scarcer need
 * counts more, and every energy or water change is included (metabolism, dehydration, meals, drinking). */
static inline float drive_deficit(const World *w, int i) {
    float h = 1.0f - w->energy[i] / w->P.sp[w->species[i]].max_energy; if (h < 0) h = 0;
    float t = 1.0f - w->water[i];
    return sqrtf(h * h + t * t);
}
#endif
