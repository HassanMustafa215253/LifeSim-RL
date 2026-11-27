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
#define WATER_RATE     0.001f /* water lost per tick */
#define DRINK_RATE     0.08f
#define DEHYDRATION_COST 0.4f  /* extra energy loss per tick at zero water */
#define GEST_LO        50.0f
#define GEST_HI        400.0f

/* ---- neural brain: egocentric ray vision -> recurrent (Elman) hidden layer -> [turn, speed] ----
 * inputs : NN_RAYS rays x NN_CH channels (food, threat, mate, water; value = 1 - dist/sense, 0 if none)
 *          + energy, water, urge, pregnant                                   (NN_IN = 24)
 * hidden : NN_H tanh units fed by the inputs AND their own previous state (memory)
 * output : turn (tanh * NN_MAX_TURN rad/tick), speed fraction (sigmoid)
 * genome layout after the N_GENES trait genes: Wx[H][IN] Wh[H][H] bh[H] Wo[OUT][H] bo[OUT] */
#define NN_RAYS 5
#define NN_CH   4
#define NN_IN   (NN_RAYS*NN_CH + 4)
#define NN_H    16
#define NN_OUT  2
#define NN_OUTW (NN_OUT*NN_H + NN_OUT)          /* readout weights + biases (the part that learns in a lifetime) */
#define OFF_WX  0
#define OFF_WH  (OFF_WX + NN_H*NN_IN)
#define OFF_BH  (OFF_WH + NN_H*NN_H)
#define OFF_WO  (OFF_BH + NN_H)
#define OFF_BO  (OFF_WO + NN_OUT*NN_H)
#define NN_NW   (OFF_BO + NN_OUT)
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
    float lr, explore, elig_decay; /* learning rate, exploration noise sigma, eligibility-trace decay */
    float mut_rate, mut_sigma;   /* trait genes: prob per gene, sigma as fraction of range */
    float w_mut_rate, w_mut_sigma; /* brain weights */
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
    float *reward;                 /* per-tick reward signal (RL hook) */
    /* neural brain state (allocated only for BRAIN_NN) */
    float *hid, *elig, *dW, *rbase; /* hidden state, eligibility trace, learned readout delta, reward baseline */
    /* spatial grid over creatures */
    int gnx; float cell;
    int *cell_of, *cell_start, *cell_cursor, *cell_items;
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
    uint64_t rng_world;
    double t_phase[N_PHASE];       /* accumulated wall seconds per tick phase (profiling, see PHASE_NAME) */
} World;

typedef struct {
    long tick; int pop[N_SPECIES]; int plants;
    long births[N_SPECIES], deaths[N_SPECIES][N_DEATH];
    double mean[N_SPECIES][N_GENES];
    double energy[N_SPECIES];
    int max_cell;                  /* most creatures in one grid cell (crowding diagnostic) */
} Stats;

World *world_create(const Params *p, int rank);
void   world_init(World *w);
void   world_destroy(World *w);
void   world_step(World *w);
void   world_stats(World *w, Stats *s, int reset_counters);
void   world_snapshot(const World *w, const char *path);
/* population checkpoints: genomes (incl. neural weights), learned deltas, bodies, plants. 0 = ok */
int    world_save(const World *w, const char *path);
int    world_load(World *w, const char *path);
/* migration (island model): buf layout = [count, then count records of (species, sex, energy, genome...)] */
int    world_migrant_buflen(const World *w, int k);
void   world_pack_migrants(World *w, int k, float *buf);
void   world_unpack_migrants(World *w, const float *buf);

/* ---------- brains / perception ---------- */
typedef struct {
    int   has_thr, has_food, has_mate, has_water, in_lake;
    int   food_id, mate_id, food_kind;
    float thr_dx, thr_dy, thr_d, food_dx, food_dy, food_d;
    float mate_dx, mate_dy, mate_d, w_dx, w_dy, w_d;
    float ray[NN_RAYS * NN_CH];      /* egocentric vision, filled only for BRAIN_NN */
} Percept;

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
#endif
