/* World state, tick pipeline, genetics, stats, migration.
 *
 * One tick:
 *   1. build_grid        (parallel cell ids + serial counting sort -> deterministic neighbour order)
 *   2. PHASE A parallel  perceive + decide: reads frozen state, writes only own slot
 *                        (neural brain: first the mate-scent grid, an order-independent integer array reduction)
 *   3. PHASE B parallel  move, metabolism, aging, drinking, death flags: writes only own slot
 *   4. RESOLVE serial    conflicts in index order: eat plant, kill prey, mating (uses world RNG)
 *   5. housekeeping      free dead slots, then births (crossover + mutation)
 *   6. plants regrow     parallel
 * Everything that touches shared state is serial and ordered, every parallel loop is slot-private,
 * so results are bit-identical for any thread count. */
#include "sim.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <omp.h>

const float GENE_LO[N_GENES]  = {0.10f, 1.0f,      0.0005f, GEST_LO, 0.0f};
const float GENE_HI[N_GENES]  = {1.60f, SENSE_MAX, 0.0100f, GEST_HI, 1.0f};
const char *GENE_NAME[N_GENES] = {"speed", "sense", "urge", "gest", "desir"};
const char *ODOUR_NAME[N_ODOUR] = {"fox", "rabbit", "deer", "heatF", "heatM"};
const char *STATE_NAME[N_STATE] = {"idle / wander", "fleeing", "going to food", "going to water", "going to mate", "eating", "drinking", "mating",
                                  "searching food", "searching water", "searching mate"};
const char *PHASE_NAME[N_PHASE] = {"grid build", "perceive+decide", "move+metabolism", "resolve (serial)",
                                   "deaths+births (serial)", "plant regrow", "stats+output", "MPI migration"};

/* Every tuning value lives here. The command line only exposes the run-level choices (ticks, brain, learn, counts...). */
#define LAKE_SHORE 0.05f   /* animals stand this far outside a lake's edge: close enough to drink (< LAKE_EDGE) */

Params params_default(void) {
    Params p; memset(&p, 0, sizeof p);
    /* world */
    p.world = 240;            /* side length of the square world */
    p.cap = 40000;            /* maximum number of creature slots (memory limit, not a target) */
    p.n_plants = 3000;        /* grass patches; each regrows plant_regrow ticks after being eaten */
    p.plant_regrow = 70;      /* small meals (rabbit food_gain 12) that regrow fast: about 3x more meals per life than
                               * before (35 every 400 ticks), so there is more to learn from. A rabbit that only eats
                               * the safe colour has half the plants, and then the same food supply as before. */
    p.n_lakes = 10; p.lake_r = 12;   /* impassable lakes: the only place to drink */
    p.n_refuges = 0;          /* thicket refuges: unused (0) */
    p.refuge_r = 10.0f; p.refuge_safety = 0.2f;
    /* start of the run */
    p.init[RABBIT] = 600; p.init[FOX] = 12;
    p.fox_release = 0;        /* foxes are present from tick 0 */
    p.ticks = 20000; p.seed = 1;
    strcpy(p.outdir, "out");
    /* a changing world (--env changing|static): one plant colour is poisonous and which one flips at random moments */
    p.env = ENV_CHANGING;
    p.env_period = 1000;      /* mean ticks between flips (about one rabbit lifetime; each gap 500-1500) */
    p.env_start = 5000;       /* warm-up: both colours are food until then, so random founder brains can evolve */
    p.poison = 4;             /* energy lost by eating the poisonous colour (a good meal gives food_gain = 12) */
    /* brain / learning (--brain and --learn choose the mode; these are the learning constants) */
    p.brain = BRAIN_RULE; p.learn = LEARN_OFF;
    p.lr = 0.003f;            /* learning rate of the readout layer (steering) */
    p.eat_alpha = 0.5f;       /* delta-rule rate for the value of a colour: one or two bad meals make an aversion */
    p.eat_forget = 0.001f;    /* learned colour values fade back to the innate ones (time constant 1000 ticks) */
    p.eat_split = 0.2f;       /* a colour that disappoints makes the other look better (0.5 = colours independent) */
    p.explore = 0.25f;        /* exploration noise while learning */
    p.elig_decay = 0.95f;     /* how fast credit for an action fades */
    p.near_miss = 5.0f;       /* pain a rabbit feels when a fox attacks and fails */
    p.drive_k = 30.0f;        /* reward per unit drop of the hunger/thirst deficit (a meal when half-hungry ~ +7) */
    p.forget = 0.002f;        /* learned changes fade back to the inherited weights (time constant 500 ticks) */
    p.mate_reward = 5.0f;     /* learning reward to both partners for a successful mating (offspring = fitness) */
    /* anticipation: what each sensed cue predicts (TD learning), attention, and when to learn */
    p.td_gamma = 0.98f;       /* a reward 50 ticks ahead counts about a third */
    p.td_lambda = 0.9f;       /* how far back credit reaches (with gamma: about 10 ticks) */
    p.alpha_v = 0.05f;        /* base rate for cue values (x gene factor exp(g/2), x surprise factor 0.25-3,
                               * / how often the cue is sensed: rare cues learn in one or two events) */
    p.val_forget = 0.0005f;   /* learned cue values fade back to the innate ones (time constant 2000 ticks) */
    p.att_eta = 0.05f; p.att_init = 1.0f;   /* attention: learning rate; a newborn attends to everything at first */
    p.habituate = 0.01f;      /* a cue's usual level follows it over ~100 ticks (sensory adaptation) */
    p.surprise_fast = 0.05f; p.surprise_slow = 0.002f;   /* |prediction error| averaged over ~20 and ~500 ticks */
    p.taxis_k = 2.0f;         /* turn toward valued / away from feared cues (x gene factor) */
    p.fear_gain = 1.0f;       /* extra speed fraction per unit of fear */
    p.alarm = 5.0f; p.alarm_r = 10.0f;  /* innate warning: alarm (scent, thumping) of a rabbit attacked nearby */
    p.n_deer = 60;            /* harmless wanderers that look like an animal */
    /* genetics */
    p.mut_rate = 0.15f; p.mut_sigma = 0.08f;          /* trait genes: chance per gene, size (fraction of gene range) */
    p.w_mut_rate = 0.04f; p.w_mut_sigma = 0.15f;      /* neural-net weights */
    p.inst_mut_rate = 0.2f; p.inst_mut_sigma = 0.2f;   /* instinct genes: few and decisive, so evolution can shape them */
    /* predation and mating */
    p.p_kill = 0.75f;         /* chance a fox catches a rabbit in reach */
    p.mate_energy = 0.6f;     /* fraction of max energy a female needs to conceive (male: half) */
    p.desir_cost = 0.015f;    /* upkeep paid by males for the desirability gene */
    /* islands (MPI ranks): swap a few animals between neighbouring worlds */
    p.migrate_every = 0; p.migrate_k = 4;
    /* output / safeguards */
    p.stats_every = 50; p.snap_every = 0; p.scan_cap = 64;
    p.sp[RABBIT] = (SpeciesParams){ .max_energy = 100, .food_gain = 12, .newborn_energy = 24,
        .base_cost = 0.04f, .speed_cost = 0.05f, .sense_cost = 0.003f, .preg_cost = 0.02f, .birth_cost = 6,
        .litter = 3, .max_age = 4000, .mature_age = 150,
        .init_gene = {0.5f, 5.0f, 0.003f, 150.0f, 0.5f} };
    p.sp[FOX] = (SpeciesParams){ .max_energy = 150, .food_gain = 55, .newborn_energy = 45,
        .base_cost = 0.06f, .speed_cost = 0.04f, .sense_cost = 0.003f, .preg_cost = 0.03f, .birth_cost = 10,
        .litter = 1, .max_age = 6000, .mature_age = 300,
        .init_gene = {0.7f, 7.0f, 0.002f, 200.0f, 0.5f} };
    return p;
}

/* ---------- lakes are impassable ---------- */
/* If (x,y) is inside a lake (or its shore margin), move it to the nearest shore point. Returns the index of the last lake
 * that pushed it out, or -1 if it was already on dry land. Overlapping lakes are handled by repeating a few times. */
static int push_out_of_lakes(const World *w, float *x, float *y) {
    const float R = w->P.lake_r + LAKE_SHORE;
    int hit = -1;
    for (int pass = 0; pass < 3; pass++) {
        int any = 0;
        for (int l = 0; l < w->P.n_lakes; l++) {
            float dx = *x - w->lx[l], dy = *y - w->ly[l], d2 = dx * dx + dy * dy;
            if (d2 >= R * R) continue;
            float d = sqrtf(d2);
            if (d < 1e-4f) { dx = 1.0f; dy = 0.0f; d = 1.0f; }          /* dead centre: any direction will do */
            *x = w->lx[l] + dx / d * R; *y = w->ly[l] + dy / d * R;
            hit = l; any = 1;
        }
        if (!any) break;
    }
    return hit;
}

#define ALLOC(T, n) ((T *)calloc((size_t)(n), sizeof(T)))

/* ---------- changing world: the poisonous plant colour flips ----------
 * The schedule comes from its own seeded stream (different on every rank), so it is deterministic, independent of
 * everything else, and can be replayed exactly to any tick (after a checkpoint load). */
static long env_gap(World *w) { return (long)(w->P.env_period * (0.5f + rng_f(&w->env_rng))) + 1; }
static void env_reset(World *w) {
    w->env_rng = w->P.seed * 0xD1B54A32D192ED03ULL + 0x5EA5011ULL;
    w->env_good = (int)(rng_next(&w->env_rng) & 1);
    w->env_next = env_gap(w);
}
static void env_update(World *w) {         /* apply every flip due up to the current tick */
    if (w->P.env != ENV_CHANGING) return;
    while (w->tick >= w->env_next) { w->env_good ^= 1; w->env_next += env_gap(w); }
}

World *world_create(const Params *p, int rank) {
    World *w = ALLOC(World, 1);
    w->P = *p;
    w->P.seed = p->seed + 1000003ULL * (uint64_t)rank;
    w->GL = N_GENES + (p->brain == BRAIN_NN ? NN_NW : 0);
    int cap = p->cap;
    w->free_list = ALLOC(int, cap);
    w->alive = ALLOC(uint8_t, cap); w->species = ALLOC(uint8_t, cap); w->sex = ALLOC(uint8_t, cap);
    w->state = ALLOC(uint8_t, cap); w->act = ALLOC(uint8_t, cap); w->dead_cause = ALLOC(uint8_t, cap); w->birth_flag = ALLOC(uint8_t, cap);
    w->x = ALLOC(float, cap); w->y = ALLOC(float, cap); w->vx = ALLOC(float, cap); w->vy = ALLOC(float, cap);
    w->heading = ALLOC(float, cap); w->spd = ALLOC(float, cap); w->energy = ALLOC(float, cap);
    w->water = ALLOC(float, cap); w->urge = ALLOC(float, cap); w->preg = ALLOC(float, cap);
    w->reward = ALLOC(float, cap);
    w->age = ALLOC(int, cap); w->act_target = ALLOC(int, cap);
    w->genome = ALLOC(float, (size_t)cap * w->GL); w->pgenome = ALLOC(float, (size_t)cap * w->GL);
    w->rng = ALLOC(uint64_t, cap);
    if (p->brain == BRAIN_NN) {
        w->hid = ALLOC(float, (size_t)cap * NN_H); w->elig = ALLOC(float, (size_t)cap * NN_OUTW);
        w->dW = ALLOC(float, (size_t)cap * NN_OUTW); w->rbase = ALLOC(float, cap); w->dprev = ALLOC(float, cap);
        w->ls = ALLOC(float, (size_t)cap * NN_LS); w->sense_rd = ALLOC(float, (size_t)cap * 2 * N_ODOUR);
    }
    w->gnx = (int)(p->world / SENSE_MAX); if (w->gnx < 1) w->gnx = 1;
    w->cell = p->world / (float)w->gnx;
    int nc = w->gnx * w->gnx;
    w->snx = (int)(p->world / SCENT_CELL); if (w->snx < 1) w->snx = 1;
    w->scell = p->world / (float)w->snx;
    w->scent = ALLOC(float, (size_t)N_SPECIES * 2 * w->snx * w->snx * 3);
    w->scent_acc = ALLOC(int64_t, (size_t)N_SPECIES * 2 * w->snx * w->snx * 3);
    w->cell_of = ALLOC(int, cap); w->cell_items = ALLOC(int, cap);
    w->cell_start = ALLOC(int, nc + 1); w->cell_cursor = ALLOC(int, nc);
    w->px = ALLOC(float, p->n_plants); w->py = ALLOC(float, p->n_plants);
    w->p_timer = ALLOC(float, p->n_plants); w->p_alive = ALLOC(uint8_t, p->n_plants);
    w->pcell_start = ALLOC(int, nc + 1); w->pcell_items = ALLOC(int, p->n_plants);
    w->lx = ALLOC(float, p->n_lakes + 1); w->ly = ALLOC(float, p->n_lakes + 1);
    w->rx = ALLOC(float, p->n_refuges + 1); w->ry = ALLOC(float, p->n_refuges + 1);
    {   /* refuge positions come from a fixed private RNG, so they are identical on every rank and after --load-pop */
        uint64_t rs = 0xC0FFEE1234ULL;
        for (int k = 0; k < p->n_refuges; k++) {
            w->rx[k] = (0.05f + 0.9f * rng_f(&rs)) * p->world;
            w->ry[k] = (0.05f + 0.9f * rng_f(&rs)) * p->world;
        }
    }
    const int nd = p->n_deer > 0 ? p->n_deer : 1;
    w->deer_x = ALLOC(float, nd); w->deer_y = ALLOC(float, nd); w->deer_h = ALLOC(float, nd);
    w->dcell_start = ALLOC(int, nc + 1); w->dcell_items = ALLOC(int, nd); w->dcell_of = ALLOC(int, nd);
    w->rng_world = w->P.seed * 2654435761ULL + 12345ULL;
    {   /* this island's smell code: which input slot carries which odour (a shuffle from the island's seed) */
        uint64_t ps = w->P.seed * 0x2545F4914F6CDD1DULL + 0x0D0BULL;
        for (int k = 0; k < N_ODOUR; k++) w->perm[k] = k;
        for (int k = N_ODOUR - 1; k > 0; k--) {
            int j = (int)(rng_next(&ps) % (uint64_t)(k + 1)), t = w->perm[k];
            w->perm[k] = w->perm[j]; w->perm[j] = t;
        }
    }
    env_reset(w);
    return w;
}

/* ---------- deer: harmless wanderers ----------
 * No brain, genes, hunger, birth or death: they wander (persistent random heading, around lakes, off walls) on a
 * private random stream, look like "an animal" and smell of deer. Their only role is to be something that does NOT
 * matter, so that animals have to learn which animal-shaped, animal-smelling things do. */
#define DEER_SPEED 0.35f
static void deer_init(World *w) {
    w->deer_rng = w->P.seed * 0x9E3779B97F4A7C15ULL + 0xDEE5ULL;
    for (int e = 0; e < w->P.n_deer; e++) {
        w->deer_x[e] = rng_f(&w->deer_rng) * w->P.world; w->deer_y[e] = rng_f(&w->deer_rng) * w->P.world;
        w->deer_h[e] = rng_f(&w->deer_rng) * 6.2831853f;
        push_out_of_lakes(w, &w->deer_x[e], &w->deer_y[e]);
    }
}
static void deer_step(World *w) {                   /* serial: a few dozen deer, deterministic stream */
    const float W = w->P.world;
    for (int e = 0; e < w->P.n_deer; e++) {
        w->deer_h[e] += 0.3f * rng_gauss(&w->deer_rng);
        float x = w->deer_x[e] + DEER_SPEED * cosf(w->deer_h[e]), y = w->deer_y[e] + DEER_SPEED * sinf(w->deer_h[e]);
        if (x < 0 || x > W - 0.01f || y < 0 || y > W - 0.01f) {
            x = clampf(x, 0, W - 0.01f); y = clampf(y, 0, W - 0.01f); w->deer_h[e] += 3.14159f;
        }
        if (push_out_of_lakes(w, &x, &y) >= 0) w->deer_h[e] += 1.5f;
        w->deer_x[e] = x; w->deer_y[e] = y;
    }
}
static void build_deer_grid(World *w) {             /* counting sort into the creature cells (serial, tiny) */
    const int nc = w->gnx * w->gnx, nd = w->P.n_deer;
    memset(w->dcell_start, 0, (size_t)(nc + 1) * sizeof(int));
    for (int e = 0; e < nd; e++) {
        w->dcell_of[e] = cell_coord(w, w->deer_y[e]) * w->gnx + cell_coord(w, w->deer_x[e]);
        w->dcell_start[w->dcell_of[e] + 1]++;
    }
    for (int c = 0; c < nc; c++) w->dcell_start[c + 1] += w->dcell_start[c];
    memcpy(w->cell_cursor, w->dcell_start, (size_t)nc * sizeof(int));
    for (int e = 0; e < nd; e++) w->dcell_items[w->cell_cursor[w->dcell_of[e]]++] = e;
}

void world_destroy(World *w) {
    void *ptrs[] = { w->free_list, w->state, w->alive, w->species, w->sex, w->act, w->dead_cause, w->birth_flag, w->x, w->y,
        w->vx, w->vy, w->heading, w->spd, w->energy, w->water, w->urge, w->preg, w->reward, w->age, w->act_target,
        w->genome, w->pgenome, w->rng, w->hid, w->elig, w->dW, w->rbase, w->dprev, w->ls, w->sense_rd,
        w->deer_x, w->deer_y, w->deer_h, w->dcell_start, w->dcell_items, w->dcell_of, w->scent, w->scent_acc, w->cell_of, w->cell_items, w->cell_start, w->cell_cursor, w->px, w->py,
        w->p_timer, w->p_alive, w->pcell_start, w->pcell_items, w->lx, w->ly, w->rx, w->ry, w };
    for (size_t i = 0; i < sizeof ptrs / sizeof *ptrs; i++) free(ptrs[i]);
}

static inline int alloc_slot(World *w) {
    if (w->n_free > 0) return w->free_list[--w->n_free];
    if (w->n_slots < w->P.cap) return w->n_slots++;
    return -1;
}

static void init_slot(World *w, int s, int species, int sex, float x, float y, float energy) {
    w->alive[s] = 1; w->species[s] = (uint8_t)species; w->sex[s] = (uint8_t)sex;
    w->x[s] = x; w->y[s] = y; w->vx[s] = w->vy[s] = 0; w->spd[s] = 0;
    push_out_of_lakes(w, &w->x[s], &w->y[s]);          /* nobody is born, released or migrates into a lake */
    w->energy[s] = energy; w->water[s] = 1.0f; w->urge[s] = 0; w->preg[s] = -1.0f;
    w->age[s] = 0; w->act[s] = 0; w->act_target[s] = -1; w->birth_flag[s] = 0; w->reward[s] = 0;
    w->rng[s] = rng_next(&w->rng_world);
    w->heading[s] = rng_f(&w->rng[s]) * 6.2831853f;
    if (w->hid) {                                   /* fresh brain state: no memory, no learning history */
        memset(w->hid + (size_t)s * NN_H, 0, NN_H * sizeof(float));
        memset(w->elig + (size_t)s * NN_OUTW, 0, NN_OUTW * sizeof(float));
        memset(w->dW + (size_t)s * NN_OUTW, 0, NN_OUTW * sizeof(float));
        w->rbase[s] = 0; w->dprev[s] = PHI_NONE;
        float *L = w->ls + (size_t)s * NN_LS;              /* nothing learned yet: innate values, even attention */
        memset(L, 0, NN_LS * sizeof(float));
        for (int j = 0; j < NF; j++) L[LS_ATT + j] = w->P.att_init;
        L[LS_ATT + F_BIAS] = 1.0f;
        L[LS_SF] = L[LS_SS] = 0.1f; L[LS_VP] = PHI_NONE;
        const float zss = 1.0f / (1.0f - w->P.td_gamma * w->P.td_lambda);   /* steady trace of an ever-present cue */
        for (int j = 0; j < F_BIAS; j++) L[LS_N + j] = 0.25f;
        L[LS_N + F_BIAS] = zss * zss;
        memset(w->sense_rd + (size_t)s * 2 * N_ODOUR, 0, 2 * N_ODOUR * sizeof(float));
    }
    w->pop[species]++;
}

static void spawn_initial(World *w, int species, int n) {
    const SpeciesParams *S = &w->P.sp[species];
    for (int k = 0; k < n; k++) {
        int s = alloc_slot(w); if (s < 0) return;
        init_slot(w, s, species, k & 1, rng_f(&w->rng_world) * w->P.world, rng_f(&w->rng_world) * w->P.world,
                  0.6f * S->max_energy);
        w->age[s] = S->mature_age; w->urge[s] = 0.5f * rng_f(&w->rng_world);
        float *g = w->genome + (size_t)s * w->GL;
        for (int j = 0; j < N_GENES; j++)
            g[j] = clampf(S->init_gene[j] * (1.0f + 0.1f * rng_gauss(&w->rng_world)), GENE_LO[j], GENE_HI[j]);
        if (w->GL > N_GENES) {                              /* neural brain: fan-in scaled random weights */
            float *nw = g + N_GENES;
            for (int j = 0; j < NN_H * NN_IN; j++) nw[OFF_WX + j] = rng_gauss(&w->rng_world) / sqrtf((float)NN_IN);
            for (int j = 0; j < NN_H * NN_H; j++)   nw[OFF_WH + j] = 0.5f * rng_gauss(&w->rng_world) / sqrtf((float)NN_H);
            for (int j = 0; j < NN_H; j++)          nw[OFF_BH + j] = 0.0f;
            for (int j = 0; j < NN_STEER * NN_H; j++) nw[OFF_WO + j] = 0.5f * rng_gauss(&w->rng_world) / sqrtf((float)NN_H);
            nw[OFF_BO + OUT_TURN] = 0.0f;
            nw[OFF_BO + OUT_SPEED] = 0.5f;                  /* start out moving */
            nw[OFF_WO + RO_EAT_B] = 1.0f;                   /* and eating what they find (innate value +1, both colours) */
            nw[OFF_WO + RO_EAT_W] = 0.0f;
            for (int j = 0; j < NF; j++) nw[OFF_V0 + j] = 0.0f;   /* no instinct about any cue: it has to be learned */
            nw[OFF_GTAX] = nw[OFF_GLV] = nw[OFF_GLA] = 0.0f;       /* taxis and learning rates at their base values */
        }
    }
}

static void build_static_plant_grid(World *w) {
    int nc = w->gnx * w->gnx, np = w->P.n_plants;
    int *cof = ALLOC(int, np > 0 ? np : 1);
    memset(w->pcell_start, 0, (size_t)(nc + 1) * sizeof(int));
    for (int p = 0; p < np; p++) {
        cof[p] = cell_coord(w, w->py[p]) * w->gnx + cell_coord(w, w->px[p]);
        w->pcell_start[cof[p] + 1]++;
    }
    for (int c = 0; c < nc; c++) w->pcell_start[c + 1] += w->pcell_start[c];
    memcpy(w->cell_cursor, w->pcell_start, (size_t)nc * sizeof(int));
    for (int p = 0; p < np; p++) w->pcell_items[w->cell_cursor[cof[p]]++] = p;
    free(cof);
}

void world_init(World *w) {
    const Params *P = &w->P;
    for (int l = 0; l < P->n_lakes; l++) {
        w->lx[l] = (0.1f + 0.8f * rng_f(&w->rng_world)) * P->world;
        w->ly[l] = (0.1f + 0.8f * rng_f(&w->rng_world)) * P->world;
    }
    for (int p = 0; p < P->n_plants; p++) {
        for (int tries = 0; tries < 100; tries++) {         /* grass only grows on land */
            w->px[p] = rng_f(&w->rng_world) * P->world; w->py[p] = rng_f(&w->rng_world) * P->world;
            int wet = 0;
            for (int l = 0; l < P->n_lakes && !wet; l++) {
                float dx = w->px[p] - w->lx[l], dy = w->py[p] - w->ly[l];
                wet = dx * dx + dy * dy < P->lake_r * P->lake_r;
            }
            if (!wet) break;
        }
        w->p_alive[p] = 1;
    }
    build_static_plant_grid(w);
    deer_init(w);
    spawn_initial(w, RABBIT, P->init[RABBIT]);
    if (P->fox_release == 0) spawn_initial(w, FOX, P->init[FOX]);
}

/* Granularity: a parallel loop costs a fork/join + barrier (tens of microseconds, and a whole time slice when one
 * thread has been descheduled by the OS). Loops whose body is a few nanoseconds only go parallel above this size.
 * Measured with --profile on 12 threads: the 8000-plant regrow loop cost ~1.3 ms/tick parallel vs ~0.01 ms serial. */
#define PAR_MIN_CHEAP 200000

/* ---------- grid ---------- */
static void build_grid(World *w) {
    int n = w->n_slots, nc = w->gnx * w->gnx;
#pragma omp parallel for schedule(static) if (n > PAR_MIN_CHEAP)
    for (int i = 0; i < n; i++)
        w->cell_of[i] = (w->alive[i] == 1) ? cell_coord(w, w->y[i]) * w->gnx + cell_coord(w, w->x[i]) : -1;
    memset(w->cell_start, 0, (size_t)(nc + 1) * sizeof(int));
    for (int i = 0; i < n; i++) if (w->cell_of[i] >= 0) w->cell_start[w->cell_of[i] + 1]++;
    for (int c = 0; c < nc; c++) w->cell_start[c + 1] += w->cell_start[c];
    memcpy(w->cell_cursor, w->cell_start, (size_t)nc * sizeof(int));
    for (int i = 0; i < n; i++) if (w->cell_of[i] >= 0) w->cell_items[w->cell_cursor[w->cell_of[i]]++] = i;
    if (w->P.n_deer > 0) build_deer_grid(w);
}

/* ---------- phase B: slot-private update ---------- */
static void advance(World *w, int i) {
    const SpeciesParams *S = &w->P.sp[w->species[i]];
    const float *g = w->genome + (size_t)i * w->GL;
    const float W = w->P.world;
    int hit = 0;
    const float ox = w->x[i], oy = w->y[i];
    w->x[i] += w->vx[i]; w->y[i] += w->vy[i];
    int lk = push_out_of_lakes(w, &w->x[i], &w->y[i]);
    if (lk >= 0) {                                      /* blocked by water: slide along the shore instead of stopping dead */
        float nx = w->x[i] - w->lx[lk], ny = w->y[i] - w->ly[lk], nl = sqrtf(nx * nx + ny * ny);
        nx /= nl; ny /= nl;
        float lean = -ny * w->vx[i] + nx * w->vy[i];     /* part of the velocity that already points along the shore */
        if (fabsf(lean) < 0.3f * w->spd[i]) {            /* head-on: pick a side (by slot parity) so nobody sits stuck */
            float side = (i & 1) ? 1.0f : -1.0f;
            w->x[i] += -ny * 0.5f * w->spd[i] * side; w->y[i] += nx * 0.5f * w->spd[i] * side;
            push_out_of_lakes(w, &w->x[i], &w->y[i]);
        }
        float mx = w->x[i] - ox, my = w->y[i] - oy;
        if (mx * mx + my * my > 1e-8f) w->heading[i] = atan2f(my, mx);   /* a learning/wandering brain now faces along the shore */
    }
    if (w->x[i] < 0) { w->x[i] = 0; hit = 1; } else if (w->x[i] > W - 0.01f) { w->x[i] = W - 0.01f; hit = 1; }
    if (w->y[i] < 0) { w->y[i] = 0; hit = 1; } else if (w->y[i] > W - 0.01f) { w->y[i] = W - 0.01f; hit = 1; }
    if (hit) w->heading[i] += 3.14159f + 0.5f * rng_gauss(&w->rng[i]);

    float sp = w->spd[i];
    int pregnant = (w->preg[i] >= 0.0f);
    float cost = S->base_cost + S->speed_cost * sp * sp + S->sense_cost * g[G_SENSE] + (pregnant ? S->preg_cost : 0.0f)
                 + (w->sex[i] == MALE ? w->P.desir_cost * g[G_DESIR] : 0.0f);   /* showy males pay upkeep, so desirability can settle */
    /* the learner's reward for energy and water (metabolism, dehydration, meals, drinking) is the change of the
     * homeostatic deficit, computed in the brain; reward[] only collects events (mating, near miss, birth correction) */
    w->energy[i] -= cost; w->reward[i] = 0.0f;
    w->water[i] -= WATER_RATE;
    if (w->act[i] == ACT_DRINK) w->water[i] += DRINK_RATE;
    if (w->water[i] > 1.0f) w->water[i] = 1.0f;
    if (w->water[i] <= 0.0f) { w->water[i] = 0.0f; w->energy[i] -= DEHYDRATION_COST; }

    if (w->age[i] >= S->mature_age && !pregnant) { w->urge[i] += g[G_URGE]; if (w->urge[i] > 1.0f) w->urge[i] = 1.0f; }
    w->age[i]++;
    if (pregnant) { w->preg[i] -= 1.0f; if (w->preg[i] < 0.0f) w->birth_flag[i] = 1; }

    if (w->energy[i] <= 0.0f) { w->alive[i] = 2; w->dead_cause[i] = (w->water[i] <= 0.0f) ? DEAD_THIRST : DEAD_STARVE; w->reward[i] = -10.0f; }
    else if (w->age[i] > S->max_age) { w->alive[i] = 2; w->dead_cause[i] = DEAD_AGE; }
}

/* innate warning: a rabbit attacked by a fox (killed: alarm scent; escaped: thumping) alarms the rabbits nearby, who
 * feel it as -alarm (like the alarm signals of real prey). It is the main teacher of what fox smell means, since a
 * rabbit is rarely attacked itself and learns nothing from its own death. Serial (called from resolve). */
static void alarm_around(World *w, int victim) {
    const float r2 = w->P.alarm_r * w->P.alarm_r, x0 = w->x[victim], y0 = w->y[victim];
    const int cx = cell_coord(w, x0), cy = cell_coord(w, y0);
    for (int oy = -1; oy <= 1; oy++) {
        int yy = cy + oy; if (yy < 0 || yy >= w->gnx) continue;
        for (int ox = -1; ox <= 1; ox++) {
            int xx = cx + ox; if (xx < 0 || xx >= w->gnx) continue;
            int c = yy * w->gnx + xx;
            for (int k = w->cell_start[c]; k < w->cell_start[c + 1]; k++) {
                int j = w->cell_items[k];
                if (j == victim || w->alive[j] != 1 || w->species[j] != RABBIT) continue;
                float dx = w->x[j] - x0, dy = w->y[j] - y0;
                if (dx * dx + dy * dy <= r2) w->reward[j] -= w->P.alarm;
            }
        }
    }
}

/* Lamarck: add a parent's learned changes (readout + eat values, and cue values) into a genome it passes on */
static void lamarck_add(const World *w, int parent, float *genome) {
    const float *d = w->dW + (size_t)parent * NN_OUTW, *dv = w->ls + (size_t)parent * NN_LS + LS_DV;
    float *nw = genome + N_GENES;
    for (int k = 0; k < NN_OUTW; k++) nw[OFF_WO + k] = clampf(nw[OFF_WO + k] + d[k], -NN_WCLIP, NN_WCLIP);
    for (int k = 0; k < NF; k++) nw[OFF_V0 + k] = clampf(nw[OFF_V0 + k] + dv[k], -NN_WCLIP, NN_WCLIP);
}

/* ---------- serial resolve ---------- */
static void resolve_interactions(World *w) {
    const Params *P = &w->P;
    for (int i = 0; i < w->n_slots; i++) {
        if (w->alive[i] != 1) continue;
        int a = w->act[i]; if (a == ACT_NONE || a == ACT_DRINK) continue;
        int t = w->act_target[i];
        const SpeciesParams *S = &P->sp[w->species[i]];
        if (a == ACT_EAT_PLANT) {
            if (w->p_alive[t]) {
                w->p_alive[t] = 0; w->p_timer[t] = P->plant_regrow * (0.7f + 0.6f * rng_f(&w->rng_world));
                if (plant_good(w, t)) { w->energy[i] = fminf(S->max_energy, w->energy[i] + S->food_gain); w->meals[0]++; }
                else { w->energy[i] -= P->poison; w->meals[1]++; }   /* (can starve it: checked next tick) */
            } else if (w->elig) {                  /* another rabbit got there first: no meal, nothing to learn from */
                float *el = w->elig + (size_t)i * NN_OUTW;
                el[RO_EAT_B] = el[RO_EAT_W] = 0.0f;
            }
        } else if (a == ACT_EAT_PREY) {
            if (w->alive[t] == 1) {
                float pk = P->p_kill;
                for (int k = 0; k < P->n_refuges; k++) {            /* hiding in a thicket makes the catch much harder */
                    float dx = w->x[t] - w->rx[k], dy = w->y[t] - w->ry[k];
                    if (dx * dx + dy * dy < P->refuge_r * P->refuge_r) { pk *= P->refuge_safety; break; }
                }
                if (rng_f(&w->rng_world) < pk) {
                    w->alive[t] = 2; w->dead_cause[t] = DEAD_EATEN;   /* (a dead animal learns nothing more) */
                    w->energy[i] = fminf(S->max_energy, w->energy[i] + S->food_gain);
                    alarm_around(w, t);                              /* ...but the rabbits around it do */
                } else {
                    w->reward[t] -= P->near_miss;                    /* survivor learns "that was close": usable RL signal */
                    alarm_around(w, t);                              /* and its thumping warns the rabbits around */
                }
            }
        } else if (a == ACT_MATE) {
            if (w->alive[t] == 1 && w->preg[t] < 0.0f && w->urge[t] >= URGE_THR && w->urge[i] >= URGE_THR
                && w->energy[t] >= P->mate_energy * S->max_energy && w->energy[i] >= 0.5f * P->mate_energy * S->max_energy) {   /* only well-fed animals breed */
                const float *gm = w->genome + (size_t)i * w->GL;
                if (rng_f(&w->rng_world) < gm[G_DESIR]) {          /* female accepts by male desirability */
                    const float *gf = w->genome + (size_t)t * w->GL;
                    w->preg[t] = gf[G_GEST];
                    float *pg = w->pgenome + (size_t)t * w->GL;
                    memcpy(pg, gm, (size_t)w->GL * sizeof(float));
                    if (P->learn == LEARN_LAMARCK && w->dW) lamarck_add(w, i, pg);   /* the father's lessons so far */
                    w->urge[t] = 0; w->urge[i] *= 0.2f;
                    w->reward[t] += P->mate_reward; w->reward[i] += P->mate_reward;
                } else {
                    w->urge[i] = fmaxf(0.0f, w->urge[i] - 0.15f);
                }
            }
        }
    }
}

static void housekeep(World *w) {
    for (int i = 0; i < w->n_slots; i++) {
        if (w->alive[i] != 2) continue;
        int sp = w->species[i];
        w->pop[sp]--; w->deaths[sp][w->dead_cause[i]]++;
        w->alive[i] = 0; w->free_list[w->n_free++] = i;
    }
}

static int spawn_child(World *w, int mom) {
    const Params *P = &w->P; int sp = w->species[mom]; const SpeciesParams *S = &P->sp[sp];
    if (w->n_free == 0 && w->n_slots >= P->cap) { w->cap_hits++; return 0; }   /* population cap reached: nothing is paid */
    int s = alloc_slot(w);
    const float *gm = w->genome + (size_t)mom * w->GL, *gf = w->pgenome + (size_t)mom * w->GL;
    float *gc = w->genome + (size_t)s * w->GL;
    for (int j = 0; j < N_GENES; j++) {                      /* per-gene crossover + mutation */
        float v = (rng_f(&w->rng_world) < 0.5f) ? gm[j] : gf[j];
        if (rng_f(&w->rng_world) < P->mut_rate) v += rng_gauss(&w->rng_world) * P->mut_sigma * (GENE_HI[j] - GENE_LO[j]);
        gc[j] = clampf(v, GENE_LO[j], GENE_HI[j]);
    }
    if (w->GL > N_GENES) {                                   /* brain: whole block from one parent, then mutate */
        const float *src = (rng_f(&w->rng_world) < 0.5f) ? gm : gf;
        /* Lamarck: the mother adds what she has learned (the father's part was added into gf at conception) */
        const int lam = (P->learn == LEARN_LAMARCK && w->dW && src == gm);
        const float *ld = w->dW ? w->dW + (size_t)mom * NN_OUTW : NULL;
        const float *lv = w->ls ? w->ls + (size_t)mom * NN_LS + LS_DV : NULL;
        for (int j = N_GENES; j < w->GL; j++) {
            float v = src[j];
            const int o = j - N_GENES - OFF_WO, ov = j - N_GENES - OFF_V0;
            if (lam && o >= 0 && o < NN_OUTW) v += ld[o];
            if (lam && ov >= 0 && ov < NF) v += lv[ov];
            if (ov >= 0) {     /* instinct genes (innate cue values, taxis, learning rates): few, so they mutate more */
                if (rng_f(&w->rng_world) < P->inst_mut_rate) v += rng_gauss(&w->rng_world) * P->inst_mut_sigma;
            } else if (rng_f(&w->rng_world) < P->w_mut_rate) v += rng_gauss(&w->rng_world) * P->w_mut_sigma;
            gc[j] = clampf(v, -NN_WCLIP, NN_WCLIP);
        }
    }
    float q = clampf((gc[G_GEST] - GEST_LO) / (GEST_HI - GEST_LO), 0.0f, 1.0f);   /* gestation trade-off */
    float x = clampf(w->x[mom] + 0.5f * rng_gauss(&w->rng_world), 0, P->world - 0.01f);
    float y = clampf(w->y[mom] + 0.5f * rng_gauss(&w->rng_world), 0, P->world - 0.01f);
    /* ENERGY IS CONSERVED: the mother pays the newborn's starting energy (plus birth_cost lost as heat).
     * Before this fix newborns got energy from nowhere, so long-gestation / low-cost lineages could breed
     * without eating and the population ran away to the cap. */
    float e0 = S->newborn_energy * (0.4f + 0.6f * q);
    w->energy[mom] -= e0;
    init_slot(w, s, sp, rng_f(&w->rng_world) < 0.5f ? MALE : FEMALE, x, y, e0);
    w->births[sp]++;
    return 1;
}

static void do_births(World *w) {
    int n = w->n_slots;
    for (int i = 0; i < n; i++) {
        if (!w->birth_flag[i]) continue;
        w->birth_flag[i] = 0;
        if (w->alive[i] != 1) continue;
        const SpeciesParams *S = &w->P.sp[w->species[i]];
        const float d0 = drive_deficit(w, i);
        for (int b = 0; b < S->litter; b++) {
            if (w->energy[i] < S->newborn_energy + S->birth_cost + 2.0f) break;      /* too weak to bear another young */
            if (!spawn_child(w, i)) break;
            w->energy[i] -= S->birth_cost;
        }
        /* the energy a mother gives her young is not a "loss" to learn to avoid: cancel it out of the learning reward */
        w->reward[i] += w->P.drive_k * (drive_deficit(w, i) - d0);
    }
}

void world_step(World *w) {
    double t0 = omp_get_wtime(), t1;
#define LAP(ph) (t1 = omp_get_wtime(), w->t_phase[ph] += t1 - t0, t0 = t1)
    if (w->P.fox_release > 0 && w->tick == w->P.fox_release) spawn_initial(w, FOX, w->P.init[FOX]);
    env_update(w);                                    /* the poisonous colour may flip now */
    build_grid(w);                                                     LAP(PH_GRID);
    int n = w->n_slots;
    /* mate scent (neural brain only): count and position sums of mate-ready animals per (species, sex, coarse cell).
     * Positions are summed as fixed-point integers: integer sums are exact and order-independent, so the loop runs as a
     * parallel array reduction and is still bit-identical for any thread count. It shares the perception parallel
     * region (one barrier, no extra fork/join). */
    const int nn = (w->P.brain == BRAIN_NN), sn = w->snx * w->snx, slen = N_SPECIES * 2 * sn * 3;
    int64_t *acc = w->scent_acc;
    if (nn) memset(acc, 0, (size_t)slen * sizeof(int64_t));
#pragma omp parallel
    {
        if (nn) {
#pragma omp for schedule(static) reduction(+ : acc[:slen])
            for (int i = 0; i < n; i++) {
                if (w->cell_of[i] < 0 || !mate_ready(w, i)) continue;
                int64_t *c = acc + ((size_t)(w->species[i] * 2 + w->sex[i]) * sn
                                    + scent_coord(w, w->y[i]) * w->snx + scent_coord(w, w->x[i])) * 3;
                c[0] += 1; c[1] += (int64_t)(w->x[i] * SCENT_FIX); c[2] += (int64_t)(w->y[i] * SCENT_FIX);
            }
#pragma omp single
            for (int k = 0; k < slen; k += 3) {
                w->scent[k] = (float)acc[k];
                w->scent[k + 1] = (float)((double)acc[k + 1] / SCENT_FIX);
                w->scent[k + 2] = (float)((double)acc[k + 2] / SCENT_FIX);
            }                                                          /* (implicit barrier: scent ready) */
        }
#pragma omp for schedule(dynamic, 64)
        for (int i = 0; i < n; i++) {
            if (w->alive[i] != 1) continue;
            Percept P; perceive(w, i, &P); decide(w, i, &P);
        }
    }
    LAP(PH_SENSE);
    /* dynamic, not static: on a hybrid CPU (P + E cores) or with a preempted thread, equal static chunks make every
     * thread wait for the slowest one; dynamic chunks let the fast cores take over. Still deterministic: slot-private. */
#pragma omp parallel for schedule(dynamic, 256)
    for (int i = 0; i < n; i++) if (w->alive[i] == 1) advance(w, i);
    LAP(PH_MOVE);
    resolve_interactions(w);                                           LAP(PH_RESOLVE);
    housekeep(w);
    do_births(w);                                                      LAP(PH_HOUSE);
#pragma omp parallel for schedule(static) if (w->P.n_plants > PAR_MIN_CHEAP)
    for (int p = 0; p < w->P.n_plants; p++)
        if (!w->p_alive[p]) { w->p_timer[p] -= 1.0f; if (w->p_timer[p] <= 0.0f) w->p_alive[p] = 1; }
    if (w->P.n_deer > 0) deer_step(w);
    LAP(PH_PLANTS);
#undef LAP
    w->tick++;
}

/* ---------- stats / snapshots ---------- */
void world_stats(World *w, Stats *s, int reset) {
    memset(s, 0, sizeof *s);
    s->tick = w->tick; s->pop[0] = w->pop[0]; s->pop[1] = w->pop[1];
    memcpy(s->births, w->births, sizeof s->births); memcpy(s->deaths, w->deaths, sizeof s->deaths);
    memcpy(s->meals, w->meals, sizeof s->meals);
    s->good_plant = env_poison_on(w) ? w->env_good : -1;
    int np = 0;
#pragma omp parallel for reduction(+ : np) if (w->P.n_plants > PAR_MIN_CHEAP)
    for (int p = 0; p < w->P.n_plants; p++) np += w->p_alive[p];
    s->plants = np;
    { int nc = w->gnx * w->gnx, mx = 0; for (int c = 0; c < nc; c++) { int o = w->cell_start[c + 1] - w->cell_start[c]; if (o > mx) mx = o; } s->max_cell = mx; }
    long cnt[N_SPECIES] = {0, 0};
    for (int i = 0; i < w->n_slots; i++) {
        if (w->alive[i] != 1) continue;
        int sp = w->species[i]; cnt[sp]++; s->energy[sp] += w->energy[i];
        const float *g = w->genome + (size_t)i * w->GL;
        s->move[sp] += w->spd[i] / g[G_SPEED];
        for (int j = 0; j < N_GENES; j++) s->mean[sp][j] += g[j];
    }
    for (int sp = 0; sp < N_SPECIES; sp++) {
        s->energy[sp] = cnt[sp] ? s->energy[sp] / (double)cnt[sp] : NAN;   /* NaN, not 0: an extinct species has no mean */
        s->move[sp] = cnt[sp] ? s->move[sp] / (double)cnt[sp] : NAN;
        for (int j = 0; j < N_GENES; j++) s->mean[sp][j] = cnt[sp] ? s->mean[sp][j] / (double)cnt[sp] : NAN;
    }
    if (reset) { memset(w->births, 0, sizeof w->births); memset(w->deaths, 0, sizeof w->deaths); memset(w->meals, 0, sizeof w->meals); }
}

/* what the neural animals believe (innate / total value and attention per odour TYPE, mapped back through this
 * island's smell code) and how they behave toward each odour; means over living animals, NaN when there are none */
void world_brain_stats(const World *w, BrainStats *b) {
    double cnt[N_SPECIES] = {0}, tcnt[N_SPECIES][N_ODOUR];
    memset(b, 0, sizeof *b); memset(tcnt, 0, sizeof tcnt);
    if (!w->ls) {
        for (int s = 0; s < N_SPECIES; s++) {
            for (int o = 0; o < N_ODOUR; o++) b->innate[s][o] = b->value[s][o] = b->attn[s][o] = b->toward[s][o] = NAN;
            b->lr_v[s] = b->lr_a[s] = b->taxis[s] = b->surprise[s] = NAN;
        }
        return;
    }
    for (int i = 0; i < w->n_slots; i++) {
        if (w->alive[i] != 1) continue;
        const int s = w->species[i];
        const float *nw = w->genome + (size_t)i * w->GL + N_GENES, *L = w->ls + (size_t)i * NN_LS;
        const float *rd = w->sense_rd + (size_t)i * 2 * N_ODOUR;
        cnt[s]++;
        for (int o = 0; o < N_ODOUR; o++) {
            const int k = w->perm[o];
            b->innate[s][o] += nw[OFF_V0 + k];
            b->value[s][o] += nw[OFF_V0 + k] + L[LS_DV + k];
            b->attn[s][o] += L[LS_ATT + k];
            if (rd[2 * o] > 0.2f) { b->toward[s][o] += rd[2 * o + 1]; tcnt[s][o]++; }
        }
        b->lr_v[s] += expf(0.5f * nw[OFF_GLV]); b->lr_a[s] += expf(0.5f * nw[OFF_GLA]);
        b->taxis[s] += expf(0.5f * nw[OFF_GTAX]);
        b->surprise[s] += L[LS_SF] / (L[LS_SS] + 1e-3f);
    }
    for (int s = 0; s < N_SPECIES; s++) {
        const double n = cnt[s];
        for (int o = 0; o < N_ODOUR; o++) {
            b->innate[s][o] = n ? b->innate[s][o] / n : NAN; b->value[s][o] = n ? b->value[s][o] / n : NAN;
            b->attn[s][o] = n ? b->attn[s][o] / n : NAN;
            b->toward[s][o] = tcnt[s][o] ? b->toward[s][o] / tcnt[s][o] : NAN;
        }
        b->lr_v[s] = n ? b->lr_v[s] / n : NAN; b->lr_a[s] = n ? b->lr_a[s] / n : NAN;
        b->taxis[s] = n ? b->taxis[s] / n : NAN; b->surprise[s] = n ? b->surprise[s] / n : NAN;
    }
}

void world_snapshot(const World *w, const char *path) {
    FILE *f = fopen(path, "w"); if (!f) return;
    fprintf(f, "species,sex,x,y,energy,speed,sense\n");
    for (int i = 0; i < w->n_slots; i++) {
        if (w->alive[i] != 1) continue;
        const float *g = w->genome + (size_t)i * w->GL;
        fprintf(f, "%d,%d,%.2f,%.2f,%.1f,%.3f,%.2f\n", w->species[i], w->sex[i], w->x[i], w->y[i], w->energy[i], g[G_SPEED], g[G_SENSE]);
    }
    fclose(f);
}

/* ---------- migration (island model) ---------- */
/* A migrant keeps its age and water (before, it arrived rejuvenated to adulthood with a full drink: extra lifetime
 * for every migrant) and, with a learning brain, what it learned (the Baldwin delta used to be wiped on migration). */
#define MIG_HEAD 5
static int mig_rec(const World *w) { return MIG_HEAD + w->GL + (w->dW ? NN_OUTW + NF : 0); }
int world_migrant_buflen(const World *w, int k) { return 1 + k * mig_rec(w); }

static void take_migrant(World *w, int i, float *buf, int cnt) {
    float *r = buf + 1 + (size_t)cnt * mig_rec(w);
    r[0] = w->species[i]; r[1] = w->sex[i]; r[2] = w->energy[i]; r[3] = (float)w->age[i]; r[4] = w->water[i];
    memcpy(r + MIG_HEAD, w->genome + (size_t)i * w->GL, (size_t)w->GL * sizeof(float));
    if (w->dW) {    /* what it learned travels with it; on an island with another smell code it will mislead it */
        memcpy(r + MIG_HEAD + w->GL, w->dW + (size_t)i * NN_OUTW, NN_OUTW * sizeof(float));
        memcpy(r + MIG_HEAD + w->GL + NN_OUTW, w->ls + (size_t)i * NN_LS + LS_DV, NF * sizeof(float));
    }
    w->alive[i] = 2; w->dead_cause[i] = DEAD_NONE;
}

void world_pack_migrants(World *w, int k, float *buf) {
    int cnt = 0;
    /* uniform random picks almost never hit the (rare) predators, so reserve one slot for a fox when the donor
     * island has a healthy fox population; otherwise an island that lost its foxes can never get them back. */
    if (k > 1 && w->pop[FOX] >= 15 && w->n_slots > 0) {
        for (int tries = 0; tries < 400 && cnt < 1; tries++) {
            int i = (int)(rng_next(&w->rng_world) % (uint64_t)w->n_slots);
            if (w->alive[i] == 1 && w->species[i] == FOX) { take_migrant(w, i, buf, cnt); cnt++; }
        }
    }
    for (int tries = 0; tries < 8 * k && cnt < k && w->n_slots > 0; tries++) {
        int i = (int)(rng_next(&w->rng_world) % (uint64_t)w->n_slots);
        if (w->alive[i] != 1) continue;
        take_migrant(w, i, buf, cnt); cnt++;
    }
    buf[0] = (float)cnt;
    housekeep(w);
}

void world_unpack_migrants(World *w, const float *buf) {
    int rec = mig_rec(w), cnt = (int)buf[0];
    for (int c = 0; c < cnt; c++) {
        const float *r = buf + 1 + (size_t)c * rec;
        int s = alloc_slot(w); if (s < 0) return;
        int sp = (int)r[0];
        init_slot(w, s, sp, (int)r[1], rng_f(&w->rng_world) * w->P.world, rng_f(&w->rng_world) * w->P.world, r[2]);
        w->age[s] = (int)r[3]; w->water[s] = r[4];
        memcpy(w->genome + (size_t)s * w->GL, r + MIG_HEAD, (size_t)w->GL * sizeof(float));
        if (w->dW) {
            memcpy(w->dW + (size_t)s * NN_OUTW, r + MIG_HEAD + w->GL, NN_OUTW * sizeof(float));
            memcpy(w->ls + (size_t)s * NN_LS + LS_DV, r + MIG_HEAD + w->GL + NN_OUTW, NF * sizeof(float));
        }
    }
}

/* ---------- population checkpoints ----------
 * A checkpoint stores everything needed to continue evolving/learning: for every living creature its body state,
 * genome (traits + neural weights), pending father genome if pregnant, and (neural brain) hidden state, eligibility trace,
 * learned readout delta and reward baseline; plus lakes, plants and the world RNG.
 * Resuming is statistically equivalent to an uninterrupted run, not bit-identical (slots are compacted). */
#define CK_MAGIC 0x32534F43u     /* version 2: adds the learning state (cue values, traces, attention, surprise) */
typedef struct {
    uint32_t magic; int32_t gl, brain, n_plants, n_lakes, n_creatures, nn_h, nn_outw, nn_ls;
    float world; int64_t tick; uint64_t rng_world;
} CkHeader;
typedef struct {
    uint8_t species, sex; int32_t age;
    float x, y, heading, energy, water, urge, preg, rbase; uint64_t rng;
} CkCreature;

int world_save(const World *w, const char *path) {
    char tmp[600]; snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb"); if (!f) return -1;
    CkHeader h; memset(&h, 0, sizeof h);
    h.magic = CK_MAGIC; h.gl = w->GL; h.brain = w->P.brain; h.n_plants = w->P.n_plants; h.n_lakes = w->P.n_lakes;
    h.nn_h = NN_H; h.nn_outw = NN_OUTW; h.nn_ls = NN_LS; h.world = w->P.world; h.tick = w->tick; h.rng_world = w->rng_world;
    for (int i = 0; i < w->n_slots; i++) if (w->alive[i] == 1) h.n_creatures++;
    fwrite(&h, sizeof h, 1, f);
    fwrite(w->lx, sizeof(float), (size_t)h.n_lakes, f); fwrite(w->ly, sizeof(float), (size_t)h.n_lakes, f);
    fwrite(w->px, sizeof(float), (size_t)h.n_plants, f); fwrite(w->py, sizeof(float), (size_t)h.n_plants, f);
    fwrite(w->p_alive, 1, (size_t)h.n_plants, f); fwrite(w->p_timer, sizeof(float), (size_t)h.n_plants, f);
    const int nn = (w->hid != NULL);
    for (int i = 0; i < w->n_slots; i++) {
        if (w->alive[i] != 1) continue;
        CkCreature c; memset(&c, 0, sizeof c);
        c.species = w->species[i]; c.sex = w->sex[i]; c.age = w->age[i]; c.x = w->x[i]; c.y = w->y[i];
        c.heading = w->heading[i]; c.energy = w->energy[i]; c.water = w->water[i]; c.urge = w->urge[i];
        c.preg = w->preg[i]; c.rbase = nn ? w->rbase[i] : 0.0f; c.rng = w->rng[i];
        fwrite(&c, sizeof c, 1, f);
        fwrite(w->genome + (size_t)i * w->GL, sizeof(float), (size_t)w->GL, f);
        if (c.preg >= 0.0f) fwrite(w->pgenome + (size_t)i * w->GL, sizeof(float), (size_t)w->GL, f);
        if (nn) {
            fwrite(w->hid + (size_t)i * NN_H, sizeof(float), NN_H, f);
            fwrite(w->elig + (size_t)i * NN_OUTW, sizeof(float), NN_OUTW, f);
            fwrite(w->dW + (size_t)i * NN_OUTW, sizeof(float), NN_OUTW, f);
            fwrite(w->ls + (size_t)i * NN_LS, sizeof(float), NN_LS, f);
        }
    }
    int bad = ferror(f); if (fclose(f)) bad = 1;
    if (bad) { remove(tmp); return -2; }
    /* Replacing the old checkpoint can fail on synced folders (OneDrive / Windows drives under WSL keep the file open
     * for a moment). Retry, the last attempts after deleting the old file; the new data is safe in tmp meanwhile. */
    for (int attempt = 0; attempt < 5; attempt++) {
        if (rename(tmp, path) == 0) return 0;
        if (attempt >= 1) remove(path);
        struct timespec ts = {0, 20 * 1000 * 1000}; nanosleep(&ts, NULL);   /* 20 ms */
    }
    fprintf(stderr, "could not replace %s (the new data is kept in %s). If the folder is synced by OneDrive, "
                    "save checkpoints to a Linux folder instead, e.g. --save-pop ~/runs/pop\n", path, tmp);
    return -3;
}

int world_load(World *w, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open population file %s\n", path); return -1; }
    CkHeader h;
    if (fread(&h, sizeof h, 1, f) != 1 || h.magic != CK_MAGIC) {
        if (h.magic == 0x31534F43u) fprintf(stderr, "%s was saved by an older ecosim (before learned senses): start a new run\n", path);
        else fprintf(stderr, "%s is not an ecosim population file\n", path);
        fclose(f); return -2;
    }
    if (h.gl != w->GL || h.brain != w->P.brain || h.n_plants != w->P.n_plants || h.n_lakes != w->P.n_lakes ||
        h.nn_h != NN_H || h.nn_outw != NN_OUTW || h.nn_ls != NN_LS || fabsf(h.world - w->P.world) > 1e-3f) {
        fprintf(stderr, "%s does not match the current settings (file: brain=%d genome=%d world=%.0f plants=%d lakes=%d; "
                        "run: brain=%d genome=%d world=%.0f plants=%d lakes=%d). Use the same --brain and --preset as when it was saved.\n",
                path, h.brain, h.gl, h.world, h.n_plants, h.n_lakes, w->P.brain, w->GL, w->P.world, w->P.n_plants, w->P.n_lakes);
        fclose(f); return -3;
    }
    int ok = 1;
    ok &= fread(w->lx, sizeof(float), (size_t)h.n_lakes, f) == (size_t)h.n_lakes;
    ok &= fread(w->ly, sizeof(float), (size_t)h.n_lakes, f) == (size_t)h.n_lakes;
    ok &= fread(w->px, sizeof(float), (size_t)h.n_plants, f) == (size_t)h.n_plants;
    ok &= fread(w->py, sizeof(float), (size_t)h.n_plants, f) == (size_t)h.n_plants;
    ok &= fread(w->p_alive, 1, (size_t)h.n_plants, f) == (size_t)h.n_plants;
    ok &= fread(w->p_timer, sizeof(float), (size_t)h.n_plants, f) == (size_t)h.n_plants;
    if (!ok) { fprintf(stderr, "%s is truncated\n", path); fclose(f); return -4; }
    build_static_plant_grid(w);
    deer_init(w);                      /* (deer are scenery: they start afresh, positions are not saved) */
    w->tick = h.tick; w->rng_world = h.rng_world;
    env_reset(w); env_update(w);       /* replay the flip schedule up to the saved tick (it depends only on the seed) */
    const int nn = (w->hid != NULL);
    for (int k = 0; k < h.n_creatures; k++) {
        CkCreature c;
        if (fread(&c, sizeof c, 1, f) != 1) { fprintf(stderr, "%s is truncated (creature %d)\n", path, k); fclose(f); return -4; }
        int s = alloc_slot(w);
        if (s < 0) { fprintf(stderr, "population file has more creatures than the internal cap allows\n"); fclose(f); return -5; }
        init_slot(w, s, c.species, c.sex, c.x, c.y, c.energy);
        w->x[s] = c.x; w->y[s] = c.y;   /* saved positions are valid: init_slot's lake push-out could move an animal standing
                                         * exactly on a shore by one rounding step, so save->load->save was not identical */
        w->age[s] = c.age; w->heading[s] = c.heading; w->water[s] = c.water; w->urge[s] = c.urge; w->preg[s] = c.preg; w->rng[s] = c.rng;
        ok = fread(w->genome + (size_t)s * w->GL, sizeof(float), (size_t)w->GL, f) == (size_t)w->GL;
        if (c.preg >= 0.0f) ok &= fread(w->pgenome + (size_t)s * w->GL, sizeof(float), (size_t)w->GL, f) == (size_t)w->GL;
        if (nn) {
            w->rbase[s] = c.rbase;
            ok &= fread(w->hid + (size_t)s * NN_H, sizeof(float), NN_H, f) == NN_H;
            ok &= fread(w->elig + (size_t)s * NN_OUTW, sizeof(float), NN_OUTW, f) == NN_OUTW;
            ok &= fread(w->dW + (size_t)s * NN_OUTW, sizeof(float), NN_OUTW, f) == NN_OUTW;
            ok &= fread(w->ls + (size_t)s * NN_LS, sizeof(float), NN_LS, f) == NN_LS;
        }
        if (!ok) { fprintf(stderr, "%s is truncated (creature %d)\n", path, k); fclose(f); return -4; }
    }
    fclose(f);
    w->rng_world = h.rng_world;   /* init_slot drew from the world RNG once per creature: restore the saved stream */
    return 0;
}