/* World state, tick pipeline, genetics, stats, migration.
 *
 * One tick:
 *   1. build_grid        (parallel cell ids + serial counting sort -> deterministic neighbour order)
 *   2. PHASE A parallel  perceive + decide: reads frozen state, writes only own slot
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
    p.plant_regrow = 400;
    p.n_lakes = 10; p.lake_r = 12;   /* impassable lakes: the only place to drink */
    p.n_refuges = 0;          /* thicket refuges: unused (0) */
    p.refuge_r = 10.0f; p.refuge_safety = 0.2f;
    /* start of the run */
    p.init[RABBIT] = 600; p.init[FOX] = 12;
    p.fox_release = 0;        /* foxes are present from tick 0 */
    p.ticks = 20000; p.seed = 1;
    strcpy(p.outdir, "out");
    /* brain / learning (--brain and --learn choose the mode; these are the learning constants) */
    p.brain = BRAIN_RULE; p.learn = LEARN_OFF;
    p.lr = 0.003f;            /* learning rate of the readout layer */
    p.explore = 0.25f;        /* exploration noise while learning */
    p.elig_decay = 0.95f;     /* how fast credit for an action fades */
    p.near_miss = 3.0f;       /* penalty a rabbit feels when a fox attacks and fails */
    /* genetics */
    p.mut_rate = 0.15f; p.mut_sigma = 0.08f;          /* trait genes: chance per gene, size (fraction of gene range) */
    p.w_mut_rate = 0.04f; p.w_mut_sigma = 0.15f;      /* neural-net weights */
    /* predation and mating */
    p.p_kill = 0.75f;         /* chance a fox catches a rabbit in reach */
    p.mate_energy = 0.6f;     /* fraction of max energy a female needs to conceive (male: half) */
    p.desir_cost = 0.015f;    /* upkeep paid by males for the desirability gene */
    /* islands (MPI ranks): swap a few animals between neighbouring worlds */
    p.migrate_every = 0; p.migrate_k = 4;
    /* output / safeguards */
    p.stats_every = 50; p.snap_every = 0; p.scan_cap = 64;
    p.sp[RABBIT] = (SpeciesParams){ .max_energy = 100, .food_gain = 35, .newborn_energy = 24,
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
        w->dW = ALLOC(float, (size_t)cap * NN_OUTW); w->rbase = ALLOC(float, cap);
    }
    w->gnx = (int)(p->world / SENSE_MAX); if (w->gnx < 1) w->gnx = 1;
    w->cell = p->world / (float)w->gnx;
    int nc = w->gnx * w->gnx;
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
    w->rng_world = w->P.seed * 2654435761ULL + 12345ULL;
    return w;
}

void world_destroy(World *w) {
    void *ptrs[] = { w->free_list, w->state, w->alive, w->species, w->sex, w->act, w->dead_cause, w->birth_flag, w->x, w->y,
        w->vx, w->vy, w->heading, w->spd, w->energy, w->water, w->urge, w->preg, w->reward, w->age, w->act_target,
        w->genome, w->pgenome, w->rng, w->hid, w->elig, w->dW, w->rbase, w->cell_of, w->cell_items, w->cell_start, w->cell_cursor, w->px, w->py,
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
        w->rbase[s] = 0;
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
            for (int j = 0; j < NN_OUT * NN_H; j++) nw[OFF_WO + j] = 0.5f * rng_gauss(&w->rng_world) / sqrtf((float)NN_H);
            nw[OFF_BO + 0] = 0.0f; nw[OFF_BO + 1] = 0.5f;   /* speed bias: start out moving */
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
    w->energy[i] -= cost; w->reward[i] = -cost;
    w->water[i] -= WATER_RATE;
    if (w->act[i] == ACT_DRINK) { w->water[i] += DRINK_RATE; w->reward[i] += 8.0f * DRINK_RATE; }
    if (w->water[i] > 1.0f) w->water[i] = 1.0f;
    if (w->water[i] <= 0.0f) { w->water[i] = 0.0f; w->energy[i] -= DEHYDRATION_COST; }

    if (w->age[i] >= S->mature_age && !pregnant) { w->urge[i] += g[G_URGE]; if (w->urge[i] > 1.0f) w->urge[i] = 1.0f; }
    w->age[i]++;
    if (pregnant) { w->preg[i] -= 1.0f; if (w->preg[i] < 0.0f) w->birth_flag[i] = 1; }

    if (w->energy[i] <= 0.0f) { w->alive[i] = 2; w->dead_cause[i] = (w->water[i] <= 0.0f) ? DEAD_THIRST : DEAD_STARVE; w->reward[i] = -10.0f; }
    else if (w->age[i] > S->max_age) { w->alive[i] = 2; w->dead_cause[i] = DEAD_AGE; }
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
                w->energy[i] = fminf(S->max_energy, w->energy[i] + S->food_gain); w->reward[i] += S->food_gain;
            }
        } else if (a == ACT_EAT_PREY) {
            if (w->alive[t] == 1) {
                float pk = P->p_kill;
                for (int k = 0; k < P->n_refuges; k++) {            /* hiding in a thicket makes the catch much harder */
                    float dx = w->x[t] - w->rx[k], dy = w->y[t] - w->ry[k];
                    if (dx * dx + dy * dy < P->refuge_r * P->refuge_r) { pk *= P->refuge_safety; break; }
                }
                if (rng_f(&w->rng_world) < pk) {
                    w->alive[t] = 2; w->dead_cause[t] = DEAD_EATEN; w->reward[t] = -10.0f;   /* (dead: never used for learning) */
                    w->energy[i] = fminf(S->max_energy, w->energy[i] + S->food_gain); w->reward[i] += S->food_gain;
                } else {
                    w->reward[t] -= P->near_miss;                    /* survivor learns "that was close": usable RL signal */
                }
            }
        } else if (a == ACT_MATE) {
            if (w->alive[t] == 1 && w->preg[t] < 0.0f && w->urge[t] >= URGE_THR && w->urge[i] >= URGE_THR
                && w->energy[t] >= P->mate_energy * S->max_energy && w->energy[i] >= 0.5f * P->mate_energy * S->max_energy) {   /* only well-fed animals breed */
                const float *gm = w->genome + (size_t)i * w->GL;
                if (rng_f(&w->rng_world) < gm[G_DESIR]) {          /* female accepts by male desirability */
                    const float *gf = w->genome + (size_t)t * w->GL;
                    w->preg[t] = gf[G_GEST];
                    memcpy(w->pgenome + (size_t)t * w->GL, gm, (size_t)w->GL * sizeof(float));
                    w->urge[t] = 0; w->urge[i] *= 0.2f;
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
        for (int j = N_GENES; j < w->GL; j++) {
            float v = src[j];
            if (rng_f(&w->rng_world) < P->w_mut_rate) v += rng_gauss(&w->rng_world) * P->w_mut_sigma;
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
        for (int b = 0; b < S->litter; b++) {
            if (w->energy[i] < S->newborn_energy + S->birth_cost + 2.0f) break;      /* too weak to bear another young */
            if (!spawn_child(w, i)) break;
            w->energy[i] -= S->birth_cost;
        }
    }
}

void world_step(World *w) {
    double t0 = omp_get_wtime(), t1;
#define LAP(ph) (t1 = omp_get_wtime(), w->t_phase[ph] += t1 - t0, t0 = t1)
    if (w->P.fox_release > 0 && w->tick == w->P.fox_release) spawn_initial(w, FOX, w->P.init[FOX]);
    build_grid(w);                                                     LAP(PH_GRID);
    int n = w->n_slots;
#pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < n; i++) {
        if (w->alive[i] != 1) continue;
        Percept P; perceive(w, i, &P); decide(w, i, &P);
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
    LAP(PH_PLANTS);
#undef LAP
    w->tick++;
}

/* ---------- stats / snapshots ---------- */
void world_stats(World *w, Stats *s, int reset) {
    memset(s, 0, sizeof *s);
    s->tick = w->tick; s->pop[0] = w->pop[0]; s->pop[1] = w->pop[1];
    memcpy(s->births, w->births, sizeof s->births); memcpy(s->deaths, w->deaths, sizeof s->deaths);
    int np = 0;
#pragma omp parallel for reduction(+ : np) if (w->P.n_plants > PAR_MIN_CHEAP)
    for (int p = 0; p < w->P.n_plants; p++) np += w->p_alive[p];
    s->plants = np;
    { int nc = w->gnx * w->gnx, mx = 0; for (int c = 0; c < nc; c++) { int o = w->cell_start[c + 1] - w->cell_start[c]; if (o > mx) mx = o; } s->max_cell = mx; }
    long cnt[N_SPECIES] = {0, 0};
    for (int i = 0; i < w->n_slots; i++) {
        if (w->alive[i] != 1) continue;
        int sp = w->species[i]; cnt[sp]++; s->energy[sp] += w->energy[i];
        for (int j = 0; j < N_GENES; j++) s->mean[sp][j] += w->genome[(size_t)i * w->GL + j];
    }
    for (int sp = 0; sp < N_SPECIES; sp++) {
        s->energy[sp] = cnt[sp] ? s->energy[sp] / (double)cnt[sp] : NAN;   /* NaN, not 0: an extinct species has no mean */
        for (int j = 0; j < N_GENES; j++) s->mean[sp][j] = cnt[sp] ? s->mean[sp][j] / (double)cnt[sp] : NAN;
    }
    if (reset) { memset(w->births, 0, sizeof w->births); memset(w->deaths, 0, sizeof w->deaths); }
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
int world_migrant_buflen(const World *w, int k) { return 1 + k * (3 + w->GL); }

static void take_migrant(World *w, int i, float *buf, int cnt) {
    int rec = 3 + w->GL;
    float *r = buf + 1 + (size_t)cnt * rec;
    r[0] = w->species[i]; r[1] = w->sex[i]; r[2] = w->energy[i];
    memcpy(r + 3, w->genome + (size_t)i * w->GL, (size_t)w->GL * sizeof(float));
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
    int rec = 3 + w->GL, cnt = (int)buf[0];
    for (int c = 0; c < cnt; c++) {
        const float *r = buf + 1 + (size_t)c * rec;
        int s = alloc_slot(w); if (s < 0) return;
        int sp = (int)r[0];
        init_slot(w, s, sp, (int)r[1], rng_f(&w->rng_world) * w->P.world, rng_f(&w->rng_world) * w->P.world, r[2]);
        w->age[s] = w->P.sp[sp].mature_age;
        memcpy(w->genome + (size_t)s * w->GL, r + 3, (size_t)w->GL * sizeof(float));
    }
}

/* ---------- population checkpoints ----------
 * A checkpoint stores everything needed to continue evolving/learning: for every living creature its body state,
 * genome (traits + neural weights), pending father genome if pregnant, and (neural brain) hidden state, eligibility trace,
 * learned readout delta and reward baseline; plus lakes, plants and the world RNG.
 * Resuming is statistically equivalent to an uninterrupted run, not bit-identical (slots are compacted). */
#define CK_MAGIC 0x31534F43u
typedef struct {
    uint32_t magic; int32_t gl, brain, n_plants, n_lakes, n_creatures, nn_h, nn_outw;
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
    h.nn_h = NN_H; h.nn_outw = NN_OUTW; h.world = w->P.world; h.tick = w->tick; h.rng_world = w->rng_world;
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
    if (fread(&h, sizeof h, 1, f) != 1 || h.magic != CK_MAGIC) { fprintf(stderr, "%s is not an ecosim population file\n", path); fclose(f); return -2; }
    if (h.gl != w->GL || h.brain != w->P.brain || h.n_plants != w->P.n_plants || h.n_lakes != w->P.n_lakes ||
        h.nn_h != NN_H || h.nn_outw != NN_OUTW || fabsf(h.world - w->P.world) > 1e-3f) {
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
    w->tick = h.tick; w->rng_world = h.rng_world;
    const int nn = (w->hid != NULL);
    for (int k = 0; k < h.n_creatures; k++) {
        CkCreature c;
        if (fread(&c, sizeof c, 1, f) != 1) { fprintf(stderr, "%s is truncated (creature %d)\n", path, k); fclose(f); return -4; }
        int s = alloc_slot(w);
        if (s < 0) { fprintf(stderr, "population file has more creatures than the internal cap allows\n"); fclose(f); return -5; }
        init_slot(w, s, c.species, c.sex, c.x, c.y, c.energy);
        w->age[s] = c.age; w->heading[s] = c.heading; w->water[s] = c.water; w->urge[s] = c.urge; w->preg[s] = c.preg; w->rng[s] = c.rng;
        ok = fread(w->genome + (size_t)s * w->GL, sizeof(float), (size_t)w->GL, f) == (size_t)w->GL;
        if (c.preg >= 0.0f) ok &= fread(w->pgenome + (size_t)s * w->GL, sizeof(float), (size_t)w->GL, f) == (size_t)w->GL;
        if (nn) {
            w->rbase[s] = c.rbase;
            ok &= fread(w->hid + (size_t)s * NN_H, sizeof(float), NN_H, f) == NN_H;
            ok &= fread(w->elig + (size_t)s * NN_OUTW, sizeof(float), NN_OUTW, f) == NN_OUTW;
            ok &= fread(w->dW + (size_t)s * NN_OUTW, sizeof(float), NN_OUTW, f) == NN_OUTW;
        }
        if (!ok) { fprintf(stderr, "%s is truncated (creature %d)\n", path, k); fclose(f); return -4; }
    }
    fclose(f);
    w->rng_world = h.rng_world;   /* init_slot drew from the world RNG once per creature: restore the saved stream */
    return 0;
}