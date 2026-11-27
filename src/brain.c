/* Perception + decision making. Two interchangeable brains share one interface:
 *   BRAIN_RULE : hand-written priority rules (flee > hunger/thirst/mate drive), like the video.
 *   BRAIN_NN   : recurrent neural net, weights are part of the genome and evolve; optionally the
 *                readout layer also LEARNS during the creature's life (reward-modulated REINFORCE).
 * Interactions (eat / drink / mate) are contact reflexes shared by both brains, so a neural brain
 * only has to learn WHERE to move (turn + speed). */
#include "sim.h"
#include <string.h>

static inline int mate_ok(const World *w, int j) {
    const SpeciesParams *S = &w->P.sp[w->species[j]];
    if (w->age[j] < S->mature_age || w->urge[j] < URGE_THR) return 0;
    return (w->sex[j] == FEMALE) ? (w->preg[j] < 0.0f) : 1;
}

/* put one perceived entity into the egocentric ray array (max over entities per beam and channel) */
static inline void ray_add(Percept *P, float heading, float dx, float dy, float d, float sense, int ch) {
    float b = atan2f(dy, dx) - heading;
    b -= 6.2831853f * floorf((b + 3.14159265f) / 6.2831853f);          /* wrap to [-pi, pi) */
    int r = (int)floorf(b / NN_RAY_SPACING + 0.5f) + NN_RAYS / 2;
    if (r < 0 || r >= NN_RAYS) return;                                  /* behind the creature: blind */
    float v = 1.0f - d / sense; if (v < 0) v = 0;
    float *c = &P->ray[r * NN_CH + ch];
    if (v > *c) *c = v;
}

void perceive(const World *w, int i, Percept *P) {
    memset(P, 0, sizeof(*P));
    const size_t GL = (size_t)w->GL;
    const float sense = w->genome[i * GL + G_SENSE], s2 = sense * sense;
    const float xi = w->x[i], yi = w->y[i], hd = w->heading[i];
    const int sp = w->species[i], sx = w->sex[i], nn = (w->P.brain == BRAIN_NN);
    float bt = 1e30f, bf = 1e30f, bm = 1e30f;
    const int cap = w->P.scan_cap;
    const int cx = cell_coord(w, xi), cy = cell_coord(w, yi);

    for (int oy = -1; oy <= 1; oy++) {
        int yy = cy + oy; if (yy < 0 || yy >= w->gnx) continue;
        for (int ox = -1; ox <= 1; ox++) {
            int xx = cx + ox; if (xx < 0 || xx >= w->gnx) continue;
            int c = yy * w->gnx + xx;
            const int ca = w->cell_start[c], cb = w->cell_start[c + 1], cn = cb - ca;
            int lim = cn, off = 0;
            if (cap > 0 && cn > cap) {           /* crowded cell: look at `cap` creatures from a per-creature, per-tick random start */
                lim = cap; off = (int)(((uint32_t)i * 2654435761u + (uint32_t)w->tick * 40503u) % (uint32_t)cn);
            }
            for (int q = 0; q < lim; q++) {
                int k = ca + off + q; if (k >= cb) k -= cn;
                int j = w->cell_items[k]; if (j == i) continue;
                float dx = w->x[j] - xi, dy = w->y[j] - yi, d2 = dx * dx + dy * dy;
                if (d2 > s2) continue;
                int sj = w->species[j];
                if (sj != sp) {
                    if (sp == RABBIT) {          /* fox in view: threat */
                        if (nn) ray_add(P, hd, dx, dy, sqrtf(d2), sense, 1);
                        if (d2 < bt) { bt = d2; P->has_thr = 1; P->thr_dx = dx; P->thr_dy = dy; }
                    } else {                     /* fox sees rabbit: prey */
                        if (nn) ray_add(P, hd, dx, dy, sqrtf(d2), sense, 0);
                        if (d2 < bf) { bf = d2; P->has_food = 1; P->food_kind = ACT_EAT_PREY;
                                       P->food_id = j; P->food_dx = dx; P->food_dy = dy; }
                    }
                } else if (w->sex[j] != sx && mate_ok(w, j)) {
                    if (nn) ray_add(P, hd, dx, dy, sqrtf(d2), sense, 2);
                    if (d2 < bm) { bm = d2; P->has_mate = 1; P->mate_id = j; P->mate_dx = dx; P->mate_dy = dy; }
                }
            }
            if (sp == RABBIT) {                  /* rabbits also eat plants */
                for (int k = w->pcell_start[c]; k < w->pcell_start[c + 1]; k++) {
                    int p = w->pcell_items[k]; if (!w->p_alive[p]) continue;
                    float dx = w->px[p] - xi, dy = w->py[p] - yi, d2 = dx * dx + dy * dy;
                    if (d2 > s2) continue;
                    if (nn) ray_add(P, hd, dx, dy, sqrtf(d2), sense, 0);
                    if (d2 >= bf) continue;
                    bf = d2; P->has_food = 1; P->food_kind = ACT_EAT_PLANT;
                    P->food_id = p; P->food_dx = dx; P->food_dy = dy;
                }
            }
        }
    }
    if (P->has_thr)  P->thr_d  = sqrtf(bt);
    if (P->has_food) P->food_d = sqrtf(bf);
    if (P->has_mate) P->mate_d = sqrtf(bm);

    float bw = 1e30f;                            /* water: distance to nearest lake edge */
    for (int l = 0; l < w->P.n_lakes; l++) {
        float dx = w->lx[l] - xi, dy = w->ly[l] - yi;
        float de = sqrtf(dx * dx + dy * dy) - w->P.lake_r;
        if (de > sense) continue;
        if (nn) ray_add(P, hd, dx, dy, de > 0 ? de : 0, sense, 3);
        if (de < bw) { bw = de; P->has_water = 1; P->w_dx = dx; P->w_dy = dy; }
    }
    if (P->has_water) { P->w_d = bw; P->in_lake = (bw <= LAKE_EDGE); }
}

static void build_obs(const World *w, int i, const Percept *P, float *o) {
    const SpeciesParams *S = &w->P.sp[w->species[i]];
    memcpy(o, P->ray, sizeof(P->ray));
    int k = NN_RAYS * NN_CH;
    o[k++] = w->energy[i] / S->max_energy;
    o[k++] = w->water[i];
    o[k++] = (w->age[i] >= S->mature_age) ? w->urge[i] : 0.0f;
    o[k++] = (w->preg[i] >= 0.0f) ? 1.0f : 0.0f;
}

void world_observe(const World *w, int i, float *obs) {
    Percept P; perceive(w, i, &P);
    build_obs(w, i, &P, obs);
}

static inline float sigmoidf(float z) { return 1.0f / (1.0f + expf(-z)); }

/* One brain step for creature i (touches only slot i):
 *  1. learn: apply last tick's reward to the readout weights (REINFORCE with eligibility trace)
 *  2. recurrent hidden update  h <- tanh(Wx*in + Wh*h + bh)
 *  3. readout (+ exploration noise when learning) -> turn, speed
 *  4. accumulate eligibility  e += eps * h   (gradient of log pi for Gaussian pre-activation noise)
 * LEARN_BALDWIN: updates go to a per-creature delta dW that dies with the creature (genome untouched).
 * LEARN_LAMARCK: updates are written into the genome itself, so children inherit what was learned. */
static void nn_step(World *w, int i, const float *in, float *turn, float *spdf) {
    const Params *pp = &w->P;
    float *g = w->genome + (size_t)i * w->GL + N_GENES;
    const float *Wx = g + OFF_WX, *Wh = g + OFF_WH, *bh = g + OFF_BH;
    float *Wo = g + OFF_WO;                              /* Wo[OUT][H] immediately followed by bo[OUT] */
    float *h = w->hid + (size_t)i * NN_H;
    float *dW = w->dW + (size_t)i * NN_OUTW, *el = w->elig + (size_t)i * NN_OUTW;

    if (pp->learn) {
        float r = clampf(w->reward[i], -10.0f, 10.0f);
        float adv = r - w->rbase[i];
        w->rbase[i] += 0.01f * adv;                      /* running reward baseline (variance reduction) */
        float *tgt = (pp->learn == LEARN_LAMARCK) ? Wo : dW;
        for (int k = 0; k < NN_OUTW; k++) tgt[k] = clampf(tgt[k] + pp->lr * adv * el[k], -NN_WCLIP, NN_WCLIP);
        for (int k = 0; k < NN_OUTW; k++) el[k] *= pp->elig_decay;
    }

    float hn[NN_H];
    for (int j = 0; j < NN_H; j++) {
        float s = bh[j];
        const float *wx = Wx + j * NN_IN, *wh = Wh + j * NN_H;
        for (int k = 0; k < NN_IN; k++) s += wx[k] * in[k];
        for (int m = 0; m < NN_H; m++) s += wh[m] * h[m];
        hn[j] = tanhf(s);
    }
    memcpy(h, hn, sizeof hn);

    float eps[NN_OUT], z[NN_OUT];
    for (int k = 0; k < NN_OUT; k++) {
        float s = Wo[NN_OUT * NN_H + k] + dW[NN_OUT * NN_H + k];
        for (int j = 0; j < NN_H; j++) s += (Wo[k * NN_H + j] + dW[k * NN_H + j]) * h[j];
        eps[k] = pp->learn ? rng_gauss(&w->rng[i]) : 0.0f;
        z[k] = s + pp->explore * eps[k];
    }
    if (pp->learn) {
        for (int k = 0; k < NN_OUT; k++) {
            for (int j = 0; j < NN_H; j++) el[k * NN_H + j] += eps[k] * h[j];
            el[NN_OUT * NN_H + k] += eps[k];
        }
    }
    *turn = tanhf(z[0]);
    *spdf = sigmoidf(z[1]);
}

void decide(World *w, int i, const Percept *P) {
    const Params *pp = &w->P;
    const int sp = w->species[i];
    const SpeciesParams *S = &pp->sp[sp];
    const float *g = w->genome + (size_t)i * w->GL;
    const float vmax = g[G_SPEED];
    const int mature = w->age[i] >= S->mature_age, female = (w->sex[i] == FEMALE);

    float hunger = 1.0f - w->energy[i] / S->max_energy; if (hunger < 0) hunger = 0;
    float thirst = 1.0f - w->water[i];
    float urge = (mature && !(female && w->preg[i] >= 0.0f)) ? w->urge[i] : 0.0f;
    float mdrive = 0.7f * urge;      /* scaled so that real hunger/thirst can outrank the mating drive */

    /* dominant drive: 0 none, 1 hunger, 2 thirst, 3 mating (a property of the body, used by both brains) */
    float best = hunger; int mode = 1;
    if (thirst > best) { best = thirst; mode = 2; }
    if (mdrive > best && urge >= URGE_THR) { best = mdrive; mode = 3; }
    if (best < 0.2f) mode = 0;

    /* ---- contact reflexes (shared by every brain) ---- */
    int act = ACT_NONE, tgt = -1;
    float hthr = (sp == RABBIT) ? 0.15f : 0.20f;
    if (hunger > hthr && !P->has_thr && P->has_food) {
        float reach = (P->food_kind == ACT_EAT_PLANT) ? EAT_REACH_PLANT : EAT_REACH_PREY;
        if (P->food_d <= reach) { act = P->food_kind; tgt = P->food_id; }
    }
    if (act == ACT_NONE && thirst > 0.15f && P->in_lake) act = ACT_DRINK;
    if (act == ACT_NONE && !female && urge >= URGE_THR && P->has_mate && P->mate_d <= MATE_REACH) {
        act = ACT_MATE; tgt = P->mate_id;
    }
    w->act[i] = (uint8_t)act; w->act_target[i] = tgt;

    /* ---- label what the creature is doing (viewer / debugging only) ---- */
    int st = ST_WANDER;
    if (act == ACT_EAT_PLANT || act == ACT_EAT_PREY) st = ST_EATING;
    else if (act == ACT_DRINK) st = ST_DRINKING;
    else if (act == ACT_MATE) st = ST_MATING;
    else if (sp == RABBIT && P->has_thr) st = ST_FLEE;
    else if (mode == 1) st = P->has_food ? ST_SEEK_FOOD : ST_SEARCH_FOOD;
    else if (mode == 2) st = P->has_water ? ST_SEEK_WATER : ST_SEARCH_WATER;
    else if (mode == 3) st = P->has_mate ? ST_SEEK_MATE : ST_SEARCH_MATE;
    w->state[i] = (uint8_t)st;

    /* ---- movement: unit direction (ux,uy) and speed fraction f ---- */
    float ux = 0, uy = 0, f = 0.5f; int have = 0;

    if (pp->brain == BRAIN_NN) {
        float in[NN_IN], turn, sf;
        build_obs(w, i, P, in);
        nn_step(w, i, in, &turn, &sf);
        w->heading[i] += turn * NN_MAX_TURN;
        ux = cosf(w->heading[i]); uy = sinf(w->heading[i]); f = sf; have = 1;
    } else {
        float tx = 0, ty = 0;
        if (sp == RABBIT && P->has_thr) {                      /* flee */
            tx = -P->thr_dx; ty = -P->thr_dy; have = 1; f = 1.0f;
        } else {
            f = 0.6f;
            if (mode == 0) { f = 0.3f; }
            else if (mode == 1) {
                if (P->has_food) { tx = P->food_dx; ty = P->food_dy; have = 1; f = (sp == FOX) ? 1.0f : 0.9f; }
            } else if (mode == 2) {
                if (P->has_water) {
                    if (P->in_lake) f = 0.0f;                  /* stand and drink */
                    else { tx = P->w_dx; ty = P->w_dy; have = 1; f = 0.8f; }
                }
            } else {
                if (!female) { if (P->has_mate) { tx = P->mate_dx; ty = P->mate_dy; have = 1; f = 0.9f; } }
                else f = 0.15f;                                /* receptive female waits */
            }
        }
        if (have) {
            float d = sqrtf(tx * tx + ty * ty);
            if (d > 1e-4f) { ux = tx / d; uy = ty / d; } else have = 0;
        }
    }
    if (!have) {                                               /* wander with persistent heading */
        w->heading[i] += 0.35f * rng_gauss(&w->rng[i]);
        ux = cosf(w->heading[i]); uy = sinf(w->heading[i]);
    } else {
        w->heading[i] = atan2f(uy, ux);
    }
    float step = f * vmax;
    w->vx[i] = ux * step; w->vy[i] = uy * step; w->spd[i] = step;
}
