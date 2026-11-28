/* Perception + decision making. Two interchangeable brains share one interface:
 *   BRAIN_RULE : hand-written priority rules (flee > hunger/thirst/mate drive), like the video.
 *   BRAIN_NN   : recurrent neural net, weights are part of the genome and evolve; optionally the
 *                readout layer also LEARNS during the creature's life (reward-modulated REINFORCE).
 * Interactions (eat / drink / mate) are contact reflexes shared by both brains. A neural brain steers (turn + speed)
 * and, for a plant within reach, decides whether to swallow it: in the changing world one plant colour is poisonous
 * and which one flips, so that is the decision an animal has to learn from its own experience. */
#include "sim.h"
#include <string.h>

static inline int plant_in_reach(const Percept *P, int colour) {
    return P->plant_id[colour] >= 0 && P->plant_d2[colour] <= EAT_REACH_PLANT * EAT_REACH_PLANT;
}

/* one smelled source: weight 1 - d/sense (like sight), summed per odour type, with its direction */
static inline void smell_add(Percept *P, int o, float dx, float dy, float d, float sense) {
    float wgt = 1.0f - d / sense; if (wgt <= 0.0f) return;
    P->sw[o] += wgt;
    if (d > 1e-3f) { P->sx[o] += wgt * dx / d; P->sy[o] += wgt * dy / d; }
}

/* in-heat pheromone of the animal's own species, one sex, from the coarse scent grid (long range, see SCENT_CELL);
 * each cell's ready animals smell as one source at their centroid. The animal's own pheromone is left out. */
static void heat_add(const World *w, int i, Percept *P, int o, int sex) {
    const float xi = w->x[i], yi = w->y[i];
    const int sn = w->snx, scx = scent_coord(w, xi), scy = scent_coord(w, yi);
    const int self = (w->sex[i] == sex && mate_ready(w, i));
    const float *S = w->scent + (size_t)(w->species[i] * 2 + sex) * sn * sn * 3;
    for (int oy = -1; oy <= 1; oy++) {
        int yy = scy + oy; if (yy < 0 || yy >= sn) continue;
        for (int ox = -1; ox <= 1; ox++) {
            int xx = scx + ox; if (xx < 0 || xx >= sn) continue;
            const float *c = S + (size_t)(yy * sn + xx) * 3;
            float n = c[0], sumx = c[1], sumy = c[2];
            if (self && oy == 0 && ox == 0) { n -= 1.0f; sumx -= xi; sumy -= yi; }
            if (n <= 0.5f) continue;
            float dx = sumx / n - xi, dy = sumy / n - yi, d = sqrtf(dx * dx + dy * dy), q = d / SCENT_LEN;
            float k = n / (1.0f + q * q);
            P->sw[o] += k;
            if (d > 1e-3f) { P->sx[o] += k * dx / d; P->sy[o] += k * dy / d; }
        }
    }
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
    P->plant_id[0] = P->plant_id[1] = -1; P->plant_d2[0] = P->plant_d2[1] = 1e30f;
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
                if (nn) {                        /* the neural brain sees "an animal" and smells what kind */
                    float d = sqrtf(d2);
                    ray_add(P, hd, dx, dy, d, sense, CH_ANIMAL);
                    smell_add(P, sj == FOX ? OD_FOX : OD_RABBIT, dx, dy, d, sense);
                }
                /* the labelled facts below drive the rule brain and the contact reflexes (touch), never neural steering */
                if (sj != sp) {
                    if (sp == RABBIT) {          /* fox in view: threat */
                        if (d2 < bt) { bt = d2; P->has_thr = 1; P->thr_dx = dx; P->thr_dy = dy; }
                    } else {                     /* fox sees rabbit: prey */
                        if (d2 < bf) { bf = d2; P->has_food = 1; P->food_kind = ACT_EAT_PREY;
                                       P->food_id = j; P->food_dx = dx; P->food_dy = dy; }
                    }
                } else if (w->sex[j] != sx && mate_ready(w, j)) {
                    if (d2 < bm) { bm = d2; P->has_mate = 1; P->mate_id = j; P->mate_dx = dx; P->mate_dy = dy; }
                }
            }
            if (nn && w->P.n_deer > 0) {         /* harmless deer: look like any animal, smell of deer */
                for (int k = w->dcell_start[c]; k < w->dcell_start[c + 1]; k++) {
                    int e = w->dcell_items[k];
                    float dx = w->deer_x[e] - xi, dy = w->deer_y[e] - yi, d2 = dx * dx + dy * dy;
                    if (d2 > s2) continue;
                    float d = sqrtf(d2);
                    ray_add(P, hd, dx, dy, d, sense, CH_ANIMAL);
                    smell_add(P, OD_DEER, dx, dy, d, sense);
                }
            }
            if (sp == RABBIT) {                  /* rabbits also eat plants */
                for (int k = w->pcell_start[c]; k < w->pcell_start[c + 1]; k++) {
                    int p = w->pcell_items[k]; if (!w->p_alive[p]) continue;
                    float dx = w->px[p] - xi, dy = w->py[p] - yi, d2 = dx * dx + dy * dy;
                    if (d2 > s2) continue;
                    const int ty = plant_type(p);
                    if (nn) ray_add(P, hd, dx, dy, sqrtf(d2), sense, ty ? CH_PLANT_B : CH_PLANT_A);
                    if (d2 < P->plant_d2[ty]) { P->plant_d2[ty] = d2; P->plant_id[ty] = p; }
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
        if (nn) ray_add(P, hd, dx, dy, de > 0 ? de : 0, sense, CH_WATER);
        if (de < bw) { bw = de; P->has_water = 1; P->w_dx = dx; P->w_dy = dy; }
    }
    if (P->has_water) { P->w_d = bw; P->in_lake = (bw <= LAKE_EDGE); }

    /* in-heat pheromones of the own species, both sexes (long range): which one matters is for the animal to learn */
    if (nn) { heat_add(w, i, P, OD_HEAT_F, FEMALE); heat_add(w, i, P, OD_HEAT_M, MALE); }
}

static void build_obs(const World *w, int i, const Percept *P, float *o) {
    const SpeciesParams *S = &w->P.sp[w->species[i]];
    memcpy(o, P->ray, sizeof(P->ray));
    int k = NN_RAYS * NN_CH;
    o[k++] = w->energy[i] / S->max_energy;
    o[k++] = w->water[i];
    o[k++] = (w->age[i] >= S->mature_age) ? w->urge[i] : 0.0f;
    o[k++] = (w->preg[i] >= 0.0f) ? 1.0f : 0.0f;
    o[k++] = (w->sex[i] == FEMALE) ? 1.0f : 0.0f;   /* one inherited brain serves both sexes: let it tell them apart */
    const float c = cosf(w->heading[i]), s = sinf(w->heading[i]);   /* smells in the body frame */
    for (int od = 0; od < N_ODOUR; od++) {           /* each odour goes to this island's slot for it */
        float *q = o + IN_SMELL + 3 * w->perm[od];
        const float st = smell_strength(P, od), l = sqrtf(P->sx[od] * P->sx[od] + P->sy[od] * P->sy[od]);
        const float ux = l > 1e-6f ? P->sx[od] / l : 0.0f, uy = l > 1e-6f ? P->sy[od] / l : 0.0f;
        q[0] = st;
        q[1] = st * ( ux * c + uy * s);              /* + ahead, - behind */
        q[2] = st * (-ux * s + uy * c);              /* + left,  - right  */
    }
    /* taste: which colour is within reach (+1 only A, -1 only B, 0 none or both) */
    o[IN_TASTE] = (float)plant_in_reach(P, 0) - (float)plant_in_reach(P, 1);
}

/* cue features for the critic, from the observation: odour strength per slot, best sight of plant A / B / water, 1 */
static void cue_features(const float *in, float *phi) {
    for (int k = 0; k < N_ODOUR; k++) phi[k] = in[IN_SMELL + 3 * k];
    float a = 0, b = 0, wv = 0;
    for (int r = 0; r < NN_RAYS; r++) {
        a = fmaxf(a, in[r * NN_CH + CH_PLANT_A]); b = fmaxf(b, in[r * NN_CH + CH_PLANT_B]);
        wv = fmaxf(wv, in[r * NN_CH + CH_WATER]);
    }
    phi[F_PLANT_A] = a; phi[F_PLANT_B] = b; phi[F_WATER] = wv; phi[F_BIAS] = 1.0f;
}

/* where a sight channel is, in the body frame: sum over beams of value * sin / cos(beam angle) (+ left / + ahead) */
static float sight_left(const float *in, int ch) {
    float l = 0;
    for (int r = 0; r < NN_RAYS; r++) l += in[r * NN_CH + ch] * sinf((float)(r - NN_RAYS / 2) * NN_RAY_SPACING);
    return l;
}
static float sight_fwd(const float *in, int ch) {
    float f = 0;
    for (int r = 0; r < NN_RAYS; r++) f += in[r * NN_CH + ch] * cosf((float)(r - NN_RAYS / 2) * NN_RAY_SPACING);
    return f;
}

void world_observe(const World *w, int i, float *obs) {
    Percept P; perceive(w, i, &P);
    build_obs(w, i, &P, obs);
}

static inline float sigmoidf(float z) { return 1.0f / (1.0f + expf(-z)); }

/* steering readout index helpers (inside Wo / dW / elig): weight of output k on hidden unit j, bias of output k */
#define RO_W(k, j) ((k) * NN_H + (j))
#define RO_B(k)    (NN_STEER * NN_H + (k))
#define EAT_QCLIP  10.0f                                 /* learned value corrections live in reward units */

#define VCLIP      10.0f                                 /* learned cue values live in reward units */

/* the critic's learning step: TD(lambda) on the cue values, with Mackintosh attention and Pearce-Hall-style
 * surprise. raw = cue strengths as sensed; the critic sees each cue relative to its usual level (sensory adaptation:
 * a smell that is always there, like the pheromones of a crowd of rabbits, stops carrying information, as a real nose
 * stops noticing it). Returns the prediction error delta (0 on the first tick of a life). */
static float critic_step(World *w, int i, const float *g, float r, const float *raw) {
    const Params *pp = &w->P;
    float *L = w->ls + (size_t)i * NN_LS, *dv = L + LS_DV, *z = L + LS_Z, *att = L + LS_ATT, *php = L + LS_PHI;
    float *mu = L + LS_MU, *nsq = L + LS_N;
    const float *v0 = g + OFF_V0;
    float phi[NF];
    for (int j = 0; j < F_BIAS; j++) { phi[j] = raw[j] - mu[j]; mu[j] += pp->habituate * (raw[j] - mu[j]); }
    phi[F_BIAS] = 1.0f;
    float vnow = 0;
    for (int j = 0; j < NF; j++) vnow += (v0[j] + dv[j]) * phi[j];
    float delta = 0;
    if (L[LS_VP] != PHI_NONE) {
        const float y = r + pp->td_gamma * vnow;          /* what the last situation turned out to be worth */
        delta = y - L[LS_VP];                             /* surprise: better (+) or worse (-) than expected */
        /* WHEN TO LEARN: learn faster when surprised more than usual (fast vs slow average of |delta|), e.g. after
         * the world flipped or on a new island; slower when predictions are as good as they usually are */
        const float ad = fabsf(delta);
        L[LS_SF] += pp->surprise_fast * (ad - L[LS_SF]);
        L[LS_SS] += pp->surprise_slow * (ad - L[LS_SS]);
        const float m = clampf(L[LS_SF] / (L[LS_SS] + 1e-3f), 0.25f, 3.0f);
        const float av = pp->alpha_v * expf(0.5f * g[OFF_GLV]) * m;
        /* WHAT TO LOOK FOR (Mackintosh): a cue gains attention when it alone predicts the outcome better than the
         * other cues together, and loses it otherwise; ignored cues are learned about slowly (latent inhibition) */
        const float vb = v0[F_BIAS] + dv[F_BIAS];
        for (int j = 0; j < F_BIAS; j++) {
            const float pj = fabsf(php[j]);
            if (pj < 0.01f) continue;
            const float cj = (v0[j] + dv[j]) * php[j], alone = vb + cj, rest = L[LS_VP] - cj;
            att[j] = clampf(att[j] + pp->att_eta * pj * (fabsf(y - rest) - fabsf(y - alone)), 0.1f, 1.0f);
        }
        /* ANTICIPATION: TD(lambda) moves the value of each recently sensed cue toward what followed it. Each cue's step
         * is scaled by how rarely it is sensed (running mean square of its trace): a rare, striking cue, like the smell
         * of the fox that was there when a herd-mate was killed, is learned in one or two events (as fear conditioning
         * is in real animals) while ever-present cues change slowly */
        const float keep = 1.0f - pp->val_forget;
        for (int j = 0; j < NF; j++) {
            nsq[j] += 0.01f * (z[j] * z[j] - nsq[j]);
            const float step = av * (j == F_BIAS ? 1.0f : att[j]) / sqrtf(nsq[j] + 0.01f);
            dv[j] = clampf(keep * dv[j] + step * delta * z[j], -VCLIP, VCLIP);
        }
    }
    for (int j = 0; j < NF; j++) { z[j] = pp->td_gamma * pp->td_lambda * z[j] + phi[j]; php[j] = phi[j]; }
    L[LS_VP] = vnow;
    return delta;
}

/* One brain step for creature i (touches only slot i). Three learners share one reward signal:
 *  - ANTICIPATION (critic): what each sensed cue (each odour, the sight of each plant colour, water) predicts, learned
 *    by TD(lambda), with attention and surprise (critic_step). The cue values also steer (taxis, see decide).
 *  - STEERING (turn, speed) by actor-critic: REINFORCE with a decaying eligibility trace, driven by the critic's
 *    prediction error instead of the raw reward, so moving toward something that predicts food is credited at once.
 *  - EATING by value learning: the value of swallowing a plant of a given taste, Q(taste) = b + w * taste, is
 *    corrected with the delta rule  Q += eat_alpha * (reward - Q)  on the tick after each meal (Rescorla-Wagner).
 *    Unlike a policy gradient it does not stall once the animal is confident, so an animal that liked colour A
 *    changes its mind within a few meals when A turns poisonous.
 * Order: 1. learn from last tick's reward  2. h <- tanh(Wx*in + Wh*h + bh)  3. readout -> turn, speed (+ Gaussian
 * exploration noise when learning)  4. steering eligibility e += eps * h;  5. eat decision (when a plant is in reach):
 * take the better-valued colour and swallow it if its value is positive. The choice is greedy on purpose: a sampled
 * choice is re-drawn every tick an animal stands next to a plant, so "rarely" became "eventually" and knowing animals
 * still ate poison. Exploration comes from the learning rule instead (eat_split: a colour that disappoints makes the
 * other one look better) and from the slow fading of learned values (eat_forget).
 * Both learning modes learn into a per-creature delta dW on top of the inherited values, which slowly decays back
 * (forgetting): noise cannot pile up over a long life, and an old aversion fades so the animal tries that colour again.
 * LEARN_BALDWIN: dW dies with the creature (children start from the plain genome).
 * LEARN_LAMARCK: a parent's current dW is added into the genome it passes on (see resolve / spawn_child).
 * reach_mask: colours within reach of a hungry animal (bit 0 = A, bit 1 = B); *eat returns the colour it swallows, or -1. */
static void nn_step(World *w, int i, const float *in, int reach_mask, float *turn, float *spdf, int *eat) {
    const Params *pp = &w->P;
    float *g = w->genome + (size_t)i * w->GL + N_GENES;
    const float *Wx = g + OFF_WX, *Wh = g + OFF_WH, *bh = g + OFF_BH;
    const float *Wo = g + OFF_WO;                        /* steering Wo[STEER][H], bo[STEER], then eat_b, eat_w */
    float *h = w->hid + (size_t)i * NN_H;
    float *dW = w->dW + (size_t)i * NN_OUTW, *el = w->elig + (size_t)i * NN_OUTW;

    if (pp->learn) {
        /* reward for last tick's action: events (mating, near miss) + drop of the homeostatic deficit */
        float dnow = drive_deficit(w, i), r = w->reward[i];
        if (w->dprev[i] != PHI_NONE) r += pp->drive_k * (w->dprev[i] - dnow);
        w->dprev[i] = dnow;
        r = clampf(r, -10.0f, 10.0f);
        float raw[NF];
        cue_features(in, raw);
        const float delta = critic_step(w, i, g, r, raw);
        const float *L = w->ls + (size_t)i * NN_LS;
        const float m = clampf(L[LS_SF] / (L[LS_SS] + 1e-3f), 0.25f, 3.0f);
        const float la = pp->lr * expf(0.5f * g[OFF_GLA]) * m;
        const float keep = 1.0f - pp->forget;
        for (int q = 0; q < RO_EAT_B; q++) {             /* steering: actor-critic through the trace */
            dW[q] = clampf(keep * dW[q] + la * delta * el[q], -NN_WCLIP, NN_WCLIP);
            el[q] *= pp->elig_decay;
        }
        const float ekeep = 1.0f - pp->eat_forget;
        dW[RO_EAT_B] *= ekeep; dW[RO_EAT_W] *= ekeep;
        if (el[RO_EAT_B] != 0.0f) {                      /* it swallowed a plant last tick: was it worth it? */
            const float t = el[RO_EAT_W];                /* the colour it ate (+1 A / -1 B) */
            const float qv = Wo[RO_EAT_B] + dW[RO_EAT_B] + (Wo[RO_EAT_W] + dW[RO_EAT_W]) * t;
            const float d = pp->eat_alpha * (r - qv);    /* delta rule on the raw outcome (prediction error) */
            /* Q(colour) = b + w*t. Moving b by s*d and w by (1-s)*d*t moves this colour's value by exactly d and the other
             * colour's by (2s-1)*d: s = 0.5 learns the colours independently, s < 0.5 also infers "then the other one
             * is better" (exactly one colour is safe in this world) */
            const float s = pp->eat_split;
            dW[RO_EAT_B] = clampf(dW[RO_EAT_B] + s * d, -EAT_QCLIP, EAT_QCLIP);
            dW[RO_EAT_W] = clampf(dW[RO_EAT_W] + (1.0f - s) * d * t, -EAT_QCLIP, EAT_QCLIP);
            el[RO_EAT_B] = el[RO_EAT_W] = 0.0f;
        }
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

    float eps[NN_STEER], z[NN_STEER];
    for (int k = 0; k < NN_STEER; k++) {
        float s = Wo[RO_B(k)] + dW[RO_B(k)];
        for (int j = 0; j < NN_H; j++) s += (Wo[RO_W(k, j)] + dW[RO_W(k, j)]) * h[j];
        eps[k] = pp->learn ? rng_gauss(&w->rng[i]) : 0.0f;
        z[k] = s + pp->explore * eps[k];
    }
    if (pp->learn) {
        for (int k = 0; k < NN_STEER; k++) {
            for (int j = 0; j < NN_H; j++) el[RO_W(k, j)] += eps[k] * h[j];
            el[RO_B(k)] += eps[k];
        }
    }
    *turn = tanhf(z[OUT_TURN]);
    *spdf = sigmoidf(z[OUT_SPEED]);
    *eat = -1;
    if (reach_mask) {                                    /* plants within reach: pick the better colour, swallow it? */
        const float b = Wo[RO_EAT_B] + dW[RO_EAT_B], wv = Wo[RO_EAT_W] + dW[RO_EAT_W];
        int c = (reach_mask & 1) ? 0 : 1;                /* colour 0 = A (t = +1), 1 = B (t = -1) */
        if (reach_mask == 3 && b - wv > b + wv) c = 1;
        const float t = c ? -1.0f : 1.0f, qv = b + wv * t;
        const int a = qv > 0.0f;                         /* greedy: swallow it if it is expected to do good */
        if (a && pp->learn) { el[RO_EAT_B] = 1.0f; el[RO_EAT_W] = t; }   /* remember the colour: learn from it next tick */
        if (a) *eat = c;
    }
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
    const int nn = (pp->brain == BRAIN_NN);
    int can_eat = 0;
    /* (the rule brain does not eat with a fox in view; a neural rabbit gets no such built-in knowledge of foxes) */
    if (hunger > hthr && !(P->has_thr && !nn) && P->has_food)
        can_eat = P->food_d <= ((P->food_kind == ACT_EAT_PLANT) ? EAT_REACH_PLANT : EAT_REACH_PREY);
    const int plant = can_eat && P->food_kind == ACT_EAT_PLANT;

    /* the neural brain thinks first: besides steering, it decides whether to swallow the plant it can taste.
     * (The rule brain and prey-eating foxes swallow whatever they reach.) */
    float turn = 0.0f, sf = 0.5f; int swallow = -1;
    float in[NN_IN];
    if (nn) {
        build_obs(w, i, P, in);
        nn_step(w, i, in, plant ? (plant_in_reach(P, 0) | (plant_in_reach(P, 1) << 1)) : 0, &turn, &sf, &swallow);
        /* TAXIS by learned value (innate rule, learned content): every cue pulls toward itself by its value (pushes away
         * if feared) times the attention paid to it. The pulls add up to one desired direction in the body frame; the
         * animal turns toward it, and the stronger the feeling the more it overrides ordinary steering (fear takes
         * over). Fear (negative value of what it smells) also makes it run. (A first version turned by the sideways
         * part of each pull only, so a feared fox straight ahead gave no signal at all and the rabbit ran into it.) */
        const float *gn = g + N_GENES, *v0 = gn + OFF_V0, *L = w->ls + (size_t)i * NN_LS;
        float df = 0.0f, dl = 0.0f, fear = 0.0f;
        for (int k = 0; k < N_ODOUR; k++) {
            const float val = L[LS_ATT + k] * (v0[k] + L[LS_DV + k]);
            df += val * in[IN_SMELL + 3 * k + 1];
            dl += val * in[IN_SMELL + 3 * k + 2];
            fear += val * in[IN_SMELL + 3 * k];
        }
        for (int c = 0; c < 2; c++) {                    /* the sight of each plant colour pulls by its value too */
            const int f = c ? F_PLANT_B : F_PLANT_A, ch = c ? CH_PLANT_B : CH_PLANT_A;
            const float val = L[LS_ATT + f] * (v0[f] + L[LS_DV + f]);
            df += val * sight_fwd(in, ch); dl += val * sight_left(in, ch);
        }
        const float mag = sqrtf(df * df + dl * dl);
        if (mag > 1e-4f) {
            const float wt = fminf(1.0f, pp->taxis_k * expf(0.5f * gn[OFF_GTAX]) * mag);
            const float aim = clampf(atan2f(dl, df) / NN_MAX_TURN, -1.0f, 1.0f);
            turn = (1.0f - wt) * turn + wt * aim;
        }
        if (fear < 0.0f) sf = clampf(sf - pp->fear_gain * fear, 0.0f, 1.0f);
    }
    if (can_eat && (!nn || !plant)) { act = P->food_kind; tgt = P->food_id; }
    else if (plant && swallow >= 0) { act = ACT_EAT_PLANT; tgt = P->plant_id[swallow]; }
    if (act == ACT_NONE && thirst > 0.15f && P->in_lake) act = ACT_DRINK;
    if (act == ACT_NONE && !female && urge >= URGE_THR && P->has_mate && P->mate_d <= MATE_REACH) {
        act = ACT_MATE; tgt = P->mate_id;
    }
    w->act[i] = (uint8_t)act; w->act_target[i] = tgt;

    /* rule brain, opportunism: when the strongest drive has nothing in sight, serve the strongest OTHER need whose
     * target is in sight (at least 0.25). Before, a half-fed fox hunting out of sight of prey walked past lakes until
     * its water ran out: 11-14 of the ~13 foxes per world died of thirst. Females waiting for a mate count as busy. */
    int go = mode;
    if (!nn) {
        int seen = (mode == 0) || (mode == 1 && P->has_food) || (mode == 2 && P->has_water)
                || (mode == 3 && (female || P->has_mate));
        if (!seen) {
            float b2 = 0.25f;
            if (mode != 1 && P->has_food && hunger > b2) { b2 = hunger; go = 1; }
            if (mode != 2 && P->has_water && thirst > b2) { b2 = thirst; go = 2; }
        }
    }

    /* ---- label what the creature is doing (debugging only) ---- */
    int st = ST_WANDER;
    if (act == ACT_EAT_PLANT || act == ACT_EAT_PREY) st = ST_EATING;
    else if (act == ACT_DRINK) st = ST_DRINKING;
    else if (act == ACT_MATE) st = ST_MATING;
    else if (sp == RABBIT && P->has_thr) st = ST_FLEE;
    else if (go == 1) st = P->has_food ? ST_SEEK_FOOD : ST_SEARCH_FOOD;
    else if (go == 2) st = P->has_water ? ST_SEEK_WATER : ST_SEARCH_WATER;
    else if (go == 3) st = P->has_mate ? ST_SEEK_MATE : ST_SEARCH_MATE;
    w->state[i] = (uint8_t)st;

    /* ---- movement: unit direction (ux,uy) and speed fraction f ---- */
    float ux = 0, uy = 0, f = 0.5f; int have = 0;

    if (nn) {
        w->heading[i] += turn * NN_MAX_TURN;
        ux = cosf(w->heading[i]); uy = sinf(w->heading[i]); f = sf; have = 1;
    } else {
        float tx = 0, ty = 0;
        if (sp == RABBIT && P->has_thr) {                      /* flee */
            tx = -P->thr_dx; ty = -P->thr_dy; have = 1; f = 1.0f;
        } else {
            f = 0.6f;
            if (go == 0) { f = 0.3f; }
            else if (go == 1) {
                if (P->has_food) { tx = P->food_dx; ty = P->food_dy; have = 1; f = (sp == FOX) ? 1.0f : 0.9f; }
            } else if (go == 2) {
                if (P->has_water) {
                    if (P->in_lake) f = 0.0f;                  /* stand and drink */
                    else { tx = P->w_dx; ty = P->w_dy; have = 1; f = 0.8f; }
                }
            } else {
                /* (the rule brain does not follow mate scent: tried, its foxes then found mates so easily that they
                 * boomed and ate the rabbits to extinction in 4 of 6 worlds; scent is an input the neural brain can use) */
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
    if (nn) {                    /* behaviour readout per odour type: how strong, and does it walk toward it or away */
        float *rd = w->sense_rd + (size_t)i * 2 * N_ODOUR;
        for (int od = 0; od < N_ODOUR; od++) {
            const float l = sqrtf(P->sx[od] * P->sx[od] + P->sy[od] * P->sy[od]);
            rd[2 * od] = smell_strength(P, od);
            rd[2 * od + 1] = (l > 1e-6f && step > 1e-6f) ? (P->sx[od] * ux + P->sy[od] * uy) / l : 0.0f;
        }
    }
}
