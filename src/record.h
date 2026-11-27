/* record.h - dumps a run to two small text files for tools/showcase.html (--record):
   series_rankN.csv (populations and mean genes every 50 ticks) and frames_rankN.txt (~60 replay snapshots). */
#ifndef RECORD_H
#define RECORD_H
#include <stdio.h>
#include <string.h>
#include "sim.h"
#define REC_GRID 24
typedef struct { FILE *s, *f; long every, frame_every, clip_a, clip_b, clip_every; } Rec;

static inline int rec_open(Rec *r, const char *dir, int rank, const World *w) {
    char p[512];
    snprintf(p, sizeof p, "%s/series_rank%d.csv", dir, rank); r->s = fopen(p, "w");
    snprintf(p, sizeof p, "%s/frames_rank%d.txt", dir, rank); r->f = fopen(p, "w");
    if (!r->s || !r->f) return 0;
    r->every = 50; r->frame_every = 500; r->clip_a = r->clip_b = -1; r->clip_every = 2;
    fprintf(r->s, "tick,rabbits,foxes,plants,r_speed,f_speed,r_sense,f_sense,r_energy,f_energy\n");
    fprintf(r->f, "W %g %g", w->P.world, w->P.lake_r);
    for (int l = 0; l < w->P.n_lakes; l++) fprintf(r->f, " %g %g", w->lx[l], w->ly[l]);
    fprintf(r->f, "\n");
    return 1;
}

/* call once after every simulation step. Optional: set r.clip_a/clip_b to record a dense clip. */
static inline void rec_step(Rec *r, const World *w) {
    long t = w->tick;
    if (!r->s) return;
    if (t % r->every == 0) {
        double sp[2] = {0, 0}, se[2] = {0, 0}, en[2] = {0, 0}; long n[2] = {0, 0}; int plants = 0;
        for (int i = 0; i < w->n_slots; i++) {
            if (w->alive[i] != 1) continue;
            int s = w->species[i]; const float *g = w->genome + (size_t)i * w->GL;
            sp[s] += g[G_SPEED]; se[s] += g[G_SENSE]; en[s] += w->energy[i]; n[s]++;
        }
        for (int p = 0; p < w->P.n_plants; p++) plants += w->p_alive[p];
        /* an extinct species has no mean: write nan (a gap in the showcase charts), not 0 (a fake "gene collapse") */
        for (int s = 0; s < 2; s++)
            if (n[s]) { sp[s] /= n[s]; se[s] /= n[s]; en[s] /= n[s]; } else sp[s] = se[s] = en[s] = NAN;
        fprintf(r->s, "%ld,%ld,%ld,%d,%g,%g,%g,%g,%g,%g\n", t, n[RABBIT], n[FOX], plants,
                sp[RABBIT], sp[FOX], se[RABBIT], se[FOX], en[RABBIT], en[FOX]);
        fflush(r->s);
    }
    int clip = t >= r->clip_a && t < r->clip_b && t % r->clip_every == 0;
    if (t % r->frame_every == 0 || clip) {
        int tot[REC_GRID * REC_GRID], al[REC_GRID * REC_GRID];
        memset(tot, 0, sizeof tot); memset(al, 0, sizeof al);
        for (int p = 0; p < w->P.n_plants; p++) {
            int gx = (int)(w->px[p] / w->P.world * REC_GRID), gy = (int)(w->py[p] / w->P.world * REC_GRID);
            if (gx < 0 || gy < 0 || gx >= REC_GRID || gy >= REC_GRID) continue;
            tot[gy * REC_GRID + gx]++; al[gy * REC_GRID + gx] += w->p_alive[p] ? 1 : 0;
        }
        fprintf(r->f, "%ld|", t);
        for (int c = 0; c < REC_GRID * REC_GRID; c++) fputc('0' + (tot[c] ? al[c] * 9 / tot[c] : 0), r->f);
        for (int s = 0; s < 2; s++) {
            fputc('|', r->f);
            for (int i = 0; i < w->n_slots; i++)
                if (w->alive[i] == 1 && w->species[i] == s) fprintf(r->f, "%.1f,%.1f;", w->x[i], w->y[i]);
        }
        fputc('\n', r->f); fflush(r->f);
    }
}
static inline void rec_close(Rec *r) { if (r->s) fclose(r->s); if (r->f) fclose(r->f); r->s = r->f = NULL; }
#endif