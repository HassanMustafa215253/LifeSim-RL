/* Driver: one independent world per MPI rank (different seeds), OpenMP threads inside each world,
 * optional ring migration between ranks (island model), per-rank CSV stats, summary gather at the end.
 * Builds with or without MPI (-DUSE_MPI). */
#include "sim.h"
#include "record.h"      /* showcase recorder */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include <sys/stat.h>
#include <signal.h>
#include <unistd.h>
#include <errno.h>
#ifdef _WIN32
#include <direct.h>
#define mkdir(path, mode) _mkdir(path)
#endif
#ifdef USE_MPI
#include <mpi.h>
#endif
#ifdef USE_VIEW
#include "view.h"
#endif

/* mkdir -p for every directory component of `path` (the last component is NOT created: it is a file prefix or a leaf
 * that the caller creates). Pass "dir/" to create a directory itself. */
static void mkdir_parents(const char *path) {
    char buf[600]; snprintf(buf, sizeof buf, "%s", path);
    for (char *p = buf + 1; *p; p++)
        if (*p == '/' || *p == '\\') { char c = *p; *p = 0; mkdir(buf, 0755); *p = c; }
}

static volatile sig_atomic_t g_stop = 0;
static void on_stop(int sig) { (void)sig; g_stop = 1; }

static void usage(const char *a) {
    printf("usage: %s [options]\n"
           "  --ticks N          simulation length (default 20000)\n"
           "  --brain rule|nn    rule = hand-written rules, nn = recurrent neural-net brain (weights evolve)\n"
           "  --learn off|baldwin|lamarck   within-lifetime learning on the NN (needs --brain nn)\n"
           "  --preset big       larger world (give it before --rabbits/--foxes): 400x400, 8000 plants, 24 lakes, 1500 rabbits, 110 foxes\n"
           "  --rabbits N --foxes N   starting populations (foxes are always present from tick 0)\n"
           "  --seed N           base seed; rank r uses seed + r*1000003\n"
           "  --out DIR          output folder (default: out)\n"
           "  --threads N        OpenMP threads per rank\n"
           "  --record           also write the showcase files (series_rankN.csv, frames_rankN.txt) into --out\n"
           "  --save-pop PREFIX  save the population at the end;  --checkpoint-every T  also every T ticks\n"
           "  --load-pop FILE    resume from a saved population (--ticks is the TOTAL target)\n"
           "  --time-limit S     stop cleanly after S wall seconds\n"
           "  --migrate-every T  MPI island model: every T ticks each rank sends --migrate-k K creatures (default 4)\n"
           "                     to the next rank in a ring (0 = independent replicates, the default)\n"
           "  --no-migration     same as --migrate-every 0 (the default)\n"
           "  --profile          print where the time goes per tick phase (parallel vs serial) at the end\n"
           "  --view             live viewer (build with make view / make mpiview)\n"
           "  --quiet\n"
           "All other settings (world size, plants, lakes, mutation, costs, learning rates...) are fixed internally.\n", a);
}

static double wtime(void) {
#ifdef USE_MPI
    return MPI_Wtime();
#else
    return omp_get_wtime();
#endif
}

typedef struct {
    World *w; Params *P; FILE *csv; int rank, size, quiet;
    float *sbuf, *rbuf; int mlen;
    long ext_r, ext_f, total_births; double work, t0;
    Rec rec; int rec_on;                              /* showcase recorder (--record) */
    int stop_now;                                     /* all ranks agreed to stop (only set when migrating) */
} Ctx;

/* advance one tick: world step, extinction bookkeeping, migration, stats row, optional snapshot */
static void run_tick(void *vp) {
    Ctx *c = (Ctx *)vp; World *w = c->w; const Params *P = c->P;
    char path[1100];
    c->work += w->pop[RABBIT] + w->pop[FOX];            /* real work: living creatures, not the slot high-water mark */
    world_step(w);
    double tp = wtime();
    if (w->pop[RABBIT] == 0 && c->ext_r < 0) c->ext_r = w->tick;
    if (P->init[FOX] > 0 && w->tick > P->fox_release && w->pop[FOX] == 0 && c->ext_f < 0) c->ext_f = w->tick;
#ifdef USE_MPI
    if (c->size > 1 && P->migrate_every > 0 && P->migrate_k > 0 && w->tick % P->migrate_every == 0) {
        world_pack_migrants(w, P->migrate_k, c->sbuf);
        MPI_Sendrecv(c->sbuf, c->mlen, MPI_FLOAT, (c->rank + 1) % c->size, 7, c->rbuf, c->mlen, MPI_FLOAT,
                     (c->rank + c->size - 1) % c->size, 7, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        world_unpack_migrants(w, c->rbuf);
        /* Ranks exchange migrants in lock-step, so they must also STOP at the same tick: one rank leaving early
         * (Ctrl+C reaching ranks at different moments, --time-limit) would leave its neighbour blocked in Sendrecv.
         * Agree on it here, at the only point where the ranks are synchronised anyway. */
        int mine = g_stop || (P->time_limit > 0 && wtime() - c->t0 > P->time_limit), any = 0;
        MPI_Allreduce(&mine, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        c->stop_now = any;
    }
#endif
    double ts = wtime(); w->t_phase[PH_COMM] += ts - tp;
    if (w->tick % P->stats_every == 0) {
        Stats s; world_stats(w, &s, 1);
        c->total_births += s.births[0] + s.births[1];
        fprintf(c->csv, "%ld,%d,%d,%d,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld", s.tick, s.pop[0], s.pop[1], s.plants,
                s.births[0], s.births[1], s.deaths[0][DEAD_STARVE], s.deaths[0][DEAD_THIRST], s.deaths[0][DEAD_AGE],
                s.deaths[0][DEAD_EATEN], s.deaths[1][DEAD_STARVE], s.deaths[1][DEAD_THIRST], s.deaths[1][DEAD_AGE]);
        for (int sp = 0; sp < N_SPECIES; sp++) for (int g = 0; g < N_GENES; g++) fprintf(c->csv, ",%.4f", s.mean[sp][g]);
        fprintf(c->csv, ",%.2f,%.2f,%d\n", s.energy[0], s.energy[1], s.max_cell);
        fflush(c->csv);                                   /* so progress is visible on disk while running */
        if (w->cap_hits > 0 && !c->quiet) {               /* a flat line at --cap in the plots means births are being refused */
            fprintf(stderr, "[rank%d] WARNING tick %ld: population cap (%d) reached, %ld births refused - raise --cap, the curves are truncated\n",
                    c->rank, s.tick, P->cap, w->cap_hits);
            w->cap_hits = 0;
        }
        if (!c->quiet && w->tick % (P->stats_every * 20) == 0) {
            double el = wtime() - c->t0;
            printf("[rank%d] tick %6ld  rabbits %5d  foxes %4d  plants %5d  speed r=%.2f f=%.2f  sense r=%.1f f=%.1f  maxcell %d (%.0f tick/s)\n",
                   c->rank, s.tick, s.pop[0], s.pop[1], s.plants, s.mean[0][G_SPEED], s.mean[1][G_SPEED],
                   s.mean[0][G_SENSE], s.mean[1][G_SENSE], s.max_cell, (double)w->tick / el);
        }
    }
    if (P->checkpoint_every > 0 && P->save_path[0] && w->tick % P->checkpoint_every == 0) {
        snprintf(path, sizeof path, "%s_rank%d.pop", P->save_path, c->rank);
        if (world_save(w, path)) fprintf(stderr, "[rank%d] checkpoint write to %s FAILED (%s)\n", c->rank, path, strerror(errno));
    }
    if (c->rec_on) rec_step(&c->rec, w);
    if (P->snap_every > 0 && w->tick % P->snap_every == 0) {
        snprintf(path, sizeof path, "%s/snap_rank%d_t%ld.csv", P->outdir, c->rank, w->tick);
        world_snapshot(w, path);
    }
    w->t_phase[PH_STATS] += wtime() - ts;
}

/* --profile: where the wall time of a tick goes, per phase, worst rank and mean over ranks.
 * The serial share is what limits the OpenMP speedup (Amdahl: S(p) <= 1 / (f + (1-f)/p)). */
static void print_profile(const World *w, int rank, int size, int threads) {
    double all[64 * N_PHASE], *buf = NULL;
    double mine[N_PHASE]; memcpy(mine, w->t_phase, sizeof mine);
    if (!rank) buf = size <= 64 ? all : malloc((size_t)size * N_PHASE * sizeof(double));
#ifdef USE_MPI
    MPI_Gather(mine, N_PHASE, MPI_DOUBLE, buf, N_PHASE, MPI_DOUBLE, 0, MPI_COMM_WORLD);
#else
    memcpy(buf, mine, sizeof mine);
#endif
    if (rank) return;
    static const int serial[N_PHASE] = {0, 0, 0, 1, 1, 0, 1, 2};      /* 0 parallel, 1 serial, 2 communication */
    static const char *kind[3] = {"parallel", "serial", "comm"};
    double mean[N_PHASE] = {0}, mx[N_PHASE] = {0}, tot = 0, ser = 0;
    for (int r = 0; r < size; r++)
        for (int p = 0; p < N_PHASE; p++) {
            double v = buf[r * N_PHASE + p]; mean[p] += v / size; if (v > mx[p]) mx[p] = v;
        }
    for (int p = 0; p < N_PHASE; p++) { tot += mean[p]; if (serial[p] == 1) ser += mean[p]; }
    printf("\nprofile (%d rank(s) x %d thread(s), %ld ticks; seconds = mean over ranks)\n", size, threads, w->tick);
    printf(" %-24s | %-8s | %9s | %9s | %6s | %s\n", "phase", "kind", "mean s", "max s", "share", "ms/tick");
    for (int p = 0; p < N_PHASE; p++)
        printf(" %-24s | %-8s | %9.3f | %9.3f | %5.1f%% | %.3f\n", PHASE_NAME[p], kind[serial[p]],
               mean[p], mx[p], tot > 0 ? 100.0 * mean[p] / tot : 0.0, w->tick ? 1e3 * mean[p] / w->tick : 0.0);
    printf(" %-24s | %-8s | %9.3f |           | 100.0%% | %.3f\n", "total", "", tot, w->tick ? 1e3 * tot / w->tick : 0.0);
    if (tot > 0)
        printf(" serial share f = %.1f%% at %d thread(s)\n", 100.0 * ser / tot, threads);
    if (buf != all) free(buf);
}

int main(int argc, char **argv) {
    int rank = 0, size = 1;
#ifdef USE_MPI
    int provided; MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif
    setvbuf(stdout, NULL, _IOLBF, 0);   /* under mpirun stdout is a pipe: without this, progress lines can stay buffered for ages */
    Params P = params_default(); int threads = 0, quiet = 0, want_view = 0;
    int want_record = 0, want_profile = 0;
    for (int a = 1; a < argc; a++) {
        const char *k = argv[a]; const char *v = (a + 1 < argc) ? argv[a + 1] : NULL;
        if (!strcmp(k, "--quiet")) { quiet = 1; continue; }
        if (!strcmp(k, "--profile")) { want_profile = 1; continue; }
        if (!strcmp(k, "--no-migration")) { P.migrate_every = 0; continue; }   /* the default; kept so old commands work */
        if (!strcmp(k, "--view")) { want_view = 1; continue; }
        if (!strcmp(k, "--record")) { want_record = 1; continue; }
        if (!strcmp(k, "--help") || !strcmp(k, "-h")) { if (!rank) usage(argv[0]); goto done; }
        if (!v) { if (!rank) fprintf(stderr, "missing value for %s\n", k); goto done; }
        a++;
        if (!strcmp(k, "--ticks")) P.ticks = atoi(v);
        else if (!strcmp(k, "--seed")) P.seed = strtoull(v, NULL, 10);
        else if (!strcmp(k, "--brain")) P.brain = (!strcmp(v, "nn") || !strcmp(v, "mlp")) ? BRAIN_NN : BRAIN_RULE;
        else if (!strcmp(k, "--learn")) P.learn = !strcmp(v, "baldwin") ? LEARN_BALDWIN : (!strcmp(v, "lamarck") ? LEARN_LAMARCK : LEARN_OFF);
        else if (!strcmp(k, "--preset")) {
            if (!strcmp(v, "big")) { P.world = 400; P.n_plants = 8000; P.n_lakes = 24; P.init[RABBIT] = 1500; P.init[FOX] = 110; P.cap = 80000; }
            else { if (!rank) fprintf(stderr, "unknown preset %s\n", v); goto done; }
        }
        else if (!strcmp(k, "--rabbits")) P.init[RABBIT] = atoi(v);
        else if (!strcmp(k, "--foxes")) P.init[FOX] = atoi(v);
        else if (!strcmp(k, "--out")) snprintf(P.outdir, sizeof P.outdir, "%s", v);
        else if (!strcmp(k, "--threads")) threads = atoi(v);
        else if (!strcmp(k, "--save-pop")) snprintf(P.save_path, sizeof P.save_path, "%s", v);
        else if (!strcmp(k, "--load-pop")) snprintf(P.load_path, sizeof P.load_path, "%s", v);
        else if (!strcmp(k, "--checkpoint-every")) P.checkpoint_every = atoi(v);
        else if (!strcmp(k, "--time-limit")) P.time_limit = (float)atof(v);
        else if (!strcmp(k, "--migrate-every")) P.migrate_every = atoi(v);
        else if (!strcmp(k, "--migrate-k")) P.migrate_k = atoi(v);
        else { if (!rank) { fprintf(stderr, "unknown option %s\n", k); usage(argv[0]); } goto done; }
    }
    P.fox_release = 0;                            /* predators are always present from tick 0 */
    if (want_view && P.time_limit > 0) {          /* the viewer drives rank 0's loop and would not see the other ranks stop */
        if (!rank) fprintf(stderr, "note: --time-limit is ignored with --view (close the window instead)\n");
        P.time_limit = 0;
    }
    if (threads > 0) omp_set_num_threads(threads);
    if (!rank) {                                  /* create output and checkpoint directories (nested paths allowed) */
        char od[300]; snprintf(od, sizeof od, "%s/", P.outdir); mkdir_parents(od);
        if (P.save_path[0]) mkdir_parents(P.save_path);
    }
#ifdef USE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
    World *w = world_create(&P, rank);
    int resumed = 0;
    if (P.load_path[0]) {
        char lp[1100];
        if (strstr(P.load_path, "%d")) snprintf(lp, sizeof lp, P.load_path, rank);
        else {
            snprintf(lp, sizeof lp, "%s_rank%d.pop", P.load_path, rank);
            if (access(lp, R_OK) != 0) snprintf(lp, sizeof lp, "%s", P.load_path);   /* single file shared by all ranks */
        }
        if (world_load(w, lp)) {
            fprintf(stderr, "[rank%d] could not load %s\n", rank, lp);
#ifdef USE_MPI
            MPI_Abort(MPI_COMM_WORLD, 2);
#endif
            return 2;
        }
        resumed = 1;
        printf("[rank%d] resumed from %s at tick %ld with %d rabbits, %d foxes\n", rank, lp, w->tick, w->pop[RABBIT], w->pop[FOX]);
#ifdef USE_MPI
        if (size > 1 && P.migrate_every > 0 && P.migrate_k > 0) {   /* lock-step migration needs every rank at the same tick */
            long t[2] = {w->tick, -w->tick}, r[2];
            MPI_Allreduce(t, r, 2, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);
            if (r[0] != -r[1]) {
                if (!rank) fprintf(stderr, "the population files are at different ticks (%ld..%ld); resume them with "
                                           "--migrate-every 0, or load one shared file on every rank\n", -r[1], r[0]);
                MPI_Abort(MPI_COMM_WORLD, 2);
            }
        }
#endif
    } else {
        world_init(w);
    }

    char path[1100]; snprintf(path, sizeof path, "%s/stats_rank%d.csv", P.outdir, rank);
    FILE *csv = fopen(path, resumed ? "a" : "w");
    if (!csv) { fprintf(stderr, "cannot open %s\n", path); goto done; }
    fseek(csv, 0, SEEK_END);                      /* append mode: the start position is implementation-defined */
    if (!resumed || ftell(csv) == 0) {
    fprintf(csv, "tick,rabbits,foxes,plants,births_r,births_f,starve_r,thirst_r,age_r,eaten_r,starve_f,thirst_f,age_f");
    for (int s = 0; s < N_SPECIES; s++) for (int g = 0; g < N_GENES; g++) fprintf(csv, ",%c_%s", s ? 'f' : 'r', GENE_NAME[g]);
    fprintf(csv, ",r_energy,f_energy,max_cell\n");
    }

    if (!rank) printf("ecosim: %d rank(s) x %d thread(s), brain=%s, world=%.0f, %d ticks\n", size, omp_get_max_threads(),
                      P.brain == BRAIN_NN ? (P.learn ? (P.learn == LEARN_LAMARCK ? "nn+lamarck" : "nn+baldwin") : "nn") : "rule", P.world, P.ticks);
    Ctx c = {0};
    c.w = w; c.P = &P; c.csv = csv; c.rank = rank; c.size = size; c.quiet = quiet; c.ext_r = -1; c.ext_f = -1; c.t0 = wtime();
    c.mlen = world_migrant_buflen(w, P.migrate_k > 0 ? P.migrate_k : 1);
    c.sbuf = malloc((size_t)c.mlen * sizeof(float)); c.rbuf = malloc((size_t)c.mlen * sizeof(float));
    double t0 = c.t0;
    if (want_record) {
        c.rec_on = rec_open(&c.rec, P.outdir, rank, w);
        if (!c.rec_on) fprintf(stderr, "[rank%d] --record: cannot open files in %s\n", rank, P.outdir);
        else {
            c.rec.frame_every = P.ticks / 60 > 50 ? P.ticks / 60 : 50;   /* about 60 replay frames per run */
        }
    }

    int viewing = 0;
    if (want_view && rank == 0) {
#ifdef USE_VIEW
        ViewOpts vo; memset(&vo, 0, sizeof vo);
        vo.total_ticks = P.ticks; vo.outdir = P.outdir; vo.shot_path = NULL;
        vo.shot_tick = P.ticks; vo.select_slot = -1; vo.rank = rank; vo.size = size;
        viewing = 1;
        view_run(w, &vo, run_tick, &c);
        if (size > 1 && w->tick < P.ticks) printf("[rank0] viewer closed; finishing the remaining ticks headless so other ranks can complete\n");
#else
        fprintf(stderr, "this binary was built without the viewer; use `make view` or `make mpiview`\n");
#endif
    }
    if (!want_view) { signal(SIGINT, on_stop); signal(SIGTERM, on_stop); }   /* Ctrl+C = stop cleanly, save, summarise */
    int timed_out = 0;
    /* with migration the ranks run in lock-step and may only stop together (decided in run_tick at a migration tick) */
    const int lockstep = size > 1 && P.migrate_every > 0 && P.migrate_k > 0 && !want_view;
    if (!viewing || size > 1) {
        while (w->tick < P.ticks) {
            if (lockstep ? c.stop_now : g_stop) break;
            run_tick(&c);
            if (!lockstep && P.time_limit > 0 && wtime() - c.t0 > P.time_limit) { timed_out = 1; break; }
        }
        if (lockstep && c.stop_now && !g_stop) timed_out = 1;   /* time limit here, or a signal that reached another rank */
    }
    if (!quiet) {
        if (g_stop || timed_out) printf("[rank%d] stopped early at tick %ld (%s)\n", rank, w->tick, g_stop ? "signal" : lockstep ? "time limit / other rank" : "time limit");
        else printf("[rank%d] finished %ld ticks, %d rabbits %d foxes, %.0fs\n", rank, w->tick, w->pop[RABBIT], w->pop[FOX], wtime() - c.t0);
        fflush(stdout);
    }
    if (P.save_path[0]) {
        snprintf(path, sizeof path, "%s_rank%d.pop", P.save_path, rank);
        if (world_save(w, path)) fprintf(stderr, "[rank%d] saving %s FAILED (%s)\n", rank, path, strerror(errno));
        else if (!quiet) printf("[rank%d] saved population (%d creatures) to %s\n", rank, w->pop[RABBIT] + w->pop[FOX], path);
    }
    if (c.rec_on) rec_close(&c.rec);
    fclose(csv);
#ifdef USE_MPI
    MPI_Barrier(MPI_COMM_WORLD);                 /* so "wall" is the slowest rank, not just rank 0 */
    double secs = MPI_Wtime() - t0;
#else
    double secs = omp_get_wtime() - t0;
#endif
    double mine[6] = {(double)w->pop[0], (double)w->pop[1], (double)c.ext_r, (double)c.ext_f, (double)c.total_births, c.work / secs};
    double *all = NULL;
    if (!rank) all = malloc((size_t)size * 6 * sizeof(double));
#ifdef USE_MPI
    MPI_Gather(mine, 6, MPI_DOUBLE, all, 6, MPI_DOUBLE, 0, MPI_COMM_WORLD);
#else
    memcpy(all, mine, sizeof mine);
#endif
    if (want_profile) print_profile(w, rank, size, omp_get_max_threads());
    if (!rank) {
        printf("\n rank | rabbits | foxes | rabbit-extinct@ | fox-extinct@ | births | creature-updates/s\n");
        double tot = 0;
        for (int r = 0; r < size; r++) {
            double *m = all + 6 * r; tot += m[5];
            printf(" %4d | %7.0f | %5.0f | %15.0f | %12.0f | %6.0f | %.3g\n", r, m[0], m[1], m[2], m[3], m[4], m[5]);
        }
        printf("wall %.2fs   total %.3g creature-updates/s   (stats in %s/)\n", secs, tot, P.outdir);
        free(all);
    }
    free(c.sbuf); free(c.rbuf); world_destroy(w);
done:
#ifdef USE_MPI
    MPI_Finalize();
#endif
    return 0;
}