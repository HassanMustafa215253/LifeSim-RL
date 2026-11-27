/* Driver: one independent world per MPI rank (different seeds), OpenMP threads inside each world,
 * optional ring migration between ranks (island model), per-rank CSV stats, summary gather at the end.
 * Builds with or without MPI (-DUSE_MPI). */
#include "sim.h"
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
           "  --ticks N         simulation length (default 20000)\n"
           "  --seed N          base seed; rank r uses seed + r*1000003\n"
           "  --preset big      defaults for a 10-core / 16 GB machine (world 400, 8000 plants, cap 80000); 110 foxes\n"
           "  --brain rule|nn   rule = video-style rules, nn = recurrent neural-net brain (weights evolve)\n"
           "  --learn off|baldwin|lamarck   within-lifetime RL on the NN readout layer (needs --brain nn)\n"
           "  --lr F --explore F --elig-decay F     RL learning rate / exploration noise / eligibility decay\n"
           "  --p-kill F --refuges N --refuge-r F --refuge-safety F --near-miss F   predation difficulty / thicket refuges / RL near-miss penalty\n"
           "  --world F         world side length (default 240)\n"
           "  --rabbits N --foxes N --fox-release T   (T=0: foxes present from the start)\n"
           "  --plants N --lakes N --cap N\n"
           "  --migrate-every T --migrate-k K        (0 disables migration; needs >1 rank)\n"
           "  --stats-every T --snap-every T --out DIR\n"
           "  --threads N       OpenMP threads per rank (default: OMP_NUM_THREADS)\n"
           "  --save-pop PREFIX  save the population (genomes, neural weights, learned deltas) to PREFIX_rankN.pop at the end\n"
           "  --checkpoint-every T   also save every T ticks (needs --save-pop); Ctrl+C also saves\n"
           "  --load-pop FILE   resume from a population file (use %%d for the rank, or PREFIX to pick PREFIX_rankN.pop); --ticks is the TOTAL target tick\n"
           "  --time-limit S    stop cleanly after S wall seconds        --scan-cap N   crowding safeguard (0 = off, default 64)\n"
           "  --view            open the live viewer (build with: make view / make mpiview); rank 0 shows its world\n"
           "  --view-shot FILE [--view-shot-tick T] [--view-select N|auto]   run to tick T, save a PNG, exit\n"
           "  --quiet\n", a);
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
} Ctx;

/* advance one tick: world step, extinction bookkeeping, migration, stats row, optional snapshot */
static void run_tick(void *vp) {
    Ctx *c = (Ctx *)vp; World *w = c->w; const Params *P = c->P;
    char path[1100];
    c->work += w->pop[RABBIT] + w->pop[FOX];            /* real work: living creatures, not the slot high-water mark */
    world_step(w);
    if (w->pop[RABBIT] == 0 && c->ext_r < 0) c->ext_r = w->tick;
    if (P->init[FOX] > 0 && w->tick > P->fox_release && w->pop[FOX] == 0 && c->ext_f < 0) c->ext_f = w->tick;
#ifdef USE_MPI
    if (c->size > 1 && P->migrate_every > 0 && P->migrate_k > 0 && w->tick % P->migrate_every == 0) {
        world_pack_migrants(w, P->migrate_k, c->sbuf);
        MPI_Sendrecv(c->sbuf, c->mlen, MPI_FLOAT, (c->rank + 1) % c->size, 7, c->rbuf, c->mlen, MPI_FLOAT,
                     (c->rank + c->size - 1) % c->size, 7, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        world_unpack_migrants(w, c->rbuf);
    }
#endif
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
    if (P->snap_every > 0 && w->tick % P->snap_every == 0) {
        snprintf(path, sizeof path, "%s/snap_rank%d_t%ld.csv", P->outdir, c->rank, w->tick);
        world_snapshot(w, path);
    }
}

int main(int argc, char **argv) {
    int rank = 0, size = 1;
#ifdef USE_MPI
    int provided; MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif
    setvbuf(stdout, NULL, _IOLBF, 0);   /* under mpirun stdout is a pipe: without this, progress lines can stay buffered for ages */
    Params P = params_default(); int threads = 0, quiet = 0, want_view = 0, view_select = -1;
    const char *shot_path = NULL; long shot_tick = -1;
    for (int a = 1; a < argc; a++) {
        const char *k = argv[a]; const char *v = (a + 1 < argc) ? argv[a + 1] : NULL;
        if (!strcmp(k, "--quiet")) { quiet = 1; continue; }
        if (!strcmp(k, "--view")) { want_view = 1; continue; }
        if (!strcmp(k, "--help") || !strcmp(k, "-h")) { if (!rank) usage(argv[0]); goto done; }
        if (!v) { if (!rank) fprintf(stderr, "missing value for %s\n", k); goto done; }
        a++;
        if (!strcmp(k, "--ticks")) P.ticks = atoi(v);
        else if (!strcmp(k, "--seed")) P.seed = strtoull(v, NULL, 10);
        else if (!strcmp(k, "--brain")) P.brain = (!strcmp(v, "nn") || !strcmp(v, "mlp")) ? BRAIN_NN : BRAIN_RULE;
        else if (!strcmp(k, "--learn")) P.learn = !strcmp(v, "baldwin") ? LEARN_BALDWIN : (!strcmp(v, "lamarck") ? LEARN_LAMARCK : LEARN_OFF);
        else if (!strcmp(k, "--lr")) P.lr = (float)atof(v);
        else if (!strcmp(k, "--explore")) P.explore = (float)atof(v);
        else if (!strcmp(k, "--elig-decay")) P.elig_decay = (float)atof(v);
        else if (!strcmp(k, "--preset")) {
            if (!strcmp(v, "big")) { P.world = 400; P.n_plants = 8000; P.n_lakes = 24; P.init[RABBIT] = 1500; P.init[FOX] = 110; P.cap = 80000; }
            else { if (!rank) fprintf(stderr, "unknown preset %s\n", v); goto done; }
        }
        else if (!strcmp(k, "--p-kill")) P.p_kill = (float)atof(v);
        else if (!strcmp(k, "--refuges")) P.n_refuges = atoi(v);
        else if (!strcmp(k, "--refuge-r")) P.refuge_r = (float)atof(v);
        else if (!strcmp(k, "--refuge-safety")) P.refuge_safety = (float)atof(v);
        else if (!strcmp(k, "--near-miss")) P.near_miss = (float)atof(v);
        else if (!strcmp(k, "--world")) P.world = (float)atof(v);
        else if (!strcmp(k, "--rabbits")) P.init[RABBIT] = atoi(v);
        else if (!strcmp(k, "--foxes")) P.init[FOX] = atoi(v);
        else if (!strcmp(k, "--fox-release")) P.fox_release = atoi(v);
        else if (!strcmp(k, "--plants")) P.n_plants = atoi(v);
        else if (!strcmp(k, "--lakes")) P.n_lakes = atoi(v);
        else if (!strcmp(k, "--cap")) P.cap = atoi(v);
        else if (!strcmp(k, "--migrate-every")) P.migrate_every = atoi(v);
        else if (!strcmp(k, "--migrate-k")) P.migrate_k = atoi(v);
        else if (!strcmp(k, "--stats-every")) P.stats_every = atoi(v);
        else if (!strcmp(k, "--snap-every")) P.snap_every = atoi(v);
        else if (!strcmp(k, "--out")) snprintf(P.outdir, sizeof P.outdir, "%s", v);
        else if (!strcmp(k, "--threads")) threads = atoi(v);
        else if (!strcmp(k, "--save-pop")) snprintf(P.save_path, sizeof P.save_path, "%s", v);
        else if (!strcmp(k, "--load-pop")) snprintf(P.load_path, sizeof P.load_path, "%s", v);
        else if (!strcmp(k, "--checkpoint-every")) P.checkpoint_every = atoi(v);
        else if (!strcmp(k, "--time-limit")) P.time_limit = (float)atof(v);
        else if (!strcmp(k, "--scan-cap")) P.scan_cap = atoi(v);
        else if (!strcmp(k, "--view-shot")) { shot_path = v; want_view = 1; }
        else if (!strcmp(k, "--view-shot-tick")) shot_tick = atol(v);
        else if (!strcmp(k, "--view-select")) view_select = !strcmp(v, "auto") ? -2 : atoi(v);
        else { if (!rank) { fprintf(stderr, "unknown option %s\n", k); usage(argv[0]); } goto done; }
    }
    (void)shot_path; (void)shot_tick; (void)view_select;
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
    } else {
        world_init(w);
    }

    char path[1100]; snprintf(path, sizeof path, "%s/stats_rank%d.csv", P.outdir, rank);
    FILE *csv = fopen(path, resumed ? "a" : "w");
    if (!csv) { fprintf(stderr, "cannot open %s\n", path); goto done; }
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

    int viewing = 0;
    if (want_view && rank == 0) {
#ifdef USE_VIEW
        ViewOpts vo; memset(&vo, 0, sizeof vo);
        vo.total_ticks = P.ticks; vo.outdir = P.outdir; vo.shot_path = shot_path;
        vo.shot_tick = shot_tick >= 0 ? shot_tick : P.ticks; vo.select_slot = view_select; vo.rank = rank; vo.size = size;
        viewing = 1;
        view_run(w, &vo, run_tick, &c);
        if (size > 1 && w->tick < P.ticks) printf("[rank0] viewer closed; finishing the remaining ticks headless so other ranks can complete\n");
#else
        fprintf(stderr, "this binary was built without the viewer; use `make view` or `make mpiview`\n");
#endif
    }
    if (!want_view) { signal(SIGINT, on_stop); signal(SIGTERM, on_stop); }   /* Ctrl+C = stop cleanly, save, summarise */
    int timed_out = 0;
    if (!viewing || size > 1) {
        while (w->tick < P.ticks && !g_stop) {
            run_tick(&c);
            if (P.time_limit > 0 && wtime() - c.t0 > P.time_limit) { timed_out = 1; break; }
        }
    }
    if (!quiet) {
        if (g_stop || timed_out) printf("[rank%d] stopped early at tick %ld (%s)\n", rank, w->tick, g_stop ? "signal" : "time limit");
        else printf("[rank%d] finished %ld ticks, %d rabbits %d foxes, %.0fs\n", rank, w->tick, w->pop[RABBIT], w->pop[FOX], wtime() - c.t0);
        fflush(stdout);
    }
    if (P.save_path[0]) {
        snprintf(path, sizeof path, "%s_rank%d.pop", P.save_path, rank);
        if (world_save(w, path)) fprintf(stderr, "[rank%d] saving %s FAILED (%s)\n", rank, path, strerror(errno));
        else if (!quiet) printf("[rank%d] saved population (%d creatures) to %s\n", rank, w->pop[RABBIT] + w->pop[FOX], path);
    }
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
