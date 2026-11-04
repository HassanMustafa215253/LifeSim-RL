/* ============================================================================
 * ecosystem_headless.c -- train or evaluate with NO window (no raylib needed)
 *
 * Runs exactly the per-tick pipeline the GUI runs, one animal after another
 * on a single thread, as fast as the CPU allows. Use it to train for
 * thousands of episodes, then open the GUI: it loads rl_weights.dat.
 *
 * Build (same sources as the GUI, minus main/render):
 *   gcc -O2 -fopenmp ecosystem_headless.c ecosystem_sim.c genann.c -o ecosystem_headless -lm
 *
 * Train (saves rl_weights.dat every 25 episodes and at the end):
 *   ./ecosystem_headless --episodes 500
 *
 * Did they learn? Compare a frozen, greedy network with pure random moves,
 * over the same number of episodes (evaluation never trains or saves):
 *   ./ecosystem_headless --eval --episodes 100          # trained network
 *   ./ecosystem_headless --eval --epsilon 1 --episodes 100   # random baseline
 * Learning shows up as more drinks, more meals and longer predator life.
 * (avg life alone can stay flat: predators live by eating prey.)
 *
 * Options: --episodes N (default 200)   --seed S   --report N (print every N)
 *          --epsilon X (force exploration rate)   --eval (frozen network)
 * Writes headless_stats.csv (same columns as the GUI's episode_stats.csv).
 * ============================================================================
 */

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ecosystem_types.h"
#include "ecosystem_sim.h"

static Environment g_env;
static Species     g_species[NUM_SPECIES];
static volatile sig_atomic_t g_interrupted = 0;
static int g_n_prey = 1, g_n_pred = 1;
static void on_sigint(int sig) { (void)sig; g_interrupted = 1; }

int main(int argc, char **argv) {
    int episodes = 200, report = 20, eval = 0, have_eps = 0;
    float eps = 0.0f;
    unsigned int seed = 12345u;

    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i], "--episodes") && i + 1 < argc) episodes = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed")     && i + 1 < argc) seed = (unsigned)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--report")   && i + 1 < argc) report = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--epsilon")  && i + 1 < argc) { eps = (float)atof(argv[++i]); have_eps = 1; }
        else if (!strcmp(argv[i], "--eval")) eval = 1;
        else { fprintf(stderr, "unknown option %s (see the comment at the top of this file)\n", argv[i]); return 1; }
    }
    if (report < 1) report = 1;
    signal(SIGINT, on_sigint);

    /* the first species_init_all builds/loads the networks, so set the
     * evaluation switches after it; epsilon is applied again each episode */
    environment_init(&g_env, &seed);
    species_init_all(g_species, NUM_SPECIES, &g_env, seed);
    if (eval) { rl_set_learning(0); if (!have_eps) { eps = 0.0f; have_eps = 1; } }
    if (have_eps) rl_set_epsilon(eps);

    FILE *csv = fopen("headless_stats.csv", "w");
    if (csv) fprintf(csv, "episode,epsilon,ticks,avg_life,prey_life,predator_life,survivors,drinks,meals,avg_reward\n");

    double blk_life = 0, blk_prey = 0, blk_pred = 0, blk_rew = 0;
    long   blk_drinks = 0, blk_meals = 0, blk_surv = 0;
    long   blk_prey_drinks = 0, blk_prey_dead = 0, blk_prey_eaten = 0, blk_pred_meals = 0;
    int    blk_n = 0;

    int ep;
    for (ep = 1; ep <= episodes && !g_interrupted; ep++) {
        if (ep > 1) {
            seed = seed * 2654435761u + 1u;
            environment_init(&g_env, &seed);
            species_init_all(g_species, NUM_SPECIES, &g_env, seed);
            if (eval) rl_set_learning(0);
            if (have_eps) rl_set_epsilon(eps);
        }

        int ticks = 0;
        for (; ticks < MAX_EPISODE_TICKS; ticks++) {
            world_snapshot_capture(g_species, NUM_SPECIES, &g_env);
            for (int i = 0; i < NUM_SPECIES; i++) {
                Species *s = &g_species[i];
                if (!s->alive) continue;
                Observation obs; Action act;
                species_decide_action(s, &g_env, NUM_SPECIES, &obs, &act);
                StatSnapshot before = species_snapshot(s);
                int drank  = species_try_drink(s, &g_env);
                int grazed = species_try_graze(s, &g_env);
                int ate    = species_try_eat(s, g_species, NUM_SPECIES);
                species_apply_tick_stats(s);
                if (drank) s->drinks++;
                if (ate || grazed) s->meals++;
                float r = species_compute_reward(&before, s, ate || grazed, drank);
                s->episode_reward += r;
                species_rl_feedback(s, r);
                species_advance(s, &g_env, TICK_SIM_SECONDS);   /* one full tick of movement */
            }
            species_rl_flush_deaths(g_species, NUM_SPECIES);    /* -10 for anyone eaten this tick */
            environment_regrow_patches(&g_env);

            int alive = 0;
            for (int i = 0; i < NUM_SPECIES; i++) alive += g_species[i].alive;
            if (!alive) { ticks++; break; }
        }

        double life = 0, prey = 0, pred = 0, rew = 0;
        int n_prey = 0, n_pred = 0, surv = 0, drinks = 0, meals = 0, prey_drinks = 0, prey_dead = 0, prey_eaten = 0, pred_meals = 0;
        for (int i = 0; i < NUM_SPECIES; i++) {
            const Species *s = &g_species[i];
            life += s->age; rew += s->episode_reward; surv += s->alive;
            drinks += s->drinks; meals += s->meals;
            if (s->trophic_level >= 3) { pred += s->age; n_pred++; pred_meals += s->meals; }
            else { prey += s->age; n_prey++; prey_drinks += s->drinks; if (!s->alive) { prey_dead++; prey_eaten += s->eaten; } }
        }
        life /= NUM_SPECIES; rew /= NUM_SPECIES;
        prey = n_prey ? prey / n_prey : 0.0; pred = n_pred ? pred / n_pred : 0.0;
        if (csv) { fprintf(csv, "%d,%.3f,%d,%.2f,%.2f,%.2f,%d,%d,%d,%.3f\n", ep, rl_get_epsilon(), ticks, life, prey, pred, surv, drinks, meals, rew); fflush(csv); }

        blk_life += life; blk_prey += prey; blk_pred += pred; blk_rew += rew;
        blk_drinks += drinks; blk_meals += meals; blk_surv += surv; blk_n++;
        blk_prey_drinks += prey_drinks; blk_prey_dead += prey_dead; blk_prey_eaten += prey_eaten; blk_pred_meals += pred_meals;
        g_n_prey = n_prey; g_n_pred = n_pred;
        if (ep % report == 0) {
            printf("ep %5d eps=%.2f | PREY life %.1f, drinks/prey %.2f, eaten %.0f%% of prey deaths | PREDATORS life %.1f, meals/predator %.2f | survivors/ep %.1f | avg reward %.2f\n",
                   ep, rl_get_epsilon(), blk_prey / blk_n,
                   (double)blk_prey_drinks / blk_n / g_n_prey,
                   100.0 * blk_prey_eaten / (blk_prey_dead ? blk_prey_dead : 1),
                   blk_pred / blk_n, (double)blk_pred_meals / blk_n / g_n_pred,
                   (double)blk_surv / blk_n, blk_rew / blk_n);
            fflush(stdout);
            blk_life = blk_prey = blk_pred = blk_rew = 0; blk_drinks = blk_meals = blk_surv = 0; blk_n = 0;
            blk_prey_drinks = blk_prey_dead = blk_prey_eaten = blk_pred_meals = 0;
        }

        if (!eval) {
            rl_end_episode();
            if (ep % 25 == 0) rl_save_weights();
        }
    }

    if (csv) fclose(csv);
    if (eval) printf("(evaluation: network was frozen, nothing saved)\n");
    else      printf("saved %s\n", RL_WEIGHTS_FILE);
    species_rl_shutdown_and_save();   /* saves unless evaluating */
    return 0;
}
