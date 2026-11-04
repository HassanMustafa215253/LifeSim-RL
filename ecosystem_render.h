#ifndef ECOSYSTEM_RENDER_H
#define ECOSYSTEM_RENDER_H

#include "raylib.h"
#include "ecosystem_types.h"

/* ============================================================================
 * ecosystem_render.h
 *
 * Everything that touches raylib lives here (and in ecosystem_render.c):
 * window setup, colors, layout, and all drawing. This is the only pair of
 * files that needs to know about pixels, fonts or the GL context -- the
 * simulation layer (ecosystem_sim.*) never includes raylib.h.
 *
 * World units map 1:1 to pixels here -- a species at world position
 * (x, y) is drawn at pixel (x, y). There's no per-cell size to multiply
 * by and no grid to draw; the world plane IS the drawing surface.
 *
 * THREADING: every function in this file touches the GL context and MUST
 * only ever be called from the OpenMP master thread (the thread that called
 * InitWindow() -- see ecosystem_main.c's `#pragma omp master` blocks).
 * ============================================================================
 */

#define SIDE_PANEL_W    330     /* side panel is drawn at its NATIVE pixel size (never scaled) */
#define LEGEND_H        44      /* strip under the map reserved for the legend */
#define TARGET_FPS      60

/* WINDOW SIZING: the world is 2400x1200 units, far bigger than a laptop
 * screen, so the world is drawn through a scale factor that is recomputed
 * every frame from the current window size (see compute_layout() in
 * ecosystem_render.c). Only the MAP is scaled. Text, the side panel and the
 * animal markers are drawn in real screen pixels, so they stay readable at
 * any window size. At start the window is sized to fit the monitor (minus
 * MONITOR_MARGIN_* for the taskbar / title bar) and it can be resized. */
#define MONITOR_MARGIN_W   60
#define MONITOR_MARGIN_H   130
#define WINDOW_MAX_W       1900
#define WINDOW_MAX_H       1050
#define WINDOW_MIN_W       900
#define WINDOW_MIN_H       560

/* Read every frame by the slider widget and by main()'s tick accumulator.
 * Only ever touched on the master thread, so no locking needed. */
extern int g_tick_delay_ms;

/* TURBO: when on, main() ignores the tick delay and runs ticks back to back
 * (drawing only ~60 times a second), so the CPU is what limits learning
 * speed instead of the slider. Toggled with the T key inside draw_frame().
 * g_ticks_per_sec is written by main() once a second, shown in the panel. */
extern int g_turbo;
extern int g_ticks_per_sec;

/* Summary of the last finished episode, written by main() at each episode
 * end and shown in the panel -- the quick "are they learning?" readout. */
extern int   g_last_episode, g_last_survivors, g_last_drinks, g_last_meals;
extern float g_last_avg_life;

void render_init(void);   /* InitWindow + SetTargetFPS */
void render_close(void);  /* CloseWindow */

void draw_frame(const Environment *env, Species species[], int count, int tick);

#endif /* ECOSYSTEM_RENDER_H */
