/* Optional live viewer (raylib). Built only with -DUSE_VIEW; the headless build never links it. */
#ifndef VIEW_H
#define VIEW_H
#include "sim.h"
typedef struct {
    long  total_ticks;        /* run length; the viewer stops stepping here and stays open */
    int   width, height;      /* initial window size */
    const char *outdir;       /* where S-key screenshots go */
    const char *shot_path;    /* non-NULL: run to shot_tick, save a PNG, exit (for testing / figures) */
    long  shot_tick;
    int   select_slot;        /* creature to preselect (-1: none; with shot: first fox else first rabbit if -2) */
    int   rank, size;
} ViewOpts;
/* Runs the window loop. `step` advances the simulation by exactly one tick. Returns when the window closes. */
void view_run(World *w, const ViewOpts *o, void (*step)(void *), void *user);
#endif
