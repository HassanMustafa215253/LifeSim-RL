#include "view.h"
#include "raylib.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdarg.h>

#define PANEL_W 380
#define HIST_N  300
#define N_COLOR_MODES 6

static const int SPEEDS[] = {1, 2, 5, 10, 20, 50, 100, 200};
#define N_SPEEDS ((int)(sizeof SPEEDS / sizeof *SPEEDS))
static const char *COLOR_MODE_NAME[N_COLOR_MODES] = {"behaviour", "species / sex", "energy", "speed gene", "sense gene", "age"};
static const Color STC[N_STATE] = {
    {140,140,140,255}, {235,60,60,255}, {70,210,90,255}, {70,140,255,255},
    {235,90,205,255},  {250,220,60,255}, {80,225,235,255}, {255,140,230,255},
    {40,120,55,255},   {40,85,170,255},  {150,55,125,255}};
static const Color COL_RABBIT = {120,170,255,255}, COL_FOX = {255,140,40,255};

typedef struct {
    Camera2D cam; int paused, speed_idx, turbo, color_mode, show_plants, show_overlay, show_help, follow;
    int sel, sel_age;
    double tps_t; long tps_tick; double tps;
    float hr[HIST_N], hf[HIST_N], sr[HIST_N], sf[HIST_N]; int hn; long hint;
} V;

/* ---------- helpers ---------- */
static float clamp01(float v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }
static Color lerpc(Color a, Color b, float t) {
    t = clamp01(t);
    return (Color){(unsigned char)(a.r + (b.r - a.r) * t), (unsigned char)(a.g + (b.g - a.g) * t),
                   (unsigned char)(a.b + (b.b - a.b) * t), 255};
}
static void tri(Vector2 a, Vector2 b, Vector2 c, Color col) { DrawTriangle(a, b, c, col); DrawTriangle(a, c, b, col); }
static void txt(int x, int y, int sz, Color c, const char *fmt, ...) {
    char buf[256]; va_list ap; va_start(ap, fmt); vsnprintf(buf, sizeof buf, fmt, ap); va_end(ap);
    DrawText(buf, x, y, sz, c);
}

static Color creature_color(const World *w, int i, int mode) {
    int sp = w->species[i];
    const SpeciesParams *S = &w->P.sp[sp];
    const float *g = w->genome + (size_t)i * w->GL;
    switch (mode) {
    case 0: return STC[w->state[i]];
    case 1: if (sp == RABBIT) return w->sex[i] == MALE ? (Color){90,160,255,255} : (Color){255,160,205,255};
            return w->sex[i] == MALE ? (Color){225,80,30,255} : (Color){255,190,60,255};
    case 2: { float e = clamp01(w->energy[i] / S->max_energy);
              return e < 0.5f ? lerpc((Color){230,50,50,255}, (Color){240,220,60,255}, e * 2) : lerpc((Color){240,220,60,255}, (Color){60,220,90,255}, e * 2 - 1); }
    case 3: return lerpc((Color){60,90,255,255}, (Color){255,60,60,255}, (g[G_SPEED] - GENE_LO[G_SPEED]) / (GENE_HI[G_SPEED] - GENE_LO[G_SPEED]));
    case 4: return lerpc((Color){60,90,255,255}, (Color){255,60,60,255}, (g[G_SENSE] - GENE_LO[G_SENSE]) / (GENE_HI[G_SENSE] - GENE_LO[G_SENSE]));
    default: return lerpc((Color){240,240,240,255}, (Color){150,60,220,255}, (float)w->age[i] / (float)S->max_age);
    }
}

static void fit_camera(V *v) {
    float aw = (float)(GetScreenWidth() - PANEL_W), ah = (float)GetScreenHeight();
    v->cam.offset = (Vector2){aw / 2, ah / 2};
    v->cam.rotation = 0;
}
static void reset_camera(V *v, const World *w) {
    fit_camera(v);
    float aw = (float)(GetScreenWidth() - PANEL_W), ah = (float)GetScreenHeight();
    v->cam.target = (Vector2){w->P.world / 2, w->P.world / 2};
    v->cam.zoom = fminf(aw, ah) * 0.95f / w->P.world;
}

/* ---------- history charts (auto-compressing so the whole run stays visible) ---------- */
static void hist_add(V *v, const World *w) {
    double sr = 0, sf = 0; long nr = 0, nf = 0;
    for (int i = 0; i < w->n_slots; i++) {
        if (w->alive[i] != 1) continue;
        float sp = w->genome[(size_t)i * w->GL + G_SPEED];
        if (w->species[i] == RABBIT) { sr += sp; nr++; } else { sf += sp; nf++; }
    }
    if (v->hn == HIST_N) {
        for (int k = 0; k < HIST_N / 2; k++) {
            v->hr[k] = 0.5f * (v->hr[2 * k] + v->hr[2 * k + 1]); v->hf[k] = 0.5f * (v->hf[2 * k] + v->hf[2 * k + 1]);
            v->sr[k] = 0.5f * (v->sr[2 * k] + v->sr[2 * k + 1]); v->sf[k] = 0.5f * (v->sf[2 * k] + v->sf[2 * k + 1]);
        }
        v->hn = HIST_N / 2; v->hint *= 2;
    }
    v->hr[v->hn] = (float)w->pop[RABBIT]; v->hf[v->hn] = (float)w->pop[FOX];
    v->sr[v->hn] = nr ? (float)(sr / nr) : 0; v->sf[v->hn] = nf ? (float)(sf / nf) : 0;
    v->hn++;
}

static void chart(int x, int y, int W, int H, const char *title, const float *a, const float *b, int n,
                  Color ca, Color cb, const char *la, const char *lb) {
    DrawRectangle(x, y, W, H, (Color){22,25,32,255}); DrawRectangleLines(x, y, W, H, (Color){70,75,90,255});
    txt(x + 4, y + 2, 12, LIGHTGRAY, "%s", title);
    if (n < 2) return;
    float ma = 1e-9f, mb = 1e-9f;
    for (int k = 0; k < n; k++) { if (a[k] > ma) ma = a[k]; if (b[k] > mb) mb = b[k]; }
    const float *ser[2] = {a, b}; float mx[2] = {ma, mb}; Color cc[2] = {ca, cb};
    for (int s = 0; s < 2; s++)
        for (int k = 0; k < n - 1; k++) {
            float x0 = x + 3 + (W - 6) * (float)k / (float)(n - 1), x1 = x + 3 + (W - 6) * (float)(k + 1) / (float)(n - 1);
            float y0 = y + H - 3 - (H - 34) * ser[s][k] / mx[s], y1 = y + H - 3 - (H - 34) * ser[s][k + 1] / mx[s];
            DrawLineV((Vector2){x0, y0}, (Vector2){x1, y1}, cc[s]);
        }
    txt(x + 84, y + 2, 12, ca, "%s %.4g  (max %.4g)", la, a[n - 1], ma);
    txt(x + 84, y + 14, 12, cb, "%s %.4g  (max %.4g)", lb, b[n - 1], mb);
}

/* ---------- drawing ---------- */
static void draw_beam(Vector2 c, float r, float a0, float a1, Color col) {
    const int seg = 4;
    for (int s = 0; s < seg; s++) {
        float t0 = a0 + (a1 - a0) * s / seg, t1 = a0 + (a1 - a0) * (s + 1) / seg;
        tri(c, (Vector2){c.x + cosf(t0) * r, c.y + sinf(t0) * r}, (Vector2){c.x + cosf(t1) * r, c.y + sinf(t1) * r}, col);
    }
}

static void draw_selected(V *v, const World *w) {
    int i = v->sel; Vector2 c = {w->x[i], w->y[i]};
    const float *g = w->genome + (size_t)i * w->GL; float sense = g[G_SENSE];
    float th = 1.2f / v->cam.zoom;
    DrawRing(c, sense - th, sense, 0, 360, 72, (Color){255,255,255,120});
    DrawRing(c, 1.6f, 1.6f + th * 1.5f, 0, 360, 24, WHITE);
    if (!v->show_overlay) return;
    Percept P; perceive(w, i, &P);
    if (w->P.brain == BRAIN_NN) {                       /* the 5 vision beams, shaded by what they see */
        const Color chc[NN_CH] = {{60,220,90,255}, {240,60,60,255}, {240,90,210,255}, {70,140,255,255}};
        for (int r = 0; r < NN_RAYS; r++) {
            float best = 0; int bc = -1;
            for (int ch = 0; ch < NN_CH; ch++) if (P.ray[r * NN_CH + ch] > best) { best = P.ray[r * NN_CH + ch]; bc = ch; }
            float ang = w->heading[i] + (r - NN_RAYS / 2) * NN_RAY_SPACING, hw = NN_RAY_SPACING / 2;
            Color col = bc >= 0 ? chc[bc] : (Color){200,200,200,255};
            col.a = bc >= 0 ? (unsigned char)(40 + 120 * best) : 26;
            draw_beam(c, sense, ang - hw, ang + hw, col);
        }
    }
    float lt = 1.0f / v->cam.zoom;
    if (P.has_food)  DrawLineEx(c, (Vector2){c.x + P.food_dx, c.y + P.food_dy}, lt, (Color){60,230,90,255});
    if (P.has_thr)   DrawLineEx(c, (Vector2){c.x + P.thr_dx,  c.y + P.thr_dy},  lt, (Color){250,60,60,255});
    if (P.has_mate)  DrawLineEx(c, (Vector2){c.x + P.mate_dx, c.y + P.mate_dy}, lt, (Color){250,100,220,255});
    if (P.has_water) DrawLineEx(c, (Vector2){c.x + P.w_dx,    c.y + P.w_dy},    lt, (Color){90,160,255,255});
}

static void draw_world(V *v, const World *w) {
    const Params *P = &w->P;
    DrawRectangle(0, 0, (int)P->world, (int)P->world, (Color){16,22,17,255});
    for (int l = 0; l < P->n_lakes; l++) {
        DrawCircleV((Vector2){w->lx[l], w->ly[l]}, P->lake_r, (Color){28,64,128,255});
        DrawRing((Vector2){w->lx[l], w->ly[l]}, P->lake_r - 0.5f, P->lake_r, 0, 360, 48, (Color){60,110,190,255});
    }
    if (v->show_plants) {
        float s = 0.9f;
        for (int p = 0; p < P->n_plants; p++) {
            if (w->p_alive[p]) DrawRectangleV((Vector2){w->px[p] - s / 2, w->py[p] - s / 2}, (Vector2){s, s}, (Color){70,190,80,255});
            else if (v->show_plants == 2) DrawRectangleV((Vector2){w->px[p] - s / 2, w->py[p] - s / 2}, (Vector2){s, s}, (Color){28,48,32,255});
        }
    }
    Vector2 tl = GetScreenToWorld2D((Vector2){0, 0}, v->cam);
    Vector2 br = GetScreenToWorld2D((Vector2){(float)(GetScreenWidth() - PANEL_W), (float)GetScreenHeight()}, v->cam);
    int heads = v->cam.zoom >= 3.0f;
    for (int i = 0; i < w->n_slots; i++) {
        if (w->alive[i] != 1) continue;
        float x = w->x[i], y = w->y[i];
        if (x < tl.x - 3 || x > br.x + 3 || y < tl.y - 3 || y > br.y + 3) continue;
        Color col = creature_color(w, i, v->color_mode);
        if (w->species[i] == FOX) {                     /* foxes: triangles pointing along their heading */
            float h = w->heading[i], cx = cosf(h), sy = sinf(h);
            tri((Vector2){x + cx * 2.0f, y + sy * 2.0f}, (Vector2){x - cx * 1.1f - sy * 1.0f, y - sy * 1.1f + cx * 1.0f},
                (Vector2){x - cx * 1.1f + sy * 1.0f, y - sy * 1.1f - cx * 1.0f}, col);
        } else {                                        /* rabbits: discs (+ heading tick when zoomed in) */
            DrawCircleV((Vector2){x, y}, 0.85f, col);
            if (heads) DrawLineV((Vector2){x, y}, (Vector2){x + cosf(w->heading[i]) * 1.7f, y + sinf(w->heading[i]) * 1.7f}, col);
        }
        if (w->preg[i] >= 0) DrawRing((Vector2){x, y}, 1.25f, 1.55f, 0, 360, 14, (Color){255,255,255,200});
    }
    DrawRectangleLinesEx((Rectangle){0, 0, P->world, P->world}, 0.6f, (Color){110,110,120,255});
    if (v->sel >= 0) draw_selected(v, w);
}

static void draw_panel(V *v, const World *w, const ViewOpts *o, long total) {
    int sw = GetScreenWidth(), sh = GetScreenHeight(), x0 = sw - PANEL_W, y = 8, X = x0 + 10;
    DrawRectangle(x0, 0, PANEL_W, sh, (Color){14,16,22,255}); DrawLine(x0, 0, x0, sh, (Color){60,64,80,255});

    int cnt[N_SPECIES][N_STATE]; memset(cnt, 0, sizeof cnt);
    double mean[N_SPECIES][N_GENES], en[N_SPECIES]; long n[N_SPECIES] = {0, 0}; memset(mean, 0, sizeof mean); memset(en, 0, sizeof en);
    int preg = 0;
    for (int i = 0; i < w->n_slots; i++) {
        if (w->alive[i] != 1) continue;
        int sp = w->species[i]; n[sp]++; cnt[sp][w->state[i]]++; en[sp] += w->energy[i];
        if (w->preg[i] >= 0) preg++;
        for (int g = 0; g < N_GENES; g++) mean[sp][g] += w->genome[(size_t)i * w->GL + g];
    }
    int plants = 0; for (int p = 0; p < w->P.n_plants; p++) plants += w->p_alive[p];
    for (int s = 0; s < N_SPECIES; s++) if (n[s]) { en[s] /= n[s]; for (int g = 0; g < N_GENES; g++) mean[s][g] /= n[s]; }

    txt(X, y, 18, WHITE, "tick %ld / %ld", w->tick, total); y += 22;
    const char *mode = v->turbo ? "TURBO" : "";
    txt(X, y, 14, w->tick >= total ? ORANGE : (v->paused ? YELLOW : GREEN), "%s   %.0f ticks/s   x%d %s",
        w->tick >= total ? "FINISHED" : (v->paused ? "PAUSED" : "running"), v->tps, SPEEDS[v->speed_idx], mode); y += 18;
    txt(X, y, 12, GRAY, "brain: %s%s   world %.0f   rank %d/%d", w->P.brain == BRAIN_NN ? "nn" : "rule",
        w->P.brain == BRAIN_NN && w->P.learn ? (w->P.learn == LEARN_LAMARCK ? "+lamarck" : "+baldwin") : "", w->P.world, o->rank, o->size); y += 18;
    txt(X, y, 15, COL_RABBIT, "rabbits %ld", n[RABBIT]); txt(X + 120, y, 15, COL_FOX, "foxes %ld", n[FOX]);
    txt(X + 220, y, 15, (Color){90,200,100,255}, "plants %d", plants); y += 18;
    txt(X, y, 12, GRAY, "pregnant %d    births %ld/%ld", preg, w->births[RABBIT], w->births[FOX]); y += 20;

    txt(X, y, 13, WHITE, "behaviour right now"); txt(X + 190, y, 13, GRAY, "rabbits"); txt(X + 260, y, 13, GRAY, "foxes"); y += 16;
    for (int s = 0; s < N_STATE; s++) {
        DrawRectangle(X, y + 2, 10, 10, STC[s]);
        txt(X + 16, y, 13, LIGHTGRAY, "%s", STATE_NAME[s]);
        txt(X + 190, y, 13, COL_RABBIT, "%d", cnt[RABBIT][s]); txt(X + 260, y, 13, COL_FOX, "%d", cnt[FOX][s]); y += 15;
    }
    y += 4;
    {
        const int cx[7] = {0, 84, 130, 176, 226, 266, 308};
        const char *hd[6] = {"speed", "sense", "urge", "gest", "desir", "energy"};
        txt(X, y, 13, WHITE, "mean genes");
        for (int k = 0; k < 6; k++) txt(X + cx[k + 1], y, 12, GRAY, "%s", hd[k]);
        y += 15;
        for (int s = 0; s < N_SPECIES; s++) {
            txt(X, y, 12, s ? COL_FOX : COL_RABBIT, "%s", s ? "foxes" : "rabbits");
            double val[6] = {mean[s][G_SPEED], mean[s][G_SENSE], mean[s][G_URGE], mean[s][G_GEST], mean[s][G_DESIR], en[s]};
            const char *fm[6] = {"%.2f", "%.1f", "%.4f", "%.0f", "%.2f", "%.1f"};
            for (int k = 0; k < 6; k++) { char b[32]; snprintf(b, sizeof b, fm[k], val[k]); txt(X + cx[k + 1], y, 12, LIGHTGRAY, "%s", b); }
            y += 14;
        }
    }
    y += 6;
    chart(X, y, PANEL_W - 20, 70, "population", v->hr, v->hf, v->hn, COL_RABBIT, COL_FOX, "rabbits", "foxes"); y += 76;
    chart(X, y, PANEL_W - 20, 70, "speed gene", v->sr, v->sf, v->hn, COL_RABBIT, COL_FOX, "rabbit", "fox"); y += 80;

    if (v->sel >= 0) {
        int i = v->sel; const SpeciesParams *S = &w->P.sp[w->species[i]]; const float *g = w->genome + (size_t)i * w->GL;
        DrawRectangle(X - 4, y - 2, PANEL_W - 12, 128, (Color){24,28,38,255});
        txt(X, y, 14, WHITE, "#%d  %s  %s", i, w->species[i] ? "FOX" : "RABBIT", w->sex[i] ? "female" : "male"); y += 17;
        txt(X, y, 13, STC[w->state[i]], "doing: %s", STATE_NAME[w->state[i]]); y += 15;
        txt(X, y, 12, LIGHTGRAY, "age %d/%d   energy %.1f/%.0f   water %.2f", w->age[i], S->max_age, w->energy[i], S->max_energy, w->water[i]); y += 14;
        txt(X, y, 12, LIGHTGRAY, "urge %.2f   %s", w->urge[i], w->preg[i] >= 0 ? TextFormat("pregnant, %.0f ticks left", w->preg[i]) : "not pregnant"); y += 14;
        txt(X, y, 12, LIGHTGRAY, "genes: speed %.2f sense %.1f urge %.4f", g[G_SPEED], g[G_SENSE], g[G_URGE]); y += 14;
        txt(X, y, 12, LIGHTGRAY, "       gest %.0f desir %.2f   reward %.2f", g[G_GEST], g[G_DESIR], w->reward[i]); y += 14;
        Percept P; perceive(w, i, &P);
        txt(X, y, 12, LIGHTGRAY, "sees  food %s  threat %s", P.has_food ? TextFormat("%.1f", P.food_d) : "-", P.has_thr ? TextFormat("%.1f", P.thr_d) : "-"); y += 14;
        txt(X, y, 12, LIGHTGRAY, "      mate %s  water %s", P.has_mate ? TextFormat("%.1f", P.mate_d) : "-", P.has_water ? TextFormat("%.1f", P.w_d) : "-"); y += 18;
    } else {
        txt(X, y, 12, GRAY, "click a creature to inspect it"); y += 18;
    }
    txt(X, sh - 20, 12, GRAY, "color: %s    H = help", COLOR_MODE_NAME[v->color_mode]);
}

static void draw_help(void) {
    const char *L[] = {
        "SPACE pause/resume        N or RIGHT  single tick (paused)",
        "UP/DOWN  speed x1..x200   T  turbo (as fast as possible)",
        "C  cycle colour mode      P  plants: off / alive / alive+dead",
        "O  selected overlay       F  follow selected",
        "wheel zoom   right-drag pan   R reset view",
        "left-click  select creature (ESC deselects)",
        "S  screenshot to output folder    Q  quit viewer", "",
        "behaviour colours: red fleeing, yellow eating, cyan drinking, pink mating,",
        "bright green/blue/pink = heading to a visible food/water/mate,",
        "dark green/blue/pink = hungry/thirsty/ready but nothing in sight (searching),",
        "gray = no strong drive",
        "circles = rabbits, triangles = foxes, white ring = pregnant"};
    int w = 560, h = 22 + 18 * (int)(sizeof L / sizeof *L), x = 20, y = 20;
    DrawRectangle(x, y, w, h, (Color){10,12,18,235}); DrawRectangleLines(x, y, w, h, (Color){90,95,120,255});
    for (size_t k = 0; k < sizeof L / sizeof *L; k++) DrawText(L[k], x + 10, y + 10 + 18 * (int)k, 14, RAYWHITE);
}

static int pick(const World *w, Vector2 wp, float radius) {
    int best = -1; float bd = radius * radius;
    for (int i = 0; i < w->n_slots; i++) {
        if (w->alive[i] != 1) continue;
        float dx = w->x[i] - wp.x, dy = w->y[i] - wp.y, d2 = dx * dx + dy * dy;
        if (d2 < bd) { bd = d2; best = i; }
    }
    return best;
}

static void save_shot(const char *path) {
    Image img = LoadImageFromScreen(); ExportImage(img, path); UnloadImage(img);
}

void view_run(World *w, const ViewOpts *o, void (*step)(void *), void *user) {
    SetTraceLogLevel(LOG_WARNING);
    SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_MSAA_4X_HINT);
    InitWindow(o->width > 0 ? o->width : 1280, o->height > 0 ? o->height : 820, "ecosim");
    SetExitKey(KEY_NULL); SetTargetFPS(60);
    V v; memset(&v, 0, sizeof v);
    v.speed_idx = 3; v.show_plants = 2; v.show_overlay = 1; v.sel = -1; v.hint = 10; v.cam.zoom = 1;
    reset_camera(&v, w);
    v.tps_t = GetTime(); v.tps_tick = w->tick;
    hist_add(&v, w);

    int shot_mode = (o->shot_path != NULL);
    if (shot_mode) {                                    /* run headless-fast to the requested tick */
        while (w->tick < o->shot_tick && w->tick < o->total_ticks) { step(user); if (w->tick % v.hint == 0) hist_add(&v, w); }
    }
    if (o->select_slot >= 0 && o->select_slot < w->n_slots && w->alive[o->select_slot] == 1) v.sel = o->select_slot;
    else if (o->select_slot == -2) {                    /* auto: a fox if any, else a creature that can see something */
        for (int i = 0; i < w->n_slots && v.sel < 0; i++) if (w->alive[i] == 1 && w->species[i] == FOX) v.sel = i;
        for (int i = 0; i < w->n_slots && v.sel < 0; i++) {
            if (w->alive[i] != 1) continue;
            Percept P; perceive(w, i, &P);
            if (P.has_food || P.has_thr || P.has_mate) v.sel = i;
        }
        for (int i = 0; i < w->n_slots && v.sel < 0; i++) if (w->alive[i] == 1) v.sel = i;
    }
    if (v.sel >= 0) { v.sel_age = w->age[v.sel]; if (shot_mode) { v.cam.target = (Vector2){w->x[v.sel], w->y[v.sel]}; v.cam.zoom *= 3.0f; } }
    int shot_frames = 0;

    while (!WindowShouldClose()) {
        if (IsWindowResized()) fit_camera(&v);
        /* ---- input ---- */
        if (IsKeyPressed(KEY_Q)) break;
        if (IsKeyPressed(KEY_ESCAPE)) { v.sel = -1; v.follow = 0; }
        if (IsKeyPressed(KEY_SPACE)) v.paused = !v.paused;
        if (IsKeyPressed(KEY_UP) || IsKeyPressed(KEY_EQUAL) || IsKeyPressed(KEY_KP_ADD)) { if (v.speed_idx < N_SPEEDS - 1) v.speed_idx++; v.turbo = 0; }
        if (IsKeyPressed(KEY_DOWN) || IsKeyPressed(KEY_MINUS) || IsKeyPressed(KEY_KP_SUBTRACT)) { if (v.speed_idx > 0) v.speed_idx--; v.turbo = 0; }
        if (IsKeyPressed(KEY_T)) v.turbo = !v.turbo;
        if (IsKeyPressed(KEY_C)) v.color_mode = (v.color_mode + 1) % N_COLOR_MODES;
        if (IsKeyPressed(KEY_P)) v.show_plants = (v.show_plants + 1) % 3;
        if (IsKeyPressed(KEY_O)) v.show_overlay = !v.show_overlay;
        if (IsKeyPressed(KEY_H)) v.show_help = !v.show_help;
        if (IsKeyPressed(KEY_F)) v.follow = !v.follow;
        if (IsKeyPressed(KEY_R)) { reset_camera(&v, w); v.follow = 0; }
        if (IsKeyPressed(KEY_S)) { char pth[512]; snprintf(pth, sizeof pth, "%s/screenshot_t%ld.png", o->outdir, w->tick); save_shot(pth); }
        Vector2 mp = GetMousePosition();
        int in_world = mp.x < GetScreenWidth() - PANEL_W;
        float wheel = GetMouseWheelMove();
        if (wheel != 0 && in_world) {
            Vector2 mw = GetScreenToWorld2D(mp, v.cam);
            v.cam.zoom = fminf(80.0f, fmaxf(0.4f, v.cam.zoom * powf(1.15f, wheel)));
            v.cam.offset = mp; v.cam.target = mw;
        }
        if ((IsMouseButtonDown(MOUSE_BUTTON_RIGHT) || IsMouseButtonDown(MOUSE_BUTTON_MIDDLE)) && in_world) {
            Vector2 d = GetMouseDelta(); v.cam.target.x -= d.x / v.cam.zoom; v.cam.target.y -= d.y / v.cam.zoom; v.follow = 0;
        }
        if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT) && in_world) {
            int s = pick(w, GetScreenToWorld2D(mp, v.cam), fmaxf(2.0f, 12.0f / v.cam.zoom));
            v.sel = s; if (s >= 0) v.sel_age = w->age[s];
        }

        /* ---- advance the simulation ---- */
        if (!shot_mode) {
            long target = 0;
            if (!v.paused) target = v.turbo ? (1LL << 40) : SPEEDS[v.speed_idx];
            else if (IsKeyPressed(KEY_N) || IsKeyPressed(KEY_RIGHT)) target = 1;
            double t0 = GetTime(), budget = v.turbo ? 0.030 : 0.034;
            for (long k = 0; k < target && w->tick < o->total_ticks; k++) {
                step(user); if (w->tick % v.hint == 0) hist_add(&v, w);
                if ((k & 3) == 3 && GetTime() - t0 > budget) break;
            }
            double now = GetTime();
            if (now - v.tps_t >= 0.5) { v.tps = (double)(w->tick - v.tps_tick) / (now - v.tps_t); v.tps_t = now; v.tps_tick = w->tick; }
        }
        if (v.sel >= 0 && (w->alive[v.sel] != 1 || w->age[v.sel] < v.sel_age)) { v.sel = -1; v.follow = 0; }
        if (v.sel >= 0) { v.sel_age = w->age[v.sel]; if (v.follow) v.cam.target = (Vector2){w->x[v.sel], w->y[v.sel]}; }

        /* ---- draw ---- */
        BeginDrawing();
        ClearBackground((Color){8,9,12,255});
        BeginScissorMode(0, 0, GetScreenWidth() - PANEL_W, GetScreenHeight());
        BeginMode2D(v.cam); draw_world(&v, w); EndMode2D();
        EndScissorMode();
        draw_panel(&v, w, o, o->total_ticks);
        if (v.show_help) draw_help();
        EndDrawing();

        if (shot_mode && ++shot_frames >= 3) { save_shot(o->shot_path); break; }
    }
    CloseWindow();
}
