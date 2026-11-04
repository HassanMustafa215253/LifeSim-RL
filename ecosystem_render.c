/* ============================================================================
 * ecosystem_render.c
 *
 * All raylib calls live in this one file. It reads the Environment and
 * Species structs the simulation layer maintains, but never modifies
 * simulation state (with the sole exception of the speed slider, which
 * writes g_tick_delay_ms -- a UI setting, not simulation data).
 *
 * LAYOUT: the window is split into the MAP (left) and a fixed-width SIDE
 * PANEL (right). Only the map is scaled: world units -> pixels through
 * `g_layout.scale`, recomputed every frame so the window can be resized.
 * Text, bars, the slider and the animal markers are drawn directly in
 * screen pixels so they never shrink with the map. Everything draws
 * straight to the window (no off-screen texture), so the mouse position
 * needs no conversion either.
 * ============================================================================
 */

#include <math.h>
#include "ecosystem_render.h"
#include "ecosystem_sim.h"   /* clampf, g_log/g_log_count for the event panel */

int g_tick_delay_ms = DEFAULT_TICK_DELAY_MS;
int g_turbo         = 0;
int g_ticks_per_sec = 0;
int   g_last_episode = 0, g_last_survivors = 0, g_last_drinks = 0, g_last_meals = 0;
float g_last_avg_life = 0.0f;

typedef struct {
    float scale;        /* screen pixels per world unit */
    float ox, oy;       /* screen position of world (0,0) */
    int   panel_x;      /* left edge of the side panel */
    int   screen_w, screen_h;
} Layout;

static Layout g_layout;

static void compute_layout(void) {
    Layout *L = &g_layout;
    L->screen_w = GetScreenWidth();
    L->screen_h = GetScreenHeight();
    L->panel_x  = L->screen_w - SIDE_PANEL_W;

    float view_w = (float)L->panel_x;
    float view_h = (float)(L->screen_h - LEGEND_H);
    float sw = view_w / WORLD_W, sh = view_h / WORLD_H;
    L->scale = sw < sh ? sw : sh;
    if (L->scale < 0.05f) L->scale = 0.05f;
    L->ox = (view_w - WORLD_W * L->scale) * 0.5f;
    L->oy = 0.0f;
}

static float sx(float wx) { return g_layout.ox + wx * g_layout.scale; }
static float sy(float wy) { return g_layout.oy + wy * g_layout.scale; }
static float sl(float wl) { return wl * g_layout.scale; }

void render_init(void) {
    SetConfigFlags(FLAG_WINDOW_RESIZABLE);
    InitWindow(1280, 720, "Ecosystem Simulation (OpenMP)");
    SetWindowMinSize(WINDOW_MIN_W, WINDOW_MIN_H);

    /* Fit the window to the monitor we actually opened on. */
    int mon = GetCurrentMonitor();
    int mw = GetMonitorWidth(mon), mh = GetMonitorHeight(mon);
    if (mw <= 0 || mh <= 0) { mw = 1366; mh = 768; }   /* unknown: assume a small laptop */

    int w = mw - MONITOR_MARGIN_W;
    int h = mh - MONITOR_MARGIN_H;
    if (w > WINDOW_MAX_W) w = WINDOW_MAX_W;
    if (h > WINDOW_MAX_H) h = WINDOW_MAX_H;
    if (w < WINDOW_MIN_W) w = WINDOW_MIN_W;
    if (h < WINDOW_MIN_H) h = WINDOW_MIN_H;

    SetWindowSize(w, h);
    SetWindowPosition((mw - w) / 2, (mh - h) / 3);
    SetTargetFPS(TARGET_FPS);
}

void render_close(void) {
    CloseWindow();
}

static Color trophic_color(int level) {
    switch (level) {
        case 1:  return (Color){ 40, 200, 80, 255 };   /* plants: green */
        case 2:  return (Color){ 250, 190, 50, 255 };  /* herbivores: yellow/orange */
        default: return (Color){ 220, 50, 50, 255 };   /* predators: red */
    }
}

static void draw_bar(int x, int y, int w, int h, int value, int max, Color fg) {
    DrawRectangle(x, y, w, h, (Color){ 60, 60, 60, 255 });
    int filled = (int)((float)value / (float)max * w);
    DrawRectangle(x, y, filled, h, fg);
    DrawRectangleLines(x, y, w, h, BLACK);
}

/* Click anywhere on the track/knob to grab, then drag freely. `dragging`
 * persists across calls so the drag continues if the mouse strays off the
 * track while held. Drawn in screen pixels, so the mouse is used as-is. */
static void draw_speed_slider(int x, int y, int w) {
    static int dragging = 0;

    Vector2 mouse       = GetMousePosition();
    int     slider_y    = y + 24;
    int     knob_radius = 10;
    int     track_left  = x + knob_radius;
    int     track_right = x + w - knob_radius;

    Rectangle grab_zone = { (float)x, (float)(slider_y - 14), (float)w, 28.0f };

    if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT) && CheckCollisionPointRec(mouse, grab_zone)) {
        dragging = 1;
    }
    if (IsMouseButtonReleased(MOUSE_BUTTON_LEFT)) {
        dragging = 0;
    }
    if (dragging) {
        float fraction = (mouse.x - track_left) / (float)(track_right - track_left);
        fraction = fraction < 0.0f ? 0.0f : (fraction > 1.0f ? 1.0f : fraction);
        g_tick_delay_ms = MIN_TICK_DELAY_MS +
            (int)(fraction * (MAX_TICK_DELAY_MS - MIN_TICK_DELAY_MS));
    }

    int knob_x = track_left +
        (int)((g_tick_delay_ms - MIN_TICK_DELAY_MS) /
              (float)(MAX_TICK_DELAY_MS - MIN_TICK_DELAY_MS) * (track_right - track_left));

    DrawText("Tick delay (drag)", x, y, 16, BLACK);
    DrawRectangle(track_left, slider_y - 2, track_right - track_left, 5, DARKGRAY);
    DrawCircle(knob_x, slider_y, (float)knob_radius, dragging ? (Color){ 180, 30, 30, 255 } : MAROON);
    DrawCircleLines(knob_x, slider_y, (float)knob_radius, BLACK);
    DrawText(TextFormat("%d ms", g_tick_delay_ms), x + w - 62, y, 16, BLACK);
}

/* Open field + rounded pond, no grid lines and no cells anywhere. */
static void draw_terrain(const Environment *env) {
    DrawRectangleV((Vector2){ sx(0), sy(0) }, (Vector2){ sl(WORLD_W), sl(WORLD_H) },
                   (Color){ 86, 148, 62, 255 });

    float x0 = clampf(env->lake_x0 - SHORE_MARGIN, 0.0f, WORLD_W);
    float y0 = clampf(env->lake_y0 - SHORE_MARGIN, 0.0f, WORLD_H);
    float x1 = clampf(env->lake_x0 + env->lake_w + SHORE_MARGIN, 0.0f, WORLD_W);
    float y1 = clampf(env->lake_y0 + env->lake_h + SHORE_MARGIN, 0.0f, WORLD_H);
    Rectangle shore = { sx(x0), sy(y0), sl(x1 - x0), sl(y1 - y0) };
    DrawRectangleRounded(shore, 0.25f, 12, (Color){ 154, 205, 100, 255 });

    Rectangle lake = { sx(env->lake_x0), sy(env->lake_y0), sl(env->lake_w), sl(env->lake_h) };
    DrawRectangleRounded(lake, 0.3f, 16, (Color){ 66, 135, 245, 255 });
}

static void draw_grass_patches(const Environment *env) {
    for (int i = 0; i < NUM_GRASS_PATCHES; i++) {
        const GrassPatch *p = &env->patches[i];
        float frac = p->amount / p->max_amount;
        Color lush = { 60, 170, 60, 235 };
        Color bare = { 150, 140, 90, 40 };
        Color c = {
            (unsigned char)(bare.r + (lush.r - bare.r) * frac),
            (unsigned char)(bare.g + (lush.g - bare.g) * frac),
            (unsigned char)(bare.b + (lush.b - bare.b) * frac),
            (unsigned char)(bare.a + (lush.a - bare.a) * frac)
        };
        DrawCircleV((Vector2){ sx(p->x), sy(p->y) }, sl(p->radius), c);
    }
}

/* Rocks/thickets: they block movement AND line of sight. */
static void draw_obstacles(const Environment *env) {
    for (int i = 0; i < NUM_OBSTACLES; i++) {
        const Obstacle *o = &env->obstacles[i];
        Vector2 c = { sx(o->x), sy(o->y) };
        DrawCircleV(c, sl(o->radius), (Color){ 90, 80, 70, 255 });
        DrawCircleLines((int)c.x, (int)c.y, sl(o->radius), (Color){ 50, 45, 40, 255 });
    }
}

void draw_frame(const Environment *env, Species species[], int count, int tick) {
    compute_layout();
    const Layout *L = &g_layout;

    if (IsKeyPressed(KEY_T)) g_turbo = !g_turbo;

    BeginDrawing();
    ClearBackground(RAYWHITE);

    /* ---- map (scaled) ---- */
    draw_terrain(env);
    draw_grass_patches(env);
    draw_obstacles(env);

    /* Markers: sized in screen pixels. The body is drawn at the collision
     * radius when the map is big enough, but never smaller than 7 px, so
     * animals stay visible on a small laptop screen. Labels are a fixed
     * 12 px. */
    for (int i = 0; i < count; i++) {
        Species *s = &species[i];
        if (!s->alive) continue;
        float cx = sx(s->x), cy = sy(s->y);
        float radius = sl(SPECIES_RADIUS);
        if (radius < 7.0f) radius = 7.0f;
        if (s->trophic_level >= 3) radius += 2.0f;
        DrawCircleV((Vector2){ cx, cy }, radius, trophic_color(s->trophic_level));
        DrawCircleLines((int)cx, (int)cy, radius, BLACK);
        DrawText(s->name, (int)cx - MeasureText(s->name, 12) / 2, (int)(cy - radius - 15), 12, BLACK);
    }

    /* ---- legend under the map ---- */
    {
        int ly = L->screen_h - LEGEND_H + 6;
        DrawText("Green blobs = grazing areas (fade as grazed)   Blue = lake   Grey = obstacle (blocks movement + sight)",
                 10, ly, 14, DARKGRAY);
        DrawText("Yellow = herbivore (L2)   Red = predator (L3)", 10, ly + 20, 14, DARKGRAY);
    }

    /* ---- side panel (native pixels) ---- */
    DrawRectangle(L->panel_x, 0, SIDE_PANEL_W, L->screen_h, (Color){ 240, 240, 240, 255 });
    DrawLine(L->panel_x, 0, L->panel_x, L->screen_h, DARKGRAY);

    int px = L->panel_x + 12;
    int py = 10;
    DrawText(TextFormat("Tick: %d", tick), px, py, 22, BLACK);
    DrawText(TextFormat("Explore rate (eps): %.2f", rl_get_epsilon()), px, py + 26, 14, DARKGRAY);
    if (g_turbo) DrawText(TextFormat("TURBO ON (T to stop): %d ticks/s", g_ticks_per_sec), px, py + 44, 14, MAROON);
    else         DrawText(TextFormat("Turbo off (T to speed up): %d ticks/s", g_ticks_per_sec), px, py + 44, 14, DARKGRAY);
    draw_speed_slider(px, py + 66, SIDE_PANEL_W - 24);
    py += 122;

    /* Row pitch shrinks on short windows so all rows + the event log fit. */
    int log_h = 24 + g_log_count * 16 + 36;
    int pitch = (L->screen_h - py - log_h - 16) / (count > 0 ? count : 1);
    if (pitch > 17) pitch = 17;
    if (pitch < 11) pitch = 11;
    int fs = pitch >= 15 ? 13 : 11;

    for (int i = 0; i < count; i++) {
        Species *s = &species[i];
        Color c = trophic_color(s->trophic_level);
        if (!s->alive) {
            DrawText(TextFormat("%s (dead)", s->name), px, py, fs, GRAY);
            py += pitch;
            continue;
        }
        DrawText(s->name, px, py, fs, (Color){ (unsigned char)(c.r * 0.8f), (unsigned char)(c.g * 0.6f), (unsigned char)(c.b * 0.6f), 255 });
        int bx = px + 66, bw = 62, bh = pitch >= 15 ? 10 : 8;
        draw_bar(bx,           py + 1, bw, bh, s->health, MAX_STAT, (Color){ 50, 200, 50, 255 });
        draw_bar(bx + bw + 6,  py + 1, bw, bh, s->thirst, MAX_STAT, (Color){ 66, 135, 245, 255 });
        draw_bar(bx + 2*(bw+6),py + 1, bw, bh, s->hunger, MAX_STAT, (Color){ 235, 140, 50, 255 });
        py += pitch;
    }
    DrawText("bars: health / thirst / hunger", px, py, 11, GRAY);
    py += 18;

    if (g_last_episode > 0) {
        DrawText(TextFormat("Last episode (#%d): avg life %.0f/%d ticks", g_last_episode, g_last_avg_life, MAX_EPISODE_TICKS), px, py, 13, DARKGRAY);
        DrawText(TextFormat("  survivors %d, drinks %d, meals %d", g_last_survivors, g_last_drinks, g_last_meals), px, py + 16, 13, DARKGRAY);
    } else {
        DrawText("Last episode: (none finished yet)", px, py, 13, DARKGRAY);
    }
    py += 36;

    DrawText("Recent events:", px, py, 16, BLACK);
    py += 20;
    for (int i = 0; i < g_log_count; i++) {
        DrawText(g_log[i], px, py, 12, MAROON);
        py += 16;
    }

    EndDrawing();
}
