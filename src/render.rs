//! Interactive rendering: camera, toroidal wrapped-copy drawing, and the
//! real-time `run` / replay `play` loops, all on `macroquad` 0.4.16.
//!
//! The pure math helpers (`Camera`, [`viewport_world_rect`],
//! [`wrapped_copies`]) are unit-tested; everything that touches the window runs
//! only inside [`macroquad::Window::new`], so tests never need a display.

use macroquad::Window;
use macroquad::prelude::*;
use particle_sim::config::{Color as SimColor, Config};
use particle_sim::recording::Recording;
use particle_sim::sim::Sim;

/// Background color for the scene.
const BG: Color = Color::new(0.05, 0.05, 0.08, 1.0);
/// Pan speed in screen pixels per second (WASD/arrow keys, held).
const PAN_SPEED_PX: f32 = 600.0;
/// Speed multiplier applied per `+`/`-` press.
const SPEED_STEP: f32 = 2.0;
/// Bounds for the speed multiplier.
const SPEED_MIN: f32 = 1e-6;
const SPEED_MAX: f32 = 1e6;
/// Bounds for the camera zoom (pixels per world unit).
const ZOOM_MIN: f32 = 0.01;
const ZOOM_MAX: f32 = 200.0;
/// Max ticks to catch up after a stall, per frame.
const MAX_TICKS_PER_FRAME: u64 = 10_000;
/// Wall-clock budget for simulation per rendered frame. When the owed ticks
/// would take longer, the loop stops early and drops the excess backlog, so a
/// heavy config at high speed slows down smoothly instead of freezing to
/// catch up (spiral-of-death guard, ARCHITECTURE.md §9).
const MAX_SIM_SECS_PER_FRAME: f32 = 1.0 / 60.0;

/// A pan/zoom camera over the toroidal world. `zoom` is pixels per world unit;
/// world and screen Y both point down, so the mapping is a plain scale +
/// offset. The center is kept in `[0, grid)` per axis (see [`Camera::pan_pixels`]),
/// so panning an arbitrary distance never drifts more than one tile from a
/// particle's home tile and the 3×3 wrapped-copy rendering stays continuous.
struct Camera {
    center_x: f32,
    center_y: f32,
    zoom: f32,
    grid_x: f32,
    grid_y: f32,
}

impl Camera {
    fn new(cx: f32, cy: f32, zoom: f32, grid_x: f32, grid_y: f32) -> Self {
        Camera {
            center_x: cx,
            center_y: cy,
            zoom,
            grid_x,
            grid_y,
        }
    }

    fn world_to_screen(&self, wx: f32, wy: f32, sw: f32, sh: f32) -> (f32, f32) {
        (
            (wx - self.center_x) * self.zoom + sw / 2.0,
            (wy - self.center_y) * self.zoom + sh / 2.0,
        )
    }

    /// Move the camera by `dx`/`dy` screen pixels (right/down positive): the
    /// viewport follows the pressed key / drag direction. The center wraps into
    /// `[0, grid)` per axis (the torus is periodic, so this is the same view),
    /// which keeps the viewport within one tile of the wrapped center and makes
    /// unbounded panning continuous.
    fn pan_pixels(&mut self, dx: f32, dy: f32) {
        self.center_x = (self.center_x + dx / self.zoom).rem_euclid(self.grid_x);
        self.center_y = (self.center_y + dy / self.zoom).rem_euclid(self.grid_y);
    }

    /// Multiply zoom by `factor`, clamped to [`ZOOM_MIN`, `ZOOM_MAX`].
    /// Non-finite factors are ignored so a bad input can never poison `zoom`.
    fn zoom_by(&mut self, factor: f32) {
        if factor.is_finite() {
            self.zoom = (self.zoom * factor).clamp(ZOOM_MIN, ZOOM_MAX);
        }
    }
}

/// A playback cadence: `speed` must be a finite number, clamped into the
/// supported range. Non-finite input (e.g. a `--speed nan`) would otherwise
/// freeze the loop forever (`NaN` survives `clamp`).
fn sanitize_speed(speed: f32) -> f32 {
    if speed.is_finite() {
        speed.clamp(SPEED_MIN, SPEED_MAX)
    } else {
        1.0
    }
}

/// A playback timestep in seconds: validated *after* the f64→f32 cast, since a
/// finite f64 like 1e300 becomes `inf` as f32 and 1e-300 becomes `0.0` — both
/// would break the `acc += frame_time * speed / dt` advance math. `Recording::read`
/// already rejects non-finite/≤0 f64 `dt`; this guards the cast overflow.
fn sanitize_dt(rec_dt: f64) -> f32 {
    let dt = rec_dt as f32;
    if dt.is_finite() && dt > 0.0 { dt } else { 1.0 }
}

/// Add this frame's owed sim (in ticks) to the cadence accumulator:
/// `frame_time * speed / dt` (f64 so the fractional remainder survives).
fn accumulate_ticks(acc: &mut f64, frame_time: f32, speed: f32, dt: f32) {
    *acc += frame_time as f64 * speed as f64 / dt as f64;
}

/// How many ticks to run this frame: accumulate `frame_time * speed / dt` real
/// seconds of simulation into `acc` (f64, so the fractional remainder survives
/// even at extreme speeds) and return the whole ticks owed, capped at `cap`.
fn ticks_owed(acc: &mut f64, frame_time: f32, speed: f32, dt: f32, cap: u64) -> u64 {
    accumulate_ticks(acc, frame_time, speed, dt);
    let n = ((*acc).floor() as u64).min(cap);
    *acc -= n as f64;
    n
}

/// Update the accumulator after running `ran` of the `owed` whole ticks this
/// frame. If some were dropped (`ran < owed`, i.e. the time budget was hit),
/// the un-run backlog is discarded — only the fractional remainder is kept,
/// so normal cadence still accumulates at low speeds but debt can't spiral.
fn settle_cadence(acc: f64, owed: f64, ran: u64) -> f64 {
    let acc = acc - ran as f64;
    if (ran as f64) < owed {
        acc.fract()
    } else {
        acc
    }
}

/// World-space viewport rectangle `(left, right, top, bottom)` for a camera and
/// a window of `sw × sh` pixels.
fn viewport_world_rect(cam: &Camera, sw: f32, sh: f32) -> (f32, f32, f32, f32) {
    let half_w = sw / (2.0 * cam.zoom);
    let half_h = sh / (2.0 * cam.zoom);
    (
        cam.center_x - half_w,
        cam.center_x + half_w,
        cam.center_y - half_h,
        cam.center_y + half_h,
    )
}

/// Push the wrapped copies of `(x, y)` — the 3×3 offsets by whole grid sizes —
/// that fall inside `rect`. Particles render continuously across the torus seam
/// while panning: the camera center is kept within one grid of `(x, y)`
/// ([`Camera::pan_pixels`] wraps it), so the base copy or one of the ±1-tile
/// offsets always covers the viewport. Only extreme zoom-out (a viewport wider
/// than ~2 tiles) can show a particle with no drawn copy; multi-tile tiling at
/// that zoom is out of scope.
fn push_wrapped_copies(
    x: f32,
    y: f32,
    grid_x: f32,
    grid_y: f32,
    (left, right, top, bottom): (f32, f32, f32, f32),
    out: &mut Vec<(f32, f32)>,
) {
    for k in -1..=1 {
        for m in -1..=1 {
            let wx = x + k as f32 * grid_x;
            let wy = y + m as f32 * grid_y;
            if wx >= left && wx <= right && wy >= top && wy <= bottom {
                out.push((wx, wy));
            }
        }
    }
}

/// The wrapped copies of `(x, y)` inside `rect` (see [`push_wrapped_copies`]).
///
/// The render loop avoids the per-particle allocation by calling
/// [`push_wrapped_copies`] with a scratch buffer; this standalone form exists
/// for the pure-math tests.
#[cfg_attr(not(test), allow(dead_code))]
fn wrapped_copies(
    x: f32,
    y: f32,
    grid_x: f32,
    grid_y: f32,
    rect: (f32, f32, f32, f32),
) -> Vec<(f32, f32)> {
    let mut out = Vec::with_capacity(9);
    push_wrapped_copies(x, y, grid_x, grid_y, rect, &mut out);
    out
}

/// Everything the renderer needs from a config or recording.
struct View {
    palette: Vec<SimColor>,
    particle_radius: f32,
    grid_x: f32,
    grid_y: f32,
}

impl View {
    fn from_config(cfg: &Config) -> View {
        View {
            palette: cfg.palette.clone(),
            particle_radius: cfg.particle_radius,
            grid_x: cfg.x_size as f32,
            grid_y: cfg.y_size as f32,
        }
    }

    fn from_recording(rec: &Recording) -> View {
        View {
            palette: rec.palette.clone(),
            particle_radius: rec.particle_radius,
            grid_x: rec.grid_x as f32,
            grid_y: rec.grid_y as f32,
        }
    }
}

/// Draw one frame: clear the background and draw every particle (with its
/// wrapped copies) through the camera. Reuses one scratch buffer for copies so
/// the hot path allocates nothing per particle.
fn draw_scene<I: Iterator<Item = (usize, f32, f32)>>(view: &View, particles: I, cam: &Camera) {
    clear_background(BG);
    let (sw, sh) = (screen_width(), screen_height());
    let rect = viewport_world_rect(cam, sw, sh);
    let radius = (view.particle_radius * cam.zoom).max(1.0);
    let mut copies: Vec<(f32, f32)> = Vec::with_capacity(9);
    for (color_index, x, y) in particles {
        let color = Color::from_hex(view.palette[color_index].to_u32());
        copies.clear();
        push_wrapped_copies(x, y, view.grid_x, view.grid_y, rect, &mut copies);
        for &(wx, wy) in &copies {
            let (sx, sy) = cam.world_to_screen(wx, wy, sw, sh);
            draw_circle(sx, sy, radius, color);
        }
    }
}

/// Poll input once per frame: quit (Q/Esc), pause (Space), speed (`+`/`-`),
/// counts overlay (`i`), fullscreen (`f`), pan (WASD/arrows, held), zoom
/// (scroll wheel, or SHIFT+W/↑ zoom in / SHIFT+S/↓ zoom out). Returns `true`
/// if the user wants to quit.
fn handle_input(
    cam: &mut Camera,
    speed: &mut f32,
    paused: &mut bool,
    show_counts: &mut bool,
    fullscreen: &mut bool,
) -> bool {
    if is_key_pressed(KeyCode::Q) || is_key_pressed(KeyCode::Escape) {
        return true;
    }
    if is_key_pressed(KeyCode::Space) {
        *paused = !*paused;
    }
    if is_key_pressed(KeyCode::I) {
        *show_counts = !*show_counts;
    }
    if is_key_pressed(KeyCode::F) {
        *fullscreen = !*fullscreen;
        set_fullscreen(*fullscreen);
    }
    let step = if is_key_pressed(KeyCode::Equal) || is_key_pressed(KeyCode::KpAdd) {
        SPEED_STEP
    } else if is_key_pressed(KeyCode::Minus) || is_key_pressed(KeyCode::KpSubtract) {
        1.0 / SPEED_STEP
    } else {
        1.0
    };
    *speed = (*speed * step).clamp(SPEED_MIN, SPEED_MAX);

    let shift = is_key_down(KeyCode::LeftShift) || is_key_down(KeyCode::RightShift);
    if shift {
        // SHIFT+W/↑ and SHIFT+S/↓ zoom instead of panning. The per-frame
        // factor is normalized to 60 Hz so the zoom speed is the same at any
        // frame rate (≈ 1.1× per frame at 60 fps, matching the wheel step).
        let zstep = 1.1f32.powf(60.0 * get_frame_time());
        if is_key_down(KeyCode::Up) || is_key_down(KeyCode::W) {
            cam.zoom_by(zstep);
        }
        if is_key_down(KeyCode::Down) || is_key_down(KeyCode::S) {
            cam.zoom_by(1.0 / zstep);
        }
    } else {
        let pan = PAN_SPEED_PX * get_frame_time();
        let (mut dx, mut dy) = (0.0f32, 0.0f32);
        if is_key_down(KeyCode::Left) || is_key_down(KeyCode::A) {
            dx -= pan;
        }
        if is_key_down(KeyCode::Right) || is_key_down(KeyCode::D) {
            dx += pan;
        }
        if is_key_down(KeyCode::Up) || is_key_down(KeyCode::W) {
            dy -= pan;
        }
        if is_key_down(KeyCode::Down) || is_key_down(KeyCode::S) {
            dy += pan;
        }
        cam.pan_pixels(dx, dy);
    }

    let (_mx, my) = mouse_wheel();
    if my != 0.0 {
        cam.zoom_by(1.1f32.powf(my));
    }
    false
}

/// Draw the per-color particle-count overlay (toggled with `i`): a translucent
/// panel under the header listing every palette color and how many particles
/// of it currently exist. `counts` is parallel to `palette`.
fn draw_counts_overlay(palette: &[SimColor], counts: &[u32]) {
    let size = 18.0f32;
    let title = "particles by color (i to close)";
    let lines: Vec<String> = palette
        .iter()
        .zip(counts)
        .map(|(c, &n)| format!("{}: {}", c.to_hex(), n))
        .collect();
    let width_of = |s: &str| measure_text(s, None, size as u16, 1.0).width;
    let body_w = lines.iter().map(|l| width_of(l)).fold(0.0f32, f32::max);
    let line_h = 22.0f32;
    let (x, y) = (10.0f32, 44.0f32);
    let w = width_of(title).max(body_w) + 16.0;
    let h = 8.0 + line_h + lines.len() as f32 * line_h + 8.0;
    draw_rectangle(x, y, w, h, Color::new(0.0, 0.0, 0.0, 0.55));
    draw_text(title, x + 8.0, y + 8.0 + line_h, size, WHITE);
    for (i, line) in lines.iter().enumerate() {
        draw_text(
            line,
            x + 8.0,
            y + 8.0 + line_h + (i as f32 + 1.0) * line_h,
            size,
            Color::from_hex(palette[i].to_u32()),
        );
    }
}

/// Open a window and run the simulation in real time until the user quits.
/// Real time = `1/dt` ticks per second; `speed` multiplies that cadence. Tick
/// order is unchanged, so a run stays reproducible at any speed.
pub fn run_interactive(cfg: Config, seed: u64, initial_speed: f32) {
    let view = View::from_config(&cfg);
    let dt = cfg.dt;
    Window::new("Particle Sim", async move {
        let mut sim = Sim::new(cfg, seed);
        let mut cam = Camera::new(
            view.grid_x / 2.0,
            view.grid_y / 2.0,
            1.0,
            view.grid_x,
            view.grid_y,
        );
        // `--speed` is user input parsed by clap (accepts nan/inf/0); sanitize
        // before first use so the accumulator can never be poisoned.
        let mut speed = sanitize_speed(initial_speed);
        let mut paused = false;
        let mut show_counts = false;
        let mut fullscreen = false;
        let mut acc = 0.0f64;
        loop {
            if handle_input(
                &mut cam,
                &mut speed,
                &mut paused,
                &mut show_counts,
                &mut fullscreen,
            ) {
                break;
            }
            if !paused {
                // Time-budgeted cadence (ARCHITECTURE.md §9): run at most one frame's
                // worth of sim; when the owed ticks would take longer than
                // `MAX_SIM_SECS_PER_FRAME`, stop early and drop the backlog
                // (the loop checks the budget between ticks, so at least one
                // tick always runs when owed >= 1 — the sim always progresses).
                let frame_time = get_frame_time();
                accumulate_ticks(&mut acc, frame_time, speed, dt);
                let owed = acc.floor().min(MAX_TICKS_PER_FRAME as f64);
                let start = std::time::Instant::now();
                let mut ran = 0u64;
                while (ran as f64) < owed && start.elapsed().as_secs_f32() < MAX_SIM_SECS_PER_FRAME
                {
                    sim.tick();
                    ran += 1;
                }
                acc = settle_cadence(acc, owed, ran);
            }
            draw_scene(
                &view,
                sim.particles()
                    .iter()
                    .map(|p| (p.color_index as usize, p.x, p.y)),
                &cam,
            );
            draw_text(
                format!(
                    "tick {}  particles {}  fps {}  speed {:.3}  {}",
                    sim.tick_count(),
                    sim.particles().len(),
                    get_fps(),
                    speed,
                    if paused { "PAUSED" } else { "running" }
                ),
                10.0,
                24.0,
                24.0,
                WHITE,
            );
            if show_counts {
                let mut counts = vec![0u32; view.palette.len()];
                for p in sim.particles() {
                    counts[p.color_index as usize] += 1;
                }
                draw_counts_overlay(&view.palette, &counts);
            }
            next_frame().await;
        }
    });
}

/// Open a window and replay a recording frame by frame. Playback advances in
/// real time (speed × `1/dt` frames per second), holds while paused, and closes
/// the window when the last frame has been shown.
pub fn run_playback(rec: Recording) {
    let view = View::from_recording(&rec);
    // `Recording::read` validates `dt` (f64) as finite > 0, but the f64→f32
    // cast can still overflow (1e300 → inf, 1e-300 → 0.0); guard the converted
    // value so a corrupt recording can't stall or spin the advance math.
    let dt = sanitize_dt(rec.dt);
    let frame_count = rec.frames.len();
    Window::new("Particle Sim", async move {
        let mut cam = Camera::new(
            view.grid_x / 2.0,
            view.grid_y / 2.0,
            1.0,
            view.grid_x,
            view.grid_y,
        );
        let mut speed = 1.0;
        let mut paused = false;
        let mut show_counts = false;
        let mut fullscreen = false;
        let mut acc = 0.0f64;
        let mut frame_idx = 0usize;
        loop {
            if handle_input(
                &mut cam,
                &mut speed,
                &mut paused,
                &mut show_counts,
                &mut fullscreen,
            ) {
                break;
            }
            if !paused && frame_count > 0 {
                let n = ticks_owed(&mut acc, get_frame_time(), speed, dt, u64::MAX) as usize;
                // Saturating: an absurdly tiny dt can make `n` saturate to
                // usize::MAX, which would overflow `frame_idx + n`.
                frame_idx = frame_idx.saturating_add(n);
                if frame_idx >= frame_count {
                    break; // playback finished: close the window
                }
            }
            match rec.frames.get(frame_idx) {
                Some(frame) => draw_scene(
                    &view,
                    frame.iter().map(|p| (p.color_index as usize, p.x, p.y)),
                    &cam,
                ),
                None => clear_background(BG), // recording with no frames
            }
            let shown = if frame_count == 0 { 0 } else { frame_idx + 1 };
            let frame_len = rec.frames.get(frame_idx).map_or(0, |f| f.len());
            draw_text(
                format!(
                    "frame {shown}/{frame_count}  particles {frame_len}  fps {}  speed {speed:.3}  {}",
                    get_fps(),
                    if paused { "PAUSED" } else { "playing" }
                ),
                10.0,
                24.0,
                24.0,
                WHITE,
            );
            if show_counts {
                let mut counts = vec![0u32; view.palette.len()];
                if let Some(frame) = rec.frames.get(frame_idx) {
                    for p in frame {
                        counts[p.color_index as usize] += 1;
                    }
                }
                draw_counts_overlay(&view.palette, &counts);
            }
            next_frame().await;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_to_screen_maps_known_point() {
        let cam = Camera::new(0.0, 0.0, 2.0, 1000.0, 1000.0);
        // World (1, -1) at zoom 2 on an 800×600 window → (400+2, 300−2).
        assert_eq!(cam.world_to_screen(1.0, -1.0, 800.0, 600.0), (402.0, 298.0));
    }

    #[test]
    fn pan_pixels_moves_center_by_dx_over_zoom() {
        let mut cam = Camera::new(100.0, 100.0, 2.0, 1000.0, 1000.0);
        // Camera-relative: +dx pans right, -dy pans up.
        cam.pan_pixels(40.0, -20.0);
        assert_eq!((cam.center_x, cam.center_y), (120.0, 90.0));
    }

    #[test]
    fn pan_right_moves_fixed_world_point_left_on_screen() {
        // End-to-end direction check: panning right must push a fixed world
        // point left on screen (the viewport follows the key).
        let mut cam = Camera::new(500.0, 300.0, 2.0, 1000.0, 1000.0);
        let before = cam.world_to_screen(500.0, 300.0, 800.0, 600.0);
        cam.pan_pixels(100.0, 0.0); // +100 px at zoom 2 → center_x += 50
        let after = cam.world_to_screen(500.0, 300.0, 800.0, 600.0);
        assert_eq!(before.0, 400.0);
        assert!(after.0 < before.0, "sx after pan right must decrease");
    }

    #[test]
    fn pan_wraps_center_into_grid() {
        let mut cam = Camera::new(195.0, 5.0, 1.0, 200.0, 200.0);
        cam.pan_pixels(10.0, -10.0);
        assert_eq!((cam.center_x, cam.center_y), (5.0, 195.0));
    }

    #[test]
    fn pan_any_distance_keeps_particle_visible() {
        // The torus is periodic and the camera center wraps into [0, grid), so
        // panning arbitrarily far can never move a particle more than one tile
        // from the viewport — it must always have a drawn copy.
        let mut cam = Camera::new(500.0, 300.0, 1.0, 1000.0, 1000.0);
        cam.pan_pixels(12_345.0, 0.0); // pan far right
        let rect = viewport_world_rect(&cam, 800.0, 600.0);
        let copies = wrapped_copies(10.0, 10.0, 1000.0, 1000.0, rect);
        assert!(
            copies.contains(&(1010.0, 10.0)),
            "wrapped right copy must be visible: {copies:?}"
        );
    }

    #[test]
    fn zoom_by_is_clamped_and_ignores_non_finite() {
        let mut cam = Camera::new(0.0, 0.0, 1.0, 100.0, 100.0);
        cam.zoom_by(1e9);
        assert_eq!(cam.zoom, ZOOM_MAX);
        cam.zoom_by(1e-12);
        assert_eq!(cam.zoom, ZOOM_MIN);
        cam.zoom_by(f32::NAN);
        assert_eq!(cam.zoom, ZOOM_MIN); // non-finite factor is ignored
        cam.zoom_by(f32::INFINITY);
        assert_eq!(cam.zoom, ZOOM_MIN);
    }

    #[test]
    fn viewport_world_rect_matches_hand_computed_bounds() {
        let cam = Camera::new(500.0, 400.0, 2.0, 1000.0, 1000.0);
        // 800 px wide / zoom 2 → ±200 world units; 600 px tall → ±150.
        assert_eq!(
            viewport_world_rect(&cam, 800.0, 600.0),
            (300.0, 700.0, 250.0, 550.0)
        );
    }

    #[test]
    fn viewport_world_rect_finite_at_zoom_bounds() {
        for zoom in [ZOOM_MIN, ZOOM_MAX] {
            let cam = Camera::new(0.0, 0.0, zoom, 100.0, 100.0);
            let (l, r, t, b) = viewport_world_rect(&cam, 800.0, 600.0);
            assert!([l, r, t, b].iter().all(|v| v.is_finite()), "zoom {zoom}");
        }
    }

    #[test]
    fn wrapped_copies_render_particle_across_left_seam() {
        // Grid 100×100; viewport straddles the x=0 seam, so the particle at
        // x=99 must appear both near the right edge and wrapped at x=-1.
        let rect = (-10.0, 110.0, -10.0, 110.0);
        let copies = wrapped_copies(99.0, 50.0, 100.0, 100.0, rect);
        assert_eq!(copies.len(), 2);
        assert!(copies.contains(&(-1.0, 50.0)));
        assert!(copies.contains(&(99.0, 50.0)));
    }

    #[test]
    fn wrapped_copies_particle_exactly_on_seam() {
        // A particle at x=0 straddles the seam: it draws at the base position
        // and at the wrapped copy one tile right.
        let rect = (-10.0, 110.0, -10.0, 110.0);
        let copies = wrapped_copies(0.0, 50.0, 100.0, 100.0, rect);
        assert_eq!(copies.len(), 2);
        assert!(copies.contains(&(0.0, 50.0)));
        assert!(copies.contains(&(100.0, 50.0)));
    }

    #[test]
    fn wrapped_copies_corner_straddle_gives_four_distinct_copies() {
        // Particle near (grid_x, grid_y) with a viewport straddling both seams
        // → 4 copies, all at distinct positions (no duplicate screen draws).
        let rect = (-10.0, 110.0, -10.0, 110.0);
        let copies = wrapped_copies(99.0, 99.0, 100.0, 100.0, rect);
        assert_eq!(copies.len(), 4);
        for expected in [(-1.0, -1.0), (-1.0, 99.0), (99.0, -1.0), (99.0, 99.0)] {
            assert!(copies.contains(&expected));
        }
        // No duplicate copies (f32 has no Hash; pairwise is fine for ≤9).
        for (i, a) in copies.iter().enumerate() {
            assert!(
                copies[i + 1..].iter().all(|b| a != b),
                "duplicate copy {a:?}"
            );
        }
    }

    #[test]
    fn wrapped_copies_single_copy_for_mid_grid_particle() {
        let rect = (10.0, 90.0, 10.0, 90.0);
        let copies = wrapped_copies(50.0, 50.0, 100.0, 100.0, rect);
        assert_eq!(copies, vec![(50.0, 50.0)]);
    }

    #[test]
    fn wrapped_copies_none_when_off_viewport() {
        let rect = (10.0, 90.0, 10.0, 90.0);
        assert!(wrapped_copies(5.0, 5.0, 100.0, 100.0, rect).is_empty());
    }

    #[test]
    fn wrapped_copies_three_tiles_at_wide_zoom() {
        // A viewport wider than one tile (x ∈ [-150, 150]) shows the particle
        // at all three x-offsets; the y viewport fits only the base tile.
        let rect = (-150.0, 150.0, 0.0, 100.0);
        let copies = wrapped_copies(50.0, 50.0, 100.0, 100.0, rect);
        assert_eq!(copies.len(), 3);
        assert!(copies.contains(&(-50.0, 50.0)));
        assert!(copies.contains(&(50.0, 50.0)));
        assert!(copies.contains(&(150.0, 50.0)));
    }

    #[test]
    fn sanitize_speed_clamps_and_rejects_non_finite() {
        assert_eq!(sanitize_speed(f32::NAN), 1.0);
        assert_eq!(sanitize_speed(f32::INFINITY), 1.0);
        assert_eq!(sanitize_speed(-f32::INFINITY), 1.0);
        assert_eq!(sanitize_speed(0.0), SPEED_MIN);
        assert_eq!(sanitize_speed(5.0), 5.0);
        assert_eq!(sanitize_speed(1e9), SPEED_MAX);
    }

    #[test]
    fn sanitize_dt_guards_after_f32_cast() {
        assert_eq!(sanitize_dt(0.1), 0.1);
        assert_eq!(sanitize_dt(1e300), 1.0); // f64 finite, but f32 → inf
        assert_eq!(sanitize_dt(1e-300), 1.0); // f64 finite, but f32 → 0.0
        assert_eq!(sanitize_dt(-1.0), 1.0);
        assert_eq!(sanitize_dt(f64::NAN), 1.0);
    }

    #[test]
    fn ticks_owed_monotonic_and_capped() {
        // speed 1, dt 0.1 → 10 ticks per real second; feed 4 frames of 0.05 s
        // (0.5 tick each) → 2 whole ticks, monotonically, with the fraction kept.
        let mut acc = 0.0f64;
        let mut total = 0u64;
        for _ in 0..4 {
            let n = ticks_owed(&mut acc, 0.05, 1.0, 0.1, u64::MAX);
            total += n;
            assert!(acc >= 0.0);
        }
        assert_eq!(total, 2);
        assert!((acc - 0.0).abs() < 1e-12);

        // Cap: a huge frame time must not emit more than `cap` ticks.
        let mut acc = 0.0f64;
        let n = ticks_owed(&mut acc, 1000.0, 1.0, 0.1, 10);
        assert_eq!(n, 10);
        assert!(
            acc > 0.0,
            "overflow beyond the cap stays in the accumulator"
        );
    }

    #[test]
    fn settle_cadence_drops_backlog_when_budget_hit() {
        // Budget hit: 16 whole ticks owed but only 1 ran → the 15 un-run ticks
        // are dropped; only the fractional remainder (16.7 - 16 = 0.7) survives.
        // (0.7 isn't exactly representable in f64 — compare within ulp noise.)
        assert!((settle_cadence(16.7, 16.0, 1) - 0.7).abs() < 1e-14);
        // Ran everything owed: no drop, keep the fractional remainder.
        assert_eq!(settle_cadence(1.5, 1.0, 1), 0.5);
        // No tick owed, nothing ran: accumulator untouched.
        assert_eq!(settle_cadence(0.5, 0.0, 0), 0.5);
        // Cap-excess semantics: when `owed` was clamped below `floor(acc)` and
        // the budget was NOT hit, the excess stays (a fast machine drains it);
        // when the budget WAS hit, the drop discards the excess too.
        assert_eq!(settle_cadence(15000.5, 10000.0, 10000), 5000.5);
        assert_eq!(settle_cadence(15000.5, 10000.0, 500), 0.5);
    }
}
