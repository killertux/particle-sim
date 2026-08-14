# M4 — Interactive Rendering, Camera & Controls

## Objective

Add a `macroquad` window for interactive `run` and `play`: render particles with a
pan/zoom camera over the toroidal grid, run the sim in real time with pause and
speed-up/slow-down controls, and replay recordings. Headless `run` stays window-free.

## Scope

In:
- `src/render.rs` (bin module): camera, drawing, input handling, live loop, playback loop.
- `run` without `--headless` opens a window and runs until quit.
- `play <file>` replays a recording in the same window.
- Camera pan (WASD/arrows), zoom (scroll), pause (Space), speed (`+`/`-`), quit (Q/Esc).

Out:
- Performance tuning / wasm — M5.
- Any change to `lib.rs`, `sim.rs`, `recording.rs`, `config.rs`.

## Dependencies

None to add — `macroquad = "0.4.16"` is already present. Uses only its public API.

## Confirmed `macroquad` 0.4.16 API

- **Window**: `macroquad::Window::new("Particle Sim", async move { … })` blocks until the
  future returns, then quits. Use it **directly** (not `#[macroquad::main]`) because the
  attribute always opens a window and cannot skip it for headless. (`Window` is
  `#[doc(hidden)]` but `pub`; fine for this pinned version.)
- Loop: `next_frame().await` each frame; `screen_width()/height()`, `get_frame_time()`,
  `get_fps()`.
- Draw: `clear_background(Color)`, `draw_circle(x, y, r, Color)`, `draw_text(text, x, y,
  font_size, Color)`. Color constants `WHITE`, `BLACK`, `GRAY`, `DARKGRAY`.
- Color: `Color::from_hex(0xRRGGBB)` matches our `Color::to_u32()` (0x00RRGGBB), and
  `Color::new(r,g,b,a)` takes 0..1 floats. Alias our type to avoid the name clash:
  `use particle_sim::config::Color as SimColor;`.
- Input: `is_key_pressed(KeyCode)`, `is_key_down(KeyCode)`, `mouse_wheel() -> (f32, f32)`.
  `KeyCode` variants: `Space`, `Escape`, `Q/W/A/S/D`, `Equal`, `Minus`,
  `Up/Down/Left/Right`, `KpAdd`, `KpSubtract`.

## Module layout

`main.rs` declares `mod render;` (resolves to `src/render.rs`). `render.rs` is bin-only
and imports the library via `use particle_sim::{config::{Color, Config},
recording::Recording, sim::Sim};`.

## Camera & rendering

```rust
struct Camera { center_x: f32, center_y: f32, zoom: f32 } // zoom = px per world unit

impl Camera {
    fn new(cx: f32, cy: f32, zoom: f32) -> Self;      // default: center = grid/2, zoom = 1.0
    fn world_to_screen(&self, wx: f32, wy: f32, sw: f32, sh: f32) -> (f32, f32);
    fn pan_pixels(&mut self, dx: f32, dy: f32);        // screen px -> world shift
    fn zoom_by(&mut self, factor: f32);                // clamped to [0.01, 200.0]
}
```

- `world_to_screen`: `sx = (wx - center_x) * zoom + sw/2`, `sy = (wy - center_y) * zoom + sh/2`
  (world and screen Y both point down).
- `pan_pixels(dx, dy)`: `center_x += dx / zoom`, `center_y += dy / zoom` (camera-relative:
  the viewport follows the pressed key / drag direction).
- `zoom_by(f)`: `zoom = (zoom * f).clamp(0.01, 200.0)`.

**Toroidal wrapped copies** (pure, testable helpers):

```rust
fn viewport_world_rect(cam: &Camera, sw: f32, sh: f32) -> (f32, f32, f32, f32); // l,r,t,b
fn wrapped_copies(x: f32, y: f32, grid_x: f32, grid_y: f32, rect: (…)) -> Vec<(f32, f32)>;
```

`wrapped_copies` returns the 3×3 offsets `(x + k·grid_x, y + l·grid_y)`, `k,l ∈ {-1,0,1}`,
that fall inside `rect`, so particles render continuously across the seam. (Sufficient for
panning across seams; full multi-tile tiling at extreme zoom-out is out of scope.)

**Drawing** — `draw_scene` iterates `(color_index, x, y)` tuples, computes each particle's
wrapped copies, and draws a circle `r = max(particle_radius * zoom, 1.0)` in
`Color::from_hex(palette[idx].to_u32())` on a dark `clear_background`. A small HUD via
`draw_text` shows tick/frame, speed, and paused/running.

Shared shape:
```rust
fn draw_scene<I: Iterator<Item = (usize, f32, f32)>>(
    view: &View, particles: I, cam: &Camera,
);
struct View { palette: Vec<SimColor>, particle_radius: f32, grid_x: f32, grid_y: f32 }
```

## Interactive loop (`run`)

`render::run_interactive(cfg: Config, seed: u64, initial_speed: f32)`:

```
Window::new("Particle Sim", async move {
    let mut sim = Sim::new(cfg.clone(), seed);
    let mut cam = Camera::new(cfg.x_size/2, cfg.y_size/2, 1.0);
    let mut speed = initial_speed; let mut paused = false; let mut acc = 0.0f32;
    loop {
        handle_input(&mut cam, &mut speed, &mut paused); // sets quit flag
        if quit { break; }
        if !paused {
            acc += get_frame_time() * speed / cfg.dt;   // ticks owed this frame
            let n = (acc.floor() as u64).min(10_000);    // clamp burst after a stall
            acc -= n as f32;
            for _ in 0..n { sim.tick(); }
        }
        draw_scene(&view, sim.particles().iter().map(|p| (p.color_index as usize, p.x, p.y)), &cam);
        next_frame().await;
    }
});
```

- Real time = `1/dt` ticks per second; `speed` is a multiplier on that cadence. Tick order
  is unchanged, so a run stays reproducible at any speed.
- Read input **once per frame** at the top.

## Playback loop (`play`)

`render::run_playback(rec: Recording)`:

```
Window::new("Particle Sim", async move {
    let mut frame_idx = 0usize; let mut cam = …; let mut speed = 1.0; let mut paused = false; let mut acc = 0.0f32;
    loop {
        handle_input(…); if quit { break; }
        if !paused && !rec.frames.is_empty() {
            acc += get_frame_time() * speed / (rec.dt as f32); // rec.dt is f64
            let n = acc.floor() as usize; acc -= n as f32;
            frame_idx += n;
            if frame_idx >= rec.frames.len() { break; } // finished: close the window
        }
        draw current frame (or empty background if no frames);
        next_frame().await;
    }
});
```

## Controls (both loops)

| Key | Action |
|---|---|
| `Space` | toggle pause |
| `Equal` / `KpAdd` (i.e. `+`) | speed ×2 (clamp to `[1e-6, 1e6]`) |
| `Minus` / `KpSubtract` (i.e. `-`) | speed ÷2 |
| `W`/`A`/`S`/`D` or arrows (held) | pan at ~600 screen px/s |
| scroll wheel | `zoom_by(1.1f32.powf(wheel_y))` |
| `Q` / `Escape` | quit (break the loop) |

Window close button also exits.

## `main.rs` changes

- Add `mod render;`.
- `cmd_run`: keep `--headless` requires `--ticks`. Drop the "interactive not implemented"
  error. Branch: `--headless <file>` → record exactly as in M3; else →
  `render::run_interactive(cfg, seed, speed)` (ignore `--ticks`, per spec it's only
  meaningful for headless). Seed is resolved + printed before either branch (unchanged).
- `cmd_play`: read/validate the recording (unchanged), then `render::run_playback(rec)`.
- Delete `print_state` and the temporary text driver (headless recording is now the
  determinism check).

## Files

- New: `src/render.rs`.
- Changed: `src/main.rs`.

## Verification

```
cargo build
cargo test
cargo run -- run example.toml --seed 1          # window: moving particles
cargo run -- run example.toml --seed 1 --headless out.bin --ticks 100
cargo run -- play out.bin                       # window: replays the recording
```

Manually confirm in the window: particles move and wrap; `Space` pauses; `+`/`-` change
speed; WASD/arrows pan; scroll zooms; `Q`/`Esc` closes.

## Tests (in `src/render.rs` `#[cfg(test)]`, pure math only)

- `world_to_screen` at a known camera/zoom maps a world point to the expected screen point.
- `pan_pixels` moves the center by `dx/zoom`; `zoom_by` is clamped at `[0.01, 200.0]`.
- `viewport_world_rect` matches hand-computed bounds.
- `wrapped_copies`: a particle near the left seam with a viewport straddling the seam
  yields both the near and wrapped copies; a mid-grid particle yields a single copy.

## Definition of done

- `cargo build` and `cargo test` pass.
- `run` opens a window and simulates in real time; headless `run` still opens no window.
- `play` replays a recording with the same controls.
- All controls in the table work; the wrapped-copy rendering keeps the torus visually
  continuous while panning.

## Done (implementation notes)

- `macroquad::Window::new` (direct, not `#[macroquad::main]`) as planned — verified the
  0.4.16 API against the vendored sources (Window is `#[doc(hidden)]` but pub; not in the
  prelude, so `use macroquad::Window;`).
- Rendering: `draw_scene` reuses one scratch buffer via `push_wrapped_copies` so the hot
  path allocates nothing per particle; the standalone `wrapped_copies` (Vec-returning)
  form exists for the pure-math tests (`#[cfg_attr(not(test), allow(dead_code))]`).
- `run` ignores `--ticks` when not headless (spec: only meaningful for headless); the M2
  text driver (`print_state`) is deleted — headless recording is now the determinism
  check.
- Playback robustness: `Recording::read` doesn't validate `dt` (untrusted file data), so
  `run_playback` falls back to `dt = 1.0` for non-finite/≤0 dt, and the frame advance uses
  `saturating_add` (a corrupt tiny `dt` would otherwise overflow `frame_idx + n`). Both
  flagged as M3 read-side validation gaps for a future review.
- Default camera: center = grid/2, zoom = 1.0 px/unit (per plan); zoom clamped to
  [0.01, 200], speed to [1e-6, 1e6].
- **Pan direction fix (user test):** `pan_pixels` was originally `center -= dx/zoom`,
  which panned *opposite* to the pressed key (Up panned down, etc.). Changed to
  camera-relative `center += dx/zoom` (viewport follows the key); `handle_input` key
  signs unchanged.
- **Example config tweak (user test):** the point emitter at the exact grid center
  (rate 10) piled coincident zero-velocity particles into a prominent horizontal line
  via collision separation. `example.toml` now uses rate 2.0 at (3072, 1536) with an
  explanatory comment; the line still forms (inherent to a point emitter) but is 5×
  slower-growing and off-center.
- **Playback finish (user test):** playback originally *held* on the last frame until
  quit (per the sketch above); the user expects the app to **close when the recording
  ends**. The advance now breaks the loop at `frame_idx >= frame_count` (paused holds;
  the last frame still gets its normal display interval).

## Review fixes (adversarial review, all applied)

- **Blocking:** `config.rs::example_config_resolves` asserted the old `example.toml`
  source values; updated to the new (1536.0, 2.0). (My miss — the config tweak broke a
  test that wasn't re-run.)
- **Camera wrap (major):** `Camera` now holds `grid_x`/`grid_y` and `pan_pixels` wraps
  the center into `[0, grid)` per axis (`rem_euclid`). Previously the center could
  drift unboundedly, so particles vanished when panning ≥ ~2 tiles from their home tile
  (the 3×3 wrapped-copy loop only covers ±1 tile). With the wrap, unbounded panning is
  continuous; only extreme zoom-out (viewport wider than ~2 tiles) remains out of
  scope, as documented on `push_wrapped_copies`.
- **`sanitize_speed`:** `--speed` (clap accepts `nan`/`inf`/`0`) is clamped to
  `[1e-6, 1e6]` at entry; non-finite → 1.0 (NaN would otherwise freeze the sim
  forever — it survives `clamp`).
- **`sanitize_dt`:** the playback `dt` guard now validates the **f32 after the
  f64→f32 cast** (finite f64 1e300 → f32 `inf` froze playback; 1e-300 → 0.0 spun to
  the end).
- **f64 accumulator + `ticks_owed`:** `acc` is now f64 and the advance math is a
  testable helper; the f32 accumulator could not drain a large backlog at max speed
  (~2.6 h in), freezing the sim at the 10k/frame cap.
- **Read-side validation (M3 gap, now closed):** `Recording::read` rejects
  non-finite/≤0 `dt`, zero `grid_x`/`grid_y`, and non-finite/≤0 `particle_radius`
  (`InvalidData`) — corrupt files can no longer reach `draw_scene` with degenerate
  geometry. `sanitize_dt` stays as defense for the f32 cast overflow.
- **`zoom_by` ignores non-finite factors** (NaN can no longer poison `zoom`).
- New tests: pan direction end-to-end, pan wraps center, pan-any-distance visibility,
  seam/corner wrapped copies with distinctness, zoom NaN safety, viewport finiteness
  at zoom bounds, `sanitize_speed`/`sanitize_dt`/`ticks_owed`, and three new recording
  rejection tests (dt/grid/radius).
