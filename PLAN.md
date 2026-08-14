# Particle Sim — Implementation Plan

High-level plan for building the system described in `REQUIREMENTS.md`. This file
records the major technical decisions and breaks the work into **small milestones**.
Every milestone leaves the project **compiling and runnable**, so progress is validated
at each step.

Each milestone will later be expanded into its own plan file under `plans/`
(`plans/m0-<slug>.md`, `plans/m1-<slug>.md`, …) with concrete steps and code-level
detail before implementation starts. When every milestone is done, the system fully
complies with the requirements.

---

## 1. Major decisions (locked)

| Topic | Decision | Rationale |
|---|---|---|
| Crate layout | Single crate, `lib.rs` (core) + `main.rs` (CLI + rendering). | Core logic is testable and free of rendering deps; headless reuses the exact same tick code as interactive. |
| CLI | `clap` (derive). | Standard, declarative, easy `--help`. |
| Config | `serde` + `toml`. | Maps 1:1 to the TOML schema. |
| Rendering | `macroquad`. | Simple window/input/draw API and supports a `wasm` target (nice-to-have). |
| PRNG | `rand` + `rand_chacha` (`ChaCha8Rng`), seeded from the u64 seed. | Deterministic and reproducible across runs/versions. |
| Color | `u32` RGB (`0xRRGGBB`); hex parsed once to a palette index. | Compact and fast; matches the recording format. |
| Neighbor lookup | Hand-rolled uniform spatial-hash grid, rebuilt every tick, cell size = `interaction_radius_max`. | Covers the largest possible per-pair cutoff; avoids O(n²). M5: flat counting-sort layout (`counts`/`offsets`/`indices`) reused across ticks — the hot path allocates nothing per tick. |
| Determinism | Particles stored in a `Vec` and iterated by stable id; no `HashMap` iteration order or wall-clock used for anything that affects state. | Required for seed reproducibility. |
| Headless vs interactive | One shared `tick()` function. Headless just runs it N times and records; interactive runs it on a timer. | Guarantees identical results in both modes. |

Physics model (from the requirements): continuous position + velocity, fixed `dt`,
toroidal wrap, attraction cutoff `interaction_radius_max * |attraction|`, collision =
stop + separate, transformations = mutual touch within `2 * particle_radius`.

## 2. Module layout (target)

```
src/
  main.rs        CLI parsing, run/play dispatch, rendering (macroquad)
  lib.rs         re-exports, shared constants
  config.rs      config.toml loading + validation (serde types, hex parsing)
  sim.rs         World state, tick(), spatial hash, forces, wrap, collide, transform
  recording.rs   binary recording write/read (PTS1 format)
  rng.rs         seeded PRNG wrapper
example.toml     a complete sample config used for manual verification and tests
```

## 3. Data model (target)

- **Palette**: `Vec<u32>` of colors; `color_index` = position. Config hex strings map to indices.
- **Particle**: `{ id, color_index, x, y, vx, vy }` — floats for position/velocity.
- **Attraction**: precomputed at startup as a `color_a × color_b` table of
  `{ attraction, cutoff }`; missing pairs are `0` (no force).
- **Transformation**: list of `{ result_color, ingredients: [(color, quantity), …] }`.
- **Source**: `{ color_index, x, y, rate, accumulator }`.

## 4. Milestones

Each milestone compiles and runs. The "Verify" line is the manual check; unit tests are
added alongside each milestone's logic.

### M0 — Skeleton & CLI
- Set up the crate, add all dependencies, create the module files (stubs).
- Implement the CLI: `run <config.toml>` and `play <file>` subcommands with every flag
  from the spec (`--seed`, `--speed`, `--headless`, `--ticks`). `run`/`play` print what
  they would do and exit cleanly.
- **Verify**: `cargo build`, `cargo run -- --help`, `cargo run -- run --help`,
  `cargo run -- play --help`.

### M1 — Config loading & validation
- Implement `config.rs`: full TOML schema, hex parsing, defaults, and clear errors for
  invalid/unknown values (bad hex, out-of-range attraction, references to undefined
  colors).
- Add `example.toml` (the sample from the requirements, extended with `count`/`sources`).
- `run <config>` loads and prints a human-readable summary of the parsed config, then exits.
- **Verify**: `cargo run -- run example.toml` prints the summary; a deliberately broken
  config produces a useful error; `cargo test`.

### M2 — Core simulation (deterministic, text output)
- Implement `sim.rs` + `rng.rs`: initial random placement, sources, forces (spatial hash
  + per-pair cutoff), integrate, wrap, collide, transform — in the fixed tick order.
- Note: `Config.attraction` stores raw strengths only; the per-pair cutoff
  (`interaction_radius_max * |attraction|`, REQUIREMENTS §2.2) is derived in `sim.rs`
  at startup.
- Headless driver (no binary yet): `run config.toml --seed N --ticks K` prints the
  per-tick particle states as text and exits.
- Unit tests: wrapping, cutoff math, collision stop/separate, transformation, and
  **determinism** (two runs, same seed → byte-identical state).
- **Verify**: `cargo run -- run example.toml --seed 1 --ticks 10` runs twice and prints
  identical states; `cargo test`.

### M3 — Binary recording + playback
- Implement `recording.rs`: write/read the `PTS1` format (header, palette, per-tick
  `(color_index, x, y)`).
- Note: the PTS1 header stores `dt` as f64 (REQUIREMENTS §5) while `Config.dt` is f32;
  write `dt as f64` when recording.
- Note: frames record the palette `color_index` (plus x, y), not the hex string the M2
  text driver prints — `play` needs indices to index the recorded palette.
- Wire `--headless <file>`: run `--ticks` ticks and write the recording.
- `play <file>` reads and validates a recording (prints header/summary for now).
- Round-trip test: write → read → identical.
- **Verify**: `cargo run -- run example.toml --seed 1 --headless out.bin --ticks 100`;
  `cargo run -- play out.bin` prints a valid summary; `cargo test`.
- **Done (2025):** `--ticks N` writes exactly N frames; the initial state (before any
  tick) is not stored. Hand-rolled little-endian I/O, no `byteorder`. Read-time guards
  (`InvalidData`): bad magic, version != 1, `tick_count > 10_000_000`, `palette_len` of 0
  or > 65536 (u16 color index), palette entry with a set top byte, per-frame
  `count > 100_000_000`, particle `color_index >= palette_len`; write rejects palettes
  > 65536 entries and frames > u32::MAX particles. `read` does **not** `with_capacity`
  on the frames Vec (unvalidated `tick_count` is file data) and reserves at most 4096
  per frame (a corrupt `count` can no longer trigger a multi-GB allocation). `play`
  prints version/seed/dt/grid/radius/palette/ticks + first/last frame counts; window
  replay is M4.
- **Review hardening (adversarial review, all applied):** palette > 65536 is now
  rejected at **config load** (new validation rule 12, checked before the O(n²)
  attraction matrix) rather than only on write — this also removes the CLI clobber
  scenario where `File::create` truncated an existing output before `write` failed.
  Added a golden-bytes layout pin test plus boundary/truncation/corruption tests; see
  `plans/m3-binary-recording.md` § "Review fixes".

### M4 — Interactive rendering, camera, controls
- Implement `main.rs` rendering with `macroquad`: draw particles, camera pan/zoom,
  pause/speed keys, real-time + `--speed`.
- `run` without `--headless` opens the window and runs until quit.
- `play <file>` replays the recording in the window with the same controls.
- **Verify**: `cargo run -- run example.toml --seed 1` shows moving particles;
  `cargo run -- play out.bin` replays; camera/keys work; `cargo test`.
- **Done (2025):** `src/render.rs` (bin module) with `Camera` (grid-wrapped panning),
  `viewport_world_rect`, `wrapped_copies`/`push_wrapped_copies` (torus-seam rendering,
  tested), `View`, `draw_scene`, `handle_input`, `run_interactive`, `run_playback`.
  Uses `macroquad::Window::new` directly (not the macro — headless must skip the
  window). `run` ignores `--ticks` when not headless; the M2 text driver is deleted.
  Playback **closes the window when the recording ends** (paused holds). Review
  hardening: read-side validation of `dt`/grid/radius (M3 gap closed), f64 tick
  accumulator, `--speed`/`dt` sanitizers, camera-wrap fix for long pans; see
  `plans/m4-interactive-rendering.md` § "Review fixes".

### M5 — Performance & final compliance
- Tune the hot loop for ~100k+ particles (buffer reuse, release build); confirm the
  spatial hash avoids O(n²).
- Note: `transform()` currently scans particles linearly per ingredient copy (the M2 plan
  permitted an "equivalent neighbor scan"); revisit with the spatial hash if profiling
  shows it in M5.
- Optional: `wasm` browser build of the renderer (nice-to-have only).
- Walk the full acceptance checklist in `REQUIREMENTS.md` §9.
- **Verify**: `cargo build --release`; run at the target particle count at real time;
  every acceptance item checked.
- **Done (2025):** `perf.toml` (100k particles) added; measured 6.3 → 10.1 ticks/sec
  (1.6×). Hot path now allocates nothing per tick: reused force-accumulator and
  collision-pair buffers, and a flat counting-sort spatial hash (`counts`/`offsets`/
  `indices`, reused across ticks) replacing `Vec<Vec<u32>>` — pair order, and therefore
  every float result, bit-for-bit identical to M4 (pinned by a pre-change golden
  recording + `cmp`). Branch-form `wrap_delta` (no f32 division, bit-identical) and a
  per-particle cell cache in the hash rebuild were added to actually reach the
  real-time target. `[profile.release]` now sets `lto = "thin"`, `codegen-units = 1`.
  New tests: hash-reuse equivalence/resize tests + an `#[ignore]`d
  `bench_ticks_per_second`. All §9 acceptance items checked. wasm: the core lib
  compiles for `wasm32-unknown-unknown` via a target-scoped getrandom `wasm_js`
  override (`[target.wasm32-unknown-unknown.dependencies]` in `Cargo.toml`);
  `examples/wasm_demo.rs` + `index.html` deliver a canvas browser demo of the
  core (verified in Node: wasm output is bit-for-bit identical to native). The
  macroquad-in-browser app remains a follow-up. See
  `plans/m5-performance-compliance.md`.

## 5. Conventions

- **Each milestone is a checkpoint**: the project must `cargo build` (ideally `cargo test`)
  cleanly and the milestone's "Verify" command must work before moving on.
- **Add dependencies with `cargo add`** (e.g. `cargo add clap --features derive`) so we
  always pull the latest version. Only edit `Cargo.toml` by hand when `cargo add` can't
  express something (e.g. `[profile.release]` settings, workspace metadata).
- One detailed `plans/m<k>-<slug>.md` is written per milestone before implementing it; it
  can add steps but must not silently change decisions recorded here.
- "Done" means: milestone behavior works, its tests pass, and nothing from an earlier
  milestone regressed.

## 6. Definition of done (whole project)

All acceptance criteria in `REQUIREMENTS.md` §9 pass, including determinism, headless
recording + identical playback, camera/speed controls, and the performance target.
