# AGENTS.md — Working on particle-sim

Guidance for an agent (or any editor) modifying this repository. Human-facing docs are in
[`README.md`](README.md); the full design and decision log is in
[`ARCHITECTURE.md`](ARCHITECTURE.md). Read both before making non-trivial changes.

## What this is

A deterministic 2D particle simulator in Rust: colored particles attract/repel, collide,
and transform; configured by TOML; runnable live (macroquad window), headless (binary
recording), and in the browser (wasm). Single crate, edition 2024, `lib` + `bin` +
`example`.

## Commands

```sh
cargo build                      # debug
cargo build --release            # production (LTO on)
cargo test                       # full suite (fast; no display needed)
cargo test --release -- --ignored bench_ticks_per_second   # 100k-particle benchmark
cargo run -- run example.toml                    # live window
cargo run -- run example.toml --seed 42 --headless out.bin --ticks 1000
cargo run -- play out.bin
cargo run --release --example bench -- 200 perf.toml collide.toml emit_transform.toml
```

The wasm demo (headless core only):

```sh
cargo build --release --target wasm32-unknown-unknown --example wasm_demo
wasm-bindgen --target web --out-dir . target/wasm32-unknown-unknown/release/examples/wasm_demo.wasm
python3 -m http.server   # open index.html
```

## Repo map

| Path | Responsibility |
|---|---|
| `src/lib.rs` | Re-exports `config`, `recording`, `rng`, `sim`. |
| `src/config.rs` | TOML → validated `Config` (serde + toml). Private `Raw*` serde structs → `Config::resolve`. |
| `src/sim.rs` | `Sim` + `Particle`, the `tick()` pipeline, physics helpers, `SpatialHash` (two instances: force-sized + touch-sized). |
| `src/recording.rs` | `PTS1` binary `Recording` write/read. |
| `src/rng.rs` | `Rng(ChaCha8Rng)` seeded wrapper. |
| `src/main.rs` | clap CLI (`run`/`play`) + dispatch. `mod render;`. |
| `src/render.rs` | macroquad window: `Camera`, drawing, `run_interactive`, `run_playback`. |
| `examples/wasm_demo.rs` | wasm-bindgen exports over the core (`new_sim`, `tick`, `snapshot`, …). |
| `examples/bench.rs` | Benchmark harness (`bench <ticks> <config.toml>...`), fixed seed 1. |
| `index.html` | Browser demo page. |
| `example.toml`, `perf.toml`, `collide.toml`, `emit_transform.toml` | Demo config; benchmark workloads (force / collision / emit+transform heavy). |
| `plan.md` | Milestone plan(s) + measured baseline/after tables (threading; collision-scaled hash + force sqrt skip + parallel collision detection). |

`src/render.rs` is part of the **binary**, not the library: `main.rs` declares
`mod render;` and it `use`s the library crate as `particle_sim::…`. The library itself has
no rendering or CLI dependencies.

## Non-negotiables

Breaking any of these breaks the product's core promise. Tests encode most of them.

1. **Determinism is sacred.** Same config **including `workers`** + seed → byte-identical
   particle states at every tick, live or headless, any speed, any machine. The only
   randomness is `Rng` (seeded `ChaCha8Rng`) used in `Sim::new` for initial placement.
   - Particles live in a `Vec` in **stable id order** (ids only increase). Never reorder
     them except the documented `transform` removal.
   - Never iterate a `HashMap`/`HashSet` to decide state. Use only as a lookup keyed by
     `Color`/indices.
   - Never use wall-clock time, thread scheduling, or OS entropy for anything that affects
     particle state. (`main.rs` uses `rand::random()` only to *pick* the seed, which is
     printed; the sim itself takes the seed as input.)
   - The force step applies **equal-and-opposite** forces and processes each unordered pair
     `(i, j)`, `j > i`, exactly once. Floating-point addition is order-sensitive, so the
     **pair iteration order must stay fixed** (see the spatial-hash tests).
2. **The tick order is fixed** and must not change: `emit → forces → integrate → wrap →
   collide → transform` (see `Sim::tick`). Changing it changes every recording.
3. **Parallelize only across disjoint output buffers + a fixed chunk-index reduction.**
   The force step is chunked into `cfg.workers` contiguous index ranges; each chunk writes
   its **own** accumulator (`force_accs[k]`, disjoint) and runs the same inner pair order,
   then the buffers are folded **in chunk order** (`accs[0] += accs[1] += …`). This is
   deterministic by construction: parallel vs. serial execution of the chunks is
   bit-identical (`parallel_equals_serial_chunks` pins it), so the result never depends on
   rayon's pool size or scheduling.
   - `W` must come from `cfg.workers` — **never** from rayon's auto-split
     (`par_iter`/`par_chunks` over an accumulator), `num_cpus`, or the pool size. Auto-split
     would size the split to the machine and reintroduce machine dependence.
   - **`workers = 1` must stay bit-identical to the canonical serial decomposition**
     (`workers_1_is_bit_identical_to_prerefactor` pins the golden state). One chunk, one
     buffer, no fold.
   - `integrate`/`wrap` may use `par_iter_mut` (per-particle, order-independent); `emit`,
     `transform`, and the spatial-hash rebuild stay serial. `collide` is split: **detection
     runs over the same chunks** (each chunk appends the touching pairs whose smaller index
     is in its range to its **own** buffer) and **resolution stays serial, iterating the
     buffers in chunk order** — chunk-order iteration reproduces the serial scan's pair
     sequence exactly (`collision_detection_parallel_equals_serial` pins it).
   - **Collision uses its own touch-sized spatial hash** (`collide_hash`, cell =
     `max(2·particle_radius, max(x_size, y_size) / 512)`); forces keeps the
     interaction-radius-sized `hash` (`cell_size()`). Never scan the force hash for
     collisions — its cell is ~20× too big on force-heavy configs; keep the two grids
     separate so neither reallocates when the other's cell size differs.
   - Changing `workers` changes the output for configs with attraction (f32 addition is
     non-associative); it is part of the determinism tuple. Configs without attraction are
     unaffected.
4. **`wrap_delta`'s convention is pinned by tests.** `wrap_delta(dx, size)` returns the
   shortest signed toroidal delta in `(-size/2, size/2]`, and `wrap_delta(-half) == +half`.
   Its branch-based form in `sim.rs` is deliberately bit-identical to the old
   `rem_euclid` version (one conditional add, no f32 division). Don't "simplify" it without
   running `wrap_delta_edge_cases`.
5. **The spatial hash must preserve pair order.** `SpatialHash::rebuild` reuses buffers and
   must produce the exact same pair sequence as a fresh build
   (`spatial_hash_rebuild_matches_fresh_build` pins this). Cell index lists are kept in
   ascending particle-index order.
6. **Recording format is versioned.** `recording::VERSION` is `1`. If you change the
   layout, bump the version and update `read` to reject old versions (and update the
   golden-byte test). `read` already validates: magic, version, tick/palette/frame caps,
   palette top byte, and `color_index < palette.len()`.
7. **`Color` is `u32` `0xRRGGBB`** (top byte always zero) — `to_u32`/`from_u32` enforce
   it. Recording palette entries and the renderer rely on this.

## Dependencies

Add crates with `cargo add` (latest version), per project convention. The only sanctioned
hand-edits to `Cargo.toml` are `[profile.release]` and `[target.*]` settings (e.g. the
`getrandom` wasm backend). Current set: `clap` (derive), `macroquad`, `rand`,
`rand_chacha`, `rayon`, `serde` (derive), `toml`; dev-dep `wasm-bindgen` (wasm example
only).

## Gotchas

- **Window creation:** use `macroquad::Window::new(...)` directly in `render.rs`, **not**
  `#[macroquad::main]` — the attribute always opens a window, but headless `run` must not.
  `Window::new` blocks until its future returns, then quits.
- **`Color` name clash:** `config::Color` vs `macroquad::prelude::Color`. `render.rs`
  aliases it (`Color as SimColor`) and converts with `Color::from_hex(sim_color.to_u32())`.
- **wasm build:** the binary (clap + `std::fs` + macroquad) is *not* the wasm target. The
  browser demo is the **headless core** via `examples/wasm_demo.rs`. `getrandom` needs the
  `wasm_js` backend (set in `[target.wasm32-unknown-unknown.dependencies]`); the demo never
  calls OS entropy because seeds are explicit.
- **`rand` 0.10 API:** `RngExt` is the extension trait (`random_range`, `random`);
  `SeedableRng` is re-exported from `rand`. `rand::random()` is for seed *generation* only.
- **Recording stores no velocity/id** — only `(color_index, x, y)` per particle, and `dt`
  is widened to `f64`. `push_frame` snapshots `Sim::particles()` in id order.
- **Config validation** (in `Config::resolve`, private): at least one `[[particles]]`;
  colors unique; attraction in `[-1,1]`; sources/attractions/transformations may only
  reference defined colors; symmetric attraction "first rule wins"; `rate >= 0`;
  transformation quantities `>= 1` and non-empty ingredient list. Add new validation there
  plus a test, not in `main.rs`.
- **Headless CLI invariant:** `--headless` requires `--ticks`. `--ticks` is ignored in
  interactive mode (it only means "how many ticks to simulate" for headless).
- **The benchmark test is `#[ignore]`d** and self-contained (mirrors `perf.toml`), so it
  never depends on the working directory.

## Testing

- Keep the library unit-testable without a window. `render.rs` tests only its pure math
  (`Camera`, `viewport_world_rect`, `wrapped_copies`, `sanitize_*`, `ticks_owed`).
- Physics is tested through `Sim` with hand-built configs and direct particle tweaks
  (tests live inside each module's `#[cfg(test)]` and can touch private fields).
- Recording tests include golden-byte and truncation/robustness cases; extend them, don't
  loosen them, when changing the format.

## Where to look for a task

- "Why does the sim do X?" → `src/sim.rs` tick steps + `ARCHITECTURE.md` §"Simulation
  pipeline".
- "How do I add a config option?" → `src/config.rs` (`Raw*` struct + `resolve` +
  `Display`), then consume it in `sim.rs`; update `README.md` schema and a test.
- "How do I change rendering/controls?" → `src/render.rs` only.
- "How do I change the recording?" → `src/recording.rs` (+ bump `VERSION`).
