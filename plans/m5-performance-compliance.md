# M5 — Performance & Final Compliance

## Objective

Make the hot loop fast enough for the ~100k-particle target from `REQUIREMENTS.md` §6,
then walk the full acceptance checklist (§9) and confirm every milestone's guarantees
hold. wasm (a "plus" in §8) is an optional stretch goal and does not block completion.

## Scope

In:
- Remove per-tick allocations in the force/collide hot path.
- Reusable flat spatial hash (counting sort) instead of `Vec<Vec<u32>>` rebuilt each tick.
- `[profile.release]` tuning in `Cargo.toml`.
- A reproducible `perf.toml` and a measured ticks/sec number.
- Full acceptance walkthrough.

Out:
- Multithreading (rayon etc.) — the force step is an equal-and-opposite accumulation, and
  naive parallelization would break byte-determinism. The target is reachable
  single-threaded. No new dependencies.
- Any physics/format/CLI behavior change.

## Baseline first

Before optimizing, measure so the effect is visible:

```
cargo build --release
time cargo run --release -- run perf.toml --seed 1 --headless /dev/null --ticks 500
```

(`/dev/null` works on macOS; a temp file is fine too.) If sim-only throughput is wanted,
add an `#[ignore]`d test in `sim.rs` that runs ~60 ticks on the 100k config and prints
elapsed + ticks/sec:

```
cargo test --release -- --ignored bench_ticks_per_second
```

Record the baseline number before changing anything.

### Measured results (before → after)

```
BASELINE  (old code, old profile)                   79.48 s / 500 ticks =  6.3 ticks/sec
AFTER A–C (reused acc + flat hash + profile)        75.93 s / 500 ticks =  6.6 ticks/sec
AFTER + wrap_delta/cell-cache micro-opts            49.61 s / 500 ticks = 10.1 ticks/sec
Bench test (release, sim-only, 60 ticks, 100k)      98.97 ms/tick       = 10.1 ticks/sec
```

The first measurement (87.5 s) was discarded: it ran concurrently with the
golden-cmp and determinism jobs; the number above is a clean, uncontended run.

Two extra optimizations were needed to hit the ≥ 10 ticks/sec real-time target
(after A–C the flat hash removed allocation but the ~30M pair evaluations per
tick were dominated by `wrap_delta`'s f32 `rem_euclid` division):

1. **Branch-form `wrap_delta`**: for inputs in `(-size, size)` (always true for
   position differences), `rem_euclid` reduces to one conditional add — bit
   identical, no division. Domain is documented on the function.
2. **Per-particle cell cache** in `SpatialHash::rebuild`: the count pass stores
   each particle's flat cell index in a reused `cells: Vec<u32>`; the fill pass
   reuses it instead of recomputing two divisions per particle.

Both are provably bit-for-bit identical: the pre-change golden recording
(`/tmp/m5-before.bin`) `cmp`s identical after every optimization step
("GOLDEN MATCH: optimization is bit-for-bit identical" / "GOLDEN STILL MATCHES").

Determinism re-verified on the 100k config: two same-seed headless runs
byte-identical (`cmp /tmp/det-a.bin /tmp/det-b.bin` → OK). Seed reproduction
(§9 item 2) verified: a run without `--seed` prints its seed and re-running
with it produces a byte-identical recording.

## Implementation notes (M5, all applied)

- **A. Force accumulator reused**: `Sim` now owns `force_acc: Vec<(f32, f32)>`;
  each tick does `resize(n)` + `fill((0.0, 0.0))` instead of a fresh `Vec`.
- **B. Flat counting-sort spatial hash**: `SpatialHash` is now
  `{nx, ny, cell_size, counts, offsets, indices}` with `rebuild()` (count →
  prefix-sum → fill, reusing `counts` as insertion cursors; buffers resize only
  when the grid/cell size changes) and the same `for_each_pair` (3×3 modular
  scan, `j > i`, O(n²) fallback when `nx < 3 || ny < 3`). Per-cell lists stay in
  ascending particle-index order, so pair order — and therefore float
  accumulation order — is identical to the old `Vec<Vec<u32>>`. The sim reuses
  one instance (`Sim.hash`) for both forces and collide; `SpatialHash::build`
  survives as a `#[cfg(test)]` convenience so the M2 hash tests pass unchanged.
- **Collide pair buffer reused**: `Sim.collide_pairs` replaces the per-tick
  `Vec<(usize, usize)>` (also in the force/collide hot path).
- **C. Release profile**: `[profile.release] lto = "thin"`, `codegen-units = 1`.
- **New tests**: `spatial_hash_rebuild_matches_fresh_build`,
  `spatial_hash_reuse_survives_resizes` (fresh vs reused, resize + fallback
  paths), and an `#[ignore]`d `bench_ticks_per_second` bench test.
- **Determinism**: re-verified after A–C (see §"Optimizations, D" and the
  golden-cmp result below).
- **Beyond the plan (all bit-identical, still in scope "hot path")**:
  branch-form `wrap_delta` (no f32 division) and a per-particle cell cache in
  `SpatialHash::rebuild` — without these, A–C alone left the sim at 6.6
  ticks/sec, below the real-time target.

## Final compliance walkthrough (`REQUIREMENTS.md` §9) — all checked

- [x] `run example.toml --seed 1` opens a window, particles move (M4; release
      smoke-tested alive after 5 s).
- [x] Omitted `--seed` prints a generated seed; `run --seed <that>` reproduces
      the run (headless `cmp` byte-identical).
- [x] Attraction, repulsion, collision, wrapping, transformations behave per
      §2–§3 (M2 tests, 78 passing).
- [x] `--headless out.bin --ticks N` produces a valid recording; `play out.bin`
      replays it (M3/M4; release smoke-tested).
- [x] Camera pan/zoom, pause, speed up/down work (M4, user-tested).
- [x] Performance meets §6 at ~100k particles: 10.1 ticks/sec = real time at
      `dt = 0.1` (baseline 6.3 → 10.1, 1.6×; bit-for-bit identical output).
- [x] `cargo test` (96 tests: 78 lib + 17 render + 1 ignored bench), `cargo
      build --release`, clippy `-D warnings`, and `fmt --check` all pass.

## wasm check — unblocked via getrandom `wasm_js` (core lib compiles)

`rustup target add wasm32-unknown-unknown`, then `cargo build --target
wasm32-unknown-unknown --lib` initially failed: `rand` pulls in `getrandom`
(0.4.3), which has no `wasm32-unknown-unknown` backend without an explicit
feature. Fixed in `Cargo.toml` with a target-scoped override (per user
suggestion, version matched to the tree's 0.4.3):

```toml
[target.wasm32-unknown-unknown.dependencies]
getrandom = { version = "0.4", features = ["wasm_js"] }
```

`wasm_js` (getrandom 0.4, backed by wasm-bindgen + js-sys →
`crypto.getRandomValues`) is enabled **only for that target**, so the native
build is untouched. The core lib now compiles cleanly for wasm
(`libparticle_sim.rlib` produced; macroquad also compiles, which bodes well
for a future browser demo).

**Browser demo delivered (same milestone):** `examples/wasm_demo.rs` exposes
the core sim to JS via wasm-bindgen (`new_sim`, `tick`, `snapshot`,
`particle_count`, `grid`, `palette`, `run_deterministic_check`), and
`index.html` renders it on a plain 2D canvas (drag-pan, wheel-zoom, pause,
speed, seed, config selector, determinism check, keyboard shortcuts mirroring
the native app). Build + glue:

```text
cargo build --release --target wasm32-unknown-unknown --example wasm_demo
wasm-bindgen --target web --out-dir . \
  /Users/clemento/Dev/cargo-target/wasm32-unknown-unknown/release/examples/wasm_demo.wasm
# then serve the repo root: python3 -m http.server
```

Verified headlessly in Node (same wasm, `--target nodejs` glue): all API
checks pass, and **the wasm core is bit-for-bit identical to the native
release build** — example.toml seed 1, 200 ticks → 3400 particles, every
color/x/y exactly equal to the native golden recording. The remaining piece
(the macroquad-in-browser app — miniquad shell, config-from-string entry) is
still a separate follow-up, not part of M5.

## Optimizations (in order)

### A. Reuse the force-accumulator buffer

`Sim::forces` allocates `vec![(0.0, 0.0); n]` every tick. Move the buffer into `Sim` as a
field; each tick `resize(n)` then `fill((0.0, 0.0))`. Same values, no per-tick allocation
after warm-up. (Optional micro-opt: two `Vec<f32>` `ax`/`ay` instead of a tuple vec.)

### B. Reusable flat spatial hash

`SpatialHash::build` allocates `Vec<Vec<u32>>` (one Vec per cell) every tick, twice per
tick (forces + collide). Replace with a flat counting-sort structure, reused across ticks:

```rust
struct SpatialHash {
    nx: u32, ny: u32, cell_size: f32,
    counts: Vec<u32>,   // nx*ny
    offsets: Vec<u32>,  // nx*ny + 1 (prefix sums)
    indices: Vec<u32>,  // len == particles, grouped by cell, in particle-index order
}
impl SpatialHash {
    fn rebuild(&mut self, particles: &[Particle], x_size: u32, y_size: u32, cell_size: f32);
}
```

- `rebuild` recomputes `nx`/`ny` only if `cell_size`/grid changed (resize buffers once,
  otherwise just zero `counts`), counts particles per cell, prefix-sums into `offsets`,
  then fills `indices` by scanning particles in index order (so each cell's list stays in
  ascending particle-index order).
- `for_each_pair` keeps **identical semantics**: iterate particles in order; for each,
  walk its modular 3×3 cells in the same `dy=-1..=1`/`dx=-1..=1` order and yield `j > i`;
  keep the O(n²) fallback when `nx < 3 || ny < 3`.
- Preserving this exact pair order means the optimized build reproduces the same
  floating-point results as the current one (float accumulation order is unchanged), on
  top of staying deterministic. The existing `SpatialHash` tests
  (`spatial_hash_pairs_are_duplicate_free`, `spatial_hash_finds_cross_cell_and_seam_pairs`)
  must pass unchanged.

Store the hash in `Sim` and call `rebuild` from `forces` and `collide` (the two points
that need a hash; `transform` already early-returns when there are no rules, so its linear
scan is left as-is).

### C. Release profile tuning

Hand-edit `Cargo.toml` (allowed for profile settings per `PLAN.md` §5):

```toml
[profile.release]
lto = "thin"
codegen-units = 1
```

Re-run the baseline measurement after A–C and record the new ticks/sec.

### D. Preserve determinism

After A–C, re-verify:

```
cargo run --release -- run example.toml --seed 1 --headless a.bin --ticks 100
cargo run --release -- run example.toml --seed 1 --headless b.bin --ticks 100
cmp a.bin b.bin    # must be identical
cargo test
```

Do **not** change `wrap_delta`'s behavior (its `-half → +half` convention is pinned by
`wrap_delta_edge_cases` and is not the bottleneck).

## `perf.toml`

```toml
x_size = 6144
y_size = 6144
dt = 0.1
particle_radius = 2.0
interaction_radius_max = 80.0
force_scale = 1.0

[[particles]]
color = "#1908ab"
count = 40000

[[particles]]
color = "#458ee7"
count = 40000

[[particles]]
color = "#b0fb65"
count = 20000

[[particles-attraction]]
particle_a = "#1908ab"
particle_b = "#b0fb65"
attraction = 0.98

[[particles-attraction]]
particle_a = "#1908ab"
particle_b = "#458ee7"
attraction = -0.5

[[particles-attraction]]
particle_a = "#458ee7"
particle_b = "#b0fb65"
attraction = 0.3
```

100k particles, no sources/transformations (keeps the count stable and exercises the
force + collide hot path). Expected: comfortably ≥ 10 ticks/sec in release, single thread.

## Final compliance walkthrough (`REQUIREMENTS.md` §9)

All seven acceptance items are checked — see "Final compliance walkthrough
(REQUIREMENTS.md §9) — all checked" under §Measured results above.

## Optional stretch: wasm (does not block M5)

The sim core is mostly wasm-ready, but two things make a browser build non-trivial:
(1) `rand::random` (used only in `main.rs` for seed generation) pulls in OS entropy, and
(2) there is no browser entry point (the binary assumes clap + files). Bounded check:

```
rustup target add wasm32-unknown-unknown
cargo build --target wasm32-unknown-unknown --lib
```

- If `--lib` builds, document that `config`/`sim`/`recording`/`rng` compile for wasm.
- **Outcome:** it builds after adding the `[target.wasm32-unknown-unknown.dependencies]`
  getrandom `wasm_js` override (see "wasm check — unblocked" above). The full browser
  demo (JS glue, config-from-string entry, macroquad wasm shell) is a separate follow-up
  milestone, not part of M5.

## Files

- Changed: `src/sim.rs` (acc reuse + flat spatial hash), `Cargo.toml`
  (`[profile.release]`).
- New: `perf.toml`.
- Optional: `#[ignore]`d bench test in `src/sim.rs`.

## Definition of done

- `cargo build --release` and `cargo test` pass.
- A recorded before/after ticks/sec number for `perf.toml` is captured, and release runs
  hit the ~100k real-time target.
- Determinism re-verified (two same-seed headless runs byte-identical).
- Every §9 acceptance item above is checked, and the wasm check is either done or
  documented as a follow-up.
