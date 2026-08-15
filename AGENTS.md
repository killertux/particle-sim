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
| `src/lib.rs` | Re-exports `config`, `generate`, `recording`, `rng`, `sim`. |
| `src/config.rs` | TOML → validated `Config` (serde + toml). `pub(crate)` `Raw*` serde structs (also `Serialize`d) → `Config::resolve`. |
| `src/generate.rs` | Random config generator (`gen`): seeded backbone-chain construction + fixpoint self-verify guaranteeing reachability (G1) / extinction (G2) / mass-decreasing chemistry (G3). |
| `src/sim.rs` | `Sim` + `Particle`, the `tick()` pipeline, physics helpers, `SpatialHash` (two instances: force-sized + touch-sized). |
| `src/recording.rs` | `PTS1` binary `Recording` write/read. |
| `src/rng.rs` | `Rng(ChaCha8Rng)` seeded wrapper. |
| `src/main.rs` | clap CLI (`run`/`play`/`gen`) + dispatch. `mod render;`. |
| `src/render.rs` | macroquad window: `Camera`, drawing, `run_interactive`, `run_playback`. |
| `examples/wasm_demo.rs` | wasm-bindgen exports over the core (`new_sim`, `tick`, `snapshot`, …). |
| `examples/bench.rs` | Benchmark harness (`bench <ticks> <config.toml>...`), fixed seed 1. |
| `index.html` | Browser demo page. |
| `example.toml`, `perf.toml`, `collide.toml`, `emit_transform.toml` | Demo config; benchmark workloads (force / collision / emit+transform heavy). |
| `plan.md` | Milestone plan(s) + measured baseline/after tables. |

`src/render.rs` is part of the **binary**, not the library: `main.rs` declares
`mod render;` and it `use`s the library crate as `particle_sim::…`. The library itself has
no rendering or CLI dependencies.

## Non-negotiables

Breaking any of these breaks the product's core promise. Tests encode most of them.

1. **Determinism is sacred.** Same config **including `workers`** + seed → byte-identical
   particle states at every tick, live or headless, any speed, any machine. The only
   randomness is `Rng` (seeded `ChaCha8Rng`), retained on the sim and drawn in a fixed
   order: initial placement (position + velocity) in `Sim::new`, the random velocity of
   source-spawned particles in `emit` (plus two `spawn_radius` jitter draws per spawned
   particle when the source sets `spawn_radius > 0` — opt-in: `0`/omitted draws nothing),
   and the transform recoil axis in `transform`. **The per-particle `age` counter adds no
   draws** — it is a deterministic counter incremented once per tick after `transform`
   (per-particle, order-independent), so the spawn-grace gate never touches the `Rng`
   sequence (`spawn_grace_consumes_no_rng` pins it).
   - Particles live in a `Vec` in **stable id order** (ids only increase). Never reorder
     them except the documented `transform` removal.
   - Never iterate a `HashMap`/`HashSet` to decide state. Use only as a lookup keyed by
     `Color`/indices.
   - Never use wall-clock time, thread scheduling, or OS entropy for anything that affects
     particle state. (`main.rs` uses `rand::random()` only to *pick* the seed, which is
     printed; the sim itself takes the seed as input.)
   - **Rng draw order is part of the determinism tuple.** Adding or removing any draw
     (e.g. the `random_velocity` rejection loop, which draws a variable number of samples)
     changes every later trajectory for configs with `initial_speed > 0` → regenerate the
     golden. `initial_speed = 0` configs skip the velocity draws entirely and are
     byte-identical to the pre-feature code. The transform recoil (`release_speed > 0`
     multi-product rules) draws `random_direction` once per **firing**, in the
     particle-centric firing order (centers in id order × rules in config order),
     **after** `emit`'s draws in the tick order — configs with `release_speed == 0` on
     every rule draw no transform `Rng` (their Rng sequence is unchanged; only their
     particle state differs under the exhaustive pass).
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
  colors unique; particle `mass > 0` finite (default `1.0`; `0`/negative/NaN rejected with
  an error naming the color); attraction in `[-1,1]`; sources/attractions/transformations
  may only reference defined colors; symmetric attraction "first rule wins"; `rate >= 0`;
  source `x`/`y`/`vx`/`vy` finite (any velocity value is legal) and `spawn_radius` finite
  `>= 0` (default `0.0`); `spawn_grace` is a `u32` (default `1` — no extra validation:
  it can't be negative and `0` = "no grace" is legal); transformation
  `ingredients` non-empty with `quantity >= 1` per entry; `products` may be **empty**
  ("death") but each existing entry has `quantity >= 1`; `release_speed` / `blast_radius`
  finite `>= 0` (defaults `0.0`); `radius` finite `>= 0` (default `min_radius`); there is
  **no per-rule firing cap** and the removed `max_firings` key is rejected by
  `deny_unknown_fields`. Add new
  validation there plus a test, not in `main.rs`.
- **Headless CLI invariant:** `--headless` requires `--ticks`. `--ticks` is ignored in
  interactive mode (it only means "how many ticks to simulate" for headless).
- **The benchmark test is `#[ignore]`d** and self-contained (mirrors `perf.toml`), so it
  never depends on the working directory.
- **The live loop is time-budgeted** (`run_interactive`): at most `MAX_SIM_SECS_PER_FRAME`
  of sim runs per rendered frame, checked between ticks, and when the budget is hit the
  un-run backlog is **dropped** (`settle_cadence` keeps only the fractional remainder).
  This is the spiral-of-death guard — a heavy config at high speed slows down smoothly
  instead of freezing. It affects only *how many* ticks run per wall-clock frame, never
  what a tick does, so determinism is untouched.
- **The force model is the Particle Life tent + universal repulsion** (`force_magnitude_particle_life`
  in `sim.rs`): below `min_radius` every pair gets `repel * (d/min_radius − 1)`
  (independent of `attraction` — an `a == 0` pair still repels when overlapping, so there
  is **no `a == 0` sqrt-skip**); above it, the tent `A · (1 − |d − mid| · inv_half_range)`
  is zero at `max_radius` regardless of `A`. The squared-range early-out (`d2 >= max_radius²`)
  skips the `sqrt` at/beyond the reach, and a post-`sqrt` check skips pairs whose `d`
  rounded up to exactly `max_radius` (the tent's boundary factor can round far from 0 on
  degenerate narrow tents). Changing this arithmetic changes every force → the canonical
  trajectory shifts → **regenerate the `workers_1_is_bit_identical_to_prerefactor`
  golden** (and update its provenance comment).
- **Friction lives in `integrate`** — `v *= 1 − friction` *before* `pos += v · dt`
  (matching Particle Life). Per-particle and order-independent, so `par_iter_mut` stays
  bit-identical to serial. `friction` validates to `[0, 1]`; `0` disables damping.
- **`friction` defaults to `0.0`** (was `0.5`): it is the entropy sink that dissipates
  momentum, so a momentum-conserving sim turns it off by default. `default_friction()` in
  `config.rs` is the only change — validation and semantics are untouched. This flipped the
  default for every config that **omits** `friction` (including the golden) — a one-time
  trajectory change, re-captured in the golden's provenance. Configs that set `friction`
  explicitly (e.g. `example.toml` `0.5`, `config.toml` `0.05`) are unaffected.
- **Mass is a per-color `> 0` f32** (`[[particles]] mass`, default `1.0`), resolved into
  `Config.masses` parallel to `palette`/`initial_counts` and validated with the
  `positive_finite` helper (error names the color; `0`/negative/NaN all rejected — `F/m`
  would blow up or reverse inertia). It is **config data, never sampled**: mass adds no
  `Rng` draws anywhere, so the draw order is unchanged. `m = 1.0` is bit-identical to the
  pre-mass code: `a = F/1 = F` (`x/1.0 == x` exactly), `v_share = P/1 = P/M_out`, and the
  impulse kicks `I·û/1 = I·û`. Keep that no-op property — don't "simplify" the divisions
  away and don't let a future change make mass affect unit-mass configs.
- **`interaction_radius_max` is renamed `max_radius`** and joined by `min_radius`,
  `repel`, `friction` (defaults 20/80/1/0.0). The range is now **decoupled from the
  attraction factor**; `max_radius > min_radius` strictly (the tent's half-range must be
  non-zero). The old key no longer parses (`deny_unknown_fields`).
- **`wrap_pos` clamps `rem_euclid`'s rounding**: a true remainder within half an ulp below
  `size` can round up to exactly `size`, breaking `0 <= x < size`; the clamp maps `size` →
  `0.0` (same torus point). The Particle Life model makes this reachable (toroidal
  transform centroids), so don't "simplify" `wrap_pos` back to a bare `rem_euclid`.
- **`initial_speed` gives every placed and source-emitted particle a random velocity**
  (`random_velocity` in `sim.rs`): a uniform random direction sampled by **rejection in the
  unit disc** (`(dx, dy)` until `0 < dx²+dy² ≤ 1`, then normalize) plus a magnitude uniform
  in `[0, initial_speed]` — deliberately *not* `(cos θ, sin θ)`, because f32 trig isn't
  bit-stable across platforms and would break the cross-machine guarantee. `initial_speed =
  0` (defaults to 10) returns zero **without consuming the Rng**, so such configs are
  byte-identical to the pre-feature code; with `initial_speed > 0` the draw order (including
  the rejection loop's variable sample count) is part of the trajectory → changing any of it
  means regenerating the golden.
- **`emit` may add two `spawn_radius` jitter draws per spawned particle.** Each source has
  an opt-in `spawn_radius` (default `0.0`, validated finite `>= 0`): when `> 0`, every
  spawned particle additionally draws `dx, dy = rng.range(-spawn_radius, +spawn_radius)`
  **after** its `random_velocity` draw and spawns at `wrap_pos(sx + dx, x_size)` /
  `wrap_pos(sy + dy, y_size)`. `spawn_radius == 0`/omitted draws nothing and spawns
  exactly at the source (byte-identical to the pre-feature code, and `spawn_radius_zero_is_bit_identical_to_omitted`
  + `spawn_radius_consumes_no_rng_when_zero` pin both). The jitter is visual polish only —
  it is **not** what stops the "source die-off" (the spawn-grace age gate in `transform`
  does; see the transform gotcha) and is deliberately not sized to exceed a reaction
  `radius`.
  Adding/removing the jitter draws changes every later trajectory for configs with
  `spawn_radius > 0` → regenerate the golden.
- **The transform schema is `ingredients`/`products`** (+ optional `release_speed`,
  `blast_radius`, `radius`), not the old `result`/`particles` — the old keys, and the
  removed `max_firings`, no longer parse (`deny_unknown_fields`). Each entry is
  `{ particle, quantity }` with `quantity >= 1`; `ingredients` must be non-empty,
  `products` may be **empty** (death). `Transformation` resolved fields: `ingredients`,
  `products` (`Vec<Ingredient>`), `release_speed`, `blast_radius` (both `>= 0`, default
  `0.0`), `radius` (`>= 0`, default `min_radius`).
- **The reaction distance is `radius`, not the collision touch distance.** Ingredients must
  be mutually within `rule.radius` to react; `radius` defaults to the config `min_radius`
  (the rest distance), so life-like configs (universal repulsion keeps particles ~
  `min_radius` apart) react without setting it. The old hard-core touch semantics made
  multi-ingredient rules silently never fire under repulsion — set `radius` explicitly
  (e.g. `radius = 4.0`) only to pin a fixed small reaction distance.
- **Products are momentum-conserving with mass** (`v_share = P / M_out`, where `P` is the
  consumed particles' total **mass-weighted** momentum `Σ m·v` summed in `selected` order
  and `M_out` is the products' total mass — the reactants' center-of-mass velocity, so
  `Σ m_j·v_share = P` mathematically; in f32, to within rounding of the per-product
  `m_j · v_share` terms — exact when every mass is 1). `release_speed > 0` adds energy as
  an **impulse** `I`:
  **recoil** for `n_products >= 2` (first two products get `Δv = ± I·û/m` along
  `random_direction`, one `Rng` draw per firing) and **blast** for `n_products == 1`
  (product + lowest-index neighbor within `blast_radius` pushed apart along the geometric
  `wrap_delta` axis with `Δv = ∓ I·û/m`, **no** `Rng` draw; coincident `d2 == 0`
  candidates are skipped and no in-range neighbor means the energy is lost). Impulses are
  equal-and-opposite in **momentum** (`m_a·Δv_a + m_b·Δv_b = 0`), so the whole-system
  momentum is conserved under unequal masses; with all `m == 1` every formula reduces to
  the pre-mass one (`I·û/1 = I·û`). The death branch (`rule.products.is_empty()`, the
  structural check — not `m_out == 0`) discards the reactants' momentum — the intended
  sink. Changing the recoil
  draw order changes later trajectories for configs with `release_speed > 0` → regenerate
  the golden (see §Non-negotiables 1).
- **The transform step is particle-centric, with an entry snapshot + an age gate**
  (plan.md): `transform()` records `n₀ = particles.len()` **at its own entry**; only
  particles `[0..n₀)` are centers or selectable
  ingredients. Eligibility is then gated by **`age`** (a per-particle counter, see the
  "spawn grace" gotcha below): a particle may react only when `age >= cfg.spawn_grace`.
  Every non-source center is visited once in id order, the rules mentioning
  its color are tried in config order, and the **first** match fires (consuming the center)
  — **at most `n₀` firings per tick, structurally, with no per-rule or global cap**.
  Products spawned during the pass (indices `>= n₀`) are **inert this tick** — neither
  centers nor partners — and this tick's emissions are age-gated out (born `age 0`), so
  chains advance one hop per tick (`spawn_grace` ticks when it is `> 1`); sources are
  always `< n₀` because they are created in
  `Sim::new` and never removed. Removal is deferred: consumed
  centers are marked in a reused `dead[]` and dropped by one O(n) mark-and-compact at the
  end, which shifts `source_indices` by the dead-before count (sources are never dead, so
  it is exact). Each recoil firing is an `Rng`
  draw, in center-id × rule-order firing order — part of the determinism tuple. `products =
  []` is **death**: consume the ingredients and spawn nothing, no `Rng`,
  `release_speed`/`blast_radius` ignored — the mass sink that balances sources. The
  exhaustive pass changed every transform-using trajectory once (golden re-captured).
  Self-feeding rules (product color ⊆ ingredient colors, e.g. `1 A → 2 A`) grow the count
  **across ticks** — every A center fires each tick, so the count doubles per tick
  (`1 → 2 → 4 → …`): bounded per tick and deterministic, but a foot-gun (each firing is a
  full greedy match, O(k·n) worst case).
- **The spawn grace is a per-particle `age` counter** (`Particle.age`, plan.md
  "Configurable spawn grace"): complete ticks survived, incremented at the end of every
  tick **after** `transform` (`saturating_add`), so a particle born in tick T has `age 0`
  during tick T's transform and first passes the `age >= spawn_grace` gate in tick
  `T + spawn_grace`. Initial-placement particles and sources are born **mature**
  (`age = spawn_grace`) so they react from tick 1. `spawn_grace` is a top-level `u32`,
  default `1` — which **must stay bit-identical to the shipped 1-tick snapshot grace**
  (`workers_1_is_bit_identical_to_prerefactor` is the pin: it omits `spawn_grace` and
  passes **unchanged, never re-captured**; if it shifts, the age-boundary/increment point
  is wrong — investigate, don't re-capture). `0` = react in the birth tick (opt-in), `N` =
  delay `N` ticks; both change only configs that set them, and only in *which* particles
  react — **no `Rng` change** (`spawn_grace_consumes_no_rng`, `spawn_grace_default_is_bit_identical_to_explicit_one`,
  `spawned_particle_waits_spawn_grace_ticks`, `transform_products_wait_spawn_grace_too`
  pin all of it). `age` is never recorded (`PTS1`/`VERSION` untouched). Adding a draw to
  the increment/eligibility path (or moving the increment before `transform`) changes every
  trajectory → regenerate the golden. Newborns drift ~`initial_speed·dt` before reacting:
  with a death rule, emitted A's accumulate for `spawn_grace` ticks and then die on
  schedule (steady state `rate × spawn_grace`) — a cohort die-off, not a smooth decay.
- **Sources are mobile, immortal particles.** Each `[[sources]]` entry becomes one
  `is_source` particle (id after the initial placement, `source_indices` tracks its live
  index) placed at `(x, y)` with config velocity `vx`/`vy` — **no Rng draw** (velocity is
  config, not sampled), so the placement/emission/recoil draw order is unchanged. It
  participates in forces/integrate/wrap/collide like any particle and emits at `rate` from
  its current position; `transform` never selects `is_source` particles (no rule can
  consume/delete a source), and `compact_dead` shifts `source_indices` by the dead-before
  count (sources are never dead, so the prefix is exact) — keep
  that fixup in sync if you touch `transform`. Configs with sources changed output once
  (golden re-captured); source-free configs are bit-identical. `vx`/`vy` are the velocity
  vector — never add a `speed`+`direction` form that computes `cos`/`sin` at resolve time
  (f32 trig isn't bit-stable across platforms).
- **The generator's RNG is config-generation-only.** `src/generate.rs` seeds its own
  `ChaCha8Rng` from the `gen --seed` (or OS entropy) and uses it only to *shape the config
  text*; it is **not** part of the sim determinism tuple — a generated config runs as
  deterministically as a hand-written one. G1/G2 come from a minimal backbone chain (root
  source → every non-source in order → terminal death rule, plus each other source → chain
  head) and the monotone extras on top; `generate` serializes, re-parses through
  `Config::from_toml`, and re-runs the fixpoint checks **plus `all_mass_decreasing` (G3)**
  before returning, so a broken config is an internal error, never a written file. The
  emitted text is decorated with a provenance header plus one `#` comment above every
  field/table (`decorate` in `generate.rs`) — a pure text post-pass anchored on the
  serializer's deterministic line shapes: no `Rng` impact, and TOML parsers strip comments,
  so the self-verify still checks the exact written bytes. The
  draw order in `build_raw` is fixed (world/physics → colors → source shuffle → **masses**
  → counts → sources → backbone → extras → attraction) and pinned by the per-seed
  byte-identity tests — don't reorder draws. Mass assignment guarantees the backbone is
  mass-decreasing by construction: sources share `src_mass = U[2, 4]`, `m(n_0) =
  U[0.25, 2·src_mass)` (open range), and the chain multiplies by `U[0.6, 0.95]` with a
  `0.25` floor (non-increasing) — every `{n_i, s_0} → {n_{i+1}}` is then mass-decreasing
  because `x + x == 2x` exactly and `m ≤ 8` (no rounding-to-self). `friction` is always
  `0.0` (removed one draw). Each source draws `spawn_radius = U[0, min_radius]` (one draw
  per source, after `vx`/`vy` — batch spacing, never larger than the smallest rule
  radius). Extras are retried up to 5× to find mass-decreasing products
  and fall back to death — **the acceptance sums (`m_in`/`m_out`) and the
  `all_mass_decreasing` self-check must both run in f64** (masses are f32, exact in f64;
  quantities ≤ 10): an f32 acceptance can round `m_out < m_in` for a mass-identical rule
  and then the f64 self-check hard-fails `generate` with `GenerateError::Internal` for a
  legal seed (fixed in the mass-feature review; `mass_decreasing_acceptance_matches_self_check`
  pins the exact regression seeds).
- **No single-particle transformations in generated configs.** Every rule consumes
  `2..=5` ingredient particles (same color allowed; smaller more probable via
  `pick_small`'s linear decay) and produces `0` (death, ~1/4 of extras) or `1..=10`
  particles. The backbone therefore uses the root source as a catalyst:
  `{s_0, s_0} → {n_0}`, `{n_i, s_0} → {n_{i+1}}`, `{n_{M-1}, s_0} → ∅`,
  `{s_j, s_0} → {n_0}` — G1 still holds (the catalyst is always derivable) and G2 still
  holds (every color is an ingredient of a rule whose products are extinguishable). This
  contract is checked by `no_single_particle_rules` inside `generate` and pinned by the
  grid/statistical tests (`split_particles` produces the 2..=5 / 0-or-1..=10 totals).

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
- "How do I change the random config generator?" → `src/generate.rs` (draw order +
  `build_raw`), then the `gen` subcommand prompts in `main.rs`.
- "How do I change rendering/controls?" → `src/render.rs` only.
- "How do I change the recording?" → `src/recording.rs` (+ bump `VERSION`).
