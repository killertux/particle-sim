# ARCHITECTURE.md — particle-sim

Detailed design and the reasoning behind it. For a gentler, behavior-oriented view see
[`README.md`](README.md); for working-on-the-code rules see [`AGENTS.md`](AGENTS.md).

---

## 1. Overview

`particle-sim` is a deterministic 2D particle simulator. The **core** (config, physics,
recording, PRNG) is a pure Rust library with no rendering or CLI dependencies; three thin
front-ends consume it:

- the native **binary** (`src/main.rs` + `src/render.rs`) — CLI + a `macroquad` window;
- the **wasm example** (`examples/wasm_demo.rs` + `index.html`) — the same core driven
  from a browser canvas.

Three properties shape every decision:

1. **Determinism** — same config + seed ⇒ byte-identical state at every tick.
2. **Headless ≡ live** — one `Sim::tick()` used by recording, window, and wasm alike.
3. **Speed** — ~100k particles ~3.4× faster than the original single-threaded build
   (multi-threaded force step + parallel collision detection + touch-sized collision
   hash), without breaking (1).

## 2. Crate & module layout

Single crate (`particle-sim`, edition 2024) with a `lib`, a `bin`, and an `example` target.

```
src/
  lib.rs          re-exports config, generate, recording, rng, sim
  config.rs       TOML → validated, resolved Config
  generate.rs     random config generator (`gen`): motif backbone + chemistry-aware
                  attraction + flow-derived counts/palette + audition, all fixpoint-checked
  sim.rs          Sim + Particle, tick pipeline, physics helpers, SpatialHash
  recording.rs    PTS1 binary write/read
  rng.rs          seeded ChaCha8Rng wrapper
  main.rs         [bin] clap CLI, run/play/gen dispatch, `mod render;`
  render.rs       [bin] macroquad window, camera, loops
examples/
  wasm_demo.rs    wasm-bindgen exports over the core
  bench.rs        [native] benchmark harness over the workload configs
index.html        browser demo page
example.toml      demo config
perf.toml         force-heavy benchmark config (100k particles)
collide.toml      collision-heavy benchmark config
emit_transform.toml  emit/transform-heavy benchmark config
plan.md           milestone plan(s) + measured results
```

The `lib` target compiles with no `macroquad`/`clap`; `render.rs` belongs to the `bin` and
imports the library as `particle_sim::…`.

## 3. Data model

### `config.rs`

```rust
pub struct Color(u32);                 // 0xRRGGBB, top byte always 0
pub struct Config {
    pub x_size: u32, pub y_size: u32,
    pub dt: f32, pub particle_radius: f32,
    pub min_radius: f32, pub max_radius: f32, // Particle Life radii (rest distance / reach)
    pub repel: f32, pub friction: f32,        // universal repulsion strength / per-tick damping
    pub initial_speed: f32,                   // max random speed for placed/emitted particles
    pub force_scale: f32,
    pub workers: u32,                  // force + collision-detection chunk count, 1..=64 (default 8)
    pub palette: Vec<Color>,           // index == color index used everywhere
    pub initial_counts: Vec<u32>,      // parallel to palette
    pub masses: Vec<f32>,              // per-color mass, parallel to palette (default 1.0, > 0)
    pub sources: Vec<Source>,
    pub attraction: Vec<Vec<f32>>,     // [a][b]; missing pair == 0.0
    pub transformations: Vec<Transformation>,
}
pub struct Source {
    pub color_index: usize, pub x: f32, pub y: f32, pub rate: f32,
    pub vx: f32, pub vy: f32,   // initial velocity; the source is a live particle
}
pub struct Transformation {
    pub ingredients: Vec<Ingredient>,   // consumed (greedy, mutually-within-radius)
    pub products: Vec<Ingredient>,      // spawned at the centroid; empty == death (spawn nothing)
    pub release_speed: f32,             // recoil (multi-product) / blast (1-product) energy
    pub blast_radius: f32,              // blast reach for 1-product rules (ignored otherwise)
    pub radius: f32,                    // reaction distance (default min_radius, the rest distance)
}
pub struct Ingredient { pub color_index: usize, pub quantity: u32 } // same shape for both lists
pub enum ConfigError { Io(std::io::Error), Parse(toml::de::Error), Invalid(String) }
```

Colors are parsed once from hex and resolved to palette indices; the simulation never
touches hex strings again.

### `sim.rs`

```rust
pub struct Particle {
    pub id: u64, pub color_index: u32,
    pub x: f32, pub y: f32, pub vx: f32, pub vy: f32,
    pub is_source: bool,             // immortal source particle; never selected by transforms
}
pub struct Sim {
    cfg: Config,
    particles: Vec<Particle>,      // stable id order (ids only increase)
    source_acc: Vec<f32>,          // per-source fractional emission remainder
    tick: u64, next_id: u64,
    force_accs: Vec<Vec<(f32, f32)>>, // one accumulator per worker chunk;
                                      // accs[0] holds the folded result
    collide_pair_bufs: Vec<Vec<(usize, usize)>>, // per-chunk collision-pair buffers
    rng: Rng,                        // seeded PRNG: initial placement + emission velocities
                                     // (+ spawn_radius jitter) + transform recoil axes
    hash: SpatialHash,             // force-sized spatial hash
    collide_hash: SpatialHash,     // touch-sized spatial hash
}
```

The **seeded `Rng` is retained on `Sim`**: `Sim::new` draws positions and velocities for the
initial placement, `emit` draws a random velocity for every source-spawned particle (plus
two `spawn_radius` jitter draws per spawned particle when the source sets
`spawn_radius > 0`), and
`transform` draws a random axis for the recoil of exothermic multi-product rules. It is
only ever advanced deterministically (seeded, fixed draw order), so reproducibility is
unaffected. All positions satisfy `0 <= x < x_size` (a documented invariant maintained by
wrapping).

### `recording.rs` / `rng.rs`

```rust
pub struct Recording {
    pub seed: u64, pub dt: f64, pub grid_x: u32, pub grid_y: u32,
    pub particle_radius: f32, pub palette: Vec<Color>,
    pub frames: Vec<Vec<RecordedParticle>>,
}
pub struct RecordedParticle { pub color_index: u16, pub x: f32, pub y: f32 }
pub struct Rng(ChaCha8Rng);   // new(seed), range(lo, hi)
```

## 4. Config pipeline

`config.toml` → serde `Raw*` structs (`#[serde(deny_unknown_fields)]`) → `Config::resolve`.

The `Raw*` layer only enforces schema + defaults; `resolve` applies semantics and produces
the resolved `Config`:

- `x_size`/`y_size` required, `> 0`; `dt`/`particle_radius`/`min_radius`/`max_radius`
  finite `> 0`; **`max_radius > min_radius`** strictly (otherwise the tent's half-range is
  zero); `repel` finite `>= 0`; `friction` in `[0, 1]`; `initial_speed` finite `>= 0`
  (`0` = particles start at rest); `force_scale` finite.
- `workers` in `1..=64` (default 8). The cap bounds the accumulator memory
  (`W × n × 2 × 4` bytes); 64 covers any realistic machine.
- At least one `[[particles]]`; colors unique; per-color `mass` finite `> 0` (default
  `1.0`; a zero/negative mass would make `F/m` blow up or reverse inertia, and `NaN` would
  poison state — rejected with an error naming the color).
- `attraction` in `[-1, 1]`; pairs are symmetric and **first rule wins** for both exact and
  reversed duplicates.
- Sources/attractions/transformations may only reference defined colors; `rate >= 0`;
  source `x`/`y`/`vx`/`vy` finite (any velocity value is legal) and `spawn_radius`
  finite `>= 0` (default `0.0`); `spawn_grace` is a `u32` (default `1`) — no extra
  validation needed, `0` is legal ("no grace") and `1` is the default; transformation
  `ingredients` non-empty with `quantity >= 1` per entry; `products` may be
  **empty** (death) but each existing entry has `quantity >= 1`;
  `release_speed`/`blast_radius` finite `>= 0` (defaults `0.0`), `radius` finite `>= 0`
  (default `min_radius`). There is no per-rule firing cap. The old `result`/`particles`
  transform keys — and the removed `max_firings` — no longer parse
  (`deny_unknown_fields`).

`Config` implements `Display` for a human-readable summary; `Config::from_toml`/`load` are
the only public entry points.

## 5. Simulation pipeline

`Sim::tick()` runs six steps in a fixed, non-reorderable order:

```
emit → forces → integrate → wrap → collide → transform
```

1. **emit** — each source is itself an **immortal particle** (see "Mobile source
   particles" in the decision log): its live position (updated by the previous tick's
   integrate/wrap/collide) is where it emits from. The source accumulates `rate`;
   `floor(acc)` particles spawn at that position (wrapped) with a random velocity of
   magnitude `<= initial_speed` in a random direction (drawn from the retained seeded
   `rng`, so it is deterministic; zero when `initial_speed == 0`); with `spawn_radius
   > 0` each spawn additionally gets a uniform square jitter
   `(dx, dy) ∈ [-spawn_radius, +spawn_radius)²` (two more draws per spawned particle,
   after the velocity draw; `0` draws nothing); the fractional
   remainder is kept. This makes fractional rates deterministic. Newborns start with
   `age 0`, so with the default `spawn_grace = 1` they are inert in their birth tick (the
   spawn grace, plan.md "Configurable spawn grace") — the age gate in `transform` (below)
   reproduces what the old snapshot-before-emit did.
2. **forces** — rebuild the spatial hash; split the outer index range `[0, n)` into
   `workers` contiguous chunks; chunk `k` scans every unordered pair `(i, j)`, `j > i`,
   with `i` in its range and applies equal-and-opposite acceleration into its **own**
   accumulator `force_accs[k]` (full length `n`). The chunk buffers are disjoint, so
   parallel vs. serial execution is bit-identical; afterwards they are folded in fixed
   chunk order (`accs[0] += accs[1] += …`), then `v += (a / m) * dt` — Newton's second
   law, `a = F/m`, with the per-color config mass (a per-particle scalar division applied
   once per particle **after** the fold, so chunking is untouched by the mass feature; at
   `m == 1` it is bit-identical to `v += a * dt` because `x / 1.0 == x` exactly in IEEE).
   The only order-sensitive
   operation is the serial fold, so the result depends on `workers` but never on rayon's
   pool size or scheduling. The pair body skips the `sqrt` for pairs beyond the squared
   range `max_radius²` and for coincident pairs; there is **no `attraction == 0` skip** —
   below `min_radius` the universal repulsion acts regardless of `attraction` (plan.md §1).
3. **integrate** — damp then move: `v *= 1 − friction`, then `pos += v * dt`
   (friction first, matching Particle Life; per-particle and order-independent, so
   `par_iter_mut` stays bit-identical to serial).
4. **wrap** — `pos = wrap_pos(pos, size)` (toroidal).
5. **collide** — rebuild the *collision-sized* hash (§6); detect touching pairs in
   parallel over the same `workers` chunks as forces (chunk `k` scans outer indices
   `i ∈ [lo_k, hi_k)` and appends to its own buffer), then resolve **serially in chunk
   order**, which reproduces the exact pair sequence of a single serial scan: for each
   touching pair, zero both velocities and separate along the center line so the distance
   becomes exactly `2·particle_radius` (each moves half the overlap); re-wrap afterwards.
   Detection is the expensive, embarrassingly parallel part; resolution mutates shared
   particles and is order-sensitive, so it stays serial (plan.md §5).
6. **transform** — apply reactions (below).

### Force rule

Particle Life model (plan.md §1). For a pair at center distance `d` with rule value `A`
(tent peak in `[-1, 1]`), the raw magnitude is:

```
if d <  min_radius : repel · (d / min_radius − 1)     // universal repulsion, −repel at d=0
else                 A · (1 − |d − mid| · inv_half_range)   // tent: 0 at both ends, peak A at mid
m = raw · force_scale                                  // toward neighbor if m > 0, away if m < 0
mid = (min_radius + max_radius) / 2
inv_half_range = 2 / (max_radius − min_radius)
```

- **The range is decoupled from the rule factor**: the tent is zero at `max_radius` for
  every pair, regardless of `A` (the old model's range was `interaction_radius_max · |A|`).
  The squared-range early-out (`d2 >= max_radius²`) skips the `sqrt` outside the reach.
- **Universal repulsion below `min_radius`** gives every pair a stable rest distance; it is
  independent of `A`, so an `attraction == 0` pair still repels when overlapping (this is
  why the old `a == 0` sqrt-skip is gone).
- **Equal-and-opposite holds exactly**: `A` is symmetric (first-rule-wins fills both
  `[a][b]` and `[b][a]`), `d` is symmetric, and `min_radius`/`mid`/`inv_half_range`/`repel`
  are global scalars, so `force(i, j) == force(j, i)`.
- **`m == 0.0` guard** covers the exact no-op cases: `force_scale == 0`, `A == 0` in the
  tent region, and the repel branch's `d/min_radius − 1` at `d == min_radius`. The tent
  factor is within ~1 ulp of non-negative for `d < max_radius` on well-separated radii
  (`|d − mid| · inv_half_range` rounds so `1 − …` is never far from 0); the boundary itself
  is skipped twice — the `d2 >= max_radius²` early-out, plus a post-`sqrt` check that
  catches `d` rounding up to exactly `max_radius`, where a degenerate narrow tent (radii
  within ~2⁻²² relative) could otherwise round the factor far from 0, even negative. So no
  sign guard is needed and a legal negative `force_scale` still inverts forces.
- The tent's zeros at `min_radius`/`max_radius` are exact only up to f32 rounding of
  `|d − mid| · inv_half_range` (the `d == max_radius` boundary is skipped before the
  magnitude is computed; `d == min_radius` sits at the repel/tent seam, value ≤ ~1 ulp of 0
  on well-separated radii).

**Mass** (per-color `m`, default 1): the accumulated force is an equal-and-opposite pair
force, and the velocity update `a = F/m` makes momentum `p = m·v` conserved pair by pair —
`Δp_i = m_i·(F/m_i)·dt = F·dt`, `Δp_j = −F·dt`. Heavier particles are pushed less (inertia).
A particle never exerts force on itself; coincident pairs (`d == 0`) are skipped.

**Friction** (`v *= 1 − friction` in `integrate`) dissipates energy every tick, so
structures form and persist instead of staying a boiling gas. It **defaults to `0`** (the
entropy sink is off so momentum survives); `friction == 1` stops everything every tick
(degenerate but legal).

### Touch, collision, transformation

- **Touch distance** = `2 · particle_radius` (one global radius). Used by **collision only**;
  reactions use their own `radius` (below) — decoupled so life-like configs (universal
  repulsion keeps particles ~ `min_radius` apart) can react without requiring hard-core
  overlap.
- **Collision** is "stop and separate", not elastic bounce — chosen so clusters settle into
  stable solids instead of bouncing forever.
- **Transformation** is greedy, deterministic, and **particle-centric with an entry
  snapshot and an age gate** (plan.md "Particle-centric snapshot transform" +
  "Configurable spawn grace"): `transform()` records `n₀ = particles.len()` **at its own
  entry** (after emit/forces/integrate/wrap/collide), and only particles `[0..n₀)` can be
  reaction **centers** or selected as ingredients. Reaction eligibility is further gated by
  **age**: a particle may react only when `age >= cfg.spawn_grace` (default `1`). Every
  particle carries `age` = complete ticks survived, incremented at the end of each tick
  **after** transform — so this tick's emissions and products are born `age 0` and are
  inert this tick (indices `>= n₀` for products, age-gated for emissions), exactly like the
  earlier tick-start snapshot grace (bit-identical at the default; `spawn_grace = 0` opts
  into react-in-the-birth-tick, `N` delays newborns `N` ticks). Every non-source center is visited exactly
  once in id order; for its color, the rules that mention it are tried in config order, and
  the **first** rule whose ingredients the center can seed a full clique for fires and
  consumes it. The clique is built with the old greedy, anchored at the center:
  `selected = [center, partners in rule order]`, where each partner is the first
  unselected, non-dead, non-source, **mature** (`age >= spawn_grace`) particle of that
  color within `rule.radius` of every
  particle already selected (`radius` defaults to `min_radius`, the rest distance — *not*
  the touch distance). A particle is consumed by at most one firing, so **at most `n₀`
  firings per tick** is structural — there is no per-rule or global cap. Products spawned
  during the pass (indices `>= n₀`) are **inert this tick** — neither centers nor partners —
  so a rule's output is *not* visible to any rule in the same tick (chains advance one hop
  per tick, or one hop per `spawn_grace` ticks when it is `> 1`). Removal is deferred:
  consumed centers are marked dead and dropped by one O(n)
  mark-and-compact at the end, which also shifts `source_indices` (sources are never dead,
  so the prefix is exact); the survivors keep ascending index order and the products append
  after them, preserving stable id order.
- **Exhaustive, not rate-limited**: every center that can seed a rule fires it once per
  tick, so a rule's rate tracks reactant abundance (rate ∝ concentration — the negative
  feedback that self-balances populations). For a `1 A → 1 B` rule, one tick converts all
  the A's that can seed it.
- **Empty `products` is death**: the matched ingredients vanish and nothing is spawned —
  their momentum is discarded (the mass sink that balances `[[sources]]`). Death fires take
  no `Rng` and ignore `release_speed`/`blast_radius`.
- **Transformations are exothermic and momentum-conserving** (plan.md "Mass (weight) +
  momentum" §2.3; momentum is `p = m·v`):
  - *Mechanism 1 (always on)* — products spawn with `v_share = P / M_out`, where `P` is the
    consumed particles' total **mass-weighted** momentum `Σ m·v` summed in `selected`
    order and `M_out` is the products' total mass. This is the reactants' center-of-mass
    velocity: `M_out · v_share == P` mathematically (in f32, to within rounding
    of the per-product `m_j · v_share` terms; exact when every mass is 1), so
    total output momentum equals input
    momentum for every firing and no COM drift is introduced. No `Rng` draw.
  - *Mechanism 2 (recoil)* — for `release_speed > 0` and `n_products >= 2`, the first two
    products get **equal-and-opposite momentum impulses** `Δv_a = +I·û/m_a`,
    `Δv_b = −I·û/m_b` along `û = random_direction(&mut rng)` (rejection in the unit disc,
    one `Rng` draw per firing — part of the determinism tuple, drawn after `emit`'s
    draws), where `I = release_speed` is the impulse magnitude. Net momentum change
    `m_a·Δv_a + m_b·Δv_b = 0`; with all `m == 1` this is the old `± release_speed·û`
    velocity kick exactly. Further products keep only `v_share`.
  - *Mechanism 3 (blast)* — for `release_speed > 0` and `n_products == 1`, the product and
    the **lowest-index** particle within `blast_radius` of the centroid (coincident
    `d2 == 0` candidates skipped, like the force step's coincident-pair skip) are pushed
    apart along the geometric `wrap_delta` axis with equal-and-opposite impulses
    `Δv_product = −I·û/m`, `Δv_neighbor = +I·û/m'` (the neighbor is pre-existing, so the
    whole-system momentum is conserved). **No `Rng` draw**; with no in-range neighbor (or
    `blast_radius == 0`) the energy is lost.

## 6. Spatial hash

Neighbor search is a uniform grid over the torus, backed by **two** `SpatialHash`
instances on `Sim`, one per step, because the two steps need very different cell sizes
(plan.md §4):

- **Force hash** (`hash`, used by `forces`): cell size =
  `max(max_radius, 2·particle_radius)` — the largest force reach. (Renamed with the
  config key: the old cell was `max(interaction_radius_max, …)`.)
- **Collision hash** (`collide_hash`, used by `collide`): cell size =
  `max(2·particle_radius, max(x_size, y_size) / 512)` — the touch distance, capped so the
  counting-sort prefix-sum stays cheap on large sparse worlds (`≤ 512` cells/axis →
  `≤ ~262k` cells). `cell >= touch` keeps the 3×3 block complete for every touching pair.
  On `perf.toml` this cuts the collision scan from ~7.6M candidate pairs to ~170k.

- **Layout**: a flat counting-sort structure — `counts` (per cell), `offsets`
  (prefix sums), `indices` (particles grouped by cell), `cells` (per-particle flat cell
  index, reused between passes). `rebuild` reuses all buffers; only grid/cell-size changes
  reallocate. No per-tick `Vec<Vec<u32>>`. Because the two instances have different cell
  sizes, each keeps its own grid and neither reallocates when the other's size changes.
- **Pair iteration** (`for_each_pair` / `for_each_pair_in_range`): for each particle in
  index order (or, for a chunk, only outer indices `i ∈ [lo, hi)`), walk its modular
  3×3 block (`cx±1, cy±1` wrapped with `rem_euclid`) and yield neighbors with `j > i`.
  The `j > i` guard is what assigns each pair to the chunk of its smaller index. Cell
  lists are filled in ascending particle-index order, so the pair order — and therefore
  the floating-point accumulation order — is stable and identical to a fresh build.
- **Small-grid fallback**: the modular 3×3 is duplicate-free only when `nx >= 3 && ny >= 3`;
  otherwise `for_each_pair` falls back to an O(n²) scan (small grids are cheap).

## 7. Determinism chain

The guarantee "same config (incl. `workers`) + seed ⇒ identical state at every tick" is
enforced structurally:

- **Seeded PRNG** (`ChaCha8Rng`), retained on the sim and drawn in a fixed order: initial
  placement (position + velocity in `Sim::new`), spawned-particle velocity (`emit`) plus
  two `spawn_radius` jitter draws per emitted particle when the source sets
  `spawn_radius > 0` (opt-in: `0` draws nothing, so omitted/zero configs keep the exact
  current sequence), and
  the transform recoil axis (`random_direction` in `transform`, one draw per **firing** of
  a multi-product rule with `release_speed > 0`, in the particle-centric firing order:
  centers in id order × rules in config order).
  Nothing else is random — wall-clock, scheduling, and OS entropy never touch state.
  **The age counter (`Particle.age`) adds no draws**: it is a per-particle deterministic
  counter incremented once per tick in a fixed order, so the spawn-grace gate leaves the
  Rng sequence untouched for every config (`spawn_grace_consumes_no_rng` pins it).
  Configs with `release_speed == 0` on every rule draw no transform `Rng`, so their Rng
  sequence is unchanged (only the particle state differs under the exhaustive pass). **Mass
  is config data, never sampled** — the mass feature adds no draws anywhere, and its
  divisions (`a = F/m`, `v_share = P/M_out`, `±I·û/m`) are IEEE-deterministic per-particle
  scalars, so `m == 1.0` configs are bit-identical to the pre-mass code.
- **Stable order** — particles are a `Vec` in id order; ids only increase; `transform`
  removal is the sole reorder and is deterministic (the O(n) mark-and-compact keeps
  survivors in ascending index order with products appended after them).
- **No hash-map iteration** affects state — `HashMap`/`HashSet` are only used as lookups
  keyed by color/index during config resolution.
- **Fixed pair order** in the force step (see §6); equal-and-opposite accumulation keeps
  float results reproducible.
- **Fixed-reduction-order parallelism** — the force step's only order-sensitive operation
  is the serial chunk fold (§5), whose order is fixed and whose chunk count comes from
  `cfg.workers`, never from rayon's pool or `num_cpus`. Collision detection uses the same
  chunk partition and resolves **serially in chunk order**, reproducing a single serial
  scan's pair sequence exactly. Thread count and scheduling are therefore irrelevant to
  the result; `workers = 1` is the canonical serial decomposition
  (`workers_1_is_bit_identical_to_prerefactor`, `parallel_equals_serial_chunks`,
  `collision_detection_parallel_equals_serial`).
- **No wall-clock** influences state. Speed (live) and tick count (headless) only decide
  *how many* ticks run, never *what a tick does*. The live loop uses wall-clock only for
  cadence, which does not touch particle state.
- **Friction is a deterministic scalar op** (`v *= 1 − friction` in `integrate`) with no
  cross-particle dependency, so it cannot break reproducibility.

Consequences of the M7 changes: f32 addition is non-associative, so chunked accumulation
reorders additions and (for configs with attraction) changes the last bits of the physics
versus the pre-threading output; the collision-sized hash (plan.md §4) likewise reorders
collision resolution for configs with **overlapping** collisions — attraction-less configs
are affected by this second change even though their forces are untouched, while isolated
collisions resolve identically. M8's fused force magnitude (plan.md §3) was a further,
independent one-time change (`d · (1/cutoff)` is not bit-identical to `d / cutoff`, so
every force moved by ≤ 1 ulp). **M9's Particle Life model (plan.md §1) is the next
one-time change**: a new force curve, universal repulsion, per-tick friction, and the
`wrap_pos` clamp (rem_euclid's f32 result can round up to exactly `size`; it now maps
`size` → `0.0`, the same torus point) all shift the canonical trajectory. **The exothermic
transform (plan.md "Exothermic transformations")** shifted every transform-using config
(mechanism 1 gives products `v_share = P/M_out` instead of rest), and `release_speed > 0`
multi-product rules add a per-firing `Rng` draw. **The particle-centric snapshot transform
(plan.md) is the latest one-time change**: it removed `max_firings`, and reactions are now
**exhaustive** — every matching center fires once per tick instead of "at most once per
rule" — so every transform-using trajectory shifted (the golden config's `red → green` rule
now fires for every red each tick; `release_speed = 0` keeps its Rng sequence unchanged).
All of these are physics-content changes, not format changes: `PTS1`/`VERSION` is untouched
and old recordings still play. The `workers` reordering alone leaves configs without
attraction bit-identical (zero forces reorder as zero); `workers = 1` reproduces the
canonical serial decomposition of the *current* code — the golden constant was re-captured
after the collision hash landed, again after the fused force magnitude landed, again after
the Particle Life model + wrap_pos clamp landed, again after the exothermic transform
landed, and again after the particle-centric snapshot transform landed. **The mass feature
(plan.md "Mass (weight) + momentum") is *not* a physics change at `m == 1`** — every
formula reduces exactly to the pre-mass one — but its **`friction` default flip (`0.5` →
`0.0`)** is: the golden config omits `friction`, so it resolves the new default and every
trajectory shifts; the golden was re-captured from the post-mass tree (the change is
friction-default, not mass — an explicit `friction = 0.5` copy reproduces the previous
golden). **The source-spawn grace** (plan.md "Source spawn grace + spacing") was the next
one-time change: `transform` snapshot before `emit` made emissions inert in their birth
tick, shifting every sourced config (golden re-captured). **The configurable spawn grace
(plan.md "Configurable spawn grace") is *not* a physics change at the default**: the
per-particle `age` gate with `spawn_grace = 1` reproduces the shipped snapshot grace
exactly and adds no `Rng` draws, so the golden is **unchanged — not re-captured**; it is
the bit-identity pin for the default (only configs that set `spawn_grace != 1` differ,
and only in *which* particles react, never in the Rng). `PTS1`/`VERSION` stays `1` —
`age` is sim-internal, like velocity/id, and is never recorded.

## 8. Recording format (`PTS1`, version 1)

Little-endian binary. Header:

| Field | Type |
|---|---|
| magic | 4 bytes `"PTS1"` |
| version | u32 (`1`) |
| seed | u64 |
| tick_count | u64 |
| dt | f64 |
| grid_x | u32 |
| grid_y | u32 |
| particle_radius | f32 |
| palette_len | u32 |
| palette | `palette_len × u32` (`0xRRGGBB`) |

Then `tick_count` frames, each:

| Field | Type |
|---|---|
| count | u32 |
| particles | `count × (color_index: u16, x: f32, y: f32)` |

**Decisions:** a run of `--ticks N` records exactly N frames (state *after* each tick; the
initial state is not stored); frames store color + position only (no velocity/id) — enough
to replay the visuals. `read` is defensive (magic/version checks, tick/palette/frame-count
caps, palette top-byte check, `color_index < palette.len()`) and fails with
`InvalidData`/`UnexpectedEof` rather than panicking on corrupt input.

## 9. Rendering (`src/render.rs`, binary only)

- **Camera** — `zoom` (px per world unit), center kept in `[0, grid)` per axis by
  `pan_pixels` (the torus is periodic, so wrapping the center is the same view and keeps
  the 3×3 wrapped-copy rendering correct for arbitrary panning).
- **Toroidal drawing** — each particle is drawn at up to 3×3 wrapped offsets that fall in
  the viewport (`push_wrapped_copies`), so particles appear continuously across the seam.
  A single scratch buffer is reused, so the hot path allocates nothing.
- **Window** — `macroquad::Window::new(…)` is used directly (not `#[macroquad::main]`) so
  headless `run` never creates a window. It blocks until the async body returns.
- **Cadence** — `ticks_owed(acc, frame_time, speed, dt, cap)` accumulates
  `frame_time · speed / dt` real-seconds (via `accumulate_ticks`) and returns whole ticks,
  capped per frame; speed is a pure cadence multiplier (`1/dt` ticks/sec at speed 1).
  Playback is identical but advances frame indices instead of ticking, holding on the last
  frame.
- **Spiral-of-death guard (live only)** — the live loop runs the owed ticks under a
  wall-clock budget: at most `MAX_SIM_SECS_PER_FRAME` (1/60 s) of simulation per rendered
  frame, checked between ticks, and `settle_cadence` **drops the un-run backlog** (keeping
  only the fractional remainder) when the budget was hit. A heavy config at high speed
  therefore degrades smoothly to "as fast as it can go" instead of compounding debt until
  the window freezes. Wall-clock only decides *how many* ticks run, never *what a tick
  does* — determinism is unaffected.
- **Shared drawing** — live and playback both feed `draw_scene` an iterator of
  `(color_index, x, y)`, so one path renders `Particle` and `RecordedParticle` alike.
- **HUD & controls** — the header shows tick/frame, **total particle count**, **FPS**,
  speed, and pause state; `i` toggles a translucent per-color particle-count overlay under
  the header; `f` toggles fullscreen (`set_fullscreen`); `Shift`+`W`/`↑` and
  `Shift`+`S`/`↓` zoom in/out with a frame-rate-normalized factor (≈ the wheel step,
  matching `1.1^frames/60s`) and suppress the WASD pan for those keys.

## 10. CLI

```
particle-sim run <config.toml> [--seed u64] [--speed f32] [--headless <file> --ticks u64]
particle-sim play <recording.file>
particle-sim gen [--colors N] [--sources S] [--extra K] [--audition A] [--seed u64] [--out FILE]
```

- `--headless` requires `--ticks`; `--ticks` is otherwise ignored (live runs until quit).
- Seed omitted → generated via `rand::random()`, printed, then used. The sim itself only
  consumes the resolved `u64`.
- `play` reads + validates the recording, prints a summary, then opens the replay window.
- `gen` asks for anything not given as a flag (Enter = default, EOF = defaults, invalid
  input re-prompts), generates a random-but-valid config whose chemistry is guaranteed
  reachable (G1), extinguishable (G2), and **mass-decreasing (G3, with `friction` always
  `0.0`)**, self-verifies all three, and writes the file (or prints it for `--out -`). It
  never opens a window.

### `gen` flags

| Flag | Default (prompt) | Meaning |
|---|---|---|
| `--colors N` | 7 | Palette size, `2..=65536`. |
| `--sources S` | 1 | Source colors, `1..=N`. The `competing` motif needs `S >= 2`. |
| `--extra K` | 6 | Extra random reactions on top of the motif backbone (monotone: they can only add production/death paths). |
| `--audition A` | 6 (`0` = off) | Generate `A` candidates from `splitmix64` sub-seeds of the master seed, run each headless through the real `Sim` for `AUDITION_TICKS` (2000) ticks, and keep the best-scoring one. `0` reproduces the exact single-candidate behavior and constructs no `Sim` at all. |
| `--seed u64` | random | Generator seed. Generation-only — **not** part of the sim determinism tuple. |
| `--out FILE` | `generated.toml` | `-` prints the TOML to stdout (summary goes to stderr). |

The generated file's provenance header records the seed and the drawn **motif**; with
`--audition A > 0` it also records the winning candidate's index, its score, and the exact
`--seed <sub> --audition 0` invocation that reproduces it alone (byte-identically). Audition
is the only part of `gen` that touches the sim runtime, and it costs `A` headless 2000-tick
runs (~10 s per candidate in release at the default sizes).

## 11. WebAssembly

The browser demo is the **headless core only** — `examples/wasm_demo.rs` wraps
`Config`/`Sim` with wasm-bindgen exports (`new_sim`, `tick`, `snapshot`, `grid`, `palette`,
`run_deterministic_check`); `index.html` renders on a 2D canvas. No `macroquad` in wasm.

- `Sim` is kept behind a `thread_local!` `RefCell<Option<Sim>>` (the demo is
  single-threaded; the core is not designed to be shared across threads).
- Seeds are explicit, so the demo never needs OS entropy. `getrandom` is still compiled in
  (via `rand`'s default `os_rng`) and is given the `wasm_js` backend under
  `[target.wasm32-unknown-unknown.dependencies]`; `wasm-bindgen` is a dev-dependency
  (examples only), keeping the shipped lib/bin free of it.

## 12. Performance

- Two spatial hashes keep both hot steps near-linear in particle count (no O(n²)): the
  force hash is sized for the force cutoff; the collision hash is **touch-sized**
  (`max(2·particle_radius, max(x_size, y_size)/512)`), so collision detection walks only
  pairs that could possibly touch (~170k candidate pairs vs ~7.6M on `perf.toml`).
- Per-tick allocation is eliminated from the hot loop: `force_accs`, `collide_pair_bufs`,
  and both spatial-hash buffer sets are reused; `wrap_delta` is branch-based (bit-identical
  to the old `rem_euclid` form, no f32 division). The force pair body skips the `sqrt`
  beyond the squared range (`d2 >= max_radius²`) and for coincident pairs; the Particle
  Life scalars (`mid`, `inv_half_range`, …) are computed once per tick, and the
  per-color-pair `cutoff`/`inv_cutoff` precompute of M8 was removed with the old force
  rule (plan.md §1). Measured ~neutral on the force phase (+1.9%; see `plan.md`).
- The force step and collision **detection** run on `workers` threads (default 8) via the
  disjoint-buffer + fixed-fold/chunk-order scheme of §5 — deterministic by construction,
  independent of the rayon pool size. `integrate`/`wrap` use `par_iter_mut`
  (order-independent). `emit`, `transform`, the hash rebuilds, and collision
  **resolution** (order-sensitive "stop + separate") stay serial.
- `[profile.release]` enables `lto = "thin"` + `codegen-units = 1`.
- Benchmark: `examples/bench.rs` over the workload configs
  (`perf.toml` force-heavy, `collide.toml` collision-heavy, `emit_transform.toml`
  emit/transform-heavy), or the `#[ignore]`d `bench_ticks_per_second` test
  (`cargo test --release -- --ignored bench_ticks_per_second`). Measured baseline/after
  numbers live in `plan.md`.

## 13. Decision log

| Decision | Choice | Why |
|---|---|---|
| Language/edition | Rust, edition 2024 | Speed + safety + wasm. |
| Crate shape | one crate, `lib` + `bin` + `example` | Core testable and renderer-free; front-ends reuse it. |
| Rendering | `macroquad` | Lightweight, simple, wasm-capable; `bevy`/`minifb` heavier/less apt. |
| CLI / config | `clap` (derive), `serde` + `toml` | Declarative, idiomatic, `--help` for free. |
| PRNG | `ChaCha8Rng` seeded from u64 | Stable, reproducible, no OS entropy needed in-core. |
| Numerics | `f32` for positions/velocities; `dt` `f64` in the file | Memory/bandwidth at 100k particles; header widened for lossless round-trip. |
| Color | `u32` `0xRRGGBB` newtype + palette indices | Compact, hashable, matches the recording format. |
| Attraction reach | Particle Life radii: rest distance `min_radius`, reach `max_radius` (decoupled from the rule factor) | The old `cutoff = interaction_radius_max · |A|` made weak rules barely reach; a global rest distance + full reach is what gives the "alive" membrane/chain behavior (plan.md §1). |
| Force model | Particle Life: universal repulsion below `min_radius`, tent `A · (1 − |d − mid| · inv_half_range)` above, per-tick friction `v *= 1 − friction` | Emergent structure instead of collapse: every pair gets a stable equilibrium separation, energy is dissipated, `a == 0` pairs still repel when overlapping. One-time deterministic output change (golden re-captured; plan.md §1). |
| Initial velocity | every placed and source-emitted particle gets a random velocity: uniform direction + magnitude in `[0, initial_speed]` (rejection-sampled unit disc, no `cos`/`sin` — those aren't bit-stable across platforms) | A "live" start instead of a frozen grid; sources spray instead of stacking. `initial_speed = 0` keeps the old rest behavior and consumes no Rng (byte-identical placement). One-time deterministic output change (golden re-captured). |
| Force sqrt skip | skip the `sqrt` beyond the squared range (`d2 >= max_radius²`) and for coincident pairs | Pairs at/beyond the reach have zero magnitude; there is no `attraction == 0` skip anymore because the universal repulsion acts regardless of `A`. |
| Touch | global `particle_radius`; touch = `2·radius` | One knob for collision; **reactions** decouple to their own `radius` (default `min_radius`). |
| Collision | stop + separate (not elastic) | Clusters settle into solids; matches the "block each other" intent. |
| Transformation | greedy mutual-within-`radius`, centroid spawn, feed-forward | Deterministic; correct across the seam; enables chains. |
| Reaction radius | per-rule `radius`, default `min_radius` | The old hard-core touch condition silently never fired for multi-ingredient rules under universal repulsion (particles rest ~ `min_radius` apart, never `2·radius`). Defaulting the reaction distance to the rest distance makes life-like configs react by default; set `radius` explicitly only to pin a fixed small distance. |
| Transform schema | `ingredients`/`products` lists (each `{ particle, quantity }`; `ingredients` non-empty, `products` may be **empty** = death) + optional `release_speed`/`blast_radius` (>= 0, default 0), `radius` (>= 0, default `min_radius`); `result`/`particles` and `max_firings` removed | Multi-product reactions (decay, split) need a product list; the energy knobs are per-rule; the mass sink needs an empty-product form. Breaking TOML change (old keys don't parse). |
| Transform energy | exothermic + momentum-conserving: products spawn with `v_share = P/M_out` (mass-weighted momentum over total product mass — the reactants' center-of-mass velocity); `release_speed > 0` adds **equal-and-opposite momentum impulses** (recoil: `Δv = ±I·û/m` on the first two products, one `Rng` draw; blast: `Δv = ∓I·û/m` against the lowest-index in-range neighbor, no draw) | Restores life-like motion through the *open* parts of the sim (sources in, friction out) instead of copying Particle Life's non-reciprocal "walking" trick — forces stay Newtonian and momentum stays exactly conserved (now under unequal masses too: `m_a·Δv_a + m_b·Δv_b = 0`); a closed system with friction still relaxes to a crystal, but sources + exothermic transforms keep entropy flowing (plan.md "Mass (weight) + momentum"). `I·û/1 = I·û`, so mass-1 configs are unchanged. One-time deterministic output change (golden re-captured). |
| Reaction rate | **particle-centric snapshot transform** (plan.md): `n₀ = particles.len()` at entry; every non-source particle is a center, visited once in id order, first matching rule wins (per center, in config order); products inert until next tick; at most `n₀` firings/tick is structural — no per-rule cap | The old per-rule cap decoupled rate from abundance, so there was no stable equilibrium to tune to (rate ∝ concentration is the negative feedback that self-balances populations). Exhaustive per-center firing keeps rate ∝ abundance with **zero knobs**, and the snapshot makes termination structural (no runaway inside a tick; chains advance one hop per tick). One-time deterministic output change for every transform-using config (golden re-captured); breaking TOML change (`max_firings` rejected). |
| Death | empty `products` = consume the ingredients and spawn nothing (no `Rng`, energy knobs ignored) | Total count could only grow (sources + splits in, capped fusion out) — the fuel pile-up seen while tuning `config.toml`. Death is the mass sink that balances sources; momentum is discarded by design ("death-with-blast" annihilation is a non-goal, revisit if wanted). |
| Mobile source particles | each `[[sources]]` entry is a **real, immortal particle** (`is_source`) of its color: placed at `(x, y)` with config velocity `vx`/`vy`, it participates in forces/integrate/wrap/collide like any particle and keeps emitting at `rate` from its live position; `transform` never selects it (no rule can consume or delete a source) | A stationary emitter is a point of eternal "magic"; making it a particle lets sources drift, be herded by the chemistry, and leave trails, while "can't be deleted" keeps the mass inflow guaranteed. `vx`/`vy` are the velocity vector (no trig in the resolved config — cross-machine determinism). Sources draw no `Rng` (velocity is config, not sampled), so the draw order is unchanged. One-time deterministic output change for configs **with sources** (golden re-captured; source-free configs are bit-identical). |
| Source spawn grace + spacing | `transform` now snapshots the reaction set **at tick start, before `emit`** (`tick()` captures `n₀` and passes it to `transform(n₀)`), so anything born during the tick — emitted particles *and* transform products — is inert until next tick; plus an opt-in per-source `spawn_radius` (default `0.0`) that jitters each spawn by a uniform square `(dx, dy) ∈ [-spawn_radius, +spawn_radius)²`, torus-wrapped | A source emitted a coincident stack of particles that reacted — and died — in the same tick they spawned (the "source die-off"). Grace is the real fix: a 1-tick eligibility delay, `Rng`-neutral (a deterministic count), no per-particle field and no config knob. `spawn_radius` only breaks up the coincident pile (visual polish); it is not sized to exceed reaction `radius` and is not a reaction-avoidance mechanism. `spawn_radius == 0` draws no `Rng`, so omitted/zero configs keep the exact current sequence; only sourced configs shift (one-time, golden re-captured; source-free configs bit-identical). |
| Configurable spawn grace | the 1-tick grace became a per-particle **`age`** (complete ticks survived, incremented at the end of each tick **after** transform) with a top-level `spawn_grace` knob (default `1`, `u32`, `0` legal): `transform` selects only particles with `age >= spawn_grace` as centers **and** partners; initial particles and sources are born mature (`age = spawn_grace`); emissions and products are born `age 0` | The 1-tick grace "wasn't enough": a newborn still drifted ~`initial_speed·dt` before reacting and died almost immediately, and `spawn_radius` never affected single-ingredient death/maturation rules. A longer, configurable delay ("8 ticks") gives a visible, tuneable population cloud. The default `1` is **bit-identical** to the shipped snapshot grace (the golden passes unchanged — it pins the default; `spawn_grace == 0` opts into react-in-the-birth-tick). Age is a deterministic counter — no `Rng` draws, `PTS1`/`VERSION` untouched. Non-goals: still a cohort die-off at the grace boundary (steady state `rate × spawn_grace`); chains slow to 1 hop per `spawn_grace` ticks; gating only source emissions (not products) is a flagged follow-up if chains feel too sluggish. |
| Dropped: thermal bath / emitter jets | mechanisms 4 (`temperature`) and 5 (directional emitter jets) from the exothermic discussion are **not** implemented | Recoil/blast proved sufficient to restore motion; revisit separately if they don't (plan.md §10). |
| Recording | N frames for N ticks; color+pos only; versioned | Matches "one frame per tick"; minimal but sufficient for replay. |
| Determinism | stable order, fixed pair order, fixed-reduction-order threading | The product's core promise; beats raw throughput. |
| Threading | `rayon`, force step chunked by `workers` (default 8) into disjoint buffers + serial chunk-index fold | Speed without losing determinism: thread count/scheduling can't change the result. `workers` joins the determinism tuple; `workers = 1` == the canonical serial decomposition. |
| Wrap | `wrap_pos` clamps `rem_euclid`'s result: a true remainder within half an ulp below `size` rounds up to exactly `size`, which would break `0 <= x < size`; it maps to `0.0` (the same torus point) | The Particle Life model makes the edge reachable (asymmetric post-collide positions feed the toroidal transform centroid); one deterministic rounding-clamp (plan.md §1.5 deviation). |
| GPU backend | **dropped** (was planned as an optional wgpu accelerator, plan.md §2) | B1 worked at small scale, but the wgpu 30 readback map-state failed nondeterministically after sustained submission batches (map rejected / buffer reported invalid; root cause in the wgpu API/core lifecycle, not our kernels). Not worth the milestone; no GPU code remains, and the CPU canonical path was never touched. Revisit with a newer wgpu or pooled staging + `map_buffer_on_submit`. |
| Interactive cadence | time-budget the sim per frame (`MAX_SIM_SECS_PER_FRAME`) and drop the backlog when the budget is hit | A heavy config at high speed compounds owed ticks into a freeze ("spiral of death"); dropping the backlog makes it degrade smoothly to its throughput ceiling instead. |
| Collision hash | touch-sized cell `max(2·radius, max(x,y)/512)`, separate from the force hash | Collision only cares about the touch distance; the force-sized cell walked ~20× too many pairs. Deterministic: same pair *set*, new canonical resolution order (golden re-captured). |
| Random config generation | `gen` subcommand: a seeded `ChaCha8Rng` shapes a complete config; a **motif backbone** (see "Generator reaction-graph motifs" below — originally always the linear chain: root source → every non-source in order → terminal death rule, plus each other source → chain head) forces reachability (G1) and extinction (G2), then monotone random extras add richness; `generate` serializes via the `Raw*` `Serialize` impls, re-parses through `Config::from_toml`, and re-runs both fixpoint checks before returning | Hand-writing working chemistry is fiddly and easy to get wrong (colors that can never be produced or removed — exactly what the tuning effort hit); the two graph properties are what "the chemistry is well-formed" means. Balance/steady-state is explicitly out of scope (that is the hand-tuned part; plan.md "Random config generator CLI"). The generator's RNG is config-generation-only — not part of the sim determinism tuple. |
| No single-particle transformations | every generated rule consumes `2..=5` ingredient particles (same color allowed, smaller more probable) and produces `0` (death) or `1..=10` particles (smaller more probable); the backbone uses the root source as a catalyst (`{s_0, s_0} → {n_0}`, `{n_i, s_0} → {n_{i+1}}`, `{n_{M-1}, s_0} → ∅`) | One-particle conversions felt "cheap" and made the chemistry too permissive; requiring ≥ 2 reactants makes reactions feel like real chemistry while the catalyst keeps G1/G2 exact (always-derivable + every color extinguishable). Counts are weighted small (`pick_small` linear decay) so configs stay lively instead of demanding huge ingredient piles. Enforced by `no_single_particle_rules` inside `generate` and pinned by grid/statistical tests. |
| Collision detection | parallel over `workers` chunks + serial resolution in chunk order | Detection is the expensive, embarrassingly parallel part; resolution mutates shared particles and is order-sensitive (must stay serial). Bit-identical to serial detection. |
| Cell size | two grids: force `max(max_radius, 2·radius)`; collision touch-sized, capped 512 cells/axis | One hash can't serve both steps efficiently; two instances keep both rebuilds reallocation-free. |
| Window | `Window::new` not `#[macroquad::main]` | Headless must open no window. |
| wasm | headless core + canvas, no macroquad | Browser demo without duplicating physics; entropy avoided via explicit seeds. |
| Mass (inertia) | per-color `mass` (`[[particles]] mass`, default `1.0`, validated `> 0` finite), resolved into `Config.masses`; the force step applies `a = F/m` after the chunk fold; transforms conserve **mass-weighted** momentum (`v_share = P/M_out`, impulses `±I·û/m`) | Momentum becomes a first-class invariant (`p = m·v`): heavier particles are pushed less and Newton's third law conserves momentum exactly, pair by pair and firing by firing. Mass is per color (particles of a color are identical; the recording stores only `color_index`/`x`/`y`), so no format change. `m = 1.0` is bit-identical to the pre-mass code (`x/1.0 == x` exactly) — no gratuitous output change. Mass is config data, never sampled: no new `Rng` draws (plan.md "Mass (weight) + momentum"). |
| Friction default | `friction` default `0.5` → `0.0` | Friction is the entropy sink that dissipates momentum; with momentum as a first-class invariant the default turns it off (users can still set it explicitly). One-time trajectory change for every config that *omits* `friction` (including the golden — re-captured; the change is friction-default, not mass). |
| Generator reaction-graph motifs | the always-linear backbone became a **weighted-random topology template** drawn from the seeded RNG: `chain`, `cycle` (tail feeds back near the head, drained by a `{n_t, n_t} -> ∅` tap), `branch` (fork into two sub-chains sharing one death sink, forked with *distinct* ingredient sets `{n_0, s_0}` / `{n_0, n_0}`), `competing` (two source-driven pipelines eating each other's tails; needs `S >= 2`), `autocatalytic` (`{A, B} -> {B x2}` with `mass(A) > mass(B)`). Each template is only eligible when the world is big enough to express it, so `N = 2` always resolves to `chain`. The drawn motif is written into the provenance header. | A single linear pipeline makes every generated world the same shape — mass walks down one line and dies. Cycles, forks, competition and self-replication are the four topologies that actually produce *different-looking* worlds (standing loops, two-tone territories, propagating fronts). G1/G2 stay **structural**, not searched: every motif is built with a spanning production path from a source to every non-source and a death path from every color, and the fixpoints in `verify` are kept purely as the safety net. The whole construction changed, so the bytes a given seed produces changed once — an accepted one-time change, like the `dt`/`friction` constants and the mass ladder before it (the generator's RNG is generation-only and never part of the sim determinism tuple). |
| Generator mass ladder | all sources share `src_mass = U[2, 4]`; non-source masses form a **per-depth** non-increasing ladder `lvl[0] = U[1, src_mass)`, `lvl[d+1] = max(0.25, lvl[d]·U[0.6, 0.95])`, so every non-source mass is strictly `< src_mass` | Capping the ladder below `src_mass` makes **every** catalytic rule `{X, cat} -> {Y}` mass-decreasing by algebra (`mass(X) + src_mass > src_mass > mass(Y)`), for every motif, with no per-motif mass reasoning and no retry loop. `lvl[0] >= 1` also forces `lvl[1] = lvl[0]·U[0.6,0.95]` off the `0.25` floor, which is exactly the strict `mass(A) > mass(B)` the autocatalytic rule needs — derived, not searched. |
| Chemistry-aware attraction | the matrix is built **from the reaction graph** instead of i.i.d. noise: (1) every distinct co-ingredient pair of a rule draws `[0.3, 1.0]` (a `quantity >= 2` entry constrains that color's *self* pair the same way), (2) unconstrained product↔ingredient pairs draw `[-0.9, -0.2]`, (3) each color draws a role — clusterer / gas / shell — filling self-attraction and the leftovers from role-pair templates with jitter, ~55% of leftovers emitted (the rest stay neutral), (4) `cycle`/`autocatalytic` rules get `release_speed ∈ [2, 8]` with p = 0.8, plain conversions p = 0.15, death rules always `0`. First constraint wins, and the co-ingredient pass runs first. | A rule only fires when its ingredients form a mutual clique within `radius`, so i.i.d. attraction silently killed most of the generated chemistry — the reagents simply never met. Deriving the matrix from the graph makes the chemistry *run*; expelling products from their reagents is what turns a reaction into a visible front instead of one lump; roles give the leftover pairs a structural intent (blobs / gas / membranes) instead of noise. Energy follows topology because a friction-0 world needs its exothermic rules where the loops are. |
| Flow-based counts / rates / palette | source `rate` scales with the pipeline length (`U[0.5,2]·(1 + 0.2·len)`, capped 12); initial counts are a steady-state estimate `inflow × residence × 0.85^depth` with jitter, clamped `200..=4000` (source colors × 0.5); the palette is golden-angle hue stepping in HSL — one hue family per pipeline/branch with a saturation/lightness gradient along depth, saturated accent hues for sources, duplicates nudged `+1` until distinct | Uniform-random counts starved the far end of long pipelines and uniform-random 24-bit colors made chains unreadable. Tying counts to `rate × residence` keeps every depth populated, and a hue family per pipeline makes a transformation *read* as a color shift — you can see the chemistry running. HSL→RGB is implemented inline (five lines) rather than adding a color dependency. |
| Generator audition | `--audition K` (default 6, `0` = off): `K` candidates from `splitmix64` sub-seeds of the master seed, each run headless through the **real `Sim`** for 2000 ticks and scored `0.35·liveliness + 0.25·activity + 0.15·dynamism + 0.25·spatial` (population floors + total in `[0.2x, 5x]`; fraction of rules that plausibly fired, approximated from population deltas; mean per-color coefficient of variation; 16×16 occupancy entropy peaking at ratio 0.75, between "uniform gas" and "dead lump"). Best score wins, ties break to the lowest index. | The graph guarantees say a world is *well-formed*, not that it is *worth watching* — balance was explicitly out of scope, and the gap showed. Auditioning against the real sim is the only honest measure of "alive", and it is the generator's job, not the user's. Activity is approximated from population deltas rather than adding a per-rule firing counter, so `sim.rs` stays untouched. `audition = 0` is byte-identical to the single-candidate path and constructs no `Sim`, keeping the library's "generate never runs physics" property available. The winner's header records the sub-seed, so `--seed <sub> --audition 0` reproduces it alone. |
| Generator mass-decreasing chemistry (G3) | `gen` always emits `friction = 0.0` and only **mass-decreasing** rules (`Σ input mass > Σ output mass`): sources share `src_mass = U[2,4]`, `m(n_0) = U[0.25, 2·src_mass)`, the chain is non-increasing (`× U[0.6,0.95]`, floor `0.25`), extras retry ≤ 5× and fall back to death; `all_mass_decreasing` self-checked in `generate` | The mass feature turns mass into speed ("mass → energy" chemistry) while momentum stays conserved — so a generated world is guaranteed not to gain mass from thin air (the backbone catalyst rules would otherwise violate the invariant). Retries + death fallback keep termination and G1/G2 intact. One-time change to generated configs for a given seed (draw order moved: masses are drawn after the shuffle). |
