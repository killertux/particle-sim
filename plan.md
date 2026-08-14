# plan.md — Particle Life physics (A)

Status: **DONE** (Part A implemented and verified; Part B dropped — see §2).

This replaces the completed P1/P2 plan (graceful interactive degradation + fused force
magnitude), which is **DONE** and documented. It also supersedes that plan's model: our force
rule is now the linear `a·fs·(1 − d/cutoff)` with no damping, and this plan replaces it with the
Particle Life model (tent + universal short-range repulsion + friction) in **Part A**. The
originally-planned Part B (an optional wgpu GPU backend) was **dropped** during implementation
(§2).

Part A comes from a study of `github.com/DicSo92/SandboxScience` (cloned to `/tmp/SandboxScience`,
read but not copied): its CPU loop is `components/particle-life/ParticleLifeCpu.vue` (`getForce`
+ `updateParticles2D`).

- **A** answers "why does it look more alive": it is the *force model*, not the engine. A is a
  deterministic, ~100-line change to `config.rs` + `sim.rs` + the TOML schema.

> **Licensing.** SandboxScience is AGPL-3.0. We port the *model* and the *algorithm* (both are
> public, well-known: Particle Life is Tom Mohr's formulation), and write all Rust **from
> scratch**. No SandboxScience file is copied or transcribed.

---

## 0. Context

Measured today (CPU, release, seed 1, workers 8 — the P1/P2 plan's final numbers, quoted for
context):

| workload | ms/tick |
|---|---|
| `perf.toml` (100k, force-heavy) | ~24.5 |
| `collide.toml` (60k, collision) | ~86.8 |
| `emit_transform.toml` (24.5k, emit/transform) | ~461.8 |

`forces` is ~86% of `perf.toml`. This plan changes *what a force is* (the emergent "life" comes
from the shape of the force curve, a stable rest distance, universal repulsion, and per-tick
friction — §1.4). It does **not** make the tick faster (see §6).

---

## 1. Part A — Particle Life force model (deterministic, CPU)

### 1.1 What changes in the model

| | today | after A |
|---|---|---|
| force curve | linear `a·fs·(1 − d/cutoff)`, strongest at `d=0` | tent: `0` at `min_radius` and `max_radius`, peak `a·fs` at `mid` |
| range | `cutoff = interaction_radius_max · |a|` (range shrinks with `a`) | `max_radius`, **independent** of `a` |
| short range | only pairs with `a < 0` repel | **universal** repulsion `repel·(d/min_radius − 1)` below `min_radius` |
| rest distance | none (attractive pairs collapse to contact) | `min_radius` (attraction above, repulsion below) |
| damping | none (energy conserved) | `v *= 1 − friction` every tick |

The behavioral payoff: every pair gets a **stable equilibrium separation** (`min_radius`), so
like-colored particles crystallize into evenly-spaced membranes/chains instead of collapsing;
**friction** dissipates energy so structures form and persist instead of staying a boiling gas;
the **decoupled range** lets a weak attraction still reach the full `max_radius`.

### 1.2 TOML format changes

Rename one key and add three (all validated; `#[serde(deny_unknown_fields)]` stays on):

```toml
# before
interaction_radius_max = 80.0

# after
min_radius = 20.0     # NEW  rest distance / repulsion boundary (default 20.0)
max_radius = 80.0     # RENAME of interaction_radius_max (default 80.0)
repel      = 1.0      # NEW  universal short-range repulsion strength (default 1.0)
friction   = 0.5      # NEW  per-tick velocity damping, v *= 1-friction (default 0.5)
```

- `particle_radius`, `dt`, `force_scale`, `workers`, `[[particles]]`, `[[sources]]`,
  `[[particles-attraction]]`, `[[particles-transformations]]` are unchanged.
- `attraction` keeps meaning "rule factor" (tent peak) in `[-1, 1]`; `force_scale` keeps meaning
  "global gain" (it multiplies both the tent and the repulsion, exactly like Particle Life's
  `forceFactor`, so a negative `force_scale` still inverts everything).

### 1.3 `config.rs` changes

1. `RawConfig`: rename `interaction_radius_max` → `max_radius`; add `min_radius`, `repel`,
   `friction` with defaults (`default_min_radius` = 20.0, `default_max_radius` = 80.0,
   `default_repel` = 1.0, `default_friction` = 0.5).
2. `Config`: rename `interaction_radius_max` → `max_radius`; add `min_radius`, `repel`,
   `friction` (all `f32`).
3. `resolve` validation:
   - `min_radius` `positive_finite`.
   - `max_radius` `positive_finite`, and **`max_radius > min_radius`** (strictly) — otherwise
     the tent's half-range `(max_radius − min_radius)/2` is `0` (division by zero). Error message
     names both keys.
   - `repel` finite and `>= 0.0`.
   - `friction` finite and in `[0.0, 1.0]` (`1.0` = full stop every tick; degenerate but legal).
4. `Display`: print the new keys (drop `interaction max:`).

### 1.4 `sim.rs` changes

**Force model** (replaces `force_magnitude_fused` and the `force_cutoff`/`inv_cutoff` precompute):

```rust
/// Particle Life magnitude for an active pair (d in [0, max_radius]).
/// Returns the raw value; the caller multiplies by `force_scale`.
///   d <  min_radius : universal repulsion,  -repel at d=0, 0 at d=min_radius
///   min_radius<=d<max_radius : tent, peak `attraction` at d=mid, 0 at both ends
///   d >= max_radius : 0 (caller early-outs before the sqrt)
pub(crate) fn force_magnitude_particle_life(
    attraction: f32, d: f32, min_radius: f32, mid: f32, inv_half_range: f32, repel: f32,
) -> f32 {
    if d < min_radius {
        repel * (d / min_radius - 1.0)
    } else {
        attraction * (1.0 - (d - mid).abs() * inv_half_range)
    }
}
```

- In `Sim::new`, **delete** the `force_cutoff` / `inv_cutoff` vectors and the `Sim` fields
  (`force_cutoff`, `inv_cutoff`); they are no longer read. The force body needs only the scalar
  `min_radius`, `max_radius`, `mid = (min_radius + max_radius) * 0.5`,
  `inv_half_range = 2.0 / (max_radius - min_radius)`, `max_radius²`, and `repel` — all computed
  once per tick in `forces()` (a handful of scalar ops) and passed through `ForceContext`.
- `ForceContext`: drop `cutoff`/`inv_cutoff`; add `min_radius`, `max_radius` (or
  `max_radius2 = max_radius * max_radius`), `mid`, `inv_half_range`, `repel`.
- Rewrite the pair tail of `accumulate_chunk`:

```rust
let d2 = dx * dx + dy * dy;
if d2 >= max_radius2 { return; }        // beyond range — skip the sqrt
if d2 == 0.0 { return; }                // coincident: no direction
let ci = particles[i].color_index as usize;
let cj = particles[j].color_index as usize;
let a = attraction[ci][cj];
let d = d2.sqrt();
let raw = force_magnitude_particle_life(a, d, min_radius, mid, inv_half_range, repel);
let m = raw * force_scale;
if m == 0.0 { return; }                 // exact zero (d == min_radius/max_radius, or a == 0 in tent region, or force_scale == 0)
let inv = 1.0 / d;
let (ux, uy) = (dx * inv, dy * inv);
acc[i].0 += ux * m;  acc[i].1 += uy * m;
acc[j].0 -= ux * m;  acc[j].1 -= uy * m;
```

Notes:
- The `a == 0.0` sqrt-skip is **gone** — repulsion is independent of `a`, so an `a == 0` pair
  still repels below `min_radius`. The only sqrt skip left is the squared-range early-out.
- The `m == 0.0` guard stays (it now also covers the exact `d == min_radius`/`max_radius` and
  the `a == 0` tent region; `m` is never spuriously negative — see symmetry below).
- **Equal-and-opposite still holds exactly.** `attraction` is symmetric (first-rule-wins fills
  both `[a][b]` and `[b][a]`), `d` is symmetric, and `min_radius`/`mid`/`inv_half_range`/`repel`
  are global scalars, so `force(i,j) == force(j,i)` and the `−` term is exact. The pair-once +
  chunk-fold structure is untouched.

**Integrate (friction):**

```rust
fn integrate(&mut self) {
    let dt = self.cfg.dt;
    let damping = 1.0 - self.cfg.friction;
    self.particles.par_iter_mut().for_each(|p| {
        p.vx *= damping;
        p.vy *= damping;
        p.x += p.vx * dt;
        p.y += p.vy * dt;
    });
}
```

(Friction first, then position — matches Particle Life's `v *= …; pos += v·dt`. Per-particle and
order-independent, so `par_iter_mut` stays bit-identical to serial.)

**`cell_size`:** use `max_radius` in place of `interaction_radius_max`
(`max(self.cfg.max_radius, touch_distance(self.cfg.particle_radius))`).

**`collide` stays as-is** (a safety net). After A, `min_radius = 20 ≫ touch = 4`, so the
universal repulsion keeps particles apart and `collide` becomes mostly inert on life-like configs.
It is deliberately not removed (tick order is sacred; see §1.5).

### 1.5 Determinism

- Tick order (`emit → forces → integrate → wrap → collide → transform`) unchanged.
- `workers`-chunked, pair-once, equal-and-opposite, fixed fold order — unchanged. `workers = 1`
  still equals the serial decomposition.
- Friction is a deterministic per-particle scalar op (no wall-clock, no thread scheduling).
- **This is an output change** (new force curve + damping): regenerate the
  `workers_1_is_bit_identical_to_prerefactor` golden (and its provenance comment). Recording
  format `PTS1`/`VERSION = 1` is unchanged (the *bytes* change, not the layout).

### 1.6 Tests

- Config: `min_radius`/`max_radius`/`repel`/`friction` defaults; `max_radius <= min_radius`
  rejected; `repel < 0` and `friction` out of `[0,1]` rejected; update `example_config_resolves`
  and `minimal_config_applies_defaults` for the renamed/added keys.
- Force model (`pub(crate)` helper, directly testable):
  - repulsion region: `d=0 → -repel`, `d=min_radius → 0`, monotonic in between;
  - tent: `d=min_radius → 0`, `d=mid → attraction`, `d=max_radius → 0`;
  - `a == 0` still repels below `min_radius` (the key behavioral difference);
  - symmetric/equal-and-opposite (reuse the existing sign/direction tests, which keep passing
    for sign, and add a magnitude symmetry check).
- Friction: velocity decays by exactly `1 − friction` each tick (a 2-particle hand config).
- Regenerate the golden (§1.5); `parallel_equals_serial_chunks`,
  `collision_detection_parallel_equals_serial`, `same_seed_is_deterministic` remain
  self-consistency and keep passing. Verify the recording golden-byte test still passes (it pins
  the *format*, not physics).

### 1.7 Config-file migration

- `perf.toml`: `max_radius = 80.0`, `min_radius = 20.0`, `repel = 1.0`, `friction = 0.5`
  (life-like; the force benchmark now exercises the tent + repulsion branches).
- `example.toml`: same life-like values (this is the "does it look alive" demo).
- `collide.toml`: `max_radius = 12.0`, `min_radius = 1.0`, `repel = 0.0`, `friction = 0.0` —
  keeps it a **pure collision** benchmark (no universal repulsion, no damping, no attraction →
  forces are all zero, collide path unchanged).
- `emit_transform.toml`: `max_radius = 60.0`, `min_radius = 20.0`, `repel = 1.0`,
  `friction = 0.0` (keep it emit/transform-stressing; re-baseline).

---

## 2. Part B — optional GPU backend (wgpu compute): **dropped**

The wgpu backend was **implemented far enough to hit a blocking reliability wall and dropped**
from this milestone. What happened, recorded honestly:

- The full B1 skeleton was built and worked at small scale: headless wgpu device, counting-sort
  binning + Hillis–Steele prefix sum + neighbor-gather forces + advance (all WGSL written from
  scratch), a feature gate, `--backend cpu|gpu`, `bench --backend gpu`, and a CPU/GPU parity test
  that passed (100 particles, 20 ticks: max position delta ≈ 1.0).
- The readback pattern then failed **nondeterministically** after sustained batches of GPU work
  (~50–290 un-polled ticks, threshold varied run to run): the staging-buffer map was rejected
  (`BufferAsyncError`) or the buffer reported invalid mid-submission. Root cause was never pinned
  exactly — it lives in the wgpu 30 API/core map-state lifecycle (map rejection via
  `map_context.mapped_range`, then `Fallible::Invalid` buffer creation after enough work), not in
  our kernels (a Validation error scope around the tick submissions stayed clean).
- Rather than burn the milestone on an optional accelerator, **B is dropped**. The CPU engine
  keeps every guarantee; the deterministic Part A stands alone.

Decision log entry: "GPU backend dropped (wgpu 30 readback map-state reliability); revisit with a
newer wgpu, a dedicated readback thread, or `map_buffer_on_submit` + pooled staging buffers, and
re-open this plan section." Nothing from the B1 code remains in the tree; `Cargo.toml` has no
wgpu/bytemuck/pollster, and no `gpu` feature.

## 3. Measurement-first workflow

Follow the established convention: baseline in Phase 0, re-measure after each phase, record in
the tables at the bottom. Commands (target-dir pinned per the gotcha):

```sh
cargo build --release --example bench --target-dir /Users/clemento/Dev/Projects/particle-sim/target
cargo test --release --target-dir /Users/clemento/Dev/Projects/particle-sim/target
./target/release/examples/bench 200 perf.toml collide.toml emit_transform.toml
cargo test --release --target-dir /Users/clemento/Dev/Projects/particle-sim/target -- --ignored profile_phase_breakdown --nocapture
# live check: cargo run --release -- run example.toml   (is it "alive"?)
```

---

## 4. Execution order

1. **Phase 0 — baseline.** `bench` + phase breakdown on the three workloads; record below.
2. **Phase 1 — Part A.** `config.rs` + `sim.rs` + configs; tests; regenerate golden; re-baseline;
   manual live check of `example.toml` (tune `min_radius`/`max_radius`/`repel`/`friction` until it
   reads as "life-like"). Record numbers.
3. **Phase 2 — docs** (§5). *(Part B1 was planned here; dropped — §2.)*

---

## 5. Docs to update

- **ARCHITECTURE.md** — §5 "Force rule" (tent + repulsion + friction; decoupled range); §9
  (interactive loop unchanged — no GPU mode); §12 performance (post-A rows only); §13 decision
  log (new force model; GPU backend dropped + why; AGPL boundary note).
- **AGENTS.md** — gotchas: the force magnitude is the Particle Life tent + universal repulsion
  (changing it changes output → regen golden); friction in `integrate`; `max_radius`/`min_radius`
  (renamed from `interaction_radius_max`); `wrap_pos` clamps `rem_euclid`'s `size` rounding.
- **README.md** — TOML schema for the new keys (`min_radius`/`max_radius`/`repel`/`friction`,
  `interaction_radius_max` renamed); no GPU section (backend dropped).

---

## 6. Risks / non-goals

- **A changes the canonical trajectory** (new curve + friction) — accepted; regenerate the golden.
  Recording format untouched.
- **A does not make the tick faster** — it may be a hair *slower* (one extra branch per pair,
  repulsion needs the sqrt even for `a == 0`). The win is behavioral.
- **Part B dropped** — see §2: the wgpu 30 readback map-state issue was not worth the milestone;
  no GPU code remains, and the CPU determinism guarantee is untouched (there was never any GPU
  code in the canonical path).
- **Non-goals for now:** per-color-pair `min_radius`/`max_radius` matrices (SandboxScience's
  extra variety; classic Particle Life uses global radii — revisit only if global radii prove
  insufficient); SIMD on the CPU force loop; the GPU backend (§2).

---

## Baseline (Phase 0) — measured 2026-08-14, load avg ~4, release, seed 1, workers per config

3 interleaved runs of `bench 200`; the middle value is reported. Phase breakdown on
`perf.toml` (60 ticks): forces 20.301 ms/tick (85.6%), collide 3.189 (13.4%), integrate
0.079, wrap 0.146, emit/transform ~0, total 23.716.

| workload | ms/tick (CPU) |
|---|---|
| perf.toml | 24.7 (24.215 / 24.865 / 24.706) |
| collide.toml | 82.7 (83.714 / 82.749 / 82.467) |
| emit_transform.toml | 423.9 (423.921 / 425.378 / 423.671) |

## After Part A — measured 2026-08-14, same load/session protocol as Phase 0

3 interleaved runs of `bench 200`; middle value reported. Phase breakdown on `perf.toml`
(60 ticks): forces 20.685 ms/tick (86.8%), collide 2.914 (12.2%), integrate 0.082, wrap
0.146, emit/transform ~0, total 23.828 (pre-A: forces 20.301, total 23.716 — ~neutral,
forces +1.9% as predicted in §6: the `a == 0` sqrt-skip is gone and the uniform
`max_radius` reach does more sqrts than the old `|a|·max_radius` cutoffs).

| workload | ms/tick | note |
|---|---|---|
| perf.toml | 24.9 (24.862 / 24.866 / 25.293) | force model now tent+repel+friction |
| collide.toml | 86.2 (86.217 / 86.802 / 85.817) | repel=0/friction=0 → unchanged path, but +4%: the force step still scans and sqrts every in-range pair before the `m == 0.0` guard (no `a == 0` skip) |
| emit_transform.toml | 229.7 (226.795 / 229.659 / 232.796) | ~2× faster than 423.9: the new physics spreads the source pile (rest distance 20, friction 0) so far fewer close pairs and far fewer transforms fire (24498 vs 24494 particles) |

### Deviations from the plan (Phase 1)

1. **`wrap_pos` clamp (bug the new model exposed).** `rem_euclid`'s f32 result can round up to
   exactly `size` when the true remainder is within half an ulp below `size` (the toroidal
   transform centroid landed at `-3.1e-6 mod 100` → `99.999997` → `100.0`). Pre-A physics
   never reached it; the new model's asymmetric post-collide positions make it reachable, and
   a particle at `x == x_size` breaks the `0 <= x < size` invariant. `wrap_pos` now clamps
   `size` → `0.0` (same torus point). Pinned by a new `wrap_pos_edge_cases` assert; the golden
   was regenerated after this change.
2. **Transform tests isolate forces.** `transformation_consumes_and_spawns`,
   `transformation_quantity_requires_mutual_touch`, and `transformation_centroid_respects_the_torus`
   now set `repel = 0.0, friction = 0.0` (same rationale as collide.toml: the life-like
   defaults' universal repulsion pushes an exactly-touching pair apart before collide, which
   is correct new-model behavior but obscures the transform logic the tests pin).
3. **The interactive cadence change rides along.** This working tree also carries the
   superseded P1/P2 plan's spiral-of-death guard (`src/render.rs`:
   `MAX_SIM_SECS_PER_FRAME`, `accumulate_ticks`, `settle_cadence`, the time-budgeted live
   loop — previously uncommitted). It is unchanged by this milestone and documented in
   ARCHITECTURE.md §9; it is listed here so the scope of the uncommitted delta is explicit.
4. **Tent boundary skip (review finding).** The pair body now returns when the f32 `sqrt`
   rounds `d` up to exactly `max_radius` (even though `d2 < max_radius²`), so the tent's
   boundary factor — which can round far from 0, even negative, on degenerate narrow tents —
   never applies. Bit-identical for all shipped configs and the golden (their boundary
   factor is exactly 0.0); the oracle mirrors the skip.

### Post-review addition — random initial / emitted velocities (`initial_speed`)

User request: "at the start, every particle should have a random velocity and direction; the
same for particles emitted by a source." Implemented as a config key, **`initial_speed`**
(default `10.0`, validated `>= 0`), used by both `Sim::new` (initial placement) and `emit`
(spawned particles):

- Every placed/spawned particle gets a **uniform random direction** and a magnitude uniform
  in `[0, initial_speed]`. The direction is sampled by **rejection in the unit disc**
  (draw `(dx, dy)` uniformly in `[-1, 1]²` until `0 < dx²+dy² ≤ 1`, then normalize) —
  deliberately **not** `(cos θ, sin θ)`, because f32 trig is not bit-stable across
  platforms and would break the "byte-identical on any machine" guarantee.
- The seeded `Rng` is now **retained on `Sim`** so `emit` can draw (previously it was only
  used in `Sim::new`). Draw order is fixed (position, then velocity; rejection samples
  variable), so determinism holds. `initial_speed = 0` skips the velocity draws entirely and
  is **byte-identical to the pre-feature code** (including placement).
- Config migrations: `perf.toml`/`example.toml`/index.html `initial_speed = 10.0`
  (life-like); `collide.toml`/`emit_transform.toml` `initial_speed = 0.0` (their
  benchmark character — frictionless ballistic velocities would destroy the
  collision/transform workloads).
- Tests: `random_velocity_helper_magnitude_and_direction`,
  `initial_placement_has_random_velocities`, `emission_spawns_with_random_velocity`;
  ~26 force/transform tests now set `initial_speed = 0.0` to keep testing rest-start
  physics in isolation. The golden was re-captured from this tree (it uses the default
  `initial_speed = 10`, so it exercises the placement and emission Rng draws).
- Cost: the feature is creation-time only (one `random_velocity` per placed/spawned
  particle), so per-tick cost is unchanged. A re-bench of `perf.toml` under heavy load
  (load avg ~14, three runs: 32.0 / 29.0 / 24.1 ms/tick) brackets the pre-feature 24.9 —
  the spread is load, not the feature; the "After Part A" numbers above still stand.

## After Part B1 — not applicable (Part B dropped, §2)

There are no CPU-vs-GPU rows: the wgpu backend was removed from the tree during implementation
(§2), so no GPU measurement was ever recorded here. The Part A numbers above are the final
baseline for this plan.
