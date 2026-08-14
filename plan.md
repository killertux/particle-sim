# plan.md — Faster tick: collision-scaled hash (A), force sqrt skip (B), parallel collision detection (C)

Status: **DONE.** All phases complete: baseline captured (Phase 0), B/A/C implemented with
tests green (§8), after-measurements recorded (bottom tables), docs updated
(ARCHITECTURE/AGENTS/README, Phase 4). The wasm demo still builds and is bit-identical to
native at workers 8 (node harness 14/14). B and C are bit-identical; A reordered collision
resolution, so the `workers = 1` golden was re-captured (§8.2).

---

## 1. Why (profiling summary)

Profiling (`sample`, the built-in macOS sampler, plus the `profile_phase_breakdown` ignored test)
on the 100k-particle `perf.toml` shows where the time goes:

| phase | ms/tick | % | parallel? |
|---|---|---|---|
| `emit` | 0.00 | 0% | — |
| `forces` | 18.92 | 37% | ✅ rayon |
| `integrate` | 0.13 | 0.2% | ✅ rayon |
| `wrap` | 0.20 | 0.4% | ✅ rayon |
| **`collide`** | **31.91** | **62%** | ❌ serial |
| `transform` | 0.00 | 0% | — |
| **total** | **51.15** | | |

Sampling confirms it:

- Rayon workers are parked ~70% of the time (`__psynch_cvwait` ≈ 55k of ~78k samples); the main
  thread spends ~35% of its tick time waiting at `LockLatch::wait_and_reset` (load imbalance on
  the 4P+4E Apple-Silicon cores).
- The only substantial parallel work is `ForceContext::accumulate_chunk` (force math).
- For `collide.toml` (60k particles, 109 ms/tick) the serial collision work is even more dominant.

So the parallelization landed on the *smaller* half of the tick. Amdahl's law: with `collide`
still serial at 62%, the best possible speedup from forces alone is `51.15 / 32.2 ≈ 1.59×`.

Reference numbers (release build, `bench` example, fixed seed 1, 8 rayon threads):

| workload | ms/tick |
|---|---|
| `perf.toml` (100k, force-heavy) | ~51.6 |
| `collide.toml` (60k, collision-heavy) | ~108.9 |
| `emit_transform.toml` (8.5k @ 40 ticks) | ~49.1 |

---

## 2. What we'll do

| # | Change | Effect | Output change? |
|---|---|---|---|
| **B** | Skip wasted `sqrt` in the force pair loop (zero-attraction pairs) | forces 18.9 → ~14–16 ms (measured: ~neutral — see bottom tables) | **No** (bit-identical) |
| **A** | Give collision its own touch-sized spatial hash instead of the force-sized one | collide ~32 ms → low single digits on perf.toml (measured: perf 52.1 → 36.7 total — see bottom tables) | **Yes** (collision *order* changes) |
| **C** | Parallelize collision *detection* (resolution stays serial) | collide detection parallel | **No** on top of A (bit-identical) |

A is the big structural win; B is a free, bit-identical micro-win; C recovers parallelism for the
collision-heavy workloads (`collide.toml`) and is bit-identical to the post-A serial collision.

---

## 3. B — skip the wasted `sqrt` (bit-identical)

### 3.1 Problem

`ForceContext::accumulate_chunk` computes `d2.sqrt()` for **every** candidate pair before it
knows whether the pair interacts:

```rust
let d2 = dx * dx + dy * dy;
if d2 == 0.0 { return; }
let d = d2.sqrt();                       // paid for ALL ~7.6M pairs
let a = self.attraction[ci][cj];
let m = force_magnitude(a, d, self.rmax, self.force_scale); // returns 0 for a==0 / d>=cutoff
```

In `perf.toml`, ~40% of pairs are same-color (attraction 0) and many more are beyond the cutoff,
yet every one pays a `sqrt`. The result of that `sqrt` is discarded whenever `m == 0`.

### 3.2 Change

1. Precompute a **per-color-pair cutoff** once at construction (it depends only on config), and
   store it on `Sim` as a flat `Vec<f32>` (length `palette_len²`):

   ```rust
   // in Sim::new
   let p = cfg.palette.len();
   let mut force_cutoff = Vec::with_capacity(p * p);
   for a in 0..p {
       for b in 0..p {
           force_cutoff.push(cfg.interaction_radius_max * cfg.attraction[a][b].abs());
       }
   }
   ```

   (`interaction_radius_max * |a|` is exactly the `cutoff` the old `force_magnitude` recomputed
   per pair, so this is the same value.)

2. Replace `rmax: f32` in `ForceContext` with `cutoff: &'a [f32]` (flat). `palette_len` is
   `attraction.len()` (the matrix is square).

3. Rewrite the pair body to skip the `sqrt` when the pair is guaranteed non-interacting:

   ```rust
   let dx = wrap_delta(self.particles[j].x - self.particles[i].x, self.x_size);
   let dy = wrap_delta(self.particles[j].y - self.particles[i].y, self.y_size);
   let d2 = dx * dx + dy * dy;
   let ci = self.particles[i].color_index as usize;
   let cj = self.particles[j].color_index as usize;
   let a = self.attraction[ci][cj];
   if a == 0.0 { return; }                 // exact: magnitude would be 0.0 — skip sqrt
   if d2 == 0.0 { return; }                // coincident (unchanged)
   let c = self.cutoff[ci * self.attraction.len() + cj];
   let d = d2.sqrt();
   if d >= c { return; }                   // unchanged cutoff check
   let m = a * self.force_scale * (1.0 - d / c); // keep this EXACT expression shape
   if m == 0.0 { return; }                 // covers force_scale == 0.0
   let inv = 1.0 / d;
   let (ux, uy) = (dx * inv, dy * inv);
   acc[i].0 += ux * m; acc[i].1 += uy * m;
   acc[j].0 -= ux * m; acc[j].1 -= uy * m;
   ```

4. Change `force_magnitude` to take the precomputed cutoff: signature
   `force_magnitude(a: f32, d: f32, cutoff: f32, force_scale: f32) -> f32` (drop
   `interaction_radius_max`; keep the `d >= cutoff → 0` and the `a * force_scale * (1.0 - d/cutoff)`
   expression unchanged). Update the `force_magnitude_cases` test to pass explicit cutoffs.

### 3.3 Why it is bit-identical

- `a == 0.0` early-out: the old code computed `d` then returned `0.0` from `force_magnitude`
  (which contributes nothing to any accumulator). Skipping the `sqrt` changes no value.
- `cutoff` precomputed once == the old per-pair `interaction_radius_max * attraction.abs()`
  (same two operands, same multiply).
- The `d >= c` check and the magnitude expression `a * force_scale * (1.0 - d / c)` are
  byte-for-byte the same operations in the same order.

**Regression signal:** the existing `workers_1_is_bit_identical_to_prerefactor` test pins the
pre-threading state, and `workers = 1` == the serial loop. After B, that test **must still
pass unchanged** — it is the proof that B changed no output.

> Optional (NOT bit-identical, skip by default): also early-out `d2 >= c*c` (squared cutoff)
> before the `sqrt` to skip *out-of-range* pairs too. `d2 >= cutoff²` is not exactly equivalent
> to `sqrt(d2) >= cutoff` at the boundary, so this can flip a 1-ulp case and would need golden
> regen. Do it only if the bit-identical version is measured as insufficient; it can be bundled
> with A's golden regen.

---

## 4. A — collision-sized spatial hash (changes output)

### 4.1 Problem

`Sim::cell_size()` returns `interaction_radius_max.max(2.0 * particle_radius)`. In `perf.toml`
that is `max(80, 4) = 80`, so collision detection — which only cares about a **4-unit touch
distance** — walks the full ~7.6M-pair force neighborhood *serially* just to find a handful of
touching pairs (~20× more pairs than necessary). That is the 31.9 ms.

### 4.2 Change

Give collision its **own** hash with a touch-appropriate cell size, leaving the force hash
untouched.

1. Add a second field to `Sim`: `collide_hash: SpatialHash` (init `SpatialHash::default()` in
   `Sim::new`). `hash` stays for forces; `collide_hash` is for collision. Two instances avoids
   the per-tick realloc that a single hash would suffer when the cell size flips 80 ↔ small.

2. Add a collision cell size:

   ```rust
   fn collide_cell_size(&self) -> f32 {
       let touch = 2.0 * self.cfg.particle_radius;
       // Cap the grid so the counting-sort prefix-sum stays cheap even on large
       // sparse worlds (<= 512 cells/axis -> <= ~262k cells); cell >= touch keeps
       // the 3x3 block complete for every touching pair.
       let cap = (self.cfg.x_size.max(self.cfg.y_size)) as f32 / 512.0;
       touch.max(cap)
   }
   ```

   - `perf.toml` (6144²): cell `max(4, 12) = 12` → 512×512 cells, ~170k candidate pairs
     (was 7.6M) — ~45× fewer, with a ~0.2 ms prefix-sum.
   - `collide.toml` (800², touch 12): cell already 12 → A is a no-op there (its old shared cell
     was already `max(12,12)=12`); C handles that case.
   - The `touch.max(cap)` lower bound keeps the 3×3 block correct: two particles within `touch`
     differ by at most one cell in each axis when `cell >= touch`.

3. In `collide()`, rebuild and scan `collide_hash` with `collide_cell_size()` instead of the
   shared `hash`/`cell_size()`. `forces()` keeps using `hash`/`cell_size()` unchanged.

4. `SpatialHash` itself is **unchanged** — `rebuild` already reallocates on grid-size change and
   `for_each_pair`/`for_each_pair_in_range` work for any cell size.

### 4.3 Determinism

A changes **only the collision pair enumeration order**, not the pair *set* (all touching pairs
are still found). Output changes only where overlapping collisions are resolved in a different
order; isolated collisions are unaffected. It is still fully deterministic — just a new canonical
order, exactly like the earlier `workers` change.

**Consequence:** the canonical trajectory changes again, so the `workers_1_is_bit_identical_to_prerefactor`
golden constant must be **regenerated** (re-capture the post-A `workers = 1` state, update the
provenance comment). Recording *format* (`PTS1`, `VERSION = 1`) is untouched.

---

## 5. C — parallel collision detection (bit-identical on A)

### 5.1 Problem

After A, `perf.toml` collision detection is cheap (~0.3 ms), but `collide.toml` still does a
~3.6M-pair detection scan serially (its cell is already 12). Detection is the expensive,
*embarrassingly parallel* part; resolution must stay serial (it mutates shared particles
zero-velocity + separate, and is order-sensitive).

### 5.2 Change

Split collision **detection** into `workers` chunks exactly like `forces`, collect touching pairs
into per-chunk buffers, then resolve serially in chunk order.

1. Replace the `Sim` field `collide_pairs: Vec<(usize, usize)>` with
   `collide_pair_bufs: Vec<Vec<(usize, usize)>>` (length `workers`, initialized in `Sim::new`).

2. Factor the chunk-bound computation into a helper shared by `forces` and `collide`
   (the existing u64-safe `chunks` code in `forces`):

   ```rust
   fn chunk_bounds(n: usize, w: usize) -> Vec<(usize, usize)> {
       let (n_u, w_u) = (n as u64, w as u64);
       (0..w).map(|k| {
           let k_u = k as u64;
           ((k_u * n_u / w_u) as usize, ((k_u + 1) * n_u / w_u) as usize)
       }).collect()
   }
   ```

3. Rewrite the detection half of `collide()`:

   ```rust
   let touch = touch_distance(self.cfg.particle_radius);
   let cell = self.collide_cell_size();
   let x_size = self.cfg.x_size as f32;
   let y_size = self.cfg.y_size as f32;

   for buf in &mut self.collide_pair_bufs { buf.clear(); }
   self.collide_hash.rebuild(&self.particles, self.cfg.x_size, self.cfg.y_size, cell);

   let w = self.cfg.workers as usize;
   let chunks = chunk_bounds(self.particles.len(), w);
   // disjoint borrows, mirroring forces(): particles/hash immutable, buffers mutable
   let (particles, hash, bufs) = (&self.particles, &self.collide_hash, &mut self.collide_pair_bufs);
   rayon::scope(|s| {
       for (k, &(lo, hi)) in chunks.iter().enumerate() {
           let buf = &mut bufs[k];
           s.spawn(move |_| {
               hash.for_each_pair_in_range(particles, lo, hi, |i, j| {
                   let dx = wrap_delta(particles[j].x - particles[i].x, x_size);
                   let dy = wrap_delta(particles[j].y - particles[i].y, y_size);
                   if dx * dx + dy * dy <= touch * touch {
                       buf.push((i, j));
                   }
               });
           });
       }
   });

   // resolve serially in chunk order
   for buf in &self.collide_pair_bufs {
       for &(i, j) in buf {
           /* ...existing resolution body, unchanged... */
       }
   }
   // existing re-wrap loop, unchanged
   ```

4. The resolution body (zero both velocities, separate along the center line, `d2 == 0` → +x)
   and the re-wrap loop are copied **unchanged**.

### 5.3 Why it is bit-identical to post-A serial collision

`for_each_pair` = `for_each_pair_in_range(0, n)` iterates outer `i` in ascending order. Chunk `k`
produces pairs with `i ∈ [lo_k, hi_k)` in the same inner order; iterating the buffers in chunk
order `0..W` therefore yields the **identical pair sequence** as the serial scan. Detection reads
positions before any resolution mutates them (all buffers are filled first), and resolution runs
in that same sequence — so the result is byte-for-byte the same as serial. This mirrors the
existing `parallel_equals_serial_chunks` argument for forces.

---

## 6. Interactions & execution order

- **B** is independent and bit-identical — safe to do first; it must not break any test.
- **A** changes collision ordering (output change) and must regenerate the golden constant.
- **C** is bit-identical *given* A's cell size and detection; do it after A and add its own
  parallel==serial test.

Recommended order: **B → A → C**, measuring after each. A and C together are efficiently
followed by a single golden regen (B needs none).

---

## 7. Expected wins (measure; do not trust until confirmed)

| workload | now | after B | after A | after C |
|---|---|---|---|---|
| `perf.toml` | ~51.6 | ~48–50 | ~20–22 | ~19–21 |
| `collide.toml` | ~108.9 | ~108.9 (forces tiny there) | ~108.9 (A no-op) | ~25–40 |
| `emit_transform.toml` | ~49 @ 8.5k | small | small | detection parallel, but the O(k²) coincident pile at the source point remains (out of scope) |

`emit_transform.toml`'s superlinear cost is the O(k²) collision pairs *within one cell* of the
shared source point (100 particles/tick pile up at one coordinate); A's smaller cell doesn't
reduce a coincident pile, and it is deliberately out of scope here.

> Predictions only — measured, authoritative numbers are in the tables at the bottom of
> this file. A landed below the prediction on `perf.toml` (36.7 ms/tick vs the ~20–22
> hoped; the serial collide scan on that config is smaller than the profile suggested).

---

## 8. Tests

**Existing tests** should keep passing, with two exceptions noted below.

New / changed:

1. **B:** update `force_magnitude_cases` to the new `(a, d, cutoff, force_scale)` signature.
   `workers_1_is_bit_identical_to_prerefactor` **must pass unchanged** after B (proof of no
   output change).
2. **A:** regenerate `workers_1_is_bit_identical_to_prerefactor` (new canonical `workers = 1`
   state; update the provenance comment). Add a collision-coverage test: particles placed so
   they touch **across a cell boundary** under `collide_cell_size()` must still be detected and
   separated (guards the `cell >= touch` invariant).
3. **C:** add `collision_detection_parallel_equals_serial` — run detection once via `rayon::scope`
   and once via a plain `for k in 0..W` loop over the same chunks, assert identical state; this
   locks in "parallelism is a pure optimization" for collision, exactly like the forces test.
4. Keep `parallel_equals_serial_chunks` (forces) green; B must not disturb it.

---

## 9. Docs to update

- **ARCHITECTURE.md** — §3 (`Sim` fields: `force_cutoff`, `collide_hash`, `collide_pair_bufs`),
  §5 (collide step: touch-sized hash + parallel detection / serial resolution), §6 (two hashes:
  force-sized and collision-sized; why the cell sizes differ), §12 (performance), decision log
  (two new rows: collision-sized hash; parallel collision detection).
- **AGENTS.md** — non-negotiables: add "collision uses its own touch-sized hash; forces uses the
  interaction-radius-sized hash" and "parallel collision detection must merge chunk buffers in
  chunk order to preserve the serial resolution order". Update the repo-map bullet for `sim.rs`.
- **README.md** — only if the config surface changes (it does not; `workers` is unchanged). Add a
  one-line performance note if desired.

No new crate dependencies (`rayon` is already present); no `cargo add` needed.

---

## 10. Phased execution

### Phase 0 — re-baseline
Run the harness and the phase test on `perf.toml`, `collide.toml`, `emit_transform.toml` and
record numbers in the tables at the bottom of this file (before touching any code).

### Phase 1 — B (bit-identical force sqrt skip)
Implement §3. `cargo test --release` green, **including the unchanged golden test**. Record the
`after B` number.

### Phase 2 — A (collision-sized hash)
Implement §4. Regenerate the golden constant (§8.2). Record the `after A` number.

### Phase 3 — C (parallel collision detection)
Implement §5. Add `collision_detection_parallel_equals_serial` (§8.3). Record the `after C`
number.

### Phase 4 — docs
Update ARCHITECTURE.md and AGENTS.md (§9).

---

## 11. Risks / non-goals

- **A changes the canonical trajectory** for configs with overlapping collisions (deterministic;
  recording format unchanged). Regenerate the golden and note it in the docs.
- **Resolution stays serial** — "stop + separate" mutates shared particles and is order-sensitive;
  parallelizing it would need constraint-graph coloring and is out of scope.
- **`emit_transform.toml`'s O(k²) coincident pile** is out of scope (a benchmark-specific dense
  point source), as is the `wrap_pos` `fmodf` micro-opt.
- The `512` in `collide_cell_size` is a heuristic cap (bounds the prefix-sum); it is tunable and a
  linked-list cell build is a possible later refinement if fine grids ever matter.

---

## Baseline (current) — filled in during Phase 0

| workload | ms/tick |
|---|---|
| perf.toml | 52.092 (200 ticks, 100k particles; first session 54.316) |
| collide.toml | 119.541 (200 ticks, 60k particles; first session 116.500) |
| emit_transform.toml | 47.414 @ 8.5k (40 ticks); 537.052 @ 24.5k (200 ticks) |

## After B / A / C — filled in per phase

| workload | after B | after A | after C | total speedup vs baseline |
|---|---|---|---|---|
| perf.toml | 54.948 | 36.684 | 29.778 | 1.75× |
| collide.toml | 120.268 | 120.409 | 89.815 | 1.33× |
| emit_transform.toml | 49.998 @ 8.5k | 49.145 @ 8.5k | 46.257 @ 8.5k | 1.03× (@ 8.5k); 537.1 → 445.6 @ 24.5k = 1.21× |

Session protocol: release build, `bench` example, fixed seed 1, `workers` default 8.
Baseline was re-measured in the same session as the after-columns for a like-for-like
comparison. Run-to-run noise on this laptop is several percent; B measured
neutral-to-slightly-slower in both sessions (perf +5.5%, collide +0.6%, emit40 +5.5% vs
the in-session baseline) — it is kept because it is bit-identical, removes ~40% of `sqrt`
calls on force-heavy configs, and its win/loss is machine-dependent (wasm32 has no
hardware `sqrt`, so it should help there).

**Conclusions**

- **A (collision-sized hash) is the big win on `perf.toml`: 52.1 → 36.7 ms/tick** (collide
  scan drops from ~7.6M candidate pairs to ~170k). On `collide.toml` A is a no-op (its
  touch-sized cell was already the shared cell), exactly as predicted.
- **C (parallel detection) recovers the collision-heavy workload: `collide.toml` 120.4 →
  89.8 ms/tick** and shaves a further ~7 ms on `perf.toml` (36.7 → 29.8). Serial
  resolution still bounds `emit_transform.toml`'s O(k²) coincident pile (out of scope).
- **B measured neutral-to-slightly-slower** on this machine (see the session note above);
  it stays as specified — bit-identical, no risk.
- Total vs the pre-parallelization M5 build: `perf.toml` 100.2 → 29.8 ms/tick ≈ **3.4×**.
- B/C are bit-identical (no golden change); A reordered collision resolution, so the
  `workers_1_is_bit_identical_to_prerefactor` golden was re-captured post-A (§8.2).
