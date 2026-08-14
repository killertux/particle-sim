# plan.md — Deterministic multi-threading (rayon)

Status: **DONE.** All phases complete: baseline captured (§11 Phase 0), rayon
implementation + tests green (§11 Phase 1), after-measurements recorded (§11 Phase 2),
docs updated (README/AGENTS/ARCHITECTURE, §11 Phase 3). The wasm demo still builds and is
bit-identical to native at workers 8. All decisions below were confirmed before
implementation; the measured tables are at the bottom of this file.

---

## 1. Goal

Make `Sim::tick()` faster with multiple threads **without losing determinism**. The target is
the **force** phase (step 2), which dominates force-heavy configs like `perf.toml`. The other
phases are either already cheap or inherently order-sensitive (see §7).

The guarantee we are aiming for is the *strong* one: the parallel result must be **bit-identical
to a canonical serial execution of the same decomposition**, and therefore independent of actual
thread count / scheduling. "Reproducible but racy" is not acceptable.

---

## 2. Confirmed decisions

1. **Threading:** `rayon` (add with `cargo add rayon`).
2. **`workers` becomes a config option**, default **8**. Top-level TOML key: `workers = 8`.
3. **Disclaimer:** changing `workers` changes the output. `workers` is part of the effective
   determinism input tuple `(config, seed)`. Document this in README, AGENTS, and ARCHITECTURE.

---

## 3. Why we cannot be bit-identical to today's single-threaded output

`f32` addition is non-associative: `(a + b) + c != a + (b + c)` in general. Today's `forces()`
accumulates every pair into **one** `force_acc[i]` buffer in a single interleaved order
(outer `i` ascending, then neighbors in spatial-hash order). Any chunked parallel reduction
reorders those additions and changes the last bits of the result.

Consequence: the parallel version defines a **new canonical trajectory**. This is a one-time
physics-content change, not a format change:

- The recording **format** (`PTS1`, `recording::VERSION = 1`) is unchanged and old `.bin` files
  still play correctly.
- Configs **with attraction** produce different particle positions than before (same seed).
- Configs **without attraction** are unaffected (forces are all zero, so reordering zero is still
  zero).

We deliberately define a special case that *does* reproduce the old order exactly:

> **`workers = 1` is bit-identical to the pre-change single-threaded result.**

One chunk `[0, n)`, one buffer, no fold = the old loop. Use this as the regression anchor (§10).

---

## 4. The core idea

Split the force step's outer loop (particle indices `0..n`) into `W` contiguous index chunks.
Chunk `k` owns particles `i ∈ [lo_k, hi_k)` and writes into its **own** accumulator
`acc_k` (full length `n`, because its `-F` terms land on larger-index particles in later
chunks). Each chunk runs the *same* inner pair order as today. After all chunks are done,
fold in a **fixed** order:

```
acc[i] = acc_0[i] + acc_1[i] + … + acc_{W-1}[i]      // always k = 0 .. W-1
```

Key property: every unordered pair `(i, j)`, `j > i`, is handled by exactly one chunk — the
chunk containing `i = min(i, j)`. That chunk does

```
acc_k[i] += F      // +F to the smaller index
acc_k[j] -= F      // -F to the larger index
```

so the fold reconstructs the equal-and-opposite force exactly once per pair.

Because each chunk writes a **disjoint** buffer, running the chunks in parallel vs. serially
(`for k in 0..W`) produces **identical floats**. There is no shared mutable float state during
the parallel region; the only order-sensitive operation is the fold, which is serial and fixed.
That is what makes thread count and scheduling irrelevant to the result.

### Sketch

```rust
// Sim field (replaces the current single force_acc):
force_accs: Vec<Vec<(f32, f32)>>,   // length == workers, each resized to n per tick

fn forces(&mut self) {
    let n = self.particles.len();
    if n < 2 { return; }
    let w = self.cfg.workers as usize;

    for buf in &mut self.force_accs { buf.resize(n, (0.0, 0.0)); }
    self.hash.rebuild(&self.particles, self.cfg.x_size, self.cfg.y_size, self.cell_size());

    let chunks: Vec<(usize, usize)> = (0..w).map(|k| (k * n / w, (k + 1) * n / w)).collect();

    let (particles, hash, accs) = (&self.particles, &self.hash, &mut self.force_accs);
    rayon::scope(|s| {
        for (k, &(lo, hi)) in chunks.iter().enumerate() {
            let acc = &mut accs[k];
            s.spawn(move |_| {
                acc.fill((0.0, 0.0));
                hash.for_each_pair_in_range(particles, lo, hi, |i, j| {
                    // ...identical body to today's for_each_pair closure...
                    acc[i].0 += ux * m; acc[i].1 += uy * m;
                    acc[j].0 -= ux * m; acc[j].1 -= uy * m;
                });
            });
        }
    });

    // Canonical serial fold into accs[0], always in k order.
    let (first, rest) = accs.split_first_mut().unwrap();
    for other in rest {
        for (f, o) in first.iter_mut().zip(other.iter()) {
            f.0 += o.0; f.1 += o.1;
        }
    }

    let dt = self.cfg.dt;
    self.particles.par_iter_mut().zip(first.iter())
        .for_each(|(p, &(ax, ay))| { p.vx += ax * dt; p.vy += ay * dt; });
}
```

The per-pair body (wrap_delta, d², sqrt, attraction lookup, `force_magnitude`, unit vector,
d==0 skip, `m == 0.0` skip) is **unchanged** — copy it verbatim from the current closure.

---

## 5. Config changes (`src/config.rs`)

- Add `pub workers: u32` to `Config`.
- Add to the private `Raw*` struct a top-level field:
  `#[serde(default = "default_workers")] pub workers: u32`, with
  `fn default_workers() -> u32 { 8 }`.
- In `Config::resolve`, validate: `1 <= workers <= 64`. Rationale for the cap: the accumulator
  is `W × n × 2 × 4` bytes, so a runaway `workers` value is an OOM hazard; 64 covers any
  realistic machine. Error message must name the field and range (mirror the style of the other
  validation rules).
- Include `workers` in the `Display` summary (so `--help`/config echo surfaces the disclaimer
  context).
- Add a test for default (missing key → 8) and for out-of-range rejection (0, 65).

> NOTE: `workers` controls **only** the force-accumulation chunk count (`W`). `integrate` and
> `wrap` are parallelized with order-independent `par_iter_mut`, so their results do not depend
> on `workers` (see §7).

---

## 6. Code changes (`src/sim.rs`)

1. **`Sim` field:** replace `force_acc: Vec<(f32, f32)>` with
   `force_accs: Vec<Vec<(f32, f32)>>`. In `Sim::new`, initialize
   `force_accs: vec![Vec::new(); cfg.workers as usize]`.
2. **`forces()`:** rewrite as in §4. Capture read-only `x_size, y_size, rmax, force_scale,
   attraction` before the `rayon::scope` (they are `Copy`/`&Sync`, so borrowing across threads
   is fine — `Particle` and `SpatialHash` are already `Sync`; no changes needed there).
3. **`SpatialHash::for_each_pair_in_range(&self, particles, lo, hi, f)`:** add a method that
   runs the **identical** pair scan as `for_each_pair` but only for outer `i ∈ [lo, hi)`,
   preserving inner order. Two cases:
   - `nx < 3 || ny < 3` fallback: `for i in lo..hi { for j in (i+1)..n { f(i, j); } }`.
   - normal 3×3 scan: iterate `i` over `particles[lo..hi]` (with the original index, not a
     re-based one), keep the `if j > i` guard. **Keep the `j > i` guard** — it is what assigns
     each pair to the chunk of the smaller index and must not be dropped.
   - Simplest implementation: factor the existing `for_each_pair` into a shared private helper
     parameterized by `(lo, hi)`, and have `for_each_pair` call it with `(0, n)`. Do not
     duplicate the 3×3 logic.
4. **`integrate()` and `wrap_all()`:** use `self.particles.par_iter_mut().for_each(...)`. The
   per-particle math is unchanged and has no cross-particle dependency, so this is bit-identical
   to the serial loop regardless of how rayon splits the slice.
5. **Leave unchanged (serial):** `emit` (id assignment order), `collide` (detection + serial
   resolution), `transform` (greedy matching + `Vec::remove`), and the spatial-hash rebuild
   (O(n) counting sort — not the bottleneck).
6. **Import:** `use rayon::prelude::*;` in `sim.rs` (only where needed).

---

## 7. Phase-by-phase verdict (tick pipeline)

| Phase | Parallelize? | Why |
|---|---|---|
| `emit` | No | Appends to `particles` and assigns ids in source order; cheap. |
| `forces` | **Yes** | The dominant cost; §4. |
| `integrate` | Yes (trivial) | `pos += v·dt`, no cross-dependency, bit-identical to serial. |
| `wrap` | Yes (trivial) | `wrap_pos` per particle, independent. |
| `collide` | No (this round) | Detection is parallelizable like forces, but resolution is order-sensitive and stays serial. Rare in `perf.toml`. Revisit only if profiling shows it matters. |
| `transform` | No | Inherently serial (greedy + `Vec::remove`). |

---

## 8. Determinism argument

1. The set of pairs and the pair order within each chunk are a fixed function of
   `(positions, hash)` — independent of threads.
2. Each chunk writes a **disjoint** buffer; no shared mutable float state in the parallel
   region (enforced by the `&mut accs[k]` borrow split).
3. The fold runs in fixed `k` order after a barrier (`rayon::scope` ends).
4. `W` comes from `cfg.workers`, a resolved config value — **not** from `num_cpus` or rayon's
   pool size.

⇒ Parallel and serial execution of the chunks are bit-identical, so
"same `(config incl. workers)` + seed ⇒ identical state at every tick" holds on any machine,
regardless of core count.

Cross-machine note: basic `f32` add/sub/mul/div/sqrt are IEEE correctly-rounded, so this
preserves cross-machine determinism to exactly the same degree as the current code (which
already relies on that). No FMA/fast-math is introduced.

**Critical rule to encode in AGENTS.md:** never let rayon *auto-split* the force reduction
(`par_iter` / `par_chunks` over the accumulator). The `W` chunks are ours and fixed; the fold is
by chunk index. Auto-splitting would size the split to the pool and reintroduce machine
dependence.

---

## 9. Recording format — unchanged, with one caveat

- `PTS1` / `recording::VERSION` stays **1**; `read`/`write` untouched.
- The header does **not** store `workers`. Therefore a recording is reproducible given
  `(config incl. workers) + seed`, not `seed` alone. Document this caveat in README/ARCHITECTURE.
- Old `.bin` files still play (format unchanged); new runs with attraction just look different
  from old runs with the same seed.

---

## 10. Tests

Existing tests are expected to keep passing — **none pin the exact force-accumulation bits**
(force tests assert signs/zeros; exact-value tests like `collision_*`, `transform_*`, and the
torus centroid use zero attraction; recording golden tests pin the *format*, not physics
content). `same_seed_is_deterministic`, `deterministic_frames`, and the wasm
`run_deterministic_check` continue to validate the new algorithm (they are self-consistency
checks, not golden physics).

New tests to add:

1. **`workers_1_is_bit_identical_to_prerefactor`** — the anchor. Before refactoring (§11 Phase 0),
   capture the exact post-tick state (id, color_index, x, y, vx, vy) of a fixed config+seed
   **with attraction** as a checked-in constant. After refactoring, assert `workers = 1`
   reproduces it exactly. This proves the refactor didn't drift the `W=1` special case.
2. **`parallel_equals_serial_chunks`** — extract the chunk body into a helper
   `accumulate_chunk(k, lo, hi, &mut acc_k)`. Run the W-chunk computation once via `rayon::scope`
   and once via a plain `for k in 0..W` loop over the same chunks; assert byte-identical state.
   This is the single test that locks in "parallelism is a pure optimization."
3. **`workers_changes_output_but_is_self_consistent`** — same config+seed, `workers = 1` vs
   `workers = 8`: assert they differ (documents the disclaimer) AND that two `workers = 8` runs
   are identical (determinism across parallel runs).
4. **Config tests** (§5): default and range.

---

## 11. Phased execution

Do the phases **in order**. Phase 0 must finish and its numbers/snapshots committed **before**
Phase 1 touches `forces()`.

### Phase 0 — baseline, BEFORE parallelization (single-threaded code)

1. **Add benchmark workloads** (concrete TOML in §12).
2. **Add the benchmark harness** `examples/bench.rs` (native example, *not* wasm):
   - Usage: `cargo run --release --example bench -- <ticks> <config.toml>...`.
   - For each config: `Sim::new(cfg, seed = 1)`, run a short warm-up (e.g. 5 ticks), then time
     `<ticks>` ticks with `std::time::Instant`, printing `ms/tick`, `ticks/sec`, final particle
     count.
   - Fix the seed so runs are comparable across sessions.
3. **Record baseline numbers** for every workload into a `## Baseline (single-threaded)` section
   at the bottom of this file (ms/tick + machine core count). These are the "before" numbers.
4. **Capture golden snapshots** for the `workers = 1` anchor test (§10.1): pick the
   `same_seed_is_deterministic` config (it has sources + attraction + transform), run
   `seed = 12345` for 10 ticks, and check the full state in as the expected constant.
   Provenance: the constant was captured from the pre-change code at commit `66158cc`
   (the last commit before this milestone's working tree) and is embedded in
   `workers_1_is_bit_identical_to_prerefactor`.

### Phase 1 — implement the parallelization

1. `cargo add rayon`.
2. Config changes (§5) + config tests.
3. Sim changes (§6) + `for_each_pair_in_range`.
4. New tests (§10.1–10.3).
5. `cargo test` and `cargo test --release` green.

### Phase 2 — measure after, compare

1. Re-run `cargo run --release --example bench -- ...` on the same workloads.
2. Record the "after" numbers next to the baseline; write a one-line conclusion (faster/slower
   per workload, and by how much). Expect near-linear speedup on force-heavy workloads bounded
   by Amdahl's law (serial emit/hash/collide/transform remain).

### Phase 3 — docs

Update, in this order:

- `README.md` — new `workers` key in the config schema; a short "Multi-threading & determinism"
  note with the disclaimer (changing `workers` changes the output; `workers = 1` == the old
  behavior).
- `AGENTS.md` — replace non-negotiable #3 ("Do not parallelize the hot loop") with the new rule:
  parallelize only across disjoint output buffers + fixed chunk-index reduction; `W` from
  `cfg.workers`, never from rayon's auto-split or `num_cpus`; `workers = 1` must stay bit-identical
  to the pre-change loop. Note `rayon` in the dependency list and the `workers` config key.
- `ARCHITECTURE.md` — §3 (add `workers` to the `Config` sketch), §4 (validation), §5 (forces
  now chunked + folded), §7 (determinism chain now includes fixed-reduction-order parallelism),
  §12 (performance), and a new decision-log row (rayon + `workers` default 8 + "changing workers
  changes output").

---

## 12. Benchmark workloads

`perf.toml` already covers the force-heavy case. Add these (root-level, next to `perf.toml`,
or a `bench/` dir — your call; the harness takes explicit paths so location is flexible):

**A. Force-heavy — reuse `perf.toml`** (100k particles, dense attraction, rare collisions).

**B. Collision-heavy — `collide.toml`:**

```toml
x_size = 800
y_size = 800
dt = 0.1
particle_radius = 6.0
interaction_radius_max = 12.0

[[particles]]
color = "#ff0000"
count = 40000

[[particles]]
color = "#00ff00"
count = 20000
```

(No attraction → isolates collision detection + resolution; 60k particles in 800×800 with
touch distance 12 is heavily overlapping.)

**C. Emission/transform-heavy — `emit_transform.toml`:**

```toml
x_size = 2000
y_size = 2000
dt = 0.1
particle_radius = 2.0
interaction_radius_max = 60.0

[[particles]]
color = "#ff0000"
count = 2000

[[particles]]
color = "#00ff00"
count = 2000

[[particles]]
color = "#0000ff"
count = 0

[[sources]]
particle = "#ff0000"
x = 1000.0
y = 1000.0
rate = 50.0

[[sources]]
particle = "#00ff00"
x = 1000.0
y = 1000.0
rate = 50.0

[[particles-attraction]]
particle_a = "#ff0000"
particle_b = "#00ff00"
attraction = 0.9

[[particles-transformations]]
result = "#0000ff"

[[particles-transformations.particles]]
particle = "#ff0000"
quantity = 1

[[particles-transformations.particles]]
particle = "#00ff00"
quantity = 1
```

(Stresses `emit` + greedy `transform`/`Vec::remove` + attraction.)

**D. Mixed (optional):** a moderate config combining attraction + sources + transformations at
~10–20k particles. Define it if you want a fourth data point; A–C are the required ones.

---

## 13. Risks / non-goals

- **Not** bit-identical to pre-change output for `workers > 1` (impossible; §3). Accepted and
  documented.
- **Not** parallelizing collision resolution, transform, or the spatial-hash rebuild this round
  (gated on Phase 2 profiling).
- **Not** cross-architecture bit-identity beyond what basic IEEE ops already give.
- The fold is O(W·n) adds and the accumulator is W full-length buffers (~6.4 MB at `W=8`,
  `n=100k`). Acceptable; if profiling later shows the fold matters, a fixed-tree fold is a
  future, still-deterministic optimization.

---

## Baseline (single-threaded) — fill in during Phase 0

Machine: Apple Silicon, 8 logical cores (4P + 4E), 16 GB RAM.
`available_parallelism` reports 8. Fixed seed 1, warm-up 5 ticks, 200 timed
ticks, release build (LTO thin, codegen-units 1).

| Workload | ms/tick | ticks/sec | machine (cores) |
|---|---|---|---|
| A perf.toml | 100.244 | 9.98 | 8 (M-series) |
| B collide.toml | 150.099 | 6.66 | 8 (M-series) |
| C emit_transform.toml | 856.529 | 1.17 | 8 (M-series) |

Notes: C grows to ~24.5k particles (200 ticks at rate 50×2 with a mostly-
starved transform — the greedy match keeps retrying the oldest scattered red,
so the rule fires only ~8 times); its cost is dominated by the dense collision
pile at the shared source point, which stays serial.

## After parallelization — fill in during Phase 2

Same harness, same machine, same 200 timed ticks (workers default 8).

| Workload | ms/tick | ticks/sec | speedup vs baseline |
|---|---|---|---|
| A perf.toml | 56.409 | 17.73 | 1.78× |
| B collide.toml | 120.295 | 8.31 | 1.25× |
| C emit_transform.toml | 541.519 | 1.85 | 1.58× |

**Conclusion:** the force-heavy workload (perf.toml) is ~1.8× faster on this 4P+4E
Apple-Silicon machine; the collision- and emit/transform-heavy configs gain less (1.25×,
1.58×) because their cost sits in the serial phases (collision detection+resolution,
transform matching, hash rebuild) per Amdahl's law. The gain is bounded well below the
8-thread ideal by the machine's 4 efficiency cores and the serial remainder — but every
workload is faster, determinism is preserved (workers 8 wasm == workers 8 native,
bit-for-bit), and `workers = 1` reproduces the pre-change output exactly.
