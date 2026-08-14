# M2 — Core Simulation (deterministic)

## Objective

Implement the deterministic simulation core (`src/sim.rs` + `src/rng.rs`): initial
placement, sources, attraction forces (spatial hash), integrate, wrap, collide, and
transform — applied in the fixed tick order from `REQUIREMENTS.md` §3. Wire a temporary
text driver so a headless run prints per-tick particle states, proving determinism before
the binary recording (M3) and rendering (M4) land.

## Scope

In:
- `Sim` + `Particle` types and the full `tick()` pipeline.
- Seeded PRNG wrapper (`rng.rs`).
- Spatial-hash neighbor search.
- `run config.toml --seed N --ticks K` prints deterministic per-tick state and exits.

Out:
- Binary recording (`--headless` file writing) — M3.
- Window/rendering/camera/speed controls — M4.
- Performance tuning — M5.

## Dependencies

None to add. Uses `rand` 0.10 / `rand_chacha` 0.10 already present.

Confirmed API for these versions:
- `use rand::SeedableRng;` then `ChaCha8Rng::seed_from_u64(seed)`.
- `use rand::RngExt;` provides `random_range(lo..hi)` / `random()`.
- `rand::random::<u64>()` for a non-deterministic seed when none is passed.

## `src/rng.rs`

```rust
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Seeded PRNG for reproducible randomness.
pub struct Rng(ChaCha8Rng);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(ChaCha8Rng::seed_from_u64(seed))
    }
    /// Uniform f32 in [lo, hi).
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        use rand::RngExt;
        self.0.random_range(lo..hi)
    }
}
```

## Data model (`src/sim.rs`)

```rust
pub struct Particle {
    pub id: u64,
    pub color_index: u32,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
}

pub struct Sim {
    cfg: Config,
    particles: Vec<Particle>,   // stable order == id order
    source_acc: Vec<f32>,       // parallel to cfg.sources
    rng: Rng,
    tick: u64,
    next_id: u64,
}

impl Sim {
    pub fn new(cfg: Config, seed: u64) -> Sim;
    pub fn tick(&mut self);                 // one full tick, order below
    pub fn tick_count(&self) -> u64;
    pub fn particles(&self) -> &[Particle];
}
```

`Particle` positions always satisfy `0 <= x < x_size`, `0 <= y < y_size` (invariant).

## Physics helpers (pure, unit-testable)

```rust
/// Wrap a position into [0, size).
pub(crate) fn wrap_pos(v: f32, size: f32) -> f32 { v.rem_euclid(size) }

/// Shortest signed toroidal delta from p to q in (-size/2, size/2].
/// (The plan sketch said [-size/2, size/2]; the implementation returns
/// +size/2 for exactly size/2. Deterministic either way; kept as written.)
pub(crate) fn wrap_delta(dx: f32, size: f32) -> f32 {
    let d = dx.rem_euclid(size);
    if d > size * 0.5 { d - size } else { d }
}

/// Signed force magnitude along the line i->j (positive = toward j).
/// cutoff = interaction_radius_max * |attraction|; strength falls off linearly to 0.
pub(crate) fn force_magnitude(
    attraction: f32, d: f32,
    interaction_radius_max: f32, force_scale: f32,
) -> f32 {
    if attraction == 0.0 { return 0.0; }
    let cutoff = interaction_radius_max * attraction.abs();
    if d >= cutoff { 0.0 } else { attraction * force_scale * (1.0 - d / cutoff) }
}

/// Two particles "touch" when their centers are this close or closer.
pub(crate) fn touch_distance(particle_radius: f32) -> f32 { 2.0 * particle_radius }
```

## Spatial hash

- Cell size = `interaction_radius_max.max(2.0 * particle_radius)` (covers both the largest
  force cutoff and the touch distance).
- `nx = max(1, ceil(x_size / cell_size))`, `ny` likewise; cells stored in a flat
  `Vec<Vec<u32>>` indexed by `cy * nx + cx` (each cell lists particle indices).
- Cell of particle i: `cx = (x / cell_size) as usize` clamped to `nx - 1`, same for `cy`.

Neighbor search (toroidal): a particle's 3×3 block uses **modular** cell coordinates —
`cx' = (cx + dx).rem_euclid(nx)`, `cy' = (cy + dy).rem_euclid(ny)` for `dx,dy ∈ -1..=1`.
This is duplicate-free when `nx >= 3` and `ny >= 3`; **when `nx < 3` or `ny < 3`, fall back
to an O(n²) pair scan** for that query (small grids are cheap). Provide two entry points:

```rust
impl SpatialHash {
    fn build(particles: &[Particle], x_size: u32, y_size: u32, cell_size: f32) -> Self;
    /// Iterate unordered pairs (i, j), j > i, exactly once (guaranteed by the >= 3 rule /
    /// O(n²) fallback).
    fn for_each_pair<'a>(&'a self, particles: &'a [Particle], f: impl FnMut(usize, usize));
}
```

All pair iteration goes through `for_each_pair`; forces and collisions use it, and the
transform uses it (or an equivalent neighbor scan) as described below.

## Initial placement (`Sim::new`)

For each palette index `c` (in order), spawn `initial_counts[c]` particles:
`id = next_id++`, `color_index = c`, `x = rng.range(0, x_size)`, `y = rng.range(0, y_size)`,
`vx = vy = 0`. `source_acc` initialized to `0.0` per source.

## Tick order (exact, deterministic)

1. **Emit** — for each source: `acc += rate`; emit `floor(acc)` particles
   (`acc -= emitted as f32`). Each spawned particle: color = source color,
   `(x, y) = wrap_pos((source.x, source.y))`, zero velocity.
2. **Forces** — `acc` buffer of `(f32, f32)` zeroed. Build the spatial hash from current
   positions. For each pair `(i, j)` with `j > i`:
   - `dx = wrap_delta(xj - xi, x_size)`, `dy = wrap_delta(yj - yi, y_size)`,
     `d2 = dx*dx + dy*dy`. Skip if `d2 == 0.0`.
   - `d = sqrt(d2)`; `m = force_magnitude(attraction[a][b], d, rmax, force_scale)`; skip if
     `m == 0.0`.
   - `dir = (dx/d, dy/d)`; `acc[i] += dir * m`; `acc[j] -= dir * m` (equal-opposite; the
     matrix is symmetric).
   Then for each particle: `vx += acc[i].0 * dt`, `vy += acc[i].1 * dt`.
3. **Integrate** — `x += vx * dt`, `y += vy * dt`.
4. **Wrap** — `x = wrap_pos(x, x_size)`, `y = wrap_pos(y, y_size)`.
5. **Collide** — rebuild the spatial hash. For each pair `(i, j)`, `j > i`, with wrapped
   distance `d <= touch_distance` and `d > 0`: zero both velocities and separate along the
   line between centers by `overlap = touch_distance - d`, moving each half:
   `pos_i -= n * overlap/2`, `pos_j += n * overlap/2` where `n = (dx/d, dy/d)`. If
   `d == 0`, separate along `(1, 0)` by `touch_distance`. Re-wrap positions afterwards.
6. **Transform** — rebuild the spatial hash. For each rule in config order, greedily build
   a matching set `selected = []`. For each ingredient `(color, qty)` in rule order, repeat
   `qty` times: scan particles in id order and take the first unselected particle of that
   color whose wrapped distance to **every** particle already in `selected` is
   `<= touch_distance`. If any ingredient can't be filled, abort this rule (no effect) and
   continue to the next. If all filled: remove `selected` particles, spawn one particle of
   `result_index` at the centroid (average position, wrapped) with zero velocity.
7. **Record** — not in `Sim`; the M2 driver prints the state after the tick (see below).

Determinism: iteration order is always particle-index order; the only randomness is the
seeded `Rng` (initial placement); no wall-clock, hash-map iteration, or thread scheduling
affects state.

## `main.rs` changes

Replace `cmd_run`'s "print summary and exit" with a run loop (M2 temporary behavior):

1. Keep the `--headless` requires `--ticks` check. Additionally, in M2 require `--ticks`
   (interactive mode doesn't exist until M4): if `ticks.is_none()`, return
   `Err("interactive mode not implemented yet (M4); pass --ticks N")`.
2. Resolve seed: `seed.unwrap_or_else(|| { let s = rand::random::<u64>(); println!("seed {s}"); s })`.
3. `let sim = Sim::new(cfg.clone(), seed);` print the seed line (always), then the initial
   state, then loop `0..ticks` calling `sim.tick()` and printing state after each tick.
4. Print format (stable so two runs diff cleanly):
   ```
   tick {t} count {n}
   {id} {color_hex} {x} {y} {vx} {vy}
   ```
   Use `cfg.palette[p.color_index as usize].to_hex()` for colors and `{}` for floats.
   `--headless <file>` is accepted but the file is **not written yet** (print a
   `(recording not implemented until M3)` note to stderr); all output goes to stdout.

## Files

- Changed: `src/rng.rs`, `src/sim.rs`, `src/main.rs`.

## Verification

```
cargo build
cargo test
cargo run -- run example.toml --seed 1 --ticks 10 | tee run1.txt
cargo run -- run example.toml --seed 1 --ticks 10 | tee run2.txt
diff run1.txt run2.txt          # must be empty (byte-identical)
cargo run -- run example.toml --ticks 10   # prints a generated "seed ..." line first
cargo run -- run example.toml             # errors: interactive not implemented (M4)
```

The `--seed 1 --ticks 10` run should show: 3000 initial particles (1000 per color), the
green source growing by 10/tick, and particles moving under the attraction rules.

## Tests (in `src/sim.rs` `#[cfg(test)]`, plus `rng.rs`)

- `rng`: `Rng::new(1)` produces a fixed, reproducible sequence (assert two instances
  produce identical values).
- `wrap_pos` / `wrap_delta`: edge cases (negative, `>= size`, exactly `size/2`).
- `force_magnitude`: attraction 0 → 0; `d >= cutoff` → 0; a known `(a, d, rmax, fs)` value
  equals the hand-computed magnitude; repulsion returns a negative magnitude.
- `new`: places exactly `sum(initial_counts)` particles, all in `[0, size)`, zero velocity.
- `emission`: source `rate = 2.0` adds 2/tick; `rate = 0.5` adds 1 every 2 ticks
  (accumulator correctness).
- `attraction_direction`: two particles, positive rule → velocities point toward each
  other after one tick; negative rule → away.
- `collision`: two overlapping particles end at `distance == touch_distance` with zero
  velocity.
- `transformation`: config `1×A + 1×B -> C` with A and B placed touching → after a tick
  A and B are gone, exactly one C exists at the centroid.
- `self_pair_no_self_force`: one particle with `attraction[a][a] != 0` never accelerates
  itself (no NaN, velocity stays 0).
- `wrap_invariant`: after several ticks, every position is still in `[0, size)`.
- `determinism`: two `Sim` instances with the same seed produce identical particle states
  (positions + velocities + ids + colors) after N ticks.

## Definition of done

- `cargo build` and `cargo test` pass.
- The two `--seed 1 --ticks 10` runs above are byte-identical.
- All tick phases behave as specified and the wrap/position invariant holds.
- `Sim` is renderer- and I/O-free so M3/M4 reuse it unchanged.
