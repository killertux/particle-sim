# Particle Sim — Requirements

A 2D particle simulator written in Rust. Colored particles attract/repel each other,
collide, and transform into other particles. The simulation is configured with a TOML
file, is deterministic (seed-based), and runs either in an interactive window or in
headless mode that records to a file for later playback.

---

## 1. Simulation model

- 2D, **continuous** simulation on a fixed grid of `x_size × y_size` units.
- Every particle has a **position** `(x, y)` and **velocity** `(vx, vy)`, both floats.
- The simulation advances in **fixed timesteps** `dt` (default `0.1`). All physics below
  is applied once per tick, in a fixed order (see §3).
- The grid is **toroidal**: a particle that crosses an edge wraps around to the opposite
  edge (e.g. `x = (x + grid_x) % grid_x`).
- The grid is larger than the screen; the window shows a **camera** (pan/zoom) over a
  portion of the grid.

## 2. Config file (`config.toml`)

All values are optional unless marked *(required)*.

### Top-level (simulation-wide) keys

| Key | Type | Default | Meaning |
|---|---|---|---|
| `x_size` | int | *(required)* | Grid width in world units. |
| `y_size` | int | *(required)* | Grid height in world units. |
| `dt` | float | `0.1` | Fixed timestep (simulated time per tick). |
| `particle_radius` | float | `2.0` | Radius used for rendering and for "actual touching" (collision + transformations). |
| `interaction_radius_max` | float | `80.0` | Max attraction cutoff; see §2.2. |
| `force_scale` | float | `1.0` | Global multiplier on attraction force. |

### `[[particles]]` — particle types (colors)

| Key | Type | Default | Meaning |
|---|---|---|---|
| `color` | string | *(required)* | RGB color as `#rrggbb` (case-insensitive). |
| `count` | int | `0` | Number of particles of this color placed at random at the start. |

### `[[sources]]` — particle emitters

| Key | Type | Default | Meaning |
|---|---|---|---|
| `particle` | string | *(required)* | Color emitted. Must match a defined particle color. |
| `x` | float | *(required)* | Emission position. |
| `y` | float | *(required)* | Emission position. |
| `rate` | float | *(required)* | Particles emitted per tick. |

- Emission is **deterministic**: each source keeps an accumulator, adds `rate` per tick,
  and emits `floor(accumulator)` particles (keeping the fractional remainder).
  Emitted particles spawn at `(x, y)` with zero velocity.

### `[[particles-attraction]]` — pairwise forces

| Key | Type | Default | Meaning |
|---|---|---|---|
| `particle_a` | string | *(required)* | A color. |
| `particle_b` | string | *(required)* | A color (may equal `particle_a`). |
| `attraction` | float | *(required)* | Force strength in `[-1, 1]`. |

- Positive = attract, negative = repel, `0` = no interaction.
- A pair with **no rule** behaves as `attraction = 0`.
- The rule applies symmetrically; define each pair once. If both `(a,b)` and `(b,a)`
  appear, the first one defined wins.

#### Cutoff heuristic (per pair)

The attraction **cutoff radius** is derived from the force strength — stronger forces
reach farther:

```
cutoff(a,b) = interaction_radius_max * |attraction|
```

For a particle of color `a` and a neighbor of color `b` at distance `d`:

```
if d >= cutoff(a,b)  →  no force
else                 →  force magnitude = attraction * force_scale * (1 - d / cutoff(a,b))
```

- Direction is **toward** the neighbor for attraction, **away** for repulsion.
- All particles have mass `1`, so `force` is applied directly as acceleration.
- A particle never applies a force to itself (skip the `d == 0` case).

### `[[particles-transformations]]` — particle → particle conversion

| Key | Type | Default | Meaning |
|---|---|---|---|
| `result` | string | *(required)* | Color produced by the transformation. |
| `particles` | array of tables | *(required)* | The ingredients to consume. |

Each ingredient table:

| Key | Type | Default | Meaning |
|---|---|---|---|
| `particle` | string | *(required)* | A color to consume. |
| `quantity` | int | *(required)* | How many of that color are needed. |

- A transformation triggers when, at the end of a tick, the required particles are all
  **mutually touching** (each pair of centers within `2 * particle_radius`).
- The ingredient particles are **removed**, and **one** `result` particle is spawned at
  their average position with zero velocity.
- Rules are evaluated in config order, greedily and deterministically (see §3).

---

## 3. Tick order (deterministic — fixed for every run)

Each tick, in this exact order:

1. **Emit** — advance sources, spawn emitted particles.
2. **Forces** — for each particle, sum attraction/repulsion from neighbors (spatial-hash
   lookup, see §6) using §2.2; update velocity (`v += force * dt`).
3. **Integrate** — move each particle (`pos += v * dt`).
4. **Wrap** — apply toroidal wrapping to every position.
5. **Collide** — for each pair of touching particles (center distance ≤
   `2 * particle_radius`): zero both velocities and separate them along the line between
   centers so they no longer overlap (move each half of the overlap).
6. **Transform** — apply transformation rules (§2.4) in config order.
7. **Record** — if headless, append this tick's particle states to the recording.

Iterate particles in a **stable order** (e.g. an incrementing particle id) so results are
reproducible.

## 4. CLI

```
particle-sim run <config.toml> [options]
particle-sim play <recording.file>
```

### `run` options

| Flag | Meaning |
|---|---|
| `--seed <u64>` | Seed for reproducibility. If omitted, generate one and print it to stdout. |
| `--speed <f32>` | Initial speed multiplier (default `1.0`). `1.0` = real time. |
| `--headless <file>` | Run without a window; write a recording to `<file>`. |
| `--ticks <u64>` | How many ticks to simulate. Required with `--headless`. |

- **Interactive** (no `--headless`): opens a window and runs until the user quits.
- **Headless** (`--headless`): no window, runs exactly `--ticks` ticks, writes the
  recording, then exits.

### `play`

Loads a recording and displays it in the same window, replaying frame by frame.

### Interactive keys (both `run` and `play`)

| Key | Action |
|---|---|
| `Space` | Pause / resume. |
| `+` / `=` | Double speed. |
| `-` | Halve speed. |
| Arrow keys / `WASD` | Pan the camera. |
| Scroll wheel | Zoom the camera. |
| `q` / `Esc` | Quit. |

Speed only changes how many ticks advance per wall-clock second; it never changes the
tick-by-tick physics (so a run stays reproducible at any speed).

## 5. Headless recording format (binary, little-endian)

| Field | Type | Notes |
|---|---|---|
| magic | 4 bytes | ASCII `"PTS1"` |
| version | u32 | `1` |
| seed | u64 | The seed used. |
| tick_count | u64 | Number of recorded ticks. |
| dt | f64 | Fixed timestep. |
| grid_x | u32 | Grid width. |
| grid_y | u32 | Grid height. |
| particle_radius | f32 | Radius. |
| palette_len | u32 | Number of colors. |
| palette | palette_len × u32 | Colors as `0xRRGGBB`. |
| ticks | tick_count × (see below) | One frame per tick. |

Each tick frame:

| Field | Type | Notes |
|---|---|---|
| count | u32 | Number of particles this tick. |
| particles | count × (u16, f32, f32) | `(color_index, x, y)` — `color_index` indexes the palette. |

`play` reads the palette and each tick's `(color_index, x, y)` list to reproduce frames.

## 6. Performance requirements

- **Spatial hashing / uniform grid** for neighbor lookups — never compare all pairs
  (O(n²)) during the force step. Rebuild the grid once per tick.
- Target: **~100k+ particles** at interactive (real-time) speed in a release build.
- Keep allocation churn low in the hot loop; reuse buffers where practical.

## 7. Determinism

- Given the same `config.toml` + `--seed`, the particle states at every tick must be
  **byte-identical** whether run interactively or headless.
- Use a seeded, fixed PRNG for initial random placement and any other randomness.
- No reliance on wall-clock time, hash-map iteration order, or thread scheduling for any
  result that affects particle state.

## 8. Non-functional

- Language: **Rust**; any crates allowed.
- Legible, idiomatic code with clear names and doc comments.
- Unit tests for: config parsing, wrapping, the attraction cutoff, collisions,
  transformations, determinism (same seed → same states), and the recording format
  (round-trip write → read).
- **Optional (nice-to-have):** compile the renderer to **wasm** and run in a browser.
  Prefer a rendering crate that supports wasm (e.g. `macroquad`, `bevy`, `miniquad`) if it
  doesn't hurt performance.

## 9. Acceptance criteria

- [ ] `particle-sim run config.toml --seed 1` opens a window and shows particles moving.
- [ ] Omitted `--seed` prints a generated seed; reusing that seed reproduces the run.
- [ ] Attraction, repulsion, collision (stop), wrapping, and transformations all behave
      as specified in §2–§3.
- [ ] `--headless out.bin --ticks 1000` produces a valid recording; `play out.bin`
      replays it identically to the live run for the same seed.
- [ ] Camera pan/zoom, pause, and speed up/down all work.
- [ ] Performance meets §6 at the stated particle count.
- [ ] Tests from §8 pass.

## 10. Assumptions made (flag if you disagree)

These were not explicit in the original notes; they are defined here so an implementer
never has to guess. Change any of them here rather than in code:

1. **Particle radius is global** (`particle_radius`), and "touching" means centers within
   `2 * particle_radius`. Collision and transformations use this; attraction uses its own
   derived cutoff.
2. **Initial velocity is zero**; initial placement is uniform-random over the grid.
3. **Mass is 1** for all particles.
4. **Attraction cutoff = `interaction_radius_max * |attraction|`** (stronger force →
   longer reach). This is the "smarter cutoff" heuristic.
5. **Emission rate is per tick**, accumulated fractionally for determinism.
6. **Transformation result** spawns at the centroid with zero velocity; ingredients are
   consumed greedily in config order.
7. **Speed is a wall-clock multiplier only**; it never alters the physics.
8. **Transform feed-forward**: transformation rules are evaluated in config order within a
   tick, and a rule's result particle is visible to later rules in the same tick.
9. **Toroidal centroid**: the transformation result spawns at the centroid computed via
   shortest-path wrapping relative to the first consumed particle. The plain arithmetic
   average of wrapped coordinates would be wrong for a touching group straddling the seam.
10. **Collision residual overlap**: collision separation is a single pass over touching
    pairs; in dense clusters (3+ mutually overlapping particles) a small residual overlap
    may remain. This is deterministic and accepted.
