# Particle Sim

A fast, deterministic 2D particle simulator in Rust. Colored particles attract and repel
each other, collide, and react into other particles. You describe the whole world in a
small TOML file, then watch it evolve in a live window, record a run to a file and replay
it later, or run the same simulation in the browser via WebAssembly.

It's a "particle life" / "primordial soup" toy: a handful of simple, local rules produce
surprisingly organic structures — crystals, swarms, cells, membranes, blobs. The same
binary makes all of them; only the config changes.

---

## What it does

- **Particles have colors.** A particle is just a position, a velocity, and an RGB color.
- **Colors attract or repel each other.** You give each pair of colors a strength in
  `[-1, 1]` — positive pulls them together, negative pushes them apart, `0` (or "no rule")
  means they ignore each other. Stronger forces reach farther.
- **Transformations.** When the right particles touch (for example *one* blue and *two*
  cyan), they are consumed and turn into a new color — a tiny chemistry.
- **Sources.** A point on the grid that continuously emits particles of a given color.
  Each source is itself a live, indestructible particle that drifts under the physics.
- **Deterministic.** Every run is reproducible from a seed: same config + same seed →
  byte-identical result, every time.
- **Live or headless.** Run it in a window with pan/zoom and speed controls, or headless
  to a compact binary recording you can replay.
- **Runs in the browser.** The core compiles to WebAssembly; a demo page ships in the repo.

---

## Quick start

You need a [Rust](https://rustup.rs) toolchain (the project uses edition 2024).

```sh
# Live window with the bundled demo config
cargo run --release -- run example.toml

# Same run, pinned to a seed
cargo run --release -- run example.toml --seed 42

# Headless: simulate 1000 ticks and record them to out.bin
cargo run --release -- run example.toml --seed 42 --headless out.bin --ticks 1000

# Replay a recording
cargo run --release -- play out.bin

# Run the test suite
cargo test
```

If you omit `--seed`, the program generates one, prints it, and uses it — copy it back
with `--seed <n>` to reproduce that run.

### In the window

| Key | Action |
|---|---|
| `Space` | Pause / resume |
| `+` / `=` | Double speed |
| `-` | Halve speed |
| `WASD` / arrow keys | Pan the camera |
| `Scroll wheel` | Zoom |
| `Shift` + `W` / `↑` | Zoom in |
| `Shift` + `S` / `↓` | Zoom out |
| `I` | Toggle the per-color particle-count overlay |
| `F` | Toggle fullscreen |
| `Q` / `Esc` | Quit |

---

## The config file

The whole simulation is one TOML file. Every key is optional unless marked **(required)**.
Top-level keys (including `workers`) must appear **before** the first `[[table]]` header —
TOML scoping would otherwise attach them to that table.

### Top-level keys

| Key | Type | Default | Meaning |
|---|---|---|---|
| `x_size` | int | *(required)* | Grid width in world units. |
| `y_size` | int | *(required)* | Grid height in world units. |
| `dt` | float | `0.1` | Fixed timestep (simulated time per tick). |
| `particle_radius` | float | `2.0` | Radius used for drawing and for "touching" (collisions + transformations). |
| `min_radius` | float | `20.0` | Rest distance / repulsion boundary (see below). |
| `max_radius` | float | `80.0` | Max reach of the force (see below). Must be `> min_radius`. |
| `repel` | float | `1.0` | Universal short-range repulsion strength. |
| `friction` | float | `0.0` | Per-tick velocity damping, `v *= 1 - friction` (`0..=1`). Defaults to `0` — friction is the entropy sink that dissipates momentum, so a momentum-conserving sim turns it off; set it explicitly for damping. |
| `initial_speed` | float | `10.0` | Max random speed for initially-placed and source-emitted particles (random direction + magnitude in `[0, initial_speed]`). `0` starts everything at rest. |
| `force_scale` | float | `1.0` | Global multiplier on all forces (including the repulsion). |
| `workers` | int | `8` | Thread chunks for the force step and collision detection (`1..=64`). Part of the determinism tuple: changing it changes the output for configs with attraction (see below). |
| `spawn_grace` | int | `1` | How many ticks a **newborn** particle (source emission *or* transform product) must survive before it can react. `1` (default) = inert in its birth tick, eligible from the next (the classic 1-tick grace); `0` = no grace (react in the birth tick); `N` = born tick `T`, first eligible tick `T+N`. Initial-placement particles and sources are born mature and react from tick 1. Pure sim-internal counter: adds **no Rng draws** and is never recorded. |

### `[[particles]]` — the colors

| Key | Type | Default | Meaning |
|---|---|---|---|
| `color` | string | *(required)* | Hex `#rrggbb` (case-insensitive), must be unique. |
| `count` | int | `0` | How many of this color are placed at random at the start. |
| `mass` | float | `1.0` | Per-color mass (`> 0`). Heavier particles are pushed less (`a = F/m`), and transformations conserve the **mass-weighted** momentum (`p = m·v`). With the default `1.0`, mass is a no-op (bit-identical to the pre-mass behavior). |

Mass is **per color, not per particle**: particles of a color are identical, and the
recording format stores only `color_index`/`x`/`y`, so mass needs no recording change.

### `[[sources]]` — emitters

| Key | Type | Default | Meaning |
|---|---|---|---|
| `particle` | string | *(required)* | Color emitted (must be defined above). |
| `x`, `y` | float | *(required)* | Initial position. |
| `rate` | float | *(required)* | Particles emitted per tick (fractional rates accumulate). |
| `vx`, `vy` | float | `0.0` | Initial velocity (world units per tick), i.e. the source's speed + direction as a vector. |
| `spawn_radius` | float | `0.0` | Uniform square jitter on each spawned particle's position (`(dx, dy) ∈ [-spawn_radius, +spawn_radius)²`, torus-wrapped) so a batch is not a coincident stack at the source. `0` (default) spawns exactly at the source and draws **no Rng**; purely visual polish, not a reaction-avoidance mechanism. |

A source is a **real particle** of its color: it sits at `(x, y)`, moves with velocity
`(vx, vy)`, and is pushed around by the same forces, collisions, and blasts as everything
else (it wraps around the torus too). It keeps emitting at `rate` from wherever it
currently is, so a drifting source leaves a trail. It is also **immortal**: transformations
never select it as an ingredient, so no rule — including a death rule — can consume or
delete it. `vx`/`vy` are the velocity vector directly (speed = `√(vx²+vy²)`, direction =
`atan2(vy, vx)`); they're used instead of a speed + angle so no floating-point trig enters
the resolved config, keeping the cross-machine determinism guarantee intact.

**Spawn grace.** Every particle carries an **age** (complete ticks survived), and a
particle may not react until it is `spawn_grace` ticks old (top-level key, default `1`).
A particle born during tick `T` — a source emission *or* a transform product — is born
`age 0` and is **inert in its birth tick**, first becoming eligible in tick `T +
spawn_grace`. Initial-placement particles and sources are born **mature** (`age =
spawn_grace`) so they react from tick 1. The default `1` is bit-identical to the earlier
tick-start snapshot grace (the golden pins it). This stops the "source die-off": a stack
of coincident spawns no longer reacts (and dies) the same tick they appear. The trade-offs:
`spawn_grace = 0` opts into react-in-the-birth-tick; `N` delays reactions `N` ticks (a
rate-1 source feeding a death rule accumulates a visible cloud of `rate × spawn_grace`
particles before they die on schedule — a cohort die-off at the boundary, not a smooth
decay); a transformation chain `A → B → C` advances one hop per `spawn_grace` ticks.
`spawn_radius` additionally breaks up the coincident pile with a small jitter, but it is
**not** what stops the die-off and is deliberately not sized to exceed a reaction `radius`.

### `[[particles-attraction]]` — the forces

| Key | Type | Default | Meaning |
|---|---|---|---|
| `particle_a`, `particle_b` | string | *(required)* | The two colors (may be the same). |
| `attraction` | float | *(required)* | Strength in `[-1, 1]`. |

- Positive = attract, negative = repel, `0` = ignore. A pair with no rule is treated as `0`.
- The rule is symmetric; define each pair once. If you define it twice (including the
  reversed pair), the **first** definition wins.
- **The force is a Particle Life tent** between `min_radius` and `max_radius`: it peaks at
  `attraction` in the middle and fades to zero at both ends, so `0.98` and `0.05` reach the
  full `max_radius` equally (the range no longer depends on the rule's strength).
- **Below `min_radius` every pair repels** (`repel × (d / min_radius − 1)`), regardless of
  the attraction rule — that universal short-range repulsion is what gives particles a
  stable rest distance instead of collapsing into a pile.
- **`friction` damps velocity every tick** (`v *= 1 − friction`), so structures form and
  persist instead of staying a boiling gas. It is the entropy sink that dissipates
  momentum, so it **defaults to `0`** (a conservative, momentum-conserving system) and the
  generator always emits `0`; set it explicitly for a calmer, more "solid" world.
- **`initial_speed` warms the start up**: every placed particle (and every particle a
  `[[sources]]` emitter spawns) gets a random velocity — a random direction with a
  magnitude in `[0, initial_speed]` — instead of starting from rest. Set `0` for the
  classic "frozen grid" start.

### `[[particles-transformations]]` — the chemistry

| Key | Type | Default | Meaning |
|---|---|---|---|
| `ingredients` | array | *(required)* | The particles to consume (non-empty). |
| `products` | array | *(required)* | The particles produced; may be **empty** for a "death" rule (see below). |
| `release_speed` | float | `0.0` | Energy released per firing as an **impulse** `I` (momentum, not speed): recoil for multi-product rules, blast for 1-product rules (below). With mass 1 it equals the old velocity kick. |
| `blast_radius` | float | `0.0` | Blast reach for 1-product rules; ignored for multi-product rules. |
| `radius` | float | `min_radius` | Reaction distance: ingredients must each be within this of each other to react. |

Each entry has `particle` (a color) and `quantity` (how many). A reaction fires when that
many of each ingredient are all **mutually within `radius`** of each other; they disappear
and the `products` appear at their midpoint. `radius` defaults to `min_radius` (the rest
distance), so adjacent particles in a life-like cluster react by default — it is **not** the
hard-core collision distance (`2 × particle_radius`), which the universal repulsion keeps
particles far above.

Reactions are **momentum-conserving**: momentum is `p = m·v` (per-color `mass`, default 1),
and the products spawn with `v_share = P / M_out` — the consumed particles' total
mass-weighted momentum `P` (summed in ingredient order) divided by the products' total mass
`M_out` — i.e. the reactants' center-of-mass velocity. Total output momentum
`= v_share · M_out = P` mathematically for every firing (in f32, to within
rounding of the per-product `m_j · v_share` terms; exact when every mass is 1), so a fusion
carries its reactants'
momentum and a decay splits it (by mass when the products have different masses). The one
exception is a **death** rule, which discards the consumed momentum (see below). With
`release_speed > 0` the rule also releases energy as an **impulse** `I` — equal-and-opposite
momentum kicks (`Δv = ±I·û/m`, so `Σ m·Δv = 0`; with all masses 1 this is exactly the old
velocity kick):

- **Multi-product rules** (`n_products ≥ 2`) — the first two products fly apart back-to-back
  along a random axis with impulses `± I·û / m`: a decay that literally turns mass into
  movement (heavier products are pushed less).
- **Single-product rules** (`n_products == 1`) — the product and the lowest-index particle
  within `blast_radius` are pushed apart along the line between them with impulses
  `∓ I·û / m`: a local blast (the neighbor is pre-existing, so the *whole-system* momentum
  is conserved).

Both kicks are equal-and-opposite, so momentum is conserved under unequal masses too;
`friction` is the entropy sink that keeps the injected energy from boiling the system (it
defaults to `0`, so a released-energy system runs hot until it finds its own balance).

**Reaction semantics** — the transform step is **particle-centric and exhaustive**:
at the start of the tick it snapshots the particle set, then every non-source particle is a
reaction **center**, visited once in id order; the rules that mention the center's color are
tried in config order and the **first** one whose ingredients the center can seed a full
clique for fires and consumes it (a particle is consumed by at most one firing, so at most
one firing per center — no per-rule cap). Products spawned this tick are **inert** until the
next tick: they are neither centers nor selectable as ingredients, so a reaction chain
`A → B → C` advances **one hop per tick**. Because every matching center fires, a rule's
rate *tracks* its reactants' abundance: for a `1 A → 1 B` rule, one tick converts **all**
the A's that can seed it.

**Death** — an **empty `products` list** is a death rule: it consumes its ingredients and
spawns nothing. That is the *mass sink* that balances `[[sources]]` (and the count growth
from 1 → 2 splits): every matching particle is removed in the tick. The consumed particles'
momentum is discarded, and `release_speed` / `blast_radius` are ignored on a death rule.

> **Foot-gun:** a rule whose `products` include one of its ingredient colors (e.g.
> `1 A → 2 A`) feeds itself **across ticks**: each tick every A center fires once, so the
> count doubles per tick (`1 → 2 → 4 → …`). It is bounded per tick and deterministic, but
> keep such self-feeding rules in mind — the growth is exponential over ticks (each firing
> is a full match, O(k·n) worst case).

### Full example

This is `example.toml`: three colors, two forces, a source, and a reaction
(1 × blue + 2 × light-blue → green).

```toml
x_size = 6144
y_size = 6144

dt = 0.1
particle_radius = 2.0
min_radius = 20.0
max_radius = 80.0
repel = 1.0
friction = 0.5
initial_speed = 10.0
force_scale = 1.0

[[particles]]
color = "#1908ab"
count = 1000

[[particles]]
color = "#458ee7"
count = 1000

[[particles]]
color = "#b0fb65"
count = 1000

[[sources]]
particle = "#b0fb65"
x = 3072.0
y = 3072.0
rate = 10.0

[[particles-attraction]]
particle_a = "#1908ab"
particle_b = "#b0fb65"
attraction = 0.98

[[particles-attraction]]
particle_a = "#1908ab"
particle_b = "#458ee7"
attraction = -0.5

[[particles-transformations]]
ingredients = [
  { particle = "#1908ab", quantity = 1 },
  { particle = "#458ee7", quantity = 2 },
]
products = [
  { particle = "#b0fb65", quantity = 1 },
]
```

---

## Generating random configs

Hand-writing a config with a working chemistry is fiddly — it's easy to end up with a
color that can never be produced, or one that piles up forever with no way out. The `gen`
command generates a complete, valid config with a working chemistry:

```sh
cargo run -- gen                          # interactive: asks a few questions
cargo run -- gen --colors 8 --sources 2 --extra 6 --seed 42 --out world.toml
cargo run -- gen --colors 6 --seed 1 --out - > world.toml   # pure TOML on stdout
```

`--colors` is capped at 65536 (the recording palette limit); `--out -` writes the TOML to
stdout and prints the summary line to stderr, so it pipes cleanly into a file.

It asks for the number of **colors**, **sources**, **extra reactions**, and the **output
file** (Enter accepts the default, invalid input re-prompts, EOF falls back to defaults;
every other knob is randomized from sensible ranges). The output is a complete, valid
`.toml` that round-trips through the config pipeline. Three properties are guaranteed by
construction:

- **Reachability** — every non-source color can be produced by some chain of reactions
  starting from the source colors. (No color is "unreachable garbage".)
- **Extinction** — every color, including sources, can be removed by some chain ending in
  a death rule (empty `products`). (No color piles up forever with no way out.)
- **Mass-decreasing chemistry** — every reaction with products consumes more mass than it
  produces (`Σ input mass > Σ output mass`), and `friction` is always `0.0`: mass is
  "burned" into speed while momentum stays conserved.

The output is self-documenting: it starts with a `#` header noting the seed (re-run the
same `gen` command with it to reproduce the file byte-for-byte) and the three guarantees,
and every field — world size, `dt` (always `0.1`), `spawn_grace` (always `8`), and each
particle/source/attraction/reaction entry — carries a one-line `#` comment above it.
Comments are stripped when the file is parsed, so they change nothing about how the config
runs.

The generator builds a minimal "backbone" chain — root source → every non-source in order
→ a terminal death rule, plus each other source into the chain head — that forces both
properties, then adds `--extra` random reactions on top (they can only add more
production/death paths). Before returning, it **self-verifies**: the text is parsed back
through the real config pipeline and all three checks are re-run (including that every
rule is mass-decreasing — a drawn set of products that would grow mass is retried a few
times and falls back to a death rule), so a broken config is an internal error, never a
written file. The generator's own seed only shapes the config text — the generated config
runs as deterministically as a hand-written one.

Generated chemistry also follows one **shape rule**: there are no single-particle
transformations. Every reaction consumes **at least two particles** (same color or
different — e.g. `2× red` or `red + blue`), with a total of **2–5 ingredient particles**
per rule, and produces **1–10 particles** (or **0, a death rule**) — smaller counts are
more probable. The backbone honors this too: its chain rules use the root source as a
catalyst (`{n_i, root} → {n_{i+1}}`), which keeps both guarantees intact.

> **Balance is *not* guaranteed.** A random config can drift or oscillate like the
> hand-tuned ones did. The generator only ensures the chemistry is *well-formed* (both
> graph properties), not *stable* — tune the result afterward like any config.

---

## How the simulation works (the short version)

The grid is a **torus**: particles that leave one edge reappear on the opposite edge. The
grid is typically much larger than your screen, so the window shows a movable camera over
a portion of it.

Each tick runs in a fixed order:

1. **Emit** — sources (themselves immortal particles) spawn particles at their current
   position (plus an optional per-source `spawn_radius` square jitter). Newborns start with
   `age 0`, so with the default `spawn_grace = 1` they are inert until the next tick.
2. **Forces** — every particle sums the attraction/repulsion of nearby particles (using a
   spatial hash, never comparing all pairs) and updates its velocity. This step is split
   across `workers` threads, each accumulating into its own buffer, then folded in a fixed
   order — so the result is deterministic regardless of thread scheduling.
3. **Integrate** — particles move.
4. **Wrap** — toroidal wrapping.
5. **Collide** — touching particles stop and separate so they no longer overlap.
6. **Transform** — reactions fire over the tick's entry snapshot, gated by the **spawn
   grace**: every non-source particle with `age >= spawn_grace` in the snapshot is a
   reaction center, visited
   once in id order, and the first matching rule consumes it (exhaustive, one firing per
   center — at most one per tick per particle); products spawn at the reactants' midpoint
   with `age 0` and are inert until `spawn_grace` ticks have passed, so chains advance one
   hop per `spawn_grace` ticks; the products
   inherit the reactants' mass-weighted momentum (`v_share = P / M_out`, the
   center-of-mass velocity — momentum is conserved exactly); with `release_speed > 0`,
   multi-product rules recoil and single-product rules blast their neighbors with
   mass-weighted impulses (`±I·û/m`); a rule with empty `products` consumes its ingredients
   and spawns nothing (death — the one place momentum is discarded). After the transform,
   every particle's `age` is incremented by one (before the tick counter advances). See the
   transformations schema above.

"Real time" is `1/dt` ticks per second (`dt = 0.1` → 10 ticks/sec); the speed controls
multiply that cadence without changing the physics. If the machine can't keep up, the
window runs at most 1/60 s of simulation per rendered frame and **drops the backlog**, so
a speed beyond your machine's throughput slows down gracefully instead of freezing.

---

## Multi-threading & determinism

The force step (M6) and collision *detection* (M7) run on multiple threads via [rayon], in
a way that keeps the *strong* determinism guarantee:

- The particle index range is split into `workers` contiguous chunks; each chunk writes a
  **disjoint** buffer (force accumulators; collision pair lists), and the buffers are
  combined in fixed chunk order (force fold; collision resolution). The result depends only
  on the chunking (`workers`), never on thread count or scheduling.
- Collision uses its **own touch-sized spatial hash** (cell ≈ the touch distance), separate
  from the force-sized hash — so collision detection only scans pairs that could possibly
  touch.
- `integrate` and `wrap` are also parallelized, but per-particle, so they are bit-identical
  to the serial forms.
- **`workers = 1` is the canonical serial decomposition of the current code** — one chunk,
  one buffer, the original accumulation order (`workers = 1` reproduces the pre-M6 output
  only for configs without overlapping collisions; the M7 collision hash re-captured the
  canonical trajectory).

Two consequences to know about:

1. **`workers` is part of the determinism tuple.** `f32` addition is non-associative, so
   chunked accumulation reorders the additions and changes the *last bits* of the physics
   for configs **with attraction**. Same config + same `workers` + same seed →
   byte-identical results, on any machine, at any thread count. Different `workers` →
   (almost always) slightly different trajectories — that's expected and fine.
2. **Two one-time physics-content changes, no format change.** The M6 chunking affected
   only configs with attraction (zero forces reorder as zero); the M7 collision hash
   reordered collision resolution for configs with **overlapping collisions** (even
   attraction-less ones like `collide.toml`). Isolated collisions resolve identically.
   Old `PTS1` recordings still play: the recording format did not change.

[rayon]: https://docs.rs/rayon

---

## Recording format

A headless run writes a `PTS1` binary file: a little-endian header (magic `PTS1`, version,
seed, tick count, `dt`, grid size, particle radius, color palette) followed by one frame
per tick. Each frame is a particle count and `count × (color index, x, y)`. Only color +
position are stored (not velocity or ids) — enough to replay the visuals exactly. See
`ARCHITECTURE.md` for the full byte layout.

---

## Determinism

Given the same config and seed, the particle states at every tick are byte-identical —
whether you run live or headless, at any speed, on any machine. **`workers` is part of the
tuple**: same config *including `workers`* + same seed ⇒ identical state. The only
randomness is the seeded PRNG used for initial placement; nothing depends on wall-clock
time, hash-map order, or thread scheduling. Two same-seed headless recordings are
byte-for-byte identical:

```sh
cargo run --release -- run example.toml --seed 7 --headless a.bin --ticks 100
cargo run --release -- run example.toml --seed 7 --headless b.bin --ticks 100
cmp a.bin b.bin   # no output = identical
```

A recording stores no `workers`, so reproducing a recording needs the config (with its
`workers` value) plus the seed — not the seed alone (see "Multi-threading & determinism").

---

## Performance

Built for speed: the force and collision steps use toroidal spatial hashes (flat,
cache-friendly, reused across ticks; the collision hash is touch-sized, separate from the
force-sized one), the release profile enables LTO, and the force step and collision
detection are parallelized across `workers` threads (default 8) with a deterministic fold
and chunk-order resolution. On a release build the included `perf.toml` (100k particles)
runs faster than real time (~3.4× faster than the original single-threaded build on an
8-logical-core M-series; measured numbers in `plan.md`):

```sh
cargo run --release -- run perf.toml --headless /dev/null --ticks 500
```

To benchmark the included workloads (`perf.toml` force-heavy, `collide.toml`
collision-heavy, `emit_transform.toml` emit/transform-heavy):

```sh
cargo run --release --example bench -- 200 perf.toml collide.toml emit_transform.toml
```

---

## Web demo (WebAssembly)

The pure simulation core compiles to `wasm32-unknown-unknown`, and the repo ships a
self-contained browser demo (`index.html` + `examples/wasm_demo.rs`) that renders on a
2D canvas — same physics, same determinism, no native build needed.

```sh
rustup target add wasm32-unknown-unknown
cargo build --release --target wasm32-unknown-unknown --example wasm_demo
wasm-bindgen --target web --out-dir . \
  target/wasm32-unknown-unknown/release/examples/wasm_demo.wasm
python3 -m http.server   # then open http://localhost:8000
```

(You need [`wasm-bindgen`](https://rustwasm.github.io/wasm-bindgen/) on your PATH.) The
page has three preset configs, a seed box, pause/speed controls, drag-to-pan, wheel zoom,
and a built-in determinism check.

---

## Ideas to try

- **Self-attraction** (`particle_a == particle_b`) makes a color cohere into blobs or
  flocks; mild self-repulsion makes it spread into a gas.
- **An attraction matrix** is the heart of "particle life" — try a few colors with mixed
  positive/negative values and watch membranes and cells form.
- **Chain reactions** (`A → B`, `B → C` in the same tick) turn the sim into a
  reaction-diffusion toy. Reactions are greedy and deterministic.
- **Sources** pump particles in forever; combine with a reaction that consumes them to get
  a stable flow, or leave them to grow without bound.
- **Tune scale.** `max_radius`/`min_radius` and `force_scale` change texture more than the
  attraction values do: big reach + small scale = slow, fluid motion; short reach + big
  scale = crisp, granular clusters. `repel` sets how hard overlapping particles push apart;
  `friction` sets how quickly motion dies (higher = calmer, more "solid").
- **Use a seed as a save game** — any pretty pattern is reproducible by writing down the
  config + seed.

---

## Project layout

| Path | What it is |
|---|---|
| `src/lib.rs` + `src/{config,sim,recording,rng,generate}.rs` | The core library: config, physics, recording, PRNG, random-config generator. |
| `src/main.rs` + `src/render.rs` | The CLI (`run`/`play`/`gen`) and the `macroquad` window/playback. |
| `examples/wasm_demo.rs` + `index.html` | The browser demo. |
| `examples/bench.rs` | Benchmark harness for the workload configs. |
| `example.toml`, `perf.toml`, `collide.toml`, `emit_transform.toml` | Demo and benchmark configs. |
| `plan.md` | The multi-threading milestone plan + measured results. |

Deeper detail — data model, algorithms, and the reasoning behind every decision — is in
[`ARCHITECTURE.md`](ARCHITECTURE.md). If you're about to edit the code, read
[`AGENTS.md`](AGENTS.md) first.
