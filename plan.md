# plan.md — Mobile source particles

Status: **DONE** — implemented and verified.

## 0. Why

A `[[sources]]` entry used to be a *point* that emits: a fixed `(x, y)` with no body, no
motion, and no interaction. The world's only guaranteed mass inflow was therefore bolted
to a single spot of "eternal magic". This feature makes every source a **real, immortal
particle** of its color:

- it has a position and a velocity (`vx`/`vy`), and it moves under the exact same
  forces, integration, wrapping, and collisions as every other particle;
- it keeps emitting at `rate`, from wherever it currently is (a drifting source leaves a
  trail);
- it **cannot be deleted**: transformations never select it as an ingredient, so no rule
  — including a death rule — can consume it.

The two hard properties are *mobility* (it interacts) and *immortality* (the mass inflow
guarantee survives the interaction).

## 1. Feature overview

```toml
[[sources]]
particle = "#8CD925"
x = 512.0
y = 512.0
rate = 2.0
vx = 1.5        # NEW: initial velocity, world units per tick
vy = -0.5       # NEW: default 0.0
```

- `vx`/`vy` are the velocity **vector** (speed = `√(vx²+vy²)`, direction = `atan2(vy,
  vx)`). They are used instead of a `speed`+`direction` form because computing `cos`/`sin`
  at config-resolve time would put non-bit-stable f32 trig into the resolved config and
  break the cross-machine determinism guarantee.
- Both default to `0.0` (the source starts at rest — forces still move it). Any finite
  value is valid (validation: finite, like `x`/`y`).
- A source with `rate = 0` is just a mobile, indestructible particle of that color (a
  "wanderer" that can't be eaten).

## 2. Design

### 2.1 Sources are particles

`Sim::new` appends one `Particle { is_source: true, … }` per `[[sources]]` entry, **after**
the `initial_counts` placement:

- position: `wrap_pos(x, y)` (so an out-of-grid config position still lands on the torus);
- velocity: the config `vx`/`vy` verbatim — **no Rng draw**, so the placement/emission/
  recoil draw order is unchanged for every config (with or without sources);
- id: next in sequence (sources are id-ordered after the initial particles, and stay that
  way — removals only shift indices, never reorder).

`Sim` keeps `source_indices: Vec<usize>` parallel to `cfg.sources`, pointing at each
source's live index (sources are never removed; a `transform` removal only decrements the
source indices `> s`, preserving ascending order).

### 2.2 Tick behavior

- **emit** — step 1 of the tick: each source emits from `particles[source_indices[i]]`'s
  *current* position (i.e. where the previous tick's integrate/wrap/collide left it),
  then spawns at `floor(acc)` with the usual random velocity. Rate/accumulator semantics
  are unchanged.
- **forces / integrate / wrap / collide** — the source is in the particle array, so all
  four steps treat it identically to any particle (no special cases in the hot loops; the
  pair order and chunking are untouched).
- **transform** — the greedy match skips `is_source` particles (`if p.is_source {
  return None; }`). Products, recoil, and blast still apply to/against mortals; the blast
  may *kick* a source (it's a particle — it interacts) but never select it for
  consumption. `source_indices` is fixed up after each removal.

### 2.3 Recording / render

`push_frame` snapshots `particles()` in id order — sources are recorded and drawn exactly
like particles of their color (the counts overlay includes them). No format change.

## 3. Generator (`gen`)

`src/generate.rs` now gives each generated source a random drift velocity
`vx, vy ∈ [-5, 5]`, so generated worlds aren't anchored. G1/G2 are graph properties of
the transformations — unaffected by source mobility (a source of color *c* emits *c*,
which the backbone still routes/deaths as before; the source itself is immortal, so
extinction still holds for the *mortal* population).

**Follow-up — no single-particle transformations.** Generated chemistry has no
`1 → …` rules: every transformation consumes **2..=5 ingredient particles** (same color
allowed, e.g. `2× red`; smaller more probable via `pick_small`'s linear-decay weights)
and produces **0 (death, ~1/4 of extras) or 1..=10 particles** (smaller more probable).
The backbone was redesigned to honor this while keeping G1/G2 exact, by using the root
source as a universal catalyst (sources emit forever, so `s_0` particles are always
available):

```
{s_0, s_0}      -> {n_0}
{n_i, s_0}      -> {n_{i+1}}        for i in 0..M-1
{n_{M-1}, s_0}  -> ∅                (death)
{s_j, s_0}      -> {n_0}            for each non-root source j
```

G1: `n_0` derivable from two root particles; `n_{i+1}` from `n_i` + the always-derivable
root source. G2: `n_{M-1}` and `s_0` extinguishable via the death rule; by backward
induction every `n_i` and every source is extinguishable (each is an ingredient of a rule
whose products are extinguishable). Extras split their totals with `split_particles`
(total 2..=5 / 0-or-1..=10 into a skewed-random number of distinct-color entries, each
quantity ≥ 1). The contract is enforced by `no_single_particle_rules` inside `generate`
and pinned by the grid + statistical tests.

## 4. Determinism

- Sources draw **no** Rng (velocity is config, not sampled) → the Rng draw order is
  byte-identical to before for every config.
- For configs **without** sources: zero new particles, zero new pairs → bit-identical
  output (all source-free tests and workloads unchanged).
- For configs **with** sources: one more particle per source + it participates in forces/
  collisions → every trajectory shifts. This is a deliberate one-time output change:
  the `workers_1_is_bit_identical_to_prerefactor` golden (whose config has one source)
  was **re-captured** from the post-feature tree and its provenance comment updated.

## 5. Code changes

| File | Change |
|---|---|
| `src/config.rs` | `RawSource` + `Source` gain `vx`/`vy` (`#[serde(default)]` → `0.0`); resolve validates them finite; `Display` shows ` v (vx, vy)` when non-zero. |
| `src/sim.rs` | `Particle.is_source: bool`; `Sim.source_indices`; `Sim::new` appends source particles (wrapped, config velocity, no Rng); `emit` spawns from the source's live position; `transform` skips sources in selection + fixes up `source_indices`; product spawns `is_source: false`. |
| `src/generate.rs` | Sources get random `vx`/`vy ∈ [-5, 5]`; backbone rewritten to ≥ 2-ingredient catalyst rules; extras use `pick_small` + `split_particles` (2..=5 in, 0-or-1..=10 out); `no_single_particle_rules` self-check in `generate`. |
| docs | README (`[[sources]]` schema + semantics; generator shape rule), AGENTS.md (gotchas + validation), ARCHITECTURE.md (§3 struct, §5 emit, two decision-log rows), plan.md. |

## 6. Tests

- `source_becomes_a_particle_with_config_velocity` — placement, color, velocity, id, flag.
- `multiple_sources_each_get_an_immortal_particle` — one particle per source, indices.
- `source_particle_is_pushed_by_forces` — the source accelerates under attraction.
- `source_moves_with_config_velocity_and_emits_from_where_it_is` — `dt=1, vx=10` → source
  moves +10/tick and each tick's emission spawns at the source's then-position.
- `transform_never_consumes_sources` — a `max_firings = 10` death rule with only two
  mortal reds next to the red source: the rule exhausts the mortals and *would* eat the
  source on firing #3 without the skip; the source must survive.
- `source_velocities_are_not_part_of_the_rng_stream` — a config with a source has the same
  initial-placement draws as the same config without it.
- `emission_*` tests updated for the +1 source particle; `workers_1_is_bit_identical_to_
  prerefactor` golden re-captured; config.rs `source_velocity_defaults_and_parses` +
  round-trip/serialization of `vx`/`vy` + non-finite rejection.
- Generator follow-up: `no_single_particle_transformations_across_grid` (every rule on the
  (N, S) grid consumes ≥ 2 particles), `smaller_counts_are_more_probable` (deterministic
  statistical check: 2-in ≫ 5-in, 1-out ≫ 10-out), `pick_small_prefers_small_values`,
  and the strengthened `single_source_minimal_world_is_a_chain` /
  `all_sources_edge_case_is_death_only` (2-ingredient catalyst shapes).

## 7. Verification

- `cargo fmt --check`, `cargo clippy --all-targets` → clean; full suite green in debug and
  release (146 lib + 18 bin tests); wasm lib builds.
- `gen` output includes source `vx`/`vy`; `config.toml` runs headless end-to-end.
- **Census (config.toml, seed 42, 6000 ticks, release):** the source color `#8cd925`
  stays at **1001 (1000 initial + 1 immortal source) for every frame** — emissions are
  fully consumed by the chemistry while the source itself persists; zero non-finite
  positions across all 6000 frames (~43M particles):

| tick | total | `#8cd925` | `#61b778` | `#209e20` | `#afde76` | `#ae10af` | `#9d1997` | `#dc7394` |
|---|---|---|---|---|---|---|---|---|
| 0 | 7001 | 1001 | 1000 | 1000 | 1000 | 1000 | 1000 | 1000 |
| 2000 | 7150 | 1001 | 1000 | 1469 | 1000 | 449 | 360 | 1871 |
| 4000 | 8974 | 1001 | 1000 | 3389 | 1000 | 201 | 168 | 2215 |
| 6000 | 10134 | 1001 | 1000 | 4494 | 1000 | 178 | 278 | 2183 |

(+3133 net growth over 6000 ticks; the pre-feature census was +406 — the drifting source
visibly changes the open-world dynamics, which is the point of the feature.)

## 8. Acceptance criteria

- `vx`/`vy` parse, default to `0.0`, and serialize round-trip.
- A source is a particle: it has an id, a color, a velocity, and it moves under forces.
- No transformation can consume or delete a source (unit-tested; census confirms the
  source color never drops below initial + 1 over 6000 ticks).
- Source-free configs are bit-identical (no golden change); the source-using golden is
  re-captured and passing in debug and release.
- `gen --colors` is capped at 65536 (the recording palette limit) — rejected up front
  instead of generating a file that fails `Config::resolve` (or never terminating the
  distinct-color draw past 0xFFFFFF).
- `gen --out -` writes **pure TOML to stdout** (the summary line goes to stderr), so the
  output pipes straight into a file.
- Full test suite green (148 lib + 18 bin, debug and release); docs updated.

## Review

A review sub-agent audited both features (mobile sources + no-single-particle generator)
adversarially and approved with nits; all three findings were fixed:
1. `gen --out -` corrupted piped output with the trailing summary line → summary now goes
   to stderr.
2. `--colors` was unbounded (infinite loop past 0xFFFFFF, slow-then-clean error past
   65536) → capped at 65536 in `generate` and the prompt.
3. Missing unit tests → added `source_indices_fixup_with_multiple_sources_after_removals`
   and `blast_can_kick_a_source_but_not_consume_it`.
