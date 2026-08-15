# plan.md — Configurable spawn grace (`spawn_grace`)

Status: **IMPLEMENTED** (age gate replaces the tick-start snapshot; `spawn_grace` defaults
to `1` and is bit-identical to the shipped grace — golden passes unchanged, not
re-captured; docs and tests updated per §4/§5; verified per §6).

## 0. Why

The previous fix (1-tick grace via the tick-start snapshot + `spawn_radius` jitter) helped but
"wasn't enough": with only a 1-tick grace a source-emitted particle drifts
~`initial_speed·dt` ≈ 1 unit before it can react, so it still dies almost immediately, and
`spawn_radius` (C) never affected single-ingredient death/maturation rules — position is
irrelevant to those. The user wants a **longer, configurable grace** ("delay transformation
for 8 ticks for all new spawned particles").

This change generalizes the fixed 1-tick grace into a per-particle **age** with a config knob
`spawn_grace` (ticks). A particle may not react until it is `spawn_grace` ticks old.

## 1. Semantics (locked)

- Every particle carries an `age` = number of complete ticks it has survived.
- `transform` selects only particles with `age >= spawn_grace` as centers **or** partners.
- `spawn_grace` is a top-level `u32`, **default `1`** — which must be **bit-identical** to the
  currently-shipped 1-tick snapshot grace. `0` = no grace (react in the birth tick; opt-in).
- **Uniform:** the grace applies to both source-emitted particles and transform products
  ("all new spawned particles"). Initial-placement particles and sources are born **mature**
  (`age = spawn_grace`) so they react from tick 1 — exactly as today.
- A particle born in tick `T` first becomes eligible in tick `T + spawn_grace`.

## 2. Design

### 2.1 Config (`src/config.rs`)

- `RawConfig` (`:104`) gains `spawn_grace: u32` with `#[serde(default = "default_spawn_grace")]`;
  add `fn default_spawn_grace() -> u32 { 1 }` next to `default_workers` (`:239`).
- `Config` (`:250`) gains `pub spawn_grace: u32` (next to `workers`, `:277`).
- `resolve` (`Ok(Config { … })`, `:612`) copies `spawn_grace: raw.spawn_grace`. No extra
  validation is needed — `u32` cannot be negative and `0` is legal ("no grace"); a comment
  documents `0`/`1`/`N` semantics. (`deny_unknown_fields` makes the key additive, not breaking.)
- `Display` prints `spawn_grace` only when `!= 1` (like mass/workers), keeping summaries clean.
- Update the five direct `Config { … }` literals in `config.rs` tests (`:1406`, `:1785`,
  `:1861`, `:1943`, `:2045`) with `spawn_grace: 1` (and the `RawConfig` literal in the
  serialize/round-trip test).

### 2.2 `Particle.age` (`src/sim.rs`)

- `Particle` (`:26`) gains `pub age: u32`.
- Set it at every construction site:
  - `Sim::new` initial placement (`:129`) and sources (`:149`) → `age: self.cfg.spawn_grace`
    (born mature).
  - `emit` (`:292`) → `age: 0` (newborn).
  - `fire` products (`:769`) → `age: 0` (newborn).
- Update the ~6 direct `Particle { … }` literals in `sim.rs` tests (`:2302`, `:2348`, `:2359`,
  `:2368`, `:3422`, `:3452`) with an `age` value (use `0` unless the test wants a mature
  particle, then `1`).

### 2.3 Increment + eligibility (`src/sim.rs`)

- Increment **after** `transform`, at the end of `tick()` (`:204`):

  ```rust
  self.transform();
  for p in &mut self.particles {
      p.age = p.age.saturating_add(1);
  }
  self.tick += 1;
  ```

  (After transform — so a particle born this tick has `age 0` during this tick's transform.
  Per-particle, order-independent, `saturating_add` for u32 overflow safety.)
- **Replace the snapshot-grace with the age gate.** Revert the tick-start snapshot:
  - `tick()` drops `let n0 = self.particles.len();` and calls `self.transform()`.
  - `transform(&mut self, n0: usize)` (`:586`) reverts to `fn transform(&mut self)` with
    `let n0 = self.particles.len();` at entry (its natural termination bound).
  - Center-loop skip (`:609`) adds `|| self.particles[i].age < self.cfg.spawn_grace`.
  - `first_partner`'s skip adds `|| self.particles[j].age < self.cfg.spawn_grace`.
  - Revert the ~29 test `transform(len)` call sites to `transform()` (plus the ignored
    benchmark's manual call at `:3543`).

`dead`/`by_color`/`compact_dead` are unchanged (still keyed to `[0..n0)`, `n0` = transform
entry). Immature particles stay in `by_color` and are skipped by the age check, exactly like
the existing `dead`/`is_source`/`selected` skips.

## 3. Determinism & the golden

- **No `Rng` change** — age is a deterministic counter; the increment loop is per-particle and
  order-independent. The `Rng` draw order (placement → emit velocity+jitter → transform recoil)
  is untouched.
- **Default is bit-identical by construction.** With `spawn_grace = 1`, the age gate reproduces
  the shipped 1-tick snapshot grace for both emissions and products (immature `age 0` particles
  are exactly the ones the old snapshot excluded). The golden `workers_1_is_bit_identical_to_prerefactor`
  **omits `spawn_grace`** (→ default `1`) and **must pass unchanged** — it is the bit-identity
  pin for the default. If it shifts, the age-boundary/increment point is wrong; investigate,
  do not blindly re-capture.
- `spawn_grace = 0` (opt-in) reverts to react-immediately; `spawn_grace = N` (opt-in) delays
  reactions `N` ticks. Both change only configs that set them.
- **Recording format unchanged** — `PTS1`/`VERSION` stays `1` (`age` is sim-internal, like
  velocity/id, and is never recorded).

## 4. Code changes

| File | Change |
|---|---|
| `src/config.rs` | `RawConfig.spawn_grace` (`#[serde(default = "default_spawn_grace")]`); `default_spawn_grace() -> u32 { 1 }`; `Config.spawn_grace`; `resolve` copies it; `Display` shows `!= 1`; update 5 `Config` literals + round-trip test. |
| `src/sim.rs` | `Particle.age: u32`; set `age` at the 4 construction sites (`Sim::new` initial + source = `spawn_grace`, `emit`/`fire` = `0`); `tick()` increments `age` after transform (saturating) and stops capturing `n0`; `transform(n0)` → `transform()` with `n0 = len()`; add the age gate to the center loop and `first_partner`; revert ~29 test call sites + benchmark; update 6 `Particle` test literals. |
| `plan.md` | this document. |
| docs | README (schema: `spawn_grace`, semantics, tick-order note); ARCHITECTURE.md (§4 validation, §5 transform eligibility, §7 determinism chain); AGENTS.md (transform gotcha: age gate replaces the tick-start snapshot; `spawn_grace` default `1`/`0`/`N`; no `Rng` change). |

## 5. Tests

**config.rs**
- `spawn_grace_defaults_to_one` — omitted → `1`.
- `spawn_grace_explicit_and_zero_legal` — explicit `8` → `8`; `0` → `0` (legal).
- `raw_config_serializes_and_reparses` gains `spawn_grace = 8` and asserts round-trip.
- Update the 5 direct `Config { … }` literals.

**sim.rs**
- Keep `emitted_particle_is_inert_in_its_birth_tick` — still green (default grace = 1).
- `spawned_particle_waits_spawn_grace_ticks` — `spawn_grace = 8`, source `rate = 1`, death
  rule, no initial A: after 8 ticks there are 8 A's (the first emission, id, is still alive);
  after the 9th tick the first emission is consumed (its age hit 8). Pins the `T + spawn_grace`
  boundary.
- `spawn_grace_zero_reacts_in_birth_tick` — `spawn_grace = 0`, `rate = 1`, death rule: after
  one `tick()` the emitted A is already consumed (no grace).
- `spawn_grace_default_is_bit_identical_to_explicit_one` — config omitting `spawn_grace` vs
  `spawn_grace = 1` produce identical snapshots across ticks.
- `transform_products_wait_spawn_grace_too` — `A → B`, `B → C`, `spawn_grace = 8`: the B
  produced by the first hop is inert for 8 ticks before the second hop fires (chain = 1 hop
  per `spawn_grace` ticks).
- `spawn_grace_consumes_no_rng` — clone the `Rng`, run a tick with `spawn_grace` set, assert
  the age gate added no draws (the `Rng` advances exactly as before).
- Revert the ~29 `transform(len)` → `transform()` call sites; update the 6 `Particle` literals.
- Golden `workers_1_is_bit_identical_to_prerefactor` **unchanged** (the default-1 bit-identity pin).

## 6. Verification

- `cargo fmt --check`, `cargo clippy --all-targets` clean; full suite green in debug + release;
  wasm lib builds.
- `config.toml` (or a scratch copy) with `spawn_grace = 8` run headless/live: emitted particles
  now accumulate into a visible population and drift for ~8 ticks before reacting, instead of
  dying the tick they spawn.
- Confirm the golden still passes **without** re-capture (proves default `spawn_grace = 1` is
  bit-identical to the shipped grace).

## 7. Acceptance criteria

- `spawn_grace` parses, defaults to `1`, `0` is legal (no grace), round-trips, and shows in
  `Display` only when `!= 1`.
- A particle born in tick `T` is ineligible until tick `T + spawn_grace`, for both emissions
  and transform products; initial particles and sources are immediately eligible.
- Default `spawn_grace = 1` is bit-identical to the previous behavior (golden unchanged);
  `spawn_grace` adds no `Rng` draws; recording/`VERSION` unchanged.

## 8. Non-goals / risks

- **Still a cohort die-off at the grace boundary.** With a death rule `A → ∅`, emitted A's
  accumulate for `spawn_grace` ticks and then all die on schedule — the steady-state population
  is `rate × spawn_grace` (the desired visible cloud), but it is not a smooth continuous decay.
  A *rate-limited* death (not exhaustive) is a separate, deliberately-removed concern
  (`max_firings`) and is out of scope here.
- **Chains slow to 1 hop per `spawn_grace` ticks** because products are gated too. If that
  turns out too sluggish, the natural follow-up is to gate **only source emissions** (a
  per-particle "emitted" flag or applying `age` only in `emit`) — flag it now, don't build it
  unless asked.
- **Large `spawn_grace` ≈ frozen reactions.** Unbounded but intentional (a tuning knob); no cap
  is imposed.
