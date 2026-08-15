# plan.md — Particle-centric snapshot transform (remove `max_firings`)

Status: **IMPLEMENTED** — `max_firings` is removed end to end (schema, validation,
`Display`, generator draws, every config, docs), `transform()` is the particle-centric
snapshot pass (centers in id order, first match wins, products inert until next tick,
exhaustive), the golden and per-seed byte-identity tests were re-captured, and the full
suite is green in debug + release with a clean `cargo clippy --all-targets` and wasm build.
The only remaining mentions of `max_firings` in the tree are the intentional ones: the
`max_firings_key_is_rejected` parse test, the golden provenance comment, and the doc lines
that document the removal (a TOML that still sets the key is rejected by
`deny_unknown_fields`).

## 0. Why

The transform step today is **rule-centric with a per-rule firing cap** (`max_firings`,
default `1`): for each rule in config order, re-run a greedy match up to `max_firings`
times, with within-rule and cross-rule feed-forward (`src/sim.rs:503-733`). That cap was
added for two reasons:

1. **Rate ∝ abundance** — firing once per tick decouples a reaction's rate from reactant
   abundance, so source-fed configs pile up with no equilibrium (`ARCHITECTURE.md:534`,
   `config.toml:8-9`).
2. **Termination** — it is the bound that keeps a self-feeding rule (`1 A → 2 A`) from
   running away inside a tick (`README.md:205-209`).

The original intent — *"pass through every particle, see its neighbours, apply the rules in
order"* — is a different, **particle-centric** model. This change removes `max_firings`
entirely and replaces the transform with a deterministic single pass over the tick-start
particle set, where each particle is a reaction **center**, checked against the rules in
order, and consumed by the **first rule that matches**.

The cost of that swap, stated up front, is two headline semantic changes:

- **Exhaustive, not rate-limited.** Every particle that can seed a rule fires it once per
  tick (bounded by the tick-start particle count `n₀`), instead of "at most `max_firings`
  firings per rule". For a `1 A → 1 B` rule with 100 A's, one tick converts **all 100**.
- **No same-tick feed-forward.** Products spawned this tick are **not** reaction centers
  **and not** selectable as ingredients this tick. A chain `A → B → C` advances **one hop
  per tick**, not all the way in one tick (`transform_result_feeds_later_rules_same_tick`
  is rewritten, see §7).

Both are direct consequences of the locked decisions below; they are the feature, not
accidents.

## 1. New semantics (locked decisions)

1. **Snapshot.** `transform()` records `n₀ = particles.len()` at entry. Only particles
   `[0..n₀)` are eligible to be reaction centers **and** eligible to be selected as
   ingredients. Products appended during the pass (indices `≥ n₀`) are inert this tick —
   they are neither centers nor partners — and participate starting next tick. This makes
   termination structural: **at most `n₀` firings per tick**, no cap field needed.
2. **Clique.** The existing mutual-distance condition is unchanged: every selected
   ingredient must be within `rule.radius` of every other (`src/sim.rs:542-547`, pinned by
   `transformation_quantity_requires_mutual_touch`). The center is the anchor; every
   partner must be within `rule.radius` of the center *and* of every partner already
   selected.
3. **First match wins.** For a center, rules are tried in config order; the first rule
   whose ingredients the center can seed a full clique for fires, consumes the center, and
   the pass moves to the next center. A particle is consumed by at most one firing (a
   consumed particle cannot also be consumed by a later rule).
4. **Exhaustive, one pass.** Every non-source center `[0..n₀)` is visited exactly once in
   id order (== `Vec` order). There is no per-rule or global firing count; the loop simply
   runs to the end of the snapshot.

Sources remain **immortal**: they are never centers and never selected as partners (the
existing `is_source` rule is unchanged), so no rule can consume or delete a source.

## 2. Algorithm

Replace `Sim::transform` with:

```rust
fn transform(&mut self) {
    if self.cfg.transformations.is_empty() { return; }
    let n0 = self.particles.len();                    // snapshot
    let x_size = self.cfg.x_size as f32;
    let y_size = self.cfg.y_size as f32;

    // dead[i] == true  => original particle i (i < n0) was consumed this tick.
    self.dead.resize(n0, false); self.dead.fill(false);
    // by_color[c] = ascending indices i (0..n0) of color c, reused across ticks.
    rebuild_by_color(&mut self.by_color, &self.particles, n0);

    for i in 0..n0 {
        if self.dead[i] || self.particles[i].is_source { continue; }
        let center_color = self.particles[i].color_index;
        for &r in &self.rules_by_color[center_color as usize] {
            let rule = &self.cfg.transformations[r];
            if let Some(selected) = self.try_match(rule, i, x_size, y_size) {
                self.fire(rule, selected, x_size, y_size);   // marks dead, appends products
                break;                                       // first match wins
            }
        }
    }

    self.compact_dead(n0);                               // O(n) mark + compact (§2.4)
}
```

`rules_by_color[c]` is precomputed once from the (static) config: the indices of every rule
whose `ingredients` mention color `c`. The center loop only considers rules relevant to the
center's color, skipping everything else in O(1) amortized. (For `R ≤ ~10` this is a pure
micro-optimization; `rule.ingredients.iter().any(|ing| ing.color_index as u32 == center_color)`
is an acceptable stand-in.)

### 2.1 Seeded greedy match (`try_match`)

Same greedy as today, but **anchored at the center**. `selected` order is fixed and part of
the determinism tuple: **`selected = [center, partners in rule order]`**.

```rust
fn try_match(&self, rule, center, x_size, y_size) -> Option<Vec<usize>> {
    let mut selected = vec![center];
    let mut center_used = false;
    for ing in &rule.ingredients {
        for _ in 0..ing.quantity {
            if !center_used && ing.color_index as u32 == self.particles[center].color_index {
                center_used = true;                 // the center itself fills its first slot
                continue;
            }
            // First (ascending index) non-dead, non-source particle of this color
            // within rule.radius of every particle already selected — or fail.
            let Some(j) = self.first_partner(ing.color_index as usize, &selected, rule, x_size, y_size) else {
                return None;
            };
            selected.push(j);
        }
    }
    Some(selected)
}
```

- `first_partner` scans `by_color[color]` in ascending order and returns the first index
  `j` with `!dead[j]`, `!particles[j].is_source`, `!selected.contains(&j)`, and
  `wrap_delta²(particles[j] − particles[s]) ≤ rule.radius²` for every `s ∈ selected`.
  This is bit-for-bit the "first unselected particle of that color within radius of every
  selected" greedy of today, restricted to the snapshot and filtered by color.
- The center fills the **first** ingredient slot whose color matches it; remaining copies of
  that color (and all other ingredients) come from partners in rule order. `selected[0]` is
  always the center, so the toroidal centroid's reference point is the center.

### 2.2 Fire (`fire`)

Unchanged from today's body (`src/sim.rs:564-730`), except removal is deferred:

- Compute the toroidal centroid relative to `selected[0]` (the center).
- Compute mass-weighted momentum `P` in `selected` order and `M_out`.
- **Mark dead, don't remove**: for each `s ∈ selected`, `dead[s] = true` (all `s < n₀`,
  because partners are snapshot-only and the center is an original). Products are appended
  at the end as today (`id: self.next_id`, increments).
- Death branch (`rule.products.is_empty()`): mark dead, spawn nothing, no `Rng`.
- Momentum mechanism 1 (`v_share = P / M_out`), recoil (mechanism 2, one `Rng` draw per
  firing), and blast (mechanism 3, no `Rng`) are copied verbatim.

### 2.3 `by_color` (per-color index lists)

A `Vec<Vec<u32>>` on `Sim` (like the two `SpatialHash`es), reused across ticks. Rebuild =
one pass over `[0..n₀)`: `by_color[p.color_index].push(i)`. Filled in ascending index
order, so `first_partner`'s scan reproduces today's ascending-index greedy exactly. This
makes a partner search `O(|by_color[c]|)` instead of `O(n)` and is the only performance
structure the pass needs; the snapshot means there are **no stale-index** problems (products
are never in `by_color`, and dead entries are skipped by the `dead[]` check).

A transform spatial hash with a point query (`for_each_neighbor`) is explicitly **not**
needed for this feature; add it only if profiling at 100k+ particles shows transform hot,
and pin its candidate order like `spatial_hash_rebuild_matches_fresh_build`.

### 2.4 Compaction + source-index fixup (`compact_dead`)

Do not `Vec::remove` per firing (exhaustive death makes that `O(n²)`). Mark-and-compact once
in `O(n)`:

```rust
fn compact_dead(&mut self, n0: usize) {
    // shift[i] = number of dead originals strictly before i.
    let mut acc = 0u32;
    for i in 0..n0 {
        let d = self.dead[i];
        // store shift inline: reuse dead as a running removed-count? Keep it simple:
        // (production uses a small Vec<u32> or an in-place prefix on a temp buffer.)
        acc += d as u32;
    }
    // new source index = old index - (# dead before it); sources are never dead.
    // Implement as: recompute each source's new index while compacting, or prefix-sum.
    let mut shift = vec![0u32; n0];
    let mut run = 0u32;
    for i in 0..n0 { shift[i] = run; if self.dead[i] { run += 1; } }
    for si in &mut self.source_indices { *si -= shift[*si] as usize; }
    // keep originals with !dead, then every product (indices >= n0, all alive).
    self.particles = std::mem::take(&mut self.particles)
        .into_iter().enumerate()
        .filter(|(i, _)| *i >= n0 || !self.dead[*i])
        .map(|(_, p)| p).collect();
}
```

Ordering guarantee: originals are kept in ascending index order (id order), and products are
appended after them in spawn order, so the result stays in **stable id order** (ids only
increase) — the repo's non-negotiable. Sources are never dead and never products, so
`shift[si]` is exact and `source_indices` stays ascending.

## 3. Config changes (`src/config.rs`)

Remove the `max_firings` knob end to end (a breaking TOML change, like the old
`result`/`particles` keys — `deny_unknown_fields` will now reject `max_firings`):

- `RawTransformation.max_firings` (`#[serde(default = "default_max_firings")]`, `src/config.rs:198-199`)
  — delete, and delete `default_max_firings()` (`:239`).
- `Transformation.max_firings` (`:331`) — delete.
- `resolve`: delete the `max_firings < 1` rejection (`:591-594`) and the `max_firings: t.max_firings`
  fill (`:603`).
- `Display`: delete the `[max_firings N]` suffix (`:737-738`); keep the death display.
- Update the `Transformation` doc comment (`:320-322`) to describe the new per-center,
  first-match, snapshot semantics.

`Transformation` literals constructed directly in tests (config.rs ~`:1841`, `:1936`,
`:1960`, `:1996`) drop the `max_firings` field.

## 4. Generator changes (`src/generate.rs`)

- Delete the three `max_firings: rng.random_range(1..=10u32)` draws (`:484`, `:571`, `:598`).
  This **removes three draws** from `build_raw`'s fixed order, so generated configs change
  for a given seed (an accepted consequence; the per-seed byte-identity tests re-capture,
  §7).
- Everything else (backbone chain, G1/G2/G3, `no_single_particle_rules`, the `friction = 0.0`
  constant, mass-decreasing extras) is untouched. Note: with no cap, generated chemistry is
  now exhaustive — the "balance is out of scope" caveat gets sharper, but the guarantee that
  `gen` never writes an invalid config is unchanged.

## 5. Config artifacts

`deny_unknown_fields` means any committed TOML that still carries `max_firings` stops parsing
after this change. Clean these (the demo configs `example.toml`, `perf.toml`, `collide.toml`,
`emit_transform.toml` already omit it and need nothing):

- `config.toml` — delete every `max_firings = …` line (`:72`, `:77`, `:82`, `:94`, `:106`,
  `:114`, `:121`) and rewrite the `:8-9` comment (no longer "rate tracks abundance"; the new
  behavior is exhaustive one-hop-per-tick). **The food chain's behavior changes
  substantially** (all of one stage converts per tick; no per-stage mix) — expect to retune
  rates/radii or accept the new dynamics as the demo.
- `generated.toml`, `cool/cool1.toml` — strip the `max_firings = …` lines (or regenerate with
  the updated `gen`); they must parse after the change.

## 6. Determinism & the golden

- **Firing order** is fixed: centers in id order (`0..n₀`) × rules in config order. Per
  firing, `selected = [center, partners in rule order]` — the centroid reference and the
  momentum summation order. This is the new determinism tuple for transform.
- **`Rng` draw order** (unchanged placement → emit → transform-recoil; transform is still
  tick step 6, after `emit`): recoil draws one `random_direction` per firing of a
  multi-product rule with `release_speed > 0`, now in the new firing order, and the **number**
  of firings changes (exhaustive vs capped). Configs whose rules all have `release_speed == 0`
  draw no transform `Rng`; only their particle state changes.
- **Golden re-capture required.** `workers_1_is_bit_identical_to_prerefactor` uses a
  `red → green` (`1 → 1`) transform (`src/sim.rs:3238`): under exhaustive semantics that rule
  now fires for every red each tick instead of once, so the 10-tick state shifts
  substantially (even though `release_speed = 0` keeps the `Rng` sequence unchanged).
  Re-capture the constant from the new tree and append a provenance sentence: *"the
  particle-centric snapshot transform removed `max_firings`; the `red → green` rule is now
  exhaustive (fires per red center per tick), so every trajectory shifted."*
- **Recording format unchanged** — `PTS1`/`VERSION` stays `1` (no layout change; the format
  stores no rules).
- `workers`/force/collide determinism is untouched (transform is serial, per-particle; the
  force and collision hashes are unrelated).

## 7. Tests

**config.rs**
- Remove `max_firings_defaults_to_one` (`:1601`), `max_firings_explicit_value_parses_and_zero_is_rejected`
  (`:1619`); rewrite `display_shows_max_firings_and_death` (`:1657`) to drop the
  `max_firings` half and keep only the death-display half.
- Add `max_firings_key_is_rejected` — a TOML with `max_firings = 2` fails to parse
  (`deny_unknown_fields`), documenting the breaking change.
- Update `Transformation` literals in the resolve/serialize tests to omit the field.

**sim.rs**
- Rewrite `transform_result_feeds_later_rules_same_tick` (`:2346`) → `transform_chain_advances_one_hop_per_tick`:
  `A → B`, `B → C`, one A → after tick 1 there is one B, after tick 2 one C (pins the
  snapshot's no-same-tick-feed-forward).
- Rewrite `max_firings_defaults_to_single_firing` (`:2836`), `max_firings_fires_up_to_cap`
  (`:2859`), `max_firings_stops_early_on_no_match` (`:2878`), `max_firings_within_rule_feed_forward`
  (`:2897`) → remove; replace with:
  - `every_matching_center_fires_once` — 3 A's, `A → B`: one tick yields 3 B's (exhaustive).
  - `first_matching_rule_wins` — two rules `A → B` and `A → C`: an A center fires the first
    (produces B), the second rule never consumes it.
  - `self_feeding_rule_grows_across_ticks` — `1 A → 2 A` with one A: tick 1 → 2 A, tick 2 →
    4 A (bounded per tick; no in-tick runaway).
  - `snapshot_products_are_not_partners_same_tick` — rule 1 `A → B`, rule 2 `B + C → D` with
    a tick-start C and **no** tick-start B: rule 2 fires **only** if a tick-start B exists;
    the B produced by rule 1 this tick is not selectable as rule 2's partner.
- Rewrite `death_rule_max_firings_removes_at_most_cap_per_tick` (`:2975`) →
  `death_rule_removes_every_matching_particle_per_tick` — five A's, death rule: all five
  consumed in one tick.
- Rewrite `max_firings_momentum_conserved_with_unequal_masses` (`:2511`) →
  `exhaustive_firings_momentum_conserved_with_unequal_masses` — each (per-center) firing
  conserves mass-weighted momentum independently.
- Rewrite `max_firings_multi_firing_is_deterministic` (`:2994`) →
  `particle_centric_transform_is_deterministic` — source-fed config, two same-seed runs,
  byte-identical state across ticks (exercises the varying-firing-count path).
- Update `transform_never_consumes_sources` (`:1694`) and
  `source_indices_fixup_with_multiple_sources_after_removals` (`:1720`) — drop the
  `max_firings = 10` line; their assertions (sources survive; indices shift to `[0]` /
  `[0, 1]`) still hold under exhaustive death, now also exercising `compact_dead`'s
  source fixup directly.
- Add `compact_dead_preserves_id_order` — a mix of consumed originals, surviving originals,
  and products: the final `Vec` is strictly in id order.
- Re-capture `workers_1_is_bit_identical_to_prerefactor` (§6).
- Audit the remaining transform tests (`transformation_consumes_and_spawns`,
  `transformation_requires_mutual_touch`, centroid/momentum/recoil/blast tests): they call
  `transform()` directly with one-shot setups, so most pass unchanged; fix any whose setup
  assumed "one firing per rule" rather than "one firing per center".

**generate.rs**
- Re-capture the per-seed byte-identity tests (draw order changed — three draws removed).

## 8. Docs

- **README.md** — remove `max_firings` from the schema table (`:158`) and rewrite the
  "`max_firings`" section (`:192-209`) into a "reaction semantics" description: each particle
  is a center, first matching rule wins, products are inert until next tick (chains advance
  one hop/tick), rules are exhaustive; keep the self-feeding foot-gun note but reframe it as
  cross-tick growth. Update the tick-order list (`:338`).
- **ARCHITECTURE.md** — §3 struct (`:85`), §4 validation (`:158`), §5 transform
  (`:260-276`), the determinism chain (`:332-343`), the "one-time change" prose (`:386-389`),
  and the decision-log rows for reaction rate / death (`:534-535`): replace `max_firings`
  with the snapshot + center + first-match model.
- **AGENTS.md** — the transform gotcha (`:247-257`), the validation note (`:160`), the schema
  note (`:217-222`), and the `Rng` draw-order note (`:79`): drop `max_firings`, document the
  new firing order (center id × rule order) and the "products inert this tick" rule.

## 9. Verification

- `cargo fmt --check`, `cargo clippy --all-targets` clean; full suite green in debug + release;
  wasm lib builds.
- `config.toml` (after stripping `max_firings`) runs headless without error and shows the new
  exhaustive one-hop-per-tick dynamics (spot-check visually in the live window).
- `cargo run -- gen … --seed 42` re-parses and still satisfies G1/G2/G3 (self-checked in
  `generate`); generated TOML contains no `max_firings`.
- Re-capture the golden, then re-run `cargo test --release` to confirm it pins.
- Grep the tree for `max_firings` — zero remaining occurrences in `src/`, configs, and docs.

## 10. Acceptance criteria

- `max_firings` is gone from schema, validation, `Display`, the generator, every config, and
  every doc; a TOML that still sets it is rejected.
- `transform()` is a single deterministic pass: centers in id order, first matching rule wins,
  clique-verified, at most `n₀` firings/tick, products inert until next tick.
- Exhaustive, one-hop-per-tick semantics are pinned by tests (chain, self-feed, first-match,
  snapshot-partner exclusion, exhaustive death).
- Sources stay immortal and `source_indices` stay correct after compaction; id order is
  preserved.
- Golden re-captured and green in debug + release; recording format/`VERSION` unchanged.

## 11. Non-goals / risks

- **A tunable reaction *rate* is gone.** Exhaustive is the opposite extreme of
  `max_firings = 1`. If a per-tick rate is wanted later, add a **global** firing budget (one
  knob) — not per-rule `max_firings`. Explicitly out of scope here.
- **Chains slow down** to one hop per tick; `config.toml`'s food chain and any config that
  leaned on within-tick feed-forward will behave differently and may need retuning.
- **Self-feeding rules now grow across ticks** (still bounded per tick, deterministic) —
  `1 A → 2 A` doubles the population each tick. The foot-gun moves from "within a tick" to
  "across ticks"; document it, don't cap it.
- **Transform is serial** and now does up to `n₀` firings/tick; if profiling shows it hot, the
  mitigation is the per-color lists (already in the design) or a later transform spatial hash
  (§2.3) — not threading the mutation.
- Momentum, recoil/blast, death, mass weighting, and the `Rng` mechanics (placement/emit/
  recoil) are all unchanged in *semantics*; only the firing order and count change.
