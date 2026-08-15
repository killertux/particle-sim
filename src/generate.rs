//! Random config generator (`gen`).
//!
//! Builds a complete, valid `config.toml` from a seeded PRNG with two hard
//! graph guarantees baked into the construction (plan.md "Random config
//! generator CLI"):
//!
//! - **G1 — reachability:** every non-source color can be produced by some
//!   chain of transformations starting from the source colors. (No color is
//!   "unreachable garbage".)
//! - **G2 — extinction:** every color (including sources) can be removed by
//!   some chain of transformations ending in a death rule (empty `products`).
//!   (No color piles up forever with no way out.)
//! - **G3 — mass-decreasing chemistry:** every rule with products consumes
//!   more mass than it produces (`Σ input mass > Σ output mass`); `friction`
//!   is always `0.0` and `dt` is always `0.1` (constants, not draws). Mass is
//!   "burned" into speed while momentum stays conserved — the plan.md "Mass
//!   (weight) + momentum" chemistry.
//!
//! The construction is a minimal "backbone" chain that forces both properties,
//! plus free-form random extras on top — G1/G2 are monotone under adding
//! rules, so the extras cannot break them. Balance/steady-state is explicitly
//! **not** part of this feature's contract (that is the hand-tuned part); the
//! generator guarantees the two graph properties, which is what "the chemistry
//! is well-formed" means.
//!
//! **No single-particle transformations:** every rule consumes at least two
//! ingredient particles (`2..=5`, smaller more probable; same color allowed)
//! and produces `0` (death) or `1..=10` product particles (smaller more
//! probable). The backbone therefore uses the root source as a universal
//! catalyst — `{n_i, s_0} -> {n_{i+1}}` — which preserves G1/G2 exactly (the
//! catalyst is always derivable and every color is an ingredient of a rule
//! whose products are extinguishable).
//!
//! **Canonical entry form:** the emitted text never repeats a color across a
//! rule's ingredient/product entries — same-color entries are merged into one
//! entry with the summed quantity (`{s_0, s_0}` renders as a single
//! `quantity = 2` ingredient, not two `quantity = 1` entries). The greedy
//! matcher treats both forms identically, so this is purely a text-shape
//! guarantee.
//!
//! The generator's PRNG shapes only the config *text* — it is **not** part of
//! the simulation determinism tuple. A generated config is as deterministic to
//! run as any hand-written one (same config + seed → byte-identical, per the
//! sim's own guarantees).

use std::collections::HashSet;
use std::fmt;

use rand::RngExt;
use rand::SeedableRng;
use rand::seq::SliceRandom;
use rand_chacha::ChaCha8Rng;

use crate::config::{
    Color, Config, RawAttraction, RawConfig, RawIngredient, RawParticle, RawSource,
    RawTransformation,
};

/// Options for [`generate`].
#[derive(Debug, Clone)]
pub struct GenOptions {
    /// Number of particle colors; `>= 2`.
    pub colors: usize,
    /// Number of source colors; `1..=colors`.
    pub sources: usize,
    /// Number of extra random reactions beyond the guarantee backbone; `>= 0`.
    pub extra: usize,
    /// PRNG seed for the generated config. `None` → OS entropy; the resulting
    /// config text is still written verbatim and runs deterministically.
    pub seed: Option<u64>,
}

/// Errors from the generator.
#[derive(Debug)]
pub enum GenerateError {
    /// The options violate the documented ranges.
    InvalidInput(String),
    /// A generated config failed validation or the self-verify fixpoints (a
    /// bug in the generator — the text is never returned, so no broken file
    /// can be written).
    Internal(String),
}

impl fmt::Display for GenerateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GenerateError::InvalidInput(msg) => write!(f, "invalid generator input: {msg}"),
            GenerateError::Internal(msg) => write!(f, "generator error: {msg}"),
        }
    }
}

impl std::error::Error for GenerateError {}

/// Generate a complete, valid config TOML string (plan.md §3.8).
///
/// The returned text is decorated with a provenance header and one `#`
/// comment above every field/table (see [`decorate`]), so the file is
/// self-documenting. It round-trips through [`Config::from_toml`], and all
/// three guarantees ([`all_reachable`] / [`all_extinguishable`] /
/// [`all_mass_decreasing`]) are re-checked on the decorated text before it is
/// returned — an internal failure surfaces as [`GenerateError::Internal`]
/// instead of a broken file.
pub fn generate(opts: &GenOptions) -> Result<String, GenerateError> {
    if opts.colors < 2 {
        return Err(GenerateError::InvalidInput(format!(
            "`colors` must be >= 2, got {}",
            opts.colors
        )));
    }
    // The recording format caps the palette at 65536 colors; beyond that a
    // generated file would pass the generator's own checks and then fail
    // `Config::resolve` (and past 0xFFFFFF the distinct-color rejection draw
    // could never terminate). Reject here with a clear message instead.
    if opts.colors > 65536 {
        return Err(GenerateError::InvalidInput(format!(
            "`colors` must be <= 65536 (the recording palette cap), got {}",
            opts.colors
        )));
    }
    if opts.sources < 1 || opts.sources > opts.colors {
        return Err(GenerateError::InvalidInput(format!(
            "`sources` must be in 1..={}, got {}",
            opts.colors, opts.sources
        )));
    }

    let seed = opts.seed.unwrap_or_else(rand::random::<u64>);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let raw = build_raw(opts, &mut rng);
    let text = toml::to_string(&raw).map_err(|e| {
        GenerateError::Internal(format!("could not serialize generated config: {e}"))
    })?;
    // Decorate the text: a provenance header plus one `#` comment above every
    // field/table, so the file is self-documenting. This is a pure text pass
    // anchored on the serializer's deterministic line shapes — it draws no
    // RNG and TOML parsers strip comments, so the self-verify below checks
    // exactly the bytes that get written.
    let text = decorate(&text, seed);

    // Self-verify: parse back through the real config pipeline, then re-run
    // the three guarantees (G1/G2 fixpoints + G3 mass-decreasing). A failure
    // here is a generator bug — refuse to return the text rather than let a
    // broken config be written.
    let cfg = Config::from_toml(&text).map_err(|e| {
        GenerateError::Internal(format!("generated config failed to parse/validate: {e}"))
    })?;
    if !all_reachable(&cfg) {
        return Err(GenerateError::Internal(
            "generated config failed the reachability self-check (G1)".to_string(),
        ));
    }
    if !all_extinguishable(&cfg) {
        return Err(GenerateError::Internal(
            "generated config failed the extinction self-check (G2)".to_string(),
        ));
    }
    if !no_single_particle_rules(&cfg) {
        return Err(GenerateError::Internal(
            "generated config contains a single-particle transformation (a rule must consume >= 2 particles)".to_string(),
        ));
    }
    if !all_mass_decreasing(&cfg) {
        return Err(GenerateError::Internal(
            "generated config contains a rule whose products are not mass-decreasing (Σ input mass must be > Σ output mass)".to_string(),
        ));
    }
    Ok(text)
}

// ---------------------------------------------------------------------------
// Comment decoration
// ---------------------------------------------------------------------------

/// One-line `#` comment explaining a generated table header (the section the
/// following entries belong to).
fn table_comment(header: &str) -> Option<&'static str> {
    Some(match header {
        "[[particles]]" => "One entry per particle color (the world's palette).",
        "[[sources]]" => "A mobile, immortal emitter particle.",
        "[[particles-attraction]]" => "Attraction between two colors (symmetric; first rule wins).",
        "[[particles-transformations]]" => "A reaction: consumes the ingredients, spawns the products.",
        "[[particles-transformations.ingredients]]" => "One ingredient entry: a color consumed by this rule.",
        "[[particles-transformations.products]]" => "One product entry: a color spawned by this rule.",
        _ => return None,
    })
}

/// One-line `#` comment explaining a generated field, keyed by the current
/// section (the exact `[[…]]` header line, `""` = top level) + field name.
/// `key` is the text before `" = "` on the line, so the match is independent
/// of the values. Lines the serializer emits for other shapes (e.g. the
/// indented lines of a multi-line array) never produce a known key and are
/// left alone.
fn field_comment(section: &str, key: &str) -> Option<&'static str> {
    Some(match (section, key) {
        ("", "x_size") => "World width (torus).",
        ("", "y_size") => "World height (torus).",
        ("", "dt") => "Timestep: world units advanced per tick (fixed at 0.1).",
        ("", "particle_radius") => "Particle radius (visual + collision).",
        ("", "min_radius") => "Rest distance: repulsion below, attraction above (tent peak).",
        ("", "max_radius") => "Attraction reach: the tent falls to zero at this distance.",
        ("", "repel") => "Universal repulsion strength for overlapping pairs.",
        ("", "friction") => "Velocity damping per tick (0.0 = momentum conserved).",
        ("", "initial_speed") => "Max random speed of placed and source-emitted particles.",
        ("", "force_scale") => "Global multiplier on all attraction/repulsion forces.",
        ("", "workers") => "Force/collision chunk count (part of the determinism tuple).",
        ("", "spawn_grace") => "Ticks a newborn must survive before it may react.",
        ("[[particles]]", "color") => "Color (hex RRGGBB).",
        ("[[particles]]", "count") => "Initial particles of this color placed in the world.",
        ("[[particles]]", "mass") => "Per-color mass: a = F/m; momentum = m·v.",
        ("[[sources]]", "particle") => "Color this source emits.",
        ("[[sources]]", "x") => "Initial x position (world units).",
        ("[[sources]]", "y") => "Initial y position (world units).",
        ("[[sources]]", "rate") => "Emissions per tick.",
        ("[[sources]]", "vx") => "Initial velocity x (world units per tick).",
        ("[[sources]]", "vy") => "Initial velocity y (world units per tick).",
        ("[[sources]]", "spawn_radius") => "Square spawn jitter; 0.0 = exact at the source.",
        ("[[particles-attraction]]", "particle_a") => "First color of the pair.",
        ("[[particles-attraction]]", "particle_b") => "Second color of the pair.",
        ("[[particles-attraction]]", "attraction") => "Attraction factor in [-1, 1]; negative = repulsion.",
        ("[[particles-transformations]]", "products") => {
            "Death rule: nothing is spawned (the mass sink)."
        }
        ("[[particles-transformations]]", "release_speed") => {
            "Extra energy per firing: recoil (>= 2 products) or blast (1 product)."
        }
        ("[[particles-transformations]]", "blast_radius") => {
            "Blast reach for single-product rules; ignored otherwise."
        }
        ("[[particles-transformations]]", "radius") => {
            "Reaction distance; omitted = min_radius (the rest distance)."
        }
        ("[[particles-transformations.ingredients]]", "particle") => "Ingredient color.",
        ("[[particles-transformations.ingredients]]", "quantity") => {
            "Consumed per firing (2..=5 total across all ingredients)."
        }
        ("[[particles-transformations.products]]", "particle") => "Product color.",
        ("[[particles-transformations.products]]", "quantity") => {
            "Spawned per firing (1..=10 total across all products)."
        }
        _ => return None,
    })
}

/// Insert the provenance header and one `#` comment above every generated
/// field and table header, so the file is self-documenting. Comments are
/// anchored on the serializer's deterministic line shapes (struct field order
/// + schema keys — `deny_unknown_fields` means no nested struct can collide
/// with a top-level key), so this is a pure text pass that never needs the
/// values and never changes the RNG sequence.
fn decorate(text: &str, seed: u64) -> String {
    use std::fmt::Write as _;

    let mut out = String::with_capacity(text.len() + text.len() / 3);
    let _ = writeln!(
        out,
        "# Generated by `particle-sim gen --seed {seed}`; re-run with this seed to reproduce the file."
    );
    let _ = writeln!(
        out,
        "# Guarantees: every color reachable (G1) and extinguishable (G2); every rule mass-decreasing (G3)."
    );

    let mut section = ""; // the enclosing `[[…]]` header, "" = top level
    for line in text.lines() {
        if line.starts_with("[[") {
            section = line;
            // Blank line before each table for readability (never before the
            // very first line, which follows the provenance header).
            if !out.ends_with("\n\n") {
                out.push('\n');
            }
            if let Some(comment) = table_comment(line) {
                let _ = writeln!(out, "# {comment}");
            }
        } else if let Some((key, _)) = line.split_once(" = ") {
            if let Some(comment) = field_comment(section, key) {
                let _ = writeln!(out, "# {comment}");
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// True when every rule consumes **at least two ingredient particles** — the
/// generator's contract: no single-particle transformations (a rule may use
/// two particles of the same color). Also enforces the other count bounds:
/// `2..=5` ingredients per rule, and `0` (death) or `1..=10` product
/// particles.
pub(crate) fn no_single_particle_rules(cfg: &Config) -> bool {
    cfg.transformations.iter().all(|t| {
        let ing_total: u32 = t.ingredients.iter().map(|i| i.quantity).sum();
        let prod_total: u32 = t.products.iter().map(|p| p.quantity).sum();
        (2..=5).contains(&ing_total) && (prod_total == 0 || (1..=10).contains(&prod_total))
    })
}

/// G3 (plan.md §3.4): every rule with **non-empty** products is
/// **mass-decreasing** — `Σ ingredient mass·quantity > Σ product mass·quantity`.
/// Death rules (empty products) are exempt: they consume mass into nothing,
/// the intended sink. The sums run in `f64` so sub-ulp f32 rounding of the
/// totals can never flake the guarantee: masses are small (`0.25..~8`) and
/// quantities `1..=10`, so every term and sum here is exact in f64.
pub(crate) fn all_mass_decreasing(cfg: &Config) -> bool {
    cfg.transformations.iter().all(|t| {
        if t.products.is_empty() {
            return true; // death: nothing is produced
        }
        let m_in: f64 = t
            .ingredients
            .iter()
            .map(|i| cfg.masses[i.color_index] as f64 * i.quantity as f64)
            .sum();
        let m_out: f64 = t
            .products
            .iter()
            .map(|p| cfg.masses[p.color_index] as f64 * p.quantity as f64)
            .sum();
        m_in > m_out
    })
}

/// G1 fixpoint (plan.md §6): a color is *derivable* if it is a source, or a
/// rule whose products contain it has **all** its ingredients derivable.
/// Returns true when every palette color is derivable.
pub(crate) fn all_reachable(cfg: &Config) -> bool {
    let mut derivable: HashSet<usize> = cfg.sources.iter().map(|s| s.color_index).collect();
    loop {
        let mut changed = false;
        for rule in &cfg.transformations {
            if rule.products.is_empty() {
                continue; // death rule: produces nothing
            }
            if rule
                .ingredients
                .iter()
                .all(|ing| derivable.contains(&ing.color_index))
            {
                for prod in &rule.products {
                    if derivable.insert(prod.color_index) {
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    derivable.len() == cfg.palette.len()
}

/// G2 fixpoint (plan.md §6): a color is *extinguishable* if some rule has it
/// as an ingredient and that rule's products are all extinguishable (empty
/// products = death is trivially extinguishable). Returns true when every
/// palette color is extinguishable.
pub(crate) fn all_extinguishable(cfg: &Config) -> bool {
    let mut extinguishable: HashSet<usize> = HashSet::new();
    loop {
        let mut changed = false;
        for rule in &cfg.transformations {
            let ok = rule.products.is_empty()
                || rule
                    .products
                    .iter()
                    .all(|p| extinguishable.contains(&p.color_index));
            if ok {
                for ing in &rule.ingredients {
                    if extinguishable.insert(ing.color_index) {
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    extinguishable.len() == cfg.palette.len()
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

/// Assemble a [`RawConfig`] from the options. The PRNG **draw order is fixed**
/// (and pinned by the determinism tests): changing any draw here changes every
/// generated config for a given seed. The order is:
///
/// world/physics (§3.7, minus the fixed `dt = 0.1` and `friction = 0.0`
/// constants) → distinct colors (§3.2) → source shuffle (§3.3) → per-color
/// masses (§3.2, mass feature) → per-color counts → source positions/rates →
/// backbone rules (§3.4) → extra rules (§3.5) → attraction pairs (§3.6).
fn build_raw(opts: &GenOptions, rng: &mut ChaCha8Rng) -> RawConfig {
    // §3.7 world / physics parameters. `dt` is fixed at 0.1 — the canonical
    // sim timestep (10 ticks per sim-second, matching the config default) —
    // so generated configs don't run at arbitrary speeds. This removed one
    // Rng draw — generated configs for a given seed changed once, an accepted
    // consequence of the feature (same as friction below).
    let x_size = rng.random_range(512..=2048u64);
    let y_size = rng.random_range(512..=2048u64);
    let dt = 0.1;
    let particle_radius = rng.random_range(1.0..=4.0);
    let min_radius = rng.random_range(10.0..=30.0);
    // Strictly > min_radius (validation requires it; the tent needs a peak).
    let max_radius = min_radius + rng.random_range(20.0..=80.0);
    let repel = rng.random_range(0.5..=1.5);
    // Friction is always 0.0: it is the entropy sink that dissipates momentum,
    // so a momentum-conserving chemistry turns it off (plan.md §3.1). This
    // removed one Rng draw — generated configs for a given seed changed once,
    // an accepted consequence of the feature.
    let friction = 0.0;
    let initial_speed = rng.random_range(0.0..=15.0);
    let force_scale = rng.random_range(0.5..=2.0);

    // §3.2 colors: N distinct 24-bit colors (reject until unique).
    let mut colors: Vec<Color> = Vec::with_capacity(opts.colors);
    let mut seen: HashSet<Color> = HashSet::with_capacity(opts.colors);
    while colors.len() < opts.colors {
        let c = Color::from_u32(rng.random_range(0..=0x00FF_FFFFu32));
        if seen.insert(c) {
            colors.push(c);
        }
    }

    // §3.3 sources: shuffle the palette order; the first `sources` entries are
    // the sources, `order[0]` is the root source.
    let mut order: Vec<usize> = (0..opts.colors).collect();
    order.shuffle(rng);
    let sources: Vec<usize> = order[..opts.sources].to_vec();
    let root = sources[0];
    let nonsources: Vec<usize> = order[opts.sources..].to_vec();
    let m = nonsources.len();

    // §3.2 masses — assigned **after** the shuffle so the source/nonsource
    // split is known (plan.md §3.2). The construction makes every backbone
    // rule mass-decreasing by design:
    //
    //   src_mass = U[2, 4];  every source gets it.
    //   m(n_0)    = U[MASS_MIN, 2·src_mass)   (open range: strictly < 2·src_mass)
    //   m(n_{i+1}) = max(MASS_MIN, m(n_i) · U[0.6, 0.95])   (non-increasing)
    //
    // Backbone rules are all 2→1 with the root source as catalyst:
    //   {s_0, s_0} -> {n_0}      needs 2·src_mass > m(n_0)     ✓ (open range)
    //   {n_i, s_0} -> {n_{i+1}}  needs m(n_i) + src_mass > m(n_{i+1}) ✓
    //                              (m(n_i) >= m(n_{i+1}) and src_mass >= 2 > 0;
    //                               x+x == 2x and m <= 8, so no rounding-to-self)
    //   {s_j, s_0} -> {n_0}      needs 2·src_mass > m(n_0)     ✓ (same as root)
    //   death rules               (no products -> N/A)
    //
    // The `MASS_MIN = 0.25` floor keeps masses positive and away from
    // subnormals on long chains while preserving non-increasing. In the m == 0
    // edge case (all colors are sources) there is no chain — only death rules
    // — so every color just gets `src_mass`.
    const MASS_MIN: f32 = 0.25;
    let src_mass = rng.random_range(2.0..=4.0);
    let mut masses: Vec<f32> = vec![0.0; opts.colors];
    for &si in &sources {
        masses[si] = src_mass;
    }
    if m > 0 {
        masses[nonsources[0]] = rng.random_range(MASS_MIN..2.0 * src_mass);
        for i in 1..m {
            masses[nonsources[i]] =
                (masses[nonsources[i - 1]] * rng.random_range(0.6..=0.95)).max(MASS_MIN);
        }
    }
    // Mass lookup by color for the extra-rule G3 check below.
    let mass_of: std::collections::HashMap<Color, f32> =
        colors.iter().copied().zip(masses.iter().copied()).collect();

    let particles: Vec<RawParticle> = colors
        .iter()
        .zip(masses.iter())
        .map(|(&c, &mass)| RawParticle {
            color: c,
            count: rng.random_range(300..=3000u32),
            mass,
        })
        .collect();

    let source_entries: Vec<RawSource> = sources
        .iter()
        .map(|&si| RawSource {
            particle: colors[si],
            x: rng.random_range(0.0..x_size as f32),
            y: rng.random_range(0.0..y_size as f32),
            rate: rng.random_range(0.5..3.0),
            // Sources are mobile particles: give each a random drift velocity
            // so generated worlds aren't anchored.
            vx: rng.random_range(-5.0..=5.0),
            vy: rng.random_range(-5.0..=5.0),
            // Spawn jitter: uniform square jitter up to the rest distance, so
            // a source's emitted batch spreads across a reaction-sized
            // neighborhood instead of stacking at the point source. It never
            // exceeds a rule's reaction radius (every generated rule has
            // `radius >= min_radius`), matching the opt-in guidance. One
            // extra Rng draw per source — generated configs for a given seed
            // changed once (the generator's draw order is pinned by the
            // per-seed byte-identity tests).
            spawn_radius: rng.random_range(0.0..=min_radius),
        })
        .collect();

    // §3.4 the backbone — the guarantee engine. **Every rule consumes at
    // least two particles** (the generator never emits a single-particle
    // transformation), so the chain uses the root source `s_0` as a universal
    // "catalyst": sources emit forever, so `s_0` particles are always
    // available and a rule `{n_i, s_0} -> {n_{i+1}}` can fire whenever `n_i`
    // is present.
    //
    //   {s_0, s_0}      -> {n_0}
    //   {n_i, s_0}      -> {n_{i+1}}        for i in 0..M-1
    //   {n_{M-1}, s_0}  -> ∅                (death: the terminal sink)
    //   {s_j, s_0}      -> {n_0}            for each non-root source j
    //
    // G1: `n_0` is derivable from two root-source particles; `n_{i+1}` from
    // `n_i` + the (always derivable) root source. G2: `n_{M-1}` and `s_0` are
    // extinguishable via the death rule, and by backward induction every `n_i`
    // (`{n_i, s_0} -> {n_{i+1}}`) and every source (`{s_j, s_0} -> {n_0}`)
    // is extinguishable. Same-color ingredients (e.g. `{s_0, s_0}`) are two
    // particles of one color; the canonical-form pass at the end of `build_raw`
    // renders them as a single `quantity = 2` entry (the greedy matcher treats
    // both forms identically).
    let mut rules: Vec<RawTransformation> = Vec::new();
    if m == 0 {
        // Every color is a source; reachability is trivially true. One death
        // rule per source for G2, each with two ingredients.
        for &si in &sources {
            rules.push(catalyst_death(si, root, &colors));
        }
    } else {
        let n0 = nonsources[0];
        // {s_0, s_0} -> {n_0}
        rules.push(backbone_rule2(root, root, n0, &colors, max_radius, rng));
        // {n_i, s_0} -> {n_{i+1}}
        for i in 0..m - 1 {
            rules.push(backbone_rule2(
                nonsources[i],
                root,
                nonsources[i + 1],
                &colors,
                max_radius,
                rng,
            ));
        }
        // {n_{M-1}, s_0} -> ∅ (death: the terminal sink)
        rules.push(catalyst_death(nonsources[m - 1], root, &colors));
        // {s_j, s_0} -> {n_0} for each non-root source
        for &sj in &sources[1..] {
            rules.push(backbone_rule2(sj, root, n0, &colors, max_radius, rng));
        }
    }

    // §3.5 extra reactions (richness; G1/G2 are monotone, so they can only
    // add production/death paths). Every rule consumes 2..=5 ingredient
    // particles (smaller more probable) and produces 1..=10 product particles
    // (smaller more probable); death rules (probability ~1/4) have empty
    // products. Extras are then forced to obey G3 — every rule with products
    // must be **mass-decreasing** (Σ input mass > Σ output mass): products are
    // drawn and rejected unless they satisfy G3, retrying a bounded number of
    // times; if no draw qualifies, the rule falls back to death (always legal,
    // and G1/G2 are untouched because extras are monotone additions — a death
    // extra only adds extinction paths). The retry draws are PRNG-driven and
    // deterministic (plan.md §3.3).
    for _ in 0..opts.extra {
        let ingredients: Vec<RawIngredient> = split_particles(rng, opts.colors, 2, 5)
            .into_iter()
            .map(|(i, quantity)| RawIngredient {
                particle: colors[i],
                quantity,
            })
            .collect();
        // G3 mass check in **f64** — exactly the same sums `all_mass_decreasing`
        // uses in `generate()`'s self-check, so a draw that passes here can
        // never fail verification (f32 sums could round `m_out < m_in` when the
        // exact values are equal — a mass-identical rule — and then the f64
        // self-check would reject the whole config as `GenerateError::Internal`
        // for a legal seed; see the "Mass (weight) + momentum" review). Masses
        // are f32 (exact in f64) and quantities `1..=10`, so every sum is
        // exact in f64.
        let m_in: f64 = ingredients
            .iter()
            .map(|ing| mass_of[&ing.particle] as f64 * ing.quantity as f64)
            .sum();
        let products: Vec<RawIngredient> = if rng.random_bool(0.25) {
            vec![] // death
        } else {
            draw_mass_decreasing_products(rng, opts.colors, &colors, &mass_of, m_in)
        };
        // Energy flavor follows the actual spawned count: 1 product -> blast
        // (release_speed + blast_radius), >= 2 -> recoil (release_speed only).
        let total_products: u32 = products.iter().map(|p| p.quantity).sum();
        let (release_speed, blast_radius) = match total_products {
            0 => (0.0, 0.0), // death: energy knobs are ignored anyway
            1 => {
                if rng.random_bool(0.4) {
                    (
                        rng.random_range(0.0..=8.0),
                        rng.random_range(0.0..=1.5 * max_radius),
                    )
                } else {
                    (0.0, 0.0)
                }
            }
            _ => {
                if rng.random_bool(0.4) {
                    (rng.random_range(0.0..=8.0), 0.0)
                } else {
                    (0.0, 0.0)
                }
            }
        };
        rules.push(RawTransformation {
            ingredients,
            products,
            release_speed,
            blast_radius,
            radius: Some(rng.random_range(min_radius..=2.0 * max_radius)),
        });
    }

    // §3.6 attraction matrix: each unordered pair (including i == j) at most
    // once, with probability ~0.4.
    let mut attractions: Vec<RawAttraction> = Vec::new();
    for a in 0..opts.colors {
        for b in a..opts.colors {
            if rng.random_bool(0.4) {
                attractions.push(RawAttraction {
                    particle_a: colors[a],
                    particle_b: colors[b],
                    attraction: rng.random_range(-1.0..=1.0),
                });
            }
        }
    }

    // Canonical entry form: no rule repeats a color across its ingredient or
    // product entries — same-color entries are merged into a single entry with
    // the summed quantity (`{s_0, s_0}` renders as one `quantity = 2`
    // ingredient, never two `quantity = 1` entries of the same color). The
    // greedy matcher treats both forms identically, and this pass draws **no
    // RNG**, so the deterministic draw order — and every config for a given
    // seed — is otherwise unchanged.
    let rules: Vec<RawTransformation> = rules
        .into_iter()
        .map(|mut rule| {
            rule.ingredients = merge_same_color(&rule.ingredients);
            rule.products = merge_same_color(&rule.products);
            rule
        })
        .collect();

    RawConfig {
        x_size: Some(x_size),
        y_size: Some(y_size),
        dt,
        particle_radius,
        min_radius,
        max_radius,
        repel,
        friction,
        initial_speed,
        force_scale,
        workers: 8,
        // Generated worlds get a generous spawn grace: a newborn particle
        // must survive 8 complete ticks before it may react (age >= 8), so
        // source emissions and transform products form a visible, tuneable
        // population cloud instead of reacting/dying almost instantly. It is
        // a plain config value — no Rng draw — so the draw order is
        // unaffected.
        spawn_grace: 8,
        particles,
        sources: source_entries,
        particles_attraction: attractions,
        particles_transformations: rules,
    }
}

/// A backbone rule `{a x1 + b x1} -> {to x1}`: two ingredient particles (the
/// root source is the usual catalyst), one product, optionally with a blast
/// (single-product rules can blast; recoil needs >= 2 products, so it is left
/// to the extras). When `a == b` (the root rule `{s_0, s_0}`), the
/// canonical-form pass merges the two entries into one `quantity = 2` entry in
/// the emitted text.
fn backbone_rule2(
    a: usize,
    b: usize,
    to: usize,
    colors: &[Color],
    max_radius: f32,
    rng: &mut ChaCha8Rng,
) -> RawTransformation {
    let (release_speed, blast_radius) = maybe_blast(max_radius, rng);
    RawTransformation {
        ingredients: vec![
            RawIngredient {
                particle: colors[a],
                quantity: 1,
            },
            RawIngredient {
                particle: colors[b],
                quantity: 1,
            },
        ],
        products: vec![RawIngredient {
            particle: colors[to],
            quantity: 1,
        }],
        release_speed,
        blast_radius,
        radius: None,
    }
}

/// A death rule `{from x1 + cat x1} -> ∅`: two ingredient particles, no
/// products (the mass sink). `cat` is the root source for backbone rules.
fn catalyst_death(from: usize, cat: usize, colors: &[Color]) -> RawTransformation {
    RawTransformation {
        ingredients: vec![
            RawIngredient {
                particle: colors[from],
                quantity: 1,
            },
            RawIngredient {
                particle: colors[cat],
                quantity: 1,
            },
        ],
        products: vec![],
        release_speed: 0.0,
        blast_radius: 0.0,
        radius: None,
    }
}

/// Merge same-color entries of an ingredient/product list into one entry with
/// the summed quantity, preserving first-occurrence order. The canonical-form
/// pass in [`build_raw`] runs this over every rule so the emitted text never
/// repeats a color across entries — `{a, a}` renders as a single
/// `quantity = 2` entry, which the greedy matcher treats exactly like two
/// `quantity = 1` entries. Pure text normalization: draws **no RNG**, so the
/// generator's deterministic draw order is untouched.
fn merge_same_color(entries: &[RawIngredient]) -> Vec<RawIngredient> {
    let mut merged: Vec<RawIngredient> = Vec::with_capacity(entries.len());
    for e in entries {
        match merged.iter_mut().find(|m| m.particle == e.particle) {
            Some(m) => m.quantity += e.quantity,
            None => merged.push(RawIngredient {
                particle: e.particle,
                quantity: e.quantity,
            }),
        }
    }
    merged
}

/// Pick a value in `min..=max` with **linearly decaying weight** — smaller
/// values are more probable: `weight(v) = max - v + 1` (e.g. for 2..=5 the
/// odds are 4:3:2:1).
fn pick_small(rng: &mut ChaCha8Rng, min: usize, max: usize) -> usize {
    let span = max - min + 1;
    let total: usize = span * (span + 1) / 2; // sum of weights 1..=span
    let mut r = rng.random_range(0..total);
    for v in min..=max {
        let weight = max - v + 1;
        if r < weight {
            return v;
        }
        r -= weight;
    }
    unreachable!("pick_small: weights cover the whole range")
}

/// Split a random total particle count (`min_q..=max_q`, smaller more
/// probable) into a random number of distinct-color entries, each with
/// quantity `>= 1` (the number of entries is also skewed small, capped by the
/// total and the palette size). Returns `(color_index, quantity)` pairs whose
/// quantities sum to the total. The picked indices are **distinct**, so the
/// pairs never repeat a color; the canonical-form pass in `build_raw` merges
/// same-color entries from any other source before serialization.
fn split_particles(
    rng: &mut ChaCha8Rng,
    n_colors: usize,
    min_q: usize,
    max_q: usize,
) -> Vec<(usize, u32)> {
    let q = pick_small(rng, min_q, max_q);
    let k = pick_small(rng, 1, q.min(n_colors));
    let mut parts = vec![1u32; k];
    let mut extra = (q - k) as u32;
    while extra > 0 {
        parts[rng.random_range(0..k)] += 1;
        extra -= 1;
    }
    pick_k(rng, n_colors, k).into_iter().zip(parts).collect()
}

/// How many product draws an extra rule attempts before falling back to death
/// (plan.md §3.3).
const MAX_MASS_ATTEMPTS: usize = 5;

/// Draw `1..=10` product particles (smaller more probable, via
/// [`split_particles`]) whose **total mass is strictly below `m_in`** (G3,
/// plan.md §3.3), retrying up to [`MAX_MASS_ATTEMPTS`] times. If no draw
/// qualifies, fall back to `vec![]` — a death rule (always legal: G1/G2 are
/// monotone under extra death rules and `no_single_particle_rules` still holds
/// because the ingredients were already drawn as 2..=5). The retries are
/// PRNG-driven, so the result is deterministic for a given seed.
///
/// Both sums run in **f64** (masses are f32 → exact in f64, quantities
/// `1..=10`), matching [`all_mass_decreasing`] exactly — acceptance here and
/// verification in `generate()` can never disagree, so a legal seed can never
/// hard-fail the self-check (see the "Mass (weight) + momentum" review).
fn draw_mass_decreasing_products(
    rng: &mut ChaCha8Rng,
    n_colors: usize,
    colors: &[Color],
    mass_of: &std::collections::HashMap<Color, f32>,
    m_in: f64,
) -> Vec<RawIngredient> {
    for _ in 0..MAX_MASS_ATTEMPTS {
        let products: Vec<RawIngredient> = split_particles(rng, n_colors, 1, 10)
            .into_iter()
            .map(|(i, quantity)| RawIngredient {
                particle: colors[i],
                quantity,
            })
            .collect();
        let m_out: f64 = products
            .iter()
            .map(|p| mass_of[&p.particle] as f64 * p.quantity as f64)
            .sum();
        if m_out < m_in {
            return products;
        }
    }
    vec![]
}

/// With probability ~0.3, give a single-product rule a blast:
/// `release_speed ∈ [0, 8]`, `blast_radius ∈ [0, 1.5·max_radius]`.
fn maybe_blast(max_radius: f32, rng: &mut ChaCha8Rng) -> (f32, f32) {
    if rng.random_bool(0.3) {
        (
            rng.random_range(0.0..=8.0),
            rng.random_range(0.0..=1.5 * max_radius),
        )
    } else {
        (0.0, 0.0)
    }
}

/// `k` distinct indices in `0..n`, in random order.
fn pick_k(rng: &mut ChaCha8Rng, n: usize, k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n).collect();
    idx.shuffle(rng);
    idx.truncate(k);
    idx
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    fn generate_ok(colors: usize, sources: usize, extra: usize, seed: u64) -> String {
        generate(&GenOptions {
            colors,
            sources,
            extra,
            seed: Some(seed),
        })
        .expect("generation should succeed")
    }

    #[test]
    fn guarantees_hold_across_grid_of_n_and_s() {
        // The important property: for every (N, S) and several seeds, both
        // fixpoint guarantees hold on the generated config.
        for colors in 2..=10usize {
            for sources in 1..=colors {
                for seed in [1u64, 7, 42] {
                    let text = generate_ok(colors, sources, 6, seed);
                    let cfg =
                        Config::from_toml(&text).expect("generated config must parse and validate");
                    assert!(
                        all_reachable(&cfg),
                        "G1 failed: N={colors} S={sources} seed={seed}"
                    );
                    assert!(
                        all_extinguishable(&cfg),
                        "G2 failed: N={colors} S={sources} seed={seed}"
                    );
                }
            }
        }
    }

    #[test]
    fn round_trips_through_config_pipeline() {
        for seed in 0..25u64 {
            let text = generate_ok(7, 2, 6, seed);
            Config::from_toml(&text).expect("generated config must parse and validate");
        }
    }

    #[test]
    fn same_seed_is_byte_identical_different_seeds_differ() {
        let a = generate_ok(8, 3, 7, 99);
        let b = generate_ok(8, 3, 7, 99);
        assert_eq!(a, b, "same seed must produce byte-identical TOML");
        let c = generate_ok(8, 3, 7, 100);
        assert_ne!(a, c, "different seeds must produce different configs");
    }

    #[test]
    fn dt_is_always_0_1_and_spawn_grace_always_8() {
        // These two are constants of the generator (not draws): every
        // generated config runs at the canonical 0.1 timestep and gives
        // newborns an 8-tick reaction grace, regardless of seed.
        for seed in 0..10u64 {
            let text = generate_ok(7, 2, 6, seed);
            assert!(
                text.contains("\ndt = 0.1\n"),
                "seed {seed}: expected a fixed `dt = 0.1`, got:\n{text}"
            );
            assert!(
                text.contains("\nspawn_grace = 8\n"),
                "seed {seed}: expected a fixed `spawn_grace = 8`, got:\n{text}"
            );
        }
    }

    #[test]
    fn generated_sources_have_spawn_radius_variation() {
        // Spawn jitter is a real draw per source (uniform on [0, min_radius]),
        // so generated worlds don't stack every emission at the point source —
        // and it never exceeds `min_radius`, the smallest reaction radius any
        // generated rule can have.
        let mut total = 0;
        let mut nonzero = 0;
        let mut max_radius_ratio = 0.0f32;
        for seed in 0..12u64 {
            let cfg = Config::from_toml(&generate_ok(5, 2, 4, seed)).unwrap();
            for s in &cfg.sources {
                total += 1;
                nonzero += (s.spawn_radius > 0.0) as usize;
                assert!(
                    (0.0..=cfg.min_radius).contains(&s.spawn_radius),
                    "seed {seed}: spawn_radius {} outside [0, min_radius {}]",
                    s.spawn_radius,
                    cfg.min_radius
                );
                max_radius_ratio = max_radius_ratio.max(s.spawn_radius / cfg.min_radius);
            }
        }
        assert_eq!(
            nonzero, total,
            "expected some spawn jitter on every source ({nonzero}/{total})"
        );
        assert!(
            max_radius_ratio > 0.5,
            "spawn radii should spread across [0, min_radius], max ratio {max_radius_ratio}"
        );
    }

    #[test]
    fn every_generated_field_has_a_comment_above_it() {
        for seed in 0..8u64 {
            let text = generate_ok(6, 2, 5, seed);
            // Provenance header, and the decorated text must still parse.
            assert!(
                text.starts_with("# Generated by `particle-sim gen --seed "),
                "seed {seed}: missing provenance header:\n{text}"
            );
            Config::from_toml(&text).expect("decorated config must still parse");

            // Invariant: every non-blank, non-comment line (a field or a
            // `[[…]]` table header) is immediately preceded by a `#` comment
            // line — so every generated field is explained, once per
            // occurrence.
            let mut prev_was_comment = true; // the header comment leads
            for line in text.lines() {
                if line.is_empty() || line.starts_with('#') {
                    if !line.is_empty() {
                        prev_was_comment = true;
                    }
                    continue;
                }
                assert!(
                    prev_was_comment,
                    "seed {seed}: line has no comment above it: {line:?}\n{text}"
                );
                prev_was_comment = false;
            }
        }
    }

    #[test]
    fn all_sources_edge_case_is_death_only() {
        // S == N: every color is a source → one death rule per source, no
        // backbone chain, no extras.
        let text = generate_ok(5, 5, 0, 3);
        let cfg = Config::from_toml(&text).unwrap();
        assert_eq!(cfg.sources.len(), 5);
        assert_eq!(cfg.transformations.len(), 5);
        assert!(
            cfg.transformations.iter().all(|t| t.products.is_empty()),
            "every rule must be a death rule when all colors are sources"
        );
        // Each death rule consumes two particles: the source itself plus the
        // root source as the catalyst (no single-particle transformations).
        // Same-color entries are merged, so the root's own death rule
        // `{s_0, s_0} -> ∅` is a single quantity-2 entry; every rule's
        // ingredient entries must be distinct colors summing to 2.
        let root = cfg.sources[0].color_index;
        for t in &cfg.transformations {
            let mut seen: HashSet<usize> = HashSet::new();
            for ing in &t.ingredients {
                assert!(
                    seen.insert(ing.color_index),
                    "ingredient colors must be distinct (same-color entries merged)"
                );
            }
            assert_eq!(
                t.ingredients.iter().map(|i| i.quantity).sum::<u32>(),
                2,
                "two ingredient particles total"
            );
            assert!(
                t.ingredients.iter().any(|i| i.color_index == root),
                "the root source is the catalyst in every death rule"
            );
        }
        assert!(all_reachable(&cfg));
        assert!(all_extinguishable(&cfg));
    }

    #[test]
    fn single_source_minimal_world_is_a_chain() {
        // N=2, S=1, extra=0: exactly the backbone chain
        // {s_0, s_0} -> {n_0} and {n_0, s_0} -> ∅.
        let text = generate_ok(2, 1, 0, 5);
        let cfg = Config::from_toml(&text).unwrap();
        assert_eq!(cfg.palette.len(), 2);
        assert_eq!(cfg.sources.len(), 1);
        assert_eq!(cfg.transformations.len(), 2);
        let src_color = cfg.sources[0].color_index;
        // {s_0, s_0} -> {n_0}: two particles of the same color, merged into a
        // single quantity-2 ingredient entry (the emitted text never repeats a
        // color across a rule's entries).
        let first = &cfg.transformations[0];
        assert_eq!(first.ingredients.len(), 1);
        assert_eq!(first.ingredients[0].color_index, src_color);
        assert_eq!(first.ingredients[0].quantity, 2);
        assert_eq!(first.products.len(), 1);
        // {n_0, s_0} -> ∅: the death terminal.
        let death = &cfg.transformations[1];
        assert_eq!(death.ingredients.len(), 2);
        assert_eq!(death.ingredients.iter().map(|i| i.quantity).sum::<u32>(), 2);
        assert_eq!(death.products.len(), 0);
        assert!(all_reachable(&cfg));
        assert!(all_extinguishable(&cfg));
    }

    #[test]
    fn no_single_particle_transformations_across_grid() {
        // The generator's contract: every rule consumes >= 2 ingredient
        // particles (2..=5) and produces 0 (death) or 1..=10 particles.
        for colors in 2..=10usize {
            for sources in 1..=colors {
                for seed in [1u64, 7, 42] {
                    let cfg = Config::from_toml(&generate_ok(colors, sources, 6, seed)).unwrap();
                    assert!(
                        no_single_particle_rules(&cfg),
                        "single-particle rule found: N={colors} S={sources} seed={seed}"
                    );
                }
            }
        }
    }

    #[test]
    fn no_rule_repeats_a_color_across_entries() {
        // Canonical entry form: same-color ingredient/product entries are
        // merged into one entry with the summed quantity, so the emitted text
        // never repeats a color within a rule — e.g. the backbone root rule
        // `{s_0, s_0} -> {n_0}` renders as a single `quantity = 2` ingredient,
        // not two `quantity = 1` entries of the same color. The greedy
        // matcher treats both forms identically; this pins the text shape.
        for colors in 2..=10usize {
            for sources in 1..=colors {
                for seed in [1u64, 7, 42] {
                    let cfg = Config::from_toml(&generate_ok(colors, sources, 6, seed)).unwrap();
                    for (ri, t) in cfg.transformations.iter().enumerate() {
                        let mut seen_ing: HashSet<usize> = HashSet::new();
                        for ing in &t.ingredients {
                            assert!(
                                seen_ing.insert(ing.color_index),
                                "repeated ingredient color in rule {ri}: N={colors} S={sources} seed={seed}"
                            );
                        }
                        let mut seen_prod: HashSet<usize> = HashSet::new();
                        for prod in &t.products {
                            assert!(
                                seen_prod.insert(prod.color_index),
                                "repeated product color in rule {ri}: N={colors} S={sources} seed={seed}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn smaller_counts_are_more_probable() {
        // Deterministic (fixed seeds): across many generated extras, the
        // ingredient count is weighted toward the small end of 2..=5 and the
        // product count toward the small end of 1..=10. N=7, S=1 has exactly
        // 7 backbone rules (root rule + 5 chain + 1 death), so extras start
        // at index 7.
        let mut ing_totals: HashMap<u32, usize> = HashMap::new();
        let mut prod_totals: HashMap<u32, usize> = HashMap::new();
        for seed in 0..40u64 {
            let cfg = Config::from_toml(&generate_ok(7, 1, 8, seed)).unwrap();
            assert!(cfg.transformations.len() >= 7);
            for t in &cfg.transformations[7..] {
                let ing: u32 = t.ingredients.iter().map(|i| i.quantity).sum();
                let prod: u32 = t.products.iter().map(|p| p.quantity).sum();
                *ing_totals.entry(ing).or_insert(0) += 1;
                *prod_totals.entry(prod).or_insert(0) += 1;
            }
        }
        // ~320 extra rules; the probability gap between the extremes is huge
        // (4:1 for ingredients, 10:1 for products), so these hold for any
        // fixed seed set.
        let ing2 = ing_totals.get(&2).copied().unwrap_or(0);
        let ing5 = ing_totals.get(&5).copied().unwrap_or(0);
        assert!(
            ing2 > ing5 * 2,
            "2-particle ingredients must be much more common than 5-particle: {ing_totals:?}"
        );
        let prod1 = prod_totals.get(&1).copied().unwrap_or(0);
        let prod10 = prod_totals.get(&10).copied().unwrap_or(0);
        assert!(
            prod1 > prod10 * 2,
            "1-particle products must be much more common than 10-particle: {prod_totals:?}"
        );
        // And the bounds themselves are respected by every extra rule.
        assert!(
            ing_totals.keys().all(|&k| (2..=5).contains(&k)),
            "ingredient totals out of 2..=5: {ing_totals:?}"
        );
        assert!(
            prod_totals.keys().all(|&k| k == 0 || (1..=10).contains(&k)),
            "product totals out of 0..=10: {prod_totals:?}"
        );
    }

    #[test]
    fn all_generated_rules_are_mass_decreasing() {
        // G3 (plan.md §3.4): every rule with non-empty products consumes more
        // mass than it produces — across the (N, S) grid and several seeds.
        // `generate` itself self-checks this, so a violation would already be
        // an Internal error; this pins it directly on the resolved configs.
        // (Note: acceptance inside `build_raw` and this check both run in f64,
        // so a config `generate` returns can never fail here.)
        for colors in 2..=10usize {
            for sources in 1..=colors {
                for seed in [1u64, 7, 42] {
                    let cfg = Config::from_toml(&generate_ok(colors, sources, 6, seed)).unwrap();
                    assert!(
                        all_mass_decreasing(&cfg),
                        "mass-increasing rule: N={colors} S={sources} seed={seed}"
                    );
                }
            }
        }
    }

    #[test]
    fn mass_decreasing_acceptance_matches_self_check() {
        // Regression for the f32/f64 acceptance mismatch: these exact legal
        // invocations used to hard-fail `generate` with
        // `GenerateError::Internal` ("products are not mass-decreasing") because
        // the extra-rule acceptance summed masses in f32 (rounding `m_out <
        // m_in` for a mass-identical rule) while the f64 self-check correctly
        // saw `m_out == m_in`. With both sides in f64, every one must succeed
        // and the returned config must pass `all_mass_decreasing`.
        let cases: [(usize, usize, usize, u64); 6] = [
            (4, 1, 15, 206),
            (3, 1, 20, 32),
            (2, 2, 2, 417),
            (4, 2, 15, 232),
            (5, 3, 10, 173),
            (6, 3, 20, 450),
        ];
        for (colors, sources, extra, seed) in cases {
            let text = generate(&GenOptions {
                colors,
                sources,
                extra,
                seed: Some(seed),
            })
            .unwrap_or_else(|e| panic!("N={colors} S={sources} K={extra} seed={seed}: {e}"));
            let cfg = Config::from_toml(&text).expect("generated config must parse");
            assert!(
                all_mass_decreasing(&cfg),
                "N={colors} S={sources} K={extra} seed={seed}: G3 violated"
            );
        }
    }

    #[test]
    fn generated_friction_is_always_zero() {
        // Friction is the entropy sink that dissipates momentum; a
        // momentum-conserving chemistry always turns it off (plan.md §3.1).
        for seed in 0..20u64 {
            let cfg = Config::from_toml(&generate_ok(7, 2, 6, seed)).unwrap();
            assert_eq!(cfg.friction, 0.0, "seed {seed}");
        }
    }

    #[test]
    fn backbone_masses_satisfy_the_chain() {
        // plan.md §3.2: sources share one mass; the non-source chain is
        // non-increasing with `m(n_0) < 2·src_mass`. N=4, S=1, extra=0 gives
        // exactly the backbone: {s0,s0}->{n0}, {n0,s0}->{n1}, {n1,s0}->{n2},
        // {n2,s0}->∅ (walked via the rules' products).
        let cfg = Config::from_toml(&generate_ok(4, 1, 0, 9)).unwrap();
        assert_eq!(cfg.transformations.len(), 4); // 3 chain + 1 death
        let root = cfg.sources[0].color_index;
        let src_mass = cfg.masses[root];
        assert!((2.0..=4.0).contains(&src_mass), "src_mass = {src_mass}");
        for s in &cfg.sources {
            assert_eq!(
                cfg.masses[s.color_index], src_mass,
                "all sources share one mass"
            );
        }
        // Walk the chain from the rules: rule i's single product is n_i.
        let n: Vec<usize> = cfg.transformations[..3]
            .iter()
            .map(|t| t.products[0].color_index)
            .collect();
        assert!(cfg.masses[n[0]] < 2.0 * src_mass, "m(n_0) < 2·src_mass");
        for w in n.windows(2) {
            assert!(
                cfg.masses[w[1]] <= cfg.masses[w[0]],
                "chain must be non-increasing: {} -> {}",
                cfg.masses[w[0]],
                cfg.masses[w[1]]
            );
        }
        // The terminal death rule consumes the last chain color + the root.
        let death = &cfg.transformations[3];
        assert!(death.products.is_empty());
        assert!(death.ingredients.iter().any(|i| i.color_index == n[2]));
        assert!(death.ingredients.iter().any(|i| i.color_index == root));
    }

    #[test]
    fn extras_fall_back_to_death_when_mass_would_grow() {
        // G3 retry+fallback (plan.md §3.3) pinned at the helper level, plus a
        // structural check over generated configs:
        //
        // 1. m_in below every possible single-particle mass -> no draw can
        //    qualify -> all MAX_MASS_ATTEMPTS retries exhaust and the rule
        //    falls back to death (empty products) on every seed.
        // 2. m_in above every possible total (10 particles of the heaviest
        //    color) -> every draw qualifies -> non-empty products on every seed.
        // 3. Across many generated configs, no rule with products violates
        //    G3 (Σ in > Σ out) — the fallback guarantees the property even
        //    when a drawn products set would grow mass.
        let colors: Vec<Color> = vec![
            Color::parse("#ff0000").unwrap(),
            Color::parse("#00ff00").unwrap(),
        ];
        let mut mass_of: std::collections::HashMap<Color, f32> = std::collections::HashMap::new();
        mass_of.insert(colors[0], 4.0);
        mass_of.insert(colors[1], 0.25);

        // m_in = 0.1: even one light (0.25) particle exceeds it -> always death.
        for seed in 0..20u64 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            for _ in 0..10 {
                let products = draw_mass_decreasing_products(&mut rng, 2, &colors, &mass_of, 0.1);
                assert!(
                    products.is_empty(),
                    "seed {seed}: a draw must not qualify below the mass floor"
                );
            }
        }
        // m_in = 100.0: max product mass 10·4 = 40 < 100 -> always products.
        for seed in 0..20u64 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            for _ in 0..10 {
                let products = draw_mass_decreasing_products(&mut rng, 2, &colors, &mass_of, 100.0);
                assert!(
                    !products.is_empty(),
                    "seed {seed}: every draw must qualify with a huge m_in"
                );
                let m_out: f64 = products
                    .iter()
                    .map(|p| mass_of[&p.particle] as f64 * p.quantity as f64)
                    .sum();
                assert!(m_out < 100.0);
            }
        }

        // Structural: generated extras never violate G3 across many seeds.
        for seed in 0..30u64 {
            let cfg = Config::from_toml(&generate_ok(7, 2, 10, seed)).unwrap();
            assert!(
                all_mass_decreasing(&cfg),
                "seed {seed}: a products rule is not mass-decreasing"
            );
        }
    }

    #[test]
    fn pick_small_prefers_small_values() {
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let mut counts = [0usize; 5]; // values 1..=5
        for _ in 0..20_000 {
            counts[pick_small(&mut rng, 1, 5) - 1] += 1;
        }
        // weight(v) = 6 - v: strictly decreasing, so counts must be too.
        for w in counts.windows(2) {
            assert!(w[0] > w[1], "counts must strictly decrease: {counts:?}");
        }
        assert_eq!(counts.iter().sum::<usize>(), 20_000);
    }

    #[test]
    fn colors_are_distinct() {
        for seed in [1u64, 2, 3, 4, 5] {
            let cfg = Config::from_toml(&generate_ok(9, 2, 5, seed)).unwrap();
            let unique: HashSet<Color> = cfg.palette.iter().copied().collect();
            assert_eq!(
                unique.len(),
                cfg.palette.len(),
                "generated colors must be distinct (seed {seed})"
            );
        }
    }

    #[test]
    fn invalid_options_are_rejected() {
        assert!(matches!(
            generate(&GenOptions {
                colors: 1,
                sources: 1,
                extra: 0,
                seed: Some(1),
            }),
            Err(GenerateError::InvalidInput(_))
        ));
        assert!(matches!(
            generate(&GenOptions {
                colors: 5,
                sources: 0,
                extra: 0,
                seed: Some(1),
            }),
            Err(GenerateError::InvalidInput(_))
        ));
        assert!(matches!(
            generate(&GenOptions {
                colors: 5,
                sources: 6,
                extra: 0,
                seed: Some(1),
            }),
            Err(GenerateError::InvalidInput(_))
        ));
        // Beyond the recording palette cap: rejected up front (a huge N would
        // otherwise generate a file that fails Config::resolve — or, past
        // 0xFFFFFF, never terminate the distinct-color draw).
        assert!(matches!(
            generate(&GenOptions {
                colors: 65_537,
                sources: 1,
                extra: 0,
                seed: Some(1),
            }),
            Err(GenerateError::InvalidInput(_))
        ));
    }

    #[test]
    fn fixpoint_checks_pass_on_well_formed_chemistry() {
        // Hand-built: source -> chain -> death, exactly the backbone shape.
        let toml = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"
count = 1

[[particles]]
color = "#00ff00"
count = 1

[[particles]]
color = "#0000ff"
count = 1

[[sources]]
particle = "#ff0000"
x = 5.0
y = 5.0
rate = 1.0

[[particles-transformations]]
ingredients = [{ particle = "#ff0000", quantity = 1 }]
products = [{ particle = "#00ff00", quantity = 1 }]

[[particles-transformations]]
ingredients = [{ particle = "#00ff00", quantity = 1 }]
products = [{ particle = "#0000ff", quantity = 1 }]

[[particles-transformations]]
ingredients = [{ particle = "#0000ff", quantity = 1 }]
products = []
"##;
        let cfg = Config::from_toml(toml).unwrap();
        assert!(all_reachable(&cfg));
        assert!(all_extinguishable(&cfg));
    }

    #[test]
    fn fixpoint_checks_detect_unreachable_and_unextinguishable() {
        // A self-loop only: no source, no death — both checks must fail.
        let toml = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"
count = 1

[[particles]]
color = "#00ff00"
count = 1

[[particles-transformations]]
ingredients = [{ particle = "#ff0000", quantity = 1 }]
products = [{ particle = "#ff0000", quantity = 1 }]
"##;
        let cfg = Config::from_toml(toml).unwrap();
        assert!(!all_reachable(&cfg), "#00ff00 is unreachable");
        assert!(!all_extinguishable(&cfg), "neither color has a death path");
    }
}
