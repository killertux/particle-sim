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
/// The returned text round-trips through [`Config::from_toml`], and both
/// fixpoint guarantees ([`all_reachable`] / [`all_extinguishable`]) are
/// re-checked before the text is returned — an internal failure surfaces as
/// [`GenerateError::Internal`] instead of a broken file.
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

    // Self-verify: parse back through the real config pipeline, then re-run
    // the two fixpoint guarantees. A failure here is a generator bug — refuse
    // to return the text rather than let a broken config be written.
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
    Ok(text)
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
/// world/physics (§3.7) → distinct colors (§3.2) → source shuffle (§3.3) →
/// per-color counts → source positions/rates → backbone rules (§3.4) →
/// extra rules (§3.5) → attraction pairs (§3.6).
fn build_raw(opts: &GenOptions, rng: &mut ChaCha8Rng) -> RawConfig {
    // §3.7 world / physics parameters.
    let x_size = rng.random_range(512..=2048u64);
    let y_size = rng.random_range(512..=2048u64);
    let dt = rng.random_range(0.05..=0.15);
    let particle_radius = rng.random_range(1.0..=4.0);
    let min_radius = rng.random_range(10.0..=30.0);
    // Strictly > min_radius (validation requires it; the tent needs a peak).
    let max_radius = min_radius + rng.random_range(20.0..=80.0);
    let repel = rng.random_range(0.5..=1.5);
    let friction = rng.random_range(0.0..=0.5);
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

    let particles: Vec<RawParticle> = colors
        .iter()
        .map(|&c| RawParticle {
            color: c,
            count: rng.random_range(300..=3000u32),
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
    // particles of one color, which the greedy matcher treats exactly like a
    // quantity-2 entry.
    let mut rules: Vec<RawTransformation> = Vec::new();
    if m == 0 {
        // Every color is a source; reachability is trivially true. One death
        // rule per source for G2, each with two ingredients.
        for &si in &sources {
            rules.push(catalyst_death(si, root, &colors, rng));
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
        rules.push(catalyst_death(nonsources[m - 1], root, &colors, rng));
        // {s_j, s_0} -> {n_0} for each non-root source
        for &sj in &sources[1..] {
            rules.push(backbone_rule2(sj, root, n0, &colors, max_radius, rng));
        }
    }

    // §3.5 extra reactions (richness; G1/G2 are monotone, so they can only
    // add production/death paths). Every rule consumes 2..=5 ingredient
    // particles (smaller more probable) and produces 1..=10 product particles
    // (smaller more probable); death rules (probability ~1/4) have empty
    // products.
    for _ in 0..opts.extra {
        let ingredients: Vec<RawIngredient> = split_particles(rng, opts.colors, 2, 5)
            .into_iter()
            .map(|(i, quantity)| RawIngredient {
                particle: colors[i],
                quantity,
            })
            .collect();
        let products: Vec<RawIngredient> = if rng.random_bool(0.25) {
            vec![] // death
        } else {
            split_particles(rng, opts.colors, 1, 10)
                .into_iter()
                .map(|(i, quantity)| RawIngredient {
                    particle: colors[i],
                    quantity,
                })
                .collect()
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
            max_firings: rng.random_range(1..=10u32),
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
        particles,
        sources: source_entries,
        particles_attraction: attractions,
        particles_transformations: rules,
    }
}

/// A backbone rule `{a x1 + b x1} -> {to x1}`: two ingredient particles (the
/// root source is the usual catalyst), one product, random `max_firings`,
/// optionally with a blast (single-product rules can blast; recoil needs >= 2
/// products, so it is left to the extras).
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
        max_firings: rng.random_range(1..=10u32),
    }
}

/// A death rule `{from x1 + cat x1} -> ∅`: two ingredient particles, no
/// products (the mass sink). `cat` is the root source for backbone rules.
fn catalyst_death(
    from: usize,
    cat: usize,
    colors: &[Color],
    rng: &mut ChaCha8Rng,
) -> RawTransformation {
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
        max_firings: rng.random_range(1..=10u32),
    }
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
/// quantities sum to the total. Same-color duplication is *not* merged: two
/// entries of one color read as "two particles of the same color", which the
/// greedy matcher treats exactly like a quantity-2 entry.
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
        let root = cfg.sources[0].color_index;
        for t in &cfg.transformations {
            assert_eq!(t.ingredients.len(), 2, "two ingredients per death rule");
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
        // {s_0, s_0} -> {n_0}: two particles of the same color.
        let first = &cfg.transformations[0];
        assert_eq!(first.ingredients.len(), 2);
        assert!(first.ingredients.iter().all(|i| i.color_index == src_color));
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
