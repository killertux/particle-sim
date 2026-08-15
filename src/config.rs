//! Configuration loading and validation (`config.toml`).
//!
//! Parses `config.toml` into a validated, resolved [`Config`]: colors are
//! resolved to palette indices, defaults are applied, and every semantic
//! constraint is checked with a clear error message. The simulation consumes
//! [`Config`] directly.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::Path;

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Color
// ---------------------------------------------------------------------------

/// An RGB color as `0xRRGGBB`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Color(u32);

impl Color {
    /// Parse `"#rrggbb"` (6 hex digits, case-insensitive); else `Err` with a message.
    pub fn parse(s: &str) -> Result<Self, String> {
        let bytes = s.as_bytes();
        if s.len() != 7 || bytes[0] != b'#' {
            return Err(format!(
                "invalid color {s:?}: expected \"#rrggbb\" (e.g. \"#ff00aa\")"
            ));
        }
        let mut value: u32 = 0;
        for (i, b) in bytes[1..].iter().enumerate() {
            let digit = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => {
                    return Err(format!(
                        "invalid color {s:?}: non-hex digit '{}' at position {}",
                        *b as char,
                        i + 1
                    ));
                }
            };
            value = value * 16 + u32::from(digit);
        }
        Ok(Color(value))
    }

    /// Format as `"#rrggbb"`.
    pub fn to_hex(self) -> String {
        format!("#{:06x}", self.0)
    }

    /// The raw RGB value as `0xRRGGBB`.
    ///
    /// The recording format stores palette entries as `0xRRGGBB`, and the
    /// renderer needs RGB channels.
    pub const fn to_u32(self) -> u32 {
        self.0
    }

    /// Construct from a raw `0xRRGGBB` value; the top byte is masked off so
    /// the `0xRRGGBB` invariant always holds.
    pub const fn from_u32(v: u32) -> Self {
        Color(v & 0x00FF_FFFF)
    }
}

impl<'de> Deserialize<'de> for Color {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        Color::parse(&s).map_err(serde::de::Error::custom)
    }
}

impl Serialize for Color {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        // Written as "#rrggbb" (mirroring `parse`), so a serialized config
        // round-trips through `Config::from_toml` unchanged.
        serializer.serialize_str(&self.to_hex())
    }
}

// ---------------------------------------------------------------------------
// Raw (unvalidated) schema
// ---------------------------------------------------------------------------

/// TOML shape of the config file. All values are validated in
/// [`Config::resolve`]; this layer only enforces the schema and defaults.
///
/// `Serialize` exists so the config generator (`src/generate.rs`) can emit a
/// complete config and round-trip it through the same schema it was validated
/// against. `pub(crate)` — the raw schema is an implementation detail of
/// config loading/generation, never part of the public API.
#[derive(Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub(crate) struct RawConfig {
    pub(crate) x_size: Option<u64>,
    pub(crate) y_size: Option<u64>,
    #[serde(default = "default_dt")]
    pub(crate) dt: f32,
    #[serde(default = "default_particle_radius")]
    pub(crate) particle_radius: f32,
    #[serde(default = "default_min_radius")]
    pub(crate) min_radius: f32,
    #[serde(default = "default_max_radius")]
    pub(crate) max_radius: f32,
    #[serde(default = "default_repel")]
    pub(crate) repel: f32,
    #[serde(default = "default_friction")]
    pub(crate) friction: f32,
    #[serde(default = "default_initial_speed")]
    pub(crate) initial_speed: f32,
    #[serde(default = "default_force_scale")]
    pub(crate) force_scale: f32,
    #[serde(default = "default_workers")]
    pub(crate) workers: u32,
    /// Reaction eligibility delay (ticks) for particles born during the run
    /// (source emissions and transform products): a particle may not react
    /// until it is `spawn_grace` ticks old. `1` (default) = the classic 1-tick
    /// grace (born tick T, first eligible tick T+1 — bit-identical to the
    /// shipped tick-start snapshot grace); `0` = no grace (react in the birth
    /// tick); `N` = born tick T, first eligible tick T+N. Initial placement
    /// particles and sources are born **mature** (`age = spawn_grace`) so they
    /// react from tick 1. A pure sim-internal counter: no `Rng` draws, no
    /// recording change (plan.md "Configurable spawn grace").
    #[serde(default = "default_spawn_grace")]
    pub(crate) spawn_grace: u32,
    #[serde(default)]
    pub(crate) particles: Vec<RawParticle>,
    #[serde(default)]
    pub(crate) sources: Vec<RawSource>,
    #[serde(default, rename = "particles-attraction")]
    pub(crate) particles_attraction: Vec<RawAttraction>,
    #[serde(default, rename = "particles-transformations")]
    pub(crate) particles_transformations: Vec<RawTransformation>,
}

#[derive(Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub(crate) struct RawParticle {
    pub(crate) color: Color,
    #[serde(default)]
    pub(crate) count: u32,
    /// Per-color mass (`> 0`, finite); default `1.0`. Momentum is `m·v`, the
    /// force step applies `a = F/m`, and transformations conserve the
    /// mass-weighted momentum (see plan.md "Mass (weight) + momentum").
    #[serde(default = "default_mass")]
    pub(crate) mass: f32,
}

#[derive(Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub(crate) struct RawSource {
    pub(crate) particle: Color,
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) rate: f32,
    /// Initial velocity (world units per tick); the source is a real particle
    /// and moves under the same forces as everything else. `0` (default) =
    /// starts at rest (but forces still move it). `vx`/`vy` are used instead
    /// of a speed+direction so no cross-platform f32 trig enters the resolved
    /// config (determinism).
    #[serde(default)]
    pub(crate) vx: f32,
    #[serde(default)]
    pub(crate) vy: f32,
    /// Uniform square jitter applied to each spawned particle's position
    /// (`(dx, dy) ∈ [-spawn_radius, +spawn_radius)²`, torus-wrapped), so a
    /// batch is not a coincident stack at the source. `0` (default) = exact
    /// position spawn and **no `Rng` draw** (plan.md "Source spawn grace +
    /// spacing"); opt-in visual polish, deliberately not a reaction-avoidance
    /// mechanism.
    #[serde(default)]
    pub(crate) spawn_radius: f32,
}

#[derive(Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub(crate) struct RawAttraction {
    pub(crate) particle_a: Color,
    pub(crate) particle_b: Color,
    pub(crate) attraction: f32,
}

#[derive(Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub(crate) struct RawTransformation {
    #[serde(default)]
    pub(crate) ingredients: Vec<RawIngredient>,
    #[serde(default)]
    pub(crate) products: Vec<RawIngredient>,
    /// Energy released per firing (recoil for multi-product rules, blast for
    /// single-product rules); default `0.0`.
    #[serde(default)]
    pub(crate) release_speed: f32,
    /// Blast reach for single-product rules (ignored for multi-product);
    /// default `0.0` (no blast).
    #[serde(default)]
    pub(crate) blast_radius: f32,
    /// Reaction distance: every selected ingredient must be within this of
    /// every other for the rule to fire. `None` (default) → the resolved
    /// `min_radius` (the Particle Life rest distance), so adjacent particles
    /// react by default instead of requiring hard-core overlap.
    #[serde(default)]
    pub(crate) radius: Option<f32>,
}

#[derive(Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub(crate) struct RawIngredient {
    pub(crate) particle: Color,
    pub(crate) quantity: u32,
}

fn default_dt() -> f32 {
    0.1
}
fn default_particle_radius() -> f32 {
    2.0
}
fn default_min_radius() -> f32 {
    20.0
}
fn default_max_radius() -> f32 {
    80.0
}
fn default_repel() -> f32 {
    1.0
}
fn default_friction() -> f32 {
    0.0
}
fn default_mass() -> f32 {
    1.0
}
fn default_initial_speed() -> f32 {
    10.0
}
fn default_force_scale() -> f32 {
    1.0
}
fn default_workers() -> u32 {
    8
}
fn default_spawn_grace() -> u32 {
    1
}

// ---------------------------------------------------------------------------
// Resolved types
// ---------------------------------------------------------------------------

/// A validated, resolved configuration. `palette` index == color index used
/// everywhere else.
#[derive(Debug, Clone)]
pub struct Config {
    pub x_size: u32,
    pub y_size: u32,
    pub dt: f32,
    pub particle_radius: f32,
    /// Rest distance / repulsion boundary: below this separation every pair
    /// (regardless of attraction) is pushed apart (universal repulsion).
    pub min_radius: f32,
    /// Maximum reach of the force: the attraction tent is zero at `max_radius`,
    /// independent of the attraction rule factor (Particle Life model).
    pub max_radius: f32,
    /// Universal short-range repulsion strength (`repel * (d/min_radius - 1)`
    /// below `min_radius`).
    pub repel: f32,
    /// Per-tick velocity damping in `[0, 1]`: `v *= 1 - friction`. Defaults to
    /// `0.0` (no damping) — friction is the entropy sink that dissipates
    /// momentum, so with momentum as a first-class invariant the default turns
    /// it off; an explicit value is still honored.
    pub friction: f32,
    /// Max random speed given to every initially-placed and source-emitted
    /// particle (world units per tick; random direction + magnitude in
    /// `[0, initial_speed]`). `0` disables it (all particles start at rest).
    pub initial_speed: f32,
    pub force_scale: f32,
    /// Force-accumulation chunk count (1..=64). Part of the determinism input
    /// tuple: changing it changes the output for configs with attraction
    /// (see ARCHITECTURE.md §7).
    pub workers: u32,
    /// Reaction eligibility delay (ticks) for newborn particles (source
    /// emissions and transform products): a particle may not react until it is
    /// `spawn_grace` ticks old. Default `1` (the classic 1-tick grace: born
    /// tick T, first eligible tick T+1); `0` = no grace (react in the birth
    /// tick); `N` = `N`-tick delay. Initial placement particles and sources
    /// are born mature (`age = spawn_grace`) so they react from tick 1. A pure
    /// sim-internal counter — no `Rng` draws, never recorded (plan.md
    /// "Configurable spawn grace").
    pub spawn_grace: u32,
    pub palette: Vec<Color>,
    /// Initial particle counts, parallel to `palette`.
    pub initial_counts: Vec<u32>,
    /// Per-color masses (`> 0`), parallel to `palette`. Particles of a color
    /// are identical, and the recording stores only `color_index`/`x`/`y`, so
    /// mass is derived from the color and needs no recording change.
    pub masses: Vec<f32>,
    pub sources: Vec<Source>,
    /// `attraction[a][b]`; a missing pair is `0.0`.
    pub attraction: Vec<Vec<f32>>,
    pub transformations: Vec<Transformation>,
}

/// A particle emitter. In the simulation each source is a **real, immortal
/// particle** of its color (see `sim.rs`): it is placed at `(x, y)` with
/// velocity `(vx, vy)` (world units per tick), participates in forces,
/// integration, wrapping, and collisions like any other particle, and is
/// **never** selected by transformations — it cannot be consumed or deleted.
/// It keeps emitting at `rate` from wherever it currently is.
#[derive(Debug, Clone)]
pub struct Source {
    pub color_index: usize,
    pub x: f32,
    pub y: f32,
    pub rate: f32,
    /// Initial velocity; the source is pushed around by the same forces as
    /// every other particle.
    pub vx: f32,
    pub vy: f32,
    /// Uniform square jitter on each spawned particle's position
    /// (`[-spawn_radius, +spawn_radius)²`, torus-wrapped); `0.0` = exact
    /// position spawn and no `Rng` draw (plan.md "Source spawn grace +
    /// spacing").
    pub spawn_radius: f32,
}

/// A particle → particle conversion rule: consumes `ingredients` (greedy,
/// mutually-within-`radius`) and spawns `products` at the toroidal centroid
/// with the reactants' momentum split evenly (`v_share = P / n_products`).
///
/// `release_speed > 0` adds energy: multi-product rules get a random-axis
/// recoil (`± release_speed·û` on the first two products), single-product
/// rules get a geometric blast kick against the lowest-index neighbor within
/// `blast_radius` (plan.md §1.2/§1.3). `blast_radius` is ignored for
/// multi-product rules. `radius` is the reaction distance (defaults to the
/// config `min_radius`; a finite `>= 0` value when specified explicitly).
///
/// The transform step is **particle-centric with a per-tick snapshot**: each
/// non-source particle is a reaction **center** visited once per tick in id
/// order; the first rule (in config order) whose ingredients the center can
/// seed a full clique for fires and consumes it, and products spawned this
/// tick are inert until the next tick. There is no per-rule firing cap.
/// `products` may be **empty** ("death"): the rule consumes its ingredients
/// and spawns nothing — the mass sink that balances sources.
#[derive(Debug, Clone)]
pub struct Transformation {
    pub ingredients: Vec<Ingredient>,
    pub products: Vec<Ingredient>,
    pub release_speed: f32,
    pub blast_radius: f32,
    pub radius: f32,
}

/// One consumed ingredient or produced particle of a transformation:
/// `color_index` into the palette and `quantity` (both lists; the shape is
/// identical, so one type serves both roles).
#[derive(Debug, Clone)]
pub struct Ingredient {
    pub color_index: usize,
    pub quantity: u32,
}

/// Errors produced while loading or validating a config.
#[derive(Debug)]
pub enum ConfigError {
    /// The file could not be read.
    Io(std::io::Error),
    /// The file is not valid TOML or does not match the schema.
    Parse(toml::de::Error),
    /// The TOML is well-formed but semantically invalid; the message is shown to the user.
    Invalid(String),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::Io(e) => write!(f, "could not read config: {e}"),
            ConfigError::Parse(e) => write!(f, "invalid config file: {e}"),
            ConfigError::Invalid(msg) => write!(f, "invalid config: {msg}"),
        }
    }
}

impl std::error::Error for ConfigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ConfigError::Io(e) => Some(e),
            ConfigError::Parse(e) => Some(e),
            ConfigError::Invalid(_) => None,
        }
    }
}

impl Config {
    /// Parse and validate a config from a TOML string.
    pub fn from_toml(input: &str) -> Result<Self, ConfigError> {
        let raw: RawConfig = toml::from_str(input).map_err(ConfigError::Parse)?;
        Self::resolve(raw)
    }

    /// Read and validate a config from a file.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let input = std::fs::read_to_string(path).map_err(ConfigError::Io)?;
        Self::from_toml(&input)
    }

    /// Palette index of a color, if it is defined.
    pub fn color_index(&self, color: Color) -> Option<usize> {
        self.palette.iter().position(|&c| c == color)
    }

    /// Apply every semantic validation rule to a `RawConfig` and produce the
    /// resolved [`Config`]. Rules are documented in `ARCHITECTURE.md` §4.
    fn resolve(raw: RawConfig) -> Result<Self, ConfigError> {
        // 1. Required, positive grid size.
        let x_size = required_positive_u32("x_size", raw.x_size)?;
        let y_size = required_positive_u32("y_size", raw.y_size)?;

        // 2. Finite, positive scalar parameters; 3. force_scale finite.
        let dt = positive_finite("dt", raw.dt)?;
        let particle_radius = positive_finite("particle_radius", raw.particle_radius)?;
        let min_radius = positive_finite("min_radius", raw.min_radius)?;
        let max_radius = positive_finite("max_radius", raw.max_radius)?;
        // The tent's half-range is (max_radius - min_radius) / 2: if it is
        // zero, `inv_half_range = 2 / (max_radius - min_radius)` divides by
        // zero. Enforce a strict ordering so the tent always has a peak.
        if max_radius <= min_radius {
            return Err(invalid(format!(
                "`max_radius` must be strictly greater than `min_radius` (got max_radius = {max_radius}, min_radius = {min_radius})"
            )));
        }
        let repel = non_negative_finite("repel", raw.repel)?;
        let friction = finite("friction", raw.friction)?;
        if !(0.0..=1.0).contains(&friction) {
            return Err(invalid(format!(
                "`friction` must be in [0, 1] (per-tick damping, v *= 1-friction), got {friction}"
            )));
        }
        let initial_speed = non_negative_finite("initial_speed", raw.initial_speed)?;
        let force_scale = finite("force_scale", raw.force_scale)?;

        // 3b. Workers: the force step is chunked into this many accumulators,
        // so a runaway value is an OOM hazard (W × n × 2 × 4 bytes).
        if !(1..=64).contains(&raw.workers) {
            return Err(invalid(format!(
                "`workers` must be in 1..=64, got {}",
                raw.workers
            )));
        }
        let workers = raw.workers;

        // 4. At least one particle color; 5. no duplicates. Build the palette.
        if raw.particles.is_empty() {
            return Err(invalid(
                "no [[particles]] defined (at least one particle color is required)",
            ));
        }
        let mut palette = Vec::with_capacity(raw.particles.len());
        let mut initial_counts = Vec::with_capacity(raw.particles.len());
        let mut masses = Vec::with_capacity(raw.particles.len());
        let mut index_of: HashMap<Color, usize> = HashMap::with_capacity(raw.particles.len());
        for (i, p) in raw.particles.iter().enumerate() {
            if index_of.contains_key(&p.color) {
                return Err(invalid(format!(
                    "duplicate particle color {} defined more than once",
                    p.color.to_hex()
                )));
            }
            index_of.insert(p.color, palette.len());
            palette.push(p.color);
            initial_counts.push(p.count);
            // Mass must be positive and finite: `F/m` with `m == 0` blows up,
            // a negative mass reverses inertia, and `NaN` poisons state. The
            // error names the color so a generated/hand-written config is
            // debuggable (mirrors `particle_radius`'s validation).
            let mass = positive_finite(
                &format!("particles[{i}].mass ({})", p.color.to_hex()),
                p.mass,
            )?;
            masses.push(mass);
        }

        // 12. Palette size: the recording format stores color indices as u16,
        // so more than 65536 colors cannot be recorded. Checked here —
        // before the attraction matrix below, which is palette.len()² — so an
        // oversized palette errors out cheaply instead of allocating gigabytes.
        if palette.len() > u16::MAX as usize + 1 {
            return Err(invalid(format!(
                "too many particle colors ({}); at most 65536 are supported (color indices are u16 in the recording format)",
                palette.len()
            )));
        }

        // Look up a color index, erroring with a message that names the color.
        let index_of_color = |c: Color| -> Result<usize, ConfigError> {
            index_of.get(&c).copied().ok_or_else(|| {
                invalid(format!(
                    "color {} is not defined in [[particles]]",
                    c.to_hex()
                ))
            })
        };

        // 6, 7, 8. Attraction matrix; first rule wins per unordered pair.
        let n = palette.len();
        let mut attraction = vec![vec![0.0f32; n]; n];
        let mut seen_pairs: HashSet<(usize, usize)> = HashSet::new();
        for rule in &raw.particles_attraction {
            let a = index_of_color(rule.particle_a)?;
            let b = index_of_color(rule.particle_b)?;
            if !rule.attraction.is_finite() || !(-1.0..=1.0).contains(&rule.attraction) {
                return Err(invalid(format!(
                    "attraction for {} <-> {} must be in [-1, 1], got {}",
                    rule.particle_a.to_hex(),
                    rule.particle_b.to_hex(),
                    rule.attraction
                )));
            }
            let pair = if a <= b { (a, b) } else { (b, a) };
            if seen_pairs.insert(pair) {
                attraction[a][b] = rule.attraction;
                attraction[b][a] = rule.attraction;
            }
        }

        // 7, 9. Sources.
        let mut sources = Vec::with_capacity(raw.sources.len());
        for (i, s) in raw.sources.iter().enumerate() {
            let color_index = index_of_color(s.particle)?;
            if !s.rate.is_finite() || s.rate < 0.0 {
                return Err(invalid(format!(
                    "sources[{i}] ({}): rate must be a finite number >= 0, got {}",
                    s.particle.to_hex(),
                    s.rate
                )));
            }
            if !s.x.is_finite() || !s.y.is_finite() {
                return Err(invalid(format!(
                    "sources[{i}] ({}): position (x, y) must be finite numbers",
                    s.particle.to_hex()
                )));
            }
            let vx = finite(&format!("sources[{i}].vx"), s.vx)?;
            let vy = finite(&format!("sources[{i}].vy"), s.vy)?;
            let spawn_radius = non_negative_finite(
                &format!("sources[{i}] ({}): spawn_radius", s.particle.to_hex()),
                s.spawn_radius,
            )?;
            sources.push(Source {
                color_index,
                x: s.x,
                y: s.y,
                rate: s.rate,
                vx,
                vy,
                spawn_radius,
            });
        }

        // 7, 10. Transformations.
        let mut transformations = Vec::with_capacity(raw.particles_transformations.len());
        for (i, t) in raw.particles_transformations.iter().enumerate() {
            if t.ingredients.is_empty() {
                return Err(invalid(format!(
                    "transformations[{i}]: must have at least one ingredient"
                )));
            }
            let mut ingredients = Vec::with_capacity(t.ingredients.len());
            for (j, ing) in t.ingredients.iter().enumerate() {
                let color_index = index_of_color(ing.particle)?;
                if ing.quantity < 1 {
                    return Err(invalid(format!(
                        "transformations[{i}] ingredient {j} ({}): quantity must be >= 1, got {}",
                        ing.particle.to_hex(),
                        ing.quantity
                    )));
                }
                ingredients.push(Ingredient {
                    color_index,
                    quantity: ing.quantity,
                });
            }
            // Products may be **empty** ("death": consume the ingredients and
            // spawn nothing — the mass sink); the per-entry quantity check
            // below still applies to whatever products *do* exist.
            let mut products = Vec::with_capacity(t.products.len());
            for (j, prod) in t.products.iter().enumerate() {
                let color_index = index_of_color(prod.particle)?;
                if prod.quantity < 1 {
                    return Err(invalid(format!(
                        "transformations[{i}] product {j} ({}): quantity must be >= 1, got {}",
                        prod.particle.to_hex(),
                        prod.quantity
                    )));
                }
                products.push(Ingredient {
                    color_index,
                    quantity: prod.quantity,
                });
            }
            let release_speed = non_negative_finite(
                &format!("transformations[{i}].release_speed"),
                t.release_speed,
            )?;
            let blast_radius = non_negative_finite(
                &format!("transformations[{i}].blast_radius"),
                t.blast_radius,
            )?;
            let radius = match t.radius {
                Some(r) => non_negative_finite(&format!("transformations[{i}].radius"), r)?,
                // Reaction distance defaults to the rest distance: ingredients
                // adjacent in the life-like lattice (≈ min_radius apart) react,
                // rather than requiring hard-core overlap.
                None => min_radius,
            };
            transformations.push(Transformation {
                ingredients,
                products,
                release_speed,
                blast_radius,
                radius,
            });
        }

        Ok(Config {
            x_size,
            y_size,
            dt,
            particle_radius,
            min_radius,
            max_radius,
            repel,
            friction,
            initial_speed,
            force_scale,
            workers,
            // `spawn_grace` is a u32, so no validation is needed: it cannot be
            // negative, `0` is legal ("no grace" — react in the birth tick),
            // and `1` is the default (the classic 1-tick grace, bit-identical
            // to the shipped tick-start snapshot).
            spawn_grace: raw.spawn_grace,
            palette,
            initial_counts,
            masses,
            sources,
            attraction,
            transformations,
        })
    }
}

impl fmt::Display for Config {
    /// Human-readable summary of a resolved config.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "grid:            {} x {}", self.x_size, self.y_size)?;
        writeln!(f, "dt:              {}", self.dt)?;
        writeln!(f, "particle radius: {}", self.particle_radius)?;
        writeln!(f, "min radius:      {}", self.min_radius)?;
        writeln!(f, "max radius:      {}", self.max_radius)?;
        writeln!(f, "repel:           {}", self.repel)?;
        writeln!(f, "friction:        {}", self.friction)?;
        writeln!(f, "initial speed:   {}", self.initial_speed)?;
        writeln!(f, "force scale:     {}", self.force_scale)?;
        writeln!(f, "workers:         {}", self.workers)?;
        if self.spawn_grace != 1 {
            writeln!(f, "spawn grace:     {}", self.spawn_grace)?;
        }

        writeln!(f, "palette:")?;
        for (i, &color) in self.palette.iter().enumerate() {
            write!(
                f,
                "  [{}] {} x{}",
                i,
                color.to_hex(),
                self.initial_counts[i]
            )?;
            if self.masses[i] != 1.0 {
                write!(f, " mass {}", self.masses[i])?;
            }
            writeln!(f)?;
        }

        if !self.sources.is_empty() {
            writeln!(f, "sources:")?;
            for s in &self.sources {
                write!(
                    f,
                    "  {} @ ({}, {}) rate {}",
                    self.palette[s.color_index].to_hex(),
                    s.x,
                    s.y,
                    s.rate
                )?;
                if s.vx != 0.0 || s.vy != 0.0 {
                    write!(f, " v ({}, {})", s.vx, s.vy)?;
                }
                if s.spawn_radius != 0.0 {
                    write!(f, " spawn_radius {}", s.spawn_radius)?;
                }
                writeln!(f)?;
            }
        }

        let mut any_attraction = false;
        for a in 0..self.palette.len() {
            for b in a..self.palette.len() {
                let v = self.attraction[a][b];
                if v != 0.0 {
                    if !any_attraction {
                        writeln!(f, "attraction:")?;
                        any_attraction = true;
                    }
                    writeln!(
                        f,
                        "  {} <-> {}: {}",
                        self.palette[a].to_hex(),
                        self.palette[b].to_hex(),
                        v
                    )?;
                }
            }
        }

        if !self.transformations.is_empty() {
            writeln!(f, "transformations:")?;
            for t in &self.transformations {
                write!(f, "  ")?;
                for (i, ing) in t.ingredients.iter().enumerate() {
                    if i > 0 {
                        write!(f, " + ")?;
                    }
                    write!(
                        f,
                        "{} x{}",
                        self.palette[ing.color_index].to_hex(),
                        ing.quantity
                    )?;
                }
                write!(f, " -> ")?;
                if t.products.is_empty() {
                    // Death rule: nothing is spawned (no dangling arrow).
                    write!(f, "∅")?;
                } else {
                    for (i, prod) in t.products.iter().enumerate() {
                        if i > 0 {
                            write!(f, " + ")?;
                        }
                        write!(
                            f,
                            "{} x{}",
                            self.palette[prod.color_index].to_hex(),
                            prod.quantity
                        )?;
                    }
                }
                if t.release_speed > 0.0 {
                    write!(f, " [release_speed {}]", t.release_speed)?;
                }
                if t.blast_radius > 0.0 {
                    write!(f, " [blast_radius {}]", t.blast_radius)?;
                }
                if t.radius != self.min_radius {
                    write!(f, " [radius {}]", t.radius)?;
                }
                writeln!(f)?;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn invalid(msg: impl Into<String>) -> ConfigError {
    ConfigError::Invalid(msg.into())
}

fn required_positive_u32(key: &str, v: Option<u64>) -> Result<u32, ConfigError> {
    let v = v.ok_or_else(|| invalid(format!("missing required key `{key}`")))?;
    if v == 0 {
        return Err(invalid(format!(
            "`{key}` must be a positive integer, got {v}"
        )));
    }
    u32::try_from(v).map_err(|_| invalid(format!("`{key}` is too large (must fit in u32)")))
}

fn positive_finite(key: &str, v: f32) -> Result<f32, ConfigError> {
    if !v.is_finite() || v <= 0.0 {
        return Err(invalid(format!(
            "`{key}` must be a finite number > 0, got {v}"
        )));
    }
    Ok(v)
}

fn non_negative_finite(key: &str, v: f32) -> Result<f32, ConfigError> {
    if !v.is_finite() || v < 0.0 {
        return Err(invalid(format!(
            "`{key}` must be a finite number >= 0, got {v}"
        )));
    }
    Ok(v)
}

fn finite(key: &str, v: f32) -> Result<f32, ConfigError> {
    if !v.is_finite() {
        return Err(invalid(format!("`{key}` must be a finite number, got {v}")));
    }
    Ok(v)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn example_config_resolves() {
        let cfg = Config::from_toml(include_str!("../example.toml"))
            .expect("example.toml should parse and validate");

        assert_eq!(cfg.x_size, 6144);
        assert_eq!(cfg.y_size, 6144);
        assert_eq!(cfg.dt, 0.1);
        assert_eq!(cfg.particle_radius, 2.0);
        assert_eq!(cfg.min_radius, 20.0);
        assert_eq!(cfg.max_radius, 80.0);
        assert_eq!(cfg.repel, 1.0);
        assert_eq!(cfg.friction, 0.5);
        assert_eq!(cfg.initial_speed, 10.0);
        assert_eq!(cfg.force_scale, 1.0);

        assert_eq!(cfg.workers, 8); // example.toml omits workers -> default

        let blue = Color::parse("#1908ab").unwrap();
        let light = Color::parse("#458ee7").unwrap();
        let green = Color::parse("#b0fb65").unwrap();
        assert_eq!(cfg.palette, vec![blue, light, green]);
        assert_eq!(cfg.initial_counts, vec![1000, 1000, 1000]);

        assert_eq!(cfg.sources.len(), 1);
        let s = &cfg.sources[0];
        assert_eq!(s.color_index, cfg.color_index(green).unwrap());
        assert_eq!(s.x, 3072.0);
        assert_eq!(s.y, 1536.0);
        assert_eq!(s.rate, 2.0);

        let bi = cfg.color_index(blue).unwrap();
        let li = cfg.color_index(light).unwrap();
        let gi = cfg.color_index(green).unwrap();
        assert_eq!(cfg.attraction[bi][gi], 0.98);
        assert_eq!(cfg.attraction[gi][bi], 0.98);
        assert_eq!(cfg.attraction[bi][li], -0.5);
        assert_eq!(cfg.attraction[li][bi], -0.5);
        assert_eq!(cfg.attraction[li][gi], 0.0);
        assert_eq!(cfg.attraction[bi][bi], 0.0);

        assert_eq!(cfg.transformations.len(), 1);
        let t = &cfg.transformations[0];
        assert_eq!(t.products.len(), 1);
        assert_eq!(t.products[0].color_index, gi);
        assert_eq!(t.products[0].quantity, 1);
        assert_eq!(t.release_speed, 0.0); // omitted -> default
        assert_eq!(t.blast_radius, 0.0); // omitted -> default
        assert_eq!(t.ingredients.len(), 2);
        assert_eq!(t.ingredients[0].color_index, bi);
        assert_eq!(t.ingredients[0].quantity, 1);
        assert_eq!(t.ingredients[1].color_index, li);
        assert_eq!(t.ingredients[1].quantity, 2);
    }

    #[test]
    fn minimal_config_applies_defaults() {
        let toml = r##"
x_size = 100
y_size = 200

[[particles]]
color = "#ff0000"
"##;
        let cfg = Config::from_toml(toml).unwrap();
        assert_eq!(cfg.x_size, 100);
        assert_eq!(cfg.y_size, 200);
        assert_eq!(cfg.dt, 0.1);
        assert_eq!(cfg.particle_radius, 2.0);
        assert_eq!(cfg.min_radius, 20.0);
        assert_eq!(cfg.max_radius, 80.0);
        assert_eq!(cfg.repel, 1.0);
        assert_eq!(cfg.friction, 0.0); // default: no damping (momentum is conserved)
        assert_eq!(cfg.initial_speed, 10.0);
        assert_eq!(cfg.force_scale, 1.0);
        assert_eq!(cfg.workers, 8); // missing key -> default
        assert_eq!(cfg.palette, vec![Color::parse("#ff0000").unwrap()]);
        assert_eq!(cfg.initial_counts, vec![0]);
        assert_eq!(cfg.masses, vec![1.0]); // mass omitted -> default 1.0
        assert!(cfg.sources.is_empty());
        assert!(cfg.transformations.is_empty());
        assert_eq!(cfg.attraction, vec![vec![0.0]]);
    }

    #[test]
    fn color_parse_roundtrip_and_case_insensitivity() {
        let c = Color::parse("#aBcDeF").unwrap();
        assert_eq!(c.to_hex(), "#abcdef");
        assert_eq!(Color::parse(c.to_hex().as_str()).unwrap(), c);
    }

    #[test]
    fn bad_hex_is_rejected() {
        for bad in [
            "#zzzzzz",
            "ff0000",
            "#ff00",
            "#ff000",
            "#ff0000ff",
            "#ff000g",
            "ff0000#",
        ] {
            let toml = format!("x_size = 10\ny_size = 10\n\n[[particles]]\ncolor = \"{bad}\"\n");
            assert!(
                Config::from_toml(&toml).is_err(),
                "should reject color {bad:?}"
            );
        }
    }

    #[test]
    fn attraction_out_of_range_is_rejected() {
        for val in ["1.5", "-1.5", "2.0"] {
            let toml = format!(
                r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles]]
color = "#00ff00"

[[particles-attraction]]
particle_a = "#ff0000"
particle_b = "#00ff00"
attraction = {val}
"##
            );
            let err = Config::from_toml(&toml).unwrap_err();
            assert!(
                matches!(err, ConfigError::Invalid(_)),
                "expected Invalid for attraction {val}, got {err:?}"
            );
        }
    }

    #[test]
    fn undefined_color_references_are_rejected() {
        // Source referencing an undefined color.
        let source = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[sources]]
particle = "#00ff00"
x = 5.0
y = 5.0
rate = 1.0
"##;
        let err = Config::from_toml(source).unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
        assert!(
            err.to_string().contains("#00ff00"),
            "error should name the color: {err}"
        );

        // Attraction referencing an undefined color.
        let attraction = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles-attraction]]
particle_a = "#ff0000"
particle_b = "#00ff00"
attraction = 0.5
"##;
        let err = Config::from_toml(attraction).unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
        assert!(
            err.to_string().contains("#00ff00"),
            "error should name the color: {err}"
        );

        // Transformation product referencing an undefined color.
        let transform = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles-transformations]]
products = [{ particle = "#00ff00", quantity = 1 }]
ingredients = [{ particle = "#ff0000", quantity = 1 }]
"##;
        let err = Config::from_toml(transform).unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
        assert!(
            err.to_string().contains("#00ff00"),
            "error should name the color: {err}"
        );

        // Ingredient referencing an undefined color.
        let ingredient = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles-transformations]]
products = [{ particle = "#ff0000", quantity = 1 }]
ingredients = [{ particle = "#00ff00", quantity = 1 }]
"##;
        let err = Config::from_toml(ingredient).unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
        assert!(
            err.to_string().contains("#00ff00"),
            "error should name the color: {err}"
        );
    }

    #[test]
    fn unknown_top_level_key_is_rejected() {
        let toml = r##"
x_size = 10
y_size = 10
bogus = 1

[[particles]]
color = "#ff0000"
"##;
        let err = Config::from_toml(toml).unwrap_err();
        assert!(
            matches!(err, ConfigError::Parse(_)),
            "expected a parse error, got {err:?}"
        );
    }

    #[test]
    fn duplicate_particle_color_is_rejected() {
        let toml = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles]]
color = "#FF0000"
"##;
        let err = Config::from_toml(toml).unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
        assert!(err.to_string().contains("#ff0000"));
    }

    #[test]
    fn reversed_attraction_pair_first_wins() {
        let toml = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles]]
color = "#00ff00"

[[particles-attraction]]
particle_a = "#ff0000"
particle_b = "#00ff00"
attraction = 0.9

[[particles-attraction]]
particle_a = "#00ff00"
particle_b = "#ff0000"
attraction = -0.5
"##;
        let cfg = Config::from_toml(toml).unwrap();
        let a = cfg.color_index(Color::parse("#ff0000").unwrap()).unwrap();
        let b = cfg.color_index(Color::parse("#00ff00").unwrap()).unwrap();
        assert_eq!(cfg.attraction[a][b], 0.9);
        assert_eq!(cfg.attraction[b][a], 0.9);
    }

    #[test]
    fn transformation_with_zero_quantity_is_rejected() {
        // Zero-quantity ingredient and zero-quantity product are both rejected.
        let toml = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles-transformations]]
products = [{ particle = "#ff0000", quantity = 1 }]
ingredients = [{ particle = "#ff0000", quantity = 0 }]
"##;
        let err = Config::from_toml(toml).unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));

        let toml = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles-transformations]]
products = [{ particle = "#ff0000", quantity = 0 }]
ingredients = [{ particle = "#ff0000", quantity = 1 }]
"##;
        let err = Config::from_toml(toml).unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
        assert!(err.to_string().contains("product"));
    }

    #[test]
    fn missing_required_keys_are_rejected() {
        let missing_size = "[[particles]]\ncolor = \"#ff0000\"\n";
        let err = Config::from_toml(missing_size).unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
        assert!(err.to_string().contains("x_size"));

        let zero_size = "x_size = 0\ny_size = 10\n\n[[particles]]\ncolor = \"#ff0000\"\n";
        let err = Config::from_toml(zero_size).unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
    }

    #[test]
    fn no_particles_is_rejected() {
        let err = Config::from_toml("x_size = 10\ny_size = 10\n").unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
    }

    #[test]
    fn negative_source_rate_is_rejected() {
        let toml = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[sources]]
particle = "#ff0000"
x = 5.0
y = 5.0
rate = -1.0
"##;
        let err = Config::from_toml(toml).unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
    }

    #[test]
    fn self_pair_attraction_is_stored() {
        let toml = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles-attraction]]
particle_a = "#ff0000"
particle_b = "#ff0000"
attraction = 0.7
"##;
        let cfg = Config::from_toml(toml).unwrap();
        let a = cfg.color_index(Color::parse("#ff0000").unwrap()).unwrap();
        assert_eq!(cfg.attraction[a][a], 0.7);
    }

    #[test]
    fn zero_attraction_first_wins() {
        let toml = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles]]
color = "#00ff00"

[[particles-attraction]]
particle_a = "#ff0000"
particle_b = "#00ff00"
attraction = 0.0

[[particles-attraction]]
particle_a = "#00ff00"
particle_b = "#ff0000"
attraction = 0.9
"##;
        let cfg = Config::from_toml(toml).unwrap();
        let a = cfg.color_index(Color::parse("#ff0000").unwrap()).unwrap();
        let b = cfg.color_index(Color::parse("#00ff00").unwrap()).unwrap();
        // The first rule (0.0) wins even though the matrix value is zero.
        assert_eq!(cfg.attraction[a][b], 0.0);
        assert_eq!(cfg.attraction[b][a], 0.0);
    }

    #[test]
    fn exact_duplicate_attraction_pair_first_wins() {
        let toml = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles]]
color = "#00ff00"

[[particles-attraction]]
particle_a = "#ff0000"
particle_b = "#00ff00"
attraction = 0.9

[[particles-attraction]]
particle_a = "#ff0000"
particle_b = "#00ff00"
attraction = -0.5
"##;
        let cfg = Config::from_toml(toml).unwrap();
        let a = cfg.color_index(Color::parse("#ff0000").unwrap()).unwrap();
        let b = cfg.color_index(Color::parse("#00ff00").unwrap()).unwrap();
        assert_eq!(cfg.attraction[a][b], 0.9);
    }

    #[test]
    fn attraction_boundary_values_accepted() {
        for val in ["1.0", "-1.0", "0.0"] {
            let toml = format!(
                r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles]]
color = "#00ff00"

[[particles-attraction]]
particle_a = "#ff0000"
particle_b = "#00ff00"
attraction = {val}
"##
            );
            let cfg = Config::from_toml(&toml).unwrap();
            let a = cfg.color_index(Color::parse("#ff0000").unwrap()).unwrap();
            let b = cfg.color_index(Color::parse("#00ff00").unwrap()).unwrap();
            assert_eq!(cfg.attraction[a][b], val.parse::<f32>().unwrap());
        }
    }

    #[test]
    fn oversized_grid_is_rejected() {
        let toml = "x_size = 4294967296\ny_size = 10\n\n[[particles]]\ncolor = \"#ff0000\"\n";
        let err = Config::from_toml(toml).unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
        assert!(err.to_string().contains("too large"));
    }

    #[test]
    fn workers_defaults_to_8() {
        // Missing key -> 8; explicit value -> used as-is.
        let toml = "x_size = 10\ny_size = 10\n\n[[particles]]\ncolor = \"#ff0000\"\n";
        assert_eq!(Config::from_toml(toml).unwrap().workers, 8);

        let toml = "x_size = 10\ny_size = 10\nworkers = 2\n\n[[particles]]\ncolor = \"#ff0000\"\n";
        assert_eq!(Config::from_toml(toml).unwrap().workers, 2);
    }

    #[test]
    fn spawn_grace_defaults_to_one() {
        // Missing key -> 1 (the classic 1-tick grace, bit-identical to the
        // shipped tick-start snapshot grace).
        let toml = "x_size = 10\ny_size = 10\n\n[[particles]]\ncolor = \"#ff0000\"\n";
        assert_eq!(Config::from_toml(toml).unwrap().spawn_grace, 1);
    }

    #[test]
    fn spawn_grace_explicit_and_zero_legal() {
        // Explicit 8 -> 8; 0 -> 0 (legal: "no grace" — react in the birth
        // tick). Display shows `spawn grace` only when != 1.
        let toml =
            "x_size = 10\ny_size = 10\nspawn_grace = 8\n\n[[particles]]\ncolor = \"#ff0000\"\n";
        let cfg = Config::from_toml(toml).unwrap();
        assert_eq!(cfg.spawn_grace, 8);
        assert!(cfg.to_string().contains("spawn grace:     8"), "{}", cfg);

        let toml =
            "x_size = 10\ny_size = 10\nspawn_grace = 0\n\n[[particles]]\ncolor = \"#ff0000\"\n";
        let cfg = Config::from_toml(toml).unwrap();
        assert_eq!(cfg.spawn_grace, 0);
        assert!(cfg.to_string().contains("spawn grace:     0"), "{}", cfg);

        // The default (1) is omitted from the summary.
        let toml = "x_size = 10\ny_size = 10\n\n[[particles]]\ncolor = \"#ff0000\"\n";
        let cfg = Config::from_toml(toml).unwrap();
        assert!(!cfg.to_string().contains("spawn grace"), "{}", cfg);
    }

    #[test]
    fn workers_out_of_range_is_rejected() {
        // Out-of-range values are rejected by validation (ConfigError::Invalid).
        for val in ["0", "65", "1000"] {
            let toml = format!(
                "x_size = 10\ny_size = 10\nworkers = {val}\n\n[[particles]]\ncolor = \"#ff0000\"\n"
            );
            let err = Config::from_toml(&toml).unwrap_err();
            assert!(
                matches!(err, ConfigError::Invalid(_)),
                "expected Invalid for workers {val}, got {err:?}"
            );
            assert!(
                err.to_string().contains("workers"),
                "error should name the field: {err}"
            );
        }
        // A negative value is caught even earlier, by the u32 schema.
        let toml = "x_size = 10\ny_size = 10\nworkers = -1\n\n[[particles]]\ncolor = \"#ff0000\"\n";
        assert!(Config::from_toml(toml).is_err());
        // Boundaries are accepted.
        for val in ["1", "64"] {
            let toml = format!(
                "x_size = 10\ny_size = 10\nworkers = {val}\n\n[[particles]]\ncolor = \"#ff0000\"\n"
            );
            assert_eq!(
                Config::from_toml(&toml).unwrap().workers,
                val.parse().unwrap()
            );
        }
    }

    #[test]
    fn radius_repel_friction_defaults_and_explicit_values() {
        let base = "x_size = 10\ny_size = 10\n\n[[particles]]\ncolor = \"#ff0000\"\n";
        let cfg = Config::from_toml(base).unwrap();
        assert_eq!(cfg.min_radius, 20.0);
        assert_eq!(cfg.max_radius, 80.0);
        assert_eq!(cfg.repel, 1.0);
        assert_eq!(cfg.friction, 0.0); // default flipped to 0.0 (was 0.5)
        assert_eq!(cfg.initial_speed, 10.0);

        let toml = "x_size = 10\ny_size = 10\nmin_radius = 5.0\nmax_radius = 30.0\nrepel = 0.0\nfriction = 1.0\ninitial_speed = 2.5\n\n[[particles]]\ncolor = \"#ff0000\"\n";
        let cfg = Config::from_toml(toml).unwrap();
        assert_eq!(cfg.min_radius, 5.0);
        assert_eq!(cfg.max_radius, 30.0);
        assert_eq!(cfg.repel, 0.0);
        assert_eq!(cfg.friction, 1.0);
        assert_eq!(cfg.initial_speed, 2.5);
    }

    #[test]
    fn negative_initial_speed_is_rejected() {
        let toml = "x_size = 10\ny_size = 10\ninitial_speed = -1.0\n\n[[particles]]\ncolor = \"#ff0000\"\n";
        let err = Config::from_toml(toml).unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
        assert!(err.to_string().contains("initial_speed"));
        // Zero disables the feature (all particles at rest) and is legal.
        let toml0 =
            "x_size = 10\ny_size = 10\ninitial_speed = 0.0\n\n[[particles]]\ncolor = \"#ff0000\"\n";
        assert_eq!(Config::from_toml(toml0).unwrap().initial_speed, 0.0);
    }

    #[test]
    fn max_radius_not_greater_than_min_radius_is_rejected() {
        for (min, max) in [("20.0", "20.0"), ("20.0", "10.0"), ("20.0", "19.9999")] {
            let toml = format!(
                "x_size = 10\ny_size = 10\nmin_radius = {min}\nmax_radius = {max}\n\n[[particles]]\ncolor = \"#ff0000\"\n"
            );
            let err = Config::from_toml(&toml).unwrap_err();
            assert!(
                matches!(err, ConfigError::Invalid(_)),
                "expected Invalid for min {min} max {max}, got {err:?}"
            );
            assert!(
                err.to_string().contains("max_radius") && err.to_string().contains("min_radius"),
                "error should name both keys: {err}"
            );
        }
        // Strictly greater is accepted.
        let toml = "x_size = 10\ny_size = 10\nmin_radius = 20.0\nmax_radius = 20.5\n\n[[particles]]\ncolor = \"#ff0000\"\n";
        assert!(Config::from_toml(toml).is_ok());
    }

    #[test]
    fn negative_repel_is_rejected() {
        let toml = "x_size = 10\ny_size = 10\nrepel = -0.1\n\n[[particles]]\ncolor = \"#ff0000\"\n";
        let err = Config::from_toml(toml).unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
        assert!(err.to_string().contains("repel"));
    }

    #[test]
    fn friction_out_of_range_is_rejected() {
        for val in ["-0.1", "1.1", "2.0"] {
            let toml = format!(
                "x_size = 10\ny_size = 10\nfriction = {val}\n\n[[particles]]\ncolor = \"#ff0000\"\n"
            );
            let err = Config::from_toml(&toml).unwrap_err();
            assert!(
                matches!(err, ConfigError::Invalid(_)),
                "expected Invalid for friction {val}, got {err:?}"
            );
            assert!(err.to_string().contains("friction"), "error: {err}");
        }
        // Boundaries are accepted (0 = no damping, 1 = full stop every tick).
        for val in ["0.0", "1.0"] {
            let toml = format!(
                "x_size = 10\ny_size = 10\nfriction = {val}\n\n[[particles]]\ncolor = \"#ff0000\"\n"
            );
            assert!(Config::from_toml(&toml).is_ok(), "friction {val}");
        }
    }

    #[test]
    fn non_finite_values_rejected_via_direct_construction() {
        // The `toml` crate rejects non-finite literals at parse time, so the
        // finiteness checks are only exercisable by building RawConfig
        // directly (resolve is private, but tests live in the same module).
        let color = Color::parse("#ff0000").unwrap();
        let base = RawConfig {
            x_size: Some(10),
            y_size: Some(10),
            dt: 0.1,
            particle_radius: 2.0,
            min_radius: 20.0,
            max_radius: 80.0,
            repel: 1.0,
            friction: 0.5,
            initial_speed: 10.0,
            force_scale: 1.0,
            workers: 8,
            spawn_grace: 1,
            particles: vec![RawParticle {
                color,
                count: 1,
                mass: 1.0,
            }],
            sources: vec![],
            particles_attraction: vec![],
            particles_transformations: vec![],
        };

        let err = Config::resolve(RawConfig {
            dt: f32::NAN,
            ..base.clone()
        })
        .unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
        assert!(err.to_string().contains("dt"));

        let err = Config::resolve(RawConfig {
            sources: vec![RawSource {
                particle: color,
                x: f32::NAN,
                y: 0.0,
                rate: 1.0,
                vx: 0.0,
                vy: 0.0,
                spawn_radius: 0.0,
            }],
            ..base.clone()
        })
        .unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
        assert!(err.to_string().contains("position"));

        let err = Config::resolve(RawConfig {
            sources: vec![RawSource {
                particle: color,
                x: 0.0,
                y: 0.0,
                rate: f32::INFINITY,
                vx: 0.0,
                vy: 0.0,
                spawn_radius: 0.0,
            }],
            ..base.clone()
        })
        .unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
        assert!(err.to_string().contains("rate"));

        // Non-finite source velocity is rejected too (vx/vy must be finite).
        for key in ["vx", "vy"] {
            let mut s = RawSource {
                particle: color,
                x: 0.0,
                y: 0.0,
                rate: 1.0,
                vx: 0.0,
                vy: 0.0,
                spawn_radius: 0.0,
            };
            if key == "vx" {
                s.vx = f32::NAN;
            } else {
                s.vy = f32::INFINITY;
            }
            let err = Config::resolve(RawConfig {
                sources: vec![s],
                ..base.clone()
            })
            .unwrap_err();
            assert!(matches!(err, ConfigError::Invalid(_)));
            assert!(err.to_string().contains(key), "error: {err}");
        }
    }

    #[test]
    fn huge_transformation_quantity_is_accepted() {
        let toml = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles-transformations]]
products = [{ particle = "#ff0000", quantity = 1 }]
ingredients = [{ particle = "#ff0000", quantity = 4294967295 }]
"##;
        let cfg = Config::from_toml(toml).unwrap();
        assert_eq!(cfg.transformations[0].ingredients[0].quantity, u32::MAX);
    }

    #[test]
    fn transformation_new_format_parses() {
        // Multi-product rule with release_speed and blast_radius.
        let toml = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles]]
color = "#00ff00"

[[particles]]
color = "#0000ff"

[[particles-transformations]]
ingredients = [
  { particle = "#ff0000", quantity = 2 },
  { particle = "#00ff00", quantity = 1 },
]
products = [
  { particle = "#0000ff", quantity = 2 },
]
release_speed = 4.0
blast_radius = 60.0
"##;
        let cfg = Config::from_toml(toml).unwrap();
        let t = &cfg.transformations[0];
        let ri = cfg.color_index(Color::parse("#ff0000").unwrap()).unwrap();
        let gi = cfg.color_index(Color::parse("#00ff00").unwrap()).unwrap();
        let bi = cfg.color_index(Color::parse("#0000ff").unwrap()).unwrap();
        assert_eq!(t.ingredients.len(), 2);
        assert_eq!(
            (t.ingredients[0].color_index, t.ingredients[0].quantity),
            (ri, 2)
        );
        assert_eq!(
            (t.ingredients[1].color_index, t.ingredients[1].quantity),
            (gi, 1)
        );
        assert_eq!(t.products.len(), 1);
        assert_eq!((t.products[0].color_index, t.products[0].quantity), (bi, 2));
        assert_eq!(t.release_speed, 4.0);
        assert_eq!(t.blast_radius, 60.0);
    }

    #[test]
    fn transformation_defaults_are_zero() {
        // release_speed / blast_radius omitted -> 0.0 (no recoil, no blast).
        let toml = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles-transformations]]
ingredients = [{ particle = "#ff0000", quantity = 1 }]
products = [{ particle = "#ff0000", quantity = 1 }]
"##;
        let cfg = Config::from_toml(toml).unwrap();
        assert_eq!(cfg.transformations[0].release_speed, 0.0);
        assert_eq!(cfg.transformations[0].blast_radius, 0.0);
    }

    #[test]
    fn transformation_radius_defaults_to_min_radius() {
        // `radius` omitted → the resolved `min_radius` (reaction distance =
        // rest distance), not the old hard-core touch distance.
        let toml = r##"
x_size = 10
y_size = 10
min_radius = 5.0
max_radius = 30.0

[[particles]]
color = "#ff0000"

[[particles-transformations]]
ingredients = [{ particle = "#ff0000", quantity = 1 }]
products = [{ particle = "#ff0000", quantity = 1 }]
"##;
        let cfg = Config::from_toml(toml).unwrap();
        assert_eq!(cfg.transformations[0].radius, 5.0);
    }

    #[test]
    fn transformation_explicit_radius_parses() {
        let toml = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles-transformations]]
ingredients = [{ particle = "#ff0000", quantity = 1 }]
products = [{ particle = "#ff0000", quantity = 1 }]
radius = 8.0
"##;
        let cfg = Config::from_toml(toml).unwrap();
        assert_eq!(cfg.transformations[0].radius, 8.0);
    }

    #[test]
    fn max_firings_key_is_rejected() {
        // The particle-centric transform removed `max_firings` entirely
        // (breaking TOML change, like the old `result`/`particles` keys):
        // `deny_unknown_fields` now rejects a config that still sets it.
        let toml = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles-transformations]]
ingredients = [{ particle = "#ff0000", quantity = 1 }]
products = [{ particle = "#ff0000", quantity = 1 }]
max_firings = 2
"##;
        let err = Config::from_toml(toml).unwrap_err();
        assert!(matches!(err, ConfigError::Parse(_)));
        assert!(
            err.to_string().contains("max_firings"),
            "error should name the key: {err}"
        );
    }

    #[test]
    fn display_shows_death_rule() {
        let toml = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles-transformations]]
ingredients = [{ particle = "#ff0000", quantity = 1 }]
products = [{ particle = "#ff0000", quantity = 1 }]

[[particles-transformations]]
ingredients = [{ particle = "#ff0000", quantity = 1 }]
products = []
"##;
        let cfg = Config::from_toml(toml).unwrap();
        let s = cfg.to_string();
        assert!(s.contains("#ff0000 x1 -> #ff0000 x1"), "{s}");
        assert!(s.contains("#ff0000 x1 -> ∅"), "{s}");
        // No `max_firings` suffix exists anymore.
        assert!(!s.contains("max_firings"), "{s}");
    }

    #[test]
    fn empty_ingredients_rejected_empty_products_means_death() {
        // Empty ingredients are still rejected (a rule with no reactants is a
        // no-op).
        let toml = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles-transformations]]
ingredients = []
products = [{ particle = "#ff0000", quantity = 1 }]
"##;
        let err = Config::from_toml(toml).unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
        assert!(err.to_string().contains("ingredient"));

        // Empty products now parse: the rule is a "death" rule — it consumes
        // its ingredients and spawns nothing (the mass sink).
        let toml = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles-transformations]]
ingredients = [{ particle = "#ff0000", quantity = 1 }]
products = []
"##;
        let cfg = Config::from_toml(toml).unwrap();
        let t = &cfg.transformations[0];
        assert!(t.products.is_empty());
        assert_eq!(t.ingredients.len(), 1);
    }

    #[test]
    fn transformation_negative_energy_values_are_rejected() {
        for (key, val) in [
            ("release_speed", -0.5),
            ("blast_radius", -1.0),
            ("radius", -1.0),
        ] {
            let toml = format!(
                r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles-transformations]]
ingredients = [{{ particle = "#ff0000", quantity = 1 }}]
products = [{{ particle = "#ff0000", quantity = 1 }}]
{key} = {val}
"##
            );
            let err = Config::from_toml(&toml).unwrap_err();
            assert!(
                matches!(err, ConfigError::Invalid(_)),
                "expected Invalid for {key} = {val}, got {err:?}"
            );
            assert!(
                err.to_string().contains(key),
                "error should name the key: {err}"
            );
        }
        // Boundary 0.0 is accepted for both.
        let toml = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles-transformations]]
ingredients = [{ particle = "#ff0000", quantity = 1 }]
products = [{ particle = "#ff0000", quantity = 1 }]
release_speed = 0.0
blast_radius = 0.0
"##;
        let cfg = Config::from_toml(toml).unwrap();
        assert_eq!(cfg.transformations[0].release_speed, 0.0);
        assert_eq!(cfg.transformations[0].blast_radius, 0.0);
    }

    #[test]
    fn old_transform_keys_are_rejected() {
        // The schema is breaking: `result`/`particles` no longer parse
        // (`deny_unknown_fields`), so every transform-using config must be
        // migrated to `ingredients`/`products`.
        let toml = r##"
x_size = 10
y_size = 10

[[particles]]
color = "#ff0000"

[[particles-transformations]]
result = "#ff0000"

[[particles-transformations.particles]]
particle = "#ff0000"
quantity = 1
"##;
        let err = Config::from_toml(toml).unwrap_err();
        assert!(
            matches!(err, ConfigError::Parse(_)),
            "expected a parse error for the old keys, got {err:?}"
        );
    }

    #[test]
    fn transformation_non_finite_energy_rejected_via_direct_construction() {
        // `toml` rejects non-finite literals at parse time, so the finiteness
        // checks are only exercisable by building RawConfig directly.
        let color = Color::parse("#ff0000").unwrap();
        let base = RawConfig {
            x_size: Some(10),
            y_size: Some(10),
            dt: 0.1,
            particle_radius: 2.0,
            min_radius: 20.0,
            max_radius: 80.0,
            repel: 1.0,
            friction: 0.5,
            initial_speed: 10.0,
            force_scale: 1.0,
            workers: 8,
            spawn_grace: 1,
            particles: vec![RawParticle {
                color,
                count: 1,
                mass: 1.0,
            }],
            sources: vec![],
            particles_attraction: vec![],
            particles_transformations: vec![RawTransformation {
                ingredients: vec![RawIngredient {
                    particle: color,
                    quantity: 1,
                }],
                products: vec![RawIngredient {
                    particle: color,
                    quantity: 1,
                }],
                release_speed: f32::NAN,
                blast_radius: 0.0,
                radius: None,
            }],
        };
        let err = Config::resolve(base.clone()).unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
        assert!(err.to_string().contains("release_speed"));

        let err = Config::resolve(RawConfig {
            particles_transformations: vec![RawTransformation {
                release_speed: 0.0,
                blast_radius: f32::INFINITY,
                ..base.particles_transformations[0].clone()
            }],
            ..base
        })
        .unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
        assert!(err.to_string().contains("blast_radius"));
    }

    #[test]
    fn color_u32_accessors_roundtrip() {
        let c = Color::parse("#abcdef").unwrap();
        assert_eq!(c.to_u32(), 0x00ab_cdef);
        assert_eq!(Color::from_u32(0x00ab_cdef).to_hex(), "#abcdef");
        // The top byte is masked off so the 0xRRGGBB invariant holds.
        assert_eq!(Color::from_u32(0xffab_cdef).to_u32(), 0x00ab_cdef);
    }

    #[test]
    fn palette_over_65536_is_rejected() {
        // One color past the u16 color-index limit of the recording format.
        let mut toml = String::from("x_size = 10\ny_size = 10\n");
        for i in 0..65_537u32 {
            toml.push_str(&format!("[[particles]]\ncolor = \"#{i:06x}\"\n"));
        }
        let err = Config::from_toml(&toml).unwrap_err();
        assert!(err.to_string().contains("65536"), "unexpected error: {err}");
    }

    #[test]
    fn raw_config_serializes_and_reparses() {
        // The generator relies on the raw schema round-tripping through
        // `toml::to_string` -> `Config::from_toml` unchanged.
        let a = Color::parse("#aBcDeF").unwrap();
        let b = Color::parse("#00ff00").unwrap();
        let raw = RawConfig {
            x_size: Some(600),
            y_size: Some(400),
            dt: 0.1,
            particle_radius: 2.0,
            min_radius: 20.0,
            max_radius: 80.0,
            repel: 1.0,
            friction: 0.5,
            initial_speed: 10.0,
            force_scale: 1.0,
            workers: 8,
            spawn_grace: 8,
            particles: vec![
                RawParticle {
                    color: a,
                    count: 500,
                    mass: 2.5,
                },
                RawParticle {
                    color: b,
                    count: 700,
                    mass: 1.0,
                },
            ],
            sources: vec![RawSource {
                particle: a,
                x: 100.0,
                y: 200.0,
                rate: 1.5,
                vx: -2.5,
                vy: 3.0,
                spawn_radius: 4.0,
            }],
            particles_attraction: vec![RawAttraction {
                particle_a: a,
                particle_b: b,
                attraction: 0.5,
            }],
            particles_transformations: vec![RawTransformation {
                ingredients: vec![RawIngredient {
                    particle: a,
                    quantity: 2,
                }],
                products: vec![RawIngredient {
                    particle: b,
                    quantity: 1,
                }],
                release_speed: 3.0,
                blast_radius: 40.0,
                radius: Some(12.0),
            }],
        };

        let text = toml::to_string(&raw).expect("raw config should serialize");
        // Color serializes as its lowercase "#rrggbb" hex string.
        assert!(text.contains("color = \"#abcdef\""), "{text}");
        assert!(text.contains("spawn_radius = 4.0"), "{text}");
        assert!(text.contains("spawn_grace = 8"), "{text}");

        let cfg = Config::from_toml(&text).expect("serialized config should re-parse");
        assert_eq!(cfg.palette.len(), 2);
        assert_eq!(cfg.palette[0], a);
        assert_eq!(cfg.palette[1], b);
        assert_eq!(cfg.masses, vec![2.5, 1.0]); // mass round-trips parallel to the palette
        assert_eq!(cfg.x_size, 600);
        assert_eq!(cfg.spawn_grace, 8); // round-trips through serialization
        assert_eq!(cfg.sources.len(), 1);
        assert_eq!(cfg.sources[0].vx, -2.5);
        assert_eq!(cfg.sources[0].vy, 3.0);
        assert_eq!(cfg.sources[0].spawn_radius, 4.0); // round-trips through serialization
        assert_eq!(cfg.attraction[0][1], 0.5);
        let t = &cfg.transformations[0];
        assert_eq!(t.ingredients[0].quantity, 2);
        assert_eq!(t.products[0].color_index, 1);
        assert_eq!(t.release_speed, 3.0);
        assert_eq!(t.blast_radius, 40.0);
        assert_eq!(t.radius, 12.0);
    }

    #[test]
    fn serialized_death_rule_and_none_radius_round_trip() {
        // Empty products serialize as `[]` (death), and `radius: None` is
        // omitted — both re-parse with the same semantics.
        let a = Color::parse("#ff0000").unwrap();
        let raw = RawConfig {
            x_size: Some(10),
            y_size: Some(10),
            dt: 0.1,
            particle_radius: 2.0,
            min_radius: 20.0,
            max_radius: 80.0,
            repel: 1.0,
            friction: 0.5,
            initial_speed: 10.0,
            force_scale: 1.0,
            workers: 8,
            spawn_grace: 1,
            particles: vec![RawParticle {
                color: a,
                count: 1,
                mass: 1.0,
            }],
            sources: vec![],
            particles_attraction: vec![],
            particles_transformations: vec![RawTransformation {
                ingredients: vec![RawIngredient {
                    particle: a,
                    quantity: 1,
                }],
                products: vec![],
                release_speed: 0.0,
                blast_radius: 0.0,
                radius: None,
            }],
        };
        let text = toml::to_string(&raw).expect("serialize");
        assert!(text.contains("products = []"), "{text}");
        // `radius: None` is omitted — the transformation table has no
        // standalone `radius =` key (min_radius etc. are separate keys).
        assert!(!text.lines().any(|l| l.starts_with("radius =")), "{text}");
        let cfg = Config::from_toml(&text).expect("re-parse");
        let t = &cfg.transformations[0];
        assert!(t.products.is_empty());
        // `radius` omitted -> the resolved min_radius, exactly as on disk.
        assert_eq!(t.radius, cfg.min_radius);
    }

    #[test]
    fn source_velocity_defaults_and_parses() {
        // Omitted -> 0.0 (stationary start; forces still move it).
        let toml = "x_size = 10\ny_size = 10\n\n\
                    [[particles]]\ncolor = \"#ff0000\"\n\n\
                    [[sources]]\nparticle = \"#ff0000\"\nx = 5.0\ny = 5.0\nrate = 1.0\n";
        let cfg = Config::from_toml(toml).unwrap();
        assert_eq!(cfg.sources[0].vx, 0.0);
        assert_eq!(cfg.sources[0].vy, 0.0);

        // Explicit velocity (any finite value, including negative).
        let toml = "x_size = 10\ny_size = 10\n\n\
                    [[particles]]\ncolor = \"#ff0000\"\n\n\
                    [[sources]]\nparticle = \"#ff0000\"\nx = 5.0\ny = 5.0\nrate = 1.0\nvx = -2.5\nvy = 3.25\n";
        let cfg = Config::from_toml(toml).unwrap();
        assert_eq!(cfg.sources[0].vx, -2.5);
        assert_eq!(cfg.sources[0].vy, 3.25);
    }

    #[test]
    fn spawn_radius_defaults_to_zero() {
        // Omitted -> 0.0 (exact-position spawn, no jitter, no Rng draw).
        let toml = "x_size = 10\ny_size = 10\n\n\
                    [[particles]]\ncolor = \"#ff0000\"\n\n\
                    [[sources]]\nparticle = \"#ff0000\"\nx = 5.0\ny = 5.0\nrate = 1.0\n";
        let cfg = Config::from_toml(toml).unwrap();
        assert_eq!(cfg.sources[0].spawn_radius, 0.0);

        // Explicit value.
        let toml = "x_size = 10\ny_size = 10\n\n\
                    [[particles]]\ncolor = \"#ff0000\"\n\n\
                    [[sources]]\nparticle = \"#ff0000\"\nx = 5.0\ny = 5.0\nrate = 1.0\nspawn_radius = 4.0\n";
        let cfg = Config::from_toml(toml).unwrap();
        assert_eq!(cfg.sources[0].spawn_radius, 4.0);
    }

    #[test]
    fn spawn_radius_rejects_negative_and_nonfinite() {
        // Negative values are rejected by validation with a message naming the
        // source/color.
        for val in ["-1", "-0.5"] {
            let toml = format!(
                "x_size = 10\ny_size = 10\n\n\
                 [[particles]]\ncolor = \"#ff0000\"\n\n\
                 [[sources]]\nparticle = \"#ff0000\"\nx = 5.0\ny = 5.0\nrate = 1.0\nspawn_radius = {val}\n"
            );
            let err = Config::from_toml(&toml).unwrap_err();
            assert!(
                matches!(err, ConfigError::Invalid(_)),
                "expected Invalid for spawn_radius {val}, got {err:?}"
            );
            assert!(
                err.to_string().contains("spawn_radius") && err.to_string().contains("#ff0000"),
                "error should name the field and color: {err}"
            );
        }

        // The `toml` crate rejects non-finite literals at parse time, so the
        // finiteness check is exercisable only via direct RawConfig construction.
        let color = Color::parse("#ff0000").unwrap();
        let base = RawConfig {
            x_size: Some(10),
            y_size: Some(10),
            dt: 0.1,
            particle_radius: 2.0,
            min_radius: 20.0,
            max_radius: 80.0,
            repel: 1.0,
            friction: 0.0,
            initial_speed: 10.0,
            force_scale: 1.0,
            workers: 8,
            spawn_grace: 1,
            particles: vec![RawParticle {
                color,
                count: 1,
                mass: 1.0,
            }],
            sources: vec![],
            particles_attraction: vec![],
            particles_transformations: vec![],
        };
        for bad in [f32::NAN, f32::INFINITY] {
            let err = Config::resolve(RawConfig {
                sources: vec![RawSource {
                    particle: color,
                    x: 0.0,
                    y: 0.0,
                    rate: 1.0,
                    vx: 0.0,
                    vy: 0.0,
                    spawn_radius: bad,
                }],
                ..base.clone()
            })
            .unwrap_err();
            assert!(matches!(err, ConfigError::Invalid(_)));
            assert!(err.to_string().contains("spawn_radius"), "error: {err}");
        }
    }

    #[test]
    fn mass_defaults_to_one_and_parses() {
        // Omitted -> 1.0 (unit mass: momentum == velocity, a = F — bit-identical
        // to the pre-mass behavior).
        let toml = "x_size = 10\ny_size = 10\n\n\
                    [[particles]]\ncolor = \"#ff0000\"\n\n\
                    [[particles]]\ncolor = \"#00ff00\"\n";
        let cfg = Config::from_toml(toml).unwrap();
        assert_eq!(cfg.masses, vec![1.0, 1.0]);

        // Explicit values, per color, parallel to the palette.
        let toml = "x_size = 10\ny_size = 10\n\n\
                    [[particles]]\ncolor = \"#ff0000\"\nmass = 2.5\n\n\
                    [[particles]]\ncolor = \"#00ff00\"\nmass = 0.25\n";
        let cfg = Config::from_toml(toml).unwrap();
        assert_eq!(cfg.masses, vec![2.5, 0.25]);
        assert_eq!(cfg.masses.len(), cfg.palette.len());
    }

    #[test]
    fn mass_must_be_positive_finite() {
        // Zero and negative masses are rejected by validation with a message
        // naming the color (a zero mass would make F/m blow up, a negative one
        // reverse inertia).
        for val in ["0", "-1.0", "-0.001"] {
            let toml = format!(
                "x_size = 10\ny_size = 10\n\n\
                 [[particles]]\ncolor = \"#ff0000\"\nmass = {val}\n"
            );
            let err = Config::from_toml(&toml).unwrap_err();
            assert!(
                matches!(err, ConfigError::Invalid(_)),
                "expected Invalid for mass {val}, got {err:?}"
            );
            assert!(
                err.to_string().contains("mass") && err.to_string().contains("#ff0000"),
                "error should name the field and color: {err}"
            );
        }

        // The `toml` crate rejects non-finite literals at parse time, so the
        // finiteness check is exercisable only via direct RawConfig construction.
        let color = Color::parse("#ff0000").unwrap();
        let base = RawConfig {
            x_size: Some(10),
            y_size: Some(10),
            dt: 0.1,
            particle_radius: 2.0,
            min_radius: 20.0,
            max_radius: 80.0,
            repel: 1.0,
            friction: 0.0,
            initial_speed: 10.0,
            force_scale: 1.0,
            workers: 8,
            spawn_grace: 1,
            particles: vec![RawParticle {
                color,
                count: 1,
                mass: f32::NAN,
            }],
            sources: vec![],
            particles_attraction: vec![],
            particles_transformations: vec![],
        };
        let err = Config::resolve(base).unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)));
        assert!(err.to_string().contains("mass"), "error: {err}");
    }

    #[test]
    fn display_shows_non_unit_mass() {
        // The palette line shows `mass` only when it differs from the default 1.0.
        let toml = "x_size = 10\ny_size = 10\n\n\
                    [[particles]]\ncolor = \"#ff0000\"\nmass = 3.0\n\n\
                    [[particles]]\ncolor = \"#00ff00\"\n";
        let cfg = Config::from_toml(toml).unwrap();
        let s = cfg.to_string();
        assert!(s.contains("#ff0000 x0 mass 3"), "{s}");
        assert!(!s.contains("#00ff00 x0 mass"), "{s}");
    }
}
