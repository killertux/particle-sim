# M1 — Config Loading & Validation

## Objective

Implement `src/config.rs`: parse and validate `config.toml` per `REQUIREMENTS.md` §2,
resolve colors to palette indices, and print a human-readable summary. This milestone is
the only consumer of `serde` + `toml`; the simulation (M2) will consume the validated
`Config` type produced here.

## Scope

In:
- TOML schema (top-level keys, `[[particles]]`, `[[sources]]`,
  `[[particles-attraction]]`, `[[particles-transformations]]`).
- Hex color parsing (`#rrggbb`, case-insensitive).
- Defaults for optional top-level keys.
- Semantic validation with clear error messages.
- Resolution into a ready-to-simulate `Config` (palette + indices).
- A summary printer.
- `example.toml` and unit tests.

Out:
- Any simulation logic (M2), recording (M3), rendering (M4).
- No new dependencies (all were added in M0).

## Dependencies

None to add. Use the crates already in `Cargo.toml`: `serde` (derive), `toml`.

## Target types (`src/config.rs`)

```rust
/// An RGB color as 0xRRGGBB.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Color(u32);

impl Color {
    /// Parse "#rrggbb" (6 hex digits, case-insensitive); else Err with a message.
    pub fn parse(s: &str) -> Result<Self, String>;
    pub fn to_hex(self) -> String; // "#rrggbb"
}

/// A validated, resolved configuration. `palette` index == color index used
/// everywhere else.
pub struct Config {
    pub x_size: u32,
    pub y_size: u32,
    pub dt: f32,
    pub particle_radius: f32,
    pub interaction_radius_max: f32,
    pub force_scale: f32,
    pub palette: Vec<Color>,
    pub initial_counts: Vec<u32>,             // parallel to palette
    pub sources: Vec<Source>,
    pub attraction: Vec<Vec<f32>>,            // [a][b]; missing pair == 0.0
    pub transformations: Vec<Transformation>,
}

pub struct Source {
    pub color_index: usize,
    pub x: f32,
    pub y: f32,
    pub rate: f32,
}

pub struct Transformation {
    pub result_index: usize,
    pub ingredients: Vec<Ingredient>,         // (color_index, quantity)
}

pub struct Ingredient {
    pub color_index: usize,
    pub quantity: u32,
}

impl Config {
    pub fn from_toml(input: &str) -> Result<Self, ConfigError>;
    pub fn load(path: &Path) -> Result<Self, ConfigError>;
    pub fn color_index(&self, color: Color) -> Option<usize>;
}

impl std::fmt::Display for Config { /* human-readable summary */ }

#[derive(Debug)]
pub enum ConfigError {
    Io(std::io::Error),
    Parse(toml::de::Error),
    Invalid(String), // semantic validation error, message shown to the user
}
// Implement Display + std::error::Error for ConfigError.
```

## Schema & defaults

Top-level keys — `x_size`, `y_size` are *(required)*; the rest have defaults:

| Key | Type | Default |
|---|---|---|
| `x_size` | u32 | — |
| `y_size` | u32 | — |
| `dt` | f32 | `0.1` |
| `particle_radius` | f32 | `2.0` |
| `interaction_radius_max` | f32 | `80.0` |
| `force_scale` | f32 | `1.0` |

Nested tables: `particles` (fields `color`, `count` default `0`), `sources` (`particle`,
`x`, `y`, `rate`), `particles-attraction` (`particle_a`, `particle_b`, `attraction`),
`particles-transformations` (`result`, `particles[]` where each has `particle`,
`quantity`).

Implementation notes:
- Deserialize into private `Raw*` structs (`#[derive(Deserialize)]`,
  `#[serde(deny_unknown_fields)]`) so typos/unknown keys produce a clear error.
- TOML tables `particles-attraction` / `particles-transformations` map to fields via
  `#[serde(rename = "particles-attraction")]` etc.
- `Color` deserializes from a string with a manual `impl<'de> Deserialize<'de> for Color`
  that calls `Color::parse` and maps errors with `serde::de::Error::custom`.
- Then resolve `Raw*` → `Config` in a `validate`/`resolve` step.

## Validation rules

Apply in the resolve step; each failure is a `ConfigError::Invalid` with a message that
names the offending value/color.

1. `x_size > 0` and `y_size > 0`.
2. `dt`, `particle_radius`, `interaction_radius_max` are finite and `> 0`.
3. `force_scale` is finite.
4. At least one `[[particles]]` entry exists.
5. No duplicate particle color (a color defined twice is an error).
6. `attraction` must be in `[-1.0, 1.0]`.
7. `particle_a` / `particle_b` / `source.particle` / `result` / ingredient `particle`
   must reference a defined particle color (error naming the unknown `#rrggbb`).
8. Attraction pairs are symmetric: build the `[a][b]` matrix by unordered pair; the
   **first rule defined wins** for both exact and reversed duplicates.
9. `source.rate` must be finite and `>= 0`.
10. Each transformation has at least one ingredient and every `quantity >= 1`.
11. `source.x` and `source.y` must be finite (extension over the original 10
    rules, added during implementation and recorded here per PLAN.md §5: a
    non-finite position would silently poison the simulation in M2).
12. At most 65536 particle colors (extension, added during M3 review: the PTS1
    recording format stores color indices as u16, so a larger palette could not be
    recorded. Checked in `resolve` *before* the palette.len()² attraction matrix so an
    oversized palette errors cheaply instead of allocating gigabytes).

## Steps

1. Write `Color` + `Color::parse` + `to_hex` + `Deserialize` impl.
2. Write `Raw*` structs + `Config`, `Source`, `Transformation`, `Ingredient`,
   `ConfigError`.
3. Write the resolve step applying the validation rules above.
4. Implement `Config::from_toml`, `Config::load`, `color_index`, and `Display` (summary).
5. Create `example.toml` (content below).
6. Update `src/main.rs` `cmd_run`: after the existing `--headless`/`--ticks` check, call
   `Config::load(config)`, print the run flags as before, then print the config summary.
   Return `Err` with the error message on failure. Remove the `(M0 stub...)` line.
7. Add unit tests (list below) and run `cargo test`.

## `example.toml`

```toml
x_size = 6144
y_size = 6144

dt = 0.1
particle_radius = 2.0
interaction_radius_max = 80.0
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
result = "#b0fb65"

[[particles-transformations.particles]]
particle = "#1908ab"
quantity = 1

[[particles-transformations.particles]]
particle = "#458ee7"
quantity = 2
```

## Files

- Changed: `src/config.rs`, `src/main.rs`.
- New: `example.toml`.

## Verification

```
cargo build
cargo run -- run example.toml            # prints run flags + config summary
cargo run -- run example.toml --seed 1   # same, with seed printed
cargo run -- run missing.toml            # clear I/O error
cargo run -- run example.toml --headless out.bin  # still errors: --ticks required
cargo test
```

## Tests (in `src/config.rs` `#[cfg(test)]`)

- `from_toml` on the `example.toml` content yields the expected grid size, `dt`,
  palette (3 colors in order), `initial_counts`, source, attraction matrix values
  (`[#1908ab][#b0fb65] == 0.98`, `[#1908ab][#458ee7] == -0.5`, others `0.0`), and the
  transformation.
- Minimal config (`x_size`, `y_size`, one particle) applies all defaults.
- Bad hex (`"#zzzzzz"`, missing `#`, wrong length) → error.
- `attraction = 1.5` (and `-1.5`) → error.
- Source / attraction / transformation referencing an undefined color → error.
- Unknown top-level key → error (deny_unknown_fields).
- Duplicate particle color → error.
- Reversed attraction pair (`(a,b)` then `(b,a)`) → first value wins.
- Exact-duplicate attraction pair (`(a,b)` twice) → first value wins.
- Zero-attraction first-wins edge: first rule `attraction = 0.0` followed by a
  reversed nonzero rule → still `0.0`.
- Self-pair attraction (`particle_a == particle_b`) → stored on the diagonal.
- Attraction boundary values `1.0`, `-1.0`, `0.0` are accepted.
- Transformation with `quantity = 0` → error.
- `x_size > u32::MAX` → clear "too large" error.
- Non-finite `dt` / source position / source rate → error (exercised by
  constructing `RawConfig` directly, since the `toml` crate rejects non-finite
  literals at parse time).
- Huge ingredient `quantity` (`u32::MAX`) is accepted without overflow.
- `Color::to_u32` / `Color::from_u32` round-trip (and mask to 24 bits).

## Definition of done

- `cargo build` and `cargo test` pass.
- `cargo run -- run example.toml` prints a correct, readable summary.
- Every invalid case in the tests produces a clear `ConfigError` message.
- `Config` is in its final resolved shape so M2 can consume it without rework.
