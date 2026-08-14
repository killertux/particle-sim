# M3 — Binary Recording & Playback

## Objective

Implement `src/recording.rs`: write/read the `PTS1` binary recording format from
`REQUIREMENTS.md` §5. Wire `--headless <file>` to record a run and `play <file>` to read
and validate a recording (a window is still M4; `play` prints a summary for now).

## Scope

In:
- `PTS1` format: header (magic, version, seed, tick_count, dt, grid, radius, palette) +
  per-tick frames.
- `Recording` type + write/read + frame-snapshot helper.
- `run --headless <file> --ticks N` writes a recording.
- `play <file>` reads a recording and prints its header summary.

Out:
- Window/rendering/replay animation — M4.
- Any change to the simulation core.

## Dependencies

None to add. Hand-roll little-endian I/O with `to_le_bytes` / `from_le_bytes` +
`write_all` / `read_exact` (no `byteorder` crate).

## Frame semantics (decision)

A run of `--ticks N` writes exactly **N frames**: frame `i` (0-indexed) is the particle
state **after tick i+1**. The initial state (before any tick) is **not** stored, matching
"one frame per tick". `tick_count` in the header == N == `frames.len()`.

## Byte layout (little-endian)

Header:

| # | Field | Type | Value |
|---|---|---|---|
| 1 | magic | 4 bytes | ASCII `PTS1` |
| 2 | version | u32 | `1` |
| 3 | seed | u64 | seed used |
| 4 | tick_count | u64 | number of frames |
| 5 | dt | f64 | `cfg.dt as f64` |
| 6 | grid_x | u32 | `cfg.x_size` |
| 7 | grid_y | u32 | `cfg.y_size` |
| 8 | particle_radius | f32 | `cfg.particle_radius` |
| 9 | palette_len | u32 | `cfg.palette.len()` |
| 10 | palette | palette_len × u32 | each `color.to_u32()` (0xRRGGBB) |

Then `tick_count` frames, each:

| # | Field | Type | Value |
|---|---|---|---|
| 1 | count | u32 | particles this frame |
| 2 | particles | count × (u16, f32, f32) | `(color_index, x, y)` |

## API (`src/recording.rs`)

```rust
use std::io::{self, Read, Write};
use crate::config::{Color, Config};
use crate::sim::Sim;

pub const MAGIC: [u8; 4] = *b"PTS1";
pub const VERSION: u32 = 1;

pub struct RecordedParticle { pub color_index: u16, pub x: f32, pub y: f32 }

pub struct Recording {
    pub seed: u64,
    pub dt: f64,
    pub grid_x: u32,
    pub grid_y: u32,
    pub particle_radius: f32,
    pub palette: Vec<Color>,
    pub frames: Vec<Vec<RecordedParticle>>, // len == tick_count
}

impl Recording {
    /// Header from a config; starts with zero frames.
    pub fn new(cfg: &Config, seed: u64) -> Recording;
    /// Snapshot the current particles of `sim` as one frame (id/velocity not stored).
    pub fn push_frame(&mut self, sim: &Sim);
    /// Serialize the whole recording (header + frames) to `w`.
    pub fn write<W: Write>(&self, w: &mut W) -> io::Result<()>;
    /// Deserialize and validate a recording from `r`.
    pub fn read<R: Read>(r: &mut R) -> io::Result<Recording>;
    pub fn tick_count(&self) -> u64 { self.frames.len() as u64 }
}
```

Details:
- `push_frame` maps `sim.particles()` (already stable id order) to
  `RecordedParticle { color_index: p.color_index as u16, x: p.x, y: p.y }`.
- `write` uses small `fn write_u16/u32/u64/f32/f64` helpers (`to_le_bytes`) and
  `write_all`; the caller may wrap the file in `std::io::BufWriter`.
- `read` uses `read_exact` + `from_le_bytes`. Error cases (as `io::ErrorKind::InvalidData`
  with a clear message): wrong magic, `version != VERSION`, `palette_len > 65536` (u16
  index limit), and per-frame `count > 100_000_000` (guard against corrupt files causing
  huge allocations).
- `color_index` is `u16`, so the palette must have at most 65536 entries (a config with
  more is rejected on write — practically unreachable).

## `main.rs` changes

`cmd_run` (branch on `headless`):

1. Keep the `--headless` requires `--ticks` and the M2 "`--ticks` required" checks.
2. Load config; resolve seed (print `seed {seed}` as before; generate via
   `rand::random::<u64>()` if omitted).
3. **If `--headless <file>`**: run the sim `ticks` times, `push_frame` after each tick,
   then `rec.write(&mut BufWriter::new(File::create(file)?))`; print
   `wrote {n} frames to <file>` and return. Remove the old "(recording not implemented)"
   stderr line.
4. **Else** (temporary, until M4): keep the M2 text dump — `sim.tick()` + `print_state`
   per tick.

`cmd_play` (replace the M0 stub):

1. `let rec = Recording::read(&mut BufReader::new(File::open(file)?))`.
2. Print a summary: version, seed, dt, grid (x×y), particle_radius, palette (count and
   hex colors), tick_count, and the particle count of the first and last frame (if any).
3. Return `Ok(())`; map read errors to the existing `Err(String)` path.

## Files

- Changed: `src/recording.rs`, `src/main.rs`.

## Verification

```
cargo build
cargo test
cargo run -- run example.toml --seed 1 --headless out.bin --ticks 100
cargo run -- run example.toml --seed 1 --headless out2.bin --ticks 100
cmp out.bin out2.bin                 # identical: recording is deterministic
ls -l out.bin
cargo run -- play out.bin            # prints header summary (no window yet)
cargo run -- run example.toml --seed 1 --ticks 10 | tee a.txt
cargo run -- run example.toml --seed 1 --ticks 10 | tee b.txt
diff a.txt b.txt                     # text driver still deterministic
```

## Tests (in `src/recording.rs` `#[cfg(test)]`)

- `roundtrip_in_memory`: build a `Recording` (2-color palette, a couple of known frames),
  `write` to a `Vec<u8>`, `read` back, assert field-by-field equality.
- `roundtrip_via_file`: same through a temp file.
- `push_frame_snapshots_sim`: run a small `Sim`, `push_frame`, assert the frame matches
  `sim.particles()` in order (color_index/x/y), and that id/velocity are dropped.
- `header_from_config`: `Recording::new` copies seed/dt/grid/radius/palette correctly.
- `rejects_bad_magic` and `rejects_bad_version`: tamper bytes → `InvalidData` error.
- `rejects_oversized_palette_len`: corrupt `palette_len` → error.
- `deterministic_frames`: two `Sim` runs with the same seed produce identical frame
  sequences after N ticks (recorded state == live state).

## Definition of done

- `cargo build` and `cargo test` pass.
- `--headless` writes a valid `PTS1` file; two same-seed runs are byte-identical (`cmp`).
- `play` reads and summarizes a recording, and errors clearly on a non-recording file.
- `Recording` is reusable as-is by M4's replay.

## Review fixes (adversarial review, applied in full)

Robustness hardening beyond the original guard list (all `InvalidData` on read unless
noted):

- **`color_index` validated against `palette_len`** on read — a corrupt file can no
  longer smuggle `color_index >= palette.len()` through (M4's `palette[idx]` would have
  panicked).
- **Bounded initial frame reserve**: `Vec::with_capacity(min(count, 4096))` instead of
  `Vec::with_capacity(count)` — the 100M frame-count guard previously still allowed a
  ~1.12 GiB allocation request from a 56-byte file (hard process abort on
  strict-overcommit systems). The Vec now grows only as real particle bytes arrive.
- **`MAX_TICK_COUNT = 10_000_000`** — unbounded `tick_count` previously allowed ~6×
  memory amplification on large zero-filled files.
- **`palette_len == 0` rejected** with a clear message (was a confusing `UnexpectedEof`).
- **Palette entries with a set top byte rejected** — stricter than the spec, which
  guarantees `0xRRGGBB`; keeps read→write byte-identical for all accepted files.
- **`frame.len() > u32::MAX` rejected on write** (was a silent `as u32` truncation).
- **Palette > 65536 now rejected at config load** (new validation rule 12 in
  `config.rs`, applied before the O(n²) attraction matrix so it errors cheaply) instead
  of only at write time. Deviation from the plan text ("rejected on write — practically
  unreachable"): the load-time check also removes the CLI scenario where `File::create`
  clobbered an existing output file before `write` rejected the palette. `write` keeps
  its check as defense in depth.

New tests: `zero_tick_recording_roundtrips`, `palette_len_exactly_65536_is_accepted`,
`palette_len_zero_is_rejected`, `rejects_palette_len_65537` (boundary-exact, was 70000),
`write_rejects_oversized_palette`, `rejects_out_of_range_color_index`,
`rejects_palette_top_byte`, `huge_tick_count_fails_fast`,
`count_at_guard_boundary_fails_cleanly`, `truncated_mid_frame_is_clean_eof`,
`read_then_write_is_byte_identical`, `golden_header_bytes` (pins the exact on-disk
layout to REQUIREMENTS §5 — round-trip tests alone could not catch a lockstep
writer/reader field-order drift), plus `palette_over_65536_is_rejected` in `config.rs`.

**Addendum (M4 review, applied):** `read` also rejects non-finite/≤0 `dt`, zero
`grid_x`/`grid_y`, and non-finite/≤0 `particle_radius` (`InvalidData`) — these reached
the renderer unguarded and could produce degenerate playback geometry. Render-side
`sanitize_dt` remains as defense against the f64→f32 cast overflow (`1e300` → `inf`,
`1e-300` → `0.0`).
