//! Binary recording format (`PTS1`) — write/read.
//!
//! Format documented in `ARCHITECTURE.md` §8. A recording is a little-endian header
//! (magic `"PTS1"`, version, seed, tick_count, dt, grid, radius, palette)
//! followed by one frame per tick: a `count`, then `count ×
//! (color_index: u16, x: f32, y: f32)`. Frames store color + position only —
//! particle ids and velocities are not recorded.
//!
//! I/O is hand-rolled with `to_le_bytes` / `from_le_bytes` + `write_all` /
//! `read_exact` (no `byteorder` crate). The caller may wrap the file in a
//! `BufWriter` / `BufReader`.

use std::io::{self, Read, Write};

use crate::config::{Color, Config};
use crate::sim::Sim;

/// The `PTS1` magic bytes (ASCII, 4 bytes).
pub const MAGIC: [u8; 4] = *b"PTS1";
/// Format version; `read` rejects anything else.
pub const VERSION: u32 = 1;

/// Guard against corrupt frame `count` fields causing huge allocations.
const MAX_FRAME_COUNT: u32 = 100_000_000;
/// Upper bound on recorded frames. Each frame is at least 4 bytes in the file
/// but ~24 bytes in memory, so an unbounded `tick_count` would let a large
/// zero-filled file amplify memory ~6×. 10M frames is far beyond any realistic
/// recording (≈ 46 days at 60 ticks/sec).
const MAX_TICK_COUNT: u64 = 10_000_000;
/// `color_index` is a u16, so the palette can hold at most 2^16 entries.
const MAX_PALETTE_LEN: u32 = u16::MAX as u32 + 1;
/// Initial per-frame reserve on read. `count` is untrusted file data, and
/// `Vec::with_capacity(count)` on a corrupt count would request a multi-GB
/// allocation before any particle byte is read; the Vec instead grows
/// geometrically as real particles arrive, so allocation stays proportional to
/// the actual file content.
const INITIAL_FRAME_RESERVE: usize = 4096;

/// One recorded particle: color + position (id/velocity are not stored).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecordedParticle {
    pub color_index: u16,
    pub x: f32,
    pub y: f32,
}

/// A full `PTS1` recording: header metadata plus one frame per tick.
#[derive(Debug, Clone, PartialEq)]
pub struct Recording {
    pub seed: u64,
    pub dt: f64,
    pub grid_x: u32,
    pub grid_y: u32,
    pub particle_radius: f32,
    pub palette: Vec<Color>,
    /// One frame per tick, in tick order; `len() == tick_count`.
    pub frames: Vec<Vec<RecordedParticle>>,
}

impl Recording {
    /// Header from a config; starts with zero frames.
    pub fn new(cfg: &Config, seed: u64) -> Recording {
        Recording {
            seed,
            dt: cfg.dt as f64,
            grid_x: cfg.x_size,
            grid_y: cfg.y_size,
            particle_radius: cfg.particle_radius,
            palette: cfg.palette.clone(),
            frames: Vec::new(),
        }
    }

    /// Snapshot the current particles of `sim` as one frame (id/velocity not stored).
    pub fn push_frame(&mut self, sim: &Sim) {
        self.frames.push(
            sim.particles()
                .iter()
                .map(|p| RecordedParticle {
                    color_index: p.color_index as u16,
                    x: p.x,
                    y: p.y,
                })
                .collect(),
        );
    }

    /// Serialize the whole recording (header + frames) to `w`.
    pub fn write<W: Write>(&self, w: &mut W) -> io::Result<()> {
        if self.palette.len() > MAX_PALETTE_LEN as usize {
            return Err(invalid(format!(
                "palette has {} entries; PTS1 stores color indices as u16 (max {MAX_PALETTE_LEN})",
                self.palette.len()
            )));
        }
        w.write_all(&MAGIC)?;
        write_u32(w, VERSION)?;
        write_u64(w, self.seed)?;
        write_u64(w, self.tick_count())?;
        write_f64(w, self.dt)?;
        write_u32(w, self.grid_x)?;
        write_u32(w, self.grid_y)?;
        write_f32(w, self.particle_radius)?;
        write_u32(w, self.palette.len() as u32)?;
        for &color in &self.palette {
            write_u32(w, color.to_u32())?;
        }
        for frame in &self.frames {
            if frame.len() > u32::MAX as usize {
                return Err(invalid(format!(
                    "frame has {} particles; the format caps a frame count at u32::MAX ({})",
                    frame.len(),
                    u32::MAX
                )));
            }
            write_u32(w, frame.len() as u32)?;
            for p in frame {
                write_u16(w, p.color_index)?;
                write_f32(w, p.x)?;
                write_f32(w, p.y)?;
            }
        }
        Ok(())
    }

    /// Deserialize and validate a recording from `r`.
    ///
    /// Error cases (as `io::ErrorKind::InvalidData` with a clear message): bad
    /// magic, unsupported version, `tick_count` beyond [`MAX_TICK_COUNT`],
    /// non-positive/non-finite `dt`, zero `grid_x`/`grid_y`, non-positive or
    /// non-finite `particle_radius`, `palette_len` of 0 or beyond the u16
    /// color-index limit, a palette entry with a set top byte (0xRRGGBB
    /// invariant), a per-frame `count` beyond [`MAX_FRAME_COUNT`], and a
    /// particle `color_index` outside the palette.
    pub fn read<R: Read>(r: &mut R) -> io::Result<Recording> {
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if magic != MAGIC {
            return Err(invalid(format!(
                "bad magic: expected \"PTS1\", got {:?} (is this a recording file?)",
                String::from_utf8_lossy(&magic)
            )));
        }
        let version = read_u32(r)?;
        if version != VERSION {
            return Err(invalid(format!(
                "unsupported recording version {version} (this build reads version {VERSION})"
            )));
        }
        let seed = read_u64(r)?;
        let tick_count = read_u64(r)?;
        if tick_count > MAX_TICK_COUNT {
            return Err(invalid(format!(
                "tick_count {tick_count} exceeds the maximum supported recording length ({MAX_TICK_COUNT} frames)"
            )));
        }
        let dt = read_f64(r)?;
        if !dt.is_finite() || dt <= 0.0 {
            return Err(invalid(format!(
                "dt {dt} must be a finite number > 0 (playback divides by it)"
            )));
        }
        let grid_x = read_u32(r)?;
        let grid_y = read_u32(r)?;
        if grid_x == 0 || grid_y == 0 {
            return Err(invalid(format!(
                "grid {grid_x} x {grid_y} must be non-zero"
            )));
        }
        let particle_radius = read_f32(r)?;
        if !particle_radius.is_finite() || particle_radius <= 0.0 {
            return Err(invalid(format!(
                "particle_radius {particle_radius} must be a finite number > 0"
            )));
        }
        let palette_len = read_u32(r)?;
        if palette_len == 0 {
            return Err(invalid(
                "palette_len 0: a recording must have at least one color",
            ));
        }
        if palette_len > MAX_PALETTE_LEN {
            return Err(invalid(format!(
                "palette_len {palette_len} exceeds the u16 color-index limit ({MAX_PALETTE_LEN})"
            )));
        }
        let mut palette = Vec::with_capacity(palette_len as usize);
        for _ in 0..palette_len {
            let raw = read_u32(r)?;
            if raw & 0xFF00_0000 != 0 {
                return Err(invalid(format!(
                    "palette entry {:#010x} has a set top byte (must be 0x00RRGGBB)",
                    raw
                )));
            }
            palette.push(Color::from_u32(raw));
        }
        // No `with_capacity` on frames: `tick_count` is unvalidated file data
        // (bounded by MAX_TICK_COUNT above), and a corrupt value would
        // otherwise try to allocate `tick_count` empty Vecs. Reads fail fast
        // on a short/corrupt file regardless.
        let mut frames = Vec::new();
        for _ in 0..tick_count {
            let count = read_u32(r)?;
            if count > MAX_FRAME_COUNT {
                return Err(invalid(format!(
                    "frame has {count} particles (max {MAX_FRAME_COUNT})"
                )));
            }
            let mut frame = Vec::with_capacity((count as usize).min(INITIAL_FRAME_RESERVE));
            for _ in 0..count {
                let color_index = read_u16(r)?;
                if color_index as usize >= palette.len() {
                    return Err(invalid(format!(
                        "frame particle has color_index {color_index}, but the palette has only {} entries",
                        palette.len()
                    )));
                }
                let x = read_f32(r)?;
                let y = read_f32(r)?;
                frame.push(RecordedParticle { color_index, x, y });
            }
            frames.push(frame);
        }
        Ok(Recording {
            seed,
            dt,
            grid_x,
            grid_y,
            particle_radius,
            palette,
            frames,
        })
    }

    /// Number of frames == number of recorded ticks.
    pub fn tick_count(&self) -> u64 {
        self.frames.len() as u64
    }
}

/// Build an `InvalidData` error with a readable message.
fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn write_u16<W: Write>(w: &mut W, v: u16) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_u32<W: Write>(w: &mut W, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_u64<W: Write>(w: &mut W, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_f32<W: Write>(w: &mut W, v: f32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_f64<W: Write>(w: &mut W, v: f64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn read_u16<R: Read>(r: &mut R) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32<R: Read>(r: &mut R) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_f64<R: Read>(r: &mut R) -> io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::Sim;
    use std::fs::{self, File};
    use std::io::{BufReader, BufWriter};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Unique temp-file counter (tests run in parallel within a process).
    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "pts1_{}_{}_{}.bin",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed),
            name
        ))
    }

    /// Decode a hex string (whitespace allowed) into bytes, for golden tests.
    fn hex_decode(s: &str) -> Vec<u8> {
        let compact: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        compact
            .as_bytes()
            .chunks(2)
            .map(|pair| {
                let hi = (pair[0] as char).to_digit(16).unwrap();
                let lo = (pair[1] as char).to_digit(16).unwrap();
                ((hi << 4) | lo) as u8
            })
            .collect()
    }

    /// A small config with two colors and some initial particles.
    fn test_config() -> Config {
        Config::from_toml(
            r##"
x_size = 100
y_size = 100

[[particles]]
color = "#ff0000"
count = 30

[[particles]]
color = "#00ff00"
count = 20
"##,
        )
        .unwrap()
    }

    /// A recording with a 2-color palette and two known frames.
    fn sample_recording() -> Recording {
        Recording {
            seed: 42,
            dt: 0.1,
            grid_x: 100,
            grid_y: 200,
            particle_radius: 2.0,
            palette: vec![Color::from_u32(0xff0000), Color::from_u32(0x00ff00)],
            frames: vec![
                vec![
                    RecordedParticle {
                        color_index: 0,
                        x: 1.0,
                        y: 2.0,
                    },
                    RecordedParticle {
                        color_index: 1,
                        x: 3.5,
                        y: -0.25,
                    },
                ],
                vec![RecordedParticle {
                    color_index: 0,
                    x: 10.0,
                    y: 20.0,
                }],
            ],
        }
    }

    #[test]
    fn roundtrip_in_memory() {
        let rec = sample_recording();
        let mut buf = Vec::new();
        rec.write(&mut buf).unwrap();
        let back = Recording::read(&mut &buf[..]).unwrap();
        assert_eq!(back, rec);
        assert_eq!(back.tick_count(), 2);
    }

    #[test]
    fn roundtrip_via_file() {
        let rec = sample_recording();
        let path = temp_path("roundtrip_via_file");
        {
            let f = File::create(&path).unwrap();
            let mut w = BufWriter::new(f);
            rec.write(&mut w).unwrap();
            w.flush().unwrap();
        }
        let f = File::open(&path).unwrap();
        let back = Recording::read(&mut BufReader::new(f)).unwrap();
        assert_eq!(back, rec);
        fs::remove_file(&path).ok();
    }

    #[test]
    fn push_frame_snapshots_sim() {
        let cfg = test_config();
        let mut sim = Sim::new(cfg.clone(), 7);
        sim.tick();
        let mut rec = Recording::new(&cfg, 7);
        rec.push_frame(&sim);
        assert_eq!(rec.tick_count(), 1);
        let frame = &rec.frames[0];
        assert_eq!(frame.len(), sim.particles().len());
        for (recorded, live) in frame.iter().zip(sim.particles()) {
            assert_eq!(recorded.color_index, live.color_index as u16);
            assert_eq!(recorded.x, live.x);
            assert_eq!(recorded.y, live.y);
            // Id/velocity are dropped: they don't appear anywhere in the frame.
        }
    }

    #[test]
    fn header_from_config() {
        let cfg = test_config();
        let rec = Recording::new(&cfg, 9);
        assert_eq!(rec.seed, 9);
        assert_eq!(rec.dt, cfg.dt as f64);
        assert_eq!(rec.grid_x, cfg.x_size);
        assert_eq!(rec.grid_y, cfg.y_size);
        assert_eq!(rec.particle_radius, cfg.particle_radius);
        assert_eq!(rec.palette, cfg.palette);
        assert_eq!(rec.tick_count(), 0);
        assert!(rec.frames.is_empty());
    }

    #[test]
    fn rejects_bad_magic() {
        let rec = sample_recording();
        let mut buf = Vec::new();
        rec.write(&mut buf).unwrap();
        buf[0] = b'X';
        let err = Recording::read(&mut &buf[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("magic"));
    }

    #[test]
    fn rejects_bad_version() {
        let rec = sample_recording();
        let mut buf = Vec::new();
        rec.write(&mut buf).unwrap();
        buf[4..8].copy_from_slice(&2u32.to_le_bytes());
        let err = Recording::read(&mut &buf[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("version"));
    }

    #[test]
    fn rejects_palette_len_65537() {
        let rec = sample_recording();
        let mut buf = Vec::new();
        rec.write(&mut buf).unwrap();
        // Header layout: magic 0..4, version 4..8, seed 8..16, tick_count
        // 16..24, dt 24..32, grid_x 32..36, grid_y 36..40, particle_radius
        // 40..44, palette_len 44..48.
        buf[44..48].copy_from_slice(&65_537u32.to_le_bytes());
        let err = Recording::read(&mut &buf[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("palette"));
    }

    #[test]
    fn palette_len_exactly_65536_is_accepted() {
        // The u16 color-index limit is inclusive: a 65536-color palette with
        // color_index 65535 round-trips.
        let rec = Recording {
            seed: 0,
            dt: 0.5,
            grid_x: 10,
            grid_y: 10,
            particle_radius: 1.0,
            palette: (0..65_536u32).map(Color::from_u32).collect(),
            frames: vec![vec![RecordedParticle {
                color_index: 65_535,
                x: 1.0,
                y: 2.0,
            }]],
        };
        let mut buf = Vec::new();
        rec.write(&mut buf).unwrap();
        let back = Recording::read(&mut &buf[..]).unwrap();
        assert_eq!(back, rec);
    }

    #[test]
    fn palette_len_zero_is_rejected() {
        let rec = sample_recording();
        let mut buf = Vec::new();
        rec.write(&mut buf).unwrap();
        buf[44..48].copy_from_slice(&0u32.to_le_bytes());
        let err = Recording::read(&mut &buf[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("at least one color"));
    }

    #[test]
    fn write_rejects_oversized_palette() {
        // Defense in depth: configs are capped at 65536 colors at load time,
        // but a hand-built Recording with more must still fail on write.
        let rec = Recording {
            seed: 0,
            dt: 0.5,
            grid_x: 10,
            grid_y: 10,
            particle_radius: 1.0,
            palette: (0..65_537u32).map(Color::from_u32).collect(),
            frames: vec![],
        };
        let mut buf = Vec::new();
        let err = rec.write(&mut buf).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("65536"));
    }

    #[test]
    fn rejects_out_of_range_color_index() {
        let rec = sample_recording(); // 2-color palette
        let mut buf = Vec::new();
        rec.write(&mut buf).unwrap();
        // First frame starts at 56 (header 48 + 2×4 palette); its count at
        // 56..60, first particle's color_index at 60..62.
        buf[60..62].copy_from_slice(&2u16.to_le_bytes()); // == palette.len()
        let err = Recording::read(&mut &buf[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("color_index"));
    }

    #[test]
    fn rejects_palette_top_byte() {
        let rec = sample_recording();
        let mut buf = Vec::new();
        rec.write(&mut buf).unwrap();
        // First palette entry at 48..52; a set top byte breaks 0xRRGGBB.
        buf[48..52].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        let err = Recording::read(&mut &buf[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("top byte"));
    }

    #[test]
    fn huge_tick_count_fails_fast() {
        let rec = sample_recording();
        let mut buf = Vec::new();
        rec.write(&mut buf).unwrap();
        // tick_count at 16..24.
        buf[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        let err = Recording::read(&mut &buf[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("tick_count"));
    }

    #[test]
    fn rejects_nonpositive_dt() {
        let rec = sample_recording();
        let mut buf = Vec::new();
        rec.write(&mut buf).unwrap();
        // dt (f64) at 24..32: 0.0 and NaN must both be rejected.
        buf[24..32].copy_from_slice(&0.0f64.to_le_bytes());
        let err = Recording::read(&mut &buf[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("dt"));
        buf[24..32].copy_from_slice(&f64::NAN.to_le_bytes());
        let err = Recording::read(&mut &buf[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("dt"));
    }

    #[test]
    fn rejects_zero_grid() {
        let rec = sample_recording();
        let mut buf = Vec::new();
        rec.write(&mut buf).unwrap();
        // grid_x at 32..36, grid_y at 36..40.
        buf[32..36].copy_from_slice(&0u32.to_le_bytes());
        let err = Recording::read(&mut &buf[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("grid"));
        buf[32..36].copy_from_slice(&100u32.to_le_bytes());
        buf[36..40].copy_from_slice(&0u32.to_le_bytes());
        let err = Recording::read(&mut &buf[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("grid"));
    }

    #[test]
    fn rejects_nonpositive_radius() {
        let rec = sample_recording();
        let mut buf = Vec::new();
        rec.write(&mut buf).unwrap();
        // particle_radius (f32) at 40..44.
        buf[40..44].copy_from_slice(&0.0f32.to_le_bytes());
        let err = Recording::read(&mut &buf[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("radius"));
        buf[40..44].copy_from_slice(&f32::NAN.to_le_bytes());
        let err = Recording::read(&mut &buf[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("radius"));
    }

    #[test]
    fn count_at_guard_boundary_fails_cleanly() {
        // count == MAX_FRAME_COUNT is accepted by the guard, but the file is
        // short, so the read fails with a clean EOF — and thanks to the
        // bounded initial reserve, without requesting a multi-GB allocation.
        let rec = sample_recording();
        let mut buf = Vec::new();
        rec.write(&mut buf).unwrap();
        buf[56..60].copy_from_slice(&MAX_FRAME_COUNT.to_le_bytes());
        let err = Recording::read(&mut &buf[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn truncated_mid_frame_is_clean_eof() {
        let rec = sample_recording();
        let mut full = Vec::new();
        rec.write(&mut full).unwrap();
        // Every truncation point — header boundaries, mid-frame, one byte
        // short — must fail with a clean UnexpectedEof, never a panic.
        for len in [
            0,
            1,
            4,
            23,
            24,
            47,
            48,
            55,
            56,
            57,
            59,
            60,
            61,
            65,
            66,
            70,
            full.len() - 1,
        ] {
            let err = Recording::read(&mut &full[..len]).unwrap_err();
            assert_eq!(
                err.kind(),
                io::ErrorKind::UnexpectedEof,
                "truncated at {len}"
            );
        }
    }

    #[test]
    fn zero_tick_recording_roundtrips() {
        let cfg = test_config();
        let rec = Recording::new(&cfg, 5);
        assert_eq!(rec.tick_count(), 0);
        let mut buf = Vec::new();
        rec.write(&mut buf).unwrap();
        let back = Recording::read(&mut &buf[..]).unwrap();
        assert_eq!(back, rec);
        // Header only: 48 bytes + 2×4 palette bytes.
        assert_eq!(buf.len(), 56);
    }

    #[test]
    fn read_then_write_is_byte_identical() {
        let rec = sample_recording();
        let mut buf1 = Vec::new();
        rec.write(&mut buf1).unwrap();
        let back = Recording::read(&mut &buf1[..]).unwrap();
        let mut buf2 = Vec::new();
        back.write(&mut buf2).unwrap();
        assert_eq!(buf1, buf2);
    }

    #[test]
    fn golden_header_bytes() {
        // Pins the exact on-disk layout (ARCHITECTURE.md §8), independent of the
        // writer implementation (round-trip tests alone could not catch a
        // lockstep writer/reader field-order drift). All little-endian:
        // magic "PTS1", version 1, seed 1, tick_count 1, dt 0.5, grid 100×200,
        // radius 2.0, palette_len 1, palette [0xff0000]; frame: count 2,
        // (ci 0, x 1.5, y 2.0), (ci 1, x -3.25, y 0.5).
        let golden = hex_decode(
            "505453310100000001000000000000000100000000000000000000000000e03f\
             64000000c800000000000040010000000000ff000200000000000000c03f00000040\
             0100000050c00000003f",
        );
        let rec = Recording {
            seed: 1,
            dt: 0.5,
            grid_x: 100,
            grid_y: 200,
            particle_radius: 2.0,
            palette: vec![Color::from_u32(0xff0000)],
            frames: vec![vec![
                RecordedParticle {
                    color_index: 0,
                    x: 1.5,
                    y: 2.0,
                },
                RecordedParticle {
                    color_index: 1,
                    x: -3.25,
                    y: 0.5,
                },
            ]],
        };
        let mut buf = Vec::new();
        rec.write(&mut buf).unwrap();
        assert_eq!(buf, golden);
    }

    #[test]
    fn rejects_oversized_frame_count() {
        let rec = sample_recording();
        let mut buf = Vec::new();
        rec.write(&mut buf).unwrap();
        // First frame's count sits right after the palette (2 colors → 8 bytes):
        // 48 + 8 = 56.
        buf[56..60].copy_from_slice(&(MAX_FRAME_COUNT + 1).to_le_bytes());
        let err = Recording::read(&mut &buf[..]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("particles"));
    }

    #[test]
    fn rejects_empty_input() {
        let mut empty: &[u8] = &[];
        let err = Recording::read(&mut empty).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn deterministic_frames() {
        let cfg = test_config();
        let mut a = Sim::new(cfg.clone(), 1234);
        let mut b = Sim::new(cfg.clone(), 1234);
        let mut rec_a = Recording::new(&cfg, 1234);
        let mut rec_b = Recording::new(&cfg, 1234);
        for _ in 0..20 {
            a.tick();
            rec_a.push_frame(&a);
            b.tick();
            rec_b.push_frame(&b);
        }
        // Same seed ⇒ identical frame sequences (live state == recorded state).
        assert_eq!(rec_a.frames, rec_b.frames);
        // ...and serialization is byte-identical across runs.
        let mut bytes_a = Vec::new();
        let mut bytes_b = Vec::new();
        rec_a.write(&mut bytes_a).unwrap();
        rec_b.write(&mut bytes_b).unwrap();
        assert_eq!(bytes_a, bytes_b);
    }
}
