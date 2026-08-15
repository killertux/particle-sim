//! Particle Sim — CLI entry point.
//!
//! Parses the CLI (`run` / `play` / `gen`) and dispatches to the appropriate
//! front-end: `run` either writes a `PTS1` recording (`--headless <file>`) or
//! opens the macroquad window, `play` reads a recording and replays it, and
//! `gen` interactively generates a random-but-valid config with guaranteed
//! reachable/extinguishable chemistry. All simulation logic lives in the
//! library crate (see ARCHITECTURE.md).

mod render;

use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

use particle_sim::config::Config;
use particle_sim::generate::{self, GenOptions};
use particle_sim::recording::Recording;
use particle_sim::sim::Sim;

/// 2D particle simulator.
#[derive(Parser)]
#[command(name = "particle-sim", version, about = "2D particle simulator")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run a simulation from a config.toml
    Run {
        /// Path to the TOML config file
        config: PathBuf,

        /// Seed for reproducibility (random if omitted)
        #[arg(long)]
        seed: Option<u64>,

        /// Initial speed multiplier (default 1.0)
        #[arg(long, default_value_t = 1.0)]
        speed: f32,

        /// Write a recording to this file instead of opening a window
        #[arg(long)]
        headless: Option<PathBuf>,

        /// Number of ticks to simulate (required with --headless)
        #[arg(long)]
        ticks: Option<u64>,
    },

    /// Play back a recording file
    Play {
        /// Path to a recording file
        file: PathBuf,
    },

    /// Generate a random-but-valid config with guaranteed chemistry
    Gen {
        /// Number of particle colors (>= 2)
        #[arg(long)]
        colors: Option<usize>,

        /// Number of source colors (1..=colors)
        #[arg(long)]
        sources: Option<usize>,

        /// Number of extra random reactions (>= 0)
        #[arg(long)]
        extra: Option<usize>,

        /// Seed for the generator (random if omitted)
        #[arg(long)]
        seed: Option<u64>,

        /// Audition K candidates and keep the liveliest (0 = off)
        #[arg(long)]
        audition: Option<usize>,

        /// Output file (default generated.toml; "-" prints to stdout)
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();

    let result = match cli.command {
        Command::Run {
            config,
            seed,
            speed,
            headless,
            ticks,
        } => cmd_run(&config, seed, speed, headless.as_deref(), ticks),
        Command::Play { file } => cmd_play(&file),
        Command::Gen {
            colors,
            sources,
            extra,
            seed,
            audition,
            out,
        } => cmd_gen(colors, sources, extra, seed, audition, out.as_deref()),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

/// Handle `run`: load the config, resolve the seed, and either write a `PTS1`
/// recording (`--headless <file>`, exactly `--ticks` frames) or open the
/// interactive window (`--ticks` is only meaningful for headless and is
/// ignored here).
fn cmd_run(
    config: &std::path::Path,
    seed: Option<u64>,
    speed: f32,
    headless: Option<&std::path::Path>,
    ticks: Option<u64>,
) -> Result<(), String> {
    if headless.is_some() && ticks.is_none() {
        return Err("--headless requires --ticks (the number of ticks to simulate)".to_string());
    }
    let cfg = Config::load(config).map_err(|e| e.to_string())?;
    let seed = seed.unwrap_or_else(rand::random::<u64>);
    println!("seed {seed}");

    match headless {
        Some(file) => {
            let ticks = ticks.expect("headless requires --ticks (checked above)");
            // One frame per tick; the initial state (before any tick) is not stored.
            let mut rec = Recording::new(&cfg, seed);
            let mut sim = Sim::new(cfg, seed);
            for _ in 0..ticks {
                sim.tick();
                rec.push_frame(&sim);
            }
            let out =
                File::create(file).map_err(|e| format!("cannot create {}: {e}", file.display()))?;
            let mut w = BufWriter::new(out);
            rec.write(&mut w)
                .map_err(|e| format!("cannot write {}: {e}", file.display()))?;
            println!("wrote {} frames to {}", rec.tick_count(), file.display());
        }
        None => render::run_interactive(cfg, seed, speed),
    }

    Ok(())
}

/// Handle `play`: read and validate a recording, print its header summary, then
/// replay it in the window.
fn cmd_play(file: &std::path::Path) -> Result<(), String> {
    let f = File::open(file).map_err(|e| format!("cannot open {}: {e}", file.display()))?;
    let rec = Recording::read(&mut BufReader::new(f))
        .map_err(|e| format!("{} is not a valid recording: {e}", file.display()))?;

    println!("particle-sim play");
    println!("  file: {}", file.display());
    println!("  version: {}", particle_sim::recording::VERSION);
    println!("  seed: {}", rec.seed);
    println!("  dt: {}", rec.dt);
    println!("  grid: {} x {}", rec.grid_x, rec.grid_y);
    println!("  particle_radius: {}", rec.particle_radius);
    println!(
        "  palette ({}): {}",
        rec.palette.len(),
        rec.palette
            .iter()
            .map(|c| c.to_hex())
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!("  ticks: {}", rec.tick_count());
    match (rec.frames.first(), rec.frames.last()) {
        (Some(first), Some(last)) => println!(
            "  particles: first frame {} / last frame {}",
            first.len(),
            last.len()
        ),
        (Some(first), None) => println!("  particles: first frame {}", first.len()),
        (None, _) => println!("  particles: (no frames)"),
    }

    render::run_playback(rec);
    Ok(())
}

/// Handle `gen`: collect the inputs (flags or interactive prompts), generate
/// the config, self-verify it (inside `generate`), and write the file (or
/// print it to stdout for `--out -`).
///
/// `audition` (default 6, `0` = off) generates that many candidates from
/// sub-seeds of the master seed, runs each through the real sim, and keeps the
/// best-scoring one — so it costs `K` headless runs of
/// `generate::AUDITION_TICKS` ticks each.
fn cmd_gen(
    colors: Option<usize>,
    sources: Option<usize>,
    extra: Option<usize>,
    seed: Option<u64>,
    audition: Option<usize>,
    out: Option<&std::path::Path>,
) -> Result<(), String> {
    let colors = match colors {
        Some(v) => v,
        None => prompt_usize("How many colors?", 7, 2, Some(65536)),
    };
    let sources = match sources {
        Some(v) => v,
        None => prompt_usize("How many sources?", 1, 1, Some(colors)),
    };
    let extra = match extra {
        Some(v) => v,
        None => prompt_usize("How many extra reactions?", 6, 0, None),
    };
    let audition = match audition {
        Some(v) => v,
        None => prompt_usize("How many audition candidates? (0 = off)", 6, 0, Some(64)),
    };
    let out = match out {
        Some(p) => p.to_path_buf(),
        None => PathBuf::from(prompt_string("Output file?", "generated.toml")),
    };

    if audition > 0 {
        eprintln!(
            "auditioning {audition} candidates ({} ticks each)…",
            generate::AUDITION_TICKS
        );
    }
    let text = generate::generate(&GenOptions {
        colors,
        sources,
        extra,
        seed,
        audition,
    })
    .map_err(|e| e.to_string())?;
    // Count the reactions for the summary (re-parse is cheap and re-checks the
    // file we are about to write).
    let n_rules = Config::from_toml(&text)
        .map_err(|e| format!("generated config failed validation: {e}"))?
        .transformations
        .len();

    if out.as_os_str() == "-" {
        print!("{text}");
        // Summary to stderr so stdout stays clean, pipeable TOML.
        eprintln!(
            "{colors} colors, {sources} sources, {n_rules} reactions -> stdout (reachable ✓, extinguishable ✓, mass-decreasing ✓)"
        );
    } else {
        std::fs::write(&out, text).map_err(|e| format!("cannot write {}: {e}", out.display()))?;
        println!(
            "{colors} colors, {sources} sources, {n_rules} reactions -> wrote {} (reachable ✓, extinguishable ✓, mass-decreasing ✓)",
            out.display()
        );
    }
    Ok(())
}

/// Prompt for an integer on stdin. Enter → `default`; EOF or a read error →
/// `default` (never crashes); invalid input → re-prompt with the accepted range.
fn prompt_usize(prompt: &str, default: usize, min: usize, max: Option<usize>) -> usize {
    loop {
        eprint!("{prompt} [{default}] ");
        let _ = std::io::stderr().flush();
        let mut line = String::new();
        match std::io::stdin().read_line(&mut line) {
            Ok(0) | Err(_) => return default, // EOF / error: fall back silently
            Ok(_) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    return default;
                }
                match trimmed.parse::<usize>() {
                    Ok(v) if v >= min && max.is_none_or(|m| v <= m) => return v,
                    _ => {
                        let range = match max {
                            Some(m) => format!("an integer in {min}..={m}"),
                            None => format!("an integer >= {min}"),
                        };
                        eprintln!("invalid input: expected {range}, got {trimmed:?}");
                    }
                }
            }
        }
    }
}

/// Prompt for a non-empty string on stdin. Enter → `default`; EOF → `default`.
fn prompt_string(prompt: &str, default: &str) -> String {
    eprint!("{prompt} [{default}] ");
    let _ = std::io::stderr().flush();
    let mut line = String::new();
    match std::io::stdin().read_line(&mut line) {
        Ok(0) | Err(_) => default.to_string(),
        Ok(_) => {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                default.to_string()
            } else {
                trimmed.to_string()
            }
        }
    }
}
