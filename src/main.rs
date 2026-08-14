//! Particle Sim — CLI entry point.
//!
//! M0 set up the full CLI surface, M1 added config loading, M2 wired the
//! deterministic simulation core, and M3 added the binary recording
//! (`run --headless <file>` writes a `PTS1` recording; `play <file>` reads it).
//! M4 adds the interactive window: `run` without `--headless` opens a
//! macroquad window, and `play` replays a recording in the same window.

mod render;

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

use particle_sim::config::Config;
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
