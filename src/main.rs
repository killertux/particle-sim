//! Particle Sim — CLI entry point.
//!
//! M0 set up the full CLI surface, M1 added config loading, and M2 wired the
//! deterministic simulation core to a temporary text driver. M3 adds the
//! binary recording: `run --headless <file>` writes a `PTS1` recording and
//! `play <file>` reads it back and prints a summary. Rendering (M4) lands in a
//! later milestone.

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

/// Handle `run`: validate arguments, load the config, and either write a
/// `PTS1` recording (`--headless <file>`) or print the deterministic per-tick
/// state (temporary text driver until M4's window).
fn cmd_run(
    config: &std::path::Path,
    seed: Option<u64>,
    _speed: f32,
    headless: Option<&std::path::Path>,
    ticks: Option<u64>,
) -> Result<(), String> {
    if headless.is_some() && ticks.is_none() {
        return Err("--headless requires --ticks (the number of ticks to simulate)".to_string());
    }
    let ticks = match ticks {
        Some(t) => t,
        None => {
            return Err("interactive mode not implemented yet (M4); pass --ticks N".to_string());
        }
    };

    let cfg = Config::load(config).map_err(|e| e.to_string())?;
    let seed = seed.unwrap_or_else(rand::random::<u64>);
    println!("seed {seed}");

    if let Some(file) = headless {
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
        return Ok(());
    }

    let mut sim = Sim::new(cfg.clone(), seed);
    print_state(&cfg, &sim);
    for _ in 0..ticks {
        sim.tick();
        print_state(&cfg, &sim);
    }

    Ok(())
}

/// Print one tick's state in a stable, diffable format.
fn print_state(cfg: &Config, sim: &Sim) {
    println!("tick {} count {}", sim.tick_count(), sim.particles().len());
    for p in sim.particles() {
        println!(
            "{} {} {} {} {} {}",
            p.id,
            cfg.palette[p.color_index as usize].to_hex(),
            p.x,
            p.y,
            p.vx,
            p.vy
        );
    }
}

/// Handle `play`: read a recording and print its header summary.
///
/// Replay in a window is M4; for now `play` validates the file and reports
/// what a replay would show.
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

    Ok(())
}
