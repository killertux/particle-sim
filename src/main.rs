//! Particle Sim — CLI entry point.
//!
//! M0 set up the full CLI surface, M1 added config loading. M2 wires the
//! deterministic simulation core to a temporary text driver: `run` with
//! `--seed` and `--ticks` prints per-tick particle states. The binary
//! recording (M3) and rendering (M4) land in later milestones.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

use particle_sim::config::Config;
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

/// Handle `run`: validate arguments, load the config, run `--ticks` ticks, and
/// print the deterministic per-tick state (M2 temporary text driver).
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
    if let Some(file) = headless {
        eprintln!(
            "(recording not implemented until M3; --headless {} ignored)",
            file.display()
        );
    }

    let cfg = Config::load(config).map_err(|e| e.to_string())?;
    let seed = seed.unwrap_or_else(rand::random::<u64>);

    let mut sim = Sim::new(cfg.clone(), seed);
    println!("seed {seed}");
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

/// Handle `play`: print what this playback would do.
///
/// M0 stub — no recording is read and no window is opened yet.
fn cmd_play(file: &std::path::Path) -> Result<(), String> {
    println!("particle-sim play");
    println!("  file: {}", file.display());
    println!("(M0 stub: playback not implemented yet)");

    Ok(())
}
