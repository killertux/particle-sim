//! Particle Sim — CLI entry point.
//!
//! M0 set up the full CLI surface. M1 adds config loading: `run` loads and
//! validates `config.toml` and prints a summary. The simulation, recording,
//! and rendering land in later milestones.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

use particle_sim::config::Config;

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

/// Handle `run`: validate the arguments, load the config, and print the run
/// parameters followed by a config summary.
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

    println!("particle-sim run");
    println!("  config:   {}", config.display());
    println!("  seed:     {}", seed.map_or_else(|| "<generated>".to_string(), |s| s.to_string()));
    println!("  speed:    {speed}");
    println!(
        "  headless: {}",
        headless.map_or_else(|| "<window>".to_string(), |p| p.display().to_string())
    );
    println!(
        "  ticks:    {}",
        ticks.map_or_else(|| "<until quit>".to_string(), |t| t.to_string())
    );
    println!();
    println!("{cfg}");

    Ok(())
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
