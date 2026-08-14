//! Benchmark harness (native only — the wasm demo does not build this).
//!
//! Usage:
//!
//! ```text
//! cargo run --release --example bench -- <ticks> <config.toml>...
//! ```
//!
//! For each config: builds the sim with a **fixed seed (1)**, runs a short
//! warm-up (5 ticks) so buffers/caches settle, then times `<ticks>` ticks with
//! `std::time::Instant` and prints `ms/tick`, `ticks/sec`, and the final
//! particle count. The seed is fixed so runs are comparable across sessions;
//! the force-chunk count comes from each config's `workers` key (ARCHITECTURE.md §12
//! Phase 0/2 baseline-and-after protocol).

use std::path::PathBuf;
use std::time::Instant;

use particle_sim::config::Config;
use particle_sim::sim::Sim;

fn main() {
    let mut args = std::env::args().skip(1);
    let ticks: u64 = match args.next() {
        Some(t) => t.parse().expect("first argument must be the tick count"),
        None => {
            eprintln!("usage: bench <ticks> <config.toml>...");
            std::process::exit(2);
        }
    };
    let configs: Vec<PathBuf> = args.map(PathBuf::from).collect();
    if configs.is_empty() {
        eprintln!("usage: bench <ticks> <config.toml>...");
        std::process::exit(2);
    }

    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    println!("# machine cores (available_parallelism): {cores}");

    for path in &configs {
        let cfg = Config::load(path).unwrap_or_else(|e| {
            eprintln!("{path:?}: {e}");
            std::process::exit(1);
        });
        let label = path.display().to_string();
        let mut sim = Sim::new(cfg.clone(), 1);

        // Warm-up: let buffer reuse and caches settle before timing.
        for _ in 0..5 {
            sim.tick();
        }

        let start = Instant::now();
        for _ in 0..ticks {
            sim.tick();
        }
        let elapsed = start.elapsed().as_secs_f64();
        let ms_per_tick = elapsed / ticks as f64 * 1e3;
        let ticks_per_sec = ticks as f64 / elapsed;
        println!(
            "{label}: {ticks} ticks in {elapsed:.3} s = {ms_per_tick:.3} ms/tick = {ticks_per_sec:.2} ticks/sec ({} particles, workers {})",
            sim.particles().len(),
            cfg.workers,
        );
    }
}
