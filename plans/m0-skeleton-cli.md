# M0 — Skeleton & CLI

## Objective

Stand up the project skeleton and the full CLI surface so the project compiles and every
command/flag parses. No simulation logic yet — commands print what they would do and exit.

## Scope

In:
- Crate structure (lib + bin) and module stubs.
- All dependencies added via `cargo add`.
- `clap` CLI with `run` / `play` subcommands and all flags from the spec.
- Reject `--headless` without `--ticks`.
- Stub handlers that print parsed arguments and return `Ok`.

Out (later milestones):
- Config parsing (M1), simulation (M2), recording (M3), rendering (M4), performance (M5).

## Dependencies

Add with `cargo add` (latest versions). Do not hand-edit `Cargo.toml` here.

```
cargo add clap --features derive
cargo add serde --features derive
cargo add toml
cargo add rand
cargo add rand_chacha
cargo add macroquad
```

## Steps

1. Create module stubs:
   - `src/lib.rs` declares `pub mod config; pub mod sim; pub mod recording; pub mod rng;`.
   - `src/config.rs`, `src/sim.rs`, `src/recording.rs`, `src/rng.rs` each contain only a
     doc comment placeholder (no logic).
2. Add the dependencies with the `cargo add` commands above.
3. Implement `src/main.rs` with the `clap` derive structure in the sketch below.
4. Dispatch `run` / `play` to stub functions that print the parsed arguments and return
   `Ok`.
5. Enforce: `run` with `--headless` set but `--ticks` missing returns a clear error.
6. `cargo build`, then run the verification commands.

### CLI sketch

```rust
use std::path::PathBuf;
use clap::{Parser, Subcommand};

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
        file: PathBuf,
    },
}
```

## Files

- New: `src/lib.rs`, `src/config.rs`, `src/sim.rs`, `src/recording.rs`, `src/rng.rs`.
- Changed: `src/main.rs`, `Cargo.toml` (via `cargo add`).

## Verification

```
cargo build
cargo run -- --help
cargo run -- run --help
cargo run -- play --help
cargo run -- run example.toml --seed 1          # prints parsed args, exits
cargo run -- run example.toml --headless out.bin # must error: --ticks required
```

Note: `example.toml` is not read in this milestone, so it does not need to exist yet
(created in M1).

## Definition of done

- Project compiles cleanly.
- `--help` works for the top level and both subcommands.
- All flags parse; `--headless` without `--ticks` is rejected with a clear error.
- No simulation logic has been added.
