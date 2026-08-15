//! Particle Sim — core simulation library.
//!
//! All simulation logic that is independent of the renderer/CLI lives here so
//! it can be unit-tested and shared between the interactive and headless
//! modes: config loading, the simulation, the recording format, and the seeded
//! PRNG. See ARCHITECTURE.md.

pub mod config;
pub mod generate;
pub mod recording;
pub mod rng;
pub mod sim;
