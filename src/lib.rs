//! Particle Sim — core simulation library.
//!
//! All simulation logic that is independent of the renderer/CLI lives here so
//! it can be unit-tested and shared between the interactive and headless
//! modes. The modules are filled in milestone by milestone: config loading
//! (M1), simulation (M2), recording (M3), rendering (M4).

pub mod config;
pub mod recording;
pub mod rng;
pub mod sim;
