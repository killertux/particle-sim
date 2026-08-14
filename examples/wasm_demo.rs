//! Browser demo entry point for the wasm build (M5 optional stretch).
//!
//! Exposes the core simulation (`config` + `sim`) to JavaScript through
//! wasm-bindgen. The page (`index.html`) drives it: it creates a sim from a
//! config TOML string, advances ticks on a timer, and renders particle
//! snapshots on a plain 2D canvas. There is no macroquad/miniquad here — only
//! the headless core — so this builds with the standard
//! `wasm32-unknown-unknown` target plus the `wasm_js` getrandom backend
//! (see `[target.wasm32-unknown-unknown.dependencies]` in `Cargo.toml`).
//!
//! Build + glue:
//! ```text
//! cargo build --release --target wasm32-unknown-unknown --example wasm_demo
//! wasm-bindgen --target web --out-dir . \
//!   target/wasm32-unknown-unknown/release/examples/wasm_demo.wasm
//! ```
//! Then serve the repo root over HTTP (e.g. `python3 -m http.server`) and open
//! `index.html`. The sim needs no OS randomness (seeds are explicit), so the
//! wasm-bindgen runtime never touches `crypto` in this demo.

use std::cell::RefCell;

use particle_sim::config::Config;
use particle_sim::sim::Sim;
use wasm_bindgen::prelude::*;

// The single active simulation. wasm is single-threaded; a thread-local keeps
// this out of global mutable statics (and `Sim` is deliberately not `Send`).
thread_local! {
    static SIM: RefCell<Option<Sim>> = const { RefCell::new(None) };
}

/// Create (or replace) the simulation from a config TOML string and a seed.
///
/// Throws with the config error message when the TOML is invalid. The seed is
/// `u32` so JS passes a plain number (the native CLI accepts u64); the demo
/// seed range is capped, the code path is identical.
#[wasm_bindgen]
pub fn new_sim(config_toml: &str, seed: u32) -> Result<(), JsValue> {
    let cfg = Config::from_toml(config_toml).map_err(|e| JsValue::from_str(&e.to_string()))?;
    SIM.with(|s| *s.borrow_mut() = Some(Sim::new(cfg, seed as u64)));
    Ok(())
}

/// Advance the simulation `n` ticks (no-op when no sim exists).
#[wasm_bindgen]
pub fn tick(n: u32) {
    SIM.with(|s| {
        if let Some(sim) = s.borrow_mut().as_mut() {
            for _ in 0..n {
                sim.tick();
            }
        }
    });
}

/// Current particle count (0 when no sim exists).
#[wasm_bindgen]
pub fn particle_count() -> usize {
    SIM.with(|s| s.borrow().as_ref().map_or(0, |sim| sim.particles().len()))
}

/// Flat snapshot as `[x, y, color_index, x, y, color_index, ...]`
/// (a JS `Float32Array` in stable id order); empty when no sim exists.
#[wasm_bindgen]
pub fn snapshot() -> Vec<f32> {
    SIM.with(|s| {
        let guard = s.borrow();
        let Some(sim) = guard.as_ref() else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(sim.particles().len() * 3);
        for p in sim.particles() {
            out.push(p.x);
            out.push(p.y);
            out.push(p.color_index as f32);
        }
        out
    })
}

/// `[grid_x, grid_y, particle_radius]` of the current sim (empty when none).
#[wasm_bindgen]
pub fn grid() -> Vec<f32> {
    SIM.with(|s| match s.borrow().as_ref() {
        Some(sim) => vec![
            sim.x_size() as f32,
            sim.y_size() as f32,
            sim.particle_radius(),
        ],
        None => Vec::new(),
    })
}

/// The palette as `0xRRGGBB` per color index (empty when no sim exists).
#[wasm_bindgen]
pub fn palette() -> Vec<u32> {
    SIM.with(|s| match s.borrow().as_ref() {
        Some(sim) => sim.palette().iter().map(|c| c.to_u32()).collect(),
        None => Vec::new(),
    })
}

/// Determinism proof in the browser: two sims built from the same config and
/// seed, advanced `ticks` steps, must be identical. Returns `false` for an
/// invalid config too (the page shows the result as "match"/"mismatch").
#[wasm_bindgen]
pub fn run_deterministic_check(config_toml: &str, seed: u32, ticks: u32) -> bool {
    let Ok(cfg) = Config::from_toml(config_toml) else {
        return false;
    };
    let mut a = Sim::new(cfg.clone(), seed as u64);
    let mut b = Sim::new(cfg, seed as u64);
    for _ in 0..ticks {
        a.tick();
        b.tick();
    }
    a.particles() == b.particles()
}

/// Bin crates need a `main`; on wasm it never runs (wasm-bindgen calls the
/// exports directly), on native it makes the example compile.
fn main() {}
