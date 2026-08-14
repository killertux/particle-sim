//! Simulation state and the deterministic per-tick update.
//!
//! Implements the fixed tick order from REQUIREMENTS.md §3: emit, forces,
//! integrate, wrap, collide, transform. Particles live in a `Vec` in stable id
//! order; the only randomness is the seeded [`Rng`] used for initial placement,
//! so a given config + seed reproduces byte-identical states. The module is
//! renderer- and I/O-free so M3 (recording) and M4 (rendering) reuse it as-is.

use crate::config::Config;
use crate::rng::Rng;

/// One particle: position, velocity, color, and a stable id.
#[derive(Debug, Clone, PartialEq)]
pub struct Particle {
    pub id: u64,
    pub color_index: u32,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
}

/// The simulation world. Positions always satisfy `0 <= x < x_size`,
/// `0 <= y < y_size` (see [`wrap_pos`]).
///
/// No PRNG is retained after construction: initial placement in [`Sim::new`]
/// is the only source of randomness in the system (deliberate deviation from
/// the M2 plan sketch, which listed an `rng` field).
pub struct Sim {
    cfg: Config,
    /// Stable order == id order (ids only ever increase).
    particles: Vec<Particle>,
    /// Emission accumulators, parallel to `cfg.sources`.
    source_acc: Vec<f32>,
    tick: u64,
    next_id: u64,
    /// Reused per-tick force accumulator (M5: no fresh `Vec` per tick).
    force_acc: Vec<(f32, f32)>,
    /// Reused collision-pair buffer (M5: no fresh `Vec` per tick).
    collide_pairs: Vec<(usize, usize)>,
    /// Reused flat spatial hash for the force and collide steps.
    hash: SpatialHash,
}

impl Sim {
    /// Create a simulation from a validated config: place `initial_counts`
    /// particles uniformly at random (seeded), all with zero velocity.
    pub fn new(cfg: Config, seed: u64) -> Sim {
        let mut rng = Rng::new(seed);
        let mut particles = Vec::new();
        let mut next_id = 0;
        let x_size = cfg.x_size as f32;
        let y_size = cfg.y_size as f32;
        for (color_index, &count) in cfg.initial_counts.iter().enumerate() {
            for _ in 0..count {
                particles.push(Particle {
                    id: next_id,
                    color_index: color_index as u32,
                    x: rng.range(0.0, x_size),
                    y: rng.range(0.0, y_size),
                    vx: 0.0,
                    vy: 0.0,
                });
                next_id += 1;
            }
        }
        let source_acc = vec![0.0; cfg.sources.len()];
        Sim {
            cfg,
            particles,
            source_acc,
            tick: 0,
            next_id,
            force_acc: Vec::new(),
            collide_pairs: Vec::new(),
            hash: SpatialHash::default(),
        }
    }

    /// Advance the simulation one tick, in the fixed order of
    /// REQUIREMENTS.md §3: emit, forces, integrate, wrap, collide, transform.
    pub fn tick(&mut self) {
        self.emit();
        self.forces();
        self.integrate();
        self.wrap_all();
        self.collide();
        self.transform();
        self.tick += 1;
    }

    /// Number of ticks simulated so far.
    pub fn tick_count(&self) -> u64 {
        self.tick
    }

    /// Current particles, in stable id order.
    pub fn particles(&self) -> &[Particle] {
        &self.particles
    }

    /// Grid width in world units.
    pub fn x_size(&self) -> u32 {
        self.cfg.x_size
    }

    /// Grid height in world units.
    pub fn y_size(&self) -> u32 {
        self.cfg.y_size
    }

    /// Particle radius (rendering + "touching" distance).
    pub fn particle_radius(&self) -> f32 {
        self.cfg.particle_radius
    }

    /// The palette (color per `color_index`), in config order.
    pub fn palette(&self) -> &[crate::config::Color] {
        &self.cfg.palette
    }

    /// Tick step 1 — emit: advance each source's accumulator and spawn
    /// particles.
    fn emit(&mut self) {
        let x_size = self.cfg.x_size as f32;
        let y_size = self.cfg.y_size as f32;
        for (source, acc) in self.cfg.sources.iter().zip(self.source_acc.iter_mut()) {
            *acc += source.rate;
            let emitted = acc.floor();
            if emitted > 0.0 {
                *acc -= emitted;
                for _ in 0..emitted as u64 {
                    self.particles.push(Particle {
                        id: self.next_id,
                        color_index: source.color_index as u32,
                        x: wrap_pos(source.x, x_size),
                        y: wrap_pos(source.y, y_size),
                        vx: 0.0,
                        vy: 0.0,
                    });
                    self.next_id += 1;
                }
            }
        }
    }

    /// Tick step 2 — forces: sum pairwise attraction/repulsion via the spatial
    /// hash and update velocities (`v += force * dt`).
    fn forces(&mut self) {
        let n = self.particles.len();
        if n < 2 {
            return;
        }
        let dt = self.cfg.dt;
        let rmax = self.cfg.interaction_radius_max;
        let force_scale = self.cfg.force_scale;
        let x_size = self.cfg.x_size as f32;
        let y_size = self.cfg.y_size as f32;
        let attraction = &self.cfg.attraction;
        let cell = self.cell_size();

        // Reused buffers (M5): zero the accumulator and rebuild the hash in
        // place instead of allocating a fresh `Vec` every tick.
        self.force_acc.resize(n, (0.0, 0.0));
        self.force_acc.fill((0.0, 0.0));
        self.hash
            .rebuild(&self.particles, self.cfg.x_size, self.cfg.y_size, cell);
        let particles = &self.particles;
        let acc = &mut self.force_acc;
        self.hash.for_each_pair(particles, |i, j| {
            let dx = wrap_delta(particles[j].x - particles[i].x, x_size);
            let dy = wrap_delta(particles[j].y - particles[i].y, y_size);
            let d2 = dx * dx + dy * dy;
            if d2 == 0.0 {
                return; // coincident particles: no direction, no force
            }
            let d = d2.sqrt();
            let a =
                attraction[particles[i].color_index as usize][particles[j].color_index as usize];
            let m = force_magnitude(a, d, rmax, force_scale);
            if m == 0.0 {
                return;
            }
            let inv = 1.0 / d;
            let (ux, uy) = (dx * inv, dy * inv);
            acc[i].0 += ux * m;
            acc[i].1 += uy * m;
            acc[j].0 -= ux * m;
            acc[j].1 -= uy * m;
        });
        for (p, &(ax, ay)) in self.particles.iter_mut().zip(acc.iter()) {
            p.vx += ax * dt;
            p.vy += ay * dt;
        }
    }

    /// Tick step 3 — integrate: move each particle (`pos += v * dt`).
    fn integrate(&mut self) {
        let dt = self.cfg.dt;
        for p in &mut self.particles {
            p.x += p.vx * dt;
            p.y += p.vy * dt;
        }
    }

    /// Tick step 4 — wrap: apply toroidal wrapping to every position.
    fn wrap_all(&mut self) {
        let x_size = self.cfg.x_size as f32;
        let y_size = self.cfg.y_size as f32;
        for p in &mut self.particles {
            p.x = wrap_pos(p.x, x_size);
            p.y = wrap_pos(p.y, y_size);
        }
    }

    /// Tick step 5 — collide: for each touching pair, zero both velocities and
    /// separate them along the line between centers so they no longer overlap.
    fn collide(&mut self) {
        let touch = touch_distance(self.cfg.particle_radius);
        let x_size = self.cfg.x_size as f32;
        let y_size = self.cfg.y_size as f32;
        let cell = self.cell_size();

        // Collect touching pairs first (the hash borrows positions immutably);
        // the pair buffer is reused across ticks (M5).
        self.collide_pairs.clear();
        {
            let particles = &self.particles;
            let pairs = &mut self.collide_pairs;
            self.hash
                .rebuild(particles, self.cfg.x_size, self.cfg.y_size, cell);
            self.hash.for_each_pair(particles, |i, j| {
                let dx = wrap_delta(particles[j].x - particles[i].x, x_size);
                let dy = wrap_delta(particles[j].y - particles[i].y, y_size);
                if dx * dx + dy * dy <= touch * touch {
                    pairs.push((i, j));
                }
            });
        }

        for &(i, j) in &self.collide_pairs {
            let dx = wrap_delta(self.particles[j].x - self.particles[i].x, x_size);
            let dy = wrap_delta(self.particles[j].y - self.particles[i].y, y_size);
            let d2 = dx * dx + dy * dy;
            // Both velocities go to zero: they are touching (REQUIREMENTS §3.5).
            self.particles[i].vx = 0.0;
            self.particles[i].vy = 0.0;
            self.particles[j].vx = 0.0;
            self.particles[j].vy = 0.0;
            let (nx, ny, overlap) = if d2 == 0.0 {
                // Coincident centers: no defined line; separate along +x.
                (1.0f32, 0.0f32, touch)
            } else {
                let d = d2.sqrt();
                (dx / d, dy / d, touch - d)
            };
            self.particles[i].x -= nx * overlap * 0.5;
            self.particles[i].y -= ny * overlap * 0.5;
            self.particles[j].x += nx * overlap * 0.5;
            self.particles[j].y += ny * overlap * 0.5;
        }

        // Re-wrap after separation.
        for p in &mut self.particles {
            p.x = wrap_pos(p.x, x_size);
            p.y = wrap_pos(p.y, y_size);
        }
    }

    /// Tick step 6 — transform: apply transformation rules greedily in config
    /// order.
    fn transform(&mut self) {
        if self.cfg.transformations.is_empty() {
            return;
        }
        let touch = touch_distance(self.cfg.particle_radius);
        let x_size = self.cfg.x_size as f32;
        let y_size = self.cfg.y_size as f32;

        for rule in &self.cfg.transformations {
            // Greedily build a matching set of mutually-touching particles:
            // for each ingredient (in rule order), take the first unselected
            // particle of that color that touches every particle so far.
            let mut selected: Vec<usize> = Vec::new();
            let mut complete = true;
            'rules: for ingredient in &rule.ingredients {
                for _ in 0..ingredient.quantity {
                    let idx = self.particles.iter().enumerate().find_map(|(i, p)| {
                        if selected.contains(&i) {
                            return None;
                        }
                        if p.color_index != ingredient.color_index as u32 {
                            return None;
                        }
                        let touching = selected.iter().all(|&s| {
                            let q = &self.particles[s];
                            let dx = wrap_delta(p.x - q.x, x_size);
                            let dy = wrap_delta(p.y - q.y, y_size);
                            dx * dx + dy * dy <= touch * touch
                        });
                        touching.then_some(i)
                    });
                    match idx {
                        Some(i) => selected.push(i),
                        None => {
                            complete = false;
                            break 'rules;
                        }
                    }
                }
            }

            if !complete {
                continue; // rule has no effect this tick
            }

            // Spawn the result at the toroidal centroid of the consumed
            // particles: the average position, computed relative to the first
            // selected particle via wrap_delta so it is correct across the
            // seam (the plain average of wrapped coordinates is not).
            let first = selected[0];
            let p0x = self.particles[first].x;
            let p0y = self.particles[first].y;
            let mut sx = 0.0f32;
            let mut sy = 0.0f32;
            for &s in &selected {
                sx += wrap_delta(self.particles[s].x - p0x, x_size);
                sy += wrap_delta(self.particles[s].y - p0y, y_size);
            }
            let count = selected.len() as f32;
            let cx = wrap_pos(p0x + sx / count, x_size);
            let cy = wrap_pos(p0y + sy / count, y_size);

            // Remove consumed particles (descending so indices stay valid).
            let mut descending = selected;
            descending.sort_unstable_by(|a, b| b.cmp(a));
            for s in descending {
                self.particles.remove(s);
            }
            self.particles.push(Particle {
                id: self.next_id,
                color_index: rule.result_index as u32,
                x: cx,
                y: cy,
                vx: 0.0,
                vy: 0.0,
            });
            self.next_id += 1;
        }
    }

    /// Cell size for the spatial hash: covers both the largest force cutoff
    /// and the touch distance.
    fn cell_size(&self) -> f32 {
        self.cfg
            .interaction_radius_max
            .max(2.0 * self.cfg.particle_radius)
    }
}

// ---------------------------------------------------------------------------
// Physics helpers (pure, unit-testable)
// ---------------------------------------------------------------------------

/// Wrap a position into `[0, size)`.
pub(crate) fn wrap_pos(v: f32, size: f32) -> f32 {
    v.rem_euclid(size)
}

/// Shortest signed toroidal delta in `(-size/2, size/2]`.
///
/// `dx` must be the difference of two positions in `[0, size)`, so it lies in
/// `(-size, size)`; `rem_euclid` then reduces to one conditional add, which is
/// bit-identical to the general form and avoids an f32 division in the hot
/// loop (M5).
pub(crate) fn wrap_delta(dx: f32, size: f32) -> f32 {
    let d = if dx < 0.0 { dx + size } else { dx };
    if d > size * 0.5 { d - size } else { d }
}

/// Signed force magnitude along the line i→j (positive = toward j).
///
/// `cutoff = interaction_radius_max * |attraction|`; strength falls off
/// linearly to 0 at the cutoff (REQUIREMENTS.md §2.2).
pub(crate) fn force_magnitude(
    attraction: f32,
    d: f32,
    interaction_radius_max: f32,
    force_scale: f32,
) -> f32 {
    if attraction == 0.0 {
        return 0.0;
    }
    let cutoff = interaction_radius_max * attraction.abs();
    if d >= cutoff {
        0.0
    } else {
        attraction * force_scale * (1.0 - d / cutoff)
    }
}

/// Two particles "touch" when their centers are this close or closer.
pub(crate) fn touch_distance(particle_radius: f32) -> f32 {
    2.0 * particle_radius
}

// ---------------------------------------------------------------------------
// Spatial hash (uniform grid)
// ---------------------------------------------------------------------------

/// Uniform spatial hash over the toroidal grid. Cell size covers the largest
/// force cutoff, so every interacting pair shares a 3×3 cell block.
///
/// M5 layout: a flat counting-sort structure (`counts` + prefix-summed
/// `offsets` + `indices`) instead of `Vec<Vec<u32>>`, and the buffers are
/// reused across rebuilds, so a tick's force + collide steps allocate nothing
/// after warm-up. Per-cell index lists are filled by scanning particles in
/// index order, so each cell's list stays ascending — the pair iteration
/// order (and therefore floating-point accumulation order) is identical to
/// the old nested-Vec layout.
#[derive(Default)]
struct SpatialHash {
    /// Number of cells along each axis.
    nx: u32,
    ny: u32,
    /// Side length of one cell.
    cell_size: f32,
    /// Particles per cell; reused as per-cell insertion cursors during the
    /// fill pass (always re-zeroed at the start of [`SpatialHash::rebuild`]).
    counts: Vec<u32>,
    /// Prefix sums: cell `c`'s index list is
    /// `indices[offsets[c]..offsets[c + 1]]`.
    offsets: Vec<u32>,
    /// Particles grouped by cell, in particle-index order; length == particle
    /// count at the last rebuild.
    indices: Vec<u32>,
    /// Per-particle flat cell index from the count pass, reused by the fill
    /// pass (avoids recomputing the cell twice per particle per rebuild).
    cells: Vec<u32>,
}

impl SpatialHash {
    /// Rebuild the hash from the current particle set, reusing buffers:
    /// `counts`/`offsets`/`indices` are resized only when the grid or cell
    /// size changes.
    fn rebuild(&mut self, particles: &[Particle], x_size: u32, y_size: u32, cell_size: f32) {
        let nx = ((x_size as f32 / cell_size).ceil() as u32).max(1);
        let ny = ((y_size as f32 / cell_size).ceil() as u32).max(1);
        let n_cells = (nx * ny) as usize;
        if self.nx != nx || self.ny != ny {
            self.nx = nx;
            self.ny = ny;
            self.cell_size = cell_size;
            self.counts = vec![0; n_cells];
            self.offsets = vec![0; n_cells + 1];
        } else {
            self.counts.fill(0);
        }
        self.indices.resize(particles.len(), 0);
        self.cells.resize(particles.len(), 0);

        // Pass 1: count particles per cell, remembering each particle's cell.
        for (i, p) in particles.iter().enumerate() {
            let c = self.cell_index_of(p);
            self.cells[i] = c as u32;
            self.counts[c] += 1;
        }
        // Pass 2: prefix sums → each cell's start offset.
        let mut acc = 0u32;
        for c in 0..n_cells {
            self.offsets[c] = acc;
            acc += self.counts[c];
        }
        self.offsets[n_cells] = acc;
        // Pass 3: place indices in ascending particle order within each cell,
        // reusing `counts` as per-cell insertion cursors.
        self.counts[..n_cells].copy_from_slice(&self.offsets[..n_cells]);
        for (i, &c) in self.cells.iter().enumerate() {
            let pos = self.counts[c as usize] as usize;
            self.indices[pos] = i as u32;
            self.counts[c as usize] += 1;
        }
    }

    /// Build a fresh hash; used by tests (the sim reuses one instance via
    /// [`SpatialHash::rebuild`]).
    #[cfg(test)]
    fn build(particles: &[Particle], x_size: u32, y_size: u32, cell_size: f32) -> Self {
        let mut hash = SpatialHash::default();
        hash.rebuild(particles, x_size, y_size, cell_size);
        hash
    }

    /// Cell of a particle, from its position.
    fn cell_of(&self, p: &Particle) -> (usize, usize) {
        let cx = ((p.x / self.cell_size) as usize).min(self.nx as usize - 1);
        let cy = ((p.y / self.cell_size) as usize).min(self.ny as usize - 1);
        (cx, cy)
    }

    /// Flat cell index of a particle's position.
    fn cell_index_of(&self, p: &Particle) -> usize {
        let (cx, cy) = self.cell_of(p);
        cy * self.nx as usize + cx
    }

    /// Iterate every unordered pair `(i, j)` with `j > i` exactly once.
    ///
    /// The 3×3 modular neighbor scan is duplicate-free only when `nx >= 3`
    /// and `ny >= 3`; on smaller grids it falls back to an O(n²) pair scan.
    fn for_each_pair<'a>(&'a self, particles: &'a [Particle], mut f: impl FnMut(usize, usize)) {
        let nx = self.nx as usize;
        let ny = self.ny as usize;
        if self.nx < 3 || self.ny < 3 {
            for (i, _) in particles.iter().enumerate() {
                for j in (i + 1)..particles.len() {
                    f(i, j);
                }
            }
            return;
        }
        for (i, p) in particles.iter().enumerate() {
            let (cx, cy) = self.cell_of(p);
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let ncx = (cx as i64 + dx).rem_euclid(nx as i64) as usize;
                    let ncy = (cy as i64 + dy).rem_euclid(ny as i64) as usize;
                    let cell = ncy * nx + ncx;
                    for k in self.offsets[cell] as usize..self.offsets[cell + 1] as usize {
                        let j = self.indices[k] as usize;
                        if j > i {
                            f(i, j);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    fn test_config(toml: &str) -> Config {
        Config::from_toml(toml).expect("test config should be valid")
    }

    fn snapshot(sim: &Sim) -> Vec<(u64, u32, f32, f32, f32, f32)> {
        sim.particles
            .iter()
            .map(|p| (p.id, p.color_index, p.x, p.y, p.vx, p.vy))
            .collect()
    }

    // --- physics helpers ---------------------------------------------------

    #[test]
    fn wrap_pos_edge_cases() {
        assert_eq!(wrap_pos(-5.0, 10.0), 5.0);
        assert_eq!(wrap_pos(15.0, 10.0), 5.0);
        assert_eq!(wrap_pos(10.0, 10.0), 0.0);
        assert_eq!(wrap_pos(0.0, 10.0), 0.0);
        assert_eq!(wrap_pos(7.5, 10.0), 7.5);
    }

    #[test]
    fn wrap_delta_edge_cases() {
        assert_eq!(wrap_delta(3.0, 10.0), 3.0);
        assert_eq!(wrap_delta(-3.0, 10.0), -3.0);
        assert_eq!(wrap_delta(8.0, 10.0), -2.0);
        assert_eq!(wrap_delta(-8.0, 10.0), 2.0);
        // Exactly half the size: stays put (per the chosen convention).
        assert_eq!(wrap_delta(5.0, 10.0), 5.0);
        assert_eq!(wrap_delta(-5.0, 10.0), 5.0);
    }

    #[test]
    fn force_magnitude_cases() {
        // attraction 0 -> no force
        assert_eq!(force_magnitude(0.0, 10.0, 80.0, 1.0), 0.0);
        // d >= cutoff -> no force
        assert_eq!(force_magnitude(0.5, 40.0, 80.0, 1.0), 0.0);
        assert_eq!(force_magnitude(0.5, 41.0, 80.0, 1.0), 0.0);
        // hand-computed: 0.5 * 1.0 * (1 - 20/40) = 0.25
        assert_eq!(force_magnitude(0.5, 20.0, 80.0, 1.0), 0.25);
        // repulsion is negative
        assert_eq!(force_magnitude(-0.5, 20.0, 80.0, 1.0), -0.25);
        // force_scale scales linearly
        assert_eq!(force_magnitude(0.5, 20.0, 80.0, 2.0), 0.5);
    }

    // --- initial placement -------------------------------------------------

    #[test]
    fn new_places_expected_particles() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 3\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 2\n",
        );
        let sim = Sim::new(cfg, 1);
        assert_eq!(sim.particles.len(), 5);
        for (i, p) in sim.particles.iter().enumerate() {
            assert_eq!(p.id, i as u64);
            assert_eq!(p.color_index, (if i < 3 { 0 } else { 1 }) as u32);
            assert!((0.0..100.0).contains(&p.x), "x {} out of range", p.x);
            assert!((0.0..100.0).contains(&p.y), "y {} out of range", p.y);
            assert_eq!(p.vx, 0.0);
            assert_eq!(p.vy, 0.0);
        }
    }

    // --- emission ----------------------------------------------------------

    #[test]
    fn emission_rate_two_per_tick() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 2.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.tick();
        assert_eq!(sim.particles.len(), 2);
        assert!(sim.particles.iter().all(|p| p.color_index == 0));
        sim.tick();
        assert_eq!(sim.particles.len(), 4);
    }

    #[test]
    fn emission_accumulates_fractional_rate() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 0.5\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.tick();
        assert_eq!(sim.particles.len(), 0); // accumulator 0.5, floor 0
        sim.tick();
        assert_eq!(sim.particles.len(), 1); // accumulator 1.0 -> emit 1
        sim.tick();
        assert_eq!(sim.particles.len(), 1); // accumulator 0.5 again
        sim.tick();
        assert_eq!(sim.particles.len(), 2);
    }

    // --- forces ------------------------------------------------------------

    #[test]
    fn attraction_points_toward_each_other() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n\n\
             [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#ff0000\"\nattraction = 1.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 20.0;
        sim.particles[1].y = 10.0;
        sim.tick();
        // Positive attraction: p0 pulled toward p1 (+x), p1 toward p0 (-x).
        assert!(sim.particles[0].vx > 0.0, "p0 vx = {}", sim.particles[0].vx);
        assert!(sim.particles[1].vx < 0.0, "p1 vx = {}", sim.particles[1].vx);
        assert_eq!(sim.particles[0].vy, 0.0);
        assert_eq!(sim.particles[1].vy, 0.0);
    }

    #[test]
    fn repulsion_points_away() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n\n\
             [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#ff0000\"\nattraction = -1.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 20.0;
        sim.particles[1].y = 10.0;
        sim.tick();
        assert!(sim.particles[0].vx < 0.0, "p0 vx = {}", sim.particles[0].vx);
        assert!(sim.particles[1].vx > 0.0, "p1 vx = {}", sim.particles[1].vx);
    }

    #[test]
    fn self_pair_never_forces_itself() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#ff0000\"\nattraction = 1.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.tick();
        assert_eq!(sim.particles[0].vx, 0.0);
        assert_eq!(sim.particles[0].vy, 0.0);
        assert!(sim.particles[0].x.is_finite());
        assert!(sim.particles[0].y.is_finite());
    }

    // --- collision ---------------------------------------------------------

    #[test]
    fn collision_separates_and_stops() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 12.0; // distance 2 < touch 4
        sim.particles[1].y = 10.0;
        sim.particles[0].vx = 5.0; // give it velocity that must be zeroed
        sim.tick();
        let (a, b) = (&sim.particles[0], &sim.particles[1]);
        assert_eq!(a.vx, 0.0);
        assert_eq!(a.vy, 0.0);
        assert_eq!(b.vx, 0.0);
        assert_eq!(b.vy, 0.0);
        // Separated along x to exactly touch distance.
        assert!(
            ((b.x - a.x).abs() - 4.0).abs() <= 1e-4,
            "dx = {}",
            b.x - a.x
        );
        assert_eq!(a.y, b.y);
    }

    // --- transformation ----------------------------------------------------

    #[test]
    fn transformation_consumes_and_spawns() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nresult = \"#0000ff\"\n\n\
             [[particles-transformations.particles]]\nparticle = \"#ff0000\"\nquantity = 1\n\n\
             [[particles-transformations.particles]]\nparticle = \"#00ff00\"\nquantity = 1\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0; // red
        sim.particles[1].x = 12.0;
        sim.particles[1].y = 10.0; // green, touching red
        sim.tick();
        // Collide separates red/green to distance 4 (still touching), then the
        // rule fires: red+green consumed, one blue spawned at the centroid.
        assert_eq!(sim.particles.len(), 1);
        let c = &sim.particles[0];
        assert_eq!(c.color_index, 2);
        assert_eq!(c.x, 11.0);
        assert_eq!(c.y, 10.0);
        assert_eq!(c.vx, 0.0);
        assert_eq!(c.vy, 0.0);
    }

    #[test]
    fn transformation_requires_mutual_touch() {
        // A and B far apart: rule must not fire.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nresult = \"#0000ff\"\n\n\
             [[particles-transformations.particles]]\nparticle = \"#ff0000\"\nquantity = 1\n\n\
             [[particles-transformations.particles]]\nparticle = \"#00ff00\"\nquantity = 1\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 50.0;
        sim.particles[1].y = 10.0; // distance 40 > touch 4
        sim.tick();
        assert_eq!(sim.particles.len(), 2);
        assert!(sim.particles.iter().all(|p| p.color_index != 2));
    }

    // --- invariants & determinism ------------------------------------------

    #[test]
    fn wrap_invariant_holds_after_many_ticks() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 50\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 50\n\n\
             [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#00ff00\"\nattraction = 0.8\n",
        );
        let mut sim = Sim::new(cfg, 1);
        for _ in 0..20 {
            sim.tick();
            for p in &sim.particles {
                assert!((0.0..100.0).contains(&p.x), "x {} out of range", p.x);
                assert!((0.0..100.0).contains(&p.y), "y {} out of range", p.y);
                assert!(p.x.is_finite() && p.y.is_finite());
            }
        }
    }

    #[test]
    fn same_seed_is_deterministic() {
        let toml = "x_size = 100\ny_size = 100\n\n\
                    [[particles]]\ncolor = \"#ff0000\"\ncount = 30\n\n\
                    [[particles]]\ncolor = \"#00ff00\"\ncount = 30\n\n\
                    [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 1.5\n\n\
                    [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#00ff00\"\nattraction = 0.7\n\n\
                    [[particles-transformations]]\nresult = \"#00ff00\"\n\n\
                    [[particles-transformations.particles]]\nparticle = \"#ff0000\"\nquantity = 1\n";
        let cfg = test_config(toml);
        let mut a = Sim::new(cfg.clone(), 12345);
        let mut b = Sim::new(cfg, 12345);
        for _ in 0..10 {
            a.tick();
            b.tick();
            assert_eq!(snapshot(&a), snapshot(&b), "states diverged");
        }
    }

    #[test]
    fn different_seeds_diverge() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 20\n",
        );
        let mut a = Sim::new(cfg.clone(), 1);
        let mut b = Sim::new(cfg, 2);
        for _ in 0..5 {
            a.tick();
            b.tick();
        }
        assert_ne!(snapshot(&a), snapshot(&b));
    }

    // --- spatial hash ------------------------------------------------------

    #[test]
    fn spatial_hash_pairs_are_duplicate_free() {
        // All particles in one cell; nx, ny >= 3.
        let mut particles: Vec<Particle> = (0..6)
            .map(|i| Particle {
                id: i,
                color_index: 0,
                x: 10.0 + i as f32,
                y: 10.0,
                vx: 0.0,
                vy: 0.0,
            })
            .collect();
        let hash = SpatialHash::build(&particles, 100, 100, 40.0);
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        hash.for_each_pair(&particles, |i, j| pairs.push((i, j)));
        assert_eq!(pairs.len(), 6 * 5 / 2);
        let mut sorted = pairs.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(pairs.len(), sorted.len(), "pairs must be unique");
        assert!(pairs.iter().all(|&(i, j)| i < j));

        // Small grid (nx < 3) uses the O(n²) fallback: same guarantees.
        particles[0].x = 1.0;
        particles[0].y = 1.0;
        let hash = SpatialHash::build(&particles, 10, 10, 40.0);
        let mut pairs2: Vec<(usize, usize)> = Vec::new();
        hash.for_each_pair(&particles, |i, j| pairs2.push((i, j)));
        assert_eq!(pairs2.len(), 6 * 5 / 2);
        let mut sorted2 = pairs2.clone();
        sorted2.sort_unstable();
        sorted2.dedup();
        assert_eq!(pairs2.len(), sorted2.len());
    }

    #[test]
    fn spatial_hash_finds_cross_cell_and_seam_pairs() {
        // nx = ny = ceil(100 / 40) = 3: the whole grid is one 3x3 block, so
        // every unordered pair must be found exactly once, including pairs
        // straddling the torus seam (cell (2,*) wraps to cell (0,*)).
        let mut particles: Vec<Particle> = Vec::new();
        for i in 0..6 {
            let x = if i < 3 { 5.0 } else { 45.0 };
            let y = if i < 3 {
                5.0 + i as f32
            } else {
                45.0 + (i - 3) as f32
            };
            particles.push(Particle {
                id: i,
                color_index: 0,
                x,
                y,
                vx: 0.0,
                vy: 0.0,
            });
        }
        // Two seam-straddling particles in cells (2, 0) and (0, 0).
        particles.push(Particle {
            id: 6,
            color_index: 0,
            x: 98.0,
            y: 5.0,
            vx: 0.0,
            vy: 0.0,
        });
        particles.push(Particle {
            id: 7,
            color_index: 0,
            x: 99.0,
            y: 5.0,
            vx: 0.0,
            vy: 0.0,
        });

        let hash = SpatialHash::build(&particles, 100, 100, 40.0);
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        hash.for_each_pair(&particles, |i, j| pairs.push((i, j)));
        let expected = 8 * 7 / 2;
        assert_eq!(pairs.len(), expected);
        let mut sorted = pairs.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(pairs.len(), sorted.len(), "pairs must be unique");
        assert!(pairs.iter().all(|&(i, j)| i < j));
        assert!(pairs.contains(&(0, 6)), "seam pair (0,6) must be found");
        assert!(pairs.contains(&(6, 7)));
    }

    // --- torus behavior ----------------------------------------------------

    #[test]
    fn force_acts_across_the_torus_seam() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n\n\
             [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#ff0000\"\nattraction = 1.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 0.5;
        sim.particles[0].y = 5.0;
        sim.particles[1].x = 95.5; // wrapped distance 5 across the seam
        sim.particles[1].y = 5.0;
        sim.tick();
        // p1 lies 5 units to the left of p0 across the seam: p0 is pulled -x.
        assert!(sim.particles[0].vx < 0.0, "p0 vx = {}", sim.particles[0].vx);
        assert!(sim.particles[1].vx > 0.0, "p1 vx = {}", sim.particles[1].vx);
    }

    #[test]
    fn collision_separates_across_the_torus_seam() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 0.5;
        sim.particles[0].y = 5.0;
        sim.particles[1].x = 99.5; // wrapped distance 1 < touch 4, across seam
        sim.particles[1].y = 5.0;
        sim.tick();
        let dx = wrap_delta(sim.particles[1].x - sim.particles[0].x, 100.0);
        let dy = wrap_delta(sim.particles[1].y - sim.particles[0].y, 100.0);
        let d = (dx * dx + dy * dy).sqrt();
        assert!(
            (d - 4.0).abs() <= 1e-4,
            "wrapped distance after separation: {d}"
        );
        assert_eq!(sim.particles[0].vx, 0.0);
        assert_eq!(sim.particles[1].vx, 0.0);
    }

    #[test]
    fn transformation_centroid_respects_the_torus() {
        // Two red particles touching across the seam at x = 0.5 and x = 99.5.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nresult = \"#0000ff\"\n\n\
             [[particles-transformations.particles]]\nparticle = \"#ff0000\"\nquantity = 2\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 0.5;
        sim.particles[0].y = 5.0;
        sim.particles[1].x = 99.5;
        sim.particles[1].y = 5.0;
        sim.tick();
        // Collide separates them to x = 2.0 and x = 98.0 (wrapped distance 4);
        // the toroidal centroid is x = 0.0, NOT the naive average 50.0.
        assert_eq!(sim.particles.len(), 1);
        let c = &sim.particles[0];
        assert_eq!(c.color_index, 1);
        assert!(c.x.abs() <= 1e-4, "centroid x = {} (want ~0.0)", c.x);
        assert_eq!(c.y, 5.0);
    }

    // --- boundary cases ----------------------------------------------------

    #[test]
    fn collision_at_exact_touch_only_stops() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 14.0; // exactly touch distance
        sim.particles[1].y = 10.0;
        sim.particles[0].vx = 3.0;
        sim.particles[1].vx = -3.0;
        sim.collide();
        assert_eq!(sim.particles[0].vx, 0.0);
        assert_eq!(sim.particles[1].vx, 0.0);
        // Overlap is zero, so separation moves neither particle.
        assert_eq!(sim.particles[0].x, 10.0);
        assert_eq!(sim.particles[1].x, 14.0);
    }

    #[test]
    fn collision_of_coincident_particles_separates_along_x() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 10.0;
        sim.particles[1].y = 10.0;
        sim.particles[0].vx = 5.0;
        sim.collide();
        assert_eq!(sim.particles[0].vx, 0.0);
        assert_eq!(sim.particles[1].vx, 0.0);
        // d == 0: separate along +x by touch, each particle half the overlap.
        assert_eq!(sim.particles[0].x, 8.0);
        assert_eq!(sim.particles[1].x, 12.0);
        assert_eq!(sim.particles[0].y, 10.0);
        assert_eq!(sim.particles[1].y, 10.0);
    }

    #[test]
    fn coincident_pair_gets_no_force() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n\n\
             [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#ff0000\"\nattraction = 1.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 10.0;
        sim.particles[1].y = 10.0;
        sim.forces();
        assert_eq!(sim.particles[0].vx, 0.0);
        assert_eq!(sim.particles[0].vy, 0.0);
        assert_eq!(sim.particles[1].vx, 0.0);
        assert_eq!(sim.particles[1].vy, 0.0);
    }

    #[test]
    fn emission_wraps_source_position() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 100.0\ny = -5.0\nrate = 1.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.emit();
        assert_eq!(sim.particles.len(), 1);
        assert_eq!(sim.particles[0].x, 0.0); // wrap(100) -> 0
        assert_eq!(sim.particles[0].y, 95.0); // wrap(-5) -> 95
    }

    #[test]
    fn empty_and_single_particle_ticks_do_not_panic() {
        // Empty grid: no particles, no sources.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.tick();
        assert!(sim.particles().is_empty());
        assert_eq!(sim.tick_count(), 1);

        // Single particle with a self-attraction rule and a transform present.
        let cfg2 = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 0\n\n\
             [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#ff0000\"\nattraction = 1.0\n\n\
             [[particles-transformations]]\nresult = \"#00ff00\"\n\n\
             [[particles-transformations.particles]]\nparticle = \"#ff0000\"\nquantity = 1\n",
        );
        let mut sim2 = Sim::new(cfg2, 1);
        sim2.tick();
        // The rule needs only one A, so it fires; either way, nothing NaNs.
        for p in sim2.particles() {
            assert!(p.x.is_finite() && p.y.is_finite());
            assert!(p.vx.is_finite() && p.vy.is_finite());
        }
        assert_eq!(sim2.tick_count(), 1);
    }

    // --- transform edge cases ---------------------------------------------

    #[test]
    fn transformation_quantity_requires_mutual_touch() {
        let toml = "x_size = 100\ny_size = 100\n\n\
                    [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n\n\
                    [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
                    [[particles-transformations]]\nresult = \"#0000ff\"\n\n\
                    [[particles-transformations.particles]]\nparticle = \"#ff0000\"\nquantity = 2\n";

        // Both copies touching (distance exactly touch): the rule fires.
        let mut sim = Sim::new(test_config(toml), 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 14.0;
        sim.particles[1].y = 10.0;
        sim.tick();
        assert_eq!(sim.particles.len(), 1);
        assert_eq!(sim.particles[0].color_index, 1);

        // Not touching: the second copy cannot be filled, rule has no effect.
        let mut sim2 = Sim::new(test_config(toml), 1);
        sim2.particles[0].x = 10.0;
        sim2.particles[0].y = 10.0;
        sim2.particles[1].x = 18.0;
        sim2.particles[1].y = 10.0;
        sim2.tick();
        assert_eq!(sim2.particles.len(), 2);
        assert!(sim2.particles.iter().all(|p| p.color_index == 0));
    }

    #[test]
    fn transform_result_feeds_later_rules_same_tick() {
        // A -> B, then B -> C: one A must yield one C in a single tick,
        // pinning the feed-forward semantics (rule N's result is visible to
        // rule N+1 in the same tick).
        let cfg = test_config(
            "x_size = 100\ny_size = 100\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 0\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nresult = \"#00ff00\"\n\n\
             [[particles-transformations.particles]]\nparticle = \"#ff0000\"\nquantity = 1\n\n\
             [[particles-transformations]]\nresult = \"#0000ff\"\n\n\
             [[particles-transformations.particles]]\nparticle = \"#00ff00\"\nquantity = 1\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.tick();
        assert_eq!(sim.particles.len(), 1);
        assert_eq!(sim.particles[0].color_index, 2);
        assert_eq!(sim.particles[0].x, 10.0);
    }

    // --- M5: spatial-hash reuse & benchmark ---------------------------------

    #[test]
    fn spatial_hash_rebuild_matches_fresh_build() {
        // The same particles through `build` (fresh) and `rebuild` (reused
        // buffer, twice — the no-resize reuse path) must yield identical pair
        // lists: the M5 optimization must not change pair iteration order.
        let particles: Vec<Particle> = (0..12)
            .map(|i| Particle {
                id: i,
                color_index: 0,
                x: 10.0 + (i % 3) as f32 * 33.0,
                y: 10.0 + (i / 3) as f32 * 33.0,
                vx: 0.0,
                vy: 0.0,
            })
            .collect();
        let fresh = SpatialHash::build(&particles, 100, 100, 40.0);
        let mut reused = SpatialHash::default();
        reused.rebuild(&particles, 100, 100, 40.0);
        reused.rebuild(&particles, 100, 100, 40.0);

        let pairs_of = |h: &SpatialHash| {
            let mut pairs: Vec<(usize, usize)> = Vec::new();
            h.for_each_pair(&particles, |i, j| pairs.push((i, j)));
            pairs
        };
        assert_eq!(pairs_of(&fresh), pairs_of(&reused));
    }

    #[test]
    fn spatial_hash_reuse_survives_resizes() {
        // Rebuilding across different particle counts and grid sizes (buffer
        // grow/shrink paths, including the nx < 3 O(n²) fallback) and back
        // again must match a fresh build every time.
        let make = |n: usize, scale: f32| -> Vec<Particle> {
            (0..n)
                .map(|i| Particle {
                    id: i as u64,
                    color_index: 0,
                    x: 1.0 + (i as f32 % 5.0) * scale,
                    y: 1.0 + (i as f32 / 5.0) * scale,
                    vx: 0.0,
                    vy: 0.0,
                })
                .collect()
        };
        let mut reused = SpatialHash::default();
        let mut check = |particles: &[Particle], grid: u32, cell: f32| {
            reused.rebuild(particles, grid, grid, cell);
            let fresh = SpatialHash::build(particles, grid, grid, cell);
            let mut a: Vec<(usize, usize)> = Vec::new();
            let mut b: Vec<(usize, usize)> = Vec::new();
            reused.for_each_pair(particles, |i, j| a.push((i, j)));
            fresh.for_each_pair(particles, |i, j| b.push((i, j)));
            assert_eq!(a, b, "pairs diverged after buffer reuse");
        };
        let big = make(10, 20.0); // 5×5 cells
        check(&big, 200, 40.0);
        let tiny = make(6, 1.0); // 1×1 cell → O(n²) fallback
        check(&tiny, 10, 40.0);
        check(&big, 200, 40.0); // grow back up
        let seam = make(6, 5.0); // 3×3 cells, seam-straddling
        check(&seam, 100, 40.0);
    }

    #[test]
    #[ignore = "benchmark; run with cargo test --release -- --ignored bench_ticks_per_second"]
    fn bench_ticks_per_second() {
        // The 100k-particle perf config (mirrors perf.toml; duplicated here so
        // the benchmark never depends on the working directory).
        let cfg = test_config(
            "x_size = 6144\ny_size = 6144\ndt = 0.1\nparticle_radius = 2.0\ninteraction_radius_max = 80.0\n\n\
             [[particles]]\ncolor = \"#1908ab\"\ncount = 40000\n\n\
             [[particles]]\ncolor = \"#458ee7\"\ncount = 40000\n\n\
             [[particles]]\ncolor = \"#b0fb65\"\ncount = 20000\n\n\
             [[particles-attraction]]\nparticle_a = \"#1908ab\"\nparticle_b = \"#b0fb65\"\nattraction = 0.98\n\n\
             [[particles-attraction]]\nparticle_a = \"#1908ab\"\nparticle_b = \"#458ee7\"\nattraction = -0.5\n\n\
             [[particles-attraction]]\nparticle_a = \"#458ee7\"\nparticle_b = \"#b0fb65\"\nattraction = 0.3\n",
        );
        let mut sim = Sim::new(cfg, 1);
        assert_eq!(sim.particles.len(), 100_000);
        let ticks = 60u64;
        let start = std::time::Instant::now();
        for _ in 0..ticks {
            sim.tick();
        }
        let elapsed = start.elapsed().as_secs_f64();
        println!(
            "{ticks} ticks in {elapsed:.3} s = {:.2} ms/tick = {:.1} ticks/sec ({} particles)",
            elapsed / ticks as f64 * 1e3,
            ticks as f64 / elapsed,
            sim.particles.len()
        );
    }
}
