//! Simulation state and the deterministic per-tick update.
//!
//! Implements the fixed tick order (see ARCHITECTURE.md §5): emit, forces,
//! integrate, wrap, collide, transform. Particles live in a `Vec` in stable id
//! order; the only randomness is the seeded [`Rng`], drawn in `Sim::new` for
//! initial placement (position + velocity), in `emit` for spawned particles'
//! random velocity, and in `transform` for the recoil of exothermic
//! multi-product rules — a fixed, deterministic draw order. A given config +
//! seed therefore reproduces byte-identical states. The module is renderer- and
//! I/O-free so the recording and rendering front-ends reuse it as-is.
//!
//! The force step and collision detection are parallelized with rayon by
//! splitting the outer index range into `cfg.workers` contiguous chunks, each
//! writing a disjoint buffer, then combining the chunk buffers in fixed chunk
//! order (forces: serial fold; collision: serial resolution; see
//! ARCHITECTURE.md §5/§7). The parallel and serial executions of the same
//! chunks are bit-identical, so the result never depends on rayon's pool size
//! or scheduling — only on `workers`.

use crate::config::Config;
use crate::rng::Rng;
use rayon::prelude::*;

/// One particle: position, velocity, color, and a stable id.
#[derive(Debug, Clone, PartialEq)]
pub struct Particle {
    pub id: u64,
    pub color_index: u32,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    /// True for the immortal particles that back `[[sources]]` entries: they
    /// participate in forces/integration/wrap/collide like any particle but
    /// are **never** selected by transformations, so they can't be consumed or
    /// deleted. Their velocity comes from the config (`vx`/`vy`), not from the
    /// `initial_speed` placement draws.
    pub is_source: bool,
    /// Complete ticks this particle has survived; incremented at the end of
    /// every tick (**after** transform, so a particle born this tick has
    /// `age 0` during this tick's transform). `transform` selects only
    /// particles with `age >= cfg.spawn_grace` (plan.md "Configurable spawn
    /// grace"): initial placement particles and sources are born **mature**
    /// (`age = spawn_grace`) so they react from tick 1; emissions and
    /// products are born `age 0` and first become eligible `spawn_grace`
    /// ticks later. A pure deterministic counter — no `Rng` draws, never
    /// recorded.
    pub age: u32,
}

/// The simulation world. Positions always satisfy `0 <= x < x_size`,
/// `0 <= y < y_size` (see [`wrap_pos`]).
///
/// The seeded [`Rng`] is retained on the sim so that [`Sim::emit`] can give
/// source-spawned particles the same random velocity as the initial placement.
/// It is only ever advanced deterministically (seeded, fixed draw order), so
/// reproducibility is unaffected.
pub struct Sim {
    cfg: Config,
    /// Stable order == id order (ids only ever increase).
    particles: Vec<Particle>,
    /// Emission accumulators, parallel to `cfg.sources`.
    source_acc: Vec<f32>,
    /// Index into `self.particles` of the source particle backing each
    /// `cfg.sources` entry (parallel, and kept ascending — sources are never
    /// removed, and `transform` shifts only indices greater than a removed
    /// index, preserving relative order). Used by `emit` to spawn from the
    /// source's live position.
    source_indices: Vec<usize>,
    /// Seeded PRNG, advanced by `Sim::new` (placement), `emit` (spawned
    /// particles' random velocity), and `transform` (recoil of exothermic
    /// multi-product rules). Not used anywhere else. It is only ever advanced
    /// deterministically (seeded, fixed draw order), so reproducibility is
    /// unaffected.
    rng: Rng,
    tick: u64,
    next_id: u64,
    /// Reused per-tick force accumulators, one per worker chunk (no fresh
    /// `Vec` per tick). `accs[0]` holds the folded result after each tick.
    force_accs: Vec<Vec<(f32, f32)>>,
    /// Reused collision-pair buffers, one per worker chunk (no fresh `Vec` per
    /// tick). Detection fills each chunk's buffer with the touching pairs whose
    /// smaller index lies in that chunk; resolution then iterates the buffers
    /// in chunk order (ARCHITECTURE.md §5).
    collide_pair_bufs: Vec<Vec<(usize, usize)>>,
    /// Reused flat spatial hash for the force step (cell size =
    /// interaction-radius-sized, via [`Sim::cell_size`]).
    hash: SpatialHash,
    /// Reused collision-sized spatial hash (cell size = touch distance, capped
    /// via [`Sim::collide_cell_size`]). Separate from `hash` so a tick never
    /// reallocates either grid when the two cell sizes differ (ARCHITECTURE.md §6).
    collide_hash: SpatialHash,
    /// Reused transform bookkeeping: `dead[i]` marks an entry-snapshot
    /// original (`i < n₀`) as consumed this tick. Removal is deferred to a
    /// single mark-and-compact at the end of `transform` (no per-firing
    /// `Vec::remove`, which would be O(n²) under exhaustive death).
    dead: Vec<bool>,
    /// Reused per-color ascending-index lists over the transform entry
    /// snapshot `[0..n₀)` (products appended during the pass are never in
    /// them). `first_partner` scans the relevant color's list, skipping
    /// dead/source/immature/selected entries.
    by_color: Vec<Vec<usize>>,
    /// Reused prefix-sum buffer for `compact_dead`'s source-index fixup (no
    /// per-tick allocation).
    shift_buf: Vec<u32>,
    /// Precomputed once from the (static) config: `rules_by_color[c]` holds the
    /// indices — in config order, deduplicated — of every rule whose
    /// `ingredients` mention color `c`. Only these rules can be seeded by a
    /// center of color `c`, so the center loop tries exactly the relevant rules.
    rules_by_color: Vec<Vec<usize>>,
}

impl Sim {
    /// Create a simulation from a config (normally produced by
    /// [`Config::from_toml`]/[`Config::load`]): place `initial_counts`
    /// particles uniformly at random (seeded) and give each a random velocity
    /// of magnitude `<= cfg.initial_speed` in a random direction (both zero
    /// when `initial_speed == 0`).
    ///
    /// `workers` is normalized to `1..=64` defensively: the config's public
    /// fields can be constructed directly, bypassing `resolve`'s validation —
    /// zero would silently disable the force step and huge values are an OOM
    /// hazard (W × n × 2 × 4 bytes of accumulators).
    pub fn new(mut cfg: Config, seed: u64) -> Sim {
        cfg.workers = cfg.workers.clamp(1, 64);
        let mut rng = Rng::new(seed);
        let mut particles = Vec::new();
        let mut next_id = 0;
        let x_size = cfg.x_size as f32;
        let y_size = cfg.y_size as f32;
        for (color_index, &count) in cfg.initial_counts.iter().enumerate() {
            for _ in 0..count {
                // Position first, then velocity: with `initial_speed == 0` the
                // velocity draw is skipped entirely, so such configs consume
                // the Rng exactly as the pre-feature code did (byte-identical
                // placement).
                let x = rng.range(0.0, x_size);
                let y = rng.range(0.0, y_size);
                let (vx, vy) = random_velocity(&mut rng, cfg.initial_speed);
                particles.push(Particle {
                    id: next_id,
                    color_index: color_index as u32,
                    x,
                    y,
                    vx,
                    vy,
                    is_source: false,
                    // Initial placement is born **mature**: it may react from
                    // tick 1 (plan.md "Configurable spawn grace").
                    age: cfg.spawn_grace,
                });
                next_id += 1;
            }
        }
        // Each source becomes one immortal particle (of its color) at its
        // config position with its config velocity. Position is wrapped so an
        // out-of-grid config position still lands on the torus; the velocity
        // is used verbatim — no Rng draw, so the placement draw sequence is
        // unchanged for configs with or without sources.
        let mut source_indices = Vec::with_capacity(cfg.sources.len());
        for source in &cfg.sources {
            source_indices.push(particles.len());
            particles.push(Particle {
                id: next_id,
                color_index: source.color_index as u32,
                x: wrap_pos(source.x, x_size),
                y: wrap_pos(source.y, y_size),
                vx: source.vx,
                vy: source.vy,
                is_source: true,
                // Sources are born **mature** too: they react from tick 1
                // (they are never centers anyway — this is for completeness).
                age: cfg.spawn_grace,
            });
            next_id += 1;
        }
        let source_acc = vec![0.0; cfg.sources.len()];
        let workers = cfg.workers as usize;
        let by_color: Vec<Vec<usize>> = vec![Vec::new(); cfg.palette.len()];
        // Rules that can be seeded by a center of each color, in config order,
        // deduplicated (a rule whose ingredients mention a color twice is tried
        // once per center — first match wins either way, so the duplicate is
        // only wasteful).
        let rules_by_color = {
            let mut rbc: Vec<Vec<usize>> = vec![Vec::new(); cfg.palette.len()];
            for (r, t) in cfg.transformations.iter().enumerate() {
                for ing in &t.ingredients {
                    if !rbc[ing.color_index].contains(&r) {
                        rbc[ing.color_index].push(r);
                    }
                }
            }
            rbc
        };
        Sim {
            cfg,
            particles,
            source_acc,
            source_indices,
            rng,
            tick: 0,
            next_id,
            force_accs: vec![Vec::new(); workers],
            collide_pair_bufs: vec![Vec::new(); workers],
            hash: SpatialHash::default(),
            collide_hash: SpatialHash::default(),
            dead: Vec::new(),
            by_color,
            shift_buf: Vec::new(),
            rules_by_color,
        }
    }

    /// Advance the simulation one tick, in the fixed order of
    /// ARCHITECTURE.md §5: emit, forces, integrate, wrap, collide, transform.
    ///
    /// Reaction eligibility is governed by the **age gate** (plan.md
    /// "Configurable spawn grace") instead of the old tick-start snapshot:
    /// `transform` snapshots its own entry length, and only particles with
    /// `age >= cfg.spawn_grace` may react. Every particle's `age` is
    /// incremented **after** transform, so anything born this tick — `emit`'s
    /// spawns and `transform`'s products — has `age 0` during this tick's
    /// transform and is inert; with the default `spawn_grace = 1` a particle
    /// born in tick T first becomes eligible in tick T+1, bit-identical to
    /// the shipped snapshot-before-emit grace (the golden is unchanged).
    pub fn tick(&mut self) {
        self.emit();
        self.forces();
        self.integrate();
        self.wrap_all();
        self.collide();
        self.transform();
        // Age every particle one tick AFTER transform: a particle born this
        // tick (emission or product) has `age 0` during this tick's transform
        // and is gated out; it first becomes eligible `spawn_grace` ticks
        // later. Per-particle and order-independent, so this adds no `Rng`
        // draws and cannot shift any trajectory.
        for p in &mut self.particles {
            p.age = p.age.saturating_add(1);
        }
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
    /// particles at the source particle's current position (sources are
    /// mobile, so "current" is wherever the immortal source particle is),
    /// plus an optional per-source `spawn_radius` square jitter (plan.md
    /// "Source spawn grace + spacing").
    ///
    /// Draw order per emitted particle is pinned: `random_velocity` (variable
    /// draws, unchanged) **then** the two jitter draws when
    /// `spawn_radius > 0.0`. `spawn_radius == 0` (the default) draws nothing,
    /// so configs that omit it keep the exact current `Rng` sequence, and the
    /// spawn is at the source's exact position.
    fn emit(&mut self) {
        let x_size = self.cfg.x_size as f32;
        let y_size = self.cfg.y_size as f32;
        for ((source, acc), &si) in self
            .cfg
            .sources
            .iter()
            .zip(self.source_acc.iter_mut())
            .zip(self.source_indices.iter())
        {
            *acc += source.rate;
            let emitted = acc.floor();
            if emitted > 0.0 {
                *acc -= emitted;
                let (sx, sy) = {
                    let p = &self.particles[si];
                    (p.x, p.y)
                };
                for _ in 0..emitted as u64 {
                    // Spawned particles get the same random velocity as the
                    // initial placement (deterministic: the seeded `rng` is
                    // advanced in fixed tick order).
                    let (vx, vy) = random_velocity(&mut self.rng, self.cfg.initial_speed);
                    // Uniform square jitter in [-spawn_radius, +spawn_radius)²
                    // so a batch is not a coincident stack at d = 0 (visual
                    // polish + a little initial spread; NOT a reaction-avoidance
                    // mechanism — see plan.md §1 scoping note). Two draws per
                    // spawned particle, only when `spawn_radius > 0`.
                    let (dx, dy) = if source.spawn_radius > 0.0 {
                        (
                            self.rng.range(-source.spawn_radius, source.spawn_radius),
                            self.rng.range(-source.spawn_radius, source.spawn_radius),
                        )
                    } else {
                        (0.0, 0.0)
                    };
                    self.particles.push(Particle {
                        id: self.next_id,
                        color_index: source.color_index as u32,
                        x: wrap_pos(sx + dx, x_size),
                        y: wrap_pos(sy + dy, y_size),
                        vx,
                        vy,
                        is_source: false,
                        // Newborn: `age 0`, so it cannot react until
                        // `spawn_grace` ticks have passed (the configurable
                        // spawn grace, plan.md).
                        age: 0,
                    });
                    self.next_id += 1;
                }
            }
        }
    }

    /// Tick step 2 — forces: sum pairwise attraction/repulsion via the spatial
    /// hash and update velocities (`v += (F/m)·dt` — Newton's second law, so
    /// heavier particles are pushed less and the equal-and-opposite pair force
    /// conserves momentum exactly: `Δp_i = m_i·(F/m_i)·dt = F·dt` and
    /// `Δp_j = -F·dt`).
    ///
    /// The outer index range `[0, n)` is split into `workers` contiguous
    /// chunks; chunk `k` owns particles `i ∈ [lo_k, hi_k)` and writes into its
    /// own accumulator `force_accs[k]` (full length `n`, because its `-F`
    /// terms land on larger-index particles in later chunks). Each chunk runs
    /// the *same* inner pair order as a serial pass, and the buffers are
    /// disjoint, so parallel vs. serial execution of the chunks is
    /// bit-identical. After all chunks finish, the buffers are folded in fixed
    /// `k` order (`accs[0] += accs[1] += …`), then velocities update. The only
    /// order-sensitive operation is that serial fold, so the result depends on
    /// `workers` but never on thread count or scheduling (ARCHITECTURE.md §7).
    /// The mass division happens once per particle **after** the fold, so
    /// chunking is untouched by the mass feature. `m = 1.0` is bit-identical
    /// to today: `x / 1.0 == x` exactly in IEEE f32.
    fn forces(&mut self) {
        let n = self.particles.len();
        if n < 2 {
            return;
        }
        let w = self.cfg.workers as usize;
        let dt = self.cfg.dt;
        let force_scale = self.cfg.force_scale;
        let x_size = self.cfg.x_size as f32;
        let y_size = self.cfg.y_size as f32;
        let cell = self.cell_size();
        // Particle Life scalars (computed once per tick, a handful of ops; the
        // force body needs only these — there is no per-color-pair cutoff
        // anymore, the range is the global `max_radius`).
        let min_radius = self.cfg.min_radius;
        let max_radius = self.cfg.max_radius;
        let max_radius2 = max_radius * max_radius;
        let mid = (self.cfg.min_radius + max_radius) * 0.5;
        let inv_half_range = 2.0 / (max_radius - self.cfg.min_radius);
        let repel = self.cfg.repel;

        // Reused buffers: size the accumulators and rebuild the hash in place
        // instead of allocating fresh `Vec`s every tick.
        for buf in &mut self.force_accs {
            buf.resize(n, (0.0, 0.0));
        }
        self.hash
            .rebuild(&self.particles, self.cfg.x_size, self.cfg.y_size, cell);

        // Contiguous index chunks; `w` comes from the config, never from the
        // rayon pool size. Chunk boundaries partition [0, n). The math runs in
        // u64 so it cannot overflow on 32-bit targets (usize = u32 on wasm32)
        // at extreme particle counts.
        let chunks = chunk_bounds(n, w);

        // Disjoint field borrows: each chunk gets its own accumulator, so the
        // parallel region shares no mutable float state.
        let ctx = ForceContext {
            particles: &self.particles,
            hash: &self.hash,
            attraction: &self.cfg.attraction,
            x_size,
            y_size,
            force_scale,
            min_radius,
            max_radius2,
            max_radius,
            mid,
            inv_half_range,
            repel,
        };
        let accs = &mut self.force_accs;
        rayon::scope(|s| {
            for (k, acc) in accs.iter_mut().enumerate() {
                let (lo, hi) = chunks[k];
                s.spawn(move |_| ctx.accumulate_chunk(acc, lo, hi));
            }
        });

        // Canonical serial fold, always in chunk order 0..W.
        let (first, rest) = accs
            .split_first_mut()
            .expect("workers >= 1 (clamped in Sim::new)");
        for other in rest {
            for (f, o) in first.iter_mut().zip(other.iter()) {
                f.0 += o.0;
                f.1 += o.1;
            }
        }

        // Velocity update: `a = F/m` (Newton's second law). The mass is a
        // per-particle scalar from the color's config mass; `m = 1.0` makes
        // `ax / m * dt == ax * dt` exactly (IEEE), so the mass feature is a
        // no-op for unit-mass configs. Divide first (`ax / m * dt`) — the
        // chosen, documented order; f32 division/multiplication are
        // IEEE-deterministic. Borrowing `cfg.masses` and mutating `particles`
        // are disjoint field borrows.
        let masses = &self.cfg.masses;
        self.particles
            .par_iter_mut()
            .zip(first.par_iter())
            .for_each(|(p, &(ax, ay))| {
                let m = masses[p.color_index as usize];
                // Defensive (debug builds only; compiled out in release):
                // `Config` fields are public, so a directly-constructed config
                // could carry a non-positive/non-finite mass (`resolve`
                // rejects those, `Sim::new` clamps only `workers`). `F/m` with
                // `m == 0` or NaN would poison velocities with inf/NaN.
                debug_assert!(m > 0.0 && m.is_finite(), "mass must be > 0 and finite");
                p.vx += ax / m * dt;
                p.vy += ay / m * dt;
            });
    }

    /// Tick step 3 — integrate: damp velocity by `1 - friction`, then move each
    /// particle (`pos += v * dt`).
    ///
    /// Friction first, then position — matches Particle Life's
    /// `v *= …; pos += v·dt`. Per-particle math with no cross-particle
    /// dependency, so `par_iter_mut` is bit-identical to a serial loop
    /// regardless of how rayon splits it (the damping is a deterministic scalar
    /// op, no wall-clock or scheduling involved).
    fn integrate(&mut self) {
        let dt = self.cfg.dt;
        let damping = 1.0 - self.cfg.friction;
        self.particles.par_iter_mut().for_each(|p| {
            p.vx *= damping;
            p.vy *= damping;
            p.x += p.vx * dt;
            p.y += p.vy * dt;
        });
    }

    /// Tick step 4 — wrap: apply toroidal wrapping to every position.
    fn wrap_all(&mut self) {
        let x_size = self.cfg.x_size as f32;
        let y_size = self.cfg.y_size as f32;
        self.particles.par_iter_mut().for_each(|p| {
            p.x = wrap_pos(p.x, x_size);
            p.y = wrap_pos(p.y, y_size);
        });
    }

    /// Tick step 5 — collide: for each touching pair, zero both velocities and
    /// separate them along the line between centers so they no longer overlap.
    ///
    /// Detection (the expensive part on collision-heavy workloads) runs
    /// parallel over the same `workers` chunks as [`Sim::forces`]: chunk `k`
    /// scans outer indices `i ∈ [lo_k, hi_k)` on the touch-sized
    /// `collide_hash` and pushes touching pairs into its own buffer. The
    /// buffers are then resolved **serially in chunk order**, which reproduces
    /// the exact pair sequence of a single serial scan (each pair is assigned
    /// to the chunk of its smaller index, and `for_each_pair` iterates `i`
    /// ascending) — so parallelism never changes the physics (ARCHITECTURE.md §5).
    fn collide(&mut self) {
        let touch = touch_distance(self.cfg.particle_radius);
        let x_size = self.cfg.x_size as f32;
        let y_size = self.cfg.y_size as f32;
        let cell = self.collide_cell_size();

        // Rebuild the touch-sized hash and reset the per-chunk pair buffers.
        // Collision uses its own hash (ARCHITECTURE.md §6): the force hash's cell is
        // sized for the force cutoff and would walk ~20× too many pairs here.
        for buf in &mut self.collide_pair_bufs {
            buf.clear();
        }
        self.collide_hash
            .rebuild(&self.particles, self.cfg.x_size, self.cfg.y_size, cell);

        // Detection: fill the per-chunk buffers in parallel. `w` comes from
        // the config, never from rayon's pool size.
        let w = self.cfg.workers as usize;
        let chunks = chunk_bounds(self.particles.len(), w);
        let (particles, hash, bufs) = (
            &self.particles,
            &self.collide_hash,
            &mut self.collide_pair_bufs,
        );
        rayon::scope(|s| {
            for (k, buf) in bufs.iter_mut().enumerate() {
                let (lo, hi) = chunks[k];
                s.spawn(move |_| {
                    hash.for_each_pair_in_range(particles, lo, hi, |i, j| {
                        let dx = wrap_delta(particles[j].x - particles[i].x, x_size);
                        let dy = wrap_delta(particles[j].y - particles[i].y, y_size);
                        if dx * dx + dy * dy <= touch * touch {
                            buf.push((i, j));
                        }
                    });
                });
            }
        });

        // Resolution: serial, in chunk order (identical to a serial scan's
        // pair sequence). "Stop + separate" mutates shared particles and is
        // order-sensitive, so it must stay serial.
        for buf in &self.collide_pair_bufs {
            for &(i, j) in buf {
                let dx = wrap_delta(self.particles[j].x - self.particles[i].x, x_size);
                let dy = wrap_delta(self.particles[j].y - self.particles[i].y, y_size);
                let d2 = dx * dx + dy * dy;
                // Both velocities go to zero: they are touching.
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
        }

        // Re-wrap after separation.
        for p in &mut self.particles {
            p.x = wrap_pos(p.x, x_size);
            p.y = wrap_pos(p.y, y_size);
        }
    }

    /// Tick step 6 — transform: a **particle-centric snapshot pass** over the
    /// particles alive at entry. `n₀ = particles.len()` is recorded at entry;
    /// only particles `[0..n₀)` can be reaction **centers** or selected
    /// ingredients, and products spawned during the pass (indices `>= n₀`) are
    /// inert this tick — neither centers nor partners. Reaction eligibility is
    /// further gated by **age** (plan.md "Configurable spawn grace"): a
    /// particle may react only when `age >= cfg.spawn_grace`. With the default
    /// `spawn_grace = 1`, this reproduces the shipped tick-start snapshot
    /// grace exactly — this tick's emissions and products are born `age 0`
    /// (inert), tick-start particles are `age >= 1` (eligible) — so a reaction
    /// chain `A → B → C` advances **one hop per tick** (no same-tick
    /// feed-forward). `spawn_grace = 0` opts into react-in-the-birth-tick;
    /// `N` delays newborns `N` ticks.
    ///
    /// Every non-source center is visited **exactly once in id order**; the
    /// rules that mention its color are tried in config order, and the **first**
    /// rule whose ingredients the center can seed a full clique for fires and
    /// consumes it. A particle is consumed by at most one firing, and there is
    /// no per-rule or global firing cap — **at most `n₀` firings per tick** is
    /// structural (the snapshot is finite and each firing consumes its center).
    ///
    /// Each firing is **momentum-conserving and (optionally) exothermic**
    /// (plan.md "Mass (weight) + momentum" §2.3): momentum is `p = m·v` with
    /// per-color masses from the config. The products spawn with
    /// `v_share = P / M_out` where `P` is the consumed particles'
    /// **mass-weighted** momentum summed in `selected` order (`selected =
    /// [center, partners in rule order]`) and `M_out` is the products' total
    /// mass — i.e. the reactants' center-of-mass velocity, so total output
    /// momentum `= v_share · M_out = P` mathematically (in f32, to within
    /// rounding of the per-product `m_j · v_share` terms; exact when every mass
    /// is 1) for every firing (a fusion carries the reactants' momentum, a
    /// decay splits it by mass). `release_speed > 0` then adds
    /// **equal-and-opposite momentum impulses** of magnitude `I` (so they
    /// conserve momentum under unequal masses, and are bit-identical to the old
    /// velocity kicks when every mass is 1): multi-product rules recoil the
    /// first two products `Δv = ± I·û/m` along a random axis (one `Rng` draw
    /// per firing — part of the determinism tuple, in center-id × rule-order
    /// firing order, after `emit`'s draws), and single-product rules blast the
    /// product and the lowest-index live neighbor within `blast_radius` apart
    /// along the geometric axis (`Δv = -I·û/m_a` and `+I·û/m_j`; no `Rng`
    /// draw). Consumed-but-not-yet-removed originals (marked dead) are not
    /// blast candidates — under the old immediate-removal model they were gone
    /// before a later firing could see them.
    ///
    /// A rule with **empty `products` is death**: the matched ingredients
    /// vanish and nothing is spawned (their momentum is discarded — the mass
    /// sink). Death fires take no `Rng` and ignore `release_speed` /
    /// `blast_radius`.
    ///
    /// Consumption is recorded in `dead[]` and the removal is deferred to one
    /// O(n) mark-and-compact ([`Sim::compact_dead`]) at the end, which also
    /// shifts `source_indices` — sources are immortal (never centers, never
    /// partners, never dead), so the fixup is exact and they stay ascending.
    fn transform(&mut self) {
        if self.cfg.transformations.is_empty() {
            return;
        }
        // Entry snapshot: only particles alive right now may react this tick.
        // This tick's emissions are included in `[0..n0)` but are born
        // `age 0` and skipped by the age gate below; this tick's products land
        // at indices `>= n0` and are never in `by_color`.
        let n0 = self.particles.len();
        let x_size = self.cfg.x_size as f32;
        let y_size = self.cfg.y_size as f32;

        // dead[i] == true => snapshot original i was consumed this tick.
        self.dead.clear();
        self.dead.resize(n0, false);
        // by_color[c] = ascending indices (0..n0) of color c, reused across
        // ticks; products are never in it, and dead entries are skipped by the
        // dead[] check, so there are no stale-index problems.
        for list in &mut self.by_color {
            list.clear();
        }
        for i in 0..n0 {
            self.by_color[self.particles[i].color_index as usize].push(i);
        }

        // One pass over the snapshot: centers in id order, rules in config
        // order, first match wins. The age gate excludes newborns (this tick's
        // emissions, `age 0 < spawn_grace` when `spawn_grace >= 1`).
        for i in 0..n0 {
            if self.dead[i]
                || self.particles[i].is_source
                || self.particles[i].age < self.cfg.spawn_grace
            {
                continue;
            }
            let center_color = self.particles[i].color_index as usize;
            for &r in &self.rules_by_color[center_color] {
                if let Some(selected) = self.try_match(r, i, x_size, y_size) {
                    self.fire(r, &selected, x_size, y_size);
                    break; // first match wins
                }
            }
        }

        self.compact_dead(n0);
    }

    /// Seeded greedy match **anchored at the center**: `selected` order is
    /// fixed and part of the determinism tuple — `selected = [center, partners
    /// in rule order]`. The center fills the **first** ingredient slot whose
    /// color matches it; every remaining copy is filled by [`Sim::first_partner`]
    /// (the first ascending-index, non-dead, non-source, not-yet-selected
    /// particle of that color within `rule.radius` of every selected particle).
    /// Fails (returns `None`) when any slot cannot be filled.
    fn try_match(
        &self,
        rule_idx: usize,
        center: usize,
        x_size: f32,
        y_size: f32,
    ) -> Option<Vec<usize>> {
        let rule = &self.cfg.transformations[rule_idx];
        let r2 = rule.radius * rule.radius;
        let center_color = self.particles[center].color_index;
        let mut selected = vec![center];
        let mut center_used = false;
        for ing in &rule.ingredients {
            for _ in 0..ing.quantity {
                if !center_used && ing.color_index as u32 == center_color {
                    center_used = true; // the center itself fills its first slot
                    continue;
                }
                let j = self.first_partner(ing.color_index, &selected, r2, x_size, y_size)?;
                selected.push(j);
            }
        }
        Some(selected)
    }

    /// First (ascending index) non-dead, non-source, **mature** (`age >=
    /// spawn_grace`), not-yet-selected particle of `color` within `rule.radius²`
    /// of every particle already in `selected` — bit-for-bit the "first
    /// unselected particle of that color within radius of every selected"
    /// greedy of the old rule-centric pass, restricted to the entry snapshot,
    /// filtered by color, and gated by the spawn grace (plan.md "Configurable
    /// spawn grace").
    fn first_partner(
        &self,
        color: usize,
        selected: &[usize],
        r2: f32,
        x_size: f32,
        y_size: f32,
    ) -> Option<usize> {
        for &j in &self.by_color[color] {
            if self.dead[j]
                || self.particles[j].is_source
                || self.particles[j].age < self.cfg.spawn_grace
                || selected.contains(&j)
            {
                continue;
            }
            let p = &self.particles[j];
            let touching = selected.iter().all(|&s| {
                let q = &self.particles[s];
                let dx = wrap_delta(p.x - q.x, x_size);
                let dy = wrap_delta(p.y - q.y, y_size);
                dx * dx + dy * dy <= r2
            });
            if touching {
                return Some(j);
            }
        }
        None
    }

    /// Execute one firing of rule `rule_idx` with the matched `selected` set
    /// (all snapshot originals `[0..n₀)`, `selected[0]` the center): mark the
    /// consumed particles dead, spawn the products at the toroidal centroid,
    /// and apply the momentum/recoil/blast mechanisms. The body is the old
    /// firing body, with removal deferred: nothing is `Vec::remove`d here —
    /// [`Sim::compact_dead`] drops the dead at the end of the pass.
    fn fire(&mut self, rule_idx: usize, selected: &[usize], x_size: f32, y_size: f32) {
        let rule = &self.cfg.transformations[rule_idx];

        // Spawn the products at the toroidal centroid of the consumed
        // particles: the average position, computed relative to the first
        // selected particle (the center) via wrap_delta so it is correct
        // across the seam (the plain average of wrapped coordinates is not).
        let first = selected[0];
        let p0x = self.particles[first].x;
        let p0y = self.particles[first].y;
        let mut sx = 0.0f32;
        let mut sy = 0.0f32;
        for &s in selected {
            sx += wrap_delta(self.particles[s].x - p0x, x_size);
            sy += wrap_delta(self.particles[s].y - p0y, y_size);
        }
        let count = selected.len() as f32;
        let cx = wrap_pos(p0x + sx / count, x_size);
        let cy = wrap_pos(p0y + sy / count, y_size);

        // Mechanism 1 — momentum-conserving product velocity: the consumed
        // particles' **mass-weighted** total momentum `P` (momentum = m·v,
        // summed in `selected` order) is shared over the products via
        // `v_share = P / M_out` where `M_out` is the products' total mass — the
        // reactants' center-of-mass velocity, so
        // `Σ m_j·v_share = M_out · v_share = P` mathematically (in f32, to
        // within rounding of the per-product `m_j · v_share` terms; exact when
        // every mass is 1) and no COM drift is introduced. No `Rng` draw.
        // `M_out > 0` for every non-death rule (masses are `> 0` and each
        // product `quantity >= 1`); the death branch continues before the
        // division. `masses` borrows `cfg`, disjoint from `particles`.
        let masses = &self.cfg.masses;
        let mut px = 0.0f32;
        let mut py = 0.0f32;
        for &s in selected {
            let m = masses[self.particles[s].color_index as usize];
            px += m * self.particles[s].vx;
            py += m * self.particles[s].vy;
        }
        let m_out: f32 = rule
            .products
            .iter()
            .map(|p| masses[p.color_index] * p.quantity as f32)
            .sum();

        // Mark dead, don't remove: every selected index is a snapshot original
        // (< n₀), and the O(n) compact at the end of the pass drops them all.
        for &s in selected {
            self.dead[s] = true;
        }

        if rule.products.is_empty() {
            // Death (empty `products`): the ingredients vanish and nothing is
            // spawned. Their momentum is discarded — this is the intended
            // mass/energy sink. No `v_share`, no recoil, no blast, and **no
            // `Rng` draw** (`release_speed` / `blast_radius` are ignored for
            // empty-product rules). (Checked structurally rather than via
            // `m_out == 0.0`, so a future rule with zero-mass products can't be
            // misread as death.)
            return;
        }
        let v_share_x = px / m_out;
        let v_share_y = py / m_out;

        // Spawn the products in rule order; record the first two spawned
        // indices for the recoil below (product[0] / product[1]).
        let mut first_idx: Option<usize> = None;
        let mut second_idx: Option<usize> = None;
        for product in &rule.products {
            for _ in 0..product.quantity {
                let idx = self.particles.len();
                if first_idx.is_none() {
                    first_idx = Some(idx);
                } else if second_idx.is_none() {
                    second_idx = Some(idx);
                }
                self.particles.push(Particle {
                    id: self.next_id,
                    color_index: product.color_index as u32,
                    x: cx,
                    y: cy,
                    vx: v_share_x,
                    vy: v_share_y,
                    is_source: false,
                    // Newborn: `age 0`, so a product cannot seed another rule
                    // until `spawn_grace` ticks have passed (the configurable
                    // spawn grace, plan.md).
                    age: 0,
                });
                self.next_id += 1;
            }
        }

        if rule.release_speed > 0.0
            && let Some(a) = first_idx
        {
            match second_idx {
                // Mechanism 2 — recoil (multi-product): the first two products
                // fly apart along a random unit axis with **equal-and-opposite
                // momentum impulses** of magnitude `I = release_speed`:
                // `Δv_a = +I·û/m_a`, `Δv_b = -I·û/m_b`, so the net momentum
                // change `m_a·Δv_a + m_b·Δv_b = 0`. With `m == 1` this is the
                // exact old velocity kick (`I·û/1 == I·û`). One `Rng` draw per
                // firing (the rejection loop inside `random_direction` consumes
                // a variable number of samples), in center-id × rule-order
                // firing order.
                Some(b) => {
                    let (ux, uy) = random_direction(&mut self.rng);
                    let ma = masses[self.particles[a].color_index as usize];
                    let mb = masses[self.particles[b].color_index as usize];
                    self.particles[a].vx += rule.release_speed * ux / ma;
                    self.particles[a].vy += rule.release_speed * uy / ma;
                    self.particles[b].vx -= rule.release_speed * ux / mb;
                    self.particles[b].vy -= rule.release_speed * uy / mb;
                }
                // Mechanism 3 — blast (single product): push the product and
                // the lowest-index **live** neighbor within `blast_radius`
                // apart along the geometric axis with equal-and-opposite
                // impulses `Δv_a = -I·û/m_a`, `Δv_j = +I·û/m_j` (the neighbor
                // is a pre-existing particle, not a product; the whole-system
                // momentum is conserved because the impulse is internal and
                // equal-and-opposite; no `Rng` draw). Consumed originals
                // (marked dead, still in the Vec pending compaction) are
                // skipped — under the old immediate-removal model they were
                // gone before a later firing could see them. With no in-range
                // live neighbor (or `blast_radius == 0`) the energy is lost:
                // no kick, no draw.
                None => {
                    if rule.blast_radius > 0.0 {
                        let br2 = rule.blast_radius * rule.blast_radius;
                        let mut kick: Option<usize> = None;
                        for (j, p) in self.particles.iter().enumerate() {
                            if j == a {
                                continue;
                            }
                            // Products (j >= dead.len()) are never dead.
                            if self.dead.get(j).copied().unwrap_or(false) {
                                continue;
                            }
                            let dx = wrap_delta(p.x - cx, x_size);
                            let dy = wrap_delta(p.y - cy, y_size);
                            let d2 = dx * dx + dy * dy;
                            // Coincident particles (d2 == 0) have no defined
                            // axis — skipped, like the force step's
                            // coincident-pair skip.
                            if d2 > 0.0 && d2 <= br2 {
                                kick = Some(j);
                                break;
                            }
                        }
                        if let Some(j) = kick {
                            let dx = wrap_delta(self.particles[j].x - cx, x_size);
                            let dy = wrap_delta(self.particles[j].y - cy, y_size);
                            let inv = 1.0 / (dx * dx + dy * dy).sqrt();
                            let (ux, uy) = (dx * inv, dy * inv);
                            let ma = masses[self.particles[a].color_index as usize];
                            let mj = masses[self.particles[j].color_index as usize];
                            self.particles[a].vx -= rule.release_speed * ux / ma;
                            self.particles[a].vy -= rule.release_speed * uy / ma;
                            self.particles[j].vx += rule.release_speed * ux / mj;
                            self.particles[j].vy += rule.release_speed * uy / mj;
                        }
                    }
                }
            }
        }
    }

    /// O(n) mark-and-compact at the end of [`Sim::transform`]: drop every dead
    /// snapshot original, keeping the survivors in ascending index order (== id
    /// order) with the tick's products appended after them in spawn order, and
    /// shift each `source_indices` entry by the number of dead originals before
    /// it (sources are never dead, so the prefix is exact and the indices stay
    /// ascending). Ordering guarantee: ids only ever increase, so the compacted
    /// Vec is still in stable id order — the repo's non-negotiable.
    ///
    /// Done **in place** (no per-tick allocation): survivors of `[0..n0)` are
    /// copied down over the dead holes in scan order, then the product tail
    /// `[n0..len)` is shifted down to sit after them and the Vec is truncated —
    /// the same survivor/product order as the old `take + filter + collect`.
    /// When nothing died the pass returns immediately (no fixup needed).
    fn compact_dead(&mut self, n0: usize) {
        // shift[i] = number of dead originals strictly before i.
        self.shift_buf.clear();
        self.shift_buf.resize(n0, 0);
        let mut run = 0u32;
        for (i, slot) in self.shift_buf.iter_mut().enumerate() {
            *slot = run;
            if self.dead[i] {
                run += 1;
            }
        }
        if run == 0 {
            // Nothing was consumed this tick: the particle Vec is untouched
            // and no source index moved.
            return;
        }
        for si in &mut self.source_indices {
            *si -= self.shift_buf[*si] as usize;
        }
        // Compact `[0..n0)`: swap each survivor down to the write cursor.
        // `dead` is indexed by *original* index, and the swaps only write to
        // positions `<= i` (current and already passed — the vacated slots
        // hold dead/junk particles that are never read again), so `dead[]`
        // stays aligned with `particles[]` for every unpassed index. After
        // the loop, `[0..w)` holds the survivors in ascending original order
        // and `[w..n0)` is junk.
        let mut w = 0usize; // next write position for a survivor
        for i in 0..n0 {
            if !self.dead[i] {
                self.particles.swap(i, w);
                w += 1;
            }
        }
        // The products (indices `>= n0`, all alive) follow the survivors in
        // spawn order. Swap each product down over the junk region `[w..n0)`;
        // every destination `w + k <= s` already holds junk (either a dead
        // original or a slot vacated by an earlier product swap), so the
        // products end up contiguous at `[w..w + len - n0)` in order, and the
        // tail (all junk) is dropped by the truncate.
        let len = self.particles.len();
        for (k, s) in (n0..len).enumerate() {
            self.particles.swap(s, w + k);
        }
        self.particles.truncate(w + (len - n0));
    }

    /// Cell size for the force spatial hash: covers the largest force reach —
    /// the global `max_radius` (the Particle Life range, independent of any
    /// attraction rule factor). The `2 * particle_radius` term is retained
    /// unchanged from the pre-A code so the force hash grid — and therefore the
    /// force pair order — stays bit-identical to the pre-A code for every
    /// config where the old `interaction_radius_max` value equals `max_radius`
    /// (plan.md §1.4).
    fn cell_size(&self) -> f32 {
        self.cfg.max_radius.max(2.0 * self.cfg.particle_radius)
    }

    /// Cell size for the collision spatial hash: the touch distance, capped so
    /// the counting-sort prefix-sum stays cheap even on large sparse worlds
    /// (`<= 512` cells/axis → `<= ~262k` cells). `cell >= touch` keeps the 3×3
    /// block complete for every touching pair (ARCHITECTURE.md §6).
    fn collide_cell_size(&self) -> f32 {
        let touch = touch_distance(self.cfg.particle_radius);
        let cap = (self.cfg.x_size.max(self.cfg.y_size)) as f32 / 512.0;
        touch.max(cap)
    }
}

// ---------------------------------------------------------------------------
// Physics helpers (pure, unit-testable)
// ---------------------------------------------------------------------------

/// Wrap a position into `[0, size)`.
///
/// `rem_euclid`'s f32 result can round up to exactly `size` when the true
/// remainder is within half an ulp below `size` (e.g. the toroidal transform
/// centroid landing at `-3.1e-6 mod 100` → `99.999997` → rounds to `100.0`).
/// The Particle Life model makes that reachable, and a position at `== size`
/// breaks the `0 <= x < size` invariant, so the result is clamped: `size` maps
/// to `0.0` (the same torus point).
pub(crate) fn wrap_pos(v: f32, size: f32) -> f32 {
    // Fast path: values already in `[0, size)` pass through unchanged. This is
    // bit-identical to the `rem_euclid` path for such `v`: `f32::rem_euclid`
    // is `let r = v % size; if r < 0 { r + size } else { r }`, and for
    // `v ∈ [0, size)` the truncated remainder `v % size` is `v` exactly
    // (either `trunc(v/size) == 0`, or — when `v` is within half an ulp of
    // `size` so `v/size` rounds to 1.0 — `v - size` is exact by Sterbenz and
    // the conditional add recovers `v` exactly). `NaN` and `-0.0` also agree
    // with the slow path. Positions after `integrate`/collision separation are
    // in range in the overwhelming majority of cases, so this avoids the f32
    // `fmod` in the hot wrap loops (the slow path below is unchanged).
    if v >= 0.0 && v < size {
        return v;
    }
    let r = v.rem_euclid(size);
    if r >= size { 0.0 } else { r }
}

/// Shortest signed toroidal delta in `(-size/2, size/2]`.
///
/// `dx` must be the difference of two positions in `[0, size)`, so it lies in
/// `(-size, size)`; `rem_euclid` then reduces to one conditional add, which is
/// bit-identical to the general form and avoids an f32 division in the hot
/// loop.
pub(crate) fn wrap_delta(dx: f32, size: f32) -> f32 {
    let d = if dx < 0.0 { dx + size } else { dx };
    if d > size * 0.5 { d - size } else { d }
}

/// Particle Life force magnitude for an active pair at distance `d`.
///
/// Returns the raw value (without `force_scale`); the caller multiplies by
/// `force_scale`. Two regimes, split at `min_radius` (ARCHITECTURE.md §5
/// "Force rule", plan.md §1.4):
///
/// - `d < min_radius` — **universal repulsion**, independent of `attraction`:
///   `repel * (d/min_radius - 1)`, i.e. `-repel` at `d = 0` rising to `0` at
///   `d = min_radius`. This is what gives every pair a stable rest distance and
///   is why an `attraction == 0` pair still repels when overlapping.
/// - `d >= min_radius` — **tent**: `attraction * (1 - |d - mid| * inv_half_range)`,
///   `0` at `min_radius` and `max_radius`, peak `attraction` at `mid`.
///
/// `mid = (min_radius + max_radius) * 0.5` and
/// `inv_half_range = 2 / (max_radius - min_radius)` are precomputed per tick.
/// The caller early-outs on `d2 >= max_radius²` before the sqrt, so `d` here is
/// `< max_radius` (the f32 `sqrt` can round `d` up to exactly `max_radius`
/// when `d2` is just below `max_radius²`; the caller skips that boundary too).
/// At the exact `d == min_radius` seam the tent's factor
/// is `1 - |min - mid|·inv_half_range`, which is `0` up to f32 rounding of the
/// product — deterministic, ≤ ~1 ulp of 0 on well-separated radii.
///
/// Sign: positive = attraction (toward the neighbor), negative = repulsion.
/// `attraction` is symmetric per pair and every other input is a global scalar,
/// so `force(i, j) == force(j, i)` exactly — equal-and-opposite is preserved.
pub(crate) fn force_magnitude_particle_life(
    attraction: f32,
    d: f32,
    min_radius: f32,
    mid: f32,
    inv_half_range: f32,
    repel: f32,
) -> f32 {
    if d < min_radius {
        repel * (d / min_radius - 1.0)
    } else {
        attraction * (1.0 - (d - mid).abs() * inv_half_range)
    }
}

/// Two particles "touch" when their centers are this close or closer.
pub(crate) fn touch_distance(particle_radius: f32) -> f32 {
    2.0 * particle_radius
}

/// A random **unit** direction, sampled by rejection in the unit disc
/// (draw `(dx, dy)` uniformly in `[-1, 1]²` until `0 < dx²+dy² <= 1`, then
/// normalize) instead of `(cos θ, sin θ)`: f32 `cos`/`sin` are not exactly
/// rounded and differ across platforms, which would break the
/// "byte-identical on any machine" guarantee. Every op here (`range`, `sqrt`,
/// division, multiplication) is IEEE-deterministic.
///
/// Used by [`random_velocity`] and by the transform recoil (plan.md §1.2).
pub(crate) fn random_direction(rng: &mut Rng) -> (f32, f32) {
    loop {
        let dx = rng.range(-1.0, 1.0);
        let dy = rng.range(-1.0, 1.0);
        let d2 = dx * dx + dy * dy;
        if d2 > 0.0 && d2 <= 1.0 {
            let inv = 1.0 / d2.sqrt();
            return (dx * inv, dy * inv);
        }
    }
}

/// A random velocity for a freshly placed/spawned particle: a **uniform random
/// direction** and a magnitude uniform in `[0, max_speed]`. `max_speed <= 0`
/// returns `(0.0, 0.0)` **without consuming the Rng**, so configs with
/// `initial_speed = 0` keep the pre-feature Rng sequence (byte-identical
/// placement).
///
/// The draw order is the same as the pre-refactor inline form: the rejection
/// samples of [`random_direction`], then one speed sample — so extracting the
/// direction helper changes no trajectory.
pub(crate) fn random_velocity(rng: &mut Rng, max_speed: f32) -> (f32, f32) {
    if max_speed <= 0.0 {
        return (0.0, 0.0);
    }
    let (dx, dy) = random_direction(rng);
    let speed = rng.range(0.0, max_speed);
    (dx * speed, dy * speed)
}

/// Partition `[0, n)` into `w` contiguous index chunks: chunk `k` owns
/// `i ∈ [k*n/w, (k+1)*n/w)` (the same partition used by the force step and by
/// collision detection, ARCHITECTURE.md §5). The math runs in `u64` so it cannot
/// overflow on 32-bit targets at extreme particle counts; `w >= 1` is ensured
/// by [`Sim::new`]'s clamp.
fn chunk_bounds(n: usize, w: usize) -> Vec<(usize, usize)> {
    let (n_u, w_u) = (n as u64, w as u64);
    (0..w)
        .map(|k| {
            let k_u = k as u64;
            ((k_u * n_u / w_u) as usize, ((k_u + 1) * n_u / w_u) as usize)
        })
        .collect()
}

/// Read-only inputs shared by every force chunk in one tick: the particles,
/// the rebuilt spatial hash, the attraction matrix, and the scalar Particle
/// Life parameters (all computed once per tick in [`Sim::forces`]). One context
/// is built per tick and borrowed (disjointly from the chunk accumulators) by
/// all spawned tasks, so each chunk runs the identical body via
/// [`ForceContext::accumulate_chunk`].
#[derive(Clone, Copy)]
struct ForceContext<'a> {
    particles: &'a [Particle],
    hash: &'a SpatialHash,
    attraction: &'a [Vec<f32>],
    x_size: f32,
    y_size: f32,
    force_scale: f32,
    /// Rest distance / repulsion boundary (below it every pair repels).
    min_radius: f32,
    /// `max_radius²` — the squared-range early-out skips the sqrt for pairs
    /// at or beyond the reach (the tent is 0 there anyway).
    max_radius2: f32,
    /// `max_radius` — after the `sqrt`, `d` can round up to exactly this even
    /// when `d2 < max_radius2`; such pairs are skipped so the tent's boundary
    /// factor (which can round far from 0 on narrow tents) never applies.
    max_radius: f32,
    /// Tent peak distance `(min_radius + max_radius) * 0.5`.
    mid: f32,
    /// `2 / (max_radius - min_radius)` — tent slope.
    inv_half_range: f32,
    /// Universal short-range repulsion strength.
    repel: f32,
}

impl ForceContext<'_> {
    /// Accumulate the force pairs for outer indices `i ∈ [lo, hi)` into `acc`
    /// (zeroed first). This is the unit of parallel work in [`Sim::forces`]:
    /// each chunk writes a disjoint buffer, so executing the chunks in
    /// parallel vs. in a serial `for k in 0..W` loop is bit-identical.
    ///
    /// The per-pair body is exactly the canonical serial body — same
    /// `wrap_delta`, distance, attraction lookup, magnitude, and
    /// equal-and-opposite updates. The `sqrt` is skipped for pairs beyond the
    /// squared range or coincident (no direction), which changes no accumulator
    /// value. Note there is **no `attraction == 0` sqrt-skip**: below
    /// `min_radius` the universal repulsion acts regardless of `attraction`,
    /// so an `a == 0` pair still repels (plan.md §1.4).
    fn accumulate_chunk(&self, acc: &mut [(f32, f32)], lo: usize, hi: usize) {
        acc.fill((0.0, 0.0));
        self.hash
            .for_each_pair_in_range(self.particles, lo, hi, |i, j| {
                let dx = wrap_delta(self.particles[j].x - self.particles[i].x, self.x_size);
                let dy = wrap_delta(self.particles[j].y - self.particles[i].y, self.y_size);
                let d2 = dx * dx + dy * dy;
                if d2 >= self.max_radius2 {
                    return; // at/beyond the reach — magnitude is 0, skip the sqrt
                }
                if d2 == 0.0 {
                    return; // coincident particles: no direction, no force
                }
                let ci = self.particles[i].color_index as usize;
                let cj = self.particles[j].color_index as usize;
                let a = self.attraction[ci][cj];
                let d = d2.sqrt();
                if d >= self.max_radius {
                    // `d2 < max_radius2` but the f32 `sqrt` rounded `d` up to
                    // exactly `max_radius`: the tent is 0 there, and on a
                    // narrow tent the boundary factor `1 - |d - mid|·inv` can
                    // round far from 0 (even negative) — skip it (bit-identical
                    // to before for configs whose boundary factor is exactly
                    // 0.0, which is all shipped configs and the golden).
                    return;
                }
                let raw = force_magnitude_particle_life(
                    a,
                    d,
                    self.min_radius,
                    self.mid,
                    self.inv_half_range,
                    self.repel,
                );
                let m = raw * self.force_scale;
                if m == 0.0 {
                    // Exact no-op magnitudes only: `force_scale == 0.0`, or a
                    // factor that rounds to exactly 0 (`a == 0` in the tent
                    // region; the repel branch's `d/min_radius - 1` at
                    // `d == min_radius`). `m`'s sign is deterministic — repel
                    // is `repel * (d/min_radius - 1)` with `d < min_radius`
                    // (negative), and the tent factor
                    // `1 - |d - mid|·inv_half_range` is within ~1 ulp of
                    // non-negative for `d < max_radius` on well-separated
                    // radii (the boundary itself is skipped above). On a
                    // degenerate narrow tent (min_radius within ~2^-22
                    // relative of max_radius) `mid`/`inv_half_range` round so
                    // coarsely that the factor can go negative in a band just
                    // below the reach — deterministic, and only where the
                    // force is meant to be ~0; no sign guard is needed
                    // (plan.md §1.4).
                    return;
                }
                let inv = 1.0 / d;
                let (ux, uy) = (dx * inv, dy * inv);
                acc[i].0 += ux * m;
                acc[i].1 += uy * m;
                acc[j].0 -= ux * m;
                acc[j].1 -= uy * m;
            });
    }
}

// ---------------------------------------------------------------------------
// Spatial hash (uniform grid)
// ---------------------------------------------------------------------------

/// Uniform spatial hash over the toroidal grid. Cell size covers the largest
/// force cutoff, so every interacting pair shares a 3×3 cell block.
///
/// Layout: a flat counting-sort structure (`counts` + prefix-summed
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
    /// Per-cell list of the 9 wrapped neighbor flat cell indices (self
    /// included), in the exact 3×3 scan order (`dy` outer −1..=1, `dx` inner
    /// −1..=1) used by [`SpatialHash::for_each_pair_in_range`]. Rebuilt only
    /// when the grid dimensions change, so the per-particle pair scan does
    /// **no** `rem_euclid` (or per-particle cell math) — it just walks
    /// `neighbors[cell*9 .. cell*9+9]`. Pure index bookkeeping: the visited
    /// cell sequence is identical to the old per-neighbor `rem_euclid`
    /// computation, so the pair order — and therefore the f32 accumulation
    /// order — is unchanged.
    neighbors: Vec<u32>,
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
            self.rebuild_neighbors();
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

    /// Recompute `neighbors` for the current `nx`/`ny` (called only when the
    /// grid dimensions change). Cell `c`'s 9 entries are its wrapped
    /// 3×3 neighborhood in the scan order of [`SpatialHash::for_each_pair_in_range`]:
    /// `(cy−1, cx−1), (cy−1, cx), …, (cy+1, cx+1)` — exactly the cells the old
    /// per-neighbor `rem_euclid` produced, so the pair sequence is unchanged.
    fn rebuild_neighbors(&mut self) {
        let nx = self.nx as usize;
        let ny = self.ny as usize;
        self.neighbors.resize(nx * ny * 9, 0);
        for cy in 0..ny {
            for cx in 0..nx {
                let base = (cy * nx + cx) * 9;
                let mut k = 0;
                for dy in -1i64..=1 {
                    for dx in -1i64..=1 {
                        let ncx = (cx as i64 + dx).rem_euclid(nx as i64) as usize;
                        let ncy = (cy as i64 + dy).rem_euclid(ny as i64) as usize;
                        self.neighbors[base + k] = (ncy * nx + ncx) as u32;
                        k += 1;
                    }
                }
            }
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
    ///
    /// Production code (forces, collide) always uses the range variant so it
    /// can run chunked in parallel; this whole-range convenience is test-only.
    #[cfg(test)]
    fn for_each_pair<'a>(&'a self, particles: &'a [Particle], f: impl FnMut(usize, usize)) {
        self.for_each_pair_in_range(particles, 0, particles.len(), f);
    }

    /// Like [`SpatialHash::for_each_pair`], but only for outer indices
    /// `i ∈ [lo, hi)` — the pairs whose smaller index belongs to the chunk.
    /// Pair order within the chunk is identical to [`SpatialHash::for_each_pair`]
    /// restricted to that outer range. The `j > i` guard is what assigns each
    /// pair to the chunk of its smaller index and must not be dropped.
    fn for_each_pair_in_range<'a>(
        &'a self,
        particles: &'a [Particle],
        lo: usize,
        hi: usize,
        mut f: impl FnMut(usize, usize),
    ) {
        if self.nx < 3 || self.ny < 3 {
            for i in lo..hi {
                for j in (i + 1)..particles.len() {
                    f(i, j);
                }
            }
            return;
        }
        for (i, _) in particles.iter().enumerate().take(hi).skip(lo) {
            // The particle's flat cell was computed during `rebuild` (this
            // tick's positions; `for_each_pair_in_range` is only called after
            // a rebuild) — no per-particle division here. `neighbors` was
            // rebuilt when the grid changed, so `cell * 9` is in bounds.
            let cell = self.cells[i] as usize;
            for &ncell in &self.neighbors[cell * 9..cell * 9 + 9] {
                let cell = ncell as usize;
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
        // rem_euclid rounding edge: a true remainder just below `size` (here
        // -3.1e-6 mod 100 = 99.999997) rounds up to exactly `size`; the clamp
        // maps it to 0.0 — the same torus point (plan.md §1.5 deviation).
        assert_eq!(wrap_pos(-0.0000031, 100.0), 0.0);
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
    fn force_magnitude_particle_life_cases() {
        let (min, max) = (20.0f32, 80.0f32);
        let mid = (min + max) * 0.5; // 50.0
        let inv_half_range = 2.0 / (max - min); // 2/60
        // Repulsion region: -repel at d=0, rising linearly to 0 at d=min_radius.
        assert_eq!(
            force_magnitude_particle_life(1.0, 0.0, min, mid, inv_half_range, 1.0),
            -1.0
        );
        assert_eq!(
            force_magnitude_particle_life(1.0, min * 0.5, min, mid, inv_half_range, 1.0),
            -0.5
        );
        // Monotonic: repulsion weakens as d grows toward min_radius.
        let f0 = force_magnitude_particle_life(1.0, 0.0, min, mid, inv_half_range, 1.0);
        let f5 = force_magnitude_particle_life(1.0, 5.0, min, mid, inv_half_range, 1.0);
        let f15 = force_magnitude_particle_life(1.0, 15.0, min, mid, inv_half_range, 1.0);
        assert!(f0 < f5 && f5 < f15 && f15 < 0.0, "{f0} < {f5} < {f15} < 0");
        // repel scales the whole branch (repel = 2 -> -2 at d=0).
        assert_eq!(
            force_magnitude_particle_life(1.0, 0.0, min, mid, inv_half_range, 2.0),
            -2.0
        );
        // Tent: peak `attraction` at d=mid (exact), ~0 at both ends (the ends
        // are 0 up to f32 rounding of `|d - mid| * inv_half_range` — the
        // `d >= max_radius` boundary is skipped by the squared early-out in the
        // pair body, so only the d == min_radius seam is ever evaluated).
        assert_eq!(
            force_magnitude_particle_life(0.5, mid, min, mid, inv_half_range, 1.0),
            0.5
        );
        assert!(
            force_magnitude_particle_life(0.5, min, min, mid, inv_half_range, 1.0).abs() < 1e-6
        );
        assert!(
            force_magnitude_particle_life(0.5, max, min, mid, inv_half_range, 1.0).abs() < 1e-6
        );
        // The tent factor is symmetric about mid.
        let up = force_magnitude_particle_life(0.5, mid - 10.0, min, mid, inv_half_range, 1.0);
        let down = force_magnitude_particle_life(0.5, mid + 10.0, min, mid, inv_half_range, 1.0);
        assert!((up - down).abs() < 1e-6, "{up} vs {down}");
        // Negative attraction inverts the tent (repulsion region is unaffected).
        assert!(force_magnitude_particle_life(-0.5, mid, min, mid, inv_half_range, 1.0) < 0.0);
        // `a == 0` still repels below min_radius (the key behavioral difference
        // from the old linear model), and is exactly 0 in the tent region.
        assert_eq!(
            force_magnitude_particle_life(0.0, 5.0, min, mid, inv_half_range, 1.0),
            -0.75
        ); // 5/20 - 1 == -0.75 exactly
        assert_eq!(
            force_magnitude_particle_life(0.0, 30.0, min, mid, inv_half_range, 1.0),
            0.0
        );
    }

    #[test]
    fn negative_force_scale_inverts_forces() {
        // `force_scale` is only validated as finite (config.rs), so a negative
        // value is a legal config that inverts every force. Regression guard
        // for the Particle Life magnitude: the pair body must not drop
        // inverted-force pairs (their magnitude has the opposite sign of the
        // attraction). attraction 0.5 with force_scale -1 must push the
        // particles apart, mirroring the plain attraction (force_scale 1,
        // attraction -0.5). The pair sits at distance 30 — inside the tent
        // (min_radius 20 < 30 < max_radius 80), so the attraction governs
        // (below min_radius the universal repulsion would dominate instead).
        let toml = |fs: f32| {
            format!(
                "x_size = 100\ny_size = 100\ninitial_speed = 0.0\nforce_scale = {fs}\n\n\
                 [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n\n\
                 [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#ff0000\"\nattraction = 0.5\n"
            )
        };
        let dx = |fs: f32| {
            let mut sim = Sim::new(test_config(&toml(fs)), 1);
            sim.particles[0].x = 10.0;
            sim.particles[0].y = 50.0;
            sim.particles[1].x = 40.0;
            sim.particles[1].y = 50.0; // distance 30: in the tent region
            let sep = sim.particles[1].x - sim.particles[0].x;
            sim.tick();
            (sim.particles[1].x - sim.particles[0].x) - sep
        };
        // positive scale: attraction pulls them together (separation shrinks)
        assert!(
            dx(1.0) < 0.0,
            "attraction with force_scale 1 should shrink separation"
        );
        // negative scale: the same attraction now pushes them apart
        assert!(
            dx(-1.0) > 0.0,
            "force_scale -1 should invert the force (separation grows)"
        );
        // and the two are equal-and-opposite in magnitude
        assert!(
            (dx(1.0) + dx(-1.0)).abs() < 1e-6,
            "inverted force must be equal and opposite"
        );
    }

    // --- initial placement -------------------------------------------------

    #[test]
    fn new_places_expected_particles() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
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
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 2.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.tick();
        // 1 immortal source particle + 2 emitted.
        assert_eq!(sim.particles.len(), 3);
        assert!(sim.particles.iter().all(|p| p.color_index == 0));
        assert_eq!(sim.particles.iter().filter(|p| p.is_source).count(), 1);
        sim.tick();
        assert_eq!(sim.particles.len(), 5);
    }

    #[test]
    fn emission_accumulates_fractional_rate() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 0.5\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.tick();
        assert_eq!(sim.particles.len(), 1); // just the source; acc 0.5, floor 0
        sim.tick();
        assert_eq!(sim.particles.len(), 2); // acc 1.0 -> emit 1
        sim.tick();
        assert_eq!(sim.particles.len(), 2); // acc 0.5 again
        sim.tick();
        assert_eq!(sim.particles.len(), 3);
    }

    // --- forces ------------------------------------------------------------

    #[test]
    fn attraction_points_toward_each_other() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n\n\
             [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#ff0000\"\nattraction = 1.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        // Distance 30: inside the tent (min_radius 20 < 30 < max_radius 80),
        // so the positive attraction governs (below min_radius the universal
        // repulsion would push them apart instead).
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 40.0;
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
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n\n\
             [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#ff0000\"\nattraction = -1.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        // Distance 30 (tent region): a negative attraction repels.
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 40.0;
        sim.particles[1].y = 10.0;
        sim.tick();
        assert!(sim.particles[0].vx < 0.0, "p0 vx = {}", sim.particles[0].vx);
        assert!(sim.particles[1].vx > 0.0, "p1 vx = {}", sim.particles[1].vx);
    }

    #[test]
    fn self_pair_never_forces_itself() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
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

    #[test]
    fn zero_attraction_pair_still_repels_below_min_radius() {
        // No attraction rule at all: below `min_radius` the universal
        // repulsion acts regardless of `attraction` (the key behavioral
        // difference of the Particle Life model, plan.md §1.4). Beyond
        // `min_radius` (the tent region) an `a == 0` pair is inert.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 50.0;
        sim.particles[1].x = 15.0; // distance 5 < min_radius 20
        sim.particles[1].y = 50.0;
        sim.tick();
        assert!(sim.particles[0].vx < 0.0, "p0 vx = {}", sim.particles[0].vx);
        assert!(sim.particles[1].vx > 0.0, "p1 vx = {}", sim.particles[1].vx);
        // Equal-and-opposite holds exactly (same magnitude, opposite sign).
        assert_eq!(sim.particles[0].vx, -sim.particles[1].vx);

        // Distance 30 (tent region): a == 0 -> m == 0.0 exactly -> no force.
        let cfg2 = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n",
        );
        let mut sim2 = Sim::new(cfg2, 1);
        sim2.particles[0].x = 10.0;
        sim2.particles[0].y = 50.0;
        sim2.particles[1].x = 40.0;
        sim2.particles[1].y = 50.0;
        sim2.tick();
        assert_eq!(sim2.particles[0].vx, 0.0);
        assert_eq!(sim2.particles[1].vx, 0.0);
    }

    #[test]
    fn friction_damps_velocity_before_integration() {
        // Two particles 90 apart (> max_radius 80): no force acts, so velocity
        // changes only by friction. friction = 0.5 -> v *= 0.5 each tick,
        // applied BEFORE the position update (`v *= 1-friction; pos += v*dt`,
        // plan.md §1.4), so the position advance uses the damped velocity.
        let cfg = test_config(
            "x_size = 200\ny_size = 200\nfriction = 0.5\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 50.0;
        sim.particles[1].x = 100.0;
        sim.particles[1].y = 50.0;
        sim.particles[0].vx = 8.0;
        sim.tick();
        assert_eq!(sim.particles[0].vx, 4.0); // 8 * 0.5, exact
        assert_eq!(sim.particles[0].x, 10.0 + 4.0 * 0.1); // damped velocity used
        sim.tick();
        assert_eq!(sim.particles[0].vx, 2.0); // 4 * 0.5, exact

        // friction = 0 -> no damping.
        let cfg0 = test_config(
            "x_size = 200\ny_size = 200\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n",
        );
        let mut sim0 = Sim::new(cfg0, 1);
        sim0.particles[0].x = 10.0;
        sim0.particles[0].y = 50.0;
        sim0.particles[1].x = 100.0;
        sim0.particles[1].y = 50.0;
        sim0.particles[0].vx = 8.0;
        sim0.tick();
        assert_eq!(sim0.particles[0].vx, 8.0);

        // friction = 1 -> full stop after one tick (degenerate but legal).
        let cfg1 = test_config(
            "x_size = 200\ny_size = 200\nfriction = 1.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n",
        );
        let mut sim1 = Sim::new(cfg1, 1);
        sim1.particles[0].x = 10.0;
        sim1.particles[0].y = 50.0;
        sim1.particles[1].x = 100.0;
        sim1.particles[1].y = 50.0;
        sim1.particles[0].vx = 8.0;
        sim1.tick();
        assert_eq!(sim1.particles[0].vx, 0.0);
    }

    #[test]
    fn force_applies_mass_scaled_inertia() {
        // Newton's second law in the force step: `a = F/m`, so a heavier
        // particle is pushed less. A red (m = 2) + green (m = 1) attracting
        // pair at rest in the tent region: both feel the same |F|, so after
        // one tick the light particle's speed is exactly twice the heavy's,
        // and the mass-weighted momentum stays zero (equal-and-opposite
        // impulses: `m_h·(F/m_h)·dt = F·dt`, `m_l·(F/m_l)·dt = -F·dt`).
        let cfg = test_config(
            "x_size = 100\ny_size = 100\ndt = 1.0\nfriction = 0.0\nrepel = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\nmass = 2.0\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 1\n\n\
             [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#00ff00\"\nattraction = 1.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0; // red, heavy
        sim.particles[0].y = 50.0;
        sim.particles[1].x = 40.0; // green, light (distance 30: tent region)
        sim.particles[1].y = 50.0;
        sim.tick();
        let (h, l) = (&sim.particles[0], &sim.particles[1]);
        let speed_h = (h.vx * h.vx + h.vy * h.vy).sqrt();
        let speed_l = (l.vx * l.vx + l.vy * l.vy).sqrt();
        assert!(speed_l > speed_h, "light {speed_l} vs heavy {speed_h}");
        assert!(
            (speed_l - 2.0 * speed_h).abs() < 1e-4,
            "light must be pushed twice as hard: {speed_l} vs {speed_h}"
        );
        // Mass-weighted momentum ~ 0 (exact for a single pair; tolerance guards
        // against future drift of the accumulated-force rounding).
        let p = 2.0 * h.vx + 1.0 * l.vx;
        let p_y = 2.0 * h.vy + 1.0 * l.vy;
        assert!(p.abs() < 1e-4, "x momentum {p}");
        assert!(p_y.abs() < 1e-4, "y momentum {p_y}");
    }

    // --- random initial / emitted velocities (initial_speed) ----------------

    #[test]
    fn random_velocity_helper_magnitude_and_direction() {
        // Magnitude stays in [0, max_speed]; direction is a unit-ish vector
        // (|v| == speed up to the normalization's f32 rounding).
        let mut rng = Rng::new(7);
        let mut any_fast = false;
        for _ in 0..256 {
            let (vx, vy) = random_velocity(&mut rng, 5.0);
            let speed = (vx * vx + vy * vy).sqrt();
            assert!(speed <= 5.0, "|v| {speed} exceeds max_speed 5");
            any_fast |= speed > 2.0;
        }
        assert!(any_fast, "256 draws must include some |v| > 2");

        // max_speed <= 0 returns zero WITHOUT consuming the Rng: two Rngs
        // seeded identically diverge only if the zero-draw consumed state.
        let mut a = Rng::new(1);
        let mut b = Rng::new(1);
        assert_eq!(random_velocity(&mut a, 0.0), (0.0, 0.0));
        let va = a.range(0.0, 1.0);
        let vb = b.range(0.0, 1.0);
        assert_eq!(va, vb, "zero max_speed must not consume the Rng");
    }

    #[test]
    fn initial_placement_has_random_velocities() {
        // With initial_speed > 0 every placed particle gets a random velocity
        // in [0, initial_speed]; with 0 they all start at rest.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 10.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 8\n",
        );
        let sim = Sim::new(cfg, 42);
        assert_eq!(sim.particles.len(), 8);
        let mut any_moving = false;
        for p in &sim.particles {
            let speed = (p.vx * p.vx + p.vy * p.vy).sqrt();
            assert!(speed <= 10.0, "|v| {speed} exceeds initial_speed");
            assert!(p.vx.is_finite() && p.vy.is_finite());
            any_moving |= speed > 0.0;
        }
        assert!(any_moving, "some particle must actually move");

        // initial_speed = 0 -> all at rest (the pre-feature behavior).
        let cfg0 = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 8\n",
        );
        let sim0 = Sim::new(cfg0, 42);
        assert!(sim0.particles.iter().all(|p| p.vx == 0.0 && p.vy == 0.0));
    }

    #[test]
    fn emission_spawns_with_random_velocity() {
        // A source-emitted particle gets the same random velocity treatment.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 10.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 2.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.emit(); // check immediately: a full tick would let collide zero the
        // coincident spawns' velocities (stop + separate)
        // 1 immortal source (at rest) + 2 emitted.
        assert_eq!(sim.particles.len(), 3);
        assert_eq!(sim.particles.iter().filter(|p| p.is_source).count(), 1);
        let mut any_moving = false;
        for p in &sim.particles {
            let speed = (p.vx * p.vx + p.vy * p.vy).sqrt();
            assert!(speed <= 10.0, "|v| {speed} exceeds initial_speed");
            any_moving |= speed > 0.0;
        }
        assert!(any_moving, "emitted particle must move");

        // initial_speed = 0 -> emitted particles start at rest.
        let cfg0 = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 2.0\n",
        );
        let mut sim0 = Sim::new(cfg0, 1);
        sim0.emit();
        assert!(sim0.particles.iter().all(|p| p.vx == 0.0 && p.vy == 0.0));
    }

    #[test]
    fn emitted_particle_is_inert_in_its_birth_tick() {
        // With the default `spawn_grace = 1`, an emitted particle is born with
        // `age 0` and cannot be a center or partner in the tick it is born —
        // the 1-tick "source-spawn grace" (plan.md, age gate). A source
        // emitting A into an exhaustive death rule `A -> ∅`: the emitted A
        // survives its birth tick (inert) and is consumed the next tick.
        // Without the grace the count after tick 1 would be 0.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 1.0\n\n\
             [[particles-transformations]]\nproducts = []\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.tick();
        // Tick 1: the source emitted one A (id 1); it is inert this tick
        // (age 0 < 1), so it survives. 1 source + 1 emitted.
        assert_eq!(
            sim.particles.len(),
            2,
            "emitted A must survive its birth tick"
        );
        assert!(sim.particles.iter().all(|p| p.is_source || p.id == 1));
        // Tick 2: the tick-1 A (id 1) is now mature (age 1) and the death
        // rule consumes it; the tick-2 emission (id 2) is inert and survives.
        // The id jump pins that it is the *old* A that died, not the count
        // (the source keeps emitting at rate 1).
        sim.tick();
        assert_eq!(sim.particles.len(), 2);
        assert_eq!(
            sim.particles[1].id, 2,
            "the birth-tick A must be consumed the next tick; the survivor is the tick-2 emission"
        );
        // Tick 3: same pattern — id 2 consumed, id 3 survives.
        sim.tick();
        assert_eq!(sim.particles[1].id, 3);
        assert!(sim.particles[0].is_source);
    }

    #[test]
    fn emission_spawns_with_spawn_radius_jitter() {
        // `spawn_radius = 10` jitters each spawn by a uniform square
        // `(dx, dy) ∈ [-10, 10)²`, torus-wrapped, so a batch is not a
        // coincident stack at the source. `initial_speed = 0` keeps the
        // emitted particle at rest, so its position is exactly the jittered
        // spawn point (no velocity drift before we look).
        let cfg = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 1.0\nspawn_radius = 10.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.emit();
        assert_eq!(sim.particles.len(), 2);
        let p = &sim.particles[1];
        // Within `spawn_radius` of the source (torus-tolerant), and not
        // exactly on it (a fixed seed, so this is deterministic).
        let dx = wrap_delta(p.x - 50.0, 100.0);
        let dy = wrap_delta(p.y - 50.0, 100.0);
        assert!(
            dx.abs() < 10.0 && dy.abs() < 10.0,
            "jitter out of range: dx = {dx}, dy = {dy}"
        );
        assert!(
            dx != 0.0 || dy != 0.0,
            "spawn_radius > 0 must move the spawn off the source"
        );

        // `spawn_radius = 0` (and omitted) spawns exactly at the source.
        let cfg0 = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 1.0\nspawn_radius = 0.0\n",
        );
        let mut sim0 = Sim::new(cfg0, 1);
        sim0.emit();
        let q = &sim0.particles[1];
        assert_eq!(
            (q.x, q.y),
            (50.0, 50.0),
            "spawn_radius = 0 spawns exactly at the source"
        );
    }

    #[test]
    fn spawn_radius_zero_is_bit_identical_to_omitted() {
        // `spawn_radius = 0` resolves to the same `Source` and draws no extra
        // Rng, so a config that sets it explicitly is bit-identical to the
        // same config omitting it — across ticks, including a death rule
        // consuming the emissions.
        let omitted = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 1.0\n\n\
             [[particles-transformations]]\nproducts = []\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n",
        );
        let explicit_zero = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 1.0\nspawn_radius = 0.0\n\n\
             [[particles-transformations]]\nproducts = []\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n",
        );
        let mut sim_a = Sim::new(omitted, 1);
        let mut sim_b = Sim::new(explicit_zero, 1);
        for _ in 0..4 {
            sim_a.tick();
            sim_b.tick();
            assert_eq!(
                snapshot(&sim_a),
                snapshot(&sim_b),
                "spawn_radius = 0 must be bit-identical to omitted"
            );
        }
    }

    #[test]
    fn spawn_radius_consumes_no_rng_when_zero() {
        // `spawn_radius == 0` draws no jitter samples (`initial_speed = 0`
        // also draws no velocity samples), so `emit` leaves the Rng untouched
        // — the opt-in draw is pinned. With `spawn_radius > 0` it consumes
        // exactly the two jitter draws per emitted particle.
        let cfg_zero = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 2.0\nspawn_radius = 0.0\n",
        );
        let mut sim = Sim::new(cfg_zero, 1);
        let before = sim.rng.clone();
        sim.emit();
        assert!(sim.rng == before, "spawn_radius = 0 must consume no Rng");

        let cfg_jitter = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 2.0\nspawn_radius = 10.0\n",
        );
        let mut sim = Sim::new(cfg_jitter, 1);
        let before = sim.rng.clone();
        sim.emit();
        assert!(
            sim.rng != before,
            "spawn_radius > 0 must draw the jitter samples"
        );
    }

    // --- configurable spawn grace (plan.md) --------------------------------

    #[test]
    fn spawned_particle_waits_spawn_grace_ticks() {
        // `spawn_grace = 8` with a rate-1 source feeding a death rule: the
        // first emission (id 1) stays alive for 8 ticks (born tick 1, first
        // eligible tick 1 + 8 = 9) and is consumed by the 9th tick — the
        // population accumulates to 8 A's, then the oldest dies on schedule
        // (pins the `T + spawn_grace` boundary).
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\nspawn_grace = 8\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 1.0\n\n\
             [[particles-transformations]]\nproducts = []\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n",
        );
        let mut sim = Sim::new(cfg, 1);
        for _ in 0..8 {
            sim.tick();
        }
        // After 8 ticks: source + 8 emissions (ids 1..=8), the first still
        // alive — during tick 8's transform its age is 7 < 8.
        let ids: Vec<u64> = sim
            .particles
            .iter()
            .filter(|p| !p.is_source)
            .map(|p| p.id)
            .collect();
        assert_eq!(ids, (1..=8).collect::<Vec<u64>>(), "all 8 emissions alive");
        // Tick 9: the first emission's age hit 8 -> consumed; id 9 is born.
        sim.tick();
        let ids: Vec<u64> = sim
            .particles
            .iter()
            .filter(|p| !p.is_source)
            .map(|p| p.id)
            .collect();
        assert_eq!(
            ids,
            (2..=9).collect::<Vec<u64>>(),
            "the oldest A must be consumed exactly when its age hits spawn_grace"
        );
    }

    #[test]
    fn spawn_grace_zero_reacts_in_birth_tick() {
        // `spawn_grace = 0` removes the grace (opt-in): the emitted A has
        // `age 0`, passes the `age >= 0` gate, and the death rule consumes it
        // in its birth tick — after one tick only the source remains.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\nspawn_grace = 0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 1.0\n\n\
             [[particles-transformations]]\nproducts = []\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.tick();
        assert_eq!(
            sim.particles.len(),
            1,
            "spawn_grace = 0: the emitted A is consumed in its birth tick"
        );
        assert!(sim.particles[0].is_source);
    }

    #[test]
    fn spawn_grace_default_is_bit_identical_to_explicit_one() {
        // Omitted (`spawn_grace` -> default 1) vs explicit `spawn_grace = 1`
        // produce identical state across ticks — including a source feeding a
        // death rule, so the grace path is exercised.
        let omitted = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 1.0\n\n\
             [[particles-transformations]]\nproducts = []\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n",
        );
        let explicit = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\nspawn_grace = 1\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 1.0\n\n\
             [[particles-transformations]]\nproducts = []\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n",
        );
        let mut sim_a = Sim::new(omitted, 1);
        let mut sim_b = Sim::new(explicit, 1);
        for _ in 0..4 {
            sim_a.tick();
            sim_b.tick();
            assert_eq!(
                snapshot(&sim_a),
                snapshot(&sim_b),
                "default spawn_grace = 1 must be bit-identical to explicit"
            );
        }
    }

    #[test]
    fn transform_products_wait_spawn_grace_too() {
        // `A -> B`, `B -> C` with `spawn_grace = 8`: the B produced by the
        // first hop is a newborn (age 0) and must wait 8 ticks before the
        // second hop fires — the chain advances 1 hop per `spawn_grace` ticks
        // (products are gated exactly like emissions).
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\nspawn_grace = 8\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 0\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#00ff00\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 1 }]\ningredients = [{ particle = \"#00ff00\", quantity = 1 }]\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.tick(); // A (mature, age 8) -> B (newborn, age 0)
        assert_eq!(sim.particles.len(), 1);
        assert_eq!(sim.particles[0].color_index, 1, "first hop: A -> B");
        // 7 more ticks (8 total): B is at most 7 ticks old during a transform
        // (age 7 < 8) — the second hop must not have fired.
        for _ in 0..7 {
            sim.tick();
        }
        assert_eq!(sim.particles.len(), 1);
        assert_eq!(
            sim.particles[0].color_index, 1,
            "B must be inert for spawn_grace ticks"
        );
        // The 9th tick: B's age hit 8 -> the second hop fires.
        sim.tick();
        assert_eq!(sim.particles.len(), 1);
        assert_eq!(sim.particles[0].color_index, 2, "second hop: B -> C");
    }

    #[test]
    fn spawn_grace_consumes_no_rng() {
        // The age gate is a deterministic counter: it must add no Rng draws.
        // Two configs with different `spawn_grace` (1 vs 8) and the same seed
        // emit the same particles per tick (same rate, same `random_velocity`
        // draws), and death/`release_speed == 0` firings draw nothing — so the
        // Rng states must stay identical tick after tick even though different
        // particles die.
        let mk = |grace: &str| -> Config {
            test_config(&format!(
                "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\nspawn_grace = {grace}\n\n\
                 [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
                 [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 1.0\n\n\
                 [[particles-transformations]]\nproducts = []\ningredients = [{{ particle = \"#ff0000\", quantity = 1 }}]\n"
            ))
        };
        let mut a = Sim::new(mk("1"), 99);
        let mut b = Sim::new(mk("8"), 99);
        for _ in 0..3 {
            a.tick();
            b.tick();
            assert!(a.rng == b.rng, "the age gate must add no Rng draws");
        }
    }

    // --- mobile sources (source particles) ---------------------------------

    #[test]
    fn source_becomes_a_particle_with_config_velocity() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#00ff00\"\nx = 50.0\ny = 60.0\nrate = 1.0\nvx = 3.5\nvy = -2.0\n",
        );
        let sim = Sim::new(cfg, 1);
        assert_eq!(sim.particles.len(), 3);
        // The source is an immortal particle placed after the initial ones:
        // exact config position (wrapped) and exact config velocity.
        let src = &sim.particles[2];
        assert!(src.is_source);
        assert_eq!(src.color_index, 1);
        assert_eq!((src.x, src.y), (50.0, 60.0));
        assert_eq!((src.vx, src.vy), (3.5, -2.0));
        assert_eq!(sim.source_indices, vec![2]);
        assert!(sim.particles[..2].iter().all(|p| !p.is_source));
    }

    #[test]
    fn multiple_sources_each_get_an_immortal_particle() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 10.0\ny = 10.0\nrate = 1.0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 90.0\ny = 90.0\nrate = 2.0\n",
        );
        let sim = Sim::new(cfg, 1);
        assert_eq!(sim.particles.len(), 3);
        assert_eq!(sim.source_indices, vec![1, 2]);
        assert!(sim.particles[1..].iter().all(|p| p.is_source));
        assert_eq!(sim.particles[1].x, 10.0);
        assert_eq!(sim.particles[2].x, 90.0);
    }

    #[test]
    fn source_particle_is_pushed_by_forces() {
        // A green source and a red mortal attract: the source accelerates
        // toward the mortal like any other particle.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nfriction = 0.0\nrepel = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#00ff00\"\nx = 40.0\ny = 10.0\nrate = 0.0\n\n\
             [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#00ff00\"\nattraction = 1.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0; // red mortal at (10,10); source at (40,10)
        sim.particles[0].y = 10.0;
        sim.forces();
        let src = sim.particles.iter().find(|p| p.is_source).unwrap();
        let red = sim.particles.iter().find(|p| !p.is_source).unwrap();
        assert!(src.vx < 0.0, "source pulled toward red: vx = {}", src.vx);
        assert!(red.vx > 0.0, "red pulled toward source: vx = {}", red.vx);
        assert_eq!(src.vy, 0.0);
    }

    #[test]
    fn source_moves_with_config_velocity_and_emits_from_where_it_is() {
        // dt = 1.0, vx = 10 -> the source moves +10 per tick; each tick's
        // emission happens at the source's position at the start of that tick.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\ndt = 1.0\nfriction = 0.0\nrepel = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 1.0\nvx = 10.0\nvy = 0.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.tick(); // emits at (50,50); source integrates to (60,50)
        sim.tick(); // emits at (60,50); source integrates to (70,50)
        let source = sim.particles.iter().find(|p| p.is_source).unwrap();
        assert_eq!(source.x, 70.0);
        let emitted: Vec<&Particle> = sim.particles.iter().filter(|p| !p.is_source).collect();
        assert_eq!(emitted.len(), 2);
        assert_eq!(emitted[0].x, 50.0); // spawned at the source's old position
        assert_eq!(emitted[1].x, 60.0); // spawned at the source's moved position
    }

    #[test]
    fn transform_never_consumes_sources() {
        // Two mortal reds next to the red source; the exhaustive death rule
        // consumes both mortals and would consume the source on its next
        // center if sources weren't excluded from selection. The source must
        // survive, and `compact_dead` must shift its index to 0.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 0.0\n\n\
             [[particles-transformations]]\nproducts = []\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n",
        );
        let mut sim = Sim::new(cfg, 1);
        // Put everything on one line, mutually within the default radius (20):
        // the source is index 2, after the two mortals.
        for (i, p) in sim.particles.iter_mut().enumerate() {
            p.x = 10.0 + i as f32 * 4.0;
            p.y = 10.0;
        }
        sim.transform();
        assert_eq!(sim.particles.len(), 1, "only the source should remain");
        assert!(sim.particles[0].is_source);
        assert_eq!(sim.source_indices, vec![0]);
    }

    #[test]
    fn source_indices_fixup_with_multiple_sources_after_removals() {
        // Two red sources with four red mortals before them; the exhaustive
        // death rule consumes every mortal, so both source indices shift
        // down. (Sources are appended consecutively and nothing is ever
        // inserted between them, so a removal can never land *between* two
        // sources — the fixup subtracts the dead-before count, which is exact
        // because sources are never dead.)
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 4\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 10.0\ny = 10.0\nrate = 1.0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 90.0\ny = 90.0\nrate = 1.0\n\n\
             [[particles-transformations]]\nproducts = []\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n",
        );
        let mut sim = Sim::new(cfg, 1);
        assert_eq!(sim.source_indices, vec![4, 5]);
        // Mortals (indices 0..4) within the default radius (20) of each other;
        // the sources stay at their config positions.
        for (i, p) in sim.particles.iter_mut().enumerate() {
            if !p.is_source {
                p.x = 10.0 + i as f32 * 3.0;
                p.y = 10.0;
            }
        }
        sim.transform();
        // All four mortals consumed (the red sources are skipped); both
        // sources survive, now at the front.
        assert_eq!(sim.particles.len(), 2);
        assert!(sim.particles.iter().all(|p| p.is_source));
        assert_eq!(sim.source_indices, vec![0, 1]);
        // Emission still spawns from the sources' live positions.
        sim.emit();
        let emitted: Vec<&Particle> = sim.particles.iter().filter(|p| !p.is_source).collect();
        assert_eq!(emitted.len(), 2);
        assert_eq!(emitted[0].x, 10.0);
        assert_eq!(emitted[1].x, 90.0);
    }

    #[test]
    fn blast_can_kick_a_source_but_not_consume_it() {
        // A single-product rule with release_speed: the blast pushes the
        // product and its lowest-index neighbor within blast_radius apart. If
        // that neighbor is a source, the source is kicked (it's a particle —
        // it interacts) but survives, and source_indices stays consistent.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 1\n\n\
             [[sources]]\nparticle = \"#00ff00\"\nx = 12.0\ny = 10.0\nrate = 0.0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#ff0000\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\nrelease_speed = 2.0\nblast_radius = 10.0\nradius = 5.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        // Red mortal at (10,10); green mortal far away at (70,10); the green
        // source is index 2 at its config position (12,10).
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 70.0;
        sim.particles[1].y = 10.0;
        assert_eq!(sim.source_indices, vec![2]);
        sim.transform();
        // The rule consumes the red mortal and spawns the product at its
        // centroid (10,10); the blast kicks the lowest-index neighbor within
        // 10 — the source at (12,10) (index 1 after the removal). The green
        // mortal at (70,10) is out of reach.
        assert_eq!(sim.particles.len(), 3);
        let src = sim.particles.iter().find(|p| p.is_source).unwrap();
        assert_eq!(src.id, 2, "the same immortal source survives");
        let kick = (src.vx * src.vx + src.vy * src.vy).sqrt();
        assert!(
            kick > 0.0,
            "the source must have been kicked, kick = {kick}"
        );
        assert_eq!(sim.source_indices, vec![1]);
    }

    #[test]
    fn source_velocities_are_not_part_of_the_rng_stream() {
        // Source placement draws no Rng: a config with sources has the same
        // placement sequence as the identical config without the source (the
        // initial particles are placed from the same stream).
        let with_source = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 10.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 3\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 0.0\nvx = 2.0\nvy = -1.0\n",
        );
        let without_source = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 10.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 3\n",
        );
        let a = Sim::new(with_source, 42);
        let b = Sim::new(without_source, 42);
        // First three particles (the initial placement) must be identical.
        for (pa, pb) in a.particles.iter().take(3).zip(b.particles.iter().take(3)) {
            assert_eq!((pa.x, pa.y, pa.vx, pa.vy), (pb.x, pb.y, pb.vx, pb.vy));
        }
    }

    // --- collision ---------------------------------------------------------

    #[test]
    fn collision_separates_and_stops() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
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
        // repel = 0 / friction = 0 isolate the transform semantics (see
        // transformation_centroid_respects_the_torus for why).
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }, { particle = \"#00ff00\", quantity = 1 }]\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0; // red
        sim.particles[1].x = 12.0;
        sim.particles[1].y = 10.0; // green, near red (within default radius)
        sim.tick();
        // Collide separates red/green to distance 4 (still within the default
        // radius = min_radius = 20), then the rule fires: red+green consumed,
        // one blue spawned at the centroid.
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
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }, { particle = \"#00ff00\", quantity = 1 }]\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 50.0;
        sim.particles[1].y = 10.0; // distance 40 > radius 20 (default min_radius)
        sim.tick();
        assert_eq!(sim.particles.len(), 2);
        assert!(sim.particles.iter().all(|p| p.color_index != 2));
    }

    // --- invariants & determinism ------------------------------------------

    #[test]
    fn wrap_invariant_holds_after_many_ticks() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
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
        let toml = "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
                    [[particles]]\ncolor = \"#ff0000\"\ncount = 30\n\n\
                    [[particles]]\ncolor = \"#00ff00\"\ncount = 30\n\n\
                    [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 1.5\n\n\
                    [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#00ff00\"\nattraction = 0.7\n\n\
                    [[particles-transformations]]\nproducts = [{ particle = \"#00ff00\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n";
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
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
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

    #[test]
    fn mass_one_is_bit_identical_to_omitted() {
        // The mass feature must be a no-op when every mass is 1.0: `a = F/1 =
        // F` exactly (IEEE), `v_share = P/1 = P/n` and `Δv = I·û/1 = I·û` are
        // the old formulas — so a config that spells out `mass = 1.0` on every
        // color produces byte-identical state to the same config omitting it,
        // across a few ticks (forces, transforms with recoil, sources).
        let base = "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
                    [[particles]]\ncolor = \"#ff0000\"\ncount = 8\n\n\
                    [[particles]]\ncolor = \"#00ff00\"\ncount = 8\n\n\
                    [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
                    [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 2.0\n\n\
                    [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#00ff00\"\nattraction = 0.8\n\n\
                    [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 2 }]\ningredients = [{ particle = \"#ff0000\", quantity = 2 }]\nrelease_speed = 4.0\n";
        let omitted = base.to_string();
        // Spell out `mass = 1.0` on every color (including the zero-count blue
        // product color, so the resolved masses vectors are identical).
        let spelled = base
            .replace(
                "color = \"#ff0000\"\ncount = 8",
                "color = \"#ff0000\"\ncount = 8\nmass = 1.0",
            )
            .replace(
                "color = \"#00ff00\"\ncount = 8",
                "color = \"#00ff00\"\ncount = 8\nmass = 1.0",
            )
            .replace(
                "color = \"#0000ff\"\ncount = 0",
                "color = \"#0000ff\"\ncount = 0\nmass = 1.0",
            );
        let cfg_a = test_config(&omitted);
        let cfg_b = test_config(&spelled);
        let mut a = Sim::new(cfg_a, 4242);
        let mut b = Sim::new(cfg_b, 4242);
        for _ in 0..6 {
            a.tick();
            b.tick();
            assert_eq!(
                snapshot(&a),
                snapshot(&b),
                "mass = 1.0 must be bit-identical to omitted mass"
            );
        }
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
                is_source: false,
                age: 0,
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
                is_source: false,
                age: 0,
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
            is_source: false,
            age: 0,
        });
        particles.push(Particle {
            id: 7,
            color_index: 0,
            x: 99.0,
            y: 5.0,
            vx: 0.0,
            vy: 0.0,
            is_source: false,
            age: 0,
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
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n\n\
             [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#ff0000\"\nattraction = 1.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        // Wrapped distance 24 (tent region: min 20 < 24 < max 80), across the
        // seam — a positive attraction must pull p0 toward p1 (-x).
        sim.particles[0].x = 12.0;
        sim.particles[0].y = 5.0;
        sim.particles[1].x = 88.0; // wrap_delta(76) = -24: 24 units to the left
        sim.particles[1].y = 5.0;
        sim.tick();
        // p1 lies 24 units to the left of p0 across the seam: p0 is pulled -x.
        assert!(sim.particles[0].vx < 0.0, "p0 vx = {}", sim.particles[0].vx);
        assert!(sim.particles[1].vx > 0.0, "p1 vx = {}", sim.particles[1].vx);
    }

    #[test]
    fn collision_separates_across_the_torus_seam() {
        let cfg = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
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
        // repel = 0 / friction = 0 isolate the transform + collide semantics
        // (the universal repulsion of the life-like defaults would push an
        // exactly-touching pair apart before collide, per the new model).
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 2 }]\n",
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
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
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
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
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
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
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
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
             [[sources]]\nparticle = \"#ff0000\"\nx = 100.0\ny = -5.0\nrate = 1.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.emit();
        // The source particle itself is wrapped into the grid…
        assert_eq!(sim.particles.len(), 2);
        let source = &sim.particles[0];
        assert!(source.is_source);
        assert_eq!(source.x, 0.0); // wrap(100) -> 0
        assert_eq!(source.y, 95.0); // wrap(-5) -> 95
        // …and the emitted particle spawns at the source's (wrapped) position.
        let emitted = &sim.particles[1];
        assert!(!emitted.is_source);
        assert_eq!(emitted.x, 0.0);
        assert_eq!(emitted.y, 95.0);
    }

    #[test]
    fn empty_and_single_particle_ticks_do_not_panic() {
        // Empty grid: no particles, no sources.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.tick();
        assert!(sim.particles().is_empty());
        assert_eq!(sim.tick_count(), 1);

        // Single particle with a self-attraction rule and a transform present.
        let cfg2 = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 0\n\n\
             [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#ff0000\"\nattraction = 1.0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#00ff00\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n",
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
        // repel = 0 / friction = 0 isolate the transform semantics (see
        // transformation_centroid_respects_the_torus for why). `radius = 4.0`
        // pins the reaction distance to the old hard-core touch (the default
        // is now `min_radius` = 20, which would swallow the 8-unit "far" pair).
        let toml = "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
                    [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n\n\
                    [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
                    [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 2 }]\nradius = 4.0\n";

        // Both copies within radius (distance exactly 4): the rule fires.
        let mut sim = Sim::new(test_config(toml), 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 14.0;
        sim.particles[1].y = 10.0;
        sim.tick();
        assert_eq!(sim.particles.len(), 1);
        assert_eq!(sim.particles[0].color_index, 1);

        // Beyond radius: the second copy cannot be filled, rule has no effect.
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
    fn transform_radius_defaults_to_min_radius() {
        // `radius` omitted → min_radius (default 20): a pair within 20 reacts,
        // a pair beyond 20 does not. repel = 0 / friction = 0 isolate the
        // transform semantics.
        let toml = "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
                    [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n\n\
                    [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
                    [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 2 }]\n";

        // Distance 10 < min_radius 20: the rule fires.
        let mut sim = Sim::new(test_config(toml), 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 20.0;
        sim.particles[1].y = 10.0;
        sim.tick();
        assert_eq!(sim.particles.len(), 1);
        assert_eq!(sim.particles[0].color_index, 1);

        // Distance 30 > min_radius 20: the rule has no effect.
        let mut sim2 = Sim::new(test_config(toml), 1);
        sim2.particles[0].x = 10.0;
        sim2.particles[0].y = 10.0;
        sim2.particles[1].x = 40.0;
        sim2.particles[1].y = 10.0;
        sim2.tick();
        assert_eq!(sim2.particles.len(), 2);
        assert!(sim2.particles.iter().all(|p| p.color_index == 0));
    }

    #[test]
    fn transform_chain_advances_one_hop_per_tick() {
        // A -> B, then B -> C, with one A: the snapshot means products spawned
        // this tick are inert (neither centers nor partners), so the chain
        // advances ONE hop per tick — after tick 1 there is one B, after tick
        // 2 there is one C (no same-tick feed-forward).
        let cfg = test_config(
            "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 0\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#00ff00\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 1 }]\ningredients = [{ particle = \"#00ff00\", quantity = 1 }]\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.tick();
        assert_eq!(sim.particles.len(), 1);
        assert_eq!(sim.particles[0].color_index, 1, "one hop: A -> B");
        assert_eq!(sim.particles[0].x, 10.0);
        sim.tick();
        assert_eq!(sim.particles.len(), 1);
        assert_eq!(sim.particles[0].color_index, 2, "second hop: B -> C");
    }

    // --- exothermic transforms (plan.md, "Exothermic transformations") ------

    #[test]
    fn transform_product_carries_reactant_momentum() {
        // Mechanism 1 (2→1 fusion): the single product carries the consumed
        // pair's total momentum, summed in `selected` order (ingredient rule
        // order, then ascending particle index). Calling `transform()` directly
        // (no tick) isolates it from collide, which would zero touching pairs'
        // velocities first.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 2 }]\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[0].vx = 3.0;
        sim.particles[1].x = 12.0;
        sim.particles[1].y = 10.0;
        sim.particles[1].vx = 1.0;
        sim.transform();
        assert_eq!(sim.particles.len(), 1);
        let c = &sim.particles[0];
        assert_eq!(c.color_index, 1);
        // P = (4, 0), n_products = 1 -> the product carries all of it.
        assert_eq!(c.vx, 4.0);
        assert_eq!(c.vy, 0.0);
        assert_eq!(c.x, 11.0); // centroid of the pair, unchanged
        assert_eq!(c.y, 10.0);
    }

    #[test]
    fn transform_decay_splits_parent_momentum() {
        // Mechanism 1 (1→2 decay): each product gets exactly half the parent's
        // momentum (v_share = P / n_products). A rest parent would give both
        // zero — no recoil without release_speed.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 2 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[0].vx = 4.0;
        sim.transform();
        assert_eq!(sim.particles.len(), 2);
        assert!(sim.particles.iter().all(|p| p.color_index == 1));
        assert_eq!(sim.particles[0].vx, 2.0);
        assert_eq!(sim.particles[1].vx, 2.0);
        assert_eq!(sim.particles[0].vy, 0.0);
        assert_eq!(sim.particles[1].vy, 0.0);

        // release_speed = 0 (the default): a REST parent yields rest products,
        // and — unlike the recoil — no Rng draw happens.
        let mut rest = Sim::new(
            test_config(
                "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 2 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n",
            ),
            1,
        );
        rest.particles[0].x = 10.0;
        rest.particles[0].y = 10.0;
        let before = rest.rng.clone();
        rest.transform();
        assert_eq!(rest.particles.len(), 2);
        assert!(rest.particles.iter().all(|p| p.vx == 0.0 && p.vy == 0.0));
        assert!(
            rest.rng == before,
            "release_speed = 0 must not consume the Rng"
        );
    }

    #[test]
    fn transform_momentum_conserved_with_mass() {
        // Mechanism 1 with unequal masses: `v_share = P / M_out` (the
        // reactants' center-of-mass velocity) conserves the **mass-weighted**
        // momentum exactly, for both fusion and decay. Calling `transform()`
        // directly (no tick) isolates it from collide.
        //
        // Fusion 2->1: two red (m = 2) -> one blue (m = 3).
        // P = 2·3 + 2·1 = 8, M_out = 3, v_share = 8/3.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\nmass = 2.0\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\nmass = 3.0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 2 }]\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[0].vx = 3.0;
        sim.particles[1].x = 12.0;
        sim.particles[1].y = 10.0;
        sim.particles[1].vx = 1.0;
        let p_in = 2.0 * 3.0 + 2.0 * 1.0; // 8
        sim.transform();
        assert_eq!(sim.particles.len(), 1);
        let c = &sim.particles[0];
        assert_eq!(c.color_index, 1);
        assert!((c.vx - p_in / 3.0).abs() < 1e-5, "v_share = {}", c.vx);
        let p_out = 3.0 * c.vx;
        assert!(
            (p_out - p_in).abs() < 1e-4,
            "fusion momentum {p_out} vs {p_in}"
        );

        // Decay 1->2: one red (m = 3) -> two blue (m = 1 each).
        // P = 3·4 = 12, M_out = 2, v_share = 6; each product carries m·6 = 6,
        // total 12 == P.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\nmass = 3.0\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 2 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[0].vx = 4.0;
        let p_in = 3.0 * 4.0; // 12
        sim.transform();
        assert_eq!(sim.particles.len(), 2);
        assert!(sim.particles.iter().all(|p| p.color_index == 1));
        assert!(
            (sim.particles[0].vx - 6.0).abs() < 1e-5,
            "v_share = {}",
            sim.particles[0].vx
        );
        assert_eq!(sim.particles[0].vx, sim.particles[1].vx);
        let p_out = 1.0 * sim.particles[0].vx + 1.0 * sim.particles[1].vx;
        assert!(
            (p_out - p_in).abs() < 1e-4,
            "decay momentum {p_out} vs {p_in}"
        );
    }

    #[test]
    fn exhaustive_firings_momentum_conserved_with_unequal_masses() {
        // Exhaustive (per-center) firings × unequal masses: each firing
        // conserves momentum independently (`v_share = P/M_out` per firing,
        // summed in `selected` order), so the whole particle-centric transform
        // conserves the total mass-weighted momentum. Six reds (m=2) pair up
        // as centers (0,2,4) with partners (1,3,5) into three firings of
        // {red×2} → {blue (m=3) + green (m=4)}; the six products' total
        // momentum must equal the six reds' total momentum.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 6\nmass = 2.0\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\nmass = 3.0\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 0\nmass = 4.0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 1 }, { particle = \"#00ff00\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 2 }]\n",
        );
        let mut sim = Sim::new(cfg, 1);
        for (i, p) in sim.particles.iter_mut().enumerate() {
            p.x = 10.0 + i as f32 * 2.0;
            p.y = 10.0;
            p.vx = 0.5 + i as f32; // distinct velocities
        }
        let p_in: f32 = sim
            .particles
            .iter()
            .map(|p| 2.0 * p.vx) // each red m = 2
            .sum();
        sim.transform();
        assert_eq!(sim.particles.len(), 6);
        assert!(
            sim.particles.iter().all(|p| p.color_index != 0),
            "all reds consumed"
        );
        assert_eq!(
            sim.particles.iter().filter(|p| p.color_index == 1).count(),
            3
        );
        assert_eq!(
            sim.particles.iter().filter(|p| p.color_index == 2).count(),
            3
        );
        let p_out: f32 = sim
            .particles
            .iter()
            .map(|p| {
                let m = if p.color_index == 1 { 3.0 } else { 4.0 };
                m * p.vx
            })
            .sum();
        assert!(
            (p_out - p_in).abs() < 1e-3,
            "multi-firing momentum {p_out} vs {p_in}"
        );
    }

    #[test]
    fn selected_order_is_center_then_partners_in_rule_order() {
        // The determinism tuple: `selected = [center, partners in rule order]`,
        // and the center fills the **first** ingredient slot matching its color
        // — here the rule is `{B x1, A x2}` and the center is an A, so it fills
        // the *second* slot, leaving the partner order as B then the other A.
        // `P` is summed in `selected` order, which is f32 non-associative for
        // these velocities: (1e8 + 1) + (-1e8) == 0, whereas
        // (1e8 + (-1e8)) + 1 == 1 — so `v_share == 0` pins the order exactly
        // (any other partner ordering would yield 1.0). All masses are 1.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 1 }]\ningredients = [{ particle = \"#00ff00\", quantity = 1 }, { particle = \"#ff0000\", quantity = 2 }]\n",
        );
        let mut sim = Sim::new(cfg, 1);
        // Particle 0 = the A center (vx = 1e8), particle 1 = the other A
        // (vx = -1e8), particle 2 = B (vx = 1), on a line within the default
        // radius (20). `selected` = [center, B, A] = [0, 2, 1], so P is summed
        // as 1e8 + 1 + (-1e8) == 0.
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[0].vx = 1e8;
        sim.particles[1].x = 14.0;
        sim.particles[1].y = 10.0;
        sim.particles[1].vx = -1e8;
        sim.particles[2].x = 12.0;
        sim.particles[2].y = 10.0;
        sim.particles[2].vx = 1.0;
        sim.transform();
        // selected = [center(0), B(2), A(1)]; P = 1e8 + 1 + (-1e8) = 0 in f32,
        // M_out = 1 -> v_share = 0 (a different partner order gives P = 1).
        assert_eq!(sim.particles.len(), 1);
        assert_eq!(sim.particles[0].color_index, 2);
        assert_eq!(
            sim.particles[0].vx, 0.0,
            "summation order must be selected order"
        );
    }

    #[test]
    fn same_color_products_across_entries_sum_quantity() {
        // `products = [{A,1},{A,2}]`: the same color appearing in several
        // entries must count as 3 particles for `M_out` (and for the spawned
        // count). Red (m=1, v=6) → three blue (m=2): P = 6, M_out = 3·2 = 6,
        // v_share = 1, and each blue carries m·v_share = 2 — total 6 == P.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\nmass = 2.0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 1 }, { particle = \"#0000ff\", quantity = 2 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[0].vx = 6.0;
        let p_in = 6.0;
        sim.transform();
        assert_eq!(sim.particles.len(), 3);
        assert!(sim.particles.iter().all(|p| p.color_index == 1));
        assert!(
            sim.particles.iter().all(|p| (p.vx - 1.0).abs() < 1e-5),
            "v_share = P/M_out = 1 for every blue"
        );
        let p_out: f32 = sim.particles.iter().map(|p| 2.0 * p.vx).sum();
        assert!((p_out - p_in).abs() < 1e-4, "momentum {p_out} vs {p_in}");
    }

    #[test]
    fn transform_recoil_splits_rest_parent() {
        // Mechanism 2: a rest parent decays into two products flying apart
        // along a random unit axis — equal-and-opposite (± release_speed·û),
        // each of magnitude ≈ release_speed, net momentum 0. The axis is one
        // Rng draw per firing (part of the determinism tuple).
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 2 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\nrelease_speed = 5.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        let before = sim.rng.clone();
        sim.transform();
        assert_eq!(sim.particles.len(), 2);
        let (a, b) = (&sim.particles[0], &sim.particles[1]);
        // v_share == 0 (rest parent): the recoil is the whole velocity, and
        // f32 negation is exact, so the pair is exactly equal-and-opposite.
        assert_eq!(a.vx, -b.vx);
        assert_eq!(a.vy, -b.vy);
        let speed_a = (a.vx * a.vx + a.vy * a.vy).sqrt();
        let speed_b = (b.vx * b.vx + b.vy * b.vy).sqrt();
        assert!((speed_a - 5.0).abs() < 1e-3, "|v0| = {speed_a}");
        assert!((speed_b - 5.0).abs() < 1e-3, "|v1| = {speed_b}");
        assert!(sim.rng != before, "the recoil axis is one Rng draw");
    }

    #[test]
    fn transform_recoil_impulse_is_mass_weighted() {
        // Mechanism 2 with unequal product masses: `release_speed` is an
        // **impulse** `I`, so `Δv_a = +I·û/m_a` and `Δv_b = -I·û/m_b` — the
        // net momentum change `m_a·Δv_a + m_b·Δv_b = 0` and `|Δv| ∝ 1/m`.
        // Rest parent (m = 1) decays into blue (m = 2) + green (m = 4):
        // I = 5 -> |Δv_blue| = 2.5, |Δv_green| = 1.25, momentum 5û + (-5û) = 0.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\nmass = 2.0\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 0\nmass = 4.0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 1 }, { particle = \"#00ff00\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\nrelease_speed = 5.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        let before = sim.rng.clone();
        sim.transform();
        assert_eq!(sim.particles.len(), 2);
        let (a, b) = (&sim.particles[0], &sim.particles[1]); // blue (m=2), green (m=4)
        assert_eq!(a.color_index, 1);
        assert_eq!(b.color_index, 2);
        // Momentum: m_a·Δv_a == -m_b·Δv_b (exact: same û, impulses ±5û).
        let p = 2.0 * a.vx + 4.0 * b.vx;
        let p_y = 2.0 * a.vy + 4.0 * b.vy;
        assert!(p.abs() < 1e-4, "net x momentum {p}");
        assert!(p_y.abs() < 1e-4, "net y momentum {p_y}");
        // |Δv| ∝ 1/m: 5/2 and 5/4.
        let speed_a = (a.vx * a.vx + a.vy * a.vy).sqrt();
        let speed_b = (b.vx * b.vx + b.vy * b.vy).sqrt();
        assert!((speed_a - 2.5).abs() < 1e-3, "|Δv_blue| = {speed_a}");
        assert!((speed_b - 1.25).abs() < 1e-3, "|Δv_green| = {speed_b}");
        assert!(sim.rng != before, "the recoil axis is one Rng draw");
    }

    #[test]
    fn transform_only_first_two_products_recoil() {
        // Mechanism 2 with n_products > 2: only the first two products are
        // recoiled; the rest keep only v_share (rest, for a rest parent).
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 3 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\nrelease_speed = 5.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.transform();
        assert_eq!(sim.particles.len(), 3);
        let (a, b, c) = (&sim.particles[0], &sim.particles[1], &sim.particles[2]);
        assert_eq!(a.vx, -b.vx);
        assert_eq!(a.vy, -b.vy);
        assert_eq!(c.vx, 0.0, "third product must keep only v_share");
        assert_eq!(c.vy, 0.0);
        let speed_a = (a.vx * a.vx + a.vy * a.vy).sqrt();
        assert!((speed_a - 5.0).abs() < 1e-3);
    }

    #[test]
    fn transform_blast_kicks_lowest_index_neighbor() {
        // Mechanism 3: rest reactant, release_speed = 5, blast_radius covers
        // the neighbor. The product and the LOWEST-INDEX in-range neighbor
        // (green, which shifts to index 0 after the removal) are pushed apart
        // along the geometric axis — equal-and-opposite, no Rng draw.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\nrelease_speed = 5.0\nblast_radius = 100.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0; // red, consumed
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 14.0; // green neighbor, 4 units right of the centroid
        sim.particles[1].y = 10.0;
        let before = sim.rng.clone();
        sim.transform();
        // Red consumed; green shifts to index 0; the blue product is appended
        // at index 1.
        assert_eq!(sim.particles.len(), 2);
        assert_eq!(sim.particles[0].color_index, 1); // green
        assert_eq!(sim.particles[1].color_index, 2); // blue product
        // û = (1, 0): product v -= 5·û, neighbor v += 5·û.
        assert_eq!(sim.particles[0].vx, 5.0);
        assert_eq!(sim.particles[1].vx, -5.0);
        assert_eq!(sim.particles[0].vy, 0.0);
        assert_eq!(sim.particles[1].vy, 0.0);
        assert!(sim.rng == before, "the blast axis is geometric, not random");
    }

    #[test]
    fn transform_blast_impulse_is_mass_weighted() {
        // Mechanism 3 with unequal masses: the blast is an equal-and-opposite
        // momentum impulse `Δv_product = -I·û/m_a`, `Δv_neighbor = +I·û/m_j`,
        // so `m_a·Δv_product == -m_j·Δv_neighbor` (net momentum 0) and the
        // whole-system momentum is conserved (the neighbor is a pre-existing
        // particle). Red (m = 1) -> blue product (m = 2), green neighbor
        // (m = 3) at +4 units: I = 5, û = (1, 0) ->
        // Δv_blue = -2.5, Δv_green = +5/3. No Rng draw.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 1\nmass = 3.0\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\nmass = 2.0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\nrelease_speed = 5.0\nblast_radius = 100.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0; // red, consumed
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 14.0; // green neighbor, 4 units right of the centroid
        sim.particles[1].y = 10.0;
        let before = sim.rng.clone();
        sim.transform();
        // Red consumed; green shifts to index 0 (m = 3); the blue product is
        // appended at index 1 (m = 2).
        assert_eq!(sim.particles.len(), 2);
        let (g, c) = (&sim.particles[0], &sim.particles[1]);
        assert_eq!(g.color_index, 1);
        assert_eq!(c.color_index, 2);
        // Δv_blue = -(5·1)/2 = -2.5, Δv_green = +(5·1)/3 ≈ 1.6667.
        assert!((c.vx + 2.5).abs() < 1e-5, "product vx = {}", c.vx);
        assert!((g.vx - 5.0 / 3.0).abs() < 1e-5, "neighbor vx = {}", g.vx);
        // Mass-weighted momentum ~ 0.
        let p = 2.0 * c.vx + 3.0 * g.vx;
        assert!(p.abs() < 1e-4, "net momentum {p}");
        assert!(sim.rng == before, "the blast axis is geometric, not random");
    }

    #[test]
    fn transform_blast_without_neighbor_loses_energy() {
        // No in-range neighbor, or blast_radius == 0: no kick, and — unlike
        // the recoil — no Rng draw (the direction is geometric).
        let mk = |blast_radius: f32| -> String {
            format!(
                "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
                 [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
                 [[particles]]\ncolor = \"#00ff00\"\ncount = 1\n\n\
                 [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
                 [[particles-transformations]]\nproducts = [{{ particle = \"#0000ff\", quantity = 1 }}]\ningredients = [{{ particle = \"#ff0000\", quantity = 1 }}]\nrelease_speed = 5.0\nblast_radius = {blast_radius}\n"
            )
        };
        // Neighbor 40 units away, blast_radius 1: out of range.
        let mut sim = Sim::new(test_config(&mk(1.0)), 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 50.0;
        sim.particles[1].y = 10.0;
        let before = sim.rng.clone();
        sim.transform();
        assert_eq!(sim.particles.len(), 2);
        assert_eq!(sim.particles[1].color_index, 2); // blue product
        assert_eq!(sim.particles[1].vx, 0.0);
        assert_eq!(sim.particles[1].vy, 0.0);
        assert!(sim.rng == before);

        // blast_radius = 0: even a touching neighbor does not get kicked.
        let mut sim2 = Sim::new(test_config(&mk(0.0)), 1);
        sim2.particles[0].x = 10.0;
        sim2.particles[0].y = 10.0;
        sim2.particles[1].x = 12.0;
        sim2.particles[1].y = 10.0;
        let before2 = sim2.rng.clone();
        sim2.transform();
        assert_eq!(sim2.particles.len(), 2);
        assert_eq!(sim2.particles[1].vx, 0.0);
        assert_eq!(sim2.particles[1].vy, 0.0);
        assert!(sim2.rng == before2);
    }

    #[test]
    fn transform_blast_skips_coincident_neighbor() {
        // A neighbor exactly at the product centroid has no defined blast axis
        // (d2 == 0) — skipped like the force step's coincident-pair skip, so
        // the energy is lost deterministically: no NaN, no Rng draw.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 1\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\nrelease_speed = 5.0\nblast_radius = 100.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 10.0; // coincident with the reactant/centroid
        sim.particles[1].y = 10.0;
        let before = sim.rng.clone();
        sim.transform();
        assert_eq!(sim.particles.len(), 2);
        let (g, c) = (&sim.particles[0], &sim.particles[1]);
        assert_eq!(g.color_index, 1);
        assert_eq!(c.color_index, 2);
        assert_eq!(g.vx, 0.0);
        assert_eq!(g.vy, 0.0);
        assert_eq!(c.vx, 0.0);
        assert_eq!(c.vy, 0.0);
        assert!(c.x.is_finite() && c.y.is_finite());
        assert!(sim.rng == before);
    }

    // --- particle-centric snapshot transform (plan.md) ----------------------
    //
    // Each non-source particle is a reaction **center**, visited once per tick
    // in id order; the first rule (in config order) whose ingredients the
    // center can seed a full clique for fires and consumes it. Products spawned
    // this tick are inert until the next tick. All tests call `transform()`
    // directly (or tick with `initial_speed = 0` / `repel = 0` / `friction =
    // 0`) to isolate the transform semantics, and a quantity-1 single-ingredient
    // rule matches any particle of that color (no mutual-distance constraint),
    // so counts are exact.

    #[test]
    fn every_matching_center_fires_once() {
        // Three A's, `A -> B`: the rule fires for EVERY A center — one tick
        // converts all three (exhaustive, not rate-limited).
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 3\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n",
        );
        let mut sim = Sim::new(cfg, 1);
        for (i, p) in sim.particles.iter_mut().enumerate() {
            p.x = 10.0 + i as f32 * 2.0;
            p.y = 10.0;
        }
        sim.transform();
        assert_eq!(sim.particles.len(), 3);
        assert!(sim.particles.iter().all(|p| p.color_index == 1));
    }

    #[test]
    fn first_matching_rule_wins() {
        // Two rules `A -> B` and `A -> C`: an A center tries rules in config
        // order and fires the FIRST match (producing B); the second rule never
        // consumes it. With two A's both convert to B — no C at all (the old
        // rule-centric pass would have fired rule 1 once and rule 2 once).
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 0\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#00ff00\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 12.0;
        sim.particles[1].y = 10.0;
        sim.transform();
        assert_eq!(sim.particles.len(), 2);
        assert!(
            sim.particles.iter().all(|p| p.color_index == 1),
            "both A's must fire the first rule, producing only B's"
        );
    }

    #[test]
    fn self_feeding_rule_grows_across_ticks() {
        // `1 A -> 2 A` with one A: each tick every A center fires once, so the
        // count doubles per tick — 1 -> 2 -> 4 — bounded per tick (no in-tick
        // runaway: the products of one tick are the centers of the next).
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#ff0000\", quantity = 2 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n",
        );
        let mut sim = Sim::new(cfg, 1);
        sim.particles[0].x = 10.0;
        sim.particles[0].y = 10.0;
        sim.tick();
        assert_eq!(sim.particles.len(), 2);
        assert!(sim.particles.iter().all(|p| p.color_index == 0));
        sim.tick();
        assert_eq!(sim.particles.len(), 4);
        assert!(sim.particles.iter().all(|p| p.color_index == 0));
    }

    #[test]
    fn snapshot_products_are_not_partners_same_tick() {
        // Rule 1 `A -> B`, rule 2 `B + C -> D`, with a tick-start C and **no**
        // tick-start B: rule 2 must NOT fire — the B produced by rule 1 this
        // tick is a snapshot product, not selectable as rule 2's partner. With
        // a tick-start B present, rule 2 does fire.
        let base = "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
                    [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
                    [[particles]]\ncolor = \"#00ff00\"\ncount = {b}\n\n\
                    [[particles]]\ncolor = \"#0000ff\"\ncount = 1\n\n\
                    [[particles]]\ncolor = \"#ffff00\"\ncount = 0\n\n\
                    [[particles-transformations]]\nproducts = [{ particle = \"#00ff00\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n\n\
                    [[particles-transformations]]\nproducts = [{ particle = \"#ffff00\", quantity = 1 }]\ningredients = [{ particle = \"#00ff00\", quantity = 1 }, { particle = \"#0000ff\", quantity = 1 }]\n";

        // No tick-start B: rule 2 cannot seed its B slot.
        let mut sim = Sim::new(test_config(&base.replace("{b}", "0")), 1);
        for (i, p) in sim.particles.iter_mut().enumerate() {
            p.x = 10.0 + i as f32 * 2.0; // A, C on a line, mutually in radius
            p.y = 10.0;
        }
        sim.transform();
        assert_eq!(sim.particles.len(), 2);
        let colors: Vec<u32> = sim.particles.iter().map(|p| p.color_index).collect();
        assert!(colors.contains(&1) && colors.contains(&2), "{colors:?}");
        assert!(
            !colors.contains(&3),
            "no D: the same-tick B product must not seed rule 2, {colors:?}"
        );

        // With a tick-start B, rule 2 fires and produces D.
        let mut sim2 = Sim::new(test_config(&base.replace("{b}", "1")), 1);
        for (i, p) in sim2.particles.iter_mut().enumerate() {
            p.x = 10.0 + i as f32 * 2.0; // A, B, C on a line, mutually in radius
            p.y = 10.0;
        }
        sim2.transform();
        assert!(
            sim2.particles.iter().any(|p| p.color_index == 3),
            "a tick-start B must let rule 2 fire and produce D"
        );
    }

    #[test]
    fn death_rule_consumes_and_spawns_nothing() {
        // `1 A -> []`: the A vanishes, nothing is spawned. `release_speed` /
        // `blast_radius` are ignored and NO Rng is consumed.
        let toml = "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
                    [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
                    [[particles]]\ncolor = \"#00ff00\"\ncount = 1\n\n\
                    [[particles-transformations]]\nproducts = []\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\nrelease_speed = 5.0\nblast_radius = 100.0\n";
        let mut sim = Sim::new(test_config(toml), 1);
        sim.particles[0].x = 10.0; // red, dies
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 50.0; // green, untouched
        sim.particles[1].y = 10.0;
        let before = sim.rng.clone();
        sim.transform();
        // Only the green particle remains — the red one is consumed and no
        // product is spawned (a green particle in blast range would otherwise
        // have been kicked; `blast_radius` is ignored for death).
        assert_eq!(sim.particles.len(), 1);
        assert_eq!(sim.particles[0].color_index, 1);
        assert_eq!(sim.particles[0].x, 50.0);
        assert_eq!(sim.particles[0].vx, 0.0);
        assert_eq!(sim.particles[0].vy, 0.0);
        assert!(sim.rng == before, "death must not consume the Rng");

        // With no A present the rule does nothing.
        let mut none = Sim::new(
            test_config(
                "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
                 [[particles]]\ncolor = \"#ff0000\"\ncount = 0\n\n\
                 [[particles]]\ncolor = \"#00ff00\"\ncount = 2\n\n\
                 [[particles-transformations]]\nproducts = []\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n",
            ),
            1,
        );
        none.particles[0].x = 10.0;
        none.particles[0].y = 10.0;
        none.particles[1].x = 12.0;
        none.particles[1].y = 10.0;
        none.transform();
        assert_eq!(none.particles.len(), 2);
        assert!(none.particles.iter().all(|p| p.color_index == 1));
    }

    #[test]
    fn death_rule_removes_every_matching_particle_per_tick() {
        // An exhaustive death rule with five A's: every A center is consumed in
        // one tick — all five vanish (no per-rule firing cap).
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 5\n\n\
             [[particles-transformations]]\nproducts = []\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n",
        );
        let mut sim = Sim::new(cfg, 1);
        for (i, p) in sim.particles.iter_mut().enumerate() {
            p.x = 10.0 + i as f32 * 2.0;
            p.y = 10.0;
        }
        sim.transform();
        assert_eq!(sim.particles.len(), 0, "all five A's consumed");
    }

    #[test]
    fn particle_centric_transform_is_deterministic() {
        // A source-fed config (so the particle count and the number of firings
        // vary per tick — the exhaustive path) reproduces byte-identical state
        // across two same-seed runs (extends same_seed_is_deterministic).
        let toml = "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
                    [[particles]]\ncolor = \"#ff0000\"\ncount = 1\n\n\
                    [[particles]]\ncolor = \"#00ff00\"\ncount = 0\n\n\
                    [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 2.0\n\n\
                    [[particles-transformations]]\nproducts = [{ particle = \"#00ff00\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n";
        let cfg = test_config(toml);
        let mut a = Sim::new(cfg.clone(), 777);
        let mut b = Sim::new(cfg, 777);
        for _ in 0..10 {
            a.tick();
            b.tick();
            assert_eq!(snapshot(&a), snapshot(&b), "states diverged");
        }
    }

    #[test]
    fn compact_dead_preserves_id_order() {
        // A mix of consumed originals, a surviving original, and products: the
        // final Vec must be strictly in id order (survivors first, then the
        // tick's products in spawn order). Five reds at 2-unit spacing, rule
        // {red x2} -> {blue} with radius 4: centers 0 and 2 consume partners 1
        // and 3; center 4 has no partner left (0..3 dead) and survives; two
        // blue products are appended.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nrepel = 0.0\nfriction = 0.0\ninitial_speed = 0.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 5\n\n\
             [[particles]]\ncolor = \"#0000ff\"\ncount = 0\n\n\
             [[particles-transformations]]\nproducts = [{ particle = \"#0000ff\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 2 }]\nradius = 4.0\n",
        );
        let mut sim = Sim::new(cfg, 1);
        for (i, p) in sim.particles.iter_mut().enumerate() {
            p.x = 10.0 + i as f32 * 2.0;
            p.y = 10.0;
        }
        sim.transform();
        let ids: Vec<u64> = sim.particles.iter().map(|p| p.id).collect();
        assert_eq!(ids, vec![4, 5, 6], "survivors then products, id order");
        // The surviving original keeps its color; the products are blue.
        assert_eq!(sim.particles[0].color_index, 0);
        assert!(sim.particles[1..].iter().all(|p| p.color_index == 1));
        // Strictly increasing ids (== stable id order invariant).
        assert!(ids.windows(2).all(|w| w[0] < w[1]), "{ids:?}");
    }

    #[test]
    fn random_direction_returns_unit_vector() {
        let mut rng = Rng::new(3);
        for _ in 0..256 {
            let (ux, uy) = random_direction(&mut rng);
            let len = (ux * ux + uy * uy).sqrt();
            assert!((len - 1.0).abs() < 1e-4, "|û| = {len} (want ~1)");
        }
    }

    // --- spatial-hash reuse & benchmark ---------------------------------

    #[test]
    fn spatial_hash_rebuild_matches_fresh_build() {
        // The same particles through `build` (fresh) and `rebuild` (reused
        // buffer, twice — the no-resize reuse path) must yield identical pair
        // lists: the buffer-reuse optimization must not change pair iteration order.
        let particles: Vec<Particle> = (0..12)
            .map(|i| Particle {
                id: i,
                color_index: 0,
                x: 10.0 + (i % 3) as f32 * 33.0,
                y: 10.0 + (i / 3) as f32 * 33.0,
                vx: 0.0,
                vy: 0.0,
                is_source: false,
                age: 0,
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
                    is_source: false,
                    age: 0,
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
            "x_size = 6144\ny_size = 6144\ndt = 0.1\nparticle_radius = 2.0\nmin_radius = 20.0\nmax_radius = 80.0\nrepel = 1.0\nfriction = 0.5\n\n\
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

    #[test]
    #[ignore = "profiling; run with cargo test --release -- --ignored profile_phase_breakdown --nocapture"]
    fn profile_phase_breakdown() {
        // Times each tick phase separately for the 100k-particle perf config
        // (mirrors perf.toml). The release build inlines the phases into
        // Sim::tick, so a sampling profiler can't split them; calling the
        // private phase methods directly here gives exact per-phase cost.
        let cfg = test_config(
            "x_size = 6144\ny_size = 6144\ndt = 0.1\nparticle_radius = 2.0\nmin_radius = 20.0\nmax_radius = 80.0\nrepel = 1.0\nfriction = 0.5\n\n\
             [[particles]]\ncolor = \"#1908ab\"\ncount = 40000\n\n\
             [[particles]]\ncolor = \"#458ee7\"\ncount = 40000\n\n\
             [[particles]]\ncolor = \"#b0fb65\"\ncount = 20000\n\n\
             [[particles-attraction]]\nparticle_a = \"#1908ab\"\nparticle_b = \"#b0fb65\"\nattraction = 0.98\n\n\
             [[particles-attraction]]\nparticle_a = \"#1908ab\"\nparticle_b = \"#458ee7\"\nattraction = -0.5\n\n\
             [[particles-attraction]]\nparticle_a = \"#458ee7\"\nparticle_b = \"#b0fb65\"\nattraction = 0.3\n",
        );
        let mut sim = Sim::new(cfg, 1);
        for _ in 0..5 {
            sim.tick(); // warm-up: buffers + rayon pool settle
        }
        let ticks = 60u64;
        let mut acc = [0.0f64; 6];
        let names = [
            "emit",
            "forces",
            "integrate",
            "wrap",
            "collide",
            "transform",
        ];
        for _ in 0..ticks {
            let mut t = std::time::Instant::now();
            sim.emit();
            acc[0] += t.elapsed().as_secs_f64();
            t = std::time::Instant::now();
            sim.forces();
            acc[1] += t.elapsed().as_secs_f64();
            t = std::time::Instant::now();
            sim.integrate();
            acc[2] += t.elapsed().as_secs_f64();
            t = std::time::Instant::now();
            sim.wrap_all();
            acc[3] += t.elapsed().as_secs_f64();
            t = std::time::Instant::now();
            sim.collide();
            acc[4] += t.elapsed().as_secs_f64();
            t = std::time::Instant::now();
            sim.transform();
            acc[5] += t.elapsed().as_secs_f64();
        }
        let total: f64 = acc.iter().sum();
        println!(
            "phase breakdown (perf.toml, {} particles, {} ticks):",
            sim.particles().len(),
            ticks
        );
        for (name, &secs) in names.iter().zip(&acc) {
            println!(
                "  {name:10} {:>8.3} ms/tick  ({:4.1}%)",
                secs / ticks as f64 * 1e3,
                secs / total * 100.0,
            );
        }
        println!("  total      {:>8.3} ms/tick", total / ticks as f64 * 1e3);
    }

    // TEMP-DIAG: force-step substep timings for the perf config.
    // TEMP-DIAG: force-step substep timings for the perf config.

    // --- deterministic multithreading (rayon) ------------------------------

    #[test]
    fn workers_1_is_bit_identical_to_prerefactor() {
        // Golden anchor: the exact post-10-tick state of the
        // same_seed_is_deterministic config (sources + attraction + transform),
        // seed 12345. The constant was originally captured from the
        // pre-parallelization code at commit 66158cc; the collision-sized hash
        // changed the canonical collision resolution order, so it was
        // re-captured from the post-A working tree (commit ae97c68 + M7's
        // changes); the fused force magnitude then changed every force by
        // ≤ 1 ulp, so it was re-captured again from the post-P2 working tree
        // (commit 8dfcf76 + M8's changes). The Particle Life force model (tent
        // + universal repulsion + per-tick friction, plan.md §1.4) changes
        // every force and adds damping, so it was re-captured once more from
        // the post-A working tree (commit 8dfcf76 + M9's changes). The
        // `wrap_pos` clamp (plan.md §1.5 deviation) lives in that same tree
        // but is pinned separately by `wrap_pos_edge_cases` — the golden does
        // not exercise it (it is byte-identical with the clamp removed). The
        // random initial/emitted velocities (`initial_speed`, post-review
        // addition) change every trajectory with `initial_speed > 0`, so the
        // golden was re-captured again from the current tree — this golden
        // config uses the default `initial_speed = 10`, so it exercises the
        // placement and emission Rng draws too. The exothermic transform
        // (plan.md, "Exothermic transformations"): this config has a
        // 1-ingredient → 1-product rule, so mechanism 1 (product velocity
        // `v_share = P/n_products` instead of rest) changes the spawned
        // particles' velocities, and its inline TOML moved to
        // `ingredients`/`products`; `release_speed = 0` means no transform
        // `Rng` draws were added. Golden re-captured from the post-exothermic
        // tree (release). A config with `workers = 1`
        // must reproduce it byte-for-byte — that special case IS the canonical
        // serial decomposition (one chunk [0, n), one buffer). The mobile
        // sources feature (plan.md "Mobile source particles"): each source is
        // now a real immortal particle, so this config gained one more particle
        // (id 60, the source) and that particle participates in forces/collide
        // — every trajectory shifted. Sources draw no Rng (velocity comes from
        // the config), so the placement/emission/recoil draw order is
        // unchanged; golden re-captured from the post-mobile-sources tree. The
        // mass feature (plan.md "Mass (weight) + momentum") changes nothing for
        // this config — every mass is 1.0, so `a = F/1 = F` and `v_share =
        // P/1 = P/n` exactly — but the **`friction` default flipped to 0.0**
        // (was 0.5) and this config omits `friction`, so every trajectory
        // shifted; golden re-captured from the post-mass tree. The change is
        // friction-default, not mass: a copy of this config with an explicit
        // `friction = 0.5` line reproduces the previous golden. The
        // **particle-centric snapshot transform** (plan.md) removed
        // `max_firings`: the `red → green` rule is now exhaustive (it fires
        // for every red center per tick instead of once), so every trajectory
        // shifted; `release_speed = 0` keeps the placement/emission `Rng`
        // sequence unchanged. Golden re-captured from the post-snapshot tree.
        // The **source-spawn grace** (plan.md "Source spawn grace + spacing"):
        // `transform` now snapshots **before `emit`**, so emitted particles are
        // inert in their birth tick — this sourced config's trajectory shifted
        // (late-tick emissions now survive, e.g. the red ids 116/117 at the
        // end). `spawn_radius` is omitted here, so no extra `Rng` draws were
        // added; golden re-captured from the post-grace tree. The
        // **configurable spawn grace** (plan.md "Configurable spawn grace"):
        // the tick-start snapshot was replaced by the per-particle `age` gate.
        // This config omits `spawn_grace` (→ default `1`), and the age gate
        // reproduces the shipped snapshot grace exactly (born tick T → inert
        // in T, eligible from T+1) with no `Rng` change — so the golden is
        // **unchanged, not re-captured**: it is the bit-identity pin for the
        // default (if it shifts, the age-boundary/increment point is wrong).
        let toml = "x_size = 100\ny_size = 100\nworkers = 1\n\n\
                    [[particles]]\ncolor = \"#ff0000\"\ncount = 30\n\n\
                    [[particles]]\ncolor = \"#00ff00\"\ncount = 30\n\n\
                    [[sources]]\nparticle = \"#ff0000\"\nx = 50.0\ny = 50.0\nrate = 1.5\n\n\
                    [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#00ff00\"\nattraction = 0.7\n\n\
                    [[particles-transformations]]\nproducts = [{ particle = \"#00ff00\", quantity = 1 }]\ningredients = [{ particle = \"#ff0000\", quantity = 1 }]\n";
        let mut sim = Sim::new(test_config(toml), 12345);
        for _ in 0..10 {
            sim.tick();
        }
        let expected: Vec<(u64, u32, f32, f32, f32, f32)> = vec![
            (30, 1, 63.751637, 31.724037, -2.741207, 1.3297615),
            (31, 1, 54.551888, 94.97306, -0.7503525, -2.881174),
            (32, 1, 39.694965, 42.771805, 1.7432578, -2.48724),
            (33, 1, 81.15686, 39.570255, -1.4214009, -0.45635372),
            (34, 1, 92.634186, 77.105606, -2.0581076, -0.4879787),
            (35, 1, 19.580542, 77.174255, 9.386844, 3.310118),
            (36, 1, 79.447136, 43.47904, -0.37143606, 0.025911208),
            (37, 1, 44.80583, 4.886723, -5.20193, -5.2176666),
            (38, 1, 77.91125, 47.210117, -0.42228085, 0.2565331),
            (39, 1, 54.38451, 70.86443, 7.9598618, -0.60209095),
            (40, 1, 54.71788, 12.665882, 1.6993572, -2.7042577),
            (41, 1, 7.1571164, 43.740032, 1.3604963, 0.23817271),
            (42, 1, 65.10263, 39.378384, 1.7164195, -0.66743654),
            (43, 1, 81.528175, 88.850174, -3.1586194, -1.6335335),
            (44, 1, 61.366013, 82.589806, -2.1880558, 3.3861446),
            (45, 1, 61.143654, 40.18347, 1.5577588, -1.4592909),
            (46, 1, 11.047272, 41.66083, 2.3138487, -0.23892558),
            (47, 1, 93.12875, 41.16717, 0.23878182, 2.858717),
            (48, 1, 26.693157, 19.816729, 1.2121216, -0.41186306),
            (49, 1, 96.85457, 55.332226, -1.531027, 0.49440956),
            (50, 1, 86.13065, 44.20636, -2.710517, 6.0231423),
            (51, 1, 83.05714, 74.9964, -2.5761266, 4.666396),
            (52, 1, 81.686035, 68.08181, -2.41537, 1.6107135),
            (53, 1, 86.20994, 92.644554, 3.5824904, -4.9015484),
            (54, 1, 95.185555, 51.40202, -1.4652811, -0.115505345),
            (55, 1, 84.10591, 50.472412, -2.6865149, 2.0697706),
            (56, 1, 26.090508, 47.095665, -4.8552403, 4.1088176),
            (57, 1, 77.954605, 12.843062, 5.407188, -3.550656),
            (58, 1, 84.52204, 58.96097, -2.7404523, 1.0781369),
            (59, 1, 17.570503, 87.88872, -0.06843349, 1.0977634),
            (60, 0, 60.83645, 58.050953, 0.0, 0.0),
            (62, 1, 66.812996, 7.6764417, -0.3166757, 2.0258458),
            (63, 1, 78.02458, 22.4692, -1.3833507, 0.9630411),
            (64, 1, 66.24974, 18.56326, 0.03639675, 1.707522),
            (65, 1, 34.57439, 50.247498, -3.3866389, -0.9128037),
            (66, 1, 80.690506, 6.989328, -1.7520158, 4.591109),
            (67, 1, 0.9180224, 81.201965, -5.55645, 1.4963423),
            (68, 1, 54.473274, 21.694126, 0.72813344, -0.07182953),
            (69, 1, 72.614296, 69.99904, 1.3762398, 2.7282505),
            (70, 1, 19.063133, 43.973503, 0.7829848, -0.7995112),
            (71, 1, 14.161693, 58.488056, 2.0588264, -2.4442675),
            (72, 1, 4.621353, 66.59081, 1.5778977, 5.186267),
            (73, 1, 99.87553, 7.0755506, 3.1664062, 2.6058204),
            (74, 1, 30.697517, 36.941006, -0.49341404, 0.9597862),
            (75, 1, 57.32312, 99.97112, -0.23792292, 0.007826015),
            (76, 1, 29.719872, 23.002357, 1.9609114, 0.40820125),
            (77, 1, 82.41381, 33.29174, 0.1457871, -2.7812223),
            (78, 1, 44.81254, 47.478283, 0.0, 0.0),
            (79, 1, 54.080414, 26.940521, -8.694538, 4.1312537),
            (80, 1, 66.181465, 3.1373138, -0.22226608, -0.11589144),
            (81, 1, 14.635691, 18.783916, 4.104266, -1.8186053),
            (82, 1, 87.12068, 22.485718, -7.5173397, -4.708408),
            (83, 1, 28.121029, 27.253576, 1.475149, 1.7131196),
            (84, 1, 49.699863, 29.579422, -0.0883478, -1.2332172),
            (85, 1, 22.912014, 22.188587, 0.21899167, 0.3645249),
            (86, 1, 94.79982, 73.10573, -1.5834194, -1.4710218),
            (87, 1, 20.997585, 26.398289, -1.7441775, 0.9948846),
            (88, 1, 74.19786, 60.404083, -1.810335, -7.51675),
            (89, 1, 26.555515, 69.83971, 0.63132924, -1.7583275),
            (90, 1, 7.038062, 92.17183, -1.897712, 2.6195192),
            (91, 1, 35.2479, 70.26501, -0.5399008, 3.4361887),
            (94, 1, 45.975407, 53.736168, 0.0, 0.0),
            (96, 1, 48.34302, 43.878532, 0.0, 0.0),
            (97, 1, 49.50296, 55.23552, 0.0, 0.0),
            (100, 1, 57.091984, 51.33799, 0.0, 0.0),
            (102, 1, 57.413208, 43.62508, 0.0, 0.0),
            (103, 1, 57.481163, 47.624504, 0.0, 0.0),
            (106, 1, 48.15869, 47.25118, 0.0, 0.0),
            (108, 1, 53.660255, 47.131466, 0.0, 0.0),
            (109, 1, 52.629303, 43.44902, 0.0, 0.0),
            (112, 1, 50.97629, 50.097336, 0.0, 0.0),
            (114, 1, 50.94613, 52.57566, 0.0, 0.0),
            (115, 1, 54.94132, 52.771786, 0.0, 0.0),
            (116, 0, 57.69713, 58.698635, 0.0, 0.0),
            (117, 0, 57.038956, 54.75315, 0.0, 0.0),
            (118, 1, 53.36508, 55.952614, 0.0, 0.0),
        ];
        assert_eq!(snapshot(&sim), expected);
    }

    #[test]
    fn parallel_equals_serial_chunks() {
        // The W-chunk force decomposition, executed once via rayon::scope and
        // once via a plain serial `for k in 0..W` loop over the same chunks,
        // must yield byte-identical velocities: parallelism is a pure
        // optimization, not a change of physics (ARCHITECTURE.md §7).
        let cfg = test_config(
            "x_size = 200\ny_size = 200\nworkers = 4\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 60\n\n\
             [[particles]]\ncolor = \"#00ff00\"\ncount = 60\n\n\
             [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#00ff00\"\nattraction = 0.8\n",
        );
        let mut sim = Sim::new(cfg, 7);
        for _ in 0..2 {
            sim.tick(); // settle into a state with interesting positions
        }

        // Serial reference: same chunks, same helper, plain loop + fixed fold.
        let n = sim.particles.len();
        let w = sim.cfg.workers as usize;
        let chunks = chunk_bounds(n, w);
        let dt = sim.cfg.dt;
        let before: Vec<(f32, f32)> = sim.particles.iter().map(|p| (p.vx, p.vy)).collect();

        sim.hash.rebuild(
            &sim.particles,
            sim.cfg.x_size,
            sim.cfg.y_size,
            sim.cell_size(),
        );
        let ctx = ForceContext {
            particles: &sim.particles,
            hash: &sim.hash,
            attraction: &sim.cfg.attraction,
            x_size: sim.cfg.x_size as f32,
            y_size: sim.cfg.y_size as f32,
            force_scale: sim.cfg.force_scale,
            min_radius: sim.cfg.min_radius,
            max_radius2: sim.cfg.max_radius * sim.cfg.max_radius,
            max_radius: sim.cfg.max_radius,
            mid: (sim.cfg.min_radius + sim.cfg.max_radius) * 0.5,
            inv_half_range: 2.0 / (sim.cfg.max_radius - sim.cfg.min_radius),
            repel: sim.cfg.repel,
        };
        let mut accs = vec![vec![(0.0f32, 0.0f32); n]; w];
        for (k, acc) in accs.iter_mut().enumerate() {
            let (lo, hi) = chunks[k];
            ctx.accumulate_chunk(acc, lo, hi);
        }
        // Fold in fixed chunk order, exactly like forces().
        let (first, rest) = accs.split_first_mut().unwrap();
        for other in rest {
            for (f, o) in first.iter_mut().zip(other.iter()) {
                f.0 += o.0;
                f.1 += o.1;
            }
        }

        // Real parallel path: forces() rebuilds the same hash from the same
        // particles and runs the same chunks through rayon.
        sim.forces();

        for (i, p) in sim.particles.iter().enumerate() {
            let (ax, ay) = accs[0][i];
            let (ex, ey) = (before[i].0 + ax * dt, before[i].1 + ay * dt);
            assert_eq!(p.vx, ex, "particle {i} vx diverged");
            assert_eq!(p.vy, ey, "particle {i} vy diverged");
        }
    }

    #[test]
    fn collision_detection_parallel_equals_serial() {
        // The W-chunk collision detection, executed once via rayon::scope and
        // once via a plain serial `for k in 0..W` loop over the same chunks,
        // must yield byte-identical particle state after resolution:
        // parallelism is a pure optimization for collision too (ARCHITECTURE.md §5),
        // exactly like the forces test above.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nworkers = 4\nparticle_radius = 3.0\nmin_radius = 20.0\nmax_radius = 80.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 200\n",
        );
        let mut sim = Sim::new(cfg, 7);
        // Dense 20x10 grid, spacing 2 < touch 6: guaranteed overlapping
        // collision chains (order-sensitive resolution).
        for (i, p) in sim.particles.iter_mut().enumerate() {
            p.x = 10.0 + (i % 20) as f32 * 2.0;
            p.y = 10.0 + (i / 20) as f32 * 2.0;
        }
        let before: Vec<Particle> = sim.particles.clone();
        let touch = touch_distance(sim.cfg.particle_radius);
        let x_size = sim.cfg.x_size as f32;
        let y_size = sim.cfg.y_size as f32;
        let cell = sim.collide_cell_size();
        let w = sim.cfg.workers as usize;
        let chunks = chunk_bounds(before.len(), w);

        // Serial reference: same chunks, plain loop, identical detection and
        // resolution bodies (mirrors collide() step for step).
        sim.collide_hash
            .rebuild(&before, sim.cfg.x_size, sim.cfg.y_size, cell);
        let mut bufs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); w];
        for (k, &(lo, hi)) in chunks.iter().enumerate() {
            sim.collide_hash
                .for_each_pair_in_range(&before, lo, hi, |i, j| {
                    let dx = wrap_delta(before[j].x - before[i].x, x_size);
                    let dy = wrap_delta(before[j].y - before[i].y, y_size);
                    if dx * dx + dy * dy <= touch * touch {
                        bufs[k].push((i, j));
                    }
                });
        }
        let mut particles = before.clone();
        for buf in &bufs {
            for &(i, j) in buf {
                let dx = wrap_delta(particles[j].x - particles[i].x, x_size);
                let dy = wrap_delta(particles[j].y - particles[i].y, y_size);
                let d2 = dx * dx + dy * dy;
                particles[i].vx = 0.0;
                particles[i].vy = 0.0;
                particles[j].vx = 0.0;
                particles[j].vy = 0.0;
                let (nx, ny, overlap) = if d2 == 0.0 {
                    (1.0f32, 0.0f32, touch)
                } else {
                    let d = d2.sqrt();
                    (dx / d, dy / d, touch - d)
                };
                particles[i].x -= nx * overlap * 0.5;
                particles[i].y -= ny * overlap * 0.5;
                particles[j].x += nx * overlap * 0.5;
                particles[j].y += ny * overlap * 0.5;
            }
        }
        for p in &mut particles {
            p.x = wrap_pos(p.x, x_size);
            p.y = wrap_pos(p.y, y_size);
        }

        // Real parallel path.
        sim.collide();

        // Non-vacuous: the reference must have actually resolved collisions.
        assert!(
            particles
                .iter()
                .zip(&before)
                .any(|(a, b)| a.x != b.x || a.y != b.y || a.vx != b.vx || a.vy != b.vy),
            "reference state unchanged: no collisions were detected"
        );
        for (i, (a, b)) in sim.particles.iter().zip(&particles).enumerate() {
            assert_eq!(a.x, b.x, "particle {i} x diverged");
            assert_eq!(a.y, b.y, "particle {i} y diverged");
            assert_eq!(a.vx, b.vx, "particle {i} vx diverged");
            assert_eq!(a.vy, b.vy, "particle {i} vy diverged");
        }
    }

    #[test]
    fn collision_found_across_collide_hash_cell_boundary() {
        // Guards the `cell >= touch` invariant of `collide_cell_size` (plan.md
        // §8.2): two particles touching across a cell boundary of the
        // collision-sized hash must still be detected and separated. With
        // radius 2 (touch 4) in a 100x100 world the collide cell is exactly 4,
        // so x = 4 is a boundary.
        let cfg = test_config(
            "x_size = 100\ny_size = 100\nparticle_radius = 2.0\nmin_radius = 20.0\nmax_radius = 80.0\n\n\
             [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n",
        );
        let mut sim = Sim::new(cfg, 1);
        assert_eq!(sim.collide_cell_size(), 4.0);
        sim.particles[0].x = 3.0;
        sim.particles[0].y = 10.0;
        sim.particles[1].x = 4.9; // 1.9 apart: touching, cells (0,·) and (1,·)
        sim.particles[1].y = 10.0;
        // Give them velocity so the "stop" asserts below are non-vacuous.
        sim.particles[0].vx = 3.5;
        sim.particles[0].vy = -1.25;
        sim.particles[1].vx = -2.0;
        sim.particles[1].vy = 0.75;
        sim.collide();
        let (a, b) = (&sim.particles[0], &sim.particles[1]);
        assert_eq!((a.vx, a.vy), (0.0, 0.0), "cross-boundary pair not stopped");
        assert_eq!((b.vx, b.vy), (0.0, 0.0), "cross-boundary pair not stopped");
        let d = wrap_delta(b.x - a.x, 100.0);
        assert!(
            d.abs() >= 4.0 - 1e-5,
            "particles still overlapping after separation: {d}"
        );
        assert!(a.x < 3.0, "particle 0 should be pushed left, got {}", a.x);
        assert!(b.x > 4.9, "particle 1 should be pushed right, got {}", b.x);
    }

    #[test]
    fn workers_changes_output_but_is_self_consistent() {
        // Documents the ARCHITECTURE.md §7 disclaimer: `workers` is part of the
        // determinism tuple. Changing it reorders f32 additions (different
        // rounding), so the outputs differ — but any fixed `workers` value
        // reproduces itself exactly (ARCHITECTURE.md §7).
        let base = "x_size = 100\ny_size = 100\ninitial_speed = 0.0\n\n\
                    [[particles]]\ncolor = \"#ff0000\"\ncount = 30\n\n\
                    [[particles]]\ncolor = \"#00ff00\"\ncount = 30\n\n\
                    [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#00ff00\"\nattraction = 0.7\n";
        // The top-level `workers` key must precede the table headers.
        let mut one = Sim::new(test_config(&format!("workers = 1\n{base}")), 12345);
        let mut eight_a = Sim::new(test_config(&format!("workers = 8\n{base}")), 12345);
        let mut eight_b = Sim::new(test_config(&format!("workers = 8\n{base}")), 12345);
        for _ in 0..10 {
            one.tick();
            eight_a.tick();
            eight_b.tick();
        }
        assert_ne!(
            snapshot(&one),
            snapshot(&eight_a),
            "workers = 1 and workers = 8 must produce different states"
        );
        assert_eq!(
            snapshot(&eight_a),
            snapshot(&eight_b),
            "two runs with the same workers must be identical"
        );
    }

    #[test]
    fn chunked_forces_match_independent_pair_sum() {
        // Independent oracle (review finding): accumulate forces with a raw
        // O(n²) pair loop — no spatial hash at all — grouped by the same
        // chunks and folded in the same order. Where the hash's pair order
        // equals the raw loop's (small-grid fallback; or the 3×3 scan with
        // every particle in one cell), `forces()` must match the oracle
        // bit-for-bit. This pins the chunk partition + fold against
        // hash-independent code, including uneven chunks and w > n.

        // Case 1: small grid (nx, ny < 3) → the hash uses its O(n²) fallback,
        // whose pair order IS the raw nested loop. Uneven chunks: 100 / 6.
        let toml = "x_size = 100\ny_size = 100\nworkers = 6\ninitial_speed = 0.0\n\n\
                    [[particles]]\ncolor = \"#ff0000\"\ncount = 100\n\n\
                    [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#ff0000\"\nattraction = 0.8\n";
        let cfg = test_config(toml);
        let mut sim = Sim::new(cfg.clone(), 3);
        for (i, p) in sim.particles.iter_mut().enumerate() {
            p.x = (i as f32 * 37.7) % 100.0;
            p.y = (i as f32 * 61.3) % 100.0;
        }
        assert_force_oracle(&cfg, &mut sim, 6);

        // Case 2: more chunks than particles (w = 8 > n = 2): mostly-empty
        // chunks must be harmless and the single pair handled exactly once.
        let toml2 = "x_size = 100\ny_size = 100\nworkers = 8\ninitial_speed = 0.0\n\n\
                     [[particles]]\ncolor = \"#ff0000\"\ncount = 2\n\n\
                     [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#ff0000\"\nattraction = 1.0\n";
        let cfg2 = test_config(toml2);
        let mut sim2 = Sim::new(cfg2.clone(), 5);
        sim2.particles[0].x = 10.0;
        sim2.particles[0].y = 10.0;
        sim2.particles[1].x = 20.0;
        sim2.particles[1].y = 10.0;
        assert_force_oracle(&cfg2, &mut sim2, 8);

        // Case 3: 3×3 scan path (nx = ny = 3) with every particle in one cell
        // (0,0), so the scan's only non-empty cell visit yields ascending j —
        // exactly the raw loop's inner order. `max_radius = 40` must be set
        // explicitly: with the default 80 the cell is 80 → nx = 2 and the
        // O(n²) fallback would run instead of the 3×3 path. 10×10 lattice,
        // all pairs within the reach (max distance ≈ 31.8 < 40 = max_radius);
        // `min_radius = 20` keeps some pairs in the repel region and the rest
        // in the tent, exercising both branches of the magnitude.
        let toml3 = "x_size = 100\ny_size = 100\nworkers = 4\nmin_radius = 20.0\nmax_radius = 40.0\ninitial_speed = 0.0\n\n\
                     [[particles]]\ncolor = \"#ff0000\"\ncount = 50\n\n\
                     [[particles]]\ncolor = \"#00ff00\"\ncount = 50\n\n\
                     [[particles-attraction]]\nparticle_a = \"#ff0000\"\nparticle_b = \"#00ff00\"\nattraction = 0.9\n";
        let cfg3 = test_config(toml3);
        let mut sim3 = Sim::new(cfg3.clone(), 9);
        for (i, p) in sim3.particles.iter_mut().enumerate() {
            p.x = 10.0 + (i % 10) as f32 * 2.5;
            p.y = 10.0 + (i / 10) as f32 * 2.5;
        }
        assert_force_oracle(&cfg3, &mut sim3, 4);
    }

    /// Oracle for [`chunked_forces_match_independent_pair_sum`]: run
    /// `sim.forces()` and compare every resulting velocity against a raw O(n²)
    /// pair accumulation grouped by the same `w` chunks and folded in the same
    /// order (bit-for-bit). Only valid where the hash's pair order equals the
    /// raw loop's — true for the callers above. Mirrors the production pair
    /// body exactly (plan.md §1.4), including the scalar Particle Life inputs
    /// computed the same way as [`Sim::forces`].
    fn assert_force_oracle(cfg: &Config, sim: &mut Sim, w: usize) {
        let n = sim.particles.len();
        let dt = cfg.dt;
        let x_size = cfg.x_size as f32;
        let y_size = cfg.y_size as f32;
        let force_scale = cfg.force_scale;
        let min_radius = cfg.min_radius;
        let max_radius = cfg.max_radius;
        let max_radius2 = max_radius * max_radius;
        let mid = (cfg.min_radius + max_radius) * 0.5;
        let inv_half_range = 2.0 / (max_radius - cfg.min_radius);
        let repel = cfg.repel;

        let mut accs = vec![vec![(0.0f32, 0.0f32); n]; w];
        for (k, acc) in accs.iter_mut().enumerate() {
            let (lo, hi) = (k * n / w, (k + 1) * n / w);
            for i in lo..hi {
                for j in (i + 1)..n {
                    let dx = wrap_delta(sim.particles[j].x - sim.particles[i].x, x_size);
                    let dy = wrap_delta(sim.particles[j].y - sim.particles[i].y, y_size);
                    let d2 = dx * dx + dy * dy;
                    if d2 >= max_radius2 {
                        continue;
                    }
                    if d2 == 0.0 {
                        continue;
                    }
                    let d = d2.sqrt();
                    if d >= max_radius {
                        continue; // sqrt rounded up to the boundary (see the pair body)
                    }
                    let a = cfg.attraction[sim.particles[i].color_index as usize]
                        [sim.particles[j].color_index as usize];
                    let raw =
                        force_magnitude_particle_life(a, d, min_radius, mid, inv_half_range, repel);
                    let m = raw * force_scale;
                    if m == 0.0 {
                        continue; // force_scale == 0.0, or an exact-zero factor
                    }
                    let inv = 1.0 / d;
                    let (ux, uy) = (dx * inv, dy * inv);
                    acc[i].0 += ux * m;
                    acc[i].1 += uy * m;
                    acc[j].0 -= ux * m;
                    acc[j].1 -= uy * m;
                }
            }
        }
        let (first, rest) = accs.split_first_mut().unwrap();
        for other in rest {
            for (f, o) in first.iter_mut().zip(other.iter()) {
                f.0 += o.0;
                f.1 += o.1;
            }
        }

        sim.forces();
        for (i, p) in sim.particles.iter().enumerate() {
            assert_eq!(p.vx, first[i].0 * dt, "particle {i} vx (workers {w})");
            assert_eq!(p.vy, first[i].1 * dt, "particle {i} vy (workers {w})");
        }
    }

    #[test]
    fn sim_tolerates_unvalidated_workers_zero() {
        // `Config` fields are public, so a library consumer can construct a
        // config directly and bypass `resolve`'s 1..=64 check. Sim::new must
        // normalize `workers` (zero would silently disable the force step;
        // huge values are an OOM hazard) — here it must behave exactly like
        // workers = 1.
        let base = Config {
            x_size: 100,
            y_size: 100,
            dt: 0.1,
            particle_radius: 2.0,
            min_radius: 20.0,
            max_radius: 80.0,
            repel: 1.0,
            friction: 0.5,
            initial_speed: 10.0,
            force_scale: 1.0,
            workers: 0,
            spawn_grace: 1,
            palette: vec![
                crate::config::Color::parse("#ff0000").unwrap(),
                crate::config::Color::parse("#00ff00").unwrap(),
            ],
            initial_counts: vec![30, 30],
            masses: vec![1.0, 1.0],
            sources: vec![],
            attraction: vec![vec![0.0, 0.7], vec![0.7, 0.0]],
            transformations: vec![],
        };
        let mut clamped = Sim::new(
            Config {
                workers: 0,
                ..base.clone()
            },
            1,
        );
        let mut w1 = Sim::new(Config { workers: 1, ..base }, 1);
        for _ in 0..3 {
            clamped.tick();
            w1.tick();
        }
        assert_eq!(snapshot(&clamped), snapshot(&w1));
    }
}
