//! Seeded PRNG wrapper.
//!
//! A `ChaCha8Rng` seeded from a u64, used for initial particle placement and
//! any other randomness so runs are reproducible: the same seed always yields
//! the same sequence (ARCHITECTURE.md §7).

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Seeded PRNG for reproducible randomness.
///
/// `Clone`/`PartialEq` exist so tests can snapshot the stream and assert that
/// a code path consumed (or did not consume) randomness.
#[derive(Clone, PartialEq)]
pub struct Rng(ChaCha8Rng);

impl Rng {
    /// Create an RNG from a u64 seed.
    pub fn new(seed: u64) -> Self {
        Self(ChaCha8Rng::seed_from_u64(seed))
    }

    /// Uniform f32 in `[lo, hi)`.
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        use rand::RngExt;
        self.0.random_range(lo..hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_produces_identical_sequences() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..32 {
            assert_eq!(a.range(0.0, 1000.0), b.range(0.0, 1000.0));
        }
    }

    #[test]
    fn different_seeds_produce_different_sequences() {
        let mut a = Rng::new(1);
        let mut b = Rng::new(2);
        let va = a.range(0.0, 1.0);
        let vb = b.range(0.0, 1.0);
        assert_ne!(va, vb, "seeds 1 and 2 should diverge immediately");
    }

    #[test]
    fn range_stays_within_bounds() {
        let mut rng = Rng::new(7);
        for _ in 0..1000 {
            let v = rng.range(-5.0, 5.0);
            assert!((-5.0..5.0).contains(&v), "value {v} out of range");
        }
    }
}
