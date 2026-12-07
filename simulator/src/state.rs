//! Sparse pure state conditioned on one sampled measurement history.

#[derive(Clone, Copy, Debug, Default)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}
impl Complex {
    pub fn norm(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    pub fn scale(self, x: f64) -> Self {
        Self {
            re: self.re * x,
            im: self.im * x,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Bits(pub Vec<u64>);
impl Bits {
    pub fn get(&self, i: usize) -> bool {
        self.0[i / 64] & (1u64 << (i % 64)) != 0
    }
    pub fn flip(&mut self, i: usize) {
        self.0[i / 64] ^= 1u64 << (i % 64);
    }
    pub fn set(&mut self, i: usize, value: bool) {
        if self.get(i) != value {
            self.flip(i);
        }
    }
}

pub struct State {
    pub branches: Vec<(Bits, Complex)>,
    pub classical: Bits,
    pub max_states: usize,
    pub peak_states: usize,
    pub discarded_weight: f64,
    rng: u64,
}
impl State {
    pub fn new(
        branches: Vec<(Bits, Complex)>,
        classical: Bits,
        seed: u64,
        max_states: usize,
    ) -> Result<Self, String> {
        let norm: f64 = branches.iter().map(|(_, a)| a.norm()).sum();
        if !norm.is_finite() || (norm - 1.).abs() > 1e-10 {
            return Err(format!("Input norm is {norm}, expected 1"));
        }
        if branches.is_empty() || branches.len() > max_states {
            return Err("Input exceeds state limit".into());
        }
        let peak_states = branches.len();
        Ok(Self {
            branches,
            classical,
            max_states,
            peak_states,
            discarded_weight: 0.,
            rng: seed,
        })
    }
    pub fn hadamard(&mut self, target: usize) -> Result<(), String> {
        // Pair states differing only in the target bit, reusing their bit strings.
        let word = target / 64;
        let mask = 1u64 << (target % 64);
        let mut input = std::mem::take(&mut self.branches);
        input.sort_unstable_by(|(a, _), (b, _)| {
            a.0.iter()
                .zip(&b.0)
                .enumerate()
                .map(|(i, (&x, &y))| {
                    let keep = if i == word { !mask } else { u64::MAX };
                    (x & keep).cmp(&(y & keep))
                })
                .find(|order| !order.is_eq())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let k = std::f64::consts::FRAC_1_SQRT_2;
        let mut input = input.into_iter().peekable();
        let mut expanded = 0;
        while let Some((mut x, a)) = input.next() {
            let partner = input.peek().is_some_and(|(y, _)| {
                x.0.iter()
                    .zip(&y.0)
                    .enumerate()
                    .all(|(i, (&u, &v))| u ^ v == if i == word { mask } else { 0 })
            });
            let (a0, a1, mut y) = if partner {
                let (y, b) = input.next().unwrap();
                if x.get(target) {
                    (b, a, y)
                } else {
                    (a, b, y)
                }
            } else {
                let y = x.clone();
                if x.get(target) {
                    (Complex::default(), a, y)
                } else {
                    (a, Complex::default(), y)
                }
            };
            x.set(target, false);
            y.set(target, true);
            let low = Complex {
                re: a0.re * k + a1.re * k,
                im: a0.im * k + a1.im * k,
            };
            let high = Complex {
                re: a0.re * k - a1.re * k,
                im: a0.im * k - a1.im * k,
            };
            self.branches.push((x, low));
            self.branches.push((y, high));
            expanded += 2;
            if expanded > self.max_states {
                return Err("Hadamard exceeds state limit".into());
            }
        }
        // Preserve the reference simulator's ordering for reproducible sampling.
        self.branches.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
        self.branches.retain(|(_, a)| {
            let weight = a.norm();
            if weight < 1e-30 {
                self.discarded_weight += weight;
                false
            } else {
                true
            }
        });
        self.peak_states = self.peak_states.max(self.branches.len());
        Ok(())
    }
    fn random(&mut self) -> f64 {
        // SplitMix64: deterministic sampling, not a cryptographic RNG.
        self.rng = self.rng.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        (z >> 11) as f64 / ((1u64 << 53) as f64)
    }
    pub fn measure_reset(&mut self, q: usize, c: usize) -> Result<(), String> {
        let mut p = [0., 0.];
        for (x, a) in &self.branches {
            p[x.get(q) as usize] += a.norm();
        }
        let total = p[0] + p[1];
        if !total.is_finite() || total <= 0. {
            return Err("Invalid measurement norm".into());
        }
        let result = self.random() * total >= p[0];
        let norm = p[result as usize].sqrt();
        if norm == 0. {
            return Err("Sampled zero-probability outcome".into());
        }
        self.branches.retain_mut(|(x, a)| {
            if x.get(q) != result {
                return false;
            }
            x.set(q, false);
            *a = a.scale(1. / norm);
            true
        });
        self.classical.set(c, result);
        Ok(())
    }
}
