use std::fmt;

const MAX_VARIABLES: usize = 256;
const MAX_TERMS: usize = 32_768;
const MAX_ABS_COEFFICIENT: f64 = 1.0e12;
const MAX_PROPOSED_MOVES: usize = 2_000_000;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuboTerm {
    pub left: usize,
    pub right: usize,
    pub coefficient: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct QuboModel {
    linear: Vec<f64>,
    quadratic: Vec<QuboTerm>,
    offset: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnnealingConfig {
    pub initial_temperature: f64,
    pub final_temperature: f64,
    pub temperature_steps: usize,
    pub sweeps_per_temperature: usize,
    pub seed: u64,
}

impl Default for AnnealingConfig {
    fn default() -> Self {
        Self {
            initial_temperature: 4.0,
            final_temperature: 0.02,
            temperature_steps: 96,
            sweeps_per_temperature: 24,
            seed: 0x0A01_2026_1229,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct QuboSolution {
    pub bits: Vec<bool>,
    pub selected_indices: Vec<usize>,
    pub energy: f64,
    pub accepted_moves: usize,
    pub proposed_moves: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IsingModel {
    /// Local-field coefficients in E(s) = offset + sum(h_i*s_i) + sum(J_ij*s_i*s_j).
    pub local_fields: Vec<f64>,
    pub couplings: Vec<QuboTerm>,
    pub offset: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuboError {
    EmptyModel,
    TooManyVariables,
    TooManyTerms,
    InvalidCoefficient,
    InvalidIndex,
    SelfInteraction,
    InvalidTemperature,
    InvalidSchedule,
}

impl fmt::Display for QuboError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for QuboError {}

impl QuboModel {
    pub fn new(linear: Vec<f64>, quadratic: Vec<QuboTerm>, offset: f64) -> Result<Self, QuboError> {
        if linear.is_empty() {
            return Err(QuboError::EmptyModel);
        }
        if linear.len() > MAX_VARIABLES {
            return Err(QuboError::TooManyVariables);
        }
        if quadratic.len() > MAX_TERMS {
            return Err(QuboError::TooManyTerms);
        }
        if !offset.is_finite()
            || offset.abs() > MAX_ABS_COEFFICIENT
            || linear
                .iter()
                .any(|value| !value.is_finite() || value.abs() > MAX_ABS_COEFFICIENT)
            || quadratic.iter().any(|term| {
                !term.coefficient.is_finite() || term.coefficient.abs() > MAX_ABS_COEFFICIENT
            })
        {
            return Err(QuboError::InvalidCoefficient);
        }
        for term in &quadratic {
            if term.left >= linear.len() || term.right >= linear.len() {
                return Err(QuboError::InvalidIndex);
            }
            if term.left == term.right {
                return Err(QuboError::SelfInteraction);
            }
        }
        Ok(Self {
            linear,
            quadratic,
            offset,
        })
    }

    pub fn variable_count(&self) -> usize {
        self.linear.len()
    }

    pub fn energy(&self, bits: &[bool]) -> Result<f64, QuboError> {
        if bits.len() != self.linear.len() {
            return Err(QuboError::InvalidIndex);
        }
        let mut energy = self.offset;
        for (index, active) in bits.iter().enumerate() {
            if *active {
                energy += self.linear[index];
            }
        }
        for term in &self.quadratic {
            if bits[term.left] && bits[term.right] {
                energy += term.coefficient;
            }
        }
        Ok(energy)
    }

    /// Convert x_i in {0,1} to spin s_i in {-1,+1}, using x_i=(1-s_i)/2.
    pub fn to_ising(&self) -> IsingModel {
        let mut local_fields: Vec<f64> = self
            .linear
            .iter()
            .map(|coefficient| -coefficient / 2.0)
            .collect();
        let mut couplings = Vec::with_capacity(self.quadratic.len());
        let mut offset = self.offset + self.linear.iter().sum::<f64>() / 2.0;
        for term in &self.quadratic {
            offset += term.coefficient / 4.0;
            local_fields[term.left] -= term.coefficient / 4.0;
            local_fields[term.right] -= term.coefficient / 4.0;
            couplings.push(QuboTerm {
                left: term.left,
                right: term.right,
                coefficient: term.coefficient / 4.0,
            });
        }
        IsingModel {
            local_fields,
            couplings,
            offset,
        }
    }

    /// Minimize the QUBO with bounded, deterministic classical simulated annealing.
    pub fn solve(&self, config: AnnealingConfig) -> Result<QuboSolution, QuboError> {
        validate_config(config, self.linear.len())?;
        let count = self.linear.len();
        let mut adjacency = vec![Vec::<(usize, f64)>::new(); count];
        for term in &self.quadratic {
            adjacency[term.left].push((term.right, term.coefficient));
            adjacency[term.right].push((term.left, term.coefficient));
        }

        let mut rng = XorShift64::new(config.seed);
        let mut bits: Vec<bool> = (0..count).map(|_| rng.next_bool()).collect();
        let mut current_energy = self.energy(&bits)?;
        let mut best_bits = bits.clone();
        let mut best_energy = current_energy;
        let mut accepted_moves = 0usize;
        let mut proposed_moves = 0usize;

        for step in 0..config.temperature_steps {
            let fraction = if config.temperature_steps == 1 {
                0.0
            } else {
                step as f64 / (config.temperature_steps - 1) as f64
            };
            let temperature = config.initial_temperature
                * (config.final_temperature / config.initial_temperature).powf(fraction);

            for _ in 0..config.sweeps_per_temperature.saturating_mul(count) {
                let index = rng.index(count);
                let sign = if bits[index] { -1.0 } else { 1.0 };
                let mut delta = sign * self.linear[index];
                for (neighbor, coefficient) in &adjacency[index] {
                    if bits[*neighbor] {
                        delta += sign * coefficient;
                    }
                }
                proposed_moves += 1;
                let accept = delta <= 0.0 || rng.unit_f64() < (-delta / temperature).exp();
                if accept {
                    bits[index] = !bits[index];
                    current_energy += delta;
                    accepted_moves += 1;
                    if current_energy < best_energy {
                        best_energy = current_energy;
                        best_bits.clone_from(&bits);
                    }
                }
            }
        }

        best_energy = self.energy(&best_bits)?;
        let selected_indices = best_bits
            .iter()
            .enumerate()
            .filter_map(|(index, active)| active.then_some(index))
            .collect();
        Ok(QuboSolution {
            bits: best_bits,
            selected_indices,
            energy: best_energy,
            accepted_moves,
            proposed_moves,
        })
    }
}

fn validate_config(config: AnnealingConfig, variable_count: usize) -> Result<(), QuboError> {
    if !config.initial_temperature.is_finite()
        || !config.final_temperature.is_finite()
        || config.initial_temperature <= 0.0
        || config.final_temperature <= 0.0
        || config.final_temperature > config.initial_temperature
    {
        return Err(QuboError::InvalidTemperature);
    }
    if config.temperature_steps == 0
        || config.temperature_steps > 10_000
        || config.sweeps_per_temperature == 0
        || config.sweeps_per_temperature > 100_000
        || config
            .temperature_steps
            .saturating_mul(config.sweeps_per_temperature)
            .saturating_mul(variable_count)
            > MAX_PROPOSED_MOVES
    {
        return Err(QuboError::InvalidSchedule);
    }
    Ok(())
}

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    fn next(&mut self) -> u64 {
        let mut value = self.0;
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        self.0 = value;
        value
    }

    fn next_bool(&mut self) -> bool {
        self.next() & 1 == 1
    }

    fn index(&mut self, upper: usize) -> usize {
        (self.next() as usize) % upper
    }

    fn unit_f64(&mut self) -> f64 {
        let mantissa = self.next() >> 11;
        mantissa as f64 / ((1u64 << 53) as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exhaustive_minimum(model: &QuboModel) -> f64 {
        let count = model.variable_count();
        (0usize..(1usize << count))
            .map(|mask| {
                let bits: Vec<bool> = (0..count).map(|index| mask & (1 << index) != 0).collect();
                model.energy(&bits).unwrap()
            })
            .fold(f64::INFINITY, f64::min)
    }

    #[test]
    fn energy_matches_expected_qubo() {
        let model = QuboModel::new(
            vec![-2.0, -1.0],
            vec![QuboTerm {
                left: 0,
                right: 1,
                coefficient: 4.0,
            }],
            3.0,
        )
        .unwrap();
        assert_eq!(model.energy(&[true, false]).unwrap(), 1.0);
        assert_eq!(model.energy(&[true, true]).unwrap(), 4.0);
    }

    #[test]
    fn ising_conversion_preserves_every_binary_state_energy() {
        let model = QuboModel::new(
            vec![-1.5, 0.25, 2.0],
            vec![
                QuboTerm {
                    left: 0,
                    right: 1,
                    coefficient: 1.2,
                },
                QuboTerm {
                    left: 1,
                    right: 2,
                    coefficient: -0.7,
                },
            ],
            0.4,
        )
        .unwrap();
        let ising = model.to_ising();
        for mask in 0usize..8 {
            let bits: Vec<bool> = (0..3).map(|index| mask & (1 << index) != 0).collect();
            let spins: Vec<f64> = bits
                .iter()
                .map(|active| if *active { -1.0 } else { 1.0 })
                .collect();
            let mut energy = ising.offset;
            for (index, spin) in spins.iter().enumerate() {
                energy += ising.local_fields[index] * spin;
            }
            for term in &ising.couplings {
                energy += term.coefficient * spins[term.left] * spins[term.right];
            }
            assert!((energy - model.energy(&bits).unwrap()).abs() < 1e-10);
        }
    }

    #[test]
    fn annealer_is_deterministic_and_finds_small_exact_minimum() {
        let model = QuboModel::new(
            vec![-3.0, -2.0, -2.5, -1.0],
            vec![
                QuboTerm {
                    left: 0,
                    right: 1,
                    coefficient: 5.0,
                },
                QuboTerm {
                    left: 1,
                    right: 2,
                    coefficient: 4.0,
                },
                QuboTerm {
                    left: 2,
                    right: 3,
                    coefficient: 3.0,
                },
                QuboTerm {
                    left: 0,
                    right: 3,
                    coefficient: 2.0,
                },
            ],
            0.0,
        )
        .unwrap();
        let config = AnnealingConfig {
            temperature_steps: 160,
            sweeps_per_temperature: 32,
            ..AnnealingConfig::default()
        };
        let first = model.solve(config).unwrap();
        let second = model.solve(config).unwrap();
        assert_eq!(first, second);
        assert!(first.energy <= exhaustive_minimum(&model) + 1e-9);
        assert!(first.proposed_moves > 0);
    }

    #[test]
    fn invalid_models_and_schedules_are_rejected() {
        assert_eq!(
            QuboModel::new(vec![f64::NAN], vec![], 0.0).unwrap_err(),
            QuboError::InvalidCoefficient
        );
        let model = QuboModel::new(vec![1.0], vec![], 0.0).unwrap();
        let invalid = AnnealingConfig {
            final_temperature: 5.0,
            ..AnnealingConfig::default()
        };
        assert_eq!(
            model.solve(invalid).unwrap_err(),
            QuboError::InvalidTemperature
        );
        assert_eq!(model.energy(&[]).unwrap_err(), QuboError::InvalidIndex);
    }
}
