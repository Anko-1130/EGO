//! Quantum-inspired optimization primitives for AOI.
//!
//! This crate runs entirely on classical CPUs. It implements QUBO/Ising
//! representations and deterministic simulated annealing; it does not
//! execute quantum circuits or claim quantum advantage.

mod qubo;

pub use qubo::{
    AnnealingConfig, IsingModel, QuboError, QuboModel, QuboSolution, QuboTerm,
};

pub const ENGINE_NAME: &str = "AOI Quantum-Inspired Classical Optimizer";
