# AOI Quantum-Inspired Optimization

## Scope and terminology

AOI's quantum-inspired module is a **classical CPU implementation**. It does not
run quantum circuits, require a quantum processor, call a quantum cloud service,
or establish quantum advantage. The initial implementation provides:

- QUBO (Quadratic Unconstrained Binary Optimization) objective representation.
- Exact QUBO-to-Ising energy-preserving conversion.
- Deterministic simulated annealing with bounded schedules and memory.
- Input validation and reproducible seeds.

The Ising representation is mathematically compatible with formulations used
by quantum annealers, while the solver in this repository is a classical
Metropolis-style annealer.

## Why this belongs in AOI

Many cognitive control problems can be represented as discrete optimization:
selecting a set of hypotheses, allocating a limited reasoning budget, choosing
memory candidates, or balancing utility against resource cost. QUBO gives
these choices a common objective representation. It is a substrate for future
measured integrations, not evidence that AOI already has quantum cognition.

## Safety and resource bounds

The solver currently limits models to 256 binary variables and 32,768 pairwise
terms. Annealing schedules are validated and bounded. Inputs must be finite,
and self-interactions are rejected to keep the QUBO convention unambiguous.
A fixed seed makes runs reproducible. Callers must benchmark solution quality,
latency, and energy against exact search for small problems and established
classical heuristics for larger problems before using it in a critical path.

## Next research directions

1. Compare simulated annealing, greedy local search, and exact solvers on the
   same AOI planning and memory-selection benchmarks.
2. Evaluate tensor-network / low-rank methods for compressing model weights,
   with perplexity and downstream reasoning quality as constraints.
3. Add adaptive resource allocation only after the optimizer beats a simpler
   baseline under a fixed quality and power budget.
4. Explore quantum hardware only as an optional research comparison; AOI's
   normal runtime must remain independent of it.
