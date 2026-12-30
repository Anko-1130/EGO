# AOI bounded symbolic logic kernel

Status: deterministic propositional verification is integrated into the local task-planning path.

## Supported representation

The native AOI logic module accepts a typed AST with:
- atoms;
- negation;
- conjunction and disjunction;
- implication;
- biconditional.

The planner may propose up to four formal checks. Each check contains a name, a set of premises, and one conclusion. The representation is structured JSON, not free-form source code. The runtime validates every AST before evaluation.

## Verification semantics

The verifier exhaustively enumerates all Boolean assignments for the distinct atoms, in deterministic lexical order.

For a premise set Γ and conclusion φ:
- entailed: every assignment satisfying all premises also satisfies the conclusion;
- not_entailed: a counterexample assignment satisfies every premise and falsifies the conclusion;
- inconsistent_premises: no assignment satisfies all premises.

Inconsistent premises are not reported as a proof. This avoids treating classical explosion as evidence that a proposed conclusion is justified.

A check's premises are still assumptions. Logical entailment proves only that the conclusion follows from those encoded premises; it does not establish that the premises describe the world correctly. The model cannot self-certify evidence by writing it into the AST.

## Resource limits

The implementation is deliberately bounded:
- at most 16 distinct atoms (65,536 assignments);
- at most 16 premises;
- at most 16 children in a conjunction/disjunction;
- at most 256 AST nodes across a check;
- maximum AST nesting depth 64;
- atom labels at most 64 UTF-8 bytes, non-empty, trimmed, and without control characters;
- at most four formal checks per planning result.

Malformed or over-limit expressions reject the structured plan rather than silently skip the check. The ordinary fallback plan remains available.

## Integration

The reasoning planner can emit explicit formal checks only for unambiguous symbolic constraints. The server independently recomputes all results; model-supplied result fields are ignored. The computed status, examined-assignment count, atom list, and any counterexample are serialized into the task plan consumed by the analysis process.

This gives the analysis process an auditable, deterministic result that can expose missing premises or contradictions before free-form synthesis.

## Tests

Unit tests cover:
- modus ponens;
- non-entailment with a concrete counterexample;
- inconsistent premise sets;
- tautology and biconditional evaluation;
- compositional conjunction, disjunction, and implication;
- malformed atoms, invalid arity, depth limits, and atom limits;
- deterministic assignment order;
- planner integration and recomputation of model-proposed checks.

Run the standard workspace formatting, test, Clippy, and AArch64 build workflow.

## Deliberate limits

This is a bounded propositional engine, not first-order logic, arithmetic theorem proving, temporal logic, modal logic, a probabilistic reasoner, or a natural-language semantic parser. It verifies only the formula the model or trusted caller supplied. It does not translate arbitrary Japanese or English sentences into a validated formal representation and does not independently authenticate facts.

The component is a verifiable reasoning primitive, not evidence of AGI or general intelligence.
