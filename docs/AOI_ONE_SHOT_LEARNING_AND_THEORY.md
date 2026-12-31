# AOI One-Shot Semantic Learning and Theory Construction

## Purpose

This subsystem gives AOI a bounded path for retaining a useful semantic representation from one exposure, reusing it later, and composing retained evidence into explicit reasoning. It is designed to complement the native language model and EAB/AHC/PECP architecture rather than replace those systems.

## One-exposure learning path

1. LINGUA parses a Japanese or English utterance into bounded morphemes, semantic frames, role arguments, polarity, modality, tense, conditional markers, references, and ambiguity candidates.
2. The one-shot encoder converts up to three usable frames into stable frame anchors and typed relations. It preserves the distinction between positive, negative, double-negative, uncertain, modal, and conditional forms.
3. The encoder retains up to 3 semantic frames, 15 concepts and 13 typed relations per LINGUA observation (28 cognitive tags, plus the `lingua` domain tag and 3 PECP metadata tags, exactly within its 32-tag record limit). The resulting record stays within PECP's existing metadata-tag budget.
4. AoiRuntime commits the structured evidence through the existing PECP experience transaction. EAB updates its concept/relation candidate graph only after the PECP commit succeeds.
5. EAB reconstructs the semantic graph from the recent bounded window of PECP's append-only ledger after restart. The default EAB working-memory queue remains attention-managed at 128 observations, while semantic graph reconstruction scans up to the latest 1,024 PECP records. This separates short-term working memory from a wider durable semantic replay horizon. Records older than that bounded replay window are not guaranteed to be present in the rebuilt EAB graph.
6. Resolved coreference is retained as `corefers_to`; unresolved referents and non-coreference ambiguities (case-role attachment, scope, predicate attachment, and coordination) are retained as low-confidence candidate edges when alternatives exist. Consecutive frames receive a `next_clause` edge, preserving limited discourse order without asserting causality. A maximum of 6 ambiguity records and 12 total context links are encoded per observation; long expressions receive stable hashed anchors.\n7. AOI's reasoning context receives a bounded list of recalled premise relations and their evidence IDs, separately from newly derived theory candidates, so recalled claims can be reconsidered without confusing observation with inference.

The raw utterance is not copied into the EAB cognitive metadata projection. Concept labels and relation endpoints are extracted semantic terms; they remain untrusted evidence, not verified facts. English leading articles are normalized during subject extraction (for example, “a language component” maps to “language component”) so equivalent references can participate in later composition.

## Theory construction

The bounded first-order engine accepts explicit ground facts and Horn rules. It supports shared-variable unification, multi-premise rules, multi-hop forward chaining, contradiction detection, and evidence provenance.

The current EAB-to-theory adapter deliberately admits only relations for which a deduction rule is explicitly defined:

- `is_a`
- `part_of`
- `depends_on`
- `requires`

The deductive core does not assume that `causes`, `supports`, thematic roles, or arbitrary graph edges are transitive. The separate induction pass may inspect cross-relation compositions as candidates, but it does not use those candidates to derive facts. Negative relations remain signed evidence and are not silently converted to positive facts. A positive/negative pair is surfaced as a conflict rather than resolved by majority vote.

Each derived fact contains the rule identifier, inference depth, confidence attenuation, and bounded evidence IDs. Derived facts are logical consequences of the supplied premises and rules; they are not independent verification of the premises or proof of real-world truth.

## Induced rule hypotheses

In addition to applying the small, explicitly curated deduction rule set, AOI performs bounded discovery of relation-composition candidates in the EAB graph, including patterns of the form `R1(x, y) AND R2(y, z) => R3(x, z)`. The composition scan may find cross-predicate regularities; it does not add them to deduction rules.

For a relation composition, it looks for repeated evidence patterns of the form:

`R1(a, b)` and `R2(b, c)` and `R3(a, c)`

The familiar transitivity case is the special case where `R1 = R2 = R3`.

A positive supporting path is accepted only when all three participating edges have non-empty, pairwise-disjoint PECP event IDs. A candidate is emitted only after at least two complete supporting paths are disjoint from one another, unless a single supported path is explicitly disputed by counterevidence. Missing provenance and edges from the same event do not count as independent evidence. Counterexamples are deduplicated by endpoint pair. This is a conservative provenance proxy, not a statistical independence proof. The induction scan is bounded to 2,048 relation records, 20,000 path/closure checks, and 16 candidate rules.

If an explicit negative closure such as `not_R(a, c)` is present, the candidate is marked disputed and its counterexample evidence is retained. Missing direct evidence is not treated as a negative example.

Crucially, induced hypotheses are never inserted into the executable Horn rule set. They are presented to AOI as untrusted proposals for further examination only. They cannot by themselves justify deductions or authorize actions. This is evidence-driven rule-candidate discovery, not proof that a proposed relation is universally transitive or that AOI has discovered a new law of nature.

## Resource and integrity boundaries

The implementation uses deterministic ordered maps/sets and finite limits for input facts, rules, predicate arity, proof depth, bindings per rule, evidence IDs, and total inference steps. Truncated inference is reported explicitly.

PECP remains the durable commit and governance boundary. EAB does not promote a concept or relation to trusted knowledge by frequency alone. One exposure records a candidate; independent verification is still required before any trust promotion path can accept it. The one-shot projection stores up to 15 concepts and 13 relations (28 cognitive tags, plus one `lingua` tag and 3 metadata tags) in one PECP record. EAB reconstructs the semantic graph from up to 1,024 recent journal records, while its attention-managed working-memory queue remains 128 observations.

No external LLM, cloud inference API, hosted AI service, downloaded corpus, or new external runtime dependency is introduced by these modules.

## Meaning of "one-shot"

This is one-shot **semantic memory acquisition**: one clear exposure can be encoded, journaled, reconstructed, and reused without requiring repetition. It is not an online gradient update to Transformer weights, and it does not mean that AOI can correctly learn every arbitrary concept from one ambiguous sentence. Ambiguous or unsupported structures remain partial candidates, and neural parameter learning remains a separate local training process.

## Verification target

The workspace tests cover multi-frame one-exposure retention, resolved-reference persistence, polarity preservation, deterministic frame anchors, bounded fallback encoding, multi-hop deduction, cross-relation composition candidates, provenance independence, counterexample handling, evidence propagation, contradiction reporting, rejection of unbound rule variables, and runtime integration through one PECP commit. Full CI validation remains the acceptance gate for changes to the repository.
