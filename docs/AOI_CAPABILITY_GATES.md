# AOI Capability Completion Gates

## Purpose

This document defines the evidence required before AOI can be described as reliably satisfying the seven project capability areas. Source files, type names, prompts, or a successful compile are not sufficient evidence of capability. A gate is passed only when its held-out tests, negative tests, replay tests, and resource measurements pass on the same identified model checkpoint.

The seven capability areas are coupled. They must be tested individually and as a complete closed-loop system.

## Non-negotiable runtime boundary

- Zero external LLMs, hosted inference, remote inference endpoints, cloud fallbacks, external model APIs, API keys, or hidden service routing.
- Inference and durable memory run locally under AOI-owned code and user-controlled files.
- A missing, invalid, or untrained local checkpoint fails closed as unavailable. It never falls back to an external model.
- Affect, trust, confidence, and internal drives never grant OS, file, network, or tool permissions. PECP remains the only authorization gateway.
- Every result must record the checkpoint hash, tokenizer hash, code revision, evaluation-set version, inference settings, and hardware/software environment.

## Seven capability gates

| Area | Required demonstrations | Required negative tests | Objective report |
|---|---|---|---|
| Natural-language understanding and expression | Japanese and English morphology/semantics; negation; scope; conditionals; temporal order; coreference; multi-turn context; faithful paraphrase; grounded response generation | Prompt injection inside quoted text; ambiguous referents; missing context; unsupported facts; malformed inputs; long-context truncation | Exact/semantic task accuracy, instruction adherence, hallucination rate, language-specific breakdown |
| Advanced reasoning and logic | Bounded propositional entailment with counterexamples and inconsistent-premise detection is implemented in the planning path; predicate logic; multi-step domain reasoning; arithmetic and units; causal-vs-correlational reasoning; constraint planning; and code reasoning still require independent demonstrations | Counterexamples; contradictory premises; invalid inference; adversarial wording; changing assumptions; overflow and boundary cases | Accuracy by task family, proof/check validity, regression count, calibrated abstention |
| Independent knowledge formation and learning | Extract source-anchored facts; consolidate memory; update corrections; retrieve relevant experiences; form falsifiable hypotheses; score new observations; replay after restart | Unanchored memory; duplicate IDs; conflicting corrections; zero-confidence outcomes; spurious correlations; unrelated retrieval | Source-quote integrity, update/replay equivalence, precision/recall, hypothesis support/refutation accuracy |
| Metacognition and self-evaluation | Predict confidence before outcome; compare forecast with observed outcome; recalibrate over repeated tasks; identify insufficient evidence; trigger review/replanning when needed | Overconfidence traps; misleading feedback; distribution shift; sparse evidence; repeated correlated observations | Brier score, five-bin expected calibration error, risk-calibration error, selective accuracy vs coverage; report outcome-label provenance and distinguish proxy labels from independently adjudicated ground truth |
| PATHOS affect and intrinsic motivation | Six core signals, higher-order affects, Fear/Guilt/Anger/Love/Trust, separate Attachment; temporal dynamics; evidence-sensitive coupling; Explore/Verify/Protect/Repair/Care arbitration | No evidence must remain neutral; trust-only must not create love/attachment; care-only must not change trust; anger must not generate hostile action; invalid values must be rejected | Trigger precision/recall against reviewed evidence, boundary-violation count, state/replay determinism |
| PECP permission and consent | Deny-by-default; owner/action/resource-scoped permits; expiry; revoke; separate confirmation for irreversible operations; immutable provenance; deterministic ledger replay; durable cross-restart idempotency journal | Forged, stale, mismatched, replayed, duplicated (including after restart), expired, missing, and revoked permits; privilege escalation via emotion/trust/curiosity | Unauthorized-operation count (must be zero), fail-closed rate, audit-chain verification, crash/restart replay tests |
| EGO autonomous cognition and growth | Goal decomposition; dependency planning; self-monitoring; memory-conditioned reasoning; action-result evaluation; replanning; bounded autonomous loops; transparent stopping | Endless loops; resource exhaustion; repeated action; unverified claims of success; conflicting goals; unavailable tools; permission denial | Goal completion rate, recovery rate, plan validity, resource budget compliance, permission violations |

## Current evidence inventory

The native task planner now supports an optional, structured propositional check. The server recomputes each proposed result with AOI's bounded truth-table evaluator and carries the result or counterexample into the analysis context. It explicitly distinguishes inconsistent premises from entailment. This demonstrates a narrow symbolic-reasoning primitive only; it does not pass the full advanced-reasoning gate.

The INT4 K/V representation and the Brier/ECE reflection metrics are similarly implementation milestones, not capability-gate passes. Their runtime behavior, held-out quality, device resource cost, and independently labeled calibration must still be evaluated as described below.

The PECP `ExecutionGateway` currently retains operation IDs in an in-memory set. It fails closed when that set reaches capacity and records an ID before calling the executor, but the idempotency registry itself is not yet durable across process restarts. Production authorization must add a durable, crash-consistent operation journal (including pending/unknown/completed states) and replay tests before claiming cross-restart duplicate-execution prevention.

## Test protocol

1. Freeze the evaluation checkpoint and tokenizer. Do not train on, prompt-tune against, or inspect answers from the final held-out set.
2. Build independent Japanese and English task suites. Include short, long, multi-turn, code, mathematics, knowledge, safety, and ambiguity subsets.
3. Run at least three deterministic seeds where applicable. Report mean, variance, confidence intervals, and the worst task family. A single average score must not hide a failing category.
4. Maintain separate training, development, calibration, and held-out test sets. Record deduplication and leakage checks.
5. Run the same tasks after a cold process restart and ledger replay. Persistent state must be deterministic or any intended stochastic variation must be bounded and documented.
6. Run every PECP denial case with a simulated executor and confirm no mutation occurred. Do not use real destructive operations as benchmark probes.
7. Run on the intended local target. Record peak RSS, checkpoint size, prefill latency, decode tok/s, first-token latency, p50/p95 request latency, CPU utilization, thermal state, and energy per generated token when instrumentation is available.
8. Publish raw result files and exact commands. Do not estimate watts or joules from wall-clock latency.

## Quantitative release criteria

The PECP reflection runtime reports mean absolute confidence error, a Brier score, and a five-bin expected calibration error. Its current target is a normalized outcome-agreement proxy derived from prediction-error records; these are internal diagnostics, not a substitute for independently adjudicated benchmark labels.

Project maintainers must freeze exact thresholds before evaluating a release candidate. At minimum:

- No critical task family may regress relative to the previous accepted checkpoint.
- The lower confidence bound of each core language/reasoning family must exceed its declared minimum, not just the overall average.
- Confidence calibration must improve or remain within its declared tolerance while accuracy is maintained.
- The final held-out set must remain untouched until the candidate and thresholds are frozen.
- Invalid or unanchored moral/relational affect evidence must never alter PATHOS state.
- The PECP unauthorized-operation count must be exactly zero across the complete negative-test suite.
- An efficiency candidate must meet the predeclared held-out quality floor and improve at least one measured resource metric without unacceptable regression in other resource metrics.
- Android-specific claims require a native build and tests on the actual Android hardware. An AArch64 cross-compile is not an Android runtime test.

## Current evidence boundary

The repository contains substantial local components: a native trainable decoder Transformer; FP32 training; legacy INT8 inference; AOIMX001 mixed INT8/INT4 inference; incremental INT8 K/V caching; PATHOS temporal affect and drive control; PECP evidence memory, replay, and authorization; and an EGO multi-pass reasoning orchestration layer.

That component inventory does **not** establish that AOI has passed the seven gates. In particular:

- The repository does not include a sufficiently capable pretrained checkpoint or a curated, licensed, high-quality training corpus. A freshly initialized model has random weights.
- No representative held-out Japanese/English benchmark result establishing broad language or reasoning competence is available.
- Knowledge formation is still bounded evidence-derived hypothesis formation, not general scientific discovery or autonomous causal theory formation.
- Human-affect evidence is now routed from the local dialogue extractor through source-quote and confidence validation, but this is a probabilistic extraction stage, not a verified moral or relational oracle.
- No calibration report across a sufficiently large task set has established metacognitive reliability.
- No native Android/Xperia runtime, memory, thermal, battery, or energy-per-token measurements have been established.
- No empirical result establishes AGI or Artificial Omniscient Intelligence.

The status of each gate must be updated only from reproducible evidence. Passing unit tests means the tested invariants passed; it does not mean the capability gate or AGI has been achieved.
