# PR #15–18 capability integration map

## Decision

PRs #15–18 are historical, closed, unmerged branches based on overlapping generations of the server runtime. They are not merged as four independent changesets. Doing so would reintroduce parallel implementations of the dialogue API, cognition orchestration, reasoning control, and storage interfaces that the current EAB/AHC/PECP + AOI-owned runtime has since consolidated.

The integration target is the current workspace architecture. Functionality is reused or reconciled by capability, not by importing every old file.

## Capability mapping

| Historical PR | Capability strand | Current canonical implementation | Integration decision |
|---|---|---|---|
| #15 | Japanese-first LINGUA parsing, semantic frames, role arguments, polarity, modality, ambiguity, coreference | `crates/aoi-core/src/lingua.rs` | Keep one parser and extend the current LINGUA contract. Do not add the old `ego-server/src/lingua.rs` as a competing parser. |
| #15 | Evidence-linked concepts, typed semantic relations, contradiction-aware knowledge | `crates/aoi-core/src/eab.rs`, `crates/aoi-core/src/theory.rs`, `crates/pecp/src/knowledge.rs` | Use EAB as the semantic graph, PECP as durable journal/governance, and the theory kernel for bounded derivation. Do not revive the old JSON knowledge store. |
| #15 | Dependency-aware task ordering and motivational prioritization | `crates/aoi-core/src/eab.rs`, `crates/aoi-core/src/runtime.rs` | Current EAB performs bounded DAG validation/topological ordering; AHC motivational priorities adjust only ready-task priority. The old standalone JSON `PlanStore` is not copied because PECP is the durable journal. Explicit per-step `InProgress/Succeeded/Failed/Skipped` lifecycle persistence from the old planner remains a distinct gap, not a claimed port. |
| #15 | Semantic response composition | `crates/ego-server/src/reasoning.rs`, `crates/aoi-llm/src/reasoning.rs` | Keep generation and reasoning in the current local inference path; do not duplicate the obsolete native-cognition response layer. |
| #16 | AOI-owned tokenizer, Transformer, tensor/autograd, training, checkpoints, local inference | `crates/aoi-llm/src/{tokenizer,tensor,model,training,checkpoint,reasoning}.rs`, `crates/ego-server/src/inference.rs` | These are already canonical workspace crates and the server's local inference adapter. Preserve local-only inference and training. |
| #17 | Fear, guilt, anger, love, trust, attachment and appraisal dynamics | `crates/pathos/src/human_affect.rs`, `crates/pathos/src/{engine,dynamics,observation}.rs` | Keep one PATHOS state machine and PECP replay integration. Do not duplicate the previous branch's alternate event/journal structures. |
| #17 | Persistent relational/moral evidence and deterministic replay | `crates/pecp/src/{core,ledger,memory_access}.rs` | PECP remains the sole durable and governed record. Affect signals do not grant action authority. |
| #18 | Propositional logic, formal proof checks, calibration/metacognition | `crates/aoi-llm/src/{logic,formal,reasoning}.rs`, `crates/pecp/src/{reflection,knowledge}.rs` | Preserve independently recomputed proof checks, bounded search, and outcome-linked calibration. |
| #18 | Mixed precision, quantization, KV cache, and shared-row-basis compression | `crates/aoi-llm/src/model.rs`, `crates/aoi-llm/src/checkpoint.rs`, `crates/aoi-llm/src/row_basis.rs` | These implementations are present in the current model path. Preserve versioned local formats and compatibility paths. Storage reduction tests do not by themselves prove device-level speed or energy gains. |
| #18 | Japanese/English linguistic cues and dialogue context | `crates/aoi-core/src/lingua.rs` | Consolidate cues into the current parser and typed semantic frames rather than maintaining a separate cue-only analyzer. |

## Current integration increments

The current integration branch extends the canonical architecture in these ways:

1. A single LINGUA observation can retain up to 3 semantic frames, 15 concepts and 13 typed relations. The 28 cognitive tags, one `lingua` domain tag and 3 EAB metadata tags fit PECP's 32-tag record limit.
2. Resolved reference links, unresolved candidate referents, case-role ambiguity, scope ambiguity, predicate attachment, coordination alternatives and adjacent clause order are stored as bounded, low-confidence, evidence-linked graph relations. At most 6 ambiguity records and 12 total contextual links are retained. They are candidates, not verified coreference, causality or logical implication.
3. EAB's 128-observation attention-managed working memory is separated from its 1,024-record semantic graph replay window. Replay remains bounded; older evidence can be outside the reconstructed graph.
4. The Horn theory engine derives only from explicit, admitted rules. A separate bounded induction pass proposes cross-relation compositions (`R1(x, y) AND R2(y, z) => R3(x, z)`) from provenance-separated graph evidence; no induced rule enters the executable rule set.
5. Theory induction requires distinct, non-empty event provenance across each of the three participating edges and across independent examples. Shared or missing event IDs do not count as independent support. The 20,000-step budget counts paths even when no closure edge is found. Counterexamples are counted by distinct endpoint pairs, not repeated path enumerations.

## External-service boundary

The current server manifest depends on local workspace crates and the Axum/Tokio server stack; the AOI LLM crate depends on the local quantum crate plus serialization. The current server manifest does not add an HTTP inference client, API-key provider, or remote model fallback. The current AOI language and reasoning path is local code. The server's ordinary HTTP listener is for the AOI application itself, not an external inference provider.

Any future dependency or code path that introduces hosted inference, an external LLM, remote generation, or an unapproved data-fetching client must be rejected against AOI's external-API-zero requirement.

## Scope boundary

This map documents architectural reconciliation and canonical-module ownership. It does not mean the four historical PR branches have been merged, nor that every heuristic described by those old PRs became a general human-level capability. Language parsing remains bounded; one-shot learning means one-exposure semantic encoding and durable reuse within the replay horizon, not guaranteed perfect understanding of arbitrary ambiguous material or an immediate Transformer weight update.
