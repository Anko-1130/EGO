# PECP: experience memory, reflection, and execution control

Status: first integrated implementation of PECP cognitive and execution-control services.

## 1. Responsibility boundary

PATHOS appraises situations, maintains affective state, and produces Drives. PECP consumes experiences and PATHOS outputs, stores verifiable experience records, recalls relevant history, evaluates outcomes, gradually consolidates personality and mood feedback, and mediates every operation that reaches its owned executor.

The intended feedback loop is:

```text
Experience / Observation
       |
       v
PECP associative recall + hippocampal episode replay
       |
       v
Memory-adjusted appraisal context
       |
       v
PATHOS: 4-level top-down prediction / bottom-up residual
       |
       v
Co-active affect channels + interaction profile
       |
       v
Affect -> Drives, with confidence-calibrated metacognitive regulation
       |
       v
Observed outcome -> reward and hierarchical prediction errors
       |
       v
Metacognitive calibration: forecast confidence vs observed accuracy
       |
       v
PECP records regulated affect + forecast + observed outcome
       |
       v
Self-reflection and systems-memory consolidation
       |
       +----> gradual personality consolidation
       |
       +----> mood-baseline feedback
       |
       v
Next experience is evaluated with the updated history
```

Execution is a separate gated path:

```text
PATHOS Drive / explicit user command
       |
       v
PECP ExecutionGateway
       |
       +--> trusted resource classification
       +--> authenticated user intent, when required
       +--> scoped consent and expiry validation
       +--> irreversible-action confirmation
       +--> sandbox verification for code execution
       +--> operation replay check
       |
       v
Opaque AuthorizedOperation capability
       |
       v
PECP-owned Executor
       |
       v
ExecutionFeedback
       |
       v
Experience ledger + self-evaluation
```

PECP does not allow a PATHOS Drive to call an executor directly.

## 2. Experience record and persistent ledger

Each experience stores:

- The original normalized PATHOS event.
- The original appraisal context and the memory-adjusted context actually used.
- Domain tags for associative recall.
- Predicted and observed outcome valence.
- Predicted and observed risk.
- Whether the experience involved exploration, verification, persistence, or replanning.
- The affect vector after outcome-based prediction-error feedback.
- The recalled affect vector that was primed into PATHOS before appraisal.
- A compact summary of memory matches that influenced the appraisal.

The ledger uses append-only JSON Lines records. Each record carries a sequence number, previous SHA-256 digest, and a new SHA-256 digest over the previous digest plus the canonical serialized payload.

On open, PECP verifies schema version, sequence continuity, unique event identifiers, monotonic event time, every previous-hash link, and every record digest. A truncated final line, malformed record, duplicate identifier, or hash mismatch fails closed.

The file reader rejects journals larger than 64 MiB before loading them. The file writer acquires a single-writer lock file and syncs appended data before advancing the in-memory ledger head. If an append fails, it attempts to truncate back to the previous file length; if rollback cannot be made durable, the writer is poisoned and refuses further appends.

### Important integrity limits

A SHA-256 chain detects modification of records relative to a trusted head. It does not prove who wrote the records or prevent a privileged attacker from rewriting the entire file and recomputing the chain. Authenticity requires signed checkpoints or a trusted external head.

The current JSONL store is plaintext. Production deployments still need OS-level file permissions, encryption at rest, key management, backup/restore policy, and stale-lock recovery after an unclean process termination. The ledger is bounded (up to one million records) and does not yet implement compaction or signed checkpoint rollover.

## 3. Associative memory and affect feedback

Recall is deterministic and bounded. Candidates must share at least one normalized domain tag. Similarity is derived from:

- Domain-tag Jaccard similarity.
- Similarity between the current affect vector and the remembered affect vector.
- Similarity between the current forecast valence and the previous observed outcome.
- A mild sequence-recency prior.
- The reliability of the original evidence.

The top eight matches are used. Their outcomes, calibration, information gain, and prediction error contribute to a recall summary.

Memory does not replace current evidence. Its influence on forecast valence and forecast confidence is capped; it can modestly reduce the estimated information gap and increase learnability when related experiences were surprising. Unrelated memories are not imported merely because they have high emotional similarity.

This creates a two-way interaction: affect helps select relevant memories, and relevant memories modestly change the context that PATHOS appraises. The recalled affect vector also primes PATHOS's sustained episode layer by at most 12% multiplied by recall confidence. It does not directly create a phasic reaction or alter the mood baseline. After the current event is appraised, PECP sends the observed outcome back as a signed reward prediction error: positive error adds a bounded satisfaction response; negative error adds a bounded frustration response. The error is confidence-weighted, and the learning-gain state is updated separately from the affect baseline.

### 3.1 Hippocampal-style memory hierarchy

`HippocampalMemory` is a bounded derived index over the immutable experience ledger. It maintains three complementary tiers:

| Tier | Capacity | Purpose |
|---|---:|---|
| Working traces | 16 | Recent context for short-range temporal retrieval |
| Episodic traces | 128 | High-salience event/outcome episodes |
| Semantic concepts | 64 | Gradually updated prototypes keyed by normalized domain tags |

Episodic encoding ranks novelty, prediction error, goal relevance, affect activation, risk salience, information gain, and observation reliability. Low-salience events remain in the authoritative ledger but do not all consume the limited episodic index. Semantic concepts aggregate outcome valence, prediction calibration, information gain, and affective profile using bounded incremental updates. When the semantic table is full, only a stronger deterministic candidate may replace its weakest concept.

Retrieval ranks recent working-memory traces and consolidated episodes by shared domain tags, affect similarity, outcome analogy, salience, recency, and evidence reliability. A recent working trace remains retrievable even when its salience was too low for episodic consolidation; a sequence key prevents double-counting when the same event exists in both tiers. Up to six event traces are replayed per query; matching semantic prototypes supply a slower abstraction. The resulting recall changes forecast/context only within a small cap and primes PATHOS with a bounded affect prior. Untagged queries do not retrieve arbitrary episodes.

Reactivation performs a non-destructive reconsolidation check: the recalled outcome prototype is compared with the current forecast. A disagreement increases the estimated information gap and learning need instead of overwriting the older record or declaring either side true. The original ledger entry remains append-only and auditable. The hippocampal index, replay ranking, and semantic prototypes are rebuilt deterministically from the verified ledger at startup. The pre-event retrieval is also replayed so the diagnostic replay count and reconsolidation error match the live state. No separate mutable copy of experience history is treated as authoritative.

This is a computational analogy to hippocampal indexing, episodic replay, and cortical-like semantic consolidation. It does not reproduce hippocampal anatomy, sleep physiology, or biological synaptic consolidation.

## 4. Self-evaluation and personality formation

PECP's SelfReflection evaluates a rolling window of up to 32 records. Personality consolidation requires at least eight records and evidence confidence of at least 0.6.

The estimate uses behavior and outcomes rather than one isolated emotional spike:

| Trait | Experience-derived evidence |
|---|---|
| Openness | Exploration combined with novelty and information gain |
| Persistence | Continuing or replanning when obstruction occurs |
| Caution | Verification when predicted or observed risk is salient |
| Deliberation | Verification or replanning under uncertainty or prediction error |
| Frustration tolerance | Continuing or replanning after obstruction |
| Emotional reactivity | Affect activation relative to event salience |

The assessment also calculates mean forecast error, risk calibration, learning gain, and mean progress. It emits a low-weight baseline affect feedback vector derived from recorded outcomes.

Metacognitive measures are included as well: outcome accuracy, absolute confidence calibration error, signed confidence bias (overconfidence vs underconfidence), and metacognitive confidence. These are computed against the effective forecast actually consumed by PATHOS, while the original forecast is retained for audit. Per-event PATHOS calibration and the rolling PECP assessment are complementary views: the former adjusts subsequent appraisal and monitoring gain, while the latter reports behavior across an experience window. Evidence confidence remains distinct from cryptographic provenance; a high numerical confidence is not authentication.

Personality updates still use PATHOS's slow consolidation rule: each accepted update moves at most 2% of the remaining distance, scaled by evidence confidence. Ordinary events do not mutate personality directly. No model weights are retrained.

## 5. Atomic affect-and-memory update

PECP clones the current PATHOS engine and stages event ingestion, memory adjustment, reflection, and personality/baseline updates against the clone. It creates the immutable experience record and appends it to the ledger. Only after the durable append succeeds does it replace the live PATHOS state.

Therefore, invalid input or a ledger append failure does not advance the live affect state while omitting the corresponding experience record.

At startup, PECP replays the verified ledger using the stored effective appraisal context and the exact stored combined memory-affect vector, then applies the same confidence-weighted outcome feedback and metacognitive calibration from stored evidence reliability, forecast confidence, predicted/observed outcomes, and predicted/observed risk. Before replaying each event, it also re-runs hippocampal retrieval against the reconstructed prior affect state, then rebuilds working traces, salience-ranked episodes, semantic concepts, and replay diagnostics in the same order. This reconstructs the affect timeline, hierarchical prediction state, metacognitive state, memory-influenced appraisal, regulatory state, outcome learning, emotion interactions, affective episode priming, hippocampal retrieval telemetry, and slow reflection updates. The record stores the original context separately for audit. Derived semantic/episodic indices are not independently authoritative and do not rewrite prior records.

## 6. Brain-inspired regulation in PATHOS

PATHOS now maintains a bounded internal regulation state alongside its affect channels:

- Cognitive load: a software estimate of active reasoning demand.
- Uncertainty pressure: unresolved uncertainty weighted by forecast confidence.
- Exploration need: relevant information gap and stagnation that remain learnable.
- Stability need: a combination of risk and unresolved uncertainty.

Three gain-control variables adjust subsequent appraisals: reward-learning sensitivity, alerting gain, and attention precision. They are loosely inspired by functions associated with dopamine, noradrenaline, and acetylcholine, but are not chemical concentrations or neural simulations. They are updated slowly and relax toward neutral operating values when the system is idle.

A four-level predictive hierarchy maintains sensory, contextual, task, and goal forecasts. Top-down predictions are compared against incoming observations; bottom-up precision-weighted residuals update higher levels. The goal-level prior represents expected outcome valence and is corrected only with observed outcome feedback. Each level maintains its own prediction and precision rather than sharing one global error scalar.

Metacognition compares forecast confidence against outcome accuracy and predicted risk against observed risk. It tracks signed confidence bias, calibration error, and self-monitoring need. Poor calibration raises monitoring/verification pressure and modulates subsequent alerting/attention; it does not grant the system authority to act. Zero-confidence outcome evidence causes no metacognitive state update, and invalid values are rejected.

The six affect channels remain concurrent. A bounded interaction layer makes cautious curiosity (curiosity plus alarm), ambivalence (satisfaction plus frustration under weak confidence), productive frustration (frustration plus curiosity/attention), replan pressure, and consolidation readiness explicit. The coupled channel vector is consumed by the existing Drive generator; no single emotion is selected as the only active state.

Cognitive load increases the relative value of replanning and consolidation; uncertainty raises verification pressure; stability need can strengthen protection; exploration need can increase exploration drive without granting permission. This is a computational approximation of allostatic/interoceptive regulation and predictive learning, not a complete brain model.

Outcome feedback is accepted only after an outcome is observed. It is normalized to [-1, 1] and multiplied by evidence confidence. Invalid values are rejected before mutation. Positive and negative prediction errors have different affective consequences. Access control remains exclusively in PECP's execution gateway.

## 7. Mandatory execution gateway

The public PECP runtime exposes the owned executor only through `ExecutionGateway`.

The gate obtains resource classification from an injected `TrustedPermissionAuthority`. Unknown ownership is denied. Non-read operations require a scoped approval. Private reads require owner consent. Public visibility is not permission to modify a resource. EGO-owned reads may proceed without a consent prompt; EGO-owned mutations still require an approved scoped grant.

The gate checks:

- Exact operation ID, resource ID, action, and owner binding.
- Authenticator verification by the trusted authority.
- A short monotonic-time validity window.
- Owner consent for user-private, third-party-private, and public-resource mutations.
- Separate explicit confirmation for deletion, external effects, and irreversible modification.
- Actual isolated-sandbox status reported by the executor for code execution.
- An authenticated user-intent signal for explicit user commands.
- Autonomous-drive restrictions: autonomous PATHOS Drives can request reads or sandboxed execution, but cannot modify, delete, or cause external effects.
- At-most-once operation IDs within the lifetime/capacity of the current gateway. The gateway fails closed when its idempotency set reaches capacity rather than evicting old IDs.

The executor accepts a non-cloneable `AuthorizedOperation` whose constructor is private to the gateway path. The runtime does not expose the underlying executor or mutable PATHOS engine.

### Trust and deployment boundary

The `TrustedPermissionAuthority`, `MonotonicClock`, and `Executor` are injected platform adapters. The gate enforces the contract if those adapters correctly authenticate identities, classify resource ownership, verify consent, report the actual sandbox, and perform the requested operation. This PR supplies the enforcement path and test doubles; it does not connect to a real OS permission service, browser account provider, consent UI, sandbox runtime, or external tool provider.

Likewise, `PecpCore::process_experience` accepts validated observations from its caller. Numeric reliability checks do not authenticate the origin of an observation. Production sensor and observation adapters must attest provenance before submitting evidence that may contribute to personality consolidation. Execution feedback produced by the injected executor follows the separate gated path.

The operation idempotency set is currently process-local, not a durable execution journal. A production adapter needs durable operation reservation and recovery so a crash between an external side effect and experience persistence cannot result in an unsafe replay.

If an executor reports that an operation completed but PECP cannot validate or persist the resulting experience, the caller still receives the execution result together with a separate learning error. PECP does not misreport the external operation as undone.

## 8. API entry points

- `PecpCore::in_memory` — tests and non-persistent sessions.
- `PecpCore::open_file` — persistent hash-chained experience memory.
- `PecpCore::process_experience` — record a validated observation and close the PATHOS/memory/reflection loop.
- `PecpRuntime::execute_and_learn` — authorize, execute, and turn verified executor feedback into an experience.
- `PecpCore::verify_memory` — verify the in-memory ledger chain.

## 9. Verification

The crate tests cover ledger append/reopen/hash validation, duplicate and time-order rejection, truncated tails, single-writer locking, associative and hippocampal recall, salience-ranked episodic encoding, semantic prototype bounds, reconsolidation under contradictory evidence, metacognitive confidence calibration, affective co-activation, exact replay of affect/personality/hippocampal diagnostics, transactional state staging, autonomous mutation denial, private-resource consent, explicit confirmation, sandbox enforcement, authenticator verification, idempotency, and end-to-end execution-to-memory feedback.

Build and test:

```bash
cargo fmt --all -- --check
cargo test --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
```

## 10. What this does not claim

The current implementation is a functional memory, affect-feedback, self-evaluation, and policy-gated execution system. It does not establish subjective feeling, consciousness, full autobiographical selfhood, cryptographic identity by itself, or a complete platform security boundary. Those depend on trusted production adapters, deployment controls, empirical validation, and further development.
