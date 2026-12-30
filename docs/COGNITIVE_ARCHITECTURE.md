# AOI Cognitive Architecture: EAB + AHC + PECP

## Integrated structure

```text
                         AOI / EGO
                             |
             +---------------+---------------+
             |                               |
            EAB                             AHC
       Extended Artificial              Artificial Heart
          Brain Core                       Core
             |                               |
   language/cognition inputs              PATHOS
   concept & relation graph         affect / drive / dynamics
   working memory                   motivation / values
   task dependency planning         priority modulation
   metacognitive calibration              |
             |                               |
             +---------------+---------------+
                             |
                    PECP governance layer
                  Permanent Emergence Control
                             |
              +--------------+--------------+
              |              |              |
            consent        authority     execution gate
              |              |              |
              +--------------+--------------+
                             |
                 experience / memory / audit
                   hash-chained PECP journal
```

The diagram describes the responsibility boundary. EAB and AHC produce cognitive state and proposals; neither has execution authority. PECP is the persistence, validation, consent, authority, and execution boundary.

## EAB — Extended Artificial Brain

The initial EAB implementation is in `crates/aoi-core/src/eab.rs`.

- **LINGUA intake:** `AoiRuntime::process_utterance` and `process_utterance_with_context` run the repository's local Japanese/English LINGUA parser, preserve semantic frames, roles, polarity, modality, conditional structure, reference candidates, and ambiguities, then project bounded concept/relation evidence into EAB. Parsing confidence is retained as evidence confidence; a parse is not treated as verified truth.
- **Candidate concept graph:** stores concept nodes and typed relations with support counts, confidence averages, timestamps, and bounded evidence IDs. Nodes remain untrusted candidates.
- **Working memory:** keeps a bounded recent observation window.
- **Dependency-aware planning:** topologically orders prerequisite tasks, uses priority only among currently available tasks, and rejects missing dependencies, duplicate IDs, and cycles.
- **Metacognitive calibration:** measures prediction error only from experiences explicitly marked verified. The journal stores the forecast and outcome from which the metric can be rebuilt.
- **Bounded replay:** reconstructs recent concept/relationship candidates and calibration samples from the PECP journal after restart.

Concept and relation metadata is encoded in reserved PECP domain tags (`aoi:c:` and `aoi:r:`). Additional tags preserve the observation source (`aoi:s:`), observation timestamp (`aoi:t:`), and observation confidence (`aoi:p:`). Each concept and relation tag also preserves its own confidence as the exact 32-bit float representation. Only compact structured labels and metadata are stored; raw user message text is not duplicated into the PECP ledger. The existing 32-tag ledger limit is enforced before a write.

## AHC — Artificial Heart Core

The initial AHC implementation is in `crates/aoi-core/src/ahc.rs`.

- AHC owns the live `pathos::AffectEngine` in the integrated AOI runtime.
- PATHOS continues to perform appraisal, affect dynamics, homeostasis, metacognitive regulation, personality modulation, and intrinsic-drive generation.
- AHC converts PATHOS state into a bounded motivation vector and value-weighted priorities. Its learning-attention signal controls EAB's bounded working-memory retention without changing evidence confidence or truth status.
- The default value profile makes epistemic integrity, user agency, harm avoidance, learning, and cognitive coherence explicit and configurable.
- AHC priorities are advisory signals. `AoiRuntime::plan_motivated_tasks` applies drive-specific motivation to EAB's ready-task priority while preserving hard prerequisite edges. AHC's learning-attention signal also changes which observations remain in bounded working memory, never their evidence confidence. They do not grant consent, permissions, or execution capability.

The AHC implementation does not claim that computational affect values establish subjective feeling or consciousness.

## PECP — Permanent Emergence Control Protocol

PECP remains the mandatory record and governance boundary.

- `PecpCore` stores validated experiences in the append-only, SHA-256 hash-chained journal.
- The journal append is the transaction commit point. EAB state is updated only after that commit succeeds.
- `process_experience_with_affect` lets PECP process an experience using the PATHOS engine owned by AHC. PECP stages the engine and synchronizes its compatibility state only after the journal append succeeds.
- `ExecutionGateway` remains the only route to the injected executor. `AoiRuntime::execute_via_pecp` accepts that gateway, runs authorization first, and records the completed operation and feedback back through the same EAB/AHC/PECP transaction. A gate denial cannot reach the executor. A post-execution learning failure is returned alongside the already-completed execution result.

### Compatibility note

Before the integrated AOI runtime, `PecpCore` owned PATHOS internally. To preserve existing PECP APIs, it still keeps a synchronized compatibility copy of the affect engine. In `AoiRuntime`, AHC is the authoritative owner; PECP receives it through the transactional processing method and mirrors the committed state. This avoids two independently advancing affect timelines while allowing existing callers to continue working.

## Runtime flow

1. Validate that the EAB observation ID and PECP event ID are identical.
2. Validate concept/relationship evidence, provenance fields, capacities, and reserved journal metadata.
3. Add compact cognitive metadata to the PECP experience record.
4. PECP stages the AHC-owned PATHOS engine, applies bounded memory recall, appraises the new event, and evaluates the measured outcome.
5. PECP appends and flushes the hash-chained record. A failed append leaves the live AHC engine unchanged.
6. After a successful commit, PECP synchronizes its compatibility state; EAB updates its candidate graph and verified calibration window; AHC refreshes its motivation snapshot.
7. After restart, PECP verifies and replays its journal; AHC clones the reconstructed PATHOS state, and EAB rebuilds its bounded semantic window from cognitive journal tags.

## API surface

The integrated runtime is provided by the workspace crate `aoi-core`:

- `AoiRuntime::in_memory(max_records)`
- `AoiRuntime::open_file(path, max_records)`
- `AoiRuntime::process_experience(observation, experience)`
- `AoiRuntime::process_utterance(input, history, recalled_memories)`
- `AoiRuntime::process_utterance_with_context(input, history, recalled_memories, appraisal)`
- `AoiRuntime::plan_tasks(tasks)`
- `AoiRuntime::plan_motivated_tasks(tasks)`
- `AoiRuntime::execute_via_pecp(gateway, request, plan)`
- `AoiRuntime::record_feedback(conversation_id, message_id, rating)`
- `AoiRuntime::calibration_report()`
- read-only views: `eab()`, `ahc()`, and `pecp()`

The EAB and AHC implementations use the repository's local Rust crates and the standard library. They do not call external LLMs, inference endpoints, hosted APIs, or remote fallback providers.

## Current implementation boundary

This is the first integrated EAB/AHC runtime, not a claim that the entire AOI capability target is complete.

- LINGUA is now connected to EAB and PATHOS/AHC in the server runtime. Its Japanese/English analysis is local and bounded, with dictionary/heuristic parsing; broad-domain grammar coverage, robust world grounding, and perceptual inputs remain separate capability work.
- Concept graph updates are candidate formation, not proof of truth or automatic generalization.
- Task planning is deterministic dependency ordering with bounded validation, not arbitrary-domain autonomous planning.
- Metacognitive scores depend on outcomes marked verified by the upstream experience producer.
- EAB's semantic reconstruction is intentionally bounded to recent records; the full immutable experience history remains in PECP.
- The integrated crate does not autonomously rewrite its own source code or bypass PECP.
- The server's generation and semantic extraction use the AOI-owned local checkpoint runtime (`AOI_MODEL_PATH`). The OpenAI-compatible provider adapter and its HTTP inference client have been removed from the workspace; there is no hosted-model or remote-inference fallback. The web server itself remains a loopback-local HTTP service for the UI.

## Verification

Run from the repository root:

```bash
cargo fmt --all -- --check
cargo test -p aoi-core
cargo test --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
```
