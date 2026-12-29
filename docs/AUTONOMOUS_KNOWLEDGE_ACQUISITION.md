# Autonomous knowledge acquisition

Status: bounded, deterministic hypothesis discovery and evidence tracking in PECP.

## 1. Place in the cognitive loop

The knowledge index is updated transactionally with each accepted PECP experience:

```text
Observation + PATHOS forecast + outcome
                |
                v
       PECP validated experience
                |
                +----> large prediction error -> unresolved question
                |
                v
  tagged outcome statistics (bounded)
                |
      enough repeated evidence?
                |
                v
      candidate association hypothesis
                |
       later matching experiences
                |
                v
       support / neutral / contradiction
                |
                v
   PATHOS affect-generated Drive signals
                |
                v
 Explore / Verify / Replan / Consolidate suggestions
```

The module is part of `PecpCore`, not a separate executor. It consumes immutable `ExperienceRecord` values and exposes a read-only `KnowledgeSnapshot`.

## 2. Unknown-problem detection

A record becomes an unresolved learning signal when:
- observed outcome confidence multiplied by event reliability is at least 0.25; and
- the effective forecast differs from the observed outcome by at least 0.45 on the [-1, 1] scale.

The signal retains the event ID, domain tags, forecast, outcome, residual magnitude, and evidence weight. The queue is capped at 32 entries. This is a prioritization signal, not proof that an observation is novel or correct.

## 3. Hypothesis generation

For each normalized domain tag, PECP maintains bounded weighted outcome statistics. A descriptive association candidate is created only when all of the following hold:
- at least three discovery observations;
- total evidence weight of at least 1.5;
- absolute weighted mean outcome of at least 0.25; and
- weighted outcome variance no greater than 0.55.

The expected valence is fixed from this discovery window. The candidate statement is intentionally correlational (for example, experiences carrying a tag tend to have positive outcomes). Caller-supplied tags do not justify causal conclusions.

The discovery observations are not reused as verification evidence. Only later experiences containing the same tag test the fixed prediction.

## 4. Verification and falsification

Subsequent observations are weighted by event reliability multiplied by outcome confidence. Each test is classified as directional support, neutral evidence, or contradiction. After at least three verification samples and total verification weight of 1.5:
- support ratio >= 0.75 marks the candidate Corroborated;
- support ratio <= 0.25 marks it Refuted;
- otherwise it is Contested.

Before that threshold it remains Candidate. The reported confidence measures evidence balance and depth; it is not a probability that the statement is true and does not authenticate evidence provenance.

A Refuted hypothesis is not silently rewritten to fit new observations. The contradictory evidence remains visible and produces re-planning pressure.

## 5. Affect and action integration

Knowledge pressure is combined with the matching PATHOS Drive intensity:
- unresolved high-error observations suggest Explore;
- candidate, contested, and refuted hypotheses suggest Verify;
- refuted or conflicting hypotheses suggest Replan;
- corroborated patterns suggest cautious Consolidate.

The epistemic pressure remains primary. PATHOS affect-generated Drives modulate recommendation priority but cannot erase a required verification. Recommendations are advisory signals only. They do not authorize resource access, execute a tool, or bypass PECP's existing ExecutionGateway.

## 6. Replay, boundedness, and atomicity

The knowledge index is derived from the immutable experience ledger and rebuilt in ledger order at startup. It is not treated as an independent source of truth. During a new experience, PECP stages the knowledge update alongside PATHOS, hippocampal memory, and reflection; the staged state becomes live only after the ledger append succeeds.

Resource bounds:
- 64 tracked domain tags;
- at most one hypothesis per tracked tag;
- 32 retained unresolved observations.

When the domain index is full, deterministic weakest-evidence eviction is used; a new domain must carry more evidence weight than the weakest retained domain to replace it. The experience ledger remains authoritative and is never pruned by this index.

## 7. Verification

The module includes tests for:
- repeated observations producing a candidate;
- subsequent independent evidence corroborating or refuting it;
- zero-reliability / zero-outcome-confidence evidence being ignored;
- high prediction error producing an unresolved question;
- affect-drive modulation without suppressing epistemic priority;
- deterministic replay and all stated capacity bounds;
- PECP integration and exact knowledge-index reconstruction from a file-backed ledger.

Run:

```bash
cargo fmt --all -- --check
cargo test --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
```

## 8. Deliberate limits

This increment does not autonomously crawl the web, call an LLM, run experiments, or claim to discover causal laws. A trusted observation / retrieval adapter must supply evidence, and the inference layer that proposes richer domain-specific explanations remains a separate component. The current engine discovers bounded statistical associations over caller-provided tags and outcome values. Production evidence adapters still need provenance authentication; numerical confidence alone is not authentication.

The system does not establish subjective emotion, consciousness, AGI, ASI, or AOI. The PATHOS affect model is a computational control signal that helps allocate attention and select epistemic work.
