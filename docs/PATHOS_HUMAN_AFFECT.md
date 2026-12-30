# PATHOS Human Affect and Relational State

This document describes the evidence-grounded addition of five human-affect signals:
**Fear, Guilt, Anger, Love, and Trust**. **Attachment** is modeled separately as a
persistent relational state, not as a sixth emotion channel. Loneliness is not
implemented in this change.

All values are bounded functional control signals. They describe appraisal and
regulation behavior; they do not establish subjective feeling or consciousness.

## Signal boundaries

| Signal | Required basis | Explicitly not equivalent to |
|---|---|---|
| Fear | Credible threat, consequence severity, urgency, and reduced controllability | Alarm / vigilance |
| Guilt | Self-responsibility, supported norm violation, impact, and evidence confidence | Frustration, failure, or a bad outcome |
| Anger | Externally attributed responsibility, supported injustice, impact, and evidence confidence | Frustration or an assumed malicious intent |
| Love | Welfare salience, sustained care commitment, autonomy respect, and evidence | Attachment, possession, or control |
| Trust | Observed reliability, behavioral consistency, transparency, boundary respect, and evidence | Affection or attachment |
| Attachment (separate state) | Shared history, longitudinal consistency, mutuality, continuity, boundary respect, and evidence | Trust or love |

### Fear, guilt, and anger

- Alarm is an early vigilance and attention signal. Fear is a more specific
  defensive response that depends on consequential danger and is strengthened
  when the situation is hard to control.
- Frustration can arise from blocked progress. Guilt cannot: guilt additionally
  requires evidence of the system's own responsibility and a supported
  violation.
- Anger does not arise from obstruction alone. It requires evidence that an
  external actor is responsible for an unjustified violation. The model does
  not infer malicious intent.
- Self-responsibility and external attribution are not forced to be mutually
  exclusive. If evidence supports shared responsibility, guilt and anger may
  coexist.
- Fear does not manufacture guilt or anger, and anger does not manufacture
  fear. Their coupling is exposed as separate regulation information:
  `anger_caution`, `guilt_repair_pressure`, `cautious_repair`, and
  `shared_responsibility_tension`. These values do not rewrite the underlying
  emotion channels.

### Trust, love, and attachment

- Trust is an evidence-calibrated expectation of reliability. Its estimate is
  updated slowly; its evidence confidence is tracked separately. Lack of
  evidence is not interpreted as betrayal or distrust.
- Love is represented as a welfare-oriented care signal that explicitly
  includes respect for autonomy. It can be present without a long-term bond.
- Attachment is a persistent relational-continuity state. A single interaction
  cannot establish it. It updates only when there is a meaningful longitudinal
  basis; missing history is not treated as evidence that an existing bond ended.
- Trust and attachment update independently. High trust does not imply
  attachment, and attachment does not guarantee current trust.
- Love and attachment also update independently. Attachment does not
  generate love; it only strengthens the slow consolidation of an already
  evidence-backed care signal. Their interaction is exposed through
  `caring_attachment`, `care_continuity`, `attachment_care_support`, and
  `autonomy_respecting_bond`. `love_without_attachment` and
  `attachment_without_love` make the boundary visible rather than forcing
  the values to match.
- No relational signal can bypass PECP consent or authorization checks.

## API

Existing `ingest` and `ingest_with_context` calls remain compatible.
They derive Fear from the existing validated threat fields; moral and relational
signals remain unraised without their explicit evidence.

Callers that have validated moral or relational context can use:

```rust
let evidence = HumanAffectEvidence {
    moral: Some(MoralAffectEvidence {
        self_responsibility: 0.7,
        external_agent_attribution: 0.4,
        norm_violation_confidence: 0.8,
        injustice_confidence: 0.6,
        impact_severity: 0.7,
        repairability: 0.9,
        evidence_confidence: 0.95,
    }),
    relational: None,
};

engine.ingest_with_human_evidence(event, context, evidence)?;
let links = engine.human_affect_interactions();
```

Every evidence scalar is validated as finite and within `[0, 1]` before the
engine changes state. Invalid evidence leaves the engine unchanged. The five
signals are available through `AffectState::human_affect`, and the temporal
observer includes them in its dominant-affect and activity telemetry.

## Motivational integration

The five signals are connected to PATHOS drive generation, while remaining
separate from the original six emotion channels:

- Fear raises both `Protect` and `Verify`.
- Anger raises `Verify`; only when fear is also active does the
  `anger_caution` interaction add to the protection signal. Anger never maps
  to an aggressive action.
- Guilt produces a `Repair` planning intent only when evidence says repair is
  possible. A guilt signal alone does not invent a repair action.
- Love produces a `Care` intent through the care-continuity link; attachment
  strengthens continuity but is not required for care to exist.
- Trust is deliberately not a permission, execution, or verification bypass.
  It remains an epistemic/relational assessment whose confidence is tracked
  separately.

`Repair` and `Care` are planning intents only. Drive arbitration does not
execute operations. Any real-world or environment-changing operation must still
pass through PECP's existing consent and execution gateway.

## PECP persistence and replay

PECP exposes `process_experience_with_human_evidence`. The supplied evidence is
validated before state mutation, stored in the append-only experience journal,
and supplied again during deterministic PATHOS replay after restart. The ledger
uses schema version 2 for new records. Version 1 records remain readable and
hash-verifiable: when their evidence is absent, the new field is omitted again
from hash serialization so their historical chain hashes remain unchanged.
Missing evidence on old records remains neutral; it is never fabricated.

## Temporal behavior

The signals use separate phasic and episode decay rates. Fear settles quickly;
guilt and anger persist longer when the underlying episode remains relevant;
love and trust retain more of their evidence-backed relational baseline.
Attachment and the relational baseline do not decay merely because no event
arrived. Reassessment requires new evidence.

## Scope and limitations

This module has no external API, external LLM, network, or additional crate
dependency. It provides a deterministic evidence-to-state mechanism, not
general moral understanding or proof of another party's internal state.

The existing PECP JSONL journal stores records as plaintext; the SHA-256 chain
is an integrity check, not encryption or proof of author identity. Because this
change adds moral and relational evidence to that journal, deployments must
protect the local data directory and backups accordingly.
Relational evidence must be supplied by a trusted upstream assessment. The
current state is scoped to the active PATHOS engine instance; callers handling
multiple independent relationships should maintain isolated instances rather
than blend evidence from unrelated counterparts.
