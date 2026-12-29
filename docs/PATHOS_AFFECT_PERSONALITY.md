# PATHOS: affective depth, personality, and exploration boundaries

Status: first executable increment (functional model, not a claim of subjective experience)

## 1. Design intent

PATHOS is not a six-label emotion classifier. It maintains parallel affective signals, explains the appraisal factors that produced them, changes those signals over time, and converts the resulting state into drives.

The model is informed by human affect concepts, including appraisal, uncertainty, prediction, motivation, persistence, and recovery. It is not a full simulation of human biology or a claim that the same internal experience exists in EGO. A numerical affect signal is evidence of a control mechanism, not evidence of consciousness.

Two distinctions are foundational:

- Emotion is not permission. Curiosity can create an exploration goal, but it cannot grant access to a resource or authorize a side effect.
- Personality is not mood. A temporary emotional episode must not rewrite long-term disposition.

## 2. Six concurrent affect channels

Each channel is represented by a bounded intensity and a public appraisal breakdown. More than one channel may be active at once.

### Curiosity

Curiosity is not novelty alone. The appraisal considers:

- Information gap: how much of the relevant subject remains unknown.
- Novelty: how far the observation differs from known patterns.
- Incongruity: mismatch with the current prediction or model.
- Learnability: whether a useful understanding can plausibly be gained.
- Information value: expected usefulness of the information for current goals.
- Learning progress: whether understanding is actually advancing.

Novelty without information value or learnability should not create unlimited exploration pressure. Severe risk attenuates curiosity, but does not delete the underlying knowledge gap.

### Boredom

Boredom is treated as a response to stagnation rather than a timer that expires after a fixed interval. Its factors are:

- Stagnation: repetition combined with lack of task progress.
- Low novelty and low information yield.
- Low learning progress.
- Task disengagement.

Boredom can request a task switch or a new approach. It does not itself cancel, abandon, or destroy the current task.

### Alarm

Alarm estimates a risk signal and preserves the factors that produced it:

- Probability estimate.
- Potential severity.
- Imminence.
- Evidence confidence.
- Irreversibility / limited recoverability.
- Verification pressure.

Urgency changes response timing; it is not proof that a threat exists. Low-confidence evidence must not become a certain fact merely because the alarm value is high. Uncertainty can increase verification pressure without automatically becoming a catastrophic-risk conclusion.

### Frustration

Frustration considers obstruction, repeated failure, relevance to the current goal, perceived agency, and blocked progress. It should produce opportunities to re-plan, change method, or request support rather than simply amplifying a negative state.

### Satisfaction

Satisfaction considers goal progress, alignment with the goal, outcome confidence, prediction success, and learning progress. It may coexist with caution or frustration: a partial success does not prove that every part of a situation is safe or solved.

### Anticipation

Anticipation is explicitly decomposed into:

- Positive expectation: a desirable forecast with some degree of confidence.
- Negative anticipation: an undesirable forecast with some degree of confidence.
- Uncertainty: an unclear forecast whose outcome is not yet known.
- Preparation motivation: the need to prepare as an outcome approaches.

Expected outcome valence and forecast confidence are separate inputs. Uncertainty is not automatically negative, and negative anticipation is not automatically an alarm.

## 3. Context is explicit

An AffectEvent describes observed evidence. AppraisalContext adds forecast and learning information that cannot safely be inferred from an event alone:

- expected_outcome_valence in [-1, 1]
- forecast_confidence in [0, 1]
- temporal_proximity in [0, 1]
- learnability in [0, 1]
- information_gap in [0, 1]
- learning_progress in [0, 1]
- task_value in [0, 1]

The compatibility ingest(event) path derives conservative defaults. Integrations with a forecasting component should call ingest_with_context(event, context) instead.

All context and trait values are validated before the engine mutates state. Invalid input cannot partially advance the affect timeline.

## 4. Personality is a separate, slow layer

PersonalityProfile currently exposes six functional dispositions:

| Trait | Primary influence |
|---|---|
| Openness | Curiosity and willingness to explore |
| Persistence | Boredom response and satisfaction from progress |
| Caution | Sensitivity to potential risk |
| Deliberation | Anticipation and preparation |
| Frustration tolerance | Response to obstruction and repeated failure |
| Emotional reactivity | Magnitude of affective responses |

A neutral profile starts all traits at 0.5. The default EGO engine instead uses a provisional seed temperament: high openness, above-neutral persistence, moderate caution and deliberation, and moderate emotional reactivity. This is an initial behavioral bias, not an immutable identity. The profile can be explicitly configured and gradually revised through PECP-assessed evidence. These axes are intended to shape EGO's behavioral style; they are not a complete reproduction of any human personality taxonomy.

Ordinary events do not alter personality. A PECP-assessed estimate can be supplied through consolidate_personality. Each accepted update moves a trait by no more than 2% of the remaining distance and requires evidence confidence of at least 0.6. Invalid or weak evidence leaves the profile unchanged. A profile can also be explicitly configured through PersonalityProfile::new.

This separation avoids a common failure mode: a transient event or a strong emotional episode permanently changing the system's identity.

## 5. Exploration boundary: curiosity is not authority

ExplorationPolicy evaluates an intended operation independently of emotional intensity.

The initial contract distinguishes:

- Resource scope: public, EGO-owned, user-private, third-party-private, or unknown.
- Operation: read, modify, delete, execute, or external effect.
- Reversibility and isolated execution.
- A narrowly scoped, expiring consent grant tied to one resource and one operation.
- Separate explicit confirmation for deletion, external effects, and irreversible modification.

Public reading is permitted. Unknown ownership is denied. Private user or third-party resources require matching owner consent. Execution requires an isolated sandbox. A curiosity score, Drive priority, or emotional state cannot override these checks.

ExplorationRequest metadata and PermissionGrant creation are restricted to crate-internal code; external callers cannot label an arbitrary resource as public or mint a consent grant. A future PECP adapter must classify resource ownership from trusted metadata and create grants only from authenticated consent records. The Rust type is a contract, not a cryptographic proof that consent was actually obtained. The eventual PECP/tool-execution adapter must enforce the decision before any read or side effect; this crate does not itself access files, accounts, devices, or external services.

## 6. Interaction and temporal behavior

The six channels are allowed to coexist. Interactions adjust intensity without collapsing the state into one winner:

- High alarm attenuates curiosity when a severe risk is present.
- Satisfaction can reduce boredom and frustration without erasing them.
- Positive anticipation does not cancel alarm.
- Negative anticipation does not establish that a threat is real.
- Uncertainty can ask for verification even when no concrete hazard has been established.

The existing phasic / episode / mood-baseline model remains in place. Short-lived reactions, sustained episodes, and slow background tendencies are separate. Long-term personality is separate from all three.

## 7. Stable API surface

The Rust crate exposes:

- AffectAppraisalBreakdown and its six per-channel breakdown structures.
- AppraisalContext and ingest_with_context.
- PersonalityTraits and PersonalityProfile.
- ExplorationRequest, PermissionGrant, ExplorationPolicy, and AuthorizationDecision.

The last accepted appraisal breakdown and the current personality profile are included in AffectSnapshot for inspection and debugging.

## 8. Verification requirements and limits

Tests cover input validation, positive/negative/uncertain anticipation, curiosity and learnability, risk attenuation, simultaneous emotions, personality modulation, slow personality consolidation, invalid-context non-mutation, public-read behavior, consent matching, expiration, explicit confirmation, and sandboxed execution.

This increment does not establish human-like subjective feeling, a complete social-emotional model, autobiographical selfhood, or a fully integrated PECP authorization service. Those require additional implementation and empirical validation. It does establish a more expressive, inspectable affect-control layer and a clear permission boundary for future executors.
