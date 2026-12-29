# PATHOS: affective depth, personality, and exploration boundaries

Status: first executable increment (functional model, not a claim of subjective experience)

## 1. Design intent

PATHOS is not a six-label emotion classifier. It maintains parallel affective signals, explains the appraisal factors that produced them, changes those signals over time, and converts the resulting state into drives.

The model is informed by human affect concepts, including appraisal, uncertainty, prediction, motivation, persistence, and recovery. It is not a full simulation of human biology or a claim that the same internal experience exists in EGO. A numerical affect signal is evidence of a control mechanism, not evidence of consciousness.

Two distinctions are foundational:

- Emotion is not permission. Curiosity can create an exploration goal, but it cannot grant access to a resource or authorize a side effect.
- Personality is not mood. A temporary emotional episode must not rewrite long-term disposition.

## 2. Brain-inspired prediction and regulation

PATHOS separates three computational ideas that are often collapsed into a single emotion score:

1. **Prediction error**: mismatch between the event/model prediction and incoming evidence. Its effect is weighted by evidence reliability.
2. **Reward prediction error**: signed difference between predicted outcome valence and observed outcome valence. It is delivered only after the outcome is known; it must not be fabricated from a forecast alone. Positive error produces a bounded satisfaction response, while negative error produces a bounded frustration response.
3. **Homeostatic regulation**: slowly changing estimates of cognitive load, unresolved uncertainty, exploration need, and stability need. These variables affect appraisal gain and Drive generation, then relax toward nonzero resting values during inactivity.

Three gain controls regulate subsequent inputs: reward-learning sensitivity, alerting gain, and attention precision. Their names are inspired by neuromodulatory functions but do not claim a one-to-one mapping to neurotransmitter concentrations or specific brain nuclei. The system uses bounded deterministic equations rather than biological simulation.

### 2.1 Hierarchical predictive coding

`HierarchicalPredictionState` maintains four coupled computational levels:

| Level | Current abstraction |
|---|---|
| Sensory | Reliability and clarity of incoming evidence |
| Contextual | Forecast confidence, learnability, and uncertainty |
| Task | Task value, learning progress, and useful information |
| Goal | Expected outcome valence, mapped to a bounded internal scale |

Each cycle first forms top-down priors from the previous state. Incoming observations are compared with those priors at each level. The resulting residual is propagated upward with a bounded coupling term; it is not copied as an identical error at every level. Every level maintains its own prediction, precision estimate, absolute residual, and update count. Observation reliability and forecast confidence are separate: the goal-level prediction is weighted by both event reliability and forecast confidence.

The aggregate precision-weighted residual contributes to surprise, uncertainty pressure, attention gain, and subsequent appraisal. Outcome feedback closes the goal-level loop after the outcome is observed. The hierarchy is deterministic for a fixed ordered evidence sequence. Its four levels are functional abstractions, not literal replicas of cortical layers or anatomical pathways.

### 2.2 Metacognitive monitoring

`MetaCognitiveState` compares forecast confidence with measured outcome accuracy and compares predicted with observed risk. It tracks:

- Outcome accuracy and risk calibration.
- Confidence calibration error (absolute confidence/accuracy gap).
- Signed confidence bias (positive means overconfidence; negative means underconfidence).
- Self-monitoring need, which rises when confidence is poorly calibrated or prediction/risk accuracy is low.
- Metacognitive confidence, which depends on evidence depth, evidence quality, and calibration.

A confident but inaccurate forecast is not treated as more reliable merely because it was stated confidently. Zero-confidence observations do not update metacognition; invalid values are rejected before mutation. The self-monitoring signal returns to later appraisal by changing alerting and verification-related signals. These values are estimates of the model's own predictive performance, not proof of introspective consciousness.

The memory-adjusted forecast actually consumed by PATHOS is used for outcome calibration, and the original forecast remains stored separately for audit. On restart, PECP reapplies the same effective forecast and confidence from the immutable experience journal.

## 3. Six concurrent affect channels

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

## 4. Context is explicit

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

## 5. Personality is a separate, slow layer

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

## 6. Exploration boundary: curiosity is not authority

ExplorationPolicy evaluates an intended operation independently of emotional intensity.

The initial contract distinguishes:

- Resource scope: public, EGO-owned, user-private, third-party-private, or unknown.
- Operation: read, modify, delete, execute, or external effect.
- Reversibility and isolated execution.
- A narrowly scoped, expiring consent grant tied to one resource and one operation.
- Separate explicit confirmation for deletion, external effects, and irreversible modification.

Public reading is permitted. Unknown ownership is denied. Private user or third-party resources require matching owner consent. Execution requires an isolated sandbox. A curiosity score, Drive priority, or emotional state cannot override these checks.

PATHOS retains the affect-side distinction between desire and authority. The authoritative execution gate now lives in the separate PECP crate: it classifies resources through a trusted authority, requires matching authenticated consent where applicable, checks expiry and explicit confirmation, and passes an opaque authorization capability to the executor. PATHOS itself does not access files, accounts, devices, or external services.

## 7. Interaction and temporal behavior

The six channels are allowed to coexist. `EmotionInteractionProfile` makes important co-activations explicit instead of selecting a single winning emotion:

- **Cautious curiosity** represents simultaneous curiosity and alarm under uncertainty. It preserves information-seeking while making exploration more careful.
- **Ambivalence** represents concurrent satisfaction and frustration when evidence confidence is limited. A partial success therefore does not erase unresolved obstruction.
- **Productive frustration** combines frustration with curiosity and attention precision, making a method change or targeted investigation more plausible than repeated identical attempts.
- **Replan pressure** reflects frustration co-activated with boredom.
- **Consolidation readiness** reflects satisfaction alongside confidence and manageable cognitive load.

The coupled values are bounded and feed the same effective-channel vector used by Drive generation. They are not mutually exclusive categories and do not turn an affective preference into execution authority.

The temporal rules remain intact:

- High alarm attenuates curiosity when a severe risk is present, but does not erase the knowledge gap.
- Satisfaction can reduce the relative influence of frustration without pretending the obstruction never occurred.
- Positive anticipation does not cancel alarm.
- Negative anticipation does not establish that a threat is real.
- Uncertainty can ask for verification even when no concrete hazard has been established.

The existing phasic / episode / mood-baseline model remains in place. Short-lived reactions, sustained episodes, and slow background tendencies are separate. Long-term personality is separate from all three.

## 8. Stable API surface

The Rust crate exposes:

- AffectAppraisalBreakdown and its six per-channel breakdown structures.
- AppraisalContext and ingest_with_context.
- HierarchicalPredictionState, PredictionLevel, MetaCognitiveState, and MetaCognitiveFeedback.
- EmotionInteractionProfile and AffectState::interaction_profile.
- PersonalityTraits and PersonalityProfile.
- ExplorationRequest, PermissionGrant, ExplorationPolicy, and AuthorizationDecision.

The last accepted appraisal breakdown and the current personality profile are included in AffectSnapshot for inspection and debugging.

## 9. Verification requirements and limits

Tests cover input validation, positive/negative/uncertain anticipation, curiosity and learnability, risk attenuation, simultaneous emotions, personality modulation, slow personality consolidation, invalid-context non-mutation, public-read behavior, consent matching, expiration, explicit confirmation, and sandboxed execution.

This increment does not establish human-like subjective feeling, a complete social-emotional model, or autobiographical selfhood. PECP's separate experience ledger and execution gate are described in docs/PECP_INTEGRATION.md. The actual platform-specific identity, consent, resource-classification, and sandbox adapters still require implementation and security review.
