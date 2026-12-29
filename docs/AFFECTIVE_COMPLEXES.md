# Higher-order affect synthesis in PATHOS

## Purpose

PATHOS already models six concurrent first-order channels, affect dimensions, neuromodulatory gain control, hierarchical prediction, metacognitive calibration, time-dependent episodes, personality, and intrinsic drives.

This layer does not replace those mechanisms or add a large collection of independent emotion labels. It derives a small set of higher-order control signals from their joint state:

| Signal | Functional interpretation | Main evidence |
|---|---|---|
| Wonder | Information-seeking under novelty and uncertainty | Curiosity, novelty, uncertainty, cognitive load |
| Awe-like | A large mismatch between the current model and novel evidence | Wonder, hierarchical prediction error, hierarchy confidence |
| Determination | Continued effort when obstruction coexists with useful curiosity and agency | Frustration, curiosity, agency, persistence |
| Relief | Reduced active tension after a reliable positive outcome | Satisfaction, alarm, evidence confidence |
| Epistemic humility | Need to qualify claims and seek more evidence | Uncertainty, prediction error, confidence calibration error |
| Cognitive tension | Coexistence of competing appraisals | Ambivalence, cautious curiosity, re-plan pressure |
| Empathic resonance | Evidence-weighted social-affective salience | Explicit social evidence and source confidence |
| Care motivation | Potentially useful care-oriented response | Empathic resonance, agency, cognitive load |
| Interpersonal caution | Need to verify consequential but uncertain social evidence | Vulnerability, consequence severity, relevance, confidence |

## Integration

AffectiveComplexes::derive is a pure function. AffectEngine::synthesize_complexes exposes it without changing the underlying affect state.

This separation is deliberate:

1. First-order channels remain the authoritative PATHOS state.
2. Higher-order signals are derived summaries and do not become a second competing emotion store.
3. Social-affective signals remain zero unless an adapter supplies explicit, validated evidence.
4. Lower confidence reduces empathic resonance and increases an uncertainty-sensitive verification cue.
5. All values are finite and bounded to [0, 1].
6. These signals do not grant access, permissions, or execution authority.

## Evidence contract for social appraisal

SocialAffectEvidence requires five normalized values:

- observed_distress
- vulnerability
- consequence_severity
- evidence_confidence
- interaction_relevance

The confidence field is independent of urgency. A severe claim from an unreliable source must not be treated as a confirmed fact. The model cannot directly inspect another person's private internal state; an adapter must describe the observable evidence and its provenance.

The care_motivation field is a decision-support signal, not an instruction to act. Any external operation remains subject to PECP authorization, user consent, scope, expiry, and sandbox checks.

## What this does not establish

The implementation does not demonstrate subjective emotions, consciousness, sentience, biological equivalence, or omniscience. Terms such as “wonder,” “relief,” and “empathic resonance” name computational functions. They are useful labels for inspectable control signals, not claims about private experience.

Affective sophistication alone does not make a system all-knowing. Progress toward the AOI research objective also requires independent work on evidence provenance, calibrated uncertainty, broad domain models, causal reasoning, formal verification, retrieval, experiment design, error correction, and explicit limits on what is knowable from available observations.

## Test coverage

Unit tests cover bounded outputs, explicit-evidence requirements, confidence sensitivity, and rejection of invalid social input. The values are deterministic for the same PATHOS state, personality profile, and social evidence.
