# PATHOS Affective Model

PATHOS treats affect as a stateful control signal that can influence attention,
exploration, verification, persistence, and communication style. It does not
treat a numeric state as proof of subjective feeling.

## Three interacting timescales

- **Phasic response** captures the immediate appraisal of a new observation.
- **Affective episode** carries an ongoing response forward and relaxes toward
  the mood baseline.
- **Mood baseline** represents a slow disposition and changes only through
  PECP-assessed consolidation.

The six primary channels are concurrent rather than mutually exclusive:
curiosity, boredom, alarm, frustration, satisfaction, and anticipation.
Their time constants differ. Alarm is designed to settle faster than curiosity,
frustration, and anticipation; it remains available long enough to trigger
verification and protection, but is less likely to dominate indefinitely.
Curiosity and anticipation can remain active across a longer reasoning cycle.

## Higher-order affect

PATHOS derives a bounded affective palette from primary channels, appraisal
dimensions, predictive error, personality, and explicit social evidence:

- Wonder and awe-like salience support exploration of novelty and model mismatch.
- Determination and relief represent persistence and tension reduction.
- Epistemic humility and cognitive tension support calibration and trade-off handling.
- Empathic resonance, care motivation, interpersonal caution, and compassion
  require explicit social-affective evidence.
- Joy, hope, disappointment, concern, and serenity are derived from outcome
  valence, prediction error, safety, agency, uncertainty, and arousal.

Affect is evidence-sensitive. Gratitude requires a supported attribution of
benefit to another party; trust requires longitudinal consistency; grief
requires evidence of loss. Those states are therefore not fabricated from
generic positive or negative signals.

For dialogue, the semantic appraisal adapter can supply five bounded cues:
observed distress, explicitly described vulnerability, consequence severity,
evidence confidence, and interaction relevance. Low-confidence or irrelevant
signals are discarded before PATHOS synthesis. A terse message, disagreement,
or technical failure alone is not sufficient evidence of distress.

## Connection to AOI's responses

The server supplies both the primary channels and higher-order palette to the
reasoning prompt. The prompt uses them as soft controls over tone, pacing,
supportiveness, exploration, and acknowledgement of setbacks. They never
override factual evidence, authorization boundaries, or the user's expressed
intent. The model must not claim subjective emotion or use affect to foster
emotional dependence.

## Validation

The Rust tests cover bounded values, distinct temporal decay, positive and
negative outcome composition, and the requirement for explicit social evidence.
The values remain deterministic for the same validated event sequence,
configuration, and initial state.
