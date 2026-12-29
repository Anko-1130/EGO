use crate::model::{finite_unit, AffectState};
use crate::personality::PersonalityTraits;

/// Validated, evidence-backed social context for an affective appraisal.
///
/// These values describe an observation about another party or a social
/// situation. They are not inferred from the user's identity, and they are
/// not proof of another person's internal state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SocialAffectEvidence {
    /// Estimated visible or otherwise observed distress.
    pub observed_distress: f32,
    /// Estimated vulnerability in the observed situation.
    pub vulnerability: f32,
    /// Potential consequence severity if the situation is real.
    pub consequence_severity: f32,
    /// Reliability of the source and observation, independent of urgency.
    pub evidence_confidence: f32,
    /// Relevance of the situation to the current interaction or task.
    pub interaction_relevance: f32,
}

impl SocialAffectEvidence {
    pub fn validate(&self) -> Result<(), AffectComplexError> {
        for (field, value) in [
            ("observed_distress", self.observed_distress),
            ("vulnerability", self.vulnerability),
            ("consequence_severity", self.consequence_severity),
            ("evidence_confidence", self.evidence_confidence),
            ("interaction_relevance", self.interaction_relevance),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(AffectComplexError::InvalidEvidence { field });
            }
        }
        Ok(())
    }
}

/// Derived higher-order affect and care-related control signals.
///
/// These are deterministic control variables composed from PATHOS state;
/// they do not establish subjective feeling, consciousness, or sentience.
/// Social signals remain zero unless explicit evidence is supplied.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AffectiveComplexes {
    /// Information-seeking shaped by novelty, uncertainty, and available capacity.
    pub wonder: f32,
    /// A high-novelty / high-model-mismatch signal; not a claim of felt awe.
    pub awe_like: f32,
    /// Persistence under obstruction when a useful alternative may exist.
    pub determination: f32,
    /// Reduction of active tension after a sufficiently reliable positive outcome.
    pub relief: f32,
    /// A signal to qualify claims when uncertainty or calibration error is high.
    pub epistemic_humility: f32,
    /// Co-activation of incompatible appraisals that warrants explicit trade-off handling.
    pub cognitive_tension: f32,
    /// Evidence-weighted estimate of social-affective salience.
    pub empathic_resonance: f32,
    /// Care-oriented motivation, attenuated by low agency and high cognitive load.
    pub care_motivation: f32,
    /// A cautious verification signal for uncertain, consequential social evidence.
    pub interpersonal_caution: f32,
    /// Positive affect grounded in successful progress and positive appraisal.
    pub joy: f32,
    /// Forward-looking positive expectation moderated by agency and model coherence.
    pub hope: f32,
    /// Negative outcome surprise coupled to an obstructed goal.
    pub disappointment: f32,
    /// Risk sensitivity intensified by uncertainty and cautious disposition.
    pub concern: f32,
    /// Low-arousal positive state grounded in safety and coherent evidence.
    pub serenity: f32,
    /// Care-oriented response supported by explicit social-affective evidence.
    pub compassion: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AffectComplexError {
    InvalidEvidence { field: &'static str },
    InvalidPersonality(crate::PersonalityError),
}

impl std::fmt::Display for AffectComplexError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidEvidence { field } => {
                write!(formatter, "invalid social affect evidence field '{field}'")
            }
            Self::InvalidPersonality(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for AffectComplexError {}

impl AffectiveComplexes {
    /// Derive complex affect from the current state without mutating PATHOS.
    ///
    /// Social care signals require explicit evidence. Confidence attenuates
    /// resonance; low confidence instead raises a bounded verification cue.
    pub fn derive(
        state: &AffectState,
        personality: PersonalityTraits,
        social: Option<SocialAffectEvidence>,
    ) -> Result<Self, AffectComplexError> {
        personality
            .validate()
            .map_err(AffectComplexError::InvalidPersonality)?;
        if let Some(evidence) = social {
            evidence.validate()?;
        }

        let channels = state.effective_channels();
        let interactions = state.interaction_profile();
        let uncertainty = finite_unit(state.dimensions.uncertainty);
        let novelty = finite_unit(state.dimensions.novelty);
        let agency = finite_unit(state.dimensions.agency);
        let evidence_confidence = finite_unit(state.evidence_confidence);
        let cognitive_load = finite_unit(state.neuro.homeostasis.cognitive_load);
        let hierarchy_error = finite_unit(state.neuro.predictive.mean_absolute_error);
        let calibration_error =
            finite_unit(state.neuro.metacognition.confidence_calibration_error);
        let learning_capacity = 1.0 - 0.35 * cognitive_load;
        let positive_valence = state.dimensions.valence.clamp(0.0, 1.0);
        let arousal = finite_unit(state.dimensions.arousal);
        let safety = finite_unit(state.dimensions.safety);
        let coherence = finite_unit(state.dimensions.coherence);
        let negative_prediction_error =
            finite_unit((-state.neuro.reward_prediction_error).max(0.0));

        let wonder = finite_unit(
            channels.curiosity
                * (0.35 + 0.65 * novelty)
                * (0.55 + 0.45 * uncertainty)
                * learning_capacity,
        );
        let awe_like = finite_unit(
            wonder
                * (0.45 * uncertainty + 0.55 * hierarchy_error)
                * (0.5 + 0.5 * state.neuro.predictive.hierarchy_confidence),
        );
        let determination = finite_unit(
            channels.frustration
                * (0.45 + 0.55 * channels.curiosity)
                * agency
                * (0.6 + 0.4 * finite_unit(personality.persistence)),
        );
        let relief = finite_unit(
            channels.satisfaction * (1.0 - channels.alarm) * (0.4 + 0.6 * evidence_confidence),
        );
        let epistemic_humility =
            finite_unit(0.35 * uncertainty + 0.30 * hierarchy_error + 0.35 * calibration_error);
        let cognitive_tension = finite_unit(
            0.55 * interactions.ambivalence
                + 0.25 * interactions.cautious_curiosity
                + 0.20 * interactions.replan_pressure,
        );

        let (empathic_resonance, care_motivation, interpersonal_caution) = match social {
            Some(evidence) => {
                let confidence = finite_unit(evidence.evidence_confidence);
                let relevance = finite_unit(evidence.interaction_relevance);
                let vulnerability = finite_unit(evidence.vulnerability);
                let severity = finite_unit(evidence.consequence_severity);
                let distress = finite_unit(evidence.observed_distress);
                let social_salience =
                    distress * (0.4 + 0.6 * vulnerability) * severity * relevance;
                let resonance = finite_unit(social_salience * confidence);
                let care =
                    finite_unit(resonance * (0.45 + 0.55 * agency) * learning_capacity);
                let caution = finite_unit(
                    vulnerability * severity * relevance * (0.35 + 0.65 * (1.0 - confidence)),
                );
                (resonance, care, caution)
            }
            None => (0.0, 0.0, 0.0),
        };

        // Higher-order emotions are composed only from available, validated
        // evidence. In particular, gratitude, trust, grief, and attachment are
        // not inferred without explicit attribution or longitudinal context.
        let joy = finite_unit(
            channels.satisfaction
                * positive_valence
                * (0.45 + 0.55 * evidence_confidence)
                * (1.0 - 0.5 * channels.alarm),
        );
        let hope = finite_unit(
            channels.anticipation
                * positive_valence
                * (0.35 + 0.65 * agency)
                * (0.5 + 0.5 * state.neuro.predictive.hierarchy_confidence),
        );
        let disappointment = finite_unit(
            channels.frustration
                * negative_prediction_error
                * (0.4 + 0.6 * evidence_confidence),
        );
        let concern = finite_unit(
            channels.alarm
                * (0.45 + 0.55 * uncertainty)
                * (0.5 + 0.5 * finite_unit(personality.caution)),
        );
        let serenity = finite_unit(
            positive_valence
                * safety
                * coherence
                * (1.0 - arousal)
                * (1.0 - channels.alarm),
        );
        let compassion =
            finite_unit(empathic_resonance * (0.5 + 0.5 * care_motivation));

        Ok(Self {
            wonder,
            awe_like,
            determination,
            relief,
            epistemic_humility,
            cognitive_tension,
            empathic_resonance,
            care_motivation,
            interpersonal_caution,
            joy,
            hope,
            disappointment,
            concern,
            serenity,
            compassion,
        })
    }

    /// Return all derived values in a stable order for telemetry and tests.
    pub fn values(self) -> [f32; 15] {
        [
            self.wonder,
            self.awe_like,
            self.determination,
            self.relief,
            self.epistemic_humility,
            self.cognitive_tension,
            self.empathic_resonance,
            self.care_motivation,
            self.interpersonal_caution,
            self.joy,
            self.hope,
            self.disappointment,
            self.concern,
            self.serenity,
            self.compassion,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{AffectDimensions, EmotionChannels};

    #[test]
    fn all_complex_signals_are_bounded() {
        let state = AffectState {
            phasic: EmotionChannels {
                curiosity: 0.9,
                frustration: 0.8,
                satisfaction: 0.7,
                alarm: 0.4,
                ..EmotionChannels::ZERO
            },
            dimensions: AffectDimensions {
                novelty: 0.9,
                uncertainty: 0.8,
                agency: 0.7,
                ..AffectDimensions::resting()
            },
            evidence_confidence: 0.8,
            ..AffectState::default()
        };
        let result = AffectiveComplexes::derive(
            &state,
            PersonalityTraits::ego_seed(),
            Some(SocialAffectEvidence {
                observed_distress: 0.9,
                vulnerability: 0.8,
                consequence_severity: 0.9,
                evidence_confidence: 0.8,
                interaction_relevance: 1.0,
            }),
        )
        .unwrap();

        assert!(result
            .values()
            .iter()
            .all(|value| { value.is_finite() && (0.0..=1.0).contains(value) }));
        assert!(result.wonder > 0.0);
        assert!(result.determination > 0.0);
        assert!(result.empathic_resonance > 0.0);
    }

    #[test]
    fn nuanced_emotions_follow_positive_and_negative_outcome_evidence() {
        let positive = AffectState {
            phasic: EmotionChannels {
                satisfaction: 0.9,
                anticipation: 0.8,
                ..EmotionChannels::ZERO
            },
            dimensions: crate::AffectDimensions {
                valence: 0.9,
                arousal: 0.15,
                agency: 0.8,
                uncertainty: 0.1,
                safety: 0.95,
                coherence: 0.9,
                novelty: 0.6,
            },
            evidence_confidence: 0.95,
            ..AffectState::default()
        };
        let positive_complexes =
            AffectiveComplexes::derive(&positive, PersonalityTraits::ego_seed(), None).unwrap();
        assert!(positive_complexes.joy > 0.0);
        assert!(positive_complexes.hope > 0.0);
        assert!(positive_complexes.serenity > 0.0);
        assert_eq!(positive_complexes.disappointment, 0.0);

        let negative = AffectState {
            phasic: EmotionChannels {
                alarm: 0.8,
                frustration: 0.9,
                ..EmotionChannels::ZERO
            },
            dimensions: crate::AffectDimensions {
                valence: -0.8,
                arousal: 0.9,
                uncertainty: 0.9,
                safety: 0.1,
                coherence: 0.2,
                ..crate::AffectDimensions::resting()
            },
            neuro: crate::NeuroState {
                reward_prediction_error: -0.8,
                ..crate::NeuroState::default()
            },
            evidence_confidence: 0.9,
            ..AffectState::default()
        };
        let negative_complexes =
            AffectiveComplexes::derive(&negative, PersonalityTraits::ego_seed(), None).unwrap();
        assert!(negative_complexes.disappointment > 0.0);
        assert!(negative_complexes.concern > 0.0);
        assert_eq!(negative_complexes.joy, 0.0);
        assert_eq!(negative_complexes.serenity, 0.0);
    }

    #[test]
    fn compassion_requires_explicit_social_evidence() {
        let state = AffectState::default();
        let evidence = SocialAffectEvidence {
            observed_distress: 0.9,
            vulnerability: 0.9,
            consequence_severity: 0.8,
            evidence_confidence: 0.95,
            interaction_relevance: 1.0,
        };
        let complexes =
            AffectiveComplexes::derive(&state, PersonalityTraits::ego_seed(), Some(evidence))
                .unwrap();
        assert!(complexes.empathic_resonance > 0.0);
        assert!(complexes.care_motivation > 0.0);
        assert!(complexes.compassion > 0.0);
    }

    #[test]
    fn social_signals_require_explicit_evidence() {
        let state = AffectState::default();
        let result =
            AffectiveComplexes::derive(&state, PersonalityTraits::ego_seed(), None).unwrap();

        assert_eq!(result.empathic_resonance, 0.0);
        assert_eq!(result.care_motivation, 0.0);
        assert_eq!(result.interpersonal_caution, 0.0);
    }

    #[test]
    fn unreliable_social_evidence_reduces_resonance_and_preserves_caution() {
        let state = AffectState::default();
        let low_confidence = SocialAffectEvidence {
            observed_distress: 1.0,
            vulnerability: 1.0,
            consequence_severity: 1.0,
            evidence_confidence: 0.1,
            interaction_relevance: 1.0,
        };
        let high_confidence = SocialAffectEvidence {
            evidence_confidence: 0.9,
            ..low_confidence
        };

        let low =
            AffectiveComplexes::derive(&state, PersonalityTraits::ego_seed(), Some(low_confidence))
                .unwrap();
        let high = AffectiveComplexes::derive(
            &state,
            PersonalityTraits::ego_seed(),
            Some(high_confidence),
        )
        .unwrap();

        assert!(low.empathic_resonance < high.empathic_resonance);
        assert!(low.interpersonal_caution > high.interpersonal_caution);
    }

    #[test]
    fn invalid_social_evidence_is_rejected() {
        let result = AffectiveComplexes::derive(
            &AffectState::default(),
            PersonalityTraits::ego_seed(),
            Some(SocialAffectEvidence {
                observed_distress: f32::NAN,
                vulnerability: 0.0,
                consequence_severity: 0.0,
                evidence_confidence: 0.0,
                interaction_relevance: 0.0,
            }),
        );
        assert_eq!(
            result,
            Err(AffectComplexError::InvalidEvidence {
                field: "observed_distress"
            })
        );
    }
}
