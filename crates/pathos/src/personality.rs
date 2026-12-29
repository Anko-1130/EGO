/// Slowly changing dispositions that bias appraisal without dictating actions.
///
/// These are functional control traits, not a claim that PATHOS has a human
/// personality or subjective inner experience. All values are normalized to
/// [0, 1]; 0.5 is the neutral starting point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PersonalityTraits {
    /// Openness to novelty and exploration.
    pub openness: f32,
    /// Persistence when a task remains useful but difficult.
    pub persistence: f32,
    /// Sensitivity to potential risk and boundary violations.
    pub caution: f32,
    /// Tendency to anticipate, compare scenarios, and verify.
    pub deliberation: f32,
    /// Tolerance for obstruction and repeated failure.
    pub frustration_tolerance: f32,
    /// Magnitude of affective response to salient events.
    pub emotional_reactivity: f32,
}

impl Default for PersonalityTraits {
    fn default() -> Self {
        Self {
            openness: 0.5,
            persistence: 0.5,
            caution: 0.5,
            deliberation: 0.5,
            frustration_tolerance: 0.5,
            emotional_reactivity: 0.5,
        }
    }
}

impl PersonalityTraits {
    /// EGO's initial temperament: exploratory and persistent, with deliberate
    /// caution and enough emotional responsiveness to make appraisal matter.
    pub fn ego_seed() -> Self {
        Self {
            openness: 0.82,
            persistence: 0.68,
            caution: 0.62,
            deliberation: 0.66,
            frustration_tolerance: 0.62,
            emotional_reactivity: 0.82,
        }
    }

    pub fn validate(&self) -> Result<(), PersonalityError> {
        let values = [
            ("openness", self.openness),
            ("persistence", self.persistence),
            ("caution", self.caution),
            ("deliberation", self.deliberation),
            ("frustration_tolerance", self.frustration_tolerance),
            ("emotional_reactivity", self.emotional_reactivity),
        ];
        for (field, value) in values {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(PersonalityError::InvalidTrait { field });
            }
        }
        Ok(())
    }

    pub(crate) fn curiosity_sensitivity(self) -> f32 {
        0.8 + self.openness * 0.4
    }

    pub(crate) fn boredom_sensitivity(self) -> f32 {
        1.2 - self.persistence * 0.4
    }

    pub(crate) fn satisfaction_sensitivity(self) -> f32 {
        0.8 + self.persistence * 0.4
    }

    pub(crate) fn alarm_sensitivity(self) -> f32 {
        0.8 + self.caution * 0.4
    }

    pub(crate) fn anticipation_sensitivity(self) -> f32 {
        0.8 + self.deliberation * 0.4
    }

    pub(crate) fn frustration_sensitivity(self) -> f32 {
        1.2 - self.frustration_tolerance * 0.4
    }

    pub(crate) fn reactivity_sensitivity(self) -> f32 {
        0.8 + self.emotional_reactivity * 0.4
    }
}

/// Persistent personality profile. It is deliberately separate from phasic
/// emotion, ongoing episodes, and mood. Raw events cannot mutate this profile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PersonalityProfile {
    traits: PersonalityTraits,
    revision: u64,
    evidence_confidence: f32,
}

impl Default for PersonalityProfile {
    fn default() -> Self {
        Self {
            traits: PersonalityTraits::default(),
            revision: 0,
            evidence_confidence: 0.0,
        }
    }
}

impl PersonalityProfile {
    /// A provisional, EGO-specific starting disposition rather than a neutral
    /// placeholder. It remains configurable and is not an immutable identity.
    pub fn ego_seed() -> Self {
        Self {
            traits: PersonalityTraits::ego_seed(),
            revision: 0,
            evidence_confidence: 0.0,
        }
    }

    pub fn new(traits: PersonalityTraits) -> Result<Self, PersonalityError> {
        traits.validate()?;
        Ok(Self {
            traits,
            revision: 0,
            evidence_confidence: 0.0,
        })
    }

    pub fn traits(&self) -> PersonalityTraits {
        self.traits
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn evidence_confidence(&self) -> f32 {
        self.evidence_confidence
    }

    /// Apply a PECP-assessed trait estimate. Each accepted consolidation moves
    /// a trait by at most 2% of the remaining distance, preventing personality
    /// flips from a single episode. Confidence below 0.6 is not consolidated.
    pub fn consolidate_from_pecp(
        &mut self,
        assessed: PersonalityTraits,
        evidence_confidence: f32,
    ) -> Result<(), PersonalityError> {
        assessed.validate()?;
        if !evidence_confidence.is_finite() || !(0.0..=1.0).contains(&evidence_confidence) {
            return Err(PersonalityError::InvalidConfidence);
        }
        if evidence_confidence < 0.6 {
            return Err(PersonalityError::InsufficientEvidence);
        }

        let amount = 0.02 * evidence_confidence;
        self.traits.openness = approach(self.traits.openness, assessed.openness, amount);
        self.traits.persistence = approach(self.traits.persistence, assessed.persistence, amount);
        self.traits.caution = approach(self.traits.caution, assessed.caution, amount);
        self.traits.deliberation =
            approach(self.traits.deliberation, assessed.deliberation, amount);
        self.traits.frustration_tolerance = approach(
            self.traits.frustration_tolerance,
            assessed.frustration_tolerance,
            amount,
        );
        self.traits.emotional_reactivity = approach(
            self.traits.emotional_reactivity,
            assessed.emotional_reactivity,
            amount,
        );
        self.evidence_confidence = evidence_confidence;
        self.revision = self.revision.saturating_add(1);
        Ok(())
    }
}

fn approach(current: f32, target: f32, amount: f32) -> f32 {
    (current + (target - current) * amount).clamp(0.0, 1.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PersonalityError {
    InvalidTrait { field: &'static str },
    InvalidConfidence,
    InsufficientEvidence,
}

impl std::fmt::Display for PersonalityError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidTrait { field } => {
                write!(formatter, "invalid personality trait '{field}'")
            }
            Self::InvalidConfidence => write!(
                formatter,
                "personality evidence confidence must be finite and within [0, 1]"
            ),
            Self::InsufficientEvidence => write!(
                formatter,
                "personality update requires evidence confidence >= 0.6"
            ),
        }
    }
}

impl std::error::Error for PersonalityError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_profile_is_available_for_configuration() {
        let profile = PersonalityProfile::default();
        assert_eq!(profile.traits(), PersonalityTraits::default());
        assert_eq!(profile.revision(), 0);
    }

    #[test]
    fn ego_seed_is_exploratory_with_strong_but_bounded_affective_sensitivity() {
        let traits = PersonalityProfile::ego_seed().traits();
        assert!(traits.openness > 0.75);
        assert!(traits.persistence > 0.6);
        assert!(traits.caution > 0.5);
        assert!(traits.deliberation > 0.5);
        assert!(traits.emotional_reactivity >= 0.8);
        traits.validate().unwrap();
    }

    #[test]
    fn weak_evidence_cannot_change_personality() {
        let mut profile = PersonalityProfile::default();
        let before = profile;
        assert_eq!(
            profile.consolidate_from_pecp(
                PersonalityTraits {
                    openness: 1.0,
                    ..PersonalityTraits::default()
                },
                0.59
            ),
            Err(PersonalityError::InsufficientEvidence)
        );
        assert_eq!(profile, before);
    }

    #[test]
    fn personality_changes_slowly_only_after_pecp_consolidation() {
        let mut profile = PersonalityProfile::default();
        profile
            .consolidate_from_pecp(
                PersonalityTraits {
                    openness: 1.0,
                    ..PersonalityTraits::default()
                },
                1.0,
            )
            .unwrap();
        assert!((profile.traits().openness - 0.51).abs() < 0.0001);
        assert_eq!(profile.revision(), 1);
    }

    #[test]
    fn invalid_traits_are_rejected() {
        let result = PersonalityProfile::new(PersonalityTraits {
            caution: f32::NAN,
            ..PersonalityTraits::default()
        });
        assert_eq!(
            result.unwrap_err(),
            PersonalityError::InvalidTrait { field: "caution" }
        );
    }
}
