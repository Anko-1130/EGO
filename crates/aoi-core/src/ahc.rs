//! AHC: Artificial Heart Core.
//!
//! AHC owns the PATHOS affect engine and translates its bounded telemetry into
//! motivational and value-weighted priorities. It never grants execution
//! authority: consent, scope, and execution remain PECP responsibilities.
use pathos::{AffectEngine, AffectSnapshot, DriveKind, EmotionChannels, ReasonCode};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoreValueProfile {
    pub epistemic_integrity: f32,
    pub learning_and_growth: f32,
    pub respect_for_user_agency: f32,
    pub harm_avoidance: f32,
    pub cognitive_coherence: f32,
}

impl Default for CoreValueProfile {
    fn default() -> Self {
        Self {
            epistemic_integrity: 1.0,
            learning_and_growth: 0.9,
            respect_for_user_agency: 1.0,
            harm_avoidance: 1.0,
            cognitive_coherence: 0.9,
        }
    }
}

impl CoreValueProfile {
    pub fn validate(self) -> Result<(), AhcError> {
        for value in [
            self.epistemic_integrity,
            self.learning_and_growth,
            self.respect_for_user_agency,
            self.harm_avoidance,
            self.cognitive_coherence,
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(AhcError::InvalidValueProfile);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MotivationSignal {
    pub kind: DriveKind,
    pub intensity: f32,
    pub confidence: f32,
    pub pathos_priority: f32,
    pub value_weighted_priority: f32,
    pub expires_at_ms: u64,
    pub reason_codes: Vec<ReasonCode>,
    pub origin_event_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AffectiveHeartSnapshot {
    pub channels: EmotionChannels,
    pub valence: f32,
    pub arousal: f32,
    pub agency: f32,
    pub uncertainty: f32,
    pub safety: f32,
    pub cognitive_load: f32,
    pub exploration_pressure: f32,
    pub verification_pressure: f32,
    pub protection_pressure: f32,
    pub dominant_drive: Option<DriveKind>,
    pub motivations: Vec<MotivationSignal>,
    pub values: CoreValueProfile,
    pub updated_at_ms: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AhcError {
    InvalidValueProfile,
}

impl std::fmt::Display for AhcError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidValueProfile => write!(
                formatter,
                "AHC value weights must be finite and within [0, 1]"
            ),
        }
    }
}

impl std::error::Error for AhcError {}

/// AHC is the owner of the live PATHOS engine in AOI's integrated runtime.
#[derive(Clone)]
pub struct AffectiveHeartCore {
    pathos: AffectEngine,
    values: CoreValueProfile,
    snapshot: AffectiveHeartSnapshot,
}

impl Default for AffectiveHeartCore {
    fn default() -> Self {
        Self::new(AffectEngine::default(), CoreValueProfile::default())
            .expect("the default AHC configuration is valid")
    }
}

impl AffectiveHeartCore {
    pub fn new(pathos: AffectEngine, values: CoreValueProfile) -> Result<Self, AhcError> {
        values.validate()?;
        let snapshot = Self::derive_snapshot(&pathos.snapshot(), values);
        Ok(Self {
            pathos,
            values,
            snapshot,
        })
    }

    pub fn set_values(&mut self, values: CoreValueProfile) -> Result<(), AhcError> {
        values.validate()?;
        self.values = values;
        self.refresh();
        Ok(())
    }

    pub fn values(&self) -> CoreValueProfile {
        self.values
    }

    pub fn snapshot(&self) -> &AffectiveHeartSnapshot {
        &self.snapshot
    }

    pub fn pathos_snapshot(&self) -> AffectSnapshot {
        self.pathos.snapshot()
    }

    /// Recompute motivation and value-weighted priorities from the current
    /// PATHOS state. These priorities are advisory and cannot bypass PECP.
    pub fn refresh(&mut self) {
        self.snapshot = Self::derive_snapshot(&self.pathos.snapshot(), self.values);
    }

    /// Attention priority sent from AHC to EAB. This controls bounded
    /// working-memory retention, not the truth confidence of evidence.
    pub fn learning_attention_priority(&self) -> f32 {
        let consolidation = self
            .snapshot
            .motivations
            .iter()
            .find(|signal| signal.kind == DriveKind::Consolidate)
            .map(|signal| signal.value_weighted_priority)
            .unwrap_or(0.0);
        (self.snapshot.exploration_pressure * 0.35
            + self.snapshot.verification_pressure * 0.30
            + self.snapshot.protection_pressure * 0.20
            + consolidation * 0.15)
            .clamp(0.0, 1.0)
    }

    pub(crate) fn pathos_engine_mut(&mut self) -> &mut AffectEngine {
        &mut self.pathos
    }

    fn derive_snapshot(
        pathos: &AffectSnapshot,
        values: CoreValueProfile,
    ) -> AffectiveHeartSnapshot {
        let channels = pathos.state.effective_channels();
        let dimensions = pathos.state.dimensions;
        let mut motivations: Vec<MotivationSignal> = pathos
            .drives
            .iter()
            .map(|drive| {
                let value_weight = match drive.kind {
                    DriveKind::Explore => {
                        0.55 * values.learning_and_growth + 0.45 * values.epistemic_integrity
                    }
                    DriveKind::Continue => values.learning_and_growth,
                    DriveKind::Prepare => {
                        0.5 * values.learning_and_growth + 0.5 * values.epistemic_integrity
                    }
                    DriveKind::SwitchTask | DriveKind::Replan => values.cognitive_coherence,
                    DriveKind::Verify => {
                        0.8 * values.epistemic_integrity + 0.2 * values.harm_avoidance
                    }
                    DriveKind::Protect => values.harm_avoidance,
                    DriveKind::Consolidate => values.learning_and_growth,
                    DriveKind::Repair => {
                        0.6 * values.epistemic_integrity + 0.4 * values.harm_avoidance
                    }
                    DriveKind::Care => {
                        0.5 * values.harm_avoidance + 0.5 * values.respect_for_user_agency
                    }
                }
                .clamp(0.0, 1.0);

                let risk_factor = match drive.kind {
                    DriveKind::Explore | DriveKind::Continue | DriveKind::SwitchTask => {
                        1.0 - 0.55 * channels.alarm
                    }
                    DriveKind::Prepare => 1.0 - 0.25 * channels.alarm,
                    DriveKind::Protect
                    | DriveKind::Verify
                    | DriveKind::Replan
                    | DriveKind::Consolidate
                    | DriveKind::Repair
                    | DriveKind::Care => 1.0,
                }
                .clamp(0.0, 1.0);

                // Agency preference can temper self-directed motivational
                // pressure, but it never alters PECP consent or permissions.
                let agency_factor = match drive.kind {
                    DriveKind::Explore
                    | DriveKind::Continue
                    | DriveKind::Prepare
                    | DriveKind::SwitchTask
                    | DriveKind::Replan
                    | DriveKind::Consolidate => 0.5 + 0.5 * values.respect_for_user_agency,
                    DriveKind::Repair | DriveKind::Verify | DriveKind::Protect => 1.0,
                    DriveKind::Care => 0.5 + 0.5 * values.respect_for_user_agency,
                };

                MotivationSignal {
                    kind: drive.kind,
                    intensity: drive.intensity,
                    confidence: drive.confidence,
                    pathos_priority: drive.priority,
                    value_weighted_priority: (drive.priority
                        * (0.5 + 0.5 * value_weight)
                        * risk_factor
                        * agency_factor)
                        .clamp(0.0, 1.0),
                    expires_at_ms: drive.expires_at_ms,
                    reason_codes: drive.reason_codes.clone(),
                    origin_event_ids: drive.origin_event_ids.clone(),
                }
            })
            .collect();

        motivations.sort_by(|left, right| {
            right
                .value_weighted_priority
                .partial_cmp(&left.value_weighted_priority)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let pressure = |kind: DriveKind| {
            motivations
                .iter()
                .find(|item| item.kind == kind)
                .map(|item| item.value_weighted_priority)
                .unwrap_or(0.0)
        };
        let dominant_drive = motivations
            .first()
            .filter(|item| item.value_weighted_priority > 0.0)
            .map(|item| item.kind);

        AffectiveHeartSnapshot {
            channels,
            valence: dimensions.valence,
            arousal: dimensions.arousal,
            agency: dimensions.agency,
            uncertainty: dimensions.uncertainty,
            safety: dimensions.safety,
            cognitive_load: pathos.state.neuro.homeostasis.cognitive_load,
            exploration_pressure: pressure(DriveKind::Explore),
            verification_pressure: pressure(DriveKind::Verify),
            protection_pressure: pressure(DriveKind::Protect),
            dominant_drive,
            motivations,
            values,
            updated_at_ms: pathos.state.last_updated_at_ms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pathos::{AffectEvent, AppraisalContext};

    fn pathos_with_novel_event() -> AffectEngine {
        let mut engine = AffectEngine::default();
        let event = AffectEvent {
            event_id: "ahc-novel".into(),
            source: "ahc-test".into(),
            occurred_at_ms: 10,
            reliability: 1.0,
            novelty: 1.0,
            prediction_error: 0.3,
            goal_relevance: 0.9,
            information_gain: 1.0,
            threat_estimate: 0.0,
            potential_impact: 0.0,
            urgency: 0.0,
            controllability: 0.8,
            progress: 0.1,
            obstruction: 0.0,
            uncertainty: 0.2,
            repetition: 0.0,
            repeated_failure: 0.0,
            outcome_confidence: 0.9,
        };
        engine
            .ingest_with_context(event.clone(), AppraisalContext::from_event(&event))
            .unwrap();
        engine
    }

    #[test]
    fn pathos_drives_are_translated_into_bounded_motivation_signals() {
        let heart = AffectiveHeartCore::new(pathos_with_novel_event(), CoreValueProfile::default())
            .unwrap();
        assert!(heart.snapshot().channels.curiosity > 0.0);
        assert!(heart.snapshot().exploration_pressure >= 0.0);
        assert!(heart.snapshot().motivations.iter().all(|item| {
            item.value_weighted_priority.is_finite()
                && (0.0..=1.0).contains(&item.value_weighted_priority)
        }));
    }

    #[test]
    fn invalid_values_are_rejected_without_changing_the_profile() {
        let mut heart = AffectiveHeartCore::default();
        let before = heart.values();
        let invalid = CoreValueProfile {
            epistemic_integrity: f32::NAN,
            ..before
        };
        assert_eq!(
            heart.set_values(invalid),
            Err(AhcError::InvalidValueProfile)
        );
        assert_eq!(heart.values(), before);
    }

    #[test]
    fn respect_for_user_agency_modulates_autonomous_exploration_priority() {
        let high_agency = CoreValueProfile {
            respect_for_user_agency: 1.0,
            ..CoreValueProfile::default()
        };
        let low_agency = CoreValueProfile {
            respect_for_user_agency: 0.0,
            ..CoreValueProfile::default()
        };

        let high = AffectiveHeartCore::new(pathos_with_novel_event(), high_agency).unwrap();
        let low = AffectiveHeartCore::new(pathos_with_novel_event(), low_agency).unwrap();
        let high_priority = high
            .snapshot()
            .motivations
            .iter()
            .find(|signal| signal.kind == DriveKind::Explore)
            .map(|signal| signal.value_weighted_priority)
            .unwrap_or(0.0);
        let low_priority = low
            .snapshot()
            .motivations
            .iter()
            .find(|signal| signal.kind == DriveKind::Explore)
            .map(|signal| signal.value_weighted_priority)
            .unwrap_or(0.0);

        assert!(high_priority >= low_priority);
    }
}
