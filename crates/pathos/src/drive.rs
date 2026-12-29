use crate::model::{finite_unit, AffectState, EmotionChannels, ReasonCode};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DriveKind {
    Explore,
    Continue,
    Prepare,
    SwitchTask,
    Verify,
    Protect,
    Replan,
    Consolidate,
}

/// A bounded record of the event that contributed to the current affect state.
#[derive(Debug, Clone, PartialEq)]
pub struct DriveEvidence {
    pub event_id: String,
    pub impulses: EmotionChannels,
    pub reason_codes: Vec<ReasonCode>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Drive {
    pub kind: DriveKind,
    pub intensity: f32,
    pub confidence: f32,
    pub priority: f32,
    pub reason_codes: Vec<ReasonCode>,
    /// Only events whose appraisal supports this particular drive are included.
    pub origin_event_ids: Vec<String>,
    pub expires_at_ms: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct DriveGenerator {
    pub minimum_intensity: f32,
    pub lifetime_ms: u64,
}

impl Default for DriveGenerator {
    fn default() -> Self {
        Self {
            minimum_intensity: 0.02,
            lifetime_ms: 5_000,
        }
    }
}

impl DriveGenerator {
    pub fn generate(
        &self,
        state: &AffectState,
        now_ms: u64,
        evidence: &[DriveEvidence],
    ) -> Vec<Drive> {
        let affect = state.effective_channels();
        let uncertainty = finite_unit(state.dimensions.uncertainty);
        let confidence = finite_unit(state.evidence_confidence) * (1.0 - uncertainty * 0.5);
        let regulation = state.neuro.homeostasis;
        let minimum_intensity = if self.minimum_intensity.is_finite() {
            self.minimum_intensity.clamp(0.0, 1.0)
        } else {
            0.02
        };
        let expires_at_ms = now_ms.saturating_add(self.lifetime_ms.clamp(1, 300_000));
        let protect = (affect.alarm * 0.95 + regulation.stability_need * 0.12).clamp(0.0, 1.0);
        let verify = (affect.alarm * (0.45 + uncertainty * 0.55)
            + affect.anticipation * uncertainty * 0.2
            + regulation.uncertainty_pressure * 0.18)
            .clamp(0.0, 1.0);

        let candidates = [
            (
                DriveKind::Explore,
                (affect.curiosity
                    * (1.0 - affect.alarm * 0.70)
                    * (1.0 - regulation.cognitive_load * 0.20)
                    + regulation.exploration_need * 0.08)
                    .clamp(0.0, 1.0),
            ),
            (
                DriveKind::Continue,
                affect.satisfaction * (1.0 - regulation.cognitive_load * 0.12),
            ),
            (
                DriveKind::Prepare,
                (affect.anticipation * 0.85 + regulation.uncertainty_pressure * 0.08)
                    .clamp(0.0, 1.0),
            ),
            (
                DriveKind::SwitchTask,
                affect.boredom * (1.0 - affect.alarm * 0.50),
            ),
            (DriveKind::Verify, verify),
            (DriveKind::Protect, protect),
            (
                DriveKind::Replan,
                (affect.frustration * 0.80
                    + affect.boredom * 0.15
                    + regulation.cognitive_load * 0.12)
                    .clamp(0.0, 1.0),
            ),
            (
                DriveKind::Consolidate,
                (affect.satisfaction * 0.55 + regulation.cognitive_load * 0.08).clamp(0.0, 1.0),
            ),
        ];

        candidates
            .into_iter()
            .filter_map(|(kind, raw_intensity)| {
                let intensity = finite_unit(raw_intensity);
                if intensity < minimum_intensity {
                    return None;
                }

                let priority = match kind {
                    DriveKind::Protect => 1.0,
                    DriveKind::Verify => 0.90,
                    DriveKind::Replan => 0.75,
                    DriveKind::Explore => 0.65,
                    DriveKind::Continue => 0.55,
                    DriveKind::Prepare => 0.60,
                    DriveKind::SwitchTask => 0.40,
                    DriveKind::Consolidate => 0.30,
                } * intensity;
                let (reason_codes, origin_event_ids) = trace_drive(kind, evidence);

                Some(Drive {
                    kind,
                    intensity,
                    confidence,
                    priority,
                    reason_codes,
                    origin_event_ids,
                    expires_at_ms,
                })
            })
            .collect()
    }
}

fn trace_drive(kind: DriveKind, evidence: &[DriveEvidence]) -> (Vec<ReasonCode>, Vec<String>) {
    let mut reason_codes = Vec::new();
    let mut origin_event_ids = Vec::new();

    for item in evidence {
        if !supports_drive(kind, item.impulses) {
            continue;
        }

        let mut contributed = false;
        for reason in &item.reason_codes {
            if reason_supports_drive(kind, *reason) {
                contributed = true;
                if !reason_codes.contains(reason) {
                    reason_codes.push(*reason);
                }
            }
        }

        if contributed && !origin_event_ids.contains(&item.event_id) {
            origin_event_ids.push(item.event_id.clone());
        }
    }

    // A drive can outlive the small recent-evidence window. In that case,
    // report persistence honestly instead of attributing it to unrelated events.
    if reason_codes.is_empty() {
        reason_codes.push(ReasonCode::PersistentState);
    }

    (reason_codes, origin_event_ids)
}

fn supports_drive(kind: DriveKind, impulses: EmotionChannels) -> bool {
    const MIN_EVIDENCE: f32 = 0.05;

    match kind {
        DriveKind::Explore => impulses.curiosity >= MIN_EVIDENCE,
        DriveKind::Continue | DriveKind::Consolidate => impulses.satisfaction >= MIN_EVIDENCE,
        DriveKind::Prepare => impulses.anticipation >= MIN_EVIDENCE,
        DriveKind::SwitchTask => impulses.boredom >= MIN_EVIDENCE,
        DriveKind::Verify => {
            impulses.alarm >= MIN_EVIDENCE || impulses.anticipation >= MIN_EVIDENCE
        }
        DriveKind::Protect => impulses.alarm >= MIN_EVIDENCE,
        DriveKind::Replan => {
            impulses.frustration >= MIN_EVIDENCE || impulses.boredom >= MIN_EVIDENCE
        }
    }
}

fn reason_supports_drive(kind: DriveKind, reason: ReasonCode) -> bool {
    match kind {
        DriveKind::Explore => matches!(
            reason,
            ReasonCode::NovelInformation
                | ReasonCode::PredictionMismatch
                | ReasonCode::LearningOpportunity
        ),
        DriveKind::Continue | DriveKind::Consolidate => reason == ReasonCode::GoalProgress,
        DriveKind::Prepare => matches!(
            reason,
            ReasonCode::PositiveExpectation
                | ReasonCode::NegativeExpectation
                | ReasonCode::AnticipationSignal
                | ReasonCode::TimePressure
                | ReasonCode::UncertainEvidence
        ),
        DriveKind::SwitchTask => reason == ReasonCode::Stagnation,
        DriveKind::Verify => matches!(
            reason,
            ReasonCode::ThreatSignal
                | ReasonCode::UncertainEvidence
                | ReasonCode::PredictionMismatch
                | ReasonCode::TimePressure
                | ReasonCode::VerificationPressure
        ),
        DriveKind::Protect => reason == ReasonCode::ThreatSignal,
        DriveKind::Replan => matches!(
            reason,
            ReasonCode::RepeatedObstruction | ReasonCode::Stagnation
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{AffectDimensions, EmotionChannels};

    #[test]
    fn alarm_produces_verify_and_protect_drives_with_matching_evidence() {
        let state = AffectState {
            phasic: EmotionChannels {
                alarm: 1.0,
                anticipation: 0.8,
                ..EmotionChannels::ZERO
            },
            dimensions: AffectDimensions {
                uncertainty: 0.8,
                ..AffectDimensions::resting()
            },
            ..AffectState::default()
        };
        let evidence = [DriveEvidence {
            event_id: "risk-observation".into(),
            impulses: EmotionChannels {
                alarm: 1.0,
                anticipation: 0.8,
                ..EmotionChannels::ZERO
            },
            reason_codes: vec![ReasonCode::ThreatSignal, ReasonCode::UncertainEvidence],
        }];

        let drives = DriveGenerator::default().generate(&state, 100, &evidence);
        let verify = drives
            .iter()
            .find(|drive| drive.kind == DriveKind::Verify)
            .unwrap();
        let protect = drives
            .iter()
            .find(|drive| drive.kind == DriveKind::Protect)
            .unwrap();

        assert!(verify.reason_codes.contains(&ReasonCode::UncertainEvidence));
        assert_eq!(protect.reason_codes, vec![ReasonCode::ThreatSignal]);
        assert_eq!(protect.origin_event_ids, vec!["risk-observation"]);
    }

    #[test]
    fn alarm_dampens_exploration() {
        let curiosity_only = AffectState {
            phasic: EmotionChannels {
                curiosity: 1.0,
                ..EmotionChannels::ZERO
            },
            ..AffectState::default()
        };
        let alarmed = AffectState {
            phasic: EmotionChannels {
                curiosity: 1.0,
                alarm: 1.0,
                ..EmotionChannels::ZERO
            },
            ..AffectState::default()
        };

        let generator = DriveGenerator::default();
        let open_drive = generator
            .generate(&curiosity_only, 0, &[])
            .into_iter()
            .find(|drive| drive.kind == DriveKind::Explore)
            .unwrap();
        let alarmed_drive = generator
            .generate(&alarmed, 0, &[])
            .into_iter()
            .find(|drive| drive.kind == DriveKind::Explore)
            .unwrap();

        assert!(alarmed_drive.intensity < open_drive.intensity);
    }

    #[test]
    fn drive_provenance_excludes_unrelated_events() {
        let state = AffectState {
            phasic: EmotionChannels {
                curiosity: 0.8,
                satisfaction: 0.7,
                ..EmotionChannels::ZERO
            },
            ..AffectState::default()
        };
        let evidence = [
            DriveEvidence {
                event_id: "curiosity-source".into(),
                impulses: EmotionChannels {
                    curiosity: 0.8,
                    ..EmotionChannels::ZERO
                },
                reason_codes: vec![ReasonCode::NovelInformation],
            },
            DriveEvidence {
                event_id: "progress-source".into(),
                impulses: EmotionChannels {
                    satisfaction: 0.7,
                    ..EmotionChannels::ZERO
                },
                reason_codes: vec![ReasonCode::GoalProgress],
            },
        ];

        let drives = DriveGenerator::default().generate(&state, 10, &evidence);
        let explore = drives
            .iter()
            .find(|drive| drive.kind == DriveKind::Explore)
            .unwrap();
        let continue_drive = drives
            .iter()
            .find(|drive| drive.kind == DriveKind::Continue)
            .unwrap();

        assert_eq!(explore.reason_codes, vec![ReasonCode::NovelInformation]);
        assert_eq!(explore.origin_event_ids, vec!["curiosity-source"]);
        assert_eq!(continue_drive.origin_event_ids, vec!["progress-source"]);
    }

    #[test]
    fn anticipation_generates_a_prepare_drive_with_forecast_provenance() {
        let state = AffectState {
            phasic: EmotionChannels {
                anticipation: 0.9,
                ..EmotionChannels::ZERO
            },
            ..AffectState::default()
        };
        let evidence = [DriveEvidence {
            event_id: "forecast-event".into(),
            impulses: EmotionChannels {
                anticipation: 0.9,
                ..EmotionChannels::ZERO
            },
            reason_codes: vec![ReasonCode::PositiveExpectation],
        }];
        let drives = DriveGenerator::default().generate(&state, 10, &evidence);
        let prepare = drives
            .iter()
            .find(|drive| drive.kind == DriveKind::Prepare)
            .unwrap();
        assert!(prepare.intensity > 0.4);
        assert_eq!(prepare.reason_codes, vec![ReasonCode::PositiveExpectation]);
        assert_eq!(prepare.origin_event_ids, vec!["forecast-event"]);
    }

    #[test]
    fn cognitive_load_promotes_replanning_and_consolidation() {
        let calm = AffectState::default();
        let loaded = AffectState {
            neuro: crate::NeuroState {
                homeostasis: crate::HomeostaticState {
                    cognitive_load: 1.0,
                    ..crate::HomeostaticState::default()
                },
                ..crate::NeuroState::default()
            },
            ..AffectState::default()
        };
        let generator = DriveGenerator::default();
        let calm_drives = generator.generate(&calm, 10, &[]);
        let loaded_drives = generator.generate(&loaded, 10, &[]);
        let intensity = |drives: &[Drive], kind| {
            drives
                .iter()
                .find(|drive| drive.kind == kind)
                .map(|drive| drive.intensity)
                .unwrap_or(0.0)
        };
        assert!(
            intensity(&loaded_drives, DriveKind::Replan)
                > intensity(&calm_drives, DriveKind::Replan)
        );
        assert!(
            intensity(&loaded_drives, DriveKind::Consolidate)
                > intensity(&calm_drives, DriveKind::Consolidate)
        );
    }

    #[test]
    fn persistent_drive_is_not_attributed_to_unrelated_events() {
        let state = AffectState {
            mood_baseline: EmotionChannels {
                curiosity: 1.0,
                ..EmotionChannels::ZERO
            },
            ..AffectState::default()
        };

        let drives = DriveGenerator::default().generate(&state, 10, &[]);
        let explore = drives
            .iter()
            .find(|drive| drive.kind == DriveKind::Explore)
            .unwrap();

        assert_eq!(explore.reason_codes, vec![ReasonCode::PersistentState]);
        assert!(explore.origin_event_ids.is_empty());
    }
}
