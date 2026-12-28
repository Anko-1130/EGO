use crate::model::{finite_unit, AffectState, ReasonCode};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DriveKind {
    Explore,
    Continue,
    SwitchTask,
    Verify,
    Protect,
    Replan,
    Consolidate,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Drive {
    pub kind: DriveKind,
    pub intensity: f32,
    pub confidence: f32,
    pub priority: f32,
    pub reason_codes: Vec<ReasonCode>,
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
        origin_event_ids: &[String],
    ) -> Vec<Drive> {
        let affect = state.effective_channels();
        let uncertainty = finite_unit(state.dimensions.uncertainty);
        let confidence = finite_unit(state.evidence_confidence) * (1.0 - uncertainty * 0.5);
        let minimum_intensity = if self.minimum_intensity.is_finite() {
            self.minimum_intensity.clamp(0.0, 1.0)
        } else {
            0.02
        };
        let expires_at_ms = now_ms.saturating_add(self.lifetime_ms.clamp(1, 300_000));
        let protect = affect.alarm * 0.95;
        let verify = (affect.alarm * (0.45 + uncertainty * 0.55)
            + affect.anticipation * uncertainty * 0.2)
            .clamp(0.0, 1.0);

        let candidates = [
            (
                DriveKind::Explore,
                affect.curiosity * (1.0 - affect.alarm * 0.70),
                vec![ReasonCode::NovelInformation],
            ),
            (
                DriveKind::Continue,
                affect.satisfaction,
                vec![ReasonCode::GoalProgress],
            ),
            (
                DriveKind::SwitchTask,
                affect.boredom * (1.0 - affect.alarm * 0.50),
                vec![ReasonCode::Stagnation],
            ),
            (
                DriveKind::Verify,
                verify,
                vec![ReasonCode::ThreatSignal, ReasonCode::UncertainEvidence],
            ),
            (DriveKind::Protect, protect, vec![ReasonCode::ThreatSignal]),
            (
                DriveKind::Replan,
                (affect.frustration * 0.80 + affect.boredom * 0.15).clamp(0.0, 1.0),
                vec![ReasonCode::RepeatedObstruction],
            ),
            (
                DriveKind::Consolidate,
                affect.satisfaction * 0.55,
                vec![ReasonCode::GoalProgress],
            ),
        ];

        candidates
            .into_iter()
            .filter_map(|(kind, intensity, reason_codes)| {
                let intensity = finite_unit(intensity);
                if intensity < minimum_intensity {
                    return None;
                }
                let priority = match kind {
                    DriveKind::Protect => 1.0,
                    DriveKind::Verify => 0.90,
                    DriveKind::Replan => 0.75,
                    DriveKind::Explore => 0.65,
                    DriveKind::Continue => 0.55,
                    DriveKind::SwitchTask => 0.40,
                    DriveKind::Consolidate => 0.30,
                } * intensity;

                Some(Drive {
                    kind,
                    intensity,
                    confidence,
                    priority,
                    reason_codes,
                    origin_event_ids: origin_event_ids.to_vec(),
                    expires_at_ms,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{AffectDimensions, EmotionChannels};

    #[test]
    fn alarm_produces_verify_and_protect_drives() {
        let state = AffectState {
            phasic: EmotionChannels {
                alarm: 1.0,
                ..EmotionChannels::ZERO
            },
            dimensions: AffectDimensions {
                uncertainty: 0.8,
                ..AffectDimensions::resting()
            },
            ..AffectState::default()
        };

        let drives = DriveGenerator::default().generate(&state, 100, &[]);
        assert!(drives.iter().any(|drive| drive.kind == DriveKind::Verify));
        assert!(drives.iter().any(|drive| drive.kind == DriveKind::Protect));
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
}
