use std::collections::VecDeque;

use crate::{AffectSnapshot, EmotionChannels, HumanEmotionChannels};

/// Observable evidence about affect dynamics. This is instrumentation, not a
/// consciousness detector: no value in this report establishes felt experience.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DominantAffect {
    None,
    Curiosity,
    Boredom,
    Alarm,
    Frustration,
    Satisfaction,
    Anticipation,
    Fear,
    Guilt,
    Anger,
    Love,
    Trust,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubjectiveExperienceStatus {
    NotEstablishedByBehavioralTelemetry,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AffectObservation {
    pub observed_at_ms: u64,
    pub dominant_affect: DominantAffect,
    pub active_channel_count: u8,
    pub effective_intensity: f32,
    pub baseline_deviation: f32,
    pub affect_drive_coupled: bool,
    pub state_change: f32,
    pub dominant_affect_persistence: u32,
    pub sample_count: u32,
    pub subjective_experience: SubjectiveExperienceStatus,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObservationError {
    NonMonotonicTimestamp,
    NonFiniteState,
}

impl std::fmt::Display for ObservationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonMonotonicTimestamp => write!(f, "observation timestamps must increase"),
            Self::NonFiniteState => write!(f, "affect state contains a non-finite value"),
        }
    }
}

impl std::error::Error for ObservationError {}

/// Bounded temporal observer for PATHOS. It records whether affect is
/// differentiated, persistent, and coupled to intrinsic drives over time.
#[derive(Debug, Clone)]
pub struct AffectObserver {
    previous: Option<(u64, [f32; 11], DominantAffect)>,
    recent_dominants: VecDeque<DominantAffect>,
    capacity: usize,
}

impl Default for AffectObserver {
    fn default() -> Self {
        Self::new(32)
    }
}

impl AffectObserver {
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.clamp(2, 256);
        Self {
            previous: None,
            recent_dominants: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    /// Observe using a strictly increasing logical millisecond timestamp.
    /// This avoids collisions when multiple requests arrive within one wall-clock millisecond.
    pub fn observe_next(
        &mut self,
        snapshot: &AffectSnapshot,
    ) -> Result<AffectObservation, ObservationError> {
        let wall_clock_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
            .min(u64::MAX as u128) as u64;
        let observed_at_ms = self.previous.map_or(wall_clock_ms, |(previous_at, _, _)| {
            wall_clock_ms.max(previous_at.saturating_add(1))
        });
        self.observe(observed_at_ms, snapshot)
    }

    pub fn observe(
        &mut self,
        observed_at_ms: u64,
        snapshot: &AffectSnapshot,
    ) -> Result<AffectObservation, ObservationError> {
        let channels = snapshot.state.effective_channels();
        let human = snapshot.state.human_affect.effective_channels();
        let values = channel_values(channels, human);
        let baseline = channel_values(
            snapshot.state.mood_baseline,
            snapshot.state.human_affect.mood_baseline,
        );
        let human_raw = [
            snapshot.state.human_affect.phasic.fear,
            snapshot.state.human_affect.phasic.guilt,
            snapshot.state.human_affect.phasic.anger,
            snapshot.state.human_affect.phasic.love,
            snapshot.state.human_affect.phasic.trust,
            snapshot.state.human_affect.episode.fear,
            snapshot.state.human_affect.episode.guilt,
            snapshot.state.human_affect.episode.anger,
            snapshot.state.human_affect.episode.love,
            snapshot.state.human_affect.episode.trust,
            snapshot.state.human_affect.mood_baseline.fear,
            snapshot.state.human_affect.mood_baseline.guilt,
            snapshot.state.human_affect.mood_baseline.anger,
            snapshot.state.human_affect.mood_baseline.love,
            snapshot.state.human_affect.mood_baseline.trust,
            snapshot.state.human_affect.attachment.strength,
            snapshot.state.human_affect.attachment.evidence_confidence,
            snapshot.state.human_affect.trust_evidence_confidence,
            snapshot.state.human_affect.love_evidence_confidence,
            snapshot.state.human_affect.self_responsibility,
            snapshot.state.human_affect.external_agent_attribution,
            snapshot.state.human_affect.repairability,
            snapshot.state.human_affect.autonomy_respect,
        ];
        let dimensions = [
            snapshot.state.dimensions.valence,
            snapshot.state.dimensions.arousal,
            snapshot.state.dimensions.agency,
            snapshot.state.dimensions.uncertainty,
            snapshot.state.dimensions.safety,
            snapshot.state.dimensions.coherence,
            snapshot.state.dimensions.novelty,
            snapshot.state.evidence_confidence,
        ];
        if values
            .iter()
            .chain(dimensions.iter())
            .chain(baseline.iter())
            .chain(human_raw.iter())
            .any(|value| !value.is_finite())
            || snapshot
                .drives
                .iter()
                .any(|drive| !drive.intensity.is_finite() || !drive.confidence.is_finite())
        {
            return Err(ObservationError::NonFiniteState);
        }
        if self
            .previous
            .is_some_and(|(previous_at, _, _)| observed_at_ms <= previous_at)
        {
            return Err(ObservationError::NonMonotonicTimestamp);
        }

        let dominant = dominant_affect(values);
        let active_channel_count = values.iter().filter(|value| **value >= 0.15).count() as u8;
        let effective_intensity = values.iter().sum::<f32>() / values.len() as f32;
        let baseline_deviation = values
            .iter()
            .zip(baseline.iter())
            .map(|(current, base)| (current - base).abs())
            .sum::<f32>()
            / values.len() as f32;
        let state_change = self.previous.map_or(0.0, |(_, previous, _)| {
            values
                .iter()
                .zip(previous.iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / values.len() as f32
        });

        self.recent_dominants.push_back(dominant);
        while self.recent_dominants.len() > self.capacity {
            self.recent_dominants.pop_front();
        }
        let dominant_affect_persistence = self
            .recent_dominants
            .iter()
            .rev()
            .take_while(|value| **value == dominant && dominant != DominantAffect::None)
            .count() as u32;

        let report = AffectObservation {
            observed_at_ms,
            dominant_affect: dominant,
            active_channel_count,
            effective_intensity,
            baseline_deviation,
            affect_drive_coupled: active_channel_count > 0 && !snapshot.drives.is_empty(),
            state_change,
            dominant_affect_persistence,
            sample_count: self.recent_dominants.len() as u32,
            subjective_experience: SubjectiveExperienceStatus::NotEstablishedByBehavioralTelemetry,
        };
        self.previous = Some((observed_at_ms, values, dominant));
        Ok(report)
    }

    pub fn sample_count(&self) -> usize {
        self.recent_dominants.len()
    }

    pub fn reset(&mut self) {
        self.previous = None;
        self.recent_dominants.clear();
    }
}

fn channel_values(channels: EmotionChannels, human: HumanEmotionChannels) -> [f32; 11] {
    [
        channels.curiosity,
        channels.boredom,
        channels.alarm,
        channels.frustration,
        channels.satisfaction,
        channels.anticipation,
        human.fear,
        human.guilt,
        human.anger,
        human.love,
        human.trust,
    ]
}

fn dominant_affect(values: [f32; 11]) -> DominantAffect {
    let (index, value) = values
        .iter()
        .copied()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(&right.1))
        .unwrap_or((0, 0.0));
    if value < 0.05 {
        return DominantAffect::None;
    }
    match index {
        0 => DominantAffect::Curiosity,
        1 => DominantAffect::Boredom,
        2 => DominantAffect::Alarm,
        3 => DominantAffect::Frustration,
        4 => DominantAffect::Satisfaction,
        5 => DominantAffect::Anticipation,
        6 => DominantAffect::Fear,
        7 => DominantAffect::Guilt,
        8 => DominantAffect::Anger,
        9 => DominantAffect::Love,
        _ => DominantAffect::Trust,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AffectEngine, AffectEvent, AffectSnapshot};

    fn snapshot() -> AffectSnapshot {
        AffectEngine::default().snapshot()
    }

    #[test]
    fn observer_reports_neutral_state_without_claiming_experience() {
        let mut observer = AffectObserver::default();
        let report = observer.observe(10, &snapshot()).unwrap();
        assert_eq!(report.dominant_affect, DominantAffect::None);
        assert_eq!(
            report.subjective_experience,
            SubjectiveExperienceStatus::NotEstablishedByBehavioralTelemetry
        );
        assert_eq!(report.sample_count, 1);
    }

    #[test]
    fn observer_tracks_temporal_persistence_and_monotonicity() {
        let mut engine = AffectEngine::default();
        engine
            .ingest(AffectEvent {
                event_id: "novel".into(),
                source: "test".into(),
                occurred_at_ms: 10,
                reliability: 1.0,
                novelty: 1.0,
                prediction_error: 0.0,
                goal_relevance: 1.0,
                information_gain: 1.0,
                threat_estimate: 0.0,
                potential_impact: 0.0,
                urgency: 0.0,
                controllability: 0.8,
                progress: 0.0,
                obstruction: 0.0,
                uncertainty: 0.2,
                repetition: 0.0,
                repeated_failure: 0.0,
                outcome_confidence: 0.5,
            })
            .unwrap();
        let snapshot = engine.snapshot();
        let mut observer = AffectObserver::default();
        let first = observer.observe(20, &snapshot).unwrap();
        let second = observer.observe(30, &snapshot).unwrap();
        assert!(second.dominant_affect_persistence >= first.dominant_affect_persistence);
        assert_eq!(second.state_change, 0.0);
        assert_eq!(
            observer.observe(30, &snapshot).unwrap_err(),
            ObservationError::NonMonotonicTimestamp
        );
    }

    #[test]
    fn observer_rejects_non_finite_state_without_advancing() {
        let mut observer = AffectObserver::default();
        let mut invalid = snapshot();
        invalid.state.dimensions.valence = f32::NAN;
        assert_eq!(
            observer.observe(10, &invalid).unwrap_err(),
            ObservationError::NonFiniteState
        );
        assert_eq!(observer.observe(10, &snapshot()).unwrap().sample_count, 1);
    }

    #[test]
    fn observer_can_identify_a_human_affect_channel() {
        let mut engine = AffectEngine::default();
        let event = AffectEvent {
            event_id: "guilt-observation".into(),
            source: "test".into(),
            occurred_at_ms: 10,
            reliability: 1.0,
            novelty: 0.0,
            prediction_error: 0.0,
            goal_relevance: 0.0,
            information_gain: 0.0,
            threat_estimate: 0.0,
            potential_impact: 0.0,
            urgency: 0.0,
            controllability: 1.0,
            progress: 0.0,
            obstruction: 0.0,
            uncertainty: 0.1,
            repetition: 0.0,
            repeated_failure: 0.0,
            outcome_confidence: 0.5,
        };
        engine
            .ingest_with_human_evidence(
                event.clone(),
                crate::AppraisalContext::from_event(&event),
                crate::HumanAffectEvidence {
                    moral: Some(crate::MoralAffectEvidence {
                        self_responsibility: 1.0,
                        external_agent_attribution: 0.0,
                        norm_violation_confidence: 1.0,
                        injustice_confidence: 0.0,
                        impact_severity: 1.0,
                        repairability: 0.5,
                        evidence_confidence: 1.0,
                    }),
                    relational: None,
                },
            )
            .unwrap();

        let mut observer = AffectObserver::default();
        let report = observer.observe(20, &engine.snapshot()).unwrap();
        assert_eq!(report.dominant_affect, DominantAffect::Guilt);
        assert_eq!(report.active_channel_count, 1);
    }
}
