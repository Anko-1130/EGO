use crate::event::{AffectEvent, EventValidationError};
use crate::model::{AffectDimensions, EmotionChannels, ReasonCode};

/// Transparent event appraisal. Values are signals, not claims of subjective feeling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AppraisalResult {
    pub impulses: EmotionChannels,
    pub dimension_targets: AffectDimensions,
    pub evidence_confidence: f32,
    pub reasons: [Option<ReasonCode>; 8],
}

#[derive(Debug, Clone, Copy, Default)]
pub struct AppraisalEngine;

impl AppraisalEngine {
    pub fn evaluate(&self, event: &AffectEvent) -> Result<AppraisalResult, EventValidationError> {
        event.validate()?;
        // Urgency changes response timing, not whether a hazard exists.
        let risk = event.threat_estimate * event.potential_impact;
        let severe_threat_penalty = (risk * (0.5 + 0.5 * event.reliability)).clamp(0.0, 1.0);

        let curiosity = event.novelty
            * event.information_gain
            * event.goal_relevance
            * event.reliability
            * (1.0 - severe_threat_penalty);

        let boredom = (1.0 - event.progress)
            * event.repetition
            * (1.0 - event.novelty)
            * event.goal_relevance
            * event.reliability;

        let alarm = risk * (0.5 + 0.5 * event.reliability);
        let frustration =
            event.obstruction * event.repeated_failure * event.goal_relevance * event.reliability;
        let satisfaction =
            event.progress * event.goal_relevance * event.outcome_confidence * event.reliability;
        let anticipation = (event.uncertainty * 0.45 + event.urgency * 0.55)
            * event.goal_relevance
            * event.reliability;

        let valence = (satisfaction * 0.55 - alarm * 0.65 - frustration * 0.30 - boredom * 0.15)
            .clamp(-1.0, 1.0);
        let arousal = (alarm * 0.9 + anticipation * 0.45 + curiosity * 0.35 + frustration * 0.25)
            .clamp(0.0, 1.0);
        let safety = (1.0 - event.threat_estimate * event.potential_impact).clamp(0.0, 1.0);

        let reasons = [
            (curiosity >= 0.05).then_some(ReasonCode::NovelInformation),
            (event.prediction_error * event.reliability >= 0.05)
                .then_some(ReasonCode::PredictionMismatch),
            (boredom >= 0.05).then_some(ReasonCode::Stagnation),
            (alarm >= 0.05).then_some(ReasonCode::ThreatSignal),
            (event.uncertainty >= 0.5 && anticipation >= 0.05)
                .then_some(ReasonCode::UncertainEvidence),
            (frustration >= 0.05).then_some(ReasonCode::RepeatedObstruction),
            (satisfaction >= 0.05).then_some(ReasonCode::GoalProgress),
            (event.urgency >= 0.5 && anticipation >= 0.05).then_some(ReasonCode::TimePressure),
        ];

        Ok(AppraisalResult {
            impulses: EmotionChannels {
                curiosity,
                boredom,
                alarm,
                frustration,
                satisfaction,
                anticipation,
            },
            dimension_targets: AffectDimensions {
                valence,
                arousal,
                agency: event.controllability,
                uncertainty: event.uncertainty,
                safety,
                coherence: 1.0 - event.prediction_error,
                novelty: event.novelty,
            },
            evidence_confidence: event.reliability,
            reasons,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event() -> AffectEvent {
        AffectEvent {
            event_id: "appraisal".into(),
            source: "test".into(),
            occurred_at_ms: 0,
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
            outcome_confidence: 0.0,
        }
    }

    #[test]
    fn curiosity_rises_for_reliable_novel_information() {
        let result = AppraisalEngine.evaluate(&event()).unwrap();
        assert!(result.impulses.curiosity > 0.9);
        assert_eq!(result.impulses.alarm, 0.0);
    }

    #[test]
    fn threat_reduces_exploration_and_raises_alarm() {
        let mut input = event();
        input.threat_estimate = 1.0;
        input.potential_impact = 1.0;
        input.urgency = 1.0;

        let result = AppraisalEngine.evaluate(&input).unwrap();
        assert!(result.impulses.alarm > 0.9);
        assert!(result.impulses.curiosity < 0.2);
    }

    #[test]
    fn severe_non_urgent_risk_still_raises_alarm() {
        let mut input = event();
        input.threat_estimate = 1.0;
        input.potential_impact = 1.0;
        input.urgency = 0.0;

        let result = AppraisalEngine.evaluate(&input).unwrap();

        assert!(result.impulses.alarm > 0.9);
        assert!(result.impulses.anticipation < 0.2);
        assert!(result.reasons.contains(&Some(ReasonCode::ThreatSignal)));
    }

    #[test]
    fn uncertain_low_reliability_risk_is_not_treated_as_certain() {
        let mut input = event();
        input.reliability = 0.1;
        input.threat_estimate = 1.0;
        input.potential_impact = 1.0;
        input.urgency = 1.0;
        input.uncertainty = 1.0;

        let result = AppraisalEngine.evaluate(&input).unwrap();
        assert!(result.impulses.alarm < 0.6);
        assert!(result.impulses.anticipation > 0.09);
    }
}
