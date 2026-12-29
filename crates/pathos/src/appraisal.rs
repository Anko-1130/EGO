use crate::context::{AppraisalContext, ContextValidationError};
use crate::event::{AffectEvent, EventValidationError};
use crate::model::{AffectDimensions, EmotionChannels, ReasonCode};
use crate::personality::PersonalityTraits;

/// Interpretable sub-factors for each primary affective channel.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CuriosityBreakdown {
    pub information_gap: f32,
    pub novelty: f32,
    pub incongruity: f32,
    pub learnability: f32,
    pub information_value: f32,
    pub learning_progress: f32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BoredomBreakdown {
    pub stagnation: f32,
    pub low_novelty: f32,
    pub low_information: f32,
    pub low_progress: f32,
    pub task_disengagement: f32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AlarmBreakdown {
    pub probability: f32,
    pub severity: f32,
    pub imminence: f32,
    pub evidence_confidence: f32,
    pub irreversibility: f32,
    pub verification_pressure: f32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FrustrationBreakdown {
    pub obstruction: f32,
    pub repeated_failure: f32,
    pub goal_relevance: f32,
    pub agency: f32,
    pub blocked_progress: f32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SatisfactionBreakdown {
    pub goal_progress: f32,
    pub goal_alignment: f32,
    pub outcome_confidence: f32,
    pub prediction_success: f32,
    pub learning_progress: f32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AnticipationBreakdown {
    pub positive: f32,
    pub negative: f32,
    pub uncertainty: f32,
    pub preparation: f32,
}

/// Full appraisal explanation retained with the latest accepted event.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AffectAppraisalBreakdown {
    pub curiosity: CuriosityBreakdown,
    pub boredom: BoredomBreakdown,
    pub alarm: AlarmBreakdown,
    pub frustration: FrustrationBreakdown,
    pub satisfaction: SatisfactionBreakdown,
    pub anticipation: AnticipationBreakdown,
}

/// Transparent event appraisal. These are functional signals, not proof of
/// subjective feeling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AppraisalResult {
    pub impulses: EmotionChannels,
    pub dimension_targets: AffectDimensions,
    pub evidence_confidence: f32,
    pub reasons: [Option<ReasonCode>; 13],
    pub breakdown: AffectAppraisalBreakdown,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct AppraisalEngine;

impl AppraisalEngine {
    /// Compatibility entry point using conservative context and a balanced
    /// personality. New integrations should pass forecast context explicitly.
    pub fn evaluate(&self, event: &AffectEvent) -> Result<AppraisalResult, EventValidationError> {
        event.validate()?;
        let context = AppraisalContext::from_event(event);
        Ok(self.evaluate_validated(event, &context, PersonalityTraits::default()))
    }

    pub fn evaluate_with_context(
        &self,
        event: &AffectEvent,
        context: &AppraisalContext,
        personality: PersonalityTraits,
    ) -> Result<AppraisalResult, AppraisalError> {
        event.validate().map_err(AppraisalError::InvalidEvent)?;
        context.validate().map_err(AppraisalError::InvalidContext)?;
        personality
            .validate()
            .map_err(AppraisalError::InvalidPersonality)?;
        Ok(self.evaluate_validated(event, context, personality))
    }

    fn evaluate_validated(
        &self,
        event: &AffectEvent,
        context: &AppraisalContext,
        personality: PersonalityTraits,
    ) -> AppraisalResult {
        let information_gap = context.information_gap;
        let information_value =
            (event.information_gain * event.goal_relevance * context.task_value).clamp(0.0, 1.0);
        let curiosity_parts = CuriosityBreakdown {
            information_gap,
            novelty: event.novelty,
            incongruity: event.prediction_error,
            learnability: context.learnability,
            information_value,
            learning_progress: context.learning_progress,
        };

        let risk = event.threat_estimate * event.potential_impact;
        let severe_threat_penalty = (risk * (0.5 + 0.5 * event.reliability)).clamp(0.0, 1.0);
        let novelty_or_surprise =
            (event.novelty * 0.8 + event.prediction_error * 0.2).clamp(0.0, 1.0);
        let information_gap_readiness = 0.85 + 0.15 * information_gap;
        let curiosity = (novelty_or_surprise
            * information_value
            * context.learnability
            * event.reliability
            * information_gap_readiness
            * personality.curiosity_sensitivity()
            * personality.reactivity_sensitivity()
            * (1.0 - severe_threat_penalty))
            .clamp(0.0, 1.0);

        let boredom_parts = BoredomBreakdown {
            stagnation: ((1.0 - event.progress) * event.repetition).clamp(0.0, 1.0),
            low_novelty: 1.0 - event.novelty,
            low_information: 1.0 - event.information_gain,
            low_progress: 1.0 - context.learning_progress,
            task_disengagement: 1.0 - context.task_value,
        };
        let boredom_signal = (0.45 * boredom_parts.low_novelty
            + 0.30 * boredom_parts.low_information
            + 0.25 * boredom_parts.low_progress)
            * (0.75 + 0.25 * boredom_parts.task_disengagement);
        let boredom = (boredom_parts.stagnation
            * boredom_signal
            * event.goal_relevance
            * event.reliability
            * personality.boredom_sensitivity())
        .clamp(0.0, 1.0);

        // Urgency changes response timing, not whether a hazard exists.
        let alarm_parts = AlarmBreakdown {
            probability: event.threat_estimate,
            severity: event.potential_impact,
            imminence: event.urgency,
            evidence_confidence: event.reliability,
            irreversibility: 1.0 - event.controllability,
            verification_pressure: ((risk
                * (0.4 + 0.6 * event.uncertainty)
                * (1.0 - 0.5 * event.reliability)
                + event.uncertainty * (0.1 + 0.4 * (1.0 - event.reliability))
                + 0.15 * event.uncertainty * event.prediction_error)
                * (0.8 + 0.2 * (1.0 - event.controllability)))
                .clamp(0.0, 1.0),
        };
        let alarm = (risk
            * (0.35 + 0.65 * event.reliability)
            * (0.8 + 0.2 * event.urgency)
            * (0.8 + 0.2 * alarm_parts.irreversibility)
            * personality.alarm_sensitivity()
            * personality.reactivity_sensitivity())
        .clamp(0.0, 1.0);

        let anticipation_parts = AnticipationBreakdown {
            positive: context.expected_outcome_valence.max(0.0) * context.forecast_confidence,
            negative: (-context.expected_outcome_valence).max(0.0) * context.forecast_confidence,
            uncertainty: event.uncertainty * (1.0 - context.forecast_confidence),
            preparation: (context.temporal_proximity
                * context.task_value
                * (context.forecast_confidence.max(event.uncertainty * 0.5)))
            .clamp(0.0, 1.0),
        };
        let anticipation = ((anticipation_parts.positive
            + anticipation_parts.negative
            + anticipation_parts.uncertainty * 0.6
            + anticipation_parts.preparation * 0.35)
            * event.goal_relevance
            * personality.anticipation_sensitivity()
            * personality.reactivity_sensitivity())
        .clamp(0.0, 1.0);

        let frustration_parts = FrustrationBreakdown {
            obstruction: event.obstruction,
            repeated_failure: event.repeated_failure,
            goal_relevance: event.goal_relevance,
            agency: event.controllability,
            blocked_progress: ((1.0 - event.progress) * event.obstruction).clamp(0.0, 1.0),
        };
        let frustration = (event.obstruction
            * (0.4 + 0.6 * event.repeated_failure)
            * event.goal_relevance
            * event.reliability
            * (0.65 + 0.35 * event.controllability)
            * (0.8 + 0.2 * frustration_parts.blocked_progress)
            * personality.frustration_sensitivity())
        .clamp(0.0, 1.0);

        let satisfaction_parts = SatisfactionBreakdown {
            goal_progress: event.progress,
            goal_alignment: context.task_value * event.goal_relevance,
            outcome_confidence: event.outcome_confidence,
            prediction_success: 1.0 - event.prediction_error,
            learning_progress: context.learning_progress,
        };
        let satisfaction = (event.progress
            * satisfaction_parts.goal_alignment
            * event.outcome_confidence
            * event.reliability
            * (0.65 + 0.35 * satisfaction_parts.prediction_success)
            * personality.satisfaction_sensitivity()
            * (0.65
                + 0.20 * satisfaction_parts.prediction_success
                + 0.15 * satisfaction_parts.learning_progress)
            * personality.reactivity_sensitivity())
        .clamp(0.0, 1.0);

        // Emotional channels may coexist. Success can coexist with caution;
        // positive expectation does not erase risk, and risk does not erase
        // curiosity. These interactions change strength, not factual truth.
        let curiosity = (curiosity * (1.0 - alarm * 0.45)).clamp(0.0, 1.0);
        let boredom = (boredom * (1.0 - satisfaction * 0.35)).clamp(0.0, 1.0);
        let frustration =
            (frustration * personality.reactivity_sensitivity() * (1.0 - satisfaction * 0.25))
                .clamp(0.0, 1.0);

        let positive_valence = anticipation_parts.positive * 0.2;
        let negative_valence = anticipation_parts.negative * 0.2;
        let valence = (satisfaction * 0.55 + positive_valence
            - alarm * 0.65
            - frustration * 0.30
            - negative_valence
            - boredom * 0.15)
            .clamp(-1.0, 1.0);
        let arousal = (alarm * 0.9
            + anticipation * 0.45
            + curiosity * 0.35
            + frustration * 0.25
            + boredom * 0.1)
            .clamp(0.0, 1.0);
        let safety = (1.0 - risk).clamp(0.0, 1.0);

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
            (anticipation >= 0.05).then_some(ReasonCode::AnticipationSignal),
            (event.urgency >= 0.5 && anticipation >= 0.05).then_some(ReasonCode::TimePressure),
            (information_gap >= 0.5 && curiosity >= 0.05)
                .then_some(ReasonCode::LearningOpportunity),
            (anticipation_parts.positive >= 0.05).then_some(ReasonCode::PositiveExpectation),
            (anticipation_parts.negative >= 0.05).then_some(ReasonCode::NegativeExpectation),
            (alarm_parts.verification_pressure >= 0.05).then_some(ReasonCode::VerificationPressure),
        ];

        AppraisalResult {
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
            breakdown: AffectAppraisalBreakdown {
                curiosity: curiosity_parts,
                boredom: boredom_parts,
                alarm: alarm_parts,
                frustration: frustration_parts,
                satisfaction: satisfaction_parts,
                anticipation: anticipation_parts,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppraisalError {
    InvalidEvent(EventValidationError),
    InvalidContext(ContextValidationError),
    InvalidPersonality(crate::personality::PersonalityError),
}

impl std::fmt::Display for AppraisalError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidEvent(error) => write!(formatter, "{error}"),
            Self::InvalidContext(error) => write!(formatter, "{error}"),
            Self::InvalidPersonality(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for AppraisalError {}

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
    fn curiosity_rises_for_reliable_novel_learnable_information() {
        let input = event();
        let context = AppraisalContext::from_event(&input);
        let result = AppraisalEngine
            .evaluate_with_context(&input, &context, PersonalityTraits::default())
            .unwrap();
        assert!(result.impulses.curiosity > 0.7);
        assert_eq!(result.impulses.alarm, 0.0);
        assert!(result.breakdown.curiosity.information_gap > 0.9);
    }

    #[test]
    fn prediction_incongruity_adds_curiosity_but_severe_risk_limits_it() {
        let mut input = event();
        input.novelty = 0.1;
        input.prediction_error = 0.9;
        let context = AppraisalContext::from_event(&input);
        let curious = AppraisalEngine
            .evaluate_with_context(&input, &context, PersonalityTraits::default())
            .unwrap()
            .impulses
            .curiosity;

        input.threat_estimate = 1.0;
        input.potential_impact = 1.0;
        let risky_context = AppraisalContext::from_event(&input);
        let risky = AppraisalEngine
            .evaluate_with_context(&input, &risky_context, PersonalityTraits::default())
            .unwrap();
        assert!(curious > risky.impulses.curiosity);
        assert!(risky.impulses.alarm > 0.6);
    }

    #[test]
    fn anticipation_separates_positive_negative_and_uncertain_forecasts() {
        let input = event();
        let positive = AppraisalContext {
            expected_outcome_valence: 0.9,
            forecast_confidence: 1.0,
            temporal_proximity: 1.0,
            ..AppraisalContext::from_event(&input)
        };
        let positive_result = AppraisalEngine
            .evaluate_with_context(&input, &positive, PersonalityTraits::default())
            .unwrap();
        assert!(positive_result.breakdown.anticipation.positive > 0.8);
        assert_eq!(positive_result.breakdown.anticipation.negative, 0.0);

        let negative = AppraisalContext {
            expected_outcome_valence: -0.9,
            ..positive
        };
        let negative_result = AppraisalEngine
            .evaluate_with_context(&input, &negative, PersonalityTraits::default())
            .unwrap();
        assert!(negative_result.breakdown.anticipation.negative > 0.8);
        assert_eq!(negative_result.breakdown.anticipation.positive, 0.0);
    }

    #[test]
    fn low_confidence_forecasts_raise_uncertainty_not_false_certainty() {
        let mut input = event();
        input.uncertainty = 1.0;
        input.reliability = 0.1;
        let context = AppraisalContext {
            forecast_confidence: 0.1,
            temporal_proximity: 1.0,
            ..AppraisalContext::from_event(&input)
        };
        let result = AppraisalEngine
            .evaluate_with_context(&input, &context, PersonalityTraits::default())
            .unwrap();
        assert!(result.breakdown.anticipation.uncertainty > 0.8);
        assert!(result.impulses.anticipation > 0.09);
        assert!(result.breakdown.alarm.verification_pressure > 0.1);
    }

    #[test]
    fn persistence_reduces_boredom_response_and_openness_raises_curiosity() {
        let input = event();
        let mut boring = input.clone();
        boring.novelty = 0.0;
        boring.information_gain = 0.0;
        boring.repetition = 1.0;
        let context = AppraisalContext::from_event(&boring);
        let persistent = PersonalityTraits {
            persistence: 1.0,
            ..PersonalityTraits::default()
        };
        let impatient = PersonalityTraits {
            persistence: 0.0,
            ..PersonalityTraits::default()
        };
        let high_boredom = AppraisalEngine
            .evaluate_with_context(&boring, &context, impatient)
            .unwrap()
            .impulses
            .boredom;
        let low_boredom = AppraisalEngine
            .evaluate_with_context(&boring, &context, persistent)
            .unwrap()
            .impulses
            .boredom;
        assert!(high_boredom > low_boredom);

        let context = AppraisalContext::from_event(&input);
        let open = PersonalityTraits {
            openness: 1.0,
            ..PersonalityTraits::default()
        };
        let closed = PersonalityTraits {
            openness: 0.0,
            ..PersonalityTraits::default()
        };
        let high_curiosity = AppraisalEngine
            .evaluate_with_context(&input, &context, open)
            .unwrap()
            .impulses
            .curiosity;
        let low_curiosity = AppraisalEngine
            .evaluate_with_context(&input, &context, closed)
            .unwrap()
            .impulses
            .curiosity;
        assert!(high_curiosity > low_curiosity);
    }

    #[test]
    fn simultaneous_channels_are_not_forced_into_one_emotion() {
        let mut input = event();
        input.progress = 0.8;
        input.outcome_confidence = 0.9;
        input.threat_estimate = 0.5;
        input.potential_impact = 0.6;
        input.obstruction = 0.5;
        input.repeated_failure = 0.5;
        let context = AppraisalContext {
            expected_outcome_valence: 0.7,
            forecast_confidence: 0.8,
            ..AppraisalContext::from_event(&input)
        };
        let result = AppraisalEngine
            .evaluate_with_context(&input, &context, PersonalityTraits::default())
            .unwrap();
        assert!(result.impulses.alarm > 0.0);
        assert!(result.impulses.satisfaction > 0.0);
        assert!(result.impulses.anticipation > 0.0);
    }

    #[test]
    fn information_gap_is_independent_from_learning_progress() {
        let input = event();
        let context = AppraisalContext {
            information_gap: 0.9,
            learning_progress: 1.0,
            ..AppraisalContext::from_event(&input)
        };
        let result = AppraisalEngine
            .evaluate_with_context(&input, &context, PersonalityTraits::default())
            .unwrap();
        assert_eq!(result.breakdown.curiosity.information_gap, 0.9);
    }

    #[test]
    fn first_obstruction_can_create_frustration_and_repetition_amplifies_it() {
        let mut input = event();
        input.novelty = 0.0;
        input.information_gain = 0.0;
        input.obstruction = 0.8;
        let context = AppraisalContext::from_event(&input);
        let first = AppraisalEngine
            .evaluate_with_context(&input, &context, PersonalityTraits::default())
            .unwrap();

        input.repeated_failure = 1.0;
        let repeated_context = AppraisalContext::from_event(&input);
        let repeated = AppraisalEngine
            .evaluate_with_context(&input, &repeated_context, PersonalityTraits::default())
            .unwrap();

        assert!(first.impulses.frustration > 0.0);
        assert!(repeated.impulses.frustration > first.impulses.frustration);
    }

    #[test]
    fn invalid_context_is_rejected() {
        let input = event();
        let context = AppraisalContext {
            expected_outcome_valence: f32::NAN,
            ..AppraisalContext::from_event(&input)
        };
        assert!(matches!(
            AppraisalEngine.evaluate_with_context(&input, &context, PersonalityTraits::default()),
            Err(AppraisalError::InvalidContext(_))
        ));
    }

    #[test]
    fn invalid_personality_is_rejected() {
        let input = event();
        let context = AppraisalContext::from_event(&input);
        let invalid = PersonalityTraits {
            caution: f32::INFINITY,
            ..PersonalityTraits::default()
        };
        assert!(matches!(
            AppraisalEngine.evaluate_with_context(&input, &context, invalid),
            Err(AppraisalError::InvalidPersonality(_))
        ));
    }
}
