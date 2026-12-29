use crate::appraisal::AppraisalResult;
use crate::cognition::{
    HierarchicalPredictionState, MetaCognitiveFeedback, MetaCognitiveState,
};
use crate::context::AppraisalContext;
use crate::event::AffectEvent;
use crate::model::{finite_unit, lerp};

/// Internal regulatory variables inspired by interoception and allostasis.
/// These are software estimates, not claims about a biological body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HomeostaticState {
    /// Estimated demand on active reasoning and working resources.
    pub cognitive_load: f32,
    /// Unresolved uncertainty relevant to current goals.
    pub uncertainty_pressure: f32,
    /// Need for useful information or a change from low-yield repetition.
    pub exploration_need: f32,
    /// Need to stabilize, verify, or protect the current process.
    pub stability_need: f32,
}

impl Default for HomeostaticState {
    fn default() -> Self {
        Self {
            cognitive_load: 0.10,
            uncertainty_pressure: 0.10,
            exploration_need: 0.10,
            stability_need: 0.10,
        }
    }
}

/// Gain-control signals loosely inspired by neuromodulatory functions.
/// They are not neurotransmitter concentrations or neuron-level simulations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeuromodulatorState {
    /// Dopamine-inspired reward-learning sensitivity.
    pub reward_learning: f32,
    /// Noradrenaline-inspired alerting and response-gain control.
    pub alerting_gain: f32,
    /// Acetylcholine-inspired attention and evidence-precision control.
    pub attention_precision: f32,
}

impl Default for NeuromodulatorState {
    fn default() -> Self {
        Self {
            reward_learning: 0.5,
            alerting_gain: 0.5,
            attention_precision: 0.5,
        }
    }
}

/// Outcome evidence used to calculate a signed reward prediction error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutcomeFeedback {
    /// Forecast value used when appraising the experience, in [-1, 1].
    pub predicted_valence: f32,
    /// Observed outcome value, in [-1, 1].
    pub actual_valence: f32,
    /// Confidence in the outcome observation, in [0, 1].
    pub confidence: f32,
}

impl OutcomeFeedback {
    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.predicted_valence.is_finite() || !(-1.0..=1.0).contains(&self.predicted_valence) {
            return Err("predicted_valence");
        }
        if !self.actual_valence.is_finite() || !(-1.0..=1.0).contains(&self.actual_valence) {
            return Err("actual_valence");
        }
        if !self.confidence.is_finite() || !(0.0..=1.0).contains(&self.confidence) {
            return Err("confidence");
        }
        Ok(())
    }
}

/// Persistent computational state for prediction, regulation, and gain control.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeuroState {
    pub homeostasis: HomeostaticState,
    pub modulators: NeuromodulatorState,
    /// Four-level top-down / bottom-up prediction hierarchy.
    pub predictive: HierarchicalPredictionState,
    /// Confidence calibration and self-monitoring state.
    pub metacognition: MetaCognitiveState,
    /// Smoothed signed confidence-weighted reward prediction error in [-1, 1].
    pub reward_prediction_error: f32,
    /// Precision-weighted surprise from the latest accepted observation.
    pub precision_weighted_surprise: f32,
}

impl Default for NeuroState {
    fn default() -> Self {
        Self {
            homeostasis: HomeostaticState::default(),
            modulators: NeuromodulatorState::default(),
            predictive: HierarchicalPredictionState::default(),
            metacognition: MetaCognitiveState::default(),
            reward_prediction_error: 0.0,
            precision_weighted_surprise: 0.0,
        }
    }
}

impl NeuroState {
    /// Apply prior internal gains before the new event updates those gains.
    /// This prevents an observation from amplifying itself.
    pub(crate) fn modulate_appraisal(&self, mut appraisal: AppraisalResult) -> AppraisalResult {
        let meta = self.metacognition;
        let attention = (0.8
            + 0.4 * finite_unit(self.modulators.attention_precision)
            + 0.08 * finite_unit(meta.metacognitive_confidence))
            .clamp(0.8, 1.28);
        let alerting = (0.8
            + 0.4 * finite_unit(self.modulators.alerting_gain)
            + 0.10 * finite_unit(meta.self_monitoring_need))
            .clamp(0.8, 1.30);
        let reward = 0.8 + 0.4 * finite_unit(self.modulators.reward_learning);

        appraisal.impulses.curiosity = finite_unit(appraisal.impulses.curiosity * attention);
        appraisal.impulses.alarm = finite_unit(
            appraisal.impulses.alarm * alerting
                + 0.06 * finite_unit(meta.self_monitoring_need),
        );
        appraisal.impulses.anticipation = finite_unit(
            appraisal.impulses.anticipation
                + 0.05 * finite_unit(meta.self_monitoring_need),
        );
        appraisal.impulses.frustration =
            finite_unit(appraisal.impulses.frustration * (0.9 + 0.2 * alerting));
        appraisal.impulses.satisfaction = finite_unit(appraisal.impulses.satisfaction * reward);
        appraisal.impulses.anticipation =
            finite_unit(appraisal.impulses.anticipation * (0.9 + 0.1 * alerting + 0.1 * attention));
        appraisal.dimension_targets.arousal =
            finite_unit(appraisal.dimension_targets.arousal * (0.85 + 0.3 * alerting));
        appraisal
    }

    /// Update allostatic estimates and gain control from a validated event.
    pub(crate) fn observe_appraisal(
        &mut self,
        event: &AffectEvent,
        context: &AppraisalContext,
        appraisal: &AppraisalResult,
    ) {
        let hierarchical_surprise = self.predictive.observe(event, context);
        let risk = event.threat_estimate * event.potential_impact;
        let forecast_uncertainty = event.uncertainty * (1.0 - context.forecast_confidence);
        let uncertainty = (0.75 * forecast_uncertainty
            + 0.25 * self.predictive.mean_absolute_error
            + 0.10 * self.metacognition.self_monitoring_need)
            .clamp(0.0, 1.0);
        let surprise = (0.65 * event.prediction_error + 0.35 * hierarchical_surprise)
            * event.reliability;
        let cognitive_load = (0.36 * appraisal.dimension_targets.arousal
            + 0.18 * event.uncertainty
            + 0.18 * appraisal.impulses.frustration
            + 0.18 * appraisal.impulses.alarm
            + 0.10 * self.metacognition.self_monitoring_need)
            .clamp(0.0, 1.0);
        let exploration_need = (context.information_gap
            * (1.0 - context.learning_progress)
            * (0.6 + 0.4 * context.learnability)
            * context.task_value
            + 0.15 * appraisal.impulses.boredom)
            .clamp(0.0, 1.0);
        let stability_need = (0.55 * risk + 0.45 * uncertainty).clamp(0.0, 1.0);
        let attention_target = (0.20 * event.reliability
            + 0.25 * event.novelty
            + 0.20 * context.information_gap
            + 0.15 * context.learnability
            + 0.20 * self.predictive.hierarchy_confidence)
            .clamp(0.0, 1.0);
        let alerting_target = (0.40
            + 0.22 * surprise
            + 0.18 * uncertainty
            + 0.10 * stability_need
            + 0.10 * self.metacognition.self_monitoring_need)
            .clamp(0.0, 1.0);

        self.homeostasis.cognitive_load =
            lerp(self.homeostasis.cognitive_load, cognitive_load, 0.20);
        self.homeostasis.uncertainty_pressure =
            lerp(self.homeostasis.uncertainty_pressure, uncertainty, 0.25);
        self.homeostasis.exploration_need =
            lerp(self.homeostasis.exploration_need, exploration_need, 0.18);
        self.homeostasis.stability_need =
            lerp(self.homeostasis.stability_need, stability_need, 0.22);
        self.modulators.attention_precision =
            lerp(self.modulators.attention_precision, attention_target, 0.20);
        self.modulators.alerting_gain = lerp(self.modulators.alerting_gain, alerting_target, 0.25);
        self.precision_weighted_surprise = finite_unit(surprise);
    }

    /// Apply outcome evidence after the predicted outcome is observed.
    /// The returned value is signed and confidence weighted.
    pub(crate) fn observe_outcome(&mut self, feedback: OutcomeFeedback) -> f32 {
        // No evidence must mean no learning and no state drift.
        if feedback.confidence <= 0.0 {
            return 0.0;
        }
        let prediction_error = ((feedback.actual_valence - feedback.predicted_valence) * 0.5)
            .clamp(-1.0, 1.0)
            * finite_unit(feedback.confidence);
        self.predictive.observe_outcome(
            feedback.predicted_valence,
            feedback.actual_valence,
            feedback.confidence,
        );
        self.reward_prediction_error =
            lerp(self.reward_prediction_error, prediction_error, 0.35).clamp(-1.0, 1.0);
        let learning_target = (0.35 + 0.65 * prediction_error.abs()).clamp(0.0, 1.0);
        self.modulators.reward_learning =
            lerp(self.modulators.reward_learning, learning_target, 0.25);
        self.precision_weighted_surprise =
            finite_unit(self.precision_weighted_surprise.max(prediction_error.abs()));
        prediction_error
    }

    /// Compare forecast confidence with independently observed outcome and
    /// risk calibration. The feedback must be validated by the PECP pipeline.
    pub(crate) fn observe_metacognition(
        &mut self,
        feedback: MetaCognitiveFeedback,
    ) -> Result<(), &'static str> {
        self.metacognition.observe(feedback)
    }

    /// Relax internal regulatory signals during inactivity without snapping
    /// directly to zero. Each family has its own characteristic time scale.
    pub(crate) fn advance(&mut self, elapsed_ms: u64) {
        self.homeostasis.cognitive_load =
            relax(self.homeostasis.cognitive_load, 0.10, elapsed_ms, 45_000);
        self.homeostasis.uncertainty_pressure = relax(
            self.homeostasis.uncertainty_pressure,
            0.10,
            elapsed_ms,
            60_000,
        );
        self.homeostasis.exploration_need =
            relax(self.homeostasis.exploration_need, 0.10, elapsed_ms, 90_000);
        self.homeostasis.stability_need =
            relax(self.homeostasis.stability_need, 0.10, elapsed_ms, 60_000);
        self.modulators.reward_learning =
            relax(self.modulators.reward_learning, 0.5, elapsed_ms, 120_000);
        self.modulators.alerting_gain =
            relax(self.modulators.alerting_gain, 0.5, elapsed_ms, 20_000);
        self.modulators.attention_precision =
            relax(self.modulators.attention_precision, 0.5, elapsed_ms, 30_000);
        self.reward_prediction_error =
            relax_signed(self.reward_prediction_error, 0.0, elapsed_ms, 45_000);
        self.precision_weighted_surprise =
            relax(self.precision_weighted_surprise, 0.0, elapsed_ms, 20_000);
        self.predictive.advance(elapsed_ms);
        self.metacognition.advance(elapsed_ms);
    }
}

fn relax(current: f32, resting: f32, elapsed_ms: u64, tau_ms: u64) -> f32 {
    let decay = (-(elapsed_ms as f64) / tau_ms.max(1) as f64).exp() as f32;
    (resting + (current - resting) * decay).clamp(0.0, 1.0)
}

fn relax_signed(current: f32, resting: f32, elapsed_ms: u64, tau_ms: u64) -> f32 {
    let decay = (-(elapsed_ms as f64) / tau_ms.max(1) as f64).exp() as f32;
    (resting + (current - resting) * decay).clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AffectEvent, AppraisalEngine, PersonalityTraits};

    fn event() -> AffectEvent {
        AffectEvent {
            event_id: "neuro-test".into(),
            source: "unit-test".into(),
            occurred_at_ms: 1,
            reliability: 1.0,
            novelty: 0.9,
            prediction_error: 0.9,
            goal_relevance: 0.9,
            information_gain: 0.8,
            threat_estimate: 0.4,
            potential_impact: 0.5,
            urgency: 0.4,
            controllability: 0.7,
            progress: 0.1,
            obstruction: 0.2,
            uncertainty: 0.8,
            repetition: 0.1,
            repeated_failure: 0.0,
            outcome_confidence: 0.4,
        }
    }

    #[test]
    fn uncertainty_and_surprise_raise_alerting_and_stability_pressure() {
        let event = event();
        let context = AppraisalContext {
            forecast_confidence: 0.2,
            ..AppraisalContext::from_event(&event)
        };
        let appraisal = AppraisalEngine
            .evaluate_with_context(&event, &context, PersonalityTraits::default())
            .unwrap();
        let mut state = NeuroState::default();
        state.observe_appraisal(&event, &context, &appraisal);
        assert!(state.modulators.alerting_gain > 0.5);
        assert!(state.homeostasis.stability_need > 0.1);
        assert!(state.homeostasis.uncertainty_pressure > 0.1);
    }

    #[test]
    fn useful_information_gap_raises_attention_and_exploration_need() {
        let event = event();
        let context = AppraisalContext {
            information_gap: 1.0,
            learning_progress: 0.0,
            learnability: 1.0,
            task_value: 1.0,
            ..AppraisalContext::from_event(&event)
        };
        let appraisal = AppraisalEngine
            .evaluate_with_context(&event, &context, PersonalityTraits::default())
            .unwrap();
        let mut state = NeuroState::default();
        state.observe_appraisal(&event, &context, &appraisal);
        assert!(state.modulators.attention_precision > 0.5);
        assert!(state.homeostasis.exploration_need > 0.1);
    }

    #[test]
    fn positive_and_negative_outcomes_create_opposite_signed_prediction_errors() {
        let mut positive = NeuroState::default();
        let positive_error = positive.observe_outcome(OutcomeFeedback {
            predicted_valence: -0.5,
            actual_valence: 0.8,
            confidence: 1.0,
        });
        let mut negative = NeuroState::default();
        let negative_error = negative.observe_outcome(OutcomeFeedback {
            predicted_valence: 0.8,
            actual_valence: -0.5,
            confidence: 1.0,
        });
        assert!(positive_error > 0.0);
        assert!(negative_error < 0.0);
        assert_eq!(positive.reward_prediction_error.signum(), 1.0);
        assert_eq!(negative.reward_prediction_error.signum(), -1.0);
    }

    #[test]
    fn outcome_confidence_scales_learning_signal() {
        let mut strong = NeuroState::default();
        let mut weak = NeuroState::default();
        let strong_error = strong.observe_outcome(OutcomeFeedback {
            predicted_valence: -0.8,
            actual_valence: 0.8,
            confidence: 1.0,
        });
        let weak_error = weak.observe_outcome(OutcomeFeedback {
            predicted_valence: -0.8,
            actual_valence: 0.8,
            confidence: 0.25,
        });
        assert!(strong_error.abs() > weak_error.abs());
    }

    #[test]
    fn inactivity_relaxes_internal_signals_towards_nonzero_resting_values() {
        let mut state = NeuroState::default();
        state.homeostasis.cognitive_load = 1.0;
        state.homeostasis.uncertainty_pressure = 1.0;
        state.modulators.alerting_gain = 1.0;
        state.reward_prediction_error = -1.0;
        state.advance(60_000);
        assert!(state.homeostasis.cognitive_load < 1.0);
        assert!(state.homeostasis.cognitive_load > 0.10);
        assert!(state.homeostasis.uncertainty_pressure < 1.0);
        assert!(state.modulators.alerting_gain < 1.0);
        assert!(state.reward_prediction_error > -1.0);
    }

    #[test]
    fn all_regulatory_values_remain_finite_and_bounded() {
        let mut state = NeuroState::default();
        let event = event();
        let context = AppraisalContext::from_event(&event);
        let appraisal = AppraisalEngine
            .evaluate_with_context(&event, &context, PersonalityTraits::default())
            .unwrap();
        state.observe_appraisal(&event, &context, &appraisal);
        state.observe_outcome(OutcomeFeedback {
            predicted_valence: -1.0,
            actual_valence: 1.0,
            confidence: 1.0,
        });
        let values = [
            state.homeostasis.cognitive_load,
            state.homeostasis.uncertainty_pressure,
            state.homeostasis.exploration_need,
            state.homeostasis.stability_need,
            state.modulators.reward_learning,
            state.modulators.alerting_gain,
            state.modulators.attention_precision,
            state.reward_prediction_error.abs(),
            state.precision_weighted_surprise,
        ];
        assert!(values
            .iter()
            .all(|value| value.is_finite() && (0.0..=1.0).contains(value)));
    }

    #[test]
    fn zero_confidence_outcome_does_not_change_neuro_state() {
        let mut state = NeuroState::default();
        let before = state;
        let error = state.observe_outcome(OutcomeFeedback {
            predicted_valence: -1.0,
            actual_valence: 1.0,
            confidence: 0.0,
        });
        assert_eq!(error, 0.0);
        assert_eq!(state, before);
    }

    #[test]
    fn invalid_outcome_feedback_is_rejected() {
        let feedback = OutcomeFeedback {
            predicted_valence: f32::NAN,
            actual_valence: 0.0,
            confidence: 1.0,
        };
        assert_eq!(feedback.validate(), Err("predicted_valence"));
    }
}
