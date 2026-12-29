use crate::context::AppraisalContext;
use crate::event::AffectEvent;
use crate::model::{finite_unit, lerp};

/// One predictive-coding level. Values are normalized estimates, not neural
/// activations; precision weights how strongly a prediction error is trusted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PredictionLevel {
    pub prediction: f32,
    pub precision: f32,
    pub absolute_error: f32,
    pub updates: u64,
}

impl Default for PredictionLevel {
    fn default() -> Self {
        Self {
            prediction: 0.5,
            precision: 0.5,
            absolute_error: 0.0,
            updates: 0,
        }
    }
}

impl PredictionLevel {
    fn update(&mut self, observation: f32, prior: f32, confidence: f32) -> f32 {
        let observation = finite_unit(observation);
        let prior = finite_unit(prior);
        let confidence = finite_unit(confidence);
        if confidence <= 0.0 {
            return 0.0;
        }
        let signed_error = observation - prior;
        let absolute_error = signed_error.abs();
        let precision_target = confidence * (1.0 - absolute_error * 0.5);
        self.precision = lerp(self.precision, precision_target, 0.20).clamp(0.0, 1.0);
        let gain = (0.08 + 0.22 * self.precision).clamp(0.05, 0.30);
        self.prediction = lerp(prior, observation, gain).clamp(0.0, 1.0);
        self.absolute_error = absolute_error.clamp(0.0, 1.0);
        self.updates = self.updates.saturating_add(1);
        signed_error
    }
}

/// Four coupled abstraction levels. Higher levels provide top-down priors;
/// lower-level residuals propagate upward as bottom-up prediction errors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HierarchicalPredictionState {
    pub sensory: PredictionLevel,
    pub contextual: PredictionLevel,
    pub task: PredictionLevel,
    pub goal: PredictionLevel,
    /// Calibration of the system's own forecast-confidence estimates.
    pub self_model: PredictionLevel,
    pub last_forecast_confidence: f32,
    pub mean_absolute_error: f32,
    pub hierarchy_confidence: f32,
    pub observations: u64,
}

impl Default for HierarchicalPredictionState {
    fn default() -> Self {
        Self {
            sensory: PredictionLevel::default(),
            contextual: PredictionLevel::default(),
            task: PredictionLevel::default(),
            goal: PredictionLevel::default(),
            self_model: PredictionLevel::default(),
            last_forecast_confidence: 0.5,
            mean_absolute_error: 0.0,
            hierarchy_confidence: 0.5,
            observations: 0,
        }
    }
}

impl HierarchicalPredictionState {
    /// Run one top-down / bottom-up predictive-coding cycle over validated
    /// evidence. Returns the precision-weighted hierarchical surprise.
    pub(crate) fn observe(&mut self, event: &AffectEvent, context: &AppraisalContext) -> f32 {
        let observations = [
            (0.60 * event.reliability + 0.40 * (1.0 - event.uncertainty)).clamp(0.0, 1.0),
            (0.40 * context.forecast_confidence
                + 0.35 * context.learnability
                + 0.25 * (1.0 - event.uncertainty))
                .clamp(0.0, 1.0),
            (0.50 * context.task_value
                + 0.25 * context.learning_progress
                + 0.25 * context.learnability)
                .clamp(0.0, 1.0),
            ((context.expected_outcome_valence + 1.0) * 0.5).clamp(0.0, 1.0),
        ];
        let confidence = (event.reliability * (1.0 - event.uncertainty * 0.5)).clamp(0.0, 1.0);
        if confidence <= 0.0 {
            return 0.0;
        }
        self.last_forecast_confidence = finite_unit(context.forecast_confidence);

        // Top-down priors are formed before any level consumes this event.
        let priors = [
            (0.70 * self.sensory.prediction + 0.30 * self.contextual.prediction).clamp(0.0, 1.0),
            (0.70 * self.contextual.prediction + 0.30 * self.task.prediction).clamp(0.0, 1.0),
            (0.70 * self.task.prediction + 0.30 * self.goal.prediction).clamp(0.0, 1.0),
            self.goal.prediction,
        ];

        // Bottom-up residuals inform progressively more abstract levels.
        let sensory_error = self.sensory.update(observations[0], priors[0], confidence);
        let contextual_error = self.contextual.update(
            observations[1],
            (priors[1] + sensory_error * 0.12).clamp(0.0, 1.0),
            confidence,
        );
        let task_error = self.task.update(
            observations[2],
            (priors[2] + contextual_error * 0.12).clamp(0.0, 1.0),
            confidence,
        );
        let goal_error = self.goal.update(
            observations[3],
            (priors[3] + task_error * 0.12).clamp(0.0, 1.0),
            confidence * finite_unit(context.forecast_confidence),
        );

        let error =
            (sensory_error.abs() + contextual_error.abs() + task_error.abs() + goal_error.abs())
                * 0.25;
        let precision = (self.sensory.precision
            + self.contextual.precision
            + self.task.precision
            + self.goal.precision)
            * 0.25;
        self.mean_absolute_error = lerp(self.mean_absolute_error, error, 0.25);
        self.hierarchy_confidence =
            (precision * (1.0 - self.mean_absolute_error * 0.5)).clamp(0.0, 1.0);
        self.observations = self.observations.saturating_add(1);
        (error * precision).clamp(0.0, 1.0)
    }

    /// The observed outcome closes the highest-level prediction loop.
    pub(crate) fn observe_outcome(
        &mut self,
        predicted_valence: f32,
        actual_valence: f32,
        confidence: f32,
    ) -> f32 {
        let confidence = finite_unit(confidence);
        if confidence <= 0.0 {
            return 0.0;
        }
        let predicted = ((predicted_valence + 1.0) * 0.5).clamp(0.0, 1.0);
        let actual = ((actual_valence + 1.0) * 0.5).clamp(0.0, 1.0);
        let error = self.goal.update(actual, predicted, confidence);
        self.mean_absolute_error =
            lerp(self.mean_absolute_error, error.abs(), 0.20).clamp(0.0, 1.0);
        let actual_accuracy = (1.0 - (predicted - actual).abs()).clamp(0.0, 1.0);
        let self_model_error =
            self.self_model
                .update(actual_accuracy, self.last_forecast_confidence, confidence);
        self.mean_absolute_error = lerp(
            self.mean_absolute_error,
            (error.abs() + self_model_error.abs()) * 0.5,
            0.20,
        )
        .clamp(0.0, 1.0);
        let mean_precision = (self.sensory.precision
            + self.contextual.precision
            + self.task.precision
            + self.goal.precision
            + self.self_model.precision)
            * 0.20;
        self.hierarchy_confidence =
            (mean_precision * (1.0 - self.mean_absolute_error * 0.5)).clamp(0.0, 1.0);
        (error.abs() * finite_unit(confidence)).clamp(0.0, 1.0)
    }

    pub(crate) fn advance(&mut self, elapsed_ms: u64) {
        let decay = (-(elapsed_ms as f64) / 90_000.0).exp() as f32;
        self.mean_absolute_error = (self.mean_absolute_error * decay).clamp(0.0, 1.0);
        self.sensory.absolute_error = (self.sensory.absolute_error * decay).clamp(0.0, 1.0);
        self.contextual.absolute_error = (self.contextual.absolute_error * decay).clamp(0.0, 1.0);
        self.task.absolute_error = (self.task.absolute_error * decay).clamp(0.0, 1.0);
        self.goal.absolute_error = (self.goal.absolute_error * decay).clamp(0.0, 1.0);
        self.self_model.absolute_error = (self.self_model.absolute_error * decay).clamp(0.0, 1.0);
    }
}

/// Outcome evidence used by metacognitive calibration. Confidence is kept
/// separate from outcome accuracy and observation reliability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetaCognitiveFeedback {
    pub predicted_valence: f32,
    pub actual_valence: f32,
    pub forecast_confidence: f32,
    pub observation_confidence: f32,
    pub predicted_risk: f32,
    pub actual_risk: f32,
}

impl MetaCognitiveFeedback {
    pub fn validate(&self) -> Result<(), &'static str> {
        for (name, value) in [
            ("predicted_valence", self.predicted_valence),
            ("actual_valence", self.actual_valence),
        ] {
            if !value.is_finite() || !(-1.0..=1.0).contains(&value) {
                return Err(name);
            }
        }
        for (name, value) in [
            ("forecast_confidence", self.forecast_confidence),
            ("observation_confidence", self.observation_confidence),
            ("predicted_risk", self.predicted_risk),
            ("actual_risk", self.actual_risk),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(name);
            }
        }
        Ok(())
    }
}

/// A bounded self-monitoring model that compares confidence with observed
/// predictive accuracy instead of treating confidence as correctness.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetaCognitiveState {
    pub outcome_accuracy: f32,
    pub risk_calibration: f32,
    pub confidence_calibration_error: f32,
    /// Positive = overconfidence; negative = underconfidence.
    pub confidence_bias: f32,
    pub self_monitoring_need: f32,
    pub metacognitive_confidence: f32,
    pub evidence_quality: f32,
    pub observations: u64,
}

impl Default for MetaCognitiveState {
    fn default() -> Self {
        Self {
            outcome_accuracy: 0.5,
            risk_calibration: 0.5,
            confidence_calibration_error: 0.0,
            confidence_bias: 0.0,
            self_monitoring_need: 0.5,
            metacognitive_confidence: 0.0,
            evidence_quality: 0.0,
            observations: 0,
        }
    }
}

impl MetaCognitiveState {
    pub(crate) fn observe(&mut self, feedback: MetaCognitiveFeedback) -> Result<(), &'static str> {
        feedback.validate()?;
        let evidence = finite_unit(feedback.observation_confidence);
        if evidence <= 0.0 {
            return Ok(());
        }

        let accuracy = (1.0 - (feedback.predicted_valence - feedback.actual_valence).abs() * 0.5)
            .clamp(0.0, 1.0);
        let risk_accuracy =
            (1.0 - (feedback.predicted_risk - feedback.actual_risk).abs()).clamp(0.0, 1.0);
        let confidence_bias = feedback.forecast_confidence - accuracy;
        let calibration_error = confidence_bias.abs();
        let alpha = (0.08 + 0.22 * evidence).clamp(0.08, 0.30);

        self.outcome_accuracy = lerp(self.outcome_accuracy, accuracy, alpha).clamp(0.0, 1.0);
        self.risk_calibration = lerp(self.risk_calibration, risk_accuracy, alpha).clamp(0.0, 1.0);
        self.confidence_calibration_error =
            lerp(self.confidence_calibration_error, calibration_error, alpha).clamp(0.0, 1.0);
        self.confidence_bias = lerp(self.confidence_bias, confidence_bias, alpha).clamp(-1.0, 1.0);
        self.evidence_quality = lerp(self.evidence_quality, evidence, alpha).clamp(0.0, 1.0);

        let monitoring_target =
            (0.50 * calibration_error + 0.30 * (1.0 - accuracy) + 0.20 * (1.0 - risk_accuracy))
                .clamp(0.0, 1.0);
        self.self_monitoring_need =
            lerp(self.self_monitoring_need, monitoring_target, alpha).clamp(0.0, 1.0);

        self.observations = self.observations.saturating_add(1);
        let evidence_depth = 1.0 - (-(self.observations as f32) / 8.0).exp();
        self.metacognitive_confidence =
            (evidence_depth * self.evidence_quality * (1.0 - self.confidence_calibration_error))
                .clamp(0.0, 1.0);
        Ok(())
    }

    pub(crate) fn advance(&mut self, elapsed_ms: u64) {
        let decay = (-(elapsed_ms as f64) / 60_000.0).exp() as f32;
        self.self_monitoring_need = (self.confidence_calibration_error
            + (self.self_monitoring_need - self.confidence_calibration_error) * decay)
            .clamp(0.0, 1.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event() -> AffectEvent {
        AffectEvent {
            event_id: "predictive-test".into(),
            source: "unit-test".into(),
            occurred_at_ms: 1,
            reliability: 0.9,
            novelty: 0.7,
            prediction_error: 0.2,
            goal_relevance: 0.8,
            information_gain: 0.7,
            threat_estimate: 0.1,
            potential_impact: 0.2,
            urgency: 0.1,
            controllability: 0.8,
            progress: 0.4,
            obstruction: 0.1,
            uncertainty: 0.2,
            repetition: 0.0,
            repeated_failure: 0.0,
            outcome_confidence: 0.8,
        }
    }

    fn context() -> AppraisalContext {
        AppraisalContext {
            expected_outcome_valence: 0.6,
            forecast_confidence: 0.8,
            temporal_proximity: 0.2,
            learnability: 0.8,
            information_gap: 0.5,
            learning_progress: 0.4,
            task_value: 0.9,
        }
    }

    #[test]
    fn self_model_learns_forecast_confidence_from_observed_accuracy() {
        let mut state = HierarchicalPredictionState::default();
        let before = state.self_model.prediction;
        let event = event();
        let mut context = context();
        context.forecast_confidence = 0.95;
        state.observe(&event, &context);
        assert_eq!(state.self_model.prediction, before);

        state.observe_outcome(0.9, -0.9, 1.0);
        assert!(state.self_model.prediction > before);
        assert!(state.self_model.prediction < context.forecast_confidence);
        assert!(state.self_model.absolute_error > 0.0);
    }

    #[test]
    fn hierarchical_prediction_updates_all_levels_and_propagates_error() {
        let mut state = HierarchicalPredictionState::default();
        let surprise = state.observe(&event(), &context());
        assert!(surprise.is_finite());
        assert!(surprise > 0.0);
        assert_eq!(state.observations, 1);
        assert_eq!(state.sensory.updates, 1);
        assert_eq!(state.contextual.updates, 1);
        assert_eq!(state.task.updates, 1);
        assert_eq!(state.goal.updates, 1);
        assert!((0.0..=1.0).contains(&state.hierarchy_confidence));
    }

    #[test]
    fn repeated_consistent_observations_reduce_hierarchical_error() {
        let mut state = HierarchicalPredictionState::default();
        for _ in 0..20 {
            state.observe(&event(), &context());
        }
        let first_error = state.mean_absolute_error;
        state.observe(&event(), &context());
        assert!(state.mean_absolute_error <= first_error + 0.01);
    }

    #[test]
    fn zero_confidence_does_not_advance_prediction_levels() {
        let mut state = HierarchicalPredictionState::default();
        let before = state;
        let mut unreliable = event();
        unreliable.reliability = 0.0;
        assert_eq!(state.observe(&unreliable, &context()), 0.0);
        assert_eq!(state, before);

        assert_eq!(state.observe_outcome(0.9, -0.9, 0.0), 0.0);
        assert_eq!(state, before);
    }

    #[test]
    fn metacognition_detects_overconfidence_and_underconfidence() {
        let mut overconfident = MetaCognitiveState::default();
        overconfident
            .observe(MetaCognitiveFeedback {
                predicted_valence: 1.0,
                actual_valence: -1.0,
                forecast_confidence: 0.95,
                observation_confidence: 1.0,
                predicted_risk: 0.0,
                actual_risk: 1.0,
            })
            .unwrap();
        assert!(overconfident.confidence_bias > 0.0);
        assert!(overconfident.self_monitoring_need > 0.5);

        let mut underconfident = MetaCognitiveState::default();
        underconfident
            .observe(MetaCognitiveFeedback {
                predicted_valence: 0.8,
                actual_valence: 0.8,
                forecast_confidence: 0.1,
                observation_confidence: 1.0,
                predicted_risk: 0.1,
                actual_risk: 0.1,
            })
            .unwrap();
        assert!(underconfident.confidence_bias < 0.0);
    }

    #[test]
    fn zero_reliability_does_not_change_metacognitive_state() {
        let mut state = MetaCognitiveState::default();
        let before = state;
        state
            .observe(MetaCognitiveFeedback {
                predicted_valence: -1.0,
                actual_valence: 1.0,
                forecast_confidence: 1.0,
                observation_confidence: 0.0,
                predicted_risk: 1.0,
                actual_risk: 0.0,
            })
            .unwrap();
        assert_eq!(state, before);
    }

    #[test]
    fn invalid_feedback_is_rejected_without_mutating_state() {
        let mut state = MetaCognitiveState::default();
        let before = state;
        assert_eq!(
            state.observe(MetaCognitiveFeedback {
                predicted_valence: f32::NAN,
                actual_valence: 0.0,
                forecast_confidence: 0.5,
                observation_confidence: 1.0,
                predicted_risk: 0.0,
                actual_risk: 0.0,
            }),
            Err("predicted_valence")
        );
        assert_eq!(state, before);
    }
}
