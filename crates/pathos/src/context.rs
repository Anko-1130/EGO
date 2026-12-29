use crate::event::AffectEvent;

/// Additional forecast and task context that cannot be inferred reliably from
/// an observation event alone. Values are explicit inputs, never guessed from
/// an emotion label.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AppraisalContext {
    /// Expected desirability of the forecast outcome in [-1, 1].
    pub expected_outcome_valence: f32,
    /// Confidence in the forecast itself, independent from event reliability.
    pub forecast_confidence: f32,
    /// How close the forecast outcome is (0 = distant, 1 = imminent).
    pub temporal_proximity: f32,
    /// Estimated probability that useful learning can be achieved.
    pub learnability: f32,
    /// Estimated amount of relevant knowledge still missing.
    pub information_gap: f32,
    /// Progress in understanding this subject, not merely task completion.
    pub learning_progress: f32,
    /// Value of the active task to current goals.
    pub task_value: f32,
}

impl AppraisalContext {
    /// Conservative compatibility context for callers that only provide an
    /// AffectEvent. It does not invent a positive or negative future outcome.
    pub fn from_event(event: &AffectEvent) -> Self {
        Self {
            expected_outcome_valence: 0.0,
            forecast_confidence: event.outcome_confidence,
            temporal_proximity: event.urgency,
            learnability: 0.8 + 0.2 * (1.0 - event.uncertainty),
            information_gap: event.information_gain,
            learning_progress: event.progress,
            task_value: event.goal_relevance,
        }
    }

    pub fn validate(&self) -> Result<(), ContextValidationError> {
        if !self.expected_outcome_valence.is_finite()
            || !(-1.0..=1.0).contains(&self.expected_outcome_valence)
        {
            return Err(ContextValidationError {
                field: "expected_outcome_valence",
            });
        }

        let values = [
            ("forecast_confidence", self.forecast_confidence),
            ("temporal_proximity", self.temporal_proximity),
            ("learnability", self.learnability),
            ("information_gap", self.information_gap),
            ("learning_progress", self.learning_progress),
            ("task_value", self.task_value),
        ];
        for (field, value) in values {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(ContextValidationError { field });
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextValidationError {
    pub field: &'static str,
}

impl std::fmt::Display for ContextValidationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "invalid appraisal context field '{}'",
            self.field
        )
    }
}

impl std::error::Error for ContextValidationError {}
