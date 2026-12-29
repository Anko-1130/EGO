use std::error::Error;
use std::fmt::{Display, Formatter};

/// Normalized input to the PATHOS appraisal pipeline.
///
/// All scalar evidence fields must be finite values in [0, 1]. Missing data
/// must be represented by an explicit upstream default, not NaN or infinity.
#[derive(Debug, Clone, PartialEq)]
pub struct AffectEvent {
    pub event_id: String,
    pub source: String,
    pub occurred_at_ms: u64,
    pub reliability: f32,
    pub novelty: f32,
    pub prediction_error: f32,
    pub goal_relevance: f32,
    pub information_gain: f32,
    pub threat_estimate: f32,
    pub potential_impact: f32,
    pub urgency: f32,
    pub controllability: f32,
    pub progress: f32,
    pub obstruction: f32,
    pub uncertainty: f32,
    pub repetition: f32,
    pub repeated_failure: f32,
    pub outcome_confidence: f32,
}

impl AffectEvent {
    pub fn validate(&self) -> Result<(), EventValidationError> {
        if self.event_id.trim().is_empty() {
            return Err(EventValidationError::new("event_id", "must not be empty"));
        }
        if self.event_id.len() > 256 {
            return Err(EventValidationError::new(
                "event_id",
                "must be at most 256 bytes",
            ));
        }
        if self.source.trim().is_empty() {
            return Err(EventValidationError::new("source", "must not be empty"));
        }
        if self.source.len() > 128 {
            return Err(EventValidationError::new(
                "source",
                "must be at most 128 bytes",
            ));
        }

        let values = [
            ("reliability", self.reliability),
            ("novelty", self.novelty),
            ("prediction_error", self.prediction_error),
            ("goal_relevance", self.goal_relevance),
            ("information_gain", self.information_gain),
            ("threat_estimate", self.threat_estimate),
            ("potential_impact", self.potential_impact),
            ("urgency", self.urgency),
            ("controllability", self.controllability),
            ("progress", self.progress),
            ("obstruction", self.obstruction),
            ("uncertainty", self.uncertainty),
            ("repetition", self.repetition),
            ("repeated_failure", self.repeated_failure),
            ("outcome_confidence", self.outcome_confidence),
        ];

        for (field, value) in values {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(EventValidationError::new(
                    field,
                    "must be finite and within [0, 1]",
                ));
            }
        }

        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventValidationError {
    pub field: &'static str,
    pub reason: &'static str,
}

impl EventValidationError {
    fn new(field: &'static str, reason: &'static str) -> Self {
        Self { field, reason }
    }
}

impl Display for EventValidationError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "invalid event field '{}': {}",
            self.field, self.reason
        )
    }
}

impl Error for EventValidationError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_event() -> AffectEvent {
        AffectEvent {
            event_id: "event-1".into(),
            source: "test".into(),
            occurred_at_ms: 10,
            reliability: 1.0,
            novelty: 0.5,
            prediction_error: 0.0,
            goal_relevance: 0.8,
            information_gain: 0.7,
            threat_estimate: 0.0,
            potential_impact: 0.0,
            urgency: 0.0,
            controllability: 0.5,
            progress: 0.0,
            obstruction: 0.0,
            uncertainty: 0.2,
            repetition: 0.0,
            repeated_failure: 0.0,
            outcome_confidence: 0.5,
        }
    }

    #[test]
    fn accepts_valid_event() {
        assert!(valid_event().validate().is_ok());
    }

    #[test]
    fn rejects_nan_and_out_of_range_values() {
        let mut event = valid_event();
        event.novelty = f32::NAN;
        assert_eq!(event.validate().unwrap_err().field, "novelty");

        event.novelty = 1.1;
        assert_eq!(event.validate().unwrap_err().field, "novelty");
    }

    #[test]
    fn rejects_empty_and_oversized_identifiers() {
        let mut event = valid_event();
        event.event_id = "  ".into();
        assert_eq!(event.validate().unwrap_err().field, "event_id");

        event.event_id = "x".repeat(257);
        assert_eq!(event.validate().unwrap_err().field, "event_id");
    }
}
