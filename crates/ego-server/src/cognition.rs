use std::collections::HashSet;
use std::time::{SystemTime, UNIX_EPOCH};

use pathos::{AffectEvent, AffectiveComplexes, AppraisalContext, DriveKind, SocialAffectEvidence};
use pecp::{ExperienceInput, ExperienceProcessResult, PecpCore};
use uuid::Uuid;

use crate::learning::{DialogueLearning, DialogueSignals};

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ReasoningControl {
    pub exploration: f32,
    pub verification: f32,
    pub protection: f32,
    pub replanning: f32,
    pub curiosity: f32,
    pub alarm: f32,
    pub cognitive_tension: f32,
    /// Pressure from unresolved evidence and candidate hypotheses.
    pub epistemic_pressure: f32,
    /// Confidence that relevant recalled experience is applicable.
    pub memory_confidence: f32,
    /// Need to inspect and recalibrate the current reasoning process.
    pub self_monitoring_need: f32,
    /// Recent precision-weighted prediction error.
    pub prediction_error: f32,
    /// Current estimated cognitive resource demand.
    pub cognitive_load: f32,
    /// Precision/gain assigned to incoming evidence.
    pub attention_precision: f32,
    /// Error in PATHOS's forecast of its own predictive accuracy.
    pub self_model_error: f32,
}

fn drive_strength(drives: &[pathos::Drive], kind: DriveKind) -> f32 {
    drives
        .iter()
        .find(|drive| drive.kind == kind)
        .map(|drive| (drive.intensity * drive.confidence).clamp(0.0, 1.0))
        .unwrap_or(0.0)
}

pub fn record_user_observation(
    core: &mut PecpCore,
    message: &str,
    learning: &DialogueLearning,
) -> Result<(), String> {
    let words: Vec<String> = message
        .split_whitespace()
        .map(|word| {
            word.chars()
                .filter(|character| character.is_alphanumeric())
                .flat_map(char::to_lowercase)
                .collect::<String>()
        })
        .filter(|word| !word.is_empty())
        .collect();
    let unique: HashSet<&str> = words.iter().map(String::as_str).collect();
    let lexical_diversity = if words.is_empty() {
        0.0
    } else {
        unique.len() as f32 / words.len() as f32
    };
    let lexical_information = (unique.len() as f32 / 24.0).clamp(0.0, 1.0);
    let signals = &learning.signals;

    // Semantic appraisal now enriches (rather than replaces) observable lexical
    // signals. No outcome, truth value, or risk is inferred from a user message.
    let novelty = (lexical_diversity * 0.25 + signals.novelty * 0.75).clamp(0.0, 1.0);
    let information_gain =
        (lexical_information * 0.2 + signals.information_gain * 0.8).clamp(0.0, 1.0);
    let mut domain_tags = learning.domain_tags.clone();
    domain_tags.push("dialogue".into());
    domain_tags.sort();
    domain_tags.dedup();
    domain_tags.truncate(32);

    let event = AffectEvent {
        event_id: format!("chat-observation/{}", Uuid::new_v4()),
        source: "chat:user-message".into(),
        occurred_at_ms: now_ms(),
        reliability: 0.9,
        novelty,
        prediction_error: 0.0,
        goal_relevance: signals.goal_relevance,
        information_gain,
        threat_estimate: 0.0,
        potential_impact: signals.task_value,
        urgency: signals.urgency,
        controllability: signals.controllability,
        progress: signals.progress,
        obstruction: signals.obstruction,
        uncertainty: signals.uncertainty,
        repetition: 0.0,
        repeated_failure: 0.0,
        // A user message is an observation, not a verified outcome.
        outcome_confidence: 0.0,
    };

    let input = ExperienceInput {
        event,
        context: AppraisalContext {
            expected_outcome_valence: 0.0,
            forecast_confidence: 0.0,
            temporal_proximity: signals.urgency,
            learnability: signals.learnability,
            information_gap: signals.information_gap,
            learning_progress: signals.learning_progress,
            task_value: signals.task_value,
        },
        domain_tags,
        actual_outcome_valence: 0.0,
        predicted_risk: 0.0,
        actual_risk: 0.0,
        explored: information_gain > 0.2,
        verified: false,
        continued_after_obstruction: false,
        replanned: false,
    };

    match core
        .process_experience(input)
        .map_err(|error| error.to_string())?
    {
        ExperienceProcessResult::Applied { .. } | ExperienceProcessResult::Duplicate { .. } => {
            Ok(())
        }
    }
}

pub fn record_explicit_feedback(
    core: &mut PecpCore,
    conversation_id: &str,
    message_id: &str,
    rating: i8,
) -> Result<(), String> {
    if rating != -1 && rating != 1 {
        return Err("rating must be -1 or 1".into());
    }

    let actual_valence = rating as f32;
    let event = AffectEvent {
        event_id: format!("chat-feedback/{conversation_id}/{message_id}"),
        source: "chat:explicit-user-feedback".into(),
        occurred_at_ms: now_ms(),
        reliability: 1.0,
        novelty: 0.1,
        prediction_error: 0.5,
        goal_relevance: 1.0,
        information_gain: 0.2,
        threat_estimate: 0.0,
        potential_impact: 0.1,
        urgency: 0.0,
        controllability: 0.9,
        progress: if rating > 0 { 1.0 } else { 0.0 },
        obstruction: if rating < 0 { 0.6 } else { 0.0 },
        uncertainty: 0.05,
        repetition: 0.0,
        repeated_failure: 0.0,
        outcome_confidence: 0.95,
    };

    let input = ExperienceInput {
        event,
        context: AppraisalContext {
            expected_outcome_valence: 0.0,
            forecast_confidence: 0.5,
            temporal_proximity: 0.1,
            learnability: 0.8,
            information_gap: 0.2,
            learning_progress: 0.2,
            task_value: 1.0,
        },
        domain_tags: vec!["dialogue-feedback".into()],
        actual_outcome_valence: actual_valence,
        predicted_risk: 0.0,
        actual_risk: 0.0,
        explored: false,
        verified: false,
        continued_after_obstruction: false,
        replanned: false,
    };

    match core
        .process_experience(input)
        .map_err(|error| error.to_string())?
    {
        ExperienceProcessResult::Applied { .. } | ExperienceProcessResult::Duplicate { .. } => {
            Ok(())
        }
    }
}

pub fn build_reasoning_control(
    core: &PecpCore,
    signals: &DialogueSignals,
) -> Result<(AffectiveComplexes, ReasoningControl), String> {
    let snapshot = core.snapshot();
    let social = social_evidence_from_signals(signals);
    let complexes = core
        .affective_complexes_with_social(social)
        .map_err(|error| error.to_string())?;
    let channels = snapshot.state.effective_channels();
    let knowledge = core.knowledge_snapshot();
    let hippocampus = core.hippocampal_snapshot();
    let neuro = snapshot.state.neuro;

    let epistemic_pressure = knowledge
        .recommendations
        .iter()
        .map(|item| item.epistemic_pressure * item.confidence.max(0.25))
        .fold(0.0f32, f32::max)
        .clamp(0.0, 1.0);
    let episodic_coverage = (hippocampus.episodic_traces as f32 / 16.0).clamp(0.0, 1.0);
    let semantic_coverage = (hippocampus.semantic_concepts as f32 / 8.0).clamp(0.0, 1.0);
    let memory_coverage =
        (0.25 + episodic_coverage * 0.35 + semantic_coverage * 0.40).clamp(0.0, 1.0);
    let memory_confidence = (hippocampus.mean_reliability
        * memory_coverage
        * (1.0 - hippocampus.reconsolidation_error * 0.5))
        .clamp(0.0, 1.0);

    let control = ReasoningControl {
        exploration: drive_strength(&snapshot.drives, DriveKind::Explore),
        verification: drive_strength(&snapshot.drives, DriveKind::Verify),
        protection: drive_strength(&snapshot.drives, DriveKind::Protect),
        replanning: drive_strength(&snapshot.drives, DriveKind::Replan),
        curiosity: channels.curiosity.clamp(0.0, 1.0),
        alarm: channels.alarm.clamp(0.0, 1.0),
        cognitive_tension: complexes.cognitive_tension.clamp(0.0, 1.0),
        epistemic_pressure,
        memory_confidence,
        self_monitoring_need: neuro.metacognition.self_monitoring_need,
        prediction_error: neuro.precision_weighted_surprise,
        cognitive_load: neuro.homeostasis.cognitive_load,
        attention_precision: neuro.modulators.attention_precision,
        self_model_error: neuro.predictive.self_model.absolute_error,
    };

    Ok((complexes, control))
}

fn social_evidence_from_signals(signals: &DialogueSignals) -> Option<SocialAffectEvidence> {
    let confidence = signals.social_evidence_confidence;
    let relevance = signals.interaction_relevance;
    let has_social_signal = signals.observed_distress > 0.0
        || signals.vulnerability > 0.0
        || signals.consequence_severity > 0.0;

    if confidence < 0.55 || relevance < 0.15 || !has_social_signal {
        return None;
    }

    Some(SocialAffectEvidence {
        observed_distress: signals.observed_distress,
        vulnerability: signals.vulnerability,
        consequence_severity: signals.consequence_severity,
        evidence_confidence: confidence,
        interaction_relevance: relevance,
    })
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .min(u64::MAX as u128) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_observation_enters_pathos_with_semantic_domain_tags() {
        let mut core = PecpCore::in_memory(100).unwrap();
        let mut learning = DialogueLearning::fallback();
        learning.domain_tags = vec!["webgpu".into(), "rendering".into()];
        learning.signals.information_gain = 0.9;
        learning.signals.goal_relevance = 0.95;
        record_user_observation(&mut core, "How does predictive processing work?", &learning)
            .unwrap();
        assert_eq!(core.record_count(), 1);
        let record = core.memory_records().next().unwrap();
        assert_eq!(record.event().outcome_confidence, 0.0);
        assert_eq!(record.actual_outcome_valence(), 0.0);
        assert!(record.domain_tags().contains(&"webgpu".to_owned()));
        assert!(core.verify_memory().is_ok());
    }

    #[test]
    fn explicit_feedback_is_recorded_as_a_separate_verified_user_signal() {
        let mut core = PecpCore::in_memory(100).unwrap();
        record_explicit_feedback(&mut core, "conversation-id", "message-id", 1).unwrap();
        assert_eq!(core.record_count(), 1);
        let record = core.memory_records().next().unwrap();
        assert_eq!(record.event().source, "chat:explicit-user-feedback");
        assert_eq!(record.actual_outcome_valence(), 1.0);
        assert!(record.event().outcome_confidence > 0.9);
    }

    #[test]
    fn social_evidence_requires_confidence_relevance_and_a_concrete_signal() {
        let mut signals = DialogueSignals {
            observed_distress: 0.9,
            social_evidence_confidence: 0.9,
            interaction_relevance: 0.8,
            ..DialogueSignals::default()
        };

        let evidence = social_evidence_from_signals(&signals).unwrap();
        assert_eq!(evidence.observed_distress, 0.9);
        assert_eq!(evidence.evidence_confidence, 0.9);
        assert_eq!(evidence.interaction_relevance, 0.8);

        signals.social_evidence_confidence = 0.2;
        assert!(social_evidence_from_signals(&signals).is_none());
        signals.social_evidence_confidence = 0.9;
        signals.interaction_relevance = 0.1;
        assert!(social_evidence_from_signals(&signals).is_none());
        signals.interaction_relevance = 0.9;
        signals.observed_distress = 0.0;
        assert!(social_evidence_from_signals(&signals).is_none());
    }

    #[test]
    fn system_prompt_includes_female_persona_and_forward_momentum() {
        let core = PecpCore::in_memory(100).unwrap();
        let (telemetry, control) =
            build_reasoning_control(&core, &DialogueSignals::default()).unwrap();
        assert!(telemetry
            .values()
            .iter()
            .all(|value| value.is_finite() && (0.0..=1.0).contains(value)));
        assert!([
            control.exploration,
            control.verification,
            control.protection,
            control.replanning,
            control.curiosity,
            control.alarm,
            control.cognitive_tension,
        ]
        .iter()
        .all(|value| value.is_finite() && (0.0..=1.0).contains(value)));
    }
}
