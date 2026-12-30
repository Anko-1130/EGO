use std::collections::{HashSet, VecDeque};

use crate::appraisal::{AffectAppraisalBreakdown, AppraisalEngine, AppraisalError};
use crate::arbitration::{ArbitrationConfig, ArbitrationResult, DriveArbitrator};
use crate::complex::{AffectComplexError, AffectiveComplexes, SocialAffectEvidence};
use crate::context::{AppraisalContext, ContextValidationError};
use crate::drive::{Drive, DriveEvidence, DriveGenerator};
use crate::dynamics::{AffectDynamics, DynamicsConfig, DynamicsError};
use crate::event::{AffectEvent, EventValidationError};
use crate::human_affect::{HumanAffectError, HumanAffectEvidence, HumanAffectInteractions};
use crate::model::{AffectState, EmotionChannels};
use crate::neuro::OutcomeFeedback;
use crate::personality::{PersonalityError, PersonalityProfile, PersonalityTraits};
use crate::MetaCognitiveFeedback;

#[derive(Debug, Clone, Copy)]
pub struct EngineConfig {
    pub dynamics: DynamicsConfig,
    pub seen_event_capacity: usize,
    pub recent_event_capacity: usize,
    pub drive_generator: DriveGenerator,
    pub arbitration: ArbitrationConfig,
    pub personality: PersonalityProfile,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            dynamics: DynamicsConfig::default(),
            seen_event_capacity: 4_096,
            recent_event_capacity: 8,
            drive_generator: DriveGenerator::default(),
            arbitration: ArbitrationConfig::default(),
            personality: PersonalityProfile::ego_seed(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AffectSnapshot {
    pub state: AffectState,
    pub drives: Vec<Drive>,
    /// The stable disposition profile is separate from transient affect.
    pub personality: PersonalityProfile,
    /// Explainable sub-factors from the most recently accepted event.
    pub last_appraisal: Option<AffectAppraisalBreakdown>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum IngestResult {
    Applied(Box<AffectSnapshot>),
    Duplicate { event_id: String },
}

#[derive(Debug)]
pub enum EngineError {
    InvalidEvent(EventValidationError),
    InvalidContext(ContextValidationError),
    InvalidPersonality(PersonalityError),
    InvalidMemoryFeedback(&'static str),
    InvalidOutcomeFeedback(&'static str),
    InvalidMetaCognitiveFeedback(&'static str),
    HumanAffect(HumanAffectError),
    Dynamics(DynamicsError),
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidEvent(error) => write!(formatter, "{error}"),
            Self::InvalidContext(error) => write!(formatter, "{error}"),
            Self::InvalidPersonality(error) => write!(formatter, "{error}"),
            Self::InvalidMemoryFeedback(field) => {
                write!(formatter, "invalid memory feedback field '{field}'")
            }
            Self::InvalidOutcomeFeedback(field) => {
                write!(formatter, "invalid outcome feedback field '{field}'")
            }
            Self::InvalidMetaCognitiveFeedback(field) => {
                write!(formatter, "invalid metacognitive feedback field '{field}'")
            }
            Self::HumanAffect(error) => write!(formatter, "{error}"),
            Self::Dynamics(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for EngineError {}

impl From<EventValidationError> for EngineError {
    fn from(error: EventValidationError) -> Self {
        Self::InvalidEvent(error)
    }
}

impl From<ContextValidationError> for EngineError {
    fn from(error: ContextValidationError) -> Self {
        Self::InvalidContext(error)
    }
}

impl From<PersonalityError> for EngineError {
    fn from(error: PersonalityError) -> Self {
        Self::InvalidPersonality(error)
    }
}

impl From<AppraisalError> for EngineError {
    fn from(error: AppraisalError) -> Self {
        match error {
            AppraisalError::InvalidEvent(error) => Self::InvalidEvent(error),
            AppraisalError::InvalidContext(error) => Self::InvalidContext(error),
            AppraisalError::InvalidPersonality(error) => Self::InvalidPersonality(error),
        }
    }
}

impl From<HumanAffectError> for EngineError {
    fn from(error: HumanAffectError) -> Self {
        Self::HumanAffect(error)
    }
}

impl From<DynamicsError> for EngineError {
    fn from(error: DynamicsError) -> Self {
        Self::Dynamics(error)
    }
}

/// Stateful PATHOS pipeline. The engine is deterministic for a fixed event
/// sequence, configuration, and initial state.
#[derive(Clone)]
pub struct AffectEngine {
    state: AffectState,
    appraisal: AppraisalEngine,
    dynamics: AffectDynamics,
    drive_generator: DriveGenerator,
    arbitrator: DriveArbitrator,
    personality: PersonalityProfile,
    last_appraisal: Option<AffectAppraisalBreakdown>,
    seen_event_ids: HashSet<String>,
    seen_event_order: VecDeque<String>,
    recent_evidence: VecDeque<DriveEvidence>,
    seen_capacity: usize,
    recent_capacity: usize,
}

impl Default for AffectEngine {
    fn default() -> Self {
        Self::new(EngineConfig::default())
    }
}

impl AffectEngine {
    pub fn new(config: EngineConfig) -> Self {
        // Prevent an accidental or untrusted configuration from reserving
        // unbounded memory for event de-duplication and provenance.
        let seen_capacity = config.seen_event_capacity.clamp(1, 65_536);
        let recent_capacity = config.recent_event_capacity.clamp(1, 1_024);
        Self {
            state: AffectState::default(),
            appraisal: AppraisalEngine,
            dynamics: AffectDynamics::new(config.dynamics),
            drive_generator: config.drive_generator,
            arbitrator: DriveArbitrator::new(config.arbitration),
            personality: config.personality,
            last_appraisal: None,
            seen_event_ids: HashSet::with_capacity(seen_capacity),
            seen_event_order: VecDeque::with_capacity(seen_capacity),
            recent_evidence: VecDeque::with_capacity(recent_capacity),
            seen_capacity,
            recent_capacity,
        }
    }

    pub fn state(&self) -> &AffectState {
        &self.state
    }

    pub fn personality(&self) -> PersonalityProfile {
        self.personality
    }

    /// Read the explainable couplings among fear, guilt, anger, love, trust,
    /// and the separate long-term attachment state.
    pub fn human_affect_interactions(&self) -> HumanAffectInteractions {
        self.state.human_affect.interaction_profile()
    }

    /// Derive higher-order affect and evidence-grounded social-care signals.
    /// This is a pure read: it neither changes emotion state nor grants authority.
    pub fn synthesize_complexes(
        &self,
        social: Option<SocialAffectEvidence>,
    ) -> Result<AffectiveComplexes, AffectComplexError> {
        AffectiveComplexes::derive(&self.state, self.personality.traits(), social)
    }

    /// Replace the active disposition with a previously validated profile.
    /// This is an explicit configuration operation, not an emotional reaction.
    pub fn set_personality(&mut self, profile: PersonalityProfile) {
        self.personality = profile;
    }

    /// Consolidate only a PECP-assessed trait estimate. Ordinary events never
    /// change personality; each accepted update is deliberately rate-limited.
    pub fn consolidate_personality(
        &mut self,
        assessed: PersonalityTraits,
        evidence_confidence: f32,
    ) -> Result<(), PersonalityError> {
        self.personality
            .consolidate_from_pecp(assessed, evidence_confidence)
    }

    pub fn snapshot(&self) -> AffectSnapshot {
        let now_ms = self.state.last_updated_at_ms.unwrap_or(0);
        let evidence: Vec<DriveEvidence> = self.recent_evidence.iter().cloned().collect();
        AffectSnapshot {
            state: self.state.clone(),
            drives: self
                .drive_generator
                .generate(&self.state, now_ms, &evidence),
            personality: self.personality,
            last_appraisal: self.last_appraisal,
        }
    }

    /// Resolve the current affect-generated drives into a stable intent set.
    /// The caller supplies monotonic time; this method does not execute actions.
    pub fn arbitrate_drives(&mut self, now_ms: u64) -> ArbitrationResult {
        let evidence: Vec<DriveEvidence> = self.recent_evidence.iter().cloned().collect();
        let drives = self
            .drive_generator
            .generate(&self.state, now_ms, &evidence);
        self.arbitrator.arbitrate(&drives, now_ms)
    }

    pub fn ingest(&mut self, event: AffectEvent) -> Result<IngestResult, EngineError> {
        let context = AppraisalContext::from_event(&event);
        self.ingest_with_context(event, context)
    }

    /// Ingest an observation with explicit forecast and learning context.
    /// Context validation happens before state mutation, so invalid input cannot
    /// partially advance the affect state.
    pub fn ingest_with_context(
        &mut self,
        event: AffectEvent,
        context: AppraisalContext,
    ) -> Result<IngestResult, EngineError> {
        self.ingest_with_human_evidence(event, context, HumanAffectEvidence::default())
    }

    /// Ingest an event with explicit evidence for moral and relational affect.
    /// All inputs are validated before the engine advances or mutates state.
    pub fn ingest_with_human_evidence(
        &mut self,
        event: AffectEvent,
        context: AppraisalContext,
        human_evidence: HumanAffectEvidence,
    ) -> Result<IngestResult, EngineError> {
        event.validate()?;
        context.validate()?;
        human_evidence.validate()?;

        if self.seen_event_ids.contains(&event.event_id) {
            return Ok(IngestResult::Duplicate {
                event_id: event.event_id,
            });
        }

        let raw_appraisal =
            self.appraisal
                .evaluate_with_context(&event, &context, self.personality.traits())?;

        self.dynamics
            .advance_to(&mut self.state, event.occurred_at_ms)?;
        let appraisal = self.state.neuro.modulate_appraisal(raw_appraisal);
        self.dynamics.apply(&mut self.state, appraisal);
        let human_impulses = self
            .state
            .human_affect
            .observe_validated(&event, human_evidence);
        let human_interactions = self.state.human_affect.interaction_profile();
        let mut reason_codes: Vec<_> = appraisal.reasons.into_iter().flatten().collect();
        if human_impulses.fear >= 0.05 {
            reason_codes.push(crate::ReasonCode::FearSignal);
        }
        if human_impulses.guilt >= 0.05 && human_interactions.guilt_repair_pressure >= 0.05 {
            reason_codes.push(crate::ReasonCode::MoralRepair);
        }
        if human_impulses.anger >= 0.05 {
            reason_codes.push(crate::ReasonCode::InjusticeSignal);
        }
        if human_impulses.love >= 0.05 && human_interactions.care_continuity >= 0.05 {
            reason_codes.push(crate::ReasonCode::CareSignal);
        }
        let evidence = DriveEvidence {
            event_id: event.event_id.clone(),
            impulses: appraisal.impulses,
            reason_codes,
        };
        self.state
            .neuro
            .observe_appraisal(&event, &context, &appraisal);
        self.last_appraisal = Some(appraisal.breakdown);

        self.remember_event(event.event_id);
        self.recent_evidence.push_back(evidence);
        while self.recent_evidence.len() > self.recent_capacity {
            self.recent_evidence.pop_front();
        }

        Ok(IngestResult::Applied(Box::new(self.snapshot())))
    }

    /// Feed an observed outcome back into the affective system. PECP calls
    /// this after an outcome is known; a forecast alone is not reward feedback.
    pub fn observe_outcome(&mut self, feedback: OutcomeFeedback) -> Result<f32, EngineError> {
        feedback
            .validate()
            .map_err(EngineError::InvalidOutcomeFeedback)?;
        let prediction_error = self.state.neuro.observe_outcome(feedback);
        if prediction_error > 0.0 {
            self.state.phasic.add_scaled(
                EmotionChannels {
                    satisfaction: prediction_error * 0.22,
                    ..EmotionChannels::ZERO
                },
                1.0,
            );
        } else if prediction_error < 0.0 {
            self.state.phasic.add_scaled(
                EmotionChannels {
                    frustration: -prediction_error * 0.18,
                    ..EmotionChannels::ZERO
                },
                1.0,
            );
        }
        self.state.dimensions.valence =
            (self.state.dimensions.valence + prediction_error * 0.12).clamp(-1.0, 1.0);
        self.state.dimensions.arousal =
            (self.state.dimensions.arousal + prediction_error.abs() * 0.08).clamp(0.0, 1.0);
        Ok(prediction_error)
    }

    /// Update confidence calibration and self-monitoring from PECP-validated
    /// outcome evidence. Invalid feedback is rejected before internal state moves.
    pub fn observe_metacognitive_feedback(
        &mut self,
        feedback: MetaCognitiveFeedback,
    ) -> Result<(), EngineError> {
        feedback
            .validate()
            .map_err(EngineError::InvalidMetaCognitiveFeedback)?;
        self.state
            .neuro
            .observe_metacognition(feedback)
            .map_err(EngineError::InvalidMetaCognitiveFeedback)
    }

    /// Prime the sustained affect episode from a bounded associative-memory
    /// recall. Memory is a weak prior, not a new observation: it may bias the
    /// episode layer but cannot directly create a phasic reaction or baseline.
    pub fn prime_from_memory(
        &mut self,
        recalled: crate::EmotionChannels,
        confidence: f32,
    ) -> Result<(), EngineError> {
        if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
            return Err(EngineError::InvalidMemoryFeedback("confidence"));
        }
        let channels = [
            ("curiosity", recalled.curiosity),
            ("boredom", recalled.boredom),
            ("alarm", recalled.alarm),
            ("frustration", recalled.frustration),
            ("satisfaction", recalled.satisfaction),
            ("anticipation", recalled.anticipation),
        ];
        for (field, value) in channels {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(EngineError::InvalidMemoryFeedback(field));
            }
        }

        // At maximum recall confidence, a memory may move the episode state
        // only 12% toward the remembered affect vector.
        self.state
            .episode
            .approach(recalled, confidence.clamp(0.0, 1.0) * 0.12);
        Ok(())
    }

    /// Advance affect decay without injecting a new event.
    pub fn advance_to(&mut self, now_ms: u64) -> Result<AffectSnapshot, EngineError> {
        self.dynamics.advance_to(&mut self.state, now_ms)?;
        Ok(self.snapshot())
    }

    /// Explicit feedback path for PECP-validated long-term consolidation.
    pub fn consolidate_baseline(
        &mut self,
        evaluated: crate::EmotionChannels,
        evidence_weight: f32,
    ) {
        self.state.consolidate_baseline(evaluated, evidence_weight);
    }

    fn remember_event(&mut self, event_id: String) {
        self.seen_event_ids.insert(event_id.clone());
        self.seen_event_order.push_back(event_id);

        while self.seen_event_order.len() > self.seen_capacity {
            if let Some(expired) = self.seen_event_order.pop_front() {
                self.seen_event_ids.remove(&expired);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drive::DriveKind;

    fn event(id: &str, at: u64) -> AffectEvent {
        AffectEvent {
            event_id: id.into(),
            source: "unit-test".into(),
            occurred_at_ms: at,
            reliability: 1.0,
            novelty: 1.0,
            prediction_error: 0.1,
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
    fn same_event_sequence_produces_same_state() {
        let mut first = AffectEngine::default();
        let mut second = AffectEngine::default();

        first.ingest(event("a", 100)).unwrap();
        first.ingest(event("b", 200)).unwrap();
        second.ingest(event("a", 100)).unwrap();
        second.ingest(event("b", 200)).unwrap();

        assert_eq!(first.snapshot(), second.snapshot());
    }

    #[test]
    fn duplicate_event_does_not_amplify_affect() {
        let mut engine = AffectEngine::default();
        engine.ingest(event("same", 100)).unwrap();
        let before = engine.snapshot();

        let result = engine.ingest(event("same", 100)).unwrap();
        assert_eq!(
            result,
            IngestResult::Duplicate {
                event_id: "same".into()
            }
        );
        assert_eq!(engine.snapshot(), before);
    }

    #[test]
    fn older_event_is_rejected_without_state_corruption() {
        let mut engine = AffectEngine::default();
        engine.ingest(event("new", 200)).unwrap();
        let before = engine.snapshot();

        assert!(engine.ingest(event("old", 100)).is_err());
        assert_eq!(engine.snapshot(), before);
    }

    #[test]
    fn curiosity_event_generates_explore_drive() {
        let mut engine = AffectEngine::default();
        let snapshot = match engine.ingest(event("curious", 100)).unwrap() {
            IngestResult::Applied(snapshot) => snapshot,
            IngestResult::Duplicate { .. } => panic!("unexpected duplicate"),
        };

        assert!(snapshot
            .drives
            .iter()
            .any(|drive| drive.kind == DriveKind::Explore));
    }

    #[test]
    fn drive_provenance_tracks_only_matching_event_contributions() {
        let mut engine = AffectEngine::default();
        engine.ingest(event("curiosity-source", 100)).unwrap();

        let mut progress = event("progress-source", 200);
        progress.novelty = 0.0;
        progress.information_gain = 0.0;
        progress.progress = 1.0;
        progress.outcome_confidence = 1.0;
        engine.ingest(progress).unwrap();

        let snapshot = engine.snapshot();
        let explore = snapshot
            .drives
            .iter()
            .find(|drive| drive.kind == DriveKind::Explore)
            .unwrap();
        let continue_drive = snapshot
            .drives
            .iter()
            .find(|drive| drive.kind == DriveKind::Continue)
            .unwrap();

        assert_eq!(explore.origin_event_ids, vec!["curiosity-source"]);
        assert_eq!(continue_drive.origin_event_ids, vec!["progress-source"]);
        assert!(explore
            .reason_codes
            .contains(&crate::ReasonCode::NovelInformation));
        assert!(continue_drive
            .reason_codes
            .contains(&crate::ReasonCode::GoalProgress));
    }

    #[test]
    fn engine_arbitrates_curiosity_into_exploration() {
        let mut engine = AffectEngine::default();
        engine.ingest(event("curious", 100)).unwrap();

        let result = engine.arbitrate_drives(100);

        assert_eq!(result.primary, Some(DriveKind::Explore));
    }

    #[test]
    fn engine_protection_intent_overrides_exploration() {
        let mut engine = AffectEngine::default();
        engine.ingest(event("curious", 100)).unwrap();

        let mut hazard = event("hazard", 200);
        hazard.novelty = 0.0;
        hazard.information_gain = 0.0;
        hazard.threat_estimate = 1.0;
        hazard.potential_impact = 1.0;
        hazard.urgency = 0.8;
        engine.ingest(hazard).unwrap();

        let result = engine.arbitrate_drives(200);

        assert_eq!(result.primary, Some(DriveKind::Protect));
        assert!(result.selected.iter().any(|selection| {
            selection.kind == DriveKind::Verify && selection.role == crate::ArbitrationRole::Guard
        }));
    }

    #[test]
    fn default_engine_starts_with_ego_seed_personality() {
        let engine = AffectEngine::default();
        assert_eq!(engine.personality(), PersonalityProfile::ego_seed());
    }

    #[test]
    fn personality_is_not_changed_by_ordinary_affect_events() {
        let mut engine = AffectEngine::default();
        let before = engine.personality();
        engine.ingest(event("ordinary", 100)).unwrap();
        assert_eq!(engine.personality(), before);
    }

    #[test]
    fn explicit_pecp_assessment_changes_personality_gradually() {
        let mut engine = AffectEngine::default();
        let assessed = PersonalityTraits {
            openness: 1.0,
            caution: 0.8,
            ..PersonalityTraits::default()
        };
        engine.consolidate_personality(assessed, 1.0).unwrap();
        assert!((engine.personality().traits().openness - 0.8236).abs() < 0.0001);
        assert_eq!(engine.personality().revision(), 1);
    }

    #[test]
    fn associative_memory_only_primes_episode_with_a_bounded_bias() {
        let mut engine = AffectEngine::default();
        let before = engine.snapshot().state.episode.curiosity;
        engine
            .prime_from_memory(
                crate::EmotionChannels {
                    curiosity: 1.0,
                    alarm: 0.5,
                    ..crate::EmotionChannels::ZERO
                },
                1.0,
            )
            .unwrap();
        let after = engine.snapshot().state.episode;
        assert!(after.curiosity > before);
        assert!((after.curiosity - 0.12).abs() < 0.0001);
        assert!((after.alarm - 0.06).abs() < 0.0001);
        assert_eq!(engine.snapshot().state.phasic.curiosity, 0.0);
        assert_eq!(engine.snapshot().state.mood_baseline.curiosity, 0.0);
    }

    #[test]
    fn outcome_feedback_changes_phasic_affect_by_signed_prediction_error() {
        let mut positive = AffectEngine::default();
        let positive_error = positive
            .observe_outcome(OutcomeFeedback {
                predicted_valence: -0.5,
                actual_valence: 0.8,
                confidence: 1.0,
            })
            .unwrap();
        assert!(positive_error > 0.0);
        assert!(positive.state().phasic.satisfaction > 0.0);
        assert!(positive.state().phasic.frustration == 0.0);

        let mut negative = AffectEngine::default();
        let negative_error = negative
            .observe_outcome(OutcomeFeedback {
                predicted_valence: 0.8,
                actual_valence: -0.5,
                confidence: 1.0,
            })
            .unwrap();
        assert!(negative_error < 0.0);
        assert!(negative.state().phasic.frustration > 0.0);
        assert!(negative.state().phasic.satisfaction == 0.0);
    }

    #[test]
    fn invalid_outcome_feedback_does_not_mutate_engine_state() {
        let mut engine = AffectEngine::default();
        let before = engine.snapshot();
        assert!(matches!(
            engine.observe_outcome(OutcomeFeedback {
                predicted_valence: 0.0,
                actual_valence: f32::NAN,
                confidence: 1.0,
            }),
            Err(EngineError::InvalidOutcomeFeedback("actual_valence"))
        ));
        assert_eq!(engine.snapshot(), before);
    }

    #[test]
    fn invalid_memory_feedback_is_rejected_without_mutation() {
        let mut engine = AffectEngine::default();
        let before = engine.snapshot();
        assert!(matches!(
            engine.prime_from_memory(crate::EmotionChannels::ZERO, f32::NAN),
            Err(EngineError::InvalidMemoryFeedback("confidence"))
        ));
        assert_eq!(engine.snapshot(), before);
    }

    #[test]
    fn invalid_context_does_not_mutate_affect_state() {
        let mut engine = AffectEngine::default();
        let before = engine.snapshot();
        let context = AppraisalContext {
            expected_outcome_valence: 1.5,
            ..AppraisalContext::from_event(&event("bad-context", 100))
        };
        assert!(matches!(
            engine.ingest_with_context(event("bad-context", 100), context),
            Err(EngineError::InvalidContext(_))
        ));
        assert_eq!(engine.snapshot(), before);
    }

    #[test]
    fn human_affect_evidence_flows_through_the_engine() {
        let mut engine = AffectEngine::default();
        let mut observed = event("human-affect", 100);
        observed.threat_estimate = 0.9;
        observed.potential_impact = 0.9;
        observed.urgency = 0.7;
        observed.controllability = 0.1;

        let evidence = crate::HumanAffectEvidence {
            moral: Some(crate::MoralAffectEvidence {
                self_responsibility: 0.8,
                external_agent_attribution: 0.6,
                norm_violation_confidence: 0.9,
                injustice_confidence: 0.8,
                impact_severity: 0.9,
                repairability: 0.7,
                evidence_confidence: 0.9,
            }),
            relational: Some(crate::RelationalAffectEvidence {
                reliability: 0.9,
                behavioral_consistency: 0.9,
                transparency: 0.9,
                boundary_respect: 1.0,
                evidence_confidence: 0.9,
                welfare_salience: 0.9,
                care_commitment: 0.9,
                autonomy_respect: 1.0,
                shared_history_depth: 0.9,
                longitudinal_consistency: 0.9,
                mutuality_confidence: 0.9,
                relationship_continuity: 0.9,
            }),
        };
        engine
            .ingest_with_human_evidence(
                observed,
                AppraisalContext::from_event(&event("context", 100)),
                evidence,
            )
            .unwrap();

        let channels = engine.state().human_affect.effective_channels();
        assert!(channels.fear > 0.0);
        assert!(channels.guilt > 0.0);
        assert!(channels.anger > 0.0);
        assert!(channels.love > 0.0);
        assert!(channels.trust > 0.0);
        assert!(engine.human_affect_interactions().caring_attachment > 0.0);

        let snapshot = engine.snapshot();
        for kind in [
            DriveKind::Protect,
            DriveKind::Verify,
            DriveKind::Repair,
            DriveKind::Care,
        ] {
            assert!(
                snapshot.drives.iter().any(|drive| drive.kind == kind),
                "expected {kind:?} drive from validated human affect evidence"
            );
        }
    }

    #[test]
    fn invalid_human_affect_evidence_does_not_mutate_engine_state() {
        let mut engine = AffectEngine::default();
        let before = engine.snapshot();
        let invalid = crate::HumanAffectEvidence {
            moral: None,
            relational: Some(crate::RelationalAffectEvidence {
                reliability: f32::NAN,
                ..crate::RelationalAffectEvidence::default()
            }),
        };
        assert!(matches!(
            engine.ingest_with_human_evidence(
                event("invalid-human-evidence", 100),
                AppraisalContext::from_event(&event("context", 100)),
                invalid,
            ),
            Err(EngineError::HumanAffect(
                HumanAffectError::InvalidEvidence {
                    kind: "relational",
                    field: "reliability",
                }
            ))
        ));
        assert_eq!(engine.snapshot(), before);
    }

    #[test]
    fn event_memory_is_bounded() {
        let config = EngineConfig {
            seen_event_capacity: 2,
            ..EngineConfig::default()
        };
        let mut engine = AffectEngine::new(config);
        engine.ingest(event("1", 1)).unwrap();
        engine.ingest(event("2", 2)).unwrap();
        engine.ingest(event("3", 3)).unwrap();

        // The bounded deduplication window intentionally forgets the oldest ID.
        assert!(matches!(
            engine.ingest(event("1", 4)).unwrap(),
            IngestResult::Applied(_)
        ));
    }
}
