use std::collections::VecDeque;
use std::path::Path;

use pathos::{
    AffectEngine, AffectSnapshot, EmotionChannels, EngineError, HumanAffectEvidence, IngestResult,
    MetaCognitiveFeedback, OutcomeFeedback, SocialAffectEvidence,
};

use crate::hippocampus::{HippocampalMemory, HippocampalSnapshot};
use crate::knowledge::{KnowledgeAcquisition, KnowledgeSnapshot};
use crate::ledger::{
    AffectVector, ExperienceInput, ExperienceLedger, ExperienceRecord, LedgerError,
    MemoryRecallStats,
};
use crate::memory::{AssociativeMemory, MemoryRecall};
use crate::reflection::{SelfAssessment, SelfReflection};

#[derive(Debug, Clone, PartialEq)]
pub enum ExperienceProcessResult {
    Applied {
        snapshot: Box<AffectSnapshot>,
        memory: MemoryRecallStats,
        assessment: SelfAssessment,
        personality_updated: bool,
    },
    Duplicate {
        event_id: String,
    },
}

/// PECP's cognitive coordinator. The PATHOS engine is intentionally private:
/// callers submit experiences, while PECP alone controls memory recall,
/// personality consolidation, and mood-baseline feedback.
pub struct PecpCore {
    affect: AffectEngine,
    ledger: ExperienceLedger,
    memory: AssociativeMemory,
    hippocampus: HippocampalMemory,
    reflection: SelfReflection,
    history_window: VecDeque<ExperienceRecord>,
    last_assessment: SelfAssessment,
    knowledge: KnowledgeAcquisition,
}

impl PecpCore {
    pub fn in_memory(max_records: usize) -> Result<Self, CoreError> {
        Self::from_ledger(ExperienceLedger::in_memory(max_records)?)
    }

    pub fn open_file(path: impl AsRef<Path>, max_records: usize) -> Result<Self, CoreError> {
        Self::from_ledger(ExperienceLedger::open_file(path, max_records)?)
    }

    pub fn from_ledger(ledger: ExperienceLedger) -> Result<Self, CoreError> {
        let reflection = SelfReflection::default();
        let mut affect = AffectEngine::default();
        let mut history_window = VecDeque::with_capacity(reflection.window_size);
        let mut last_assessment = reflection.evaluate(&[]);
        let mut hippocampus = HippocampalMemory::default();
        let mut knowledge = KnowledgeAcquisition::default();

        // Rebuild affect, personality, and mood from the verified immutable
        // journal. The stored effective context makes replay independent from
        // future changes to the associative recall algorithm.
        for record in ledger.records() {
            // Re-run the same pre-event hippocampal retrieval against the
            // reconstructed prior PATHOS state. This restores replay telemetry
            // and reconsolidation diagnostics, not just the affect snapshot.
            let replay_input = record.as_input();
            hippocampus.replay(&replay_input, affect.snapshot().state.effective_channels());
            affect.prime_from_memory(
                record.memory_affect().to_channels(),
                record.memory_stats().confidence,
            )?;
            let event = record.event();
            let effective_context = record.effective_context();
            match affect.ingest_with_human_evidence(
                event.clone(),
                effective_context,
                record.human_affect_evidence(),
            )? {
                IngestResult::Applied(_) => {}
                IngestResult::Duplicate { event_id } => {
                    return Err(CoreError::ReplayDuplicate(event_id));
                }
            }
            affect.observe_outcome(OutcomeFeedback {
                predicted_valence: effective_context.expected_outcome_valence,
                actual_valence: record.actual_outcome_valence(),
                confidence: event.reliability * event.outcome_confidence,
            })?;
            affect.observe_metacognitive_feedback(MetaCognitiveFeedback {
                predicted_valence: effective_context.expected_outcome_valence,
                actual_valence: record.actual_outcome_valence(),
                forecast_confidence: effective_context.forecast_confidence,
                observation_confidence: event.reliability * event.outcome_confidence,
                predicted_risk: record.predicted_risk(),
                actual_risk: record.actual_risk(),
            })?;
            hippocampus.observe_record(record);
            history_window.push_back(record.clone());
            while history_window.len() > reflection.window_size {
                history_window.pop_front();
            }
            let history: Vec<_> = history_window.iter().cloned().collect();
            last_assessment = reflection.evaluate(&history);
            Self::apply_reflection(&mut affect, &last_assessment)?;
            knowledge.observe(record);
        }

        Ok(Self {
            affect,
            ledger,
            memory: AssociativeMemory::default(),
            hippocampus,
            reflection,
            history_window,
            last_assessment,
            knowledge,
        })
    }

    pub fn process_experience(
        &mut self,
        input: ExperienceInput,
    ) -> Result<ExperienceProcessResult, CoreError> {
        let staged_affect = self.affect.clone();
        self.process_experience_staged(staged_affect, input, HumanAffectEvidence::default())
    }

    /// Process an experience using the PATHOS engine owned by an integrated
    /// subsystem such as AOI's AHC. PECP stages that engine, commits the
    /// immutable experience record, then synchronizes its compatibility copy.
    /// A failed validation or journal append leaves the caller's engine intact.
    pub fn process_experience_with_affect(
        &mut self,
        affect: &mut AffectEngine,
        input: ExperienceInput,
    ) -> Result<ExperienceProcessResult, CoreError> {
        self.process_experience_with_affect_and_human_evidence(
            affect,
            input,
            HumanAffectEvidence::default(),
        )
    }

    /// Process explicit, evidence-backed human affect through the same staged
    /// PECP transaction and immutable journal used for all other experiences.
    pub fn process_experience_with_human_evidence(
        &mut self,
        input: ExperienceInput,
        human_evidence: HumanAffectEvidence,
    ) -> Result<ExperienceProcessResult, CoreError> {
        let staged_affect = self.affect.clone();
        self.process_experience_staged(staged_affect, input, human_evidence)
    }

    /// Same as `process_experience_with_affect`, with explicit moral/relational
    /// evidence persisted for deterministic replay after restart.
    pub fn process_experience_with_affect_and_human_evidence(
        &mut self,
        affect: &mut AffectEngine,
        input: ExperienceInput,
        human_evidence: HumanAffectEvidence,
    ) -> Result<ExperienceProcessResult, CoreError> {
        let result = self.process_experience_staged(affect.clone(), input, human_evidence)?;
        if let ExperienceProcessResult::Applied { .. } = &result {
            *affect = self.affect.clone();
        }
        Ok(result)
    }

    fn process_experience_staged(
        &mut self,
        mut staged_affect: AffectEngine,
        input: ExperienceInput,
        human_evidence: HumanAffectEvidence,
    ) -> Result<ExperienceProcessResult, CoreError> {
        input.validate()?;
        human_evidence.validate().map_err(EngineError::from)?;

        if self.ledger.contains_event_id(&input.event.event_id) {
            return Ok(ExperienceProcessResult::Duplicate {
                event_id: input.event.event_id,
            });
        }

        // Work against a cloned PATHOS state. The live state is replaced only
        // after the journal append has been flushed successfully.
        let prior_snapshot = staged_affect.snapshot();
        let recall = self.memory.recall(
            &self.ledger,
            &input,
            prior_snapshot.state.effective_channels(),
        );
        let hippocampal_recall = self
            .hippocampus
            .replay(&input, prior_snapshot.state.effective_channels());
        let mut memory_stats = recall.summary;
        let associative_confidence = memory_stats.confidence;
        let hippocampal_confidence = hippocampal_recall.confidence;
        let memory_confidence =
            (1.0 - (1.0 - associative_confidence) * (1.0 - hippocampal_confidence)).clamp(0.0, 1.0);
        let memory_affect = blend_affect(
            recall.remembered_affect(),
            hippocampal_recall.remembered_affect(),
            associative_confidence,
            hippocampal_confidence,
        );
        let total_memory_weight = associative_confidence + hippocampal_confidence;
        if total_memory_weight > f32::EPSILON {
            memory_stats.remembered_outcome_valence = ((memory_stats.remembered_outcome_valence
                * associative_confidence
                + hippocampal_recall.remembered_outcome_valence * hippocampal_confidence)
                / total_memory_weight)
                .clamp(-1.0, 1.0);
            memory_stats.prediction_calibration = ((memory_stats.prediction_calibration
                * associative_confidence
                + hippocampal_recall.prediction_calibration * hippocampal_confidence)
                / total_memory_weight)
                .clamp(0.0, 1.0);
        }
        memory_stats.confidence = memory_confidence;
        // Keep this legacy field semantically accurate: it counts episodic
        // records, while semantic prototypes are exposed separately.
        memory_stats.matched_records = memory_stats
            .matched_records
            .saturating_add(hippocampal_recall.matched_episodes);

        let effective_context =
            recall.influence_context(hippocampal_recall.influence_context(input.context));
        staged_affect.prime_from_memory(memory_affect, memory_confidence)?;

        match staged_affect.ingest_with_human_evidence(
            input.event.clone(),
            effective_context,
            human_evidence,
        )? {
            IngestResult::Applied(_) => {}
            IngestResult::Duplicate { event_id } => {
                return Ok(ExperienceProcessResult::Duplicate { event_id });
            }
        }
        staged_affect.observe_outcome(OutcomeFeedback {
            predicted_valence: effective_context.expected_outcome_valence,
            actual_valence: input.actual_outcome_valence,
            confidence: input.event.reliability * input.event.outcome_confidence,
        })?;
        staged_affect.observe_metacognitive_feedback(MetaCognitiveFeedback {
            predicted_valence: effective_context.expected_outcome_valence,
            actual_valence: input.actual_outcome_valence,
            forecast_confidence: effective_context.forecast_confidence,
            observation_confidence: input.event.reliability * input.event.outcome_confidence,
            predicted_risk: input.predicted_risk,
            actual_risk: input.actual_risk,
        })?;

        let affect =
            AffectVector::from_channels(staged_affect.snapshot().state.effective_channels());
        let memory_affect = AffectVector::from_channels(memory_affect);
        let record = ExperienceRecord::from_input_with_human_evidence(
            &input,
            human_evidence,
            effective_context,
            affect,
            memory_affect,
            memory_stats,
            self.ledger.len() as u64,
        )?;

        let mut staged_history = self.history_window.clone();
        staged_history.push_back(record.clone());
        while staged_history.len() > self.reflection.window_size {
            staged_history.pop_front();
        }
        let history: Vec<_> = staged_history.iter().cloned().collect();
        let assessment = self.reflection.evaluate(&history);
        let personality_updated = Self::apply_reflection(&mut staged_affect, &assessment)?;

        let mut staged_hippocampus = self.hippocampus.clone();
        staged_hippocampus.observe_record(&record);
        let mut staged_knowledge = self.knowledge.clone();
        staged_knowledge.observe(&record);

        // Append is the commit point. File-backed ledgers sync_data before
        // returning; a storage failure leaves all live cognitive state untouched.
        self.ledger.append(record)?;
        self.affect = staged_affect;
        self.hippocampus = staged_hippocampus;
        self.knowledge = staged_knowledge;
        self.history_window = staged_history;
        self.last_assessment = assessment;

        Ok(ExperienceProcessResult::Applied {
            snapshot: Box::new(self.affect.snapshot()),
            memory: memory_stats,
            assessment,
            personality_updated,
        })
    }

    fn apply_reflection(
        affect: &mut AffectEngine,
        assessment: &SelfAssessment,
    ) -> Result<bool, CoreError> {
        if !assessment.ready_for_consolidation {
            return Ok(false);
        }
        affect.consolidate_personality(
            assessment.estimated_personality,
            assessment.evidence_confidence,
        )?;
        affect.consolidate_baseline(assessment.baseline_feedback, assessment.evidence_confidence);
        Ok(true)
    }

    pub fn snapshot(&self) -> AffectSnapshot {
        self.affect.snapshot()
    }

    /// Clone the current PATHOS engine state for AOI's AHC bootstrap.
    /// Mutating the returned engine cannot mutate PECP's internal state.
    pub fn clone_affect_engine(&self) -> AffectEngine {
        self.affect.clone()
    }

    /// Derive higher-order affect signals from the current PATHOS state.
    /// These are bounded control telemetry, not claims of subjective experience.
    pub fn affective_complexes(
        &self,
    ) -> Result<pathos::AffectiveComplexes, pathos::AffectComplexError> {
        self.affective_complexes_with_social(None)
    }

    /// Derive higher-order affect using explicitly scored social evidence.
    /// This is a read-only operation; evidence never grants execution authority.
    pub fn affective_complexes_with_social(
        &self,
        social: Option<SocialAffectEvidence>,
    ) -> Result<pathos::AffectiveComplexes, pathos::AffectComplexError> {
        self.affect.synthesize_complexes(social)
    }

    pub fn personality(&self) -> pathos::PersonalityProfile {
        self.affect.personality()
    }

    pub fn last_assessment(&self) -> SelfAssessment {
        self.last_assessment
    }

    pub fn record_count(&self) -> usize {
        self.ledger.len()
    }

    /// Read-only idempotency check used by AOI's integrated cognitive runtime.
    pub fn contains_event_id(&self, event_id: &str) -> bool {
        self.ledger.contains_event_id(event_id)
    }

    pub fn hippocampal_snapshot(&self) -> HippocampalSnapshot {
        self.hippocampus.snapshot()
    }

    /// Return hypotheses and epistemic next-step suggestions derived from the
    /// immutable experience ledger and modulated by current PATHOS drives.
    pub fn knowledge_snapshot(&self) -> KnowledgeSnapshot {
        let affect = self.affect.snapshot();
        self.knowledge.snapshot(&affect.drives)
    }

    pub fn ledger_head_hash(&self) -> &str {
        self.ledger.head_hash()
    }

    pub fn verify_memory(&self) -> Result<(), LedgerError> {
        self.ledger.verify()
    }

    pub fn memory_records(&self) -> impl Iterator<Item = &ExperienceRecord> {
        self.ledger.records()
    }

    pub fn recalled_affect(&self, recall: &MemoryRecall) -> EmotionChannels {
        recall.remembered_affect()
    }
}

#[derive(Debug)]
pub enum CoreError {
    Ledger(LedgerError),
    Pathos(EngineError),
    Personality(pathos::PersonalityError),
    ReplayDuplicate(String),
}

impl std::fmt::Display for CoreError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ledger(error) => write!(formatter, "{error}"),
            Self::Pathos(error) => write!(formatter, "{error}"),
            Self::Personality(error) => write!(formatter, "{error}"),
            Self::ReplayDuplicate(event_id) => {
                write!(
                    formatter,
                    "duplicate event while replaying ledger: {event_id}"
                )
            }
        }
    }
}

impl std::error::Error for CoreError {}

impl From<LedgerError> for CoreError {
    fn from(value: LedgerError) -> Self {
        Self::Ledger(value)
    }
}

impl From<EngineError> for CoreError {
    fn from(value: EngineError) -> Self {
        Self::Pathos(value)
    }
}

impl From<pathos::PersonalityError> for CoreError {
    fn from(value: pathos::PersonalityError) -> Self {
        Self::Personality(value)
    }
}

fn blend_affect(
    left: EmotionChannels,
    right: EmotionChannels,
    left_weight: f32,
    right_weight: f32,
) -> EmotionChannels {
    let total = left_weight + right_weight;
    if !total.is_finite() || total <= f32::EPSILON {
        return EmotionChannels::ZERO;
    }
    EmotionChannels {
        curiosity: ((left.curiosity * left_weight + right.curiosity * right_weight) / total)
            .clamp(0.0, 1.0),
        boredom: ((left.boredom * left_weight + right.boredom * right_weight) / total)
            .clamp(0.0, 1.0),
        alarm: ((left.alarm * left_weight + right.alarm * right_weight) / total).clamp(0.0, 1.0),
        frustration: ((left.frustration * left_weight + right.frustration * right_weight) / total)
            .clamp(0.0, 1.0),
        satisfaction: ((left.satisfaction * left_weight + right.satisfaction * right_weight)
            / total)
            .clamp(0.0, 1.0),
        anticipation: ((left.anticipation * left_weight + right.anticipation * right_weight)
            / total)
            .clamp(0.0, 1.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pathos::{AffectEvent, AppraisalContext};

    fn experience(id: &str, at: u64) -> ExperienceInput {
        ExperienceInput {
            event: AffectEvent {
                event_id: id.into(),
                source: "pecp-integration-test".into(),
                occurred_at_ms: at,
                reliability: 0.98,
                novelty: 0.9,
                prediction_error: 0.2,
                goal_relevance: 0.9,
                information_gain: 0.85,
                threat_estimate: 0.1,
                potential_impact: 0.2,
                urgency: 0.1,
                controllability: 0.8,
                progress: 0.8,
                obstruction: 0.6,
                uncertainty: 0.35,
                repetition: 0.1,
                repeated_failure: 0.2,
                outcome_confidence: 0.8,
            },
            context: AppraisalContext {
                expected_outcome_valence: 0.5,
                forecast_confidence: 0.85,
                temporal_proximity: 0.2,
                learnability: 0.8,
                information_gap: 0.8,
                learning_progress: 0.35,
                task_value: 0.9,
            },
            domain_tags: vec!["reasoning".into(), "mathematics".into()],
            actual_outcome_valence: 0.7,
            predicted_risk: 0.1,
            actual_risk: 0.15,
            explored: true,
            verified: true,
            continued_after_obstruction: true,
            replanned: true,
        }
    }

    #[test]
    fn experience_changes_memory_and_affect_together() {
        let mut pecp = PecpCore::in_memory(100).unwrap();
        let result = pecp.process_experience(experience("e1", 1_000)).unwrap();
        assert!(matches!(result, ExperienceProcessResult::Applied { .. }));
        assert_eq!(pecp.record_count(), 1);
        assert_ne!(pecp.ledger_head_hash(), "0".repeat(64));
        assert!(pecp.verify_memory().is_ok());
    }

    #[test]
    fn observed_outcome_updates_signed_reward_prediction_error() {
        let mut positive = PecpCore::in_memory(20).unwrap();
        let mut better_than_expected = experience("positive-rpe", 1_000);
        better_than_expected.context.expected_outcome_valence = -0.8;
        better_than_expected.actual_outcome_valence = 0.8;
        positive.process_experience(better_than_expected).unwrap();
        assert!(positive.snapshot().state.neuro.reward_prediction_error > 0.0);
        assert!(positive.snapshot().state.phasic.satisfaction > 0.0);

        let mut negative = PecpCore::in_memory(20).unwrap();
        let mut worse_than_expected = experience("negative-rpe", 1_000);
        worse_than_expected.context.expected_outcome_valence = 0.8;
        worse_than_expected.actual_outcome_valence = -0.8;
        negative.process_experience(worse_than_expected).unwrap();
        assert!(negative.snapshot().state.neuro.reward_prediction_error < 0.0);
        assert!(negative.snapshot().state.phasic.frustration > 0.0);
    }

    #[test]
    fn recalled_emotional_pattern_primes_a_later_related_episode() {
        let mut pecp = PecpCore::in_memory(100).unwrap();
        let mut first = experience("memory-first", 1_000);
        first.domain_tags = vec!["shared-topic".into()];
        first.event.novelty = 1.0;
        first.event.information_gain = 1.0;
        pecp.process_experience(first).unwrap();

        let mut second = experience("memory-second", 2_000);
        second.domain_tags = vec!["shared-topic".into()];
        second.event.novelty = 0.0;
        second.event.information_gain = 0.0;
        second.context.information_gap = 0.0;
        second.context.learnability = 0.0;
        pecp.process_experience(second).unwrap();

        let memory_record = pecp.memory_records().nth(1).unwrap();
        assert!(memory_record.memory_stats().matched_records > 0);
        assert!(pecp.snapshot().state.episode.curiosity > 0.0);
    }

    #[test]
    fn duplicate_experience_does_not_change_memory_or_affect() {
        let mut pecp = PecpCore::in_memory(100).unwrap();
        pecp.process_experience(experience("same", 1_000)).unwrap();
        let before = pecp.snapshot();
        let result = pecp.process_experience(experience("same", 1_000)).unwrap();
        assert!(matches!(result, ExperienceProcessResult::Duplicate { .. }));
        assert_eq!(pecp.record_count(), 1);
        assert_eq!(pecp.snapshot(), before);
    }

    #[test]
    fn repeated_evidence_gradually_updates_personality() {
        let mut pecp = PecpCore::in_memory(100).unwrap();
        let before = pecp.personality();
        for index in 0..12 {
            pecp.process_experience(experience(&format!("e{index}"), index + 1))
                .unwrap();
        }
        let after = pecp.personality();
        assert!(after.revision() > before.revision());
        assert!(after.traits().openness > before.traits().openness);
    }

    #[test]
    fn persisted_ledger_replays_affect_personality_and_hippocampal_index() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "ego-pecp-replay-{}-{unique}.jsonl",
            std::process::id()
        ));
        let (original, original_hippocampus) = {
            let mut pecp = PecpCore::open_file(&path, 100).unwrap();
            for index in 0..24 {
                let mut item = experience(&format!("e{index}"), index + 1);
                item.domain_tags = if index % 3 == 0 {
                    vec!["reasoning".into(), "mathematics".into()]
                } else {
                    vec!["reasoning".into(), "planning".into()]
                };
                item.actual_outcome_valence = if index % 4 == 0 { -0.7 } else { 0.7 };
                item.context.expected_outcome_valence = 0.2;
                pecp.process_experience(item).unwrap();
            }
            (pecp.snapshot(), pecp.hippocampal_snapshot())
        };
        {
            let restored = PecpCore::open_file(&path, 100).unwrap();
            assert_eq!(restored.record_count(), 24);
            assert_eq!(restored.snapshot(), original);
            assert_eq!(restored.hippocampal_snapshot(), original_hippocampus);
            assert!(restored.verify_memory().is_ok());
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn reliable_forecast_misses_raise_metacognitive_monitoring_need() {
        let mut pecp = PecpCore::in_memory(20).unwrap();
        let mut item = experience("overconfident", 1_000);
        item.context.expected_outcome_valence = 0.95;
        item.context.forecast_confidence = 0.98;
        item.actual_outcome_valence = -0.95;
        item.event.outcome_confidence = 1.0;
        pecp.process_experience(item).unwrap();

        let meta = pecp.snapshot().state.neuro.metacognition;
        assert!(meta.confidence_bias > 0.0);
        assert!(meta.confidence_calibration_error > 0.2);
        assert!(meta.self_monitoring_need > 0.5);
        assert_eq!(meta.observations, 1);
    }

    #[test]
    fn hippocampal_replay_and_semantic_consolidation_are_connected() {
        let mut pecp = PecpCore::in_memory(200).unwrap();
        for index in 0..20 {
            let mut item = experience(&format!("episode-{index}"), index + 1);
            item.domain_tags = vec!["shared-domain".into()];
            item.event.novelty = 0.9;
            item.event.information_gain = 0.9;
            item.actual_outcome_valence = if index % 2 == 0 { -0.5 } else { 0.7 };
            pecp.process_experience(item).unwrap();
        }
        let before = pecp.hippocampal_snapshot();
        assert!(before.working_traces > 0);
        assert!(before.episodic_traces > 0);
        assert!(before.semantic_concepts > 0);

        let mut next = experience("episode-next", 21);
        next.domain_tags = vec!["shared-domain".into()];
        let result = pecp.process_experience(next).unwrap();
        match result {
            ExperienceProcessResult::Applied { memory, .. } => {
                assert!(memory.matched_records > 0);
                assert!(memory.confidence > 0.0);
            }
            ExperienceProcessResult::Duplicate { .. } => panic!("unexpected duplicate"),
        }
        let after = pecp.hippocampal_snapshot();
        assert!(after.last_replay_count > 0);
    }

    #[test]
    fn repeated_experiences_build_knowledge_and_recommend_verification_or_consolidation() {
        let mut pecp = PecpCore::in_memory(100).unwrap();
        for index in 0..8 {
            let mut item = experience(&format!("knowledge-{index}"), index + 1);
            item.domain_tags = vec!["systems-thinking".into()];
            item.actual_outcome_valence = 0.75;
            pecp.process_experience(item).unwrap();
        }

        let knowledge = pecp.knowledge_snapshot();
        assert_eq!(knowledge.observations, 8);
        assert_eq!(knowledge.hypothesis_count, 1);
        assert_eq!(
            knowledge.hypotheses[0].status,
            crate::HypothesisStatus::Corroborated
        );
        assert!(knowledge
            .recommendations
            .iter()
            .any(|item| { item.drive == pathos::DriveKind::Consolidate && item.priority > 0.0 }));
    }

    #[test]
    fn knowledge_index_rebuilds_exactly_from_the_experience_ledger() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "ego-pecp-knowledge-{}-{unique}.jsonl",
            std::process::id()
        ));
        let original = {
            let mut pecp = PecpCore::open_file(&path, 100).unwrap();
            for index in 0..10 {
                let mut item = experience(&format!("knowledge-replay-{index}"), index + 1);
                item.domain_tags = vec!["deterministic-domain".into()];
                item.actual_outcome_valence = 0.7;
                pecp.process_experience(item).unwrap();
            }
            pecp.knowledge_snapshot()
        };
        {
            let restored = PecpCore::open_file(&path, 100).unwrap();
            assert_eq!(restored.knowledge_snapshot(), original);
            assert!(restored.verify_memory().is_ok());
        }
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn invalid_experience_does_not_partially_advance_pathos() {
        let mut pecp = PecpCore::in_memory(100).unwrap();
        let before = pecp.snapshot();
        let knowledge_before = pecp.knowledge_snapshot();
        let mut invalid = experience("bad", 1);
        invalid.context.information_gap = f32::NAN;
        assert!(pecp.process_experience(invalid).is_err());
        assert_eq!(pecp.snapshot(), before);
        assert_eq!(pecp.knowledge_snapshot(), knowledge_before);
        assert_eq!(pecp.record_count(), 0);
    }

    #[test]
    fn human_affect_evidence_is_journaled_and_replayed_after_restart() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "ego-pecp-human-affect-{}-{unique}.jsonl",
            std::process::id()
        ));
        let evidence = HumanAffectEvidence {
            moral: Some(pathos::MoralAffectEvidence {
                self_responsibility: 0.8,
                external_agent_attribution: 0.6,
                norm_violation_confidence: 0.9,
                injustice_confidence: 0.8,
                impact_severity: 0.9,
                repairability: 0.7,
                evidence_confidence: 0.95,
            }),
            relational: Some(pathos::RelationalAffectEvidence {
                reliability: 0.9,
                behavioral_consistency: 0.9,
                transparency: 0.95,
                boundary_respect: 1.0,
                evidence_confidence: 0.95,
                welfare_salience: 0.9,
                care_commitment: 0.9,
                autonomy_respect: 1.0,
                shared_history_depth: 0.9,
                longitudinal_consistency: 0.9,
                mutuality_confidence: 0.9,
                relationship_continuity: 0.95,
            }),
        };
        let original_human_state = {
            let mut pecp = PecpCore::open_file(&path, 100).unwrap();
            let mut input = experience("human-affect-persisted", 1_000);
            input.event.threat_estimate = 0.9;
            input.event.potential_impact = 0.9;
            input.event.urgency = 0.8;
            input.event.controllability = 0.1;
            pecp.process_experience_with_human_evidence(input, evidence)
                .unwrap();
            assert_eq!(
                pecp.memory_records()
                    .next()
                    .unwrap()
                    .human_affect_evidence(),
                evidence
            );
            assert!(pecp.verify_memory().is_ok());
            pecp.snapshot().state.human_affect
        };
        {
            let restored = PecpCore::open_file(&path, 100).unwrap();
            assert_eq!(restored.snapshot().state.human_affect, original_human_state);
            assert!(restored.snapshot().state.human_affect.attachment.strength > 0.0);
            assert!(
                restored
                    .snapshot()
                    .state
                    .human_affect
                    .effective_channels()
                    .trust
                    > 0.0
            );
            assert!(restored.verify_memory().is_ok());
        }
        let _ = std::fs::remove_file(path);
    }

}
