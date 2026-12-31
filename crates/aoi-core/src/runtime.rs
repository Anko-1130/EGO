//! AOI's integrated cognitive runtime.
//!
//! EAB and AHC produce cognitive state and motivational priorities. PECP is
//! the mandatory experience journal and governance boundary. No module in this
//! crate performs network inference or executes proposed actions.
use std::collections::BTreeSet;
use std::error::Error;
use std::fmt::{Display, Formatter};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use pathos::{AffectEvent, AppraisalContext, DriveKind, HumanAffectEvidence};
use pecp::{
    CoreError, ExecutedOperation, ExecutionExperiencePlan, ExecutionGateway, ExecutionRequest,
    Executor, ExperienceInput, ExperienceProcessResult, GateError, LedgerError, MonotonicClock,
    PecpCore, TrustedPermissionAuthority,
};

use crate::ahc::{AffectiveHeartCore, AffectiveHeartSnapshot, AhcError, CoreValueProfile};
use crate::eab::{
    CalibrationReport, CognitiveObservation, ConceptEvidence, Eab, EabConfig, EabError,
    ObservationSummary, PlanError, PlanTask, RelationEvidence,
};
use crate::lingua::{self, LinguaAnalysis, PartOfSpeech};
use crate::one_shot::{self, OneShotLearningReport};
use crate::theory::{self, CognitiveTheorySnapshot, TheoryError};

static UTTERANCE_SEQUENCE: AtomicU64 = AtomicU64::new(1);

fn retain_relations_with_available_concepts(
    concepts: &[ConceptEvidence],
    relations: &mut Vec<RelationEvidence>,
    is_existing_concept: impl Fn(&str) -> bool,
) {
    let local_concepts: BTreeSet<&str> = concepts
        .iter()
        .map(|concept| concept.name.as_str())
        .collect();
    relations.retain(|relation| {
        (local_concepts.contains(relation.from.as_str()) || is_existing_concept(&relation.from))
            && (local_concepts.contains(relation.to.as_str()) || is_existing_concept(&relation.to))
    });
}

#[derive(Debug, Clone, PartialEq)]
pub struct AoiUtteranceReport {
    pub analysis: LinguaAnalysis,
    pub cycle: AoiCycleResult,
    pub one_shot: OneShotLearningReport,
    pub theory: CognitiveTheorySnapshot,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MotivatedPlanTask {
    pub task: PlanTask,
    pub drive: DriveKind,
}

pub struct AuthorizedCycleResult<T> {
    pub execution: ExecutedOperation<T>,
    /// Execution may have succeeded even if subsequent learning failed.
    pub learning: Result<AoiCycleResult, AoiRuntimeError>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AoiCycleReport {
    pub observation: ObservationSummary,
    pub heart: AffectiveHeartSnapshot,
    pub experience_count: usize,
    pub ledger_head_hash: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum AoiCycleResult {
    Applied(AoiCycleReport),
    Duplicate { event_id: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AoiRuntimeError {
    Eab(EabError),
    Ahc(AhcError),
    Pecp(String),
    ObservationEventMismatch,
    ReservedJournalTag,
    Theory(TheoryError),
}

impl Display for AoiRuntimeError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Eab(error) => write!(formatter, "{error}"),
            Self::Ahc(error) => write!(formatter, "{error}"),
            Self::Pecp(error) => write!(formatter, "PECP error: {error}"),
            Self::ObservationEventMismatch => {
                write!(formatter, "EAB observation id must equal the PECP event id")
            }
            Self::ReservedJournalTag => {
                write!(
                    formatter,
                    "domain tags must not use AOI's reserved cognitive metadata prefixes"
                )
            }
            Self::Theory(error) => write!(formatter, "theory construction error: {error}"),
        }
    }
}

impl Error for AoiRuntimeError {}

impl From<EabError> for AoiRuntimeError {
    fn from(value: EabError) -> Self {
        Self::Eab(value)
    }
}

impl From<AhcError> for AoiRuntimeError {
    fn from(value: AhcError) -> Self {
        Self::Ahc(value)
    }
}

impl From<CoreError> for AoiRuntimeError {
    fn from(value: CoreError) -> Self {
        Self::Pecp(value.to_string())
    }
}

impl From<TheoryError> for AoiRuntimeError {
    fn from(value: TheoryError) -> Self {
        Self::Theory(value)
    }
}

/// The top-level AOI cognitive composition.
///
/// AHC owns the live PATHOS engine. PECP accepts that engine through its
/// transactional experience API and keeps a synchronized compatibility copy
/// for older PECP callers. Thus the AOI path has one authoritative affect state,
/// while the existing PECP API remains source-compatible.
pub struct AoiRuntime {
    eab: Eab,
    ahc: AffectiveHeartCore,
    pecp: PecpCore,
}

impl AoiRuntime {
    pub fn in_memory(max_records: usize) -> Result<Self, AoiRuntimeError> {
        let pecp = PecpCore::in_memory(max_records)?;
        Self::with_configuration(pecp, EabConfig::default(), CoreValueProfile::default())
    }

    pub fn open_file(path: impl AsRef<Path>, max_records: usize) -> Result<Self, AoiRuntimeError> {
        let pecp = PecpCore::open_file(path, max_records)?;
        Self::with_configuration(pecp, EabConfig::default(), CoreValueProfile::default())
    }

    pub fn new(pecp: PecpCore) -> Result<Self, AoiRuntimeError> {
        Self::with_configuration(pecp, EabConfig::default(), CoreValueProfile::default())
    }

    pub fn with_configuration(
        pecp: PecpCore,
        eab_config: EabConfig,
        values: CoreValueProfile,
    ) -> Result<Self, AoiRuntimeError> {
        let eab = Eab::rebuild_from_pecp(&pecp, eab_config)?;
        // PECP replays its verified journal first. AHC starts from that exact
        // state instead of creating a second, divergent affect timeline.
        let ahc = AffectiveHeartCore::new(pecp.clone_affect_engine(), values)?;
        Ok(Self { eab, ahc, pecp })
    }

    /// Submit one structured cognitive observation and its measured experience.
    ///
    /// The EAB capacity and provenance checks run before PECP is touched.
    /// PECP's durable ledger append is the commit point. Only after that
    /// succeeds are EAB's concept graph and AHC's public motivation snapshot
    /// advanced. A duplicate event is idempotent.
    pub fn process_experience(
        &mut self,
        observation: CognitiveObservation,
        experience: ExperienceInput,
    ) -> Result<AoiCycleResult, AoiRuntimeError> {
        self.process_experience_with_human_evidence(
            observation,
            experience,
            HumanAffectEvidence::default(),
        )
    }

    /// Submit explicit, validated moral/relational evidence through PECP's
    /// append-only transaction. Missing evidence remains neutral.
    pub fn process_experience_with_human_evidence(
        &mut self,
        observation: CognitiveObservation,
        mut experience: ExperienceInput,
        human_evidence: HumanAffectEvidence,
    ) -> Result<AoiCycleResult, AoiRuntimeError> {
        if observation.id != experience.event.event_id {
            return Err(AoiRuntimeError::ObservationEventMismatch);
        }
        if self.pecp.contains_event_id(&experience.event.event_id) {
            return Ok(AoiCycleResult::Duplicate {
                event_id: experience.event.event_id,
            });
        }

        let cognitive_tags = self.eab.journal_tags(&observation)?;
        let mut tags = BTreeSet::new();
        for tag in &experience.domain_tags {
            let normalized = tag.trim().to_lowercase();
            if normalized.starts_with("aoi:c:")
                || normalized.starts_with("aoi:r:")
                || normalized.starts_with("aoi:s:")
                || normalized.starts_with("aoi:t:")
                || normalized.starts_with("aoi:p:")
            {
                return Err(AoiRuntimeError::ReservedJournalTag);
            }
            tags.insert(normalized);
        }
        for tag in cognitive_tags {
            tags.insert(tag);
        }
        if tags.len() > 32 {
            return Err(AoiRuntimeError::Eab(EabError::JournalTagCapacity));
        }
        experience.domain_tags = tags.into_iter().collect();

        let verified_prediction = experience.verified.then(|| {
            (
                ((experience.context.expected_outcome_valence + 1.0) * 0.5).clamp(0.0, 1.0),
                ((experience.actual_outcome_valence + 1.0) * 0.5).clamp(0.0, 1.0),
                experience.event.reliability * experience.event.outcome_confidence,
            )
        });

        let result = {
            let Self { ahc, pecp, .. } = self;
            pecp.process_experience_with_affect_and_human_evidence(
                ahc.pathos_engine_mut(),
                experience,
                human_evidence,
            )?
        };

        match result {
            ExperienceProcessResult::Duplicate { event_id } => {
                Ok(AoiCycleResult::Duplicate { event_id })
            }
            ExperienceProcessResult::Applied { .. } => {
                let Self { eab, ahc, pecp } = self;
                ahc.refresh();
                let attention_priority = ahc.learning_attention_priority();
                let observation_summary =
                    eab.observe_validated_with_priority(observation, attention_priority);
                if let Some((predicted, observed, weight)) = verified_prediction {
                    eab.record_verified_prediction(predicted, observed, weight);
                }

                Ok(AoiCycleResult::Applied(AoiCycleReport {
                    observation: observation_summary,
                    heart: ahc.snapshot().clone(),
                    experience_count: pecp.record_count(),
                    ledger_head_hash: pecp.ledger_head_hash().to_owned(),
                }))
            }
        }
    }

    /// Parse a Japanese/English utterance with LINGUA and feed its structured
    /// semantic hypotheses into EAB, while the same event updates PATHOS/AHC.
    /// Parsing confidence is evidence confidence, not a truth assertion.
    pub fn process_utterance(
        &mut self,
        input: &str,
        history: &[String],
        recalled_memories: &[String],
    ) -> Result<AoiUtteranceReport, AoiRuntimeError> {
        self.process_utterance_with_context(
            input,
            history,
            recalled_memories,
            AppraisalContext {
                expected_outcome_valence: 0.0,
                forecast_confidence: 0.0,
                temporal_proximity: 0.0,
                learnability: 0.5,
                information_gap: 0.5,
                learning_progress: 0.0,
                task_value: 0.5,
            },
        )
    }

    pub fn process_utterance_with_context(
        &mut self,
        input: &str,
        history: &[String],
        recalled_memories: &[String],
        appraisal: AppraisalContext,
    ) -> Result<AoiUtteranceReport, AoiRuntimeError> {
        self.process_utterance_with_context_and_human_evidence(
            input,
            history,
            recalled_memories,
            appraisal,
            HumanAffectEvidence::default(),
        )
    }

    pub fn process_utterance_with_context_and_human_evidence(
        &mut self,
        input: &str,
        history: &[String],
        recalled_memories: &[String],
        appraisal: AppraisalContext,
        human_evidence: HumanAffectEvidence,
    ) -> Result<AoiUtteranceReport, AoiRuntimeError> {
        let analysis = lingua::analyze_with_memory(input, history, recalled_memories);
        let occurred_at_ms = now_ms();
        let sequence = UTTERANCE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let event_id = format!("lingua/{occurred_at_ms}/{sequence}");
        let ambiguity_ratio =
            analysis.ambiguities.len() as f32 / analysis.frames.len().max(1) as f32;
        let confidence =
            (analysis.confidence * (1.0 - ambiguity_ratio.min(1.0) * 0.35)).clamp(0.0, 1.0);

        // Encode one exposure into stable semantic anchors and typed,
        // polarity-aware relations. EAB/PECP persist the bounded projection.
        let encoding = one_shot::encode(&analysis, confidence);
        let concepts = encoding.concepts;
        let mut relations = encoding.relations;
        retain_relations_with_available_concepts(&concepts, &mut relations, |name| {
            self.eab.contains_concept(name)
        });
        let one_shot_report = encoding.report;

        let unknown_ratio = if analysis.morphemes.is_empty() {
            0.0
        } else {
            analysis
                .morphemes
                .iter()
                .filter(|item| item.pos == PartOfSpeech::Unknown)
                .count() as f32
                / analysis.morphemes.len() as f32
        };
        let event = AffectEvent {
            event_id: event_id.clone(),
            source: "aoi:lingua-observation".into(),
            occurred_at_ms,
            reliability: confidence,
            novelty: unknown_ratio.clamp(0.0, 1.0),
            prediction_error: ambiguity_ratio.clamp(0.0, 1.0),
            goal_relevance: appraisal.task_value,
            information_gain: (analysis.frames.len() as f32 / 4.0)
                .max(appraisal.information_gap * 0.5)
                .clamp(0.0, 1.0),
            threat_estimate: 0.0,
            potential_impact: appraisal.task_value,
            urgency: appraisal.temporal_proximity,
            controllability: 0.8,
            progress: appraisal.learning_progress,
            obstruction: 0.0,
            uncertainty: (ambiguity_ratio * 0.7 + unknown_ratio * 0.3).clamp(0.0, 1.0),
            repetition: 0.0,
            repeated_failure: 0.0,
            outcome_confidence: 0.0,
        };
        let observation = CognitiveObservation {
            id: event_id,
            source: "lingua".into(),
            occurred_at_ms,
            confidence,
            concepts,
            relations,
        };
        let experience = ExperienceInput {
            event,
            context: AppraisalContext {
                expected_outcome_valence: 0.0,
                forecast_confidence: 0.0,
                temporal_proximity: 0.0,
                learnability: appraisal.learnability.min(confidence.max(0.1)),
                information_gap: appraisal.information_gap.max(unknown_ratio),
                learning_progress: appraisal.learning_progress,
                task_value: appraisal.task_value,
            },
            domain_tags: vec!["lingua".into()],
            actual_outcome_valence: 0.0,
            predicted_risk: 0.0,
            actual_risk: 0.0,
            explored: true,
            verified: false,
            continued_after_obstruction: false,
            replanned: false,
        };
        let cycle =
            self.process_experience_with_human_evidence(observation, experience, human_evidence)?;
        let theory = self.theory_snapshot()?;
        Ok(AoiUtteranceReport {
            analysis,
            cycle,
            one_shot: one_shot_report,
            theory,
        })
    }

    /// Record explicit user feedback as an outcome event through the same
    /// PECP commit path used by language observations and authorized execution.
    pub fn record_feedback(
        &mut self,
        conversation_id: &str,
        message_id: &str,
        rating: i8,
    ) -> Result<AoiCycleResult, AoiRuntimeError> {
        if rating != -1 && rating != 1 {
            return Err(AoiRuntimeError::Pecp("rating must be -1 or 1".into()));
        }
        let event_id = format!("chat-feedback/{conversation_id}/{message_id}");
        let occurred_at_ms = now_ms();
        let actual_valence = rating as f32;
        let event = AffectEvent {
            event_id: event_id.clone(),
            source: "chat:explicit-user-feedback".into(),
            occurred_at_ms,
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
        let experience = ExperienceInput {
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
        let observation = CognitiveObservation {
            id: event_id,
            source: "chat:explicit-user-feedback".into(),
            occurred_at_ms,
            confidence: 0.95,
            concepts: vec![ConceptEvidence {
                name: "user_feedback".into(),
                confidence: 0.95,
            }],
            relations: Vec::new(),
        };
        self.process_experience(observation, experience)
    }

    /// AHC motivational priorities directly bias EAB's ready-task ordering.
    /// Dependencies remain hard constraints and are never overridden.
    pub fn plan_motivated_tasks(
        &self,
        tasks: &[MotivatedPlanTask],
    ) -> Result<Vec<String>, PlanError> {
        let mut adjusted = Vec::with_capacity(tasks.len());
        for item in tasks {
            let motivation = self
                .ahc
                .snapshot()
                .motivations
                .iter()
                .find(|signal| signal.kind == item.drive)
                .map(|signal| signal.value_weighted_priority)
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            let factor = 0.5 + 0.5 * motivation;
            let mut task = item.task.clone();
            task.priority = ((task.priority as f32 * factor).round() as u16).min(255) as u8;
            adjusted.push(task);
        }
        self.eab.plan_tasks(&adjusted)
    }

    /// PECP's ExecutionGateway is the only route to an executor. The gateway
    /// is injected because its authority, clock, and executor are environment-
    /// specific; after authorization, the result is recorded through this
    /// integrated EAB/AHC/PECP runtime. A post-execution learning error is
    /// returned alongside the already-completed execution result.
    pub fn execute_via_pecp<A, E, C>(
        &mut self,
        gateway: &mut ExecutionGateway<A, E, C>,
        request: ExecutionRequest,
        plan: ExecutionExperiencePlan,
    ) -> Result<AuthorizedCycleResult<E::Output>, GateError>
    where
        A: TrustedPermissionAuthority,
        E: Executor,
        C: MonotonicClock,
    {
        plan.validate()
            .map_err(|_| GateError::InvalidRequestEncoding)?;
        // The integrated observation reserves four journal tags (source,
        // timestamp, confidence, and one execution concept).
        if plan.domain_tags.len() > 28
            || plan.domain_tags.iter().any(|tag| {
                let normalized = tag.trim().to_lowercase();
                normalized.starts_with("aoi:c:")
                    || normalized.starts_with("aoi:r:")
                    || normalized.starts_with("aoi:s:")
                    || normalized.starts_with("aoi:t:")
                    || normalized.starts_with("aoi:p:")
            })
        {
            return Err(GateError::InvalidRequestEncoding);
        }
        // The gateway's in-memory replay set protects one process lifetime.
        // Also consult PECP's durable journal so a successfully recorded
        // operation cannot be replayed after AOI restarts with a fresh gateway.
        let journal_event_id = format!("execution/{}", request.operation_id);
        if self.pecp.contains_event_id(&journal_event_id) {
            return Err(GateError::DuplicateOperation);
        }
        let execution = gateway.execute(request)?;
        let feedback = &execution.feedback;
        let mut event = plan.event_template;
        event.event_id = format!("execution/{}", execution.operation_id);
        event.source = "pecp:authorized-executor".into();
        event.occurred_at_ms = execution.completed_at_ms;
        event.reliability = (event.reliability * feedback.outcome_confidence).clamp(0.0, 1.0);
        event.novelty = feedback.novelty;
        event.prediction_error = ((plan.appraisal_context.expected_outcome_valence
            - feedback.actual_outcome_valence)
            .abs()
            * 0.5)
            .clamp(0.0, 1.0);
        event.information_gain = feedback.information_gain;
        event.threat_estimate = plan.predicted_risk;
        event.progress = feedback.progress;
        event.obstruction = feedback.obstruction;
        event.uncertainty = feedback.uncertainty;
        event.repeated_failure = feedback.repeated_failure;
        event.outcome_confidence = feedback.outcome_confidence;
        let experience = ExperienceInput {
            event: event.clone(),
            context: plan.appraisal_context,
            domain_tags: plan.domain_tags,
            actual_outcome_valence: feedback.actual_outcome_valence,
            predicted_risk: plan.predicted_risk,
            actual_risk: feedback.actual_risk,
            explored: plan.explored,
            verified: feedback.verified,
            continued_after_obstruction: feedback.continued_after_obstruction,
            replanned: feedback.replanned,
        };
        let observation = CognitiveObservation {
            id: event.event_id,
            source: "pecp:authorized-executor".into(),
            occurred_at_ms: event.occurred_at_ms,
            confidence: event.reliability,
            concepts: vec![ConceptEvidence {
                name: "authorized_execution".into(),
                confidence: event.reliability,
            }],
            relations: Vec::new(),
        };
        let learning = self.process_experience(observation, experience);
        Ok(AuthorizedCycleResult {
            execution,
            learning,
        })
    }

    pub fn plan_tasks(&self, tasks: &[PlanTask]) -> Result<Vec<String>, PlanError> {
        self.eab.plan_tasks(tasks)
    }

    pub fn eab(&self) -> &Eab {
        &self.eab
    }

    pub fn ahc(&self) -> &AffectiveHeartCore {
        &self.ahc
    }

    /// Read-only PECP view. All new AOI experience writes should go through
    /// the integrated process_experience method so all layers stay synchronized.
    pub fn pecp(&self) -> &PecpCore {
        &self.pecp
    }

    pub fn calibration_report(&self) -> CalibrationReport {
        self.eab.calibration_report()
    }

    /// Reconstruct a bounded theory from the current evidence graph. Derived
    /// statements retain provenance and are candidates, not trusted facts.
    pub fn theory_snapshot(&self) -> Result<CognitiveTheorySnapshot, TheoryError> {
        theory::construct_from_eab(&self.eab.relations(), &self.eab.concepts())
    }

    pub fn verify_memory(&self) -> Result<(), LedgerError> {
        self.pecp.verify_memory()
    }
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
    use crate::eab::{ConceptEvidence, RelationEvidence};
    use pathos::{AffectEvent, AppraisalContext};

    fn experience(id: &str, at: u64) -> ExperienceInput {
        ExperienceInput {
            event: AffectEvent {
                event_id: id.into(),
                source: "aoi-runtime-test".into(),
                occurred_at_ms: at,
                reliability: 0.95,
                novelty: 0.9,
                prediction_error: 0.2,
                goal_relevance: 0.9,
                information_gain: 0.8,
                threat_estimate: 0.05,
                potential_impact: 0.1,
                urgency: 0.05,
                controllability: 0.8,
                progress: 0.5,
                obstruction: 0.0,
                uncertainty: 0.25,
                repetition: 0.0,
                repeated_failure: 0.0,
                outcome_confidence: 0.9,
            },
            context: AppraisalContext {
                expected_outcome_valence: 0.3,
                forecast_confidence: 0.8,
                temporal_proximity: 0.1,
                learnability: 0.8,
                information_gap: 0.7,
                learning_progress: 0.4,
                task_value: 0.9,
            },
            domain_tags: vec!["reasoning".into()],
            actual_outcome_valence: 0.6,
            predicted_risk: 0.1,
            actual_risk: 0.05,
            explored: true,
            verified: true,
            continued_after_obstruction: false,
            replanned: false,
        }
    }

    fn observation(id: &str, at: u64) -> CognitiveObservation {
        CognitiveObservation {
            id: id.into(),
            source: "lingua:structured-output".into(),
            occurred_at_ms: at,
            confidence: 0.9,
            concepts: vec![
                ConceptEvidence {
                    name: "reasoning".into(),
                    confidence: 0.9,
                },
                ConceptEvidence {
                    name: "memory".into(),
                    confidence: 0.85,
                },
            ],
            relations: vec![RelationEvidence {
                from: "memory".into(),
                relation: "supports".into(),
                to: "reasoning".into(),
                confidence: 0.8,
            }],
        }
    }

    #[test]
    fn relation_projection_discards_edges_with_unavailable_concept_endpoints() {
        let concepts = vec![
            ConceptEvidence {
                name: "local_source".into(),
                confidence: 0.9,
            },
            ConceptEvidence {
                name: "local_target".into(),
                confidence: 0.9,
            },
        ];
        let existing = BTreeSet::from(["known_concept".to_owned()]);
        let mut relations = vec![
            RelationEvidence {
                from: "local_source".into(),
                relation: "supports".into(),
                to: "local_target".into(),
                confidence: 0.9,
            },
            RelationEvidence {
                from: "local_source".into(),
                relation: "references".into(),
                to: "known_concept".into(),
                confidence: 0.8,
            },
            RelationEvidence {
                from: "missing_source".into(),
                relation: "supports".into(),
                to: "local_target".into(),
                confidence: 0.8,
            },
            RelationEvidence {
                from: "local_source".into(),
                relation: "supports".into(),
                to: "missing_target".into(),
                confidence: 0.8,
            },
        ];

        retain_relations_with_available_concepts(&concepts, &mut relations, |name| {
            existing.contains(name)
        });

        assert_eq!(relations.len(), 2);
        assert!(relations.iter().all(|relation| {
            (["local_source", "local_target", "known_concept"].contains(&relation.from.as_str()))
                && (["local_source", "local_target", "known_concept"]
                    .contains(&relation.to.as_str()))
        }));
    }

    #[test]
    fn integrated_cycle_commits_pepc_before_eab_and_ahc_state() {
        let mut runtime = AoiRuntime::in_memory(100).unwrap();
        let result = runtime
            .process_experience(observation("cycle-1", 1_000), experience("cycle-1", 1_000))
            .unwrap();

        let AoiCycleResult::Applied(report) = result else {
            panic!("first observation should be applied");
        };
        assert_eq!(report.experience_count, 1);
        assert_eq!(report.observation.concepts_added_or_updated, 2);
        assert_eq!(runtime.eab().concept_count(), 2);
        assert_eq!(runtime.eab().relation_count(), 1);
        assert_eq!(runtime.ahc().pathos_snapshot(), runtime.pecp().snapshot());
        assert!(runtime.verify_memory().is_ok());
    }

    #[test]
    fn duplicate_experience_is_idempotent_across_all_three_layers() {
        let mut runtime = AoiRuntime::in_memory(100).unwrap();
        runtime
            .process_experience(
                observation("cycle-duplicate", 1_000),
                experience("cycle-duplicate", 1_000),
            )
            .unwrap();
        let before = (
            runtime.eab().concept_count(),
            runtime.eab().relation_count(),
            runtime.pecp().record_count(),
            runtime.ahc().pathos_snapshot(),
        );

        let result = runtime
            .process_experience(
                observation("cycle-duplicate", 1_000),
                experience("cycle-duplicate", 1_000),
            )
            .unwrap();
        assert!(matches!(result, AoiCycleResult::Duplicate { .. }));
        assert_eq!(
            before,
            (
                runtime.eab().concept_count(),
                runtime.eab().relation_count(),
                runtime.pecp().record_count(),
                runtime.ahc().pathos_snapshot(),
            )
        );
    }

    #[test]
    fn cognitive_metadata_rehydrates_from_the_pecp_journal() {
        let path = std::env::temp_dir().join(format!(
            "aoi-eab-ahc-rehydrate-{}-{}.jsonl",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        {
            let mut runtime = AoiRuntime::open_file(&path, 100).unwrap();
            runtime
                .process_experience(
                    observation("persisted-cycle", 1_000),
                    experience("persisted-cycle", 1_000),
                )
                .unwrap();
        }
        {
            let runtime = AoiRuntime::open_file(&path, 100).unwrap();
            assert_eq!(runtime.eab().concept_count(), 2);
            assert_eq!(runtime.eab().relation_count(), 1);
            let restored = runtime.eab().working_memory();
            assert_eq!(restored.len(), 1);
            assert_eq!(restored[0].source, "lingua:structured-output");
            assert_eq!(restored[0].confidence, 0.9);
            assert_eq!(restored[0].concepts[0].confidence, 0.85);
            assert_eq!(restored[0].concepts[1].confidence, 0.9);
            assert_eq!(restored[0].relations[0].confidence, 0.8);
            assert_eq!(runtime.ahc().pathos_snapshot(), runtime.pecp().snapshot());
            assert!(runtime.calibration_report().sample_count > 0);
        }
        let _ = std::fs::remove_file(&path);
    }
    #[test]
    fn lingua_utterance_updates_eab_and_pathos_through_one_pecp_commit() {
        let mut runtime = AoiRuntime::in_memory(100).unwrap();
        let before = runtime.ahc().pathos_snapshot();
        let report = runtime
            .process_utterance("AOIは外部APIを使わない。", &[], &[])
            .unwrap();

        assert!(!report.analysis.morphemes.is_empty());
        assert!(!report.analysis.frames.is_empty());
        assert!(matches!(report.cycle, AoiCycleResult::Applied(_)));
        assert!(report.one_shot.single_exposure_retained);
        assert!(report.one_shot.independent_verification_required);
        assert!(report.one_shot.concepts_encoded > 0);
        assert!(runtime.eab().concept_count() > 0);
        assert_eq!(runtime.pecp().record_count(), 1);
        assert_ne!(runtime.ahc().pathos_snapshot(), before);
        assert!(runtime.verify_memory().is_ok());
    }

    #[test]
    fn one_exposure_taxonomy_is_remembered_and_combined_into_a_new_derivation() {
        let path = std::env::temp_dir().join(format!(
            "aoi-one-shot-learning-{}-{}.jsonl",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        {
            let mut runtime = AoiRuntime::open_file(&path, 512).unwrap();
            let first = runtime
                .process_utterance("A neural parser is a type of language component.", &[], &[])
                .unwrap();
            assert!(first.one_shot.single_exposure_retained);
            assert!(runtime.eab().relations().iter().any(|relation| {
                relation.relation == "is_a"
                    && relation.from == "neural parser"
                    && relation.to == "language component"
            }));
            assert!(runtime.verify_memory().is_ok());
            // Push the first exposure beyond the 128-item working-memory window.
            // The wider semantic replay index must still reconstruct it.
            let timestamp_base = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_millis() as u64;
            for index in 0..130 {
                let event_id = format!("filler-{index}");
                let timestamp = timestamp_base.saturating_add(index as u64);
                runtime
                    .process_experience(
                        observation(&event_id, timestamp),
                        experience(&event_id, timestamp),
                    )
                    .unwrap();
            }
        }

        {
            let mut runtime = AoiRuntime::open_file(&path, 512).unwrap();
            assert!(runtime.eab().relations().iter().any(|relation| {
                relation.relation == "is_a"
                    && relation.from == "neural parser"
                    && relation.to == "language component"
            }));
            let second = runtime
                .process_utterance(
                    "A language component is a type of software entity.",
                    &[],
                    &[],
                )
                .unwrap();
            assert!(second.theory.inference.premises.iter().any(|premise| {
                premise.atom
                    == crate::theory::Atom::positive(
                        "is_a",
                        vec![
                            crate::theory::Term::Constant("neural parser".into()),
                            crate::theory::Term::Constant("language component".into()),
                        ],
                    )
            }));
            assert!(second.theory.inference.derived_facts.iter().any(|item| {
                item.fact.atom
                    == crate::theory::Atom::positive(
                        "is_a",
                        vec![
                            crate::theory::Term::Constant("neural parser".into()),
                            crate::theory::Term::Constant("software entity".into()),
                        ],
                    )
            }));
            assert!(runtime.verify_memory().is_ok());
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn one_exposure_commits_three_semantic_frames_within_pecp_tag_limit() {
        let mut runtime = AoiRuntime::in_memory(100).unwrap();
        let report = runtime
            .process_utterance(
                "A parser is a type of language component. A parser learns grammar. A parser creates syntax trees.",
                &[],
                &[],
            )
            .unwrap();

        assert_eq!(report.one_shot.retained_frames, 3);
        assert!(report.one_shot.concepts_encoded <= 15);
        assert!(report.one_shot.relations_encoded <= 13);
        assert!(report.one_shot.concepts_encoded + report.one_shot.relations_encoded <= 28);
        assert_eq!(runtime.pecp().record_count(), 1);
        assert!(
            runtime
                .pecp()
                .memory_records()
                .last()
                .unwrap()
                .domain_tags()
                .len()
                <= 32
        );
        assert!(runtime.verify_memory().is_ok());
    }

    #[test]
    fn ambiguous_discourse_is_committed_without_exceeding_pecp_tag_budget() {
        let mut runtime = AoiRuntime::in_memory(100).unwrap();
        let report = runtime
            .process_utterance(
                "研究者は実験室で装置を使う。考えながら実装する。AまたはBを選択する。",
                &[],
                &[],
            )
            .unwrap();

        assert!(report.one_shot.ambiguities_retained > 0);
        assert!(report.one_shot.context_links_encoded > 0);
        assert!(report.one_shot.concepts_encoded + report.one_shot.relations_encoded <= 28);
        assert_eq!(runtime.pecp().record_count(), 1);
        let record = runtime.pecp().memory_records().last().unwrap();
        assert!(record.domain_tags().len() <= 32);
        assert!(runtime.verify_memory().is_ok());
    }

    #[test]
    fn repeated_semantic_relations_in_one_utterance_are_deduplicated() {
        let mut runtime = AoiRuntime::in_memory(100).unwrap();
        let report = runtime
            .process_utterance("AOIは外部APIを使わない。AOIは外部APIを使わない。", &[], &[])
            .unwrap();

        assert_eq!(report.analysis.frames.len(), 2);
        let AoiCycleResult::Applied(cycle) = report.cycle else {
            panic!("the utterance should be committed once");
        };
        // Two unique argument roles are retained; repeating the sentence
        // must not count as independent support inside the same observation.
        assert_eq!(cycle.observation.relations_added_or_updated, 3);
        assert_eq!(runtime.eab().relation_count(), 3);
        assert_eq!(runtime.pecp().record_count(), 1);
        assert!(runtime.verify_memory().is_ok());
    }

    #[test]
    fn subjective_feedback_is_not_treated_as_verified_prediction_truth() {
        let mut runtime = AoiRuntime::in_memory(100).unwrap();
        let result = runtime
            .record_feedback("conversation-1", "message-1", 1)
            .unwrap();
        assert!(matches!(result, AoiCycleResult::Applied(_)));
        assert_eq!(runtime.calibration_report().sample_count, 0);
    }

    #[test]
    fn motivated_planning_keeps_dependency_constraints() {
        let runtime = AoiRuntime::in_memory(100).unwrap();
        let tasks = vec![
            MotivatedPlanTask {
                task: PlanTask {
                    id: "verify".into(),
                    title: "Verify result".into(),
                    priority: 100,
                    depends_on: vec!["parse".into()],
                },
                drive: DriveKind::Verify,
            },
            MotivatedPlanTask {
                task: PlanTask {
                    id: "parse".into(),
                    title: "Parse input".into(),
                    priority: 10,
                    depends_on: vec![],
                },
                drive: DriveKind::Explore,
            },
        ];
        let plan = runtime.plan_motivated_tasks(&tasks).unwrap();
        assert_eq!(plan, vec!["parse", "verify"]);
    }

    struct TestClock(u64);

    impl MonotonicClock for TestClock {
        fn now_ms(&self) -> u64 {
            self.0
        }
    }

    struct PublicReadAuthority;

    impl TrustedPermissionAuthority for PublicReadAuthority {
        fn classify(
            &mut self,
            _resource_id: &str,
        ) -> Result<pecp::ResourceClassification, pecp::AuthorityError> {
            Ok(pecp::ResourceClassification {
                scope: pecp::ResourceScope::Public,
                owner_id: None,
            })
        }

        fn request_consent(
            &mut self,
            _challenge: &pecp::ConsentChallenge,
        ) -> Result<Option<pecp::ConsentReceipt>, pecp::AuthorityError> {
            Ok(None)
        }

        fn verify_receipt(
            &self,
            _challenge: &pecp::ConsentChallenge,
            _receipt: &pecp::ConsentReceipt,
        ) -> bool {
            false
        }
    }

    struct PrivateNoConsentAuthority;

    impl TrustedPermissionAuthority for PrivateNoConsentAuthority {
        fn classify(
            &mut self,
            _resource_id: &str,
        ) -> Result<pecp::ResourceClassification, pecp::AuthorityError> {
            Ok(pecp::ResourceClassification {
                scope: pecp::ResourceScope::UserPrivate,
                owner_id: Some("owner".into()),
            })
        }

        fn request_consent(
            &mut self,
            _challenge: &pecp::ConsentChallenge,
        ) -> Result<Option<pecp::ConsentReceipt>, pecp::AuthorityError> {
            Ok(None)
        }

        fn verify_receipt(
            &self,
            _challenge: &pecp::ConsentChallenge,
            _receipt: &pecp::ConsentReceipt,
        ) -> bool {
            false
        }
    }

    struct ReadExecutor;

    impl Executor for ReadExecutor {
        type Output = &'static str;

        fn execute(
            &mut self,
            _operation: pecp::AuthorizedOperation,
        ) -> Result<pecp::ExecutionReport<Self::Output>, pecp::ExecutorError> {
            Ok(pecp::ExecutionReport {
                output: "read-result",
                feedback: pecp::ExecutionFeedback {
                    actual_outcome_valence: 0.7,
                    actual_risk: 0.0,
                    novelty: 0.3,
                    information_gain: 0.7,
                    progress: 0.8,
                    obstruction: 0.0,
                    uncertainty: 0.1,
                    repeated_failure: 0.0,
                    outcome_confidence: 0.9,
                    verified: true,
                    continued_after_obstruction: false,
                    replanned: false,
                },
            })
        }
    }

    #[test]
    fn pecp_denial_prevents_execution_and_does_not_commit_experience() {
        let mut runtime = AoiRuntime::in_memory(100).unwrap();
        let mut gateway =
            ExecutionGateway::new(PrivateNoConsentAuthority, ReadExecutor, TestClock(100), 32)
                .unwrap();
        let request = ExecutionRequest {
            operation_id: "runtime-exec-denied".into(),
            resource_id: "private-resource".into(),
            action: pecp::OperationAction::Read,
            reversible: true,
            initiator: pecp::ExecutionInitiator::AutonomousDrive(DriveKind::Explore),
        };
        let plan = ExecutionExperiencePlan {
            event_template: experience("execution-template-denied", 99).event,
            appraisal_context: AppraisalContext {
                expected_outcome_valence: 0.4,
                forecast_confidence: 0.8,
                temporal_proximity: 0.1,
                learnability: 0.8,
                information_gap: 0.5,
                learning_progress: 0.1,
                task_value: 0.8,
            },
            domain_tags: vec!["execution-test".into()],
            predicted_risk: 0.1,
            explored: true,
        };
        assert_eq!(
            runtime.execute_via_pecp(&mut gateway, request, plan).err(),
            Some(GateError::ConsentRequired)
        );
        assert_eq!(runtime.pecp().record_count(), 0);
        assert_eq!(runtime.eab().concept_count(), 0);
    }

    #[test]
    fn persisted_execution_id_is_rejected_before_executor_after_restart() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        struct CountingExecutor(Arc<AtomicUsize>);

        impl Executor for CountingExecutor {
            type Output = &'static str;

            fn execute(
                &mut self,
                _operation: pecp::AuthorizedOperation,
            ) -> Result<pecp::ExecutionReport<Self::Output>, pecp::ExecutorError> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(pecp::ExecutionReport {
                    output: "read-result",
                    feedback: pecp::ExecutionFeedback {
                        actual_outcome_valence: 0.7,
                        actual_risk: 0.0,
                        novelty: 0.3,
                        information_gain: 0.7,
                        progress: 0.8,
                        obstruction: 0.0,
                        uncertainty: 0.1,
                        repeated_failure: 0.0,
                        outcome_confidence: 0.9,
                        verified: true,
                        continued_after_obstruction: false,
                        replanned: false,
                    },
                })
            }
        }

        let path = std::env::temp_dir().join(format!(
            "aoi-operation-replay-{}-{}.jsonl",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let request = ExecutionRequest {
            operation_id: "persisted-operation-1".into(),
            resource_id: "public-resource".into(),
            action: pecp::OperationAction::Read,
            reversible: true,
            initiator: pecp::ExecutionInitiator::AutonomousDrive(DriveKind::Explore),
        };
        let plan = || ExecutionExperiencePlan {
            event_template: experience("execution-template-replay", 99).event,
            appraisal_context: AppraisalContext {
                expected_outcome_valence: 0.4,
                forecast_confidence: 0.8,
                temporal_proximity: 0.1,
                learnability: 0.8,
                information_gap: 0.5,
                learning_progress: 0.1,
                task_value: 0.8,
            },
            domain_tags: vec!["execution-test".into()],
            predicted_risk: 0.1,
            explored: true,
        };

        {
            let mut runtime = AoiRuntime::open_file(&path, 100).unwrap();
            let mut gateway =
                ExecutionGateway::new(PublicReadAuthority, ReadExecutor, TestClock(100), 32)
                    .unwrap();
            let first = runtime
                .execute_via_pecp(&mut gateway, request.clone(), plan())
                .unwrap();
            assert!(matches!(first.learning, Ok(AoiCycleResult::Applied(_))));
            assert_eq!(runtime.pecp().record_count(), 1);
        }

        let mut runtime = AoiRuntime::open_file(&path, 100).unwrap();
        let attempts = Arc::new(AtomicUsize::new(0));
        let mut gateway = ExecutionGateway::new(
            PublicReadAuthority,
            CountingExecutor(Arc::clone(&attempts)),
            TestClock(101),
            32,
        )
        .unwrap();
        let error = runtime
            .execute_via_pecp(&mut gateway, request, plan())
            .err();

        assert_eq!(error, Some(GateError::DuplicateOperation));
        assert_eq!(attempts.load(Ordering::Relaxed), 0);
        assert_eq!(runtime.pecp().record_count(), 1);
        assert!(runtime.verify_memory().is_ok());
        drop(runtime);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn authorized_execution_is_committed_back_into_eab_and_ahc() {
        let mut runtime = AoiRuntime::in_memory(100).unwrap();
        let mut gateway =
            ExecutionGateway::new(PublicReadAuthority, ReadExecutor, TestClock(100), 32).unwrap();
        let request = ExecutionRequest {
            operation_id: "runtime-exec-1".into(),
            resource_id: "public-resource".into(),
            action: pecp::OperationAction::Read,
            reversible: true,
            initiator: pecp::ExecutionInitiator::AutonomousDrive(DriveKind::Explore),
        };
        let plan = ExecutionExperiencePlan {
            event_template: experience("execution-template", 99).event,
            appraisal_context: AppraisalContext {
                expected_outcome_valence: 0.4,
                forecast_confidence: 0.8,
                temporal_proximity: 0.1,
                learnability: 0.8,
                information_gap: 0.5,
                learning_progress: 0.1,
                task_value: 0.8,
            },
            domain_tags: vec!["execution-test".into()],
            predicted_risk: 0.1,
            explored: true,
        };
        let result = runtime
            .execute_via_pecp(&mut gateway, request, plan)
            .unwrap();
        assert_eq!(result.execution.output, "read-result");
        assert!(matches!(result.learning, Ok(AoiCycleResult::Applied(_))));
        assert_eq!(runtime.pecp().record_count(), 1);
        assert_eq!(runtime.eab().concept_count(), 1);
        assert!(runtime.verify_memory().is_ok());
    }
}
