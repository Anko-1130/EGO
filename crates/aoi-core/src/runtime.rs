//! AOI's integrated cognitive runtime.
//!
//! EAB and AHC produce cognitive state and motivational priorities. PECP is
//! the mandatory experience journal and governance boundary. No module in this
//! crate performs network inference or executes proposed actions.
use std::collections::BTreeSet;
use std::error::Error;
use std::fmt::{Display, Formatter};
use std::path::Path;

use pecp::{CoreError, ExperienceInput, ExperienceProcessResult, LedgerError, PecpCore};

use crate::ahc::{AffectiveHeartCore, AffectiveHeartSnapshot, AhcError, CoreValueProfile};
use crate::eab::{
    CalibrationReport, CognitiveObservation, Eab, EabConfig, EabError, ObservationSummary,
    PlanError, PlanTask,
};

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
        mut experience: ExperienceInput,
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
            pecp.process_experience_with_affect(ahc.pathos_engine_mut(), experience)?
        };

        match result {
            ExperienceProcessResult::Duplicate { event_id } => {
                Ok(AoiCycleResult::Duplicate { event_id })
            }
            ExperienceProcessResult::Applied { .. } => {
                let Self { eab, ahc, pecp } = self;
                let observation_summary = eab.observe_validated(observation);
                if let Some((predicted, observed, weight)) = verified_prediction {
                    eab.record_verified_prediction(predicted, observed, weight);
                }
                ahc.refresh();

                Ok(AoiCycleResult::Applied(AoiCycleReport {
                    observation: observation_summary,
                    heart: ahc.snapshot().clone(),
                    experience_count: pecp.record_count(),
                    ledger_head_hash: pecp.ledger_head_hash().to_owned(),
                }))
            }
        }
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

    pub fn verify_memory(&self) -> Result<(), LedgerError> {
        self.pecp.verify_memory()
    }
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
            assert_eq!(restored[0].concepts[0].confidence, 0.9);
            assert_eq!(restored[0].concepts[1].confidence, 0.8);
            assert_eq!(restored[0].relations[0].confidence, 0.85);
            assert_eq!(runtime.ahc().pathos_snapshot(), runtime.pecp().snapshot());
            assert!(runtime.calibration_report().sample_count > 0);
        }
        let _ = std::fs::remove_file(&path);
    }
}
