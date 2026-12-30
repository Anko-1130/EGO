//! AOI's integrated cognitive runtime.
//!
//! EAB and AHC produce cognitive state and motivational priorities. PECP is
//! the mandatory experience journal and governance boundary. No module in this
//! crate performs network inference or executes proposed actions.
use std::collections::BTreeSet;
use std::error::Error;
use std::fmt::{Display, Formatter};
use std::path::Path;

use pecp::{CoreError, ExperienceInput, ExperienceProcessResult, PecpCore};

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
                write!(formatter, "domain tags must not use AOI's reserved cognitive metadata prefixes")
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

    pub fn open_file(
        path: impl AsRef<Path>,
        max_records: usize,
    ) -> Result<Self, AoiRuntimeError> {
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

        let cognitive_tags = self.eab.journal_tags(&observation)?;
        let mut tags = BTreeSet::new();
        for tag in &experience.domain_tags {
            let normalized = tag.trim().to_lowercase();
            if normalized.starts_with("aoi:c:") || normalized.starts_with("aoi:r:") {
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

    pub fn verify_memory(&self) -> Result<(), CoreError> {
        self.pecp.verify_memory()
    }
}
