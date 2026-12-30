use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use pathos::{
    AffectEvent, AppraisalContext, EmotionChannels, HumanAffectEvidence, MoralAffectEvidence,
    RelationalAffectEvidence,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const SCHEMA_VERSION: u16 = 2;
const MAX_LEDGER_BYTES: u64 = 64 * 1024 * 1024;
const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryRecallStats {
    pub matched_records: usize,
    pub confidence: f32,
    pub remembered_outcome_valence: f32,
    pub prediction_calibration: f32,
}

impl Default for MemoryRecallStats {
    fn default() -> Self {
        Self {
            matched_records: 0,
            confidence: 0.0,
            remembered_outcome_valence: 0.0,
            prediction_calibration: 0.5,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AffectVector {
    /// curiosity, boredom, alarm, frustration, satisfaction, anticipation
    pub channels: [f32; 6],
}

impl AffectVector {
    pub fn from_channels(value: EmotionChannels) -> Self {
        Self {
            channels: [
                value.curiosity,
                value.boredom,
                value.alarm,
                value.frustration,
                value.satisfaction,
                value.anticipation,
            ],
        }
    }

    pub fn to_channels(self) -> EmotionChannels {
        EmotionChannels {
            curiosity: self.channels[0],
            boredom: self.channels[1],
            alarm: self.channels[2],
            frustration: self.channels[3],
            satisfaction: self.channels[4],
            anticipation: self.channels[5],
        }
    }

    fn validate(&self) -> Result<(), LedgerError> {
        for value in self.channels {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(LedgerError::InvalidRecord("affect channel outside [0, 1]"));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExperienceInput {
    pub event: AffectEvent,
    pub context: AppraisalContext,
    pub domain_tags: Vec<String>,
    /// Observed outcome value, in [-1, 1].
    pub actual_outcome_valence: f32,
    pub predicted_risk: f32,
    pub actual_risk: f32,
    pub explored: bool,
    pub verified: bool,
    pub continued_after_obstruction: bool,
    pub replanned: bool,
}

impl ExperienceInput {
    pub fn validate(&self) -> Result<(), LedgerError> {
        self.event
            .validate()
            .map_err(|_| LedgerError::InvalidRecord("invalid PATHOS event"))?;
        self.context
            .validate()
            .map_err(|_| LedgerError::InvalidRecord("invalid appraisal context"))?;

        if !self.actual_outcome_valence.is_finite()
            || !(-1.0..=1.0).contains(&self.actual_outcome_valence)
        {
            return Err(LedgerError::InvalidRecord(
                "actual_outcome_valence must be finite and within [-1, 1]",
            ));
        }

        for (name, value) in [
            ("predicted_risk", self.predicted_risk),
            ("actual_risk", self.actual_risk),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(LedgerError::InvalidRecord(name));
            }
        }

        if self.domain_tags.len() > 32 {
            return Err(LedgerError::InvalidRecord("too many domain tags"));
        }
        for tag in &self.domain_tags {
            let normalized = tag.trim();
            if normalized.is_empty()
                || normalized.len() > 64
                || normalized.chars().any(char::is_control)
            {
                return Err(LedgerError::InvalidRecord("invalid domain tag"));
            }
        }
        Ok(())
    }

    fn normalized_tags(&self) -> Vec<String> {
        let mut tags: Vec<String> = self
            .domain_tags
            .iter()
            .map(|tag| tag.trim().to_lowercase())
            .collect();
        tags.sort();
        tags.dedup();
        tags
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct StoredEvent {
    event_id: String,
    source: String,
    occurred_at_ms: u64,
    reliability: f32,
    novelty: f32,
    prediction_error: f32,
    goal_relevance: f32,
    information_gain: f32,
    threat_estimate: f32,
    potential_impact: f32,
    urgency: f32,
    controllability: f32,
    progress: f32,
    obstruction: f32,
    uncertainty: f32,
    repetition: f32,
    repeated_failure: f32,
    outcome_confidence: f32,
}

impl From<&AffectEvent> for StoredEvent {
    fn from(value: &AffectEvent) -> Self {
        Self {
            event_id: value.event_id.clone(),
            source: value.source.clone(),
            occurred_at_ms: value.occurred_at_ms,
            reliability: value.reliability,
            novelty: value.novelty,
            prediction_error: value.prediction_error,
            goal_relevance: value.goal_relevance,
            information_gain: value.information_gain,
            threat_estimate: value.threat_estimate,
            potential_impact: value.potential_impact,
            urgency: value.urgency,
            controllability: value.controllability,
            progress: value.progress,
            obstruction: value.obstruction,
            uncertainty: value.uncertainty,
            repetition: value.repetition,
            repeated_failure: value.repeated_failure,
            outcome_confidence: value.outcome_confidence,
        }
    }
}

impl From<StoredEvent> for AffectEvent {
    fn from(value: StoredEvent) -> Self {
        Self {
            event_id: value.event_id,
            source: value.source,
            occurred_at_ms: value.occurred_at_ms,
            reliability: value.reliability,
            novelty: value.novelty,
            prediction_error: value.prediction_error,
            goal_relevance: value.goal_relevance,
            information_gain: value.information_gain,
            threat_estimate: value.threat_estimate,
            potential_impact: value.potential_impact,
            urgency: value.urgency,
            controllability: value.controllability,
            progress: value.progress,
            obstruction: value.obstruction,
            uncertainty: value.uncertainty,
            repetition: value.repetition,
            repeated_failure: value.repeated_failure,
            outcome_confidence: value.outcome_confidence,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct StoredContext {
    expected_outcome_valence: f32,
    forecast_confidence: f32,
    temporal_proximity: f32,
    learnability: f32,
    information_gap: f32,
    learning_progress: f32,
    task_value: f32,
}

impl From<AppraisalContext> for StoredContext {
    fn from(value: AppraisalContext) -> Self {
        Self {
            expected_outcome_valence: value.expected_outcome_valence,
            forecast_confidence: value.forecast_confidence,
            temporal_proximity: value.temporal_proximity,
            learnability: value.learnability,
            information_gap: value.information_gap,
            learning_progress: value.learning_progress,
            task_value: value.task_value,
        }
    }
}

impl From<StoredContext> for AppraisalContext {
    fn from(value: StoredContext) -> Self {
        Self {
            expected_outcome_valence: value.expected_outcome_valence,
            forecast_confidence: value.forecast_confidence,
            temporal_proximity: value.temporal_proximity,
            learnability: value.learnability,
            information_gap: value.information_gap,
            learning_progress: value.learning_progress,
            task_value: value.task_value,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct StoredMoralAffectEvidence {
    self_responsibility: f32,
    external_agent_attribution: f32,
    norm_violation_confidence: f32,
    injustice_confidence: f32,
    impact_severity: f32,
    repairability: f32,
    evidence_confidence: f32,
}

impl From<MoralAffectEvidence> for StoredMoralAffectEvidence {
    fn from(value: MoralAffectEvidence) -> Self {
        Self {
            self_responsibility: value.self_responsibility,
            external_agent_attribution: value.external_agent_attribution,
            norm_violation_confidence: value.norm_violation_confidence,
            injustice_confidence: value.injustice_confidence,
            impact_severity: value.impact_severity,
            repairability: value.repairability,
            evidence_confidence: value.evidence_confidence,
        }
    }
}

impl From<StoredMoralAffectEvidence> for MoralAffectEvidence {
    fn from(value: StoredMoralAffectEvidence) -> Self {
        Self {
            self_responsibility: value.self_responsibility,
            external_agent_attribution: value.external_agent_attribution,
            norm_violation_confidence: value.norm_violation_confidence,
            injustice_confidence: value.injustice_confidence,
            impact_severity: value.impact_severity,
            repairability: value.repairability,
            evidence_confidence: value.evidence_confidence,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct StoredRelationalAffectEvidence {
    reliability: f32,
    behavioral_consistency: f32,
    transparency: f32,
    boundary_respect: f32,
    evidence_confidence: f32,
    welfare_salience: f32,
    care_commitment: f32,
    autonomy_respect: f32,
    shared_history_depth: f32,
    longitudinal_consistency: f32,
    mutuality_confidence: f32,
    relationship_continuity: f32,
}

impl From<RelationalAffectEvidence> for StoredRelationalAffectEvidence {
    fn from(value: RelationalAffectEvidence) -> Self {
        Self {
            reliability: value.reliability,
            behavioral_consistency: value.behavioral_consistency,
            transparency: value.transparency,
            boundary_respect: value.boundary_respect,
            evidence_confidence: value.evidence_confidence,
            welfare_salience: value.welfare_salience,
            care_commitment: value.care_commitment,
            autonomy_respect: value.autonomy_respect,
            shared_history_depth: value.shared_history_depth,
            longitudinal_consistency: value.longitudinal_consistency,
            mutuality_confidence: value.mutuality_confidence,
            relationship_continuity: value.relationship_continuity,
        }
    }
}

impl From<StoredRelationalAffectEvidence> for RelationalAffectEvidence {
    fn from(value: StoredRelationalAffectEvidence) -> Self {
        Self {
            reliability: value.reliability,
            behavioral_consistency: value.behavioral_consistency,
            transparency: value.transparency,
            boundary_respect: value.boundary_respect,
            evidence_confidence: value.evidence_confidence,
            welfare_salience: value.welfare_salience,
            care_commitment: value.care_commitment,
            autonomy_respect: value.autonomy_respect,
            shared_history_depth: value.shared_history_depth,
            longitudinal_consistency: value.longitudinal_consistency,
            mutuality_confidence: value.mutuality_confidence,
            relationship_continuity: value.relationship_continuity,
        }
    }
}

/// Versioned, journal-safe moral and relational evidence used to deterministically
/// reconstruct the PATHOS human-affect state after restart.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
struct StoredHumanAffectEvidence {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    moral: Option<StoredMoralAffectEvidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    relational: Option<StoredRelationalAffectEvidence>,
}

impl StoredHumanAffectEvidence {
    fn is_default(&self) -> bool {
        self.moral.is_none() && self.relational.is_none()
    }
}

impl From<HumanAffectEvidence> for StoredHumanAffectEvidence {
    fn from(value: HumanAffectEvidence) -> Self {
        Self {
            moral: value.moral.map(Into::into),
            relational: value.relational.map(Into::into),
        }
    }
}

impl From<StoredHumanAffectEvidence> for HumanAffectEvidence {
    fn from(value: StoredHumanAffectEvidence) -> Self {
        Self {
            moral: value.moral.map(Into::into),
            relational: value.relational.map(Into::into),
        }
    }
}

/// One immutable, validated experience. Event and original/effective appraisal
/// context are retained so PECP can replay the affect timeline deterministically.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperienceRecord {
    schema_version: u16,
    sequence: u64,
    event: StoredEvent,
    source_context: StoredContext,
    effective_context: StoredContext,
    domain_tags: Vec<String>,
    actual_outcome_valence: f32,
    predicted_risk: f32,
    actual_risk: f32,
    explored: bool,
    verified: bool,
    continued_after_obstruction: bool,
    replanned: bool,
    #[serde(default, skip_serializing_if = "StoredHumanAffectEvidence::is_default")]
    human_affect: StoredHumanAffectEvidence,
    affect: AffectVector,
    memory_affect: AffectVector,
    memory: MemoryRecallStatsStored,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct MemoryRecallStatsStored {
    matched_records: u32,
    confidence: f32,
    remembered_outcome_valence: f32,
    prediction_calibration: f32,
}

impl From<MemoryRecallStats> for MemoryRecallStatsStored {
    fn from(value: MemoryRecallStats) -> Self {
        Self {
            matched_records: value.matched_records.min(u32::MAX as usize) as u32,
            confidence: value.confidence,
            remembered_outcome_valence: value.remembered_outcome_valence,
            prediction_calibration: value.prediction_calibration,
        }
    }
}

impl From<MemoryRecallStatsStored> for MemoryRecallStats {
    fn from(value: MemoryRecallStatsStored) -> Self {
        Self {
            matched_records: value.matched_records as usize,
            confidence: value.confidence,
            remembered_outcome_valence: value.remembered_outcome_valence,
            prediction_calibration: value.prediction_calibration,
        }
    }
}

impl ExperienceRecord {
    #[cfg(test)]
    pub(crate) fn from_input(
        input: &ExperienceInput,
        effective_context: AppraisalContext,
        affect: AffectVector,
        memory_affect: AffectVector,
        memory: MemoryRecallStats,
        sequence: u64,
    ) -> Result<Self, LedgerError> {
        Self::from_input_with_human_evidence(
            input,
            HumanAffectEvidence::default(),
            effective_context,
            affect,
            memory_affect,
            memory,
            sequence,
        )
    }

    pub(crate) fn from_input_with_human_evidence(
        input: &ExperienceInput,
        human_affect: HumanAffectEvidence,
        effective_context: AppraisalContext,
        affect: AffectVector,
        memory_affect: AffectVector,
        memory: MemoryRecallStats,
        sequence: u64,
    ) -> Result<Self, LedgerError> {
        input.validate()?;
        human_affect
            .validate()
            .map_err(|_| LedgerError::InvalidRecord("invalid human affect evidence"))?;
        effective_context
            .validate()
            .map_err(|_| LedgerError::InvalidRecord("invalid memory-adjusted context"))?;
        affect.validate()?;
        memory_affect.validate()?;

        let record = Self {
            schema_version: SCHEMA_VERSION,
            sequence,
            event: StoredEvent::from(&input.event),
            source_context: StoredContext::from(input.context),
            effective_context: StoredContext::from(effective_context),
            domain_tags: input.normalized_tags(),
            actual_outcome_valence: input.actual_outcome_valence,
            predicted_risk: input.predicted_risk,
            actual_risk: input.actual_risk,
            explored: input.explored,
            verified: input.verified,
            continued_after_obstruction: input.continued_after_obstruction,
            replanned: input.replanned,
            human_affect: human_affect.into(),
            affect,
            memory_affect,
            memory: memory.into(),
        };
        record.validate()?;
        Ok(record)
    }

    fn validate(&self) -> Result<(), LedgerError> {
        if !matches!(self.schema_version, 1 | SCHEMA_VERSION) {
            return Err(LedgerError::UnsupportedSchema(self.schema_version));
        }
        if self.schema_version == 1 && !self.human_affect.is_default() {
            return Err(LedgerError::InvalidRecord(
                "schema version 1 cannot contain human affect evidence",
            ));
        }
        let human_affect: HumanAffectEvidence = self.human_affect.into();
        human_affect
            .validate()
            .map_err(|_| LedgerError::InvalidRecord("stored human affect evidence invalid"))?;
        if self.sequence > 10_000_000 {
            return Err(LedgerError::InvalidRecord(
                "sequence exceeds configured safety limit",
            ));
        }
        let event: AffectEvent = self.event.clone().into();
        event
            .validate()
            .map_err(|_| LedgerError::InvalidRecord("stored event failed validation"))?;
        let source_context: AppraisalContext = self.source_context.into();
        let effective_context: AppraisalContext = self.effective_context.into();
        source_context
            .validate()
            .map_err(|_| LedgerError::InvalidRecord("stored source context failed validation"))?;
        effective_context.validate().map_err(|_| {
            LedgerError::InvalidRecord("stored effective context failed validation")
        })?;
        if !self.actual_outcome_valence.is_finite()
            || !(-1.0..=1.0).contains(&self.actual_outcome_valence)
        {
            return Err(LedgerError::InvalidRecord("stored outcome valence invalid"));
        }
        for value in [self.predicted_risk, self.actual_risk] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(LedgerError::InvalidRecord("stored risk value invalid"));
            }
        }
        if self.domain_tags.len() > 32
            || self
                .domain_tags
                .iter()
                .any(|tag| tag.is_empty() || tag.len() > 64 || tag.chars().any(char::is_control))
        {
            return Err(LedgerError::InvalidRecord("stored domain tags invalid"));
        }
        if self.domain_tags.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(LedgerError::InvalidRecord("domain tags are not canonical"));
        }
        self.affect.validate()?;
        self.memory_affect.validate()?;
        let memory: MemoryRecallStats = self.memory.into();
        if !memory.confidence.is_finite()
            || !(0.0..=1.0).contains(&memory.confidence)
            || !memory.remembered_outcome_valence.is_finite()
            || !(-1.0..=1.0).contains(&memory.remembered_outcome_valence)
            || !memory.prediction_calibration.is_finite()
            || !(0.0..=1.0).contains(&memory.prediction_calibration)
        {
            return Err(LedgerError::InvalidRecord(
                "stored memory recall summary invalid",
            ));
        }
        Ok(())
    }

    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    pub fn event_id(&self) -> &str {
        &self.event.event_id
    }

    pub fn occurred_at_ms(&self) -> u64 {
        self.event.occurred_at_ms
    }

    pub fn domain_tags(&self) -> &[String] {
        &self.domain_tags
    }

    pub fn affect(&self) -> AffectVector {
        self.affect
    }

    /// Explicit evidence retained for deterministic replay of moral and
    /// relational affect. Missing evidence is represented as neutral input.
    pub fn human_affect_evidence(&self) -> HumanAffectEvidence {
        self.human_affect.into()
    }

    /// Affective state recalled from prior experiences and primed into PATHOS
    /// before the current event was appraised.
    pub fn memory_affect(&self) -> AffectVector {
        self.memory_affect
    }

    pub fn actual_outcome_valence(&self) -> f32 {
        self.actual_outcome_valence
    }

    /// Forecast supplied before memory influence.
    pub fn predicted_outcome_valence(&self) -> f32 {
        self.source_context.expected_outcome_valence
    }

    /// Forecast actually consumed by PATHOS after bounded memory influence.
    pub fn effective_predicted_outcome_valence(&self) -> f32 {
        self.effective_context.expected_outcome_valence
    }

    pub fn effective_forecast_confidence(&self) -> f32 {
        self.effective_context.forecast_confidence
    }

    pub fn source_context(&self) -> AppraisalContext {
        self.source_context.into()
    }

    pub fn effective_context(&self) -> AppraisalContext {
        self.effective_context.into()
    }

    pub fn event(&self) -> AffectEvent {
        self.event.clone().into()
    }

    /// Reconstruct the original validated input for deterministic replay of
    /// derived memory indices. No data is inferred from the memory-adjusted
    /// context or from later observations.
    pub fn as_input(&self) -> ExperienceInput {
        ExperienceInput {
            event: self.event(),
            context: self.source_context(),
            domain_tags: self.domain_tags.clone(),
            actual_outcome_valence: self.actual_outcome_valence,
            predicted_risk: self.predicted_risk,
            actual_risk: self.actual_risk,
            explored: self.explored,
            verified: self.verified,
            continued_after_obstruction: self.continued_after_obstruction,
            replanned: self.replanned,
        }
    }

    pub fn predicted_risk(&self) -> f32 {
        self.predicted_risk
    }

    pub fn actual_risk(&self) -> f32 {
        self.actual_risk
    }

    pub fn explored(&self) -> bool {
        self.explored
    }

    pub fn verified(&self) -> bool {
        self.verified
    }

    pub fn continued_after_obstruction(&self) -> bool {
        self.continued_after_obstruction
    }

    pub fn replanned(&self) -> bool {
        self.replanned
    }

    pub fn memory_stats(&self) -> MemoryRecallStats {
        self.memory.into()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct LedgerEntry {
    payload: ExperienceRecord,
    previous_hash: String,
    hash: String,
}

#[derive(Serialize)]
struct HashMaterial<'a> {
    previous_hash: &'a str,
    payload: &'a ExperienceRecord,
}

struct FileJournal {
    file: File,
    lock_path: PathBuf,
    lock_file: Option<File>,
    poisoned: bool,
}

impl FileJournal {
    fn open(path: &Path) -> Result<(Self, Vec<LedgerEntry>), LedgerError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(io_error)?;
            }
        }
        let lock_path = PathBuf::from(format!("{}.lock", path.display()));
        let lock_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
            .map_err(|error| {
                if error.kind() == std::io::ErrorKind::AlreadyExists {
                    LedgerError::AlreadyLocked
                } else {
                    io_error(error)
                }
            })?;

        let file_result = (|| {
            let mut bytes = Vec::new();
            match File::open(path) {
                Ok(mut existing) => {
                    let file_size = existing.metadata().map_err(io_error)?.len();
                    if file_size > MAX_LEDGER_BYTES {
                        return Err(LedgerError::FileTooLarge);
                    }
                    existing.read_to_end(&mut bytes).map_err(io_error)?
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => 0,
                Err(error) => return Err(io_error(error)),
            };
            let entries = parse_entries(&bytes)?;
            let file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .map_err(io_error)?;
            Ok((file, entries))
        })();

        match file_result {
            Ok((file, entries)) => Ok((
                Self {
                    file,
                    lock_path,
                    lock_file: Some(lock_file),
                    poisoned: false,
                },
                entries,
            )),
            Err(error) => {
                drop(lock_file);
                let _ = fs::remove_file(lock_path);
                Err(error)
            }
        }
    }

    fn append(&mut self, entry: &LedgerEntry) -> Result<(), LedgerError> {
        if self.poisoned {
            return Err(LedgerError::JournalPoisoned);
        }
        let original_len = self.file.metadata().map_err(io_error)?.len();
        let mut bytes = serde_json::to_vec(entry).map_err(json_error)?;
        bytes.push(b'\n');
        let write_result = self
            .file
            .write_all(&bytes)
            .and_then(|()| self.file.sync_data());
        if let Err(error) = write_result {
            // Roll back a partial append before allowing another write. If the
            // rollback itself cannot be made durable, this journal is poisoned.
            if self.file.set_len(original_len).is_err() || self.file.sync_data().is_err() {
                self.poisoned = true;
                return Err(LedgerError::JournalPoisoned);
            }
            return Err(io_error(error));
        }
        Ok(())
    }
}

impl Drop for FileJournal {
    fn drop(&mut self) {
        self.lock_file.take();
        let _ = fs::remove_file(&self.lock_path);
    }
}

/// Append-only experience ledger. SHA-256 chaining detects accidental or
/// unsophisticated tampering; it does not prove who created an entry.
pub struct ExperienceLedger {
    entries: Vec<LedgerEntry>,
    seen_ids: HashSet<String>,
    max_records: usize,
    journal: Option<FileJournal>,
}

impl ExperienceLedger {
    pub fn in_memory(max_records: usize) -> Result<Self, LedgerError> {
        if max_records == 0 || max_records > 1_000_000 {
            return Err(LedgerError::InvalidCapacity);
        }
        Ok(Self {
            entries: Vec::new(),
            seen_ids: HashSet::new(),
            max_records,
            journal: None,
        })
    }

    pub fn open_file(path: impl AsRef<Path>, max_records: usize) -> Result<Self, LedgerError> {
        if max_records == 0 || max_records > 1_000_000 {
            return Err(LedgerError::InvalidCapacity);
        }
        let (journal, entries) = FileJournal::open(path.as_ref())?;
        if entries.len() > max_records {
            return Err(LedgerError::CapacityExceeded);
        }
        let mut seen_ids = HashSet::with_capacity(entries.len());
        for (index, entry) in entries.iter().enumerate() {
            if !seen_ids.insert(entry.payload.event_id().to_owned()) {
                return Err(LedgerError::DuplicateEventId(
                    entry.payload.event_id().to_owned(),
                ));
            }
            if entry.payload.sequence() != index as u64 {
                return Err(LedgerError::CorruptSequence(index as u64));
            }
            if index > 0
                && entry.payload.occurred_at_ms() < entries[index - 1].payload.occurred_at_ms()
            {
                return Err(LedgerError::NonMonotonicTime);
            }
        }
        Ok(Self {
            entries,
            seen_ids,
            max_records,
            journal: Some(journal),
        })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn records(&self) -> impl Iterator<Item = &ExperienceRecord> {
        self.entries.iter().map(|entry| &entry.payload)
    }

    pub fn contains_event_id(&self, event_id: &str) -> bool {
        self.seen_ids.contains(event_id)
    }

    pub fn head_hash(&self) -> &str {
        self.entries
            .last()
            .map(|entry| entry.hash.as_str())
            .unwrap_or(GENESIS_HASH)
    }

    pub fn verify(&self) -> Result<(), LedgerError> {
        verify_entries(&self.entries)
    }

    pub(crate) fn append(&mut self, record: ExperienceRecord) -> Result<(), LedgerError> {
        record.validate()?;
        if self.entries.len() >= self.max_records {
            return Err(LedgerError::CapacityExceeded);
        }
        if self.seen_ids.contains(record.event_id()) {
            return Err(LedgerError::DuplicateEventId(record.event_id().to_owned()));
        }
        if let Some(previous) = self.entries.last() {
            if record.occurred_at_ms() < previous.payload.occurred_at_ms() {
                return Err(LedgerError::NonMonotonicTime);
            }
        }
        if record.sequence() != self.entries.len() as u64 {
            return Err(LedgerError::CorruptSequence(record.sequence()));
        }

        let previous_hash = self.head_hash().to_owned();
        let hash = compute_hash(&previous_hash, &record)?;
        let entry = LedgerEntry {
            payload: record,
            previous_hash,
            hash,
        };

        // The durable journal is flushed before the in-memory head moves.
        // A failed write therefore cannot advance this process's ledger state.
        if let Some(journal) = self.journal.as_mut() {
            journal.append(&entry)?;
        }
        self.seen_ids.insert(entry.payload.event_id().to_owned());
        self.entries.push(entry);
        Ok(())
    }
}

fn parse_entries(bytes: &[u8]) -> Result<Vec<LedgerEntry>, LedgerError> {
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    if bytes.last() != Some(&b'\n') {
        return Err(LedgerError::TruncatedTail);
    }
    let text = std::str::from_utf8(bytes).map_err(|_| LedgerError::InvalidEncoding)?;
    let mut entries = Vec::new();
    for line in text.split_terminator('\n') {
        if line.is_empty() {
            return Err(LedgerError::InvalidEncoding);
        }
        let entry: LedgerEntry = serde_json::from_str(line).map_err(json_error)?;
        entry.payload.validate()?;
        entries.push(entry);
    }
    verify_entries(&entries)?;
    Ok(entries)
}

fn verify_entries(entries: &[LedgerEntry]) -> Result<(), LedgerError> {
    let mut expected_previous = GENESIS_HASH.to_owned();
    let mut seen = HashSet::with_capacity(entries.len());
    let mut previous_time = None;
    for (index, entry) in entries.iter().enumerate() {
        entry.payload.validate()?;
        if entry.payload.sequence() != index as u64 {
            return Err(LedgerError::CorruptSequence(index as u64));
        }
        if entry.previous_hash != expected_previous {
            return Err(LedgerError::BrokenHashChain(index as u64));
        }
        if !seen.insert(entry.payload.event_id().to_owned()) {
            return Err(LedgerError::DuplicateEventId(
                entry.payload.event_id().to_owned(),
            ));
        }
        if previous_time
            .map(|time| entry.payload.occurred_at_ms() < time)
            .unwrap_or(false)
        {
            return Err(LedgerError::NonMonotonicTime);
        }
        let expected_hash = compute_hash(&entry.previous_hash, &entry.payload)?;
        if entry.hash != expected_hash {
            return Err(LedgerError::HashMismatch(index as u64));
        }
        expected_previous = entry.hash.clone();
        previous_time = Some(entry.payload.occurred_at_ms());
    }
    Ok(())
}

fn compute_hash(previous_hash: &str, payload: &ExperienceRecord) -> Result<String, LedgerError> {
    let material = HashMaterial {
        previous_hash,
        payload,
    };
    let bytes = serde_json::to_vec(&material).map_err(json_error)?;
    let digest = Sha256::digest(bytes);
    Ok(digest.iter().map(|byte| format!("{byte:02x}")).collect())
}

fn io_error(error: std::io::Error) -> LedgerError {
    LedgerError::Io(error.to_string())
}

fn json_error(error: serde_json::Error) -> LedgerError {
    LedgerError::Serialization(error.to_string())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LedgerError {
    InvalidCapacity,
    CapacityExceeded,
    AlreadyLocked,
    FileTooLarge,
    JournalPoisoned,
    TruncatedTail,
    InvalidEncoding,
    UnsupportedSchema(u16),
    InvalidRecord(&'static str),
    DuplicateEventId(String),
    NonMonotonicTime,
    CorruptSequence(u64),
    BrokenHashChain(u64),
    HashMismatch(u64),
    Io(String),
    Serialization(String),
}

impl std::fmt::Display for LedgerError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "PECP experience ledger error: {self:?}")
    }
}

impl std::error::Error for LedgerError {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn input(id: &str, at: u64) -> ExperienceInput {
        ExperienceInput {
            event: AffectEvent {
                event_id: id.into(),
                source: "test".into(),
                occurred_at_ms: at,
                reliability: 0.95,
                novelty: 0.8,
                prediction_error: 0.2,
                goal_relevance: 0.9,
                information_gain: 0.7,
                threat_estimate: 0.1,
                potential_impact: 0.4,
                urgency: 0.2,
                controllability: 0.7,
                progress: 0.5,
                obstruction: 0.2,
                uncertainty: 0.3,
                repetition: 0.1,
                repeated_failure: 0.0,
                outcome_confidence: 0.8,
            },
            context: AppraisalContext {
                expected_outcome_valence: 0.4,
                forecast_confidence: 0.8,
                temporal_proximity: 0.3,
                learnability: 0.8,
                information_gap: 0.7,
                learning_progress: 0.2,
                task_value: 0.9,
            },
            domain_tags: vec!["reasoning".into(), "learning".into()],
            actual_outcome_valence: 0.5,
            predicted_risk: 0.1,
            actual_risk: 0.2,
            explored: true,
            verified: true,
            continued_after_obstruction: true,
            replanned: false,
        }
    }

    fn record(input: &ExperienceInput, seq: u64) -> ExperienceRecord {
        ExperienceRecord::from_input(
            input,
            input.context,
            AffectVector::from_channels(EmotionChannels {
                curiosity: 0.8,
                satisfaction: 0.3,
                ..EmotionChannels::ZERO
            }),
            AffectVector::from_channels(EmotionChannels::ZERO),
            MemoryRecallStats::default(),
            seq,
        )
        .unwrap()
    }

    #[test]
    fn append_and_verify_builds_a_sha256_chain() {
        let mut ledger = ExperienceLedger::in_memory(10).unwrap();
        ledger.append(record(&input("e1", 10), 0)).unwrap();
        ledger.append(record(&input("e2", 20), 1)).unwrap();
        assert_eq!(ledger.len(), 2);
        assert_ne!(ledger.head_hash(), GENESIS_HASH);
        ledger.verify().unwrap();
    }

    #[test]
    fn duplicate_ids_and_time_reversal_are_rejected() {
        let mut ledger = ExperienceLedger::in_memory(10).unwrap();
        ledger.append(record(&input("e1", 20), 0)).unwrap();
        assert_eq!(
            ledger.append(record(&input("e1", 21), 1)),
            Err(LedgerError::DuplicateEventId("e1".into()))
        );
        assert_eq!(
            ledger.append(record(&input("e2", 10), 1)),
            Err(LedgerError::NonMonotonicTime)
        );
        assert_eq!(ledger.len(), 1);
    }

    #[test]
    fn invalid_values_never_enter_the_ledger() {
        let ledger = ExperienceLedger::in_memory(10).unwrap();
        let mut bad = input("bad", 1);
        bad.actual_outcome_valence = f32::NAN;
        assert!(ExperienceRecord::from_input(
            &bad,
            bad.context,
            AffectVector::from_channels(EmotionChannels::ZERO),
            AffectVector::from_channels(EmotionChannels::ZERO),
            MemoryRecallStats::default(),
            0
        )
        .is_err());
        assert!(ledger.is_empty());
    }

    #[test]
    fn file_ledger_reopens_and_verifies_persisted_records() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "ego-pecp-ledger-{}-{unique}.jsonl",
            std::process::id()
        ));
        {
            let mut ledger = ExperienceLedger::open_file(&path, 10).unwrap();
            ledger.append(record(&input("persisted", 10), 0)).unwrap();
            ledger.verify().unwrap();
        }
        {
            let ledger = ExperienceLedger::open_file(&path, 10).unwrap();
            assert_eq!(ledger.len(), 1);
            assert_eq!(ledger.records().next().unwrap().event_id(), "persisted");
            ledger.verify().unwrap();
        }
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn file_ledger_fails_closed_on_truncated_tail() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "ego-pecp-truncated-{}-{unique}.jsonl",
            std::process::id()
        ));
        fs::write(&path, b"{\"partial\":true}").unwrap();
        assert_eq!(
            ExperienceLedger::open_file(&path, 10).err(),
            Some(LedgerError::TruncatedTail)
        );
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn oversized_ledger_is_rejected_before_reading() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "ego-pecp-oversized-{}-{unique}.jsonl",
            std::process::id()
        ));
        let file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .unwrap();
        file.set_len(MAX_LEDGER_BYTES + 1).unwrap();
        drop(file);

        assert_eq!(
            ExperienceLedger::open_file(&path, 10).err(),
            Some(LedgerError::FileTooLarge)
        );
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn second_writer_cannot_open_the_same_journal() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "ego-pecp-lock-{}-{unique}.jsonl",
            std::process::id()
        ));
        let first = ExperienceLedger::open_file(&path, 10).unwrap();
        assert_eq!(
            ExperienceLedger::open_file(&path, 10).err(),
            Some(LedgerError::AlreadyLocked)
        );
        drop(first);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn schema_one_journals_without_human_affect_fields_remain_hash_compatible() {
        let mut legacy = record(&input("legacy-v1", 10), 0);
        legacy.schema_version = 1;
        assert!(legacy.human_affect.is_default());

        let previous_hash = GENESIS_HASH.to_owned();
        let entry = LedgerEntry {
            hash: compute_hash(&previous_hash, &legacy).unwrap(),
            previous_hash,
            payload: legacy,
        };
        let mut bytes = serde_json::to_vec(&entry).unwrap();
        bytes.push(b'\n');

        let parsed = parse_entries(&bytes).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].payload.schema_version, 1);
        assert_eq!(
            parsed[0].payload.human_affect_evidence(),
            HumanAffectEvidence::default()
        );
    }

    #[test]
    fn schema_two_records_round_trip_moral_and_relational_evidence() {
        let evidence = HumanAffectEvidence {
            moral: Some(MoralAffectEvidence {
                self_responsibility: 0.7,
                external_agent_attribution: 0.4,
                norm_violation_confidence: 0.8,
                injustice_confidence: 0.6,
                impact_severity: 0.9,
                repairability: 0.5,
                evidence_confidence: 0.95,
            }),
            relational: Some(RelationalAffectEvidence {
                reliability: 0.9,
                behavioral_consistency: 0.8,
                transparency: 0.95,
                boundary_respect: 1.0,
                evidence_confidence: 0.9,
                welfare_salience: 0.8,
                care_commitment: 0.9,
                autonomy_respect: 1.0,
                shared_history_depth: 0.7,
                longitudinal_consistency: 0.8,
                mutuality_confidence: 0.9,
                relationship_continuity: 0.95,
            }),
        };
        let record = ExperienceRecord::from_input_with_human_evidence(
            &input("human-affect-v2", 10),
            evidence,
            input("human-affect-v2", 10).context,
            AffectVector::from_channels(EmotionChannels::ZERO),
            AffectVector::from_channels(EmotionChannels::ZERO),
            MemoryRecallStats::default(),
            0,
        )
        .unwrap();

        let serialized = serde_json::to_vec(&record).unwrap();
        let restored: ExperienceRecord = serde_json::from_slice(&serialized).unwrap();
        assert_eq!(restored.human_affect_evidence(), evidence);
        assert_eq!(restored.schema_version, 2);
        restored.validate().unwrap();
    }
}
