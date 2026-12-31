//! EAB: Extended Artificial Brain.
//!
//! A bounded, provenance-aware cognitive substrate. Language parsing and
//! perception are upstream producers; EAB stores their structured hypotheses,
//! builds a candidate concept graph, plans dependency-constrained work, and
//! measures prediction quality. Candidate concepts are never promoted to
//! trusted facts by frequency alone.
use std::collections::{HashMap, HashSet, VecDeque};
use std::error::Error;
use std::fmt::{Display, Formatter};

use pecp::PecpCore;

const CONCEPT_TAG_PREFIX: &str = "aoi:c:";
const RELATION_TAG_PREFIX: &str = "aoi:r:";
const SOURCE_TAG_PREFIX: &str = "aoi:s:";
const TIME_TAG_PREFIX: &str = "aoi:t:";
const OBSERVATION_CONFIDENCE_TAG_PREFIX: &str = "aoi:p:";
const MAX_COGNITIVE_TAGS_PER_EXPERIENCE: usize = 29;
const MAX_SEMANTIC_REPLAY_RECORDS: usize = 1_024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EabConfig {
    pub max_working_memory: usize,
    pub max_concepts: usize,
    pub max_relations: usize,
    pub max_evidence_per_node: usize,
    pub max_seen_observations: usize,
    pub max_calibration_samples: usize,
}

impl Default for EabConfig {
    fn default() -> Self {
        Self {
            max_working_memory: 128,
            max_concepts: 4_096,
            max_relations: 4_096,
            max_evidence_per_node: 32,
            max_seen_observations: 65_536,
            max_calibration_samples: 512,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConceptEvidence {
    pub name: String,
    pub confidence: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RelationEvidence {
    pub from: String,
    pub relation: String,
    pub to: String,
    pub confidence: f32,
}

/// Structured output supplied by LINGUA or another AOI-owned perception path.
/// Raw message text is intentionally not copied into the PECP experience ledger.
#[derive(Debug, Clone, PartialEq)]
pub struct CognitiveObservation {
    pub id: String,
    pub source: String,
    pub occurred_at_ms: u64,
    pub confidence: f32,
    pub concepts: Vec<ConceptEvidence>,
    pub relations: Vec<RelationEvidence>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConceptRecord {
    pub name: String,
    pub support_count: u64,
    pub mean_confidence: f32,
    pub last_seen_at_ms: u64,
    pub evidence_ids: Vec<String>,
    /// All concepts remain candidates until PECP's independent validation path
    /// explicitly attests them. EAB does not silently promote them.
    pub trusted: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RelationRecord {
    pub from: String,
    pub relation: String,
    pub to: String,
    pub support_count: u64,
    pub mean_confidence: f32,
    pub last_seen_at_ms: u64,
    pub evidence_ids: Vec<String>,
    pub trusted: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObservationSummary {
    pub observation_id: String,
    pub concepts_added_or_updated: usize,
    pub relations_added_or_updated: usize,
    pub working_memory_size: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibrationReport {
    pub sample_count: usize,
    pub effective_weight: f32,
    pub mean_squared_error: Option<f32>,
    pub mean_absolute_error: Option<f32>,
    pub mean_signed_error: Option<f32>,
}

#[derive(Debug, Clone)]
struct CalibrationSample {
    predicted: f32,
    observed: f32,
    weight: f32,
}

#[derive(Debug, Clone)]
pub struct Eab {
    config: EabConfig,
    working_memory: VecDeque<CognitiveObservation>,
    working_memory_priorities: HashMap<String, f32>,
    concepts: HashMap<String, ConceptRecord>,
    relations: HashMap<(String, String, String), RelationRecord>,
    seen_ids: HashSet<String>,
    seen_order: VecDeque<String>,
    calibration: VecDeque<CalibrationSample>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EabError {
    InvalidConfiguration(&'static str),
    InvalidObservation(&'static str),
    DuplicateObservation(String),
    CapacityExceeded(&'static str),
    JournalTagCapacity,
}

impl Display for EabError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfiguration(field) => {
                write!(formatter, "invalid EAB configuration: {field}")
            }
            Self::InvalidObservation(field) => {
                write!(formatter, "invalid cognitive observation: {field}")
            }
            Self::DuplicateObservation(id) => {
                write!(formatter, "duplicate cognitive observation: {id}")
            }
            Self::CapacityExceeded(field) => write!(formatter, "EAB capacity exceeded: {field}"),
            Self::JournalTagCapacity => write!(
                formatter,
                "PECP journal tag capacity exceeded by cognitive metadata"
            ),
        }
    }
}

impl Error for EabError {}

impl Eab {
    pub fn new(config: EabConfig) -> Result<Self, EabError> {
        if config.max_working_memory == 0 || config.max_working_memory > 1_024 {
            return Err(EabError::InvalidConfiguration("max_working_memory"));
        }
        if config.max_concepts == 0 || config.max_concepts > 65_536 {
            return Err(EabError::InvalidConfiguration("max_concepts"));
        }
        if config.max_relations == 0 || config.max_relations > 131_072 {
            return Err(EabError::InvalidConfiguration("max_relations"));
        }
        if config.max_evidence_per_node == 0 || config.max_evidence_per_node > 256 {
            return Err(EabError::InvalidConfiguration("max_evidence_per_node"));
        }
        if config.max_seen_observations < config.max_working_memory
            || config.max_seen_observations > 1_000_000
        {
            return Err(EabError::InvalidConfiguration("max_seen_observations"));
        }
        if config.max_calibration_samples == 0 || config.max_calibration_samples > 16_384 {
            return Err(EabError::InvalidConfiguration("max_calibration_samples"));
        }

        Ok(Self {
            config,
            working_memory: VecDeque::with_capacity(config.max_working_memory),
            working_memory_priorities: HashMap::with_capacity(config.max_working_memory),
            concepts: HashMap::new(),
            relations: HashMap::new(),
            seen_ids: HashSet::new(),
            seen_order: VecDeque::with_capacity(config.max_seen_observations),
            calibration: VecDeque::with_capacity(config.max_calibration_samples),
        })
    }

    /// Reconstructs the bounded semantic window and verified prediction history
    /// from PECP's append-only journal. Untrusted or malformed metadata is not
    /// promoted; only the journal's already-validated records are considered.
    pub fn rebuild_from_pecp(pecp: &PecpCore, config: EabConfig) -> Result<Self, EabError> {
        let mut eab = Self::new(config)?;
        // Rebuild long-lived semantic knowledge from a wider journal window
        // than the short, attention-managed working-memory queue.
        let observation_start = pecp
            .record_count()
            .saturating_sub(MAX_SEMANTIC_REPLAY_RECORDS);

        for record in pecp.memory_records().skip(observation_start) {
            let mut concepts = Vec::new();
            let mut relations = Vec::new();
            let mut source = None;
            let mut occurred_at_ms = None;
            let mut observation_confidence = None;

            for tag in record.domain_tags() {
                if let Some(encoded) = tag.strip_prefix(CONCEPT_TAG_PREFIX) {
                    if let Some((name, confidence_bits)) = encoded.rsplit_once('@') {
                        if let Some(confidence) = decode_confidence(confidence_bits) {
                            concepts.push(ConceptEvidence {
                                name: name.to_owned(),
                                confidence,
                            });
                        }
                    }
                } else if let Some(encoded) = tag.strip_prefix(RELATION_TAG_PREFIX) {
                    if let Some((relation_data, confidence_bits)) = encoded.rsplit_once('@') {
                        if let Some(confidence) = decode_confidence(confidence_bits) {
                            let mut parts = relation_data.splitn(3, '>');
                            if let (Some(from), Some(relation), Some(to)) =
                                (parts.next(), parts.next(), parts.next())
                            {
                                relations.push(RelationEvidence {
                                    from: from.to_owned(),
                                    relation: relation.to_owned(),
                                    to: to.to_owned(),
                                    confidence,
                                });
                            }
                        }
                    }
                } else if let Some(value) = tag.strip_prefix(SOURCE_TAG_PREFIX) {
                    source = Some(value.to_owned());
                } else if let Some(value) = tag.strip_prefix(TIME_TAG_PREFIX) {
                    occurred_at_ms = value.parse::<u64>().ok();
                } else if let Some(value) = tag.strip_prefix(OBSERVATION_CONFIDENCE_TAG_PREFIX) {
                    observation_confidence = decode_confidence(value);
                }
            }

            if source.is_some()
                || occurred_at_ms.is_some()
                || observation_confidence.is_some()
                || !concepts.is_empty()
                || !relations.is_empty()
            {
                let event = record.event();
                let observation = CognitiveObservation {
                    id: event.event_id,
                    source: source.unwrap_or_else(|| event.source.clone()),
                    occurred_at_ms: occurred_at_ms.unwrap_or(event.occurred_at_ms),
                    confidence: observation_confidence.unwrap_or(event.reliability),
                    concepts,
                    relations,
                };
                if eab.validate_observation(&observation).is_ok() {
                    eab.observe_validated(observation);
                }
            }
        }

        let calibration_start = pecp
            .record_count()
            .saturating_sub(config.max_calibration_samples);
        for record in pecp.memory_records().skip(calibration_start) {
            if record.verified() {
                let event = record.event();
                let predicted = ((record.source_context().expected_outcome_valence + 1.0) * 0.5)
                    .clamp(0.0, 1.0);
                let observed = ((record.actual_outcome_valence() + 1.0) * 0.5).clamp(0.0, 1.0);
                let weight = event.reliability * event.outcome_confidence;
                eab.record_verified_prediction(predicted, observed, weight);
            }
        }

        Ok(eab)
    }

    pub fn validate_observation(&self, observation: &CognitiveObservation) -> Result<(), EabError> {
        if observation.id.trim().is_empty()
            || observation.id.len() > 256
            || observation.id.chars().any(char::is_control)
        {
            return Err(EabError::InvalidObservation("id"));
        }
        if observation.source.trim().is_empty()
            || observation.source.len() > 58
            || observation.source.chars().any(char::is_control)
        {
            return Err(EabError::InvalidObservation("source"));
        }
        if !observation.confidence.is_finite() || !(0.0..=1.0).contains(&observation.confidence) {
            return Err(EabError::InvalidObservation("confidence"));
        }
        if self.seen_ids.contains(&observation.id) {
            return Err(EabError::DuplicateObservation(observation.id.clone()));
        }
        if observation.concepts.len() + observation.relations.len()
            > MAX_COGNITIVE_TAGS_PER_EXPERIENCE
        {
            return Err(EabError::InvalidObservation(
                "too_many_concept_or_relation_signals",
            ));
        }

        let mut local_concepts = HashSet::new();
        let mut new_concepts = 0usize;
        for item in &observation.concepts {
            let name = normalize_label(&item.name, 48)?;
            if !item.confidence.is_finite() || !(0.0..=1.0).contains(&item.confidence) {
                return Err(EabError::InvalidObservation("concept_confidence"));
            }
            if !local_concepts.insert(name.clone()) {
                return Err(EabError::InvalidObservation("duplicate_concept"));
            }
            if !self.concepts.contains_key(&name) {
                new_concepts += 1;
            }
            if format!(
                "{CONCEPT_TAG_PREFIX}{name}@{:08x}",
                item.confidence.to_bits()
            )
            .len()
                > 64
            {
                return Err(EabError::InvalidObservation("concept_journal_tag_too_long"));
            }
        }
        if self.concepts.len().saturating_add(new_concepts) > self.config.max_concepts {
            return Err(EabError::CapacityExceeded("concepts"));
        }

        let mut local_relations = HashSet::new();
        let mut new_relations = 0usize;
        for item in &observation.relations {
            let from = normalize_label(&item.from, 56)?;
            let relation = normalize_label(&item.relation, 24)?;
            let to = normalize_label(&item.to, 56)?;
            if !item.confidence.is_finite() || !(0.0..=1.0).contains(&item.confidence) {
                return Err(EabError::InvalidObservation("relation_confidence"));
            }
            if !local_concepts.contains(&from) && !self.concepts.contains_key(&from) {
                return Err(EabError::InvalidObservation(
                    "relation_source_without_concept",
                ));
            }
            if !local_concepts.contains(&to) && !self.concepts.contains_key(&to) {
                return Err(EabError::InvalidObservation(
                    "relation_target_without_concept",
                ));
            }
            if !local_relations.insert((from.clone(), relation.clone(), to.clone())) {
                return Err(EabError::InvalidObservation("duplicate_relation"));
            }
            if !self
                .relations
                .contains_key(&(from.clone(), relation.clone(), to.clone()))
            {
                new_relations += 1;
            }
            if format!(
                "{RELATION_TAG_PREFIX}{from}>{relation}>{to}@{:08x}",
                item.confidence.to_bits()
            )
            .len()
                > 64
            {
                return Err(EabError::InvalidObservation(
                    "relation_journal_tag_too_long",
                ));
            }
        }
        if self.relations.len().saturating_add(new_relations) > self.config.max_relations {
            return Err(EabError::CapacityExceeded("relations"));
        }
        Ok(())
    }

    /// Encodes only compact structured cognition metadata into PECP's existing
    /// bounded experience record. Raw user text is deliberately excluded.
    pub fn journal_tags(
        &self,
        observation: &CognitiveObservation,
    ) -> Result<Vec<String>, EabError> {
        self.validate_observation(observation)?;
        let mut tags =
            Vec::with_capacity(observation.concepts.len() + observation.relations.len() + 3);
        tags.push(format!("{SOURCE_TAG_PREFIX}{}", observation.source));
        tags.push(format!("{TIME_TAG_PREFIX}{}", observation.occurred_at_ms));
        tags.push(format!(
            "{OBSERVATION_CONFIDENCE_TAG_PREFIX}{:08x}",
            observation.confidence.to_bits()
        ));
        for item in &observation.concepts {
            let name = normalize_label(&item.name, 48)?;
            tags.push(format!(
                "{CONCEPT_TAG_PREFIX}{name}@{:08x}",
                item.confidence.to_bits()
            ));
        }
        for item in &observation.relations {
            let from = normalize_label(&item.from, 56)?;
            let relation = normalize_label(&item.relation, 24)?;
            let to = normalize_label(&item.to, 56)?;
            tags.push(format!(
                "{RELATION_TAG_PREFIX}{from}>{relation}>{to}@{:08x}",
                item.confidence.to_bits()
            ));
        }
        Ok(tags)
    }

    pub fn observe(
        &mut self,
        observation: CognitiveObservation,
    ) -> Result<ObservationSummary, EabError> {
        self.validate_observation(&observation)?;
        Ok(self.observe_validated(observation))
    }

    pub(crate) fn observe_validated(
        &mut self,
        observation: CognitiveObservation,
    ) -> ObservationSummary {
        self.observe_validated_with_priority(observation, 0.5)
    }

    /// AHC supplies an attention/retention priority. This affects only which
    /// observations remain in bounded working memory; it never changes the
    /// evidence confidence or promotes a candidate to trusted knowledge.
    pub(crate) fn observe_validated_with_priority(
        &mut self,
        observation: CognitiveObservation,
        attention_priority: f32,
    ) -> ObservationSummary {
        let attention_priority = if attention_priority.is_finite() {
            attention_priority.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let id = observation.id.clone();
        let mut concepts_updated = 0usize;
        let mut relations_updated = 0usize;

        for item in &observation.concepts {
            let name = item.name.trim().to_lowercase();
            let node = self
                .concepts
                .entry(name.clone())
                .or_insert_with(|| ConceptRecord {
                    name: name.clone(),
                    support_count: 0,
                    mean_confidence: 0.0,
                    last_seen_at_ms: observation.occurred_at_ms,
                    evidence_ids: Vec::new(),
                    trusted: false,
                });
            node.support_count = node.support_count.saturating_add(1);
            node.mean_confidence +=
                (item.confidence - node.mean_confidence) / node.support_count as f32;
            node.last_seen_at_ms = observation.occurred_at_ms;
            push_bounded(
                &mut node.evidence_ids,
                observation.id.clone(),
                self.config.max_evidence_per_node,
            );
            concepts_updated += 1;
        }

        for item in &observation.relations {
            let from = item.from.trim().to_lowercase();
            let relation = item.relation.trim().to_lowercase();
            let to = item.to.trim().to_lowercase();
            let key = (from.clone(), relation.clone(), to.clone());
            let node = self.relations.entry(key).or_insert_with(|| RelationRecord {
                from,
                relation,
                to,
                support_count: 0,
                mean_confidence: 0.0,
                last_seen_at_ms: observation.occurred_at_ms,
                evidence_ids: Vec::new(),
                trusted: false,
            });
            node.support_count = node.support_count.saturating_add(1);
            node.mean_confidence +=
                (item.confidence - node.mean_confidence) / node.support_count as f32;
            node.last_seen_at_ms = observation.occurred_at_ms;
            push_bounded(
                &mut node.evidence_ids,
                observation.id.clone(),
                self.config.max_evidence_per_node,
            );
            relations_updated += 1;
        }

        self.working_memory.push_back(observation);
        self.working_memory_priorities
            .insert(id.clone(), attention_priority);
        while self.working_memory.len() > self.config.max_working_memory {
            let evict_index = self
                .working_memory
                .iter()
                .enumerate()
                .min_by(|(left_index, left), (right_index, right)| {
                    self.working_memory_priorities
                        .get(&left.id)
                        .copied()
                        .unwrap_or(0.5)
                        .total_cmp(
                            &self
                                .working_memory_priorities
                                .get(&right.id)
                                .copied()
                                .unwrap_or(0.5),
                        )
                        .then_with(|| left_index.cmp(right_index))
                })
                .map(|(index, _)| index)
                .unwrap_or(0);
            if let Some(evicted) = self.working_memory.remove(evict_index) {
                self.working_memory_priorities.remove(&evicted.id);
            }
        }
        self.seen_ids.insert(id.clone());
        self.seen_order.push_back(id.clone());
        while self.seen_order.len() > self.config.max_seen_observations {
            if let Some(expired) = self.seen_order.pop_front() {
                self.seen_ids.remove(&expired);
            }
        }

        ObservationSummary {
            observation_id: id,
            concepts_added_or_updated: concepts_updated,
            relations_added_or_updated: relations_updated,
            working_memory_size: self.working_memory.len(),
        }
    }

    pub(crate) fn record_verified_prediction(
        &mut self,
        predicted: f32,
        observed: f32,
        weight: f32,
    ) {
        if !predicted.is_finite()
            || !observed.is_finite()
            || !weight.is_finite()
            || !(0.0..=1.0).contains(&predicted)
            || !(0.0..=1.0).contains(&observed)
            || !(0.0..=1.0).contains(&weight)
            || weight == 0.0
        {
            return;
        }
        self.calibration.push_back(CalibrationSample {
            predicted,
            observed,
            weight,
        });
        while self.calibration.len() > self.config.max_calibration_samples {
            self.calibration.pop_front();
        }
    }

    pub fn calibration_report(&self) -> CalibrationReport {
        let total_weight: f32 = self.calibration.iter().map(|item| item.weight).sum();
        if total_weight <= f32::EPSILON {
            return CalibrationReport {
                sample_count: self.calibration.len(),
                effective_weight: 0.0,
                mean_squared_error: None,
                mean_absolute_error: None,
                mean_signed_error: None,
            };
        }

        let squared_error = self
            .calibration
            .iter()
            .map(|item| (item.predicted - item.observed).powi(2) * item.weight)
            .sum::<f32>()
            / total_weight;
        let absolute_error = self
            .calibration
            .iter()
            .map(|item| (item.predicted - item.observed).abs() * item.weight)
            .sum::<f32>()
            / total_weight;
        let signed_error = self
            .calibration
            .iter()
            .map(|item| (item.predicted - item.observed) * item.weight)
            .sum::<f32>()
            / total_weight;

        CalibrationReport {
            sample_count: self.calibration.len(),
            effective_weight: total_weight,
            mean_squared_error: Some(squared_error.clamp(0.0, 1.0)),
            mean_absolute_error: Some(absolute_error.clamp(0.0, 1.0)),
            mean_signed_error: Some(signed_error.clamp(-1.0, 1.0)),
        }
    }

    pub fn concepts(&self) -> Vec<ConceptRecord> {
        let mut result: Vec<_> = self.concepts.values().cloned().collect();
        result.sort_by(|left, right| left.name.cmp(&right.name));
        result
    }

    pub fn relations(&self) -> Vec<RelationRecord> {
        let mut result: Vec<_> = self.relations.values().cloned().collect();
        result.sort_by(|left, right| {
            left.from
                .cmp(&right.from)
                .then_with(|| left.relation.cmp(&right.relation))
                .then_with(|| left.to.cmp(&right.to))
        });
        result
    }

    pub fn working_memory(&self) -> Vec<CognitiveObservation> {
        self.working_memory.iter().cloned().collect()
    }

    pub fn concept_count(&self) -> usize {
        self.concepts.len()
    }

    pub fn relation_count(&self) -> usize {
        self.relations.len()
    }

    pub(crate) fn contains_concept(&self, name: &str) -> bool {
        self.concepts.contains_key(&name.trim().to_lowercase())
    }

    pub fn plan_tasks(&self, tasks: &[PlanTask]) -> Result<Vec<String>, PlanError> {
        if tasks.len() > 256 {
            return Err(PlanError::TooManyTasks);
        }
        let mut index_by_id = HashMap::with_capacity(tasks.len());
        for (index, task) in tasks.iter().enumerate() {
            if task.id.trim().is_empty() || task.id.len() > 128 || task.title.len() > 512 {
                return Err(PlanError::InvalidTask);
            }
            if index_by_id.insert(task.id.clone(), index).is_some() {
                return Err(PlanError::DuplicateTask(task.id.clone()));
            }
        }

        let mut indegree = vec![0usize; tasks.len()];
        let mut dependents = vec![Vec::<usize>::new(); tasks.len()];
        for (index, task) in tasks.iter().enumerate() {
            let mut unique_dependencies = HashSet::new();
            for dependency in &task.depends_on {
                if !unique_dependencies.insert(dependency) {
                    return Err(PlanError::DuplicateDependency(dependency.clone()));
                }
                let Some(&dependency_index) = index_by_id.get(dependency) else {
                    return Err(PlanError::MissingDependency(dependency.clone()));
                };
                if dependency_index == index {
                    return Err(PlanError::DependencyCycle);
                }
                indegree[index] += 1;
                dependents[dependency_index].push(index);
            }
        }

        let mut ready: Vec<usize> = indegree
            .iter()
            .enumerate()
            .filter_map(|(index, degree)| (*degree == 0).then_some(index))
            .collect();
        let mut ordered = Vec::with_capacity(tasks.len());

        while !ready.is_empty() {
            ready.sort_by(|left, right| {
                tasks[*right]
                    .priority
                    .cmp(&tasks[*left].priority)
                    .then_with(|| left.cmp(right))
            });
            let current = ready.remove(0);
            ordered.push(tasks[current].id.clone());
            for dependent in &dependents[current] {
                indegree[*dependent] = indegree[*dependent].saturating_sub(1);
                if indegree[*dependent] == 0 {
                    ready.push(*dependent);
                }
            }
        }

        if ordered.len() != tasks.len() {
            return Err(PlanError::DependencyCycle);
        }
        Ok(ordered)
    }
}

fn decode_confidence(encoded: &str) -> Option<f32> {
    if encoded.len() != 8 {
        return None;
    }
    let bits = u32::from_str_radix(encoded, 16).ok()?;
    let value = f32::from_bits(bits);
    (value.is_finite() && (0.0..=1.0).contains(&value)).then_some(value)
}

fn normalize_label(value: &str, max_bytes: usize) -> Result<String, EabError> {
    let normalized = value.trim().to_lowercase();
    if normalized.is_empty()
        || normalized.len() > max_bytes
        || normalized.chars().any(char::is_control)
        || normalized.contains('>')
        || normalized.contains('|')
        || normalized.contains('@')
    {
        return Err(EabError::InvalidObservation("concept_or_relation_label"));
    }
    Ok(normalized)
}

fn push_bounded(items: &mut Vec<String>, value: String, capacity: usize) {
    items.push(value);
    if items.len() > capacity {
        items.remove(0);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanTask {
    pub id: String,
    pub title: String,
    /// Higher values win only among tasks whose prerequisites are complete.
    pub priority: u8,
    pub depends_on: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanError {
    TooManyTasks,
    InvalidTask,
    DuplicateTask(String),
    DuplicateDependency(String),
    MissingDependency(String),
    DependencyCycle,
}

impl Display for PlanError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooManyTasks => write!(formatter, "plan exceeds 256 tasks"),
            Self::InvalidTask => write!(formatter, "task contains an invalid field"),
            Self::DuplicateTask(id) => write!(formatter, "duplicate task id: {id}"),
            Self::DuplicateDependency(id) => write!(formatter, "duplicate dependency: {id}"),
            Self::MissingDependency(id) => write!(formatter, "missing dependency: {id}"),
            Self::DependencyCycle => write!(formatter, "task dependency graph contains a cycle"),
        }
    }
}

impl Error for PlanError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn observation(id: &str) -> CognitiveObservation {
        CognitiveObservation {
            id: id.into(),
            source: "lingua:test".into(),
            occurred_at_ms: 10,
            confidence: 0.9,
            concepts: vec![
                ConceptEvidence {
                    name: "Memory".into(),
                    confidence: 0.9,
                },
                ConceptEvidence {
                    name: "Reasoning".into(),
                    confidence: 0.8,
                },
            ],
            relations: vec![RelationEvidence {
                from: "Memory".into(),
                relation: "supports".into(),
                to: "Reasoning".into(),
                confidence: 0.85,
            }],
        }
    }

    #[test]
    fn builds_a_provenance_aware_candidate_graph() {
        let mut eab = Eab::new(EabConfig::default()).unwrap();
        let summary = eab.observe(observation("obs-1")).unwrap();
        assert_eq!(summary.concepts_added_or_updated, 2);
        assert_eq!(summary.relations_added_or_updated, 1);
        assert_eq!(eab.concepts().len(), 2);
        assert_eq!(eab.relations().len(), 1);
        assert!(eab.concepts().iter().all(|item| !item.trusted));
    }

    #[test]
    fn rejects_duplicate_and_invalid_observations_without_mutation() {
        let mut eab = Eab::new(EabConfig::default()).unwrap();
        eab.observe(observation("obs-1")).unwrap();
        let before = (
            eab.concept_count(),
            eab.relation_count(),
            eab.working_memory().len(),
        );
        assert!(matches!(
            eab.observe(observation("obs-1")),
            Err(EabError::DuplicateObservation(_))
        ));
        let mut invalid = observation("obs-2");
        invalid.concepts[0].confidence = f32::NAN;
        assert!(eab.observe(invalid).is_err());
        assert_eq!(
            before,
            (
                eab.concept_count(),
                eab.relation_count(),
                eab.working_memory().len()
            )
        );
    }

    #[test]
    fn affective_attention_retains_high_priority_working_memory() {
        let config = EabConfig {
            max_working_memory: 2,
            ..EabConfig::default()
        };
        let mut eab = Eab::new(config).unwrap();
        eab.observe_validated_with_priority(observation("low"), 0.1);
        eab.observe_validated_with_priority(observation("high"), 0.9);
        eab.observe_validated_with_priority(observation("medium"), 0.8);

        let working_memory = eab.working_memory();
        let ids: Vec<&str> = working_memory.iter().map(|item| item.id.as_str()).collect();
        assert_eq!(ids, vec!["high", "medium"]);
        assert_eq!(working_memory[0].confidence, 0.9);
    }

    #[test]
    fn task_planner_respects_dependencies_before_priority() {
        let eab = Eab::new(EabConfig::default()).unwrap();
        let tasks = vec![
            PlanTask {
                id: "verify".into(),
                title: "Verify".into(),
                priority: 100,
                depends_on: vec!["build".into()],
            },
            PlanTask {
                id: "build".into(),
                title: "Build".into(),
                priority: 1,
                depends_on: vec![],
            },
            PlanTask {
                id: "docs".into(),
                title: "Docs".into(),
                priority: 10,
                depends_on: vec![],
            },
        ];
        let plan = eab.plan_tasks(&tasks).unwrap();
        assert_eq!(plan, vec!["docs", "build", "verify"]);
    }

    #[test]
    fn task_planner_rejects_cycles_and_unknown_dependencies() {
        let eab = Eab::new(EabConfig::default()).unwrap();
        let cycle = vec![
            PlanTask {
                id: "a".into(),
                title: "A".into(),
                priority: 1,
                depends_on: vec!["b".into()],
            },
            PlanTask {
                id: "b".into(),
                title: "B".into(),
                priority: 1,
                depends_on: vec!["a".into()],
            },
        ];
        assert_eq!(eab.plan_tasks(&cycle), Err(PlanError::DependencyCycle));

        let missing = vec![PlanTask {
            id: "a".into(),
            title: "A".into(),
            priority: 1,
            depends_on: vec!["missing".into()],
        }];
        assert!(matches!(
            eab.plan_tasks(&missing),
            Err(PlanError::MissingDependency(_))
        ));
    }

    #[test]
    fn calibration_uses_only_verified_weighted_outcomes() {
        let mut eab = Eab::new(EabConfig::default()).unwrap();
        eab.record_verified_prediction(0.8, 0.6, 1.0);
        let report = eab.calibration_report();
        assert_eq!(report.sample_count, 1);
        let error = report.mean_squared_error.unwrap();
        assert!((error - 0.04_f32).abs() < 1e-6);
    }
}
