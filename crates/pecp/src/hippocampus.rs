use std::collections::VecDeque;

use pathos::{AppraisalContext, EmotionChannels};

use crate::ledger::{AffectVector, ExperienceInput, ExperienceRecord};

const WORKING_CAPACITY: usize = 16;
const EPISODIC_CAPACITY: usize = 128;
const SEMANTIC_CAPACITY: usize = 64;
const REPLAY_LIMIT: usize = 6;

#[derive(Debug, Clone, PartialEq)]
struct EpisodicTrace {
    sequence: u64,
    event_id: String,
    tags: Vec<String>,
    affect: AffectVector,
    outcome_valence: f32,
    prediction_error: f32,
    information_gain: f32,
    reliability: f32,
    salience: f32,
}

#[derive(Debug, Clone, PartialEq)]
struct SemanticConcept {
    tag: String,
    samples: u64,
    mass: f32,
    strength: f32,
    outcome_valence: f32,
    prediction_accuracy: f32,
    information_gain: f32,
    affect: [f32; 6],
    last_sequence: u64,
}

/// Compact public telemetry for the working, episodic, and semantic memory
/// tiers. It contains counts and quality estimates, not raw private content.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HippocampalSnapshot {
    pub working_traces: usize,
    pub episodic_traces: usize,
    pub semantic_concepts: usize,
    pub last_replay_count: usize,
    pub mean_salience: f32,
    /// Mean source reliability of retained episodic traces.
    pub mean_reliability: f32,
    pub reconsolidation_error: f32,
}

impl Default for HippocampalSnapshot {
    fn default() -> Self {
        Self {
            working_traces: 0,
            episodic_traces: 0,
            semantic_concepts: 0,
            last_replay_count: 0,
            mean_salience: 0.0,
            mean_reliability: 0.0,
            reconsolidation_error: 0.0,
        }
    }
}

/// Retrieved episode/prototype evidence. Recalled information is a bounded
/// prior; it never replaces the current observation.
#[derive(Debug, Clone, PartialEq)]
pub struct HippocampalRecall {
    pub replayed_sequences: Vec<u64>,
    pub replayed_event_ids: Vec<String>,
    pub matched_episodes: usize,
    pub matched_concepts: usize,
    pub confidence: f32,
    pub remembered_outcome_valence: f32,
    pub prediction_calibration: f32,
    pub mean_prediction_error: f32,
    pub mean_information_gain: f32,
    pub reconsolidation_error: f32,
    affect: AffectVector,
}

impl Default for HippocampalRecall {
    fn default() -> Self {
        Self {
            replayed_sequences: Vec::new(),
            replayed_event_ids: Vec::new(),
            matched_episodes: 0,
            matched_concepts: 0,
            confidence: 0.0,
            remembered_outcome_valence: 0.0,
            prediction_calibration: 0.5,
            mean_prediction_error: 0.0,
            mean_information_gain: 0.0,
            reconsolidation_error: 0.0,
            affect: AffectVector { channels: [0.0; 6] },
        }
    }
}

impl HippocampalRecall {
    pub fn remembered_affect(&self) -> EmotionChannels {
        self.affect.to_channels()
    }

    /// Reactivation updates the forecast modestly. Contradictory memories raise
    /// learnability and preserve uncertainty rather than forcing old outcomes
    /// onto the current situation.
    pub fn influence_context(&self, mut context: AppraisalContext) -> AppraisalContext {
        let weight = (self.confidence * 0.12).clamp(0.0, 0.10);
        if weight <= 0.0 {
            return context;
        }
        context.expected_outcome_valence = (context.expected_outcome_valence * (1.0 - weight)
            + self.remembered_outcome_valence * weight)
            .clamp(-1.0, 1.0);
        context.forecast_confidence = (context.forecast_confidence * (1.0 - weight * 0.65)
            + self.prediction_calibration * weight * 0.65)
            .clamp(0.0, 1.0);
        context.information_gap = (context.information_gap
            + self.reconsolidation_error * weight * 0.35
            - self.mean_information_gain * weight * 0.05)
            .clamp(0.0, 1.0);
        context.learnability =
            (context.learnability + self.mean_prediction_error * weight * 0.35).clamp(0.0, 1.0);
        context.learning_progress = (context.learning_progress * (1.0 - weight * 0.25)
            + self.mean_information_gain * weight * 0.25)
            .clamp(0.0, 1.0);
        context
    }
}

/// Bounded, deterministic memory hierarchy inspired by hippocampal indexing,
/// systems consolidation, replay, and reconsolidation.
///
/// The append-only ledger remains authoritative. This index is rebuilt from
/// verified records at startup, so derived memory state cannot drift from the
/// journal or require rewriting old experiences.
#[derive(Debug, Clone, PartialEq)]
pub struct HippocampalMemory {
    working: VecDeque<EpisodicTrace>,
    episodic: Vec<EpisodicTrace>,
    semantic: Vec<SemanticConcept>,
    last_replay_count: usize,
    mean_salience: f32,
    reconsolidation_error: f32,
}

impl Default for HippocampalMemory {
    fn default() -> Self {
        Self {
            working: VecDeque::with_capacity(WORKING_CAPACITY),
            episodic: Vec::with_capacity(EPISODIC_CAPACITY),
            semantic: Vec::with_capacity(SEMANTIC_CAPACITY),
            last_replay_count: 0,
            mean_salience: 0.0,
            reconsolidation_error: 0.0,
        }
    }
}

impl HippocampalMemory {
    pub(crate) fn observe_record(&mut self, record: &ExperienceRecord) {
        let event = record.event();
        let affect = record.affect();
        let prediction_error = ((record.effective_predicted_outcome_valence()
            - record.actual_outcome_valence())
        .abs()
            * 0.5)
            .clamp(0.0, 1.0);
        let affect_activation = affect.channels.iter().copied().sum::<f32>() / 6.0;
        let risk_salience = record.predicted_risk().max(record.actual_risk());
        let salience = (0.18 * event.novelty
            + 0.22 * prediction_error
            + 0.18 * event.goal_relevance
            + 0.16 * affect_activation
            + 0.12 * risk_salience
            + 0.14 * event.information_gain)
            .clamp(0.0, 1.0)
            * event.reliability;

        let mut tags = record.domain_tags().to_vec();
        tags.sort();
        tags.dedup();
        let trace = EpisodicTrace {
            sequence: record.sequence(),
            event_id: record.event_id().to_owned(),
            tags: tags.clone(),
            affect,
            outcome_valence: record.actual_outcome_valence(),
            prediction_error,
            information_gain: event.information_gain,
            reliability: event.reliability,
            salience: salience.clamp(0.0, 1.0),
        };

        if self.working.len() == WORKING_CAPACITY {
            self.working.pop_front();
        }
        self.working.push_back(trace.clone());

        if trace.salience >= 0.12 {
            self.episodic.push(trace.clone());
            self.episodic.sort_by(|left, right| {
                right
                    .salience
                    .total_cmp(&left.salience)
                    .then_with(|| right.sequence.cmp(&left.sequence))
            });
            self.episodic.truncate(EPISODIC_CAPACITY);
        }

        for tag in tags {
            self.update_semantic(&tag, &trace);
        }
        self.mean_salience = self.mean_salience * 0.90 + trace.salience * 0.10;
    }

    fn update_semantic(&mut self, tag: &str, trace: &EpisodicTrace) {
        let weight = (0.25 + trace.salience * 0.75) * trace.reliability;
        if let Some(index) = self.semantic.iter().position(|item| item.tag == tag) {
            let item = &mut self.semantic[index];
            let alpha = (weight / (item.mass + weight).max(0.001)).clamp(0.02, 0.25);
            item.outcome_valence = lerp_signed(item.outcome_valence, trace.outcome_valence, alpha);
            item.prediction_accuracy = lerp(
                item.prediction_accuracy,
                1.0 - trace.prediction_error,
                alpha,
            );
            item.information_gain = lerp(item.information_gain, trace.information_gain, alpha);
            for (slot, value) in item.affect.iter_mut().zip(trace.affect.channels) {
                *slot = lerp(*slot, value, alpha).clamp(0.0, 1.0);
            }
            item.mass = (item.mass + weight).min(32.0);
            item.samples = item.samples.saturating_add(1);
            item.strength = (item.strength * 0.95 + trace.salience * 0.05).clamp(0.0, 1.0);
            item.last_sequence = trace.sequence;
            return;
        }

        let concept = SemanticConcept {
            tag: tag.to_owned(),
            samples: 1,
            mass: weight.max(0.001),
            strength: trace.salience,
            outcome_valence: trace.outcome_valence,
            prediction_accuracy: 1.0 - trace.prediction_error,
            information_gain: trace.information_gain,
            affect: trace.affect.channels,
            last_sequence: trace.sequence,
        };
        if self.semantic.len() < SEMANTIC_CAPACITY {
            self.semantic.push(concept);
        } else if let Some((weakest_index, weakest)) = self
            .semantic
            .iter()
            .enumerate()
            .min_by(|(_, left), (_, right)| left.strength.total_cmp(&right.strength))
        {
            if concept.strength > weakest.strength
                || (concept.strength == weakest.strength && concept.tag < weakest.tag)
            {
                self.semantic[weakest_index] = concept;
            }
        }
    }

    pub(crate) fn replay(
        &mut self,
        query: &ExperienceInput,
        current_affect: EmotionChannels,
    ) -> HippocampalRecall {
        if query.validate().is_err() {
            return HippocampalRecall::default();
        }
        let tags = normalized_tags(&query.domain_tags);
        if tags.is_empty() {
            self.last_replay_count = 0;
            self.reconsolidation_error = 0.0;
            return HippocampalRecall::default();
        }

        let query_affect = AffectVector::from_channels(current_affect);
        let latest_sequence = self.working.back().map(|item| item.sequence).unwrap_or(0);

        // Recent working traces remain retrievable even when their salience
        // was too low for long-term episodic consolidation. A sequence key
        // prevents the same experience from being counted twice when it is
        // present in both tiers.
        let mut candidate_traces: Vec<&EpisodicTrace> =
            Vec::with_capacity(self.episodic.len() + self.working.len());
        candidate_traces.extend(self.episodic.iter());
        for trace in &self.working {
            if !self
                .episodic
                .iter()
                .any(|episode| episode.sequence == trace.sequence)
            {
                candidate_traces.push(trace);
            }
        }

        let mut candidates: Vec<(&EpisodicTrace, f32)> = candidate_traces
            .into_iter()
            .filter_map(|trace| {
                let tag_score = jaccard(&tags, &trace.tags);
                if tag_score <= 0.0 {
                    return None;
                }
                let affect_score = affect_similarity(query_affect, trace.affect);
                let outcome_score = (1.0
                    - (query.context.expected_outcome_valence - trace.outcome_valence).abs() * 0.5)
                    .clamp(0.0, 1.0);
                let age = latest_sequence.saturating_sub(trace.sequence) as f32;
                let recency = 0.92_f32.powf(age / 48.0);
                let working_boost = if self
                    .working
                    .iter()
                    .any(|recent| recent.sequence == trace.sequence)
                {
                    0.08
                } else {
                    0.0
                };
                let score = (0.48 * tag_score
                    + 0.18 * affect_score
                    + 0.18 * outcome_score
                    + 0.16 * trace.salience
                    + working_boost)
                    .clamp(0.0, 1.0)
                    * recency
                    * trace.reliability;
                (score.is_finite() && score >= 0.12).then_some((trace, score))
            })
            .collect();
        candidates.sort_by(|(left_trace, left_score), (right_trace, right_score)| {
            right_score
                .total_cmp(left_score)
                .then_with(|| right_trace.sequence.cmp(&left_trace.sequence))
        });
        candidates.truncate(REPLAY_LIMIT);

        let mut result = HippocampalRecall::default();
        let mut total_weight = 0.0_f32;
        let mut outcome = 0.0_f32;
        let mut error = 0.0_f32;
        let mut information = 0.0_f32;
        let mut affect = [0.0_f32; 6];
        let mut confidence_mass = 0.0_f32;

        for (trace, score) in candidates {
            let weight = score.max(0.001);
            total_weight += weight;
            outcome += trace.outcome_valence * weight;
            error += trace.prediction_error * weight;
            information += trace.information_gain * weight;
            confidence_mass += score * trace.reliability;
            for (slot, value) in affect.iter_mut().zip(trace.affect.channels) {
                *slot += value * weight;
            }
            result.replayed_sequences.push(trace.sequence);
            result.replayed_event_ids.push(trace.event_id.clone());
            result.matched_episodes += 1;
        }

        for concept in &self.semantic {
            if tags.binary_search(&concept.tag).is_err() {
                continue;
            }
            let age = latest_sequence.saturating_sub(concept.last_sequence) as f32;
            let recency = 0.95_f32.powf(age / 96.0);
            let weight = (concept.strength * recency * 0.35).max(0.001);
            total_weight += weight;
            outcome += concept.outcome_valence * weight;
            error += (1.0 - concept.prediction_accuracy) * weight;
            information += concept.information_gain * weight;
            confidence_mass += weight * (1.0 - (1.0 - concept.prediction_accuracy) * 0.5);
            for (slot, value) in affect.iter_mut().zip(concept.affect) {
                *slot += value * weight;
            }
            result.matched_concepts += 1;
        }

        if total_weight > f32::EPSILON {
            result.confidence = (1.0 - (-confidence_mass).exp()).clamp(0.0, 1.0);
            result.remembered_outcome_valence = (outcome / total_weight).clamp(-1.0, 1.0);
            result.mean_prediction_error = (error / total_weight).clamp(0.0, 1.0);
            result.prediction_calibration = (1.0 - result.mean_prediction_error).clamp(0.0, 1.0);
            result.mean_information_gain = (information / total_weight).clamp(0.0, 1.0);
            result.reconsolidation_error = ((query.context.expected_outcome_valence
                - result.remembered_outcome_valence)
                .abs()
                * 0.5)
                .clamp(0.0, 1.0);
            result.affect = AffectVector {
                channels: affect.map(|value| (value / total_weight).clamp(0.0, 1.0)),
            };
        }

        self.last_replay_count = result.matched_episodes;
        self.reconsolidation_error = result.reconsolidation_error;
        result
    }

    pub fn snapshot(&self) -> HippocampalSnapshot {
        HippocampalSnapshot {
            working_traces: self.working.len(),
            episodic_traces: self.episodic.len(),
            semantic_concepts: self.semantic.len(),
            last_replay_count: self.last_replay_count,
            mean_salience: self.mean_salience.clamp(0.0, 1.0),
            mean_reliability: if self.episodic.is_empty() {
                0.0
            } else {
                (self
                    .episodic
                    .iter()
                    .map(|trace| trace.reliability)
                    .sum::<f32>()
                    / self.episodic.len() as f32)
                    .clamp(0.0, 1.0)
            },
            reconsolidation_error: self.reconsolidation_error.clamp(0.0, 1.0),
        }
    }
}

fn normalized_tags(tags: &[String]) -> Vec<String> {
    let mut result: Vec<String> = tags
        .iter()
        .map(|tag| tag.trim().to_lowercase())
        .filter(|tag| !tag.is_empty())
        .collect();
    result.sort();
    result.dedup();
    result
}

fn jaccard(left: &[String], right: &[String]) -> f32 {
    if left.is_empty() || right.is_empty() {
        return 0.0;
    }
    let intersection = left
        .iter()
        .filter(|tag| right.binary_search(tag).is_ok())
        .count();
    let union = left.len() + right.len() - intersection;
    if union == 0 {
        0.0
    } else {
        intersection as f32 / union as f32
    }
}

fn affect_similarity(left: AffectVector, right: AffectVector) -> f32 {
    let distance = left
        .channels
        .iter()
        .zip(right.channels.iter())
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / 6.0;
    (1.0 - distance).clamp(0.0, 1.0)
}

fn lerp(start: f32, end: f32, amount: f32) -> f32 {
    let start = if start.is_finite() { start } else { 0.0 };
    let end = if end.is_finite() { end } else { 0.0 };
    let amount = if amount.is_finite() {
        amount.clamp(0.0, 1.0)
    } else {
        0.0
    };
    (start + (end - start) * amount).clamp(0.0, 1.0)
}

fn lerp_signed(start: f32, end: f32, amount: f32) -> f32 {
    (start + (end - start) * amount.clamp(0.0, 1.0)).clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::{ExperienceInput, ExperienceRecord, MemoryRecallStats};
    use pathos::AffectEvent;

    fn input(id: &str, at: u64, tag: &str) -> ExperienceInput {
        ExperienceInput {
            event: AffectEvent {
                event_id: id.into(),
                source: "hippocampus-test".into(),
                occurred_at_ms: at,
                reliability: 0.95,
                novelty: 0.9,
                prediction_error: 0.5,
                goal_relevance: 0.9,
                information_gain: 0.85,
                threat_estimate: 0.1,
                potential_impact: 0.2,
                urgency: 0.1,
                controllability: 0.8,
                progress: 0.5,
                obstruction: 0.2,
                uncertainty: 0.3,
                repetition: 0.0,
                repeated_failure: 0.0,
                outcome_confidence: 0.9,
            },
            context: AppraisalContext {
                expected_outcome_valence: 0.7,
                forecast_confidence: 0.85,
                temporal_proximity: 0.2,
                learnability: 0.8,
                information_gap: 0.7,
                learning_progress: 0.2,
                task_value: 0.9,
            },
            domain_tags: vec![tag.into()],
            actual_outcome_valence: -0.4,
            predicted_risk: 0.2,
            actual_risk: 0.25,
            explored: true,
            verified: true,
            continued_after_obstruction: false,
            replanned: true,
        }
    }

    fn make_record(item: &ExperienceInput, sequence: u64) -> ExperienceRecord {
        ExperienceRecord::from_input(
            item,
            item.context,
            AffectVector::from_channels(EmotionChannels {
                curiosity: 0.7,
                frustration: 0.5,
                alarm: 0.2,
                ..EmotionChannels::ZERO
            }),
            AffectVector::from_channels(EmotionChannels::ZERO),
            MemoryRecallStats::default(),
            sequence,
        )
        .unwrap()
    }

    #[test]
    fn replay_prioritizes_related_high_salience_episodes() {
        let mut memory = HippocampalMemory::default();
        memory.observe_record(&make_record(&input("math-1", 1, "math"), 0));
        memory.observe_record(&make_record(&input("music-2", 2, "music"), 1));
        let query = input("math-3", 3, "math");
        let recalled = memory.replay(
            &query,
            EmotionChannels {
                curiosity: 0.7,
                frustration: 0.5,
                alarm: 0.2,
                ..EmotionChannels::ZERO
            },
        );
        assert_eq!(recalled.matched_episodes, 1);
        assert_eq!(recalled.replayed_event_ids, vec!["math-1"]);
        assert!(recalled.confidence > 0.0);
    }

    #[test]
    fn contradictory_recalled_outcomes_increase_learning_need_without_overriding_context() {
        let mut memory = HippocampalMemory::default();
        memory.observe_record(&make_record(&input("math-1", 1, "math"), 0));
        let query = input("math-2", 2, "math");
        let before = query.context;
        let recall = memory.replay(&query, EmotionChannels::ZERO);
        let after = recall.influence_context(before);
        assert!(after.learnability >= before.learnability);
        assert!(after.information_gap >= before.information_gap);
        assert!(after.expected_outcome_valence < before.expected_outcome_valence);
        assert!(after.expected_outcome_valence > -1.0);
    }

    #[test]
    fn memory_tiers_are_bounded_and_semantic_concepts_accumulate() {
        let mut memory = HippocampalMemory::default();
        for index in 0..200 {
            let item = input(&format!("e{index}"), index, "shared-domain");
            memory.observe_record(&make_record(&item, index));
        }
        let snapshot = memory.snapshot();
        assert_eq!(snapshot.working_traces, WORKING_CAPACITY);
        assert_eq!(snapshot.episodic_traces, EPISODIC_CAPACITY);
        assert_eq!(snapshot.semantic_concepts, 1);
        assert!(snapshot.mean_reliability > 0.9);
    }

    #[test]
    fn empty_memory_has_zero_reliability_confidence() {
        assert_eq!(HippocampalSnapshot::default().mean_reliability, 0.0);
    }

    #[test]
    fn working_memory_retrieves_recent_low_salience_traces() {
        let mut memory = HippocampalMemory::default();
        let mut recent = input("recent-low-salience", 1, "math");
        recent.event.novelty = 0.0;
        recent.event.goal_relevance = 0.0;
        recent.event.information_gain = 0.0;
        recent.event.threat_estimate = 0.0;
        recent.event.potential_impact = 0.0;
        recent.context.expected_outcome_valence = recent.actual_outcome_valence;
        memory.observe_record(&make_record(&recent, 0));

        assert_eq!(memory.snapshot().working_traces, 1);
        assert_eq!(memory.snapshot().episodic_traces, 0);

        let query = input("working-query", 2, "math");
        let recalled = memory.replay(&query, EmotionChannels::ZERO);
        assert_eq!(recalled.matched_episodes, 1);
        assert_eq!(
            recalled.replayed_event_ids,
            vec!["recent-low-salience".to_owned()]
        );
        assert!(recalled.confidence > 0.0);
    }

    #[test]
    fn untagged_queries_do_not_replay_unrelated_experiences() {
        let mut memory = HippocampalMemory::default();
        memory.observe_record(&make_record(&input("e1", 1, "math"), 0));
        let mut query = input("e2", 2, "math");
        query.domain_tags.clear();
        let recalled = memory.replay(&query, EmotionChannels::ZERO);
        assert_eq!(recalled.matched_episodes, 0);
        assert_eq!(recalled.matched_concepts, 0);
        assert_eq!(recalled.confidence, 0.0);
    }
}
