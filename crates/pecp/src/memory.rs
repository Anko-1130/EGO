use pathos::{AppraisalContext, EmotionChannels};

use crate::ledger::{AffectVector, ExperienceInput, ExperienceLedger, MemoryRecallStats};

#[derive(Debug, Clone, PartialEq)]
pub struct RecalledExperience {
    pub sequence: u64,
    pub event_id: String,
    pub similarity: f32,
    pub outcome_valence: f32,
    pub affect: AffectVector,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryRecall {
    pub matches: Vec<RecalledExperience>,
    pub summary: MemoryRecallStats,
    pub mean_information_gain: f32,
    pub mean_prediction_error: f32,
}

impl Default for MemoryRecall {
    fn default() -> Self {
        Self {
            matches: Vec::new(),
            summary: MemoryRecallStats::default(),
            mean_information_gain: 0.0,
            mean_prediction_error: 0.0,
        }
    }
}

impl MemoryRecall {
    /// Memory is a prior, not truth. Its influence is deliberately capped and
    /// blended with the current forecast rather than replacing current evidence.
    pub fn influence_context(&self, mut context: AppraisalContext) -> AppraisalContext {
        let weight = (self.summary.confidence * 0.25).clamp(0.0, 0.20);
        if weight <= 0.0 {
            return context;
        }

        context.expected_outcome_valence = (context.expected_outcome_valence * (1.0 - weight)
            + self.summary.remembered_outcome_valence * weight)
            .clamp(-1.0, 1.0);

        let calibrated_confidence = self.summary.prediction_calibration;
        context.forecast_confidence = (context.forecast_confidence * (1.0 - weight)
            + calibrated_confidence * weight)
            .clamp(0.0, 1.0);

        // Related experience can reduce the estimated knowledge gap. Repeated
        // surprises can also raise learnability without asserting certainty.
        context.information_gap = (context.information_gap * (1.0 - weight * 0.8)).clamp(0.0, 1.0);
        context.learnability =
            (context.learnability + self.mean_prediction_error * weight * 0.5).clamp(0.0, 1.0);
        context.learning_progress = (context.learning_progress * (1.0 - weight * 0.5)
            + self.mean_information_gain * weight * 0.5)
            .clamp(0.0, 1.0);

        context
    }

    pub fn remembered_affect(&self) -> EmotionChannels {
        if self.matches.is_empty() {
            return EmotionChannels::ZERO;
        }
        let total: f32 = self.matches.iter().map(|item| item.similarity).sum();
        if total <= f32::EPSILON {
            return EmotionChannels::ZERO;
        }

        let mut values = [0.0f32; 6];
        for item in &self.matches {
            let weight = item.similarity / total;
            for (index, value) in item.affect.channels.iter().enumerate() {
                values[index] += value * weight;
            }
        }
        AffectVector { channels: values }.to_channels()
    }
}

/// Deterministic, bounded associative recall. It uses domain tags, affect
/// similarity, outcome analogy, and a mild sequence-recency prior.
#[derive(Debug, Clone, Copy)]
pub struct AssociativeMemory {
    pub max_results: usize,
    pub minimum_similarity: f32,
}

impl Default for AssociativeMemory {
    fn default() -> Self {
        Self {
            max_results: 8,
            minimum_similarity: 0.20,
        }
    }
}

impl AssociativeMemory {
    pub fn recall(
        &self,
        ledger: &ExperienceLedger,
        query: &ExperienceInput,
        current_affect: EmotionChannels,
    ) -> MemoryRecall {
        if query.validate().is_err() || ledger.is_empty() {
            return MemoryRecall::default();
        }

        let query_tags = normalized_tags(&query.domain_tags);
        if query_tags.is_empty() {
            return MemoryRecall::default();
        }

        let query_affect = AffectVector::from_channels(current_affect);
        let latest_sequence = ledger.len().saturating_sub(1) as u64;
        let mut candidates = Vec::new();
        let mut weighted_outcome = 0.0;
        let mut weighted_calibration = 0.0;
        let mut weighted_information = 0.0;
        let mut weighted_error = 0.0;
        let mut total_weight = 0.0;
        let mut confidence_mass = 0.0;

        for record in ledger.records() {
            let tag_score = jaccard(&query_tags, record.domain_tags());
            if tag_score <= 0.0 {
                continue;
            }

            let affect_score = affect_similarity(query_affect, record.affect());
            let outcome_score = (1.0_f32
                - (query.context.expected_outcome_valence - record.actual_outcome_valence()).abs()
                    * 0.5)
                .clamp(0.0, 1.0);
            let age = latest_sequence.saturating_sub(record.sequence()) as f32;
            let recency = 0.85f32.powf(age / 16.0);
            let reliability = record.event().reliability;
            let similarity = (0.60 * tag_score + 0.20 * affect_score + 0.20 * outcome_score)
                * recency
                * reliability;

            if !similarity.is_finite() || similarity < self.minimum_similarity.clamp(0.0, 1.0) {
                continue;
            }

            let event = record.event();
            let prediction_error = ((record.effective_predicted_outcome_valence()
                - record.actual_outcome_valence())
                .abs()
                * 0.5)
                    .clamp(0.0, 1.0);
            let weight = similarity.max(0.001);
            total_weight += weight;
            weighted_outcome += record.actual_outcome_valence() * weight;
            weighted_calibration += (1.0 - prediction_error) * weight;
            weighted_information += event.information_gain * weight;
            weighted_error += prediction_error * weight;
            confidence_mass += similarity * reliability;

            candidates.push(RecalledExperience {
                sequence: record.sequence(),
                event_id: record.event_id().to_owned(),
                similarity,
                outcome_valence: record.actual_outcome_valence(),
                affect: record.affect(),
            });
        }

        candidates.sort_by(|left, right| {
            right
                .similarity
                .total_cmp(&left.similarity)
                .then_with(|| right.sequence.cmp(&left.sequence))
        });
        candidates.truncate(self.max_results.clamp(1, 32));

        if total_weight <= f32::EPSILON {
            return MemoryRecall::default();
        }

        let summary = MemoryRecallStats {
            matched_records: candidates.len(),
            confidence: (1.0 - (-confidence_mass).exp()).clamp(0.0, 1.0),
            remembered_outcome_valence: (weighted_outcome / total_weight).clamp(-1.0, 1.0),
            prediction_calibration: (weighted_calibration / total_weight).clamp(0.0, 1.0),
        };

        MemoryRecall {
            matches: candidates,
            summary,
            mean_information_gain: (weighted_information / total_weight).clamp(0.0, 1.0),
            mean_prediction_error: (weighted_error / total_weight).clamp(0.0, 1.0),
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
    let distance: f32 = left
        .channels
        .iter()
        .zip(right.channels.iter())
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / 6.0;
    (1.0 - distance).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::{ExperienceInput, ExperienceLedger, ExperienceRecord, MemoryRecallStats};
    use pathos::{AffectEvent, AppraisalContext};

    fn input(id: &str, outcome: f32, tags: &[&str]) -> ExperienceInput {
        ExperienceInput {
            event: AffectEvent {
                event_id: id.into(),
                source: "test".into(),
                occurred_at_ms: id.trim_start_matches('e').parse().unwrap_or(1),
                reliability: 1.0,
                novelty: 0.8,
                prediction_error: 0.2,
                goal_relevance: 0.9,
                information_gain: 0.7,
                threat_estimate: 0.1,
                potential_impact: 0.2,
                urgency: 0.1,
                controllability: 0.8,
                progress: 0.3,
                obstruction: 0.1,
                uncertainty: 0.3,
                repetition: 0.0,
                repeated_failure: 0.0,
                outcome_confidence: 0.8,
            },
            context: AppraisalContext {
                expected_outcome_valence: 0.2,
                forecast_confidence: 0.8,
                temporal_proximity: 0.2,
                learnability: 0.8,
                information_gap: 0.8,
                learning_progress: 0.2,
                task_value: 0.8,
            },
            domain_tags: tags.iter().map(|tag| (*tag).into()).collect(),
            actual_outcome_valence: outcome,
            predicted_risk: 0.1,
            actual_risk: 0.1,
            explored: true,
            verified: true,
            continued_after_obstruction: false,
            replanned: false,
        }
    }

    fn store(ledger: &mut ExperienceLedger, input: &ExperienceInput, sequence: u64) {
        let affect = AffectVector::from_channels(EmotionChannels {
            curiosity: 0.7,
            satisfaction: 0.2,
            ..EmotionChannels::ZERO
        });
        let record = ExperienceRecord::from_input(
            input,
            input.context,
            affect,
            AffectVector::from_channels(EmotionChannels::ZERO),
            MemoryRecallStats::default(),
            sequence,
        )
        .unwrap();
        ledger.append(record).unwrap();
    }

    #[test]
    fn recall_prefers_related_domain_experiences() {
        let mut ledger = ExperienceLedger::in_memory(20).unwrap();
        store(&mut ledger, &input("e1", 0.8, &["math", "proof"]), 0);
        store(
            &mut ledger,
            &input("e2", -0.8, &["music", "composition"]),
            1,
        );

        let recall = AssociativeMemory::default().recall(
            &ledger,
            &input("e3", 0.0, &["math", "proof"]),
            EmotionChannels {
                curiosity: 0.7,
                satisfaction: 0.2,
                ..EmotionChannels::ZERO
            },
        );

        assert_eq!(recall.summary.matched_records, 1);
        assert_eq!(recall.matches[0].event_id, "e1");
        assert!(recall.summary.confidence > 0.0);
    }

    #[test]
    fn unrelated_or_untagged_queries_do_not_import_random_memory() {
        let mut ledger = ExperienceLedger::in_memory(20).unwrap();
        store(&mut ledger, &input("e1", 0.8, &["math"]), 0);
        let unrelated = AssociativeMemory::default().recall(
            &ledger,
            &input("e2", 0.0, &["gardening"]),
            EmotionChannels::ZERO,
        );
        let untagged = AssociativeMemory::default().recall(
            &ledger,
            &input("e3", 0.0, &[]),
            EmotionChannels::ZERO,
        );
        assert!(unrelated.matches.is_empty());
        assert!(untagged.matches.is_empty());
    }

    #[test]
    fn memory_influence_is_bounded_and_does_not_replace_current_context() {
        let mut ledger = ExperienceLedger::in_memory(20).unwrap();
        for index in 0..8 {
            let item = input(&format!("e{index}"), 0.8, &["physics"]);
            store(&mut ledger, &item, index);
        }

        let mut query = input("e9", -0.8, &["physics"]);
        query.context.expected_outcome_valence = -0.8;
        let recall = AssociativeMemory::default().recall(
            &ledger,
            &query,
            EmotionChannels {
                curiosity: 0.7,
                satisfaction: 0.2,
                ..EmotionChannels::ZERO
            },
        );
        let adjusted = recall.influence_context(query.context);

        assert!(recall.summary.confidence > 0.0);
        assert!(adjusted.expected_outcome_valence > query.context.expected_outcome_valence);
        assert!(adjusted.expected_outcome_valence < 0.0);
        assert!(adjusted.forecast_confidence <= query.context.forecast_confidence + 0.01);
        assert!(adjusted.information_gap <= query.context.information_gap);
    }

    #[test]
    fn empty_memory_has_no_influence() {
        let ledger = ExperienceLedger::in_memory(10).unwrap();
        let query = input("e1", 0.0, &["math"]);
        let recall = AssociativeMemory::default().recall(&ledger, &query, EmotionChannels::ZERO);
        assert_eq!(recall.influence_context(query.context), query.context);
    }
}
