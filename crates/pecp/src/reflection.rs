use std::collections::HashSet;

use pathos::{EmotionChannels, PersonalityTraits};

use crate::ledger::ExperienceRecord;

/// Evidence-based but deliberately conservative estimate of EGO's recent
/// behavioral tendencies. It is not inferred from a single emotional episode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelfAssessment {
    pub sample_count: usize,
    pub evidence_confidence: f32,
    pub mean_prediction_error: f32,
    pub risk_calibration: f32,
    /// Mean absolute difference between forecast confidence and normalized outcome agreement.
    pub confidence_calibration_error: f32,
    /// Mean squared forecast error against normalized outcome agreement in [0, 1].
    pub brier_score: f32,
    /// Five-bin expected calibration error over confidence bands.
    pub expected_calibration_error: f32,
    /// Positive = systematic overconfidence; negative = underconfidence.
    pub confidence_bias: f32,
    pub outcome_accuracy: f32,
    pub metacognitive_confidence: f32,
    pub learning_gain: f32,
    pub goal_progress: f32,
    pub estimated_personality: PersonalityTraits,
    pub baseline_feedback: EmotionChannels,
    pub ready_for_consolidation: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct SelfReflection {
    pub window_size: usize,
    pub minimum_samples: usize,
}

impl Default for SelfReflection {
    fn default() -> Self {
        Self {
            window_size: 32,
            minimum_samples: 8,
        }
    }
}

impl SelfReflection {
    pub fn evaluate(&self, records: &[ExperienceRecord]) -> SelfAssessment {
        let window_size = self.window_size.clamp(1, 128);
        let minimum_samples = self.minimum_samples.clamp(2, 128);
        let start = records.len().saturating_sub(window_size);
        let window = &records[start..];
        let sample_count = window.len();

        if sample_count == 0 {
            return SelfAssessment {
                sample_count: 0,
                evidence_confidence: 0.0,
                mean_prediction_error: 0.0,
                risk_calibration: 0.5,
                confidence_calibration_error: 0.0,
                brier_score: 0.0,
                expected_calibration_error: 0.0,
                confidence_bias: 0.0,
                outcome_accuracy: 0.5,
                metacognitive_confidence: 0.0,
                learning_gain: 0.0,
                goal_progress: 0.0,
                estimated_personality: PersonalityTraits::ego_seed(),
                baseline_feedback: EmotionChannels::ZERO,
                ready_for_consolidation: false,
            };
        }

        let mut reliability_sum = 0.0;
        let mut prediction_error_sum = 0.0;
        let mut risk_calibration_sum = 0.0;
        let mut confidence_error_sum = 0.0;
        let mut brier_score_sum = 0.0;
        let mut confidence_bias_sum = 0.0;
        const CALIBRATION_BINS: usize = 5;
        let mut calibration_counts = [0usize; CALIBRATION_BINS];
        let mut calibration_confidence_sums = [0.0f32; CALIBRATION_BINS];
        let mut calibration_accuracy_sums = [0.0f32; CALIBRATION_BINS];
        let mut outcome_accuracy_sum = 0.0;
        let mut learning_gain_sum = 0.0;
        let mut progress_sum = 0.0;

        let mut openness_sum = 0.0;
        let mut persistence_sum = 0.0;
        let mut caution_sum = 0.0;
        let mut deliberation_sum = 0.0;
        let mut frustration_tolerance_sum = 0.0;
        let mut reactivity_sum = 0.0;

        let mut feedback = [0.0f32; 6];
        let mut tag_coverage = HashSet::new();

        for record in window {
            let event = record.event();
            let prediction_error = ((record.effective_predicted_outcome_valence()
                - record.actual_outcome_valence())
            .abs()
                * 0.5)
                .clamp(0.0, 1.0);
            let risk_error = (record.predicted_risk() - record.actual_risk()).abs();
            let risk_calibration = (1.0 - risk_error).clamp(0.0, 1.0);
            let forecast_confidence = record.effective_forecast_confidence().clamp(0.0, 1.0);
            // The target is a bounded outcome-agreement proxy derived from recorded
            // prediction error, not an independently adjudicated binary truth label.
            let outcome_accuracy = (1.0 - prediction_error).clamp(0.0, 1.0);
            let confidence_bias = forecast_confidence - outcome_accuracy;
            let confidence_error = confidence_bias.abs();
            let brier_error = confidence_bias * confidence_bias;
            let calibration_bin = ((forecast_confidence * CALIBRATION_BINS as f32).floor()
                as usize)
                .min(CALIBRATION_BINS - 1);
            let learning_gain =
                (event.novelty * event.information_gain * (0.35 + 0.65 * prediction_error))
                    .clamp(0.0, 1.0);

            reliability_sum += event.reliability;
            prediction_error_sum += prediction_error;
            risk_calibration_sum += risk_calibration;
            confidence_error_sum += confidence_error;
            brier_score_sum += brier_error;
            confidence_bias_sum += confidence_bias;
            calibration_counts[calibration_bin] += 1;
            calibration_confidence_sums[calibration_bin] += forecast_confidence;
            calibration_accuracy_sums[calibration_bin] += outcome_accuracy;
            outcome_accuracy_sum += outcome_accuracy;
            learning_gain_sum += learning_gain;
            progress_sum += event.progress;

            let exploration = if record.explored() {
                event.novelty * event.information_gain
            } else {
                0.0
            };
            openness_sum += exploration;

            let persistence = if event.obstruction >= 0.25 {
                if record.continued_after_obstruction() {
                    0.95
                } else if record.replanned() {
                    0.78
                } else {
                    0.18
                }
            } else {
                0.35 + 0.55 * event.progress
            };
            persistence_sum += persistence;

            let risk_salient = record.predicted_risk() >= 0.25 || record.actual_risk() >= 0.25;
            caution_sum += if risk_salient {
                if record.verified() {
                    0.95
                } else {
                    0.15
                }
            } else if record.verified() {
                0.62
            } else {
                0.38
            };

            let uncertainty_salient =
                event.uncertainty >= 0.35 || prediction_error >= 0.20 || risk_error >= 0.20;
            deliberation_sum += if uncertainty_salient {
                if record.verified() || record.replanned() {
                    0.95
                } else {
                    0.18
                }
            } else if record.verified() {
                0.62
            } else {
                0.42
            };

            let frustration_response = if event.obstruction >= 0.25 {
                if record.continued_after_obstruction() {
                    0.95
                } else if record.replanned() {
                    0.80
                } else {
                    0.12
                }
            } else {
                0.50
            };
            frustration_tolerance_sum += frustration_response;

            let affect = record.affect().channels;
            let affect_activation =
                (affect[0] + affect[1] + affect[2] + affect[3] + affect[5]) / 5.0;
            let stimulus_salience =
                (event.novelty + event.obstruction + record.actual_risk()).max(0.1) / 3.0;
            reactivity_sum += (affect_activation / stimulus_salience.max(0.1)).clamp(0.0, 1.0);

            let outcome_positive = ((record.actual_outcome_valence() + 1.0) * 0.5).clamp(0.0, 1.0);
            feedback[0] += learning_gain * 0.45;
            feedback[1] += (event.repetition * (1.0 - event.progress) * (1.0 - event.novelty))
                .clamp(0.0, 1.0)
                * 0.45;
            feedback[2] += record.actual_risk();
            feedback[3] += (event.obstruction
                * (1.0 - event.progress)
                * if record.continued_after_obstruction() || record.replanned() {
                    0.45
                } else {
                    0.9
                })
            .clamp(0.0, 1.0);
            feedback[4] += event.progress * outcome_positive;
            feedback[5] += record.effective_forecast_confidence()
                * record.effective_predicted_outcome_valence().abs();

            for tag in record.domain_tags() {
                tag_coverage.insert(tag.as_str());
            }
        }

        let count = sample_count as f32;
        let mean_reliability = (reliability_sum / count).clamp(0.0, 1.0);
        let count_confidence = (sample_count as f32 / minimum_samples as f32).clamp(0.0, 1.0);
        let domain_confidence = (tag_coverage.len() as f32 / 3.0).clamp(0.65, 1.0);
        let evidence_confidence =
            (count_confidence * mean_reliability * domain_confidence).clamp(0.0, 1.0);

        let estimated_personality = PersonalityTraits {
            openness: (0.25 + 0.75 * openness_sum / count).clamp(0.0, 1.0),
            persistence: (0.18 + 0.78 * persistence_sum / count).clamp(0.0, 1.0),
            caution: (0.18 + 0.78 * caution_sum / count).clamp(0.0, 1.0),
            deliberation: (0.18 + 0.78 * deliberation_sum / count).clamp(0.0, 1.0),
            frustration_tolerance: (0.15 + 0.82 * frustration_tolerance_sum / count)
                .clamp(0.0, 1.0),
            emotional_reactivity: (0.15 + 0.82 * reactivity_sum / count).clamp(0.0, 1.0),
        };

        let baseline_feedback = EmotionChannels {
            curiosity: (feedback[0] / count).clamp(0.0, 1.0),
            boredom: (feedback[1] / count).clamp(0.0, 1.0),
            alarm: (feedback[2] / count).clamp(0.0, 1.0),
            frustration: (feedback[3] / count).clamp(0.0, 1.0),
            satisfaction: (feedback[4] / count).clamp(0.0, 1.0),
            anticipation: (feedback[5] / count).clamp(0.0, 1.0),
        };

        let confidence_calibration_error = (confidence_error_sum / count).clamp(0.0, 1.0);
        let brier_score = (brier_score_sum / count).clamp(0.0, 1.0);
        let expected_calibration_error = calibration_counts
            .iter()
            .zip(calibration_confidence_sums.iter())
            .zip(calibration_accuracy_sums.iter())
            .filter(|((bin_count, _), _)| **bin_count > 0)
            .map(|((bin_count, confidence_sum), accuracy_sum)| {
                let bin_count = *bin_count as f32;
                (bin_count / count)
                    * ((confidence_sum / bin_count) - (accuracy_sum / bin_count)).abs()
            })
            .sum::<f32>()
            .clamp(0.0, 1.0);
        SelfAssessment {
            sample_count,
            evidence_confidence,
            mean_prediction_error: (prediction_error_sum / count).clamp(0.0, 1.0),
            risk_calibration: (risk_calibration_sum / count).clamp(0.0, 1.0),
            confidence_calibration_error,
            brier_score,
            expected_calibration_error,
            confidence_bias: (confidence_bias_sum / count).clamp(-1.0, 1.0),
            outcome_accuracy: (outcome_accuracy_sum / count).clamp(0.0, 1.0),
            metacognitive_confidence: (evidence_confidence * (1.0 - confidence_calibration_error))
                .clamp(0.0, 1.0),
            learning_gain: (learning_gain_sum / count).clamp(0.0, 1.0),
            goal_progress: (progress_sum / count).clamp(0.0, 1.0),
            estimated_personality,
            baseline_feedback,
            ready_for_consolidation: sample_count >= minimum_samples && evidence_confidence >= 0.6,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::{
        AffectVector, ExperienceInput, ExperienceLedger, ExperienceRecord, MemoryRecallStats,
    };
    use pathos::{AffectEvent, AppraisalContext};

    fn input(id: &str, index: u64) -> ExperienceInput {
        ExperienceInput {
            event: AffectEvent {
                event_id: id.into(),
                source: "reflection-test".into(),
                occurred_at_ms: index,
                reliability: 1.0,
                novelty: 0.9,
                prediction_error: 0.1,
                goal_relevance: 0.9,
                information_gain: 0.9,
                threat_estimate: 0.2,
                potential_impact: 0.2,
                urgency: 0.2,
                controllability: 0.8,
                progress: 0.75,
                obstruction: 0.8,
                uncertainty: 0.5,
                repetition: 0.2,
                repeated_failure: 0.2,
                outcome_confidence: 0.9,
            },
            context: AppraisalContext {
                expected_outcome_valence: 0.6,
                forecast_confidence: 0.8,
                temporal_proximity: 0.2,
                learnability: 0.8,
                information_gap: 0.7,
                learning_progress: 0.5,
                task_value: 0.9,
            },
            domain_tags: vec!["problem-solving".into(), "reasoning".into()],
            actual_outcome_valence: 0.8,
            predicted_risk: 0.2,
            actual_risk: 0.2,
            explored: true,
            verified: true,
            continued_after_obstruction: true,
            replanned: true,
        }
    }

    fn make_record(input: &ExperienceInput, sequence: u64) -> ExperienceRecord {
        ExperienceRecord::from_input(
            input,
            input.context,
            AffectVector::from_channels(EmotionChannels {
                curiosity: 0.8,
                satisfaction: 0.6,
                anticipation: 0.4,
                ..EmotionChannels::ZERO
            }),
            AffectVector::from_channels(EmotionChannels::ZERO),
            MemoryRecallStats::default(),
            sequence,
        )
        .unwrap()
    }

    #[test]
    fn reflection_waits_for_sufficient_reliable_experience() {
        let input = input("one", 1);
        let records = [make_record(&input, 0)];
        let assessment = SelfReflection::default().evaluate(&records);
        assert!(!assessment.ready_for_consolidation);
        assert_eq!(assessment.sample_count, 1);
    }

    #[test]
    fn repeated_evidence_forms_a_behavioral_personality_estimate() {
        let mut ledger = ExperienceLedger::in_memory(20).unwrap();
        for index in 0..12 {
            let item = input(&format!("e{index}"), index);
            ledger.append(make_record(&item, index)).unwrap();
        }
        let records: Vec<_> = ledger.records().cloned().collect();
        let assessment = SelfReflection::default().evaluate(&records);
        assert!(assessment.ready_for_consolidation);
        assert!(assessment.estimated_personality.openness > 0.7);
        assert!(assessment.estimated_personality.persistence > 0.8);
        assert!(assessment.estimated_personality.deliberation > 0.7);
        assert!(assessment.learning_gain > 0.0);
    }

    #[test]
    fn one_off_emotional_spike_does_not_define_personality() {
        let mut ledger = ExperienceLedger::in_memory(20).unwrap();
        for index in 0..7 {
            let mut item = input(&format!("e{index}"), index);
            item.event.obstruction = 0.0;
            item.continued_after_obstruction = false;
            item.replanned = false;
            ledger.append(make_record(&item, index)).unwrap();
        }
        let mut spike = input("spike", 7);
        spike.event.threat_estimate = 1.0;
        spike.event.potential_impact = 1.0;
        spike.actual_risk = 1.0;
        spike.verified = false;
        ledger.append(make_record(&spike, 7)).unwrap();

        let records: Vec<_> = ledger.records().cloned().collect();
        let assessment = SelfReflection::default().evaluate(&records);
        assert!(assessment.ready_for_consolidation);
        assert!(assessment.sample_count >= 8);
        assert!(assessment.estimated_personality.caution < 0.85);
    }

    #[test]
    fn reflection_distinguishes_overconfidence_from_underconfidence() {
        let mut confident_but_wrong = input("overconfident", 1);
        confident_but_wrong.context.forecast_confidence = 0.98;
        confident_but_wrong.context.expected_outcome_valence = 0.9;
        confident_but_wrong.actual_outcome_valence = -0.9;
        let over = SelfReflection::default().evaluate(&[make_record(&confident_but_wrong, 0)]);
        assert!(over.confidence_bias > 0.0);
        assert!(over.confidence_calibration_error > 0.5);
        assert!(over.brier_score > 0.25);
        assert!(over.expected_calibration_error > 0.5);
        assert!(over.metacognitive_confidence < over.evidence_confidence);

        let mut uncertain_but_right = input("underconfident", 2);
        uncertain_but_right.context.forecast_confidence = 0.1;
        uncertain_but_right.context.expected_outcome_valence = 0.8;
        uncertain_but_right.actual_outcome_valence = 0.8;
        let under = SelfReflection::default().evaluate(&[make_record(&uncertain_but_right, 0)]);
        assert!(under.confidence_bias < 0.0);
        assert!(under.outcome_accuracy > over.outcome_accuracy);
        assert!(under.brier_score > 0.25);
        assert!(under.expected_calibration_error > 0.5);
    }

    #[test]
    fn empty_history_returns_a_safe_non_committal_assessment() {
        let assessment = SelfReflection::default().evaluate(&[]);
        assert!(!assessment.ready_for_consolidation);
        assert_eq!(assessment.evidence_confidence, 0.0);
        assert_eq!(
            assessment.estimated_personality,
            PersonalityTraits::ego_seed()
        );
    }
}
