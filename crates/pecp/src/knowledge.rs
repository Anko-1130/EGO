use std::collections::{BTreeMap, VecDeque};

use pathos::{Drive, DriveKind};

use crate::ledger::ExperienceRecord;

const MAX_TRACKED_DOMAINS: usize = 64;
const MAX_UNRESOLVED_SIGNALS: usize = 32;
const MIN_DISCOVERY_SAMPLES: u32 = 3;
const MIN_DISCOVERY_WEIGHT: f64 = 1.5;
const MIN_DIRECTIONAL_MEAN: f64 = 0.25;
const MAX_DISCOVERY_VARIANCE: f64 = 0.55;
const MIN_TEST_SAMPLES: u32 = 3;
const MIN_TEST_WEIGHT: f64 = 1.5;

/// Direction of a descriptive association. It is not a causal claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HypothesisDirection {
    PositiveOutcomeAssociation,
    NegativeOutcomeAssociation,
}

/// Evidence status of a hypothesis after out-of-discovery observations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HypothesisStatus {
    /// A candidate awaiting enough subsequent evidence.
    Candidate,
    /// Subsequent evidence is substantially consistent with the prediction.
    Corroborated,
    /// Subsequent evidence is substantially inconsistent with the prediction.
    Refuted,
    /// Subsequent evidence is mixed or mostly neutral.
    Contested,
}

/// A falsifiable, descriptive hypothesis generated from repeated tagged outcomes.
///
/// The statement is deliberately correlational: domain tags are caller-supplied
/// labels, so this system must not infer causation from their co-occurrence.
#[derive(Debug, Clone, PartialEq)]
pub struct KnowledgeHypothesis {
    pub id: String,
    pub domain_tag: String,
    pub statement: String,
    pub direction: HypothesisDirection,
    /// Fixed prediction learned from the discovery window, in [-1, 1].
    pub expected_valence: f32,
    pub discovery_samples: u32,
    pub verification_samples: u32,
    pub supporting_weight: f32,
    pub contradicting_weight: f32,
    pub neutral_weight: f32,
    pub mean_absolute_error: f32,
    /// Confidence in the current evidence balance, not truth or provenance.
    pub confidence: f32,
    pub status: HypothesisStatus,
}

/// A high prediction-error event retained as an unresolved learning signal.
#[derive(Debug, Clone, PartialEq)]
pub struct UnresolvedObservation {
    pub event_id: String,
    pub domain_tags: Vec<String>,
    pub predicted_valence: f32,
    pub actual_valence: f32,
    pub absolute_error: f32,
    pub evidence_weight: f32,
}

/// An epistemic suggestion combined with the current PATHOS affect-drive signal.
///
/// Suggestions are advisory only. They do not grant permissions or invoke tools.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KnowledgeRecommendation {
    pub drive: DriveKind,
    pub priority: f32,
    pub epistemic_pressure: f32,
    pub affect_drive_intensity: f32,
    pub confidence: f32,
    pub rationale: &'static str,
}

/// Read-only projection of the derived knowledge state.
#[derive(Debug, Clone, PartialEq)]
pub struct KnowledgeSnapshot {
    pub observations: u64,
    pub tracked_domains: usize,
    pub hypothesis_count: usize,
    pub unresolved_count: usize,
    pub hypotheses: Vec<KnowledgeHypothesis>,
    pub unresolved: Vec<UnresolvedObservation>,
    pub recommendations: Vec<KnowledgeRecommendation>,
}

#[derive(Debug, Clone, Default)]
struct DomainStatistics {
    samples: u32,
    total_weight: f64,
    mean_valence: f64,
    weighted_m2: f64,
}

impl DomainStatistics {
    fn observe(&mut self, value: f64, weight: f64) {
        if !weight.is_finite() || weight <= 0.0 || !value.is_finite() {
            return;
        }

        self.samples = self.samples.saturating_add(1);
        let next_weight = self.total_weight + weight;
        let delta = value - self.mean_valence;
        self.mean_valence += delta * weight / next_weight;
        let next_delta = value - self.mean_valence;
        self.weighted_m2 += weight * delta * next_delta;
        self.total_weight = next_weight;
    }

    fn variance(&self) -> f64 {
        if self.total_weight <= f64::EPSILON {
            0.0
        } else {
            (self.weighted_m2 / self.total_weight).max(0.0)
        }
    }
}

/// Bounded, deterministic hypothesis discovery over PECP's immutable experience
/// records. The index is derived state and can always be rebuilt from the ledger.
#[derive(Debug, Clone, Default)]
pub(crate) struct KnowledgeAcquisition {
    observations: u64,
    domains: BTreeMap<String, DomainStatistics>,
    hypotheses: BTreeMap<String, KnowledgeHypothesis>,
    unresolved: VecDeque<UnresolvedObservation>,
}

impl KnowledgeAcquisition {
    pub(crate) fn observe(&mut self, record: &ExperienceRecord) {
        self.observations = self.observations.saturating_add(1);

        let event = record.event();
        let evidence_weight = (event.reliability * event.outcome_confidence).clamp(0.0, 1.0) as f64;
        let predicted = record.effective_predicted_outcome_valence();
        let actual = record.actual_outcome_valence();
        let absolute_error = (predicted - actual).abs();

        // Preserve surprising observations as questions for later investigation.
        // A prediction error is a signal to inspect, not proof that a model is wrong.
        if evidence_weight >= 0.25 && absolute_error >= 0.45 {
            self.unresolved.push_back(UnresolvedObservation {
                event_id: record.event_id().to_owned(),
                domain_tags: record.domain_tags().to_vec(),
                predicted_valence: predicted,
                actual_valence: actual,
                absolute_error,
                evidence_weight: evidence_weight as f32,
            });
            while self.unresolved.len() > MAX_UNRESOLVED_SIGNALS {
                self.unresolved.pop_front();
            }
        }

        if evidence_weight <= f64::EPSILON {
            return;
        }

        for tag in record.domain_tags() {
            // Hypotheses are tested only by observations that arrive after the
            // discovery window. This avoids scoring the discovery data twice.
            if let Some(hypothesis) = self.hypotheses.get_mut(tag) {
                hypothesis.observe_test(actual, evidence_weight);
            }

            if !self.ensure_domain_capacity(tag, evidence_weight) {
                continue;
            }

            let statistics = self.domains.entry(tag.clone()).or_default();
            statistics.observe(actual as f64, evidence_weight);

            if !self.hypotheses.contains_key(tag)
                && statistics.samples >= MIN_DISCOVERY_SAMPLES
                && statistics.total_weight >= MIN_DISCOVERY_WEIGHT
                && statistics.mean_valence.abs() >= MIN_DIRECTIONAL_MEAN
                && statistics.variance() <= MAX_DISCOVERY_VARIANCE
            {
                let mean = statistics.mean_valence.clamp(-1.0, 1.0) as f32;
                let direction = if mean >= 0.0 {
                    HypothesisDirection::PositiveOutcomeAssociation
                } else {
                    HypothesisDirection::NegativeOutcomeAssociation
                };
                let polarity = if mean >= 0.0 { "positive" } else { "negative" };
                let confidence = (1.0 - (-statistics.total_weight / 2.0).exp()) * mean.abs() as f64;

                self.hypotheses.insert(
                    tag.clone(),
                    KnowledgeHypothesis {
                        id: format!("domain-association:{tag}"),
                        domain_tag: tag.clone(),
                        statement: format!(
                            "Experiences tagged '{tag}' tend to have {polarity} outcomes."
                        ),
                        direction,
                        expected_valence: mean,
                        discovery_samples: statistics.samples,
                        verification_samples: 0,
                        supporting_weight: 0.0,
                        contradicting_weight: 0.0,
                        neutral_weight: 0.0,
                        mean_absolute_error: 0.0,
                        confidence: confidence.clamp(0.0, 1.0) as f32,
                        status: HypothesisStatus::Candidate,
                    },
                );
            }
        }
    }

    fn ensure_domain_capacity(&mut self, tag: &str, incoming_weight: f64) -> bool {
        if self.domains.contains_key(tag) {
            return true;
        }
        if self.domains.len() < MAX_TRACKED_DOMAINS {
            self.domains
                .insert(tag.to_owned(), DomainStatistics::default());
            return true;
        }

        let weakest = self
            .domains
            .iter()
            .min_by(|(left_tag, left), (right_tag, right)| {
                left.total_weight
                    .total_cmp(&right.total_weight)
                    .then_with(|| left_tag.cmp(right_tag))
            });

        let Some((weakest_tag, weakest_statistics)) = weakest else {
            return false;
        };
        if incoming_weight <= weakest_statistics.total_weight {
            return false;
        }

        let weakest_tag = weakest_tag.clone();
        self.domains.remove(&weakest_tag);
        self.hypotheses.remove(&weakest_tag);
        self.domains
            .insert(tag.to_owned(), DomainStatistics::default());
        true
    }

    pub(crate) fn snapshot(&self, affect_drives: &[Drive]) -> KnowledgeSnapshot {
        let hypotheses: Vec<_> = self.hypotheses.values().cloned().collect();

        let candidate_count = hypotheses
            .iter()
            .filter(|item| item.status == HypothesisStatus::Candidate)
            .count();
        let contested_count = hypotheses
            .iter()
            .filter(|item| item.status == HypothesisStatus::Contested)
            .count();
        let refuted_count = hypotheses
            .iter()
            .filter(|item| item.status == HypothesisStatus::Refuted)
            .count();
        let corroborated: Vec<_> = hypotheses
            .iter()
            .filter(|item| item.status == HypothesisStatus::Corroborated)
            .collect();

        let unresolved_pressure = (self.unresolved.len() as f32 / 6.0).clamp(0.0, 1.0);
        let verify_pressure = (candidate_count as f32 * 0.24
            + contested_count as f32 * 0.32
            + refuted_count as f32 * 0.12)
            .clamp(0.0, 1.0);
        let replan_pressure =
            (refuted_count as f32 * 0.35 + contested_count as f32 * 0.12).clamp(0.0, 1.0);
        let consolidate_pressure = corroborated
            .iter()
            .map(|item| item.confidence)
            .sum::<f32>()
            .mul_add(0.20, 0.0)
            .clamp(0.0, 1.0);

        let unresolved_confidence = if self.unresolved.is_empty() {
            0.0
        } else {
            self.unresolved
                .iter()
                .map(|item| item.evidence_weight)
                .sum::<f32>()
                / self.unresolved.len() as f32
        };
        let verification_confidence = mean_confidence(hypotheses.iter().filter(|item| {
            matches!(
                item.status,
                HypothesisStatus::Candidate
                    | HypothesisStatus::Contested
                    | HypothesisStatus::Refuted
            )
        }));
        let replan_confidence = mean_confidence(hypotheses.iter().filter(|item| {
            matches!(
                item.status,
                HypothesisStatus::Contested | HypothesisStatus::Refuted
            )
        }));
        let consolidation_confidence = mean_confidence(corroborated.iter().copied());

        let mut recommendations = Vec::new();
        Self::push_recommendation(
            &mut recommendations,
            DriveKind::Explore,
            unresolved_pressure,
            affect_drives,
            unresolved_confidence,
            "High prediction-error observations remain unresolved; acquire discriminating evidence.",
        );
        Self::push_recommendation(
            &mut recommendations,
            DriveKind::Verify,
            verify_pressure,
            affect_drives,
            verification_confidence,
            "Candidate, contested, or refuted hypotheses need independent follow-up tests.",
        );
        Self::push_recommendation(
            &mut recommendations,
            DriveKind::Replan,
            replan_pressure,
            affect_drives,
            replan_confidence,
            "New evidence conflicts with an existing prediction; revise the explanatory model.",
        );
        Self::push_recommendation(
            &mut recommendations,
            DriveKind::Consolidate,
            consolidate_pressure,
            affect_drives,
            consolidation_confidence,
            "Corroborated patterns are ready for cautious knowledge-structure consolidation.",
        );

        recommendations.sort_by(|left, right| {
            right
                .priority
                .total_cmp(&left.priority)
                .then_with(|| drive_order(left.drive).cmp(&drive_order(right.drive)))
        });

        KnowledgeSnapshot {
            observations: self.observations,
            tracked_domains: self.domains.len(),
            hypothesis_count: hypotheses.len(),
            unresolved_count: self.unresolved.len(),
            hypotheses,
            unresolved: self.unresolved.iter().cloned().collect(),
            recommendations,
        }
    }

    fn push_recommendation(
        target: &mut Vec<KnowledgeRecommendation>,
        drive: DriveKind,
        epistemic_pressure: f32,
        affect_drives: &[Drive],
        base_confidence: f32,
        rationale: &'static str,
    ) {
        let pressure = epistemic_pressure.clamp(0.0, 1.0);
        if pressure <= 0.01 {
            return;
        }

        let affect_drive_intensity = affect_drives
            .iter()
            .filter(|item| item.kind == drive)
            .map(|item| item.intensity.clamp(0.0, 1.0))
            .fold(0.0f32, f32::max);
        // Epistemic need remains primary; affect changes priority without
        // suppressing a necessary verification merely because affect is quiet.
        let priority = (pressure * (0.75 + 0.25 * affect_drive_intensity)).clamp(0.0, 1.0);

        target.push(KnowledgeRecommendation {
            drive,
            priority,
            epistemic_pressure: pressure,
            affect_drive_intensity,
            confidence: base_confidence.clamp(0.0, 1.0),
            rationale,
        });
    }
}

impl KnowledgeHypothesis {
    fn observe_test(&mut self, actual_valence: f32, weight: f64) {
        if !weight.is_finite() || weight <= 0.0 {
            return;
        }

        let expected = self.expected_valence as f64;
        let actual = actual_valence as f64;
        let directional_agreement = expected * actual;
        if actual.abs() < 0.15 {
            self.neutral_weight += weight as f32;
        } else if directional_agreement > 0.0 {
            self.supporting_weight += weight as f32;
        } else {
            self.contradicting_weight += weight as f32;
        }

        let previous_weight =
            (self.supporting_weight + self.contradicting_weight + self.neutral_weight) as f64
                - weight;
        let previous_error = self.mean_absolute_error as f64 * previous_weight.max(0.0);
        let next_weight = previous_weight.max(0.0) + weight;
        let next_error = previous_error + (expected - actual).abs() * weight;
        self.mean_absolute_error = (next_error / next_weight).clamp(0.0, 2.0) as f32;
        self.verification_samples = self.verification_samples.saturating_add(1);

        let directional_weight = (self.supporting_weight + self.contradicting_weight) as f64;
        let support_ratio = if directional_weight <= f64::EPSILON {
            0.5
        } else {
            self.supporting_weight as f64 / directional_weight
        };
        let tested_weight = self.supporting_weight as f64
            + self.contradicting_weight as f64
            + self.neutral_weight as f64;
        let evidence_depth = 1.0 - (-tested_weight / 3.0).exp();
        self.confidence =
            (evidence_depth * (2.0 * support_ratio - 1.0).abs()).clamp(0.0, 1.0) as f32;

        self.status =
            if self.verification_samples < MIN_TEST_SAMPLES || tested_weight < MIN_TEST_WEIGHT {
                HypothesisStatus::Candidate
            } else if support_ratio >= 0.75 {
                HypothesisStatus::Corroborated
            } else if support_ratio <= 0.25 {
                HypothesisStatus::Refuted
            } else {
                HypothesisStatus::Contested
            };
    }
}

fn mean_confidence<'a>(items: impl Iterator<Item = &'a KnowledgeHypothesis>) -> f32 {
    let (sum, count) = items.fold((0.0f32, 0usize), |(sum, count), item| {
        (sum + item.confidence.clamp(0.0, 1.0), count + 1)
    });
    if count == 0 {
        0.0
    } else {
        (sum / count as f32).clamp(0.0, 1.0)
    }
}

fn drive_order(drive: DriveKind) -> u8 {
    match drive {
        DriveKind::Protect => 0,
        DriveKind::Verify => 1,
        DriveKind::Replan => 2,
        DriveKind::Explore => 3,
        DriveKind::Prepare => 4,
        DriveKind::Continue => 5,
        DriveKind::SwitchTask => 6,
        DriveKind::Consolidate => 7,
        DriveKind::Repair => 8,
        DriveKind::Care => 9,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::{AffectVector, ExperienceInput, MemoryRecallStats};
    use pathos::{AffectEvent, AppraisalContext, EmotionChannels};

    fn record(
        id: &str,
        sequence: u64,
        tag: &str,
        predicted: f32,
        actual: f32,
        reliability: f32,
        outcome_confidence: f32,
    ) -> ExperienceRecord {
        let input = ExperienceInput {
            event: AffectEvent {
                event_id: id.to_owned(),
                source: "knowledge-test".to_owned(),
                occurred_at_ms: sequence + 1,
                reliability,
                novelty: 0.8,
                prediction_error: (predicted - actual).abs().clamp(0.0, 1.0),
                goal_relevance: 0.8,
                information_gain: 0.8,
                threat_estimate: 0.0,
                potential_impact: 0.0,
                urgency: 0.0,
                controllability: 0.8,
                progress: 0.5,
                obstruction: 0.0,
                uncertainty: 0.4,
                repetition: 0.0,
                repeated_failure: 0.0,
                outcome_confidence,
            },
            context: AppraisalContext {
                expected_outcome_valence: predicted,
                forecast_confidence: 0.8,
                temporal_proximity: 0.2,
                learnability: 0.8,
                information_gap: 0.7,
                learning_progress: 0.2,
                task_value: 0.8,
            },
            domain_tags: vec![tag.to_owned()],
            actual_outcome_valence: actual,
            predicted_risk: 0.1,
            actual_risk: 0.1,
            explored: true,
            verified: true,
            continued_after_obstruction: false,
            replanned: false,
        };
        ExperienceRecord::from_input(
            &input,
            input.context,
            AffectVector::from_channels(EmotionChannels::ZERO),
            AffectVector::from_channels(EmotionChannels::ZERO),
            MemoryRecallStats::default(),
            sequence,
        )
        .unwrap()
    }

    #[test]
    fn repeated_observations_generate_a_bounded_falsifiable_hypothesis() {
        let mut state = KnowledgeAcquisition::default();
        for index in 0..3 {
            state.observe(&record(
                &format!("discover-{index}"),
                index,
                "algebra",
                0.6,
                0.7,
                1.0,
                1.0,
            ));
        }

        let snapshot = state.snapshot(&[]);
        assert_eq!(snapshot.hypothesis_count, 1);
        let hypothesis = &snapshot.hypotheses[0];
        assert_eq!(hypothesis.status, HypothesisStatus::Candidate);
        assert_eq!(
            hypothesis.direction,
            HypothesisDirection::PositiveOutcomeAssociation
        );
        assert_eq!(hypothesis.verification_samples, 0);
    }

    #[test]
    fn independent_follow_up_evidence_can_corroborate_or_refute_a_hypothesis() {
        let mut supported = KnowledgeAcquisition::default();
        let mut refuted = KnowledgeAcquisition::default();
        for index in 0..3 {
            let item = record(
                &format!("seed-{index}"),
                index,
                "planning",
                0.5,
                0.7,
                1.0,
                1.0,
            );
            supported.observe(&item);
            refuted.observe(&item);
        }

        for index in 0..3 {
            supported.observe(&record(
                &format!("support-{index}"),
                index + 3,
                "planning",
                0.6,
                0.8,
                1.0,
                1.0,
            ));
            refuted.observe(&record(
                &format!("refute-{index}"),
                index + 3,
                "planning",
                0.6,
                -0.8,
                1.0,
                1.0,
            ));
        }

        assert_eq!(
            supported.snapshot(&[]).hypotheses[0].status,
            HypothesisStatus::Corroborated
        );
        assert_eq!(
            refuted.snapshot(&[]).hypotheses[0].status,
            HypothesisStatus::Refuted
        );
    }

    #[test]
    fn zero_reliability_or_zero_outcome_confidence_cannot_create_knowledge() {
        let mut state = KnowledgeAcquisition::default();
        for index in 0..8 {
            state.observe(&record(
                &format!("untrusted-{index}"),
                index,
                "untrusted-domain",
                -0.8,
                0.9,
                if index % 2 == 0 { 0.0 } else { 1.0 },
                if index % 2 == 0 { 1.0 } else { 0.0 },
            ));
        }

        let snapshot = state.snapshot(&[]);
        assert_eq!(snapshot.hypothesis_count, 0);
        assert_eq!(snapshot.tracked_domains, 0);
    }

    #[test]
    fn large_prediction_errors_are_preserved_as_unresolved_questions() {
        let mut state = KnowledgeAcquisition::default();
        state.observe(&record("surprise", 0, "physics", -0.9, 0.9, 1.0, 1.0));
        let snapshot = state.snapshot(&[]);
        assert_eq!(snapshot.unresolved_count, 1);
        assert_eq!(snapshot.unresolved[0].event_id, "surprise");
        assert!(snapshot
            .recommendations
            .iter()
            .any(|item| { item.drive == DriveKind::Explore && item.priority > 0.0 }));
    }

    #[test]
    fn affect_drives_modulate_but_do_not_suppress_epistemic_priority() {
        let mut state = KnowledgeAcquisition::default();
        state.observe(&record("surprise", 0, "physics", -0.9, 0.9, 1.0, 1.0));
        let quiet = state.snapshot(&[]);
        let active = state.snapshot(&[Drive {
            kind: DriveKind::Explore,
            intensity: 1.0,
            confidence: 1.0,
            priority: 1.0,
            reason_codes: Vec::new(),
            origin_event_ids: Vec::new(),
            expires_at_ms: 10,
        }]);
        let quiet_priority = quiet.recommendations[0].priority;
        let active_priority = active.recommendations[0].priority;
        assert!(active_priority > quiet_priority);
        assert!(quiet_priority > 0.0);
    }

    #[test]
    fn derived_knowledge_is_deterministic_and_bounded() {
        let mut first = KnowledgeAcquisition::default();
        let mut second = KnowledgeAcquisition::default();
        for index in 0..100 {
            let tag = format!("domain-{index}");
            let item = record(&format!("event-{index}"), index, &tag, 0.0, 0.7, 1.0, 1.0);
            first.observe(&item);
            second.observe(&item);
        }

        let a = first.snapshot(&[]);
        let b = second.snapshot(&[]);
        assert_eq!(a, b);
        assert!(a.tracked_domains <= MAX_TRACKED_DOMAINS);
        assert!(a.hypothesis_count <= MAX_TRACKED_DOMAINS);
        assert!(a.unresolved_count <= MAX_UNRESOLVED_SIGNALS);
    }
}
