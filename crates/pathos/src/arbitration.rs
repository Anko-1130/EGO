use crate::drive::{Drive, DriveKind};

/// Configuration for deterministic drive conflict resolution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArbitrationConfig {
    /// Minimum score for an ordinary action drive to become primary.
    pub minimum_primary_score: f32,
    /// Verification is emitted as a concurrent guard at or above this score.
    pub verify_threshold: f32,
    /// Protection overrides ordinary action selection at or above this score.
    pub protect_threshold: f32,
    /// A challenger must exceed the current primary by this amount to switch early.
    pub switch_margin: f32,
    /// Minimum time between non-emergency primary changes.
    pub minimum_dwell_ms: u64,
}

impl Default for ArbitrationConfig {
    fn default() -> Self {
        Self {
            minimum_primary_score: 0.03,
            verify_threshold: 0.12,
            protect_threshold: 0.20,
            switch_margin: 0.08,
            minimum_dwell_ms: 750,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArbitrationRole {
    Primary,
    Guard,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriveScore {
    pub kind: DriveKind,
    pub score: f32,
    pub expires_at_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriveSelection {
    pub kind: DriveKind,
    pub role: ArbitrationRole,
    pub score: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ArbitrationResult {
    /// Primary is the selected action direction. Verify / Protect may also
    /// appear as guards when they must run concurrently with that direction.
    pub primary: Option<DriveKind>,
    /// The first item is always the primary; remaining items are guards.
    pub selected: Vec<DriveSelection>,
    /// Unique, unexpired drives sorted by descending score and stable tie-break.
    pub scores: Vec<DriveScore>,
    pub switched: bool,
    pub evaluated_at_ms: u64,
}

/// Stateful, deterministic arbitration with bounded hysteresis.
///
/// This component chooses intent only. It does not execute actions, allocate
/// compute, or override PECP / Scheduler safety constraints.
#[derive(Debug, Clone)]
pub struct DriveArbitrator {
    config: ArbitrationConfig,
    current_primary: Option<DriveKind>,
    last_switch_at_ms: Option<u64>,
}

impl Default for DriveArbitrator {
    fn default() -> Self {
        Self::new(ArbitrationConfig::default())
    }
}

impl DriveArbitrator {
    pub fn new(config: ArbitrationConfig) -> Self {
        Self {
            config: ArbitrationConfig {
                minimum_primary_score: finite_unit(config.minimum_primary_score),
                verify_threshold: finite_unit(config.verify_threshold),
                protect_threshold: finite_unit(config.protect_threshold),
                switch_margin: finite_unit(config.switch_margin),
                minimum_dwell_ms: config.minimum_dwell_ms.min(300_000),
            },
            current_primary: None,
            last_switch_at_ms: None,
        }
    }

    pub fn current_primary(&self) -> Option<DriveKind> {
        self.current_primary
    }

    pub fn arbitrate(&mut self, drives: &[Drive], now_ms: u64) -> ArbitrationResult {
        let mut scores: Vec<DriveScore> = Vec::with_capacity(10);

        // DriveKind is a closed ten-value enum. Keep only the strongest
        // unexpired instance of each kind, even if a caller supplies duplicates.
        for drive in drives {
            if drive.expires_at_ms <= now_ms {
                continue;
            }

            let score = drive_score(drive);
            if let Some(existing) = scores.iter_mut().find(|item| item.kind == drive.kind) {
                if score > existing.score {
                    existing.score = score;
                    existing.expires_at_ms = drive.expires_at_ms;
                }
            } else {
                scores.push(DriveScore {
                    kind: drive.kind,
                    score,
                    expires_at_ms: drive.expires_at_ms,
                });
            }
        }

        scores.sort_by(|left, right| {
            right
                .score
                .partial_cmp(&left.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| tie_rank(left.kind).cmp(&tie_rank(right.kind)))
        });

        let protect = score_for(&scores, DriveKind::Protect);
        let verify = score_for(&scores, DriveKind::Verify);
        let protect_active = protect
            .map(|score| score >= self.config.protect_threshold)
            .unwrap_or(false);
        let verify_active = verify
            .map(|score| score >= self.config.verify_threshold)
            .unwrap_or(false);

        let previous_primary = self.current_primary;
        let mut selected = Vec::with_capacity(2);

        if protect_active {
            // A protection request bypasses dwell and ordinary action drives.
            let score = protect.unwrap_or(0.0);
            self.set_primary(Some(DriveKind::Protect), now_ms);
            selected.push(DriveSelection {
                kind: DriveKind::Protect,
                role: ArbitrationRole::Primary,
                score,
            });
            if verify_active {
                selected.push(DriveSelection {
                    kind: DriveKind::Verify,
                    role: ArbitrationRole::Guard,
                    score: verify.unwrap_or(0.0),
                });
            }
        } else {
            let best = best_action(&scores, self.config.minimum_primary_score);
            let current_score = self
                .current_primary
                .and_then(|kind| score_for(&scores, kind))
                .filter(|score| {
                    *score >= self.config.minimum_primary_score
                        && is_action_drive(self.current_primary.unwrap())
                });

            let chosen = if best.is_none() && verify_active {
                Some(DriveKind::Verify)
            } else {
                self.choose_primary(best, current_score, now_ms)
            };

            // Protect is handled above and never enters ordinary hysteresis.
            self.set_primary(chosen, now_ms);

            if let Some(kind) = self.current_primary {
                if let Some(score) = score_for(&scores, kind) {
                    selected.push(DriveSelection {
                        kind,
                        role: ArbitrationRole::Primary,
                        score,
                    });
                }
            }

            if verify_active && self.current_primary != Some(DriveKind::Verify) {
                selected.push(DriveSelection {
                    kind: DriveKind::Verify,
                    role: ArbitrationRole::Guard,
                    score: verify.unwrap_or(0.0),
                });
            }
        }

        let primary = selected
            .iter()
            .find(|item| item.role == ArbitrationRole::Primary)
            .map(|item| item.kind);

        ArbitrationResult {
            primary,
            selected,
            scores,
            switched: previous_primary != self.current_primary,
            evaluated_at_ms: now_ms,
        }
    }

    fn choose_primary(
        &self,
        best: Option<(DriveKind, f32)>,
        current_score: Option<f32>,
        now_ms: u64,
    ) -> Option<DriveKind> {
        let (best_kind, best_score) = best?;

        let Some(current_kind) = self.current_primary else {
            return Some(best_kind);
        };

        if !is_action_drive(current_kind) {
            return Some(best_kind);
        }

        let Some(current_score) = current_score else {
            // Missing / expired current intent must never be held by hysteresis.
            return Some(best_kind);
        };

        if best_kind == current_kind {
            return Some(current_kind);
        }

        if best_score >= current_score + self.config.switch_margin {
            return Some(best_kind);
        }

        let dwell_elapsed = self
            .last_switch_at_ms
            .map(|last| now_ms.saturating_sub(last) >= self.config.minimum_dwell_ms)
            .unwrap_or(true);

        if dwell_elapsed {
            Some(best_kind)
        } else {
            Some(current_kind)
        }
    }

    fn set_primary(&mut self, next: Option<DriveKind>, now_ms: u64) {
        if self.current_primary != next {
            self.current_primary = next;
            self.last_switch_at_ms = Some(now_ms);
        }
    }
}

fn drive_score(drive: &Drive) -> f32 {
    // DriveGenerator already scales priority by intensity; multiplying by
    // intensity again would unintentionally square the intensity signal.
    let confidence_factor = 0.75 + 0.25 * finite_unit(drive.confidence);
    finite_unit(drive.priority) * confidence_factor
}

fn score_for(scores: &[DriveScore], kind: DriveKind) -> Option<f32> {
    scores
        .iter()
        .find(|item| item.kind == kind)
        .map(|item| item.score)
}

fn best_action(scores: &[DriveScore], minimum: f32) -> Option<(DriveKind, f32)> {
    scores
        .iter()
        .filter(|item| is_action_drive(item.kind) && item.score >= minimum)
        .max_by(|left, right| {
            left.score
                .partial_cmp(&right.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| tie_rank(right.kind).cmp(&tie_rank(left.kind)))
        })
        .map(|item| (item.kind, item.score))
}

fn is_action_drive(kind: DriveKind) -> bool {
    matches!(
        kind,
        DriveKind::Explore
            | DriveKind::Continue
            | DriveKind::Prepare
            | DriveKind::SwitchTask
            | DriveKind::Replan
            | DriveKind::Consolidate
            | DriveKind::Repair
            | DriveKind::Care
    )
}

fn tie_rank(kind: DriveKind) -> u8 {
    match kind {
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

fn finite_unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drive(kind: DriveKind, intensity: f32, priority: f32, expires_at_ms: u64) -> Drive {
        Drive {
            kind,
            intensity,
            confidence: 1.0,
            priority,
            reason_codes: Vec::new(),
            origin_event_ids: Vec::new(),
            expires_at_ms,
        }
    }

    #[test]
    fn highest_scoring_action_becomes_primary() {
        let mut arbitrator = DriveArbitrator::default();
        let result = arbitrator.arbitrate(
            &[
                drive(DriveKind::Explore, 0.8, 0.52, 10_000),
                drive(DriveKind::Continue, 0.7, 0.385, 10_000),
            ],
            100,
        );

        assert_eq!(result.primary, Some(DriveKind::Explore));
        assert_eq!(result.selected[0].role, ArbitrationRole::Primary);
    }

    #[test]
    fn protect_overrides_action_and_verify_runs_as_guard() {
        let mut arbitrator = DriveArbitrator::default();
        let result = arbitrator.arbitrate(
            &[
                drive(DriveKind::Explore, 1.0, 0.65, 10_000),
                drive(DriveKind::Protect, 0.9, 0.9, 10_000),
                drive(DriveKind::Verify, 0.8, 0.72, 10_000),
            ],
            100,
        );

        assert_eq!(result.primary, Some(DriveKind::Protect));
        assert_eq!(result.selected.len(), 2);
        assert_eq!(result.selected[1].kind, DriveKind::Verify);
        assert_eq!(result.selected[1].role, ArbitrationRole::Guard);
    }

    #[test]
    fn verification_can_run_alongside_an_action() {
        let mut arbitrator = DriveArbitrator::default();
        let result = arbitrator.arbitrate(
            &[
                drive(DriveKind::Explore, 0.8, 0.52, 10_000),
                drive(DriveKind::Verify, 0.5, 0.45, 10_000),
            ],
            100,
        );

        assert_eq!(result.primary, Some(DriveKind::Explore));
        assert!(result
            .selected
            .iter()
            .any(|item| item.kind == DriveKind::Verify && item.role == ArbitrationRole::Guard));
    }

    #[test]
    fn expired_drives_are_never_selected() {
        let mut arbitrator = DriveArbitrator::default();
        let result = arbitrator.arbitrate(&[drive(DriveKind::Explore, 1.0, 0.65, 100)], 100);

        assert!(result.selected.is_empty());
        assert_eq!(result.primary, None);
        assert!(result.scores.is_empty());
    }

    #[test]
    fn switch_margin_prevents_small_fluctuations_from_flapping() {
        let mut arbitrator = DriveArbitrator::default();
        arbitrator.arbitrate(&[drive(DriveKind::Explore, 0.8, 0.52, 10_000)], 100);
        let result = arbitrator.arbitrate(
            &[
                drive(DriveKind::Explore, 0.8, 0.52, 10_000),
                drive(DriveKind::Continue, 0.82, 0.533, 10_000),
            ],
            200,
        );

        assert_eq!(result.primary, Some(DriveKind::Explore));
        assert!(!result.switched);
    }

    #[test]
    fn strong_challenger_can_switch_before_dwell_expires() {
        let mut arbitrator = DriveArbitrator::default();
        arbitrator.arbitrate(&[drive(DriveKind::Explore, 0.5, 0.325, 10_000)], 100);
        let result = arbitrator.arbitrate(
            &[
                drive(DriveKind::Explore, 0.5, 0.325, 10_000),
                drive(DriveKind::Replan, 1.0, 0.75, 10_000),
            ],
            200,
        );

        assert_eq!(result.primary, Some(DriveKind::Replan));
        assert!(result.switched);
    }

    #[test]
    fn protect_bypasses_dwell_immediately() {
        let mut arbitrator = DriveArbitrator::default();
        arbitrator.arbitrate(&[drive(DriveKind::Explore, 0.8, 0.52, 10_000)], 100);
        let result = arbitrator.arbitrate(
            &[
                drive(DriveKind::Explore, 0.8, 0.52, 10_000),
                drive(DriveKind::Protect, 0.9, 0.9, 10_000),
            ],
            200,
        );

        assert_eq!(result.primary, Some(DriveKind::Protect));
        assert!(result.switched);
    }

    #[test]
    fn duplicate_drive_kinds_collapse_to_strongest_unexpired_instance() {
        let mut arbitrator = DriveArbitrator::default();
        let result = arbitrator.arbitrate(
            &[
                drive(DriveKind::Explore, 0.3, 0.195, 10_000),
                drive(DriveKind::Explore, 0.9, 0.585, 10_000),
            ],
            100,
        );

        assert_eq!(result.scores.len(), 1);
        assert_eq!(result.primary, Some(DriveKind::Explore));
    }

    #[test]
    fn non_finite_scores_are_safely_clamped() {
        let mut arbitrator = DriveArbitrator::default();
        let result = arbitrator.arbitrate(
            &[drive(DriveKind::Explore, f32::NAN, f32::INFINITY, 10_000)],
            100,
        );

        assert!(result.selected.is_empty());
        assert!(result.scores[0].score.is_finite());
        assert_eq!(result.scores[0].score, 0.0);
    }

    #[test]
    fn tie_breaking_is_deterministic() {
        let mut arbitrator = DriveArbitrator::default();
        let result = arbitrator.arbitrate(
            &[
                drive(DriveKind::Continue, 0.8, 0.52, 10_000),
                drive(DriveKind::Explore, 0.8, 0.52, 10_000),
            ],
            100,
        );

        assert_eq!(result.primary, Some(DriveKind::Explore));
    }

    #[test]
    fn verify_only_is_tracked_as_primary_without_an_action_drive() {
        let mut arbitrator = DriveArbitrator::default();
        let result = arbitrator.arbitrate(&[drive(DriveKind::Verify, 0.8, 0.72, 10_000)], 100);

        assert_eq!(result.primary, Some(DriveKind::Verify));
        assert_eq!(result.selected[0].role, ArbitrationRole::Primary);
        assert_eq!(arbitrator.current_primary(), Some(DriveKind::Verify));
    }

    #[test]
    fn small_challenger_can_switch_after_minimum_dwell() {
        let mut arbitrator = DriveArbitrator::default();
        arbitrator.arbitrate(&[drive(DriveKind::Explore, 0.8, 0.52, 10_000)], 100);
        let result = arbitrator.arbitrate(
            &[
                drive(DriveKind::Explore, 0.8, 0.52, 10_000),
                drive(DriveKind::Continue, 0.82, 0.533, 10_000),
            ],
            900,
        );

        assert_eq!(result.primary, Some(DriveKind::Continue));
        assert!(result.switched);
    }

    #[test]
    fn arbitration_thresholds_are_sanitized() {
        let mut arbitrator = DriveArbitrator::new(ArbitrationConfig {
            minimum_primary_score: f32::NAN,
            verify_threshold: f32::INFINITY,
            protect_threshold: -1.0,
            switch_margin: 4.0,
            minimum_dwell_ms: u64::MAX,
        });

        assert_eq!(arbitrator.config.minimum_primary_score, 0.0);
        assert_eq!(arbitrator.config.verify_threshold, 0.0);
        assert_eq!(arbitrator.config.protect_threshold, 0.0);
        assert_eq!(arbitrator.config.switch_margin, 1.0);
        assert_eq!(arbitrator.config.minimum_dwell_ms, 300_000);

        let result = arbitrator.arbitrate(&[drive(DriveKind::Protect, 0.9, 0.9, 10_000)], 100);
        assert_eq!(result.primary, Some(DriveKind::Protect));
    }

    #[test]
    fn empty_input_clears_expired_primary_immediately() {
        let mut arbitrator = DriveArbitrator::default();
        arbitrator.arbitrate(&[drive(DriveKind::Explore, 0.8, 0.52, 10_000)], 100);
        let result = arbitrator.arbitrate(&[], 200);

        assert_eq!(result.primary, None);
        assert!(result.switched);
    }

    #[test]
    fn repair_and_care_are_ordinary_planning_intents_not_safety_guards() {
        let mut arbitrator = DriveArbitrator::default();
        let result = arbitrator.arbitrate(
            &[
                drive(DriveKind::Repair, 0.9, 0.738, 10_000),
                drive(DriveKind::Care, 0.8, 0.40, 10_000),
            ],
            100,
        );

        assert_eq!(result.primary, Some(DriveKind::Repair));
        assert!(result
            .selected
            .iter()
            .all(|item| item.role == ArbitrationRole::Primary));
        assert!(!result
            .selected
            .iter()
            .any(|item| matches!(item.kind, DriveKind::Protect | DriveKind::Verify)));
    }

    #[test]
    fn repair_and_care_participate_in_deterministic_hysteresis() {
        let mut arbitrator = DriveArbitrator::default();
        arbitrator.arbitrate(&[drive(DriveKind::Repair, 0.8, 0.60, 10_000)], 100);
        let held = arbitrator.arbitrate(
            &[
                drive(DriveKind::Repair, 0.8, 0.60, 10_000),
                drive(DriveKind::Care, 0.7, 0.52, 10_000),
            ],
            200,
        );
        assert_eq!(held.primary, Some(DriveKind::Repair));

        let switched = arbitrator.arbitrate(
            &[
                drive(DriveKind::Repair, 0.5, 0.30, 10_000),
                drive(DriveKind::Care, 0.95, 0.90, 10_000),
            ],
            300,
        );
        assert_eq!(switched.primary, Some(DriveKind::Care));
        assert!(switched.switched);
    }
}
