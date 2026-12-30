//! Evidence-grounded human-affect and relational-state extensions for PATHOS.
//!
//! Fear, guilt, anger, love, and trust are exposed as distinct signals.
//! Trust is modeled as a calibrated relational expectation rather than a
//! basic transient emotion. Attachment is a separate, slowly updated bond
//! state and is never inferred from trust or love alone.
//!
//! These values are functional control signals. They do not establish
//! subjective experience, and none of them grants execution authority.

use crate::event::AffectEvent;
use crate::model::{finite_unit, lerp};

/// Concurrent human-affect signals added alongside the six core PATHOS channels.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HumanEmotionChannels {
    /// Defensive affect in response to a credible, consequential threat.
    pub fear: f32,
    /// Self-attributed responsibility for a sufficiently evidenced violation.
    pub guilt: f32,
    /// Response to an evidenced, externally attributable injustice or violation.
    pub anger: f32,
    /// Welfare-oriented care that respects the other's autonomy.
    pub love: f32,
    /// Evidence-calibrated expectation of another party's reliability.
    pub trust: f32,
}

impl HumanEmotionChannels {
    pub const ZERO: Self = Self {
        fear: 0.0,
        guilt: 0.0,
        anger: 0.0,
        love: 0.0,
        trust: 0.0,
    };

    pub(crate) fn add_scaled(&mut self, other: Self, scale: f32) {
        let scale = finite_unit(scale);
        self.fear = finite_unit(self.fear + other.fear * scale);
        self.guilt = finite_unit(self.guilt + other.guilt * scale);
        self.anger = finite_unit(self.anger + other.anger * scale);
        self.love = finite_unit(self.love + other.love * scale);
        self.trust = finite_unit(self.trust + other.trust * scale);
    }

    pub(crate) fn scale_by(&mut self, factors: Self) {
        self.fear = finite_unit(self.fear * finite_unit(factors.fear));
        self.guilt = finite_unit(self.guilt * finite_unit(factors.guilt));
        self.anger = finite_unit(self.anger * finite_unit(factors.anger));
        self.love = finite_unit(self.love * finite_unit(factors.love));
        self.trust = finite_unit(self.trust * finite_unit(factors.trust));
    }

    pub(crate) fn approach_by(&mut self, target: Self, amounts: Self) {
        self.fear = lerp(
            self.fear,
            finite_unit(target.fear),
            finite_unit(amounts.fear),
        );
        self.guilt = lerp(
            self.guilt,
            finite_unit(target.guilt),
            finite_unit(amounts.guilt),
        );
        self.anger = lerp(
            self.anger,
            finite_unit(target.anger),
            finite_unit(amounts.anger),
        );
        self.love = lerp(
            self.love,
            finite_unit(target.love),
            finite_unit(amounts.love),
        );
        self.trust = lerp(
            self.trust,
            finite_unit(target.trust),
            finite_unit(amounts.trust),
        );
    }

    pub fn values(self) -> [f32; 5] {
        [self.fear, self.guilt, self.anger, self.love, self.trust]
    }
}

/// Explicit evidence needed to distinguish self-responsibility from
/// externally attributable wrongdoing. Self and external attribution are
/// intentionally not mutually exclusive: responsibility can be shared.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MoralAffectEvidence {
    pub self_responsibility: f32,
    pub external_agent_attribution: f32,
    pub norm_violation_confidence: f32,
    pub injustice_confidence: f32,
    pub impact_severity: f32,
    pub repairability: f32,
    pub evidence_confidence: f32,
}

impl MoralAffectEvidence {
    fn validate(self) -> Result<(), HumanAffectError> {
        for (field, value) in [
            ("self_responsibility", self.self_responsibility),
            (
                "external_agent_attribution",
                self.external_agent_attribution,
            ),
            ("norm_violation_confidence", self.norm_violation_confidence),
            ("injustice_confidence", self.injustice_confidence),
            ("impact_severity", self.impact_severity),
            ("repairability", self.repairability),
            ("evidence_confidence", self.evidence_confidence),
        ] {
            validate_unit("moral", field, value)?;
        }
        Ok(())
    }
}

/// Evidence about a relationship. Trust, love, and attachment use different
/// subsets of these facts and update at different rates.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RelationalAffectEvidence {
    /// Observed reliability of the counterpart's behavior.
    pub reliability: f32,
    /// Consistency across independent observations.
    pub behavioral_consistency: f32,
    /// Transparency and verifiability of relevant claims.
    pub transparency: f32,
    /// Respect for stated boundaries.
    pub boundary_respect: f32,
    /// Evidence quality, independent from urgency or emotional salience.
    pub evidence_confidence: f32,
    /// Significance of the counterpart's welfare.
    pub welfare_salience: f32,
    /// Sustained orientation toward supporting the counterpart's welfare.
    pub care_commitment: f32,
    /// Respect for the counterpart's agency and autonomy.
    pub autonomy_respect: f32,
    /// Depth of shared history; zero means no longitudinal basis.
    pub shared_history_depth: f32,
    /// Stability across that history.
    pub longitudinal_consistency: f32,
    /// Confidence that the relationship is meaningfully reciprocal.
    pub mutuality_confidence: f32,
    /// Evidence that the relationship remains continuous.
    pub relationship_continuity: f32,
}

impl RelationalAffectEvidence {
    fn validate(self) -> Result<(), HumanAffectError> {
        for (field, value) in [
            ("reliability", self.reliability),
            ("behavioral_consistency", self.behavioral_consistency),
            ("transparency", self.transparency),
            ("boundary_respect", self.boundary_respect),
            ("evidence_confidence", self.evidence_confidence),
            ("welfare_salience", self.welfare_salience),
            ("care_commitment", self.care_commitment),
            ("autonomy_respect", self.autonomy_respect),
            ("shared_history_depth", self.shared_history_depth),
            ("longitudinal_consistency", self.longitudinal_consistency),
            ("mutuality_confidence", self.mutuality_confidence),
            ("relationship_continuity", self.relationship_continuity),
        ] {
            validate_unit("relational", field, value)?;
        }
        Ok(())
    }
}

/// Optional, explicitly supplied evidence for moral and relational appraisals.
/// Missing evidence means "not established", never a negative judgment.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HumanAffectEvidence {
    pub moral: Option<MoralAffectEvidence>,
    pub relational: Option<RelationalAffectEvidence>,
}

impl HumanAffectEvidence {
    pub fn validate(self) -> Result<(), HumanAffectError> {
        if let Some(evidence) = self.moral {
            evidence.validate()?;
        }
        if let Some(evidence) = self.relational {
            evidence.validate()?;
        }
        Ok(())
    }
}

/// A long-term relational bond. This is not an emotion channel and is not
/// interchangeable with trust: it requires longitudinal and continuity data.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AttachmentState {
    pub strength: f32,
    pub evidence_confidence: f32,
    pub observations: u32,
}

/// Coupling outputs keep emotion recognition separate from action selection.
/// They can inform planning, but never bypass PECP authorization.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HumanAffectInteractions {
    /// Anger under threat raises a caution/regulation requirement; it does not
    /// erase the anger assessment.
    pub anger_caution: f32,
    /// Guilt weighted by the evidenced possibility of repair.
    pub guilt_repair_pressure: f32,
    /// Repair pressure while threat/fear is also active.
    pub cautious_repair: f32,
    /// Co-activation when evidence supports both self and external attribution.
    pub shared_responsibility_tension: f32,
    /// Love and attachment jointly supporting autonomy-respecting care.
    pub caring_attachment: f32,
    /// Long-term attachment increasing the continuity of an existing care signal.
    pub care_continuity: f32,
    /// Current care making an established attachment more welfare-oriented.
    pub attachment_care_support: f32,
    /// An established bond evaluated against the counterpart's autonomy.
    pub autonomy_respecting_bond: f32,
    /// Trust and attachment co-activation; not a substitute for either value.
    pub trusted_attachment: f32,
    /// Care orientation without an established long-term bond.
    pub love_without_attachment: f32,
    /// A persistent bond when current care orientation is low.
    pub attachment_without_love: f32,
}

/// Stateful affect and relationship signals for the PATHOS engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HumanAffectState {
    /// Fast event response.
    pub phasic: HumanEmotionChannels,
    /// Sustained episode response.
    pub episode: HumanEmotionChannels,
    /// Slow relational baseline; only trust and love are updated from
    /// longitudinal evidence by the normal observation path.
    pub mood_baseline: HumanEmotionChannels,
    pub attachment: AttachmentState,
    pub trust_observations: u32,
    pub trust_evidence_confidence: f32,
    pub love_observations: u32,
    pub love_evidence_confidence: f32,
    pub self_responsibility: f32,
    pub external_agent_attribution: f32,
    pub repairability: f32,
    pub autonomy_respect: f32,
}

impl Default for HumanAffectState {
    fn default() -> Self {
        Self {
            phasic: HumanEmotionChannels::ZERO,
            episode: HumanEmotionChannels::ZERO,
            mood_baseline: HumanEmotionChannels::ZERO,
            attachment: AttachmentState::default(),
            trust_observations: 0,
            trust_evidence_confidence: 0.0,
            love_observations: 0,
            love_evidence_confidence: 0.0,
            self_responsibility: 0.0,
            external_agent_attribution: 0.0,
            repairability: 0.0,
            autonomy_respect: 0.0,
        }
    }
}

impl HumanAffectState {
    /// Effective signals use different time weights: fear/guilt/anger primarily
    /// reflect current episodes, while love/trust retain a stronger validated
    /// relational baseline.
    pub fn effective_channels(&self) -> HumanEmotionChannels {
        let mut result = HumanEmotionChannels::ZERO;
        result.fear = finite_unit(
            0.55 * self.phasic.fear + 0.35 * self.episode.fear + 0.10 * self.mood_baseline.fear,
        );
        result.guilt = finite_unit(
            0.55 * self.phasic.guilt + 0.35 * self.episode.guilt + 0.10 * self.mood_baseline.guilt,
        );
        result.anger = finite_unit(
            0.55 * self.phasic.anger + 0.35 * self.episode.anger + 0.10 * self.mood_baseline.anger,
        );
        result.love = finite_unit(
            0.20 * self.phasic.love + 0.30 * self.episode.love + 0.50 * self.mood_baseline.love,
        );
        result.trust = finite_unit(
            0.15 * self.phasic.trust + 0.25 * self.episode.trust + 0.60 * self.mood_baseline.trust,
        );
        result
    }

    /// Explainable links among the five signals and the separate attachment
    /// state. Interaction values never rewrite the underlying emotion values.
    pub fn interaction_profile(&self) -> HumanAffectInteractions {
        let channels = self.effective_channels();
        let attachment = finite_unit(self.attachment.strength);
        let autonomy = finite_unit(self.autonomy_respect);
        HumanAffectInteractions {
            anger_caution: finite_unit(channels.anger * channels.fear),
            guilt_repair_pressure: finite_unit(channels.guilt * self.repairability),
            cautious_repair: finite_unit(channels.guilt * channels.fear * self.repairability),
            shared_responsibility_tension: finite_unit(
                channels.guilt
                    * channels.anger
                    * self
                        .self_responsibility
                        .min(self.external_agent_attribution),
            ),
            caring_attachment: finite_unit(channels.love * attachment * autonomy),
            care_continuity: finite_unit(channels.love * (0.50 + 0.50 * attachment)),
            attachment_care_support: finite_unit(attachment * (0.50 + 0.50 * channels.love)),
            autonomy_respecting_bond: finite_unit(attachment * autonomy),
            trusted_attachment: finite_unit(
                channels.trust * attachment * self.trust_evidence_confidence,
            ),
            love_without_attachment: finite_unit(channels.love * (1.0 - attachment)),
            attachment_without_love: finite_unit(attachment * (1.0 - channels.love)),
        }
    }

    /// Apply one validated event and its optional moral/relational evidence.
    /// Callers must validate the event and evidence before mutating the engine.
    pub(crate) fn observe_validated(
        &mut self,
        event: &AffectEvent,
        evidence: HumanAffectEvidence,
    ) -> HumanEmotionChannels {
        let risk = finite_unit(event.threat_estimate * event.potential_impact);
        // Alarm is vigilance/attention. Fear is a more specific defensive
        // response: it requires consequential danger and is stronger when
        // controllability is low.
        let fear = finite_unit(
            risk * event.reliability
                * (0.40 + 0.60 * (1.0 - event.controllability))
                * (0.75 + 0.25 * event.urgency),
        );

        let mut impulses = HumanEmotionChannels {
            fear,
            ..HumanEmotionChannels::ZERO
        };

        if let Some(moral) = evidence.moral {
            // Guilt requires self-responsibility and a supported violation.
            // Anger requires externally attributed injustice. Neither is
            // inferred from frustration, failure, or a negative outcome alone.
            impulses.guilt = finite_unit(
                moral.self_responsibility
                    * moral.norm_violation_confidence
                    * moral.impact_severity
                    * moral.evidence_confidence,
            );
            impulses.anger = finite_unit(
                moral.external_agent_attribution
                    * moral.injustice_confidence
                    * moral.impact_severity
                    * moral.evidence_confidence,
            );
            self.self_responsibility = finite_unit(moral.self_responsibility);
            self.external_agent_attribution = finite_unit(moral.external_agent_attribution);
            self.repairability = finite_unit(moral.repairability);
        }

        if let Some(relational) = evidence.relational {
            let confidence = finite_unit(relational.evidence_confidence);
            impulses.love = finite_unit(
                relational.welfare_salience
                    * relational.care_commitment
                    * relational.autonomy_respect
                    * confidence,
            );
            let trust_target = finite_unit(
                relational.reliability
                    * relational.behavioral_consistency
                    * relational.transparency
                    * relational.boundary_respect,
            );
            // Do not interpret absent trust evidence as evidence of distrust.
            // Each relationship dimension updates only from its own appraisal.
            if trust_target >= 0.20 {
                impulses.trust = finite_unit(trust_target * confidence);
                self.mood_baseline.trust = lerp(
                    finite_unit(self.mood_baseline.trust),
                    trust_target,
                    0.08 * confidence,
                );
                self.trust_evidence_confidence = lerp(
                    finite_unit(self.trust_evidence_confidence),
                    confidence,
                    0.08,
                );
                self.trust_observations = self.trust_observations.saturating_add(1);
            }

            // Love may be expressed as a care orientation without an
            // established attachment. Trust-only evidence must not erase it.
            let care_basis = finite_unit(
                relational.welfare_salience
                    * relational.care_commitment
                    * relational.autonomy_respect,
            );
            if care_basis >= 0.20 {
                let attachment_support = 0.50 + 0.50 * finite_unit(self.attachment.strength);
                let history_support = 0.35
                    + 0.65
                        * finite_unit(
                            relational.shared_history_depth * relational.longitudinal_consistency,
                        );
                let love_learning_rate = 0.025 * confidence * history_support * attachment_support;
                self.mood_baseline.love = lerp(
                    finite_unit(self.mood_baseline.love),
                    impulses.love,
                    love_learning_rate,
                );
                self.love_evidence_confidence = lerp(
                    finite_unit(self.love_evidence_confidence),
                    confidence,
                    0.025,
                );
                self.love_observations = self.love_observations.saturating_add(1);
            }

            // Attachment requires depth, longitudinal consistency, mutuality,
            // continuity, boundary respect, and evidence. A single interaction
            // cannot create a strong bond.
            let attachment_evidence = finite_unit(
                relational.shared_history_depth
                    * relational.longitudinal_consistency
                    * relational.mutuality_confidence
                    * relational.relationship_continuity
                    * relational.boundary_respect
                    * confidence,
            );
            let attachment_target = attachment_evidence;
            let attachment_rate = 0.06 * confidence;
            // Do not treat missing longitudinal history as evidence that an
            // existing bond has ended. Reassess only when every longitudinal
            // relationship dimension is supported by the evidence.
            if attachment_evidence >= 0.20 {
                self.attachment.strength = lerp(
                    finite_unit(self.attachment.strength),
                    attachment_target,
                    attachment_rate,
                );
                self.attachment.evidence_confidence = lerp(
                    finite_unit(self.attachment.evidence_confidence),
                    confidence,
                    attachment_rate,
                );
                self.attachment.observations = self.attachment.observations.saturating_add(1);
            }
            if care_basis >= 0.20 || attachment_evidence >= 0.20 {
                self.autonomy_respect = lerp(
                    finite_unit(self.autonomy_respect),
                    finite_unit(relational.autonomy_respect),
                    0.12 * confidence,
                );
            }
        }

        // Trust is an evidence-calibrated estimate, not an accumulating
        // arousal signal. Repeated observations must not saturate it simply
        // because the same evidence arrived many times.
        let mut additive_impulses = impulses;
        additive_impulses.trust = 0.0;
        self.phasic.add_scaled(additive_impulses, 1.0);
        self.episode.add_scaled(additive_impulses, 0.24);
        if impulses.trust > 0.0 {
            self.phasic.trust = lerp(self.phasic.trust, impulses.trust, 0.35);
            self.episode.trust = lerp(self.episode.trust, impulses.trust, 0.12);
        }
        impulses
    }

    /// Advance transient human-affect layers. Long-term attachment and
    /// relational baselines do not decay merely because no event arrived.
    pub(crate) fn advance(&mut self, elapsed_ms: u64, phasic_tau_ms: u64, episode_tau_ms: u64) {
        self.phasic.scale_by(HumanEmotionChannels {
            fear: decay_factor_scaled(elapsed_ms, phasic_tau_ms, 0.55),
            guilt: decay_factor_scaled(elapsed_ms, phasic_tau_ms, 1.25),
            anger: decay_factor_scaled(elapsed_ms, phasic_tau_ms, 0.75),
            love: decay_factor_scaled(elapsed_ms, phasic_tau_ms, 2.0),
            trust: decay_factor_scaled(elapsed_ms, phasic_tau_ms, 2.5),
        });
        self.episode.approach_by(
            self.mood_baseline,
            HumanEmotionChannels {
                fear: 1.0 - decay_factor_scaled(elapsed_ms, episode_tau_ms, 0.70),
                guilt: 1.0 - decay_factor_scaled(elapsed_ms, episode_tau_ms, 1.80),
                anger: 1.0 - decay_factor_scaled(elapsed_ms, episode_tau_ms, 1.0),
                love: 1.0 - decay_factor_scaled(elapsed_ms, episode_tau_ms, 4.0),
                trust: 1.0 - decay_factor_scaled(elapsed_ms, episode_tau_ms, 6.0),
            },
        );
    }
}

fn validate_unit(
    kind: &'static str,
    field: &'static str,
    value: f32,
) -> Result<(), HumanAffectError> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(HumanAffectError::InvalidEvidence { kind, field });
    }
    Ok(())
}

fn decay_factor_scaled(elapsed_ms: u64, tau_ms: u64, scale: f64) -> f32 {
    let effective_tau = (tau_ms.max(1) as f64) * scale.clamp(0.1, 4.0);
    (-(elapsed_ms as f64) / effective_tau).exp() as f32
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HumanAffectError {
    InvalidEvidence {
        kind: &'static str,
        field: &'static str,
    },
}

impl std::fmt::Display for HumanAffectError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidEvidence { kind, field } => {
                write!(formatter, "invalid {kind} affect evidence field '{field}'")
            }
        }
    }
}

impl std::error::Error for HumanAffectError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn event() -> AffectEvent {
        AffectEvent {
            event_id: "human-affect-test".into(),
            source: "unit-test".into(),
            occurred_at_ms: 1,
            reliability: 1.0,
            novelty: 0.2,
            prediction_error: 0.1,
            goal_relevance: 0.8,
            information_gain: 0.1,
            threat_estimate: 0.9,
            potential_impact: 0.9,
            urgency: 0.7,
            controllability: 0.1,
            progress: 0.0,
            obstruction: 0.1,
            uncertainty: 0.3,
            repetition: 0.0,
            repeated_failure: 0.0,
            outcome_confidence: 0.8,
        }
    }

    fn relational_evidence() -> RelationalAffectEvidence {
        RelationalAffectEvidence {
            reliability: 0.9,
            behavioral_consistency: 0.9,
            transparency: 0.9,
            boundary_respect: 1.0,
            evidence_confidence: 0.9,
            welfare_salience: 0.9,
            care_commitment: 0.9,
            autonomy_respect: 1.0,
            shared_history_depth: 0.9,
            longitudinal_consistency: 0.9,
            mutuality_confidence: 0.9,
            relationship_continuity: 0.9,
        }
    }

    #[test]
    fn fear_requires_a_consequential_threat_and_is_distinct_from_alarm() {
        let mut state = HumanAffectState::default();
        let mut no_consequence = event();
        no_consequence.potential_impact = 0.0;
        state.observe_validated(&no_consequence, HumanAffectEvidence::default());
        assert_eq!(state.phasic.fear, 0.0);

        state.observe_validated(&event(), HumanAffectEvidence::default());
        assert!(state.phasic.fear > 0.5);
    }

    #[test]
    fn guilt_requires_self_responsibility_and_supported_violation() {
        let mut state = HumanAffectState::default();
        let moral = MoralAffectEvidence {
            self_responsibility: 0.9,
            external_agent_attribution: 0.0,
            norm_violation_confidence: 0.9,
            injustice_confidence: 0.0,
            impact_severity: 0.8,
            repairability: 0.7,
            evidence_confidence: 0.9,
        };
        state.observe_validated(
            &event(),
            HumanAffectEvidence {
                moral: Some(moral),
                relational: None,
            },
        );
        assert!(state.phasic.guilt > 0.5);
        assert_eq!(state.phasic.anger, 0.0);
    }

    #[test]
    fn anger_requires_external_attribution_and_injustice_evidence() {
        let mut state = HumanAffectState::default();
        let moral = MoralAffectEvidence {
            self_responsibility: 0.0,
            external_agent_attribution: 0.9,
            norm_violation_confidence: 0.0,
            injustice_confidence: 0.9,
            impact_severity: 0.8,
            repairability: 0.2,
            evidence_confidence: 0.9,
        };
        state.observe_validated(
            &event(),
            HumanAffectEvidence {
                moral: Some(moral),
                relational: None,
            },
        );
        assert!(state.phasic.anger > 0.5);
        assert_eq!(state.phasic.guilt, 0.0);
    }

    #[test]
    fn fear_guilt_and_anger_couple_without_collapsing_into_one_signal() {
        let mut state = HumanAffectState::default();
        let moral = MoralAffectEvidence {
            self_responsibility: 0.7,
            external_agent_attribution: 0.6,
            norm_violation_confidence: 0.8,
            injustice_confidence: 0.8,
            impact_severity: 0.9,
            repairability: 0.8,
            evidence_confidence: 0.9,
        };
        state.observe_validated(
            &event(),
            HumanAffectEvidence {
                moral: Some(moral),
                relational: None,
            },
        );
        let profile = state.interaction_profile();
        assert!(state.phasic.fear > 0.0);
        assert!(state.phasic.guilt > 0.0);
        assert!(state.phasic.anger > 0.0);
        assert!(profile.anger_caution > 0.0);
        assert!(profile.guilt_repair_pressure > 0.0);
        assert!(profile.cautious_repair > 0.0);
        assert!(profile.shared_responsibility_tension > 0.0);
    }

    #[test]
    fn trust_can_rise_without_attachment_and_love_is_not_attachment() {
        let mut state = HumanAffectState::default();
        let mut relational = relational_evidence();
        relational.shared_history_depth = 0.0;
        relational.longitudinal_consistency = 0.0;
        let before = state.attachment.strength;
        state.observe_validated(
            &event(),
            HumanAffectEvidence {
                moral: None,
                relational: Some(relational),
            },
        );
        let channels = state.effective_channels();
        assert!(channels.trust > 0.0);
        assert!(channels.love > 0.0);
        assert!(state.attachment.strength <= before + 0.001);
        assert!(state.interaction_profile().love_without_attachment > 0.0);
    }

    #[test]
    fn attachment_requires_history_mutuality_and_continuity() {
        let mut state = HumanAffectState::default();
        let relational = relational_evidence();
        for _ in 0..20 {
            state.observe_validated(
                &event(),
                HumanAffectEvidence {
                    moral: None,
                    relational: Some(relational),
                },
            );
        }
        assert!(state.attachment.strength > 0.05);
        assert_eq!(state.attachment.observations, 20);
        assert!(state.interaction_profile().caring_attachment > 0.0);
        assert!(state.interaction_profile().trusted_attachment > 0.0);
    }

    #[test]
    fn invalid_evidence_is_rejected_before_engine_mutation() {
        let invalid = RelationalAffectEvidence {
            reliability: f32::NAN,
            ..RelationalAffectEvidence::default()
        };
        assert_eq!(
            (HumanAffectEvidence {
                moral: None,
                relational: Some(invalid),
            })
            .validate(),
            Err(HumanAffectError::InvalidEvidence {
                kind: "relational",
                field: "reliability",
            })
        );
    }

    #[test]
    fn all_effective_values_remain_finite_and_bounded() {
        let mut state = HumanAffectState::default();
        let evidence = HumanAffectEvidence {
            moral: Some(MoralAffectEvidence {
                self_responsibility: 1.0,
                external_agent_attribution: 1.0,
                norm_violation_confidence: 1.0,
                injustice_confidence: 1.0,
                impact_severity: 1.0,
                repairability: 1.0,
                evidence_confidence: 1.0,
            }),
            relational: Some(relational_evidence()),
        };
        for _ in 0..50 {
            state.observe_validated(&event(), evidence);
        }
        let values = state.effective_channels().values();
        assert!(values
            .iter()
            .all(|value| value.is_finite() && (0.0..=1.0).contains(value)));
        let interactions = state.interaction_profile();
        let coupled = [
            interactions.anger_caution,
            interactions.guilt_repair_pressure,
            interactions.cautious_repair,
            interactions.shared_responsibility_tension,
            interactions.caring_attachment,
            interactions.care_continuity,
            interactions.attachment_care_support,
            interactions.autonomy_respecting_bond,
            interactions.trusted_attachment,
            interactions.love_without_attachment,
            interactions.attachment_without_love,
        ];
        assert!(coupled
            .iter()
            .all(|value| value.is_finite() && (0.0..=1.0).contains(value)));
    }

    #[test]
    fn trust_and_attachment_are_independent_in_both_directions() {
        let mut low_trust_high_attachment = HumanAffectState::default();
        let mut relational = relational_evidence();
        relational.reliability = 0.1;
        for _ in 0..40 {
            low_trust_high_attachment.observe_validated(
                &event(),
                HumanAffectEvidence {
                    moral: None,
                    relational: Some(relational),
                },
            );
        }
        let channels = low_trust_high_attachment.effective_channels();
        assert!(low_trust_high_attachment.attachment.strength > 0.1);
        assert!(channels.trust < 0.2);
        assert!(
            low_trust_high_attachment
                .interaction_profile()
                .attachment_without_love
                > 0.0
        );

        let mut high_trust_no_attachment = HumanAffectState::default();
        relational.reliability = 0.9;
        relational.shared_history_depth = 0.0;
        relational.longitudinal_consistency = 0.0;
        relational.welfare_salience = 0.0;
        for _ in 0..20 {
            high_trust_no_attachment.observe_validated(
                &event(),
                HumanAffectEvidence {
                    moral: None,
                    relational: Some(relational),
                },
            );
        }
        assert!(high_trust_no_attachment.effective_channels().trust > 0.1);
        assert_eq!(high_trust_no_attachment.attachment.strength, 0.0);
        assert_eq!(high_trust_no_attachment.effective_channels().love, 0.0);
    }

    #[test]
    fn love_can_be_present_without_trust_or_attachment() {
        let mut state = HumanAffectState::default();
        let mut relational = relational_evidence();
        relational.reliability = 0.0;
        relational.welfare_salience = 1.0;
        relational.shared_history_depth = 0.0;
        relational.longitudinal_consistency = 0.0;
        state.observe_validated(
            &event(),
            HumanAffectEvidence {
                moral: None,
                relational: Some(relational),
            },
        );
        let channels = state.effective_channels();
        assert!(channels.love > 0.0);
        assert_eq!(channels.trust, 0.0);
        assert_eq!(state.attachment.strength, 0.0);
        assert!(state.interaction_profile().love_without_attachment > 0.0);
    }

    #[test]
    fn attachment_can_exist_without_love_or_trust() {
        let mut state = HumanAffectState::default();
        let relational = RelationalAffectEvidence {
            reliability: 0.0,
            behavioral_consistency: 0.0,
            transparency: 0.0,
            boundary_respect: 1.0,
            evidence_confidence: 0.95,
            welfare_salience: 0.0,
            care_commitment: 0.0,
            autonomy_respect: 0.0,
            shared_history_depth: 0.95,
            longitudinal_consistency: 0.95,
            mutuality_confidence: 0.95,
            relationship_continuity: 0.95,
        };
        for _ in 0..20 {
            state.observe_validated(
                &event(),
                HumanAffectEvidence {
                    moral: None,
                    relational: Some(relational),
                },
            );
        }

        let channels = state.effective_channels();
        assert!(state.attachment.strength > 0.05);
        assert_eq!(channels.trust, 0.0);
        assert_eq!(channels.love, 0.0);
        assert!(state.interaction_profile().attachment_without_love > 0.05);
    }

    #[test]
    fn trust_only_evidence_does_not_erase_love_or_attachment() {
        let mut state = HumanAffectState {
            mood_baseline: HumanEmotionChannels {
                love: 0.7,
                trust: 0.6,
                ..HumanEmotionChannels::ZERO
            },
            love_evidence_confidence: 0.8,
            attachment: AttachmentState {
                strength: 0.5,
                evidence_confidence: 0.9,
                observations: 6,
            },
            ..HumanAffectState::default()
        };
        let relational = RelationalAffectEvidence {
            reliability: 0.9,
            behavioral_consistency: 0.9,
            transparency: 0.9,
            boundary_respect: 1.0,
            evidence_confidence: 0.9,
            ..RelationalAffectEvidence::default()
        };
        state.observe_validated(
            &event(),
            HumanAffectEvidence {
                moral: None,
                relational: Some(relational),
            },
        );
        assert_eq!(state.mood_baseline.love, 0.7);
        assert_eq!(state.love_evidence_confidence, 0.8);
        assert_eq!(state.attachment.strength, 0.5);
        assert_eq!(state.attachment.observations, 6);
        assert!(state.mood_baseline.trust > 0.6);
    }

    #[test]
    fn care_only_evidence_does_not_rewrite_trust_as_distrust() {
        let mut state = HumanAffectState {
            mood_baseline: HumanEmotionChannels {
                love: 0.2,
                trust: 0.8,
                ..HumanEmotionChannels::ZERO
            },
            trust_evidence_confidence: 0.9,
            ..HumanAffectState::default()
        };
        let relational = RelationalAffectEvidence {
            evidence_confidence: 0.9,
            welfare_salience: 0.9,
            care_commitment: 0.9,
            autonomy_respect: 1.0,
            ..RelationalAffectEvidence::default()
        };
        state.observe_validated(
            &event(),
            HumanAffectEvidence {
                moral: None,
                relational: Some(relational),
            },
        );
        assert_eq!(state.mood_baseline.trust, 0.8);
        assert_eq!(state.trust_evidence_confidence, 0.9);
        assert_eq!(state.trust_observations, 0);
        assert!(state.mood_baseline.love > 0.2);
        assert!(state.love_observations > 0);
    }

    #[test]
    fn attachment_does_not_decay_without_new_longitudinal_evidence() {
        let mut state = HumanAffectState {
            attachment: AttachmentState {
                strength: 0.75,
                evidence_confidence: 0.9,
                observations: 12,
            },
            ..HumanAffectState::default()
        };
        state.advance(3_600_000, 6_000, 150_000);
        assert_eq!(state.attachment.strength, 0.75);
        assert_eq!(state.attachment.observations, 12);
    }

    #[test]
    fn transient_fear_settles_faster_than_guilt_and_relational_baselines_persist() {
        let mut state = HumanAffectState {
            phasic: HumanEmotionChannels {
                fear: 1.0,
                guilt: 1.0,
                anger: 1.0,
                love: 1.0,
                trust: 1.0,
            },
            mood_baseline: HumanEmotionChannels {
                love: 0.7,
                trust: 0.8,
                ..HumanEmotionChannels::ZERO
            },
            ..HumanAffectState::default()
        };
        state.advance(6_000, 6_000, 150_000);
        assert!(state.phasic.fear < state.phasic.anger);
        assert!(state.phasic.anger < state.phasic.guilt);
        assert!(state.mood_baseline.trust > 0.79);
        assert!(state.mood_baseline.love > 0.69);
        assert!(state.effective_channels().trust > state.effective_channels().love * 0.8);
    }
}
