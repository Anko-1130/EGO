/// Continuous affect dimensions describing the current situation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffectDimensions {
    /// Pleasantness / unpleasantness in the current appraisal.
    pub valence: f32,
    /// Activation level, independent from positive or negative valence.
    pub arousal: f32,
    /// Estimated ability to influence or recover the situation.
    pub agency: f32,
    /// Uncertainty about the current situation.
    pub uncertainty: f32,
    /// Estimated safety level (1.0 means safest).
    pub safety: f32,
    /// Agreement between observations and the current internal model.
    pub coherence: f32,
    /// Novelty of the currently appraised situation.
    pub novelty: f32,
}

impl Default for AffectDimensions {
    fn default() -> Self {
        Self::resting()
    }
}

impl AffectDimensions {
    /// Neutral resting point. Unknown safety is represented as neutral, not safe.
    pub const fn resting() -> Self {
        Self {
            valence: 0.0,
            arousal: 0.15,
            agency: 0.5,
            uncertainty: 0.5,
            safety: 0.5,
            coherence: 0.5,
            novelty: 0.0,
        }
    }

    pub(crate) fn approach(&mut self, target: Self, amount: f32) {
        let amount = finite_unit(amount);
        self.valence = lerp(
            finite_signed(self.valence),
            finite_signed(target.valence),
            amount,
        )
        .clamp(-1.0, 1.0);
        self.arousal = lerp(
            finite_unit(self.arousal),
            finite_unit(target.arousal),
            amount,
        );
        self.agency = lerp(finite_unit(self.agency), finite_unit(target.agency), amount);
        self.uncertainty = lerp(
            finite_unit(self.uncertainty),
            finite_unit(target.uncertainty),
            amount,
        );
        self.safety = lerp(finite_unit(self.safety), finite_unit(target.safety), amount);
        self.coherence = lerp(
            finite_unit(self.coherence),
            finite_unit(target.coherence),
            amount,
        );
        self.novelty = lerp(
            finite_unit(self.novelty),
            finite_unit(target.novelty),
            amount,
        );
    }

    pub(crate) fn decay_towards_rest(&mut self, factor: f32) {
        self.approach(Self::resting(), finite_unit(factor));
    }
}

/// Concurrent emotion-like channels. Channels are not mutually exclusive.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EmotionChannels {
    pub curiosity: f32,
    pub boredom: f32,
    pub alarm: f32,
    pub frustration: f32,
    pub satisfaction: f32,
    pub anticipation: f32,
}

impl EmotionChannels {
    pub const ZERO: Self = Self {
        curiosity: 0.0,
        boredom: 0.0,
        alarm: 0.0,
        frustration: 0.0,
        satisfaction: 0.0,
        anticipation: 0.0,
    };

    pub(crate) fn add_scaled(&mut self, other: Self, scale: f32) {
        let scale = if scale.is_finite() {
            scale.max(0.0)
        } else {
            0.0
        };
        self.curiosity = finite_unit(self.curiosity + other.curiosity * scale);
        self.boredom = finite_unit(self.boredom + other.boredom * scale);
        self.alarm = finite_unit(self.alarm + other.alarm * scale);
        self.frustration = finite_unit(self.frustration + other.frustration * scale);
        self.satisfaction = finite_unit(self.satisfaction + other.satisfaction * scale);
        self.anticipation = finite_unit(self.anticipation + other.anticipation * scale);
    }

    pub(crate) fn approach(&mut self, target: Self, amount: f32) {
        let amount = finite_unit(amount);
        self.curiosity = lerp(self.curiosity, finite_unit(target.curiosity), amount);
        self.boredom = lerp(self.boredom, finite_unit(target.boredom), amount);
        self.alarm = lerp(self.alarm, finite_unit(target.alarm), amount);
        self.frustration = lerp(self.frustration, finite_unit(target.frustration), amount);
        self.satisfaction = lerp(self.satisfaction, finite_unit(target.satisfaction), amount);
        self.anticipation = lerp(self.anticipation, finite_unit(target.anticipation), amount);
    }

    /// Apply independent bounded decay factors to each concurrent emotion.
    pub(crate) fn scale_by(&mut self, factors: Self) {
        self.curiosity = finite_unit(self.curiosity * finite_unit(factors.curiosity));
        self.boredom = finite_unit(self.boredom * finite_unit(factors.boredom));
        self.alarm = finite_unit(self.alarm * finite_unit(factors.alarm));
        self.frustration = finite_unit(self.frustration * finite_unit(factors.frustration));
        self.satisfaction = finite_unit(self.satisfaction * finite_unit(factors.satisfaction));
        self.anticipation = finite_unit(self.anticipation * finite_unit(factors.anticipation));
    }

    /// Move each channel towards its target using an independent interpolation amount.
    pub(crate) fn approach_by(&mut self, target: Self, amounts: Self) {
        self.curiosity = lerp(
            self.curiosity,
            finite_unit(target.curiosity),
            finite_unit(amounts.curiosity),
        );
        self.boredom = lerp(
            self.boredom,
            finite_unit(target.boredom),
            finite_unit(amounts.boredom),
        );
        self.alarm = lerp(
            self.alarm,
            finite_unit(target.alarm),
            finite_unit(amounts.alarm),
        );
        self.frustration = lerp(
            self.frustration,
            finite_unit(target.frustration),
            finite_unit(amounts.frustration),
        );
        self.satisfaction = lerp(
            self.satisfaction,
            finite_unit(target.satisfaction),
            finite_unit(amounts.satisfaction),
        );
        self.anticipation = lerp(
            self.anticipation,
            finite_unit(target.anticipation),
            finite_unit(amounts.anticipation),
        );
    }

    pub(crate) fn mix(phasic: Self, episode: Self, baseline: Self) -> Self {
        let mut mixed = Self::ZERO;
        mixed.add_scaled(phasic, 0.55);
        mixed.add_scaled(episode, 0.35);
        mixed.add_scaled(baseline, 0.10);
        mixed
    }
}

/// Why an affective channel or drive was raised.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReasonCode {
    NovelInformation,
    PredictionMismatch,
    Stagnation,
    ThreatSignal,
    UncertainEvidence,
    RepeatedObstruction,
    GoalProgress,
    AnticipationSignal,
    TimePressure,
    PersistentState,
    LearningOpportunity,
    PositiveExpectation,
    NegativeExpectation,
    VerificationPressure,
    FearSignal,
    MoralRepair,
    InjusticeSignal,
    CareSignal,
}

/// Explainable interactions among simultaneously active affect channels.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EmotionInteractionProfile {
    pub cautious_curiosity: f32,
    pub ambivalence: f32,
    pub productive_frustration: f32,
    pub replan_pressure: f32,
    pub consolidation_readiness: f32,
}

/// Full internal affect state, split into transient, episode, and baseline layers.
#[derive(Debug, Clone, PartialEq)]
pub struct AffectState {
    /// Brain-inspired regulatory and gain-control state used by appraisal and drives.
    pub neuro: crate::NeuroState,
    pub dimensions: AffectDimensions,
    /// Evidence-grounded human affect and long-term relational state.
    pub human_affect: crate::human_affect::HumanAffectState,
    /// Fast event response. Decays quickly when no new evidence arrives.
    pub phasic: EmotionChannels,
    /// Sustained response to ongoing situations. Relaxes towards mood baseline.
    pub episode: EmotionChannels,
    /// Slow background tendency; only explicit consolidation may change it.
    pub mood_baseline: EmotionChannels,
    /// Smoothed reliability of the most recent accepted evidence.
    pub evidence_confidence: f32,
    /// Timestamp of the last accepted state update, in monotonic milliseconds.
    pub last_updated_at_ms: Option<u64>,
}

impl Default for AffectState {
    fn default() -> Self {
        Self {
            neuro: crate::NeuroState::default(),
            dimensions: AffectDimensions::resting(),
            human_affect: crate::human_affect::HumanAffectState::default(),
            phasic: EmotionChannels::ZERO,
            episode: EmotionChannels::ZERO,
            mood_baseline: EmotionChannels::ZERO,
            evidence_confidence: 0.5,
            last_updated_at_ms: None,
        }
    }
}

impl AffectState {
    /// Weighted and interaction-resolved state consumed by drive generation.
    /// Co-activation is retained as ambivalence or cautious curiosity rather
    /// than treating emotions as mutually exclusive alternatives.
    pub fn effective_channels(&self) -> EmotionChannels {
        let mut mixed = EmotionChannels::mix(self.phasic, self.episode, self.mood_baseline);
        let interactions = self.interaction_profile();
        mixed.curiosity = finite_unit(
            mixed.curiosity
                * (1.0 - 0.12 * mixed.alarm * (1.0 - finite_unit(self.dimensions.agency)))
                + 0.04 * interactions.productive_frustration,
        );
        mixed.anticipation =
            finite_unit(mixed.anticipation + 0.08 * interactions.cautious_curiosity);
        mixed.frustration = finite_unit(
            mixed.frustration * (1.0 - 0.08 * interactions.consolidation_readiness)
                + 0.08 * interactions.replan_pressure
                + 0.04 * interactions.ambivalence,
        );
        mixed
    }

    /// Explainable coupling signals for simultaneous affective channels.
    pub fn interaction_profile(&self) -> EmotionInteractionProfile {
        let mixed = EmotionChannels::mix(self.phasic, self.episode, self.mood_baseline);
        let uncertainty = finite_unit(self.dimensions.uncertainty);
        let confidence = finite_unit(self.evidence_confidence);
        let cognitive_load = finite_unit(self.neuro.homeostasis.cognitive_load);
        EmotionInteractionProfile {
            cautious_curiosity: finite_unit(mixed.curiosity * mixed.alarm * uncertainty),
            ambivalence: finite_unit(
                mixed.satisfaction.min(mixed.frustration) * (1.0 - confidence),
            ),
            productive_frustration: finite_unit(
                mixed.frustration * mixed.curiosity * self.neuro.modulators.attention_precision,
            ),
            replan_pressure: finite_unit(mixed.frustration * mixed.boredom),
            consolidation_readiness: finite_unit(
                mixed.satisfaction * confidence * (1.0 - cognitive_load),
            ),
        }
    }

    /// Consolidate a small, externally evaluated affective tendency into baseline.
    /// Call only with PECP-validated feedback, never with raw event input.
    pub fn consolidate_baseline(&mut self, evaluated: EmotionChannels, evidence_weight: f32) {
        self.mood_baseline
            .approach(evaluated, finite_unit(evidence_weight) * 0.02);
    }
}

pub(crate) fn finite_signed(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

pub(crate) fn finite_unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

pub(crate) fn lerp(start: f32, end: f32, amount: f32) -> f32 {
    start + (end - start) * amount
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simultaneous_emotions_produce_explainable_interactions() {
        let state = AffectState {
            phasic: EmotionChannels {
                curiosity: 0.8,
                alarm: 0.8,
                frustration: 0.7,
                satisfaction: 0.6,
                boredom: 0.5,
                ..EmotionChannels::ZERO
            },
            dimensions: AffectDimensions {
                uncertainty: 0.9,
                agency: 0.2,
                ..AffectDimensions::resting()
            },
            evidence_confidence: 0.2,
            ..AffectState::default()
        };
        let profile = state.interaction_profile();
        assert!(profile.cautious_curiosity > 0.0);
        assert!(profile.ambivalence > 0.0);
        assert!(profile.replan_pressure > 0.0);
        assert!([
            profile.cautious_curiosity,
            profile.ambivalence,
            profile.productive_frustration,
            profile.replan_pressure,
            profile.consolidation_readiness,
        ]
        .iter()
        .all(|value| value.is_finite() && (0.0..=1.0).contains(value)));

        let effective = state.effective_channels();
        assert!(effective.anticipation > state.phasic.anticipation);
        assert!(effective.frustration > state.phasic.frustration * 0.55);
    }

    #[test]
    fn effective_channels_are_bounded_and_weighted() {
        let state = AffectState {
            phasic: EmotionChannels {
                curiosity: 1.0,
                ..EmotionChannels::ZERO
            },
            episode: EmotionChannels {
                curiosity: 0.5,
                ..EmotionChannels::ZERO
            },
            mood_baseline: EmotionChannels {
                curiosity: 0.25,
                ..EmotionChannels::ZERO
            },
            ..AffectState::default()
        };

        let effective = state.effective_channels();
        assert!((effective.curiosity - 0.75).abs() < 0.0001);
        assert!((0.0..=1.0).contains(&effective.curiosity));
    }

    #[test]
    fn baseline_changes_only_through_explicit_consolidation() {
        let mut state = AffectState::default();
        state.consolidate_baseline(
            EmotionChannels {
                satisfaction: 1.0,
                ..EmotionChannels::ZERO
            },
            1.0,
        );

        assert!((state.mood_baseline.satisfaction - 0.02).abs() < 0.0001);
    }
}
