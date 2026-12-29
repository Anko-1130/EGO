use crate::appraisal::AppraisalResult;
use crate::model::{finite_unit, lerp, AffectState};

#[derive(Debug, Clone, Copy)]
pub struct DynamicsConfig {
    pub phasic_tau_ms: u64,
    pub episode_tau_ms: u64,
    pub dimensions_tau_ms: u64,
    pub episode_gain: f32,
    pub event_dimension_gain: f32,
}

impl Default for DynamicsConfig {
    fn default() -> Self {
        Self {
            phasic_tau_ms: 5_000,
            episode_tau_ms: 120_000,
            dimensions_tau_ms: 45_000,
            episode_gain: 0.25,
            event_dimension_gain: 0.35,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DynamicsError {
    TimeWentBackwards { previous_ms: u64, requested_ms: u64 },
}

impl std::fmt::Display for DynamicsError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TimeWentBackwards { previous_ms, requested_ms } => write!(
                formatter,
                "monotonic time moved backwards: previous={previous_ms}ms requested={requested_ms}ms"
            ),
        }
    }
}

impl std::error::Error for DynamicsError {}

#[derive(Debug, Clone, Copy)]
pub struct AffectDynamics {
    config: DynamicsConfig,
}

impl AffectDynamics {
    pub fn new(config: DynamicsConfig) -> Self {
        Self {
            config: sanitize_config(config),
        }
    }

    pub fn advance_to(&self, state: &mut AffectState, now_ms: u64) -> Result<(), DynamicsError> {
        if let Some(previous) = state.last_updated_at_ms {
            if now_ms < previous {
                return Err(DynamicsError::TimeWentBackwards {
                    previous_ms: previous,
                    requested_ms: now_ms,
                });
            }

            let elapsed = now_ms - previous;
            if elapsed > 0 {
                let phasic_factor = decay_factor(elapsed, self.config.phasic_tau_ms);
                let episode_factor = decay_factor(elapsed, self.config.episode_tau_ms);
                let dimensions_factor = decay_factor(elapsed, self.config.dimensions_tau_ms);

                state.phasic.scale(phasic_factor);
                state
                    .episode
                    .approach(state.mood_baseline, 1.0 - episode_factor);
                state.dimensions.decay_towards_rest(1.0 - dimensions_factor);
                state.neuro.advance(elapsed);
            }
        }

        state.last_updated_at_ms = Some(now_ms);
        Ok(())
    }

    pub fn apply(&self, state: &mut AffectState, appraisal: AppraisalResult) {
        state.phasic.add_scaled(appraisal.impulses, 1.0);
        state
            .episode
            .add_scaled(appraisal.impulses, self.config.episode_gain);
        state.dimensions.approach(
            appraisal.dimension_targets,
            self.config.event_dimension_gain,
        );
        state.evidence_confidence = lerp(
            finite_unit(state.evidence_confidence),
            finite_unit(appraisal.evidence_confidence),
            self.config.event_dimension_gain,
        );
    }
}

impl Default for AffectDynamics {
    fn default() -> Self {
        Self::new(DynamicsConfig::default())
    }
}

fn sanitize_config(mut config: DynamicsConfig) -> DynamicsConfig {
    config.phasic_tau_ms = config.phasic_tau_ms.max(1);
    config.episode_tau_ms = config.episode_tau_ms.max(1);
    config.dimensions_tau_ms = config.dimensions_tau_ms.max(1);
    config.episode_gain = if config.episode_gain.is_finite() {
        config.episode_gain.clamp(0.0, 1.0)
    } else {
        0.25
    };
    config.event_dimension_gain = if config.event_dimension_gain.is_finite() {
        config.event_dimension_gain.clamp(0.0, 1.0)
    } else {
        0.35
    };
    config
}

fn decay_factor(elapsed_ms: u64, tau_ms: u64) -> f32 {
    (-(elapsed_ms as f64) / (tau_ms.max(1) as f64)).exp() as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{AffectDimensions, EmotionChannels};

    #[test]
    fn phasic_response_decays_faster_than_episode() {
        let dynamics = AffectDynamics::default();
        let mut state = AffectState {
            phasic: EmotionChannels {
                curiosity: 1.0,
                ..EmotionChannels::ZERO
            },
            episode: EmotionChannels {
                curiosity: 1.0,
                ..EmotionChannels::ZERO
            },
            ..AffectState::default()
        };
        state.last_updated_at_ms = Some(0);

        dynamics.advance_to(&mut state, 5_000).unwrap();

        assert!(state.phasic.curiosity < state.episode.curiosity);
        assert!(state.phasic.curiosity < 0.5);
        assert!(state.episode.curiosity > 0.9);
    }

    #[test]
    fn rejects_non_monotonic_time() {
        let mut state = AffectState {
            last_updated_at_ms: Some(100),
            ..AffectState::default()
        };
        assert_eq!(
            AffectDynamics::default().advance_to(&mut state, 99),
            Err(DynamicsError::TimeWentBackwards {
                previous_ms: 100,
                requested_ms: 99
            })
        );
    }

    #[test]
    fn idle_state_returns_towards_resting_dimensions() {
        let dynamics = AffectDynamics::default();
        let mut state = AffectState {
            dimensions: AffectDimensions {
                valence: 1.0,
                arousal: 1.0,
                ..AffectDimensions::resting()
            },
            last_updated_at_ms: Some(0),
            ..AffectState::default()
        };

        dynamics.advance_to(&mut state, 45_000).unwrap();
        assert!(state.dimensions.valence < 1.0);
        assert!(state.dimensions.arousal < 1.0);
    }
}
