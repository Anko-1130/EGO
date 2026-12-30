//! PATHOS: EGO's affective control foundation.
//!
//! This crate implements a deterministic, dependency-free functional affect
//! model. It does not claim that numerical affect states establish subjective
//! experience. Its responsibility is to turn validated events into bounded,
//! time-dependent affect states and explainable intrinsic-drive requests.

mod appraisal;
mod arbitration;
mod boundary;
mod cognition;
mod complex;
mod context;
mod drive;
mod dynamics;
mod engine;
mod event;
mod human_affect;
mod model;
mod neuro;
mod observation;
mod personality;

pub use appraisal::{
    AffectAppraisalBreakdown, AlarmBreakdown, AnticipationBreakdown, AppraisalEngine,
    AppraisalError, AppraisalResult, BoredomBreakdown, CuriosityBreakdown, FrustrationBreakdown,
    SatisfactionBreakdown,
};
pub use arbitration::{
    ArbitrationConfig, ArbitrationResult, ArbitrationRole, DriveArbitrator, DriveScore,
    DriveSelection,
};
pub use boundary::{
    AuthorizationDecision, BoundaryValidationError, ExplorationAction, ExplorationPolicy,
    ExplorationRequest, PermissionGrant, ResourceScope,
};
pub use cognition::{
    HierarchicalPredictionState, MetaCognitiveFeedback, MetaCognitiveState, PredictionLevel,
};
pub use complex::{AffectComplexError, AffectiveComplexes, SocialAffectEvidence};
pub use context::{AppraisalContext, ContextValidationError};
pub use drive::{Drive, DriveEvidence, DriveGenerator, DriveKind};
pub use dynamics::{AffectDynamics, DynamicsConfig, DynamicsError};
pub use engine::{AffectEngine, AffectSnapshot, EngineConfig, EngineError, IngestResult};
pub use event::{AffectEvent, EventValidationError};
pub use human_affect::{
    AttachmentState, HumanAffectError, HumanAffectEvidence, HumanAffectInteractions,
    HumanAffectState, HumanEmotionChannels, MoralAffectEvidence, RelationalAffectEvidence,
};
pub use model::{
    AffectDimensions, AffectState, EmotionChannels, EmotionInteractionProfile, ReasonCode,
};
pub use neuro::{HomeostaticState, NeuroState, NeuromodulatorState, OutcomeFeedback};
pub use observation::{
    AffectObservation, AffectObserver, DominantAffect, ObservationError, SubjectiveExperienceStatus,
};
pub use personality::{PersonalityError, PersonalityProfile, PersonalityTraits};
