//! AOI's EAB/AHC cognitive architecture integrated with PECP governance.
mod ahc;
mod eab;
pub mod lingua;
pub mod one_shot;
mod runtime;
pub mod theory;

pub use ahc::{
    AffectiveHeartCore, AffectiveHeartSnapshot, AhcError, CoreValueProfile, MotivationSignal,
};
pub use eab::{
    CalibrationReport, CognitiveObservation, ConceptEvidence, ConceptRecord, Eab, EabConfig,
    EabError, ObservationSummary, PlanError, PlanTask, RelationEvidence, RelationRecord,
};
pub use runtime::{
    AoiCycleReport, AoiCycleResult, AoiRuntime, AoiRuntimeError, AoiUtteranceReport,
    AuthorizedCycleResult, MotivatedPlanTask,
};

// PECP remains the only execution authority surface.
pub use pecp::{
    AuthorizedOperation, ConsentChallenge, ConsentReceipt, ExecutedOperation, ExecutionAndLearning,
    ExecutionExperiencePlan, ExecutionFeedback, ExecutionGateway, ExecutionInitiator,
    ExecutionReport, ExecutionRequest, Executor, ExecutorError, GateError, MonotonicClock,
    OperationAction, ResourceClassification, ResourceScope, RuntimePlanError,
    TrustedPermissionAuthority,
};

pub use one_shot::{OneShotEncoding, OneShotEncodingMode, OneShotLearningReport};
pub use theory::{
    construct_from_eab, infer, transitivity_rules, Atom, CognitiveTheorySnapshot, DerivedFact,
    FramePolarityConflict, GroundFact, HornRule, InferenceConfig, RuleHypothesisStatus,
    RuleTheoryCandidate, Term, TheoryConflict, TheoryError, TheorySnapshot,
};
