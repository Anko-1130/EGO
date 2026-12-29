//! PECP: EGO's experience, memory, reflection, and execution-control core.
//!
//! PATHOS supplies affect appraisal and intrinsic drives. PECP owns the
//! append-only experience record, self-evaluation, gradual personality
//! consolidation, and the only route to the injected executor.
mod core;
mod executor;
mod hippocampus;
mod knowledge;
mod ledger;
mod memory;
mod memory_access;
mod reflection;
mod runtime;

pub use core::{CoreError, ExperienceProcessResult, PecpCore};
pub use executor::{
    AuthorityError, AuthorizedOperation, ConsentChallenge, ConsentReceipt, ExecutedOperation,
    ExecutionFeedback, ExecutionGateway, ExecutionInitiator, ExecutionReport, ExecutionRequest,
    Executor, ExecutorError, GateError, MonotonicClock, OperationAction, ResourceClassification,
    ResourceScope, TrustedPermissionAuthority,
};
pub use hippocampus::{HippocampalMemory, HippocampalRecall, HippocampalSnapshot};
pub use knowledge::{
    HypothesisDirection, HypothesisStatus, KnowledgeHypothesis, KnowledgeRecommendation,
    KnowledgeSnapshot, UnresolvedObservation,
};
pub use ledger::{
    AffectVector, ExperienceInput, ExperienceLedger, ExperienceRecord, LedgerError,
    MemoryRecallStats,
};
pub use memory::{AssociativeMemory, MemoryRecall, RecalledExperience};
pub use memory_access::{
    MemoryAccessAction, MemoryAccessController, MemoryAccessError, MemoryAccessPermit,
    MemoryConsentChallenge,
};
pub use reflection::{SelfAssessment, SelfReflection};
pub use runtime::{ExecutionAndLearning, ExecutionExperiencePlan, PecpRuntime, RuntimePlanError};
