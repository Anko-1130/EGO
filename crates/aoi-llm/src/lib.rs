//! AOI's independent language-model implementation.
//! The crate contains its own byte-level BPE tokenizer, tensor/autograd engine,
//! causal Transformer decoder, AdamW trainer, checkpoint format and reasoning helpers.

mod checkpoint;
mod formal;
mod logic;
mod model;
mod reasoning;
mod row_basis;
mod tensor;
mod tokenizer;
mod training;

pub use aoi_quantum::{AnnealingConfig, IsingModel, QuboError, QuboModel, QuboSolution, QuboTerm};
pub use checkpoint::{
    load_checkpoint, load_compact_checkpoint, load_inference_checkpoint, load_quantized_checkpoint,
    save_checkpoint, save_compact_checkpoint, save_quantized_checkpoint, CheckpointError,
};
pub use formal::{
    prove_polynomial_identity, solve_finite_constraints, solve_linear_equation, verify_proof,
    FiniteConstraintResult, FiniteExpr, FiniteValue, FormalError, LinearEquationResult,
    LinearEquationStatus, PolynomialIdentityResult, ProofFormula, ProofNode, ProofTraceEntry,
    ProofVerification, QuantifierDomain, MAX_FINITE_DOMAIN_SIZE, MAX_FINITE_EVALUATION_STEPS,
    MAX_FINITE_RETURNED_SOLUTIONS, MAX_FINITE_SEARCH_STATES, MAX_FINITE_VARIABLES,
    MAX_FORMULA_DEPTH, MAX_FORMULA_NODES,
    MAX_POLYNOMIAL_INPUT_BYTES, MAX_POLYNOMIAL_TERMS, MAX_PROOF_ASSUMPTIONS, MAX_PROOF_DEPTH,
    MAX_PROOF_NODES, MAX_TERM_EXPONENT,
};
pub use logic::{
    check_entailment, check_tautology, EntailmentResult, EntailmentStatus, LogicError, Proposition,
    MAX_LOGIC_ARITY, MAX_LOGIC_ATOMS, MAX_LOGIC_DEPTH, MAX_LOGIC_NODES, MAX_LOGIC_PREMISES,
};
pub use model::{
    GenerationConfig, ModelConfig, ModelError, NativeTransformer, QuantizedNativeTransformer,
    SharedRowBasisProjectionStats, SharedRowBasisRuntime, SharedRowBasisStorageStats,
};
pub use reasoning::{
    analysis_prompt, assess_task, planning_prompt, review_prompt, synthesis_prompt, ReasoningMode,
    TaskAssessment, TaskClass,
};
pub use row_basis::{
    compress_shared_rows, evaluate_shared_row_pack, AdaptiveProjection,
    DenseMatrix as CompressionMatrix, RowBasisConfig, RowBasisError, SharedRowBasisEvaluation,
    SharedRowBasisPack,
};
pub use tensor::Tensor;
pub use tokenizer::{escape_chat_content, BpeTokenizer, TokenizerError, BOS_ID, EOS_ID};
pub use training::{
    chat_corpus_text, compare_precision_profiles, evaluate_chat_corpus, evaluate_corpus,
    evaluate_quantized_corpus, train_chat_corpus, train_corpus, EvaluationReport,
    PrecisionComparisonReport, PrecisionProfileEvaluation, TrainingConfig, TrainingError,
    TrainingReport,
};

pub const ENGINE_NAME: &str = "AOI Native Transformer";
pub const CHECKPOINT_FORMAT_VERSION: u32 = 1;
