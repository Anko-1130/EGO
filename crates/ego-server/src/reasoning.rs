use aoi_llm::{
    analysis_prompt as native_analysis_prompt, assess_task, check_entailment,
    planning_prompt as native_planning_prompt, prove_polynomial_identity, solve_finite_constraints,
    solve_linear_equation, synthesis_prompt as native_synthesis_prompt, verify_proof,
    EntailmentStatus, FiniteExpr, FiniteValue, LinearEquationStatus, ProofFormula, ProofNode,
    Proposition, ReasoningMode as NativeReasoningMode, MAX_FINITE_SEARCH_STATES,
    MAX_LOGIC_PREMISES, MAX_PROOF_ASSUMPTIONS,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::cognition::ReasoningControl;
use crate::inference::{InferenceError, LocalLanguageModel};
use crate::sessions::StoredMessage;

const PLAN_TOKENS: u32 = 2048;
const ANALYSIS_TOKENS: u32 = 1280;
const ANSWER_TOKENS: u32 = 3584;
const REVIEW_TOKENS: u32 = 1024;
const MAX_REVIEW_ROUNDS: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningPolicy {
    Auto,
    Deep,
    Direct,
}

impl ReasoningPolicy {
    pub fn from_env() -> Result<Self, String> {
        let value = std::env::var("AOI_REASONING_MODE").unwrap_or_else(|_| "auto".into());
        parse_policy(&value)
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Deep => "deep",
            Self::Direct => "direct",
        }
    }
}

fn parse_policy(value: &str) -> Result<ReasoningPolicy, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(ReasoningPolicy::Auto),
        "deep" => Ok(ReasoningPolicy::Deep),
        "direct" => Ok(ReasoningPolicy::Direct),
        _ => Err("AOI_REASONING_MODE must be auto, deep, or direct".into()),
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ReasoningTelemetry {
    pub mode: &'static str,
    pub complexity_score: u8,
    pub inference_passes: u8,
    pub learning_extraction_calls: u8,
    pub learning_extraction_succeeded: bool,
    pub drive_triggered_deliberation: bool,
    pub review_budget: u8,
    pub exploration_pressure: f32,
    pub verification_pressure: f32,
    pub protection_pressure: f32,
    pub replanning_pressure: f32,
    pub epistemic_pressure: f32,
    pub self_monitoring_pressure: f32,
    pub prediction_error_pressure: f32,
    pub memory_confidence: f32,
    pub self_model_error: f32,
    pub calibration_brier_score: f32,
    pub expected_calibration_error: f32,
    pub plan_valid: bool,
    pub formal_check_count: u8,
    pub formal_proof_count: u8,
    pub formal_proofs_verified: u8,
    pub formal_proofs_rejected: u8,
    pub formal_operation_count: u8,
    pub formal_operations_succeeded: u8,
    pub formal_operations_rejected: u8,
    pub parallel_analysis: bool,
    pub analysis_tracks: u8,
    pub review_rounds: u8,
    pub review_performed: bool,
    pub review_valid: bool,
    pub revision_rounds: u8,
    pub revision_applied: bool,
    pub review_status: &'static str,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct FormalLogicCheck {
    name: String,
    premises: Vec<Proposition>,
    conclusion: Proposition,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct FormalLogicResult {
    name: String,
    status: EntailmentStatus,
    atoms: Vec<String>,
    assignments_examined: u32,
    counterexample: Option<BTreeMap<String, bool>>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct FormalProofCheck {
    name: String,
    #[serde(default)]
    assumptions: Vec<ProofFormula>,
    proof: ProofNode,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct FormalProofResult {
    name: String,
    status: String,
    conclusion: Option<ProofFormula>,
    checked_steps: u32,
    reason: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum FormalOperation {
    PolynomialIdentity {
        name: String,
        left: String,
        right: String,
    },
    LinearEquation {
        name: String,
        equation: String,
    },
    FiniteConstraints {
        name: String,
        domains: BTreeMap<String, Vec<FiniteValue>>,
        constraints: Vec<FiniteExpr>,
    },
}

impl FormalOperation {
    fn name(&self) -> &str {
        match self {
            Self::PolynomialIdentity { name, .. }
            | Self::LinearEquation { name, .. }
            | Self::FiniteConstraints { name, .. } => name,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct FormalOperationResult {
    name: String,
    operation: String,
    status: String,
    detail: Option<serde_json::Value>,
    reason: Option<String>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct TaskPlan {
    summary: String,
    subproblems: Vec<String>,
    assumptions: Vec<String>,
    verification_checks: Vec<String>,
    #[serde(default)]
    formal_checks: Vec<FormalLogicCheck>,
    /// Results are recomputed locally; any model-supplied values are overwritten.
    #[serde(default)]
    formal_results: Vec<FormalLogicResult>,
    #[serde(default)]
    formal_proofs: Vec<FormalProofCheck>,
    /// Proof validity is always recomputed by AOI's local proof kernel.
    #[serde(default)]
    formal_proof_results: Vec<FormalProofResult>,
    #[serde(default)]
    formal_operations: Vec<FormalOperation>,
    /// Outcomes are recomputed locally; model-supplied results are overwritten.
    #[serde(default)]
    formal_operation_results: Vec<FormalOperationResult>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReviewReport {
    decision: ReviewDecision,
    issues: Vec<String>,
    corrections: Vec<String>,
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum ReviewDecision {
    Accept,
    Revise,
}

pub async fn generate(
    model: &LocalLanguageModel,
    policy: ReasoningPolicy,
    system_prompt: &str,
    history: &[StoredMessage],
    user_message: &str,
    control: ReasoningControl,
) -> Result<(String, ReasoningTelemetry), InferenceError> {
    let control = bounded_control(control);
    let score = complexity_score(user_message);
    let native_mode = match policy {
        ReasoningPolicy::Direct => NativeReasoningMode::Direct,
        ReasoningPolicy::Deep => NativeReasoningMode::Deep,
        ReasoningPolicy::Auto => NativeReasoningMode::Deliberate,
    };
    let assessment = assess_task(user_message, native_mode);
    let drive_triggered =
        policy == ReasoningPolicy::Auto && score < 2 && drive_requests_deliberation(control);
    let deliberate = match policy {
        ReasoningPolicy::Direct => false,
        ReasoningPolicy::Deep => true,
        ReasoningPolicy::Auto => score >= 2 || drive_triggered || assessment.use_plan,
    };
    let review_budget = if deliberate {
        selected_review_budget(control)
    } else {
        0
    };
    let explorer_temperature = explorer_temperature(control);
    if !deliberate {
        let answer = model
            .complete_with_options(system_prompt, history, user_message, ANSWER_TOKENS, 0.35)
            .await?;
        return Ok((answer, direct_telemetry(score, control)));
    }

    let plan_prompt = format!(
        "{system_prompt}\n\n{}\n\n{}",
        native_planning_prompt(user_message, &assessment),
        "FORMAL REASONING: For explicit mathematical or logical tasks, use the formal_proofs and formal_operations schemas described by the native planner. Emit only small, fully specified certificates/operations that can be checked locally. For propositional premises and conclusions, you may emit up to four formal_checks using only atom/not/and/or/implies/iff. Never invent premises, assumptions, domains, or constraints, and never convert uncertain natural-language claims into established facts. Leave formal fields empty when a task is not explicitly formalizable. Never emit a verdict as fact; AOI recomputes every result locally."
    );
    let raw_plan = model
        .complete_with_options(&plan_prompt, history, user_message, PLAN_TOKENS, 0.1)
        .await?;
    let parsed = parse_plan(&raw_plan);
    let plan_valid = parsed.is_some();
    let plan = parsed.unwrap_or_else(fallback_plan);
    let formal_check_count = plan.formal_results.len().min(u8::MAX as usize) as u8;
    let formal_proof_count = plan.formal_proof_results.len().min(u8::MAX as usize) as u8;
    let formal_proofs_verified = plan
        .formal_proof_results
        .iter()
        .filter(|result| result.status == "verified")
        .count()
        .min(u8::MAX as usize) as u8;
    let formal_proofs_rejected = plan
        .formal_proof_results
        .iter()
        .filter(|result| result.status == "rejected")
        .count()
        .min(u8::MAX as usize) as u8;
    let formal_operation_count = plan.formal_operation_results.len().min(u8::MAX as usize) as u8;
    let formal_operations_succeeded = plan
        .formal_operation_results
        .iter()
        .filter(|result| result.status != "rejected")
        .count()
        .min(u8::MAX as usize) as u8;
    let formal_operations_rejected =
        formal_operation_count.saturating_sub(formal_operations_succeeded);
    let plan_json = serde_json::to_string(&plan).unwrap_or_else(|_| "{}".into());

    let primary_prompt = format!(
        "{system_prompt}\n\n{}",
        native_analysis_prompt(user_message, &plan_json, &assessment)
    );
    let challenger_prompt = format!("{system_prompt}\n\n{}",
        "AOI INDEPENDENT CHALLENGER: Independently derive another approach. Seek counterexamples, omitted requirements, hidden assumptions, boundary conditions, failure modes, security and performance risks. For code inspect types, error paths, concurrency, security, and compatibility. For quantitative tasks inspect assumptions, units, and limiting cases. Do not invent objections. You cannot browse or execute code. Return concise actionable findings, not private chain-of-thought."
    );
    let explorer_prompt = format!("{system_prompt}\n\n{}",
        "AOI CREATIVE EXPLORER: Independently search for a powerful alternative solution space. Look for new architectures, cross-domain analogies, combinations of techniques, simplifications that preserve capability, and high-leverage implementation sequences. Do not confuse unconventional with incorrect. Preserve the user's full target; do not shrink it to the easiest conventional solution. Explain mechanisms and dependencies, not just speculative names. You cannot browse or execute code. Return concise, technically actionable findings, not private chain-of-thought."
    );
    let primary_input =
        format!("REQUEST\n{user_message}\n\nPLAN\n{plan_json}\n\nDevelop the primary solution.");
    let challenger_input = format!("REQUEST\n{user_message}\n\nPLAN\n{plan_json}\n\nIndependently challenge the solution and find material failure modes.");
    let explorer_input = format!("REQUEST\n{user_message}\n\nPLAN\n{plan_json}\n\nExplore high-capability alternative approaches and combinations.");
    let (primary_result, challenger_result, explorer_result) = tokio::join!(
        model.complete_with_model(
            model.analyst_model(),
            &primary_prompt,
            history,
            &primary_input,
            ANALYSIS_TOKENS,
            0.25
        ),
        model.complete_with_model(
            model.critic_model(),
            &challenger_prompt,
            history,
            &challenger_input,
            ANALYSIS_TOKENS,
            0.15
        ),
        model.complete_with_options(
            &explorer_prompt,
            history,
            &explorer_input,
            ANALYSIS_TOKENS,
            explorer_temperature
        )
    );
    let primary = primary_result.ok();
    let challenger = challenger_result.ok();
    let explorer = explorer_result.ok();
    if primary.is_none() && challenger.is_none() && explorer.is_none() {
        return Err(InferenceError::Generation);
    }
    let tracks =
        u8::from(primary.is_some()) + u8::from(challenger.is_some()) + u8::from(explorer.is_some());
    let primary = primary.unwrap_or_else(|| "Primary analysis unavailable.".into());
    let challenger = challenger.unwrap_or_else(|| {
        "Challenge analysis unavailable; check material edge cases directly.".into()
    });
    let explorer = explorer.unwrap_or_else(|| {
        "Creative exploration unavailable; continue with the available solution tracks.".into()
    });

    let candidate_bundle = format!(
        "PRIMARY SOLUTION\n{}\n\nINDEPENDENT CHALLENGE\n{}\n\nCREATIVE EXPLORATION\n{}",
        bounded_text(&primary, 10000),
        bounded_text(&challenger, 10000),
        bounded_text(&explorer, 10000)
    );
    let synthesis_prompt = format!(
        "{system_prompt}\n\n{}",
        native_synthesis_prompt(user_message, &plan_json, &candidate_bundle, &challenger)
    );
    let synthesis_input = format!(
        "REQUEST\n{user_message}\n\nPLAN\n{plan_json}\n\nCANDIDATE FINDINGS\n{candidate_bundle}\n\nProduce the strongest complete user-facing answer."
    );
    let mut draft = model
        .complete_with_options(
            &synthesis_prompt,
            history,
            &synthesis_input,
            ANSWER_TOKENS,
            0.3,
        )
        .await?;
    let mut calls = 5u8;
    let mut review_rounds = 0u8;
    let mut review_performed = false;
    let mut review_valid = false;
    let mut revision_rounds = 0u8;
    let mut review_status = "not_started";

    for round in 0..review_budget {
        let review_prompt = format!("{system_prompt}\n\n{}",
            "AOI ADVERSARIAL AUDITOR: Compare the answer with the request and plan. Check unsupported factual claims, actual logical defects, omitted requirements, contradictions, calculations, code assumptions, security, privacy, concurrency, performance, and compatibility. Distinguish a real defect from a merely unmeasured benefit or an ambitious target. Do not demand scope reduction solely because a capability has not yet been demonstrated. Do not invent defects. You cannot browse or execute code. Return only JSON with exactly: decision (accept or revise), issues (up to 8 material defects), corrections (up to 8 concrete fixes). Choose revise only for a material defect. Do not reveal private chain-of-thought."
        );
        let review_input = format!("REQUEST\n{user_message}\n\nPLAN\n{plan_json}\n\nCANDIDATE\n{draft}\n\nAudit this answer.");
        calls = calls.saturating_add(1);
        review_rounds = review_rounds.saturating_add(1);
        let raw = match model
            .complete_with_model(
                model.reviewer_model(),
                &review_prompt,
                history,
                &review_input,
                REVIEW_TOKENS,
                0.1,
            )
            .await
        {
            Ok(value) => {
                review_performed = true;
                value
            }
            Err(_) => {
                review_status = if revision_rounds == 0 {
                    "unavailable"
                } else {
                    "unavailable_after_revision"
                };
                break;
            }
        };
        let report = parse_review(&raw);
        review_valid = report.is_some();
        let fixes = match report {
            Some(report) => {
                let needs_fix = report.decision == ReviewDecision::Revise
                    || !report.issues.is_empty()
                    || !report.corrections.is_empty();
                if !needs_fix {
                    review_status = "accepted";
                    break;
                }
                let mut items = report.corrections;
                items.extend(
                    report
                        .issues
                        .into_iter()
                        .map(|item| format!("Defect: {item}")),
                );
                if items.is_empty() {
                    items.push("Re-check all requirements and repair material omissions.".into());
                }
                items
            }
            None => vec![
                "Audit format invalid: re-check requirements, facts, calculations, and edge cases."
                    .into(),
            ],
        };
        review_status = if review_valid {
            "revision_required"
        } else {
            "review_format_invalid"
        };

        let repair_prompt = format!("{system_prompt}\n\n{}",
            "AOI TARGETED REPAIR: Fix genuine substantive defects while preserving the full requested scope, correct content, useful creative approaches, and every user constraint. Do not blindly follow faulty criticism or shrink the target to make the answer safer-sounding. Qualify only claims that materially require qualification. Never claim browsing, tests, or execution that did not happen. Return only the user-facing answer in the user's language. Do not expose private chain-of-thought."
        );
        let repair_input = format!(
            "REQUEST\n{user_message}\n\nPLAN\n{plan_json}\n\nCANDIDATE\n{draft}\n\nAUDIT FINDINGS\n- {}\n\nReturn the repaired answer.",
            fixes.join("\n- ")
        );
        calls = calls.saturating_add(1);
        draft = model
            .complete_with_options(&repair_prompt, history, &repair_input, ANSWER_TOKENS, 0.2)
            .await?;
        revision_rounds = revision_rounds.saturating_add(1);
        if round + 1 == review_budget {
            review_status = "revision_limit_reached";
        }
    }

    Ok((
        draft,
        ReasoningTelemetry {
            mode: "deliberative",
            complexity_score: score,
            inference_passes: calls,
            learning_extraction_calls: 0,
            learning_extraction_succeeded: false,
            drive_triggered_deliberation: drive_triggered,
            review_budget,
            exploration_pressure: (control.exploration * 0.65 + control.curiosity * 0.35)
                .clamp(0.0, 1.0),
            verification_pressure: control.verification,
            protection_pressure: control.protection,
            replanning_pressure: control.replanning,
            epistemic_pressure: control.epistemic_pressure,
            self_monitoring_pressure: control.self_monitoring_need,
            prediction_error_pressure: control.prediction_error,
            memory_confidence: control.memory_confidence,
            self_model_error: control.self_model_error,
            calibration_brier_score: control.calibration_brier_score,
            expected_calibration_error: control.expected_calibration_error,
            plan_valid,
            formal_check_count,
            formal_proof_count,
            formal_proofs_verified,
            formal_proofs_rejected,
            formal_operation_count,
            formal_operations_succeeded,
            formal_operations_rejected,
            parallel_analysis: true,
            analysis_tracks: tracks,
            review_rounds,
            review_performed,
            review_valid,
            revision_rounds,
            revision_applied: revision_rounds > 0,
            review_status,
        },
    ))
}

fn direct_telemetry(score: u8, control: ReasoningControl) -> ReasoningTelemetry {
    ReasoningTelemetry {
        mode: "direct",
        complexity_score: score,
        inference_passes: 1,
        learning_extraction_calls: 0,
        learning_extraction_succeeded: false,
        drive_triggered_deliberation: false,
        review_budget: 0,
        exploration_pressure: (control.exploration * 0.65 + control.curiosity * 0.35)
            .clamp(0.0, 1.0),
        verification_pressure: control.verification,
        protection_pressure: control.protection,
        replanning_pressure: control.replanning,
        epistemic_pressure: control.epistemic_pressure,
        self_monitoring_pressure: control.self_monitoring_need,
        prediction_error_pressure: control.prediction_error,
        memory_confidence: control.memory_confidence,
        self_model_error: control.self_model_error,
        calibration_brier_score: control.calibration_brier_score,
        expected_calibration_error: control.expected_calibration_error,
        plan_valid: false,
        formal_check_count: 0,
        formal_proof_count: 0,
        formal_proofs_verified: 0,
        formal_proofs_rejected: 0,
        formal_operation_count: 0,
        formal_operations_succeeded: 0,
        formal_operations_rejected: 0,
        parallel_analysis: false,
        analysis_tracks: 0,
        review_rounds: 0,
        review_performed: false,
        review_valid: false,
        revision_rounds: 0,
        revision_applied: false,
        review_status: "not_applicable",
    }
}

fn bounded_control(control: ReasoningControl) -> ReasoningControl {
    let bounded = |value: f32| {
        if value.is_finite() {
            value.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    ReasoningControl {
        exploration: bounded(control.exploration),
        verification: bounded(control.verification),
        protection: bounded(control.protection),
        replanning: bounded(control.replanning),
        curiosity: bounded(control.curiosity),
        alarm: bounded(control.alarm),
        cognitive_tension: bounded(control.cognitive_tension),
        epistemic_pressure: bounded(control.epistemic_pressure),
        memory_confidence: bounded(control.memory_confidence),
        self_monitoring_need: bounded(control.self_monitoring_need),
        prediction_error: bounded(control.prediction_error),
        cognitive_load: bounded(control.cognitive_load),
        attention_precision: bounded(control.attention_precision),
        self_model_error: bounded(control.self_model_error),
        calibration_brier_score: bounded(control.calibration_brier_score),
        expected_calibration_error: bounded(control.expected_calibration_error),
        fear: bounded(control.fear),
        guilt: bounded(control.guilt),
        anger: bounded(control.anger),
        love: bounded(control.love),
        trust: bounded(control.trust),
        attachment: bounded(control.attachment),
        repair: bounded(control.repair),
        care: bounded(control.care),
    }
}

fn drive_requests_deliberation(control: ReasoningControl) -> bool {
    control.verification >= 0.55
        || control.protection >= 0.62
        || control.replanning >= 0.58
        || control.exploration >= 0.78
        || control.cognitive_tension >= 0.72
        || control.epistemic_pressure >= 0.48
        || control.self_monitoring_need >= 0.62
        || control.prediction_error >= 0.48
        || control.self_model_error >= 0.48
        || control.calibration_brier_score >= 0.45
        || control.expected_calibration_error >= 0.45
        || control.fear >= 0.55
        || control.anger >= 0.55
        || control.repair >= 0.50
        || (control.memory_confidence < 0.20 && control.cognitive_load >= 0.35)
}

fn selected_review_budget(control: ReasoningControl) -> u8 {
    if control.verification >= 0.65
        || control.protection >= 0.65
        || control.cognitive_tension >= 0.78
        || control.epistemic_pressure >= 0.72
        || control.self_monitoring_need >= 0.78
        || control.prediction_error >= 0.72
        || control.self_model_error >= 0.70
        || control.calibration_brier_score >= 0.65
        || control.expected_calibration_error >= 0.65
        || control.fear >= 0.72
        || control.anger >= 0.72
        || control.repair >= 0.70
    {
        MAX_REVIEW_ROUNDS
    } else {
        1
    }
}

fn explorer_temperature(control: ReasoningControl) -> f32 {
    (0.28
        + control.exploration * 0.28
        + control.curiosity * 0.12
        + control.epistemic_pressure * 0.10
        + control.attention_precision * 0.08
        + control.prediction_error * 0.08
        - control.cognitive_load * 0.12)
        .clamp(0.25, 0.8)
}

pub fn complexity_score(text: &str) -> u8 {
    let value = text.to_lowercase();
    let chars = text.chars().count();
    let mut score = u8::from(chars >= 160)
        + u8::from(chars >= 480)
        + u8::from(text.lines().count() >= 4)
        + u8::from(text.matches('?').count() + text.matches('？').count() >= 2);
    const MARKERS: &[&str] = &[
        "比較",
        "分析",
        "設計",
        "実装",
        "検証",
        "原因",
        "証明",
        "最適化",
        "デバッグ",
        "レビュー",
        "計画",
        "複数",
        "手順",
        "リスク",
        "要件",
        "アーキテクチャ",
        "推論",
        "数学",
        "数式",
        "コード",
        "バグ",
        "詳細",
        "評価",
        "改善",
        "compare",
        "analy",
        "design",
        "implement",
        "verify",
        "debug",
        "architecture",
        "prove",
        "proof",
        "optimiz",
        "refactor",
        "risk",
        "requirements",
        "reasoning",
        "benchmark",
        "security",
        "performance",
    ];
    score = score.saturating_add(
        MARKERS
            .iter()
            .filter(|m| value.contains(**m))
            .count()
            .min(3) as u8,
    );
    if [
        "必ず", "禁止", "制約", "条件", "must", "never", "only", "unless", "without",
    ]
    .iter()
    .any(|m| value.contains(m))
    {
        score = score.saturating_add(1);
    }
    if (text.contains('{') && text.contains('}')) || (text.contains("fn ") && text.contains("->")) {
        score = score.saturating_add(2);
    }
    score.min(10)
}

fn parse_plan(raw: &str) -> Option<TaskPlan> {
    let json = extract_json(raw)?;
    let mut plan: TaskPlan = serde_json::from_str(json).ok()?;
    if plan.summary.trim().is_empty()
        || plan.summary.len() > 500
        || !(2..=7).contains(&plan.subproblems.len())
        || plan.assumptions.len() > 5
        || !(2..=7).contains(&plan.verification_checks.len())
        || plan.formal_checks.len() > 4
        || plan.formal_proofs.len() > 2
        || plan.formal_operations.len() > 3
        || plan.formal_checks.iter().any(|check| {
            check.name.trim().is_empty()
                || check.name.len() > 120
                || check.name.chars().any(char::is_control)
                || check.premises.len() > MAX_LOGIC_PREMISES
        })
        || plan.formal_proofs.iter().any(|check| {
            check.name.trim().is_empty()
                || check.name.len() > 120
                || check.name.chars().any(char::is_control)
                || check.assumptions.len() > MAX_PROOF_ASSUMPTIONS
                || serde_json::to_vec(check).map_or(true, |bytes| bytes.len() > 16_384)
        })
        || plan.formal_operations.iter().any(|operation| {
            operation.name().trim().is_empty()
                || operation.name().len() > 120
                || operation.name().chars().any(char::is_control)
                || serde_json::to_vec(operation).map_or(true, |bytes| bytes.len() > 20_000)
        })
        || plan
            .subproblems
            .iter()
            .chain(&plan.assumptions)
            .chain(&plan.verification_checks)
            .any(|s| s.trim().is_empty() || s.len() > 500)
    {
        return None;
    }

    // Never trust the model's verdict, even if it emits this field itself.
    plan.formal_results.clear();
    for check in &plan.formal_checks {
        let result = check_entailment(&check.premises, &check.conclusion).ok()?;
        plan.formal_results.push(FormalLogicResult {
            name: check.name.clone(),
            status: result.status,
            atoms: result.atoms,
            assignments_examined: result.assignments_examined,
            counterexample: result.counterexample,
        });
    }
    plan.formal_proof_results.clear();
    for check in &plan.formal_proofs {
        match verify_proof(&check.proof, &check.assumptions) {
            Ok(result) => plan.formal_proof_results.push(FormalProofResult {
                name: check.name.clone(),
                status: "verified".into(),
                conclusion: Some(result.conclusion),
                checked_steps: result.checked_steps,
                reason: None,
            }),
            Err(error) => plan.formal_proof_results.push(FormalProofResult {
                name: check.name.clone(),
                status: "rejected".into(),
                conclusion: None,
                checked_steps: 0,
                reason: Some(error.to_string()),
            }),
        }
    }
    plan.formal_operation_results.clear();
    for operation in &plan.formal_operations {
        let (operation_name, status, detail, reason) = match operation {
            FormalOperation::PolynomialIdentity { left, right, .. } => {
                match prove_polynomial_identity(left, right) {
                    Ok(result) => (
                        "polynomial_identity",
                        if result.valid { "verified" } else { "refuted" },
                        serde_json::to_value(result).ok(),
                        None,
                    ),
                    Err(error) => (
                        "polynomial_identity",
                        "rejected",
                        None,
                        Some(error.to_string()),
                    ),
                }
            }
            FormalOperation::LinearEquation { equation, .. } => {
                match solve_linear_equation(equation) {
                    Ok(result) => {
                        let status = match result.status {
                            LinearEquationStatus::Solved => "solved",
                            LinearEquationStatus::Identity => "identity",
                            LinearEquationStatus::NoSolution => "no_solution",
                        };
                        (
                            "linear_equation",
                            status,
                            serde_json::to_value(result).ok(),
                            None,
                        )
                    }
                    Err(error) => (
                        "linear_equation",
                        "rejected",
                        None,
                        Some(error.to_string()),
                    ),
                }
            }
            FormalOperation::FiniteConstraints {
                domains,
                constraints,
                ..
            } => {
                let budget = MAX_FINITE_SEARCH_STATES.min(100_000);
                match solve_finite_constraints(domains, constraints, budget) {
                    Ok(result) => {
                        let status = if result.solution_count == 0 {
                            "no_solution"
                        } else {
                            "solved"
                        };
                        (
                            "finite_constraints",
                            status,
                            serde_json::to_value(result).ok(),
                            None,
                        )
                    }
                    Err(error) => (
                        "finite_constraints",
                        "rejected",
                        None,
                        Some(error.to_string()),
                    ),
                }
            }
        };
        plan.formal_operation_results.push(FormalOperationResult {
            name: operation.name().to_owned(),
            operation: operation_name.into(),
            status: status.into(),
            detail,
            reason,
        });
    }
    Some(plan)
}

fn parse_review(raw: &str) -> Option<ReviewReport> {
    let json = extract_json(raw)?;
    let report: ReviewReport = serde_json::from_str(json).ok()?;
    if report.issues.len() > 8
        || report.corrections.len() > 8
        || report
            .issues
            .iter()
            .chain(&report.corrections)
            .any(|s| s.trim().is_empty() || s.len() > 600)
    {
        return None;
    }
    Some(report)
}

fn extract_json(raw: &str) -> Option<&str> {
    let start = raw.find('{')?;
    let end = raw.rfind('}')?;
    (end > start).then_some(&raw[start..=end])
}

fn fallback_plan() -> TaskPlan {
    TaskPlan {
        summary: "Solve the request while preserving explicit constraints.".into(),
        subproblems: vec![
            "Identify the requested outcome, constraints, and dependencies.".into(),
            "Develop a complete solution and check edge cases.".into(),
        ],
        assumptions: Vec::new(),
        verification_checks: vec![
            "Check factual support and distinguish assumptions from facts.".into(),
            "Check consistency, completeness, and failure cases.".into(),
        ],
        formal_checks: Vec::new(),
        formal_results: Vec::new(),
        formal_proofs: Vec::new(),
        formal_proof_results: Vec::new(),
        formal_operations: Vec::new(),
        formal_operation_results: Vec::new(),
    }
}

fn bounded_text(value: &str, limit: usize) -> String {
    let mut end = 0;
    for (index, ch) in value.char_indices() {
        let next = index + ch.len_utf8();
        if next > limit {
            break;
        }
        end = next;
    }
    value[..end].to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn routing_handles_simple_and_complex_requests() {
        assert_eq!(complexity_score("こんにちは"), 0);
        assert!(complexity_score("この設計を比較して、性能と安全性を分析してください。") >= 2);
        assert!(complexity_score("次のコードを修正してください。 fn main() {}") >= 2);
    }
    #[test]
    fn policy_parser_is_strict() {
        assert_eq!(parse_policy("AUTO").unwrap(), ReasoningPolicy::Auto);
        assert_eq!(parse_policy(" deep ").unwrap(), ReasoningPolicy::Deep);
        assert_eq!(parse_policy("direct").unwrap(), ReasoningPolicy::Direct);
        assert!(parse_policy("automatic").is_err());
    }
    #[test]
    fn pathos_drives_can_trigger_deeper_reasoning_and_more_audits() {
        let exploratory = ReasoningControl {
            exploration: 0.82,
            curiosity: 0.9,
            ..ReasoningControl::default()
        };
        assert!(drive_requests_deliberation(exploratory));
        assert_eq!(selected_review_budget(exploratory), 1);

        let verification = ReasoningControl {
            verification: 0.9,
            cognitive_tension: 0.85,
            ..ReasoningControl::default()
        };
        assert!(drive_requests_deliberation(verification));
        assert_eq!(selected_review_budget(verification), MAX_REVIEW_ROUNDS);
    }

    #[test]
    fn epistemic_pressure_and_metacognitive_error_escalate_reasoning() {
        let unresolved = ReasoningControl {
            epistemic_pressure: 0.82,
            ..ReasoningControl::default()
        };
        assert!(drive_requests_deliberation(unresolved));
        assert_eq!(selected_review_budget(unresolved), MAX_REVIEW_ROUNDS);

        let calibration = ReasoningControl {
            self_monitoring_need: 0.84,
            prediction_error: 0.76,
            ..ReasoningControl::default()
        };
        assert!(drive_requests_deliberation(calibration));
        assert_eq!(selected_review_budget(calibration), MAX_REVIEW_ROUNDS);

        let low_memory = ReasoningControl {
            memory_confidence: 0.05,
            cognitive_load: 0.5,
            ..ReasoningControl::default()
        };
        assert!(drive_requests_deliberation(low_memory));

        let self_model_miss = ReasoningControl {
            self_model_error: 0.82,
            ..ReasoningControl::default()
        };
        assert!(drive_requests_deliberation(self_model_miss));
        assert_eq!(selected_review_budget(self_model_miss), MAX_REVIEW_ROUNDS);
    }

    #[test]
    fn calibration_drift_escalates_reasoning_and_review_budget() {
        let calibration = ReasoningControl {
            calibration_brier_score: 0.72,
            expected_calibration_error: 0.68,
            ..ReasoningControl::default()
        };
        assert!(drive_requests_deliberation(calibration));
        assert_eq!(selected_review_budget(calibration), MAX_REVIEW_ROUNDS);
    }

    #[test]
    fn grounded_fear_anger_and_repair_pressure_trigger_deliberation() {
        for control in [
            ReasoningControl {
                fear: 0.8,
                ..ReasoningControl::default()
            },
            ReasoningControl {
                anger: 0.8,
                ..ReasoningControl::default()
            },
            ReasoningControl {
                repair: 0.8,
                ..ReasoningControl::default()
            },
        ] {
            let control = bounded_control(control);
            assert!(drive_requests_deliberation(control));
            assert_eq!(selected_review_budget(control), MAX_REVIEW_ROUNDS);
        }
    }

    #[test]
    fn care_trust_love_and_attachment_do_not_grant_reasoning_authority() {
        let control = bounded_control(ReasoningControl {
            care: 1.0,
            trust: 1.0,
            love: 1.0,
            attachment: 1.0,
            ..ReasoningControl::default()
        });
        assert!(!drive_requests_deliberation(control));
        assert_eq!(selected_review_budget(control), 1);
    }

    #[test]
    fn pathos_control_values_are_bounded_before_routing() {
        let control = bounded_control(ReasoningControl {
            exploration: f32::NAN,
            verification: 1.5,
            protection: -0.2,
            replanning: 0.4,
            curiosity: f32::INFINITY,
            alarm: 0.8,
            cognitive_tension: 0.7,
            ..ReasoningControl::default()
        });
        assert_eq!(control.exploration, 0.0);
        assert_eq!(control.verification, 1.0);
        assert_eq!(control.protection, 0.0);
        assert_eq!(control.curiosity, 0.0);
        assert!((0.25..=0.8).contains(&explorer_temperature(control)));
    }

    #[test]
    fn truncation_preserves_utf8() {
        assert_eq!(bounded_text("AOI推論能力", 5), "AOI");
    }
    #[test]
    fn formal_logic_check_proves_modus_ponens_in_the_planner_path() {
        let plan = r#"{"summary":"Check implication","subproblems":["Encode premises","Check entailment"],"assumptions":[],"verification_checks":["Inspect counterexamples","Confirm entailment"],"formal_checks":[{"name":"modus ponens","premises":[{"kind":"implies","antecedent":{"kind":"atom","symbol":"P"},"consequent":{"kind":"atom","symbol":"Q"}},{"kind":"atom","symbol":"P"}],"conclusion":{"kind":"atom","symbol":"Q"}}]}"#;
        let parsed = parse_plan(plan).unwrap();
        assert_eq!(parsed.formal_results.len(), 1);
        assert_eq!(parsed.formal_results[0].status, EntailmentStatus::Entailed);
        assert_eq!(parsed.formal_results[0].assignments_examined, 4);
        let json = serde_json::to_string(&parsed).unwrap();
        assert!(json.contains("modus ponens"));
        assert!(json.contains("entailed"));
    }

    #[test]
    fn formal_logic_check_surfaces_counterexamples_and_inconsistent_premises() {
        let not_entailed = r#"{"summary":"Check implication","subproblems":["Encode premise","Check conclusion"],"assumptions":[],"verification_checks":["Inspect result","Review counterexample"],"formal_checks":[{"name":"missing premise","premises":[{"kind":"implies","antecedent":{"kind":"atom","symbol":"P"},"consequent":{"kind":"atom","symbol":"Q"}}],"conclusion":{"kind":"atom","symbol":"Q"}}]}"#;
        let parsed = parse_plan(not_entailed).unwrap();
        assert_eq!(
            parsed.formal_results[0].status,
            EntailmentStatus::NotEntailed
        );
        assert_eq!(
            parsed.formal_results[0]
                .counterexample
                .as_ref()
                .and_then(|witness| witness.get("P")),
            Some(&false)
        );

        let forged_result = not_entailed.replace(
            r#""formal_checks":"#,
            r#""formal_results":[{"name":"forged","status":"entailed","atoms":[],"assignments_examined":1,"counterexample":null}],"formal_checks":"#,
        );
        let parsed = parse_plan(&forged_result).unwrap();
        assert_eq!(parsed.formal_results[0].name, "missing premise");
        assert_eq!(
            parsed.formal_results[0].status,
            EntailmentStatus::NotEntailed
        );

        let inconsistent = r#"{"summary":"Check contradiction","subproblems":["Encode premises","Check consistency"],"assumptions":[],"verification_checks":["Inspect premise set","Reject vacuous result"],"formal_checks":[{"name":"contradiction","premises":[{"kind":"atom","symbol":"P"},{"kind":"not","operand":{"kind":"atom","symbol":"P"}}],"conclusion":{"kind":"atom","symbol":"Q"}}]}"#;
        let parsed = parse_plan(inconsistent).unwrap();
        assert_eq!(
            parsed.formal_results[0].status,
            EntailmentStatus::InconsistentPremises
        );
    }

    #[test]
    fn structured_parsers_enforce_schema() {
        let plan = r#"{"summary":"Solve task","subproblems":["A","B"],"assumptions":[],"verification_checks":["C","D"]}"#;
        assert!(parse_plan(plan).is_some());
        assert!(parse_plan(r#"{"summary":"x","subproblems":["A"],"assumptions":[],"verification_checks":["C","D"]}"#).is_none());
        assert!(parse_review(r#"{"decision":"accept","issues":[],"corrections":[]}"#).is_some());
        assert!(parse_review(r#"{"decision":"maybe","issues":[],"corrections":[]}"#).is_none());
    }

    #[test]
    fn planner_formal_certificates_and_operations_are_recomputed_locally() {
        let p = serde_json::json!({"op":"atom","name":"P","args":[]});
        let q = serde_json::json!({"op":"atom","name":"Q","args":[]});
        let implication = serde_json::json!({
            "op":"implies",
            "left":p,
            "right":q
        });
        let raw = serde_json::json!({
            "summary":"Solve and verify the symbolic task.",
            "subproblems":["Check the algebraic identity.","Solve the equation."],
            "assumptions":[],
            "verification_checks":["Verify each exact result.","Check finite constraints."],
            "formal_checks":[],
            "formal_proofs":[{
                "name":"modus ponens",
                "assumptions":[implication.clone(), p.clone()],
                "proof":{
                    "rule":"implies_elim",
                    "implication":{"rule":"assumption","formula":implication},
                    "argument":{"rule":"assumption","formula":p}
                }
            }],
            "formal_proof_results":[{
                "name":"untrusted model claim",
                "status":"verified",
                "conclusion":{"op":"true"},
                "checked_steps":0,
                "reason":null
            }],
            "formal_operations":[
                {
                    "operation":"polynomial_identity",
                    "name":"binomial square",
                    "left":"(x + 1)^2",
                    "right":"x^2 + 2*x + 1"
                },
                {
                    "operation":"linear_equation",
                    "name":"solve x",
                    "equation":"2*x + 3 = 11"
                },
                {
                    "operation":"finite_constraints",
                    "name":"ordered pair",
                    "domains":{
                        "x":[{"type":"integer","value":1},{"type":"integer","value":2}],
                        "y":[{"type":"integer","value":1},{"type":"integer","value":2}]
                    },
                    "constraints":[{
                        "op":"less_than",
                        "left":{"op":"variable","name":"x"},
                        "right":{"op":"variable","name":"y"}
                    }]
                }
            ]
        });
        let plan = parse_plan(&raw.to_string()).unwrap();
        assert_eq!(plan.formal_proof_results.len(), 1);
        assert_eq!(plan.formal_proof_results[0].name, "modus ponens");
        assert_eq!(plan.formal_proof_results[0].status, "verified");
        assert_eq!(plan.formal_proof_results[0].checked_steps, 3);

        assert_eq!(plan.formal_operation_results.len(), 3);
        assert_eq!(plan.formal_operation_results[0].status, "verified");
        assert_eq!(plan.formal_operation_results[1].status, "solved");
        assert_eq!(
            plan.formal_operation_results[1].detail.as_ref().unwrap()["exact_value"],
            "4"
        );
        assert_eq!(plan.formal_operation_results[2].status, "solved");
        assert_eq!(
            plan.formal_operation_results[2].detail.as_ref().unwrap()["solution_count"],
            1
        );
    }

    #[test]
    fn planner_rejects_invalid_proof_certificates_without_trusting_model_verdicts() {
        let raw = serde_json::json!({
            "summary":"Verify a proposed proof.",
            "subproblems":["Read the assumptions.","Check the proof."],
            "assumptions":[],
            "verification_checks":["Reject unsupported assumptions.","Keep the plan usable."],
            "formal_checks":[],
            "formal_proofs":[{
                "name":"unsupported claim",
                "assumptions":[],
                "proof":{
                    "rule":"assumption",
                    "formula":{"op":"atom","name":"R","args":[]}
                }
            }],
            "formal_proof_results":[{
                "name":"fake verified result",
                "status":"verified",
                "conclusion":{"op":"true"},
                "checked_steps":999,
                "reason":null
            }]
        });
        let plan = parse_plan(&raw.to_string()).unwrap();
        assert_eq!(plan.formal_proof_results.len(), 1);
        assert_eq!(plan.formal_proof_results[0].status, "rejected");
        assert_eq!(
            plan.formal_proof_results[0].reason.as_deref(),
            Some("FormulaMismatch")
        );
    }


    #[test]
    fn planner_rejects_invalid_arithmetic_and_finite_constraint_claims() {
        let raw = serde_json::json!({
            "summary":"Check two formal operations.",
            "subproblems":["Parse the equation.","Check the finite domain."],
            "assumptions":[],
            "verification_checks":["Reject nonlinear equations.","Reject undeclared variables."],
            "formal_checks":[],
            "formal_operations":[
                {
                    "operation":"linear_equation",
                    "name":"nonlinear",
                    "equation":"x^2 = 4"
                },
                {
                    "operation":"finite_constraints",
                    "name":"unknown variable",
                    "domains":{"x":[{"type":"integer","value":1}]},
                    "constraints":[{
                        "op":"equal",
                        "left":{"op":"variable","name":"y"},
                        "right":{"op":"literal","value":{"type":"integer","value":1}}
                    }]
                }
            ]
        });
        let plan = parse_plan(&raw.to_string()).unwrap();
        assert_eq!(plan.formal_operation_results.len(), 2);
        assert_eq!(plan.formal_operation_results[0].status, "rejected");
        assert_eq!(plan.formal_operation_results[1].status, "rejected");
    }
}
