use serde::{Deserialize, Serialize};

use crate::provider::{OpenAiCompatibleProvider, ProviderError};
use crate::sessions::StoredMessage;

const PLAN_MAX_TOKENS: u32 = 768;
const SOLUTION_MAX_TOKENS: u32 = 3072;
const REVIEW_MAX_TOKENS: u32 = 768;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningPolicy {
    Auto,
    Deep,
    Direct,
}

impl ReasoningPolicy {
    pub fn from_env() -> Result<Self, String> {
        let configured = std::env::var("EGO_REASONING_MODE").unwrap_or_else(|_| "auto".to_owned());
        parse_policy(&configured)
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
        _ => Err("EGO_REASONING_MODE must be one of: auto, deep, direct".into()),
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ReasoningTelemetry {
    pub mode: &'static str,
    pub complexity_score: u8,
    pub stages: u8,
    pub plan_created: bool,
    pub review_performed: bool,
    pub review_valid: bool,
    pub revision_applied: bool,
    pub review_status: &'static str,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ReasoningPlan {
    summary: String,
    subproblems: Vec<String>,
    assumptions: Vec<String>,
    verification_checks: Vec<String>,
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
    provider: &OpenAiCompatibleProvider,
    policy: ReasoningPolicy,
    system_prompt: &str,
    history: &[StoredMessage],
    user_message: &str,
) -> Result<(String, ReasoningTelemetry), ProviderError> {
    let complexity_score = complexity_score(user_message);
    let deliberate = match policy {
        ReasoningPolicy::Direct => false,
        ReasoningPolicy::Deep => true,
        ReasoningPolicy::Auto => complexity_score >= 2,
    };

    if !deliberate {
        let answer = provider
            .complete_with_options(
                system_prompt,
                history,
                user_message,
                SOLUTION_MAX_TOKENS,
                0.45,
            )
            .await?;
        return Ok((
            answer,
            ReasoningTelemetry {
                mode: "direct",
                complexity_score,
                stages: 1,
                plan_created: false,
                review_performed: false,
                review_valid: false,
                revision_applied: false,
                review_status: "not_applicable",
            },
        ));
    }

    let plan_prompt = format!(
        "{system_prompt}\n\n{}",
        "TASK PLANNING PROTOCOL\nYou are the task-planning stage of AOI. Convert the user's request into a compact execution plan. Identify the actual objective, constraints, dependencies, and likely edge cases. Do not answer the request yet. Do not reveal private chain-of-thought or narrate hidden reasoning. Return ONLY one JSON object with exactly these keys: summary (string), subproblems (array of 2-7 concise strings), assumptions (array of 0-5 strings; only state assumptions that are genuinely needed), verification_checks (array of 2-7 concrete checks). Do not include Markdown fences or prose outside JSON. Never invent facts or sources."
    );
    let raw_plan = provider
        .complete_with_options(&plan_prompt, history, user_message, PLAN_MAX_TOKENS, 0.1)
        .await?;
    let plan = parse_plan(&raw_plan).unwrap_or_else(fallback_plan);
    let plan_json = serde_json::to_string(&plan).unwrap_or_else(|_| "{}".to_owned());

    let solution_prompt = format!(
        "{system_prompt}\n\n{}",
        "DELIBERATIVE SOLUTION PROTOCOL\nSolve the user's request using the supplied task plan. Address each relevant subproblem, preserve all explicit constraints, and check edge cases before answering. Use accurate domain terminology. For mathematics, validate intermediate results and units. For code, check types, error paths, security, performance, and compatibility. Distinguish established facts from assumptions and inferences. Do not fabricate execution, tests, browsing, citations, or external verification. Answer in the same language as the user's request, using natural phrasing. Do not reveal private chain-of-thought; provide conclusions and concise, useful explanations only."
    );
    let solution_input = format!(
        "USER REQUEST\n{user_message}\n\nTASK PLAN (use as a checklist, not as evidence)\n{plan_json}\n\nProduce a complete candidate answer for the user."
    );
    let candidate = provider
        .complete_with_options(
            &solution_prompt,
            history,
            &solution_input,
            SOLUTION_MAX_TOKENS,
            0.35,
        )
        .await?;

    let review_prompt = format!(
        "{system_prompt}\n\n{}",
        "ADVERSARIAL REVIEW PROTOCOL\nYou are reviewing a candidate answer, not writing the final response yet. Inspect it for unsupported factual claims, invalid logic, missing requirements, contradictions, calculation errors, incorrect code assumptions, security and performance omissions, and unnatural language. Be strict but do not invent objections. You cannot browse or execute code; never imply that you independently verified external facts or ran tests. Do not reveal private chain-of-thought. Return ONLY one JSON object with exactly these keys: decision (accept or revise), issues (array of up to 8 concise concrete defects; empty if none), corrections (array of up to 8 actionable corrections; empty if none). If any material defect exists, choose revise. Do not include Markdown fences or prose outside JSON."
    );
    let review_input = format!(
        "ORIGINAL USER REQUEST\n{user_message}\n\nTASK PLAN\n{plan_json}\n\nCANDIDATE ANSWER TO REVIEW\n{candidate}"
    );
    let raw_review = match provider
        .complete_with_model(
            provider.reviewer_model(),
            &review_prompt,
            history,
            &review_input,
            REVIEW_MAX_TOKENS,
            0.1,
        )
        .await
    {
        Ok(review) => review,
        Err(_) => {
            return Ok((
                candidate,
                ReasoningTelemetry {
                    mode: "deliberative",
                    complexity_score,
                    stages: 2,
                    plan_created: true,
                    review_performed: false,
                    review_valid: false,
                    revision_applied: false,
                    review_status: "unavailable",
                },
            ));
        }
    };

    let parsed_review = parse_review(&raw_review);
    let review_valid = parsed_review.is_some();
    let (needs_revision, review_status, corrections) = match parsed_review {
        Some(report) => {
            let needs_revision = report.decision == ReviewDecision::Revise
                || !report.issues.is_empty()
                || !report.corrections.is_empty();
            let mut corrections = report.corrections;
            if needs_revision && !report.issues.is_empty() {
                corrections.extend(report.issues);
            }
            (
                needs_revision,
                if needs_revision { "revision_required" } else { "accepted" },
                corrections,
            )
        }
        None => (
            true,
            "review_format_invalid",
            vec!["The review response was not valid structured data. Re-check the candidate for factual support, completeness, consistency, and edge cases before returning it.".to_owned()],
        ),
    };

    if !needs_revision {
        return Ok((
            candidate,
            ReasoningTelemetry {
                mode: "deliberative",
                complexity_score,
                stages: 3,
                plan_created: true,
                review_performed: true,
                review_valid,
                revision_applied: false,
                review_status,
            },
        ));
    }

    let revision_prompt = format!(
        "{system_prompt}\n\n{}",
        "FINAL REVISION PROTOCOL\nRevise the candidate answer using the review findings. Fix substantive defects, not merely wording. Preserve correct material, all user constraints, and useful detail. If a point cannot be established from the available information, state the uncertainty instead of guessing. Do not claim browsing, code execution, tests, or verification that did not occur. Return only the final user-facing answer in the user's language. Never reveal private chain-of-thought, the hidden plan, or the raw review report."
    );
    let revision_input = format!(
        "ORIGINAL USER REQUEST\n{user_message}\n\nTASK PLAN\n{plan_json}\n\nCANDIDATE ANSWER\n{candidate}\n\nREVIEW FINDINGS TO ADDRESS\n- {}\n\nReturn the corrected final answer.",
        corrections.join("\n- ")
    );
    let revised = provider
        .complete_with_options(
            &revision_prompt,
            history,
            &revision_input,
            SOLUTION_MAX_TOKENS,
            0.25,
        )
        .await?;

    Ok((
        revised,
        ReasoningTelemetry {
            mode: "deliberative",
            complexity_score,
            stages: 4,
            plan_created: true,
            review_performed: true,
            review_valid,
            revision_applied: true,
            review_status,
        },
    ))
}

pub fn complexity_score(text: &str) -> u8 {
    let normalized = text.to_lowercase();
    let mut score = 0u8;
    let chars = text.chars().count();

    if chars >= 180 {
        score = score.saturating_add(1);
    }
    if chars >= 420 {
        score = score.saturating_add(1);
    }
    if text.lines().count() >= 3 {
        score = score.saturating_add(1);
    }
    if text.matches('?').count() + text.matches('？').count() >= 2 {
        score = score.saturating_add(1);
    }

    const COMPLEX_MARKERS: &[&str] = &[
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
        "どうすれば",
        "なぜ",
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
        "trade-off",
        "risk",
        "requirements",
        "step by step",
        "root cause",
        "reasoning",
    ];
    if COMPLEX_MARKERS
        .iter()
        .any(|marker| normalized.contains(marker))
    {
        score = score.saturating_add(2);
    }
    if text.contains("```")
        || (text.contains('{') && text.contains('}'))
        || (text.contains("fn ") && text.contains("->"))
    {
        score = score.saturating_add(2);
    }
    score.min(8)
}

fn parse_plan(raw: &str) -> Option<ReasoningPlan> {
    let json = extract_json_object(raw)?;
    let plan: ReasoningPlan = serde_json::from_str(json).ok()?;
    if plan.summary.trim().is_empty()
        || plan.summary.len() > 500
        || !(2..=7).contains(&plan.subproblems.len())
        || plan
            .subproblems
            .iter()
            .any(|item| item.trim().is_empty() || item.len() > 500)
        || plan.assumptions.len() > 5
        || plan.assumptions.iter().any(|item| item.len() > 500)
        || !(2..=7).contains(&plan.verification_checks.len())
        || plan
            .verification_checks
            .iter()
            .any(|item| item.trim().is_empty() || item.len() > 500)
    {
        return None;
    }
    Some(plan)
}

fn parse_review(raw: &str) -> Option<ReviewReport> {
    let json = extract_json_object(raw)?;
    let report: ReviewReport = serde_json::from_str(json).ok()?;
    if report.issues.len() > 8
        || report.corrections.len() > 8
        || report.issues.iter().any(|item| item.len() > 500)
        || report
            .corrections
            .iter()
            .any(|item| item.trim().is_empty() || item.len() > 500)
    {
        return None;
    }
    Some(report)
}

fn extract_json_object(raw: &str) -> Option<&str> {
    let start = raw.find('{')?;
    let end = raw.rfind('}')?;
    (end > start).then_some(&raw[start..=end])
}

fn fallback_plan() -> ReasoningPlan {
    ReasoningPlan {
        summary: "Resolve the user request while preserving its explicit constraints.".into(),
        subproblems: vec![
            "Identify the requested outcome, constraints, and dependencies.".into(),
            "Develop a complete solution and consider relevant edge cases.".into(),
        ],
        assumptions: Vec::new(),
        verification_checks: vec![
            "Check factual support and distinguish assumptions from established facts.".into(),
            "Check internal consistency, completeness, and relevant failure cases.".into(),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_policy_routes_simple_questions_to_direct_generation() {
        assert_eq!(complexity_score("こんにちは"), 0);
        assert_eq!(complexity_score("What does CPU stand for?"), 0);
    }

    #[test]
    fn complexity_markers_route_multistep_requests_to_deliberation() {
        assert!(complexity_score("この設計を比較して、性能と安全性を分析してください。") >= 2);
        assert!(
            complexity_score("Review this architecture and identify root cause and risks.") >= 2
        );
        assert!(complexity_score("次のコードを修正してください。 fn main() {}") >= 2);
    }

    #[test]
    fn policy_parser_accepts_supported_modes_and_rejects_typos() {
        assert_eq!(parse_policy("AUTO").unwrap(), ReasoningPolicy::Auto);
        assert_eq!(parse_policy(" deep ").unwrap(), ReasoningPolicy::Deep);
        assert_eq!(parse_policy("direct").unwrap(), ReasoningPolicy::Direct);
        assert!(parse_policy("automatic").is_err());
    }

    #[test]
    fn explicit_policy_names_are_stable() {
        assert_eq!(ReasoningPolicy::Direct.name(), "direct");
        assert_eq!(ReasoningPolicy::Deep.name(), "deep");
        assert_eq!(ReasoningPolicy::Auto.name(), "auto");
    }

    #[test]
    fn parser_accepts_json_inside_prose_but_rejects_invalid_plans() {
        let valid = r#"Plan follows: {"summary":"Solve the task","subproblems":["A","B"],"assumptions":[],"verification_checks":["C","D"]}"#;
        assert!(parse_plan(valid).is_some());
        assert!(parse_plan("{bad json}").is_none());
        assert!(parse_plan(r#"{"summary":"x","subproblems":["only one"],"assumptions":[],"verification_checks":["C","D"]}"#).is_none());
    }

    #[test]
    fn review_parser_requires_concrete_structured_findings() {
        let valid = r#"{"decision":"revise","issues":["A gap"],"corrections":["Add the missing condition"]}"#;
        let report = parse_review(valid).unwrap();
        assert_eq!(report.decision, ReviewDecision::Revise);
        assert!(parse_review(r#"{"decision":"maybe","issues":[],"corrections":[]}"#).is_none());
        assert!(parse_review(r#"{"decision":"accept","issues":[],"corrections":[""]}"#).is_none());
    }
}
