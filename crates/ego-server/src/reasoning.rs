use serde::Serialize;

use crate::cognition::ReasoningControl;
use crate::native_cognition::{self, LearningState};
use crate::sessions::StoredMessage;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningPolicy {
    Auto,
    Deep,
    Direct,
}

impl ReasoningPolicy {
    pub fn from_env() -> Result<Self, String> {
        let value = std::env::var("AOI_REASONING_MODE").unwrap_or_else(|_| "auto".into());
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "deep" => Ok(Self::Deep),
            "direct" => Ok(Self::Direct),
            _ => Err("AOI_REASONING_MODE must be auto, deep, or direct".into()),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Deep => "deep",
            Self::Direct => "direct",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ReasoningTelemetry {
    pub mode: &'static str,
    pub complexity_score: u8,
    pub provider_calls: u8,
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
    pub curiosity_pressure: f32,
    pub alarm_pressure: f32,
    pub cognitive_tension_pressure: f32,
    pub cognitive_load: f32,
    pub attention_precision: f32,
    pub plan_valid: bool,
    pub parse_confidence: f32,
    pub concept_count: u16,
    pub contradiction_count: u16,
    pub reference_count: u16,
    pub linguistic_morpheme_count: u16,
    pub linguistic_bunsetsu_count: u16,
    pub linguistic_frame_count: u16,
    pub linguistic_ambiguity_count: u16,
    pub linguistic_confidence: f32,
    pub candidate_strategy_count: u16,
    pub parse_strategy_reliability: f32,
    pub parallel_analysis: bool,
    pub analysis_tracks: u8,
    pub review_rounds: u8,
    pub review_performed: bool,
    pub review_valid: bool,
    pub structural_checks: u8,
    pub structural_failures: u8,
    pub revision_rounds: u8,
    pub revision_applied: bool,
    pub review_status: &'static str,
}

#[derive(Debug, Clone, Copy)]
pub struct ReasoningInput<'a> {
    pub history: &'a [StoredMessage],
    pub user_message: &'a str,
    pub memory_context: &'a str,
    pub knowledge_context: &'a str,
    pub plan_context: &'a str,
    pub plan_valid: bool,
}

pub fn generate(
    policy: ReasoningPolicy,
    input: ReasoningInput<'_>,
    control: ReasoningControl,
    learning: &LearningState,
) -> (String, ReasoningTelemetry) {
    let ReasoningInput {
        history,
        user_message,
        memory_context,
        knowledge_context,
        plan_context,
        plan_valid,
    } = input;
    let history_text: Vec<String> = history
        .iter()
        .rev()
        .take(32)
        .rev()
        .map(|m| format!("{}: {}", m.role, truncate(&m.content, 400)))
        .collect();
    let recalled_memories = extract_recalled_memory_items(memory_context);
    let result = native_cognition::analyze_with_memory(
        user_message,
        &history_text,
        &recalled_memories,
        learning,
    );
    let lexical_diversity = result
        .parsed
        .tokens
        .iter()
        .map(|token| token.normalized.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    let concept_count = result.concepts.concepts.len();
    let relation_count = result.concepts.relations.len();
    let supported_concepts = result
        .concepts
        .concepts
        .values()
        .filter(|concept| !concept.evidence.is_empty() && !concept.attributes.is_empty())
        .count();
    let numeric_tokens = result
        .parsed
        .tokens
        .iter()
        .filter(|token| token.kind == native_cognition::TokenKind::Number)
        .count();
    let ordered_tokens = result
        .parsed
        .tokens
        .windows(2)
        .all(|pair| pair[0].index < pair[1].index);
    let fact_count = result.knowledge.facts.len();
    let inferred_count = result.inferred_facts.len();
    let contradiction_count = result.contradictions.len();
    let reference_count = result.parsed.references.len();
    let candidate_strategy_count = learning.candidate_rules.len();
    let parse_strategy_reliability = learning.reliability("semantic_parse");
    let score = result
        .parsed
        .tokens
        .len()
        .saturating_add(result.parsed.clauses.len() * 2)
        .saturating_add(result.parsed.constraints.len() * 2)
        .saturating_add(concept_count.min(2))
        .min(10) as u8;
    let drive_triggered = control.exploration >= 0.55
        || control.verification >= 0.55
        || control.protection >= 0.62
        || control.replanning >= 0.58
        || control.curiosity >= 0.60
        || control.alarm >= 0.62
        || control.cognitive_tension >= 0.58
        || control.epistemic_pressure >= 0.48
        || control.self_monitoring_need >= 0.62
        || control.prediction_error >= 0.48
        || control.self_model_error >= 0.48
        || (control.alarm >= 0.45 && control.attention_precision >= 0.75);
    let deliberate = match policy {
        ReasoningPolicy::Direct => false,
        ReasoningPolicy::Deep => true,
        ReasoningPolicy::Auto => score >= 3 || drive_triggered,
    };
    let review = deliberate.then(|| native_cognition::review_result(&result));
    let has_context = !history_text.is_empty()
        || !recalled_memories.is_empty()
        || !knowledge_context.trim().is_empty()
        || !plan_context.trim().is_empty();
    let mut reply = result.response;
    if deliberate
        && result.plan.is_none()
        && result.parsed.intent != native_cognition::Intent::Greeting
    {
        reply.push_str(" 追加の検討では、前提・反例・実行可能性を分けて確認する必要があります。");
    }
    if let Some(report) = &review {
        if report.passed() {
            reply.push_str(&format!(
                " 構造整合性監査: {}項目を確認し、すべて整合しました。",
                report.checks
            ));
        } else {
            reply.push_str(&format!(
                " 構造整合性監査: {}項目中{}項目に不整合を検出しました。該当結果は確定扱いしません。",
                report.checks,
                report.failures.len()
            ));
        }
    }
    if deliberate && result.parsed.intent != native_cognition::Intent::Greeting {
        reply.push_str(&format!(
            " 内部解析: 語彙多様度{}、概念{}件（根拠付き{}件）、関係{}件、命題{}件、導出{}件。",
            lexical_diversity,
            concept_count,
            supported_concepts,
            relation_count,
            fact_count,
            inferred_count
        ));
        if contradiction_count > 0 {
            reply.push_str(&format!(
                " 矛盾検出: {}組。確定せず保留します。",
                contradiction_count
            ));
        }
        if reference_count > 0 {
            reply.push_str(&format!(" 照応候補: {}件。", reference_count));
        }
        if let Some(concept) = result.concepts.concepts.values().next() {
            reply.push_str(&format!(" 代表概念: {}（{}）。", concept.label, concept.id));
        }
        if let Some(relation) = result.concepts.relations.iter().next() {
            reply.push_str(&format!(
                " 抽出関係: {:?} {} → {}。",
                relation.kind, relation.from, relation.to
            ));
        }
        if let Some(fact) = result.knowledge.facts.first() {
            reply.push_str(&format!(
                " 根拠文: 「{}」{}。",
                truncate(&fact.evidence, 60),
                if fact.negated {
                    "（否定命題）"
                } else {
                    ""
                }
            ));
        }
        reply.push_str(&format!(
            " 数値トークン{}件、トークン順序{}。",
            numeric_tokens,
            if ordered_tokens { "正常" } else { "異常" }
        ));
        if let Some(plan) = &result.plan {
            if !plan.unresolved_constraints.is_empty() {
                reply.push_str(&format!(
                    " 未解決制約{}件を保持しています。",
                    plan.unresolved_constraints.len()
                ));
            }
            if !plan.assumptions.is_empty() {
                reply.push_str(&format!(" 仮定{}件。", plan.assumptions.len()));
            }
        }
    }
    if !has_context && result.confidence < 0.35 {
        reply.push_str(" 入力文だけでは文脈が不足しているため、確定的な解釈は避けています。");
    }

    append_context_section(
        &mut reply,
        "関連する保存知識候補（未検証・反対証拠を含む）",
        knowledge_context,
        8,
        2_400,
    );
    let plan_body = plan_context
        .strip_prefix("PLAN STATE (proposed; no steps are marked completed):\n")
        .unwrap_or(plan_context);
    append_context_section(
        &mut reply,
        "実行計画案（提案・未実行）",
        plan_body,
        32,
        6_000,
    );
    let telemetry = ReasoningTelemetry {
        mode: if deliberate {
            "native_symbolic_deliberation"
        } else {
            "native_symbolic_direct"
        },
        complexity_score: score,
        provider_calls: 0,
        learning_extraction_calls: 0,
        learning_extraction_succeeded: false,
        drive_triggered_deliberation: drive_triggered,
        review_budget: u8::from(review.is_some()),
        exploration_pressure: bounded(control.exploration * 0.65 + control.curiosity * 0.35),
        verification_pressure: bounded(control.verification),
        protection_pressure: bounded(control.protection),
        replanning_pressure: bounded(control.replanning),
        epistemic_pressure: bounded(control.epistemic_pressure),
        self_monitoring_pressure: bounded(control.self_monitoring_need),
        prediction_error_pressure: bounded(control.prediction_error),
        memory_confidence: bounded(control.memory_confidence),
        self_model_error: bounded(control.self_model_error),
        curiosity_pressure: bounded(control.curiosity),
        alarm_pressure: bounded(control.alarm),
        cognitive_tension_pressure: bounded(control.cognitive_tension),
        cognitive_load: bounded(control.cognitive_load),
        attention_precision: bounded(control.attention_precision),
        plan_valid,
        parse_confidence: result.confidence,
        concept_count: concept_count.min(u16::MAX as usize) as u16,
        contradiction_count: contradiction_count.min(u16::MAX as usize) as u16,
        reference_count: reference_count.min(u16::MAX as usize) as u16,
        linguistic_morpheme_count: result
            .parsed
            .linguistic_morpheme_count
            .min(u16::MAX as usize) as u16,
        linguistic_bunsetsu_count: result
            .parsed
            .linguistic_bunsetsu_count
            .min(u16::MAX as usize) as u16,
        linguistic_frame_count: result.parsed.linguistic_frame_count.min(u16::MAX as usize) as u16,
        linguistic_ambiguity_count: result
            .parsed
            .linguistic_ambiguity_count
            .min(u16::MAX as usize) as u16,
        linguistic_confidence: bounded(result.parsed.linguistic_confidence),
        candidate_strategy_count: candidate_strategy_count.min(u16::MAX as usize) as u16,
        parse_strategy_reliability,
        parallel_analysis: false,
        analysis_tracks: 1,
        review_rounds: u8::from(review.is_some()),
        review_performed: review.is_some(),
        review_valid: review.as_ref().is_some_and(|report| report.passed()),
        structural_checks: review.as_ref().map(|report| report.checks).unwrap_or(0),
        structural_failures: review
            .as_ref()
            .map(|report| report.failures.len().min(u8::MAX as usize) as u8)
            .unwrap_or(0),
        revision_rounds: 0,
        revision_applied: false,
        review_status: match &review {
            Some(report) if report.passed() => "native_structural_audit_passed",
            Some(_) => "native_structural_audit_flagged",
            None => "not_requested",
        },
    };
    (reply, telemetry)
}

fn append_context_section(
    reply: &mut String,
    heading: &str,
    context: &str,
    max_lines: usize,
    max_chars: usize,
) {
    let mut section = String::new();
    let mut character_count = 0usize;
    for line in context.lines().take(max_lines) {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        for character in line.chars() {
            if character_count >= max_chars {
                break;
            }
            if !character.is_control() || character == '\t' {
                section.push(character);
                character_count += 1;
            }
        }
        if character_count >= max_chars {
            break;
        }
        section.push('\n');
        character_count += 1;
    }
    if !section.trim().is_empty() {
        reply.push_str("\n\n");
        reply.push_str(heading);
        reply.push_str(":\n");
        reply.push_str(section.trim_end());
    }
}

pub(crate) fn extract_recalled_memory_items(memory_context: &str) -> Vec<String> {
    memory_context
        .lines()
        .filter_map(|line| {
            let entry = line.trim().strip_prefix("- [")?;
            let (_, content) = entry.split_once("] ")?;
            let content = content
                .split_once(" (confidence ")
                .map(|(value, _)| value)
                .unwrap_or(content)
                .trim();
            (!content.is_empty() && content.len() <= 1_200).then(|| content.to_owned())
        })
        .take(12)
        .collect()
}

fn bounded(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn truncate(value: &str, max_chars: usize) -> String {
    let mut out: String = value.chars().take(max_chars).collect();
    if value.chars().count() > max_chars {
        out.push('…');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input<'a>(
        history: &'a [StoredMessage],
        user_message: &'a str,
        memory_context: &'a str,
        knowledge_context: &'a str,
        plan_context: &'a str,
        plan_valid: bool,
    ) -> ReasoningInput<'a> {
        ReasoningInput {
            history,
            user_message,
            memory_context,
            knowledge_context,
            plan_context,
            plan_valid,
        }
    }

    fn control() -> ReasoningControl {
        ReasoningControl::default()
    }

    #[test]
    fn native_path_never_calls_a_provider() {
        let (_, telemetry) = generate(
            ReasoningPolicy::Auto,
            input(&[], "こんにちは", "", "", "", false),
            control(),
            &LearningState::default(),
        );
        assert_eq!(telemetry.provider_calls, 0);
        assert!(telemetry.mode.starts_with("native_"));
    }

    #[test]
    fn retrieved_user_memory_reaches_native_coreference_analysis() {
        let history = vec![];
        let memory = "PERSISTENT USER MEMORY\n- [project] AOIは独自の認知システムです。 (confidence 0.90, reinforced 2, source quote: AOIは独自の認知システムです。)\n";
        let (_, telemetry) = generate(
            ReasoningPolicy::Direct,
            input(&history, "それは学習します。", memory, "", "", false),
            control(),
            &LearningState::default(),
        );
        assert_eq!(telemetry.reference_count, 1);
    }

    #[test]
    fn retrieved_knowledge_is_labelled_and_proposed_plan_is_exposed() {
        let (reply, _) = generate(
            ReasoningPolicy::Direct,
            input(
                &[],
                "計画を作ってください。",
                "",
                "AOI uses local inference [status=Disputed, confidence=0.35, evidence=2, support=1, counter=1, legacy_unknown=0]",
                "PLAN STATE (proposed; no steps are marked completed):\n1. [Pending] Verify the repository state | dependencies=[] | preconditions=[]",
                true,
            ),
            control(),
            &LearningState::default(),
        );
        assert!(reply.contains("保存知識候補（未検証"));
        assert!(reply.contains("status=Disputed"));
        assert!(reply.contains("実行計画案（提案・未実行）"));
        assert!(reply.contains("1. [Pending] Verify the repository state"));
    }

    #[test]
    fn exploration_and_affect_signals_can_trigger_auto_deliberation() {
        for control in [
            ReasoningControl {
                exploration: 0.8,
                ..ReasoningControl::default()
            },
            ReasoningControl {
                curiosity: 0.8,
                ..ReasoningControl::default()
            },
            ReasoningControl {
                cognitive_tension: 0.8,
                ..ReasoningControl::default()
            },
            ReasoningControl {
                alarm: 0.8,
                attention_precision: 0.8,
                ..ReasoningControl::default()
            },
        ] {
            let (_, telemetry) = generate(
                ReasoningPolicy::Auto,
                input(&[], "少し複雑な課題を検討します。", "", "", "", false),
                control,
                &LearningState::default(),
            );
            assert!(telemetry.drive_triggered_deliberation);
            assert!(telemetry.mode.contains("deliberation"));
        }
    }

    #[test]
    fn policy_and_pathos_can_select_deeper_analysis() {
        let c = ReasoningControl {
            verification: 0.9,
            ..ReasoningControl::default()
        };
        let (_, telemetry) = generate(
            ReasoningPolicy::Auto,
            input(&[], "計画を検証してください", "", "", "", false),
            c,
            &LearningState::default(),
        );
        assert!(telemetry.drive_triggered_deliberation);
        assert_eq!(telemetry.review_budget, 1);
        assert!(telemetry.review_performed);
        assert_eq!(telemetry.review_rounds, 1);
        assert!(telemetry.mode.contains("deliberation"));
    }
}
