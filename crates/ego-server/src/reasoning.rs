use serde::Serialize;

use crate::cognition::ReasoningControl;
use crate::sessions::StoredMessage;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningPolicy { Auto, Deep, Direct }

impl ReasoningPolicy {
    pub fn from_env() -> Result<Self, String> {
        let value = std::env::var("AOI_REASONING_MODE").unwrap_or_else(|_| "auto".into());
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto), "deep" => Ok(Self::Deep), "direct" => Ok(Self::Direct),
            _ => Err("AOI_REASONING_MODE must be auto, deep, or direct".into()),
        }
    }
    pub fn name(self) -> &'static str {
        match self { Self::Auto => "auto", Self::Deep => "deep", Self::Direct => "direct" }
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
    pub plan_valid: bool,
    pub parallel_analysis: bool,
    pub analysis_tracks: u8,
    pub review_rounds: u8,
    pub review_performed: bool,
    pub review_valid: bool,
    pub revision_rounds: u8,
    pub revision_applied: bool,
    pub review_status: &'static str,
}

pub fn generate(
    policy: ReasoningPolicy,
    _system_context: &str,
    history: &[StoredMessage],
    user_message: &str,
    control: ReasoningControl,
) -> (String, ReasoningTelemetry) {
    let score = complexity_score(user_message);
    let deliberate = match policy {
        ReasoningPolicy::Direct => false,
        ReasoningPolicy::Deep => true,
        ReasoningPolicy::Auto => score >= 2 || control.verification > 0.7 || control.replanning > 0.7,
    };
    let reply = answer_locally(history, user_message, deliberate);
    let telemetry = ReasoningTelemetry {
        mode: if deliberate { "native_deliberative" } else { "native_direct" },
        complexity_score: score,
        provider_calls: 0,
        learning_extraction_calls: 0,
        learning_extraction_succeeded: false,
        drive_triggered_deliberation: false,
        review_budget: if deliberate { 1 } else { 0 },
        exploration_pressure: (control.exploration * 0.65 + control.curiosity * 0.35).clamp(0.0, 1.0),
        verification_pressure: finite(control.verification),
        protection_pressure: finite(control.protection),
        replanning_pressure: finite(control.replanning),
        epistemic_pressure: finite(control.epistemic_pressure),
        self_monitoring_pressure: finite(control.self_monitoring_need),
        prediction_error_pressure: finite(control.prediction_error),
        memory_confidence: finite(control.memory_confidence),
        self_model_error: finite(control.self_model_error),
        plan_valid: deliberate,
        parallel_analysis: false,
        analysis_tracks: if deliberate { 1 } else { 0 },
        review_rounds: 0,
        review_performed: false,
        review_valid: false,
        revision_rounds: 0,
        revision_applied: false,
        review_status: "native_rules_only",
    };
    (reply, telemetry)
}

fn answer_locally(history: &[StoredMessage], input: &str, deliberate: bool) -> String {
    let text = input.trim();
    let lower = text.to_lowercase();
    if text.is_empty() { return "入力が空です。内容を入力してください。".into(); }
    if ["こんにちは", "こんばんは", "おはよう", "やあ"].iter().any(|v| text.contains(v)) {
        return "こんにちは。AOIのローカル認知基盤は起動しています。今日は何について考えますか？".into();
    }
    if lower.contains("ありがとう") || text.contains("助かった") {
        return "どういたしまして。次の課題も、確認できる事実と未検証の部分を分けて扱います。".into();
    }
    if text.contains("何を覚") || text.contains("記憶して") || text.contains("覚えて") {
        return "この発話はローカル学習機構で処理されます。明示された長期的な情報だけを記憶候補にし、機微情報や推測は保存対象から除外します。".into();
    }
    if text.contains("なぜ") || text.contains("どうして") {
        return format!("質問の焦点は「{}」にあると判定しました。現行のネイティブ推論層は語句・構文・対話履歴に基づく規則推論段階です。根拠となる前提や対象を特定できれば、因果関係を分解して検討できます。", truncate(text, 100));
    }
    if text.contains("？") || text.contains('?') || ["とは", "何ですか", "教えて", "説明して"].iter().any(|v| text.contains(v)) {
        return format!("入力を質問として分類しました。対象は「{}」です。現段階のAOI独自推論はまだ限定的で、未知の事実を外部モデルで補完しません。質問の対象・前提・求める深さを明確にして、ローカル知識と論理規則で検証できる範囲から回答します。", truncate(text, 120));
    }
    if deliberate {
        let previous = history.iter().rev().find(|m| m.role == "user").map(|m| truncate(&m.content, 100));
        let context = previous.map(|p| format!("直前のユーザー発話「{p}」との連続性も考慮しました。")).unwrap_or_default();
        return format!("要求を作業対象として認識しました。{context} 現在の内部処理では、要求の分類・制約語の検出・既知の対話文脈との照合を行っています。ただし、複雑な計画生成や一般知識の意味理解はまだ実装途中です。未実装能力を実行済みとは扱わず、対象を小さな検証可能な問題に分解して進めます。");
    }
    format!("「{}」を受け取りました。これはローカル規則ベースの初期応答です。入力の意図を十分に確定できないため、目的または期待する出力をもう少し具体的に示してください。", truncate(text, 140))
}

fn complexity_score(text: &str) -> u8 {
    let markers = ["実装", "設計", "比較", "分析", "原因", "検証", "すべて", "統合", "問題", "計画", "なぜ", "どうやって"];
    let count = markers.iter().filter(|marker| text.contains(**marker)).count();
    (count.min(7)) as u8
}
fn finite(value: f32) -> f32 { if value.is_finite() { value.clamp(0.0, 1.0) } else { 0.0 } }
fn truncate(value: &str, max_chars: usize) -> String {
    let mut out: String = value.chars().take(max_chars).collect();
    if value.chars().count() > max_chars { out.push('…'); }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_engine_never_reports_provider_calls() {
        let control = unsafe_control_fixture();
        let (_, telemetry) = generate(ReasoningPolicy::Auto, "", &[], "こんにちは", control);
        assert_eq!(telemetry.provider_calls, 0);
        assert!(telemetry.mode.starts_with("native_"));
    }
    fn unsafe_control_fixture() -> ReasoningControl {
        ReasoningControl {
            exploration: 0.2, verification: 0.2, protection: 0.2, replanning: 0.2,
            curiosity: 0.2, alarm: 0.0, cognitive_tension: 0.0, epistemic_pressure: 0.0,
            memory_confidence: 0.0, self_monitoring_need: 0.0, prediction_error: 0.0,
            cognitive_load: 0.0, attention_precision: 0.5, self_model_error: 0.0,
        }
    }
}
