//! AOI's independent, deterministic cognition substrate.
//! This module intentionally uses no hosted inference, external model, or AI API.
//! It provides inspectable symbolic structures that later learning can refine.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

const MAX_INPUT_CHARS: usize = 12_000;
const MAX_TOKENS: usize = 2_048;
const MAX_CONCEPTS: usize = 512;
const MAX_RULES: usize = 256;
const MAX_PLAN_STEPS: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Intent {
    Question,
    Request,
    Assertion,
    Correction,
    Greeting,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub surface: String,
    pub normalized: String,
    pub index: usize,
    pub kind: TokenKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    Word,
    Number,
    Punctuation,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Clause {
    pub text: String,
    pub subject: Option<String>,
    pub predicate: Option<String>,
    pub object: Option<String>,
    pub negated: bool,
    pub conditional: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    Japanese,
    English,
    Mixed,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceResolution {
    pub expression: String,
    pub antecedent: String,
    pub source: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DependencyRole {
    Subject,
    Object,
    Negation,
    Condition,
    Coreference,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DependencyArc {
    pub head: String,
    pub dependent: String,
    pub role: DependencyRole,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedUtterance {
    pub intent: Intent,
    pub language: Language,
    pub tokens: Vec<Token>,
    pub clauses: Vec<Clause>,
    pub references: Vec<ReferenceResolution>,
    pub dependencies: Vec<DependencyArc>,
    pub constraints: Vec<String>,
    pub goals: Vec<String>,
    pub linguistic_morpheme_count: usize,
    pub linguistic_bunsetsu_count: usize,
    pub linguistic_frame_count: usize,
    pub linguistic_ambiguity_count: usize,
    pub linguistic_confidence: f32,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Relation {
    pub from: String,
    pub kind: RelationKind,
    pub to: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum RelationKind {
    IsA,
    HasProperty,
    Causes,
    DependsOn,
    Contradicts,
    PartOf,
    CausedBy,
    Generates,
    Requires,
    Uses,
    Contains,
    RelatedTo,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Concept {
    pub id: String,
    pub label: String,
    pub attributes: BTreeSet<String>,
    pub evidence: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConceptGraph {
    pub concepts: BTreeMap<String, Concept>,
    pub relations: BTreeSet<Relation>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Proposition {
    pub subject: String,
    pub relation: String,
    pub object: String,
    pub negated: bool,
    pub evidence: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Implication {
    pub premise_subject: String,
    pub premise_relation: String,
    pub premise_object: String,
    pub premise_negated: bool,
    pub conclusion_subject: String,
    pub conclusion_relation: String,
    pub conclusion_object: String,
    pub conclusion_negated: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KnowledgeBase {
    pub facts: Vec<Proposition>,
    pub rules: Vec<Implication>,
    pub conjunctive_rules: Vec<LogicRule>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanStep {
    pub id: usize,
    pub description: String,
    pub depends_on: Vec<usize>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Plan {
    pub goal: String,
    pub steps: Vec<PlanStep>,
    pub assumptions: Vec<String>,
    pub unresolved_constraints: Vec<String>,
    pub valid: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CandidateStatus {
    Proposed,
    Validated,
    Rejected,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuleHypothesis {
    pub id: String,
    pub rationale: String,
    pub supporting_observations: u32,
    pub failed_observations: u32,
    pub status: CandidateStatus,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LearningState {
    pub rule_success: BTreeMap<String, (u32, u32)>,
    pub strategy_success: BTreeMap<String, (u32, u32)>,
    pub failure_patterns: BTreeMap<String, u32>,
    pub candidate_rules: BTreeMap<String, RuleHypothesis>,
    pub revision_count: u64,
    path: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LearningFile {
    schema_version: u16,
    rule_success: BTreeMap<String, (u32, u32)>,
    #[serde(default)]
    strategy_success: BTreeMap<String, (u32, u32)>,
    #[serde(default)]
    failure_patterns: BTreeMap<String, u32>,
    #[serde(default)]
    candidate_rules: BTreeMap<String, RuleHypothesis>,
    revision_count: u64,
}

impl Default for LearningState {
    fn default() -> Self {
        Self {
            rule_success: BTreeMap::new(),
            strategy_success: BTreeMap::new(),
            failure_patterns: BTreeMap::new(),
            candidate_rules: BTreeMap::new(),
            revision_count: 0,
            path: PathBuf::new(),
        }
    }
}

impl LearningState {
    pub fn open_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref().to_path_buf();
        let stored = match std::fs::metadata(&path) {
            Ok(meta) => {
                if meta.len() > 128 * 1024 {
                    return Err("native learning state exceeds size limit".into());
                }
                let bytes =
                    std::fs::read(&path).map_err(|_| "cannot read native learning state")?;
                let file: LearningFile = serde_json::from_slice(&bytes)
                    .map_err(|_| "native learning state is invalid")?;
                if !(1..=2).contains(&file.schema_version)
                    || file.rule_success.len() > 256
                    || file.strategy_success.len() > 128
                    || file.failure_patterns.len() > 128
                    || file.candidate_rules.len() > 128
                    || file
                        .rule_success
                        .iter()
                        .chain(file.strategy_success.iter())
                        .any(|(key, _)| !valid_learning_key(key))
                    || file.failure_patterns.keys().any(|key| {
                        let mut parts = key.split(':');
                        match (parts.next(), parts.next(), parts.next()) {
                            (Some(strategy), Some(kind), None) => {
                                !valid_learning_key(strategy) || !valid_learning_key(kind)
                            }
                            _ => true,
                        }
                    })
                    || file.candidate_rules.iter().any(|(id, candidate)| {
                        id != &candidate.id
                            || id.len() > 64
                            || candidate.rationale.len() > 256
                            || candidate.id.is_empty()
                    })
                {
                    return Err("native learning state schema or values are invalid".into());
                }
                file
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => LearningFile {
                schema_version: 2,
                rule_success: BTreeMap::new(),
                strategy_success: BTreeMap::new(),
                failure_patterns: BTreeMap::new(),
                candidate_rules: BTreeMap::new(),
                revision_count: 0,
            },
            Err(_) => return Err("cannot inspect native learning state".into()),
        };
        Ok(Self {
            rule_success: stored.rule_success,
            strategy_success: stored.strategy_success,
            failure_patterns: stored.failure_patterns,
            candidate_rules: stored.candidate_rules,
            revision_count: stored.revision_count,
            path,
        })
    }

    pub fn persist(&self) -> Result<(), String> {
        if self.path.as_os_str().is_empty()
            || self.rule_success.len() > 256
            || self.strategy_success.len() > 128
            || self.failure_patterns.len() > 128
            || self.candidate_rules.len() > 128
        {
            return Err("native learning state path or capacity is invalid".into());
        }
        let file = LearningFile {
            schema_version: 2,
            rule_success: self.rule_success.clone(),
            strategy_success: self.strategy_success.clone(),
            failure_patterns: self.failure_patterns.clone(),
            candidate_rules: self.candidate_rules.clone(),
            revision_count: self.revision_count,
        };
        let bytes =
            serde_json::to_vec(&file).map_err(|_| "cannot serialize native learning state")?;
        if bytes.len() > 128 * 1024 {
            return Err("native learning state exceeds size limit".into());
        }
        let temp = self.path.with_extension("tmp");
        std::fs::write(&temp, bytes).map_err(|_| "cannot write native learning state")?;
        std::fs::rename(&temp, &self.path)
            .map_err(|_| "cannot commit native learning state".to_owned())
    }

    pub fn observe_strategy(&mut self, strategy: &str, accepted: bool) {
        update_counter(&mut self.strategy_success, strategy, accepted, 128);
        self.revision_count = self.revision_count.saturating_add(1);
    }

    pub fn record_failure(&mut self, strategy: &str, failure_kind: &str) {
        if !valid_learning_key(strategy) || !valid_learning_key(failure_kind) {
            return;
        }
        let key = format!("{strategy}:{failure_kind}");
        if !self.failure_patterns.contains_key(&key) && self.failure_patterns.len() >= 128 {
            return;
        }
        let count = self.failure_patterns.entry(key.clone()).or_insert(0);
        *count = count.saturating_add(1);
        let id = format!("revise_{:016x}", stable_learning_hash(&key));
        if !self.candidate_rules.contains_key(&id) && self.candidate_rules.len() < 128 {
            self.candidate_rules.insert(
                id.clone(),
                RuleHypothesis {
                    id,
                    rationale: format!("Repeated failure pattern: {key}"),
                    supporting_observations: 0,
                    failed_observations: 1,
                    status: CandidateStatus::Proposed,
                },
            );
        } else if let Some(candidate) = self.candidate_rules.get_mut(&id) {
            candidate.failed_observations = candidate.failed_observations.saturating_add(1);
            if candidate.failed_observations >= 3 {
                candidate.status = CandidateStatus::Rejected;
            }
        }
        self.revision_count = self.revision_count.saturating_add(1);
    }

    #[allow(dead_code)] // Called only by evidence-gated internal validation tests until the local test harness is wired.
    pub fn validate_candidate(&mut self, id: &str, test_passed: bool) {
        if let Some(candidate) = self.candidate_rules.get_mut(id) {
            if test_passed {
                candidate.supporting_observations =
                    candidate.supporting_observations.saturating_add(1);
                if candidate.supporting_observations >= 3
                    && candidate.supporting_observations
                        > candidate.failed_observations.saturating_mul(2)
                {
                    candidate.status = CandidateStatus::Validated;
                }
            } else {
                candidate.failed_observations = candidate.failed_observations.saturating_add(1);
                candidate.status = CandidateStatus::Rejected;
            }
            self.revision_count = self.revision_count.saturating_add(1);
        }
    }

    pub fn reliability(&self, rule: &str) -> f32 {
        self.strategy_success
            .get(rule)
            .or_else(|| self.rule_success.get(rule))
            .map(|(good, bad)| (*good as f32 + 1.0) / (*good as f32 + *bad as f32 + 2.0))
            .unwrap_or(0.5)
    }
}

fn valid_learning_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= 64
        && key
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
}

fn update_counter(map: &mut BTreeMap<String, (u32, u32)>, key: &str, accepted: bool, max: usize) {
    if !valid_learning_key(key) || (!map.contains_key(key) && map.len() >= max) {
        return;
    }
    let entry = map.entry(key.to_owned()).or_insert((0, 0));
    if accepted {
        entry.0 = entry.0.saturating_add(1);
    } else {
        entry.1 = entry.1.saturating_add(1);
    }
}

fn stable_learning_hash(value: &str) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in value.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[derive(Debug, Clone, PartialEq)]
pub struct CognitiveResult {
    pub parsed: ParsedUtterance,
    pub concepts: ConceptGraph,
    pub knowledge: KnowledgeBase,
    pub inferred_facts: Vec<Proposition>,
    pub contradictions: Vec<Contradiction>,
    pub plan: Option<Plan>,
    pub confidence: f32,
    pub response: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuralReview {
    pub checks: u8,
    pub failures: Vec<String>,
}

impl StructuralReview {
    pub fn passed(&self) -> bool {
        self.failures.is_empty()
    }
}

/// Re-checks a completed native analysis using bounded deterministic validators.
/// This is a structural audit, not an independent semantic model or a truth oracle.
pub fn review_result(result: &CognitiveResult) -> StructuralReview {
    let mut checks = 0u8;
    let mut failures = Vec::new();

    let mut record = |valid: bool, label: &str| {
        checks = checks.saturating_add(1);
        if !valid {
            failures.push(label.to_owned());
        }
    };

    record(
        result
            .parsed
            .tokens
            .windows(2)
            .all(|pair| pair[0].index < pair[1].index),
        "token_indices_not_strictly_increasing",
    );
    record(
        result.parsed.references.iter().all(|reference| {
            !reference.expression.trim().is_empty()
                && !reference.antecedent.trim().is_empty()
                && !reference.source.trim().is_empty()
        }),
        "invalid_coreference_record",
    );
    record(
        result
            .concepts
            .concepts
            .iter()
            .all(|(key, concept)| key == &concept.id && !concept.label.trim().is_empty())
            && result.concepts.relations.iter().all(|relation| {
                result.concepts.concepts.contains_key(&relation.from)
                    && result.concepts.concepts.contains_key(&relation.to)
            }),
        "concept_graph_has_dangling_or_invalid_nodes",
    );
    record(
        result
            .knowledge
            .facts
            .iter()
            .all(|fact| !fact.evidence.trim().is_empty()),
        "knowledge_fact_without_evidence",
    );

    let mut reproduced = forward_chain(&result.knowledge, 64);
    let mut conjunctive = forward_chain_conjunctive(
        &result.knowledge.facts,
        &result.knowledge.conjunctive_rules,
        64,
    );
    reproduced.append(&mut conjunctive);
    record(
        reproduced == result.inferred_facts,
        "inference_reproduction_mismatch",
    );

    let mut all_facts = result.knowledge.facts.clone();
    all_facts.extend(result.inferred_facts.iter().cloned());
    record(
        detect_contradictions(&all_facts) == result.contradictions,
        "contradiction_inventory_mismatch",
    );
    record(
        result.confidence.is_finite() && (0.0..=1.0).contains(&result.confidence),
        "confidence_out_of_range",
    );

    let plan_valid = result
        .plan
        .as_ref()
        .map(|plan| {
            if !plan.valid || plan.steps.is_empty() {
                return false;
            }
            let mut seen = BTreeSet::new();
            for step in &plan.steps {
                if !seen.insert(step.id)
                    || step
                        .depends_on
                        .iter()
                        .any(|dependency| !seen.contains(dependency) || dependency == &step.id)
                {
                    return false;
                }
            }
            true
        })
        .unwrap_or(true);
    record(plan_valid, "plan_dependency_graph_invalid");

    StructuralReview { checks, failures }
}

pub fn tokenize(input: &str) -> Vec<Token> {
    const LEXICON: &[&str] = &[
        "自然言語",
        "意味関係",
        "概念形成",
        "論理推論",
        "問題解決",
        "自律的",
        "知識形成",
        "自己学習",
        "推論能力",
        "文章生成",
        "文脈理解",
        "構文解析",
        "依存関係",
        "実行結果",
        "照応解析",
        "否定表現",
        "条件表現",
        "矛盾検出",
        "階層関係",
        "因果関係",
        "プログラミング",
        "アーキテクチャ",
        "アルゴリズム",
        "コンピューター",
        "してください",
        "しなければ",
        "ではなく",
        "できない",
        "している",
        "しました",
        "実装する",
        "検証する",
        "設計する",
        "改善する",
        "学習する",
        "生成する",
        "認知機構",
        "知識グラフ",
        "計画エンジン",
        "長期記憶",
        "外部依存",
        "こんにちは",
        "こんばんは",
        "おはよう",
        "ありがとうございます",
        "独自",
        "推論",
        "理解",
        "意味",
        "概念",
        "形成",
        "計画",
        "問題",
        "解決",
        "知識",
        "学習",
        "能力",
        "改善",
        "文章",
        "生成",
        "実装",
        "検証",
        "設計",
        "原因",
        "結果",
        "条件",
        "場合",
        "前提",
        "制約",
        "根拠",
        "信頼性",
        "記憶",
        "言語",
        "解析",
        "関係",
        "階層",
        "属性",
        "依存",
        "統合",
        "否定",
        "照応",
        "自律",
        "複雑",
        "高度",
        "処理",
        "構造",
        "情報",
        "意味的",
        "自然",
        "英語",
        "日本語",
        "私",
        "あなた",
        "彼女",
        "彼",
        "これ",
        "それ",
        "あれ",
        "この",
        "その",
        "は",
        "が",
        "を",
        "に",
        "へ",
        "で",
        "と",
        "の",
        "も",
        "から",
        "まで",
        "より",
        "なら",
        "れば",
        "たら",
        "ても",
        "ない",
        "ません",
        "です",
        "ます",
        "だ",
        "する",
        "した",
        "して",
        "ある",
        "いる",
        "なる",
        "できる",
        "でき",
        "ない",
    ];
    let chars: Vec<char> = input.chars().take(MAX_INPUT_CHARS).collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() && out.len() < MAX_TOKENS {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if ch.is_ascii_alphanumeric() || ch == '_' {
            let start = i;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '-')
            {
                i += 1;
            }
            let surface: String = chars[start..i].iter().collect();
            let normalized = surface.to_ascii_lowercase();
            let kind = if surface.chars().all(|c| c.is_ascii_digit()) {
                TokenKind::Number
            } else {
                TokenKind::Word
            };
            out.push(Token {
                surface,
                normalized,
                index: out.len(),
                kind,
            });
            continue;
        }
        if ('\u{3040}'..='\u{30ff}').contains(&ch) || ('\u{3400}'..='\u{9fff}').contains(&ch) {
            let mut matched: Option<&str> = None;
            for word in LEXICON {
                let word_chars: Vec<char> = word.chars().collect();
                if i + word_chars.len() <= chars.len()
                    && chars[i..i + word_chars.len()] == word_chars[..]
                    && matched
                        .map(|m| word.chars().count() > m.chars().count())
                        .unwrap_or(true)
                {
                    matched = Some(word);
                }
            }
            let surface = if let Some(word) = matched {
                i += word.chars().count();
                word.to_owned()
            } else {
                i += 1;
                ch.to_string()
            };
            out.push(Token {
                normalized: surface.to_lowercase(),
                surface,
                index: out.len(),
                kind: TokenKind::Word,
            });
            continue;
        }
        i += 1;
        out.push(Token {
            surface: ch.to_string(),
            normalized: ch.to_string(),
            index: out.len(),
            kind: TokenKind::Punctuation,
        });
    }
    out
}

pub fn parse(input: &str) -> ParsedUtterance {
    parse_with_context(input, &[])
}

pub fn parse_with_context(input: &str, history: &[String]) -> ParsedUtterance {
    parse_with_context_and_memory(input, history, &[])
}

/// Resolves references against dialogue history and separately retrieved user
/// memory. Recalled memory receives lower salience than explicit dialogue turns.
pub fn parse_with_context_and_memory(
    input: &str,
    history: &[String],
    recalled_memories: &[String],
) -> ParsedUtterance {
    let trimmed = input.trim();
    let tokens = tokenize(trimmed);
    let ascii_words = tokens
        .iter()
        .filter(|t| t.surface.chars().any(|c| c.is_ascii_alphabetic()))
        .count();
    let japanese_tokens = tokens
        .iter()
        .filter(|t| {
            t.surface.chars().any(|c| {
                ('\u{3040}'..='\u{30ff}').contains(&c) || ('\u{3400}'..='\u{9fff}').contains(&c)
            })
        })
        .count();
    let language = match (ascii_words > 0, japanese_tokens > 0) {
        (true, true) => Language::Mixed,
        (true, false) => Language::English,
        (false, true) => Language::Japanese,
        _ => Language::Unknown,
    };
    let lower = trimmed.to_lowercase();
    let english_words: Vec<&str> = lower
        .split_whitespace()
        .map(|word| word.trim_matches(|c: char| !c.is_alphanumeric()))
        .collect();
    let intent = if ["こんにちは", "こんばんは", "おはよう", "やあ"]
        .iter()
        .any(|s| lower.contains(s))
        || ["hello", "hi", "hey"]
            .iter()
            .any(|s| english_words.contains(s))
        || lower.trim() == "good morning"
    {
        Intent::Greeting
    } else if [
        "訂正",
        "違います",
        "ではなく",
        "誤り",
        "correction:",
        "that is wrong",
        "not true",
    ]
    .iter()
    .any(|s| lower.contains(s))
    {
        Intent::Correction
    } else if trimmed.contains('?')
        || trimmed.contains('？')
        || [
            "なぜ",
            "どうして",
            "何ですか",
            "とは",
            "教えて",
            "説明して",
            "why",
            "what",
            "how",
            "when",
            "where",
            "who",
            "explain",
            "describe",
        ]
        .iter()
        .any(|s| {
            lower
                .split_whitespace()
                .any(|word| word.trim_matches(|c: char| !c.is_alphanumeric()).eq(*s))
                || trimmed.contains(s)
        })
    {
        Intent::Question
    } else if [
        "してください",
        "して",
        "作って",
        "実装",
        "進めて",
        "計画",
        "please",
        "implement",
        "build",
        "create",
        "plan",
        "analyze",
        "solve",
    ]
    .iter()
    .any(|s| lower.contains(s))
    {
        Intent::Request
    } else if trimmed.is_empty() {
        Intent::Unknown
    } else {
        Intent::Assertion
    };

    // Build a bounded discourse model from recent context, rather than selecting
    // the first entity in the oldest message. Ambiguous references stay unresolved.
    let mut antecedent_candidates: Vec<(String, f32, String)> = Vec::new();
    for (distance, prior) in history.iter().rev().take(32).enumerate() {
        let (role, body) = prior.split_once(": ").unwrap_or(("", prior));
        let role_score = match role {
            "user" => 100.0,
            "assistant" => 80.0,
            _ => 60.0,
        };
        let prior_language = if contains_japanese(body) {
            Language::Japanese
        } else if body.chars().any(|c| c.is_ascii_alphabetic()) {
            Language::English
        } else {
            Language::Unknown
        };
        let (subject, _, object) = extract_triplet(body, prior_language);
        for (entity, grammatical_score) in [(subject, 4.0_f32), (object, 2.0_f32)] {
            if let Some(value) = entity.filter(|s| !s.trim().is_empty()) {
                let score = role_score + grammatical_score - distance as f32 * 0.1;
                if let Some(existing) = antecedent_candidates
                    .iter_mut()
                    .find(|(name, _, _)| name == &value)
                {
                    if score > existing.1 {
                        existing.1 = score;
                        existing.2 = "conversation_context".into();
                    }
                } else {
                    antecedent_candidates.push((value, score, "conversation_context".into()));
                }
            }
        }
    }

    let mut memory_antecedent_candidates: Vec<(String, f32)> = Vec::new();
    for (distance, remembered) in recalled_memories.iter().take(12).enumerate() {
        let remembered = remembered.trim();
        if remembered.is_empty() || remembered.len() > MAX_INPUT_CHARS {
            continue;
        }
        let memory_language = if contains_japanese(remembered) {
            Language::Japanese
        } else if remembered.chars().any(|c| c.is_ascii_alphabetic()) {
            Language::English
        } else {
            Language::Unknown
        };
        let (subject, _, object) = extract_triplet(remembered, memory_language);
        for (entity, grammatical_score) in [(subject, 4.0_f32), (object, 2.0_f32)] {
            if let Some(value) = entity.filter(|value| !value.trim().is_empty()) {
                // Memory is an attributed fallback, not a newer or stronger
                // conversational observation.
                let score = 35.0 + grammatical_score - distance as f32 * 0.1;
                if let Some(existing) = memory_antecedent_candidates
                    .iter_mut()
                    .find(|(name, _)| name == &value)
                {
                    existing.1 = existing.1.max(score);
                } else {
                    memory_antecedent_candidates.push((value, score));
                }
            }
        }
    }

    antecedent_candidates.sort_by(|left, right| right.1.total_cmp(&left.1));
    let dialogue_antecedent: Option<(String, String)> =
        antecedent_candidates.first().and_then(|best| {
            let ambiguous = antecedent_candidates
                .get(1)
                .is_some_and(|second| best.1 - second.1 < 1.0);
            (!ambiguous).then(|| (best.0.clone(), best.2.clone()))
        });

    memory_antecedent_candidates.sort_by(|left, right| right.1.total_cmp(&left.1));
    let memory_antecedent: Option<(String, String)> =
        memory_antecedent_candidates.first().and_then(|best| {
            let ambiguous = memory_antecedent_candidates
                .get(1)
                .is_some_and(|second| best.1 - second.1 < 1.0);
            (!ambiguous).then(|| (best.0.clone(), "persistent_user_memory".into()))
        });

    // Explicit dialogue always wins; persistent memory is a lower-priority fallback.
    let mut antecedent = dialogue_antecedent.or(memory_antecedent);

    let mut clauses = Vec::new();
    let mut references = Vec::new();
    for raw in split_clauses(trimmed) {
        let text = raw.trim();
        if text.is_empty() {
            continue;
        }
        let mut roles = extract_triplet(text, language);
        if let Some(subject) = roles.0.as_mut() {
            if is_reference(subject) {
                if let Some((target, source)) = &antecedent {
                    references.push(ReferenceResolution {
                        expression: subject.clone(),
                        antecedent: target.clone(),
                        source: source.clone(),
                    });
                    *subject = target.clone();
                }
            } else if !subject.is_empty() {
                antecedent = Some((subject.clone(), "same_utterance".into()));
            }
        }
        if let Some(object) = roles.2.as_mut() {
            if is_reference(object) {
                if let Some((target, source)) = &antecedent {
                    references.push(ReferenceResolution {
                        expression: object.clone(),
                        antecedent: target.clone(),
                        source: source.clone(),
                    });
                    *object = target.clone();
                }
            }
        }
        let clause_lower = text.to_lowercase();
        clauses.push(Clause {
            text: text.to_owned(),
            subject: roles.0,
            predicate: roles.1,
            object: roles.2,
            negated: [
                "ない",
                "ません",
                "禁止",
                "ではなく",
                "以外",
                " not ",
                "never",
                "no ",
                "cannot",
                "can't",
                "isn't",
                "aren't",
                "doesn't",
                "don't",
            ]
            .iter()
            .any(|s| clause_lower.contains(s))
                || clause_lower.starts_with("not "),
            conditional: [
                "なら",
                "場合",
                "とき",
                "もし",
                "if ",
                "unless ",
                "provided that",
            ]
            .iter()
            .any(|s| clause_lower.contains(s)),
        });
    }

    let constraint_terms = [
        "必ず",
        "絶対に",
        "禁止",
        "しない",
        "のみ",
        "だけ",
        "外部api0",
        "ローカル",
        "must",
        "never",
        "only",
        "do not",
        "don't",
        "without",
        "no external api",
    ];
    let mut dependencies = Vec::new();
    for clause in &clauses {
        let head = clause
            .predicate
            .clone()
            .or_else(|| clause.subject.clone())
            .unwrap_or_else(|| "clause".into());
        if let Some(subject) = &clause.subject {
            dependencies.push(DependencyArc {
                head: head.clone(),
                dependent: subject.clone(),
                role: DependencyRole::Subject,
            });
        }
        if let Some(object) = &clause.object {
            dependencies.push(DependencyArc {
                head: head.clone(),
                dependent: object.clone(),
                role: DependencyRole::Object,
            });
        }
        if clause.negated {
            dependencies.push(DependencyArc {
                head: head.clone(),
                dependent: "NEG".into(),
                role: DependencyRole::Negation,
            });
        }
        if clause.conditional {
            dependencies.push(DependencyArc {
                head: head.clone(),
                dependent: "CONDITION".into(),
                role: DependencyRole::Condition,
            });
        }
    }
    for reference in &references {
        dependencies.push(DependencyArc {
            head: reference.antecedent.clone(),
            dependent: reference.expression.clone(),
            role: DependencyRole::Coreference,
        });
    }
    let constraints = constraint_terms
        .iter()
        .filter(|s| lower.contains(**s))
        .map(|s| (*s).to_owned())
        .collect();
    let goals = if intent == Intent::Request {
        vec![trimmed.to_owned()]
    } else {
        Vec::new()
    };
    let mut parsed = ParsedUtterance {
        intent,
        language,
        tokens,
        clauses,
        references,
        dependencies,
        constraints,
        goals,
        linguistic_morpheme_count: 0,
        linguistic_bunsetsu_count: 0,
        linguistic_frame_count: 0,
        linguistic_ambiguity_count: 0,
        linguistic_confidence: 0.0,
    };
    crate::lingua::enrich_native(&mut parsed, trimmed, history, recalled_memories);
    parsed
}

fn is_reference(value: &str) -> bool {
    [
        "それ", "これ", "あれ", "その", "この", "彼", "彼女", "they", "them", "it", "this", "that",
        "he", "she", "him", "her", "those", "these",
    ]
    .iter()
    .any(|pronoun| value.trim().eq_ignore_ascii_case(pronoun))
}

fn contains_japanese(text: &str) -> bool {
    text.chars()
        .any(|c| ('぀'..='ヿ').contains(&c) || ('㐀'..='鿿').contains(&c))
}

fn extract_triplet(
    text: &str,
    _language: Language,
) -> (Option<String>, Option<String>, Option<String>) {
    if !contains_japanese(text) && text.chars().any(|c| c.is_ascii_alphabetic()) {
        return extract_english_triplet(text);
    }
    extract_japanese_triplet(text)
}

fn extract_english_triplet(text: &str) -> (Option<String>, Option<String>, Option<String>) {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() < 2 {
        return (None, None, None);
    }
    let lower: Vec<String> = words
        .iter()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
                .to_ascii_lowercase()
        })
        .collect();
    if lower.first().map(|w| w == "if").unwrap_or(false) {
        if let Some(then_pos) = lower.iter().position(|w| w == "then") {
            return (
                Some(words[1..then_pos].join(" ")),
                Some("implies".into()),
                Some(words[then_pos + 1..].join(" ")),
            );
        }
    }
    let joined = lower.join(" ");
    for (phrase, relation) in [
        (" is a type of ", "is_a"),
        (" is a kind of ", "is_a"),
        (" is part of ", "part_of"),
        (" depends on ", "depends_on"),
    ] {
        if let Some(position) = joined.find(phrase) {
            let subject = clean_english_phrase(&joined[..position]);
            let object = clean_english_phrase(&joined[position + phrase.len()..]);
            if !subject.is_empty() && !object.is_empty() {
                return (Some(subject), Some(relation.into()), Some(object));
            }
        }
    }
    for (i, word) in lower.iter().enumerate().skip(1) {
        if [
            "is", "are", "was", "were", "causes", "caused", "depends", "contains", "has",
            "becomes", "requires", "uses",
        ]
        .contains(&word.as_str())
        {
            if i + 1 >= words.len() {
                break;
            }
            let subject = words[..i].join(" ");
            let object_start = if lower.get(i + 1).map(|next| next == "not").unwrap_or(false)
                && lower.get(i + 2).map(|next| next != "only").unwrap_or(false)
            {
                i + 2
            } else {
                i + 1
            };
            if object_start >= words.len() {
                break;
            }
            let relation = match word.as_str() {
                "causes" | "caused" => "causes",
                "depends" => "depends_on",
                "contains" => "contains",
                "has" => "has",
                "requires" => "requires",
                "uses" => "uses",
                "becomes" => "becomes",
                _ => "is",
            };
            return (
                Some(clean_english_phrase(&subject)),
                Some(relation.into()),
                Some(clean_english_phrase(words[object_start..].join(" "))),
            );
        }
    }
    if let Some(pos) = lower.iter().position(|w| w == "not") {
        if pos > 0 && pos + 1 < words.len() {
            return (
                Some(clean_english_phrase(words[..pos].join(" "))),
                Some("is".into()),
                Some(clean_english_phrase(words[pos + 1..].join(" "))),
            );
        }
    }
    (None, None, None)
}

fn split_clauses(input: &str) -> Vec<&str> {
    input
        .split(|c| {
            matches!(
                c,
                '。' | '！' | '!' | '?' | '？' | '\n' | '、' | ',' | ';' | '；'
            )
        })
        .filter(|s| !s.trim().is_empty())
        .collect()
}

fn extract_japanese_triplet(text: &str) -> (Option<String>, Option<String>, Option<String>) {
    for marker in ["は", "が"] {
        if let Some((left, right)) = text.split_once(marker) {
            let subject = left.trim();
            let value = right
                .trim()
                .trim_end_matches(['。', '！', '!', '？', '?'])
                .trim();
            if subject.is_empty() || value.is_empty() {
                continue;
            }
            if value == "true" || value == "false" {
                return (
                    Some(subject.to_owned()),
                    Some("is".into()),
                    Some(value.to_owned()),
                );
            }

            let negative_copulas = ["ではありません", "ではない", "じゃありません", "じゃない"];
            for suffix in negative_copulas {
                if let Some(object) = value.strip_suffix(suffix) {
                    return (
                        Some(subject.to_owned()),
                        Some("is_a".into()),
                        Some(object.trim().to_owned()),
                    );
                }
            }
            if let Some((object, _)) = value.split_once("が原因") {
                return (
                    Some(subject.to_owned()),
                    Some("caused_by".into()),
                    Some(object.trim().to_owned()),
                );
            }
            if let Some((object, _)) = value.split_once("の一部") {
                return (
                    Some(subject.to_owned()),
                    Some("part_of".into()),
                    Some(object.trim().to_owned()),
                );
            }
            for suffix in ["である", "です", "だ"] {
                if let Some(object) = value.strip_suffix(suffix) {
                    let object = object.trim();
                    if !object.is_empty() {
                        return (
                            Some(subject.to_owned()),
                            Some("is_a".into()),
                            Some(object.to_owned()),
                        );
                    }
                }
            }
            if let Some((object, _)) = value.split_once("に依存") {
                return (
                    Some(subject.to_owned()),
                    Some("depends_on".into()),
                    Some(object.trim().to_owned()),
                );
            }
            if let Some((object, _)) = value.split_once("が原因") {
                return (
                    Some(subject.to_owned()),
                    Some("caused_by".into()),
                    Some(object.trim().to_owned()),
                );
            }
            if let Some((object, action)) = value.split_once('を') {
                let relation = if action.contains("生成") {
                    "generates"
                } else if action.contains("含") {
                    "contains"
                } else if action.contains("必要") {
                    "requires"
                } else if action.contains("使") {
                    "uses"
                } else if action.contains("引き起こ") || action.contains("生じ") {
                    "causes"
                } else {
                    action.trim()
                };
                return (
                    Some(subject.to_owned()),
                    Some(relation.to_owned()),
                    Some(object.trim().to_owned()),
                );
            }
            for particle in ["から", "への", "に", "で"] {
                if let Some((object, action)) = value.split_once(particle) {
                    if !object.trim().is_empty() && !action.trim().is_empty() {
                        return (
                            Some(subject.to_owned()),
                            Some(action.trim().to_owned()),
                            Some(object.trim().to_owned()),
                        );
                    }
                }
            }
            let relation = if value.ends_with('い') {
                "has_property"
            } else {
                "related_to"
            };
            return (
                Some(subject.to_owned()),
                Some(relation.into()),
                Some(value.to_owned()),
            );
        }
    }
    (None, None, None)
}

fn clean_english_phrase(value: impl AsRef<str>) -> String {
    value
        .as_ref()
        .split_whitespace()
        .map(|word| word.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-'))
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn concept_id(label: &str) -> String {
    label
        .trim()
        .to_lowercase()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect()
}

pub fn form_concepts(parsed: &ParsedUtterance) -> ConceptGraph {
    let mut graph = ConceptGraph::default();
    for clause in &parsed.clauses {
        let labels: Vec<String> = [
            clause.subject.as_ref(),
            clause.predicate.as_ref(),
            clause.object.as_ref(),
        ]
        .into_iter()
        .flatten()
        .filter(|s| !s.trim().is_empty())
        .cloned()
        .collect();
        for label in &labels {
            let id = concept_id(label);
            if id.is_empty() || graph.concepts.len() >= MAX_CONCEPTS {
                continue;
            }
            let concept = graph.concepts.entry(id.clone()).or_insert_with(|| Concept {
                id,
                label: label.clone(),
                attributes: BTreeSet::new(),
                evidence: Vec::new(),
            });
            if let Some(predicate) = &clause.predicate {
                concept.attributes.insert(predicate.clone());
            }
            concept.evidence.push(clause.text.clone());
        }
        if let (Some(subject), Some(object)) = (&clause.subject, &clause.object) {
            let predicate = clause.predicate.as_deref().unwrap_or("");
            let kind = if clause.negated {
                RelationKind::Contradicts
            } else if predicate.contains("原因") || predicate == "causes" {
                RelationKind::Causes
            } else if predicate == "caused_by" {
                RelationKind::CausedBy
            } else if predicate.contains("依存") || predicate == "depends_on" {
                RelationKind::DependsOn
            } else if predicate.contains("一部")
                || predicate.contains("構成")
                || predicate == "part_of"
            {
                RelationKind::PartOf
            } else if predicate.contains("属性")
                || predicate.contains("性質")
                || predicate == "has_property"
                || predicate == "is"
            {
                RelationKind::HasProperty
            } else if predicate.contains("種類")
                || predicate.contains("分類")
                || predicate == "is_a"
            {
                RelationKind::IsA
            } else if predicate == "generates" {
                RelationKind::Generates
            } else if predicate == "requires" {
                RelationKind::Requires
            } else if predicate == "uses" {
                RelationKind::Uses
            } else if predicate == "contains" || predicate == "has" {
                RelationKind::Contains
            } else {
                RelationKind::RelatedTo
            };
            graph.relations.insert(Relation {
                from: concept_id(subject),
                kind,
                to: concept_id(object),
            });
        }
    }
    graph
}

pub fn extract_knowledge(parsed: &ParsedUtterance) -> KnowledgeBase {
    let mut kb = KnowledgeBase::default();
    for clause in &parsed.clauses {
        if clause.conditional {
            let conditional = if let Some((premise, conclusion)) = clause.text.split_once("なら")
            {
                Some((premise, conclusion, false))
            } else {
                let lower = clause.text.to_lowercase();
                if lower.starts_with("if ") {
                    lower.find(" then ").map(|position| {
                        (
                            &clause.text[3..position],
                            &clause.text[position + 6..],
                            true,
                        )
                    })
                } else {
                    None
                }
            };
            if let Some((premise, conclusion, english)) = conditional {
                let premise_parts: Vec<&str> = if english {
                    premise.split(" and ").collect()
                } else {
                    vec![premise]
                };
                let mut atoms = Vec::new();
                for part in premise_parts.iter().take(8) {
                    let (subject, relation, object) = parse_atom(part);
                    if !subject.is_empty() {
                        atoms.push(Proposition {
                            subject,
                            relation,
                            object,
                            negated: atom_negated(part),
                            evidence: clause.text.clone(),
                        });
                    }
                }
                let (subject, relation, object) = parse_atom(conclusion);
                let conclusion_negated = atom_negated(conclusion);
                if !subject.is_empty() && !atoms.is_empty() {
                    if atoms.len() == 1 {
                        let premise = atoms.remove(0);
                        kb.rules.push(Implication {
                            premise_subject: premise.subject,
                            premise_relation: premise.relation,
                            premise_object: premise.object,
                            premise_negated: premise.negated,
                            conclusion_subject: subject,
                            conclusion_relation: relation,
                            conclusion_object: object,
                            conclusion_negated,
                        });
                    } else {
                        kb.conjunctive_rules.push(LogicRule {
                            premises: atoms,
                            conclusion: Proposition {
                                subject,
                                relation,
                                object,
                                negated: conclusion_negated,
                                evidence: clause.text.clone(),
                            },
                        });
                    }
                }
            }
            continue;
        }
        if let (Some(subject), Some(relation), Some(object)) =
            (&clause.subject, &clause.predicate, &clause.object)
        {
            if !subject.is_empty() && !relation.is_empty() && !object.is_empty() {
                kb.facts.push(Proposition {
                    subject: subject.clone(),
                    relation: relation.clone(),
                    object: object.clone(),
                    negated: clause.negated,
                    evidence: clause.text.clone(),
                });
            }
        } else if let (Some(subject), Some(predicate)) = (&clause.subject, &clause.predicate) {
            if predicate.trim() == "true" && !subject.is_empty() {
                kb.facts.push(Proposition {
                    subject: subject.clone(),
                    relation: "is".into(),
                    object: "true".into(),
                    negated: clause.negated,
                    evidence: clause.text.clone(),
                });
            }
        }
    }
    kb.rules.truncate(MAX_RULES);
    kb.conjunctive_rules.truncate(MAX_RULES);
    kb
}

fn atom_negated(atom: &str) -> bool {
    let normalized = atom.to_lowercase();
    let lexical_negation = [
        "ない",
        "ません",
        "禁止",
        "ではなく",
        "以外",
        " not ",
        "never",
        "no ",
        "cannot",
        "can't",
        "isn't",
        "aren't",
        "doesn't",
        "don't",
    ]
    .iter()
    .any(|marker| normalized.contains(marker))
        || normalized.trim_start().starts_with("not ");

    lexical_negation || parse(atom).clauses.iter().any(|clause| clause.negated)
}

fn parse_atom(atom: &str) -> (String, String, String) {
    let atom = atom.trim().trim_start_matches("もし").trim();
    if contains_japanese(atom) {
        if let (Some(subject), Some(relation), Some(object)) = extract_japanese_triplet(atom) {
            return (subject, relation, object);
        }
    } else if atom.chars().any(|c| c.is_ascii_alphabetic()) {
        if let (Some(subject), Some(relation), Some(object)) = extract_english_triplet(atom) {
            return (subject, relation, object);
        }
    }
    (atom.to_owned(), "is".to_owned(), "true".to_owned())
}

pub fn is_derived_fact(fact: &Proposition) -> bool {
    fact.evidence.starts_with("導出規則:")
        || fact.evidence.starts_with("複数前提の論理規則から導出")
}

pub fn forward_chain(kb: &KnowledgeBase, max_steps: usize) -> Vec<Proposition> {
    let mut known = kb.facts.clone();
    let mut queue: VecDeque<Proposition> = known.iter().cloned().collect();
    let mut inferred = Vec::new();
    let limit = max_steps.min(256);
    let rules = kb.rules.iter().take(MAX_RULES);
    while let Some(fact) = queue.pop_front() {
        if inferred.len() >= limit {
            break;
        }
        for rule in rules.clone() {
            // A positive rule premise must not fire on a negative fact (or vice versa).
            if fact.negated != rule.premise_negated {
                continue;
            }
            let mut bindings = BTreeMap::new();
            if !unify_term(&rule.premise_subject, &fact.subject, &mut bindings)
                || !unify_term(&rule.premise_relation, &fact.relation, &mut bindings)
                || !unify_term(&rule.premise_object, &fact.object, &mut bindings)
            {
                continue;
            }
            let next = Proposition {
                subject: substitute_term(&rule.conclusion_subject, &bindings),
                relation: substitute_term(&rule.conclusion_relation, &bindings),
                object: substitute_term(&rule.conclusion_object, &bindings),
                negated: rule.conclusion_negated,
                evidence: format!(
                    "導出規則: {} {} {}",
                    rule.premise_subject, rule.premise_relation, rule.premise_object
                ),
            };
            if !known.contains(&next)
                && next.subject.len() <= MAX_INPUT_CHARS
                && next.object.len() <= MAX_INPUT_CHARS
            {
                known.push(next.clone());
                inferred.push(next.clone());
                queue.push_back(next);
                if inferred.len() >= limit {
                    break;
                }
            }
        }
    }
    inferred
}

fn unify_term(pattern: &str, value: &str, bindings: &mut BTreeMap<String, String>) -> bool {
    let variable = pattern
        .strip_prefix('$')
        .or_else(|| pattern.strip_prefix('?'));
    if let Some(name) = variable {
        if name.is_empty() {
            return false;
        }
        return match bindings.get(name) {
            Some(existing) => existing == value,
            None => {
                bindings.insert(name.to_owned(), value.to_owned());
                true
            }
        };
    }
    pattern == value
}

fn substitute_term(term: &str, bindings: &BTreeMap<String, String>) -> String {
    let variable = term.strip_prefix('$').or_else(|| term.strip_prefix('?'));
    variable
        .and_then(|name| bindings.get(name).cloned())
        .unwrap_or_else(|| term.to_owned())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Contradiction {
    pub positive: Proposition,
    pub negative: Proposition,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogicRule {
    pub premises: Vec<Proposition>,
    pub conclusion: Proposition,
}

/// Applies conjunction rules by carrying one shared variable environment across
/// every premise. Search is bounded to avoid combinatorial blow-ups.
pub fn forward_chain_conjunctive(
    facts: &[Proposition],
    rules: &[LogicRule],
    max_derivations: usize,
) -> Vec<Proposition> {
    let mut known = facts.to_vec();
    let mut derived = Vec::new();
    for rule in rules.iter().take(MAX_RULES) {
        if rule.premises.is_empty() || rule.premises.len() > 8 {
            continue;
        }
        let mut states: Vec<BTreeMap<String, String>> = vec![BTreeMap::new()];
        for premise in &rule.premises {
            let mut next_states = Vec::new();
            for state in states.iter().take(256) {
                for fact in known.iter().take(512) {
                    let mut bindings = state.clone();
                    if unify_term(&premise.subject, &fact.subject, &mut bindings)
                        && unify_term(&premise.relation, &fact.relation, &mut bindings)
                        && unify_term(&premise.object, &fact.object, &mut bindings)
                        && premise.negated == fact.negated
                    {
                        next_states.push(bindings);
                        if next_states.len() >= 256 {
                            break;
                        }
                    }
                }
            }
            states = next_states;
            if states.is_empty() {
                break;
            }
        }
        for bindings in states {
            if derived.len() >= max_derivations.min(256) {
                return derived;
            }
            let result = Proposition {
                subject: substitute_term(&rule.conclusion.subject, &bindings),
                relation: substitute_term(&rule.conclusion.relation, &bindings),
                object: substitute_term(&rule.conclusion.object, &bindings),
                negated: rule.conclusion.negated,
                evidence: "複数前提の論理規則から導出".into(),
            };
            if !known.contains(&result) {
                known.push(result.clone());
                derived.push(result);
            }
        }
    }
    derived
}

pub fn detect_contradictions(facts: &[Proposition]) -> Vec<Contradiction> {
    let mut out = Vec::new();
    for (index, left) in facts.iter().enumerate() {
        for right in facts.iter().skip(index + 1) {
            if left.subject == right.subject
                && left.relation == right.relation
                && left.object == right.object
                && left.negated != right.negated
            {
                let (positive, negative) = if left.negated {
                    (right.clone(), left.clone())
                } else {
                    (left.clone(), right.clone())
                };
                out.push(Contradiction { positive, negative });
                if out.len() >= 128 {
                    return out;
                }
            }
        }
    }
    out
}

pub fn build_plan(goal: &str, constraints: &[String]) -> Plan {
    let normalized = goal.trim();
    let mut descriptions: Vec<String> = Vec::new();
    for (marker, label) in [
        ("調査", "必要な情報と前提を調査する"),
        ("設計", "要件と依存関係を設計する"),
        ("実装", "設計に沿って実装する"),
        ("検証", "テストとエッジケースを検証する"),
        ("統合", "既存機能との整合性を確認して統合する"),
    ] {
        if normalized.contains(marker) {
            descriptions.push(label.to_owned());
        }
    }
    if descriptions.is_empty() {
        descriptions.extend([
            "目的・入力・制約を明確化する".to_owned(),
            "解決候補を構成し、依存関係を整理する".to_owned(),
            "結果を検証し、必要なら修正する".to_owned(),
        ]);
    }
    descriptions.truncate(MAX_PLAN_STEPS);
    let steps: Vec<PlanStep> = descriptions
        .into_iter()
        .enumerate()
        .map(|(i, description)| PlanStep {
            id: i,
            description,
            depends_on: if i == 0 { Vec::new() } else { vec![i - 1] },
        })
        .collect();
    let valid = !steps.is_empty() && steps.iter().all(|s| s.depends_on.iter().all(|d| *d < s.id));
    Plan {
        goal: normalized.to_owned(),
        steps,
        assumptions: Vec::new(),
        unresolved_constraints: constraints.to_vec(),
        valid,
    }
}

#[cfg(test)]
pub fn analyze(input: &str, history: &[String], learning: &LearningState) -> CognitiveResult {
    analyze_with_memory(input, history, &[], learning)
}

pub fn analyze_with_memory(
    input: &str,
    history: &[String],
    recalled_memories: &[String],
    learning: &LearningState,
) -> CognitiveResult {
    let mut parsed = parse_with_context_and_memory(input, history, recalled_memories);
    // When accumulated feedback says coreference resolution is unreliable,
    // prefer an unresolved pronoun over a potentially incorrect entity binding.
    if learning.reliability("semantic_parse") < 0.35 {
        for reference in parsed.references.clone() {
            for clause in &mut parsed.clauses {
                if clause.subject.as_deref() == Some(reference.antecedent.as_str()) {
                    clause.subject = Some(reference.expression.clone());
                }
                if clause.object.as_deref() == Some(reference.antecedent.as_str()) {
                    clause.object = Some(reference.expression.clone());
                }
            }
        }
        parsed.references.clear();
        parsed
            .dependencies
            .retain(|arc| arc.role != DependencyRole::Coreference);
    }
    let concepts = form_concepts(&parsed);
    let knowledge = extract_knowledge(&parsed);
    let mut inferred_facts = forward_chain(&knowledge, 64);
    let mut conjunctive =
        forward_chain_conjunctive(&knowledge.facts, &knowledge.conjunctive_rules, 64);
    inferred_facts.append(&mut conjunctive);
    let mut all_facts = knowledge.facts.clone();
    all_facts.extend(inferred_facts.iter().cloned());
    let contradictions = detect_contradictions(&all_facts);
    let plan = parsed
        .goals
        .first()
        .map(|goal| build_plan(goal, &parsed.constraints));
    let token_coverage = if parsed.tokens.is_empty() {
        0.0
    } else {
        (parsed.tokens.len().min(24) as f32 / 24.0).min(1.0)
    };
    let structure_score = if parsed.clauses.iter().any(|c| c.subject.is_some()) {
        0.35
    } else {
        0.0
    };
    let history_score = if history.is_empty() { 0.0 } else { 0.1 };
    let calibration_strength = (learning.revision_count as f32 / 5.0).clamp(0.0, 1.0);
    let response_calibration = (learning.reliability("response_composition") - 0.5) * 0.12;
    let parsing_calibration = (learning.reliability("semantic_parse") - 0.5) * 0.12;
    let confidence = (0.25
        + token_coverage * 0.25
        + structure_score
        + history_score
        + (response_calibration + parsing_calibration) * calibration_strength)
        .clamp(0.0, 0.9);
    let response_facts = if learning.reliability("response_composition") < 0.35 {
        &[][..]
    } else {
        inferred_facts.as_slice()
    };
    let mut response = generate_response(
        &parsed,
        &knowledge,
        response_facts,
        plan.as_ref(),
        confidence,
    );
    if response_facts.is_empty() && !inferred_facts.is_empty() {
        response.push_str(
            " 過去の応答評価を踏まえ、導出候補の提示は控え、根拠のある命題を優先しています。",
        );
    }
    CognitiveResult {
        parsed,
        concepts,
        knowledge,
        inferred_facts,
        contradictions,
        plan,
        confidence,
        response,
    }
}

pub fn generate_response(
    parsed: &ParsedUtterance,
    kb: &KnowledgeBase,
    inferred: &[Proposition],
    plan: Option<&Plan>,
    confidence: f32,
) -> String {
    if parsed.language == Language::English {
        return generate_english_response(parsed, kb, inferred, plan, confidence);
    }
    let contradictions = detect_contradictions(&kb.facts);
    let mut parts = Vec::new();
    match parsed.intent {
        Intent::Greeting => {
            parts.push("こんにちは。入力を文脈と意味構造に分解しました。".to_owned())
        }
        Intent::Question => {
            if let Some(fact) = kb.facts.first() {
                parts.push(format!(
                    "質問内の命題候補として「{}」を抽出しました。",
                    realize_proposition(fact, Language::Japanese)
                ));
            } else {
                parts.push(
                    "質問として認識しましたが、対象・関係を十分に特定できませんでした。".into(),
                );
            }
        }
        Intent::Request => {
            parts.push(format!(
                "目標を「{}」として解釈しました。",
                parsed.goals.first().map(String::as_str).unwrap_or("未特定")
            ));
            if let Some(plan) = plan {
                let steps = plan
                    .steps
                    .iter()
                    .map(|s| format!("{}. {}", s.id + 1, s.description))
                    .collect::<Vec<_>>()
                    .join("。");
                parts.push(format!("依存関係を考慮した初期計画です。{}", steps));
            }
        }
        Intent::Correction => parts.push(
            "訂正として扱います。既存の命題と根拠を比較し、矛盾があれば保留状態にします。".into(),
        ),
        Intent::Assertion => {
            if let Some(fact) = kb.facts.first() {
                parts.push(format!("命題候補「{}」を形成しました。根拠は入力文であり、独立検証済みではありません。",
                    realize_proposition(fact, Language::Japanese)));
            } else {
                parts.push("発話を解析しましたが、確定可能な命題は抽出できませんでした。".into());
            }
        }
        Intent::Unknown => parts.push("解析対象の入力がありません。".into()),
    }
    if !parsed.references.is_empty() {
        let refs = parsed
            .references
            .iter()
            .map(|r| format!("「{}」を「{}」として解釈", r.expression, r.antecedent))
            .collect::<Vec<_>>()
            .join("、");
        parts.push(format!("照応解決: {}。", refs));
    }
    if !inferred.is_empty() {
        let facts = inferred
            .iter()
            .take(3)
            .map(|fact| realize_proposition(fact, Language::Japanese))
            .collect::<Vec<_>>()
            .join("、");
        parts.push(format!("規則から導出した候補: {}。", facts));
    }
    if !contradictions.is_empty() {
        parts.push(format!(
            "注意: 入力内に相反する命題を{}組検出したため、真偽を確定せず矛盾として保持します。",
            contradictions.len()
        ));
    }
    parts.push(format!("解析確信度の暫定値は{:.0}%です。これは文構造の確からしさであり、命題の真実性を示す値ではありません。", confidence * 100.0));
    parts.join("")
}

pub fn realize_proposition(fact: &Proposition, language: Language) -> String {
    if language == Language::English {
        let base = match fact.relation.as_str() {
            "is_a" => format!("{} is a {}", fact.subject, fact.object),
            "has_property" | "is" => format!("{} has the property {}", fact.subject, fact.object),
            "causes" => format!("{} causes {}", fact.subject, fact.object),
            "caused_by" => format!("{} is caused by {}", fact.subject, fact.object),
            "depends_on" => format!("{} depends on {}", fact.subject, fact.object),
            "part_of" => format!("{} is part of {}", fact.subject, fact.object),
            "generates" => format!("{} generates {}", fact.subject, fact.object),
            "requires" => format!("{} requires {}", fact.subject, fact.object),
            "uses" => format!("{} uses {}", fact.subject, fact.object),
            "contains" | "has" => format!("{} contains {}", fact.subject, fact.object),
            _ => format!("{} is related to {}", fact.subject, fact.object),
        };
        if fact.negated {
            format!("It is not established that {base}")
        } else {
            base
        }
    } else {
        match (fact.relation.as_str(), fact.negated) {
            ("is_a", false) => format!("{}は{}です", fact.subject, fact.object),
            ("is_a", true) => format!("{}は{}ではありません", fact.subject, fact.object),
            ("has_property", false) => {
                format!("{}は{}という性質を持ちます", fact.subject, fact.object)
            }
            ("causes", false) => format!("{}は{}を引き起こします", fact.subject, fact.object),
            ("caused_by", false) => format!("{}の原因は{}です", fact.subject, fact.object),
            ("depends_on", false) => format!("{}は{}に依存します", fact.subject, fact.object),
            ("part_of", false) => format!("{}は{}の一部です", fact.subject, fact.object),
            ("generates", false) => format!("{}は{}を生成します", fact.subject, fact.object),
            ("requires", false) => format!("{}は{}を必要とします", fact.subject, fact.object),
            ("uses", false) => format!("{}は{}を使用します", fact.subject, fact.object),
            ("contains" | "has", false) => format!("{}は{}を含みます", fact.subject, fact.object),
            (_, true) => format!(
                "「{}と{}の関係」は否定されています",
                fact.subject, fact.object
            ),
            _ => format!("{}と{}には関係があります", fact.subject, fact.object),
        }
    }
}

fn generate_english_response(
    parsed: &ParsedUtterance,
    kb: &KnowledgeBase,
    inferred: &[Proposition],
    plan: Option<&Plan>,
    confidence: f32,
) -> String {
    match parsed.intent {
        Intent::Greeting => "Hello. I have parsed the input into contextual and semantic structures.".into(),
        Intent::Question => {
            if let Some(fact) = kb.facts.first() {
                format!("I extracted the candidate proposition “{}” from the question. Its current evidence is the supplied text; it has not been independently verified. Parse confidence: {:.0}%.",
                    realize_proposition(fact, Language::English), confidence * 100.0)
            } else {
                format!("I recognized a question, but could not identify a sufficiently complete subject–relation structure. Parse confidence: {:.0}%.",
                    confidence * 100.0)
            }
        }
        Intent::Request => {
            let goal = parsed.goals.first().map(String::as_str).unwrap_or("unspecified goal");
            let steps = plan.map(|p| p.steps.iter().map(|s| format!("{}. {}", s.id + 1, s.description))
                .collect::<Vec<_>>().join("\n")).unwrap_or_default();
            format!("I interpreted the goal as: {goal}\nProposed dependency-aware plan:\n{steps}\nNo task is considered completed without an explicit outcome.")
        }
        Intent::Correction => "I will treat this as a correction candidate and compare it with existing propositions and their evidence. Conflicts remain unresolved until evidence supports a revision.".into(),
        Intent::Assertion => {
            if let Some(fact) = kb.facts.first() {
                format!("I represented “{}” as a candidate proposition. The source is your statement, not independent verification. I derived {} additional candidate(s).",
                    realize_proposition(fact, Language::English), inferred.len())
            } else {
                "I parsed the statement, but could not extract a sufficiently grounded proposition.".into()
            }
        }
        Intent::Unknown => "There is no input to analyze.".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizer_preserves_japanese_and_bounds_output() {
        let tokens = tokenize("AOIは独自に推論する。");
        assert!(tokens.iter().any(|t| t.surface == "AOI"));
        assert!(tokens.iter().any(|t| t.surface == "推論"));
        assert!(tokenize(&"あ".repeat(MAX_INPUT_CHARS + 20)).len() <= MAX_TOKENS);
    }

    #[test]
    fn parser_extracts_intent_constraints_and_clause_roles() {
        let parsed = parse("AOIは独自実装です。外部APIは禁止。実装を進めてください。");
        assert_eq!(parsed.intent, Intent::Request);
        assert!(parsed.constraints.iter().any(|c| c == "禁止"));
        assert!(!parsed.clauses.is_empty());
    }

    #[test]
    fn english_syntax_and_reference_resolution_use_conversation_context() {
        let parsed = parse_with_context(
            "It is stable.",
            &["assistant: The engine is efficient.".into()],
        );
        assert_eq!(parsed.language, Language::English);
        assert_eq!(parsed.references.len(), 1);
        assert_eq!(parsed.references[0].antecedent, "The engine");
        let english = parse("The engine is efficient.");
        assert_eq!(english.clauses[0].subject.as_deref(), Some("The engine"));
        assert_eq!(english.clauses[0].object.as_deref(), Some("efficient"));
    }

    #[test]
    fn english_conditional_rules_are_extracted_and_applied() {
        let parsed = parse("If rain is true then ground is wet.");
        let kb = extract_knowledge(&parsed);
        assert_eq!(kb.rules.len(), 1);
        let fact = Proposition {
            subject: "rain".into(),
            relation: "is".into(),
            object: "true".into(),
            negated: false,
            evidence: "Rain is true.".into(),
        };
        let result = forward_chain(
            &KnowledgeBase {
                facts: vec![fact],
                rules: kb.rules,
                conjunctive_rules: Vec::new(),
            },
            8,
        );
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].object, "wet");
    }

    #[test]
    fn retrieved_user_memory_supports_reference_resolution_below_dialogue_salience() {
        let memory = vec!["AOIは独自の認知システムです。".to_owned()];
        assert_eq!(
            extract_triplet(&memory[0], Language::Japanese).0.as_deref(),
            Some("AOI")
        );
        assert_eq!(
            extract_triplet("それは学習します。", Language::Japanese)
                .0
                .as_deref(),
            Some("それ")
        );
        assert!(is_reference("それ"));

        let parsed = parse_with_context_and_memory("それは学習します。", &[], &memory);
        assert_eq!(
            parsed.references.len(),
            1,
            "resolved references: {:?}",
            parsed.references
        );
        assert_eq!(parsed.references[0].antecedent, "AOI");
        assert_eq!(parsed.references[0].source, "persistent_user_memory");

        let history = vec!["user: PATHOSは認知制御機構です。".to_owned()];
        let with_dialogue = parse_with_context_and_memory("それは重要です。", &history, &memory);
        assert_eq!(with_dialogue.references[0].antecedent, "PATHOS");
        assert_eq!(with_dialogue.references[0].source, "conversation_context");
    }

    #[test]
    fn japanese_long_distance_reference_searches_more_than_eight_turns() {
        let mut history = vec!["user: はい。".to_owned(); 12];
        history[0] = "user: AOIは独自の認知システムです。".into();
        let parsed = parse_with_context("それは学習します。", &history);
        assert_eq!(parsed.references.len(), 1);
        assert_eq!(parsed.references[0].antecedent, "AOI");
    }

    #[test]
    fn ambiguous_discourse_candidates_are_not_forced_into_a_guess() {
        let history = vec![
            "user: PATHOSは認知制御機構です。".to_owned(),
            "user: PECPは権限制御機構です。".to_owned(),
        ];
        let parsed = parse_with_context("それは重要です。", &history);
        assert!(parsed.references.is_empty());
        assert_eq!(parsed.clauses[0].subject.as_deref(), Some("それ"));
    }

    #[test]
    fn japanese_anaphora_resolves_to_previous_clause_subject() {
        let parsed = parse("AOIは認知機構です。それは学習します。");
        assert_eq!(parsed.references.len(), 1);
        assert_eq!(parsed.references[0].antecedent, "AOI");
    }

    #[test]
    fn syntax_graph_links_subject_object_negation_and_coreference() {
        let parsed = parse("AOIは外部APIを使わない。それはローカルです。");
        assert!(parsed
            .dependencies
            .iter()
            .any(|arc| arc.role == DependencyRole::Subject));
        assert!(parsed
            .dependencies
            .iter()
            .any(|arc| arc.role == DependencyRole::Object));
        assert!(parsed
            .dependencies
            .iter()
            .any(|arc| arc.role == DependencyRole::Negation));
        assert!(parsed
            .dependencies
            .iter()
            .any(|arc| arc.role == DependencyRole::Coreference));
    }

    #[test]
    fn derived_inference_provenance_is_not_confused_with_user_evidence() {
        let derived = Proposition {
            subject: "rain".into(),
            relation: "causes".into(),
            object: "wet_ground".into(),
            negated: false,
            evidence: "導出規則: rain is true -> ground wet".into(),
        };
        let conjunctive = Proposition {
            evidence: "複数前提の論理規則から導出".into(),
            ..derived.clone()
        };
        let user_statement = Proposition {
            evidence: "雨が降ると地面が濡れる。".into(),
            ..derived
        };
        assert!(is_derived_fact(&conjunctive));
        assert!(is_derived_fact(&user_statement.clone().clone()) == false || !is_derived_fact(&user_statement));
        assert!(!is_derived_fact(&user_statement));
    }

    #[test]
    fn structural_review_passes_for_a_consistent_native_result() {
        let result =
            analyze_with_memory("AOIは自律知能です。", &[], &[], &LearningState::default());
        let report = review_result(&result);
        assert_eq!(report.checks, 8);
        assert!(report.passed(), "review failures: {:?}", report.failures);
    }

    #[test]
    fn structural_review_detects_an_unreproducible_inference() {
        let mut result =
            analyze_with_memory("AOIは自律知能です。", &[], &[], &LearningState::default());
        result.inferred_facts.push(Proposition {
            subject: "unsupported".into(),
            relation: "is".into(),
            object: "invented".into(),
            negated: false,
            evidence: "test-only injected conclusion".into(),
        });

        let report = review_result(&result);
        assert!(!report.passed());
        assert!(report
            .failures
            .contains(&"inference_reproduction_mismatch".to_owned()));
    }

    #[test]
    fn concepts_keep_evidence_and_semantic_edges() {
        let parsed = parse("PATHOSは認知制御機構です。");
        let graph = form_concepts(&parsed);
        assert!(!graph.concepts.is_empty());
        assert!(graph.concepts.values().any(|c| !c.evidence.is_empty()));
        assert!(!graph.relations.is_empty());
    }

    #[test]
    fn japanese_and_english_hierarchies_produce_typed_edges() {
        let japanese = form_concepts(&parse("PATHOSは認知制御機構です。"));
        assert!(japanese
            .relations
            .iter()
            .any(|r| r.kind == RelationKind::IsA));
        let english = form_concepts(&parse("A neural parser is a type of language component."));
        assert!(english
            .relations
            .iter()
            .any(|r| r.kind == RelationKind::IsA));
    }

    #[test]
    fn forward_chaining_derives_only_matching_conclusions() {
        let kb = KnowledgeBase {
            facts: vec![Proposition {
                subject: "rain".into(),
                relation: "is".into(),
                object: "true".into(),
                negated: false,
                evidence: "observed".into(),
            }],
            rules: vec![Implication {
                premise_subject: "rain".into(),
                premise_relation: "is".into(),
                premise_object: "true".into(),
                premise_negated: false,
                conclusion_subject: "ground".into(),
                conclusion_relation: "becomes".into(),
                conclusion_object: "wet".into(),
                conclusion_negated: false,
            }],
            conjunctive_rules: Vec::new(),
        };
        let inferred = forward_chain(&kb, 8);
        assert_eq!(inferred.len(), 1);
        assert_eq!(inferred[0].object, "wet");
    }

    #[test]
    fn forward_chaining_respects_negative_premise_and_conclusion_polarity() {
        let parsed = parse("If rain is not true then ground is not wet.");
        let extracted = extract_knowledge(&parsed);
        assert_eq!(extracted.rules.len(), 1);
        let rule = &extracted.rules[0];
        assert!(rule.premise_negated);
        assert!(rule.conclusion_negated);

        let positive_fact = Proposition {
            subject: "rain".into(),
            relation: "is".into(),
            object: "true".into(),
            negated: false,
            evidence: "Rain is true.".into(),
        };
        let positive_kb = KnowledgeBase {
            facts: vec![positive_fact],
            rules: extracted.rules.clone(),
            conjunctive_rules: Vec::new(),
        };
        assert!(forward_chain(&positive_kb, 8).is_empty());

        let negative_fact = Proposition {
            subject: "rain".into(),
            relation: "is".into(),
            object: "true".into(),
            negated: true,
            evidence: "Rain is not true.".into(),
        };
        let negative_kb = KnowledgeBase {
            facts: vec![negative_fact],
            rules: extracted.rules,
            conjunctive_rules: Vec::new(),
        };
        let inferred = forward_chain(&negative_kb, 8);
        assert_eq!(inferred.len(), 1);
        assert_eq!(inferred[0].subject, "ground");
        assert_eq!(inferred[0].object, "wet");
        assert!(inferred[0].negated);
    }

    #[test]
    fn conditional_knowledge_rules_fire_only_for_matching_facts() {
        let parsed = parse("雨はtrue。雨はtrueなら地面が濡れる。");
        let kb = extract_knowledge(&parsed);
        assert_eq!(kb.rules.len(), 1);
        let inferred = forward_chain(&kb, 8);
        assert_eq!(inferred.len(), 1);
        assert!(inferred[0].object.contains("濡れる"));
    }

    #[test]
    fn variable_rule_unifies_and_substitutes_across_multiple_facts() {
        let kb = KnowledgeBase {
            facts: vec![Proposition {
                subject: "Socrates".into(),
                relation: "is_a".into(),
                object: "human".into(),
                negated: false,
                evidence: "observed".into(),
            }],
            rules: vec![Implication {
                premise_subject: "$person".into(),
                premise_relation: "is_a".into(),
                premise_object: "human".into(),
                premise_negated: false,
                conclusion_subject: "$person".into(),
                conclusion_relation: "is_a".into(),
                conclusion_object: "mortal".into(),
                conclusion_negated: false,
            }],
            conjunctive_rules: Vec::new(),
        };
        let result = forward_chain(&kb, 8);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].subject, "Socrates");
        assert_eq!(result[0].object, "mortal");
    }

    #[test]
    fn conjunctive_rules_join_shared_variables() {
        let fact = |s: &str, r: &str, o: &str| Proposition {
            subject: s.into(),
            relation: r.into(),
            object: o.into(),
            negated: false,
            evidence: "test".into(),
        };
        let rule = LogicRule {
            premises: vec![fact("$x", "parent", "$y"), fact("$y", "parent", "$z")],
            conclusion: fact("$x", "grandparent", "$z"),
        };
        let result = forward_chain_conjunctive(
            &[fact("A", "parent", "B"), fact("B", "parent", "C")],
            &[rule],
            8,
        );
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].subject, "A");
        assert_eq!(result[0].object, "C");
    }

    #[test]
    fn contradictory_polarities_are_detected() {
        let positive = Proposition {
            subject: "A".into(),
            relation: "is".into(),
            object: "B".into(),
            negated: false,
            evidence: "yes".into(),
        };
        let negative = Proposition {
            negated: true,
            evidence: "no".into(),
            ..positive.clone()
        };
        assert_eq!(detect_contradictions(&[positive, negative]).len(), 1);
    }

    #[test]
    fn response_realization_uses_semantic_predicate_and_polarity() {
        let fact = Proposition {
            subject: "AOI".into(),
            relation: "uses".into(),
            object: "local memory".into(),
            negated: false,
            evidence: "source".into(),
        };
        assert!(realize_proposition(&fact, Language::English).contains("uses local memory"));
        assert!(realize_proposition(&fact, Language::Japanese).contains("使用します"));
        let negative = Proposition {
            negated: true,
            ..fact
        };
        assert!(realize_proposition(&negative, Language::Japanese).contains("否定されています"));
    }

    #[test]
    fn planner_builds_acyclic_dependencies() {
        let plan = build_plan("調査して設計し実装し検証する", &["外部API禁止".into()]);
        assert!(plan.valid);
        assert!(plan.steps.len() >= 3);
        for step in &plan.steps {
            assert!(step
                .depends_on
                .iter()
                .all(|dependency| *dependency < step.id));
        }
    }

    #[test]
    fn negative_semantic_feedback_disables_unreliable_coreference() {
        let mut learning = LearningState::default();
        for _ in 0..5 {
            learning.observe_strategy("semantic_parse", false);
        }
        let result = analyze(
            "It is stable.",
            &["user: The engine is efficient.".into()],
            &learning,
        );
        assert!(result.parsed.references.is_empty());
        assert_eq!(result.parsed.clauses[0].subject.as_deref(), Some("It"));
    }

    #[test]
    fn learning_reliability_responds_to_observed_feedback() {
        let mut state = LearningState::default();
        assert_eq!(state.reliability("response"), 0.5);
        state.observe_strategy("response", true);
        state.observe_strategy("response", true);
        state.observe_strategy("response", false);
        assert!(state.reliability("response") > 0.5);
        assert_eq!(state.revision_count, 3);
    }
    #[test]
    fn failure_diagnosis_creates_a_candidate_and_validation_is_evidence_gated() {
        let mut state = LearningState::default();
        state.record_failure("semantic_parse", "ambiguous_reference");
        let id = state.candidate_rules.keys().next().unwrap().clone();
        assert_eq!(state.candidate_rules[&id].status, CandidateStatus::Proposed);
        state.validate_candidate(&id, true);
        state.validate_candidate(&id, true);
        assert_eq!(state.candidate_rules[&id].status, CandidateStatus::Proposed);
        state.validate_candidate(&id, true);
        assert_eq!(
            state.candidate_rules[&id].status,
            CandidateStatus::Validated
        );
    }

    #[test]
    fn learning_calibration_survives_restart() {
        let path = std::env::temp_dir().join(format!(
            "aoi-native-learning-{}-{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut state = LearningState::open_file(&path).unwrap();
        state.observe_strategy("response_composition", true);
        state.persist().unwrap();
        let restored = LearningState::open_file(&path).unwrap();
        assert_eq!(restored.revision_count, 1);
        assert!(restored.reliability("response_composition") > 0.5);
        std::fs::remove_file(path).unwrap();
    }
}
