//! LINGUA: local-first language and meaning subsystem for AOI.
//! Japanese is the primary design target; English is a supported secondary path.
//! No hosted model, external API, corpus download, or runtime network access is used.

use std::collections::BTreeMap;

const MAX_INPUT_CHARS: usize = 12_000;
const MAX_MORPHEMES: usize = 2_048;
const MAX_SENTENCES: usize = 96;
const MAX_HISTORY_TURNS: usize = 32;
const MAX_CANDIDATES: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    Japanese,
    English,
    Mixed,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartOfSpeech {
    Noun,
    ProperNoun,
    Pronoun,
    Verb,
    Adjective,
    Adverb,
    CaseParticle,
    TopicParticle,
    ConjunctiveParticle,
    Auxiliary,
    Prefix,
    Suffix,
    Number,
    Symbol,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Morpheme {
    pub surface: String,
    pub lemma: String,
    pub pos: PartOfSpeech,
    pub sentence: usize,
    pub index: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SemanticRole {
    Topic,
    Agent,
    Theme,
    Goal,
    Source,
    Location,
    Instrument,
    Attribute,
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoleArgument {
    pub role: SemanticRole,
    pub text: String,
    pub case_marker: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Polarity {
    Positive,
    Negative,
    DoubleNegative,
    Uncertain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Modality {
    Asserted,
    Possible,
    Necessary,
    Obligatory,
    Desiderative,
    Intentional,
    Conditional,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemanticFrame {
    pub sentence: String,
    pub predicate: String,
    pub arguments: Vec<RoleArgument>,
    pub polarity: Polarity,
    pub modality: Modality,
    pub tense: String,
    pub conditional: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bunsetsu {
    pub id: usize,
    pub text: String,
    pub head: String,
    pub role: Option<SemanticRole>,
    pub head_frame: Option<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceCandidate {
    pub expression: String,
    pub antecedent: String,
    pub score: f32,
    pub source: String,
    pub resolved: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmbiguityKind {
    Coreference,
    CaseAttachment,
    PredicateAttachment,
    Scope,
    Coordination,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Ambiguity {
    pub kind: AmbiguityKind,
    pub expression: String,
    pub alternatives: Vec<String>,
    pub score_gap: f32,
    pub explanation: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LinguaAnalysis {
    pub language: Language,
    pub morphemes: Vec<Morpheme>,
    pub bunsetsu: Vec<Bunsetsu>,
    pub frames: Vec<SemanticFrame>,
    pub references: Vec<ReferenceCandidate>,
    pub ambiguities: Vec<Ambiguity>,
    pub confidence: f32,
}

const JAPANESE_LEXICON: &[&str] = &[
    "なければならない",
    "ないわけではない",
    "なくはない",
    "ではありません",
    "じゃありません",
    "ということ",
    "というもの",
    "であること",
    "してください",
    "してくださいね",
    "しなければ",
    "しなければなら",
    "ではなく",
    "だけではなく",
    "にもかかわらず",
    "可能性がある",
    "必要がある",
    "ことができる",
    "ことになる",
    "ことがある",
    "ありがとうございます",
    "よろしくお願いします",
    "おはようございます",
    "こんにちは",
    "こんばんは",
    "お疲れさま",
    "お疲れ様",
    "すみません",
    "コンピューター",
    "プログラミング",
    "アーキテクチャ",
    "アルゴリズム",
    "自然言語処理",
    "自然言語理解",
    "意味解析",
    "意味表現",
    "意味関係",
    "文脈理解",
    "文脈統合",
    "照応解析",
    "長距離照応",
    "曖昧性解消",
    "概念形成",
    "知識形成",
    "知識グラフ",
    "論理推論",
    "述語論理",
    "問題解決",
    "自己学習",
    "推論能力",
    "文章生成",
    "計算資源",
    "外部依存",
    "外部モデル",
    "外部API",
    "クラウドAPI",
    "記憶台帳",
    "認知機構",
    "情動機構",
    "言語機構",
    "言語モジュール",
    "意味役割",
    "実行結果",
    "依存関係",
    "係り受け",
    "形態素解析",
    "構文解析",
    "予測誤差",
    "内発的動機",
    "自律知能",
    "人工全知知能",
    "推論する",
    "理解する",
    "形成する",
    "統合する",
    "解決する",
    "実装する",
    "検証する",
    "設計する",
    "改善する",
    "学習する",
    "生成する",
    "記録する",
    "比較する",
    "評価する",
    "説明する",
    "考えます",
    "考える",
    "考えた",
    "考えて",
    "考えている",
    "分かります",
    "わかります",
    "分からない",
    "わからない",
    "できます",
    "できない",
    "できる",
    "しています",
    "している",
    "しました",
    "していた",
    "される",
    "された",
    "されている",
    "あります",
    "ありません",
    "あった",
    "ある",
    "いる",
    "だった",
    "でした",
    "です",
    "だ",
    "である",
    "行います",
    "行う",
    "行った",
    "行って",
    "作ります",
    "作る",
    "使います",
    "使う",
    "使わない",
    "使った",
    "持つ",
    "持って",
    "必要",
    "重要",
    "可能",
    "不可能",
    "正しい",
    "間違い",
    "大きい",
    "小さい",
    "高い",
    "低い",
    "新しい",
    "古い",
    "速い",
    "遅い",
    "強い",
    "弱い",
    "難しい",
    "易しい",
    "私",
    "あなた",
    "マスター",
    "彼",
    "彼女",
    "自分",
    "自身",
    "これ",
    "それ",
    "あれ",
    "ここ",
    "そこ",
    "あそこ",
    "この",
    "その",
    "あの",
    "どれ",
    "どの",
    "誰",
    "何",
    "前者",
    "後者",
    "当該",
    "同じ",
    "別の",
    "他の",
    "PATHOS",
    "PECP",
    "LINGUA",
    "AOI",
    "EGO",
    "再",
    "超",
    "非",
    "無",
    "未",
    "不",
    "御",
    "的",
    "性",
    "化",
    "者",
    "さん",
    "ちゃん",
    "らしさ",
    "非常に",
];

const JAPANESE_PARTICLES: &[&str] = &[
    "について",
    "に対して",
    "によって",
    "として",
    "において",
    "により",
    "から",
    "まで",
    "より",
    "だけ",
    "しか",
    "ほど",
    "くらい",
    "ぐらい",
    "けれど",
    "けれども",
    "けど",
    "ので",
    "のに",
    "ながら",
    "たり",
    "なら",
    "れば",
    "たら",
    "ても",
    "でも",
    "って",
    "とか",
    "は",
    "が",
    "を",
    "に",
    "へ",
    "で",
    "と",
    "の",
    "も",
    "や",
    "ね",
    "よ",
    "ぞ",
    "さ",
    "か",
    "な",
    "わ",
];

const ENGLISH_VERBS: &[&str] = &[
    "is",
    "am",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "has",
    "have",
    "had",
    "does",
    "do",
    "did",
    "can",
    "could",
    "may",
    "might",
    "must",
    "shall",
    "should",
    "will",
    "would",
    "build",
    "creates",
    "create",
    "created",
    "uses",
    "use",
    "used",
    "needs",
    "need",
    "requires",
    "require",
    "depends",
    "depend",
    "causes",
    "cause",
    "caused",
    "makes",
    "make",
    "made",
    "learns",
    "learn",
    "learned",
    "understands",
    "understand",
    "means",
    "mean",
    "represents",
    "represent",
    "contains",
    "contain",
    "supports",
    "support",
    "improves",
    "improve",
    "works",
    "work",
    "runs",
    "run",
    "generates",
    "generate",
    "compares",
    "compare",
    "analyzes",
    "analyze",
    "explains",
    "explain",
    "discovers",
    "discover",
];

const JAPANESE_PRONOUNS: &[&str] = &[
    "それ", "これ", "あれ", "その", "この", "あの", "彼", "彼女", "自分", "自身", "前者", "後者",
    "当該",
];
const ENGLISH_PRONOUNS: &[&str] = &[
    "it", "this", "that", "these", "those", "he", "she", "they", "them", "him", "her", "one",
    "ones", "former", "latter",
];

pub fn analyze(input: &str, history: &[String]) -> LinguaAnalysis {
    analyze_with_memory(input, history, &[])
}

/// Analyze an utterance with conversational context and separately attributed
/// persistent memory. Conversation context has precedence over recalled memory.
pub fn analyze_with_memory(
    input: &str,
    history: &[String],
    recalled_memories: &[String],
) -> LinguaAnalysis {
    let bounded: String = input.chars().take(MAX_INPUT_CHARS).collect();
    let language = detect_language(&bounded);
    let mut morphemes = tokenize(&bounded);
    morphemes.truncate(MAX_MORPHEMES);
    let sentences = split_sentences(&bounded);
    let mut frames = Vec::new();
    let mut bunsetsu = Vec::new();
    for (sentence_index, sentence) in sentences.iter().take(MAX_SENTENCES).enumerate() {
        let local = tokenize_sentence(sentence, sentence_index);
        if local.is_empty() {
            continue;
        }
        let frame = if contains_japanese(sentence) {
            parse_japanese_frame(sentence, &local)
        } else {
            parse_english_frame(sentence, &local)
        };
        if let Some(frame) = frame {
            let frame_index = frames.len();
            build_bunsetsu(&local, frame_index, &mut bunsetsu);
            frames.push(frame);
        }
    }
    let mut ambiguities = Vec::new();
    detect_attachment_ambiguity(&frames, &mut ambiguities);
    detect_scope_ambiguity(&bounded, &mut ambiguities);
    let references = resolve_references(
        &mut frames,
        history,
        recalled_memories,
        &mut ambiguities,
    );
    let known = morphemes
        .iter()
        .filter(|m| m.pos != PartOfSpeech::Unknown)
        .count();
    let lexical_ratio = if morphemes.is_empty() {
        0.0
    } else {
        known as f32 / morphemes.len() as f32
    };
    let structural = if frames.is_empty() { 0.0 } else { 0.2 };
    let completeness = frames
        .iter()
        .map(|frame| {
            let mut score: f32 = 0.25;
            if !frame.predicate.is_empty() {
                score += 0.35;
            }
            if !frame.arguments.is_empty() {
                score += 0.25;
            }
            if frame.arguments.len() > 1 {
                score += 0.15;
            }
            score.min(1.0)
        })
        .sum::<f32>()
        / frames.len().max(1) as f32;
    let confidence =
        (0.15 + lexical_ratio * 0.3 + structural + completeness * 0.3).clamp(0.0, 0.92);
    LinguaAnalysis {
        language,
        morphemes,
        bunsetsu,
        frames,
        references,
        ambiguities,
        confidence,
    }
}

fn detect_language(input: &str) -> Language {
    let japanese = contains_japanese(input);
    let english = input.chars().any(|c| c.is_ascii_alphabetic());
    match (japanese, english) {
        (true, true) => Language::Mixed,
        (true, false) => Language::Japanese,
        (false, true) => Language::English,
        _ => Language::Unknown,
    }
}

fn contains_japanese(input: &str) -> bool {
    input
        .chars()
        .any(|c| ('\u{3040}'..='\u{30ff}').contains(&c) || ('\u{3400}'..='\u{9fff}').contains(&c))
}

fn is_japanese_char(c: char) -> bool {
    ('\u{3040}'..='\u{30ff}').contains(&c) || ('\u{3400}'..='\u{9fff}').contains(&c)
}

fn is_punctuation(c: char) -> bool {
    matches!(
        c,
        '。' | '、'
            | '！'
            | '？'
            | '!'
            | '?'
            | '.'
            | ','
            | ';'
            | '；'
            | ':'
            | '：'
            | '('
            | ')'
            | '（'
            | '）'
            | '['
            | ']'
            | '「'
            | '」'
            | '『'
            | '』'
            | '"'
            | '\''
    )
}

fn longest_japanese_match(chars: &[char], start: usize) -> Option<String> {
    let candidates = JAPANESE_LEXICON.iter().chain(JAPANESE_PARTICLES.iter());
    let mut best: Option<&str> = None;
    for candidate in candidates {
        let word: Vec<char> = candidate.chars().collect();
        if start + word.len() <= chars.len()
            && chars[start..start + word.len()] == word[..]
            && best
                .map(|current| word.len() > current.chars().count())
                .unwrap_or(true)
        {
            best = Some(candidate);
        }
    }
    best.map(str::to_owned)
}

fn tokenize(input: &str) -> Vec<Morpheme> {
    let mut output = Vec::new();
    for (sentence, part) in split_sentences(input).iter().enumerate() {
        output.extend(tokenize_sentence(part, sentence));
        if output.len() >= MAX_MORPHEMES {
            break;
        }
    }
    output.truncate(MAX_MORPHEMES);
    for (index, token) in output.iter_mut().enumerate() {
        token.index = index;
    }
    output
}

fn tokenize_sentence(input: &str, sentence: usize) -> Vec<Morpheme> {
    let chars: Vec<char> = input.chars().collect();
    let mut output = Vec::new();
    let mut i = 0usize;
    while i < chars.len() && output.len() < MAX_MORPHEMES {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            let start = i;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '-')
            {
                i += 1;
            }
            let surface: String = chars[start..i].iter().collect();
            let pos = classify(&surface, false);
            output.push(Morpheme {
                lemma: surface.to_ascii_lowercase(),
                surface,
                pos,
                sentence,
                index: output.len(),
            });
            continue;
        }
        if is_punctuation(ch) {
            output.push(Morpheme {
                surface: ch.to_string(),
                lemma: ch.to_string(),
                pos: PartOfSpeech::Symbol,
                sentence,
                index: output.len(),
            });
            i += 1;
            continue;
        }
        if is_japanese_char(ch) {
            if let Some(word) = longest_japanese_match(&chars, i) {
                i += word.chars().count();
                let pos = classify(&word, true);
                output.push(Morpheme {
                    lemma: word.clone(),
                    surface: word,
                    pos,
                    sentence,
                    index: output.len(),
                });
                continue;
            }
            let start = i;
            i += 1;
            while i < chars.len() && is_japanese_char(chars[i]) {
                if longest_japanese_match(&chars, i).is_some() {
                    break;
                }
                if chars[i].is_whitespace() || is_punctuation(chars[i]) {
                    break;
                }
                i += 1;
            }
            let surface: String = chars[start..i].iter().collect();
            let pos = classify(&surface, true);
            output.push(Morpheme {
                lemma: surface.clone(),
                surface,
                pos,
                sentence,
                index: output.len(),
            });
            continue;
        }
        output.push(Morpheme {
            surface: ch.to_string(),
            lemma: ch.to_string(),
            pos: PartOfSpeech::Symbol,
            sentence,
            index: output.len(),
        });
        i += 1;
    }
    output
}

fn classify(word: &str, japanese: bool) -> PartOfSpeech {
    if ["AOI", "EGO", "PATHOS", "PECP", "LINGUA"].contains(&word) {
        return PartOfSpeech::ProperNoun;
    }
    if ["再", "超", "非", "無", "未", "不", "御"].contains(&word) {
        return PartOfSpeech::Prefix;
    }
    if ["的", "性", "化", "者", "さん", "ちゃん", "らしさ"].contains(&word) {
        return PartOfSpeech::Suffix;
    }
    if [
        "とても",
        "非常に",
        "すぐ",
        "常に",
        "必ず",
        "ゆっくり",
        "かなり",
        "only",
        "just",
        "very",
        "really",
        "quickly",
        "slowly",
        "already",
        "often",
        "always",
        "never",
    ]
    .iter()
    .any(|term| term.eq_ignore_ascii_case(word))
    {
        return PartOfSpeech::Adverb;
    }
    if word.chars().all(|c| c.is_ascii_digit()) {
        return PartOfSpeech::Number;
    }
    if JAPANESE_PRONOUNS.contains(&word)
        || ENGLISH_PRONOUNS
            .iter()
            .any(|p| p.eq_ignore_ascii_case(word))
    {
        return PartOfSpeech::Pronoun;
    }
    if JAPANESE_PARTICLES.contains(&word) {
        return match word {
            "は" => PartOfSpeech::TopicParticle,
            "が" | "を" | "に" | "へ" | "で" | "と" | "から" | "まで" | "より" | "の" => {
                PartOfSpeech::CaseParticle
            }
            _ => PartOfSpeech::ConjunctiveParticle,
        };
    }
    if [
        "ない",
        "ません",
        "ぬ",
        "ず",
        "た",
        "ます",
        "です",
        "だ",
        "らしい",
        "ようだ",
        "そうだ",
    ]
    .contains(&word)
    {
        return PartOfSpeech::Auxiliary;
    }
    if ["は", "が", "を", "に", "へ", "で", "と", "の", "も"].contains(&word) {
        return PartOfSpeech::CaseParticle;
    }
    if !japanese && ENGLISH_VERBS.iter().any(|v| v.eq_ignore_ascii_case(word)) {
        return PartOfSpeech::Verb;
    }
    if japanese {
        if word.ends_with("する")
            || word.ends_with("した")
            || word.ends_with("します")
            || word.ends_with("できる")
            || word.ends_with("できない")
            || word.ends_with("行う")
            || word.ends_with("行った")
            || word.ends_with("使う")
            || word.ends_with("使わない")
            || word.ends_with("考える")
            || word.ends_with("学ぶ")
            || word.ends_with("なる")
            || word.ends_with("持つ")
            || word.ends_with("作る")
            || word.ends_with("分かる")
            || word.ends_with("わかる")
            || word.ends_with("生じる")
            || word.ends_with("起こす")
            || word.ends_with("含む")
            || word.ends_with("求める")
            || word.ends_with("示す")
            || word.ends_with("与える")
            || word.ends_with("得る")
            || word.ends_with("ある")
            || word.ends_with("いる")
        {
            return PartOfSpeech::Verb;
        }
        if word.ends_with('い') && word.chars().count() > 1 {
            return PartOfSpeech::Adjective;
        }
        if word.chars().all(|c| ('\u{30a0}'..='\u{30ff}').contains(&c)) {
            return PartOfSpeech::Noun;
        }
        if word.chars().any(|c| ('\u{3400}'..='\u{9fff}').contains(&c)) {
            return PartOfSpeech::Noun;
        }
    }
    if word.chars().all(|c| c.is_ascii_punctuation()) {
        return PartOfSpeech::Symbol;
    }
    if word.chars().any(|c| c.is_alphabetic()) {
        return PartOfSpeech::Noun;
    }
    PartOfSpeech::Unknown
}

fn split_sentences(input: &str) -> Vec<String> {
    let mut result = Vec::new();
    let mut current = String::new();
    for ch in input.chars().take(MAX_INPUT_CHARS) {
        current.push(ch);
        if matches!(ch, '。' | '！' | '？' | '!' | '?' | '\n' | ';' | '；') {
            if !current.trim().is_empty() {
                result.push(current.trim().to_owned());
            }
            current.clear();
            if result.len() >= MAX_SENTENCES {
                break;
            }
        }
    }
    if !current.trim().is_empty() && result.len() < MAX_SENTENCES {
        result.push(current.trim().to_owned());
    }
    result
}

fn phrase_text(tokens: &[Morpheme]) -> String {
    tokens
        .iter()
        .filter(|token| token.pos != PartOfSpeech::Symbol)
        .map(|token| token.surface.as_str())
        .collect::<Vec<_>>()
        .join("")
        .trim()
        .to_owned()
}

fn parse_japanese_frame(sentence: &str, tokens: &[Morpheme]) -> Option<SemanticFrame> {
    let mut arguments = Vec::new();
    let mut chunk: Vec<Morpheme> = Vec::new();
    let mut last_case = String::new();
    for token in tokens {
        let marker = token.surface.as_str();
        let role = match marker {
            "は" => Some(SemanticRole::Topic),
            "が" => Some(SemanticRole::Agent),
            "を" => Some(SemanticRole::Theme),
            "に" | "へ" => Some(SemanticRole::Goal),
            "から" => Some(SemanticRole::Source),
            "で" => Some(
                if chunk.iter().any(|part| {
                    ["道具", "手段", "ツール", "方法", "ソフト", "装置"]
                        .iter()
                        .any(|term| part.surface.contains(term))
                }) {
                    SemanticRole::Instrument
                } else {
                    SemanticRole::Location
                },
            ),
            "の" => Some(SemanticRole::Attribute),
            _ => None,
        };
        if let Some(role) = role {
            let phrase = phrase_text(&chunk);
            if !phrase.is_empty() {
                arguments.push(RoleArgument {
                    role,
                    text: phrase,
                    case_marker: marker.to_owned(),
                });
                last_case = marker.to_owned();
            }
            chunk.clear();
        } else if matches!(token.pos, PartOfSpeech::Symbol) {
            continue;
        } else {
            chunk.push(token.clone());
        }
    }
    let trailing = phrase_text(&chunk);
    let copula = ["です", "だ", "である", "でした", "だった"];
    let negative = [
        "ない",
        "ません",
        "ぬ",
        "ず",
        "使わない",
        "できない",
        "ありません",
        "ではない",
        "ではありません",
    ];
    let predicate_index = chunk.iter().rposition(|token| {
        token.pos == PartOfSpeech::Verb
            || token.pos == PartOfSpeech::Adjective
            || copula.contains(&token.surface.as_str())
    });
    let raw_predicate = predicate_index
        .map(|index| chunk[index].surface.clone())
        .unwrap_or_else(|| {
            if !trailing.is_empty() {
                trailing.clone()
            } else {
                String::new()
            }
        });
    let is_copular = copula.contains(&raw_predicate.as_str());
    let predicate = if is_copular {
        "is_a".to_owned()
    } else {
        raw_predicate
    };
    if predicate.is_empty() && arguments.is_empty() {
        return None;
    }

    if is_copular {
        let nominal = chunk
            .iter()
            .take(predicate_index.unwrap_or(chunk.len()))
            .map(|token| token.surface.as_str())
            .collect::<String>();
        if !nominal.is_empty() {
            arguments.push(RoleArgument {
                role: SemanticRole::Attribute,
                text: nominal,
                case_marker: "copula".into(),
            });
        }
    } else if predicate_index.is_some() {
        let predicate_start = predicate_index.unwrap();
        let prefix = chunk
            .iter()
            .take(predicate_start)
            .map(|token| token.surface.as_str())
            .collect::<String>();
        if !prefix.is_empty() && !arguments.iter().any(|a| a.text == prefix) {
            arguments.push(RoleArgument {
                role: SemanticRole::Other,
                text: prefix,
                case_marker: last_case.clone(),
            });
        }
    }

    let sentence_flat = sentence.replace(' ', "");
    let double_negative =
        sentence_flat.contains("なくはない") || sentence_flat.contains("ないわけではない");
    let uncertain_polarity = sentence_flat.contains("とは言い切れない")
        || sentence_flat.contains("かどうか分からない")
        || sentence_flat.contains("かどうか分かりません");
    let negated = negative.iter().any(|term| sentence_flat.contains(term));
    let polarity = if double_negative {
        Polarity::DoubleNegative
    } else if uncertain_polarity {
        Polarity::Uncertain
    } else if negated {
        Polarity::Negative
    } else {
        Polarity::Positive
    };
    let conditional = [
        "なら",
        "れば",
        "たら",
        "場合",
        "とき",
        "もし",
        "ならば",
        "なければ",
    ]
    .iter()
    .any(|term| sentence_flat.contains(term));
    let modality = if sentence_flat.contains("かどうか不明") || sentence_flat.contains("不確定")
    {
        Modality::Unknown
    } else if conditional {
        Modality::Conditional
    } else if sentence_flat.contains("かもしれない") || sentence_flat.contains("可能性") {
        Modality::Possible
    } else if sentence_flat.contains("必ず") || sentence_flat.contains("必要がある") {
        Modality::Necessary
    } else if sentence_flat.contains("べき") || sentence_flat.contains("なければならない")
    {
        Modality::Obligatory
    } else if sentence_flat.contains("たい") {
        Modality::Desiderative
    } else if sentence_flat.contains("つもり") {
        Modality::Intentional
    } else {
        Modality::Asserted
    };
    let tense = if sentence_flat.contains("した")
        || sentence_flat.contains("だった")
        || sentence_flat.contains("でした")
    {
        "past"
    } else if sentence_flat.contains("する")
        || sentence_flat.contains("します")
        || sentence_flat.contains("だ")
    {
        "non_past"
    } else {
        "unspecified"
    };
    Some(SemanticFrame {
        sentence: sentence.to_owned(),
        predicate,
        arguments,
        polarity,
        modality,
        tense: tense.into(),
        conditional,
    })
}

fn parse_english_frame(sentence: &str, tokens: &[Morpheme]) -> Option<SemanticFrame> {
    let words: Vec<String> = tokens
        .iter()
        .filter(|token| token.pos != PartOfSpeech::Symbol)
        .map(|token| token.surface.clone())
        .collect();
    if words.is_empty() {
        return None;
    }
    let lower: Vec<String> = words.iter().map(|word| word.to_ascii_lowercase()).collect();
    let verb_index = lower
        .iter()
        .position(|word| ENGLISH_VERBS.contains(&word.as_str()));
    let auxiliary_index = verb_index?;
    let auxiliary = lower[auxiliary_index].clone();
    let auxiliary_words = [
        "is", "am", "are", "was", "were", "be", "been", "being", "has", "have", "had", "does",
        "do", "did", "can", "could", "may", "might", "must", "shall", "should", "will", "would",
    ];
    let lexical_index = if auxiliary_words.contains(&auxiliary.as_str()) {
        (auxiliary_index + 1..lower.len())
            .find(|index| {
                ENGLISH_VERBS.contains(&lower[*index].as_str())
                    && !auxiliary_words.contains(&lower[*index].as_str())
            })
            .unwrap_or(auxiliary_index)
    } else {
        auxiliary_index
    };
    let subject = words[..auxiliary_index].join(" ").trim().to_owned();
    let mut polarity = Polarity::Positive;
    let negated_between = lexical_index > auxiliary_index
        && lower[auxiliary_index + 1..=lexical_index]
            .iter()
            .any(|word| ["not", "never", "n't"].contains(&word.as_str()));
    if negated_between || lower.iter().any(|word| word == "cannot" || word == "can't") {
        polarity = Polarity::Negative;
    }
    let mut object = words[lexical_index + 1..]
        .iter()
        .filter(|word| !["not", "never", "n't"].contains(&word.to_ascii_lowercase().as_str()))
        .cloned()
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_owned();
    let copular_classification = if ["is", "are", "was", "were"].contains(&auxiliary.as_str()) {
        ["a type of ", "a kind of ", "type of ", "kind of "]
            .iter()
            .find(|prefix| object.to_ascii_lowercase().starts_with(**prefix))
    } else {
        None
    };
    let predicate = if let Some(prefix) = copular_classification {
        object = object[prefix.len()..].trim().to_owned();
        "is_a".to_owned()
    } else {
        lower[lexical_index].clone()
    };
    let mut arguments = Vec::new();
    if !subject.is_empty() {
        arguments.push(RoleArgument {
            role: SemanticRole::Agent,
            text: subject,
            case_marker: "subject".into(),
        });
    }
    if !object.is_empty() {
        arguments.push(RoleArgument {
            role: SemanticRole::Theme,
            text: object,
            case_marker: "object".into(),
        });
    }
    let modality = if ["may", "might", "could"].contains(&auxiliary.as_str()) {
        Modality::Possible
    } else if ["must", "should"].contains(&auxiliary.as_str()) {
        Modality::Necessary
    } else if ["will", "shall", "would"].contains(&auxiliary.as_str()) {
        Modality::Intentional
    } else {
        Modality::Asserted
    };
    let tense =
        if ["was", "were", "had", "did", "created", "used", "made"].contains(&auxiliary.as_str()) {
            "past"
        } else {
            "unspecified"
        };
    Some(SemanticFrame {
        sentence: sentence.to_owned(),
        predicate,
        arguments,
        polarity,
        modality,
        tense: tense.into(),
        conditional: lower
            .first()
            .is_some_and(|word| word == "if" || word == "unless"),
    })
}

fn build_bunsetsu(tokens: &[Morpheme], frame: usize, output: &mut Vec<Bunsetsu>) {
    let mut chunk: Vec<Morpheme> = Vec::new();
    for token in tokens {
        if token.pos == PartOfSpeech::Symbol {
            continue;
        }
        if token.pos == PartOfSpeech::TopicParticle
            || token.pos == PartOfSpeech::CaseParticle
            || token.pos == PartOfSpeech::ConjunctiveParticle
        {
            chunk.push(token.clone());
            let text = phrase_text(&chunk);
            if !text.is_empty() {
                let marker = token.surface.as_str();
                let role = match marker {
                    "は" => Some(SemanticRole::Topic),
                    "が" => Some(SemanticRole::Agent),
                    "を" => Some(SemanticRole::Theme),
                    "に" | "へ" => Some(SemanticRole::Goal),
                    "で" => Some(SemanticRole::Location),
                    "から" => Some(SemanticRole::Source),
                    _ => None,
                };
                output.push(Bunsetsu {
                    id: output.len(),
                    head: token.surface.clone(),
                    text,
                    role,
                    head_frame: Some(frame),
                });
            }
            chunk.clear();
        } else {
            chunk.push(token.clone());
        }
    }
    if !chunk.is_empty() {
        let text = phrase_text(&chunk);
        if !text.is_empty() {
            let head = chunk
                .last()
                .map(|token| token.surface.clone())
                .unwrap_or_default();
            output.push(Bunsetsu {
                id: output.len(),
                text,
                head,
                role: None,
                head_frame: Some(frame),
            });
        }
    }
}

fn detect_attachment_ambiguity(frames: &[SemanticFrame], output: &mut Vec<Ambiguity>) {
    for frame in frames {
        for argument in &frame.arguments {
            if argument.case_marker == "で" {
                output.push(Ambiguity {
                    kind: AmbiguityKind::CaseAttachment,
                    expression: argument.text.clone(),
                    alternatives: vec!["場所（Location）".into(), "手段（Instrument）".into()],
                    score_gap: 0.25,
                    explanation:
                        "格助詞「で」は場所と手段の両方を表し得るため、文脈だけで確定しない。"
                            .into(),
                });
            }
        }
        if frame.conditional {
            output.push(Ambiguity {
                kind: AmbiguityKind::Scope,
                expression: frame.sentence.clone(),
                alternatives: vec!["条件節全体への作用".into(), "述語直近への作用".into()],
                score_gap: 0.5,
                explanation: "条件表現の作用域は接続構造を追加確認する必要がある。".into(),
            });
        }
        if frame.sentence.contains("ながら") || frame.sentence.contains("つつ") {
            output.push(Ambiguity {
                kind: AmbiguityKind::PredicateAttachment,
                expression: frame.sentence.clone(),
                alternatives: vec!["主節述語への付加".into(), "従属節述語への付加".into()],
                score_gap: 0.4,
                explanation: "同時進行・付帯状況を表す接続が複数述語へ係る可能性を保持する。"
                    .into(),
            });
        }
        if ["または", "もしくは", "あるいは", " or "]
            .iter()
            .any(|marker| frame.sentence.contains(marker))
        {
            output.push(Ambiguity {
                kind: AmbiguityKind::Coordination,
                expression: frame.sentence.clone(),
                alternatives: vec!["選言（いずれか）".into(), "並列・併記".into()],
                score_gap: 0.35,
                explanation: "接続表現の意味が選言か単なる列挙か、文脈だけでは確定しない。".into(),
            });
        }
    }
}

fn detect_scope_ambiguity(input: &str, output: &mut Vec<Ambiguity>) {
    if input.contains("ない") && (input.contains("とは限らない") || input.contains("わけではない"))
    {
        output.push(Ambiguity {
            kind: AmbiguityKind::Scope,
            expression: "否定の作用域".into(),
            alternatives: vec!["命題全体の否定".into(), "限定・部分否定".into()],
            score_gap: 0.4,
            explanation: "部分否定表現の作用域を単純な否定フラグへ縮約しない。".into(),
        });
    }
}

fn is_pronoun(text: &str) -> bool {
    JAPANESE_PRONOUNS.contains(&text)
        || ENGLISH_PRONOUNS
            .iter()
            .any(|p| p.eq_ignore_ascii_case(text))
}

fn resolve_references(
    frames: &mut [SemanticFrame],
    history: &[String],
    recalled_memories: &[String],
    ambiguities: &mut Vec<Ambiguity>,
) -> Vec<ReferenceCandidate> {
    let mut candidates: BTreeMap<String, (f32, &'static str)> = BTreeMap::new();
    for (distance, turn) in history.iter().rev().take(MAX_HISTORY_TURNS).enumerate() {
        let (speaker, body) = turn.split_once(": ").unwrap_or(("", turn));
        let speaker_weight = match speaker {
            "user" => 1.2,
            "assistant" => 0.7,
            _ => 0.35,
        };
        let local_tokens = tokenize_sentence(body, 0);
        let local_frame = if contains_japanese(body) {
            parse_japanese_frame(body, &local_tokens)
        } else {
            parse_english_frame(body, &local_tokens)
        };
        if let Some(frame) = local_frame {
            for argument in frame.arguments {
                let role_weight = match argument.role {
                    SemanticRole::Topic => 5.0,
                    SemanticRole::Agent => 4.5,
                    SemanticRole::Theme => 2.5,
                    SemanticRole::Goal | SemanticRole::Location => 1.7,
                    _ => 1.2,
                };
                let value = argument.text.trim().to_owned();
                if value.len() < 2 || is_pronoun(&value) {
                    continue;
                }
                let score = role_weight + speaker_weight + (3.0 - distance as f32 * 0.22).max(0.0);
                let entry = candidates
                    .entry(value)
                    .or_insert((0.0, "conversation_context"));
                if score > entry.0 {
                    *entry = (score, "conversation_context");
                }
            }
        }
    }

    let mut memory_candidates: BTreeMap<String, f32> = BTreeMap::new();
    for (distance, memory) in recalled_memories.iter().take(MAX_CANDIDATES).enumerate() {
        let memory: String = memory.chars().take(MAX_INPUT_CHARS).collect();
        let local_tokens = tokenize_sentence(&memory, 0);
        let local_frame = if contains_japanese(&memory) {
            parse_japanese_frame(&memory, &local_tokens)
        } else {
            parse_english_frame(&memory, &local_tokens)
        };
        if let Some(frame) = local_frame {
            for argument in frame.arguments {
                let role_weight = match argument.role {
                    SemanticRole::Topic => 5.0,
                    SemanticRole::Agent => 4.5,
                    SemanticRole::Theme => 2.5,
                    SemanticRole::Goal | SemanticRole::Location => 1.7,
                    _ => 1.2,
                };
                let value = argument.text.trim().to_owned();
                if value.len() < 2 || is_pronoun(&value) {
                    continue;
                }
                // Memory has deliberately lower salience than a direct dialogue turn.
                let score = role_weight + 0.4 - distance as f32 * 0.05;
                let entry = memory_candidates.entry(value).or_insert(0.0);
                *entry = entry.max(score);
            }
        }
    }

    let mut ranked: Vec<(String, f32, &'static str)> = candidates
        .into_iter()
        .map(|(name, (score, source))| (name, score, source))
        .collect();
    let memory_only: Vec<(String, f32, &'static str)> = memory_candidates
        .into_iter()
        .filter(|(name, _)| !ranked.iter().any(|(candidate, _, _)| candidate == name))
        .map(|(name, score)| (name, score, "persistent_user_memory"))
        .collect();
    ranked.extend(memory_only);
    ranked.sort_by(|left, right| right.1.total_cmp(&left.1));
    ranked.truncate(MAX_CANDIDATES);
    let source_frames = frames.to_vec();
    let mut references = Vec::new();
    for (frame_index, frame) in frames.iter_mut().enumerate() {
        let mut local_candidates: BTreeMap<String, (f32, &'static str)> = ranked
            .iter()
            .map(|(name, score, source)| (name.clone(), (*score, *source)))
            .collect();
        for (distance, prior_frame) in source_frames.iter().take(frame_index).rev().enumerate() {
            for argument in &prior_frame.arguments {
                let value = argument.text.trim().to_owned();
                if value.len() < 2 || is_pronoun(&value) {
                    continue;
                }
                let role_weight = match argument.role {
                    SemanticRole::Topic => 5.0,
                    SemanticRole::Agent => 4.5,
                    SemanticRole::Theme => 2.5,
                    SemanticRole::Goal | SemanticRole::Location => 1.7,
                    _ => 1.2,
                };
                let score = role_weight + 2.2 - distance as f32 * 0.35;
                let entry = local_candidates
                    .entry(value)
                    .or_insert((0.0, "same_utterance"));
                if score > entry.0 {
                    *entry = (score, "same_utterance");
                }
            }
        }
        let mut local_ranked: Vec<(String, f32, &'static str)> = local_candidates
            .into_iter()
            .map(|(name, (score, source))| (name, score, source))
            .collect();
        local_ranked.sort_by(|left, right| right.1.total_cmp(&left.1));
        local_ranked.truncate(MAX_CANDIDATES);
        for argument in frame.arguments.iter_mut() {
            if !is_pronoun(argument.text.trim()) {
                continue;
            }
            let expression = argument.text.clone();
            let best = local_ranked.first().cloned();
            let second = local_ranked.get(1).cloned();
            let gap = best.as_ref().map(|item| item.1).unwrap_or(0.0)
                - second.as_ref().map(|item| item.1).unwrap_or(0.0);
            let accepted = best.as_ref().is_some_and(|item| item.1 >= 4.0)
                && (second.is_none() || gap >= 0.85);
            if accepted {
                let (antecedent, score, source) = best.unwrap();
                argument.text = antecedent.clone();
                references.push(ReferenceCandidate {
                    expression,
                    antecedent,
                    score,
                    source: source.into(),
                    resolved: true,
                });
            } else {
                let alternatives: Vec<String> = local_ranked
                    .iter()
                    .take(3)
                    .map(|(name, _, _)| name.clone())
                    .collect();
                ambiguities.push(Ambiguity {
                    kind: AmbiguityKind::Coreference,
                    expression: expression.clone(),
                    alternatives,
                    score_gap: gap,
                    explanation: "先行詞候補の優位性が不足しているため、照応先を確定しない。"
                        .into(),
                });
                references.push(ReferenceCandidate {
                    expression,
                    antecedent: String::new(),
                    score: best.map(|item| item.1).unwrap_or(0.0),
                    source: "unresolved_ambiguity".into(),
                    resolved: false,
                });
            }
        }
    }
    references
}

/// Converts LINGUA's richer parse into the stable native-cognition contract.
/// Legacy extraction remains available for inputs outside LINGUA's bounded grammar.
pub(crate) fn enrich_native(
    parsed: &mut crate::native_cognition::ParsedUtterance,
    input: &str,
    history: &[String],
    recalled_memories: &[String],
) {
    use crate::native_cognition::{
        Clause, DependencyArc, DependencyRole, Language as NativeLanguage, ReferenceResolution,
        Token, TokenKind,
    };
    let analysis = analyze_with_memory(input, history, recalled_memories);
    if analysis.morphemes.is_empty() {
        return;
    }
    let projected: Vec<Clause> = analysis
        .frames
        .iter()
        .filter_map(|frame| {
            let subject = frame
                .arguments
                .iter()
                .find(|arg| matches!(arg.role, SemanticRole::Topic | SemanticRole::Agent))
                .map(|arg| arg.text.clone());
            let object = frame
                .arguments
                .iter()
                .find(|arg| {
                    matches!(
                        arg.role,
                        SemanticRole::Theme | SemanticRole::Attribute | SemanticRole::Goal
                    )
                })
                .map(|arg| arg.text.clone());
            if frame.predicate.is_empty() && subject.is_none() && object.is_none() {
                return None;
            }
            Some(Clause {
                text: frame.sentence.clone(),
                subject,
                predicate: if frame.predicate.is_empty() {
                    None
                } else {
                    Some(frame.predicate.clone())
                },
                object,
                negated: frame.polarity == Polarity::Negative,
                conditional: frame.conditional,
            })
        })
        .collect();
    if !projected.is_empty() {
        parsed.clauses = projected;
        parsed.tokens = analysis
            .morphemes
            .iter()
            .map(|morpheme| Token {
                surface: morpheme.surface.clone(),
                normalized: morpheme.lemma.clone(),
                index: morpheme.index,
                kind: match morpheme.pos {
                    PartOfSpeech::Number => TokenKind::Number,
                    PartOfSpeech::Symbol => TokenKind::Punctuation,
                    _ => TokenKind::Word,
                },
            })
            .collect();
        parsed.references = analysis
            .references
            .iter()
            .filter(|reference| reference.resolved)
            .map(|reference| ReferenceResolution {
                expression: reference.expression.clone(),
                antecedent: reference.antecedent.clone(),
                source: reference.source.clone(),
            })
            .collect();
        parsed.dependencies = Vec::new();
        for reference in analysis
            .references
            .iter()
            .filter(|reference| reference.resolved)
        {
            parsed.dependencies.push(DependencyArc {
                head: reference.antecedent.clone(),
                dependent: reference.expression.clone(),
                role: DependencyRole::Coreference,
            });
        }
        for frame in &analysis.frames {
            let head = if frame.predicate.is_empty() {
                "clause"
            } else {
                &frame.predicate
            };
            for argument in &frame.arguments {
                let role = match argument.role {
                    SemanticRole::Topic | SemanticRole::Agent => DependencyRole::Subject,
                    SemanticRole::Theme
                    | SemanticRole::Attribute
                    | SemanticRole::Goal
                    | SemanticRole::Source
                    | SemanticRole::Location
                    | SemanticRole::Instrument
                    | SemanticRole::Other => DependencyRole::Object,
                };
                parsed.dependencies.push(DependencyArc {
                    head: head.to_owned(),
                    dependent: argument.text.clone(),
                    role,
                });
            }
            if frame.polarity == Polarity::Negative {
                parsed.dependencies.push(DependencyArc {
                    head: head.to_owned(),
                    dependent: "NEG".into(),
                    role: DependencyRole::Negation,
                });
            }
            if frame.conditional {
                parsed.dependencies.push(DependencyArc {
                    head: head.to_owned(),
                    dependent: "CONDITION".into(),
                    role: DependencyRole::Condition,
                });
            }
        }
    }
    parsed.language = match analysis.language {
        Language::Japanese => NativeLanguage::Japanese,
        Language::English => NativeLanguage::English,
        Language::Mixed => NativeLanguage::Mixed,
        Language::Unknown => NativeLanguage::Unknown,
    };
    parsed.linguistic_morpheme_count = analysis.morphemes.len();
    parsed.linguistic_bunsetsu_count = analysis.bunsetsu.len();
    parsed.linguistic_frame_count = analysis.frames.len();
    parsed.linguistic_ambiguity_count = analysis.ambiguities.len();
    parsed.linguistic_confidence = analysis.confidence;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn japanese_first_segmenter_keeps_particles_as_morphemes() {
        let result = analyze("マスターは設計書をAOIに渡した。", &[]);
        let forms: Vec<&str> = result
            .morphemes
            .iter()
            .map(|m| m.surface.as_str())
            .collect();
        assert!(forms.contains(&"は"));
        assert!(forms.contains(&"を"));
        assert!(forms.contains(&"に"));
        assert_eq!(result.language, Language::Mixed);
    }

    #[test]
    fn japanese_case_roles_and_semantic_frame_are_built() {
        let result = analyze("開発者は設計書をAOIに渡した。", &[]);
        let frame = result.frames.first().expect("frame");
        assert_eq!(frame.predicate, "渡した");
        assert!(frame
            .arguments
            .iter()
            .any(|arg| arg.role == SemanticRole::Topic && arg.text == "開発者"));
        assert!(frame
            .arguments
            .iter()
            .any(|arg| arg.role == SemanticRole::Theme && arg.text == "設計書"));
        assert!(frame
            .arguments
            .iter()
            .any(|arg| arg.role == SemanticRole::Goal && arg.text == "AOI"));
    }

    #[test]
    fn japanese_negation_modality_and_condition_are_not_flattened() {
        let negative = analyze("AOIは外部APIを使わない。", &[]);
        assert_eq!(negative.frames[0].polarity, Polarity::Negative);
        let modal = analyze("この方式は必要がある。", &[]);
        assert_eq!(modal.frames[0].modality, Modality::Necessary);
        let conditional = analyze("雨が降れば地面が濡れる。", &[]);
        assert!(conditional.frames[0].conditional);
        assert_eq!(conditional.frames[0].modality, Modality::Conditional);
    }

    #[test]
    fn japanese_double_negative_is_distinguished_from_simple_negation() {
        let result = analyze("その方法が使えなくはない。", &[]);
        assert_eq!(result.frames[0].polarity, Polarity::DoubleNegative);
    }


    #[test]
    fn recalled_memory_resolves_reference_below_dialogue_salience() {
        let memories = vec!["AOIは独自の認知システムです。".to_owned()];
        let result = analyze_with_memory("それは学習します。", &[], &memories);
        assert!(result.references.iter().any(|reference| {
            reference.resolved
                && reference.antecedent == "AOI"
                && reference.source == "persistent_user_memory"
        }));

        let history = vec!["user: PATHOSは情動制御機構です。".to_owned()];
        let with_dialogue =
            analyze_with_memory("それは重要です。", &history, &memories);
        assert!(with_dialogue.references.iter().any(|reference| {
            reference.resolved
                && reference.antecedent == "PATHOS"
                && reference.source == "conversation_context"
        }));
    }

    #[test]
    fn long_distance_reference_uses_discourse_salience_and_user_role() {
        let mut history = vec!["user: はい。".to_owned(); 14];
        history[0] = "user: AOIは自律知能です。".into();
        let result = analyze("それは学習します。", &history);
        assert!(result
            .references
            .iter()
            .any(|reference| reference.resolved && reference.antecedent == "AOI"));
    }

    #[test]
    fn competing_antecedents_are_preserved_as_ambiguity() {
        let history = vec![
            "user: PATHOSは情動エンジンです。".to_owned(),
            "user: PECPは統制プロトコルです。".to_owned(),
        ];
        let result = analyze("それは重要です。", &history);
        assert!(result
            .ambiguities
            .iter()
            .any(|item| item.kind == AmbiguityKind::Coreference));
        assert!(result
            .references
            .iter()
            .any(|reference| !reference.resolved));
    }

    #[test]
    fn english_svo_negation_and_modality_are_extracted() {
        let result = analyze("The local engine does not use an external API.", &[]);
        let frame = result.frames.first().expect("frame");
        assert_eq!(frame.predicate, "use");
        assert_eq!(frame.polarity, Polarity::Negative);
        assert!(frame
            .arguments
            .iter()
            .any(|arg| arg.role == SemanticRole::Agent && arg.text == "The local engine"));
    }

    #[test]
    fn ambiguous_japanese_de_particle_is_not_hidden() {
        let result = analyze("研究者は実験室で装置を使う。", &[]);
        let case_ambiguity = result
            .ambiguities
            .iter()
            .find(|item| item.kind == AmbiguityKind::CaseAttachment)
            .expect("で particle ambiguity");
        assert!(case_ambiguity.alternatives.len() >= 2);
    }

    #[test]
    fn japanese_affixes_and_adverbs_receive_distinct_grammatical_tags() {
        let result = analyze("AOIの再構成の重要性を非常に高める。", &[]);
        assert!(result
            .morphemes
            .iter()
            .any(|item| item.pos == PartOfSpeech::ProperNoun));
        assert!(result
            .morphemes
            .iter()
            .any(|item| item.pos == PartOfSpeech::Prefix));
        assert!(result
            .morphemes
            .iter()
            .any(|item| item.pos == PartOfSpeech::Suffix));
        assert!(result
            .morphemes
            .iter()
            .any(|item| item.pos == PartOfSpeech::Adverb));
    }

    #[test]
    fn japanese_uncertainty_modality_and_ambiguous_connectives_are_retained() {
        let uncertain = analyze("その方法が正しいとは言い切れない。", &[]);
        assert_eq!(uncertain.frames[0].polarity, Polarity::Uncertain);
        let unknown = analyze("実行するかどうか不明です。", &[]);
        assert_eq!(unknown.frames[0].modality, Modality::Unknown);
        let attachment = analyze("考えながら実装する。", &[]);
        assert!(attachment
            .ambiguities
            .iter()
            .any(|item| item.kind == AmbiguityKind::PredicateAttachment));
        let coordination = analyze("AまたはBを選択する。", &[]);
        assert!(coordination
            .ambiguities
            .iter()
            .any(|item| item.kind == AmbiguityKind::Coordination));
    }

    #[test]
    fn japanese_tool_de_phrase_is_classified_as_instrument() {
        let result = analyze("開発者はツールで設計する。", &[]);
        assert!(result.frames[0]
            .arguments
            .iter()
            .any(|arg| arg.role == SemanticRole::Instrument));
    }

    #[test]
    fn english_taxonomic_copula_normalizes_to_is_a() {
        let result = analyze("A neural parser is a type of language component.", &[]);
        assert_eq!(result.frames[0].predicate, "is_a");
        assert_eq!(result.frames[0].arguments[1].text, "language component");
    }

    #[test]
    fn tokenizer_has_hard_limits_and_preserves_unknown_terms() {
        let input = "未知語彙を分割して保持する。".repeat(3_000);
        let result = analyze(&input, &[]);
        assert!(result.morphemes.len() <= MAX_MORPHEMES);
        let reconstructed = result
            .morphemes
            .iter()
            .map(|morpheme| morpheme.surface.as_str())
            .collect::<String>();
        assert!(reconstructed.contains("未知語彙"));
    }

    #[test]
    fn native_projection_exposes_lingua_metrics() {
        let mut parsed = crate::native_cognition::parse("AOIは外部APIを使わない。");
        enrich_native(&mut parsed, "AOIは外部APIを使わない。", &[], &[]);
        assert!(parsed.linguistic_morpheme_count > 0);
        assert!(parsed.linguistic_frame_count > 0);
        assert_eq!(parsed.clauses[0].subject.as_deref(), Some("AOI"));
    }
}
