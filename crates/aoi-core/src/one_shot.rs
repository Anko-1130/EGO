//! One-shot semantic encoding for durable, single-exposure learning.
//!
//! A single utterance is encoded immediately into bounded semantic anchors and
//! typed relations. The PECP journal stores this structured projection; the
//! encoder never claims that one parse proves a proposition true. Repetition
//! changes evidence support, not the meaning of the original observation.
use std::collections::BTreeSet;

use crate::eab::{ConceptEvidence, RelationEvidence};
use crate::lingua::{
    AmbiguityKind, LinguaAnalysis, Modality, PartOfSpeech, Polarity, RoleArgument, SemanticFrame,
    SemanticRole,
};

const MAX_FRAMES_PER_OBSERVATION: usize = 3;
const MAX_ARGUMENTS_PER_FRAME: usize = 3;
const MAX_CONCEPTS_PER_OBSERVATION: usize = 15;
const MAX_RELATIONS_PER_OBSERVATION: usize = 13;
const MAX_AMBIGUITIES_PER_OBSERVATION: usize = 6;
const MAX_CONTEXT_LINKS_PER_OBSERVATION: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OneShotEncodingMode {
    SemanticFrames,
    LexicalFallback,
    NoUsableSignal,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OneShotLearningReport {
    pub mode: OneShotEncodingMode,
    pub input_frames: usize,
    pub retained_frames: usize,
    pub deferred_frames: usize,
    pub concepts_encoded: usize,
    pub relations_encoded: usize,
    pub context_links_encoded: usize,
    pub unresolved_references_retained: usize,
    pub ambiguities_retained: usize,
    pub single_exposure_retained: bool,
    /// True means that the encoding remains a candidate, not independently
    /// verified knowledge. A single statement never receives trusted status.
    pub independent_verification_required: bool,
    pub evidence_confidence: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OneShotEncoding {
    pub concepts: Vec<ConceptEvidence>,
    pub relations: Vec<RelationEvidence>,
    pub report: OneShotLearningReport,
}

/// Convert one LINGUA result into a compact, provenance-friendly learning
/// record. The returned concepts/relations are committed by AoiRuntime through
/// PECP's existing append-only transaction and reconstructed by EAB on restart.
pub fn encode(analysis: &LinguaAnalysis, confidence: f32) -> OneShotEncoding {
    let confidence = if confidence.is_finite() {
        confidence.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut concepts = Vec::with_capacity(MAX_CONCEPTS_PER_OBSERVATION);
    let mut concept_names = BTreeSet::new();
    let mut frame_edges: Vec<(String, String, String, f32)> = Vec::new();
    let mut frame_ids = Vec::new();
    let mut context_edges: Vec<(String, String, String, f32)> = Vec::new();
    let mut semantic_frames = 0usize;
    let mut taxonomy_claims: Vec<(String, String, String, f32)> = Vec::new();

    for frame in analysis.frames.iter().take(MAX_FRAMES_PER_OBSERVATION) {
        let Some(predicate) = clean_label(&frame.predicate) else {
            continue;
        };
        let frame_id = frame_anchor(frame);
        let frame_confidence = frame_confidence(frame, confidence);
        frame_ids.push(frame_id.clone());

        if !push_concept(
            &mut concepts,
            &mut concept_names,
            frame_id.clone(),
            frame_confidence,
        ) {
            continue;
        }
        push_concept(
            &mut concepts,
            &mut concept_names,
            predicate.clone(),
            frame_confidence,
        );

        let mut arguments: Vec<&RoleArgument> = frame.arguments.iter().collect();
        arguments.sort_by(|left, right| {
            role_priority(left.role)
                .cmp(&role_priority(right.role))
                .then_with(|| left.text.cmp(&right.text))
        });
        arguments.dedup_by(|left, right| {
            left.role == right.role && left.text.eq_ignore_ascii_case(&right.text)
        });

        let selected: Vec<&RoleArgument> = arguments
            .into_iter()
            .filter(|argument| clean_label(&argument.text).is_some())
            .take(MAX_ARGUMENTS_PER_FRAME)
            .collect();

        let mut encoded_arguments = Vec::new();
        for argument in &selected {
            let Some(name) = clean_label(&argument.text) else {
                continue;
            };
            if push_concept(
                &mut concepts,
                &mut concept_names,
                name.clone(),
                frame_confidence * 0.95,
            ) || concept_names.contains(&name)
            {
                encoded_arguments.push((argument.role, name));
            }
        }

        frame_edges.push((frame_id.clone(), predicate, "pr".into(), frame_confidence));
        for (role, name) in encoded_arguments {
            frame_edges.push((
                name,
                frame_id.clone(),
                role_relation(role).into(),
                frame_confidence,
            ));
        }

        if frame.predicate.eq_ignore_ascii_case("is_a") {
            if let Some((subject, class)) = taxonomy_endpoints(frame) {
                let relation = match frame.polarity {
                    Polarity::Positive
                        if frame.modality == Modality::Asserted && !frame.conditional =>
                    {
                        "is_a"
                    }
                    Polarity::Negative
                        if frame.modality == Modality::Asserted && !frame.conditional =>
                    {
                        "not_is_a"
                    }
                    _ => "possible_is_a",
                };
                if push_concept(
                    &mut concepts,
                    &mut concept_names,
                    subject.clone(),
                    frame_confidence,
                ) && push_concept(
                    &mut concepts,
                    &mut concept_names,
                    class.clone(),
                    frame_confidence,
                ) {
                    taxonomy_claims.push((
                        subject,
                        class,
                        relation.into(),
                        frame_confidence
                            * if relation == "possible_is_a" {
                                0.55
                            } else {
                                1.0
                            },
                    ));
                }
            }
        }
        semantic_frames += 1;
    }

    // Preserve resolved discourse links as evidence, while retaining unresolved
    // coreference alternatives as low-confidence candidates instead of guesses.
    let mut unresolved_references_retained = 0usize;
    for reference in &analysis.references {
        if !reference.resolved {
            unresolved_references_retained += 1;
            continue;
        }
        let (Some(expression), Some(antecedent)) = (
            clean_label(&reference.expression),
            clean_label(&reference.antecedent),
        ) else {
            continue;
        };
        if expression == antecedent {
            continue;
        }
        if context_edges.len() < MAX_CONTEXT_LINKS_PER_OBSERVATION
            && push_concept(
                &mut concepts,
                &mut concept_names,
                expression.clone(),
                confidence * 0.55,
            )
            && push_concept(
                &mut concepts,
                &mut concept_names,
                antecedent.clone(),
                confidence * 0.7,
            )
        {
            context_edges.push((
                expression,
                antecedent,
                "corefers_to".into(),
                confidence * 0.65,
            ));
        }
    }

    let mut ambiguity_items: Vec<_> = analysis.ambiguities.iter().collect();
    ambiguity_items.sort_by_key(|item| match item.kind {
        AmbiguityKind::Coreference => 0,
        AmbiguityKind::CaseAttachment => 1,
        AmbiguityKind::Scope => 2,
        AmbiguityKind::PredicateAttachment => 3,
        AmbiguityKind::Coordination => 4,
    });
    let mut ambiguities_retained = 0usize;
    for ambiguity in ambiguity_items
        .into_iter()
        .take(MAX_AMBIGUITIES_PER_OBSERVATION)
    {
        if context_edges.len() >= MAX_CONTEXT_LINKS_PER_OBSERVATION {
            break;
        }
        let expression = ambiguity_label(&ambiguity.expression);
        if !push_concept(
            &mut concepts,
            &mut concept_names,
            expression.clone(),
            confidence * 0.3,
        ) && !concept_names.contains(&expression)
        {
            continue;
        }

        let (relation, confidence_scale) = match ambiguity.kind {
            AmbiguityKind::Coreference => ("possible_refers_to", 0.25),
            AmbiguityKind::CaseAttachment => ("possible_role", 0.22),
            AmbiguityKind::Scope => ("possible_scope", 0.2),
            AmbiguityKind::PredicateAttachment => ("possible_attachment", 0.2),
            AmbiguityKind::Coordination => ("possible_coordination", 0.2),
        };
        let mut retained_any = false;
        for alternative in ambiguity.alternatives.iter().take(2) {
            let Some(candidate) = clean_label(alternative) else {
                continue;
            };
            if candidate == expression
                || (!push_concept(
                    &mut concepts,
                    &mut concept_names,
                    candidate.clone(),
                    confidence * confidence_scale,
                ) && !concept_names.contains(&candidate))
            {
                continue;
            }
            if context_edges.len() >= MAX_CONTEXT_LINKS_PER_OBSERVATION {
                break;
            }
            context_edges.push((
                expression.clone(),
                candidate,
                relation.into(),
                confidence * confidence_scale,
            ));
            retained_any = true;
        }
        if retained_any {
            ambiguities_retained += 1;
        }
    }

    for pair in frame_ids.windows(2) {
        if context_edges.len() >= MAX_CONTEXT_LINKS_PER_OBSERVATION {
            break;
        }
        if pair[0] == pair[1] {
            continue;
        }
        context_edges.push((
            pair[0].clone(),
            pair[1].clone(),
            "next_clause".into(),
            confidence * 0.5,
        ));
    }

    // Keep useful lexical material even when parsing produced no complete
    // frame. It is still a remembered observation, but it is not a proposition.
    if concepts.len() < MAX_CONCEPTS_PER_OBSERVATION {
        for morpheme in &analysis.morphemes {
            if !matches!(
                morpheme.pos,
                PartOfSpeech::Noun
                    | PartOfSpeech::ProperNoun
                    | PartOfSpeech::Verb
                    | PartOfSpeech::Adjective
            ) {
                continue;
            }
            let Some(name) = clean_label(&morpheme.lemma) else {
                continue;
            };
            if concept_names.contains(&name) {
                continue;
            }
            let lexical_weight = if semantic_frames == 0 { 0.65 } else { 0.35 };
            push_concept(
                &mut concepts,
                &mut concept_names,
                name,
                confidence * lexical_weight,
            );
            if concepts.len() >= MAX_CONCEPTS_PER_OBSERVATION {
                break;
            }
        }
    }

    let mut relations = Vec::with_capacity(MAX_RELATIONS_PER_OBSERVATION);
    let mut seen_relations = BTreeSet::new();
    let mut add_relation = |from: String, to: String, relation: String, weight: f32| -> bool {
        if relations.len() >= MAX_RELATIONS_PER_OBSERVATION
            || 17usize
                .saturating_add(from.len())
                .saturating_add(relation.len())
                .saturating_add(to.len())
                > 64
            || !concept_names.contains(&from)
            || !concept_names.contains(&to)
            || !seen_relations.insert((from.clone(), relation.clone(), to.clone()))
        {
            return false;
        }
        relations.push(RelationEvidence {
            from,
            relation,
            to,
            confidence: weight.clamp(0.0, 1.0),
        });
        true
    };

    for (frame, predicate, relation, weight) in frame_edges {
        add_relation(frame, predicate, relation, weight);
    }
    for (subject, class, relation, weight) in taxonomy_claims {
        add_relation(subject, class, relation, weight);
    }
    let mut context_links_encoded = 0usize;
    for (from, to, relation, weight) in context_edges {
        if add_relation(from, to, relation, weight) {
            context_links_encoded += 1;
        }
    }

    let mode = if semantic_frames > 0 {
        OneShotEncodingMode::SemanticFrames
    } else if !concepts.is_empty() {
        OneShotEncodingMode::LexicalFallback
    } else {
        OneShotEncodingMode::NoUsableSignal
    };
    let deferred_frames = analysis.frames.len().saturating_sub(semantic_frames);

    OneShotEncoding {
        report: OneShotLearningReport {
            mode,
            input_frames: analysis.frames.len(),
            retained_frames: semantic_frames,
            deferred_frames,
            concepts_encoded: concepts.len(),
            relations_encoded: relations.len(),
            context_links_encoded,
            unresolved_references_retained,
            ambiguities_retained,
            single_exposure_retained: !concepts.is_empty() || !relations.is_empty(),
            independent_verification_required: true,
            evidence_confidence: confidence,
        },
        concepts,
        relations,
    }
}

fn push_concept(
    concepts: &mut Vec<ConceptEvidence>,
    names: &mut BTreeSet<String>,
    name: String,
    confidence: f32,
) -> bool {
    if name.is_empty()
        || name.len() > 48
        || name.chars().any(char::is_control)
        || name
            .chars()
            .any(|character| matches!(character, '>' | '|' | '@'))
        || !confidence.is_finite()
    {
        return false;
    }
    if names.contains(&name) {
        if let Some(existing) = concepts.iter_mut().find(|item| item.name == name) {
            existing.confidence = existing.confidence.max(confidence.clamp(0.0, 1.0));
        }
        return true;
    }
    if concepts.len() >= MAX_CONCEPTS_PER_OBSERVATION {
        return false;
    }
    names.insert(name.clone());
    concepts.push(ConceptEvidence {
        name,
        confidence: confidence.clamp(0.0, 1.0),
    });
    true
}

fn ambiguity_label(value: &str) -> String {
    if let Some(label) = clean_label(value) {
        return label;
    }
    // The original expression remains in LINGUA's analysis. The graph uses a
    // compact, safe anchor when the expression exceeds the journal label limit.
    format!("ambiguity_{:08x}", fnv1a64(value.as_bytes()) as u32)
}

fn clean_label(value: &str) -> Option<String> {
    let value = value.trim().to_lowercase();
    if value.is_empty()
        || value.len() > 48
        || value.chars().any(char::is_control)
        || value
            .chars()
            .any(|character| matches!(character, '>' | '|' | '@'))
    {
        None
    } else {
        Some(value)
    }
}

fn role_priority(role: SemanticRole) -> u8 {
    match role {
        SemanticRole::Agent | SemanticRole::Topic => 0,
        SemanticRole::Theme | SemanticRole::Attribute => 1,
        SemanticRole::Goal | SemanticRole::Source => 2,
        SemanticRole::Location | SemanticRole::Instrument => 3,
        SemanticRole::Other => 4,
    }
}

fn role_relation(role: SemanticRole) -> &'static str {
    match role {
        SemanticRole::Topic => "tp",
        SemanticRole::Agent => "ag",
        SemanticRole::Theme => "th",
        SemanticRole::Goal => "go",
        SemanticRole::Source => "sr",
        SemanticRole::Location => "lc",
        SemanticRole::Instrument => "in",
        SemanticRole::Attribute => "at",
        SemanticRole::Other => "ot",
    }
}

fn taxonomy_endpoints(frame: &SemanticFrame) -> Option<(String, String)> {
    let subject = frame
        .arguments
        .iter()
        .find(|item| matches!(item.role, SemanticRole::Agent | SemanticRole::Topic))?;
    let class = frame
        .arguments
        .iter()
        .find(|item| matches!(item.role, SemanticRole::Theme | SemanticRole::Attribute))?;
    Some((clean_label(&subject.text)?, clean_label(&class.text)?))
}

fn frame_confidence(frame: &SemanticFrame, base: f32) -> f32 {
    let polarity_factor = match frame.polarity {
        Polarity::Positive => 1.0,
        Polarity::Negative => 0.95,
        Polarity::DoubleNegative => 0.65,
        Polarity::Uncertain => 0.45,
    };
    let modality_factor = match frame.modality {
        Modality::Asserted => 1.0,
        Modality::Necessary | Modality::Obligatory => 0.9,
        Modality::Possible | Modality::Desiderative | Modality::Intentional => 0.75,
        Modality::Conditional => 0.65,
        Modality::Unknown => 0.5,
    };
    (base * polarity_factor * modality_factor * if frame.conditional { 0.75 } else { 1.0 })
        .clamp(0.0, 1.0)
}

fn frame_anchor(frame: &SemanticFrame) -> String {
    let mut signature = frame.predicate.to_lowercase();
    signature.push_str("|tense:");
    signature.push_str(&frame.tense.to_lowercase());
    let mut args: Vec<_> = frame
        .arguments
        .iter()
        .map(|argument| {
            (
                role_priority(argument.role),
                role_code(argument.role),
                argument.text.trim().to_lowercase(),
            )
        })
        .collect();
    args.sort();
    for (_, role, value) in args {
        signature.push('|');
        signature.push_str(role);
        signature.push(':');
        signature.push_str(&value);
    }
    let hash = fnv1a64(signature.as_bytes());
    let polarity = match frame.polarity {
        Polarity::Positive => 'p',
        Polarity::Negative => 'n',
        Polarity::DoubleNegative => 'd',
        Polarity::Uncertain => 'u',
    };
    let modality = match frame.modality {
        Modality::Asserted => 'a',
        Modality::Possible => 'p',
        Modality::Necessary => 'n',
        Modality::Obligatory => 'o',
        Modality::Desiderative => 'd',
        Modality::Intentional => 'i',
        Modality::Conditional => 'c',
        Modality::Unknown => 'u',
    };
    let conditional = if frame.conditional { 'c' } else { 'n' };
    format!(
        "f{:012x}{polarity}{modality}{conditional}",
        hash & 0x0000_ffff_ffff_ffff
    )
}

fn role_code(role: SemanticRole) -> &'static str {
    match role {
        SemanticRole::Topic => "topic",
        SemanticRole::Agent => "agent",
        SemanticRole::Theme => "theme",
        SemanticRole::Goal => "goal",
        SemanticRole::Source => "source",
        SemanticRole::Location => "location",
        SemanticRole::Instrument => "instrument",
        SemanticRole::Attribute => "attribute",
        SemanticRole::Other => "other",
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lingua::{analyze, Language};

    #[test]
    fn one_exposure_encodes_a_taxonomic_fact_without_promoting_it_to_truth() {
        let analysis = analyze("A neural parser is a type of language component.", &[]);
        let encoded = encode(&analysis, 0.92);

        assert_eq!(encoded.report.mode, OneShotEncodingMode::SemanticFrames);
        assert_eq!(encoded.report.retained_frames, 1);
        assert!(encoded.report.single_exposure_retained);
        assert!(encoded.report.independent_verification_required);
        assert!(encoded.relations.iter().any(|item| item.relation == "is_a"
            && item.from == "neural parser"
            && item.to == "language component"));
    }

    #[test]
    fn negative_taxonomy_is_preserved_as_negative_evidence() {
        let analysis = analyze("A parser is not a type of language component.", &[]);
        assert_eq!(analysis.frames[0].polarity, Polarity::Negative);
        let encoded = encode(&analysis, 0.9);
        assert!(encoded
            .relations
            .iter()
            .any(|item| item.relation == "not_is_a"));
        assert!(!encoded.relations.iter().any(|item| item.relation == "is_a"));
    }

    #[test]
    fn single_exposure_anchor_is_deterministic_and_keeps_polarity_distinct() {
        let positive = analyze("A neural parser is a type of language component.", &[]);
        let mut negative = positive.clone();
        negative.frames[0].polarity = Polarity::Negative;

        let first = encode(&positive, 0.8);
        let second = encode(&positive, 0.8);
        let third = encode(&negative, 0.8);

        let first_anchor = first
            .concepts
            .iter()
            .find(|item| item.name.starts_with('f'))
            .unwrap();
        let second_anchor = second
            .concepts
            .iter()
            .find(|item| item.name.starts_with('f'))
            .unwrap();
        let third_anchor = third
            .concepts
            .iter()
            .find(|item| item.name.starts_with('f'))
            .unwrap();
        assert_eq!(first_anchor.name, second_anchor.name);
        assert_ne!(first_anchor.name, third_anchor.name);
        assert!(!first_anchor.name.contains("neural"));
    }

    #[test]
    fn lexical_fallback_still_remembers_unknown_content_once() {
        let analysis = LinguaAnalysis {
            language: Language::Unknown,
            morphemes: vec![crate::lingua::Morpheme {
                surface: "novelterm".into(),
                lemma: "novelterm".into(),
                pos: PartOfSpeech::Noun,
                sentence: 0,
                index: 0,
            }],
            bunsetsu: Vec::new(),
            frames: Vec::new(),
            references: Vec::new(),
            ambiguities: Vec::new(),
            confidence: 0.4,
        };
        let encoded = encode(&analysis, 0.4);
        assert_eq!(encoded.report.mode, OneShotEncodingMode::LexicalFallback);
        assert_eq!(encoded.concepts[0].name, "novelterm");
        assert!(encoded.report.independent_verification_required);
    }

    #[test]
    fn one_exposure_retains_multiple_semantic_frames_within_the_journal_budget() {
        let analysis = analyze(
            "A parser is a type of language component. A parser learns grammar. A parser creates syntax trees.",
            &[],
        );
        let encoded = encode(&analysis, 0.9);

        assert_eq!(encoded.report.retained_frames, 3);
        assert!(encoded.report.single_exposure_retained);
        assert!(encoded.concepts.len() <= MAX_CONCEPTS_PER_OBSERVATION);
        assert!(encoded.relations.len() <= MAX_RELATIONS_PER_OBSERVATION);
        assert!(encoded.concepts.len() + encoded.relations.len() <= 29);
    }

    #[test]
    fn resolved_coreference_is_retained_as_a_provenance_link() {
        let history = vec!["user: AOI is a system.".to_owned()];
        let analysis = analyze("It learns grammar.", &history);
        assert!(analysis.references.iter().any(|reference| {
            reference.resolved && reference.expression.eq_ignore_ascii_case("It")
        }));

        let encoded = encode(&analysis, 0.9);
        assert!(encoded.relations.iter().any(|relation| {
            relation.relation == "corefers_to" && relation.from == "it" && relation.to == "aoi"
        }));
        assert!(encoded.report.context_links_encoded > 0);
    }

    #[test]
    fn one_exposure_retains_non_coreference_ambiguity_candidates() {
        let analysis = analyze("研究者は実験室で装置を使う。", &[]);
        assert!(analysis
            .ambiguities
            .iter()
            .any(|item| item.kind == AmbiguityKind::CaseAttachment));

        let encoded = encode(&analysis, 0.9);
        assert!(encoded.report.ambiguities_retained > 0);
        assert!(encoded.relations.iter().any(|relation| {
            relation.relation == "possible_role"
                && relation.from.contains("実験室")
        }));
        assert!(encoded.concepts.len() <= MAX_CONCEPTS_PER_OBSERVATION);
        assert!(encoded.relations.len() <= MAX_RELATIONS_PER_OBSERVATION);
    }

    #[test]
    fn ambiguity_links_are_bounded_and_do_not_exceed_peCP_semantic_budget() {
        let analysis = analyze(
            "研究者は実験室で装置を使う。考えながら実装する。AまたはBを選択する。",
            &[],
        );
        let encoded = encode(&analysis, 0.9);
        assert!(encoded.report.ambiguities_retained <= MAX_AMBIGUITIES_PER_OBSERVATION);
        assert!(encoded.report.context_links_encoded <= MAX_CONTEXT_LINKS_PER_OBSERVATION);
        assert!(encoded.concepts.len() + encoded.relations.len() <= 28);
    }

    #[test]
    fn confidence_is_sanitized_and_observation_limits_are_enforced() {
        let analysis = analyze("A neural parser is a type of language component.", &[]);
        let encoded = encode(&analysis, f32::NAN);
        assert_eq!(encoded.report.evidence_confidence, 0.0);
        assert!(encoded.concepts.len() <= MAX_CONCEPTS_PER_OBSERVATION);
        assert!(encoded.relations.len() <= MAX_RELATIONS_PER_OBSERVATION);
    }
}
