//! Bounded first-order Horn inference and evidence-aware theory construction.
//!
//! Derivations are logical consequences of supplied premises and explicit rules;
//! they are not external fact verification. Every result retains premise
//! provenance, has a depth/budget bound, and remains unverified knowledge.
use std::collections::{BTreeMap, BTreeSet};

use crate::eab::{ConceptRecord, RelationRecord};

pub const MAX_RULE_PREMISES: usize = 8;
pub const MAX_PREDICATE_ARITY: usize = 8;
pub const MAX_DEFAULT_FACTS: usize = 2_048;
pub const MAX_DEFAULT_RULES: usize = 16;
pub const MAX_DEFAULT_STEPS: usize = 20_000;
pub const MAX_DEFAULT_DEPTH: u8 = 4;
pub const MAX_DEFAULT_BINDINGS_PER_RULE: usize = 1_024;
pub const MAX_DEFAULT_EVIDENCE_IDS: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Term {
    Variable(String),
    Constant(String),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Atom {
    pub predicate: String,
    pub arguments: Vec<Term>,
    pub negated: bool,
}

impl Atom {
    pub fn positive(predicate: impl Into<String>, arguments: Vec<Term>) -> Self {
        Self {
            predicate: predicate.into(),
            arguments,
            negated: false,
        }
    }

    pub fn negative(predicate: impl Into<String>, arguments: Vec<Term>) -> Self {
        Self {
            predicate: predicate.into(),
            arguments,
            negated: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GroundFact {
    pub atom: Atom,
    pub confidence: f32,
    pub evidence_ids: Vec<String>,
    pub depth: u8,
    pub derived_by: Option<String>,
}

impl GroundFact {
    pub fn observed(atom: Atom, confidence: f32, evidence_ids: Vec<String>) -> Self {
        Self {
            atom,
            confidence,
            evidence_ids,
            depth: 0,
            derived_by: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct HornRule {
    pub id: String,
    pub premises: Vec<Atom>,
    pub conclusion: Atom,
    pub confidence: f32,
    pub evidence_ids: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InferenceConfig {
    pub max_facts: usize,
    pub max_rules: usize,
    pub max_steps: usize,
    pub max_depth: u8,
    pub max_bindings_per_rule: usize,
    pub max_evidence_ids: usize,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            max_facts: MAX_DEFAULT_FACTS,
            max_rules: MAX_DEFAULT_RULES,
            max_steps: MAX_DEFAULT_STEPS,
            max_depth: MAX_DEFAULT_DEPTH,
            max_bindings_per_rule: MAX_DEFAULT_BINDINGS_PER_RULE,
            max_evidence_ids: MAX_DEFAULT_EVIDENCE_IDS,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TheoryError {
    InvalidConfiguration(&'static str),
    InvalidFact(&'static str),
    InvalidRule(&'static str),
    CapacityExceeded(&'static str),
}

impl std::fmt::Display for TheoryError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfiguration(field) => {
                write!(formatter, "invalid inference configuration: {field}")
            }
            Self::InvalidFact(field) => write!(formatter, "invalid ground fact: {field}"),
            Self::InvalidRule(field) => write!(formatter, "invalid Horn rule: {field}"),
            Self::CapacityExceeded(field) => {
                write!(formatter, "inference capacity exceeded: {field}")
            }
        }
    }
}

impl std::error::Error for TheoryError {}

#[derive(Debug, Clone, PartialEq)]
pub struct DerivedFact {
    pub fact: GroundFact,
    pub rule_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TheoryConflict {
    pub positive: Atom,
    pub negative: Atom,
    pub positive_evidence_ids: Vec<String>,
    pub negative_evidence_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TheorySnapshot {
    /// Deduplicated observed premises supplied to this inference pass.
    /// These remain unverified evidence; they are not derived conclusions.
    pub premises: Vec<GroundFact>,
    pub derived_facts: Vec<DerivedFact>,
    pub conflicts: Vec<TheoryConflict>,
    pub inference_steps: usize,
    pub truncated: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FramePolarityConflict {
    /// Stable, opaque identity for a predicate/argument structure.
    pub frame_identity: String,
    pub positive_evidence_ids: Vec<String>,
    pub negative_evidence_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CognitiveTheorySnapshot {
    pub inference: TheorySnapshot,
    pub frame_conflicts: Vec<FramePolarityConflict>,
    /// Induced rule candidates are hypotheses only; they are never auto-applied.
    pub rule_hypotheses: Vec<RuleTheoryCandidate>,
    pub rule_hypotheses_truncated: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuleHypothesisStatus {
    Candidate,
    Disputed,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RuleTheoryCandidate {
    pub relation: String,
    pub rule_id: String,
    /// Example form: R(x, y) AND R(y, z) => R(x, z).
    pub formula: String,
    pub status: RuleHypothesisStatus,
    pub supporting_examples: usize,
    pub independent_supports: usize,
    pub supporting_confidence: f32,
    pub support_evidence_ids: Vec<String>,
    pub counterexamples: usize,
    pub counterexample_evidence_ids: Vec<String>,
}

pub const MAX_RULE_INDUCTION_RELATIONS: usize = 2_048;
pub const MAX_RULE_INDUCTION_STEPS: usize = 20_000;
pub const MAX_RULE_HYPOTHESES: usize = 16;
pub const MAX_RULE_HYPOTHESIS_EVIDENCE: usize = 16;

pub fn infer(
    observed_facts: &[GroundFact],
    rules: &[HornRule],
    config: InferenceConfig,
) -> Result<TheorySnapshot, TheoryError> {
    validate_config(config)?;
    if observed_facts.len() > config.max_facts {
        return Err(TheoryError::CapacityExceeded("input_facts"));
    }
    if rules.len() > config.max_rules {
        return Err(TheoryError::CapacityExceeded("rules"));
    }
    for fact in observed_facts {
        validate_fact(fact)?;
    }
    for rule in rules {
        validate_rule(rule)?;
    }

    let mut known = BTreeMap::<Atom, GroundFact>::new();
    for fact in observed_facts {
        let mut bounded_fact = fact.clone();
        bounded_fact.evidence_ids.truncate(config.max_evidence_ids);
        let entry = known
            .entry(bounded_fact.atom.clone())
            .or_insert_with(|| bounded_fact.clone());
        entry.confidence = entry.confidence.max(bounded_fact.confidence);
        merge_evidence(
            &mut entry.evidence_ids,
            &bounded_fact.evidence_ids,
            config.max_evidence_ids,
        );
    }
    let premises = known.values().cloned().collect();

    let mut derived = BTreeMap::<Atom, DerivedFact>::new();
    let mut steps = 0usize;
    let mut truncated = false;

    loop {
        let snapshot: Vec<GroundFact> = known.values().cloned().collect();
        let mut round_candidates = BTreeMap::<Atom, DerivedFact>::new();
        for rule in rules {
            let (matches, budget_exhausted) = {
                let mut search = RuleMatchSearch::new(
                    rule,
                    &snapshot,
                    config.max_bindings_per_rule,
                    &mut steps,
                    config.max_steps,
                );
                search.visit(0, BTreeMap::new(), Vec::new());
                (search.matches, search.budget_exhausted)
            };
            if budget_exhausted {
                truncated = true;
            }

            for (bindings, premises) in matches {
                if premises.is_empty() {
                    continue;
                }
                let depth = premises
                    .iter()
                    .map(|fact| fact.depth)
                    .max()
                    .unwrap_or(0)
                    .saturating_add(1);
                if depth > config.max_depth {
                    continue;
                }
                let Some(atom) = instantiate(&rule.conclusion, &bindings) else {
                    continue;
                };
                if !is_ground(&atom) || known.contains_key(&atom) {
                    continue;
                }
                let premise_confidence = premises
                    .iter()
                    .map(|fact| fact.confidence)
                    .fold(1.0f32, f32::min);
                let confidence =
                    (premise_confidence * rule.confidence * 0.85f32.powi(i32::from(depth)))
                        .clamp(0.0, 1.0);
                let mut evidence_ids = Vec::new();
                for premise in &premises {
                    merge_evidence(
                        &mut evidence_ids,
                        &premise.evidence_ids,
                        config.max_evidence_ids,
                    );
                }
                merge_evidence(
                    &mut evidence_ids,
                    &rule.evidence_ids,
                    config.max_evidence_ids,
                );
                let fact = GroundFact {
                    atom: atom.clone(),
                    confidence,
                    evidence_ids,
                    depth,
                    derived_by: Some(rule.id.clone()),
                };
                let candidate = DerivedFact {
                    fact,
                    rule_id: rule.id.clone(),
                };
                if let Some(existing) = round_candidates.get_mut(&atom) {
                    let mut combined_evidence = existing.fact.evidence_ids.clone();
                    merge_evidence(
                        &mut combined_evidence,
                        &candidate.fact.evidence_ids,
                        config.max_evidence_ids,
                    );
                    if candidate.fact.confidence > existing.fact.confidence {
                        *existing = candidate;
                    }
                    existing.fact.evidence_ids = combined_evidence;
                } else {
                    round_candidates.insert(atom, candidate);
                }
                steps = steps.saturating_add(1);
                if steps >= config.max_steps {
                    truncated = true;
                    break;
                }
            }
            if steps >= config.max_steps {
                break;
            }
        }

        if round_candidates.is_empty() {
            break;
        }
        let mut inserted = 0usize;
        for (atom, candidate) in round_candidates {
            if known.len() >= config.max_facts {
                truncated = true;
                break;
            }
            known.insert(atom.clone(), candidate.fact.clone());
            derived.insert(atom, candidate);
            inserted += 1;
        }
        if inserted == 0 || known.len() >= config.max_facts || steps >= config.max_steps {
            if known.len() >= config.max_facts || steps >= config.max_steps {
                truncated = true;
            }
            break;
        }
    }

    let conflicts = detect_conflicts(known.values(), config.max_evidence_ids);
    Ok(TheorySnapshot {
        premises,
        derived_facts: derived.into_values().collect(),
        conflicts,
        inference_steps: steps,
        truncated,
    })
}

/// Build a conservative theory view from the EAB relation graph. Only explicit
/// transitive relations are admitted; generic causal or thematic edges are not
/// treated as transitive.
pub fn construct_from_eab(
    relations: &[RelationRecord],
    concepts: &[ConceptRecord],
) -> Result<CognitiveTheorySnapshot, TheoryError> {
    let mut facts = Vec::new();
    let mut source_truncated = false;
    for relation in relations {
        let mapped = match relation.relation.as_str() {
            "is_a" => Some(("is_a", false)),
            "not_is_a" => Some(("is_a", true)),
            "part_of" => Some(("part_of", false)),
            "not_part_of" => Some(("part_of", true)),
            "depends_on" => Some(("depends_on", false)),
            "not_depends_on" => Some(("depends_on", true)),
            "requires" => Some(("requires", false)),
            "not_requires" => Some(("requires", true)),
            _ => None,
        };
        let Some((predicate, negated)) = mapped else {
            continue;
        };
        if facts.len() >= MAX_DEFAULT_FACTS {
            source_truncated = true;
            break;
        }
        facts.push(GroundFact::observed(
            Atom {
                predicate: predicate.into(),
                arguments: vec![
                    Term::Constant(relation.from.clone()),
                    Term::Constant(relation.to.clone()),
                ],
                negated,
            },
            relation.mean_confidence.clamp(0.0, 1.0),
            relation.evidence_ids.clone(),
        ));
    }

    let rules = transitivity_rules();
    let mut inference = infer(&facts, &rules, InferenceConfig::default())?;
    inference.truncated |= source_truncated;
    let frame_conflicts = detect_frame_polarity_conflicts(concepts);
    let induction = hypothesize_transitive_rules(relations);
    Ok(CognitiveTheorySnapshot {
        inference,
        frame_conflicts,
        rule_hypotheses: induction.candidates,
        rule_hypotheses_truncated: induction.truncated,
    })
}

#[derive(Debug, Clone, PartialEq)]
struct RuleInductionReport {
    candidates: Vec<RuleTheoryCandidate>,
    truncated: bool,
}

#[derive(Debug, Clone, Default)]
struct RulePatternEvidence {
    support_examples: Vec<BTreeSet<String>>,
    support_confidences: Vec<f32>,
    counterexample_ids: BTreeSet<String>,
    counterexample_keys: BTreeSet<(String, String)>,
}

/// Propose (but never execute) relation-composition rules from repeated,
/// independently evidenced paths. A pattern may combine different predicates:
///
/// `R1(x, y) AND R2(y, z) => R3(x, z)`.
///
/// Every edge in a supporting path must have non-empty, pairwise-disjoint
/// PECP event IDs. Two complete examples must also be disjoint. This is a
/// provenance-based independence proxy, not a statistical independence proof.
/// Observed counterexamples dispute a candidate but never become executable
/// rules. An induction budget bounds path and closure enumeration.
fn hypothesize_transitive_rules(relations: &[RelationRecord]) -> RuleInductionReport {
    type Edge = (String, Vec<String>, f32);
    type ClosingEdge = (String, bool, Vec<String>, f32);

    const INTERNAL_RELATIONS: &[&str] =
        &["pr", "tp", "ag", "th", "go", "sr", "lc", "in", "at", "ot"];

    let mut outgoing = BTreeMap::<(String, String), Vec<Edge>>::new();
    let mut outgoing_by_source = BTreeMap::<String, Vec<(String, String, Vec<String>, f32)>>::new();
    let mut closing_by_pair = BTreeMap::<(String, String), Vec<ClosingEdge>>::new();
    let mut truncated = relations.len() > MAX_RULE_INDUCTION_RELATIONS;

    for relation in relations.iter().take(MAX_RULE_INDUCTION_RELATIONS) {
        let (name, negative) = relation
            .relation
            .strip_prefix("not_")
            .map_or((relation.relation.as_str(), false), |name| (name, true));
        if name.is_empty()
            || name.len() > 24
            || name.chars().any(char::is_control)
            || INTERNAL_RELATIONS.contains(&name)
        {
            continue;
        }

        let confidence = relation.mean_confidence.clamp(0.0, 1.0);
        closing_by_pair
            .entry((relation.from.clone(), relation.to.clone()))
            .or_default()
            .push((
                name.to_owned(),
                negative,
                relation.evidence_ids.clone(),
                confidence,
            ));

        if !negative {
            outgoing
                .entry((name.to_owned(), relation.from.clone()))
                .or_default()
                .push((
                    relation.to.clone(),
                    relation.evidence_ids.clone(),
                    confidence,
                ));
            outgoing_by_source
                .entry(relation.from.clone())
                .or_default()
                .push((
                    name.to_owned(),
                    relation.to.clone(),
                    relation.evidence_ids.clone(),
                    confidence,
                ));
        }
    }

    for edges in outgoing.values_mut() {
        edges.sort_by(|left, right| left.0.cmp(&right.0));
    }
    for edges in outgoing_by_source.values_mut() {
        edges.sort_by(|left, right| left.0.cmp(&right.0).then_with(|| left.1.cmp(&right.1)));
    }
    for edges in closing_by_pair.values_mut() {
        edges.sort_by(|left, right| left.0.cmp(&right.0).then_with(|| left.1.cmp(&right.1)));
    }

    let mut patterns = BTreeMap::<(String, String, String), RulePatternEvidence>::new();
    let mut steps = 0usize;
    'outer: for ((first_relation, origin), first_edges) in &outgoing {
        for (middle, first_evidence, first_confidence) in first_edges {
            let Some(second_edges) = outgoing_by_source.get(middle) else {
                continue;
            };
            for (second_relation, destination, second_evidence, second_confidence) in second_edges {
                // Count every two-edge path, even when no direct closure is
                // present. Otherwise a sparse graph could force an unbounded
                // Cartesian scan while consuming none of the induction budget.
                steps = steps.saturating_add(1);
                if steps > MAX_RULE_INDUCTION_STEPS {
                    truncated = true;
                    break 'outer;
                }

                let Some(closing_edges) =
                    closing_by_pair.get(&(origin.clone(), destination.clone()))
                else {
                    continue;
                };

                for (conclusion_relation, negative, closing_evidence, closing_confidence) in
                    closing_edges
                {
                    steps = steps.saturating_add(1);
                    if steps > MAX_RULE_INDUCTION_STEPS {
                        truncated = true;
                        break 'outer;
                    }

                    // Known transitivity is already explicitly represented by
                    // the executable rule set; do not rediscover it as novel.
                    if first_relation == second_relation
                        && second_relation == conclusion_relation
                        && matches!(
                            first_relation.as_str(),
                            "is_a" | "part_of" | "depends_on" | "requires"
                        )
                    {
                        continue;
                    }

                    let key = (
                        first_relation.clone(),
                        second_relation.clone(),
                        conclusion_relation.clone(),
                    );
                    let pattern = patterns.entry(key).or_default();
                    if *negative {
                        pattern
                            .counterexample_keys
                            .insert((origin.clone(), destination.clone()));
                        pattern.counterexample_ids.extend(
                            first_evidence
                                .iter()
                                .filter(|id| !id.trim().is_empty())
                                .cloned(),
                        );
                        pattern.counterexample_ids.extend(
                            second_evidence
                                .iter()
                                .filter(|id| !id.trim().is_empty())
                                .cloned(),
                        );
                        pattern.counterexample_ids.extend(
                            closing_evidence
                                .iter()
                                .filter(|id| !id.trim().is_empty())
                                .cloned(),
                        );
                        continue;
                    }

                    // The same event can describe several edges in one
                    // sentence. Such a path is one observation, not independent
                    // support for a general rule.
                    let first_ids: BTreeSet<&str> = first_evidence
                        .iter()
                            .map(String::as_str)
                            .filter(|id| !id.trim().is_empty())
                            .collect();
                    let second_ids: BTreeSet<&str> = second_evidence
                        .iter()
                            .map(String::as_str)
                            .filter(|id| !id.trim().is_empty())
                            .collect();
                    let closing_ids: BTreeSet<&str> = closing_evidence
                        .iter()
                            .map(String::as_str)
                            .filter(|id| !id.trim().is_empty())
                            .collect();
                    let independent_edges = !first_ids.is_empty()
                        && !second_ids.is_empty()
                        && !closing_ids.is_empty()
                        && first_ids.is_disjoint(&second_ids)
                        && first_ids.is_disjoint(&closing_ids)
                        && second_ids.is_disjoint(&closing_ids);
                    if !independent_edges {
                        continue;
                    }

                    let mut evidence = BTreeSet::new();
                    for id in first_evidence
                        .iter()
                        .chain(second_evidence)
                        .chain(closing_evidence)
                        .filter(|id| !id.trim().is_empty())
                    {
                        evidence.insert(id.clone());
                    }
                    pattern.support_examples.push(evidence);
                    pattern.support_confidences.push(
                        first_confidence
                            .min(*second_confidence)
                            .min(*closing_confidence),
                    );
                }
            }
        }
    }

    let mut candidates = Vec::new();
    for ((first_relation, second_relation, conclusion_relation), pattern) in patterns {
        let mut seen = BTreeSet::new();
        let mut independent_supports = 0usize;
        let mut independent_confidences = Vec::new();
        let mut union_evidence = BTreeSet::new();
        for (index, sample) in pattern.support_examples.iter().enumerate() {
            if sample.is_empty() || sample.iter().any(|id| seen.contains(id)) {
                continue;
            }
            independent_supports += 1;
            seen.extend(sample.iter().cloned());
            union_evidence.extend(sample.iter().cloned());
            if let Some(confidence) = pattern.support_confidences.get(index) {
                independent_confidences.push(*confidence);
            }
        }

        let counterexamples = pattern.counterexample_keys.len();
        // A negative closure may dispute an observed composition, but cannot
        // create a candidate without at least one positive supporting path.
        if independent_supports == 0 || (independent_supports < 2 && counterexamples == 0) {
            continue;
        }

        let relation_label =
            if first_relation == second_relation && second_relation == conclusion_relation {
                first_relation.clone()
            } else {
                format!("{first_relation} + {second_relation} => {conclusion_relation}")
            };
        let mean_confidence = if independent_confidences.is_empty() {
            0.0
        } else {
            independent_confidences.iter().sum::<f32>() / independent_confidences.len() as f32
        };
        let mut support_evidence_ids: Vec<String> = union_evidence.into_iter().collect();
        support_evidence_ids.truncate(MAX_RULE_HYPOTHESIS_EVIDENCE);
        let mut counterexample_evidence_ids: Vec<String> =
            pattern.counterexample_ids.into_iter().collect();
        counterexample_evidence_ids.truncate(MAX_RULE_HYPOTHESIS_EVIDENCE);

        candidates.push(RuleTheoryCandidate {
            relation: relation_label,
            rule_id: format!(
                "{first_relation}_then_{second_relation}_implies_{conclusion_relation}_candidate"
            ),
            formula: format!(
                "{first_relation}(x, y) AND {second_relation}(y, z) => {conclusion_relation}(x, z)"
            ),
            status: if counterexamples > 0 {
                RuleHypothesisStatus::Disputed
            } else {
                RuleHypothesisStatus::Candidate
            },
            supporting_examples: pattern.support_examples.len(),
            independent_supports,
            supporting_confidence: mean_confidence,
            support_evidence_ids,
            counterexamples,
            counterexample_evidence_ids,
        });
        if candidates.len() > MAX_RULE_HYPOTHESES {
            candidates.pop();
            truncated = true;
            break;
        }
    }

    RuleInductionReport {
        candidates,
        truncated,
    }
}

pub fn transitivity_rules() -> Vec<HornRule> {
    ["is_a", "part_of", "depends_on", "requires"]
        .iter()
        .map(|predicate| {
            let variable = |name: &str| Term::Variable(name.into());
            HornRule {
                id: format!("{predicate}_transitivity"),
                premises: vec![
                    Atom::positive(*predicate, vec![variable("x"), variable("y")]),
                    Atom::positive(*predicate, vec![variable("y"), variable("z")]),
                ],
                conclusion: Atom::positive(*predicate, vec![variable("x"), variable("z")]),
                confidence: 1.0,
                evidence_ids: Vec::new(),
            }
        })
        .collect()
}

struct RuleMatchSearch<'a> {
    rule: &'a HornRule,
    facts: &'a [GroundFact],
    matches: Vec<(BTreeMap<String, String>, Vec<GroundFact>)>,
    binding_count: usize,
    max_bindings: usize,
    steps: &'a mut usize,
    max_steps: usize,
    budget_exhausted: bool,
}

impl<'a> RuleMatchSearch<'a> {
    fn new(
        rule: &'a HornRule,
        facts: &'a [GroundFact],
        max_bindings: usize,
        steps: &'a mut usize,
        max_steps: usize,
    ) -> Self {
        Self {
            rule,
            facts,
            matches: Vec::new(),
            binding_count: 0,
            max_bindings,
            steps,
            max_steps,
            budget_exhausted: false,
        }
    }

    fn visit(
        &mut self,
        premise_index: usize,
        bindings: BTreeMap<String, String>,
        selected: Vec<GroundFact>,
    ) {
        if *self.steps >= self.max_steps || self.binding_count >= self.max_bindings {
            self.budget_exhausted = true;
            return;
        }
        if premise_index == self.rule.premises.len() {
            self.binding_count += 1;
            self.matches.push((bindings, selected));
            return;
        }

        let premise = &self.rule.premises[premise_index];
        for fact in self.facts {
            if *self.steps >= self.max_steps || self.binding_count >= self.max_bindings {
                self.budget_exhausted = true;
                return;
            }
            *self.steps += 1;
            let mut next_bindings = bindings.clone();
            if unify(premise, &fact.atom, &mut next_bindings) {
                let mut next_selected = selected.clone();
                next_selected.push(fact.clone());
                self.visit(premise_index + 1, next_bindings, next_selected);
            }
        }
    }
}

fn unify(pattern: &Atom, ground: &Atom, bindings: &mut BTreeMap<String, String>) -> bool {
    if pattern.predicate != ground.predicate
        || pattern.negated != ground.negated
        || pattern.arguments.len() != ground.arguments.len()
    {
        return false;
    }
    for (pattern_term, ground_term) in pattern.arguments.iter().zip(&ground.arguments) {
        let Term::Constant(value) = ground_term else {
            return false;
        };
        match pattern_term {
            Term::Constant(expected) if expected == value => {}
            Term::Constant(_) => return false,
            Term::Variable(name) => {
                if let Some(existing) = bindings.get(name) {
                    if existing != value {
                        return false;
                    }
                } else {
                    bindings.insert(name.clone(), value.clone());
                }
            }
        }
    }
    true
}

fn instantiate(atom: &Atom, bindings: &BTreeMap<String, String>) -> Option<Atom> {
    let mut arguments = Vec::with_capacity(atom.arguments.len());
    for term in &atom.arguments {
        match term {
            Term::Constant(value) => arguments.push(Term::Constant(value.clone())),
            Term::Variable(name) => {
                arguments.push(Term::Constant(bindings.get(name)?.clone()));
            }
        }
    }
    Some(Atom {
        predicate: atom.predicate.clone(),
        arguments,
        negated: atom.negated,
    })
}

fn is_ground(atom: &Atom) -> bool {
    atom.arguments
        .iter()
        .all(|term| matches!(term, Term::Constant(_)))
}

fn validate_config(config: InferenceConfig) -> Result<(), TheoryError> {
    if config.max_facts == 0 || config.max_facts > 10_000 {
        return Err(TheoryError::InvalidConfiguration("max_facts"));
    }
    if config.max_rules == 0 || config.max_rules > 256 {
        return Err(TheoryError::InvalidConfiguration("max_rules"));
    }
    if config.max_steps == 0 || config.max_steps > 100_000 {
        return Err(TheoryError::InvalidConfiguration("max_steps"));
    }
    if config.max_depth == 0 || config.max_depth > 8 {
        return Err(TheoryError::InvalidConfiguration("max_depth"));
    }
    if config.max_bindings_per_rule == 0 || config.max_bindings_per_rule > 4_096 {
        return Err(TheoryError::InvalidConfiguration("max_bindings_per_rule"));
    }
    if config.max_evidence_ids == 0 || config.max_evidence_ids > 64 {
        return Err(TheoryError::InvalidConfiguration("max_evidence_ids"));
    }
    Ok(())
}

fn validate_fact(fact: &GroundFact) -> Result<(), TheoryError> {
    validate_atom(&fact.atom).map_err(|_| TheoryError::InvalidFact("atom_shape"))?;
    if !is_ground(&fact.atom) {
        return Err(TheoryError::InvalidFact("fact_contains_variable"));
    }
    if !fact.confidence.is_finite() || !(0.0..=1.0).contains(&fact.confidence) {
        return Err(TheoryError::InvalidFact("confidence"));
    }
    if fact.evidence_ids.len() > 64
        || fact
            .evidence_ids
            .iter()
            .any(|item| item.is_empty() || item.len() > 256 || item.chars().any(char::is_control))
    {
        return Err(TheoryError::InvalidFact("evidence_ids"));
    }
    Ok(())
}

fn validate_rule(rule: &HornRule) -> Result<(), TheoryError> {
    if rule.id.trim().is_empty() || rule.id.len() > 128 || rule.id.chars().any(char::is_control) {
        return Err(TheoryError::InvalidRule("id"));
    }
    if rule.premises.is_empty() || rule.premises.len() > MAX_RULE_PREMISES {
        return Err(TheoryError::InvalidRule("premise_count"));
    }
    if !rule.confidence.is_finite() || !(0.0..=1.0).contains(&rule.confidence) {
        return Err(TheoryError::InvalidRule("confidence"));
    }
    let mut bound = BTreeSet::new();
    for premise in &rule.premises {
        validate_atom(premise)?;
        for term in &premise.arguments {
            if let Term::Variable(name) = term {
                bound.insert(name.clone());
            }
        }
    }
    validate_atom(&rule.conclusion)?;
    for term in &rule.conclusion.arguments {
        if let Term::Variable(name) = term {
            if !bound.contains(name) {
                return Err(TheoryError::InvalidRule("unbound_conclusion_variable"));
            }
        }
    }
    if rule.evidence_ids.len() > 64
        || rule
            .evidence_ids
            .iter()
            .any(|item| item.is_empty() || item.len() > 256 || item.chars().any(char::is_control))
    {
        return Err(TheoryError::InvalidRule("evidence_ids"));
    }
    Ok(())
}

fn validate_atom(atom: &Atom) -> Result<(), TheoryError> {
    if atom.predicate.trim().is_empty()
        || atom.predicate.len() > 64
        || atom.predicate.chars().any(char::is_control)
        || atom.arguments.len() > MAX_PREDICATE_ARITY
    {
        return Err(TheoryError::InvalidRule("atom_shape"));
    }
    for term in &atom.arguments {
        let value = match term {
            Term::Variable(value) | Term::Constant(value) => value,
        };
        if value.trim().is_empty() || value.len() > 128 || value.chars().any(char::is_control) {
            return Err(TheoryError::InvalidRule("term"));
        }
    }
    Ok(())
}

fn merge_evidence(target: &mut Vec<String>, source: &[String], capacity: usize) {
    let mut unique: BTreeSet<String> = target.iter().cloned().collect();
    for item in source {
        if unique.insert(item.clone()) && target.len() < capacity {
            target.push(item.clone());
        }
    }
    target.sort();
}

fn detect_conflicts<'a>(
    facts: impl Iterator<Item = &'a GroundFact>,
    max_evidence: usize,
) -> Vec<TheoryConflict> {
    let mut grouped =
        BTreeMap::<(String, Vec<Term>), (bool, bool, Vec<String>, Vec<String>)>::new();
    for fact in facts {
        let key = (fact.atom.predicate.clone(), fact.atom.arguments.clone());
        let pair = grouped.entry(key).or_default();
        if fact.atom.negated {
            pair.1 = true;
            merge_evidence(&mut pair.3, &fact.evidence_ids, max_evidence);
        } else {
            pair.0 = true;
            merge_evidence(&mut pair.2, &fact.evidence_ids, max_evidence);
        }
    }
    grouped
        .into_iter()
        .filter_map(
            |((predicate, arguments), (has_positive, has_negative, positive_ids, negative_ids))| {
                if !has_positive || !has_negative {
                    return None;
                }
                Some(TheoryConflict {
                    positive: Atom::positive(predicate.clone(), arguments.clone()),
                    negative: Atom::negative(predicate, arguments),
                    positive_evidence_ids: positive_ids,
                    negative_evidence_ids: negative_ids,
                })
            },
        )
        .collect()
}

fn detect_frame_polarity_conflicts(concepts: &[ConceptRecord]) -> Vec<FramePolarityConflict> {
    let mut grouped = BTreeMap::<String, (bool, bool, Vec<String>, Vec<String>)>::new();
    for concept in concepts {
        let bytes = concept.name.as_bytes();
        if bytes.len() != 16 || bytes[0] != b'f' || !bytes[1..13].iter().all(u8::is_ascii_hexdigit)
        {
            continue;
        }
        let identity = concept.name[..13].to_owned();
        let polarity = bytes[13];
        let entry = grouped.entry(identity).or_default();
        if polarity == b'p' {
            entry.0 = true;
            merge_evidence(
                &mut entry.2,
                &concept.evidence_ids,
                MAX_DEFAULT_EVIDENCE_IDS,
            );
        } else if polarity == b'n' {
            entry.1 = true;
            merge_evidence(
                &mut entry.3,
                &concept.evidence_ids,
                MAX_DEFAULT_EVIDENCE_IDS,
            );
        }
    }
    grouped
        .into_iter()
        .filter_map(
            |(
                frame_identity,
                (has_positive, has_negative, positive_evidence_ids, negative_evidence_ids),
            )| {
                if !has_positive || !has_negative {
                    return None;
                }
                Some(FramePolarityConflict {
                    frame_identity,
                    positive_evidence_ids,
                    negative_evidence_ids,
                })
            },
        )
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fact(predicate: &str, from: &str, to: &str, evidence: &str) -> GroundFact {
        GroundFact::observed(
            Atom::positive(
                predicate,
                vec![Term::Constant(from.into()), Term::Constant(to.into())],
            ),
            0.9,
            vec![evidence.into()],
        )
    }

    #[test]
    fn transitive_taxonomy_is_derived_with_both_source_evidence_ids() {
        let facts = vec![
            fact("is_a", "sparrow", "bird", "e1"),
            fact("is_a", "bird", "animal", "e2"),
        ];
        let result = infer(&facts, &transitivity_rules(), InferenceConfig::default()).unwrap();
        let derived = result
            .derived_facts
            .iter()
            .find(|item| {
                item.fact.atom
                    == Atom::positive(
                        "is_a",
                        vec![
                            Term::Constant("sparrow".into()),
                            Term::Constant("animal".into()),
                        ],
                    )
            })
            .unwrap();
        assert_eq!(derived.fact.depth, 1);
        assert!(derived.fact.evidence_ids.contains(&"e1".into()));
        assert!(derived.fact.evidence_ids.contains(&"e2".into()));
        assert_eq!(derived.rule_id, "is_a_transitivity");
        assert_eq!(result.premises.len(), 2);
        assert!(result
            .premises
            .iter()
            .any(|premise| premise.evidence_ids.contains(&"e1".into())));
    }

    #[test]
    fn multi_hop_inference_reaches_a_bounded_fixed_point() {
        let facts = vec![
            fact("is_a", "a", "b", "e1"),
            fact("is_a", "b", "c", "e2"),
            fact("is_a", "c", "d", "e3"),
        ];
        let result = infer(&facts, &transitivity_rules(), InferenceConfig::default()).unwrap();
        assert!(result.derived_facts.iter().any(|item| {
            item.fact.atom
                == Atom::positive(
                    "is_a",
                    vec![Term::Constant("a".into()), Term::Constant("d".into())],
                )
                && item.fact.depth == 2
        }));
    }

    #[test]
    fn positive_and_negative_premises_are_preserved_as_a_conflict() {
        let mut negative = fact("is_a", "sparrow", "bird", "negative-source");
        negative.atom.negated = true;
        let facts = vec![fact("is_a", "sparrow", "bird", "positive-source"), negative];
        let result = infer(&facts, &transitivity_rules(), InferenceConfig::default()).unwrap();
        assert_eq!(result.conflicts.len(), 1);
        assert_eq!(
            result.conflicts[0].positive_evidence_ids,
            vec!["positive-source"]
        );
        assert_eq!(
            result.conflicts[0].negative_evidence_ids,
            vec!["negative-source"]
        );
    }

    #[test]
    fn contradictions_are_detected_even_without_optional_evidence_ids() {
        let positive = GroundFact::observed(
            Atom::positive(
                "is_a",
                vec![
                    Term::Constant("parser".into()),
                    Term::Constant("component".into()),
                ],
            ),
            0.8,
            Vec::new(),
        );
        let negative = GroundFact::observed(
            Atom::negative(
                "is_a",
                vec![
                    Term::Constant("parser".into()),
                    Term::Constant("component".into()),
                ],
            ),
            0.8,
            Vec::new(),
        );
        let result = infer(
            &[positive, negative],
            &transitivity_rules(),
            InferenceConfig::default(),
        )
        .unwrap();
        assert_eq!(result.conflicts.len(), 1);
        assert!(result.conflicts[0].positive_evidence_ids.is_empty());
        assert!(result.conflicts[0].negative_evidence_ids.is_empty());
    }

    #[test]
    fn semantic_frame_positive_and_negative_polarities_are_compared() {
        let concepts = vec![
            ConceptRecord {
                name: "f000000000001pan".into(),
                support_count: 1,
                mean_confidence: 0.9,
                last_seen_at_ms: 1,
                evidence_ids: vec!["positive".into()],
                trusted: false,
            },
            ConceptRecord {
                name: "f000000000001nan".into(),
                support_count: 1,
                mean_confidence: 0.9,
                last_seen_at_ms: 2,
                evidence_ids: vec!["negative".into()],
                trusted: false,
            },
        ];
        let conflicts = detect_frame_polarity_conflicts(&concepts);
        assert_eq!(conflicts.len(), 1);
        assert_eq!(conflicts[0].positive_evidence_ids, vec!["positive"]);
        assert_eq!(conflicts[0].negative_evidence_ids, vec!["negative"]);
    }

    fn relation_record(relation: &str, from: &str, to: &str, evidence: &str) -> RelationRecord {
        RelationRecord {
            from: from.into(),
            relation: relation.into(),
            to: to.into(),
            support_count: 1,
            mean_confidence: 0.9,
            last_seen_at_ms: 1,
            evidence_ids: vec![evidence.into()],
            trusted: false,
        }
    }

    #[test]
    fn induced_rule_requires_two_independent_evidence_sets() {
        let relations = vec![
            relation_record("supports", "a", "b", "e1"),
            relation_record("supports", "b", "c", "e2"),
            relation_record("supports", "a", "c", "e3"),
            relation_record("supports", "d", "e", "e4"),
            relation_record("supports", "e", "f", "e5"),
            relation_record("supports", "d", "f", "e6"),
        ];
        let report = hypothesize_transitive_rules(&relations);
        let candidate = report
            .candidates
            .iter()
            .find(|item| item.relation == "supports")
            .unwrap();
        assert_eq!(candidate.status, RuleHypothesisStatus::Candidate);
        assert_eq!(candidate.independent_supports, 2);
        assert_eq!(candidate.supporting_examples, 2);
        assert!(!report.truncated);
        // The induction pass proposes a rule; it does not mutate the
        // executable rule set or infer a supports(a, c) consequence.
        assert!(!transitivity_rules()
            .iter()
            .any(|rule| rule.id == candidate.rule_id));
    }

    #[test]
    fn independent_evidence_can_induce_a_cross_relation_composition_candidate() {
        let relations = vec![
            relation_record("has_feature", "a", "b", "e1"),
            relation_record("depends_on", "b", "c", "e2"),
            relation_record("constrains", "a", "c", "e3"),
            relation_record("has_feature", "d", "e", "e4"),
            relation_record("depends_on", "e", "f", "e5"),
            relation_record("constrains", "d", "f", "e6"),
        ];
        let report = hypothesize_transitive_rules(&relations);
        let candidate = report
            .candidates
            .iter()
            .find(|item| {
                item.formula == "has_feature(x, y) AND depends_on(y, z) => constrains(x, z)"
            })
            .unwrap();
        assert_eq!(candidate.status, RuleHypothesisStatus::Candidate);
        assert_eq!(candidate.independent_supports, 2);
        assert_eq!(candidate.supporting_examples, 2);
        assert!(!transitivity_rules()
            .iter()
            .any(|rule| rule.id == candidate.rule_id));
    }

    #[test]
    fn one_observation_cannot_induce_a_general_rule() {
        let relations = vec![
            relation_record("causes", "smoke", "alarm", "single-event"),
            relation_record("causes", "alarm", "evacuation", "single-event"),
            relation_record("causes", "smoke", "evacuation", "single-event"),
        ];
        let report = hypothesize_transitive_rules(&relations);
        assert!(report.candidates.is_empty());
    }

    #[test]
    fn a_counterexample_without_positive_support_does_not_create_a_rule_candidate() {
        let relations = vec![
            relation_record("supports", "a", "b", "e1"),
            relation_record("supports", "b", "c", "e2"),
            relation_record("not_supports", "a", "c", "counterexample"),
        ];
        let report = hypothesize_transitive_rules(&relations);
        assert!(report.candidates.is_empty());
    }

    #[test]
    fn induction_rejects_paths_without_three_distinct_event_sources() {
        let relations = vec![
            relation_record("supports", "a", "b", ""),
            relation_record("supports", "b", "c", "e2"),
            relation_record("supports", "a", "c", "e3"),
            relation_record("supports", "d", "e", "e4"),
            relation_record("supports", "e", "f", "e5"),
            relation_record("supports", "d", "f", "e6"),
        ];
        let report = hypothesize_transitive_rules(&relations);
        assert!(report.candidates.is_empty());
    }

    #[test]
    fn induction_does_not_count_same_event_edges_as_independent_support() {
        let relations = vec![
            relation_record("supports", "a", "b", "same-event"),
            relation_record("supports", "b", "c", "same-event"),
            relation_record("supports", "a", "c", "same-event"),
            relation_record("supports", "d", "e", "same-event"),
            relation_record("supports", "e", "f", "same-event"),
            relation_record("supports", "d", "f", "same-event"),
        ];
        let report = hypothesize_transitive_rules(&relations);
        assert!(report.candidates.is_empty());
    }

    #[test]
    fn counterexample_marks_an_induced_rule_as_disputed() {
        let relations = vec![
            relation_record("causes", "a", "b", "e1"),
            relation_record("causes", "b", "c", "e2"),
            relation_record("causes", "a", "c", "e3"),
            relation_record("causes", "d", "e", "e4"),
            relation_record("causes", "e", "f", "e5"),
            relation_record("causes", "d", "f", "e6"),
            relation_record("not_causes", "a", "c", "counterexample"),
        ];
        let report = hypothesize_transitive_rules(&relations);
        let candidate = report
            .candidates
            .iter()
            .find(|item| item.relation == "causes")
            .unwrap();
        assert_eq!(candidate.status, RuleHypothesisStatus::Disputed);
        assert_eq!(candidate.counterexamples, 1);
        assert!(candidate
            .counterexample_evidence_ids
            .contains(&"counterexample".into()));
    }

    #[test]
    fn induction_respects_relation_and_path_budgets() {
        let relations = (0..=MAX_RULE_INDUCTION_RELATIONS)
            .map(|index| {
                relation_record(
                    "linked_to",
                    &format!("node-{index}"),
                    &format!("node-{}", index + 1),
                    &format!("e{index}"),
                )
            })
            .collect::<Vec<_>>();
        let report = hypothesize_transitive_rules(&relations);
        assert!(report.truncated);
    }

    #[test]
    fn repeated_paths_to_one_negative_closure_count_one_counterexample() {
        let relations = vec![
            relation_record("supports", "a", "b", "e1"),
            relation_record("supports", "b", "c", "e2"),
            relation_record("supports", "a", "c", "e3"),
            relation_record("supports", "a", "x", "e7"),
            relation_record("supports", "x", "c", "e8"),
            relation_record("supports", "d", "e", "e4"),
            relation_record("supports", "e", "f", "e5"),
            relation_record("supports", "d", "f", "e6"),
            relation_record("not_supports", "a", "c", "counterexample"),
        ];
        let report = hypothesize_transitive_rules(&relations);
        let candidate = report
            .candidates
            .iter()
            .find(|item| item.relation == "supports")
            .unwrap();
        assert_eq!(candidate.status, RuleHypothesisStatus::Disputed);
        assert_eq!(candidate.counterexamples, 1);
    }

    #[test]
    fn induction_budget_counts_paths_without_direct_closure_edges() {
        let mut relations = Vec::new();
        for index in 0..150 {
            relations.push(relation_record(
                &format!("relation_{index}"),
                "origin",
                "middle",
                &format!("first-{index}"),
            ));
        }
        for index in 0..150 {
            relations.push(relation_record(
                "step",
                "middle",
                &format!("destination-{index}"),
                &format!("second-{index}"),
            ));
        }

        let report = hypothesize_transitive_rules(&relations);
        assert!(report.truncated);
        assert!(report.candidates.is_empty());
    }

    #[test]
    fn unrelated_predicates_are_not_assumed_transitive() {
        let facts = vec![
            fact("causes", "smoke", "alarm", "e1"),
            fact("causes", "alarm", "evacuation", "e2"),
        ];
        let result = infer(&facts, &transitivity_rules(), InferenceConfig::default()).unwrap();
        assert!(result.derived_facts.is_empty());
    }

    #[test]
    fn conclusion_variables_must_be_bound_by_a_premise() {
        let invalid = HornRule {
            id: "unsafe_rule".into(),
            premises: vec![Atom::positive(
                "parent",
                vec![Term::Variable("x".into()), Term::Variable("y".into())],
            )],
            conclusion: Atom::positive(
                "ancestor",
                vec![Term::Variable("x".into()), Term::Variable("z".into())],
            ),
            confidence: 1.0,
            evidence_ids: Vec::new(),
        };
        assert_eq!(
            validate_rule(&invalid),
            Err(TheoryError::InvalidRule("unbound_conclusion_variable"))
        );
    }

    #[test]
    fn shared_variable_unification_supports_multi_premise_rules() {
        let rule = HornRule {
            id: "grandparent".into(),
            premises: vec![
                Atom::positive(
                    "parent",
                    vec![Term::Variable("x".into()), Term::Variable("y".into())],
                ),
                Atom::positive(
                    "parent",
                    vec![Term::Variable("y".into()), Term::Variable("z".into())],
                ),
            ],
            conclusion: Atom::positive(
                "grandparent",
                vec![Term::Variable("x".into()), Term::Variable("z".into())],
            ),
            confidence: 1.0,
            evidence_ids: Vec::new(),
        };
        let facts = vec![
            fact("parent", "a", "b", "e1"),
            fact("parent", "b", "c", "e2"),
        ];
        let result = infer(&facts, &[rule], InferenceConfig::default()).unwrap();
        assert!(result.derived_facts.iter().any(|item| {
            item.fact.atom
                == Atom::positive(
                    "grandparent",
                    vec![Term::Constant("a".into()), Term::Constant("c".into())],
                )
        }));
    }

    #[test]
    fn small_step_budget_is_reported_as_truncation() {
        let config = InferenceConfig {
            max_steps: 1,
            ..InferenceConfig::default()
        };
        let facts = vec![fact("is_a", "a", "b", "e1"), fact("is_a", "b", "c", "e2")];
        let result = infer(&facts, &transitivity_rules(), config).unwrap();
        assert!(result.truncated);
    }
}
