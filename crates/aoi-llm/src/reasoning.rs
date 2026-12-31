use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReasoningMode {
    Direct,
    Deliberate,
    Deep,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TaskClass {
    Simple,
    MultiPart,
    Programming,
    Mathematical,
    Planning,
    Conceptual,
    Analytical,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskAssessment {
    pub class: TaskClass,
    pub complexity: u8,
    pub mode: ReasoningMode,
    pub use_plan: bool,
    pub use_independent_review: bool,
    pub use_revision: bool,
    pub checks: Vec<String>,
}

pub fn assess_task(input: &str, preferred_mode: ReasoningMode) -> TaskAssessment {
    let lower = input.to_lowercase();
    let programming = [
        "code",
        "rust",
        "python",
        "typescript",
        "javascript",
        "debug",
        "compile",
        "実装",
        "コード",
        "プログラム",
        "エラー",
        "バグ",
        "設計",
    ]
    .iter()
    .any(|term| lower.contains(term));
    let mathematical = [
        "calculate",
        "equation",
        "proof",
        "theorem",
        "derivative",
        "integral",
        "計算",
        "方程式",
        "証明",
        "数学",
        "微分",
        "積分",
    ]
    .iter()
    .any(|term| lower.contains(term));
    let planning = [
        "plan",
        "roadmap",
        "strategy",
        "schedule",
        "architecture",
        "計画",
        "ロードマップ",
        "戦略",
        "手順",
        "アーキテクチャ",
    ]
    .iter()
    .any(|term| lower.contains(term));
    let conceptual = [
        "meaning",
        "why",
        "principle",
        "concept",
        "explain",
        "compare",
        "意味",
        "なぜ",
        "原理",
        "概念",
        "説明",
        "比較",
    ]
    .iter()
    .any(|term| lower.contains(term));
    let multi_part = [
        " and ",
        " also ",
        " additionally ",
        "first",
        "second",
        "さらに",
        "また",
        "加えて",
        "それぞれ",
        "全て",
        "すべて",
    ]
    .iter()
    .any(|term| lower.contains(term))
        || input
            .chars()
            .filter(|character| *character == '?' || *character == '？')
            .count()
            >= 2
        || input.lines().filter(|line| !line.trim().is_empty()).count() >= 4;

    let class = if programming {
        TaskClass::Programming
    } else if mathematical {
        TaskClass::Mathematical
    } else if planning {
        TaskClass::Planning
    } else if conceptual {
        TaskClass::Conceptual
    } else if multi_part {
        TaskClass::MultiPart
    } else {
        TaskClass::Simple
    };

    let length_score = (input.chars().count() / 180).min(3) as u8;
    let class_score = match class {
        TaskClass::Simple => 0,
        TaskClass::MultiPart | TaskClass::Conceptual => 1,
        TaskClass::Programming | TaskClass::Mathematical | TaskClass::Planning => 2,
        TaskClass::Analytical => 2,
    };
    let complexity = (length_score + class_score + u8::from(multi_part)).min(5);
    let mode = match preferred_mode {
        ReasoningMode::Deep => ReasoningMode::Deep,
        ReasoningMode::Deliberate if complexity > 0 => ReasoningMode::Deliberate,
        ReasoningMode::Deliberate => ReasoningMode::Direct,
        ReasoningMode::Direct => ReasoningMode::Direct,
    };
    let use_plan = mode != ReasoningMode::Direct;
    let use_independent_review = mode == ReasoningMode::Deep || complexity >= 3;
    let use_revision = use_independent_review;

    let mut checks = vec![
        "Cover every explicit requirement and constraint.".to_owned(),
        "Separate confirmed facts from assumptions and inferences.".to_owned(),
    ];
    if programming {
        checks
            .push("Check types, ownership, errors, boundary conditions and compatibility.".into());
        checks.push("Check security, resource bounds, concurrency and data integrity.".into());
    }
    if mathematical {
        checks
            .push("Verify units, transformations, intermediate values and limiting cases.".into());
    }
    if planning {
        checks.push("Check dependency order, resource assumptions and rollback paths.".into());
    }
    if conceptual {
        checks.push("Define key terms and distinguish analogy from mechanism.".into());
    }
    checks.push(
        "Do not claim tests, execution, sources or observations that were not actually available."
            .into(),
    );

    TaskAssessment {
        class,
        complexity,
        mode,
        use_plan,
        use_independent_review,
        use_revision,
        checks,
    }
}

pub fn planning_prompt(user_request: &str, assessment: &TaskAssessment) -> String {
    format!(
        "You are AOI's internal task planner. Convert the user request into a concise actionable specification. \
         Return only valid JSON with exactly these keys: summary (string), subproblems (array of 2 to 7 strings), assumptions (array of 0 to 5 strings), verification_checks (array of 2 to 7 strings), formal_checks (array of 0 to 4 structured propositional checks), and formal_proofs (array of 0 to 2 proof certificates), and formal_operations (array of 0 to 3 exact symbolic operations). Each formal check has name, premises (array of propositions), and conclusion (one proposition). Each formal proof has name, assumptions (array of proof formulas), and proof (a proof node). A polynomial operation has operation=polynomial_identity, name, left and right expression strings. A linear operation has operation=linear_equation, name and equation string. A finite constraint operation has operation=finite_constraints, name, domains (an object mapping variable names to arrays of typed values), and constraints (an array of finite-expression nodes). Finite values use type=bool/integer/text and value. Finite-expression nodes use op=literal with value, variable with name, add/subtract/multiply/equal/not_equal/less_than/less_equal/greater_than/greater_equal with left/right, and/or with operands, or not with operand. Capture requirements, constraints and dependencies. \
         Propositions use kind=atom/not/and/or/implies/iff with the corresponding symbol, operand, operands, antecedent/consequent, or left/right fields. Proof formulas use op=atom/true/false/not/and/or/implies/iff/eq/forall. A quantified formula uses domain=any or nat; for nat elimination, provide only a closed non-negative integer expression. Proof nodes use rule=assumption/true_intro/false_elim/contradiction/and_intro/and_elim_left/and_elim_right/implies_intro/implies_elim/iff_intro/iff_elim_forward/iff_elim_backward/or_intro_left/or_intro_right/or_elim/not_intro/eq_refl/eq_sym/eq_trans/arith_eq/forall_intro/forall_elim/induction/truth_table and only the fields required by that rule. Do not invent assumptions: a verified proof proves only its explicitly listed assumptions, not real-world truth. Only emit a proof when every premise and proof step is explicit; otherwise leave formal_proofs empty. \
         \
         Do not solve the task yet. Do not invent external evidence. Do not reveal hidden chain-of-thought.\n\
         Task class: {:?}; complexity: {}.\n\
         User request:\n{}",
        assessment.class, assessment.complexity, user_request
    )
}

pub fn analysis_prompt(user_request: &str, plan: &str, assessment: &TaskAssessment) -> String {
    format!(
        "You are AOI's primary reasoning process. Solve the requested task completely. \
         Follow every requirement and constraint. Use explicit intermediate results where useful, \
         but provide conclusions and concise justifications rather than private chain-of-thought. \
         Address edge cases, failure modes, security, performance and maintainability where relevant. \
         For formal_results in the task specification, treat entailed as implication from the listed premises only; not_entailed includes a counterexample; inconsistent_premises supports no conclusion. For formal_proof_results, only status=verified means the local proof kernel accepted every proof step from the explicitly listed assumptions; rejected means no proof was established. For formal_operation_results, use the recomputed detail and status from AOI; verified means an exact polynomial identity, solved means an exact linear or finite-domain solution, refuted means the proposed identity is false, and no_solution means the finite or linear system has no solution. Never treat symbolic premises as independently verified real-world facts. \
         Task class: {:?}.\n\
         Validation checklist:\n{}\n\
         Task specification:\n{}\n\
         User request:\n{}",
        assessment.class,
        assessment.checks.iter().map(|item| format!("- {item}")).collect::<Vec<_>>().join("\n"),
        plan,
        user_request
    )
}

pub fn review_prompt(user_request: &str, plan: &str, candidate: &str) -> String {
    format!(
        "You are AOI's independent review process. Review the proposed solution against the original \
         requirements. Search for concrete counterexamples, omissions, contradictions, incorrect claims, \
         edge cases, resource and security failures. Do not invent faults. Return a compact structured report \
         with verdict (accept/revise), issues, and specific corrections. Do not reveal private chain-of-thought.\n\
         Original user request:\n{}\n\
         Requirements:\n{}\n\
         Candidate solution:\n{}",
        user_request, plan, candidate
    )
}

pub fn synthesis_prompt(user_request: &str, plan: &str, candidate: &str, review: &str) -> String {
    format!(
        "You are AOI's final synthesis process. Produce the complete answer to the user's request. \
         Preserve all valid requirements. Apply only evidence-based corrections from the review. \
         If uncertainty remains, state it clearly; never pretend that a capability or test exists. \
         Do not include hidden chain-of-thought.\n\
         User request:\n{}\n\
         Requirements and plan:\n{}\n\
         Candidate:\n{}\n\
         Independent review:\n{}",
        user_request, plan, candidate, review
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn programming_and_multi_part_requests_trigger_deliberation() {
        let assessment = assess_task(
            "Rustで実装して。さらにテストとエラー処理も追加して。",
            ReasoningMode::Deep,
        );
        assert_eq!(assessment.class, TaskClass::Programming);
        assert!(assessment.use_plan);
        assert!(assessment.use_independent_review);
        assert!(assessment
            .checks
            .iter()
            .any(|item| item.contains("security")));
    }

    #[test]
    fn direct_mode_remains_direct() {
        let assessment = assess_task(
            "Explain the principle of a transformer architecture in detail.",
            ReasoningMode::Direct,
        );
        assert_eq!(assessment.mode, ReasoningMode::Direct);
        assert!(!assessment.use_plan);
    }

    #[test]
    fn checklist_is_nonempty_and_covers_truthfulness() {
        let assessment = assess_task("何が問題ですか？", ReasoningMode::Deliberate);
        assert!(!assessment.checks.is_empty());
        assert!(assessment
            .checks
            .iter()
            .any(|item| item.contains("Do not claim")));
    }
}
