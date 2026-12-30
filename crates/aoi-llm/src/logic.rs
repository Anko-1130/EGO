use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

pub const MAX_LOGIC_ATOMS: usize = 16;
pub const MAX_LOGIC_NODES: usize = 256;
pub const MAX_LOGIC_DEPTH: usize = 64;
pub const MAX_LOGIC_PREMISES: usize = 16;
pub const MAX_LOGIC_ARITY: usize = 16;

/// A bounded, explicit propositional formula. This is a symbolic representation,
/// not a natural-language parser and not evidence that an atom is factually true.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Proposition {
    Atom {
        symbol: String,
    },
    Not {
        operand: Box<Proposition>,
    },
    And {
        operands: Vec<Proposition>,
    },
    Or {
        operands: Vec<Proposition>,
    },
    Implies {
        antecedent: Box<Proposition>,
        consequent: Box<Proposition>,
    },
    Iff {
        left: Box<Proposition>,
        right: Box<Proposition>,
    },
}

impl Proposition {
    pub fn atom(symbol: impl Into<String>) -> Self {
        Self::Atom {
            symbol: symbol.into(),
        }
    }

    pub fn negation(operand: Proposition) -> Self {
        Self::Not {
            operand: Box::new(operand),
        }
    }

    pub fn conjunction(operands: Vec<Proposition>) -> Self {
        Self::And { operands }
    }

    pub fn disjunction(operands: Vec<Proposition>) -> Self {
        Self::Or { operands }
    }

    pub fn implies(antecedent: Proposition, consequent: Proposition) -> Self {
        Self::Implies {
            antecedent: Box::new(antecedent),
            consequent: Box::new(consequent),
        }
    }

    pub fn iff(left: Proposition, right: Proposition) -> Self {
        Self::Iff {
            left: Box::new(left),
            right: Box::new(right),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntailmentStatus {
    Entailed,
    NotEntailed,
    InconsistentPremises,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntailmentResult {
    pub status: EntailmentStatus,
    pub atoms: Vec<String>,
    pub assignments_examined: u32,
    /// A concrete assignment satisfying all premises while falsifying the
    /// conclusion. Present only when the premises do not entail the conclusion.
    pub counterexample: Option<BTreeMap<String, bool>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LogicError {
    EmptyAtom,
    InvalidAtom,
    InvalidArity,
    TooManyAtoms,
    TooManyNodes,
    TooDeep,
    TooManyPremises,
}

impl std::fmt::Display for LogicError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let message = match self {
            Self::EmptyAtom => "proposition atom is empty",
            Self::InvalidAtom => "proposition atom contains invalid text or exceeds its limit",
            Self::InvalidArity => "conjunction/disjunction arity is outside the supported range",
            Self::TooManyAtoms => "proposition set exceeds the atom limit",
            Self::TooManyNodes => "proposition set exceeds the node limit",
            Self::TooDeep => "proposition nesting exceeds the depth limit",
            Self::TooManyPremises => "premise count exceeds the supported limit",
        };
        formatter.write_str(message)
    }
}

impl std::error::Error for LogicError {}

/// Exhaustively test whether the premises entail the conclusion.
///
/// The evaluator enumerates at most 2^16 assignments. A NotEntailed result
/// includes a counterexample assignment. Inconsistent premises are reported
/// separately rather than being treated as a vacuous proof.
pub fn check_entailment(
    premises: &[Proposition],
    conclusion: &Proposition,
) -> Result<EntailmentResult, LogicError> {
    if premises.len() > MAX_LOGIC_PREMISES {
        return Err(LogicError::TooManyPremises);
    }

    let mut atoms = BTreeSet::new();
    let mut node_count = 0usize;
    for premise in premises {
        collect_atoms(premise, 0, &mut node_count, &mut atoms)?;
    }
    collect_atoms(conclusion, 0, &mut node_count, &mut atoms)?;
    if atoms.len() > MAX_LOGIC_ATOMS {
        return Err(LogicError::TooManyAtoms);
    }

    let atoms: Vec<String> = atoms.into_iter().collect();
    let assignment_count = 1usize << atoms.len();
    let mut assignment = BTreeMap::new();
    let mut consistent = false;

    for mask in 0..assignment_count {
        assignment.clear();
        for (index, atom) in atoms.iter().enumerate() {
            assignment.insert(atom.clone(), mask & (1usize << index) != 0);
        }

        if premises
            .iter()
            .all(|premise| evaluate(premise, &assignment))
        {
            consistent = true;
            if !evaluate(conclusion, &assignment) {
                return Ok(EntailmentResult {
                    status: EntailmentStatus::NotEntailed,
                    atoms,
                    assignments_examined: (mask + 1) as u32,
                    counterexample: Some(assignment),
                });
            }
        }
    }

    Ok(EntailmentResult {
        status: if consistent {
            EntailmentStatus::Entailed
        } else {
            EntailmentStatus::InconsistentPremises
        },
        atoms,
        assignments_examined: assignment_count as u32,
        counterexample: None,
    })
}

/// A proposition is a tautology exactly when it is entailed by no premises.
pub fn check_tautology(proposition: &Proposition) -> Result<bool, LogicError> {
    Ok(check_entailment(&[], proposition)?.status == EntailmentStatus::Entailed)
}

fn collect_atoms(
    proposition: &Proposition,
    depth: usize,
    node_count: &mut usize,
    atoms: &mut BTreeSet<String>,
) -> Result<(), LogicError> {
    if depth > MAX_LOGIC_DEPTH {
        return Err(LogicError::TooDeep);
    }
    *node_count = node_count.saturating_add(1);
    if *node_count > MAX_LOGIC_NODES {
        return Err(LogicError::TooManyNodes);
    }

    match proposition {
        Proposition::Atom { symbol } => {
            if symbol.trim().is_empty() {
                return Err(LogicError::EmptyAtom);
            }
            let invalid_symbol = symbol.len() > 64
                || symbol.trim() != symbol
                || symbol.chars().any(char::is_control);
            if invalid_symbol {
                return Err(LogicError::InvalidAtom);
            }
            atoms.insert(symbol.clone());
            if atoms.len() > MAX_LOGIC_ATOMS {
                return Err(LogicError::TooManyAtoms);
            }
        }
        Proposition::Not { operand } => {
            collect_atoms(operand, depth + 1, node_count, atoms)?;
        }
        Proposition::And { operands } | Proposition::Or { operands } => {
            if !(2..=MAX_LOGIC_ARITY).contains(&operands.len()) {
                return Err(LogicError::InvalidArity);
            }
            for operand in operands {
                collect_atoms(operand, depth + 1, node_count, atoms)?;
            }
        }
        Proposition::Implies {
            antecedent,
            consequent,
        } => {
            collect_atoms(antecedent, depth + 1, node_count, atoms)?;
            collect_atoms(consequent, depth + 1, node_count, atoms)?;
        }
        Proposition::Iff { left, right } => {
            collect_atoms(left, depth + 1, node_count, atoms)?;
            collect_atoms(right, depth + 1, node_count, atoms)?;
        }
    }
    Ok(())
}

fn evaluate(proposition: &Proposition, assignment: &BTreeMap<String, bool>) -> bool {
    match proposition {
        Proposition::Atom { symbol } => assignment.get(symbol).copied().unwrap_or(false),
        Proposition::Not { operand } => !evaluate(operand, assignment),
        Proposition::And { operands } => {
            operands.iter().all(|operand| evaluate(operand, assignment))
        }
        Proposition::Or { operands } => {
            operands.iter().any(|operand| evaluate(operand, assignment))
        }
        Proposition::Implies {
            antecedent,
            consequent,
        } => !evaluate(antecedent, assignment) || evaluate(consequent, assignment),
        Proposition::Iff { left, right } => {
            evaluate(left, assignment) == evaluate(right, assignment)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atom(name: &str) -> Proposition {
        Proposition::atom(name)
    }

    #[test]
    fn modus_ponens_is_proved_by_exhaustive_truth_table() {
        let p = atom("P");
        let q = atom("Q");
        let result =
            check_entailment(&[Proposition::implies(p.clone(), q.clone()), p], &q).unwrap();
        assert_eq!(result.status, EntailmentStatus::Entailed);
        assert_eq!(result.atoms, vec!["P", "Q"]);
        assert_eq!(result.assignments_examined, 4);
        assert!(result.counterexample.is_none());
    }

    #[test]
    fn failed_entailment_returns_a_reproducible_counterexample() {
        let p = atom("P");
        let q = atom("Q");
        let result = check_entailment(&[Proposition::implies(p, q.clone())], &q).unwrap();
        assert_eq!(result.status, EntailmentStatus::NotEntailed);
        let witness = result.counterexample.unwrap();
        assert_eq!(witness.get("P"), Some(&false));
        assert_eq!(witness.get("Q"), Some(&false));
    }

    #[test]
    fn inconsistent_premises_are_not_reported_as_a_proof() {
        let p = atom("P");
        let result = check_entailment(&[p.clone(), Proposition::negation(p)], &atom("Q")).unwrap();
        assert_eq!(result.status, EntailmentStatus::InconsistentPremises);
        assert!(result.counterexample.is_none());
    }

    #[test]
    fn tautology_and_equivalence_are_evaluated_correctly() {
        let p = atom("P");
        let tautology = Proposition::disjunction(vec![p.clone(), Proposition::negation(p.clone())]);
        assert!(check_tautology(&tautology).unwrap());
        assert!(check_tautology(&Proposition::iff(p.clone(), p)).unwrap());
        assert!(!check_tautology(&atom("R")).unwrap());
    }

    #[test]
    fn conjunction_disjunction_and_nested_implication_are_compositional() {
        let p = atom("P");
        let q = atom("Q");
        let r = atom("R");
        let premises = [
            Proposition::conjunction(vec![p.clone(), q.clone()]),
            Proposition::implies(q, r.clone()),
        ];
        let result = check_entailment(&premises, &r).unwrap();
        assert_eq!(result.status, EntailmentStatus::Entailed);
    }

    #[test]
    fn formula_limits_reject_adversarial_or_accidental_growth() {
        let too_many_atoms: Vec<_> = (0..=MAX_LOGIC_ATOMS)
            .map(|index| atom(&format!("P{index}")))
            .collect();
        let expression = Proposition::conjunction(vec![
            Proposition::conjunction(too_many_atoms[..8].to_vec()),
            Proposition::conjunction(too_many_atoms[8..].to_vec()),
        ]);
        assert_eq!(
            check_entailment(&[], &expression),
            Err(LogicError::TooManyAtoms)
        );

        assert_eq!(
            check_entailment(&[], &Proposition::conjunction(vec![atom("P")])),
            Err(LogicError::InvalidArity)
        );

        let mut deep = atom("P");
        for _ in 0..=MAX_LOGIC_DEPTH {
            deep = Proposition::negation(deep);
        }
        assert_eq!(check_entailment(&[], &deep), Err(LogicError::TooDeep));
    }

    #[test]
    fn malformed_atom_and_unknown_symbol_do_not_silently_pass() {
        assert_eq!(
            check_entailment(&[], &atom(" P")),
            Err(LogicError::InvalidAtom)
        );
        assert_eq!(
            check_entailment(&[], &Proposition::atom("")),
            Err(LogicError::EmptyAtom)
        );
    }

    #[test]
    fn truth_table_order_and_counterexample_are_deterministic() {
        let result = check_entailment(&[atom("Z")], &atom("A")).unwrap();
        assert_eq!(result.atoms, vec!["A", "Z"]);
        assert_eq!(
            result.counterexample.unwrap(),
            BTreeMap::from([("A".into(), false), ("Z".into(), true)])
        );
    }
}
