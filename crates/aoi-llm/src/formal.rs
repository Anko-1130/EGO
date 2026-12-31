use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::logic::{check_tautology, LogicError, Proposition};

pub const MAX_POLYNOMIAL_INPUT_BYTES: usize = 512;
pub const MAX_POLYNOMIAL_TERMS: usize = 256;
pub const MAX_TERM_EXPONENT: u32 = 12;
pub const MAX_PROOF_DEPTH: usize = 64;
pub const MAX_PROOF_NODES: usize = 512;
pub const MAX_FORMULA_DEPTH: usize = 64;
pub const MAX_FORMULA_NODES: usize = 256;
pub const MAX_PROOF_ASSUMPTIONS: usize = 32;
pub const MAX_FINITE_VARIABLES: usize = 16;
pub const MAX_FINITE_DOMAIN_SIZE: usize = 64;
pub const MAX_FINITE_SEARCH_STATES: usize = 1_000_000;
pub const MAX_FINITE_EVALUATION_STEPS: usize = 5_000_000;
pub const MAX_FINITE_RETURNED_SOLUTIONS: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormalError {
    InvalidExpression,
    UnsupportedExpression,
    DivisionByZero,
    ExponentLimit,
    PolynomialTermLimit,
    NumericOverflow,
    InvalidEquation,
    NotSingleVariable,
    NonLinearEquation,
    InvalidFormula,
    InvalidProof,
    ProofRuleMismatch,
    FormulaMismatch,
    ProofBudgetExceeded,
    InvalidFiniteDomain,
    InvalidConstraint,
    SearchBudgetExceeded,
    Logic(LogicError),
}

impl std::fmt::Display for FormalError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Logic(error) => write!(formatter, "propositional logic error: {error}"),
            other => write!(formatter, "{other:?}"),
        }
    }
}

impl std::error::Error for FormalError {}

impl From<LogicError> for FormalError {
    fn from(value: LogicError) -> Self {
        Self::Logic(value)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Rational {
    numerator: i128,
    denominator: i128,
}

impl Rational {
    const ZERO: Self = Self {
        numerator: 0,
        denominator: 1,
    };
    const ONE: Self = Self {
        numerator: 1,
        denominator: 1,
    };

    fn new(mut numerator: i128, mut denominator: i128) -> Result<Self, FormalError> {
        if denominator == 0 {
            return Err(FormalError::DivisionByZero);
        }
        if denominator < 0 {
            numerator = numerator
                .checked_neg()
                .ok_or(FormalError::NumericOverflow)?;
            denominator = denominator
                .checked_neg()
                .ok_or(FormalError::NumericOverflow)?;
        }
        let divisor = gcd(numerator.unsigned_abs(), denominator as u128);
        let divisor = i128::try_from(divisor).map_err(|_| FormalError::NumericOverflow)?;
        let result = Self {
            numerator: numerator / divisor,
            denominator: denominator / divisor,
        };
        if result.numerator.unsigned_abs() > 1_000_000_000_000_000_000
            || result.denominator > 1_000_000_000_000
        {
            return Err(FormalError::NumericOverflow);
        }
        Ok(result)
    }

    fn checked_add(self, other: Self) -> Result<Self, FormalError> {
        let common = gcd(self.denominator as u128, other.denominator as u128) as i128;
        let left_factor = other.denominator / common;
        let right_factor = self.denominator / common;
        let left = self
            .numerator
            .checked_mul(left_factor)
            .ok_or(FormalError::NumericOverflow)?;
        let right = other
            .numerator
            .checked_mul(right_factor)
            .ok_or(FormalError::NumericOverflow)?;
        let numerator = left
            .checked_add(right)
            .ok_or(FormalError::NumericOverflow)?;
        let denominator = self
            .denominator
            .checked_mul(left_factor)
            .ok_or(FormalError::NumericOverflow)?;
        Self::new(numerator, denominator)
    }

    fn checked_neg(self) -> Result<Self, FormalError> {
        Self::new(
            self.numerator
                .checked_neg()
                .ok_or(FormalError::NumericOverflow)?,
            self.denominator,
        )
    }

    fn checked_mul(self, other: Self) -> Result<Self, FormalError> {
        let left_cancel = gcd(self.numerator.unsigned_abs(), other.denominator as u128) as i128;
        let right_cancel = gcd(other.numerator.unsigned_abs(), self.denominator as u128) as i128;
        let numerator = (self.numerator / left_cancel)
            .checked_mul(other.numerator / right_cancel)
            .ok_or(FormalError::NumericOverflow)?;
        let denominator = (self.denominator / right_cancel)
            .checked_mul(other.denominator / left_cancel)
            .ok_or(FormalError::NumericOverflow)?;
        Self::new(numerator, denominator)
    }

    fn checked_div(self, other: Self) -> Result<Self, FormalError> {
        if other.numerator == 0 {
            return Err(FormalError::DivisionByZero);
        }
        self.checked_mul(Self::new(other.denominator, other.numerator)?)
    }

    fn is_zero(self) -> bool {
        self.numerator == 0
    }

    fn format(self) -> String {
        if self.denominator == 1 {
            self.numerator.to_string()
        } else {
            format!("{}/{}", self.numerator, self.denominator)
        }
    }
}

fn gcd(mut left: u128, mut right: u128) -> u128 {
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left.max(1)
}

type Monomial = Vec<(String, u32)>;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct Polynomial(BTreeMap<Monomial, Rational>);

impl Polynomial {
    fn constant(value: i128) -> Result<Self, FormalError> {
        let mut terms = BTreeMap::new();
        let coefficient = Rational::new(value, 1)?;
        if !coefficient.is_zero() {
            terms.insert(Vec::new(), coefficient);
        }
        Ok(Self(terms))
    }

    fn variable(name: String) -> Self {
        Self(BTreeMap::from([(vec![(name, 1)], Rational::ONE)]))
    }

    fn add(&self, other: &Self, sign: i8) -> Result<Self, FormalError> {
        let mut terms = self.0.clone();
        for (monomial, coefficient) in &other.0 {
            let adjustment = if sign < 0 {
                coefficient.checked_neg()?
            } else {
                *coefficient
            };
            let combined = terms
                .get(monomial)
                .copied()
                .unwrap_or(Rational::ZERO)
                .checked_add(adjustment)?;
            if combined.is_zero() {
                terms.remove(monomial);
            } else {
                terms.insert(monomial.clone(), combined);
            }
        }
        if terms.len() > MAX_POLYNOMIAL_TERMS {
            return Err(FormalError::PolynomialTermLimit);
        }
        Ok(Self(terms))
    }

    fn multiply(&self, other: &Self) -> Result<Self, FormalError> {
        let mut terms: BTreeMap<Monomial, Rational> = BTreeMap::new();
        for (left_monomial, left_coefficient) in &self.0 {
            for (right_monomial, right_coefficient) in &other.0 {
                let mut powers: BTreeMap<String, u32> = BTreeMap::new();
                for (name, exponent) in left_monomial.iter().chain(right_monomial.iter()) {
                    let entry = powers.entry(name.clone()).or_default();
                    *entry = entry
                        .checked_add(*exponent)
                        .ok_or(FormalError::ExponentLimit)?;
                    if *entry > MAX_TERM_EXPONENT {
                        return Err(FormalError::ExponentLimit);
                    }
                }
                let monomial: Monomial = powers.into_iter().collect();
                let product = left_coefficient.checked_mul(*right_coefficient)?;
                let combined = terms
                    .get(&monomial)
                    .copied()
                    .unwrap_or(Rational::ZERO)
                    .checked_add(product)?;
                if combined.is_zero() {
                    terms.remove(&monomial);
                } else {
                    terms.insert(monomial, combined);
                }
                if terms.len() > MAX_POLYNOMIAL_TERMS {
                    return Err(FormalError::PolynomialTermLimit);
                }
            }
        }
        Ok(Self(terms))
    }

    fn scale(&self, scalar: Rational) -> Result<Self, FormalError> {
        let mut terms = BTreeMap::new();
        for (monomial, coefficient) in &self.0 {
            let value = coefficient.checked_mul(scalar)?;
            if !value.is_zero() {
                terms.insert(monomial.clone(), value);
            }
        }
        Ok(Self(terms))
    }

    fn power(&self, exponent: u32) -> Result<Self, FormalError> {
        if exponent > MAX_TERM_EXPONENT {
            return Err(FormalError::ExponentLimit);
        }
        let mut result = Self::constant(1)?;
        for _ in 0..exponent {
            result = result.multiply(self)?;
        }
        Ok(result)
    }

    fn constant_value(&self) -> Option<Rational> {
        if self.0.is_empty() {
            Some(Rational::ZERO)
        } else if self.0.len() == 1 {
            self.0.get(&Vec::new()).copied()
        } else {
            None
        }
    }

    fn variables(&self) -> BTreeSet<String> {
        self.0
            .keys()
            .flat_map(|monomial| monomial.iter().map(|(name, _)| name.clone()))
            .collect()
    }

    fn total_degree(monomial: &Monomial) -> u32 {
        monomial.iter().map(|(_, exponent)| *exponent).sum()
    }

    fn canonical_equation(mut self) -> Self {
        if let Some((_, first)) = self.0.iter().next() {
            if first.numerator < 0 {
                if let Ok(negative_one) = Rational::new(-1, 1) {
                    if let Ok(negated) = self.scale(negative_one) {
                        self = negated;
                    }
                }
            }
        }
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ExprToken {
    Number(i128),
    Name(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LeftParen,
    RightParen,
    End,
}

fn tokenize_expression(input: &str) -> Result<Vec<ExprToken>, FormalError> {
    if input.trim().is_empty() || input.len() > MAX_POLYNOMIAL_INPUT_BYTES {
        return Err(FormalError::InvalidExpression);
    }
    let bytes = input.as_bytes();
    let mut position = 0;
    let mut tokens = Vec::new();
    while position < bytes.len() {
        let byte = bytes[position];
        if byte.is_ascii_whitespace() {
            position += 1;
            continue;
        }
        if byte.is_ascii_digit() {
            let start = position;
            while position < bytes.len() && bytes[position].is_ascii_digit() {
                position += 1;
            }
            let number = input[start..position]
                .parse::<i128>()
                .map_err(|_| FormalError::NumericOverflow)?;
            tokens.push(ExprToken::Number(number));
        } else if byte.is_ascii_alphabetic() || byte == b'_' {
            let start = position;
            position += 1;
            while position < bytes.len()
                && (bytes[position].is_ascii_alphanumeric() || bytes[position] == b'_')
            {
                position += 1;
            }
            let name = &input[start..position];
            if name.len() > 64 {
                return Err(FormalError::InvalidExpression);
            }
            tokens.push(ExprToken::Name(name.to_owned()));
        } else {
            position += 1;
            tokens.push(match byte {
                b'+' => ExprToken::Plus,
                b'-' => ExprToken::Minus,
                b'*' => ExprToken::Star,
                b'/' => ExprToken::Slash,
                b'^' => ExprToken::Caret,
                b'(' => ExprToken::LeftParen,
                b')' => ExprToken::RightParen,
                _ => return Err(FormalError::UnsupportedExpression),
            });
        }
        if tokens.len() > 160 {
            return Err(FormalError::PolynomialTermLimit);
        }
    }
    tokens.push(ExprToken::End);
    Ok(tokens)
}

struct PolynomialParser {
    tokens: Vec<ExprToken>,
    position: usize,
}

impl PolynomialParser {
    fn new(input: &str) -> Result<Self, FormalError> {
        Ok(Self {
            tokens: tokenize_expression(input)?,
            position: 0,
        })
    }

    fn current(&self) -> &ExprToken {
        &self.tokens[self.position]
    }

    fn advance(&mut self) -> ExprToken {
        let token = self.tokens[self.position].clone();
        self.position += 1;
        token
    }

    fn parse(mut self) -> Result<Polynomial, FormalError> {
        let value = self.parse_sum()?;
        if self.current() != &ExprToken::End {
            return Err(FormalError::InvalidExpression);
        }
        Ok(value)
    }

    fn parse_sum(&mut self) -> Result<Polynomial, FormalError> {
        let mut result = self.parse_product()?;
        loop {
            match self.current() {
                ExprToken::Plus => {
                    self.advance();
                    result = result.add(&self.parse_product()?, 1)?;
                }
                ExprToken::Minus => {
                    self.advance();
                    result = result.add(&self.parse_product()?, -1)?;
                }
                _ => return Ok(result),
            }
        }
    }

    fn parse_product(&mut self) -> Result<Polynomial, FormalError> {
        let mut result = self.parse_unary()?;
        loop {
            match self.current() {
                ExprToken::Star => {
                    self.advance();
                    result = result.multiply(&self.parse_unary()?)?;
                }
                ExprToken::Slash => {
                    self.advance();
                    let divisor = self
                        .parse_unary()?
                        .constant_value()
                        .ok_or(FormalError::UnsupportedExpression)?;
                    if divisor.is_zero() {
                        return Err(FormalError::DivisionByZero);
                    }
                    result = result.scale(Rational::ONE.checked_div(divisor)?)?;
                }
                _ => return Ok(result),
            }
        }
    }

    fn parse_unary(&mut self) -> Result<Polynomial, FormalError> {
        match self.current() {
            ExprToken::Plus => {
                self.advance();
                self.parse_unary()
            }
            ExprToken::Minus => {
                self.advance();
                self.parse_unary()?.scale(Rational::new(-1, 1)?)
            }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> Result<Polynomial, FormalError> {
        let base = self.parse_primary()?;
        if self.current() == &ExprToken::Caret {
            self.advance();
            let exponent = match self.advance() {
                ExprToken::Number(value) if value >= 0 => {
                    u32::try_from(value).map_err(|_| FormalError::ExponentLimit)?
                }
                _ => return Err(FormalError::UnsupportedExpression),
            };
            base.power(exponent)
        } else {
            Ok(base)
        }
    }

    fn parse_primary(&mut self) -> Result<Polynomial, FormalError> {
        match self.advance() {
            ExprToken::Number(value) => Polynomial::constant(value),
            ExprToken::Name(name) => Ok(Polynomial::variable(name)),
            ExprToken::LeftParen => {
                let value = self.parse_sum()?;
                if self.advance() != ExprToken::RightParen {
                    return Err(FormalError::InvalidExpression);
                }
                Ok(value)
            }
            _ => Err(FormalError::InvalidExpression),
        }
    }
}

fn parse_polynomial(expression: &str) -> Result<Polynomial, FormalError> {
    PolynomialParser::new(expression)?.parse()
}

fn polynomial_difference(left: &str, right: &str) -> Result<Polynomial, FormalError> {
    parse_polynomial(left)?.add(&parse_polynomial(right)?, -1)
}

fn expression_variables(expression: &str) -> Result<BTreeSet<String>, FormalError> {
    Ok(tokenize_expression(expression)?
        .into_iter()
        .filter_map(|token| match token {
            ExprToken::Name(name) => Some(name),
            _ => None,
        })
        .collect())
}

pub fn prove_polynomial_identity(
    left: &str,
    right: &str,
) -> Result<PolynomialIdentityResult, FormalError> {
    let difference = polynomial_difference(left, right)?;
    Ok(PolynomialIdentityResult {
        valid: difference.0.is_empty(),
        difference_terms: difference.0.len(),
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolynomialIdentityResult {
    pub valid: bool,
    pub difference_terms: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinearEquationStatus {
    Solved,
    Identity,
    NoSolution,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinearEquationResult {
    pub status: LinearEquationStatus,
    pub variable: Option<String>,
    pub exact_value: Option<String>,
    pub coefficient: Option<String>,
    pub constant: Option<String>,
    pub method: String,
}

pub fn solve_linear_equation(equation: &str) -> Result<LinearEquationResult, FormalError> {
    if equation.len() > MAX_POLYNOMIAL_INPUT_BYTES {
        return Err(FormalError::InvalidEquation);
    }
    let mut equals = equation.match_indices('=');
    let (index, _) = equals.next().ok_or(FormalError::InvalidEquation)?;
    if equals.next().is_some()
        || equation.as_bytes().get(index.wrapping_sub(1)) == Some(&b'<')
        || equation.as_bytes().get(index.wrapping_sub(1)) == Some(&b'>')
        || equation.as_bytes().get(index.wrapping_sub(1)) == Some(&b'!')
        || equation.as_bytes().get(index + 1) == Some(&b'=')
    {
        return Err(FormalError::InvalidEquation);
    }
    let (left, right_with_equals) = equation.split_at(index);
    let right = &right_with_equals[1..];
    if left.trim().is_empty() || right.trim().is_empty() {
        return Err(FormalError::InvalidEquation);
    }

    let left_polynomial = parse_polynomial(left.trim())?;
    let right_polynomial = parse_polynomial(right.trim())?;
    let mut variables = left_polynomial.variables();
    variables.extend(right_polynomial.variables());
    let difference = left_polynomial.add(&right_polynomial, -1)?;
    if variables.len() != 1 {
        return Err(FormalError::NotSingleVariable);
    }
    let variable = variables
        .into_iter()
        .next()
        .ok_or(FormalError::NotSingleVariable)?;
    if difference.0.keys().any(|monomial| {
        monomial.iter().any(|(name, _)| name != &variable) || Polynomial::total_degree(monomial) > 1
    }) {
        return Err(FormalError::NonLinearEquation);
    }

    let coefficient = difference
        .0
        .get(&vec![(variable.clone(), 1)])
        .copied()
        .unwrap_or(Rational::ZERO);
    let constant = difference
        .0
        .get(&Vec::new())
        .copied()
        .unwrap_or(Rational::ZERO);

    if coefficient.is_zero() {
        return Ok(LinearEquationResult {
            status: if constant.is_zero() {
                LinearEquationStatus::Identity
            } else {
                LinearEquationStatus::NoSolution
            },
            variable: Some(variable),
            exact_value: None,
            coefficient: Some(coefficient.format()),
            constant: Some(constant.format()),
            method: "exact_rational_polynomial_analysis".into(),
        });
    }

    let solution = constant.checked_neg()?.checked_div(coefficient)?;
    let certificate = coefficient.checked_mul(solution)?.checked_add(constant)?;
    if !certificate.is_zero() {
        return Err(FormalError::FormulaMismatch);
    }
    Ok(LinearEquationResult {
        status: LinearEquationStatus::Solved,
        variable: Some(variable),
        exact_value: Some(solution.format()),
        coefficient: Some(coefficient.format()),
        constant: Some(constant.format()),
        method: "exact_rational_polynomial_analysis".into(),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantifierDomain {
    Any,
    Nat,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProofFormula {
    Atom {
        name: String,
        #[serde(default)]
        args: Vec<String>,
    },
    True,
    False,
    Not {
        arg: Box<ProofFormula>,
    },
    And {
        args: Vec<ProofFormula>,
    },
    Or {
        args: Vec<ProofFormula>,
    },
    Implies {
        left: Box<ProofFormula>,
        right: Box<ProofFormula>,
    },
    Iff {
        left: Box<ProofFormula>,
        right: Box<ProofFormula>,
    },
    Eq {
        left: String,
        right: String,
    },
    ForAll {
        var: String,
        domain: QuantifierDomain,
        body: Box<ProofFormula>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "rule", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProofNode {
    Assumption {
        formula: ProofFormula,
    },
    TrueIntro,
    FalseElim {
        proof: Box<ProofNode>,
        conclusion: ProofFormula,
    },
    Contradiction {
        left: Box<ProofNode>,
        right: Box<ProofNode>,
    },
    AndIntro {
        left: Box<ProofNode>,
        right: Box<ProofNode>,
    },
    AndElimLeft {
        proof: Box<ProofNode>,
    },
    AndElimRight {
        proof: Box<ProofNode>,
    },
    ImpliesIntro {
        assumption: ProofFormula,
        proof: Box<ProofNode>,
    },
    ImpliesElim {
        implication: Box<ProofNode>,
        argument: Box<ProofNode>,
    },
    IffIntro {
        forward: Box<ProofNode>,
        backward: Box<ProofNode>,
    },
    IffElimForward {
        equivalence: Box<ProofNode>,
        argument: Box<ProofNode>,
    },
    IffElimBackward {
        equivalence: Box<ProofNode>,
        argument: Box<ProofNode>,
    },
    OrIntroLeft {
        proof: Box<ProofNode>,
        other: ProofFormula,
    },
    OrIntroRight {
        proof: Box<ProofNode>,
        other: ProofFormula,
    },
    OrElim {
        disjunction: Box<ProofNode>,
        left_case: Box<ProofNode>,
        right_case: Box<ProofNode>,
    },
    NotIntro {
        assumption: ProofFormula,
        proof: Box<ProofNode>,
    },
    EqRefl {
        term: String,
    },
    EqSym {
        proof: Box<ProofNode>,
    },
    EqTrans {
        first: Box<ProofNode>,
        second: Box<ProofNode>,
    },
    ArithEq {
        formula: ProofFormula,
    },
    ForallIntro {
        variable: String,
        domain: QuantifierDomain,
        proof: Box<ProofNode>,
    },
    ForallElim {
        proof: Box<ProofNode>,
        term: String,
    },
    Induction {
        formula: ProofFormula,
        base: Box<ProofNode>,
        step: Box<ProofNode>,
    },
    TruthTable {
        proposition: Proposition,
    },
}

impl ProofNode {
    fn rule_name(&self) -> &'static str {
        match self {
            Self::Assumption { .. } => "assumption",
            Self::TrueIntro => "true_intro",
            Self::FalseElim { .. } => "false_elim",
            Self::Contradiction { .. } => "contradiction",
            Self::AndIntro { .. } => "and_intro",
            Self::AndElimLeft { .. } => "and_elim_left",
            Self::AndElimRight { .. } => "and_elim_right",
            Self::ImpliesIntro { .. } => "implies_intro",
            Self::ImpliesElim { .. } => "implies_elim",
            Self::IffIntro { .. } => "iff_intro",
            Self::IffElimForward { .. } => "iff_elim_forward",
            Self::IffElimBackward { .. } => "iff_elim_backward",
            Self::OrIntroLeft { .. } => "or_intro_left",
            Self::OrIntroRight { .. } => "or_intro_right",
            Self::OrElim { .. } => "or_elim",
            Self::NotIntro { .. } => "not_intro",
            Self::EqRefl { .. } => "eq_refl",
            Self::EqSym { .. } => "eq_sym",
            Self::EqTrans { .. } => "eq_trans",
            Self::ArithEq { .. } => "arith_eq",
            Self::ForallIntro { .. } => "forall_intro",
            Self::ForallElim { .. } => "forall_elim",
            Self::Induction { .. } => "induction",
            Self::TruthTable { .. } => "truth_table",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProofTraceEntry {
    pub step: u32,
    pub rule: String,
    pub conclusion: ProofFormula,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProofVerification {
    pub valid: bool,
    pub conclusion: ProofFormula,
    pub checked_steps: u32,
    pub proof_trace: Vec<ProofTraceEntry>,
    pub checker: String,
}

struct ProofState {
    checked_steps: u32,
    proof_trace: Vec<ProofTraceEntry>,
}

pub fn verify_proof(
    proof: &ProofNode,
    assumptions: &[ProofFormula],
) -> Result<ProofVerification, FormalError> {
    if assumptions.len() > MAX_PROOF_ASSUMPTIONS {
        return Err(FormalError::ProofBudgetExceeded);
    }
    for assumption in assumptions {
        validate_formula(assumption)?;
    }
    let mut state = ProofState {
        checked_steps: 0,
        proof_trace: Vec::new(),
    };
    let conclusion = check_proof_node(proof, assumptions, 0, &mut state)?;
    Ok(ProofVerification {
        valid: true,
        conclusion,
        checked_steps: state.checked_steps,
        proof_trace: state.proof_trace,
        checker: "AOI_FORMAL_KERNEL_V1".into(),
    })
}

fn check_proof_node(
    proof: &ProofNode,
    assumptions: &[ProofFormula],
    depth: usize,
    state: &mut ProofState,
) -> Result<ProofFormula, FormalError> {
    if depth > MAX_PROOF_DEPTH {
        return Err(FormalError::ProofBudgetExceeded);
    }
    state.checked_steps = state
        .checked_steps
        .checked_add(1)
        .ok_or(FormalError::ProofBudgetExceeded)?;
    if state.checked_steps as usize > MAX_PROOF_NODES {
        return Err(FormalError::ProofBudgetExceeded);
    }

    let result = match proof {
        ProofNode::Assumption { formula } => {
            validate_formula(formula)?;
            if !assumptions
                .iter()
                .any(|item| formulas_equivalent(item, formula).unwrap_or(false))
            {
                return Err(FormalError::FormulaMismatch);
            }
            formula.clone()
        }
        ProofNode::TrueIntro => ProofFormula::True,
        ProofNode::FalseElim { proof, conclusion } => {
            let premise = check_proof_node(proof, assumptions, depth + 1, state)?;
            if premise != ProofFormula::False {
                return Err(FormalError::ProofRuleMismatch);
            }
            validate_formula(conclusion)?;
            conclusion.clone()
        }
        ProofNode::Contradiction { left, right } => {
            let left = check_proof_node(left, assumptions, depth + 1, state)?;
            let right = check_proof_node(right, assumptions, depth + 1, state)?;
            if !is_negation_pair(&left, &right)? {
                return Err(FormalError::ProofRuleMismatch);
            }
            ProofFormula::False
        }
        ProofNode::AndIntro { left, right } => {
            let left = check_proof_node(left, assumptions, depth + 1, state)?;
            let right = check_proof_node(right, assumptions, depth + 1, state)?;
            ProofFormula::And {
                args: vec![left, right],
            }
        }
        ProofNode::AndElimLeft { proof } => {
            let premise = check_proof_node(proof, assumptions, depth + 1, state)?;
            if let ProofFormula::And { args } = premise {
                if args.len() != 2 {
                    return Err(FormalError::ProofRuleMismatch);
                }
                args[0].clone()
            } else {
                return Err(FormalError::ProofRuleMismatch);
            }
        }
        ProofNode::AndElimRight { proof } => {
            let premise = check_proof_node(proof, assumptions, depth + 1, state)?;
            if let ProofFormula::And { args } = premise {
                if args.len() != 2 {
                    return Err(FormalError::ProofRuleMismatch);
                }
                args[1].clone()
            } else {
                return Err(FormalError::ProofRuleMismatch);
            }
        }
        ProofNode::ImpliesIntro { assumption, proof } => {
            validate_formula(assumption)?;
            let mut context = assumptions.to_vec();
            context.push(assumption.clone());
            let conclusion = check_proof_node(proof, &context, depth + 1, state)?;
            ProofFormula::Implies {
                left: Box::new(assumption.clone()),
                right: Box::new(conclusion),
            }
        }
        ProofNode::ImpliesElim {
            implication,
            argument,
        } => {
            let implication = check_proof_node(implication, assumptions, depth + 1, state)?;
            let argument = check_proof_node(argument, assumptions, depth + 1, state)?;
            if let ProofFormula::Implies { left, right } = implication {
                if !formulas_equivalent(&left, &argument)? {
                    return Err(FormalError::ProofRuleMismatch);
                }
                *right
            } else {
                return Err(FormalError::ProofRuleMismatch);
            }
        }
        ProofNode::IffIntro { forward, backward } => {
            let forward = check_proof_node(forward, assumptions, depth + 1, state)?;
            let backward = check_proof_node(backward, assumptions, depth + 1, state)?;
            let (
                ProofFormula::Implies {
                    left: forward_left,
                    right: forward_right,
                },
                ProofFormula::Implies {
                    left: backward_left,
                    right: backward_right,
                },
            ) = (forward, backward)
            else {
                return Err(FormalError::ProofRuleMismatch);
            };
            if !formulas_equivalent(&forward_left, &backward_right)?
                || !formulas_equivalent(&forward_right, &backward_left)?
            {
                return Err(FormalError::ProofRuleMismatch);
            }
            ProofFormula::Iff {
                left: forward_left,
                right: forward_right,
            }
        }
        ProofNode::IffElimForward {
            equivalence,
            argument,
        } => {
            let equivalence = check_proof_node(equivalence, assumptions, depth + 1, state)?;
            let argument = check_proof_node(argument, assumptions, depth + 1, state)?;
            if let ProofFormula::Iff { left, right } = equivalence {
                if !formulas_equivalent(&left, &argument)? {
                    return Err(FormalError::ProofRuleMismatch);
                }
                *right
            } else {
                return Err(FormalError::ProofRuleMismatch);
            }
        }
        ProofNode::IffElimBackward {
            equivalence,
            argument,
        } => {
            let equivalence = check_proof_node(equivalence, assumptions, depth + 1, state)?;
            let argument = check_proof_node(argument, assumptions, depth + 1, state)?;
            if let ProofFormula::Iff { left, right } = equivalence {
                if !formulas_equivalent(&right, &argument)? {
                    return Err(FormalError::ProofRuleMismatch);
                }
                *left
            } else {
                return Err(FormalError::ProofRuleMismatch);
            }
        }
        ProofNode::OrIntroLeft { proof, other } => {
            let premise = check_proof_node(proof, assumptions, depth + 1, state)?;
            validate_formula(other)?;
            ProofFormula::Or {
                args: vec![premise, other.clone()],
            }
        }
        ProofNode::OrIntroRight { proof, other } => {
            let premise = check_proof_node(proof, assumptions, depth + 1, state)?;
            validate_formula(other)?;
            ProofFormula::Or {
                args: vec![other.clone(), premise],
            }
        }
        ProofNode::OrElim {
            disjunction,
            left_case,
            right_case,
        } => {
            let disjunction = check_proof_node(disjunction, assumptions, depth + 1, state)?;
            let ProofFormula::Or { args } = disjunction else {
                return Err(FormalError::ProofRuleMismatch);
            };
            if args.len() != 2 {
                return Err(FormalError::ProofRuleMismatch);
            }
            let mut left_context = assumptions.to_vec();
            left_context.push(args[0].clone());
            let left_result = check_proof_node(left_case, &left_context, depth + 1, state)?;
            let mut right_context = assumptions.to_vec();
            right_context.push(args[1].clone());
            let right_result = check_proof_node(right_case, &right_context, depth + 1, state)?;
            if !formulas_equivalent(&left_result, &right_result)? {
                return Err(FormalError::FormulaMismatch);
            }
            left_result
        }
        ProofNode::NotIntro { assumption, proof } => {
            validate_formula(assumption)?;
            let mut context = assumptions.to_vec();
            context.push(assumption.clone());
            let conclusion = check_proof_node(proof, &context, depth + 1, state)?;
            if conclusion != ProofFormula::False {
                return Err(FormalError::ProofRuleMismatch);
            }
            ProofFormula::Not {
                arg: Box::new(assumption.clone()),
            }
        }
        ProofNode::EqRefl { term } => {
            parse_polynomial(term)?;
            ProofFormula::Eq {
                left: term.clone(),
                right: term.clone(),
            }
        }
        ProofNode::EqSym { proof } => {
            let premise = check_proof_node(proof, assumptions, depth + 1, state)?;
            if let ProofFormula::Eq { left, right } = premise {
                ProofFormula::Eq {
                    left: right,
                    right: left,
                }
            } else {
                return Err(FormalError::ProofRuleMismatch);
            }
        }
        ProofNode::EqTrans { first, second } => {
            let first = check_proof_node(first, assumptions, depth + 1, state)?;
            let second = check_proof_node(second, assumptions, depth + 1, state)?;
            if let (
                ProofFormula::Eq {
                    left: first_left,
                    right: first_right,
                },
                ProofFormula::Eq {
                    left: second_left,
                    right: second_right,
                },
            ) = (first, second)
            {
                if !prove_polynomial_identity(&first_right, &second_left)?.valid {
                    return Err(FormalError::ProofRuleMismatch);
                }
                ProofFormula::Eq {
                    left: first_left,
                    right: second_right,
                }
            } else {
                return Err(FormalError::ProofRuleMismatch);
            }
        }
        ProofNode::ArithEq { formula } => {
            validate_formula(formula)?;
            if let ProofFormula::Eq { left, right } = formula {
                if !prove_polynomial_identity(left, right)?.valid {
                    return Err(FormalError::ProofRuleMismatch);
                }
                formula.clone()
            } else {
                return Err(FormalError::ProofRuleMismatch);
            }
        }
        ProofNode::ForallIntro {
            variable,
            domain,
            proof,
        } => {
            validate_identifier(variable)?;
            if assumptions.iter().any(|item| {
                formula_free_variables(item).map_or(true, |vars| vars.contains(variable))
            }) {
                return Err(FormalError::ProofRuleMismatch);
            }
            let body = check_proof_node(proof, assumptions, depth + 1, state)?;
            ProofFormula::ForAll {
                var: variable.clone(),
                domain: *domain,
                body: Box::new(body),
            }
        }
        ProofNode::ForallElim { proof, term } => {
            let quantified = check_proof_node(proof, assumptions, depth + 1, state)?;
            let ProofFormula::ForAll { var, domain, body } = quantified else {
                return Err(FormalError::ProofRuleMismatch);
            };
            parse_polynomial(term)?;
            if domain == QuantifierDomain::Nat
                && tokenize_expression(term)?.iter().any(|token| {
                    matches!(
                        token,
                        ExprToken::Minus | ExprToken::Slash | ExprToken::Name(_)
                    )
                })
            {
                return Err(FormalError::ProofRuleMismatch);
            }
            substitute_formula(&body, &var, term)?
        }
        ProofNode::Induction {
            formula,
            base,
            step,
        } => {
            validate_formula(formula)?;
            let ProofFormula::ForAll {
                var,
                domain: QuantifierDomain::Nat,
                body,
            } = formula
            else {
                return Err(FormalError::ProofRuleMismatch);
            };
            if assumptions
                .iter()
                .any(|item| formula_free_variables(item).map_or(true, |vars| vars.contains(var)))
            {
                return Err(FormalError::ProofRuleMismatch);
            }
            let base_formula = substitute_formula(body, var, "0")?;
            let successor_formula = substitute_formula(body, var, &format!("({var} + 1)"))?;
            let base_result = check_proof_node(base, assumptions, depth + 1, state)?;
            if !formulas_equivalent(&base_result, &base_formula)? {
                return Err(FormalError::ProofRuleMismatch);
            }
            let step_result = check_proof_node(step, assumptions, depth + 1, state)?;
            let expected_step = ProofFormula::Implies {
                left: Box::new((**body).clone()),
                right: Box::new(successor_formula),
            };
            if !formulas_equivalent(&step_result, &expected_step)? {
                return Err(FormalError::ProofRuleMismatch);
            }
            formula.clone()
        }
        ProofNode::TruthTable { proposition } => {
            if !check_tautology(proposition)? {
                return Err(FormalError::ProofRuleMismatch);
            }
            ProofFormula::True
        }
    };

    validate_formula(&result)?;
    state.proof_trace.push(ProofTraceEntry {
        step: state.proof_trace.len() as u32 + 1,
        rule: proof.rule_name().to_owned(),
        conclusion: result.clone(),
    });
    Ok(result)
}

fn validate_formula(formula: &ProofFormula) -> Result<(), FormalError> {
    fn visit(formula: &ProofFormula, depth: usize, nodes: &mut usize) -> Result<(), FormalError> {
        *nodes = nodes.checked_add(1).ok_or(FormalError::InvalidFormula)?;
        if depth > MAX_FORMULA_DEPTH || *nodes > MAX_FORMULA_NODES {
            return Err(FormalError::InvalidFormula);
        }
        match formula {
            ProofFormula::Atom { name, args } => {
                validate_identifier(name)?;
                if args.len() > 16 {
                    return Err(FormalError::InvalidFormula);
                }
                for argument in args {
                    parse_polynomial(argument)?;
                }
            }
            ProofFormula::True | ProofFormula::False => {}
            ProofFormula::Not { arg } => visit(arg, depth + 1, nodes)?,
            ProofFormula::And { args } | ProofFormula::Or { args } => {
                if !(2..=16).contains(&args.len()) {
                    return Err(FormalError::InvalidFormula);
                }
                for child in args {
                    visit(child, depth + 1, nodes)?;
                }
            }
            ProofFormula::Implies { left, right } | ProofFormula::Iff { left, right } => {
                visit(left, depth + 1, nodes)?;
                visit(right, depth + 1, nodes)?;
            }
            ProofFormula::Eq { left, right } => {
                parse_polynomial(left)?;
                parse_polynomial(right)?;
            }
            ProofFormula::ForAll { var, body, .. } => {
                validate_identifier(var)?;
                visit(body, depth + 1, nodes)?;
            }
        }
        Ok(())
    }

    let mut nodes = 0;
    visit(formula, 0, &mut nodes)
}

fn validate_identifier(value: &str) -> Result<(), FormalError> {
    let mut chars = value.chars();
    let first = chars.next().ok_or(FormalError::InvalidFormula)?;
    if !(first.is_ascii_alphabetic() || first == '_')
        || value.len() > 64
        || !chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
    {
        return Err(FormalError::InvalidFormula);
    }
    Ok(())
}

fn formula_free_variables(formula: &ProofFormula) -> Result<BTreeSet<String>, FormalError> {
    let mut result = BTreeSet::new();
    match formula {
        ProofFormula::Atom { args, .. } => {
            for argument in args {
                result.extend(expression_variables(argument)?);
            }
        }
        ProofFormula::True | ProofFormula::False => {}
        ProofFormula::Not { arg } => result.extend(formula_free_variables(arg)?),
        ProofFormula::And { args } | ProofFormula::Or { args } => {
            for child in args {
                result.extend(formula_free_variables(child)?);
            }
        }
        ProofFormula::Implies { left, right } | ProofFormula::Iff { left, right } => {
            result.extend(formula_free_variables(left)?);
            result.extend(formula_free_variables(right)?);
        }
        ProofFormula::Eq { left, right } => {
            result.extend(expression_variables(left)?);
            result.extend(expression_variables(right)?);
        }
        ProofFormula::ForAll { var, body, .. } => {
            result.extend(formula_free_variables(body)?);
            result.remove(var);
        }
    }
    Ok(result)
}

fn substitute_expression(
    expression: &str,
    variable: &str,
    replacement: &str,
) -> Result<String, FormalError> {
    tokenize_expression(expression)?;
    parse_polynomial(replacement)?;
    let bytes = expression.as_bytes();
    let mut output = String::with_capacity(expression.len() + replacement.len());
    let mut position = 0;
    while position < bytes.len() {
        let byte = bytes[position];
        if byte.is_ascii_alphabetic() || byte == b'_' {
            let start = position;
            position += 1;
            while position < bytes.len()
                && (bytes[position].is_ascii_alphanumeric() || bytes[position] == b'_')
            {
                position += 1;
            }
            let name = &expression[start..position];
            if name == variable {
                output.push('(');
                output.push_str(replacement);
                output.push(')');
            } else {
                output.push_str(name);
            }
        } else {
            output.push(byte as char);
            position += 1;
        }
    }
    Ok(output)
}

fn substitute_formula(
    formula: &ProofFormula,
    variable: &str,
    replacement: &str,
) -> Result<ProofFormula, FormalError> {
    let result = match formula {
        ProofFormula::Atom { name, args } => ProofFormula::Atom {
            name: name.clone(),
            args: args
                .iter()
                .map(|term| substitute_expression(term, variable, replacement))
                .collect::<Result<Vec<_>, _>>()?,
        },
        ProofFormula::True => ProofFormula::True,
        ProofFormula::False => ProofFormula::False,
        ProofFormula::Not { arg } => ProofFormula::Not {
            arg: Box::new(substitute_formula(arg, variable, replacement)?),
        },
        ProofFormula::And { args } => ProofFormula::And {
            args: args
                .iter()
                .map(|child| substitute_formula(child, variable, replacement))
                .collect::<Result<Vec<_>, _>>()?,
        },
        ProofFormula::Or { args } => ProofFormula::Or {
            args: args
                .iter()
                .map(|child| substitute_formula(child, variable, replacement))
                .collect::<Result<Vec<_>, _>>()?,
        },
        ProofFormula::Implies { left, right } => ProofFormula::Implies {
            left: Box::new(substitute_formula(left, variable, replacement)?),
            right: Box::new(substitute_formula(right, variable, replacement)?),
        },
        ProofFormula::Iff { left, right } => ProofFormula::Iff {
            left: Box::new(substitute_formula(left, variable, replacement)?),
            right: Box::new(substitute_formula(right, variable, replacement)?),
        },
        ProofFormula::Eq { left, right } => ProofFormula::Eq {
            left: substitute_expression(left, variable, replacement)?,
            right: substitute_expression(right, variable, replacement)?,
        },
        ProofFormula::ForAll { var, domain, body } => {
            if var == variable {
                formula.clone()
            } else {
                let replacement_variables = expression_variables(replacement)?;
                let body_variables = formula_free_variables(body)?;
                if replacement_variables.contains(var) && body_variables.contains(variable) {
                    return Err(FormalError::InvalidFormula);
                }
                ProofFormula::ForAll {
                    var: var.clone(),
                    domain: *domain,
                    body: Box::new(substitute_formula(body, variable, replacement)?),
                }
            }
        }
    };
    validate_formula(&result)?;
    Ok(result)
}

fn formulas_equivalent(left: &ProofFormula, right: &ProofFormula) -> Result<bool, FormalError> {
    match (left, right) {
        (ProofFormula::Atom { name: a, args: aa }, ProofFormula::Atom { name: b, args: ba }) => {
            if a != b || aa.len() != ba.len() {
                return Ok(false);
            }
            for (left_term, right_term) in aa.iter().zip(ba) {
                if !prove_polynomial_identity(left_term, right_term)?.valid {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        (ProofFormula::True, ProofFormula::True) | (ProofFormula::False, ProofFormula::False) => {
            Ok(true)
        }
        (ProofFormula::Not { arg: a }, ProofFormula::Not { arg: b }) => formulas_equivalent(a, b),
        (ProofFormula::And { args: a }, ProofFormula::And { args: b })
        | (ProofFormula::Or { args: a }, ProofFormula::Or { args: b }) => {
            if a.len() != b.len() {
                return Ok(false);
            }
            for (left_item, right_item) in a.iter().zip(b) {
                if !formulas_equivalent(left_item, right_item)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        (
            ProofFormula::Implies {
                left: al,
                right: ar,
            },
            ProofFormula::Implies {
                left: bl,
                right: br,
            },
        )
        | (
            ProofFormula::Iff {
                left: al,
                right: ar,
            },
            ProofFormula::Iff {
                left: bl,
                right: br,
            },
        ) => Ok(formulas_equivalent(al, bl)? && formulas_equivalent(ar, br)?),
        (
            ProofFormula::Eq {
                left: al,
                right: ar,
            },
            ProofFormula::Eq {
                left: bl,
                right: br,
            },
        ) => {
            let first = polynomial_difference(al, ar)?.canonical_equation();
            let second = polynomial_difference(bl, br)?.canonical_equation();
            Ok(first == second)
        }
        (
            ProofFormula::ForAll {
                var: av,
                domain: ad,
                body: ab,
            },
            ProofFormula::ForAll {
                var: bv,
                domain: bd,
                body: bb,
            },
        ) => Ok(av == bv && ad == bd && formulas_equivalent(ab, bb)?),
        _ => Ok(false),
    }
}

fn is_negation_pair(left: &ProofFormula, right: &ProofFormula) -> Result<bool, FormalError> {
    match (left, right) {
        (ProofFormula::Not { arg }, other) | (other, ProofFormula::Not { arg }) => {
            formulas_equivalent(arg, other)
        }
        _ => Ok(false),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum FiniteValue {
    Bool(bool),
    Integer(i64),
    Text(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum FiniteExpr {
    Literal {
        value: FiniteValue,
    },
    Variable {
        name: String,
    },
    Add {
        left: Box<FiniteExpr>,
        right: Box<FiniteExpr>,
    },
    Subtract {
        left: Box<FiniteExpr>,
        right: Box<FiniteExpr>,
    },
    Multiply {
        left: Box<FiniteExpr>,
        right: Box<FiniteExpr>,
    },
    Equal {
        left: Box<FiniteExpr>,
        right: Box<FiniteExpr>,
    },
    NotEqual {
        left: Box<FiniteExpr>,
        right: Box<FiniteExpr>,
    },
    LessThan {
        left: Box<FiniteExpr>,
        right: Box<FiniteExpr>,
    },
    LessEqual {
        left: Box<FiniteExpr>,
        right: Box<FiniteExpr>,
    },
    GreaterThan {
        left: Box<FiniteExpr>,
        right: Box<FiniteExpr>,
    },
    GreaterEqual {
        left: Box<FiniteExpr>,
        right: Box<FiniteExpr>,
    },
    And {
        operands: Vec<FiniteExpr>,
    },
    Or {
        operands: Vec<FiniteExpr>,
    },
    Not {
        operand: Box<FiniteExpr>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FiniteConstraintResult {
    pub solutions: Vec<BTreeMap<String, FiniteValue>>,
    pub solution_count: usize,
    pub solutions_truncated: bool,
    pub states_tested: usize,
    pub exhaustive: bool,
}

pub fn solve_finite_constraints(
    domains: &BTreeMap<String, Vec<FiniteValue>>,
    constraints: &[FiniteExpr],
    max_states: usize,
) -> Result<FiniteConstraintResult, FormalError> {
    if domains.is_empty()
        || domains.len() > MAX_FINITE_VARIABLES
        || constraints.is_empty()
        || constraints.len() > 64
        || max_states == 0
        || max_states > MAX_FINITE_SEARCH_STATES
    {
        return Err(FormalError::InvalidFiniteDomain);
    }

    let mut clean_domains = BTreeMap::new();
    let mut total_states = 1usize;
    for (name, values) in domains {
        validate_identifier(name).map_err(|_| FormalError::InvalidFiniteDomain)?;
        if values.is_empty() || values.len() > MAX_FINITE_DOMAIN_SIZE {
            return Err(FormalError::InvalidFiniteDomain);
        }
        let mut unique = Vec::new();
        for value in values {
            if let FiniteValue::Text(text) = value {
                if text.len() > 256 || text.chars().any(char::is_control) {
                    return Err(FormalError::InvalidFiniteDomain);
                }
            }
            if !unique.contains(value) {
                unique.push(value.clone());
            }
        }
        total_states = total_states
            .checked_mul(unique.len())
            .ok_or(FormalError::SearchBudgetExceeded)?;
        clean_domains.insert(name.clone(), unique);
    }
    if total_states > max_states {
        return Err(FormalError::SearchBudgetExceeded);
    }

    let names: Vec<String> = clean_domains.keys().cloned().collect();
    let mut node_count = 0usize;
    for constraint in constraints {
        validate_finite_expr(constraint, 0, &mut node_count, &clean_domains)?;
    }
    if total_states
        .checked_mul(node_count)
        .map_or(true, |steps| steps > MAX_FINITE_EVALUATION_STEPS)
    {
        return Err(FormalError::SearchBudgetExceeded);
    }

    let mut search = FiniteSearchState::default();
    enumerate_finite_assignments(0, &names, &clean_domains, constraints, &mut search)?;
    Ok(FiniteConstraintResult {
        solutions_truncated: search.solution_count > search.solutions.len(),
        solutions: search.solutions,
        solution_count: search.solution_count,
        states_tested: search.states_tested,
        exhaustive: search.states_tested == total_states,
    })
}

fn validate_finite_expr(
    expression: &FiniteExpr,
    depth: usize,
    nodes: &mut usize,
    domains: &BTreeMap<String, Vec<FiniteValue>>,
) -> Result<(), FormalError> {
    *nodes = nodes.checked_add(1).ok_or(FormalError::InvalidConstraint)?;
    if depth > 32 || *nodes > 512 {
        return Err(FormalError::InvalidConstraint);
    }
    match expression {
        FiniteExpr::Literal { value } => {
            if let FiniteValue::Text(text) = value {
                if text.len() > 256 || text.chars().any(char::is_control) {
                    return Err(FormalError::InvalidConstraint);
                }
            }
        }
        FiniteExpr::Variable { name } => {
            if !domains.contains_key(name) {
                return Err(FormalError::InvalidConstraint);
            }
        }
        FiniteExpr::Add { left, right }
        | FiniteExpr::Subtract { left, right }
        | FiniteExpr::Multiply { left, right }
        | FiniteExpr::Equal { left, right }
        | FiniteExpr::NotEqual { left, right }
        | FiniteExpr::LessThan { left, right }
        | FiniteExpr::LessEqual { left, right }
        | FiniteExpr::GreaterThan { left, right }
        | FiniteExpr::GreaterEqual { left, right } => {
            validate_finite_expr(left, depth + 1, nodes, domains)?;
            validate_finite_expr(right, depth + 1, nodes, domains)?;
        }
        FiniteExpr::And { operands } | FiniteExpr::Or { operands } => {
            if !(2..=16).contains(&operands.len()) {
                return Err(FormalError::InvalidConstraint);
            }
            for operand in operands {
                validate_finite_expr(operand, depth + 1, nodes, domains)?;
            }
        }
        FiniteExpr::Not { operand } => {
            validate_finite_expr(operand, depth + 1, nodes, domains)?;
        }
    }
    Ok(())
}

#[derive(Debug, Default)]
struct FiniteSearchState {
    assignment: BTreeMap<String, FiniteValue>,
    solutions: Vec<BTreeMap<String, FiniteValue>>,
    solution_count: usize,
    states_tested: usize,
}

fn enumerate_finite_assignments(
    index: usize,
    names: &[String],
    domains: &BTreeMap<String, Vec<FiniteValue>>,
    constraints: &[FiniteExpr],
    search: &mut FiniteSearchState,
) -> Result<(), FormalError> {
    if index == names.len() {
        search.states_tested = search
            .states_tested
            .checked_add(1)
            .ok_or(FormalError::SearchBudgetExceeded)?;
        for constraint in constraints {
            match evaluate_finite_expr(constraint, &search.assignment)? {
                FiniteValue::Bool(true) => {}
                FiniteValue::Bool(false) => return Ok(()),
                _ => return Err(FormalError::InvalidConstraint),
            }
        }
        search.solution_count = search
            .solution_count
            .checked_add(1)
            .ok_or(FormalError::SearchBudgetExceeded)?;
        if search.solutions.len() < MAX_FINITE_RETURNED_SOLUTIONS {
            search.solutions.push(search.assignment.clone());
        }
        return Ok(());
    }
    let name = &names[index];
    let values = domains.get(name).ok_or(FormalError::InvalidFiniteDomain)?;
    for value in values {
        search.assignment.insert(name.clone(), value.clone());
        enumerate_finite_assignments(index + 1, names, domains, constraints, search)?;
    }
    search.assignment.remove(name);
    Ok(())
}

fn evaluate_finite_expr(
    expression: &FiniteExpr,
    assignment: &BTreeMap<String, FiniteValue>,
) -> Result<FiniteValue, FormalError> {
    match expression {
        FiniteExpr::Literal { value } => Ok(value.clone()),
        FiniteExpr::Variable { name } => assignment
            .get(name)
            .cloned()
            .ok_or(FormalError::InvalidConstraint),
        FiniteExpr::Add { left, right } => {
            finite_integer_binary(left, right, assignment, i64::checked_add)
        }
        FiniteExpr::Subtract { left, right } => {
            finite_integer_binary(left, right, assignment, i64::checked_sub)
        }
        FiniteExpr::Multiply { left, right } => {
            finite_integer_binary(left, right, assignment, i64::checked_mul)
        }
        FiniteExpr::Equal { left, right } => Ok(FiniteValue::Bool(
            evaluate_finite_expr(left, assignment)? == evaluate_finite_expr(right, assignment)?,
        )),
        FiniteExpr::NotEqual { left, right } => Ok(FiniteValue::Bool(
            evaluate_finite_expr(left, assignment)? != evaluate_finite_expr(right, assignment)?,
        )),
        FiniteExpr::LessThan { left, right } => {
            finite_ordering(left, right, assignment, |ordering| ordering.is_lt())
        }
        FiniteExpr::LessEqual { left, right } => {
            finite_ordering(left, right, assignment, |ordering| !ordering.is_gt())
        }
        FiniteExpr::GreaterThan { left, right } => {
            finite_ordering(left, right, assignment, |ordering| ordering.is_gt())
        }
        FiniteExpr::GreaterEqual { left, right } => {
            finite_ordering(left, right, assignment, |ordering| !ordering.is_lt())
        }
        FiniteExpr::And { operands } => {
            let mut all_true = true;
            for operand in operands {
                match evaluate_finite_expr(operand, assignment)? {
                    FiniteValue::Bool(true) => {}
                    FiniteValue::Bool(false) => all_true = false,
                    _ => return Err(FormalError::InvalidConstraint),
                }
            }
            Ok(FiniteValue::Bool(all_true))
        }
        FiniteExpr::Or { operands } => {
            let mut any_true = false;
            for operand in operands {
                match evaluate_finite_expr(operand, assignment)? {
                    FiniteValue::Bool(true) => any_true = true,
                    FiniteValue::Bool(false) => {}
                    _ => return Err(FormalError::InvalidConstraint),
                }
            }
            Ok(FiniteValue::Bool(any_true))
        }
        FiniteExpr::Not { operand } => match evaluate_finite_expr(operand, assignment)? {
            FiniteValue::Bool(value) => Ok(FiniteValue::Bool(!value)),
            _ => Err(FormalError::InvalidConstraint),
        },
    }
}

fn finite_integer_binary(
    left: &FiniteExpr,
    right: &FiniteExpr,
    assignment: &BTreeMap<String, FiniteValue>,
    operation: fn(i64, i64) -> Option<i64>,
) -> Result<FiniteValue, FormalError> {
    let left = evaluate_finite_expr(left, assignment)?;
    let right = evaluate_finite_expr(right, assignment)?;
    match (left, right) {
        (FiniteValue::Integer(a), FiniteValue::Integer(b)) => operation(a, b)
            .map(FiniteValue::Integer)
            .ok_or(FormalError::NumericOverflow),
        _ => Err(FormalError::InvalidConstraint),
    }
}

fn finite_ordering(
    left: &FiniteExpr,
    right: &FiniteExpr,
    assignment: &BTreeMap<String, FiniteValue>,
    predicate: fn(std::cmp::Ordering) -> bool,
) -> Result<FiniteValue, FormalError> {
    let left = evaluate_finite_expr(left, assignment)?;
    let right = evaluate_finite_expr(right, assignment)?;
    let ordering = match (&left, &right) {
        (FiniteValue::Integer(a), FiniteValue::Integer(b)) => a.cmp(b),
        (FiniteValue::Text(a), FiniteValue::Text(b)) => a.cmp(b),
        _ => return Err(FormalError::InvalidConstraint),
    };
    Ok(FiniteValue::Bool(predicate(ordering)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atom(name: &str) -> ProofFormula {
        ProofFormula::Atom {
            name: name.into(),
            args: Vec::new(),
        }
    }

    #[test]
    fn exact_polynomial_expansion_is_verified_and_false_identity_is_rejected() {
        let valid = prove_polynomial_identity("(x + y)^2", "x^2 + 2*x*y + y^2").unwrap();
        assert!(valid.valid);
        assert_eq!(valid.difference_terms, 0);

        let invalid = prove_polynomial_identity("(x + 1)^2", "x^2 + 1").unwrap();
        assert!(!invalid.valid);
        assert!(invalid.difference_terms > 0);
    }

    #[test]
    fn exact_rational_linear_equations_produce_checkable_solutions() {
        let solved = solve_linear_equation("2*x + 3 = 11").unwrap();
        assert_eq!(solved.status, LinearEquationStatus::Solved);
        assert_eq!(solved.exact_value.as_deref(), Some("4"));

        let fractional = solve_linear_equation("3*x = 1").unwrap();
        assert_eq!(fractional.exact_value.as_deref(), Some("1/3"));

        assert_eq!(
            solve_linear_equation("x + 2 = x + 2").unwrap().status,
            LinearEquationStatus::Identity
        );
        assert_eq!(
            solve_linear_equation("x + 2 = x + 3").unwrap().status,
            LinearEquationStatus::NoSolution
        );
        assert!(solve_linear_equation("x^2 = 4").is_err());
        assert!(solve_linear_equation("x = y").is_err());
    }

    #[test]
    fn natural_deduction_checker_verifies_modus_ponens_from_explicit_assumptions() {
        let p = atom("P");
        let q = atom("Q");
        let implication = ProofFormula::Implies {
            left: Box::new(p.clone()),
            right: Box::new(q.clone()),
        };
        let proof = ProofNode::ImpliesElim {
            implication: Box::new(ProofNode::Assumption {
                formula: implication.clone(),
            }),
            argument: Box::new(ProofNode::Assumption { formula: p.clone() }),
        };
        let result = verify_proof(&proof, &[implication, p]).unwrap();
        assert!(result.valid);
        assert_eq!(result.conclusion, q);
        assert_eq!(result.checked_steps, 3);
    }

    #[test]
    fn proof_checker_rejects_unavailable_assumptions_and_bad_modus_ponens() {
        let p = atom("P");
        let q = atom("Q");
        let r = atom("R");
        let implication = ProofFormula::Implies {
            left: Box::new(p.clone()),
            right: Box::new(q),
        };
        let invalid = ProofNode::ImpliesElim {
            implication: Box::new(ProofNode::Assumption {
                formula: implication,
            }),
            argument: Box::new(ProofNode::Assumption { formula: r.clone() }),
        };
        assert_eq!(
            verify_proof(&invalid, &[p, r]),
            Err(FormalError::FormulaMismatch)
        );
    }

    #[test]
    fn biconditional_introduction_requires_both_directions_and_elimination_checks_side() {
        let p = atom("P");
        let q = atom("Q");
        let pq = ProofFormula::Implies {
            left: Box::new(p.clone()),
            right: Box::new(q.clone()),
        };
        let qp = ProofFormula::Implies {
            left: Box::new(q.clone()),
            right: Box::new(p.clone()),
        };
        let assumptions = vec![pq.clone(), qp.clone()];
        let introduction = ProofNode::IffIntro {
            forward: Box::new(ProofNode::Assumption { formula: pq }),
            backward: Box::new(ProofNode::Assumption { formula: qp }),
        };
        let equivalence = ProofFormula::Iff {
            left: Box::new(p.clone()),
            right: Box::new(q.clone()),
        };
        assert_eq!(
            verify_proof(&introduction, &assumptions)
                .unwrap()
                .conclusion,
            equivalence
        );

        let elimination = ProofNode::IffElimForward {
            equivalence: Box::new(ProofNode::Assumption {
                formula: equivalence.clone(),
            }),
            argument: Box::new(ProofNode::Assumption { formula: p.clone() }),
        };
        assert_eq!(
            verify_proof(&elimination, &[equivalence.clone(), p.clone()])
                .unwrap()
                .conclusion,
            q
        );

        let wrong_side = ProofNode::IffElimForward {
            equivalence: Box::new(ProofNode::Assumption {
                formula: equivalence.clone(),
            }),
            argument: Box::new(ProofNode::Assumption { formula: q.clone() }),
        };
        assert_eq!(
            verify_proof(&wrong_side, &[equivalence, q]),
            Err(FormalError::ProofRuleMismatch)
        );
    }

    #[test]
    fn arithmetic_proof_rule_recomputes_the_identity_instead_of_trusting_the_claim() {
        let valid = ProofNode::ArithEq {
            formula: ProofFormula::Eq {
                left: "(x + 1)^2".into(),
                right: "x^2 + 2*x + 1".into(),
            },
        };
        assert!(verify_proof(&valid, &[]).unwrap().valid);

        let invalid = ProofNode::ArithEq {
            formula: ProofFormula::Eq {
                left: "(x + 1)^2".into(),
                right: "x^2 + 1".into(),
            },
        };
        assert_eq!(
            verify_proof(&invalid, &[]),
            Err(FormalError::ProofRuleMismatch)
        );
    }

    #[test]
    fn induction_rule_requires_matching_base_and_successor_step() {
        let body = ProofFormula::Eq {
            left: "n + 0".into(),
            right: "n".into(),
        };
        let goal = ProofFormula::ForAll {
            var: "n".into(),
            domain: QuantifierDomain::Nat,
            body: Box::new(body.clone()),
        };
        let base = ProofNode::ArithEq {
            formula: ProofFormula::Eq {
                left: "0 + 0".into(),
                right: "0".into(),
            },
        };
        let successor = ProofNode::ArithEq {
            formula: ProofFormula::Eq {
                left: "(n + 1) + 0".into(),
                right: "n + 1".into(),
            },
        };
        let step = ProofNode::ImpliesIntro {
            assumption: body,
            proof: Box::new(successor),
        };
        let proof = ProofNode::Induction {
            formula: goal.clone(),
            base: Box::new(base),
            step: Box::new(step),
        };
        assert_eq!(verify_proof(&proof, &[]).unwrap().conclusion, goal);
    }

    #[test]
    fn proof_limits_reject_unbounded_or_malformed_inputs() {
        let too_large = "x + ".to_owned() + &"1 + ".repeat(200);
        assert!(parse_polynomial(&too_large).is_err());
        let malformed = ProofNode::ArithEq {
            formula: ProofFormula::Eq {
                left: "std::process::exit(0)".into(),
                right: "0".into(),
            },
        };
        assert!(verify_proof(&malformed, &[]).is_err());
    }

    #[test]
    fn finite_constraint_search_is_typed_bounded_and_exhaustive() {
        let domains = BTreeMap::from([
            (
                "x".into(),
                vec![
                    FiniteValue::Integer(1),
                    FiniteValue::Integer(2),
                    FiniteValue::Integer(3),
                ],
            ),
            (
                "y".into(),
                vec![
                    FiniteValue::Integer(1),
                    FiniteValue::Integer(2),
                    FiniteValue::Integer(3),
                ],
            ),
        ]);
        let add = FiniteExpr::Add {
            left: Box::new(FiniteExpr::Variable { name: "x".into() }),
            right: Box::new(FiniteExpr::Variable { name: "y".into() }),
        };
        let sum_constraint = FiniteExpr::Equal {
            left: Box::new(add),
            right: Box::new(FiniteExpr::Literal {
                value: FiniteValue::Integer(4),
            }),
        };
        let order_constraint = FiniteExpr::LessThan {
            left: Box::new(FiniteExpr::Variable { name: "x".into() }),
            right: Box::new(FiniteExpr::Variable { name: "y".into() }),
        };
        let result =
            solve_finite_constraints(&domains, &[sum_constraint, order_constraint], 100).unwrap();
        assert_eq!(result.solution_count, 1);
        assert_eq!(result.states_tested, 9);
        assert_eq!(result.solutions[0]["x"], FiniteValue::Integer(1));
        assert_eq!(result.solutions[0]["y"], FiniteValue::Integer(3));
    }

    #[test]
    fn finite_constraint_search_rejects_unknown_variables_and_budget_exhaustion() {
        let domains = BTreeMap::from([(
            "x".into(),
            vec![FiniteValue::Integer(1), FiniteValue::Integer(2)],
        )]);
        let unknown = FiniteExpr::Equal {
            left: Box::new(FiniteExpr::Variable { name: "y".into() }),
            right: Box::new(FiniteExpr::Literal {
                value: FiniteValue::Integer(1),
            }),
        };
        assert_eq!(
            solve_finite_constraints(&domains, &[unknown], 10),
            Err(FormalError::InvalidConstraint)
        );
        let trivial = FiniteExpr::Equal {
            left: Box::new(FiniteExpr::Variable { name: "x".into() }),
            right: Box::new(FiniteExpr::Variable { name: "x".into() }),
        };
        assert_eq!(
            solve_finite_constraints(&domains, &[trivial], 1),
            Err(FormalError::SearchBudgetExceeded)
        );
    }

    #[test]
    fn natural_quantifier_elimination_accepts_ground_naturals_and_rejects_untyped_terms() {
        let quantified = ProofFormula::ForAll {
            var: "n".into(),
            domain: QuantifierDomain::Nat,
            body: Box::new(ProofFormula::Eq {
                left: "n + 0".into(),
                right: "n".into(),
            }),
        };
        let assumption = ProofNode::Assumption {
            formula: quantified.clone(),
        };
        let valid = ProofNode::ForallElim {
            proof: Box::new(assumption.clone()),
            term: "2".into(),
        };
        assert!(verify_proof(&valid, std::slice::from_ref(&quantified)).is_ok());

        let symbolic = ProofNode::ForallElim {
            proof: Box::new(assumption.clone()),
            term: "x".into(),
        };
        assert_eq!(
            verify_proof(&symbolic, std::slice::from_ref(&quantified)),
            Err(FormalError::ProofRuleMismatch)
        );
        let negative = ProofNode::ForallElim {
            proof: Box::new(assumption),
            term: "-1".into(),
        };
        assert_eq!(
            verify_proof(&negative, &[quantified]),
            Err(FormalError::ProofRuleMismatch)
        );
    }

    #[test]
    fn substitution_rejects_variable_capture_under_nested_quantifiers() {
        let nested = ProofFormula::ForAll {
            var: "y".into(),
            domain: QuantifierDomain::Any,
            body: Box::new(ProofFormula::Atom {
                name: "P".into(),
                args: vec!["x".into()],
            }),
        };
        assert_eq!(
            substitute_formula(&nested, "x", "y"),
            Err(FormalError::InvalidFormula)
        );
    }

    #[test]
    fn finite_boolean_operators_do_not_hide_non_boolean_operands() {
        let domains = BTreeMap::from([(
            "x".into(),
            vec![FiniteValue::Integer(1), FiniteValue::Integer(2)],
        )]);
        let expression = FiniteExpr::Or {
            operands: vec![
                FiniteExpr::Literal {
                    value: FiniteValue::Bool(true),
                },
                FiniteExpr::Variable { name: "x".into() },
            ],
        };
        assert_eq!(
            solve_finite_constraints(&domains, &[expression], 10),
            Err(FormalError::InvalidConstraint)
        );
    }

    #[test]
    fn finite_solver_bounds_retained_results_without_underreporting_total_solutions() {
        let domains = (0..8)
            .map(|index| {
                (
                    format!("v{index}"),
                    vec![FiniteValue::Bool(false), FiniteValue::Bool(true)],
                )
            })
            .collect::<BTreeMap<_, _>>();
        let constraint = FiniteExpr::Equal {
            left: Box::new(FiniteExpr::Variable { name: "v0".into() }),
            right: Box::new(FiniteExpr::Variable { name: "v0".into() }),
        };
        let result = solve_finite_constraints(&domains, &[constraint], 256).unwrap();
        assert_eq!(result.solution_count, 256);
        assert_eq!(result.solutions.len(), MAX_FINITE_RETURNED_SOLUTIONS);
        assert!(result.solutions_truncated);
        assert!(result.exhaustive);
    }

    #[test]
    fn truth_table_proof_checks_the_proposition_and_returns_true() {
        let tautology = ProofNode::TruthTable {
            proposition: Proposition::implies(Proposition::atom("P"), Proposition::atom("P")),
        };
        assert_eq!(
            verify_proof(&tautology, &[]).unwrap().conclusion,
            ProofFormula::True
        );
        let invalid = ProofNode::TruthTable {
            proposition: Proposition::atom("P"),
        };
        assert_eq!(
            verify_proof(&invalid, &[]),
            Err(FormalError::ProofRuleMismatch)
        );
    }

    #[test]
    fn formula_equivalence_normalizes_algebraic_equality_safely() {
        let left = ProofFormula::Eq {
            left: "x + 1".into(),
            right: "2".into(),
        };
        let right = ProofFormula::Eq {
            left: "x".into(),
            right: "1".into(),
        };
        assert!(formulas_equivalent(&left, &right).unwrap());
    }
}
