//! Dependency-aware planning and outcome ledger.
//! Plans are proposals; a task is never marked complete without an explicit outcome.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

const SCHEMA: u16 = 1;
const MAX_PLANS: usize = 64;
const MAX_STEPS: usize = 48;
const MAX_BYTES: u64 = 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    Blocked,
    Ready,
    InProgress,
    Succeeded,
    Failed,
    Skipped,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskStep {
    pub id: usize,
    pub description: String,
    pub depends_on: Vec<usize>,
    pub preconditions: Vec<String>,
    pub constraints: Vec<String>,
    pub status: StepStatus,
    pub result: Option<String>,
    pub result_source: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskPlan {
    pub id: String,
    pub goal: String,
    pub assumptions: Vec<String>,
    pub unresolved_constraints: Vec<String>,
    pub steps: Vec<TaskStep>,
    pub created_at_ms: u64,
    pub revision: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PlanFile {
    schema: u16,
    plans: Vec<TaskPlan>,
}

pub struct PlanStore {
    path: PathBuf,
    plans: BTreeMap<String, TaskPlan>,
}

impl PlanStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref().to_path_buf();
        let plans = match fs::metadata(&path) {
            Ok(meta) => {
                if meta.len() > MAX_BYTES {
                    return Err("plan store exceeds size limit".into());
                }
                let bytes = fs::read(&path).map_err(|_| "cannot read plan store")?;
                let file: PlanFile =
                    serde_json::from_slice(&bytes).map_err(|_| "plan store is invalid")?;
                if file.schema != SCHEMA
                    || file.plans.len() > MAX_PLANS
                    || file.plans.iter().any(|p| !validate_plan(p))
                {
                    return Err("plan store schema or plan graph is invalid".into());
                }
                file.plans.into_iter().map(|p| (p.id.clone(), p)).collect()
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
            Err(_) => return Err("cannot inspect plan store".into()),
        };
        Ok(Self { path, plans })
    }

    pub fn upsert(&mut self, plan: TaskPlan) -> Result<(), String> {
        if !validate_plan(&plan) {
            return Err("plan graph failed validation".into());
        }
        let previous = self.plans.clone();
        self.plans.insert(plan.id.clone(), plan);
        while self.plans.len() > MAX_PLANS {
            if let Some(key) = self.plans.keys().next().cloned() {
                self.plans.remove(&key);
            }
        }
        if let Err(error) = self.persist() {
            self.plans = previous;
            return Err(error);
        }
        Ok(())
    }

    pub fn record_outcome(
        &mut self,
        plan_id: &str,
        step_id: usize,
        succeeded: bool,
        result: &str,
    ) -> Result<(), String> {
        if result.trim().is_empty() || result.len() > 2_000 || result.chars().any(char::is_control)
        {
            return Err("invalid execution result".into());
        }
        let previous = self.plans.clone();
        let plan = self.plans.get_mut(plan_id).ok_or("plan not found")?;
        let dependencies = plan
            .steps
            .iter()
            .find(|s| s.id == step_id)
            .ok_or("step not found")?
            .depends_on
            .clone();
        if dependencies.iter().any(|id| {
            plan.steps
                .iter()
                .find(|s| s.id == *id)
                .map(|dependency| dependency.status != StepStatus::Succeeded)
                .unwrap_or(true)
        }) {
            return Err("task dependencies are not satisfied".into());
        }
        let step = plan
            .steps
            .iter_mut()
            .find(|s| s.id == step_id)
            .ok_or("step not found")?;
        step.status = if succeeded {
            StepStatus::Succeeded
        } else {
            StepStatus::Failed
        };
        step.result = Some(result.to_owned());
        step.result_source = Some("user_reported".into());
        plan.revision = plan.revision.saturating_add(1);
        refresh_ready(plan);
        if let Err(error) = self.persist() {
            self.plans = previous;
            return Err(error);
        }
        Ok(())
    }

    pub fn latest_context(&self) -> String {
        self.plans
            .values()
            .next_back()
            .map(render_plan)
            .unwrap_or_default()
    }

    fn persist(&self) -> Result<(), String> {
        let file = PlanFile {
            schema: SCHEMA,
            plans: self.plans.values().cloned().collect(),
        };
        let bytes = serde_json::to_vec(&file).map_err(|_| "cannot serialize plan store")?;
        if bytes.len() as u64 > MAX_BYTES {
            return Err("plan store exceeds size limit".into());
        }
        let temp = self.path.with_extension("tmp");
        fs::write(&temp, bytes).map_err(|_| "cannot write plan store")?;
        fs::rename(&temp, &self.path).map_err(|_| "cannot commit plan store".to_owned())
    }
}

pub fn decompose(goal: &str, constraints: &[String], context: &[String], now_ms: u64) -> TaskPlan {
    decompose_adaptive(goal, constraints, context, now_ms, 0.5)
}

pub fn decompose_adaptive(
    goal: &str,
    constraints: &[String],
    context: &[String],
    now_ms: u64,
    strategy_reliability: f32,
) -> TaskPlan {
    let mut actions: Vec<(&str, &str)> = Vec::new();
    let patterns: &[(&[&str], &str)] = &[
        (
            &["調査", "research", "investigate"],
            "要件・現状・根拠を調査する",
        ),
        (
            &["整理", "analyze", "分析"],
            "問題を分解し、前提と論点を整理する",
        ),
        (
            &["設計", "design", "architecture"],
            "構成・依存関係・制約を設計する",
        ),
        (
            &["実装", "implement", "build", "create"],
            "設計に沿って変更を実装する",
        ),
        (
            &["テスト", "検証", "test", "verify"],
            "正常系・異常系・境界条件を検証する",
        ),
        (
            &["統合", "integrate", "merge"],
            "既存機能との整合性を確認して統合する",
        ),
        (
            &["評価", "review", "evaluate"],
            "結果を評価し、未解決事項を記録する",
        ),
    ];
    let normalized_goal = goal.to_lowercase();
    for &(terms, description) in patterns {
        if terms
            .iter()
            .any(|term| normalized_goal.contains(term) || goal.contains(term))
        {
            actions.push((terms[0], description));
        }
    }
    if actions.is_empty() {
        actions = vec![
            ("clarify", "目的・成功条件・対象範囲を明確化する"),
            ("analyze", "前提・制約・依存関係を分析する"),
            ("solve", "解決案を構成し、実行可能な手順に分解する"),
            ("verify", "結果を検証し、失敗時の修正条件を定義する"),
        ];
    }
    // Repeated poor execution outcomes bias the next plan toward explicit
    // verification and recovery rather than repeating the same decomposition.
    if strategy_reliability.is_finite()
        && strategy_reliability < 0.45
        && !actions.iter().any(|(term, _)| *term == "verify")
    {
        actions.push((
            "verify",
            "前回の失敗要因を確認し、実行結果と制約を再検証する",
        ));
        actions.push(("recover", "失敗条件に応じて手順を修正し、再計画する"));
    }
    actions.truncate(MAX_STEPS);
    let mut steps = Vec::new();
    for (id, (_, description)) in actions.iter().enumerate() {
        let preconditions = if id == 0 {
            vec!["目的が特定されている".into()]
        } else {
            vec![format!("前段階 {} が成功している", id)]
        };
        steps.push(TaskStep {
            id,
            description: (*description).into(),
            depends_on: if id == 0 { Vec::new() } else { vec![id - 1] },
            preconditions,
            constraints: constraints.to_vec(),
            status: if id == 0 {
                StepStatus::Ready
            } else {
                StepStatus::Blocked
            },
            result: None,
            result_source: None,
        });
    }
    let mut plan = TaskPlan {
        id: format!("plan-{now_ms}-{}", stable_hash(goal)),
        goal: goal.chars().take(2_000).collect(),
        assumptions: context
            .iter()
            .take(8)
            .map(|s| s.chars().take(500).collect())
            .collect(),
        unresolved_constraints: constraints.to_vec(),
        steps,
        created_at_ms: now_ms,
        revision: 0,
    };
    refresh_ready(&mut plan);
    plan
}

pub fn validate_plan(plan: &TaskPlan) -> bool {
    if plan.id.is_empty()
        || plan.id.len() > 128
        || plan.goal.is_empty()
        || plan.goal.len() > 2_000
        || plan.steps.is_empty()
        || plan.steps.len() > MAX_STEPS
        || plan.unresolved_constraints.len() > 32
        || plan.assumptions.len() > 8
    {
        return false;
    }
    let mut ids = BTreeSet::new();
    for step in &plan.steps {
        if step.id >= plan.steps.len()
            || !ids.insert(step.id)
            || step.description.is_empty()
            || step.description.len() > 2_000
            || step.depends_on.len() > MAX_STEPS
            || step.preconditions.len() > 16
            || step.constraints.len() > 32
            || step
                .result
                .as_ref()
                .map(|r| r.len() > 2_000)
                .unwrap_or(false)
            || step
                .depends_on
                .iter()
                .any(|dependency| *dependency >= plan.steps.len() || *dependency == step.id)
        {
            return false;
        }
    }
    if ids.len() != plan.steps.len() {
        return false;
    }
    let mut indegree = vec![0usize; plan.steps.len()];
    let mut edges = vec![Vec::new(); plan.steps.len()];
    for step in &plan.steps {
        indegree[step.id] = step.depends_on.len();
        for dependency in &step.depends_on {
            edges[*dependency].push(step.id);
        }
    }
    let mut queue: VecDeque<usize> = indegree
        .iter()
        .enumerate()
        .filter_map(|(i, degree)| (*degree == 0).then_some(i))
        .collect();
    let mut visited = 0usize;
    while let Some(node) = queue.pop_front() {
        visited += 1;
        for next in &edges[node] {
            indegree[*next] -= 1;
            if indegree[*next] == 0 {
                queue.push_back(*next);
            }
        }
    }
    visited == plan.steps.len()
}

fn refresh_ready(plan: &mut TaskPlan) {
    let complete: BTreeSet<usize> = plan
        .steps
        .iter()
        .filter(|step| step.status == StepStatus::Succeeded)
        .map(|step| step.id)
        .collect();
    for step in &mut plan.steps {
        if matches!(step.status, StepStatus::Blocked | StepStatus::Ready) {
            step.status = if step.depends_on.iter().all(|id| complete.contains(id)) {
                StepStatus::Ready
            } else {
                StepStatus::Blocked
            };
        }
    }
}

fn render_plan(plan: &TaskPlan) -> String {
    let lines = plan
        .steps
        .iter()
        .map(|step| {
            format!(
                "{}. [{}] {}{}",
                step.id + 1,
                match step.status {
                    StepStatus::Ready => "ready",
                    StepStatus::Blocked => "blocked",
                    StepStatus::InProgress => "in_progress",
                    StepStatus::Succeeded => "succeeded",
                    StepStatus::Failed => "failed",
                    StepStatus::Skipped => "skipped",
                },
                step.description,
                step.result
                    .as_ref()
                    .map(|r| format!(
                        " — 報告結果: {r}（source={}）",
                        step.result_source.as_deref().unwrap_or("unknown")
                    ))
                    .unwrap_or_default()
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!("計画ID: {}\n目標: {}\n{}", plan.id, plan.goal, lines)
}

fn stable_hash(value: &str) -> String {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in value.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{hash:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_is_dag_and_only_unblocks_after_success() {
        let mut plan = decompose("調査して設計して実装して検証する", &[], &[], 1);
        assert!(validate_plan(&plan));
        assert_eq!(plan.steps[0].status, StepStatus::Ready);
        assert_eq!(plan.steps[1].status, StepStatus::Blocked);
        plan.steps[0].status = StepStatus::Succeeded;
        refresh_ready(&mut plan);
        assert_eq!(plan.steps[1].status, StepStatus::Ready);
    }

    #[test]
    fn plan_store_persists_user_reported_outcomes_and_enforces_dependencies() {
        let path = std::env::temp_dir().join(format!(
            "aoi-plan-{}-{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut store = PlanStore::open(&path).unwrap();
        let plan = decompose("research design implement verify", &[], &[], 42);
        let id = plan.id.clone();
        store.upsert(plan).unwrap();
        assert!(store.record_outcome(&id, 1, true, "premature").is_err());
        store
            .record_outcome(&id, 0, true, "user confirmed step")
            .unwrap();
        store
            .record_outcome(&id, 1, true, "user confirmed next step")
            .unwrap();
        let reopened = PlanStore::open(&path).unwrap();
        let restored = &reopened.plans[&id];
        assert_eq!(restored.steps[0].status, StepStatus::Succeeded);
        assert_eq!(
            restored.steps[0].result_source.as_deref(),
            Some("user_reported")
        );
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn cyclic_plan_is_rejected() {
        let mut plan = decompose("design", &[], &[], 1);
        plan.steps[0].depends_on = vec![0];
        assert!(!validate_plan(&plan));
    }
}
