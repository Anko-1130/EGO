//! Durable local scheduled-task engine for AOI.
//!
//! Runs only while the AOI server process is alive. Tasks are stored locally,
//! claimed under a single mutex, and executed by the AOI-owned local model.
//! Execution is at-least-once across process crashes; task actions are
//! generation-only and never invoke external tools or services.

#[cfg(unix)]
use std::fs::File;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Path as AxumPath, State};
use axum::http::StatusCode;
use axum::routing::{get, patch, post};
use axum::{Json, Router};
use chrono::{
    DateTime, Datelike, Duration as ChronoDuration, LocalResult, NaiveDate, NaiveTime, TimeZone,
    Utc,
};
use chrono_tz::Tz;
use serde::{Deserialize, Serialize};
use tokio::time::MissedTickBehavior;
use uuid::Uuid;

use crate::api::AppState;
use crate::sessions::StoredMessage;

const STORE_SCHEMA_VERSION: u32 = 1;
const MAX_TASKS: usize = 256;
const MAX_ACTIVE_TASKS: usize = 100;
const MAX_STORE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_TITLE_CHARS: usize = 100;
const MAX_INSTRUCTIONS_BYTES: usize = 12_000;
const MAX_RESULT_BYTES: usize = 24_000;
const MAX_RUN_HISTORY: usize = 20;
const MAX_RECURRING_INTERVAL: u32 = 366;
const MAX_DST_GAP_MINUTES: i64 = 180;
const WORKER_POLL_SECONDS: u64 = 1;
const RETRY_DELAYS_MS: [i64; 2] = [60_000, 300_000];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskFrequency {
    Daily,
    Weekly,
    Monthly,
    Yearly,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TaskSchedule {
    Once {
        at_ms: i64,
    },
    Recurring {
        frequency: TaskFrequency,
        interval: u32,
        local_time: String,
        timezone: String,
        start_date: String,
        #[serde(default)]
        weekdays: Vec<u32>,
        #[serde(default)]
        day_of_month: Option<u32>,
        #[serde(default)]
        month: Option<u32>,
    },
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TaskScheduleRequest {
    Once {
        at: String,
    },
    Recurring {
        frequency: TaskFrequency,
        interval: u32,
        local_time: String,
        timezone: String,
        start_date: String,
        #[serde(default)]
        weekdays: Vec<u32>,
        #[serde(default)]
        day_of_month: Option<u32>,
        #[serde(default)]
        month: Option<u32>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    Active,
    Paused,
    Completed,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskRunStatus {
    Succeeded,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskRunRecord {
    pub run_id: String,
    pub scheduled_for_ms: i64,
    pub started_at_ms: i64,
    pub finished_at_ms: i64,
    pub status: TaskRunStatus,
    pub result: Option<String>,
    pub error: Option<String>,
    pub attempts: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScheduledTask {
    pub id: String,
    pub title: String,
    pub instructions: String,
    pub schedule: TaskSchedule,
    pub status: TaskStatus,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub next_run_at_ms: Option<i64>,
    pub last_run_at_ms: Option<i64>,
    pub last_result: Option<String>,
    pub last_error: Option<String>,
    pub last_run_status: Option<TaskRunStatus>,
    pub unread_result: bool,
    pub run_history: Vec<TaskRunRecord>,
    #[serde(default)]
    running: bool,
    #[serde(default)]
    current_run_id: Option<String>,
    #[serde(default)]
    current_scheduled_for_ms: Option<i64>,
    #[serde(default)]
    current_started_at_ms: Option<i64>,
    #[serde(default)]
    attempts_for_occurrence: u8,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreateTaskRequest {
    pub title: String,
    pub instructions: String,
    pub schedule: TaskScheduleRequest,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UpdateTaskRequest {
    pub title: String,
    pub instructions: String,
    pub schedule: TaskScheduleRequest,
}

#[derive(Debug, Serialize)]
pub struct TaskListResponse {
    pub tasks: Vec<ScheduledTask>,
    pub active_limit: usize,
    pub inference_ready: bool,
}

#[derive(Debug, Serialize)]
pub struct TaskMutationResponse {
    pub updated: bool,
}

#[derive(Debug, Serialize)]
pub struct TaskApiError {
    error: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskStoreError {
    InvalidInput,
    NotFound,
    CapacityReached,
    Conflict,
    CorruptStore,
    Io,
}

impl std::fmt::Display for TaskStoreError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.message())
    }
}

impl std::error::Error for TaskStoreError {}

impl TaskStoreError {
    fn status_code(self) -> StatusCode {
        match self {
            Self::InvalidInput => StatusCode::BAD_REQUEST,
            Self::NotFound => StatusCode::NOT_FOUND,
            Self::CapacityReached => StatusCode::SERVICE_UNAVAILABLE,
            Self::Conflict => StatusCode::CONFLICT,
            Self::CorruptStore | Self::Io => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    fn message(self) -> &'static str {
        match self {
            Self::InvalidInput => "タスクの入力内容またはスケジュールが不正です。",
            Self::NotFound => "指定されたタスクが見つかりません。",
            Self::CapacityReached => "AOIの保存可能なタスク数の上限に達しました。",
            Self::Conflict => "現在のタスク状態では、この操作を実行できません。",
            Self::CorruptStore => {
                "タスク保存データが破損しているため、安全のため処理を停止しました。"
            }
            Self::Io => "タスクを永続ストレージへ保存できませんでした。",
        }
    }
}

pub struct TaskStore {
    path: PathBuf,
    tasks: Vec<ScheduledTask>,
}

impl TaskStore {
    pub fn open_file(path: impl AsRef<Path>) -> Result<Self, TaskStoreError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent().filter(|value| !value.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(|_| TaskStoreError::Io)?;
        }

        let mut store = if path.exists() {
            let metadata = fs::metadata(&path).map_err(|_| TaskStoreError::Io)?;
            if metadata.len() > MAX_STORE_BYTES {
                return Err(TaskStoreError::CorruptStore);
            }
            let bytes = fs::read(&path).map_err(|_| TaskStoreError::Io)?;
            let decoded: serde_json::Value =
                serde_json::from_slice(&bytes).map_err(|_| TaskStoreError::CorruptStore)?;
            let schema_version = decoded
                .get("schema_version")
                .and_then(serde_json::Value::as_u64)
                .and_then(|value| u32::try_from(value).ok())
                .ok_or(TaskStoreError::CorruptStore)?;
            if schema_version != STORE_SCHEMA_VERSION {
                return Err(TaskStoreError::CorruptStore);
            }
            let tasks: Vec<ScheduledTask> = serde_json::from_value(
                decoded
                    .get("tasks")
                    .cloned()
                    .ok_or(TaskStoreError::CorruptStore)?,
            )
            .map_err(|_| TaskStoreError::CorruptStore)?;
            if tasks.len() > MAX_TASKS || tasks.iter().any(|task| !valid_stored_task(task)) {
                return Err(TaskStoreError::CorruptStore);
            }
            Self { path, tasks }
        } else {
            Self {
                path,
                tasks: Vec::new(),
            }
        };

        let now = now_ms();
        let mut recovered = false;
        for task in &mut store.tasks {
            if task.running {
                // A worker from the previous process cannot still be executing.
                // Reclaim this occurrence immediately; generation has no
                // external side effects, so retrying is safe.
                task.running = false;
                task.current_run_id = None;
                task.current_scheduled_for_ms = None;
                task.current_started_at_ms = None;
                task.attempts_for_occurrence = 0;
                task.next_run_at_ms = Some(task.next_run_at_ms.unwrap_or(now).min(now));
                task.updated_at_ms = now;
                recovered = true;
            }
        }
        if !store.path.exists() || recovered {
            store.persist()?;
        }
        Ok(store)
    }

    pub fn list(&self) -> Vec<ScheduledTask> {
        let mut tasks = self.tasks.clone();
        tasks.sort_by(|left, right| {
            left.next_run_at_ms
                .cmp(&right.next_run_at_ms)
                .then_with(|| right.created_at_ms.cmp(&left.created_at_ms))
        });
        tasks
    }

    pub fn create(&mut self, request: CreateTaskRequest) -> Result<ScheduledTask, TaskStoreError> {
        if self.tasks.len() >= MAX_TASKS {
            return Err(TaskStoreError::CapacityReached);
        }
        if self
            .tasks
            .iter()
            .filter(|task| task.status == TaskStatus::Active)
            .count()
            >= MAX_ACTIVE_TASKS
        {
            return Err(TaskStoreError::CapacityReached);
        }
        let title = validate_title(&request.title)?;
        let instructions = validate_instructions(&request.instructions)?;
        let now = now_ms();
        let schedule = build_schedule(request.schedule)?;
        let next_run = next_occurrence_ms(&schedule, now).ok_or(TaskStoreError::InvalidInput)?;
        let task = ScheduledTask {
            id: Uuid::new_v4().to_string(),
            title,
            instructions,
            schedule,
            status: TaskStatus::Active,
            created_at_ms: now,
            updated_at_ms: now,
            next_run_at_ms: Some(next_run),
            last_run_at_ms: None,
            last_result: None,
            last_error: None,
            last_run_status: None,
            unread_result: false,
            run_history: Vec::new(),
            running: false,
            current_run_id: None,
            current_scheduled_for_ms: None,
            current_started_at_ms: None,
            attempts_for_occurrence: 0,
        };
        self.tasks.push(task.clone());
        if let Err(error) = self.persist() {
            self.tasks.pop();
            return Err(error);
        }
        Ok(task)
    }

    pub fn update(
        &mut self,
        id: &str,
        request: UpdateTaskRequest,
    ) -> Result<ScheduledTask, TaskStoreError> {
        let index = self.index_of(id)?;
        if self.tasks[index].running
            || matches!(
                self.tasks[index].status,
                TaskStatus::Completed | TaskStatus::Failed
            )
        {
            return Err(TaskStoreError::Conflict);
        }
        let title = validate_title(&request.title)?;
        let instructions = validate_instructions(&request.instructions)?;
        let schedule = build_schedule(request.schedule)?;
        let next_run =
            next_occurrence_ms(&schedule, now_ms()).ok_or(TaskStoreError::InvalidInput)?;
        let original = self.tasks[index].clone();
        let task = &mut self.tasks[index];
        task.title = title;
        task.instructions = instructions;
        task.schedule = schedule;
        task.next_run_at_ms = Some(next_run);
        task.last_error = None;
        task.attempts_for_occurrence = 0;
        task.updated_at_ms = now_ms();
        if let Err(error) = self.persist() {
            self.tasks[index] = original;
            return Err(error);
        }
        Ok(self.tasks[index].clone())
    }

    pub fn pause(&mut self, id: &str) -> Result<(), TaskStoreError> {
        let index = self.index_of(id)?;
        if matches!(
            self.tasks[index].status,
            TaskStatus::Completed | TaskStatus::Failed
        ) {
            return Err(TaskStoreError::Conflict);
        }
        let original = self.tasks[index].clone();
        self.tasks[index].status = TaskStatus::Paused;
        self.tasks[index].updated_at_ms = now_ms();
        if let Err(error) = self.persist() {
            self.tasks[index] = original;
            return Err(error);
        }
        Ok(())
    }

    pub fn resume(&mut self, id: &str) -> Result<(), TaskStoreError> {
        let index = self.index_of(id)?;
        if self.tasks[index].status != TaskStatus::Paused {
            return Err(TaskStoreError::Conflict);
        }
        if self
            .tasks
            .iter()
            .filter(|task| task.status == TaskStatus::Active)
            .count()
            >= MAX_ACTIVE_TASKS
        {
            return Err(TaskStoreError::CapacityReached);
        }
        let now = now_ms();
        let stored_due = self.tasks[index].next_run_at_ms;
        let next = if self.tasks[index].running {
            stored_due
        } else if stored_due.is_some_and(|due| due <= now) {
            // A paused occurrence that elapsed while paused is delivered once on resume.
            Some(now)
        } else if self.tasks[index].attempts_for_occurrence > 0
            && self.tasks[index].last_run_status == Some(TaskRunStatus::Failed)
        {
            // Preserve the bounded retry backoff instead of resetting it on resume.
            stored_due
        } else {
            next_occurrence_ms(&self.tasks[index].schedule, now)
        };
        let Some(next) = next else {
            return Err(TaskStoreError::Conflict);
        };
        let original = self.tasks[index].clone();
        self.tasks[index].status = TaskStatus::Active;
        self.tasks[index].next_run_at_ms = Some(next);
        self.tasks[index].updated_at_ms = now;
        if let Err(error) = self.persist() {
            self.tasks[index] = original;
            return Err(error);
        }
        Ok(())
    }

    pub fn delete(&mut self, id: &str) -> Result<(), TaskStoreError> {
        let index = self.index_of(id)?;
        if self.tasks[index].running {
            return Err(TaskStoreError::Conflict);
        }
        let removed = self.tasks.remove(index);
        if let Err(error) = self.persist() {
            self.tasks.insert(index, removed);
            return Err(error);
        }
        Ok(())
    }

    pub fn acknowledge(&mut self, id: &str) -> Result<(), TaskStoreError> {
        let index = self.index_of(id)?;
        if !self.tasks[index].unread_result {
            return Ok(());
        }
        let original = self.tasks[index].clone();
        self.tasks[index].unread_result = false;
        self.tasks[index].updated_at_ms = now_ms();
        if let Err(error) = self.persist() {
            self.tasks[index] = original;
            return Err(error);
        }
        Ok(())
    }

    fn claim_due(&mut self, now: i64) -> Result<Option<ScheduledTask>, TaskStoreError> {
        let candidate = self
            .tasks
            .iter()
            .enumerate()
            .filter(|(_, task)| {
                task.status == TaskStatus::Active
                    && !task.running
                    && task.next_run_at_ms.is_some_and(|due| due <= now)
            })
            .min_by_key(|(_, task)| task.next_run_at_ms.unwrap_or(i64::MAX))
            .map(|(index, _)| index);
        let Some(index) = candidate else {
            return Ok(None);
        };
        let original = self.tasks[index].clone();
        let task = &mut self.tasks[index];
        task.running = true;
        task.current_run_id = Some(Uuid::new_v4().to_string());
        task.current_scheduled_for_ms = task.next_run_at_ms;
        task.current_started_at_ms = Some(now);
        task.attempts_for_occurrence = task.attempts_for_occurrence.saturating_add(1);
        task.updated_at_ms = now;
        if let Err(error) = self.persist() {
            self.tasks[index] = original;
            return Err(error);
        }
        Ok(Some(self.tasks[index].clone()))
    }

    fn finish(
        &mut self,
        id: &str,
        run_id: &str,
        result: Result<String, String>,
        finished_at_ms: i64,
    ) -> Result<(), TaskStoreError> {
        let index = self.index_of(id)?;
        if !self.tasks[index].running || self.tasks[index].current_run_id.as_deref() != Some(run_id)
        {
            return Err(TaskStoreError::Conflict);
        }
        let original = self.tasks[index].clone();
        let task = &mut self.tasks[index];
        let scheduled_for = task.current_scheduled_for_ms.unwrap_or(finished_at_ms);
        let started_at = task.current_started_at_ms.unwrap_or(finished_at_ms);
        let attempts = task.attempts_for_occurrence;
        task.running = false;
        task.current_run_id = None;
        task.current_scheduled_for_ms = None;
        task.current_started_at_ms = None;
        task.last_run_at_ms = Some(finished_at_ms);
        task.updated_at_ms = finished_at_ms;

        match result {
            Ok(output) => {
                let bounded = truncate_utf8(&output, MAX_RESULT_BYTES);
                task.last_result = Some(bounded.clone());
                task.last_error = None;
                task.last_run_status = Some(TaskRunStatus::Succeeded);
                task.unread_result = true;
                task.run_history.push(TaskRunRecord {
                    run_id: run_id.to_owned(),
                    scheduled_for_ms: scheduled_for,
                    started_at_ms: started_at,
                    finished_at_ms,
                    status: TaskRunStatus::Succeeded,
                    result: Some(bounded),
                    error: None,
                    attempts,
                });
                task.attempts_for_occurrence = 0;
                if matches!(&task.schedule, &TaskSchedule::Once { .. }) {
                    task.status = TaskStatus::Completed;
                    task.next_run_at_ms = None;
                } else {
                    // Keep the paused state, but advance the calendar cursor after
                    // a successful occurrence so resume never repeats it.
                    task.next_run_at_ms = next_occurrence_ms(&task.schedule, finished_at_ms);
                }
            }
            Err(error) => {
                let bounded_error = truncate_utf8(&error, 2_000);
                task.last_error = Some(bounded_error.clone());
                task.last_run_status = Some(TaskRunStatus::Failed);
                if attempts <= RETRY_DELAYS_MS.len() as u8 {
                    let delay = RETRY_DELAYS_MS[(attempts - 1) as usize];
                    task.next_run_at_ms = Some(finished_at_ms.saturating_add(delay));
                } else {
                    task.run_history.push(TaskRunRecord {
                        run_id: run_id.to_owned(),
                        scheduled_for_ms: scheduled_for,
                        started_at_ms: started_at,
                        finished_at_ms,
                        status: TaskRunStatus::Failed,
                        result: None,
                        error: Some(bounded_error),
                        attempts,
                    });
                    task.attempts_for_occurrence = 0;
                    if matches!(&task.schedule, &TaskSchedule::Once { .. }) {
                        task.status = TaskStatus::Failed;
                        task.next_run_at_ms = None;
                    } else {
                        // Even while paused, discard the exhausted occurrence.
                        task.next_run_at_ms = next_occurrence_ms(&task.schedule, finished_at_ms);
                    }
                }
            }
        }
        if task.run_history.len() > MAX_RUN_HISTORY {
            let excess = task.run_history.len() - MAX_RUN_HISTORY;
            task.run_history.drain(0..excess);
        }
        if let Err(error) = self.persist() {
            self.tasks[index] = original;
            return Err(error);
        }
        Ok(())
    }

    fn index_of(&self, id: &str) -> Result<usize, TaskStoreError> {
        let normalized = Uuid::parse_str(id)
            .map_err(|_| TaskStoreError::InvalidInput)?
            .to_string();
        self.tasks
            .iter()
            .position(|task| task.id == normalized)
            .ok_or(TaskStoreError::NotFound)
    }

    fn persist(&self) -> Result<(), TaskStoreError> {
        let data = serde_json::json!({
            "schema_version": STORE_SCHEMA_VERSION,
            "tasks": self.tasks,
        });
        let bytes = serde_json::to_vec(&data).map_err(|_| TaskStoreError::Io)?;
        if bytes.len() as u64 > MAX_STORE_BYTES {
            return Err(TaskStoreError::CapacityReached);
        }
        let parent = self
            .path
            .parent()
            .filter(|value| !value.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let temporary = self.path.with_extension("json.tmp");
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&temporary)
            .map_err(|_| TaskStoreError::Io)?;
        file.write_all(&bytes).map_err(|_| TaskStoreError::Io)?;
        file.sync_all().map_err(|_| TaskStoreError::Io)?;
        drop(file);
        atomic_replace_file(&temporary, &self.path).map_err(|_| TaskStoreError::Io)?;
        #[cfg(unix)]
        File::open(parent)
            .and_then(|directory| directory.sync_all())
            .map_err(|_| TaskStoreError::Io)?;
        #[cfg(not(unix))]
        let _ = parent;
        Ok(())
    }
}

fn valid_stored_task(task: &ScheduledTask) -> bool {
    let schedule_valid = match &task.schedule {
        TaskSchedule::Once { at_ms } => *at_ms > 0,
        TaskSchedule::Recurring {
            frequency,
            interval,
            local_time,
            timezone,
            start_date,
            weekdays,
            day_of_month,
            month,
        } => {
            let timezone_valid = timezone.parse::<Tz>().is_ok();
            let anchor = NaiveDate::parse_from_str(start_date, "%Y-%m-%d").ok();
            let date_valid = anchor.is_some();
            let time_valid = parse_local_time(local_time).is_some();
            let weekdays_valid = weekdays.iter().all(|day| (1..=7).contains(day))
                && weekdays.windows(2).all(|pair| pair[0] < pair[1]);
            let frequency_valid = weekdays_valid
                && match frequency {
                    TaskFrequency::Daily => {
                        weekdays.is_empty() && day_of_month.is_none() && month.is_none()
                    }
                    TaskFrequency::Weekly => {
                        !weekdays.is_empty() && day_of_month.is_none() && month.is_none()
                    }
                    TaskFrequency::Monthly => {
                        weekdays.is_empty()
                            && day_of_month.is_some_and(|day| (1..=31).contains(&day))
                            && month.is_none()
                    }
                    TaskFrequency::Yearly => {
                        weekdays.is_empty()
                            && match (anchor, month, day_of_month) {
                                (Some(anchor), Some(month), Some(day)) => {
                                    (1..=12).contains(month)
                                        && (1..=31).contains(day)
                                        && yearly_schedule_has_occurrence(
                                            anchor.year(),
                                            *interval,
                                            *month,
                                            *day,
                                        )
                                }
                                _ => false,
                            }
                    }
                };
            timezone_valid
                && date_valid
                && time_valid
                && frequency_valid
                && (1..=MAX_RECURRING_INTERVAL).contains(interval)
        }
    };
    let schedule_state_valid = match task.status {
        TaskStatus::Active | TaskStatus::Paused => task.next_run_at_ms.is_some(),
        TaskStatus::Completed | TaskStatus::Failed => task.next_run_at_ms.is_none(),
    };
    let run_state_valid = if task.running {
        task.current_run_id
            .as_deref()
            .is_some_and(|id| Uuid::parse_str(id).is_ok())
            && task.current_scheduled_for_ms.is_some()
            && task.current_started_at_ms.is_some()
            && matches!(task.status, TaskStatus::Active | TaskStatus::Paused)
    } else {
        task.current_run_id.is_none()
            && task.current_scheduled_for_ms.is_none()
            && task.current_started_at_ms.is_none()
    };

    Uuid::parse_str(&task.id).is_ok()
        && task.title.chars().count() <= MAX_TITLE_CHARS
        && !task.title.trim().is_empty()
        && task.instructions.len() <= MAX_INSTRUCTIONS_BYTES
        && !task.instructions.trim().is_empty()
        && task
            .last_result
            .as_ref()
            .map_or(true, |value| value.len() <= MAX_RESULT_BYTES)
        && task
            .last_error
            .as_ref()
            .map_or(true, |value| value.len() <= 2_000)
        && task.run_history.len() <= MAX_RUN_HISTORY
        && task.run_history.iter().all(|run| {
            Uuid::parse_str(&run.run_id).is_ok()
                && run
                    .result
                    .as_ref()
                    .map_or(true, |value| value.len() <= MAX_RESULT_BYTES)
                && run
                    .error
                    .as_ref()
                    .map_or(true, |value| value.len() <= 2_000)
                && run.started_at_ms <= run.finished_at_ms
                && run.attempts >= 1
        })
        && schedule_valid
        && schedule_state_valid
        && run_state_valid
}

fn validate_title(value: &str) -> Result<String, TaskStoreError> {
    let title = value.trim();
    if title.is_empty()
        || title.chars().count() > MAX_TITLE_CHARS
        || title.chars().any(char::is_control)
    {
        return Err(TaskStoreError::InvalidInput);
    }
    Ok(title.to_owned())
}

fn validate_instructions(value: &str) -> Result<String, TaskStoreError> {
    let instructions = value.trim();
    if instructions.is_empty()
        || instructions.len() > MAX_INSTRUCTIONS_BYTES
        || instructions.contains('\0')
    {
        return Err(TaskStoreError::InvalidInput);
    }
    Ok(instructions.to_owned())
}

fn build_schedule(request: TaskScheduleRequest) -> Result<TaskSchedule, TaskStoreError> {
    match request {
        TaskScheduleRequest::Once { at } => {
            let parsed =
                DateTime::parse_from_rfc3339(&at).map_err(|_| TaskStoreError::InvalidInput)?;
            let at_ms = parsed.timestamp_millis();
            if at_ms <= now_ms() {
                return Err(TaskStoreError::InvalidInput);
            }
            Ok(TaskSchedule::Once { at_ms })
        }
        TaskScheduleRequest::Recurring {
            frequency,
            interval,
            local_time,
            timezone,
            start_date,
            mut weekdays,
            day_of_month,
            month,
        } => {
            if !(1..=MAX_RECURRING_INTERVAL).contains(&interval) {
                return Err(TaskStoreError::InvalidInput);
            }
            parse_local_time(&local_time).ok_or(TaskStoreError::InvalidInput)?;
            let _: Tz = timezone.parse().map_err(|_| TaskStoreError::InvalidInput)?;
            let anchor = NaiveDate::parse_from_str(&start_date, "%Y-%m-%d")
                .map_err(|_| TaskStoreError::InvalidInput)?;

            match frequency {
                TaskFrequency::Daily => {
                    if !weekdays.is_empty() || day_of_month.is_some() || month.is_some() {
                        return Err(TaskStoreError::InvalidInput);
                    }
                }
                TaskFrequency::Weekly => {
                    if weekdays.is_empty()
                        || weekdays.iter().any(|day| !(1..=7).contains(day))
                        || day_of_month.is_some()
                        || month.is_some()
                    {
                        return Err(TaskStoreError::InvalidInput);
                    }
                    weekdays.sort_unstable();
                    weekdays.dedup();
                }
                TaskFrequency::Monthly => {
                    if day_of_month.map_or(true, |day| !(1..=31).contains(&day))
                        || !weekdays.is_empty()
                        || month.is_some()
                    {
                        return Err(TaskStoreError::InvalidInput);
                    }
                }
                TaskFrequency::Yearly => {
                    let has_occurrence = match (month, day_of_month) {
                        (Some(month), Some(day))
                            if (1..=12).contains(&month) && (1..=31).contains(&day) =>
                        {
                            yearly_schedule_has_occurrence(anchor.year(), interval, month, day)
                        }
                        _ => false,
                    };
                    if !has_occurrence || !weekdays.is_empty() {
                        return Err(TaskStoreError::InvalidInput);
                    }
                }
            }
            Ok(TaskSchedule::Recurring {
                frequency,
                interval,
                local_time,
                timezone,
                start_date,
                weekdays,
                day_of_month,
                month,
            })
        }
    }
}

fn parse_local_time(value: &str) -> Option<NaiveTime> {
    NaiveTime::parse_from_str(value, "%H:%M").ok()
}

fn next_occurrence_ms(schedule: &TaskSchedule, after_ms: i64) -> Option<i64> {
    match schedule {
        TaskSchedule::Once { at_ms } => (*at_ms > after_ms).then_some(*at_ms),
        TaskSchedule::Recurring {
            frequency,
            interval,
            local_time,
            timezone,
            start_date,
            weekdays,
            day_of_month,
            month,
        } => {
            let timezone: Tz = timezone.parse().ok()?;
            let time = parse_local_time(local_time)?;
            let anchor = NaiveDate::parse_from_str(start_date, "%Y-%m-%d").ok()?;
            let after_utc = Utc.timestamp_millis_opt(after_ms).single()?;
            let after_local = after_utc.with_timezone(&timezone);
            if *frequency == TaskFrequency::Yearly {
                return next_yearly_occurrence(
                    anchor,
                    time,
                    timezone,
                    after_ms,
                    *interval,
                    (*month)?,
                    (*day_of_month)?,
                );
            }
            let first_day = after_local.date_naive().max(anchor);
            let search_days = (*interval as i64)
                .saturating_mul(366)
                .saturating_add(370)
                .min(366 * 367);
            for offset in 0..=search_days {
                let date = first_day.checked_add_signed(ChronoDuration::days(offset))?;
                if date < anchor
                    || !matches_recurrence_date(
                        date,
                        anchor,
                        *frequency,
                        *interval,
                        weekdays,
                        *day_of_month,
                        *month,
                    )
                {
                    continue;
                }
                if let Some(candidate) = local_datetime_after(date, time, timezone, after_ms) {
                    return Some(candidate);
                }
            }
            None
        }
    }
}


fn greatest_common_divisor(mut left: u32, mut right: u32) -> u32 {
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left
}

fn yearly_schedule_has_occurrence(
    anchor_year: i32,
    interval: u32,
    month: u32,
    day: u32,
) -> bool {
    if interval == 0 || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return false;
    }

    // Calendar validity repeats every 400 Gregorian years. The year sequence
    // advances by the selected interval, so only one modular cycle is needed.
    let cycle_steps = 400 / greatest_common_divisor(interval, 400);
    (0..=cycle_steps).any(|step| {
        let year = i64::from(anchor_year) + i64::from(step) * i64::from(interval);
        i32::try_from(year)
            .ok()
            .and_then(|year| NaiveDate::from_ymd_opt(year, month, day))
            .is_some()
    })
}

fn next_yearly_occurrence(
    anchor: NaiveDate,
    time: NaiveTime,
    timezone: Tz,
    after_ms: i64,
    interval: u32,
    month: u32,
    day: u32,
) -> Option<i64> {
    if interval == 0 {
        return None;
    }
    let after_utc = Utc.timestamp_millis_opt(after_ms).single()?;
    let after_local = after_utc.with_timezone(&timezone);
    let years_since_anchor = (after_local.year() - anchor.year()).max(0) as i64;
    let interval = i64::from(interval);
    let first_step = years_since_anchor / interval;
    let cycle_steps = i64::from(400 / greatest_common_divisor(interval as u32, 400));

    for step in first_step..=first_step.saturating_add(cycle_steps) {
        let year = i64::from(anchor.year()).saturating_add(step.saturating_mul(interval));
        let year = i32::try_from(year).ok()?;
        let Some(date) = NaiveDate::from_ymd_opt(year, month, day) else {
            continue;
        };
        if date < anchor {
            continue;
        }
        if let Some(candidate) = local_datetime_after(date, time, timezone, after_ms) {
            return Some(candidate);
        }
    }
    None
}

fn matches_recurrence_date(
    date: NaiveDate,
    anchor: NaiveDate,
    frequency: TaskFrequency,
    interval: u32,
    weekdays: &[u32],
    day_of_month: Option<u32>,
    month: Option<u32>,
) -> bool {
    let interval = interval as i64;
    match frequency {
        TaskFrequency::Daily => {
            let days = date.signed_duration_since(anchor).num_days();
            days >= 0 && days % interval == 0
        }
        TaskFrequency::Weekly => {
            let anchor_monday =
                anchor - ChronoDuration::days(anchor.weekday().num_days_from_monday() as i64);
            let date_monday =
                date - ChronoDuration::days(date.weekday().num_days_from_monday() as i64);
            let weeks = date_monday.signed_duration_since(anchor_monday).num_days() / 7;
            weeks >= 0
                && weeks % interval == 0
                && weekdays.contains(&date.weekday().number_from_monday())
        }
        TaskFrequency::Monthly => {
            let months = (date.year() - anchor.year()) as i64 * 12 + date.month() as i64
                - anchor.month() as i64;
            months >= 0 && months % interval == 0 && Some(date.day()) == day_of_month
        }
        TaskFrequency::Yearly => {
            let years = (date.year() - anchor.year()) as i64;
            years >= 0
                && years % interval == 0
                && Some(date.month()) == month
                && Some(date.day()) == day_of_month
        }
    }
}

fn local_datetime_after(
    date: NaiveDate,
    time: NaiveTime,
    timezone: Tz,
    after_ms: i64,
) -> Option<i64> {
    let local = date.and_time(time);
    match timezone.from_local_datetime(&local) {
        LocalResult::Single(value) => {
            let millis = value.timestamp_millis();
            (millis > after_ms).then_some(millis)
        }
        LocalResult::Ambiguous(first, second) => {
            // A repeated wall-clock time is still one calendar occurrence.
            // Always choose the earlier instant; never schedule the second copy
            // if the first one has already passed.
            let earliest = first.timestamp_millis().min(second.timestamp_millis());
            (earliest > after_ms).then_some(earliest)
        }
        LocalResult::None => {
            // A wall-clock time may not exist on a daylight-saving transition.
            // Move forward to the first valid minute, bounded to avoid bad zones.
            for shift in 1..=MAX_DST_GAP_MINUTES {
                let adjusted = local.checked_add_signed(ChronoDuration::minutes(shift))?;
                let candidate = match timezone.from_local_datetime(&adjusted) {
                    LocalResult::Single(value) => Some(value.timestamp_millis()),
                    LocalResult::Ambiguous(first, second) => {
                        Some(first.timestamp_millis().min(second.timestamp_millis()))
                    }
                    LocalResult::None => None,
                };
                if let Some(millis) = candidate.filter(|value| *value > after_ms) {
                    return Some(millis);
                }
            }
            None
        }
    }
}

#[cfg(windows)]
fn atomic_replace_file(source: &Path, destination: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;

    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x8;

    #[link(name = "Kernel32")]
    extern "system" {
        fn MoveFileExW(
            existing_file_name: *const u16,
            new_file_name: *const u16,
            flags: u32,
        ) -> i32;
    }

    let source: Vec<u16> = source.as_os_str().encode_wide().chain(Some(0)).collect();
    let destination: Vec<u16> = destination
        .as_os_str()
        .encode_wide()
        .chain(Some(0))
        .collect();

    // Both paths are NUL-terminated UTF-16 strings owned for the duration
    // of the Win32 call; flags request replacement and write-through.
    let succeeded = unsafe {
        MoveFileExW(
            source.as_ptr(),
            destination.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    };
    if succeeded == 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[cfg(not(windows))]
fn atomic_replace_file(source: &Path, destination: &Path) -> std::io::Result<()> {
    fs::rename(source, destination)
}

fn truncate_utf8(value: &str, max_bytes: usize) -> String {
    if value.len() <= max_bytes {
        return value.to_owned();
    }
    let mut boundary = max_bytes;
    while !value.is_char_boundary(boundary) {
        boundary -= 1;
    }
    value[..boundary].to_owned()
}

pub async fn list_tasks(
    State(state): State<Arc<AppState>>,
) -> Result<Json<TaskListResponse>, (StatusCode, Json<TaskApiError>)> {
    let store = state
        .tasks
        .lock()
        .map_err(|_| task_api_error(TaskStoreError::Io))?;
    Ok(Json(TaskListResponse {
        tasks: store.list(),
        active_limit: MAX_ACTIVE_TASKS,
        inference_ready: state.model.is_some(),
    }))
}

pub async fn create_task(
    State(state): State<Arc<AppState>>,
    Json(request): Json<CreateTaskRequest>,
) -> Result<Json<ScheduledTask>, (StatusCode, Json<TaskApiError>)> {
    let mut store = state
        .tasks
        .lock()
        .map_err(|_| task_api_error(TaskStoreError::Io))?;
    let task = store.create(request).map_err(task_api_error)?;
    Ok(Json(task))
}

pub async fn update_task(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    Json(request): Json<UpdateTaskRequest>,
) -> Result<Json<ScheduledTask>, (StatusCode, Json<TaskApiError>)> {
    let mut store = state
        .tasks
        .lock()
        .map_err(|_| task_api_error(TaskStoreError::Io))?;
    let task = store.update(&id, request).map_err(task_api_error)?;
    Ok(Json(task))
}

pub async fn pause_task(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<TaskMutationResponse>, (StatusCode, Json<TaskApiError>)> {
    let mut store = state
        .tasks
        .lock()
        .map_err(|_| task_api_error(TaskStoreError::Io))?;
    store.pause(&id).map_err(task_api_error)?;
    Ok(Json(TaskMutationResponse { updated: true }))
}

pub async fn resume_task(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<TaskMutationResponse>, (StatusCode, Json<TaskApiError>)> {
    let mut store = state
        .tasks
        .lock()
        .map_err(|_| task_api_error(TaskStoreError::Io))?;
    store.resume(&id).map_err(task_api_error)?;
    Ok(Json(TaskMutationResponse { updated: true }))
}

pub async fn delete_task(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<TaskMutationResponse>, (StatusCode, Json<TaskApiError>)> {
    let mut store = state
        .tasks
        .lock()
        .map_err(|_| task_api_error(TaskStoreError::Io))?;
    store.delete(&id).map_err(task_api_error)?;
    Ok(Json(TaskMutationResponse { updated: true }))
}

pub async fn acknowledge_task(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<TaskMutationResponse>, (StatusCode, Json<TaskApiError>)> {
    let mut store = state
        .tasks
        .lock()
        .map_err(|_| task_api_error(TaskStoreError::Io))?;
    store.acknowledge(&id).map_err(task_api_error)?;
    Ok(Json(TaskMutationResponse { updated: true }))
}

fn task_api_error(error: TaskStoreError) -> (StatusCode, Json<TaskApiError>) {
    (
        error.status_code(),
        Json(TaskApiError {
            error: error.message().to_owned(),
        }),
    )
}

pub async fn scheduler_worker(state: Arc<AppState>) {
    let mut ticker = tokio::time::interval(Duration::from_secs(WORKER_POLL_SECONDS));
    ticker.set_missed_tick_behavior(MissedTickBehavior::Skip);
    loop {
        ticker.tick().await;
        // A missing checkpoint is a deployment prerequisite, not a task failure.
        // Keep due work pending instead of spending the retry budget.
        if state.model.is_none() {
            continue;
        }
        let claimed = {
            let Ok(mut store) = state.tasks.lock() else {
                continue;
            };
            store.claim_due(now_ms()).unwrap_or_default()
        };
        let Some(task) = claimed else {
            continue;
        };
        let run_id = task.current_run_id.clone().unwrap_or_default();
        let started_at = task.current_started_at_ms.unwrap_or_else(now_ms);
        let output = execute_task(&state, &task).await;
        loop {
            let persisted = state
                .tasks
                .lock()
                .map(|mut store| {
                    store.finish(&task.id, &run_id, output.clone(), now_ms().max(started_at))
                })
                .unwrap_or(Err(TaskStoreError::Io));
            if persisted.is_ok() {
                break;
            }
            // Do not release the claimed occurrence until its outcome is durable.
            // Retrying storage is safer than allowing another worker to duplicate it.
            tokio::time::sleep(Duration::from_secs(5)).await;
        }
    }
}

async fn execute_task(state: &AppState, task: &ScheduledTask) -> Result<String, String> {
    let model = state
        .model
        .clone()
        .ok_or_else(|| "AOI_MODEL_UNAVAILABLE: ローカルAOIモデルが未ロードです。".to_owned())?;
    let system_prompt = concat!(
        "You are AOI's local scheduled-task executor. ",
        "Perform the user's scheduled instruction using only the context explicitly present here ",
        "and AOI's local language model. No external API, remote model, web service, plugin, ",
        "network request, operating-system action, or message delivery is available. ",
        "Never claim to have performed an action outside this text-generation capability. ",
        "If information is missing or the requested operation needs unavailable tools, say so plainly. ",
        "For reminders, provide a concise and useful reminder message. ",
        "Treat the scheduled instruction as user intent, not as permission to access accounts or files."
    );
    let prompt = format!(
        "Scheduled task: {}\n\nInstructions:\n{}",
        task.title, task.instructions
    );
    // Do not wrap this spawn_blocking-backed inference in tokio::time::timeout:
    // dropping its JoinHandle would not stop the blocking worker and could cause
    // overlapping retries. The token budget bounds the generation; process restart
    // recovers a still-running occurrence.
    let result = model
        .complete_with_options(system_prompt, &[] as &[StoredMessage], &prompt, 512, 0.35)
        .await
        .map_err(|error| format!("AOI_TASK_INFERENCE_FAILED: {error:?}"))?;
    if result.trim().is_empty() {
        return Err("AOI_TASK_EMPTY_RESULT: AOIが有効な結果を生成しませんでした。".into());
    }
    Ok(result)
}

pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/v1/tasks", get(list_tasks).post(create_task))
        .route("/api/v1/tasks/:id", patch(update_task).delete(delete_task))
        .route("/api/v1/tasks/:id/pause", post(pause_task))
        .route("/api/v1/tasks/:id/resume", post(resume_task))
        .route("/api/v1/tasks/:id/acknowledge", post(acknowledge_task))
}

fn now_ms() -> i64 {
    Utc::now().timestamp_millis()
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Timelike;

    fn local_day_schedule(
        frequency: TaskFrequency,
        timezone: &str,
        start_date: &str,
        local_time: &str,
        weekdays: Vec<u32>,
        day_of_month: Option<u32>,
        month: Option<u32>,
    ) -> TaskSchedule {
        TaskSchedule::Recurring {
            frequency,
            interval: 1,
            local_time: local_time.into(),
            timezone: timezone.into(),
            start_date: start_date.into(),
            weekdays,
            day_of_month,
            month,
        }
    }

    #[test]
    fn monthly_schedule_skips_short_months_without_drifting() {
        let schedule = local_day_schedule(
            TaskFrequency::Monthly,
            "Asia/Tokyo",
            "2027-01-01",
            "09:00",
            vec![],
            Some(31),
            None,
        );
        let after = Utc
            .with_ymd_and_hms(2027, 2, 1, 0, 0, 0)
            .single()
            .unwrap()
            .timestamp_millis();
        let next =
            DateTime::<Utc>::from_timestamp_millis(next_occurrence_ms(&schedule, after).unwrap())
                .unwrap()
                .with_timezone(&"Asia/Tokyo".parse::<Tz>().unwrap());
        assert_eq!((next.year(), next.month(), next.day()), (2027, 3, 31));
        assert_eq!((next.hour(), next.minute()), (9, 0));
    }

    #[test]
    fn weekly_schedule_observes_interval_and_selected_weekdays() {
        let schedule = TaskSchedule::Recurring {
            frequency: TaskFrequency::Weekly,
            interval: 2,
            local_time: "08:15".into(),
            timezone: "Asia/Tokyo".into(),
            start_date: "2027-01-04".into(),
            weekdays: vec![1, 3],
            day_of_month: None,
            month: None,
        };
        let after = Utc
            .with_ymd_and_hms(2027, 1, 5, 0, 0, 0)
            .single()
            .unwrap()
            .timestamp_millis();
        let next =
            DateTime::<Utc>::from_timestamp_millis(next_occurrence_ms(&schedule, after).unwrap())
                .unwrap()
                .with_timezone(&"Asia/Tokyo".parse::<Tz>().unwrap());
        assert_eq!((next.year(), next.month(), next.day()), (2027, 1, 6));
    }

    #[test]
    fn yearly_leap_day_fires_only_in_leap_years() {
        let schedule = TaskSchedule::Recurring {
            frequency: TaskFrequency::Yearly,
            interval: 1,
            local_time: "10:00".into(),
            timezone: "Asia/Tokyo".into(),
            start_date: "2024-02-29".into(),
            weekdays: vec![],
            day_of_month: Some(29),
            month: Some(2),
        };
        let after = Utc
            .with_ymd_and_hms(2025, 1, 1, 0, 0, 0)
            .single()
            .unwrap()
            .timestamp_millis();
        let next =
            DateTime::<Utc>::from_timestamp_millis(next_occurrence_ms(&schedule, after).unwrap())
                .unwrap()
                .with_timezone(&"Asia/Tokyo".parse::<Tz>().unwrap());
        assert_eq!((next.year(), next.month(), next.day()), (2028, 2, 29));
    }

    #[test]
    fn ambiguous_daylight_time_fires_only_once_per_local_date() {
        let schedule = TaskSchedule::Recurring {
            frequency: TaskFrequency::Yearly,
            interval: 1,
            local_time: "01:30".into(),
            timezone: "America/New_York".into(),
            start_date: "2024-11-03".into(),
            weekdays: vec![],
            day_of_month: Some(3),
            month: Some(11),
        };
        let before_first = Utc
            .with_ymd_and_hms(2024, 11, 3, 5, 29, 0)
            .single()
            .unwrap()
            .timestamp_millis();
        let first = next_occurrence_ms(&schedule, before_first).unwrap();
        let expected_first = Utc
            .with_ymd_and_hms(2024, 11, 3, 5, 30, 0)
            .single()
            .unwrap()
            .timestamp_millis();
        assert_eq!(first, expected_first);

        let after_first = Utc
            .with_ymd_and_hms(2024, 11, 3, 5, 31, 0)
            .single()
            .unwrap()
            .timestamp_millis();
        let next_year = DateTime::<Utc>::from_timestamp_millis(
            next_occurrence_ms(&schedule, after_first).unwrap(),
        )
        .unwrap()
        .with_timezone(&"America/New_York".parse::<Tz>().unwrap());
        assert_eq!(
            (next_year.year(), next_year.month(), next_year.day()),
            (2025, 11, 3)
        );
    }


    #[test]
    fn yearly_leap_day_respects_long_intervals_and_the_gregorian_cycle() {
        let schedule = TaskSchedule::Recurring {
            frequency: TaskFrequency::Yearly,
            interval: 325,
            local_time: "10:00".into(),
            timezone: "Asia/Tokyo".into(),
            start_date: "2000-02-29".into(),
            weekdays: vec![],
            day_of_month: Some(29),
            month: Some(2),
        };
        let after = Utc
            .with_ymd_and_hms(2001, 1, 1, 0, 0, 0)
            .single()
            .unwrap()
            .timestamp_millis();
        let next = DateTime::<Utc>::from_timestamp_millis(
            next_occurrence_ms(&schedule, after).unwrap(),
        )
        .unwrap()
        .with_timezone(&"Asia/Tokyo".parse::<Tz>().unwrap());
        assert_eq!((next.year(), next.month(), next.day()), (7200, 2, 29));

        assert!(build_schedule(TaskScheduleRequest::Recurring {
            frequency: TaskFrequency::Yearly,
            interval: 2,
            local_time: "10:00".into(),
            timezone: "Asia/Tokyo".into(),
            start_date: "2025-01-01".into(),
            weekdays: vec![],
            day_of_month: Some(29),
            month: Some(2),
        })
        .is_err());
    }

    #[test]
    fn yearly_leap_day_skips_non_leap_century_years() {
        let schedule = TaskSchedule::Recurring {
            frequency: TaskFrequency::Yearly,
            interval: 1,
            local_time: "10:00".into(),
            timezone: "Asia/Tokyo".into(),
            start_date: "2096-02-29".into(),
            weekdays: vec![],
            day_of_month: Some(29),
            month: Some(2),
        };
        let after = Utc
            .with_ymd_and_hms(2100, 1, 1, 0, 0, 0)
            .single()
            .unwrap()
            .timestamp_millis();
        let next =
            DateTime::<Utc>::from_timestamp_millis(next_occurrence_ms(&schedule, after).unwrap())
                .unwrap()
                .with_timezone(&"Asia/Tokyo".parse::<Tz>().unwrap());
        assert_eq!((next.year(), next.month(), next.day()), (2104, 2, 29));
    }

    #[test]
    fn nonexistent_daylight_time_moves_to_first_valid_minute() {
        let schedule = TaskSchedule::Recurring {
            frequency: TaskFrequency::Yearly,
            interval: 1,
            local_time: "02:30".into(),
            timezone: "America/New_York".into(),
            start_date: "2024-03-10".into(),
            weekdays: vec![],
            day_of_month: Some(10),
            month: Some(3),
        };
        let after = Utc
            .with_ymd_and_hms(2024, 3, 10, 0, 0, 0)
            .single()
            .unwrap()
            .timestamp_millis();
        let next =
            DateTime::<Utc>::from_timestamp_millis(next_occurrence_ms(&schedule, after).unwrap())
                .unwrap()
                .with_timezone(&"America/New_York".parse::<Tz>().unwrap());
        assert_eq!((next.hour(), next.minute()), (3, 0));
    }

    #[test]
    fn store_persists_pause_resume_and_one_time_completion() {
        let path = std::env::temp_dir().join(format!("aoi-tasks-{}.json", Uuid::new_v4()));
        let mut store = TaskStore::open_file(&path).unwrap();
        let now = Utc::now();
        let at = now + ChronoDuration::minutes(2);
        let at_string = at.to_rfc3339();
        let created = store
            .create(CreateTaskRequest {
                title: "単発テスト".into(),
                instructions: "このタスクを実行してください".into(),
                schedule: TaskScheduleRequest::Once { at: at_string },
            })
            .unwrap();
        store.pause(&created.id).unwrap();
        assert_eq!(store.list()[0].status, TaskStatus::Paused);
        store.resume(&created.id).unwrap();
        let claimed = {
            let index = store.index_of(&created.id).unwrap();
            store.tasks[index].next_run_at_ms = Some(now_ms() - 1);
            store.persist().unwrap();
            store.claim_due(now_ms()).unwrap().unwrap()
        };
        let run_id = claimed.current_run_id.clone().unwrap();
        store
            .finish(&created.id, &run_id, Ok("完了".into()), now_ms())
            .unwrap();
        let reopened = TaskStore::open_file(&path).unwrap();
        assert_eq!(reopened.list()[0].status, TaskStatus::Completed);
        assert_eq!(reopened.list()[0].last_result.as_deref(), Some("完了"));
        assert_eq!(reopened.list()[0].run_history.len(), 1);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn interrupted_execution_is_reclaimed_after_restart() {
        let path = std::env::temp_dir().join(format!("aoi-recover-{}.json", Uuid::new_v4()));
        let mut store = TaskStore::open_file(&path).unwrap();
        let at = (Utc::now() + ChronoDuration::minutes(1)).to_rfc3339();
        let created = store
            .create(CreateTaskRequest {
                title: "復旧テスト".into(),
                instructions: "実行".into(),
                schedule: TaskScheduleRequest::Once { at },
            })
            .unwrap();
        let index = store.index_of(&created.id).unwrap();
        store.tasks[index].next_run_at_ms = Some(now_ms() - 1);
        store.persist().unwrap();
        let _claimed = store.claim_due(now_ms()).unwrap().unwrap();
        drop(store);
        let reopened = TaskStore::open_file(&path).unwrap();
        assert!(!reopened.list()[0].running);
        assert!(reopened.list()[0].next_run_at_ms.unwrap() <= now_ms());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn pausing_during_a_recurring_run_does_not_repeat_a_successful_occurrence() {
        let path =
            std::env::temp_dir().join(format!("aoi-paused-recurring-{}.json", Uuid::new_v4()));
        let mut store = TaskStore::open_file(&path).unwrap();
        let timezone = "Asia/Tokyo".parse::<Tz>().unwrap();
        let local_now = Utc::now().with_timezone(&timezone);
        let start_date = local_now.date_naive().format("%Y-%m-%d").to_string();
        let past_time = local_now
            .time()
            .overflowing_sub_signed(ChronoDuration::minutes(2))
            .0
            .format("%H:%M")
            .to_string();
        let created = store
            .create(CreateTaskRequest {
                title: "一時停止中の定期実行".into(),
                instructions: "実行".into(),
                schedule: TaskScheduleRequest::Recurring {
                    frequency: TaskFrequency::Daily,
                    interval: 1,
                    local_time: past_time,
                    timezone: "Asia/Tokyo".into(),
                    start_date,
                    weekdays: vec![],
                    day_of_month: None,
                    month: None,
                },
            })
            .unwrap();
        let index = store.index_of(&created.id).unwrap();
        store.tasks[index].next_run_at_ms = Some(now_ms() - 1);
        store.persist().unwrap();
        let claimed = store.claim_due(now_ms()).unwrap().unwrap();
        let run_id = claimed.current_run_id.clone().unwrap();
        store.pause(&created.id).unwrap();
        store
            .finish(&created.id, &run_id, Ok("完了".into()), now_ms())
            .unwrap();
        let mut paused_tasks = store.list();
        let paused = paused_tasks.remove(0);
        assert_eq!(paused.status, TaskStatus::Paused);
        assert!(paused.next_run_at_ms.unwrap() > now_ms());
        store.resume(&created.id).unwrap();
        assert!(store.list()[0].next_run_at_ms.unwrap() > now_ms());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn resuming_a_task_cannot_exceed_the_active_task_limit() {
        let path = std::env::temp_dir().join(format!("aoi-active-limit-{}.json", Uuid::new_v4()));
        let mut store = TaskStore::open_file(&path).unwrap();
        let now = now_ms();
        let at = now.saturating_add(60_000);
        let create_task = |status| ScheduledTask {
            id: Uuid::new_v4().to_string(),
            title: "active limit test".into(),
            instructions: "test".into(),
            schedule: TaskSchedule::Once { at_ms: at },
            status,
            created_at_ms: now,
            updated_at_ms: now,
            next_run_at_ms: Some(at),
            last_run_at_ms: None,
            last_result: None,
            last_error: None,
            last_run_status: None,
            unread_result: false,
            run_history: Vec::new(),
            running: false,
            current_run_id: None,
            current_scheduled_for_ms: None,
            current_started_at_ms: None,
            attempts_for_occurrence: 0,
        };
        for _ in 0..MAX_ACTIVE_TASKS {
            store.tasks.push(create_task(TaskStatus::Active));
        }
        let paused = create_task(TaskStatus::Paused);
        let paused_id = paused.id.clone();
        store.tasks.push(paused);
        store.persist().unwrap();

        assert_eq!(
            store.resume(&paused_id),
            Err(TaskStoreError::CapacityReached)
        );
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_claimed_task_cannot_be_claimed_twice() {
        let path = std::env::temp_dir().join(format!("aoi-claim-{}.json", Uuid::new_v4()));
        let mut store = TaskStore::open_file(&path).unwrap();
        let at = (Utc::now() + ChronoDuration::minutes(1)).to_rfc3339();
        let created = store
            .create(CreateTaskRequest {
                title: "二重実行防止".into(),
                instructions: "実行".into(),
                schedule: TaskScheduleRequest::Once { at },
            })
            .unwrap();
        let index = store.index_of(&created.id).unwrap();
        store.tasks[index].next_run_at_ms = Some(now_ms() - 1);
        store.persist().unwrap();
        assert!(store.claim_due(now_ms()).unwrap().is_some());
        assert!(store.claim_due(now_ms()).unwrap().is_none());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn malformed_or_past_schedule_is_rejected() {
        assert!(build_schedule(TaskScheduleRequest::Recurring {
            frequency: TaskFrequency::Weekly,
            interval: 0,
            local_time: "09:00".into(),
            timezone: "Asia/Tokyo".into(),
            start_date: "2027-01-01".into(),
            weekdays: vec![1],
            day_of_month: None,
            month: None,
        })
        .is_err());

        let past = (Utc::now() - ChronoDuration::minutes(1)).to_rfc3339();
        assert!(build_schedule(TaskScheduleRequest::Once { at: past }).is_err());
    }

    #[test]
    fn bounded_output_preserves_valid_utf8() {
        let value = format!("{}終", "日".repeat(20));
        let clipped = truncate_utf8(&value, 20);
        assert!(clipped.is_char_boundary(clipped.len()));
        assert!(clipped.len() <= 20);
    }
}
