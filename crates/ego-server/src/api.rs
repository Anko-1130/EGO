use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::http::StatusCode;
use axum::Json;
use pathos::AffectiveComplexes;
use pecp::PecpCore;
use serde::{Deserialize, Serialize};
use serde_json::json;
use uuid::Uuid;

use crate::cognition::{
    build_reasoning_control, record_explicit_feedback, record_user_observation,
};
use crate::knowledge::{KnowledgeInput, KnowledgeStore};
use crate::learning::{self, LearningMemoryStore};
use crate::native_cognition::{self, LearningState};
use crate::planner::{self, PlanStore};
use crate::reasoning::{self, ReasoningPolicy, ReasoningTelemetry};
use crate::sessions::{SessionError, SessionStore, StoredMessage};

pub struct AppState {
    pub reasoning_policy: ReasoningPolicy,
    pub cognitive: Mutex<PecpCore>,
    pub learning_memory: Mutex<LearningMemoryStore>,
    pub native_learning: Mutex<LearningState>,
    pub knowledge: Mutex<KnowledgeStore>,
    pub plans: Mutex<PlanStore>,
    pub sessions: SessionStore,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatRequest {
    pub conversation_id: Option<String>,
    pub message: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeedbackRequest {
    pub conversation_id: String,
    pub message_id: String,
    pub rating: i8,
}

#[derive(Serialize)]
pub struct AffectTelemetry {
    wonder: f32,
    awe_like: f32,
    determination: f32,
    relief: f32,
    epistemic_humility: f32,
    cognitive_tension: f32,
    empathic_resonance: f32,
    care_motivation: f32,
    interpersonal_caution: f32,
    joy: f32,
    hope: f32,
    disappointment: f32,
    concern: f32,
    serenity: f32,
    compassion: f32,
}

impl From<AffectiveComplexes> for AffectTelemetry {
    fn from(value: AffectiveComplexes) -> Self {
        Self {
            wonder: value.wonder,
            awe_like: value.awe_like,
            determination: value.determination,
            relief: value.relief,
            epistemic_humility: value.epistemic_humility,
            cognitive_tension: value.cognitive_tension,
            empathic_resonance: value.empathic_resonance,
            care_motivation: value.care_motivation,
            interpersonal_caution: value.interpersonal_caution,
            joy: value.joy,
            hope: value.hope,
            disappointment: value.disappointment,
            concern: value.concern,
            serenity: value.serenity,
            compassion: value.compassion,
        }
    }
}

#[derive(Serialize)]
pub struct ChatResponse {
    conversation_id: String,
    message_id: String,
    plan_id: Option<String>,
    reply: String,
    affect: AffectTelemetry,
    reasoning: ReasoningTelemetry,
}

#[derive(Serialize)]
pub(crate) struct HealthResponse {
    status: &'static str,
    engine: &'static str,
    assistant: &'static str,
    inference_mode: &'static str,
    ledger_records: usize,
    persistent_memories: usize,
    knowledge_records: usize,
}

#[derive(Serialize)]
pub(crate) struct FeedbackResponse {
    recorded: bool,
    rating: i8,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanOutcomeRequest {
    pub plan_id: String,
    pub step_id: usize,
    pub succeeded: bool,
    pub result: String,
}

#[derive(Serialize)]
pub struct PlanOutcomeResponse {
    recorded: bool,
    status: &'static str,
}

#[derive(Serialize)]
pub(crate) struct ApiError {
    error: &'static str,
}

pub(crate) type ApiResult<T> = Result<Json<T>, (StatusCode, Json<ApiError>)>;

pub(crate) async fn health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let ledger_records = state
        .cognitive
        .lock()
        .map(|core| core.record_count())
        .unwrap_or(0);
    let persistent_memories = state
        .learning_memory
        .lock()
        .map(|memory| memory.len())
        .unwrap_or(0);
    let knowledge_records = state
        .knowledge
        .lock()
        .map(|knowledge| knowledge.len())
        .unwrap_or(0);
    Json(HealthResponse {
        status: "ok",
        engine: "AOI",
        assistant: "AOI",
        inference_mode: "native_local",
        ledger_records,
        persistent_memories,
        knowledge_records,
    })
}

pub(crate) async fn chat(
    State(state): State<Arc<AppState>>,
    Json(request): Json<ChatRequest>,
) -> ApiResult<ChatResponse> {
    let message = request.message.trim();
    if message.is_empty()
        || message.len() > 12_000
        || message.chars().any(|character| character == '\0')
    {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "メッセージは1〜12000バイトで入力してください。",
        ));
    }

    let (conversation_id, session) = state
        .sessions
        .get_or_create(request.conversation_id.as_deref())
        .await
        .map_err(session_error)?;
    let mut conversation = session.lock().await;
    let user_message_id = Uuid::new_v4().to_string();

    // Give the extractor the existing stable keys so corrections update
    // the original memory rather than creating parallel duplicates.
    let extraction_index = state
        .learning_memory
        .lock()
        .map_err(|_| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "長期記憶ストアのロックに失敗しました。",
            )
        })?
        .extraction_context();

    // One semantic pass supplies both PATHOS appraisal and durable memory
    // candidates. If it fails, the ordinary chat path remains available.
    let extraction_result = learning::extract_dialogue_learning(message, &extraction_index);
    let learning = extraction_result;

    // Convert only explicitly extracted propositions into attributed knowledge candidates.
    // They remain epistemically unverified until independent evidence corroborates them.
    let parsed_knowledge = native_cognition::extract_knowledge(&native_cognition::parse(message));
    let mut knowledge_facts = parsed_knowledge.facts.clone();
    let mut derived_facts = native_cognition::forward_chain(&parsed_knowledge, 64);
    let mut conjunctive_facts = native_cognition::forward_chain_conjunctive(
        &knowledge_facts,
        &parsed_knowledge.conjunctive_rules,
        64,
    );
    derived_facts.append(&mut conjunctive_facts);
    knowledge_facts.extend(derived_facts);
    let knowledge_inputs: Vec<KnowledgeInput> = knowledge_facts
        .iter()
        .map(|fact| KnowledgeInput {
            subject: fact.subject.clone(),
            relation: fact.relation.clone(),
            object: fact.object.clone(),
            negated: fact.negated,
            evidence: fact.evidence.clone(),
            derived: fact.evidence.starts_with("推論規則:")
                || fact.evidence.starts_with("複数前提"),
        })
        .collect();
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .min(u64::MAX as u128) as u64;
    let knowledge_context = {
        let mut knowledge = state.knowledge.lock().map_err(|_| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "知識ストアのロックに失敗しました。",
            )
        })?;
        knowledge
            .integrate(&knowledge_inputs, &user_message_id, now_ms)
            .map_err(|_| {
                api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "知識候補を統合できませんでした。",
                )
            })?;
        knowledge.context_for(message, 8)
    };
    let learning_state = state
        .native_learning
        .lock()
        .map_err(|_| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "推論学習状態のロックに失敗しました。",
            )
        })?
        .clone();

    let memory_context = {
        let mut memory = state.learning_memory.lock().map_err(|_| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "長期記憶ストアのロックに失敗しました。",
            )
        })?;
        memory
            .remember(&learning.memories, &user_message_id, message)
            .map_err(|_| {
                api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "長期記憶を保存できませんでした。",
                )
            })?;
        memory.context_for(message, &learning.domain_tags)
    };
    let recalled_memories = reasoning::extract_recalled_memory_items(&memory_context);
    let dialogue_history: Vec<String> = conversation
        .messages
        .iter()
        .rev()
        .take(32)
        .rev()
        .map(|m| {
            format!(
                "{}: {}",
                m.role,
                m.content.chars().take(300).collect::<String>()
            )
        })
        .collect();
    let parsed_request = native_cognition::parse_with_context_and_memory(
        message,
        &dialogue_history,
        &recalled_memories,
    );
    let planning_context: Vec<String> = conversation
        .messages
        .iter()
        .rev()
        .take(6)
        .map(|m| {
            format!(
                "{}: {}",
                m.role,
                m.content.chars().take(300).collect::<String>()
            )
        })
        .collect();
    let (plan_context, plan_id, plan_valid) =
        if parsed_request.intent == native_cognition::Intent::Request {
            let plan = planner::decompose_adaptive(
                message,
                &parsed_request.constraints,
                &planning_context,
                now_ms,
                learning_state.reliability("plan_execution"),
            );
            let id = plan.id.clone();
            let valid = planner::validate_plan(&plan);
            let rendered = format!(
                "PLAN STATE (proposed; no steps are marked completed):\n{}",
                plan.steps
                    .iter()
                    .map(|step| format!(
                        "{}. [{:?}] {} | dependencies={:?} | preconditions={:?}",
                        step.id + 1,
                        step.status,
                        step.description,
                        step.depends_on,
                        step.preconditions
                    ))
                    .collect::<Vec<_>>()
                    .join("\n")
            );
            state
                .plans
                .lock()
                .map_err(|_| {
                    api_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "計画ストアのロックに失敗しました。",
                    )
                })?
                .upsert(plan)
                .map_err(|_| {
                    api_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "計画を永続化できませんでした。",
                    )
                })?;
            (rendered, Some(id), valid)
        } else {
            (String::new(), None, false)
        };

    let (affect, reasoning_control) = {
        let mut core = state.cognitive.lock().map_err(|_| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "認知コアのロックに失敗しました。",
            )
        })?;
        record_user_observation(&mut core, message, &learning).map_err(|_| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "入力経験を記録できませんでした。",
            )
        })?;
        build_reasoning_control(&core, &learning.signals).map_err(|_| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "認知状態を構成できませんでした。",
            )
        })?
    };

    let (reply, mut reasoning_telemetry) = reasoning::generate(
        state.reasoning_policy,
        reasoning::ReasoningInput {
            history: &conversation.messages,
            user_message: message,
            memory_context: &memory_context,
            knowledge_context: &knowledge_context,
            plan_context: &plan_context,
            plan_valid,
        },
        reasoning_control,
        &learning_state,
    );
    reasoning_telemetry.learning_extraction_calls = 1;
    reasoning_telemetry.learning_extraction_succeeded = true;

    let user_message = StoredMessage {
        id: user_message_id,
        role: "user".into(),
        content: message.to_owned(),
        affect: None,
        feedback: None,
        reasoning: None,
    };
    let assistant_message_id = Uuid::new_v4().to_string();
    let assistant_message = StoredMessage {
        id: assistant_message_id.clone(),
        role: "assistant".into(),
        content: reply.clone(),
        affect: Some(
            serde_json::to_value(AffectTelemetry::from(affect)).unwrap_or_else(|_| json!({})),
        ),
        feedback: None,
        reasoning: Some(
            serde_json::to_value(reasoning_telemetry.clone()).unwrap_or_else(|_| json!({})),
        ),
    };

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .min(u64::MAX as u128) as u64;
    let previous_messages = conversation.messages.clone();
    let previous_updated_at_ms = conversation.updated_at_ms;
    conversation.updated_at_ms = now;
    conversation.push(user_message);
    conversation.push(assistant_message);
    if state.sessions.persist(&conversation).await.is_err() {
        conversation.messages = previous_messages;
        conversation.updated_at_ms = previous_updated_at_ms;
        return Err(api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "会話履歴を永続化できませんでした。",
        ));
    }

    Ok(Json(ChatResponse {
        conversation_id,
        message_id: assistant_message_id,
        plan_id,
        reply,
        affect: affect.into(),
        reasoning: reasoning_telemetry,
    }))
}

pub(crate) async fn feedback(
    State(state): State<Arc<AppState>>,
    Json(request): Json<FeedbackRequest>,
) -> ApiResult<FeedbackResponse> {
    if request.rating != -1 && request.rating != 1 {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "評価値は -1 または 1 である必要があります。",
        ));
    }
    let session = state
        .sessions
        .get(&request.conversation_id)
        .await
        .map_err(session_error)?;
    let mut conversation = session.lock().await;

    let index = conversation
        .messages
        .iter()
        .position(|message| message.id == request.message_id && message.role == "assistant")
        .ok_or_else(|| api_error(StatusCode::NOT_FOUND, "対象のAOI応答が見つかりません。"))?;

    if let Some(existing) = conversation.messages[index].feedback {
        if existing == request.rating {
            return Ok(Json(FeedbackResponse {
                recorded: true,
                rating: existing,
            }));
        }
        return Err(api_error(
            StatusCode::CONFLICT,
            "この応答には既に評価が記録されています。",
        ));
    }

    let source_user_message_id = index.checked_sub(1).and_then(|previous_index| {
        conversation
            .messages
            .get(previous_index)
            .filter(|message| message.role == "user")
            .map(|message| message.id.clone())
    });
    let parse_confidence = conversation.messages[index]
        .reasoning
        .as_ref()
        .and_then(|value| value.get("parse_confidence"))
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.5) as f32;

    {
        let mut core = state.cognitive.lock().map_err(|_| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "認知コアのロックに失敗しました。",
            )
        })?;
        record_explicit_feedback(
            &mut core,
            &conversation.id,
            &request.message_id,
            request.rating,
        )
        .map_err(|_| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "評価経験を記録できませんでした。",
            )
        })?;
    }

    {
        let mut learning = state.native_learning.lock().map_err(|_| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "推論学習状態のロックに失敗しました。",
            )
        })?;
        learning.observe_strategy("response_composition", request.rating > 0);
        if request.rating < 0 {
            learning.record_failure("response_composition", "negative_feedback");
            if parse_confidence < 0.45 {
                learning.observe_strategy("semantic_parse", false);
                learning.record_failure("semantic_parse", "low_confidence_feedback");
            }
        } else if parse_confidence >= 0.65 {
            learning.observe_strategy("semantic_parse", true);
        }
        learning.persist().map_err(|_| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "推論学習状態を保存できませんでした。",
            )
        })?;
    }

    if let Some(source_message_id) = source_user_message_id {
        state
            .learning_memory
            .lock()
            .map_err(|_| {
                api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "長期記憶ストアのロックに失敗しました。",
                )
            })?
            .record_feedback(&source_message_id, request.rating)
            .map_err(|_| {
                api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "長期記憶の有用性評価を保存できませんでした。",
                )
            })?;
    }

    let previous_updated_at_ms = conversation.updated_at_ms;
    conversation.messages[index].feedback = Some(request.rating);
    conversation.updated_at_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .min(u64::MAX as u128) as u64;
    if state.sessions.persist(&conversation).await.is_err() {
        conversation.messages[index].feedback = None;
        conversation.updated_at_ms = previous_updated_at_ms;
        return Err(api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "評価状態を永続化できませんでした。",
        ));
    }

    Ok(Json(FeedbackResponse {
        recorded: true,
        rating: request.rating,
    }))
}

pub(crate) async fn plan_outcome(
    State(state): State<Arc<AppState>>,
    Json(request): Json<PlanOutcomeRequest>,
) -> ApiResult<PlanOutcomeResponse> {
    if request.plan_id.trim().is_empty() || request.plan_id.len() > 128 {
        return Err(api_error(StatusCode::BAD_REQUEST, "計画IDが不正です。"));
    }
    let mut plans = state.plans.lock().map_err(|_| {
        api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "計画ストアのロックに失敗しました。",
        )
    })?;
    plans
        .record_outcome(
            &request.plan_id,
            request.step_id,
            request.succeeded,
            &request.result,
        )
        .map_err(|_| {
            api_error(
                StatusCode::CONFLICT,
                "計画ステップの依存条件または結果が不正です。",
            )
        })?;
    drop(plans);
    let mut learning = state.native_learning.lock().map_err(|_| {
        api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "推論学習状態のロックに失敗しました。",
        )
    })?;
    learning.observe_strategy("plan_execution", request.succeeded);
    if !request.succeeded {
        learning.record_failure("plan_execution", "reported_failure");
    }
    learning.persist().map_err(|_| {
        api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "計画学習状態を保存できませんでした。",
        )
    })?;
    Ok(Json(PlanOutcomeResponse {
        recorded: true,
        status: if request.succeeded {
            "user_reported_success"
        } else {
            "user_reported_failure"
        },
    }))
}

fn api_error(status: StatusCode, message: &'static str) -> (StatusCode, Json<ApiError>) {
    (status, Json(ApiError { error: message }))
}

fn session_error(error: SessionError) -> (StatusCode, Json<ApiError>) {
    match error {
        SessionError::InvalidId => api_error(StatusCode::BAD_REQUEST, "会話IDが不正です。"),
        SessionError::NotFound => api_error(
            StatusCode::NOT_FOUND,
            "会話が見つかりません。新しい会話を開始してください。",
        ),
        SessionError::CapacityReached => api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "保存可能な会話数の上限に達しました。",
        ),
        SessionError::InvalidStoredData | SessionError::StorageFailure => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "会話ストレージを処理できませんでした。",
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sessions::SessionStore;

    #[tokio::test]
    async fn health_reports_memory_count_and_native_readiness() {
        let root = std::env::temp_dir().join(format!("aoi-health-{}", Uuid::new_v4()));
        let memory_path = root.join("learning-memory.json");
        let state = Arc::new(AppState {
            reasoning_policy: ReasoningPolicy::Auto,
            cognitive: Mutex::new(PecpCore::in_memory(10).unwrap()),
            learning_memory: Mutex::new(LearningMemoryStore::open_file(&memory_path).unwrap()),
            native_learning: Mutex::new(LearningState::default()),
            knowledge: Mutex::new(KnowledgeStore::open(root.join("knowledge.json")).unwrap()),
            plans: Mutex::new(PlanStore::open(root.join("plans.json")).unwrap()),
            sessions: SessionStore::load(root.join("conversations")).unwrap(),
        });
        let response = health(State(state)).await;
        assert_eq!(response.0.status, "ok");
        assert_eq!(response.0.inference_mode, "native_local");
        assert_eq!(response.0.persistent_memories, 0);
        std::fs::remove_dir_all(root).unwrap();
    }
}
