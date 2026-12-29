use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::http::StatusCode;
use axum::Json;
use pathos::AffectiveComplexes;
use pecp::PecpCore;
use serde::{Deserialize, Serialize};
use serde_json::json;
use uuid::Uuid;

use crate::cognition::{build_system_prompt, record_explicit_feedback, record_user_observation};
use crate::learning::{self, DialogueLearning, LearningMemoryStore};
use crate::provider::{OpenAiCompatibleProvider, ProviderError};
use crate::reasoning::{self, ReasoningPolicy, ReasoningTelemetry};
use crate::sessions::{SessionError, SessionStore, StoredMessage};

pub struct AppState {
    pub provider: Option<OpenAiCompatibleProvider>,
    pub access_token: Option<String>,
    pub reasoning_policy: ReasoningPolicy,
    pub cognitive: Mutex<PecpCore>,
    pub learning_memory: Mutex<LearningMemoryStore>,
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
    reply: String,
    affect: AffectTelemetry,
    reasoning: ReasoningTelemetry,
}

#[derive(Serialize)]
pub(crate) struct HealthResponse {
    status: &'static str,
    engine: &'static str,
    assistant: &'static str,
    provider_configured: bool,
    access_protected: bool,
    model: Option<String>,
    ledger_records: usize,
    persistent_memories: usize,
}

#[derive(Serialize)]
pub(crate) struct FeedbackResponse {
    recorded: bool,
    rating: i8,
}

#[derive(Serialize)]
pub(crate) struct ApiError {
    error: &'static str,
}

pub(crate) type ApiResult<T> = Result<Json<T>, (StatusCode, Json<ApiError>)>;

pub(crate) async fn health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let (ledger_records, model) = match state.cognitive.lock() {
        Ok(core) => (
            core.record_count(),
            state
                .provider
                .as_ref()
                .map(|provider| provider.model().to_owned()),
        ),
        Err(_) => (0, None),
    };
    let persistent_memories = state
        .learning_memory
        .lock()
        .map(|memory| memory.len())
        .unwrap_or(0);

    Json(HealthResponse {
        status: "ok",
        engine: "AOI",
        assistant: "AOI",
        provider_configured: state.provider.is_some(),
        access_protected: state.access_token.is_some(),
        model,
        ledger_records,
        persistent_memories,
    })
}

pub(crate) async fn chat(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(request): Json<ChatRequest>,
) -> ApiResult<ChatResponse> {
    authorize(&state, &headers)?;
    let provider = state.provider.as_ref().ok_or_else(|| {
        api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "推論プロバイダーが未設定です。AOI_API_KEY と AOI_MODEL を設定してください。",
        )
    })?;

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
    let extraction_result =
        learning::extract_dialogue_learning(provider, message, &extraction_index).await;
    let learning_extraction_succeeded = extraction_result.is_ok();
    let learning = extraction_result.unwrap_or_else(|_| DialogueLearning::fallback());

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

    let (mut system_prompt, affect, reasoning_control) = {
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
        build_system_prompt(&core, &learning.signals).map_err(|_| {
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "認知状態を構成できませんでした。",
            )
        })?
    };
    if !memory_context.is_empty() {
        system_prompt.push_str("\n\n");
        system_prompt.push_str(&memory_context);
    }

    let (reply, mut reasoning_telemetry) = reasoning::generate(
        provider,
        state.reasoning_policy,
        &system_prompt,
        &conversation.messages,
        message,
        reasoning_control,
    )
    .await
    .map_err(provider_error)?;
    // Count the semantic learning request as part of the actual provider work.
    reasoning_telemetry.provider_calls = reasoning_telemetry.provider_calls.saturating_add(1);
    reasoning_telemetry.learning_extraction_calls = 1;
    reasoning_telemetry.learning_extraction_succeeded = learning_extraction_succeeded;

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
        reply,
        affect: affect.into(),
        reasoning: reasoning_telemetry,
    }))
}

pub(crate) async fn feedback(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(request): Json<FeedbackRequest>,
) -> ApiResult<FeedbackResponse> {
    authorize(&state, &headers)?;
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

fn authorize(
    state: &AppState,
    headers: &axum::http::HeaderMap,
) -> Result<(), (StatusCode, Json<ApiError>)> {
    let Some(expected) = state.access_token.as_deref() else {
        return Ok(());
    };
    let supplied = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "));
    if supplied.is_some_and(|value| constant_time_eq(value.as_bytes(), expected.as_bytes())) {
        Ok(())
    } else {
        Err(api_error(
            StatusCode::UNAUTHORIZED,
            "アクセスキーが必要です。画面からアクセスキーを入力してください。",
        ))
    }
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    left.iter().zip(right).fold(0_u8, |difference, (a, b)| difference | (a ^ b)) == 0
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

fn provider_error(error: ProviderError) -> (StatusCode, Json<ApiError>) {
    match error {
        ProviderError::Transport => api_error(
            StatusCode::BAD_GATEWAY,
            "推論プロバイダーへ接続できませんでした。",
        ),
        ProviderError::HttpStatus(401 | 403) => api_error(
            StatusCode::BAD_GATEWAY,
            "推論プロバイダーが認証を拒否しました。APIキーと権限を確認してください。",
        ),
        ProviderError::HttpStatus(429) => api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "推論プロバイダーの利用上限またはレート制限に達しました。",
        ),
        ProviderError::HttpStatus(_) => api_error(
            StatusCode::BAD_GATEWAY,
            "推論プロバイダーがエラーを返しました。",
        ),
        ProviderError::ResponseTooLarge => api_error(
            StatusCode::BAD_GATEWAY,
            "推論プロバイダーの応答が上限を超えました。",
        ),
        ProviderError::InvalidResponse => api_error(
            StatusCode::BAD_GATEWAY,
            "推論プロバイダーの応答形式が不正です。",
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sessions::SessionStore;

    #[test]
    fn bearer_token_comparison_accepts_only_exact_match() {
        assert!(constant_time_eq(b"correct-token", b"correct-token"));
        assert!(!constant_time_eq(b"correct-token", b"incorrect-token"));
        assert!(!constant_time_eq(b"short", b"longer"));
    }

    #[tokio::test]
    async fn health_reports_memory_count_and_provider_readiness() {
        let root = std::env::temp_dir().join(format!("aoi-health-{}", Uuid::new_v4()));
        let memory_path = root.join("learning-memory.json");
        let state = Arc::new(AppState {
            provider: None,
            access_token: None,
            reasoning_policy: ReasoningPolicy::Auto,
            cognitive: Mutex::new(PecpCore::in_memory(10).unwrap()),
            learning_memory: Mutex::new(LearningMemoryStore::open_file(&memory_path).unwrap()),
            sessions: SessionStore::load(root.join("conversations")).unwrap(),
        });
        let response = health(State(state)).await;
        assert_eq!(response.0.status, "ok");
        assert!(!response.0.provider_configured);
        assert_eq!(response.0.persistent_memories, 0);
        std::fs::remove_dir_all(root).unwrap();
    }
}
