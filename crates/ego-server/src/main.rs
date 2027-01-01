mod api;
mod cognition;
mod inference;
mod learning;
mod reasoning;
mod sessions;
mod tasks;

use std::env;
use std::error::Error;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use aoi_core::AoiRuntime;
use axum::extract::DefaultBodyLimit;
use axum::routing::{get, post};
use axum::Router;
use pathos::AffectObserver;
use pecp::MemoryAccessController;
use tokio::net::TcpListener;
use tower_http::services::ServeDir;

use crate::api::AppState;
use crate::inference::LocalLanguageModel;
use crate::learning::LearningMemoryStore;
use crate::reasoning::ReasoningPolicy;
use crate::sessions::SessionStore;

const MAX_REQUEST_BYTES: usize = 48 * 1024;

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let data_dir = PathBuf::from(env::var("AOI_DATA_DIR").unwrap_or_else(|_| "data".to_owned()));
    std::fs::create_dir_all(&data_dir)?;

    let ledger_path = data_dir.join("experiences.jsonl");
    let cognitive = AoiRuntime::open_file(ledger_path, 100_000)?;
    let learning_memory = LearningMemoryStore::open_file(data_dir.join("learning-memory.json"))?;
    let sessions = SessionStore::load(data_dir.join("conversations"))?;
    let tasks = tasks::TaskStore::open_file(data_dir.join("scheduled-tasks.json"))?;
    let model = LocalLanguageModel::from_env()?;
    let reasoning_policy = ReasoningPolicy::from_env()?;

    let address: SocketAddr = env::var("AOI_BIND_ADDRESS")
        .unwrap_or_else(|_| "127.0.0.1:3030".to_owned())
        .parse()?;
    if !address.ip().is_loopback() {
        return Err("AOI runtime only binds to loopback addresses; put an authenticated reverse proxy in front of it for remote access".into());
    }

    let state = Arc::new(AppState {
        model,
        reasoning_policy,
        cognitive: Mutex::new(cognitive),
        affect_observer: Mutex::new(AffectObserver::default()),
        learning_memory: Mutex::new(learning_memory),
        memory_access: Mutex::new(MemoryAccessController::default()),
        runtime_started_at: Instant::now(),
        sessions,
        tasks: Mutex::new(tasks),
    });

    let web_dir = env::var("AOI_WEB_DIR").unwrap_or_else(|_| "web".to_owned());
    let app = Router::new()
        .route("/api/v1/health", get(api::health))
        .route("/api/v1/chat", post(api::chat))
        .route("/api/v1/feedback", post(api::feedback))
        .merge(tasks::router())
        .route(
            "/api/v1/memory/consent/challenge",
            post(api::memory_consent_challenge),
        )
        .route("/api/v1/memory/consent", post(api::update_memory_consent))
        .fallback_service(ServeDir::new(web_dir).append_index_html_on_directories(true))
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BYTES))
        .with_state(state.clone());

    let listener = TcpListener::bind(address).await?;
    tokio::spawn(tasks::scheduler_worker(state.clone()));

    println!("AOI runtime listening on http://{address}");
    println!("Reasoning policy: {}", state.reasoning_policy.name());
    println!(
        "AOI native inference: {}",
        if state.model.is_some() {
            "local checkpoint loaded"
        } else {
            "not loaded (set AOI_MODEL_PATH to a trained .aoi checkpoint)"
        }
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;

    Ok(())
}
