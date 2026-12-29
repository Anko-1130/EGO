mod api;
mod cognition;
mod provider;
mod reasoning;
mod sessions;

use std::env;
use std::error::Error;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use axum::extract::DefaultBodyLimit;
use axum::routing::{get, post};
use axum::Router;
use pecp::PecpCore;
use tokio::net::TcpListener;
use tower_http::services::ServeDir;

use crate::api::AppState;
use crate::provider::OpenAiCompatibleProvider;
use crate::reasoning::ReasoningPolicy;
use crate::sessions::SessionStore;

const MAX_REQUEST_BYTES: usize = 48 * 1024;

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let data_dir = PathBuf::from(env::var("EGO_DATA_DIR").unwrap_or_else(|_| "data".to_owned()));
    std::fs::create_dir_all(&data_dir)?;

    let ledger_path = data_dir.join("experiences.jsonl");
    let cognitive = PecpCore::open_file(ledger_path, 100_000)?;
    let sessions = SessionStore::load(data_dir.join("conversations"))?;
    let provider = OpenAiCompatibleProvider::from_env()?;
    let reasoning_policy = ReasoningPolicy::from_env()?;

    let address: SocketAddr = env::var("EGO_BIND_ADDRESS")
        .unwrap_or_else(|_| "127.0.0.1:3030".to_owned())
        .parse()?;
    if !address.ip().is_loopback() {
        return Err("EGO server only binds to loopback addresses; put an authenticated reverse proxy in front of it for remote access".into());
    }

    let state = Arc::new(AppState {
        provider,
        reasoning_policy,
        cognitive: Mutex::new(cognitive),
        sessions,
    });

    let web_dir = env::var("EGO_WEB_DIR").unwrap_or_else(|_| "web".to_owned());
    let app = Router::new()
        .route("/api/v1/health", get(api::health))
        .route("/api/v1/chat", post(api::chat))
        .route("/api/v1/feedback", post(api::feedback))
        .fallback_service(ServeDir::new(web_dir).append_index_html_on_directories(true))
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BYTES))
        .with_state(state.clone());

    let listener = TcpListener::bind(address).await?;
    println!("AOI runtime listening on http://{address}");
    println!("Reasoning policy: {}", state.reasoning_policy.name());
    println!(
        "Inference provider: {}",
        if state.provider.is_some() {
            "configured"
        } else {
            "not configured (set EGO_LLM_API_KEY and EGO_LLM_MODEL)"
        }
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;

    Ok(())
}
