mod api;
mod cognition;
mod learning;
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
use crate::learning::LearningMemoryStore;
use crate::provider::OpenAiCompatibleProvider;
use crate::reasoning::ReasoningPolicy;
use crate::sessions::SessionStore;

const MAX_REQUEST_BYTES: usize = 48 * 1024;

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let data_dir = PathBuf::from(env::var("AOI_DATA_DIR").unwrap_or_else(|_| "data".to_owned()));
    std::fs::create_dir_all(&data_dir)?;

    let ledger_path = data_dir.join("experiences.jsonl");
    let cognitive = PecpCore::open_file(ledger_path, 100_000)?;
    let learning_memory = LearningMemoryStore::open_file(data_dir.join("learning-memory.json"))?;
    let sessions = SessionStore::load(data_dir.join("conversations"))?;
    let provider = OpenAiCompatibleProvider::from_env()?;
    let reasoning_policy = ReasoningPolicy::from_env()?;

    let address: SocketAddr = match env::var("AOI_BIND_ADDRESS") {
        Ok(value) => value.parse()?,
        Err(_) => match env::var("PORT") {
            Ok(port) => format!("0.0.0.0:{port}").parse()?,
            Err(_) => "127.0.0.1:3030".parse()?,
        },
    };
    let access_token = env::var("AOI_ACCESS_TOKEN").ok().filter(|value| !value.is_empty());
    if !address.ip().is_loopback()
        && access_token.as_ref().map_or(true, |token| token.len() < 32)
    {
        return Err("Public binding requires AOI_ACCESS_TOKEN with at least 32 characters".into());
    }

    let state = Arc::new(AppState {
        provider,
        access_token,
        reasoning_policy,
        cognitive: Mutex::new(cognitive),
        learning_memory: Mutex::new(learning_memory),
        sessions,
    });

    let web_dir = env::var("AOI_WEB_DIR").unwrap_or_else(|_| "web".to_owned());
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
            "not configured (set AOI_API_KEY and AOI_MODEL)"
        }
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;

    Ok(())
}
