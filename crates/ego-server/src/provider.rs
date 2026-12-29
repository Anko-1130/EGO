use std::env;
use std::time::Duration;

use futures_util::StreamExt;
use reqwest::{Client, Url};
use serde::Deserialize;
use serde_json::json;

use crate::sessions::StoredMessage;

const MAX_PROVIDER_RESPONSE_BYTES: usize = 256 * 1024;
const MAX_HISTORY_MESSAGES: usize = 24;
const MAX_HISTORY_BYTES: usize = 48 * 1024;

#[derive(Clone)]
pub struct OpenAiCompatibleProvider {
    client: Client,
    endpoint: Url,
    api_key: String,
    model: String,
    analyst_model: Option<String>,
    critic_model: Option<String>,
    reviewer_model: Option<String>,
    learning_model: Option<String>,
}

#[derive(Debug)]
pub enum ProviderError {
    Transport,
    HttpStatus(u16),
    ResponseTooLarge,
    InvalidResponse,
}

impl OpenAiCompatibleProvider {
    /// Configure an OpenAI Chat Completions-compatible endpoint.
    ///
    /// No credential is compiled into the binary. An absent key and model
    /// intentionally leaves the provider disabled while health remains usable.
    pub fn from_env() -> Result<Option<Self>, String> {
        let Some((api_key, model)) =
            resolve_credentials(env::var("AOI_API_KEY").ok(), env::var("AOI_MODEL").ok())?
        else {
            return Ok(None);
        };

        let base =
            env::var("AOI_BASE_URL").unwrap_or_else(|_| "https://api.openai.com/v1".to_owned());
        let endpoint = parse_provider_endpoint(&base)?;
        let analyst_model = read_optional_model("AOI_ANALYST_MODEL");
        let critic_model = read_optional_model("AOI_CRITIC_MODEL");
        let reviewer_model = read_optional_model("AOI_REVIEW_MODEL");
        let learning_model = read_optional_model("AOI_LEARNING_MODEL");

        let client = Client::builder()
            .connect_timeout(Duration::from_secs(8))
            .timeout(Duration::from_secs(90))
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(concat!("aoi-runtime/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|_| "failed to initialize the inference HTTP client")?;

        Ok(Some(Self {
            client,
            endpoint,
            api_key,
            model,
            analyst_model,
            critic_model,
            reviewer_model,
            learning_model,
        }))
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn analyst_model(&self) -> &str {
        self.analyst_model.as_deref().unwrap_or(&self.model)
    }

    pub fn critic_model(&self) -> &str {
        self.critic_model.as_deref().unwrap_or(&self.model)
    }

    pub fn reviewer_model(&self) -> &str {
        self.reviewer_model.as_deref().unwrap_or(&self.model)
    }

    pub fn learning_model(&self) -> &str {
        self.learning_model.as_deref().unwrap_or(&self.model)
    }

    pub async fn complete_with_options(
        &self,
        system_prompt: &str,
        history: &[StoredMessage],
        user_message: &str,
        max_tokens: u32,
        temperature: f32,
    ) -> Result<String, ProviderError> {
        self.complete_with_model(
            &self.model,
            system_prompt,
            history,
            user_message,
            max_tokens,
            temperature,
        )
        .await
    }

    pub async fn complete_with_model(
        &self,
        model: &str,
        system_prompt: &str,
        history: &[StoredMessage],
        user_message: &str,
        max_tokens: u32,
        temperature: f32,
    ) -> Result<String, ProviderError> {
        let mut selected = Vec::new();
        let mut used_bytes = 0usize;

        for message in history.iter().rev() {
            if !matches!(message.role.as_str(), "user" | "assistant") {
                continue;
            }
            let size = message.content.len();
            if selected.len() >= MAX_HISTORY_MESSAGES
                || used_bytes.saturating_add(size) > MAX_HISTORY_BYTES
            {
                break;
            }
            used_bytes += size;
            selected.push(json!({
                "role": message.role,
                "content": message.content
            }));
        }
        selected.reverse();

        let mut messages = Vec::with_capacity(selected.len() + 2);
        messages.push(json!({"role": "system", "content": system_prompt}));
        messages.extend(selected);
        messages.push(json!({"role": "user", "content": user_message}));

        let response = self
            .client
            .post(self.endpoint.clone())
            .bearer_auth(&self.api_key)
            .json(&json!({
                "model": model,
                "messages": messages,
                "temperature": temperature.clamp(0.0, 1.0),
                "max_tokens": max_tokens.clamp(256, 4096),
                "stream": false
            }))
            .send()
            .await
            .map_err(|_| ProviderError::Transport)?;

        if !response.status().is_success() {
            return Err(ProviderError::HttpStatus(response.status().as_u16()));
        }
        if response
            .content_length()
            .is_some_and(|length| length > MAX_PROVIDER_RESPONSE_BYTES as u64)
        {
            return Err(ProviderError::ResponseTooLarge);
        }

        let mut stream = response.bytes_stream();
        let mut bytes = Vec::new();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|_| ProviderError::Transport)?;
            if bytes.len().saturating_add(chunk.len()) > MAX_PROVIDER_RESPONSE_BYTES {
                return Err(ProviderError::ResponseTooLarge);
            }
            bytes.extend_from_slice(&chunk);
        }

        let decoded: CompletionResponse =
            serde_json::from_slice(&bytes).map_err(|_| ProviderError::InvalidResponse)?;
        let content = decoded
            .choices
            .into_iter()
            .next()
            .and_then(|choice| choice.message.content)
            .filter(|value| !value.trim().is_empty() && value.len() <= 30_000)
            .ok_or(ProviderError::InvalidResponse)?;

        Ok(content.trim().to_owned())
    }
}

fn read_optional_model(variable: &str) -> Option<String> {
    env::var(variable)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

fn resolve_credentials(
    api_key: Option<String>,
    model: Option<String>,
) -> Result<Option<(String, String)>, String> {
    let api_key = api_key
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty());
    let model = model
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty());

    match (api_key, model) {
        (None, None) => Ok(None),
        (Some(api_key), Some(model)) => Ok(Some((api_key, model))),
        _ => Err("set both AOI_API_KEY and AOI_MODEL, or leave both unset".into()),
    }
}

fn parse_provider_endpoint(raw: &str) -> Result<Url, String> {
    let mut base_url = Url::parse(raw).map_err(|_| "AOI_BASE_URL must be a valid absolute URL")?;

    let local_http = base_url.scheme() == "http"
        && matches!(
            base_url.host_str(),
            Some("localhost" | "127.0.0.1" | "[::1]")
        );
    if base_url.scheme() != "https" && !local_http {
        return Err("AOI_BASE_URL must use HTTPS (HTTP is allowed only for localhost)".into());
    }
    if !base_url.username().is_empty()
        || base_url.password().is_some()
        || base_url.query().is_some()
        || base_url.fragment().is_some()
    {
        return Err(
            "AOI_BASE_URL must not contain credentials, query parameters, or a fragment".into(),
        );
    }

    let path = format!("{}/chat/completions", base_url.path().trim_end_matches('/'));
    base_url.set_path(&path);
    Ok(base_url)
}

#[derive(Deserialize)]
struct CompletionResponse {
    choices: Vec<CompletionChoice>,
}

#[derive(Deserialize)]
struct CompletionChoice {
    message: CompletionMessage,
}

#[derive(Deserialize)]
struct CompletionMessage {
    content: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_is_optional_when_no_credentials_are_configured() {
        assert_eq!(resolve_credentials(None, None).unwrap(), None);
        assert_eq!(
            resolve_credentials(Some("   ".into()), Some(" ".into())).unwrap(),
            None
        );
    }

    #[test]
    fn provider_rejects_partial_credentials() {
        assert!(resolve_credentials(Some("key".into()), None).is_err());
        assert!(resolve_credentials(None, Some("model".into())).is_err());
    }

    #[test]
    fn provider_endpoint_requires_https_except_for_loopback() {
        assert!(parse_provider_endpoint("http://example.com/v1").is_err());
        assert!(parse_provider_endpoint("https://example.com/v1").is_ok());
        assert!(parse_provider_endpoint("http://localhost:11434/v1").is_ok());
        assert!(parse_provider_endpoint("http://127.0.0.1:11434/v1").is_ok());
    }

    #[test]
    fn provider_endpoint_appends_chat_completions_and_rejects_url_credentials() {
        let endpoint = parse_provider_endpoint("https://example.com/v1/").unwrap();
        assert_eq!(endpoint.path(), "/v1/chat/completions");
        assert!(parse_provider_endpoint("https://user:pass@example.com/v1").is_err());
        assert!(parse_provider_endpoint("https://example.com/v1?key=secret").is_err());
    }
}
