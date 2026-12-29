use std::env;
use std::path::PathBuf;
use std::sync::Arc;

use crate::sessions::StoredMessage;
use aoi_llm::{
    load_checkpoint, BpeTokenizer, GenerationConfig, NativeTransformer, QuantizedNativeTransformer,
};

const MAX_PROMPT_BYTES: usize = 48 * 1024;
const MAX_HISTORY_MESSAGES: usize = 24;

#[derive(Clone)]
pub struct LocalLanguageModel {
    model: Arc<QuantizedNativeTransformer>,
    tokenizer: Arc<BpeTokenizer>,
    model_name: String,
}

#[derive(Debug)]
pub enum InferenceError {
    Generation,
    InvalidResponse,
    Worker,
}

impl LocalLanguageModel {
    /// Load a fully local AOI checkpoint. No network client, remote endpoint,
    /// API key or model registry is constructed anywhere in this code path.
    pub fn from_env() -> Result<Option<Self>, String> {
        let path = env::var_os("AOI_MODEL_PATH")
            .map(PathBuf::from)
            .filter(|path| !path.as_os_str().is_empty());
        let Some(path) = path else {
            return Ok(None);
        };
        let (training_model, tokenizer) = load_checkpoint(&path)
            .map_err(|error| format!("cannot load AOI native checkpoint: {error}"))?;
        let model_name = format!(
            "AOI Native Transformer INT8 ({} layers, {} hidden, {} vocab)",
            training_model.config().num_layers,
            training_model.config().hidden_size,
            tokenizer.vocab_size(),
        );
        // Convert once during startup. The FP32 training model is dropped after
        // conversion; all subsequent requests share this immutable INT8 model.
        let model = training_model
            .quantized_inference()
            .map_err(|error| format!("cannot quantize AOI inference weights: {error}"))?;
        Ok(Some(Self {
            model: Arc::new(model),
            tokenizer: Arc::new(tokenizer),
            model_name,
        }))
    }

    #[cfg(test)]
    fn from_parts(model: NativeTransformer, tokenizer: BpeTokenizer) -> Result<Self, String> {
        if model.config().vocab_size != tokenizer.vocab_size() {
            return Err("AOI model and tokenizer vocabulary sizes do not match".into());
        }
        let quantized = model
            .quantized_inference()
            .map_err(|error| format!("cannot quantize AOI inference weights: {error}"))?;
        Ok(Self {
            model: Arc::new(quantized),
            tokenizer: Arc::new(tokenizer),
            model_name: "AOI Native Transformer INT8".into(),
        })
    }

    pub fn model(&self) -> &str {
        &self.model_name
    }

    pub fn analyst_model(&self) -> &str {
        "aoi-native-primary"
    }

    pub fn critic_model(&self) -> &str {
        "aoi-native-critic"
    }

    pub fn reviewer_model(&self) -> &str {
        "aoi-native-reviewer"
    }

    pub fn learning_model(&self) -> &str {
        "aoi-native-learning"
    }

    pub async fn complete_with_options(
        &self,
        system_prompt: &str,
        history: &[StoredMessage],
        user_message: &str,
        max_tokens: u32,
        temperature: f32,
    ) -> Result<String, InferenceError> {
        self.complete_with_model(
            "aoi-native",
            system_prompt,
            history,
            user_message,
            max_tokens,
            temperature,
        )
        .await
    }

    /// Role names select internal reasoning prompts only. All roles use the
    /// same AOI-owned weights and tokenizer; there are no external model calls.
    pub async fn complete_with_model(
        &self,
        internal_role: &str,
        system_prompt: &str,
        history: &[StoredMessage],
        user_message: &str,
        max_tokens: u32,
        temperature: f32,
    ) -> Result<String, InferenceError> {
        let model = self.model.clone();
        let tokenizer = self.tokenizer.clone();
        let system_prompt = system_prompt.to_owned();
        let history = history.to_vec();
        let user_message = user_message.to_owned();
        let internal_role = internal_role.to_owned();
        tokio::task::spawn_blocking(move || {
            let prompt = build_prompt(&system_prompt, &history, &user_message);
            if prompt.len() > MAX_PROMPT_BYTES {
                return Err(InferenceError::Generation);
            }
            let context_limit = model.config().max_seq_len;
            if context_limit < 2 {
                return Err(InferenceError::Generation);
            }
            let requested = (max_tokens as usize).clamp(1, 4096);
            let generation_budget = requested
                .min((context_limit / 3).max(1))
                .min(context_limit - 1);
            let prompt_budget = context_limit - generation_budget;
            let input_ids = build_prompt_tokens(
                &tokenizer,
                &system_prompt,
                &history,
                &user_message,
                prompt_budget,
            );
            if input_ids.is_empty() || input_ids.len() > context_limit {
                return Err(InferenceError::Generation);
            }
            let seed = generation_seed(&internal_role, &prompt);
            let generation = GenerationConfig {
                max_new_tokens: generation_budget,
                temperature: if temperature.is_finite() {
                    temperature.clamp(0.0, 1.5)
                } else {
                    0.7
                },
                top_k: 40,
                top_p: 0.92,
                repetition_penalty: 1.08,
                repetition_window: 96,
                seed,
                stop_at_eos: true,
            };
            let output = model
                .generate(&input_ids, &generation)
                .map_err(|_| InferenceError::Generation)?;
            let new_tokens = &output[input_ids.len().min(output.len())..];
            let text = tokenizer
                .decode(new_tokens)
                .map_err(|_| InferenceError::Generation)?;
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Err(InferenceError::Generation);
            }
            Ok(trimmed.to_owned())
        })
        .await
        .map_err(|_| InferenceError::Worker)?
    }
}

fn generation_seed(role: &str, prompt: &str) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in role.bytes().chain(prompt.bytes()) {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash.max(1)
}

fn build_prompt_tokens(
    tokenizer: &BpeTokenizer,
    system: &str,
    history: &[StoredMessage],
    user: &str,
    prompt_budget: usize,
) -> Vec<u32> {
    if prompt_budget == 0 {
        return Vec::new();
    }
    let content_budget = prompt_budget.saturating_sub(1);
    if content_budget == 0 {
        return vec![aoi_llm::BOS_ID];
    }

    // Keep training/inference token boundaries identical for complete prompts.
    // The segmented fallback below is used only when truncation is required.
    let canonical_prompt = build_prompt(system, history, user);
    let canonical_ids = tokenizer.encode(&canonical_prompt);
    if canonical_ids.len() <= content_budget {
        let mut ids = Vec::with_capacity(canonical_ids.len() + 1);
        ids.push(aoi_llm::BOS_ID);
        ids.extend(canonical_ids);
        return ids;
    }

    let user_header = tokenizer.encode("<|user|>\n");
    let user_footer = tokenizer.encode("\n<|assistant|>\n");
    let safe_user = aoi_llm::escape_chat_content(user);
    let mut user_body = tokenizer.encode(&safe_user);
    let marker_budget = user_header.len().saturating_add(user_footer.len());
    if marker_budget >= content_budget {
        let fallback = tokenizer.encode(&safe_user);
        let keep_from = fallback.len().saturating_sub(content_budget);
        let mut ids = vec![aoi_llm::BOS_ID];
        ids.extend_from_slice(&fallback[keep_from..]);
        return ids;
    }

    let body_budget = content_budget
        .saturating_sub(marker_budget)
        .min(content_budget.saturating_mul(2) / 3);
    if user_body.len() > body_budget {
        user_body = user_body.split_off(user_body.len() - body_budget);
    }

    let mut user_ids = user_header;
    user_ids.extend(user_body);
    user_ids.extend(user_footer);

    let safe_system = aoi_llm::escape_chat_content(system);
    let mut system_ids = tokenizer.encode(&format!("<|system|>\n{safe_system}\n"));
    let system_budget = content_budget.saturating_sub(user_ids.len());
    system_ids.truncate(system_budget);

    let history_budget = content_budget
        .saturating_sub(system_ids.len())
        .saturating_sub(user_ids.len());
    let mut history_chunks: Vec<Vec<u32>> = Vec::new();
    let mut history_used = 0usize;
    for message in history.iter().rev() {
        if !matches!(message.role.as_str(), "user" | "assistant") {
            continue;
        }
        if history_chunks.len() >= MAX_HISTORY_MESSAGES {
            break;
        }
        let role = if message.role == "assistant" {
            "assistant"
        } else {
            "user"
        };
        let safe_content = aoi_llm::escape_chat_content(&message.content);
        let chunk = tokenizer.encode(&format!("<|{role}|>\n{safe_content}\n"));
        if history_used.saturating_add(chunk.len()) > history_budget {
            break;
        }
        history_used += chunk.len();
        history_chunks.push(chunk);
    }
    history_chunks.reverse();

    let mut ids = Vec::with_capacity(prompt_budget);
    ids.push(aoi_llm::BOS_ID);
    ids.extend(system_ids);
    for chunk in history_chunks {
        ids.extend(chunk);
    }
    ids.extend(user_ids);
    ids
}

fn build_prompt(system: &str, history: &[StoredMessage], user: &str) -> String {
    let mut output =
        String::with_capacity(system.len().saturating_add(user.len()).saturating_add(2048));
    output.push_str("<|system|>\n");
    output.push_str(&aoi_llm::escape_chat_content(system));
    output.push('\n');

    let mut selected: Vec<&StoredMessage> = history
        .iter()
        .rev()
        .filter(|message| matches!(message.role.as_str(), "user" | "assistant"))
        .take(MAX_HISTORY_MESSAGES)
        .collect();
    selected.reverse();
    let mut used = output.len().saturating_add(user.len());
    let mut retained = Vec::new();
    for message in selected.into_iter().rev() {
        if used.saturating_add(message.content.len()) > MAX_PROMPT_BYTES {
            break;
        }
        used += message.content.len();
        retained.push(message);
    }
    retained.reverse();
    for message in retained {
        let role = if message.role == "assistant" {
            "assistant"
        } else {
            "user"
        };
        output.push_str("<|");
        output.push_str(role);
        output.push_str("|>\n");
        output.push_str(&aoi_llm::escape_chat_content(&message.content));
        output.push('\n');
    }
    output.push_str("<|user|>\n");
    output.push_str(&aoi_llm::escape_chat_content(user));
    output.push_str("\n<|assistant|>\n");
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use aoi_llm::{ModelConfig, NativeTransformer};

    fn tiny_runtime() -> LocalLanguageModel {
        let corpus = "AOIは独自の言語モデルです。";
        let tokenizer = BpeTokenizer::train(corpus, 258).unwrap();
        let model = NativeTransformer::new(
            ModelConfig {
                vocab_size: tokenizer.vocab_size(),
                hidden_size: 16,
                num_layers: 1,
                num_heads: 2,
                intermediate_size: 32,
                max_seq_len: 32,
                rms_norm_epsilon: 1.0e-5,
            },
            19,
        )
        .unwrap();
        LocalLanguageModel::from_parts(model, tokenizer).unwrap()
    }

    #[test]
    fn local_runtime_is_safe_to_share_with_blocking_workers() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<LocalLanguageModel>();
    }

    #[test]
    fn prompt_keeps_role_boundaries_and_recent_history() {
        let history = vec![
            StoredMessage {
                id: "1".into(),
                role: "user".into(),
                content: "old".into(),
                affect: None,
                feedback: None,
                reasoning: None,
            },
            StoredMessage {
                id: "2".into(),
                role: "assistant".into(),
                content: "reply".into(),
                affect: None,
                feedback: None,
                reasoning: None,
            },
        ];
        let prompt = build_prompt("system", &history, "new");
        assert!(prompt.starts_with("<|system|>"));
        assert!(prompt.contains("<|user|>\nold"));
        assert!(prompt.contains("<|assistant|>\nreply"));
        assert!(prompt.ends_with("<|assistant|>\n"));
    }

    #[test]
    fn token_budget_preserves_system_prefix_and_current_user_tail() {
        let tokenizer = BpeTokenizer::byte_level();
        let history = vec![StoredMessage {
            id: "old".into(),
            role: "user".into(),
            content: "old conversation".into(),
            affect: None,
            feedback: None,
            reasoning: None,
        }];
        let ids = build_prompt_tokens(
            &tokenizer,
            "SAFETY_AND_SYSTEM_RULES",
            &history,
            "CURRENT_USER_REQUEST",
            64,
        );
        assert!(ids.len() <= 64);
        assert_eq!(ids.first(), Some(&aoi_llm::BOS_ID));
        let decoded = tokenizer.decode(&ids).unwrap();
        assert!(decoded.starts_with("<|system|>"));
        assert!(decoded.contains("CURRENT_USER_REQUEST"));
        assert!(decoded.ends_with("<|assistant|>\n"));
    }

    #[test]
    fn role_selection_never_switches_model_weights() {
        let runtime = tiny_runtime();
        assert_eq!(runtime.model(), "AOI Native Transformer INT8");
        assert_eq!(runtime.analyst_model(), "aoi-native-primary");
        assert_eq!(runtime.learning_model(), "aoi-native-learning");
        let worker_clone = runtime.clone();
        assert!(Arc::ptr_eq(&runtime.model, &worker_clone.model));
        assert!(Arc::ptr_eq(&runtime.tokenizer, &worker_clone.tokenizer));
    }
}
