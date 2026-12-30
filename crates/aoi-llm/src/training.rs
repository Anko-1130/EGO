use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::model::{ModelError, NativeTransformer, QuantizedNativeTransformer};
use crate::tokenizer::{escape_chat_content, BpeTokenizer, BOS_ID, EOS_ID};

const MAX_CORPUS_BYTES: usize = 32 * 1024 * 1024;
const MAX_CHAT_CORPUS_BYTES: usize = 4 * 1024 * 1024;
const MAX_CHAT_EXAMPLES: usize = 100_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingConfig {
    pub epochs: usize,
    pub sequence_length: usize,
    pub learning_rate: f32,
    pub min_learning_rate: f32,
    pub warmup_steps: usize,
    pub weight_decay: f32,
    pub gradient_clip_norm: f32,
    pub max_steps: usize,
    pub seed: u64,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            epochs: 1,
            sequence_length: 128,
            learning_rate: 3.0e-4,
            min_learning_rate: 3.0e-5,
            warmup_steps: 20,
            weight_decay: 0.01,
            gradient_clip_norm: 1.0,
            max_steps: 0,
            seed: 0xA01_2026,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationReport {
    pub samples: usize,
    pub tokens_evaluated: usize,
    pub mean_loss: f32,
    pub perplexity: f64,
}

/// One deterministic quality/storage observation for an inference precision profile.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrecisionProfileEvaluation {
    pub profile: String,
    pub evaluation: EvaluationReport,
    /// Logical weight bytes, including quantization scales and normalization vectors.
    pub logical_weight_bytes: usize,
    /// Ratio against the FP32 source model's logical weight bytes.
    pub weight_ratio_to_fp32: f64,
    /// Incremental INT8 key/value cache bytes per token; unavailable for FP32 training weights.
    pub kv_cache_bytes_per_token: Option<usize>,
    pub loss_delta_vs_fp32: f32,
    pub perplexity_ratio_vs_fp32: f64,
}

/// Same tokenizer, held-out corpus and sequence length evaluated at all three profiles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrecisionComparisonReport {
    pub sequence_length: usize,
    pub fp32: PrecisionProfileEvaluation,
    pub int8: PrecisionProfileEvaluation,
    pub mixed_int8_int4: PrecisionProfileEvaluation,
    pub resource_measurement_note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingReport {
    pub steps: usize,
    pub tokens_seen: usize,
    pub examples: usize,
    pub mean_loss: f32,
    pub epoch_losses: Vec<f32>,
}

#[derive(Debug)]
pub enum TrainingError {
    InvalidConfig(String),
    InsufficientCorpus,
    Model(ModelError),
}

impl std::fmt::Display for TrainingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "{message}"),
            Self::InsufficientCorpus => write!(f, "training corpus is too small for one sequence"),
            Self::Model(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for TrainingError {}

impl From<ModelError> for TrainingError {
    fn from(value: ModelError) -> Self {
        Self::Model(value)
    }
}

struct AdamW {
    first_moment: Vec<Vec<f32>>,
    second_moment: Vec<Vec<f32>>,
    step: u64,
}

impl AdamW {
    fn new(parameters: &[(String, crate::Tensor)]) -> Self {
        Self {
            first_moment: parameters
                .iter()
                .map(|(_, tensor)| vec![0.0; tensor.data().len()])
                .collect(),
            second_moment: parameters
                .iter()
                .map(|(_, tensor)| vec![0.0; tensor.data().len()])
                .collect(),
            step: 0,
        }
    }

    fn update(
        &mut self,
        parameters: &[(String, crate::Tensor)],
        learning_rate: f32,
        weight_decay: f32,
        clip_norm: f32,
    ) -> Result<(), TrainingError> {
        self.step = self.step.saturating_add(1);
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let epsilon = 1.0e-8f32;
        let norm_squared: f64 = parameters
            .iter()
            .flat_map(|(_, tensor)| tensor.grad())
            .map(|gradient| (gradient as f64) * (gradient as f64))
            .sum();
        let norm = norm_squared.sqrt() as f32;
        let clip_scale = if norm > clip_norm && norm > 0.0 {
            clip_norm / norm
        } else {
            1.0
        };
        let correction1 = 1.0 - beta1.powf(self.step as f32);
        let correction2 = 1.0 - beta2.powf(self.step as f32);

        for (index, (name, tensor)) in parameters.iter().enumerate() {
            let mut values = tensor.data();
            let gradients = tensor.grad();
            if values.len() != gradients.len() {
                return Err(TrainingError::InvalidConfig(
                    "optimizer gradient shape mismatch".into(),
                ));
            }
            for item in 0..values.len() {
                let gradient = gradients[item] * clip_scale;
                self.first_moment[index][item] =
                    beta1 * self.first_moment[index][item] + (1.0 - beta1) * gradient;
                self.second_moment[index][item] =
                    beta2 * self.second_moment[index][item] + (1.0 - beta2) * gradient * gradient;
                let first = self.first_moment[index][item] / correction1;
                let second = self.second_moment[index][item] / correction2;
                let decay = if name.ends_with("_norm") || name == "final_norm" {
                    0.0
                } else {
                    weight_decay
                };
                let adaptive_update = first / (second.sqrt() + epsilon);
                values[item] =
                    values[item] * (1.0 - learning_rate * decay) - learning_rate * adaptive_update;
            }
            tensor.set_data(&values).map_err(ModelError::from)?;
        }
        Ok(())
    }
}

/// Train the native decoder with next-token prediction and AdamW.
/// The tokenizer must have been trained on the intended domain corpus first.
pub fn train_corpus(
    model: &NativeTransformer,
    tokenizer: &BpeTokenizer,
    corpus: &str,
    config: &TrainingConfig,
) -> Result<TrainingReport, TrainingError> {
    if corpus.len() > MAX_CORPUS_BYTES {
        return Err(TrainingError::InvalidConfig(
            "training corpus exceeds the 32 MiB in-memory limit".into(),
        ));
    }
    if config.epochs == 0
        || config.sequence_length < 2
        || config.sequence_length > model.config().max_seq_len
        || !config.learning_rate.is_finite()
        || config.learning_rate <= 0.0
        || !config.min_learning_rate.is_finite()
        || config.min_learning_rate < 0.0
        || config.min_learning_rate > config.learning_rate
        || !config.weight_decay.is_finite()
        || config.weight_decay < 0.0
        || !config.gradient_clip_norm.is_finite()
        || config.gradient_clip_norm <= 0.0
    {
        return Err(TrainingError::InvalidConfig(
            "training hyperparameters are invalid".into(),
        ));
    }
    if tokenizer.vocab_size() != model.config().vocab_size {
        return Err(TrainingError::InvalidConfig(
            "tokenizer vocabulary size must match model vocabulary size".into(),
        ));
    }

    let mut tokens = Vec::new();
    for line in corpus.lines() {
        if !line.trim().is_empty() {
            tokens.push(BOS_ID);
            tokens.extend(tokenizer.encode(line));
            tokens.push(EOS_ID);
        }
    }
    if tokens.len() < 2 {
        return Err(TrainingError::InsufficientCorpus);
    }

    let stride = config.sequence_length;
    let mut examples: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    while start + 1 < tokens.len() {
        let end = (start + stride + 1).min(tokens.len());
        if end - start >= 2 {
            examples.push((start, end));
        }
        start += stride;
    }
    if examples.is_empty() {
        return Err(TrainingError::InsufficientCorpus);
    }

    let parameters = model.parameter_tensors();
    let mut optimizer = AdamW::new(&parameters);
    let steps_per_epoch = examples.len();
    let planned_steps = steps_per_epoch
        .saturating_mul(config.epochs)
        .min(if config.max_steps == 0 {
            usize::MAX
        } else {
            config.max_steps
        })
        .max(1);
    let mut rng = ShuffleRng(config.seed.max(1));
    let mut total_loss = 0.0f64;
    let mut epoch_losses = Vec::new();
    let mut steps = 0usize;
    let mut tokens_seen = 0usize;

    for _epoch in 0..config.epochs {
        let mut order: Vec<usize> = (0..examples.len()).collect();
        for index in (1..order.len()).rev() {
            let selected = (rng.next_u64() as usize) % (index + 1);
            order.swap(index, selected);
        }
        let mut epoch_loss = 0.0f64;
        let mut epoch_steps = 0usize;

        for example_index in order {
            if config.max_steps > 0 && steps >= config.max_steps {
                break;
            }
            let (start, end) = examples[example_index];
            let input = &tokens[start..end - 1];
            let target = &tokens[start + 1..end];
            let loss = model.loss_and_backward(input, target)?;
            let progress = if planned_steps <= 1 {
                1.0
            } else {
                steps as f32 / (planned_steps - 1) as f32
            };
            let learning_rate = if config.warmup_steps > 0 && steps < config.warmup_steps {
                config.learning_rate * (steps + 1) as f32 / config.warmup_steps as f32
            } else {
                let decay_progress = ((progress - 0.05) / 0.95).clamp(0.0, 1.0);
                config.min_learning_rate
                    + 0.5
                        * (config.learning_rate - config.min_learning_rate)
                        * (1.0 + (std::f32::consts::PI * decay_progress).cos())
            };
            optimizer.update(
                &parameters,
                learning_rate,
                config.weight_decay,
                config.gradient_clip_norm,
            )?;
            total_loss += loss as f64;
            epoch_loss += loss as f64;
            epoch_steps += 1;
            steps += 1;
            tokens_seen += input.len();
        }

        if epoch_steps > 0 {
            epoch_losses.push((epoch_loss / epoch_steps as f64) as f32);
        }
        if config.max_steps > 0 && steps >= config.max_steps {
            break;
        }
    }

    if steps == 0 {
        return Err(TrainingError::InsufficientCorpus);
    }
    Ok(TrainingReport {
        steps,
        tokens_seen,
        examples: examples.len(),
        mean_loss: (total_loss / steps as f64) as f32,
        epoch_losses,
    })
}

/// Evaluate a held-out corpus without updating model parameters.
pub fn evaluate_corpus(
    model: &NativeTransformer,
    tokenizer: &BpeTokenizer,
    corpus: &str,
    sequence_length: usize,
) -> Result<EvaluationReport, TrainingError> {
    if corpus.len() > MAX_CORPUS_BYTES {
        return Err(TrainingError::InvalidConfig(
            "evaluation corpus exceeds the 32 MiB in-memory limit".into(),
        ));
    }
    if sequence_length == 0 || sequence_length > model.config().max_seq_len {
        return Err(TrainingError::InvalidConfig(
            "evaluation sequence length is outside model context".into(),
        ));
    }
    if tokenizer.vocab_size() != model.config().vocab_size {
        return Err(TrainingError::InvalidConfig(
            "tokenizer vocabulary size must match model vocabulary size".into(),
        ));
    }
    let mut tokens = Vec::new();
    for line in corpus.lines() {
        if !line.trim().is_empty() {
            tokens.push(BOS_ID);
            tokens.extend(tokenizer.encode(line));
            tokens.push(crate::tokenizer::EOS_ID);
        }
    }
    if tokens.len() < 2 {
        return Err(TrainingError::InsufficientCorpus);
    }
    let mut weighted_loss = 0.0f64;
    let mut tokens_evaluated = 0usize;
    let mut samples = 0usize;
    let mut start = 0usize;
    while start + 1 < tokens.len() {
        let end = (start + sequence_length + 1).min(tokens.len());
        let input = &tokens[start..end - 1];
        let target = &tokens[start + 1..end];
        if !input.is_empty() {
            let loss = model.loss(input, target)?;
            weighted_loss += loss as f64 * input.len() as f64;
            tokens_evaluated += input.len();
            samples += 1;
        }
        start += sequence_length;
    }
    if tokens_evaluated == 0 {
        return Err(TrainingError::InsufficientCorpus);
    }
    let mean_loss = (weighted_loss / tokens_evaluated as f64) as f32;
    let perplexity = (mean_loss as f64).exp().min(f64::MAX);
    Ok(EvaluationReport {
        samples,
        tokens_evaluated,
        mean_loss,
        perplexity,
    })
}

/// Evaluate a held-out corpus using the quantized inference-only forward path.
pub fn evaluate_quantized_corpus(
    model: &QuantizedNativeTransformer,
    tokenizer: &BpeTokenizer,
    corpus: &str,
    sequence_length: usize,
) -> Result<EvaluationReport, TrainingError> {
    if corpus.len() > MAX_CORPUS_BYTES {
        return Err(TrainingError::InvalidConfig(
            "evaluation corpus exceeds the 32 MiB in-memory limit".into(),
        ));
    }
    if sequence_length == 0 || sequence_length > model.config().max_seq_len {
        return Err(TrainingError::InvalidConfig(
            "evaluation sequence length is outside model context".into(),
        ));
    }
    if tokenizer.vocab_size() != model.config().vocab_size {
        return Err(TrainingError::InvalidConfig(
            "tokenizer vocabulary size must match model vocabulary size".into(),
        ));
    }
    let mut tokens = Vec::new();
    for line in corpus.lines() {
        if !line.trim().is_empty() {
            tokens.push(BOS_ID);
            tokens.extend(tokenizer.encode(line));
            tokens.push(crate::tokenizer::EOS_ID);
        }
    }
    if tokens.len() < 2 {
        return Err(TrainingError::InsufficientCorpus);
    }
    let mut weighted_loss = 0.0f64;
    let mut tokens_evaluated = 0usize;
    let mut samples = 0usize;
    let mut start = 0usize;
    while start + 1 < tokens.len() {
        let end = (start + sequence_length + 1).min(tokens.len());
        let input = &tokens[start..end - 1];
        let target = &tokens[start + 1..end];
        if !input.is_empty() {
            let loss = model.loss(input, target)?;
            weighted_loss += loss as f64 * input.len() as f64;
            tokens_evaluated += input.len();
            samples += 1;
        }
        start += sequence_length;
    }
    if tokens_evaluated == 0 {
        return Err(TrainingError::InsufficientCorpus);
    }
    let mean_loss = (weighted_loss / tokens_evaluated as f64) as f32;
    let perplexity = (mean_loss as f64).exp().min(f64::MAX);
    Ok(EvaluationReport {
        samples,
        tokens_evaluated,
        mean_loss,
        perplexity,
    })
}

/// Evaluate FP32, legacy INT8 and AOI mixed INT8/INT4 inference on exactly
/// the same held-out text and sequence partition. This reports logical model
/// storage, not process RSS, latency or energy consumption.
pub fn compare_precision_profiles(
    model: &NativeTransformer,
    tokenizer: &BpeTokenizer,
    corpus: &str,
    sequence_length: usize,
) -> Result<PrecisionComparisonReport, TrainingError> {
    let fp32_evaluation = evaluate_corpus(model, tokenizer, corpus, sequence_length)?;
    let fp32_weight_bytes = model
        .config()
        .parameter_count()
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| TrainingError::InvalidConfig("FP32 weight byte count overflow".into()))?;

    let int8_model = model.quantized_inference()?;
    let int8_weight_bytes = int8_model.weight_storage_bytes();
    let int8_cache_bytes = int8_model.kv_cache_bytes_per_token();
    let int8_evaluation =
        evaluate_quantized_corpus(&int8_model, tokenizer, corpus, sequence_length)?;
    drop(int8_model);

    let mixed_model = model.compact_inference()?;
    let mixed_weight_bytes = mixed_model.weight_storage_bytes();
    let mixed_cache_bytes = mixed_model.kv_cache_bytes_per_token();
    let mixed_evaluation =
        evaluate_quantized_corpus(&mixed_model, tokenizer, corpus, sequence_length)?;

    let fp32_perplexity = fp32_evaluation.perplexity.max(f64::MIN_POSITIVE);
    let fp32_bytes = fp32_weight_bytes.max(1) as f64;
    let profile = |name: &str,
                   evaluation: EvaluationReport,
                   weight_bytes: usize,
                   cache_bytes: Option<usize>| PrecisionProfileEvaluation {
        profile: name.to_owned(),
        loss_delta_vs_fp32: evaluation.mean_loss - fp32_evaluation.mean_loss,
        perplexity_ratio_vs_fp32: evaluation.perplexity / fp32_perplexity,
        weight_ratio_to_fp32: weight_bytes as f64 / fp32_bytes,
        logical_weight_bytes: weight_bytes,
        kv_cache_bytes_per_token: cache_bytes,
        evaluation,
    };

    Ok(PrecisionComparisonReport {
        sequence_length,
        fp32: profile("FP32 training weights", fp32_evaluation.clone(), fp32_weight_bytes, None),
        int8: profile(
            "INT8 attention/embedding/FFN + INT8 KV",
            int8_evaluation,
            int8_weight_bytes,
            Some(int8_cache_bytes),
        ),
        mixed_int8_int4: profile(
            "INT8 attention/embedding + group-wise INT4 FFN + INT8 KV",
            mixed_evaluation,
            mixed_weight_bytes,
            Some(mixed_cache_bytes),
        ),
        resource_measurement_note: "Logical model storage and INT8 KV-cache size only. This report does not measure peak process memory, latency, throughput, thermal behavior or energy; use aoi-bench and target-device power instrumentation for those metrics.".into(),
    })
}

/// Return the exact role-marked text used to train the tokenizer for JSONL chat data.
/// Each non-empty line must be an object containing a `messages` array.
pub fn chat_corpus_text(corpus: &str) -> Result<String, TrainingError> {
    let conversations = parse_chat_jsonl(corpus)?;
    let mut output = String::new();
    for conversation in conversations {
        for (role, content) in conversation {
            output.push_str("<|");
            output.push_str(&role);
            output.push_str("|>\n");
            output.push_str(&escape_chat_content(&content));
            output.push('\n');
        }
        output.push('\n');
    }
    if output.is_empty() {
        return Err(TrainingError::InsufficientCorpus);
    }
    Ok(output)
}

type ChatConversation = Vec<(String, String)>;

fn parse_chat_jsonl(corpus: &str) -> Result<Vec<ChatConversation>, TrainingError> {
    if corpus.len() > MAX_CHAT_CORPUS_BYTES {
        return Err(TrainingError::InvalidConfig(
            "chat JSONL corpus exceeds the 4 MiB safety limit".into(),
        ));
    }
    let mut conversations = Vec::new();
    for (line_index, line) in corpus.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line).map_err(|error| {
            TrainingError::InvalidConfig(format!(
                "chat JSONL line {} is invalid: {error}",
                line_index + 1
            ))
        })?;
        let messages = value
            .get("messages")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                TrainingError::InvalidConfig(format!(
                    "chat JSONL line {} must contain a messages array",
                    line_index + 1
                ))
            })?;
        if messages.len() < 2 || messages.len() > 256 {
            return Err(TrainingError::InvalidConfig(format!(
                "chat JSONL line {} must contain 2 to 256 messages",
                line_index + 1
            )));
        }
        let mut conversation = Vec::with_capacity(messages.len());
        let mut has_user = false;
        let mut has_assistant = false;
        for (message_index, message) in messages.iter().enumerate() {
            let raw_role = message.get("role").and_then(Value::as_str).ok_or_else(|| {
                TrainingError::InvalidConfig(format!(
                    "chat JSONL line {} message {} has no string role",
                    line_index + 1,
                    message_index + 1
                ))
            })?;
            let role = match raw_role {
                "developer" | "system" => "system",
                "user" => "user",
                "assistant" => "assistant",
                other => return Err(TrainingError::InvalidConfig(format!(
                    "unsupported chat role '{other}' on line {}; only system, developer, user and assistant are accepted",
                    line_index + 1
                ))),
            };
            let content = message
                .get("content")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    TrainingError::InvalidConfig(format!(
                        "chat JSONL line {} message {} must have string content",
                        line_index + 1,
                        message_index + 1
                    ))
                })?;
            has_user |= role == "user";
            has_assistant |= role == "assistant";
            conversation.push((role.to_owned(), content.to_owned()));
        }
        if !has_user || !has_assistant {
            return Err(TrainingError::InvalidConfig(format!(
                "chat JSONL line {} must contain at least one user and one assistant message",
                line_index + 1
            )));
        }
        conversations.push(conversation);
    }
    if conversations.is_empty() {
        return Err(TrainingError::InsufficientCorpus);
    }
    Ok(conversations)
}

struct ChatSample {
    input: Vec<u32>,
    target: Vec<u32>,
    mask: Vec<bool>,
}

fn build_chat_samples(
    tokenizer: &BpeTokenizer,
    corpus: &str,
    sequence_length: usize,
) -> Result<Vec<ChatSample>, TrainingError> {
    let conversations = parse_chat_jsonl(corpus)?;
    let mut samples = Vec::new();
    for conversation in conversations {
        let mut transcript = String::new();
        let mut assistant_spans = Vec::new();
        let mut final_message_is_assistant = false;
        for (role, content) in &conversation {
            transcript.push_str("<|");
            transcript.push_str(role);
            transcript.push_str("|>\n");
            let start = transcript.len();
            transcript.push_str(&escape_chat_content(content));
            let end = transcript.len();
            if role == "assistant" {
                assistant_spans.push((start, end));
            }
            transcript.push('\n');
            final_message_is_assistant = role == "assistant";
        }

        // Byte offsets are computed after concatenating the full template so BPE
        // merges are identical to inference-time prompt encoding.
        let encoded = tokenizer.encode_with_offsets(&transcript);
        let mut ids = Vec::with_capacity(encoded.len() + 2);
        let mut supervised = Vec::with_capacity(encoded.len() + 2);
        ids.push(BOS_ID);
        supervised.push(false);
        for (token, start, end) in encoded {
            let selected = assistant_spans
                .iter()
                .any(|(span_start, span_end)| start < *span_end && end > *span_start);
            ids.push(token);
            supervised.push(selected);
        }
        ids.push(EOS_ID);
        supervised.push(final_message_is_assistant);

        let mut start = 0usize;
        while start + 1 < ids.len() {
            let end = (start + sequence_length + 1).min(ids.len());
            let target_mask = supervised[start + 1..end].to_vec();
            if target_mask.iter().any(|selected| *selected) {
                samples.push(ChatSample {
                    input: ids[start..end - 1].to_vec(),
                    target: ids[start + 1..end].to_vec(),
                    mask: target_mask,
                });
                if samples.len() > MAX_CHAT_EXAMPLES {
                    return Err(TrainingError::InvalidConfig(
                        "chat JSONL produces more than 100,000 training windows".into(),
                    ));
                }
            }
            start += sequence_length;
        }
    }
    if samples.is_empty() {
        return Err(TrainingError::InsufficientCorpus);
    }
    Ok(samples)
}

/// Supervised fine-tuning for multi-turn JSONL conversations.
/// Prompt/system/user tokens remain in the causal context, while loss and
/// gradients are applied only to assistant message content and a final EOS.
pub fn train_chat_corpus(
    model: &NativeTransformer,
    tokenizer: &BpeTokenizer,
    corpus: &str,
    config: &TrainingConfig,
) -> Result<TrainingReport, TrainingError> {
    if config.epochs == 0
        || config.sequence_length < 2
        || config.sequence_length > model.config().max_seq_len
        || !config.learning_rate.is_finite()
        || config.learning_rate <= 0.0
        || !config.min_learning_rate.is_finite()
        || config.min_learning_rate < 0.0
        || config.min_learning_rate > config.learning_rate
        || !config.weight_decay.is_finite()
        || config.weight_decay < 0.0
        || !config.gradient_clip_norm.is_finite()
        || config.gradient_clip_norm <= 0.0
    {
        return Err(TrainingError::InvalidConfig(
            "training hyperparameters are invalid".into(),
        ));
    }
    if tokenizer.vocab_size() != model.config().vocab_size {
        return Err(TrainingError::InvalidConfig(
            "tokenizer vocabulary size must match model vocabulary size".into(),
        ));
    }
    let examples = build_chat_samples(tokenizer, corpus, config.sequence_length)?;
    let parameters = model.parameter_tensors();
    let mut optimizer = AdamW::new(&parameters);
    let steps_per_epoch = examples.len();
    let planned_steps = steps_per_epoch
        .saturating_mul(config.epochs)
        .min(if config.max_steps == 0 {
            usize::MAX
        } else {
            config.max_steps
        })
        .max(1);
    let mut rng = ShuffleRng(config.seed.max(1));
    let mut total_loss = 0.0f64;
    let mut epoch_losses = Vec::new();
    let mut steps = 0usize;
    let mut tokens_seen = 0usize;

    for _epoch in 0..config.epochs {
        let mut order: Vec<usize> = (0..examples.len()).collect();
        for index in (1..order.len()).rev() {
            let selected = (rng.next_u64() as usize) % (index + 1);
            order.swap(index, selected);
        }
        let mut epoch_loss = 0.0f64;
        let mut epoch_steps = 0usize;
        for example_index in order {
            if config.max_steps > 0 && steps >= config.max_steps {
                break;
            }
            let example = &examples[example_index];
            let loss =
                model.loss_and_backward_masked(&example.input, &example.target, &example.mask)?;
            let progress = if planned_steps <= 1 {
                1.0
            } else {
                steps as f32 / (planned_steps - 1) as f32
            };
            let learning_rate = if config.warmup_steps > 0 && steps < config.warmup_steps {
                config.learning_rate * (steps + 1) as f32 / config.warmup_steps as f32
            } else {
                let decay_progress = ((progress - 0.05) / 0.95).clamp(0.0, 1.0);
                config.min_learning_rate
                    + 0.5
                        * (config.learning_rate - config.min_learning_rate)
                        * (1.0 + (std::f32::consts::PI * decay_progress).cos())
            };
            optimizer.update(
                &parameters,
                learning_rate,
                config.weight_decay,
                config.gradient_clip_norm,
            )?;
            let supervised_count = example.mask.iter().filter(|selected| **selected).count();
            total_loss += loss as f64;
            epoch_loss += loss as f64;
            epoch_steps += 1;
            steps += 1;
            tokens_seen += supervised_count;
        }
        if epoch_steps > 0 {
            epoch_losses.push((epoch_loss / epoch_steps as f64) as f32);
        }
        if config.max_steps > 0 && steps >= config.max_steps {
            break;
        }
    }
    if steps == 0 {
        return Err(TrainingError::InsufficientCorpus);
    }
    Ok(TrainingReport {
        steps,
        tokens_seen,
        examples: examples.len(),
        mean_loss: (total_loss / steps as f64) as f32,
        epoch_losses,
    })
}

/// Evaluate only assistant targets in a held-out JSONL conversation corpus.
pub fn evaluate_chat_corpus(
    model: &NativeTransformer,
    tokenizer: &BpeTokenizer,
    corpus: &str,
    sequence_length: usize,
) -> Result<EvaluationReport, TrainingError> {
    if sequence_length == 0 || sequence_length > model.config().max_seq_len {
        return Err(TrainingError::InvalidConfig(
            "evaluation sequence length is outside model context".into(),
        ));
    }
    if tokenizer.vocab_size() != model.config().vocab_size {
        return Err(TrainingError::InvalidConfig(
            "tokenizer vocabulary size must match model vocabulary size".into(),
        ));
    }
    let examples = build_chat_samples(tokenizer, corpus, sequence_length)?;
    let mut weighted_loss = 0.0f64;
    let mut tokens_evaluated = 0usize;
    for example in &examples {
        let count = example.mask.iter().filter(|selected| **selected).count();
        let loss = model.loss_masked(&example.input, &example.target, &example.mask)?;
        weighted_loss += loss as f64 * count as f64;
        tokens_evaluated += count;
    }
    if tokens_evaluated == 0 {
        return Err(TrainingError::InsufficientCorpus);
    }
    let mean_loss = (weighted_loss / tokens_evaluated as f64) as f32;
    Ok(EvaluationReport {
        samples: examples.len(),
        tokens_evaluated,
        mean_loss,
        perplexity: (mean_loss as f64).exp().min(f64::MAX),
    })
}

struct ShuffleRng(u64);

impl ShuffleRng {
    fn next_u64(&mut self) -> u64 {
        let mut value = self.0;
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        self.0 = value.max(1);
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModelConfig, NativeTransformer};

    #[test]
    fn chat_sft_trains_only_assistant_response_spans() {
        let corpus = r#"{"messages":[{"role":"system","content":"丁寧に答える。"},{"role":"user","content":"AOIとは？"},{"role":"assistant","content":"AOIは独自の知能システムです。"}]}"#;
        let tokenizer_corpus = chat_corpus_text(corpus).unwrap();
        let tokenizer = BpeTokenizer::train(&tokenizer_corpus, 270).unwrap();
        let model = NativeTransformer::new(
            ModelConfig {
                vocab_size: tokenizer.vocab_size(),
                hidden_size: 16,
                num_layers: 1,
                num_heads: 2,
                intermediate_size: 32,
                max_seq_len: 64,
                rms_norm_epsilon: 1.0e-5,
            },
            43,
        )
        .unwrap();
        let report = train_chat_corpus(
            &model,
            &tokenizer,
            corpus,
            &TrainingConfig {
                epochs: 1,
                sequence_length: 32,
                warmup_steps: 0,
                max_steps: 2,
                ..TrainingConfig::default()
            },
        )
        .unwrap();
        assert!(report.steps >= 1 && report.steps <= 2);
        assert!(report.tokens_seen > 0);
        assert!(report.mean_loss.is_finite());
        let evaluation = evaluate_chat_corpus(&model, &tokenizer, corpus, 32).unwrap();
        assert!(evaluation.perplexity.is_finite());
    }

    #[test]
    fn chat_sft_rejects_unsupported_tool_roles_instead_of_silently_mislearning() {
        let corpus = r#"{"messages":[{"role":"user","content":"run"},{"role":"tool","content":"done"},{"role":"assistant","content":"done"}]}"#;
        assert!(chat_corpus_text(corpus).is_err());
    }

    #[test]
    fn quantized_corpus_evaluation_tracks_fp32_quality() {
        let corpus = "AOIは独自の知能モデルです。低電力推論を検証します。\n".repeat(3);
        let tokenizer = BpeTokenizer::train(&corpus, 270).unwrap();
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
            441,
        )
        .unwrap();
        let fp32 = evaluate_corpus(&model, &tokenizer, &corpus, 16).unwrap();
        let quantized_model = model.quantized_inference().unwrap();
        let quantized =
            evaluate_quantized_corpus(&quantized_model, &tokenizer, &corpus, 16).unwrap();
        assert!(quantized.mean_loss.is_finite());
        assert!(quantized.perplexity.is_finite());
        assert_eq!(fp32.tokens_evaluated, quantized.tokens_evaluated);
        assert!(
            (fp32.mean_loss - quantized.mean_loss).abs() < 0.1,
            "FP32 loss={} Q8 loss={}",
            fp32.mean_loss,
            quantized.mean_loss
        );

        let comparison = compare_precision_profiles(&model, &tokenizer, &corpus, 16).unwrap();
        assert_eq!(
            comparison.fp32.evaluation.tokens_evaluated,
            comparison.int8.evaluation.tokens_evaluated
        );
        assert_eq!(
            comparison.fp32.evaluation.tokens_evaluated,
            comparison.mixed_int8_int4.evaluation.tokens_evaluated
        );
        assert_eq!(
            comparison.fp32.logical_weight_bytes,
            model.config().parameter_count() * std::mem::size_of::<f32>()
        );
        assert!(comparison.int8.weight_ratio_to_fp32 < 1.0);
        assert!(
            comparison.mixed_int8_int4.weight_ratio_to_fp32 < comparison.int8.weight_ratio_to_fp32
        );
        assert_eq!(comparison.int8.kv_cache_bytes_per_token, Some(40));
        assert_eq!(
            comparison.mixed_int8_int4.kv_cache_bytes_per_token,
            Some(24)
        );
        assert!(
            comparison.mixed_int8_int4.kv_cache_bytes_per_token
                < comparison.int8.kv_cache_bytes_per_token
        );
        assert!(comparison.mixed_int8_int4.evaluation.mean_loss.is_finite());
        assert!(comparison.mixed_int8_int4.evaluation.perplexity.is_finite());
        assert!(comparison
            .resource_measurement_note
            .contains("does not measure"));
    }

    #[test]
    fn trainer_updates_model_and_reports_finite_loss() {
        let corpus = "AOIは独自の言語モデルを学習します。Transformerは次のトークンを予測します。\n"
            .repeat(20);
        let tokenizer = BpeTokenizer::train(&corpus, 270).unwrap();
        let model = NativeTransformer::new(
            ModelConfig {
                vocab_size: tokenizer.vocab_size(),
                hidden_size: 16,
                num_layers: 1,
                num_heads: 2,
                intermediate_size: 32,
                max_seq_len: 16,
                rms_norm_epsilon: 1.0e-5,
            },
            42,
        )
        .unwrap();
        let report = train_corpus(
            &model,
            &tokenizer,
            &corpus,
            &TrainingConfig {
                epochs: 1,
                sequence_length: 8,
                warmup_steps: 0,
                max_steps: 2,
                ..TrainingConfig::default()
            },
        )
        .unwrap();
        assert_eq!(report.steps, 2);
        assert!(report.mean_loss.is_finite() && report.mean_loss > 0.0);
    }
}
