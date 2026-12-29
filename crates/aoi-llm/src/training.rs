use serde::{Deserialize, Serialize};

use crate::model::{ModelError, NativeTransformer};
use crate::tokenizer::{BpeTokenizer, BOS_ID, EOS_ID};

const MAX_CORPUS_BYTES: usize = 32 * 1024 * 1024;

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
                values[item] = values[item] * (1.0 - learning_rate * decay)
                    - learning_rate * adaptive_update;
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
