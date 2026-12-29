use serde::{Deserialize, Serialize};
use std::fmt;

use crate::tensor::Tensor;
use crate::tokenizer::{BOS_ID, EOS_ID};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub max_seq_len: usize,
    pub rms_norm_epsilon: f32,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            vocab_size: 512,
            hidden_size: 128,
            num_layers: 4,
            num_heads: 4,
            intermediate_size: 384,
            max_seq_len: 256,
            rms_norm_epsilon: 1.0e-5,
        }
    }
}

impl ModelConfig {
    pub fn validate(&self) -> Result<(), ModelError> {
        if self.vocab_size < 258
            || self.vocab_size > 262_144
            || self.hidden_size < 8
            || self.hidden_size > 4096
            || self.num_layers == 0
            || self.num_layers > 64
            || self.num_heads == 0
            || self.hidden_size % self.num_heads != 0
            || (self.hidden_size / self.num_heads) % 2 != 0
            || self.intermediate_size < self.hidden_size
            || self.intermediate_size > self.hidden_size.saturating_mul(8)
            || self.max_seq_len < 2
            || self.max_seq_len > 32768
            || !self.rms_norm_epsilon.is_finite()
            || self.rms_norm_epsilon <= 0.0
            || self.parameter_count() > 100_000_000
        {
            return Err(ModelError::InvalidConfig(
                "dimensions, attention heads, context length or RMSNorm epsilon are invalid".into(),
            ));
        }
        Ok(())
    }

    pub fn parameter_count(&self) -> usize {
        let d = self.hidden_size;
        let f = self.intermediate_size;
        let embedding = self.vocab_size.saturating_mul(d);
        let per_layer = 4usize
            .saturating_mul(d.saturating_mul(d))
            .saturating_add(3usize.saturating_mul(d.saturating_mul(f)))
            .saturating_add(2usize.saturating_mul(d));
        embedding
            .saturating_add(self.num_layers.saturating_mul(per_layer))
            .saturating_add(d)
    }
}

#[derive(Debug)]
pub enum ModelError {
    InvalidConfig(String),
    InvalidInput(String),
    Tensor(String),
    Tokenizer(String),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message)
            | Self::InvalidInput(message)
            | Self::Tensor(message)
            | Self::Tokenizer(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<String> for ModelError {
    fn from(value: String) -> Self {
        Self::Tensor(value)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub repetition_window: usize,
    pub seed: u64,
    pub stop_at_eos: bool,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            temperature: 0.8,
            top_k: 40,
            top_p: 0.92,
            repetition_penalty: 1.08,
            repetition_window: 96,
            seed: 0xA01_2026,
            stop_at_eos: true,
        }
    }
}

struct TransformerLayer {
    attention_norm: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_output: Tensor,
    mlp_norm: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
}

pub struct NativeTransformer {
    config: ModelConfig,
    token_embedding: Tensor,
    layers: Vec<TransformerLayer>,
    final_norm: Tensor,
}

impl NativeTransformer {
    pub fn new(config: ModelConfig, seed: u64) -> Result<Self, ModelError> {
        config.validate()?;
        let mut rng = DeterministicRng(seed);
        let d = config.hidden_size;
        let f = config.intermediate_size;
        let token_embedding = random_weight(&mut rng, config.vocab_size, d, 0.02)?;
        let mut layers = Vec::with_capacity(config.num_layers);
        let residual_scale = 1.0 / (2.0 * config.num_layers as f32).sqrt();
        for _ in 0..config.num_layers {
            layers.push(TransformerLayer {
                attention_norm: ones(1, d)?,
                query: random_weight(&mut rng, d, d, 1.0 / (d as f32).sqrt())?,
                key: random_weight(&mut rng, d, d, 1.0 / (d as f32).sqrt())?,
                value: random_weight(&mut rng, d, d, 1.0 / (d as f32).sqrt())?,
                attention_output: random_weight(
                    &mut rng,
                    d,
                    d,
                    residual_scale / (d as f32).sqrt(),
                )?,
                mlp_norm: ones(1, d)?,
                gate: random_weight(&mut rng, d, f, 1.0 / (d as f32).sqrt())?,
                up: random_weight(&mut rng, d, f, 1.0 / (d as f32).sqrt())?,
                down: random_weight(&mut rng, f, d, residual_scale / (f as f32).sqrt())?,
            });
        }
        let final_norm = ones(1, d)?;
        Ok(Self {
            config,
            token_embedding,
            layers,
            final_norm,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn forward_logits(&self, input_ids: &[u32]) -> Result<Vec<f32>, ModelError> {
        let logits = self.forward(input_ids)?;
        Ok(logits.data())
    }

    pub fn loss_and_backward(
        &self,
        input_ids: &[u32],
        target_ids: &[u32],
    ) -> Result<f32, ModelError> {
        if input_ids.is_empty()
            || input_ids.len() != target_ids.len()
            || input_ids.len() > self.config.max_seq_len
            || input_ids
                .iter()
                .any(|id| *id as usize >= self.config.vocab_size)
            || target_ids
                .iter()
                .any(|id| *id as usize >= self.config.vocab_size)
        {
            return Err(ModelError::InvalidInput(
                "training sequence is empty, mismatched or outside the model context/vocabulary"
                    .into(),
            ));
        }
        let logits = self.forward(input_ids)?;
        let targets: Vec<usize> = target_ids.iter().map(|id| *id as usize).collect();
        let loss = Tensor::cross_entropy(&logits, &targets)?;
        let value = loss.data()[0];
        if !value.is_finite() {
            return Err(ModelError::Tensor("training loss is not finite".into()));
        }
        loss.backward()?;
        Ok(value)
    }

    /// Train only selected target positions while retaining the full causal context.
    pub fn loss_and_backward_masked(
        &self,
        input_ids: &[u32],
        target_ids: &[u32],
        mask: &[bool],
    ) -> Result<f32, ModelError> {
        self.validate_training_sequence(input_ids, target_ids)?;
        if mask.len() != target_ids.len() || !mask.iter().any(|active| *active) {
            return Err(ModelError::InvalidInput(
                "supervision mask must match targets and select at least one token".into(),
            ));
        }
        let logits = self.forward(input_ids)?;
        let targets: Vec<usize> = target_ids.iter().map(|id| *id as usize).collect();
        let loss = Tensor::masked_cross_entropy(&logits, &targets, mask)?;
        let value = loss.data()[0];
        if !value.is_finite() {
            return Err(ModelError::Tensor(
                "masked training loss is not finite".into(),
            ));
        }
        loss.backward()?;
        Ok(value)
    }

    /// Evaluate selected target positions without changing weights.
    pub fn loss_masked(
        &self,
        input_ids: &[u32],
        target_ids: &[u32],
        mask: &[bool],
    ) -> Result<f32, ModelError> {
        self.validate_training_sequence(input_ids, target_ids)?;
        if mask.len() != target_ids.len() || !mask.iter().any(|active| *active) {
            return Err(ModelError::InvalidInput(
                "supervision mask must match targets and select at least one token".into(),
            ));
        }
        let logits = self.forward(input_ids)?;
        let targets: Vec<usize> = target_ids.iter().map(|id| *id as usize).collect();
        let value = Tensor::masked_cross_entropy(&logits, &targets, mask)?.data()[0];
        if !value.is_finite() {
            return Err(ModelError::Tensor(
                "masked evaluation loss is not finite".into(),
            ));
        }
        Ok(value)
    }

    fn validate_training_sequence(
        &self,
        input_ids: &[u32],
        target_ids: &[u32],
    ) -> Result<(), ModelError> {
        if input_ids.is_empty()
            || input_ids.len() != target_ids.len()
            || input_ids.len() > self.config.max_seq_len
            || input_ids
                .iter()
                .chain(target_ids.iter())
                .any(|id| *id as usize >= self.config.vocab_size)
        {
            return Err(ModelError::InvalidInput(
                "training sequence is empty, mismatched or outside the model context/vocabulary"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Compute teacher-forced next-token cross-entropy without changing weights.
    pub fn loss(&self, input_ids: &[u32], target_ids: &[u32]) -> Result<f32, ModelError> {
        if input_ids.is_empty()
            || input_ids.len() != target_ids.len()
            || input_ids.len() > self.config.max_seq_len
            || input_ids
                .iter()
                .any(|id| *id as usize >= self.config.vocab_size)
            || target_ids
                .iter()
                .any(|id| *id as usize >= self.config.vocab_size)
        {
            return Err(ModelError::InvalidInput(
                "evaluation sequence is empty, mismatched or outside the model context/vocabulary"
                    .into(),
            ));
        }
        let logits = self.forward(input_ids)?;
        let targets: Vec<usize> = target_ids.iter().map(|id| *id as usize).collect();
        let value = Tensor::cross_entropy(&logits, &targets)?.data()[0];
        if !value.is_finite() {
            return Err(ModelError::Tensor("evaluation loss is not finite".into()));
        }
        Ok(value)
    }

    pub fn generate(
        &self,
        prompt_ids: &[u32],
        generation: &GenerationConfig,
    ) -> Result<Vec<u32>, ModelError> {
        if prompt_ids.is_empty()
            || prompt_ids
                .iter()
                .any(|id| *id as usize >= self.config.vocab_size)
        {
            return Err(ModelError::InvalidInput(
                "generation prompt must contain valid token ids".into(),
            ));
        }
        if !generation.temperature.is_finite()
            || generation.temperature < 0.0
            || !generation.top_p.is_finite()
            || !(0.0..=1.0).contains(&generation.top_p)
            || !generation.repetition_penalty.is_finite()
            || generation.repetition_penalty <= 0.0
        {
            return Err(ModelError::InvalidInput(
                "generation sampling parameters are invalid".into(),
            ));
        }

        let mut output = prompt_ids.to_vec();
        let mut rng = DeterministicRng(generation.seed.max(1));
        let max_new = generation.max_new_tokens.min(self.config.max_seq_len);
        for _ in 0..max_new {
            let start = output.len().saturating_sub(self.config.max_seq_len);
            let context = &output[start..];
            let logits = self.forward_logits(context)?;
            let vocab = self.config.vocab_size;
            let last = &logits[(context.len() - 1) * vocab..context.len() * vocab];
            let recent_start = output.len().saturating_sub(generation.repetition_window);
            let next = sample_next(last, &output[recent_start..], generation, &mut rng);
            if generation.stop_at_eos && next == EOS_ID {
                break;
            }
            output.push(next);
        }
        Ok(output)
    }

    pub(crate) fn parameter_tensors(&self) -> Vec<(String, Tensor)> {
        let mut parameters = vec![("token_embedding".into(), self.token_embedding.clone())];
        for (index, layer) in self.layers.iter().enumerate() {
            let prefix = format!("layers.{index}");
            parameters.push((
                format!("{prefix}.attention_norm"),
                layer.attention_norm.clone(),
            ));
            parameters.push((format!("{prefix}.query"), layer.query.clone()));
            parameters.push((format!("{prefix}.key"), layer.key.clone()));
            parameters.push((format!("{prefix}.value"), layer.value.clone()));
            parameters.push((
                format!("{prefix}.attention_output"),
                layer.attention_output.clone(),
            ));
            parameters.push((format!("{prefix}.mlp_norm"), layer.mlp_norm.clone()));
            parameters.push((format!("{prefix}.gate"), layer.gate.clone()));
            parameters.push((format!("{prefix}.up"), layer.up.clone()));
            parameters.push((format!("{prefix}.down"), layer.down.clone()));
        }
        parameters.push(("final_norm".into(), self.final_norm.clone()));
        parameters
    }

    pub(crate) fn set_parameters(&self, values: &[Vec<f32>]) -> Result<(), ModelError> {
        let parameters = self.parameter_tensors();
        if parameters.len() != values.len() {
            return Err(ModelError::InvalidInput(
                "checkpoint parameter count does not match architecture".into(),
            ));
        }
        for ((_, parameter), value) in parameters.iter().zip(values.iter()) {
            parameter.set_data(value)?;
        }
        Ok(())
    }

    fn forward(&self, input_ids: &[u32]) -> Result<Tensor, ModelError> {
        if input_ids.is_empty()
            || input_ids.len() > self.config.max_seq_len
            || input_ids
                .iter()
                .any(|id| *id as usize >= self.config.vocab_size)
        {
            return Err(ModelError::InvalidInput(
                "input token sequence is empty, too long or outside vocabulary".into(),
            ));
        }
        let ids: Vec<usize> = input_ids.iter().map(|id| *id as usize).collect();
        let d = self.config.hidden_size;
        let head_dim = d / self.config.num_heads;
        let mut hidden = Tensor::embedding(&ids, &self.token_embedding)?;

        for layer in &self.layers {
            let normalized =
                hidden.rms_norm(&layer.attention_norm, self.config.rms_norm_epsilon)?;
            let query = normalized.matmul(&layer.query)?;
            let key = normalized.matmul(&layer.key)?;
            let value = normalized.matmul(&layer.value)?;
            let mut attended: Option<Tensor> = None;

            for head in 0..self.config.num_heads {
                let start = head * head_dim;
                let end = start + head_dim;
                let q = query.slice_cols(start, end)?.rope(0)?;
                let k = key.slice_cols(start, end)?.rope(0)?;
                let v = value.slice_cols(start, end)?;
                let scores = q
                    .matmul(&k.transpose()?)?
                    .scale(1.0 / (head_dim as f32).sqrt())?;
                let probabilities = scores.causal_softmax()?;
                let head_output = probabilities.matmul(&v)?;
                attended = Some(match attended {
                    Some(previous) => Tensor::concat_cols(&previous, &head_output)?,
                    None => head_output,
                });
            }

            let attention_output = attended
                .ok_or_else(|| ModelError::InvalidConfig("model has no attention heads".into()))?
                .matmul(&layer.attention_output)?;
            hidden = hidden.add(&attention_output)?;

            let normalized = hidden.rms_norm(&layer.mlp_norm, self.config.rms_norm_epsilon)?;
            let gated = normalized.matmul(&layer.gate)?.silu()?;
            let up = normalized.matmul(&layer.up)?;
            let feed_forward = gated.mul(&up)?.matmul(&layer.down)?;
            hidden = hidden.add(&feed_forward)?;
        }

        let normalized = hidden.rms_norm(&self.final_norm, self.config.rms_norm_epsilon)?;
        Ok(normalized.matmul(&self.token_embedding.transpose()?)?)
    }
}

fn ones(rows: usize, cols: usize) -> Result<Tensor, ModelError> {
    Ok(Tensor::leaf(vec![1.0; rows * cols], rows, cols)?)
}

fn random_weight(
    rng: &mut DeterministicRng,
    rows: usize,
    cols: usize,
    scale: f32,
) -> Result<Tensor, ModelError> {
    let data: Vec<f32> = (0..rows * cols)
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
        .collect();
    Ok(Tensor::leaf(data, rows, cols)?)
}

fn sample_next(
    logits: &[f32],
    recent: &[u32],
    config: &GenerationConfig,
    rng: &mut DeterministicRng,
) -> u32 {
    let mut adjusted = logits.to_vec();
    // BOS is an input-only structural token. Never emit it as user-facing text.
    if let Some(value) = adjusted.get_mut(BOS_ID as usize) {
        *value = f32::NEG_INFINITY;
    }
    // Apply repetition penalty once per distinct token. Applying it for every
    // occurrence compounds the penalty and can suppress ordinary repeated words.
    let mut penalized = vec![false; adjusted.len()];
    for id in recent {
        if let Some(value) = adjusted.get_mut(*id as usize) {
            if !penalized[*id as usize] {
                penalized[*id as usize] = true;
                if *value >= 0.0 {
                    *value /= config.repetition_penalty;
                } else {
                    *value *= config.repetition_penalty;
                }
            }
        }
    }

    if config.temperature == 0.0 {
        return adjusted
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .map(|(index, _)| index as u32)
            .unwrap_or(0);
    }

    let temperature = config.temperature.max(1.0e-4);
    let mut candidates: Vec<(usize, f32)> = adjusted
        .iter()
        .enumerate()
        .map(|(index, value)| (index, *value / temperature))
        .collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if config.top_k > 0 && candidates.len() > config.top_k {
        candidates.truncate(config.top_k);
    }
    let maximum = candidates.first().map(|item| item.1).unwrap_or(0.0);
    let mut weights: Vec<f32> = candidates
        .iter()
        .map(|item| (item.1 - maximum).exp())
        .collect();
    let total: f32 = weights.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return candidates.first().map(|item| item.0 as u32).unwrap_or(0);
    }
    for weight in &mut weights {
        *weight /= total;
    }

    if config.top_p < 1.0 {
        let mut cumulative = 0.0;
        let mut keep = 0usize;
        for weight in &weights {
            cumulative += *weight;
            keep += 1;
            if cumulative >= config.top_p {
                break;
            }
        }
        candidates.truncate(keep.max(1));
        weights.truncate(keep.max(1));
        let norm: f32 = weights.iter().sum();
        for weight in &mut weights {
            *weight /= norm;
        }
    }

    let pick = rng.next_f32();
    let mut cumulative = 0.0;
    for ((token, _), weight) in candidates.iter().zip(weights.iter()) {
        cumulative += *weight;
        if pick <= cumulative {
            return *token as u32;
        }
    }
    candidates.last().map(|item| item.0 as u32).unwrap_or(0)
}

struct DeterministicRng(u64);

impl DeterministicRng {
    fn next_u64(&mut self) -> u64 {
        let mut value = self.0;
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        self.0 = value.max(1);
        self.0
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as u32) as f32 / ((1u32 << 24) - 1) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_model() -> NativeTransformer {
        NativeTransformer::new(
            ModelConfig {
                vocab_size: 258,
                hidden_size: 16,
                num_layers: 2,
                num_heads: 4,
                intermediate_size: 32,
                max_seq_len: 32,
                rms_norm_epsilon: 1.0e-5,
            },
            17,
        )
        .unwrap()
    }

    #[test]
    fn sampler_never_emits_bos_even_when_its_logit_is_highest() {
        let mut logits = vec![0.0; 258];
        logits[BOS_ID as usize] = 1000.0;
        logits[7] = 1.0;
        let config = GenerationConfig {
            temperature: 0.0,
            ..GenerationConfig::default()
        };
        let mut rng = DeterministicRng(91);
        assert_eq!(sample_next(&logits, &[], &config, &mut rng), 7);
    }

    #[test]
    fn repetition_penalty_is_applied_once_per_distinct_token() {
        let mut logits = vec![0.0; 258];
        logits[5] = 8.0;
        let mut once = DeterministicRng(1);
        let mut repeated = DeterministicRng(1);
        let config = GenerationConfig {
            temperature: 1.0,
            top_k: 258,
            top_p: 1.0,
            ..GenerationConfig::default()
        };
        let first = sample_next(&logits, &[5], &config, &mut once);
        let second = sample_next(&logits, &[5, 5, 5, 5], &config, &mut repeated);
        assert_eq!(first, second);
    }

    #[test]
    fn decoder_has_expected_logits_shape_and_finite_values() {
        let model = tiny_model();
        let logits = model.forward_logits(&[1, 2, 3]).unwrap();
        assert_eq!(logits.len(), 3 * 258);
        assert!(logits.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn causal_attention_does_not_let_future_tokens_change_earlier_logits() {
        let model = tiny_model();
        let a = model.forward_logits(&[1, 2, 3]).unwrap();
        let b = model.forward_logits(&[1, 2, 99]).unwrap();
        let first_row = 258;
        for index in 0..first_row {
            assert!((a[index] - b[index]).abs() < 1.0e-6);
        }
    }

    #[test]
    fn backward_produces_finite_parameter_gradients() {
        let model = tiny_model();
        let loss = model.loss_and_backward(&[1, 2, 3], &[2, 3, 4]).unwrap();
        assert!(loss.is_finite() && loss > 0.0);
        for (_, parameter) in model.parameter_tensors() {
            assert!(parameter.grad().iter().all(|value| value.is_finite()));
        }
    }

    #[test]
    fn generation_obeys_token_budget_and_vocabulary_bounds() {
        let model = tiny_model();
        let generated = model
            .generate(
                &[1, 2],
                &GenerationConfig {
                    max_new_tokens: 4,
                    temperature: 0.0,
                    ..GenerationConfig::default()
                },
            )
            .unwrap();
        assert!(generated.len() >= 2 && generated.len() <= 6);
        assert!(generated.iter().all(|id| *id < 258));
    }
}
