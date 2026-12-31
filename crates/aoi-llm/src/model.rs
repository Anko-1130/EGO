use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fmt;

use crate::row_basis::{
    compress_shared_rows, evaluate_shared_row_pack, AdaptiveProjection, DenseMatrix,
    RowBasisConfig, RowBasisError, SharedRowBasisEvaluation, SharedRowBasisPack,
};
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

type LayerMatrixSelector = for<'a> fn(&'a TransformerLayer) -> &'a Tensor;
type LayerMatrixFamily = (&'static str, LayerMatrixSelector);

pub struct NativeTransformer {
    config: ModelConfig,
    token_embedding: Tensor,
    layers: Vec<TransformerLayer>,
    final_norm: Tensor,
}
/// Counters for an experimental shared-row Transformer forward pass.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SharedRowBasisProjectionStats {
    pub projection_calls: usize,
    pub residual_rows_applied: usize,
    pub residual_macs_applied: usize,
    pub total_residual_macs: usize,
    pub priority_rows_scanned: usize,
    pub estimated_dense_projection_macs: usize,
    pub estimated_shared_projection_macs: usize,
    pub sum_of_local_skipped_l2_bounds: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct SharedRowBasisStorageStats {
    pub fp32_projection_bytes: usize,
    pub groupwise_int4_projection_bytes: usize,
    pub shared_row_basis_projection_bytes: usize,
    pub shared_ratio_to_fp32: f64,
    pub shared_ratio_to_groupwise_int4: f64,
}

/// Experimental inference view tied to its source FP32 transformer.
/// Build once and reuse. Do not train/update the source model while this
/// view is in use. This is not the production quantized server runtime.
pub struct SharedRowBasisRuntime<'a> {
    model: &'a NativeTransformer,
    query: SharedRowBasisPack,
    key: SharedRowBasisPack,
    value: SharedRowBasisPack,
    attention_output: SharedRowBasisPack,
    gate: SharedRowBasisPack,
    up: SharedRowBasisPack,
    down: SharedRowBasisPack,
}

/// Runtime cache precision is selected independently from on-disk weight precision.
/// Legacy Q8 snapshots retain INT8 K/V; compact snapshots use packed INT4 K/V.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KvCachePrecision {
    Int8,
    Int4,
}

/// Persistent inference-only model. Training remains FP32; inference stores
/// quantized weights and a versioned per-token K/V cache representation.
pub struct QuantizedNativeTransformer {
    pub(crate) config: ModelConfig,
    pub(crate) weights: InferenceWeights,
    pub(crate) kv_cache_precision: KvCachePrecision,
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

    /// Offline analysis of same-role projection matrices across Transformer layers.
    /// The returned pack metrics are estimates only; this method does not replace
    /// the production inference weights or measure runtime latency/energy.
    pub fn analyze_shared_row_basis(
        &self,
        config: RowBasisConfig,
    ) -> Result<Vec<SharedRowBasisEvaluation>, RowBasisError> {
        let families: [LayerMatrixFamily; 7] = [
            ("attention.query", |layer| &layer.query),
            ("attention.key", |layer| &layer.key),
            ("attention.value", |layer| &layer.value),
            ("attention.output", |layer| &layer.attention_output),
            ("ffn.gate", |layer| &layer.gate),
            ("ffn.up", |layer| &layer.up),
            ("ffn.down", |layer| &layer.down),
        ];

        let mut evaluations = Vec::with_capacity(families.len());
        for (family_name, select) in families {
            let matrices = self
                .layers
                .iter()
                .map(|layer| {
                    let tensor = select(layer);
                    DenseMatrix::new(tensor.rows(), tensor.cols(), tensor.data())
                })
                .collect::<Result<Vec<_>, _>>()?;
            let pack = compress_shared_rows(&matrices, config)?;
            evaluations.push(evaluate_shared_row_pack(
                family_name,
                &matrices,
                &pack,
                INT4_GROUP_SIZE,
            )?);
        }
        Ok(evaluations)
    }

    /// Build reusable cross-layer shared-row packs for experimental inference.
    /// Compression time and memory are offline preprocessing costs and must be
    /// benchmarked separately from token generation.
    pub fn shared_row_basis_runtime(
        &self,
        config: RowBasisConfig,
    ) -> Result<SharedRowBasisRuntime<'_>, ModelError> {
        let families: [LayerMatrixFamily; 7] = [
            ("attention.query", |layer| &layer.query),
            ("attention.key", |layer| &layer.key),
            ("attention.value", |layer| &layer.value),
            ("attention.output", |layer| &layer.attention_output),
            ("ffn.gate", |layer| &layer.gate),
            ("ffn.up", |layer| &layer.up),
            ("ffn.down", |layer| &layer.down),
        ];
        let mut packs = Vec::with_capacity(families.len());
        for (_family_name, select) in families {
            let matrices = self
                .layers
                .iter()
                .map(|layer| {
                    let tensor = select(layer);
                    DenseMatrix::new(tensor.rows(), tensor.cols(), tensor.data())
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(|error| ModelError::InvalidConfig(error.to_string()))?;
            let first_matrix = matrices.first().ok_or_else(|| {
                ModelError::InvalidConfig(
                    "cannot compress an empty Transformer layer family".into(),
                )
            })?;
            let family_config = RowBasisConfig {
                residuals_per_row: config.residuals_per_row.min(first_matrix.cols()),
                ..config
            };
            packs.push(
                compress_shared_rows(&matrices, family_config)
                    .map_err(|error| ModelError::InvalidConfig(error.to_string()))?,
            );
        }
        let [query, key, value, attention_output, gate, up, down]: [SharedRowBasisPack; 7] =
            packs.try_into().map_err(|_| {
                ModelError::InvalidConfig("shared-row projection family count is incomplete".into())
            })?;
        Ok(SharedRowBasisRuntime {
            model: self,
            query,
            key,
            value,
            attention_output,
            gate,
            up,
            down,
        })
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

    /// Legacy per-channel INT8 inference snapshot retained for compatibility.
    pub fn quantized_inference(&self) -> Result<QuantizedNativeTransformer, ModelError> {
        Ok(QuantizedNativeTransformer {
            config: self.config.clone(),
            weights: InferenceWeights::from_model_q8(self)?,
            kv_cache_precision: KvCachePrecision::Int8,
        })
    }

    /// Compact mixed-precision snapshot: INT8 attention/embeddings and
    /// group-wise packed INT4 feed-forward projections.
    pub fn compact_inference(&self) -> Result<QuantizedNativeTransformer, ModelError> {
        Ok(QuantizedNativeTransformer {
            config: self.config.clone(),
            weights: InferenceWeights::from_model_compact(self)?,
            kv_cache_precision: KvCachePrecision::Int4,
        })
    }

    /// Convenience API. Long-lived runtimes should retain a quantized model
    /// rather than requantizing the training model on every generation call.
    pub fn generate(
        &self,
        prompt_ids: &[u32],
        generation: &GenerationConfig,
    ) -> Result<Vec<u32>, ModelError> {
        self.quantized_inference()?.generate(prompt_ids, generation)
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

impl SharedRowBasisRuntime<'_> {
    /// Logical storage profile for the seven projection families only.
    /// Vec/allocator and temporary compression buffers are excluded.
    pub fn storage_stats(&self) -> Result<SharedRowBasisStorageStats, RowBasisError> {
        let packs = [
            &self.query,
            &self.key,
            &self.value,
            &self.attention_output,
            &self.gate,
            &self.up,
            &self.down,
        ];
        let fp32_projection_bytes = packs.iter().map(|pack| pack.dense_source_bytes()).sum();
        let groupwise_int4_projection_bytes = packs.iter().try_fold(0usize, |total, pack| {
            total
                .checked_add(pack.groupwise_int4_storage_bytes(INT4_GROUP_SIZE)?)
                .ok_or(RowBasisError::DimensionOverflow)
        })?;
        let shared_row_basis_projection_bytes =
            packs.iter().map(|pack| pack.storage_bytes()).sum::<usize>();
        Ok(SharedRowBasisStorageStats {
            fp32_projection_bytes,
            groupwise_int4_projection_bytes,
            shared_row_basis_projection_bytes,
            shared_ratio_to_fp32: shared_row_basis_projection_bytes as f64
                / fp32_projection_bytes.max(1) as f64,
            shared_ratio_to_groupwise_int4: shared_row_basis_projection_bytes as f64
                / groupwise_int4_projection_bytes.max(1) as f64,
        })
    }

    fn project_tensor(
        &self,
        input: &Tensor,
        pack: &SharedRowBasisPack,
        layer_index: usize,
        error_budget_l2: f64,
        stats: &mut SharedRowBasisProjectionStats,
    ) -> Result<Tensor, ModelError> {
        let input_width = input.cols();
        let encoded_width = pack
            .input_width(layer_index)
            .map_err(|error| ModelError::InvalidConfig(error.to_string()))?;
        if input_width != encoded_width {
            return Err(ModelError::InvalidInput(
                "shared-row projection input width does not match encoded matrix".into(),
            ));
        }
        let output_width = pack.output_width();
        let source = input.data();
        let mut output = Vec::with_capacity(input.rows().saturating_mul(output_width));
        for row in 0..input.rows() {
            let start = row * input_width;
            let end = start + input_width;
            let projection: AdaptiveProjection = pack
                .project_with_residual_budget(layer_index, &source[start..end], error_budget_l2)
                .map_err(|error| ModelError::InvalidInput(error.to_string()))?;
            output.extend(projection.output);
            let dense_macs = input_width
                .checked_mul(output_width)
                .ok_or_else(|| ModelError::InvalidInput("projection MAC count overflow".into()))?;
            let shared_macs = pack
                .prototype_count()
                .checked_mul(output_width)
                .and_then(|value| value.checked_add(input_width))
                .and_then(|value| value.checked_add(projection.residual_macs_applied))
                .ok_or_else(|| {
                    ModelError::InvalidInput("shared projection MAC count overflow".into())
                })?;
            stats.projection_calls += 1;
            stats.residual_rows_applied += projection.residual_rows_applied;
            stats.residual_macs_applied += projection.residual_macs_applied;
            stats.total_residual_macs += projection.total_residual_macs;
            stats.priority_rows_scanned += projection.priority_rows_ranked;
            stats.estimated_dense_projection_macs = stats
                .estimated_dense_projection_macs
                .saturating_add(dense_macs);
            stats.estimated_shared_projection_macs = stats
                .estimated_shared_projection_macs
                .saturating_add(shared_macs);
            stats.sum_of_local_skipped_l2_bounds += projection.skipped_residual_l2_upper_bound;
        }
        Tensor::leaf(output, input.rows(), output_width).map_err(ModelError::Tensor)
    }

    /// Run an experimental forward pass using shared-row projections.
    /// The absolute L2 residual budget is applied independently to each token
    /// and projection matrix. Summed local bounds do not bound final-logit error
    /// because later attention and nonlinear layers can amplify perturbations.
    pub fn forward_logits(
        &self,
        input_ids: &[u32],
        error_budget_l2: f64,
    ) -> Result<(Vec<f32>, SharedRowBasisProjectionStats), ModelError> {
        if !error_budget_l2.is_finite() || error_budget_l2 < 0.0 {
            return Err(ModelError::InvalidInput(
                "shared-row residual budget must be finite and non-negative".into(),
            ));
        }
        let config = &self.model.config;
        if input_ids.is_empty()
            || input_ids.len() > config.max_seq_len
            || input_ids.iter().any(|id| *id as usize >= config.vocab_size)
        {
            return Err(ModelError::InvalidInput(
                "input token sequence is empty, too long or outside vocabulary".into(),
            ));
        }
        let ids: Vec<usize> = input_ids.iter().map(|id| *id as usize).collect();
        let head_dim = config.hidden_size / config.num_heads;
        let mut hidden = Tensor::embedding(&ids, &self.model.token_embedding)?;
        let mut stats = SharedRowBasisProjectionStats::default();

        for (layer_index, layer) in self.model.layers.iter().enumerate() {
            let normalized = hidden.rms_norm(&layer.attention_norm, config.rms_norm_epsilon)?;
            let query = self.project_tensor(
                &normalized,
                &self.query,
                layer_index,
                error_budget_l2,
                &mut stats,
            )?;
            let key = self.project_tensor(
                &normalized,
                &self.key,
                layer_index,
                error_budget_l2,
                &mut stats,
            )?;
            let value = self.project_tensor(
                &normalized,
                &self.value,
                layer_index,
                error_budget_l2,
                &mut stats,
            )?;
            let mut attended: Option<Tensor> = None;
            for head in 0..config.num_heads {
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
            let attended = attended
                .ok_or_else(|| ModelError::InvalidConfig("model has no attention heads".into()))?;
            let attention_output = self.project_tensor(
                &attended,
                &self.attention_output,
                layer_index,
                error_budget_l2,
                &mut stats,
            )?;
            hidden = hidden.add(&attention_output)?;

            let normalized = hidden.rms_norm(&layer.mlp_norm, config.rms_norm_epsilon)?;
            let gate = self.project_tensor(
                &normalized,
                &self.gate,
                layer_index,
                error_budget_l2,
                &mut stats,
            )?;
            let up = self.project_tensor(
                &normalized,
                &self.up,
                layer_index,
                error_budget_l2,
                &mut stats,
            )?;
            let feed_forward_input = gate.silu()?.mul(&up)?;
            let feed_forward = self.project_tensor(
                &feed_forward_input,
                &self.down,
                layer_index,
                error_budget_l2,
                &mut stats,
            )?;
            hidden = hidden.add(&feed_forward)?;
        }
        let normalized = hidden.rms_norm(&self.model.final_norm, config.rms_norm_epsilon)?;
        let logits = normalized.matmul(&self.model.token_embedding.transpose()?)?;
        Ok((logits.data(), stats))
    }
}
/// Per-token K/V vector. INT4 uses symmetric signed nibbles with one FP32
/// scale per vector; two values share one byte. The final high nibble is zero
/// for odd hidden dimensions.
enum QuantizedVector {
    Int8 {
        values: Vec<i8>,
        scale: f32,
    },
    Int4 {
        packed: Vec<u8>,
        len: usize,
        scale: f32,
    },
}

impl QuantizedVector {
    fn from_slice(input: &[f32], precision: KvCachePrecision) -> Result<Self, ModelError> {
        if input.is_empty() || input.iter().any(|value| !value.is_finite()) {
            return Err(ModelError::InvalidInput(
                "K/V cache vector is empty or contains non-finite values".into(),
            ));
        }
        match precision {
            KvCachePrecision::Int8 => {
                let (values, scale) = quantize_activation(input)?;
                Ok(Self::Int8 { values, scale })
            }
            KvCachePrecision::Int4 => {
                let maximum = input.iter().map(|value| value.abs()).fold(0.0f32, f32::max);
                let scale = if maximum == 0.0 {
                    1.0
                } else {
                    (maximum / 7.0).max(f32::MIN_POSITIVE)
                };
                let quantized: Vec<i8> = input
                    .iter()
                    .map(|value| (value / scale).round().clamp(-7.0, 7.0) as i8)
                    .collect();
                let mut packed = vec![0u8; quantized.len().div_ceil(2)];
                for (index, value) in quantized.iter().copied().enumerate() {
                    let nibble = (value as u8) & 0x0f;
                    if index % 2 == 0 {
                        packed[index / 2] = nibble;
                    } else {
                        packed[index / 2] |= nibble << 4;
                    }
                }
                Ok(Self::Int4 {
                    packed,
                    len: input.len(),
                    scale,
                })
            }
        }
    }

    fn dequantized_value(&self, index: usize) -> f32 {
        match self {
            Self::Int8 { values, scale } => values[index] as f32 * scale,
            Self::Int4 { packed, len, scale } => {
                debug_assert!(index < *len);
                let byte = packed[index / 2];
                let nibble = if index % 2 == 0 {
                    byte & 0x0f
                } else {
                    byte >> 4
                };
                let value = if nibble & 0x08 != 0 {
                    (nibble as i8) - 16
                } else {
                    nibble as i8
                };
                value as f32 * scale
            }
        }
    }

    #[cfg(test)]
    fn logical_storage_bytes(&self) -> usize {
        match self {
            Self::Int8 { values, .. } => values.len() + std::mem::size_of::<f32>(),
            Self::Int4 { packed, .. } => packed.len() + std::mem::size_of::<f32>(),
        }
    }
}

struct LayerKvCache {
    keys: VecDeque<QuantizedVector>,
    values: VecDeque<QuantizedVector>,
    precision: KvCachePrecision,
}

/// Symmetric per-output-channel INT8 weights. Each output column has its
/// own scale; zero-point is fixed at zero to keep the decode kernel simple.
pub(crate) struct QuantizedMatrix {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) values: Vec<i8>,
    pub(crate) scales: Vec<f32>,
}

impl QuantizedMatrix {
    fn from_tensor(tensor: &Tensor) -> Result<Self, ModelError> {
        let (rows, cols) = (tensor.rows(), tensor.cols());
        let source = tensor.data();
        if rows == 0 || cols == 0 || source.len() != rows.saturating_mul(cols) {
            return Err(ModelError::InvalidConfig(
                "cannot quantize an invalid matrix shape".into(),
            ));
        }
        if source.iter().any(|value| !value.is_finite()) {
            return Err(ModelError::Tensor(
                "cannot quantize non-finite model weights".into(),
            ));
        }

        let mut values = vec![0i8; source.len()];
        let mut scales = vec![1.0f32; cols];
        for column in 0..cols {
            let maximum = (0..rows)
                .map(|row| source[row * cols + column].abs())
                .fold(0.0f32, f32::max);
            let scale = if maximum == 0.0 { 1.0 } else { maximum / 127.0 };
            scales[column] = scale;
            for row in 0..rows {
                let index = row * cols + column;
                values[index] = (source[index] / scale).round().clamp(-127.0, 127.0) as i8;
            }
        }
        Ok(Self {
            rows,
            cols,
            values,
            scales,
        })
    }

    fn storage_bytes(&self) -> usize {
        self.values.len() + self.scales.len() * std::mem::size_of::<f32>()
    }
}

pub(crate) const INT4_GROUP_SIZE: usize = 32;

/// Signed symmetric INT4 weights packed two values per byte. Each input-row
/// group and output column has an independent scale, limiting outlier impact.
pub(crate) struct GroupedInt4Matrix {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) group_size: usize,
    pub(crate) packed: Vec<u8>,
    pub(crate) scales: Vec<f32>,
}

impl GroupedInt4Matrix {
    fn from_tensor(tensor: &Tensor, group_size: usize) -> Result<Self, ModelError> {
        let (rows, cols) = (tensor.rows(), tensor.cols());
        let source = tensor.data();
        if rows == 0 || cols == 0 || group_size == 0 || source.len() != rows.saturating_mul(cols) {
            return Err(ModelError::InvalidConfig(
                "cannot INT4-quantize an invalid matrix shape".into(),
            ));
        }
        if source.iter().any(|value| !value.is_finite()) {
            return Err(ModelError::Tensor(
                "cannot INT4-quantize non-finite model weights".into(),
            ));
        }

        let groups = rows.div_ceil(group_size);
        let scale_count = groups
            .checked_mul(cols)
            .ok_or_else(|| ModelError::InvalidConfig("INT4 scale count overflow".into()))?;
        let mut scales = vec![1.0f32; scale_count];
        let mut quantized = vec![0i8; source.len()];
        for group in 0..groups {
            let row_start = group * group_size;
            let row_end = (row_start + group_size).min(rows);
            for column in 0..cols {
                let maximum = (row_start..row_end)
                    .map(|row| source[row * cols + column].abs())
                    .fold(0.0f32, f32::max);
                let scale = if maximum == 0.0 {
                    1.0
                } else {
                    (maximum / 7.0).max(f32::MIN_POSITIVE)
                };
                scales[group * cols + column] = scale;
                for row in row_start..row_end {
                    let index = row * cols + column;
                    quantized[index] = (source[index] / scale).round().clamp(-7.0, 7.0) as i8;
                }
            }
        }

        let mut packed = vec![0u8; quantized.len().div_ceil(2)];
        for (index, value) in quantized.into_iter().enumerate() {
            let nibble = (value as u8) & 0x0f;
            if index % 2 == 0 {
                packed[index / 2] = nibble;
            } else {
                packed[index / 2] |= nibble << 4;
            }
        }
        Ok(Self {
            rows,
            cols,
            group_size,
            packed,
            scales,
        })
    }

    fn quantized_value(&self, index: usize) -> i8 {
        let byte = self.packed[index / 2];
        let nibble = if index % 2 == 0 {
            byte & 0x0f
        } else {
            byte >> 4
        };
        if nibble & 0x08 != 0 {
            (nibble as i8) - 16
        } else {
            nibble as i8
        }
    }

    fn storage_bytes(&self) -> usize {
        self.packed.len() + self.scales.len() * std::mem::size_of::<f32>()
    }
}

/// Feed-forward projections support legacy INT8 and compact group-wise INT4.
pub(crate) enum FeedForwardMatrix {
    Int8(QuantizedMatrix),
    Int4(GroupedInt4Matrix),
}

impl FeedForwardMatrix {
    fn int8(tensor: &Tensor) -> Result<Self, ModelError> {
        Ok(Self::Int8(QuantizedMatrix::from_tensor(tensor)?))
    }

    fn int4(tensor: &Tensor) -> Result<Self, ModelError> {
        Ok(Self::Int4(GroupedInt4Matrix::from_tensor(
            tensor,
            INT4_GROUP_SIZE,
        )?))
    }

    fn storage_bytes(&self) -> usize {
        match self {
            Self::Int8(matrix) => matrix.storage_bytes(),
            Self::Int4(matrix) => matrix.storage_bytes(),
        }
    }

    fn is_int4(&self) -> bool {
        matches!(self, Self::Int4(_))
    }
}

/// Token embeddings share the output projection matrix. Row-wise scales make
/// each vocabulary vector independently quantizable and its output logit
/// recoverable with the same scale.
pub(crate) struct QuantizedEmbedding {
    pub(crate) vocab_size: usize,
    pub(crate) hidden_size: usize,
    pub(crate) values: Vec<i8>,
    pub(crate) row_scales: Vec<f32>,
}

impl QuantizedEmbedding {
    fn from_tensor(tensor: &Tensor) -> Result<Self, ModelError> {
        let (vocab_size, hidden_size) = (tensor.rows(), tensor.cols());
        let source = tensor.data();
        if vocab_size == 0
            || hidden_size == 0
            || source.len() != vocab_size.saturating_mul(hidden_size)
            || source.iter().any(|value| !value.is_finite())
        {
            return Err(ModelError::InvalidConfig(
                "cannot quantize invalid token embeddings".into(),
            ));
        }

        let mut values = vec![0i8; source.len()];
        let mut row_scales = vec![1.0f32; vocab_size];
        for (row, scale_slot) in row_scales.iter_mut().enumerate() {
            let start = row * hidden_size;
            let end = start + hidden_size;
            let maximum = source[start..end]
                .iter()
                .map(|value| value.abs())
                .fold(0.0f32, f32::max);
            let scale = if maximum == 0.0 { 1.0 } else { maximum / 127.0 };
            *scale_slot = scale;
            for index in start..end {
                values[index] = (source[index] / scale).round().clamp(-127.0, 127.0) as i8;
            }
        }
        Ok(Self {
            vocab_size,
            hidden_size,
            values,
            row_scales,
        })
    }

    fn embedding(&self, token_id: u32) -> Result<Vec<f32>, ModelError> {
        let row = token_id as usize;
        if row >= self.vocab_size {
            return Err(ModelError::InvalidInput(
                "token id is outside quantized embedding vocabulary".into(),
            ));
        }
        let start = row * self.hidden_size;
        let scale = self.row_scales[row];
        Ok(self.values[start..start + self.hidden_size]
            .iter()
            .map(|value| *value as f32 * scale)
            .collect())
    }

    fn project_logits(&self, hidden: &[f32]) -> Result<Vec<f32>, ModelError> {
        if hidden.len() != self.hidden_size {
            return Err(ModelError::InvalidInput(
                "hidden state does not match quantized embedding width".into(),
            ));
        }
        let (quantized_hidden, activation_scale) = quantize_activation(hidden)?;
        let mut logits = vec![0.0; self.vocab_size];
        for (token, logit) in logits.iter_mut().enumerate() {
            let start = token * self.hidden_size;
            let mut accumulator = 0i64;
            for (dimension, hidden_value) in quantized_hidden.iter().copied().enumerate() {
                let product = (hidden_value as i64)
                    .checked_mul(self.values[start + dimension] as i64)
                    .ok_or_else(|| ModelError::Tensor("INT8 output projection overflow".into()))?;
                accumulator = accumulator
                    .checked_add(product)
                    .ok_or_else(|| ModelError::Tensor("INT8 output accumulator overflow".into()))?;
            }
            *logit = accumulator as f32 * activation_scale * self.row_scales[token];
        }
        if logits.iter().any(|value| !value.is_finite()) {
            return Err(ModelError::Tensor(
                "quantized integer output projection produced non-finite logits".into(),
            ));
        }
        Ok(logits)
    }

    fn storage_bytes(&self) -> usize {
        self.values.len() + self.row_scales.len() * std::mem::size_of::<f32>()
    }
}

pub(crate) struct InferenceLayerWeights {
    pub(crate) attention_norm: Vec<f32>,
    pub(crate) query: QuantizedMatrix,
    pub(crate) key: QuantizedMatrix,
    pub(crate) value: QuantizedMatrix,
    pub(crate) attention_output: QuantizedMatrix,
    pub(crate) mlp_norm: Vec<f32>,
    pub(crate) gate: FeedForwardMatrix,
    pub(crate) up: FeedForwardMatrix,
    pub(crate) down: FeedForwardMatrix,
}

pub(crate) struct InferenceWeights {
    pub(crate) token_embedding: QuantizedEmbedding,
    pub(crate) layers: Vec<InferenceLayerWeights>,
    pub(crate) final_norm: Vec<f32>,
}

impl InferenceWeights {
    fn from_model_q8(model: &NativeTransformer) -> Result<Self, ModelError> {
        let layers = model
            .layers
            .iter()
            .map(|layer| {
                Ok(InferenceLayerWeights {
                    attention_norm: layer.attention_norm.data(),
                    query: QuantizedMatrix::from_tensor(&layer.query)?,
                    key: QuantizedMatrix::from_tensor(&layer.key)?,
                    value: QuantizedMatrix::from_tensor(&layer.value)?,
                    attention_output: QuantizedMatrix::from_tensor(&layer.attention_output)?,
                    mlp_norm: layer.mlp_norm.data(),
                    gate: FeedForwardMatrix::int8(&layer.gate)?,
                    up: FeedForwardMatrix::int8(&layer.up)?,
                    down: FeedForwardMatrix::int8(&layer.down)?,
                })
            })
            .collect::<Result<Vec<_>, ModelError>>()?;
        Ok(Self {
            token_embedding: QuantizedEmbedding::from_tensor(&model.token_embedding)?,
            layers,
            final_norm: model.final_norm.data(),
        })
    }

    fn from_model_compact(model: &NativeTransformer) -> Result<Self, ModelError> {
        let layers = model
            .layers
            .iter()
            .map(|layer| {
                Ok(InferenceLayerWeights {
                    attention_norm: layer.attention_norm.data(),
                    query: QuantizedMatrix::from_tensor(&layer.query)?,
                    key: QuantizedMatrix::from_tensor(&layer.key)?,
                    value: QuantizedMatrix::from_tensor(&layer.value)?,
                    attention_output: QuantizedMatrix::from_tensor(&layer.attention_output)?,
                    mlp_norm: layer.mlp_norm.data(),
                    gate: FeedForwardMatrix::int4(&layer.gate)?,
                    up: FeedForwardMatrix::int4(&layer.up)?,
                    down: FeedForwardMatrix::int4(&layer.down)?,
                })
            })
            .collect::<Result<Vec<_>, ModelError>>()?;
        Ok(Self {
            token_embedding: QuantizedEmbedding::from_tensor(&model.token_embedding)?,
            layers,
            final_norm: model.final_norm.data(),
        })
    }

    fn storage_bytes(&self) -> usize {
        let layer_bytes = self
            .layers
            .iter()
            .map(|layer| {
                layer.attention_norm.len() * std::mem::size_of::<f32>()
                    + layer.query.storage_bytes()
                    + layer.key.storage_bytes()
                    + layer.value.storage_bytes()
                    + layer.attention_output.storage_bytes()
                    + layer.mlp_norm.len() * std::mem::size_of::<f32>()
                    + layer.gate.storage_bytes()
                    + layer.up.storage_bytes()
                    + layer.down.storage_bytes()
            })
            .sum::<usize>();
        self.token_embedding.storage_bytes()
            + layer_bytes
            + self.final_norm.len() * std::mem::size_of::<f32>()
    }
}

fn empty_kv_caches(layer_count: usize, precision: KvCachePrecision) -> Vec<LayerKvCache> {
    (0..layer_count)
        .map(|_| LayerKvCache {
            keys: VecDeque::new(),
            values: VecDeque::new(),
            precision,
        })
        .collect()
}

fn quantize_activation(input: &[f32]) -> Result<(Vec<i8>, f32), ModelError> {
    if input.is_empty() || input.iter().any(|value| !value.is_finite()) {
        return Err(ModelError::InvalidInput(
            "activation vector is empty or contains non-finite values".into(),
        ));
    }
    let maximum = input.iter().map(|value| value.abs()).fold(0.0f32, f32::max);
    let scale = if maximum == 0.0 {
        1.0
    } else {
        (maximum / 127.0).max(f32::MIN_POSITIVE)
    };
    let quantized = input
        .iter()
        .map(|value| (value / scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    Ok((quantized, scale))
}

/// Portable scalar INT8 x INT8 dot reference with checked INT64 accumulation.
/// ARM NEON / architecture-specific kernels must match this implementation.
fn linear(input: &[f32], weights: &QuantizedMatrix) -> Result<Vec<f32>, ModelError> {
    if input.len() != weights.rows
        || weights.values.len() != weights.rows.saturating_mul(weights.cols)
        || weights.scales.len() != weights.cols
    {
        return Err(ModelError::InvalidInput(
            "quantized linear input or weight shape mismatch".into(),
        ));
    }
    let (quantized_input, activation_scale) = quantize_activation(input)?;
    let accumulators = linear_accumulators(&quantized_input, weights)?;
    let output: Vec<f32> = accumulators
        .iter()
        .zip(weights.scales.iter())
        .map(|(accumulator, scale)| *accumulator as f32 * activation_scale * scale)
        .collect();
    if output.iter().any(|value| !value.is_finite()) {
        return Err(ModelError::Tensor(
            "quantized integer projection produced non-finite values".into(),
        ));
    }
    Ok(output)
}

/// Dispatch to an ARM64 NEON kernel when available, retaining the scalar
/// implementation as the portable correctness reference.
fn linear_accumulators(input: &[i8], weights: &QuantizedMatrix) -> Result<Vec<i64>, ModelError> {
    #[cfg(target_arch = "aarch64")]
    {
        if weights.cols >= 16 && weights.rows <= 131_071 {
            // SAFETY: Advanced SIMD/NEON is mandatory in the AArch64 execution
            // environment. ModelConfig bounds the largest projection row count
            // to 32768, keeping each signed 32-bit lane accumulator in range.
            return Ok(unsafe { linear_accumulators_neon(input, weights) });
        }
    }
    linear_accumulators_scalar(input, weights)
}

fn linear_accumulators_scalar(
    input: &[i8],
    weights: &QuantizedMatrix,
) -> Result<Vec<i64>, ModelError> {
    let mut accumulators = vec![0i64; weights.cols];
    for (input_index, input_value) in input.iter().copied().enumerate() {
        let row_start = input_index * weights.cols;
        for (output_index, accumulator) in accumulators.iter_mut().enumerate() {
            let product = (input_value as i64)
                .checked_mul(weights.values[row_start + output_index] as i64)
                .ok_or_else(|| ModelError::Tensor("INT8 dot product overflow".into()))?;
            *accumulator = accumulator
                .checked_add(product)
                .ok_or_else(|| ModelError::Tensor("INT8 dot accumulator overflow".into()))?;
        }
    }
    Ok(accumulators)
}

#[cfg(target_arch = "aarch64")]
unsafe fn linear_accumulators_neon(input: &[i8], weights: &QuantizedMatrix) -> Vec<i64> {
    use std::arch::aarch64::{
        vaddq_s32, vdup_n_s8, vdupq_n_s32, vget_high_s16, vget_low_s16, vld1_s8, vmovl_s16,
        vmull_s8, vst1q_s32,
    };

    let mut output = vec![0i64; weights.cols];
    let vector_columns = weights.cols / 16 * 16;
    for block_start in (0..vector_columns).step_by(16) {
        let mut accumulators_0 = vdupq_n_s32(0);
        let mut accumulators_1 = vdupq_n_s32(0);
        let mut accumulators_2 = vdupq_n_s32(0);
        let mut accumulators_3 = vdupq_n_s32(0);

        for (row, input_value) in input.iter().copied().enumerate() {
            let activation = vdup_n_s8(input_value);
            let row_start = weights
                .values
                .as_ptr()
                .add(row * weights.cols + block_start);
            let first = vmull_s8(activation, vld1_s8(row_start));
            let second = vmull_s8(activation, vld1_s8(row_start.add(8)));

            accumulators_0 = vaddq_s32(accumulators_0, vmovl_s16(vget_low_s16(first)));
            accumulators_1 = vaddq_s32(accumulators_1, vmovl_s16(vget_high_s16(first)));
            accumulators_2 = vaddq_s32(accumulators_2, vmovl_s16(vget_low_s16(second)));
            accumulators_3 = vaddq_s32(accumulators_3, vmovl_s16(vget_high_s16(second)));
        }

        let mut lanes_0 = [0i32; 4];
        let mut lanes_1 = [0i32; 4];
        let mut lanes_2 = [0i32; 4];
        let mut lanes_3 = [0i32; 4];
        vst1q_s32(lanes_0.as_mut_ptr(), accumulators_0);
        vst1q_s32(lanes_1.as_mut_ptr(), accumulators_1);
        vst1q_s32(lanes_2.as_mut_ptr(), accumulators_2);
        vst1q_s32(lanes_3.as_mut_ptr(), accumulators_3);

        output[block_start] = lanes_0[0] as i64;
        output[block_start + 1] = lanes_0[1] as i64;
        output[block_start + 2] = lanes_0[2] as i64;
        output[block_start + 3] = lanes_0[3] as i64;
        output[block_start + 4] = lanes_1[0] as i64;
        output[block_start + 5] = lanes_1[1] as i64;
        output[block_start + 6] = lanes_1[2] as i64;
        output[block_start + 7] = lanes_1[3] as i64;
        output[block_start + 8] = lanes_2[0] as i64;
        output[block_start + 9] = lanes_2[1] as i64;
        output[block_start + 10] = lanes_2[2] as i64;
        output[block_start + 11] = lanes_2[3] as i64;
        output[block_start + 12] = lanes_3[0] as i64;
        output[block_start + 13] = lanes_3[1] as i64;
        output[block_start + 14] = lanes_3[2] as i64;
        output[block_start + 15] = lanes_3[3] as i64;
    }

    // Keep arbitrary output widths correct; only the aligned prefix is vectorized.
    for output_index in vector_columns..weights.cols {
        let mut accumulator = 0i64;
        for (row, input_value) in input.iter().copied().enumerate() {
            accumulator +=
                input_value as i64 * weights.values[row * weights.cols + output_index] as i64;
        }
        output[output_index] = accumulator;
    }
    output
}

fn linear_grouped_int4(input: &[f32], weights: &GroupedInt4Matrix) -> Result<Vec<f32>, ModelError> {
    let expected_groups = weights.rows.div_ceil(weights.group_size.max(1));
    if input.len() != weights.rows
        || weights.group_size == 0
        || weights.packed.len() != weights.rows.saturating_mul(weights.cols).div_ceil(2)
        || weights.scales.len() != expected_groups.saturating_mul(weights.cols)
    {
        return Err(ModelError::InvalidInput(
            "group-wise INT4 linear input or weight shape mismatch".into(),
        ));
    }
    if weights
        .scales
        .iter()
        .any(|scale| !scale.is_finite() || *scale <= 0.0)
    {
        return Err(ModelError::Tensor(
            "group-wise INT4 weight scales are invalid".into(),
        ));
    }
    let (quantized_input, activation_scale) = quantize_activation(input)?;
    let mut output = vec![0.0f32; weights.cols];
    for column in 0..weights.cols {
        let mut projected = 0.0f32;
        for group in 0..expected_groups {
            let row_start = group * weights.group_size;
            let row_end = (row_start + weights.group_size).min(weights.rows);
            let mut accumulator = 0i64;
            for (row, activation) in quantized_input
                .iter()
                .copied()
                .enumerate()
                .take(row_end)
                .skip(row_start)
            {
                let index = row * weights.cols + column;
                let product = (activation as i64)
                    .checked_mul(weights.quantized_value(index) as i64)
                    .ok_or_else(|| ModelError::Tensor("INT4 dot product overflow".into()))?;
                accumulator = accumulator
                    .checked_add(product)
                    .ok_or_else(|| ModelError::Tensor("INT4 dot accumulator overflow".into()))?;
            }
            projected += accumulator as f32
                * activation_scale
                * weights.scales[group * weights.cols + column];
        }
        output[column] = projected;
    }
    if output.iter().any(|value| !value.is_finite()) {
        return Err(ModelError::Tensor(
            "group-wise INT4 projection produced non-finite values".into(),
        ));
    }
    Ok(output)
}

fn linear_feed_forward(input: &[f32], weights: &FeedForwardMatrix) -> Result<Vec<f32>, ModelError> {
    match weights {
        FeedForwardMatrix::Int8(matrix) => linear(input, matrix),
        FeedForwardMatrix::Int4(matrix) => linear_grouped_int4(input, matrix),
    }
}

fn rms_norm_vector(input: &[f32], weight: &[f32], epsilon: f32) -> Vec<f32> {
    let mean_square = input.iter().map(|value| value * value).sum::<f32>() / input.len() as f32;
    let inverse_rms = 1.0 / (mean_square + epsilon).sqrt();
    input
        .iter()
        .zip(weight.iter())
        .map(|(value, scale)| value * inverse_rms * scale)
        .collect()
}

fn apply_rope(values: &mut [f32], position: usize, num_heads: usize) {
    let head_dim = values.len() / num_heads;
    let half = head_dim / 2;
    for head in 0..num_heads {
        let base = head * head_dim;
        for pair in 0..half {
            let frequency = 1.0 / 10000.0f32.powf((2 * pair) as f32 / head_dim as f32);
            let angle = position as f32 * frequency;
            let (sin, cos) = angle.sin_cos();
            let even_index = base + pair * 2;
            let odd_index = even_index + 1;
            let even = values[even_index];
            let odd = values[odd_index];
            values[even_index] = even * cos - odd * sin;
            values[odd_index] = even * sin + odd * cos;
        }
    }
}

fn incremental_forward(
    config: &ModelConfig,
    weights: &InferenceWeights,
    caches: &mut [LayerKvCache],
    token_id: u32,
    position: usize,
    max_context: usize,
) -> Result<Vec<f32>, ModelError> {
    let vocab_size = config.vocab_size;
    let hidden_size = config.hidden_size;
    if token_id as usize >= vocab_size
        || caches.len() != weights.layers.len()
        || max_context == 0
        || weights.token_embedding.vocab_size != vocab_size
        || weights.token_embedding.hidden_size != hidden_size
    {
        return Err(ModelError::InvalidInput(
            "incremental inference input or cache layout is invalid".into(),
        ));
    }

    let mut hidden = weights.token_embedding.embedding(token_id)?;
    let head_dim = hidden_size / config.num_heads;

    for (layer_weights, cache) in weights.layers.iter().zip(caches.iter_mut()) {
        let normalized = rms_norm_vector(
            &hidden,
            &layer_weights.attention_norm,
            config.rms_norm_epsilon,
        );
        let mut query = linear(&normalized, &layer_weights.query)?;
        let mut key = linear(&normalized, &layer_weights.key)?;
        let value = linear(&normalized, &layer_weights.value)?;
        apply_rope(&mut query, position, config.num_heads);
        apply_rope(&mut key, position, config.num_heads);

        cache
            .keys
            .push_back(QuantizedVector::from_slice(&key, cache.precision)?);
        cache
            .values
            .push_back(QuantizedVector::from_slice(&value, cache.precision)?);
        if cache.keys.len() > max_context {
            cache.keys.pop_front();
            cache.values.pop_front();
        }
        if cache.keys.is_empty() || cache.keys.len() != cache.values.len() {
            return Err(ModelError::Tensor(
                "incremental attention cache became inconsistent".into(),
            ));
        }

        let mut attended = vec![0.0; hidden_size];
        let scale = 1.0 / (head_dim as f32).sqrt();
        for head in 0..config.num_heads {
            let start = head * head_dim;
            let end = start + head_dim;
            let mut scores = Vec::with_capacity(cache.keys.len());
            for cached_key in &cache.keys {
                let mut score = 0.0;
                for (dimension, query_component) in query.iter().enumerate().take(end).skip(start) {
                    score += query_component * cached_key.dequantized_value(dimension);
                }
                scores.push(score * scale);
            }
            let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut probabilities: Vec<f32> =
                scores.iter().map(|score| (score - maximum).exp()).collect();
            let denominator = probabilities.iter().sum::<f32>();
            if !denominator.is_finite() || denominator <= 0.0 {
                return Err(ModelError::Tensor(
                    "incremental attention normalization failed".into(),
                ));
            }
            for probability in &mut probabilities {
                *probability /= denominator;
            }
            for (probability, cached_value) in probabilities.iter().zip(cache.values.iter()) {
                for (dimension, attended_component) in
                    attended.iter_mut().enumerate().take(end).skip(start)
                {
                    *attended_component += probability * cached_value.dequantized_value(dimension);
                }
            }
        }

        let attention_output = linear(&attended, &layer_weights.attention_output)?;
        for (value, residual) in hidden.iter_mut().zip(attention_output.iter()) {
            *value += residual;
        }

        let normalized = rms_norm_vector(&hidden, &layer_weights.mlp_norm, config.rms_norm_epsilon);
        let mut gated = linear_feed_forward(&normalized, &layer_weights.gate)?;
        for value in &mut gated {
            *value *= 1.0 / (1.0 + (-*value).exp());
        }
        let up = linear_feed_forward(&normalized, &layer_weights.up)?;
        for (gate, up_value) in gated.iter_mut().zip(up.iter()) {
            *gate *= up_value;
        }
        let feed_forward = linear_feed_forward(&gated, &layer_weights.down)?;
        for (value, residual) in hidden.iter_mut().zip(feed_forward.iter()) {
            *value += residual;
        }
    }

    let normalized = rms_norm_vector(&hidden, &weights.final_norm, config.rms_norm_epsilon);
    let logits = weights.token_embedding.project_logits(&normalized)?;
    if logits.iter().any(|value| !value.is_finite()) {
        return Err(ModelError::Tensor(
            "incremental inference produced non-finite logits".into(),
        ));
    }
    Ok(logits)
}

impl QuantizedNativeTransformer {
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Logical weight bytes, including quantization scales and FP32 normalization.
    /// Excludes allocator overhead, tokenizer data and temporary buffers.
    pub fn weight_storage_bytes(&self) -> usize {
        self.weights.storage_bytes()
    }

    /// Active weight and cache precision profile. AOIQ8V01 remains INT8 K/V;
    /// AOIMX001 uses packed INT4 K/V vectors.
    pub fn quantization_profile(&self) -> &'static str {
        let compact_ffn = self
            .weights
            .layers
            .iter()
            .all(|layer| layer.gate.is_int4() && layer.up.is_int4() && layer.down.is_int4());
        match (compact_ffn, self.kv_cache_precision) {
            (true, KvCachePrecision::Int4) => {
                "INT8 attention/embedding + group-wise INT4 FFN + INT4 KV"
            }
            (true, KvCachePrecision::Int8) => {
                "INT8 attention/embedding + group-wise INT4 FFN + INT8 KV"
            }
            (false, KvCachePrecision::Int4) => "INT8 attention/embedding/FFN + INT4 KV",
            (false, KvCachePrecision::Int8) => "INT8 attention/embedding/FFN + INT8 KV",
        }
    }

    /// Logical K/V cache bytes per token across every layer, including one
    /// FP32 scale per key and value vector. Allocator/VecDeque overhead is excluded.
    pub fn kv_cache_bytes_per_token(&self) -> usize {
        let payload = match self.kv_cache_precision {
            KvCachePrecision::Int8 => self.config.hidden_size,
            KvCachePrecision::Int4 => self.config.hidden_size.div_ceil(2),
        };
        self.config
            .num_layers
            .saturating_mul(2)
            .saturating_mul(payload.saturating_add(std::mem::size_of::<f32>()))
    }

    pub fn forward_logits(&self, input_ids: &[u32]) -> Result<Vec<f32>, ModelError> {
        if input_ids.is_empty()
            || input_ids.len() > self.config.max_seq_len
            || input_ids
                .iter()
                .any(|id| *id as usize >= self.config.vocab_size)
        {
            return Err(ModelError::InvalidInput(
                "quantized evaluation sequence is empty or outside context/vocabulary".into(),
            ));
        }
        let output_size = input_ids
            .len()
            .checked_mul(self.config.vocab_size)
            .ok_or_else(|| ModelError::InvalidInput("logit output size overflow".into()))?;
        let mut logits = Vec::with_capacity(output_size);
        let mut caches = empty_kv_caches(self.weights.layers.len(), self.kv_cache_precision);
        for (position, token_id) in input_ids.iter().copied().enumerate() {
            let row = incremental_forward(
                &self.config,
                &self.weights,
                &mut caches,
                token_id,
                position,
                self.config.max_seq_len,
            )?;
            logits.extend(row);
        }
        Ok(logits)
    }

    pub fn loss(&self, input_ids: &[u32], target_ids: &[u32]) -> Result<f32, ModelError> {
        if input_ids.is_empty()
            || input_ids.len() != target_ids.len()
            || input_ids
                .iter()
                .chain(target_ids.iter())
                .any(|id| *id as usize >= self.config.vocab_size)
        {
            return Err(ModelError::InvalidInput(
                "quantized loss inputs are empty, mismatched or outside vocabulary".into(),
            ));
        }
        if input_ids.len() > self.config.max_seq_len {
            return Err(ModelError::InvalidInput(
                "quantized loss sequence exceeds model context".into(),
            ));
        }
        let logits = self.forward_logits(input_ids)?;
        let vocab = self.config.vocab_size;
        let mut loss = 0.0f32;
        for (row, target) in logits.chunks_exact(vocab).zip(target_ids.iter()) {
            let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum = row
                .iter()
                .map(|value| (*value - maximum).exp())
                .sum::<f32>();
            let log_partition = maximum + sum.ln();
            loss += log_partition - row[*target as usize];
        }
        let mean = loss / input_ids.len() as f32;
        if !mean.is_finite() {
            return Err(ModelError::Tensor(
                "quantized evaluation loss is not finite".into(),
            ));
        }
        Ok(mean)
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
        let max_new = generation.max_new_tokens.min(self.config.max_seq_len);
        if max_new == 0 {
            return Ok(output);
        }

        let max_context = self.config.max_seq_len;
        let start = output.len().saturating_sub(max_context);
        let mut context = output[start..].to_vec();
        let mut caches = empty_kv_caches(self.weights.layers.len(), self.kv_cache_precision);
        let mut next_logits = Vec::new();

        // Prefill the cache one token at a time. The final row predicts token 1.
        for (position, token_id) in context.iter().copied().enumerate() {
            next_logits = incremental_forward(
                &self.config,
                &self.weights,
                &mut caches,
                token_id,
                position,
                max_context,
            )?;
        }

        let mut position = context.len();
        let mut rng = DeterministicRng(generation.seed.max(1));
        for _ in 0..max_new {
            let recent_start = output.len().saturating_sub(generation.repetition_window);
            let next = sample_next(&next_logits, &output[recent_start..], generation, &mut rng);
            if generation.stop_at_eos && next == EOS_ID {
                break;
            }

            output.push(next);
            if context.len() < max_context {
                context.push(next);
                next_logits = incremental_forward(
                    &self.config,
                    &self.weights,
                    &mut caches,
                    next,
                    position,
                    max_context,
                )?;
                position = position.saturating_add(1);
            } else {
                // Preserve the original sliding-window semantics: when the
                // context rolls, rebuild all layer states from the retained
                // window rather than keeping hidden states that saw evicted tokens.
                context.push(next);
                context.remove(0);
                caches = empty_kv_caches(self.weights.layers.len(), self.kv_cache_precision);
                for (new_position, token_id) in context.iter().copied().enumerate() {
                    next_logits = incremental_forward(
                        &self.config,
                        &self.weights,
                        &mut caches,
                        token_id,
                        new_position,
                        max_context,
                    )?;
                }
                position = context.len();
            }
        }
        Ok(output)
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

fn compare_ranked_candidates(
    left: &(usize, f32),
    right: &(usize, f32),
) -> std::cmp::Ordering {
    right
        .1
        .total_cmp(&left.1)
        .then_with(|| left.0.cmp(&right.0))
}

/// Return candidates in the exact order required by top-k/top-p sampling.
/// Partial selection avoids sorting the entire vocabulary when top-k is small.
fn rank_candidates(
    mut candidates: Vec<(usize, f32)>,
    top_k: usize,
) -> Vec<(usize, f32)> {
    if top_k > 0 && candidates.len() > top_k {
        // The first top_k entries after selection are the same highest
        // candidates a full sort would retain. The final small sort restores
        // deterministic descending score / ascending token-ID order.
        candidates.select_nth_unstable_by(top_k, compare_ranked_candidates);
        candidates.truncate(top_k);
    }
    candidates.sort_by(compare_ranked_candidates);
    candidates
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
    let candidates = rank_candidates(candidates, config.top_k);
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
    fn partial_top_k_selection_matches_full_sort_reference() {
        fn full_sort_reference(
            mut candidates: Vec<(usize, f32)>,
            top_k: usize,
        ) -> Vec<(usize, f32)> {
            candidates.sort_by(compare_ranked_candidates);
            if top_k > 0 {
                candidates.truncate(top_k);
            }
            candidates
        }

        for len in [1usize, 2, 39, 40, 41, 258, 4096] {
            let candidates: Vec<(usize, f32)> = (0..len)
                .map(|index| {
                    // Deliberately include ties and negative scores to prove
                    // that token-ID tie breaking matches the full-sort path.
                    let score = ((index * 17) % 23) as f32 - 11.0;
                    (index, score)
                })
                .collect();
            for top_k in [0usize, 1, 2, 7, 40, len.saturating_sub(1), len, len + 1] {
                assert_eq!(
                    rank_candidates(candidates.clone(), top_k),
                    full_sort_reference(candidates.clone(), top_k),
                    "len={len}, top_k={top_k}"
                );
            }
        }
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
    fn quantized_incremental_kv_cache_stays_close_to_fp32_logits() {
        let model = tiny_model();
        let weights = InferenceWeights::from_model_q8(&model).unwrap();
        let mut caches = empty_kv_caches(model.layers.len(), KvCachePrecision::Int8);
        let tokens = [1u32, 7, 23, 42, 99];
        for (position, token) in tokens.iter().copied().enumerate() {
            let cached_logits = incremental_forward(
                &model.config,
                &weights,
                &mut caches,
                token,
                position,
                model.config.max_seq_len,
            )
            .unwrap();
            let full_logits = model.forward_logits(&tokens[..=position]).unwrap();
            let expected = &full_logits
                [position * model.config.vocab_size..(position + 1) * model.config.vocab_size];
            assert_eq!(cached_logits.len(), expected.len());
            let maximum_error = cached_logits
                .iter()
                .zip(expected.iter())
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0f32, f32::max);
            assert!(
                maximum_error < 0.05,
                "quantized logits drift {maximum_error} at position {position}"
            );
        }
    }

    #[test]
    fn int8_inference_snapshot_uses_substantially_less_weight_storage() {
        let model = tiny_model();
        let quantized = InferenceWeights::from_model_q8(&model).unwrap();
        let original_bytes = model
            .parameter_tensors()
            .iter()
            .map(|(_, tensor)| tensor.data().len() * std::mem::size_of::<f32>())
            .sum::<usize>();
        assert!(quantized.storage_bytes() * 5 < original_bytes * 3);
    }

    #[test]
    fn groupwise_int4_packs_signed_nibbles_and_handles_odd_payloads() {
        let source: Vec<f32> = (0..15).map(|index| (index as f32 - 7.0) * 0.125).collect();
        let tensor = Tensor::leaf(source.clone(), 5, 3).unwrap();
        let quantized = GroupedInt4Matrix::from_tensor(&tensor, 4).unwrap();
        assert_eq!(quantized.packed.len(), 8);
        assert_eq!(quantized.scales.len(), 6);
        for index in 0..source.len() {
            let value = quantized.quantized_value(index);
            assert!((-7..=7).contains(&value));
        }
        assert_eq!(quantized.quantized_value(0), -7);
        assert!(quantized
            .scales
            .iter()
            .all(|scale| scale.is_finite() && *scale > 0.0));
    }

    #[test]
    fn grouped_int4_linear_matches_its_groupwise_scalar_reference() {
        let rows = 37;
        let cols = 9;
        let source: Vec<f32> = (0..rows * cols)
            .map(|index| ((index * 19 % 211) as f32 - 105.0) / 89.0)
            .collect();
        let matrix =
            GroupedInt4Matrix::from_tensor(&Tensor::leaf(source, rows, cols).unwrap(), 16).unwrap();
        let input: Vec<f32> = (0..rows)
            .map(|index| (index as f32 - 18.0) / 17.0)
            .collect();
        let actual = linear_grouped_int4(&input, &matrix).unwrap();
        let (quantized_input, activation_scale) = quantize_activation(&input).unwrap();
        let groups = rows.div_ceil(matrix.group_size);
        let mut expected = vec![0.0f32; cols];
        for column in 0..cols {
            for group in 0..groups {
                let start = group * matrix.group_size;
                let end = (start + matrix.group_size).min(rows);
                let mut accumulator = 0i64;
                for (row, activation) in quantized_input
                    .iter()
                    .copied()
                    .enumerate()
                    .take(end)
                    .skip(start)
                {
                    accumulator +=
                        activation as i64 * matrix.quantized_value(row * cols + column) as i64;
                }
                expected[column] +=
                    accumulator as f32 * activation_scale * matrix.scales[group * cols + column];
            }
        }
        assert_eq!(actual.len(), expected.len());
        for (left, right) in actual.iter().zip(expected.iter()) {
            assert!((left - right).abs() < 1.0e-5);
        }
    }

    #[test]
    fn compact_inference_uses_less_weight_storage_than_q8_and_fp32() {
        let model = tiny_model();
        let q8 = InferenceWeights::from_model_q8(&model).unwrap();
        let compact = InferenceWeights::from_model_compact(&model).unwrap();
        let fp32_bytes = model
            .parameter_tensors()
            .iter()
            .map(|(_, tensor)| tensor.data().len() * std::mem::size_of::<f32>())
            .sum::<usize>();
        assert!(compact.storage_bytes() < q8.storage_bytes());
        assert!(compact.storage_bytes() * 3 < fp32_bytes);
        assert!(compact
            .layers
            .iter()
            .all(|layer| layer.gate.is_int4() && layer.up.is_int4() && layer.down.is_int4()));
    }

    #[test]
    fn compact_incremental_inference_stays_numerically_bounded() {
        let model = tiny_model();
        let compact = model.compact_inference().unwrap();
        let mut caches = empty_kv_caches(model.layers.len(), compact.kv_cache_precision);
        let tokens = [1u32, 7, 23, 42, 99];
        for (position, token) in tokens.iter().copied().enumerate() {
            let compact_logits = incremental_forward(
                &model.config,
                &compact.weights,
                &mut caches,
                token,
                position,
                model.config.max_seq_len,
            )
            .unwrap();
            let fp32_logits = model.forward_logits(&tokens[..=position]).unwrap();
            let expected = &fp32_logits
                [position * model.config.vocab_size..(position + 1) * model.config.vocab_size];
            let maximum_error = compact_logits
                .iter()
                .zip(expected.iter())
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0f32, f32::max);
            assert!(
                maximum_error < 0.35,
                "compact INT4/INT8 logits drift {maximum_error} at position {position}"
            );
        }
        assert!(compact.quantization_profile().contains("INT4"));
    }

    #[test]
    fn compact_int4_kv_cache_uses_about_half_the_int8_payload() {
        let model = tiny_model();
        let compact = model.compact_inference().unwrap();
        let int4_expected = model.config.num_layers
            * 2
            * (model.config.hidden_size.div_ceil(2) + std::mem::size_of::<f32>());
        let int8_expected =
            model.config.num_layers * 2 * (model.config.hidden_size + std::mem::size_of::<f32>());
        assert_eq!(compact.kv_cache_bytes_per_token(), int4_expected);
        assert!(int4_expected < int8_expected);
        assert!(compact.quantization_profile().contains("INT4 KV"));
    }

    #[test]
    fn legacy_q8_keeps_int8_kv_cache_for_runtime_compatibility() {
        let model = tiny_model();
        let legacy = model.quantized_inference().unwrap();
        let expected =
            model.config.num_layers * 2 * (model.config.hidden_size + std::mem::size_of::<f32>());
        assert_eq!(legacy.kv_cache_bytes_per_token(), expected);
        assert!(legacy.quantization_profile().contains("INT8 KV"));
    }

    #[test]
    fn packed_int4_kv_vectors_handle_zero_odd_lengths_and_signed_values() {
        let source = [-2.0f32, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0];
        let vector = QuantizedVector::from_slice(&source, KvCachePrecision::Int4).unwrap();
        assert_eq!(vector.logical_storage_bytes(), source.len().div_ceil(2) + 4);
        for (index, expected) in source.iter().enumerate() {
            assert!((vector.dequantized_value(index) - expected).abs() <= 0.17);
        }
        let zeros = QuantizedVector::from_slice(&[0.0; 5], KvCachePrecision::Int4).unwrap();
        assert_eq!(
            (0..5)
                .map(|index| zeros.dequantized_value(index))
                .collect::<Vec<_>>(),
            vec![0.0; 5]
        );
        assert_eq!(zeros.logical_storage_bytes(), 7);
        assert!(QuantizedVector::from_slice(&[f32::NAN], KvCachePrecision::Int4).is_err());
    }

    #[test]
    fn int8_activation_quantization_handles_zero_and_rejects_non_finite_values() {
        let (zero, scale) = quantize_activation(&[0.0, 0.0, 0.0]).unwrap();
        assert_eq!(zero, vec![0, 0, 0]);
        assert_eq!(scale, 1.0);
        assert!(quantize_activation(&[f32::NAN]).is_err());
        assert!(quantize_activation(&[f32::INFINITY]).is_err());
        assert!(quantize_activation(&[]).is_err());
    }

    #[test]
    fn int8_quantization_handles_zero_matrices() {
        let zero = Tensor::leaf(vec![0.0; 12], 3, 4).unwrap();
        let quantized = QuantizedMatrix::from_tensor(&zero).unwrap();
        assert!(quantized.values.iter().all(|value| *value == 0));
        assert!(quantized.scales.iter().all(|scale| *scale == 1.0));
        assert_eq!(linear(&[1.0, -2.0, 3.0], &quantized).unwrap(), vec![0.0; 4]);
    }

    #[test]
    fn int8_linear_accumulators_match_scalar_reference_for_unaligned_widths() {
        let rows = 37;
        let cols = 29;
        let values: Vec<f32> = (0..rows * cols)
            .map(|index| ((index * 17 % 251) as f32 - 125.0) / 97.0)
            .collect();
        let matrix =
            QuantizedMatrix::from_tensor(&Tensor::leaf(values, rows, cols).unwrap()).unwrap();
        let input: Vec<f32> = (0..rows)
            .map(|index| (index as f32 - 18.0) / 13.0)
            .collect();
        let (quantized, scale) = quantize_activation(&input).unwrap();
        let actual = linear_accumulators(&quantized, &matrix).unwrap();
        let expected = linear_accumulators_scalar(&quantized, &matrix).unwrap();
        assert_eq!(actual, expected);
        let projected = linear(&input, &matrix).unwrap();
        for (output_index, (value, accumulator)) in
            projected.iter().zip(expected.iter()).enumerate()
        {
            let expected_value = *accumulator as f32 * scale * matrix.scales[output_index];
            assert!((*value - expected_value).abs() < 1.0e-6);
        }
    }

    #[test]
    fn shared_row_analysis_covers_all_projection_families_without_mutating_weights() {
        let model = tiny_model();
        let before = model.forward_logits(&[1, 2, 3]).unwrap();
        let report = model
            .analyze_shared_row_basis(RowBasisConfig {
                codebook_size: 2,
                iterations: 2,
                residuals_per_row: 1,
                seed: 23,
            })
            .unwrap();
        let after = model.forward_logits(&[1, 2, 3]).unwrap();
        assert_eq!(report.len(), 7);
        assert_eq!(
            report
                .iter()
                .map(|item| item.family.as_str())
                .collect::<Vec<_>>(),
            vec![
                "attention.query",
                "attention.key",
                "attention.value",
                "attention.output",
                "ffn.gate",
                "ffn.up",
                "ffn.down",
            ]
        );
        assert_eq!(before, after);
        assert!(report.iter().all(|item| {
            item.matrix_count == model.config.num_layers
                && item.shared_basis_bytes > 0
                && item.fp32_source_bytes > 0
                && item.maximum_absolute_reconstruction_error.is_finite()
                && item.rms_reconstruction_error.is_finite()
                && item.relative_frobenius_error.is_finite()
                && item.estimated_macs_ratio_to_dense.is_finite()
        }));
    }

    #[test]
    fn shared_row_runtime_executes_the_transformer_with_adaptive_projection_stats() {
        let model = tiny_model();
        let input = [1, 2, 3];
        let baseline = model.forward_logits(&input).unwrap();
        let runtime = model
            .shared_row_basis_runtime(RowBasisConfig {
                codebook_size: 4,
                iterations: 2,
                residuals_per_row: 1,
                seed: 37,
            })
            .unwrap();

        let (full_residual_logits, exact_stats) = runtime.forward_logits(&input, 0.0).unwrap();
        assert_eq!(full_residual_logits.len(), baseline.len());
        assert!(full_residual_logits.iter().all(|value| value.is_finite()));
        assert_eq!(
            exact_stats.projection_calls,
            input.len() * model.config.num_layers * 7
        );
        assert_eq!(exact_stats.sum_of_local_skipped_l2_bounds, 0.0);
        assert_eq!(
            exact_stats.residual_macs_applied,
            exact_stats.total_residual_macs
        );

        let (adaptive_logits, adaptive_stats) = runtime.forward_logits(&input, 1.0e6).unwrap();
        assert_eq!(adaptive_logits.len(), baseline.len());
        assert!(adaptive_logits.iter().all(|value| value.is_finite()));
        assert_eq!(
            adaptive_stats.projection_calls,
            exact_stats.projection_calls
        );
        assert_eq!(adaptive_stats.residual_macs_applied, 0);
        assert!(adaptive_stats.total_residual_macs > 0);
        assert_eq!(adaptive_stats.priority_rows_scanned, 0);
        assert!(adaptive_stats.sum_of_local_skipped_l2_bounds.is_finite());

        assert_eq!(model.forward_logits(&input).unwrap(), baseline);
    }

    #[test]
    fn shared_row_runtime_rejects_invalid_error_budgets() {
        let model = tiny_model();
        let runtime = model
            .shared_row_basis_runtime(RowBasisConfig {
                codebook_size: 2,
                iterations: 1,
                residuals_per_row: 1,
                seed: 41,
            })
            .unwrap();
        assert!(runtime.forward_logits(&[1, 2], -1.0).is_err());
        assert!(runtime.forward_logits(&[1, 2], f64::NAN).is_err());
    }
    #[test]
    fn generation_handles_context_window_rollover() {
        let model = tiny_model();
        let generated = model
            .generate(
                &[1; 32],
                &GenerationConfig {
                    max_new_tokens: 3,
                    temperature: 0.0,
                    stop_at_eos: false,
                    ..GenerationConfig::default()
                },
            )
            .unwrap();
        assert!(generated.len() >= 32 && generated.len() <= 35);
        assert!(generated.iter().all(|token| *token < 258));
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
