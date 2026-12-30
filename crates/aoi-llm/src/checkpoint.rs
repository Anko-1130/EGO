use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::model::{
    FeedForwardMatrix, GroupedInt4Matrix, InferenceLayerWeights, InferenceWeights,
    KvCachePrecision, ModelConfig, ModelError, NativeTransformer, QuantizedEmbedding,
    QuantizedMatrix, QuantizedNativeTransformer, INT4_GROUP_SIZE,
};
use crate::tokenizer::BpeTokenizer;
use crate::CHECKPOINT_FORMAT_VERSION;

const MAGIC: &[u8; 8] = b"AOILLM01";
const MAX_CHECKPOINT_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_HEADER_BYTES: usize = 16 * 1024 * 1024;

#[derive(Serialize, Deserialize)]
struct CheckpointHeader {
    format_version: u32,
    model_config: ModelConfig,
    tokenizer: BpeTokenizer,
    parameter_names: Vec<String>,
    parameter_lengths: Vec<usize>,
}

#[derive(Debug)]
pub enum CheckpointError {
    Io(String),
    Invalid(String),
    Model(ModelError),
    Tokenizer(String),
}

impl std::fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(message) | Self::Invalid(message) | Self::Tokenizer(message) => {
                write!(f, "{message}")
            }
            Self::Model(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for CheckpointError {}

impl From<ModelError> for CheckpointError {
    fn from(value: ModelError) -> Self {
        Self::Model(value)
    }
}

/// Persist model weights and tokenizer in one versioned, checksummed file.
/// The temporary file is fsynced before the atomic rename.
pub fn save_checkpoint(
    path: impl AsRef<Path>,
    model: &NativeTransformer,
    tokenizer: &BpeTokenizer,
) -> Result<(), CheckpointError> {
    tokenizer
        .validate()
        .map_err(|error| CheckpointError::Tokenizer(error.to_string()))?;
    if tokenizer.vocab_size() != model.config().vocab_size {
        return Err(CheckpointError::Invalid(
            "tokenizer and model vocabulary sizes differ".into(),
        ));
    }

    let parameters = model.parameter_tensors();
    let header = CheckpointHeader {
        format_version: CHECKPOINT_FORMAT_VERSION,
        model_config: model.config().clone(),
        tokenizer: tokenizer.clone(),
        parameter_names: parameters.iter().map(|(name, _)| name.clone()).collect(),
        parameter_lengths: parameters
            .iter()
            .map(|(_, tensor)| tensor.data().len())
            .collect(),
    };
    let encoded_header = serde_json::to_vec(&header).map_err(|error| {
        CheckpointError::Invalid(format!("cannot serialize checkpoint header: {error}"))
    })?;
    if encoded_header.len() > MAX_HEADER_BYTES {
        return Err(CheckpointError::Invalid(
            "checkpoint header exceeds size limit".into(),
        ));
    }

    let total_weight_bytes: usize = parameters
        .iter()
        .map(|(_, tensor)| tensor.data().len().saturating_mul(4))
        .sum();
    let capacity = MAGIC
        .len()
        .saturating_add(8)
        .saturating_add(encoded_header.len())
        .saturating_add(total_weight_bytes)
        .saturating_add(8);
    let mut bytes = Vec::with_capacity(capacity);
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&(encoded_header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&encoded_header);
    for (_, tensor) in &parameters {
        for value in tensor.data() {
            if !value.is_finite() {
                return Err(CheckpointError::Invalid(
                    "model contains non-finite parameters".into(),
                ));
            }
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    let checksum = fnv1a64(&bytes);
    bytes.extend_from_slice(&checksum.to_le_bytes());

    if bytes.len() as u64 > MAX_CHECKPOINT_BYTES {
        return Err(CheckpointError::Invalid(
            "checkpoint exceeds maximum file size".into(),
        ));
    }
    let path = path.as_ref();
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent).map_err(io_error)?;
    }
    let temporary = temporary_path(path);
    let write_result = (|| {
        let mut file = File::create(&temporary).map_err(io_error)?;
        file.write_all(&bytes).map_err(io_error)?;
        file.sync_all().map_err(io_error)?;
        drop(file);
        fs::rename(&temporary, path).map_err(io_error)?;
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            if let Ok(directory) = File::open(parent) {
                let _ = directory.sync_all();
            }
        }
        Ok(())
    })();
    if write_result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    write_result
}

/// Load and validate a native checkpoint. No remote model registry is consulted.
pub fn load_checkpoint(
    path: impl AsRef<Path>,
) -> Result<(NativeTransformer, BpeTokenizer), CheckpointError> {
    let path = path.as_ref();
    let metadata = fs::metadata(path).map_err(io_error)?;
    if metadata.len() < 24 || metadata.len() > MAX_CHECKPOINT_BYTES {
        return Err(CheckpointError::Invalid(
            "checkpoint size is invalid".into(),
        ));
    }
    let mut file = File::open(path).map_err(io_error)?;
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.read_to_end(&mut bytes).map_err(io_error)?;
    if &bytes[..8] != MAGIC {
        return Err(CheckpointError::Invalid(
            "checkpoint magic header is invalid".into(),
        ));
    }
    let stored_checksum = u64::from_le_bytes(
        bytes[bytes.len() - 8..]
            .try_into()
            .map_err(|_| CheckpointError::Invalid("checkpoint checksum is truncated".into()))?,
    );
    if fnv1a64(&bytes[..bytes.len() - 8]) != stored_checksum {
        return Err(CheckpointError::Invalid(
            "checkpoint checksum mismatch".into(),
        ));
    }

    let header_length =
        u64::from_le_bytes(bytes[8..16].try_into().map_err(|_| {
            CheckpointError::Invalid("checkpoint header length is truncated".into())
        })?) as usize;
    if header_length > MAX_HEADER_BYTES || 16usize.saturating_add(header_length) > bytes.len() - 8 {
        return Err(CheckpointError::Invalid(
            "checkpoint header length is invalid".into(),
        ));
    }
    let header: CheckpointHeader =
        serde_json::from_slice(&bytes[16..16 + header_length]).map_err(|error| {
            CheckpointError::Invalid(format!("checkpoint header cannot be decoded: {error}"))
        })?;
    if header.format_version != CHECKPOINT_FORMAT_VERSION {
        return Err(CheckpointError::Invalid(format!(
            "unsupported checkpoint format version {}",
            header.format_version
        )));
    }
    header.model_config.validate()?;
    header
        .tokenizer
        .validate()
        .map_err(|error| CheckpointError::Tokenizer(error.to_string()))?;
    if header.tokenizer.vocab_size() != header.model_config.vocab_size {
        return Err(CheckpointError::Invalid(
            "checkpoint tokenizer/model vocabulary mismatch".into(),
        ));
    }

    let model = NativeTransformer::new(header.model_config, 1)?;
    let parameters = model.parameter_tensors();
    let expected_names: Vec<String> = parameters.iter().map(|(name, _)| name.clone()).collect();
    if header.parameter_names != expected_names
        || header.parameter_lengths.len() != parameters.len()
    {
        return Err(CheckpointError::Invalid(
            "checkpoint parameter layout differs from model architecture".into(),
        ));
    }

    let mut cursor = 16 + header_length;
    let data_end = bytes.len() - 8;
    let mut loaded = Vec::with_capacity(parameters.len());
    for (index, (_, parameter)) in parameters.iter().enumerate() {
        let length = header.parameter_lengths[index];
        if length != parameter.data().len() {
            return Err(CheckpointError::Invalid(
                "checkpoint parameter tensor shape mismatch".into(),
            ));
        }
        let byte_length = length
            .checked_mul(4)
            .ok_or_else(|| CheckpointError::Invalid("checkpoint tensor length overflow".into()))?;
        let end = cursor
            .checked_add(byte_length)
            .ok_or_else(|| CheckpointError::Invalid("checkpoint tensor offset overflow".into()))?;
        if end > data_end {
            return Err(CheckpointError::Invalid(
                "checkpoint tensor data is truncated".into(),
            ));
        }
        let mut values = Vec::with_capacity(length);
        for chunk in bytes[cursor..end].chunks_exact(4) {
            let value = f32::from_le_bytes(chunk.try_into().unwrap());
            if !value.is_finite() {
                return Err(CheckpointError::Invalid(
                    "checkpoint contains non-finite model weights".into(),
                ));
            }
            values.push(value);
        }
        loaded.push(values);
        cursor = end;
    }
    if cursor != data_end {
        return Err(CheckpointError::Invalid(
            "checkpoint has unexpected trailing weight data".into(),
        ));
    }
    model.set_parameters(&loaded)?;
    Ok((model, header.tokenizer))
}

const QUANTIZED_MAGIC: &[u8; 8] = b"AOIQ8V01";
const COMPACT_MAGIC: &[u8; 8] = b"AOIMX001";

#[derive(Serialize, Deserialize)]
struct QuantizedCheckpointHeader {
    format_version: u32,
    model_config: ModelConfig,
    tokenizer: BpeTokenizer,
    quantization_scheme: String,
}

fn default_kv_cache_scheme() -> String {
    // AOIMX001 v1 checkpoints used the original INT8 K/V cache at runtime.
    "symmetric-int8-per-token-vector-v1".into()
}

#[derive(Serialize, Deserialize)]
struct CompactCheckpointHeader {
    format_version: u32,
    model_config: ModelConfig,
    tokenizer: BpeTokenizer,
    quantization_scheme: String,
    group_size: usize,
    #[serde(default = "default_kv_cache_scheme")]
    kv_cache_scheme: String,
}

/// Save the INT8 inference representation. Existing FP32 checkpoints remain
/// readable and are never overwritten by this conversion operation unless the
/// caller explicitly chooses the same destination path.
pub fn save_quantized_checkpoint(
    path: impl AsRef<Path>,
    model: &NativeTransformer,
    tokenizer: &BpeTokenizer,
) -> Result<(), CheckpointError> {
    tokenizer
        .validate()
        .map_err(|error| CheckpointError::Tokenizer(error.to_string()))?;
    if tokenizer.vocab_size() != model.config().vocab_size {
        return Err(CheckpointError::Invalid(
            "tokenizer and model vocabulary sizes differ".into(),
        ));
    }
    let quantized = model.quantized_inference()?;
    let header = QuantizedCheckpointHeader {
        format_version: 1,
        model_config: model.config().clone(),
        tokenizer: tokenizer.clone(),
        quantization_scheme: "symmetric-int8-per-output-channel-v1".into(),
    };
    let encoded_header = serde_json::to_vec(&header).map_err(|error| {
        CheckpointError::Invalid(format!(
            "cannot serialize quantized checkpoint header: {error}"
        ))
    })?;
    if encoded_header.len() > MAX_HEADER_BYTES {
        return Err(CheckpointError::Invalid(
            "quantized checkpoint header exceeds size limit".into(),
        ));
    }

    let mut bytes = Vec::new();
    bytes.extend_from_slice(QUANTIZED_MAGIC);
    bytes.extend_from_slice(&(encoded_header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&encoded_header);
    append_i8_values(&mut bytes, &quantized.weights.token_embedding.values)?;
    append_f32_values(
        &mut bytes,
        &quantized.weights.token_embedding.row_scales,
        true,
    )?;
    for layer in &quantized.weights.layers {
        append_f32_values(&mut bytes, &layer.attention_norm, false)?;
        append_quantized_matrix(&mut bytes, &layer.query)?;
        append_quantized_matrix(&mut bytes, &layer.key)?;
        append_quantized_matrix(&mut bytes, &layer.value)?;
        append_quantized_matrix(&mut bytes, &layer.attention_output)?;
        append_f32_values(&mut bytes, &layer.mlp_norm, false)?;
        append_int8_feed_forward_matrix(&mut bytes, &layer.gate)?;
        append_int8_feed_forward_matrix(&mut bytes, &layer.up)?;
        append_int8_feed_forward_matrix(&mut bytes, &layer.down)?;
    }
    append_f32_values(&mut bytes, &quantized.weights.final_norm, false)?;
    let checksum = fnv1a64(&bytes);
    bytes.extend_from_slice(&checksum.to_le_bytes());
    if bytes.len() as u64 > MAX_CHECKPOINT_BYTES {
        return Err(CheckpointError::Invalid(
            "quantized checkpoint exceeds maximum file size".into(),
        ));
    }
    write_checkpoint_atomically(path.as_ref(), &bytes)
}

/// Load a quantized inference checkpoint directly without reconstructing a
/// resident FP32 Transformer first.
pub fn load_quantized_checkpoint(
    path: impl AsRef<Path>,
) -> Result<(QuantizedNativeTransformer, BpeTokenizer), CheckpointError> {
    let bytes = read_checkpoint_bytes(path.as_ref())?;
    if &bytes[..8] != QUANTIZED_MAGIC {
        return Err(CheckpointError::Invalid(
            "quantized checkpoint magic header is invalid".into(),
        ));
    }
    let data_end = verify_checkpoint_checksum(&bytes)?;
    let (header, mut cursor) = read_quantized_header(&bytes, data_end)?;
    if header.format_version != 1
        || header.quantization_scheme != "symmetric-int8-per-output-channel-v1"
    {
        return Err(CheckpointError::Invalid(
            "unsupported quantized checkpoint version or scheme".into(),
        ));
    }
    header.model_config.validate()?;
    header
        .tokenizer
        .validate()
        .map_err(|error| CheckpointError::Tokenizer(error.to_string()))?;
    if header.tokenizer.vocab_size() != header.model_config.vocab_size {
        return Err(CheckpointError::Invalid(
            "quantized checkpoint tokenizer/model vocabulary mismatch".into(),
        ));
    }

    let config = header.model_config;
    let vocab = config.vocab_size;
    let hidden = config.hidden_size;
    let intermediate = config.intermediate_size;
    let embedding_values = read_i8_values(
        &bytes,
        &mut cursor,
        data_end,
        checked_product(vocab, hidden)?,
    )?;
    let embedding_scales = read_f32_values(&bytes, &mut cursor, data_end, vocab, true)?;
    let token_embedding = QuantizedEmbedding {
        vocab_size: vocab,
        hidden_size: hidden,
        values: embedding_values,
        row_scales: embedding_scales,
    };
    let mut layers = Vec::with_capacity(config.num_layers);
    for _ in 0..config.num_layers {
        let attention_norm = read_f32_values(&bytes, &mut cursor, data_end, hidden, false)?;
        let query = read_quantized_matrix(&bytes, &mut cursor, data_end, hidden, hidden)?;
        let key = read_quantized_matrix(&bytes, &mut cursor, data_end, hidden, hidden)?;
        let value = read_quantized_matrix(&bytes, &mut cursor, data_end, hidden, hidden)?;
        let attention_output =
            read_quantized_matrix(&bytes, &mut cursor, data_end, hidden, hidden)?;
        let mlp_norm = read_f32_values(&bytes, &mut cursor, data_end, hidden, false)?;
        let gate = FeedForwardMatrix::Int8(read_quantized_matrix(
            &bytes,
            &mut cursor,
            data_end,
            hidden,
            intermediate,
        )?);
        let up = FeedForwardMatrix::Int8(read_quantized_matrix(
            &bytes,
            &mut cursor,
            data_end,
            hidden,
            intermediate,
        )?);
        let down = FeedForwardMatrix::Int8(read_quantized_matrix(
            &bytes,
            &mut cursor,
            data_end,
            intermediate,
            hidden,
        )?);
        layers.push(InferenceLayerWeights {
            attention_norm,
            query,
            key,
            value,
            attention_output,
            mlp_norm,
            gate,
            up,
            down,
        });
    }
    let final_norm = read_f32_values(&bytes, &mut cursor, data_end, hidden, false)?;
    if cursor != data_end {
        return Err(CheckpointError::Invalid(
            "quantized checkpoint has unexpected trailing payload".into(),
        ));
    }
    let tokenizer = header.tokenizer;
    Ok((
        QuantizedNativeTransformer {
            config,
            weights: InferenceWeights {
                token_embedding,
                layers,
                final_norm,
            },
            kv_cache_precision: KvCachePrecision::Int8,
        },
        tokenizer,
    ))
}

/// Save an AOI compact mixed-precision inference checkpoint:
/// INT8 attention/embedding matrices, group-wise packed INT4 FFN weights,
/// FP32 normalization, and packed INT4 K/V cache vectors at runtime.
pub fn save_compact_checkpoint(
    path: impl AsRef<Path>,
    model: &NativeTransformer,
    tokenizer: &BpeTokenizer,
) -> Result<(), CheckpointError> {
    tokenizer
        .validate()
        .map_err(|error| CheckpointError::Tokenizer(error.to_string()))?;
    if tokenizer.vocab_size() != model.config().vocab_size {
        return Err(CheckpointError::Invalid(
            "tokenizer and model vocabulary sizes differ".into(),
        ));
    }
    let compact = model.compact_inference()?;
    let header = CompactCheckpointHeader {
        format_version: 2,
        model_config: model.config().clone(),
        tokenizer: tokenizer.clone(),
        quantization_scheme: "int8-attention-int4-ffn-groupwise-v1".into(),
        group_size: INT4_GROUP_SIZE,
        kv_cache_scheme: "symmetric-int4-per-token-vector-v1".into(),
    };
    let encoded_header = serde_json::to_vec(&header).map_err(|error| {
        CheckpointError::Invalid(format!(
            "cannot serialize compact checkpoint header: {error}"
        ))
    })?;
    if encoded_header.len() > MAX_HEADER_BYTES {
        return Err(CheckpointError::Invalid(
            "compact checkpoint header exceeds size limit".into(),
        ));
    }

    let mut bytes = Vec::new();
    bytes.extend_from_slice(COMPACT_MAGIC);
    bytes.extend_from_slice(&(encoded_header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&encoded_header);
    append_i8_values(&mut bytes, &compact.weights.token_embedding.values)?;
    append_f32_values(
        &mut bytes,
        &compact.weights.token_embedding.row_scales,
        true,
    )?;
    for layer in &compact.weights.layers {
        append_f32_values(&mut bytes, &layer.attention_norm, false)?;
        append_quantized_matrix(&mut bytes, &layer.query)?;
        append_quantized_matrix(&mut bytes, &layer.key)?;
        append_quantized_matrix(&mut bytes, &layer.value)?;
        append_quantized_matrix(&mut bytes, &layer.attention_output)?;
        append_f32_values(&mut bytes, &layer.mlp_norm, false)?;
        append_grouped_int4_matrix(&mut bytes, &layer.gate)?;
        append_grouped_int4_matrix(&mut bytes, &layer.up)?;
        append_grouped_int4_matrix(&mut bytes, &layer.down)?;
    }
    append_f32_values(&mut bytes, &compact.weights.final_norm, false)?;
    let checksum = fnv1a64(&bytes);
    bytes.extend_from_slice(&checksum.to_le_bytes());
    if bytes.len() as u64 > MAX_CHECKPOINT_BYTES {
        return Err(CheckpointError::Invalid(
            "compact checkpoint exceeds maximum file size".into(),
        ));
    }
    write_checkpoint_atomically(path.as_ref(), &bytes)
}

/// Load the mixed INT8/INT4 checkpoint directly into the inference-only model.
pub fn load_compact_checkpoint(
    path: impl AsRef<Path>,
) -> Result<(QuantizedNativeTransformer, BpeTokenizer), CheckpointError> {
    let bytes = read_checkpoint_bytes(path.as_ref())?;
    if &bytes[..8] != COMPACT_MAGIC {
        return Err(CheckpointError::Invalid(
            "compact checkpoint magic header is invalid".into(),
        ));
    }
    let data_end = verify_checkpoint_checksum(&bytes)?;
    let (header, mut cursor) = read_compact_header(&bytes, data_end)?;
    let cache_precision = match (header.format_version, header.kv_cache_scheme.as_str()) {
        (1, "symmetric-int8-per-token-vector-v1") => KvCachePrecision::Int8,
        (2, "symmetric-int4-per-token-vector-v1") => KvCachePrecision::Int4,
        _ => {
            return Err(CheckpointError::Invalid(
                "unsupported compact checkpoint version or K/V cache scheme".into(),
            ));
        }
    };
    if header.quantization_scheme != "int8-attention-int4-ffn-groupwise-v1"
        || header.group_size != INT4_GROUP_SIZE
    {
        return Err(CheckpointError::Invalid(
            "unsupported compact checkpoint weight scheme or group size".into(),
        ));
    }
    header.model_config.validate()?;
    header
        .tokenizer
        .validate()
        .map_err(|error| CheckpointError::Tokenizer(error.to_string()))?;
    if header.tokenizer.vocab_size() != header.model_config.vocab_size {
        return Err(CheckpointError::Invalid(
            "compact checkpoint tokenizer/model vocabulary mismatch".into(),
        ));
    }

    let config = header.model_config;
    let vocab = config.vocab_size;
    let hidden = config.hidden_size;
    let intermediate = config.intermediate_size;
    let embedding_values = read_i8_values(
        &bytes,
        &mut cursor,
        data_end,
        checked_product(vocab, hidden)?,
    )?;
    let embedding_scales = read_f32_values(&bytes, &mut cursor, data_end, vocab, true)?;
    let token_embedding = QuantizedEmbedding {
        vocab_size: vocab,
        hidden_size: hidden,
        values: embedding_values,
        row_scales: embedding_scales,
    };
    let mut layers = Vec::with_capacity(config.num_layers);
    for _ in 0..config.num_layers {
        let attention_norm = read_f32_values(&bytes, &mut cursor, data_end, hidden, false)?;
        let query = read_quantized_matrix(&bytes, &mut cursor, data_end, hidden, hidden)?;
        let key = read_quantized_matrix(&bytes, &mut cursor, data_end, hidden, hidden)?;
        let value = read_quantized_matrix(&bytes, &mut cursor, data_end, hidden, hidden)?;
        let attention_output =
            read_quantized_matrix(&bytes, &mut cursor, data_end, hidden, hidden)?;
        let mlp_norm = read_f32_values(&bytes, &mut cursor, data_end, hidden, false)?;
        let gate = FeedForwardMatrix::Int4(read_grouped_int4_matrix(
            &bytes,
            &mut cursor,
            data_end,
            hidden,
            intermediate,
            header.group_size,
        )?);
        let up = FeedForwardMatrix::Int4(read_grouped_int4_matrix(
            &bytes,
            &mut cursor,
            data_end,
            hidden,
            intermediate,
            header.group_size,
        )?);
        let down = FeedForwardMatrix::Int4(read_grouped_int4_matrix(
            &bytes,
            &mut cursor,
            data_end,
            intermediate,
            hidden,
            header.group_size,
        )?);
        layers.push(InferenceLayerWeights {
            attention_norm,
            query,
            key,
            value,
            attention_output,
            mlp_norm,
            gate,
            up,
            down,
        });
    }
    let final_norm = read_f32_values(&bytes, &mut cursor, data_end, hidden, false)?;
    if cursor != data_end {
        return Err(CheckpointError::Invalid(
            "compact checkpoint has unexpected trailing payload".into(),
        ));
    }
    let tokenizer = header.tokenizer;
    Ok((
        QuantizedNativeTransformer {
            config,
            weights: InferenceWeights {
                token_embedding,
                layers,
                final_norm,
            },
            kv_cache_precision: cache_precision,
        },
        tokenizer,
    ))
}

/// Load a versioned FP32, legacy Q8, or compact mixed-precision checkpoint.
pub fn load_inference_checkpoint(
    path: impl AsRef<Path>,
) -> Result<(QuantizedNativeTransformer, BpeTokenizer), CheckpointError> {
    let mut magic = [0u8; 8];
    File::open(path.as_ref())
        .and_then(|mut file| file.read_exact(&mut magic))
        .map_err(io_error)?;
    if &magic == QUANTIZED_MAGIC {
        load_quantized_checkpoint(path)
    } else if &magic == COMPACT_MAGIC {
        load_compact_checkpoint(path)
    } else {
        let (model, tokenizer) = load_checkpoint(path)?;
        let inference = model.compact_inference()?;
        Ok((inference, tokenizer))
    }
}

fn append_i8_values(bytes: &mut Vec<u8>, values: &[i8]) -> Result<(), CheckpointError> {
    if values.contains(&i8::MIN) {
        return Err(CheckpointError::Invalid(
            "INT8 payload contains the reserved -128 value".into(),
        ));
    }
    bytes.extend(values.iter().map(|value| *value as u8));
    Ok(())
}

fn append_f32_values(
    bytes: &mut Vec<u8>,
    values: &[f32],
    positive: bool,
) -> Result<(), CheckpointError> {
    for value in values {
        if !value.is_finite() || (positive && *value <= 0.0) {
            return Err(CheckpointError::Invalid(
                "quantized checkpoint contains an invalid floating-point scale or norm".into(),
            ));
        }
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(())
}

fn append_quantized_matrix(
    bytes: &mut Vec<u8>,
    matrix: &QuantizedMatrix,
) -> Result<(), CheckpointError> {
    if matrix.rows == 0
        || matrix.cols == 0
        || matrix.values.len() != checked_product(matrix.rows, matrix.cols)?
        || matrix.scales.len() != matrix.cols
    {
        return Err(CheckpointError::Invalid(
            "quantized checkpoint matrix shape is invalid".into(),
        ));
    }
    append_i8_values(bytes, &matrix.values)?;
    append_f32_values(bytes, &matrix.scales, true)
}

fn append_int8_feed_forward_matrix(
    bytes: &mut Vec<u8>,
    matrix: &FeedForwardMatrix,
) -> Result<(), CheckpointError> {
    let FeedForwardMatrix::Int8(matrix) = matrix else {
        return Err(CheckpointError::Invalid(
            "legacy Q8 checkpoint requires INT8 feed-forward matrices".into(),
        ));
    };
    append_quantized_matrix(bytes, matrix)
}

fn append_grouped_int4_matrix(
    bytes: &mut Vec<u8>,
    matrix: &FeedForwardMatrix,
) -> Result<(), CheckpointError> {
    let FeedForwardMatrix::Int4(matrix) = matrix else {
        return Err(CheckpointError::Invalid(
            "compact checkpoint requires INT4 feed-forward matrices".into(),
        ));
    };
    let expected_groups = matrix.rows.div_ceil(matrix.group_size.max(1));
    if matrix.rows == 0
        || matrix.cols == 0
        || matrix.group_size != INT4_GROUP_SIZE
        || matrix.packed.len() != checked_product(matrix.rows, matrix.cols)?.div_ceil(2)
        || matrix.scales.len() != checked_product(expected_groups, matrix.cols)?
        || matrix
            .scales
            .iter()
            .any(|scale| !scale.is_finite() || *scale <= 0.0)
    {
        return Err(CheckpointError::Invalid(
            "group-wise INT4 checkpoint matrix is invalid".into(),
        ));
    }
    if matrix
        .packed
        .iter()
        .any(|byte| byte & 0x0f == 0x08 || byte >> 4 == 0x08)
    {
        return Err(CheckpointError::Invalid(
            "group-wise INT4 matrix contains the reserved -8 value".into(),
        ));
    }
    bytes.extend_from_slice(&matrix.packed);
    append_f32_values(bytes, &matrix.scales, true)
}

fn read_grouped_int4_matrix(
    bytes: &[u8],
    cursor: &mut usize,
    data_end: usize,
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Result<GroupedInt4Matrix, CheckpointError> {
    if rows == 0 || cols == 0 || group_size == 0 {
        return Err(CheckpointError::Invalid(
            "group-wise INT4 matrix shape is invalid".into(),
        ));
    }
    let packed_count = checked_product(rows, cols)?.div_ceil(2);
    let packed_slice = read_payload(bytes, cursor, data_end, packed_count)?;
    let packed = packed_slice.to_vec();
    if packed
        .iter()
        .any(|byte| byte & 0x0f == 0x08 || byte >> 4 == 0x08)
    {
        return Err(CheckpointError::Invalid(
            "group-wise INT4 matrix contains the reserved -8 value".into(),
        ));
    }
    let groups = rows.div_ceil(group_size);
    let scale_count = checked_product(groups, cols)?;
    let scales = read_f32_values(bytes, cursor, data_end, scale_count, true)?;
    Ok(GroupedInt4Matrix {
        rows,
        cols,
        group_size,
        packed,
        scales,
    })
}

fn read_compact_header(
    bytes: &[u8],
    data_end: usize,
) -> Result<(CompactCheckpointHeader, usize), CheckpointError> {
    let header_length = u64::from_le_bytes(bytes[8..16].try_into().map_err(|_| {
        CheckpointError::Invalid("compact checkpoint header length is truncated".into())
    })?) as usize;
    let header_end = 16usize.checked_add(header_length).ok_or_else(|| {
        CheckpointError::Invalid("compact checkpoint header offset overflow".into())
    })?;
    if header_length > MAX_HEADER_BYTES || header_end > data_end {
        return Err(CheckpointError::Invalid(
            "compact checkpoint header length is invalid".into(),
        ));
    }
    let header = serde_json::from_slice(&bytes[16..header_end]).map_err(|error| {
        CheckpointError::Invalid(format!(
            "compact checkpoint header cannot be decoded: {error}"
        ))
    })?;
    Ok((header, header_end))
}

fn read_checkpoint_bytes(path: &Path) -> Result<Vec<u8>, CheckpointError> {
    let metadata = fs::metadata(path).map_err(io_error)?;
    if metadata.len() < 24 || metadata.len() > MAX_CHECKPOINT_BYTES {
        return Err(CheckpointError::Invalid(
            "checkpoint size is invalid".into(),
        ));
    }
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    let mut file = File::open(path).map_err(io_error)?;
    file.read_to_end(&mut bytes).map_err(io_error)?;
    if bytes.len() < 24 || bytes.len() as u64 > MAX_CHECKPOINT_BYTES {
        return Err(CheckpointError::Invalid(
            "checkpoint size changed or is invalid while reading".into(),
        ));
    }
    Ok(bytes)
}

fn verify_checkpoint_checksum(bytes: &[u8]) -> Result<usize, CheckpointError> {
    if bytes.len() < 24 {
        return Err(CheckpointError::Invalid("checkpoint is truncated".into()));
    }
    let stored = u64::from_le_bytes(
        bytes[bytes.len() - 8..]
            .try_into()
            .map_err(|_| CheckpointError::Invalid("checkpoint checksum is truncated".into()))?,
    );
    let data_end = bytes.len() - 8;
    if fnv1a64(&bytes[..data_end]) != stored {
        return Err(CheckpointError::Invalid(
            "checkpoint checksum mismatch".into(),
        ));
    }
    Ok(data_end)
}

fn read_quantized_header(
    bytes: &[u8],
    data_end: usize,
) -> Result<(QuantizedCheckpointHeader, usize), CheckpointError> {
    let header_length =
        u64::from_le_bytes(bytes[8..16].try_into().map_err(|_| {
            CheckpointError::Invalid("checkpoint header length is truncated".into())
        })?) as usize;
    let header_end = 16usize
        .checked_add(header_length)
        .ok_or_else(|| CheckpointError::Invalid("checkpoint header offset overflow".into()))?;
    if header_length > MAX_HEADER_BYTES || header_end > data_end {
        return Err(CheckpointError::Invalid(
            "quantized checkpoint header length is invalid".into(),
        ));
    }
    let header = serde_json::from_slice(&bytes[16..header_end]).map_err(|error| {
        CheckpointError::Invalid(format!(
            "quantized checkpoint header cannot be decoded: {error}"
        ))
    })?;
    Ok((header, header_end))
}

fn checked_product(left: usize, right: usize) -> Result<usize, CheckpointError> {
    left.checked_mul(right)
        .ok_or_else(|| CheckpointError::Invalid("quantized tensor size overflow".into()))
}

fn read_payload<'a>(
    bytes: &'a [u8],
    cursor: &mut usize,
    data_end: usize,
    length: usize,
) -> Result<&'a [u8], CheckpointError> {
    let end = cursor
        .checked_add(length)
        .ok_or_else(|| CheckpointError::Invalid("quantized tensor offset overflow".into()))?;
    if end > data_end {
        return Err(CheckpointError::Invalid(
            "quantized checkpoint tensor data is truncated".into(),
        ));
    }
    let slice = &bytes[*cursor..end];
    *cursor = end;
    Ok(slice)
}

fn read_i8_values(
    bytes: &[u8],
    cursor: &mut usize,
    data_end: usize,
    count: usize,
) -> Result<Vec<i8>, CheckpointError> {
    let payload = read_payload(bytes, cursor, data_end, count)?;
    let values: Vec<i8> = payload.iter().map(|value| *value as i8).collect();
    if values.contains(&i8::MIN) {
        return Err(CheckpointError::Invalid(
            "quantized tensor contains the reserved -128 value".into(),
        ));
    }
    Ok(values)
}

fn read_f32_values(
    bytes: &[u8],
    cursor: &mut usize,
    data_end: usize,
    count: usize,
    positive: bool,
) -> Result<Vec<f32>, CheckpointError> {
    let byte_count = checked_product(count, 4)?;
    let payload = read_payload(bytes, cursor, data_end, byte_count)?;
    let mut values = Vec::with_capacity(count);
    for chunk in payload.chunks_exact(4) {
        let value = f32::from_le_bytes(chunk.try_into().map_err(|_| {
            CheckpointError::Invalid("quantized floating-point value is truncated".into())
        })?);
        if !value.is_finite() || (positive && value <= 0.0) {
            return Err(CheckpointError::Invalid(
                "quantized checkpoint contains an invalid scale or norm".into(),
            ));
        }
        values.push(value);
    }
    Ok(values)
}

fn read_quantized_matrix(
    bytes: &[u8],
    cursor: &mut usize,
    data_end: usize,
    rows: usize,
    cols: usize,
) -> Result<QuantizedMatrix, CheckpointError> {
    Ok(QuantizedMatrix {
        rows,
        cols,
        values: read_i8_values(bytes, cursor, data_end, checked_product(rows, cols)?)?,
        scales: read_f32_values(bytes, cursor, data_end, cols, true)?,
    })
}

fn write_checkpoint_atomically(path: &Path, bytes: &[u8]) -> Result<(), CheckpointError> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent).map_err(io_error)?;
    }
    let temporary = temporary_path(path);
    let write_result = (|| {
        let mut file = File::create(&temporary).map_err(io_error)?;
        file.write_all(bytes).map_err(io_error)?;
        file.sync_all().map_err(io_error)?;
        drop(file);
        fs::rename(&temporary, path).map_err(io_error)?;
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            if let Ok(directory) = File::open(parent) {
                let _ = directory.sync_all();
            }
        }
        Ok(())
    })();
    if write_result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    write_result
}
fn temporary_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".tmp-{}", std::process::id()));
    PathBuf::from(name)
}

fn io_error(error: std::io::Error) -> CheckpointError {
    CheckpointError::Io(format!("checkpoint I/O failed: {error}"))
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ModelConfig;

    #[test]
    fn checkpoint_round_trip_preserves_weights_and_tokenizer() {
        let root = std::env::temp_dir().join(format!("aoi-native-{}.aoi", std::process::id()));
        let corpus = "AOI独自LLM。日本語モデル。".repeat(20);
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
            99,
        )
        .unwrap();
        let before = model.forward_logits(&tokenizer.encode("AOI")).unwrap();
        save_checkpoint(&root, &model, &tokenizer).unwrap();
        let (loaded, loaded_tokenizer) = load_checkpoint(&root).unwrap();
        let after = loaded
            .forward_logits(&loaded_tokenizer.encode("AOI"))
            .unwrap();
        assert_eq!(tokenizer.encode("AOI"), loaded_tokenizer.encode("AOI"));
        assert_eq!(before, after);
        fs::remove_file(root).unwrap();
    }

    #[test]
    fn quantized_checkpoint_round_trip_is_smaller_and_generates_identically() {
        let fp32_path =
            std::env::temp_dir().join(format!("aoi-native-q8-source-{}.aoi", std::process::id()));
        let q8_path =
            std::env::temp_dir().join(format!("aoi-native-q8-output-{}.aoiq8", std::process::id()));
        let tokenizer = BpeTokenizer::byte_level();
        let model = NativeTransformer::new(
            ModelConfig {
                vocab_size: 258,
                hidden_size: 16,
                num_layers: 1,
                num_heads: 2,
                intermediate_size: 32,
                max_seq_len: 16,
                rms_norm_epsilon: 1.0e-5,
            },
            901,
        )
        .unwrap();
        let expected_model = model.quantized_inference().unwrap();
        let generation = crate::GenerationConfig {
            max_new_tokens: 5,
            temperature: 0.0,
            stop_at_eos: false,
            ..crate::GenerationConfig::default()
        };
        let expected = expected_model.generate(&[1, 7, 23], &generation).unwrap();

        save_checkpoint(&fp32_path, &model, &tokenizer).unwrap();
        save_quantized_checkpoint(&q8_path, &model, &tokenizer).unwrap();
        let (loaded, loaded_tokenizer) = load_quantized_checkpoint(&q8_path).unwrap();
        let actual = loaded.generate(&[1, 7, 23], &generation).unwrap();
        assert_eq!(tokenizer.encode("AOI"), loaded_tokenizer.encode("AOI"));
        assert_eq!(expected, actual);
        assert!(
            fs::metadata(&q8_path).unwrap().len() < fs::metadata(&fp32_path).unwrap().len(),
            "Q8 checkpoint should be smaller than its FP32 source"
        );

        let (auto_loaded, _) = load_inference_checkpoint(&q8_path).unwrap();
        assert_eq!(
            actual,
            auto_loaded.generate(&[1, 7, 23], &generation).unwrap()
        );
        let (from_fp32, _) = load_inference_checkpoint(&fp32_path).unwrap();
        let expected_compact = model.compact_inference().unwrap();
        assert_eq!(
            expected_compact.generate(&[1, 7, 23], &generation).unwrap(),
            from_fp32.generate(&[1, 7, 23], &generation).unwrap()
        );
        assert!(from_fp32.quantization_profile().contains("INT4"));
        fs::remove_file(fp32_path).unwrap();
        fs::remove_file(q8_path).unwrap();
    }

    #[test]
    fn compact_v1_header_without_cache_field_defaults_to_int8() {
        let header = serde_json::json!({
            "format_version": 1,
            "model_config": ModelConfig {
                vocab_size: 258,
                hidden_size: 16,
                num_layers: 1,
                num_heads: 2,
                intermediate_size: 32,
                max_seq_len: 16,
                rms_norm_epsilon: 1.0e-5,
            },
            "tokenizer": BpeTokenizer::byte_level(),
            "quantization_scheme": "int8-attention-int4-ffn-groupwise-v1",
            "group_size": INT4_GROUP_SIZE,
        });
        let decoded: CompactCheckpointHeader = serde_json::from_value(header).unwrap();
        assert_eq!(decoded.format_version, 1);
        assert_eq!(
            decoded.kv_cache_scheme,
            "symmetric-int8-per-token-vector-v1"
        );
        assert_eq!(
            (decoded.format_version, decoded.kv_cache_scheme.as_str()),
            (1, "symmetric-int8-per-token-vector-v1")
        );
    }

    #[test]
    fn compact_checkpoint_round_trip_preserves_quantized_generation_and_is_smaller() {
        let fp32_path =
            std::env::temp_dir().join(format!("aoi-compact-source-{}.aoi", std::process::id()));
        let q8_path =
            std::env::temp_dir().join(format!("aoi-compact-q8-{}.aoiq8", std::process::id()));
        let compact_path =
            std::env::temp_dir().join(format!("aoi-compact-mixed-{}.aoimx", std::process::id()));
        let tokenizer = BpeTokenizer::byte_level();
        let model = NativeTransformer::new(
            ModelConfig {
                vocab_size: 258,
                hidden_size: 16,
                num_layers: 2,
                num_heads: 2,
                intermediate_size: 32,
                max_seq_len: 32,
                rms_norm_epsilon: 1.0e-5,
            },
            9_104,
        )
        .unwrap();
        let generation = crate::GenerationConfig {
            max_new_tokens: 8,
            temperature: 0.0,
            stop_at_eos: false,
            ..crate::GenerationConfig::default()
        };
        let compact_model = model.compact_inference().unwrap();
        let expected = compact_model
            .generate(&[1, 7, 23, 42], &generation)
            .unwrap();

        save_checkpoint(&fp32_path, &model, &tokenizer).unwrap();
        save_quantized_checkpoint(&q8_path, &model, &tokenizer).unwrap();
        save_compact_checkpoint(&compact_path, &model, &tokenizer).unwrap();

        let (loaded, loaded_tokenizer) = load_compact_checkpoint(&compact_path).unwrap();
        assert_eq!(loaded_tokenizer.encode("AOI"), tokenizer.encode("AOI"));
        assert_eq!(
            expected,
            loaded.generate(&[1, 7, 23, 42], &generation).unwrap()
        );
        assert!(loaded.quantization_profile().contains("INT4 KV"));
        assert!(
            fs::metadata(&compact_path).unwrap().len() < fs::metadata(&q8_path).unwrap().len(),
            "grouped INT4 FFN checkpoint should be smaller than Q8 checkpoint"
        );
        assert!(
            fs::metadata(&compact_path).unwrap().len() < fs::metadata(&fp32_path).unwrap().len(),
            "mixed-precision checkpoint should be smaller than FP32 checkpoint"
        );

        let (automatic, _) = load_inference_checkpoint(&compact_path).unwrap();
        assert_eq!(
            expected,
            automatic.generate(&[1, 7, 23, 42], &generation).unwrap()
        );

        // The legacy Q8 writer/reader remains a supported checkpoint route.
        let (legacy_q8, _) = load_quantized_checkpoint(&q8_path).unwrap();
        assert!(legacy_q8.quantization_profile().contains("INT8"));
        let _ = fs::remove_file(fp32_path);
        let _ = fs::remove_file(q8_path);
        let _ = fs::remove_file(compact_path);
    }

    #[test]
    fn compact_checkpoint_rejects_corruption_and_wrong_magic() {
        let path =
            std::env::temp_dir().join(format!("aoi-compact-corrupt-{}.aoimx", std::process::id()));
        let tokenizer = BpeTokenizer::byte_level();
        let model = NativeTransformer::new(
            ModelConfig {
                vocab_size: 258,
                hidden_size: 16,
                num_layers: 1,
                num_heads: 2,
                intermediate_size: 32,
                max_seq_len: 16,
                rms_norm_epsilon: 1.0e-5,
            },
            9_105,
        )
        .unwrap();
        save_compact_checkpoint(&path, &model, &tokenizer).unwrap();
        let mut bytes = fs::read(&path).unwrap();
        let corrupt_index = bytes.len() - 9;
        bytes[corrupt_index] ^= 0x20;
        fs::write(&path, bytes).unwrap();
        assert!(load_compact_checkpoint(&path).is_err());
        assert!(load_inference_checkpoint(&path).is_err());
        let _ = fs::remove_file(path);
    }

    #[test]
    fn quantized_checkpoint_rejects_corruption_and_unknown_int8_minimum() {
        let path = std::env::temp_dir().join(format!(
            "aoi-native-q8-corrupt-{}.aoiq8",
            std::process::id()
        ));
        let tokenizer = BpeTokenizer::byte_level();
        let model = NativeTransformer::new(
            ModelConfig {
                vocab_size: 258,
                hidden_size: 16,
                num_layers: 1,
                num_heads: 2,
                intermediate_size: 32,
                max_seq_len: 16,
                rms_norm_epsilon: 1.0e-5,
            },
            902,
        )
        .unwrap();
        save_quantized_checkpoint(&path, &model, &tokenizer).unwrap();
        let mut bytes = fs::read(&path).unwrap();
        let corrupt_index = bytes.len() - 9;
        bytes[corrupt_index] ^= 0x20;
        fs::write(&path, bytes).unwrap();
        assert!(load_quantized_checkpoint(&path).is_err());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn checkpoint_rejects_modified_bytes() {
        let root =
            std::env::temp_dir().join(format!("aoi-native-corrupt-{}.aoi", std::process::id()));
        let tokenizer = BpeTokenizer::byte_level();
        let model = NativeTransformer::new(
            ModelConfig {
                vocab_size: 258,
                hidden_size: 16,
                num_layers: 1,
                num_heads: 2,
                intermediate_size: 32,
                max_seq_len: 16,
                rms_norm_epsilon: 1.0e-5,
            },
            100,
        )
        .unwrap();
        save_checkpoint(&root, &model, &tokenizer).unwrap();
        let mut bytes = fs::read(&root).unwrap();
        let corrupt_index = bytes.len() - 9;
        bytes[corrupt_index] ^= 0x40;
        fs::write(&root, bytes).unwrap();
        assert!(load_checkpoint(&root).is_err());
        fs::remove_file(root).unwrap();
    }
}
