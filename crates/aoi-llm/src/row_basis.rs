//! Experimental AOI shared-row compression research kernel.
//!
//! This module is deliberately separate from the production inference path.
//! It learns one INT8 prototype dictionary shared by a family of same-width
//! matrices, stores per-row gains and sparse INT8 residual corrections, and
//! evaluates projections by aggregating input activations by prototype ID.
//! The algebraic aggregation reduces the dense row-by-column work when the
//! dictionary is small and residual density is low.

use serde::Serialize;

const MAX_MATRICES: usize = 4096;
const MAX_TOTAL_ROWS: usize = 1_000_000;
const MAX_COLUMNS: usize = u16::MAX as usize;
const MAX_TOTAL_ELEMENTS: usize = 32 * 1024 * 1024;
const MAX_CODEBOOK_SIZE: usize = 256;
const MAX_KMEANS_ITERATIONS: usize = 32;
const MAX_CLUSTERING_WORK: usize = 1_000_000_000;

#[derive(Debug, Clone, PartialEq)]
pub struct DenseMatrix {
    rows: usize,
    cols: usize,
    values: Vec<f32>,
}

impl DenseMatrix {
    pub fn new(rows: usize, cols: usize, values: Vec<f32>) -> Result<Self, RowBasisError> {
        let expected = rows
            .checked_mul(cols)
            .ok_or(RowBasisError::DimensionOverflow)?;
        if rows == 0 || cols == 0 || values.len() != expected {
            return Err(RowBasisError::InvalidMatrixShape);
        }
        if cols > MAX_COLUMNS {
            return Err(RowBasisError::DimensionLimitExceeded);
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(RowBasisError::NonFiniteValue);
        }
        Ok(Self { rows, cols, values })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }

    pub fn dense_storage_bytes(&self) -> usize {
        self.values.len() * std::mem::size_of::<f32>()
    }

    pub fn project(&self, input: &[f32]) -> Result<Vec<f32>, RowBasisError> {
        if input.len() != self.rows || input.iter().any(|value| !value.is_finite()) {
            return Err(RowBasisError::InvalidInput);
        }
        let mut output = vec![0.0f32; self.cols];
        for (row, activation) in input.iter().copied().enumerate() {
            let offset = row * self.cols;
            for column in 0..self.cols {
                output[column] += activation * self.values[offset + column];
            }
        }
        Ok(output)
    }
}

/// Offline comparison for one same-shape matrix family. Byte counts are
/// logical format estimates; MAC counts are algorithmic estimates, not timing.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SharedRowBasisEvaluation {
    pub family: String,
    pub matrix_count: usize,
    pub total_rows: usize,
    pub columns: usize,
    pub prototype_count: usize,
    pub residual_count: usize,
    pub residual_density: f64,
    pub fp32_source_bytes: usize,
    pub groupwise_int4_bytes: usize,
    pub shared_basis_bytes: usize,
    pub shared_basis_ratio_to_fp32: f64,
    pub shared_basis_ratio_to_groupwise_int4: f64,
    pub dense_macs: usize,
    pub estimated_shared_basis_macs: usize,
    pub estimated_macs_ratio_to_dense: f64,
    pub maximum_absolute_reconstruction_error: f64,
    pub rms_reconstruction_error: f64,
    pub relative_frobenius_error: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RowBasisConfig {
    /// Shared prototype count for all matrices in this same-width family.
    pub codebook_size: usize,
    /// Deterministic k-means refinement passes.
    pub iterations: usize,
    /// Exact locations retained as INT8 residuals for every source row.
    pub residuals_per_row: usize,
    /// Reproducible offset for deterministic prototype initialization.
    pub seed: u64,
}

impl Default for RowBasisConfig {
    fn default() -> Self {
        Self {
            codebook_size: 32,
            iterations: 8,
            residuals_per_row: 4,
            seed: 0xA01_5A17,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RowBasisError {
    EmptyMatrixFamily,
    InvalidMatrixShape,
    DimensionOverflow,
    DimensionLimitExceeded,
    TooManyMatrices,
    TooManyRows,
    TooManyElements,
    IncompatibleMatrixWidths,
    InvalidConfig,
    ClusteringBudgetExceeded,
    NonFiniteValue,
    InvalidInput,
    InvalidMatrixIndex,
    InvalidEncodedState,
}

impl std::fmt::Display for RowBasisError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "AOI shared-row compression error: {self:?}")
    }
}

impl std::error::Error for RowBasisError {}

#[derive(Debug, Clone, PartialEq)]
struct QuantizedPrototype {
    values: Vec<i8>,
    scale: f32,
}

impl QuantizedPrototype {
    fn from_f32(values: &[f32]) -> Self {
        let maximum = values
            .iter()
            .map(|value| value.abs())
            .fold(0.0f32, f32::max);
        let scale = if maximum == 0.0 {
            1.0
        } else {
            (maximum / 127.0).max(f32::MIN_POSITIVE)
        };
        let quantized = values
            .iter()
            .map(|value| (value / scale).round().clamp(-127.0, 127.0) as i8)
            .collect();
        Self {
            values: quantized,
            scale,
        }
    }

    fn value(&self, column: usize) -> f32 {
        self.values[column] as f32 * self.scale
    }

    fn storage_bytes(&self) -> usize {
        self.values.len() + std::mem::size_of::<f32>()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SparseResidual {
    column: u16,
    value: i8,
}

#[derive(Debug, Clone, PartialEq)]
struct EncodedMatrix {
    rows: usize,
    cols: usize,
    row_codes: Vec<u16>,
    row_gains: Vec<f32>,
    residual_scales: Vec<f32>,
    residual_l2_norms: Vec<f32>,
    residual_offsets: Vec<u32>,
    residuals: Vec<SparseResidual>,
}

impl EncodedMatrix {
    fn storage_bytes(&self) -> usize {
        self.row_codes.len() * std::mem::size_of::<u16>()
            + self.row_gains.len() * std::mem::size_of::<f32>()
            + self.residual_scales.len() * std::mem::size_of::<f32>()
            + self.residual_l2_norms.len() * std::mem::size_of::<f32>()
            + self.residual_offsets.len() * std::mem::size_of::<u32>()
            + self.residuals.len() * (std::mem::size_of::<u16>() + std::mem::size_of::<i8>())
    }

    fn residual_count(&self) -> usize {
        self.residuals.len()
    }
}

/// One dictionary is shared by all matrices passed to the compressor.
/// The matrices must have the same output width; their row counts may differ.
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveProjection {
    pub output: Vec<f32>,
    pub requested_error_budget_l2: f64,
    pub skipped_residual_l2_upper_bound: f64,
    pub residual_rows_applied: usize,
    pub residual_macs_applied: usize,
    pub total_residual_macs: usize,
    pub priority_rows_ranked: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SharedRowBasisPack {
    cols: usize,
    prototypes: Vec<QuantizedPrototype>,
    matrices: Vec<EncodedMatrix>,
    source_rows: usize,
    source_elements: usize,
    config: RowBasisConfig,
}

impl SharedRowBasisPack {
    pub fn prototype_count(&self) -> usize {
        self.prototypes.len()
    }

    pub fn matrix_count(&self) -> usize {
        self.matrices.len()
    }

    pub fn input_width(&self, matrix_index: usize) -> Result<usize, RowBasisError> {
        self.matrices
            .get(matrix_index)
            .map(|matrix| matrix.rows)
            .ok_or(RowBasisError::InvalidMatrixIndex)
    }

    pub fn output_width(&self) -> usize {
        self.cols
    }

    pub fn source_rows(&self) -> usize {
        self.source_rows
    }

    pub fn source_elements(&self) -> usize {
        self.source_elements
    }

    pub fn residual_count(&self, matrix_index: usize) -> Result<usize, RowBasisError> {
        self.matrices
            .get(matrix_index)
            .map(EncodedMatrix::residual_count)
            .ok_or(RowBasisError::InvalidMatrixIndex)
    }

    /// Logical encoded bytes. Excludes Vec/allocator metadata and temporary
    /// training buffers; it is a format estimate, not a process RSS reading.
    pub fn storage_bytes(&self) -> usize {
        self.prototypes
            .iter()
            .map(QuantizedPrototype::storage_bytes)
            .sum::<usize>()
            + self
                .matrices
                .iter()
                .map(EncodedMatrix::storage_bytes)
                .sum::<usize>()
    }

    pub fn dense_source_bytes(&self) -> usize {
        self.source_elements * std::mem::size_of::<f32>()
    }

    pub fn storage_ratio_to_f32(&self) -> f64 {
        self.storage_bytes() as f64 / self.dense_source_bytes().max(1) as f64
    }

    /// Estimated logical bytes for the current per-matrix groupwise INT4
    /// baseline, including one FP32 scale per 32-row/output-column group.
    pub fn groupwise_int4_storage_bytes(&self, group_size: usize) -> Result<usize, RowBasisError> {
        if group_size == 0 {
            return Err(RowBasisError::InvalidConfig);
        }
        self.matrices.iter().try_fold(0usize, |total, matrix| {
            let groups = matrix.rows.div_ceil(group_size);
            let payload = matrix
                .rows
                .checked_mul(matrix.cols)
                .ok_or(RowBasisError::DimensionOverflow)?
                .div_ceil(2);
            let scales = groups
                .checked_mul(matrix.cols)
                .and_then(|count| count.checked_mul(std::mem::size_of::<f32>()))
                .ok_or(RowBasisError::DimensionOverflow)?;
            total
                .checked_add(payload)
                .and_then(|value| value.checked_add(scales))
                .ok_or(RowBasisError::DimensionOverflow)
        })
    }

    pub fn storage_ratio_to_groupwise_int4(&self, group_size: usize) -> Result<f64, RowBasisError> {
        let baseline = self.groupwise_int4_storage_bytes(group_size)?;
        Ok(self.storage_bytes() as f64 / baseline.max(1) as f64)
    }

    /// Estimated scalar multiply-accumulate count for one projection.
    /// This counts K prototype rows, one gain aggregation per source row,
    /// and one correction multiply per stored sparse residual. It excludes
    /// index/branch overhead and should not be mistaken for measured latency.
    pub fn estimated_macs(&self, matrix_index: usize) -> Result<usize, RowBasisError> {
        let matrix = self
            .matrices
            .get(matrix_index)
            .ok_or(RowBasisError::InvalidMatrixIndex)?;
        self.prototypes
            .len()
            .checked_mul(matrix.cols)
            .and_then(|value| value.checked_add(matrix.rows))
            .and_then(|value| value.checked_add(matrix.residual_count()))
            .ok_or(RowBasisError::DimensionOverflow)
    }

    pub fn dense_macs(&self, matrix_index: usize) -> Result<usize, RowBasisError> {
        let matrix = self
            .matrices
            .get(matrix_index)
            .ok_or(RowBasisError::InvalidMatrixIndex)?;
        matrix
            .rows
            .checked_mul(matrix.cols)
            .ok_or(RowBasisError::DimensionOverflow)
    }

    fn validate_projection<'a>(
        &'a self,
        matrix_index: usize,
        input: &[f32],
    ) -> Result<&'a EncodedMatrix, RowBasisError> {
        let matrix = self
            .matrices
            .get(matrix_index)
            .ok_or(RowBasisError::InvalidMatrixIndex)?;
        if input.len() != matrix.rows || input.iter().any(|value| !value.is_finite()) {
            return Err(RowBasisError::InvalidInput);
        }
        if self.prototypes.is_empty()
            || matrix.row_codes.len() != matrix.rows
            || matrix.row_gains.len() != matrix.rows
            || matrix.residual_scales.len() != matrix.rows
            || matrix.residual_l2_norms.len() != matrix.rows
            || matrix.residual_offsets.len() != matrix.rows + 1
            || matrix.residual_offsets[0] != 0
            || *matrix.residual_offsets.last().unwrap_or(&u32::MAX) as usize
                != matrix.residuals.len()
            || matrix
                .residual_offsets
                .windows(2)
                .any(|pair| pair[0] > pair[1])
            || matrix
                .residual_l2_norms
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(RowBasisError::InvalidEncodedState);
        }
        Ok(matrix)
    }

    fn project_shared_basis(
        &self,
        matrix: &EncodedMatrix,
        input: &[f32],
    ) -> Result<Vec<f32>, RowBasisError> {
        let mut aggregated = vec![0.0f32; self.prototypes.len()];
        for row in 0..matrix.rows {
            let code = matrix.row_codes[row] as usize;
            if code >= self.prototypes.len() {
                return Err(RowBasisError::InvalidEncodedState);
            }
            aggregated[code] += input[row] * matrix.row_gains[row];
        }

        let mut output = vec![0.0f32; self.cols];
        for (code, coefficient) in aggregated.iter().copied().enumerate() {
            if coefficient == 0.0 {
                continue;
            }
            let prototype = &self.prototypes[code];
            for (column, slot) in output.iter_mut().enumerate() {
                *slot += coefficient * prototype.value(column);
            }
        }
        Ok(output)
    }

    fn apply_residual_row(
        &self,
        matrix: &EncodedMatrix,
        row: usize,
        activation: f32,
        output: &mut [f32],
    ) -> Result<usize, RowBasisError> {
        let start = matrix.residual_offsets[row] as usize;
        let end = matrix.residual_offsets[row + 1] as usize;
        if end > matrix.residuals.len() || start > end {
            return Err(RowBasisError::InvalidEncodedState);
        }
        for residual in &matrix.residuals[start..end] {
            let column = residual.column as usize;
            if column >= self.cols {
                return Err(RowBasisError::InvalidEncodedState);
            }
            output[column] += activation * residual.value as f32 * matrix.residual_scales[row];
        }
        Ok(end - start)
    }

    /// Project without materializing the dense matrix. Every stored residual
    /// correction is applied; this is the full-accuracy reference for the
    /// adaptive residual-budget path.
    pub fn project(&self, matrix_index: usize, input: &[f32]) -> Result<Vec<f32>, RowBasisError> {
        let matrix = self.validate_projection(matrix_index, input)?;
        let mut output = self.project_shared_basis(matrix, input)?;
        for (row, activation) in input.iter().copied().enumerate() {
            if activation != 0.0 {
                self.apply_residual_row(matrix, row, activation, &mut output)?;
            }
        }
        if output.iter().any(|value| !value.is_finite()) {
            return Err(RowBasisError::NonFiniteValue);
        }
        Ok(output)
    }

    /// Apply only the residual rows needed to keep the omitted residual
    /// contribution below an absolute output-L2 error budget.
    ///
    /// The upper bound is sum_i |input_i| * ||residual_i||_2 over skipped rows,
    /// which follows from the triangle inequality. Row residual norms are
    /// stored rounded upward during offline compression. The result is
    /// bounded relative to the complete compressed representation, up to
    /// ordinary floating-point accumulation error.
    pub fn project_with_residual_budget(
        &self,
        matrix_index: usize,
        input: &[f32],
        max_error_budget_l2: f64,
    ) -> Result<AdaptiveProjection, RowBasisError> {
        if !max_error_budget_l2.is_finite() || max_error_budget_l2 < 0.0 {
            return Err(RowBasisError::InvalidInput);
        }
        let matrix = self.validate_projection(matrix_index, input)?;
        let mut output = self.project_shared_basis(matrix, input)?;

        // Fast paths avoid allocating and sorting priorities when the caller
        // requests every correction or when the entire residual bound already
        // fits the budget. These cases are common during exact evaluation and
        // aggressive approximation sweeps.
        let mut total_residual_bound = 0.0f64;
        for (activation, residual_norm) in input
            .iter()
            .copied()
            .zip(matrix.residual_l2_norms.iter().copied())
        {
            let bound = activation.abs() as f64 * residual_norm as f64;
            if !bound.is_finite() {
                return Err(RowBasisError::NonFiniteValue);
            }
            total_residual_bound += bound;
            if !total_residual_bound.is_finite() {
                return Err(RowBasisError::NonFiniteValue);
            }
        }

        let mut selected_rows = Vec::new();
        let apply_all_residual_rows = max_error_budget_l2 == 0.0;
        let skipped_residual_l2_upper_bound;
        let priority_rows_ranked;
        if apply_all_residual_rows {
            skipped_residual_l2_upper_bound = 0.0;
            priority_rows_ranked = 0;
        } else if total_residual_bound <= max_error_budget_l2 {
            skipped_residual_l2_upper_bound = total_residual_bound;
            priority_rows_ranked = 0;
        } else {
            selected_rows.resize(matrix.rows, false);
            let mut priorities = Vec::with_capacity(matrix.rows);
            for (row, activation) in input.iter().copied().enumerate() {
                let bound = activation.abs() as f64 * matrix.residual_l2_norms[row] as f64;
                if bound > 0.0 {
                    priorities.push((bound, row));
                }
            }
            priorities.sort_by(|left, right| {
                right
                    .0
                    .total_cmp(&left.0)
                    .then_with(|| left.1.cmp(&right.1))
            });

            // Suffix sums find the smallest high-impact prefix that leaves the
            // omitted residual contribution within the requested error budget.
            let mut suffix_bounds = vec![0.0f64; priorities.len() + 1];
            for index in (0..priorities.len()).rev() {
                suffix_bounds[index] = suffix_bounds[index + 1] + priorities[index].0;
            }
            let mut rows_to_apply = 0usize;
            while suffix_bounds[rows_to_apply] > max_error_budget_l2 {
                rows_to_apply += 1;
            }
            for (_, row) in priorities.iter().take(rows_to_apply) {
                selected_rows[*row] = true;
            }
            skipped_residual_l2_upper_bound = suffix_bounds[rows_to_apply];
            priority_rows_ranked = priorities.len();
        }
        let mut residual_rows_applied = 0usize;
        let mut residual_macs_applied = 0usize;
        // Apply in source-row order so a zero-budget result follows the same
        // floating-point accumulation order as the full reference projection.
        for (row, activation) in input.iter().copied().enumerate() {
            if (apply_all_residual_rows || selected_rows.get(row).copied().unwrap_or(false))
                && activation != 0.0
            {
                residual_macs_applied = residual_macs_applied
                    .checked_add(self.apply_residual_row(matrix, row, activation, &mut output)?)
                    .ok_or(RowBasisError::DimensionOverflow)?;
                residual_rows_applied += 1;
            }
        }
        if output.iter().any(|value| !value.is_finite()) {
            return Err(RowBasisError::NonFiniteValue);
        }

        Ok(AdaptiveProjection {
            output,
            requested_error_budget_l2: max_error_budget_l2,
            skipped_residual_l2_upper_bound,
            residual_rows_applied,
            residual_macs_applied,
            total_residual_macs: matrix.residual_count(),
            priority_rows_ranked,
        })
    }

    /// Reconstruct a dense matrix for offline diagnostics only.
    pub fn reconstruct(&self, matrix_index: usize) -> Result<DenseMatrix, RowBasisError> {
        let matrix = self
            .matrices
            .get(matrix_index)
            .ok_or(RowBasisError::InvalidMatrixIndex)?;
        if matrix.residual_offsets.len() != matrix.rows + 1 {
            return Err(RowBasisError::InvalidEncodedState);
        }
        let mut values = vec![0.0f32; matrix.rows * matrix.cols];
        for row in 0..matrix.rows {
            let prototype = self
                .prototypes
                .get(matrix.row_codes[row] as usize)
                .ok_or(RowBasisError::InvalidEncodedState)?;
            for column in 0..matrix.cols {
                values[row * matrix.cols + column] =
                    matrix.row_gains[row] * prototype.value(column);
            }
            let start = matrix.residual_offsets[row] as usize;
            let end = matrix.residual_offsets[row + 1] as usize;
            for residual in &matrix.residuals[start..end] {
                let column = residual.column as usize;
                if column >= matrix.cols {
                    return Err(RowBasisError::InvalidEncodedState);
                }
                values[row * matrix.cols + column] +=
                    residual.value as f32 * matrix.residual_scales[row];
            }
        }
        DenseMatrix::new(matrix.rows, matrix.cols, values)
    }

    pub fn config(&self) -> RowBasisConfig {
        self.config
    }
}

#[derive(Debug, Clone)]
struct TrainingRow {
    normalized: Vec<f32>,
}

/// Experimental cross-matrix shared-prototype aggregation with sparse residual
/// correction (SPARC). This is an AOI research candidate, not a novelty claim.
pub fn compress_shared_rows(
    matrices: &[DenseMatrix],
    config: RowBasisConfig,
) -> Result<SharedRowBasisPack, RowBasisError> {
    if matrices.is_empty() {
        return Err(RowBasisError::EmptyMatrixFamily);
    }
    if matrices.len() > MAX_MATRICES {
        return Err(RowBasisError::TooManyMatrices);
    }
    if config.codebook_size == 0
        || config.codebook_size > MAX_CODEBOOK_SIZE
        || config.iterations == 0
        || config.iterations > MAX_KMEANS_ITERATIONS
        || config.residuals_per_row > matrices[0].cols
    {
        return Err(RowBasisError::InvalidConfig);
    }

    let cols = matrices[0].cols;
    let mut total_rows = 0usize;
    let mut total_elements = 0usize;
    for matrix in matrices {
        if matrix.cols != cols {
            return Err(RowBasisError::IncompatibleMatrixWidths);
        }
        total_rows = total_rows
            .checked_add(matrix.rows)
            .ok_or(RowBasisError::DimensionOverflow)?;
        total_elements = total_elements
            .checked_add(matrix.values.len())
            .ok_or(RowBasisError::DimensionOverflow)?;
    }
    if total_rows > MAX_TOTAL_ROWS {
        return Err(RowBasisError::TooManyRows);
    }
    if total_elements > MAX_TOTAL_ELEMENTS {
        return Err(RowBasisError::TooManyElements);
    }

    let codebook_size = config.codebook_size.min(total_rows);
    let clustering_work = total_rows
        .checked_mul(codebook_size)
        .and_then(|value| value.checked_mul(cols))
        .and_then(|value| value.checked_mul(config.iterations))
        .ok_or(RowBasisError::DimensionOverflow)?;
    if clustering_work > MAX_CLUSTERING_WORK {
        return Err(RowBasisError::ClusteringBudgetExceeded);
    }

    let mut rows = Vec::with_capacity(total_rows);
    for matrix in matrices {
        for row_index in 0..matrix.rows {
            let source = &matrix.values[row_index * cols..(row_index + 1) * cols];
            let norm = source
                .iter()
                .map(|value| (*value as f64) * (*value as f64))
                .sum::<f64>()
                .sqrt() as f32;
            let normalized = if norm > f32::MIN_POSITIVE {
                source.iter().map(|value| *value / norm).collect()
            } else {
                vec![0.0; cols]
            };
            rows.push(TrainingRow { normalized });
        }
    }

    // Deterministic evenly spaced initialization avoids a non-reproducible
    // random dependency and provides coverage across the complete matrix family.
    let mut centroids = Vec::with_capacity(codebook_size);
    for code in 0..codebook_size {
        let evenly_spaced = code
            .checked_mul(total_rows)
            .ok_or(RowBasisError::DimensionOverflow)?
            / codebook_size;
        let seed_offset = (config.seed % total_rows as u64) as usize;
        let index = (evenly_spaced + seed_offset) % total_rows;
        centroids.push(rows[index].normalized.clone());
    }

    let mut assignments = vec![0usize; total_rows];
    for _ in 0..config.iterations {
        let mut sums = vec![vec![0.0f64; cols]; codebook_size];
        let mut counts = vec![0usize; codebook_size];

        for (row_index, row) in rows.iter().enumerate() {
            let mut best_code = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for (code, centroid) in centroids.iter().enumerate() {
                let score = row
                    .normalized
                    .iter()
                    .zip(centroid.iter())
                    .map(|(left, right)| left * right)
                    .sum::<f32>();
                if score > best_score {
                    best_score = score;
                    best_code = code;
                }
            }
            assignments[row_index] = best_code;
            counts[best_code] += 1;
            for (sum, value) in sums[best_code].iter_mut().zip(row.normalized.iter()) {
                *sum += *value as f64;
            }
        }

        for code in 0..codebook_size {
            if counts[code] == 0 {
                let replacement = code
                    .checked_mul(total_rows)
                    .ok_or(RowBasisError::DimensionOverflow)?
                    / codebook_size;
                centroids[code].clone_from(&rows[replacement].normalized);
                continue;
            }
            let mean: Vec<f32> = sums[code]
                .iter()
                .map(|sum| (*sum / counts[code] as f64) as f32)
                .collect();
            let norm = mean
                .iter()
                .map(|value| (*value as f64) * (*value as f64))
                .sum::<f64>()
                .sqrt() as f32;
            if norm > f32::MIN_POSITIVE {
                for (slot, value) in centroids[code].iter_mut().zip(mean.iter()) {
                    *slot = *value / norm;
                }
            } else {
                centroids[code].fill(0.0);
            }
        }
    }

    // Reassign after the final centroid update.
    for (row_index, row) in rows.iter().enumerate() {
        let mut best_code = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (code, centroid) in centroids.iter().enumerate() {
            let score = row
                .normalized
                .iter()
                .zip(centroid.iter())
                .map(|(left, right)| left * right)
                .sum::<f32>();
            if score > best_score {
                best_score = score;
                best_code = code;
            }
        }
        assignments[row_index] = best_code;
    }

    let prototypes: Vec<QuantizedPrototype> = centroids
        .iter()
        .map(|centroid| QuantizedPrototype::from_f32(centroid))
        .collect();

    let mut encoded: Vec<EncodedMatrix> = matrices
        .iter()
        .map(|matrix| EncodedMatrix {
            rows: matrix.rows,
            cols,
            row_codes: vec![0; matrix.rows],
            row_gains: vec![0.0; matrix.rows],
            residual_scales: vec![1.0; matrix.rows],
            residual_l2_norms: vec![0.0; matrix.rows],
            residual_offsets: vec![0; matrix.rows + 1],
            residuals: Vec::new(),
        })
        .collect();

    let mut assignments_by_matrix: Vec<Vec<usize>> = matrices
        .iter()
        .map(|matrix| vec![0usize; matrix.rows])
        .collect();
    let mut global_row_index = 0usize;
    for matrix_assignments in &mut assignments_by_matrix {
        for assignment in matrix_assignments {
            *assignment = assignments[global_row_index];
            global_row_index += 1;
        }
    }

    for (matrix_index, matrix) in matrices.iter().enumerate() {
        let target = &mut encoded[matrix_index];
        let mut residual_entries = Vec::new();
        for row_index in 0..matrix.rows {
            let residual_start = residual_entries.len();
            let code = assignments_by_matrix[matrix_index][row_index];
            let prototype = &prototypes[code];
            let source = &matrix.values[row_index * cols..(row_index + 1) * cols];
            let base: Vec<f32> = (0..cols).map(|column| prototype.value(column)).collect();
            let denominator = base.iter().map(|value| value * value).sum::<f32>();
            let gain = if denominator > f32::MIN_POSITIVE {
                source
                    .iter()
                    .zip(base.iter())
                    .map(|(weight, approximation)| weight * approximation)
                    .sum::<f32>()
                    / denominator
            } else {
                0.0
            };
            target.row_codes[row_index] = code as u16;
            target.row_gains[row_index] = gain;

            if config.residuals_per_row > 0 {
                let mut candidates: Vec<(usize, f32)> = source
                    .iter()
                    .zip(base.iter())
                    .enumerate()
                    .map(|(column, (weight, approximation))| {
                        (column, *weight - gain * approximation)
                    })
                    .collect();
                candidates.sort_by(|left, right| {
                    right
                        .1
                        .abs()
                        .total_cmp(&left.1.abs())
                        .then_with(|| left.0.cmp(&right.0))
                });
                candidates.truncate(config.residuals_per_row);
                let maximum = candidates
                    .iter()
                    .map(|(_, value)| value.abs())
                    .fold(0.0f32, f32::max);
                let scale = if maximum == 0.0 {
                    1.0
                } else {
                    (maximum / 127.0).max(f32::MIN_POSITIVE)
                };
                target.residual_scales[row_index] = scale;
                candidates.sort_by_key(|(column, _)| *column);
                for (column, value) in candidates {
                    if value == 0.0 {
                        continue;
                    }
                    residual_entries.push(SparseResidual {
                        column: column as u16,
                        value: (value / scale).round().clamp(-127.0, 127.0) as i8,
                    });
                }
            }
            let residual_squared_norm = residual_entries[residual_start..]
                .iter()
                .map(|residual| {
                    let value = residual.value as f64 * target.residual_scales[row_index] as f64;
                    value * value
                })
                .sum::<f64>();
            let exact_residual_norm = residual_squared_norm.sqrt();
            let rounded_norm = exact_residual_norm as f32;
            if !exact_residual_norm.is_finite() || !rounded_norm.is_finite() {
                return Err(RowBasisError::NonFiniteValue);
            }
            target.residual_l2_norms[row_index] = if (rounded_norm as f64) < exact_residual_norm {
                f32::from_bits(rounded_norm.to_bits() + 1)
            } else {
                rounded_norm
            };
            target.residual_offsets[row_index + 1] = u32::try_from(residual_entries.len())
                .map_err(|_| RowBasisError::DimensionOverflow)?;
        }
        target.residuals = residual_entries;
    }

    Ok(SharedRowBasisPack {
        cols,
        prototypes,
        matrices: encoded,
        source_rows: total_rows,
        source_elements: total_elements,
        config,
    })
}

/// Compare a candidate pack with its exact source matrices and the current
/// groupwise INT4 storage baseline. This report does not measure model quality
/// or energy consumption.
pub fn evaluate_shared_row_pack(
    family: &str,
    source_matrices: &[DenseMatrix],
    pack: &SharedRowBasisPack,
    int4_group_size: usize,
) -> Result<SharedRowBasisEvaluation, RowBasisError> {
    if family.trim().is_empty()
        || family.len() > 96
        || family.chars().any(char::is_control)
        || int4_group_size == 0
        || source_matrices.len() != pack.matrices.len()
        || source_matrices.is_empty()
    {
        return Err(RowBasisError::InvalidConfig);
    }

    let mut squared_error_sum = 0.0f64;
    let mut squared_source_sum = 0.0f64;
    let mut maximum_absolute_error = 0.0f64;
    let mut value_count = 0usize;
    let mut dense_macs = 0usize;
    let mut estimated_macs = 0usize;
    let mut residual_count = 0usize;

    for (matrix_index, source) in source_matrices.iter().enumerate() {
        let encoded = pack
            .matrices
            .get(matrix_index)
            .ok_or(RowBasisError::InvalidEncodedState)?;
        if source.rows != encoded.rows || source.cols != encoded.cols {
            return Err(RowBasisError::InvalidMatrixShape);
        }
        let reconstructed = pack.reconstruct(matrix_index)?;
        for (original, approximation) in source.values.iter().zip(reconstructed.values.iter()) {
            let difference = (*original as f64) - (*approximation as f64);
            let absolute = difference.abs();
            maximum_absolute_error = maximum_absolute_error.max(absolute);
            squared_error_sum += difference * difference;
            squared_source_sum += (*original as f64) * (*original as f64);
            value_count = value_count
                .checked_add(1)
                .ok_or(RowBasisError::DimensionOverflow)?;
        }
        dense_macs = dense_macs
            .checked_add(pack.dense_macs(matrix_index)?)
            .ok_or(RowBasisError::DimensionOverflow)?;
        estimated_macs = estimated_macs
            .checked_add(pack.estimated_macs(matrix_index)?)
            .ok_or(RowBasisError::DimensionOverflow)?;
        residual_count = residual_count
            .checked_add(encoded.residual_count())
            .ok_or(RowBasisError::DimensionOverflow)?;
    }

    let groupwise_int4_bytes = pack.groupwise_int4_storage_bytes(int4_group_size)?;
    let fp32_source_bytes = pack.dense_source_bytes();
    let shared_basis_bytes = pack.storage_bytes();
    let rms_reconstruction_error = if value_count == 0 {
        0.0
    } else {
        (squared_error_sum / value_count as f64).sqrt()
    };
    let relative_frobenius_error = if squared_source_sum > f64::MIN_POSITIVE {
        (squared_error_sum / squared_source_sum).sqrt()
    } else if squared_error_sum == 0.0 {
        0.0
    } else {
        return Err(RowBasisError::NonFiniteValue);
    };

    Ok(SharedRowBasisEvaluation {
        family: family.to_owned(),
        matrix_count: source_matrices.len(),
        total_rows: pack.source_rows,
        columns: pack.cols,
        prototype_count: pack.prototype_count(),
        residual_count,
        residual_density: residual_count as f64 / pack.source_elements.max(1) as f64,
        fp32_source_bytes,
        groupwise_int4_bytes,
        shared_basis_bytes,
        shared_basis_ratio_to_fp32: shared_basis_bytes as f64 / fp32_source_bytes.max(1) as f64,
        shared_basis_ratio_to_groupwise_int4: shared_basis_bytes as f64
            / groupwise_int4_bytes.max(1) as f64,
        dense_macs,
        estimated_shared_basis_macs: estimated_macs,
        estimated_macs_ratio_to_dense: estimated_macs as f64 / dense_macs.max(1) as f64,
        maximum_absolute_reconstruction_error: maximum_absolute_error,
        rms_reconstruction_error,
        relative_frobenius_error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_family() -> Vec<DenseMatrix> {
        let mut prototypes = Vec::new();
        for basis in 0..4 {
            let mut vector = vec![0.0f32; 64];
            vector[basis] = 1.0;
            prototypes.push(vector);
        }
        (0..4)
            .map(|matrix_index| {
                let mut values = Vec::new();
                for row in 0..32 {
                    let base = &prototypes[(row + matrix_index) % prototypes.len()];
                    let gain = 0.5 + ((row * 3 + matrix_index) % 7) as f32 * 0.1;
                    for (column, base_value) in base.iter().copied().enumerate() {
                        let correction = if column == 63 {
                            0.001 * (matrix_index + 1) as f32
                        } else {
                            0.0
                        };
                        values.push(gain * base_value + correction);
                    }
                }
                DenseMatrix::new(32, 64, values).unwrap()
            })
            .collect()
    }

    #[test]
    fn shared_dictionary_compresses_repeated_cross_matrix_rows() {
        let matrices = make_family();
        let config = RowBasisConfig {
            codebook_size: 4,
            iterations: 8,
            residuals_per_row: 1,
            seed: 7,
        };
        let packed = compress_shared_rows(&matrices, config).unwrap();
        assert_eq!(packed.matrix_count(), 4);
        assert_eq!(packed.prototype_count(), 4);
        assert!(packed.storage_bytes() < packed.dense_source_bytes());
        assert!(packed.storage_ratio_to_f32() < 0.1);
        assert!(packed.storage_bytes() < packed.groupwise_int4_storage_bytes(32).unwrap());
        assert!(packed.storage_ratio_to_groupwise_int4(32).unwrap() < 1.0);
        for (matrix_index, source) in matrices.iter().enumerate() {
            let reconstructed = packed.reconstruct(matrix_index).unwrap();
            let maximum_error = reconstructed
                .values()
                .iter()
                .zip(source.values().iter())
                .map(|(left, right)| (left - right).abs())
                .fold(0.0f32, f32::max);
            assert!(
                maximum_error < 0.01,
                "matrix {matrix_index}: {maximum_error}"
            );
        }
    }

    #[test]
    fn source_backed_evaluation_reports_error_storage_and_compute_tradeoffs() {
        let matrices = make_family();
        let pack = compress_shared_rows(
            &matrices,
            RowBasisConfig {
                codebook_size: 4,
                iterations: 8,
                residuals_per_row: 1,
                seed: 13,
            },
        )
        .unwrap();
        let report = evaluate_shared_row_pack("attention.query", &matrices, &pack, 32).unwrap();
        assert_eq!(report.family, "attention.query");
        assert_eq!(report.matrix_count, 4);
        assert_eq!(report.total_rows, 128);
        assert_eq!(report.columns, 64);
        assert_eq!(report.prototype_count, 4);
        assert_eq!(report.residual_count, 128);
        assert!(report.shared_basis_ratio_to_fp32 < 0.1);
        assert!(report.shared_basis_ratio_to_groupwise_int4 < 1.0);
        assert!(report.estimated_macs_ratio_to_dense < 1.0);
        assert!(report.maximum_absolute_reconstruction_error < 0.01);
        assert!(report.rms_reconstruction_error < 0.01);
        assert!(report.relative_frobenius_error < 0.01);
    }

    #[test]
    fn source_backed_evaluation_rejects_mismatched_source_shapes() {
        let matrices = make_family();
        let pack = compress_shared_rows(
            &matrices,
            RowBasisConfig {
                codebook_size: 4,
                iterations: 4,
                residuals_per_row: 1,
                seed: 17,
            },
        )
        .unwrap();
        let mut wrong_sources = matrices.clone();
        wrong_sources[0] = DenseMatrix::new(31, 64, vec![0.0; 31 * 64]).unwrap();
        let result = evaluate_shared_row_pack("attention.query", &wrong_sources, &pack, 32);
        assert_eq!(result, Err(RowBasisError::InvalidMatrixShape));
        assert_eq!(
            evaluate_shared_row_pack("", &matrices, &pack, 32),
            Err(RowBasisError::InvalidConfig)
        );
    }

    #[test]
    fn adaptive_residual_budget_bounds_output_difference_and_skips_work() {
        let matrices = make_family();
        let pack = compress_shared_rows(
            &matrices,
            RowBasisConfig {
                codebook_size: 4,
                iterations: 8,
                residuals_per_row: 1,
                seed: 19,
            },
        )
        .unwrap();
        let input = vec![1.0f32; matrices[0].rows()];
        let full = pack.project(0, &input).unwrap();
        let budget = 0.01f64;
        let adaptive = pack
            .project_with_residual_budget(0, &input, budget)
            .unwrap();
        let observed_error = adaptive
            .output
            .iter()
            .zip(full.iter())
            .map(|(left, right)| {
                let difference = (*left as f64) - (*right as f64);
                difference * difference
            })
            .sum::<f64>()
            .sqrt();

        assert!(adaptive.skipped_residual_l2_upper_bound <= budget);
        assert!(observed_error <= adaptive.skipped_residual_l2_upper_bound + 1.0e-5);
        assert!(observed_error <= budget + 1.0e-5);
        assert!(adaptive.residual_macs_applied < adaptive.total_residual_macs);
        assert!(adaptive.residual_rows_applied < matrices[0].rows());
        assert_eq!(adaptive.priority_rows_ranked, matrices[0].rows());
    }

    #[test]
    fn zero_residual_error_budget_matches_full_projection_exactly() {
        let matrices = make_family();
        let pack = compress_shared_rows(
            &matrices,
            RowBasisConfig {
                codebook_size: 4,
                iterations: 8,
                residuals_per_row: 1,
                seed: 29,
            },
        )
        .unwrap();
        let input: Vec<f32> = (0..32).map(|index| (index as f32 + 1.0) / 32.0).collect();
        let full = pack.project(2, &input).unwrap();
        let exact = pack.project_with_residual_budget(2, &input, 0.0).unwrap();
        assert_eq!(exact.output, full);
        assert_eq!(exact.skipped_residual_l2_upper_bound, 0.0);
        assert_eq!(exact.residual_macs_applied, exact.total_residual_macs);
        assert_eq!(exact.priority_rows_ranked, 0);
    }

    #[test]
    fn budget_above_total_residual_bound_skips_sorting_and_all_corrections() {
        let matrices = make_family();
        let pack = compress_shared_rows(
            &matrices,
            RowBasisConfig {
                codebook_size: 4,
                iterations: 8,
                residuals_per_row: 1,
                seed: 37,
            },
        )
        .unwrap();
        let input = vec![1.0f32; matrices[0].rows()];
        let expected_bound = pack.matrices[0]
            .residual_l2_norms
            .iter()
            .map(|norm| *norm as f64)
            .sum::<f64>();
        let adaptive = pack
            .project_with_residual_budget(0, &input, f64::MAX)
            .unwrap();
        assert_eq!(adaptive.priority_rows_ranked, 0);
        assert_eq!(adaptive.residual_rows_applied, 0);
        assert_eq!(adaptive.residual_macs_applied, 0);
        assert_eq!(adaptive.skipped_residual_l2_upper_bound, expected_bound);
    }

    #[test]
    fn adaptive_residual_budget_rejects_negative_or_non_finite_values() {
        let matrices = make_family();
        let pack = compress_shared_rows(
            &matrices,
            RowBasisConfig {
                codebook_size: 4,
                iterations: 2,
                residuals_per_row: 1,
                seed: 31,
            },
        )
        .unwrap();
        let input = vec![0.5; matrices[0].rows()];
        assert_eq!(
            pack.project_with_residual_budget(0, &input, -0.1),
            Err(RowBasisError::InvalidInput)
        );
        assert_eq!(
            pack.project_with_residual_budget(0, &input, f64::NAN),
            Err(RowBasisError::InvalidInput)
        );
    }

    #[test]
    fn aggregated_projection_matches_dense_projection_when_residuals_cover_error() {
        let matrices = make_family();
        let packed = compress_shared_rows(
            &matrices,
            RowBasisConfig {
                codebook_size: 4,
                iterations: 8,
                residuals_per_row: 1,
                seed: 9,
            },
        )
        .unwrap();
        let input: Vec<f32> = (0..32).map(|index| (index as f32 - 13.0) / 17.0).collect();
        for (index, matrix) in matrices.iter().enumerate() {
            let expected = matrix.project(&input).unwrap();
            let actual = packed.project(index, &input).unwrap();
            let maximum_error = expected
                .iter()
                .zip(actual.iter())
                .map(|(left, right)| (left - right).abs())
                .fold(0.0f32, f32::max);
            assert!(maximum_error < 0.01, "matrix {index}: {maximum_error}");
            assert!(packed.estimated_macs(index).unwrap() < packed.dense_macs(index).unwrap());
        }
    }

    #[test]
    fn compressed_pack_is_deterministic_for_a_fixed_seed_and_config() {
        let matrices = make_family();
        let config = RowBasisConfig {
            codebook_size: 4,
            iterations: 8,
            residuals_per_row: 1,
            seed: 11,
        };
        let left = compress_shared_rows(&matrices, config).unwrap();
        let right = compress_shared_rows(&matrices, config).unwrap();
        assert_eq!(left, right);
    }

    #[test]
    fn invalid_family_shapes_and_non_finite_values_fail_closed() {
        let first = DenseMatrix::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        let second = DenseMatrix::new(2, 3, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).unwrap();
        assert_eq!(
            compress_shared_rows(
                &[first.clone(), second],
                RowBasisConfig {
                    residuals_per_row: 1,
                    ..RowBasisConfig::default()
                }
            ),
            Err(RowBasisError::IncompatibleMatrixWidths)
        );
        assert_eq!(
            DenseMatrix::new(1, 2, vec![1.0, f32::NAN]),
            Err(RowBasisError::NonFiniteValue)
        );
        assert_eq!(
            compress_shared_rows(
                &[first],
                RowBasisConfig {
                    codebook_size: 0,
                    ..RowBasisConfig::default()
                }
            ),
            Err(RowBasisError::InvalidConfig)
        );
    }

    #[test]
    fn zero_rows_and_zero_residual_budgets_are_supported() {
        let zero = DenseMatrix::new(2, 4, vec![0.0; 8]).unwrap();
        let identity =
            DenseMatrix::new(2, 4, vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap();
        let packed = compress_shared_rows(
            &[zero, identity],
            RowBasisConfig {
                codebook_size: 2,
                iterations: 2,
                residuals_per_row: 0,
                seed: 1,
            },
        )
        .unwrap();
        let output = packed.project(0, &[2.0, -3.0]).unwrap();
        assert_eq!(output, vec![0.0; 4]);
        assert_eq!(packed.residual_count(0).unwrap(), 0);
    }

    #[test]
    fn resource_limits_reject_excessive_clustering_work() {
        let matrix = DenseMatrix::new(1024, 1024, vec![0.0; 1024 * 1024]).unwrap();
        let result = compress_shared_rows(
            &[matrix],
            RowBasisConfig {
                codebook_size: 256,
                iterations: 32,
                residuals_per_row: 0,
                seed: 1,
            },
        );
        assert_eq!(result, Err(RowBasisError::ClusteringBudgetExceeded));
    }
}
