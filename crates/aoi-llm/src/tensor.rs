use std::collections::HashSet;
use std::sync::{Arc, Mutex};

#[derive(Clone)]
pub struct Tensor(Arc<Mutex<Node>>);

struct Node {
    data: Vec<f32>,
    grad: Vec<f32>,
    rows: usize,
    cols: usize,
    parents: Vec<Tensor>,
    op: Op,
}

#[derive(Clone)]
enum Op {
    Leaf,
    Add,
    Mul,
    MatMul,
    Transpose,
    Embedding(Vec<usize>),
    SliceCols {
        start: usize,
        end: usize,
    },
    ConcatCols {
        left_cols: usize,
    },
    CausalSoftmax,
    RmsNorm {
        epsilon: f32,
    },
    Silu,
    Rope {
        start_position: usize,
    },
    CrossEntropy {
        targets: Vec<usize>,
    },
    MaskedCrossEntropy {
        targets: Vec<usize>,
        mask: Vec<bool>,
        active_rows: usize,
    },
    Scale(f32),
}

impl Tensor {
    pub fn leaf(data: Vec<f32>, rows: usize, cols: usize) -> Result<Self, String> {
        if rows == 0 || cols == 0 || data.len() != rows.saturating_mul(cols) {
            return Err("invalid tensor dimensions".into());
        }
        if data.iter().any(|value| !value.is_finite()) {
            return Err("tensor contains non-finite values".into());
        }
        let len = data.len();
        Ok(Self(Arc::new(Mutex::new(Node {
            data,
            grad: vec![0.0; len],
            rows,
            cols,
            parents: Vec::new(),
            op: Op::Leaf,
        }))))
    }

    fn operation(
        data: Vec<f32>,
        rows: usize,
        cols: usize,
        parents: Vec<Tensor>,
        op: Op,
    ) -> Result<Self, String> {
        if rows == 0 || cols == 0 || data.len() != rows.saturating_mul(cols) {
            return Err("invalid operation output dimensions".into());
        }
        if data.iter().any(|value| !value.is_finite()) {
            return Err("operation produced non-finite values".into());
        }
        let len = data.len();
        Ok(Self(Arc::new(Mutex::new(Node {
            data,
            grad: vec![0.0; len],
            rows,
            cols,
            parents,
            op,
        }))))
    }

    pub fn rows(&self) -> usize {
        self.0.lock().expect("tensor lock poisoned").rows
    }

    pub fn cols(&self) -> usize {
        self.0.lock().expect("tensor lock poisoned").cols
    }

    pub fn data(&self) -> Vec<f32> {
        self.0.lock().expect("tensor lock poisoned").data.clone()
    }

    pub fn grad(&self) -> Vec<f32> {
        self.0.lock().expect("tensor lock poisoned").grad.clone()
    }

    pub fn set_data(&self, values: &[f32]) -> Result<(), String> {
        let mut node = self.0.lock().expect("tensor lock poisoned");
        if !matches!(&node.op, Op::Leaf) || node.data.len() != values.len() {
            return Err("only compatible leaf tensors can be updated".into());
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err("parameter update contains non-finite values".into());
        }
        node.data.copy_from_slice(values);
        Ok(())
    }

    pub fn zero_grad(&self) {
        self.0.lock().expect("tensor lock poisoned").grad.fill(0.0);
    }

    pub fn add(&self, other: &Tensor) -> Result<Tensor, String> {
        self.ensure_same_shape(other)?;
        let left = self.data();
        let right = other.data();
        let data = left.iter().zip(right.iter()).map(|(a, b)| a + b).collect();
        Self::operation(
            data,
            self.rows(),
            self.cols(),
            vec![self.clone(), other.clone()],
            Op::Add,
        )
    }

    pub fn mul(&self, other: &Tensor) -> Result<Tensor, String> {
        self.ensure_same_shape(other)?;
        let left = self.data();
        let right = other.data();
        let data = left.iter().zip(right.iter()).map(|(a, b)| a * b).collect();
        Self::operation(
            data,
            self.rows(),
            self.cols(),
            vec![self.clone(), other.clone()],
            Op::Mul,
        )
    }

    pub fn scale(&self, factor: f32) -> Result<Tensor, String> {
        if !factor.is_finite() {
            return Err("scale must be finite".into());
        }
        let data = self
            .data()
            .into_iter()
            .map(|value| value * factor)
            .collect();
        Self::operation(
            data,
            self.rows(),
            self.cols(),
            vec![self.clone()],
            Op::Scale(factor),
        )
    }

    pub fn matmul(&self, other: &Tensor) -> Result<Tensor, String> {
        let (m, k) = (self.rows(), self.cols());
        let (other_rows, n) = (other.rows(), other.cols());
        if k != other_rows {
            return Err("matrix multiplication dimension mismatch".into());
        }
        let a = self.data();
        let b = other.data();
        let mut out = vec![0.0; m * n];
        for i in 0..m {
            for p in 0..k {
                let av = a[i * k + p];
                for j in 0..n {
                    out[i * n + j] += av * b[p * n + j];
                }
            }
        }
        Self::operation(out, m, n, vec![self.clone(), other.clone()], Op::MatMul)
    }

    pub fn transpose(&self) -> Result<Tensor, String> {
        let (rows, cols) = (self.rows(), self.cols());
        let data = self.data();
        let mut out = vec![0.0; data.len()];
        for r in 0..rows {
            for c in 0..cols {
                out[c * rows + r] = data[r * cols + c];
            }
        }
        Self::operation(out, cols, rows, vec![self.clone()], Op::Transpose)
    }

    pub fn embedding(ids: &[usize], weights: &Tensor) -> Result<Tensor, String> {
        if ids.is_empty() || ids.iter().any(|id| *id >= weights.rows()) {
            return Err("embedding token id is outside the vocabulary".into());
        }
        let vocab = weights.data();
        let dim = weights.cols();
        let mut out = Vec::with_capacity(ids.len() * dim);
        for id in ids {
            out.extend_from_slice(&vocab[id * dim..(id + 1) * dim]);
        }
        Self::operation(
            out,
            ids.len(),
            dim,
            vec![weights.clone()],
            Op::Embedding(ids.to_vec()),
        )
    }

    pub fn slice_cols(&self, start: usize, end: usize) -> Result<Tensor, String> {
        let (rows, cols) = (self.rows(), self.cols());
        if start >= end || end > cols {
            return Err("invalid column slice".into());
        }
        let source = self.data();
        let width = end - start;
        let mut out = Vec::with_capacity(rows * width);
        for row in 0..rows {
            out.extend_from_slice(&source[row * cols + start..row * cols + end]);
        }
        Self::operation(
            out,
            rows,
            width,
            vec![self.clone()],
            Op::SliceCols { start, end },
        )
    }

    pub fn concat_cols(left: &Tensor, right: &Tensor) -> Result<Tensor, String> {
        if left.rows() != right.rows() {
            return Err("column concatenation row mismatch".into());
        }
        let (rows, left_cols, right_cols) = (left.rows(), left.cols(), right.cols());
        let a = left.data();
        let b = right.data();
        let mut out = Vec::with_capacity(rows * (left_cols + right_cols));
        for row in 0..rows {
            out.extend_from_slice(&a[row * left_cols..(row + 1) * left_cols]);
            out.extend_from_slice(&b[row * right_cols..(row + 1) * right_cols]);
        }
        Self::operation(
            out,
            rows,
            left_cols + right_cols,
            vec![left.clone(), right.clone()],
            Op::ConcatCols { left_cols },
        )
    }

    pub fn causal_softmax(&self) -> Result<Tensor, String> {
        let (rows, cols) = (self.rows(), self.cols());
        if rows != cols {
            return Err("causal attention scores must be square".into());
        }
        let source = self.data();
        let mut out = vec![0.0; source.len()];
        for row in 0..rows {
            let row_start = row * cols;
            let maximum = source[row_start..row_start + row + 1]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut denominator = 0.0f32;
            for col in 0..=row {
                let value = (source[row_start + col] - maximum).exp();
                out[row_start + col] = value;
                denominator += value;
            }
            if !denominator.is_finite() || denominator <= 0.0 {
                return Err("attention softmax normalization failed".into());
            }
            for col in 0..=row {
                out[row_start + col] /= denominator;
            }
        }
        Self::operation(out, rows, cols, vec![self.clone()], Op::CausalSoftmax)
    }

    pub fn rms_norm(&self, weight: &Tensor, epsilon: f32) -> Result<Tensor, String> {
        let (rows, cols) = (self.rows(), self.cols());
        if weight.rows() != 1 || weight.cols() != cols || epsilon <= 0.0 || !epsilon.is_finite() {
            return Err("RMSNorm parameter shape or epsilon is invalid".into());
        }
        let x = self.data();
        let gamma = weight.data();
        let mut out = vec![0.0; x.len()];
        for row in 0..rows {
            let base = row * cols;
            let mean_square = x[base..base + cols]
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                / cols as f32;
            let inverse = 1.0 / (mean_square + epsilon).sqrt();
            for col in 0..cols {
                out[base + col] = x[base + col] * inverse * gamma[col];
            }
        }
        Self::operation(
            out,
            rows,
            cols,
            vec![self.clone(), weight.clone()],
            Op::RmsNorm { epsilon },
        )
    }

    pub fn silu(&self) -> Result<Tensor, String> {
        let data = self.data();
        let out = data
            .iter()
            .map(|value| {
                let sigmoid = 1.0 / (1.0 + (-value).exp());
                value * sigmoid
            })
            .collect();
        Self::operation(out, self.rows(), self.cols(), vec![self.clone()], Op::Silu)
    }

    pub fn rope(&self, start_position: usize) -> Result<Tensor, String> {
        let (rows, cols) = (self.rows(), self.cols());
        if cols % 2 != 0 {
            return Err("RoPE feature dimension must be even".into());
        }
        let input = self.data();
        let mut out = vec![0.0; input.len()];
        let half = cols / 2;
        for row in 0..rows {
            let position = start_position + row;
            for pair in 0..half {
                let frequency = 1.0 / 10000.0f32.powf((2 * pair) as f32 / cols as f32);
                let angle = position as f32 * frequency;
                let (sin, cos) = angle.sin_cos();
                let even = input[row * cols + pair * 2];
                let odd = input[row * cols + pair * 2 + 1];
                out[row * cols + pair * 2] = even * cos - odd * sin;
                out[row * cols + pair * 2 + 1] = even * sin + odd * cos;
            }
        }
        Self::operation(
            out,
            rows,
            cols,
            vec![self.clone()],
            Op::Rope { start_position },
        )
    }

    pub fn cross_entropy(logits: &Tensor, targets: &[usize]) -> Result<Tensor, String> {
        let (rows, vocab) = (logits.rows(), logits.cols());
        if targets.len() != rows || targets.iter().any(|target| *target >= vocab) {
            return Err("cross entropy target shape or id is invalid".into());
        }
        let values = logits.data();
        let mut loss = 0.0f32;
        for row in 0..rows {
            let start = row * vocab;
            let maximum = values[start..start + vocab]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let sum = values[start..start + vocab]
                .iter()
                .map(|value| (*value - maximum).exp())
                .sum::<f32>();
            let log_partition = maximum + sum.ln();
            loss += log_partition - values[start + targets[row]];
        }
        loss /= rows as f32;
        Self::operation(
            vec![loss],
            1,
            1,
            vec![logits.clone()],
            Op::CrossEntropy {
                targets: targets.to_vec(),
            },
        )
    }

    /// Cross entropy over selected sequence positions. Unselected prompt tokens
    /// contribute neither to loss nor gradients, enabling assistant-only SFT.
    pub fn masked_cross_entropy(
        logits: &Tensor,
        targets: &[usize],
        mask: &[bool],
    ) -> Result<Tensor, String> {
        let (rows, vocab) = (logits.rows(), logits.cols());
        if targets.len() != rows
            || mask.len() != rows
            || targets.iter().any(|target| *target >= vocab)
        {
            return Err("masked cross entropy target or mask shape is invalid".into());
        }
        let active_rows = mask.iter().filter(|active| **active).count();
        if active_rows == 0 {
            return Err("masked cross entropy requires at least one supervised token".into());
        }
        let values = logits.data();
        let mut loss = 0.0f32;
        for row in 0..rows {
            if !mask[row] {
                continue;
            }
            let start = row * vocab;
            let maximum = values[start..start + vocab]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let sum = values[start..start + vocab]
                .iter()
                .map(|value| (*value - maximum).exp())
                .sum::<f32>();
            loss += maximum + sum.ln() - values[start + targets[row]];
        }
        loss /= active_rows as f32;
        Self::operation(
            vec![loss],
            1,
            1,
            vec![logits.clone()],
            Op::MaskedCrossEntropy {
                targets: targets.to_vec(),
                mask: mask.to_vec(),
                active_rows,
            },
        )
    }

    fn ensure_same_shape(&self, other: &Tensor) -> Result<(), String> {
        if self.rows() != other.rows() || self.cols() != other.cols() {
            Err("tensor shape mismatch".into())
        } else {
            Ok(())
        }
    }

    pub fn backward(&self) -> Result<(), String> {
        let mut order = Vec::new();
        let mut visited = HashSet::new();
        Self::topological_visit(self, &mut visited, &mut order);
        for tensor in &order {
            tensor
                .0
                .lock()
                .expect("tensor lock poisoned")
                .grad
                .fill(0.0);
        }
        {
            let mut root = self.0.lock().expect("tensor lock poisoned");
            if root.grad.len() != 1 {
                return Err("backward root must be scalar".into());
            }
            root.grad[0] = 1.0;
        }
        for tensor in order.iter().rev() {
            tensor.backward_one()?;
        }
        Ok(())
    }

    fn topological_visit(tensor: &Tensor, visited: &mut HashSet<usize>, order: &mut Vec<Tensor>) {
        let identity = Arc::as_ptr(&tensor.0) as usize;
        if !visited.insert(identity) {
            return;
        }
        let parents = tensor
            .0
            .lock()
            .expect("tensor lock poisoned")
            .parents
            .clone();
        for parent in &parents {
            Self::topological_visit(parent, visited, order);
        }
        order.push(tensor.clone());
    }

    fn backward_one(&self) -> Result<(), String> {
        let (data, grad, rows, cols, parents, op) = {
            let node = self.0.lock().expect("tensor lock poisoned");
            (
                node.data.clone(),
                node.grad.clone(),
                node.rows,
                node.cols,
                node.parents.clone(),
                node.op.clone(),
            )
        };
        if matches!(&op, Op::Leaf) {
            return Ok(());
        }
        match op {
            Op::Leaf => {}
            Op::Add => {
                accumulate(&parents[0], &grad);
                accumulate(&parents[1], &grad);
            }
            Op::Mul => {
                let a = parents[0].data();
                let b = parents[1].data();
                let ga: Vec<f32> = grad.iter().zip(b.iter()).map(|(g, v)| g * v).collect();
                let gb: Vec<f32> = grad.iter().zip(a.iter()).map(|(g, v)| g * v).collect();
                accumulate(&parents[0], &ga);
                accumulate(&parents[1], &gb);
            }
            Op::Scale(factor) => {
                let scaled: Vec<f32> = grad.iter().map(|value| value * factor).collect();
                accumulate(&parents[0], &scaled);
            }
            Op::MatMul => {
                let a = parents[0].data();
                let b = parents[1].data();
                let (m, k, n) = (parents[0].rows(), parents[0].cols(), parents[1].cols());
                let mut ga = vec![0.0; m * k];
                let mut gb = vec![0.0; k * n];
                for i in 0..m {
                    for p in 0..k {
                        for j in 0..n {
                            let g = grad[i * n + j];
                            ga[i * k + p] += g * b[p * n + j];
                            gb[p * n + j] += a[i * k + p] * g;
                        }
                    }
                }
                accumulate(&parents[0], &ga);
                accumulate(&parents[1], &gb);
            }
            Op::Transpose => {
                let mut source = vec![0.0; grad.len()];
                for r in 0..cols {
                    for c in 0..rows {
                        source[r * rows + c] = grad[c * cols + r];
                    }
                }
                accumulate(&parents[0], &source);
            }
            Op::Embedding(ids) => {
                let dim = parents[0].cols();
                let vocab_rows = parents[0].rows();
                let mut weight_grad = vec![0.0; vocab_rows * dim];
                for (row, id) in ids.iter().enumerate() {
                    for col in 0..dim {
                        weight_grad[id * dim + col] += grad[row * dim + col];
                    }
                }
                accumulate(&parents[0], &weight_grad);
            }
            Op::SliceCols { start, end } => {
                let source_cols = parents[0].cols();
                let width = end - start;
                let mut source = vec![0.0; parents[0].rows() * source_cols];
                for row in 0..rows {
                    source[row * source_cols + start..row * source_cols + end]
                        .copy_from_slice(&grad[row * width..(row + 1) * width]);
                }
                accumulate(&parents[0], &source);
            }
            Op::ConcatCols { left_cols } => {
                let right_cols = parents[1].cols();
                let mut left_grad = vec![0.0; rows * left_cols];
                let mut right_grad = vec![0.0; rows * right_cols];
                for row in 0..rows {
                    let base = row * cols;
                    left_grad[row * left_cols..(row + 1) * left_cols]
                        .copy_from_slice(&grad[base..base + left_cols]);
                    right_grad[row * right_cols..(row + 1) * right_cols]
                        .copy_from_slice(&grad[base + left_cols..base + cols]);
                }
                accumulate(&parents[0], &left_grad);
                accumulate(&parents[1], &right_grad);
            }
            Op::CausalSoftmax => {
                let mut input_grad = vec![0.0; grad.len()];
                for row in 0..rows {
                    let base = row * cols;
                    let dot = (0..=row)
                        .map(|col| grad[base + col] * data[base + col])
                        .sum::<f32>();
                    for col in 0..=row {
                        input_grad[base + col] = data[base + col] * (grad[base + col] - dot);
                    }
                }
                accumulate(&parents[0], &input_grad);
            }
            Op::RmsNorm { epsilon } => {
                let input = parents[0].data();
                let gamma = parents[1].data();
                let mut input_grad = vec![0.0; input.len()];
                let mut gamma_grad = vec![0.0; gamma.len()];
                for row in 0..rows {
                    let base = row * cols;
                    let mean_square = input[base..base + cols]
                        .iter()
                        .map(|value| value * value)
                        .sum::<f32>()
                        / cols as f32;
                    let inverse = 1.0 / (mean_square + epsilon).sqrt();
                    let projection = (0..cols)
                        .map(|col| grad[base + col] * gamma[col] * input[base + col])
                        .sum::<f32>();
                    for col in 0..cols {
                        let direct = grad[base + col] * gamma[col] * inverse;
                        let correction =
                            input[base + col] * inverse.powi(3) * projection / cols as f32;
                        input_grad[base + col] += direct - correction;
                        gamma_grad[col] += grad[base + col] * input[base + col] * inverse;
                    }
                }
                accumulate(&parents[0], &input_grad);
                accumulate(&parents[1], &gamma_grad);
            }
            Op::Silu => {
                let input = parents[0].data();
                let input_grad: Vec<f32> = input
                    .iter()
                    .zip(grad.iter())
                    .map(|(value, g)| {
                        let sigmoid = 1.0 / (1.0 + (-value).exp());
                        g * (sigmoid + value * sigmoid * (1.0 - sigmoid))
                    })
                    .collect();
                accumulate(&parents[0], &input_grad);
            }
            Op::Rope { start_position } => {
                let mut input_grad = vec![0.0; grad.len()];
                let half = cols / 2;
                for row in 0..rows {
                    let position = start_position + row;
                    for pair in 0..half {
                        let frequency = 1.0 / 10000.0f32.powf((2 * pair) as f32 / cols as f32);
                        let angle = position as f32 * frequency;
                        let (sin, cos) = angle.sin_cos();
                        let ge = grad[row * cols + pair * 2];
                        let go = grad[row * cols + pair * 2 + 1];
                        input_grad[row * cols + pair * 2] = ge * cos + go * sin;
                        input_grad[row * cols + pair * 2 + 1] = -ge * sin + go * cos;
                    }
                }
                accumulate(&parents[0], &input_grad);
            }
            Op::CrossEntropy { targets } => {
                let vocab = parents[0].cols();
                let logits_rows = parents[0].rows();
                let output_gradient = grad[0];
                let logits = parents[0].data();
                let mut logits_grad = vec![0.0; logits_rows * vocab];
                for (row, target) in targets.iter().enumerate() {
                    let base = row * vocab;
                    let maximum = logits[base..base + vocab]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    let denominator = logits[base..base + vocab]
                        .iter()
                        .map(|value| (*value - maximum).exp())
                        .sum::<f32>();
                    for col in 0..vocab {
                        let probability = (logits[base + col] - maximum).exp() / denominator;
                        logits_grad[base + col] = output_gradient
                            * (probability - if col == *target { 1.0 } else { 0.0 })
                            / logits_rows as f32;
                    }
                }
                accumulate(&parents[0], &logits_grad);
            }
            Op::MaskedCrossEntropy {
                targets,
                mask,
                active_rows,
            } => {
                let vocab = parents[0].cols();
                let logits_rows = parents[0].rows();
                let output_gradient = grad[0];
                let logits = parents[0].data();
                let mut logits_grad = vec![0.0; logits_rows * vocab];
                for (row, target) in targets.iter().enumerate() {
                    if !mask[row] {
                        continue;
                    }
                    let base = row * vocab;
                    let maximum = logits[base..base + vocab]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    let denominator = logits[base..base + vocab]
                        .iter()
                        .map(|value| (*value - maximum).exp())
                        .sum::<f32>();
                    for col in 0..vocab {
                        let probability = (logits[base + col] - maximum).exp() / denominator;
                        logits_grad[base + col] = output_gradient
                            * (probability - if col == *target { 1.0 } else { 0.0 })
                            / active_rows as f32;
                    }
                }
                accumulate(&parents[0], &logits_grad);
            }
        }
        Ok(())
    }
}

fn accumulate(parent: &Tensor, gradient: &[f32]) {
    let mut node = parent.0.lock().expect("tensor lock poisoned");
    debug_assert_eq!(node.grad.len(), gradient.len());
    for (target, value) in node.grad.iter_mut().zip(gradient.iter()) {
        *target += value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_softmax_uses_only_current_and_previous_positions() {
        let scores = Tensor::leaf(vec![2.0, 100.0, 0.0, 1.0], 2, 2).unwrap();
        let probabilities = scores.causal_softmax().unwrap().data();
        assert_eq!(probabilities[0], 1.0);
        assert_eq!(probabilities[1], 0.0);
        assert!((probabilities[2] + probabilities[3] - 1.0).abs() < 1.0e-6);
        assert!(probabilities[2] > 0.0 && probabilities[3] > 0.0);
    }

    #[test]
    fn masked_cross_entropy_ignores_prompt_rows_and_gradients() {
        let logits = Tensor::leaf(vec![2.0, 0.0, 0.0, 2.0], 2, 2).unwrap();
        let loss = Tensor::masked_cross_entropy(&logits, &[0, 0], &[true, false]).unwrap();
        loss.backward().unwrap();
        let gradient = logits.grad();
        assert!(gradient[0] < 0.0 && gradient[1] > 0.0);
        assert_eq!(gradient[2], 0.0);
        assert_eq!(gradient[3], 0.0);
        assert!(Tensor::masked_cross_entropy(&logits, &[0, 0], &[false, false]).is_err());
    }

    #[test]
    fn transpose_backward_maps_rectangular_matrix_gradients_correctly() {
        let input = Tensor::leaf(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3).unwrap();
        let transposed = input.transpose().unwrap();
        let loss = Tensor::cross_entropy(&transposed, &[0, 1, 0]).unwrap();
        loss.backward().unwrap();
        let gradient = input.grad();
        assert_eq!(gradient.len(), 6);
        assert!(gradient[0] < 0.0);
        assert!(gradient[1] > 0.0);
        assert!(gradient[2] < 0.0);
        assert!(gradient[3] > 0.0);
        assert!(gradient[4] < 0.0);
        assert!(gradient[5] > 0.0);
    }
}
