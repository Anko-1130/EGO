# AOI Shared-Row Compression Research (SPARC working label)

Status: experimental research implementation. The shared-row forward path is available for FP32 checkpoints through `aoi-train benchmark-shared-row-forward`. It is not the production inference backend, is not an autoregressive decode benchmark, and has not yet been validated on a representative large pretrained checkpoint.

## Research objective

Reduce the memory footprint and matrix-projection work of AOI's Transformer while preserving task quality. File size, estimated multiply-accumulate counts (MACs), measured latency, and measured energy are separate outcomes and must never be conflated.

## Current algorithm

The current implementation builds one shared prototype dictionary for each same-role projection family across Transformer layers: attention Q, K, V, attention output, FFN gate, FFN up, and FFN down.

A source row is represented approximately as:

`W_i ≈ g_i q[c_i] + r_i`

where `q[c_i]` is an INT8 shared prototype row, `g_i` is a per-row gain, and `r_i` is a sparse INT8 correction with a scale. For input `x`, the projection is computed by aggregating `x[i] * g_i` for rows assigned to each prototype, projecting those aggregates through the shared prototypes, and adding selected sparse corrections.

### Adaptive residual omission

For each row, the encoder stores an upward-rounded L2 upper estimate for its quantized residual. If residual row `i` is omitted, its contribution to the local projection error is bounded by `|x_i| * ||r_i||_2`. By the triangle inequality, for omitted set `S`:

`||Σ_{i∈S} x_i r_i||_2 ≤ Σ_{i∈S} |x_i| ||r_i||_2`

The runtime ranks these contributions and applies the largest first until the sum of remaining upper bounds is within the caller's per-token, per-projection absolute L2 budget.

Scope and caveats:
- This bound applies to residual omission relative to the complete shared-row projection, not relative to the original FP32 matrix product.
- It is a local bound for one token and one projection. It is not a bound on final logits, model output, perplexity, or task accuracy; attention and nonlinear layers can amplify errors.
- Intermediate budgets currently scan and sort all non-zero row priorities. Sorting and metadata traffic can cost more than the residual MACs it saves.
- Endpoint fast paths avoid priority sorting and the selection-mask allocation: a zero budget applies every residual correction directly; a budget at least as large as the aggregate residual bound skips every correction directly. These paths reduce selector overhead by construction, but their latency benefit has not been measured.
- The zero-budget path applies all residual corrections; prototype representation error remains.
- The shared-row runtime currently recomputes full-sequence forward passes. It does not implement a compressed persistent checkpoint format or optimized incremental token decoding.

## Reproducible local benchmark

Build an FP32 AOI checkpoint first, then run:

```bash
cargo run --release -p aoi-llm --bin aoi-train -- benchmark-shared-row-forward <fp32-checkpoint> "<held-out prompt>" 0.0 16 4 4 10
```

Arguments after the prompt are: per-token/per-projection residual L2 budget, codebook size, residuals per row, clustering iterations, and repeat count. The command reports preprocessing time, FP32 and shared-row forward latency on the current host, speed ratio, maximum/RMS/relative logit error, logical storage estimates, and estimated projection MACs. It explicitly marks energy and full autoregressive decode as unmeasured.

Run a sweep over multiple budgets and codebook/residual settings, multiple held-out prompts, and multiple independent checkpoints. Keep the exact checkpoint hash, corpus split, prompt set, command line, compiler version, host CPU, OS, and run count with each result. Compare against the existing AOI mixed INT8/INT4 checkpoint path as a separate baseline; this command alone does not compare against that runtime.

## Prior art and novelty boundary

Related work already exists in each major ingredient, so the current implementation must not be advertised as the world's first compression algorithm:

- **AQLM** uses learned additive multi-codebook quantization and reports very low-bit LLM compression: https://arxiv.org/abs/2401.06118
- **QTIP** uses trellis-based vector quantization and incoherence processing for low-bit LLM compression: https://arxiv.org/abs/2406.11235
- **GeoGroup** studies shared sparse dictionaries across Transformer layers while preserving projection activation geometry: https://arxiv.org/abs/2611.37838
- **Cross-Layer Subspace Coupling** examines cross-layer shared subspaces and documents limits where weight-space reconstruction fails to preserve downstream task quality: https://arxiv.org/abs/2605.30836
- **On-device LLM compression and system optimization survey** reviews quantization, sparsity, low-rank methods, calibration, and hardware implications: https://link.springer.com/article/10.1007/s10462-026-11538-1

The AOI combination of shared same-role row prototypes, per-row gain, sparse residual corrections, and an input-conditioned local residual omission budget may be worth investigating. However, novelty requires a systematic literature and patent search, precise comparison against the closest methods, ablations, and independent review. No world-first or patentable-novelty claim is established.

## Required experiments before adoption

1. **Representation quality:** compare FP32, AOI mixed INT8/INT4, shared-row with all residuals, and shared-row at several budgets. Report matrix reconstruction max/RMS/Frobenius error and layer activation error.
2. **Model quality:** evaluate held-out perplexity and task accuracy, plus logit KL divergence and top-token agreement. Include long-context retrieval, multi-step reasoning, Japanese and English tasks. Use the same tokenizer, checkpoint, corpus split, and decoding settings.
3. **Runtime:** benchmark full autoregressive prefill and decode, first-token latency, p50/p95 token latency, tokens/s, peak RSS, allocations, cache misses, and memory bandwidth.
4. **Energy:** measure board or device power with a controlled, repeatable workload; report joules/token and thermal state. Estimated MACs and CPU time are not energy measurements.
5. **Scalability:** test at multiple model sizes, including a genuinely large pretrained checkpoint. Report compression build time, peak working memory, serialization overhead, and decode-time metadata/cache costs.
6. **Robustness:** run multiple prompts, seeds, calibration/held-out splits, and repeated measurements. Fail closed on invalid shapes, non-finite values, overflow, and unsupported configurations.

## Adoption gate

Keep the shared-row path experimental until it demonstrates a repeatable Pareto improvement over the existing AOI INT8/INT4 runtime on a trained, representative checkpoint: lower total deployed memory and/or measured energy or latency, with a predeclared quality floor on held-out tasks. A smaller logical weight estimate or lower estimated MAC count alone is insufficient.

## Current evidence

The repository's latest main-branch CI run passed formatting, workspace tests, Clippy, and the AArch64 NEON build. This is software verification, not proof of model quality, large-model scalability, mobile power savings, or AGI-level capability. A representative pretrained FP32 checkpoint and held-out evaluation corpus are still required for meaningful compression claims.