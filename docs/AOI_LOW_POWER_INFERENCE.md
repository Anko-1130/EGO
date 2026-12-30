# AOI Low-Power Inference Design

## Implemented runtime path

AOI retains FP32 as the training/autograd representation and provides three local checkpoint paths:

- FP32 training checkpoint: source representation for continued training and conversion.
- AOIQ8V01: backward-compatible inference format with INT8 attention, embedding and FFN weights.
- AOIMX001 v1: compact mixed-precision weights with INT8 attention/embedding, group-wise packed INT4 FFN weights, FP32 normalization/scales, and legacy INT8 K/V cache behavior.
- AOIMX001 v2: the same compact weight profile with packed signed INT4 K/V vectors; the checkpoint header records the cache scheme explicitly. Existing v1 files continue to load with INT8 K/V.

The server detects formats automatically. AOIQ8V01 loads as legacy INT8; AOIMX001 v1 and v2 load directly into the compact inference representation with their version-specific cache precision. An FP32 checkpoint is converted to the current compact representation once at startup. No full FP32 Transformer is constructed for AOIMX001.

The compact decode path uses:

1. Incremental causal decoding with per-layer Key/Value caches.
2. Symmetric per-output-channel INT8 attention and tied embedding/output projections.
3. Group-wise symmetric INT4 feed-forward projections (gate/up/down), with a separate scale for every group of 32 input rows and output column.
4. Per-token K/V precision is versioned: AOIQ8V01 and AOIMX001 v1 use INT8 vectors; AOIMX001 v2 packs signed INT4 key/value elements two per byte, with one FP32 scale per vector.
5. Dynamically quantized INT8 activations for projection dot products, INT64 scalar accumulation, and baseline ARM64 NEON for aligned INT8 projections.
6. FP32 normalization, RoPE, attention softmax, residual paths and logits.
7. Full cache rebuild when the context window rolls, preserving sliding-window semantics rather than retaining hidden states that depended on evicted tokens.

Legacy AOIQ8V01 checkpoints remain readable and can still be created with the `quantize` command. The compact format is written with `quantize-mixed` and evaluated with `evaluate-mixed`. Use `compare-precision <model.aoi> <held-out.txt> [sequence-length]` to evaluate FP32, Q8 and AOIMX001 against the exact same held-out token windows and receive loss/perplexity deltas plus logical weight/cache ratios in one JSON report.

## Quantization formats

### Per-output-channel INT8

For each output column j, let M_j be the maximum absolute weight in that column.

- s_j = 1 when M_j = 0; otherwise s_j = max(M_j / 127, smallest-positive-FP32).
- Q_ij = round(W_ij / s_j), clamped to [-127, 127].
- Reconstructed weight: W_hat_ij = Q_ij * s_j.

### Group-wise packed INT4 FFN

For each output column j and input-row group g of 32 rows:

- s_gj = 1 when the group's maximum absolute weight is zero; otherwise s_gj = max(M_gj / 7, smallest-positive-FP32).
- q_ij = round(W_ij / s_gj), clamped to [-7, 7].
- Two signed four-bit values are packed into one byte; -8 is reserved and rejected.
- The scale is retained per (input group, output column), limiting one outlier from setting the scale for an entire projection column.

The scalar inference kernel quantizes the activation vector to INT8, accumulates activation×INT4 products in INT64 for each group, then restores FP32 values with the activation and weight scales. This is a deterministic AOI runtime profile, not a claim that group-wise INT4 itself is a new field-wide algorithm. Its usefulness must be established by held-out quality and device measurements.

### Versioned K/V cache precision

Each token and layer stores a key vector and a value vector independently. For each vector:

- s = 1 for an all-zero vector; otherwise s = max(abs(x)) / 127.
- q_i = round(x_i / s), clamped to [-127, 127].
- Attention reconstructs a component as q_i × s when computing dot products and weighted values.

The logical cache payload per token depends on the checkpoint profile:

- INT8 K/V (AOIQ8V01 and AOIMX001 v1): `2 × layers × (hidden_size + 4)` bytes.
- INT4 K/V (AOIMX001 v2): `2 × layers × (ceil(hidden_size / 2) + 4)` bytes.

The INT4 representation approaches half the vector payload of INT8 for large hidden dimensions; the scale overhead means the total ratio is slightly higher, especially for small dimensions. Odd hidden dimensions use a partially filled final byte. Allocator/VecDeque overhead is excluded. FP32 K/V payload for the same shape is `2 × layers × hidden_size × 4` bytes. These representation-derived figures do not predict runtime speed or battery life.

## What is and is not smaller

AOIMX001 uses one byte per attention/embedding weight and a packed half-byte per FFN weight, plus group scales and FP32 normalization. Version 2 also packs each K/V element into four bits, with one FP32 scale per vector. The exact whole-checkpoint ratio depends on architecture dimensions, vocabulary size and scale overhead. The new CLI reports actual source and destination file bytes; the benchmark reports logical weight bytes and logical K/V bytes per token.

Direct compact loading avoids reconstructing a resident FP32 Transformer at startup. Converting from an FP32 source still requires a temporary FP32 model during the offline conversion process. For memory-constrained deployment, convert once on a development machine, then transfer the compact AOIMX001 checkpoint to the target.

The runtime may spend extra work quantizing activations, quantizing incoming K/V vectors and restoring FP32 values for attention. A smaller checkpoint or cache does not automatically mean lower latency or energy. Quantization may also change model outputs.

## Correctness gates

The unit suite now covers Q8 and mixed INT8/INT4 incremental inference against FP32 full-forward logits on a deterministic small model; groupwise INT4 signed-nibble packing, odd payload lengths and scalar projection parity; packed INT4 K/V decoding including zero and odd-width vectors; legacy Q8 cache preservation; versioned compact checkpoint round trips; legacy checkpoint reading; checksum rejection; reduced logical weight/cache storage; and context-window rollover.

`aoi-train evaluate-q8` evaluates legacy AOIQ8V01 on a user-supplied held-out corpus. `aoi-train evaluate-mixed` evaluates AOIMX001 with the same evaluator and tokenization. Both commands report loss/perplexity for the supplied model and corpus. They do not manufacture a corpus or download data.

These tests establish code-path invariants for small deterministic test models. They do not establish language quality, held-out perplexity preservation on a trained model, device-specific performance, or AGI-level reasoning. A compact checkpoint must pass the same held-out suite as its FP32 source before being accepted for deployment.

## Required benchmark protocol

Before selecting a quantization or architecture variant as the production default, benchmark it against the FP32 baseline using the same checkpoint, tokenizer, prompts, decoding settings, and device.

Record:

- Model quality: held-out cross entropy/perplexity, task accuracy, Japanese/English parsing and instruction-following regression suites.
- Prefill: prompt tokens/second and latency at several context lengths.
- Decode: generated tokens/second, first-token latency, and p50/p95 request latency.
- Memory: checkpoint size, peak startup RSS, steady-state RSS, KV-cache bytes per token, and peak generation RSS.
- Energy: joules per generated token or measured battery/board-power delta under a fixed workload. Wall-clock latency is not a substitute for energy measurement.
- Stability: long-context behavior, repeated requests, concurrency, OOM behavior, and deterministic regression cases.

Run benchmarks on at least one desktop reference and the intended Android target. Keep thermal state, screen state, background load, power mode, and prompt/output lengths controlled. Publish raw measurements and hardware/software versions with results. The `aoi-bench` command accepts FP32, AOIQ8V01 or AOIMX001 checkpoints. It reports the selected precision profile, checkpoint size, logical weight bytes, logical K/V-cache bytes per token, load latency, token throughput and p50/p95 request latency. It explicitly labels power and energy as not measured; it does not estimate watts from runtime.

A candidate is accepted only if it meets the project's predeclared quality floor and improves at least one target resource metric without unacceptable regression in the others. Do not infer a win from parameter size alone.

## Next compression stages

1. **Calibration-aware precision assignment:** use representative local calibration prompts to identify sensitive FFN projections and retain INT8 selectively when INT4 causes unacceptable held-out regression. The selection objective must include validation loss/task accuracy and actual memory cost.
2. **Activation-aware quantization:** compare per-token and groupwise activation quantization with the current dynamic symmetric INT8 baseline.
3. **Attention architecture:** evaluate grouped-query attention to reduce K/V state further, but version the training/checkpoint config and preserve quality tests.
4. **Cache kernel tuning:** benchmark INT4 unpack/dequantization against INT8 on target ARM64 hardware. Keep INT4 as the deployment default only when the measured memory win does not cause unacceptable latency or energy regression.
5. **Low-rank/tensor-network experiments:** evaluate MPS/low-rank decompositions only with matched quality/latency/memory/energy measurements.

## Constraints

- No remote model inference, hosted LLM, cloud inference fallback, or external API is introduced.
- Quantum-inspired QUBO/Ising optimization is a separate classical optimization primitive. It does not imply actual quantum hardware execution or quantum advantage.
- No performance, energy, or AGI claim is made without reproducible evidence.