# AOI Low-Power Inference Design

## Implemented runtime path

The training representation remains FP32. AOI now supports two checkpoint paths: FP32 training checkpoints and the compact AOIQ8V01 inference checkpoint. The server detects the format automatically. An FP32 checkpoint is loaded and converted once during startup; an AOIQ8V01 checkpoint is loaded directly into the immutable inference representation without constructing a resident FP32 Transformer. The resulting quantized model is shared through Arc between blocking inference workers.

The decode path uses:

1. Incremental causal decoding with per-layer Key/Value caches.
2. Symmetric, zero-point-free INT8 weight storage.
3. One scale per output column for ordinary projection matrices.
4. One scale per vocabulary row for the tied token embedding/output matrix.
5. Dynamically quantized INT8 activations and weights for projection dot products, with checked INT64 accumulation; normalization, attention softmax, residuals, activation scaling and logits remain FP32.
6. Full cache rebuild when the context window rolls, preserving the previous sliding-window semantics rather than reusing stale hidden states that depended on evicted tokens.

## Quantization formula

For each output column j, let M_j be the maximum absolute weight in that column.

- s_j = 1 when M_j = 0; otherwise s_j = M_j / 127.
- Q_ij = round(W_ij / s_j), clamped to [-127, 127].
- Reconstructed weight: W_hat_ij = Q_ij * s_j.

Non-finite source weights are rejected and projection shapes are checked. Norm parameters remain FP32.

## What is and is not smaller

The inference-only weight snapshot stores matrix values as one byte rather than four bytes, plus FP32 scales and FP32 normalization parameters. This substantially reduces the inference snapshot compared with its FP32 equivalent; the exact ratio depends on architecture dimensions and scale overhead.

The AOIQ8V01 checkpoint stores weight payloads as signed INT8 values with FP32 scales and normalization parameters. The CLI can convert an existing FP32 checkpoint with the quantize command. Direct Q8 loading avoids constructing a full FP32 model at startup. Converting from an FP32 source still has a temporary FP32 loading/conversion peak; the direct Q8 path is the preferred route on memory-constrained devices.

The current projection kernel dynamically quantizes each activation vector to symmetric INT8, multiplies INT8 activations by INT8 weights, and accumulates into checked INT64 scalar accumulators. Per-channel scales then restore FP32 outputs. On AArch64, projection uses a baseline NEON implementation (not the optional SDOT extension), so it does not assume ARMv8.2 dot-product support. Output widths not divisible by 16 use a scalar tail; narrow widths and non-AArch64 targets use the scalar checked-INT64 reference. The scalar and NEON accumulation paths share a parity test, and CI cross-compiles the aoi-llm crate for aarch64-unknown-linux-gnu. This is not yet a native Android build or an Xperia XZ1 runtime test. Lower latency or energy per token is plausible but has not been measured or guaranteed; activation quantization also adds work and can increase numerical drift.

## Correctness gates

The test suite compares quantized incremental logits with FP32 full-forward logits on a deterministic small model, bounds maximum absolute drift, checks all-zero matrices, checks reduced weight-snapshot storage, exercises KV-cache context rollover, and compares FP32/Q8 held-out cross entropy on a deterministic corpus. The `aoi-train evaluate-q8` command runs this metric against a user-supplied validation corpus.

These tests establish code-path invariants for the test model. They do not establish language quality, held-out perplexity preservation on a trained model, device-specific performance, or AGI-level reasoning.

## Required benchmark protocol

Before selecting a quantization or architecture variant as the production default, benchmark it against the FP32 baseline using the same checkpoint, tokenizer, prompts, decoding settings, and device.

Record:

- Model quality: held-out cross entropy/perplexity, task accuracy, Japanese/English parsing and instruction-following regression suites.
- Prefill: prompt tokens/second and latency at several context lengths.
- Decode: generated tokens/second, first-token latency, and p50/p95 request latency.
- Memory: checkpoint size, peak startup RSS, steady-state RSS, KV-cache bytes per token, and peak generation RSS.
- Energy: joules per generated token or measured battery/board-power delta under a fixed workload. Wall-clock latency is not a substitute for energy measurement.
- Stability: long-context behavior, repeated requests, concurrency, OOM behavior, and deterministic regression cases.

Run benchmarks on at least one desktop reference and the intended Android target. Keep thermal state, screen state, background load, power mode, and prompt/output lengths controlled. Publish raw measurements and hardware/software versions with results. The `aoi-bench` command accepts either FP32 or AOIQ8V01 checkpoints, loads the persistent INT8 inference model, and reports checkpoint size, logical quantized-weight payload size, load latency, token throughput, p50/p95 request latency, and the exact generation settings. Its optional positional arguments are `[iterations] [max-new-tokens] [temperature] [top-k] [top-p]`; defaults preserve the prior greedy benchmark (`5 32 0.0 1 1.0`). To exercise the sampled top-k path with the default sampler settings, use e.g. `cargo run --release -p aoi-llm --bin aoi-bench -- <checkpoint> \"<held-out prompt>\" 10 64 0.8 40 0.92`. Set `top-k` to `0` to retain full-vocabulary ranking and compare its result with a bounded top-k run using the same model, prompt, hardware, and run protocol. The benchmark explicitly labels power and energy as not measured; it does not estimate watts from runtime.

A candidate is accepted only if it meets the project's predeclared quality floor and improves at least one target resource metric without unacceptable regression in the others. Do not infer a win from parameter size alone.

## Next compression stages

1. ARM NEON optimization: the baseline widening-multiply NEON path is implemented and cross-compiled in CI. Next, benchmark it on target ARM hardware, profile the scalar activation quantizer, and consider SDOT only behind runtime feature detection. Avoid assuming SDOT support on older ARM cores.
2. INT4 group-wise weights: group scales and zero-point policy; evaluate quality loss against Q8 and FP32 rather than assuming it is acceptable.
3. KV-cache quantization: independently quantize keys and values with attention-quality and long-context regression tests.
4. Architecture efficiency: grouped-query attention, low-rank factorization, structured sparsity, and MPS/tensor-network experiments. Each requires parameter, operation, quality, memory, latency, and energy comparisons.


## Constraints

- No remote model inference, hosted LLM, cloud inference fallback, or external API is introduced.
- Quantum-inspired QUBO/Ising optimization is a separate classical optimization primitive. It does not imply actual quantum hardware execution or quantum advantage.
- No performance, energy, or AGI claim is made without reproducible evidence.