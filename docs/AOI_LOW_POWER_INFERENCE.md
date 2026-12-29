# AOI Low-Power Inference Design

## Implemented runtime path

The training/checkpoint representation remains FP32. During server startup, the local FP32 checkpoint is loaded, converted once into an immutable inference model, and then discarded. The resulting quantized model is shared through Arc between blocking inference workers.

The decode path uses:

1. Incremental causal decoding with per-layer Key/Value caches.
2. Symmetric, zero-point-free INT8 weight storage.
3. One scale per output column for ordinary projection matrices.
4. One scale per vocabulary row for the tied token embedding/output matrix.
5. FP32 activations, normalization, attention, accumulation, and logits.
6. Full cache rebuild when the context window rolls, preserving the previous sliding-window semantics rather than reusing stale hidden states that depended on evicted tokens.

## Quantization formula

For each output column j, let M_j be the maximum absolute weight in that column.

- s_j = 1 when M_j = 0; otherwise s_j = M_j / 127.
- Q_ij = round(W_ij / s_j), clamped to [-127, 127].
- Reconstructed weight: W_hat_ij = Q_ij * s_j.

Non-finite source weights are rejected and projection shapes are checked. Norm parameters remain FP32.

## What is and is not smaller

The inference-only weight snapshot stores matrix values as one byte rather than four bytes, plus FP32 scales and FP32 normalization parameters. This substantially reduces the inference snapshot compared with its FP32 equivalent; the exact ratio depends on architecture dimensions and scale overhead.

It does not yet reduce the on-disk checkpoint size: checkpoints still contain FP32 values. Startup temporarily holds the loaded FP32 model while constructing the INT8 copy. Once conversion succeeds, the training model is dropped and the steady-state server keeps the quantized model.

The current projection kernel converts INT8 values to FP32 during accumulation. It is weight-compressed inference, not a hardware-accelerated integer GEMM/DOT implementation. Consequently, lower memory traffic is plausible, but lower latency or battery consumption has not been measured or guaranteed.

## Correctness gates

The test suite compares quantized incremental logits with FP32 full-forward logits on a deterministic small model, bounds maximum absolute drift, checks all-zero matrices, checks reduced weight-snapshot storage, and exercises KV-cache context rollover.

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

Run benchmarks on at least one desktop reference and the intended Android target. Keep thermal state, screen state, background load, power mode, and prompt/output lengths controlled. Publish raw measurements and hardware/software versions with results.

A candidate is accepted only if it meets the project's predeclared quality floor and improves at least one target resource metric without unacceptable regression in the others. Do not infer a win from parameter size alone.

## Next compression stages

1. Quantized checkpoint format: versioned Q8 serialization with integrity checks and backward compatibility for existing FP32 checkpoints. It should load directly into the inference representation to avoid keeping a full FP32 model during startup.
2. Integer dot kernels: portable scalar reference first, then platform-specific SIMD paths (for example ARM NEON) behind feature detection and equivalence tests. The scalar path remains the correctness reference.
3. INT4 group-wise weights: group scales and zero-point policy; evaluate quality loss against Q8 and FP32 rather than assuming it is acceptable.
4. KV-cache quantization: independently quantize keys and values with attention-quality and long-context regression tests.
5. Architecture efficiency: grouped-query attention, low-rank factorization, structured sparsity, and MPS/tensor-network experiments. Each requires parameter, operation, quality, memory, latency, and energy comparisons.

## Constraints

- No remote model inference, hosted LLM, cloud inference fallback, or external API is introduced.
- Quantum-inspired QUBO/Ising optimization is a separate classical optimization primitive. It does not imply actual quantum hardware execution or quantum advantage.
- No performance, energy, or AGI claim is made without reproducible evidence.