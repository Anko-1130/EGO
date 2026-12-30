# AOI Experimental Compression Research: SPARC

Status: experimental offline compressor and error-budgeted projection API. It is not integrated into production LLM inference or checkpoint loading.

## Motivation

AOI needs to reduce both weight storage and the work performed during token generation. Parameter count or checkpoint size alone does not establish lower joules per token: unpacking, sorting, index traffic, cache misses, memory bandwidth, and branch overhead can erase theoretical arithmetic savings.

The candidate implemented in row_basis.rs is called **SPARC (Shared Prototype Aggregation with Residual Corrections)** as an internal working name. The name is not a priority or novelty claim.

## Representation

For a same-role matrix family across Transformer layers, each source row is approximated as:

`W_i ≈ g_i q[c_i] + r_i`

where:
- `q[k]` is an INT8 prototype vector shared by the family;
- `c_i` is a compact prototype index;
- `g_i` is a per-row FP32 gain;
- `r_i` is a sparse INT8 correction vector with a per-row FP32 scale.

For input activation vector `x`, the projection is evaluated as:

`y ≈ Σ_k q[k] · (Σ_{i:c_i=k} x[i] g[i]) + Σ_i x[i] r[i]`

The first term aggregates activations by shared prototype and computes one prototype projection per code. The second applies sparse row corrections. The intended advantage is cross-layer codebook amortization and fewer base projection MACs when the codebook is small and the residual budget is sparse.

## Adaptive residual error budget

Each encoded row stores an upward-rounded FP32 estimate of the L2 norm of its quantized residual vector. For input `x`, omitting residual rows in set `S` changes the complete SPARC projection by at most:

`||Σ_{i∈S} x[i] r[i]||₂ ≤ Σ_{i∈S} |x[i]| ||r[i]||₂`

This follows from the triangle inequality. The implementation ranks row contributions by `|x[i]| ||r[i]||₂`, applies the largest contributions first, and stops only when the sum of the omitted upper bounds is no greater than the caller's absolute L2 error budget.

Important boundaries:
- The bound is relative to the **complete SPARC projection**, not to the original FP32 model output.
- The bound covers residual omission only; prototype quantization and other floating-point effects are already present in the complete SPARC reference.
- The selector currently sorts row priorities, so it adds O(R log R) selection work and temporary memory. This overhead can outweigh saved residual MACs.
- The zero-budget path applies all nonzero residual contributions and is tested against the complete SPARC projection.
- The adaptive projection API is not wired into the production Transformer token-generation path.

## Actual-model offline analysis

An FP32 AOI checkpoint can be analyzed with:

```bash
cargo run -p aoi-llm --bin aoi-train -- analyze-shared-row ./models/aoi.aoi 16 4 4
```

The command analyzes seven same-role projection families separately across layers: attention query, key, value and output; FFN gate, up and down. It reports per-family and total logical bytes against FP32 and a groupwise INT4 estimate, reconstruction error, residual density, and estimated MAC ratios.

These are offline estimates. The command does not produce a new deployable checkpoint, does not replace model weights, and does not measure runtime latency, process RSS, thermal behavior or energy.

## Complexity and large-model limits

The current prototype training path uses deterministic full-row clustering. Its work guard rejects families above the configured clustering budget. This is deliberately fail-closed, but it is also a scalability limit for very large LLM projection matrices. A scalable implementation needs a sample/sketch-based or streaming dictionary learner and a bounded-memory serialization path. The current analysis API also materializes a copy of each same-role matrix family, so peak memory can be large.

Until those limits are addressed and a large trained checkpoint is evaluated, SPARC cannot be described as an established large-model compression solution.

## Comparisons and prior art

Several published directions overlap with parts of this design:
- SCVQ (ACL 2026) combines vector quantization with salience-aware sparse compensation for important residuals and outliers.
- CodeGEMM (NeurIPS 2025) uses codebook-centric matrix multiplication to reuse centroid/activation computations.
- MASA and Basis Sharing explore sharing matrix or basis representations across layers.
- GeoGroup (2026) studies cross-layer sparse dictionary sharing with geometric structure.
- GlowQ (ICLR 2026) studies group-shared low-rank approximations across layers.
- RASP (2026) uses residual-aware sparsification with an explicit residual error target.
- DynamicPTQ and ResCom explore input/activation-dependent precision or residual compensation.

Consequently, shared codebooks, sparse residuals, cross-layer reuse, low-rank factorization, and adaptive residual work are not individually novel claims. The combination in this AOI prototype has not undergone a complete literature or patent search, and no novelty claim is made. A defensible novelty study would need precise algorithmic differences, ablations, prior-art search, and independent review.

## Evaluation protocol before any production adoption

Use the same trained FP32 checkpoint, tokenizer, calibration prompts, held-out prompts, decoding settings, and hardware for every baseline.

Compare at least:
- FP32 reference;
- current AOI groupwise INT4 FFN / INT8 attention representation;
- SPARC with full residual application;
- SPARC at several explicit residual error budgets;
- a simple low-rank or sparse baseline where practical.

Report:
- exact serialized bytes including all indices, scales, headers and metadata;
- peak compressor memory and compression time;
- max absolute, RMS and relative Frobenius weight reconstruction error;
- output-logit error, KL divergence, perplexity and task accuracy on held-out data;
- measured prefill/decode throughput, first-token latency and p50/p95 latency;
- peak RSS, memory bandwidth and cache behavior;
- measured joules/token or board-power delta under a controlled workload.

Estimated MACs are only an algorithmic counter. They are not latency, throughput or energy measurements.

## Current verification

Unit tests cover deterministic compression, comparison against FP32 and groupwise INT4 storage estimates, reconstruction error, compressed projection output, adaptive error-budget bounds, zero-budget equivalence, invalid input, and resource limits.

CI run 52694793367 passed formatting, all workspace tests, Clippy with warnings denied, and the AArch64 NEON cross-build. This verifies code invariants only; it does not establish model quality or hardware energy savings.

## Adoption rule

SPARC must remain opt-in and experimental until it demonstrates, on a trained representative checkpoint, a repeatable quality floor and a measured resource win against the current AOI INT4/INT8 runtime. It must not become the default merely because its logical storage ratio or estimated MAC count is smaller.