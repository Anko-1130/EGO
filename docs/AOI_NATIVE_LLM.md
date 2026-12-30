# AOI Native LLM

## Non-negotiable execution boundary

The AOI conversational runtime uses only AOI-owned model code, local model weights, local tokenizer data, and local files. The native inference path contains no HTTP client, remote model endpoint, API key, hosted inference service, or external LLM fallback. If the local checkpoint is absent or invalid, the chat API reports that inference is unavailable; it does not silently contact another model.

The server binds to loopback by default. The model file is selected only with \`AOI_MODEL_PATH\`.

## Implemented model stack

The \`aoi-llm\` workspace crate contains the full inference and training path:

- Byte-level BPE tokenizer with UTF-8-safe decoding, trainable merge vocabulary, BOS/EOS boundaries, and deterministic merge ordering.
- AOI-owned tensor operations and reverse-mode automatic differentiation for the operations used by the decoder.
- Causal decoder-only Transformer with token embeddings, RoPE positional rotation, multi-head causal self-attention, RMSNorm, SwiGLU feed-forward blocks, residual connections, and tied embedding/output weights.
- Greedy and temperature sampling, top-k, nucleus (top-p) filtering, repetition penalty, EOS stopping, deterministic role-specific seeds, and bounded context/generation lengths.
- Next-token cross-entropy training, AdamW, gradient clipping, warmup, cosine learning-rate decay, corpus shuffling, and held-out loss/perplexity evaluation.
- Versioned local checkpoints containing model configuration, tokenizer vocabulary/merges, parameter layout, FP32 weights, and an integrity checksum. Checkpoint writes use a temporary file, fsync and atomic rename; loads validate dimensions, vocabulary, tensor layout, finite weights, file size, and checksum.
- Persistent inference-only representations: legacy AOIQ8V01 (INT8 weights) and AOIMX001 (INT8 attention/embedding plus group-wise packed INT4 feed-forward weights). The compact loader reads directly into the quantized representation without reconstructing a resident FP32 Transformer.
- Incremental decoder with per-layer INT8 key/value caches. Each token stores two INT8 vectors and one FP32 scale for each vector, while attention accumulation remains FP32.
- Structured task classification and reasoning prompt construction. The server uses one local set of weights for planning, primary analysis, challenger analysis, creative exploration, synthesis, review and repair. Role prompts and sampling seeds diversify passes; they are not separate independently trained models.

Training and automatic differentiation remain CPU FP32. Inference uses quantized weights and INT8 activations; ARM64 uses a baseline NEON projection kernel with a scalar reference fallback. The model config imposes bounds on vocabulary, hidden dimensions, depth, context size and total parameter count. The default training configuration is deliberately small; users can choose larger dimensions within those bounds.

## Build and train

The corpus must be local UTF-8 text. No dataset downloader is included or invoked.

Build and train a new checkpoint:

\`\`\`bash
cargo run -p aoi-llm --bin aoi-train -- train ./corpus/train.txt ./models/aoi.aoi \\
  --vocab 4096 --hidden 256 --layers 6 --heads 8 \\
  --context 512 --sequence-length 128 --epochs 3
\`\`\`

The tool refuses to overwrite an existing checkpoint unless \`--resume\` is supplied. \`--resume\` continues from the saved weights with a fresh AdamW optimizer state and the supplied training schedule.

Evaluate on a separate held-out corpus:

\`\`\`bash
cargo run -p aoi-llm --bin aoi-train -- evaluate \\
  ./models/aoi.aoi ./corpus/validation.txt
\`\`\`

Inspect a checkpoint:

\`\`\`bash
cargo run -p aoi-llm --bin aoi-train -- inspect ./models/aoi.aoi
\`\`\`

The training report contains optimizer steps, examples, tokens seen and mean training loss. The evaluator reports held-out mean cross-entropy and perplexity. These metrics do not by themselves prove instruction-following, factuality, reasoning quality or general intelligence; those require task-specific held-out evaluations.

## Run the local AOI server

\`\`\`bash
AOI_MODEL_PATH=./models/aoi.aoi cargo run -p aoi-server
\`\`\`

The server loads the checkpoint at startup. If \`AOI_MODEL_PATH\` is absent, the health endpoint reports \`inference_ready: false\` and chat returns HTTP 503 with a local-checkpoint setup message. There is no automatic external fallback.

The API's \`inference_passes\` counter reports native model generations used in the turn. The semantic-learning extraction pass is counted as an additional local generation. PATHOS and PECP remain the same local subsystems and are still used to build the model's current cognitive context.

## Important capability boundary

The implementation is a complete, trainable native LLM software stack, not a pre-trained high-capability model. This repository does not contain a sufficiently large, curated pre-training/instruction-tuning corpus or trained weights. A fresh model starts with random weights and is not expected to produce useful language until trained. No claim of ChatGPT-level language or reasoning quality is made without a held-out benchmark demonstrating it.

The included model/trainer has no GPU backend, distributed training, retrieval-augmented external knowledge service, or model-download path. The compact AOIMX001 inference profile uses INT8 attention/embedding, group-wise packed INT4 FFN weights, and INT8 K/V caching; AOIQ8V01 remains readable for compatibility. This reduces logical weight/cache storage, but can add quantization/dequantization work and numerical error. Device-specific latency, peak memory, thermal behavior and energy must be measured. These are explicit implementation boundaries, not hidden service dependencies.

No hardware validation or quality benchmark result is implied by the existence of the source code. Those measurements must be reported separately from source-level completion.


## Supervised conversational fine-tuning

The native trainer supports assistant-target-only supervised fine-tuning (SFT) from JSONL conversations. Each non-empty line is one JSON object with a `messages` array. Supported roles are `system`, `developer` (normalized to system), `user`, and `assistant`. Tool/function messages and non-string message content are rejected rather than silently folded into the training text.

Example:

```jsonl
{"messages":[{"role":"system","content":"日本語で自然かつ正確に回答する。"},{"role":"user","content":"AOIとは？"},{"role":"assistant","content":"AOIは独自の認知アーキテクチャを持つAIです。"}]}
```

Train and evaluate with:

```sh
cargo run --release -p aoi-llm --bin aoi-train -- train-chat ./corpus/conversations.jsonl ./models/aoi-chat.aoi --vocab 4096 --hidden 256 --layers 6 --heads 8 --context 512 --sequence-length 256 --epochs 3
cargo run --release -p aoi-llm --bin aoi-train -- evaluate-chat ./models/aoi-chat.aoi ./corpus/validation.jsonl
```

The tokenizer is trained on the same role-marked transcript template used at inference. The causal context includes system and user messages, but loss and gradients are applied only to assistant message content, plus the final EOS target when the conversation ends with an assistant message. Token byte offsets are retained through BPE merges so supervision masks remain aligned with inference-time tokenization. This avoids spending the training objective on reproducing user prompts and aligns training with the runtime's `<|system|>`, `<|user|>`, and `<|assistant|>` format.

The JSONL chat loader has a 4 MiB input cap, a 256-message per-conversation cap, a 100,000-window cap, and intentionally rejects tool-call transcripts. SFT improves objective alignment; it does not create high capability from a small or low-quality corpus. Use large, licensed, deduplicated, high-quality Japanese/English conversations and held-out validation data, and compare held-out assistant-token loss before accepting a checkpoint.
