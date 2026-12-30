use std::env;
use std::fs;
use std::io::Read;
use std::path::Path;

use aoi_llm::{
    chat_corpus_text, compare_precision_profiles, evaluate_chat_corpus, evaluate_corpus,
    evaluate_quantized_corpus, load_checkpoint, load_compact_checkpoint, load_quantized_checkpoint,
    save_checkpoint, save_compact_checkpoint, save_quantized_checkpoint, train_chat_corpus,
    train_corpus, BpeTokenizer, ModelConfig, NativeTransformer, RowBasisConfig, TrainingConfig,
};

const MAX_CORPUS_BYTES: u64 = 128 * 1024 * 1024;

fn main() {
    if let Err(error) = run() {
        eprintln!("aoi-train: {error}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("train") => train_command(&args[1..], false),
        Some("train-chat") => train_command(&args[1..], true),
        Some("evaluate") => evaluate_command(&args[1..], false),
        Some("evaluate-chat") => evaluate_command(&args[1..], true),
        Some("evaluate-q8") => evaluate_q8_command(&args[1..]),
        Some("evaluate-mixed") => evaluate_mixed_command(&args[1..]),
        Some("compare-precision") => compare_precision_command(&args[1..]),
        Some("analyze-shared-row") => analyze_shared_row_command(&args[1..]),
        Some("inspect") => inspect_command(&args[1..]),
        Some("quantize") => quantize_command(&args[1..]),
        Some("quantize-mixed") => quantize_mixed_command(&args[1..]),
        _ => {
            print_usage();
            Err("a command is required".into())
        }
    }
}

fn train_command(args: &[String], chat_mode: bool) -> Result<(), String> {
    if args.len() < 2 {
        print_usage();
        return Err("train requires a corpus and output checkpoint".into());
    }
    let corpus_path = Path::new(&args[0]);
    let checkpoint_path = Path::new(&args[1]);
    let options = parse_options(&args[2..])?;
    let corpus = read_corpus(corpus_path)?;

    let (model, tokenizer, resumed) = if options.resume {
        let (model, tokenizer) = load_checkpoint(checkpoint_path)
            .map_err(|error| format!("cannot resume existing checkpoint: {error}"))?;
        (model, tokenizer, true)
    } else {
        if checkpoint_path.exists() {
            return Err("checkpoint already exists; pass --resume to continue its weights or choose another output path".into());
        }
        let tokenizer_source = if chat_mode {
            chat_corpus_text(&corpus).map_err(|error| format!("chat corpus is invalid: {error}"))?
        } else {
            corpus.clone()
        };
        let tokenizer = BpeTokenizer::train(&tokenizer_source, options.vocab_size)
            .map_err(|error| format!("tokenizer training failed: {error}"))?;
        let config = ModelConfig {
            vocab_size: tokenizer.vocab_size(),
            hidden_size: options.hidden_size,
            num_layers: options.layers,
            num_heads: options.heads,
            intermediate_size: options.hidden_size.saturating_mul(3),
            max_seq_len: options.context,
            rms_norm_epsilon: 1.0e-5,
        };
        config
            .validate()
            .map_err(|error| format!("model configuration is invalid: {error}"))?;
        let model = NativeTransformer::new(config, options.seed)
            .map_err(|error| format!("model initialization failed: {error}"))?;
        (model, tokenizer, false)
    };

    if options.sequence_length > model.config().max_seq_len {
        return Err("sequence length must not exceed the model context window".into());
    }

    eprintln!(
        "{} model: vocab={}, hidden={}, layers={}, heads={}, context={}",
        if resumed {
            "Continuing"
        } else {
            "Initializing"
        },
        tokenizer.vocab_size(),
        model.config().hidden_size,
        model.config().num_layers,
        model.config().num_heads,
        model.config().max_seq_len
    );
    eprintln!(
        "Parameter count: {} ({:.2} MiB in FP32 weights)",
        model.config().parameter_count(),
        model.config().parameter_count() as f64 * 4.0 / 1024.0 / 1024.0
    );
    eprintln!("Training corpus bytes: {}", corpus.len());

    let training = TrainingConfig {
        epochs: options.epochs,
        sequence_length: options.sequence_length,
        learning_rate: options.learning_rate,
        min_learning_rate: options.min_learning_rate,
        warmup_steps: options.warmup_steps,
        weight_decay: 0.01,
        gradient_clip_norm: 1.0,
        max_steps: options.max_steps,
        seed: options.seed,
    };
    let report = if chat_mode {
        train_chat_corpus(&model, &tokenizer, &corpus, &training)
    } else {
        train_corpus(&model, &tokenizer, &corpus, &training)
    }
    .map_err(|error| format!("training failed: {error}"))?;
    save_checkpoint(checkpoint_path, &model, &tokenizer)
        .map_err(|error| format!("cannot save checkpoint: {error}"))?;

    let output = serde_json::to_string_pretty(&report)
        .map_err(|error| format!("cannot serialize training report: {error}"))?;
    println!("{output}");
    eprintln!("Checkpoint saved: {}", checkpoint_path.display());
    Ok(())
}

fn evaluate_command(args: &[String], chat_mode: bool) -> Result<(), String> {
    if args.len() < 2 {
        print_usage();
        return Err("evaluate requires a checkpoint and held-out corpus".into());
    }
    let (model, tokenizer) =
        load_checkpoint(&args[0]).map_err(|error| format!("cannot load checkpoint: {error}"))?;
    let corpus = read_corpus(Path::new(&args[1]))?;
    let sequence_length = args
        .get(2)
        .map(|value| parse_usize(value, "sequence length"))
        .transpose()?
        .unwrap_or(model.config().max_seq_len.min(128));
    let report = if chat_mode {
        evaluate_chat_corpus(&model, &tokenizer, &corpus, sequence_length)
    } else {
        evaluate_corpus(&model, &tokenizer, &corpus, sequence_length)
    }
    .map_err(|error| format!("evaluation failed: {error}"))?;
    println!(
        "{}",
        serde_json::to_string_pretty(&report)
            .map_err(|error| format!("cannot serialize evaluation report: {error}"))?
    );
    Ok(())
}

fn evaluate_q8_command(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        print_usage();
        return Err("evaluate-q8 requires an INT8 checkpoint and held-out corpus".into());
    }
    let (model, tokenizer) = load_quantized_checkpoint(&args[0])
        .map_err(|error| format!("cannot load Q8 checkpoint: {error}"))?;
    let corpus = read_corpus(Path::new(&args[1]))?;
    let sequence_length = args
        .get(2)
        .map(|value| parse_usize(value, "sequence length"))
        .transpose()?
        .unwrap_or(model.config().max_seq_len.min(128));
    let report = evaluate_quantized_corpus(&model, &tokenizer, &corpus, sequence_length)
        .map_err(|error| format!("Q8 evaluation failed: {error}"))?;
    println!(
        "{}",
        serde_json::to_string_pretty(&report)
            .map_err(|error| format!("cannot serialize Q8 evaluation report: {error}"))?
    );
    Ok(())
}

fn inspect_command(args: &[String]) -> Result<(), String> {
    let path = args
        .first()
        .ok_or_else(|| "inspect requires a checkpoint path".to_owned())?;
    let mut magic = [0u8; 8];
    fs::File::open(path)
        .and_then(|mut file| file.read_exact(&mut magic))
        .map_err(|error| format!("cannot read checkpoint header: {error}"))?;
    let report = if &magic == b"AOIQ8V01" {
        let (model, tokenizer) = load_quantized_checkpoint(path)
            .map_err(|error| format!("cannot load Q8 checkpoint: {error}"))?;
        serde_json::json!({
            "engine": "AOI Native Transformer",
            "checkpoint_format": "AOIQ8V01",
            "vocabulary_size": tokenizer.vocab_size(),
            "bpe_merge_count": tokenizer.merge_count(),
            "hidden_size": model.config().hidden_size,
            "layers": model.config().num_layers,
            "attention_heads": model.config().num_heads,
            "intermediate_size": model.config().intermediate_size,
            "context_window": model.config().max_seq_len,
            "parameters": model.config().parameter_count(),
            "weight_format": model.quantization_profile(),
            "weight_storage_bytes": model.weight_storage_bytes(),
            "kv_cache_bytes_per_token": model.kv_cache_bytes_per_token()
        })
    } else if &magic == b"AOIMX001" {
        let (model, tokenizer) = load_compact_checkpoint(path)
            .map_err(|error| format!("cannot load compact checkpoint: {error}"))?;
        serde_json::json!({
            "engine": "AOI Native Transformer",
            "checkpoint_format": "AOIMX001",
            "vocabulary_size": tokenizer.vocab_size(),
            "bpe_merge_count": tokenizer.merge_count(),
            "hidden_size": model.config().hidden_size,
            "layers": model.config().num_layers,
            "attention_heads": model.config().num_heads,
            "intermediate_size": model.config().intermediate_size,
            "context_window": model.config().max_seq_len,
            "parameters": model.config().parameter_count(),
            "weight_format": model.quantization_profile(),
            "weight_storage_bytes": model.weight_storage_bytes(),
            "kv_cache_bytes_per_token": model.kv_cache_bytes_per_token()
        })
    } else {
        let (model, tokenizer) = load_checkpoint(path)
            .map_err(|error| format!("cannot load FP32 checkpoint: {error}"))?;
        serde_json::json!({
            "engine": "AOI Native Transformer",
            "checkpoint_format": aoi_llm::CHECKPOINT_FORMAT_VERSION,
            "vocabulary_size": tokenizer.vocab_size(),
            "bpe_merge_count": tokenizer.merge_count(),
            "hidden_size": model.config().hidden_size,
            "layers": model.config().num_layers,
            "attention_heads": model.config().num_heads,
            "intermediate_size": model.config().intermediate_size,
            "context_window": model.config().max_seq_len,
            "parameters": model.config().parameter_count(),
            "weight_format": "FP32"
        })
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&report)
            .map_err(|error| format!("cannot serialize checkpoint information: {error}"))?
    );
    Ok(())
}

fn evaluate_mixed_command(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        print_usage();
        return Err("evaluate-mixed requires an AOIMX001 checkpoint and held-out corpus".into());
    }
    let (model, tokenizer) = load_compact_checkpoint(&args[0])
        .map_err(|error| format!("cannot load compact checkpoint: {error}"))?;
    let corpus = read_corpus(Path::new(&args[1]))?;
    let sequence_length = args
        .get(2)
        .map(|value| parse_usize(value, "sequence length"))
        .transpose()?
        .unwrap_or(model.config().max_seq_len.min(128));
    let report = evaluate_quantized_corpus(&model, &tokenizer, &corpus, sequence_length)
        .map_err(|error| format!("compact evaluation failed: {error}"))?;
    println!(
        "{}",
        serde_json::to_string_pretty(&report)
            .map_err(|error| format!("cannot serialize compact evaluation report: {error}"))?
    );
    Ok(())
}

fn compare_precision_command(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        print_usage();
        return Err("compare-precision requires an FP32 checkpoint and held-out corpus".into());
    }
    let (model, tokenizer) = load_checkpoint(&args[0])
        .map_err(|error| format!("cannot load FP32 checkpoint: {error}"))?;
    let corpus = read_corpus(Path::new(&args[1]))?;
    let sequence_length = args
        .get(2)
        .map(|value| parse_usize(value, "sequence length"))
        .transpose()?
        .unwrap_or(model.config().max_seq_len.min(128));
    let report = compare_precision_profiles(&model, &tokenizer, &corpus, sequence_length)
        .map_err(|error| format!("precision comparison failed: {error}"))?;
    println!(
        "{}",
        serde_json::to_string_pretty(&report)
            .map_err(|error| format!("cannot serialize precision comparison: {error}"))?
    );
    Ok(())
}

fn analyze_shared_row_command(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args.len() > 4 {
        print_usage();
        return Err(
            "analyze-shared-row requires an FP32 checkpoint and optional codebook-size, residuals-per-row, iterations"
                .into(),
        );
    }
    let checkpoint_path = Path::new(&args[0]);
    let (model, _tokenizer) = load_checkpoint(checkpoint_path)
        .map_err(|error| format!("cannot load FP32 checkpoint: {error}"))?;
    let config = RowBasisConfig {
        codebook_size: args
            .get(1)
            .map(|value| parse_usize(value, "codebook size"))
            .transpose()?
            .unwrap_or(16),
        residuals_per_row: args
            .get(2)
            .map(|value| parse_usize(value, "residuals per row"))
            .transpose()?
            .unwrap_or(4),
        iterations: args
            .get(3)
            .map(|value| parse_usize(value, "clustering iterations"))
            .transpose()?
            .unwrap_or(4),
        ..RowBasisConfig::default()
    };
    let report = model
        .analyze_shared_row_basis(config)
        .map_err(|error| format!("shared-row compression analysis failed: {error}"))?;
    let total_fp32 = report
        .iter()
        .map(|item| item.fp32_source_bytes)
        .sum::<usize>();
    let total_int4 = report
        .iter()
        .map(|item| item.groupwise_int4_bytes)
        .sum::<usize>();
    let total_shared = report
        .iter()
        .map(|item| item.shared_basis_bytes)
        .sum::<usize>();
    let total_dense_macs = report.iter().map(|item| item.dense_macs).sum::<usize>();
    let total_estimated_macs = report
        .iter()
        .map(|item| item.estimated_shared_basis_macs)
        .sum::<usize>();
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "method": "AOI experimental shared-row prototype basis with sparse residuals",
            "checkpoint": args[0],
            "config": config,
            "families": report,
            "totals": {
                "fp32_source_bytes": total_fp32,
                "groupwise_int4_bytes": total_int4,
                "shared_basis_bytes": total_shared,
                "shared_basis_ratio_to_fp32": total_shared as f64 / total_fp32.max(1) as f64,
                "shared_basis_ratio_to_groupwise_int4": total_shared as f64 / total_int4.max(1) as f64,
                "dense_macs": total_dense_macs,
                "estimated_shared_basis_macs": total_estimated_macs,
                "estimated_macs_ratio_to_dense": total_estimated_macs as f64 / total_dense_macs.max(1) as f64
            },
            "runtime_latency_measured": false,
            "energy_measured": false,
            "production_inference_integrated": false,
            "note": "Offline weight-reconstruction analysis only. Estimated MACs are not measured latency or energy. The experimental pack is not used by production inference."
        }))
        .map_err(|error| format!("cannot serialize compression analysis: {error}"))?
    );
    Ok(())
}

fn quantize_command(args: &[String]) -> Result<(), String> {
    if args.len() != 2 {
        print_usage();
        return Err("quantize requires an FP32 source and Q8 destination".into());
    }
    if args[0] == args[1] {
        return Err("source and destination checkpoint paths must differ".into());
    }
    let source = Path::new(&args[0]);
    let destination = Path::new(&args[1]);
    if destination.exists() {
        return Err("Q8 destination already exists; choose another path".into());
    }
    let (model, tokenizer) =
        load_checkpoint(source).map_err(|error| format!("cannot load FP32 checkpoint: {error}"))?;
    let source_bytes = fs::metadata(source)
        .map_err(|error| format!("cannot inspect source checkpoint: {error}"))?
        .len();
    save_quantized_checkpoint(destination, &model, &tokenizer)
        .map_err(|error| format!("cannot save Q8 checkpoint: {error}"))?;
    let destination_bytes = fs::metadata(destination)
        .map_err(|error| format!("cannot inspect Q8 checkpoint: {error}"))?
        .len();
    println!(
        "{}",
        serde_json::json!({
            "source_bytes": source_bytes,
            "quantized_bytes": destination_bytes,
            "size_ratio": destination_bytes as f64 / source_bytes.max(1) as f64,
            "format": "AOIQ8V01",
            "quantization": "symmetric-int8-per-output-channel",
            "note": "This is weight-storage compression; runtime latency and energy require device benchmarks."
        })
    );
    Ok(())
}

fn quantize_mixed_command(args: &[String]) -> Result<(), String> {
    if args.len() != 2 {
        print_usage();
        return Err("quantize-mixed requires an FP32 source and compact destination".into());
    }
    if args[0] == args[1] {
        return Err("source and destination checkpoint paths must differ".into());
    }
    let source = Path::new(&args[0]);
    let destination = Path::new(&args[1]);
    if destination.exists() {
        return Err("compact destination already exists; choose another path".into());
    }
    let (model, tokenizer) =
        load_checkpoint(source).map_err(|error| format!("cannot load FP32 checkpoint: {error}"))?;
    let source_bytes = fs::metadata(source)
        .map_err(|error| format!("cannot inspect source checkpoint: {error}"))?
        .len();
    save_compact_checkpoint(destination, &model, &tokenizer)
        .map_err(|error| format!("cannot save compact checkpoint: {error}"))?;
    let destination_bytes = fs::metadata(destination)
        .map_err(|error| format!("cannot inspect compact checkpoint: {error}"))?
        .len();
    println!(
        "{}",
        serde_json::json!({
            "source_bytes": source_bytes,
            "compact_bytes": destination_bytes,
            "size_ratio": destination_bytes as f64 / source_bytes.max(1) as f64,
            "format": "AOIMX001",
            "quantization": "INT8 attention and embedding; group-wise packed INT4 FFN",
            "kv_cache": "per-token INT8 keys and values with FP32 scales",
            "note": "This reports checkpoint storage only. Runtime latency and energy require device-specific benchmarks and held-out quality evaluation."
        })
    );
    Ok(())
}

struct Options {
    resume: bool,
    vocab_size: usize,
    hidden_size: usize,
    layers: usize,
    heads: usize,
    context: usize,
    epochs: usize,
    sequence_length: usize,
    max_steps: usize,
    warmup_steps: usize,
    learning_rate: f32,
    min_learning_rate: f32,
    seed: u64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            resume: false,
            vocab_size: 1024,
            hidden_size: 128,
            layers: 4,
            heads: 4,
            context: 256,
            epochs: 1,
            sequence_length: 128,
            max_steps: 0,
            warmup_steps: 20,
            learning_rate: 3.0e-4,
            min_learning_rate: 3.0e-5,
            seed: 0xA01_2026,
        }
    }
}

fn parse_options(args: &[String]) -> Result<Options, String> {
    let mut options = Options::default();
    let mut index = 0usize;
    while index < args.len() {
        let key = args[index].as_str();
        if key == "--resume" {
            options.resume = true;
            index += 1;
            continue;
        }
        let value = args
            .get(index + 1)
            .ok_or_else(|| format!("missing value for {key}"))?;
        match key {
            "--vocab" => options.vocab_size = parse_usize(value, key)?,
            "--hidden" => options.hidden_size = parse_usize(value, key)?,
            "--layers" => options.layers = parse_usize(value, key)?,
            "--heads" => options.heads = parse_usize(value, key)?,
            "--context" => options.context = parse_usize(value, key)?,
            "--epochs" => options.epochs = parse_usize(value, key)?,
            "--sequence-length" => options.sequence_length = parse_usize(value, key)?,
            "--max-steps" => options.max_steps = parse_usize(value, key)?,
            "--warmup-steps" => options.warmup_steps = parse_usize(value, key)?,
            "--learning-rate" => options.learning_rate = parse_f32(value, key)?,
            "--min-learning-rate" => options.min_learning_rate = parse_f32(value, key)?,
            "--seed" => {
                options.seed = value
                    .parse()
                    .map_err(|_| "seed must be an unsigned integer".to_owned())?
            }
            _ => return Err(format!("unknown option: {key}")),
        }
        index += 2;
    }
    if options.vocab_size < 258
        || options.vocab_size > 65536
        || options.hidden_size < 8
        || options.hidden_size > 2048
        || options.layers == 0
        || options.layers > 32
        || options.heads == 0
        || options.heads > 32
        || options.context < 2
        || options.context > 4096
        || options.epochs == 0
        || options.epochs > 100000
        || options.sequence_length < 2
        || options.sequence_length > options.context
        || options.warmup_steps > 10_000_000
        || !options.learning_rate.is_finite()
        || options.learning_rate <= 0.0
        || !options.min_learning_rate.is_finite()
        || options.min_learning_rate < 0.0
        || options.min_learning_rate > options.learning_rate
    {
        return Err("one or more training options are outside supported bounds".into());
    }
    Ok(options)
}

fn parse_usize(value: &str, name: &str) -> Result<usize, String> {
    value
        .parse::<usize>()
        .map_err(|_| format!("{name} must be an unsigned integer"))
}

fn parse_f32(value: &str, name: &str) -> Result<f32, String> {
    let parsed = value
        .parse::<f32>()
        .map_err(|_| format!("{name} must be numeric"))?;
    if !parsed.is_finite() {
        return Err(format!("{name} must be finite"));
    }
    Ok(parsed)
}

fn read_corpus(path: &Path) -> Result<String, String> {
    let metadata =
        fs::metadata(path).map_err(|error| format!("cannot read corpus metadata: {error}"))?;
    if metadata.len() == 0 || metadata.len() > MAX_CORPUS_BYTES {
        return Err(format!(
            "corpus must be between 1 byte and {} MiB",
            MAX_CORPUS_BYTES / 1024 / 1024
        ));
    }
    fs::read_to_string(path).map_err(|error| format!("corpus must be readable UTF-8 text: {error}"))
}

fn print_usage() {
    eprintln!(
        "AOI Native LLM\n\
         Train:       aoi-train train <corpus.txt> <checkpoint.aoi> [options]\n\
         Train chat:  aoi-train train-chat <conversations.jsonl> <checkpoint.aoi> [options]\n\
         Evaluate:    aoi-train evaluate <checkpoint.aoi> <held-out.txt> [sequence-length]\n\
         Evaluate chat: aoi-train evaluate-chat <checkpoint.aoi> <held-out.jsonl> [sequence-length]\n\
         Evaluate Q8: aoi-train evaluate-q8 <checkpoint.aoiq8> <held-out.txt> [sequence-length]\n\
         Evaluate compact: aoi-train evaluate-mixed <checkpoint.aoimx> <held-out.txt> [sequence-length]\n\
         Compare precision: aoi-train compare-precision <checkpoint.aoi> <held-out.txt> [sequence-length]\\n\\
         Analyze shared-row: aoi-train analyze-shared-row <checkpoint.aoi> [codebook-size] [residuals-per-row] [iterations]\n\
         Inspect:  aoi-train inspect <checkpoint.aoi|checkpoint.aoiq8|checkpoint.aoimx>\n\
         Quantize Q8: aoi-train quantize <checkpoint.aoi> <checkpoint.aoiq8>\n\
         Quantize compact: aoi-train quantize-mixed <checkpoint.aoi> <checkpoint.aoimx>"
    );
}
