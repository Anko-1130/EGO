use std::env;
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use aoi_llm::{load_inference_checkpoint, GenerationConfig, BOS_ID};

fn percentile(sorted: &[u128], numerator: usize, denominator: usize) -> u128 {
    if sorted.is_empty() {
        return 0;
    }
    let index = ((sorted.len() - 1) * numerator).div_ceil(denominator);
    sorted[index]
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let model_path = args
        .next()
        .map(PathBuf::from)
        .ok_or("usage: aoi-bench <checkpoint> <prompt> [iterations] [max-new-tokens] [temperature] [top-k] [top-p]")?;
    let prompt = args.next().ok_or("prompt is required")?;
    let iterations: usize = args.next().unwrap_or_else(|| "5".into()).parse()?;
    let max_new_tokens: usize = args.next().unwrap_or_else(|| "32".into()).parse()?;
    let temperature: f32 = args.next().unwrap_or_else(|| "0.0".into()).parse()?;
    let top_k: usize = args.next().unwrap_or_else(|| "1".into()).parse()?;
    let top_p: f32 = args.next().unwrap_or_else(|| "1.0".into()).parse()?;
    if args.next().is_some() {
        return Err("too many arguments; see aoi-bench usage".into());
    }
    if iterations == 0 || max_new_tokens == 0 {
        return Err("iterations and max-new-tokens must be greater than zero".into());
    }
    if iterations > 10_000 {
        return Err("iterations must not exceed 10000".into());
    }
    if !temperature.is_finite() || !(0.0..=1.5).contains(&temperature) {
        return Err("temperature must be finite and between 0.0 and 1.5".into());
    }
    if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) {
        return Err("top-p must be finite and between 0.0 and 1.0".into());
    }

    let checkpoint_bytes = std::fs::metadata(&model_path)?.len();
    let load_started = Instant::now();
    let (model, tokenizer) = load_inference_checkpoint(&model_path)?;
    let checkpoint_load_ms = load_started.elapsed().as_secs_f64() * 1000.0;
    let first_encoding_started = Instant::now();
    let first_encoded = tokenizer.encode(&prompt);
    let prompt_token_count = first_encoded.len();
    let mut encoding_latencies = Vec::with_capacity(iterations);
    encoding_latencies.push(first_encoding_started.elapsed().as_nanos());
    let mut prompt_ids = vec![BOS_ID];
    prompt_ids.extend(first_encoded);
    for _ in 1..iterations {
        let encoding_started = Instant::now();
        let encoded = tokenizer.encode(&prompt);
        std::hint::black_box(encoded);
        encoding_latencies.push(encoding_started.elapsed().as_nanos());
    }
    if prompt_ids.len() >= model.config().max_seq_len {
        return Err("prompt must leave at least one token of model context".into());
    }
    encoding_latencies.sort_unstable();
    let encoding_total_ns: u128 = encoding_latencies.iter().sum();
    let encoding_total_seconds = encoding_total_ns as f64 / 1_000_000_000.0;
    let tokenizer_tokens_per_second = if encoding_total_seconds > 0.0 {
        (prompt_token_count.saturating_mul(iterations)) as f64 / encoding_total_seconds
    } else {
        0.0
    };
    let tokenizer_bytes_per_second = if encoding_total_seconds > 0.0 {
        (prompt.len().saturating_mul(iterations)) as f64 / encoding_total_seconds
    } else {
        0.0
    };

    let generation = GenerationConfig {
        max_new_tokens: max_new_tokens.min(model.config().max_seq_len - prompt_ids.len()),
        temperature,
        top_k,
        top_p,
        repetition_penalty: 1.0,
        repetition_window: 0,
        seed: 1,
        stop_at_eos: true,
    };

    // One untimed run warms instruction/data paths; it is excluded from results.
    let _ = model.generate(&prompt_ids, &generation)?;
    let mut latencies = Vec::with_capacity(iterations);
    let mut generated_tokens = 0usize;
    for _ in 0..iterations {
        let started = Instant::now();
        let output = model.generate(&prompt_ids, &generation)?;
        latencies.push(started.elapsed().as_nanos());
        generated_tokens =
            generated_tokens.saturating_add(output.len().saturating_sub(prompt_ids.len()));
    }

    latencies.sort_unstable();
    let total_ns: u128 = latencies.iter().sum();
    let total_seconds = total_ns as f64 / 1_000_000_000.0;
    let tokens_per_second = if total_seconds > 0.0 {
        generated_tokens as f64 / total_seconds
    } else {
        0.0
    };
    let config = model.config();
    let parameter_count = config.parameter_count();

    println!("AOI native inference benchmark");
    println!("model_layers={}", config.num_layers);
    println!("hidden_size={}", config.hidden_size);
    println!("vocab_size={}", config.vocab_size);
    println!("context_limit={}", config.max_seq_len);
    println!("parameters={parameter_count}");
    println!("fp32_parameter_bytes={}", parameter_count.saturating_mul(4));
    println!("checkpoint_bytes={checkpoint_bytes}");
    println!("quantized_weight_bytes={}", model.weight_storage_bytes());
    println!("checkpoint_load_ms={checkpoint_load_ms:.3}");
    println!("inference_weights={}", model.quantization_profile());
    println!(
        "kv_cache_bytes_per_token={}",
        model.kv_cache_bytes_per_token()
    );
    println!("prompt_tokens={}", prompt_ids.len());
    println!("tokenizer_encoding_iterations={iterations}");
    println!(
        "tokenizer_encoding_ms_p50={:.3}",
        percentile(&encoding_latencies, 50, 100) as f64 / 1_000_000.0
    );
    println!(
        "tokenizer_encoding_ms_p95={:.3}",
        percentile(&encoding_latencies, 95, 100) as f64 / 1_000_000.0
    );
    println!("tokenizer_tokens_per_second={tokenizer_tokens_per_second:.3}");
    println!("tokenizer_bytes_per_second={tokenizer_bytes_per_second:.3}");
    println!("iterations={iterations}");
    println!("max_new_tokens={}", generation.max_new_tokens);
    println!("temperature={}", generation.temperature);
    println!("top_k={}", generation.top_k);
    println!("top_p={}", generation.top_p);
    println!("generated_tokens={generated_tokens}");
    println!("tokens_per_second={tokens_per_second:.3}");
    println!(
        "latency_ms_p50={:.3}",
        percentile(&latencies, 50, 100) as f64 / 1_000_000.0
    );
    println!(
        "latency_ms_p95={:.3}",
        percentile(&latencies, 95, 100) as f64 / 1_000_000.0
    );
    println!("power_watts=not_measured");
    println!("energy_joules=not_measured");
    Ok(())
}
