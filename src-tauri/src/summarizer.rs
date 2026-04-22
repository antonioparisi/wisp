//! Local LLM summary generation using llama.cpp.
//!
//! Uses a small instruct model (Llama-3.2-1B-Instruct) to generate meeting
//! summaries and action items from transcripts. Runs entirely on-device.

use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{AddBos, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::LogOptions;
use parking_lot::Mutex;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::pin::pin;
use std::sync::Arc;
use tauri::Emitter;

const SUMMARY_MODEL_URL: &str =
    "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf";
const SUMMARY_MODEL_FILENAME: &str = "Llama-3.2-1B-Instruct-Q4_K_M.gguf";

/// Shared state for the summarizer: once loaded, reused across requests.
pub(crate) struct SummarizerState {
    backend: LlamaBackend,
    model: LlamaModel,
}

#[allow(unsafe_code)]
unsafe impl Send for SummarizerState {}
#[allow(unsafe_code)]
unsafe impl Sync for SummarizerState {}

impl SummarizerState {
    /// Load the summary model from disk. Returns `None` if the model file is missing.
    pub(crate) fn load(model_dir: &PathBuf) -> Option<Self> {
        let model_path = model_dir.join(SUMMARY_MODEL_FILENAME);
        if !model_path.exists() {
            return None;
        }

        let backend = LlamaBackend::init().ok()?;
        let _ = llama_cpp_2::send_logs_to_tracing(LogOptions::default().with_logs_enabled(false));

        let model_params = pin!(LlamaModelParams::default());
        let model = LlamaModel::load_from_file(&backend, model_path, &model_params).ok()?;

        Some(Self { backend, model })
    }

    /// Generate a summary and action items from a meeting transcript.
    ///
    /// Returns `(summary, action_items)` or an error string.
    pub(crate) fn generate(&self, transcript: &str) -> Result<(String, String), String> {
        let prompt = build_summary_prompt(transcript);

        let mut ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(4096));
        ctx_params = ctx_params.with_n_threads(4);

        let mut ctx = self
            .model
            .new_context(&self.backend, ctx_params)
            .map_err(|e| format!("context error: {:?}", e))?;

        let tokens_list = self
            .model
            .str_to_token(&prompt, AddBos::Always)
            .map_err(|e| format!("tokenize error: {:?}", e))?;

        let n_len = 1024i32; // max output tokens
        let n_cxt = ctx.n_ctx() as i32;
        let n_kv_req = tokens_list.len() as i32 + n_len;
        if n_kv_req > n_cxt {
            return Err("Transcript too long for summary model context window".to_string());
        }

        let mut batch = LlamaBatch::new(512, 1);
        let last_index: i32 = (tokens_list.len() - 1) as i32;
        for (i, token) in (0_i32..).zip(tokens_list.into_iter()) {
            let is_last = i == last_index;
            batch.add(token, i, &[0], is_last)
                .map_err(|e| format!("batch error: {:?}", e))?;
        }

        ctx.decode(&mut batch)
            .map_err(|e| format!("decode error: {:?}", e))?;

        let mut n_cur = batch.n_tokens();
        let mut sampler = LlamaSampler::chain_simple([
            LlamaSampler::dist(42),
            LlamaSampler::greedy(),
        ]);

        let mut decoder = encoding_rs::UTF_8.new_decoder();
        let mut output = String::new();

        while n_cur <= n_len {
            let token = sampler.sample(&ctx, batch.n_tokens() - 1);
            sampler.accept(token);

            if self.model.is_eog_token(token) {
                break;
            }

            let piece = self
                .model
                .token_to_piece(token, &mut decoder, true, None)
                .map_err(|e| format!("token to piece: {:?}", e))?;
            output.push_str(&piece);

            batch.clear();
            batch
                .add(token, n_cur, &[0], true)
                .map_err(|e| format!("batch error: {:?}", e))?;

            n_cur += 1;
            ctx.decode(&mut batch)
                .map_err(|e| format!("decode error: {:?}", e))?;
        }

        parse_summary_output(&output)
    }
}

/// Wraps `SummarizerState` in a thread-safe handle.
pub(crate) type SummarizerHandle = Arc<Mutex<Option<SummarizerState>>>;

/// Build a concise prompt for the instruct model.
fn build_summary_prompt(transcript: &str) -> String {
    format!(
        "<|start_header_id|>user<|end_header_id|>\n\
         Summarize the following meeting transcript. Then list action items.\n\
         Format your response exactly like this:\n\
         SUMMARY:\n\
         <concise summary>\n\
         \n\
         ACTION ITEMS:\n\
         - <item 1>\n\
         - <item 2>\n\
         \n\
         Transcript:\n\
         {}\n\
         <|eot_id|>\n\
         <|start_header_id|>assistant<|end_header_id|>\n",
        transcript
    )
}

/// Parse the model output into (summary, action_items).
fn parse_summary_output(output: &str) -> Result<(String, String), String> {
    let lower = output.to_lowercase();
    let summary_start = lower.find("summary:").unwrap_or(0);
    let actions_start = lower.find("action items:");

    let summary = if let Some(actions_pos) = actions_start {
        output[summary_start + 8..actions_pos].trim().to_string()
    } else {
        output[summary_start + 8..].trim().to_string()
    };

    let action_items = if let Some(actions_pos) = actions_start {
        output[actions_pos + 13..].trim().to_string()
    } else {
        String::new()
    };

    if summary.is_empty() && action_items.is_empty() {
        return Err("Model produced empty output".to_string());
    }

    Ok((summary, action_items))
}

/// Download the summary model if not present.
pub(crate) fn download_summary_model(
    app: &tauri::AppHandle,
) -> Result<(), String> {
    use std::io::{Read, Write};

    let dest = crate::support_dir().join(SUMMARY_MODEL_FILENAME);
    if dest.exists() {
        return Ok(());
    }

    let client = reqwest::blocking::Client::builder()
        .timeout(None)
        .build()
        .map_err(|e| e.to_string())?;

    let resp = client
        .get(SUMMARY_MODEL_URL)
        .send()
        .map_err(|e| format!("Request failed: {}", e))?;

    if !resp.status().is_success() {
        return Err(format!("HTTP {} for summary model", resp.status()));
    }

    let total = resp.content_length().unwrap_or(0);
    eprintln!("Downloading summary model: {:.2} MB", total as f64 / 1e6);

    let part_path = dest.with_extension("part");
    let mut file = std::fs::File::create(&part_path)
        .map_err(|e| format!("Cannot create file: {}", e))?;

    let mut stream = resp;
    let mut downloaded: u64 = 0;
    let mut buf = vec![0u8; 256 * 1024];
    let mut last_emit = std::time::Instant::now();

    loop {
        let n = match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) => {
                let _ = std::fs::remove_file(&part_path);
                return Err(format!("Read error: {}", e));
            }
        };
        file.write_all(&buf[..n]).map_err(|e| {
            let _ = std::fs::remove_file(&part_path);
            format!("Write error: {}", e)
        })?;
        downloaded += n as u64;

        if last_emit.elapsed() >= std::time::Duration::from_millis(100) {
            let percent = if total > 0 {
                (downloaded as f64 / total as f64 * 100.0).min(100.0) as f32
            } else {
                0.0
            };
            let _ = app.emit(
                "summary-model-download-progress",
                serde_json::json!({
                    "downloaded": downloaded,
                    "total": total,
                    "percent": percent,
                }),
            );
            last_emit = std::time::Instant::now();
        }
    }

    std::fs::rename(&part_path, &dest)
        .map_err(|e| format!("Failed to finalize summary model: {}", e))?;

    eprintln!("Summary model download complete");
    let _ = app.emit("summary-model-download-complete", ());
    Ok(())
}
