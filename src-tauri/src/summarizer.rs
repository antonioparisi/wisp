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
use std::path::Path;
use std::pin::pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tauri::Emitter;

const SUMMARY_MODEL_URL: &str =
    "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf";
pub(crate) const SUMMARY_MODEL_FILENAME: &str = "Llama-3.2-1B-Instruct-Q4_K_M.gguf";

/// Max tokens generated per completion.
const MAX_OUTPUT_TOKENS: usize = 768;
/// Largest context window we allocate (KV cache for a 1B model at 16k ≈ 512 MB).
const MAX_CTX_TOKENS: usize = 16_384;
/// Prompt tokens are fed to llama.cpp in batches of this size.
const BATCH_SIZE: usize = 512;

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
    pub(crate) fn load(model_dir: &Path) -> Option<Self> {
        let model_path = model_dir.join(SUMMARY_MODEL_FILENAME);
        if !model_path.exists() {
            return None;
        }

        let backend = LlamaBackend::init()
            .map_err(|e| eprintln!("[summary] backend init failed: {e:?}"))
            .ok()?;
        let () = llama_cpp_2::send_logs_to_tracing(LogOptions::default().with_logs_enabled(false));

        let model_params = pin!(LlamaModelParams::default());
        let model = LlamaModel::load_from_file(&backend, model_path, &model_params)
            .map_err(|e| eprintln!("[summary] model load failed: {e:?}"))
            .ok()?;

        Some(Self { backend, model })
    }

    /// Generate a summary and action items from a meeting transcript.
    ///
    /// Transcripts that don't fit the context window are summarized in
    /// chunks first, then the partial summaries are merged.
    ///
    /// Returns `(summary, action_items)` or an error string.
    pub(crate) fn generate(&self, transcript: &str) -> Result<(String, String), String> {
        let budget = MAX_CTX_TOKENS - MAX_OUTPUT_TOKENS - 256; // room for instructions
        let n_tokens = self.count_tokens(transcript)?;

        let text = if n_tokens <= budget {
            transcript.to_string()
        } else {
            // Map: summarize roughly equal slices. Reduce: summarize the notes.
            let n_chunks = n_tokens.div_ceil(budget);
            let chunk_chars = transcript.len().div_ceil(n_chunks);
            let mut notes = String::new();
            for chunk in split_on_whitespace(transcript, chunk_chars) {
                let part = self.complete(&build_notes_prompt(chunk))?;
                notes.push_str(part.trim());
                notes.push_str("\n\n");
            }
            notes
        };

        let prompt = format!("{}SUMMARY:\n", build_summary_prompt(&text));
        let completion = self.complete(&prompt)?;
        parse_summary_output(&format!("SUMMARY:\n{completion}"))
    }

    fn count_tokens(&self, text: &str) -> Result<usize, String> {
        self.model
            .str_to_token(text, AddBos::Never)
            .map(|t| t.len())
            .map_err(|e| format!("tokenize error: {e:?}"))
    }

    /// Run a single greedy completion for `prompt`.
    #[allow(clippy::cast_possible_wrap)]
    fn complete(&self, prompt: &str) -> Result<String, String> {
        let tokens = self
            .model
            .str_to_token(prompt, AddBos::Always)
            .map_err(|e| format!("tokenize error: {e:?}"))?;
        if tokens.is_empty() {
            return Err("Empty prompt".to_string());
        }

        let n_ctx = tokens.len() + MAX_OUTPUT_TOKENS;
        if n_ctx > MAX_CTX_TOKENS {
            return Err("Transcript too long for summary model context window".to_string());
        }

        let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(8)) as i32;
        // All positions are bounded by MAX_CTX_TOKENS, so the i32 casts below can't wrap.
        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(n_ctx as u32))
            .with_n_batch(BATCH_SIZE as u32)
            .with_n_threads(threads)
            .with_n_threads_batch(threads);

        let mut ctx = self
            .model
            .new_context(&self.backend, ctx_params)
            .map_err(|e| format!("context error: {e:?}"))?;

        // Prefill the prompt in n_batch-sized pieces; only the very last token needs logits.
        let mut batch = LlamaBatch::new(BATCH_SIZE, 1);
        let last_index = tokens.len() - 1;
        for (chunk_idx, chunk) in tokens.chunks(BATCH_SIZE).enumerate() {
            batch.clear();
            for (offset, &token) in chunk.iter().enumerate() {
                let pos = chunk_idx * BATCH_SIZE + offset;
                batch
                    .add(token, pos as i32, &[0], pos == last_index)
                    .map_err(|e| format!("batch error: {e:?}"))?;
            }
            ctx.decode(&mut batch)
                .map_err(|e| format!("decode error: {e:?}"))?;
        }

        let mut sampler = LlamaSampler::greedy();
        let mut decoder = encoding_rs::UTF_8.new_decoder();
        let mut output = String::new();
        for n_cur in tokens.len()..tokens.len() + MAX_OUTPUT_TOKENS {
            let token = sampler.sample(&ctx, batch.n_tokens() - 1);
            sampler.accept(token);

            if self.model.is_eog_token(token) {
                break;
            }

            let piece = self
                .model
                .token_to_piece(token, &mut decoder, true, None)
                .map_err(|e| format!("token to piece: {e:?}"))?;
            output.push_str(&piece);

            batch.clear();
            batch
                .add(token, n_cur as i32, &[0], true)
                .map_err(|e| format!("batch error: {e:?}"))?;
            ctx.decode(&mut batch)
                .map_err(|e| format!("decode error: {e:?}"))?;
        }

        Ok(output)
    }
}

/// Wraps `SummarizerState` in a thread-safe handle.
pub(crate) type SummarizerHandle = Arc<Mutex<Option<SummarizerState>>>;

/// Split `text` into pieces of roughly `max_bytes`, breaking on whitespace.
fn split_on_whitespace(text: &str, max_bytes: usize) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = text.trim();
    while rest.len() > max_bytes {
        let mut cut = max_bytes;
        while cut > 0 && !rest.is_char_boundary(cut) {
            cut -= 1;
        }
        match rest[..cut].rfind(char::is_whitespace) {
            Some(ws) if ws > 0 => cut = ws,
            _ if cut == 0 => cut = rest.len(),
            _ => {}
        }
        out.push(&rest[..cut]);
        rest = rest[cut..].trim_start();
    }
    if !rest.is_empty() {
        out.push(rest);
    }
    out
}

fn chat_prompt(instructions: &str, transcript: &str) -> String {
    format!(
        "<|start_header_id|>user<|end_header_id|>\n\n\
         {instructions}\n\n\
         Transcript:\n\
         {transcript}<|eot_id|>\
         <|start_header_id|>assistant<|end_header_id|>\n\n"
    )
}

/// Prompt used for the "map" step on long transcripts.
fn build_notes_prompt(transcript: &str) -> String {
    chat_prompt(
        "Write concise bullet-point notes of this part of a meeting transcript. \
         Keep every decision, owner, deadline and open question.",
        transcript,
    )
}

/// Build a concise prompt for the instruct model.
fn build_summary_prompt(transcript: &str) -> String {
    chat_prompt(
        "Summarize the following meeting transcript. Then list action items.\n\
         Format your response exactly like this:\n\
         SUMMARY:\n\
         <concise summary>\n\
         \n\
         ACTION ITEMS:\n\
         - <item 1>\n\
         - <item 2>",
        transcript,
    )
}

/// Parse the model output into (summary, `action_items`).
fn parse_summary_output(output: &str) -> Result<(String, String), String> {
    // ASCII lowercasing keeps byte offsets aligned with `output`.
    let lower = output.to_ascii_lowercase();
    let summary_start = lower.find("summary:").map_or(0, |i| i + "summary:".len());
    // Cut at the start of the line holding the header, so chatter like
    // "Here are the action items:" doesn't leak into the summary.
    let actions = lower[summary_start..]
        .find("action items:")
        .map(|i| summary_start + i)
        .map(|i| {
            (
                output[..i].rfind('\n').map_or(0, |nl| nl + 1),
                i + "action items:".len(),
            )
        });

    let summary_text = match actions {
        Some((line_start, _)) => &output[summary_start..line_start.max(summary_start)],
        None => &output[summary_start..],
    };
    // Drop preamble lines such as "Here is a concise summary of the meeting:".
    let summary = summary_text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.ends_with(':'))
        .collect::<Vec<_>>()
        .join("\n");

    let mut seen = std::collections::HashSet::new();
    let action_items = actions
        .map(|(_, body)| &output[body..])
        .unwrap_or_default()
        .lines()
        .map(|l| l.trim().trim_start_matches(['-', '*', '•']).trim())
        .filter(|l| !l.is_empty() && !l.ends_with(':'))
        .filter(|l| seen.insert(l.to_lowercase()))
        .map(|l| format!("- {l}"))
        .collect::<Vec<_>>()
        .join("\n");

    if summary.is_empty() && action_items.is_empty() {
        return Err("Model produced empty output".to_string());
    }

    Ok((summary, action_items))
}

static DOWNLOADING: AtomicBool = AtomicBool::new(false);

/// Download the summary model on a background thread unless it is already
/// present or a download is in flight. Emits `summary-model-download-error`
/// on failure.
pub(crate) fn spawn_summary_download(app: tauri::AppHandle) {
    if crate::models::support_dir()
        .join(SUMMARY_MODEL_FILENAME)
        .exists()
        || DOWNLOADING.swap(true, Ordering::SeqCst)
    {
        return;
    }
    std::thread::spawn(move || {
        if let Err(e) = download_summary_model(&app) {
            eprintln!("[summary] download failed: {e}");
            let _ = app.emit("summary-model-download-error", e);
        }
        DOWNLOADING.store(false, Ordering::SeqCst);
    });
}

/// Download the summary model if not present.
fn download_summary_model(app: &tauri::AppHandle) -> Result<(), String> {
    let dest = crate::models::support_dir().join(SUMMARY_MODEL_FILENAME);
    if dest.exists() {
        return Ok(());
    }
    crate::download::download_file(
        app,
        SUMMARY_MODEL_URL,
        &dest,
        "summary model",
        "summary-model-download-progress",
    )?;
    let _ = app.emit("summary-model-download-complete", ());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sections() {
        let (s, a) = parse_summary_output("SUMMARY:\nWe met.\n\nACTION ITEMS:\n- Ship it").unwrap();
        assert_eq!(s, "We met.");
        assert_eq!(a, "- Ship it");
    }

    #[test]
    fn drops_preambles_and_duplicate_actions() {
        let out = "SUMMARY:\nHere is a concise summary:\nWe met.\nHere are the action items:\n- Ship it\n* ship it\n- Test";
        let (s, a) = parse_summary_output(out).unwrap();
        assert_eq!(s, "We met.");
        assert_eq!(a, "- Ship it\n- Test");
    }

    #[test]
    fn parses_output_without_headers() {
        let (s, a) = parse_summary_output("Just a summary").unwrap();
        assert_eq!(s, "Just a summary");
        assert!(a.is_empty());
    }

    /// Runs the real model from `~/Library/Application Support/Wisp`.
    /// `cargo test --release -- --ignored summarizes_long_transcript --nocapture`
    #[test]
    #[ignore = "needs the downloaded summary model"]
    fn summarizes_long_transcript() {
        let state = SummarizerState::load(&crate::models::support_dir()).expect("summary model");
        let turns = [
            "Anna: Let's review the launch plan for the mobile app.",
            "Marco: The beta build is ready, but the payment flow still fails on older Android devices.",
            "Anna: Marco, please fix the payment bug by Friday.",
            "Lucia: Marketing needs final screenshots by next Tuesday.",
            "Anna: We agreed to move the public launch to the fifteenth of November.",
        ];
        // ~2,000 words: well past one 512-token prefill batch.
        let transcript = turns
            .iter()
            .cycle()
            .take(150)
            .copied()
            .collect::<Vec<_>>()
            .join(" ");
        let started = std::time::Instant::now();
        let (summary, actions) = state.generate(&transcript).expect("summary");
        eprintln!(
            "took {:?}\nSUMMARY:\n{summary}\nACTIONS:\n{actions}",
            started.elapsed()
        );
        assert!(!summary.is_empty());
    }

    #[test]
    fn splits_on_whitespace_and_char_boundaries() {
        let parts = split_on_whitespace("così è la vita perché sì", 8);
        assert!(parts.iter().all(|p| !p.is_empty()));
        assert_eq!(parts.join(" "), "così è la vita perché sì");
    }
}
