//! Whisper inference helpers shared by dictation and meeting transcription.

use crate::audio;
use parking_lot::Mutex;
use std::sync::{Arc, OnceLock};
use std::thread;
use std::time::{Duration, Instant};
use whisper_rs::{FullParams, WhisperState};

/// A whisper decoder state shared between threads (None until the model loads).
pub(crate) type SharedState = Arc<Mutex<Option<WhisperState>>>;

/// Number of CPU threads to use for Whisper decoding.
/// On Apple Silicon we target performance (P) cores only for lowest latency.
pub(crate) fn whisper_threads() -> i32 {
    static THREADS: OnceLock<i32> = OnceLock::new();
    *THREADS.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            if let Ok(out) = std::process::Command::new("sysctl")
                .args(["-n", "hw.perflevel0.physicalcpu"])
                .output()
            {
                if let Ok(n) = String::from_utf8_lossy(&out.stdout).trim().parse::<i32>() {
                    return n.clamp(1, 8);
                }
            }
        }
        thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 6).try_into().unwrap_or(4))
    })
}

pub(crate) const DICTATION_PROMPT: &str = "The user is dictating text to type. \
Common content includes code, technical terms, function names, file paths, \
bullet points, numbered lists, and quoted phrases. \
Transcribe exactly what is said using appropriate formatting.";

/// After this much idle time the GPU / Neural Engine and the model pages may
/// have been released by macOS, so the next recording warms them up first.
pub(crate) const WARMUP_AFTER_IDLE: Duration = Duration::from_secs(45);

/// Common decoder parameters. Greedy decoding, no timestamps and no
/// temperature fallback keep latency predictable for short clips.
pub(crate) fn whisper_params<'a>(language: &'a str, prompt: Option<&str>) -> FullParams<'a, 'a> {
    let mut params = FullParams::new(whisper_rs::SamplingStrategy::Greedy { best_of: 1 });
    params.set_language(if language == "auto" {
        None
    } else {
        Some(language)
    });
    params.set_n_threads(whisper_threads());
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    params.set_no_timestamps(true);
    params.set_no_context(true);
    params.set_temperature_inc(0.0);
    if let Some(p) = prompt {
        params.set_initial_prompt(p);
    }
    params
}

/// Run a full transcription on `wstate` and return the trimmed text.
pub(crate) fn transcribe(
    wstate: &mut WhisperState,
    params: FullParams<'_, '_>,
    audio: &[f32],
) -> Result<String, String> {
    wstate
        .full(params, audio)
        .map_err(|e| format!("whisper error: {e:?}"))?;
    let text: String = wstate.as_iter().map(|seg| seg.to_string()).collect();
    Ok(text.trim().to_string())
}

/// Run a throwaway inference on silence so the encoder (Metal / Core ML on the
/// Neural Engine) is resident before real audio arrives.
pub(crate) fn warm_up(wstate: &mut WhisperState) {
    let started = Instant::now();
    let silence = vec![0.0f32; audio::WHISPER_RATE + audio::WHISPER_RATE / 10];
    let mut params = whisper_params("en", None);
    params.set_max_tokens(1);
    params.set_single_segment(true);
    let _ = wstate.full(params, &silence);
    eprintln!("[whisper] warm-up took {:?}", started.elapsed());
}
