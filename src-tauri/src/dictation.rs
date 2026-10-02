//! Push-to-talk dictation: microphone capture, transcription and typing.

#[cfg(target_os = "macos")]
use crate::platform::prompt_for_accessibility;
use crate::platform::{accessibility_trusted, copy_to_clipboard, type_text_sync};
use crate::whisper::{
    transcribe, warm_up, whisper_params, SharedState, DICTATION_PROMPT, WARMUP_AFTER_IDLE,
};
use crate::{analytics, audio, notify, AppState};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use parking_lot::Mutex;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use tauri::{Emitter, Manager};

/// Wrapper to make `cpal::Stream` `Send` so it can live in `AppState`.
pub(crate) struct SendStream(#[allow(dead_code)] cpal::Stream);
#[allow(unsafe_code)]
unsafe impl Send for SendStream {}

/// Build and start the microphone stream. Samples are downmixed to mono and
/// appended to `buffer` at the device's native rate.
pub(crate) fn open_mic_stream(
    buffer: &Arc<Mutex<Vec<f32>>>,
) -> Result<(cpal::Stream, usize, String), String> {
    let device = cpal::default_host()
        .default_input_device()
        .ok_or_else(|| "No input device available".to_string())?;
    let config = device
        .default_input_config()
        .map_err(|e| format!("Could not get default input config: {e}"))?;

    let channels = usize::from(config.channels());
    let rate = config.sample_rate() as usize;
    // Hard cap so a stuck shortcut can't grow the buffer without bound.
    let max_samples = rate * 60 * 5;
    let stream_config: cpal::StreamConfig = config.clone().into();
    let err_fn = |err| eprintln!("[dictation] stream error: {err}");

    macro_rules! input_stream {
        ($t:ty, $conv:expr) => {{
            let buf = buffer.clone();
            device.build_input_stream(
                &stream_config,
                move |data: &[$t], _: &_| {
                    let mut b = buf.lock();
                    if b.len() < max_samples {
                        audio::push_mono(&mut b, data, channels, $conv);
                    }
                },
                err_fn,
                None,
            )
        }};
    }

    let stream = match config.sample_format() {
        cpal::SampleFormat::F32 => input_stream!(f32, |s: f32| s),
        cpal::SampleFormat::I16 => input_stream!(i16, |s: i16| f32::from(s) / f32::from(i16::MAX)),
        cpal::SampleFormat::U16 => input_stream!(u16, |s: u16| {
            (f32::from(s) / f32::from(u16::MAX)) * 2.0 - 1.0
        }),
        other => return Err(format!("Unsupported sample format {other:?}")),
    }
    .map_err(|e| format!("Failed to build audio stream: {e}"))?;

    stream
        .play()
        .map_err(|e| format!("Failed to start audio stream: {e}"))?;
    let name = device
        .description()
        .map_or_else(|_| "unknown device".to_string(), |d| d.name().to_string());
    Ok((stream, rate, name))
}

/// Start dictation. Returns `false` (and tells the user why) if recording
/// could not start. Never blocks on model loading.
pub(crate) fn start_recording(app_handle: tauri::AppHandle) -> bool {
    let state = app_handle.state::<AppState>();
    if state.is_recording.load(Ordering::SeqCst) {
        return true;
    }

    if state.context.lock().is_none() {
        eprintln!("[dictation] model not loaded yet");
        notify(
            &app_handle,
            "Wisp is still loading its speech model. Try again in a moment.",
        );
        return false;
    }

    // Start audio capture first so the first word isn't clipped.
    state.audio_buffer.lock().clear();
    let (stream, rate, device) = match open_mic_stream(&state.audio_buffer) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[dictation] {e}");
            notify(
                &app_handle,
                "Wisp needs Microphone access to record. Open System Settings to grant it.",
            );
            let _ = app_handle.emit("permission-needed", "microphone");
            return false;
        }
    };
    *state.stream.lock() = Some(SendStream(stream));
    state.input_rate.store(rate, Ordering::SeqCst);
    state.is_recording.store(true, Ordering::SeqCst);
    eprintln!("[dictation] recording from {device} @ {rate}Hz");

    // If the model has been idle, wake the GPU / Neural Engine while the user
    // is still talking instead of after they release the shortcut.
    if state.last_inference.lock().elapsed() > WARMUP_AFTER_IDLE {
        let wstate = state.dictation_state.clone();
        let last = state.last_inference.clone();
        thread::spawn(move || {
            let mut guard = wstate.lock();
            // A quick release may already have run the real transcription.
            if last.lock().elapsed() <= WARMUP_AFTER_IDLE {
                return;
            }
            if let Some(ws) = guard.as_mut() {
                warm_up(ws);
                *last.lock() = Instant::now();
            }
        });
    }

    // Volume meter for the indicator.
    let volume_app = app_handle.clone();
    let is_rec = state.is_recording.clone();
    let buffer = state.audio_buffer.clone();
    let window = rate / 10;
    thread::spawn(move || {
        while is_rec.load(Ordering::SeqCst) {
            thread::sleep(Duration::from_millis(50));
            let level = {
                let buf = buffer.lock();
                audio::rms(&buf[buf.len().saturating_sub(window)..])
            };
            let _ = volume_app.emit("volume-level", (level * 25.0_f32).min(1.0));
        }
    });

    true
}

/// Transcribe a finished dictation on the shared state. Errors are short
/// reason codes for analytics.
pub(crate) fn transcribe_dictation(
    wstate: &SharedState,
    last_inference: &Mutex<Instant>,
    audio: Vec<f32>,
    language: &str,
    released_at: Instant,
) -> Result<String, &'static str> {
    let audio = audio::prepare_for_whisper(audio).ok_or("no_voice_activity")?;
    let mut guard = wstate.lock();
    let ws = guard.as_mut().ok_or("whisper_unavailable")?;
    let started = Instant::now();
    let text =
        transcribe(ws, whisper_params(language, Some(DICTATION_PROMPT)), &audio).map_err(|e| {
            eprintln!("[dictation] {e}");
            "whisper_error"
        })?;
    *last_inference.lock() = Instant::now();
    eprintln!(
        "[dictation] {:.1}s of audio -> {} chars in {:?} ({:?} after release)",
        audio.len() as f32 / audio::WHISPER_RATE as f32,
        text.chars().count(),
        started.elapsed(),
        released_at.elapsed(),
    );
    if text.is_empty() {
        Err("empty_text")
    } else {
        Ok(text)
    }
}

/// Stop dictation and transcribe in the background. Returns `true` if a
/// recording was in progress (and `processing-complete` will follow).
pub(crate) fn stop_recording(app_handle: tauri::AppHandle) -> bool {
    let state = app_handle.state::<AppState>();
    if !state.is_recording.swap(false, Ordering::SeqCst) {
        return false;
    }
    let released_at = Instant::now();
    drop(state.stream.lock().take());

    let raw = std::mem::take(&mut *state.audio_buffer.lock());
    let input_rate = state.input_rate.load(Ordering::SeqCst);
    let language = state.settings.lock().language.clone();
    let wstate = state.dictation_state.clone();
    let last_inference = state.last_inference.clone();
    let app = app_handle.clone();

    thread::spawn(move || {
        let audio = audio::resample_to_16k(&raw, input_rate);
        let result = transcribe_dictation(&wstate, &last_inference, audio, &language, released_at);
        let outcome = match result {
            Ok(text) if accessibility_trusted() => match type_text_sync(&text) {
                Ok(()) => "success",
                Err(e) => {
                    eprintln!("[dictation] typing failed: {e}");
                    "type_error"
                }
            },
            Ok(text) => {
                // Without Accessibility we can't type, but don't lose the text.
                eprintln!("[dictation] accessibility not granted — copied to clipboard instead");
                let copied = copy_to_clipboard(&text).is_ok();
                notify(
                    &app,
                    if copied {
                        "Copied to the clipboard — paste with ⌘V. Allow Wisp in Privacy & Security → Accessibility to have it typed for you."
                    } else {
                        "Wisp needs Accessibility access to type for you. Allow it in Privacy & Security → Accessibility."
                    },
                );
                #[cfg(target_os = "macos")]
                prompt_for_accessibility();
                let _ = app.emit("permission-needed", "accessibility");
                "accessibility_missing"
            }
            Err(reason) => reason,
        };
        analytics::track(
            "processing_complete",
            Some(serde_json::json!({ "result": outcome })),
        );
        let _ = app.emit("processing-complete", ());
    });

    true
}
