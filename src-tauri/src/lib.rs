//! Wisp — Local-first voice dictation and meeting transcription for macOS.
//!
//! Core modules:
//! - `meeting_capture` — System audio capture via `ScreenCaptureKit`.
//! - Audio pipeline — cpal microphone capture, resampling, VAD, Whisper inference.
//! - Tauri commands — Frontend IPC for settings, recording control, and transcripts.

#![warn(
    // Clippy lints
    clippy::all,
    clippy::pedantic,
    clippy::perf,
    clippy::style,
    clippy::complexity,
    clippy::correctness,
    // Documentation
    missing_docs,
    rustdoc::missing_crate_level_docs,
    // Code quality
    unreachable_pub,
    unused_qualifications,
    trivial_casts,
    trivial_numeric_casts,
    // Safety
    unsafe_code,
    // Catch common mistakes
    rust_2018_idioms,
    future_incompatible,
)]
// Allow specific pedantic lints that are too noisy for this codebase
#![allow(
    clippy::module_name_repetitions,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    // `#[tauri::command]` functions must take owned arguments.
    clippy::needless_pass_by_value
)]

mod analytics;
mod audio;
mod db;
mod download;
mod meeting_capture;
mod summarizer;

use chrono::Utc;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use db::MeetingDb;
use enigo::{Enigo, Keyboard, Settings};
use meeting_capture::MeetingAudioCapture;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread;
use std::time::{Duration, Instant};
use tauri::{
    menu::{Menu, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    Emitter, Manager,
};
use tauri_plugin_autostart::MacosLauncher;
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};
use tauri_plugin_notification::NotificationExt;
use whisper_rs::{FullParams, WhisperContext, WhisperContextParameters, WhisperState};

// ── Constants ─────────────────────────────────────────────────────────────────

const MODEL_URL: &str =
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin";
const MODEL_FILENAME: &str = "ggml-large-v3-turbo.bin";

const ENCODER_URL: &str =
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-encoder.mlmodelc.zip";
const ENCODER_DIRNAME: &str = "ggml-large-v3-turbo-encoder.mlmodelc";

// ── Settings ──────────────────────────────────────────────────────────────────

const SETTINGS_VERSION: u32 = 1;

#[derive(serde::Serialize, serde::Deserialize, Clone)]
#[serde(default)]
struct WispSettings {
    version: u32,
    shortcut: String,
    language: String,
    launch_at_login: bool,
}

impl Default for WispSettings {
    fn default() -> Self {
        Self {
            version: SETTINGS_VERSION,
            shortcut: "Shift+Alt+D".to_string(),
            language: "en".to_string(),
            launch_at_login: false,
        }
    }
}

fn settings_path() -> std::path::PathBuf {
    support_dir().join("settings.json")
}

/// Load settings; missing fields (including `version` in pre-versioned
/// files) take their defaults, and older files are rewritten.
fn load_settings() -> WispSettings {
    let Some(mut s) = std::fs::read_to_string(settings_path())
        .ok()
        .and_then(|data| serde_json::from_str::<WispSettings>(&data).ok())
    else {
        return WispSettings::default();
    };
    if s.version < SETTINGS_VERSION {
        s.version = SETTINGS_VERSION;
        let _ = write_settings(&s);
    }
    s
}

fn write_settings(s: &WispSettings) -> Result<(), String> {
    let path = settings_path();
    std::fs::create_dir_all(support_dir()).ok();
    let json = serde_json::to_string_pretty(s).map_err(|e| e.to_string())?;
    std::fs::write(&path, json).map_err(|e| e.to_string())
}

// ── App state ─────────────────────────────────────────────────────────────────

/// Wrapper to make `cpal::Stream` `Send` so it can live in `AppState`.
struct SendStream(#[allow(dead_code)] cpal::Stream);
#[allow(unsafe_code)]
unsafe impl Send for SendStream {}

type SharedState = Arc<Mutex<Option<WhisperState>>>;

struct AppState {
    context: Arc<Mutex<Option<Arc<WhisperContext>>>>,
    /// The one dictation decoder state. It is created once when the model
    /// loads and reused for every recording: creating a state reloads the
    /// Core ML encoder and reallocates Metal buffers, which costs seconds.
    dictation_state: SharedState,
    /// When the dictation state last ran an inference (for idle warm-up).
    last_inference: Arc<Mutex<Instant>>,
    is_recording: Arc<AtomicBool>,
    /// Mono samples at `input_rate`, filled by the cpal callback.
    audio_buffer: Arc<Mutex<Vec<f32>>>,
    input_rate: Arc<AtomicUsize>,
    stream: Arc<Mutex<Option<SendStream>>>,
    meeting_capture: Arc<Mutex<MeetingAudioCapture>>,
    settings: Arc<Mutex<WispSettings>>,
    db: Arc<Mutex<MeetingDb>>,
    summarizer: summarizer::SummarizerHandle,
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Number of CPU threads to use for Whisper decoding.
/// On Apple Silicon we target performance (P) cores only for lowest latency.
fn whisper_threads() -> i32 {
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

const DICTATION_PROMPT: &str = "The user is dictating text to type. \
Common content includes code, technical terms, function names, file paths, \
bullet points, numbered lists, and quoted phrases. \
Transcribe exactly what is said using appropriate formatting.";

/// After this much idle time the GPU / Neural Engine and the model pages may
/// have been released by macOS, so the next recording warms them up first.
const WARMUP_AFTER_IDLE: Duration = Duration::from_secs(45);

/// Common decoder parameters. Greedy decoding, no timestamps and no
/// temperature fallback keep latency predictable for short clips.
fn whisper_params<'a>(language: &'a str, prompt: Option<&str>) -> FullParams<'a, 'a> {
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
fn transcribe(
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
fn warm_up(wstate: &mut WhisperState) {
    let started = Instant::now();
    let silence = vec![0.0f32; audio::WHISPER_RATE + audio::WHISPER_RATE / 10];
    let mut params = whisper_params("en", None);
    params.set_max_tokens(1);
    params.set_single_segment(true);
    let _ = wstate.full(params, &silence);
    eprintln!("[whisper] warm-up took {:?}", started.elapsed());
}

#[allow(unsafe_code)]
#[link(name = "ApplicationServices", kind = "framework")]
extern "C" {
    fn AXIsProcessTrustedWithOptions(options: *const std::ffi::c_void) -> bool;
}

#[allow(unsafe_code)]
fn accessibility_trusted() -> bool {
    unsafe { AXIsProcessTrustedWithOptions(std::ptr::null()) }
}

/// Show the system "allow Accessibility" prompt, which also adds Wisp to
/// the list in System Settings. macOS shows it at most once per app identity.
#[cfg(target_os = "macos")]
#[allow(unsafe_code, unexpected_cfgs)] // objc 0.2's `sel_impl!` checks `cfg(feature = "cargo-clippy")`
fn prompt_for_accessibility() {
    use objc::runtime::Object;
    use objc::{class, msg_send, sel, sel_impl};
    unsafe {
        let key: *mut Object = msg_send![class!(NSString),
            stringWithUTF8String: c"AXTrustedCheckOptionPrompt".as_ptr()];
        let yes: *mut Object = msg_send![class!(NSNumber), numberWithBool: true];
        let options: *mut Object =
            msg_send![class!(NSDictionary), dictionaryWithObject: yes forKey: key];
        AXIsProcessTrustedWithOptions(options.cast());
    }
}

/// Put `text` on the general pasteboard (fallback when we can't type it).
fn copy_to_clipboard(text: &str) -> Result<(), String> {
    use std::io::Write;
    let mut child = std::process::Command::new("pbcopy")
        .stdin(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    child
        .stdin
        .take()
        .ok_or("pbcopy has no stdin")?
        .write_all(text.as_bytes())
        .map_err(|e| e.to_string())?;
    child.wait().map_err(|e| e.to_string())?;
    Ok(())
}

/// Opt out of App Nap. Wisp sits idle in the background for long stretches;
/// napping throttles its threads and lets macOS compress the model's memory,
/// which shows up as a slow first transcription after idle. Idle system
/// sleep is still allowed.
#[cfg(target_os = "macos")]
#[allow(unsafe_code, unexpected_cfgs)] // objc 0.2's `sel_impl!` checks `cfg(feature = "cargo-clippy")`
fn disable_app_nap() {
    use objc::runtime::Object;
    use objc::{class, msg_send, sel, sel_impl};
    // NSActivityUserInitiatedAllowingIdleSystemSleep
    const OPTIONS: u64 = 0x00EF_FFFF;
    unsafe {
        let info: *mut Object = msg_send![class!(NSProcessInfo), processInfo];
        let reason: *mut Object = msg_send![class!(NSString),
            stringWithUTF8String: c"Wisp keeps its speech model ready".as_ptr()];
        let token: *mut Object = msg_send![info, beginActivityWithOptions: OPTIONS reason: reason];
        // Held for the lifetime of the process.
        let _: *mut Object = msg_send![token, retain];
    }
}

/// Make every process exit skip native static destructors.
///
/// ggml's Metal backend asserts in its global device destructor
/// (`GGML_ASSERT([rsets->data count] == 0)`), so a plain `exit()` — which is
/// what a Dock / ⌘Q / logout quit does via `NSApplication terminate:` —
/// crashes. `atexit` handlers run in reverse registration order, so calling
/// this *after* a model has created its Metal device makes our handler run
/// first and `_exit` before that destructor. Call it again after loading any
/// later ggml-based model.
#[allow(unsafe_code)]
pub(crate) fn exit_without_native_destructors() {
    extern "C" fn fast_exit() {
        unsafe { libc::_exit(0) }
    }
    unsafe {
        libc::atexit(fast_exit);
    }
}

fn notify(app: &tauri::AppHandle, body: &str) {
    let _ = app.notification().builder().title("Wisp").body(body).show();
}

fn parse_shortcut(s: &str) -> Result<tauri_plugin_global_shortcut::Shortcut, String> {
    s.parse()
        .map_err(|e| format!("Invalid shortcut '{s}': {e}"))
}

fn support_dir() -> std::path::PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("Wisp")
}

fn model_path() -> std::path::PathBuf {
    support_dir().join(MODEL_FILENAME)
}

fn encoder_path() -> std::path::PathBuf {
    support_dir().join(ENCODER_DIRNAME)
}

fn llm_model_path() -> std::path::PathBuf {
    support_dir().join(summarizer::SUMMARY_MODEL_FILENAME)
}

fn encoder_zip_path() -> std::path::PathBuf {
    support_dir().join(format!("{ENCODER_DIRNAME}.zip"))
}

fn onboarding_marker() -> std::path::PathBuf {
    support_dir().join(".onboarding_complete")
}

/// Whisper weights and the Core ML encoder are both installed.
fn whisper_files_ready() -> bool {
    model_path().exists() && encoder_path().exists()
}

/// Every model (Whisper + summary LLM) is installed.
fn all_models_ready() -> bool {
    whisper_files_ready() && llm_model_path().exists()
}

fn show_window(app: &tauri::AppHandle, label: &str) {
    if let Some(w) = app.get_webview_window(label) {
        let _ = w.show();
        let _ = w.set_focus();
    }
}

// ── Download ──────────────────────────────────────────────────────────────────

/// Extract the Core ML encoder into a staging directory, then move it into
/// place atomically so the model loader never sees a half-extracted bundle.
fn unzip_encoder(zip_path: &std::path::Path, dest: &std::path::Path) -> Result<(), String> {
    let staging = support_dir().join(".encoder-staging");
    let _ = std::fs::remove_dir_all(&staging);

    let file = std::fs::File::open(zip_path).map_err(|e| format!("Cannot open zip: {e}"))?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| format!("Cannot read zip: {e}"))?;
    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("Zip entry error: {e}"))?;
        // `enclosed_name` rejects absolute paths and `..` components.
        let Some(rel) = entry.enclosed_name() else {
            continue;
        };
        if rel.components().any(|c| c.as_os_str() == "__MACOSX") {
            continue;
        }
        let out_path = staging.join(rel);
        if entry.is_dir() {
            std::fs::create_dir_all(&out_path).ok();
        } else {
            if let Some(parent) = out_path.parent() {
                std::fs::create_dir_all(parent).ok();
            }
            let mut out = std::fs::File::create(&out_path)
                .map_err(|e| format!("Cannot create {}: {e}", out_path.display()))?;
            std::io::copy(&mut entry, &mut out)
                .map_err(|e| format!("Cannot extract {}: {e}", out_path.display()))?;
        }
    }

    let extracted = staging.join(ENCODER_DIRNAME);
    if !extracted.exists() {
        return Err(format!("{ENCODER_DIRNAME} missing from encoder archive"));
    }
    let _ = std::fs::remove_dir_all(dest);
    std::fs::rename(&extracted, dest).map_err(|e| format!("Cannot install encoder: {e}"))?;
    let _ = std::fs::remove_dir_all(&staging);
    Ok(())
}

/// Start `download_model` on a background thread unless one is already running.
fn spawn_model_download(app: tauri::AppHandle) {
    static DOWNLOADING: AtomicBool = AtomicBool::new(false);
    if DOWNLOADING.swap(true, Ordering::SeqCst) {
        return;
    }
    thread::spawn(move || {
        download_model(app);
        DOWNLOADING.store(false, Ordering::SeqCst);
    });
}

/// Download both model files. Emits:
///   "download-started"  → ()
///   "download-progress" → { downloaded, total, percent, label }
///   "download-step"     → "bin" | "encoder" | "unzip"
///   "download-complete" → ()
///   "download-error"    → String
fn download_model(app: tauri::AppHandle) {
    let bin_dest = model_path();
    let encoder_dest = encoder_path();
    let zip_dest = encoder_zip_path();

    let need_bin = !bin_dest.exists();
    let need_encoder = !encoder_dest.exists();

    if !need_bin && !need_encoder {
        eprintln!("All model files present, skipping download.");
        let _ = app.emit("download-complete", ());
        return;
    }

    let _ = app.emit("download-started", ());

    // 1. Download .bin
    if need_bin {
        let _ = app.emit("download-step", "bin");
        match download::download_file(&app, MODEL_URL, &bin_dest, "model", "download-progress") {
            Ok(()) => {}
            Err(e) => {
                let _ = app.emit("download-error", e);
                return;
            }
        }
    }

    // 2. Download encoder zip
    if need_encoder {
        let _ = app.emit("download-step", "encoder");
        match download::download_file(&app, ENCODER_URL, &zip_dest, "encoder", "download-progress")
        {
            Ok(()) => {}
            Err(e) => {
                let _ = app.emit("download-error", e);
                return;
            }
        }

        // 3. Unzip encoder
        let _ = app.emit("download-step", "unzip");
        eprintln!("Unzipping Core ML encoder...");
        match unzip_encoder(&zip_dest, &encoder_dest) {
            Ok(()) => {
                let _ = std::fs::remove_file(&zip_dest);
                eprintln!("Encoder ready at {}", encoder_dest.display());
            }
            Err(e) => {
                let _ = app.emit("download-error", e);
                return;
            }
        }
    }

    let _ = app.emit("download-complete", ());
}

// ── Commands ──────────────────────────────────────────────────────────────────

#[tauri::command]
fn check_permissions() -> serde_json::Value {
    let accessibility = accessibility_trusted();
    let screen_recording = screen_recording_granted();
    serde_json::json!({ "accessibility": accessibility, "screen_recording": screen_recording })
}

#[allow(unsafe_code)]
fn screen_recording_granted() -> bool {
    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGPreflightScreenCaptureAccess() -> bool;
    }
    unsafe { CGPreflightScreenCaptureAccess() }
}

#[tauri::command]
fn open_permission_settings(permission: String) -> Result<(), String> {
    let url = match permission.as_str() {
        "accessibility" => {
            "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
        }
        "screen_recording" => {
            "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"
        }
        "microphone" => {
            "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
        }
        _ => return Err(format!("Unknown permission: {permission}")),
    };
    std::process::Command::new("open")
        .arg(url)
        .spawn()
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
fn retry_download(app_handle: tauri::AppHandle) {
    // Remove existing partial/failed downloads to force a fresh download
    let bin = model_path();
    let encoder = encoder_path();
    let zip = encoder_zip_path();
    let llm = llm_model_path();
    let llm_part = llm.with_extension("part");
    let _ = std::fs::remove_file(&bin);
    let _ = std::fs::remove_dir_all(&encoder);
    let _ = std::fs::remove_file(&zip);
    let _ = std::fs::remove_file(&llm);
    let _ = std::fs::remove_file(&llm_part);
    spawn_model_download(app_handle.clone());
    summarizer::spawn_summary_download(app_handle);
}

#[tauri::command]
fn close_onboarding(app_handle: tauri::AppHandle) -> Result<(), String> {
    if let Some(w) = app_handle.get_webview_window("onboarding") {
        w.hide().map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[tauri::command]
fn request_microphone() -> bool {
    let host = cpal::default_host();
    match host.default_input_device() {
        None => false,
        Some(device) => match device.default_input_config() {
            Err(_) => false,
            Ok(config) => {
                let granted = Arc::new(AtomicBool::new(false));
                let granted_clone = granted.clone();
                let result = device.build_input_stream(
                    &config.into(),
                    move |_data: &[f32], _: &_| {
                        granted_clone.store(true, Ordering::SeqCst);
                    },
                    |_err| {},
                    None,
                );
                match result {
                    Ok(stream) => {
                        let _ = stream.play();
                        thread::sleep(Duration::from_millis(200));
                        drop(stream);
                        true
                    }
                    Err(_) => false,
                }
            }
        },
    }
}

#[tauri::command]
fn complete_onboarding(_app_handle: tauri::AppHandle) -> Result<(), String> {
    std::fs::create_dir_all(support_dir()).ok();
    std::fs::write(onboarding_marker(), "1").map_err(|e| e.to_string())
}

#[tauri::command]
fn get_onboarding_step() -> String {
    let whisper_ready = whisper_files_ready();
    let llm_ready = llm_model_path().exists();
    let onboarding_done = onboarding_marker().exists();

    if onboarding_done && whisper_ready && llm_ready {
        "done".to_string()
    } else if whisper_ready && llm_ready {
        // Everything ready, just show the final "how to use" screen
        "ready".to_string()
    } else {
        // Need to download
        "download".to_string()
    }
}

#[tauri::command]
fn model_downloaded() -> bool {
    all_models_ready()
}

#[tauri::command]
fn frontend_ready(app_handle: tauri::AppHandle) {
    if !whisper_files_ready() {
        spawn_model_download(app_handle.clone());
    }
    summarizer::spawn_summary_download(app_handle);
}

#[tauri::command]
fn get_settings(state: tauri::State<'_, AppState>) -> WispSettings {
    state.settings.lock().clone()
}

#[tauri::command]
fn validate_shortcut(shortcut: String, app_handle: tauri::AppHandle) -> serde_json::Value {
    let sc = match parse_shortcut(&shortcut) {
        Ok(s) => s,
        Err(e) => return serde_json::json!({ "ok": false, "error": e }),
    };
    let mgr = app_handle.global_shortcut();
    if mgr.is_registered(sc) {
        return serde_json::json!({ "ok": true });
    }
    match mgr.register(sc) {
        Ok(()) => {
            let _ = mgr.unregister(sc);
            serde_json::json!({ "ok": true })
        }
        Err(e) => serde_json::json!({ "ok": false, "error": format!("{}", e) }),
    }
}

#[tauri::command]
fn save_settings(
    shortcut: String,
    language: String,
    launch_at_login: bool,
    state: tauri::State<'_, AppState>,
    app_handle: tauri::AppHandle,
) -> Result<(), String> {
    let new_settings = WispSettings {
        version: SETTINGS_VERSION,
        shortcut: shortcut.clone(),
        language: language.clone(),
        launch_at_login,
    };
    {
        let old = state.settings.lock().shortcut.clone();
        if old != shortcut {
            let mgr = app_handle.global_shortcut();
            let _ = mgr.unregister(parse_shortcut(&old)?);
            mgr.register(parse_shortcut(&shortcut)?)
                .map_err(|e| format!("Failed to register shortcut: {e}"))?;
            eprintln!("Shortcut changed: {old} → {shortcut}");
        }
    }
    {
        use tauri_plugin_autostart::ManagerExt;
        let autostart = app_handle.autolaunch();
        if launch_at_login {
            let _ = autostart.enable();
        } else {
            let _ = autostart.disable();
        }
    }
    write_settings(&new_settings)?;
    *state.settings.lock() = new_settings;
    Ok(())
}

/// Build and start the microphone stream. Samples are downmixed to mono and
/// appended to `buffer` at the device's native rate.
fn open_mic_stream(buffer: &Arc<Mutex<Vec<f32>>>) -> Result<(cpal::Stream, usize, String), String> {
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
fn start_recording(app_handle: tauri::AppHandle) -> bool {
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
fn transcribe_dictation(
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
fn stop_recording(app_handle: tauri::AppHandle) -> bool {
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

/// How often the meeting loop transcribes buffered audio.
const MEETING_CHUNK_INTERVAL: Duration = Duration::from_secs(8);

/// Set while a stopped meeting flushes its last chunk, so a new meeting
/// can't start on the same capture buffers.
static MEETING_FINALIZING: AtomicBool = AtomicBool::new(false);

/// Owns the meeting's whisper state; transcribes chunks, persists them and
/// streams them to the UI.
struct MeetingTranscriber {
    app: tauri::AppHandle,
    db: Arc<Mutex<MeetingDb>>,
    meeting_id: Option<i64>,
    language: String,
    wstate: WhisperState,
    prev_transcript: String,
}

impl MeetingTranscriber {
    fn process(&mut self, mut audio: Vec<f32>, speaker: &str) {
        if audio.len() < audio::WHISPER_RATE / 2 || !audio::has_voice_activity(&audio) {
            return;
        }
        let min_len = audio::WHISPER_RATE + audio::WHISPER_RATE / 10;
        if audio.len() < min_len {
            audio.resize(min_len, 0.0);
        }

        let prompt = (!self.prev_transcript.is_empty()).then_some(self.prev_transcript.as_str());
        let mut params = whisper_params(&self.language, prompt);
        params.set_no_speech_thold(0.5);
        let text = match transcribe(&mut self.wstate, params, &audio) {
            Ok(t) if !t.is_empty() => t,
            Ok(_) => return,
            Err(e) => {
                eprintln!("[meeting] {e}");
                return;
            }
        };

        self.prev_transcript = audio::tail_chars(&text, 200).to_string();
        if let Some(id) = self.meeting_id {
            if let Err(e) = self.db.lock().append_chunk(id, speaker, &text) {
                eprintln!("[meeting] failed to save chunk: {e}");
            }
        }
        let _ = self.app.emit(
            "meeting-transcription",
            serde_json::json!({ "text": text, "speaker": speaker }),
        );
    }

    /// Mark the meeting ended, title it from its opening words and emit the
    /// complete transcript.
    fn finish(self) {
        let Some(id) = self.meeting_id else { return };
        let transcript = self
            .db
            .lock()
            .get_meeting(id)
            .ok()
            .flatten()
            .map(|m| m.transcript.trim().to_string())
            .unwrap_or_default();
        let title = audio::head_chars(&transcript, 40).trim().to_string();
        let _ = self
            .db
            .lock()
            .end_meeting(id, &title, &Utc::now().to_rfc3339());
        let _ = self.app.emit("meeting-result", &transcript);
    }
}

/// Label a chunk by comparing how loud the remote (system) and local (mic)
/// sides were. A heuristic, not real diarization.
fn guess_speaker(system: &[f32], mic: &[f32]) -> &'static str {
    let (sys, mic) = (audio::rms(system), audio::rms(mic));
    if mic > sys * 1.2 {
        "You"
    } else if sys > mic * 1.2 {
        "Participant"
    } else {
        "Mixed"
    }
}

/// Start or stop meeting capture. Runs off the main thread: creating the
/// meeting's whisper state loads the Core ML encoder, which takes a while.
#[tauri::command]
async fn toggle_meeting_capture(app_handle: tauri::AppHandle) -> Result<bool, String> {
    tauri::async_runtime::spawn_blocking(move || toggle_meeting_blocking(app_handle))
        .await
        .map_err(|e| e.to_string())?
}

fn toggle_meeting_blocking(app_handle: tauri::AppHandle) -> Result<bool, String> {
    let state = app_handle.state::<AppState>();
    let meeting = state.meeting_capture.lock();

    if meeting.is_capturing() {
        // The transcription loop notices, flushes the last chunk and finalizes.
        MEETING_FINALIZING.store(true, Ordering::SeqCst);
        meeting.stop_capture()?;
        return Ok(false);
    }

    if !screen_recording_granted() {
        eprintln!("[meeting] screen recording not granted");
        notify(
            &app_handle,
            "Wisp needs Screen Recording access to capture meeting audio. Open System Settings to grant it.",
        );
        let _ = app_handle.emit("permission-needed", "screen_recording");
        return Ok(false);
    }
    let ctx = state
        .context
        .lock()
        .clone()
        .ok_or_else(|| "Whisper model still loading, please wait...".to_string())?;
    let wstate = ctx
        .create_state()
        .map_err(|e| format!("Failed to create whisper state: {e:?}"))?;

    if MEETING_FINALIZING.load(Ordering::SeqCst) {
        return Err("Still finishing the previous meeting — try again in a moment.".to_string());
    }
    meeting.start_capture()?;
    let meeting_id = state
        .db
        .lock()
        .create_meeting(&Utc::now().to_rfc3339())
        .map_err(|e| eprintln!("[meeting] Failed to create DB entry: {e}"))
        .ok();
    let audio_buf = meeting.get_audio_buffer();
    let system_buf = meeting.get_system_audio_buffer();
    let mic_buf = meeting.get_mic_audio_buffer();
    let is_capturing = meeting.get_is_capturing();

    let mut transcriber = MeetingTranscriber {
        app: app_handle.clone(),
        db: state.db.clone(),
        meeting_id,
        language: state.settings.lock().language.clone(),
        wstate,
        prev_transcript: String::new(),
    };

    thread::spawn(move || {
        // Audio not yet transcribed (carried over from the previous tick).
        let mut pending: Vec<f32> = Vec::new();

        loop {
            // Sleep in short steps so stopping is noticed quickly.
            let tick = Instant::now();
            while tick.elapsed() < MEETING_CHUNK_INTERVAL && is_capturing.load(Ordering::SeqCst) {
                thread::sleep(Duration::from_millis(100));
            }
            let stopping = !is_capturing.load(Ordering::SeqCst);
            if stopping {
                // Give the capture callbacks a moment to deliver their last buffers.
                thread::sleep(Duration::from_millis(300));
            }

            pending.append(&mut audio_buf.lock());
            let system = std::mem::take(&mut *system_buf.lock());
            let mic = std::mem::take(&mut *mic_buf.lock());

            if stopping || pending.len() >= audio::WHISPER_RATE * 2 {
                let cut = if stopping {
                    pending.len()
                } else {
                    audio::quiet_split_point(&pending, audio::WHISPER_RATE * 3 / 2)
                };
                let rest = pending.split_off(cut);
                let chunk = std::mem::replace(&mut pending, rest);
                transcriber.process(chunk, guess_speaker(&system, &mic));
            }

            if stopping {
                break;
            }
        }
        transcriber.finish();
        MEETING_FINALIZING.store(false, Ordering::SeqCst);
    });

    Ok(true)
}

#[tauri::command]
fn get_meeting_status(state: tauri::State<'_, AppState>) -> bool {
    state.meeting_capture.lock().is_capturing()
}

#[tauri::command]
fn list_meetings(state: tauri::State<'_, AppState>) -> Result<Vec<db::Meeting>, String> {
    state.db.lock().list_meetings().map_err(|e| e.to_string())
}

#[tauri::command]
fn delete_meeting(state: tauri::State<'_, AppState>, id: i64) -> Result<(), String> {
    state
        .db
        .lock()
        .delete_meeting(id)
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn get_meeting_segments(
    state: tauri::State<'_, AppState>,
    id: i64,
) -> Result<Vec<(String, String)>, String> {
    state.db.lock().get_segments(id).map_err(|e| e.to_string())
}

#[tauri::command]
fn update_meeting_title(
    state: tauri::State<'_, AppState>,
    id: i64,
    title: String,
) -> Result<(), String> {
    state
        .db
        .lock()
        .update_title(id, &title)
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn update_meeting_summary(
    state: tauri::State<'_, AppState>,
    id: i64,
    summary: String,
    action_items: String,
) -> Result<(), String> {
    state
        .db
        .lock()
        .set_summary(id, &summary, &action_items)
        .map_err(|e| e.to_string())
}

fn type_text_sync(text: &str) -> Result<(), String> {
    let mut enigo = Enigo::new(&Settings::default()).map_err(|e| e.to_string())?;
    enigo.text(text).map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
fn whisper_ready(state: tauri::State<'_, AppState>) -> bool {
    state.context.lock().is_some()
}

#[tauri::command]
async fn generate_summary(
    state: tauri::State<'_, AppState>,
    id: i64,
    app_handle: tauri::AppHandle,
) -> Result<serde_json::Value, String> {
    if !llm_model_path().exists() {
        summarizer::spawn_summary_download(app_handle);
        return Ok(serde_json::json!({ "status": "downloading" }));
    }

    let db = state.db.clone();
    let handle = state.summarizer.clone();
    // Loading the model and generating take seconds — keep them off the main thread.
    tauri::async_runtime::spawn_blocking(move || {
        let transcript = db
            .lock()
            .get_meeting(id)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "Meeting not found".to_string())?
            .transcript;
        if transcript.trim().is_empty() {
            return Err("Transcript is empty — nothing to summarize".to_string());
        }

        let mut guard = handle.lock();
        if guard.is_none() {
            *guard = summarizer::SummarizerState::load(&support_dir());
            if guard.is_some() {
                exit_without_native_destructors();
            }
        }
        let model = guard
            .as_ref()
            .ok_or_else(|| "Summary model could not be loaded".to_string())?;
        let (summary, action_items) = model.generate(&transcript)?;
        drop(guard);

        db.lock()
            .set_summary(id, &summary, &action_items)
            .map_err(|e| e.to_string())?;
        Ok(serde_json::json!({
            "status": "done",
            "summary": summary,
            "action_items": action_items,
        }))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
fn get_ai_model_status() -> serde_json::Value {
    serde_json::json!({
        "whisper_ready": whisper_files_ready(),
        "summary_ready": llm_model_path().exists(),
    })
}

#[tauri::command]
fn start_summary_model_download(app_handle: tauri::AppHandle) {
    summarizer::spawn_summary_download(app_handle);
}

// ── Entry point ───────────────────────────────────────────────────────────────

/// Send stderr to `~/Library/Logs/Wisp/wisp.log` with timestamps. The log
/// lives in the user's own Library (not world-readable /tmp) and never
/// contains transcript text.
#[allow(unsafe_code)]
fn redirect_stderr_to_log() {
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::io::FromRawFd;

    let log_dir = dirs::home_dir().map_or_else(support_dir, |h| h.join("Library/Logs/Wisp"));
    std::fs::create_dir_all(&log_dir).ok();
    let Ok(file) = std::fs::File::create(log_dir.join("wisp.log")) else {
        return;
    };

    let mut fds = [0i32; 2];
    if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
        return;
    }
    let (read_fd, write_fd) = (fds[0], fds[1]);
    unsafe {
        libc::dup2(write_fd, 2);
        libc::close(write_fd);
    }
    thread::spawn(move || {
        let mut out = std::io::BufWriter::new(file);
        let reader = BufReader::new(unsafe { std::fs::File::from_raw_fd(read_fd) });
        for line in reader.lines().map_while(Result::ok) {
            let now = chrono::Local::now().format("%H:%M:%S%.3f");
            let _ = writeln!(out, "[{now}] {line}");
            let _ = out.flush();
        }
    });
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
/// Application entry point. Loads settings, initializes the Whisper model,
/// sets up the system tray, global shortcut, and window management.
///
/// # Panics
/// If the Tauri application itself fails to build.
#[allow(unsafe_code)]
pub fn run() {
    // ggml stops requesting GPU residency for the model 180 s after the last
    // inference, after which macOS may evict ~1.6 GB of weights and the next
    // dictation pays to page them back in. Keep them resident for a week of
    // idle instead (the heartbeat is a cheap 0.5 s timer). Must be set before
    // any thread starts or the Metal device initializes.
    std::env::set_var("GGML_METAL_RESIDENCY_KEEP_ALIVE_S", "604800");

    let dir = support_dir();
    std::fs::create_dir_all(&dir).ok();
    redirect_stderr_to_log();

    let db = match MeetingDb::open(&dir) {
        Ok(db) => Arc::new(Mutex::new(db)),
        Err(e) => {
            eprintln!("FATAL: Failed to open meeting database: {e}");
            std::process::exit(1);
        }
    };

    let mut settings = load_settings();
    let sc = parse_shortcut(&settings.shortcut).unwrap_or_else(|e| {
        eprintln!("{e} — falling back to the default shortcut");
        settings.shortcut = WispSettings::default().shortcut;
        parse_shortcut(&settings.shortcut).expect("default shortcut is valid")
    });
    eprintln!(
        "Settings loaded: shortcut={}, language={}",
        settings.shortcut, settings.language
    );

    let ctx_cell: Arc<Mutex<Option<Arc<WhisperContext>>>> = Arc::new(Mutex::new(None));
    let dictation_state: SharedState = Arc::new(Mutex::new(None));
    let ctx_cell_bg = ctx_cell.clone();
    let dictation_state_bg = dictation_state.clone();

    tauri::Builder::default()
        .plugin(tauri_plugin_autostart::init(
            MacosLauncher::LaunchAgent,
            None,
        ))
        .manage(AppState {
            context: ctx_cell,
            dictation_state,
            last_inference: Arc::new(Mutex::new(Instant::now())),
            is_recording: Arc::new(AtomicBool::new(false)),
            audio_buffer: Arc::new(Mutex::new(Vec::new())),
            input_rate: Arc::new(AtomicUsize::new(48_000)),
            stream: Arc::new(Mutex::new(None)),
            meeting_capture: Arc::new(Mutex::new(MeetingAudioCapture::new())),
            settings: Arc::new(Mutex::new(settings)),
            db,
            // Loaded lazily on the first summary request (~800 MB of RAM).
            summarizer: Arc::new(Mutex::new(None)),
        })
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_shortcut(sc)
                .expect("shortcut registration")
                .with_handler(|app, _shortcut, event| match event.state() {
                    ShortcutState::Pressed => {
                        if start_recording(app.clone()) {
                            if let Some(w) = app.get_webview_window("indicator") {
                                let _ = w.show();
                            }
                            let _ = app.emit("recording-started", ());
                            analytics::track("recording_started", None);
                        }
                    }
                    ShortcutState::Released => {
                        // Only signal processing if a recording actually ran,
                        // otherwise the indicator would wait forever.
                        if stop_recording(app.clone()) {
                            let _ = app.emit("recording-stopped", ());
                            let _ = app.emit("processing-started", ());
                            analytics::track("recording_stopped", None);
                        }
                    }
                })
                .build(),
        )
        .plugin(tauri_plugin_notification::init())
        .setup(|app| {
            analytics::track("app_launched", None);
            #[cfg(target_os = "macos")]
            disable_app_nap();

            let onboarding_done = onboarding_marker().exists();
            let all_models_ready = all_models_ready();

            // One-time cleanup: remove legacy permission marker file
            let _ = std::fs::remove_file(support_dir().join(".permissions_complete"));

            // Show onboarding only on first run (before user has clicked Finish).
            // If models are missing after onboarding is done, download them silently in the background.
            if !onboarding_done {
                show_window(app.handle(), "onboarding");
            } else if !all_models_ready {
                eprintln!(
                    "[startup] onboarding done but models missing — downloading in background"
                );
                spawn_model_download(app.handle().clone());
                summarizer::spawn_summary_download(app.handle().clone());
            }

            let _ = app.emit("model-loading", ());

            // Load Whisper once the model files exist, create the single
            // dictation state and warm it up before announcing readiness.
            let loader_app = app.handle().clone();
            thread::spawn(move || {
                while !whisper_files_ready() {
                    thread::sleep(Duration::from_millis(500));
                }
                let started = Instant::now();
                let ctx_params = WhisperContextParameters {
                    flash_attn: true,
                    ..Default::default()
                };
                let loaded = WhisperContext::new_with_params(model_path(), ctx_params)
                    .map_err(|e| format!("{e:?}"))
                    .and_then(|ctx| {
                        let ws = ctx.create_state().map_err(|e| format!("{e:?}"))?;
                        Ok((ctx, ws))
                    });
                match loaded {
                    Ok((ctx, mut ws)) => {
                        exit_without_native_destructors();
                        warm_up(&mut ws);
                        *dictation_state_bg.lock() = Some(ws);
                        *ctx_cell_bg.lock() = Some(Arc::new(ctx));
                        eprintln!("Whisper model ready in {:?}", started.elapsed());
                        let _ = loader_app.emit("model-ready", ());
                        analytics::track("model_ready", None);
                    }
                    Err(e) => {
                        eprintln!("Failed to load whisper model: {e}");
                        let _ = loader_app.emit("model-load-error", e);
                    }
                }
            });

            let meeting_item =
                MenuItem::with_id(app, "meeting", "Meeting Mode", true, None::<&str>)?;
            let settings_item = MenuItem::with_id(app, "settings", "Settings", true, None::<&str>)?;
            let quit_item = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&meeting_item, &settings_item, &quit_item])?;

            let icon = app.default_window_icon().cloned().unwrap();
            let _tray = TrayIconBuilder::new()
                .icon(icon)
                .menu(&menu)
                .tooltip("Wisp")
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "meeting" => {
                        analytics::track("meeting_mode_opened", None);
                        show_window(app, "meeting");
                    }
                    "settings" => {
                        analytics::track("settings_opened", None);
                        show_window(app, "settings");
                    }
                    "quit" => app.exit(0),
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        let app = tray.app_handle();
                        if let Some(w) = app.get_webview_window("indicator") {
                            if w.is_visible().unwrap_or(false) {
                                let _ = w.hide();
                            } else {
                                let _ = w.show();
                            }
                        }
                    }
                })
                .build(app)?;

            // Intercept close button — hide instead of destroy so windows can be reopened
            for label in ["settings", "meeting"] {
                if let Some(w) = app.get_webview_window(label) {
                    let w2 = w.clone();
                    w.on_window_event(move |event| {
                        if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                            api.prevent_close();
                            let _ = w2.hide();
                        }
                    });
                }
            }

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            toggle_meeting_capture,
            get_meeting_status,
            list_meetings,
            delete_meeting,
            get_meeting_segments,
            update_meeting_title,
            update_meeting_summary,
            whisper_ready,
            generate_summary,
            check_permissions,
            complete_onboarding,
            get_onboarding_step,
            close_onboarding,
            retry_download,
            model_downloaded,
            request_microphone,
            frontend_ready,
            open_permission_settings,
            get_settings,
            validate_shortcut,
            save_settings,
            get_ai_model_status,
            start_summary_model_download,
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application")
        .run(|app_handle, event| {
            if let tauri::RunEvent::ExitRequested { .. } = event {
                let state = app_handle.state::<AppState>();
                // Stop any active dictation stream
                if let Some(mut s) = state.stream.try_lock() {
                    *s = None;
                }
                state.is_recording.store(false, Ordering::SeqCst);
                // Signal any active meeting capture to stop
                if let Some(cap) = state.meeting_capture.try_lock() {
                    cap.get_is_capturing().store(false, Ordering::SeqCst);
                }
                // Allow transcription threads to finish their current chunk
                thread::sleep(Duration::from_millis(500));
                // Bypass C++ global destructors (__cxa_finalize) to avoid a
                // known ggml-metal assertion crash in whisper.cpp's global
                // Metal device singleton. The OS reclaims all resources.
                #[allow(unsafe_code)]
                unsafe {
                    libc::_exit(0);
                }
            }
        });
}
