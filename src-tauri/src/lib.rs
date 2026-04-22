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
    clippy::cast_sign_loss
)]

mod db;
mod meeting_capture;
mod summarizer;

use chrono::Utc;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use db::MeetingDb;
use enigo::{Enigo, Keyboard, Settings};
use meeting_capture::MeetingAudioCapture;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use tauri::{
    menu::{Menu, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    Emitter, Manager,
};
use tauri_plugin_autostart::MacosLauncher;
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};
use whisper_rs::{FullParams, WhisperContext, WhisperContextParameters};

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
    dirs::data_local_dir()
        .unwrap()
        .join("Wisp")
        .join("settings.json")
}

fn load_settings() -> WispSettings {
    let path = settings_path();
    if let Ok(data) = std::fs::read_to_string(&path) {
        if let Ok(mut s) = serde_json::from_str::<WispSettings>(&data) {
            // Migrate old settings that lack a version field (version 0)
            if s.version < SETTINGS_VERSION {
                s = migrate_settings(s);
                let _ = write_settings(&s);
            }
            return s;
        }
        // If deserialization fails (e.g. old format without version field),
        // try to load as untyped JSON and extract known fields.
        if let Ok(raw) = serde_json::from_str::<serde_json::Value>(&data) {
            let mut migrated = WispSettings::default();
            if let Some(v) = raw.get("shortcut").and_then(|v| v.as_str()) {
                migrated.shortcut = v.to_string();
            }
            if let Some(v) = raw.get("language").and_then(|v| v.as_str()) {
                migrated.language = v.to_string();
            }
            if let Some(v) = raw
                .get("launch_at_login")
                .and_then(serde_json::Value::as_bool)
            {
                migrated.launch_at_login = v;
            }
            let _ = write_settings(&migrated);
            return migrated;
        }
    }
    WispSettings::default()
}

fn migrate_settings(mut s: WispSettings) -> WispSettings {
    s.version = SETTINGS_VERSION;
    // Future migrations go here.
    // Example:
    // if s.version < 2 {
    //     s.new_field = default_value;
    // }
    s
}

fn write_settings(s: &WispSettings) -> Result<(), String> {
    let path = settings_path();
    std::fs::create_dir_all(path.parent().unwrap()).ok();
    let json = serde_json::to_string_pretty(s).map_err(|e| e.to_string())?;
    std::fs::write(&path, json).map_err(|e| e.to_string())
}

// ── App state ─────────────────────────────────────────────────────────────────

/// Wrapper to make `cpal::Stream` `Send` so it can live in `AppState`.
struct SendStream(#[allow(dead_code)] cpal::Stream);
#[allow(unsafe_code)]
unsafe impl Send for SendStream {}

struct AppState {
    context: Arc<Mutex<Option<Arc<WhisperContext>>>>,
    is_recording: Arc<AtomicBool>,
    audio_buffer: Arc<Mutex<Vec<f32>>>,
    stream: Arc<Mutex<Option<SendStream>>>,
    meeting_capture: Arc<Mutex<MeetingAudioCapture>>,
    session_id: Arc<AtomicU64>,
    settings: Arc<Mutex<WispSettings>>,
    whisper_state: Arc<Mutex<Option<whisper_rs::WhisperState>>>,
    meeting_whisper_state: Arc<Mutex<Option<whisper_rs::WhisperState>>>,
    last_typed_text: Arc<Mutex<String>>,
    db: Arc<Mutex<MeetingDb>>,
    active_meeting_id: Arc<Mutex<Option<i64>>>,
    summarizer: summarizer::SummarizerHandle,
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Number of CPU threads to use for Whisper decoding.
/// On Apple Silicon we target performance (P) cores only for lowest latency.
fn whisper_threads() -> i32 {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("sysctl")
            .args(["-n", "hw.perflevel0.physicalcpu"])
            .output()
        {
            if let Ok(s) = String::from_utf8(out.stdout) {
                if let Ok(n) = s.trim().parse::<usize>() {
                    return n.max(1) as i32;
                }
            }
        }
    }
    thread::available_parallelism()
        .map(|n| n.get().min(6).max(1) as i32)
        .unwrap_or(4)
}

fn run_whisper(ctx: &WhisperContext, audio: &[f32], language: &str) -> String {
    if audio.len() < 1600 {
        return String::new();
    }
    let mut wstate = ctx.create_state().expect("whisper state failed");
    let mut params = FullParams::new(whisper_rs::SamplingStrategy::Greedy { best_of: 1 });
    let lang = if language == "auto" {
        None
    } else {
        Some(language)
    };
    params.set_language(lang);
    params.set_n_threads(whisper_threads());
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    if let Err(e) = wstate.full(params, audio) {
        eprintln!("whisper error: {e:?}");
        return String::new();
    }
    wstate
        .as_iter()
        .map(|seg| seg.to_string())
        .collect::<String>()
}

fn resample_to_16k(audio: &[f32], src_rate: usize) -> Vec<f32> {
    if src_rate == 16000 {
        return audio.to_vec();
    }
    let ratio = 16000.0 / src_rate as f64;
    let new_len = (audio.len() as f64 * ratio) as usize;
    (0..new_len)
        .map(|i| {
            let src = i as f64 / ratio;
            let lo = src.floor() as usize;
            let hi = (lo + 1).min(audio.len() - 1);
            let t = (src - lo as f64) as f32;
            audio[lo] * (1.0 - t) + audio[hi] * t
        })
        .collect()
}

fn has_voice_activity(audio: &[f32]) -> bool {
    if audio.is_empty() {
        return false;
    }
    let rms = (audio.iter().map(|&x| x * x).sum::<f32>() / audio.len() as f32).sqrt();
    eprintln!("[VAD] RMS: {rms:.6}");
    rms > 0.002
}

fn get_context(
    ctx_cell: &Arc<Mutex<Option<Arc<WhisperContext>>>>,
    timeout: Duration,
) -> Option<Arc<WhisperContext>> {
    let deadline = std::time::Instant::now() + timeout;
    loop {
        {
            let lock = ctx_cell.lock();
            if let Some(ref ctx) = *lock {
                return Some(ctx.clone());
            }
        }
        if std::time::Instant::now() >= deadline {
            return None;
        }
        thread::sleep(Duration::from_millis(200));
    }
}

fn parse_shortcut(s: &str) -> Result<tauri_plugin_global_shortcut::Shortcut, String> {
    s.parse()
        .map_err(|e| format!("Invalid shortcut '{s}': {e}"))
}

fn support_dir() -> std::path::PathBuf {
    dirs::data_local_dir().unwrap().join("Wisp")
}

fn model_path() -> std::path::PathBuf {
    support_dir().join(MODEL_FILENAME)
}

fn encoder_path() -> std::path::PathBuf {
    support_dir().join(ENCODER_DIRNAME)
}

// ── Download ──────────────────────────────────────────────────────────────────

fn download_file(
    app: &tauri::AppHandle,
    url: &str,
    dest: &std::path::Path,
    label: &str,
) -> Result<(), String> {
    use std::io::{Read, Write};

    let client = reqwest::blocking::Client::builder()
        .timeout(None)
        .build()
        .map_err(|e| format!("Failed to build client: {e}"))?;

    let resp = client
        .get(url)
        .send()
        .map_err(|e| format!("Request failed for {label}: {e}"))?;

    if !resp.status().is_success() {
        return Err(format!("HTTP {} for {}", resp.status(), label));
    }

    // Use actual content-length from server — no guessing
    let total = resp.content_length().unwrap_or(0);
    eprintln!("Downloading {}: {:.2} MB", label, total as f64 / 1e6);

    let part_path = dest.with_extension("part");
    let mut file =
        std::fs::File::create(&part_path).map_err(|e| format!("Cannot create {label}: {e}"))?;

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
                return Err(format!("Read error for {label}: {e}"));
            }
        };
        file.write_all(&buf[..n]).map_err(|e| {
            let _ = std::fs::remove_file(&part_path);
            format!("Write error for {label}: {e}")
        })?;
        downloaded += n as u64;

        if last_emit.elapsed() >= Duration::from_millis(100) {
            let percent = if total > 0 {
                (downloaded as f64 / total as f64 * 100.0).min(100.0) as f32
            } else {
                0.0
            };
            let _ = app.emit(
                "download-progress",
                serde_json::json!({
                    "downloaded": downloaded,
                    "total": total,
                    "percent": percent,
                    "label": label,
                }),
            );
            last_emit = std::time::Instant::now();
        }
    }

    std::fs::rename(&part_path, dest).map_err(|e| format!("Failed to finalize {label}: {e}"))?;

    eprintln!("{label} download complete");
    Ok(())
}

fn unzip_encoder(zip_path: &std::path::Path, dest_dir: &std::path::Path) -> Result<(), String> {
    let file = std::fs::File::open(zip_path).map_err(|e| format!("Cannot open zip: {e}"))?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| format!("Cannot read zip: {e}"))?;

    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("Zip entry error: {e}"))?;
        let out_path = dest_dir.join(entry.name());
        if entry.is_dir() {
            std::fs::create_dir_all(&out_path).ok();
        } else {
            if let Some(parent) = out_path.parent() {
                std::fs::create_dir_all(parent).ok();
            }
            let mut out = std::fs::File::create(&out_path)
                .map_err(|e| format!("Cannot create {out_path:?}: {e}"))?;
            std::io::copy(&mut entry, &mut out)
                .map_err(|e| format!("Cannot extract {out_path:?}: {e}"))?;
        }
    }
    Ok(())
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
    let zip_dest = support_dir().join("ggml-large-v3-turbo-encoder.mlmodelc.zip");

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
        match download_file(&app, MODEL_URL, &bin_dest, "model") {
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
        match download_file(&app, ENCODER_URL, &zip_dest, "encoder") {
            Ok(()) => {}
            Err(e) => {
                let _ = app.emit("download-error", e);
                return;
            }
        }

        // 3. Unzip encoder
        let _ = app.emit("download-step", "unzip");
        eprintln!("Unzipping Core ML encoder...");
        match unzip_encoder(&zip_dest, &support_dir()) {
            Ok(()) => {
                let _ = std::fs::remove_file(&zip_dest);
                eprintln!("Encoder ready at {encoder_dest:?}");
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
fn open_system_pref(url: String) -> Result<(), String> {
    std::process::Command::new("open")
        .arg(&url)
        .spawn()
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
#[allow(unsafe_code)]
fn check_permissions() -> serde_json::Value {
    let accessibility = unsafe {
        #[link(name = "ApplicationServices", kind = "framework")]
        extern "C" {
            fn AXIsProcessTrustedWithOptions(options: *const std::ffi::c_void) -> bool;
        }
        AXIsProcessTrustedWithOptions(std::ptr::null())
    };
    let screen_recording = check_screen_recording_internal();
    serde_json::json!({ "accessibility": accessibility, "screen_recording": screen_recording })
}

#[tauri::command]
#[allow(unsafe_code)]
fn request_accessibility_access() -> bool {
    let trusted = unsafe {
        #[link(name = "ApplicationServices", kind = "framework")]
        extern "C" {
            fn AXIsProcessTrustedWithOptions(options: *const std::ffi::c_void) -> bool;
        }
        use core_foundation::base::TCFType;
        use core_foundation::boolean::CFBoolean;
        use core_foundation::dictionary::CFDictionary;
        use core_foundation::string::CFString;
        let key = CFString::from_static_string("AXTrustedCheckOptionPrompt");
        let value = CFBoolean::true_value();
        let dict = CFDictionary::from_CFType_pairs(&[(key.as_CFType(), value.as_CFType())]);
        AXIsProcessTrustedWithOptions(dict.as_concrete_TypeRef().cast::<std::ffi::c_void>())
    };
    eprintln!("[permissions] request_accessibility_access -> {trusted}");
    trusted
}

#[allow(unsafe_code)]
fn check_screen_recording_internal() -> bool {
    let granted = unsafe {
        #[link(name = "CoreGraphics", kind = "framework")]
        extern "C" {
            fn CGPreflightScreenCaptureAccess() -> bool;
        }
        CGPreflightScreenCaptureAccess()
    };
    eprintln!("[permissions] check_screen_recording_internal -> {granted}");
    granted
}

#[tauri::command]
#[allow(unsafe_code)]
fn check_screen_recording() -> bool {
    check_screen_recording_internal()
}

#[tauri::command]
#[allow(unsafe_code)]
fn request_screen_recording_access() -> bool {
    let granted = unsafe {
        #[link(name = "CoreGraphics", kind = "framework")]
        extern "C" {
            fn CGRequestScreenCaptureAccess() -> bool;
        }
        CGRequestScreenCaptureAccess()
    };
    eprintln!("[permissions] request_screen_recording_access -> {granted}");
    granted
}

#[tauri::command]
fn retry_download(app_handle: tauri::AppHandle) {
    // Remove existing partial/failed downloads to force a fresh download
    let bin = model_path();
    let encoder = encoder_path();
    let zip = support_dir().join("ggml-large-v3-turbo-encoder.mlmodelc.zip");
    let _ = std::fs::remove_file(&bin);
    let _ = std::fs::remove_dir_all(&encoder);
    let _ = std::fs::remove_file(&zip);
    thread::spawn(move || download_model(app_handle));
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
    let dir = support_dir();
    std::fs::create_dir_all(&dir).ok();
    std::fs::write(dir.join(".onboarding_complete"), "1").map_err(|e| e.to_string())
}

#[tauri::command]
fn complete_permissions(_app_handle: tauri::AppHandle) -> Result<(), String> {
    let dir = support_dir();
    std::fs::create_dir_all(&dir).ok();
    std::fs::write(dir.join(".permissions_complete"), "1").map_err(|e| e.to_string())
}

#[tauri::command]
fn get_onboarding_step() -> String {
    let models_ready = model_path().exists() && encoder_path().exists();
    let permissions_done = support_dir().join(".permissions_complete").exists();
    let onboarding_done = support_dir().join(".onboarding_complete").exists();

    if onboarding_done && models_ready && permissions_done {
        "done".to_string()
    } else if models_ready && !permissions_done {
        // Models downloaded but permissions not yet confirmed — show permissions step
        "permissions".to_string()
    } else if models_ready && permissions_done {
        // Everything ready, just show the final "how to use" screen
        "ready".to_string()
    } else {
        // Need to download
        "download".to_string()
    }
}

#[tauri::command]
fn model_downloaded() -> bool {
    model_path().exists() && encoder_path().exists()
}

#[tauri::command]
fn frontend_ready(app_handle: tauri::AppHandle) {
    if !model_path().exists() || !encoder_path().exists() {
        thread::spawn(move || download_model(app_handle));
    }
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

#[tauri::command]
fn start_recording(app_handle: tauri::AppHandle) -> bool {
    let state = app_handle.state::<AppState>();
    if state.is_recording.load(Ordering::SeqCst) {
        return true;
    }

    // ── 1. Start audio capture IMMEDIATELY (pre-roll fix) ─────────────────
    let host = cpal::default_host();
    let device = if let Some(d) = host.default_input_device() {
        d
    } else {
        eprintln!("ERROR: No input device available!");
        return false;
    };
    let config = match device.default_input_config() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("ERROR: Could not get default input config: {e}");
            return false;
        }
    };

    let channels = config.channels();
    let input_rate = config.sample_rate() as usize;
    let audio_ref = state.audio_buffer.clone();
    let err_fn = |err| eprintln!("stream error: {err}");

    const MAX_AUDIO_SAMPLES: usize = 16000 * 60 * 5; // 5 min safety cap

    let stream = match config.sample_format() {
        cpal::SampleFormat::F32 => device.build_input_stream(
            &config.into(),
            move |data: &[f32], _: &_| {
                let mut buf = audio_ref.lock();
                if channels == 2 {
                    for chunk in data.chunks_exact(2) {
                        buf.push((chunk[0] + chunk[1]) * 0.5);
                    }
                } else {
                    buf.extend_from_slice(data);
                }
                if buf.len() > MAX_AUDIO_SAMPLES {
                    let excess = buf.len() - MAX_AUDIO_SAMPLES;
                    buf.drain(0..excess);
                }
            },
            err_fn,
            None,
        ),
        cpal::SampleFormat::I16 => {
            let ar = state.audio_buffer.clone();
            device.build_input_stream(
                &config.into(),
                move |data: &[i16], _: &_| {
                    let mut buf = ar.lock();
                    for &s in data {
                        buf.push(f32::from(s) / f32::from(i16::MAX));
                    }
                    if buf.len() > MAX_AUDIO_SAMPLES {
                        let excess = buf.len() - MAX_AUDIO_SAMPLES;
                        buf.drain(0..excess);
                    }
                },
                err_fn,
                None,
            )
        }
        _ => {
            let ar = state.audio_buffer.clone();
            device.build_input_stream(
                &config.into(),
                move |data: &[u16], _: &_| {
                    let mut buf = ar.lock();
                    for &s in data {
                        buf.push((f32::from(s) / f32::from(u16::MAX)) * 2.0 - 1.0);
                    }
                    if buf.len() > MAX_AUDIO_SAMPLES {
                        let excess = buf.len() - MAX_AUDIO_SAMPLES;
                        buf.drain(0..excess);
                    }
                },
                err_fn,
                None,
            )
        }
    };

    let stream = match stream {
        Ok(s) => s,
        Err(e) => {
            eprintln!("ERROR: Failed to build audio stream: {e}");
            return false;
        }
    };

    if let Err(e) = stream.play() {
        eprintln!("ERROR: Failed to start audio stream: {e}");
        return false;
    }
    *state.stream.lock() = Some(SendStream(stream));

    // ── 2. Grab pre-warmed WhisperState (or create fresh fallback) ────────
    let ctx = if let Some(c) = get_context(&state.context, Duration::from_secs(120)) {
        c
    } else {
        eprintln!("ERROR: Whisper model not ready");
        if let Some(s) = state.stream.lock().take() {
            drop(s);
        }
        return false;
    };

    let wstate = {
        let mut guard = state.whisper_state.lock();
        if let Some(ws) = guard.take() {
            ws
        } else {
            match ctx.create_state() {
                Ok(ws) => ws,
                Err(e) => {
                    eprintln!("ERROR: Failed to create whisper state: {e:?}");
                    if let Some(s) = state.stream.lock().take() {
                        drop(s);
                    }
                    return false;
                }
            }
        }
    };

    // ── 3. Set up session state ───────────────────────────────────────────
    let language = state.settings.lock().language.clone();
    let new_session_id = state.session_id.fetch_add(1, Ordering::SeqCst) + 1;
    state.audio_buffer.lock().clear();
    state.last_typed_text.lock().clear();
    state.is_recording.store(true, Ordering::SeqCst);

    // Put the state back so threads can access it
    *state.whisper_state.lock() = Some(wstate);

    eprintln!("Using audio device: {:?}", device.description());

    let is_rec = state.is_recording.clone();
    let audio_snap = state.audio_buffer.clone();
    let app_rt = app_handle.clone();
    let session = new_session_id;
    let lang_interim = language.clone();
    let whisper_state_interim = state.whisper_state.clone();

    // Volume meter thread
    let volume_app = app_handle.clone();
    let is_rec_vol = is_rec.clone();
    let audio_snap_vol = audio_snap.clone();
    thread::spawn(move || loop {
        thread::sleep(Duration::from_millis(50));
        if !is_rec_vol.load(Ordering::SeqCst) {
            break;
        }
        let rms = {
            let buf = audio_snap_vol.lock();
            if buf.is_empty() {
                continue;
            }
            let window = &buf[buf.len().saturating_sub(1600)..];
            (window.iter().map(|&x| x * x).sum::<f32>() / window.len() as f32).sqrt()
        };
        let _ = volume_app.emit("volume-level", (rms * 25.0_f32).min(1.0));
    });

    // Interim transcription thread
    thread::spawn(move || {
        const INTERIM_INTERVAL_MS: u64 = 1500;
        const FIRST_TICK_MS: u64 = 300; // zero-delay first tick
        const MAX_INTERIM_SAMPLES: usize = 16000 * 10; // 10s cap
        const OVERLAP_SAMPLES: usize = 16000; // 1s overlap

        let mut last_processed: usize = 0;
        let mut overlap_resampled: Vec<f32> = Vec::new();
        let mut is_first_tick = true;

        loop {
            let sleep_ms = if is_first_tick {
                FIRST_TICK_MS
            } else {
                INTERIM_INTERVAL_MS
            };
            thread::sleep(Duration::from_millis(sleep_ms));
            is_first_tick = false;
            if !is_rec.load(Ordering::SeqCst) {
                break;
            }

            let new_raw = {
                let buf = audio_snap.lock();
                if buf.len() <= last_processed {
                    continue;
                }
                let slice = &buf[last_processed..];
                let copied = slice.to_vec();
                last_processed = buf.len();
                copied
            };

            let new_resampled = resample_to_16k(&new_raw, input_rate);
            if new_resampled.len() < 800 {
                continue;
            }

            let mut chunk = overlap_resampled.clone();
            chunk.extend_from_slice(&new_resampled);
            if chunk.len() > MAX_INTERIM_SAMPLES {
                chunk = chunk[chunk.len() - MAX_INTERIM_SAMPLES..].to_vec();
            }

            if !has_voice_activity(&new_resampled) {
                continue;
            }

            let mut params = FullParams::new(whisper_rs::SamplingStrategy::Greedy { best_of: 1 });
            let lang = if lang_interim == "auto" {
                None
            } else {
                Some(lang_interim.as_str())
            };
            params.set_language(lang);
            params.set_n_threads(whisper_threads());
            params.set_print_special(false);
            params.set_print_progress(false);
            params.set_print_realtime(false);
            params.set_print_timestamps(false);

            let mut guard = whisper_state_interim.lock();
            if let Some(ref mut wstate) = *guard {
                if wstate.full(params, &chunk).is_ok() {
                    let text = wstate
                        .as_iter()
                        .map(|seg| seg.to_string())
                        .collect::<String>();
                    let trimmed = text.trim().to_string();
                    if !trimmed.is_empty() {
                        let payload = serde_json::json!({ "text": trimmed, "session": session });
                        let _ = app_rt.emit("transcription-interim", payload);
                    }
                }
            }

            overlap_resampled = if new_resampled.len() > OVERLAP_SAMPLES {
                new_resampled[new_resampled.len() - OVERLAP_SAMPLES..].to_vec()
            } else {
                new_resampled
            };
        }
    });

    true
}

#[tauri::command]
fn stop_recording(app_handle: tauri::AppHandle) -> bool {
    let state = app_handle.state::<AppState>();
    if !state.is_recording.load(Ordering::SeqCst) {
        return false;
    }

    state.is_recording.store(false, Ordering::SeqCst);
    if let Some(s) = state.stream.lock().take() {
        drop(s);
    }

    let raw = state.audio_buffer.lock().clone();
    let app_final = app_handle.clone();
    let whisper_state = state.whisper_state.clone();
    let last_typed_final = state.last_typed_text.clone();
    let audio_buffer_final = state.audio_buffer.clone();
    let ctx_cell = state.context.clone();
    let language = state.settings.lock().language.clone();

    let input_rate = {
        let host = cpal::default_host();
        match host.default_input_device() {
            Some(dev) => match dev.default_input_config() {
                Ok(cfg) => cfg.sample_rate() as usize,
                Err(_) => 48000, // sensible fallback
            },
            None => 48000,
        }
    };

    thread::spawn(move || {
        // Clear buffers regardless of whether audio is present
        audio_buffer_final.lock().clear();

        if raw.is_empty() {
            let _ = app_final.emit("processing-complete", ());
            return;
        }
        let resampled = resample_to_16k(&raw, input_rate);
        if !has_voice_activity(&resampled) {
            eprintln!("stop_recording: silent, skipping whisper");
            let _ = app_final.emit("processing-complete", ());
            return;
        }

        let mut guard = whisper_state.lock();
        let Some(mut wstate) = guard.take() else {
            eprintln!("Whisper state not available");
            let _ = app_final.emit("processing-complete", ());
            return;
        };
        drop(guard);

        let mut params = FullParams::new(whisper_rs::SamplingStrategy::Greedy { best_of: 1 });
        let lang = if language == "auto" {
            None
        } else {
            Some(language.as_str())
        };
        params.set_language(lang);
        params.set_n_threads(whisper_threads());
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);

        if let Err(e) = wstate.full(params, &resampled) {
            eprintln!("whisper error: {e:?}");
            let _ = app_final.emit("processing-complete", ());
            return;
        }
        let text = wstate
            .as_iter()
            .map(|seg| seg.to_string())
            .collect::<String>();
        let trimmed = text.trim().to_string();
        eprintln!("Transcription result: '{trimmed}'");
        if !trimmed.is_empty() {
            type_text_delta(&trimmed, &last_typed_final);
        }
        let _ = app_final.emit("processing-complete", ());

        // ── Memory hygiene + pre-warm next session ─────────────────────────
        drop(wstate);
        if let Some(ctx) = get_context(&ctx_cell, Duration::from_secs(120)) {
            match ctx.create_state() {
                Ok(ws) => {
                    *whisper_state.lock() = Some(ws);
                    eprintln!("Pre-warmed WhisperState for next session.");
                }
                Err(e) => eprintln!("Failed to pre-warm state: {e:?}"),
            }
        }
    });

    false
}

#[tauri::command]
fn toggle_meeting_capture(
    app_handle: tauri::AppHandle,
    state: tauri::State<'_, AppState>,
) -> Result<bool, String> {
    let meeting = state.meeting_capture.lock();
    let current = meeting.is_capturing();
    let new_state = !current;

    if new_state {
        let ctx = get_context(&state.context, Duration::from_secs(120))
            .ok_or_else(|| "Whisper model still loading, please wait...".to_string())?;
        let language = state.settings.lock().language.clone();
        meeting.start_capture()?;
        let audio_buf = meeting.get_audio_buffer();
        let system_audio_buf = meeting.get_system_audio_buffer();
        let mic_audio_buf = meeting.get_mic_audio_buffer();
        let is_capturing = meeting.get_is_capturing();
        let app_rt = app_handle.clone();

        // ── Create persistent WhisperState for this meeting session ─────────
        let wstate = match ctx.create_state() {
            Ok(ws) => ws,
            Err(e) => return Err(format!("Failed to create whisper state: {e:?}")),
        };
        *state.meeting_whisper_state.lock() = Some(wstate);
        let meeting_wstate = state.meeting_whisper_state.clone();

        // ── Create DB entry for this meeting ────────────────────────────────
        let started_at = Utc::now().to_rfc3339();
        let meeting_id = match state.db.lock().create_meeting(&started_at) {
            Ok(id) => {
                *state.active_meeting_id.lock() = Some(id);
                id
            }
            Err(e) => {
                eprintln!("[meeting] Failed to create DB entry: {e}");
                0
            }
        };
        let db = state.db.clone();
        let _active_id = state.active_meeting_id.clone();

        thread::spawn(move || {
            let chunk_interval = Duration::from_millis(8000);
            let max_samples = 16000 * 28;
            let overlap_samples = 16000 * 4;
            let mut overlap: Vec<f32> = Vec::new();
            let mut prev_transcript = String::new();
            let mut last_system_len: usize = 0;
            let mut last_mic_len: usize = 0;
            loop {
                thread::sleep(chunk_interval);
                if !is_capturing.load(Ordering::SeqCst) {
                    break;
                }
                let new_audio: Vec<f32> = {
                    let mut b = audio_buf.lock();
                    std::mem::take(&mut *b)
                };
                if new_audio.len() < 16000 * 2 {
                    continue;
                }
                if !has_voice_activity(&new_audio) {
                    eprintln!("[transcription] Skipping silent chunk");
                    continue;
                }

                // ── Speaker diarization: compare system vs mic energy ────────
                let (system_rms, mic_rms) = {
                    let sys_buf = system_audio_buf.lock();
                    let mic_buf = mic_audio_buf.lock();
                    let sys_new = if sys_buf.len() > last_system_len {
                        &sys_buf[last_system_len..]
                    } else {
                        &[]
                    };
                    let mic_new = if mic_buf.len() > last_mic_len {
                        &mic_buf[last_mic_len..]
                    } else {
                        &[]
                    };
                    last_system_len = sys_buf.len();
                    last_mic_len = mic_buf.len();
                    let sys_rms = if sys_new.is_empty() {
                        0.0
                    } else {
                        (sys_new.iter().map(|&x| x * x).sum::<f32>() / sys_new.len() as f32).sqrt()
                    };
                    let mic_rms = if mic_new.is_empty() {
                        0.0
                    } else {
                        (mic_new.iter().map(|&x| x * x).sum::<f32>() / mic_new.len() as f32).sqrt()
                    };
                    (sys_rms, mic_rms)
                };
                let speaker = if mic_rms > system_rms * 1.2 {
                    "You"
                } else if system_rms > mic_rms * 1.2 {
                    "Participant"
                } else {
                    "Mixed"
                };
                eprintln!(
                    "[diarization] system_rms={system_rms:.6} mic_rms={mic_rms:.6} → {speaker}"
                );

                let mut audio = overlap.clone();
                audio.extend_from_slice(&new_audio);
                if audio.len() > max_samples {
                    audio = audio[audio.len() - max_samples..].to_vec();
                }
                eprintln!(
                    "[transcription] Processing {}s ({}s overlap + {}s new)",
                    audio.len() / 16000,
                    overlap.len() / 16000,
                    new_audio.len() / 16000
                );

                let mut guard = meeting_wstate.lock();
                let result = if let Some(ref mut wstate) = *guard {
                    let mut params =
                        FullParams::new(whisper_rs::SamplingStrategy::Greedy { best_of: 1 });
                    let lang = if language == "auto" {
                        None
                    } else {
                        Some(language.as_str())
                    };
                    params.set_language(lang);
                    params.set_n_threads(whisper_threads());
                    params.set_print_special(false);
                    params.set_print_progress(false);
                    params.set_print_realtime(false);
                    params.set_print_timestamps(false);
                    params.set_no_speech_thold(0.5);
                    if !prev_transcript.is_empty() {
                        params.set_initial_prompt(&prev_transcript);
                    }
                    match wstate.full(params, &audio) {
                        Ok(()) => {
                            if wstate.full_n_segments() > 0 {
                                let text: String = wstate
                                    .as_iter()
                                    .map(|seg| seg.to_string())
                                    .collect::<String>();
                                let trimmed = text.trim().to_string();
                                if trimmed.is_empty() {
                                    None
                                } else {
                                    Some(trimmed)
                                }
                            } else {
                                None
                            }
                        }
                        Err(e) => {
                            eprintln!("whisper error: {e:?}");
                            None
                        }
                    }
                } else {
                    None
                };
                drop(guard);

                if let Some(text) = result {
                    eprintln!("[transcription] Result [{speaker}]: '{text}'");
                    prev_transcript = if text.len() > 100 {
                        text[text.len() - 100..].to_string()
                    } else {
                        text.clone()
                    };
                    if meeting_id > 0 {
                        let txt = format!("{text} ");
                        let _ = db.lock().append_transcript(meeting_id, &txt);
                        let _ = db.lock().add_segment(meeting_id, speaker, &text);
                    }
                    let _ = app_rt.emit(
                        "meeting-transcription",
                        serde_json::json!({ "text": text, "speaker": speaker }),
                    );
                } else {
                    eprintln!("[transcription] Filtered out");
                }

                overlap = if new_audio.len() > overlap_samples {
                    new_audio[new_audio.len() - overlap_samples..].to_vec()
                } else {
                    new_audio
                };
            }
        });
    } else {
        let audio = meeting.stop_capture()?;
        let app_final = app_handle.clone();
        let ctx_cell = state.context.clone();
        let language = state.settings.lock().language.clone();
        let db = state.db.clone();
        let active_id = state.active_meeting_id.clone();
        let meeting_wstate = state.meeting_whisper_state.clone();

        thread::spawn(move || {
            // Final transcription using the persistent state
            let mut guard = meeting_wstate.lock();
            let final_text = if let Some(ref mut wstate) = *guard {
                let mut params =
                    FullParams::new(whisper_rs::SamplingStrategy::Greedy { best_of: 1 });
                let lang = if language == "auto" {
                    None
                } else {
                    Some(language.as_str())
                };
                params.set_language(lang);
                params.set_n_threads(whisper_threads());
                params.set_print_special(false);
                params.set_print_progress(false);
                params.set_print_realtime(false);
                params.set_print_timestamps(false);
                if let Err(e) = wstate.full(params, &audio) {
                    eprintln!("whisper error: {e:?}");
                    String::new()
                } else {
                    wstate
                        .as_iter()
                        .map(|seg| seg.to_string())
                        .collect::<String>()
                        .trim()
                        .to_string()
                }
            } else {
                // Fallback: create fresh state
                let ctx = if let Some(c) = get_context(&ctx_cell, Duration::from_secs(120)) {
                    c
                } else {
                    let _ = app_final.emit("meeting-result", "(model not ready)");
                    return;
                };
                run_whisper(&ctx, &audio, &language)
            };
            drop(guard);
            *meeting_wstate.lock() = None; // clear for GC

            if !final_text.is_empty() {
                let _ = app_final.emit("meeting-result", &final_text);
            }

            // End meeting in DB
            if let Some(id) = *active_id.lock() {
                let ended_at = Utc::now().to_rfc3339();
                let title = if final_text.len() > 40 {
                    final_text[..40].to_string()
                } else {
                    final_text.clone()
                };
                let _ = db.lock().end_meeting(id, &title, &ended_at);
                *active_id.lock() = None;
            }
        });
    }
    Ok(new_state)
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
fn get_meeting(state: tauri::State<'_, AppState>, id: i64) -> Result<Option<db::Meeting>, String> {
    state.db.lock().get_meeting(id).map_err(|e| e.to_string())
}

#[tauri::command]
fn search_meetings(
    state: tauri::State<'_, AppState>,
    query: String,
) -> Result<Vec<db::Meeting>, String> {
    state
        .db
        .lock()
        .search_meetings(&query)
        .map_err(|e| e.to_string())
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

#[tauri::command]
fn type_text(text: String) -> Result<(), String> {
    type_text_sync(&text)
}

fn type_text_sync(text: &str) -> Result<(), String> {
    let mut enigo = Enigo::new(&Settings::default()).map_err(|e| e.to_string())?;
    enigo.text(text).map_err(|e| e.to_string())?;
    Ok(())
}

/// Type only the newly-appended suffix of `text` compared to what was
/// previously typed.  Updates `last_typed` so subsequent calls are
/// idempotent.  If `text` does not start with the previously-typed
/// prefix we fall back to typing the full string (rare with greedy
/// decoding on clean speech).
fn type_text_delta(text: &str, last_typed: &Mutex<String>) {
    let mut prev = last_typed.lock();
    if text.starts_with(&*prev) {
        let suffix = &text[prev.len()..];
        if !suffix.is_empty() && type_text_sync(suffix).is_ok() {
            *prev = text.to_string();
        }
    } else {
        // Fallback: type the whole thing. May duplicate in edge cases,
        // but ensures no text is lost.
        if type_text_sync(text).is_ok() {
            *prev = text.to_string();
        }
    }
}

#[tauri::command]
fn whisper_ready(state: tauri::State<'_, AppState>) -> bool {
    state.context.lock().is_some()
}

#[tauri::command]
fn generate_summary(
    state: tauri::State<'_, AppState>,
    id: i64,
    app_handle: tauri::AppHandle,
) -> Result<serde_json::Value, String> {
    // Ensure summarizer model is loaded
    {
        let mut guard = state.summarizer.lock();
        if guard.is_none() {
            let model_path = support_dir().join("Llama-3.2-1B-Instruct-Q4_K_M.gguf");
            if !model_path.exists() {
                // Download in background and return pending
                thread::spawn(move || {
                    let _ = summarizer::download_summary_model(&app_handle);
                });
                return Ok(serde_json::json!({ "status": "downloading" }));
            }
            *guard = summarizer::SummarizerState::load(&support_dir());
        }
    }

    let meeting = state
        .db
        .lock()
        .get_meeting(id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "Meeting not found".to_string())?;

    if meeting.transcript.is_empty() {
        return Err("Transcript is empty — nothing to summarize".to_string());
    }

    let guard = state.summarizer.lock();
    let summarizer = guard
        .as_ref()
        .ok_or_else(|| "Summary model not available".to_string())?;

    let (summary, action_items) = summarizer.generate(&meeting.transcript)?;

    // Persist to DB
    state
        .db
        .lock()
        .set_summary(id, &summary, &action_items)
        .map_err(|e| e.to_string())?;

    Ok(serde_json::json!({
        "status": "done",
        "summary": summary,
        "action_items": action_items,
    }))
}

#[tauri::command]
fn get_ai_model_status() -> serde_json::Value {
    let whisper_ready = model_path().exists() && encoder_path().exists();
    let summary_ready = support_dir()
        .join("Llama-3.2-1B-Instruct-Q4_K_M.gguf")
        .exists();
    serde_json::json!({
        "whisper_ready": whisper_ready,
        "summary_ready": summary_ready,
    })
}

#[tauri::command]
fn start_summary_model_download(app_handle: tauri::AppHandle) {
    thread::spawn(move || {
        let _ = summarizer::download_summary_model(&app_handle);
    });
}

// ── Entry point ───────────────────────────────────────────────────────────────

#[cfg_attr(mobile, tauri::mobile_entry_point)]
/// Application entry point. Loads settings, initializes the Whisper model,
/// sets up the system tray, global shortcut, and window management.
#[allow(unsafe_code)]
pub fn run() {
    // Timestamped log to /tmp/wisp.log
    {
        use std::io::Write;
        let (read_fd, write_fd) = {
            let mut fds = [0i32; 2];
            unsafe {
                libc::pipe(fds.as_mut_ptr());
            }
            (fds[0], fds[1])
        };
        unsafe {
            libc::dup2(write_fd, 2);
            libc::close(write_fd);
        }
        thread::spawn(move || {
            use std::io::{BufRead, BufReader};
            let file = std::fs::File::create("/tmp/wisp.log").unwrap();
            let mut out = std::io::BufWriter::new(file);
            let reader = BufReader::new(unsafe {
                use std::os::unix::io::FromRawFd;
                std::fs::File::from_raw_fd(read_fd)
            });
            for line in reader.lines().flatten() {
                let now = chrono::Local::now().format("%H:%M:%S%.3f");
                let _ = writeln!(out, "[{now}] {line}");
                let _ = out.flush();
            }
        });
    }

    let dir = support_dir();
    std::fs::create_dir_all(&dir).ok();

    let db = match MeetingDb::open(&dir) {
        Ok(db) => Arc::new(Mutex::new(db)),
        Err(e) => {
            eprintln!("FATAL: Failed to open meeting database: {e}");
            std::process::exit(1);
        }
    };

    let settings = load_settings();
    let initial_shortcut = settings.shortcut.clone();
    eprintln!(
        "Settings loaded: shortcut={}, language={}",
        settings.shortcut, settings.language
    );

    let ctx_cell: Arc<Mutex<Option<Arc<WhisperContext>>>> = Arc::new(Mutex::new(None));
    let ctx_cell_bg = ctx_cell.clone();
    let ctx_cell_watch = ctx_cell.clone();

    let prewarmed_state: Arc<Mutex<Option<whisper_rs::WhisperState>>> = Arc::new(Mutex::new(None));
    let prewarmed_state_bg = prewarmed_state.clone();

    // Model loader will be spawned in .setup() so we have an AppHandle for error events.

    let sc = initial_shortcut
        .parse::<tauri_plugin_global_shortcut::Shortcut>()
        .expect("Invalid shortcut in settings");

    tauri::Builder::default()
        .plugin(tauri_plugin_autostart::init(
            MacosLauncher::LaunchAgent,
            None,
        ))
        .manage(AppState {
            context: ctx_cell,
            is_recording: Arc::new(AtomicBool::new(false)),
            audio_buffer: Arc::new(Mutex::new(Vec::new())),
            stream: Arc::new(Mutex::new(None)),
            meeting_capture: Arc::new(Mutex::new(MeetingAudioCapture::new())),
            session_id: Arc::new(AtomicU64::new(0)),
            settings: Arc::new(Mutex::new(settings)),
            whisper_state: prewarmed_state,
            meeting_whisper_state: Arc::new(Mutex::new(None)),
            last_typed_text: Arc::new(Mutex::new(String::new())),
            db,
            active_meeting_id: Arc::new(Mutex::new(None)),
            summarizer: Arc::new(Mutex::new(
                summarizer::SummarizerState::load(&support_dir()),
            )),
        })
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_shortcut(sc)
                .unwrap()
                .with_handler(|app, _shortcut, event| {
                    eprintln!("Shortcut event: {:?} - {:?}", _shortcut, event.state());
                    match event.state() {
                        ShortcutState::Pressed => {
                            let handle = app.clone();
                            if start_recording(handle) {
                                if let Some(w) = app.get_webview_window("indicator") {
                                    let _ = w.show();
                                }
                                let _ = app.emit("recording-started", ());
                            } else {
                                eprintln!("Failed to start recording")
                            }
                        }
                        ShortcutState::Released => {
                            let handle = app.clone();
                            let _ = stop_recording(handle);
                            let _ = app.emit("recording-stopped", ());
                            let _ = app.emit("processing-started", ());
                        }
                    }
                })
                .build(),
        )
        .plugin(tauri_plugin_notification::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .setup(|app| {
            let onboarding_done = support_dir().join(".onboarding_complete").exists();
            let permissions_done = support_dir().join(".permissions_complete").exists();
            let all_models_ready = model_path().exists() && encoder_path().exists();

            // Health-check: verify permissions haven't been revoked since last run
            let permissions_revoked = if permissions_done {
                let acc = unsafe {
                    #[link(name = "ApplicationServices", kind = "framework")]
                    extern "C" {
                        fn AXIsProcessTrustedWithOptions(options: *const std::ffi::c_void) -> bool;
                    }
                    AXIsProcessTrustedWithOptions(std::ptr::null())
                };
                let scr = check_screen_recording_internal();
                eprintln!(
                    "[startup] permission health-check: accessibility={acc}, screen_recording={scr}"
                );
                if !acc || !scr {
                    eprintln!("[startup] permissions revoked — clearing .permissions_complete");
                    let _ = std::fs::remove_file(support_dir().join(".permissions_complete"));
                }
                !acc || !scr
            } else {
                false
            };

            // Show onboarding if: not finished, or models missing, or permissions not confirmed (or revoked)
            if !onboarding_done || !all_models_ready || !permissions_done || permissions_revoked {
                if let Some(w) = app.get_webview_window("onboarding") {
                    let _ = w.show();
                    let _ = w.set_focus();
                }
            }

            let _ = app.emit("model-loading", ());

            // Spawn model loader thread with AppHandle for error reporting
            let loader_app = app.handle().clone();
            let model_p = model_path();
            let encoder_p = encoder_path();
            thread::spawn(move || {
                loop {
                    if model_p.exists() && encoder_p.exists() {
                        break;
                    }
                    thread::sleep(Duration::from_millis(500));
                }
                let path_str = model_p.to_str().unwrap().to_string();
                eprintln!("Loading whisper model from: {path_str}");
                eprintln!("Core ML encoder at: {encoder_p:?}");
                let mut ctx_params = WhisperContextParameters::default();
                ctx_params.flash_attn = true;
                match WhisperContext::new_with_params(&path_str, ctx_params) {
                    Ok(ctx) => {
                        eprintln!("Whisper loaded, warming up...");
                        let silence = vec![0.0f32; 16000];
                        let _ = run_whisper(&ctx, &silence, "en");
                        eprintln!("Whisper model ready.");
                        match ctx.create_state() {
                            Ok(ws) => {
                                *prewarmed_state_bg.lock() = Some(ws);
                                eprintln!("Pre-warmed WhisperState ready.");
                            }
                            Err(e) => eprintln!("Failed to pre-warm whisper state: {e:?}"),
                        }
                        *ctx_cell_bg.lock() = Some(Arc::new(ctx));
                    }
                    Err(e) => {
                        eprintln!("Failed to load whisper model: {e:?}");
                        let _ = loader_app.emit("model-load-error", format!("{e:?}"));
                    }
                }
            });

            let app_handle = app.handle().clone();
            thread::spawn(move || loop {
                thread::sleep(Duration::from_millis(500));
                if ctx_cell_watch.lock().is_some() {
                    let _ = app_handle.emit("model-ready", ());
                    break;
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
                        if let Some(w) = app.get_webview_window("meeting") {
                            let _ = w.show();
                            let _ = w.set_focus();
                        }
                    }
                    "settings" => {
                        if let Some(w) = app.get_webview_window("settings") {
                            let _ = w.show();
                            let _ = w.set_focus();
                        }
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
            start_recording,
            stop_recording,
            toggle_meeting_capture,
            get_meeting_status,
            list_meetings,
            get_meeting,
            search_meetings,
            delete_meeting,
            get_meeting_segments,
            update_meeting_title,
            update_meeting_summary,
            type_text,
            whisper_ready,
            generate_summary,
            open_system_pref,
            check_permissions,
            request_accessibility_access,
            check_screen_recording,
            request_screen_recording_access,
            complete_onboarding,
            complete_permissions,
            get_onboarding_step,
            close_onboarding,
            retry_download,
            model_downloaded,
            request_microphone,
            frontend_ready,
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
                // Drop whisper states
                if let Some(mut ws) = state.meeting_whisper_state.try_lock() {
                    *ws = None;
                }
                if let Some(mut ws) = state.whisper_state.try_lock() {
                    *ws = None;
                }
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
