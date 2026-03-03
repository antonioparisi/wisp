mod meeting_capture;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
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
extern crate libc;

// ── Constants ─────────────────────────────────────────────────────────────────

const MODEL_URL: &str =
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin";
const MODEL_FILENAME: &str = "ggml-large-v3-turbo.bin";

const ENCODER_URL: &str =
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-encoder.mlmodelc.zip";
const ENCODER_DIRNAME: &str = "ggml-large-v3-turbo-encoder.mlmodelc";

// ── Settings ──────────────────────────────────────────────────────────────────

#[derive(serde::Serialize, serde::Deserialize, Clone)]
struct WispSettings {
    shortcut: String,
    language: String,
    launch_at_login: bool,
}

impl Default for WispSettings {
    fn default() -> Self {
        Self {
            shortcut: "Shift+Alt+D".to_string(),
            language: "en".to_string(),
            launch_at_login: false,
        }
    }
}

fn settings_path() -> std::path::PathBuf {
    dirs::data_local_dir().unwrap().join("Wisp").join("settings.json")
}

fn load_settings() -> WispSettings {
    let path = settings_path();
    if let Ok(data) = std::fs::read_to_string(&path) {
        if let Ok(s) = serde_json::from_str(&data) {
            return s;
        }
    }
    WispSettings::default()
}

fn write_settings(s: &WispSettings) -> Result<(), String> {
    let path = settings_path();
    std::fs::create_dir_all(path.parent().unwrap()).ok();
    let json = serde_json::to_string_pretty(s).map_err(|e| e.to_string())?;
    std::fs::write(&path, json).map_err(|e| e.to_string())
}

// ── App state ─────────────────────────────────────────────────────────────────

struct SendStream(cpal::Stream);
unsafe impl Send for SendStream {}

struct AppState {
    context: Arc<Mutex<Option<Arc<WhisperContext>>>>,
    is_recording: Arc<AtomicBool>,
    audio_buffer: Arc<Mutex<Vec<f32>>>,
    stream: Arc<Mutex<Option<SendStream>>>,
    meeting_capture: Arc<Mutex<MeetingAudioCapture>>,
    session_id: Arc<AtomicU64>,
    settings: Arc<Mutex<WispSettings>>,
}

// ── Helpers ───────────────────────────────────────────────────────────────────

fn run_whisper(ctx: &WhisperContext, audio: &[f32], language: &str) -> String {
    if audio.len() < 1600 { return String::new(); }
    let mut wstate = ctx.create_state().expect("whisper state failed");
    let mut params = FullParams::new(whisper_rs::SamplingStrategy::Greedy { best_of: 1 });
    let lang = if language == "auto" { None } else { Some(language) };
    params.set_language(lang);
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    if let Err(e) = wstate.full(params, audio) {
        eprintln!("whisper error: {:?}", e);
        return String::new();
    }
    wstate.as_iter().map(|seg| seg.to_string()).collect::<Vec<_>>().join("")
}

fn resample_to_16k(audio: &[f32], src_rate: usize) -> Vec<f32> {
    if src_rate == 16000 { return audio.to_vec(); }
    let ratio = 16000.0 / src_rate as f64;
    let new_len = (audio.len() as f64 * ratio) as usize;
    (0..new_len).map(|i| {
        let src = i as f64 / ratio;
        let lo = src.floor() as usize;
        let hi = (lo + 1).min(audio.len() - 1);
        let t = (src - lo as f64) as f32;
        audio[lo] * (1.0 - t) + audio[hi] * t
    }).collect()
}

fn has_voice_activity(audio: &[f32]) -> bool {
    if audio.is_empty() { return false; }
    let rms = (audio.iter().map(|&x| x * x).sum::<f32>() / audio.len() as f32).sqrt();
    eprintln!("[VAD] RMS: {:.6}", rms);
    rms > 0.002
}

fn run_whisper_meeting_prompted(
    ctx: &WhisperContext,
    audio: &[f32],
    language: &str,
    prompt: &str,
) -> Option<String> {
    if audio.len() < 1600 { return None; }
    let mut wstate = ctx.create_state().expect("whisper state failed");
    let mut params = FullParams::new(whisper_rs::SamplingStrategy::Greedy { best_of: 1 });
    let lang = if language == "auto" { None } else { Some(language) };
    params.set_language(lang);
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    params.set_no_speech_thold(0.5);
    // Previous transcript as initial prompt improves word continuity across chunks
    if !prompt.is_empty() {
        params.set_initial_prompt(prompt);
    }
    if let Err(e) = wstate.full(params, audio) {
        eprintln!("whisper error: {:?}", e);
        return None;
    }
    if wstate.full_n_segments() == 0 { return None; }
    let text: String = wstate.as_iter().map(|seg| seg.to_string()).collect::<Vec<_>>().join("");
    let trimmed = text.trim().to_string();
    if trimmed.is_empty() { None } else { Some(trimmed) }
}

fn run_whisper_meeting(ctx: &WhisperContext, audio: &[f32], language: &str) -> Option<String> {
    if audio.len() < 1600 { return None; }
    let mut wstate = ctx.create_state().expect("whisper state failed");
    let mut params = FullParams::new(whisper_rs::SamplingStrategy::Greedy { best_of: 1 });
    let lang = if language == "auto" { None } else { Some(language) };
    params.set_language(lang);
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    params.set_no_speech_thold(0.6);
    if let Err(e) = wstate.full(params, audio) {
        eprintln!("whisper error: {:?}", e);
        return None;
    }
    if wstate.full_n_segments() == 0 { return None; }
    let text: String = wstate.as_iter().map(|seg| seg.to_string()).collect::<Vec<_>>().join("");
    let trimmed = text.trim().to_string();
    if trimmed.is_empty() { None } else { Some(trimmed) }
}

fn get_context(
    ctx_cell: &Arc<Mutex<Option<Arc<WhisperContext>>>>,
    timeout: Duration,
) -> Option<Arc<WhisperContext>> {
    let deadline = std::time::Instant::now() + timeout;
    loop {
        {
            let lock = ctx_cell.lock();
            if let Some(ref ctx) = *lock { return Some(ctx.clone()); }
        }
        if std::time::Instant::now() >= deadline { return None; }
        thread::sleep(Duration::from_millis(200));
    }
}

fn parse_shortcut(s: &str) -> Result<tauri_plugin_global_shortcut::Shortcut, String> {
    s.parse().map_err(|e| format!("Invalid shortcut '{}': {}", s, e))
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
        .map_err(|e| format!("Failed to build client: {}", e))?;

    let resp = client.get(url).send()
        .map_err(|e| format!("Request failed for {}: {}", label, e))?;

    if !resp.status().is_success() {
        return Err(format!("HTTP {} for {}", resp.status(), label));
    }

    // Use actual content-length from server — no guessing
    let total = resp.content_length().unwrap_or(0);
    eprintln!("Downloading {}: {:.2} MB", label, total as f64 / 1e6);

    let part_path = dest.with_extension("part");
    let mut file = std::fs::File::create(&part_path)
        .map_err(|e| format!("Cannot create {}: {}", label, e))?;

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
                return Err(format!("Read error for {}: {}", label, e));
            }
        };
        file.write_all(&buf[..n]).map_err(|e| {
            let _ = std::fs::remove_file(&part_path);
            format!("Write error for {}: {}", label, e)
        })?;
        downloaded += n as u64;

        if last_emit.elapsed() >= Duration::from_millis(100) {
            let percent = if total > 0 {
                (downloaded as f64 / total as f64 * 100.0).min(100.0) as f32
            } else { 0.0 };
            let _ = app.emit("download-progress", serde_json::json!({
                "downloaded": downloaded,
                "total": total,
                "percent": percent,
                "label": label,
            }));
            last_emit = std::time::Instant::now();
        }
    }

    std::fs::rename(&part_path, dest)
        .map_err(|e| format!("Failed to finalize {}: {}", label, e))?;

    eprintln!("{} download complete", label);
    Ok(())
}

fn unzip_encoder(zip_path: &std::path::Path, dest_dir: &std::path::Path) -> Result<(), String> {
    let file = std::fs::File::open(zip_path)
        .map_err(|e| format!("Cannot open zip: {}", e))?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|e| format!("Cannot read zip: {}", e))?;

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)
            .map_err(|e| format!("Zip entry error: {}", e))?;
        let out_path = dest_dir.join(entry.name());
        if entry.is_dir() {
            std::fs::create_dir_all(&out_path).ok();
        } else {
            if let Some(parent) = out_path.parent() {
                std::fs::create_dir_all(parent).ok();
            }
            let mut out = std::fs::File::create(&out_path)
                .map_err(|e| format!("Cannot create {:?}: {}", out_path, e))?;
            std::io::copy(&mut entry, &mut out)
                .map_err(|e| format!("Cannot extract {:?}: {}", out_path, e))?;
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
    let bin_dest     = model_path();
    let encoder_dest = encoder_path();
    let zip_dest     = support_dir().join("ggml-large-v3-turbo-encoder.mlmodelc.zip");

    let need_bin     = !bin_dest.exists();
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
            Ok(_)  => {}
            Err(e) => { let _ = app.emit("download-error", e); return; }
        }
    }

    // 2. Download encoder zip
    if need_encoder {
        let _ = app.emit("download-step", "encoder");
        match download_file(&app, ENCODER_URL, &zip_dest, "encoder") {
            Ok(_)  => {}
            Err(e) => { let _ = app.emit("download-error", e); return; }
        }

        // 3. Unzip encoder
        let _ = app.emit("download-step", "unzip");
        eprintln!("Unzipping Core ML encoder...");
        match unzip_encoder(&zip_dest, &support_dir()) {
            Ok(_) => {
                let _ = std::fs::remove_file(&zip_dest);
                eprintln!("Encoder ready at {:?}", encoder_dest);
            }
            Err(e) => { let _ = app.emit("download-error", e); return; }
        }
    }

    let _ = app.emit("download-complete", ());
}

// ── Commands ──────────────────────────────────────────────────────────────────

#[tauri::command]
fn open_system_pref(url: String) -> Result<(), String> {
    std::process::Command::new("open").arg(&url).spawn().map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
fn check_permissions() -> serde_json::Value {
    let accessibility = unsafe {
        #[link(name = "ApplicationServices", kind = "framework")]
        extern "C" {
            fn AXIsProcessTrustedWithOptions(options: *const std::ffi::c_void) -> bool;
        }
        AXIsProcessTrustedWithOptions(std::ptr::null())
    };
    serde_json::json!({ "accessibility": accessibility })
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
    let onboarding_done  = support_dir().join(".onboarding_complete").exists();

    if onboarding_done {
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
    if mgr.is_registered(sc.clone()) {
        return serde_json::json!({ "ok": true });
    }
    match mgr.register(sc.clone()) {
        Ok(_) => { let _ = mgr.unregister(sc); serde_json::json!({ "ok": true }) }
        Err(e) => serde_json::json!({ "ok": false, "error": format!("{}", e) })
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
    let new_settings = WispSettings { shortcut: shortcut.clone(), language: language.clone(), launch_at_login };
    {
        let old = state.settings.lock().shortcut.clone();
        if old != shortcut {
            let mgr = app_handle.global_shortcut();
            let _ = mgr.unregister(parse_shortcut(&old)?);
            mgr.register(parse_shortcut(&shortcut)?)
                .map_err(|e| format!("Failed to register shortcut: {}", e))?;
            eprintln!("Shortcut changed: {} → {}", old, shortcut);
        }
    }
    {
        use tauri_plugin_autostart::ManagerExt;
        let autostart = app_handle.autolaunch();
        if launch_at_login { let _ = autostart.enable(); } else { let _ = autostart.disable(); }
    }
    write_settings(&new_settings)?;
    *state.settings.lock() = new_settings;
    Ok(())
}

#[tauri::command]
fn start_recording(app_handle: tauri::AppHandle) -> bool {
    let state = app_handle.state::<AppState>();
    if state.is_recording.load(Ordering::SeqCst) { return true; }

    let ctx = match get_context(&state.context, Duration::from_secs(120)) {
        Some(c) => c,
        None => { eprintln!("ERROR: Whisper model not ready"); return false; }
    };

    let language = state.settings.lock().language.clone();
    let new_session_id = state.session_id.fetch_add(1, Ordering::SeqCst) + 1;
    state.audio_buffer.lock().clear();
    state.is_recording.store(true, Ordering::SeqCst);

    let host = cpal::default_host();
    let device = match host.default_input_device() {
        Some(d) => d,
        None => {
            eprintln!("ERROR: No input device available!");
            state.is_recording.store(false, Ordering::SeqCst);
            return false;
        }
    };
    let config = match device.default_input_config() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("ERROR: Could not get default input config: {}", e);
            state.is_recording.store(false, Ordering::SeqCst);
            return false;
        }
    };
    eprintln!("Using audio device: {:?}", device.description());

    let channels = config.channels();
    let input_rate = u32::from(config.sample_rate()) as usize;
    let audio_ref = state.audio_buffer.clone();
    let err_fn = |err| eprintln!("stream error: {}", err);

    let stream = match config.sample_format() {
        cpal::SampleFormat::F32 => device.build_input_stream(
            &config.into(),
            move |data: &[f32], _: &_| {
                let mut buf = audio_ref.lock();
                if channels == 2 {
                    for chunk in data.chunks_exact(2) { buf.push((chunk[0] + chunk[1]) * 0.5); }
                } else { buf.extend_from_slice(data); }
            },
            err_fn, None,
        ).unwrap(),
        cpal::SampleFormat::I16 => {
            let ar = state.audio_buffer.clone();
            device.build_input_stream(&config.into(),
                move |data: &[i16], _: &_| {
                    let mut buf = ar.lock();
                    for &s in data { buf.push(s as f32 / i16::MAX as f32); }
                }, err_fn, None).unwrap()
        }
        _ => {
            let ar = state.audio_buffer.clone();
            device.build_input_stream(&config.into(),
                move |data: &[u16], _: &_| {
                    let mut buf = ar.lock();
                    for &s in data { buf.push((s as f32 / u16::MAX as f32) * 2.0 - 1.0); }
                }, err_fn, None).unwrap()
        }
    };

    stream.play().unwrap();
    *state.stream.lock() = Some(SendStream(stream));

    let is_rec = state.is_recording.clone();
    let audio_snap = state.audio_buffer.clone();
    let app_rt = app_handle.clone();
    let session = new_session_id;
    let lang_interim = language.clone();

    // Volume meter thread
    let volume_app = app_handle.clone();
    let is_rec_vol = is_rec.clone();
    let audio_snap_vol = audio_snap.clone();
    thread::spawn(move || {
        loop {
            thread::sleep(Duration::from_millis(50));
            if !is_rec_vol.load(Ordering::SeqCst) { break; }
            let raw = audio_snap_vol.lock().clone();
            if raw.is_empty() { continue; }
            let rms = (raw.iter().map(|&x| x * x).sum::<f32>() / raw.len() as f32).sqrt();
            let _ = volume_app.emit("volume-level", (rms * 25.0_f32).min(1.0));
        }
    });

    // Interim transcription thread
    // Fix: only process NEW audio each tick (O(n) not O(n²))
    // Fix: cap context to 10s so interim stays fast
    // Fix: reuse WhisperState across ticks within a session
    thread::spawn(move || {
        const INTERIM_INTERVAL_MS: u64 = 1500;
        const MAX_INTERIM_SAMPLES: usize = 16000 * 10; // 10s cap
        const OVERLAP_SAMPLES: usize     = 16000 * 1;  // 1s overlap between chunks

        let mut last_processed: usize = 0; // raw (pre-resample) sample cursor
        let mut overlap_resampled: Vec<f32> = Vec::new();

        loop {
            thread::sleep(Duration::from_millis(INTERIM_INTERVAL_MS));
            if !is_rec.load(Ordering::SeqCst) { break; }

            let raw = audio_snap.lock().clone();
            if raw.len() <= last_processed { continue; }

            // Only new samples since last tick
            let new_raw = raw[last_processed..].to_vec();
            last_processed = raw.len();

            let new_resampled = resample_to_16k(&new_raw, input_rate);
            if new_resampled.len() < 800 { continue; }

            // Build context: overlap from previous tick + new audio, capped at MAX
            let mut chunk = overlap_resampled.clone();
            chunk.extend_from_slice(&new_resampled);
            if chunk.len() > MAX_INTERIM_SAMPLES {
                chunk = chunk[chunk.len() - MAX_INTERIM_SAMPLES..].to_vec();
            }

            if !has_voice_activity(&new_resampled) { continue; }

            let text = run_whisper(&ctx, &chunk, &lang_interim);
            let trimmed = text.trim().to_string();
            if !trimmed.is_empty() {
                let payload = serde_json::json!({ "text": trimmed, "session": session });
                let _ = app_rt.emit("transcription-interim", payload);
            }

            // Keep last OVERLAP_SAMPLES as context for next tick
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
    if !state.is_recording.load(Ordering::SeqCst) { return false; }

    state.is_recording.store(false, Ordering::SeqCst);
    if let Some(s) = state.stream.lock().take() { drop(s); }

    let raw = state.audio_buffer.lock().clone();
    let app_final = app_handle.clone();
    let ctx_cell = state.context.clone();
    let language = state.settings.lock().language.clone();

    let host = cpal::default_host();
    let dev = host.default_input_device().expect("no input device");
    let input_rate = u32::from(dev.default_input_config().unwrap().sample_rate()) as usize;

    thread::spawn(move || {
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
        let ctx = match get_context(&ctx_cell, Duration::from_secs(120)) {
            Some(c) => c,
            None => {
                eprintln!("Model not ready");
                let _ = app_final.emit("processing-complete", ());
                return;
            }
        };
        let text = run_whisper(&ctx, &resampled, &language);
        let trimmed = text.trim().to_string();
        eprintln!("Transcription result: '{}'", trimmed);
        if !trimmed.is_empty() {
            if let Err(e) = type_text_sync(&trimmed) {
                eprintln!("Failed to type text: {}", e);
            }
        }
        let _ = app_final.emit("processing-complete", ());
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
        let is_capturing = meeting.get_is_capturing();
        let app_rt = app_handle.clone();

        thread::spawn(move || {
            // Longer chunks = more context = much better accuracy
            let chunk_interval  = Duration::from_millis(8000);
            let max_samples     = 16000 * 28;
            let overlap_samples = 16000 * 4; // 4s overlap for continuity
            let mut overlap: Vec<f32> = Vec::new();
            let mut prev_transcript = String::new();
            loop {
                thread::sleep(chunk_interval);
                if !is_capturing.load(Ordering::SeqCst) { break; }
                let new_audio: Vec<f32> = { let mut b = audio_buf.lock(); std::mem::take(&mut *b) };
                if new_audio.len() < 16000 * 2 { continue; } // need at least 2s
                if !has_voice_activity(&new_audio) {
                    eprintln!("[transcription] Skipping silent chunk");
                    continue; // keep overlap on silence for when speech resumes
                }
                let mut audio = overlap.clone();
                audio.extend_from_slice(&new_audio);
                if audio.len() > max_samples { audio = audio[audio.len() - max_samples..].to_vec(); }
                eprintln!("[transcription] Processing {}s ({}s overlap + {}s new)",
                    audio.len() / 16000, overlap.len() / 16000, new_audio.len() / 16000);
                match run_whisper_meeting_prompted(&ctx, &audio, &language, &prev_transcript) {
                    Some(text) => {
                        eprintln!("[transcription] Result: '{}'", text);
                        // Keep last ~100 chars as prompt for next chunk
                        prev_transcript = if text.len() > 100 {
                            text[text.len()-100..].to_string()
                        } else { text.clone() };
                        let _ = app_rt.emit("meeting-transcription", text);
                    }
                    None => eprintln!("[transcription] Filtered out"),
                }
                overlap = if new_audio.len() > overlap_samples {
                    new_audio[new_audio.len() - overlap_samples..].to_vec()
                } else { new_audio };
            }
        });
    } else {
        let audio = meeting.stop_capture()?;
        let app_final = app_handle.clone();
        let ctx_cell = state.context.clone();
        let language = state.settings.lock().language.clone();
        thread::spawn(move || {
            if audio.is_empty() { let _ = app_final.emit("meeting-result", "(no audio captured)"); return; }
            let ctx = match get_context(&ctx_cell, Duration::from_secs(120)) { Some(c) => c, None => return };
            let text = run_whisper(&ctx, &audio, &language);
            let trimmed = text.trim().to_string();
            if !trimmed.is_empty() { let _ = app_final.emit("meeting-result", trimmed); }
        });
    }
    Ok(new_state)
}

#[tauri::command]
fn get_meeting_status(state: tauri::State<'_, AppState>) -> bool {
    state.meeting_capture.lock().is_capturing()
}

#[tauri::command]
fn type_text(text: String) -> Result<(), String> { type_text_sync(&text) }

fn type_text_sync(text: &str) -> Result<(), String> {
    let mut enigo = Enigo::new(&Settings::default()).map_err(|e| e.to_string())?;
    enigo.text(text).map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
fn whisper_ready(state: tauri::State<'_, AppState>) -> bool {
    state.context.lock().is_some()
}

// ── Entry point ───────────────────────────────────────────────────────────────

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    // Timestamped log to /tmp/wisp.log
    {
        use std::io::Write;
        let (read_fd, write_fd) = {
            let mut fds = [0i32; 2];
            unsafe { libc::pipe(fds.as_mut_ptr()); }
            (fds[0], fds[1])
        };
        unsafe { libc::dup2(write_fd, 2); libc::close(write_fd); }
        thread::spawn(move || {
            use std::io::{BufRead, BufReader};
            let file = std::fs::File::create("/tmp/wisp.log").unwrap();
            let mut out = std::io::BufWriter::new(file);
            let reader = BufReader::new(unsafe {
                use std::os::unix::io::FromRawFd;
                std::fs::File::from_raw_fd(read_fd)
            });
            for line in reader.lines() {
                if let Ok(line) = line {
                    let now = chrono::Local::now().format("%H:%M:%S%.3f");
                    let _ = writeln!(out, "[{}] {}", now, line);
                    let _ = out.flush();
                }
            }
        });
    }

    let dir = support_dir();
    std::fs::create_dir_all(&dir).ok();

    let settings = load_settings();
    let initial_shortcut = settings.shortcut.clone();
    eprintln!("Settings loaded: shortcut={}, language={}", settings.shortcut, settings.language);

    let ctx_cell: Arc<Mutex<Option<Arc<WhisperContext>>>> = Arc::new(Mutex::new(None));
    let ctx_cell_bg    = ctx_cell.clone();
    let ctx_cell_watch = ctx_cell.clone();

    // Loader thread: waits for both model files, then loads + warms up
    {
        let model_p   = model_path();
        let encoder_p = encoder_path();
        thread::spawn(move || {
            loop {
                if model_p.exists() && encoder_p.exists() { break; }
                thread::sleep(Duration::from_millis(500));
            }
            let path_str = model_p.to_str().unwrap().to_string();
            eprintln!("Loading whisper model from: {}", path_str);
            eprintln!("Core ML encoder at: {:?}", encoder_p);
            let ctx_params = WhisperContextParameters::default();
            match WhisperContext::new_with_params(&path_str, ctx_params) {
                Ok(ctx) => {
                    eprintln!("Whisper loaded, warming up...");
                    let silence = vec![0.0f32; 16000];
                    let _ = run_whisper(&ctx, &silence, "en");
                    eprintln!("Whisper model ready.");
                    *ctx_cell_bg.lock() = Some(Arc::new(ctx));
                }
                Err(e) => eprintln!("Failed to load whisper model: {:?}", e),
            }
        });
    }

    let sc = initial_shortcut
        .parse::<tauri_plugin_global_shortcut::Shortcut>()
        .expect("Invalid shortcut in settings");

    tauri::Builder::default()
        .plugin(tauri_plugin_autostart::init(MacosLauncher::LaunchAgent, None))
        .manage(AppState {
            context: ctx_cell,
            is_recording: Arc::new(AtomicBool::new(false)),
            audio_buffer: Arc::new(Mutex::new(Vec::new())),
            stream: Arc::new(Mutex::new(None)),
            meeting_capture: Arc::new(Mutex::new(MeetingAudioCapture::new())),
            session_id: Arc::new(AtomicU64::new(0)),
            settings: Arc::new(Mutex::new(settings)),
        })
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_shortcut(sc).unwrap()
                .with_handler(|app, _shortcut, event| {
                    eprintln!("Shortcut event: {:?} - {:?}", _shortcut, event.state());
                    match event.state() {
                        ShortcutState::Pressed => {
                            let handle = app.clone();
                            match start_recording(handle) {
                                true => {
                                    if let Some(w) = app.get_webview_window("indicator") { let _ = w.show(); }
                                    let _ = app.emit("recording-started", ());
                                }
                                false => eprintln!("Failed to start recording"),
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
        .setup(|app| {
            let onboarding_done  = support_dir().join(".onboarding_complete").exists();
            let permissions_done = support_dir().join(".permissions_complete").exists();
            let all_models_ready = model_path().exists() && encoder_path().exists();

            // Show onboarding if: not finished, or models missing, or permissions not confirmed
            if !onboarding_done || !all_models_ready || !permissions_done {
                if let Some(w) = app.get_webview_window("onboarding") {
                    let _ = w.show();
                    let _ = w.set_focus();
                }
            }

            let _ = app.emit("model-loading", ());
            let app_handle = app.handle().clone();
            thread::spawn(move || {
                loop {
                    thread::sleep(Duration::from_millis(500));
                    if ctx_cell_watch.lock().is_some() {
                        let _ = app_handle.emit("model-ready", ());
                        break;
                    }
                }
            });

            let meeting_item  = MenuItem::with_id(app, "meeting",  "Meeting Mode", true, None::<&str>)?;
            let settings_item = MenuItem::with_id(app, "settings", "Settings",     true, None::<&str>)?;
            let quit_item     = MenuItem::with_id(app, "quit",     "Quit",         true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&meeting_item, &settings_item, &quit_item])?;

            let icon = app.default_window_icon().cloned().unwrap();
            let _tray = TrayIconBuilder::new()
                .icon(icon)
                .menu(&menu)
                .tooltip("Wisp")
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "meeting"   => { if let Some(w) = app.get_webview_window("meeting")   { let _ = w.show(); let _ = w.set_focus(); } }
                    "settings"  => { if let Some(w) = app.get_webview_window("settings")  { let _ = w.show(); let _ = w.set_focus(); } }
                    "quit" => app.exit(0),
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. } = event {
                        let app = tray.app_handle();
                        if let Some(w) = app.get_webview_window("indicator") {
                            if w.is_visible().unwrap_or(false) { let _ = w.hide(); } else { let _ = w.show(); }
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
            start_recording, stop_recording,
            toggle_meeting_capture, get_meeting_status,
            type_text, whisper_ready,
            open_system_pref, check_permissions,
            complete_onboarding, complete_permissions, get_onboarding_step, close_onboarding,
            model_downloaded, request_microphone, frontend_ready,
            get_settings, validate_shortcut, save_settings,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
