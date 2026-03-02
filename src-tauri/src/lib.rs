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

// ── Download ──────────────────────────────────────────────────────────────────

/// Download the model with progress events. Emits:
///   "download-progress" → { downloaded: u64, total: u64, percent: f32 }
///   "download-complete" → ()
///   "download-error"    → String
fn download_model(app: tauri::AppHandle) {
    let dest = model_path();
    if dest.exists() {
        eprintln!("Model already exists, skipping download.");
        let _ = app.emit("download-complete", ());
        return;
    }

    eprintln!("Downloading model from {}", MODEL_URL);
    let _ = app.emit("download-started", ());

    let client = match reqwest::blocking::Client::builder()
        .timeout(None)
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            let _ = app.emit("download-error", format!("Failed to build client: {}", e));
            return;
        }
    };

    let resp = match client.get(MODEL_URL).send() {
        Ok(r) => r,
        Err(e) => {
            let _ = app.emit("download-error", format!("Request failed: {}", e));
            return;
        }
    };

    if !resp.status().is_success() {
        let _ = app.emit("download-error", format!("HTTP {}", resp.status()));
        return;
    }

    let total = resp.content_length().unwrap_or(0);
    eprintln!("Model size: {} bytes ({:.1} GB)", total, total as f64 / 1e9);

    // Write to a .part file, rename on completion
    let part_path = dest.with_extension("bin.part");
    let mut file = match std::fs::File::create(&part_path) {
        Ok(f) => f,
        Err(e) => {
            let _ = app.emit("download-error", format!("Cannot create file: {}", e));
            return;
        }
    };

    use std::io::{Read, Write};
    let mut stream = resp;
    let mut downloaded: u64 = 0;
    let mut buf = vec![0u8; 256 * 1024]; // 256KB chunks
    let mut last_emit = std::time::Instant::now();

    loop {
        let n = match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) => {
                let _ = app.emit("download-error", format!("Read error: {}", e));
                let _ = std::fs::remove_file(&part_path);
                return;
            }
        };
        if let Err(e) = file.write_all(&buf[..n]) {
            let _ = app.emit("download-error", format!("Write error: {}", e));
            let _ = std::fs::remove_file(&part_path);
            return;
        }
        downloaded += n as u64;

        // Throttle events to ~10/sec
        if last_emit.elapsed() >= Duration::from_millis(100) {
            let percent = if total > 0 {
                (downloaded as f64 / total as f64 * 100.0) as f32
            } else { 0.0 };
            let _ = app.emit("download-progress", serde_json::json!({
                "downloaded": downloaded,
                "total": total,
                "percent": percent,
            }));
            last_emit = std::time::Instant::now();
        }
    }

    // Rename .part → .bin
    if let Err(e) = std::fs::rename(&part_path, &dest) {
        let _ = app.emit("download-error", format!("Failed to finalize: {}", e));
        return;
    }

    eprintln!("Model download complete: {:?}", dest);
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
    // Use AXIsProcessTrustedWithOptions with prompt=false so we never trigger the system popup.
    // The popup is only shown when the user explicitly clicks "Open Settings" in onboarding.
    let accessibility = unsafe {
        #[link(name = "ApplicationServices", kind = "framework")]
        extern "C" {
            fn AXIsProcessTrustedWithOptions(options: *const std::ffi::c_void) -> bool;
        }
        AXIsProcessTrustedWithOptions(std::ptr::null())
    };
    serde_json::json!({
        "accessibility": accessibility,
    })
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
    // Opening a default input stream triggers the macOS microphone permission prompt.
    // Returns true if access was granted.
    let host = cpal::default_host();
    match host.default_input_device() {
        None => false,
        Some(device) => {
            match device.default_input_config() {
                Err(_) => false,
                Ok(config) => {
                    let granted = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                    let granted_clone = granted.clone();
                    let result = device.build_input_stream(
                        &config.into(),
                        move |_data: &[f32], _: &_| {
                            granted_clone.store(true, std::sync::atomic::Ordering::SeqCst);
                        },
                        |_err| {},
                        None,
                    );
                    match result {
                        Ok(stream) => {
                            // Play briefly to confirm access
                            use cpal::traits::StreamTrait;
                            let _ = stream.play();
                            std::thread::sleep(std::time::Duration::from_millis(200));
                            drop(stream);
                            true
                        }
                        Err(_) => false,
                    }
                }
            }
        }
    }
}

#[tauri::command]
fn complete_onboarding(_app_handle: tauri::AppHandle) -> Result<(), String> {
    let dir = support_dir();
    std::fs::create_dir_all(&dir).ok();
    std::fs::write(dir.join(".onboarding_complete"), "1").map_err(|e| e.to_string())
}

#[tauri::command]
fn model_downloaded() -> bool {
    model_path().exists()
}

#[tauri::command]
fn frontend_ready(app_handle: tauri::AppHandle) {
    // Called by onboarding.html once its event listeners are registered.
    // Only then do we start the download, guaranteeing no events are missed.
    if !model_path().exists() {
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
    let new_settings = WispSettings {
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
                .map_err(|e| format!("Failed to register shortcut: {}", e))?;
            eprintln!("Shortcut changed: {} → {}", old, shortcut);
        }
    }
    {
        use tauri_plugin_autostart::ManagerExt;
        let autostart = app_handle.autolaunch();
        if launch_at_login { let _ = autostart.enable(); }
        else               { let _ = autostart.disable(); }
    }
    write_settings(&new_settings)?;
    *state.settings.lock() = new_settings;
    eprintln!("Settings saved: shortcut={}, language={}, launch_at_login={}", shortcut, language, launch_at_login);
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

    thread::spawn(move || {
        loop {
            thread::sleep(Duration::from_millis(1500));
            if !is_rec.load(Ordering::SeqCst) { break; }
            let raw = audio_snap.lock().clone();
            if raw.len() < 1600 { continue; }
            let resampled = resample_to_16k(&raw, input_rate);
            let text = run_whisper(&ctx, &resampled, &lang_interim);
            let trimmed = text.trim().to_string();
            if !trimmed.is_empty() {
                let payload = serde_json::json!({ "text": trimmed, "session": session });
                let _ = app_rt.emit("transcription-interim", payload);
            }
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
            let chunk_interval = Duration::from_millis(3000);
            let max_samples = 16000 * 28;
            let overlap_samples = 16000 * 2;
            let mut overlap: Vec<f32> = Vec::new();
            loop {
                thread::sleep(chunk_interval);
                if !is_capturing.load(Ordering::SeqCst) { break; }
                let new_audio: Vec<f32> = { let mut b = audio_buf.lock(); std::mem::take(&mut *b) };
                if new_audio.len() < 8000 { continue; }
                if !has_voice_activity(&new_audio) {
                    eprintln!("[transcription] Skipping silent chunk");
                    overlap.clear(); continue;
                }
                let mut audio = overlap.clone();
                audio.extend_from_slice(&new_audio);
                if audio.len() > max_samples { audio = audio[audio.len() - max_samples..].to_vec(); }
                eprintln!("[transcription] Processing {}s ({}s overlap + {}s new)",
                    audio.len() / 16000, overlap.len() / 16000, new_audio.len() / 16000);
                match run_whisper_meeting(&ctx, &audio, &language) {
                    Some(text) => { eprintln!("[transcription] Result: '{}'", text); let _ = app_rt.emit("meeting-transcription", text); }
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
    // Timestamped log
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

    // Ensure support dir exists
    let dir = support_dir();
    std::fs::create_dir_all(&dir).ok();

    // Load settings
    let settings = load_settings();
    let initial_shortcut = settings.shortcut.clone();
    eprintln!("Settings loaded: shortcut={}, language={}", settings.shortcut, settings.language);

    let ctx_cell: Arc<Mutex<Option<Arc<WhisperContext>>>> = Arc::new(Mutex::new(None));
    let ctx_cell_bg    = ctx_cell.clone();
    let ctx_cell_watch = ctx_cell.clone();

    // Background: download if needed, then load + warmup
    let model_path_bg = model_path();
    {
        let ctx_cell_bg = ctx_cell_bg.clone();
        // Spawn loader thread — it will wait for download-complete event via polling
        thread::spawn(move || {
            // Wait until model file exists (download may still be in progress)
            loop {
                if model_path_bg.exists() { break; }
                thread::sleep(Duration::from_millis(500));
            }

            let path_str = model_path_bg.to_str().unwrap().to_string();
            eprintln!("Loading whisper model: {}", path_str);
            let ctx_params = WhisperContextParameters::default();
            match WhisperContext::new_with_params(&path_str, ctx_params) {
                Ok(ctx) => {
                    eprintln!("Whisper weights loaded, warming up Core ML...");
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
            let onboarding_flag = support_dir().join(".onboarding_complete");

            // Always show onboarding on first run OR if model not yet downloaded
            if !onboarding_flag.exists() || !model_path().exists() {
                if let Some(w) = app.get_webview_window("onboarding") {
                    let _ = w.show();
                    let _ = w.set_focus();
                }
            }

            // Download is triggered by frontend calling `frontend_ready`
            // so events are guaranteed to be registered before download starts

            // Emit model-loading; watch for readiness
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

            let dictation_item = MenuItem::with_id(app, "dictation", "Dictation Mode", true, None::<&str>)?;
            let meeting_item   = MenuItem::with_id(app, "meeting",   "Meeting Mode",   true, None::<&str>)?;
            let settings_item  = MenuItem::with_id(app, "settings",  "Settings",       true, None::<&str>)?;
            let quit_item      = MenuItem::with_id(app, "quit",      "Quit",           true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&dictation_item, &meeting_item, &settings_item, &quit_item])?;

            let icon = app.default_window_icon().cloned().unwrap();
            let _tray = TrayIconBuilder::new()
                .icon(icon)
                .menu(&menu)
                .tooltip("Wisp")
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "dictation" => { if let Some(w) = app.get_webview_window("indicator") { let _ = w.show(); } }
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
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            start_recording, stop_recording,
            toggle_meeting_capture, get_meeting_status,
            type_text, whisper_ready,
            open_system_pref, check_permissions,
            complete_onboarding, close_onboarding, model_downloaded, request_microphone, frontend_ready,
            get_settings, validate_shortcut, save_settings,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
