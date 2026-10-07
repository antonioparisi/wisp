//! Wisp — Local-first voice dictation and meeting transcription for macOS.
//!
//! This module owns the shared [`AppState`], startup and the tray; features
//! live in their own modules:
//! - `dictation` — push-to-talk capture, transcription and typing
//! - `meeting` / `meeting_capture` — meeting transcription and summaries
//! - `whisper` / `audio` — inference and audio helpers
//! - `models` / `download` — model files and first-run downloads
//! - `settings`, `platform`, `db`, `summarizer`, `analytics`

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
mod dictation;
mod download;
mod meeting;
mod meeting_capture;
mod models;
mod platform;
mod settings;
mod summarizer;
mod whisper;

use db::MeetingDb;
use dictation::{start_recording, stop_recording, SendStream};
use meeting_capture::MeetingAudioCapture;
use models::{
    all_models_ready, model_path, onboarding_marker, spawn_model_download, support_dir,
    whisper_files_ready,
};
use parking_lot::Mutex;
use platform::{disable_app_nap, exit_without_native_destructors, redirect_stderr_to_log};
use settings::{load_settings, parse_shortcut, WispSettings};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use tauri::{
    menu::{Menu, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    Emitter, Manager,
};
use tauri_plugin_autostart::MacosLauncher;
use tauri_plugin_global_shortcut::ShortcutState;
use tauri_plugin_notification::NotificationExt;
use whisper::{warm_up, SharedState};
use whisper_rs::{WhisperContext, WhisperContextParameters};

/// State shared by all commands and background threads.
pub(crate) struct AppState {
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

pub(crate) fn notify(app: &tauri::AppHandle, body: &str) {
    let _ = app.notification().builder().title("Wisp").body(body).show();
}

pub(crate) fn show_window(app: &tauri::AppHandle, label: &str) {
    if let Some(w) = app.get_webview_window(label) {
        let _ = w.show();
        let _ = w.set_focus();
    }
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
    analytics::set_enabled(settings.analytics);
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
                        // The Metal device exists from here on. Arm the exit
                        // workaround now, not after `create_state`: on a new Mac
                        // the first Core ML compile inside it can take minutes,
                        // and quitting meanwhile used to crash in ggml's
                        // destructor.
                        exit_without_native_destructors();
                        let ws = ctx.create_state().map_err(|e| format!("{e:?}"))?;
                        Ok((ctx, ws))
                    });
                match loaded {
                    Ok((ctx, mut ws)) => {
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
            models::whisper_ready,
            meeting::toggle_meeting_capture,
            meeting::get_meeting_status,
            meeting::list_meetings,
            meeting::delete_meeting,
            meeting::get_meeting_segments,
            meeting::update_meeting_title,
            meeting::update_meeting_summary,
            meeting::generate_summary,
            models::complete_onboarding,
            models::get_onboarding_step,
            models::close_onboarding,
            models::retry_download,
            models::model_downloaded,
            models::frontend_ready,
            models::get_ai_model_status,
            models::start_summary_model_download,
            platform::check_permissions,
            platform::open_permission_settings,
            platform::request_microphone,
            settings::get_settings,
            settings::validate_shortcut,
            settings::save_settings,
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
