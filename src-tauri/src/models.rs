//! Model files: locations, first-run downloads and the onboarding commands
//! that drive them.

use crate::{download, summarizer, AppState};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use tauri::{Emitter, Manager};

pub(crate) const MODEL_URL: &str =
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin";

pub(crate) const MODEL_FILENAME: &str = "ggml-large-v3-turbo.bin";

pub(crate) const ENCODER_URL: &str =
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-encoder.mlmodelc.zip";

pub(crate) const ENCODER_DIRNAME: &str = "ggml-large-v3-turbo-encoder.mlmodelc";

pub(crate) fn support_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("Wisp")
}

pub(crate) fn model_path() -> PathBuf {
    support_dir().join(MODEL_FILENAME)
}

pub(crate) fn encoder_path() -> PathBuf {
    support_dir().join(ENCODER_DIRNAME)
}

pub(crate) fn llm_model_path() -> PathBuf {
    support_dir().join(summarizer::SUMMARY_MODEL_FILENAME)
}

pub(crate) fn encoder_zip_path() -> PathBuf {
    support_dir().join(format!("{ENCODER_DIRNAME}.zip"))
}

pub(crate) fn onboarding_marker() -> PathBuf {
    support_dir().join(".onboarding_complete")
}

/// Whisper weights and the Core ML encoder are both installed.
pub(crate) fn whisper_files_ready() -> bool {
    model_path().exists() && encoder_path().exists()
}

/// Every model (Whisper + summary LLM) is installed.
pub(crate) fn all_models_ready() -> bool {
    whisper_files_ready() && llm_model_path().exists()
}

/// Extract the Core ML encoder into a staging directory, then move it into
/// place atomically so the model loader never sees a half-extracted bundle.
pub(crate) fn unzip_encoder(zip_path: &Path, dest: &Path) -> Result<(), String> {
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
pub(crate) fn spawn_model_download(app: tauri::AppHandle) {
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
pub(crate) fn download_model(app: tauri::AppHandle) {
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

#[tauri::command]
pub(crate) fn retry_download(app_handle: tauri::AppHandle) {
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
pub(crate) fn close_onboarding(app_handle: tauri::AppHandle) -> Result<(), String> {
    if let Some(w) = app_handle.get_webview_window("onboarding") {
        w.hide().map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[tauri::command]
pub(crate) fn complete_onboarding(_app_handle: tauri::AppHandle) -> Result<(), String> {
    std::fs::create_dir_all(support_dir()).ok();
    std::fs::write(onboarding_marker(), "1").map_err(|e| e.to_string())
}

#[tauri::command]
pub(crate) fn get_onboarding_step() -> String {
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
pub(crate) fn model_downloaded() -> bool {
    all_models_ready()
}

#[tauri::command]
pub(crate) fn frontend_ready(app_handle: tauri::AppHandle) {
    if !whisper_files_ready() {
        spawn_model_download(app_handle.clone());
    }
    summarizer::spawn_summary_download(app_handle);
}

#[tauri::command]
pub(crate) fn get_ai_model_status() -> serde_json::Value {
    serde_json::json!({
        "whisper_ready": whisper_files_ready(),
        "summary_ready": llm_model_path().exists(),
    })
}

#[tauri::command]
pub(crate) fn start_summary_model_download(app_handle: tauri::AppHandle) {
    summarizer::spawn_summary_download(app_handle);
}

#[tauri::command]
pub(crate) fn whisper_ready(state: tauri::State<'_, AppState>) -> bool {
    state.context.lock().is_some()
}
