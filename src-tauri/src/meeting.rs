//! Meeting mode: chunked transcription of system audio + mic, persistence,
//! and the meeting / summary commands.

use crate::db::{self, MeetingDb};
use crate::models::{llm_model_path, support_dir};
use crate::platform::{exit_without_native_destructors, screen_recording_granted};
use crate::whisper::{transcribe, whisper_params};
use crate::{audio, notify, summarizer, AppState};
use chrono::Utc;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use tauri::{Emitter, Manager};
use whisper_rs::WhisperState;

/// How often the meeting loop transcribes buffered audio.
pub(crate) const MEETING_CHUNK_INTERVAL: Duration = Duration::from_secs(8);

/// Set while a stopped meeting flushes its last chunk, so a new meeting
/// can't start on the same capture buffers.
pub(crate) static MEETING_FINALIZING: AtomicBool = AtomicBool::new(false);

/// Owns the meeting's whisper state; transcribes chunks, persists them and
/// streams them to the UI.
pub(crate) struct MeetingTranscriber {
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
pub(crate) fn guess_speaker(system: &[f32], mic: &[f32]) -> &'static str {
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
pub(crate) async fn toggle_meeting_capture(app_handle: tauri::AppHandle) -> Result<bool, String> {
    tauri::async_runtime::spawn_blocking(move || toggle_meeting_blocking(app_handle))
        .await
        .map_err(|e| e.to_string())?
}

pub(crate) fn toggle_meeting_blocking(app_handle: tauri::AppHandle) -> Result<bool, String> {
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
pub(crate) fn get_meeting_status(state: tauri::State<'_, AppState>) -> bool {
    state.meeting_capture.lock().is_capturing()
}

#[tauri::command]
pub(crate) fn list_meetings(state: tauri::State<'_, AppState>) -> Result<Vec<db::Meeting>, String> {
    state.db.lock().list_meetings().map_err(|e| e.to_string())
}

#[tauri::command]
pub(crate) fn delete_meeting(state: tauri::State<'_, AppState>, id: i64) -> Result<(), String> {
    state
        .db
        .lock()
        .delete_meeting(id)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub(crate) fn get_meeting_segments(
    state: tauri::State<'_, AppState>,
    id: i64,
) -> Result<Vec<(String, String)>, String> {
    state.db.lock().get_segments(id).map_err(|e| e.to_string())
}

#[tauri::command]
pub(crate) fn update_meeting_title(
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
pub(crate) fn update_meeting_summary(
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
pub(crate) async fn generate_summary(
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
