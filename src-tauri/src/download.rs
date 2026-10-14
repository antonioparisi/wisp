//! Streaming model downloads with progress events.

use std::io::{Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};
use tauri::Emitter;

/// Download `url` to `dest`, emitting `progress_event` with
/// `{ downloaded, total, percent, label }` at most every 100 ms.
///
/// Data is written to a `.part` file and renamed on success, so `dest` only
/// ever exists once it is complete.
pub(crate) fn download_file(
    app: &tauri::AppHandle,
    url: &str,
    dest: &Path,
    label: &str,
    progress_event: &str,
) -> Result<(), String> {
    let mut resp = reqwest::blocking::Client::builder()
        .timeout(None)
        .build()
        .and_then(|c| c.get(url).send())
        .map_err(|e| format!("Request failed for {label}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("HTTP {} for {label}", resp.status()));
    }

    let total = resp.content_length().unwrap_or(0);
    eprintln!("Downloading {label}: {:.2} MB", total as f64 / 1e6);

    let part_path = dest.with_extension("part");
    let result =
        stream_to_file(app, &mut resp, &part_path, total, label, progress_event).and_then(|()| {
            std::fs::rename(&part_path, dest)
                .map_err(|e| format!("Failed to finalize {label}: {e}"))
        });
    match &result {
        Ok(()) => eprintln!("{label} download complete"),
        Err(_) => {
            let _ = std::fs::remove_file(&part_path);
        }
    }
    result
}

fn stream_to_file(
    app: &tauri::AppHandle,
    resp: &mut reqwest::blocking::Response,
    path: &Path,
    total: u64,
    label: &str,
    progress_event: &str,
) -> Result<(), String> {
    let mut file =
        std::fs::File::create(path).map_err(|e| format!("Cannot create {label}: {e}"))?;
    let mut buf = vec![0u8; 256 * 1024];
    let mut downloaded: u64 = 0;
    let mut last_emit = Instant::now();
    loop {
        let n = resp
            .read(&mut buf)
            .map_err(|e| format!("Read error for {label}: {e}"))?;
        if n == 0 {
            return Ok(());
        }
        file.write_all(&buf[..n])
            .map_err(|e| format!("Write error for {label}: {e}"))?;
        downloaded += n as u64;

        if last_emit.elapsed() >= Duration::from_millis(100) {
            let percent = if total > 0 {
                (downloaded as f64 / total as f64 * 100.0).min(100.0)
            } else {
                0.0
            };
            let _ = app.emit(
                progress_event,
                serde_json::json!({
                    "downloaded": downloaded,
                    "total": total,
                    "percent": percent,
                    "label": label,
                }),
            );
            last_emit = Instant::now();
        }
    }
}

#[cfg(test)]
mod tests {
    /// Real HTTPS request through the app's TLS stack (reqwest + rustls).
    /// `cargo test --lib -- --ignored tls_handshake_works`
    #[test]
    #[ignore = "needs network"]
    fn tls_handshake_works() {
        let resp = reqwest::blocking::Client::new()
            .head("https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin")
            .send()
            .expect("HTTPS request");
        assert!(
            resp.status().is_success() || resp.status().is_redirection(),
            "{}",
            resp.status()
        );
    }
}
