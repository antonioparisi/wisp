//! Privacy-first analytics via `PostHog`.
//!
//! Fires events from the Rust backend so we capture the core audio
//! lifecycle even when no webview is visible. Events never contain
//! transcript text or audio.
//!
//! The API key below is a **public write-only key** — it can only send
//! events, never read data. This is the standard pattern for client-side
//! analytics (`PostHog`, Mixpanel, Amplitude, etc.).

use serde_json::json;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

const POSTHOG_KEY: &str = "phc_vVFgNCZC6nxfwGJcCVKr5Bw5cuqzd9BdnjkVsKCdgxLJ";
const POSTHOG_HOST: &str = "https://eu.i.posthog.com";

static ENABLED: AtomicBool = AtomicBool::new(true);

/// Turn analytics on or off (the user's "Share anonymous usage" setting).
pub(crate) fn set_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}

/// Fire an analytics event asynchronously (fire-and-forget).
/// Never blocks the caller; failures are silently ignored. No-op when the
/// user has opted out.
pub(crate) fn track(event: &str, properties: Option<serde_json::Value>) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let payload = json!({
        "api_key": POSTHOG_KEY,
        "event": event,
        "distinct_id": distinct_id(),
        "properties": properties.unwrap_or_else(|| json!({})),
    });

    std::thread::spawn(move || {
        static CLIENT: OnceLock<Option<reqwest::blocking::Client>> = OnceLock::new();
        let client = CLIENT.get_or_init(|| {
            reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(5))
                .build()
                .ok()
        });
        if let Some(client) = client {
            let _ = client
                .post(format!("{POSTHOG_HOST}/capture"))
                .header("Content-Type", "application/json")
                .body(payload.to_string())
                .send();
        }
    });
}

/// A random, anonymous install ID persisted in the app support directory.
/// Unlike a hostname hash it reveals nothing about the machine and stays
/// stable across Rust toolchain upgrades.
fn distinct_id() -> &'static str {
    static ID: OnceLock<String> = OnceLock::new();
    ID.get_or_init(|| {
        let path = crate::models::support_dir().join(".analytics_id");
        if let Ok(id) = std::fs::read_to_string(&path) {
            let id = id.trim();
            if !id.is_empty() {
                return id.to_string();
            }
        }
        let id = format!("wisp-{:016x}{:016x}", random_u64(), random_u64());
        let _ = std::fs::write(&path, &id);
        id
    })
}

/// 64 random bits from the OS-seeded `RandomState` (no extra dependency).
fn random_u64() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos()),
    );
    h.finish()
}
