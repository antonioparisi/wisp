//! User settings persisted as JSON in the app support directory.

use crate::models::support_dir;
use crate::AppState;
use tauri_plugin_global_shortcut::GlobalShortcutExt;

pub(crate) const SETTINGS_VERSION: u32 = 1;

#[derive(serde::Serialize, serde::Deserialize, Clone)]
#[serde(default)]
pub(crate) struct WispSettings {
    pub(crate) version: u32,
    pub(crate) shortcut: String,
    pub(crate) language: String,
    pub(crate) launch_at_login: bool,
    /// Anonymous usage analytics (event names only — never audio or text).
    pub(crate) analytics: bool,
}

impl Default for WispSettings {
    fn default() -> Self {
        Self {
            version: SETTINGS_VERSION,
            shortcut: "Shift+Alt+D".to_string(),
            language: "en".to_string(),
            launch_at_login: false,
            analytics: true,
        }
    }
}

pub(crate) fn settings_path() -> std::path::PathBuf {
    support_dir().join("settings.json")
}

/// Load settings; missing fields (including `version` in pre-versioned
/// files) take their defaults, and older files are rewritten.
pub(crate) fn load_settings() -> WispSettings {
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

pub(crate) fn write_settings(s: &WispSettings) -> Result<(), String> {
    let path = settings_path();
    std::fs::create_dir_all(support_dir()).ok();
    let json = serde_json::to_string_pretty(s).map_err(|e| e.to_string())?;
    std::fs::write(&path, json).map_err(|e| e.to_string())
}

pub(crate) fn parse_shortcut(s: &str) -> Result<tauri_plugin_global_shortcut::Shortcut, String> {
    s.parse()
        .map_err(|e| format!("Invalid shortcut '{s}': {e}"))
}

#[tauri::command]
pub(crate) fn get_settings(state: tauri::State<'_, AppState>) -> WispSettings {
    state.settings.lock().clone()
}

#[tauri::command]
pub(crate) fn validate_shortcut(
    shortcut: String,
    app_handle: tauri::AppHandle,
) -> serde_json::Value {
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
pub(crate) fn save_settings(
    shortcut: String,
    language: String,
    launch_at_login: bool,
    analytics: bool,
    state: tauri::State<'_, AppState>,
    app_handle: tauri::AppHandle,
) -> Result<(), String> {
    let new_settings = WispSettings {
        version: SETTINGS_VERSION,
        shortcut: shortcut.clone(),
        language: language.clone(),
        launch_at_login,
        analytics,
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
    crate::analytics::set_enabled(analytics);
    *state.settings.lock() = new_settings;
    Ok(())
}
