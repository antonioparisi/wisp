//! macOS integration: permissions, typing, clipboard, App Nap, process exit
//! and logging.

use crate::models::support_dir;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use enigo::{Enigo, Keyboard, Settings};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

#[allow(unsafe_code)]
#[link(name = "ApplicationServices", kind = "framework")]
extern "C" {
    fn AXIsProcessTrustedWithOptions(options: *const std::ffi::c_void) -> bool;
}

#[allow(unsafe_code)]
pub(crate) fn accessibility_trusted() -> bool {
    unsafe { AXIsProcessTrustedWithOptions(std::ptr::null()) }
}

/// Show the system "allow Accessibility" prompt, which also adds Wisp to
/// the list in System Settings. macOS shows it at most once per app identity.
#[cfg(target_os = "macos")]
#[allow(unsafe_code, unexpected_cfgs)] // objc 0.2's `sel_impl!` checks `cfg(feature = "cargo-clippy")`
pub(crate) fn prompt_for_accessibility() {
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
pub(crate) fn copy_to_clipboard(text: &str) -> Result<(), String> {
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
pub(crate) fn disable_app_nap() {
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

#[allow(unsafe_code)]
pub(crate) fn screen_recording_granted() -> bool {
    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGPreflightScreenCaptureAccess() -> bool;
    }
    unsafe { CGPreflightScreenCaptureAccess() }
}

/// Send stderr to `~/Library/Logs/Wisp/wisp.log` with timestamps. The log
/// lives in the user's own Library (not world-readable /tmp) and never
/// contains transcript text.
#[allow(unsafe_code)]
pub(crate) fn redirect_stderr_to_log() {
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

pub(crate) fn type_text_sync(text: &str) -> Result<(), String> {
    let mut enigo = Enigo::new(&Settings::default()).map_err(|e| e.to_string())?;
    enigo.text(text).map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
pub(crate) fn check_permissions() -> serde_json::Value {
    let accessibility = accessibility_trusted();
    let screen_recording = screen_recording_granted();
    serde_json::json!({ "accessibility": accessibility, "screen_recording": screen_recording })
}

#[tauri::command]
pub(crate) fn open_permission_settings(permission: String) -> Result<(), String> {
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
pub(crate) fn request_microphone() -> bool {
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
