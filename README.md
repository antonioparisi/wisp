# Wisp

Local-first voice dictation and meeting transcription for macOS. Your voice never leaves your device.

![macOS](https://img.shields.io/badge/macOS-13%2B-black) ![Windows](https://img.shields.io/badge/Windows-coming%20soon-lightgrey) ![Linux](https://img.shields.io/badge/Linux-coming%20soon-lightgrey) ![Tauri](https://img.shields.io/badge/Tauri-2-blue) ![Whisper](https://img.shields.io/badge/Whisper-large--v3--turbo-green)

---

## What it does

**Dictation** — Hold a global shortcut, speak, release. Wisp transcribes and types the text into whatever app is focused.

**Meeting transcription** — Capture system audio in real time and get a running transcript of any meeting, call, or video.

Both modes run entirely on-device using [Whisper](https://github.com/openai/whisper) via [whisper.cpp](https://github.com/ggerganov/whisper.cpp) with Core ML acceleration. No API keys, no cloud, no data leaving your Mac.

---

## Requirements

- macOS 13 or later (Apple Silicon recommended)
- ~1.6 GB disk space for the AI model (downloaded on first launch)

---

## Installation

Download the latest release from the [Releases](../../releases) page and open the `.dmg`.

On first launch Wisp will download the transcription model (~1.6 GB) and walk you through granting the required permissions.

---

## Permissions

| Permission | Why |
|---|---|
| Microphone | Dictation recording |
| Accessibility | Typing transcribed text into other apps |
| Screen Recording | Capturing system audio for meeting transcription |

---

## Building from source

### Prerequisites

- [Rust](https://rustup.rs)
- [Node.js](https://nodejs.org) 18+
- Xcode Command Line Tools

### Steps

```bash
git clone https://github.com/antonioparisi/wisp
cd wisp
npm install
npm run tauri:build
```

The first build will take a while — whisper.cpp compiles from source with Core ML support.

---

## Stack

- [Tauri 2](https://tauri.app) — app shell
- [whisper-rs](https://github.com/tazz4843/whisper-rs) — Rust bindings for whisper.cpp
- [cpal](https://github.com/RustAudio/cpal) — cross-platform audio capture
- [enigo](https://github.com/enigo-rs/enigo) — programmatic keyboard input
- [ScreenCaptureKit](https://developer.apple.com/documentation/screencapturekit) — system audio capture

---

## License

MIT
