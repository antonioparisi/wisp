# Wisp

Local-first voice dictation and meeting transcription for macOS. Your voice never leaves your device.

![macOS](https://img.shields.io/badge/macOS-13%2B-black) ![Windows](https://img.shields.io/badge/Windows-coming%20soon-lightgrey) ![Linux](https://img.shields.io/badge/Linux-coming%20soon-lightgrey) ![Tauri](https://img.shields.io/badge/Tauri-2-blue) ![Whisper](https://img.shields.io/badge/Whisper-large--v3--turbo-green)

---

## What it does

**Dictation** — Hold a global shortcut (default <kbd>⇧ Shift</kbd> + <kbd>⌥ Option</kbd> + <kbd>D</kbd>), speak, release. Wisp transcribes and types the text into whatever app is focused.

**Meeting transcription** — Capture system audio in real time and get a running transcript of any meeting, call, or video.

**Meeting summaries** — Generate a summary and action items for any recorded meeting.

Transcription runs entirely on-device using [Whisper](https://github.com/openai/whisper) large-v3-turbo via [whisper.cpp](https://github.com/ggml-org/whisper.cpp) with Core ML and Metal acceleration, and summaries use a local [Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) model via llama.cpp. No API keys, no accounts: audio, transcripts and summaries never leave your Mac.

---

## Requirements

- macOS 13 or later on Apple Silicon (M1 or newer)
- ~3.5 GB disk space for the AI models (downloaded on first launch)

---

## Installation

1. Download the latest `.dmg` from the [Releases](../../releases) page, open it and drag **Wisp** to **Applications**.
2. Open Wisp. Because it isn't notarized by Apple yet, macOS blocks the first launch — click **Done**, then go to **System Settings → Privacy & Security**, scroll down and click **Open Anyway** next to the Wisp message, and confirm. You only need to do this once.
3. On first launch Wisp downloads its models (~3.5 GB) and walks you through granting the required permissions.

---

## Permissions

| Permission | Why |
|---|---|
| Microphone | Dictation recording |
| Accessibility | Typing transcribed text into other apps |
| Screen Recording | Capturing system audio for meeting transcription |

---

## Privacy

- Audio, transcripts and summaries are processed and stored locally (`~/Library/Application Support/Wisp`).
- The only other network traffic is the one-time model download from [Hugging Face](https://huggingface.co) and the optional usage events below.
- Release builds send **anonymous usage events** such as "dictation completed" or "app launched" to [PostHog](https://posthog.com)'s EU servers, with a random install ID, to understand how the app is used. Events never include audio, transcript text or anything typed. Turn this off any time in **Settings → Share anonymous usage**.
- Logs are kept in `~/Library/Logs/Wisp` and contain no transcript text.

---

## Building from source

### Prerequisites

- [Rust](https://rustup.rs)
- [Node.js](https://nodejs.org) 18+
- Xcode Command Line Tools

### Run in development

```bash
git clone https://github.com/antonioparisi/wisp
cd wisp
npm install
npm run tauri:dev
```

The first build will take a while — whisper.cpp and llama.cpp compile from source.

Development builds are ad-hoc signed, so macOS may ask for Accessibility and Microphone permission again after a rebuild. If a permission looks granted but doesn't work, remove Wisp from the list in **System Settings → Privacy & Security** and grant it again.

### Build the app

```bash
npm run tauri:build
```

The `.dmg` ends up in `src-tauri/target/release/bundle/dmg/`. To keep permissions across builds, create a free self-signed certificate once; see [RELEASING.md](RELEASING.md#signing-without-a-developer-id-self-signed), which also covers releasing and notarization.

Builds from source send **no analytics**: the PostHog key is only compiled in when `VITE_POSTHOG_KEY` is set (see `.env.example`).

---

## Stack

- [Tauri 2](https://tauri.app) — app shell
- [whisper-rs](https://github.com/tazz4843/whisper-rs) — Rust bindings for whisper.cpp
- [llama-cpp-2](https://github.com/utilityai/llama-cpp-rs) — Rust bindings for llama.cpp (meeting summaries)
- [cpal](https://github.com/RustAudio/cpal) — cross-platform audio capture
- [enigo](https://github.com/enigo-rs/enigo) — programmatic keyboard input
- [ScreenCaptureKit](https://developer.apple.com/documentation/screencapturekit) — system audio capture

---

## Contributing

Issues and pull requests are welcome. For anything bigger than a small fix, please open an issue first so we can agree on the approach. Before opening a PR, run:

```bash
npm run lint && npm run format:check
cd src-tauri && cargo fmt --check && cargo clippy --all-targets
```

---

## License

[MIT](LICENSE) © Antonio Parisi

The models Wisp downloads at first launch have their own licenses: Whisper is MIT, and Llama 3.2 is under the [Llama 3.2 Community License](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct/blob/main/LICENSE.txt).
