use parking_lot::Mutex;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

/// Captures system audio + mic simultaneously for meeting transcription.
/// Maintains both a combined buffer (for Whisper) and source-separated
/// buffers (for heuristic speaker diarization: You vs Participant).
pub(crate) struct MeetingAudioCapture {
    is_capturing: Arc<AtomicBool>,
    audio_buffer: Arc<Mutex<Vec<f32>>>,
    system_audio_buffer: Arc<Mutex<Vec<f32>>>,
    mic_audio_buffer: Arc<Mutex<Vec<f32>>>,
}

impl MeetingAudioCapture {
    pub(crate) fn new() -> Self {
        Self {
            is_capturing: Arc::new(AtomicBool::new(false)),
            audio_buffer: Arc::new(Mutex::new(Vec::new())),
            system_audio_buffer: Arc::new(Mutex::new(Vec::new())),
            mic_audio_buffer: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub(crate) fn is_capturing(&self) -> bool {
        self.is_capturing.load(Ordering::SeqCst)
    }

    pub(crate) fn get_is_capturing(&self) -> Arc<AtomicBool> {
        self.is_capturing.clone()
    }

    pub(crate) fn get_audio_buffer(&self) -> Arc<Mutex<Vec<f32>>> {
        self.audio_buffer.clone()
    }

    pub(crate) fn get_system_audio_buffer(&self) -> Arc<Mutex<Vec<f32>>> {
        self.system_audio_buffer.clone()
    }

    pub(crate) fn get_mic_audio_buffer(&self) -> Arc<Mutex<Vec<f32>>> {
        self.mic_audio_buffer.clone()
    }

    pub(crate) fn start_capture(&self) -> Result<(), String> {
        if self.is_capturing.load(Ordering::SeqCst) {
            return Err("Already capturing".to_string());
        }

        self.is_capturing.store(true, Ordering::SeqCst);
        self.audio_buffer.lock().clear();
        self.system_audio_buffer.lock().clear();
        self.mic_audio_buffer.lock().clear();

        let is_capturing = self.is_capturing.clone();
        let audio_buffer = self.audio_buffer.clone();
        let system_audio_buffer = self.system_audio_buffer.clone();
        let mic_audio_buffer = self.mic_audio_buffer.clone();

        std::thread::spawn(move || {
            platform::capture_system_audio(
                is_capturing,
                audio_buffer,
                system_audio_buffer,
                mic_audio_buffer,
            );
        });

        Ok(())
    }

    /// Signal the capture thread to stop. Audio already buffered stays in
    /// `audio_buffer` so the transcription loop can flush the final chunk.
    pub(crate) fn stop_capture(&self) -> Result<(), String> {
        if !self.is_capturing.swap(false, Ordering::SeqCst) {
            return Err("Not capturing".to_string());
        }
        Ok(())
    }
}

impl Default for MeetingAudioCapture {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use super::{Arc, AtomicBool, Mutex, Ordering};
    use crate::audio::{push_mono, resample_to_16k};
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use screencapturekit::prelude::*;

    pub(crate) fn capture_system_audio(
        is_capturing: Arc<AtomicBool>,
        audio_buffer: Arc<Mutex<Vec<f32>>>,
        system_audio_buffer: Arc<Mutex<Vec<f32>>>,
        mic_audio_buffer: Arc<Mutex<Vec<f32>>>,
    ) {
        eprintln!("[meeting] Starting dual-stream capture (system audio + mic)");

        // Stream 1: System audio via ScreenCaptureKit (remote participants)
        let sck = start_sck_capture(
            is_capturing.clone(),
            audio_buffer.clone(),
            system_audio_buffer.clone(),
        );
        match &sck {
            Some(_) => eprintln!("[meeting] ScreenCaptureKit stream active"),
            None => eprintln!("[meeting] ScreenCaptureKit failed — mic only"),
        }

        // Stream 2: Mic via cpal (your voice)
        let mic = start_mic_capture(
            is_capturing.clone(),
            audio_buffer.clone(),
            mic_audio_buffer.clone(),
        );
        match &mic {
            Some(_) => eprintln!("[meeting] Mic stream active"),
            None => eprintln!("[meeting] Mic stream failed"),
        }

        // Keep thread alive — sck and mic stay alive here until loop exits
        let mut last_secs = 0usize;
        while is_capturing.load(Ordering::SeqCst) {
            std::thread::sleep(std::time::Duration::from_millis(500));
            let secs = audio_buffer.lock().len() / 16000;
            if secs != last_secs {
                eprintln!("[meeting] ~{secs}s of audio buffered");
                last_secs = secs;
            }
        }

        eprintln!("[meeting] Stopping — dropping streams");
        drop((sck, mic));
    }

    /// Captures ALL system audio output using a display-based `SCKit` filter.
    fn start_sck_capture(
        is_capturing: Arc<AtomicBool>,
        audio_buffer: Arc<Mutex<Vec<f32>>>,
        system_audio_buffer: Arc<Mutex<Vec<f32>>>,
    ) -> Option<SCStream> {
        let content = SCShareableContent::get()
            .map_err(|e| eprintln!("[meeting] SCShareableContent failed: {e:?}"))
            .ok()?;

        let display = content.displays().into_iter().next().or_else(|| {
            eprintln!("[meeting] No display found");
            None
        })?;

        let filter = SCContentFilter::create()
            .with_display(&display)
            .with_excluding_windows(&[])
            .build();

        // Request 16kHz mono to match whisper natively — no resampling needed
        let config = SCStreamConfiguration::new()
            .with_captures_audio(true)
            .with_excludes_current_process_audio(false)
            .with_sample_rate(16_000)
            .with_channel_count(1)
            .with_width(2)
            .with_height(2)
            .with_queue_depth(8);

        let handler = SystemAudioHandler {
            is_capturing,
            audio_buffer,
            system_audio_buffer,
        };

        let mut stream = SCStream::new(&filter, &config);

        if stream
            .add_output_handler(handler, SCStreamOutputType::Audio)
            .is_none()
        {
            eprintln!("[meeting] add_output_handler failed");
            return None;
        }

        stream
            .start_capture()
            .map_err(|e| eprintln!("[meeting] start_capture failed: {e:?}"))
            .ok()?;

        eprintln!("[meeting] SCKit capturing at 16kHz mono");
        Some(stream)
    }

    /// Captures mic input (your voice) via cpal.
    fn start_mic_capture(
        is_capturing: Arc<AtomicBool>,
        audio_buffer: Arc<Mutex<Vec<f32>>>,
        mic_audio_buffer: Arc<Mutex<Vec<f32>>>,
    ) -> Option<cpal::Stream> {
        let host = cpal::default_host();
        let device = host.default_input_device()?;
        let name = format!("{:?}", device.description());
        let config = device.default_input_config().ok()?;
        let sample_rate = config.sample_rate() as usize;
        let channels = config.channels() as usize;

        eprintln!("[meeting] Mic: {name} @ {sample_rate}Hz {channels}ch");

        let stream_config: cpal::StreamConfig = config.clone().into();
        let push = move |mono: Vec<f32>| {
            if !is_capturing.load(Ordering::Relaxed) {
                return;
            }
            let resampled = resample_to_16k(&mono, sample_rate);
            audio_buffer.lock().extend_from_slice(&resampled);
            mic_audio_buffer.lock().extend_from_slice(&resampled);
        };
        let err_fn = |err| eprintln!("[meeting] Mic error: {err}");

        let stream = match config.sample_format() {
            cpal::SampleFormat::F32 => device.build_input_stream(
                &stream_config,
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    let mut mono = Vec::with_capacity(data.len() / channels.max(1));
                    push_mono(&mut mono, data, channels, |s| s);
                    push(mono);
                },
                err_fn,
                None,
            ),
            cpal::SampleFormat::I16 => device.build_input_stream(
                &stream_config,
                move |data: &[i16], _: &cpal::InputCallbackInfo| {
                    let mut mono = Vec::with_capacity(data.len() / channels.max(1));
                    push_mono(&mut mono, data, channels, |s| {
                        f32::from(s) / f32::from(i16::MAX)
                    });
                    push(mono);
                },
                err_fn,
                None,
            ),
            other => {
                eprintln!("[meeting] Unsupported mic sample format: {other:?}");
                return None;
            }
        }
        .ok()?;

        stream.play().ok()?;
        Some(stream)
    }

    // ── SCKit audio handler ───────────────────────────────────────────────────

    struct SystemAudioHandler {
        is_capturing: Arc<AtomicBool>,
        audio_buffer: Arc<Mutex<Vec<f32>>>,
        system_audio_buffer: Arc<Mutex<Vec<f32>>>,
    }

    impl SCStreamOutputTrait for SystemAudioHandler {
        fn did_output_sample_buffer(
            &self,
            sample: CMSampleBuffer,
            output_type: SCStreamOutputType,
        ) {
            if output_type != SCStreamOutputType::Audio {
                return;
            }
            if !self.is_capturing.load(Ordering::Relaxed) {
                return;
            }
            if let Some(samples) = extract_f32_samples(&sample) {
                // Already 16kHz mono from SCKit config
                self.audio_buffer.lock().extend_from_slice(&samples);
                self.system_audio_buffer.lock().extend_from_slice(&samples);
            }
        }
    }

    fn extract_f32_samples(sample: &CMSampleBuffer) -> Option<Vec<f32>> {
        let abl = sample.audio_buffer_list()?;
        let mut out = Vec::new();
        for i in 0..abl.num_buffers() {
            if let Some(buf) = abl.buffer(i) {
                // Decode byte-wise: the buffer isn't guaranteed to be 4-byte aligned.
                let (frames, _) = buf.data().as_chunks::<4>();
                out.extend(frames.iter().map(|b| f32::from_ne_bytes(*b)));
            }
        }
        if out.is_empty() {
            None
        } else {
            Some(out)
        }
    }
}
