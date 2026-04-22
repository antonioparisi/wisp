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

    pub(crate) fn stop_capture(&self) -> Result<Vec<f32>, String> {
        if !self.is_capturing.load(Ordering::SeqCst) {
            return Err("Not capturing".to_string());
        }

        self.is_capturing.store(false, Ordering::SeqCst);
        std::thread::sleep(std::time::Duration::from_millis(200));

        let audio = self.audio_buffer.lock().clone();
        Ok(audio)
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
        let _sck = start_sck_capture(
            is_capturing.clone(),
            audio_buffer.clone(),
            system_audio_buffer.clone(),
        );
        match &_sck {
            Some(_) => eprintln!("[meeting] ScreenCaptureKit stream active"),
            None => eprintln!("[meeting] ScreenCaptureKit failed — mic only"),
        }

        // Stream 2: Mic via cpal (your voice)
        let _mic = start_mic_capture(
            is_capturing.clone(),
            audio_buffer.clone(),
            mic_audio_buffer.clone(),
        );
        match &_mic {
            Some(_) => eprintln!("[meeting] Mic stream active"),
            None => eprintln!("[meeting] Mic stream failed"),
        }

        // Keep thread alive — _sck and _mic stay alive here until loop exits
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

        let stream = device
            .build_input_stream(
                &config.into(),
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    if !is_capturing.load(Ordering::Relaxed) {
                        return;
                    }
                    let mono: Vec<f32> = if channels == 2 {
                        data.chunks_exact(2).map(|c| (c[0] + c[1]) * 0.5).collect()
                    } else {
                        data.to_vec()
                    };
                    let resampled = if sample_rate == 16000 {
                        mono
                    } else {
                        resample_to_16k(&mono, sample_rate)
                    };
                    audio_buffer.lock().extend_from_slice(&resampled);
                    mic_audio_buffer.lock().extend_from_slice(&resampled);
                },
                |err| eprintln!("[meeting] Mic error: {err}"),
                None,
            )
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

    #[allow(unsafe_code)]
    fn extract_f32_samples(sample: &CMSampleBuffer) -> Option<Vec<f32>> {
        let abl = sample.audio_buffer_list()?;
        let mut out = Vec::new();
        for i in 0..abl.num_buffers() {
            if let Some(buf) = abl.buffer(i) {
                let bytes = buf.data();
                let floats: &[f32] = unsafe {
                    std::slice::from_raw_parts(
                        bytes.as_ptr().cast::<f32>(),
                        bytes.len() / size_of::<f32>(),
                    )
                };
                out.extend_from_slice(floats);
            }
        }
        if out.is_empty() {
            None
        } else {
            Some(out)
        }
    }

    fn resample_to_16k(audio: &[f32], src_rate: usize) -> Vec<f32> {
        if src_rate == 16000 {
            return audio.to_vec();
        }
        let ratio = 16000.0 / src_rate as f64;
        let new_len = (audio.len() as f64 * ratio) as usize;
        (0..new_len)
            .map(|i| {
                let src = i as f64 / ratio;
                let lo = src.floor() as usize;
                let hi = (lo + 1).min(audio.len() - 1);
                let t = (src - lo as f64) as f32;
                audio[lo] * (1.0 - t) + audio[hi] * t
            })
            .collect()
    }
}
