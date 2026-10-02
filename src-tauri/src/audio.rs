//! Small, allocation-light audio helpers shared by dictation and meeting capture.

/// Whisper's native sample rate.
pub(crate) const WHISPER_RATE: usize = 16_000;

/// whisper.cpp refuses inputs shorter than 1 s, so short clips are padded.
const MIN_WHISPER_SAMPLES: usize = WHISPER_RATE + WHISPER_RATE / 10;

/// RMS threshold below which a buffer is treated as silence.
const VOICE_RMS_THRESHOLD: f32 = 0.002;

/// Root-mean-square level of a buffer (0.0 for an empty one).
pub(crate) fn rms(audio: &[f32]) -> f32 {
    if audio.is_empty() {
        return 0.0;
    }
    (audio.iter().map(|&x| x * x).sum::<f32>() / audio.len() as f32).sqrt()
}

/// Cheap energy-based voice activity check.
pub(crate) fn has_voice_activity(audio: &[f32]) -> bool {
    rms(audio) > VOICE_RMS_THRESHOLD
}

/// Append interleaved frames to `out` as mono by averaging all channels.
pub(crate) fn push_mono<T: Copy>(
    out: &mut Vec<f32>,
    data: &[T],
    channels: usize,
    to_f32: impl Fn(T) -> f32,
) {
    if channels <= 1 {
        out.extend(data.iter().map(|&s| to_f32(s)));
        return;
    }
    let inv = 1.0 / channels as f32;
    out.extend(
        data.chunks_exact(channels)
            .map(|frame| frame.iter().map(|&s| to_f32(s)).sum::<f32>() * inv),
    );
}

/// Resample mono audio to 16 kHz.
///
/// Integer ratios (48 kHz, 32 kHz) use block averaging, which doubles as a
/// crude anti-aliasing filter; other rates fall back to linear interpolation.
pub(crate) fn resample_to_16k(audio: &[f32], src_rate: usize) -> Vec<f32> {
    if src_rate == WHISPER_RATE || audio.is_empty() {
        return audio.to_vec();
    }
    if src_rate.is_multiple_of(WHISPER_RATE) {
        let factor = src_rate / WHISPER_RATE;
        let inv = 1.0 / factor as f32;
        return audio
            .chunks_exact(factor)
            .map(|c| c.iter().sum::<f32>() * inv)
            .collect();
    }
    let ratio = WHISPER_RATE as f64 / src_rate as f64;
    let new_len = (audio.len() as f64 * ratio) as usize;
    let last = audio.len() - 1;
    (0..new_len)
        .map(|i| {
            let src = i as f64 / ratio;
            let lo = (src.floor() as usize).min(last);
            let hi = (lo + 1).min(last);
            let t = (src - lo as f64) as f32;
            audio[lo] * (1.0 - t) + audio[hi] * t
        })
        .collect()
}

/// Trim leading/trailing silence (keeping a short margin) and pad clips that
/// are too short for whisper.cpp. Returns `None` when there is no speech.
pub(crate) fn prepare_for_whisper(mut audio: Vec<f32>) -> Option<Vec<f32>> {
    const WINDOW: usize = WHISPER_RATE / 50; // 20 ms
    const MARGIN: usize = WHISPER_RATE / 4; // 250 ms

    let windows = audio.len() / WINDOW;
    let is_voiced = |w: usize| rms(&audio[w * WINDOW..(w + 1) * WINDOW]) > VOICE_RMS_THRESHOLD;
    let first = (0..windows).find(|&w| is_voiced(w))?;
    let last = (0..windows).rev().find(|&w| is_voiced(w))?;

    let start = (first * WINDOW).saturating_sub(MARGIN);
    let end = ((last + 1) * WINDOW + MARGIN).min(audio.len());
    audio.truncate(end);
    audio.drain(..start);

    if audio.len() < MIN_WHISPER_SAMPLES {
        audio.resize(MIN_WHISPER_SAMPLES, 0.0);
    }
    Some(audio)
}

/// Where to cut `audio` for chunked transcription: the middle of the
/// quietest 20 ms window within the last `search` samples, so chunk
/// boundaries fall between words rather than inside them.
pub(crate) fn quiet_split_point(audio: &[f32], search: usize) -> usize {
    const WINDOW: usize = WHISPER_RATE / 50;
    let start = audio.len().saturating_sub(search);
    (start..audio.len().saturating_sub(WINDOW))
        .step_by(WINDOW)
        .min_by(|&a, &b| rms(&audio[a..a + WINDOW]).total_cmp(&rms(&audio[b..b + WINDOW])))
        .map_or(audio.len(), |i| i + WINDOW / 2)
}

/// Return at most the last `max_bytes` of `s`, cut on a char boundary.
pub(crate) fn tail_chars(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut start = s.len() - max_bytes;
    while !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}

/// Return at most the first `max_chars` characters of `s`.
pub(crate) fn head_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimates_48k_by_three() {
        let input = vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
        assert_eq!(resample_to_16k(&input, 48_000), vec![1.0, 0.0]);
    }

    #[test]
    fn interpolates_non_integer_rates() {
        let input = vec![0.0; 44_100];
        let out = resample_to_16k(&input, 44_100);
        assert_eq!(out.len(), 16_000);
    }

    #[test]
    fn downmixes_any_channel_count() {
        let mut out = Vec::new();
        push_mono(&mut out, &[1.0f32, 0.0, 0.5, 0.5, 0.5, 0.5], 3, |s| s);
        assert_eq!(out, vec![0.5, 0.5]);
    }

    #[test]
    fn silence_is_rejected() {
        assert!(prepare_for_whisper(vec![0.0; WHISPER_RATE * 2]).is_none());
    }

    #[test]
    fn short_speech_is_padded_and_trimmed() {
        let mut audio = vec![0.0; WHISPER_RATE * 3];
        for s in &mut audio[WHISPER_RATE..WHISPER_RATE + 3200] {
            *s = 0.1;
        }
        let out = prepare_for_whisper(audio).unwrap();
        assert_eq!(out.len(), MIN_WHISPER_SAMPLES);
        assert!(out[..WHISPER_RATE / 4].iter().all(|&s| s == 0.0));
    }

    #[test]
    fn splits_in_the_pause() {
        let mut audio = vec![0.5; WHISPER_RATE * 3];
        let pause = WHISPER_RATE * 2 + WHISPER_RATE / 2;
        for s in &mut audio[pause..pause + 800] {
            *s = 0.0;
        }
        let cut = quiet_split_point(&audio, WHISPER_RATE * 3 / 2);
        assert!((pause..pause + 800).contains(&cut));
    }

    #[test]
    fn string_slicing_respects_char_boundaries() {
        let s = "perché è così";
        assert_eq!(tail_chars(s, 5), "così");
        assert_eq!(head_chars(s, 6), "perché");
        assert_eq!(head_chars("ab", 10), "ab");
    }
}
