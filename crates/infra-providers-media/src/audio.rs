//! The audio of a Riva call: whatever the client uploaded is decoded in process, mixed down to
//! mono by averaging the channels, resampled to 16 kHz and written as little-endian 16-bit PCM,
//! the one wire format the adapter sends (reference `nvidia_riva/audio_transcription/
//! audio_utils.py`). Formats come from `symphonia` (wav, aiff, caf, flac, ogg and mkv/webm with
//! vorbis, mp3, mp1/mp2, aac and alac in mp4/m4a, pcm and adpcm); a format or codec it cannot
//! decode (Opus, AMR, WMA, ...) is refused, never guessed. Resampling is `rubato`'s FFT resampler,
//! which low-passes before it decimates.

use std::io::{Cursor, ErrorKind};

use rubato::audioadapter_buffers::owned::InterleavedOwned;
use rubato::{Fft, FixedSync, Resampler};
use rust_decimal::Decimal;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Riva's sample rate, channel count and encoding of the streamed audio.
pub(crate) const TARGET_RATE: u32 = 16_000;
/// Decoded mono samples at the source rate that one call may hold (256 MiB of `f32`).
const MAX_SAMPLES: usize = 64 * 1024 * 1024;
const FFT_CHUNK_FRAMES: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AudioError {
    /// The bytes are not audio the decoders read.
    Undecodable,
    /// The audio holds no samples.
    Empty,
    /// The decoded audio is longer than the call may hold.
    TooLong,
    /// The resampler refused the rates.
    Resample,
}

/// 16 kHz mono PCM16 and its exact length.
pub(crate) struct Pcm {
    pub(crate) bytes: Vec<u8>,
    pub(crate) seconds: Decimal,
}

/// What the upload says about its own format; only a probe hint, the content decides.
#[derive(Debug, Default, Clone)]
pub(crate) struct FormatHint {
    pub(crate) extension: Option<String>,
    pub(crate) mime: Option<String>,
}

pub(crate) fn to_riva_pcm(bytes: Vec<u8>, hint: &FormatHint) -> Result<Pcm, AudioError> {
    let (mono, rate) = decode(bytes, hint)?;
    if mono.is_empty() {
        return Err(AudioError::Empty);
    }
    let samples = resample(mono, rate)?;
    if samples.is_empty() {
        return Err(AudioError::Empty);
    }
    let seconds = Decimal::from(u64::try_from(samples.len()).map_err(|_| AudioError::TooLong)?)
        .checked_div(Decimal::from(TARGET_RATE))
        .ok_or(AudioError::TooLong)?;
    let bytes = samples
        .iter()
        .flat_map(|sample| quantize(*sample).to_le_bytes())
        .collect();
    Ok(Pcm { bytes, seconds })
}

/// A float sample in `[-1, 1]` as the reference writes it: clipped, scaled by 32767, truncated.
fn quantize(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * 32767.0) as i16
}

fn probe_hint(hint: &FormatHint) -> Hint {
    let mut probe = Hint::new();
    if let Some(extension) = &hint.extension {
        probe.with_extension(extension);
    }
    if let Some(mime) = &hint.mime {
        probe.mime_type(mime);
    }
    probe
}

/// Mixes interleaved frames down to mono by averaging their channels.
fn append_mono(mono: &mut Vec<f32>, interleaved: &[f32], channels: usize) {
    if channels <= 1 {
        mono.extend_from_slice(interleaved);
        return;
    }
    let divisor = channels as f32;
    mono.extend(
        interleaved
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / divisor),
    );
}

fn decode(bytes: Vec<u8>, hint: &FormatHint) -> Result<(Vec<f32>, u32), AudioError> {
    let stream = MediaSourceStream::new(
        Box::new(Cursor::new(bytes)),
        MediaSourceStreamOptions::default(),
    );
    let probed = symphonia::default::get_probe()
        .format(
            &probe_hint(hint),
            stream,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|_| AudioError::Undecodable)?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|track| track.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or(AudioError::Undecodable)?;
    let track_id = track.id;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|_| AudioError::Undecodable)?;
    let mut mono = Vec::new();
    let mut rate = None;
    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(error)) if error.kind() == ErrorKind::UnexpectedEof => {
                break;
            }
            Err(_) => return Err(AudioError::Undecodable),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(_) => return Err(AudioError::Undecodable),
        };
        let spec = *decoded.spec();
        rate = Some(spec.rate);
        let capacity = u64::try_from(decoded.capacity()).map_err(|_| AudioError::TooLong)?;
        let mut samples = SampleBuffer::<f32>::new(capacity, spec);
        samples.copy_interleaved_ref(decoded);
        append_mono(&mut mono, samples.samples(), spec.channels.count());
        if mono.len() > MAX_SAMPLES {
            return Err(AudioError::TooLong);
        }
    }
    rate.map(|rate| (mono, rate)).ok_or(AudioError::Empty)
}

fn resample(samples: Vec<f32>, rate: u32) -> Result<Vec<f32>, AudioError> {
    if rate == TARGET_RATE {
        return Ok(samples);
    }
    let frames = samples.len();
    let input = InterleavedOwned::new_from(samples, 1, frames).map_err(|_| AudioError::Resample)?;
    let from = usize::try_from(rate).map_err(|_| AudioError::Resample)?;
    let to = usize::try_from(TARGET_RATE).map_err(|_| AudioError::Resample)?;
    let mut resampler = Fft::<f32>::new(from, to, FFT_CHUNK_FRAMES, 1, FixedSync::Both)
        .map_err(|_| AudioError::Resample)?;
    let output = resampler
        .process_all(&input, frames, None)
        .map_err(|_| AudioError::Resample)?;
    Ok(output.take_data())
}
