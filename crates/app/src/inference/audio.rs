//! `POST /v1/audio/transcriptions`, `/translations` and `/speech` (design §8.18.3 A table): the
//! endpoints over the native `AudioProvider`, and the reading of the duration an audio container
//! declares in its header.
//!
//! Audio is never bridged by the pipeline (§7.5.4); the speech request has a pure bridge to a
//! chat request in [`crate::bridge::audio_speech`]. A transcription stream's content events are
//! the text deltas; a speech stream (`stream_format=sse`) commits at its first audio delta.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::billing::{PartialEvidence, partial_usage};
use litellm_domain::controls::MockControls;
use litellm_domain::cost::bound::{BoundUnit, unit_upper_bound};
use litellm_domain::ids::ModelGroupId;
use litellm_domain::money::Quantity;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::commit::EventKind;
use litellm_domain::usage::detail::EndpointFamily;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_ports::media::{MediaBody, Staged, StagedFile, audio_inputs};
use litellm_ports::provider::{
    Call, CallResult, FrozenBody, Outcome, Protocol, ProviderPorts, StreamItem, UpstreamError,
};
use litellm_protocol::audio::{
    SpeechRequest, TranscriptEvent, TranscriptionRequest, TranscriptionResponse, TranslationRequest,
};
use rust_decimal::Decimal;
use rust_decimal::prelude::FromPrimitive;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::json;
use serde_json::value::RawValue;

use super::embeddings::{Never, malformed};
use super::media::{
    never_streams, no_output_cap, prepare_media, refuse_references, unmetered, upload_call,
    user_identities,
};
use super::{CallEndpoint, InferenceConfig, PipelineServices, Prepared};
use crate::auth::Principal;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;

/// The transcript formats that are JSON; `text`, `srt` and `vtt` bodies are not parsed.
const JSON_FORMATS: [&str; 3] = ["json", "verbose_json", "diarized_json"];

/// The speech formats and the media types they are answered with.
const SPEECH_FORMATS: [(&str, &str); 6] = [
    ("mp3", "audio/mpeg"),
    ("opus", "audio/opus"),
    ("aac", "audio/aac"),
    ("flac", "audio/flac"),
    ("wav", "audio/wav"),
    ("pcm", "audio/pcm"),
];

const SPEECH_STREAM_SSE: &str = "sse";
const SPEECH_STREAM_AUDIO: &str = "audio";

fn ratio(numerator: u64, denominator: u64) -> Option<Decimal> {
    (denominator > 0)
        .then(|| Decimal::from(numerator).checked_div(Decimal::from(denominator)))
        .flatten()
}

fn le16(data: &[u8], at: usize) -> Option<u64> {
    Some(u64::from(u16::from_le_bytes(
        data.get(at..at.checked_add(2)?)?.try_into().ok()?,
    )))
}

fn le32(data: &[u8], at: usize) -> Option<u64> {
    Some(u64::from(u32::from_le_bytes(
        data.get(at..at.checked_add(4)?)?.try_into().ok()?,
    )))
}

fn be32(data: &[u8], at: usize) -> Option<u64> {
    Some(u64::from(u32::from_be_bytes(
        data.get(at..at.checked_add(4)?)?.try_into().ok()?,
    )))
}

fn be64(data: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_be_bytes(
        data.get(at..at.checked_add(8)?)?.try_into().ok()?,
    ))
}

/// The duration the container header of an audio file declares, in seconds. `None` when the
/// format has no readable header or the header does not say.
pub fn container_duration(extension: &str, data: &[u8]) -> Option<Decimal> {
    match extension {
        "wav" => wav(data),
        "flac" => flac(data),
        "mp3" | "mpga" => mp3(data),
        "ogg" => ogg(data),
        "m4a" | "mp4" => mp4(data),
        "webm" => webm(data),
        _ => None,
    }
}

fn wav(data: &[u8]) -> Option<Decimal> {
    (data.get(0..4)? == b"RIFF" && data.get(8..12)? == b"WAVE").then_some(())?;
    let mut at = 12usize;
    let mut byte_rate = None;
    while at.checked_add(8)? <= data.len() {
        let id = data.get(at..at.checked_add(4)?)?;
        let size = usize::try_from(le32(data, at.checked_add(4)?)?).ok()?;
        let body = at.checked_add(8)?;
        if id == b"fmt " {
            byte_rate = Some(le32(data, body.checked_add(8)?)?);
        } else if id == b"data" {
            let available = data.len().saturating_sub(body);
            let size = if size == 0 || size > available {
                available
            } else {
                size
            };
            return ratio(u64::try_from(size).ok()?, byte_rate?);
        }
        at = body.checked_add(size)?.checked_add(size & 1)?;
    }
    None
}

fn flac(data: &[u8]) -> Option<Decimal> {
    (data.get(0..4)? == b"fLaC").then_some(())?;
    (*data.get(4)? & 0x7F == 0).then_some(())?;
    let info = data.get(8..42)?;
    let rate = (u64::from(*info.get(10)?) << 12)
        | (u64::from(*info.get(11)?) << 4)
        | (u64::from(*info.get(12)?) >> 4);
    let total = (u64::from(*info.get(13)? & 0x0F) << 32) | be32(info, 14)?;
    (total > 0).then_some(())?;
    ratio(total, rate)
}

const MPEG1_L3_KBPS: [u64; 15] = [
    0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
];
const MPEG2_L3_KBPS: [u64; 15] = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];

/// A Layer III frame header at the start of `frame`.
struct Mp3Frame {
    kbps: u64,
    rate: u64,
    samples: u64,
    xing_at: usize,
}

fn mp3_frame(frame: &[u8]) -> Option<Mp3Frame> {
    let (b1, b2, b3) = (*frame.get(1)?, *frame.get(2)?, *frame.get(3)?);
    (*frame.first()? == 0xFF && b1 & 0xE0 == 0xE0).then_some(())?;
    let version = (b1 >> 3) & 3;
    ((b1 >> 1) & 3 == 1).then_some(())?;
    let mpeg1 = version == 3;
    (version != 1).then_some(())?;
    let index = usize::from(b2 >> 4);
    let kbps = *(if mpeg1 {
        &MPEG1_L3_KBPS
    } else {
        &MPEG2_L3_KBPS
    })
    .get(index)?;
    let rates: [u64; 3] = match version {
        3 => [44_100, 48_000, 32_000],
        2 => [22_050, 24_000, 16_000],
        _ => [11_025, 12_000, 8_000],
    };
    let rate = *rates.get(usize::from((b2 >> 2) & 3))?;
    let mono = (b3 >> 6) & 3 == 3;
    let side = match (mpeg1, mono) {
        (true, true) => 17,
        (true, false) => 32,
        (false, true) => 9,
        (false, false) => 17,
    };
    let crc = if b1 & 1 == 0 { 2 } else { 0 };
    Some(Mp3Frame {
        kbps,
        rate,
        samples: if mpeg1 { 1152 } else { 576 },
        xing_at: 4usize.checked_add(side)?.checked_add(crc)?,
    })
}

fn mp3(data: &[u8]) -> Option<Decimal> {
    let start = if data.get(0..3)? == b"ID3" {
        let size = data.get(6..10)?.iter().try_fold(0usize, |size, byte| {
            (*byte < 0x80).then(|| (size << 7) | usize::from(*byte))
        })?;
        let footer = if data.get(5)? & 0x10 != 0 { 10 } else { 0 };
        10usize.checked_add(size)?.checked_add(footer)?
    } else {
        0
    };
    let window = data
        .get(start..)?
        .get(..4096.min(data.len().saturating_sub(start)))?;
    let (offset, frame) =
        (0..window.len()).find_map(|at| mp3_frame(window.get(at..)?).map(|frame| (at, frame)))?;
    let frame_at = start.checked_add(offset)?;
    let tag = frame_at.checked_add(frame.xing_at)?;
    if matches!(data.get(tag..tag.checked_add(4)?)?, b"Xing" | b"Info") {
        let flags = be32(data, tag.checked_add(4)?)?;
        if flags & 1 != 0 {
            let frames = be32(data, tag.checked_add(8)?)?;
            return ratio(frames.checked_mul(frame.samples)?, frame.rate);
        }
    }
    let trailer = if data.len() >= 128 && data.get(data.len() - 128..data.len() - 125)? == b"TAG" {
        128
    } else {
        0
    };
    let audio = data.len().checked_sub(frame_at)?.checked_sub(trailer)?;
    ratio(
        u64::try_from(audio).ok()?.checked_mul(8)?,
        frame.kbps.checked_mul(1000)?,
    )
}

fn ogg(data: &[u8]) -> Option<Decimal> {
    (data.get(0..4)? == b"OggS").then_some(())?;
    let segments = usize::from(*data.get(26)?);
    let packet = 27usize.checked_add(segments)?;
    let (rate, skip) = if data.get(packet..packet.checked_add(8)?)? == b"OpusHead" {
        (48_000, le16(data, packet.checked_add(10)?)?)
    } else if data.get(packet..packet.checked_add(7)?)? == b"\x01vorbis" {
        (le32(data, packet.checked_add(12)?)?, 0)
    } else {
        return None;
    };
    let last = data.windows(4).rposition(|window| window == b"OggS")?;
    (*data.get(last.checked_add(4)?)? == 0).then_some(())?;
    let granule = i64::from_le_bytes(
        data.get(last.checked_add(6)?..last.checked_add(14)?)?
            .try_into()
            .ok()?,
    );
    let samples = u64::try_from(granule).ok()?.saturating_sub(skip);
    ratio(samples, rate)
}

/// The payload of the first box called `kind` in a sequence of ISO base media boxes.
fn find_box<'a>(data: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    let mut at = 0usize;
    while at.checked_add(8)? <= data.len() {
        let size = be32(data, at)?;
        let (header, length) = match size {
            0 => (8usize, data.len() - at),
            1 => (16, usize::try_from(be64(data, at.checked_add(8)?)?).ok()?),
            other => (8, usize::try_from(other).ok()?),
        };
        (length >= header).then_some(())?;
        let end = at.checked_add(length)?.min(data.len());
        if data.get(at.checked_add(4)?..at.checked_add(8)?)? == kind {
            return data.get(at.checked_add(header)?..end);
        }
        at = at.checked_add(length)?;
    }
    None
}

fn mp4(data: &[u8]) -> Option<Decimal> {
    let moov = find_box(data, b"moov")?;
    let mvhd = find_box(moov, b"mvhd")?;
    let (scale, duration) = if *mvhd.first()? == 1 {
        (be32(mvhd, 20)?, be64(mvhd, 24)?)
    } else {
        (be32(mvhd, 12)?, be32(mvhd, 16)?)
    };
    ratio(duration, scale)
}

const EBML_HEADER: u32 = 0x1A45_DFA3;
const SEGMENT: u32 = 0x1853_8067;
const SEGMENT_INFO: u32 = 0x1549_A966;
const TIMECODE_SCALE: u32 = 0x2A_D7B1;
const DURATION: u32 = 0x4489;

/// `(id, size, start of the body)` of the EBML element at `at`; the size is `None` when the
/// element's size is unknown (all ones).
fn element(data: &[u8], at: usize) -> Option<(u32, Option<usize>, usize)> {
    let first = *data.get(at)?;
    let id_len = usize::try_from(first.leading_zeros())
        .ok()?
        .checked_add(1)?;
    (id_len <= 4).then_some(())?;
    let id = data
        .get(at..at.checked_add(id_len)?)?
        .iter()
        .fold(0u32, |id, byte| (id << 8) | u32::from(*byte));
    let size_at = at.checked_add(id_len)?;
    let lead = *data.get(size_at)?;
    let size_len = usize::try_from(lead.leading_zeros()).ok()?.checked_add(1)?;
    (size_len <= 8).then_some(())?;
    let raw = data.get(size_at..size_at.checked_add(size_len)?)?;
    let mask = 0xFFu8
        .checked_shr(u32::try_from(size_len).ok()?)
        .unwrap_or(0);
    let value = raw.iter().enumerate().fold(0u64, |value, (i, byte)| {
        let byte = if i == 0 { *byte & mask } else { *byte };
        (value << 8) | u64::from(byte)
    });
    let unknown = raw.iter().enumerate().all(|(i, byte)| {
        let byte = if i == 0 { *byte & mask } else { *byte };
        byte == if i == 0 { mask } else { 0xFF }
    });
    let size = (!unknown).then(|| usize::try_from(value).ok()).flatten();
    Some((id, size, size_at.checked_add(size_len)?))
}

fn webm(data: &[u8]) -> Option<Decimal> {
    let (id, size, body) = element(data, 0)?;
    (id == EBML_HEADER).then_some(())?;
    let mut at = body.checked_add(size?)?;
    loop {
        let (id, size, body) = element(data, at)?;
        if id == SEGMENT {
            let end = size.map_or(data.len(), |size| body.saturating_add(size).min(data.len()));
            return segment_duration(data.get(body..end)?);
        }
        at = body.checked_add(size?)?;
    }
}

fn segment_duration(segment: &[u8]) -> Option<Decimal> {
    let mut at = 0usize;
    while at < segment.len() {
        let (id, size, body) = element(segment, at)?;
        let size = size?;
        if id == SEGMENT_INFO {
            return info_duration(segment.get(body..body.checked_add(size)?)?);
        }
        at = body.checked_add(size)?;
    }
    None
}

fn info_duration(info: &[u8]) -> Option<Decimal> {
    let mut scale = 1_000_000u64;
    let mut duration = None;
    let mut at = 0usize;
    while at < info.len() {
        let (id, size, body) = element(info, at)?;
        let size = size?;
        let payload = info.get(body..body.checked_add(size)?)?;
        match id {
            TIMECODE_SCALE => {
                scale = payload.iter().try_fold(0u64, |value, byte| {
                    value.checked_mul(256)?.checked_add(u64::from(*byte))
                })?;
            }
            DURATION => {
                duration = match payload.len() {
                    4 => Some(f64::from(f32::from_be_bytes(payload.try_into().ok()?))),
                    8 => Some(f64::from_be_bytes(payload.try_into().ok()?)),
                    _ => None,
                };
            }
            _ => {}
        }
        at = body.checked_add(size)?;
    }
    let ticks = Decimal::from_f64(duration?)?;
    ticks
        .checked_mul(Decimal::from(scale))?
        .checked_div(Decimal::from(1_000_000_000u64))
}

/// The seconds the cost bound of staged audio is built on: the header's when it can be trusted,
/// else the bytes at the lowest bitrate the bound assumes.
fn bounded_seconds(files: &[StagedFile]) -> Option<Decimal> {
    let inputs = audio_inputs(files, false);
    unit_upper_bound(BoundUnit::AudioInSeconds, &inputs)
        .ok()
        .map(|quantity| quantity.value())
}

/// The usage a transcription settles on: the upstream's when it names anything to price,
/// otherwise the audio seconds the file's header (or its size) bounds, as an estimate.
fn transcribed_usage(usage: Usage, seconds: Option<Decimal>) -> Usage {
    if !unmetered(&usage) {
        return usage;
    }
    let mut estimate = Usage::estimated();
    if let Some(quantity) = seconds.and_then(|seconds| Quantity::new(seconds).ok()) {
        estimate
            .service
            .insert(ServiceUnit::AudioInSeconds, quantity);
    }
    estimate
}

fn check_transcript_format(format: Option<&String>) -> Result<(), String> {
    match format {
        Some(format) if !JSON_FORMATS.contains(&format.as_str()) => {
            Err("`response_format` must be `json`, `verbose_json` or `diarized_json`".to_owned())
        }
        _ => Ok(()),
    }
}

fn event_type(event: &TranscriptEvent) -> &str {
    &event.kind
}

pub struct TranscriptionEndpoint;

impl CallEndpoint for TranscriptionEndpoint {
    type Req = Staged<TranscriptionRequest>;
    type Resp = TranscriptionResponse;
    type Chunk = TranscriptEvent;
    const PROTOCOL: Protocol = Protocol::Transcription;
    const DONE: Option<&'static [u8]> = None;
    const GENERATES: bool = false;

    no_output_cap!(Staged<TranscriptionRequest>);

    fn unknown_keys(req: &Staged<TranscriptionRequest>) -> Vec<String> {
        super::extra_gate::top_level(&req.fields.extra)
    }

    fn top_extra(req: &mut Staged<TranscriptionRequest>) -> Option<&mut litellm_protocol::Extra> {
        Some(&mut req.fields.extra)
    }

    fn model(req: &Staged<TranscriptionRequest>) -> &str {
        &req.fields.model
    }

    fn n(_: &Staged<TranscriptionRequest>) -> u32 {
        1
    }

    fn stream(req: &Staged<TranscriptionRequest>) -> bool {
        req.fields.stream == Some(true)
    }

    fn frozen_body(req: &Staged<TranscriptionRequest>) -> FrozenBody {
        FrozenBody::Media(MediaBody::Transcription(req.clone()))
    }

    fn identities(_: &Staged<TranscriptionRequest>) -> RequestIdentities {
        user_identities(None)
    }

    fn prefix_messages(_: &Staged<TranscriptionRequest>) -> Vec<Vec<u8>> {
        Vec::new()
    }

    fn estimate_text(req: &Staged<TranscriptionRequest>) -> String {
        req.fields.prompt.clone().unwrap_or_default()
    }

    fn check(req: &Staged<TranscriptionRequest>, _: &InferenceConfig) -> Result<(), String> {
        check_transcript_format(req.fields.response_format.as_ref())?;
        refuse_references(&req.fields, &["prompt"])
    }

    fn prepare<'a, A: ApiAuthentication + 'static>(
        svc: &'a PipelineServices<A>,
        principal: &'a Principal,
        group: ModelGroupId,
        req: Staged<TranscriptionRequest>,
    ) -> BoxFuture<'a, Result<Prepared<Staged<TranscriptionRequest>>, AppError>> {
        prepare_media::<Self, A>(svc, principal, group, req, EndpointFamily::Audio)
    }

    fn invoke<'a>(
        ports: &'a ProviderPorts,
        call: Call<'a, Staged<TranscriptionRequest>>,
    ) -> Option<CallResult<'a, TranscriptionResponse, TranscriptEvent>> {
        let seconds = bounded_seconds(&call.request.files);
        ports.families.audio.as_ref().map(|port| {
            let pending = port.transcribe(upload_call(call));
            let result: CallResult<'a, TranscriptionResponse, TranscriptEvent> =
                Box::pin(async move {
                    Ok(match pending.await? {
                        Outcome::Complete(response, usage) => {
                            Outcome::Complete(response, transcribed_usage(usage, seconds))
                        }
                        stream @ Outcome::Stream(_) => stream,
                    })
                });
            result
        })
    }

    fn kind(chunk: &TranscriptEvent) -> EventKind {
        match event_type(chunk) {
            "transcript.text.delta" | "transcript.text.segment" => EventKind::Content,
            "transcript.text.done" => EventKind::Usage,
            "error" => EventKind::Error,
            _ => EventKind::Meta,
        }
    }

    fn event_name(chunk: &TranscriptEvent) -> Option<String> {
        Some(event_type(chunk).to_owned())
    }

    fn generated_text(chunk: &TranscriptEvent, out: &mut String) {
        if let Some(delta) = &chunk.delta {
            out.push_str(delta);
        }
    }

    fn observed_input(chunk: &TranscriptEvent) -> Option<u64> {
        chunk.usage.as_ref().and_then(|usage| usage.input_tokens)
    }

    fn requested_usage(_: &Staged<TranscriptionRequest>) -> bool {
        true
    }

    fn inject_usage(_: &mut Staged<TranscriptionRequest>) {}

    fn strip_usage(chunk: TranscriptEvent) -> Option<TranscriptEvent> {
        Some(chunk)
    }

    fn partial_usage(
        req: &Staged<TranscriptionRequest>,
        evidence: &PartialEvidence,
        admitted_prompt: u64,
    ) -> Option<Usage> {
        let mut usage = partial_usage(evidence, admitted_prompt).ok()?;
        let seconds = bounded_seconds(&req.files)?;
        usage
            .service
            .insert(ServiceUnit::AudioInSeconds, Quantity::new(seconds).ok()?);
        Some(usage)
    }

    fn mock_response(
        _: &Staged<TranscriptionRequest>,
        _: &str,
        mock: &MockControls,
        _: &str,
        _: u64,
    ) -> Result<TranscriptionResponse, serde_json::Error> {
        serde_json::from_value(
            json!({ "text": mock.response.as_deref().unwrap_or(super::MOCK_TEXT) }),
        )
    }

    fn mock_chunks(
        _: &str,
        mock: &MockControls,
        _: &str,
        _: u64,
    ) -> Result<Vec<TranscriptEvent>, serde_json::Error> {
        let text = mock.response.as_deref().unwrap_or(super::MOCK_TEXT);
        [
            json!({ "type": "transcript.text.delta", "delta": text }),
            json!({ "type": "transcript.text.done", "text": text,
                    "usage": { "type": "tokens", "input_tokens": 0, "output_tokens": 0, "total_tokens": 0 } }),
        ]
        .into_iter()
        .map(serde_json::from_value)
        .collect()
    }
}

pub struct TranslationEndpoint;

impl CallEndpoint for TranslationEndpoint {
    type Req = Staged<TranslationRequest>;
    type Resp = TranscriptionResponse;
    type Chunk = Never;
    const PROTOCOL: Protocol = Protocol::Translation;
    const DONE: Option<&'static [u8]> = None;
    const GENERATES: bool = false;

    no_output_cap!(Staged<TranslationRequest>);
    never_streams!(Staged<TranslationRequest>);

    fn unknown_keys(req: &Staged<TranslationRequest>) -> Vec<String> {
        super::extra_gate::top_level(&req.fields.extra)
    }

    fn top_extra(req: &mut Staged<TranslationRequest>) -> Option<&mut litellm_protocol::Extra> {
        Some(&mut req.fields.extra)
    }

    fn model(req: &Staged<TranslationRequest>) -> &str {
        &req.fields.model
    }

    fn n(_: &Staged<TranslationRequest>) -> u32 {
        1
    }

    fn frozen_body(req: &Staged<TranslationRequest>) -> FrozenBody {
        FrozenBody::Media(MediaBody::Translation(req.clone()))
    }

    fn identities(_: &Staged<TranslationRequest>) -> RequestIdentities {
        user_identities(None)
    }

    fn prefix_messages(_: &Staged<TranslationRequest>) -> Vec<Vec<u8>> {
        Vec::new()
    }

    fn estimate_text(req: &Staged<TranslationRequest>) -> String {
        req.fields.prompt.clone().unwrap_or_default()
    }

    fn check(req: &Staged<TranslationRequest>, _: &InferenceConfig) -> Result<(), String> {
        check_transcript_format(req.fields.response_format.as_ref())?;
        refuse_references(&req.fields, &["prompt"])
    }

    fn prepare<'a, A: ApiAuthentication + 'static>(
        svc: &'a PipelineServices<A>,
        principal: &'a Principal,
        group: ModelGroupId,
        req: Staged<TranslationRequest>,
    ) -> BoxFuture<'a, Result<Prepared<Staged<TranslationRequest>>, AppError>> {
        prepare_media::<Self, A>(svc, principal, group, req, EndpointFamily::Audio)
    }

    fn invoke<'a>(
        ports: &'a ProviderPorts,
        call: Call<'a, Staged<TranslationRequest>>,
    ) -> Option<CallResult<'a, TranscriptionResponse, Never>> {
        let seconds = bounded_seconds(&call.request.files);
        ports.families.audio.as_ref().map(|port| {
            let pending = port.translate(upload_call(call));
            let result: CallResult<'a, TranscriptionResponse, Never> = Box::pin(async move {
                let (response, usage) = pending.await?;
                Ok(Outcome::Complete(
                    response,
                    transcribed_usage(usage, seconds),
                ))
            });
            result
        })
    }

    fn mock_response(
        _: &Staged<TranslationRequest>,
        _: &str,
        mock: &MockControls,
        _: &str,
        _: u64,
    ) -> Result<TranscriptionResponse, serde_json::Error> {
        serde_json::from_value(
            json!({ "text": mock.response.as_deref().unwrap_or(super::MOCK_TEXT) }),
        )
    }
}

/// The audio a speech call answers with when the upstream sends one body.
#[derive(Debug, Clone)]
pub struct SpeechAudio {
    pub content_type: String,
    pub data: Bytes,
}

#[derive(Serialize, Deserialize)]
struct SpeechAudioForm {
    content_type: String,
    data: String,
}

impl Serialize for SpeechAudio {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        SpeechAudioForm {
            content_type: self.content_type.clone(),
            data: STANDARD.encode(&self.data),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SpeechAudio {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let form = SpeechAudioForm::deserialize(deserializer)?;
        let data = STANDARD
            .decode(form.data)
            .map_err(serde::de::Error::custom)?;
        Ok(SpeechAudio {
            content_type: form.content_type,
            data: Bytes::from(data),
        })
    }
}

/// One server-sent event of a speech stream (`stream_format=sse`): the JSON object the upstream
/// sent, which goes to the client as it is.
pub struct SpeechEvent {
    kind: String,
    raw: Box<RawValue>,
}

impl Serialize for SpeechEvent {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.raw.serialize(serializer)
    }
}

impl SpeechEvent {
    fn parse(bytes: &Bytes) -> Option<SpeechEvent> {
        #[derive(Deserialize)]
        struct Head {
            #[serde(rename = "type")]
            kind: String,
        }
        let head: Head = serde_json::from_slice(bytes).ok()?;
        let raw = RawValue::from_string(String::from_utf8(bytes.to_vec()).ok()?).ok()?;
        Some(SpeechEvent {
            kind: head.kind,
            raw,
        })
    }
}

fn speech_content_type(format: Option<&String>) -> &'static str {
    let format = format.map_or("mp3", String::as_str);
    SPEECH_FORMATS
        .iter()
        .find(|(name, _)| *name == format)
        .map_or("audio/mpeg", |(_, media)| *media)
}

fn characters(request: &SpeechRequest) -> u64 {
    u64::try_from(request.input.chars().count()).unwrap_or(u64::MAX)
}

fn spoken_usage(usage: Usage, request: &SpeechRequest) -> Usage {
    if !unmetered(&usage) {
        return usage;
    }
    let mut estimate = Usage::estimated();
    estimate.service.insert(
        ServiceUnit::TtsCharacters,
        Quantity::from_u64(characters(request)),
    );
    estimate.usage_source = UsageSource::Estimated;
    estimate
}

fn speech_event(bytes: Bytes) -> Result<StreamItem<SpeechEvent>, UpstreamError> {
    SpeechEvent::parse(&bytes)
        .map(StreamItem::Event)
        .ok_or_else(malformed)
}

pub struct SpeechEndpoint;

impl CallEndpoint for SpeechEndpoint {
    type Req = SpeechRequest;
    type Resp = SpeechAudio;
    type Chunk = SpeechEvent;
    const PROTOCOL: Protocol = Protocol::Speech;
    const DONE: Option<&'static [u8]> = None;
    const GENERATES: bool = false;
    const STRICT_BODY: bool = true;

    no_output_cap!(SpeechRequest);

    fn unknown_keys(req: &SpeechRequest) -> Vec<String> {
        super::extra_gate::top_level(&req.extra)
    }

    fn top_extra(req: &mut SpeechRequest) -> Option<&mut litellm_protocol::Extra> {
        Some(&mut req.extra)
    }

    fn model(req: &SpeechRequest) -> &str {
        &req.model
    }

    fn n(_: &SpeechRequest) -> u32 {
        1
    }

    fn stream(req: &SpeechRequest) -> bool {
        req.stream_format.as_deref() == Some(SPEECH_STREAM_SSE)
    }

    fn frozen_body(req: &SpeechRequest) -> FrozenBody {
        FrozenBody::Media(MediaBody::Speech(req.clone()))
    }

    fn identities(_: &SpeechRequest) -> RequestIdentities {
        user_identities(None)
    }

    fn prefix_messages(_: &SpeechRequest) -> Vec<Vec<u8>> {
        Vec::new()
    }

    fn estimate_text(req: &SpeechRequest) -> String {
        req.input.clone()
    }

    fn check(req: &SpeechRequest, _: &InferenceConfig) -> Result<(), String> {
        if req.input.is_empty() {
            return Err("`input` is empty".to_owned());
        }
        if !req.voice.is_string() {
            return Err("`voice` must be the name of a built-in voice".to_owned());
        }
        if let Some(format) = &req.response_format
            && !SPEECH_FORMATS.iter().any(|(name, _)| name == format)
        {
            return Err("`response_format` is not a speech format".to_owned());
        }
        if let Some(format) = &req.stream_format
            && ![SPEECH_STREAM_AUDIO, SPEECH_STREAM_SSE].contains(&format.as_str())
        {
            return Err("`stream_format` must be `audio` or `sse`".to_owned());
        }
        refuse_references(req, &["input", "instructions"])
    }

    fn prepare<'a, A: ApiAuthentication + 'static>(
        svc: &'a PipelineServices<A>,
        principal: &'a Principal,
        group: ModelGroupId,
        req: SpeechRequest,
    ) -> BoxFuture<'a, Result<Prepared<SpeechRequest>, AppError>> {
        prepare_media::<Self, A>(svc, principal, group, req, EndpointFamily::Audio)
    }

    fn invoke<'a>(
        ports: &'a ProviderPorts,
        call: Call<'a, SpeechRequest>,
    ) -> Option<CallResult<'a, SpeechAudio, SpeechEvent>> {
        let request = call.request.clone();
        let content_type = speech_content_type(request.response_format.as_ref());
        ports.families.audio.as_ref().map(|port| {
            let pending = port.speech(call);
            let result: CallResult<'a, SpeechAudio, SpeechEvent> = Box::pin(async move {
                Ok(match pending.await? {
                    Outcome::Complete(data, usage) => Outcome::Complete(
                        SpeechAudio {
                            content_type: content_type.to_owned(),
                            data,
                        },
                        spoken_usage(usage, &request),
                    ),
                    Outcome::Stream(events) => Outcome::Stream(
                        events
                            .map(move |item| match item? {
                                StreamItem::Event(bytes) => speech_event(bytes),
                                StreamItem::Usage(usage) => {
                                    Ok(StreamItem::Usage(spoken_usage(usage, &request)))
                                }
                            })
                            .boxed(),
                    ),
                })
            });
            result
        })
    }

    fn raw_body(resp: &SpeechAudio) -> Option<(String, Bytes)> {
        Some((resp.content_type.clone(), resp.data.clone()))
    }

    fn kind(chunk: &SpeechEvent) -> EventKind {
        match chunk.kind.as_str() {
            "speech.audio.delta" => EventKind::Content,
            "speech.audio.done" => EventKind::Usage,
            "error" => EventKind::Error,
            _ => EventKind::Meta,
        }
    }

    fn in_band_error_class(_: &SpeechEvent) -> UpstreamErrorClass {
        UpstreamErrorClass::Server
    }

    fn event_name(chunk: &SpeechEvent) -> Option<String> {
        Some(chunk.kind.clone())
    }

    fn generated_text(_: &SpeechEvent, _: &mut String) {}

    fn observed_input(_: &SpeechEvent) -> Option<u64> {
        None
    }

    fn requested_usage(_: &SpeechRequest) -> bool {
        true
    }

    fn inject_usage(_: &mut SpeechRequest) {}

    fn strip_usage(chunk: SpeechEvent) -> Option<SpeechEvent> {
        Some(chunk)
    }

    fn partial_usage(
        req: &SpeechRequest,
        evidence: &PartialEvidence,
        admitted_prompt: u64,
    ) -> Option<Usage> {
        let mut usage = partial_usage(evidence, admitted_prompt).ok()?;
        usage.service.insert(
            ServiceUnit::TtsCharacters,
            Quantity::from_u64(characters(req)),
        );
        Some(usage)
    }

    fn mock_response(
        _: &SpeechRequest,
        _: &str,
        _: &MockControls,
        _: &str,
        _: u64,
    ) -> Result<SpeechAudio, serde_json::Error> {
        Ok(SpeechAudio {
            content_type: speech_content_type(None).to_owned(),
            data: Bytes::new(),
        })
    }

    fn mock_chunks(
        _: &str,
        _: &MockControls,
        _: &str,
        _: u64,
    ) -> Result<Vec<SpeechEvent>, serde_json::Error> {
        [
            json!({ "type": "speech.audio.delta", "audio": "" }),
            json!({ "type": "speech.audio.done",
                    "usage": { "input_tokens": 0, "output_tokens": 0, "total_tokens": 0 } }),
        ]
        .into_iter()
        .map(|value| {
            let raw = RawValue::from_string(value.to_string())?;
            let kind = value
                .get("type")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_owned();
            Ok(SpeechEvent { kind, raw })
        })
        .collect()
    }
}
