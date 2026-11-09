//! Audio transcription, translation and speech through `CallPipeline` (plan Task 21; design
//! §8.18.3 A table): the duration read from each container header, the bound's fallback when the
//! header says nothing, the usage a response without usage settles on, the commit point of a
//! speech stream, and the audio bytes a speech call answers with.
//!
//! The container bytes are built from the public format layouts (RIFF/WAVE, FLAC STREAMINFO, MPEG
//! audio frame and Xing header, Ogg page, ISO base media `mvhd`, Matroska `Info`), each with a
//! duration the test chooses. The upstream is the typed [`StubMedia`] (plan E-T21-1).

use std::sync::atomic::Ordering;

use bytes::Bytes;
use litellm_app::error::AppError;
use litellm_app::inference::audio::container_duration;
use litellm_app::inference::{
    CallEndpoint, SpeechAudio, SpeechEndpoint, TranscriptionEndpoint, TranslationEndpoint,
};
use litellm_domain::billing::{PartialReason, SettlementBasis};
use litellm_domain::cost::bound::{BoundUnit, unit_upper_bound};
use litellm_domain::money::Quantity;
use litellm_domain::usage::{ServiceUnit, UsageSource};
use litellm_ports::media::{MediaBody, Staged, StagedFile, bound_inputs, trusted_duration};
use litellm_protocol::audio::{self, TranscriptEvent};
use rust_decimal::Decimal;
use serde_json::{Value, json};

use super::images::{
    Step, TTS, WHISPER, all, body_stream, complete, config, event, frames_of, locked, media_group,
    multipart, next_frame, overloaded, run, run_staged, upload_headers, uploads, usage_step,
};
use super::rig::Rig;
use super::stream::{basis_of, evidence_of, settled_operations, usage_of, written};
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

fn seconds(value: u32) -> Decimal {
    Decimal::from(value)
}

fn wav(byte_rate: u32, data_len: usize) -> Vec<u8> {
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&u32::try_from(36 + data_len).unwrap().to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&8000u32.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&u32::try_from(data_len).unwrap().to_le_bytes());
    out.resize(out.len() + data_len, 0);
    out
}

fn flac(rate: u32, total_samples: u64) -> Vec<u8> {
    let mut out = b"fLaC".to_vec();
    out.extend_from_slice(&[0x00, 0x00, 0x00, 34]);
    let mut info = [0u8; 34];
    info[10] = u8::try_from(rate >> 12).unwrap();
    info[11] = u8::try_from((rate >> 4) & 0xFF).unwrap();
    info[12] = u8::try_from((rate & 0xF) << 4).unwrap() | 0b0010;
    info[13] = u8::try_from((total_samples >> 32) & 0x0F).unwrap();
    info[14..18].copy_from_slice(
        &u32::try_from(total_samples & 0xFFFF_FFFF)
            .unwrap()
            .to_be_bytes(),
    );
    out.extend_from_slice(&info);
    out
}

/// MPEG-1 Layer III at 128 kbit/s and 44.1 kHz, stereo, `len` bytes in all.
fn mp3(len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    out[..4].copy_from_slice(&[0xFF, 0xFB, 0x90, 0x00]);
    out
}

fn mp3_with_xing(len: usize, frames: u32) -> Vec<u8> {
    let mut out = mp3(len);
    out[36..40].copy_from_slice(b"Xing");
    out[40..44].copy_from_slice(&1u32.to_be_bytes());
    out[44..48].copy_from_slice(&frames.to_be_bytes());
    out
}

fn ogg_page(kind: u8, granule: i64, payload: &[u8]) -> Vec<u8> {
    let mut page = b"OggS".to_vec();
    page.extend_from_slice(&[0, kind]);
    page.extend_from_slice(&granule.to_le_bytes());
    page.extend_from_slice(&[0u8; 12]);
    page.extend_from_slice(&[1, u8::try_from(payload.len()).unwrap()]);
    page.extend_from_slice(payload);
    page
}

fn ogg_opus(pre_skip: u16, last_granule: i64) -> Vec<u8> {
    let mut head = b"OpusHead".to_vec();
    head.extend_from_slice(&[1, 1]);
    head.extend_from_slice(&pre_skip.to_le_bytes());
    head.extend_from_slice(&[0u8; 9]);
    [ogg_page(2, 0, &head), ogg_page(4, last_granule, b"tail")].concat()
}

fn ogg_vorbis(rate: u32, last_granule: i64) -> Vec<u8> {
    let mut head = b"\x01vorbis".to_vec();
    head.extend_from_slice(&0u32.to_le_bytes());
    head.push(1);
    head.extend_from_slice(&rate.to_le_bytes());
    head.extend_from_slice(&[0u8; 8]);
    [ogg_page(2, 0, &head), ogg_page(4, last_granule, b"tail")].concat()
}

fn iso_box(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = u32::try_from(8 + payload.len())
        .unwrap()
        .to_be_bytes()
        .to_vec();
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    out
}

fn m4a(version: u8, timescale: u32, duration: u64) -> Vec<u8> {
    let mut mvhd = vec![0u8; 112];
    mvhd[0] = version;
    if version == 1 {
        mvhd[20..24].copy_from_slice(&timescale.to_be_bytes());
        mvhd[24..32].copy_from_slice(&duration.to_be_bytes());
    } else {
        mvhd[12..16].copy_from_slice(&timescale.to_be_bytes());
        mvhd[16..20].copy_from_slice(&u32::try_from(duration).unwrap().to_be_bytes());
    }
    let moov = iso_box(b"moov", &iso_box(b"mvhd", &mvhd));
    [iso_box(b"ftyp", b"M4A \0\0\0\0M4A "), moov].concat()
}

fn ebml(id: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut out = id.to_vec();
    out.push(0x80 | u8::try_from(payload.len()).unwrap());
    out.extend_from_slice(payload);
    out
}

fn webm(duration_ticks: f64) -> Vec<u8> {
    let info = [
        ebml(&[0x2A, 0xD7, 0xB1], &1_000_000u32.to_be_bytes()),
        ebml(&[0x44, 0x89], &duration_ticks.to_be_bytes()),
    ]
    .concat();
    [
        ebml(&[0x1A, 0x45, 0xDF, 0xA3], &[0x42, 0x86, 0x81, 0x01]),
        ebml(
            &[0x18, 0x53, 0x80, 0x67],
            &ebml(&[0x15, 0x49, 0xA9, 0x66], &info),
        ),
    ]
    .concat()
}

#[test]
fn transcription_duration_from_container_header_for_all_six_formats() {
    let cases: [(&str, Vec<u8>, Decimal); 11] = [
        ("wav", wav(16_000, 32_000), seconds(2)),
        ("flac", flac(44_100, 88_200), seconds(2)),
        ("mp3", mp3(32_000), seconds(2)),
        ("mp3", mp3_with_xing(32_000, 3675), seconds(96)),
        ("ogg", ogg_opus(312, 96_312), seconds(2)),
        ("ogg", ogg_vorbis(44_100, 88_200), seconds(2)),
        ("m4a", m4a(0, 1000, 3000), seconds(3)),
        ("m4a", m4a(1, 600, 3000), seconds(5)),
        ("mp4", m4a(0, 1000, 1500), Decimal::new(15, 1)),
        ("webm", webm(2000.0), seconds(2)),
        ("mpga", mp3(16_000), seconds(1)),
    ];
    for (extension, bytes, expected) in cases {
        assert_eq!(
            container_duration(extension, &bytes),
            Some(expected),
            "{extension}: the duration its header declares"
        );
    }
}

#[test]
fn a_header_that_does_not_say_gives_no_duration() {
    assert_eq!(container_duration("wav", &wav(16_000, 32_000)[..30]), None);
    assert_eq!(
        container_duration("wav", &wav(0, 100)),
        None,
        "a zero byte rate divides nothing"
    );
    assert_eq!(
        container_duration("flac", &flac(44_100, 0)),
        None,
        "an unknown length"
    );
    assert_eq!(container_duration("flac", &mp3(100)), None);
    assert_eq!(container_duration("mp3", &[0u8; 64]), None);
    assert_eq!(container_duration("ogg", b"OggS"), None);
    assert_eq!(container_duration("m4a", &iso_box(b"ftyp", b"M4A ")), None);
    assert_eq!(container_duration("webm", &wav(16_000, 100)), None);
    assert_eq!(
        container_duration("txt", &wav(16_000, 32_000)),
        None,
        "only audio types are read"
    );
}

fn file(data: Vec<u8>, duration: Option<Decimal>) -> StagedFile {
    StagedFile {
        field: "file".to_owned(),
        filename: Some("a.bin".to_owned()),
        content_type: None,
        data: Bytes::from(data),
        duration_seconds: duration,
        dimensions: None,
    }
}

fn staged(model: &str, files: Vec<StagedFile>) -> Staged<audio::TranscriptionRequest> {
    Staged {
        fields: serde_json::from_value(json!({ "model": model })).unwrap(),
        files,
    }
}

#[test]
fn transcription_unparseable_falls_back_to_bytes_over_8kbps_capped_by_provider_max() {
    let bound = |files: Vec<StagedFile>, cap: Option<Decimal>| {
        let mut inputs = bound_inputs(&MediaBody::Transcription(staged("m", files)));
        inputs.audio_max_seconds = cap;
        unit_upper_bound(BoundUnit::AudioInSeconds, &inputs).unwrap()
    };
    let exact = |value: u32| Quantity::new(seconds(value)).unwrap();

    assert_eq!(
        bound(vec![file(vec![0; 80_000], Some(seconds(7)))], None),
        exact(7),
        "the header decides"
    );
    assert_eq!(
        bound(vec![file(vec![0; 80_000], None)], None),
        exact(80),
        "8 kbps is 1000 bytes a second"
    );
    assert_eq!(
        bound(vec![file(vec![0; 80_000], None)], Some(seconds(60))),
        exact(60),
        "the provider's longest audio caps it"
    );
    assert_eq!(
        bound(
            vec![file(vec![0; 80_000], Some(seconds(7)))],
            Some(seconds(5))
        ),
        exact(5)
    );

    let implausible = file(vec![0; 80_000], Some(Decimal::new(1, 6)));
    assert_eq!(
        trusted_duration(&implausible),
        None,
        "80 KB in a microsecond is no audio"
    );
    assert_eq!(
        bound(vec![implausible], None),
        exact(80),
        "a header that implies an impossible bitrate is not trusted"
    );

    let two = vec![
        file(vec![0; 1_000], Some(seconds(3))),
        file(vec![0; 4_000], None),
    ];
    assert_eq!(
        bound(two, None),
        exact(5),
        "one unreadable file sends the whole request to the byte rule"
    );
}

async fn staged_upload(
    model: &str,
    extension: &str,
    data: &[u8],
) -> Staged<audio::TranscriptionRequest> {
    let body = multipart(
        "B",
        &[("model", model)],
        &[("file", &format!("a.{extension}"), "audio/wav", data)],
    );
    uploads()
        .transcription(&upload_headers("B"), body_stream(body), None)
        .await
        .unwrap()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn transcription_without_usage_settles_on_the_header_seconds() {
    bounded(async {
        let mut rig = Rig::open("audio_unary", Setup::default()).await;
        media_group(&mut rig, "tr", WHISPER, 1).await;
        let request = staged_upload("tr", "wav", &wav(16_000, 48_000)).await;
        assert_eq!(
            request.files[0].duration_seconds,
            Some(seconds(3)),
            "the route reads the header"
        );
        let response = run_staged::<TranscriptionEndpoint>(&rig, request)
            .await
            .unwrap();
        assert_eq!(complete(response).text, "hello");
        let sent = rig.stub_media.last_media();
        assert_eq!(bound_inputs(&sent).audio_seconds, Some(seconds(3)));
        assert_eq!(
            locked(&rig.stub_media.seen).transcriptions[0].1[0].1.len(),
            wav(16_000, 48_000).len()
        );

        let usage = usage_of(&written(&rig)[0]);
        assert_eq!(
            usage.service.get(&ServiceUnit::AudioInSeconds),
            Some(&Quantity::new(seconds(3)).unwrap())
        );
        assert_eq!(usage.usage_source, UsageSource::Estimated);

        locked(&rig.stub_media.usage).input_uncached = 40;
        let request = staged_upload("tr", "wav", &wav(16_000, 48_000)).await;
        run_staged::<TranscriptionEndpoint>(&rig, request)
            .await
            .unwrap();
        let usage = usage_of(&written(&rig)[1]);
        assert_eq!(
            usage.input_uncached, 40,
            "a usage the upstream reported is kept"
        );
        assert!(usage.service.is_empty());
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn translation_settles_on_the_header_seconds_and_never_streams() {
    bounded(async {
        let mut rig = Rig::open("audio_translate", Setup::default()).await;
        media_group(&mut rig, "tl", WHISPER, 1).await;
        let body = multipart(
            "B",
            &[("model", "tl")],
            &[("file", "a.wav", "audio/wav", &wav(16_000, 16_000))],
        );
        let request = uploads()
            .translation(&upload_headers("B"), body_stream(body), None)
            .await
            .unwrap();
        let response = run_staged::<TranslationEndpoint>(&rig, request)
            .await
            .unwrap();
        assert_eq!(complete(response).text, "hello");
        assert!(matches!(
            rig.stub_media.last_media(),
            MediaBody::Translation(_)
        ));
        let usage = usage_of(&written(&rig)[0]);
        assert_eq!(
            usage.service.get(&ServiceUnit::AudioInSeconds),
            Some(&Quantity::new(seconds(1)).unwrap())
        );
        rig.close().await;
    })
    .await;
}

#[test]
fn a_transcript_format_that_is_not_json_is_refused() {
    let config = config();
    for format in ["text", "srt", "vtt"] {
        let mut request = staged("m", vec![file(vec![0; 10], None)]);
        request.fields.response_format = Some(format.to_owned());
        assert!(
            TranscriptionEndpoint::check(&request, &config).is_err(),
            "{format}"
        );
    }
    for format in ["json", "verbose_json", "diarized_json"] {
        let mut request = staged("m", vec![file(vec![0; 10], None)]);
        request.fields.response_format = Some(format.to_owned());
        assert!(
            TranscriptionEndpoint::check(&request, &config).is_ok(),
            "{format}"
        );
    }
}

fn transcript(value: Value) -> Step<TranscriptEvent> {
    event(serde_json::from_value(value).unwrap())
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn transcription_stream_cut_settles_the_whole_input_duration() {
    bounded(async {
        let mut rig = Rig::open("audio_cut", Setup::default()).await;
        media_group(&mut rig, "tr", WHISPER, 1).await;
        locked(&rig.stub_media.transcript_scripts).push_back(vec![
            transcript(json!({ "type": "transcript.text.delta", "delta": "hel" })),
            Step::Stall,
        ]);
        let mut request = staged_upload("tr", "wav", &wav(16_000, 64_000)).await;
        request.fields.stream = Some(true);
        let inbound = rig.inbound(json!({}), &[]);
        let cancel = inbound.cancel.clone();
        let response = rig
            .pipeline::<TranscriptionEndpoint>()
            .run_staged(inbound, request)
            .await
            .unwrap();
        let mut frames = frames_of(response);
        let first = next_frame(&mut frames).await.unwrap();
        assert!(
            first.starts_with("event: transcript.text.delta\n"),
            "{first}"
        );
        cancel.cancel();
        assert_eq!(next_frame(&mut frames).await, None);
        settled_operations(&rig, 1).await;
        let items = written(&rig);
        assert_eq!(basis_of(&items[0]), SettlementBasis::PartialEvidence);
        assert_eq!(
            evidence_of(&items[0]).reason,
            PartialReason::ClientCancelled
        );
        assert_eq!(
            usage_of(&items[0])
                .service
                .get(&ServiceUnit::AudioInSeconds),
            Some(&Quantity::new(seconds(4)).unwrap()),
            "the upstream heard the whole file whatever the client read"
        );
        rig.close().await;
    })
    .await;
}

fn speech_body(model: &str) -> Value {
    json!({ "model": model, "input": "héllo wörld", "voice": "alloy", "stream_format": "sse" })
}

const SPEECH_CHARACTERS: u64 = 11;

fn speech_event(value: Value) -> Step<Bytes> {
    event(Bytes::from(value.to_string()))
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn speech_bound_uses_declared_audio_tokens_per_character() {
    bounded(async {
        let mut rig = Rig::open("audio_speech_bound", Setup::default()).await;
        media_group(&mut rig, "sp", TTS, 1).await;
        let mut body = speech_body("sp");
        body.as_object_mut().unwrap().remove("stream_format");
        run::<SpeechEndpoint>(&rig, body).await.unwrap();
        let inputs = bound_inputs(&rig.stub_media.last_media());
        assert_eq!(
            inputs.tts_chars,
            Some(SPEECH_CHARACTERS),
            "characters, not the 13 bytes"
        );
        assert!(
            inputs.audio_output,
            "the adapter bounds the audio tokens of the characters"
        );
        assert!(!inputs.streaming);
        assert_eq!(
            unit_upper_bound(BoundUnit::TtsCharacters, &inputs).unwrap(),
            Quantity::from_u64(SPEECH_CHARACTERS)
        );

        run::<SpeechEndpoint>(&rig, speech_body("sp"))
            .await
            .unwrap();
        assert!(bound_inputs(&rig.stub_media.last_media()).streaming);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn speech_answers_with_the_audio_bytes_and_settles_on_the_characters() {
    bounded(async {
        let mut rig = Rig::open("audio_speech_bytes", Setup::default()).await;
        media_group(&mut rig, "sp", TTS, 1).await;
        for (format, media) in [
            (None, "audio/mpeg"),
            (Some("wav"), "audio/wav"),
            (Some("opus"), "audio/opus"),
            (Some("pcm"), "audio/pcm"),
        ] {
            let mut body = speech_body("sp");
            let fields = body.as_object_mut().unwrap();
            fields.remove("stream_format");
            if let Some(format) = format {
                fields.insert("response_format".to_owned(), json!(format));
            }
            let SpeechAudio { content_type, data } =
                complete(run::<SpeechEndpoint>(&rig, body).await.unwrap());
            assert_eq!(content_type, media);
            assert_eq!(&data[..], b"AUDIO");
            let raw = SpeechEndpoint::raw_body(&SpeechAudio { content_type, data }).unwrap();
            assert_eq!(
                (raw.0.as_str(), &raw.1[..]),
                (media, &b"AUDIO"[..]),
                "the edge sends the bytes, not a JSON form"
            );
        }
        let usage = usage_of(&written(&rig)[0]);
        assert_eq!(
            usage.service.get(&ServiceUnit::TtsCharacters),
            Some(&Quantity::from_u64(SPEECH_CHARACTERS))
        );
        assert_eq!(usage.usage_source, UsageSource::Estimated);

        let mut bad = speech_body("sp");
        bad["response_format"] = json!("ogg");
        assert!(matches!(
            run::<SpeechEndpoint>(&rig, bad).await.unwrap_err(),
            AppError::InvalidRequest { .. }
        ));
        let mut empty = speech_body("sp");
        empty["input"] = json!("");
        assert!(matches!(
            run::<SpeechEndpoint>(&rig, empty).await.unwrap_err(),
            AppError::InvalidRequest { .. }
        ));
        let mut custom = speech_body("sp");
        custom["voice"] = json!({ "id": "voice_1" });
        assert!(matches!(
            run::<SpeechEndpoint>(&rig, custom).await.unwrap_err(),
            AppError::InvalidRequest { .. }
        ));
        assert_eq!(rig.stub_media.calls.load(Ordering::SeqCst), 4);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn speech_first_byte_is_commit_point_and_interrupt_settles_partial() {
    bounded(async {
        let mut rig = Rig::open("audio_speech_commit", Setup::default()).await;
        media_group(&mut rig, "sp", TTS, 2).await;
        locked(&rig.stub_media.speech_scripts).push_back(vec![
            speech_event(json!({ "type": "speech.audio.created" })),
            overloaded(),
        ]);
        locked(&rig.stub_media.speech_scripts).push_back(vec![
            speech_event(json!({ "type": "speech.audio.delta", "audio": "QUJD" })),
            Step::Stall,
        ]);
        let inbound = rig.inbound(speech_body("sp"), &[]);
        let cancel = inbound.cancel.clone();
        let response = rig.pipeline::<SpeechEndpoint>().run(inbound).await.unwrap();
        let mut frames = frames_of(response);
        let first = next_frame(&mut frames).await.unwrap();
        assert!(first.contains("speech.audio.delta"), "{first}");
        assert!(
            !first.contains("created"),
            "the first attempt never reached the commit point"
        );
        assert_eq!(
            rig.stub_media.calls(),
            2,
            "a failure before the first audio byte is retried"
        );
        cancel.cancel();
        assert_eq!(next_frame(&mut frames).await, None);
        for _ in 0..500 {
            if written(&rig).len() >= 2 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        let items = written(&rig);
        assert_eq!(items.len(), 2);
        let partial = items
            .iter()
            .find(|item| basis_of(item) == SettlementBasis::PartialEvidence)
            .expect("the cut stream settles on evidence");
        assert_eq!(evidence_of(partial).reason, PartialReason::ClientCancelled);
        assert_eq!(
            usage_of(partial).service.get(&ServiceUnit::TtsCharacters),
            Some(&Quantity::from_u64(SPEECH_CHARACTERS)),
            "the characters were spoken whatever the client heard"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_finished_speech_stream_settles_on_the_upstream_usage() {
    bounded(async {
        let mut rig = Rig::open("audio_speech_done", Setup::default()).await;
        media_group(&mut rig, "sp", TTS, 1).await;
        locked(&rig.stub_media.speech_scripts).push_back(vec![
            speech_event(json!({ "type": "speech.audio.delta", "audio": "QUJD" })),
            speech_event(json!({ "type": "speech.audio.done", "usage": { "input_tokens": 5, "output_tokens": 9, "total_tokens": 14 } })),
            usage_step(litellm_domain::usage::Usage { input_uncached: 5, audio_out: 9, ..Default::default() }),
        ]);
        let frames = all(frames_of(run::<SpeechEndpoint>(&rig, speech_body("sp")).await.unwrap())).await;
        assert_eq!(frames.len(), 2, "{frames:?}");
        assert!(frames[1].starts_with("event: speech.audio.done\n"));
        settled_operations(&rig, 1).await;
        let items = written(&rig);
        assert_eq!(basis_of(&items[0]), SettlementBasis::Authoritative);
        let usage = usage_of(&items[0]);
        assert_eq!((usage.input_uncached, usage.audio_out), (5, 9));
        assert!(usage.service.is_empty(), "the upstream's own figures replace the character estimate");
        rig.close().await;
    })
    .await;
}
