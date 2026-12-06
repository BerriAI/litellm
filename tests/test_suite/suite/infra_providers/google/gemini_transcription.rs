//! Gemini transcription through the Interactions API (ruling 44): the interaction the reference
//! `litellm/llms/gemini/audio_transcription/transformation.py` sends, the transcript, words and
//! token usage it reads, and the window bound. Doc example
//! (https://ai.google.dev/gemini-api/docs/transcribe), not recorded; served by the parent
//! module's `Upstream`. Live acceptance is debt in `docs/superpowers/live-acceptance-register.md`.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use litellm_infra_providers_google::gemini_transcription::transcription;
use litellm_ports::media::{MediaBody, Staged, StagedFile};
use litellm_ports::provider::{AudioProvider, Upload};
use litellm_protocol::audio;

use super::interactions::joined_gemini;
use super::*;

const TRANSCRIBE: &str = "gemini-3.5-transcribe";

fn file(filename: &str, content_type: Option<&str>, data: &'static [u8]) -> StagedFile {
    StagedFile {
        field: "file".to_owned(),
        filename: Some(filename.to_owned()),
        content_type: content_type.map(str::to_owned),
        data: bytes::Bytes::from_static(data),
        duration_seconds: None,
        dimensions: None,
    }
}

fn staged(fields: Value, files: Vec<StagedFile>) -> Staged<audio::TranscriptionRequest> {
    let mut body = json!({"model": "client"});
    body.as_object_mut()
        .unwrap()
        .extend(fields.as_object().unwrap().clone());
    Staged {
        fields: serde_json::from_value(body).unwrap(),
        files,
    }
}

async fn transcribe(
    target: &Target,
    upload: Upload<audio::TranscriptionRequest>,
) -> Result<(audio::TranscriptionResponse, Usage), UpstreamError> {
    let (view, span, creds) = (target.view(), tracing::Span::none(), api_key());
    match GeminiAdapter::new(deps())
        .transcribe(call(upload, &view, &creds, &span))
        .await?
    {
        Outcome::Complete(response, usage) => Ok((response, usage)),
        Outcome::Stream(_) => panic!("a transcription answers whole"),
    }
}

/// A completed transcription interaction with word annotations. Doc example, not recorded.
fn completed() -> Value {
    json!({
        "id": "int_t1",
        "status": "completed",
        "steps": [{"content": [
            {"type": "text", "text": "hello world", "annotations": [
                {"type": "word_info", "text": "hello", "start_offset": "0.1s", "end_offset": "0.5s", "speaker": "1"},
                {"type": "word_info", "text": "world", "start_offset": "0.6s", "end_offset": "1.2s"},
                {"type": "citation", "text": "ignored"}
            ]},
            {"type": "thought", "text": "not the transcript"}
        ]}],
        "usage": {
            "total_input_tokens": 40,
            "total_output_tokens": 3,
            "total_tokens": 43,
            "input_tokens_by_modality": [
                {"modality": "audio", "tokens": 32},
                {"modality": "text", "tokens": 8}
            ]
        }
    })
}

#[tokio::test]
async fn a_transcription_is_an_interaction_with_the_audio_inline_and_the_language_and_words() {
    let upstream = Upstream::start(Reply::json(200, &completed())).await;
    let target = Target::of(row("gemini", &upstream.base(), TRANSCRIBE, &[]));
    let upload = staged(
        json!({"language": "de", "timestamp_granularities": ["word"], "response_format": "verbose_json"}),
        vec![file("speech.wav", None, b"RIFFdata")],
    )
    .into_upload();
    let (response, usage) = transcribe(&target, upload).await.unwrap();
    assert_eq!(response.text, "hello world");
    assert_eq!(response.duration, Some(1.2));
    let words: Value = serde_json::from_str(response.words.unwrap().get()).unwrap();
    assert_eq!(
        words,
        json!([
            {"word": "hello", "start": 0.1, "end": 0.5, "speaker": "1"},
            {"word": "world", "start": 0.6, "end": 1.2}
        ])
    );
    assert_eq!(response.extra["task"], json!("transcribe"));
    let reported = response.usage.unwrap();
    assert_eq!(
        (
            reported.input_tokens,
            reported.output_tokens,
            reported.total_tokens
        ),
        (Some(40), Some(3), Some(43))
    );
    let details = reported.input_token_details.unwrap();
    assert_eq!(
        (details.audio_tokens, details.text_tokens),
        (Some(32), Some(8))
    );
    assert_eq!(
        (
            usage.audio_in,
            usage.input_uncached,
            usage.output_text,
            usage.usage_source
        ),
        (32, 8, 3, UsageSource::Upstream),
        "audio input is billed at the audio rate"
    );
    let seen = upstream.only_request();
    assert_eq!(
        (seen.method.as_str(), seen.path.as_str()),
        ("POST", "/v1beta/interactions")
    );
    assert_eq!(seen.headers["x-goog-api-key"], API_KEY);
    assert_eq!(seen.headers["api-revision"], "2026-05-20");
    assert_eq!(
        seen.body,
        json!({
            "model": TRANSCRIBE,
            "input": [{"type": "audio", "data": STANDARD.encode(b"RIFFdata"), "mime_type": "audio/wav"}],
            "generation_config": {"transcription_config": {
                "language_codes": ["de-DE"],
                "mode": {"type": "verbatim", "timestamp_granularities": ["word"], "diarization_mode": "speaker"}
            }}
        })
    );
}

#[tokio::test]
async fn a_plain_transcription_sends_no_config_and_takes_the_type_the_upload_names() {
    let upstream = Upstream::start(Reply::json(200, &completed())).await;
    let target = Target::of(row("gemini", &upstream.base(), TRANSCRIBE, &[]));
    let upload = staged(json!({}), vec![file("clip", Some("audio/mpeg"), b"ID3")]).into_upload();
    transcribe(&target, upload).await.unwrap();
    let body = upstream.only_request().body;
    assert!(body.get("generation_config").is_none());
    assert_eq!(body["input"][0]["mime_type"], json!("audio/mpeg"));
}

#[tokio::test]
async fn a_transcription_refuses_what_it_cannot_express_before_sending() {
    let upstream = Upstream::start(Reply::json(200, &completed())).await;
    let target = Target::of(row("gemini", &upstream.base(), TRANSCRIBE, &[]));
    let wav = || file("a.wav", None, b"RIFF");
    let cases = [
        staged(json!({"stream": true}), vec![wav()]),
        staged(json!({"prompt": "names"}), vec![wav()]),
        staged(json!({"temperature": 0.2}), vec![wav()]),
        staged(json!({"response_format": "diarized_json"}), vec![wav()]),
        staged(json!({}), vec![wav(), wav()]),
        staged(json!({}), vec![file("notes.txt", Some("text/plain"), b"x")]),
        staged(json!({}), vec![file("a.wav", None, b"")]),
    ];
    for case in cases {
        let error = transcribe(&target, case.into_upload()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false)
        );
    }
    let chat_model = Target::gemini(&upstream.base());
    let error = transcribe(&chat_model, staged(json!({}), vec![wav()]).into_upload())
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert_eq!(upstream.requests(), 0);
}

#[test]
fn an_interaction_that_did_not_complete_or_reports_no_usage_is_unreadable() {
    let mut running = completed();
    running["status"] = json!("in_progress");
    let mut bare = completed();
    bare.as_object_mut().unwrap().remove("usage");
    for answer in [running, bare] {
        let error = transcription(answer.to_string().as_bytes()).unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "never settled at zero"
        );
    }
}

fn frozen_transcription() -> FrozenRequest {
    FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Media(MediaBody::Transcription(staged(
            json!({}),
            vec![file("a.wav", None, b"RIFF")],
        ))),
        raw: bytes::Bytes::new(),
        input_tokens: None,
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    }
}

#[test]
fn the_transcription_bound_is_the_input_window_and_the_output_limit_of_the_model() {
    let gemini = joined_gemini();
    let target = Target::of(row("gemini", "http://127.0.0.1:1", TRANSCRIBE, &[]));
    let bound = gemini
        .bound
        .bound(&target.view(), &frozen_transcription(), &price())
        .unwrap();
    assert_eq!(
        bound.amount.amount(),
        "0.589824".parse::<rust_decimal::Decimal>().unwrap(),
        "98,304 input tokens at 2e-6 and 32,768 output tokens at 1.2e-5"
    );
    let chat_model = Target::gemini("http://127.0.0.1:1");
    let error = gemini
        .bound
        .bound(&chat_model.view(), &frozen_transcription(), &price())
        .unwrap_err();
    assert_eq!((error.unit, error.reason), ("media", "protocol_not_served"));
    // Ruling 118: a model with no price is refused for it before the protocol is read.
    let unpriced = Target::of(row(
        "gemini",
        "http://127.0.0.1:1",
        "no-such-model-anywhere",
        &[],
    ));
    let refused = gemini
        .bound
        .bound(&unpriced.view(), &frozen_transcription(), &price())
        .unwrap_err();
    assert_eq!((refused.unit, refused.reason), ("cost", "price_missing"));
    assert!(refused.refused_under_every_scope());
}

#[test]
fn a_transcription_model_declares_transcription_only() {
    let target = Target::of(row("gemini", "http://127.0.0.1:1", TRANSCRIBE, &[]));
    let native: Vec<Protocol> = joined_gemini()
        .bound
        .capabilities(&target.view())
        .native
        .iter()
        .collect();
    assert!(native.contains(&Protocol::Transcription));
    assert!(!native.contains(&Protocol::Chat));
}
