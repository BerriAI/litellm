//! The generic OpenAI-shaped images and audio services of a compat spec (plan P5 Task 9b, design
//! §7.4.2, §8.18.3 A table): the request each port builds from the spec's declared path and auth,
//! the usage it reports, the stream framing and the cost bound per declared unit. The upstream is
//! a recording server whose answers the tests write; event shapes follow the OpenAI API reference
//! (https://platform.openai.com/docs/api-reference/images-streaming and /audio, checked
//! 2026-11-10, doc example, not recorded). Prices come from the real catalog.

use bytes::Bytes;
use futures_util::StreamExt;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::meter::{InputUnit, Meter, OutputUnit};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::ServiceUnit;
use litellm_infra_providers_compat::adapter::CompatAdapter;
use litellm_ports::media::{MediaBody, Staged, StagedFile};
use litellm_ports::provider::{
    AudioProvider, CostBoundProvider, FrozenBody, ImagesProvider, Outcome, ResolvedCredentials,
    StreamItem, Upload, UploadPart, UpstreamError,
};
use litellm_protocol::{audio, images};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::{Value, json};

use super::p5_services::{BASE, adapter, frozen};
use super::wire::{SECRET, Target, call, price};

const IMAGES: &str = "
[services.images_generate]
units = \"count\"
stream = true

[services.images_edit]
units = \"count\"

[services.images_variation]
units = \"count\"
";

const PIXELS: &str = "
[services.images_generate]
units = \"pixels\"

[services.images_edit]
units = \"pixels\"
";

const AUDIO: &str = "
[services.audio_transcription]
units = \"seconds\"
stream = true

[services.audio_speech]
units = \"characters\"
stream = true
";

fn text(id: &str, services: &str) -> String {
    let paths = "[endpoint.paths]\nimage_edits = \"/images/edits\"\nimage_variations = \"/images/variations\"\naudio_transcriptions = \"/audio/transcriptions\"";
    BASE.replace("id = \"mistral\"", &format!("id = \"{id}\""))
        .replace("[endpoint.paths]", paths)
        .replace(
            "format = \"Bearer {key}\"",
            "format = \"Bearer {key}\"\nstatic_headers = { \"X-Source\" = \"litellm\" }",
        )
        + services
}

struct Rig {
    server: RecordingServer,
    target: Target,
    adapter: CompatAdapter,
    creds: ResolvedCredentials,
}

impl Rig {
    async fn new(id: &str, model: &str, services: &str) -> Rig {
        let server = RecordingServer::start().await.unwrap();
        let base = format!("{}/v1", server.base_url());
        let adapter = adapter(&text(id, services));
        let creds = adapter
            .credentials_for(None, &SecretValue::new(SECRET))
            .unwrap();
        Rig {
            target: Target::new(id, &base, model),
            server,
            adapter,
            creds,
        }
    }

    fn bound(&self, body: MediaBody) -> Result<UpperBound, Unboundable> {
        self.adapter.bound(
            &self.target.view(),
            &frozen(FrozenBody::Media(body)),
            &price(),
        )
    }
}

fn file(field: &str, data: &'static [u8]) -> StagedFile {
    StagedFile {
        field: field.to_owned(),
        filename: Some("a.bin".to_owned()),
        content_type: Some("application/octet-stream".to_owned()),
        data: Bytes::from_static(data),
        duration_seconds: None,
        dimensions: None,
    }
}

fn part(field: &str, data: &'static [u8]) -> UploadPart {
    UploadPart {
        field: field.to_owned(),
        filename: Some("a.bin".to_owned()),
        content_type: Some("application/octet-stream".to_owned()),
        body: futures_util::stream::once(std::future::ready(Ok(Bytes::from_static(data)))).boxed(),
    }
}

fn generate(value: Value) -> images::GenerateRequest {
    serde_json::from_value(value).unwrap()
}

fn edit_fields(value: Value) -> images::EditRequest {
    serde_json::from_value(value).unwrap()
}

fn meter(bound: &UpperBound, wanted: impl Fn(&Meter) -> bool) -> Option<Decimal> {
    bound
        .units
        .iter()
        .find(|(meter, _)| wanted(meter))
        .map(|(_, quantity)| quantity.value())
}

fn is_image(meter: &Meter) -> bool {
    matches!(meter, Meter::Output(OutputUnit::Image(_)))
}

fn is_pixel(meter: &Meter) -> bool {
    matches!(meter, Meter::Output(OutputUnit::Pixel))
}

fn is_input_image(meter: &Meter) -> bool {
    matches!(meter, Meter::Input(InputUnit::Image))
}

async fn complete<R: std::fmt::Debug, C>(
    outcome: Result<Outcome<R, C>, UpstreamError>,
) -> (R, litellm_domain::usage::Usage) {
    match outcome.unwrap() {
        Outcome::Complete(response, usage) => (response, usage),
        Outcome::Stream(_) => panic!("a response, not a stream"),
    }
}

#[tokio::test]
async fn images_generate_request_uses_the_declared_path_auth_and_the_deployments_model() {
    let rig = Rig::new("recraft", "recraftv2", IMAGES).await;
    rig.server.queue(Reply::json(
        200,
        &json!({"created": 1, "data": [{"b64_json": "aGk="}]}),
    ));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let request = generate(json!({"model": "group", "prompt": "a cat", "size": "1024x1024"}));
    let (response, _) = complete(
        rig.adapter
            .generate(call(request, &view, &rig.creds, &span))
            .await,
    )
    .await;
    assert_eq!(response.data.len(), 1);
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/images/generations");
    assert_eq!(
        sent.header("authorization"),
        Some(&*format!("Bearer {SECRET}"))
    );
    assert_eq!(sent.header("x-source"), Some("litellm"));
    assert_eq!(sent.header("accept"), Some("application/json"));
    assert_eq!(
        sent.json(),
        json!({"model": "recraftv2", "prompt": "a cat", "size": "1024x1024"})
    );
}

#[tokio::test]
async fn images_generate_bound_uses_declared_units() {
    let rig = Rig::new("recraft", "recraftv2", IMAGES).await;
    let bound = |n: u32| {
        rig.bound(MediaBody::ImageGeneration(generate(json!({
            "model": "recraftv2", "prompt": "p", "n": n, "size": "1024x1024", "quality": "standard"
        }))))
        .unwrap()
    };
    let (one, two) = (bound(1), bound(2));
    assert_eq!(meter(&two, is_image), Some(Decimal::from(2)));
    assert!(one.amount.amount() > Decimal::ZERO);
    assert_eq!(two.amount.amount(), one.amount.amount() * Decimal::from(2));
    let zero = rig
        .bound(MediaBody::ImageGeneration(generate(
            json!({"model": "recraftv2", "prompt": "p", "n": 0, "size": "1024x1024"}),
        )))
        .unwrap();
    assert_eq!(meter(&zero, is_image), Some(Decimal::ONE));

    let pixels = Rig::new("nscale", "black-forest-labs/FLUX.1-schnell", PIXELS).await;
    let sized = pixels
        .bound(MediaBody::ImageGeneration(generate(
            json!({"model": "m", "prompt": "p", "n": 2, "size": "512x256"}),
        )))
        .unwrap();
    assert_eq!(meter(&sized, is_pixel), Some(Decimal::from(2 * 512 * 256)));
    let open = pixels.bound(MediaBody::ImageGeneration(generate(
        json!({"model": "m", "prompt": "p", "size": "auto"}),
    )));
    assert_eq!(
        open.err(),
        Some(Unboundable {
            unit: "image_out_pixels",
            reason: "missing_input"
        })
    );
}

#[tokio::test]
async fn images_edit_counts_input_images_into_image_in_count() {
    let rig = Rig::new("bedrock", "amazon.titan-image-generator-v2:0", IMAGES).await;
    let staged = Staged {
        fields: edit_fields(
            json!({"model": "m", "prompt": "p", "size": "1024x1024", "quality": "standard"}),
        ),
        files: vec![
            file("image[]", b"one"),
            file("image[]", b"two"),
            file("mask", b"m"),
        ],
    };
    let bound = rig.bound(MediaBody::ImageEdit(staged)).unwrap();
    assert_eq!(meter(&bound, is_input_image), Some(Decimal::from(3)));
    assert_eq!(meter(&bound, is_image), Some(Decimal::ONE));

    rig.server.queue(Reply::json(
        200,
        &json!({"data": [{"b64_json": "aA=="}, {"b64_json": "bB=="}]}),
    ));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let upload = Upload {
        fields: edit_fields(json!({"model": "m", "prompt": "p", "n": 2})),
        files: vec![
            part("image[]", b"one"),
            part("image[]", b"two"),
            part("mask", b"m"),
        ],
    };
    let (_, usage) = complete(
        rig.adapter
            .edit(call(upload, &view, &rig.creds, &span))
            .await,
    )
    .await;
    assert_eq!(
        usage
            .service
            .get(&ServiceUnit::ImageInCount)
            .map(|q| q.value()),
        Some(Decimal::from(2)),
        "the mask is not an input image"
    );
    let produced: Decimal = usage
        .service
        .iter()
        .filter(|(unit, _)| matches!(unit, ServiceUnit::ImageCount { .. }))
        .map(|(_, quantity)| quantity.value())
        .sum();
    assert_eq!(produced, Decimal::from(2));
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/images/edits");
    assert!(
        sent.header("content-type")
            .is_some_and(|ct| ct.starts_with("multipart/form-data; boundary=litellm-"))
    );
}

#[tokio::test]
async fn an_edit_with_only_a_mask_is_refused_before_anything_is_sent() {
    let rig = Rig::new("bedrock", "amazon.titan-image-generator-v2:0", IMAGES).await;
    let span = tracing::Span::none();
    let view = rig.target.view();
    let upload = Upload {
        fields: edit_fields(json!({"model": "m", "prompt": "p"})),
        files: vec![part("mask", b"m")],
    };
    let Err(error) = rig
        .adapter
        .edit(call(upload, &view, &rig.creds, &span))
        .await
    else {
        panic!("refused");
    };
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn image_output_pixels_are_width_times_height_times_count() {
    let rig = Rig::new("nscale", "black-forest-labs/FLUX.1-schnell", PIXELS).await;
    let span = tracing::Span::none();
    let view = rig.target.view();
    let pixels = |usage: &litellm_domain::usage::Usage| {
        usage
            .service
            .get(&ServiceUnit::ImageOutPixels)
            .map(|q| q.value())
    };
    rig.server.queue(Reply::json(
        200,
        &json!({"data": [{"b64_json": "a"}, {"b64_json": "b"}, {"b64_json": "c"}], "size": "512x256"}),
    ));
    let request = generate(json!({"model": "m", "prompt": "p", "n": 3, "size": "1024x1024"}));
    let (_, usage) = complete(
        rig.adapter
            .generate(call(request, &view, &rig.creds, &span))
            .await,
    )
    .await;
    assert_eq!(pixels(&usage), Some(Decimal::from(3 * 512 * 256)));

    rig.server.queue(Reply::json(
        200,
        &json!({"data": [{"b64_json": "a"}, {"b64_json": "b"}]}),
    ));
    let request = generate(json!({"model": "m", "prompt": "p", "n": 2, "size": "640x480"}));
    let (_, usage) = complete(
        rig.adapter
            .generate(call(request, &view, &rig.creds, &span))
            .await,
    )
    .await;
    assert_eq!(pixels(&usage), Some(Decimal::from(2 * 640 * 480)));

    rig.server
        .queue(Reply::json(200, &json!({"data": [{"b64_json": "a"}]})));
    let request = generate(json!({"model": "m", "prompt": "p", "size": "auto"}));
    let (_, usage) = complete(
        rig.adapter
            .generate(call(request, &view, &rig.creds, &span))
            .await,
    )
    .await;
    assert!(usage.service.is_empty(), "no size, nothing to meter by");
}

#[tokio::test]
async fn image_tokens_reported_by_the_upstream_are_the_usage() {
    let rig = Rig::new("recraft", "recraftv2", IMAGES).await;
    rig.server.queue(Reply::json(
        200,
        &json!({"data": [{"b64_json": "a"}], "usage": {"input_tokens": 9, "output_tokens": 200,
            "input_tokens_details": {"text_tokens": 9}}}),
    ));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let request = generate(json!({"model": "m", "prompt": "p"}));
    let (_, usage) = complete(
        rig.adapter
            .generate(call(request, &view, &rig.creds, &span))
            .await,
    )
    .await;
    assert_eq!((usage.input_uncached, usage.image_out), (9, 200));
    assert!(usage.service.is_empty());
}

#[tokio::test]
async fn variation_takes_exactly_one_image() {
    let rig = Rig::new("recraft", "recraftv2", IMAGES).await;
    let span = tracing::Span::none();
    let view = rig.target.view();
    let upload = Upload {
        fields: serde_json::from_value(json!({})).unwrap(),
        files: vec![part("image", b"a"), part("image", b"b")],
    };
    let Err(error) = rig
        .adapter
        .variation(call(upload, &view, &rig.creds, &span))
        .await
    else {
        panic!("refused");
    };
    assert_eq!(error.class, UpstreamErrorClass::BadRequest);
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn a_streamed_request_to_a_service_that_does_not_stream_is_refused() {
    let rig = Rig::new("recraft", "recraftv2", IMAGES).await;
    let span = tracing::Span::none();
    let view = rig.target.view();
    let staged = Upload {
        fields: edit_fields(json!({"model": "m", "prompt": "p", "stream": true})),
        files: vec![part("image", b"a")],
    };
    let Err(error) = rig
        .adapter
        .edit(call(staged, &view, &rig.creds, &span))
        .await
    else {
        panic!("refused");
    };
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn images_generate_stream_ends_with_the_completed_events_usage() {
    let rig = Rig::new("recraft", "recraftv2", IMAGES).await;
    let partial = json!({"type": "image_generation.partial_image", "partial_image_index": 0, "b64_json": "AA=="});
    let completed = json!({"type": "image_generation.completed", "b64_json": "BB==",
        "usage": {"input_tokens": 7, "output_tokens": 100, "input_tokens_details": {"text_tokens": 7}}});
    rig.server
        .queue(Reply::sse(&[&partial.to_string(), &completed.to_string()]));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let request = generate(json!({"model": "m", "prompt": "p", "stream": true}));
    let Outcome::Stream(items) = rig
        .adapter
        .generate(call(request, &view, &rig.creds, &span))
        .await
        .unwrap()
    else {
        panic!("a stream");
    };
    let items: Vec<_> = items.collect().await;
    assert_eq!(items.len(), 3);
    let Some(Ok(StreamItem::Usage(usage))) = items.last() else {
        panic!("the usage ends the stream");
    };
    assert_eq!((usage.input_uncached, usage.image_out), (7, 100));
    assert_eq!(
        rig.server.requests()[0].header("accept"),
        Some("text/event-stream")
    );
}

fn voxtral() -> (&'static str, &'static str) {
    ("mistral", "voxtral-mini-latest")
}

fn transcription(value: Value) -> audio::TranscriptionRequest {
    serde_json::from_value(value).unwrap()
}

#[tokio::test]
async fn transcription_is_one_multipart_with_the_fields_and_the_file() {
    let (id, model) = voxtral();
    let rig = Rig::new(id, model, AUDIO).await;
    rig.server.queue(Reply::json(
        200,
        &json!({"text": "hello", "usage": {"type": "duration", "seconds": 3.5}}),
    ));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let upload = Upload {
        fields: transcription(json!({"model": "group", "language": "en"})),
        files: vec![part("file", b"RIFFdata")],
    };
    let (response, usage) = complete(
        rig.adapter
            .transcribe(call(upload, &view, &rig.creds, &span))
            .await,
    )
    .await;
    assert_eq!(response.text, "hello");
    assert_eq!(
        usage
            .service
            .get(&ServiceUnit::AudioInSeconds)
            .map(|q| q.value()),
        Some(Decimal::new(35, 1))
    );
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/audio/transcriptions");
    let body = sent.text();
    assert!(
        body.contains(&format!("name=\"model\"\r\n\r\n{model}\r\n")),
        "{body}"
    );
    assert!(body.contains("name=\"language\"\r\n\r\nen\r\n"), "{body}");
    assert!(body.contains("name=\"file\"; filename=\"a.bin\""), "{body}");
    assert!(body.contains("RIFFdata"));
    assert!(body.ends_with("--\r\n"), "the form is closed: {body}");
}

#[tokio::test]
async fn transcription_without_usage_is_metered_by_the_declared_duration() {
    let (id, model) = voxtral();
    let rig = Rig::new(id, model, AUDIO).await;
    rig.server
        .queue(Reply::json(200, &json!({"text": "hi", "duration": 12.25})));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let upload = Upload {
        fields: transcription(json!({"model": "m"})),
        files: vec![part("file", b"x")],
    };
    let (_, usage) = complete(
        rig.adapter
            .transcribe(call(upload, &view, &rig.creds, &span))
            .await,
    )
    .await;
    assert_eq!(
        usage
            .service
            .get(&ServiceUnit::AudioInSeconds)
            .map(|q| q.value()),
        Some(Decimal::new(1225, 2))
    );

    rig.server.queue(Reply::json(200, &json!({"text": "hi"})));
    let upload = Upload {
        fields: transcription(json!({"model": "m"})),
        files: vec![part("file", b"x")],
    };
    let (_, usage) = complete(
        rig.adapter
            .transcribe(call(upload, &view, &rig.creds, &span))
            .await,
    )
    .await;
    assert!(
        usage.service.is_empty(),
        "the endpoint estimates from the file"
    );
}

#[tokio::test]
async fn transcription_bound_is_the_header_duration_else_the_bytes() {
    let (id, model) = voxtral();
    let rig = Rig::new(id, model, AUDIO).await;
    let staged = |duration: Option<Decimal>, data: &'static [u8]| {
        let mut audio = file("file", data);
        audio.duration_seconds = duration;
        MediaBody::Transcription(Staged {
            fields: transcription(json!({"model": "m"})),
            files: vec![audio],
        })
    };
    let seconds = |bound: &UpperBound| {
        meter(bound, |m| {
            matches!(m, Meter::Input(InputUnit::Second | InputUnit::AudioSecond))
        })
    };
    let header = rig.bound(staged(Some(Decimal::from(60)), b"tiny")).unwrap();
    assert_eq!(seconds(&header), Some(Decimal::from(60)));
    let bytes = rig.bound(staged(None, &[0u8; 8000])).unwrap();
    assert_eq!(seconds(&bytes), Some(Decimal::from(8)));
}

#[tokio::test]
async fn units_without_a_bound_rule_fail_closed() {
    let tokens = text(
        "mistral",
        "\n[services.audio_transcription]\nunits = \"tokens\"\n",
    );
    let rig = Rig::new("mistral", "voxtral-mini-latest", "").await;
    let adapter = adapter(&tokens);
    let staged = MediaBody::Transcription(Staged {
        fields: transcription(json!({"model": "m"})),
        files: vec![file("file", b"x")],
    });
    let view = rig.target.view();
    let refused = adapter.bound(&view, &frozen(FrozenBody::Media(staged)), &price());
    assert_eq!(
        refused.err(),
        Some(Unboundable {
            unit: "audio_transcription",
            reason: "units_not_bounded"
        })
    );
    let seconds = text(
        "mistral",
        "\n[services.audio_speech]\nunits = \"seconds\"\n",
    );
    let speech =
        serde_json::from_value(json!({"model": "m", "input": "hi", "voice": "alloy"})).unwrap();
    let refused = self::adapter(&seconds).bound(
        &view,
        &frozen(FrozenBody::Media(MediaBody::Speech(speech))),
        &price(),
    );
    assert_eq!(
        refused.err(),
        Some(Unboundable {
            unit: "audio_speech",
            reason: "units_not_bounded"
        })
    );
}

#[tokio::test]
async fn speech_response_is_returned_whole_and_priced_by_characters() {
    let rig = Rig::new("mistral", "voxtral-mini-tts-2603", AUDIO).await;
    let request: audio::SpeechRequest =
        serde_json::from_value(json!({"model": "g", "input": "hello", "voice": "alloy"})).unwrap();
    let bound = rig.bound(MediaBody::Speech(request.clone())).unwrap();
    assert_eq!(
        meter(&bound, |m| matches!(
            m,
            Meter::Input(InputUnit::Character) | Meter::Output(OutputUnit::Character)
        )),
        Some(Decimal::from(5))
    );
    rig.server
        .queue(Reply::bytes("audio/mpeg", b"ID3-audio-bytes"));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let (audio, _) = complete(
        rig.adapter
            .speech(call(request, &view, &rig.creds, &span))
            .await,
    )
    .await;
    assert_eq!(&audio[..], b"ID3-audio-bytes");
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/audio/speech");
    assert_eq!(sent.header("accept"), Some("*/*"));
    assert_eq!(sent.json()["model"], "voxtral-mini-tts-2603");
}

#[tokio::test]
async fn speech_stream_commits_at_the_first_event_and_ends_with_the_usage() {
    let rig = Rig::new("mistral", "voxtral-mini-tts-2603", AUDIO).await;
    let delta = json!({"type": "speech.audio.delta", "audio": "AAEC"});
    let done = json!({"type": "speech.audio.done", "usage": {"input_tokens": 5, "output_tokens": 40, "total_tokens": 45}});
    rig.server
        .queue(Reply::sse(&[&delta.to_string(), &done.to_string()]));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let request: audio::SpeechRequest = serde_json::from_value(
        json!({"model": "g", "input": "hello", "voice": "alloy", "stream_format": "sse"}),
    )
    .unwrap();
    let Outcome::Stream(items) = rig
        .adapter
        .speech(call(request, &view, &rig.creds, &span))
        .await
        .unwrap()
    else {
        panic!("a stream");
    };
    let items: Vec<_> = items.collect().await;
    assert_eq!(items.len(), 3);
    let Some(Ok(StreamItem::Usage(usage))) = items.last() else {
        panic!("the usage ends the stream");
    };
    assert_eq!((usage.input_uncached, usage.audio_out), (5, 40));
}

#[tokio::test]
async fn an_oversized_service_response_is_cut_and_fails() {
    let rig = Rig::new("mistral", "voxtral-mini-tts-2603", AUDIO).await;
    let limit = litellm_infra_providers_core::adapter::MAX_RESPONSE_BYTES;
    rig.server
        .queue(Reply::bytes("audio/mpeg", &vec![0u8; limit + 1]));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let request: audio::SpeechRequest =
        serde_json::from_value(json!({"model": "g", "input": "hello", "voice": "alloy"})).unwrap();
    let Err(error) = rig
        .adapter
        .speech(call(request, &view, &rig.creds, &span))
        .await
    else {
        panic!("the body is over the cap");
    };
    assert!(error.sent);
    assert_eq!(error.class, UpstreamErrorClass::Server);
}

#[tokio::test]
async fn a_natively_served_service_is_refused_and_unbounded() {
    let native = text(
        "mistral",
        "\n[services.audio_speech]\nunits = \"characters\"\nnative = \"x\"\n",
    )
    .replace("trust = \"unverified\"", "trust = \"builtin\"");
    let server = RecordingServer::start().await.unwrap();
    let target = Target::new(
        "mistral",
        &format!("{}/v1", server.base_url()),
        "voxtral-mini-tts-2603",
    );
    let adapter = adapter(&native);
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    let view = target.view();
    let span = tracing::Span::none();
    let request: audio::SpeechRequest =
        serde_json::from_value(json!({"model": "g", "input": "hello", "voice": "alloy"})).unwrap();
    let Err(error) = adapter
        .speech(call(request.clone(), &view, &creds, &span))
        .await
    else {
        panic!("no native implementation is registered");
    };
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, false)
    );
    assert!(server.requests().is_empty());
    let bound = adapter.bound(
        &view,
        &frozen(FrozenBody::Media(MediaBody::Speech(request))),
        &price(),
    );
    assert_eq!(
        bound.err(),
        Some(Unboundable {
            unit: "audio_speech",
            reason: "no_evidence"
        })
    );
}

#[tokio::test]
async fn a_file_part_the_service_does_not_take_is_refused_before_anything_is_sent() {
    let (id, model) = voxtral();
    let rig = Rig::new(id, model, AUDIO).await;
    let span = tracing::Span::none();
    let view = rig.target.view();
    let upload = Upload {
        fields: transcription(json!({"model": "m"})),
        files: vec![part("secrets", b"x")],
    };
    let Err(error) = rig
        .adapter
        .transcribe(call(upload, &view, &rig.creds, &span))
        .await
    else {
        panic!("refused");
    };
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert!(rig.server.requests().is_empty());
}
