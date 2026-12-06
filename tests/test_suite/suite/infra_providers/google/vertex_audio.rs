//! vertex_ai speech (user ruling 2026-12-04, design §7.4.2 E-P5T22-3): text to speech through
//! Cloud Text-to-Speech `v1/text:synthesize`, transcription through Speech-to-Text v2
//! `recognizers/_:recognize`, the hosts the access token may reach, the admission bound by input
//! characters and audio seconds, and the character-priced chat models. The upstream is the
//! `Upstream` of the parent module (narrow D2 exception); the bodies follow the Python reference
//! (`litellm/llms/vertex_ai/{text_to_speech,audio_transcription}`) and the Google REST pages
//! (https://cloud.google.com/text-to-speech/docs/reference/rest/v1/text/synthesize,
//! https://cloud.google.com/speech-to-text/v2/docs/reference/rest/v2/projects.locations.recognizers/recognize),
//! doc example, not recorded; the live facts are in live register 40.

use bytes::Bytes;
use litellm_domain::usage::ServiceUnit;
use litellm_infra_providers_google::audio::{
    is_speech_endpoint, recognize_body, recognize_url, synthesize_url, synthesized_audio,
    transcription,
};
use litellm_ports::media::{MediaBody, Staged, StagedFile};
use litellm_ports::provider::{AudioProvider, Upload, UploadPart};
use litellm_protocol::audio;
use rust_decimal::Decimal;

use super::p5_s5a::{InlinePrices, media_bound};
use super::*;

const TTS_MODEL: &str = "chirp";
const STT_MODEL: &str = "chirp_2";
const SYNTHESIZE_PATH: &str = "/v1/text:synthesize";
const RECOGNIZE_PATH: &str = "/v2/projects/proj-1/locations/us-central1/recognizers/_:recognize";
/// `RIFFdata` in base64.
const AUDIO_B64: &str = "UklGRmRhdGE=";

fn dec(text: &str) -> Decimal {
    text.parse().unwrap()
}

fn speech_request(fields: Value) -> audio::SpeechRequest {
    let mut body = json!({"model": "client", "input": "Hello world", "voice": "alloy"});
    for (name, value) in fields.as_object().unwrap() {
        body[name] = value.clone();
    }
    serde_json::from_value(body).unwrap()
}

async fn speech(
    target: &Target,
    request: audio::SpeechRequest,
) -> Result<(Bytes, Usage), UpstreamError> {
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    match VertexAdapter::new(deps())
        .speech(call(request, &view, &creds, &span))
        .await?
    {
        Outcome::Complete(audio, usage) => Ok((audio, usage)),
        Outcome::Stream(_) => panic!("speech answers with one body"),
    }
}

fn audio_part(field: &str, data: &'static [u8]) -> UploadPart {
    UploadPart {
        field: field.to_owned(),
        filename: Some("a.wav".to_owned()),
        content_type: None,
        body: futures_util::stream::once(std::future::ready(Ok(Bytes::from_static(data)))).boxed(),
    }
}

fn upload(fields: Value, parts: Vec<UploadPart>) -> Upload<audio::TranscriptionRequest> {
    Upload {
        fields: serde_json::from_value(fields).unwrap(),
        files: parts,
    }
}

async fn transcribe(
    target: &Target,
    request: Upload<audio::TranscriptionRequest>,
) -> Result<(audio::TranscriptionResponse, Usage), UpstreamError> {
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    match VertexAdapter::new(deps())
        .transcribe(call(request, &view, &creds, &span))
        .await?
    {
        Outcome::Complete(response, usage) => Ok((response, usage)),
        Outcome::Stream(_) => panic!("transcription answers with one body"),
    }
}

fn recognized(duration: Option<&str>) -> Value {
    let mut answer = json!({
        "results": [
            {"alternatives": [{"transcript": "hello", "confidence": 0.9}, {"transcript": "yellow"}],
             "languageCode": "en-us"},
            {"alternatives": [{"transcript": ""}]},
            {"alternatives": [{"transcript": "world"}]}
        ]
    });
    if let Some(duration) = duration {
        answer["metadata"] = json!({"totalBilledDuration": duration});
    }
    answer
}

fn unsent(error: &UpstreamError) -> (UpstreamErrorClass, bool) {
    (error.class, error.sent)
}

fn header<'a>(request: &'a Captured, name: &str) -> &'a str {
    request.headers[name].to_str().unwrap()
}

#[tokio::test]
async fn speech_posts_text_voice_and_encoding_with_the_token_and_the_user_project() {
    let upstream = Upstream::start(Reply::json(200, &json!({"audioContent": AUDIO_B64}))).await;
    let target = Target::vertex(&upstream.base(), TTS_MODEL, &[]);
    let (audio, usage) = speech(
        &target,
        speech_request(json!({"response_format": "mp3", "speed": 1.5})),
    )
    .await
    .unwrap();
    assert_eq!(audio, Bytes::from_static(b"RIFFdata"));
    let request = upstream.only_request();
    assert_eq!(
        (request.method.as_str(), request.path.as_str()),
        ("POST", SYNTHESIZE_PATH)
    );
    assert_eq!(header(&request, "authorization"), format!("Bearer {TOKEN}"));
    assert_eq!(header(&request, "x-goog-user-project"), "proj-1");
    assert_eq!(
        request.body,
        json!({
            "input": {"text": "Hello world"},
            "voice": {"languageCode": "en-US", "name": "en-US-Studio-O"},
            "audioConfig": {"audioEncoding": "MP3", "speakingRate": 1.5}
        })
    );
    assert_eq!(
        usage.service.get(&ServiceUnit::TtsCharacters),
        Some(&Quantity::from_u64(11)),
        "billed by the input characters"
    );
    assert_eq!(
        (usage.requests, usage.usage_source),
        (1, UsageSource::Estimated)
    );
}

#[tokio::test]
async fn speech_sends_ssml_as_ssml_and_a_voice_object_with_only_its_language_and_name() {
    let upstream = Upstream::start(Reply::json(200, &json!({"audioContent": AUDIO_B64}))).await;
    let target = Target::vertex(&upstream.base(), TTS_MODEL, &[]);
    speech(
        &target,
        speech_request(json!({
            "input": "<speak>Hi</speak>",
            "voice": {"languageCode": "de-DE", "name": "de-DE-Wavenet-A"}
        })),
    )
    .await
    .unwrap();
    speech(
        &target,
        speech_request(json!({"voice": null, "input": "Grüße"})),
    )
    .await
    .unwrap();
    speech(&target, speech_request(json!({"voice": "en-GB-Neural2-B"})))
        .await
        .unwrap();
    let seen = upstream
        .seen
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    assert_eq!(seen[0].body["input"], json!({"ssml": "<speak>Hi</speak>"}));
    assert_eq!(
        seen[0].body["voice"],
        json!({"languageCode": "de-DE", "name": "de-DE-Wavenet-A"})
    );
    assert_eq!(
        seen[0].body["audioConfig"],
        json!({"audioEncoding": "LINEAR16", "speakingRate": 1.0}),
        "the defaults"
    );
    assert_eq!(
        seen[1].body["voice"],
        json!({"languageCode": "en-US", "name": "en-US-Studio-O"})
    );
    assert_eq!(
        seen[2].body["voice"],
        json!({"languageCode": "en-GB", "name": "en-GB-Neural2-B"})
    );
}

#[tokio::test]
async fn speech_refuses_what_it_cannot_express_before_anything_is_sent() {
    let upstream = Upstream::start(Reply::json(200, &json!({"audioContent": AUDIO_B64}))).await;
    let target = Target::vertex(&upstream.base(), TTS_MODEL, &[]);
    for fields in [
        json!({"voice": {"languageCode": "en-US", "customVoice": {"model": "m"}}}),
        json!({"voice": {"name": "en-US-Studio-O"}}),
        json!({"voice": {"languageCode": "en US"}}),
        json!({"voice": "en-US Studio"}),
        json!({"voice": 7}),
        json!({"response_format": "aiff"}),
        json!({"speed": 4.5}),
        json!({"speed": 0.2}),
        json!({"stream_format": "sse"}),
        json!({"instructions": "whisper"}),
        json!({"input": ""}),
        json!({"effects_profile_id": ["x"]}),
    ] {
        let error = speech(&target, speech_request(fields.clone()))
            .await
            .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{fields}"
        );
    }
    assert_eq!(upstream.requests(), 0);
}

#[test]
fn a_synthesize_answer_without_decodable_audio_is_malformed() {
    assert_eq!(
        synthesized_audio(json!({"audioContent": AUDIO_B64}).to_string().as_bytes()).unwrap(),
        Bytes::from_static(b"RIFFdata")
    );
    for answer in [
        json!({}),
        json!({"audioContent": ""}),
        json!({"audioContent": "@@not base64@@"}),
        json!({"audioContent": 5}),
    ] {
        let error = synthesized_audio(answer.to_string().as_bytes()).unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{answer}"
        );
    }
}

#[tokio::test]
async fn transcription_posts_the_recognizer_body_and_settles_the_billed_seconds() {
    let upstream = Upstream::start(Reply::json(200, &recognized(Some("7.500s")))).await;
    let target = Target::vertex(&upstream.base(), STT_MODEL, &[]);
    let (response, usage) = transcribe(
        &target,
        upload(
            json!({"model": "client", "language": "en"}),
            vec![audio_part("file", b"abc")],
        ),
    )
    .await
    .unwrap();
    let request = upstream.only_request();
    assert_eq!(
        (request.method.as_str(), request.path.as_str()),
        ("POST", RECOGNIZE_PATH)
    );
    assert_eq!(header(&request, "authorization"), format!("Bearer {TOKEN}"));
    assert_eq!(header(&request, "x-goog-user-project"), "proj-1");
    assert_eq!(
        request.body,
        json!({
            "config": {
                "model": "chirp_2",
                "languageCodes": ["en-US"],
                "features": {"enableAutomaticPunctuation": true},
                "autoDecodingConfig": {}
            },
            "content": "YWJj"
        })
    );
    assert_eq!(response.text, "hello world");
    assert_eq!(response.duration, Some(7.5));
    assert_eq!(response.extra.get("language"), Some(&json!("en-us")));
    assert_eq!(response.extra.get("task"), Some(&json!("transcribe")));
    assert_eq!(
        usage.service.get(&ServiceUnit::AudioInSeconds),
        Some(&Quantity::new(dec("7.5")).unwrap())
    );
    assert_eq!(
        (usage.requests, usage.usage_source),
        (1, UsageSource::Upstream)
    );
}

#[test]
fn a_recognize_answer_without_a_billed_duration_settles_as_an_estimate() {
    let (response, usage) = transcription(recognized(None).to_string().as_bytes()).unwrap();
    assert_eq!(response.text, "hello world");
    assert_eq!(response.duration, None);
    assert!(
        usage.service.is_empty(),
        "the gateway estimates the seconds"
    );
    assert_eq!(usage.usage_source, UsageSource::Estimated);
    let (whole, usage) = transcription(recognized(Some("12s")).to_string().as_bytes()).unwrap();
    assert_eq!(whole.duration, Some(12.0));
    assert_eq!(
        usage.service.get(&ServiceUnit::AudioInSeconds),
        Some(&Quantity::from_u64(12))
    );
    let (empty, _) = transcription(json!({}).to_string().as_bytes()).unwrap();
    assert_eq!(empty.text, "");
}

#[test]
fn a_billed_duration_that_is_not_a_protobuf_duration_is_malformed() {
    for duration in [
        "7.5", "s", "1e3s", "-1s", "1.s", ".5s", "7.5ms", "0x10s", " 7s",
    ] {
        let error = transcription(recognized(Some(duration)).to_string().as_bytes()).unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{duration}"
        );
    }
}

#[test]
fn a_recognize_body_without_a_language_asks_for_automatic_detection() {
    let body = recognize_body("chirp_3", None, b"abc");
    assert_eq!(body["config"]["languageCodes"], json!(["auto"]));
    assert_eq!(body["config"]["model"], json!("chirp_3"));
    let empty = recognize_body("chirp_3", Some(""), b"abc");
    assert_eq!(empty["config"]["languageCodes"], json!(["auto"]));
    let tagged = recognize_body("chirp_3", Some("fr-CA"), b"abc");
    assert_eq!(tagged["config"]["languageCodes"], json!(["fr-CA"]));
}

#[tokio::test]
async fn transcription_refuses_a_stream_an_unsupported_field_and_a_bad_file_before_sending() {
    let upstream = Upstream::start(Reply::json(200, &recognized(Some("1s")))).await;
    let target = Target::vertex(&upstream.base(), STT_MODEL, &[]);
    for (fields, parts) in [
        (
            json!({"model": "client", "stream": true}),
            vec![audio_part("file", b"abc")],
        ),
        (
            json!({"model": "client", "prompt": "names"}),
            vec![audio_part("file", b"abc")],
        ),
        (
            json!({"model": "client", "response_format": "srt"}),
            vec![audio_part("file", b"abc")],
        ),
        (json!({"model": "client"}), vec![]),
        (json!({"model": "client"}), vec![audio_part("file", b"")]),
        (
            json!({"model": "client"}),
            vec![audio_part("file", b"a"), audio_part("file", b"b")],
        ),
        (json!({"model": "client"}), vec![audio_part("image", b"a")]),
    ] {
        let error = transcribe(&target, upload(fields.clone(), parts))
            .await
            .unwrap_err();
        assert_eq!(
            unsent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{fields}"
        );
    }
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn under_the_drop_policy_an_unsupported_field_and_format_are_left_out() {
    let upstream = Upstream::start(Reply::json(200, &recognized(Some("1s")))).await;
    let mut target = Target::vertex(&upstream.base(), STT_MODEL, &[]);
    target.row.params.unsupported_params = UnsupportedPolicy::Drop;
    let (response, _) = transcribe(
        &target,
        upload(
            json!({"model": "client", "prompt": "names", "response_format": "srt", "temperature": 0.2}),
            vec![audio_part("file", b"abc")],
        ),
    )
    .await
    .unwrap();
    assert_eq!(response.text, "hello world");
    let body = upstream.only_request().body;
    assert_eq!(
        body.as_object().unwrap().keys().collect::<Vec<_>>(),
        vec!["config", "content"]
    );
    assert_eq!(
        body["config"]
            .as_object()
            .unwrap()
            .keys()
            .collect::<Vec<_>>(),
        vec!["autoDecodingConfig", "features", "languageCodes", "model"]
    );
}

#[tokio::test]
async fn translation_is_refused_before_anything_is_sent() {
    let upstream = Upstream::start(Reply::json(200, &recognized(Some("1s")))).await;
    let target = Target::vertex(&upstream.base(), STT_MODEL, &[]);
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    let request = Upload {
        fields: serde_json::from_value(json!({"model": "client"})).unwrap(),
        files: vec![audio_part("file", b"abc")],
    };
    let error = VertexAdapter::new(deps())
        .translate(call(request, &view, &creds, &span))
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    assert_eq!(upstream.requests(), 0);
}

#[test]
fn the_speech_hosts_are_derived_from_a_vertex_endpoint_and_a_proxy_base_is_kept() {
    let vertex = Url::parse("https://us-central1-aiplatform.googleapis.com").unwrap();
    assert_eq!(
        synthesize_url(&vertex).unwrap().as_str(),
        "https://texttospeech.googleapis.com/v1/text:synthesize"
    );
    let tts = Url::parse("https://texttospeech.googleapis.com").unwrap();
    assert_eq!(
        synthesize_url(&tts).unwrap().as_str(),
        "https://texttospeech.googleapis.com/v1/text:synthesize"
    );
    let regional = Target::vertex(
        "https://us-central1-aiplatform.googleapis.com",
        STT_MODEL,
        &[],
    );
    assert_eq!(
        recognize_url(&regional.view()).unwrap().as_str(),
        format!("https://us-central1-speech.googleapis.com{RECOGNIZE_PATH}")
    );
    let global = Target::vertex(
        "https://aiplatform.googleapis.com",
        STT_MODEL,
        &[("location", "global")],
    );
    assert_eq!(
        recognize_url(&global.view()).unwrap().as_str(),
        "https://speech.googleapis.com/v2/projects/proj-1/locations/global/recognizers/_:recognize"
    );
    let proxy = Target::vertex("http://127.0.0.1:9", STT_MODEL, &[]);
    assert_eq!(
        recognize_url(&proxy.view()).unwrap().as_str(),
        format!("http://127.0.0.1:9{RECOGNIZE_PATH}")
    );
    let proxy_tts = Url::parse("http://127.0.0.1:9").unwrap();
    assert_eq!(
        synthesize_url(&proxy_tts).unwrap().as_str(),
        format!("http://127.0.0.1:9{SYNTHESIZE_PATH}")
    );
}

#[test]
fn only_google_speech_hosts_over_https_count_as_speech_endpoints() {
    for allowed in [
        "https://texttospeech.googleapis.com",
        "https://speech.googleapis.com",
        "https://europe-west4-speech.googleapis.com",
        "https://us-speech.googleapis.com/v2",
    ] {
        assert!(
            is_speech_endpoint(&Url::parse(allowed).unwrap()),
            "{allowed}"
        );
    }
    for denied in [
        "http://texttospeech.googleapis.com",
        "https://texttospeech.googleapis.com:8443",
        "https://user@speech.googleapis.com",
        "https://speech.googleapis.com.attacker.net",
        "https://texttospeech.googleapis.com.attacker.net",
        "https://-speech.googleapis.com",
        "https://eu_west-speech.googleapis.com",
        "https://a.b-speech.googleapis.com",
        "https://evil-speech.googleapis.co",
        "https://attacker.net",
    ] {
        assert!(
            !is_speech_endpoint(&Url::parse(denied).unwrap()),
            "{denied}"
        );
    }
}

#[tokio::test]
async fn the_token_is_never_sent_to_a_base_that_is_not_a_google_or_named_host() {
    let upstream = Upstream::start(Reply::json(200, &json!({"audioContent": AUDIO_B64}))).await;
    let target = Target::vertex(&upstream.base(), TTS_MODEL, &[]);
    let (view, span, creds) = (target.view(), tracing::Span::none(), bearer());
    let adapter = VertexAdapter::new(GoogleDeps {
        extra_token_hosts: Vec::new(),
        ..deps()
    });
    let error = adapter
        .speech(call(speech_request(json!({})), &view, &creds, &span))
        .await
        .err()
        .unwrap();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, false));
    let error = adapter
        .transcribe(call(
            upload(json!({"model": "client"}), vec![audio_part("file", b"abc")]),
            &view,
            &creds,
            &span,
        ))
        .await
        .err()
        .unwrap();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, false));
    assert_eq!(upstream.requests(), 0);
}

fn staged_audio(seconds: &str) -> MediaBody {
    MediaBody::Transcription(Staged {
        fields: serde_json::from_value(json!({"model": "client"})).unwrap(),
        files: vec![StagedFile {
            field: "file".to_owned(),
            filename: Some("a.wav".to_owned()),
            content_type: None,
            data: Bytes::from_static(b"abc"),
            duration_seconds: Some(dec(seconds)),
            dimensions: None,
        }],
    })
}

fn inline(doc: Value) -> InlinePrices {
    InlinePrices(Arc::new(
        parse_document(doc.to_string().as_bytes()).unwrap(),
    ))
}

#[test]
fn speech_and_transcription_are_bounded_by_characters_and_seconds_and_unpriced_is_refused() {
    let real = InlinePrices::real();
    let tts = Target::vertex("http://127.0.0.1:1", TTS_MODEL, &[]);
    let bound = media_bound(&tts, MediaBody::Speech(speech_request(json!({}))), &real).unwrap();
    assert_eq!(
        bound.units.values().copied().collect::<Vec<_>>(),
        vec![Quantity::from_u64(11)]
    );
    assert_eq!(
        bound.amount.amount(),
        dec("0.00033"),
        "11 characters at $0.00003"
    );

    let stt = Target::vertex("http://127.0.0.1:1", STT_MODEL, &[]);
    let bound = media_bound(&stt, staged_audio("7"), &real).unwrap();
    assert_eq!(
        bound.units.values().copied().collect::<Vec<_>>(),
        vec![Quantity::new(dec("7")).unwrap()]
    );

    let token_priced = inline(json!({
        "vertex_ai/chirp": {
            "litellm_provider": "vertex_ai", "mode": "audio_speech", "input_cost_per_token": 1e-6
        },
        "vertex_ai/chirp_2": {
            "litellm_provider": "vertex_ai", "mode": "audio_transcription",
            "input_cost_per_token": 1e-6
        }
    }));
    let missing = media_bound(
        &tts,
        MediaBody::Speech(speech_request(json!({}))),
        &token_priced,
    )
    .unwrap_err();
    assert_eq!(missing.reason, "price_missing", "a character with no price");
    assert!(
        missing.refused_under_every_scope(),
        "tts: refused with or without a hard budget"
    );
    let missing = media_bound(&stt, staged_audio("7"), &token_priced).unwrap_err();
    assert_eq!(missing.reason, "price_missing", "a second with no price");
    assert!(
        missing.refused_under_every_scope(),
        "stt: refused with or without a hard budget"
    );

    let crossed =
        media_bound(&stt, MediaBody::Speech(speech_request(json!({}))), &real).unwrap_err();
    assert_eq!(
        (crossed.unit, crossed.reason),
        ("media", "protocol_not_served")
    );
}

#[test]
fn a_character_priced_chat_model_settles_by_tokens_and_a_character_only_one_is_refused() {
    let doc = inline(json!({
        "vertex_ai/gemini-char-only": {
            "litellm_provider": "vertex_ai", "mode": "chat",
            "input_cost_per_character": 1.25e-7, "output_cost_per_character": 3.75e-7,
            "max_input_tokens": 32760, "max_output_tokens": 8192
        },
        "vertex_ai/gemini-char-and-token": {
            "litellm_provider": "vertex_ai", "mode": "chat",
            "input_cost_per_character": 1.25e-7, "output_cost_per_character": 3.75e-7,
            "input_cost_per_token": 5e-7, "output_cost_per_token": 1.5e-6,
            "max_input_tokens": 32760, "max_output_tokens": 8192
        }
    }));
    let adapter = VertexAdapter::new(GoogleDeps {
        prices: Arc::new(doc),
        ..deps()
    });
    let body = |model: &str| json!({"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100});
    let char_only = Target::vertex("http://127.0.0.1:1", "gemini-char-only", &[]);
    let refused = adapter
        .bound(
            &char_only.view(),
            &frozen_chat(body("gemini-char-only"), false, 1),
            &price(),
        )
        .unwrap_err();
    assert_eq!(
        refused.reason, "price_missing",
        "no gateway-side character estimate"
    );

    let both = Target::vertex("http://127.0.0.1:1", "gemini-char-and-token", &[]);
    let bound = adapter
        .bound(
            &both.view(),
            &frozen_chat(body("gemini-char-and-token"), false, 1),
            &price(),
        )
        .unwrap();
    assert_eq!(
        units_of(&bound),
        (
            Some(Quantity::from_u64(32_760)),
            Some(Quantity::from_u64(100))
        )
    );
    assert!(
        bound.units.keys().all(|meter| !matches!(
            meter,
            Meter::Input(InputUnit::Character) | Meter::Output(OutputUnit::Character)
        )),
        "settled by tokens only"
    );
}
