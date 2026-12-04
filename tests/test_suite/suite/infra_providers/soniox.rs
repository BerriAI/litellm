//! Soniox asynchronous transcription (reference `litellm/llms/soniox/audio_transcription`, read
//! 2026-12-04): the five dependent calls against a fake vendor server, the form decoding, the
//! subtitle renderings, what is refused before any call and what is deleted afterwards. The vendor
//! answers are written from the reference's handler and transformation, not recorded. Prices come
//! from the real catalog.

use std::time::Duration;

use bytes::Bytes;
use futures_util::StreamExt;
use litellm_domain::cost::meter::{Meter, OutputUnit};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceUnit, Usage};
use litellm_infra_providers_compat::BUILTIN_SPECS;
use litellm_infra_providers_compat::adapter::CompatAdapter;
use litellm_ports::media::{MediaBody, Staged, StagedFile};
use litellm_ports::provider::{
    AudioProvider, CostBoundProvider, FrozenBody, Outcome, ResolvedCredentials, Upload, UploadPart,
    UpstreamError,
};
use litellm_protocol::audio;
use litellm_test_suite::recording_server::{Recorded, RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::{Value, json};

use super::p5_services::{adapter, frozen};
use super::wire::{SECRET, Target, call, price};

const MODEL: &str = "stt-async-v5";

struct Rig {
    server: RecordingServer,
    target: Target,
    adapter: CompatAdapter,
    creds: ResolvedCredentials,
}

impl Rig {
    async fn new(model: &str) -> Rig {
        let text = BUILTIN_SPECS
            .iter()
            .find(|(spec, _)| *spec == "soniox")
            .map(|(_, text)| *text)
            .unwrap();
        let server = RecordingServer::start().await.unwrap();
        let adapter = adapter(text);
        let creds = adapter
            .credentials_for(None, &SecretValue::new(SECRET))
            .unwrap();
        Rig {
            target: Target::new("soniox", &server.base_url(), model),
            server,
            adapter,
            creds,
        }
    }

    async fn transcribe(
        &self,
        extra: Value,
    ) -> Result<(audio::TranscriptionResponse, Usage), UpstreamError> {
        let mut fields = json!({"model": "client"});
        fields
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let upload = Upload {
            fields: serde_json::from_value(fields).unwrap(),
            files: vec![UploadPart {
                field: "file".to_owned(),
                filename: Some("clip.wav".to_owned()),
                content_type: Some("audio/wav".to_owned()),
                body: futures_util::stream::once(std::future::ready(Ok(Bytes::from_static(
                    b"RIFFaudio",
                ))))
                .boxed(),
            }],
        };
        let span = tracing::Span::none();
        let view = self.target.view();
        match self
            .adapter
            .transcribe(call(upload, &view, &self.creds, &span))
            .await?
        {
            Outcome::Complete(response, usage) => Ok((response, usage)),
            Outcome::Stream(_) => panic!("a response, not a stream"),
        }
    }

    /// The upload, create and completed poll answers of a job whose transcript is `transcript`
    /// and whose audio lasts `duration_ms`.
    fn answer_job(&self, transcript: &Value, duration_ms: u64) {
        self.server
            .queue(Reply::json(200, &json!({"id": "file-1"})));
        self.server.queue(Reply::json(
            200,
            &json!({"id": "job-1", "status": "queued"}),
        ));
        self.server.queue(Reply::json(
            200,
            &json!({"id": "job-1", "status": "completed", "audio_duration_ms": duration_ms}),
        ));
        self.server.queue(Reply::json(200, transcript));
    }

    fn calls(&self) -> Vec<(String, String)> {
        self.server
            .requests()
            .iter()
            .map(|sent| (sent.method.clone(), sent.path.clone()))
            .collect()
    }

    fn bound(&self, duration: Decimal) -> Result<Decimal, String> {
        let body = MediaBody::Transcription(Staged {
            fields: serde_json::from_value(json!({"model": "m"})).unwrap(),
            files: vec![StagedFile {
                field: "file".to_owned(),
                filename: Some("a.wav".to_owned()),
                content_type: Some("audio/wav".to_owned()),
                data: Bytes::from_static(b"x"),
                duration_seconds: Some(duration),
                dimensions: None,
            }],
        });
        let bound = self
            .adapter
            .bound(
                &self.target.view(),
                &frozen(FrozenBody::Media(body)),
                &price(),
            )
            .map_err(|error| format!("{error:?}"))?;
        bound
            .units
            .iter()
            .find(|(meter, _)| matches!(meter, Meter::Output(OutputUnit::AudioSecond)))
            .map(|(_, quantity)| quantity.value())
            .ok_or_else(|| "no output audio seconds".to_owned())
    }
}

fn create_body(sent: &[Recorded]) -> Value {
    sent.iter()
        .find(|request| request.method == "POST" && request.path == "/v1/transcriptions")
        .unwrap()
        .json()
}

fn token(text: &str, start: i64, end: i64) -> Value {
    json!({"text": text, "start_ms": start, "end_ms": end})
}

#[tokio::test]
async fn a_transcription_uploads_creates_polls_reads_and_deletes_under_the_key() {
    let rig = Rig::new(MODEL).await;
    rig.server.queue(Reply::json(200, &json!({"id": "file-1"})));
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "job-1", "status": "queued"}),
    ));
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "job-1", "status": "processing"}),
    ));
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "job-1", "status": "completed", "audio_duration_ms": 2500}),
    ));
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "job-1", "text": "hello world", "tokens": [token("hello", 0, 1000)]}),
    ));
    let (response, usage) = rig.transcribe(json!({"language": "en"})).await.unwrap();
    assert_eq!(response.text, "hello world");
    assert_eq!(response.duration, Some(2.5));
    assert_eq!(response.extra.get("task"), Some(&json!("transcribe")));
    let seconds = Decimal::new(25, 1);
    for unit in [ServiceUnit::AudioInSeconds, ServiceUnit::AudioOutSeconds] {
        assert_eq!(usage.service.get(&unit).map(|q| q.value()), Some(seconds));
    }

    let calls = rig.calls();
    let expected: Vec<(String, String)> = [
        ("POST", "/v1/files"),
        ("POST", "/v1/transcriptions"),
        ("GET", "/v1/transcriptions/job-1"),
        ("GET", "/v1/transcriptions/job-1"),
        ("GET", "/v1/transcriptions/job-1/transcript"),
        ("DELETE", "/v1/transcriptions/job-1"),
        ("DELETE", "/v1/files/file-1"),
    ]
    .iter()
    .map(|(method, path)| ((*method).to_owned(), (*path).to_owned()))
    .collect();
    assert_eq!(calls, expected);
    let sent = rig.server.requests();
    for request in &sent {
        assert_eq!(
            request.header("authorization"),
            Some(format!("Bearer {SECRET}").as_str()),
            "{} {}",
            request.method,
            request.path
        );
    }
    let upload = sent[0].text();
    for part in [
        "name=\"file\"; filename=\"clip.wav\"",
        "audio/wav",
        "RIFFaudio",
    ] {
        assert!(upload.contains(part), "{part}");
    }
    assert!(!upload.contains("name=\"model\""), "{upload}");
    assert_eq!(
        create_body(&sent),
        json!({"model": MODEL, "file_id": "file-1", "language_hints": ["en"]})
    );
}

#[tokio::test]
async fn tokens_with_speakers_and_languages_render_their_tags() {
    let rig = Rig::new(MODEL).await;
    rig.answer_job(
        &json!({"tokens": [
            {"text": "Hello", "start_ms": 0, "end_ms": 400, "speaker": "1", "language": "en"},
            {"text": " there", "start_ms": 400, "end_ms": 800, "speaker": "1", "language": "en"},
            {"text": "Hola", "start_ms": 900, "end_ms": 1200, "speaker": "2", "language": "es"}
        ]}),
        1200,
    );
    let (response, _) = rig.transcribe(json!({})).await.unwrap();
    assert_eq!(
        response.text,
        "Speaker 1:\n[en] Hello there\n\nSpeaker 2:\n[es] Hola"
    );
    assert_eq!(response.extra.get("language"), None);
}

#[tokio::test]
async fn verbose_json_answers_the_tokens_as_words_and_the_one_language() {
    let rig = Rig::new(MODEL).await;
    rig.answer_job(
        &json!({"tokens": [
            {"text": "Hello", "start_ms": 0, "end_ms": 400, "language": "en"},
            {"text": " world", "start_ms": 400, "end_ms": 900, "language": "en"}
        ]}),
        900,
    );
    let (response, _) = rig
        .transcribe(json!({"response_format": "verbose_json"}))
        .await
        .unwrap();
    assert_eq!(response.text, "\n[en] Hello world");
    assert_eq!(response.extra.get("language"), Some(&json!("en")));
    assert_eq!(response.duration, Some(0.9));
    let words: Value = serde_json::from_str(response.words.as_ref().unwrap().get()).unwrap();
    assert_eq!(
        words,
        json!([
            {"word": "Hello", "start": 0.0, "end": 0.4},
            {"word": " world", "start": 0.4, "end": 0.9}
        ])
    );
}

#[tokio::test]
async fn subtitle_formats_break_cues_at_sentence_ends() {
    let tokens = json!({"tokens": [
        token(" Hello", 0, 500), token(" world.", 500, 1000),
        token(" Next", 2000, 2500), token(" one", 2500, 3000)
    ]});
    let rig = Rig::new(MODEL).await;
    rig.answer_job(&tokens, 3000);
    let (srt, _) = rig
        .transcribe(json!({"response_format": "srt"}))
        .await
        .unwrap();
    assert_eq!(
        srt.text,
        "1\n00:00:00,000 --> 00:00:01,000\nHello world.\n\n2\n00:00:02,000 --> 00:00:03,000\nNext one\n"
    );
    let rig = Rig::new(MODEL).await;
    rig.answer_job(&tokens, 3000);
    let (vtt, _) = rig
        .transcribe(json!({"response_format": "vtt"}))
        .await
        .unwrap();
    assert_eq!(
        vtt.text,
        "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nHello world.\n\n00:00:02.000 --> 00:00:03.000\nNext one\n"
    );
}

#[tokio::test]
async fn subtitle_cues_break_at_a_silence_and_at_a_speaker_change() {
    let rig = Rig::new(MODEL).await;
    rig.answer_job(
        &json!({"tokens": [
            {"text": " Hello", "start_ms": 0, "end_ms": 500, "speaker": "1"},
            {"text": " world", "start_ms": 500, "end_ms": 1000, "speaker": "1"},
            {"text": " again", "start_ms": 2000, "end_ms": 2500, "speaker": "1"},
            {"text": " Bye", "start_ms": 2600, "end_ms": 3000, "speaker": "2"}
        ]}),
        3000,
    );
    let (srt, _) = rig
        .transcribe(json!({"response_format": "srt"}))
        .await
        .unwrap();
    assert_eq!(
        srt.text,
        "1\n00:00:00,000 --> 00:00:01,000\nHello world\n\n2\n00:00:02,000 --> 00:00:02,500\nagain\n\n3\n00:00:02,600 --> 00:00:03,000\nBye\n"
    );
}

#[tokio::test]
async fn subtitle_cues_join_cjk_tokens_and_leave_out_translations() {
    let rig = Rig::new(MODEL).await;
    rig.answer_job(
        &json!({"tokens": [
            token("你", 0, 200), token("好。", 200, 400),
            {"text": " Hi", "translation_status": "translation"}
        ]}),
        400,
    );
    let (vtt, _) = rig
        .transcribe(json!({"response_format": "vtt"}))
        .await
        .unwrap();
    assert_eq!(
        vtt.text,
        "WEBVTT\n\n00:00:00.000 --> 00:00:00.400\n你好。\n"
    );
}

#[tokio::test]
async fn a_subtitle_of_tokens_without_times_is_empty_srt_and_a_bare_vtt_header() {
    for (format, expected) in [("srt", ""), ("vtt", "WEBVTT\n")] {
        let rig = Rig::new(MODEL).await;
        rig.answer_job(&json!({"tokens": [{"text": "a"}, {"text": " b"}]}), 10);
        let (response, _) = rig
            .transcribe(json!({"response_format": format}))
            .await
            .unwrap();
        assert_eq!(response.text, expected, "{format}");
    }
}

#[tokio::test]
async fn form_strings_are_decoded_into_the_types_the_upstream_takes() {
    let rig = Rig::new(MODEL).await;
    rig.answer_job(&json!({"text": "ok"}), 1000);
    rig.transcribe(json!({
        "language": "fr",
        "language_hints": "en, es",
        "enable_speaker_diarization": "true",
        "language_hints_strict": "no",
        "context": "{\"terms\": [\"acme\"]}",
        "translation": "{\"type\": \"one_way\", \"target_language\": \"es\"}",
        "client_reference_id": "ref-1"
    }))
    .await
    .unwrap();
    assert_eq!(
        create_body(&rig.server.requests()),
        json!({
            "model": MODEL,
            "file_id": "file-1",
            "language_hints": ["en", "es"],
            "enable_speaker_diarization": true,
            "language_hints_strict": false,
            "context": {"terms": ["acme"]},
            "translation": {"type": "one_way", "target_language": "es"},
            "client_reference_id": "ref-1"
        })
    );
}

#[tokio::test]
async fn bracketed_form_keys_are_nested_and_a_context_that_is_plain_text_stays_text() {
    let rig = Rig::new(MODEL).await;
    rig.answer_job(&json!({"text": "ok"}), 1000);
    rig.transcribe(json!({
        "context[text]": "a call about billing",
        "context[general][][key]": "domain",
        "context[general][][value]": "support",
        "translation[type]": "one_way",
        "translation[target_language]": "es"
    }))
    .await
    .unwrap();
    assert_eq!(
        create_body(&rig.server.requests()),
        json!({
            "model": MODEL,
            "file_id": "file-1",
            "context": {
                "text": "a call about billing",
                "general": [{"key": "domain", "value": "support"}]
            },
            "translation": {"type": "one_way", "target_language": "es"}
        })
    );

    let rig = Rig::new(MODEL).await;
    rig.answer_job(&json!({"text": "ok"}), 1000);
    rig.transcribe(json!({"context": "the speakers discuss {billing}"}))
        .await
        .unwrap();
    assert_eq!(
        create_body(&rig.server.requests())["context"],
        json!("the speakers discuss {billing}")
    );
}

#[tokio::test]
async fn what_the_wire_cannot_carry_is_refused_before_any_call() {
    let refused = [
        ("stt-async-v5", json!({"prompt": "names"})),
        ("stt-async-v5", json!({"temperature": 0.2})),
        ("stt-async-v5", json!({"stream": true})),
        ("stt-async-v5", json!({"include": ["logprobs"]})),
        ("stt-async-v5", json!({"timestamp_granularities": ["word"]})),
        ("stt-async-v5", json!({"chunking_strategy": "auto"})),
        ("stt-async-v5", json!({"known_speaker_names": ["a"]})),
        ("stt-async-v5", json!({"response_format": "xml"})),
        ("stt-async-v5", json!({"language": "en&x=1"})),
        ("stt-async-v5", json!({"audio_url": "https://a.test/x.wav"})),
        ("stt-async-v5", json!({"file_id": "someone-elses-file"})),
        (
            "stt-async-v5",
            json!({"webhook_url": "https://a.test/hook"}),
        ),
        ("stt-async-v5", json!({"webhook_auth_header_value": "s"})),
        ("stt-async-v5", json!({"soniox_cleanup": "[]"})),
        ("stt-async-v5", json!({"soniox_polling_interval": "0"})),
        ("stt-async-v5", json!({"filename": "x.wav"})),
        ("stt-async-v5", json!({"unknown_option": "1"})),
        (
            "stt-async-v5",
            json!({"enable_speaker_diarization": "maybe"}),
        ),
        ("stt-async-v5", json!({"language_hints": "[1, 2]"})),
        ("stt-async-v5", json!({"translation": "not an object"})),
        ("stt-async-v5", json!({"client_reference_id": 7})),
        ("stt-async-v5", json!({"context[terms]": "acme"})),
        ("stt-rt-v4", json!({})),
    ];
    for (model, extra) in refused {
        let rig = Rig::new(model).await;
        let error = rig.transcribe(extra.clone()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{model} {extra}"
        );
        assert!(rig.server.requests().is_empty(), "{model} {extra}");
    }
}

#[tokio::test]
async fn an_error_job_fails_the_call_and_deletes_the_job_and_the_file() {
    let rig = Rig::new(MODEL).await;
    rig.server.queue(Reply::json(200, &json!({"id": "file-1"})));
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "job-1", "status": "queued"}),
    ));
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "job-1", "status": "error", "error_message": "bad audio"}),
    ));
    let error = rig.transcribe(json!({})).await.unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
    let calls = rig.calls();
    assert_eq!(
        calls[calls.len() - 2..],
        [
            ("DELETE".to_owned(), "/v1/transcriptions/job-1".to_owned()),
            ("DELETE".to_owned(), "/v1/files/file-1".to_owned()),
        ]
    );
}

#[tokio::test]
async fn a_refused_create_deletes_only_the_stored_file() {
    let rig = Rig::new(MODEL).await;
    rig.server.queue(Reply::json(200, &json!({"id": "file-1"})));
    rig.server
        .queue(Reply::json(400, &json!({"error_message": "bad model"})));
    let error = rig.transcribe(json!({})).await.unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, true)
    );
    let expected: Vec<(String, String)> = [
        ("POST", "/v1/files"),
        ("POST", "/v1/transcriptions"),
        ("DELETE", "/v1/files/file-1"),
    ]
    .iter()
    .map(|(method, path)| ((*method).to_owned(), (*path).to_owned()))
    .collect();
    assert_eq!(rig.calls(), expected);
}

#[tokio::test]
async fn an_id_that_could_change_the_path_fails_closed_before_it_is_used() {
    for answer in [
        json!({}),
        json!({"id": ""}),
        json!({"id": "../v1/files"}),
        json!({"id": "a/b"}),
        json!({"id": 3}),
    ] {
        let rig = Rig::new(MODEL).await;
        rig.server.queue(Reply::json(200, &answer));
        let error = rig.transcribe(json!({})).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{answer}"
        );
        assert_eq!(rig.server.requests().len(), 1, "{answer}");
    }
}

#[tokio::test]
async fn a_job_status_the_reference_does_not_know_fails_closed() {
    let rig = Rig::new(MODEL).await;
    rig.server.queue(Reply::json(200, &json!({"id": "file-1"})));
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "job-1", "status": "queued"}),
    ));
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "job-1", "status": "paused"}),
    ));
    let error = rig.transcribe(json!({})).await.unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
}

#[tokio::test]
async fn a_duration_that_is_not_a_number_fails_closed() {
    let rig = Rig::new(MODEL).await;
    rig.server.queue(Reply::json(200, &json!({"id": "file-1"})));
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "job-1", "status": "queued"}),
    ));
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "job-1", "status": "completed", "audio_duration_ms": "long"}),
    ));
    rig.server.queue(Reply::json(200, &json!({"text": "x"})));
    let error = rig.transcribe(json!({})).await.unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
}

#[tokio::test]
async fn a_job_that_reports_no_duration_settles_at_the_admission_bound() {
    let rig = Rig::new(MODEL).await;
    rig.server.queue(Reply::json(200, &json!({"id": "file-1"})));
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "job-1", "status": "queued"}),
    ));
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "job-1", "status": "completed"}),
    ));
    rig.server.queue(Reply::json(200, &json!({"text": "x"})));
    let (response, usage) = rig.transcribe(json!({})).await.unwrap();
    assert_eq!(response.duration, None);
    assert!(usage.service.is_empty());
}

#[tokio::test]
async fn the_catalog_prices_the_seconds_on_the_output_side_and_the_bound_carries_them() {
    let rig = Rig::new(MODEL).await;
    assert_eq!(rig.bound(Decimal::from(90)), Ok(Decimal::from(90)));
}

#[tokio::test]
async fn an_unpriced_model_is_refused_at_admission() {
    let rig = Rig::new("stt-unpriced-v9").await;
    assert!(rig.bound(Decimal::from(90)).is_err());
}

const HELD: Duration = Duration::from_secs(300);
const WAIT: Duration = Duration::from_secs(10);

impl Rig {
    /// Starts a transcription and drops it (the client went away) once the vendor has recorded
    /// `received` requests, then waits for the detached cleanup until `total` were recorded.
    async fn cancel_after(&self, received: usize, total: usize) {
        let recorded = |count: usize| async move {
            while self.server.requests().len() < count {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        tokio::select! {
            _ = self.transcribe(json!({})) => panic!("the call must still be waiting on the vendor"),
            waited = tokio::time::timeout(WAIT, recorded(received)) => waited.unwrap(),
        }
        tokio::time::timeout(WAIT, recorded(total)).await.unwrap();
    }
}

fn calls_of(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(method, path)| ((*method).to_owned(), (*path).to_owned()))
        .collect()
}

#[tokio::test]
async fn a_call_cancelled_while_the_job_is_being_created_still_deletes_the_stored_file() {
    let rig = Rig::new(MODEL).await;
    rig.server.queue(Reply::json(200, &json!({"id": "file-1"})));
    rig.server
        .queue(Reply::json(200, &json!({"id": "job-1", "status": "queued"})).with_delay(HELD));
    rig.server.queue(Reply::json(200, &json!({})));
    rig.cancel_after(2, 3).await;
    assert_eq!(
        rig.calls(),
        calls_of(&[
            ("POST", "/v1/files"),
            ("POST", "/v1/transcriptions"),
            ("DELETE", "/v1/files/file-1"),
        ])
    );
}

#[tokio::test]
async fn a_call_cancelled_while_the_job_runs_deletes_the_job_and_the_stored_file() {
    let rig = Rig::new(MODEL).await;
    rig.server.queue(Reply::json(200, &json!({"id": "file-1"})));
    rig.server.queue(Reply::json(
        200,
        &json!({"id": "job-1", "status": "queued"}),
    ));
    rig.server
        .queue(Reply::json(200, &json!({"id": "job-1", "status": "processing"})).with_delay(HELD));
    rig.server.queue(Reply::json(200, &json!({})));
    rig.server.queue(Reply::json(200, &json!({})));
    rig.cancel_after(3, 5).await;
    assert_eq!(
        rig.calls(),
        calls_of(&[
            ("POST", "/v1/files"),
            ("POST", "/v1/transcriptions"),
            ("GET", "/v1/transcriptions/job-1"),
            ("DELETE", "/v1/transcriptions/job-1"),
            ("DELETE", "/v1/files/file-1"),
        ])
    );
    for request in &rig.server.requests()[3..] {
        assert_eq!(
            request.header("authorization"),
            Some(format!("Bearer {SECRET}").as_str())
        );
    }
}

/// How long the fake vendor holds the upload's answer: the call is dropped meanwhile.
const UPLOAD_HELD: Duration = Duration::from_millis(300);
/// How long nothing more may reach the vendor after the stored audio's delete.
const SETTLED: Duration = Duration::from_millis(300);

#[tokio::test]
async fn a_call_cancelled_during_the_upload_lets_it_finish_then_deletes_only_the_stored_file() {
    let rig = Rig::new(MODEL).await;
    rig.server
        .queue(Reply::json(200, &json!({"id": "file-1"})).with_delay(UPLOAD_HELD));
    rig.server.queue(Reply::json(200, &json!({})));
    rig.cancel_after(1, 2).await;
    tokio::time::sleep(SETTLED).await;
    assert_eq!(
        rig.calls(),
        calls_of(&[("POST", "/v1/files"), ("DELETE", "/v1/files/file-1")])
    );
    assert_eq!(
        rig.server.requests()[1].header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
}
