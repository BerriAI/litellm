//! NVIDIA Riva speech recognition over gRPC (reference `litellm/llms/nvidia_riva/
//! audio_transcription`, read 2026-12-04) against a fake Riva server that speaks the real
//! `RivaSpeechRecognition` service (the vendored protos): the streaming round trip with its
//! metadata and slices, the offline call, the language and word timings, what is refused before a
//! connection, the connector that refuses a private address of an organization's deployment, and
//! the errors the server answers. The server's answers are written from the reference's handler,
//! not recorded.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use litellm_domain::ids::OrgId;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::DeploymentParams;
use litellm_domain::usage::{ServiceUnit, Usage};
use litellm_infra_http::SystemResolver;
use litellm_infra_providers_media::proto::nvidia::riva::AudioEncoding;
use litellm_infra_providers_media::proto::nvidia::riva::asr::riva_speech_recognition_server::{
    RivaSpeechRecognition, RivaSpeechRecognitionServer,
};
use litellm_infra_providers_media::proto::nvidia::riva::asr::streaming_recognize_request::StreamingRequest;
use litellm_infra_providers_media::proto::nvidia::riva::asr::{
    RecognitionConfig, RecognizeRequest, RecognizeResponse, RivaSpeechRecognitionConfigRequest,
    RivaSpeechRecognitionConfigResponse, SpeechRecognitionAlternative, SpeechRecognitionResult,
    StreamingRecognitionResult, StreamingRecognizeRequest, StreamingRecognizeResponse, WordInfo,
};
use litellm_infra_providers_media::riva::{
    PARAM_NVCF_FUNCTION_ID, PROVIDER_ID, RivaAdapter, RivaDeps,
};
use litellm_ports::media::{MediaBody, Staged, StagedFile};
use litellm_ports::provider::{
    AudioProvider, CostBoundProvider, FrozenBody, Outcome, Provider, ResolvedCredentials, Upload,
    UploadPart, UpstreamError,
};
use litellm_protocol::audio;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use tonic::transport::Server;
use tonic::transport::server::TcpIncoming;
use tonic::{Code, Request, Response, Status, Streaming};
use ulid::Ulid;

use super::p5_services::frozen;
use super::wire::{FixedClock, RealCatalog, Target, bearer, call, loopback, price};

const MODEL: &str = "parakeet-ctc-1_1b-asr";
const RATE: u32 = 16_000;

/// What the fake server saw of one call.
#[derive(Default)]
struct Seen {
    streaming_calls: usize,
    offline_calls: usize,
    authorization: Option<String>,
    function_id: Option<String>,
    config: Option<RecognitionConfig>,
    interim_results: Option<bool>,
    audio_bytes: usize,
    audio_slices: usize,
}

/// One result: its transcript, whether it is final, and its words (word, start ms, end ms).
type RivaResult = (String, bool, Vec<(String, i32, i32)>);

#[derive(Clone)]
enum Answer {
    /// The results of the stream or of the offline response: transcript and `is_final`.
    Results(Vec<RivaResult>),
    Fail(Code, String),
}

#[derive(Clone)]
struct FakeRiva {
    seen: Arc<Mutex<Seen>>,
    answer: Answer,
}

impl FakeRiva {
    fn note(&self, metadata: &tonic::metadata::MetadataMap) {
        let mut seen = self.seen.lock().unwrap_or_else(PoisonError::into_inner);
        seen.authorization = metadata
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        seen.function_id = metadata
            .get("function-id")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
    }

    fn alternative(transcript: &str, words: &[(String, i32, i32)]) -> SpeechRecognitionAlternative {
        SpeechRecognitionAlternative {
            transcript: transcript.to_owned(),
            words: words
                .iter()
                .map(|(word, start, end)| WordInfo {
                    word: word.clone(),
                    start_time: *start,
                    end_time: *end,
                    ..WordInfo::default()
                })
                .collect(),
            ..SpeechRecognitionAlternative::default()
        }
    }
}

#[tonic::async_trait]
impl RivaSpeechRecognition for FakeRiva {
    async fn recognize(
        &self,
        request: Request<RecognizeRequest>,
    ) -> Result<Response<RecognizeResponse>, Status> {
        self.note(request.metadata());
        let message = request.into_inner();
        {
            let mut seen = self.seen.lock().unwrap_or_else(PoisonError::into_inner);
            seen.offline_calls += 1;
            seen.config = message.config.clone();
            seen.audio_bytes = message.audio.len();
        }
        match &self.answer {
            Answer::Fail(code, text) => Err(Status::new(*code, text.clone())),
            Answer::Results(results) => Ok(Response::new(RecognizeResponse {
                results: results
                    .iter()
                    .map(|(transcript, _, words)| SpeechRecognitionResult {
                        alternatives: vec![Self::alternative(transcript, words)],
                        ..SpeechRecognitionResult::default()
                    })
                    .collect(),
                ..RecognizeResponse::default()
            })),
        }
    }

    type StreamingRecognizeStream = BoxStream<'static, Result<StreamingRecognizeResponse, Status>>;

    async fn streaming_recognize(
        &self,
        request: Request<Streaming<StreamingRecognizeRequest>>,
    ) -> Result<Response<Self::StreamingRecognizeStream>, Status> {
        self.note(request.metadata());
        let mut inbound = request.into_inner();
        while let Some(message) = inbound.message().await? {
            let mut seen = self.seen.lock().unwrap_or_else(PoisonError::into_inner);
            match message.streaming_request {
                Some(StreamingRequest::StreamingConfig(config)) => {
                    seen.streaming_calls += 1;
                    seen.interim_results = Some(config.interim_results);
                    seen.config = config.config;
                }
                Some(StreamingRequest::AudioContent(audio)) => {
                    seen.audio_bytes += audio.len();
                    seen.audio_slices += 1;
                }
                None => {}
            }
        }
        match &self.answer {
            Answer::Fail(code, text) => Err(Status::new(*code, text.clone())),
            Answer::Results(results) => {
                let answers = results
                    .iter()
                    .map(|(transcript, is_final, words)| {
                        Ok(StreamingRecognizeResponse {
                            results: vec![StreamingRecognitionResult {
                                alternatives: vec![Self::alternative(transcript, words)],
                                is_final: *is_final,
                                ..StreamingRecognitionResult::default()
                            }],
                            ..StreamingRecognizeResponse::default()
                        })
                    })
                    .collect::<Vec<_>>();
                Ok(Response::new(futures_util::stream::iter(answers).boxed()))
            }
        }
    }

    async fn get_riva_speech_recognition_config(
        &self,
        _: Request<RivaSpeechRecognitionConfigRequest>,
    ) -> Result<Response<RivaSpeechRecognitionConfigResponse>, Status> {
        Err(Status::unimplemented("not part of the transcription flow"))
    }
}

struct Rig {
    seen: Arc<Mutex<Seen>>,
    base: String,
    adapter: RivaAdapter,
    server: tokio::task::JoinHandle<()>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        self.server.abort();
    }
}

fn final_results() -> Answer {
    Answer::Results(vec![
        ("ignored interim".to_owned(), false, Vec::new()),
        (
            "hello ".to_owned(),
            true,
            vec![("hello".to_owned(), 100, 400)],
        ),
        (
            "world".to_owned(),
            true,
            vec![("world".to_owned(), 500, 900)],
        ),
    ])
}

impl Rig {
    async fn new(answer: Answer) -> Rig {
        let seen = Arc::new(Mutex::new(Seen::default()));
        let incoming = TcpIncoming::bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let base = format!("http://{}", incoming.local_addr().unwrap());
        let service = RivaSpeechRecognitionServer::new(FakeRiva {
            seen: Arc::clone(&seen),
            answer,
        });
        let server = tokio::spawn(async move {
            Server::builder()
                .serve_with_incoming(service, incoming)
                .await
                .unwrap();
        });
        let adapter = RivaAdapter::new(RivaDeps {
            resolver: Arc::new(SystemResolver),
            global_policy: loopback(),
            proxy_required: false,
            prices: Arc::new(RealCatalog),
            clock: Arc::new(FixedClock),
        });
        Rig {
            seen,
            base,
            adapter,
            server,
        }
    }

    fn seen<T>(&self, read: impl FnOnce(&Seen) -> T) -> T {
        read(&self.seen.lock().unwrap_or_else(PoisonError::into_inner))
    }

    async fn transcribe(
        &self,
        target: &Target,
        audio: Vec<u8>,
        filename: &str,
        extra: Value,
    ) -> Result<(audio::TranscriptionResponse, Usage), UpstreamError> {
        self.transcribe_with(&ResolvedCredentials::None, target, audio, filename, extra)
            .await
    }

    async fn transcribe_with(
        &self,
        creds: &ResolvedCredentials,
        target: &Target,
        audio: Vec<u8>,
        filename: &str,
        extra: Value,
    ) -> Result<(audio::TranscriptionResponse, Usage), UpstreamError> {
        let mut fields = json!({"model": MODEL});
        if let (Some(fields), Some(extra)) = (fields.as_object_mut(), extra.as_object()) {
            fields.extend(extra.clone());
        }
        let upload = Upload {
            fields: serde_json::from_value(fields).unwrap(),
            files: vec![UploadPart {
                field: "file".to_owned(),
                filename: Some(filename.to_owned()),
                content_type: None,
                body: futures_util::stream::once(std::future::ready(Ok(Bytes::from(audio))))
                    .boxed(),
            }],
        };
        let span = tracing::Span::none();
        let view = target.view();
        match self
            .adapter
            .transcribe(call(upload, &view, creds, &span))
            .await?
        {
            Outcome::Complete(response, usage) => Ok((response, usage)),
            Outcome::Stream(_) => panic!("a response, not a stream"),
        }
    }

    fn target(&self) -> Target {
        Target::owned(
            PROVIDER_ID,
            &self.base,
            MODEL,
            None,
            DeploymentParams {
                provider: BTreeMap::from([(PARAM_NVCF_FUNCTION_ID.to_owned(), "fn-1".to_owned())]),
                ..DeploymentParams::default()
            },
        )
    }
}

/// A mono 16-bit WAV of a 440 Hz tone, `seconds` long, at `rate`.
fn wav(rate: u32, seconds: f64) -> Vec<u8> {
    let frames = (f64::from(rate) * seconds) as usize;
    let data: Vec<u8> = (0..frames)
        .flat_map(|n| {
            let phase = 2.0 * std::f64::consts::PI * 440.0 * n as f64 / f64::from(rate);
            ((phase.sin() * 12_000.0) as i16).to_le_bytes()
        })
        .collect();
    let mut bytes = Vec::with_capacity(44 + data.len());
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(data.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&data);
    bytes
}

fn seconds(usage: &Usage, unit: ServiceUnit) -> Option<Decimal> {
    usage.service.get(&unit).map(|quantity| quantity.value())
}

#[tokio::test]
async fn a_transcription_streams_slices_with_the_metadata_and_keeps_only_final_results() {
    let rig = Rig::new(final_results()).await;
    let target = rig.target();
    let (response, usage) = rig
        .transcribe(&target, wav(RATE, 0.5), "clip.wav", json!({}))
        .await
        .unwrap();
    assert_eq!(response.text, "hello world");
    assert_eq!(response.extra.get("task"), Some(&json!("transcribe")));
    assert_eq!(response.duration, None);
    let half = Decimal::new(5, 1);
    for unit in [ServiceUnit::AudioInSeconds, ServiceUnit::AudioOutSeconds] {
        assert_eq!(seconds(&usage, unit), Some(half));
    }
    rig.seen(|seen| {
        assert_eq!(seen.streaming_calls, 1);
        assert_eq!(seen.offline_calls, 0);
        assert_eq!(seen.authorization, None);
        assert_eq!(seen.function_id.as_deref(), Some("fn-1"));
        assert_eq!(seen.interim_results, Some(false));
        assert_eq!(seen.audio_bytes, 16_000);
        assert_eq!(seen.audio_slices, 5);
        let config = seen.config.clone().unwrap();
        assert_eq!(config.encoding, AudioEncoding::LinearPcm as i32);
        assert_eq!(config.sample_rate_hertz, 16_000);
        assert_eq!(config.audio_channel_count, 1);
        assert_eq!(config.language_code, "en-US");
        assert_eq!(config.max_alternatives, 1);
        assert!(config.enable_automatic_punctuation);
        assert!(!config.enable_word_time_offsets);
        assert_eq!(config.model, "");
    });
}

#[tokio::test]
async fn verbose_json_with_word_granularity_answers_word_timings_and_the_duration() {
    let rig = Rig::new(final_results()).await;
    let target = rig.target();
    let extra = json!({
        "language": "de",
        "response_format": "verbose_json",
        "timestamp_granularities": ["word"],
        "riva_model_name": "custom-model",
    });
    let (response, _) = rig
        .transcribe(&target, wav(RATE, 0.5), "clip.wav", extra)
        .await
        .unwrap();
    assert_eq!(response.duration, Some(0.5));
    let words: Value = serde_json::from_str(response.words.unwrap().get()).unwrap();
    assert_eq!(
        words,
        json!([
            {"word": "hello", "start": 0.1, "end": 0.4},
            {"word": "world", "start": 0.5, "end": 0.9},
        ])
    );
    rig.seen(|seen| {
        let config = seen.config.clone().unwrap();
        assert_eq!(config.language_code, "de-DE");
        assert!(config.enable_word_time_offsets);
        assert_eq!(config.model, "custom-model");
    });
}

#[tokio::test]
async fn offline_sends_the_whole_audio_in_one_call_and_counts_every_result() {
    let rig = Rig::new(final_results()).await;
    let target = rig.target();
    let (response, _) = rig
        .transcribe(
            &target,
            wav(RATE, 0.5),
            "clip.wav",
            json!({"riva_offline": "true"}),
        )
        .await
        .unwrap();
    assert_eq!(response.text, "ignored interimhello world");
    rig.seen(|seen| {
        assert_eq!((seen.streaming_calls, seen.offline_calls), (0, 1));
        assert_eq!(seen.audio_bytes, 16_000);
    });
}

#[tokio::test]
async fn audio_at_another_rate_is_resampled_to_sixteen_kilohertz() {
    let rig = Rig::new(final_results()).await;
    let target = rig.target();
    let (_, usage) = rig
        .transcribe(&target, wav(8_000, 0.5), "clip.wav", json!({}))
        .await
        .unwrap();
    let billed = seconds(&usage, ServiceUnit::AudioInSeconds).unwrap();
    assert!(
        billed > Decimal::new(49, 2) && billed < Decimal::new(51, 2),
        "{billed}"
    );
    rig.seen(|seen| {
        assert!(
            (15_800..=16_200).contains(&seen.audio_bytes),
            "{}",
            seen.audio_bytes
        )
    });
}

#[tokio::test]
async fn what_cannot_be_sent_is_refused_before_any_connection() {
    let rig = Rig::new(final_results()).await;
    let target = rig.target();
    let cases = [
        ("not audio at all".as_bytes().to_vec(), json!({})),
        (wav(RATE, 0.1), json!({"prompt": "context"})),
        (wav(RATE, 0.1), json!({"response_format": "srt"})),
        (wav(RATE, 0.1), json!({"stream": true})),
        (wav(RATE, 0.1), json!({"riva_offline": "maybe"})),
        (wav(RATE, 0.1), json!({"max_alternatives": 0})),
        (wav(RATE, 0.1), json!({"use_ssl": true})),
        (
            wav(RATE, 0.1),
            json!({"endpointing_config": {"unknown": 1}}),
        ),
    ];
    for (audio, extra) in cases {
        let error = rig
            .transcribe(&target, audio, "clip.wav", extra.clone())
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{extra}"
        );
    }
    rig.seen(|seen| assert_eq!(seen.streaming_calls + seen.offline_calls, 0));
}

#[tokio::test]
async fn the_connector_refuses_a_private_address_of_an_organizations_deployment() {
    let rig = Rig::new(final_results()).await;
    let org = Target::owned(
        PROVIDER_ID,
        &rig.base.replace("http:", "https:"),
        MODEL,
        Some(OrgId::new(Ulid::new())),
        DeploymentParams::default(),
    );
    let error = rig
        .transcribe(&org, wav(RATE, 0.1), "clip.wav", json!({}))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Connection, false)
    );
    rig.seen(|seen| assert_eq!(seen.streaming_calls, 0));
}

#[tokio::test]
async fn a_server_error_is_mapped_through_the_http_equivalent_of_its_status() {
    let cases = [
        (
            Code::Unauthenticated,
            "bad key",
            401,
            UpstreamErrorClass::Auth,
        ),
        (
            Code::ResourceExhausted,
            "quota",
            429,
            UpstreamErrorClass::RateLimited,
        ),
        (
            Code::InvalidArgument,
            "bad config",
            400,
            UpstreamErrorClass::BadRequest,
        ),
    ];
    for (code, message, http, class) in cases {
        let rig = Rig::new(Answer::Fail(code, message.to_owned())).await;
        let target = rig.target();
        let error = rig
            .transcribe(&target, wav(RATE, 0.1), "clip.wav", json!({}))
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.status, error.sent),
            (class, Some(http), true),
            "{code:?}"
        );
        assert_eq!(error.provider_code.as_deref(), Some(code_name(code)));
    }
}

fn code_name(code: Code) -> &'static str {
    match code {
        Code::Unauthenticated => "UNAUTHENTICATED",
        Code::ResourceExhausted => "RESOURCE_EXHAUSTED",
        Code::InvalidArgument => "INVALID_ARGUMENT",
        _ => "OTHER",
    }
}

#[tokio::test]
async fn a_message_the_server_found_too_large_is_the_clients_413() {
    let rig = Rig::new(Answer::Fail(
        Code::ResourceExhausted,
        "Received message larger than max (9 vs. 4)".to_owned(),
    ))
    .await;
    let target = rig.target();
    let error = rig
        .transcribe(
            &target,
            wav(RATE, 0.1),
            "clip.wav",
            json!({"riva_offline": true}),
        )
        .await
        .unwrap_err();
    assert_eq!(error.status, Some(413));
}

#[tokio::test]
async fn a_model_without_a_catalog_price_is_refused_at_admission() {
    let rig = Rig::new(final_results()).await;
    let target = rig.target();
    let body = MediaBody::Transcription(Staged {
        fields: serde_json::from_value(json!({"model": MODEL})).unwrap(),
        files: vec![StagedFile {
            field: "file".to_owned(),
            filename: Some("a.wav".to_owned()),
            content_type: Some("audio/wav".to_owned()),
            data: Bytes::from_static(b"x"),
            duration_seconds: Some(Decimal::ONE),
            dimensions: None,
        }],
    });
    let refused = rig
        .adapter
        .bound(&target.view(), &frozen(FrozenBody::Media(body)), &price())
        .unwrap_err();
    assert_eq!((refused.unit, refused.reason), ("cost", "price_missing"));
    assert!(
        refused.refused_under_every_scope(),
        "refused with or without a hard budget"
    );
    assert_eq!(rig.adapter.id().0, PROVIDER_ID);
}

#[tokio::test]
async fn plaintext_is_refused_for_an_organization_and_for_a_credential() {
    let rig = Rig::new(final_results()).await;
    let org = Target::owned(
        PROVIDER_ID,
        &rig.base,
        MODEL,
        Some(OrgId::new(Ulid::new())),
        DeploymentParams::default(),
    );
    let global = rig.target();
    let refused = [
        rig.transcribe(&org, wav(RATE, 0.1), "clip.wav", json!({}))
            .await,
        rig.transcribe_with(&bearer(), &global, wav(RATE, 0.1), "clip.wav", json!({}))
            .await,
    ];
    for result in refused {
        let error = result.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false)
        );
    }
    rig.seen(|seen| assert_eq!(seen.streaming_calls, 0));
}

#[tokio::test]
async fn plaintext_is_allowed_for_a_global_deployment_without_a_credential() {
    let rig = Rig::new(final_results()).await;
    let global = rig.target();
    rig.transcribe(&global, wav(RATE, 0.1), "clip.wav", json!({}))
        .await
        .unwrap();
    rig.seen(|seen| {
        assert_eq!(seen.streaming_calls, 1);
        assert_eq!(seen.authorization, None);
    });
}
