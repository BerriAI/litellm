//! The services the compat sample specs add (plan P5 Task 18, design §7.4.2): groq audio, together_ai
//! rerank, fireworks_ai Responses, mistral transcription and xai image generation and speech to
//! text. Each request is checked against the spec the gateway ships, not a stand-in. Wire facts come
//! from the vendors' API references (groq console, docs.together.ai, docs.fireworks.ai,
//! docs.mistral.ai, docs.x.ai), checked 2026-11-11, doc examples, not recorded. Prices come from the
//! real catalog.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use bytes::Bytes;
use futures_util::StreamExt;
use litellm_domain::cost::backfill::parse_model_prices;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::catalog::{CatalogDocument, CatalogEntry, parse_document};
use litellm_domain::cost::meter::{InputUnit, Meter, OutputUnit};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceUnit, Usage};
use litellm_infra_providers_compat::BUILTIN_SPECS;
use litellm_infra_providers_compat::adapter::CompatAdapter;
use litellm_infra_providers_compat::spec::{ProviderSpec, spec_hash};
use litellm_ports::media::{MediaBody, Staged, StagedFile};
use litellm_ports::provider::{
    AudioProvider, CostBoundProvider, FrozenBody, ImagesProvider, ModerationsProvider, Outcome,
    PriceLookup, ProviderId, RerankProvider, ResolvedCredentials, ResponsesProvider, Upload,
    UploadPart,
};
use litellm_protocol::{audio, images, moderations, rerank, responses};
use litellm_test_suite::pg::TestDb;
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::{Value, json};

use super::p5_services::{adapter, adapter_priced, frozen};
use super::wire::{SECRET, Target, call, price};

const SERVICES: [(&str, &[&str]); 61] = [
    ("deepseek", &["search"]),
    ("groq", &["audio_speech", "audio_transcription"]),
    ("nscale", &["images_generate"]),
    ("scaleway", &["audio_transcription", "rerank"]),
    (
        "mistral",
        &[
            "audio_speech",
            "audio_transcription",
            "batches",
            "files",
            "moderations",
            "ocr",
        ],
    ),
    ("together_ai", &["rerank"]),
    (
        "xai",
        &[
            "audio_transcription",
            "batches",
            "files",
            "images_generate",
            "video_create",
        ],
    ),
    ("fireworks_ai", &["decisions", "rerank"]),
    ("eu_jev", &["decisions"]),
    ("nace", &["decisions"]),
    ("laya", &["decisions"]),
    ("bespoke", &["decisions"]),
    ("cloudflare", &["decisions", "extraction"]),
    ("typesafe", &["decisions"]),
    ("ovhcloud", &["audio_transcription"]),
    (
        "hosted_vllm",
        &[
            "audio_transcription",
            "decisions",
            "images_edit",
            "rerank",
            "video_create",
        ],
    ),
    ("databricks", &["decisions"]),
    ("lm_studio", &["decisions"]),
    (
        "openrouter",
        &["decisions", "images_edit", "images_generate"],
    ),
    ("perplexity", &["decisions"]),
    ("jina_ai", &["rerank"]),
    ("tavily", &["search"]),
    ("exa_ai", &["search"]),
    ("firecrawl", &["search"]),
    ("linkup", &["search"]),
    ("parallel_ai", &["search"]),
    ("you_com", &["search"]),
    ("fastcrw", &["search"]),
    ("voyage", &["rerank"]),
    ("recraft", &["images_generate"]),
    ("infinity", &["rerank"]),
    ("serper", &["search"]),
    ("nimble", &["search"]),
    ("brave", &["search"]),
    ("searchapi", &["search"]),
    ("searxng", &["search"]),
    ("tinyfish", &["search"]),
    ("apiserpent", &["search"]),
    ("dataforseo", &["search"]),
    ("google_pse", &["search"]),
    ("duckduckgo", &["search"]),
    ("black_forest_labs", &["images_generate"]),
    ("fal_ai", &["images_generate"]),
    ("runwayml", &["images_generate"]),
    ("deepgram", &["audio_transcription"]),
    ("soniox", &["audio_transcription"]),
    ("elevenlabs", &["audio_speech", "audio_transcription"]),
    ("azure_speech", &["audio_speech"]),
    ("topaz", &["images_variation"]),
    ("stability", &["images_generate"]),
    (
        "dashscope",
        &[
            "audio_speech",
            "images_edit",
            "images_generate",
            "rerank",
            "video_create",
        ],
    ),
    ("deepinfra", &["rerank"]),
    ("huggingface", &["rerank"]),
    ("minimax", &["audio_speech", "video_create"]),
    ("tencent", &["images_edit", "images_generate"]),
    (
        "edenai",
        &[
            "audio_speech",
            "audio_transcription",
            "images_generate",
            "video_create",
        ],
    ),
    ("cometapi", &["images_generate"]),
    ("modelscope", &["images_generate"]),
    ("nvidia_nim", &["rerank"]),
    ("litellm_proxy", &["images_edit", "images_generate"]),
    ("volcengine", &["video_create"]),
];

fn spec_text(id: &str) -> &'static str {
    BUILTIN_SPECS
        .iter()
        .find(|(spec, _)| *spec == id)
        .map(|(_, text)| *text)
        .unwrap()
}

struct Rig {
    server: RecordingServer,
    target: Target,
    adapter: CompatAdapter,
    creds: ResolvedCredentials,
}

impl Rig {
    async fn new(id: &str, model: &str) -> Rig {
        let server = RecordingServer::start().await.unwrap();
        let base = format!("{}/v1", server.base_url());
        let adapter = adapter(spec_text(id));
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

fn part(field: &str, data: &'static [u8]) -> UploadPart {
    UploadPart {
        field: field.to_owned(),
        filename: Some("a.wav".to_owned()),
        content_type: Some("audio/wav".to_owned()),
        body: futures_util::stream::once(std::future::ready(Ok(Bytes::from_static(data)))).boxed(),
    }
}

fn transcription(value: Value) -> audio::TranscriptionRequest {
    serde_json::from_value(value).unwrap()
}

async fn transcribe(rig: &Rig, reply: Reply) -> (audio::TranscriptionResponse, Usage) {
    rig.server.queue(reply);
    let span = tracing::Span::none();
    let view = rig.target.view();
    let upload = Upload {
        fields: transcription(json!({"model": "client-name", "language": "en"})),
        files: vec![part("file", b"RIFFdata")],
    };
    match rig
        .adapter
        .transcribe(call(upload, &view, &rig.creds, &span))
        .await
        .unwrap()
    {
        Outcome::Complete(response, usage) => (response, usage),
        Outcome::Stream(_) => panic!("a response, not a stream"),
    }
}

fn seconds(usage: &Usage) -> Option<Decimal> {
    usage
        .service
        .get(&ServiceUnit::AudioInSeconds)
        .map(|quantity| quantity.value())
}

fn staged_audio(duration: Option<Decimal>) -> MediaBody {
    MediaBody::Transcription(Staged {
        fields: transcription(json!({"model": "m"})),
        files: vec![StagedFile {
            field: "file".to_owned(),
            filename: Some("a.wav".to_owned()),
            content_type: Some("audio/wav".to_owned()),
            data: Bytes::from_static(b"x"),
            duration_seconds: duration,
            dimensions: None,
        }],
    })
}

fn meter(bound: &UpperBound, wanted: impl Fn(&Meter) -> bool) -> Option<Decimal> {
    bound
        .units
        .iter()
        .find(|(meter, _)| wanted(meter))
        .map(|(_, quantity)| quantity.value())
}

fn is_audio_second(meter: &Meter) -> bool {
    matches!(
        meter,
        Meter::Input(InputUnit::Second | InputUnit::AudioSecond)
    )
}

#[test]
fn existing_spec_hashes_change_only_where_a_service_was_added() {
    let expected: BTreeMap<&str, BTreeSet<&str>> = SERVICES
        .iter()
        .map(|(id, services)| (*id, services.iter().copied().collect()))
        .collect();
    for (id, text) in BUILTIN_SPECS {
        let spec = ProviderSpec::from_toml(text).unwrap();
        let declared: BTreeSet<&str> = spec.services.keys().map(|service| service.name()).collect();
        assert_eq!(
            declared,
            expected.get(id).cloned().unwrap_or_default(),
            "{id}"
        );
        let canonical = spec.canonical_toml().unwrap();
        assert_eq!(
            canonical.contains("[services."),
            !declared.is_empty(),
            "{id}"
        );
        let reparsed = ProviderSpec::from_toml(&canonical).unwrap();
        assert_eq!(
            spec_hash(&reparsed.canonical_toml().unwrap()),
            spec_hash(&canonical),
            "{id}"
        );
    }
}

#[tokio::test]
async fn groq_transcription_request_matches_declared_service() {
    let rig = Rig::new("groq", "whisper-large-v3").await;
    let (response, usage) = transcribe(&rig, Reply::json(200, &json!({"text": "hello"}))).await;
    assert_eq!(response.text, "hello");
    assert_eq!(
        seconds(&usage),
        None,
        "the default json answer reports no duration"
    );
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/audio/transcriptions");
    assert_eq!(
        sent.header("authorization"),
        Some(&*format!("Bearer {SECRET}"))
    );
    assert!(
        sent.header("content-type")
            .is_some_and(|ct| ct.starts_with("multipart/form-data; boundary="))
    );
    let body = sent.text();
    assert!(
        body.contains("name=\"model\"\r\n\r\nwhisper-large-v3\r\n"),
        "{body}"
    );
    assert!(body.contains("name=\"file\"; filename=\"a.wav\""), "{body}");

    let (_, verbose) = transcribe(
        &rig,
        Reply::json(
            200,
            &json!({"text": "hi", "duration": 7.5, "x_groq": {"id": "req_1"}}),
        ),
    )
    .await;
    assert_eq!(seconds(&verbose), Some(Decimal::new(75, 1)));
}

#[tokio::test]
async fn groq_speech_bound_uses_character_count() {
    let rig = Rig::new("groq", "canopylabs/orpheus-v1-english").await;
    let request: audio::SpeechRequest = serde_json::from_value(
        json!({"model": "g", "input": "hello", "voice": "austin", "response_format": "wav"}),
    )
    .unwrap();
    let bound = rig.bound(MediaBody::Speech(request.clone())).unwrap();
    let characters = meter(&bound, |m| {
        matches!(
            m,
            Meter::Input(InputUnit::Character) | Meter::Output(OutputUnit::Character)
        )
    });
    assert_eq!(characters, Some(Decimal::from(5)));
    assert!(bound.amount.amount() > Decimal::ZERO);

    rig.server.queue(Reply::bytes("audio/wav", b"RIFFaudio"));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let Outcome::Complete(audio, _) = rig
        .adapter
        .speech(call(request, &view, &rig.creds, &span))
        .await
        .unwrap()
    else {
        panic!("a response, not a stream");
    };
    assert_eq!(&audio[..], b"RIFFaudio");
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/audio/speech");
    assert_eq!(sent.json()["model"], "canopylabs/orpheus-v1-english");
    assert_eq!(sent.json()["response_format"], "wav");
}

#[tokio::test]
async fn mistral_transcription_settles_at_the_bound() {
    let rig = Rig::new("mistral", "voxtral-mini-transcribe-3").await;
    let reply = json!({
        "text": "hello", "language": "en", "model": "voxtral-mini-latest", "segments": [],
        "usage": {"prompt_audio_seconds": 203, "prompt_tokens": 4, "completion_tokens": 635, "total_tokens": 3264}
    });
    let (response, usage) = transcribe(&rig, Reply::json(200, &reply)).await;
    assert_eq!(response.text, "hello");
    assert!(
        usage.service.is_empty() && usage.audio_in == 0 && usage.input_uncached == 0,
        "no figure is taken from a usage object the engine does not map"
    );
    assert_eq!(rig.server.requests()[0].path, "/v1/audio/transcriptions");

    let bound = rig.bound(staged_audio(Some(Decimal::from(90)))).unwrap();
    assert_eq!(meter(&bound, is_audio_second), Some(Decimal::from(90)));
}

#[tokio::test]
async fn together_ai_rerank_bills_the_declared_unit() {
    let rig = Rig::new("together_ai", "Salesforce/Llama-Rank-V1").await;
    let reply = json!({
        "object": "rerank", "id": "r1", "model": "Salesforce/Llama-Rank-V1",
        "results": [{"index": 1, "relevance_score": 0.8, "document": {"text": "b"}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 0, "total_tokens": 12}
    });
    rig.server.queue(Reply::json(200, &reply));
    let request: rerank::Request = serde_json::from_value(
        json!({"model": "group", "query": "q", "documents": ["a", "b"], "top_n": 1}),
    )
    .unwrap();
    let span = tracing::Span::none();
    let view = rig.target.view();
    let (response, usage) = rig
        .adapter
        .rerank(call(request.clone(), &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(response.results[0].index, 1);
    assert!(usage.service.is_empty());
    assert_eq!(usage.input_uncached, 0, "no billed figure is invented");
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/rerank");
    assert_eq!(
        sent.json(),
        json!({"model": "Salesforce/Llama-Rank-V1", "query": "q", "documents": ["a", "b"], "top_n": 1})
    );

    let bound = rig.bound(MediaBody::Rerank(request)).unwrap();
    assert!(bound.amount.amount() > Decimal::ZERO);
    assert!(
        meter(&bound, |m| matches!(m, Meter::Input(InputUnit::Token(_)))).is_some(),
        "a token-priced model is bounded in input tokens"
    );
}

#[tokio::test]
async fn fireworks_ai_responses_forces_store_false() {
    let rig = Rig::new("fireworks_ai", "qwen3-235b-a22b").await;
    let reply = json!({
        "id": "resp_1", "object": "response", "model": "m", "status": "completed",
        "output": [], "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7}
    });
    let span = tracing::Span::none();
    let view = rig.target.view();
    for stored in [json!(null), json!(true)] {
        rig.server.queue(Reply::json(200, &reply));
        let mut body = json!({"model": "group", "input": "hi"});
        if !stored.is_null() {
            body["store"] = stored;
        }
        let request: responses::Request = serde_json::from_value(body).unwrap();
        rig.adapter
            .responses(call(request, &view, &rig.creds, &span))
            .await
            .unwrap();
    }
    for sent in rig.server.requests() {
        assert_eq!(sent.path, "/v1/responses");
        assert_eq!(sent.json()["store"], json!(false));
        assert_eq!(
            sent.json()["model"],
            "accounts/fireworks/models/qwen3-235b-a22b"
        );
    }
}

#[tokio::test]
async fn xai_image_generation_counts_the_images_it_returns() {
    let rig = Rig::new("xai", "grok-imagine-image").await;
    rig.server.queue(Reply::json(
        200,
        &json!({"data": [{"url": "https://x.ai/a.png"}, {"url": "https://x.ai/b.png"}]}),
    ));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let request: images::GenerateRequest =
        serde_json::from_value(json!({"model": "group", "prompt": "a cat", "n": 2})).unwrap();
    let Outcome::Complete(response, usage) = rig
        .adapter
        .generate(call(request, &view, &rig.creds, &span))
        .await
        .unwrap()
    else {
        panic!("a response, not a stream");
    };
    assert_eq!(response.data.len(), 2);
    let produced: Decimal = usage
        .service
        .iter()
        .filter(|(unit, _)| matches!(unit, ServiceUnit::ImageCount { .. }))
        .map(|(_, quantity)| quantity.value())
        .sum();
    assert_eq!(produced, Decimal::from(2));
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/images/generations");
    assert_eq!(
        sent.json(),
        json!({"model": "grok-imagine-image", "prompt": "a cat", "n": 2})
    );
}

#[tokio::test]
async fn xai_transcription_goes_to_stt_and_is_metered_by_duration() {
    let rig = Rig::new("xai", "grok-voice-transcribe-2.0").await;
    let reply = json!({"text": "hello", "language": "en", "duration": 12.25, "words": []});
    let (response, usage) = transcribe(&rig, Reply::json(200, &reply)).await;
    assert_eq!(response.text, "hello");
    assert_eq!(seconds(&usage), Some(Decimal::new(1225, 2)));
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/stt");
    let body = sent.text();
    let model_at = body.find("name=\"model\"").unwrap();
    let file_at = body.find("name=\"file\"").unwrap();
    assert!(model_at < file_at, "option fields precede the file: {body}");

    let bound = rig.bound(staged_audio(Some(Decimal::from(60)))).unwrap();
    assert_eq!(meter(&bound, is_audio_second), Some(Decimal::from(60)));
}

struct Overlaid(CatalogDocument);

impl PriceLookup for Overlaid {
    fn model(
        &self,
        _: &PriceVersion,
        provider: &ProviderId,
        model: &str,
    ) -> Option<Arc<CatalogEntry>> {
        litellm_app::catalog::lookup(&self.0, &provider.0, model)
            .cloned()
            .map(Arc::new)
    }
}

async fn catalog_with_seeded_overrides() -> CatalogDocument {
    let db = TestDb::fresh("p5_s1_seeded_overrides").unwrap();
    let pool = db.pool().await.unwrap();
    let seeded = sqlx::query!(
        "SELECT revision, content FROM price_override_versions ORDER BY revision DESC LIMIT 1"
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(seeded.revision, 0);
    let content = seeded.content;
    let parsed = parse_model_prices(&content).unwrap();
    assert!(parsed.rejected.is_empty(), "{:?}", parsed.rejected);
    let base = parse_document(&std::fs::read(litellm_test_suite::catalog_path()).unwrap()).unwrap();
    base.with_price_overrides(&parsed.prices)
}

fn image_bound(adapter: &CompatAdapter, model: &str, n: u32) -> Result<UpperBound, Unboundable> {
    let target = Target::new("xai", "https://api.x.ai/v1", model);
    let request: images::GenerateRequest =
        serde_json::from_value(json!({"model": model, "prompt": "a cat", "n": n})).unwrap();
    adapter.bound(
        &target.view(),
        &frozen(FrozenBody::Media(MediaBody::ImageGeneration(request))),
        &price(),
    )
}

#[tokio::test]
async fn xai_image_generation_is_bounded_by_the_seeded_output_rate_and_other_models_fail_closed() {
    let seeded = adapter_priced(
        spec_text("xai"),
        Arc::new(Overlaid(catalog_with_seeded_overrides().await)),
    );
    let one = image_bound(&seeded, "grok-imagine-image", 1).unwrap();
    let three = image_bound(&seeded, "grok-imagine-image", 3).unwrap();
    assert!(one.amount.amount() > Decimal::ZERO);
    assert_eq!(
        three.amount.amount(),
        one.amount.amount() * Decimal::from(3)
    );
    assert!(image_bound(&seeded, "grok-imagine-image-2.0", 1).is_ok());

    let unseeded = adapter(spec_text("xai"));
    assert!(
        image_bound(&unseeded, "grok-imagine-image", 1).is_err(),
        "the catalog alone has no output image rate for xai"
    );
    assert!(
        image_bound(&seeded, "grok-imagine-image-quality", 1).is_err(),
        "a model the override does not price stays unboundable"
    );
}

fn unsent(error: &litellm_ports::provider::UpstreamError) -> (UpstreamErrorClass, bool) {
    (error.class, error.sent)
}

#[tokio::test]
async fn fireworks_ai_rerank_reads_results_from_data_and_usage_from_prompt_tokens() {
    let rig = Rig::new(
        "fireworks_ai",
        "accounts/fireworks/models/qwen3-reranker-8b",
    )
    .await;
    let reply = json!({
        "object": "list", "model": "accounts/fireworks/models/qwen3-reranker-8b",
        "data": [{"index": 1, "relevance_score": 0.9, "document": "b"}],
        "usage": {"prompt_tokens": 42, "total_tokens": 42}
    });
    rig.server.queue(Reply::json(200, &reply));
    let request: rerank::Request = serde_json::from_value(json!({
        "model": "group", "query": "q", "documents": ["a", {"text": "b"}], "top_n": 1,
        "return_documents": true, "task": "find"
    }))
    .unwrap();
    let span = tracing::Span::none();
    let view = rig.target.view();
    let (response, usage) = rig
        .adapter
        .rerank(call(request.clone(), &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(response.results.len(), 1);
    assert_eq!(response.results[0].index, 1);
    assert_eq!(response.results[0].relevance_score, 0.9);
    assert_eq!(response.results[0].document, Some(json!({"text": "b"})));
    assert_eq!(usage.input_uncached, 42);
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/rerank");
    assert_eq!(
        sent.json(),
        json!({
            "model": "accounts/fireworks/models/qwen3-reranker-8b", "query": "q",
            "documents": ["a", "b"], "top_n": 1, "return_documents": true, "task": "find"
        })
    );
    assert!(
        rig.bound(MediaBody::Rerank(request))
            .unwrap()
            .amount
            .amount()
            > Decimal::ZERO
    );

    rig.server.queue(Reply::json(
        200,
        &json!({"data": [{"index": 0, "relevance_score": 0.1}]}),
    ));
    let bare: rerank::Request =
        serde_json::from_value(json!({"model": "group", "query": "q", "documents": ["a"]}))
            .unwrap();
    let (_, unmetered) = rig
        .adapter
        .rerank(call(bare, &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(unmetered.input_uncached, 0, "no billed figure is invented");
}

#[tokio::test]
async fn fireworks_ai_rerank_refuses_what_its_wire_cannot_carry_before_sending() {
    let rig = Rig::new(
        "fireworks_ai",
        "accounts/fireworks/models/qwen3-reranker-8b",
    )
    .await;
    let span = tracing::Span::none();
    let view = rig.target.view();
    for extra in [
        json!({"rank_fields": ["title"]}),
        json!({"max_chunks_per_doc": 2}),
        json!({"max_tokens_per_doc": 100}),
        json!({"return_metadata": true}),
        json!({"documents": [{"text": "a", "title": "t"}]}),
        json!({"documents": [7]}),
    ] {
        let mut body = json!({"model": "group", "query": "q", "documents": ["a"]});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let request: rerank::Request = serde_json::from_value(body).unwrap();
        let error = rig
            .adapter
            .rerank(call(request, &view, &rig.creds, &span))
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    }
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn mistral_tts_sends_voice_id_and_decodes_the_base64_audio() {
    let rig = Rig::new("mistral", "voxtral-mini-tts-latest").await;
    let encoded = "SUQzYXVkaW8=";
    rig.server
        .queue(Reply::json(200, &json!({"audio_data": encoded})));
    let request: audio::SpeechRequest = serde_json::from_value(json!({
        "model": "group", "input": "hello", "voice": {"id": "v1"}, "response_format": "mp3",
        "prompt_cache_key": "k"
    }))
    .unwrap();
    let bound = rig.bound(MediaBody::Speech(request.clone())).unwrap();
    assert!(bound.amount.amount() > Decimal::ZERO);
    let span = tracing::Span::none();
    let view = rig.target.view();
    let Outcome::Complete(audio, usage) = rig
        .adapter
        .speech(call(request, &view, &rig.creds, &span))
        .await
        .unwrap()
    else {
        panic!("a response, not a stream");
    };
    assert_eq!(&audio[..], b"ID3audio");
    assert!(usage.service.is_empty(), "the response names no usage");
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/audio/speech");
    assert_eq!(
        sent.json(),
        json!({
            "model": "voxtral-mini-tts-latest", "input": "hello", "voice_id": "v1",
            "response_format": "mp3", "prompt_cache_key": "k"
        })
    );

    rig.server
        .queue(Reply::json(200, &json!({"audio_data": "not base64!"})));
    let request: audio::SpeechRequest =
        serde_json::from_value(json!({"model": "g", "input": "hi", "voice": "v1"})).unwrap();
    let error = rig
        .adapter
        .speech(call(request, &view, &rig.creds, &span))
        .await
        .err()
        .unwrap();
    assert_eq!(unsent(&error), (UpstreamErrorClass::Server, true));
}

#[tokio::test]
async fn mistral_tts_refuses_what_its_wire_cannot_carry_before_sending() {
    let rig = Rig::new("mistral", "voxtral-mini-tts-latest").await;
    let span = tracing::Span::none();
    let view = rig.target.view();
    for extra in [
        json!({"speed": 1.5}),
        json!({"instructions": "calm"}),
        json!({"stream_format": "sse"}),
        json!({"ref_audio": "https://client.example/a.wav"}),
        json!({"voice": 3}),
    ] {
        let mut body = json!({"model": "group", "input": "hi", "voice": "v1"});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let request: audio::SpeechRequest = serde_json::from_value(body).unwrap();
        let error = rig
            .adapter
            .speech(call(request, &view, &rig.creds, &span))
            .await
            .err()
            .unwrap();
        assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    }
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn mistral_moderations_flag_a_result_when_any_category_is_set() {
    let rig = Rig::new("mistral", "mistral-moderation-2603").await;
    let reply = json!({
        "id": "m1", "model": "mistral-moderation-2603",
        "results": [
            {"categories": {"sexual": false, "pii": true}, "category_scores": {"sexual": 0.01, "pii": 0.97}},
            {"categories": {"sexual": false, "pii": false}, "category_scores": {"sexual": 0.0, "pii": 0.02}}
        ]
    });
    rig.server.queue(Reply::json(200, &reply));
    let request: moderations::Request =
        serde_json::from_value(json!({"model": "group", "input": ["a", "b"]})).unwrap();
    assert!(rig.bound(MediaBody::Moderations(request.clone())).is_ok());
    let span = tracing::Span::none();
    let view = rig.target.view();
    let (response, _) = rig
        .adapter
        .moderate(call(request, &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(
        response
            .results
            .iter()
            .map(|r| r.flagged)
            .collect::<Vec<_>>(),
        vec![true, false]
    );
    assert_eq!(response.results[0].category_scores["pii"], 0.97);
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/moderations");
    assert_eq!(
        sent.json(),
        json!({"model": "mistral-moderation-2603", "input": ["a", "b"]})
    );
}

#[tokio::test]
async fn voyage_rerank_sends_top_n_as_top_k_and_bills_the_total_tokens() {
    let rig = Rig::new("voyage", "rerank-2").await;
    rig.server.queue(Reply::json(
        200,
        &json!({
            "object": "list", "data": [{"index": 1, "relevance_score": 0.7, "document": "b"}],
            "usage": {"total_tokens": 31}
        }),
    ));
    let request: rerank::Request = serde_json::from_value(json!({
        "model": "group", "query": "q", "documents": ["a", {"text": "b"}], "top_n": 1,
        "return_documents": true
    }))
    .unwrap();
    let span = tracing::Span::none();
    let view = rig.target.view();
    let (response, usage) = rig
        .adapter
        .rerank(call(request, &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(response.results[0].index, 1);
    assert_eq!(response.results[0].document, Some(json!({"text": "b"})));
    assert_eq!(usage.input_uncached, 31);
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/rerank");
    assert_eq!(
        sent.json(),
        json!({
            "model": "rerank-2", "query": "q", "documents": ["a", "b"], "top_k": 1,
            "return_documents": true
        })
    );
}

#[tokio::test]
async fn voyage_rerank_refuses_what_its_wire_cannot_carry_before_sending() {
    let rig = Rig::new("voyage", "rerank-2").await;
    let span = tracing::Span::none();
    let view = rig.target.view();
    for extra in [
        json!({"rank_fields": ["title"]}),
        json!({"max_chunks_per_doc": 2}),
        json!({"truncation": true}),
        json!({"documents": [7]}),
    ] {
        let mut body = json!({"model": "group", "query": "q", "documents": ["a"]});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let request: rerank::Request = serde_json::from_value(body).unwrap();
        let error = rig
            .adapter
            .rerank(call(request, &view, &rig.creds, &span))
            .await
            .unwrap_err();
        assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    }
    assert!(rig.server.requests().is_empty());
}

#[tokio::test]
async fn recraft_image_generation_posts_under_the_v1_route_and_counts_the_images() {
    let mut rig = Rig::new("recraft", "recraftv3").await;
    rig.target = Target::new("recraft", &rig.server.base_url(), "recraftv3");
    rig.server.queue(Reply::json(
        200,
        &json!({"data": [{"url": "https://img.recraft.example/a.png"}, {"url": "https://img.recraft.example/b.png"}]}),
    ));
    let span = tracing::Span::none();
    let view = rig.target.view();
    let request: images::GenerateRequest =
        serde_json::from_value(json!({"model": "group", "prompt": "a fox", "n": 2})).unwrap();
    let Outcome::Complete(response, usage) = rig
        .adapter
        .generate(call(request, &view, &rig.creds, &span))
        .await
        .unwrap()
    else {
        panic!("a response, not a stream");
    };
    assert_eq!(response.data.len(), 2);
    let produced: Decimal = usage
        .service
        .iter()
        .filter(|(unit, _)| matches!(unit, ServiceUnit::ImageCount { .. }))
        .map(|(_, quantity)| quantity.value())
        .sum();
    assert_eq!(produced, Decimal::from(2));
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/images/generations");
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
}

#[tokio::test]
async fn infinity_rerank_sends_top_n_reads_the_string_documents_and_bills_the_total_tokens() {
    let rig = Rig::new("infinity", "bge-reranker").await;
    rig.server.queue(Reply::json(
        200,
        &json!({
            "id": "r-1", "results": [{"index": 1, "relevance_score": 0.7, "document": "b"}],
            "usage": {"prompt_tokens": 20, "total_tokens": 31}
        }),
    ));
    let request: rerank::Request = serde_json::from_value(json!({
        "model": "group", "query": "q", "documents": ["a", {"text": "b"}], "top_n": 1,
        "return_documents": true
    }))
    .unwrap();
    let span = tracing::Span::none();
    let view = rig.target.view();
    let (response, usage) = rig
        .adapter
        .rerank(call(request, &view, &rig.creds, &span))
        .await
        .unwrap();
    assert_eq!(response.id.as_deref(), Some("r-1"));
    assert_eq!(response.results[0].document, Some(json!({"text": "b"})));
    assert_eq!(usage.input_uncached, 31);
    let sent = &rig.server.requests()[0];
    assert_eq!(sent.path, "/v1/rerank");
    assert_eq!(
        sent.json(),
        json!({
            "model": "bge-reranker", "query": "q", "documents": ["a", "b"], "top_n": 1,
            "return_documents": true
        })
    );
}

#[tokio::test]
async fn infinity_runs_without_a_key_and_sends_none() {
    let rig = Rig::new("infinity", "bge-reranker").await;
    rig.server.queue(Reply::json(
        200,
        &json!({"results": [{"index": 0, "relevance_score": 0.1}]}),
    ));
    let request: rerank::Request =
        serde_json::from_value(json!({"model": "group", "query": "q", "documents": ["a"]}))
            .unwrap();
    let span = tracing::Span::none();
    let view = rig.target.view();
    rig.adapter
        .rerank(call(request, &view, &ResolvedCredentials::None, &span))
        .await
        .unwrap();
    assert!(rig.server.requests()[0].header("authorization").is_none());
}

#[tokio::test]
async fn infinity_refuses_a_rerank_field_its_wire_cannot_carry_and_fails_an_unreadable_answer() {
    let rig = Rig::new("infinity", "bge-reranker").await;
    let span = tracing::Span::none();
    let view = rig.target.view();
    let request: rerank::Request = serde_json::from_value(
        json!({"model": "group", "query": "q", "documents": ["a"], "rank_fields": ["t"]}),
    )
    .unwrap();
    let error = rig
        .adapter
        .rerank(call(request, &view, &rig.creds, &span))
        .await
        .unwrap_err();
    assert_eq!(unsent(&error), (UpstreamErrorClass::BadRequest, false));
    assert!(rig.server.requests().is_empty());
    rig.server.queue(Reply::json(200, &json!({"data": []})));
    let request: rerank::Request =
        serde_json::from_value(json!({"model": "group", "query": "q", "documents": ["a"]}))
            .unwrap();
    let error = rig
        .adapter
        .rerank(call(request, &view, &rig.creds, &span))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
}
