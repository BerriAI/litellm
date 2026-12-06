//! `sagemaker_chat` and `sagemaker_nova`: chat on a SageMaker endpoint whose container speaks the
//! OpenAI Messages shape (reference gateway `litellm/llms/sagemaker/chat` and `nova`, read
//! 2026-12-02). The upstream is the `Fake` of the parent module (narrow D2 exception): the
//! request mapping, SigV4 scope, host rules, record framing across `PayloadPart` events and the
//! cost bound are checked against a real socket; no bytes are claimed to be SageMaker's.

use litellm_infra_providers_aws::{
    PARAM_HF_MODEL_NAME, PARAM_INFERENCE_COMPONENT, SAGEMAKER_CHAT_ID, SAGEMAKER_NOVA_ID,
    SagemakerChatAdapter,
};

use super::p5_aws_services::{Rejecting, organization};
use super::*;

const ENDPOINT: &str = "my-endpoint";
const REGION: [(&str, &str); 1] = [("region", "us-east-1")];

/// Prices every model as the catalog's `sagemaker/meta-textgeneration-llama-2-13b-f`.
struct Priced;

impl PriceLookup for Priced {
    fn model(&self, _: &PriceVersion, _: &ProviderId, _: &str) -> Option<Arc<CatalogEntry>> {
        catalog()
            .entry("sagemaker/meta-textgeneration-llama-2-13b-f")
            .cloned()
            .map(Arc::new)
    }
}

fn deps(prices: Arc<dyn PriceLookup>) -> BedrockDeps {
    BedrockDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: loopback(),
        prices,
        clock: Arc::new(FixedClock),
        ids: Arc::new(Ulids),
        estimate_margin_permille: 0,
    }
}

fn adapter(nova: bool) -> SagemakerChatAdapter {
    let deps = deps(Arc::new(RealCatalog));
    if nova {
        SagemakerChatAdapter::nova(deps).unwrap()
    } else {
        SagemakerChatAdapter::chat(deps).unwrap()
    }
}

async fn run(
    adapter: &SagemakerChatAdapter,
    target: &Target,
    body: Value,
    credentials: &ResolvedCredentials,
) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
    let view = target.view();
    let span = tracing::Span::none();
    adapter
        .chat(call(
            serde_json::from_value(body).unwrap(),
            &view,
            credentials,
            &span,
        ))
        .await
}

fn request() -> Value {
    json!({"model": "client", "max_tokens": 20, "temperature": 0.5,
           "messages": [{"role": "user", "content": "hi"}]})
}

fn completion(text: &str) -> Value {
    json!({
        "id": "chatcmpl-1", "object": "chat.completion", "created": 1700000000, "model": "tgi",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12}
    })
}

fn payload(bytes: &[u8]) -> Vec<u8> {
    message("event", ":event-type", "PayloadPart", bytes)
}

fn chunk_record(content: Option<&str>, finish: Value, usage: Value) -> String {
    let delta = content.map_or(json!({}), |text| json!({"content": text}));
    let mut record = json!({
        "id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "tgi",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]
    });
    if !usage.is_null() {
        record["usage"] = usage;
        record["choices"] = json!([]);
    }
    format!("data: {record}\n\n")
}

/// `text` cut into `PayloadPart` events of `size` bytes, wherever that falls.
fn parts(text: &str, size: usize) -> Vec<Vec<u8>> {
    text.as_bytes().chunks(size).map(payload).collect()
}

fn texts(chunks: &[chat::Chunk]) -> String {
    chunks
        .iter()
        .flat_map(|chunk| chunk.choices.iter())
        .filter_map(|choice| choice.delta.content.value().cloned())
        .collect()
}

#[tokio::test]
async fn chat_posts_the_openai_body_without_model_or_stream_signed_for_sagemaker() {
    let fake = Fake::start(vec![json_reply(&completion("fine"))]).await;
    let target = Target::new(&fake.base, ENDPOINT, &REGION);
    let (response, usage) = complete(run(&adapter(false), &target, request(), &sigv4()).await);
    let sent = fake.only();
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/endpoints/my-endpoint/invocations")
    );
    let body = sent.json();
    assert!(body.get("model").is_none() && body.get("stream").is_none());
    assert_eq!(body["max_tokens"], 20);
    assert_eq!(body["messages"][0]["content"], "hi");
    assert!(
        sent.headers["authorization"].contains("/us-east-1/sagemaker/aws4_request"),
        "{}",
        sent.headers["authorization"]
    );
    assert_eq!(
        response.choices[0]
            .message
            .content
            .value()
            .map(String::as_str),
        Some("fine")
    );
    assert_eq!(usage.usage_source, UsageSource::Upstream);
    assert_eq!((usage.input_uncached, usage.output_text), (9, 3));
}

#[tokio::test]
async fn the_chat_variant_sends_the_served_model_name_and_nova_never_sends_a_model() {
    let fake = Fake::start(vec![
        json_reply(&completion("a")),
        json_reply(&completion("b")),
    ])
    .await;
    let chat_target = Target::new(
        &fake.base,
        ENDPOINT,
        &[("region", "us-east-1"), (PARAM_HF_MODEL_NAME, "tgi-served")],
    );
    complete(run(&adapter(false), &chat_target, request(), &sigv4()).await);
    complete(run(&adapter(true), &chat_target, request(), &sigv4()).await);
    let seen = fake.requests();
    assert_eq!(seen[0].json()["model"], "tgi-served");
    assert!(seen[1].json().get("model").is_none());
}

#[tokio::test]
async fn nova_asks_for_a_stream_in_the_body_and_the_chat_variant_only_in_the_url() {
    let records = format!(
        "{}{}data: [DONE]\n\n",
        chunk_record(Some("x"), Value::Null, Value::Null),
        chunk_record(
            None,
            Value::Null,
            json!({"prompt_tokens": 2, "completion_tokens": 1})
        )
    );
    for nova in [true, false] {
        let fake = Fake::start(vec![Behavior::Stream(parts(&records, 4096))]).await;
        let target = Target::new(&fake.base, ENDPOINT, &REGION);
        let mut body = request();
        body["stream"] = json!(true);
        body["stream_options"] = json!({"include_usage": false});
        let stream = streaming(run(&adapter(nova), &target, body, &sigv4()).await);
        drain(stream).await;
        let sent = fake.only();
        assert_eq!(
            sent.path,
            "/endpoints/my-endpoint/invocations-response-stream"
        );
        let body = sent.json();
        assert_eq!(body.get("stream").is_some(), nova, "nova {nova}");
        assert_eq!(body["stream_options"], json!({"include_usage": true}));
        assert_eq!(sent.headers["accept"], "application/vnd.amazon.eventstream");
    }
}

#[tokio::test]
async fn the_inference_component_is_a_signed_header_and_must_be_a_plain_name() {
    let fake = Fake::start(vec![json_reply(&completion("x"))]).await;
    let target = Target::new(
        &fake.base,
        ENDPOINT,
        &[
            ("region", "us-east-1"),
            (PARAM_INFERENCE_COMPONENT, "component-1"),
        ],
    );
    complete(run(&adapter(false), &target, request(), &sigv4()).await);
    let sent = fake.only();
    assert_eq!(
        sent.headers["x-amzn-sagemaker-inference-component"],
        "component-1"
    );
    assert!(
        sent.headers["authorization"].contains("x-amzn-sagemaker-inference-component"),
        "the signature covers the header: {}",
        sent.headers["authorization"]
    );
    for bad in ["", "a b", "a\nb", &"x".repeat(64)] {
        let fake = Fake::start(vec![]).await;
        let target = Target::new(
            &fake.base,
            ENDPOINT,
            &[("region", "us-east-1"), (PARAM_INFERENCE_COMPONENT, bad)],
        );
        let error = failure(run(&adapter(false), &target, request(), &sigv4()).await);
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, false)
        );
        assert!(fake.requests().is_empty());
    }
}

#[tokio::test]
async fn only_the_parameters_the_container_documents_are_sent() {
    let fake = Fake::start(vec![json_reply(&completion("x"))]).await;
    let target = Target::new(&fake.base, ENDPOINT, &REGION);
    let mut body = request();
    body["top_k"] = json!(5);
    let error = failure(run(&adapter(false), &target, body.clone(), &sigv4()).await);
    assert_eq!(error.class, UpstreamErrorClass::BadRequest);
    assert!(fake.requests().is_empty());
    complete(run(&adapter(true), &target, body, &sigv4()).await);
    assert_eq!(fake.only().json()["top_k"], 5);

    let fake = Fake::start(vec![]).await;
    let target = Target::new(&fake.base, ENDPOINT, &REGION);
    let mut body = request();
    body["reasoning_effort"] = json!("low");
    let error = failure(run(&adapter(false), &target, body, &sigv4()).await);
    assert_eq!(error.class, UpstreamErrorClass::BadRequest);
    assert!(fake.requests().is_empty());
}

#[tokio::test]
async fn a_call_without_an_aws_identity_sends_nothing() {
    for credentials in [
        ResolvedCredentials::None,
        ResolvedCredentials::Header {
            name: http::HeaderName::from_static("authorization"),
            value: SecretValue::new("Bearer client-key"),
        },
    ] {
        let fake = Fake::start(vec![]).await;
        let target = Target::new(&fake.base, ENDPOINT, &REGION);
        let error = failure(run(&adapter(false), &target, request(), &credentials).await);
        assert_eq!((error.class, error.sent), (UpstreamErrorClass::Auth, false));
        assert!(fake.requests().is_empty());
    }
}

#[tokio::test]
async fn an_organizations_endpoint_must_be_an_official_runtime_sagemaker_host() {
    for (base, official) in [
        ("https://runtime.sagemaker.us-east-1.amazonaws.com", true),
        (
            "https://runtime-fips.sagemaker.us-east-1.amazonaws.com",
            true,
        ),
        (
            "https://runtime.sagemaker.cn-north-1.amazonaws.com.cn",
            true,
        ),
        ("https://sagemaker.us-east-1.amazonaws.com", false),
        (
            "https://runtime.sagemaker.us-east-1.attacker.example",
            false,
        ),
        (
            "https://runtime.sagemaker.us-east-1.amazonaws.com:8443",
            false,
        ),
        ("http://runtime.sagemaker.us-east-1.amazonaws.com", false),
        ("https://runtime.bedrock.us-east-1.amazonaws.com", false),
    ] {
        let mut target = Target::new(base, ENDPOINT, &[]);
        organization(&mut target);
        let (signer, credentials) = Rejecting::new();
        let error = failure(run(&adapter(false), &target, request(), &credentials).await);
        let seen = signer.seen();
        if official {
            assert_eq!(error.class, UpstreamErrorClass::Auth, "{base}");
            assert_eq!(seen.len(), 1, "{base}");
            assert_eq!(seen[0].0, "sagemaker", "{base}");
            assert!(seen[0].2.contains("sagemaker"), "{base}");
        } else {
            assert_eq!(error.class, UpstreamErrorClass::Server, "{base}");
            assert!(seen.is_empty(), "nothing is signed for {base}");
        }
    }
}

#[tokio::test]
async fn a_complete_answer_without_the_envelope_gets_the_gateways_and_an_error_body_fails() {
    let fake = Fake::start(vec![
        json_reply(&json!({"choices": [{"index": 0,
            "message": {"role": "assistant", "content": "bare"}, "finish_reason": "stop"}]})),
        json_reply(&json!({"error": {"code": 429}})),
        json_reply(&json!({"choices": []})),
        json_reply(&json!({"nonsense": true})),
    ])
    .await;
    let target = Target::new(&fake.base, ENDPOINT, &REGION);
    let (response, usage) = complete(run(&adapter(false), &target, request(), &sigv4()).await);
    assert_eq!(response.model, ENDPOINT);
    assert_eq!(response.object, "chat.completion");
    assert!(response.id.starts_with("chatcmpl-"));
    assert_eq!(usage.usage_source, UsageSource::Estimated);
    let limited = failure(run(&adapter(false), &target, request(), &sigv4()).await);
    assert_eq!(limited.class, UpstreamErrorClass::RateLimited);
    for _ in 0..2 {
        let error = failure(run(&adapter(false), &target, request(), &sigv4()).await);
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true)
        );
    }
}

#[tokio::test]
async fn records_cut_anywhere_across_payload_parts_are_reassembled_including_split_characters() {
    let records = format!(
        ": comment\nevent: message\n{}{}{}data: [DONE]\n\n",
        chunk_record(Some("h\u{e9}llo "), Value::Null, Value::Null),
        chunk_record(Some("w\u{f6}rld"), json!("stop"), Value::Null),
        chunk_record(
            None,
            Value::Null,
            json!({"prompt_tokens": 7, "completion_tokens": 4, "total_tokens": 11})
        ),
    );
    for size in [1, 3, 7, 64, 4096] {
        let fake = Fake::start(vec![Behavior::Stream(parts(&records, size))]).await;
        let target = Target::new(&fake.base, ENDPOINT, &REGION);
        let mut body = request();
        body["stream"] = json!(true);
        let drained = drain(streaming(
            run(&adapter(false), &target, body, &sigv4()).await,
        ))
        .await;
        assert!(drained.error.is_none(), "size {size}: {:?}", drained.error);
        assert_eq!(
            texts(&drained.chunks),
            "h\u{e9}llo w\u{f6}rld",
            "size {size}"
        );
        let usage = drained.usage.expect("usage");
        assert_eq!(usage.usage_source, UsageSource::Upstream, "size {size}");
        assert_eq!(
            (usage.input_uncached, usage.output_text),
            (7, 4),
            "size {size}"
        );
    }
}

#[tokio::test]
async fn a_stream_that_ends_with_done_and_no_usage_settles_as_estimated() {
    let records = format!(
        "{}data: [DONE]\n\n",
        chunk_record(Some("x"), json!("stop"), Value::Null)
    );
    let fake = Fake::start(vec![Behavior::Stream(parts(&records, 5))]).await;
    let target = Target::new(&fake.base, ENDPOINT, &REGION);
    let mut body = request();
    body["stream"] = json!(true);
    let drained = drain(streaming(
        run(&adapter(false), &target, body, &sigv4()).await,
    ))
    .await;
    assert!(drained.error.is_none());
    assert_eq!(texts(&drained.chunks), "x");
    assert_eq!(drained.usage.unwrap().usage_source, UsageSource::Estimated);
}

#[tokio::test]
async fn a_stream_cut_before_done_or_inside_a_record_is_an_error_never_an_estimate() {
    let whole = chunk_record(Some("x"), Value::Null, Value::Null);
    let cases = [
        parts(&whole, 4096),
        parts(&whole[..whole.len() - 6], 4096),
        parts(&format!("{whole}data: [DONE"), 4096),
    ];
    for frames in cases {
        let fake = Fake::start(vec![Behavior::Stream(frames)]).await;
        let target = Target::new(&fake.base, ENDPOINT, &REGION);
        let mut body = request();
        body["stream"] = json!(true);
        let drained = drain(streaming(
            run(&adapter(false), &target, body, &sigv4()).await,
        ))
        .await;
        let error = drained.error.expect("an error");
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Connection, true)
        );
        assert!(drained.usage.is_none());
    }
}

#[tokio::test]
async fn streamed_failures_are_classified_and_end_the_stream() {
    let after_text = chunk_record(Some("x"), Value::Null, Value::Null);
    let cases: Vec<(Vec<Vec<u8>>, UpstreamErrorClass)> = vec![
        (
            vec![payload(br#"data: {"error": {"code": 429}}"#)],
            UpstreamErrorClass::RateLimited,
        ),
        (
            vec![payload(br#"{"error": "x", "error_type": "validation"}"#)],
            UpstreamErrorClass::BadRequest,
        ),
        (
            vec![payload(br#"{"error": "x", "error_type": "overloaded"}"#)],
            UpstreamErrorClass::RateLimited,
        ),
        (
            vec![
                payload(after_text.as_bytes()),
                payload(br#"{"details": {"finish_reason": "error"}, "choices": []}"#),
            ],
            UpstreamErrorClass::Server,
        ),
        (
            vec![payload(br#"{"error": "unclassified"}"#)],
            UpstreamErrorClass::Server,
        ),
        (
            vec![exception("throttlingException")],
            UpstreamErrorClass::RateLimited,
        ),
        (
            vec![message("event", ":event-type", "Other", b"{}")],
            UpstreamErrorClass::Server,
        ),
        (
            vec![payload(b"not json at all, longer than any framing token")],
            UpstreamErrorClass::Server,
        ),
    ];
    for (frames, class) in cases {
        let fake = Fake::start(vec![Behavior::Stream(frames)]).await;
        let target = Target::new(&fake.base, ENDPOINT, &REGION);
        let mut body = request();
        body["stream"] = json!(true);
        let drained = drain(streaming(
            run(&adapter(true), &target, body, &sigv4()).await,
        ))
        .await;
        let error = drained.error.expect("an error");
        assert_eq!((error.class, error.sent), (class, true));
        assert!(drained.usage.is_none());
    }
}

fn frozen_chat() -> FrozenRequest {
    FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Chat(serde_json::from_value(request()).unwrap()),
        raw: Bytes::new(),
        input_tokens: None,
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    }
}

#[test]
fn a_priced_endpoint_is_unbounded_and_an_unpriced_one_is_refused_for_its_price() {
    let target = Target::new("http://127.0.0.1:1", ENDPOINT, &REGION);
    let unpriced = adapter(false)
        .bound(&target.view(), &frozen_chat(), &price())
        .unwrap_err();
    assert_eq!(unpriced.reason, "price_missing");
    for nova in [false, true] {
        let deps = deps(Arc::new(Priced));
        let priced = if nova {
            SagemakerChatAdapter::nova(deps).unwrap()
        } else {
            SagemakerChatAdapter::chat(deps).unwrap()
        };
        let error = priced
            .bound(&target.view(), &frozen_chat(), &price())
            .unwrap_err();
        assert_eq!(error.reason, "output_cap_not_enforced", "nova {nova}");
    }
}

/// Ruling 118: the price comes before the protocol, so an unpriced endpoint asked for a body it
/// does not serve is refused under every scope.
#[test]
fn an_unpriced_endpoint_is_refused_for_its_price_before_a_body_it_does_not_serve() {
    let target = Target::new("http://127.0.0.1:1", ENDPOINT, &REGION);
    let completion = FrozenRequest {
        body: FrozenBody::Completions(
            serde_json::from_value(json!({"model": "m", "prompt": "hi"})).unwrap(),
        ),
        ..frozen_chat()
    };
    let refused = adapter(false)
        .bound(&target.view(), &completion, &price())
        .unwrap_err();
    assert_eq!((refused.unit, refused.reason), ("cost", "price_missing"));
    assert!(refused.refused_under_every_scope());
}

#[test]
fn the_adapters_report_their_own_ids_and_serve_chat_only() {
    for (nova, id) in [(false, SAGEMAKER_CHAT_ID), (true, SAGEMAKER_NOVA_ID)] {
        let adapter = adapter(nova);
        assert_eq!(adapter.id().0, id);
        let ports = adapter.ports();
        assert!(ports.chat.is_some());
        assert!(ports.messages.is_none() && ports.embeddings.is_none());
    }
}
