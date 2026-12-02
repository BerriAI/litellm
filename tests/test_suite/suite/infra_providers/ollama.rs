//! Task 32: the ollama adapter (design §7.3.8, D13, D14): the request each protocol sends to
//! `/api/chat`, `/api/generate`, `/api/embed` and `/api/tags`, the replies it reads, its failure
//! classes, its bounds, its cost bound and the network policy it sends through.
//!
//! Where no Ollama server is installed (E-LIVE-1) the upstream is `FakeOllama`, a local server
//! whose replies these tests write (narrow D2 exception: the adapter's mapping and bounds are
//! checked against a real socket, no bytes are claimed to be Ollama's). The `*_live` cases run
//! against a real Ollama named by `LITELLM_TEST_OLLAMA_URL`, `LITELLM_TEST_OLLAMA_MODEL` and
//! `LITELLM_TEST_OLLAMA_EMBED_MODEL`, and skip (recorded in `skipped.tsv`) without them.

use std::net::IpAddr;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use ipnet::IpNet;
use litellm_domain::cost::catalog::{CatalogDocument, CatalogEntry, parse_document};
use litellm_domain::cost::meter::{InputUnit, Meter, OutputUnit, TokenKind};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::decisions::ir::{IrAnswer, IrRequest};
use litellm_domain::decisions::systemone;
use litellm_domain::ids::{CatalogVersionId, DeploymentId, ModelGroupId, OrgId};
use litellm_domain::money::Quantity;
use litellm_domain::router::policy::{DeploymentParams, Endpoint, UnsupportedPolicy};
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_providers_core::stream::MAX_NDJSON_LINE_BYTES;
use litellm_infra_providers_native::ollama::{
    MAX_RESPONSE_BYTES, MAX_TAGS_BYTES, OllamaAdapter, OllamaDeps, PARAM_DEFAULT_MAX_TOKENS,
    PARAM_NUM_CTX, PROVIDER_ID, TOKENIZER,
};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::config::DeploymentRow;
use litellm_ports::decisions::{DecisionsCall, DecisionsProvider};
use litellm_ports::media::MediaBody;
use litellm_ports::provider::{
    Call, ChatProvider, CompletionProvider, CostBoundProvider, DeploymentView, EmbeddingsProvider,
    FrozenBody, FrozenRequest, ModelListingProvider, Outcome, PriceLookup, Protocol, ProviderId,
    ResolvedCredentials, StreamItem, UpstreamError,
};
use litellm_protocol::{chat, completions, embeddings};
use litellm_test_suite::fake_ollama::{Behavior, FakeOllama, Step};
use litellm_test_suite::faults::{Fault, FaultProxy};
use litellm_test_suite::live;
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use url::Url;

const MODEL: &str = "llama3";
const CREATED_AT: &str = "2026-11-05T10:00:00Z";
const CREATED: u64 = 1_793_872_800;

fn catalog() -> &'static CatalogDocument {
    static DOC: OnceLock<CatalogDocument> = OnceLock::new();
    DOC.get_or_init(|| {
        let bytes = std::fs::read(litellm_test_suite::catalog_path()).unwrap();
        parse_document(&bytes).unwrap()
    })
}

/// Prices from the real catalog JSON, the way the production `SnapshotPrices` finds a model.
struct RealCatalog;

impl PriceLookup for RealCatalog {
    fn model(
        &self,
        _: &PriceVersion,
        provider: &ProviderId,
        model: &str,
    ) -> Option<Arc<CatalogEntry>> {
        litellm_app::catalog::lookup(catalog(), &provider.0, model)
            .cloned()
            .map(Arc::new)
    }
}

struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> jiff::Timestamp {
        "2026-11-05T09:00:00Z".parse().unwrap()
    }
}

struct Ulids;

impl IdGen for Ulids {
    fn ulid(&self) -> Ulid {
        Ulid::new()
    }
}

fn loopback() -> UrlPolicy {
    UrlPolicy::with_allowed(vec!["127.0.0.0/8".parse::<IpNet>().unwrap()])
}

fn adapter(policy: UrlPolicy) -> OllamaAdapter {
    OllamaAdapter::new(OllamaDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: policy,
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        ids: Arc::new(Ulids),
    })
}

fn price() -> PriceVersion {
    PriceVersion {
        catalog: CatalogVersionId::new(Ulid::new()),
        overrides: OverridesRevision(1),
    }
}

fn row(base: &str, model: &str, owner: Option<OrgId>, params: DeploymentParams) -> DeploymentRow {
    DeploymentRow {
        id: DeploymentId::new(Ulid::new()),
        model_group_id: ModelGroupId::new(Ulid::new()),
        owner_org: owner,
        provider: PROVIDER_ID.to_owned(),
        endpoint: Endpoint::Url {
            base_url: Url::parse(base).unwrap(),
        },
        upstream_model: model.to_owned(),
        protocol: None,
        weight: 1,
        region: None,
        tags: Vec::new(),
        params,
        credential_id: None,
        enabled: true,
        version: 1,
        rpm: None,
        tpm: None,
        ptu_count: None,
        cost_per_ptu_per_hour: None,
        subscription_account: None,

        lar1_type: None,
    }
}

fn timeouts(ttft_ms: u64) -> Timeouts {
    Timeouts {
        connect: Duration::from_secs(2),
        ttft: Duration::from_millis(ttft_ms),
        idle: Duration::from_millis(ttft_ms),
        total_non_stream: Duration::from_millis(ttft_ms),
    }
}

/// One deployment of the adapter under test.
struct Target {
    adapter: OllamaAdapter,
    row: DeploymentRow,
    base: Url,
}

impl Target {
    fn new(base: &str) -> Target {
        Target::with(
            adapter(loopback()),
            row(base, MODEL, None, DeploymentParams::default()),
        )
    }

    fn with(adapter: OllamaAdapter, row: DeploymentRow) -> Target {
        let Endpoint::Url { base_url } = &row.endpoint else {
            panic!("url endpoints only");
        };
        Target {
            adapter,
            base: base_url.clone(),
            row,
        }
    }

    fn view(&self) -> DeploymentView<'_> {
        DeploymentView {
            row: &self.row,
            captured_model: None,
            base_url: &self.base,
            provider_params: &self.row.params.provider,
            flags: None,
        }
    }

    async fn chat(
        &self,
        body: Value,
    ) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
        self.chat_with(body, timeouts(5_000), &ResolvedCredentials::None)
            .await
    }

    async fn chat_with(
        &self,
        body: Value,
        timeouts: Timeouts,
        credentials: &ResolvedCredentials,
    ) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
        let view = self.view();
        let span = tracing::Span::none();
        self.adapter
            .chat(call(
                serde_json::from_value(body).unwrap(),
                &view,
                credentials,
                timeouts,
                &span,
            ))
            .await
    }

    async fn complete(
        &self,
        body: Value,
    ) -> Result<Outcome<completions::Response, completions::Chunk>, UpstreamError> {
        let view = self.view();
        let span = tracing::Span::none();
        self.adapter
            .complete(call(
                serde_json::from_value(body).unwrap(),
                &view,
                &ResolvedCredentials::None,
                timeouts(5_000),
                &span,
            ))
            .await
    }

    async fn embed(&self, body: Value) -> Result<(embeddings::Response, Usage), UpstreamError> {
        let view = self.view();
        let span = tracing::Span::none();
        self.adapter
            .embed(call(
                serde_json::from_value(body).unwrap(),
                &view,
                &ResolvedCredentials::None,
                timeouts(5_000),
                &span,
            ))
            .await
    }

    async fn models(&self) -> Result<Vec<litellm_ports::provider::ListedModel>, UpstreamError> {
        let view = self.view();
        self.adapter
            .list_models(&view, &ResolvedCredentials::None)
            .await
    }
}

fn call<'a, R>(
    request: R,
    deployment: &'a DeploymentView<'a>,
    credentials: &'a ResolvedCredentials,
    timeouts: Timeouts,
    span: &'a tracing::Span,
) -> Call<'a, R> {
    Call {
        request,
        deployment,
        credentials,
        timeouts,
        request_budget: Instant::now() + Duration::from_secs(60),
        cancel: CancellationToken::new(),
        span,
        attempt_index: 0,
        session_id: None,
        client_headers: litellm_ports::provider::ClientHeaders::default(),
    }
}

type Items = Vec<Result<StreamItem<chat::Chunk>, UpstreamError>>;

fn complete<R, C>(outcome: Result<Outcome<R, C>, UpstreamError>) -> (R, Usage) {
    match outcome {
        Ok(Outcome::Complete(response, usage)) => (response, usage),
        Ok(Outcome::Stream(_)) => panic!("a stream, not a response"),
        Err(error) => panic!("the call failed: {error:?}"),
    }
}

fn failure<R, C>(outcome: Result<Outcome<R, C>, UpstreamError>) -> UpstreamError {
    match outcome {
        Err(error) => error,
        Ok(_) => panic!("the call succeeded"),
    }
}

async fn items<R, C: Send + 'static>(
    outcome: Result<Outcome<R, C>, UpstreamError>,
) -> Vec<Result<StreamItem<C>, UpstreamError>> {
    match outcome {
        Ok(Outcome::Stream(stream)) => stream.collect().await,
        Ok(Outcome::Complete(..)) => panic!("a response, not a stream"),
        Err(error) => panic!("the call failed: {error:?}"),
    }
}

fn wants(model: &str) -> Value {
    json!({ "model": model, "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 16 })
}

fn streaming() -> Value {
    json!({ "model": MODEL, "messages": [{ "role": "user", "content": "hi" }],
            "max_tokens": 16, "stream": true })
}

fn frame(content: &str) -> Step {
    Step::Line(
        json!({ "model": MODEL, "created_at": CREATED_AT,
                "message": { "role": "assistant", "content": content }, "done": false })
        .to_string(),
    )
}

fn done(counts: Option<(u64, u64)>) -> Step {
    let mut line = json!({ "model": MODEL, "created_at": CREATED_AT,
                           "message": { "role": "assistant", "content": "" },
                           "done": true, "done_reason": "stop" });
    if let Some((input, output)) = counts {
        line["prompt_eval_count"] = json!(input);
        line["eval_count"] = json!(output);
    }
    Step::Line(line.to_string())
}

fn upstream_usage(input: u64, output: u64) -> Usage {
    Usage {
        input_uncached: input,
        output_text: output,
        requests: 1,
        usage_source: UsageSource::Upstream,
        ..Usage::default()
    }
}

fn reply(content: &str, counts: Option<(u64, u64)>) -> Value {
    let mut body = json!({ "model": MODEL, "created_at": CREATED_AT,
                           "message": { "role": "assistant", "content": content },
                           "done": true, "done_reason": "stop" });
    if let Some((input, output)) = counts {
        body["prompt_eval_count"] = json!(input);
        body["eval_count"] = json!(output);
    }
    body
}

fn is_event(item: &Result<StreamItem<chat::Chunk>, UpstreamError>) -> bool {
    matches!(item, Ok(StreamItem::Event(_)))
}

fn usage_item(items: &Items) -> Option<Usage> {
    items.iter().find_map(|item| match item {
        Ok(StreamItem::Usage(usage)) => Some(usage.clone()),
        _ => None,
    })
}

fn text_of(items: &Items) -> String {
    items
        .iter()
        .filter_map(|item| match item {
            Ok(StreamItem::Event(chunk)) => Some(chunk),
            _ => None,
        })
        .flat_map(|chunk| chunk.choices.iter())
        .filter_map(|choice| choice.delta.content.value().cloned())
        .collect()
}

async fn fake(answer: Behavior) -> FakeOllama {
    FakeOllama::start(answer).await.unwrap()
}

// ---- Request mapping ----

#[tokio::test]
async fn chat_maps_the_request_and_the_reply() {
    let upstream = fake(Behavior::Json(reply("hello", Some((11, 7))))).await;
    let target = Target::new(&upstream.base_url());
    let (response, usage) = complete(
        target
            .chat(json!({
                "model": MODEL,
                "messages": [
                    { "role": "system", "content": "be brief" },
                    { "role": "user", "content": [{ "type": "text", "text": "hi " },
                                                  { "type": "text", "text": "there" }] }
                ],
                "max_tokens": 32, "max_completion_tokens": 16, "temperature": 0.5, "top_p": 0.9,
                "stop": ["x", "y"], "seed": 7, "presence_penalty": 0.25, "frequency_penalty": 0.75,
                "top_k": 40, "stream_options": { "include_usage": true }, "user": "u1"
            }))
            .await,
    );
    let sent = upstream.requests_to("/api/chat");
    assert_eq!(sent.len(), 1);
    assert_eq!(
        sent[0].json(),
        json!({
            "model": MODEL,
            "messages": [{ "role": "system", "content": "be brief" },
                         { "role": "user", "content": "hi there" }],
            "options": { "num_predict": 16, "temperature": 0.5, "top_p": 0.9, "top_k": 40,
                         "seed": 7, "stop": ["x", "y"],
                         "presence_penalty": 0.25, "frequency_penalty": 0.75 },
            "stream": false
        }),
        "the smaller output cap, the options by their Ollama names, nothing of the gateway's fields"
    );
    assert_eq!(response.object, "chat.completion");
    assert_eq!(response.model, MODEL);
    assert_eq!(response.created, CREATED);
    assert_eq!(
        response.choices[0]
            .message
            .content
            .value()
            .map(String::as_str),
        Some("hello")
    );
    assert_eq!(
        response.choices[0]
            .finish_reason
            .value()
            .map(String::as_str),
        Some("stop")
    );
    let wire = response.usage.value().unwrap();
    assert_eq!(
        (
            wire.prompt_tokens,
            wire.completion_tokens,
            wire.total_tokens
        ),
        (Some(11), Some(7), Some(18))
    );
    assert_eq!(usage, upstream_usage(11, 7));
}

#[tokio::test]
async fn response_format_and_reasoning_effort_map_to_format_and_think() {
    let upstream = fake(Behavior::Json(reply("{}", Some((1, 1))))).await;
    let target = Target::new(&upstream.base_url());
    let mut body = wants(MODEL);
    body["response_format"] = json!({ "type": "json_object" });
    body["reasoning_effort"] = json!("minimal");
    complete(target.chat(body).await);
    let mut body = wants(MODEL);
    body["response_format"] = json!({ "type": "json_schema",
        "json_schema": { "name": "n", "schema": { "type": "object" } } });
    body["reasoning_effort"] = json!("none");
    complete(target.chat(body).await);
    let sent = upstream.requests_to("/api/chat");
    assert_eq!(sent[0].json()["format"], json!("json"));
    assert_eq!(sent[0].json()["think"], json!("low"));
    assert_eq!(sent[1].json()["format"], json!({ "type": "object" }));
    assert_eq!(sent[1].json()["think"], json!(false));
    let mut body = wants(MODEL);
    body["reasoning_effort"] = json!("maximum");
    let error = failure(target.chat(body).await);
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert_eq!(
        upstream.requests_to("/api/chat").len(),
        2,
        "nothing was sent for it"
    );
}

#[tokio::test]
async fn tools_and_tool_calls_round_trip() {
    let upstream = fake(Behavior::Json(json!({
        "model": MODEL, "created_at": CREATED_AT,
        "message": { "role": "assistant", "content": "",
                     "tool_calls": [{ "function": { "name": "get_weather",
                                                    "arguments": { "city": "Rome" } } }] },
        "done": true, "done_reason": "stop", "prompt_eval_count": 4, "eval_count": 2
    })))
    .await;
    let target = Target::new(&upstream.base_url());
    let (response, _) = complete(
        target
            .chat(json!({
                "model": MODEL, "max_tokens": 64,
                "messages": [
                    { "role": "user", "content": "weather?" },
                    { "role": "assistant", "content": null,
                      "tool_calls": [{ "id": "call_a", "type": "function",
                                       "function": { "name": "get_weather",
                                                     "arguments": "{\"city\":\"Paris\"}" } }] },
                    { "role": "tool", "tool_call_id": "call_a", "content": "sunny" }
                ],
                "tools": [{ "type": "function", "function": {
                    "name": "get_weather", "description": "d",
                    "parameters": { "type": "object", "properties": { "city": { "type": "string" } } } } }]
            }))
            .await,
    );
    let sent = upstream.requests_to("/api/chat")[0].json();
    assert_eq!(
        sent["messages"],
        json!([
            { "role": "user", "content": "weather?" },
            { "role": "assistant", "content": "",
              "tool_calls": [{ "function": { "name": "get_weather", "arguments": { "city": "Paris" } } }] },
            { "role": "tool", "content": "sunny", "tool_name": "get_weather" }
        ])
    );
    assert_eq!(
        sent["tools"],
        json!([{ "type": "function", "function": {
            "name": "get_weather", "description": "d",
            "parameters": { "type": "object", "properties": { "city": { "type": "string" } } } } }])
    );
    let choice = &response.choices[0];
    assert_eq!(
        choice.finish_reason.value().map(String::as_str),
        Some("tool_calls")
    );
    assert!(
        choice.message.content.value().is_none(),
        "no text beside a tool call"
    );
    let calls = choice.message.tool_calls.as_ref().unwrap();
    assert_eq!(
        (calls[0].id.as_str(), calls[0].function.name.as_str()),
        ("call_0", "get_weather")
    );
    assert_eq!(
        serde_json::from_str::<Value>(&calls[0].function.arguments).unwrap(),
        json!({ "city": "Rome" })
    );
}

#[tokio::test]
async fn a_tool_call_whose_arguments_are_not_an_object_is_refused_before_sending() {
    let upstream = fake(Behavior::Json(reply("x", None))).await;
    let target = Target::new(&upstream.base_url());
    for arguments in ["not json", "[1]", "3"] {
        let error = failure(
            target
                .chat(json!({
                    "model": MODEL, "max_tokens": 8,
                    "messages": [{ "role": "assistant", "content": null, "tool_calls": [
                        { "id": "c", "type": "function",
                          "function": { "name": "f", "arguments": arguments } }] }]
                }))
                .await,
        );
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{arguments}"
        );
    }
    assert!(upstream.requests().is_empty());
}

#[tokio::test]
async fn images_are_sent_inline_and_never_fetched() {
    let upstream = fake(Behavior::Json(reply("a cat", Some((9, 2))))).await;
    let target = Target::new(&upstream.base_url());
    let part = |url: &str| {
        json!({ "model": MODEL, "max_tokens": 8, "messages": [{ "role": "user", "content": [
            { "type": "text", "text": "what is this" },
            { "type": "image_url", "image_url": { "url": url } }] }] })
    };
    complete(target.chat(part("data:image/png;base64,QUJD")).await);
    assert_eq!(
        upstream.requests_to("/api/chat")[0].json()["messages"][0]["images"],
        json!(["QUJD"])
    );
    for refused in [
        part("https://example.com/cat.png"),
        part("data:text/plain;base64,QUJD"),
        json!({ "model": MODEL, "max_tokens": 8, "messages": [{ "role": "user", "content": [
            { "type": "input_audio", "input_audio": { "data": "AAAA", "format": "wav" } }] }] }),
    ] {
        let error = failure(target.chat(refused).await);
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false)
        );
    }
    assert_eq!(
        upstream.requests().len(),
        1,
        "only the inline image went out"
    );
}

#[tokio::test]
async fn unsupported_parameters_follow_the_deployments_policy() {
    let upstream = fake(Behavior::Json(reply("x", Some((1, 1))))).await;
    let rejecting = Target::new(&upstream.base_url());
    for (name, value) in [
        ("tool_choice", json!("auto")),
        ("logprobs", json!(true)),
        ("logit_bias", json!({ "1": 2 })),
        ("parallel_tool_calls", json!(false)),
        ("some_vendor_field", json!(1)),
        ("n", json!(2)),
    ] {
        let mut body = wants(MODEL);
        body[name] = value;
        let error = failure(rejecting.chat(body).await);
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{name}"
        );
    }
    assert!(
        upstream.requests().is_empty(),
        "a refused call is never sent"
    );
    let mut body = wants(MODEL);
    body["n"] = json!(1);
    complete(rejecting.chat(body).await);

    let dropping = Target::with(
        adapter(loopback()),
        row(
            &upstream.base_url(),
            MODEL,
            None,
            DeploymentParams {
                unsupported_params: UnsupportedPolicy::Drop,
                ..DeploymentParams::default()
            },
        ),
    );
    let mut body = wants(MODEL);
    body["logprobs"] = json!(true);
    body["tool_choice"] = json!("auto");
    complete(dropping.chat(body).await);
    let sent = upstream.requests_to("/api/chat");
    let last = sent.last().unwrap().json();
    assert!(last.get("logprobs").is_none() && last.get("tool_choice").is_none());
    let mut body = wants(MODEL);
    body["n"] = json!(3);
    let error = failure(dropping.chat(body).await);
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false),
        "dropping `n` would silently return one choice"
    );
}

#[tokio::test]
async fn a_call_without_an_output_cap_is_refused_unless_the_deployment_names_one() {
    let upstream = fake(Behavior::Json(reply("x", Some((1, 1))))).await;
    let target = Target::new(&upstream.base_url());
    let uncapped = json!({ "model": MODEL, "messages": [{ "role": "user", "content": "hi" }] });
    let error = failure(target.chat(uncapped.clone()).await);
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false),
        "Ollama generates without limit when num_predict is absent"
    );
    assert!(upstream.requests().is_empty());

    let params = DeploymentParams {
        provider: [
            (PARAM_DEFAULT_MAX_TOKENS.to_owned(), "64".to_owned()),
            (PARAM_NUM_CTX.to_owned(), "4096".to_owned()),
        ]
        .into(),
        ..DeploymentParams::default()
    };
    let configured = Target::with(
        adapter(loopback()),
        row(&upstream.base_url(), MODEL, None, params),
    );
    complete(configured.chat(uncapped).await);
    let sent = upstream.requests_to("/api/chat")[0].json();
    assert_eq!(sent["options"]["num_predict"], json!(64));
    assert_eq!(sent["options"]["num_ctx"], json!(4096));

    let broken = DeploymentParams {
        provider: [(PARAM_NUM_CTX.to_owned(), "lots".to_owned())].into(),
        ..DeploymentParams::default()
    };
    let target = Target::with(
        adapter(loopback()),
        row(&upstream.base_url(), MODEL, None, broken),
    );
    let error = failure(target.chat(wants(MODEL)).await);
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, false)
    );
}

#[tokio::test]
async fn completions_use_generate_and_stream() {
    let upstream = fake(Behavior::Json(json!({
        "model": MODEL, "created_at": CREATED_AT, "response": "text", "done": true,
        "done_reason": "length", "prompt_eval_count": 3, "eval_count": 5
    })))
    .await;
    let target = Target::new(&upstream.base_url());
    let (response, usage) = complete(
        target
            .complete(
                json!({ "model": MODEL, "prompt": "once", "max_tokens": 5, "suffix": "end",
                              "temperature": 0.5, "stop": "x" }),
            )
            .await,
    );
    assert_eq!(
        upstream.requests_to("/api/generate")[0].json(),
        json!({ "model": MODEL, "prompt": "once", "suffix": "end",
                "options": { "num_predict": 5, "temperature": 0.5, "stop": ["x"] }, "stream": false })
    );
    assert_eq!(response.object, "text_completion");
    assert_eq!(response.choices[0].text, "text");
    assert_eq!(
        response.choices[0]
            .finish_reason
            .value()
            .map(String::as_str),
        Some("length")
    );
    assert_eq!(usage, upstream_usage(3, 5));

    upstream.queue(Behavior::Stream(vec![
        Step::Line(json!({ "model": MODEL, "response": "te", "done": false }).to_string()),
        Step::Line(json!({ "model": MODEL, "response": "xt", "done": false }).to_string()),
        Step::Line(
            json!({ "model": MODEL, "response": "", "done": true, "done_reason": "stop",
                          "prompt_eval_count": 3, "eval_count": 2 })
            .to_string(),
        ),
    ]));
    let all = items(
        target
            .complete(json!({ "model": MODEL, "prompt": "once", "max_tokens": 5, "stream": true }))
            .await,
    )
    .await;
    let text: String = all
        .iter()
        .filter_map(|item| match item {
            Ok(StreamItem::Event(chunk)) => Some(chunk.choices[0].text.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "text");
    assert!(
        matches!(all.last(), Some(Ok(StreamItem::Usage(usage))) if *usage == upstream_usage(3, 2))
    );
    for refused in [
        json!({ "model": MODEL, "prompt": ["a", "b"], "max_tokens": 5 }),
        json!({ "model": MODEL, "prompt": [1, 2], "max_tokens": 5 }),
        json!({ "model": MODEL, "prompt": "p", "max_tokens": 5, "best_of": 2 }),
    ] {
        let error = failure(target.complete(refused).await);
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false)
        );
    }
}

#[tokio::test]
async fn embeddings_use_embed_and_keep_input_order() {
    let upstream = fake(Behavior::Json(json!({
        "model": MODEL, "embeddings": [[0.5, 1.0], [2.0, 4.0]], "prompt_eval_count": 6
    })))
    .await;
    let target = Target::new(&upstream.base_url());
    let (response, usage) = complete_embed(
        target
            .embed(json!({
        "model": MODEL, "input": ["a", "b"], "dimensions": 2 }))
            .await,
    );
    assert_eq!(
        upstream.requests_to("/api/embed")[0].json(),
        json!({ "model": MODEL, "input": ["a", "b"], "truncate": false, "dimensions": 2 }),
        "an input over the context is an error, never a silent cut"
    );
    assert_eq!(response.object, "list");
    assert_eq!(
        response.data.iter().map(|e| e.index).collect::<Vec<_>>(),
        [0, 1]
    );
    assert!(
        matches!(&response.data[1].embedding, embeddings::Vector::Floats(v) if v == &[2.0, 4.0])
    );
    assert_eq!(response.usage.prompt_tokens, Some(6));
    assert_eq!(
        usage,
        Usage {
            input_uncached: 6,
            requests: 1,
            ..Usage::default()
        }
    );

    let (response, _) = complete_embed(
        target
            .embed(json!({ "model": MODEL, "input": ["a", "b"], "encoding_format": "base64" }))
            .await,
    );
    let embeddings::Vector::Base64(text) = &response.data[0].embedding else {
        panic!("base64 vectors");
    };
    let expected: Vec<u8> = [0.5_f32, 1.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(
        base64::Engine::decode(&base64::engine::general_purpose::STANDARD, text).unwrap(),
        expected
    );

    let error = target
        .embed(json!({ "model": MODEL, "input": "only one" }))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true),
        "two vectors for one input is not what was asked"
    );
    let error = target
        .embed(json!({ "model": MODEL, "input": [1, 2] }))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
}

fn complete_embed(
    result: Result<(embeddings::Response, Usage), UpstreamError>,
) -> (embeddings::Response, Usage) {
    result.unwrap_or_else(|error| panic!("the call failed: {error:?}"))
}

#[tokio::test]
async fn the_model_list_is_read_from_tags() {
    let upstream = fake(Behavior::Json(reply("x", None))).await;
    upstream.set_tags(&["llama3.2:latest", "nomic-embed-text:latest"]);
    let target = Target::new(&upstream.base_url());
    let listed = target.models().await.unwrap();
    let ids: Vec<&str> = listed.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, ["llama3.2:latest", "nomic-embed-text:latest"]);
    assert_eq!(upstream.requests_to("/api/tags").len(), 1);
    assert_eq!(upstream.requests_to("/api/tags")[0].body, Vec::<u8>::new());
    upstream.queue(Behavior::Status(500, "boom".to_owned(), Vec::new()));
    let error = target.models().await.unwrap_err();
    assert_eq!(
        (error.class, error.status, error.sent),
        (UpstreamErrorClass::Server, Some(500), true)
    );
}

// ---- Failure classes ----

#[tokio::test]
async fn upstream_statuses_map_to_failure_classes() {
    let upstream = fake(Behavior::Json(reply("x", None))).await;
    let target = Target::new(&upstream.base_url());
    let not_found = json!({ "error": "model 'nope' not found" }).to_string();
    for (status, body, headers, class) in [
        (
            404,
            not_found.as_str(),
            vec![],
            UpstreamErrorClass::NotFound,
        ),
        (400, "bad", vec![], UpstreamErrorClass::BadRequest),
        (401, "no", vec![], UpstreamErrorClass::Auth),
        (
            429,
            "slow",
            vec![("retry-after", "7".to_owned())],
            UpstreamErrorClass::RateLimited,
        ),
        (500, "boom", vec![], UpstreamErrorClass::Server),
        (503, "busy", vec![], UpstreamErrorClass::Overloaded),
        (302, "", vec![], UpstreamErrorClass::Server),
    ] {
        upstream.queue(Behavior::Status(status, body.to_owned(), headers));
        let error = failure(target.chat(wants(MODEL)).await);
        assert_eq!(error.class, class, "{status}");
        assert_eq!((error.status, error.sent), (Some(status), true), "{status}");
        assert_eq!(
            error.provider_code.as_deref(),
            (status == 404).then_some("model_not_found"),
            "{status}"
        );
        assert_eq!(
            error.retry_after,
            (status == 429).then_some(Duration::from_secs(7))
        );
    }
}

#[tokio::test]
async fn a_status_body_over_the_error_limit_still_classifies_by_status() {
    let upstream = fake(Behavior::Status(500, "x".repeat(70_000), Vec::new())).await;
    let error = failure(Target::new(&upstream.base_url()).chat(wants(MODEL)).await);
    assert_eq!(
        (error.class, error.status),
        (UpstreamErrorClass::Server, Some(500))
    );
}

#[tokio::test]
async fn a_refused_connection_was_never_sent() {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let target = Target::new(&format!("http://127.0.0.1:{port}"));
    let error = failure(target.chat(wants(MODEL)).await);
    assert_eq!(
        error,
        UpstreamError {
            class: UpstreamErrorClass::Connection,
            status: None,
            provider_code: None,
            retry_after: None,
            sent: false
        }
    );
}

#[tokio::test]
async fn slowness_ends_in_a_timeout() {
    let upstream = fake(Behavior::After(
        Duration::from_secs(5),
        Box::new(Behavior::Json(reply("x", None))),
    ))
    .await;
    let target = Target::new(&upstream.base_url());
    let started = Instant::now();
    let error = failure(
        target
            .chat_with(wants(MODEL), timeouts(300), &ResolvedCredentials::None)
            .await,
    );
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Timeout, true)
    );
    assert!(started.elapsed() < Duration::from_secs(3));

    upstream.queue(Behavior::Stream(vec![Step::Hang]));
    let outcome = target
        .chat_with(streaming(), timeouts(300), &ResolvedCredentials::None)
        .await;
    let error = match outcome {
        Err(error) => error,
        Ok(Outcome::Stream(mut stream)) => stream.next().await.unwrap().map(|_| ()).unwrap_err(),
        Ok(Outcome::Complete(..)) => panic!("a response, not a stream"),
    };
    assert_eq!(
        error.class,
        UpstreamErrorClass::Timeout,
        "no first byte within ttft"
    );

    upstream.queue(Behavior::Stream(vec![frame("a"), frame("b"), Step::Hang]));
    let all = items(
        target
            .chat_with(streaming(), timeouts(400), &ResolvedCredentials::None)
            .await,
    )
    .await;
    assert_eq!(text_of(&all), "ab");
    assert!(
        matches!(all.last(), Some(Err(e)) if e.class == UpstreamErrorClass::Timeout && e.sent),
        "idle between frames: {all:?}"
    );
}

#[tokio::test]
async fn bodies_that_are_not_the_protocol_are_malformed() {
    let upstream = fake(Behavior::Status(
        200,
        "<html>not json</html>".to_owned(),
        Vec::new(),
    ))
    .await;
    let target = Target::new(&upstream.base_url());
    for body in [
        "<html>not json</html>",
        "{}",
        r#"{"message":{"role":"assistant","content":"x"},"done":false}"#,
        r#"{"message":{"role":"assistant","content":"x"},"done":"yes"}"#,
        r#"{"done":true}"#,
        r#"{"error":"the model crashed"}"#,
    ] {
        upstream.queue(Behavior::Status(200, body.to_owned(), Vec::new()));
        let error = failure(target.chat(wants(MODEL)).await);
        assert_eq!(
            (error.class, error.sent, error.status),
            (UpstreamErrorClass::Server, true, None),
            "{body}"
        );
    }
}

#[tokio::test]
async fn a_response_body_over_the_limit_is_refused() {
    let upstream = fake(Behavior::Filler(MAX_RESPONSE_BYTES + 1)).await;
    let target = Target::new(&upstream.base_url());
    let error = failure(
        target
            .chat_with(wants(MODEL), timeouts(60_000), &ResolvedCredentials::None)
            .await,
    );
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
    upstream.queue(Behavior::DeclaresLength(MAX_RESPONSE_BYTES as u64 + 1));
    let started = Instant::now();
    let error = failure(target.chat(wants(MODEL)).await);
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "a declared length is refused unread"
    );
}

// ---- Streams ----

#[tokio::test]
async fn a_stream_maps_to_chunks_and_ends_with_its_usage() {
    let upstream = fake(Behavior::Stream(vec![
        frame("Hel"),
        frame("lo"),
        Step::Line(
            json!({ "model": MODEL, "created_at": CREATED_AT, "done": false,
                    "message": { "role": "assistant", "content": "", "tool_calls": [
                        { "function": { "name": "f", "arguments": { "a": 1 } } }] } })
            .to_string(),
        ),
        done(Some((5, 9))),
    ]))
    .await;
    let target = Target::new(&upstream.base_url());
    let all = items(target.chat(streaming()).await).await;
    assert_eq!(
        upstream.requests_to("/api/chat")[0].json()["stream"],
        json!(true)
    );
    assert_eq!(all.len(), 5, "four chunks and the usage: {all:?}");
    let chunks: Vec<&chat::Chunk> = all
        .iter()
        .filter_map(|item| match item {
            Ok(StreamItem::Event(chunk)) => Some(chunk),
            _ => None,
        })
        .collect();
    let delta = |i: usize| &chunks[i].choices[0].delta;
    assert_eq!(delta(0).role.value().map(String::as_str), Some("assistant"));
    assert!(delta(1).role.value().is_none(), "the role comes once");
    assert_eq!(text_of(&all), "Hello");
    let call = &delta(2).tool_calls.as_ref().unwrap()[0];
    assert_eq!((call.index, call.id.as_deref()), (0, Some("call_0")));
    assert_eq!(
        call.function.as_ref().unwrap().arguments.as_deref(),
        Some("{\"a\":1}")
    );
    let last = &chunks[3].choices[0];
    assert_eq!(
        last.finish_reason.value().map(String::as_str),
        Some("tool_calls")
    );
    assert!(
        chunks.iter().all(|c| c.usage.value().is_none()),
        "usage is the stream's last item"
    );
    let ids: std::collections::BTreeSet<_> = chunks.iter().map(|c| c.id.clone()).collect();
    assert_eq!(ids.len(), 1, "one id for the whole response");
    assert_eq!(usage_item(&all), Some(upstream_usage(5, 9)));
}

#[tokio::test]
async fn ndjson_usage_maps_to_usage() {
    let upstream = fake(Behavior::Stream(Vec::new())).await;
    let target = Target::new(&upstream.base_url());
    let run = |steps: Vec<Step>| {
        upstream.queue(Behavior::Stream(steps));
        let target = &target;
        async move { items(target.chat(streaming()).await).await }
    };

    let all = run(vec![frame("a"), done(Some((5, 9)))]).await;
    assert_eq!(
        usage_item(&all),
        Some(upstream_usage(5, 9)),
        "the counts of the final frame"
    );
    assert!(
        matches!(all.last(), Some(Ok(StreamItem::Usage(_)))),
        "usage ends the stream"
    );

    let all = run(vec![frame("a"), done(None)]).await;
    assert_eq!(
        usage_item(&all),
        Some(Usage::estimated()),
        "no counts: an estimate, never zeros"
    );

    let partial = Step::Line(
        json!({ "model": MODEL, "message": { "role": "assistant", "content": "" },
                "done": true, "eval_count": 9 })
        .to_string(),
    );
    let all = run(vec![frame("a"), partial]).await;
    assert_eq!(
        usage_item(&all),
        Some(Usage::estimated()),
        "one count is no count"
    );

    let early = Step::Line(
        json!({ "model": MODEL, "message": { "role": "assistant", "content": "b" },
                "done": false, "prompt_eval_count": 1000, "eval_count": 2000 })
        .to_string(),
    );
    let all = run(vec![early, done(Some((5, 9)))]).await;
    assert_eq!(
        usage_item(&all),
        Some(upstream_usage(5, 9)),
        "counts before the final frame are not read"
    );

    let all = run(vec![
        done(Some((5, 9))),
        done(Some((100, 200))),
        frame("late"),
    ])
    .await;
    assert_eq!(
        usage_item(&all),
        Some(upstream_usage(5, 9)),
        "the first final frame wins"
    );
    assert_eq!(
        all.iter()
            .filter(|item| matches!(item, Ok(StreamItem::Usage(_))))
            .count(),
        1
    );
    assert_eq!(
        all.iter().filter(|item| is_event(item)).count(),
        1,
        "nothing after it is read"
    );
    assert!(!text_of(&all).contains("late"));

    let all = run(vec![frame("a"), frame("b")]).await;
    assert_eq!(text_of(&all), "ab");
    assert!(
        matches!(all.last(), Some(Err(e)) if (e.class, e.sent) == (UpstreamErrorClass::Connection, true)),
        "a stream that closes before its final frame was cut: {all:?}"
    );
    assert!(usage_item(&all).is_none());

    let all = run(vec![frame("a"), Step::Line(r#"{"message":"#.to_owned())]).await;
    assert!(
        matches!(all.last(), Some(Err(e)) if (e.class, e.sent) == (UpstreamErrorClass::Server, true))
    );
    let all = run(vec![frame("a"), Step::Raw(vec![0xff, 0xfe, b'\n'])]).await;
    assert!(
        matches!(all.last(), Some(Err(e)) if (e.class, e.sent) == (UpstreamErrorClass::Server, true))
    );
    let all = run(vec![
        frame("a"),
        Step::Line(r#"{"error":"the model crashed"}"#.to_owned()),
    ])
    .await;
    assert!(
        matches!(all.last(), Some(Err(e)) if (e.class, e.sent) == (UpstreamErrorClass::Server, true))
    );
    assert!(usage_item(&all).is_none());
    let all = run(vec![Step::Line(
        r#"{"message":{"role":"assistant","content":"x"},"done":"yes"}"#.to_owned(),
    )])
    .await;
    assert!(matches!(all.last(), Some(Err(_))), "{all:?}");
}

#[tokio::test]
async fn a_line_over_the_limit_ends_the_stream() {
    let upstream = fake(Behavior::Stream(vec![
        frame("a"),
        Step::Filler(MAX_NDJSON_LINE_BYTES + 1),
        Step::Raw(b"\n".to_vec()),
        done(Some((5, 9))),
    ]))
    .await;
    let target = Target::new(&upstream.base_url());
    let all = items(target.chat(streaming()).await).await;
    assert_eq!(text_of(&all), "a");
    assert!(
        matches!(all.last(), Some(Err(e)) if (e.class, e.sent) == (UpstreamErrorClass::Server, true)),
        "{:?}",
        all.last()
    );
    assert!(
        usage_item(&all).is_none(),
        "nothing after the line is trusted"
    );
}

#[tokio::test]
async fn a_connection_reset_mid_stream_is_a_connection_failure_after_the_send() {
    let upstream = fake(Behavior::Stream(vec![
        frame("a"),
        frame("b"),
        frame("c"),
        done(Some((1, 1))),
    ]))
    .await;
    let proxy = FaultProxy::start(upstream.addr(), Fault::CutAfterFrames(2))
        .await
        .unwrap();
    let target = Target::new(&format!("http://{}", proxy.addr()));
    let all = items(target.chat(streaming()).await).await;
    assert!(
        matches!(all.last(), Some(Err(e)) if (e.class, e.sent) == (UpstreamErrorClass::Connection, true)),
        "{all:?}"
    );
    assert!(usage_item(&all).is_none());
}

#[tokio::test]
async fn dropping_a_stream_cancels_the_upstream() {
    let upstream = fake(Behavior::Stream(vec![frame("a"), Step::Hang])).await;
    let target = Target::new(&upstream.base_url());
    let Ok(Outcome::Stream(mut stream)) = target.chat(streaming()).await else {
        panic!("a stream");
    };
    assert!(matches!(
        stream.next().await,
        Some(Ok(StreamItem::Event(_)))
    ));
    drop(stream);
    let deadline = Instant::now() + Duration::from_secs(5);
    while upstream.streams_dropped() == 0 {
        assert!(
            Instant::now() < deadline,
            "the upstream connection stayed open"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

// ---- Network policy and credentials ----

#[tokio::test]
async fn a_private_target_needs_the_configured_policy() {
    let upstream = fake(Behavior::Json(reply("x", Some((1, 1))))).await;
    let base = upstream.base_url();
    let refused = |error: UpstreamError| {
        assert_eq!(
            (error.class, error.sent, error.status),
            (UpstreamErrorClass::Connection, false, None)
        );
    };
    refused(failure(
        Target::with(
            adapter(UrlPolicy::public_only()),
            row(&base, MODEL, None, DeploymentParams::default()),
        )
        .chat(wants(MODEL))
        .await,
    ));
    refused(failure(
        Target::with(
            adapter(UrlPolicy::with_allowed(vec![
                "10.0.0.0/8".parse::<IpNet>().unwrap(),
            ])),
            row(&base, MODEL, None, DeploymentParams::default()),
        )
        .chat(wants(MODEL))
        .await,
    ));
    refused(failure(
        Target::with(
            adapter(loopback()),
            row(
                &base,
                MODEL,
                Some(OrgId::new(Ulid::new())),
                DeploymentParams::default(),
            ),
        )
        .chat(wants(MODEL))
        .await,
    ));
    assert!(
        upstream.requests().is_empty(),
        "the default policy, a policy for other networks and an organization's deployment reach nothing local"
    );
    complete(Target::new(&base).chat(wants(MODEL)).await);
    assert_eq!(upstream.requests().len(), 1);
    refused(
        Target::with(
            adapter(UrlPolicy::public_only()),
            row(&base, MODEL, None, DeploymentParams::default()),
        )
        .models()
        .await
        .unwrap_err(),
    );
}

#[tokio::test]
async fn a_redirect_is_not_followed() {
    let elsewhere = fake(Behavior::Json(reply("x", None))).await;
    let upstream = fake(Behavior::Redirect(format!(
        "{}/api/chat",
        elsewhere.base_url()
    )))
    .await;
    let error = failure(Target::new(&upstream.base_url()).chat(wants(MODEL)).await);
    assert_eq!((error.status, error.sent), (Some(302), true));
    assert!(elsewhere.requests().is_empty());
}

#[tokio::test]
async fn credentials_are_sent_as_a_bearer_token_and_only_that_kind() {
    let upstream = fake(Behavior::Json(reply("x", Some((1, 1))))).await;
    let target = Target::new(&upstream.base_url());
    let key = SecretValue::new("secret-key-1");
    let credentials = target.adapter.credentials_for(&key).unwrap();
    complete(
        target
            .chat_with(wants(MODEL), timeouts(5_000), &credentials)
            .await,
    );
    complete(target.chat(wants(MODEL)).await);
    let sent = upstream.requests();
    assert_eq!(
        sent[0].headers.get("authorization").map(String::as_str),
        Some("Bearer secret-key-1")
    );
    assert!(
        !sent[1].headers.contains_key("authorization"),
        "no credential, no header"
    );
    let error = failure(
        target
            .chat_with(
                wants(MODEL),
                timeouts(5_000),
                &ResolvedCredentials::GcpToken(key),
            )
            .await,
    );
    assert_eq!((error.class, error.sent), (UpstreamErrorClass::Auth, false));
    assert_eq!(upstream.requests().len(), 2);
    assert!(!format!("{credentials:?}").contains("secret-key-1"));
}

// ---- Capabilities and cost bound ----

#[test]
fn capabilities_declare_the_native_protocols_and_an_estimating_tokenizer() {
    let target = Target::new("http://127.0.0.1:1");
    let ports = target.adapter.clone().ports();
    let caps = ports.provider().capabilities(&target.view());
    let native: Vec<Protocol> = caps.native.iter().collect();
    assert_eq!(
        native,
        [
            Protocol::Chat,
            Protocol::TextCompletion,
            Protocol::Embeddings,
            Protocol::Decisions
        ]
    );
    assert_eq!(caps.tokenizer, Some(TOKENIZER));
    assert!(
        !caps.count_tokens_native,
        "a count is the gateway's estimate"
    );
    assert!(
        caps.usage_source
            .values()
            .all(|source| *source == UsageSource::Upstream)
    );
    for forwarded in [
        "temperature",
        "max_tokens",
        "tools",
        "reasoning_effort",
        "dimensions",
    ] {
        assert!(caps.params.supported.contains(forwarded), "{forwarded}");
    }
    for refused in ["n", "tool_choice", "stream_options", "logprobs"] {
        assert!(!caps.params.supported.contains(refused), "{refused}");
    }
    assert!(ports.chat.is_some() && ports.completions.is_some() && ports.embeddings.is_some());
    assert!(ports.models.is_some());
    assert!(ports.families.decisions.is_some());
    assert!(ports.messages.is_none() && ports.responses.is_none() && ports.count_tokens.is_none());
    assert_eq!(ports.provider().id(), ProviderId(PROVIDER_ID.to_owned()));
}

fn frozen(body: Value, images: bool) -> FrozenRequest {
    let request: chat::Request = serde_json::from_value(body).unwrap();
    FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Chat(request),
        raw: bytes::Bytes::new(),
        input_tokens: None,
        n: 1,
        has_images: images,
        image_count: u32::from(images),
        tool_schema_bytes: 0,
        streaming: false,
    }
}

fn units_of(
    bound: &litellm_domain::cost::bound::UpperBound,
) -> (Option<Quantity>, Option<Quantity>) {
    let find = |wanted: Meter| bound.units.get(&wanted).cloned();
    (
        find(Meter::Input(InputUnit::Token(TokenKind::Text))),
        find(Meter::Output(OutputUnit::Token(TokenKind::Text))),
    )
}

#[test]
fn the_cost_bound_is_the_context_window_in_and_the_cap_out() {
    let target = Target::new("http://127.0.0.1:1");
    let bound = |request: &FrozenRequest| target.adapter.bound(&target.view(), request, &price());
    let ok = bound(&frozen(wants(MODEL), false)).unwrap();
    let (input, output) = units_of(&ok);
    assert_eq!(
        input,
        Some(Quantity::from_u64(8192)),
        "the catalog's context window"
    );
    assert_eq!(
        output,
        Some(Quantity::from_u64(16)),
        "the cap the request sends"
    );

    let uncapped = frozen(
        json!({ "model": MODEL, "messages": [{ "role": "user", "content": "hi" }] }),
        false,
    );
    let (_, output) = units_of(&bound(&uncapped).unwrap());
    assert_eq!(
        output,
        Some(Quantity::from_u64(8192)),
        "without a cap, the model's output limit"
    );

    let both = frozen(
        json!({ "model": MODEL, "messages": [{ "role": "user", "content": "hi" }],
                "max_tokens": 100, "max_completion_tokens": 50 }),
        false,
    );
    let (_, output) = units_of(&bound(&both).unwrap());
    assert_eq!(output, Some(Quantity::from_u64(50)));

    let mut many = frozen(wants(MODEL), false);
    many.n = 3;
    let (_, output) = units_of(&bound(&many).unwrap());
    assert_eq!(output, Some(Quantity::from_u64(48)), "cap times n");

    let image = bound(&frozen(wants(MODEL), true)).unwrap_err();
    assert_eq!((image.unit, image.reason), ("image_in", "unbounded"));
    let mut reasoning = wants(MODEL);
    reasoning["reasoning_effort"] = json!("high");
    let thinking = bound(&frozen(reasoning, false)).unwrap_err();
    assert_eq!(
        (thinking.unit, thinking.reason),
        ("output_reasoning", "reasoning_not_in_cap")
    );
    let mut off = wants(MODEL);
    off["reasoning_effort"] = json!("none");
    assert!(
        bound(&frozen(off, false)).is_ok(),
        "an explicit off is not reasoning"
    );
    let stranger = Target::with(
        adapter(loopback()),
        row(
            "http://127.0.0.1:1",
            "no-such-model-anywhere",
            None,
            DeploymentParams::default(),
        ),
    );
    let unknown = stranger
        .adapter
        .bound(&stranger.view(), &frozen(wants(MODEL), false), &price())
        .unwrap_err();
    assert_eq!((unknown.unit, unknown.reason), ("cost", "price_missing"));
}

#[test]
fn an_embeddings_bound_has_no_output() {
    let target = Target::new("http://127.0.0.1:1");
    let request: embeddings::Request =
        serde_json::from_value(json!({ "model": MODEL, "input": "a" })).unwrap();
    let frozen = FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Embeddings(request),
        raw: bytes::Bytes::new(),
        input_tokens: None,
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    };
    let bound = target
        .adapter
        .bound(&target.view(), &frozen, &price())
        .unwrap();
    let (input, output) = units_of(&bound);
    assert_eq!(input, Some(Quantity::from_u64(8192)));
    assert_eq!(
        output.unwrap_or(Quantity::from_u64(0)),
        Quantity::from_u64(0)
    );
}

#[test]
fn an_embeddings_bound_covers_every_input_of_the_batch() {
    let target = Target::new("http://127.0.0.1:1");
    let batch = |inputs: usize| {
        let texts: Vec<String> = (0..inputs).map(|i| format!("text {i}")).collect();
        let request: embeddings::Request =
            serde_json::from_value(json!({ "model": MODEL, "input": texts })).unwrap();
        FrozenRequest {
            priced_at: jiff::Timestamp::UNIX_EPOCH,
            body: FrozenBody::Embeddings(request),
            raw: bytes::Bytes::new(),
            input_tokens: None,
            n: 1,
            has_images: false,
            image_count: 0,
            tool_schema_bytes: 0,
            streaming: false,
        }
    };
    let (one, _) = units_of(
        &target
            .adapter
            .bound(&target.view(), &batch(1), &price())
            .unwrap(),
    );
    let (hundred, _) = units_of(
        &target
            .adapter
            .bound(&target.view(), &batch(100), &price())
            .unwrap(),
    );
    assert_eq!(one, Some(Quantity::from_u64(8192)));
    assert_eq!(
        hundred,
        Some(Quantity::from_u64(819_200)),
        "a hundred inputs are a hundred context windows"
    );
}

#[test]
fn a_call_that_sends_more_than_the_bound_covers_is_unboundable() {
    let target = Target::new("http://127.0.0.1:1");
    let bound = |target: &Target, body: Value| {
        target
            .adapter
            .bound(&target.view(), &frozen(body, false), &price())
    };
    let over = bound(
        &target,
        json!({ "model": MODEL, "max_tokens": 100_000,
                                     "messages": [{ "role": "user", "content": "hi" }] }),
    )
    .unwrap_err();
    assert_eq!(
        (over.unit, over.reason),
        ("output_text", "cap_above_model_limit")
    );
    assert!(bound(&target, wants(MODEL)).is_ok());

    let configured = |params: &[(&str, &str)]| {
        let params = DeploymentParams {
            provider: params
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect(),
            ..DeploymentParams::default()
        };
        Target::with(
            adapter(loopback()),
            row("http://127.0.0.1:1", MODEL, None, params),
        )
    };
    let uncapped = json!({ "model": MODEL, "messages": [{ "role": "user", "content": "hi" }] });
    let default_over = bound(
        &configured(&[(PARAM_DEFAULT_MAX_TOKENS, "100000")]),
        uncapped.clone(),
    )
    .unwrap_err();
    assert_eq!(
        (default_over.unit, default_over.reason),
        ("output_text", "cap_above_model_limit")
    );
    let (_, output) = units_of(
        &bound(
            &configured(&[(PARAM_DEFAULT_MAX_TOKENS, "64")]),
            uncapped.clone(),
        )
        .unwrap(),
    );
    assert_eq!(
        output,
        Some(Quantity::from_u64(64)),
        "the default the call would send"
    );
    let ctx_over = bound(&configured(&[(PARAM_NUM_CTX, "1000000")]), wants(MODEL)).unwrap_err();
    assert_eq!(
        (ctx_over.unit, ctx_over.reason),
        ("input_uncached", "context_above_catalog")
    );
    assert!(bound(&configured(&[(PARAM_NUM_CTX, "4096")]), wants(MODEL)).is_ok());
}

#[tokio::test]
async fn a_model_list_over_its_small_limit_is_refused() {
    let upstream = fake(Behavior::Json(reply("x", None))).await;
    let target = Target::new(&upstream.base_url());
    upstream.queue(Behavior::Filler(MAX_TAGS_BYTES + 1));
    let error = target.models().await.unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
}

// ---- Live cases (a real Ollama) ----

fn live_target(vars: &std::collections::BTreeMap<String, String>) -> Target {
    let url = vars["LITELLM_TEST_OLLAMA_URL"]
        .trim_end_matches('/')
        .to_owned();
    let host = Url::parse(&url)
        .unwrap()
        .host_str()
        .map(str::to_owned)
        .unwrap_or_default();
    let net: IpNet = host
        .parse::<IpAddr>()
        .map_or_else(|_| "127.0.0.0/8".parse().unwrap(), IpNet::from);
    let model = vars
        .get("LITELLM_TEST_OLLAMA_MODEL")
        .cloned()
        .unwrap_or_default();
    Target::with(
        adapter(UrlPolicy::with_allowed(vec![net])),
        row(&url, &model, None, DeploymentParams::default()),
    )
}

#[tokio::test]
async fn chat_non_stream_and_stream_live() {
    let Some(vars) = live::require(
        "infra_providers::ollama::chat_non_stream_and_stream_live",
        &["LITELLM_TEST_OLLAMA_URL", "LITELLM_TEST_OLLAMA_MODEL"],
    )
    .unwrap() else {
        return;
    };
    let target = live_target(&vars);
    let model = target.row.upstream_model.clone();
    let body = json!({ "model": model, "messages": [{ "role": "user", "content": "Say hi." }],
                       "max_tokens": 16 });
    let (response, usage) = complete(target.chat(body.clone()).await);
    assert!(!response.choices.is_empty());
    assert_eq!(usage.usage_source, UsageSource::Upstream);
    assert!(
        usage.input_uncached > 0 && usage.output_text > 0,
        "{usage:?}"
    );

    let mut body = body;
    body["stream"] = json!(true);
    let all = items(target.chat(body).await).await;
    assert!(all.iter().all(Result::is_ok), "{all:?}");
    assert!(
        all.iter()
            .any(|item| matches!(item, Ok(StreamItem::Event(c)) if c.carries_content()))
    );
    let usage = usage_item(&all).expect("the stream ends with its usage");
    assert_eq!(usage.usage_source, UsageSource::Upstream);
    assert!(
        usage.input_uncached > 0 && usage.output_text > 0,
        "{usage:?}"
    );
}

#[tokio::test]
async fn embeddings_live() {
    let Some(vars) = live::require(
        "infra_providers::ollama::embeddings_live",
        &["LITELLM_TEST_OLLAMA_URL", "LITELLM_TEST_OLLAMA_EMBED_MODEL"],
    )
    .unwrap() else {
        return;
    };
    let mut target = live_target(&vars);
    target.row.upstream_model = vars["LITELLM_TEST_OLLAMA_EMBED_MODEL"].clone();
    let model = target.row.upstream_model.clone();
    let (response, usage) = complete_embed(
        target
            .embed(json!({ "model": model, "input": ["one", "two"] }))
            .await,
    );
    assert_eq!(response.data.len(), 2);
    let dims = |i: usize| match &response.data[i].embedding {
        embeddings::Vector::Floats(v) => v.len(),
        embeddings::Vector::Base64(_) => 0,
    };
    assert!(dims(0) > 0 && dims(0) == dims(1));
    assert_eq!(usage.usage_source, UsageSource::Upstream);
    assert!(usage.input_uncached > 0);
}

#[tokio::test]
async fn generate_tc_live() {
    let Some(vars) = live::require(
        "infra_providers::ollama::generate_tc_live",
        &["LITELLM_TEST_OLLAMA_URL", "LITELLM_TEST_OLLAMA_MODEL"],
    )
    .unwrap() else {
        return;
    };
    let target = live_target(&vars);
    let model = target.row.upstream_model.clone();
    let (response, usage) = complete(
        target
            .complete(json!({ "model": model, "prompt": "Once upon a time", "max_tokens": 16 }))
            .await,
    );
    assert!(!response.choices[0].text.is_empty());
    assert_eq!(usage.usage_source, UsageSource::Upstream);
    assert!(
        usage.input_uncached > 0 && usage.output_text > 0,
        "{usage:?}"
    );
    let all = items(
        target
            .complete(json!({ "model": model, "prompt": "Once upon a time", "max_tokens": 16, "stream": true }))
            .await,
    )
    .await;
    assert!(all.iter().all(Result::is_ok), "{all:?}");
    assert!(matches!(all.last(), Some(Ok(StreamItem::Usage(u))) if u.output_text > 0));
}

fn decisions_request() -> IrRequest {
    systemone::to_ir(
        &systemone::parse(&json!({
            "state": "the ticket",
            "questions": {
                "urgent": { "type": "noul", "instructions": "Is it urgent?" },
                "kind": { "type": "choice", "criteria": { "bug": "a defect", "feature": null } },
            },
        }))
        .unwrap(),
    )
}

#[tokio::test]
async fn decisions_are_sent_in_the_systemone_wire_without_a_credential() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({
            "model": MODEL,
            "answers": {
                "urgent": { "type": "noul", "noul": 0.25 },
                "kind": { "type": "choice", "choice": "bug", "confidence": 0.9,
                          "probabilities": { "bug": 0.9, "feature": 0.1 } },
            },
            "usage": { "input_tokens": 100, "output_tokens": 40, "cached_tokens": 30 },
        }),
    ));
    let target = Target::new(&server.base_url());
    let view = target.view();
    let span = tracing::Span::none();
    let (response, usage) = target
        .adapter
        .decide(call(
            DecisionsCall {
                request: decisions_request(),
            },
            &view,
            &ResolvedCredentials::None,
            timeouts(5_000),
            &span,
        ))
        .await
        .unwrap();
    let sent = &server.requests()[0];
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/v1/systemone")
    );
    assert_eq!(sent.header("authorization"), None);
    assert_eq!(sent.json()["model"], MODEL);
    assert_eq!(sent.json()["state"], "the ticket");
    assert!(matches!(response.answers[0], IrAnswer::Choice { .. }));
    assert_eq!(
        (usage.input_uncached, usage.cache_read, usage.output_text),
        (70, 30, 40)
    );
    assert_eq!(usage.usage_source, UsageSource::Upstream);
}

#[test]
fn a_decisions_bound_is_the_context_window_in_and_the_option_bound_out() {
    let target = Target::new("http://127.0.0.1:1");
    let request = decisions_request();
    let expected = request.output_token_bound();
    let frozen = FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Media(MediaBody::Decisions(DecisionsCall { request })),
        raw: bytes::Bytes::new(),
        input_tokens: None,
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    };
    let bound = target
        .adapter
        .bound(&target.view(), &frozen, &price())
        .unwrap();
    let (input, output) = units_of(&bound);
    assert_eq!(input, Some(Quantity::from_u64(8192)));
    assert_eq!(output, Some(Quantity::from_u64(expected)));
    let with_images = FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        has_images: true,
        image_count: 1,
        ..frozen
    };
    let refused = target
        .adapter
        .bound(&target.view(), &with_images, &price())
        .unwrap_err();
    assert_eq!((refused.unit, refused.reason), ("image_in", "unbounded"));
}
