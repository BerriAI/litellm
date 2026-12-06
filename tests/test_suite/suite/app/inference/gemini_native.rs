//! Gemini `generateContent`, `streamGenerateContent` and `countTokens` (plan Task 22; design
//! §8.18.3, A.2 g04): billing like chat, the output cap that always goes upstream, the commit
//! point of a stream, the metering of server tools, and the media gate every Gemini-shaped entry
//! point applies before a request can reach an upstream that carries gateway credentials.
//!
//! D2 exception (plan E-T21-1, control-side ruling): the upstream is a typed
//! `GeminiGenerateProvider` stub ([`StubGemini`]) injected through the port. Its usage numbers
//! are chosen by the tests and serve only to check this repository's arithmetic and control
//! flow; it imitates no provider's bytes.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::StreamExt;
use litellm_app::bridge::BridgeError;
use litellm_app::error::AppError;
use litellm_app::inference::count_tokens::CountTokens;
use litellm_app::inference::{CallResponse, GenerateContentEndpoint, ResponseBody};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::billing::SettlementBasis;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServerToolKind, Usage, UsageSource};
use litellm_ports::provider::{
    Call, CallResult, Capabilities, CostBoundProvider, DeploymentView, FamilyPorts, FrozenRequest,
    GeminiGenerateProvider, Outcome, ParamMatrix, Protocol, Provider, ProviderId, ProviderPorts,
    StreamItem, UpstreamError,
};
use litellm_protocol::generate_content::{Chunk, Invocation, Response};
use serde_json::{Value, json};

use super::rig::{
    COUNTED, Rig, STUB, STUB_COUNT, STUB_MESSAGES, STUB_RESPONSES, Scripted, TOKENIZING,
    closed_base, delta, finish, usage_chunk,
};
use super::stream::{all_frames, basis_of, quick, settled_operations, usage_of, written};
use super::success::PRICED_MODEL;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

/// The provider id of [`StubGemini`].
pub(crate) const STUB_GEMINI: &str = "stubgemini";

pub(crate) type Script = Vec<Result<StreamItem<Chunk>, UpstreamError>>;

/// A typed `GeminiGenerateProvider` that answers one scripted stream per streaming call (a
/// default two-chunk stream when none is scripted) and a one-candidate response otherwise.
pub(crate) struct StubGemini {
    pub(crate) calls: AtomicUsize,
    pub(crate) seen: Mutex<Vec<Invocation>>,
    pub(crate) usage: Mutex<Usage>,
    pub(crate) scripts: Mutex<VecDeque<Script>>,
}

impl Default for StubGemini {
    fn default() -> StubGemini {
        StubGemini {
            calls: AtomicUsize::new(0),
            seen: Mutex::new(Vec::new()),
            usage: Mutex::new(Usage {
                input_uncached: 10,
                output_text: 20,
                ..Usage::default()
            }),
            scripts: Mutex::new(VecDeque::new()),
        }
    }
}

impl StubGemini {
    pub(crate) fn ports(self: &Arc<StubGemini>) -> ProviderPorts {
        ProviderPorts {
            chat: None,
            messages: None,
            responses: None,
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: FamilyPorts {
                gemini_generate: Some(Arc::clone(self) as Arc<dyn GeminiGenerateProvider>),
                ..FamilyPorts::default()
            },
            bound: Arc::clone(self) as Arc<dyn CostBoundProvider>,
        }
    }

    fn usage(&self) -> Usage {
        self.usage
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn script(&self, script: Script) {
        self.scripts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push_back(script);
    }

    pub(crate) fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    pub(crate) fn last_request(&self) -> Invocation {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .last()
            .cloned()
            .expect("the stub was called")
    }
}

impl Provider for StubGemini {
    fn id(&self) -> ProviderId {
        ProviderId(STUB_GEMINI.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        Capabilities {
            native: [Protocol::GenerateContent].into_iter().collect(),
            params: ParamMatrix::default(),
            usage_source: BTreeMap::new(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }
}

impl CostBoundProvider for StubGemini {
    fn bound(
        &self,
        _: &DeploymentView<'_>,
        _: &FrozenRequest,
        price: &litellm_domain::cost::version::PriceVersion,
    ) -> Result<litellm_domain::cost::bound::UpperBound, litellm_domain::cost::bound::Unboundable>
    {
        Ok(litellm_domain::cost::bound::UpperBound {
            amount: litellm_domain::money::Money::new(rust_decimal::Decimal::new(1, 2)),
            units: BTreeMap::new(),
            price_version: *price,
        })
    }
}

fn chunk(value: Value) -> Chunk {
    serde_json::from_value(value).expect("a generateContent chunk")
}

pub(crate) fn text_chunk(text: &str, finish: bool) -> Chunk {
    let mut candidate = json!({
        "content": { "role": "model", "parts": [{ "text": text }] }, "index": 0,
    });
    if finish {
        candidate["finishReason"] = json!("STOP");
    }
    chunk(json!({ "candidates": [candidate] }))
}

fn metadata_chunk() -> Chunk {
    chunk(json!({
        "usageMetadata": { "promptTokenCount": 10 }, "modelVersion": "stub",
    }))
}

fn default_script(usage: &Usage) -> Script {
    vec![
        Ok(StreamItem::Event(text_chunk("hello", false))),
        Ok(StreamItem::Event(text_chunk("", true))),
        Ok(StreamItem::Usage(usage.clone())),
    ]
}

fn overloaded() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::Overloaded,
        status: Some(503),
        provider_code: None,
        retry_after: None,
        sent: true,
    }
}

impl GeminiGenerateProvider for StubGemini {
    fn generate<'a>(&'a self, call: Call<'a, Invocation>) -> CallResult<'a, Response, Chunk> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let streaming = call.request.stream;
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(call.request);
        let usage = self.usage();
        if !streaming {
            let response = text_chunk("original", true);
            return Box::pin(std::future::ready(Ok(Outcome::Complete(response, usage))));
        }
        let script = self
            .scripts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front()
            .unwrap_or_else(|| default_script(&usage));
        Box::pin(std::future::ready(Ok(Outcome::Stream(
            futures_util::stream::iter(script).boxed(),
        ))))
    }
}

/// User ruling 122: an unlisted `generationConfig` key, any unknown `thinkingConfig` key and an
/// unknown `functionCall` key are refused before anything is admitted or sent.
#[tokio::test]
async fn generate_content_unknown_generation_config_key_is_refused() {
    bounded(async {
        let mut rig = Rig::open("gc_unknown_config", Setup::default()).await;
        gemini_group(&mut rig, "gem").await;
        let refused = [
            json!({ "generationConfig": { "responseModalities": ["AUDIO"] } }),
            json!({ "generationConfig": { "speechConfig": { "voiceConfig": {} } } }),
            json!({ "generationConfig": { "thinkingConfig": { "thinkingBudget": 8, "x": 1 } } }),
            json!({ "contents": [{ "role": "model", "parts": [
                { "functionCall": { "name": "f", "args": {}, "x": 1 } }] }] }),
        ];
        for extra in refused {
            let mut body = generate("gem");
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let error = run(&rig, body).await.unwrap_err();
            assert!(invalid(&error), "{extra}: {error:?}");
        }
        assert_eq!(rig.stub_gemini.calls(), 0, "nothing reached the upstream");
        let mut listed = generate("gem");
        listed["generationConfig"] = json!({ "presencePenalty": 0.5 });
        run(&rig, listed).await.unwrap();
        rig.close().await;
    })
    .await;
}

fn contents(text: &str) -> Value {
    json!([{ "role": "user", "parts": [{ "text": text }] }])
}

pub(super) fn generate(model: &str) -> Value {
    json!({ "model": model, "stream": false, "contents": contents("hi") })
}

fn streamed(model: &str) -> Value {
    json!({ "model": model, "stream": true, "contents": contents("hi") })
}

async fn gemini_group(rig: &mut Rig, name: &str) {
    gemini_group_of(rig, name, 1).await;
}

async fn gemini_group_of(rig: &mut Rig, name: &str, deployments: usize) {
    let group = rig.group(name, ModelGroupKind::Exact, quick(|_| {})).await;
    for _ in 0..deployments {
        rig.deployment(group, STUB_GEMINI, closed_base(), PRICED_MODEL)
            .await;
    }
    rig.publish().await;
}

async fn run(rig: &Rig, body: Value) -> Result<CallResponse<GenerateContentEndpoint>, AppError> {
    rig.pipeline::<GenerateContentEndpoint>()
        .run(rig.inbound(body, &[]))
        .await
}

fn complete(response: CallResponse<GenerateContentEndpoint>) -> Response {
    match response.body {
        ResponseBody::Complete(response) => response,
        ResponseBody::Stream(_) => panic!("a complete response was expected"),
    }
}

fn frames_of(
    response: CallResponse<GenerateContentEndpoint>,
) -> litellm_app::inference::ClientStream {
    match response.body {
        ResponseBody::Stream(body) => body,
        ResponseBody::Complete(_) => panic!("a stream was expected"),
    }
}

#[tokio::test]
async fn generate_content_native_and_bridged_bill_like_chat() {
    bounded(async {
        let mut rig = Rig::open("gc_bills", Setup::default()).await;
        gemini_group(&mut rig, "gem").await;
        let chat_group = rig
            .group("chatg", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(chat_group, STUB, closed_base(), PRICED_MODEL)
            .await;
        rig.publish().await;
        *rig.stub_gemini.usage.lock().unwrap() = rig.stub.usage.clone();

        let native = run(&rig, generate("gem")).await.unwrap();
        let native_cost = native.headers.response_cost;
        assert!(complete(native).candidates.is_some());
        let chatted = rig.call(super::rig::chat("chatg"), &[]).await.unwrap();
        assert!(native_cost.is_some());
        assert_eq!(
            native_cost, chatted.headers.response_cost,
            "the same usage costs the same through generateContent and chat"
        );

        let bridged = run(&rig, generate("chatg")).await.unwrap();
        assert_eq!(
            native_cost, bridged.headers.response_cost,
            "the same usage costs the same through generateContent bridged to chat"
        );
        let body = serde_json::to_value(complete(bridged)).unwrap();
        assert_eq!(
            body["candidates"][0]["content"]["parts"][0]["text"], "original",
            "{body}"
        );
        assert_eq!(
            rig.stub_gemini.calls(),
            1,
            "only the native call reached Gemini"
        );
        let sent = rig.stub.seen.lock().unwrap().clone();
        assert_eq!(sent.len(), 2, "the chat call and the bridged call");
        assert_eq!(sent[1].messages[0].role, "user");
        assert!(
            sent[1].max_tokens.is_some() || sent[1].max_completion_tokens.is_some(),
            "the gateway's output cap goes upstream through the bridge"
        );
        settled_operations(&rig, 3).await;
        let items = written(&rig);
        assert_eq!(items.len(), 3, "one settlement per call");
        let (chat_usage, bridged_usage) = (usage_of(&items[1]), usage_of(&items[2]));
        assert_eq!(
            (chat_usage.input_uncached, chat_usage.output_text),
            (bridged_usage.input_uncached, bridged_usage.output_text),
            "the bridged call settles the usage the chat adapter reported"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn generate_content_downstream_max_output_tokens_is_always_sent() {
    bounded(async {
        let mut rig = Rig::open("gc_cap", Setup::default()).await;
        gemini_group(&mut rig, "gem").await;
        run(&rig, generate("gem")).await.unwrap();
        let sent = rig.stub_gemini.last_request().request.generation_config;
        let cap = sent.and_then(|config| config.max_output_tokens);
        assert!(
            cap.is_some(),
            "no client cap, the gateway's cap goes upstream"
        );

        let mut body = generate("gem");
        body["generationConfig"] = json!({ "max_output_tokens": 7, "temperature": 0.5 });
        run(&rig, body).await.unwrap();
        let sent = rig
            .stub_gemini
            .last_request()
            .request
            .generation_config
            .unwrap();
        assert_eq!(sent.max_output_tokens, Some(7), "a lower client cap stays");
        assert_eq!(
            sent.temperature,
            Some(0.5),
            "the rest of the config is kept"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn stream_generate_content_commit_point_is_first_candidate_with_parts() {
    bounded(async {
        let mut rig = Rig::open("gc_commit", Setup::default()).await;
        gemini_group_of(&mut rig, "gem", 2).await;
        rig.stub_gemini.script(vec![
            Ok(StreamItem::Event(metadata_chunk())),
            Ok(StreamItem::Event(chunk(
                json!({ "candidates": [{ "index": 0 }] }),
            ))),
            Err(overloaded()),
        ]);
        let frames = all_frames(frames_of(run(&rig, streamed("gem")).await.unwrap())).await;
        assert_eq!(
            rig.stub_gemini.calls(),
            2,
            "metadata and a candidate without parts commit nothing, the attempt is retried"
        );
        assert!(
            frames.iter().any(|frame| frame.contains("hello")),
            "{frames:?}"
        );
        assert!(
            !frames
                .iter()
                .any(|frame| frame.contains("promptTokenCount"))
        );

        rig.stub_gemini.script(vec![
            Ok(StreamItem::Event(text_chunk("first", false))),
            Err(overloaded()),
        ]);
        let before = rig.stub_gemini.calls();
        let frames = all_frames(frames_of(run(&rig, streamed("gem")).await.unwrap())).await;
        assert_eq!(
            rig.stub_gemini.calls(),
            before + 1,
            "a candidate with parts commits: the failure after it is not retried"
        );
        assert!(frames.iter().any(|frame| frame.contains("first")));
        let last = frames.last().unwrap();
        assert!(
            last.contains("\"error\"") && last.contains("\"status\""),
            "the stream ends with a Google-shaped error: {last}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn server_tool_calls_are_metered_separately() {
    bounded(async {
        let mut rig = Rig::open("gc_tools", Setup::default()).await;
        gemini_group(&mut rig, "gem").await;
        let tools = BTreeMap::from([
            (ServerToolKind::GoogleMaps, 2),
            (
                ServerToolKind::WebSearch {
                    tier: litellm_domain::usage::SearchTier::Low,
                },
                1,
            ),
        ]);
        rig.stub_gemini.usage.lock().unwrap().server_tool_calls = tools.clone();
        run(&rig, generate("gem")).await.unwrap();
        let usage = usage_of(&written(&rig)[0]);
        assert_eq!(usage.server_tool_calls, tools);
        assert_eq!(
            (usage.input_uncached, usage.output_text),
            (10, 20),
            "tool calls are their own meters, not folded into tokens"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn gemini_count_tokens_creates_no_operation_only_rpm() {
    bounded(async {
        let mut rig = Rig::open("gc_count", super::count_tokens::limited(100)).await;
        let group = rig
            .group("counted", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(group, TOKENIZING, closed_base(), "mistral-small-latest")
            .await;
        rig.publish().await;
        let scope = rig.stack.team_scope();
        let body = json!({ "model": "counted", "contents": contents("hello there") });
        let counted = CountTokens::new(rig.services())
            .run_gemini(rig.inbound(body, &[]))
            .await
            .unwrap();
        assert!(
            counted.estimated,
            "gemini counts are estimated by the gateway"
        );
        assert!(counted.response.input_tokens > 0);
        assert_eq!(rig.stack.counters(&scope).await, (1, 0, 0));
        assert_eq!(rig.stack.operations().await, 0);
        assert_eq!(rig.stub_gemini.calls(), 0);
        rig.close().await;
    })
    .await;
}

fn payloads() -> Vec<(&'static str, Value)> {
    vec![
        (
            "client url",
            json!({ "fileUri": "https://169.254.169.254/latest" }),
        ),
        (
            "gs uri",
            json!({ "fileData": { "fileUri": "gs://other/x.png" } }),
        ),
        ("file id", json!({ "fileId": "file-other-tenant" })),
        (
            "cached content",
            json!({ "cachedContent": "cachedContents/other-tenant" }),
        ),
        (
            "unknown pointer field",
            json!({ "documentUri": "gs://other/doc" }),
        ),
        (
            "pointer in a plain value",
            json!({ "anything": "https://example.com/x.png" }),
        ),
    ]
}

fn merged(base: Value, payload: &Value) -> Value {
    let mut base = base;
    base.as_object_mut()
        .unwrap()
        .extend(payload.as_object().unwrap().clone());
    base
}

/// A Gemini body with `payload` placed at each position a value can ride in.
fn pointer_shapes() -> Vec<(String, Value)> {
    let mut shapes = Vec::new();
    for (name, payload) in payloads() {
        let part = |extra: &Value| json!([{ "role": "user", "parts": [merged(json!({ "text": "x" }), extra)] }]);
        let positions = [
            ("part", json!({ "contents": part(&payload) })),
            (
                "content",
                json!({ "contents": [merged(json!({ "role": "user", "parts": [{ "text": "x" }] }), &payload)] }),
            ),
            (
                "inline blob",
                json!({ "contents": [{ "role": "user", "parts": [{ "inlineData": merged(
                    json!({ "mimeType": "image/png", "data": "AAAA" }), &payload) }] }] }),
            ),
            (
                "system instruction",
                json!({ "contents": contents("x"), "systemInstruction": merged(
                    json!({ "parts": [{ "text": "s" }] }), &payload) }),
            ),
            (
                "tools",
                json!({ "contents": contents("x"), "tools": [merged(json!({}), &payload)] }),
            ),
            (
                "toolConfig",
                json!({ "contents": contents("x"), "toolConfig": merged(
                    json!({ "functionCallingConfig": { "mode": "ANY" } }), &payload) }),
            ),
            (
                "nested toolConfig",
                json!({ "contents": contents("x"), "toolConfig": { "functionCallingConfig": merged(
                    json!({ "mode": "ANY" }), &payload) } }),
            ),
            (
                "generationConfig",
                json!({ "contents": contents("x"), "generationConfig": merged(
                    json!({ "temperature": 0.5 }), &payload) }),
            ),
            (
                "safetySettings",
                json!({ "contents": contents("x"), "safetySettings": [merged(
                    json!({ "category": "HARM_CATEGORY_HARASSMENT" }), &payload)] }),
            ),
            (
                "request extra",
                merged(json!({ "contents": contents("x") }), &payload),
            ),
            (
                "deep array",
                json!({ "contents": contents("x"), "safetySettings": [[[merged(json!({}), &payload)]]] }),
            ),
        ];
        shapes.extend(
            positions
                .into_iter()
                .map(|(position, body)| (format!("{name} in {position}"), body)),
        );
    }
    shapes
}

fn invalid(error: &AppError) -> bool {
    matches!(error, AppError::InvalidRequest { .. })
}

#[tokio::test]
async fn media_gate_covers_every_gemini_entry_point() {
    bounded(async {
        let mut rig = Rig::open("gc_gate", Setup::default()).await;
        gemini_group(&mut rig, "gem").await;
        let counting = CountTokens::new(rig.services());
        for (shape, mut body) in pointer_shapes() {
            let object = body.as_object_mut().unwrap();
            object.insert("model".to_owned(), json!("gem"));
            let mut generating = body.clone();
            generating["stream"] = json!(false);
            let error = run(&rig, generating).await.unwrap_err();
            assert!(invalid(&error), "generateContent, {shape}: {error:?}");

            let mut streaming = body.clone();
            streaming["stream"] = json!(true);
            let error = run(&rig, streaming).await.expect_err("refused");
            assert!(invalid(&error), "streamGenerateContent, {shape}: {error:?}");

            let error = counting
                .run_gemini(rig.inbound(body.clone(), &[]))
                .await
                .unwrap_err();
            assert!(invalid(&error), "countTokens, {shape}: {error:?}");

            let mut nested = json!({ "model": "gem", "generateContentRequest": body.clone() });
            nested["generateContentRequest"]
                .as_object_mut()
                .unwrap()
                .remove("model");
            let error = counting
                .run_gemini(rig.inbound(nested, &[]))
                .await
                .unwrap_err();
            assert!(invalid(&error), "countTokens nested, {shape}: {error:?}");

            let error = counting
                .run_token_counter(rig.inbound(body, &[]))
                .await
                .unwrap_err();
            assert!(invalid(&error), "token_counter, {shape}: {error:?}");
        }
        assert_eq!(rig.stub_gemini.calls(), 0, "nothing reached the upstream");
        assert_eq!(rig.stack.operations().await, 0, "nothing was admitted");

        let legitimate = json!({
            "model": "gem", "stream": false,
            "contents": [{ "role": "user", "parts": [
                { "text": "see https://example.com and gs://bucket" },
                { "inlineData": { "mimeType": "image/png", "data": "AAAA" } },
                { "functionCall": { "name": "f", "args": { "url": "https://example.com" } } }] }],
            "tools": [{ "functionDeclarations": [{ "name": "f", "parameters": { "type": "object",
                "properties": { "url": { "type": "string" } } } }] }, { "googleSearch": {} }],
            "toolConfig": { "functionCallingConfig": { "mode": "ANY" } },
            "generationConfig": { "temperature": 0.5 },
        });
        run(&rig, legitimate).await.unwrap();
        assert_eq!(
            rig.stub_gemini.calls(),
            1,
            "inline media and plain text are served"
        );
        rig.close().await;
    })
    .await;
}

fn anthropic_shapes() -> Vec<(String, Value)> {
    let message = |content: Value| json!([{ "role": "user", "content": content }]);
    let mut shapes = Vec::new();
    for (name, payload) in [
        (
            "client url",
            json!({ "type": "url", "url": "https://169.254.169.254/x.png" }),
        ),
        (
            "file id",
            json!({ "type": "file", "file_id": "file_other_tenant" }),
        ),
        (
            "unknown pointer field",
            json!({ "type": "base64", "documentUri": "gs://o/d" }),
        ),
        (
            "pointer in a plain value",
            json!({ "type": "base64", "media_type": "https://x/y" }),
        ),
    ] {
        let image = json!({ "type": "image", "source": payload.clone() });
        let positions = [
            (
                "messages",
                json!({ "messages": message(json!([image.clone()])) }),
            ),
            (
                "tool result",
                json!({ "messages": message(json!([{ "type": "tool_result", "tool_use_id": "t",
                    "content": [image.clone()] }])) }),
            ),
            (
                "deep array",
                json!({ "messages": message(json!([{ "type": "document", "context": [[[image.clone()]]] }])) }),
            ),
            (
                "system",
                json!({ "messages": message(json!("hi")), "system": [image.clone()] }),
            ),
            (
                "tools",
                json!({ "messages": message(json!("hi")),
                    "tools": [{ "name": "t", "input_schema": { "type": "object" }, "extra_source": image.clone() }] }),
            ),
            (
                "extra",
                json!({ "messages": message(json!("hi")), "mcp_servers": [{ "type": "url", "url": "https://mcp.example.com" }] }),
            ),
            (
                "nested extra",
                json!({ "messages": message(json!("hi")), "metadata": { "deep": [image.clone()] } }),
            ),
        ];
        shapes.extend(
            positions
                .into_iter()
                .map(|(position, body)| (format!("{name} in {position}"), body)),
        );
    }
    shapes
}

#[tokio::test]
async fn messages_count_gate_covers_every_carrier_and_never_reaches_the_native_adapter() {
    bounded(async {
        let mut rig = Rig::open("gc_messages_gate", super::count_tokens::limited(100)).await;
        let group = rig
            .group("native", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(group, STUB_COUNT, closed_base(), "claude-x")
            .await;
        rig.publish().await;
        let counting = CountTokens::new(rig.services());
        for (shape, mut body) in anthropic_shapes() {
            body["model"] = json!("native");
            let error = counting
                .run(rig.inbound(body.clone(), &[]))
                .await
                .unwrap_err();
            assert!(invalid(&error), "count_tokens, {shape}: {error:?}");
        }
        assert_eq!(rig.stub_count.calls.load(Ordering::SeqCst), 0);
        let legitimate = json!({ "model": "native", "system": "see https://example.com",
            "messages": [{ "role": "user", "content": [
                { "type": "text", "text": "https://example.com" },
                { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "AAAA" } },
                { "type": "tool_use", "id": "t", "name": "f", "input": { "url": "https://example.com" } }] }],
            "tools": [{ "name": "f", "input_schema": { "type": "object",
                "properties": { "url": { "type": "string" } } } }] });
        let counted = counting
            .run(rig.inbound(legitimate, &[]))
            .await
            .unwrap();
        assert!(!counted.estimated);
        assert_eq!(counted.response.input_tokens, COUNTED);
        assert_eq!(rig.stub_count.calls.load(Ordering::SeqCst), 1);
        rig.close().await;
    })
    .await;
}

#[test]
fn invocation_takes_model_and_stream_from_the_body_and_keeps_raw_fields() {
    let body = json!({
        "model": "gem", "stream": true,
        "contents": [{ "role": "user", "parts": [
            { "functionResponse": { "name": "f", "response": { "ok": true } } }] }],
        "generation_config": { "max_output_tokens": 5 },
        "futureField": 1,
    });
    let parsed: Invocation = serde_json::from_value(body.clone()).unwrap();
    assert_eq!(parsed.model, "gem");
    assert!(parsed.stream);
    assert_eq!(
        parsed.request.generation_config.unwrap().max_output_tokens,
        Some(5)
    );
    assert_eq!(parsed.request.extra.get("futureField"), Some(&json!(1)));
    let again = serde_json::to_value(parsed_back(&body)).unwrap();
    assert_eq!(again["model"], "gem");
    assert_eq!(again["stream"], true);
    assert_eq!(
        again["contents"][0]["parts"][0]["functionResponse"]["response"]["ok"],
        true
    );
    assert!(serde_json::from_value::<Invocation>(json!({ "contents": [] })).is_err());
    assert!(
        serde_json::from_value::<Invocation>(
            json!({ "model": "m", "stream": "yes", "contents": [] })
        )
        .is_err()
    );
}

fn parsed_back(body: &Value) -> Invocation {
    serde_json::from_value(body.clone()).unwrap()
}

fn duplicate_shapes() -> Vec<(String, String)> {
    let clean = r#"{"mimeType":"image/png","data":"AAAA"}"#;
    let pointer = r#"{"fileUri":"gs://other/x.png"}"#;
    let mut shapes = Vec::new();
    for (order, (first, second)) in [
        ("clean first", (clean, pointer)),
        ("pointer first", (pointer, clean)),
    ] {
        let positions = [
            (
                "top level",
                format!(r#""toolConfig":{first},"toolConfig":{second}"#),
            ),
            (
                "contents",
                format!(
                    r#""contents":[{{"role":"user","parts":[{{"text":"x","inlineData":{first},"inlineData":{second}}}]}}]"#
                ),
            ),
            (
                "messages",
                format!(
                    r#""messages":[{{"role":"user","content":[{{"type":"image","source":{first},"source":{second}}}]}}]"#
                ),
            ),
            (
                "extra",
                format!(r#""futureField":{first},"futureField":{second}"#),
            ),
            (
                "deep array",
                format!(r#""safetySettings":[[[{{"k":{first},"k":{second}}}]]]"#),
            ),
            (
                "repeated model",
                format!(r#""model":"other","model":"gem","extra":{first}"#),
            ),
        ];
        shapes.extend(
            positions
                .into_iter()
                .map(|(position, member)| (format!("{position}, {order}"), member)),
        );
    }
    shapes
}

#[tokio::test]
async fn repeated_keys_are_refused_at_every_entry_point() {
    bounded(async {
        let mut rig = Rig::open("gc_duplicates", super::count_tokens::limited(1000)).await;
        gemini_group(&mut rig, "gem").await;
        let native = rig
            .group("native", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(native, STUB_COUNT, closed_base(), "claude-x")
            .await;
        rig.publish().await;
        let counting = CountTokens::new(rig.services());
        let raw = |model: &str, member: &str, tail: &str| {
            let mut inbound = rig.inbound(json!({}), &[]);
            inbound.body = format!(r#"{{"model":"{model}",{member}{tail}}}"#).into();
            inbound
        };
        for (shape, member) in duplicate_shapes() {
            let error = rig
                .pipeline::<GenerateContentEndpoint>()
                .run(raw(
                    "gem",
                    &member,
                    r#","contents":[{"parts":[{"text":"x"}]}]"#,
                ))
                .await
                .expect_err("refused");
            assert!(invalid(&error), "generateContent, {shape}: {error:?}");
            let error = counting
                .run_gemini(raw("gem", &member, ""))
                .await
                .unwrap_err();
            assert!(invalid(&error), "countTokens, {shape}: {error:?}");
            let error = counting
                .run_token_counter(raw(
                    "gem",
                    &member,
                    r#","contents":[{"parts":[{"text":"x"}]}]"#,
                ))
                .await
                .unwrap_err();
            assert!(invalid(&error), "token_counter, {shape}: {error:?}");
            let error = counting
                .run(raw(
                    "native",
                    &member,
                    r#","messages":[{"role":"user","content":"hi"}]"#,
                ))
                .await
                .unwrap_err();
            assert!(invalid(&error), "count_tokens, {shape}: {error:?}");
        }
        assert_eq!(rig.stub_gemini.calls(), 0);
        assert_eq!(rig.stub_count.calls.load(Ordering::SeqCst), 0);
        assert_eq!(rig.stack.operations().await, 0);

        let unique = raw(
            "gem",
            r#""contents":[{"parts":[{"text":"x"}]}],"generationConfig":{"temperature":0.5}"#,
            "",
        );
        rig.pipeline::<GenerateContentEndpoint>()
            .run(unique)
            .await
            .unwrap();
        assert_eq!(
            rig.stub_gemini.calls(),
            1,
            "a body without repeated keys is served"
        );
        rig.close().await;
    })
    .await;
}

async fn group_on(rig: &mut Rig, name: &str, provider: &str) {
    let group = rig.group(name, ModelGroupKind::Exact, quick(|_| {})).await;
    rig.deployment(group, provider, closed_base(), PRICED_MODEL)
        .await;
    rig.publish().await;
}

/// The JSON of every `data:` line of the frames.
fn data_payloads(frames: &[String]) -> Vec<Value> {
    frames
        .iter()
        .flat_map(|frame| frame.lines())
        .filter_map(|line| line.strip_prefix("data: "))
        .filter_map(|data| serde_json::from_str(data).ok())
        .collect()
}

fn parts(chunks: &[Value]) -> Vec<&Value> {
    chunks
        .iter()
        .filter_map(|chunk| chunk["candidates"][0]["content"]["parts"].as_array())
        .flatten()
        .collect()
}

fn text_of(chunks: &[Value]) -> String {
    parts(chunks)
        .into_iter()
        .filter(|part| part["thought"] != true)
        .filter_map(|part| part["text"].as_str())
        .collect()
}

fn with_thoughts(mut body: Value) -> Value {
    body["generationConfig"] = json!({ "thinkingConfig": { "includeThoughts": true } });
    body
}

fn reported() -> Usage {
    Usage {
        input_uncached: 11,
        output_text: 5,
        usage_source: UsageSource::Upstream,
        ..Usage::estimated()
    }
}

fn assert_settled_once(rig: &Rig, expected: &Usage) {
    let items = written(rig);
    assert_eq!(items.len(), 1, "one settlement");
    let settled = usage_of(&items[0]);
    assert_eq!(
        (settled.input_uncached, settled.output_text),
        (expected.input_uncached, expected.output_text),
        "the ledger settles what the adapter reported"
    );
    assert_eq!(basis_of(&items[0]), SettlementBasis::Authoritative);
}

pub(super) fn messages_answer(text: &str, usage: &Usage) -> Vec<Scripted> {
    vec![
        Scripted::Chunk(json!({
            "type": "message_start",
            "message": {"id": "msg_up", "type": "message", "role": "assistant", "model": "claude",
                        "content": [], "stop_reason": null,
                        "usage": {"input_tokens": 11, "output_tokens": 1}},
        })),
        Scripted::Chunk(json!({
            "type": "content_block_start", "index": 0,
            "content_block": {"type": "text", "text": ""},
        })),
        Scripted::Chunk(json!({
            "type": "content_block_delta", "index": 0,
            "delta": {"type": "text_delta", "text": text},
        })),
        Scripted::Chunk(json!({"type": "content_block_stop", "index": 0})),
        Scripted::Chunk(json!({
            "type": "message_delta", "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 5},
        })),
        Scripted::Chunk(json!({"type": "message_stop"})),
        Scripted::Usage(usage.clone()),
    ]
}

pub(super) fn responses_answer(text: &str, usage: &Usage) -> Vec<Scripted> {
    let message = json!({
        "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    });
    vec![
        Scripted::Chunk(json!({
            "type": "response.created",
            "response": {"id": "resp_up", "object": "response", "status": "in_progress",
                         "model": "stub", "output": []},
        })),
        Scripted::Chunk(json!({
            "type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0,
            "content_index": 0, "delta": text,
        })),
        Scripted::Chunk(json!({
            "type": "response.output_item.done", "output_index": 0, "item": message,
        })),
        Scripted::Chunk(json!({
            "type": "response.completed",
            "response": {
                "id": "resp_up", "object": "response", "created_at": 1, "model": "stub",
                "status": "completed", "output": [message],
                "usage": {"input_tokens": 11, "output_tokens": 5, "total_tokens": 16},
            },
        })),
        Scripted::Usage(usage.clone()),
    ]
}

#[tokio::test]
async fn stream_generate_content_through_a_chat_deployment_is_chunked_and_settles_the_reported_usage()
 {
    bounded(async {
        let mut rig = Rig::open("gc_bridge_chat_stream", Setup::default()).await;
        group_on(&mut rig, "chatg", STUB).await;
        let usage = reported();
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(super::rig::default_script(&usage));
        let frames = all_frames(frames_of(run(&rig, streamed("chatg")).await.unwrap())).await;
        let chunks = data_payloads(&frames);
        assert_eq!(text_of(&chunks), "hello", "{frames:?}");
        assert!(
            !frames.iter().any(|frame| frame.contains("[DONE]")),
            "a Gemini stream has no terminator: {frames:?}"
        );
        assert!(
            chunks
                .iter()
                .any(|chunk| chunk["candidates"][0]["finishReason"] == "STOP"),
            "{frames:?}"
        );
        let metadata = chunks
            .iter()
            .rev()
            .find_map(|chunk| chunk.get("usageMetadata"))
            .unwrap_or_else(|| panic!("no usageMetadata: {frames:?}"));
        assert_eq!(metadata["promptTokenCount"], usage.input_uncached);
        assert_eq!(metadata["candidatesTokenCount"], usage.output_text);
        assert_eq!(rig.stub_gemini.calls(), 0);
        assert_eq!(rig.stub.seen.lock().unwrap()[0].stream, Some(true));
        settled_operations(&rig, 1).await;
        assert_settled_once(&rig, &usage);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn stream_generate_content_gets_the_usage_a_chat_upstream_reports_out_of_band() {
    bounded(async {
        let mut rig = Rig::open("gc_bridge_out_of_band", Setup::default()).await;
        group_on(&mut rig, "chatg", STUB).await;
        let usage = reported();
        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({"role": "assistant", "content": ""})),
            delta(json!({"content": "hello"})),
            finish(),
            Scripted::Usage(usage.clone()),
        ]);
        let frames = all_frames(frames_of(run(&rig, streamed("chatg")).await.unwrap())).await;
        let chunks = data_payloads(&frames);
        let metadata = chunks
            .iter()
            .rev()
            .find_map(|chunk| chunk.get("usageMetadata"))
            .unwrap_or_else(|| panic!("no usageMetadata: {frames:?}"));
        assert_eq!(
            metadata["candidatesTokenCount"], usage.output_text,
            "the client's figure is the ledger's: {frames:?}"
        );
        settled_operations(&rig, 1).await;
        assert_settled_once(&rig, &usage);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn thought_parts_reach_the_client_only_when_the_request_includes_thoughts() {
    bounded(async {
        let mut rig = Rig::open("gc_bridge_thoughts", Setup::default()).await;
        group_on(&mut rig, "chatg", STUB).await;
        let usage = reported();
        let thinking = || {
            vec![
                delta(json!({"role": "assistant", "content": ""})),
                delta(json!({"reasoning_content": "pondering"})),
                delta(json!({"content": "hello"})),
                finish(),
                usage_chunk(usage.input_uncached, usage.output_text),
                Scripted::Usage(usage.clone()),
            ]
        };
        rig.stub.scripts.lock().unwrap().push_back(thinking());
        let frames = all_frames(frames_of(run(&rig, streamed("chatg")).await.unwrap())).await;
        let chunks = data_payloads(&frames);
        assert_eq!(text_of(&chunks), "hello");
        assert!(
            !parts(&chunks).iter().any(|part| part["thought"] == true)
                && !frames.iter().any(|frame| frame.contains("pondering")),
            "thoughts nobody asked for are dropped: {frames:?}"
        );

        rig.stub.scripts.lock().unwrap().push_back(thinking());
        let frames = all_frames(frames_of(
            run(&rig, with_thoughts(streamed("chatg"))).await.unwrap(),
        ))
        .await;
        let chunks = data_payloads(&frames);
        assert!(
            parts(&chunks)
                .iter()
                .any(|part| part["thought"] == true && part["text"] == "pondering"),
            "includeThoughts brings the thought part back: {frames:?}"
        );
        assert_eq!(text_of(&chunks), "hello");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_cut_bridged_generate_content_stream_ends_with_a_google_error_and_settles_partial() {
    bounded(async {
        let mut rig = Rig::open("gc_bridge_cut", Setup::default()).await;
        group_on(&mut rig, "chatg", STUB).await;
        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({"role": "assistant", "content": ""})),
            delta(json!({"content": "hello world"})),
            Scripted::Fail(overloaded()),
        ]);
        let frames = all_frames(frames_of(run(&rig, streamed("chatg")).await.unwrap())).await;
        let last = frames.last().unwrap();
        assert!(
            last.contains("\"error\"") && last.contains("\"status\""),
            "the stream ends with a Google-shaped error: {last}"
        );
        settled_operations(&rig, 1).await;
        let items = written(&rig);
        assert_eq!(items.len(), 1);
        assert_eq!(basis_of(&items[0]), SettlementBasis::PartialEvidence);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_upstream_failure_of_a_bridged_generate_content_call_is_an_upstream_error() {
    bounded(async {
        let mut rig = Rig::open("gc_bridge_failure", Setup::default()).await;
        group_on(&mut rig, "chatg", STUB).await;
        *rig.stub.fail.lock().unwrap() = Some(overloaded());
        let error = run(&rig, generate("chatg")).await.unwrap_err();
        assert!(matches!(error, AppError::Upstream(_)), "{error:?}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn generate_content_through_a_responses_deployment_is_answered_whole_and_streamed() {
    bounded(async {
        let mut rig = Rig::open("gc_bridge_responses", Setup::default()).await;
        group_on(&mut rig, "respg", STUB_RESPONSES).await;
        let body =
            serde_json::to_value(complete(run(&rig, generate("respg")).await.unwrap())).unwrap();
        assert_eq!(
            body["candidates"][0]["content"]["parts"][0]["text"], "hello",
            "{body}"
        );
        assert_eq!(rig.stub_responses.requests().len(), 1);
        settled_operations(&rig, 1).await;
        assert_settled_once(&rig, &rig.stub_responses.usage);

        let usage = reported();
        rig.stub_responses
            .script(responses_answer("streamed", &usage));
        let frames = all_frames(frames_of(run(&rig, streamed("respg")).await.unwrap())).await;
        let chunks = data_payloads(&frames);
        assert_eq!(text_of(&chunks), "streamed", "{frames:?}");
        assert_eq!(
            rig.stub_responses.requests()[1].stream,
            Some(true),
            "the stream flag of streamGenerateContent reaches the target"
        );
        settled_operations(&rig, 2).await;
        let items = written(&rig);
        assert_eq!(items.len(), 2, "one settlement per call");
        let settled = usage_of(&items[1]);
        assert_eq!(
            (settled.input_uncached, settled.output_text),
            (usage.input_uncached, usage.output_text)
        );
        assert_eq!(rig.stub_gemini.calls(), 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn stream_generate_content_through_a_messages_deployment_maps_top_k_and_settles_the_reported_usage()
 {
    bounded(async {
        let mut rig = Rig::open("gc_bridge_messages", Setup::default()).await;
        group_on(&mut rig, "msgg", STUB_MESSAGES).await;
        let usage = reported();
        rig.stub_messages
            .scripts
            .lock()
            .unwrap()
            .push_back(messages_answer("hello", &usage));
        let mut body = streamed("msgg");
        body["generationConfig"] = json!({ "topK": 5 });
        let frames = all_frames(frames_of(run(&rig, body).await.unwrap())).await;
        let chunks = data_payloads(&frames);
        assert_eq!(text_of(&chunks), "hello", "{frames:?}");
        let sent = rig.stub_messages.seen.lock().unwrap().clone();
        assert_eq!(sent.len(), 1);
        assert_eq!(
            sent[0].top_k,
            Some(5),
            "topK is mapped on a messages target"
        );
        assert_eq!(sent[0].stream, Some(true));
        settled_operations(&rig, 1).await;
        assert_settled_once(&rig, &usage);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_generate_content_request_the_bridge_refuses_is_the_clients_error_and_nothing_is_sent() {
    bounded(async {
        let mut rig = Rig::open("gc_bridge_refused", Setup::default()).await;
        group_on(&mut rig, "chatg", STUB).await;
        group_on(&mut rig, "msgg", STUB_MESSAGES).await;
        let refused = |error: &AppError, expected: &str| {
            assert!(
                matches!(error, AppError::Bridge(BridgeError::Unsupported { field }) if field == expected),
                "{error:?}"
            );
        };

        let mut body = generate("chatg");
        body["safetySettings"] =
            json!([{ "category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE" }]);
        refused(&run(&rig, body).await.unwrap_err(), "safetySettings");

        let mut body = generate("chatg");
        body["generationConfig"] = json!({ "topK": 5 });
        refused(&run(&rig, body).await.unwrap_err(), "generationConfig.topK");

        let mut body = streamed("msgg");
        body["safetySettings"] =
            json!([{ "category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE" }]);
        refused(&run(&rig, body).await.unwrap_err(), "safetySettings");

        assert_eq!(rig.stub.seen.lock().unwrap().len(), 0, "no chat call");
        assert_eq!(rig.stub_messages.calls.load(Ordering::SeqCst), 0);
        rig.close().await;
    })
    .await;
}
