//! P5 Task 24, batch C1: the config-only chat providers (design §7.3.2). Each request is checked
//! against the spec the gateway ships, not a stand-in. What the specs declare comes from the
//! reference gateway and the vendors' API references, checked 2026-11-13, doc, not recorded.

use bytes::Bytes;
use futures_util::StreamExt;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::catalog::parse_document;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_infra_http::UrlPolicy;
use litellm_infra_providers_compat::BUILTIN_SPECS;
use litellm_infra_providers_compat::adapter::{CompatAdapter, CompatDeps};
use litellm_infra_providers_compat::quirks::builtin_registry;
use litellm_infra_providers_compat::spec::{
    KnownIds, ProviderSpec, ServerTools, SpecError, SpecProtocol, ValidatedSpec,
};
use litellm_infra_providers_compat::validate::validate;
use litellm_ports::provider::{
    AudioProvider, ChatProvider, CompletionProvider, CostBoundProvider, EmbeddingsProvider,
    FrozenBody, ImagesProvider, MessagesProvider, ModelFlags, Outcome, Protocol, ProtocolSet,
    RerankProvider, ResolvedCredentials, ResponsesProvider, UnsupportedFlags, Upload, UploadPart,
    UpstreamError,
};
use litellm_protocol::{audio, chat, completions, embeddings, images, messages, rerank, responses};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use url::Url;

use super::p5_services::{BASE, adapter, deps, frozen};
use super::wire::{SECRET, Target, call, price};

const C1: [&str; 11] = [
    "abliteration",
    "ai21",
    "aihubmix",
    "anyscale",
    "apertis",
    "cerebras",
    "charity_engine",
    "chutes",
    "clf_ai_gateway",
    "cognition",
    "crusoe",
];

const C2: [&str; 12] = [
    "darkbloom",
    "datarobot",
    "empower",
    "galadriel",
    "github",
    "gmi",
    "gradient_ai",
    "helicone",
    "inception",
    "kyma",
    "libertai",
    "llamagate",
];

const C3: [&str; 10] = [
    "maritalk",
    "morph",
    "poe",
    "publicai",
    "reka",
    "scx-ai",
    "streamlake",
    "synthetic",
    "venice",
    "xiaomi_mimo",
];

const C4_CHAT_RESPONSES_MESSAGES: [&str; 7] = [
    "aiand",
    "coralbricks",
    "cortecs",
    "inferenceapis",
    "openinfer",
    "prism",
    "openai_like",
];

const C4_CHAT_RESPONSES: [&str; 7] = [
    "empiriolabs",
    "neosantara",
    "parasail",
    "pinstripes",
    "refuseless",
    "tensormesh",
    "zerogpu",
];

fn batch_ids() -> impl Iterator<Item = &'static str> {
    C1.into_iter()
        .chain(C2)
        .chain(C3)
        .chain(C4_CHAT_RESPONSES_MESSAGES)
        .chain(C4_CHAT_RESPONSES)
        .chain(C5)
        .chain(C6)
        .chain(D1)
        .chain(D2.into_iter().filter(|id| *id != "ragflow"))
        .chain(D3)
        .chain(D4)
        .chain(["snowflake", "bedrock_mantle", "gdc"])
        .chain(F)
}

fn chat_path(id: &str) -> String {
    ProviderSpec::from_toml(spec_text(id))
        .unwrap()
        .endpoint
        .paths
        .chat
        .unwrap()
}

fn spec_text(id: &str) -> &'static str {
    BUILTIN_SPECS
        .iter()
        .find(|(spec, _)| *spec == id)
        .map(|(_, text)| *text)
        .unwrap()
}

fn output_cap(id: &str) -> String {
    ProviderSpec::from_toml(spec_text(id))
        .unwrap()
        .params
        .chat
        .unwrap()
        .output_cap
        .unwrap()
}

fn completion() -> Reply {
    Reply::json(
        200,
        &json!({
            "id": "c1", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        }),
    )
}

fn request(extra: Value) -> chat::Request {
    let mut body = json!({"model": "client-name", "messages": [{"role": "user", "content": "hi"}]});
    if let (Some(target), Value::Object(extra)) = (body.as_object_mut(), extra) {
        target.extend(extra);
    }
    serde_json::from_value(body).unwrap()
}

async fn send(
    id: &str,
    extra: Value,
) -> (
    Result<(), litellm_ports::provider::UpstreamError>,
    RecordingServer,
) {
    let server = RecordingServer::start().await.unwrap();
    server.queue(completion());
    let base = format!("{}/v1", server.base_url());
    let target = Target::new(id, &base, "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text(id));
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let result = adapter
        .chat(call(request(extra), &view, &creds, &span))
        .await
        .map(|outcome| assert!(matches!(outcome, Outcome::Complete(..))));
    (result, server)
}

async fn send_flagged(
    id: &str,
    flags: Option<ModelFlags>,
    extra: Value,
) -> (Result<(), UpstreamError>, RecordingServer) {
    send_spec(spec_text(id), id, flags, extra).await
}

async fn send_spec(
    text: &str,
    id: &str,
    flags: Option<ModelFlags>,
    extra: Value,
) -> (Result<(), UpstreamError>, RecordingServer) {
    let server = RecordingServer::start().await.unwrap();
    server.queue(completion());
    let base = format!("{}/v1", server.base_url());
    let mut target = Target::new(id, &base, "upstream-model");
    target.flags = flags;
    let view = target.view();
    let adapter = adapter(text);
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let result = adapter
        .chat(call(request(extra), &view, &creds, &span))
        .await
        .map(|_| ());
    (result, server)
}

const PLAIN: ModelFlags = ModelFlags {
    reasoning: false,
    thinking_always_on: false,
    adaptive_thinking: false,
    function_calling: false,
    response_schema: false,
    unsupported: NOTHING_UNSUPPORTED,
};

const NOTHING_UNSUPPORTED: UnsupportedFlags = UnsupportedFlags {
    reasoning: false,
    thinking_always_on: false,
    adaptive_thinking: false,
    function_calling: false,
    response_schema: false,
};

#[tokio::test]
async fn every_c1_provider_posts_chat_under_the_deployment_base_with_a_bearer_key() {
    for id in batch_ids() {
        let (result, server) = send(id, json!({})).await;
        result.unwrap();
        let sent = server.requests();
        assert_eq!(sent.len(), 1, "{id}");
        assert_eq!(sent[0].method, "POST", "{id}");
        assert_eq!(sent[0].path, format!("/v1{}", chat_path(id)), "{id}");
        assert_eq!(
            sent[0].header("authorization"),
            Some(format!("Bearer {SECRET}").as_str()),
            "{id}"
        );
        assert_eq!(sent[0].json()["model"], "upstream-model", "{id}");
    }
}

#[tokio::test]
async fn the_output_cap_is_sent_under_the_name_the_spec_declares_whichever_name_the_client_used() {
    for id in batch_ids() {
        let cap = output_cap(id);
        let other = if cap == "max_tokens" {
            "max_completion_tokens"
        } else {
            "max_tokens"
        };
        for client_name in ["max_tokens", "max_completion_tokens"] {
            let (result, server) = send(id, json!({ client_name: 7 })).await;
            result.unwrap();
            let body = server.requests()[0].json();
            assert_eq!(body[&cap], 7, "{id} {client_name}");
            assert!(body.get(other).is_none(), "{id} {client_name}");
        }
    }
}

#[tokio::test]
async fn a_parameter_the_spec_does_not_list_is_refused_before_anything_is_sent() {
    for id in ["ai21", "cerebras"] {
        let (result, server) = send(id, json!({"stream_options": {"include_usage": true}})).await;
        let error = result.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{id}"
        );
        assert!(server.requests().is_empty(), "{id}");
    }
    let (result, server) = send("ai21", json!({"top_p": 0.5, "n": 2})).await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert_eq!(
        (body["top_p"].as_f64(), body["n"].as_u64()),
        (Some(0.5), Some(2))
    );
}

#[test]
fn ai21_chat_is_an_alias_not_a_second_spec() {
    assert!(BUILTIN_SPECS.iter().all(|(id, _)| *id != "ai21_chat"));
    let spec = ProviderSpec::from_toml(spec_text("ai21")).unwrap();
    assert!(spec.aliases.contains("ai21_chat"));
}

fn chat_bound(id: &str) -> Result<UpperBound, Unboundable> {
    let target = Target::new(id, "http://127.0.0.1:1/v1", "upstream-model");
    adapter(spec_text(id)).bound(
        &target.view(),
        &frozen(FrozenBody::Chat(request(json!({"max_tokens": 16})))),
        &price(),
    )
}

#[test]
fn a_hard_budget_refuses_a_provider_whose_output_cap_is_not_documented_as_enforced() {
    for id in batch_ids() {
        let spec = ProviderSpec::from_toml(spec_text(id)).unwrap();
        if !spec.cost_bound.output_cap_enforced {
            assert!(chat_bound(id).is_err(), "{id}");
        }
    }
    assert!(
        !ProviderSpec::from_toml(spec_text("ai21"))
            .unwrap()
            .cost_bound
            .output_cap_enforced
    );
}

fn declared_base(id: &str) -> String {
    ProviderSpec::from_toml(spec_text(id))
        .unwrap()
        .endpoint
        .base_url
        .unwrap()
}

#[test]
fn the_chat_path_is_appended_to_the_base_never_replacing_its_path() {
    let datarobot = format!("{}{}", declared_base("datarobot"), chat_path("datarobot"));
    assert!(
        datarobot.ends_with("/api/v2/genai/llmgw/chat/completions"),
        "{datarobot}"
    );
    let serverless = format!(
        "{}{}",
        declared_base("gradient_ai"),
        chat_path("gradient_ai")
    );
    assert!(
        serverless.ends_with("inference.do-ai.run/v1/chat/completions"),
        "{serverless}"
    );
    let agent = format!("https://agent.example.test/api{}", chat_path("gradient_ai"));
    assert!(agent.ends_with("/api/v1/chat/completions"));
}

#[tokio::test]
async fn parameters_outside_the_declared_table_are_refused_before_anything_is_sent() {
    for (id, extra) in [
        (
            "gradient_ai",
            json!({"tools": [{"type": "function", "function": {"name": "f"}}]}),
        ),
        ("gradient_ai", json!({"not_declared": 3})),
        ("inception", json!({"n": 2})),
        ("inception", json!({"not_declared": true})),
    ] {
        let (result, server) = send(id, extra.clone()).await;
        let error = result.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{id} {extra}"
        );
        assert!(server.requests().is_empty(), "{id} {extra}");
    }
    let (result, server) = send("inception", json!({"reasoning_effort": "low"})).await;
    result.unwrap();
    assert_eq!(server.requests()[0].json()["reasoning_effort"], "low");
}

#[tokio::test]
async fn scx_ai_clamps_temperature_to_the_spec_declared_bound_and_leaves_lower_values() {
    let bound = ProviderSpec::from_toml(spec_text("scx-ai"))
        .unwrap()
        .params
        .chat
        .unwrap()
        .clamps["temperature"]
        .max
        .unwrap();
    assert!(bound < 2.0, "tighter than the OpenAI temperature range");
    let (result, server) = send("scx-ai", json!({"temperature": bound + 1.0})).await;
    result.unwrap();
    assert_eq!(
        server.requests()[0].json()["temperature"].as_f64(),
        Some(bound)
    );
    let (result, server) = send("scx-ai", json!({"temperature": 0.5})).await;
    result.unwrap();
    assert_eq!(
        server.requests()[0].json()["temperature"].as_f64(),
        Some(0.5)
    );
}

#[test]
fn veniceai_is_an_alias_not_a_second_spec() {
    assert!(BUILTIN_SPECS.iter().all(|(id, _)| *id != "veniceai"));
    assert!(
        ProviderSpec::from_toml(spec_text("venice"))
            .unwrap()
            .aliases
            .contains("veniceai")
    );
}

fn responses_request(extra: Value) -> responses::Request {
    let mut body = json!({"model": "client-name", "input": "hi"});
    if let (Some(target), Value::Object(extra)) = (body.as_object_mut(), extra) {
        target.extend(extra);
    }
    serde_json::from_value(body).unwrap()
}

fn messages_request() -> messages::Request {
    serde_json::from_value(json!({
        "model": "client-name", "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap()
}

fn responses_reply() -> Reply {
    Reply::json(
        200,
        &json!({
            "id": "resp_1", "object": "response", "model": "m", "status": "completed",
            "output": [], "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7}
        }),
    )
}

fn messages_reply(usage: Value) -> Reply {
    Reply::json(
        200,
        &json!({
            "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn", "stop_sequence": null, "usage": usage
        }),
    )
}

fn responses_ids() -> impl Iterator<Item = &'static str> {
    C4_CHAT_RESPONSES_MESSAGES
        .into_iter()
        .chain(C4_CHAT_RESPONSES)
        .chain(["perplexity"])
}

async fn send_responses(id: &str, extra: Value) -> RecordingServer {
    let server = RecordingServer::start().await.unwrap();
    server.queue(responses_reply());
    let base = format!("{}/v1", server.base_url());
    let target = Target::new(id, &base, "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text(id));
    let creds = adapter
        .credentials_for(Some(SpecProtocol::Responses), &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    adapter
        .responses(call(responses_request(extra), &view, &creds, &span))
        .await
        .unwrap();
    server
}

async fn send_messages(id: &str, usage: Value) -> (RecordingServer, Usage) {
    let server = RecordingServer::start().await.unwrap();
    server.queue(messages_reply(usage));
    let base = format!("{}/v1", server.base_url());
    let target = Target::new(id, &base, "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text(id));
    let creds = adapter
        .credentials_for(Some(SpecProtocol::Messages), &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let Outcome::Complete(_, usage) = adapter
        .messages(call(messages_request(), &view, &creds, &span))
        .await
        .unwrap()
    else {
        panic!("expected a complete outcome");
    };
    (server, usage)
}

#[tokio::test]
async fn responses_and_messages_requests_reach_their_own_endpoint_and_are_not_bridged_to_chat() {
    for id in responses_ids() {
        let server = send_responses(id, json!({})).await;
        let sent = server.requests();
        assert_eq!(sent.len(), 1, "{id}");
        assert_eq!(sent[0].path, "/v1/responses", "{id}");
        assert_eq!(
            sent[0].header("authorization"),
            Some(format!("Bearer {SECRET}").as_str()),
            "{id}"
        );
        assert_eq!(sent[0].json()["model"], "upstream-model", "{id}");
    }
    for id in C4_CHAT_RESPONSES_MESSAGES {
        let (server, _) = send_messages(id, json!({"input_tokens": 3, "output_tokens": 2})).await;
        let sent = server.requests();
        assert_eq!(sent.len(), 1, "{id}");
        assert_eq!(sent[0].path, "/v1/messages", "{id}");
        assert_eq!(
            sent[0].header("authorization"),
            Some(format!("Bearer {SECRET}").as_str()),
            "{id}"
        );
    }
}

#[tokio::test]
async fn responses_store_is_forced_false_for_every_responses_spec() {
    for id in responses_ids() {
        for extra in [json!({"store": true}), json!({})] {
            let server = send_responses(id, extra.clone()).await;
            assert_eq!(
                server.requests()[0].json()["store"],
                json!(false),
                "{id} {extra}"
            );
        }
    }
}

#[tokio::test]
async fn the_responses_output_cap_is_sent_under_its_own_name_not_the_chat_rename() {
    for id in responses_ids() {
        let server = send_responses(id, json!({"max_output_tokens": 7})).await;
        let body = server.requests()[0].json();
        assert_eq!(body["max_output_tokens"], 7, "{id}");
        assert!(body.get("max_tokens").is_none(), "{id}");
    }
}

#[tokio::test]
async fn messages_usage_is_read_with_the_anthropic_mapping() {
    for id in C4_CHAT_RESPONSES_MESSAGES {
        let (_, usage) = send_messages(
            id,
            json!({"input_tokens": 3, "output_tokens": 2, "cache_read_input_tokens": 4}),
        )
        .await;
        assert_eq!(
            (usage.input_uncached, usage.cache_read, usage.output_text),
            (3, 4, 2),
            "{id}"
        );
    }
}

#[test]
fn a_responses_request_with_a_stored_reference_is_unboundable_while_server_tools_are_unbounded() {
    for id in responses_ids() {
        let spec = ProviderSpec::from_toml(spec_text(id)).unwrap();
        assert_eq!(spec.cost_bound.server_tools, ServerTools::Unbounded, "{id}");
        let target = Target::new(id, "http://127.0.0.1:1/v1", "upstream-model");
        let bound = adapter(spec_text(id)).bound(
            &target.view(),
            &frozen(FrozenBody::Responses(responses_request(
                json!({"max_output_tokens": 16, "previous_response_id": "resp_1"}),
            ))),
            &price(),
        );
        assert!(bound.is_err(), "{id}");
    }
}

#[tokio::test]
async fn the_agent_and_diffusion_parameters_the_specs_declare_are_forwarded_as_sent() {
    let (result, server) = send(
        "gradient_ai",
        json!({"k": 3, "retrieval_method": "rewrite", "provide_citations": true, "kb_filters": [{"x": 1}]}),
    )
    .await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert_eq!(
        (
            &body["k"],
            &body["retrieval_method"],
            &body["provide_citations"],
            &body["kb_filters"][0]["x"]
        ),
        (&json!(3), &json!("rewrite"), &json!(true), &json!(1))
    );
    let (result, server) = send("inception", json!({"diffusing": true, "realtime": false})).await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert_eq!(
        (&body["diffusing"], &body["realtime"]),
        (&json!(true), &json!(false))
    );
}

#[tokio::test]
async fn a_declared_parameter_of_the_wrong_type_is_refused_before_anything_is_sent() {
    for (id, extra) in [
        ("gradient_ai", json!({"k": "three"})),
        ("gradient_ai", json!({"provide_citations": "yes"})),
        ("gradient_ai", json!({"kb_filters": {"x": 1}})),
        ("inception", json!({"diffusing": "yes"})),
    ] {
        let (result, server) = send(id, extra.clone()).await;
        let error = result.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{id} {extra}"
        );
        assert!(server.requests().is_empty(), "{id} {extra}");
    }
}

fn user_content(content: Value) -> Value {
    json!({"messages": [{"role": "user", "content": content}]})
}

#[tokio::test]
async fn publicai_flattens_a_text_list_and_refuses_a_part_that_is_not_text() {
    let (result, server) = send(
        "publicai",
        user_content(json!([{"type": "text", "text": "ab"}, {"type": "text", "text": "cd"}])),
    )
    .await;
    result.unwrap();
    assert_eq!(
        server.requests()[0].json()["messages"][0]["content"],
        "abcd"
    );
    let (result, server) = send(
        "publicai",
        user_content(json!([
            {"type": "text", "text": "a"},
            {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}
        ])),
    )
    .await;
    let error = result.unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn cache_control_reaches_the_upstream_only_where_the_spec_preserves_it() {
    let marked = || {
        user_content(json!([
            {"type": "text", "text": "ab", "cache_control": {"type": "ephemeral"}}
        ]))
    };
    let (result, server) = send("streamlake", marked()).await;
    result.unwrap();
    assert_eq!(
        server.requests()[0].json()["messages"][0]["content"][0]["cache_control"]["type"],
        "ephemeral"
    );
    for id in ["poe", "publicai"] {
        let (result, server) = send(id, marked()).await;
        result.unwrap();
        let part = &server.requests()[0].json()["messages"][0]["content"];
        assert!(
            part.is_string() || part[0].get("cache_control").is_none(),
            "{id}"
        );
        assert!(part.to_string().contains("ab"), "{id}");
    }
}

const C5: [&str; 8] = [
    "featherless_ai",
    "hyperbolic",
    "lambda_ai",
    "llamafile",
    "meta_llama",
    "nano-gpt",
    "nebius",
    "wandb",
];

#[test]
fn nano_gpt_and_nanogpt_share_one_spec_with_an_alias() {
    assert!(BUILTIN_SPECS.iter().all(|(id, _)| *id != "nanogpt"));
    assert!(
        ProviderSpec::from_toml(spec_text("nano-gpt"))
            .unwrap()
            .aliases
            .contains("nanogpt")
    );
}

#[tokio::test]
async fn c5_specs_refuse_what_the_vendor_pages_do_not_document_and_forward_what_they_do() {
    let tool = json!({"tools": [{"type": "function", "function": {"name": "f"}}]});
    for (id, extra) in [
        ("featherless_ai", tool.clone()),
        ("featherless_ai", json!({"n": 2})),
        ("hyperbolic", json!({"tool_choice": "none"})),
        ("hyperbolic", json!({"seed": 1})),
        (
            "meta_llama",
            json!({"response_format": {"type": "json_object"}}),
        ),
        ("nebius", json!({"seed": 1})),
    ] {
        let (result, server) = send(id, extra.clone()).await;
        let error = result.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{id} {extra}"
        );
        assert!(server.requests().is_empty(), "{id} {extra}");
    }
    for (id, extra, field) in [
        ("hyperbolic", tool, "tools"),
        ("featherless_ai", json!({"seed": 1}), "seed"),
        ("nebius", json!({"n": 2}), "n"),
        (
            "nebius",
            json!({"reasoning_effort": "low"}),
            "reasoning_effort",
        ),
        // A model the catalog does not describe may reason (ruling 27): the parameter is sent.
        (
            "wandb",
            json!({"reasoning_effort": "low"}),
            "reasoning_effort",
        ),
    ] {
        let (result, server) = send(id, extra.clone()).await;
        result.unwrap();
        assert_eq!(
            server.requests()[0].json()[field],
            extra[field],
            "{id} {field}"
        );
    }
}

#[tokio::test]
async fn v0_accepts_no_output_cap_and_a_hard_budget_refuses_it() {
    for extra in [
        json!({"max_tokens": 7}),
        json!({"max_completion_tokens": 7}),
        json!({"temperature": 0.5}),
    ] {
        let (result, server) = send("v0", extra.clone()).await;
        assert_eq!(
            result.unwrap_err().class,
            UpstreamErrorClass::BadRequest,
            "{extra}"
        );
        assert!(server.requests().is_empty(), "{extra}");
    }
    let (result, server) = send("v0", json!({"stream": false})).await;
    result.unwrap();
    assert!(server.requests()[0].json().get("max_tokens").is_none());
    let target = Target::new("v0", "http://127.0.0.1:1/v1", "upstream-model");
    let bound = adapter(spec_text("v0")).bound(
        &target.view(),
        &frozen(FrozenBody::Chat(request(json!({})))),
        &price(),
    );
    assert!(bound.is_err());
}

async fn send_with(
    id: &str,
    credentials: ResolvedCredentials,
) -> (Result<(), UpstreamError>, RecordingServer) {
    let server = RecordingServer::start().await.unwrap();
    server.queue(completion());
    let base = format!("{}/v1", server.base_url());
    let target = Target::new(id, &base, "upstream-model");
    let view = target.view();
    let span = tracing::Span::none();
    let result = adapter(spec_text(id))
        .chat(call(request(json!({})), &view, &credentials, &span))
        .await
        .map(|_| ());
    (result, server)
}

#[tokio::test]
async fn llamafile_runs_without_a_key_where_every_other_c5_spec_refuses_the_call() {
    let (result, server) = send_with("llamafile", ResolvedCredentials::None).await;
    result.unwrap();
    assert!(server.requests()[0].header("authorization").is_none());
    for id in C5.into_iter().filter(|id| *id != "llamafile") {
        let (result, server) = send_with(id, ResolvedCredentials::None).await;
        assert_eq!(result.unwrap_err().class, UpstreamErrorClass::Auth, "{id}");
        assert!(server.requests().is_empty(), "{id}");
    }
    let (result, server) = send("llamafile", json!({})).await;
    result.unwrap();
    assert_eq!(
        server.requests()[0].header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
}

#[test]
fn only_the_builtin_llamafile_spec_may_reach_a_private_network() {
    let text = spec_text("llamafile");
    let validated = |text: &str| {
        validate(
            ProviderSpec::from_toml(text).unwrap(),
            &KnownIds::default(),
            &["o200k_base"],
            builtin_registry(),
        )
    };
    assert!(validated(text).is_ok());
    for changed in [
        text.replace("trust = \"builtin\"", "trust = \"unverified\""),
        text.replace("id = \"llamafile\"", "id = \"acme_local\""),
    ] {
        let errors = validated(&changed).err().unwrap();
        assert!(errors.contains(&SpecError::PrivateNetworkNotAllowed));
    }
    for id in C5.into_iter().filter(|id| *id != "llamafile") {
        let spec = ProviderSpec::from_toml(spec_text(id)).unwrap();
        assert!(!spec.endpoint.allow_private_network, "{id}");
    }
}

fn completions_reply() -> Reply {
    Reply::json(
        200,
        &json!({
            "id": "c1", "object": "text_completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "text": "ok", "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        }),
    )
}

async fn send_completion(id: &str, extra: Value) -> (Result<(), UpstreamError>, RecordingServer) {
    let server = RecordingServer::start().await.unwrap();
    server.queue(completions_reply());
    let base = format!("{}/v1", server.base_url());
    let target = Target::new(id, &base, "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text(id));
    let creds = adapter
        .credentials_for(
            Some(SpecProtocol::TextCompletion),
            &SecretValue::new(SECRET),
        )
        .unwrap();
    let span = tracing::Span::none();
    let mut body = json!({"model": "client-name", "prompt": "hi"});
    if let (Some(target), Value::Object(extra)) = (body.as_object_mut(), extra) {
        target.extend(extra);
    }
    let request: completions::Request = serde_json::from_value(body).unwrap();
    let result = adapter
        .complete(call(request, &view, &creds, &span))
        .await
        .map(|outcome| assert!(matches!(outcome, Outcome::Complete(..))));
    (result, server)
}

#[tokio::test]
async fn nebius_text_completion_has_its_own_path_and_refuses_best_of() {
    let (result, server) = send_completion("nebius", json!({"max_tokens": 5, "n": 2})).await;
    result.unwrap();
    let sent = server.requests();
    assert_eq!(sent[0].path, "/v1/completions");
    let body = sent[0].json();
    assert_eq!((&body["max_tokens"], &body["n"]), (&json!(5), &json!(2)));
    assert_eq!(body["model"], "upstream-model");
    let (result, server) = send_completion("nebius", json!({"best_of": 2})).await;
    assert_eq!(result.unwrap_err().class, UpstreamErrorClass::BadRequest);
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn nebius_embeddings_have_their_own_path_and_forward_dimensions() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({
            "object": "list", "model": "m",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.5, 0.25]}],
            "usage": {"prompt_tokens": 2, "total_tokens": 2}
        }),
    ));
    let base = format!("{}/v1", server.base_url());
    let target = Target::new("nebius", &base, "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text("nebius"));
    let creds = adapter
        .credentials_for(Some(SpecProtocol::Embeddings), &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let request: embeddings::Request = serde_json::from_value(
        json!({"model": "client-name", "input": "hi", "dimensions": 256, "encoding_format": "float"}),
    )
    .unwrap();
    adapter
        .embed(call(request, &view, &creds, &span))
        .await
        .unwrap();
    let sent = server.requests();
    assert_eq!(sent[0].path, "/v1/embeddings");
    let body = sent[0].json();
    assert_eq!(
        (&body["dimensions"], &body["model"]),
        (&json!(256), &json!("upstream-model"))
    );
}

#[tokio::test]
async fn text_completion_inception_posts_to_the_fim_path_of_the_inception_spec() {
    assert!(
        BUILTIN_SPECS
            .iter()
            .all(|(id, _)| *id != "text-completion-inception")
    );
    let (result, server) =
        send_completion("inception", json!({"suffix": "end", "max_tokens": 9})).await;
    result.unwrap();
    let sent = server.requests();
    assert_eq!(sent[0].path, "/v1/fim/completions");
    let body = sent[0].json();
    assert_eq!(
        (&body["suffix"], &body["max_tokens"]),
        (&json!("end"), &json!(9))
    );
    let (result, server) = send_completion("inception", json!({"n": 2})).await;
    assert_eq!(result.unwrap_err().class, UpstreamErrorClass::BadRequest);
    assert!(server.requests().is_empty());
}

async fn chat_usage_of(
    text: &str,
    usage: Value,
) -> Result<Usage, litellm_ports::provider::UpstreamError> {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({
            "id": "c1", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": usage
        }),
    ));
    let base = format!("{}/v1", server.base_url());
    let target = Target::new("mistral", &base, "upstream-model");
    let view = target.view();
    let adapter = adapter(text);
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    match adapter
        .chat(call(request(json!({})), &view, &creds, &span))
        .await?
    {
        Outcome::Complete(_, usage) => Ok(usage),
        Outcome::Stream(_) => panic!("a complete response was expected"),
    }
}

#[tokio::test]
async fn a_usage_object_its_mapping_cannot_read_settles_as_the_spec_says() {
    let usage = json!({
        "prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5,
        "prompt_cache_hit_tokens": "many"
    });
    let refusing = BASE.replace("mapping = \"openai_chat\"", "mapping = \"deepseek\"");
    let estimating = refusing.replace(
        "mapping = \"deepseek\"",
        "mapping = \"deepseek\"\nunreadable = \"estimated\"",
    );
    let settled = chat_usage_of(&estimating, usage.clone()).await.unwrap();
    assert_eq!(settled.usage_source, UsageSource::Estimated);
    let error = chat_usage_of(&refusing, usage).await.unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::Server);
}

fn public_only_openai_like() -> CompatAdapter {
    let spec = validate(
        ProviderSpec::from_toml(spec_text("openai_like")).unwrap(),
        &KnownIds::default(),
        &["o200k_base"],
        builtin_registry(),
    )
    .unwrap();
    let deps = CompatDeps {
        global_policy: UrlPolicy::public_only(),
        ..deps()
    };
    CompatAdapter::new(deps, std::sync::Arc::new(spec)).unwrap()
}

async fn chat_to(
    adapter: &CompatAdapter,
    deployment_url: &str,
    extra: Value,
) -> Result<(), litellm_ports::provider::UpstreamError> {
    let target = Target::new("openai_like", deployment_url, "upstream-model");
    let view = target.view();
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    adapter
        .chat(call(request(extra), &view, &creds, &span))
        .await
        .map(|_| ())
}

#[tokio::test]
async fn openai_like_is_served_under_custom_openai_too_and_pins_no_base_url() {
    assert!(BUILTIN_SPECS.iter().all(|(id, _)| *id != "custom_openai"));
    let spec = ProviderSpec::from_toml(spec_text("openai_like")).unwrap();
    assert!(spec.aliases.contains("custom_openai"));
    assert!(spec.endpoint.base_url.is_none());
}

#[tokio::test]
async fn openai_like_sends_the_key_only_to_the_url_its_deployment_supplies() {
    let (result, server) = send("openai_like", json!({})).await;
    result.unwrap();
    let sent = server.requests();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].path, "/v1/chat/completions");
    assert_eq!(
        sent[0].header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
}

#[tokio::test]
async fn a_url_the_client_sends_is_never_used_and_its_host_never_sees_the_key() {
    let elsewhere = RecordingServer::start().await.unwrap();
    for field in ["api_base", "base_url", "url", "endpoint"] {
        let (result, server) = send(
            "openai_like",
            json!({ field: format!("{}/v1", elsewhere.base_url()) }),
        )
        .await;
        let error = result.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{field}"
        );
        assert!(server.requests().is_empty(), "{field}");
    }
    assert!(elsewhere.requests().is_empty());
}

#[tokio::test]
async fn a_deployment_url_in_a_private_or_internal_place_or_with_userinfo_is_refused() {
    let adapter = public_only_openai_like();
    let local = RecordingServer::start().await.unwrap();
    for url in [
        format!("{}/v1", local.base_url()),
        "http://10.1.2.3/v1".to_owned(),
        "http://192.168.0.9/v1".to_owned(),
        "http://169.254.169.254/latest".to_owned(),
        "http://[::1]/v1".to_owned(),
        "https://user:secret@example.test/v1".to_owned(),
    ] {
        let error = chat_to(&adapter, &url, json!({})).await.unwrap_err();
        assert!(!error.sent, "{url}");
    }
    assert!(local.requests().is_empty());
}

#[tokio::test]
async fn a_redirect_is_not_followed_so_the_key_stays_with_the_deployment_url() {
    let target = RecordingServer::start().await.unwrap();
    target.queue(completion());
    let redirecting = RecordingServer::start().await.unwrap();
    redirecting.queue(
        Reply::json(302, &json!({}))
            .with_header("location", &format!("{}/v1/stolen", target.base_url())),
    );
    let result = chat_to(
        &adapter(spec_text("openai_like")),
        &format!("{}/v1", redirecting.base_url()),
        json!({}),
    )
    .await;
    assert!(result.is_err());
    let with_key = format!("Bearer {SECRET}");
    let keyed = redirecting
        .requests()
        .into_iter()
        .filter(|sent| sent.header("authorization") == Some(with_key.as_str()))
        .count();
    assert_eq!(keyed, 1);
    assert!(target.requests().is_empty());
}

async fn send_under(
    id: &str,
    extra: Value,
    policy: litellm_domain::router::policy::UnsupportedPolicy,
) -> (
    Result<(), litellm_ports::provider::UpstreamError>,
    RecordingServer,
) {
    send_flagged_under(id, None, extra, policy).await
}

#[tokio::test]
async fn hyperbolic_accepts_tool_choice_auto_only() {
    let (result, server) = send("hyperbolic", json!({"tool_choice": "auto"})).await;
    result.unwrap();
    assert_eq!(server.requests()[0].json()["tool_choice"], "auto");
    for value in [json!("none"), json!("required")] {
        let (result, server) = send("hyperbolic", json!({"tool_choice": value})).await;
        let error = result.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{value}"
        );
        assert!(server.requests().is_empty(), "{value}");
    }
    let (result, server) = send("hyperbolic", json!({})).await;
    result.unwrap();
    assert!(server.requests()[0].json().get("tool_choice").is_none());
}

#[tokio::test]
async fn a_value_outside_the_allowed_set_is_refused_whatever_the_unsupported_policy_is() {
    use litellm_domain::router::policy::UnsupportedPolicy;
    for policy in [UnsupportedPolicy::Reject, UnsupportedPolicy::Drop] {
        let (result, server) =
            send_under("hyperbolic", json!({"tool_choice": "none"}), policy).await;
        assert_eq!(result.unwrap_err().class, UpstreamErrorClass::BadRequest);
        assert!(server.requests().is_empty());
    }
    let (result, server) = send_under(
        "hyperbolic",
        json!({"seed": 7, "tool_choice": "auto"}),
        UnsupportedPolicy::Drop,
    )
    .await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert!(body.get("seed").is_none());
    assert_eq!(body["tool_choice"], "auto");
    let (result, server) =
        send_under("hyperbolic", json!({"seed": 7}), UnsupportedPolicy::Reject).await;
    assert_eq!(result.unwrap_err().class, UpstreamErrorClass::BadRequest);
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn meta_llama_accepts_a_response_format_of_type_json_schema_only() {
    let schema =
        json!({"type": "json_schema", "json_schema": {"name": "r", "schema": {"type": "object"}}});
    let (result, server) = send("meta_llama", json!({"response_format": schema})).await;
    result.unwrap();
    assert_eq!(
        server.requests()[0].json()["response_format"]["type"],
        "json_schema"
    );
    for refused in [json!({"type": "json_object"}), json!({"type": "text"})] {
        let (result, server) = send("meta_llama", json!({"response_format": refused})).await;
        assert_eq!(
            result.unwrap_err().class,
            UpstreamErrorClass::BadRequest,
            "{refused}"
        );
        assert!(server.requests().is_empty(), "{refused}");
    }
    let (result, server) = send("meta_llama", json!({})).await;
    result.unwrap();
    assert!(server.requests()[0].json().get("response_format").is_none());
}

#[tokio::test]
async fn sarvam_takes_one_completion_and_authenticates_with_its_own_header() {
    let (result, server) = send("sarvam", json!({"n": 1})).await;
    result.unwrap();
    let sent = server.requests();
    assert_eq!(sent[0].path, "/v1/chat/completions");
    assert_eq!(sent[0].header("api-subscription-key"), Some(SECRET));
    assert!(sent[0].header("authorization").is_none());
    let (result, server) = send("sarvam", json!({"n": 2})).await;
    assert_eq!(result.unwrap_err().class, UpstreamErrorClass::BadRequest);
    assert!(server.requests().is_empty());
    let (result, server) = send("sarvam", json!({})).await;
    result.unwrap();
    assert!(server.requests()[0].json().get("n").is_none());
}

#[tokio::test]
async fn a_deployment_url_with_userinfo_is_refused_even_where_its_host_is_reachable() {
    let local = RecordingServer::start().await.unwrap();
    local.queue(completion());
    let url = format!(
        "{}/v1",
        local
            .base_url()
            .replacen("http://", "http://user:secret@", 1)
    );
    let error = chat_to(&adapter(spec_text("openai_like")), &url, json!({}))
        .await
        .unwrap_err();
    assert!(!error.sent);
    assert!(local.requests().is_empty());
}

const C6: [&str; 6] = [
    "hostinger_router",
    "lm_studio",
    "novita",
    "nscale",
    "scaleway",
    "xinference",
];

fn validated(id: &str) -> ValidatedSpec {
    validate(
        ProviderSpec::from_toml(spec_text(id)).unwrap(),
        &KnownIds::default(),
        &["o200k_base"],
        builtin_registry(),
    )
    .unwrap()
}

#[test]
fn hostinger_router_model_rules_select_the_endpoints_by_glob_and_the_last_match_wins() {
    let spec = validated("hostinger_router");
    let only = |protocol: Protocol| ProtocolSet::EMPTY.with(protocol);
    assert_eq!(
        spec.endpoints_for("claude-sonnet-5"),
        only(Protocol::Messages)
    );
    assert_eq!(spec.endpoints_for("gpt-5.2"), only(Protocol::Responses));
    assert_eq!(
        spec.endpoints_for("any-other-model"),
        only(Protocol::Chat).with(Protocol::Embeddings)
    );
}

async fn embed_once(id: &str) -> RecordingServer {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({
            "object": "list", "model": "m",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.5, 0.25]}],
            "usage": {"prompt_tokens": 2, "total_tokens": 2}
        }),
    ));
    let base = format!("{}/v1", server.base_url());
    let target = Target::new(id, &base, "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text(id));
    let creds = adapter
        .credentials_for(Some(SpecProtocol::Embeddings), &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let request: embeddings::Request =
        serde_json::from_value(json!({"model": "client-name", "input": "hi"})).unwrap();
    adapter
        .embed(call(request, &view, &creds, &span))
        .await
        .unwrap();
    server
}

#[tokio::test]
async fn novita_sends_its_attribution_header_on_chat_and_embeddings_and_no_other_spec_does() {
    let (result, server) = send("novita", json!({})).await;
    result.unwrap();
    assert_eq!(
        server.requests()[0].header("x-novita-source"),
        Some("litellm")
    );
    let embedded = embed_once("novita").await;
    let sent = embedded.requests();
    assert_eq!(sent[0].path, "/v1/embeddings");
    assert_eq!(sent[0].header("x-novita-source"), Some("litellm"));
    assert_eq!(
        sent[0].header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    let (result, server) = send("nebius", json!({})).await;
    result.unwrap();
    assert!(server.requests()[0].header("x-novita-source").is_none());
}

#[test]
fn only_the_c6_spec_that_documents_an_enforced_cap_is_bounded_under_a_hard_budget() {
    let target = Target::new("novita", "http://127.0.0.1:1/v1", "deepseek/deepseek-v3.2");
    let bound = adapter(spec_text("novita")).bound(
        &target.view(),
        &frozen(FrozenBody::Chat(request(json!({"max_tokens": 16})))),
        &price(),
    );
    assert!(bound.is_ok(), "{bound:?}");
    for id in C6.into_iter().filter(|id| *id != "novita") {
        assert!(chat_bound(id).is_err(), "{id}");
    }
}

#[tokio::test]
async fn lm_studio_and_xinference_run_without_a_key_and_the_other_c6_specs_refuse_the_call() {
    for id in ["lm_studio", "xinference"] {
        let (result, server) = send_with(id, ResolvedCredentials::None).await;
        result.unwrap();
        assert!(
            server.requests()[0].header("authorization").is_none(),
            "{id}"
        );
        let (result, server) = send(id, json!({})).await;
        result.unwrap();
        assert_eq!(
            server.requests()[0].header("authorization"),
            Some(format!("Bearer {SECRET}").as_str()),
            "{id}"
        );
    }
    for id in C6
        .into_iter()
        .filter(|id| !["lm_studio", "xinference"].contains(id))
    {
        let (result, server) = send_with(id, ResolvedCredentials::None).await;
        assert_eq!(result.unwrap_err().class, UpstreamErrorClass::Auth, "{id}");
        assert!(server.requests().is_empty(), "{id}");
    }
}

#[test]
fn a_self_hosted_c6_spec_pins_no_address_and_a_deployment_without_one_is_refused() {
    for id in ["lm_studio", "xinference"] {
        let spec = validated(id);
        assert!(spec.deployment_base_url(None).is_err(), "{id}");
        let own = Url::parse("http://10.0.0.7:1234/v1").unwrap();
        assert_eq!(spec.deployment_base_url(Some(&own)).unwrap(), own, "{id}");
    }
    for id in C6
        .into_iter()
        .filter(|id| !["lm_studio", "xinference"].contains(id))
    {
        assert!(validated(id).deployment_base_url(None).is_ok(), "{id}");
    }
}

#[test]
fn only_the_builtin_local_specs_may_reach_a_private_network() {
    const LOCAL: [&str; 8] = [
        "lm_studio",
        "xinference",
        "oobabooga",
        "docker_model_runner",
        "lemonade",
        "hosted_vllm",
        "infinity",
        "searxng",
    ];
    let check = |text: &str| {
        validate(
            ProviderSpec::from_toml(text).unwrap(),
            &KnownIds::default(),
            &["o200k_base"],
            builtin_registry(),
        )
    };
    for id in LOCAL {
        let text = spec_text(id);
        assert!(check(text).is_ok(), "{id}");
        for changed in [
            text.replace("trust = \"builtin\"", "trust = \"unverified\""),
            text.replace(&format!("id = \"{id}\""), "id = \"acme_local\""),
        ] {
            let errors = check(&changed).err().unwrap();
            assert!(
                errors.contains(&SpecError::PrivateNetworkNotAllowed),
                "{id}"
            );
        }
    }
    for id in C6
        .into_iter()
        .chain(D1)
        .chain(D2)
        .chain(D3)
        .chain(D4)
        .chain(["snowflake", "bedrock_mantle"])
        .chain(F)
        .chain(["bytez"])
        .filter(|id| !LOCAL.contains(id))
    {
        let spec = ProviderSpec::from_toml(spec_text(id)).unwrap();
        assert!(!spec.endpoint.allow_private_network, "{id}");
        let granted =
            spec_text(id).replace("[endpoint]\n", "[endpoint]\nallow_private_network = true\n");
        let errors = check(&granted).err().unwrap();
        assert!(
            errors.contains(&SpecError::PrivateNetworkNotAllowed),
            "{id}"
        );
    }
}

#[tokio::test]
async fn lm_studio_takes_a_json_schema_response_format_and_refuses_json_object() {
    let schema =
        json!({"type": "json_schema", "json_schema": {"name": "r", "schema": {"type": "object"}}});
    let (result, server) = send("lm_studio", json!({"response_format": schema})).await;
    result.unwrap();
    assert_eq!(
        server.requests()[0].json()["response_format"]["type"],
        "json_schema"
    );
    let (result, server) = send(
        "lm_studio",
        json!({"response_format": {"type": "json_object"}}),
    )
    .await;
    assert_eq!(result.unwrap_err().class, UpstreamErrorClass::BadRequest);
    assert!(server.requests().is_empty());
}

#[test]
fn lm_studio_declares_chat_and_embeddings_and_the_decision_service_only() {
    let spec = ProviderSpec::from_toml(spec_text("lm_studio")).unwrap();
    assert_eq!(
        spec.protocols.declared().collect::<Vec<_>>(),
        [SpecProtocol::Chat, SpecProtocol::Embeddings]
    );
    assert_eq!(
        spec.services
            .keys()
            .map(|service| service.name())
            .collect::<Vec<_>>(),
        ["decisions"]
    );
}

#[tokio::test]
async fn nscale_accepts_tool_choice_auto_or_none_and_refuses_the_rest() {
    for accepted in [json!("auto"), json!("none")] {
        let (result, server) = send("nscale", json!({"tool_choice": accepted})).await;
        result.unwrap();
        assert_eq!(server.requests()[0].json()["tool_choice"], accepted);
    }
    for refused in [
        json!("required"),
        json!({"type": "function", "function": {"name": "f"}}),
    ] {
        let (result, server) = send("nscale", json!({"tool_choice": refused})).await;
        assert_eq!(
            result.unwrap_err().class,
            UpstreamErrorClass::BadRequest,
            "{refused}"
        );
        assert!(server.requests().is_empty(), "{refused}");
    }
}

#[tokio::test]
async fn nscale_image_generation_posts_to_its_path_and_bills_the_images_it_returns() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"created": 1, "data": [{"b64_json": "aGk="}, {"b64_json": "aGk="}]}),
    ));
    let base = format!("{}/v1", server.base_url());
    let target = Target::new("nscale", &base, "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text("nscale"));
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let request: images::GenerateRequest = serde_json::from_value(
        json!({"model": "client-name", "prompt": "a cat", "n": 2, "size": "512x512"}),
    )
    .unwrap();
    let Outcome::Complete(response, usage) = adapter
        .generate(call(request, &view, &creds, &span))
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
    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/v1/images/generations");
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    let body = sent.json();
    assert_eq!(
        (&body["model"], &body["n"], &body["prompt"]),
        (&json!("upstream-model"), &json!(2), &json!("a cat"))
    );
}

#[tokio::test]
async fn scaleway_transcription_is_a_multipart_upload_metered_in_seconds() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"text": "hello", "duration": 12.25}),
    ));
    let base = format!("{}/v1", server.base_url());
    let target = Target::new("scaleway", &base, "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text("scaleway"));
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let upload = Upload {
        fields: serde_json::from_value::<audio::TranscriptionRequest>(
            json!({"model": "client-name", "language": "en"}),
        )
        .unwrap(),
        files: vec![UploadPart {
            field: "file".to_owned(),
            filename: Some("a.wav".to_owned()),
            content_type: Some("audio/wav".to_owned()),
            body: futures_util::stream::once(std::future::ready(Ok(Bytes::from_static(
                b"RIFFdata",
            ))))
            .boxed(),
        }],
    };
    let Outcome::Complete(response, usage) = adapter
        .transcribe(call(upload, &view, &creds, &span))
        .await
        .unwrap()
    else {
        panic!("a response, not a stream");
    };
    assert_eq!(response.text, "hello");
    assert_eq!(
        usage
            .service
            .get(&ServiceUnit::AudioInSeconds)
            .map(|quantity| quantity.value()),
        Some(Decimal::new(1225, 2))
    );
    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/v1/audio/transcriptions");
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    let body = sent.text();
    assert!(
        body.contains("name=\"model\"\r\n\r\nupstream-model\r\n"),
        "{body}"
    );
    assert!(body.contains("name=\"language\"\r\n\r\nen\r\n"), "{body}");
    assert!(body.contains("RIFFdata"));
}

#[tokio::test]
async fn scaleway_rerank_posts_the_query_and_documents_and_reads_no_usage_it_did_not_record() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({
            "id": "r1",
            "results": [{"index": 1, "relevance_score": 0.9}],
            "usage": {"total_tokens": 7}
        }),
    ));
    let base = format!("{}/v1", server.base_url());
    let target = Target::new("scaleway", &base, "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text("scaleway"));
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let request: rerank::Request = serde_json::from_value(
        json!({"model": "client-name", "query": "q", "documents": ["a", "b"], "top_n": 1}),
    )
    .unwrap();
    let (response, usage) = adapter
        .rerank(call(request, &view, &creds, &span))
        .await
        .unwrap();
    assert_eq!(response.results.len(), 1);
    assert_eq!(usage.input_uncached, 0);
    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/v1/rerank");
    assert_eq!(
        sent.json(),
        json!({"model": "upstream-model", "query": "q", "documents": ["a", "b"], "top_n": 1})
    );
}

#[tokio::test]
async fn xinference_forwards_what_its_pages_show_and_refuses_the_rest() {
    let (result, server) = send(
        "xinference",
        json!({"reasoning_effort": "low", "stream_options": {"include_usage": true}, "temperature": 0.5}),
    )
    .await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert_eq!(body["reasoning_effort"], "low");
    assert_eq!(body["stream_options"]["include_usage"], true);
    for refused in [
        json!({"tool_choice": "auto"}),
        json!({"seed": 1}),
        json!({"n": 2}),
    ] {
        let (result, server) = send("xinference", refused.clone()).await;
        assert_eq!(
            result.unwrap_err().class,
            UpstreamErrorClass::BadRequest,
            "{refused}"
        );
        assert!(server.requests().is_empty(), "{refused}");
    }
}

const F: [&str; 8] = [
    "aiml",
    "clarifai",
    "cometapi",
    "edenai",
    "nvidia_nim",
    "sail",
    "codestral",
    "databricks",
];

const D3: [&str; 3] = ["openrouter", "vercel_ai_gateway", "cloudflare"];

const D4: [&str; 6] = [
    "dashscope",
    "qwen_ai_platform",
    "qwencloud",
    "minimax",
    "tencent",
    "volcengine",
];

const D2: [&str; 4] = ["baseten", "huggingface", "ragflow", "litellm_proxy"];

const D1: [&str; 15] = [
    "amazon_nova",
    "compactifai",
    "friendliai",
    "heroku",
    "modelscope",
    "nadir",
    "oobabooga",
    "sambanova",
    "deepinfra",
    "moonshot",
    "zai",
    "bigmodel",
    "ovhcloud",
    "lemonade",
    "hosted_vllm",
];

#[tokio::test]
async fn heroku_and_modelscope_flatten_a_list_of_text_parts_and_keep_a_list_with_an_image() {
    let image = json!({"type": "image_url", "image_url": {"url": "https://example.test/a.png"}});
    for id in ["heroku", "modelscope", "sambanova", "moonshot"] {
        let (result, server) = send(
            id,
            user_content(json!([{"type": "text", "text": "ab"}, {"type": "text", "text": "cd"}])),
        )
        .await;
        result.unwrap();
        assert_eq!(
            server.requests()[0].json()["messages"][0]["content"],
            "abcd",
            "{id}"
        );
        let mixed = json!([{"type": "text", "text": "a"}, image.clone()]);
        let (result, server) = send(id, user_content(mixed.clone())).await;
        result.unwrap();
        assert_eq!(
            server.requests()[0].json()["messages"][0]["content"],
            mixed,
            "{id}"
        );
        let (result, server) = send(id, user_content(json!("plain"))).await;
        result.unwrap();
        assert_eq!(
            server.requests()[0].json()["messages"][0]["content"],
            "plain",
            "{id}"
        );
    }
    for id in [
        "amazon_nova",
        "compactifai",
        "friendliai",
        "deepinfra",
        "nadir",
    ] {
        let list = json!([{"type": "text", "text": "ab"}]);
        let (result, server) = send(id, user_content(list.clone())).await;
        result.unwrap();
        assert_eq!(
            server.requests()[0].json()["messages"][0]["content"],
            list,
            "{id}"
        );
    }
}

fn echoed_reply() -> Value {
    json!({
        "messages": [
            {"role": "user", "content": "weather?"},
            {
                "role": "assistant", "content": null, "reasoning_content": "think",
                "thinking_blocks": [{"type": "thinking", "thinking": "t", "signature": "s"}],
                "reasoning_items": [{"id": "r1"}],
                "provider_specific_fields": {"a": 1},
                "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "provider_specific_fields": {"b": 2},
                    "function": {
                        "name": "f", "arguments": "{}", "provider_specific_fields": {"c": 3}
                    }
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}
        ]
    })
}

#[tokio::test]
async fn friendliai_removes_the_fields_a_returned_message_carries_and_keeps_the_rest() {
    let (result, server) = send("friendliai", echoed_reply()).await;
    result.unwrap();
    let body = server.requests()[0].json();
    let assistant = &body["messages"][1];
    for field in [
        "thinking_blocks",
        "reasoning_items",
        "provider_specific_fields",
    ] {
        assert!(assistant.get(field).is_none(), "{field}");
    }
    let call = &assistant["tool_calls"][0];
    assert!(call.get("provider_specific_fields").is_none());
    assert!(call["function"].get("provider_specific_fields").is_none());
    assert_eq!(assistant["reasoning_content"], "think");
    assert_eq!(call["function"]["name"], "f");
    assert_eq!(call["id"], "call_1");
    assert_eq!(body["messages"][2]["content"], "sunny");
    let (result, server) = send("compactifai", echoed_reply()).await;
    result.unwrap();
    assert!(
        server.requests()[0].json()["messages"][1]
            .get("provider_specific_fields")
            .is_some()
    );
}

#[tokio::test]
async fn heroku_forwards_its_own_parameters_and_refuses_the_ones_it_ignores() {
    let (result, server) = send(
        "heroku",
        json!({"top_k": 5, "extended_thinking": {"enabled": true, "budget_tokens": 2048}}),
    )
    .await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert_eq!(body["top_k"], 5);
    assert_eq!(body["extended_thinking"]["budget_tokens"], 2048);
    for refused in [
        json!({"top_k": -1}),
        json!({"frequency_penalty": 0.5}),
        json!({"logprobs": true}),
    ] {
        let (result, server) = send("heroku", refused.clone()).await;
        assert_eq!(
            result.unwrap_err().class,
            UpstreamErrorClass::BadRequest,
            "{refused}"
        );
        assert!(server.requests().is_empty(), "{refused}");
    }
}

#[test]
fn heroku_pins_no_address_and_a_deployment_without_one_is_refused() {
    let spec = validated("heroku");
    assert!(spec.deployment_base_url(None).is_err());
    let own = Url::parse("https://us.inference.example.test").unwrap();
    assert_eq!(spec.deployment_base_url(Some(&own)).unwrap(), own);
}

async fn chat_reply_of(id: &str, upstream: Value, extra: Value) -> (chat::Response, Usage) {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &upstream));
    let base = format!("{}/v1", server.base_url());
    let target = Target::new(id, &base, "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text(id));
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    match adapter
        .chat(call(request(extra), &view, &creds, &span))
        .await
        .unwrap()
    {
        Outcome::Complete(response, usage) => (response, usage),
        Outcome::Stream(_) => panic!("a complete response was expected"),
    }
}

#[tokio::test]
async fn amazon_nova_answers_with_the_upstream_model_and_settles_from_the_token_counts() {
    let upstream = json!({
        "id": "c1", "object": "chat.completion", "created": 1, "model": "nova-2-lite-v1",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5, "cost": 99.5}
    });
    let (response, usage) = chat_reply_of(
        "amazon_nova",
        upstream,
        json!({"reasoning_effort": "low", "max_completion_tokens": 9}),
    )
    .await;
    assert_eq!(response.model, "nova-2-lite-v1");
    assert_eq!(
        (usage.input_uncached, usage.output_text, usage.usage_source),
        (3, 2, UsageSource::Upstream)
    );
}

#[tokio::test]
async fn compactifai_sends_a_response_format_as_it_is_and_keeps_a_lone_tool_call_a_tool_call() {
    let upstream = json!({
        "id": "c1", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0, "message": {
            "role": "assistant", "content": null,
            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": "{\"a\":1}"}}]
        }, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    });
    let (response, _) = chat_reply_of(
        "compactifai",
        upstream,
        json!({"response_format": {"type": "json_object"}}),
    )
    .await;
    let message = &response.choices[0].message;
    assert_eq!(message.tool_calls.as_ref().map(Vec::len), Some(1));
    let (result, server) = send(
        "compactifai",
        json!({"response_format": {"type": "json_object"}}),
    )
    .await;
    result.unwrap();
    assert_eq!(
        server.requests()[0].json()["response_format"]["type"],
        "json_object"
    );
}

async fn send_to_model(
    id: &str,
    model: &str,
    extra: Value,
) -> (Result<(), UpstreamError>, RecordingServer) {
    let server = RecordingServer::start().await.unwrap();
    server.queue(completion());
    let base = format!("{}/v1", server.base_url());
    let target = Target::new(id, &base, model);
    let view = target.view();
    let adapter = adapter(spec_text(id));
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let result = adapter
        .chat(call(request(extra), &view, &creds, &span))
        .await
        .map(|_| ());
    (result, server)
}

fn tool_turn(content: Value) -> Value {
    json!({
        "messages": [
            {"role": "user", "content": "add"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "add", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": content}
        ]
    })
}

#[tokio::test]
async fn deepinfra_sends_the_content_of_a_tool_message_as_a_string() {
    let (result, server) = send(
        "deepinfra",
        tool_turn(json!([{"type": "text", "text": "20"}])),
    )
    .await;
    result.unwrap();
    assert_eq!(server.requests()[0].json()["messages"][2]["content"], "20");
    let two = json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]);
    let (result, server) = send("deepinfra", tool_turn(two.clone())).await;
    result.unwrap();
    let sent = server.requests()[0].json()["messages"][2]["content"].clone();
    let text = sent.as_str().expect("a string");
    assert_eq!(serde_json::from_str::<Value>(text).unwrap(), two);
    let (result, server) = send("deepinfra", tool_turn(json!("done"))).await;
    result.unwrap();
    assert_eq!(
        server.requests()[0].json()["messages"][2]["content"],
        "done"
    );
    let (result, server) = send("heroku", tool_turn(json!([{"type": "text", "text": "20"}]))).await;
    result.unwrap();
    assert_eq!(server.requests()[0].json()["messages"][2]["content"], "20");
}

#[tokio::test]
async fn deepinfra_sends_a_zero_temperature_to_mistral_7b_v01_as_a_small_positive_one() {
    let model = "mistralai/Mistral-7B-Instruct-v0.1";
    let (result, server) = send_to_model("deepinfra", model, json!({"temperature": 0})).await;
    result.unwrap();
    let sent = server.requests()[0].json()["temperature"].as_f64().unwrap();
    assert!(sent > 0.0 && sent < 0.01, "{sent}");
    let (result, server) = send_to_model("deepinfra", model, json!({"temperature": 0.5})).await;
    result.unwrap();
    assert_eq!(
        server.requests()[0].json()["temperature"].as_f64(),
        Some(0.5)
    );
    let (result, server) =
        send_to_model("deepinfra", "meta-llama/other", json!({"temperature": 0})).await;
    result.unwrap();
    assert_eq!(
        server.requests()[0].json()["temperature"].as_f64(),
        Some(0.0)
    );
}

#[tokio::test]
async fn deepinfra_accepts_tool_choice_auto_or_none_and_refuses_the_rest() {
    for accepted in [json!("auto"), json!("none")] {
        let (result, server) = send("deepinfra", json!({"tool_choice": accepted})).await;
        result.unwrap();
        assert_eq!(server.requests()[0].json()["tool_choice"], accepted);
    }
    let (result, server) = send("deepinfra", json!({"tool_choice": "required"})).await;
    assert_eq!(result.unwrap_err().class, UpstreamErrorClass::BadRequest);
    assert!(server.requests().is_empty());
    let (result, server) = send("deepinfra", json!({"functions": [], "n": 2})).await;
    assert_eq!(result.unwrap_err().class, UpstreamErrorClass::BadRequest);
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn sambanova_forwards_what_its_page_documents_and_refuses_the_ignored_penalties() {
    let (result, server) = send(
        "sambanova",
        json!({"top_k": 5, "n": 2, "seed": 3, "logit_bias": {"1": 5}}),
    )
    .await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert_eq!(
        (&body["top_k"], &body["n"], &body["seed"]),
        (&json!(5), &json!(2), &json!(3))
    );
    for refused in [
        json!({"presence_penalty": 0.5}),
        json!({"frequency_penalty": 0.5}),
    ] {
        let (result, server) = send("sambanova", refused.clone()).await;
        assert_eq!(
            result.unwrap_err().class,
            UpstreamErrorClass::BadRequest,
            "{refused}"
        );
        assert!(server.requests().is_empty(), "{refused}");
    }
}

#[tokio::test]
async fn oobabooga_sends_a_bearer_key_when_it_has_one_and_runs_without() {
    let (result, server) = send("oobabooga", json!({"top_k": 20})).await;
    result.unwrap();
    let sent = &server.requests()[0];
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    assert_eq!(sent.json()["top_k"], 20);
    let (result, server) = send_with("oobabooga", ResolvedCredentials::None).await;
    result.unwrap();
    assert!(server.requests()[0].header("authorization").is_none());
    let (result, server) = send("oobabooga", json!({"top_k": -1})).await;
    assert_eq!(result.unwrap_err().class, UpstreamErrorClass::BadRequest);
    assert!(server.requests().is_empty());
}

#[test]
fn oobabooga_pins_no_address_and_a_deployment_without_one_is_refused() {
    let spec = validated("oobabooga");
    assert!(spec.deployment_base_url(None).is_err());
    let own = Url::parse("https://llm.example.test/v1").unwrap();
    assert_eq!(spec.deployment_base_url(Some(&own)).unwrap(), own);
}

#[tokio::test]
async fn nadir_settles_from_the_token_counts_whatever_cost_its_metadata_quotes() {
    let upstream = json!({
        "id": "c1", "object": "chat.completion", "created": 1, "model": "nadir/auto",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        "nadir_metadata": {"cost": {"total_cost_usd": 12.5}}
    });
    let (_, usage) = chat_reply_of("nadir", upstream, json!({})).await;
    assert_eq!(
        (usage.input_uncached, usage.output_text, usage.usage_source),
        (3, 2, UsageSource::Upstream)
    );
    let (result, server) = send(
        "nadir",
        json!({"tools": [{"type": "function", "function": {"name": "f"}}]}),
    )
    .await;
    assert_eq!(result.unwrap_err().class, UpstreamErrorClass::BadRequest);
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn moonshot_caps_the_temperature_at_one_and_raises_a_low_one_for_several_choices() {
    for (extra, expected) in [
        (json!({"temperature": 1.5}), 1.0),
        (json!({"temperature": 0.5}), 0.5),
        (json!({"temperature": 0.1}), 0.1),
        (json!({"temperature": 0.1, "n": 2}), 0.3),
        (json!({"temperature": 0.0, "n": 3}), 0.3),
        (json!({"temperature": 0.6, "n": 2}), 0.6),
        (json!({"temperature": 1.8, "n": 2}), 1.0),
    ] {
        let (result, server) = send_flagged("moonshot", Some(PLAIN), extra.clone()).await;
        result.unwrap();
        assert_eq!(
            server.requests()[0].json()["temperature"].as_f64(),
            Some(expected),
            "{extra}"
        );
    }
}

#[tokio::test]
async fn moonshot_sends_a_required_tool_choice_as_a_user_message_except_for_kimi_k3_1_pro() {
    let tools = json!([{"type": "function", "function": {"name": "f"}}]);
    let (result, server) = send_to_model(
        "moonshot",
        "kimi-k2",
        json!({"tools": tools, "tool_choice": "required"}),
    )
    .await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert!(body.get("tool_choice").is_none());
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[1]["role"], "user");
    assert_eq!(
        messages[1]["content"],
        "Please select a tool to handle the current issue."
    );
    assert!(body.get("tools").is_some());
    let (result, server) = send_to_model(
        "moonshot",
        "kimi-k3.1-pro",
        json!({"tools": tools, "tool_choice": "required"}),
    )
    .await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert_eq!(body["tool_choice"], "required");
    assert_eq!(body["messages"].as_array().unwrap().len(), 1);
    let (result, server) = send_to_model(
        "moonshot",
        "kimi-k2",
        json!({"tools": tools, "tool_choice": "auto"}),
    )
    .await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert_eq!(body["tool_choice"], "auto");
    assert_eq!(body["messages"].as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn moonshot_takes_the_three_documented_reasoning_efforts_and_refuses_others() {
    for accepted in ["low", "high", "max"] {
        let (result, server) = send("moonshot", json!({"reasoning_effort": accepted})).await;
        result.unwrap();
        assert_eq!(server.requests()[0].json()["reasoning_effort"], accepted);
    }
    let (result, server) = send("moonshot", json!({"reasoning_effort": "medium"})).await;
    assert_eq!(result.unwrap_err().class, UpstreamErrorClass::BadRequest);
    assert!(server.requests().is_empty());
}

fn schema_format() -> Value {
    json!({
        "type": "json_schema",
        "json_schema": {"name": "r", "schema": {"type": "object", "properties": {"a": {"type": "integer"}}}}
    })
}

#[tokio::test]
async fn zai_sends_a_json_schema_as_json_object_with_the_schema_in_a_closing_user_message() {
    let (result, server) = send("zai", json!({"response_format": schema_format()})).await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert_eq!(body["response_format"], json!({"type": "json_object"}));
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[1]["role"], "user");
    let prompt = messages[1]["content"].as_str().unwrap();
    assert!(prompt.starts_with("Use this JSON schema:"), "{prompt}");
    let schema: Value = serde_json::from_str(
        prompt
            .split("```json")
            .nth(1)
            .unwrap()
            .split("```")
            .next()
            .unwrap()
            .trim(),
    )
    .unwrap();
    assert_eq!(
        schema,
        json!({"type": "object", "properties": {"a": {"type": "integer"}}})
    );
    let (result, server) = send("zai", json!({"response_format": {"type": "json_object"}})).await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert_eq!(body["response_format"]["type"], "json_object");
    assert_eq!(body["messages"].as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn bigmodel_takes_json_object_and_refuses_a_json_schema_it_does_not_list() {
    let (result, server) = send(
        "bigmodel",
        json!({"response_format": {"type": "json_object"}}),
    )
    .await;
    result.unwrap();
    assert_eq!(
        server.requests()[0].json()["response_format"]["type"],
        "json_object"
    );
    let (result, server) = send("bigmodel", json!({"response_format": schema_format()})).await;
    assert_eq!(result.unwrap_err().class, UpstreamErrorClass::BadRequest);
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn zai_and_bigmodel_keep_cache_control_take_auto_only_and_forward_thinking() {
    let marked = || {
        user_content(
            json!([{"type": "text", "text": "ab", "cache_control": {"type": "ephemeral"}}]),
        )
    };
    for id in ["zai", "bigmodel"] {
        let (result, server) = send(id, marked()).await;
        result.unwrap();
        assert_eq!(
            server.requests()[0].json()["messages"][0]["content"][0]["cache_control"]["type"],
            "ephemeral",
            "{id}"
        );
        let (result, server) = send_flagged(
            id,
            Some(PLAIN),
            json!({"tool_choice": "auto", "thinking": {"type": "disabled"}, "reasoning_effort": "low"}),
        )
        .await;
        result.unwrap();
        let body = server.requests()[0].json();
        assert_eq!(body["thinking"]["type"], "disabled", "{id}");
        assert_eq!(body["tool_choice"], "auto", "{id}");
        for refused in [
            json!({"tool_choice": "required"}),
            json!({"reasoning_effort": "extreme"}),
            json!({"thinking": "off"}),
        ] {
            let (result, server) = send(id, refused.clone()).await;
            assert_eq!(
                result.unwrap_err().class,
                UpstreamErrorClass::BadRequest,
                "{id} {refused}"
            );
            assert!(server.requests().is_empty(), "{id} {refused}");
        }
    }
    let (result, server) = send("nebius", marked()).await;
    result.unwrap();
    let sent = server.requests()[0].json()["messages"][0]["content"].to_string();
    assert!(!sent.contains("cache_control"), "{sent}");
}

async fn failing_with(id: &str, body: Value) -> UpstreamErrorClass {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(400, &body));
    let base = format!("{}/v1", server.base_url());
    let target = Target::new(id, &base, "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text(id));
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let Err(error) = adapter
        .chat(call(request(json!({})), &view, &creds, &span))
        .await
    else {
        panic!("a failure was expected");
    };
    error.class
}

#[tokio::test]
async fn bigmodel_classifies_its_business_codes_and_zai_does_not() {
    for (code, expected) in [
        (json!("1261"), UpstreamErrorClass::ContextWindow),
        (json!(1261), UpstreamErrorClass::ContextWindow),
        (json!("1301"), UpstreamErrorClass::ContentPolicy),
        (json!("1002"), UpstreamErrorClass::BadRequest),
    ] {
        let body = json!({"error": {"code": code, "message": "x"}});
        assert_eq!(
            failing_with("bigmodel", body.clone()).await,
            expected,
            "{code}"
        );
        assert_eq!(
            failing_with("zai", body).await,
            UpstreamErrorClass::BadRequest,
            "{code}"
        );
    }
}

async fn ovhcloud_stream(frames: &[&str]) -> Vec<chat::Chunk> {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::sse(frames));
    let base = format!("{}/v1", server.base_url());
    let target = Target::new("ovhcloud", &base, "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text("ovhcloud"));
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let Outcome::Stream(stream) = adapter
        .chat(call(request(json!({"stream": true})), &view, &creds, &span))
        .await
        .unwrap()
    else {
        panic!("a stream was expected");
    };
    futures_util::StreamExt::collect::<Vec<_>>(stream)
        .await
        .into_iter()
        .filter_map(|item| match item.unwrap() {
            litellm_ports::provider::StreamItem::Event(chunk) => Some(chunk),
            litellm_ports::provider::StreamItem::Usage(_) => None,
        })
        .collect()
}

fn delta_frame(delta: Value) -> String {
    json!({
        "id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
    })
    .to_string()
}

#[tokio::test]
async fn ovhcloud_reads_a_streamed_reasoning_field_as_reasoning_content() {
    let chunks = ovhcloud_stream(&[
        &delta_frame(json!({"role": "assistant", "reasoning": "think"})),
        &delta_frame(json!({"reasoning": "new", "reasoning_content": "kept"})),
        &delta_frame(json!({"content": "answer"})),
        "[DONE]",
    ])
    .await;
    let reasoning: Vec<Option<&str>> = chunks
        .iter()
        .map(|chunk| chunk.choices[0].delta.reasoning_content.as_deref())
        .collect();
    assert_eq!(reasoning, [Some("think"), Some("kept"), None]);
}

#[tokio::test]
async fn ovhcloud_reads_the_reasoning_field_of_a_complete_response_too() {
    let upstream = json!({
        "id": "c1", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok", "reasoning": "why"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    });
    let (response, _) = chat_reply_of("ovhcloud", upstream.clone(), json!({})).await;
    assert_eq!(
        response.choices[0].message.reasoning_content.as_deref(),
        Some("why")
    );
    let (response, _) = chat_reply_of("compactifai", upstream, json!({})).await;
    assert!(response.choices[0].message.reasoning_content.is_none());
}

#[tokio::test]
async fn a_negative_top_level_usage_count_is_no_count_and_settles_as_the_spec_says() {
    let unknown = json!({"prompt_tokens": -1, "completion_tokens": -1, "total_tokens": -1});
    let settled = chat_usage_of(spec_text("xinference"), unknown.clone())
        .await
        .unwrap();
    assert_eq!(settled.usage_source, UsageSource::Estimated);
    let refusing = spec_text("xinference").replace("unreadable = \"estimated\"\n", "");
    assert_eq!(
        chat_usage_of(&refusing, unknown).await.unwrap_err().class,
        UpstreamErrorClass::Server
    );
    let one_unknown = json!({"prompt_tokens": 3, "completion_tokens": -1, "total_tokens": 5});
    let settled = chat_usage_of(spec_text("xinference"), one_unknown)
        .await
        .unwrap();
    assert_eq!(settled.usage_source, UsageSource::Estimated);
    let readable = json!({"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5});
    let settled = chat_usage_of(spec_text("xinference"), readable)
        .await
        .unwrap();
    assert_eq!(settled.usage_source, UsageSource::Upstream);
}

#[tokio::test]
async fn a_negative_count_below_the_top_level_still_fails_the_response() {
    let nested = json!({
        "prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5,
        "prompt_tokens_details": {"cached_tokens": -1}
    });
    let error = chat_usage_of(spec_text("xinference"), nested)
        .await
        .unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::Server);
    let fractional = json!({"prompt_tokens": 1.5, "completion_tokens": 2, "total_tokens": 5});
    let error = chat_usage_of(spec_text("xinference"), fractional)
        .await
        .unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::Server);
}

fn only(flag: &str) -> ModelFlags {
    ModelFlags {
        reasoning: flag == "reasoning",
        thinking_always_on: flag == "thinking_always_on",
        adaptive_thinking: flag == "adaptive_thinking",
        function_calling: flag == "function_calling",
        response_schema: flag == "response_schema",
        unsupported: NOTHING_UNSUPPORTED,
    }
}

/// A catalog entry that states the model lacks `flag` (`supports_<flag>: false`).
fn lacking(flag: &str) -> ModelFlags {
    ModelFlags {
        unsupported: UnsupportedFlags {
            reasoning: flag == "reasoning",
            thinking_always_on: flag == "thinking_always_on",
            adaptive_thinking: flag == "adaptive_thinking",
            function_calling: flag == "function_calling",
            response_schema: flag == "response_schema",
        },
        ..PLAIN
    }
}

fn tools_request() -> Value {
    json!({"tools": [{"type": "function", "function": {"name": "f"}}], "tool_choice": "auto"})
}

async fn send_flagged_under(
    id: &str,
    flags: Option<ModelFlags>,
    extra: Value,
    policy: litellm_domain::router::policy::UnsupportedPolicy,
) -> (Result<(), UpstreamError>, RecordingServer) {
    let server = RecordingServer::start().await.unwrap();
    server.queue(completion());
    let base = format!("{}/v1", server.base_url());
    let params = litellm_domain::router::policy::DeploymentParams {
        unsupported_params: policy,
        ..Default::default()
    };
    let mut target = Target::owned(id, &base, "upstream-model", None, params);
    target.flags = flags;
    let view = target.view();
    let adapter = adapter(spec_text(id));
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let result = adapter
        .chat(call(request(extra), &view, &creds, &span))
        .await
        .map(|_| ());
    (result, server)
}

#[tokio::test]
async fn sambanova_sends_tools_unless_the_catalog_states_the_model_cannot_call_functions() {
    for flags in [Some(only("function_calling")), Some(PLAIN), None] {
        let (result, server) = send_flagged("sambanova", flags, tools_request()).await;
        result.unwrap();
        let body = server.requests()[0].json();
        assert_eq!(body["tool_choice"], "auto", "{flags:?}");
        assert!(body.get("tools").is_some(), "{flags:?}");
    }
    let (result, server) = send_flagged(
        "sambanova",
        Some(lacking("function_calling")),
        tools_request(),
    )
    .await;
    let error = result.unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert!(server.requests().is_empty());
    let (result, server) =
        send_flagged("sambanova", Some(lacking("reasoning")), tools_request()).await;
    result.unwrap();
    assert!(server.requests()[0].json().get("tools").is_some());
}

#[tokio::test]
async fn a_parameter_the_catalog_states_unsupported_follows_the_deployment_drop_policy() {
    use litellm_domain::router::policy::UnsupportedPolicy;
    let (result, server) = send_flagged_under(
        "sambanova",
        Some(lacking("function_calling")),
        tools_request(),
        UnsupportedPolicy::Drop,
    )
    .await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert!(body.get("tools").is_none());
    assert!(body.get("tool_choice").is_none());
    let (result, server) = send_flagged_under(
        "sambanova",
        Some(lacking("function_calling")),
        tools_request(),
        UnsupportedPolicy::Reject,
    )
    .await;
    assert_eq!(result.unwrap_err().class, UpstreamErrorClass::BadRequest);
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn wandb_sends_reasoning_effort_unless_the_catalog_states_the_model_does_not_reason() {
    let effort = json!({"reasoning_effort": "low"});
    for flags in [Some(only("reasoning")), Some(PLAIN), None] {
        let (result, server) = send_flagged("wandb", flags, effort.clone()).await;
        result.unwrap();
        assert_eq!(
            server.requests()[0].json()["reasoning_effort"],
            "low",
            "{flags:?}"
        );
    }
    let (result, server) = send_flagged("wandb", Some(lacking("reasoning")), effort).await;
    let error = result.unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert!(server.requests().is_empty());
}

fn tool_turn_with_psf(psf: Value) -> Value {
    json!({
        "temperature": 0.5,
        "messages": [
            {"role": "user", "content": "add"},
            {"role": "assistant", "content": null, "provider_specific_fields": psf, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "add", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "3"}
        ]
    })
}

#[tokio::test]
async fn moonshot_drops_temperature_and_fills_reasoning_content_for_a_reasoning_model_only() {
    for flags in [Some(only("reasoning")), None] {
        let (result, server) =
            send_flagged("moonshot", flags, tool_turn_with_psf(json!({"other": 1}))).await;
        result.unwrap();
        let body = server.requests()[0].json();
        assert!(body.get("temperature").is_none(), "{flags:?}");
        assert_eq!(body["messages"][1]["reasoning_content"], " ", "{flags:?}");
    }
    let (result, server) = send_flagged(
        "moonshot",
        Some(only("reasoning")),
        tool_turn_with_psf(json!({"reasoning_content": "kept", "other": 1})),
    )
    .await;
    result.unwrap();
    let assistant = &server.requests()[0].json()["messages"][1];
    assert_eq!(assistant["reasoning_content"], "kept");
    assert_eq!(assistant["provider_specific_fields"], json!({"other": 1}));
    let (result, server) = send_flagged(
        "moonshot",
        Some(PLAIN),
        tool_turn_with_psf(json!({"other": 1})),
    )
    .await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert_eq!(body["temperature"].as_f64(), Some(0.5));
    assert!(body["messages"][1].get("reasoning_content").is_none());
}

#[tokio::test]
async fn bigmodel_rewrites_disabled_thinking_only_for_a_thinking_always_on_model() {
    let disabled = json!({"thinking": {"type": "disabled"}});
    let (result, server) = send_flagged(
        "bigmodel",
        Some(only("thinking_always_on")),
        disabled.clone(),
    )
    .await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert_eq!(body["thinking"], json!({"type": "enabled"}));
    assert_eq!(body["reasoning_effort"], "low");
    let kept = json!({"thinking": {"type": "disabled"}, "reasoning_effort": "high"});
    let (result, server) = send_flagged("bigmodel", Some(only("thinking_always_on")), kept).await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert_eq!(body["thinking"], json!({"type": "enabled"}));
    assert_eq!(body["reasoning_effort"], "high");
    for flags in [Some(PLAIN), None] {
        let (result, server) = send_flagged("bigmodel", flags, disabled.clone()).await;
        result.unwrap();
        let body = server.requests()[0].json();
        assert_eq!(body["thinking"]["type"], "disabled", "{flags:?}");
        assert!(body.get("reasoning_effort").is_none(), "{flags:?}");
    }
    let enabled = json!({"thinking": {"type": "enabled"}});
    let (result, server) =
        send_flagged("bigmodel", Some(only("thinking_always_on")), enabled).await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert_eq!(body["thinking"], json!({"type": "enabled"}));
    assert!(body.get("reasoning_effort").is_none());
}

#[tokio::test]
async fn zai_rewrites_a_json_schema_only_for_a_model_without_schema_support() {
    let (result, server) = send_flagged(
        "zai",
        Some(only("response_schema")),
        json!({"response_format": schema_format()}),
    )
    .await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert_eq!(body["response_format"]["type"], "json_schema");
    assert_eq!(body["messages"].as_array().unwrap().len(), 1);
    for flags in [Some(PLAIN), None] {
        let (result, server) =
            send_flagged("zai", flags, json!({"response_format": schema_format()})).await;
        result.unwrap();
        let body = server.requests()[0].json();
        assert_eq!(body["response_format"]["type"], "json_object", "{flags:?}");
        assert_eq!(body["messages"].as_array().unwrap().len(), 2, "{flags:?}");
    }
}

#[test]
fn a_spec_whose_hook_reads_the_catalog_flags_must_declare_what_an_unlisted_model_is() {
    let check = |text: &str| {
        validate(
            ProviderSpec::from_toml(text).unwrap(),
            &KnownIds::default(),
            &["o200k_base"],
            builtin_registry(),
        )
    };
    let without_profile = |id: &str, profile: &str| spec_text(id).replace(profile, "");
    for (id, profile) in [
        (
            "moonshot",
            "[capabilities.unknown_model]\nreasoning = true\nfunction_calling = true\n",
        ),
        (
            "zai",
            "[capabilities.unknown_model]\nreasoning = true\nfunction_calling = true\n",
        ),
    ] {
        let errors = check(&without_profile(id, profile)).err().unwrap();
        assert!(
            errors.contains(&SpecError::UnknownModelProfileMissing),
            "{id}"
        );
        assert!(check(spec_text(id)).is_ok(), "{id}");
    }
    for id in ["sambanova", "wandb", "nebius"] {
        assert!(
            !spec_text(id).contains("[capabilities.unknown_model]"),
            "{id}"
        );
        assert!(check(spec_text(id)).is_ok(), "{id}");
    }
}

#[test]
fn a_required_capability_names_an_offered_parameter_and_a_known_capability() {
    let check = |text: &str| {
        validate(
            ProviderSpec::from_toml(text).unwrap(),
            &KnownIds::default(),
            &["o200k_base"],
            builtin_registry(),
        )
        .err()
        .unwrap()
    };
    let declared = "tools = \"function_calling\"\n";
    let base = spec_text("sambanova");
    assert!(base.contains("[params.chat.requires_capability]\ntools = \"function_calling\"\n"));
    let not_offered = check(&base.replace(declared, "logprobs = \"function_calling\"\n"));
    assert!(
        not_offered.contains(&SpecError::RequiredCapabilityNotOffered {
            protocol: SpecProtocol::Chat,
            name: "logprobs".to_owned()
        })
    );
    let cap = check(&base.replace(declared, "max_tokens = \"reasoning\"\n"));
    assert!(cap.contains(&SpecError::CapRemoved {
        protocol: SpecProtocol::Chat,
        name: "max_tokens".to_owned()
    }));
    let extra = base.replace(declared, "top_k = \"reasoning\"\n");
    assert!(
        validate(
            ProviderSpec::from_toml(&extra).unwrap(),
            &KnownIds::default(),
            &["o200k_base"],
            builtin_registry(),
        )
        .is_ok()
    );
    assert!(ProviderSpec::from_toml(&base.replace(declared, "tools = \"vision\"\n")).is_err());
}

#[test]
fn the_catalog_flags_tell_a_flag_stated_false_from_one_left_out() {
    let document = json!({
        "m-on": {
            "litellm_provider": "x", "mode": "chat",
            "input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6,
            "supports_reasoning": true, "thinking_always_on": true, "supports_function_calling": false
        },
        "m-bare": {
            "litellm_provider": "x", "mode": "chat",
            "input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6
        }
    });
    let document = parse_document(document.to_string().as_bytes()).unwrap();
    let flags = |model: &str| ModelFlags::of_catalog(&document.entry(model).unwrap().capabilities);
    assert_eq!(
        flags("m-on"),
        ModelFlags {
            reasoning: true,
            thinking_always_on: true,
            adaptive_thinking: false,
            function_calling: false,
            response_schema: false,
            unsupported: UnsupportedFlags {
                function_calling: true,
                ..NOTHING_UNSUPPORTED
            },
        }
    );
    assert_eq!(flags("m-bare"), PLAIN);
}

#[tokio::test]
async fn docker_model_runner_sends_no_credential_flattens_text_and_keeps_an_image() {
    let (result, server) = send_with("docker_model_runner", ResolvedCredentials::None).await;
    result.unwrap();
    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/v1/engines/v1/chat/completions");
    assert!(sent.header("authorization").is_none());
    let (result, server) = send(
        "docker_model_runner",
        user_content(json!([{"type": "text", "text": "ab"}, {"type": "text", "text": "cd"}])),
    )
    .await;
    result.unwrap();
    let sent = &server.requests()[0];
    assert!(sent.header("authorization").is_none());
    assert_eq!(sent.json()["messages"][0]["content"], "abcd");
    let mixed = json!([
        {"type": "text", "text": "a"},
        {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}
    ]);
    let (result, server) = send("docker_model_runner", user_content(mixed.clone())).await;
    result.unwrap();
    assert_eq!(server.requests()[0].json()["messages"][0]["content"], mixed);
    let (result, server) = send("docker_model_runner", json!({"max_completion_tokens": 7})).await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert_eq!(body["max_tokens"], 7);
    assert!(body.get("max_completion_tokens").is_none());
}

#[tokio::test]
async fn lemonade_forwards_its_own_parameters_and_sends_one_cap_name() {
    let (result, server) = send(
        "lemonade",
        json!({"top_k": 20, "repeat_penalty": 1.1, "enable_thinking": false, "max_completion_tokens": 9}),
    )
    .await;
    result.unwrap();
    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/v1/v1/chat/completions");
    let body = sent.json();
    assert_eq!(
        (
            &body["top_k"],
            &body["enable_thinking"],
            &body["max_tokens"]
        ),
        (&json!(20), &json!(false), &json!(9))
    );
    assert!(body.get("max_completion_tokens").is_none());
    let (result, server) = send("lemonade", json!({"echo": true})).await;
    assert_eq!(result.unwrap_err().class, UpstreamErrorClass::BadRequest);
    assert!(server.requests().is_empty());
}

fn tool_use_turn() -> Value {
    json!({
        "messages": [
            {"role": "user", "content": "add"},
            {
                "role": "assistant",
                "thinking_blocks": [{"type": "thinking", "thinking": "t", "signature": "s"}],
                "content": [
                    {"type": "text", "text": "first"},
                    {"type": "text", "text": "second"},
                    {"type": "tool_use", "id": "call_1", "name": "add", "input": {"a": 1}},
                    {"type": "tool_use", "id": "call_2", "name": "add", "input": "{\"a\":2}"}
                ],
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "add", "arguments": "{}"}}
                ]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "3"}
        ]
    })
}

#[tokio::test]
async fn hosted_vllm_folds_an_assistant_content_list_and_drops_thinking_blocks() {
    let (result, server) = send("hosted_vllm", tool_use_turn()).await;
    result.unwrap();
    let assistant = &server.requests()[0].json()["messages"][1];
    assert!(assistant.get("thinking_blocks").is_none());
    assert_eq!(assistant["content"], "first\nsecond");
    let calls = assistant["tool_calls"].as_array().unwrap();
    let ids: Vec<&str> = calls
        .iter()
        .map(|call| call["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["call_1", "call_2"]);
    assert_eq!(calls[1]["function"]["arguments"], "{\"a\":2}");
    assert_eq!(calls[0]["function"]["arguments"], "{}");
}

#[tokio::test]
async fn hosted_vllm_turns_a_custom_tool_into_a_function_tool_and_drops_strict() {
    let tools = json!([
        {"type": "custom", "custom": {"name": "grep", "description": "search"}},
        {"type": "custom", "name": "shell", "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}}},
        {"type": "function", "strict": true, "function": {"name": "f", "strict": true, "parameters": {"type": "object"}}}
    ]);
    let (result, server) = send("hosted_vllm", json!({"tools": tools})).await;
    result.unwrap();
    let sent = server.requests()[0].json()["tools"].clone();
    assert_eq!(sent[0]["type"], "function");
    assert_eq!(sent[0]["function"]["name"], "grep");
    assert_eq!(sent[0]["function"]["description"], "search");
    assert_eq!(
        sent[0]["function"]["parameters"]["properties"]["input"]["type"],
        "string"
    );
    assert_eq!(sent[1]["function"]["name"], "shell");
    assert!(
        sent[1]["function"]["parameters"]["properties"]
            .get("cmd")
            .is_some()
    );
    assert_eq!(sent[2]["function"]["name"], "f");
    assert!(sent[2].get("strict").is_none());
    assert!(sent[2]["function"].get("strict").is_none());
}

#[tokio::test]
async fn hosted_vllm_sends_a_video_file_given_as_data_as_video_url_and_refuses_a_file_id() {
    let video = json!([
        {"type": "text", "text": "what is this"},
        {"type": "file", "file": {"file_data": "data:video/mp4;base64,AAAA"}}
    ]);
    let (result, server) = send("hosted_vllm", user_content(video)).await;
    result.unwrap();
    let content = &server.requests()[0].json()["messages"][0]["content"];
    assert_eq!(content[1]["type"], "video_url");
    assert_eq!(content[1]["video_url"], "data:video/mp4;base64,AAAA");
    let document =
        json!([{"type": "file", "file": {"file_data": "data:application/pdf;base64,AAAA"}}]);
    let (result, server) = send("hosted_vllm", user_content(document.clone())).await;
    result.unwrap();
    assert_eq!(
        server.requests()[0].json()["messages"][0]["content"][0]["type"],
        "file"
    );
    let by_id = json!([{"type": "file", "file": {"file_id": "https://example.test/clip.mp4"}}]);
    let (result, server) = send("hosted_vllm", user_content(by_id)).await;
    assert_eq!(result.unwrap_err().class, UpstreamErrorClass::BadRequest);
    assert!(server.requests().is_empty());
}

#[test]
fn vllm_is_an_alias_of_hosted_vllm_not_a_second_spec() {
    assert!(BUILTIN_SPECS.iter().all(|(id, _)| *id != "vllm"));
    assert!(
        ProviderSpec::from_toml(spec_text("hosted_vllm"))
            .unwrap()
            .aliases
            .contains("vllm")
    );
}

#[test]
fn baseten_and_huggingface_default_to_their_shared_base_and_take_an_administrator_base() {
    for id in ["baseten", "huggingface"] {
        let spec = validated(id);
        let shared = Url::parse(&declared_base(id)).unwrap();
        assert_eq!(spec.deployment_base_url(None).unwrap(), shared, "{id}");
        let own = Url::parse("https://model-abc.api.example.test/sync/v1").unwrap();
        assert_eq!(spec.deployment_base_url(Some(&own)).unwrap(), own, "{id}");
    }
}

#[test]
fn litellm_proxy_and_ragflow_have_no_base_until_the_deployment_gives_one() {
    for id in ["litellm_proxy", "ragflow"] {
        let spec = validated(id);
        assert!(spec.deployment_base_url(None).is_err(), "{id}");
        let own = Url::parse("https://proxy.example.test/v1").unwrap();
        assert_eq!(spec.deployment_base_url(Some(&own)).unwrap(), own, "{id}");
    }
}

#[tokio::test]
async fn a_client_naming_its_own_base_or_key_is_refused_before_anything_is_sent() {
    for field in ["api_base", "base_url", "api_key", "extra_headers"] {
        let (result, server) = send(
            "litellm_proxy",
            json!({ field: "https://client.example.test" }),
        )
        .await;
        let error = result.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{field}"
        );
        assert!(server.requests().is_empty(), "{field}");
    }
}

#[tokio::test]
async fn litellm_proxy_posts_chat_and_completions_under_the_deployment_base() {
    let (result, server) = send("litellm_proxy", json!({"max_completion_tokens": 4})).await;
    result.unwrap();
    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/v1/chat/completions");
    assert_eq!(sent.json()["max_tokens"], 4);
    let (result, server) = send_completion("litellm_proxy", json!({})).await;
    result.unwrap();
    assert_eq!(server.requests()[0].path, "/v1/completions");
}

#[tokio::test]
async fn ragflow_posts_under_the_chat_id_base_with_a_bearer_key_and_takes_only_stream() {
    let (result, server) = send("ragflow", json!({"stream": false})).await;
    result.unwrap();
    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/v1/chat/completions");
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    for refused in ["max_tokens", "temperature", "top_p"] {
        let (result, server) = send("ragflow", json!({ refused: 1 })).await;
        assert_eq!(
            result.unwrap_err().class,
            UpstreamErrorClass::BadRequest,
            "{refused}"
        );
        assert!(server.requests().is_empty(), "{refused}");
    }
}

#[tokio::test]
async fn ragflow_does_not_take_an_http_200_business_error_for_a_chat_reply() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"code": 102, "message": "The last content of this conversation is not from user."}),
    ));
    let base = format!("{}/v1", server.base_url());
    let target = Target::new("ragflow", &base, "model");
    let view = target.view();
    let adapter = adapter(spec_text("ragflow"));
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let result = adapter
        .chat(call(request(json!({})), &view, &creds, &span))
        .await;
    assert!(result.is_err());
}

#[test]
fn cloudflare_has_no_base_until_the_deployment_gives_its_account_url() {
    let spec = validated("cloudflare");
    assert!(spec.deployment_base_url(None).is_err());
    let own = Url::parse("https://api.cloudflare.com/client/v4/accounts/abc/ai/v1").unwrap();
    assert_eq!(spec.deployment_base_url(Some(&own)).unwrap(), own);
    for id in ["openrouter", "vercel_ai_gateway"] {
        let shared = Url::parse(&declared_base(id)).unwrap();
        assert_eq!(
            validated(id).deployment_base_url(None).unwrap(),
            shared,
            "{id}"
        );
    }
}

#[tokio::test]
async fn openrouter_forwards_a_provider_routing_object_and_refuses_a_fallback_model_list() {
    let routing = json!({"order": ["anthropic"], "allow_fallbacks": false});
    let (result, server) = send("openrouter", json!({"provider": routing.clone()})).await;
    result.unwrap();
    assert_eq!(server.requests()[0].json()["provider"], routing);
    for (field, value) in [
        ("provider", json!("anthropic")),
        ("models", json!(["a/b", "c/d"])),
        ("route", json!("fallback")),
    ] {
        let (result, server) = send("openrouter", json!({ field: value })).await;
        assert_eq!(
            result.unwrap_err().class,
            UpstreamErrorClass::BadRequest,
            "{field}"
        );
        assert!(server.requests().is_empty(), "{field}");
    }
}

#[tokio::test]
async fn openrouter_settles_on_the_token_counts_never_on_the_quoted_cost() {
    let quoted = json!({
        "prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5,
        "cost": 123.5, "is_byok": false,
        "cost_details": {"upstream_inference_prompt_cost": 99.0, "upstream_inference_completions_cost": 99.0}
    });
    let usage = chat_usage_of(spec_text("openrouter"), quoted)
        .await
        .unwrap();
    assert_eq!(
        (usage.input_uncached, usage.output_text, usage.usage_source),
        (3, 2, UsageSource::Upstream)
    );
}

#[tokio::test]
async fn openrouter_stream_usage_comes_from_a_final_chunk_that_still_has_a_choice() {
    let server = RecordingServer::start().await.unwrap();
    let last = json!({
        "id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m",
        "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10, "cost": 77.0}
    })
    .to_string();
    server.queue(Reply::sse(&[
        &delta_frame(json!({"role": "assistant", "content": "hi"})),
        &last,
        "[DONE]",
    ]));
    let base = format!("{}/v1", server.base_url());
    let target = Target::new("openrouter", &base, "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text("openrouter"));
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let Outcome::Stream(stream) = adapter
        .chat(call(request(json!({"stream": true})), &view, &creds, &span))
        .await
        .unwrap()
    else {
        panic!("a stream was expected");
    };
    let usages: Vec<_> = futures_util::StreamExt::collect::<Vec<_>>(stream)
        .await
        .into_iter()
        .filter_map(|item| match item.unwrap() {
            litellm_ports::provider::StreamItem::Usage(usage) => Some(usage),
            litellm_ports::provider::StreamItem::Event(_) => None,
        })
        .collect();
    assert_eq!(usages.len(), 1);
    assert_eq!((usages[0].input_uncached, usages[0].output_text), (4, 6));
    assert_eq!(
        server.requests()[0].json()["stream_options"]["include_usage"],
        true
    );
}

#[tokio::test]
async fn vercel_ai_gateway_posts_embeddings_and_lists_models_under_its_base() {
    let (result, server) = send("vercel_ai_gateway", json!({"max_completion_tokens": 3})).await;
    result.unwrap();
    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/v1/chat/completions");
    assert_eq!(sent.json()["max_tokens"], 3);
    let spec = ProviderSpec::from_toml(spec_text("vercel_ai_gateway")).unwrap();
    assert_eq!(spec.endpoint.paths.models.as_deref(), Some("/models"));
    assert_eq!(
        spec.endpoint.paths.embeddings.as_deref(),
        Some("/embeddings")
    );
}

fn marked_content() -> Value {
    user_content(json!([{"type": "text", "text": "ab", "cache_control": {"type": "ephemeral"}}]))
}

async fn refused_before_sending(id: &str, extra: Value) {
    let (result, server) = send(id, extra.clone()).await;
    assert_eq!(
        result.unwrap_err().class,
        UpstreamErrorClass::BadRequest,
        "{id} {extra}"
    );
    assert!(server.requests().is_empty(), "{id} {extra}");
}

#[test]
fn the_dashscope_brands_share_one_chat_surface_and_differ_in_their_default_host() {
    let surface = |id: &str| {
        let spec = ProviderSpec::from_toml(spec_text(id)).unwrap();
        (spec.params.chat, spec.endpoint.paths.chat, spec.usage)
    };
    for id in ["qwen_ai_platform", "qwencloud"] {
        assert_eq!(surface(id), surface("dashscope"), "{id}");
    }
    assert_ne!(
        declared_base("qwencloud"),
        declared_base("qwen_ai_platform")
    );
    assert_eq!(
        declared_base("dashscope"),
        declared_base("qwen_ai_platform")
    );
}

#[tokio::test]
async fn the_dashscope_brands_forward_typed_thinking_switches_and_keep_cache_control() {
    for id in ["dashscope", "qwen_ai_platform", "qwencloud"] {
        let (result, server) = send(
            id,
            json!({"enable_thinking": true, "thinking_budget": 512, "preserve_thinking": false}),
        )
        .await;
        result.unwrap();
        let body = server.requests()[0].json();
        assert_eq!(
            (
                body["enable_thinking"].as_bool(),
                body["thinking_budget"].as_u64(),
                body["preserve_thinking"].as_bool()
            ),
            (Some(true), Some(512), Some(false)),
            "{id}"
        );
        for refused in [
            json!({"enable_thinking": "yes"}),
            json!({"thinking_budget": -1}),
            json!({"thinking_budget": "big"}),
            json!({"top_k": 5}),
        ] {
            refused_before_sending(id, refused).await;
        }
        let (result, server) = send(id, marked_content()).await;
        result.unwrap();
        assert_eq!(
            server.requests()[0].json()["messages"][0]["content"][0]["cache_control"]["type"],
            "ephemeral",
            "{id}"
        );
    }
}

#[tokio::test]
async fn minimax_takes_only_the_values_its_page_lists_and_strips_cache_control() {
    let (result, server) = send(
        "minimax",
        json!({
            "max_tokens": 9, "thinking": {"type": "adaptive"}, "reasoning_split": true,
            "service_tier": "priority", "reasoning_effort": "xhigh", "n": 1
        }),
    )
    .await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert_eq!(body["max_completion_tokens"], 9);
    assert!(body.get("max_tokens").is_none());
    assert_eq!(
        (
            body["thinking"]["type"].as_str(),
            body["reasoning_split"].as_bool()
        ),
        (Some("adaptive"), Some(true))
    );
    for refused in [
        json!({"n": 2}),
        json!({"thinking": {"type": "enabled"}}),
        json!({"thinking": {}}),
        json!({"service_tier": "flex"}),
        json!({"reasoning_effort": "none"}),
        json!({"frequency_penalty": 0.5}),
    ] {
        refused_before_sending("minimax", refused).await;
    }
    let (result, server) = send("minimax", marked_content()).await;
    result.unwrap();
    let sent = server.requests()[0].json()["messages"][0]["content"].to_string();
    assert!(!sent.contains("cache_control"), "{sent}");
}

#[tokio::test]
async fn tencent_turns_reasoning_effort_into_the_thinking_switch_and_drops_the_level() {
    for (effort, kind) in [
        ("none", "disabled"),
        ("high", "enabled"),
        ("low", "enabled"),
    ] {
        let (result, server) = send("tencent", json!({"reasoning_effort": effort})).await;
        result.unwrap();
        let body = server.requests()[0].json();
        assert_eq!(body["thinking"]["type"], kind, "{effort}");
        assert!(body.get("reasoning_effort").is_none(), "{effort}");
    }
    let (result, server) = send("tencent", json!({})).await;
    result.unwrap();
    assert!(server.requests()[0].json().get("thinking").is_none());
}

#[tokio::test]
async fn tencent_sends_an_explicit_thinking_object_as_written_and_refuses_an_unknown_type() {
    let (result, server) = send(
        "tencent",
        json!({"thinking": {"type": "adaptive", "budget_tokens": 64}, "reasoning_effort": "none"}),
    )
    .await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert_eq!(
        body["thinking"],
        json!({"type": "adaptive", "budget_tokens": 64})
    );
    assert!(body.get("reasoning_effort").is_none());
    for refused in [
        json!({"thinking": {"type": "always"}}),
        json!({"thinking": {"budget_tokens": 8}}),
        json!({"thinking": "enabled"}),
    ] {
        refused_before_sending("tencent", refused).await;
    }
}

#[tokio::test]
async fn volcengine_forwards_the_thinking_object_and_one_output_cap_name() {
    for kind in ["enabled", "disabled", "auto"] {
        let (result, server) = send(
            "volcengine",
            json!({"thinking": {"type": kind}, "max_completion_tokens": 11, "reasoning_effort": "max"}),
        )
        .await;
        result.unwrap();
        let body = server.requests()[0].json();
        assert_eq!(body["thinking"]["type"], kind);
        assert_eq!(body["max_tokens"], 11);
        assert!(body.get("max_completion_tokens").is_none());
        assert_eq!(body["reasoning_effort"], "max");
    }
    for refused in [
        json!({"thinking": {"type": "off"}}),
        json!({"thinking": {}}),
        json!({"reasoning_effort": "ultra"}),
    ] {
        refused_before_sending("volcengine", refused).await;
    }
}

#[tokio::test]
async fn the_d4_chat_providers_report_usage_from_the_upstream_counts() {
    for id in D4 {
        let usage = chat_usage_of(
            spec_text(id),
            json!({
                "prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12,
                "completion_tokens_details": {"reasoning_tokens": 2}
            }),
        )
        .await
        .unwrap();
        assert_eq!(
            (usage.input_uncached, usage.usage_source),
            (7, UsageSource::Upstream),
            "{id}"
        );
        assert_eq!(usage.output_text + usage.output_reasoning, 5, "{id}");
    }
}

async fn transcribe_to(
    id: &str,
    base_path: &str,
) -> (Decimal, litellm_test_suite::recording_server::Recorded) {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &json!({"text": "hello", "duration": 3.5})));
    let base = format!("{}{base_path}", server.base_url());
    let target = Target::new(id, &base, "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text(id));
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let upload = Upload {
        fields: serde_json::from_value::<audio::TranscriptionRequest>(
            json!({"model": "client-name"}),
        )
        .unwrap(),
        files: vec![UploadPart {
            field: "file".to_owned(),
            filename: Some("a.wav".to_owned()),
            content_type: Some("audio/wav".to_owned()),
            body: futures_util::stream::once(std::future::ready(Ok(Bytes::from_static(
                b"RIFFdata",
            ))))
            .boxed(),
        }],
    };
    let Outcome::Complete(_, usage) = adapter
        .transcribe(call(upload, &view, &creds, &span))
        .await
        .unwrap()
    else {
        panic!("a response, not a stream");
    };
    let seconds = usage
        .service
        .get(&ServiceUnit::AudioInSeconds)
        .map(|quantity| quantity.value())
        .unwrap();
    (seconds, server.requests().remove(0))
}

#[tokio::test]
async fn ovhcloud_and_hosted_vllm_transcribe_at_their_declared_path_metered_in_seconds() {
    for (id, base_path) in [("ovhcloud", "/v1"), ("hosted_vllm", "")] {
        let (seconds, sent) = transcribe_to(id, base_path).await;
        assert_eq!(seconds, Decimal::new(35, 1), "{id}");
        // Both paths per the vendor pages checked 2026-11-15: ovhcloud AI Endpoints audio models, vLLM speech-to-text
        assert_eq!(sent.path, "/v1/audio/transcriptions", "{id}");
        assert_eq!(
            sent.header("authorization"),
            Some(format!("Bearer {SECRET}").as_str()),
            "{id}"
        );
        assert!(
            sent.text()
                .contains("name=\"model\"\r\n\r\nupstream-model\r\n"),
            "{id}"
        );
    }
}

#[tokio::test]
async fn hosted_vllm_rerank_posts_the_query_and_documents_under_its_version_prefix() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"id": "r1", "model": "m", "results": [{"index": 1, "relevance_score": 0.9}]}),
    ));
    let target = Target::new("hosted_vllm", &server.base_url(), "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text("hosted_vllm"));
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let request: rerank::Request = serde_json::from_value(
        json!({"model": "client-name", "query": "q", "documents": ["a", "b"], "top_n": 1}),
    )
    .unwrap();
    let (response, _) = adapter
        .rerank(call(request, &view, &creds, &span))
        .await
        .unwrap();
    assert_eq!(response.results.len(), 1);
    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/v1/rerank");
    assert_eq!(
        sent.json(),
        json!({"model": "upstream-model", "query": "q", "documents": ["a", "b"], "top_n": 1})
    );
}

#[tokio::test]
async fn tencent_sends_adaptive_for_enabled_only_when_the_catalog_marks_the_model_adaptive() {
    for (extra, adaptive, plain) in [
        (json!({"reasoning_effort": "high"}), "adaptive", "enabled"),
        (
            json!({"thinking": {"type": "enabled"}}),
            "adaptive",
            "enabled",
        ),
        (
            json!({"thinking": {"type": "disabled"}}),
            "disabled",
            "disabled",
        ),
        (json!({"reasoning_effort": "none"}), "disabled", "disabled"),
    ] {
        let (result, server) =
            send_flagged("tencent", Some(only("adaptive_thinking")), extra.clone()).await;
        result.unwrap();
        assert_eq!(
            server.requests()[0].json()["thinking"]["type"],
            adaptive,
            "{extra}"
        );
        let (result, server) = send_flagged("tencent", Some(PLAIN), extra.clone()).await;
        result.unwrap();
        assert_eq!(
            server.requests()[0].json()["thinking"]["type"],
            plain,
            "{extra}"
        );
    }
}

#[tokio::test]
async fn tencent_keeps_an_integer_budget_and_drops_any_other_when_it_turns_enabled_into_adaptive() {
    let adaptive = Some(only("adaptive_thinking"));
    let (result, server) = send_flagged(
        "tencent",
        adaptive,
        json!({"thinking": {"type": "enabled", "budget_tokens": 64}}),
    )
    .await;
    result.unwrap();
    assert_eq!(
        server.requests()[0].json()["thinking"],
        json!({"type": "adaptive", "budget_tokens": 64})
    );
    let (result, server) = send_flagged(
        "tencent",
        adaptive,
        json!({"thinking": {"type": "enabled", "budget_tokens": "auto"}}),
    )
    .await;
    result.unwrap();
    assert_eq!(
        server.requests()[0].json()["thinking"],
        json!({"type": "adaptive"})
    );
}

#[tokio::test]
async fn bytez_sends_the_raw_key_with_no_scheme_and_the_cap_under_its_documented_name() {
    let (result, server) = send("bytez", json!({"max_tokens": 9, "temperature": 0.4})).await;
    result.unwrap();
    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/v1/chat/completions");
    assert_eq!(sent.header("authorization"), Some(SECRET));
    let body = sent.json();
    assert_eq!(body["max_completion_tokens"], 9);
    assert!(body.get("max_tokens").is_none());
}

#[tokio::test]
async fn bytez_refuses_what_its_page_does_not_list_and_a_streaming_call() {
    for refused in [
        json!({"tools": [{"type": "function", "function": {"name": "f"}}]}),
        json!({"stream": true}),
        json!({"seed": 1}),
        json!({"n": 2}),
    ] {
        refused_before_sending("bytez", refused).await;
    }
}

#[tokio::test]
async fn bytez_settles_on_an_estimate_whatever_usage_the_reply_carries() {
    let usage = chat_usage_of(
        spec_text("bytez"),
        json!({"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}),
    )
    .await
    .unwrap();
    assert_eq!(usage.usage_source, UsageSource::Estimated);
    assert_eq!(usage.input_uncached, 0);
}

#[test]
fn bytez_declares_no_cap_enforcement_so_a_hard_budget_refuses() {
    assert!(chat_bound("bytez").is_err());
    assert!(
        !ProviderSpec::from_toml(spec_text("bytez"))
            .unwrap()
            .cost_bound
            .output_cap_enforced
    );
}

#[tokio::test]
async fn snowflake_posts_the_openai_form_under_the_account_base_with_a_bearer_token_and_no_token_type()
 {
    let (result, server) = send("snowflake", json!({"max_completion_tokens": 6})).await;
    result.unwrap();
    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/v1/chat/completions");
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    assert_eq!(sent.header("x-snowflake-authorization-token-type"), None);
    assert_eq!(sent.json()["max_tokens"], 6);
}

#[tokio::test]
async fn snowflake_messages_post_the_anthropic_form_with_the_bearer_key_and_the_anthropic_version()
{
    let (server, usage) = send_messages(
        "snowflake",
        json!({"input_tokens": 3, "output_tokens": 2, "cache_read_input_tokens": 4}),
    )
    .await;
    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/v1/messages");
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    assert_eq!(sent.header("anthropic-version"), Some("2023-06-01"));
    assert_eq!(sent.header("x-snowflake-authorization-token-type"), None);
    assert_eq!(
        (usage.input_uncached, usage.cache_read, usage.output_text),
        (3, 4, 2)
    );
}

#[test]
fn snowflake_serves_chat_messages_and_embeddings_and_needs_the_deployment_to_name_its_account() {
    let spec = ProviderSpec::from_toml(spec_text("snowflake")).unwrap();
    assert_eq!(spec.endpoint.paths.messages.as_deref(), Some("/messages"));
    assert_eq!(spec.quirks.as_deref(), Some("snowflake"));
    assert!(spec.protocols.messages.is_some() && spec.protocols.embeddings.is_some());
    assert!(spec.endpoint.base_url.is_none());
    assert!(validated("snowflake").deployment_base_url(None).is_err());
}

#[tokio::test]
async fn snowflake_asks_for_streamed_usage_and_only_takes_the_response_format_its_page_shows() {
    let (_, server) = send_spec(
        spec_text("snowflake"),
        "snowflake",
        None,
        json!({"stream": true}),
    )
    .await;
    assert_eq!(
        server.requests()[0].json()["stream_options"]["include_usage"],
        true
    );
    refused_before_sending(
        "snowflake",
        json!({"response_format": {"type": "json_object"}}),
    )
    .await;
    refused_before_sending("snowflake", json!({"seed": 1})).await;
}

async fn snowflake_embed(
    input: Value,
    extra: Value,
    reply: Value,
) -> (
    Result<(embeddings::Response, Usage), UpstreamError>,
    RecordingServer,
) {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &reply));
    let base = format!("{}/api/v2/cortex/v1", server.base_url());
    let target = Target::new("snowflake", &base, "snowflake-arctic-embed-m-v2.0");
    let view = target.view();
    let adapter = adapter(spec_text("snowflake"));
    let creds = adapter
        .credentials_for(Some(SpecProtocol::Embeddings), &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let mut body = json!({"model": "client-name", "input": input});
    if let (Some(target), Value::Object(extra)) = (body.as_object_mut(), extra) {
        target.extend(extra);
    }
    let request: embeddings::Request = serde_json::from_value(body).unwrap();
    let result = adapter.embed(call(request, &view, &creds, &span)).await;
    (result, server)
}

fn snowflake_embed_reply(embedding: Value, usage: Value) -> Value {
    json!({
        "object": "list", "model": "snowflake-arctic-embed-m-v2.0",
        "data": [{"object": "embedding", "index": 0, "embedding": embedding}],
        "usage": usage
    })
}

#[tokio::test]
async fn snowflake_embeddings_post_text_to_the_embed_route_beside_the_cortex_v1_base_and_unwrap_each_vector()
 {
    let (result, server) = snowflake_embed(
        json!(["document"]),
        json!({}),
        snowflake_embed_reply(json!([[0.1, 0.2, 0.3]]), json!({"total_tokens": 4})),
    )
    .await;
    let (response, usage) = result.unwrap();
    let sent = &server.requests()[0];
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("POST", "/api/v2/cortex/inference:embed")
    );
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    assert_eq!(
        sent.json(),
        json!({"model": "snowflake-arctic-embed-m-v2.0", "text": ["document"]}),
        "the input goes out as text and nothing else is sent"
    );
    assert!(matches!(
        &response.data[0].embedding,
        embeddings::Vector::Floats(vector) if vector == &[0.1, 0.2, 0.3]
    ));
    assert_eq!(
        (usage.input_uncached, usage.usage_source),
        (4, UsageSource::Upstream),
        "total_tokens is the input count"
    );
}

#[tokio::test]
async fn snowflake_embeddings_refuse_token_arrays_and_undeclared_parameters_before_sending() {
    for (input, extra) in [
        (json!([1, 2, 3]), json!({})),
        (json!([[1, 2], [3]]), json!({})),
        (json!("document"), json!({"dimensions": 256})),
        (json!("document"), json!({"encoding_format": "base64"})),
    ] {
        let (result, server) = snowflake_embed(
            input.clone(),
            extra.clone(),
            snowflake_embed_reply(json!([[0.1]]), json!({"total_tokens": 1})),
        )
        .await;
        let error = result.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{input} {extra}"
        );
        assert!(server.requests().is_empty(), "{input} {extra}");
    }
}

#[tokio::test]
async fn snowflake_embeddings_answer_that_is_not_one_wrapped_vector_or_has_no_total_fails_as_sent()
{
    for reply in [
        snowflake_embed_reply(json!([0.1, 0.2]), json!({"total_tokens": 2})),
        snowflake_embed_reply(json!([[0.1], [0.2]]), json!({"total_tokens": 2})),
        snowflake_embed_reply(json!([]), json!({"total_tokens": 2})),
        snowflake_embed_reply(json!([[0.1]]), json!({"prompt_tokens": 2})),
        json!({"object": "list", "model": "m", "usage": {"total_tokens": 2}}),
    ] {
        let (result, _server) = snowflake_embed(json!("document"), json!({}), reply.clone()).await;
        let error = result.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{reply}"
        );
    }
}

#[test]
fn gdc_serves_chat_only_under_a_base_the_deployment_writes_and_is_not_granted_the_private_network()
{
    let spec = ProviderSpec::from_toml(spec_text("gdc")).unwrap();
    assert_eq!(
        spec.protocols.declared().collect::<Vec<_>>(),
        [SpecProtocol::Chat]
    );
    assert!(spec.services.is_empty());
    assert!(spec.endpoint.base_url.is_none());
    assert!(!spec.endpoint.allow_private_network);
    assert!(validated("gdc").deployment_base_url(None).is_err());
}

#[tokio::test]
async fn gdc_sends_the_model_and_the_bearer_key_under_the_project_and_location_base() {
    let (result, server) = send("gdc", json!({"max_completion_tokens": 6})).await;
    result.unwrap();
    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/v1/chat/completions");
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    assert_eq!(sent.header("x-goog-user-project"), None);
    assert_eq!(sent.json()["model"], "upstream-model");
    assert_eq!(sent.json()["max_tokens"], 6);
}

#[test]
fn bedrock_mantle_serves_chat_only_and_needs_the_deployment_to_name_its_region_host() {
    let spec = ProviderSpec::from_toml(spec_text("bedrock_mantle")).unwrap();
    assert!(spec.endpoint.base_url.is_none());
    assert!(spec.endpoint.paths.messages.is_none() && spec.endpoint.paths.responses.is_none());
    assert!(spec.protocols.messages.is_none() && spec.protocols.responses.is_none());
    assert!(
        validated("bedrock_mantle")
            .deployment_base_url(None)
            .is_err()
    );
}

#[tokio::test]
async fn bedrock_mantle_sends_a_bearer_key_only_and_an_unreadable_usage_settles_at_the_bound() {
    let (result, server) = send("bedrock_mantle", json!({"max_completion_tokens": 4})).await;
    result.unwrap();
    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/v1/chat/completions");
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    assert!(sent.header("x-api-key").is_none());
    assert_eq!(sent.json()["max_tokens"], 4);
    let usage = chat_usage_of(spec_text("bedrock_mantle"), json!({"unexpected": "shape"}))
        .await
        .unwrap();
    assert_eq!(usage.usage_source, UsageSource::Estimated);
}

#[tokio::test]
async fn jina_ai_posts_embeddings_with_its_own_parameters_and_refuses_the_rest() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({
            "object": "list", "model": "m",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.5, 0.25]}],
            "usage": {"prompt_tokens": 2, "total_tokens": 2}
        }),
    ));
    let base = format!("{}/v1", server.base_url());
    let target = Target::new("jina_ai", &base, "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text("jina_ai"));
    let creds = adapter
        .credentials_for(Some(SpecProtocol::Embeddings), &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let request: embeddings::Request = serde_json::from_value(json!({
        "model": "client-name", "input": ["a"], "dimensions": 128, "task": "retrieval.query",
        "normalized": true, "truncate": true, "late_chunking": false, "embedding_type": "float"
    }))
    .unwrap();
    adapter
        .embed(call(request, &view, &creds, &span))
        .await
        .unwrap();
    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/v1/embeddings");
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    let body = sent.json();
    assert_eq!(
        (
            &body["dimensions"],
            &body["task"],
            &body["normalized"],
            &body["truncate"]
        ),
        (
            &json!(128),
            &json!("retrieval.query"),
            &json!(true),
            &json!(true)
        )
    );
    let refused: embeddings::Request = serde_json::from_value(
        json!({"model": "client-name", "input": ["a"], "return_multivector": true}),
    )
    .unwrap();
    let error = adapter
        .embed(call(refused, &view, &creds, &span))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert_eq!(server.requests().len(), 1);
}

#[tokio::test]
async fn jina_ai_posts_rerank_and_reads_its_results() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({
            "model": "m", "object": "list",
            "results": [{"index": 1, "relevance_score": 0.8}],
            "usage": {"total_tokens": 9}
        }),
    ));
    let base = format!("{}/v1", server.base_url());
    let target = Target::new("jina_ai", &base, "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text("jina_ai"));
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let request: rerank::Request = serde_json::from_value(
        json!({"model": "client-name", "query": "q", "documents": ["a", "b"], "top_n": 1}),
    )
    .unwrap();
    let (response, _) = adapter
        .rerank(call(request, &view, &creds, &span))
        .await
        .unwrap();
    assert_eq!(response.results.len(), 1);
    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/v1/rerank");
    assert_eq!(
        sent.json(),
        json!({"model": "upstream-model", "query": "q", "documents": ["a", "b"], "top_n": 1})
    );
}

#[test]
fn jina_ai_serves_embeddings_and_rerank_only() {
    let spec = ProviderSpec::from_toml(spec_text("jina_ai")).unwrap();
    assert!(spec.endpoint.paths.chat.is_none() && spec.protocols.chat.is_none());
    assert!(spec.protocols.embeddings.is_some());
    assert!(spec.endpoint.paths.rerank.is_some());
}

#[tokio::test]
async fn sail_refuses_what_its_reference_says_it_rejects_and_the_service_tier_it_cannot_price() {
    for field in [
        json!({"stop": ["x"]}),
        json!({"seed": 1}),
        json!({"frequency_penalty": 0.5}),
        json!({"logprobs": true}),
        json!({"service_tier": "flex"}),
        json!({"metadata": {"completion_window": "flex"}}),
    ] {
        refused_before_sending("sail", field).await;
    }
    let (result, server) = send("sail", json!({"reasoning_effort": "low", "user": "u1"})).await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert_eq!(
        (&body["reasoning_effort"], &body["user"]),
        (&json!("low"), &json!("u1"))
    );
}

#[tokio::test]
async fn codestral_sends_the_seed_under_the_name_the_mistral_family_reads() {
    let (result, server) = send("codestral", json!({"seed": 9})).await;
    result.unwrap();
    let body = server.requests()[0].json();
    assert_eq!(body["random_seed"], 9);
    assert!(body.get("seed").is_none());
}

#[tokio::test]
async fn clarifai_and_edenai_ask_for_streamed_usage_so_a_stream_settles_on_reported_tokens() {
    for id in ["clarifai", "edenai"] {
        let (_, server) = send_spec(spec_text(id), id, None, json!({"stream": true})).await;
        assert_eq!(
            server.requests()[0].json()["stream_options"]["include_usage"],
            true,
            "{id}"
        );
    }
}

#[tokio::test]
async fn aiml_cometapi_and_nvidia_nim_take_tools_and_refuse_a_field_outside_the_chat_set() {
    let tools =
        json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
    for id in ["aiml", "cometapi", "nvidia_nim"] {
        let (result, server) = send(id, json!({"tools": tools, "tool_choice": "auto"})).await;
        result.unwrap();
        assert_eq!(server.requests()[0].json()["tools"], tools, "{id}");
        refused_before_sending(id, json!({"top_k": 5})).await;
    }
}

#[tokio::test]
async fn voyage_posts_embeddings_with_dimensions_renamed_and_refuses_other_fields() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({
            "object": "list", "model": "m",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.5, 0.25]}],
            "usage": {"total_tokens": 2}
        }),
    ));
    let base = format!("{}/v1", server.base_url());
    let target = Target::new("voyage", &base, "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text("voyage"));
    let creds = adapter
        .credentials_for(Some(SpecProtocol::Embeddings), &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let request: embeddings::Request = serde_json::from_value(
        json!({"model": "client-name", "input": ["a"], "dimensions": 256, "encoding_format": "float"}),
    )
    .unwrap();
    adapter
        .embed(call(request, &view, &creds, &span))
        .await
        .unwrap();
    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/v1/embeddings");
    assert_eq!(sent.json()["output_dimension"], 256);
    assert!(sent.json().get("dimensions").is_none());
    let refused: embeddings::Request =
        serde_json::from_value(json!({"model": "client-name", "input": ["a"], "user": "u"}))
            .unwrap();
    let error = adapter
        .embed(call(refused, &view, &creds, &span))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert_eq!(server.requests().len(), 1);
}

#[tokio::test]
async fn infinity_posts_embeddings_with_dimensions_renamed_and_the_modality_passed() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({
            "object": "list", "model": "m",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.5, 0.25]}],
            "usage": {"prompt_tokens": 2, "total_tokens": 2}
        }),
    ));
    let target = Target::new("infinity", &server.base_url(), "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text("infinity"));
    let span = tracing::Span::none();
    let request: embeddings::Request = serde_json::from_value(json!({
        "model": "client-name", "input": ["a"], "dimensions": 256, "encoding_format": "float",
        "modality": "text"
    }))
    .unwrap();
    adapter
        .embed(call(request, &view, &ResolvedCredentials::None, &span))
        .await
        .unwrap();
    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/embeddings");
    assert_eq!(sent.json()["output_dimension"], 256);
    assert_eq!(sent.json()["modality"], "text");
    assert!(sent.json().get("dimensions").is_none());
    assert!(sent.header("authorization").is_none());
    let refused: embeddings::Request =
        serde_json::from_value(json!({"model": "client-name", "input": ["a"], "user": "u"}))
            .unwrap();
    let error = adapter
        .embed(call(refused, &view, &ResolvedCredentials::None, &span))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert_eq!(server.requests().len(), 1);
}

#[tokio::test]
async fn databricks_settles_a_stream_whose_every_chunk_carries_usage_on_the_last_one() {
    let usage_frame = |content: &str, completion_tokens: u64| {
        json!({
            "id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m",
            "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": null}],
            "usage": {
                "prompt_tokens": 4, "completion_tokens": completion_tokens,
                "total_tokens": 4 + completion_tokens
            }
        })
        .to_string()
    };
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::sse(&[
        &usage_frame("a", 1),
        &usage_frame("b", 3),
        &usage_frame("c", 6),
        "[DONE]",
    ]));
    let base = format!("{}/v1", server.base_url());
    let target = Target::new("databricks", &base, "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text("databricks"));
    let creds = adapter
        .credentials_for(None, &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let Outcome::Stream(stream) = adapter
        .chat(call(request(json!({"stream": true})), &view, &creds, &span))
        .await
        .unwrap()
    else {
        panic!("a stream was expected");
    };
    let items = futures_util::StreamExt::collect::<Vec<_>>(stream).await;
    let usages: Vec<_> = items
        .into_iter()
        .filter_map(|item| match item.unwrap() {
            litellm_ports::provider::StreamItem::Usage(usage) => Some(usage),
            litellm_ports::provider::StreamItem::Event(_) => None,
        })
        .collect();
    assert_eq!(usages.len(), 1);
    assert_eq!(
        (
            usages[0].input_uncached,
            usages[0].output_text,
            usages[0].usage_source
        ),
        (4, 6, UsageSource::Upstream)
    );
    assert_eq!(server.requests()[0].json().get("stream_options"), None);
}

#[tokio::test]
async fn databricks_refuses_what_the_reference_maps_and_this_spec_does_not_before_sending() {
    for extra in [
        json!({"response_format": {"type": "json_object"}}),
        json!({"reasoning_effort": "low"}),
        json!({"thinking": {"type": "enabled", "budget_tokens": 1024}}),
        json!({"service_tier": "auto"}),
    ] {
        refused_before_sending("databricks", extra).await;
    }
    let (result, server) = send("databricks", json!({"max_completion_tokens": 7, "n": 1})).await;
    result.unwrap();
    let sent = &server.requests()[0];
    assert_eq!(sent.path, "/v1/chat/completions");
    assert_eq!(sent.json()["max_tokens"], 7);
}

#[tokio::test]
async fn perplexity_serves_the_agent_api_only_and_fails_a_200_answer_whose_status_is_failed() {
    let spec = ProviderSpec::from_toml(spec_text("perplexity")).unwrap();
    assert!(spec.endpoint.paths.chat.is_none() && spec.protocols.chat.is_none());
    let server = send_responses(
        "perplexity",
        json!({"models": ["a", "b"], "instructions": "be brief", "max_output_tokens": 9}),
    )
    .await;
    let body = server.requests()[0].json();
    assert_eq!(body["models"], json!(["a", "b"]));
    assert_eq!(body["instructions"], "be brief");

    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({
            "id": "resp_1", "object": "response", "model": "m", "status": "failed",
            "output": [], "error": {"code": "x", "message": "boom"},
            "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7}
        }),
    ));
    let base = format!("{}/v1", server.base_url());
    let target = Target::new("perplexity", &base, "upstream-model");
    let view = target.view();
    let adapter = adapter(spec_text("perplexity"));
    let creds = adapter
        .credentials_for(Some(SpecProtocol::Responses), &SecretValue::new(SECRET))
        .unwrap();
    let span = tracing::Span::none();
    let error = adapter
        .responses(call(responses_request(json!({})), &view, &creds, &span))
        .await
        .err()
        .unwrap();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
}

#[tokio::test]
async fn perplexity_refuses_a_preset_and_a_chat_only_field_before_sending() {
    for extra in [json!({"preset": "pro-search"}), json!({"top_logprobs": 1})] {
        let server = RecordingServer::start().await.unwrap();
        let base = format!("{}/v1", server.base_url());
        let target = Target::new("perplexity", &base, "upstream-model");
        let view = target.view();
        let adapter = adapter(spec_text("perplexity"));
        let creds = adapter
            .credentials_for(Some(SpecProtocol::Responses), &SecretValue::new(SECRET))
            .unwrap();
        let span = tracing::Span::none();
        let error = adapter
            .responses(call(responses_request(extra.clone()), &view, &creds, &span))
            .await
            .err()
            .unwrap();
        assert_eq!(error.class, UpstreamErrorClass::BadRequest, "{extra}");
        assert!(server.requests().is_empty(), "{extra}");
    }
}

#[test]
fn meta_is_served_by_the_llama_api_spec_as_an_alias() {
    assert!(BUILTIN_SPECS.iter().all(|(id, _)| *id != "meta"));
    let spec = ProviderSpec::from_toml(spec_text("meta_llama")).unwrap();
    assert!(spec.aliases.contains("meta"));
}

struct BflRig {
    server: RecordingServer,
    target: Target,
    adapter: CompatAdapter,
    creds: ResolvedCredentials,
}

impl BflRig {
    async fn new(model: &str) -> BflRig {
        let server = RecordingServer::start().await.unwrap();
        let adapter = adapter(spec_text("black_forest_labs"));
        let creds = adapter
            .credentials_for(None, &SecretValue::new(SECRET))
            .unwrap();
        BflRig {
            target: Target::new("black_forest_labs", &server.base_url(), model),
            server,
            adapter,
            creds,
        }
    }

    fn submitted(&self, polling_url: &str) {
        self.server.queue(Reply::json(
            200,
            &json!({"id": "task-1", "polling_url": polling_url}),
        ));
    }

    fn polling_url(&self) -> String {
        format!("{}/v1/get_result?id=task-1", self.server.base_url())
    }

    async fn generate(&self, request: Value) -> Result<(images::Response, Usage), UpstreamError> {
        let span = tracing::Span::none();
        let view = self.target.view();
        let request: images::GenerateRequest = serde_json::from_value(request).unwrap();
        match self
            .adapter
            .generate(call(request, &view, &self.creds, &span))
            .await?
        {
            Outcome::Complete(response, usage) => Ok((response, usage)),
            Outcome::Stream(_) => panic!("a response, not a stream"),
        }
    }
}

fn ready(urls: Value) -> Value {
    json!({"status": "Ready", "result": urls})
}

#[tokio::test]
async fn black_forest_labs_submits_below_the_model_and_polls_with_the_key_until_ready() {
    let rig = BflRig::new("flux-pro-1.1").await;
    rig.submitted(&rig.polling_url());
    rig.server
        .queue(Reply::json(200, &json!({"status": "Pending"})));
    rig.server.queue(Reply::json(
        200,
        &ready(json!({"sample": "https://delivery.test/a.png"})),
    ));
    let (response, usage) = rig
        .generate(json!({"model": "client", "prompt": "a cat", "size": "1024x768"}))
        .await
        .unwrap();
    assert_eq!(response.data.len(), 1);
    assert_eq!(
        response.data[0].url.as_deref(),
        Some("https://delivery.test/a.png")
    );
    let produced: Decimal = usage
        .service
        .iter()
        .filter(|(unit, _)| matches!(unit, ServiceUnit::ImageCount { .. }))
        .map(|(_, quantity)| quantity.value())
        .sum();
    assert_eq!(produced, Decimal::ONE);
    let sent = rig.server.requests();
    assert_eq!(sent.len(), 3);
    assert_eq!(
        (sent[0].method.as_str(), sent[0].path.as_str()),
        ("POST", "/v1/flux-pro-1.1")
    );
    assert_eq!(
        sent[0].json(),
        json!({"prompt": "a cat", "output_format": "png", "width": 1024, "height": 768})
    );
    for polled in &sent[1..] {
        assert_eq!(
            (
                polled.method.as_str(),
                polled.path.as_str(),
                polled.query.as_deref()
            ),
            ("GET", "/v1/get_result", Some("id=task-1"))
        );
    }
    for request in &sent {
        assert_eq!(request.header("x-key"), Some(SECRET));
    }
}

#[tokio::test]
async fn black_forest_labs_never_sends_the_key_to_a_polling_url_outside_the_deployment_origin() {
    let foreign = RecordingServer::start().await.unwrap();
    let shapes: [fn(&str, &str) -> String; 6] = [
        |_, other| format!("{other}/v1/get_result"),
        |own, _| format!("https://{own}/v1/get_result"),
        |own, _| format!("http://user:pw@{own}/v1/get_result"),
        |own, _| format!("http://{own}.evil.test/v1/get_result"),
        |_, _| "https://attacker.test/v1/get_result".to_owned(),
        |_, _| "not a url".to_owned(),
    ];
    for shape in shapes {
        let rig = BflRig::new("flux-pro-1.1").await;
        let base = Url::parse(&rig.server.base_url()).unwrap();
        let own = format!("{}:{}", base.host_str().unwrap(), base.port().unwrap());
        let url = shape(&own, &foreign.base_url());
        rig.submitted(&url);
        let error = rig
            .generate(json!({"model": "m", "prompt": "a cat"}))
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{url}"
        );
        assert_eq!(rig.server.requests().len(), 1, "{url}");
        assert!(foreign.requests().is_empty(), "{url}");
    }
}

#[tokio::test]
async fn black_forest_labs_fails_closed_on_every_status_but_ready() {
    let cases = [
        (
            json!({"status": "Content Moderated"}),
            UpstreamErrorClass::ContentPolicy,
        ),
        (
            json!({"status": "Request Moderated"}),
            UpstreamErrorClass::ContentPolicy,
        ),
        (json!({"status": "Error"}), UpstreamErrorClass::Server),
        (
            json!({"status": "Task not found"}),
            UpstreamErrorClass::Server,
        ),
        (json!({"status": "Mystery"}), UpstreamErrorClass::Server),
        (json!({"status": "Ready"}), UpstreamErrorClass::Server),
        (
            ready(json!({"sample": "http://plain.test/a.png"})),
            UpstreamErrorClass::Server,
        ),
        (ready(json!({"sample": 3})), UpstreamErrorClass::Server),
        (ready(json!([])), UpstreamErrorClass::Server),
    ];
    for (answer, class) in cases {
        let rig = BflRig::new("flux-pro-1.1").await;
        rig.submitted(&rig.polling_url());
        rig.server.queue(Reply::json(200, &answer));
        let error = rig
            .generate(json!({"model": "m", "prompt": "a cat"}))
            .await
            .unwrap_err();
        assert_eq!((error.class, error.sent), (class, true), "{answer}");
    }
}

#[tokio::test]
async fn black_forest_labs_submit_without_a_polling_url_or_with_errors_fails_after_the_send() {
    for answer in [
        json!({"id": "task-1"}),
        json!({"errors": {"detail": "bad"}, "polling_url": "x"}),
    ] {
        let rig = BflRig::new("flux-pro-1.1").await;
        rig.server.queue(Reply::json(200, &answer));
        let error = rig
            .generate(json!({"model": "m", "prompt": "a cat"}))
            .await
            .unwrap_err();
        assert!(error.sent, "{answer}");
        assert_eq!(rig.server.requests().len(), 1);
    }
}

#[tokio::test]
async fn black_forest_labs_more_images_than_asked_fail_closed() {
    let rig = BflRig::new("flux-pro-1.1-ultra").await;
    rig.submitted(&rig.polling_url());
    rig.server.queue(Reply::json(
        200,
        &ready(json!([
            "https://delivery.test/a.png",
            "https://delivery.test/b.png"
        ])),
    ));
    let error = rig
        .generate(json!({"model": "m", "prompt": "a cat"}))
        .await
        .unwrap_err();
    assert!(error.sent);
}

#[tokio::test]
async fn black_forest_labs_ultra_asks_for_the_images_it_is_billed_for() {
    let rig = BflRig::new("flux-pro-1.1-ultra").await;
    rig.submitted(&rig.polling_url());
    rig.server.queue(Reply::json(
        200,
        &ready(json!([
            {"url": "https://delivery.test/a.png"},
            "https://delivery.test/b.png"
        ])),
    ));
    let (response, _) = rig
        .generate(json!({"model": "m", "prompt": "a cat", "n": 2, "quality": "hd", "seed": 7}))
        .await
        .unwrap();
    assert_eq!(response.data.len(), 2);
    assert_eq!(
        rig.server.requests()[0].json(),
        json!({"prompt": "a cat", "output_format": "png", "num_images": 2, "raw": true, "seed": 7})
    );
}

#[tokio::test]
async fn black_forest_labs_refuses_what_its_wire_cannot_carry_before_sending() {
    let refused = [
        ("flux-pro-1.1", json!({"n": 2})),
        ("flux-pro-1.1-ultra", json!({"n": 5})),
        ("flux-pro-1.1", json!({"stream": true})),
        ("flux-pro-1.1", json!({"response_format": "b64_json"})),
        ("flux-pro-1.1", json!({"quality": "hd"})),
        ("flux-pro-1.1", json!({"size": "wide"})),
        ("flux-pro-1.1", json!({"image_url": "https://a.test/x.png"})),
        ("flux-pro-1.1", json!({"seed": "7"})),
        ("not-a-flux-model", json!({})),
    ];
    for (model, extra) in refused {
        let rig = BflRig::new(model).await;
        let mut request = json!({"model": "m", "prompt": "a cat"});
        request
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let error = rig.generate(request.clone()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{model} {request}"
        );
        assert!(rig.server.requests().is_empty(), "{model} {request}");
    }
}

struct FalRig {
    server: RecordingServer,
    target: Target,
    adapter: CompatAdapter,
    creds: ResolvedCredentials,
}

impl FalRig {
    async fn new(model: &str) -> FalRig {
        let server = RecordingServer::start().await.unwrap();
        let adapter = adapter(spec_text("fal_ai"));
        let creds = adapter
            .credentials_for(None, &SecretValue::new(SECRET))
            .unwrap();
        FalRig {
            target: Target::new("fal_ai", &server.base_url(), model),
            server,
            adapter,
            creds,
        }
    }

    fn url(&self, tail: &str) -> String {
        format!("{}/{tail}", self.server.base_url())
    }

    fn submitted_with(&self, status: &str, response: &str, cancel: &str) {
        self.server.queue(Reply::json(
            200,
            &json!({
                "status": "IN_QUEUE",
                "request_id": "req-1",
                "status_url": status,
                "response_url": response,
                "cancel_url": cancel
            }),
        ));
    }

    fn submitted(&self) {
        self.submitted_with(
            &self.url("fal-ai/flux/requests/req-1/status"),
            &self.url("fal-ai/flux/requests/req-1"),
            &self.url("fal-ai/flux/requests/req-1/cancel"),
        );
    }

    fn completed(&self) {
        self.server.queue(Reply::json(
            200,
            &json!({"status": "COMPLETED", "response_url": self.url("fal-ai/flux/requests/req-1")}),
        ));
    }

    fn images(&self, images: Value) {
        self.server
            .queue(Reply::json(200, &json!({"images": images})));
    }

    async fn generate(&self, request: Value) -> Result<(images::Response, Usage), UpstreamError> {
        let span = tracing::Span::none();
        let view = self.target.view();
        let request: images::GenerateRequest = serde_json::from_value(request).unwrap();
        match self
            .adapter
            .generate(call(request, &view, &self.creds, &span))
            .await?
        {
            Outcome::Complete(response, usage) => Ok((response, usage)),
            Outcome::Stream(_) => panic!("a response, not a stream"),
        }
    }
}

#[tokio::test]
async fn fal_ai_queues_the_job_polls_its_status_and_reads_the_result_with_the_key() {
    let rig = FalRig::new("fal-ai/flux/dev").await;
    rig.submitted();
    rig.server
        .queue(Reply::json(200, &json!({"status": "IN_QUEUE"})));
    rig.completed();
    rig.images(json!([{"url": "https://v3.fal.media/a.jpg", "width": 1024, "height": 768}]));
    let (response, usage) = rig
        .generate(json!({"model": "client", "prompt": "a cat", "size": "1024x768", "seed": 7}))
        .await
        .unwrap();
    assert_eq!(response.data.len(), 1);
    assert_eq!(
        response.data[0].url.as_deref(),
        Some("https://v3.fal.media/a.jpg")
    );
    let produced: Decimal = usage
        .service
        .iter()
        .filter(|(unit, _)| matches!(unit, ServiceUnit::ImageCount { .. }))
        .map(|(_, quantity)| quantity.value())
        .sum();
    assert_eq!(produced, Decimal::ONE);
    let sent = rig.server.requests();
    let seen: Vec<(&str, &str)> = sent
        .iter()
        .map(|r| (r.method.as_str(), r.path.as_str()))
        .collect();
    assert_eq!(
        seen,
        [
            ("POST", "/fal-ai/flux/dev"),
            ("GET", "/fal-ai/flux/requests/req-1/status"),
            ("GET", "/fal-ai/flux/requests/req-1/status"),
            ("GET", "/fal-ai/flux/requests/req-1"),
        ]
    );
    assert_eq!(
        sent[0].json(),
        json!({"prompt": "a cat", "image_size": "landscape_4_3", "seed": 7})
    );
    for request in &sent {
        assert_eq!(
            request.header("authorization"),
            Some(format!("Key {SECRET}").as_str())
        );
    }
}

#[tokio::test]
async fn fal_ai_maps_the_size_per_model_family() {
    let cases = [
        (
            "fal-ai/flux/schnell",
            json!({"size": "512x512", "n": 3}),
            json!({"prompt": "a cat", "image_size": "square", "num_images": 3}),
        ),
        (
            "fal-ai/flux-pro/v1.1",
            json!({"size": "640x480", "output_format": "png"}),
            json!({"prompt": "a cat", "image_size": {"width": 640, "height": 480}, "output_format": "png"}),
        ),
        (
            "fal-ai/flux-pro/v1.1-ultra",
            json!({"size": "1792x1024", "safety_tolerance": "3", "raw": true}),
            json!({"prompt": "a cat", "aspect_ratio": "16:9", "safety_tolerance": "3", "raw": true}),
        ),
    ];
    for (model, extra, wire) in cases {
        let rig = FalRig::new(model).await;
        rig.submitted();
        rig.completed();
        let n = extra.get("n").and_then(Value::as_u64).unwrap_or(1) as usize;
        rig.images(Value::Array(
            (0..n)
                .map(|i| json!({"url": format!("https://v3.fal.media/{i}.jpg")}))
                .collect(),
        ));
        let mut request = json!({"model": "m", "prompt": "a cat"});
        request
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let (response, _) = rig.generate(request).await.unwrap();
        assert_eq!(response.data.len(), n, "{model}");
        let sent = rig.server.requests();
        assert_eq!(sent[0].path, format!("/{model}"));
        assert_eq!(sent[0].json(), wire, "{model}");
    }
}

#[tokio::test]
async fn fal_ai_never_sends_the_key_to_a_status_or_result_url_outside_the_deployment_origin() {
    let foreign = RecordingServer::start().await.unwrap();
    let other = foreign.base_url();
    for hostile in [
        other.clone(),
        "https://attacker.test".to_owned(),
        "http://user:pw@127.0.0.1:1".to_owned(),
    ] {
        let rig = FalRig::new("fal-ai/flux/dev").await;
        let hostile_status = format!("{hostile}/status");
        rig.submitted_with(&hostile_status, &hostile_status, &hostile_status);
        let error = rig
            .generate(json!({"model": "m", "prompt": "a cat"}))
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{hostile}"
        );
        assert_eq!(rig.server.requests().len(), 1, "{hostile}");

        let rig = FalRig::new("fal-ai/flux/dev").await;
        rig.submitted();
        rig.server.queue(Reply::json(
            200,
            &json!({"status": "COMPLETED", "response_url": format!("{hostile}/result")}),
        ));
        let error = rig
            .generate(json!({"model": "m", "prompt": "a cat"}))
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{hostile}"
        );
        assert_eq!(rig.server.requests().len(), 2, "{hostile}");
    }
    assert!(foreign.requests().is_empty());
}

#[tokio::test]
async fn fal_ai_refuses_a_cancel_url_in_another_origin_before_polling() {
    let rig = FalRig::new("fal-ai/flux/dev").await;
    let own = rig.url("fal-ai/flux/requests/req-1");
    rig.submitted_with(&own, &own, "https://attacker.test/cancel");
    let error = rig
        .generate(json!({"model": "m", "prompt": "a cat"}))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
    assert_eq!(rig.server.requests().len(), 1);
}

#[tokio::test]
async fn fal_ai_fails_closed_on_every_answer_it_does_not_know() {
    let completed_without_url = json!({"status": "COMPLETED"});
    let completed_with_error = json!({"status": "COMPLETED", "error": "boom"});
    let unknown_status = json!({"status": "MYSTERY"});
    let not_an_object = json!(["IN_QUEUE"]);
    for status in [
        completed_without_url,
        completed_with_error,
        unknown_status,
        not_an_object,
    ] {
        let rig = FalRig::new("fal-ai/flux/dev").await;
        rig.submitted();
        rig.server.queue(Reply::json(200, &status));
        let error = rig
            .generate(json!({"model": "m", "prompt": "a cat"}))
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{status}"
        );
        assert_eq!(rig.server.requests().len(), 2, "{status}");
    }
    for images in [
        json!([]),
        json!("https://v3.fal.media/a.jpg"),
        json!([{"url": "http://plain.test/a.jpg"}]),
        json!([{"url": "data:image/png;base64,AAAA"}]),
        json!([{"width": 1}]),
        json!([{"url": 3}]),
    ] {
        let rig = FalRig::new("fal-ai/flux/dev").await;
        rig.submitted();
        rig.completed();
        rig.images(images.clone());
        let error = rig
            .generate(json!({"model": "m", "prompt": "a cat"}))
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{images}"
        );
    }
}

#[tokio::test]
async fn fal_ai_submit_answers_without_all_three_urls_fail_after_the_send() {
    let builds: [fn(&FalRig) -> Value; 3] = [
        |rig| json!({"status_url": rig.url("s"), "response_url": rig.url("r")}),
        |rig| json!({"status_url": "not a url", "response_url": rig.url("r"), "cancel_url": rig.url("c")}),
        |_| json!({"request_id": "req-1"}),
    ];
    for build in builds {
        let rig = FalRig::new("fal-ai/flux/dev").await;
        rig.server.queue(Reply::json(200, &build(&rig)));
        let error = rig
            .generate(json!({"model": "m", "prompt": "a cat"}))
            .await
            .unwrap_err();
        assert!(error.sent);
        assert_eq!(rig.server.requests().len(), 1);
    }
}

#[tokio::test]
async fn fal_ai_a_result_url_equal_to_the_status_url_does_not_loop() {
    let rig = FalRig::new("fal-ai/flux/dev").await;
    let status = rig.url("fal-ai/flux/requests/req-1/status");
    rig.submitted_with(&status, &status, &status);
    rig.server.queue(Reply::json(
        200,
        &json!({"status": "COMPLETED", "response_url": status}),
    ));
    let error = rig
        .generate(json!({"model": "m", "prompt": "a cat"}))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
    assert_eq!(rig.server.requests().len(), 2);
}

#[tokio::test]
async fn fal_ai_more_images_than_asked_fail_closed() {
    let rig = FalRig::new("fal-ai/flux/dev").await;
    rig.submitted();
    rig.completed();
    rig.images(json!([
        {"url": "https://v3.fal.media/a.jpg"},
        {"url": "https://v3.fal.media/b.jpg"}
    ]));
    let error = rig
        .generate(json!({"model": "m", "prompt": "a cat"}))
        .await
        .unwrap_err();
    assert!(error.sent);
}

#[tokio::test]
async fn fal_ai_refuses_what_its_wire_cannot_carry_before_sending() {
    let refused = [
        ("fal-ai/flux/dev", json!({"n": 5})),
        ("fal-ai/flux/dev", json!({"n": 0})),
        ("fal-ai/flux/dev", json!({"stream": true})),
        ("fal-ai/flux/dev", json!({"response_format": "b64_json"})),
        ("fal-ai/flux/dev", json!({"quality": "hd"})),
        ("fal-ai/flux/dev", json!({"size": "wide"})),
        ("fal-ai/flux/dev", json!({"size": "0x512"})),
        ("fal-ai/flux/dev", json!({"output_format": "webp"})),
        ("fal-ai/flux-pro/v1.1-ultra", json!({"size": "1000x1000"})),
        ("fal-ai/flux/dev", json!({"sync_mode": true})),
        ("fal-ai/flux/dev", json!({"seed": "7"})),
        ("fal-ai/flux/dev", json!({"raw": true})),
        ("fal-ai/flux/dev", json!({"safety_tolerance": "2"})),
        ("fal-ai/flux/schnell", json!({"guidance_scale": 3.5})),
        ("fal-ai/flux-pro/v1.1", json!({"num_inference_steps": 4})),
        ("fal-ai/flux-pro/v1.1", json!({"raw": true})),
        (
            "fal-ai/flux-pro/v1.1",
            json!({"image_url": "https://a.test/x.png"}),
        ),
        ("fal-ai/imagen4/preview", json!({})),
        ("flux/dev", json!({})),
    ];
    for (model, extra) in refused {
        let rig = FalRig::new(model).await;
        let mut request = json!({"model": "m", "prompt": "a cat"});
        request
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let error = rig.generate(request.clone()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{model} {request}"
        );
        assert!(rig.server.requests().is_empty(), "{model} {request}");
    }
}

struct RunwayRig {
    server: RecordingServer,
    target: Target,
    adapter: CompatAdapter,
    creds: ResolvedCredentials,
}

impl RunwayRig {
    async fn new(model: &str) -> RunwayRig {
        let server = RecordingServer::start().await.unwrap();
        let adapter = adapter(spec_text("runwayml"));
        let creds = adapter
            .credentials_for(None, &SecretValue::new(SECRET))
            .unwrap();
        RunwayRig {
            target: Target::new("runwayml", &server.base_url(), model),
            server,
            adapter,
            creds,
        }
    }

    fn submitted(&self, id: &str) {
        self.server
            .queue(Reply::json(200, &json!({"id": id, "status": "PENDING"})));
    }

    fn task(&self, answer: Value) {
        self.server.queue(Reply::json(200, &answer));
    }

    async fn generate(&self, request: Value) -> Result<(images::Response, Usage), UpstreamError> {
        let span = tracing::Span::none();
        let view = self.target.view();
        let request: images::GenerateRequest = serde_json::from_value(request).unwrap();
        match self
            .adapter
            .generate(call(request, &view, &self.creds, &span))
            .await?
        {
            Outcome::Complete(response, usage) => Ok((response, usage)),
            Outcome::Stream(_) => panic!("a response, not a stream"),
        }
    }
}

#[tokio::test]
async fn runwayml_submits_then_polls_the_task_below_its_own_path_with_the_version_header() {
    let rig = RunwayRig::new("gen4_image").await;
    rig.submitted("task-1");
    rig.task(json!({"status": "RUNNING"}));
    rig.task(
        json!({"status": "SUCCEEDED", "output": ["https://dnznrvs05pmza.cloudfront.net/a.png"]}),
    );
    let (response, usage) = rig
        .generate(json!({"model": "client", "prompt": "a cat", "size": "1024x1024", "seed": 4}))
        .await
        .unwrap();
    assert_eq!(
        response.data[0].url.as_deref(),
        Some("https://dnznrvs05pmza.cloudfront.net/a.png")
    );
    let produced: Decimal = usage
        .service
        .iter()
        .filter(|(unit, _)| matches!(unit, ServiceUnit::ImageCount { .. }))
        .map(|(_, quantity)| quantity.value())
        .sum();
    assert_eq!(produced, Decimal::ONE);
    let sent = rig.server.requests();
    let seen: Vec<(&str, &str)> = sent
        .iter()
        .map(|r| (r.method.as_str(), r.path.as_str()))
        .collect();
    assert_eq!(
        seen,
        [
            ("POST", "/v1/text_to_image"),
            ("GET", "/v1/tasks/task-1"),
            ("GET", "/v1/tasks/task-1"),
        ]
    );
    assert_eq!(
        sent[0].json(),
        json!({"model": "gen4_image", "promptText": "a cat", "ratio": "1024:1024", "seed": 4})
    );
    for request in &sent {
        assert_eq!(
            request.header("authorization"),
            Some(format!("Bearer {SECRET}").as_str())
        );
        assert!(request.header("x-runway-version").is_some());
    }
}

#[tokio::test]
async fn runwayml_defaults_the_ratio_and_takes_object_outputs() {
    let rig = RunwayRig::new("gemini_2.5_flash").await;
    rig.submitted("task-1");
    rig.task(json!({"status": "SUCCEEDED", "output": [{"url": "https://cdn.test/a.png"}]}));
    let (response, _) = rig
        .generate(json!({"model": "m", "prompt": "a cat"}))
        .await
        .unwrap();
    assert_eq!(
        response.data[0].url.as_deref(),
        Some("https://cdn.test/a.png")
    );
    assert_eq!(
        rig.server.requests()[0].json(),
        json!({"model": "gemini_2.5_flash", "promptText": "a cat", "ratio": "1920:1080"})
    );
}

#[tokio::test]
async fn runwayml_never_polls_for_a_task_id_that_is_not_a_plain_token() {
    let long = "a".repeat(129);
    for id in ["", "../tasks", "a/b", "a?b", "a b", long.as_str()] {
        let rig = RunwayRig::new("gen4_image").await;
        rig.submitted(id);
        let error = rig
            .generate(json!({"model": "m", "prompt": "a cat"}))
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{id}"
        );
        assert_eq!(rig.server.requests().len(), 1, "{id}");
    }
}

#[tokio::test]
async fn runwayml_fails_closed_on_every_task_answer_but_a_good_success() {
    for answer in [
        json!({"status": "FAILED", "failure": "bad"}),
        json!({"status": "CANCELLED"}),
        json!({"status": "MYSTERY"}),
        json!({"status": "SUCCEEDED"}),
        json!({"status": "SUCCEEDED", "output": []}),
        json!({"status": "SUCCEEDED", "output": ["http://plain.test/a.png"]}),
        json!({"status": "SUCCEEDED", "output": [3]}),
        json!({"status": "SUCCEEDED", "output": [{"b64_json": "AAAA"}]}),
    ] {
        let rig = RunwayRig::new("gen4_image").await;
        rig.submitted("task-1");
        rig.task(answer.clone());
        let error = rig
            .generate(json!({"model": "m", "prompt": "a cat"}))
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{answer}"
        );
        assert_eq!(rig.server.requests().len(), 2, "{answer}");
    }
}

#[tokio::test]
async fn runwayml_more_images_than_asked_fail_closed() {
    let rig = RunwayRig::new("gen4_image").await;
    rig.submitted("task-1");
    rig.task(json!({"status": "SUCCEEDED", "output": ["https://cdn.test/a.png", "https://cdn.test/b.png"]}));
    let error = rig
        .generate(json!({"model": "m", "prompt": "a cat"}))
        .await
        .unwrap_err();
    assert!(error.sent);
}

#[tokio::test]
async fn runwayml_refuses_what_its_wire_cannot_carry_before_sending() {
    let refused = [
        ("gen4_image", json!({"n": 2})),
        ("gen4_image", json!({"stream": true})),
        ("gen4_image", json!({"response_format": "b64_json"})),
        ("gen4_image", json!({"quality": "hd"})),
        ("gen4_image", json!({"size": "512x512"})),
        ("gen4_image", json!({"output_format": "png"})),
        ("gen4_image", json!({"seed": "4"})),
        ("gen4_image", json!({"referenceImages": []})),
        ("gen4_image_turbo", json!({})),
        ("gen3a_turbo", json!({})),
    ];
    for (model, extra) in refused {
        let rig = RunwayRig::new(model).await;
        let mut request = json!({"model": "m", "prompt": "a cat"});
        request
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let error = rig.generate(request.clone()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{model} {request}"
        );
        assert!(rig.server.requests().is_empty(), "{model} {request}");
    }
}

fn audio_part(field: &str, data: &'static [u8]) -> UploadPart {
    UploadPart {
        field: field.to_owned(),
        filename: Some("clip.wav".to_owned()),
        content_type: Some("audio/wav".to_owned()),
        body: futures_util::stream::once(std::future::ready(Ok(Bytes::from_static(data)))).boxed(),
    }
}

fn transcription_of(extra: Value, parts: Vec<UploadPart>) -> Upload<audio::TranscriptionRequest> {
    let mut fields = json!({"model": "client"});
    fields
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    Upload {
        fields: serde_json::from_value(fields).unwrap(),
        files: parts,
    }
}

fn seconds_of(usage: &Usage) -> Decimal {
    usage
        .service
        .get(&ServiceUnit::AudioInSeconds)
        .unwrap()
        .value()
}

struct DeepgramRig {
    server: RecordingServer,
    target: Target,
    adapter: CompatAdapter,
    creds: ResolvedCredentials,
}

impl DeepgramRig {
    async fn new(model: &str) -> DeepgramRig {
        let server = RecordingServer::start().await.unwrap();
        let adapter = adapter(spec_text("deepgram"));
        let creds = adapter
            .credentials_for(None, &SecretValue::new(SECRET))
            .unwrap();
        DeepgramRig {
            target: Target::new("deepgram", &server.base_url(), model),
            server,
            adapter,
            creds,
        }
    }

    fn answer(&self, body: Value) {
        self.server.queue(Reply::json(200, &body));
    }

    async fn transcribe(
        &self,
        extra: Value,
        parts: Vec<UploadPart>,
    ) -> Result<(audio::TranscriptionResponse, Usage), UpstreamError> {
        let span = tracing::Span::none();
        let view = self.target.view();
        match self
            .adapter
            .transcribe(call(
                transcription_of(extra, parts),
                &view,
                &self.creds,
                &span,
            ))
            .await?
        {
            Outcome::Complete(response, usage) => Ok((response, usage)),
            Outcome::Stream(_) => panic!("a response, not a stream"),
        }
    }
}

fn deepgram_answer() -> Value {
    json!({
        "metadata": {"duration": 12.5, "channels": 1},
        "results": {"channels": [{
            "alternatives": [{
                "transcript": "hello world",
                "confidence": 0.99,
                "words": [
                    {"word": "hello", "start": 0.1, "end": 0.5, "confidence": 0.9},
                    {"word": "world", "start": 0.6, "end": 1.0, "confidence": 0.9}
                ]
            }]
        }]}
    })
}

#[tokio::test]
async fn deepgram_sends_the_audio_as_the_body_with_model_and_language_in_the_query() {
    let rig = DeepgramRig::new("nova-3").await;
    rig.answer(deepgram_answer());
    let (response, usage) = rig
        .transcribe(
            json!({"language": "en-US"}),
            vec![audio_part("file", b"RIFFaudio")],
        )
        .await
        .unwrap();
    assert_eq!(response.text, "hello world");
    assert_eq!(response.duration, Some(12.5));
    assert_eq!(seconds_of(&usage), Decimal::new(125, 1));
    let words: Value = serde_json::from_str(response.words.as_ref().unwrap().get()).unwrap();
    assert_eq!(
        words,
        json!([
            {"word": "hello", "start": 0.1, "end": 0.5},
            {"word": "world", "start": 0.6, "end": 1.0}
        ])
    );
    assert_eq!(response.extra.get("task"), Some(&json!("transcribe")));
    assert_eq!(response.extra.get("language"), None);
    let sent = rig.server.requests();
    assert_eq!(sent.len(), 1);
    assert_eq!(
        (sent[0].method.as_str(), sent[0].path.as_str()),
        ("POST", "/listen")
    );
    assert_eq!(
        sent[0].query.as_deref(),
        Some("model=nova-3&language=en-US")
    );
    assert_eq!(&sent[0].body[..], b"RIFFaudio");
    assert_eq!(
        sent[0].header("authorization"),
        Some(format!("Token {SECRET}").as_str())
    );
    assert_eq!(
        sent[0].header("content-type"),
        Some("application/octet-stream")
    );
}

#[tokio::test]
async fn deepgram_takes_the_detected_language_and_omits_the_language_query_when_none_is_asked() {
    let rig = DeepgramRig::new("nova-2").await;
    let mut answer = deepgram_answer();
    answer["results"]["channels"][0]["detected_language"] = json!("fr");
    rig.answer(answer);
    let (response, _) = rig
        .transcribe(json!({}), vec![audio_part("file", b"a")])
        .await
        .unwrap();
    assert_eq!(response.extra.get("language"), Some(&json!("fr")));
    assert_eq!(
        rig.server.requests()[0].query.as_deref(),
        Some("model=nova-2")
    );
}

#[tokio::test]
async fn deepgram_refuses_what_its_wire_cannot_carry_before_sending() {
    let refused = [
        json!({"prompt": "names"}),
        json!({"temperature": 0.2}),
        json!({"stream": true}),
        json!({"response_format": "text"}),
        json!({"response_format": "srt"}),
        json!({"include": ["logprobs"]}),
        json!({"timestamp_granularities": ["word"]}),
        json!({"chunking_strategy": "auto"}),
        json!({"known_speaker_names": ["a"]}),
        json!({"diarize": true}),
        json!({"language": "en&diarize=true"}),
        json!({"language": ""}),
    ];
    for extra in refused {
        let rig = DeepgramRig::new("nova-3").await;
        let error = rig
            .transcribe(extra.clone(), vec![audio_part("file", b"a")])
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{extra}"
        );
        assert!(rig.server.requests().is_empty(), "{extra}");
    }
    let long = "m".repeat(65);
    for model in ["", "nova 3", "nova-3&diarize=true", long.as_str()] {
        let rig = DeepgramRig::new(model).await;
        let error = rig
            .transcribe(json!({}), vec![audio_part("file", b"a")])
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{model}"
        );
        assert!(rig.server.requests().is_empty(), "{model}");
    }
}

#[tokio::test]
async fn deepgram_takes_exactly_one_audio_file_named_file() {
    let cases: [Vec<UploadPart>; 3] = [
        Vec::new(),
        vec![audio_part("file", b"a"), audio_part("file", b"b")],
        vec![audio_part("audio", b"a")],
    ];
    for parts in cases {
        let rig = DeepgramRig::new("nova-3").await;
        let error = rig.transcribe(json!({}), parts).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false)
        );
        assert!(rig.server.requests().is_empty());
    }
}

#[tokio::test]
async fn deepgram_fails_closed_on_an_answer_it_cannot_read_a_duration_from() {
    let mut no_duration = deepgram_answer();
    no_duration["metadata"] = json!({});
    let mut negative = deepgram_answer();
    negative["metadata"]["duration"] = json!(-1.0);
    for answer in [
        json!({}),
        json!({"metadata": {"duration": 1.0}, "results": {"channels": []}}),
        json!({"metadata": {"duration": 1.0}, "results": {"channels": [{"alternatives": []}]}}),
        json!({"metadata": {"duration": 1.0}, "results": {"channels": [{"alternatives": [{}]}]}}),
        no_duration,
        negative,
    ] {
        let rig = DeepgramRig::new("nova-3").await;
        rig.answer(answer.clone());
        let error = rig
            .transcribe(json!({}), vec![audio_part("file", b"a")])
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{answer}"
        );
    }
}

struct ElevenRig {
    server: RecordingServer,
    target: Target,
    adapter: CompatAdapter,
    creds: ResolvedCredentials,
}

impl ElevenRig {
    async fn new(model: &str) -> ElevenRig {
        let server = RecordingServer::start().await.unwrap();
        let adapter = adapter(spec_text("elevenlabs"));
        let creds = adapter
            .credentials_for(None, &SecretValue::new(SECRET))
            .unwrap();
        ElevenRig {
            target: Target::new("elevenlabs", &server.base_url(), model),
            server,
            adapter,
            creds,
        }
    }

    async fn speak(&self, extra: Value) -> Result<(Bytes, Usage), UpstreamError> {
        let mut fields = json!({"model": "client", "input": "hello", "voice": "alloy"});
        fields
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let request: audio::SpeechRequest = serde_json::from_value(fields).unwrap();
        let span = tracing::Span::none();
        let view = self.target.view();
        match self
            .adapter
            .speech(call(request, &view, &self.creds, &span))
            .await?
        {
            Outcome::Complete(audio, usage) => Ok((audio, usage)),
            Outcome::Stream(_) => panic!("audio, not a stream"),
        }
    }

    async fn transcribe(
        &self,
        extra: Value,
    ) -> Result<(audio::TranscriptionResponse, Usage), UpstreamError> {
        let span = tracing::Span::none();
        let view = self.target.view();
        match self
            .adapter
            .transcribe(call(
                transcription_of(extra, vec![audio_part("file", b"RIFFaudio")]),
                &view,
                &self.creds,
                &span,
            ))
            .await?
        {
            Outcome::Complete(response, usage) => Ok((response, usage)),
            Outcome::Stream(_) => panic!("a response, not a stream"),
        }
    }
}

const RACHEL: &str = "21m00Tcm4TlvDq8ikWAM";

#[tokio::test]
async fn elevenlabs_speech_posts_the_text_below_the_voice_with_the_output_format() {
    let rig = ElevenRig::new("eleven_multilingual_v2").await;
    rig.server.queue(Reply::bytes("audio/mpeg", b"\xff\xfbID3"));
    let (audio, _) = rig
        .speak(json!({
            "response_format": "wav", "speed": 1.1, "seed": 7,
            "voice_settings": {"stability": 0.5}, "language_code": "en",
            "previous_text": "before", "next_text": "after",
            "apply_text_normalization": "auto"
        }))
        .await
        .unwrap();
    assert_eq!(audio.as_ref(), b"\xff\xfbID3");
    let sent = rig.server.requests();
    assert_eq!(sent.len(), 1);
    assert_eq!(
        (sent[0].method.as_str(), sent[0].path.as_str()),
        ("POST", format!("/v1/text-to-speech/{RACHEL}").as_str())
    );
    assert_eq!(sent[0].query.as_deref(), Some("output_format=wav_24000"));
    assert_eq!(
        sent[0].json(),
        json!({
            "text": "hello", "model_id": "eleven_multilingual_v2", "seed": 7,
            "voice_settings": {"stability": 0.5, "speed": 1.1}, "language_code": "en",
            "previous_text": "before", "next_text": "after",
            "apply_text_normalization": "auto"
        })
    );
    assert_eq!(sent[0].header("xi-api-key"), Some(SECRET));
    assert_eq!(sent[0].header("authorization"), None);
}

#[tokio::test]
async fn elevenlabs_speech_resolves_the_voice_and_the_output_format() {
    let voices = [
        (json!("alloy"), RACHEL),
        (json!(" Alloy "), RACHEL),
        (json!("verse"), "CYw3kZ02Hs0563khs1Fj"),
        (json!("abcDEF_123-x"), "abcDEF_123-x"),
        (json!({"voice_id": "v1"}), "v1"),
        (json!({"id": "v2"}), "v2"),
        (json!({"name": "v3"}), "v3"),
    ];
    for (voice, id) in voices {
        let rig = ElevenRig::new("m").await;
        rig.server.queue(Reply::bytes("audio/mpeg", b"a"));
        rig.speak(json!({"voice": voice})).await.unwrap();
        assert_eq!(
            rig.server.requests()[0].path,
            format!("/v1/text-to-speech/{id}"),
            "{voice}"
        );
    }
    let formats = [
        (None, None),
        (Some("mp3"), Some("output_format=mp3_44100_128")),
        (Some("pcm"), Some("output_format=pcm_24000")),
        (Some("opus"), Some("output_format=opus_48000_128")),
        (Some("mp3_22050_32"), Some("output_format=mp3_22050_32")),
        (Some("ulaw_8000"), Some("output_format=ulaw_8000")),
    ];
    for (format, query) in formats {
        let rig = ElevenRig::new("m").await;
        rig.server.queue(Reply::bytes("audio/mpeg", b"a"));
        let extra = format.map_or(json!({}), |format| json!({"response_format": format}));
        rig.speak(extra).await.unwrap();
        assert_eq!(
            rig.server.requests()[0].query.as_deref(),
            query,
            "{format:?}"
        );
    }
}

#[tokio::test]
async fn elevenlabs_speech_refuses_what_its_wire_cannot_carry_before_sending() {
    let refused = [
        json!({"instructions": "cheerful"}),
        json!({"stream_format": "sse"}),
        json!({"speed": 0.5}),
        json!({"speed": 2.0}),
        json!({"speed": 1.0, "voice_settings": {"speed": 1.1}}),
        json!({"speed": 1.0, "voice_settings": [1]}),
        json!({"voice": "../x"}),
        json!({"voice": "a/b"}),
        json!({"voice": ""}),
        json!({"voice": {}}),
        json!({"voice": 3}),
        json!({"voice": "a".repeat(65)}),
        json!({"response_format": "aac"}),
        json!({"response_format": "flac"}),
        json!({"response_format": "mp3_44100_128&x=1"}),
        json!({"response_format": "mp3_"}),
        json!({"stability": 0.5}),
        json!({"seed": "1"}),
        json!({"apply_text_normalization": "maybe"}),
        json!({"language_code": "en/x"}),
        json!({"voice_settings": [1]}),
        json!({"previous_text": 3}),
    ];
    for extra in refused {
        let rig = ElevenRig::new("m").await;
        let error = rig.speak(extra.clone()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{extra}"
        );
        assert!(rig.server.requests().is_empty(), "{extra}");
    }
}

#[tokio::test]
async fn elevenlabs_speech_fails_closed_on_an_empty_answer() {
    let rig = ElevenRig::new("m").await;
    rig.server.queue(Reply::bytes("audio/mpeg", b""));
    let error = rig.speak(json!({})).await.unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
}

#[tokio::test]
async fn elevenlabs_transcription_posts_a_form_with_model_id_and_language_code() {
    let rig = ElevenRig::new("scribe_v1").await;
    rig.server.queue(Reply::json(
        200,
        &json!({
            "language_code": "eng", "language_probability": 0.9, "text": "hi there",
            "words": [
                {"text": "hi", "start": 0.0, "end": 0.4, "type": "word"},
                {"text": " ", "start": 0.4, "end": 0.5, "type": "spacing"},
                {"text": "there", "start": 0.5, "end": 0.9, "type": "word"},
                {"text": "(laughs)", "type": "audio_event"}
            ]
        }),
    ));
    let (response, usage) = rig
        .transcribe(json!({"language": "en", "temperature": 0.5}))
        .await
        .unwrap();
    assert_eq!(response.text, "hi there");
    assert_eq!(response.extra.get("language"), Some(&json!("eng")));
    assert_eq!(response.extra.get("task"), Some(&json!("transcribe")));
    let words: Value = serde_json::from_str(response.words.as_ref().unwrap().get()).unwrap();
    assert_eq!(
        words,
        json!([
            {"word": "hi", "start": 0.0, "end": 0.4},
            {"word": "there", "start": 0.5, "end": 0.9}
        ])
    );
    assert!(!usage.service.contains_key(&ServiceUnit::AudioInSeconds));
    let sent = rig.server.requests();
    assert_eq!(sent[0].path, "/v1/speech-to-text");
    assert_eq!(sent[0].header("xi-api-key"), Some(SECRET));
    assert!(
        sent[0]
            .header("content-type")
            .is_some_and(|ct| ct.starts_with("multipart/form-data; boundary="))
    );
    let body = sent[0].text();
    for expected in [
        "name=\"model_id\"\r\n\r\nscribe_v1\r\n",
        "name=\"language_code\"\r\n\r\nen\r\n",
        "name=\"temperature\"\r\n\r\n0.5\r\n",
        "name=\"file\"; filename=\"clip.wav\"",
    ] {
        assert!(body.contains(expected), "{expected}");
    }
    assert!(!body.contains("name=\"model\"\r\n"), "{body}");
    assert!(!body.contains("name=\"language\"\r\n"), "{body}");
}

#[tokio::test]
async fn elevenlabs_transcription_refuses_what_its_wire_cannot_carry_before_sending() {
    let refused = [
        json!({"prompt": "names"}),
        json!({"stream": true}),
        json!({"response_format": "text"}),
        json!({"include": ["logprobs"]}),
        json!({"timestamp_granularities": ["word"]}),
        json!({"chunking_strategy": "auto"}),
        json!({"known_speaker_names": ["a"]}),
        json!({"diarize": true}),
        json!({"temperature": 2.5}),
        json!({"temperature": -0.1}),
        json!({"language": "en&x=1"}),
        json!({"language": ""}),
    ];
    for extra in refused {
        let rig = ElevenRig::new("scribe_v1").await;
        let error = rig.transcribe(extra.clone()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{extra}"
        );
        assert!(rig.server.requests().is_empty(), "{extra}");
    }
}

#[tokio::test]
async fn elevenlabs_transcription_fails_closed_on_an_unreadable_answer() {
    for answer in [
        json!({}),
        json!({"text": 3}),
        json!({"text": "a", "words": [{"type": "word", "text": "a"}]}),
        json!({"text": "a", "words": [{"type": "word", "start": 0.0, "end": 1.0}]}),
    ] {
        let rig = ElevenRig::new("scribe_v1").await;
        rig.server.queue(Reply::json(200, &answer));
        let error = rig.transcribe(json!({})).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{answer}"
        );
    }
}

struct AzureRig {
    server: RecordingServer,
    target: Target,
    adapter: CompatAdapter,
    creds: ResolvedCredentials,
}

impl AzureRig {
    async fn new() -> AzureRig {
        let server = RecordingServer::start().await.unwrap();
        let adapter = adapter(spec_text("azure_speech"));
        let creds = adapter
            .credentials_for(None, &SecretValue::new(SECRET))
            .unwrap();
        AzureRig {
            target: Target::new("azure_speech", &server.base_url(), "neural"),
            server,
            adapter,
            creds,
        }
    }

    async fn speak(&self, extra: Value) -> Result<(Bytes, Usage), UpstreamError> {
        let mut fields = json!({"model": "client", "input": "hello", "voice": "alloy"});
        fields
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let request: audio::SpeechRequest = serde_json::from_value(fields).unwrap();
        let span = tracing::Span::none();
        let view = self.target.view();
        match self
            .adapter
            .speech(call(request, &view, &self.creds, &span))
            .await?
        {
            Outcome::Complete(audio, usage) => Ok((audio, usage)),
            Outcome::Stream(_) => panic!("audio, not a stream"),
        }
    }
}

fn ssml(voice: &str, rate: &str, text: &str) -> String {
    format!(
        "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'><voice name='{voice}'><prosody rate='{rate}'>{text}</prosody></voice></speak>"
    )
}

#[tokio::test]
async fn azure_speech_posts_escaped_ssml_with_the_output_format_header() {
    let rig = AzureRig::new().await;
    rig.server.queue(Reply::bytes("audio/mpeg", b"ID3"));
    let (audio, _) = rig
        .speak(json!({"input": "a<b & \"c\" 'd'>", "speed": 1.5}))
        .await
        .unwrap();
    assert_eq!(audio.as_ref(), b"ID3");
    let sent = rig.server.requests();
    assert_eq!(sent.len(), 1);
    assert_eq!(
        (sent[0].method.as_str(), sent[0].path.as_str()),
        ("POST", "/cognitiveservices/v1")
    );
    assert_eq!(
        sent[0].text(),
        ssml(
            "en-US-JennyNeural",
            "+50%",
            "a&lt;b &amp; &quot;c&quot; &apos;d&apos;&gt;"
        )
    );
    assert_eq!(sent[0].header("content-type"), Some("application/ssml+xml"));
    assert_eq!(
        sent[0].header("x-microsoft-outputformat"),
        Some("audio-24khz-48kbitrate-mono-mp3")
    );
    assert_eq!(sent[0].header("ocp-apim-subscription-key"), Some(SECRET));
    assert_eq!(sent[0].header("authorization"), None);
}

#[tokio::test]
async fn azure_speech_resolves_voice_format_and_rate() {
    let cases = [
        (
            json!({}),
            "en-US-JennyNeural",
            "audio-24khz-48kbitrate-mono-mp3",
            "+0%",
        ),
        (
            json!({"voice": "shimmer"}),
            "en-US-AriaNeural",
            "audio-24khz-48kbitrate-mono-mp3",
            "+0%",
        ),
        (
            json!({"voice": "en-US-AvaMultilingualNeural", "response_format": "wav", "speed": 0.5}),
            "en-US-AvaMultilingualNeural",
            "riff-24khz-16bit-mono-pcm",
            "-50%",
        ),
        (
            json!({"response_format": "pcm", "speed": 1.1}),
            "en-US-JennyNeural",
            "raw-24khz-16bit-mono-pcm",
            "+10%",
        ),
        (
            json!({"response_format": "opus", "speed": 3.0}),
            "en-US-JennyNeural",
            "ogg-48khz-16bit-mono-opus",
            "+200%",
        ),
        (
            json!({"response_format": "audio-16khz-128kbitrate-mono-mp3"}),
            "en-US-JennyNeural",
            "audio-16khz-128kbitrate-mono-mp3",
            "+0%",
        ),
    ];
    for (extra, voice, format, rate) in cases {
        let rig = AzureRig::new().await;
        rig.server.queue(Reply::bytes("audio/mpeg", b"a"));
        rig.speak(extra.clone()).await.unwrap();
        let sent = &rig.server.requests()[0];
        assert_eq!(sent.text(), ssml(voice, rate, "hello"), "{extra}");
        assert_eq!(
            sent.header("x-microsoft-outputformat"),
            Some(format),
            "{extra}"
        );
    }
}

#[tokio::test]
async fn azure_speech_refuses_what_its_wire_cannot_carry_before_sending() {
    let refused = [
        json!({"instructions": "cheerful"}),
        json!({"stream_format": "sse"}),
        json!({"style": "cheerful"}),
        json!({"input": "<speak>hi</speak>"}),
        json!({"input": "x <speak version='1.0'>"}),
        json!({"voice": "a'b"}),
        json!({"voice": "a b"}),
        json!({"voice": ""}),
        json!({"voice": 3}),
        json!({"voice": {"name": "x"}}),
        json!({"voice": "a".repeat(65)}),
        json!({"response_format": "aac"}),
        json!({"response_format": "flac"}),
        json!({"response_format": "audio-x'y"}),
        json!({"response_format": "mp3-24khz"}),
        json!({"speed": 0.4}),
        json!({"speed": 3.5}),
    ];
    for extra in refused {
        let rig = AzureRig::new().await;
        let error = rig.speak(extra.clone()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{extra}"
        );
        assert!(rig.server.requests().is_empty(), "{extra}");
    }
}

#[tokio::test]
async fn azure_speech_fails_closed_on_an_empty_answer() {
    let rig = AzureRig::new().await;
    rig.server.queue(Reply::bytes("audio/mpeg", b""));
    let error = rig.speak(json!({})).await.unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
}

struct TopazRig {
    server: RecordingServer,
    target: Target,
    adapter: CompatAdapter,
    creds: ResolvedCredentials,
}

impl TopazRig {
    async fn new() -> TopazRig {
        let server = RecordingServer::start().await.unwrap();
        let adapter = adapter(spec_text("topaz"));
        let creds = adapter
            .credentials_for(None, &SecretValue::new(SECRET))
            .unwrap();
        TopazRig {
            target: Target::new("topaz", &server.base_url(), "Standard V2"),
            server,
            adapter,
            creds,
        }
    }

    async fn vary(&self, extra: Value) -> Result<(images::Response, Usage), UpstreamError> {
        let mut fields = json!({"model": "client"});
        fields
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let upload = Upload {
            fields: serde_json::from_value::<images::VariationRequest>(fields).unwrap(),
            files: vec![UploadPart {
                field: "image".to_owned(),
                filename: Some("a.png".to_owned()),
                content_type: Some("image/png".to_owned()),
                body: futures_util::stream::once(std::future::ready(Ok(Bytes::from_static(
                    b"source",
                ))))
                .boxed(),
            }],
        };
        let span = tracing::Span::none();
        let view = self.target.view();
        self.adapter
            .variation(call(upload, &view, &self.creds, &span))
            .await
    }
}

const PNG_HEAD: &[u8] = b"\x89PNG\r\n\x1a\n";

#[tokio::test]
async fn topaz_variation_posts_a_form_and_answers_the_image_as_b64_json() {
    use base64::Engine;
    let rig = TopazRig::new().await;
    let image = [PNG_HEAD, b"pixels"].concat();
    rig.server.queue(Reply::bytes("image/png", &image));
    let (response, usage) = rig
        .vary(json!({
            "size": "2048x1024", "response_format": "b64_json", "n": 1,
            "user": "u-1", "output_format": "png"
        }))
        .await
        .unwrap();
    assert_eq!(response.data.len(), 1);
    let encoded = response.data[0].b64_json.as_ref().unwrap();
    assert_eq!(
        base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .unwrap(),
        image
    );
    assert!(response.data[0].url.is_none());
    assert!(response.created.is_some_and(|created| created > 0));
    assert_eq!(
        usage
            .service
            .get(&ServiceUnit::ImageInCount)
            .map(|quantity| quantity.value()),
        Some(Decimal::ONE)
    );
    let sent = rig.server.requests();
    assert_eq!(sent.len(), 1);
    assert_eq!(
        (sent[0].method.as_str(), sent[0].path.as_str()),
        ("POST", "/image/v1/enhance")
    );
    assert_eq!(sent[0].header("x-api-key"), Some(SECRET));
    assert_eq!(sent[0].header("authorization"), None);
    assert_eq!(sent[0].header("accept"), Some("*/*"));
    assert!(
        sent[0]
            .header("content-type")
            .is_some_and(|ct| ct.starts_with("multipart/form-data; boundary="))
    );
    let body = sent[0].text();
    for expected in [
        "name=\"output_width\"\r\n\r\n2048\r\n",
        "name=\"output_height\"\r\n\r\n1024\r\n",
        "name=\"output_format\"\r\n\r\npng\r\n",
        "name=\"image\"; filename=\"a.png\"",
    ] {
        assert!(body.contains(expected), "{expected}");
    }
    for absent in [
        "name=\"model\"",
        "name=\"size\"",
        "name=\"response_format\"",
        "name=\"user\"",
        "name=\"n\"",
    ] {
        assert!(!body.contains(absent), "{absent}");
    }
}

#[tokio::test]
async fn topaz_variation_sends_no_text_field_when_none_is_asked() {
    let rig = TopazRig::new().await;
    rig.server
        .queue(Reply::bytes("image/jpeg", b"\xff\xd8\xff\xe0jfif"));
    rig.vary(json!({})).await.unwrap();
    let body = rig.server.requests()[0].text();
    assert!(!body.contains("name=\"output_"), "{body}");
}

#[tokio::test]
async fn topaz_variation_refuses_what_its_form_cannot_carry_before_sending() {
    let refused = [
        json!({"n": 2}),
        json!({"n": 0}),
        json!({"response_format": "url"}),
        json!({"size": "1024"}),
        json!({"size": "x1024"}),
        json!({"size": "1024x"}),
        json!({"size": "0x512"}),
        json!({"size": "512x0"}),
        json!({"size": "32769x512"}),
        json!({"size": "512x32769"}),
        json!({"size": "123456x1"}),
        json!({"size": "+5x5"}),
        json!({"size": "5x5x5"}),
        json!({"size": "ax5"}),
        json!({"output_format": "tiff"}),
        json!({"output_format": 3}),
        json!({"output_format": "png", "face_enhancement": true}),
        json!({"scale": 2}),
    ];
    for extra in refused {
        let rig = TopazRig::new().await;
        let error = rig.vary(extra.clone()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{extra}"
        );
        assert!(rig.server.requests().is_empty(), "{extra}");
    }
}

#[tokio::test]
async fn topaz_variation_accepts_the_largest_side_and_both_vendor_formats() {
    for (extra, field) in [
        (
            json!({"size": "32768x1"}),
            "name=\"output_width\"\r\n\r\n32768\r\n",
        ),
        (
            json!({"size": "1x32768"}),
            "name=\"output_height\"\r\n\r\n32768\r\n",
        ),
        (
            json!({"output_format": "jpg"}),
            "name=\"output_format\"\r\n\r\njpg\r\n",
        ),
        (
            json!({"output_format": "jpeg"}),
            "name=\"output_format\"\r\n\r\njpeg\r\n",
        ),
    ] {
        let rig = TopazRig::new().await;
        rig.server.queue(Reply::bytes("image/png", PNG_HEAD));
        rig.vary(extra.clone()).await.unwrap();
        assert!(rig.server.requests()[0].text().contains(field), "{extra}");
    }
}

#[tokio::test]
async fn topaz_variation_fails_closed_on_an_answer_that_is_not_a_bounded_image() {
    let oversized = [PNG_HEAD, &vec![0u8; 32 * 1024 * 1024]].concat();
    let answers: [(&str, Vec<u8>); 4] = [
        ("application/json", br#"{"error":"quota"}"#.to_vec()),
        ("image/png", Vec::new()),
        ("image/png", b"GIF89a".to_vec()),
        ("image/png", oversized),
    ];
    for (kind, answer) in answers {
        let rig = TopazRig::new().await;
        rig.server.queue(Reply::bytes(kind, &answer));
        let error = rig.vary(json!({})).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{kind} {}",
            answer.len()
        );
    }
}

#[tokio::test]
async fn topaz_variation_answers_exactly_the_size_limit() {
    let rig = TopazRig::new().await;
    let image = [PNG_HEAD, &vec![0u8; 32 * 1024 * 1024 - PNG_HEAD.len()]].concat();
    rig.server.queue(Reply::bytes("image/png", &image));
    let (response, _) = rig.vary(json!({})).await.unwrap();
    assert_eq!(response.data.len(), 1);
}

struct StabilityRig {
    server: RecordingServer,
    target: Target,
    adapter: CompatAdapter,
    creds: ResolvedCredentials,
}

impl StabilityRig {
    async fn new(model: &str) -> StabilityRig {
        let server = RecordingServer::start().await.unwrap();
        let adapter = adapter(spec_text("stability"));
        let creds = adapter
            .credentials_for(None, &SecretValue::new(SECRET))
            .unwrap();
        StabilityRig {
            target: Target::new("stability", &server.base_url(), model),
            server,
            adapter,
            creds,
        }
    }

    fn answer(&self, body: Value) {
        self.server.queue(Reply::json(200, &body));
    }

    fn answer_image(&self, bytes: &[u8]) {
        use base64::Engine;
        self.answer(json!({
            "image": base64::engine::general_purpose::STANDARD.encode(bytes),
            "finish_reason": "SUCCESS",
            "seed": 7
        }));
    }

    async fn generate(&self, extra: Value) -> Result<(images::Response, Usage), UpstreamError> {
        let mut fields = json!({"model": "client", "prompt": "a cat"});
        fields
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let request: images::GenerateRequest = serde_json::from_value(fields).unwrap();
        let span = tracing::Span::none();
        let view = self.target.view();
        match self
            .adapter
            .generate(call(request, &view, &self.creds, &span))
            .await?
        {
            Outcome::Complete(response, usage) => Ok((response, usage)),
            Outcome::Stream(_) => panic!("a response, not a stream"),
        }
    }
}

#[tokio::test]
async fn stability_generate_posts_text_fields_and_answers_the_image() {
    use base64::Engine;
    let rig = StabilityRig::new("stable-image-ultra").await;
    let image = [PNG_HEAD, b"pixels"].concat();
    rig.answer_image(&image);
    let (response, usage) = rig
        .generate(json!({
            "size": "1792x1024", "response_format": "b64_json", "n": 1, "output_format": "webp",
            "negative_prompt": "blur", "seed": 4294967294u64, "style_preset": "anime"
        }))
        .await
        .unwrap();
    assert_eq!(response.data.len(), 1);
    assert_eq!(
        base64::engine::general_purpose::STANDARD
            .decode(response.data[0].b64_json.as_ref().unwrap())
            .unwrap(),
        image
    );
    assert!(
        usage
            .service
            .values()
            .any(|quantity| quantity.value() == Decimal::ONE)
    );
    let sent = rig.server.requests();
    assert_eq!(sent.len(), 1);
    assert_eq!(
        (sent[0].method.as_str(), sent[0].path.as_str()),
        ("POST", "/v2beta/stable-image/generate/ultra")
    );
    assert_eq!(
        sent[0].header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    assert_eq!(sent[0].header("accept"), Some("application/json"));
    assert!(
        sent[0]
            .header("content-type")
            .is_some_and(|ct| ct.starts_with("multipart/form-data; boundary="))
    );
    let body = sent[0].text();
    for expected in [
        "name=\"prompt\"\r\n\r\na cat\r\n",
        "name=\"output_format\"\r\n\r\nwebp\r\n",
        "name=\"aspect_ratio\"\r\n\r\n16:9\r\n",
        "name=\"negative_prompt\"\r\n\r\nblur\r\n",
        "name=\"seed\"\r\n\r\n4294967294\r\n",
        "name=\"style_preset\"\r\n\r\nanime\r\n",
    ] {
        assert!(body.contains(expected), "{expected}");
    }
    for absent in [
        "name=\"model\"",
        "name=\"size\"",
        "name=\"n\"",
        "name=\"response_format\"",
    ] {
        assert!(!body.contains(absent), "{absent}");
    }
}

#[tokio::test]
async fn stability_generate_routes_each_model_to_its_endpoint() {
    let cases = [
        ("sd3", "sd3", None),
        ("SD3", "sd3", None),
        ("sd3.5-large", "sd3", Some("sd3.5-large")),
        ("sd3.5-large-turbo", "sd3", Some("sd3.5-large-turbo")),
        ("sd3.5-medium", "sd3", Some("sd3.5-medium")),
        ("sd3-large", "sd3", Some("sd3-large")),
        ("sd3-large-turbo", "sd3", Some("sd3-large-turbo")),
        ("sd3-medium", "sd3", Some("sd3-medium")),
        ("stable-image-ultra", "ultra", None),
        ("stable-image-core", "core", None),
    ];
    for (model, endpoint, named) in cases {
        let rig = StabilityRig::new(model).await;
        rig.answer_image(PNG_HEAD);
        rig.generate(json!({})).await.unwrap();
        let sent = rig.server.requests();
        assert_eq!(
            sent[0].path,
            format!("/v2beta/stable-image/generate/{endpoint}"),
            "{model}"
        );
        let body = sent[0].text();
        match named {
            Some(name) => assert!(
                body.contains(&format!("name=\"model\"\r\n\r\n{name}\r\n")),
                "{model}"
            ),
            None => assert!(!body.contains("name=\"model\""), "{model}"),
        }
        assert!(
            body.contains("name=\"output_format\"\r\n\r\npng\r\n"),
            "{model}"
        );
    }
}

#[tokio::test]
async fn stability_generate_refuses_what_its_form_cannot_carry_before_sending() {
    let refused: [(&str, Value); 22] = [
        ("stable-image-core", json!({"n": 2})),
        ("stable-image-core", json!({"stream": true})),
        ("stable-image-core", json!({"response_format": "url"})),
        ("stable-image-core", json!({"size": "1536x1024"})),
        ("stable-image-core", json!({"size": "auto"})),
        (
            "stable-image-core",
            json!({"size": "1024x1024", "aspect_ratio": "1:1"}),
        ),
        ("stable-image-core", json!({"aspect_ratio": "7:3"})),
        ("stable-image-core", json!({"aspect_ratio": 1})),
        ("stable-image-core", json!({"output_format": "gif"})),
        ("stable-image-core", json!({"seed": 4294967295u64})),
        ("stable-image-core", json!({"seed": -1})),
        ("stable-image-core", json!({"seed": "1"})),
        ("stable-image-core", json!({"style_preset": "Anime"})),
        ("stable-image-core", json!({"style_preset": ""})),
        ("stable-image-core", json!({"negative_prompt": 3})),
        (
            "stable-image-core",
            json!({"negative_prompt": "x".repeat(10_001)}),
        ),
        ("stable-image-core", json!({"quality": "hd"})),
        ("stable-image-core", json!({"mode": "image-to-image"})),
        ("stable-image-core", json!({"strength": 0.5})),
        ("stability-unknown", json!({})),
        ("sd3.5-large-x", json!({})),
        ("stable-image-core-v2", json!({})),
    ];
    for (model, extra) in refused {
        let rig = StabilityRig::new(model).await;
        let error = rig.generate(extra.clone()).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::BadRequest, false),
            "{model} {extra}"
        );
        assert!(rig.server.requests().is_empty(), "{model} {extra}");
    }
}

#[tokio::test]
async fn stability_generate_accepts_the_largest_seed_and_the_longest_negative_prompt() {
    let rig = StabilityRig::new("stable-image-core").await;
    rig.answer_image(PNG_HEAD);
    rig.generate(json!({"seed": 0, "negative_prompt": "x".repeat(10_000)}))
        .await
        .unwrap();
    let rig = StabilityRig::new("stable-image-core").await;
    rig.answer_image(b"\xff\xd8\xffjpeg");
    rig.generate(json!({"seed": 4294967294u64, "size": "256x256"}))
        .await
        .unwrap();
    assert!(
        rig.server.requests()[0]
            .text()
            .contains("name=\"aspect_ratio\"\r\n\r\n1:1\r\n")
    );
}

#[tokio::test]
async fn stability_generate_fails_closed_unless_the_answer_is_a_successful_bounded_image() {
    use base64::Engine;
    let encode = |bytes: &[u8]| base64::engine::general_purpose::STANDARD.encode(bytes);
    let oversized = encode(&[PNG_HEAD, &vec![0u8; 32 * 1024 * 1024]].concat());
    let valid = encode(PNG_HEAD);
    let answers = [
        json!({"image": valid}),
        json!({"image": valid, "finish_reason": "ERROR"}),
        json!({"image": valid, "finish_reason": "success"}),
        json!({"image": valid, "finish_reason": "SUCCESS", "errors": ["bad"]}),
        json!({"finish_reason": "SUCCESS"}),
        json!({"image": "", "finish_reason": "SUCCESS"}),
        json!({"image": "***", "finish_reason": "SUCCESS"}),
        json!({"image": encode(b"GIF89a"), "finish_reason": "SUCCESS"}),
        json!({"image": oversized, "finish_reason": "SUCCESS"}),
        json!({"errors": ["quota"]}),
        json!([]),
    ];
    for answer in answers {
        let rig = StabilityRig::new("stable-image-core").await;
        rig.answer(answer.clone());
        let error = rig.generate(json!({})).await.unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{}",
            answer.to_string().chars().take(80).collect::<String>()
        );
    }
}

#[tokio::test]
async fn stability_generate_answers_a_filtered_image_as_a_refused_request() {
    let rig = StabilityRig::new("stable-image-core").await;
    rig.answer(json!({"finish_reason": "CONTENT_FILTERED", "image": "AAAA"}));
    let error = rig.generate(json!({})).await.unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, true)
    );
}

#[tokio::test]
async fn stability_generate_accepts_a_webp_answer_at_the_size_limit() {
    let rig = StabilityRig::new("stable-image-core").await;
    let mut image = b"RIFF\0\0\0\0WEBP".to_vec();
    image.resize(32 * 1024 * 1024, 0);
    rig.answer_image(&image);
    let (response, _) = rig
        .generate(json!({"output_format": "webp"}))
        .await
        .unwrap();
    assert_eq!(response.data.len(), 1);
}
