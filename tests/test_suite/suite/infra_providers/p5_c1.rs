//! P5 Task 24, batch C1: the config-only chat providers (design §7.3.2). Each request is checked
//! against the spec the gateway ships, not a stand-in. What the specs declare comes from the
//! reference gateway and the vendors' API references, checked 2026-11-13, doc, not recorded.

use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_infra_providers_compat::BUILTIN_SPECS;
use litellm_infra_providers_compat::spec::{ProviderSpec, ServerTools, SpecProtocol};
use litellm_ports::provider::{
    ChatProvider, CostBoundProvider, FrozenBody, MessagesProvider, Outcome, ResponsesProvider,
};
use litellm_protocol::{chat, messages, responses};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::p5_services::{adapter, frozen};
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

const C4_CHAT_RESPONSES_MESSAGES: [&str; 6] = [
    "aiand",
    "coralbricks",
    "cortecs",
    "inferenceapis",
    "openinfer",
    "prism",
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
