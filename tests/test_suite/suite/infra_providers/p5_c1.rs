//! P5 Task 24, batch C1: the config-only chat providers (design §7.3.2). Each request is checked
//! against the spec the gateway ships, not a stand-in. What the specs declare comes from the
//! reference gateway and the vendors' API references, checked 2026-11-13, doc, not recorded.

use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_providers_compat::BUILTIN_SPECS;
use litellm_infra_providers_compat::spec::ProviderSpec;
use litellm_ports::provider::{ChatProvider, CostBoundProvider, FrozenBody, Outcome};
use litellm_protocol::chat;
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

fn batch_ids() -> impl Iterator<Item = &'static str> {
    C1.into_iter().chain(C2).chain(C3)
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
        ("gradient_ai", json!({"k": 3})),
        ("inception", json!({"n": 2})),
        ("inception", json!({"diffusing": true})),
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
