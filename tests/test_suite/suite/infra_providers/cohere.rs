//! Task 38: the cohere adapter (design §7.3.8 #9). The request direction is observed on the wire
//! through a `FaultProxy` that records the request and resets. The response and stream direction
//! is read from `DocServer`, a local server that returns fixed bodies built from the official
//! references: the v2 chat and streaming pages
//! (https://docs.cohere.com/reference/chat, https://docs.cohere.com/docs/streaming) and the v2
//! embed page (https://docs.cohere.com/reference/embed), checked 2026-11-06. Those pages give
//! field lists and fragments, not complete bodies, so each body below is assembled from the
//! documented fields and is "doc example, not recorded". Recordings replace them in
//! `e2e::recorded::cohere`.

use std::collections::BTreeSet;
use std::sync::Arc;

use bytes::Bytes;
use futures_util::StreamExt;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::CatalogVersionId;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::{DeploymentParams, UnsupportedPolicy};
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_providers_native::cohere::{
    CohereAdapter, CohereDeps, EMBED_MAX_BATCH, PARAM_THINKING_TOKEN_BUDGET,
};
use litellm_ports::provider::{
    ChatProvider, CostBoundProvider, EmbeddingsProvider, FrozenBody, FrozenRequest, Outcome,
    Protocol, Provider, ProviderId, ResolvedCredentials, StreamItem, UpstreamError,
};
use litellm_protocol::{chat, embeddings};
use litellm_test_suite::faults::{Fault, FaultProxy};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use super::azure_ai::{
    DocServer, FixedClock, KEY, RealCatalog, Sent, base_of, call, deployment_row, deployment_view,
    loopback, parsed, unused_target, with_provider_params,
};

mod p5_s6;

const MODEL: &str = "command-a-03-2025";
const EMBED_MODEL: &str = "embed-english-v3.0";

fn adapter() -> CohereAdapter {
    CohereAdapter::new(CohereDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: loopback(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
    })
}

fn key() -> ResolvedCredentials {
    adapter().credentials_for(&SecretValue::new(KEY)).unwrap()
}

enum Body {
    Chat(Box<chat::Request>),
    Embeddings(embeddings::Request),
}

fn chat_req(body: Value) -> Body {
    Body::Chat(Box::new(serde_json::from_value(body).unwrap()))
}

fn embed_req(body: Value) -> Body {
    Body::Embeddings(serde_json::from_value(body).unwrap())
}

async fn send(
    row: &litellm_ports::config::DeploymentRow,
    credentials: &ResolvedCredentials,
    body: Body,
) -> Result<(), UpstreamError> {
    let base = base_of(row);
    let view = deployment_view(row, &base);
    let span = tracing::Span::none();
    let adapter = adapter();
    match body {
        Body::Chat(req) => adapter
            .chat(call(*req, &view, credentials, &span))
            .await
            .map(|_| ()),
        Body::Embeddings(req) => adapter
            .embed(call(req, &view, credentials, &span))
            .await
            .map(|_| ()),
    }
}

async fn capture(
    model: &str,
    params: DeploymentParams,
    credentials: &ResolvedCredentials,
    body: Body,
) -> (Result<(), UpstreamError>, Vec<Sent>) {
    let proxy = FaultProxy::start(unused_target(), Fault::CaptureThenReset)
        .await
        .unwrap();
    let row = deployment_row("cohere", &format!("http://{}", proxy.addr()), model, params);
    let result = send(&row, credentials, body).await;
    (
        result,
        proxy.captured_requests().iter().map(parsed).collect(),
    )
}

async fn sent_with(model: &str, params: DeploymentParams, body: Body) -> Sent {
    let (result, mut requests) = capture(model, params, &key(), body).await;
    let err = result.unwrap_err();
    assert_eq!(
        (err.class, err.sent),
        (UpstreamErrorClass::Connection, true),
        "{err:?}"
    );
    assert_eq!(requests.len(), 1);
    requests.remove(0)
}

async fn sent(body: Body) -> Sent {
    sent_with(MODEL, DeploymentParams::default(), body).await
}

async fn refused(model: &str, params: DeploymentParams, body: Body) -> UpstreamError {
    let (result, requests) = capture(model, params, &key(), body).await;
    assert!(requests.is_empty(), "nothing may reach the upstream");
    let err = result.unwrap_err();
    assert!(!err.sent, "{err:?}");
    err
}

fn dropping() -> DeploymentParams {
    DeploymentParams {
        unsupported_params: UnsupportedPolicy::Drop,
        ..DeploymentParams::default()
    }
}

fn hello(extra: Value) -> Body {
    let mut body = json!({"model": "x", "messages": [{"role": "user", "content": "hi"}]});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    chat_req(body)
}

#[test]
fn the_adapter_serves_chat_and_embeddings_natively() {
    assert_eq!(adapter().id(), ProviderId("cohere".to_owned()));
    let ports = adapter().ports();
    assert!(ports.chat.is_some() && ports.embeddings.is_some());
    assert!(ports.messages.is_none() && ports.count_tokens.is_none() && ports.responses.is_none());
}

#[test]
fn capabilities_carry_the_embeddings_batch_limit() {
    let base = Url::parse("https://api.cohere.com").unwrap();
    let row = deployment_row("cohere", base.as_str(), MODEL, DeploymentParams::default());
    let caps = adapter().capabilities(&deployment_view(&row, &base));
    assert_eq!(caps.max_batch, Some(96));
    assert_eq!(EMBED_MAX_BATCH, 96);
    assert!(caps.native.contains(Protocol::Chat) && caps.native.contains(Protocol::Embeddings));
    assert!(!caps.count_tokens_native);
    assert_eq!(caps.usage_source[&Protocol::Chat], UsageSource::Upstream);
}

#[test]
fn the_api_key_is_a_bearer_and_an_empty_key_is_no_credential() {
    let adapter = adapter();
    let Some(ResolvedCredentials::Header { name, value }) =
        adapter.credentials_for(&SecretValue::new("Bearer abc"))
    else {
        panic!("a bearer header expected");
    };
    assert_eq!(
        (name.as_str(), value.expose()),
        ("authorization", "Bearer abc")
    );
    assert!(adapter.credentials_for(&SecretValue::new("  ")).is_none());
}

#[tokio::test]
async fn v2_tool_results() {
    let sent = sent(chat_req(json!({
        "model": "client-name",
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "What is the weather in Toronto?"},
            {"role": "assistant", "content": "I will look up the weather.",
             "tool_calls": [{"id": "get_weather_dkf0akqdazjb", "type": "function",
                             "function": {"name": "get_weather", "arguments": "{\"location\":\"Toronto\"}"}}]},
            {"role": "tool", "tool_call_id": "get_weather_dkf0akqdazjb", "content": "{\"temperature\":\"20C\"}"},
            {"role": "user", "content": "thanks"}
        ],
        "tools": [{"type": "function", "function": {
            "name": "get_weather", "description": "Gets the weather of a given location",
            "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}}}],
        "tool_choice": "required",
        "max_tokens": 200, "max_completion_tokens": 150,
        "top_p": 0.7, "stop": "END", "seed": 7
    })))
    .await;
    assert_eq!(sent.path(), "/v2/chat");
    assert_eq!(
        sent.header("authorization").as_deref(),
        Some("Bearer test-key")
    );
    assert_eq!(sent.body["model"], json!(MODEL));
    assert_eq!(sent.body["stream"], json!(false));
    let messages = sent.body["messages"].as_array().unwrap();
    let roles: Vec<&str> = messages
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, ["system", "user", "assistant", "tool", "user"]);
    assert_eq!(
        messages[2],
        json!({
            "role": "assistant",
            "tool_plan": "I will look up the weather.",
            "tool_calls": [{"id": "get_weather_dkf0akqdazjb", "type": "function",
                            "function": {"name": "get_weather", "arguments": "{\"location\":\"Toronto\"}"}}]
        })
    );
    assert_eq!(
        messages[3],
        json!({"role": "tool", "tool_call_id": "get_weather_dkf0akqdazjb", "content": "{\"temperature\":\"20C\"}"})
    );
    assert_eq!(
        sent.body["tools"][0]["function"]["name"],
        json!("get_weather")
    );
    assert_eq!(sent.body["tool_choice"], json!("REQUIRED"));
    assert_eq!(sent.body["max_tokens"], json!(150));
    assert_eq!(sent.body["p"], json!(0.7));
    assert_eq!(sent.body["stop_sequences"], json!(["END"]));
    assert_eq!(sent.body["seed"], json!(7));
    for gone in ["top_p", "stop", "max_completion_tokens", "n"] {
        assert!(sent.body.get(gone).is_none(), "{gone}");
    }
}

#[tokio::test]
async fn a_tool_message_without_its_call_id_is_refused() {
    let err = refused(
        MODEL,
        DeploymentParams::default(),
        chat_req(json!({
            "model": "x",
            "messages": [{"role": "user", "content": "hi"}, {"role": "tool", "content": "{}"}]
        })),
    )
    .await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);
}

#[tokio::test]
async fn a_named_tool_choice_is_required_over_only_that_tool() {
    let tool = |name: &str| json!({"type": "function", "function": {"name": name, "parameters": {"type": "object"}}});
    let named = sent(hello(json!({
        "tools": [tool("a"), tool("b")],
        "tool_choice": {"type": "function", "function": {"name": "b"}}
    })))
    .await;
    assert_eq!(named.body["tool_choice"], json!("REQUIRED"));
    assert_eq!(named.body["tools"].as_array().unwrap().len(), 1);
    assert_eq!(named.body["tools"][0]["function"]["name"], json!("b"));

    let err = refused(
        MODEL,
        DeploymentParams::default(),
        hello(json!({
            "tools": [tool("a")],
            "tool_choice": {"type": "function", "function": {"name": "zzz"}}
        })),
    )
    .await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);

    let none = sent(hello(json!({"tools": [tool("a")], "tool_choice": "none"}))).await;
    assert_eq!(none.body["tool_choice"], json!("NONE"));
}

#[tokio::test]
async fn response_format_thinking_and_rag_fields_map_to_cohere_names() {
    let sent = sent_with(
        MODEL,
        with_provider_params(&[(PARAM_THINKING_TOKEN_BUDGET, "512")]),
        hello(json!({
            "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": {"type": "object", "properties": {"a": {"type": "string"}}}}},
            "reasoning_effort": "medium",
            "top_k": 40,
            "documents": [{"id": "d1", "data": {"title": "T", "text": "body"}}],
            "citation_options": {"mode": "FAST"},
            "user": "end-user-1", "metadata": {"a": "b"}, "stream_options": {"include_usage": true}
        })),
    )
    .await;
    assert_eq!(sent.body["response_format"]["type"], json!("json_object"));
    assert_eq!(
        sent.body["response_format"]["json_schema"]["type"],
        json!("object")
    );
    assert_eq!(
        sent.body["thinking"],
        json!({"type": "enabled", "token_budget": 512})
    );
    assert_eq!(sent.body["k"], json!(40));
    assert_eq!(sent.body["documents"][0]["id"], json!("d1"));
    assert_eq!(sent.body["citation_options"], json!({"mode": "FAST"}));
    for gateway_level in ["user", "metadata", "stream_options"] {
        assert!(sent.body.get(gateway_level).is_none(), "{gateway_level}");
    }

    let sent = sent_with(
        MODEL,
        DeploymentParams::default(),
        hello(json!({"reasoning_effort": "none"})),
    )
    .await;
    assert_eq!(sent.body["thinking"], json!({"type": "disabled"}));
}

#[tokio::test]
async fn unsupported_parameters_follow_the_policy_and_n_is_always_refused() {
    for extra in [
        json!({"logprobs": true}),
        json!({"logit_bias": {"1": 2}}),
        json!({"unknown_field": 1}),
    ] {
        let err = refused(MODEL, DeploymentParams::default(), hello(extra.clone())).await;
        assert_eq!(err.class, UpstreamErrorClass::BadRequest, "{extra}");
        let sent = sent_with(MODEL, dropping(), hello(extra.clone())).await;
        assert!(sent.body.get("logprobs").is_none() && sent.body.get("unknown_field").is_none());
    }
    let err = refused(MODEL, dropping(), hello(json!({"n": 2}))).await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);
}

#[tokio::test]
async fn reasoning_history_and_images_map_to_cohere_content_blocks() {
    let sent = sent(chat_req(json!({
        "model": "x",
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "low"}}]},
            {"role": "assistant", "content": "answer", "reasoning_content": "thought"}
        ]
    })))
    .await;
    assert_eq!(
        sent.body["messages"][0]["content"],
        json!([
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "low"}}
        ])
    );
    assert_eq!(
        sent.body["messages"][1]["content"],
        json!([{"type": "thinking", "thinking": "thought"}, {"type": "text", "text": "answer"}])
    );
}

// ---------------------------------------------------------------------------------------------
// Embeddings
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn embeddings_go_to_v2_embed_with_their_types_and_dimensions() {
    let sent = sent_with(
        EMBED_MODEL,
        DeploymentParams::default(),
        embed_req(json!({"model": "x", "input": ["a", "b"], "dimensions": 256})),
    )
    .await;
    assert_eq!(sent.path(), "/v2/embed");
    assert_eq!(
        sent.body,
        json!({
            "model": EMBED_MODEL, "texts": ["a", "b"], "input_type": "search_document",
            "embedding_types": ["float"], "output_dimension": 256
        })
    );
    let sent = sent_with(
        EMBED_MODEL,
        with_provider_params(&[("embedding_input_type", "classification")]),
        embed_req(json!({"model": "x", "input": "q", "encoding_format": "base64", "input_type": "search_query", "truncate": "NONE"})),
    )
    .await;
    assert_eq!(sent.body["input_type"], json!("search_query"));
    assert_eq!(sent.body["embedding_types"], json!(["base64"]));
    assert_eq!(sent.body["truncate"], json!("NONE"));
    let sent = sent_with(
        EMBED_MODEL,
        with_provider_params(&[("embedding_input_type", "classification")]),
        embed_req(json!({"model": "x", "input": "q"})),
    )
    .await;
    assert_eq!(sent.body["input_type"], json!("classification"));
}

#[tokio::test]
async fn an_embeddings_call_carries_at_most_96_texts() {
    let texts = |n: usize| json!({"model": "x", "input": vec!["t"; n]});
    let sent = sent_with(
        EMBED_MODEL,
        DeploymentParams::default(),
        embed_req(texts(96)),
    )
    .await;
    assert_eq!(sent.body["texts"].as_array().unwrap().len(), 96);
    let err = refused(
        EMBED_MODEL,
        DeploymentParams::default(),
        embed_req(texts(97)),
    )
    .await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);
    for refused_input in [
        json!({"model": "x", "input": [1, 2, 3]}),
        json!({"model": "x", "input": []}),
    ] {
        let err = refused(
            EMBED_MODEL,
            DeploymentParams::default(),
            embed_req(refused_input),
        )
        .await;
        assert_eq!(err.class, UpstreamErrorClass::BadRequest);
    }
    let err = refused(
        EMBED_MODEL,
        DeploymentParams::default(),
        embed_req(json!({"model": "x", "input": "a", "input_type": "bogus"})),
    )
    .await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);
}

// ---------------------------------------------------------------------------------------------
// The security self-checks
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn a_call_without_a_credential_of_its_own_is_refused_before_anything_is_sent() {
    for (model, body) in [
        (MODEL, hello(json!({}))),
        (EMBED_MODEL, embed_req(json!({"model": "x", "input": "a"}))),
    ] {
        for credentials in [
            ResolvedCredentials::None,
            ResolvedCredentials::AzureAd(SecretValue::new("host-token")),
        ] {
            let body = match &body {
                Body::Chat(req) => Body::Chat(req.clone()),
                Body::Embeddings(req) => Body::Embeddings(req.clone()),
            };
            let (result, requests) =
                capture(model, DeploymentParams::default(), &credentials, body).await;
            assert!(requests.is_empty(), "{model}");
            let err = result.unwrap_err();
            assert_eq!(
                (err.class, err.sent),
                (UpstreamErrorClass::Auth, false),
                "{model}"
            );
        }
    }
}

#[tokio::test]
async fn the_key_goes_to_the_base_url_the_deployment_names() {
    let server = DocServer::json(200, CHAT_RESPONSE).await;
    let row = deployment_row(
        "cohere",
        &server.base("/v2"),
        MODEL,
        DeploymentParams::default(),
    );
    send(&row, &key(), hello(json!({}))).await.unwrap();
    assert_eq!(server.paths(), ["/v2/chat"]);
    assert_eq!(
        server.header_of_first("authorization").as_deref(),
        Some("Bearer test-key")
    );
}

/// Client media is inline or https; a file id, `gs://`, `s3://`, `file://` and plain `http://`
/// never reach the upstream that holds the gateway's key.
#[tokio::test]
async fn client_media_is_limited_to_https_and_data_urls() {
    let with_part = |part: Value| {
        chat_req(json!({
            "model": "x",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "look"}, part]}]
        }))
    };
    for url in [
        "http://169.254.169.254/latest",
        "file:///etc/passwd",
        "gs://bucket/object.png",
        "s3://bucket/object.png",
    ] {
        let err = refused(
            MODEL,
            DeploymentParams::default(),
            with_part(json!({"type": "image_url", "image_url": {"url": url}})),
        )
        .await;
        assert_eq!(err.class, UpstreamErrorClass::BadRequest, "{url}");
    }
    let err = refused(
        MODEL,
        DeploymentParams::default(),
        with_part(json!({"type": "file", "file": {"file_id": "file-abc123"}})),
    )
    .await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);
    for url in ["https://example.com/a.png", "data:image/png;base64,AAAA"] {
        let sent = sent(with_part(
            json!({"type": "image_url", "image_url": {"url": url}}),
        ))
        .await;
        assert_eq!(
            sent.body["messages"][0]["content"][1]["image_url"]["url"],
            json!(url)
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Responses, streams and errors
// ---------------------------------------------------------------------------------------------

/// doc example, not recorded. Fields of the v2 chat response of https://docs.cohere.com/reference/chat
/// (`id`, `finish_reason`, `message.content`, `message.citations`, `usage.billed_units`,
/// `usage.tokens`).
const CHAT_RESPONSE: &str = r#"{
  "id": "c14c80c3-18eb-4519-9460-6c92edd8cfb4",
  "finish_reason": "COMPLETE",
  "message": {
    "role": "assistant",
    "content": [{"type": "text", "text": "The Great Barrier Reef is 2,300 km long."}],
    "citations": [{
      "start": 31, "end": 39, "text": "2,300 km", "type": "TEXT_CONTENT",
      "sources": [
        {"type": "document", "id": "doc:1", "document": {"id": "doc:1", "title": "Reef facts", "text": "The reef is 2,300 km long."}},
        {"type": "tool", "id": "tool:1", "tool_output": {"x": "y"}}
      ]
    }]
  },
  "usage": {
    "billed_units": {"input_tokens": 41, "output_tokens": 12, "search_units": 2},
    "tokens": {"input_tokens": 207, "output_tokens": 12}
  }
}"#;

/// doc example, not recorded. Tool-calling response: `tool_plan` and `tool_calls` of the v2 chat
/// response (https://docs.cohere.com/reference/chat).
const TOOL_RESPONSE: &str = r#"{
  "id": "5a50240a-0b0d-4a9b-a6d0-d5b2b5c0e6b0",
  "finish_reason": "TOOL_CALL",
  "message": {
    "role": "assistant",
    "tool_plan": "I will use get_weather to find the weather in Toronto.",
    "tool_calls": [{"id": "get_weather_nsz5zm3w56q3", "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"location\":\"Toronto\"}"}}]
  },
  "usage": {"billed_units": {"input_tokens": 80, "output_tokens": 20}, "tokens": {"input_tokens": 600, "output_tokens": 20}}
}"#;

/// doc example, not recorded. Event types and delta paths of https://docs.cohere.com/docs/streaming
/// (`message-start`, `content-start`, `content-delta` at `delta.message.content.text`,
/// `content-end`, `citation-start` at `delta.message.citations`, `message-end`). The page gives
/// no payload for message-start, content-start, content-end and message-end, and none for usage
/// in message-end: those two shapes are assumptions to confirm on a recording.
const CHAT_STREAM: &str = concat!(
    "event: message-start\ndata: {\"id\":\"6d3f0e4f\",\"type\":\"message-start\",\"delta\":{\"message\":{\"role\":\"assistant\",\"content\":[],\"tool_plan\":\"\",\"tool_calls\":[],\"citations\":[]}}}\n\n",
    "event: content-start\ndata: {\"type\":\"content-start\",\"index\":0,\"delta\":{\"message\":{\"content\":{\"type\":\"text\",\"text\":\"\"}}}}\n\n",
    "event: content-delta\ndata: {\"type\":\"content-delta\",\"index\":0,\"delta\":{\"message\":{\"content\":{\"text\":\"Hello\"}}}}\n\n",
    "event: content-delta\ndata: {\"type\":\"content-delta\",\"index\":0,\"delta\":{\"message\":{\"content\":{\"text\":\" world\"}}}}\n\n",
    "event: citation-start\ndata: {\"type\":\"citation-start\",\"index\":0,\"delta\":{\"message\":{\"citations\":{\"start\":0,\"end\":5,\"text\":\"Hello\",\"sources\":[{\"type\":\"document\",\"id\":\"doc:1\",\"document\":{\"id\":\"doc:1\",\"title\":\"T\"}}]}}}}\n\n",
    "event: citation-end\ndata: {\"type\":\"citation-end\",\"index\":0}\n\n",
    "event: content-end\ndata: {\"type\":\"content-end\",\"index\":0}\n\n",
    "event: message-end\ndata: {\"type\":\"message-end\",\"delta\":{\"finish_reason\":\"COMPLETE\",\"usage\":{\"billed_units\":{\"input_tokens\":9,\"output_tokens\":4},\"tokens\":{\"input_tokens\":70,\"output_tokens\":4}}}}\n\n",
);

const TOOL_STREAM: &str = concat!(
    "event: message-start\ndata: {\"id\":\"1\",\"type\":\"message-start\",\"delta\":{\"message\":{\"role\":\"assistant\"}}}\n\n",
    "event: tool-plan-delta\ndata: {\"type\":\"tool-plan-delta\",\"delta\":{\"message\":{\"tool_plan\":\"I\"}}}\n\n",
    "event: tool-call-start\ndata: {\"type\":\"tool-call-start\",\"index\":0,\"delta\":{\"message\":{\"tool_calls\":{\"id\":\"get_weather_nsz5zm3w56q3\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"\"}}}}}\n\n",
    "event: tool-call-delta\ndata: {\"type\":\"tool-call-delta\",\"index\":0,\"delta\":{\"message\":{\"tool_calls\":{\"function\":{\"arguments\":\"{\\\"location\\\":\"}}}}}\n\n",
    "event: tool-call-delta\ndata: {\"type\":\"tool-call-delta\",\"index\":0,\"delta\":{\"message\":{\"tool_calls\":{\"function\":{\"arguments\":\"\\\"Toronto\\\"}\"}}}}}\n\n",
    "event: tool-call-end\ndata: {\"type\":\"tool-call-end\",\"index\":0}\n\n",
    "event: message-end\ndata: {\"type\":\"message-end\",\"delta\":{\"finish_reason\":\"TOOL_CALL\"}}\n\n",
);

/// doc example, not recorded. Fields of the v2 embed response of https://docs.cohere.com/reference/embed
/// (`embeddings.<type>`, `meta.billed_units.input_tokens`).
const EMBED_RESPONSE: &str = r#"{
  "id": "da6e53d9-d9b2-4ab4-a2b5-8d5c8f4b3c50",
  "embeddings": {"float": [[0.016296387, -0.008354187, 0.012], [0.1, 0.2, 0.3]]},
  "texts": ["hello", "goodbye"],
  "meta": {"api_version": {"version": "2"}, "billed_units": {"input_tokens": 2}},
  "response_type": "embeddings_by_type"
}"#;

const FINISH_ERROR: &str = r#"{"id":"x","finish_reason":"ERROR","message":{"role":"assistant","content":[]},"usage":{"billed_units":{"input_tokens":1,"output_tokens":0}}}"#;
/// doc example, not recorded. Error bodies of https://docs.cohere.com/reference/errors are
/// `{"message": "..."}`.
const ERROR_401: &str = r#"{"message":"invalid api token"}"#;

async fn chat_once(
    server: &DocServer,
    model: &str,
    body: Value,
) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
    let row = deployment_row(
        "cohere",
        &server.base(""),
        model,
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let span = tracing::Span::none();
    let creds = key();
    let req: chat::Request = serde_json::from_value(body).unwrap();
    adapter().chat(call(req, &view, &creds, &span)).await
}

async fn complete(server: &DocServer) -> (chat::Response, Usage) {
    let body = json!({"model": "x", "messages": [{"role": "user", "content": "hi"}]});
    match chat_once(server, MODEL, body).await.unwrap() {
        Outcome::Complete(response, usage) => (response, usage),
        Outcome::Stream(_) => panic!("a stream for a non-stream call"),
    }
}

async fn items(server: &DocServer) -> Vec<Result<StreamItem<chat::Chunk>, UpstreamError>> {
    let body =
        json!({"model": "x", "stream": true, "messages": [{"role": "user", "content": "hi"}]});
    match chat_once(server, MODEL, body).await.unwrap() {
        Outcome::Stream(stream) => stream.collect().await,
        Outcome::Complete(..) => panic!("a complete response for a stream call"),
    }
}

#[tokio::test]
async fn a_chat_response_maps_text_citations_and_billed_units() {
    let server = DocServer::json(200, CHAT_RESPONSE).await;
    let (response, usage) = complete(&server).await;
    let choice = &response.choices[0];
    assert_eq!(response.id, "c14c80c3-18eb-4519-9460-6c92edd8cfb4");
    assert_eq!(response.model, MODEL);
    assert_eq!(
        choice.message.content.value().map(String::as_str),
        Some("The Great Barrier Reef is 2,300 km long.")
    );
    assert_eq!(
        choice.finish_reason.value().map(String::as_str),
        Some("stop")
    );
    assert_eq!(
        choice.message.extra["annotations"],
        json!([{"type": "url_citation", "url_citation": {
            "start_index": 31, "end_index": 39, "title": "Reef facts", "url": "source:doc:1"}}])
    );
    let wire = response.usage.value().unwrap();
    assert_eq!(
        (
            wire.prompt_tokens,
            wire.completion_tokens,
            wire.total_tokens
        ),
        (Some(41), Some(12), Some(53))
    );
    assert_eq!((usage.input_uncached, usage.output_text), (41, 12));
    assert_eq!(usage.usage_source, UsageSource::Upstream);
    let searches = usage
        .service
        .iter()
        .find(|(unit, _)| matches!(unit, ServiceUnit::SearchQueries { .. }))
        .map(|(_, quantity)| quantity.value().to_string());
    assert_eq!(searches.as_deref(), Some("2"));
}

#[tokio::test]
async fn a_tool_call_response_keeps_the_plan_and_the_calls() {
    let server = DocServer::json(200, TOOL_RESPONSE).await;
    let (response, usage) = complete(&server).await;
    let choice = &response.choices[0];
    assert_eq!(
        choice.finish_reason.value().map(String::as_str),
        Some("tool_calls")
    );
    assert_eq!(
        choice.message.content.value().map(String::as_str),
        Some("I will use get_weather to find the weather in Toronto.")
    );
    let calls = choice.message.tool_calls.as_ref().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "get_weather_nsz5zm3w56q3");
    assert_eq!(calls[0].function.arguments, "{\"location\":\"Toronto\"}");
    assert!(!choice.message.extra.contains_key("annotations"));
    assert_eq!((usage.input_uncached, usage.output_text), (80, 20));
}

#[tokio::test]
async fn a_generation_that_ended_in_error_is_an_upstream_failure() {
    let server = DocServer::json(200, FINISH_ERROR).await;
    let body = json!({"model": "x", "messages": [{"role": "user", "content": "hi"}]});
    let err = chat_once(&server, MODEL, body).await.err().unwrap();
    assert_eq!((err.class, err.sent), (UpstreamErrorClass::Server, true));
}

#[tokio::test]
async fn a_chat_stream_maps_events_to_chunks_and_ends_with_billed_usage() {
    let server = DocServer::sse(CHAT_STREAM).await;
    let all = items(&server).await;
    assert!(all.iter().all(Result::is_ok));
    let chunks: Vec<&chat::Chunk> = all
        .iter()
        .filter_map(|item| match item {
            Ok(StreamItem::Event(chunk)) => Some(chunk),
            _ => None,
        })
        .collect();
    let text: String = chunks
        .iter()
        .filter_map(|c| c.choices[0].delta.content.value().cloned())
        .collect();
    assert_eq!(text, "Hello world");
    assert_eq!(
        chunks[0].choices[0].delta.role.value().map(String::as_str),
        Some("assistant")
    );
    assert_eq!(chunks[0].id.as_deref(), Some("6d3f0e4f"));
    let annotated: Vec<&chat::Chunk> = chunks
        .iter()
        .copied()
        .filter(|c| c.choices[0].delta.extra.contains_key("annotations"))
        .collect();
    assert_eq!(annotated.len(), 1);
    assert_eq!(
        annotated[0].choices[0].delta.extra["annotations"][0]["url_citation"]["url"],
        json!("source:doc:1")
    );
    let last = chunks.last().unwrap();
    assert_eq!(
        last.choices[0].finish_reason.value().map(String::as_str),
        Some("stop")
    );
    let Some(Ok(StreamItem::Usage(usage))) = all.last() else {
        panic!("the usage must come last");
    };
    assert_eq!((usage.input_uncached, usage.output_text), (9, 4));
}

#[tokio::test]
async fn a_tool_stream_assembles_the_call_by_index() {
    let server = DocServer::sse(TOOL_STREAM).await;
    let all = items(&server).await;
    let chunks: Vec<&chat::Chunk> = all
        .iter()
        .filter_map(|item| match item {
            Ok(StreamItem::Event(chunk)) => Some(chunk),
            _ => None,
        })
        .collect();
    let plan: String = chunks
        .iter()
        .filter_map(|c| c.choices[0].delta.content.value().cloned())
        .collect();
    assert_eq!(plan, "I");
    let calls: Vec<&chat::ToolCallDelta> = chunks
        .iter()
        .filter_map(|c| c.choices[0].delta.tool_calls.as_ref())
        .flatten()
        .collect();
    assert_eq!(calls.len(), 3);
    assert_eq!(calls[0].id.as_deref(), Some("get_weather_nsz5zm3w56q3"));
    assert_eq!(
        calls[0].function.as_ref().unwrap().name.as_deref(),
        Some("get_weather")
    );
    assert!(calls.iter().all(|c| c.index == 0));
    let arguments: String = calls
        .iter()
        .filter_map(|c| c.function.as_ref()?.arguments.clone())
        .collect();
    assert_eq!(arguments, "{\"location\":\"Toronto\"}");
    let last = chunks.last().unwrap();
    assert_eq!(
        last.choices[0].finish_reason.value().map(String::as_str),
        Some("tool_calls")
    );
    let Some(Ok(StreamItem::Usage(usage))) = all.last() else {
        panic!("the usage must come last");
    };
    assert_eq!(
        usage.usage_source,
        UsageSource::Estimated,
        "message-end carried no usage"
    );
}

#[tokio::test]
async fn a_stream_cut_before_message_end_is_a_connection_failure() {
    let cut = CHAT_STREAM.split("event: message-end").next().unwrap();
    let server = DocServer::sse(Box::leak(cut.to_owned().into_boxed_str())).await;
    let all = items(&server).await;
    let err = all.last().unwrap().as_ref().err().unwrap();
    assert_eq!(
        (err.class, err.sent),
        (UpstreamErrorClass::Connection, true)
    );
}

#[tokio::test]
async fn embeddings_response_is_ordered_and_billed_by_input_tokens() {
    let server = DocServer::json(200, EMBED_RESPONSE).await;
    let row = deployment_row(
        "cohere",
        &server.base(""),
        EMBED_MODEL,
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let span = tracing::Span::none();
    let creds = key();
    let req: embeddings::Request =
        serde_json::from_value(json!({"model": "x", "input": ["hello", "goodbye"]})).unwrap();
    let (response, usage) = adapter()
        .embed(call(req, &view, &creds, &span))
        .await
        .unwrap();
    assert_eq!(response.model, EMBED_MODEL);
    assert_eq!(response.data.len(), 2);
    assert_eq!(response.data[1].index, 1);
    let embeddings::Vector::Floats(first) = &response.data[0].embedding else {
        panic!("floats expected");
    };
    assert_eq!(first.len(), 3);
    assert_eq!(
        (response.usage.prompt_tokens, response.usage.total_tokens),
        (Some(2), Some(2))
    );
    assert_eq!((usage.input_uncached, usage.requests), (2, 1));
    assert_eq!(server.paths(), ["/v2/embed"]);

    let short = DocServer::json(200, EMBED_RESPONSE).await;
    let row = deployment_row(
        "cohere",
        &short.base(""),
        EMBED_MODEL,
        DeploymentParams::default(),
    );
    let three: Vec<String> = ["a", "b", "c"].map(str::to_owned).to_vec();
    let err = send(
        &row,
        &key(),
        embed_req(json!({"model": "x", "input": three})),
    )
    .await
    .unwrap_err();
    assert_eq!(
        err.class,
        UpstreamErrorClass::Server,
        "a count that differs from the input is malformed"
    );
}

#[tokio::test]
async fn upstream_errors_are_classified_with_their_codes() {
    for (status, class, code) in [
        (401, UpstreamErrorClass::Auth, None),
        (404, UpstreamErrorClass::NotFound, Some("model_not_found")),
        (429, UpstreamErrorClass::RateLimited, None),
        (400, UpstreamErrorClass::BadRequest, None),
        (503, UpstreamErrorClass::Overloaded, None),
    ] {
        let server = DocServer::json(status, ERROR_401).await;
        let row = deployment_row(
            "cohere",
            &server.base(""),
            MODEL,
            DeploymentParams::default(),
        );
        let err = send(&row, &key(), hello(json!({}))).await.unwrap_err();
        assert_eq!(
            (err.class, err.status, err.sent),
            (class, Some(status), true),
            "{status}"
        );
        assert_eq!(err.provider_code.as_deref(), code, "{status}");
    }
}

/// Status 498 is a guardrail verdict that may follow generation: a tenant `BadRequest`, as the
/// reference maps it (`exception_mapping_utils.py`: `status_code == 400 or status_code == 498`
/// raises `BadRequestError`), and never a status that settles at zero.
#[tokio::test]
async fn status_498_is_a_bad_request_on_every_cohere_surface_and_is_not_proven_zero() {
    let server = DocServer::json(498, ERROR_401).await;
    let row = deployment_row(
        "cohere",
        &server.base(""),
        MODEL,
        DeploymentParams::default(),
    );
    let chat_err = send(&row, &key(), hello(json!({}))).await.unwrap_err();
    let embed_row = deployment_row(
        "cohere",
        &server.base(""),
        EMBED_MODEL,
        DeploymentParams::default(),
    );
    let embed_err = send(
        &embed_row,
        &key(),
        embed_req(json!({"model": "x", "input": ["a"]})),
    )
    .await
    .unwrap_err();
    for (surface, err) in [("chat", chat_err), ("embed", embed_err)] {
        assert_eq!(
            (err.class, err.status, err.sent),
            (UpstreamErrorClass::BadRequest, Some(498), true),
            "{surface}"
        );
    }
    let base = Url::parse("https://api.cohere.com").unwrap();
    let row = deployment_row("cohere", base.as_str(), MODEL, DeploymentParams::default());
    let zero = adapter().proven_zero_statuses(&deployment_view(&row, &base));
    assert!(!zero.contains(&498), "a 498 may follow generation");
}

#[test]
fn only_statuses_that_reject_before_running_settle_at_zero() {
    let base = Url::parse("https://api.cohere.com").unwrap();
    let row = deployment_row("cohere", base.as_str(), MODEL, DeploymentParams::default());
    let zero = adapter().proven_zero_statuses(&deployment_view(&row, &base));
    assert_eq!(zero, BTreeSet::from([400, 401, 403, 404, 422, 429]));
}

// ---------------------------------------------------------------------------------------------
// The cost bound
// ---------------------------------------------------------------------------------------------

fn price() -> PriceVersion {
    PriceVersion {
        catalog: CatalogVersionId::new(Ulid::new()),
        overrides: OverridesRevision(1),
    }
}

fn frozen(body: FrozenBody) -> FrozenRequest {
    FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body,
        raw: Bytes::new(),
        input_tokens: Some(500),
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    }
}

fn chat_body(extra: Value) -> FrozenBody {
    let mut body = json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    FrozenBody::Chat(serde_json::from_value(body).unwrap())
}

#[test]
fn the_bound_prices_the_window_in_and_the_cap_out_and_refuses_what_it_cannot_bound() {
    let adapter = adapter();
    let base = Url::parse("https://api.cohere.com").unwrap();
    let row = deployment_row("cohere", base.as_str(), MODEL, DeploymentParams::default());
    let view = deployment_view(&row, &base);
    let bound = |request: FrozenRequest| adapter.bound(&view, &request, &price());
    let small = bound(frozen(chat_body(json!({"max_tokens": 100}))))
        .unwrap()
        .amount;
    let large = bound(frozen(chat_body(json!({"max_tokens": 4000}))))
        .unwrap()
        .amount;
    assert!(small < large);
    let uncapped = bound(frozen(chat_body(json!({})))).unwrap().amount;
    assert!(
        uncapped >= large,
        "the model's maximum stands in for a missing cap"
    );

    let rag = bound(frozen(chat_body(
        json!({"max_tokens": 100, "documents": ["a"]}),
    )));
    assert_eq!(rag.unwrap_err().reason, "search_units_unbounded");
    let mut images = frozen(chat_body(json!({"max_tokens": 100})));
    images.has_images = true;
    assert_eq!(bound(images).unwrap_err().unit, "image_in");
    let no_budget = bound(frozen(chat_body(
        json!({"max_tokens": 100, "reasoning_effort": "high"}),
    )));
    assert_eq!(no_budget.unwrap_err().unit, "output_reasoning");

    let budgeted_row = deployment_row(
        "cohere",
        base.as_str(),
        MODEL,
        with_provider_params(&[(PARAM_THINKING_TOKEN_BUDGET, "2000")]),
    );
    let budgeted_view = deployment_view(&budgeted_row, &base);
    let with_budget = adapter
        .bound(
            &budgeted_view,
            &frozen(chat_body(
                json!({"max_tokens": 100, "reasoning_effort": "high"}),
            )),
            &price(),
        )
        .unwrap()
        .amount;
    assert!(
        with_budget > small,
        "the thinking budget is part of the output"
    );
    let disabled = bound(frozen(chat_body(
        json!({"max_tokens": 100, "reasoning_effort": "none"}),
    )));
    assert_eq!(disabled.unwrap().amount, small);
}

#[test]
fn an_embeddings_bound_is_the_window_per_text() {
    let adapter = adapter();
    let base = Url::parse("https://api.cohere.com").unwrap();
    let row = deployment_row(
        "cohere",
        base.as_str(),
        EMBED_MODEL,
        DeploymentParams::default(),
    );
    let view = deployment_view(&row, &base);
    let body = |texts: usize| {
        FrozenBody::Embeddings(
            serde_json::from_value(json!({"model": EMBED_MODEL, "input": vec!["t"; texts]}))
                .unwrap(),
        )
    };
    let one = adapter
        .bound(&view, &frozen(body(1)), &price())
        .unwrap()
        .amount;
    let ninety_six = adapter
        .bound(&view, &frozen(body(96)), &price())
        .unwrap()
        .amount;
    assert!(one < ninety_six);
}
