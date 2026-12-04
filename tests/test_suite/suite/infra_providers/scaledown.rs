//! ScaleDown's native operations behind chat (user ruling 2026-12-04, per the reference gateway
//! `litellm/llms/scaledown/chat/transformation.py`). The upstream is `RecordingServer`, whose
//! replies these tests write, so what is checked is what the adapter sends and how it reads an
//! answer, not the vendor's bytes.

use std::sync::Arc;

use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::{DeploymentParams, UnsupportedPolicy};
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_providers_native::rest::{PromptAdapter, RestDeps};
use litellm_infra_providers_native::scaledown;
use litellm_ports::provider::{ChatProvider, Outcome, Provider, UpstreamError};
use litellm_protocol::chat;
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};

use super::azure_ai::{
    FixedClock, KEY, RealCatalog, base_of, call, deployment_row, deployment_view, loopback,
};

fn adapter() -> PromptAdapter {
    scaledown::adapter(RestDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: loopback(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        ids: Arc::new(litellm_app::UlidGen),
    })
}

fn request(messages: Value, extra: Value) -> chat::Request {
    let mut body = json!({"model": "client-name", "messages": messages});
    if let (Some(target), Value::Object(extra)) = (body.as_object_mut(), extra) {
        target.extend(extra);
    }
    serde_json::from_value(body).unwrap()
}

fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

async fn chat_on(
    server: &RecordingServer,
    base_path: &str,
    model: &str,
    params: DeploymentParams,
    request: chat::Request,
) -> Result<(String, Usage), UpstreamError> {
    let adapter = adapter();
    let row = deployment_row(
        "scaledown",
        &format!("{}{base_path}", server.base_url()),
        model,
        params,
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
    let span = tracing::Span::none();
    match adapter.chat(call(request, &view, &creds, &span)).await? {
        Outcome::Complete(response, usage) => Ok((
            response.choices[0]
                .message
                .content
                .value()
                .cloned()
                .unwrap_or_default(),
            usage,
        )),
        Outcome::Stream(_) => panic!("a complete answer was expected"),
    }
}

async fn send(
    server: &RecordingServer,
    model: &str,
    request: chat::Request,
) -> Result<(String, Usage), UpstreamError> {
    chat_on(server, "", model, DeploymentParams::default(), request).await
}

fn assert_refused_unsent(error: &UpstreamError, server: &RecordingServer, case: &str) {
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false),
        "{case}: {error:?}"
    );
    assert!(server.requests().is_empty(), "{case}");
}

fn labels() -> Value {
    json!([{"name": "billing", "rubric": "about money"}])
}

fn questions() -> Value {
    json!({"category": {"type": "choice", "criteria": {"billing": "about money"}}})
}

fn schema_format(schema: Value) -> Value {
    json!({"response_format": {"type": "json_schema", "json_schema": {"name": "i", "schema": schema}}})
}

async fn extract_body(schema: Value) -> Result<Value, UpstreamError> {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"entities": [], "input_tokens": 1}),
    ));
    send(
        &server,
        "extract",
        request(user("text"), schema_format(schema)),
    )
    .await?;
    Ok(server.requests()[0].json())
}

#[tokio::test]
async fn scaledown_posts_each_operation_to_its_native_path_with_the_key_in_x_api_key() {
    for (model, extra, path) in [
        ("classify", json!({"labels": labels()}), "/classify"),
        (
            "scaledown/extract",
            schema_format(json!({"type": "object", "properties": {"vendor": {"type": "string"}}})),
            "/extract",
        ),
        ("summarize", json!({}), "/summarization/abstractive"),
        ("compress", json!({}), "/compress/raw/"),
        (
            "decisions",
            json!({"questions": questions()}),
            "/v1/scaledown",
        ),
    ] {
        for base_path in ["", "/v1", "/v1/"] {
            let server = RecordingServer::start().await.unwrap();
            server.queue(Reply::json(
                200,
                &json!({"answers": {}, "entities": [], "input_tokens": 3}),
            ));
            chat_on(
                &server,
                base_path,
                model,
                DeploymentParams::default(),
                request(user("text"), extra.clone()),
            )
            .await
            .unwrap();
            let sent = &server.requests()[0];
            assert_eq!(
                (sent.method.as_str(), sent.path.as_str()),
                ("POST", path),
                "{model} at {base_path:?}"
            );
            assert_eq!(sent.header("x-api-key"), Some(KEY));
            assert_eq!(sent.header("authorization"), None);
        }
    }
}

#[tokio::test]
async fn scaledown_classify_sends_the_last_user_text_and_the_labels() {
    let server = RecordingServer::start().await.unwrap();
    let payload = json!({"label": "billing", "scores": {"billing": 0.9}, "input_tokens": 12});
    server.queue(Reply::json(200, &payload));
    let messages = json!([
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}
    ]);
    let (text, usage) = send(
        &server,
        "classify",
        request(messages, json!({"labels": labels()})),
    )
    .await
    .unwrap();
    assert_eq!(
        server.requests()[0].json(),
        json!({"text": "a\nb", "labels": labels()})
    );
    assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), payload);
    assert_eq!(
        (usage.input_uncached, usage.output_text, usage.usage_source),
        (12, 0, UsageSource::Upstream)
    );
}

#[tokio::test]
async fn scaledown_classify_without_valid_labels_is_refused_before_sending() {
    for extra in [
        json!({}),
        json!({"labels": []}),
        json!({"labels": "billing"}),
        json!({"labels": [{"name": "billing"}]}),
        json!({"labels": [{"name": "", "rubric": "r"}]}),
    ] {
        let server = RecordingServer::start().await.unwrap();
        let error = send(&server, "classify", request(user("t"), extra.clone()))
            .await
            .unwrap_err();
        assert_refused_unsent(&error, &server, &extra.to_string());
    }
}

#[tokio::test]
async fn scaledown_decisions_sends_the_only_upstream_model_and_reads_answers_and_counts() {
    let server = RecordingServer::start().await.unwrap();
    let answers = json!({"category": {"type": "choice", "choice": "billing", "confidence": 0.93}});
    server.queue(Reply::json(
        200,
        &json!({"model": "classify-1", "answers": answers,
                "usage": {"input_tokens": 62, "output_tokens": 1, "cost": 9.5}}),
    ));
    let (text, usage) = send(
        &server,
        "decisions",
        request(
            user("my card was charged twice"),
            json!({"questions": questions()}),
        ),
    )
    .await
    .unwrap();
    assert_eq!(
        server.requests()[0].json(),
        json!({"model": "classify-1", "state": {"text": "my card was charged twice"},
               "questions": questions()})
    );
    assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), answers);
    assert_eq!(
        (usage.input_uncached, usage.output_text, usage.usage_source),
        (62, 1, UsageSource::Upstream),
        "the upstream cost is never read"
    );
}

#[tokio::test]
async fn scaledown_decisions_refuses_malformed_questions_before_sending() {
    for questions in [
        Value::Null,
        json!({}),
        json!([]),
        json!({"q": "x"}),
        json!({"q": {"type": "rank"}}),
        json!({"q": {"type": ["choice"]}}),
        json!({"q": {"type": "choice"}}),
        json!({"q": {"type": "choice", "criteria": {}}}),
        json!({"q": {"type": "score", "criteria": ["only one"]}}),
        json!({"q": {"type": "score", "criteria": vec!["l"; 11]}}),
    ] {
        let server = RecordingServer::start().await.unwrap();
        let extra = if questions.is_null() {
            json!({})
        } else {
            json!({"questions": questions})
        };
        let error = send(&server, "decisions", request(user("t"), extra.clone()))
            .await
            .unwrap_err();
        assert_refused_unsent(&error, &server, &extra.to_string());
    }
    for levels in [2, 10] {
        let server = RecordingServer::start().await.unwrap();
        server.queue(Reply::json(200, &json!({"answers": {}})));
        let criteria: Vec<String> = (0..levels).map(|level| level.to_string()).collect();
        let extra = json!({"questions": {"q": {"type": "score", "criteria": criteria}}});
        send(&server, "decisions", request(user("t"), extra))
            .await
            .unwrap();
        assert_eq!(server.requests().len(), 1, "{levels} levels");
    }
}

#[tokio::test]
async fn scaledown_answer_without_counts_settles_on_an_estimate_never_at_zero() {
    for (model, extra, payload) in [
        ("summarize", json!({}), json!({"summary": "s"})),
        (
            "decisions",
            json!({"questions": questions()}),
            json!({"answers": {}, "usage": {"output_tokens": 1}}),
        ),
    ] {
        let server = RecordingServer::start().await.unwrap();
        server.queue(Reply::json(200, &payload));
        let (_, usage) = send(&server, model, request(user("t"), extra))
            .await
            .unwrap();
        assert_eq!(usage.usage_source, UsageSource::Estimated, "{model}");
    }
}

#[tokio::test]
async fn scaledown_summarize_splits_instructions_text_and_the_cap() {
    for role in ["system", "developer"] {
        let server = RecordingServer::start().await.unwrap();
        let payload = json!({"summary": "terse", "input_tokens": 78});
        server.queue(Reply::json(200, &payload));
        let messages = json!([
            {"role": role, "content": "Be terse."},
            {"role": "user", "content": "a long document"}
        ]);
        let (text, usage) = send(
            &server,
            "summarize",
            request(messages, json!({"max_completion_tokens": 40})),
        )
        .await
        .unwrap();
        assert_eq!(
            server.requests()[0].json(),
            json!({"text": "a long document", "instructions": "Be terse.", "max_tokens": 40})
        );
        assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), payload);
        assert_eq!((usage.input_uncached, usage.output_text), (78, 0));
    }
}

#[tokio::test]
async fn scaledown_compress_puts_earlier_messages_in_context_and_defaults_the_rate() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"results": {"compressed_prompt": "short", "original_prompt_tokens": 900}}),
    ));
    let messages = json!([
        {"role": "system", "content": "background"},
        {"role": "assistant", "content": "more"},
        {"role": "user", "content": "the question"}
    ]);
    let (_, usage) = send(&server, "compress", request(messages.clone(), json!({})))
        .await
        .unwrap();
    assert_eq!(
        server.requests()[0].json(),
        json!({"context": "background\n\nmore", "prompt": "the question", "scaledown": {"rate": "auto"}})
    );
    assert_eq!(usage.input_uncached, 900, "the fallback count");

    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"results": {"original_prompt_tokens": 900}, "input_tokens": 52}),
    ));
    let (_, usage) = send(
        &server,
        "compress",
        request(messages, json!({"compression_rate": 0.5})),
    )
    .await
    .unwrap();
    assert_eq!(
        server.requests()[0].json()["scaledown"],
        json!({"rate": 0.5})
    );
    assert_eq!(usage.input_uncached, 52, "the top-level count first");
}

#[tokio::test]
async fn scaledown_extract_maps_the_schema_to_entities_and_answers_the_clean_fields() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({
            "entities": [{"type": "vendor", "text": "Northwind"}, {"type": "vendor", "text": "later"}],
            "structured_result": {
                "address": {"city": {"_value": "Paris", "_span_anchor": "in Paris"}, "city_span_anchor": "x"},
                "line_items": [{"sku": "a", "sku_span_anchor": "s"}, {"sku": {"_value": "b"}}]
            },
            "input_tokens": 171
        }),
    ));
    let schema = json!({
        "type": "object",
        "properties": {
            "vendor": {"type": "string", "description": "company that issued the invoice"},
            "notes": {"type": "string"},
            "address": {"type": "object", "properties": {"city": {"type": "string", "description": "city name"}}},
            "line_items": {
                "type": "array",
                "items": {"type": "object", "properties": {"sku": {"type": "string", "description": "item code"}}}
            }
        }
    });
    let mut extra = schema_format(schema);
    extra["threshold"] = json!(0.4);
    extra["top_n"] = json!(2);
    let (text, usage) = send(
        &server,
        "extract",
        request(user("Invoice from Northwind."), extra),
    )
    .await
    .unwrap();
    assert_eq!(
        server.requests()[0].json(),
        json!({
            "text": "Invoice from Northwind.",
            "entities": {
                "vendor": "company that issued the invoice",
                "notes": "notes",
                "address": {"city": "city name"},
                "line_items": [{"sku": "item code"}]
            },
            "threshold": 0.4,
            "top_n": 2
        })
    );
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        json!({"vendor": "Northwind", "address": {"city": "Paris"}, "line_items": [{"sku": "a"}, {"sku": "b"}]})
    );
    assert_eq!((usage.input_uncached, usage.output_text), (171, 0));
}

#[tokio::test]
async fn scaledown_extract_follows_local_refs_and_cuts_a_cycle() {
    let body = extract_body(json!({
        "type": "object",
        "$defs": {"Node": {"type": "object", "properties": {"a": {"$ref": "#/$defs/Node"}, "b": {"$ref": "#/$defs/Node"}}}},
        "properties": {
            "root": {"$ref": "#/$defs/Node"},
            "maybe": {"anyOf": [{"$ref": "#/definitions/a~1b"}, {"type": "null"}], "description": "outer"},
            "escaped": {"$ref": "#/definitions/sp%20ace"}
        },
        "definitions": {
            "a/b": {"type": "object", "properties": {"x": {"type": "string"}}},
            "sp ace": {"type": "string", "description": "spaced"}
        }
    }))
    .await
    .unwrap();
    assert_eq!(
        body["entities"],
        json!({"root": {"a": "a", "b": "b"}, "maybe": {"x": "x"}, "escaped": "spaced"})
    );
}

#[tokio::test]
async fn scaledown_extract_refuses_schemas_it_cannot_map_before_sending() {
    let chain: serde_json::Map<String, Value> = (0..40)
        .map(|i| {
            (
                format!("D{i}"),
                json!({"$ref": format!("#/$defs/D{}", i + 1)}),
            )
        })
        .chain(std::iter::once((
            "D40".to_owned(),
            json!({"type": "string"}),
        )))
        .collect();
    let mut deep = json!({"type": "string"});
    for _ in 0..40 {
        deep = json!({"type": "object", "properties": {"x": deep}});
    }
    let fanout: serde_json::Map<String, Value> = (0..10)
        .map(|level| {
            let children: serde_json::Map<String, Value> = ["a", "b", "c", "d"]
                .iter()
                .map(|name| {
                    (
                        (*name).to_owned(),
                        json!({"$ref": format!("#/$defs/L{}", level + 1)}),
                    )
                })
                .collect();
            (
                format!("L{level}"),
                json!({"type": "object", "properties": children}),
            )
        })
        .chain(std::iter::once((
            "L10".to_owned(),
            json!({"type": "string"}),
        )))
        .collect();
    let cases = [
        ("no properties", json!({"type": "object"})),
        (
            "empty properties",
            json!({"type": "object", "properties": {}}),
        ),
        (
            "ref chain",
            json!({"$defs": chain, "properties": {"f": {"$ref": "#/$defs/D0"}}}),
        ),
        (
            "too deep",
            json!({"type": "object", "properties": {"root": deep}}),
        ),
        (
            "entity budget",
            json!({"$defs": fanout, "properties": {"root": {"$ref": "#/$defs/L0"}}}),
        ),
        (
            "remote ref",
            json!({"properties": {"f": {"$ref": "https://example.com/s.json"}}}),
        ),
        (
            "ref without pointer",
            json!({"properties": {"f": {"$ref": "#name"}}}),
        ),
        (
            "unresolvable ref",
            json!({"properties": {"f": {"$ref": "#/$defs/missing"}}}),
        ),
        (
            "ref with siblings",
            json!({"$defs": {"A": {"type": "string"}}, "properties": {"f": {"$ref": "#/$defs/A", "type": "string"}}}),
        ),
        (
            "allOf",
            json!({"properties": {"f": {"allOf": [{"type": "string"}]}}}),
        ),
        (
            "nullable with siblings",
            json!({"properties": {"f": {"anyOf": [{"type": "string"}, {"type": "null"}], "type": "string"}}}),
        ),
        (
            "three branches",
            json!({"properties": {"f": {"oneOf": [{"type": "string"}, {"type": "null"}, {"type": "integer"}]}}}),
        ),
        (
            "two non-null branches",
            json!({"properties": {"f": {"anyOf": [{"type": "string"}, {"type": "integer"}]}}}),
        ),
    ];
    for (case, schema) in cases {
        let server = RecordingServer::start().await.unwrap();
        let error = send(
            &server,
            "extract",
            request(user("t"), schema_format(schema)),
        )
        .await
        .unwrap_err();
        assert_refused_unsent(&error, &server, case);
    }
    let server = RecordingServer::start().await.unwrap();
    let strict = json!({"response_format": {"type": "json_schema", "json_schema": {
        "name": "i", "strict": true, "schema": {"properties": {"f": {"type": "string"}}}}}});
    let error = send(&server, "extract", request(user("t"), strict))
        .await
        .unwrap_err();
    assert_refused_unsent(&error, &server, "strict");
    let server = RecordingServer::start().await.unwrap();
    let error = send(&server, "extract", request(user("t"), json!({})))
        .await
        .unwrap_err();
    assert_refused_unsent(&error, &server, "no response_format");
}

#[tokio::test]
async fn scaledown_refuses_extra_parameters_outside_the_operations_allowlist_whatever_the_policy() {
    let drop = DeploymentParams {
        unsupported_params: UnsupportedPolicy::Drop,
        ..DeploymentParams::default()
    };
    for (model, extra) in [
        ("summarize", json!({"text": "smuggled"})),
        ("summarize", json!({"labels": labels()})),
        ("compress", json!({"prompt": "smuggled"})),
        ("extract", json!({"state": {"text": "x"}})),
        ("classify", json!({"labels": labels(), "document": "x"})),
        (
            "decisions",
            json!({"questions": questions(), "compression_rate": 0.5}),
        ),
    ] {
        for params in [DeploymentParams::default(), drop.clone()] {
            let server = RecordingServer::start().await.unwrap();
            let error = chat_on(
                &server,
                "",
                model,
                params,
                request(user("t"), extra.clone()),
            )
            .await
            .unwrap_err();
            assert_refused_unsent(&error, &server, &format!("{model} {extra}"));
        }
    }
}

#[tokio::test]
async fn scaledown_openai_parameters_follow_the_operation_and_the_deployment_policy() {
    for (model, extra) in [
        ("classify", json!({"labels": labels(), "temperature": 0.2})),
        (
            "decisions",
            json!({"questions": questions(), "max_tokens": 5}),
        ),
        ("compress", json!({"response_format": {"type": "text"}})),
        (
            "summarize",
            json!({"tools": [{"type": "function", "function": {"name": "f"}}]}),
        ),
    ] {
        let server = RecordingServer::start().await.unwrap();
        let error = send(&server, model, request(user("t"), extra.clone()))
            .await
            .unwrap_err();
        assert_refused_unsent(&error, &server, &format!("{model} {extra}"));
    }
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"label": "billing", "input_tokens": 2}),
    ));
    let drop = DeploymentParams {
        unsupported_params: UnsupportedPolicy::Drop,
        ..DeploymentParams::default()
    };
    chat_on(
        &server,
        "",
        "classify",
        drop,
        request(user("t"), json!({"labels": labels(), "temperature": 0.2})),
    )
    .await
    .unwrap();
    assert_eq!(
        server.requests()[0].json(),
        json!({"text": "t", "labels": labels()}),
        "a dropped parameter is not sent"
    );
}

#[tokio::test]
async fn scaledown_refuses_what_it_cannot_express_before_sending() {
    let image = json!([{"role": "user", "content": [
        {"type": "text", "text": "t"}, {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
    ]}]);
    let system = json!([{"role": "system", "content": "s"}, {"role": "user", "content": "t"}]);
    let developer =
        json!([{"role": "developer", "content": "s"}, {"role": "user", "content": "t"}]);
    let no_user = json!([{"role": "assistant", "content": "t"}]);
    let empty_user = json!([{"role": "user", "content": "t"}, {"role": "user", "content": ""}]);
    for (model, messages, extra) in [
        ("summarize", image, json!({})),
        ("classify", system.clone(), json!({"labels": labels()})),
        ("decisions", developer, json!({"questions": questions()})),
        (
            "extract",
            system,
            schema_format(json!({"properties": {"f": {}}})),
        ),
        ("summarize", no_user, json!({})),
        ("compress", empty_user, json!({})),
        ("rank", user("t"), json!({})),
        ("summarize", user("t"), json!({"stream": true})),
    ] {
        let server = RecordingServer::start().await.unwrap();
        let error = send(&server, model, request(messages, extra))
            .await
            .unwrap_err();
        assert_refused_unsent(&error, &server, model);
    }
    assert!(adapter().ports().completions.is_none());
}

#[tokio::test]
async fn scaledown_unreadable_answers_fail_as_sent_server_errors() {
    for (model, extra, reply) in [
        (
            "summarize",
            json!({}),
            Reply::bytes("text/html", b"<html>bad gateway</html>"),
        ),
        ("summarize", json!({}), Reply::json(200, &json!({}))),
        ("summarize", json!({}), Reply::json(200, &json!([1]))),
        (
            "summarize",
            json!({}),
            Reply::json(200, &json!({"summary": "s", "input_tokens": -1})),
        ),
        (
            "compress",
            json!({}),
            Reply::json(200, &json!({"input_tokens": "12"})),
        ),
        (
            "decisions",
            json!({"questions": questions()}),
            Reply::json(200, &json!({"model": "classify-1"})),
        ),
        (
            "decisions",
            json!({"questions": questions()}),
            Reply::json(200, &json!({"answers": null})),
        ),
        (
            "decisions",
            json!({"questions": questions()}),
            Reply::json(200, &json!({"answers": {}, "usage": {"input_tokens": 1.5}})),
        ),
    ] {
        let server = RecordingServer::start().await.unwrap();
        server.queue(reply);
        let error = send(&server, model, request(user("t"), extra))
            .await
            .unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, true),
            "{model}: {error:?}"
        );
    }
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(402, &json!({"detail": "payment required"})));
    let error = send(&server, "summarize", request(user("t"), json!({})))
        .await
        .unwrap_err();
    assert!(error.sent);
    assert_eq!(error.status, Some(402));
}
