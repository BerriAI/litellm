//! Manus agent tasks over the responses protocol (design §7.3.5, plan P5 Task 33,
//! [用户裁定 2026-12-04：ruling 28]): the request Manus takes, the answer read back, the fake
//! stream, and billing by the one task a call starts, never by a usage defaulted to zero. The
//! upstream is `RecordingServer`, whose answers follow the reference gateway
//! (`litellm/llms/manus/responses/transformation.py`, git a713ed6bab), reference behaviour, not
//! recorded.

use std::collections::BTreeMap;
use std::sync::Arc;

use futures_util::StreamExt;
use litellm_domain::cost::bound::PRICE_REQUIRED;
use litellm_domain::cost::catalog::{Capabilities, CatalogEntry};
use litellm_domain::cost::lower::lower_entry;
use litellm_domain::cost::meter::{InputUnit, Meter};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::money::Quantity;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::{DeploymentParams, UnsupportedPolicy};
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_providers_native::manus::{
    ManusAdapter, PROVIDER_ID, TASK_UNIT, adapter, agent_profile, one_task, responses_url,
};
use litellm_infra_providers_native::rest::RestDeps;
use litellm_ports::provider::{
    CostBoundProvider, FrozenBody, Outcome, PriceLookup, Protocol, Provider, ProviderId,
    ResolvedCredentials, ResponsesProvider, StreamItem, UpstreamError,
};
use litellm_protocol::responses;
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use url::Url;

use super::azure_ai::{
    FixedClock, KEY, base_of, call, deployment_row, deployment_view, loopback, with_provider_params,
};
use super::p5_services::frozen;
use super::wire::price;

const MODEL: &str = "manus/manus-1.6";

/// Prices every model with one hand-written catalog row, or none.
struct Rows(Option<Value>);

impl PriceLookup for Rows {
    fn model(&self, _: &PriceVersion, _: &ProviderId, _: &str) -> Option<Arc<CatalogEntry>> {
        self.0.as_ref().map(|row| {
            Arc::new(CatalogEntry {
                lowered: lower_entry(row.as_object().unwrap()).unwrap(),
                capabilities: Capabilities::default(),
            })
        })
    }
}

fn manus(prices: Option<Value>) -> ManusAdapter {
    adapter(RestDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: loopback(),
        prices: Arc::new(Rows(prices)),
        clock: Arc::new(FixedClock),
        ids: Arc::new(litellm_app::UlidGen),
    })
}

fn priced() -> Option<Value> {
    Some(json!({"input_cost_per_task": 0.5}))
}

fn request(extra: Value) -> responses::Request {
    let mut body = json!({"model": MODEL, "input": "Plan a trip to Lisbon"});
    if let (Some(target), Value::Object(extra)) = (body.as_object_mut(), extra) {
        target.extend(extra);
    }
    serde_json::from_value(body).unwrap()
}

fn reject() -> DeploymentParams {
    DeploymentParams {
        unsupported_params: UnsupportedPolicy::Reject,
        ..with_provider_params(&[])
    }
}

fn drop_unsupported() -> DeploymentParams {
    DeploymentParams {
        unsupported_params: UnsupportedPolicy::Drop,
        ..with_provider_params(&[])
    }
}

fn task_answer(status: &str) -> Value {
    json!({
        "id": "task_1",
        "object": "response",
        "createdAt": "2026-12-04T10:00:00Z",
        "model": "manus-1.6",
        "status": status,
        "output": [{
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Day 1: Alfama.", "annotations": []}],
        }],
    })
}

async fn respond(
    adapter: &ManusAdapter,
    base: &str,
    params: DeploymentParams,
    request: responses::Request,
) -> Result<Outcome<responses::Response, responses::StreamEvent>, UpstreamError> {
    let row = deployment_row(PROVIDER_ID, base, MODEL, params);
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
    let span = tracing::Span::none();
    adapter.responses(call(request, &view, &creds, &span)).await
}

fn task_usage() -> Usage {
    Usage {
        service: BTreeMap::from([(ServiceUnit::Tasks, Quantity::from_u64(1))]),
        usage_source: UsageSource::Upstream,
        ..Usage::default()
    }
}

#[tokio::test]
async fn a_task_carries_the_key_header_the_agent_profile_and_task_mode() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &task_answer("completed")));
    let adapter = manus(priced());
    let outcome = respond(
        &adapter,
        &server.base_url(),
        reject(),
        request(json!({"instructions": "Be brief", "metadata": {"trip": "1"}})),
    )
    .await
    .unwrap();
    let Outcome::Complete(response, usage) = outcome else {
        panic!("a complete answer was expected");
    };
    assert_eq!(response.id, "task_1");
    assert_eq!(
        response.created_at.map(|n| n.to_string()),
        Some("1796378400".to_owned())
    );
    assert_eq!(usage, task_usage());
    assert_eq!(usage, one_task());
    let sent = server.requests();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].method, "POST");
    assert_eq!(sent[0].path, "/v1/responses");
    assert_eq!(sent[0].header("api_key"), Some(KEY));
    assert_eq!(sent[0].header("authorization"), None);
    assert_eq!(
        sent[0].json(),
        json!({
            "model": "manus-1.6",
            "input": "Plan a trip to Lisbon",
            "instructions": "Be brief",
            "metadata": {"trip": "1"},
            "task_mode": "agent",
            "agent_profile": "manus-1.6",
        })
    );
}

#[test]
fn a_base_ending_in_v1_takes_responses_and_the_profile_drops_the_manus_prefix() {
    let at = |base: &str| responses_url(&Url::parse(base).unwrap()).to_string();
    assert_eq!(
        at("https://api.manus.im"),
        "https://api.manus.im/v1/responses"
    );
    assert_eq!(
        at("https://api.manus.im/"),
        "https://api.manus.im/v1/responses"
    );
    assert_eq!(
        at("https://api.manus.im/v1"),
        "https://api.manus.im/v1/responses"
    );
    assert_eq!(
        at("https://api.manus.im/v1/"),
        "https://api.manus.im/v1/responses"
    );
    assert_eq!(agent_profile("manus/manus-1.6-max"), "manus-1.6-max");
    assert_eq!(agent_profile("manus-1.6-lite"), "manus-1.6-lite");
}

#[tokio::test]
async fn an_answer_without_usage_is_billed_one_task_never_zero_tokens() {
    let server = RecordingServer::start().await.unwrap();
    let mut answer = task_answer("running");
    answer.as_object_mut().unwrap().remove("id");
    answer.as_object_mut().unwrap().remove("output");
    server.queue(Reply::json(200, &answer));
    let adapter = manus(priced());
    let Outcome::Complete(response, usage) =
        respond(&adapter, &server.base_url(), reject(), request(json!({})))
            .await
            .unwrap()
    else {
        panic!("a complete answer was expected");
    };
    assert!(response.id.starts_with("resp_"), "{}", response.id);
    assert!(response.output.is_empty());
    assert!(response.usage.is_absent());
    assert_eq!(
        usage.service.get(&ServiceUnit::Tasks),
        Some(&Quantity::from_u64(1))
    );
    assert_eq!(usage.usage_source, UsageSource::Upstream);
}

#[tokio::test]
async fn an_unsupported_parameter_is_refused_or_dropped_by_the_deployment_policy() {
    let server = RecordingServer::start().await.unwrap();
    let adapter = manus(priced());
    let refused = respond(
        &adapter,
        &server.base_url(),
        reject(),
        request(json!({"service_tier": "flex"})),
    )
    .await
    .unwrap_err();
    assert_eq!(
        (refused.class, refused.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert!(server.requests().is_empty());
    server.queue(Reply::json(200, &task_answer("completed")));
    respond(
        &adapter,
        &server.base_url(),
        drop_unsupported(),
        request(json!({"service_tier": "flex", "temperature": 0.2})),
    )
    .await
    .unwrap();
    let body = server.requests()[0].json();
    assert_eq!(body.get("service_tier"), None);
    assert_eq!(body["temperature"], json!(0.2));
}

#[tokio::test]
async fn a_stream_call_is_answered_whole_and_relayed_as_events_with_the_task_usage() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &task_answer("completed")));
    let adapter = manus(priced());
    let Outcome::Stream(stream) = respond(
        &adapter,
        &server.base_url(),
        reject(),
        request(json!({"stream": true})),
    )
    .await
    .unwrap() else {
        panic!("a stream was expected");
    };
    let items: Vec<StreamItem<responses::StreamEvent>> = stream
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .map(Result::unwrap)
        .collect();
    let kinds: Vec<String> = items
        .iter()
        .filter_map(|item| match item {
            StreamItem::Event(event) => Some(event.kind.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(
        kinds,
        [
            "response.created",
            "response.output_text.delta",
            "response.completed"
        ]
    );
    let StreamItem::Event(delta) = &items[1] else {
        panic!("a delta event");
    };
    assert_eq!(delta.data["delta"], json!("Day 1: Alfama."));
    assert!(matches!(items.last(), Some(StreamItem::Usage(usage)) if *usage == task_usage()));
    let body = server.requests()[0].json();
    assert_eq!(body.get("stream"), None, "Manus answers whole");
}

#[tokio::test]
async fn a_failed_task_ends_its_stream_with_response_failed() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &task_answer("failed")));
    let adapter = manus(priced());
    let Outcome::Stream(stream) = respond(
        &adapter,
        &server.base_url(),
        reject(),
        request(json!({"stream": true})),
    )
    .await
    .unwrap() else {
        panic!("a stream was expected");
    };
    let last_event = stream
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .map(Result::unwrap)
        .filter_map(|item| match item {
            StreamItem::Event(event) => Some(event),
            _ => None,
        })
        .collect::<Vec<_>>()
        .pop()
        .unwrap();
    assert_eq!(last_event.kind, "response.failed");
    assert!(last_event.is_failure());
}

#[tokio::test]
async fn an_answer_that_is_not_a_responses_object_is_malformed_and_errors_keep_their_status() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &json!(["not", "an", "object"])));
    server.queue(Reply::json(401, &json!({"error": "invalid key"})));
    let adapter = manus(priced());
    let malformed = respond(&adapter, &server.base_url(), reject(), request(json!({})))
        .await
        .unwrap_err();
    assert_eq!(
        (malformed.class, malformed.sent),
        (UpstreamErrorClass::Server, true)
    );
    let denied = respond(&adapter, &server.base_url(), reject(), request(json!({})))
        .await
        .unwrap_err();
    assert_eq!(
        (denied.class, denied.status, denied.sent),
        (UpstreamErrorClass::Auth, Some(401), true)
    );
}

#[test]
fn a_priced_task_is_bounded_at_one_task_and_an_unpriced_one_is_refused_under_every_scope() {
    let row = deployment_row(PROVIDER_ID, "https://api.manus.im", MODEL, reject());
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let req = frozen(FrozenBody::Responses(request(json!({}))));
    let bound = manus(priced()).bound(&view, &req, &price()).unwrap();
    assert_eq!(bound.amount.amount().to_string(), "0.5");
    assert_eq!(
        bound.units.get(&Meter::Input(InputUnit::Task)),
        Some(&Quantity::from_u64(1))
    );
    for prices in [None, Some(json!({"input_cost_per_token": 0.000001}))] {
        let refused = manus(prices).bound(&view, &req, &price()).unwrap_err();
        assert_eq!((refused.unit, refused.reason), (TASK_UNIT, PRICE_REQUIRED));
        assert!(refused.refused_under_every_scope());
    }
    let free = manus(Some(json!({"input_cost_per_task": 0.0})))
        .bound(&view, &req, &price())
        .unwrap();
    assert!(
        free.amount.amount().is_zero(),
        "an explicit 0.0 price is free"
    );
}

#[test]
fn the_key_travels_in_the_api_key_header_and_only_responses_is_served() {
    let adapter = manus(priced());
    let ResolvedCredentials::Header { name, value } =
        adapter.credentials_for(&SecretValue::new("k")).unwrap()
    else {
        panic!("a header credential");
    };
    assert_eq!(name.as_str(), "api_key");
    assert_eq!(value.expose(), "k");
    let row = deployment_row(PROVIDER_ID, "https://api.manus.im", MODEL, reject());
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let caps = adapter.capabilities(&view);
    assert_eq!(
        caps.native.iter().collect::<Vec<_>>(),
        vec![Protocol::Responses]
    );
    let ports = adapter.ports();
    assert!(ports.responses.is_some() && ports.chat.is_none());
}
