//! The `otel` driver (design §8.19.7, plan Task 21): the two OTLP/HTTP encodings, the refusal of
//! gRPC, the exporters shared by endpoint and headers instead of by tenant, how the receiver's
//! answer is counted, and the rules every destination driver keeps (https for tenants, secrets
//! only from the credential, no content, fixed reasons).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::billing::{
    ChargePolicy, CredentialSource, OperationRole, SettlementBasis, Slot, UsageOrigin,
};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    ApiKeyId, CatalogVersionId, DeploymentId, EventId, IntegrationId, ModelGroupId, OperationId,
    OrgId, RequestId, TeamId,
};
use litellm_domain::integrations::{
    DeliveryError, EventBody, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
    LegacyTarget, legacy_target,
};
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_domain::usage::event::{ErrorClass, Timeline, TraceRef, UsageEvent, UsageEventStatus};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_integrations_core::schema::ManifestSchemas;
use litellm_infra_integrations_core::{DriverDeps, EgressConfig, EgressFactory};
use litellm_infra_integrations_tracing::otlp::OtlpDriver;
use litellm_infra_integrations_tracing::otlp::config::{Mapper, OtlpConfig, OtlpProtocol};
use litellm_infra_integrations_tracing::otlp::encode::{spans_to_json, spans_to_protobuf};
use litellm_infra_integrations_tracing::otlp::export::ExporterPool;
use litellm_infra_integrations_tracing::otlp::span::{AttrValue, Span, SpanKind, SpanStatus};
use litellm_infra_integrations_tracing::otlp::span_synth::{SynthOptions, synthesize};
use litellm_ports::egress::{Egress, EgressProvider};
use litellm_ports::integration::{
    ConfigError, ConfigSchemas, DeliveryCx, IntegrationDriver, ResolvedConfig,
};
use litellm_test_suite::fake_destination::{Behavior, FakeDestination, Received};
use litellm_test_suite::http_fixture::StaticResolver;
use litellm_test_suite::workspace_root;
use litellm_util::secret::SecretValue;
use opentelemetry_proto::tonic::collector::trace::v1::{
    ExportTracePartialSuccess, ExportTraceServiceRequest, ExportTraceServiceResponse,
};
use opentelemetry_proto::tonic::common::v1::any_value;
use opentelemetry_proto::tonic::trace::v1::Span as WireSpan;
use opentelemetry_proto::tonic::trace::v1::status::StatusCode;
use prost::Message;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use crate::support::bounded;

const PROTOCOLS: [&str; 2] = ["http/protobuf", "http/json"];
const SECRET: &str = "otlp-secret-canary-7741";

fn u(n: u64) -> Ulid {
    Ulid::from_parts(n, u128::from(n))
}

pub(super) fn usage(n: u64) -> UsageEvent {
    UsageEvent {
        event_id: EventId::new(u(n)),
        operation_id: OperationId::new(u(n + 1000)),
        request_id: RequestId::from_ulid(u(n + 2000)),
        attempt_index: 0,
        part_index: 0,
        slot: Slot::PRIMARY,
        role: OperationRole::Primary,
        origin: UsageOrigin::User,
        parent_operation_id: None,
        parent_request_id: None,
        org: OrgId::new(u(4)),
        team: TeamId::new(u(5)),
        project: None,
        key: Some(ApiKeyId::new(u(9))),
        user: None,
        end_user: None,
        tags: vec!["CANARY-TAG".to_owned()],
        resource: ResourceRef::ModelGroup(ModelGroupId::new(u(6))),
        charge: ChargePolicy::Billable,
        settlement_basis: Some(SettlementBasis::Authoritative),
        price_version: PriceVersion {
            catalog: CatalogVersionId::new(u(7)),
            overrides: OverridesRevision(3),
        },
        cost: Money::new(Decimal::new(12, 2)),
        price_missing: false,
        status: UsageEventStatus::Settled,
        detail: UsageDetail::Llm {
            requested_group: ModelGroupId::new(u(6)),
            served_group: ModelGroupId::new(u(6)),
            deployment: DeploymentId::new(u(8)),
            provider: "openai".to_owned(),
            captured_model: None,
            usage: Usage::default(),
            cache_hit: false,
        },
        session_id: None,
        credential_source: Some(CredentialSource::Deployment),
        event_at: "2026-11-01T00:00:00Z".parse().unwrap(),
        trace: None,
        timeline: None,
        error: None,
        adjusts_event_id: None,
        controls: None,
        imported: false,
        agent_actor_id: None,
        agent_target_id: None,
        agent_billing_id: None,
    }
}

pub(super) fn wrap(kind: EventKind, usage: UsageEvent, seq: u64) -> IntegrationEvent {
    IntegrationEvent {
        schema_version: 1,
        seq,
        event_id: usage.event_id,
        kind,
        org: Some(usage.org),
        team: Some(usage.team),
        key: usage.key,
        body: EventBody::Usage(Box::new(usage)),
        content: None,
    }
}

pub(super) fn usage_batch(count: u64) -> Vec<IntegrationEvent> {
    (1..=count)
        .map(|n| wrap(EventKind::Usage, usage(n), n))
        .collect()
}

fn other_event(kind: EventKind, seq: u64) -> IntegrationEvent {
    IntegrationEvent {
        schema_version: 1,
        seq,
        event_id: EventId::new(Ulid::new()),
        kind,
        org: None,
        team: None,
        key: None,
        body: EventBody::Other(json!({ "n": seq })),
        content: None,
    }
}

fn tenant_scopes() -> [(&'static str, IntegrationScope); 3] {
    let org = OrgId::new(Ulid::new());
    let team = TeamId::new(Ulid::new());
    [
        ("org", IntegrationScope::Org(org)),
        ("team", IntegrationScope::Team { org, team }),
        (
            "key",
            IntegrationScope::Key {
                org,
                team,
                key: ApiKeyId::new(Ulid::new()),
            },
        ),
    ]
}

pub(super) fn factory() -> EgressFactory {
    EgressFactory::new(
        Arc::new(
            HttpClients::with_resolver(HttpConfig::default(), Arc::new(StaticResolver::default()))
                .unwrap(),
        ),
        EgressConfig {
            allow_private: vec!["127.0.0.0/8".parse().unwrap()],
            request_timeout: Duration::from_secs(10),
        },
    )
}

fn secrets_of(pairs: &[(&str, &str)]) -> BTreeMap<String, SecretValue> {
    pairs
        .iter()
        .map(|(name, value)| ((*name).to_owned(), SecretValue::new(*value)))
        .collect()
}

fn resolved(scope: IntegrationScope, config: &Value, secrets: &[(&str, &str)]) -> ResolvedConfig {
    ResolvedConfig {
        id: IntegrationId::new(Ulid::new()),
        kind: IntegrationKind::Otel,
        scope,
        config: config.clone(),
        secrets: secrets_of(secrets),
    }
}

fn platform_egress(config: &Value) -> Arc<dyn Egress> {
    let endpoint = config["endpoint"]
        .as_str()
        .and_then(|text| Url::parse(text).ok())
        .unwrap_or_else(|| Url::parse("http://127.0.0.1:9/").unwrap());
    factory()
        .egress_for(&IntegrationScope::Global, &endpoint, None)
        .unwrap()
}

struct Site {
    driver: OtlpDriver,
    egress: Arc<dyn Egress>,
}

impl Site {
    fn new(config: &Value) -> Self {
        Self {
            driver: OtlpDriver::new(&DriverDeps::default()),
            egress: platform_egress(config),
        }
    }

    async fn deliver(
        &self,
        config: &Value,
        scope: IntegrationScope,
        secrets: &[(&str, &str)],
        batch: &[IntegrationEvent],
    ) -> Result<(), DeliveryError> {
        let cfg = resolved(scope, config, secrets);
        let cx = DeliveryCx {
            cfg: &cfg,
            egress: self.egress.as_ref(),
            now: Timestamp::now(),
        };
        bounded(self.driver.send(&cx, batch)).await
    }

    async fn validate(
        &self,
        config: &Value,
        scope: IntegrationScope,
        secrets: &[(&str, &str)],
    ) -> Result<(), ConfigError> {
        let cfg = resolved(scope, config, secrets);
        let cx = DeliveryCx {
            cfg: &cfg,
            egress: self.egress.as_ref(),
            now: Timestamp::now(),
        };
        bounded(self.driver.validate(&cx)).await
    }
}

pub(super) async fn deliver(
    config: &Value,
    scope: IntegrationScope,
    secrets: &[(&str, &str)],
    batch: &[IntegrationEvent],
) -> Result<(), DeliveryError> {
    Site::new(config)
        .deliver(config, scope, secrets, batch)
        .await
}

pub(super) async fn validate(
    config: &Value,
    scope: IntegrationScope,
    secrets: &[(&str, &str)],
) -> Result<(), ConfigError> {
    Site::new(config).validate(config, scope, secrets).await
}

pub(super) fn config_of(dest: &FakeDestination, protocol: &str) -> Value {
    json!({ "endpoint": dest.endpoint(), "protocol": protocol })
}

pub(super) fn header<'a>(request: &'a Received, name: &str) -> Option<&'a str> {
    request
        .headers
        .get(name)
        .and_then(|value| value.to_str().ok())
}

pub(super) fn decode(request: &Received) -> ExportTraceServiceRequest {
    match header(request, "content-type") {
        Some("application/x-protobuf") => {
            ExportTraceServiceRequest::decode(request.body.as_ref()).unwrap()
        }
        Some("application/json") => {
            let mut raw: Value = serde_json::from_slice(&request.body).unwrap();
            drop_doubles(&mut raw);
            serde_json::from_value(raw).unwrap()
        }
        other => panic!("unexpected content type {other:?}"),
    }
}

fn drop_doubles(value: &mut Value) {
    match value {
        Value::Array(items) => {
            items.retain(|item| item.pointer("/value/doubleValue").is_none());
            items.iter_mut().for_each(drop_doubles);
        }
        Value::Object(fields) => fields.values_mut().for_each(drop_doubles),
        _ => {}
    }
}

pub(super) fn wire_spans(request: &ExportTraceServiceRequest) -> Vec<&WireSpan> {
    request
        .resource_spans
        .iter()
        .flat_map(|resource| &resource.scope_spans)
        .flat_map(|scope| &scope.spans)
        .collect()
}

pub(super) fn attribute<'a>(span: &'a WireSpan, key: &str) -> Option<&'a any_value::Value> {
    span.attributes
        .iter()
        .find(|pair| pair.key == key)
        .and_then(|pair| pair.value.as_ref())
        .and_then(|value| value.value.as_ref())
}

fn sample_spans() -> Vec<Span> {
    vec![
        Span {
            trace_id: [1; 16],
            span_id: [2; 8],
            parent_span_id: Some([3; 8]),
            name: "provider.call".to_owned(),
            kind: SpanKind::Client,
            start_unix_nano: 1_700_000_000_000_000_000,
            end_unix_nano: 1_700_000_000_500_000_000,
            attributes: vec![
                ("a.text".to_owned(), AttrValue::Str("value".to_owned())),
                ("a.int".to_owned(), AttrValue::Int(-7)),
                ("a.flag".to_owned(), AttrValue::Bool(true)),
                ("a.ratio".to_owned(), AttrValue::Double(1.5)),
            ],
            status: SpanStatus::Error,
        },
        Span {
            trace_id: [9; 16],
            span_id: [8; 8],
            parent_span_id: None,
            name: "request".to_owned(),
            kind: SpanKind::Internal,
            start_unix_nano: 1_700_000_001_000_000_000,
            end_unix_nano: 1_700_000_000_000_000_000,
            attributes: Vec::new(),
            status: SpanStatus::Unset,
        },
    ]
}

fn assert_matches_spans(request: &ExportTraceServiceRequest, spans: &[Span]) {
    let decoded = wire_spans(request);
    assert_eq!(decoded.len(), spans.len());
    for (wire, span) in decoded.iter().zip(spans) {
        assert_eq!(wire.trace_id, span.trace_id.to_vec());
        assert_eq!(wire.span_id, span.span_id.to_vec());
        assert_eq!(
            wire.parent_span_id,
            span.parent_span_id
                .map(|id| id.to_vec())
                .unwrap_or_default()
        );
        assert_eq!(wire.name, span.name);
        assert_eq!(wire.start_time_unix_nano, span.start_unix_nano);
        assert_eq!(
            wire.end_time_unix_nano,
            span.end_unix_nano.max(span.start_unix_nano)
        );
        assert_eq!(wire.attributes.len(), span.attributes.len());
        for (key, value) in &span.attributes {
            let found = attribute(wire, key).unwrap();
            match value {
                AttrValue::Str(text) => {
                    assert_eq!(found, &any_value::Value::StringValue(text.clone()))
                }
                AttrValue::Int(number) => {
                    assert_eq!(found, &any_value::Value::IntValue(*number))
                }
                AttrValue::Bool(flag) => assert_eq!(found, &any_value::Value::BoolValue(*flag)),
                AttrValue::Double(number) => {
                    assert_eq!(found, &any_value::Value::DoubleValue(*number))
                }
            }
        }
        let status = wire.status.as_ref().unwrap();
        assert!(status.message.is_empty(), "a status never carries text");
        let expected = match span.status {
            SpanStatus::Unset => StatusCode::Unset,
            SpanStatus::Ok => StatusCode::Ok,
            SpanStatus::Error => StatusCode::Error,
        };
        assert_eq!(status.code, expected as i32);
    }
}

#[test]
fn protobuf_and_json_encodings_decode_to_the_same_spans() {
    let spans = sample_spans();
    let from_protobuf =
        ExportTraceServiceRequest::decode(spans_to_protobuf(&spans).as_slice()).unwrap();
    let json_body = spans_to_json(&spans).unwrap();
    assert_matches_spans(&from_protobuf, &spans);

    let without_doubles: Vec<Span> = spans
        .iter()
        .cloned()
        .map(|mut span| {
            span.attributes
                .retain(|(_, value)| !matches!(value, AttrValue::Double(_)));
            span
        })
        .collect();
    let comparable_protobuf =
        ExportTraceServiceRequest::decode(spans_to_protobuf(&without_doubles).as_slice()).unwrap();
    let comparable_json: ExportTraceServiceRequest =
        serde_json::from_slice(&spans_to_json(&without_doubles).unwrap()).unwrap();
    assert_matches_spans(&comparable_json, &without_doubles);
    assert_eq!(comparable_protobuf, comparable_json);

    let raw: Value = serde_json::from_slice(&json_body).unwrap();
    let attributes = &raw["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"];
    assert_eq!(
        attributes[1],
        json!({ "key": "a.int", "value": { "intValue": "-7" } })
    );
    assert_eq!(
        attributes[2],
        json!({ "key": "a.flag", "value": { "boolValue": true } })
    );
    assert_eq!(
        attributes[3],
        json!({ "key": "a.ratio", "value": { "doubleValue": 1.5 } }),
        "OTLP JSON writes a double as a JSON number; the opentelemetry-proto 0.33.1 deserializer cannot read it back"
    );
    let first = &raw["resourceSpans"][0]["scopeSpans"][0]["spans"][0];
    assert_eq!(first["traceId"], hex::encode([1u8; 16]));
    assert_eq!(first["spanId"], hex::encode([2u8; 8]));
    assert_eq!(first["parentSpanId"], hex::encode([3u8; 8]));

    assert!(
        wire_spans(&ExportTraceServiceRequest::decode(spans_to_protobuf(&[]).as_slice()).unwrap())
            .is_empty()
    );
}

type SpanIdentity = (Vec<u8>, Vec<u8>, String);

#[tokio::test]
async fn both_protocols_deliver_the_same_spans_over_the_wire() {
    let batch = usage_batch(3);
    let mut seen: Vec<Vec<SpanIdentity>> = Vec::new();
    for protocol in PROTOCOLS {
        let dest = FakeDestination::start().await.unwrap();
        deliver(
            &config_of(&dest, protocol),
            IntegrationScope::Global,
            &[],
            &batch,
        )
        .await
        .unwrap();
        let received = dest.received();
        assert_eq!(received.len(), 1, "{protocol}");
        assert_eq!(received[0].method, http::Method::POST);
        assert_eq!(
            header(&received[0], "content-type"),
            Some(if protocol == "http/json" {
                "application/json"
            } else {
                "application/x-protobuf"
            })
        );
        let request = decode(&received[0]);
        seen.push(
            wire_spans(&request)
                .iter()
                .map(|span| {
                    (
                        span.trace_id.clone(),
                        span.span_id.clone(),
                        span.name.clone(),
                    )
                })
                .collect(),
        );
    }
    assert_eq!(seen[0].len(), 3);
    assert_eq!(seen[0], seen[1]);
}

#[tokio::test]
async fn grpc_protocol_is_rejected_with_unsupported_transport() {
    let dest = FakeDestination::start().await.unwrap();
    let config = json!({ "endpoint": dest.endpoint(), "protocol": "grpc" });
    assert_eq!(
        OtlpConfig::parse(&config, &IntegrationScope::Global).unwrap_err(),
        ConfigError::UnsupportedTransport
    );
    let https = json!({ "endpoint": "https://collector.example.org:4317", "protocol": "grpc" });
    for scope in std::iter::once(IntegrationScope::Global).chain(tenant_scopes().map(|s| s.1)) {
        assert_eq!(
            OtlpConfig::parse(&https, &scope).unwrap_err(),
            ConfigError::UnsupportedTransport
        );
    }
    assert_eq!(
        validate(&config, IntegrationScope::Global, &[]).await,
        Err(ConfigError::UnsupportedTransport)
    );
    assert_eq!(
        deliver(&config, IntegrationScope::Global, &[], &usage_batch(1)).await,
        Err(DeliveryError::PermanentBatch {
            reason: "config_invalid"
        })
    );
    assert!(dest.received().is_empty());

    let schemas = ManifestSchemas::load().unwrap();
    assert_eq!(
        schemas.check(IntegrationKind::Otel, &config),
        Err("protocol".to_owned()),
        "a configuration cannot be stored with a transport the driver does not speak"
    );

    for unknown in [json!("grpc/web"), json!("HTTP/JSON"), json!(""), json!(3)] {
        let config = json!({ "endpoint": dest.endpoint(), "protocol": unknown });
        assert!(matches!(
            OtlpConfig::parse(&config, &IntegrationScope::Global),
            Err(ConfigError::InvalidField { .. })
        ));
    }
}

fn header_pair(name: &str, value: &str) -> (http::HeaderName, http::HeaderValue) {
    (
        http::HeaderName::from_bytes(name.as_bytes()).unwrap(),
        http::HeaderValue::from_str(value).unwrap(),
    )
}

#[test]
fn exporters_are_pooled_per_endpoint_and_headers_not_per_tenant() {
    let pool = ExporterPool::default();
    let url = Url::parse("https://collector.example.org/v1/traces").unwrap();
    let headers = || vec![header_pair("x-api-key", "k-one")];

    let first = pool.exporter(&url, OtlpProtocol::HttpProtobuf, headers());
    let again = pool.exporter(&url, OtlpProtocol::HttpProtobuf, headers());
    assert!(
        Arc::ptr_eq(&first, &again),
        "same endpoint and headers share an exporter"
    );
    assert_eq!(pool.len(), 1);

    let other_key = pool.exporter(
        &url,
        OtlpProtocol::HttpProtobuf,
        vec![header_pair("x-api-key", "k-two")],
    );
    assert!(
        !Arc::ptr_eq(&first, &other_key),
        "another credential never shares"
    );
    let other_name = pool.exporter(
        &url,
        OtlpProtocol::HttpProtobuf,
        vec![header_pair("x-other", "k-one")],
    );
    assert!(!Arc::ptr_eq(&first, &other_name));
    let other_protocol = pool.exporter(&url, OtlpProtocol::HttpJson, headers());
    assert!(!Arc::ptr_eq(&first, &other_protocol));
    let other_url = pool.exporter(
        &Url::parse("https://collector.example.org/v2/traces").unwrap(),
        OtlpProtocol::HttpProtobuf,
        headers(),
    );
    assert!(!Arc::ptr_eq(&first, &other_url));
    assert_eq!(pool.len(), 5);

    let split = pool.exporter(
        &url,
        OtlpProtocol::HttpProtobuf,
        vec![header_pair("x-api-key", "k-o"), header_pair("ne", "k-one")],
    );
    let joined = pool.exporter(
        &url,
        OtlpProtocol::HttpProtobuf,
        vec![header_pair("x-api-key", "k-one"), header_pair("ne", "k-o")],
    );
    assert!(
        !Arc::ptr_eq(&split, &joined),
        "moving a boundary between header values changes the key"
    );
}

#[tokio::test]
async fn one_driver_serves_many_tenants_with_one_exporter_and_never_mixes_their_events() {
    let dest = FakeDestination::start().await.unwrap();
    let config = json!({
        "endpoint": dest.endpoint(),
        "headers": { "X-Api-Key": "{{secrets.api_key}}" },
    });
    let site = Site::new(&config);
    let tenant_a = usage_batch(2);
    let tenant_b: Vec<IntegrationEvent> = (101..=102)
        .map(|n| wrap(EventKind::Usage, usage(n), n))
        .collect();

    for batch in [&tenant_a, &tenant_b] {
        site.deliver(
            &config,
            IntegrationScope::Global,
            &[("api_key", "shared-key")],
            batch,
        )
        .await
        .unwrap();
    }
    assert_eq!(site.driver.exporters().len(), 1);

    let received = dest.received();
    assert_eq!(received.len(), 2);
    for (request, batch) in received.iter().zip([&tenant_a, &tenant_b]) {
        let decoded = decode(request);
        let got: Vec<Vec<u8>> = wire_spans(&decoded)
            .iter()
            .map(|span| span.span_id.clone())
            .collect();
        let expected: Vec<Vec<u8>> = batch
            .iter()
            .flat_map(|event| {
                synthesize(
                    event,
                    &SynthOptions {
                        mapper: Mapper::GenAi,
                        legacy_span_names: false,
                    },
                )
            })
            .map(|span| span.span_id.to_vec())
            .collect();
        assert_eq!(got, expected, "a request holds only its own batch");
    }

    site.deliver(
        &config,
        IntegrationScope::Global,
        &[("api_key", "another-key")],
        &tenant_a,
    )
    .await
    .unwrap();
    assert_eq!(site.driver.exporters().len(), 2);
    assert_eq!(
        header(&dest.received()[2], "x-api-key"),
        Some("another-key")
    );
}

fn partial(rejected: i64) -> Vec<u8> {
    ExportTraceServiceResponse {
        partial_success: Some(ExportTracePartialSuccess {
            rejected_spans: rejected,
            error_message: "vendor text".to_owned(),
        }),
    }
    .encode_to_vec()
}

#[tokio::test]
async fn partial_success_response_is_classified_not_ignored() {
    let cases: [(&str, Vec<u8>, Result<(), DeliveryError>); 11] = [
        (
            "http/protobuf",
            partial(2),
            Err(DeliveryError::PermanentEvent { index: None }),
        ),
        (
            "http/protobuf",
            partial(1),
            Err(DeliveryError::PermanentEvent { index: None }),
        ),
        (
            "http/json",
            br#"{"partialSuccess":{"rejectedSpans":"1"}}"#.to_vec(),
            Err(DeliveryError::PermanentEvent { index: None }),
        ),
        ("http/protobuf", partial(0), Ok(())),
        ("http/protobuf", Vec::new(), Ok(())),
        (
            "http/json",
            br#"{"partialSuccess":{"rejectedSpans":"3","errorMessage":"x"}}"#.to_vec(),
            Err(DeliveryError::PermanentEvent { index: None }),
        ),
        (
            "http/json",
            br#"{"partialSuccess":{"rejectedSpans":3}}"#.to_vec(),
            Err(DeliveryError::PermanentEvent { index: None }),
        ),
        (
            "http/json",
            br#"{"partialSuccess":{"rejectedSpans":"0","errorMessage":"warning"}}"#.to_vec(),
            Ok(()),
        ),
        ("http/json", b"{}".to_vec(), Ok(())),
        ("http/json", Vec::new(), Ok(())),
        ("http/json", b"<html>not json</html>".to_vec(), Ok(())),
    ];
    for (protocol, body, expected) in cases {
        let dest = FakeDestination::start().await.unwrap();
        dest.set(Behavior::Reply(200, body.clone()));
        assert_eq!(
            deliver(
                &config_of(&dest, protocol),
                IntegrationScope::Global,
                &[],
                &usage_batch(2)
            )
            .await,
            expected,
            "{protocol} {}",
            String::from_utf8_lossy(&body)
        );
    }
}

#[tokio::test]
async fn retry_after_and_5xx_are_retryable() {
    let retryable = |wait: Option<u64>| DeliveryError::Retryable {
        retry_after: wait.map(Duration::from_secs),
    };
    for protocol in PROTOCOLS {
        let cases: Vec<(Behavior, DeliveryError)> = vec![
            (
                Behavior::StatusRetryAfter(429, "7".to_owned()),
                retryable(Some(7)),
            ),
            (
                Behavior::StatusRetryAfter(503, "30".to_owned()),
                retryable(Some(30)),
            ),
            (Behavior::Status(429), retryable(None)),
            (Behavior::Status(500), retryable(None)),
            (Behavior::Status(502), retryable(None)),
            (Behavior::Status(503), retryable(None)),
            (Behavior::Status(504), retryable(None)),
            (Behavior::Status(408), retryable(None)),
            (
                Behavior::Status(401),
                DeliveryError::PermanentBatch {
                    reason: "destination_unauthorized",
                },
            ),
            (
                Behavior::Status(403),
                DeliveryError::PermanentBatch {
                    reason: "destination_unauthorized",
                },
            ),
            (
                Behavior::Status(404),
                DeliveryError::PermanentBatch {
                    reason: "destination_not_found",
                },
            ),
            (
                Behavior::Status(400),
                DeliveryError::PermanentEvent { index: None },
            ),
            (
                Behavior::Status(413),
                DeliveryError::PermanentEvent { index: None },
            ),
        ];
        for (behavior, expected) in cases {
            let dest = FakeDestination::start().await.unwrap();
            dest.set(behavior.clone());
            assert_eq!(
                deliver(
                    &config_of(&dest, protocol),
                    IntegrationScope::Global,
                    &[],
                    &usage_batch(1)
                )
                .await,
                Err(expected),
                "{protocol} {behavior:?}"
            );
        }
    }
}

#[tokio::test]
async fn a_redirect_is_refused_and_never_followed() {
    let target = FakeDestination::start().await.unwrap();
    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::Redirect(307, target.url("/elsewhere")));
    assert_eq!(
        deliver(
            &config_of(&dest, "http/protobuf"),
            IntegrationScope::Global,
            &[],
            &usage_batch(1)
        )
        .await,
        Err(DeliveryError::PermanentBatch {
            reason: "redirect_refused"
        })
    );
    assert!(target.received().is_empty());
}

#[tokio::test]
async fn request_construction_matches_manifest() {
    let dest = FakeDestination::start().await.unwrap();
    let config = json!({
        "endpoint": dest.url("/v1/traces?signal=traces"),
        "headers": { "X-Api-Key": "{{secrets.api_key}}", "Authorization": "Bearer {{secrets.api_key}}", "X-Plain": "static" },
    });
    deliver(
        &config,
        IntegrationScope::Global,
        &[("api_key", "tenant-key")],
        &usage_batch(2),
    )
    .await
    .unwrap();
    let received = dest.received();
    assert_eq!(received.len(), 1);
    assert_eq!(received[0].method, http::Method::POST);
    assert_eq!(received[0].uri, "/v1/traces?signal=traces");
    assert_eq!(header(&received[0], "x-api-key"), Some("tenant-key"));
    assert_eq!(
        header(&received[0], "authorization"),
        Some("Bearer tenant-key")
    );
    assert_eq!(header(&received[0], "x-plain"), Some("static"));
    assert_eq!(
        header(&received[0], "content-type"),
        Some("application/x-protobuf"),
        "http/protobuf is the default"
    );

    let manifest = std::fs::read_to_string(
        workspace_root().join("crates/infra-integrations-core/manifest.toml"),
    )
    .unwrap();
    let manifest = ::xtask::gen_integrations::parse_integration_manifest(&manifest).unwrap();
    let entry = manifest
        .integration
        .iter()
        .find(|entry| entry.id == "otel")
        .unwrap();
    assert_eq!(entry.aliases, ["opentelemetry"]);
    assert_eq!(entry.consumes, ["usage", "usage_failed"]);
    let batch = entry.batch.as_ref().unwrap();
    assert_eq!(
        (
            batch.max_events,
            batch.max_bytes.as_str(),
            batch.max_linger.as_str()
        ),
        (512, "4MiB", "5s")
    );
    for name in &entry.legacy_names {
        assert_eq!(
            legacy_target(name),
            Some(LegacyTarget::Driver(IntegrationKind::Otel)),
            "{name}"
        );
    }
}

#[test]
fn batch_limits_are_respected() {
    let policy = OtlpDriver::new(&DriverDeps::default()).batch_policy();
    assert_eq!(
        (policy.max_events, policy.max_bytes, policy.max_linger),
        (512, 4 * 1024 * 1024, Duration::from_secs(5))
    );
    assert_eq!(
        IntegrationKind::resolve("opentelemetry"),
        Some(IntegrationKind::Otel)
    );
    assert_eq!(
        IntegrationKind::resolve("otel"),
        Some(IntegrationKind::Otel)
    );
}

#[tokio::test]
async fn event_id_is_the_idempotency_key() {
    let batch = usage_batch(3);
    let dest = FakeDestination::start().await.unwrap();
    for _ in 0..2 {
        deliver(
            &config_of(&dest, "http/json"),
            IntegrationScope::Global,
            &[],
            &batch,
        )
        .await
        .unwrap();
    }
    let received = dest.received();
    let id = batch[0].event_id.to_string();
    for request in &received {
        assert_eq!(header(request, "idempotency-key"), Some(id.as_str()));
        assert_eq!(header(request, "x-litellm-event-id"), Some(id.as_str()));
    }
    assert_eq!(
        received[0].body, received[1].body,
        "a redelivery exports the same spans with the same ids"
    );
}

#[tokio::test]
async fn content_none_sends_no_content() {
    let batch = usage_batch(2);
    for protocol in PROTOCOLS {
        let dest = FakeDestination::start().await.unwrap();
        deliver(
            &config_of(&dest, protocol),
            IntegrationScope::Global,
            &[],
            &batch,
        )
        .await
        .unwrap();
        let body = dest.received()[0].body.clone();
        let text = String::from_utf8_lossy(&body);
        for canary in [
            "CANARY-PROMPT",
            "CANARY-RESPONSE",
            "CANARY-TAG",
            "gen_ai.prompt",
            "gen_ai.completion",
        ] {
            assert!(!text.contains(canary), "{protocol} {canary}");
        }
        let request = decode(&dest.received()[0]);
        for span in wire_spans(&request) {
            assert!(
                span.attributes
                    .iter()
                    .all(|pair| !pair.key.starts_with("gen_ai.prompt")
                        && !pair.key.starts_with("gen_ai.completion")),
                "{protocol}"
            );
        }
    }
}

#[tokio::test]
async fn spans_carry_the_requests_trace_and_stable_ids() {
    let trace = TraceRef {
        trace_id: [0xaa; 16],
        span_id: [0xbb; 8],
    };
    let mut with_trace = usage(1);
    with_trace.trace = Some(trace);
    let started: Timestamp = "2026-11-01T00:00:01Z".parse().unwrap();
    let completed: Timestamp = "2026-11-01T00:00:03Z".parse().unwrap();
    with_trace.timeline = Some(Timeline {
        received: "2026-11-01T00:00:00Z".parse().unwrap(),
        admitted: "2026-11-01T00:00:00Z".parse().unwrap(),
        dispatched: started,
        first_token: None,
        completed,
    });
    let mut failed = usage(2);
    failed.error = Some(ErrorClass::Upstream(UpstreamErrorClass::RateLimited));
    let bare = usage(3);
    let batch = vec![
        wrap(EventKind::Usage, with_trace, 1),
        wrap(EventKind::UsageFailed, failed, 2),
        wrap(EventKind::Usage, bare.clone(), 3),
    ];

    let dest = FakeDestination::start().await.unwrap();
    deliver(
        &config_of(&dest, "http/json"),
        IntegrationScope::Global,
        &[],
        &batch,
    )
    .await
    .unwrap();
    let request = decode(&dest.received()[0]);
    let spans = wire_spans(&request);
    let named = |name: &str| -> Vec<&WireSpan> {
        spans
            .iter()
            .copied()
            .filter(|span| span.name == name)
            .collect()
    };
    assert_eq!(spans.len(), 6);
    let provider = named("provider.call");
    assert_eq!(provider.len(), 3);

    let traced = provider[0];
    assert_eq!(traced.trace_id, trace.trace_id.to_vec());
    assert_eq!(
        traced.start_time_unix_nano,
        u64::try_from(started.as_nanosecond()).unwrap()
    );
    assert_eq!(
        traced.end_time_unix_nano,
        u64::try_from(completed.as_nanosecond()).unwrap()
    );
    assert_eq!(named("request")[0].parent_span_id, trace.span_id.to_vec());

    assert_eq!(
        attribute(provider[1], "litellm.error.class"),
        Some(&any_value::Value::StringValue("rate_limited".to_owned()))
    );
    assert_eq!(
        provider[1].status.as_ref().unwrap().code,
        StatusCode::Error as i32
    );
    assert!(provider[1].status.as_ref().unwrap().message.is_empty());

    assert_eq!(
        provider[2].trace_id,
        bare.request_id.ulid().to_bytes().to_vec()
    );
    assert!(provider[2].parent_span_id.is_empty());
    assert_eq!(
        provider[2].start_time_unix_nano, provider[2].end_time_unix_nano,
        "without a timeline the span is bounded by the event time"
    );

    for span in &spans {
        assert!(span.trace_id.iter().any(|byte| *byte != 0));
        assert!(span.span_id.iter().any(|byte| *byte != 0));
    }
    let mut ids: Vec<&Vec<u8>> = spans.iter().map(|span| &span.span_id).collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 6, "every span has its own id");
}

#[tokio::test]
async fn legacy_span_names_option_renames_the_provider_span() {
    for (legacy, expected) in [(false, "provider.call"), (true, "raw_gen_ai_request")] {
        let dest = FakeDestination::start().await.unwrap();
        let config = json!({
            "endpoint": dest.endpoint(),
            "protocol": "http/json",
            "legacy_span_names": legacy,
        });
        deliver(&config, IntegrationScope::Global, &[], &usage_batch(1))
            .await
            .unwrap();
        let request = decode(&dest.received()[0]);
        assert_eq!(wire_spans(&request)[0].name, expected, "{legacy}");
    }
}

#[tokio::test]
async fn only_consumed_kinds_leave_and_a_poisoned_event_is_named() {
    let dest = FakeDestination::start().await.unwrap();
    let config = config_of(&dest, "http/json");

    let kinds_without_usage: Vec<IntegrationEvent> = EventKind::ALL
        .iter()
        .filter(|kind| {
            !matches!(
                kind,
                EventKind::Usage | EventKind::UsageFailed | EventKind::RequestEnd
            )
        })
        .enumerate()
        .map(|(n, kind)| other_event(*kind, u64::try_from(n).unwrap()))
        .collect();
    deliver(&config, IntegrationScope::Global, &[], &kinds_without_usage)
        .await
        .unwrap();
    assert!(dest.received().is_empty(), "no other kind is exported");

    let mut mixed = usage_batch(2);
    mixed.insert(1, other_event(EventKind::Ops, 50));
    mixed.insert(0, other_event(EventKind::AdminAudit, 51));
    deliver(&config, IntegrationScope::Global, &[], &mixed)
        .await
        .unwrap();
    let request = decode(&dest.received()[0]);
    assert_eq!(wire_spans(&request).len(), 2);

    for kind in [EventKind::Usage, EventKind::UsageFailed] {
        let mut poisoned = usage_batch(3);
        poisoned[1] = other_event(kind, 77);
        assert_eq!(
            deliver(&config, IntegrationScope::Global, &[], &poisoned).await,
            Err(DeliveryError::PermanentEvent { index: Some(1) }),
            "{kind:?}"
        );
    }
    assert_eq!(dest.received().len(), 1, "a poisoned batch sends nothing");

    let as_json = usage(5);
    let failed_as_json = IntegrationEvent {
        body: EventBody::Other(serde_json::to_value(&as_json).unwrap()),
        ..wrap(EventKind::UsageFailed, as_json, 5)
    };
    deliver(&config, IntegrationScope::Global, &[], &[failed_as_json])
        .await
        .unwrap();
    assert_eq!(dest.received().len(), 2);
}

#[tokio::test]
async fn https_required_unless_platform_admin_global() {
    let dest = FakeDestination::start().await.unwrap();
    let batch = usage_batch(2);
    for protocol in PROTOCOLS {
        let config = config_of(&dest, protocol);
        for (label, scope) in tenant_scopes() {
            assert_eq!(
                OtlpConfig::parse(&config, &scope).unwrap_err(),
                ConfigError::UrlRefused,
                "{label} {protocol}"
            );
            assert_eq!(
                validate(&config, scope, &[]).await,
                Err(ConfigError::UrlRefused),
                "{label} {protocol}"
            );
            assert_eq!(
                deliver(&config, scope, &[], &batch).await,
                Err(DeliveryError::PermanentBatch {
                    reason: "endpoint_refused"
                }),
                "{label} {protocol}"
            );
        }
    }
    assert!(dest.received().is_empty());

    let config = config_of(&dest, "http/json");
    assert_eq!(
        validate(&config, IntegrationScope::Global, &[]).await,
        Ok(())
    );
    for scheme in [
        "ftp://c.example.org/x",
        "file:///etc/passwd",
        "ws://c.example.org/x",
    ] {
        for scope in std::iter::once(IntegrationScope::Global).chain(tenant_scopes().map(|s| s.1)) {
            assert_eq!(
                OtlpConfig::parse(&json!({ "endpoint": scheme }), &scope).unwrap_err(),
                ConfigError::UrlRefused,
                "{scheme}"
            );
        }
    }
    for (label, scope) in tenant_scopes() {
        let secure = json!({ "endpoint": "https://collector.example.org/v1/traces" });
        assert!(OtlpConfig::parse(&secure, &scope).is_ok(), "{label}");
    }
}

#[tokio::test]
async fn header_values_come_only_from_the_credential_never_the_environment() {
    let home = std::env::var("HOME").unwrap();
    assert!(!home.is_empty());
    let dest = FakeDestination::start().await.unwrap();
    for refused in [
        "{{environment_variables.HOME}}",
        "{{env.HOME}}",
        "{{ secrets.api_key }}",
        "{{secrets.api_key",
        "{{HOME}}",
    ] {
        let config = json!({ "endpoint": dest.endpoint(), "headers": { "X-Token": refused } });
        assert!(
            matches!(
                validate(&config, IntegrationScope::Global, &[("api_key", "k")]).await,
                Err(ConfigError::InvalidField { .. })
            ),
            "{refused}"
        );
        assert_eq!(
            deliver(
                &config,
                IntegrationScope::Global,
                &[("api_key", "k")],
                &usage_batch(1)
            )
            .await,
            Err(DeliveryError::PermanentBatch {
                reason: "config_invalid"
            }),
            "{refused}"
        );
    }
    let by_name =
        json!({ "endpoint": dest.endpoint(), "headers": { "X-Home": "{{secrets.HOME}}" } });
    assert_eq!(
        validate(&by_name, IntegrationScope::Global, &[("api_key", "k")]).await,
        Err(ConfigError::MissingSecret {
            name: "HOME".to_owned()
        })
    );
    assert_eq!(
        deliver(
            &by_name,
            IntegrationScope::Global,
            &[("api_key", "k")],
            &usage_batch(1)
        )
        .await,
        Err(DeliveryError::PermanentBatch {
            reason: "missing_secret"
        })
    );
    assert!(dest.received().is_empty());

    let literal = json!({ "endpoint": dest.endpoint(), "headers": { "X-Literal": "${HOME}" } });
    deliver(&literal, IntegrationScope::Global, &[], &usage_batch(1))
        .await
        .unwrap();
    assert_eq!(header(&dest.received()[0], "x-literal"), Some("${HOME}"));
    assert!(
        dest.received()[0].headers.values().all(|value| !value
            .as_bytes()
            .windows(home.len())
            .any(|w| w == home.as_bytes())),
        "the environment value never reaches the request"
    );
}

#[tokio::test]
async fn framework_owned_headers_cannot_be_set_by_a_tenant() {
    let dest = FakeDestination::start().await.unwrap();
    for name in [
        "Content-Type",
        "Host",
        "Content-Length",
        "Idempotency-Key",
        "X-LiteLLM-Event-Id",
        "Proxy-Authorization",
        "Transfer-Encoding",
        "bad name",
    ] {
        let config = json!({ "endpoint": dest.endpoint(), "headers": { name: "x" } });
        assert!(
            matches!(
                OtlpConfig::parse(&config, &IntegrationScope::Global),
                Err(ConfigError::InvalidField { .. })
            ),
            "{name}"
        );
    }
}

#[tokio::test]
async fn secrets_absent_from_debug_error_and_logs() {
    let dest = FakeDestination::start().await.unwrap();
    dest.set(Behavior::Status(401));
    let config = json!({
        "endpoint": dest.endpoint(),
        "headers": { "Authorization": "Bearer {{secrets.api_key}}" },
    });
    let secrets = [("api_key", SECRET)];
    let site = Site::new(&config);
    let error = site
        .deliver(&config, IntegrationScope::Global, &secrets, &usage_batch(1))
        .await
        .unwrap_err();
    for text in [format!("{error:?}"), error.to_string()] {
        assert!(!text.contains(SECRET), "{text}");
    }
    let request = &dest.received()[0];
    assert!(
        !String::from_utf8_lossy(&request.body).contains(SECRET),
        "a header secret never reaches the body"
    );

    let cfg = resolved(IntegrationScope::Global, &config, &secrets);
    let parsed = OtlpConfig::parse(&config, &IntegrationScope::Global).unwrap();
    let exporter = ExporterPool::default().exporter(
        &parsed.endpoint,
        parsed.protocol,
        litellm_infra_integrations_core::destination::render_headers(&parsed.headers, &cfg.secrets)
            .unwrap(),
    );
    for text in [
        format!("{cfg:?}"),
        format!("{parsed:?}"),
        format!("{exporter:?}"),
    ] {
        assert!(!text.contains(SECRET), "{text}");
    }
    assert!(format!("{exporter:?}").contains("authorization"));
}

#[tokio::test]
async fn validate_rejects_bad_config_with_field_path() {
    let dest = FakeDestination::start().await.unwrap();
    let cases: Vec<(Value, &str)> = vec![
        (json!({}), "endpoint"),
        (json!({ "endpoint": 5 }), "endpoint"),
        (json!({ "endpoint": "not a url" }), "endpoint"),
        (
            json!({ "endpoint": dest.endpoint(), "protocol": "udp" }),
            "protocol",
        ),
        (
            json!({ "endpoint": dest.endpoint(), "mapper": "nope" }),
            "mapper",
        ),
        (
            json!({ "endpoint": dest.endpoint(), "headers": { "X-A": "{{x}}" } }),
            "headers.X-A",
        ),
        (
            json!({ "endpoint": dest.endpoint(), "legacy_span_names": "yes" }),
            "legacy_span_names",
        ),
    ];
    for (config, path) in cases {
        match validate(&config, IntegrationScope::Global, &[]).await {
            Err(ConfigError::InvalidField { path: got }) => assert_eq!(got, path, "{config}"),
            other => panic!("{config}: {other:?}"),
        }
    }
    for unknown in [
        json!({ "surprise": 1 }),
        json!({ "metrics": true }),
        json!({ "preset": "arize" }),
    ] {
        let mut config = json!({ "endpoint": dest.endpoint() });
        config
            .as_object_mut()
            .unwrap()
            .extend(unknown.as_object().unwrap().clone());
        assert!(
            matches!(
                validate(&config, IntegrationScope::Global, &[]).await,
                Err(ConfigError::InvalidField { .. })
            ),
            "{config}"
        );
    }
    for mapper in [
        "genai",
        "openinference",
        "langfuse",
        "weave",
        "langtrace",
        "legacy",
    ] {
        let config = json!({ "endpoint": dest.endpoint(), "mapper": mapper });
        assert_eq!(
            validate(&config, IntegrationScope::Global, &[]).await,
            Ok(()),
            "{mapper}"
        );
    }
}

#[test]
fn the_manifest_schema_and_the_driver_agree() {
    let schemas = ManifestSchemas::load().unwrap();
    let documented = json!({
        "endpoint": "https://collector.example.org/v1/traces",
        "protocol": "http/json",
        "headers": { "X-Api-Key": "{{secrets.api_key}}" },
        "mapper": "openinference",
        "legacy_span_names": true,
        "metrics": true,
    });
    assert_eq!(schemas.check(IntegrationKind::Otel, &documented), Ok(()));
    assert!(
        OtlpConfig::parse(&documented, &IntegrationScope::Org(OrgId::new(Ulid::new()))).is_ok()
    );
    for refused in [
        json!({ "endpoint": "https://c.example.org", "surprise": 1 }),
        json!({ "endpoint": "https://c.example.org", "protocol": "grpc" }),
        json!({ "endpoint": "https://c.example.org", "mapper": "nope" }),
        json!({ "endpoint": "https://c.example.org", "metrics": "yes" }),
    ] {
        assert!(
            schemas.check(IntegrationKind::Otel, &refused).is_err(),
            "{refused}"
        );
    }
}
