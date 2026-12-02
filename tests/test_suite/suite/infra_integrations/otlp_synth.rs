//! Spans rebuilt from usage events and the OTLP metrics of the `otel` driver (design §8.19.4,
//! §8.19.7, plan Task 21b): the span tree and its ids, which event owns the request root, what
//! each attribute mapper writes, when content appears, and the delta sums.

use jiff::Timestamp;
use litellm_domain::billing::{AttachedRole, OperationRole};
use litellm_domain::ids::{EventId, GuardrailId, ModelGroupId};
use litellm_domain::integrations::{
    DeliveryError, EventContent, EventKind, IntegrationEvent, IntegrationScope,
};
use litellm_domain::resource::ResourceRef;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_domain::usage::event::{ErrorClass, Timeline, TraceRef, UsageEvent};
use litellm_infra_integrations_tracing::otlp::config::Mapper;
use litellm_infra_integrations_tracing::otlp::mapper::declared;
use litellm_infra_integrations_tracing::otlp::metrics_out::{PointValue, aggregate, points};
use litellm_infra_integrations_tracing::otlp::span::{AttrValue, Span, SpanStatus};
use litellm_infra_integrations_tracing::otlp::span_synth::{SynthOptions, synthesize};
use litellm_ports::integration::ConfigError;
use litellm_test_suite::fake_destination::{Behavior, FakeDestination};
use opentelemetry_proto::tonic::collector::metrics::v1::ExportMetricsServiceRequest;
use opentelemetry_proto::tonic::common::v1::any_value;
use opentelemetry_proto::tonic::metrics::v1::{AggregationTemporality, metric, number_data_point};
use prost::Message;
use serde_json::{Value, json};
use ulid::Ulid;

use super::otlp::{config_of, deliver, usage, validate, wrap};

const MAPPERS: [Mapper; 6] = [
    Mapper::GenAi,
    Mapper::OpenInference,
    Mapper::Langfuse,
    Mapper::Weave,
    Mapper::Langtrace,
    Mapper::Legacy,
];
const TRACE: TraceRef = TraceRef {
    trace_id: [0xaa; 16],
    span_id: [0xbb; 8],
};
const UPSTREAM_MODEL: &str = "CANARY-UPSTREAM-MODEL";
const PROMPT: &str = "CANARY-PROMPT";
const SYSTEM: &str = "CANARY-SYSTEM";
const REPLY: &str = "CANARY-REPLY";

fn at(second: u32) -> Timestamp {
    format!("2026-11-01T00:00:{second:02}Z").parse().unwrap()
}

fn nanos(second: u32) -> u64 {
    u64::try_from(at(second).as_nanosecond()).unwrap()
}

fn requested() -> ModelGroupId {
    ModelGroupId::new(Ulid::from_parts(60, 60))
}

fn served() -> ModelGroupId {
    ModelGroupId::new(Ulid::from_parts(61, 61))
}

fn timed(n: u64) -> UsageEvent {
    let mut event = usage(n);
    event.trace = Some(TRACE);
    event.timeline = Some(Timeline {
        received: at(0),
        admitted: at(1),
        dispatched: at(2),
        first_token: Some(at(3)),
        completed: at(5),
    });
    event.session_id = Some("session-1".to_owned());
    event.detail = UsageDetail::Llm {
        requested_group: requested(),
        served_group: served(),
        deployment: litellm_domain::ids::DeploymentId::new(Ulid::from_parts(8, 8)),
        provider: "openai".to_owned(),
        captured_model: Some(UPSTREAM_MODEL.to_owned()),
        usage: Usage {
            input_uncached: 100,
            cache_read: 20,
            output_text: 40,
            output_reasoning: 10,
            ..Usage::default()
        },
        cache_hit: true,
    };
    event
}

fn failed(mut event: UsageEvent, attempt: u16) -> UsageEvent {
    event.attempt_index = attempt;
    event.error = Some(ErrorClass::Upstream(UpstreamErrorClass::RateLimited));
    event
}

fn content() -> EventContent {
    EventContent {
        messages: json!([
            { "role": "system", "content": SYSTEM },
            { "role": "user", "content": PROMPT },
        ]),
        response: json!({ "choices": [{ "message": { "role": "assistant", "content": REPLY } }] }),
        redaction_version: 1,
    }
}

fn event_of(usage: UsageEvent, with_content: bool) -> IntegrationEvent {
    let kind = if usage.error.is_some() {
        EventKind::UsageFailed
    } else {
        EventKind::Usage
    };
    let mut event = wrap(kind, usage, 1);
    event.content = with_content.then(content);
    event
}

fn options(mapper: Mapper, legacy: bool) -> SynthOptions {
    SynthOptions {
        mapper,
        legacy_span_names: legacy,
    }
}

fn synth(usage: UsageEvent, with_content: bool, mapper: Mapper) -> Vec<Span> {
    synthesize(&event_of(usage, with_content), &options(mapper, false))
}

fn names(spans: &[Span]) -> Vec<&str> {
    spans.iter().map(|span| span.name.as_str()).collect()
}

fn span<'a>(spans: &'a [Span], name: &str) -> &'a Span {
    spans
        .iter()
        .find(|span| span.name == name)
        .unwrap_or_else(|| panic!("no span {name} in {:?}", names(spans)))
}

fn attr<'a>(span: &'a Span, key: &str) -> Option<&'a AttrValue> {
    span.attributes
        .iter()
        .find(|(own, _)| own == key)
        .map(|(_, value)| value)
}

fn text<'a>(span: &'a Span, key: &str) -> Option<&'a str> {
    match attr(span, key)? {
        AttrValue::Str(value) => Some(value),
        _ => None,
    }
}

fn keys(span: &Span) -> Vec<&str> {
    span.attributes
        .iter()
        .map(|(key, _)| key.as_str())
        .collect()
}

fn all_text(spans: &[Span]) -> String {
    spans
        .iter()
        .flat_map(|span| span.attributes.iter())
        .map(|(key, value)| match value {
            AttrValue::Str(text) => format!("{key}={text}"),
            other => format!("{key}={other:?}"),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn spans_form_the_documented_tree_with_the_requests_trace_id() {
    let spans = synth(timed(1), false, Mapper::GenAi);
    assert_eq!(
        names(&spans),
        ["request", "admission", "router.attempt", "provider.call"]
    );
    let root = span(&spans, "request");
    let admission = span(&spans, "admission");
    let attempt = span(&spans, "router.attempt");
    let provider = span(&spans, "provider.call");

    assert!(spans.iter().all(|span| span.trace_id == TRACE.trace_id));
    assert_eq!(root.parent_span_id, Some(TRACE.span_id));
    assert_eq!(admission.parent_span_id, Some(root.span_id));
    assert_eq!(attempt.parent_span_id, Some(root.span_id));
    assert_eq!(provider.parent_span_id, Some(attempt.span_id));

    assert_eq!(
        (root.start_unix_nano, root.end_unix_nano),
        (nanos(0), nanos(5))
    );
    assert_eq!(
        (admission.start_unix_nano, admission.end_unix_nano),
        (nanos(0), nanos(1))
    );
    assert_eq!(
        (attempt.start_unix_nano, attempt.end_unix_nano),
        (nanos(1), nanos(5))
    );
    assert_eq!(
        (provider.start_unix_nano, provider.end_unix_nano),
        (nanos(2), nanos(5))
    );

    let mut ids: Vec<[u8; 8]> = spans.iter().map(|span| span.span_id).collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 4);
    assert_eq!(
        synth(timed(1), false, Mapper::GenAi),
        spans,
        "a redelivered event rebuilds the same spans"
    );
}

#[test]
fn tenant_trace_correlates_with_platform_trace_ids() {
    let first = failed(timed(1), 0);
    let mut last = timed(2);
    last.request_id = first.request_id;
    last.attempt_index = 1;

    let early = synth(first, false, Mapper::GenAi);
    let late = synth(last, false, Mapper::GenAi);
    let root = span(&late, "request");
    assert_eq!(
        span(&early, "router.attempt").parent_span_id,
        Some(root.span_id),
        "every attempt of a request hangs under the same root"
    );
    assert_eq!(
        span(&late, "router.attempt").parent_span_id,
        Some(root.span_id)
    );
    assert!(early.iter().all(|span| span.name != "request"));
    assert_ne!(
        span(&early, "router.attempt").span_id,
        span(&late, "router.attempt").span_id
    );

    let mut other = timed(3);
    other.trace = None;
    let mut sibling = other.clone();
    sibling.event_id = EventId::new(Ulid::from_parts(77, 77));
    sibling.attempt_index = 1;
    let without_trace = synth(other.clone(), false, Mapper::GenAi);
    let sibling_spans = synth(sibling, false, Mapper::GenAi);
    assert_eq!(
        without_trace[0].trace_id,
        other.request_id.ulid().to_bytes(),
        "without a client trace the trace id comes from the request"
    );
    assert_eq!(without_trace[0].trace_id, sibling_spans[0].trace_id);
    assert_eq!(without_trace[0].parent_span_id, None);
}

#[test]
fn non_final_attempt_event_emits_attempt_span_only() {
    let retried = synth(failed(timed(1), 1), false, Mapper::GenAi);
    assert_eq!(names(&retried), ["router.attempt", "provider.call"]);

    let first_failed = synth(failed(timed(2), 0), false, Mapper::GenAi);
    assert_eq!(
        names(&first_failed),
        ["admission", "router.attempt", "provider.call"],
        "the first attempt carries the admission"
    );
    assert_eq!(
        span(&first_failed, "router.attempt").status,
        SpanStatus::Error
    );

    let mut cancelled = timed(3);
    cancelled.error = Some(ErrorClass::Cancelled);
    let ended = synth(cancelled, false, Mapper::GenAi);
    assert_eq!(span(&ended, "request").status, SpanStatus::Error);

    let mut part = timed(4);
    part.part_index = 1;
    assert!(
        synth(part, false, Mapper::GenAi)
            .iter()
            .all(|span| span.name != "request")
    );
}

#[test]
fn recovered_event_without_trace_still_exports_a_provider_call_span() {
    let mut recovered = usage(1);
    recovered.event_at = at(9);
    let spans = synth(recovered, false, Mapper::GenAi);
    assert_eq!(names(&spans), ["provider.call"]);
    assert_eq!(spans[0].parent_span_id, None);
    assert_eq!(
        (spans[0].start_unix_nano, spans[0].end_unix_nano),
        (nanos(9), nanos(9))
    );
}

#[test]
fn legacy_span_names_option() {
    let spans = synthesize(&event_of(timed(1), false), &options(Mapper::GenAi, true));
    assert_eq!(
        names(&spans),
        [
            "Received Proxy Server Request",
            "admission",
            "litellm_request",
            "raw_gen_ai_request"
        ]
    );
}

#[test]
fn synthesized_spans_have_no_content_attributes() {
    let prefixes = [
        "gen_ai.prompt",
        "gen_ai.completion",
        "llm.input_messages",
        "llm.output_messages",
        "input.value",
        "output.value",
        "langfuse.observation.input",
        "langfuse.observation.output",
        "llm.prompts",
        "llm.completions",
        "weave.output",
    ];
    for mapper in MAPPERS {
        let spans = synth(timed(1), false, mapper);
        for span in &spans {
            for key in keys(span) {
                assert!(
                    !prefixes.iter().any(|prefix| key.starts_with(prefix)),
                    "{mapper:?} {key}"
                );
            }
        }
        let dump = all_text(&spans);
        for canary in [PROMPT, SYSTEM, REPLY, "CANARY-TAG"] {
            assert!(!dump.contains(canary), "{mapper:?} {canary}");
        }
    }
}

#[test]
fn content_attributes_appear_only_with_full_policy() {
    let expected: [(Mapper, &[(&str, &str)]); 6] = [
        (
            Mapper::GenAi,
            &[
                ("gen_ai.prompt.0.content", SYSTEM),
                ("gen_ai.prompt.1.content", PROMPT),
                ("gen_ai.prompt.1.role", "user"),
                ("gen_ai.completion.0.content", REPLY),
            ],
        ),
        (
            Mapper::OpenInference,
            &[
                ("llm.input_messages.1.message.content", PROMPT),
                ("llm.output_messages.0.message.content", REPLY),
                ("input.value", PROMPT),
                ("output.value", REPLY),
            ],
        ),
        (
            Mapper::Langfuse,
            &[
                ("langfuse.observation.input", PROMPT),
                ("langfuse.observation.output", REPLY),
            ],
        ),
        (
            Mapper::Weave,
            &[
                ("llm.input_messages.1.message.content", PROMPT),
                ("weave.output", REPLY),
            ],
        ),
        (
            Mapper::Langtrace,
            &[("llm.prompts", PROMPT), ("llm.completions", REPLY)],
        ),
        (Mapper::Legacy, &[("gen_ai.prompt.1.content", PROMPT)]),
    ];
    for (mapper, wanted) in expected {
        let spans = synth(timed(1), true, mapper);
        let provider = span(&spans, "provider.call");
        for (key, needle) in wanted {
            let value = text(provider, key).unwrap_or_else(|| panic!("{mapper:?} {key}"));
            assert!(value.contains(needle), "{mapper:?} {key} = {value}");
        }
        for other in &spans {
            if other.name != "provider.call" {
                assert!(
                    !all_text(std::slice::from_ref(other)).contains(PROMPT),
                    "content lives on the provider call only"
                );
            }
        }
    }
}

#[test]
fn model_attribute_is_the_group_name_never_captured_model() {
    let model_keys: [(Mapper, &str); 6] = [
        (Mapper::GenAi, "gen_ai.request.model"),
        (Mapper::OpenInference, "llm.model_name"),
        (Mapper::Langfuse, "langfuse.observation.model.name"),
        (Mapper::Weave, "llm.model_name"),
        (Mapper::Langtrace, "llm.model"),
        (Mapper::Legacy, "gen_ai.request.model"),
    ];
    for (mapper, key) in model_keys {
        let spans = synth(timed(1), true, mapper);
        let provider = span(&spans, "provider.call");
        assert_eq!(
            text(provider, key),
            Some(requested().to_string().as_str()),
            "{mapper:?}"
        );
        assert!(
            !all_text(&spans).contains(UPSTREAM_MODEL),
            "{mapper:?} leaks the upstream model"
        );
    }
    let served_group = served().to_string();
    let spans = synth(timed(1), false, Mapper::GenAi);
    assert_eq!(
        text(span(&spans, "provider.call"), "litellm.served_group"),
        Some(served_group.as_str()),
        "the served group is its own attribute"
    );
    assert_ne!(requested(), served());
}

#[test]
fn each_mapper_emits_its_attribute_namespace() {
    for mapper in MAPPERS {
        let spans = synth(timed(1), false, mapper);
        let provider = span(&spans, "provider.call");
        let emitted = keys(provider);
        let own = declared(mapper);
        for key in &own {
            assert!(emitted.contains(key), "{mapper:?} does not write {key}");
        }
        for other in MAPPERS {
            for key in declared(other) {
                if !own.contains(&key) {
                    assert!(
                        !emitted.contains(&key),
                        "{mapper:?} writes {key} of {other:?}"
                    );
                }
            }
        }
    }
    assert_eq!(
        text(
            span(
                &synth(timed(1), false, Mapper::OpenInference),
                "provider.call"
            ),
            "openinference.span.kind"
        ),
        Some("LLM")
    );
    assert_eq!(
        text(
            span(&synth(timed(1), false, Mapper::Langfuse), "provider.call"),
            "langfuse.observation.type"
        ),
        Some("generation")
    );
}

#[test]
fn token_counts_and_cost_follow_the_usage_in_every_vocabulary() {
    let spans = synth(timed(1), false, Mapper::Legacy);
    let provider = span(&spans, "provider.call");
    assert_eq!(
        attr(provider, "gen_ai.usage.input_tokens"),
        Some(&AttrValue::Int(120))
    );
    assert_eq!(
        attr(provider, "gen_ai.usage.output_tokens"),
        Some(&AttrValue::Int(50))
    );
    assert_eq!(
        attr(provider, "gen_ai.usage.prompt_tokens"),
        Some(&AttrValue::Int(120))
    );
    assert_eq!(
        attr(provider, "gen_ai.usage.total_tokens"),
        Some(&AttrValue::Int(170))
    );
    assert_eq!(
        attr(provider, "gen_ai.usage.cache_read_input_tokens"),
        Some(&AttrValue::Int(20))
    );
    assert_eq!(
        attr(provider, "litellm.cost.total"),
        Some(&AttrValue::Double(0.12))
    );
    assert_eq!(
        attr(provider, "llm.is_streaming"),
        Some(&AttrValue::Bool(true))
    );
    assert_eq!(
        attr(provider, "gen_ai.response.time_to_first_chunk"),
        Some(&AttrValue::Double(1.0))
    );

    let langfuse = synth(timed(1), false, Mapper::Langfuse);
    let usage: Value = serde_json::from_str(
        text(
            span(&langfuse, "provider.call"),
            "langfuse.observation.usage_details",
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(usage, json!({ "input": 120, "output": 50, "total": 170 }));
}

#[test]
fn guardrail_events_become_guardrail_spans_under_the_request_root() {
    let guardrail = GuardrailId::new(Ulid::from_parts(31, 31));
    let mut event = timed(1);
    event.timeline = None;
    event.trace = None;
    event.event_at = at(2);
    event.role = OperationRole::Attached(AttachedRole::GuardrailPre);
    event.resource = ResourceRef::Guardrail(guardrail);
    let primary = timed(2);
    event.parent_request_id = Some(primary.request_id);
    let mut primary_trace = primary.clone();
    primary_trace.trace = None;

    let spans = synth(event, false, Mapper::GenAi);
    assert_eq!(names(&spans), ["guardrail"]);
    let guard = &spans[0];
    let root = span(&synth(primary_trace, false, Mapper::GenAi), "request").span_id;
    assert_eq!(guard.parent_span_id, Some(root));
    assert_eq!(
        text(guard, "litellm.guardrail.id"),
        Some(guardrail.to_string().as_str())
    );
    assert_eq!(text(guard, "litellm.guardrail.mode"), Some("guardrail_pre"));
    assert_eq!(
        (guard.start_unix_nano, guard.end_unix_nano),
        (nanos(2), nanos(2))
    );
}

#[test]
fn price_adjustment_events_synthesize_nothing() {
    let mut adjustment = timed(1);
    adjustment.adjusts_event_id = Some(EventId::new(Ulid::from_parts(99, 99)));
    let event = event_of(adjustment, false);
    assert!(synthesize(&event, &options(Mapper::GenAi, false)).is_empty());
    assert!(points(&event).is_empty());
}

#[tokio::test]
async fn an_adjustment_only_batch_posts_nothing() {
    let mut adjustment = timed(1);
    adjustment.adjusts_event_id = Some(EventId::new(Ulid::from_parts(99, 99)));
    let dest = FakeDestination::start().await.unwrap();
    let mut config = config_of(&dest, "http/protobuf");
    config["metrics"] = json!(true);
    config["endpoint"] = json!(dest.url("/v1/traces"));
    deliver(
        &config,
        IntegrationScope::Global,
        &[],
        &[event_of(adjustment, false)],
    )
    .await
    .unwrap();
    assert!(dest.received().is_empty());
}

#[test]
fn points_of_one_series_add_up_into_one_delta() {
    let mut other_key = timed(3);
    other_key.key = Some(litellm_domain::ids::ApiKeyId::new(Ulid::from_parts(70, 70)));
    let mut later = timed(2);
    later.timeline = Some(Timeline {
        received: at(6),
        admitted: at(6),
        dispatched: at(7),
        first_token: None,
        completed: at(9),
    });
    let all: Vec<_> = [timed(1), later, other_key]
        .into_iter()
        .flat_map(|usage| points(&event_of(usage, false)))
        .collect();
    let merged = aggregate(all);
    let calls: Vec<_> = merged
        .iter()
        .filter(|point| point.name == "litellm.calls")
        .collect();
    assert_eq!(calls.len(), 2, "two keys, two series");
    let shared = calls
        .iter()
        .find(|point| point.value == PointValue::Int(2))
        .unwrap();
    assert_eq!(
        (shared.start_unix_nano, shared.end_unix_nano),
        (nanos(2), nanos(9)),
        "the delta spans both intervals"
    );
    let input = merged
        .iter()
        .find(|point| {
            point.name == "litellm.tokens"
                && point.value == PointValue::Int(240)
                && point.attributes.contains(&(
                    "gen_ai.token.type".to_owned(),
                    AttrValue::Str("input".to_owned()),
                ))
        })
        .expect("input tokens of the shared series");
    assert_eq!(input.unit, "{token}");
}

fn metric_by_name<'a>(
    request: &'a ExportMetricsServiceRequest,
    name: &str,
) -> &'a opentelemetry_proto::tonic::metrics::v1::Metric {
    request
        .resource_metrics
        .iter()
        .flat_map(|resource| &resource.scope_metrics)
        .flat_map(|scope| &scope.metrics)
        .find(|metric| metric.name == name)
        .unwrap_or_else(|| panic!("no metric {name}"))
}

fn sum_of(
    metric: &opentelemetry_proto::tonic::metrics::v1::Metric,
) -> &opentelemetry_proto::tonic::metrics::v1::Sum {
    match metric.data.as_ref().unwrap() {
        metric::Data::Sum(sum) => sum,
        other => panic!("not a sum: {other:?}"),
    }
}

#[tokio::test]
async fn metrics_output_uses_delta_temporality() {
    let dest = FakeDestination::start().await.unwrap();
    let config = json!({
        "endpoint": dest.url("/otel/v1/traces"),
        "protocol": "http/protobuf",
        "metrics": true,
    });
    let batch = [event_of(timed(1), false), event_of(timed(2), false)];
    deliver(&config, IntegrationScope::Global, &[], &batch)
        .await
        .unwrap();
    let received = dest.received();
    assert_eq!(received.len(), 2);
    assert_eq!(received[0].uri, "/otel/v1/traces");
    assert_eq!(received[1].uri, "/otel/v1/metrics");

    let request = ExportMetricsServiceRequest::decode(received[1].body.as_ref()).unwrap();
    for name in ["litellm.calls", "litellm.tokens", "litellm.cost"] {
        let sum = sum_of(metric_by_name(&request, name));
        assert_eq!(
            sum.aggregation_temporality,
            AggregationTemporality::Delta as i32,
            "{name}"
        );
        assert!(sum.is_monotonic, "{name}");
    }
    let calls = sum_of(metric_by_name(&request, "litellm.calls"));
    assert_eq!(calls.data_points.len(), 1, "both events share one series");
    assert_eq!(
        calls.data_points[0].value,
        Some(number_data_point::Value::AsInt(2))
    );
    let attributes: Vec<(&str, &any_value::Value)> = calls.data_points[0]
        .attributes
        .iter()
        .filter_map(|pair| Some((pair.key.as_str(), pair.value.as_ref()?.value.as_ref()?)))
        .collect();
    let team = timed(1).team.to_string();
    let key = timed(1).key.unwrap().to_string();
    assert!(attributes.contains(&("litellm.team_id", &any_value::Value::StringValue(team))));
    assert!(attributes.contains(&("litellm.key_id", &any_value::Value::StringValue(key))));
    let tokens = sum_of(metric_by_name(&request, "litellm.tokens"));
    let values: Vec<_> = tokens
        .data_points
        .iter()
        .filter_map(|point| point.value)
        .collect();
    assert!(values.contains(&number_data_point::Value::AsInt(240)));
    assert!(values.contains(&number_data_point::Value::AsInt(100)));
    let cost = sum_of(metric_by_name(&request, "litellm.cost"));
    assert_eq!(
        cost.data_points[0].value,
        Some(number_data_point::Value::AsDouble(0.24))
    );
}

#[tokio::test]
async fn metrics_follow_the_protocol_and_stay_off_by_default() {
    let json_dest = FakeDestination::start().await.unwrap();
    let config = json!({
        "endpoint": json_dest.url("/v1/traces"),
        "protocol": "http/json",
        "metrics": true,
    });
    deliver(
        &config,
        IntegrationScope::Global,
        &[],
        &[event_of(timed(1), false)],
    )
    .await
    .unwrap();
    let received = json_dest.received();
    assert_eq!(received[1].uri, "/v1/metrics");
    let body: Value = serde_json::from_slice(&received[1].body).unwrap();
    let metric = &body["resourceMetrics"][0]["scopeMetrics"][0]["metrics"][0];
    assert_eq!(metric["sum"]["aggregationTemporality"], json!(1));

    let quiet = FakeDestination::start().await.unwrap();
    deliver(
        &config_of(&quiet, "http/protobuf"),
        IntegrationScope::Global,
        &[],
        &[event_of(timed(1), false)],
    )
    .await
    .unwrap();
    assert_eq!(quiet.received().len(), 1, "metrics are opt in");
}

#[tokio::test]
async fn metrics_need_a_traces_endpoint_to_derive_the_metrics_url() {
    let dest = FakeDestination::start().await.unwrap();
    let config = json!({
        "endpoint": dest.url("/collector/ingest"),
        "metrics": true,
    });
    assert_eq!(
        validate(&config, IntegrationScope::Global, &[]).await,
        Err(ConfigError::InvalidField {
            path: "metrics".to_owned()
        })
    );
}

#[tokio::test]
async fn a_failed_metrics_post_fails_the_delivery_after_the_spans_went_out() {
    let dest = FakeDestination::start().await.unwrap();
    let config = json!({
        "endpoint": dest.url("/v1/traces"),
        "protocol": "http/protobuf",
        "metrics": true,
    });
    dest.set(Behavior::Script(vec![
        Behavior::Status(200),
        Behavior::Status(503),
    ]));
    let sent = deliver(
        &config,
        IntegrationScope::Global,
        &[],
        &[event_of(timed(1), false)],
    )
    .await;
    assert_eq!(sent, Err(DeliveryError::Retryable { retry_after: None }));
    assert_eq!(dest.received().len(), 2);
}

fn request_end_event(first: &UsageEvent, seq: u64) -> IntegrationEvent {
    use litellm_domain::usage::event::RequestEnd;
    let end = RequestEnd {
        request_id: first.request_id,
        parent_request_id: None,
        org: first.org,
        team: first.team,
        key: first.key,
        controls: None,
        trace: Some(TRACE),
        received: at(0),
        completed: at(9),
        error: ErrorClass::Upstream(UpstreamErrorClass::RateLimited),
    };
    IntegrationEvent {
        schema_version: 1,
        seq,
        event_id: EventId::new(Ulid::from_parts(900, u128::from(seq))),
        kind: EventKind::RequestEnd,
        org: Some(first.org),
        team: Some(first.team),
        key: None,
        body: litellm_domain::integrations::EventBody::Other(serde_json::to_value(end).unwrap()),
        content: None,
    }
}

#[test]
fn a_request_whose_attempts_all_failed_has_exactly_one_root_span_from_its_end_event() {
    let first = failed(timed(1), 0);
    let mut second = failed(timed(2), 1);
    second.request_id = first.request_id;
    second.event_id = EventId::new(Ulid::from_parts(2, 2));
    let all: Vec<IntegrationEvent> = vec![
        event_of(first.clone(), false),
        event_of(second, false),
        request_end_event(&first, 3),
    ];
    let spans: Vec<Span> = all
        .iter()
        .flat_map(|event| synthesize(event, &options(Mapper::GenAi, false)))
        .collect();
    let roots: Vec<&Span> = spans.iter().filter(|span| span.name == "request").collect();
    assert_eq!(roots.len(), 1, "{:?}", names(&spans));
    let root = roots[0];
    assert_eq!(root.status, SpanStatus::Error);
    assert_eq!(root.parent_span_id, Some(TRACE.span_id));
    assert_eq!(root.trace_id, TRACE.trace_id);
    assert_eq!(root.start_unix_nano, nanos(0));
    assert_eq!(root.end_unix_nano, nanos(9));
    let attempts: Vec<&Span> = spans
        .iter()
        .filter(|span| span.name == "router.attempt")
        .collect();
    assert_eq!(attempts.len(), 2, "one attempt span per failed attempt");
    assert!(
        attempts
            .iter()
            .all(|attempt| attempt.parent_span_id == Some(root.span_id)),
        "every attempt hangs under the request root"
    );
    let legacy = synthesize(&all[2], &options(Mapper::GenAi, true));
    assert_eq!(names(&legacy), ["Received Proxy Server Request"]);
    assert_eq!(legacy[0].span_id, root.span_id);
}
