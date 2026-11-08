//! OTLP/HTTP trace bodies (OTLP specification, `ExportTraceServiceRequest`): protobuf and the
//! protobuf JSON mapping, both built from the official `opentelemetry-proto` messages so a
//! receiver decodes either one to the same spans.

use opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceRequest;
use opentelemetry_proto::tonic::common::v1::{AnyValue, InstrumentationScope, KeyValue, any_value};
use opentelemetry_proto::tonic::resource::v1::Resource;
use opentelemetry_proto::tonic::trace::v1::span::SpanKind as WireKind;
use opentelemetry_proto::tonic::trace::v1::status::StatusCode;
use opentelemetry_proto::tonic::trace::v1::{ResourceSpans, ScopeSpans, Span as WireSpan, Status};
use prost::Message;

use super::span::{AttrValue, Span, SpanKind, SpanStatus};

pub const SERVICE_NAME: &str = "litellm";
pub const SCOPE_NAME: &str = "litellm.integrations.otlp";

#[derive(Debug, thiserror::Error)]
#[error("the spans could not be encoded as OTLP JSON")]
pub struct EncodeError;

fn value_of(value: &AttrValue) -> any_value::Value {
    match value {
        AttrValue::Str(text) => any_value::Value::StringValue(text.clone()),
        AttrValue::Int(number) => any_value::Value::IntValue(*number),
        AttrValue::Bool(flag) => any_value::Value::BoolValue(*flag),
        AttrValue::Double(number) => any_value::Value::DoubleValue(*number),
    }
}

fn key_value(key: &str, value: any_value::Value) -> KeyValue {
    KeyValue {
        key: key.to_owned(),
        value: Some(AnyValue { value: Some(value) }),
        ..Default::default()
    }
}

fn wire_span(span: &Span) -> WireSpan {
    WireSpan {
        trace_id: span.trace_id.to_vec(),
        span_id: span.span_id.to_vec(),
        parent_span_id: span
            .parent_span_id
            .map(|id| id.to_vec())
            .unwrap_or_default(),
        name: span.name.clone(),
        kind: match span.kind {
            SpanKind::Internal => WireKind::Internal,
            SpanKind::Client => WireKind::Client,
        } as i32,
        start_time_unix_nano: span.start_unix_nano,
        end_time_unix_nano: span.end_unix_nano.max(span.start_unix_nano),
        attributes: span
            .attributes
            .iter()
            .map(|(key, value)| key_value(key, value_of(value)))
            .collect(),
        status: Some(Status {
            message: String::new(),
            code: match span.status {
                SpanStatus::Unset => StatusCode::Unset,
                SpanStatus::Ok => StatusCode::Ok,
                SpanStatus::Error => StatusCode::Error,
            } as i32,
        }),
        ..Default::default()
    }
}

pub fn request_of(spans: &[Span]) -> ExportTraceServiceRequest {
    ExportTraceServiceRequest {
        resource_spans: vec![ResourceSpans {
            resource: Some(Resource {
                attributes: vec![key_value(
                    "service.name",
                    any_value::Value::StringValue(SERVICE_NAME.to_owned()),
                )],
                ..Default::default()
            }),
            scope_spans: vec![ScopeSpans {
                scope: Some(InstrumentationScope {
                    name: SCOPE_NAME.to_owned(),
                    ..Default::default()
                }),
                spans: spans.iter().map(wire_span).collect(),
                ..Default::default()
            }],
            ..Default::default()
        }],
    }
}

pub fn spans_to_protobuf(spans: &[Span]) -> Vec<u8> {
    request_of(spans).encode_to_vec()
}

pub fn spans_to_json(spans: &[Span]) -> Result<Vec<u8>, EncodeError> {
    serde_json::to_vec(&request_of(spans)).map_err(|_| EncodeError)
}
