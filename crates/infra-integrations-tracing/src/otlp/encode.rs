//! OTLP/HTTP trace bodies (OTLP specification, `ExportTraceServiceRequest`): protobuf and the
//! protobuf JSON mapping, both built from the official `opentelemetry-proto` messages so a
//! receiver decodes either one to the same spans.

use opentelemetry_proto::tonic::collector::metrics::v1::ExportMetricsServiceRequest;
use opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceRequest;
use opentelemetry_proto::tonic::common::v1::{AnyValue, InstrumentationScope, KeyValue, any_value};
use opentelemetry_proto::tonic::metrics::v1::{
    AggregationTemporality, Metric, NumberDataPoint, ResourceMetrics, ScopeMetrics, Sum, metric,
    number_data_point,
};
use opentelemetry_proto::tonic::resource::v1::Resource;
use opentelemetry_proto::tonic::trace::v1::span::SpanKind as WireKind;
use opentelemetry_proto::tonic::trace::v1::status::StatusCode;
use opentelemetry_proto::tonic::trace::v1::{ResourceSpans, ScopeSpans, Span as WireSpan, Status};
use prost::Message;

use super::metrics_out::{Point, PointValue};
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
            SpanKind::Server => WireKind::Server,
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

fn data_point(point: &Point) -> NumberDataPoint {
    NumberDataPoint {
        attributes: point
            .attributes
            .iter()
            .map(|(key, value)| key_value(key, value_of(value)))
            .collect(),
        start_time_unix_nano: point.start_unix_nano,
        time_unix_nano: point.end_unix_nano.max(point.start_unix_nano),
        value: Some(match point.value {
            PointValue::Int(number) => number_data_point::Value::AsInt(number),
            PointValue::Double(number) => number_data_point::Value::AsDouble(number),
        }),
        ..Default::default()
    }
}

fn metric_of(name: &str, points: &[&Point]) -> Metric {
    Metric {
        name: name.to_owned(),
        unit: points
            .first()
            .map(|point| point.unit)
            .unwrap_or("")
            .to_owned(),
        data: Some(metric::Data::Sum(Sum {
            data_points: points.iter().map(|point| data_point(point)).collect(),
            aggregation_temporality: AggregationTemporality::Delta as i32,
            is_monotonic: true,
        })),
        ..Default::default()
    }
}

pub fn metrics_request_of(points: &[Point]) -> ExportMetricsServiceRequest {
    let mut names: Vec<&'static str> = points.iter().map(|point| point.name).collect();
    names.sort_unstable();
    names.dedup();
    ExportMetricsServiceRequest {
        resource_metrics: vec![ResourceMetrics {
            resource: Some(Resource {
                attributes: vec![key_value(
                    "service.name",
                    any_value::Value::StringValue(SERVICE_NAME.to_owned()),
                )],
                ..Default::default()
            }),
            scope_metrics: vec![ScopeMetrics {
                scope: Some(InstrumentationScope {
                    name: SCOPE_NAME.to_owned(),
                    ..Default::default()
                }),
                metrics: names
                    .into_iter()
                    .map(|name| {
                        let series: Vec<&Point> =
                            points.iter().filter(|point| point.name == name).collect();
                        metric_of(name, &series)
                    })
                    .collect(),
                ..Default::default()
            }],
            ..Default::default()
        }],
    }
}

pub fn metrics_to_protobuf(points: &[Point]) -> Vec<u8> {
    metrics_request_of(points).encode_to_vec()
}

pub fn metrics_to_json(points: &[Point]) -> Result<Vec<u8>, EncodeError> {
    serde_json::to_vec(&metrics_request_of(points)).map_err(|_| EncodeError)
}
