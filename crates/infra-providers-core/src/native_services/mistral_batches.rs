use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, Nullable, batches};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::exchange::{malformed, refused};
use crate::services::ServiceImpl;
use crate::spec::SpecService;

const MODEL: &str = "model";
const CREATED_AT: &str = "created_at";
const STARTED_AT: &str = "started_at";
const COMPLETED_AT: &str = "completed_at";
const WINDOW_UNIT: &str = "h";

pub(super) struct MistralBatches;

#[derive(Deserialize)]
struct Wire {
    id: String,
    status: String,
    endpoint: Option<String>,
    #[serde(default)]
    input_files: Vec<String>,
    output_file: Option<String>,
    error_file: Option<String>,
    total_requests: Option<u64>,
    succeeded_requests: Option<u64>,
    failed_requests: Option<u64>,
    metadata: Option<Value>,
    created_at: Option<u64>,
    started_at: Option<u64>,
    completed_at: Option<u64>,
}

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn timeout_hours(window: &str) -> Result<u64, UpstreamError> {
    window
        .strip_suffix(WINDOW_UNIT)
        .and_then(|hours| hours.parse::<u64>().ok())
        .filter(|hours| *hours > 0)
        .ok_or_else(unsupported)
}

fn nullable(value: Option<String>) -> Nullable<String> {
    value.map_or(Nullable::Null, Nullable::Value)
}

impl ServiceImpl for MistralBatches {
    fn service(&self) -> SpecService {
        SpecService::Batches
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        let request: batches::CreateRequest =
            serde_json::from_value(request).map_err(|_| unsupported())?;
        let model = match request.extra.get(MODEL) {
            Some(Value::String(model)) => model.clone(),
            _ => return Err(unsupported()),
        };
        if request.output_expires_after.is_some() || request.extra.keys().any(|name| name != MODEL)
        {
            return Err(unsupported());
        }
        let mut wire = Map::from_iter([
            ("input_files".to_owned(), json!([request.input_file_id])),
            ("endpoint".to_owned(), Value::String(request.endpoint)),
            (MODEL.to_owned(), Value::String(model)),
            (
                "timeout_hours".to_owned(),
                json!(timeout_hours(&request.completion_window)?),
            ),
        ]);
        if let Some(metadata) = request.metadata {
            wire.insert("metadata".to_owned(), metadata);
        }
        Ok(Value::Object(wire))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Wire = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let request_counts = match (
            wire.total_requests,
            wire.succeeded_requests,
            wire.failed_requests,
        ) {
            (Some(total), Some(completed), Some(failed)) => Some(batches::RequestCounts {
                total,
                completed,
                failed,
                extra: Extra::new(),
            }),
            _ => None,
        };
        let extra: Extra = [
            (CREATED_AT, wire.created_at.map(Value::from)),
            (STARTED_AT, wire.started_at.map(Value::from)),
            (COMPLETED_AT, wire.completed_at.map(Value::from)),
            ("metadata", wire.metadata),
        ]
        .into_iter()
        .filter_map(|(name, value)| Some((name.to_owned(), value.filter(|v| !v.is_null())?)))
        .collect();
        let canonical = batches::Batch {
            id: wire.id,
            status: wire.status,
            object: Some("batch".to_owned()),
            endpoint: wire.endpoint,
            input_file_id: wire.input_files.into_iter().next(),
            completion_window: None,
            output_file_id: nullable(wire.output_file),
            error_file_id: nullable(wire.error_file),
            request_counts,
            extra,
        };
        serde_json::to_vec(&canonical)
            .map(Bytes::from)
            .map_err(|_| malformed())
    }
}
