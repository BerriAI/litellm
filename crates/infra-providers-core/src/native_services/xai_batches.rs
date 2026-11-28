use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, Nullable, batches};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::exchange::{malformed, refused};
use crate::services::{ResultsPage, ServiceImpl};
use crate::spec::SpecService;

const MODEL: &str = "model";
const IN_PROGRESS: &str = "in_progress";
const COMPLETED: &str = "completed";
const CANCELLED: &str = "cancelled";

pub(super) struct XaiBatches;

#[derive(Deserialize)]
struct Wire {
    batch_id: String,
    name: Option<String>,
    expires_at: Option<Value>,
    state: Option<State>,
}

#[derive(Deserialize)]
struct State {
    num_requests: u64,
    num_pending: u64,
    num_success: u64,
    num_error: u64,
    num_cancelled: u64,
}

impl State {
    fn settled_total(&self) -> Option<u64> {
        self.num_pending
            .checked_add(self.num_success)?
            .checked_add(self.num_error)?
            .checked_add(self.num_cancelled)
    }

    fn status(&self) -> &'static str {
        if self.num_requests == 0
            || self.num_pending > 0
            || self.settled_total() != Some(self.num_requests)
        {
            IN_PROGRESS
        } else if self.num_cancelled > 0 {
            CANCELLED
        } else {
            COMPLETED
        }
    }
}

#[derive(Deserialize)]
struct Results {
    results: Vec<ResultRow>,
    pagination_token: Option<String>,
}

#[derive(Deserialize)]
struct ResultRow {
    batch_request_id: String,
    batch_result: Option<BatchResult>,
    error_message: Option<Value>,
}

#[derive(Deserialize)]
struct BatchResult {
    response: Option<Map<String, Value>>,
}

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn row(result: ResultRow) -> Value {
    let response = match (result.error_message, result.batch_result) {
        (
            None,
            Some(BatchResult {
                response: Some(typed),
            }),
        ) if typed.len() == 1 => typed.into_iter().next().map(|(_, body)| body),
        _ => None,
    };
    match response {
        Some(body) => json!({
            "custom_id": result.batch_request_id,
            "response": {"status_code": 200, "body": body}
        }),
        None => json!({"custom_id": result.batch_request_id}),
    }
}

impl ServiceImpl for XaiBatches {
    fn service(&self) -> SpecService {
        SpecService::Batches
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        let request: batches::CreateRequest =
            serde_json::from_value(request).map_err(|_| unsupported())?;
        if request.metadata.is_some()
            || request.output_expires_after.is_some()
            || request.extra.keys().any(|name| name != MODEL)
        {
            return Err(unsupported());
        }
        Ok(json!({
            "name": format!("litellm-{}", request.input_file_id),
            "input_file_id": request.input_file_id,
        }))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Wire = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let status = wire.state.as_ref().map_or(IN_PROGRESS, State::status);
        let request_counts = wire.state.as_ref().map(|state| batches::RequestCounts {
            total: state.num_requests,
            completed: state.num_success,
            failed: state.num_error,
            extra: Extra::new(),
        });
        let extra: Extra = [
            ("name", wire.name.map(Value::from)),
            ("expires_at", wire.expires_at),
        ]
        .into_iter()
        .filter_map(|(name, value)| Some((name.to_owned(), value.filter(|v| !v.is_null())?)))
        .collect();
        let canonical = batches::Batch {
            id: wire.batch_id,
            status: status.to_owned(),
            object: Some("batch".to_owned()),
            endpoint: None,
            input_file_id: None,
            completion_window: None,
            output_file_id: Nullable::Null,
            error_file_id: Nullable::Null,
            request_counts,
            extra,
        };
        serde_json::to_vec(&canonical)
            .map(Bytes::from)
            .map_err(|_| malformed())
    }

    fn cancel_segments(&self, id: &str) -> Vec<String> {
        vec![format!("{id}:cancel")]
    }

    fn paginated_results(&self) -> bool {
        true
    }

    fn results_page(&self, wire: Bytes) -> Result<ResultsPage, UpstreamError> {
        let page: Results = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        Ok(ResultsPage {
            rows: page.results.into_iter().map(row).collect(),
            next: page.pagination_token.filter(|token| !token.is_empty()),
        })
    }
}
