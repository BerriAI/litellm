//! `/mcp-rest/tools/list` and `/mcp-rest/tools/call` (design §8.10.5, §8.10.8): the REST face of
//! the tool surface. Authentication, authorization, billing and error mapping are those of the
//! JSON-RPC path, because the request goes through the same use cases; only the framing differs.

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::{RawQuery, State};
use axum::response::Response;
use axum::routing::{get, post};
use bytes::Bytes;
use http::header::CONTENT_TYPE;
use http::{HeaderValue, Request, StatusCode};
use http_body_util::{BodyExt, LengthLimitError, Limited};
use litellm_app::mcp::call::{CallSource, McpCallError, ToolCallRequest};
use litellm_app::mcp::session::{McpFlowError, McpFlows, ToolReply};
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::mcp::session::RouteScope;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::routes::{McpHttp, admit, refusal};
use crate::session::{form_pairs, only};

pub fn routes<F: McpFlows>(state: Arc<McpHttp<F>>) -> Router {
    Router::new()
        .route("/mcp-rest/tools/list", get(list::<F>))
        .route("/mcp-rest/tools/call", post(call::<F>))
        .with_state(state)
}

fn json_reply(status: StatusCode, body: &Value) -> Response {
    let mut response = Response::new(Body::from(body.to_string()));
    *response.status_mut() = status;
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    response
}

fn error_reply(status: u16, kind: &str, extra: Option<(&str, Value)>) -> Response {
    let mut error = Map::new();
    error.insert("code".to_owned(), json!(kind));
    if let Some((key, value)) = extra {
        error.insert(key.to_owned(), value);
    }
    json_reply(
        StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        &json!({ "error": error }),
    )
}

fn flow_failure(error: &McpFlowError) -> Response {
    match error {
        McpFlowError::Catalog(
            litellm_app::mcp::catalog::CatalogError::InvalidCursor
            | litellm_app::mcp::catalog::CatalogError::Cursor(_)
            | litellm_app::mcp::catalog::CatalogError::CatalogChanged,
        ) => error_reply(400, "invalid_cursor", None),
        McpFlowError::Catalog(litellm_app::mcp::catalog::CatalogError::UnknownScope) => {
            error_reply(404, "not_found", None)
        }
        _ => error_reply(503, "catalog_unavailable", None),
    }
}

fn call_failure(error: &McpCallError) -> Response {
    let mapping = error.mapping();
    let server = match error {
        McpCallError::Unauthorized { server } | McpCallError::SetupRequired { server } => {
            Some(("server", json!(server.to_string())))
        }
        _ => None,
    };
    error_reply(mapping.http_status, mapping.kind, server)
}

async fn list<F: McpFlows>(
    State(st): State<Arc<McpHttp<F>>>,
    RawQuery(query): RawQuery,
    request: Request<Body>,
) -> Response {
    let (mut parts, _) = request.into_parts();
    let scope = RouteScope::Aggregate;
    let (authenticated, _) = match admit(&st, &mut parts, &scope).await {
        Ok(admitted) => admitted,
        Err(response) => return *response,
    };
    let pairs = form_pairs(query.as_deref().unwrap_or("").as_bytes());
    let cursor = only(&pairs, "cursor").map(str::to_owned);
    match st
        .flows
        .list_tools(&authenticated.principal, &scope, cursor.as_deref())
        .await
    {
        Ok(listed) => {
            let mut body = Map::new();
            body.insert("tools".to_owned(), Value::Array(listed.tools));
            if let Some(cursor) = listed.next_cursor {
                body.insert("nextCursor".to_owned(), Value::String(cursor));
            }
            if let Some(meta) = listed.meta {
                body.insert("_meta".to_owned(), meta);
            }
            json_reply(StatusCode::OK, &Value::Object(body))
        }
        Err(error) => flow_failure(&error),
    }
}

#[derive(Deserialize)]
struct CallBody {
    name: String,
    #[serde(default)]
    arguments: Map<String, Value>,
}

async fn call<F: McpFlows>(State(st): State<Arc<McpHttp<F>>>, request: Request<Body>) -> Response {
    let (mut parts, body) = request.into_parts();
    let scope = RouteScope::Aggregate;
    let (authenticated, _) = match admit(&st, &mut parts, &scope).await {
        Ok(admitted) => admitted,
        Err(response) => return *response,
    };
    let bytes: Bytes = match Limited::new(body, st.config.limits.max_message_bytes)
        .collect()
        .await
    {
        Ok(collected) => collected.to_bytes(),
        Err(error) if error.downcast_ref::<LengthLimitError>().is_some() => {
            return refusal(StatusCode::PAYLOAD_TOO_LARGE, "message_too_large");
        }
        Err(_) => return refusal(StatusCode::BAD_REQUEST, "unreadable_body"),
    };
    let Ok(call) = serde_json::from_slice::<CallBody>(&bytes) else {
        return error_reply(400, "invalid_request", None);
    };
    let request = ToolCallRequest {
        name: call.name,
        arguments: call.arguments,
        meta: None,
        source: CallSource::Rest,
        tags: Vec::new(),
        resume: None,
        end_user: RequestIdentities {
            header: None,
            body_user: None,
            anthropic_user_id: None,
            safety_identifier: None,
        },
    };
    let cancel = tokio_util::sync::CancellationToken::new();
    let _guard = cancel.clone().drop_guard();
    match st
        .flows
        .call_tool(&authenticated.principal, &scope, request, cancel)
        .await
    {
        Ok(ToolReply::Result(result)) => json_reply(StatusCode::OK, &result),
        Ok(ToolReply::Failed(failure)) => call_failure(&failure),
        Ok(ToolReply::InvalidArguments) => error_reply(400, "invalid_params", None),
        Ok(ToolReply::UnknownTool) => error_reply(404, "unknown_tool", None),
        Ok(ToolReply::InvalidContinuation) => error_reply(400, "invalid_params", None),
        Err(error) => flow_failure(&error),
    }
}
