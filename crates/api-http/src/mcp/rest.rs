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
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::routes::{McpHttp, McpRefusal, admit, refusal};
use crate::admin::shape;
use crate::session::{form_pairs, only};

/// The tools a caller may call, one page; `nextCursor` is there while more follow and `_meta`
/// carries what the catalog adds (for example the semantic filter's note).
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpRestToolList {
    #[schema(value_type = Vec<Object>)]
    pub tools: Vec<Value>,
    #[serde(rename = "nextCursor", skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
    #[serde(rename = "_meta", skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Option<Object>)]
    pub meta: Option<Value>,
}

/// One tool call: the tool's name and its arguments.
#[derive(Deserialize, utoipa::ToSchema)]
#[schema(as = McpRestCallBody)]
pub(crate) struct CallBody {
    name: String,
    #[serde(default)]
    #[schema(value_type = Object)]
    arguments: Map<String, Value>,
}

/// What the call of a tool returned: the MCP `CallToolResult` of the tool (its `content` blocks and
/// `isError`, and `structuredContent` when the tool declares an output schema).
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpToolResult {
    #[schema(value_type = Vec<Object>)]
    pub content: Vec<Value>,
    #[serde(rename = "isError", skip_serializing_if = "Option::is_none")]
    pub is_error: Option<bool>,
    #[serde(rename = "structuredContent", skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Option<Object>)]
    pub structured_content: Option<Value>,
}

/// The reason of a failed REST call: `code` is the kind (`invalid_request`, `invalid_params`,
/// `invalid_cursor`, `unknown_tool`, `not_found`, `catalog_unavailable` or the kind of the failed
/// call), `server` names the server a call needs authorization for.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpRestErrorBody {
    pub code: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub server: Option<String>,
}

/// `{"error": {"code", "server"}}`, the failure of a REST call.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpRestErrorReply {
    pub error: McpRestErrorBody,
}

/// What a REST route answers when it fails: the refusal of a request that is not admitted
/// (`{"error": "<code>"}`) or the failure of the call itself.
#[derive(Serialize, utoipa::ToSchema)]
#[serde(untagged)]
pub enum McpRestFailure {
    Refusal(McpRefusal),
    Failure(McpRestErrorReply),
}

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

fn error_reply(status: u16, kind: &str, server: Option<String>) -> Response {
    json_reply(
        StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        &shape(&McpRestErrorReply {
            error: McpRestErrorBody {
                code: kind.to_owned(),
                server,
            },
        }),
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
            Some(server.to_string())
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
        Ok(listed) => json_reply(
            StatusCode::OK,
            &shape(&McpRestToolList {
                tools: listed.tools,
                next_cursor: listed.next_cursor,
                meta: listed.meta,
            }),
        ),
        Err(error) => flow_failure(&error),
    }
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
    // A tool call answered as one JSON body is not a streaming request: a client that leaves does
    // not cancel it (design §8.4 client disconnect, user ruling 2026-12-04). It runs in a task of
    // its own, so the handler future being dropped on a disconnect neither drops nor cancels it;
    // it settles as it would have and its answer is discarded. Only the gateway shutdown cancels
    // it.
    let cancel = st.config.shutdown.child_token();
    let owner = Arc::clone(&st);
    let principal = authenticated.principal;
    let answer = tokio::spawn(async move {
        owner
            .flows
            .call_tool(&principal, &scope, request, cancel)
            .await
    })
    .await;
    let answer = match answer {
        Ok(answer) => answer,
        Err(error) => {
            tracing::error!(%error, "the task of a rest tool call ended without an answer");
            return refusal(StatusCode::INTERNAL_SERVER_ERROR, "internal");
        }
    };
    match answer {
        Ok(ToolReply::Result(result)) => json_reply(StatusCode::OK, &result),
        Ok(ToolReply::Failed(failure)) => call_failure(&failure),
        Ok(ToolReply::InvalidArguments) => error_reply(400, "invalid_params", None),
        Ok(ToolReply::UnknownTool) => error_reply(404, "unknown_tool", None),
        Ok(ToolReply::InvalidContinuation) => error_reply(400, "invalid_params", None),
        Err(error) => flow_failure(&error),
    }
}
