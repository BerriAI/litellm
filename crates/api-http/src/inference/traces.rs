//! `/v1/traces*` (design §8.23.13, §16.1 #5; plan P9 Task 53b): read-only agent traces over the
//! request log. Every route authenticates as an inference caller; the use case scopes what the
//! caller sees, a trace outside it is a 404, and no reply carries a request or response body.
//! The query language of the old `POST /v1/traces/query` is not defined, so the query and help
//! routes answer 501. Traces are not stored here: `POST /v1/traces` and `/v1/logs` answer 410, and the
//! Claude Code gateway's OTLP intake answers 200 to a caller with a key and discards the body.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use axum::extract::{ConnectInfo, Path, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use http::request::Parts;
use http::{HeaderValue, StatusCode, header};
use jiff::Timestamp;
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::platform::traces::{TraceError, TraceFlows};
use litellm_domain::platform::traces::{AgentTraceSummary, SpanSummary, TraceCursor, TraceSummary};
use serde_json::{Value, json};

use crate::auth::credentials;
use crate::client_ip::{TrustedProxies, request_context};
use crate::error::ErrorProtocol;
use crate::inference::fail;
use crate::ops::json_response;
use crate::session::{form_pairs, only};

const PATH: &str = "/v1/traces";
/// The largest body the Claude Code gateway's OTLP intake reads before it discards it.
const INGEST_MAX_BYTES: usize = 4 * 1024 * 1024;
const QUERY_NAMES: [&str; 4] = ["from", "to", "cursor", "limit"];

pub struct TracesApi<A: ApiAuthentication, S> {
    pub auth: Arc<A>,
    pub service: Arc<S>,
    pub trusted_proxies: TrustedProxies,
    pub identity_header_names: Vec<String>,
    pub webhook_header_names: Vec<String>,
}

pub fn router<A, S>(api: TracesApi<A, S>) -> Router
where
    A: ApiAuthentication + 'static,
    S: TraceFlows,
{
    Router::new()
        .route(PATH, get(list::<A, S>).post(gone::<A, S>))
        .route("/v1/logs", post(gone::<A, S>))
        .route("/claude_code_gateway/v1/traces", post(discard::<A, S>))
        .route("/claude_code_gateway/v1/logs", post(discard::<A, S>))
        .route("/claude_code_gateway/v1/metrics", post(discard::<A, S>))
        .route("/v1/traces/agents", get(agents::<A, S>))
        .route("/v1/traces/query", post(query_language::<A, S>))
        .route("/v1/traces/query/help", get(query_language::<A, S>))
        .route("/v1/traces/{trace_id}", get(trace::<A, S>))
        .route("/v1/traces/{trace_id}/spans/{span_id}", get(span::<A, S>))
        .route(
            "/v1/traces/{trace_id}/spans/{span_id}/error",
            get(span_error::<A, S>),
        )
        .with_state(Arc::new(api))
}

fn refusal(status: StatusCode, kind: &str, code: &str, message: &str) -> Response {
    let body = json!({"error": {"message": message, "type": kind, "code": code}});
    private(json_response(status, &body))
}

fn private(mut response: Response) -> Response {
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

fn bad(code: &str, message: &str) -> Response {
    refusal(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        code,
        message,
    )
}

fn failure(error: &TraceError) -> Response {
    let message = error.to_string();
    match error {
        TraceError::NotConfigured => refusal(
            StatusCode::NOT_IMPLEMENTED,
            "server_error",
            "traces_not_configured",
            &message,
        ),
        TraceError::NotFound => refusal(
            StatusCode::NOT_FOUND,
            "not_found_error",
            "not_found",
            &message,
        ),
        TraceError::InvalidWindow(_) => bad("invalid_window", &message),
        TraceError::InvalidPage => bad("invalid_page", &message),
        TraceError::Timeout => refusal(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "query_timeout",
            &message,
        ),
        TraceError::Unavailable => refusal(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "traces_unavailable",
            &message,
        ),
    }
}

async fn authenticate<A, S>(
    api: &TracesApi<A, S>,
    parts: &Parts,
) -> Result<Arc<Principal>, Box<Response>>
where
    A: ApiAuthentication + 'static,
{
    let refused = |error: AppError| Box::new(fail(&error, ErrorProtocol::OpenAi));
    let creds = credentials(&parts.headers).map_err(|error| refused(error.into()))?;
    let peer = parts
        .extensions
        .get::<ConnectInfo<SocketAddr>>()
        .map(|connected| connected.0)
        .ok_or_else(|| refused(AppError::Internal("the peer address is not available")))?;
    let ctx = request_context(
        parts,
        peer,
        &api.trusted_proxies,
        PATH,
        &api.identity_header_names,
        &api.webhook_header_names,
    );
    api.auth
        .authenticate_inference(creds.as_ref(), &ctx)
        .await
        .map_err(|error| refused(error.into()))
}

/// The window, cursor and limit of a list; a name given twice is refused.
struct ListQuery {
    from: Option<Timestamp>,
    to: Option<Timestamp>,
    cursor: Option<TraceCursor>,
    limit: Option<u32>,
}

fn cursor_text(cursor: &TraceCursor) -> String {
    format!("{}.{}", cursor.started_at.as_microsecond(), cursor.trace_id)
}

fn query_of(raw: Option<&str>) -> Result<ListQuery, Box<Response>> {
    let pairs = form_pairs(raw.unwrap_or("").as_bytes());
    if QUERY_NAMES
        .iter()
        .any(|name| pairs.iter().filter(|(key, _)| key == name).count() > 1)
    {
        return Err(Box::new(bad(
            "invalid_query",
            "a query parameter is given more than once",
        )));
    }
    let time = |name: &str| {
        only(&pairs, name)
            .map(|text| {
                text.parse::<Timestamp>()
                    .map_err(|_| Box::new(bad("invalid_query", "a time is not RFC 3339")))
            })
            .transpose()
    };
    let cursor = only(&pairs, "cursor")
        .map(|text| {
            let invalid = || Box::new(bad("invalid_cursor", "the cursor is not valid"));
            let (micros, id) = text.split_once('.').ok_or_else(invalid)?;
            let started_at = micros
                .parse::<i64>()
                .ok()
                .and_then(|us| Timestamp::from_microsecond(us).ok())
                .ok_or_else(invalid)?;
            Ok::<_, Box<Response>>(TraceCursor {
                started_at,
                trace_id: id.to_owned(),
            })
        })
        .transpose()?;
    let limit = only(&pairs, "limit")
        .map(|text| {
            text.parse::<u32>()
                .map_err(|_| Box::new(failure(&TraceError::InvalidPage)))
        })
        .transpose()?;
    Ok(ListQuery {
        from: time("from")?,
        to: time("to")?,
        cursor,
        limit,
    })
}

fn trace_json(trace: &TraceSummary) -> Value {
    json!({
        "trace_id": trace.trace_id,
        "started_at": trace.started_at.to_string(),
        "last_started_at": trace.last_started_at.to_string(),
        "spans": trace.spans,
        "errors": trace.errors,
        "duration_ms": trace.duration_ms,
    })
}

fn agent_json(agent: &AgentTraceSummary) -> Value {
    json!({
        "agent_id": agent.agent_id.to_string(),
        "spans": agent.spans,
        "errors": agent.errors,
        "traces": agent.traces,
        "first_at": agent.first_at.to_string(),
        "last_at": agent.last_at.to_string(),
    })
}

fn id_text(id: Option<ulid::Ulid>) -> Value {
    id.map_or(Value::Null, |ulid| Value::String(ulid.to_string()))
}

/// A span: the metadata of its request, no body.
fn span_json(span: &SpanSummary) -> Value {
    json!({
        "span_id": span.span_id,
        "trace_id": span.trace_id,
        "started_at": span.started_at.to_string(),
        "duration_ms": span.duration_ms,
        "ttft_ms": span.ttft_ms,
        "surface": span.surface,
        "route_family": span.route_family,
        "http_status": span.http_status,
        "outcome": span.outcome,
        "org_id": id_text(span.org_id),
        "team_id": id_text(span.team_id),
        "user_id": id_text(span.user_id),
        "key_id": id_text(span.key_id),
        "agent_id": id_text(span.agent_id),
        "session_id": span.session_id,
        "served_group_id": id_text(span.served_group_id),
        "deployment_id": id_text(span.deployment_id),
        "provider": span.provider,
        "attempts": span.attempts,
        "mcp_server_id": id_text(span.mcp_server_id),
        "tool_name": span.tool_name,
    })
}

async fn list<A, S>(State(api): State<Arc<TracesApi<A, S>>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: TraceFlows,
{
    let (parts, _) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(response) => return *response,
    };
    let query = match query_of(parts.uri.query()) {
        Ok(query) => query,
        Err(response) => return *response,
    };
    match api
        .service
        .list(&principal, query.from, query.to, query.cursor, query.limit)
        .await
    {
        Ok(page) => private(json_response(
            StatusCode::OK,
            &json!({
                "traces": page.traces.iter().map(trace_json).collect::<Vec<_>>(),
                "next_cursor": page.next.as_ref().map(cursor_text),
            }),
        )),
        Err(error) => failure(&error),
    }
}

async fn agents<A, S>(State(api): State<Arc<TracesApi<A, S>>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: TraceFlows,
{
    let (parts, _) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(response) => return *response,
    };
    let query = match query_of(parts.uri.query()) {
        Ok(query) => query,
        Err(response) => return *response,
    };
    match api.service.agents(&principal, query.from, query.to).await {
        Ok(agents) => private(json_response(
            StatusCode::OK,
            &json!({"agents": agents.iter().map(agent_json).collect::<Vec<_>>()}),
        )),
        Err(error) => failure(&error),
    }
}

async fn trace<A, S>(
    State(api): State<Arc<TracesApi<A, S>>>,
    Path(trace_id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: TraceFlows,
{
    let (parts, _) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(response) => return *response,
    };
    match api.service.trace(&principal, &trace_id).await {
        Ok(spans) => private(json_response(
            StatusCode::OK,
            &json!({
                "trace_id": trace_id,
                "spans": spans.iter().map(span_json).collect::<Vec<_>>(),
            }),
        )),
        Err(error) => failure(&error),
    }
}

async fn span<A, S>(
    State(api): State<Arc<TracesApi<A, S>>>,
    Path((trace_id, span_id)): Path<(String, String)>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: TraceFlows,
{
    let (parts, _) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(response) => return *response,
    };
    match api.service.span(&principal, &trace_id, &span_id).await {
        Ok(span) => private(json_response(StatusCode::OK, &span_json(&span))),
        Err(error) => failure(&error),
    }
}

async fn span_error<A, S>(
    State(api): State<Arc<TracesApi<A, S>>>,
    Path((trace_id, span_id)): Path<(String, String)>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: TraceFlows,
{
    let (parts, _) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(response) => return *response,
    };
    match api
        .service
        .span_error(&principal, &trace_id, &span_id)
        .await
    {
        Ok(span) => private(json_response(
            StatusCode::OK,
            &json!({
                "span_id": span.span_id,
                "trace_id": span.trace_id,
                "outcome": span.outcome,
                "http_status": span.http_status,
                "upstream_status": span.upstream_status,
                "error_code": span.error_code,
                "error_message": span.error_message,
            }),
        )),
        Err(error) => failure(&error),
    }
}

/// `POST /v1/traces/query` and `GET /v1/traces/query/help`: the query language is not defined.
async fn query_language<A, S>(State(api): State<Arc<TracesApi<A, S>>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: TraceFlows,
{
    let (parts, _) = req.into_parts();
    if let Err(response) = authenticate(&api, &parts).await {
        return *response;
    }
    refusal(
        StatusCode::NOT_IMPLEMENTED,
        "server_error",
        "query_language_not_defined",
        "the trace query language is not defined",
    )
}

/// `POST /v1/traces` and `POST /v1/logs` (design §8.23.13): the gateway stores no trace, so the
/// answer is a fixed 410 that points the client at the trace backend.
async fn gone<A, S>(State(api): State<Arc<TracesApi<A, S>>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: TraceFlows,
{
    let (parts, _) = req.into_parts();
    if let Err(response) = authenticate(&api, &parts).await {
        return *response;
    }
    refusal(
        StatusCode::GONE,
        "invalid_request_error",
        "traces_not_stored",
        "the gateway stores no traces; send them to the trace backend directly",
    )
}

/// `POST /claude_code_gateway/v1/{traces,logs,metrics}` (design §8.23.13): a caller with a key gets
/// 200 and the body, at most 4 MiB, is read and dropped.
async fn discard<A, S>(State(api): State<Arc<TracesApi<A, S>>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: TraceFlows,
{
    let (parts, body) = req.into_parts();
    if let Err(response) = authenticate(&api, &parts).await {
        return *response;
    }
    match axum::body::to_bytes(body, INGEST_MAX_BYTES).await {
        Ok(_) => private(json_response(StatusCode::OK, &json!({}))),
        Err(_) => refusal(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            "payload_too_large",
            "the telemetry body is larger than the gateway reads",
        ),
    }
}
