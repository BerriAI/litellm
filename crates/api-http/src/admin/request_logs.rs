//! `/admin/v1/request-logs`, `/admin/v1/sessions/{id}/request-logs` and the erasure request
//! (design §8.26.5; plan P10 Task 30). Every handler hands the actor to the use case, which
//! decides what the caller may see; nothing here filters rows or checks a role.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use http::StatusCode;
use http::header::{CACHE_CONTROL, CONTENT_TYPE, HeaderValue, X_CONTENT_TYPE_OPTIONS};
use jiff::Timestamp;
use litellm_app::admin::request_logs::{
    ErasureRequest, ErasureSubject, ListRequest, LogCursor, LogDetail, LogFilter, LogPage, LogRow,
    RequestLogFlows,
};
use litellm_domain::ids::{EndUserId, OrgId, UserId};
use serde::Deserialize;
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IdempotencyKey, json_body};
use super::{ok, parsed, query_param};
use crate::session::{PublicEdge, json_reply};

const DEFAULT_LIMIT: u32 = 50;

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: RequestLogFlows,
{
    Router::new()
        .route("/admin/v1/request-logs", get(list::<Au, S>))
        .route("/admin/v1/request-logs/erasure", post(erase::<Au, S>))
        .route("/admin/v1/request-logs/{request_id}", get(detail::<Au, S>))
        .route(
            "/admin/v1/request-logs/{request_id}/body",
            get(body::<Au, S>),
        )
        .route(
            "/admin/v1/sessions/{session_id}/request-logs",
            get(session::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

/// An id of the query, as the UUID the column holds.
fn uuid_param(query: &Option<String>, name: &str) -> Result<Option<ulid::Ulid>, AdminError> {
    query_param::<ulid::Ulid>(query, name)
}

fn ulid_text(id: ulid::Ulid) -> String {
    id.to_string()
}

pub(super) fn timestamp(
    query: &Option<String>,
    name: &str,
) -> Result<Option<Timestamp>, AdminError> {
    query_param::<Timestamp>(query, name)
}

fn cursor_text(c: &LogCursor) -> String {
    format!("{}.{}", c.started_at.as_microsecond(), c.request_id)
}

/// A cursor that does not parse is a bad request; one that parses but was never issued only
/// moves the position, the visible scope is a predicate of the SQL.
pub(super) fn cursor_of(query: &Option<String>) -> Result<Option<LogCursor>, AdminError> {
    let Some(raw) = query_param::<String>(query, "cursor")? else {
        return Ok(None);
    };
    let bad = || AdminError::bad_request("`cursor` is not valid");
    let (micros, id) = raw.split_once('.').ok_or_else(bad)?;
    let started_at =
        Timestamp::from_microsecond(micros.parse().map_err(|_| bad())?).map_err(|_| bad())?;
    Ok(Some(LogCursor {
        started_at,
        request_id: id.to_owned(),
    }))
}

pub(super) fn limit_of(query: &Option<String>) -> Result<u32, AdminError> {
    Ok(query_param::<u32>(query, "limit")?.unwrap_or(DEFAULT_LIMIT))
}

fn filter_of(query: &Option<String>) -> Result<(LogFilter, bool), AdminError> {
    let me = matches!(
        query_param::<String>(query, "user_id")?.as_deref(),
        Some("me")
    );
    let filter = LogFilter {
        org_id: uuid_param(query, "org_id")?,
        team_id: uuid_param(query, "team_id")?,
        project_id: uuid_param(query, "project_id")?,
        key_id: uuid_param(query, "key_id")?,
        user_id: if me {
            None
        } else {
            uuid_param(query, "user_id")?
        },
        end_user_id: uuid_param(query, "end_user_id")?,
        agent_id: uuid_param(query, "agent_id")?,
        model_group_id: uuid_param(query, "model_group_id")?,
        deployment_id: uuid_param(query, "deployment_id")?,
        provider: query_param(query, "provider")?,
        route_family: query_param(query, "route_family")?,
        outcome: query_param(query, "outcome")?,
        http_status: query_param(query, "http_status")?,
        session_id: query_param(query, "session_id")?,
        tag: query_param(query, "tag")?,
        guardrail_id: uuid_param(query, "guardrail_id")?,
        mcp_server_id: uuid_param(query, "mcp_server_id")?,
        tool: query_param(query, "tool")?,
        min_duration_ms: query_param(query, "min_duration_ms")?,
        request_id_prefix: query_param(query, "request_id_prefix")?,
        trace_id: query_param(query, "trace_id")?,
    };
    Ok((filter, me))
}

fn opt_id(id: Option<ulid::Ulid>) -> Value {
    id.map_or(Value::Null, |u| Value::String(ulid_text(u)))
}

/// A row as the API shows it. The money field is only in the detail of one request: the list and
/// every aggregate leave it out, it is not a figure to add up.
fn row_json(r: &LogRow, with_cost: bool) -> Value {
    let mut v = json!({
        "request_id": r.request_id,
        "started_at": r.started_at.to_string(),
        "duration_ms": r.duration_ms,
        "ttft_ms": r.ttft_ms,
        "surface": r.surface,
        "route_family": r.route_family,
        "http_status": r.http_status,
        "outcome": r.outcome,
        "error_code": r.error_code,
        "error_message": r.error_message,
        "upstream_status": r.upstream_status,
        "key_id": opt_id(r.key_id),
        "key_prefix": r.key_prefix,
        "org_id": opt_id(r.org_id),
        "team_id": opt_id(r.team_id),
        "project_id": opt_id(r.project_id),
        "user_id": opt_id(r.user_id),
        "end_user_id": opt_id(r.end_user_id),
        "agent_id": opt_id(r.agent_id),
        "session_id": r.session_id,
        "tags": r.tags,
        "requested_model": r.requested_model,
        "served_group_id": opt_id(r.served_group_id),
        "deployment_id": opt_id(r.deployment_id),
        "provider": r.provider,
        "attempts": r.attempts,
        "fallback_used": r.fallback_used,
        "cache_hit": r.cache_hit,
        "stream": r.stream,
        "usage_summary": r.usage_summary,
        "trace_id": r.trace_id,
        "mcp_server_id": opt_id(r.mcp_server_id),
        "tool_name": r.tool_name,
        "guardrail_summary": r.guardrail_summary,
        "body_stored": r.body_stored,
        "sample_weight": r.sample_weight,
        "sampled": r.sample_weight > 1,
    });
    if with_cost && let Some(fields) = v.as_object_mut() {
        fields.insert(
            "cost_display".to_owned(),
            r.cost_display
                .map_or(Value::Null, |c| Value::String(c.to_string())),
        );
    }
    v
}

pub(super) fn page_json(page: &LogPage) -> Value {
    json!({
        "items": page.rows.iter().map(|r| row_json(r, false)).collect::<Vec<_>>(),
        "next_cursor": page.next.as_ref().map(cursor_text),
    })
}

fn detail_json(d: &LogDetail) -> Value {
    let mut v = row_json(&d.row, true);
    let ledger = Value::Array(
        d.ledger
            .iter()
            .map(|l| {
                json!({
                    "kind": l.kind,
                    "id": ulid_text(l.id),
                    "state": l.state,
                    "cost": l.cost.map(|c| c.to_string()),
                })
            })
            .collect(),
    );
    if let Some(fields) = v.as_object_mut() {
        fields.insert("ledger".to_owned(), ledger);
    }
    v
}

#[utoipa::path(get, path = "/admin/v1/request-logs", tag = "request-logs", operation_id = "request_logs_list",
    params(("from" = String, Query, description = "UTC start, RFC 3339"), ("to" = String, Query, description = "UTC end; at most 31 days after from"),
           ("limit" = Option<u32>, Query), ("cursor" = Option<String>, Query)),
    responses((status = 200, body = Object), (status = 403, body = crate::admin::openapi::ErrorEnvelope),
              (status = 422, body = crate::admin::openapi::ErrorEnvelope), (status = 503, body = crate::admin::openapi::ErrorEnvelope)))]
async fn list<Au: AdminAuthority, S: RequestLogFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let from =
        timestamp(&query, "from")?.ok_or_else(|| AdminError::bad_request("`from` is required"))?;
    let to = timestamp(&query, "to")?.ok_or_else(|| AdminError::bad_request("`to` is required"))?;
    let (filter, me) = filter_of(&query)?;
    let page = st
        .service
        .list(
            &caller.actor,
            ListRequest {
                from,
                to,
                filter,
                me,
                cursor: cursor_of(&query)?,
                limit: limit_of(&query)?,
            },
        )
        .await?;
    Ok(ok(&page_json(&page)))
}

#[utoipa::path(get, path = "/admin/v1/request-logs/{request_id}", tag = "request-logs", operation_id = "request_logs_get",
    params(("request_id" = String, Path)),
    responses((status = 200, body = Object), (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
async fn detail<Au: AdminAuthority, S: RequestLogFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(request_id): Path<String>,
) -> Result<Response, AdminError> {
    let found = st.service.get(&caller.actor, &request_id).await?;
    Ok(ok(&detail_json(&found)))
}

#[utoipa::path(get, path = "/admin/v1/request-logs/{request_id}/body", tag = "request-logs", operation_id = "request_logs_body",
    params(("request_id" = String, Path)),
    responses((status = 200, body = Object), (status = 403, body = crate::admin::openapi::ErrorEnvelope),
              (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
async fn body<Au: AdminAuthority, S: RequestLogFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(request_id): Path<String>,
) -> Result<Response, AdminError> {
    let view = st.service.body(&caller.actor, &request_id).await?;
    let payload = json!({
        "request": view.request,
        "response": view.response,
        "upstream_request": view.upstream_request,
        "truncated": view.truncated,
    });
    let mut resp = (StatusCode::OK, payload.to_string()).into_response();
    let h = resp.headers_mut();
    h.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    h.insert(X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    h.insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    Ok(resp)
}

#[utoipa::path(get, path = "/admin/v1/sessions/{session_id}/request-logs", tag = "request-logs", operation_id = "session_request_logs",
    params(("session_id" = String, Path), ("from" = Option<String>, Query), ("to" = Option<String>, Query),
           ("limit" = Option<u32>, Query), ("cursor" = Option<String>, Query)),
    responses((status = 200, body = Object), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn session<Au: AdminAuthority, S: RequestLogFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(session_id): Path<String>,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let page = st
        .service
        .session(
            &caller.actor,
            &session_id,
            timestamp(&query, "from")?,
            timestamp(&query, "to")?,
            cursor_of(&query)?,
            limit_of(&query)?,
        )
        .await?;
    Ok(ok(&page_json(&page)))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ErasureBody {
    user_id: Option<String>,
    end_user_id: Option<String>,
    /// The organization the erasure is limited to; an organization administrator must name its own.
    org_id: Option<String>,
}

#[utoipa::path(post, path = "/admin/v1/request-logs/erasure", tag = "request-logs", operation_id = "request_logs_erase",
    request_body = ErasureBody, params(("Idempotency-Key" = String, Header)),
    responses((status = 202, body = Object), (status = 400, body = crate::admin::openapi::ErrorEnvelope),
              (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn erase<Au: AdminAuthority, S: RequestLogFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    key: IdempotencyKey,
    req: Request,
) -> Result<Response, AdminError> {
    let key = key.require()?;
    let (parts, body) = req.into_parts();
    let body: ErasureBody = json_body(&parts.headers, body).await?;
    let subject = match (&body.user_id, &body.end_user_id) {
        (Some(user), None) => ErasureSubject::User(parsed::<UserId>(user, "user_id")?.ulid()),
        (None, Some(end_user)) => {
            ErasureSubject::EndUser(parsed::<EndUserId>(end_user, "end_user_id")?.ulid())
        }
        _ => {
            return Err(AdminError::bad_request(
                "name exactly one of `user_id` and `end_user_id`",
            ));
        }
    };
    let org = body
        .org_id
        .as_deref()
        .map(|o| parsed::<OrgId>(o, "org_id"))
        .transpose()?;
    let id = st
        .service
        .erase(&caller.actor, &key, ErasureRequest { org, subject })
        .await?;
    Ok(json_reply(
        StatusCode::ACCEPTED,
        &json!({ "id": ulid_text(id), "state": "pending" }),
    ))
}
