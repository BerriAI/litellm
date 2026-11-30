//! `/admin/v1/mcp-sessions` (design §8.10.5): live downstream sessions of one organization, and
//! their termination. A response carries only the 8 character prefix of a session id.

use std::sync::Arc;

use axum::Router;
use axum::extract::{RawQuery, State};
use axum::response::Response;
use axum::routing::get;
use http::StatusCode;
use litellm_app::mcp::sessions::{
    SessionAdminError, SessionAdminFlows, SessionSelector, SessionSummary,
};
use litellm_domain::ids::{OrgId, UserId};
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group};
use super::{ok, parsed, query_param};
use crate::session::{form_pairs, only};

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: crate::session::PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: SessionAdminFlows,
{
    Router::new()
        .route(
            "/admin/v1/mcp-sessions",
            get(list::<Au, S>).delete(terminate::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

impl From<SessionAdminError> for AdminError {
    fn from(error: SessionAdminError) -> AdminError {
        match error {
            SessionAdminError::Forbidden => AdminError::forbidden(),
            SessionAdminError::SelectorRequired => {
                AdminError::bad_request("`session_id_prefix` or `user_id` is required")
            }
            SessionAdminError::PrefixTooShort => {
                AdminError::bad_request("`session_id_prefix` needs at least 8 characters")
            }
            SessionAdminError::Ambiguous => AdminError::new(
                StatusCode::CONFLICT,
                "ambiguous_selector",
                "the selector names more than one session; nothing was ended",
            ),
            SessionAdminError::Unavailable => AdminError::unavailable(),
        }
    }
}

fn summary_json(session: &SessionSummary, idle_secs: i64) -> Value {
    json!({
        "session_id_prefix": session.sid_prefix,
        "client_name": session.client_name,
        "client_version": session.client_version,
        "user_id": session.user.map(|user| user.to_string()),
        "key_alias": session.key_alias,
        "team_id": session.team.map(|team| team.to_string()),
        "client_ip": session.client_ip.to_string(),
        "idle_seconds": idle_secs,
        "in_flight": session.in_flight,
        "instance_ids": session.instance_ids.iter().map(ToString::to_string).collect::<Vec<_>>(),
    })
}

fn idle_seconds(session: &SessionSummary) -> i64 {
    jiff::Timestamp::now()
        .duration_since(session.last_seen)
        .as_secs()
        .max(0)
}

fn required_org(query: &Option<String>) -> Result<OrgId, AdminError> {
    query_param::<OrgId>(query, "org_id")?
        .ok_or_else(|| AdminError::bad_request("`org_id` is required"))
}

async fn list<Au: AdminAuthority, S: SessionAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let org = required_org(&query)?;
    let pairs = form_pairs(query.as_deref().unwrap_or("").as_bytes());
    let cursor = only(&pairs, "cursor");
    let limit = match only(&pairs, "limit") {
        Some(raw) => parsed::<usize>(raw, "limit")?,
        None => 50,
    };
    let listing = st.service.list(&caller.actor, org, cursor, limit).await?;
    let sessions: Vec<Value> = listing
        .sessions
        .iter()
        .map(|session| summary_json(session, idle_seconds(session)))
        .collect();
    Ok(ok(&json!({
        "items": sessions,
        "next_cursor": listing.next,
        "by_client": listing.by_client,
        "by_user": listing.by_user,
    })))
}

async fn terminate<Au: AdminAuthority, S: SessionAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let org = required_org(&query)?;
    let pairs = form_pairs(query.as_deref().unwrap_or("").as_bytes());
    let selector = SessionSelector {
        session_id_prefix: only(&pairs, "session_id_prefix").map(str::to_owned),
        user: only(&pairs, "user_id")
            .map(|raw| parsed::<UserId>(raw, "user_id"))
            .transpose()?,
    };
    let ended = st.service.terminate(&caller.actor, org, &selector).await?;
    let items: Vec<Value> = ended
        .iter()
        .map(|session| summary_json(session, idle_seconds(session)))
        .collect();
    Ok(ok(&json!({ "terminated": items })))
}
