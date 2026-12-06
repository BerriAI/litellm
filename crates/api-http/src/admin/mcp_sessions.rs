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
use serde::Serialize;
use std::collections::BTreeMap;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group};
use super::{ok, parsed, query_param, shape};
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
            SessionAdminError::LimitOutOfRange => AdminError::bad_request(&error.to_string()),
            SessionAdminError::Unavailable => AdminError::unavailable(),
            SessionAdminError::OrgRequired => AdminError::bad_request(&error.to_string()),
        }
    }
}

/// A live downstream session: only the prefix of its id, who holds it and how idle it is.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpSessionView {
    pub session_id_prefix: String,
    pub client_name: Option<String>,
    pub client_version: Option<String>,
    pub user_id: Option<String>,
    pub key_alias: Option<String>,
    pub team_id: Option<String>,
    pub client_ip: String,
    pub idle_seconds: i64,
    pub in_flight: u32,
    pub instance_ids: Vec<String>,
}

/// A page of the live sessions of an organization with the count of sessions per client name and
/// per user.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpSessionPage {
    pub items: Vec<McpSessionView>,
    pub next_cursor: Option<String>,
    pub by_client: BTreeMap<String, usize>,
    pub by_user: BTreeMap<String, usize>,
}

/// The sessions a termination ended.
#[derive(Serialize, utoipa::ToSchema)]
pub struct McpSessionsTerminated {
    pub terminated: Vec<McpSessionView>,
}

fn summary_view(session: &SessionSummary, idle_secs: i64) -> McpSessionView {
    McpSessionView {
        session_id_prefix: session.sid_prefix.clone(),
        client_name: session.client_name.clone(),
        client_version: session.client_version.clone(),
        user_id: session.user.map(|user| user.to_string()),
        key_alias: session.key_alias.clone(),
        team_id: session.team.map(|team| team.to_string()),
        client_ip: session.client_ip.to_string(),
        idle_seconds: idle_secs,
        in_flight: session.in_flight,
        instance_ids: session
            .instance_ids
            .iter()
            .map(ToString::to_string)
            .collect(),
    }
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

/// `GET /admin/v1/mcp-sessions[?org_id=]`: one page of one organization's sessions. `org_id` may
/// be left out only when the caller's visible scope holds exactly one organization; a platform
/// reader or an admin of several organizations must name one (400), because sessions are stored
/// per organization and no cursor spans organizations (ruling 139).
async fn list<Au: AdminAuthority, S: SessionAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let org: Option<OrgId> = query_param(&query, "org_id")?;
    let pairs = form_pairs(query.as_deref().unwrap_or("").as_bytes());
    let cursor = only(&pairs, "cursor");
    let limit = match only(&pairs, "limit") {
        Some(raw) => parsed::<usize>(raw, "limit")?,
        None => 50,
    };
    let listing = st.service.list(&caller.actor, org, cursor, limit).await?;
    Ok(ok(&shape(&McpSessionPage {
        items: listing
            .sessions
            .iter()
            .map(|session| summary_view(session, idle_seconds(session)))
            .collect(),
        next_cursor: listing.next,
        by_client: listing.by_client,
        by_user: listing.by_user,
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
    Ok(ok(&shape(&McpSessionsTerminated {
        terminated: ended
            .iter()
            .map(|session| summary_view(session, idle_seconds(session)))
            .collect(),
    })))
}
