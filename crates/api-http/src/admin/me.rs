//! `GET /admin/v1/me` and `POST /admin/v1/me/password` (design §8.11.1; plan Task 29, D40): who
//! the caller is, and how a signed-in user changes their own password.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use litellm_app::identity::local::LocalFlows;
use litellm_domain::authz::{Caller, RoleScope};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, json_body};
use super::identity::own_user;
use super::ok;
use crate::session::{PublicEdge, set_session_cookies};

pub fn router<Au, Lo>(auth: Au, service: Arc<Lo>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    Lo: LocalFlows,
{
    Router::new()
        .route("/admin/v1/me", get(me::<Au, Lo>))
        .route("/admin/v1/me/password", post(change_password::<Au, Lo>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn scope_json(scope: RoleScope) -> Value {
    match scope {
        RoleScope::Platform => json!({"type": "platform"}),
        RoleScope::Org(org) => json!({"type": "org", "id": org}),
        RoleScope::Team(team) => json!({"type": "team", "id": team}),
        RoleScope::Project(project) => json!({"type": "project", "id": project}),
    }
}

fn caller_kind(caller: &Caller) -> &'static str {
    match caller {
        Caller::Session { .. } => "session",
        Caller::Key { .. } => "key",
        Caller::MasterKey => "master_key",
        Caller::External { .. } => "external",
    }
}

async fn me<Au: AdminAuthority, Lo: LocalFlows>(
    State(_): State<Group<Au, Lo>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let actor = &caller.actor;
    let grants: Vec<Value> = actor
        .subject
        .grants
        .iter()
        .map(|grant| json!({"role": grant.role.name(), "scope": scope_json(grant.scope)}))
        .collect();
    Ok(ok(&json!({
        "caller": caller_kind(&actor.subject.caller),
        "user_id": own_user(actor),
        "grants": grants,
    })))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PasswordBody {
    current_password: SecretValue,
    new_password: SecretValue,
}

async fn change_password<Au: AdminAuthority, Lo: LocalFlows>(
    State(st): State<Group<Au, Lo>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: PasswordBody = json_body(&parts.headers, body).await?;
    let issued = st
        .service
        .change_password(
            &caller.actor,
            body.current_password,
            body.new_password,
            &caller.ctx,
        )
        .await?;
    let mut resp = ok(&json!({"expires_at": issued.absolute_expires_at.to_string()}));
    set_session_cookies(&mut resp, &issued, &st.edge.cookies)
        .map_err(|error| AdminError::internal(&error))?;
    Ok(resp)
}
