//! `GET /admin/v1/me` and `POST /admin/v1/me/password` (design §8.11.1; plan Task 29, D40): who
//! the caller is, and how a signed-in user changes their own password.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use http::StatusCode;
use litellm_app::admin::me::{KeyError, MeFlows, PlaygroundFlows};
use litellm_app::identity::local::LocalFlows;
use litellm_domain::authz::{Caller, RoleScope};
use litellm_domain::ids::TeamId;
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, json_body};
use super::identity::own_user;
use super::{created, ok, parsed, shape};
use crate::session::{PublicEdge, set_session_cookies};

pub fn router<Au, Lo>(auth: Au, service: Arc<Lo>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    Lo: LocalFlows,
{
    Router::new()
        .route("/admin/v1/me/password", post(change_password::<Au, Lo>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

/// `GET /admin/v1/me`: the caller, its grants, permissions, licensed features and the console page
/// lists that bind it (session only; never in the public `/ui/v1/config`, user ruling 83).
pub fn profile_router<Au, P>(auth: Au, service: Arc<P>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    P: MeFlows,
{
    Router::new()
        .route("/admin/v1/me", get(me::<Au, P>))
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

#[utoipa::path(get, path = "/admin/v1/me", tag = "me", responses((status = 200, body = crate::admin::openapi::MeReply), (status = 401, body = crate::admin::openapi::ErrorEnvelope)))]
async fn me<Au: AdminAuthority, P: MeFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let actor = &caller.actor;
    let profile = st.service.profile(actor).await;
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
        "permissions": profile.permissions,
        "features": profile.features,
        "orgs": profile.orgs,
        "teams": profile.teams,
        "roles": profile.roles.iter()
            .map(|grant| json!({"role": grant.role.name(), "scope": scope_json(grant.scope)}))
            .collect::<Vec<_>>(),
        "navigation": profile.navigation.map(|n| json!({
            "nav_visibility": n.nav_visibility,
            "page_access": n.page_access,
        })),
    })))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct PasswordBody {
    #[schema(value_type = String)]
    current_password: SecretValue,
    #[schema(value_type = String)]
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
    let mut resp = ok(&shape(&PasswordChangeReply {
        expires_at: issued.absolute_expires_at.to_string(),
    }));
    set_session_cookies(&mut resp, &issued, &st.edge.cookies)
        .map_err(|error| AdminError::internal(&error))?;
    Ok(resp)
}

impl From<KeyError> for AdminError {
    fn from(error: KeyError) -> AdminError {
        match error {
            KeyError::Forbidden | KeyError::OwnerUnavailable => AdminError::forbidden(),
            KeyError::NotFound => AdminError::not_found(),
            KeyError::InvalidTransition(_) => AdminError::new(
                StatusCode::CONFLICT,
                "invalid_transition",
                "the key is not in a state that allows this",
            ),
            KeyError::SecretAlreadyIssued { key } => {
                AdminError::secret_already_issued(json!({"key_id": key}))
            }
            KeyError::IdempotencyMismatch => AdminError::idempotency_mismatch(),
            KeyError::VersionConflict => AdminError::version_conflict(),
            KeyError::ClaimExpired => AdminError::new(
                StatusCode::CONFLICT,
                "claim_expired",
                "the claim window has passed",
            ),
            KeyError::Validation(_) => AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "validation_failed",
                "the request is not valid",
            ),
            KeyError::NetworkExceedsCaller => AdminError::new(
                StatusCode::FORBIDDEN,
                "network_exceeds_caller",
                "the key's network controls exceed those of the issuing key",
            ),
            KeyError::LicenseRequired { feature } => AdminError::license_required(feature),
            KeyError::Fenced(_) | KeyError::Persistence(_) => AdminError::internal(&error),
        }
    }
}

/// `POST /admin/v1/me/playground-keys` (design §8.11.3, §8.25.1; plan Task 13b): the calling
/// console user's short-lived key for the playground and the assistant, and
/// `POST /admin/v1/me/cli-keys` (design §8.11.3, §8.27.1): the CLI login key.
pub fn playground_router<Au, P>(auth: Au, service: Arc<P>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    P: PlaygroundFlows,
{
    Router::new()
        .route(
            "/admin/v1/me/playground-keys",
            post(playground_key::<Au, P>),
        )
        .route("/admin/v1/me/cli-keys", post(cli_login_key::<Au, P>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct PlaygroundKeyBody {
    team_id: String,
}

#[utoipa::path(post, path = "/admin/v1/me/playground-keys", tag = "me", request_body = PlaygroundKeyBody, responses((status = 201, description = "A one-hour key with scopes inference and mcp; no-store", body = crate::admin::openapi::PlaygroundKeyReply), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn playground_key<Au: AdminAuthority, P: PlaygroundFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: PlaygroundKeyBody = json_body(&parts.headers, body).await?;
    let team: TeamId = parsed(&body.team_id, "team_id")?;
    let issued = st.service.issue_playground_key(&caller.actor, team).await?;
    Ok(created(&json!({
        "key_id": issued.key,
        "secret": issued.secret.expose(),
        "expires_at": issued.expires_at.to_string(),
    })))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct CliLoginKeyBody {
    team_id: String,
    /// `integration:<agent>:<host>`; issuing again under the same name replaces the earlier key.
    name: String,
    #[serde(default)]
    admin_read: bool,
}

#[utoipa::path(post, path = "/admin/v1/me/cli-keys", tag = "me", request_body = CliLoginKeyBody, responses((status = 201, description = "A key with scope inference (and admin:read when asked for and allowed) that expires after the configured lifetime; no-store", body = crate::admin::openapi::CliLoginKeyReply), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn cli_login_key<Au: AdminAuthority, P: PlaygroundFlows>(
    State(st): State<Group<Au, P>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: CliLoginKeyBody = json_body(&parts.headers, body).await?;
    let team: TeamId = parsed(&body.team_id, "team_id")?;
    let issued = st
        .service
        .issue_cli_login_key(&caller.actor, team, &body.name, body.admin_read)
        .await?;
    Ok(created(&json!({
        "key_id": issued.key,
        "secret": issued.secret.expose(),
        "expires_at": issued.expires_at.to_string(),
        "scopes": issued.scopes.iter().map(|scope| scope.name()).collect::<Vec<_>>(),
        "replaced_key_ids": issued.replaced,
    })))
}

/// The session that replaces the one the password change ended; its cookies ride on the response.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PasswordChangeReply {
    pub expires_at: String,
}
