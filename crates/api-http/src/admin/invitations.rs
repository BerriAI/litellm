//! `/admin/v1/invitations` (design §8.11.1, §8.23.23; plan Task 29, E-T27-2, E-T27-3): create,
//! list, update and revoke invitations. The claim link reaches the invited address only; no reply
//! here carries a token or a link.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use http::StatusCode;
use jiff::Timestamp;
use litellm_app::identity::onboarding::{
    AcceptExistingError, InvitationAdminFlows, InvitationRow, InviteRequest, OnboardingError,
};
use litellm_domain::authz::Role;
use litellm_domain::ids::{InvitationId, OrgId, TeamId};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, Page, json_body};
use super::{created, no_content, ok, parsed, path_id, query_param, shape};
use crate::session::{PublicEdge, read_cookies};

/// Whether `POST /admin/v1/invitations` is mounted. An invitation link may only reach the invited
/// address, so creation stays unmounted until a mail channel delivers it (E-T27-3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvitationCreation {
    Mounted,
    Withheld,
}

pub fn router<Au, In>(
    auth: Au,
    service: Arc<In>,
    edge: PublicEdge,
    creation: InvitationCreation,
) -> Router
where
    Au: AdminAuthority,
    In: InvitationAdminFlows,
{
    let collection = match creation {
        InvitationCreation::Mounted => get(list::<Au, In>).post(create::<Au, In>),
        InvitationCreation::Withheld => get(list::<Au, In>),
    };
    Router::new()
        .route("/admin/v1/invitations", collection)
        .route(
            "/admin/v1/invitations/{id}",
            axum::routing::patch(update::<Au, In>).delete(revoke::<Au, In>),
        )
        .route("/admin/v1/invitations/{id}/resend", post(resend::<Au, In>))
        .route(
            "/admin/v1/me/invitations/accept",
            post(accept_existing::<Au, In>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn invitation_json(row: &InvitationRow) -> Value {
    shape(&InvitationView {
        id: row.id.to_string(),
        org_id: row.org.to_string(),
        team_id: row.team.map(|team| team.to_string()),
        email: row.email.clone(),
        role: row.role.name().to_owned(),
        expires_at: row.expires_at.to_string(),
        accepted_at: row.accepted_at.map(|at| at.to_string()),
        revoked_at: row.revoked_at.map(|at| at.to_string()),
        created_by: shape(&row.created_by),
        created_at: row.created_at.to_string(),
    })
}

async fn list<Au: AdminAuthority, In: InvitationAdminFlows>(
    State(st): State<Group<Au, In>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let org: OrgId = query_param(&query, "org_id")?
        .ok_or_else(|| AdminError::bad_request("`org_id` is required"))?;
    let rows = st.service.list(&caller.actor, org).await?;
    Ok(page.reply(rows, |row| row.id.to_string(), invitation_json))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct InviteBody {
    #[schema(value_type = String)]
    org_id: OrgId,
    #[schema(value_type = Option<String>)]
    team_id: Option<TeamId>,
    email: String,
    role: String,
}

async fn create<Au: AdminAuthority, In: InvitationAdminFlows>(
    State(st): State<Group<Au, In>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: InviteBody = json_body(&parts.headers, body).await?;
    let request = InviteRequest {
        org: body.org_id,
        team: body.team_id,
        email: body.email,
        role: parsed(&body.role, "role")?,
    };
    let invitation = st.service.invite(&caller.actor, request).await?;
    Ok(created(&shape(&InvitationCreated {
        id: invitation.invitation.to_string(),
        org_id: invitation.org.to_string(),
        team_id: invitation.team.map(|team| team.to_string()),
        role: invitation.role.name().to_owned(),
        email: invitation.email,
        expires_at: invitation.expires_at.to_string(),
    })))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct UpdateBody {
    #[schema(value_type = String, format = DateTime)]
    expires_at: Timestamp,
    role: String,
}

async fn update<Au: AdminAuthority, In: InvitationAdminFlows>(
    State(st): State<Group<Au, In>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let id: InvitationId = path_id(&id)?;
    let (parts, body) = req.into_parts();
    let body: UpdateBody = json_body(&parts.headers, body).await?;
    let role: Role = parsed(&body.role, "role")?;
    st.service
        .update(&caller.actor, id, body.expires_at, role)
        .await?;
    Ok(no_content())
}

async fn revoke<Au: AdminAuthority, In: InvitationAdminFlows>(
    State(st): State<Group<Au, In>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: InvitationId = path_id(&id)?;
    st.service.revoke(&caller.actor, id).await?;
    Ok(no_content())
}

/// An invitation as listed: no token and no link.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct InvitationView {
    pub id: String,
    pub org_id: String,
    pub team_id: Option<String>,
    pub email: String,
    pub role: String,
    pub expires_at: String,
    pub accepted_at: Option<String>,
    pub revoked_at: Option<String>,
    #[schema(value_type = String)]
    pub created_by: Value,
    pub created_at: String,
}

/// An invitation created by this call.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct InvitationCreated {
    pub id: String,
    pub org_id: String,
    pub team_id: Option<String>,
    pub role: String,
    pub email: String,
    pub expires_at: String,
}

/// `POST /admin/v1/invitations/{id}/resend` (plan P10 Task 15): the link is replaced and sent to
/// the invited address; the answer carries neither the link nor the address.
async fn resend<Au: AdminAuthority, In: InvitationAdminFlows>(
    State(st): State<Group<Au, In>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: InvitationId = path_id(&id)?;
    let row = match st.service.resend(&caller.actor, id).await {
        Err(OnboardingError::DeliveryFailed) => {
            return Err(AdminError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "delivery_failed",
                "the invitation could not be delivered",
            ));
        }
        other => other?,
    };
    Ok(ok(&shape(&InvitationResendReply {
        id: row.id.to_string(),
        expires_at: row.expires_at.to_string(),
    })))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = InvitationAcceptBody)]
pub(crate) struct AcceptBody {
    #[schema(value_type = String)]
    invitation_link: SecretValue,
}

/// `POST /admin/v1/me/invitations/accept` (plan P10 Task 15, OD-5): a signed-in account takes
/// the membership of an invitation addressed to it. Only a console session can; the session
/// cookie is what proves the address.
async fn accept_existing<Au: AdminAuthority, In: InvitationAdminFlows>(
    State(st): State<Group<Au, In>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let session = read_cookies(&parts.headers, &st.edge.cookies)
        .session
        .ok_or_else(AdminError::forbidden)?;
    let body: AcceptBody = json_body(&parts.headers, body).await?;
    match st
        .service
        .accept_existing(&caller.actor, &session, &body.invitation_link)
        .await
    {
        Ok(()) => Ok(no_content()),
        Err(AcceptExistingError::Forbidden) => Err(AdminError::forbidden()),
        Err(AcceptExistingError::InvalidToken) => Err(AdminError::new(
            StatusCode::NOT_FOUND,
            "invalid_token",
            "the invitation link is not valid",
        )),
        Err(AcceptExistingError::AlreadyMember) => Err(AdminError::new(
            StatusCode::CONFLICT,
            "already_member",
            "the account is already a member",
        )),
        Err(AcceptExistingError::Unavailable) => Err(AdminError::unavailable()),
    }
}

/// The invitation after a resend: its new expiry; neither the link nor the address.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct InvitationResendReply {
    pub id: String,
    pub expires_at: String,
}
