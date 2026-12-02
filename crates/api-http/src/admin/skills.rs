//! `/admin/v1/skills` (design §8.23.4, §8.23.26): the administrator's view of hosted skills:
//! list, read, delete and the public index switch. Uploads and downloads stay on the data plane
//! (`/v1/skills`). A reply carries no skill text and no archive content.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{get, put};
use litellm_app::platform::skills::{Skill, SkillAdminError, SkillAdminFlows};
use litellm_domain::ids::SkillId;
use serde::Deserialize;
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, Page, json_body};
use super::{no_content, ok, path_id, shape};
use crate::session::PublicEdge;

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: SkillAdminFlows,
{
    Router::new()
        .route("/admin/v1/skills", get(list::<Au, S>))
        .route(
            "/admin/v1/skills/{id}",
            get(read::<Au, S>).delete(remove::<Au, S>),
        )
        .route("/admin/v1/skills/{id}/visibility", put(visibility::<Au, S>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

impl From<SkillAdminError> for AdminError {
    fn from(error: SkillAdminError) -> AdminError {
        match error {
            SkillAdminError::NotFound => AdminError::not_found(),
            SkillAdminError::Forbidden => AdminError::forbidden(),
            SkillAdminError::Unavailable => AdminError::unavailable(),
        }
    }
}

/// A hosted skill as listed and shown.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct SkillAdminView {
    pub id: String,
    pub owner_org_id: Option<String>,
    pub name: String,
    pub team_id: Option<String>,
    pub owner_principal: Option<String>,
    pub display_title: Option<String>,
    pub description: Option<String>,
    pub visibility: String,
    pub archive_size: Option<u64>,
    pub archive_sha256: Option<String>,
    pub created_at: String,
    pub version: u64,
}

fn skill_json(skill: &Skill) -> Value {
    shape(&SkillAdminView {
        id: skill.id.to_string(),
        owner_org_id: skill.owner_org.map(|org| org.to_string()),
        name: skill.name.clone(),
        team_id: skill.team.map(|team| team.to_string()),
        owner_principal: skill.owner_principal.clone(),
        display_title: skill.display_title.clone(),
        description: skill.description.clone(),
        visibility: if skill.public { "public" } else { "private" }.to_owned(),
        archive_size: skill.archive.as_ref().map(|archive| archive.size),
        archive_sha256: skill.archive.as_ref().map(|archive| archive.sha256.clone()),
        created_at: skill.created_at.to_string(),
        version: skill.version,
    })
}

/// The body of a visibility change: `public` or `private`.
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct SkillVisibilityBody {
    visibility: String,
}

async fn list<Au: AdminAuthority, S: SkillAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let skills = st.service.list(&caller.actor).await?;
    Ok(page.reply(skills, |skill| skill.id.to_string(), skill_json))
}

async fn read<Au: AdminAuthority, S: SkillAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: SkillId = path_id(&id)?;
    let skill = st.service.get(&caller.actor, id).await?;
    Ok(ok(&skill_json(&skill)))
}

async fn remove<Au: AdminAuthority, S: SkillAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: SkillId = path_id(&id)?;
    st.service.delete(&caller.actor, id).await?;
    Ok(no_content())
}

async fn visibility<Au: AdminAuthority, S: SkillAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let id: SkillId = path_id(&id)?;
    let (parts, body) = req.into_parts();
    let body: SkillVisibilityBody = json_body(&parts.headers, body).await?;
    let public = match body.visibility.as_str() {
        "public" => true,
        "private" => false,
        _ => {
            return Err(AdminError::bad_request(
                "`visibility` must be public or private",
            ));
        }
    };
    let skill = st.service.set_public(&caller.actor, id, public).await?;
    Ok(ok(&skill_json(&skill)))
}
