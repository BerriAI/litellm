//! Where a Vertex AI call goes, and its Google login, made once every check on the call has passed

use litellm_auth::VertexParams;
use litellm_auth_gcp::vertex::{VertexLogin, VertexLoginService, vertex_credentials};
use litellm_env::Lookup;
use litellm_llms::{
    base_llm::decisions::error::DecisionsRefusal,
    vertex_ai::decisions::transformation::{
        configured_project, project_api_base, served_location, with_user_project,
    },
};
use veil::Redact;

use crate::{Error, prepare::PreparedCall, refuse};

#[derive(Redact)]
pub(crate) struct VertexTarget {
    #[redact(with = "[REDACTED]")]
    credentials: Option<String>,
    project: Option<String>,
    pub location: String,
}

impl VertexTarget {
    pub fn new(
        params: &VertexParams,
        supported_regions: &[String],
        secrets: &dyn Lookup,
    ) -> Result<Self, Error> {
        let secrets = |name: &str| secrets.get(name);
        Ok(Self {
            credentials: vertex_credentials(params, &secrets),
            project: configured_project(params, &secrets),
            location: served_location(params, supported_regions, &secrets)
                .map_err(|_| refused("Invalid vertex_location format"))?,
        })
    }
}

/// The call under its project, with a Google token. A deployment's own key is sent as the token,
/// and the default Google credentials then name the project only when nothing else does
pub(crate) async fn signed_in(
    mut call: PreparedCall,
    login: &VertexLoginService,
) -> Result<PreparedCall, Error> {
    let Some(target) = call.vertex.take() else {
        return Ok(call);
    };
    let VertexLogin { token, project_id } = match call.api_key.take() {
        Some(token) => VertexLogin {
            token,
            project_id: match (target.project, &target.credentials) {
                (Some(project), _) => Some(project),
                (None, Some(_)) => None,
                (None, None) => login.login(None, None).await.ok().map(|login| login.project_id),
            }
            .ok_or_else(|| {
                refused(
                    "Vertex AI Decisions needs a project: set vertex_project, VERTEXAI_PROJECT or GOOGLE_CLOUD_PROJECT, or use credentials that carry a project_id or quota_project_id",
                )
            })?,
        },
        None => login.login(target.credentials, target.project).await?,
    };
    if matches!(project_id.as_str(), "." | "..") {
        return Err(refused("Invalid vertex_project format"));
    }
    call.api_base = project_api_base(&call.api_base, &project_id, &target.location);
    call.headers = with_user_project(call.headers, &project_id);
    call.api_key = Some(token);
    Ok(call)
}

fn refused(reason: &str) -> Error {
    refuse(DecisionsRefusal::Connection {
        reason: reason.to_owned(),
    })
}
