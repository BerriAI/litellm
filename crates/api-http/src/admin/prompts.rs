//! `/admin/v1/prompts` (design §8.23.1; plan Task 7): the prompt registry, its versions, the test
//! render and the `.prompt` converter. A create answers `201`, `PUT` appends a version, `PATCH`
//! rewrites one in place, and both carry `If-Match` with the prompt's version. Template text is
//! shown to those who may read the prompt and is never written to a log or an audit entry.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use http::StatusCode;
use litellm_app::prompts::{
    AllowedPrompts, CreatePrompt, CreateSourcedPrompt, IdempotencyRequest, Prompt, PromptError,
    PromptFlows, PromptSyncSource, PromptSyncStatusFlows, PromptVersion, TestPrompt, TestRequest,
};
use litellm_domain::ids::{CredentialId, OrgId, PromptId};
use litellm_domain::platform::prompt::template::{PromptTemplate, SourceKind};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::error::AdminError;
use super::extract::{
    AdminAuthority, AdminCaller, Group, IdempotencyKey, IfMatch, Page, json_body,
};
use super::{created, no_content, ok, path_id, shape};
use crate::session::PublicEdge;

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: PromptFlows,
{
    Router::new()
        .route(
            "/admin/v1/prompts",
            get(list::<Au, S>).post(create::<Au, S>),
        )
        .route("/admin/v1/prompts/test", post(test::<Au, S>))
        .route(
            "/admin/v1/prompts/convert-dotprompt",
            post(convert::<Au, S>),
        )
        .route(
            "/admin/v1/prompts/{id}",
            get(read::<Au, S>)
                .put(put::<Au, S>)
                .patch(patch::<Au, S>)
                .delete(remove::<Au, S>),
        )
        .route("/admin/v1/prompts/{id}/versions", get(versions::<Au, S>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

/// `GET /admin/v1/prompts/sync-status` (design §8.11.7): where the sync of each external-source
/// prompt the caller may read stands.
pub fn sync_router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: PromptSyncStatusFlows,
{
    Router::new()
        .route("/admin/v1/prompts/sync-status", get(sync_status::<Au, S>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

/// One external-source prompt and the result of its last sync. `outcome` is `success`, `failed` or
/// `not_run`; `error_summary` is a word of a fixed vocabulary, never text a source answered with.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PromptSyncSourceView {
    pub prompt_id: String,
    pub owner_org_id: Option<String>,
    pub name: String,
    pub source_kind: String,
    pub outcome: String,
    pub last_run_at: Option<String>,
    pub refs: Option<u32>,
    pub failed_refs: Option<u32>,
    pub error_summary: Option<String>,
    pub last_success_at: Option<String>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PromptSyncStatusReply {
    pub sources: Vec<PromptSyncSourceView>,
}

fn sync_source_view(source: &PromptSyncSource) -> PromptSyncSourceView {
    let state = source.state.as_ref();
    PromptSyncSourceView {
        prompt_id: source.prompt.id.to_string(),
        owner_org_id: source.prompt.owner_org.map(|org| org.to_string()),
        name: source.prompt.name.clone(),
        source_kind: source.prompt.source_kind.as_str().to_owned(),
        outcome: match state {
            None => "not_run",
            Some(state) if state.failed_refs == 0 => "success",
            Some(_) => "failed",
        }
        .to_owned(),
        last_run_at: state.map(|state| state.finished_at.to_string()),
        refs: state.map(|state| state.refs),
        failed_refs: state.map(|state| state.failed_refs),
        error_summary: state.and_then(|state| state.error_summary.clone()),
        last_success_at: state.and_then(|state| state.last_success_at.map(|at| at.to_string())),
    }
}

async fn sync_status<Au: AdminAuthority, S: PromptSyncStatusFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let sources = st.service.status(&caller.actor).await?;
    Ok(ok(&shape(&PromptSyncStatusReply {
        sources: sources.iter().map(sync_source_view).collect(),
    })))
}

impl From<PromptError> for AdminError {
    fn from(error: PromptError) -> AdminError {
        match error {
            PromptError::NotFound => AdminError::not_found(),
            PromptError::Forbidden => AdminError::forbidden(),
            PromptError::InvalidName => AdminError::bad_request("`name` is not valid"),
            PromptError::InvalidEnvironment => {
                AdminError::bad_request("`environment` is not valid")
            }
            PromptError::InvalidTemplate(reason) => AdminError::bad_request(&reason.to_string()),
            PromptError::TemplateRejected { line } => {
                let error = AdminError::new(
                    StatusCode::BAD_REQUEST,
                    "invalid_template",
                    "the template does not compile",
                );
                match line {
                    Some(line) => error.with_details(json!({"line": line})),
                    None => error,
                }
            }
            PromptError::SourceNotAuthored => AdminError::new(
                StatusCode::BAD_REQUEST,
                "source_not_authored",
                "only an inline or dotprompt prompt takes its versions from the API",
            ),
            PromptError::SourceKindNotSupported => AdminError::new(
                StatusCode::BAD_REQUEST,
                "source_kind_not_supported",
                "this kind of source is not available",
            ),
            PromptError::InvalidSource(reason) => AdminError::bad_request(&reason.to_string()),
            PromptError::CredentialUnavailable => AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "credential_unavailable",
                "a credential is not available to this prompt",
            ),
            PromptError::PrivateNetworkNeedsPlatformAdmin => AdminError::new(
                StatusCode::FORBIDDEN,
                "private_network_requires_platform_admin",
                "an address in a private network needs the platform administrator",
            ),
            PromptError::Duplicate => AdminError::new(
                StatusCode::CONFLICT,
                "duplicate",
                "a prompt of this owner already uses the name",
            ),
            PromptError::VersionConflict => AdminError::version_conflict(),
            PromptError::SeedManaged => AdminError::new(
                StatusCode::CONFLICT,
                "seed_managed",
                "the prompt is managed by the seed import",
            ),
            PromptError::IdempotencyMismatch => AdminError::idempotency_mismatch(),
            PromptError::Render(_) | PromptError::InvalidVariables => AdminError::new(
                StatusCode::BAD_REQUEST,
                "prompt_render_error",
                "the prompt could not be rendered with these variables",
            ),
            PromptError::NoModel => AdminError::bad_request("the template names no model"),
            PromptError::NoMessages => {
                AdminError::bad_request("the rendered prompt holds no message")
            }
            PromptError::Unavailable => AdminError::unavailable(),
        }
    }
}

fn prompt_view(prompt: &Prompt) -> PromptView {
    PromptView {
        id: prompt.id.to_string(),
        owner_org_id: prompt.owner_org.map(|org| org.to_string()),
        name: prompt.name.clone(),
        source_kind: prompt.source_kind.as_str().to_owned(),
        description: prompt.description.clone(),
        managed_by: prompt.managed_by_seed.then_some("seed".to_owned()),
        created_at: prompt.created_at.to_string(),
        updated_at: prompt.updated_at.to_string(),
        version: prompt.version,
    }
}

fn prompt_json(prompt: &Prompt) -> Value {
    shape(&prompt_view(prompt))
}

fn version_view(version: &PromptVersion) -> PromptVersionView {
    PromptVersionView {
        id: version.id.to_string(),
        prompt_id: version.prompt.to_string(),
        environment: shape(&version.environment),
        version: version.version_no,
        template: Some(version.template.to_value()),
        content_hash: shape(&version.content_hash),
        origin: version.origin.as_str().to_owned(),
        created_by: shape(&version.created_by),
        created_at: version.created_at.to_string(),
    }
}

fn version_json(version: &PromptVersion) -> Value {
    shape(&version_view(version))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = PromptCreateBody)]
pub(crate) struct CreateBody {
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    owner_org_id: Option<OrgId>,
    name: String,
    #[serde(default)]
    source_kind: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    environment: Option<String>,
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    template: Option<Value>,
    #[serde(default)]
    dotprompt: Option<String>,
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    source_config: Option<Value>,
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    credential_id: Option<CredentialId>,
    #[serde(default)]
    tracked_refs: Vec<String>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct VersionBody {
    #[serde(default)]
    environment: Option<String>,
    #[serde(default)]
    version: Option<u32>,
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    template: Option<Value>,
    #[serde(default)]
    dotprompt: Option<String>,
}

fn template_of(
    template: Option<Value>,
    dotprompt: Option<String>,
) -> Result<PromptTemplate, AdminError> {
    match (template, dotprompt) {
        (Some(value), None) => PromptTemplate::from_value(&value)
            .map_err(|reason| AdminError::bad_request(&reason.to_string())),
        (None, Some(source)) => PromptTemplate::from_dotprompt(&source)
            .map_err(|reason| AdminError::bad_request(&reason.to_string())),
        _ => Err(AdminError::bad_request(
            "send exactly one of `template` and `dotprompt`",
        )),
    }
}

async fn list<Au: AdminAuthority, S: PromptFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let prompts = st
        .service
        .list(&caller.actor, &AllowedPrompts::Unrestricted)
        .await?;
    Ok(page.reply(prompts, |prompt| prompt.id.to_string(), prompt_json))
}

async fn create<Au: AdminAuthority, S: PromptFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    idempotency: IdempotencyKey,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let raw: Value = json_body(&parts.headers, body).await?;
    let digest: [u8; 32] = Sha256::digest(raw.to_string().as_bytes()).into();
    let body: CreateBody = serde_json::from_value(raw)
        .map_err(|_| AdminError::bad_request("the body is not a valid request"))?;
    let source_kind = match body.source_kind.as_deref() {
        None => SourceKind::Inline,
        Some(text) => text
            .parse()
            .map_err(|_| AdminError::bad_request("`source_kind` is not valid"))?,
    };
    if !source_kind.is_authored() {
        return create_sourced(&st, &caller, body, source_kind, idempotency).await;
    }
    if body.source_config.is_some() || body.credential_id.is_some() || !body.tracked_refs.is_empty()
    {
        return Err(AdminError::bad_request(
            "`source_config`, `credential_id` and `tracked_refs` belong to a prompt with an external source",
        ));
    }
    let request = CreatePrompt {
        owner_org: body.owner_org_id,
        name: body.name,
        source_kind,
        description: body.description,
        environment: body.environment,
        template: template_of(body.template, body.dotprompt)?,
    };
    let key = idempotency.0.map(|key| IdempotencyRequest {
        key,
        request_sha256: digest,
    });
    let outcome = st.service.create(&caller.actor, request, key).await?;
    let reply = shape(&PromptCreatedReply {
        prompt: prompt_view(&outcome.prompt),
        version: Some(version_view(&outcome.version)),
    });
    if outcome.replayed {
        Ok(ok(&reply))
    } else {
        Ok(created(&reply))
    }
}

/// A prompt whose versions come from an external source: no template is sent and the first
/// version arrives with the sync or with the first request that names a ref.
async fn create_sourced<Au: AdminAuthority, S: PromptFlows>(
    st: &Group<Au, S>,
    caller: &AdminCaller,
    body: CreateBody,
    source_kind: SourceKind,
    idempotency: IdempotencyKey,
) -> Result<Response, AdminError> {
    if idempotency.0.is_some() {
        return Err(AdminError::bad_request(
            "`Idempotency-Key` is not supported for a prompt with an external source",
        ));
    }
    if body.template.is_some() || body.dotprompt.is_some() || body.environment.is_some() {
        return Err(AdminError::bad_request(
            "a prompt with an external source takes no template and no environment",
        ));
    }
    let config = body
        .source_config
        .ok_or_else(|| AdminError::bad_request("`source_config` is required"))?;
    let prompt = st
        .service
        .create_sourced(
            &caller.actor,
            CreateSourcedPrompt {
                owner_org: body.owner_org_id,
                name: body.name,
                source_kind,
                description: body.description,
                config,
                credential: body.credential_id,
                tracked_refs: body.tracked_refs,
            },
        )
        .await?;
    Ok(created(&shape(&PromptCreatedReply {
        prompt: prompt_view(&prompt),
        version: None,
    })))
}

async fn read<Au: AdminAuthority, S: PromptFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: PromptId = path_id(&id)?;
    let prompt = st
        .service
        .info(&caller.actor, id, &AllowedPrompts::Unrestricted)
        .await?;
    Ok(ok(&prompt_json(&prompt)))
}

async fn versions<Au: AdminAuthority, S: PromptFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    page: Page,
) -> Result<Response, AdminError> {
    let id: PromptId = path_id(&id)?;
    let read = st
        .service
        .versions(&caller.actor, id, &AllowedPrompts::Unrestricted)
        .await?;
    let content_visible = read.content_visible;
    Ok(page.reply(
        read.rows,
        |row| row.id.to_string(),
        |row| {
            let mut shown = version_json(row);
            if !content_visible && let Some(map) = shown.as_object_mut() {
                map.remove("template");
            }
            shown
        },
    ))
}

async fn put<Au: AdminAuthority, S: PromptFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
    req: Request,
) -> Result<Response, AdminError> {
    let id: PromptId = path_id(&id)?;
    let expected = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: VersionBody = json_body(&parts.headers, body).await?;
    if body.version.is_some() {
        return Err(AdminError::bad_request(
            "`version` names a version to patch, a put appends one",
        ));
    }
    let template = template_of(body.template, body.dotprompt)?;
    let version = st
        .service
        .put(
            &caller.actor,
            id,
            expected,
            body.environment.as_deref(),
            template,
        )
        .await?;
    Ok(created(&version_json(&version)))
}

async fn patch<Au: AdminAuthority, S: PromptFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
    req: Request,
) -> Result<Response, AdminError> {
    let id: PromptId = path_id(&id)?;
    let expected = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: VersionBody = json_body(&parts.headers, body).await?;
    let template = template_of(body.template, body.dotprompt)?;
    let patched = st
        .service
        .patch(
            &caller.actor,
            id,
            expected,
            body.environment.as_deref(),
            body.version,
            template,
        )
        .await?;
    Ok(ok(&version_json(&patched.version)))
}

async fn remove<Au: AdminAuthority, S: PromptFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: PromptId = path_id(&id)?;
    st.service.delete(&caller.actor, id).await?;
    Ok(no_content())
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = PromptTestBody)]
pub(crate) struct TestBody {
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    org_id: Option<OrgId>,
    dotprompt: String,
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    prompt_variables: Option<Value>,
    #[serde(default)]
    #[schema(value_type = Vec<Object>)]
    conversation_history: Vec<Value>,
}

fn test_json(request: &TestRequest) -> Value {
    shape(&PromptTestReply {
        model: shape(&request.model),
        messages: shape(&request.messages),
        params: shape(&request.params),
    })
}

async fn test<Au: AdminAuthority, S: PromptFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: TestBody = json_body(&parts.headers, body).await?;
    let request = st.service.test(
        &caller.actor,
        TestPrompt {
            org: body.org_id,
            dotprompt: body.dotprompt,
            variables: body.prompt_variables.unwrap_or_else(|| json!({})),
            conversation: body.conversation_history,
        },
    )?;
    Ok(ok(&test_json(&request)))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ConvertBody {
    dotprompt: String,
}

async fn convert<Au: AdminAuthority, S: PromptFlows>(
    State(st): State<Group<Au, S>>,
    _caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: ConvertBody = json_body(&parts.headers, body).await?;
    let template = st.service.convert_dotprompt(&body.dotprompt)?;
    Ok(ok(&shape(&PromptConvertReply {
        template: template.to_value(),
    })))
}

/// A prompt of the registry; `managed_by` is `seed` for one the seed import owns.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PromptView {
    pub id: String,
    pub owner_org_id: Option<String>,
    pub name: String,
    pub source_kind: String,
    pub description: Option<String>,
    pub managed_by: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    pub version: u64,
}

/// One version of a prompt; `template` is left out for a caller who may not read the content.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PromptVersionView {
    pub id: String,
    pub prompt_id: String,
    #[schema(value_type = String)]
    pub environment: Value,
    pub version: u32,
    #[schema(value_type = Option<Object>)]
    pub template: Option<Value>,
    #[schema(value_type = String)]
    pub content_hash: Value,
    pub origin: String,
    #[schema(value_type = Option<String>)]
    pub created_by: Value,
    pub created_at: String,
}

/// A created prompt with its first version, which is null for a prompt with an external source.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PromptCreatedReply {
    pub prompt: PromptView,
    pub version: Option<PromptVersionView>,
}

/// The chat request that a prompt test renders.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PromptTestReply {
    #[schema(value_type = String)]
    pub model: Value,
    #[schema(value_type = Vec<Object>)]
    pub messages: Value,
    #[schema(value_type = Object)]
    pub params: Value,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PromptConvertReply {
    #[schema(value_type = Object)]
    pub template: Value,
}
