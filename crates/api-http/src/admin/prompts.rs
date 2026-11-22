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
    AllowedPrompts, CreatePrompt, IdempotencyRequest, Prompt, PromptError, PromptFlows,
    PromptVersion, TestPrompt, TestRequest,
};
use litellm_domain::ids::{OrgId, PromptId};
use litellm_domain::platform::prompt::template::{PromptTemplate, SourceKind};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::error::AdminError;
use super::extract::{
    AdminAuthority, AdminCaller, Group, IdempotencyKey, IfMatch, Page, json_body,
};
use super::{created, no_content, ok, path_id};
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

fn prompt_json(prompt: &Prompt) -> Value {
    json!({
        "id": prompt.id,
        "owner_org_id": prompt.owner_org,
        "name": prompt.name,
        "source_kind": prompt.source_kind.as_str(),
        "description": prompt.description,
        "managed_by": prompt.managed_by_seed.then_some("seed"),
        "created_at": prompt.created_at.to_string(),
        "updated_at": prompt.updated_at.to_string(),
        "version": prompt.version,
    })
}

fn version_json(version: &PromptVersion) -> Value {
    json!({
        "id": version.id,
        "prompt_id": version.prompt,
        "environment": version.environment,
        "version": version.version_no,
        "template": version.template.to_value(),
        "content_hash": version.content_hash,
        "origin": version.origin.as_str(),
        "created_by": version.created_by,
        "created_at": version.created_at.to_string(),
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateBody {
    #[serde(default)]
    owner_org_id: Option<OrgId>,
    name: String,
    #[serde(default)]
    source_kind: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    environment: Option<String>,
    #[serde(default)]
    template: Option<Value>,
    #[serde(default)]
    dotprompt: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VersionBody {
    #[serde(default)]
    environment: Option<String>,
    #[serde(default)]
    version: Option<u32>,
    #[serde(default)]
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
    let reply = json!({
        "prompt": prompt_json(&outcome.prompt),
        "version": version_json(&outcome.version),
    });
    if outcome.replayed {
        Ok(ok(&reply))
    } else {
        Ok(created(&reply))
    }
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
    let rows = st
        .service
        .versions(&caller.actor, id, &AllowedPrompts::Unrestricted)
        .await?;
    Ok(page.reply(rows, |row| row.id.to_string(), version_json))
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TestBody {
    #[serde(default)]
    org_id: Option<OrgId>,
    dotprompt: String,
    #[serde(default)]
    prompt_variables: Option<Value>,
    #[serde(default)]
    conversation_history: Vec<Value>,
}

fn test_json(request: &TestRequest) -> Value {
    json!({
        "model": request.model,
        "messages": request.messages,
        "params": request.params,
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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ConvertBody {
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
    Ok(ok(&json!({"template": template.to_value()})))
}
