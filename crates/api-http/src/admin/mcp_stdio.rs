//! `/admin/v1/mcp-stdio-specs` and `/admin/v1/sandbox-instances` (design §8.10.15, §8.11.5; plan
//! P7 Task 36): immutable versions of the specs a stdio server runs, and the runner instances
//! behind them. Both are for platform administrators, which the use cases decide.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use http::StatusCode;
use litellm_app::mcp::sandbox_instances::InstanceViewRow;
use litellm_app::mcp::sandbox_instances::{SandboxInstanceError, SandboxInstanceFlows};
use litellm_app::mcp::stdio_specs::StoredStdioSpec;
use litellm_app::mcp::stdio_specs::{StdioSpecError, StdioSpecFlows};
use litellm_domain::ids::{InstanceId, McpStdioSpecId, OrgId};
use litellm_domain::sandbox::wire::WireSpec;
use serde_json::{Map, Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, Page, json_body};
use super::{created, no_content, ok, path_id, query_param, shape};

pub fn specs_router<Au, S>(auth: Au, service: Arc<S>, edge: crate::session::PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: StdioSpecFlows,
{
    Router::new()
        .route(
            "/admin/v1/mcp-stdio-specs",
            get(list_specs::<Au, S>).post(create_spec::<Au, S>),
        )
        .route("/admin/v1/mcp-stdio-specs/{id}", get(read_spec::<Au, S>))
        .route(
            "/admin/v1/mcp-stdio-specs/{id}/deprecate",
            post(deprecate_spec::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

pub fn instances_router<Au, S>(
    auth: Au,
    service: Arc<S>,
    edge: crate::session::PublicEdge,
) -> Router
where
    Au: AdminAuthority,
    S: SandboxInstanceFlows,
{
    Router::new()
        .route("/admin/v1/sandbox-instances", get(list_instances::<Au, S>))
        .route(
            "/admin/v1/sandbox-instances/{id}",
            axum::routing::delete(recycle_instance::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

impl From<StdioSpecError> for AdminError {
    fn from(error: StdioSpecError) -> AdminError {
        match error {
            StdioSpecError::Forbidden => AdminError::forbidden(),
            StdioSpecError::NotFound => AdminError::not_found(),
            StdioSpecError::Malformed(reason) => AdminError::new(
                StatusCode::BAD_REQUEST,
                "invalid_spec",
                "the spec is malformed",
            )
            .with_details(json!({"reason": reason.to_string()})),
            StdioSpecError::Invalid(reason) => AdminError::new(
                StatusCode::BAD_REQUEST,
                "invalid_spec",
                "the spec is not valid",
            )
            .with_details(json!({"reason": reason.to_string()})),
            StdioSpecError::Conflict => AdminError::new(
                StatusCode::CONFLICT,
                "spec_version_conflict",
                "another version of this spec was created at the same time",
            ),
            StdioSpecError::Unavailable => AdminError::unavailable(),
        }
    }
}

impl From<SandboxInstanceError> for AdminError {
    fn from(error: SandboxInstanceError) -> AdminError {
        match error {
            SandboxInstanceError::Forbidden => AdminError::forbidden(),
            SandboxInstanceError::NotFound => AdminError::not_found(),
            SandboxInstanceError::RunnerUnavailable => AdminError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "stdio_runner_unavailable",
                "the sandbox runner is unavailable",
            ),
            SandboxInstanceError::RunnerBusy { retry_after } => AdminError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "stdio_runner_busy",
                "the sandbox runner is at its quota",
            )
            .with_retry_after(retry_after.as_secs().max(1)),
            SandboxInstanceError::Rejected => AdminError::new(
                StatusCode::CONFLICT,
                "runner_rejected",
                "the sandbox runner refused the request",
            ),
            SandboxInstanceError::Unavailable => AdminError::unavailable(),
        }
    }
}

fn spec_json(stored: &StoredStdioSpec) -> Result<Value, AdminError> {
    let spec = serde_json::to_value(&stored.spec).map_err(|e| AdminError::internal(&e))?;
    Ok(shape(&StdioSpecView {
        id: stored.id.to_string(),
        name: stored.spec.name.clone(),
        version: stored.version,
        spec,
        created_by: stored.created_by.to_string(),
        created_at: stored.created_at.to_string(),
        deprecated_at: stored.deprecated_at.map(|at| at.to_string()),
    }))
}

fn instance_json(row: &InstanceViewRow) -> Value {
    let isolation = row.isolation_key.split(':').next().unwrap_or_default();
    shape(&SandboxInstanceView {
        id: row.instance_id.to_string(),
        server_id: row.server.to_string(),
        org_id: row.org.map(|org| org.to_string()),
        user_id: row.user.map(|user| user.to_string()),
        spec_version: row.spec_version,
        isolation: isolation.to_owned(),
        state: row.state.name().to_owned(),
        backend: row.backend.clone(),
        created_at: row.created_at.to_string(),
        last_used_at: row.last_used_at.to_string(),
        expires_at: row.expires_at.to_string(),
    })
}

fn spec_of_body(mut body: Map<String, Value>) -> Result<WireSpec, AdminError> {
    if body.contains_key("version") {
        return Err(AdminError::bad_request("`version` is assigned, not sent"));
    }
    body.insert("version".to_owned(), json!(1));
    serde_json::from_value(Value::Object(body))
        .map_err(|_| AdminError::bad_request("the body is not a valid spec"))
}

async fn create_spec<Au: AdminAuthority, S: StdioSpecFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    request: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = request.into_parts();
    let body: Map<String, Value> = json_body(&parts.headers, body).await?;
    let stored = st
        .service
        .create(&caller.actor, spec_of_body(body)?)
        .await?;
    Ok(created(&spec_json(&stored)?))
}

async fn list_specs<Au: AdminAuthority, S: StdioSpecFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let specs = st.service.list(&caller.actor).await?;
    let rendered = specs
        .iter()
        .map(|stored| spec_json(stored).map(|body| (stored.id.to_string(), body)))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(page.reply(rendered, |(id, _)| id.clone(), |(_, body)| body.clone()))
}

async fn read_spec<Au: AdminAuthority, S: StdioSpecFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: McpStdioSpecId = path_id(&id)?;
    Ok(ok(&spec_json(&st.service.get(&caller.actor, id).await?)?))
}

async fn deprecate_spec<Au: AdminAuthority, S: StdioSpecFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: McpStdioSpecId = path_id(&id)?;
    let stored = st.service.deprecate(&caller.actor, id).await?;
    Ok(ok(&spec_json(&stored)?))
}

async fn list_instances<Au: AdminAuthority, S: SandboxInstanceFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let org: Option<OrgId> = query_param(&query, "org_id")?;
    let rows = st.service.list(&caller.actor, org).await?;
    Ok(page.reply(rows, |row| row.instance_id.to_string(), instance_json))
}

async fn recycle_instance<Au: AdminAuthority, S: SandboxInstanceFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: InstanceId = path_id(&id)?;
    st.service.recycle(&caller.actor, id).await?;
    Ok(no_content())
}

/// What a stdio server runs: `kind` is `image` (with `reference`) or `package` (with `ecosystem`,
/// `package`, `exact_version` and `integrity`).
#[derive(serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StdioRuntimeBody {
    Image {
        reference: String,
    },
    Package {
        ecosystem: String,
        package: String,
        exact_version: String,
        integrity: String,
    },
}

/// One environment entry of a stdio server: `kind` is `literal` (`value`), `credential_ref`
/// (`credential`), `variable` (`variable`) or `request_header` (`header`).
#[derive(serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StdioEnvBody {
    Literal { name: String, value: String },
    CredentialRef { name: String, credential: String },
    Variable { name: String, variable: String },
    RequestHeader { name: String, header: String },
}

#[derive(serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
pub struct StdioResourcesBody {
    pub cpu_millis: u32,
    pub memory_mib: u32,
    pub pids: u32,
    pub tmp_disk_mib: u32,
    pub max_lifetime_secs: u64,
    pub idle_ttl_secs: u64,
}

#[derive(serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
pub struct StdioEgressBody {
    pub host: String,
    pub port: u16,
}

/// The body of `POST /admin/v1/mcp-stdio-specs`: a spec without `version`, which is assigned.
/// `isolation` is `per_user`, `per_session` or `shared`; `variables` maps a variable name to its
/// scope.
#[derive(serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
pub struct StdioSpecBody {
    pub name: String,
    pub runtime: StdioRuntimeBody,
    pub command: String,
    pub args: Vec<String>,
    pub env: Vec<StdioEnvBody>,
    pub variables: std::collections::BTreeMap<String, String>,
    pub isolation: String,
    pub resources: StdioResourcesBody,
    pub egress: Vec<StdioEgressBody>,
}

/// A stored spec's content: the body of its creation plus the assigned `version`.
#[derive(serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
pub struct StdioSpecContent {
    pub name: String,
    pub version: u32,
    pub runtime: StdioRuntimeBody,
    pub command: String,
    pub args: Vec<String>,
    pub env: Vec<StdioEnvBody>,
    pub variables: std::collections::BTreeMap<String, String>,
    pub isolation: String,
    pub resources: StdioResourcesBody,
    pub egress: Vec<StdioEgressBody>,
}

/// One immutable version of a stdio server spec.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct StdioSpecView {
    pub id: String,
    pub name: String,
    pub version: u32,
    #[schema(value_type = StdioSpecContent)]
    pub spec: Value,
    pub created_by: String,
    pub created_at: String,
    pub deprecated_at: Option<String>,
}

/// A runner instance behind a spec; `isolation` is the scope of its key and `state` its life
/// cycle state.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct SandboxInstanceView {
    pub id: String,
    pub server_id: String,
    pub org_id: Option<String>,
    pub user_id: Option<String>,
    pub spec_version: u32,
    pub isolation: String,
    pub state: String,
    pub backend: String,
    pub created_at: String,
    pub last_used_at: String,
    pub expires_at: String,
}
