//! `/admin/v1/agents` (design §8.23.7; plan Task 28): the agent registry, its kill switch,
//! `make-public`, discovery and grants. Reads show no secret: header values are masked and a
//! credential is only reported as set. An update sends the mask back to keep a stored value and
//! `credential_id` (absent keeps, `null` clears, an id sets) to change a credential.

use std::collections::BTreeMap;
use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{delete, get, post};
use http::StatusCode;
use litellm_app::admin::failure::{AdminFailure, FieldError};
use litellm_app::agents::{
    AgentError, AgentFlows, CredentialEdit, CredentialEdits, DiscoverRequest, DiscoveryMode, Fired,
    Grantee, IdempotencyRequest, MASK,
};
use litellm_domain::ids::{
    AgentId, CredentialId, GrantId, McpServerId, ModelGroupId, OrgId, ProjectId, TeamId, UserId,
};
use litellm_domain::platform::agent::kill_switch::KillSwitchConfig;
use litellm_domain::platform::agent::price::{AgentPrice, PriceGap, rate};
use litellm_domain::platform::agent::record::{
    Agent, AgentDefinition, AgentMcpTool, AgentSpec, CardVersion, ExecutionMode,
    MODEL_GROUP_BACKEND, ModelGroupRef,
};

use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use super::error::AdminError;
use super::extract::{
    AdminAuthority, AdminCaller, Group, IdempotencyKey, IfMatch, Page, json_body,
};
use super::openapi::{GrantList, GrantView, GranteeView};
use super::{created, no_content, ok, path_id, shape};
use crate::session::{PublicEdge, json_reply};

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: AgentFlows,
{
    Router::new()
        .route("/admin/v1/agents", get(list::<Au, S>).post(create::<Au, S>))
        .route("/admin/v1/agents/discover", post(discover::<Au, S>))
        .route(
            "/admin/v1/agents/{id}",
            get(read::<Au, S>)
                .put(update::<Au, S>)
                .delete(remove::<Au, S>),
        )
        .route(
            "/admin/v1/agents/{id}/kill-switch",
            post(kill_switch::<Au, S>),
        )
        .route(
            "/admin/v1/agents/{id}/make-public",
            post(make_public::<Au, S>),
        )
        .route(
            "/admin/v1/agents/{id}/grants",
            get(grants::<Au, S>).post(grant::<Au, S>),
        )
        .route(
            "/admin/v1/agents/{id}/grants/{grant_id}",
            delete(revoke::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

impl From<AgentError> for AdminError {
    fn from(error: AgentError) -> AdminError {
        match error {
            AgentError::NotFound => AdminError::not_found(),
            AgentError::Forbidden => AdminError::forbidden(),
            AgentError::Invalid(reason) => AdminError::bad_request(&reason.to_string()),
            AgentError::PrivateNetworkNeedsPlatformAdmin => AdminError::new(
                StatusCode::FORBIDDEN,
                "private_network_requires_platform_admin",
                "an address in a private network needs the platform administrator",
            ),
            AgentError::CredentialUnavailable => AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "credential_unavailable",
                "a credential is not available to this agent",
            ),
            AgentError::DanglingReference => AdminError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_reference",
                "a referenced row does not exist",
            ),
            AgentError::Duplicate => AdminError::new(
                StatusCode::CONFLICT,
                "duplicate",
                "an agent of this owner already uses the name",
            ),
            AgentError::VersionConflict => AdminError::version_conflict(),
            AgentError::KekRotating => AdminError::kek_rotating(),
            AgentError::IdempotencyMismatch => AdminError::idempotency_mismatch(),
            AgentError::NotGlobal => AdminError::new(
                StatusCode::CONFLICT,
                "not_global",
                "only a global agent can be made public",
            ),
            AgentError::DiscoverFailed => AdminError::new(
                StatusCode::BAD_GATEWAY,
                "discover_failed",
                "no agent card could be fetched",
            ),
            AgentError::TopKOutOfRange => AdminError::bad_request(&error.to_string()),
            AgentError::SearchNotConfigured
            | AgentError::SearchUnavailable
            | AgentError::Budget(_)
            | AgentError::Unavailable => AdminError::unavailable(),
        }
    }
}

fn masked(values: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    values
        .keys()
        .map(|name| (name.clone(), MASK.to_owned()))
        .collect()
}

fn masked_body(body: &Map<String, Value>) -> Value {
    Value::Object(
        body.keys()
            .map(|name| (name.clone(), Value::String(MASK.to_owned())))
            .collect(),
    )
}

/// The address without query, fragment or userinfo, where tokens tend to live.
fn plain_url(text: &str) -> Option<String> {
    let mut url = url::Url::parse(text).ok()?;
    url.set_query(None);
    url.set_fragment(None);
    url.set_username("").ok()?;
    url.set_password(None).ok()?;
    Some(url.to_string())
}

fn kill_switch_view(config: &KillSwitchConfig) -> AgentKillSwitchView {
    AgentKillSwitchView {
        url: plain_url(&config.url),
        method: config.method.as_str().to_owned(),
        headers: masked(&config.headers),
        query_params: masked(&config.query_params),
        body: config.body.as_ref().map(masked_body),
        auth: config.auth.as_ref().map(shape),
        has_credential: config.credential_id.is_some(),
        disable_on_fire: config.disable_on_fire,
    }
}

pub(crate) fn agent_json(agent: &Agent) -> Value {
    let spec = &agent.spec;
    shape(&AgentView {
        id: agent.id.to_string(),
        owner_org_id: spec.owner_org.map(|org| org.to_string()),
        name: spec.name.clone(),
        card: spec.card.clone(),
        card_version: spec.card_version.as_str().to_owned(),
        backend_kind: spec.backend_kind.clone(),
        backend_url: spec.backend_url.as_deref().and_then(plain_url),
        has_credential: spec.credential_id.is_some(),
        static_headers: masked(&spec.static_headers),
        passthrough_headers: spec.passthrough_headers.clone(),
        kill_switch: spec.kill_switch.as_ref().map(kill_switch_view),
        enabled: spec.enabled,
        execution_mode: spec.execution_mode.as_str().to_owned(),
        price: spec.price.as_ref().map(shape),
        require_trace_id: spec.require_trace_id,
        guardrails: spec.guardrails.clone(),
        limit_policy: spec.limit_policy.clone(),
        bridge_config: spec.bridge_config.clone(),
        definition: spec.definition.as_ref().map(definition_view),
        visibility: agent.visibility.as_str().to_owned(),
        identity_managed: agent.identity_managed,
        created_at: agent.created_at.to_string(),
        updated_at: agent.updated_at.to_string(),
        version: agent.version,
    })
}

fn double_option<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

fn yes() -> bool {
    true
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct AgentBody {
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    owner_org_id: Option<OrgId>,
    name: String,
    #[schema(value_type = Object)]
    card: Value,
    #[serde(default)]
    card_version: Option<String>,
    backend_kind: String,
    #[serde(default)]
    backend_url: Option<String>,
    #[serde(default, deserialize_with = "double_option")]
    #[schema(value_type = Option<String>)]
    credential_id: Option<Option<CredentialId>>,
    #[serde(default)]
    static_headers: BTreeMap<String, String>,
    #[serde(default)]
    passthrough_headers: Vec<String>,
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    kill_switch: Option<Value>,
    #[serde(default = "yes")]
    enabled: bool,
    #[serde(default)]
    execution_mode: Option<String>,
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    price: Option<AgentPrice>,
    #[serde(default)]
    require_trace_id: bool,
    #[serde(default)]
    guardrails: Vec<String>,
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    limit_policy: Option<Value>,
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    bridge_config: Option<Value>,
    #[serde(default)]
    definition: Option<AgentDefinitionBody>,
}

/// The stored definition of a `model_group` agent (§8.23.7.1): the model group by name or id (exactly
/// one), the system prompt and the MCP servers. An owner team or user narrows who reaches it; the
/// owner user must be the caller itself, and neither changes on an update.
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct AgentDefinitionBody {
    #[serde(default)]
    model_group: Option<String>,
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    model_group_id: Option<ModelGroupId>,
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default)]
    mcp_tools: Vec<AgentMcpToolBody>,
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    owner_team_id: Option<TeamId>,
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    owner_user_id: Option<UserId>,
}

/// One MCP server a definition offers, by id; `allowed_tools` absent offers every tool the caller
/// may reach on it.
#[derive(Deserialize, serde::Serialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentMcpToolBody {
    #[schema(value_type = String)]
    pub server_id: McpServerId,
    #[serde(default)]
    pub allowed_tools: Option<Vec<String>>,
    #[serde(default)]
    pub auto_execute: bool,
}

fn definition_of(body: AgentDefinitionBody) -> Result<AgentDefinition, AdminError> {
    let model_group = match (body.model_group, body.model_group_id) {
        (Some(name), None) => ModelGroupRef::Named(name),
        (None, Some(id)) => ModelGroupRef::Pinned(id),
        _ => {
            return Err(AdminError::bad_request(
                "`definition` names its model group by exactly one of `model_group` and `model_group_id`",
            ));
        }
    };
    Ok(AgentDefinition {
        owner_team: body.owner_team_id,
        owner_user: body.owner_user_id,
        model_group,
        system_prompt: body.system_prompt,
        mcp_tools: body
            .mcp_tools
            .into_iter()
            .map(|tool| AgentMcpTool {
                server_id: tool.server_id,
                allowed_tools: tool.allowed_tools,
                auto_execute: tool.auto_execute,
            })
            .collect(),
    })
}

fn edit_of(sent: Option<Option<CredentialId>>) -> CredentialEdit {
    match sent {
        None => CredentialEdit::Keep,
        Some(None) => CredentialEdit::Clear,
        Some(Some(id)) => CredentialEdit::Set(id),
    }
}

fn kill_switch_of(
    value: Option<Value>,
) -> Result<(Option<KillSwitchConfig>, CredentialEdit), AdminError> {
    let Some(Value::Object(mut object)) = value else {
        return match value {
            None | Some(Value::Null) => Ok((None, CredentialEdit::Keep)),
            Some(_) => Err(AdminError::bad_request("`kill_switch` is not valid")),
        };
    };
    let sent: Option<Option<CredentialId>> = object
        .remove("credential_id")
        .map(serde_json::from_value)
        .transpose()
        .map_err(|_| AdminError::bad_request("`kill_switch.credential_id` is not valid"))?;
    let mut config: KillSwitchConfig = serde_json::from_value(Value::Object(object))
        .map_err(|_| AdminError::bad_request("`kill_switch` is not valid"))?;
    config.credential_id = sent.flatten();
    Ok((Some(config), edit_of(sent)))
}

/// The refusal of a body whose price leaves a unit the agent is metered by without a rate (ruling
/// 71): 422 naming `price`. A free agent states `cost_per_query` 0.
fn price_unstated(gap: PriceGap) -> AdminError {
    AdminFailure::Validation {
        fields: vec![FieldError {
            path: "price".to_owned(),
            reason: gap.to_string(),
        }],
    }
    .into()
}

fn spec_of(body: AgentBody) -> Result<(AgentSpec, CredentialEdits), AdminError> {
    if body.backend_kind != MODEL_GROUP_BACKEND {
        rate(body.price.as_ref()).map_err(price_unstated)?;
    }
    let card_version = match body.card_version.as_deref() {
        None => CardVersion::V1_0,
        Some(text) => text
            .parse()
            .map_err(|_| AdminError::bad_request("`card_version` is not valid"))?,
    };
    let execution_mode = match body.execution_mode.as_deref() {
        None => ExecutionMode::Autonomous,
        Some(text) => text
            .parse()
            .map_err(|_| AdminError::bad_request("`execution_mode` is not valid"))?,
    };
    let (kill_switch, kill_edit) = kill_switch_of(body.kill_switch)?;
    let spec = AgentSpec {
        owner_org: body.owner_org_id,
        name: body.name,
        card: body.card,
        card_version,
        backend_kind: body.backend_kind,
        backend_url: body.backend_url,
        credential_id: body.credential_id.flatten(),
        static_headers: body.static_headers,
        passthrough_headers: body.passthrough_headers,
        kill_switch,
        enabled: body.enabled,
        execution_mode,
        price: body.price,
        require_trace_id: body.require_trace_id,
        guardrails: body.guardrails,
        limit_policy: body.limit_policy,
        bridge_config: body.bridge_config,
        definition: body.definition.map(definition_of).transpose()?,
    };
    let edits = CredentialEdits {
        backend: edit_of(body.credential_id),
        kill_switch: kill_edit,
    };
    Ok((spec, edits))
}

async fn list<Au: AdminAuthority, S: AgentFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let agents = st.service.list(&caller.actor).await?;
    Ok(page.reply(agents, |agent| agent.id.to_string(), agent_json))
}

fn key_names(value: &mut Value) {
    if let Value::Object(map) = value {
        let names: Vec<Value> = map.keys().cloned().map(Value::String).collect();
        *value = Value::Array(names);
    }
}

/// The digest an idempotency record keeps of a create: the request with the values of its secret
/// fields (header values, query values and the body of the kill switch) reduced to their names.
fn request_digest(request: &Value) -> [u8; 32] {
    let mut canonical = request.clone();
    if let Some(map) = canonical.as_object_mut() {
        if let Some(headers) = map.get_mut("static_headers") {
            key_names(headers);
        }
        if let Some(Value::Object(kill)) = map.get_mut("kill_switch") {
            for field in ["headers", "query_params", "body"] {
                if let Some(value) = kill.get_mut(field) {
                    key_names(value);
                }
            }
        }
    }
    Sha256::digest(canonical.to_string().as_bytes()).into()
}

async fn create<Au: AdminAuthority, S: AgentFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    idempotency: IdempotencyKey,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let raw: Value = json_body(&parts.headers, body).await?;
    let digest = request_digest(&raw);
    let body: AgentBody = serde_json::from_value(raw)
        .map_err(|_| AdminError::bad_request("the body is not a valid request"))?;
    let (spec, _) = spec_of(body)?;
    let request = idempotency.0.map(|key| IdempotencyRequest {
        key,
        request_sha256: digest,
    });
    let outcome = st
        .service
        .create_idempotent(&caller.actor, spec, request)
        .await?;
    if outcome.replayed {
        Ok(ok(&agent_json(&outcome.agent)))
    } else {
        Ok(created(&agent_json(&outcome.agent)))
    }
}

async fn read<Au: AdminAuthority, S: AgentFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: AgentId = path_id(&id)?;
    let agent = st.service.get(&caller.actor, id).await?;
    Ok(ok(&agent_json(&agent)))
}

async fn update<Au: AdminAuthority, S: AgentFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
    req: Request,
) -> Result<Response, AdminError> {
    let id: AgentId = path_id(&id)?;
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: AgentBody = json_body(&parts.headers, body).await?;
    if body.owner_org_id.is_some() {
        return Err(AdminError::bad_request(
            "the owner of an agent cannot change",
        ));
    }
    let (spec, edits) = spec_of(body)?;
    st.service
        .update(&caller.actor, id, version, spec, edits)
        .await?;
    let agent = st.service.get(&caller.actor, id).await?;
    Ok(ok(&agent_json(&agent)))
}

async fn remove<Au: AdminAuthority, S: AgentFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: AgentId = path_id(&id)?;
    st.service.delete(&caller.actor, id).await?;
    Ok(no_content())
}

async fn make_public<Au: AdminAuthority, S: AgentFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
) -> Result<Response, AdminError> {
    let id: AgentId = path_id(&id)?;
    let version = if_match.require()?;
    st.service.make_public(&caller.actor, id, version).await?;
    let agent = st.service.get(&caller.actor, id).await?;
    Ok(ok(&agent_json(&agent)))
}

fn fired_json(agent: AgentId, fired: &Fired) -> Value {
    shape(&AgentKillSwitchFired {
        agent_id: agent.to_string(),
        url: fired.url.clone(),
        method: fired.method.to_owned(),
        status_code: fired.status,
        response_body: fired.response_body.clone(),
        error: fired.error.map(str::to_owned),
    })
}

async fn kill_switch<Au: AdminAuthority, S: AgentFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: AgentId = path_id(&id)?;
    let Some(fired) = st.service.fire_kill_switch(&caller.actor, id).await? else {
        return Err(AdminError::new(
            StatusCode::BAD_REQUEST,
            "kill_switch_not_configured",
            "the agent has no kill switch",
        ));
    };
    let status = StatusCode::from_u16(fired.outcome.status()).unwrap_or(StatusCode::BAD_GATEWAY);
    Ok(json_reply(status, &fired_json(id, &fired)))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct DiscoverBody {
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    org_id: Option<OrgId>,
    url: String,
    #[serde(default)]
    discovery_mode: Option<String>,
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    params: Option<Map<String, Value>>,
    #[serde(default)]
    allow_private_network: bool,
}

fn mode_of(body: &DiscoverBody) -> Result<DiscoveryMode, AdminError> {
    match body.discovery_mode.as_deref() {
        None | Some("well_known_fallback") => Ok(DiscoveryMode::WellKnownFallback),
        Some("langgraph_platform") => {
            let assistant_id = body
                .params
                .as_ref()
                .and_then(|params| params.get("assistant_id"))
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
                .ok_or_else(|| {
                    AdminError::bad_request("`params.assistant_id` is required for this mode")
                })?;
            Ok(DiscoveryMode::LanggraphPlatform {
                assistant_id: assistant_id.to_owned(),
            })
        }
        Some(_) => Err(AdminError::bad_request("`discovery_mode` is not valid")),
    }
}

async fn discover<Au: AdminAuthority, S: AgentFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: DiscoverBody = json_body(&parts.headers, body).await?;
    let mode = mode_of(&body)?;
    let url = body.url.clone();
    let card = st
        .service
        .discover(
            &caller.actor,
            DiscoverRequest {
                org: body.org_id,
                url: body.url,
                mode,
                allow_private_network: body.allow_private_network,
            },
        )
        .await?;
    Ok(ok(&shape(&AgentDiscoverReply {
        url,
        agent_card: card,
    })))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GrantBody {
    kind: String,
    id: String,
}

fn grantee_of(body: &GrantBody) -> Result<Grantee, AdminError> {
    let bad = || AdminError::bad_request("`id` is not valid");
    match body.kind.as_str() {
        "org" => body
            .id
            .parse::<OrgId>()
            .map(Grantee::Org)
            .map_err(|_| bad()),
        "team" => body
            .id
            .parse::<TeamId>()
            .map(Grantee::Team)
            .map_err(|_| bad()),
        "project" => body
            .id
            .parse::<ProjectId>()
            .map(Grantee::Project)
            .map_err(|_| bad()),
        _ => Err(AdminError::bad_request("`kind` is not valid")),
    }
}

fn grantee_view(grantee: Grantee) -> GranteeView {
    let (kind, id) = match grantee {
        Grantee::Org(id) => ("org", id.to_string()),
        Grantee::Team(id) => ("team", id.to_string()),
        Grantee::Project(id) => ("project", id.to_string()),
    };
    GranteeView {
        kind: kind.to_owned(),
        id,
    }
}

async fn grants<Au: AdminAuthority, S: AgentFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: AgentId = path_id(&id)?;
    let grants = st.service.grants(&caller.actor, id).await?;
    let items: Vec<GrantView> = grants
        .iter()
        .map(|grant| GrantView {
            id: grant.id.to_string(),
            grantee: grantee_view(grant.grantee),
        })
        .collect();
    Ok(ok(&shape(&GrantList { items })))
}

async fn grant<Au: AdminAuthority, S: AgentFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let id: AgentId = path_id(&id)?;
    let (parts, body) = req.into_parts();
    let body: GrantBody = json_body(&parts.headers, body).await?;
    let grantee = grantee_of(&body)?;
    let grant = st.service.grant(&caller.actor, id, grantee).await?;
    Ok(created(&shape(&GrantView {
        id: grant.to_string(),
        grantee: grantee_view(grantee),
    })))
}

async fn revoke<Au: AdminAuthority, S: AgentFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path((id, grant_id)): Path<(String, String)>,
) -> Result<Response, AdminError> {
    let id: AgentId = path_id(&id)?;
    let grant_id: GrantId = path_id(&grant_id)?;
    st.service.revoke_grant(&caller.actor, id, grant_id).await?;
    Ok(no_content())
}

/// A kill switch as shown: header, query and body values are masked and a credential is only
/// reported as set.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct AgentKillSwitchView {
    pub url: Option<String>,
    pub method: String,
    pub headers: BTreeMap<String, String>,
    pub query_params: BTreeMap<String, String>,
    #[schema(value_type = Option<Object>)]
    pub body: Option<Value>,
    #[schema(value_type = Option<Object>)]
    pub auth: Option<Value>,
    pub has_credential: bool,
    pub disable_on_fire: bool,
}

/// An agent of the registry; `static_headers` values are masked.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct AgentView {
    pub id: String,
    pub owner_org_id: Option<String>,
    pub name: String,
    #[schema(value_type = Object)]
    pub card: Value,
    pub card_version: String,
    pub backend_kind: String,
    pub backend_url: Option<String>,
    pub has_credential: bool,
    pub static_headers: BTreeMap<String, String>,
    pub passthrough_headers: Vec<String>,
    pub kill_switch: Option<AgentKillSwitchView>,
    pub enabled: bool,
    pub execution_mode: String,
    #[schema(value_type = Option<Object>)]
    pub price: Option<Value>,
    pub require_trace_id: bool,
    pub guardrails: Vec<String>,
    #[schema(value_type = Option<Object>)]
    pub limit_policy: Option<Value>,
    #[schema(value_type = Option<Object>)]
    pub bridge_config: Option<Value>,
    pub definition: Option<AgentDefinitionView>,
    pub visibility: String,
    pub identity_managed: bool,
    pub created_at: String,
    pub updated_at: String,
    pub version: u64,
}

/// A stored definition as shown (§8.23.7.1): the model group by the id it is pinned to.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct AgentDefinitionView {
    pub model_group_id: Option<String>,
    pub system_prompt: Option<String>,
    pub mcp_tools: Vec<AgentMcpToolBody>,
    pub owner_team_id: Option<String>,
    pub owner_user_id: Option<String>,
}

fn definition_view(definition: &AgentDefinition) -> AgentDefinitionView {
    AgentDefinitionView {
        model_group_id: match &definition.model_group {
            ModelGroupRef::Pinned(id) => Some(id.to_string()),
            ModelGroupRef::Named(_) => None,
        },
        system_prompt: definition.system_prompt.clone(),
        mcp_tools: definition
            .mcp_tools
            .iter()
            .map(|tool| AgentMcpToolBody {
                server_id: tool.server_id,
                allowed_tools: tool.allowed_tools.clone(),
                auto_execute: tool.auto_execute,
            })
            .collect(),
        owner_team_id: definition.owner_team.map(|team| team.to_string()),
        owner_user_id: definition.owner_user.map(|user| user.to_string()),
    }
}

/// What firing an agent's kill switch got back; the status of this response is the vendor's.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct AgentKillSwitchFired {
    pub agent_id: String,
    pub url: String,
    pub method: String,
    pub status_code: Option<u16>,
    pub response_body: Option<String>,
    pub error: Option<String>,
}

/// The agent card that discovery fetched.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct AgentDiscoverReply {
    pub url: String,
    #[schema(value_type = Object)]
    pub agent_card: Value,
}
