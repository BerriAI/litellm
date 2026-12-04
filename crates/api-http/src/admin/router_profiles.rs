//! `/admin/v1/router-profiles` (design §8.24.1, §8.11.4): the configuration of the smart routers.
//! A gateway-wide profile is the platform's, an organization's profile is its administrator's.

use std::collections::BTreeMap;
use std::str::FromStr;
use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use http::HeaderValue;
use http::header::ETAG;
use litellm_app::router::smart::admin::{
    ClassifierPromptQuery, Created, ProfilePatch, ProfileRow, ProfileSpec, RouterProfileFlows,
    RoutingTestFlows, RoutingTestQuery, classifier_prompt, issues_json, profile_json,
};
use litellm_domain::ids::{OrgId, TeamId};
use litellm_domain::smart_routing::profile::{ClassificationRubric, ComplexityTier, RouterKind};
use litellm_domain::smart_routing::tiers::TierDefinitions;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{
    AdminAuthority, AdminCaller, Group, IdempotencyKey, IfMatch, Page, json_body,
};
use super::{created, ok, parsed, path_id, query_param};
use crate::session::PublicEdge;

/// The routes behind a management session or key.
pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: RouterProfileFlows,
{
    Router::new()
        .route(
            "/admin/v1/router-profiles",
            get(list::<Au, S>).post(create::<Au, S>),
        )
        .route(
            "/admin/v1/router-profiles/validate",
            post(validate::<Au, S>),
        )
        .route(
            "/admin/v1/router-profiles/classifier-prompt",
            get(classifier_prompt_default::<Au, S>).post(classifier_prompt_edited::<Au, S>),
        )
        .route(
            "/admin/v1/router-profiles/{id}",
            get(read::<Au, S>)
                .patch(update::<Au, S>)
                .delete(remove::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

/// A profile as shown.
#[derive(Serialize, utoipa::ToSchema)]
pub struct RouterProfileView {
    pub id: String,
    pub org_id: Option<String>,
    pub name: String,
    /// `semantic`, `complexity`, `adaptive` or `quality`.
    pub kind: String,
    #[schema(value_type = Object)]
    pub config: Value,
    pub default_target: Option<String>,
    pub tags: Vec<String>,
    pub version: u64,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct RouterProfilePage {
    pub items: Vec<RouterProfileView>,
    pub next_cursor: Option<String>,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct RouterProfileIssueView {
    /// Where in the profile the rule was broken.
    pub path: String,
    /// The rule that was broken.
    pub code: String,
}

#[derive(Serialize, utoipa::ToSchema)]
pub struct RouterProfileValidationReply {
    pub valid: bool,
    pub issues: Vec<RouterProfileIssueView>,
}

fn with_etag(mut resp: Response, version: u64) -> Response {
    if let Ok(etag) = HeaderValue::from_str(&format!("\"{version}\"")) {
        resp.headers_mut().insert(ETAG, etag);
    }
    resp
}

/// A field present in a PATCH body, whether null or not.
fn present<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

fn owner(org_id: Option<&str>) -> Result<Option<OrgId>, AdminError> {
    org_id.map(|raw| parsed::<OrgId>(raw, "org_id")).transpose()
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct RouterProfileCreateBody {
    /// The owning organization; absent for a gateway-wide profile.
    org_id: Option<String>,
    name: String,
    /// `semantic`, `complexity`, `adaptive` or `quality`; it never changes.
    kind: String,
    /// The document of the kind; a member the kind does not define is refused.
    #[schema(value_type = Object)]
    config: Value,
    default_target: Option<String>,
    tags: Option<Vec<String>>,
}

impl RouterProfileCreateBody {
    fn spec(self) -> Result<ProfileSpec, AdminError> {
        Ok(ProfileSpec {
            org: owner(self.org_id.as_deref())?,
            name: self.name,
            kind: parsed::<RouterKind>(&self.kind, "kind")?,
            config: self.config,
            default_target: self.default_target,
            tags: self.tags.unwrap_or_default(),
        })
    }
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct RouterProfileValidateBody {
    org_id: Option<String>,
    kind: String,
    #[schema(value_type = Object)]
    config: Value,
    default_target: Option<String>,
}

impl RouterProfileValidateBody {
    fn spec(self) -> Result<ProfileSpec, AdminError> {
        Ok(ProfileSpec {
            org: owner(self.org_id.as_deref())?,
            name: "validate".to_owned(),
            kind: parsed::<RouterKind>(&self.kind, "kind")?,
            config: self.config,
            default_target: self.default_target,
            tags: Vec::new(),
        })
    }
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct RouterProfilePatchBody {
    name: Option<String>,
    /// The whole document of the kind, replacing the stored one.
    #[schema(value_type = Option<Object>)]
    config: Option<Value>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<String>)]
    default_target: Option<Option<String>>,
    tags: Option<Vec<String>>,
}

impl RouterProfilePatchBody {
    fn patch(self) -> ProfilePatch {
        ProfilePatch {
            name: self.name,
            config: self.config,
            default_target: self.default_target,
            tags: self.tags,
        }
    }
}

#[utoipa::path(get, path = "/admin/v1/router-profiles", tag = "router-profiles", operation_id = "router_profiles_list", params(("cursor" = Option<String>, Query), ("limit" = Option<u32>, Query)), responses((status = 200, body = RouterProfilePage), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn list<Au: AdminAuthority, S: RouterProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let after = page
        .cursor
        .as_deref()
        .map(|c| parsed(c, "cursor"))
        .transpose()?;
    let limit = u32::try_from(page.limit + 1).unwrap_or(u32::MAX);
    let mut rows = st.service.list(&caller.actor, after, limit).await?;
    let more = rows.len() > page.limit;
    rows.truncate(page.limit);
    let next_cursor = if more {
        rows.last().map(|row| row.id.to_string())
    } else {
        None
    };
    Ok(ok(&json!({
        "items": rows.iter().map(profile_json).collect::<Vec<_>>(),
        "next_cursor": next_cursor,
    })))
}

#[utoipa::path(post, path = "/admin/v1/router-profiles/validate", tag = "router-profiles", operation_id = "router_profiles_validate", request_body = RouterProfileValidateBody, responses((status = 200, description = "Every rule the profile breaks; nothing is written", body = RouterProfileValidationReply), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn validate<Au: AdminAuthority, S: RouterProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: RouterProfileValidateBody = json_body(&parts.headers, body).await?;
    let issues = st.service.validate(&caller.actor, body.spec()?).await?;
    Ok(ok(&issues_json(&issues)))
}

/// The system prompt an LLM classifier sends.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ClassifierPromptReply {
    pub system_prompt: String,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct ClassifierPromptBody {
    /// An operator-defined tier set; absent for the built-in tiers.
    #[schema(value_type = Option<Vec<Object>>)]
    tier_definitions: Option<TierDefinitions>,
    /// Display names of the built-in tiers, by canonical tier name.
    #[schema(value_type = Option<Object>)]
    tier_labels: Option<BTreeMap<ComplexityTier, String>>,
    /// `legacy`, `agentic`, `chat` or `business`.
    #[schema(value_type = Option<String>)]
    classification_rubric: Option<ClassificationRubric>,
    context_window_size: Option<u32>,
    classification_prompt: Option<String>,
    classification_examples: Option<String>,
}

/// A query parameter that holds a JSON document.
struct JsonParam<T>(T);

impl<T: serde::de::DeserializeOwned> FromStr for JsonParam<T> {
    type Err = serde_json::Error;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        serde_json::from_str(raw).map(JsonParam)
    }
}

/// A query parameter that names a classification rubric preset.
struct RubricParam(ClassificationRubric);

impl FromStr for RubricParam {
    type Err = serde_json::Error;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        serde_json::from_value(Value::String(raw.to_owned())).map(RubricParam)
    }
}

fn prompt_reply(query: &ClassifierPromptQuery) -> Result<Response, AdminError> {
    let system_prompt = classifier_prompt(query)?;
    Ok(ok(&json!({ "system_prompt": system_prompt })))
}

#[utoipa::path(get, path = "/admin/v1/router-profiles/classifier-prompt", tag = "router-profiles", operation_id = "router_profiles_classifier_prompt", params(("context_window_size" = Option<u32>, Query), ("tier_labels" = Option<String>, Query, description = "a JSON object of tier name to display name"), ("classification_rubric" = Option<String>, Query)), responses((status = 200, description = "The system prompt a router with these settings sends to its LLM classifier", body = ClassifierPromptReply), (status = 400, body = crate::admin::openapi::ErrorEnvelope), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn classifier_prompt_default<Au: AdminAuthority, S: RouterProfileFlows>(
    State(_): State<Group<Au, S>>,
    _caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let query = req.uri().query().map(str::to_owned);
    prompt_reply(&ClassifierPromptQuery {
        tier_labels: query_param::<JsonParam<BTreeMap<ComplexityTier, String>>>(
            &query,
            "tier_labels",
        )?
        .map(|labels| labels.0)
        .unwrap_or_default(),
        classification_rubric: query_param::<RubricParam>(&query, "classification_rubric")?
            .map(|rubric| rubric.0),
        context_window_size: query_param(&query, "context_window_size")?,
        ..ClassifierPromptQuery::default()
    })
}

#[utoipa::path(post, path = "/admin/v1/router-profiles/classifier-prompt", tag = "router-profiles", operation_id = "router_profiles_classifier_prompt_edited", request_body = ClassifierPromptBody, responses((status = 200, description = "The system prompt an edited tier set sends; the operator's text travels in the body, never in a URL", body = ClassifierPromptReply), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn classifier_prompt_edited<Au: AdminAuthority, S: RouterProfileFlows>(
    State(_): State<Group<Au, S>>,
    _caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: ClassifierPromptBody = json_body(&parts.headers, body).await?;
    prompt_reply(&ClassifierPromptQuery {
        tier_definitions: body.tier_definitions,
        tier_labels: body.tier_labels.unwrap_or_default(),
        classification_rubric: body.classification_rubric,
        context_window_size: body.context_window_size,
        classification_prompt: body.classification_prompt,
        classification_examples: body.classification_examples,
    })
}

#[utoipa::path(get, path = "/admin/v1/router-profiles/{id}", tag = "router-profiles", operation_id = "router_profiles_read", params(("id" = String, Path)), responses((status = 200, description = "The profile; ETag is its version", body = RouterProfileView), (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
async fn read<Au: AdminAuthority, S: RouterProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let row: ProfileRow = st.service.get(&caller.actor, path_id(&id)?).await?;
    Ok(with_etag(ok(&profile_json(&row)), row.version))
}

#[utoipa::path(post, path = "/admin/v1/router-profiles", tag = "router-profiles", operation_id = "router_profiles_create", request_body = RouterProfileCreateBody, params(("Idempotency-Key" = String, Header)), responses((status = 201, body = RouterProfileView), (status = 200, description = "A replay of an earlier create", body = RouterProfileView), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 409, body = crate::admin::openapi::ErrorEnvelope), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn create<Au: AdminAuthority, S: RouterProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    idem: IdempotencyKey,
    req: Request,
) -> Result<Response, AdminError> {
    let idem = idem.require()?;
    let (parts, body) = req.into_parts();
    let body: RouterProfileCreateBody = json_body(&parts.headers, body).await?;
    match st
        .service
        .create(&caller.actor, &idem, body.spec()?)
        .await?
    {
        Created::New(row) => Ok(with_etag(created(&profile_json(&row)), row.version)),
        Created::Replay(original) => Ok(ok(&original)),
    }
}

#[utoipa::path(patch, path = "/admin/v1/router-profiles/{id}", tag = "router-profiles", operation_id = "router_profiles_update", request_body = RouterProfilePatchBody, params(("id" = String, Path), ("If-Match" = String, Header, description = "the quoted version last read")), responses((status = 200, body = RouterProfileView), (status = 409, description = "version_conflict", body = crate::admin::openapi::ErrorEnvelope), (status = 428, body = crate::admin::openapi::ErrorEnvelope)))]
async fn update<Au: AdminAuthority, S: RouterProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: RouterProfilePatchBody = json_body(&parts.headers, body).await?;
    let row = st
        .service
        .update(&caller.actor, path_id(&id)?, version, body.patch())
        .await?;
    Ok(with_etag(ok(&profile_json(&row)), row.version))
}

#[utoipa::path(delete, path = "/admin/v1/router-profiles/{id}", tag = "router-profiles", operation_id = "router_profiles_delete", params(("id" = String, Path), ("If-Match" = Option<String>, Header)), responses((status = 204, description = "Deleted"), (status = 403, body = crate::admin::openapi::ErrorEnvelope), (status = 409, description = "a model group still uses the profile, or the version changed", body = crate::admin::openapi::ErrorEnvelope)))]
async fn remove<Au: AdminAuthority, S: RouterProfileFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service
        .delete(&caller.actor, path_id(&id)?, if_match.0)
        .await?;
    Ok(super::no_content())
}

/// `POST /admin/v1/router-profiles/test-routing`: the routes behind a management session or key.
pub fn routing_test_router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: RoutingTestFlows,
{
    Router::new()
        .route(
            "/admin/v1/router-profiles/test-routing",
            post(test_routing::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

/// A request to route without sending it: the conversation as `messages`, or one user turn as
/// `prompt`, with the `system` prompt and `tools` a surface carries beside it.
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct RoutingTestBody {
    /// The router group, by the name a request would use.
    model: String,
    /// The team the test is made as; the caller must be able to act in it.
    team_id: String,
    #[schema(value_type = Option<Vec<Object>>)]
    messages: Option<Vec<Value>>,
    prompt: Option<String>,
    #[schema(value_type = Option<Object>)]
    system: Option<Value>,
    #[schema(value_type = Option<Vec<Object>>)]
    tools: Option<Vec<Value>>,
}

impl RoutingTestBody {
    fn query(self) -> Result<RoutingTestQuery, AdminError> {
        let messages = match (self.messages, self.prompt) {
            (Some(messages), None) => messages,
            (None, Some(prompt)) => vec![json!({ "role": "user", "content": prompt })],
            (Some(_), Some(_)) => {
                return Err(AdminError::bad_request(
                    "send `messages` or `prompt`, not both",
                ));
            }
            (None, None) => {
                return Err(AdminError::bad_request(
                    "`messages` or `prompt` is required",
                ));
            }
        };
        let mut body = serde_json::Map::new();
        body.insert("model".to_owned(), json!(self.model));
        body.insert("messages".to_owned(), json!(messages));
        if let Some(system) = self.system {
            body.insert("system".to_owned(), system);
        }
        if let Some(tools) = self.tools {
            body.insert("tools".to_owned(), Value::Array(tools));
        }
        Ok(RoutingTestQuery {
            router: self.model,
            team: parsed::<TeamId>(&self.team_id, "team_id")?,
            body: Value::Object(body),
        })
    }
}

/// Where the router sent the request.
#[derive(Serialize, utoipa::ToSchema)]
pub struct RoutingTestReply {
    pub router: String,
    pub routed_model: String,
    /// The decision as a request would record it; no savings baseline is derived for a test.
    #[schema(value_type = Object)]
    pub routing_decision: Value,
}

#[utoipa::path(post, path = "/admin/v1/router-profiles/test-routing", tag = "router-profiles", operation_id = "router_profiles_test_routing", request_body = RoutingTestBody, responses((status = 200, description = "Where the router would send the request; nothing is sent to the target and the classifier's calls are billed to the team", body = RoutingTestReply), (status = 403, description = "The caller may not act in the team, or no target is allowed", body = crate::admin::openapi::ErrorEnvelope), (status = 404, description = "No router group of that name is usable by the team", body = crate::admin::openapi::ErrorEnvelope), (status = 422, body = crate::admin::openapi::ErrorEnvelope)))]
async fn test_routing<Au: AdminAuthority, S: RoutingTestFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: RoutingTestBody = json_body(&parts.headers, body).await?;
    let reply = st
        .service
        .test_routing(&caller.actor, body.query()?)
        .await?;
    Ok(ok(&reply))
}
