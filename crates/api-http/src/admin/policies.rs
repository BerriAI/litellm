//! `/admin/v1/policies`, `/admin/v1/policy-attachments` and the policies attached to a team,
//! project or user (design §8.23.2; plan Task 13). A create answers `201`, a patch of a draft and a
//! change of status carry `If-Match` with the row's version, and a validation failure is `422` with
//! the finding in `code`. Conditions and pipelines are shown to those who may read the policy.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::{get, post, put};
use http::StatusCode;
use litellm_app::policy::admin::{
    AttachmentRecord, Comparison, CreatePolicy, DraftChange, Overview, PolicyAttachmentRow,
    PolicyBindingFlows, PolicyCandidate, PolicyError, PolicyFlows, PolicyHolder, PolicyRecord,
    ResolvedVersion, Saved,
};
use litellm_app::policy::preview::{DryRun, PolicyPreviewFlows, Preview, PreviewRequest};
use litellm_domain::ids::{OrgId, PolicyAttachmentId, PolicyId, ProjectId, TeamId, UserId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::platform::policy::state::PolicyStatus;
use serde::{Deserialize, Deserializer};
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::{created, no_content, ok, path_id, shape};
use crate::session::PublicEdge;

fn unprocessable(code: &'static str, message: &str) -> AdminError {
    AdminError::new(StatusCode::UNPROCESSABLE_ENTITY, code, message)
}

impl From<PolicyError> for AdminError {
    fn from(error: PolicyError) -> AdminError {
        match error {
            PolicyError::NotFound => AdminError::not_found(),
            PolicyError::Forbidden => AdminError::forbidden(),
            PolicyError::Invalid(reason) => AdminError::bad_request(reason),
            PolicyError::UnknownGuardrail { name } => unprocessable(
                "unknown_guardrail",
                "a guardrail the policy names does not exist",
            )
            .with_details(json!({"guardrail": name})),
            PolicyError::InheritanceCycle => unprocessable(
                "inheritance_cycle",
                "the policy inherits from itself through its parents",
            ),
            PolicyError::InheritanceTooDeep => unprocessable(
                "inheritance_too_deep",
                "the policy climbs 100 or more parents",
            ),
            PolicyError::UnknownParent { name } => unprocessable(
                "unknown_parent_policy",
                "the parent policy is neither validated with it nor a production policy",
            )
            .with_details(json!({"policy": name})),
            PolicyError::PipelineGuardrailNotAdded { name } => unprocessable(
                "pipeline_guardrail_not_added",
                "a pipeline step runs a guardrail the policy does not add",
            )
            .with_details(json!({"guardrail": name})),
            PolicyError::Condition(reason) => {
                unprocessable("invalid_condition", &reason.to_string())
            }
            PolicyError::Pipeline(reason) => unprocessable("invalid_pipeline", &reason.to_string()),
            PolicyError::Transition(reason) => AdminError::new(
                StatusCode::CONFLICT,
                "illegal_transition",
                &reason.to_string(),
            ),
            PolicyError::SeedManaged => AdminError::new(
                StatusCode::CONFLICT,
                "seed_managed",
                "the policy is managed by the seed import",
            ),
            PolicyError::PolicyMissing => AdminError::new(
                StatusCode::NOT_FOUND,
                "policy_not_found",
                "the policy has no production version, create and promote it first",
            ),
            PolicyError::NotComparable => {
                AdminError::bad_request("the two versions are not versions of one policy")
            }
            PolicyError::NotDraft => AdminError::new(
                StatusCode::CONFLICT,
                "not_draft",
                "only a draft version can be edited",
            ),
            PolicyError::ProductionDelete => AdminError::new(
                StatusCode::CONFLICT,
                "production_version",
                "a production version cannot be deleted, move it to published first",
            ),
            PolicyError::VersionConflict => AdminError::version_conflict(),
            PolicyError::LicenseRequired { feature } => license_required(feature),
            PolicyError::Unavailable => AdminError::unavailable(),
        }
    }
}

fn license_required(feature: FeatureId) -> AdminError {
    AdminError::license_required(feature)
}

fn policy_view(record: &PolicyRecord) -> PolicyView {
    let row = &record.row;
    PolicyView {
        id: row.id.to_string(),
        owner_org_id: row.owner_org.map(|org| org.to_string()),
        name: row.name.clone(),
        version_no: row.version_no,
        status: row.status.as_str().to_owned(),
        parent_version_id: record.parent_version.map(|parent| parent.to_string()),
        inherit: row.inherit.clone(),
        description: record.description.clone(),
        guardrails_add: row.add.clone(),
        guardrails_remove: row.remove.clone(),
        condition: record.condition.clone(),
        pipeline: record.pipeline.clone(),
        created_at: record.created_at.to_string(),
        updated_at: record.updated_at.to_string(),
        version: row.version,
    }
}

fn policy_json(record: &PolicyRecord) -> Value {
    shape(&policy_view(record))
}

fn saved_json(saved: &Saved) -> Value {
    shape(&PolicySavedReply {
        policy: policy_view(&saved.record),
        warnings: saved.warnings.clone(),
    })
}

fn attachment_json(record: &AttachmentRecord) -> Value {
    let row = &record.row;
    shape(&PolicyAttachmentView {
        id: record.id.to_string(),
        owner_org_id: row.owner_org.map(|org| org.to_string()),
        policy: row.policy.clone(),
        scope: row.global.then_some("*".to_owned()),
        teams: row.teams.clone(),
        keys: row.keys.clone(),
        models: row.models.clone(),
        tags: row.tags.clone(),
        priority: row.priority,
        is_default: row.is_default,
        scope_org_ids: row.scope_orgs.iter().map(ToString::to_string).collect(),
        created_at: record.created_at.to_string(),
        updated_at: record.updated_at.to_string(),
        version: record.version,
    })
}

fn double<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = PolicyCreateBody)]
pub(crate) struct CreateBody {
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    owner_org_id: Option<OrgId>,
    name: String,
    #[serde(default)]
    inherit: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    guardrails_add: Vec<String>,
    #[serde(default)]
    guardrails_remove: Vec<String>,
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    condition: Option<Value>,
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    pipeline: Option<Value>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = PolicyPatchBody)]
pub(crate) struct PatchBody {
    #[serde(default, deserialize_with = "double")]
    #[schema(value_type = Option<String>)]
    inherit: Option<Option<String>>,
    #[serde(default, deserialize_with = "double")]
    #[schema(value_type = Option<String>)]
    description: Option<Option<String>>,
    #[serde(default)]
    guardrails_add: Option<Vec<String>>,
    #[serde(default)]
    guardrails_remove: Option<Vec<String>>,
    #[serde(default, deserialize_with = "double")]
    #[schema(value_type = Option<Object>)]
    condition: Option<Option<Value>>,
    #[serde(default, deserialize_with = "double")]
    #[schema(value_type = Option<Object>)]
    pipeline: Option<Option<Value>>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = PolicyStatusBody)]
pub(crate) struct StatusBody {
    status: String,
}

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: PolicyFlows,
{
    Router::new()
        .route(
            "/admin/v1/policies",
            get(list::<Au, S>).post(create::<Au, S>),
        )
        .route(
            "/admin/v1/policies/{id}",
            get(read::<Au, S>)
                .patch(patch::<Au, S>)
                .delete(remove::<Au, S>),
        )
        .route(
            "/admin/v1/policies/{id}/versions",
            get(versions::<Au, S>).delete(remove_versions::<Au, S>),
        )
        .route("/admin/v1/policies/validate", post(validate::<Au, S>))
        .route("/admin/v1/policies/compare", get(compare::<Au, S>))
        .route("/admin/v1/policies/usage/overview", get(overview::<Au, S>))
        .route(
            "/admin/v1/policies/{id}/resolved-guardrails",
            get(resolved::<Au, S>),
        )
        .route("/admin/v1/policies/{id}/status", put(status::<Au, S>))
        .route(
            "/admin/v1/policy-attachments",
            get(list_attachments::<Au, S>).post(create_attachment::<Au, S>),
        )
        .route(
            "/admin/v1/policy-attachments/estimate-impact",
            post(estimate::<Au, S>),
        )
        .route(
            "/admin/v1/policy-attachments/{id}",
            get(read_attachment::<Au, S>)
                .put(update_attachment::<Au, S>)
                .delete(remove_attachment::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

type St<Au, S> = Group<Au, S>;

async fn list<Au, S>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    S: PolicyFlows,
{
    let records = st.service.list(&caller.actor).await?;
    Ok(page.reply(records, |record| record.row.id.to_string(), policy_json))
}

async fn create<Au, S>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    S: PolicyFlows,
{
    let (parts, body) = req.into_parts();
    let body: CreateBody = json_body(&parts.headers, body).await?;
    let saved = st
        .service
        .create(&caller.actor, create_request(body))
        .await?;
    Ok(created(&saved_json(&saved)))
}

async fn read<Au, S>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    S: PolicyFlows,
{
    let id: PolicyId = path_id(&id)?;
    Ok(ok(&policy_json(&st.service.get(&caller.actor, id).await?)))
}

async fn versions<Au, S>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    page: Page,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    S: PolicyFlows,
{
    let id: PolicyId = path_id(&id)?;
    let rows = st.service.versions(&caller.actor, id).await?;
    Ok(page.reply(rows, |record| record.row.id.to_string(), policy_json))
}

async fn patch<Au, S>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
    req: Request,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    S: PolicyFlows,
{
    let id: PolicyId = path_id(&id)?;
    let expected = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: PatchBody = json_body(&parts.headers, body).await?;
    let saved = st
        .service
        .patch(
            &caller.actor,
            id,
            expected,
            DraftChange {
                inherit: body.inherit,
                description: body.description,
                add: body.guardrails_add,
                remove: body.guardrails_remove,
                condition: body.condition,
                pipeline: body.pipeline,
            },
        )
        .await?;
    Ok(ok(&saved_json(&saved)))
}

async fn status<Au, S>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
    req: Request,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    S: PolicyFlows,
{
    let id: PolicyId = path_id(&id)?;
    let expected = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: StatusBody = json_body(&parts.headers, body).await?;
    let to: PolicyStatus = body
        .status
        .parse()
        .map_err(|_| AdminError::bad_request("`status` is not valid"))?;
    let record = st
        .service
        .set_status(&caller.actor, id, expected, to)
        .await?;
    Ok(ok(&policy_json(&record)))
}

async fn remove<Au, S>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    S: PolicyFlows,
{
    let id: PolicyId = path_id(&id)?;
    st.service.delete(&caller.actor, id).await?;
    Ok(no_content())
}

fn create_request(body: CreateBody) -> CreatePolicy {
    CreatePolicy {
        owner_org: body.owner_org_id,
        name: body.name,
        inherit: body.inherit,
        description: body.description,
        add: body.guardrails_add,
        remove: body.guardrails_remove,
        condition: body.condition,
        pipeline: body.pipeline,
    }
}

/// `DELETE /admin/v1/policies/{id}/versions` (legacy `DELETE /policies/name/{name}/all-versions`):
/// every version of the policy `id` belongs to, under the rules of a one-version delete.
async fn remove_versions<Au, S>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    S: PolicyFlows,
{
    let id: PolicyId = path_id(&id)?;
    let deleted = st.service.delete_versions(&caller.actor, id).await?;
    Ok(ok(&shape(&PolicyVersionsDeletedReply { deleted })))
}

/// `POST /admin/v1/policies/validate` (legacy `POST /policy/validate`): a set of policies of one
/// owner checked together, nothing stored. Findings about the policies are answered `200` with
/// `valid: false` and every finding; a caller that may not write policies of the owner, a set that
/// is empty, too large or names a policy twice, and a store that cannot answer get their usual
/// refusal.
async fn validate<Au, S>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    S: PolicyFlows,
{
    let (parts, body) = req.into_parts();
    let body: ValidateBody = json_body(&parts.headers, body).await?;
    let candidates: Vec<PolicyCandidate> = body
        .policies
        .into_iter()
        .map(|policy| PolicyCandidate {
            name: policy.name,
            inherit: policy.inherit,
            description: policy.description,
            add: policy.guardrails_add,
            remove: policy.guardrails_remove,
            condition: policy.condition,
            pipeline: policy.pipeline,
        })
        .collect();
    let found = st
        .service
        .validate_policies(&caller.actor, body.owner_org_id, &candidates)
        .await?;
    let errors = found
        .errors
        .into_iter()
        .map(|finding| {
            let refusal = AdminError::from(finding.error);
            PolicyFindingView {
                policy: finding.policy,
                code: refusal.code().to_owned(),
                message: refusal.message().to_owned(),
                details: refusal.details().clone(),
            }
        })
        .collect::<Vec<_>>();
    let warnings = found
        .warnings
        .into_iter()
        .map(|warning| PolicyWarningView {
            policy: warning.policy,
            message: warning.message,
        })
        .collect();
    Ok(ok(&shape(&PolicyValidationReply {
        valid: errors.is_empty(),
        errors,
        warnings,
    })))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = PolicyAttachmentBody)]
pub(crate) struct AttachmentBody {
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    owner_org_id: Option<OrgId>,
    policy: String,
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    teams: Vec<String>,
    #[serde(default)]
    keys: Vec<String>,
    #[serde(default)]
    models: Vec<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    priority: Option<i32>,
    #[serde(default)]
    is_default: bool,
    #[serde(default)]
    #[schema(value_type = Vec<String>)]
    scope_org_ids: Vec<OrgId>,
    #[serde(default)]
    days: Option<u32>,
}

fn attachment_row(body: &AttachmentBody) -> Result<PolicyAttachmentRow, AdminError> {
    let global = match body.scope.as_deref() {
        None => false,
        Some("*") => true,
        Some(_) => return Err(AdminError::bad_request("`scope` is `*` or absent")),
    };
    Ok(PolicyAttachmentRow {
        owner_org: body.owner_org_id,
        policy: body.policy.clone(),
        global,
        teams: body.teams.clone(),
        keys: body.keys.clone(),
        models: body.models.clone(),
        tags: body.tags.clone(),
        priority: body.priority,
        is_default: body.is_default,
        scope_orgs: body.scope_org_ids.clone(),
    })
}

async fn list_attachments<Au, S>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    S: PolicyFlows,
{
    let rows = st.service.attachments(&caller.actor).await?;
    Ok(page.reply(rows, |record| record.id.to_string(), attachment_json))
}

async fn create_attachment<Au, S>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    S: PolicyFlows,
{
    let (parts, body) = req.into_parts();
    let body: AttachmentBody = json_body(&parts.headers, body).await?;
    let record = st
        .service
        .create_attachment(&caller.actor, attachment_row(&body)?)
        .await?;
    Ok(created(&attachment_json(&record)))
}

async fn read_attachment<Au, S>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    S: PolicyFlows,
{
    let id: PolicyAttachmentId = path_id(&id)?;
    Ok(ok(&attachment_json(
        &st.service.attachment(&caller.actor, id).await?,
    )))
}

async fn update_attachment<Au, S>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    if_match: IfMatch,
    req: Request,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    S: PolicyFlows,
{
    let id: PolicyAttachmentId = path_id(&id)?;
    let expected = if_match.require()?;
    let (parts, body) = req.into_parts();
    let body: AttachmentBody = json_body(&parts.headers, body).await?;
    let record = st
        .service
        .update_attachment(&caller.actor, id, expected, attachment_row(&body)?)
        .await?;
    Ok(ok(&attachment_json(&record)))
}

async fn remove_attachment<Au, S>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    S: PolicyFlows,
{
    let id: PolicyAttachmentId = path_id(&id)?;
    st.service.delete_attachment(&caller.actor, id).await?;
    Ok(no_content())
}

async fn estimate<Au, S>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    S: PolicyFlows,
{
    let (parts, body) = req.into_parts();
    let body: AttachmentBody = json_body(&parts.headers, body).await?;
    let impact = st
        .service
        .estimate_impact(
            &caller.actor,
            &attachment_row(&body)?,
            body.days.unwrap_or(7),
        )
        .await?;
    Ok(ok(&shape(&AttachmentImpactReply {
        affected_requests: impact.requests,
        affected_shapes: impact.shapes,
        truncated: impact.truncated,
    })))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = PolicyBindingBody)]
pub(crate) struct BindingBody {
    policies: Vec<String>,
}

/// The routes that attach policies directly to a team, a project or a user.
pub fn bindings_router<Au, B>(auth: Au, service: Arc<B>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    B: PolicyBindingFlows,
{
    Router::new()
        .route(
            "/admin/v1/teams/{id}/policies",
            get(read_binding::<Au, B, TeamId>).put(set_binding::<Au, B, TeamId>),
        )
        .route(
            "/admin/v1/projects/{id}/policies",
            get(read_binding::<Au, B, ProjectId>).put(set_binding::<Au, B, ProjectId>),
        )
        .route(
            "/admin/v1/users/{id}/policies",
            get(read_binding::<Au, B, UserId>).put(set_binding::<Au, B, UserId>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

trait HolderId: std::str::FromStr + Send + 'static {
    fn holder(self) -> PolicyHolder;
}

impl HolderId for TeamId {
    fn holder(self) -> PolicyHolder {
        PolicyHolder::Team(self)
    }
}

impl HolderId for ProjectId {
    fn holder(self) -> PolicyHolder {
        PolicyHolder::Project(self)
    }
}

impl HolderId for UserId {
    fn holder(self) -> PolicyHolder {
        PolicyHolder::User(self)
    }
}

type Bst<Au, B> = Group<Au, B>;

async fn read_binding<Au, B, H>(
    State(st): State<Bst<Au, B>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    B: PolicyBindingFlows,
    H: HolderId,
{
    let id: H = path_id(&id)?;
    let names = st.service.get(&caller.actor, id.holder()).await?;
    Ok(ok(&shape(&PolicyBindingReply { policies: names })))
}

async fn set_binding<Au, B, H>(
    State(st): State<Bst<Au, B>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    B: PolicyBindingFlows,
    H: HolderId,
{
    let id: H = path_id(&id)?;
    let (parts, body) = req.into_parts();
    let body: BindingBody = json_body(&parts.headers, body).await?;
    st.service
        .set(&caller.actor, id.holder(), body.policies)
        .await?;
    Ok(no_content())
}

async fn compare<Au, S>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    S: PolicyFlows,
{
    let named = |key: &str| {
        query
            .as_deref()
            .unwrap_or_default()
            .split('&')
            .find_map(|pair| pair.strip_prefix(key)?.strip_prefix('='))
            .map(str::to_owned)
            .ok_or_else(|| AdminError::bad_request("`a` and `b` name the two versions"))
    };
    let (a, b): (PolicyId, PolicyId) = (path_id(&named("a")?)?, path_id(&named("b")?)?);
    let comparison = st.service.compare(&caller.actor, a, b).await?;
    Ok(ok(&comparison_json(&comparison)))
}

fn comparison_json(comparison: &Comparison) -> Value {
    shape(&PolicyComparisonReply {
        a: policy_view(&comparison.left),
        b: policy_view(&comparison.right),
        changed_fields: comparison
            .changed
            .iter()
            .map(|field| (*field).to_owned())
            .collect(),
    })
}

async fn resolved<Au, S>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    S: PolicyFlows,
{
    let id: PolicyId = path_id(&id)?;
    let resolved = st.service.resolved_guardrails(&caller.actor, id).await?;
    Ok(ok(&resolved_json(&resolved)))
}

fn resolved_json(resolved: &ResolvedVersion) -> Value {
    shape(&PolicyResolvedReply {
        resolved_guardrails: resolved.guardrails.clone(),
        inheritance_chain: resolved.chain.clone(),
    })
}

async fn overview<Au, S>(
    State(st): State<St<Au, S>>,
    caller: AdminCaller,
) -> Result<Response, AdminError>
where
    Au: AdminAuthority,
    S: PolicyFlows,
{
    let overview = st.service.overview(&caller.actor).await?;
    Ok(ok(&overview_json(&overview)))
}

fn overview_json(overview: &Overview) -> Value {
    shape(&PolicyOverviewReply {
        versions: PolicyStatusCounts {
            draft: overview.versions.draft,
            published: overview.versions.published,
            production: overview.versions.production,
        },
        attachments: overview.attachments,
        global_attachments: overview.global_attachments,
        direct_attachments: PolicyDirectAttachments {
            keys: overview.direct.keys,
            teams: overview.direct.teams,
            projects: overview.direct.projects,
            users: overview.direct.users,
        },
    })
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = PolicyResolveBody)]
pub(crate) struct ResolveBody {
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    org_id: Option<OrgId>,
    #[serde(default)]
    team_alias: Option<String>,
    #[serde(default)]
    key_alias: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    #[schema(value_type = Object)]
    metadata: serde_json::Map<String, Value>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = PolicyPipelineBody)]
pub(crate) struct PipelineBody {
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    org_id: Option<OrgId>,
    #[schema(value_type = Object)]
    pipeline: Value,
    text: String,
}

/// `POST /admin/v1/policies/resolve` and `POST /admin/v1/policies/test-pipeline`: what a described
/// request would get, and a dry run of a pipeline.
pub fn preview_router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: PolicyPreviewFlows,
{
    Router::new()
        .route("/admin/v1/policies/resolve", post(resolve::<Au, S>))
        .route(
            "/admin/v1/policies/test-pipeline",
            post(test_pipeline::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn preview_json(preview: &Preview) -> Value {
    shape(&PolicyPreviewReply {
        matching_policies: preview
            .policies
            .iter()
            .map(|policy| MatchingPolicyView {
                policy: policy.name.clone(),
                matched_via: policy.via.clone(),
                guardrails: policy.guardrails.clone(),
            })
            .collect(),
        resolved_guardrails: preview.guardrails.clone(),
    })
}

async fn resolve<Au: AdminAuthority, S: PolicyPreviewFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: ResolveBody = json_body(&parts.headers, body).await?;
    let preview = st
        .service
        .resolve(
            &caller.actor,
            PreviewRequest {
                org: body.org_id,
                team_alias: body.team_alias,
                key_alias: body.key_alias,
                model: body.model,
                tags: body.tags,
                metadata: body.metadata,
            },
        )
        .await?;
    Ok(ok(&preview_json(&preview)))
}

fn dry_run_json(run: &DryRun) -> Value {
    shape(&PipelineDryRunReply {
        terminal_action: run.terminal.to_owned(),
        message: run.message.clone(),
        step_results: run
            .steps
            .iter()
            .map(|step| PipelineStepView {
                step: step.step.clone(),
                result: step.result.name().to_owned(),
            })
            .collect(),
    })
}

async fn test_pipeline<Au: AdminAuthority, S: PolicyPreviewFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: PipelineBody = json_body(&parts.headers, body).await?;
    let run = st
        .service
        .test_pipeline(&caller.actor, body.org_id, &body.pipeline, &body.text)
        .await?;
    Ok(ok(&dry_run_json(&run)))
}

/// One version of a policy as listed and shown; `status` is `draft`, `published` or
/// `production`. The condition and the pipeline are the policy's own JSON documents.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PolicyView {
    pub id: String,
    pub owner_org_id: Option<String>,
    pub name: String,
    pub version_no: u32,
    pub status: String,
    pub parent_version_id: Option<String>,
    pub inherit: Option<String>,
    pub description: Option<String>,
    pub guardrails_add: Vec<String>,
    pub guardrails_remove: Vec<String>,
    #[schema(value_type = Option<Object>)]
    pub condition: Option<Value>,
    #[schema(value_type = Option<Object>)]
    pub pipeline: Option<Value>,
    pub created_at: String,
    pub updated_at: String,
    pub version: u64,
}

/// A saved version and the warnings its validation raised.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PolicySavedReply {
    pub policy: PolicyView,
    pub warnings: Vec<String>,
}

/// How many versions an all-versions delete removed.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PolicyVersionsDeletedReply {
    pub deleted: u32,
}

/// One blocking finding of a validation about the policy `policy`: the `code`, `message` and
/// `details` a create would refuse with, or a finding only a validation makes.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PolicyFindingView {
    pub policy: String,
    pub code: String,
    pub message: String,
    #[schema(value_type = Object)]
    pub details: Value,
}

/// One non-blocking finding of a validation about the policy `policy`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PolicyWarningView {
    pub policy: String,
    pub message: String,
}

/// `valid` when `errors` is empty; every finding of every policy.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PolicyValidationReply {
    pub valid: bool,
    pub errors: Vec<PolicyFindingView>,
    pub warnings: Vec<PolicyWarningView>,
}

/// The body of a validation: the owner of every policy and the policies, each named once.
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = PolicyValidateBody)]
pub(crate) struct ValidateBody {
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    owner_org_id: Option<OrgId>,
    policies: Vec<CandidateBody>,
}

/// One policy of a validation: a create body without its owner.
#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = PolicyCandidateBody)]
pub(crate) struct CandidateBody {
    name: String,
    #[serde(default)]
    inherit: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    guardrails_add: Vec<String>,
    #[serde(default)]
    guardrails_remove: Vec<String>,
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    condition: Option<Value>,
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    pipeline: Option<Value>,
}

/// `scope` is `*` for a gateway-wide attachment and null otherwise.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PolicyAttachmentView {
    pub id: String,
    pub owner_org_id: Option<String>,
    pub policy: String,
    pub scope: Option<String>,
    pub teams: Vec<String>,
    pub keys: Vec<String>,
    pub models: Vec<String>,
    pub tags: Vec<String>,
    pub priority: Option<i32>,
    pub is_default: bool,
    pub scope_org_ids: Vec<String>,
    pub created_at: String,
    pub updated_at: String,
    pub version: u64,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct AttachmentImpactReply {
    pub affected_requests: u64,
    pub affected_shapes: u64,
    pub truncated: bool,
}

/// The policy names attached directly to a team, a project or a user.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PolicyBindingReply {
    pub policies: Vec<String>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PolicyComparisonReply {
    pub a: PolicyView,
    pub b: PolicyView,
    pub changed_fields: Vec<String>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PolicyResolvedReply {
    pub resolved_guardrails: Vec<String>,
    pub inheritance_chain: Vec<String>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PolicyStatusCounts {
    pub draft: u64,
    pub published: u64,
    pub production: u64,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PolicyDirectAttachments {
    pub keys: u64,
    pub teams: u64,
    pub projects: u64,
    pub users: u64,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PolicyOverviewReply {
    pub versions: PolicyStatusCounts,
    pub attachments: u64,
    pub global_attachments: u64,
    pub direct_attachments: PolicyDirectAttachments,
}

/// A policy that applies to a described request and why (`matched_via`).
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct MatchingPolicyView {
    pub policy: String,
    pub matched_via: String,
    pub guardrails: Vec<String>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PolicyPreviewReply {
    pub matching_policies: Vec<MatchingPolicyView>,
    pub resolved_guardrails: Vec<String>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PipelineStepView {
    pub step: String,
    pub result: String,
}

/// How a dry run of a pipeline ended.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct PipelineDryRunReply {
    pub terminal_action: String,
    pub message: Option<String>,
    pub step_results: Vec<PipelineStepView>,
}
