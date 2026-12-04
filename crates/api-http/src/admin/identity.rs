//! The identity resources of `/admin/v1` (design §8.21.14; plan Task 29): identity providers with
//! their role mappings, jwt-key mappings, platform authentication settings, organization
//! authentication policy, SCIM tokens and change guard, organization e-mail domains, user
//! identities and sessions.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::{delete, get, post};
use jiff::{SignedDuration, Timestamp};
use litellm_app::admin::Actor;
use litellm_app::admin::lockout::LockoutCheck;
use litellm_app::identity::domains::{
    ClaimView, EmailDomainFlows, IdentityLinkFlows, UserIdentityRow, VerifyOutcome,
};
use litellm_app::identity::providers::{
    JwtKeyMappingDraft, JwtKeyMappingPatch, JwtKeyMappingRow, MappingDraft, MappingRow,
    MappingTargetSpec, ProviderDraft, ProviderFlows, ProviderPatch, ProviderRow,
};
use litellm_app::identity::scim::{ScimAdminFlows, ScimGroupLink, TokenRequest};
use litellm_app::identity::sessions::SessionAdminFlows;
use litellm_domain::authz::{Caller, Role};
use litellm_domain::identity::login::OrgAuthPolicy;
use litellm_domain::identity::mapping::{MappingMatch, MappingTarget, RoleSync};
use litellm_domain::identity::provider::ProviderMode;
use litellm_domain::ids::{
    CredentialId, EmailDomainClaimId, IdentityProviderId, JwtKeyMappingId, OrgId, RoleMappingId,
    ScimTokenId, TeamId, UserId, UserIdentityId,
};
use serde::{Deserialize, Deserializer};
use serde_json::Value;

use super::error::AdminError;
use super::extract::{
    AdminAuthority, AdminCaller, Group, IdempotencyKey, IfMatch, Page, json_body,
};
use super::{
    created, id_reply, no_content, ok, parsed, path_id, query_param, shape, version_reply,
};
use crate::session::PublicEdge;

/// `Some(None)` for a member that is present and null, `None` for one that is absent.
pub(crate) fn present<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

fn provider_json(row: &ProviderRow) -> Value {
    shape(&IdentityProviderView {
        id: row.id.to_string(),
        owner_org: row.owner_org.map(|org| org.to_string()),
        name: row.name.clone(),
        kind: row.kind.name().to_owned(),
        enabled: row.enabled,
        mode: row.mode.name().to_owned(),
        config: row.config.clone(),
        credential_id: row.credential_id.map(|id| id.to_string()),
        aux_credential_id: row.aux_credential_id.map(|id| id.to_string()),
        max_role: row.max_role.name().to_owned(),
        role_sync: row.role_sync.name().to_owned(),
        jit_enabled: row.jit_enabled,
        version: row.version,
    })
}

fn match_view(matched: &MappingMatch) -> MappingMatchView {
    match matched {
        MappingMatch::Group(group) => MappingMatchView {
            kind: "group".to_owned(),
            claim: None,
            value: group.clone(),
        },
        MappingMatch::ClaimValue { claim, value } => MappingMatchView {
            kind: "claim_value".to_owned(),
            claim: Some(claim.clone()),
            value: value.clone(),
        },
        MappingMatch::ScimGroup(group) => MappingMatchView {
            kind: "scim_group".to_owned(),
            claim: None,
            value: group.clone(),
        },
    }
}

fn target_view(target: &MappingTarget) -> MappingTargetView {
    match target {
        MappingTarget::Platform(role) => MappingTargetView {
            scope: "platform".to_owned(),
            org_id: None,
            team_id: None,
            role: role.name().to_owned(),
        },
        MappingTarget::Org(org, role) => MappingTargetView {
            scope: "org".to_owned(),
            org_id: Some(org.to_string()),
            team_id: None,
            role: role.name().to_owned(),
        },
        MappingTarget::Team(org, team, role) => MappingTargetView {
            scope: "team".to_owned(),
            org_id: Some(org.to_string()),
            team_id: Some(team.to_string()),
            role: role.name().to_owned(),
        },
    }
}

fn mapping_json(row: &MappingRow) -> Value {
    shape(&RoleMappingView {
        id: row.id.to_string(),
        provider_id: row.provider_id.to_string(),
        matched: match_view(&row.match_),
        target: target_view(&row.target),
        confirm_platform_role: row.confirm_platform_role,
        created_by_user: row.created_by_user.map(|user| user.to_string()),
    })
}

fn jwt_mapping_json(row: &JwtKeyMappingRow) -> Value {
    shape(&JwtKeyMappingView {
        id: row.id.to_string(),
        provider_id: row.provider_id.to_string(),
        claim_name: row.claim_name.clone(),
        claim_value: row.claim_value.clone(),
        key_id: row.key_id.to_string(),
        created_by: row.created_by.clone(),
        version: row.version,
    })
}

fn state_group<Au, T>(auth: Au, service: Arc<T>, edge: PublicEdge) -> Group<Au, T> {
    Group {
        auth,
        service,
        edge,
    }
}

pub fn providers_router<Au, P>(auth: Au, service: Arc<P>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    P: ProviderFlows,
{
    Router::new()
        .route(
            "/admin/v1/identity-providers",
            get(list_providers::<Au, P>).post(create_provider::<Au, P>),
        )
        .route(
            "/admin/v1/identity-providers/{id}",
            get(get_provider::<Au, P>)
                .patch(update_provider::<Au, P>)
                .delete(delete_provider::<Au, P>),
        )
        .route(
            "/admin/v1/identity-providers/{id}/role-mappings",
            get(list_mappings::<Au, P>).post(create_mapping::<Au, P>),
        )
        .route(
            "/admin/v1/identity-providers/{id}/role-mappings/{mapping_id}",
            delete(delete_mapping::<Au, P>),
        )
        .route(
            "/admin/v1/jwt-key-mappings",
            get(list_jwt_mappings::<Au, P>).post(create_jwt_mapping::<Au, P>),
        )
        .route(
            "/admin/v1/jwt-key-mappings/{id}",
            axum::routing::patch(update_jwt_mapping::<Au, P>).delete(delete_jwt_mapping::<Au, P>),
        )
        .route(
            "/admin/v1/platform-settings/auth",
            get(get_auth_settings::<Au, P>).patch(patch_auth_settings::<Au, P>),
        )
        .route(
            "/admin/v1/organizations/{id}/auth-policy",
            get(get_auth_policy::<Au, P>).put(put_auth_policy::<Au, P>),
        )
        .with_state(state_group(auth, service, edge))
}

type ProviderState<Au, P> = State<Group<Au, P>>;

async fn list_providers<Au: AdminAuthority, P: ProviderFlows>(
    State(st): ProviderState<Au, P>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let owner: Option<OrgId> = query_param(&query, "owner_org")?;
    let rows = st.service.list(&caller.actor, owner).await?;
    Ok(page.reply(rows, |row| row.id.to_string(), provider_json))
}

async fn get_provider<Au: AdminAuthority, P: ProviderFlows>(
    State(st): ProviderState<Au, P>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: IdentityProviderId = path_id(&id)?;
    let row = st.service.get(&caller.actor, id).await?;
    Ok(ok(&provider_json(&row)))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ProviderBody {
    #[schema(value_type = Option<String>)]
    owner_org: Option<OrgId>,
    name: String,
    kind: String,
    enabled: Option<bool>,
    mode: Option<String>,
    #[schema(value_type = Object)]
    config: Value,
    #[schema(value_type = Option<String>)]
    credential_id: Option<CredentialId>,
    #[schema(value_type = Option<String>)]
    aux_credential_id: Option<CredentialId>,
    max_role: String,
    role_sync: Option<String>,
    jit_enabled: Option<bool>,
}

async fn create_provider<Au: AdminAuthority, P: ProviderFlows>(
    State(st): ProviderState<Au, P>,
    caller: AdminCaller,
    idem: IdempotencyKey,
    req: Request,
) -> Result<Response, AdminError> {
    let idem = idem.require()?;
    let (parts, body) = req.into_parts();
    let body: ProviderBody = json_body(&parts.headers, body).await?;
    let draft = ProviderDraft {
        owner_org: body.owner_org,
        name: body.name,
        kind: parsed(&body.kind, "kind")?,
        enabled: body.enabled.unwrap_or(true),
        mode: match body.mode.as_deref() {
            Some(mode) => parsed(mode, "mode")?,
            None => ProviderMode::Active,
        },
        config: body.config,
        credential_id: body.credential_id,
        aux_credential_id: body.aux_credential_id,
        max_role: parsed(&body.max_role, "max_role")?,
        role_sync: match body.role_sync.as_deref() {
            Some(sync) => parsed(sync, "role_sync")?,
            None => RoleSync::Sync,
        },
        jit_enabled: body.jit_enabled.unwrap_or(false),
    };
    let id = st.service.create(&caller.actor, draft, &idem).await?;
    Ok(created(&id_reply(&id)))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ProviderPatchBody {
    name: Option<String>,
    enabled: Option<bool>,
    mode: Option<String>,
    #[schema(value_type = Option<Object>)]
    config: Option<Value>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<String>)]
    credential_id: Option<Option<CredentialId>>,
    #[serde(default, deserialize_with = "present")]
    #[schema(value_type = Option<String>)]
    aux_credential_id: Option<Option<CredentialId>>,
    max_role: Option<String>,
    role_sync: Option<String>,
    jit_enabled: Option<bool>,
}

async fn update_provider<Au: AdminAuthority, P: ProviderFlows>(
    State(st): ProviderState<Au, P>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let id: IdentityProviderId = path_id(&id)?;
    let (parts, body) = req.into_parts();
    let body: ProviderPatchBody = json_body(&parts.headers, body).await?;
    let patch = ProviderPatch {
        name: body.name,
        enabled: body.enabled,
        mode: body
            .mode
            .as_deref()
            .map(|mode| parsed(mode, "mode"))
            .transpose()?,
        config: body.config,
        credential_id: body.credential_id,
        aux_credential_id: body.aux_credential_id,
        max_role: body
            .max_role
            .as_deref()
            .map(|role| parsed::<Role>(role, "max_role"))
            .transpose()?,
        role_sync: body
            .role_sync
            .as_deref()
            .map(|sync| parsed(sync, "role_sync"))
            .transpose()?,
        jit_enabled: body.jit_enabled,
    };
    let version = st.service.update(&caller.actor, id, version, patch).await?;
    Ok(ok(&version_reply(version)))
}

async fn delete_provider<Au: AdminAuthority, P: ProviderFlows>(
    State(st): ProviderState<Au, P>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: IdentityProviderId = path_id(&id)?;
    st.service.delete(&caller.actor, id).await?;
    Ok(no_content())
}

async fn list_mappings<Au: AdminAuthority, P: ProviderFlows>(
    State(st): ProviderState<Au, P>,
    caller: AdminCaller,
    page: Page,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let provider: IdentityProviderId = path_id(&id)?;
    let rows = st.service.list_mappings(&caller.actor, provider).await?;
    Ok(page.reply(rows, |row| row.id.to_string(), mapping_json))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum MatchBody {
    Group { value: String },
    ClaimValue { claim: String, value: String },
    ScimGroup { value: String },
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct TargetBody {
    scope: String,
    #[schema(value_type = Option<String>)]
    org_id: Option<OrgId>,
    #[schema(value_type = Option<String>)]
    team_id: Option<TeamId>,
    role: String,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct MappingBody {
    #[serde(rename = "match")]
    matched: MatchBody,
    target: TargetBody,
    #[serde(default)]
    confirm_platform_role: bool,
}

fn mapping_target(body: &TargetBody) -> Result<MappingTargetSpec, AdminError> {
    let role: Role = parsed(&body.role, "role")?;
    match (body.scope.as_str(), body.org_id, body.team_id) {
        ("platform", None, None) => Ok(MappingTargetSpec::Platform(role)),
        ("org", Some(org), None) => Ok(MappingTargetSpec::Org(org, role)),
        ("team", None, Some(team)) => Ok(MappingTargetSpec::Team(team, role)),
        _ => Err(AdminError::bad_request(
            "`target` needs `scope` platform, org (with `org_id`) or team (with `team_id`)",
        )),
    }
}

async fn create_mapping<Au: AdminAuthority, P: ProviderFlows>(
    State(st): ProviderState<Au, P>,
    caller: AdminCaller,
    idem: IdempotencyKey,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let idem = idem.require()?;
    let provider: IdentityProviderId = path_id(&id)?;
    let (parts, body) = req.into_parts();
    let body: MappingBody = json_body(&parts.headers, body).await?;
    let draft = MappingDraft {
        match_: match body.matched {
            MatchBody::Group { value } => MappingMatch::Group(value),
            MatchBody::ClaimValue { claim, value } => MappingMatch::ClaimValue { claim, value },
            MatchBody::ScimGroup { value } => MappingMatch::ScimGroup(value),
        },
        target: mapping_target(&body.target)?,
        confirm_platform_role: body.confirm_platform_role,
    };
    let id = st
        .service
        .create_mapping(&caller.actor, provider, draft, &idem)
        .await?;
    Ok(created(&id_reply(&id)))
}

async fn delete_mapping<Au: AdminAuthority, P: ProviderFlows>(
    State(st): ProviderState<Au, P>,
    caller: AdminCaller,
    Path((provider, mapping)): Path<(String, String)>,
) -> Result<Response, AdminError> {
    let provider: IdentityProviderId = path_id(&provider)?;
    let mapping: RoleMappingId = path_id(&mapping)?;
    st.service
        .delete_mapping(&caller.actor, provider, mapping)
        .await?;
    Ok(no_content())
}

async fn list_jwt_mappings<Au: AdminAuthority, P: ProviderFlows>(
    State(st): ProviderState<Au, P>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let provider: IdentityProviderId = query_param(&query, "provider_id")?
        .ok_or_else(|| AdminError::bad_request("`provider_id` is required"))?;
    let rows = st
        .service
        .list_jwt_key_mappings(&caller.actor, provider)
        .await?;
    Ok(page.reply(rows, |row| row.id.to_string(), jwt_mapping_json))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct JwtMappingBody {
    #[schema(value_type = String)]
    provider_id: IdentityProviderId,
    claim_name: String,
    claim_value: String,
    #[schema(value_type = String)]
    key_id: litellm_domain::ids::ApiKeyId,
}

async fn create_jwt_mapping<Au: AdminAuthority, P: ProviderFlows>(
    State(st): ProviderState<Au, P>,
    caller: AdminCaller,
    idem: IdempotencyKey,
    req: Request,
) -> Result<Response, AdminError> {
    let idem = idem.require()?;
    let (parts, body) = req.into_parts();
    let body: JwtMappingBody = json_body(&parts.headers, body).await?;
    let draft = JwtKeyMappingDraft {
        claim_name: body.claim_name,
        claim_value: body.claim_value,
        key_id: body.key_id,
    };
    let id = st
        .service
        .create_jwt_key_mapping(&caller.actor, body.provider_id, draft, &idem)
        .await?;
    Ok(created(&id_reply(&id)))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct JwtMappingPatchBody {
    claim_name: Option<String>,
    claim_value: Option<String>,
    #[schema(value_type = Option<String>)]
    key_id: Option<litellm_domain::ids::ApiKeyId>,
}

async fn update_jwt_mapping<Au: AdminAuthority, P: ProviderFlows>(
    State(st): ProviderState<Au, P>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let id: JwtKeyMappingId = path_id(&id)?;
    let (parts, body) = req.into_parts();
    let body: JwtMappingPatchBody = json_body(&parts.headers, body).await?;
    let patch = JwtKeyMappingPatch {
        claim_name: body.claim_name,
        claim_value: body.claim_value,
        key_id: body.key_id,
    };
    let version = st
        .service
        .update_jwt_key_mapping(&caller.actor, id, version, patch)
        .await?;
    Ok(ok(&version_reply(version)))
}

async fn delete_jwt_mapping<Au: AdminAuthority, P: ProviderFlows>(
    State(st): ProviderState<Au, P>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: JwtKeyMappingId = path_id(&id)?;
    st.service.delete_jwt_key_mapping(&caller.actor, id).await?;
    Ok(no_content())
}

async fn get_auth_settings<Au: AdminAuthority, P: ProviderFlows>(
    State(st): ProviderState<Au, P>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    let (settings, version) = st.service.auth_settings(&caller.actor).await?;
    let settings = serde_json::to_value(&settings).map_err(|e| AdminError::internal(&e))?;
    Ok(ok(&shape(&AuthSettingsReply { settings, version })))
}

async fn patch_auth_settings<Au: AdminAuthority, P: ProviderFlows>(
    State(st): ProviderState<Au, P>,
    caller: AdminCaller,
    if_match: IfMatch,
    req: Request,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let (parts, body) = req.into_parts();
    let patch: Value = json_body(&parts.headers, body).await?;
    let confirmed = parts
        .headers
        .get("x-confirm-lockout")
        .is_some_and(|v| v.as_bytes() == b"true");
    let lockout = LockoutCheck {
        client_ip: caller.ctx.client_ip,
        confirmed,
    };
    let version = st
        .service
        .patch_auth_settings(&caller.actor, version, &patch, Some(lockout))
        .await?;
    Ok(ok(&version_reply(version)))
}

async fn get_auth_policy<Au: AdminAuthority, P: ProviderFlows>(
    State(st): ProviderState<Au, P>,
    caller: AdminCaller,
    Path(org): Path<String>,
) -> Result<Response, AdminError> {
    let org: OrgId = path_id(&org)?;
    let policy = st.service.auth_policy(&caller.actor, org).await?;
    Ok(ok(&shape(&OrgAuthPolicyView {
        sso_enforced: policy.sso_enforced,
        allowed_providers: policy
            .allowed_providers
            .iter()
            .map(ToString::to_string)
            .collect(),
    })))
}

async fn put_auth_policy<Au: AdminAuthority, P: ProviderFlows>(
    State(st): ProviderState<Au, P>,
    caller: AdminCaller,
    Path(org): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let org: OrgId = path_id(&org)?;
    let (parts, body) = req.into_parts();
    let policy: OrgAuthPolicy = json_body(&parts.headers, body).await?;
    st.service
        .put_auth_policy(&caller.actor, org, policy)
        .await?;
    Ok(no_content())
}

pub fn scim_router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: ScimAdminFlows,
{
    Router::new()
        .route(
            "/admin/v1/identity-providers/{id}/scim-tokens",
            get(list_scim_tokens::<Au, S>).post(create_scim_token::<Au, S>),
        )
        .route(
            "/admin/v1/identity-providers/{id}/scim-tokens/{token_id}",
            delete(revoke_scim_token::<Au, S>),
        )
        .route(
            "/admin/v1/identity-providers/{id}/scim-tokens/{token_id}/rotate",
            post(rotate_scim_token::<Au, S>),
        )
        .route(
            "/admin/v1/identity-providers/{id}/scim-group-links",
            get(list_group_links::<Au, S>).post(create_group_link::<Au, S>),
        )
        .route(
            "/admin/v1/identity-providers/{id}/scim-group-links/{external_group}",
            get(get_group_link::<Au, S>)
                .put(update_group_link::<Au, S>)
                .delete(delete_group_link::<Au, S>),
        )
        .route(
            "/admin/v1/identity-providers/{id}/scim-guard",
            get(scim_guard::<Au, S>),
        )
        .route(
            "/admin/v1/identity-providers/{id}/scim-guard/approve",
            post(approve_scim_guard::<Au, S>),
        )
        .route(
            "/admin/v1/identity-providers/{id}/scim-guard/reset",
            post(reset_scim_guard::<Au, S>),
        )
        .with_state(state_group(auth, service, edge))
}

async fn list_scim_tokens<Au: AdminAuthority, S: ScimAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let provider: IdentityProviderId = path_id(&id)?;
    let tokens = st.service.list_tokens(&caller.actor, provider).await?;
    Ok(page.reply(
        tokens,
        |token| token.id.to_string(),
        |token| {
            shape(&ScimTokenView {
                id: token.id.to_string(),
                prefix: token.prefix.clone(),
                expires_at: token.expires_at.to_string(),
                allowed_cidrs: token
                    .allowed_cidrs
                    .as_ref()
                    .map(|cidrs| cidrs.iter().map(ToString::to_string).collect::<Vec<_>>()),
                revoked_at: token.revoked_at.map(|at| at.to_string()),
                last_used_at: token.last_used_at.map(|at| at.to_string()),
                created_by: shape(&token.created_by),
                created_at: token.created_at.to_string(),
            })
        },
    ))
}

#[derive(Deserialize, Default, utoipa::ToSchema)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct ScimTokenBody {
    ttl_seconds: Option<i64>,
    #[schema(value_type = Option<Vec<String>>)]
    allowed_cidrs: Option<Vec<ipnet::IpNet>>,
}

async fn create_scim_token<Au: AdminAuthority, S: ScimAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    idem: IdempotencyKey,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let idem = idem.require()?;
    let provider: IdentityProviderId = path_id(&id)?;
    let (parts, body) = req.into_parts();
    let body: ScimTokenBody = json_body(&parts.headers, body).await?;
    let request = TokenRequest {
        ttl: body.ttl_seconds.map(SignedDuration::from_secs),
        allowed_cidrs: body.allowed_cidrs,
        idempotency_key: Some(idem),
    };
    let issued = st
        .service
        .create_token(&caller.actor, provider, request)
        .await?;
    Ok(created(&scim_token_issued(&issued)))
}

async fn revoke_scim_token<Au: AdminAuthority, S: ScimAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path((provider, token)): Path<(String, String)>,
) -> Result<Response, AdminError> {
    let provider: IdentityProviderId = path_id(&provider)?;
    let token: ScimTokenId = path_id(&token)?;
    st.service
        .revoke_token(&caller.actor, provider, token)
        .await?;
    Ok(no_content())
}

async fn rotate_scim_token<Au: AdminAuthority, S: ScimAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    idem: IdempotencyKey,
    Path((provider, token)): Path<(String, String)>,
) -> Result<Response, AdminError> {
    let idem = idem.require()?;
    let provider: IdentityProviderId = path_id(&provider)?;
    let token: ScimTokenId = path_id(&token)?;
    let issued = st
        .service
        .rotate_token(&caller.actor, provider, token, idem)
        .await?;
    Ok(created(&scim_token_issued(&issued)))
}

fn group_link_json(link: &ScimGroupLink) -> Value {
    shape(&ScimGroupLinkView {
        external_group: link.external_group.clone(),
        team_id: link.team.to_string(),
        created_by: link.created_by.clone(),
        created_at: link.created_at.to_string(),
    })
}

async fn list_group_links<Au: AdminAuthority, S: ScimAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let provider: IdentityProviderId = path_id(&id)?;
    let links = st.service.list_group_links(&caller.actor, provider).await?;
    Ok(page.reply(links, |link| link.external_group.clone(), group_link_json))
}

async fn get_group_link<Au: AdminAuthority, S: ScimAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path((provider, external_group)): Path<(String, String)>,
) -> Result<Response, AdminError> {
    let provider: IdentityProviderId = path_id(&provider)?;
    let links = st.service.list_group_links(&caller.actor, provider).await?;
    links
        .iter()
        .find(|link| link.external_group == external_group)
        .map(|link| ok(&group_link_json(link)))
        .ok_or_else(AdminError::not_found)
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct CreateGroupLinkBody {
    external_group: String,
    #[schema(value_type = String)]
    team_id: TeamId,
}

async fn create_group_link<Au: AdminAuthority, S: ScimAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let provider: IdentityProviderId = path_id(&id)?;
    let (parts, body) = req.into_parts();
    let body: CreateGroupLinkBody = json_body(&parts.headers, body).await?;
    let link = st
        .service
        .create_group_link(&caller.actor, provider, &body.external_group, body.team_id)
        .await?;
    Ok(created(&group_link_json(&link)))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct UpdateGroupLinkBody {
    #[schema(value_type = String)]
    team_id: TeamId,
}

async fn update_group_link<Au: AdminAuthority, S: ScimAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path((provider, external_group)): Path<(String, String)>,
    req: Request,
) -> Result<Response, AdminError> {
    let provider: IdentityProviderId = path_id(&provider)?;
    let (parts, body) = req.into_parts();
    let body: UpdateGroupLinkBody = json_body(&parts.headers, body).await?;
    let link = st
        .service
        .update_group_link(&caller.actor, provider, &external_group, body.team_id)
        .await?;
    Ok(ok(&group_link_json(&link)))
}

async fn delete_group_link<Au: AdminAuthority, S: ScimAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path((provider, external_group)): Path<(String, String)>,
) -> Result<Response, AdminError> {
    let provider: IdentityProviderId = path_id(&provider)?;
    st.service
        .delete_group_link(&caller.actor, provider, &external_group)
        .await?;
    Ok(no_content())
}

async fn scim_guard<Au: AdminAuthority, S: ScimAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let provider: IdentityProviderId = path_id(&id)?;
    let guard = st.service.guard_state(&caller.actor, provider).await?;
    Ok(ok(&shape(&ScimGuardView {
        tripped_at: guard.tripped_at.map(|at| at.to_string()),
        approved_until: guard.approved_until.map(|at| at.to_string()),
        in_window: guard.in_window,
    })))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ApproveBody {
    #[schema(value_type = String, format = DateTime)]
    until: Timestamp,
}

async fn approve_scim_guard<Au: AdminAuthority, S: ScimAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let provider: IdentityProviderId = path_id(&id)?;
    let (parts, body) = req.into_parts();
    let body: ApproveBody = json_body(&parts.headers, body).await?;
    st.service
        .approve_guard(&caller.actor, provider, body.until)
        .await?;
    Ok(no_content())
}

async fn reset_scim_guard<Au: AdminAuthority, S: ScimAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let provider: IdentityProviderId = path_id(&id)?;
    st.service.reset_guard(&caller.actor, provider).await?;
    Ok(no_content())
}

pub fn domains_router<Au, D>(auth: Au, service: Arc<D>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    D: EmailDomainFlows,
{
    Router::new()
        .route(
            "/admin/v1/org-email-domains",
            get(list_claims::<Au, D>).post(open_claim::<Au, D>),
        )
        .route(
            "/admin/v1/org-email-domains/{id}/verify",
            post(verify_claim::<Au, D>),
        )
        .route(
            "/admin/v1/org-email-domains/{id}/approve",
            post(approve_claim::<Au, D>),
        )
        .route(
            "/admin/v1/org-email-domains/{id}/revoke",
            post(revoke_claim::<Au, D>),
        )
        .with_state(state_group(auth, service, edge))
}

fn claim_json(view: &ClaimView) -> Value {
    let claim = &view.claim;
    shape(&DomainClaimView {
        id: claim.id.to_string(),
        org_id: claim.org.to_string(),
        domain: claim.domain.clone(),
        status: claim.status.name().to_owned(),
        verified_at: claim.verified_at.map(|at| at.to_string()),
        last_checked_at: claim.last_checked_at.map(|at| at.to_string()),
        challenge: view.challenge.as_ref().map(|c| DomainChallengeView {
            txt_name: c.txt_name.clone(),
            txt_value: c.txt_value.expose().to_owned(),
        }),
    })
}

async fn list_claims<Au: AdminAuthority, D: EmailDomainFlows>(
    State(st): State<Group<Au, D>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let org: Option<OrgId> = query_param(&query, "org_id")?;
    let claims = st.service.list(&caller.actor, org).await?;
    Ok(page.reply(claims, |view| view.claim.id.to_string(), claim_json))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ClaimBody {
    #[schema(value_type = String)]
    org_id: OrgId,
    domain: String,
}

async fn open_claim<Au: AdminAuthority, D: EmailDomainFlows>(
    State(st): State<Group<Au, D>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: ClaimBody = json_body(&parts.headers, body).await?;
    let info = st
        .service
        .claim(&caller.actor, body.org_id, &body.domain)
        .await?;
    Ok(created(&shape(&DomainClaimOpened {
        id: info.id.to_string(),
        txt_name: info.txt_name,
        txt_value: info.txt_value.expose().to_owned(),
    })))
}

async fn verify_claim<Au: AdminAuthority, D: EmailDomainFlows>(
    State(st): State<Group<Au, D>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: EmailDomainClaimId = path_id(&id)?;
    let outcome = match st.service.verify_now(&caller.actor, id).await? {
        VerifyOutcome::Verified => "verified",
        VerifyOutcome::Unverified => "unverified",
    };
    Ok(ok(&shape(&DomainVerifyReply {
        outcome: outcome.to_owned(),
    })))
}

async fn approve_claim<Au: AdminAuthority, D: EmailDomainFlows>(
    State(st): State<Group<Au, D>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: EmailDomainClaimId = path_id(&id)?;
    st.service.approve(&caller.actor, id).await?;
    Ok(no_content())
}

async fn revoke_claim<Au: AdminAuthority, D: EmailDomainFlows>(
    State(st): State<Group<Au, D>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: EmailDomainClaimId = path_id(&id)?;
    st.service.revoke(&caller.actor, id).await?;
    Ok(no_content())
}

pub fn links_router<Au, I>(auth: Au, service: Arc<I>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    I: IdentityLinkFlows,
{
    Router::new()
        .route("/admin/v1/user-identities", get(list_links::<Au, I>))
        .route(
            "/admin/v1/user-identities/merge",
            post(merge_users::<Au, I>),
        )
        .route("/admin/v1/user-identities/{id}", delete(unlink::<Au, I>))
        .with_state(state_group(auth, service, edge))
}

fn link_json(row: &UserIdentityRow) -> Value {
    shape(&UserIdentityView {
        id: row.id.to_string(),
        user_id: row.user.to_string(),
        provider_id: row.provider.to_string(),
        provider_owner_org: row.provider_owner_org.map(|org| org.to_string()),
        subject: row.subject.clone(),
        channel: row.channel.name().to_owned(),
        linked_at: row.linked_at.to_string(),
        linked_by: row.linked_by.clone(),
        last_login_at: row.last_login_at.map(|at| at.to_string()),
    })
}

async fn list_links<Au: AdminAuthority, I: IdentityLinkFlows>(
    State(st): State<Group<Au, I>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let user: Option<UserId> = query_param(&query, "user_id")?;
    let org: Option<OrgId> = query_param(&query, "org_id")?;
    let rows = st.service.list(&caller.actor, user, org).await?;
    Ok(page.reply(rows, |row| row.id.to_string(), link_json))
}

async fn unlink<Au: AdminAuthority, I: IdentityLinkFlows>(
    State(st): State<Group<Au, I>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let id: UserIdentityId = path_id(&id)?;
    st.service.unlink(&caller.actor, id).await?;
    Ok(no_content())
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct MergeBody {
    #[schema(value_type = String)]
    from_user: UserId,
    #[schema(value_type = String)]
    into_user: UserId,
}

async fn merge_users<Au: AdminAuthority, I: IdentityLinkFlows>(
    State(st): State<Group<Au, I>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: MergeBody = json_body(&parts.headers, body).await?;
    let report = st
        .service
        .merge(&caller.actor, body.from_user, body.into_user)
        .await?;
    Ok(ok(&shape(&UserMergeReply {
        identities: report.identities,
        invitations_voided: report.invitations_voided,
        memberships_moved: report.memberships_moved,
        memberships_dropped: report.memberships_dropped,
        keys: report.keys,
    })))
}

pub fn sessions_router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: SessionAdminFlows,
{
    Router::new()
        .route("/admin/v1/sessions", get(list_sessions::<Au, S>))
        .route("/admin/v1/sessions/{id}", delete(revoke_session::<Au, S>))
        .with_state(state_group(auth, service, edge))
}

/// The user a request means: its own, or the one named by `?user=`.
fn target_user(actor: &Actor, query: &Option<String>) -> Result<UserId, AdminError> {
    let named = crate::session::form_pairs(query.as_deref().unwrap_or("").as_bytes());
    match crate::session::only(&named, "user") {
        None | Some("me") => own_user(actor).ok_or_else(|| {
            AdminError::bad_request("the caller is not a user; name one with `user`")
        }),
        Some(raw) => parsed(raw, "user"),
    }
}

/// The user behind the caller, when there is one.
pub(crate) fn own_user(actor: &Actor) -> Option<UserId> {
    match &actor.subject.caller {
        Caller::Session { user } => Some(*user),
        Caller::Key { owner_user, .. } => *owner_user,
        Caller::External { user, .. } => *user,
        Caller::MasterKey => None,
    }
}

async fn list_sessions<Au: AdminAuthority, S: SessionAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let user = target_user(&caller.actor, &query)?;
    let sessions = st.service.list(&caller.actor, user).await?;
    Ok(page.reply(
        sessions,
        |session| session.id(),
        |session| {
            shape(&SessionView {
                id: session.id(),
                provider_id: session.provider_id.map(|provider| provider.to_string()),
                created_at: session.created_at.to_string(),
                last_seen_at: session.last_seen_at.to_string(),
                absolute_expires_at: session.absolute_expires_at.to_string(),
                client_ip: session.client_ip.to_string(),
            })
        },
    ))
}

async fn revoke_session<Au: AdminAuthority, S: SessionAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service.revoke(&caller.actor, &id).await?;
    Ok(no_content())
}

/// An identity provider as listed and shown; its credentials are ids, never secrets.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct IdentityProviderView {
    pub id: String,
    pub owner_org: Option<String>,
    pub name: String,
    pub kind: String,
    pub enabled: bool,
    pub mode: String,
    #[schema(value_type = Object)]
    pub config: Value,
    pub credential_id: Option<String>,
    pub aux_credential_id: Option<String>,
    pub max_role: String,
    pub role_sync: String,
    pub jit_enabled: bool,
    pub version: u64,
}

/// What a role mapping matches: `type` is `group`, `claim_value` (with `claim`) or `scim_group`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct MappingMatchView {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub claim: Option<String>,
    pub value: String,
}

/// Where a role mapping grants: `scope` is `platform`, `org` or `team`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct MappingTargetView {
    pub scope: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub team_id: Option<String>,
    pub role: String,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct RoleMappingView {
    pub id: String,
    pub provider_id: String,
    #[serde(rename = "match")]
    pub matched: MappingMatchView,
    pub target: MappingTargetView,
    pub confirm_platform_role: bool,
    pub created_by_user: Option<String>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct JwtKeyMappingView {
    pub id: String,
    pub provider_id: String,
    pub claim_name: String,
    pub claim_value: String,
    pub key_id: String,
    pub created_by: String,
    pub version: u64,
}

/// The platform authentication settings (the `AuthSettings` JSON) and their version.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct AuthSettingsReply {
    #[schema(value_type = Object)]
    pub settings: Value,
    pub version: u64,
}

/// `PUT /admin/v1/organizations/{id}/auth-policy`: the organization's login policy.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct OrgAuthPolicyView {
    pub sso_enforced: bool,
    pub allowed_providers: Vec<String>,
}

/// The request body of the same route; both members default (the open policy).
#[derive(serde::Deserialize, utoipa::ToSchema)]
pub struct OrgAuthPolicyBody {
    pub sso_enforced: Option<bool>,
    pub allowed_providers: Option<Vec<String>>,
}

/// A SCIM token as listed: its prefix, never the secret.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ScimTokenView {
    pub id: String,
    pub prefix: String,
    pub expires_at: String,
    pub allowed_cidrs: Option<Vec<String>>,
    pub revoked_at: Option<String>,
    pub last_used_at: Option<String>,
    #[schema(value_type = String)]
    pub created_by: Value,
    pub created_at: String,
}

/// A SCIM token issued by this call; `token` is shown here and never again.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ScimTokenIssued {
    pub id: String,
    pub token: String,
    pub prefix: String,
    pub expires_at: String,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ScimGroupLinkView {
    pub external_group: String,
    pub team_id: String,
    pub created_by: String,
    pub created_at: String,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ScimGuardView {
    pub tripped_at: Option<String>,
    pub approved_until: Option<String>,
    pub in_window: u64,
}

/// The TXT record that proves control of a domain.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct DomainChallengeView {
    pub txt_name: String,
    pub txt_value: String,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct DomainClaimView {
    pub id: String,
    pub org_id: String,
    pub domain: String,
    pub status: String,
    pub verified_at: Option<String>,
    pub last_checked_at: Option<String>,
    pub challenge: Option<DomainChallengeView>,
}

/// A claim opened by this call, with its challenge.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct DomainClaimOpened {
    pub id: String,
    pub txt_name: String,
    pub txt_value: String,
}

/// `outcome` is `verified` or `unverified`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct DomainVerifyReply {
    pub outcome: String,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct UserIdentityView {
    pub id: String,
    pub user_id: String,
    pub provider_id: String,
    pub provider_owner_org: Option<String>,
    pub subject: String,
    pub channel: String,
    pub linked_at: String,
    pub linked_by: String,
    pub last_login_at: Option<String>,
}

/// What a user merge moved.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct UserMergeReply {
    pub identities: u64,
    pub invitations_voided: u64,
    pub memberships_moved: u64,
    pub memberships_dropped: u64,
    pub keys: u64,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct SessionView {
    pub id: String,
    pub provider_id: Option<String>,
    pub created_at: String,
    pub last_seen_at: String,
    pub absolute_expires_at: String,
    pub client_ip: String,
}

fn scim_token_issued(issued: &litellm_app::identity::scim::IssuedScimToken) -> Value {
    shape(&ScimTokenIssued {
        id: issued.id.to_string(),
        token: issued.secret.expose().to_owned(),
        prefix: issued.prefix.clone(),
        expires_at: issued.expires_at.to_string(),
    })
}
