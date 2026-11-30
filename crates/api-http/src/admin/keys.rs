//! `/admin/v1/keys` (design §8.11.3; plan P10 Task 13): issue, rotate, claim, revoke, block and
//! unblock. Issuing, rotating and claiming must carry `Idempotency-Key`; the secret is in the one
//! response of the call that made it and never again (a retry is 409 `secret_already_issued`).

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::post;
use ipnet::IpNet;
use litellm_app::admin::keys::{KeyFlows, KeyRequest, OwnerRef};
use litellm_domain::authz::{Caller, KeyScope};
use litellm_domain::ids::{ApiKeyId, ProjectId, ServiceAccountId, TeamId, UserId};
use litellm_domain::limits::LimitPolicy;
use serde::Deserialize;
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IdempotencyKey, json_body};
use super::{created, no_content, parsed, path_id};
use crate::session::PublicEdge;
use jiff::Timestamp;

pub fn router<Au, K>(auth: Au, service: Arc<K>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    K: KeyFlows,
{
    Router::new()
        .route("/admin/v1/keys", post(create::<Au, K>))
        .route("/admin/v1/keys/{id}/rotate", post(rotate::<Au, K>))
        .route("/admin/v1/keys/{id}/claim", post(claim::<Au, K>))
        .route("/admin/v1/keys/{id}/revoke", post(revoke::<Au, K>))
        .route("/admin/v1/keys/{id}/block", post(block::<Au, K>))
        .route("/admin/v1/keys/{id}/unblock", post(unblock::<Au, K>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Owner {
    user_id: Option<String>,
    service_account_id: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateBody {
    team_id: String,
    #[serde(default)]
    project_id: Option<String>,
    /// Absent: the caller's own user.
    #[serde(default)]
    owner: Option<Owner>,
    name: String,
    scopes: Vec<String>,
    #[serde(default)]
    allowed_models: Vec<String>,
    #[serde(default)]
    allowed_prompts: Vec<String>,
    #[serde(default)]
    allowed_search_tools: Vec<String>,
    #[serde(default)]
    policies: Vec<String>,
    #[serde(default)]
    allowed_tags: Vec<String>,
    #[serde(default)]
    default_tags: Vec<String>,
    #[serde(default)]
    limit_policy: Option<LimitPolicy>,
    #[serde(default)]
    expires_at: Option<Timestamp>,
    #[serde(default)]
    rotation_interval_seconds: Option<u64>,
    #[serde(default)]
    allowed_cidrs: Option<Vec<IpNet>>,
    #[serde(default)]
    allowed_routes: Option<Vec<String>>,
}

fn caller_user(caller: &AdminCaller) -> Result<UserId, AdminError> {
    match caller.actor.subject.caller {
        Caller::Session { user }
        | Caller::Key {
            owner_user: Some(user),
            ..
        }
        | Caller::External {
            user: Some(user), ..
        } => Ok(user),
        _ => Err(AdminError::bad_request(
            "`owner` is required: the caller has no user of its own",
        )),
    }
}

fn request_of(body: CreateBody, caller: &AdminCaller) -> Result<KeyRequest, AdminError> {
    let owner = match body.owner {
        None => OwnerRef::User(caller_user(caller)?),
        Some(Owner {
            user_id: Some(user),
            service_account_id: None,
        }) => OwnerRef::User(parsed::<UserId>(&user, "owner.user_id")?),
        Some(Owner {
            user_id: None,
            service_account_id: Some(sa),
        }) => {
            OwnerRef::ServiceAccount(parsed::<ServiceAccountId>(&sa, "owner.service_account_id")?)
        }
        Some(_) => {
            return Err(AdminError::bad_request(
                "`owner` names exactly one of `user_id` and `service_account_id`",
            ));
        }
    };
    let scopes = body
        .scopes
        .iter()
        .map(|s| parsed::<KeyScope>(s, "scopes"))
        .collect::<Result<BTreeSet<_>, _>>()?;
    Ok(KeyRequest {
        team: parsed::<TeamId>(&body.team_id, "team_id")?,
        project: body
            .project_id
            .as_deref()
            .map(|p| parsed::<ProjectId>(p, "project_id"))
            .transpose()?,
        owner,
        name: body.name,
        scopes,
        allowed_models: body.allowed_models,
        allowed_prompts: body.allowed_prompts,
        allowed_search_tools: body.allowed_search_tools,
        policies: body.policies,
        allowed_tags: body.allowed_tags,
        default_tags: body.default_tags,
        limit_policy: body.limit_policy,
        expires_at: body.expires_at,
        rotation_interval: body.rotation_interval_seconds.map(Duration::from_secs),
        allowed_cidrs: body.allowed_cidrs,
        allowed_routes: body.allowed_routes,
    })
}

fn issued(key: ApiKeyId, secret: &str) -> Response {
    created(&json!({"key_id": key, "secret": secret}))
}

async fn create<Au: AdminAuthority, K: KeyFlows>(
    State(st): State<Group<Au, K>>,
    caller: AdminCaller,
    idem: IdempotencyKey,
    req: Request,
) -> Result<Response, AdminError> {
    let idem = idem.require()?;
    let (parts, body) = req.into_parts();
    let raw: Value = json_body(&parts.headers, body).await?;
    let parsed_body: CreateBody = serde_json::from_value(raw.clone())
        .map_err(|_| AdminError::bad_request("the body is not a valid request"))?;
    let request = request_of(parsed_body, &caller)?;
    let made = st
        .service
        .create(&caller.actor, request, &idem, &raw)
        .await?;
    Ok(issued(made.key, made.secret.expose()))
}

/// The body of rotate and claim is an empty JSON object, or none at all.
async fn empty_body(req: Request) -> Result<Value, AdminError> {
    let (parts, body) = req.into_parts();
    let bytes = axum::body::to_bytes(body, 1024)
        .await
        .map_err(|_| AdminError::bad_request("the body is too large"))?;
    if bytes.is_empty() {
        return Ok(json!({}));
    }
    let value: Value = json_body(&parts.headers, axum::body::Body::from(bytes)).await?;
    if value.as_object().is_some_and(|o| o.is_empty()) {
        Ok(value)
    } else {
        Err(AdminError::bad_request("the body must be empty"))
    }
}

async fn rotate<Au: AdminAuthority, K: KeyFlows>(
    State(st): State<Group<Au, K>>,
    caller: AdminCaller,
    idem: IdempotencyKey,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let idem = idem.require()?;
    let key: ApiKeyId = path_id(&id)?;
    let body = empty_body(req).await?;
    let made = st.service.rotate(&caller.actor, key, &idem, &body).await?;
    Ok(issued(made.key, made.secret.expose()))
}

async fn claim<Au: AdminAuthority, K: KeyFlows>(
    State(st): State<Group<Au, K>>,
    caller: AdminCaller,
    idem: IdempotencyKey,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let idem = idem.require()?;
    let key: ApiKeyId = path_id(&id)?;
    let body = empty_body(req).await?;
    let made = st.service.claim(&caller.actor, key, &idem, &body).await?;
    Ok(issued(made.key, made.secret.expose()))
}

async fn revoke<Au: AdminAuthority, K: KeyFlows>(
    State(st): State<Group<Au, K>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service.revoke(&caller.actor, path_id(&id)?).await?;
    Ok(no_content())
}

async fn block<Au: AdminAuthority, K: KeyFlows>(
    State(st): State<Group<Au, K>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service.block(&caller.actor, path_id(&id)?).await?;
    Ok(no_content())
}

async fn unblock<Au: AdminAuthority, K: KeyFlows>(
    State(st): State<Group<Au, K>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service.unblock(&caller.actor, path_id(&id)?).await?;
    Ok(no_content())
}
