//! `/admin/v1/model-groups` (design §8.11.4; plan P10 Task 17): groups of one owner, listed,
//! created, edited, hidden from or shown in the hub, given aliases and deleted. The fallback
//! chains and policies of a group are in `routing`.

use std::str::FromStr;
use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{get, put};
use http::HeaderValue;
use litellm_app::admin::models::{GroupDraft, GroupPatch, GroupRecord, ModelInfo, ModelsFlows};
use litellm_domain::admission::models::{ModelGroupKind, WildcardPolicy};
use litellm_domain::admission::priority::GroupAdmission;
use litellm_domain::ids::{ModelGroupId, OrgId};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IfMatch, Page, json_body};
use super::{created, no_content, ok, parsed, path_id};
use crate::session::PublicEdge;

pub fn router<Au, M>(auth: Au, service: Arc<M>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    M: ModelsFlows,
{
    Router::new()
        .route(
            "/admin/v1/model-groups",
            get(list::<Au, M>).post(create::<Au, M>),
        )
        .route(
            "/admin/v1/model-groups/{id}",
            get(read::<Au, M>)
                .patch(update::<Au, M>)
                .delete(remove::<Au, M>),
        )
        .route(
            "/admin/v1/model-groups/{id}/visibility",
            put(set_visibility::<Au, M>),
        )
        .route(
            "/admin/v1/model-groups/{id}/aliases",
            put(set_aliases::<Au, M>),
        )
        .route("/admin/v1/meta/providers", get(providers::<Au, M>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

/// Sets `ETag` to the quoted version, as every versioned resource does.
pub(crate) fn with_etag(mut resp: Response, version: u64) -> Response {
    if let Ok(etag) = HeaderValue::from_str(&format!("\"{version}\"")) {
        resp.headers_mut().insert(http::header::ETAG, etag);
    }
    resp
}

/// A body field that is a typed document: a value that does not fit is a bad request that names
/// the field.
pub(crate) fn typed<T: DeserializeOwned>(value: Value, field: &str) -> Result<T, AdminError> {
    serde_json::from_value(value).map_err(|e| AdminError::bad_request(&format!("`{field}`: {e}")))
}

/// The catalog's price and capability fields of a group (what the legacy `/v2/model/info`
/// listed), or null when the group names no single priced model.
fn info_json(info: Option<&ModelInfo>) -> Value {
    info.map_or(Value::Null, |i| {
        json!({
            "mode": i.mode,
            "input_cost_per_token": i.input_cost_per_token,
            "output_cost_per_token": i.output_cost_per_token,
            "max_input_tokens": i.max_input_tokens,
            "max_output_tokens": i.max_output_tokens,
            "supports": i.supports,
            "deprecation_date": i.deprecation_date,
        })
    })
}

pub(crate) fn group_json(group: &GroupRecord, info: Option<&ModelInfo>) -> Value {
    json!({
        "info": info_json(info),
        "id": group.id,
        "owner_org_id": group.owner_org,
        "name": group.name,
        "aliases": group.aliases,
        "kind": group.kind.name(),
        "visibility": if group.public { "public" } else { "private" },
        "admission": group.admission,
        "wildcard": group.wildcard,
        "routing_policy": group.routing,
        "cache_policy": group.cache,
        "version": group.version,
    })
}

fn visibility(raw: &str) -> Result<bool, AdminError> {
    match raw {
        "public" => Ok(true),
        "private" => Ok(false),
        _ => Err(AdminError::bad_request(
            "`visibility` is `public` or `private`",
        )),
    }
}

fn kind(raw: &str) -> Result<ModelGroupKind, AdminError> {
    ModelGroupKind::from_str(raw)
        .map_err(|_| AdminError::bad_request("`kind` is `exact` or `wildcard`"))
}

async fn list<Au: AdminAuthority, M: ModelsFlows>(
    State(st): State<Group<Au, M>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let after = page
        .cursor
        .as_deref()
        .map(|c| parsed::<ModelGroupId>(c, "cursor"))
        .transpose()?;
    let limit = u32::try_from(page.limit + 1).unwrap_or(u32::MAX);
    let mut rows = st.service.list_groups(&caller.actor, after, limit).await?;
    let more = rows.len() > page.limit;
    rows.truncate(page.limit);
    let mut items = Vec::with_capacity(rows.len());
    for group in &rows {
        let info = st.service.group_info(group).await?;
        items.push(group_json(group, info.as_ref()));
    }
    let next_cursor = if more {
        rows.last().map(|g| g.id.to_string())
    } else {
        None
    };
    Ok(ok(&json!({
        "items": items,
        "next_cursor": next_cursor,
    })))
}

async fn read<Au: AdminAuthority, M: ModelsFlows>(
    State(st): State<Group<Au, M>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let group = st.service.get_group(&caller.actor, path_id(&id)?).await?;
    let info = st.service.group_info(&group).await?;
    Ok(with_etag(
        ok(&group_json(&group, info.as_ref())),
        group.version,
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateBody {
    /// Absent: a global group (the platform's).
    owner_org_id: Option<String>,
    name: String,
    #[serde(default)]
    aliases: Vec<String>,
    kind: Option<String>,
    #[serde(default)]
    admission: Value,
    wildcard: Option<Value>,
    visibility: Option<String>,
}

async fn create<Au: AdminAuthority, M: ModelsFlows>(
    State(st): State<Group<Au, M>>,
    caller: AdminCaller,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: CreateBody = json_body(&parts.headers, body).await?;
    let admission = if body.admission.is_null() {
        GroupAdmission::default()
    } else {
        typed::<GroupAdmission>(body.admission, "admission")?
    };
    let draft = GroupDraft {
        owner_org: body
            .owner_org_id
            .as_deref()
            .map(|o| parsed::<OrgId>(o, "owner_org_id"))
            .transpose()?,
        name: body.name,
        aliases: body.aliases,
        kind: body
            .kind
            .as_deref()
            .map(kind)
            .transpose()?
            .unwrap_or(ModelGroupKind::Exact),
        admission,
        wildcard: body
            .wildcard
            .map(|w| typed::<WildcardPolicy>(w, "wildcard"))
            .transpose()?,
        public: body
            .visibility
            .as_deref()
            .map(visibility)
            .transpose()?
            .unwrap_or(false),
    };
    let group = st.service.create_group(&caller.actor, draft).await?;
    let mut resp = with_etag(created(&group_json(&group, None)), group.version);
    if let Ok(location) = HeaderValue::from_str(&format!("/admin/v1/model-groups/{}", group.id)) {
        resp.headers_mut().insert(http::header::LOCATION, location);
    }
    Ok(resp)
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct PatchBody {
    name: Option<String>,
    aliases: Option<Vec<String>>,
    kind: Option<String>,
    visibility: Option<String>,
    admission: Option<Value>,
    wildcard: Option<Value>,
}

impl PatchBody {
    fn into_patch(self) -> Result<GroupPatch, AdminError> {
        Ok(GroupPatch {
            name: self.name,
            aliases: self.aliases,
            kind: self.kind.as_deref().map(kind).transpose()?,
            public: self.visibility.as_deref().map(visibility).transpose()?,
            admission: self
                .admission
                .map(|a| typed::<GroupAdmission>(a, "admission"))
                .transpose()?,
            wildcard: self
                .wildcard
                .map(|w| typed::<WildcardPolicy>(w, "wildcard"))
                .transpose()?,
        })
    }
}

async fn apply<Au: AdminAuthority, M: ModelsFlows>(
    st: &Group<Au, M>,
    caller: &AdminCaller,
    id: &str,
    if_match: IfMatch,
    patch: GroupPatch,
) -> Result<Response, AdminError> {
    let version = if_match.require()?;
    let group = st
        .service
        .update_group(&caller.actor, path_id(id)?, version, patch)
        .await?;
    Ok(with_etag(ok(&group_json(&group, None)), group.version))
}

async fn update<Au: AdminAuthority, M: ModelsFlows>(
    State(st): State<Group<Au, M>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let patch: PatchBody = json_body(&parts.headers, body).await?;
    apply(&st, &caller, &id, if_match, patch.into_patch()?).await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VisibilityBody {
    visibility: String,
}

async fn set_visibility<Au: AdminAuthority, M: ModelsFlows>(
    State(st): State<Group<Au, M>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: VisibilityBody = json_body(&parts.headers, body).await?;
    let patch = GroupPatch {
        public: Some(visibility(&body.visibility)?),
        ..GroupPatch::default()
    };
    apply(&st, &caller, &id, if_match, patch).await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AliasesBody {
    aliases: Vec<String>,
}

async fn set_aliases<Au: AdminAuthority, M: ModelsFlows>(
    State(st): State<Group<Au, M>>,
    caller: AdminCaller,
    if_match: IfMatch,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: AliasesBody = json_body(&parts.headers, body).await?;
    let patch = GroupPatch {
        aliases: Some(body.aliases),
        ..GroupPatch::default()
    };
    apply(&st, &caller, &id, if_match, patch).await
}

async fn remove<Au: AdminAuthority, M: ModelsFlows>(
    State(st): State<Group<Au, M>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service
        .delete_group(&caller.actor, path_id(&id)?)
        .await?;
    Ok(no_content())
}

/// The providers of the gateway with the names that stand for each: an alias is listed under its
/// provider, never as an adapter of its own.
async fn providers<Au: AdminAuthority, M: ModelsFlows>(
    State(st): State<Group<Au, M>>,
    _caller: AdminCaller,
) -> Result<Response, AdminError> {
    Ok(ok(&json!({
        "providers": st
            .service
            .providers()
            .iter()
            .map(|p| json!({"id": p.id, "aliases": p.aliases}))
            .collect::<Vec<_>>(),
    })))
}
