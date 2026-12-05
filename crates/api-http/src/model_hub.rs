//! The public model catalog (design §8.23.17): `GET /public/model_hub` and
//! `GET /public/model_hub/info`. Neither needs authentication; both are limited per client address
//! and answer `404` while the hub settings keep the catalog off, so a gateway that does not publish
//! one is indistinguishable from one without the route. A group shows its name, the providers of
//! its enabled deployments and its latest probe status; the application layer never hands over an
//! endpoint, credential, price or limit, so none can leak through here.

use std::sync::Arc;

use axum::Router;
use axum::extract::State;
use axum::response::Response;
use axum::routing::get;
use http::header::CACHE_CONTROL;
use http::request::Parts;
use http::{HeaderValue, StatusCode};
use litellm_app::admin::model_hub::{
    Facet, HubError, HubPage, HubQuery, PAGE_SIZE_DEFAULT, PAGE_SIZE_MAX, PublicGroup,
    PublicModelHubFlows, SortField, SortKey,
};
use serde::Serialize;

use crate::admin::shape;
use crate::mcp::public::{IpLimiter, admit_public};
use crate::session::{PublicEdge, error_reply, form_pairs, json_reply, only};

/// How long a shared cache may keep a catalog answer: short, so that taking a group off the
/// catalog reaches readers soon.
const CATALOG_MAX_AGE: &str = "public, max-age=30";

/// The latest probe of a group.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ModelHubHealthView {
    pub status: String,
    /// RFC 3339.
    pub checked_at: String,
}

/// A model group of the public catalog.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ModelHubGroupView {
    pub model_group: String,
    pub providers: Vec<String>,
    /// The modes of the models the group serves, from the price catalog.
    pub modes: Vec<String>,
    /// The capabilities of those models (`function_calling`, `vision`, ...), from the catalog.
    pub features: Vec<String>,
    pub health: Option<ModelHubHealthView>,
}

/// The public catalog: the global model groups marked public.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ModelHubReply {
    pub items: Vec<ModelHubGroupView>,
}

/// The hub's introduction and links.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ModelHubInfoReply {
    pub introduction: Option<String>,
    pub useful_links: Vec<String>,
}

pub(crate) struct HubState<S> {
    pub(crate) service: Arc<S>,
    pub(crate) limiter: Arc<IpLimiter>,
    pub(crate) edge: PublicEdge,
}

impl<S> Clone for HubState<S> {
    fn clone(&self) -> Self {
        HubState {
            service: Arc::clone(&self.service),
            limiter: Arc::clone(&self.limiter),
            edge: self.edge.clone(),
        }
    }
}

pub fn router<S: PublicModelHubFlows>(
    service: Arc<S>,
    limiter: Arc<IpLimiter>,
    edge: PublicEdge,
) -> Router {
    Router::new()
        .route("/public/model_hub", get(catalog::<S>))
        .route("/public/model_hub/info", get(info::<S>))
        .route("/public/v1/model_hub", get(v1_list::<S>))
        .route("/public/v1/model_hub/{facet}", get(v1_facet::<S>))
        .route("/public/agent_hub", get(agent_hub::<S>))
        .with_state(HubState {
            service,
            limiter,
            edge,
        })
}

fn group_view(group: PublicGroup) -> ModelHubGroupView {
    ModelHubGroupView {
        model_group: group.name,
        providers: group.providers,
        modes: group.modes,
        features: group.features,
        health: group.health.map(|health| ModelHubHealthView {
            status: health.status,
            checked_at: health.checked_at.to_string(),
        }),
    }
}

pub(crate) fn failure(error: HubError) -> Response {
    match error {
        HubError::Disabled => error_reply(StatusCode::NOT_FOUND, "not_found"),
        HubError::Unavailable => {
            error_reply(StatusCode::SERVICE_UNAVAILABLE, "service_unavailable")
        }
    }
}

pub(crate) fn cacheable(mut reply: Response) -> Response {
    reply
        .headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static(CATALOG_MAX_AGE));
    reply
}

#[utoipa::path(get, path = "/public/model_hub", tag = "console", operation_id = "public_model_hub", responses((status = 200, body = ModelHubReply), (status = 404, body = crate::session::CodeReply), (status = 429, body = crate::session::CodeReply), (status = 503, body = crate::session::CodeReply)))]
async fn catalog<S: PublicModelHubFlows>(State(st): State<HubState<S>>, parts: Parts) -> Response {
    if let Err(refused) = admit_public(&parts, &st.edge, &st.limiter) {
        return *refused;
    }
    match st.service.groups().await {
        Ok(groups) => cacheable(json_reply(
            StatusCode::OK,
            &shape(&ModelHubReply {
                items: groups.into_iter().map(group_view).collect(),
            }),
        )),
        Err(error) => failure(error),
    }
}

#[utoipa::path(get, path = "/public/model_hub/info", tag = "console", operation_id = "public_model_hub_info", responses((status = 200, body = ModelHubInfoReply), (status = 404, body = crate::session::CodeReply), (status = 429, body = crate::session::CodeReply), (status = 503, body = crate::session::CodeReply)))]
async fn info<S: PublicModelHubFlows>(State(st): State<HubState<S>>, parts: Parts) -> Response {
    if let Err(refused) = admit_public(&parts, &st.edge, &st.limiter) {
        return *refused;
    }
    match st.service.info().await {
        Ok(info) => cacheable(json_reply(
            StatusCode::OK,
            &shape(&ModelHubInfoReply {
                introduction: info.introduction,
                useful_links: info.useful_links,
            }),
        )),
        Err(error) => failure(error),
    }
}

// ---- `/public/v1/model_hub`, its facets and `/public/agent_hub`.

/// The query names the list accepts; a name outside it is refused, since a silently ignored
/// filter would return more than the caller asked to see.
const LIST_PARAMS: [&str; 9] = [
    "page",
    "page_size",
    "sort",
    "search",
    "filter[providers]",
    "filter[providers][in]",
    "filter[mode]",
    "filter[mode][in]",
    "filter[features][in]",
];
const FACET_PARAMS: [&str; 8] = [
    "page",
    "page_size",
    "search",
    "filter[providers]",
    "filter[providers][in]",
    "filter[mode]",
    "filter[mode][in]",
    "filter[features][in]",
];
const SORT_FIELDS: [&str; 4] = ["model_group", "providers", "mode", "features"];
/// The most values one `[in]` filter carries and the longest search text.
const MAX_FILTER_VALUES: usize = 20;
const MAX_SEARCH_CHARS: usize = 200;

/// An RFC 9457 problem, the error shape of `/public/v1`.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ProblemReply {
    #[serde(rename = "type")]
    pub kind: String,
    pub title: String,
    pub status: u16,
    pub detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allowed: Option<Vec<String>>,
}

fn problem(
    status: StatusCode,
    slug: &str,
    title: &str,
    detail: String,
    allowed: Option<&[&str]>,
) -> Response {
    let body = ProblemReply {
        kind: format!("urn:litellm:error:{slug}"),
        title: title.to_owned(),
        status: status.as_u16(),
        detail,
        allowed: allowed.map(|names| names.iter().map(|n| (*n).to_owned()).collect()),
    };
    let mut reply = json_reply(status, &shape(&body));
    reply.headers_mut().insert(
        http::header::CONTENT_TYPE,
        HeaderValue::from_static("application/problem+json"),
    );
    reply
}

fn invalid(detail: String) -> Response {
    problem(
        StatusCode::BAD_REQUEST,
        "invalid-query-parameter",
        "Invalid query parameter",
        detail,
        None,
    )
}

/// A whole number of at least 1.
fn positive(name: &str, raw: &str) -> Result<u64, Box<Response>> {
    raw.parse::<u64>().ok().filter(|n| *n >= 1).ok_or_else(|| {
        Box::new(invalid(format!(
            "'{name}' must be a whole number of at least 1."
        )))
    })
}

fn sort_keys(raw: &str) -> Result<Vec<SortKey>, Box<Response>> {
    let mut keys: Vec<SortKey> = Vec::new();
    let mut seen: Vec<&str> = Vec::new();
    for segment in raw.split(',').map(str::trim) {
        let (name, descending) = segment
            .strip_prefix('-')
            .map_or((segment, false), |rest| (rest, true));
        let field = match name {
            "model_group" => SortField::ModelGroup,
            "providers" => SortField::Providers,
            "mode" => SortField::Mode,
            "features" => SortField::Features,
            _ => {
                return Err(Box::new(problem(
                    StatusCode::BAD_REQUEST,
                    "invalid-sort-field",
                    "Invalid sort field",
                    "Cannot sort model groups by that field.".to_owned(),
                    Some(&SORT_FIELDS),
                )));
            }
        };
        if seen.contains(&name) {
            return Err(Box::new(problem(
                StatusCode::BAD_REQUEST,
                "duplicate-sort-field",
                "Duplicate sort field",
                "A sort field may be named once.".to_owned(),
                Some(&SORT_FIELDS),
            )));
        }
        seen.push(name);
        keys.push(SortKey { field, descending });
    }
    Ok(keys)
}

/// The request in `raw` as a [`HubQuery`], or the problem that says why it is none.
fn hub_query(raw: Option<&str>, allowed: &[&str]) -> Result<HubQuery, Box<Response>> {
    let pairs = form_pairs(raw.unwrap_or("").as_bytes());
    let unknown: Vec<&str> = pairs
        .iter()
        .map(|(name, _)| name.as_str())
        .filter(|name| !allowed.contains(name))
        .collect();
    if !unknown.is_empty() {
        return Err(Box::new(problem(
            StatusCode::BAD_REQUEST,
            "unknown-query-parameter",
            "Unknown query parameter",
            format!("Unrecognized query parameter(s): {}.", unknown.join(", ")),
            Some(allowed),
        )));
    }
    if let Some((name, _)) = pairs
        .iter()
        .find(|(name, _)| pairs.iter().filter(|(other, _)| other == name).count() > 1)
    {
        return Err(Box::new(problem(
            StatusCode::BAD_REQUEST,
            "duplicate-query-parameter",
            "Duplicate query parameter",
            format!("'{name}' may appear once."),
            None,
        )));
    }
    let value = |name: &str| only(&pairs, name);
    let page = value("page").map_or(Ok(1), |raw| positive("page", raw))?;
    let page_size =
        value("page_size").map_or(Ok(PAGE_SIZE_DEFAULT), |raw| positive("page_size", raw))?;
    if page_size > PAGE_SIZE_MAX {
        return Err(Box::new(invalid(format!(
            "'page_size' must be at most {PAGE_SIZE_MAX}."
        ))));
    }
    let sort = match value("sort") {
        Some(raw) => sort_keys(raw)?,
        None => vec![SortKey {
            field: SortField::ModelGroup,
            descending: false,
        }],
    };
    let search = value("search").map(str::to_owned);
    if search
        .as_ref()
        .is_some_and(|s| s.chars().count() > MAX_SEARCH_CHARS)
    {
        return Err(Box::new(invalid(format!(
            "'search' is at most {MAX_SEARCH_CHARS} characters."
        ))));
    }
    // `filter[x]` is one value (`eq`), `filter[x][in]` a comma separated list; both add to one set.
    let filter = |name: &str, with_eq: bool| -> Result<Vec<String>, Box<Response>> {
        let mut values: Vec<String> = if with_eq {
            value(&format!("filter[{name}]"))
                .map(str::to_owned)
                .into_iter()
                .collect()
        } else {
            Vec::new()
        };
        if let Some(list) = value(&format!("filter[{name}][in]")) {
            values.extend(list.split(',').map(|v| v.trim().to_owned()));
        }
        if values.len() > MAX_FILTER_VALUES || values.iter().any(String::is_empty) {
            return Err(Box::new(invalid(format!(
                "'filter[{name}]' takes 1 to {MAX_FILTER_VALUES} non-empty values."
            ))));
        }
        Ok(values)
    };
    Ok(HubQuery {
        search,
        providers: filter("providers", true)?,
        modes: filter("mode", true)?,
        features: filter("features", false)?,
        sort,
        page,
        page_size,
    })
}

/// The paging block of a `/public/v1` reply.
#[derive(Serialize, utoipa::ToSchema)]
pub struct HubPageMeta {
    pub page: u64,
    pub page_size: u64,
    pub has_more: bool,
}

/// One page of the public model groups.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ModelHubListReply {
    pub data: Vec<ModelHubGroupView>,
    pub meta: HubPageMeta,
}

/// One page of the distinct values of a facet.
#[derive(Serialize, utoipa::ToSchema)]
pub struct ModelHubFacetReply {
    pub data: Vec<String>,
    pub meta: HubPageMeta,
}

/// The public agents, each as the card its own card route serves.
#[derive(Serialize, utoipa::ToSchema)]
pub struct AgentHubReply {
    #[schema(value_type = Vec<Object>)]
    pub items: Vec<serde_json::Value>,
}

fn meta<T>(page: &HubPage<T>) -> HubPageMeta {
    HubPageMeta {
        page: page.page,
        page_size: page.page_size,
        has_more: page.has_more,
    }
}

/// `application/problem+json` for a catalog that is off, a source that fails.
fn problem_failure(error: HubError) -> Response {
    match error {
        HubError::Disabled => problem(
            StatusCode::NOT_FOUND,
            "not-found",
            "Not found",
            "The resource does not exist.".to_owned(),
            None,
        ),
        HubError::Unavailable => problem(
            StatusCode::SERVICE_UNAVAILABLE,
            "service-unavailable",
            "Service unavailable",
            "The catalog is temporarily unavailable.".to_owned(),
            None,
        ),
    }
}

pub(crate) fn admitted<S>(st: &HubState<S>, parts: &Parts) -> Result<(), Box<Response>> {
    admit_public(parts, &st.edge, &st.limiter)
}

#[utoipa::path(get, path = "/public/v1/model_hub", tag = "console", operation_id = "public_v1_model_hub", params(("page" = Option<u64>, Query), ("page_size" = Option<u64>, Query, description = "default 50, at most 100"), ("sort" = Option<String>, Query, description = "model_group, providers, mode or features, comma separated, `-` for descending"), ("search" = Option<String>, Query), ("filter[providers]" = Option<String>, Query), ("filter[providers][in]" = Option<String>, Query), ("filter[mode]" = Option<String>, Query), ("filter[mode][in]" = Option<String>, Query), ("filter[features][in]" = Option<String>, Query)), responses((status = 200, body = ModelHubListReply), (status = 400, body = ProblemReply), (status = 404, body = ProblemReply), (status = 429, body = crate::session::CodeReply), (status = 503, body = ProblemReply)))]
async fn v1_list<S: PublicModelHubFlows>(State(st): State<HubState<S>>, parts: Parts) -> Response {
    if let Err(refused) = admitted(&st, &parts) {
        return *refused;
    }
    let query = match hub_query(parts.uri.query(), &LIST_PARAMS) {
        Ok(query) => query,
        Err(refused) => return *refused,
    };
    match st.service.group_page(&query).await {
        Ok(page) => cacheable(json_reply(
            StatusCode::OK,
            &shape(&ModelHubListReply {
                meta: meta(&page),
                data: page.data.into_iter().map(group_view).collect(),
            }),
        )),
        Err(error) => problem_failure(error),
    }
}

#[utoipa::path(get, path = "/public/v1/model_hub/{facet}", tag = "console", operation_id = "public_v1_model_hub_facet", params(("facet" = String, Path, description = "providers, modes or features"), ("page" = Option<u64>, Query), ("page_size" = Option<u64>, Query), ("search" = Option<String>, Query), ("filter[providers]" = Option<String>, Query), ("filter[providers][in]" = Option<String>, Query), ("filter[mode]" = Option<String>, Query), ("filter[mode][in]" = Option<String>, Query), ("filter[features][in]" = Option<String>, Query)), responses((status = 200, body = ModelHubFacetReply), (status = 400, body = ProblemReply), (status = 404, body = ProblemReply), (status = 429, body = crate::session::CodeReply), (status = 503, body = ProblemReply)))]
async fn v1_facet<S: PublicModelHubFlows>(
    State(st): State<HubState<S>>,
    axum::extract::Path(facet): axum::extract::Path<String>,
    parts: Parts,
) -> Response {
    if let Err(refused) = admitted(&st, &parts) {
        return *refused;
    }
    // A facet the catalog does not have looks like a route that does not exist.
    let Some(facet) = Facet::parse(&facet) else {
        return problem_failure(HubError::Disabled);
    };
    let query = match hub_query(parts.uri.query(), &FACET_PARAMS) {
        Ok(query) => query,
        Err(refused) => return *refused,
    };
    match st.service.facet(facet, &query).await {
        Ok(page) => cacheable(json_reply(
            StatusCode::OK,
            &shape(&ModelHubFacetReply {
                meta: meta(&page),
                data: page.data,
            }),
        )),
        Err(error) => problem_failure(error),
    }
}

#[utoipa::path(get, path = "/public/agent_hub", tag = "console", operation_id = "public_agent_hub", responses((status = 200, body = AgentHubReply), (status = 404, body = crate::session::CodeReply), (status = 429, body = crate::session::CodeReply), (status = 503, body = crate::session::CodeReply)))]
async fn agent_hub<S: PublicModelHubFlows>(
    State(st): State<HubState<S>>,
    parts: Parts,
) -> Response {
    if let Err(refused) = admitted(&st, &parts) {
        return *refused;
    }
    match st.service.agents().await {
        Ok(items) => cacheable(json_reply(StatusCode::OK, &shape(&AgentHubReply { items }))),
        Err(error) => failure(error),
    }
}
