//! Content filter files and guardrail usage under `/admin/v1` (design §8.22.6).
//!
//! The edge only authenticates, reads the body under a fixed limit and renders. Which rows a
//! caller may see and change is decided by `litellm-app` from the stored rows.

use std::future::Future;
use std::str::FromStr;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::{Path, Request, State};
use axum::http::request::Parts;
use axum::response::Response;
use axum::routing::{get, post};
use http::StatusCode;
use jiff::civil::Date;
use litellm_app::guardrails::admin::{Actor, GuardrailAdminError};
use litellm_app::guardrails::content_lists::{
    ContentFilterListRepo, ContentFilterListRow, ContentFilterLists, ListValidation,
    NewContentFilterList,
};
use litellm_app::guardrails::usage::{
    GuardrailUsage, GuardrailUsageRepo, ResultLogCursor, ResultLogFilter, ResultLogRow,
    UsageBucket, UsageDayBucket, UsageTotals, UsageWindow, usage_window,
};
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_domain::ids::{ContentFilterListId, GuardrailId, OrgId, RequestId};
use serde::Deserialize;
use serde_json::Value;

use crate::admin::{data_page_reply, data_reply, shape};
use crate::client_ip::TrustedProxies;
use crate::guardrails::{
    AdminEdge, Fault, ListQuery, Reply, authenticate, bad_request, parse_id, read_json,
};
use crate::ops::json_response;

const PREFIX: &str = "/admin/v1";

pub struct GuardrailListsApi<A: ApiAuthentication, L, U> {
    pub auth: Arc<A>,
    pub lists: Arc<ContentFilterLists<L>>,
    pub usage: Arc<GuardrailUsage<U>>,
    pub trusted_proxies: TrustedProxies,
    pub identity_header_names: Vec<String>,
    pub webhook_header_names: Vec<String>,
}

struct Call<L, U> {
    lists: Arc<ContentFilterLists<L>>,
    usage: Arc<GuardrailUsage<U>>,
    actor: Actor,
    parts: Parts,
    body: Body,
}

async fn run<A, L, U, F, Fut>(
    api: &GuardrailListsApi<A, L, U>,
    req: Request,
    route: &'static str,
    work: F,
) -> Response
where
    A: ApiAuthentication + 'static,
    F: FnOnce(Call<L, U>) -> Fut,
    Fut: Future<Output = Reply>,
{
    let (parts, body) = req.into_parts();
    let edge = AdminEdge {
        trusted_proxies: &api.trusted_proxies,
        identity_header_names: &api.identity_header_names,
        webhook_header_names: &api.webhook_header_names,
    };
    let actor = match authenticate(api.auth.as_ref(), edge, &parts, route).await {
        Ok(actor) => actor,
        Err(response) => return *response,
    };
    let call = Call {
        lists: Arc::clone(&api.lists),
        usage: Arc::clone(&api.usage),
        actor,
        parts,
        body,
    };
    match work(call).await {
        Ok(response) => response,
        Err(fault) => fault.into_response(),
    }
}

fn size_of(row: &ContentFilterListRow) -> u64 {
    u64::try_from(row.content.len()).unwrap_or(u64::MAX)
}

fn list_meta(row: &ContentFilterListRow) -> Value {
    shape(&ContentFilterListMeta {
        id: row.id.to_string(),
        owner_org: row.owner_org.map(|o| o.to_string()),
        kind: row.kind.clone(),
        name: row.name.clone(),
        sha256: row.sha256.clone(),
        size_bytes: size_of(row),
    })
}

fn list_full(row: &ContentFilterListRow) -> Result<Value, Fault> {
    let content = String::from_utf8(row.content.clone())
        .map_err(|_| Fault::from(GuardrailAdminError::Unavailable))?;
    Ok(shape(&ContentFilterListFull {
        id: row.id.to_string(),
        owner_org: row.owner_org.map(|o| o.to_string()),
        kind: row.kind.clone(),
        name: row.name.clone(),
        sha256: row.sha256.clone(),
        size_bytes: size_of(row),
        content,
    }))
}

fn validation_json(verdict: &ListValidation) -> Value {
    shape(&ContentFilterValidationReply {
        valid: verdict.valid(),
        errors: verdict.errors.clone(),
        count: u64::try_from(verdict.count).unwrap_or(u64::MAX),
    })
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = ContentFilterListCreateBody)]
pub(crate) struct CreateBody {
    owner_org: Option<String>,
    kind: String,
    name: String,
    content: String,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = ContentFilterListValidateBody)]
pub(crate) struct ValidateBody {
    kind: String,
    #[serde(default)]
    name: String,
    content: String,
}

async fn list_lists<A, L, U>(
    State(api): State<Arc<GuardrailListsApi<A, L, U>>>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    L: ContentFilterListRepo + 'static,
    U: GuardrailUsageRepo + 'static,
{
    run(
        &api,
        req,
        "/admin/v1/content-filter-lists",
        |call| async move {
            let query = ListQuery::parse(&call.parts)?;
            let after = query
                .cursor
                .as_deref()
                .map(parse_id::<ContentFilterListId>)
                .transpose()?;
            let page = call.lists.list(&call.actor, after, query.limit).await?;
            Ok(json_response(
                StatusCode::OK,
                &data_page_reply(
                    page.items.iter().map(list_meta).collect(),
                    page.next.map(|id| id.to_string()),
                ),
            ))
        },
    )
    .await
}

async fn create_list<A, L, U>(
    State(api): State<Arc<GuardrailListsApi<A, L, U>>>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    L: ContentFilterListRepo + 'static,
    U: GuardrailUsageRepo + 'static,
{
    run(
        &api,
        req,
        "/admin/v1/content-filter-lists",
        |call| async move {
            let body: CreateBody = read_json(call.body).await?;
            let owner = body
                .owner_org
                .map(|raw| raw.parse::<OrgId>().map_err(|_| bad_request()))
                .transpose()?;
            let row = call
                .lists
                .create(
                    &call.actor,
                    NewContentFilterList {
                        owner,
                        kind: body.kind,
                        name: body.name,
                        content: body.content,
                    },
                )
                .await?;
            Ok(json_response(StatusCode::CREATED, &list_meta(&row)))
        },
    )
    .await
}

async fn validate_list<A, L, U>(
    State(api): State<Arc<GuardrailListsApi<A, L, U>>>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    L: ContentFilterListRepo + 'static,
    U: GuardrailUsageRepo + 'static,
{
    run(
        &api,
        req,
        "/admin/v1/content-filter-lists/validate",
        |call| async move {
            let body: ValidateBody = read_json(call.body).await?;
            let verdict =
                call.lists
                    .validate(&call.actor, &body.kind, &body.name, &body.content)?;
            Ok(json_response(StatusCode::OK, &validation_json(&verdict)))
        },
    )
    .await
}

async fn get_list<A, L, U>(
    State(api): State<Arc<GuardrailListsApi<A, L, U>>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    L: ContentFilterListRepo + 'static,
    U: GuardrailUsageRepo + 'static,
{
    run(
        &api,
        req,
        "/admin/v1/content-filter-lists/{id}",
        |call| async move {
            let id = parse_id::<ContentFilterListId>(&id)?;
            let row = call.lists.get(&call.actor, id).await?;
            Ok(json_response(StatusCode::OK, &list_full(&row)?))
        },
    )
    .await
}

async fn delete_list<A, L, U>(
    State(api): State<Arc<GuardrailListsApi<A, L, U>>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    L: ContentFilterListRepo + 'static,
    U: GuardrailUsageRepo + 'static,
{
    run(
        &api,
        req,
        "/admin/v1/content-filter-lists/{id}",
        |call| async move {
            let id = parse_id::<ContentFilterListId>(&id)?;
            call.lists.delete(&call.actor, id).await?;
            Ok(json_response(StatusCode::NO_CONTENT, &Value::Null))
        },
    )
    .await
}

fn names_json(names: &[&'static str]) -> Response {
    json_response(
        StatusCode::OK,
        &shape(&ContentFilterNamesReply {
            data: names.iter().map(|name| (*name).to_owned()).collect(),
        }),
    )
}

fn file_json(name: &str, content: &str) -> Response {
    json_response(
        StatusCode::OK,
        &shape(&ContentFilterFileReply {
            name: name.to_owned(),
            file_type: "json".to_owned(),
            content: content.to_owned(),
        }),
    )
}

async fn builtin_categories<A, L, U>(
    State(api): State<Arc<GuardrailListsApi<A, L, U>>>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    L: ContentFilterListRepo + 'static,
    U: GuardrailUsageRepo + 'static,
{
    run(
        &api,
        req,
        "/admin/v1/content-filter-lists/builtin/categories",
        |call| async move { Ok(names_json(&call.lists.builtin_categories(&call.actor)?)) },
    )
    .await
}

async fn builtin_category<A, L, U>(
    State(api): State<Arc<GuardrailListsApi<A, L, U>>>,
    Path(name): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    L: ContentFilterListRepo + 'static,
    U: GuardrailUsageRepo + 'static,
{
    run(
        &api,
        req,
        "/admin/v1/content-filter-lists/builtin/categories/{name}",
        |call| async move {
            let content = call.lists.builtin_category(&call.actor, &name)?;
            Ok(file_json(&name, content))
        },
    )
    .await
}

async fn builtin_templates<A, L, U>(
    State(api): State<Arc<GuardrailListsApi<A, L, U>>>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    L: ContentFilterListRepo + 'static,
    U: GuardrailUsageRepo + 'static,
{
    run(
        &api,
        req,
        "/admin/v1/content-filter-lists/builtin/templates",
        |call| async move { Ok(names_json(&call.lists.builtin_templates(&call.actor)?)) },
    )
    .await
}

async fn builtin_template<A, L, U>(
    State(api): State<Arc<GuardrailListsApi<A, L, U>>>,
    Path(name): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    L: ContentFilterListRepo + 'static,
    U: GuardrailUsageRepo + 'static,
{
    run(
        &api,
        req,
        "/admin/v1/content-filter-lists/builtin/templates/{name}",
        |call| async move {
            let content = call.lists.builtin_template(&call.actor, &name)?;
            Ok(file_json(&name, content))
        },
    )
    .await
}

async fn builtin_airlines<A, L, U>(
    State(api): State<Arc<GuardrailListsApi<A, L, U>>>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    L: ContentFilterListRepo + 'static,
    U: GuardrailUsageRepo + 'static,
{
    run(
        &api,
        req,
        "/admin/v1/content-filter-lists/builtin/major-airlines",
        |call| async move {
            let content = call.lists.major_airlines(&call.actor)?;
            Ok(file_json("major_airlines", content))
        },
    )
    .await
}

#[derive(Default)]
struct UsageQuery {
    from: Option<Date>,
    to: Option<Date>,
    guardrail: Option<GuardrailId>,
    request: Option<RequestId>,
    limit: Option<u32>,
    cursor: Option<String>,
}

fn plain(value: &str) -> bool {
    value
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
}

fn parsed<T: FromStr>(value: &str) -> Result<T, Fault> {
    value.parse().map_err(|_| bad_request())
}

impl UsageQuery {
    fn parse(parts: &Parts) -> Result<UsageQuery, Fault> {
        let mut query = UsageQuery::default();
        let pairs = parts
            .uri
            .query()
            .unwrap_or_default()
            .split('&')
            .filter(|pair| !pair.is_empty());
        for pair in pairs {
            let (name, value) = pair.split_once('=').ok_or_else(bad_request)?;
            if !plain(value) {
                return Err(bad_request());
            }
            match name {
                "from" => query.from = Some(parsed(value)?),
                "to" => query.to = Some(parsed(value)?),
                "guardrail_id" => query.guardrail = Some(parsed(value)?),
                "request_id" => query.request = Some(parsed(value)?),
                "limit" => query.limit = Some(parsed(value)?),
                "cursor" => query.cursor = Some(value.to_owned()),
                _ => return Err(bad_request()),
            }
        }
        Ok(query)
    }

    fn window(&self) -> Result<UsageWindow, Fault> {
        Ok(usage_window(self.from, self.to)?)
    }
}

fn totals_view(totals: &UsageTotals) -> GuardrailUsageTotals {
    GuardrailUsageTotals {
        count: totals.count,
        duration_ms_sum: totals.duration_ms_sum,
        score_sum: totals.score_sum,
    }
}

fn bucket_json(bucket: &UsageBucket) -> Value {
    shape(&GuardrailUsageBucketView {
        guardrail_id: bucket.guardrail.to_string(),
        decision: shape(&bucket.decision),
        totals: totals_view(&bucket.totals),
    })
}

fn day_view(bucket: &UsageDayBucket) -> GuardrailUsageDayView {
    GuardrailUsageDayView {
        day: bucket.day.to_string(),
        decision: shape(&bucket.decision),
        totals: totals_view(&bucket.totals),
    }
}

fn result_json(row: &ResultLogRow) -> Value {
    shape(&GuardrailResultLogView {
        created_micros: row.created_micros,
        request_id: row.request_id.to_string(),
        guardrail_id: row.guardrail.to_string(),
        mode: row.mode.clone(),
        status: row.status.clone(),
        duration_ms: row.duration_ms,
        cost: row.cost.clone(),
        org_id: row.org.to_string(),
        team_id: row.team.map(|t| t.to_string()),
    })
}

fn encode_cursor(cursor: &ResultLogCursor) -> String {
    format!(
        "{}.{}.{}.{}",
        cursor.created_micros, cursor.request_id, cursor.guardrail, cursor.mode
    )
}

fn decode_cursor(raw: &str) -> Result<ResultLogCursor, Fault> {
    let mut parts = raw.splitn(4, '.');
    let (Some(micros), Some(request), Some(guardrail), Some(mode)) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(bad_request());
    };
    Ok(ResultLogCursor {
        created_micros: parsed(micros)?,
        request_id: parsed(request)?,
        guardrail: parsed(guardrail)?,
        mode: mode.to_owned(),
    })
}

async fn usage_overview<A, L, U>(
    State(api): State<Arc<GuardrailListsApi<A, L, U>>>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    L: ContentFilterListRepo + 'static,
    U: GuardrailUsageRepo + 'static,
{
    run(
        &api,
        req,
        "/admin/v1/guardrail-usage/overview",
        |call| async move {
            let window = UsageQuery::parse(&call.parts)?.window()?;
            let buckets = call.usage.overview(&call.actor, window).await?;
            Ok(json_response(
                StatusCode::OK,
                &data_reply(buckets.iter().map(bucket_json).collect()),
            ))
        },
    )
    .await
}

async fn usage_detail<A, L, U>(
    State(api): State<Arc<GuardrailListsApi<A, L, U>>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    L: ContentFilterListRepo + 'static,
    U: GuardrailUsageRepo + 'static,
{
    run(
        &api,
        req,
        "/admin/v1/guardrail-usage/{id}",
        |call| async move {
            let id = parse_id::<GuardrailId>(&id)?;
            let window = UsageQuery::parse(&call.parts)?.window()?;
            let days = call.usage.detail(&call.actor, id, window).await?;
            Ok(json_response(
                StatusCode::OK,
                &shape(&GuardrailUsageDetailReply {
                    guardrail_id: id.to_string(),
                    data: days.iter().map(day_view).collect(),
                }),
            ))
        },
    )
    .await
}

async fn usage_logs<A, L, U>(
    State(api): State<Arc<GuardrailListsApi<A, L, U>>>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    L: ContentFilterListRepo + 'static,
    U: GuardrailUsageRepo + 'static,
{
    run(
        &api,
        req,
        "/admin/v1/guardrail-usage/logs",
        |call| async move {
            let query = UsageQuery::parse(&call.parts)?;
            let window = query.window()?;
            let after = query.cursor.as_deref().map(decode_cursor).transpose()?;
            let filter = ResultLogFilter {
                guardrail: query.guardrail,
                request: query.request,
            };
            let page = call
                .usage
                .logs(&call.actor, &filter, window, after.as_ref(), query.limit)
                .await?;
            Ok(json_response(
                StatusCode::OK,
                &data_page_reply(
                    page.items.iter().map(result_json).collect(),
                    page.next.as_ref().map(encode_cursor),
                ),
            ))
        },
    )
    .await
}

pub fn router<A, L, U>(api: GuardrailListsApi<A, L, U>) -> Router
where
    A: ApiAuthentication + 'static,
    L: ContentFilterListRepo + 'static,
    U: GuardrailUsageRepo + 'static,
{
    let p = |path: &str| format!("{PREFIX}{path}");
    Router::new()
        .route(
            &p("/content-filter-lists"),
            get(list_lists::<A, L, U>).post(create_list::<A, L, U>),
        )
        .route(
            &p("/content-filter-lists/validate"),
            post(validate_list::<A, L, U>),
        )
        .route(
            &p("/content-filter-lists/builtin/categories"),
            get(builtin_categories::<A, L, U>),
        )
        .route(
            &p("/content-filter-lists/builtin/categories/{name}"),
            get(builtin_category::<A, L, U>),
        )
        .route(
            &p("/content-filter-lists/builtin/templates"),
            get(builtin_templates::<A, L, U>),
        )
        .route(
            &p("/content-filter-lists/builtin/templates/{name}"),
            get(builtin_template::<A, L, U>),
        )
        .route(
            &p("/content-filter-lists/builtin/major-airlines"),
            get(builtin_airlines::<A, L, U>),
        )
        .route(
            &p("/content-filter-lists/{id}"),
            get(get_list::<A, L, U>).delete(delete_list::<A, L, U>),
        )
        .route(
            &p("/guardrail-usage/overview"),
            get(usage_overview::<A, L, U>),
        )
        .route(&p("/guardrail-usage/logs"), get(usage_logs::<A, L, U>))
        .route(&p("/guardrail-usage/{id}"), get(usage_detail::<A, L, U>))
        .with_state(Arc::new(api))
}

/// A content filter list without its content.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ContentFilterListMeta {
    pub id: String,
    pub owner_org: Option<String>,
    pub kind: String,
    pub name: String,
    pub sha256: String,
    pub size_bytes: u64,
}

/// A content filter list with its content.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ContentFilterListFull {
    pub id: String,
    pub owner_org: Option<String>,
    pub kind: String,
    pub name: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub content: String,
}

/// What validating a list found: `valid` is true when `errors` is empty; `count` is the number of
/// entries.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ContentFilterValidationReply {
    pub valid: bool,
    pub errors: Vec<String>,
    pub count: u64,
}

/// The names of the built-in categories or templates.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ContentFilterNamesReply {
    pub data: Vec<String>,
}

/// A built-in file: its `content` is a JSON document in text form.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct ContentFilterFileReply {
    pub name: String,
    pub file_type: String,
    pub content: String,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct GuardrailUsageTotals {
    pub count: u64,
    pub duration_ms_sum: u64,
    pub score_sum: f64,
}

/// Totals of one guardrail over the window, per decision.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct GuardrailUsageBucketView {
    pub guardrail_id: String,
    #[schema(value_type = String)]
    pub decision: Value,
    pub totals: GuardrailUsageTotals,
}

/// Totals of one day, per decision.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct GuardrailUsageDayView {
    pub day: String,
    #[schema(value_type = String)]
    pub decision: Value,
    pub totals: GuardrailUsageTotals,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct GuardrailUsageDetailReply {
    pub guardrail_id: String,
    pub data: Vec<GuardrailUsageDayView>,
}

/// One guardrail result of one request; `cost` is a decimal string.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct GuardrailResultLogView {
    pub created_micros: i64,
    pub request_id: String,
    pub guardrail_id: String,
    pub mode: String,
    pub status: String,
    pub duration_ms: u32,
    pub cost: String,
    pub org_id: String,
    pub team_id: Option<String>,
}
