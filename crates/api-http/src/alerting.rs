//! The management routes of alerting under `/admin/v1` (design §8.22.6, §8.11.9): channels,
//! routes, silences, the alert history, the detector settings and the event mail settings.
//!
//! The edge only authenticates, reads the body under a fixed limit and renders. Which rows a
//! caller may see and change is decided by `litellm-app` from the stored rows. A refusal is a
//! fixed code and message, the only caller text it can carry is the caller's own field path.

use std::future::Future;
use std::net::SocketAddr;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::{ConnectInfo, Path, Request, State};
use axum::http::request::Parts;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, patch, post};
use http::StatusCode;
use jiff::Timestamp;
use litellm_app::alerting::{
    AlertAdmin, AlertAdminError, ChannelKind, ChannelPatch, ChannelRow, DetectorSetting,
    EmailEventRow, HistoryRow, NewChannel, NewSilence, StoredRoute, StoredSilence, TestResult,
};
use litellm_app::auth::AuthError;
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::integrations::Actor;
use litellm_domain::alerting::{AlertPattern, AlertRoute, AlertType, Level, RouteScope};
use litellm_domain::ids::{ChannelId, CredentialId, OrgId, TeamId};
use serde::{Deserialize, Deserializer};
use serde_json::{Value, json};
use ulid::Ulid;

use crate::admin::{data_reply, shape};
use crate::auth::credentials;
use crate::client_ip::{TrustedProxies, request_context};
use crate::error::ErrorProtocol;
use crate::inference::fail;
use crate::ops::json_response;

/// The largest accepted request body.
pub const MAX_BODY_BYTES: usize = 262_144;
const PREFIX: &str = "/admin/v1";

pub struct AlertingApi<A: ApiAuthentication> {
    pub auth: Arc<A>,
    pub admin: Arc<AlertAdmin>,
    pub trusted_proxies: TrustedProxies,
    pub identity_header_names: Vec<String>,
    pub webhook_header_names: Vec<String>,
}

struct Call {
    admin: Arc<AlertAdmin>,
    actor: Actor,
    parts: Parts,
    body: Body,
}

struct Fault(Box<Response>);

impl Fault {
    fn new(response: Response) -> Fault {
        Fault(Box::new(response))
    }
}

impl From<AlertAdminError> for Fault {
    fn from(error: AlertAdminError) -> Self {
        Fault::new(admin_error(&error))
    }
}

type Reply = Result<Response, Fault>;

fn error_body(status: StatusCode, code: &str, message: &str, field: Option<&str>) -> Response {
    let mut error = json!({ "code": code, "message": message });
    if let (Some(field), Some(map)) = (field, error.as_object_mut()) {
        map.insert("field".to_owned(), Value::String(field.to_owned()));
    }
    json_response(status, &json!({ "error": error }))
}

fn bad_request() -> Fault {
    Fault::new(error_body(
        StatusCode::BAD_REQUEST,
        "invalid_request",
        "the request is malformed",
        None,
    ))
}

fn not_found() -> Fault {
    Fault::new(admin_error(&AlertAdminError::NotFound))
}

fn admin_error(error: &AlertAdminError) -> Response {
    match error {
        AlertAdminError::NotFound => error_body(
            StatusCode::NOT_FOUND,
            "not_found",
            "the resource does not exist",
            None,
        ),
        AlertAdminError::Forbidden => error_body(
            StatusCode::FORBIDDEN,
            "forbidden",
            "the caller may not do this",
            None,
        ),
        AlertAdminError::LicenseRequired(feature) => fail(
            &AppError::Auth(AuthError::LicenseRequired { feature: *feature }),
            ErrorProtocol::OpenAi,
        ),
        AlertAdminError::Invalid { field, reason } => error_body(
            StatusCode::UNPROCESSABLE_ENTITY,
            reason.code(),
            "the request is not valid",
            Some(field),
        ),
        AlertAdminError::RateLimited => error_body(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limited",
            "too many tests of this channel, try again later",
            None,
        ),
        AlertAdminError::Unavailable => error_body(
            StatusCode::SERVICE_UNAVAILABLE,
            "unavailable",
            "the service is unavailable",
            None,
        ),
    }
}

async fn run<A, F, Fut>(
    api: &AlertingApi<A>,
    req: Request,
    route: &'static str,
    work: F,
) -> Response
where
    A: ApiAuthentication + 'static,
    F: FnOnce(Call) -> Fut,
    Fut: Future<Output = Reply>,
{
    let (parts, body) = req.into_parts();
    let actor = match authenticate(api, &parts, route).await {
        Ok(actor) => actor,
        Err(response) => return *response,
    };
    let call = Call {
        admin: Arc::clone(&api.admin),
        actor,
        parts,
        body,
    };
    match work(call).await {
        Ok(response) => response,
        Err(Fault(response)) => *response,
    }
}

async fn authenticate<A>(
    api: &AlertingApi<A>,
    parts: &Parts,
    route: &str,
) -> Result<Actor, Box<Response>>
where
    A: ApiAuthentication + 'static,
{
    let refused = |error: AppError| Box::new(fail(&error, ErrorProtocol::OpenAi));
    let creds = credentials(&parts.headers).map_err(|e| refused(e.into()))?;
    let peer = parts
        .extensions
        .get::<ConnectInfo<SocketAddr>>()
        .map(|connected| connected.0)
        .ok_or_else(|| refused(AppError::Internal("the peer address is not available")))?;
    let ctx = request_context(
        parts,
        peer,
        &api.trusted_proxies,
        route,
        &api.identity_header_names,
        &api.webhook_header_names,
    );
    api.auth
        .authenticate_admin(creds.as_ref(), &ctx)
        .await
        .map_err(|e| refused(e.into()))
}

async fn read_json<T: serde::de::DeserializeOwned>(body: Body) -> Result<T, Fault> {
    let bytes = to_bytes(body, MAX_BODY_BYTES).await.map_err(|_| {
        Fault::new(error_body(
            StatusCode::PAYLOAD_TOO_LARGE,
            "body_too_large",
            "the request body is too large",
            None,
        ))
    })?;
    serde_json::from_slice(&bytes).map_err(|_| bad_request())
}

fn parse_id<T: FromStr>(raw: &str) -> Result<T, Fault> {
    raw.parse().map_err(|_| not_found())
}

fn parse_ulid(raw: &str) -> Result<Ulid, Fault> {
    Ulid::from_string(raw).map_err(|_| not_found())
}

/// The query of the list routes: `limit`, `org_id` and nothing else.
struct Query {
    limit: Option<u32>,
    org: Option<OrgId>,
}

impl Query {
    fn parse(parts: &Parts) -> Result<Query, Fault> {
        let mut query = Query {
            limit: None,
            org: None,
        };
        let pairs = parts
            .uri
            .query()
            .unwrap_or_default()
            .split('&')
            .filter(|pair| !pair.is_empty());
        for pair in pairs {
            let (name, value) = pair.split_once('=').ok_or_else(bad_request)?;
            let plain = value
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'));
            if !plain {
                return Err(bad_request());
            }
            match name {
                "limit" => query.limit = Some(value.parse().map_err(|_| bad_request())?),
                "org_id" => query.org = Some(value.parse().map_err(|_| bad_request())?),
                _ => return Err(bad_request()),
            }
        }
        Ok(query)
    }
}

fn timestamp(at: Timestamp) -> String {
    at.to_string()
}

fn level_name(level: Level) -> &'static str {
    match level {
        Level::Low => "low",
        Level::Medium => "medium",
        Level::High => "high",
    }
}

fn pattern_name(pattern: AlertPattern) -> &'static str {
    match pattern {
        AlertPattern::Any => "*",
        AlertPattern::Type(alert_type) => alert_type.name(),
    }
}

fn scope_view(scope: &RouteScope) -> AlertScopeView {
    let view = |kind: &str, org: Option<String>, team: Option<String>| AlertScopeView {
        kind: kind.to_owned(),
        org_id: org,
        team_id: team,
    };
    match scope {
        RouteScope::Global => view("global", None, None),
        RouteScope::Org(org) => view("org", Some(org.to_string()), None),
        RouteScope::Team { org, team } => {
            view("team", Some(org.to_string()), Some(team.to_string()))
        }
    }
}

fn channel_json(row: &ChannelRow) -> Value {
    shape(&AlertChannelView {
        id: row.id.to_string(),
        kind: row.kind.name().to_owned(),
        owner_org: row.owner_org.map(|org| org.to_string()),
        config: row.config.clone(),
        credential_id: row.credential.map(|c| c.to_string()),
        active: row.active,
    })
}

fn route_json(stored: &StoredRoute) -> Value {
    let route = &stored.route;
    shape(&AlertRouteView {
        id: stored.id.to_string(),
        alert_type: pattern_name(route.pattern).to_owned(),
        scope: scope_view(&route.scope),
        min_level: level_name(route.min_level).to_owned(),
        channel_id: route.channel.to_string(),
        filter: route.filter.clone(),
        enabled: route.enabled,
        digest_interval_s: route.digest_interval.map(|d| d.as_secs()),
    })
}

fn silence_json(stored: &StoredSilence) -> Value {
    let silence = &stored.silence;
    shape(&AlertSilenceView {
        id: stored.id.to_string(),
        alert_type: pattern_name(silence.pattern).to_owned(),
        scope: scope_view(&silence.scope),
        filter: silence.filter.clone(),
        starts_at: timestamp(silence.starts_at),
        ends_at: timestamp(silence.ends_at),
        created_by: stored.created_by.clone(),
        reason: stored.reason.clone(),
    })
}

fn history_json(row: &HistoryRow) -> Value {
    shape(&AlertHistoryView {
        alert_type: row.alert_type.clone(),
        dedup_key: row.dedup_key.clone(),
        channel_id: row.channel.to_string(),
        template: row.template.clone(),
        result: row.result.clone(),
        attempted_at: timestamp(row.attempted_at),
        count: row.count,
    })
}

fn detector_json(setting: &DetectorSetting) -> Value {
    shape(&AlertDetectorView {
        detector: setting.detector.clone(),
        org_id: setting.org.map(|org| org.to_string()),
        settings: setting.settings.clone(),
    })
}

fn email_event_json(row: &EmailEventRow) -> Value {
    shape(&EmailEventSettingView {
        event: row.event.clone(),
        enabled: row.enabled,
        template: row.template.clone(),
    })
}

fn double_option<'de, T, D>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    T: Deserialize<'de>,
    D: Deserializer<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

fn empty_config() -> Value {
    json!({})
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = AlertChannelBody)]
pub(crate) struct ChannelBody {
    kind: String,
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    owner_org: Option<OrgId>,
    #[serde(default = "empty_config")]
    #[schema(value_type = Object)]
    config: Value,
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    credential_id: Option<CredentialId>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = AlertChannelPatchBody)]
pub(crate) struct ChannelPatchBody {
    #[schema(value_type = Option<Object>)]
    config: Option<Value>,
    #[serde(default, deserialize_with = "double_option")]
    #[schema(value_type = Option<String>)]
    credential_id: Option<Option<CredentialId>>,
    active: Option<bool>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
#[schema(as = AlertScopeBody)]
pub(crate) enum ScopeBody {
    Global,
    Org {
        #[schema(value_type = String)]
        org_id: OrgId,
    },
    Team {
        #[schema(value_type = String)]
        org_id: OrgId,
        #[schema(value_type = String)]
        team_id: TeamId,
    },
}

impl From<ScopeBody> for RouteScope {
    fn from(body: ScopeBody) -> Self {
        match body {
            ScopeBody::Global => RouteScope::Global,
            ScopeBody::Org { org_id } => RouteScope::Org(org_id),
            ScopeBody::Team { org_id, team_id } => RouteScope::Team {
                org: org_id,
                team: team_id,
            },
        }
    }
}

fn pattern_of(raw: &str) -> Result<AlertPattern, Fault> {
    if raw == "*" {
        return Ok(AlertPattern::Any);
    }
    raw.parse::<AlertType>()
        .map(AlertPattern::Type)
        .map_err(|_| bad_request())
}

fn level_of(raw: Option<&str>) -> Result<Level, Fault> {
    match raw {
        None | Some("low") => Ok(Level::Low),
        Some("medium") => Ok(Level::Medium),
        Some("high") => Ok(Level::High),
        Some(_) => Err(bad_request()),
    }
}

fn enabled_by_default() -> bool {
    true
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = AlertRouteBody)]
pub(crate) struct RouteBody {
    alert_type: String,
    scope: ScopeBody,
    #[serde(default)]
    min_level: Option<String>,
    #[schema(value_type = String)]
    channel_id: ChannelId,
    #[serde(default)]
    filter: Option<String>,
    #[serde(default = "enabled_by_default")]
    enabled: bool,
    #[serde(default)]
    digest_interval_s: Option<u64>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = AlertSilenceBody)]
pub(crate) struct SilenceBody {
    alert_type: String,
    scope: ScopeBody,
    #[serde(default)]
    filter: Option<String>,
    #[schema(value_type = String, format = DateTime)]
    starts_at: Timestamp,
    #[schema(value_type = String, format = DateTime)]
    ends_at: Timestamp,
    #[serde(default)]
    reason: Option<String>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = AlertDetectorBody)]
pub(crate) struct DetectorBody {
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    org_id: Option<OrgId>,
    #[schema(value_type = Object)]
    settings: Value,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = EmailEventSettingBody)]
pub(crate) struct EmailEventBody {
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    org_id: Option<OrgId>,
    event: String,
    enabled: bool,
    #[serde(default)]
    template: Option<String>,
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = EmailEventResetBody)]
pub(crate) struct ResetBody {
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    org_id: Option<OrgId>,
}

type Api<A> = Arc<AlertingApi<A>>;

fn data(items: Vec<Value>) -> Response {
    json_response(StatusCode::OK, &data_reply(items))
}

async fn list_channels<A: ApiAuthentication + 'static>(
    State(api): State<Api<A>>,
    req: Request,
) -> Response {
    run(&api, req, "/admin/v1/alert-channels", |call| async move {
        let rows = call.admin.channels(&call.actor).await?;
        Ok(data(rows.iter().map(channel_json).collect()))
    })
    .await
}

async fn create_channel<A: ApiAuthentication + 'static>(
    State(api): State<Api<A>>,
    req: Request,
) -> Response {
    run(&api, req, "/admin/v1/alert-channels", |call| async move {
        let body: ChannelBody = read_json(call.body).await?;
        let kind = ChannelKind::resolve(&body.kind).ok_or_else(bad_request)?;
        let row = call
            .admin
            .create_channel(
                &call.actor,
                NewChannel {
                    kind,
                    owner_org: body.owner_org,
                    config: body.config,
                    credential: body.credential_id,
                },
            )
            .await?;
        Ok(json_response(StatusCode::CREATED, &channel_json(&row)))
    })
    .await
}

async fn get_channel<A: ApiAuthentication + 'static>(
    State(api): State<Api<A>>,
    Path(id): Path<String>,
    req: Request,
) -> Response {
    run(
        &api,
        req,
        "/admin/v1/alert-channels/{id}",
        |call| async move {
            let row = call.admin.channel(&call.actor, parse_id(&id)?).await?;
            Ok(json_response(StatusCode::OK, &channel_json(&row)))
        },
    )
    .await
}

async fn patch_channel<A: ApiAuthentication + 'static>(
    State(api): State<Api<A>>,
    Path(id): Path<String>,
    req: Request,
) -> Response {
    run(
        &api,
        req,
        "/admin/v1/alert-channels/{id}",
        |call| async move {
            let id: ChannelId = parse_id(&id)?;
            let body: ChannelPatchBody = read_json(call.body).await?;
            let row = call
                .admin
                .update_channel(
                    &call.actor,
                    id,
                    ChannelPatch {
                        config: body.config,
                        credential: body.credential_id,
                        active: body.active,
                    },
                )
                .await?;
            Ok(json_response(StatusCode::OK, &channel_json(&row)))
        },
    )
    .await
}

async fn delete_channel<A: ApiAuthentication + 'static>(
    State(api): State<Api<A>>,
    Path(id): Path<String>,
    req: Request,
) -> Response {
    run(
        &api,
        req,
        "/admin/v1/alert-channels/{id}",
        |call| async move {
            call.admin
                .delete_channel(&call.actor, parse_id(&id)?)
                .await?;
            Ok(StatusCode::NO_CONTENT.into_response())
        },
    )
    .await
}

async fn test_channel<A: ApiAuthentication + 'static>(
    State(api): State<Api<A>>,
    Path(id): Path<String>,
    req: Request,
) -> Response {
    run(
        &api,
        req,
        "/admin/v1/alert-channels/{id}/test",
        |call| async move {
            let result = call.admin.test_channel(&call.actor, parse_id(&id)?).await?;
            Ok(json_response(
                StatusCode::OK,
                &shape(&AlertChannelTestReply {
                    delivered: result == TestResult::Delivered,
                    result: result.code().to_owned(),
                }),
            ))
        },
    )
    .await
}

async fn list_routes<A: ApiAuthentication + 'static>(
    State(api): State<Api<A>>,
    req: Request,
) -> Response {
    run(&api, req, "/admin/v1/alert-routes", |call| async move {
        let rows = call.admin.routes(&call.actor).await?;
        Ok(data(rows.iter().map(route_json).collect()))
    })
    .await
}

async fn create_route<A: ApiAuthentication + 'static>(
    State(api): State<Api<A>>,
    req: Request,
) -> Response {
    run(&api, req, "/admin/v1/alert-routes", |call| async move {
        let body: RouteBody = read_json(call.body).await?;
        let route = AlertRoute {
            pattern: pattern_of(&body.alert_type)?,
            scope: body.scope.into(),
            min_level: level_of(body.min_level.as_deref())?,
            channel: body.channel_id,
            filter: body.filter,
            enabled: body.enabled,
            digest_interval: body.digest_interval_s.map(Duration::from_secs),
        };
        let stored = call.admin.create_route(&call.actor, route).await?;
        Ok(json_response(StatusCode::CREATED, &route_json(&stored)))
    })
    .await
}

async fn delete_route<A: ApiAuthentication + 'static>(
    State(api): State<Api<A>>,
    Path(id): Path<String>,
    req: Request,
) -> Response {
    run(
        &api,
        req,
        "/admin/v1/alert-routes/{id}",
        |call| async move {
            call.admin
                .delete_route(&call.actor, parse_ulid(&id)?)
                .await?;
            Ok(StatusCode::NO_CONTENT.into_response())
        },
    )
    .await
}

async fn list_silences<A: ApiAuthentication + 'static>(
    State(api): State<Api<A>>,
    req: Request,
) -> Response {
    run(&api, req, "/admin/v1/alert-silences", |call| async move {
        let rows = call.admin.silences(&call.actor).await?;
        Ok(data(rows.iter().map(silence_json).collect()))
    })
    .await
}

async fn create_silence<A: ApiAuthentication + 'static>(
    State(api): State<Api<A>>,
    req: Request,
) -> Response {
    run(&api, req, "/admin/v1/alert-silences", |call| async move {
        let body: SilenceBody = read_json(call.body).await?;
        let stored = call
            .admin
            .create_silence(
                &call.actor,
                NewSilence {
                    pattern: pattern_of(&body.alert_type)?,
                    scope: body.scope.into(),
                    filter: body.filter,
                    starts_at: body.starts_at,
                    ends_at: body.ends_at,
                    reason: body.reason,
                },
            )
            .await?;
        Ok(json_response(StatusCode::CREATED, &silence_json(&stored)))
    })
    .await
}

async fn delete_silence<A: ApiAuthentication + 'static>(
    State(api): State<Api<A>>,
    Path(id): Path<String>,
    req: Request,
) -> Response {
    run(
        &api,
        req,
        "/admin/v1/alert-silences/{id}",
        |call| async move {
            call.admin
                .delete_silence(&call.actor, parse_ulid(&id)?)
                .await?;
            Ok(StatusCode::NO_CONTENT.into_response())
        },
    )
    .await
}

async fn alert_history<A: ApiAuthentication + 'static>(
    State(api): State<Api<A>>,
    req: Request,
) -> Response {
    run(&api, req, "/admin/v1/alerts", |call| async move {
        let query = Query::parse(&call.parts)?;
        let rows = call.admin.history(&call.actor, query.limit).await?;
        Ok(data(rows.iter().map(history_json).collect()))
    })
    .await
}

async fn list_detectors<A: ApiAuthentication + 'static>(
    State(api): State<Api<A>>,
    req: Request,
) -> Response {
    run(&api, req, "/admin/v1/alert-detectors", |call| async move {
        let rows = call.admin.detector_settings(&call.actor).await?;
        Ok(data(rows.iter().map(detector_json).collect()))
    })
    .await
}

async fn patch_detector<A: ApiAuthentication + 'static>(
    State(api): State<Api<A>>,
    Path(name): Path<String>,
    req: Request,
) -> Response {
    run(
        &api,
        req,
        "/admin/v1/alert-detectors/{name}",
        |call| async move {
            let body: DetectorBody = read_json(call.body).await?;
            let setting = call
                .admin
                .set_detector_setting(&call.actor, &name, body.org_id, body.settings)
                .await?;
            Ok(json_response(StatusCode::OK, &detector_json(&setting)))
        },
    )
    .await
}

async fn list_email_events<A: ApiAuthentication + 'static>(
    State(api): State<Api<A>>,
    req: Request,
) -> Response {
    run(
        &api,
        req,
        "/admin/v1/email-event-settings",
        |call| async move {
            let query = Query::parse(&call.parts)?;
            let rows = call
                .admin
                .email_event_settings(&call.actor, query.org)
                .await?;
            Ok(data(rows.iter().map(email_event_json).collect()))
        },
    )
    .await
}

async fn patch_email_event<A: ApiAuthentication + 'static>(
    State(api): State<Api<A>>,
    req: Request,
) -> Response {
    run(
        &api,
        req,
        "/admin/v1/email-event-settings",
        |call| async move {
            let body: EmailEventBody = read_json(call.body).await?;
            let row = call
                .admin
                .set_email_event(
                    &call.actor,
                    body.org_id,
                    &body.event,
                    body.enabled,
                    body.template,
                )
                .await?;
            Ok(json_response(StatusCode::OK, &email_event_json(&row)))
        },
    )
    .await
}

async fn reset_email_events<A: ApiAuthentication + 'static>(
    State(api): State<Api<A>>,
    req: Request,
) -> Response {
    run(
        &api,
        req,
        "/admin/v1/email-event-settings/reset",
        |call| async move {
            let body: ResetBody = read_json(call.body).await?;
            call.admin
                .reset_email_events(&call.actor, body.org_id)
                .await?;
            Ok(StatusCode::NO_CONTENT.into_response())
        },
    )
    .await
}

pub fn router<A>(api: AlertingApi<A>) -> Router
where
    A: ApiAuthentication + 'static,
{
    let p = |path: &str| format!("{PREFIX}{path}");
    Router::new()
        .route(
            &p("/alert-channels"),
            get(list_channels::<A>).post(create_channel::<A>),
        )
        .route(
            &p("/alert-channels/{id}"),
            get(get_channel::<A>)
                .patch(patch_channel::<A>)
                .delete(delete_channel::<A>),
        )
        .route(&p("/alert-channels/{id}/test"), post(test_channel::<A>))
        .route(
            &p("/alert-routes"),
            get(list_routes::<A>).post(create_route::<A>),
        )
        .route(
            &p("/alert-routes/{id}"),
            axum::routing::delete(delete_route::<A>),
        )
        .route(
            &p("/alert-silences"),
            get(list_silences::<A>).post(create_silence::<A>),
        )
        .route(
            &p("/alert-silences/{id}"),
            axum::routing::delete(delete_silence::<A>),
        )
        .route(&p("/alerts"), get(alert_history::<A>))
        .route(&p("/alert-detectors"), get(list_detectors::<A>))
        .route(&p("/alert-detectors/{name}"), patch(patch_detector::<A>))
        .route(
            &p("/email-event-settings"),
            get(list_email_events::<A>).patch(patch_email_event::<A>),
        )
        .route(
            &p("/email-event-settings/reset"),
            post(reset_email_events::<A>),
        )
        .with_state(Arc::new(api))
}

/// Where a route or silence applies: `type` is `global`, `org` or `team`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct AlertScopeView {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub team_id: Option<String>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct AlertChannelView {
    pub id: String,
    pub kind: String,
    pub owner_org: Option<String>,
    #[schema(value_type = Object)]
    pub config: Value,
    pub credential_id: Option<String>,
    pub active: bool,
}

/// `delivered` is true when the test message reached the channel; `result` is the outcome code.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct AlertChannelTestReply {
    pub delivered: bool,
    pub result: String,
}

/// A route of an alert type (`*` for any) to a channel; `min_level` is `low`, `medium` or `high`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct AlertRouteView {
    pub id: String,
    pub alert_type: String,
    pub scope: AlertScopeView,
    pub min_level: String,
    pub channel_id: String,
    pub filter: Option<String>,
    pub enabled: bool,
    pub digest_interval_s: Option<u64>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct AlertSilenceView {
    pub id: String,
    pub alert_type: String,
    pub scope: AlertScopeView,
    pub filter: Option<String>,
    pub starts_at: String,
    pub ends_at: String,
    pub created_by: String,
    pub reason: Option<String>,
}

/// One delivery attempt of an alert; `count` is how many alerts the attempt carried.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct AlertHistoryView {
    pub alert_type: String,
    pub dedup_key: String,
    pub channel_id: String,
    pub template: Option<String>,
    pub result: String,
    pub attempted_at: String,
    pub count: i64,
}

/// The settings of an alert detector, platform-wide or of one organization.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct AlertDetectorView {
    pub detector: String,
    pub org_id: Option<String>,
    #[schema(value_type = Object)]
    pub settings: Value,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct EmailEventSettingView {
    pub event: String,
    pub enabled: bool,
    pub template: Option<String>,
}
