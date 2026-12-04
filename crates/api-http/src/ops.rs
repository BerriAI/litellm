//! Operational endpoints: `/health/live` and `/health/ready` (design appendix A.2), and the
//! inference health routes `/health/backlog`, `/health/drain` and `/health/shared-status` (D34).

use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use axum::Router;
use axum::extract::{Request, State};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use http::{StatusCode, header};
use litellm_app::auth::AuthError;
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::ops::{ReadinessHandle, ReadyStatus};
use litellm_domain::authz::{Role, RoleScope};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};
use tokio::sync::Notify;

use crate::auth::credentials;
use crate::error::ErrorProtocol;
use crate::inference::{Http, fail, traced};

pub(crate) const LIVE_PATH: &str = "/health/live";
pub(crate) const READY_PATH: &str = "/health/ready";
const OPENAPI_PATH: &str = "/v1/openapi.json";
const BACKLOG_PATH: &str = "/health/backlog";
const DRAIN_PATH: &str = "/health/drain";
const SHARED_STATUS_PATH: &str = "/health/shared-status";
const DRAIN_TOKEN_HEADER: &str = "x-drain-token";
const ALLOWED_METHODS: &str = "GET, OPTIONS";

/// Unauthenticated probe routes; OPTIONS answers with fixed headers of their own, independent
/// of any CORS layer.
pub fn router(readiness: ReadinessHandle) -> Router {
    Router::new()
        .route(LIVE_PATH, get(live).options(options))
        .route(READY_PATH, get(ready).options(options))
        .with_state(readiness)
}

/// `GET /v1/openapi.json` (design §8.25.1, the `api-reference` page): the document the server's
/// `openapi` subcommand prints for the data plane. Any valid gateway credential may read it, an
/// anonymous call is refused (401, fail closed) by the same authentication as the inference
/// routes; mounted by the inference router.
async fn data_plane_document<A: ApiAuthentication + 'static>(
    State(http): State<Arc<Http<A>>>,
    req: Request,
) -> Response {
    static DOCUMENT: OnceLock<Result<String, String>> = OnceLock::new();
    let (parts, _) = req.into_parts();
    traced(&http, &parts.headers, OPENAPI_PATH, |_| async {
        if let Err(error) = http.authenticate(&parts, OPENAPI_PATH).await {
            return fail(&error, ErrorProtocol::OpenAi);
        }
        match DOCUMENT.get_or_init(|| {
            crate::data_plane_openapi::data_plane_document().map_err(|error| error.to_string())
        }) {
            Ok(text) => {
                ([(header::CONTENT_TYPE, "application/json")], text.clone()).into_response()
            }
            Err(error) => {
                tracing::error!(%error, "data plane openapi document failed to build");
                json_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    &json!({"error": "openapi document unavailable"}),
                )
            }
        }
    })
    .await
}

pub(crate) fn json_response(status: StatusCode, body: &Value) -> Response {
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        body.to_string(),
    )
        .into_response()
}

async fn live(State(readiness): State<ReadinessHandle>) -> Response {
    if readiness.report().status == ReadyStatus::ShuttingDown {
        json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({"status": "shutting_down"}),
        )
    } else {
        json_response(StatusCode::OK, &json!({"status": "alive"}))
    }
}

async fn ready(State(readiness): State<ReadinessHandle>) -> Response {
    let report = readiness.report();
    let checks: Map<String, Value> = report
        .checks
        .iter()
        .map(|(name, state)| ((*name).to_owned(), Value::String((*state).to_owned())))
        .collect();
    let status = if report.status == ReadyStatus::Ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    json_response(
        status,
        &json!({"status": report.status.as_str(), "checks": checks}),
    )
}

async fn options() -> Response {
    (
        StatusCode::OK,
        [
            (header::ALLOW, ALLOWED_METHODS),
            (header::ACCESS_CONTROL_ALLOW_METHODS, ALLOWED_METHODS),
        ],
    )
        .into_response()
}

/// The instance's admission counters and its draining state (design §4.1, D34): requests being
/// served, requests the admission refused and requests it let through. `begin` turns the
/// instance away from new inference work; `wait_idle` returns when the work in flight is done.
pub struct DrainState {
    draining: AtomicBool,
    in_flight: AtomicU64,
    admitted: AtomicU64,
    rejected: AtomicU64,
    idle: Notify,
    token_throttle: TokenThrottle,
}

/// The limits of a [`TokenThrottle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThrottleLimits {
    /// Wrong tokens one address may present per window before its wrong tokens are refused.
    pub per_address: u32,
    /// Wrong tokens all addresses together may present per window before every wrong token is
    /// refused.
    pub global: u32,
    pub window: Duration,
    /// Addresses tracked at once.
    pub tracked_addresses: usize,
}

impl Default for ThrottleLimits {
    fn default() -> Self {
        ThrottleLimits {
            per_address: 5,
            global: 100,
            window: Duration::from_secs(60),
            tracked_addresses: 4096,
        }
    }
}

/// The wrong tokens presented in one window.
#[derive(Clone, Copy)]
struct FailureWindow {
    since: Instant,
    count: u32,
}

impl FailureWindow {
    fn started(now: Instant) -> FailureWindow {
        FailureWindow {
            since: now,
            count: 0,
        }
    }

    /// Time left in the window when it has used up `limit`, `None` otherwise or when it ended.
    fn exhausted(&self, limit: u32, window: Duration, now: Instant) -> Option<Duration> {
        let left = window
            .checked_sub(now.saturating_duration_since(self.since))
            .filter(|left| !left.is_zero())?;
        (self.count >= limit).then_some(left)
    }

    fn live(&self, window: Duration, now: Instant) -> bool {
        now.saturating_duration_since(self.since) < window
    }

    fn counted(&mut self, window: Duration, now: Instant) {
        if !self.live(window, now) {
            *self = FailureWindow::started(now);
        }
        self.count = self.count.saturating_add(1);
    }
}

struct ThrottleState {
    addresses: HashMap<IpAddr, FailureWindow>,
    global: FailureWindow,
}

/// Limits the wrong tokens presented to `/health/drain`: per address, and for all addresses
/// together. It only ever refuses wrong tokens, so the holder of the right one is never locked
/// out. The table of addresses is bounded: when it is full, windows that ended go first, then the
/// oldest address that is not refused; an address that is refused is never dropped to make room,
/// and when every tracked address is refused a new one is left untracked (the global budget still
/// counts it). Many source addresses therefore cannot reset the record of a refused one.
pub struct TokenThrottle {
    limits: ThrottleLimits,
    state: Mutex<ThrottleState>,
}

impl TokenThrottle {
    pub fn new(limits: ThrottleLimits) -> TokenThrottle {
        TokenThrottle {
            limits,
            state: Mutex::new(ThrottleState {
                addresses: HashMap::new(),
                global: FailureWindow::started(Instant::now()),
            }),
        }
    }

    /// How long a wrong token from `ip` must wait, when its address or the global budget is used
    /// up.
    pub fn refused(&self, ip: IpAddr, now: Instant) -> Option<Duration> {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let window = self.limits.window;
        let own = state
            .addresses
            .get(&ip)
            .and_then(|failures| failures.exhausted(self.limits.per_address, window, now));
        let all = state.global.exhausted(self.limits.global, window, now);
        own.max(all)
    }

    /// Counts one wrong token from `ip`.
    pub fn failed(&self, ip: IpAddr, now: Instant) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let window = self.limits.window;
        state.global.counted(window, now);
        if let Some(failures) = state.addresses.get_mut(&ip) {
            failures.counted(window, now);
            return;
        }
        if state.addresses.len() >= self.limits.tracked_addresses {
            state
                .addresses
                .retain(|_, failures| failures.live(window, now));
        }
        if state.addresses.len() >= self.limits.tracked_addresses {
            let per_address = self.limits.per_address;
            let oldest = state
                .addresses
                .iter()
                .filter(|(_, failures)| failures.count < per_address)
                .min_by_key(|(_, failures)| failures.since)
                .map(|(address, _)| *address);
            match oldest {
                Some(address) => {
                    state.addresses.remove(&address);
                }
                None => return,
            }
        }
        let mut failures = FailureWindow::started(now);
        failures.counted(window, now);
        state.addresses.insert(ip, failures);
    }
}

/// A request being served; the count of in-flight requests drops when it does, which for a
/// stream is when its body is dropped.
pub struct InFlightGuard {
    state: Arc<DrainState>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if self.state.in_flight.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.state.idle.notify_waiters();
        }
    }
}

/// The counters `/health/backlog` reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Backlog {
    pub in_flight_requests: u64,
    pub admitted_requests: u64,
    pub rejected_requests: u64,
}

impl DrainState {
    pub fn new() -> Arc<DrainState> {
        Arc::new(DrainState {
            draining: AtomicBool::new(false),
            in_flight: AtomicU64::new(0),
            admitted: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
            idle: Notify::new(),
            token_throttle: TokenThrottle::new(ThrottleLimits::default()),
        })
    }

    /// Counts a request in, unless the instance is draining. The count is taken before the flag
    /// is read, so a request is either refused or seen by `wait_idle`.
    pub fn enter(self: &Arc<Self>) -> Option<InFlightGuard> {
        self.in_flight.fetch_add(1, Ordering::SeqCst);
        let guard = InFlightGuard {
            state: Arc::clone(self),
        };
        (!self.draining.load(Ordering::SeqCst)).then_some(guard)
    }

    /// The throttle of wrong `/health/drain` tokens.
    pub(crate) fn token_throttle(&self) -> &TokenThrottle {
        &self.token_throttle
    }

    /// Turns new inference work away from now on.
    pub fn begin(&self) {
        self.draining.store(true, Ordering::SeqCst);
    }

    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::SeqCst)
    }

    pub fn in_flight(&self) -> u64 {
        self.in_flight.load(Ordering::SeqCst)
    }

    pub fn backlog(&self) -> Backlog {
        Backlog {
            in_flight_requests: self.in_flight(),
            admitted_requests: self.admitted.load(Ordering::Relaxed),
            rejected_requests: self.rejected.load(Ordering::Relaxed),
        }
    }

    /// Waits until no request is in flight; `false` when `grace` ran out first.
    pub async fn wait_idle(&self, grace: Duration) -> bool {
        let idle = async {
            loop {
                let notified = self.idle.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if self.in_flight() == 0 {
                    return;
                }
                notified.await;
            }
        };
        tokio::time::timeout(grace, idle).await.is_ok()
    }

    /// Counts the end of one call: an admission refusal is `rejected`; a call that was neither
    /// refused by admission nor by the caller's own fault (authentication, malformed request) is
    /// `admitted`.
    pub(crate) fn tally(&self, error: Option<&AppError>) {
        let counter = match error {
            Some(AppError::Admission(_)) => &self.rejected,
            Some(error) if error.is_client_fault() => return,
            Some(_) | None => &self.admitted,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

/// The `X-Drain-Token` of the request is the configured token, compared in constant time.
fn token_matches(headers: &http::HeaderMap, expected: &SecretValue) -> bool {
    headers
        .get(DRAIN_TOKEN_HEADER)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|token| SecretValue::new(token) == *expected)
}

/// Who may read the operational counters: the holder of the drain token, or a caller with
/// platform administrative scope. An ordinary tenant key may not: the counters are the instance's, not
/// the tenant's.
async fn operator<A: ApiAuthentication + 'static>(
    http: &Http<A>,
    parts: &http::request::Parts,
    route: &str,
) -> Result<(), AppError> {
    if http
        .edge
        .drain_token
        .as_ref()
        .is_some_and(|expected| token_matches(&parts.headers, expected))
    {
        return Ok(());
    }
    let creds = credentials(&parts.headers)?;
    let ctx = http.context(parts, route)?;
    let actor = http
        .svc
        .auth
        .authenticate_admin(creds.as_ref(), &ctx)
        .await?;
    let platform_admin = actor.subject.grants.iter().any(|grant| {
        grant.role == Role::PlatformAdmin && matches!(grant.scope, RoleScope::Platform)
    });
    if platform_admin {
        Ok(())
    } else {
        Err(AppError::Auth(AuthError::Forbidden))
    }
}

async fn backlog<A: ApiAuthentication + 'static>(
    State(http): State<Arc<Http<A>>>,
    req: Request,
) -> Response {
    let (parts, _) = req.into_parts();
    traced(&http, &parts.headers, BACKLOG_PATH, |_| async {
        if let Err(error) = operator(&http, &parts, BACKLOG_PATH).await {
            return fail(&error, ErrorProtocol::OpenAi);
        }
        let counts = http.edge.drain.backlog();
        json_response(
            StatusCode::OK,
            &json!({
                "in_flight_requests": counts.in_flight_requests,
                "admitted_requests": counts.admitted_requests,
                "rejected_requests": counts.rejected_requests,
            }),
        )
    })
    .await
}

async fn shared_status<A: ApiAuthentication + 'static>(
    State(http): State<Arc<Http<A>>>,
    req: Request,
) -> Response {
    let (parts, _) = req.into_parts();
    traced(&http, &parts.headers, SHARED_STATUS_PATH, |_| async {
        if let Err(error) = operator(&http, &parts, SHARED_STATUS_PATH).await {
            return fail(&error, ErrorProtocol::OpenAi);
        }
        let report = http.edge.shared_status.report().await;
        json_response(
            StatusCode::OK,
            &json!({
                "shared_health_enabled": report.shared_health_enabled,
                "redis_available": report.redis_available,
                "cooling_deployments": report.cooling_deployments,
            }),
        )
    })
    .await
}

/// Not configured: 404. The token is compared in constant time before anything else, so the right
/// one always works; a wrong or missing one is 401, and 429 once its address or all addresses
/// together used up their budget of wrong tokens ([`TokenThrottle`]).
/// The instance then refuses new inference work and waits for the work in flight to end or for
/// `shutdown_grace`.
async fn drain<A: ApiAuthentication + 'static>(
    State(http): State<Arc<Http<A>>>,
    req: Request,
) -> Response {
    let (parts, _) = req.into_parts();
    traced(&http, &parts.headers, DRAIN_PATH, |_| async {
        let Some(expected) = &http.edge.drain_token else {
            return StatusCode::NOT_FOUND.into_response();
        };
        if !token_matches(&parts.headers, expected) {
            let ip = match http.context(&parts, DRAIN_PATH) {
                Ok(ctx) => ctx.client_ip,
                Err(error) => return fail(&error, ErrorProtocol::OpenAi),
            };
            let throttle = http.edge.drain.token_throttle();
            if let Some(wait) = throttle.refused(ip, Instant::now()) {
                return fail(
                    &AppError::EdgeRateLimited {
                        retry_after: Some(wait),
                    },
                    ErrorProtocol::OpenAi,
                );
            }
            throttle.failed(ip, Instant::now());
            return fail(
                &AppError::Auth(AuthError::Unauthenticated),
                ErrorProtocol::OpenAi,
            );
        }
        let state = &http.edge.drain;
        state.begin();
        let before = state.in_flight();
        let idle = state.wait_idle(http.edge.drain_timeout).await;
        let remaining = state.in_flight();
        let drained = before.saturating_sub(remaining);
        tracing::info!(drained, remaining, idle, "drain requested");
        let body = if idle {
            json!({"status": "drained", "drained_requests": drained})
        } else {
            json!({"status": "timeout", "drained_requests": drained, "remaining_requests": remaining})
        };
        json_response(StatusCode::OK, &body)
    })
    .await
}

/// `GET /health/backlog`, `/health/drain` and `/health/shared-status` (D34), mounted by the
/// inference router, with `GET /v1/openapi.json`. `backlog` and `shared-status` need the drain
/// token or administrative scope; the document needs any valid gateway credential.
pub(crate) fn inference_health<A: ApiAuthentication + 'static>() -> Router<Arc<Http<A>>> {
    Router::new()
        .route(BACKLOG_PATH, get(backlog::<A>))
        .route(DRAIN_PATH, get(drain::<A>))
        .route(SHARED_STATUS_PATH, get(shared_status::<A>))
        .route(OPENAPI_PATH, get(data_plane_document::<A>))
}
