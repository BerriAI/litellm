//! The inference surface over HTTP (plan Task 25): request ids, the Azure-style aliases, the
//! unauthenticated `event_logging` route, body limits, `/v1/models`, and the contract that a
//! handler returning a stream does not cancel the call.
//!
//! The router is the real one over the pipeline rig: real PostgreSQL and Redis, the real
//! authenticator and admission. Success paths use the `StubChat` of the D2 exception (plan
//! E-T21-1): its usage only drives this repository's settlement and header arithmetic and
//! imitates no provider's bytes.

use std::collections::BTreeSet;
use std::convert::Infallible;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::ConnectInfo;
use axum::http::{HeaderMap, Request, StatusCode, header};
use futures_util::StreamExt;
use litellm_api_http::client_ip::TrustedProxies;
use litellm_api_http::inbound::{InboundConfig, Plane, apply};
use litellm_api_http::inference::{
    AgentChatEntry, AuthHeaderNames, EVENT_LOGGING_MAX_BYTES, Edge, ToolLoopSlot, router,
};
use litellm_api_http::jobs::attach_runs;
use litellm_api_http::ops::DrainState;
use litellm_api_http::realtime::RealtimeEdge;
use litellm_app::inference::models::Models;
use litellm_app::jobs::runs::{
    AssistantsRunsEndpoint, AssistantsRunsService, EvalRunsEndpoint, EvalRunsService,
    InteractionsBackground, InteractionsService,
};
use litellm_app::mcp::round::ToolLoopEntry;
use litellm_app::ops::edge::{EventLogGate, EventLogThrottle, SharedStatus};
use litellm_app::ops::{Readiness, ReadinessConfig, ReadinessHandle, ReadinessWriter};
use litellm_app::pricing::versions::{PriceBook, StoredPriceBook};
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::ids::{DeploymentId, RequestId};
use litellm_domain::ratelimit::LimitCheck;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_infra_postgres::admin_pricing::PgPricingAdminRepo;
use litellm_infra_postgres::audit::PgAuditSink;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::models::PgDiscoveryRepo;
use litellm_infra_redis::{KeySpace, RedisClient, RedisConfig, RedisLimiter, RedisMode};
use litellm_ports::limits::{AuthFailureScope, RateLimiter};
use litellm_test_suite::redis::TestRedis;
use litellm_test_suite::spans::SpanCapture;
use litellm_test_suite::tenant::GroupPolicy;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use tower::ServiceExt;

use super::send;
use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::{
    Rig, STUB, STUB_COUNT, STUB_EMBED, TOKENIZING, chat, closed_base, closed_port, public_base,
};
use crate::support::bounded;

const PRICED_MODEL: &str = "gpt-4o";
const MAX_BODY: usize = 33_554_432;

struct NoAuthHeaders;

impl AuthHeaderNames for NoAuthHeaders {
    fn identity(&self) -> Vec<String> {
        Vec::new()
    }

    fn webhook(&self) -> Vec<String> {
        Vec::new()
    }
}
const PEER: SocketAddr = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(10, 1, 2, 3)), 40_000);
const CHAT: &str = "/v1/chat/completions";
const MIB: usize = 1_048_576;

pub(super) struct Site {
    pub(super) rig: Rig,
    pub(super) app: Router,
    pub(super) drain: Arc<DrainState>,
    pub(super) readiness: ReadinessHandle,
    pub(super) readiness_writer: ReadinessWriter,
    gate: Arc<dyn EventLogGate>,
    shared: Arc<SharedStatus>,
}

pub(super) fn edge(
    rig: &Rig,
    gate: Arc<dyn EventLogGate>,
    shared: Arc<SharedStatus>,
    drain: Arc<DrainState>,
    drain_token: Option<&str>,
    shutdown_grace: Duration,
) -> Edge {
    Edge {
        models: Arc::new(Models::new(
            rig.services().snapshot.clone(),
            Arc::new(PgDiscoveryRepo::new(rig.pools())),
            Arc::new(SystemClock),
        )),
        event_log: gate,
        shared_status: shared,
        drain,
        trusted_proxies: TrustedProxies {
            cidrs: Vec::new(),
            xff_hops: 1,
        },
        auth_headers: Arc::new(NoAuthHeaders),
        max_body_bytes: MAX_BODY,
        body_idle_timeout: Duration::from_secs(30),
        body_read_timeout: Duration::from_secs(120),
        event_logging_body_timeout: Duration::from_secs(5),
        drain_token: drain_token.map(SecretValue::new),
        drain_timeout: shutdown_grace,
        shutdown: CancellationToken::new(),
        realtime: RealtimeEdge::new(Arc::new(PgAuditSink::new(rig.pools()))),
        agents: None,
        tool_loop: Default::default(),
        request_log: None,
        rag_limits: litellm_app::inference::rag::RagQueryLimits::default(),
    }
}

fn throttle(redis: &TestRedis, client: RedisClient, per_minute: u64) -> Arc<dyn EventLogGate> {
    Arc::new(EventLogThrottle::new(
        Arc::new(RedisLimiter::new(
            client,
            KeySpace::new(redis.prefix()),
            Duration::from_secs(30),
        )),
        per_minute,
    ))
}

/// `app` with the eval run, assistants run and interactions services its job routes read, built
/// over the services of `rig` as the server builds them.
fn with_runs(rig: &Rig, app: Router) -> Router {
    let svc = rig.services();
    let registry = Arc::clone(&svc.providers);
    let budget = Duration::from_secs(60);
    let eval_endpoint = Arc::new(EvalRunsEndpoint::new(
        Arc::clone(&registry),
        Timeouts::default(),
        budget,
    ));
    let run_endpoint = Arc::new(AssistantsRunsEndpoint::new(
        Arc::clone(&registry),
        Timeouts::default(),
        budget,
    ));
    let interaction_endpoint = Arc::new(InteractionsBackground::new(
        registry,
        Timeouts::default(),
        budget,
    ));
    let book: Arc<dyn PriceBook> = Arc::new(StoredPriceBook::new(
        PgCatalogStore::new(rig.pools(), Arc::new(UlidGen)),
        PgPricingAdminRepo::new(rig.pools()),
    ));
    attach_runs(
        app,
        Arc::new(EvalRunsService::new(
            Arc::clone(&svc.jobs),
            eval_endpoint,
            Arc::clone(&svc.resources),
            svc.snapshot.clone(),
            Arc::clone(&svc.clock),
        )),
        Arc::new(AssistantsRunsService::new(
            Arc::clone(&svc.jobs),
            run_endpoint,
            Arc::clone(&svc.resources),
            svc.snapshot.clone(),
            book,
            Arc::clone(&svc.clock),
        )),
        Arc::new(InteractionsService::new(
            Arc::clone(&svc.jobs),
            interaction_endpoint,
            Arc::clone(&svc.resources),
            svc.snapshot.clone(),
            Arc::clone(&svc.clock),
        )),
    )
}

impl Site {
    pub(super) async fn open(case: &str, setup: Setup, event_log_per_minute: u64) -> Site {
        let rig = Rig::open(case, setup).await;
        let gate: Arc<dyn EventLogGate> =
            Arc::new(EventLogThrottle::new(rig.limiter(), event_log_per_minute));
        let (readiness_writer, readiness) = Readiness::new(
            ReadinessConfig {
                config_deadline: Duration::from_secs(120),
                probe_max_age: Duration::from_secs(15),
                loaded_keks: Default::default(),
            },
            Arc::new(SystemClock),
            rig.services().snapshot.clone(),
        );
        let shared = Arc::new(SharedStatus::new(
            rig.services().snapshot.clone(),
            rig.health_view(),
            readiness.clone(),
            true,
        ));
        let drain = DrainState::new();
        let app = with_runs(
            &rig,
            router(
                rig.services(),
                edge(
                    &rig,
                    Arc::clone(&gate),
                    Arc::clone(&shared),
                    Arc::clone(&drain),
                    None,
                    Duration::from_secs(1),
                ),
            ),
        );
        Site {
            rig,
            app,
            drain,
            readiness,
            readiness_writer,
            gate,
            shared,
        }
    }

    /// A router over the same services whose request log hook is `hook`.
    pub(super) fn app_with_request_log(
        &self,
        hook: Arc<litellm_app::request_log::RequestLogHook>,
    ) -> Router {
        router(
            self.rig.services(),
            Edge {
                request_log: Some(hook),
                ..edge(
                    &self.rig,
                    Arc::clone(&self.gate),
                    Arc::clone(&self.shared),
                    DrainState::new(),
                    None,
                    Duration::from_secs(1),
                )
            },
        )
    }

    /// A router over the same services with `realtime` as the realtime edge, writing the request
    /// log through `request_log` when there is one.
    pub(super) fn app_with_realtime(
        &self,
        realtime: RealtimeEdge,
        request_log: Option<Arc<litellm_app::request_log::RequestLogHook>>,
    ) -> Router {
        router(
            self.rig.services(),
            Edge {
                realtime,
                request_log,
                ..edge(
                    &self.rig,
                    Arc::clone(&self.gate),
                    Arc::clone(&self.shared),
                    DrainState::new(),
                    None,
                    Duration::from_secs(1),
                )
            },
        )
    }

    /// A router over the same services whose chat route hands `a2a/<agent>` models to `agents`.
    pub(super) fn app_with_agents(&self, agents: Arc<dyn AgentChatEntry>) -> Router {
        router(
            self.rig.services(),
            Edge {
                agents: Some(agents),
                request_log: None,
                ..edge(
                    &self.rig,
                    Arc::clone(&self.gate),
                    Arc::clone(&self.shared),
                    DrainState::new(),
                    None,
                    Duration::from_secs(1),
                )
            },
        )
    }

    /// A router over the same services whose chat and Responses routes hand requests that name
    /// MCP tools of the gateway to `entry`.
    pub(super) fn app_with_tool_loop(&self, entry: Arc<dyn ToolLoopEntry>) -> Router {
        let tool_loop = ToolLoopSlot::default();
        tool_loop.set(entry);
        router(
            self.rig.services(),
            Edge {
                tool_loop,
                request_log: None,
                ..edge(
                    &self.rig,
                    Arc::clone(&self.gate),
                    Arc::clone(&self.shared),
                    DrainState::new(),
                    None,
                    Duration::from_secs(1),
                )
            },
        )
    }

    /// [`Site::app_with_agents`] with `hook` as the request log.
    pub(super) fn app_with_agents_logged(
        &self,
        agents: Arc<dyn AgentChatEntry>,
        hook: Arc<litellm_app::request_log::RequestLogHook>,
    ) -> Router {
        router(
            self.rig.services(),
            Edge {
                agents: Some(agents),
                request_log: Some(hook),
                ..edge(
                    &self.rig,
                    Arc::clone(&self.gate),
                    Arc::clone(&self.shared),
                    DrainState::new(),
                    None,
                    Duration::from_secs(1),
                )
            },
        )
    }

    /// Another router over the same services, with its own draining state.
    pub(super) fn app_with(
        &self,
        drain: Arc<DrainState>,
        drain_token: Option<&str>,
        shutdown_grace: Duration,
    ) -> Router {
        router(
            self.rig.services(),
            edge(
                &self.rig,
                Arc::clone(&self.gate),
                Arc::clone(&self.shared),
                drain,
                drain_token,
                shutdown_grace,
            ),
        )
    }

    pub(super) async fn stub_group(&mut self, name: &str) -> litellm_domain::ids::ModelGroupId {
        let group = self
            .rig
            .group(name, ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        self.rig
            .deployment(group, STUB, closed_base(), PRICED_MODEL)
            .await;
        self.rig.publish().await;
        group
    }

    pub(super) fn key(&self) -> &str {
        self.rig.stack.key.secret.expose()
    }

    pub(super) async fn close(self) {
        self.rig.close().await;
    }
}

pub(super) fn request(method: &str, path: &str, key: Option<&str>, body: Body) -> Request<Body> {
    let mut builder = Request::builder()
        .method(method)
        .uri(path)
        .extension(ConnectInfo(PEER));
    if let Some(key) = key {
        builder = builder.header(header::AUTHORIZATION, format!("Bearer {key}"));
    }
    builder.body(body).unwrap()
}

pub(super) fn post_json(path: &str, key: Option<&str>, body: &Value) -> Request<Body> {
    let mut req = request("POST", path, key, Body::from(body.to_string()));
    req.headers_mut().insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static("application/json"),
    );
    req
}

pub(super) fn with_headers(mut req: Request<Body>, headers: &[(&str, &str)]) -> Request<Body> {
    for (name, value) in headers {
        req.headers_mut().append(
            header::HeaderName::from_bytes(name.as_bytes()).unwrap(),
            header::HeaderValue::from_str(value).unwrap(),
        );
    }
    req
}

pub(super) fn json_of(bytes: &Bytes) -> Value {
    serde_json::from_slice(bytes).unwrap()
}

pub(super) fn header_of<'a>(headers: &'a HeaderMap, name: &str) -> &'a str {
    headers.get(name).unwrap().to_str().unwrap()
}

fn endless(chunk: usize, pulled: &Arc<AtomicUsize>) -> Body {
    let payload = Bytes::from(vec![b'x'; chunk]);
    let pulled = Arc::clone(pulled);
    Body::from_stream(futures_util::stream::repeat_with(move || {
        pulled.fetch_add(1, Ordering::SeqCst);
        Ok::<Bytes, Infallible>(payload.clone())
    }))
}

#[tokio::test]
async fn request_id_generated_and_client_id_recorded() {
    bounded(async {
        let spans = SpanCapture::install();
        let mut site = Site::open("http_request_id", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let key = site.key();
        let traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";

        let valid = with_headers(
            post_json(CHAT, Some(key), &chat("alpha")),
            &[
                ("x-request-id", "client-abc-123"),
                ("traceparent", traceparent),
                ("tracestate", "vendor=a"),
            ],
        );
        let (status, headers, _) = send(&site.app, valid).await;
        assert_eq!(status, StatusCode::OK);
        let issued = header_of(&headers, "x-request-id");
        assert!(issued.starts_with("req_"));
        assert_ne!(issued, "client-abc-123");
        let issued: RequestId = issued.parse().unwrap();
        let (operations, _) = site.rig.attempts(issued).await;
        assert!(
            operations > 0,
            "the pipeline ran under the id of the response header"
        );

        let long_id = "a".repeat(300);
        let ignored = with_headers(
            post_json(CHAT, Some(key), &chat("alpha")),
            &[("x-request-id", &long_id)],
        );
        let (status, headers, _) = send(&site.app, ignored).await;
        assert_eq!(status, StatusCode::OK);
        assert!(header_of(&headers, "x-request-id").starts_with("req_"));

        let spaced = with_headers(
            post_json(CHAT, Some(key), &chat("alpha")),
            &[("x-request-id", "has a space")],
        );
        let (_, headers, _) = send(&site.app, spaced).await;
        assert!(header_of(&headers, "x-request-id").starts_with("req_"));

        let closed = spans.closed("http.request");
        assert_eq!(closed.len(), 3);
        assert_eq!(
            closed[0].get("client_request_id").unwrap(),
            "client-abc-123"
        );
        assert_eq!(closed[0].get("traceparent").unwrap(), traceparent);
        assert_eq!(closed[0].get("tracestate").unwrap(), "vendor=a");
        assert_eq!(
            closed[1].get("client_request_id").unwrap(),
            &"a".repeat(128),
            "a long client id is cut, not rejected"
        );
        assert!(
            !closed[2].contains_key("client_request_id"),
            "an id that is not visible ASCII is not recorded"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn invalid_trace_context_is_ignored() {
    bounded(async {
        let spans = SpanCapture::install();
        let mut site = Site::open("http_trace_context", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let key = site.key();
        let invalid = [
            "00-00000000000000000000000000000000-00f067aa0ba902b7-01",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01",
            "ff-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            "00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01-extra",
            "not a traceparent",
        ];
        for traceparent in invalid {
            let req = with_headers(
                post_json(CHAT, Some(key), &chat("alpha")),
                &[("traceparent", traceparent), ("tracestate", "vendor=a")],
            );
            assert_eq!(
                send(&site.app, req).await.0,
                StatusCode::OK,
                "{traceparent}"
            );
        }
        let closed = spans.closed("http.request");
        assert_eq!(closed.len(), invalid.len());
        for (fields, traceparent) in closed.iter().zip(invalid) {
            assert!(
                !fields.contains_key("traceparent"),
                "{traceparent} is not a valid traceparent"
            );
            assert!(
                !fields.contains_key("tracestate"),
                "tracestate is ignored without a valid traceparent"
            );
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn alias_model_from_path_conflict_400() {
    bounded(async {
        let mut site = Site::open("http_alias", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let key = site.key();
        let messages = json!([{"role": "user", "content": "hi"}]);

        let conflict = post_json(
            "/openai/deployments/alpha/chat/completions",
            Some(key),
            &json!({"model": "beta", "messages": messages}),
        );
        let (status, _, body) = send(&site.app, conflict).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(json_of(&body)["error"]["code"], "invalid_request");
        assert_eq!(site.rig.stub.calls.load(Ordering::SeqCst), 0);

        let same = post_json(
            "/openai/deployments/alpha/chat/completions",
            Some(key),
            &json!({"model": "alpha", "messages": messages}),
        );
        assert_eq!(send(&site.app, same).await.0, StatusCode::OK);
        let absent = post_json(
            "/openai/deployments/alpha/chat/completions",
            Some(key),
            &json!({"messages": messages}),
        );
        assert_eq!(send(&site.app, absent).await.0, StatusCode::OK);
        let engines = post_json(
            "/engines/alpha/chat/completions",
            Some(key),
            &json!({"messages": messages}),
        );
        assert_eq!(send(&site.app, engines).await.0, StatusCode::OK);
        let engines_conflict = post_json(
            "/engines/alpha/chat/completions",
            Some(key),
            &json!({"model": "beta", "messages": messages}),
        );
        assert_eq!(
            send(&site.app, engines_conflict).await.0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(site.rig.stub.calls.load(Ordering::SeqCst), 3);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn errors_follow_the_request_protocol() {
    bounded(async {
        let site = Site::open("http_error_dialect", Setup::default(), 100).await;
        let anthropic = request("POST", "/v1/messages", None, Body::from("{}"));
        let (status, headers, body) = send(&site.app, anthropic).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert!(header_of(&headers, "x-request-id").starts_with("req_"));
        let body = json_of(&body);
        assert_eq!(body["type"], "error");
        assert_eq!(body["error"]["type"], "authentication_error");

        let openai = request("POST", CHAT, None, Body::from("{}"));
        let (status, _, body) = send(&site.app, openai).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(json_of(&body)["error"]["code"], "unauthenticated");

        let key = site.key();
        let disagreeing = with_headers(
            post_json(CHAT, Some(key), &chat("alpha")),
            &[("x-litellm-api-key", "sk-another-key")],
        );
        assert_eq!(
            send(&site.app, disagreeing).await.0,
            StatusCode::UNAUTHORIZED
        );
        site.close().await;
    })
    .await;
}

const EVENT_LOGGING: &str = "/api/event_logging/batch";

#[tokio::test]
async fn event_logging_is_unauthenticated_and_bounded() {
    bounded(async {
        let site = Site::open("http_event_logging", Setup::default(), 100).await;
        let path = EVENT_LOGGING;

        let not_json = request("POST", path, None, Body::from("not json {{"));
        let (status, headers, body) = send(&site.app, not_json).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json_of(&body), json!({"status": "ok"}));
        assert!(header_of(&headers, "x-request-id").starts_with("req_"));

        let at_limit = request(
            "POST",
            path,
            None,
            Body::from(vec![0u8; EVENT_LOGGING_MAX_BYTES]),
        );
        assert_eq!(send(&site.app, at_limit).await.0, StatusCode::OK);

        let declared = with_headers(
            request(
                "POST",
                path,
                None,
                Body::from(vec![0u8; EVENT_LOGGING_MAX_BYTES + 1]),
            ),
            &[("content-length", &(EVENT_LOGGING_MAX_BYTES + 1).to_string())],
        );
        let (status, _, body) = send(&site.app, declared).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(json_of(&body)["error"]["type"], "request_too_large");

        let pulled = Arc::new(AtomicUsize::new(0));
        let streamed = request("POST", path, None, endless(64 * 1024, &pulled));
        let (status, _, _) = send(&site.app, streamed).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert!(
            pulled.load(Ordering::SeqCst) <= EVENT_LOGGING_MAX_BYTES / (64 * 1024) + 2,
            "the body is cut as it is read, not read to its end"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn event_logging_is_limited_per_ip() {
    bounded(async {
        let site = Site::open("http_event_limit", Setup::default(), 3).await;
        for _ in 0..3 {
            let req = request("POST", EVENT_LOGGING, None, Body::from("{}"));
            assert_eq!(send(&site.app, req).await.0, StatusCode::OK);
        }
        let spoofed = with_headers(
            request("POST", EVENT_LOGGING, None, Body::from("{}")),
            &[("x-forwarded-for", "203.0.113.77")],
        );
        let (status, headers, body) = send(&site.app, spoofed).await;
        assert_eq!(
            status,
            StatusCode::TOO_MANY_REQUESTS,
            "X-Forwarded-For does not move the limit"
        );
        assert_eq!(json_of(&body)["error"]["type"], "rate_limit_error");
        assert!(headers.contains_key(header::RETRY_AFTER));
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn event_logging_saturation_does_not_throttle_authentication() {
    bounded(async {
        let site = Site::open("http_event_auth", Setup::default(), 25).await;
        for _ in 0..25 {
            let req = request("POST", EVENT_LOGGING, None, Body::from("{}"));
            assert_eq!(send(&site.app, req).await.0, StatusCode::OK);
        }
        let limited = request("POST", EVENT_LOGGING, None, Body::from("{}"));
        assert_eq!(
            send(&site.app, limited).await.0,
            StatusCode::TOO_MANY_REQUESTS
        );
        let auth_failures = AuthFailureScope::Ip(PEER.ip());
        assert_eq!(
            site.rig
                .limiter()
                .hit_counter(&auth_failures, 19)
                .await
                .unwrap(),
            LimitCheck::Admit,
            "event_logging requests are not counted as authentication failures of the IP"
        );
        let mut wrong = site.key().to_owned();
        wrong.pop();
        wrong.push(if site.key().ends_with('a') { 'b' } else { 'a' });
        for _ in 0..3 {
            let req = post_json(CHAT, Some(&wrong), &chat("alpha"));
            assert_eq!(
                send(&site.app, req).await.0,
                StatusCode::UNAUTHORIZED,
                "a wrong key is still a 401, never the throttle of event_logging"
            );
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn event_logging_fails_closed_when_the_throttle_is_down() {
    bounded(async {
        let site = Site::open("http_event_closed", Setup::default(), 100).await;
        let dead_redis = TestRedis::new("http_event_closed-dead").unwrap();
        let dead_client = RedisClient::connect_lazy(RedisConfig::new(RedisMode::Single {
            url: SecretValue::new(format!("redis://127.0.0.1:{}", closed_port())),
        }));
        let failing = router(
            site.rig.services(),
            edge(
                &site.rig,
                throttle(&dead_redis, dead_client, 5),
                Arc::new(SharedStatus::new(
                    site.rig.services().snapshot.clone(),
                    site.rig.health_view(),
                    site.readiness.clone(),
                    true,
                )),
                DrainState::new(),
                None,
                Duration::from_secs(1),
            ),
        );
        let (status, headers, _) = send(
            &failing,
            request("POST", EVENT_LOGGING, None, Body::from("{}")),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::SERVICE_UNAVAILABLE,
            "an unreadable throttle refuses (fail closed)"
        );
        assert!(headers.contains_key(header::RETRY_AFTER));
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn payload_over_32mib_is_413() {
    bounded(async {
        let mut site = Site::open("http_payload", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let key = site.key();

        let pulled = Arc::new(AtomicUsize::new(0));
        let streamed = request("POST", CHAT, Some(key), endless(MIB, &pulled));
        let (status, headers, body) = send(&site.app, streamed).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert!(header_of(&headers, "x-request-id").starts_with("req_"));
        let body = json_of(&body);
        assert_eq!(body["error"]["code"], "payload_too_large");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(
            pulled.load(Ordering::SeqCst) <= MAX_BODY / MIB + 2,
            "reading stops at the limit"
        );

        let declared = with_headers(
            request("POST", "/v1/messages", Some(key), Body::from("{}")),
            &[("content-length", &(MAX_BODY + 1).to_string())],
        );
        let (status, _, body) = send(&site.app, declared).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(json_of(&body)["error"]["type"], "request_too_large");
        assert_eq!(site.rig.stub.calls.load(Ordering::SeqCst), 0);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn payload_limit_holds_behind_the_outer_body_limit() {
    bounded(async {
        let mut site = Site::open("http_payload_outer", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let key = site.key();
        let guarded = apply(
            site.app.clone(),
            litellm_api_http::ops::router(site.readiness.clone()),
            &InboundConfig {
                max_body_bytes: MAX_BODY,
                max_concurrency: 64,
                data_plane_cors_origins: Vec::new(),
                admin_cors_origins: Vec::new(),
                body_limit_exemption: litellm_api_http::inbound::BodyLimitExemption::none(),
            },
            Plane::DataPlane,
        );
        let pulled = Arc::new(AtomicUsize::new(0));
        let streamed = request("POST", CHAT, Some(key), endless(MIB, &pulled));
        let (status, _, body) = send(&guarded, streamed).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(
            json_of(&body)["error"]["code"],
            "payload_too_large",
            "the outer body limit still answers in the protocol's error shape"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn stream_return_does_not_cancel_the_call() {
    bounded(async {
        let mut site = Site::open("http_stream_cancel", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        site.rig.stall_next_stream();
        let key = site.key();
        let mut body = chat("alpha");
        body["stream"] = json!(true);

        let response = site
            .app
            .clone()
            .oneshot(post_json(CHAT, Some(key), &body))
            .await
            .unwrap();
        let (parts, resp_body) = response.into_parts();
        assert_eq!(parts.status, StatusCode::OK);
        assert_eq!(
            header_of(&parts.headers, "content-type"),
            "text/event-stream"
        );
        assert!(header_of(&parts.headers, "x-request-id").starts_with("req_"));
        let mut frames = resp_body.into_data_stream();
        let first = tokio::time::timeout(Duration::from_secs(10), frames.next())
            .await
            .unwrap();
        assert!(first.is_some());

        let quiet = Instant::now() + Duration::from_millis(600);
        while Instant::now() < quiet {
            if let Ok(next) = tokio::time::timeout(Duration::from_millis(100), frames.next()).await
            {
                assert!(
                    next.is_some(),
                    "the stream stays open while the upstream is silent"
                );
            }
        }
        assert_eq!(
            site.rig.upstream_streams_dropped(),
            0,
            "returning the response did not cancel the call"
        );
        assert_eq!(
            site.drain.in_flight(),
            1,
            "the stream counts as in flight until it ends"
        );

        drop(frames);
        let deadline = Instant::now() + Duration::from_secs(10);
        while site.rig.upstream_streams_dropped() == 0 || site.drain.in_flight() != 0 {
            assert!(
                Instant::now() < deadline,
                "a client that went away cancels the call"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        site.close().await;
    })
    .await;
}

pub(super) async fn trip(site: &Site, deployment: DeploymentId, cooldown_ms: u64) {
    use litellm_app::router::health::{Failure, Outcome};
    use litellm_ports::health::HealthKey;
    let key = HealthKey {
        deployment,
        captured: None,
        org: None,
    };
    let failure = Failure {
        status: 500,
        class: UpstreamErrorClass::Overloaded,
        single: false,
        lone: false,
        allowed_fails: None,
        cooldown_ms: cooldown_ms.try_into().unwrap(),
    };
    let view = site.rig.health_view();
    for _ in 0..6 {
        view.record(
            &key,
            Outcome::Failure {
                failure,
                probe: false,
            },
        );
    }
    view.flush().await;
}

#[tokio::test]
async fn retry_after_is_earliest_recovery() {
    bounded(async {
        let mut site = Site::open("http_retry_after", Setup::default(), 100).await;
        let group = site
            .rig
            .group("alpha", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        let soon = site
            .rig
            .deployment(group, STUB, closed_base(), PRICED_MODEL)
            .await;
        let late = site
            .rig
            .deployment(group, STUB, closed_base(), PRICED_MODEL)
            .await;
        site.rig.publish().await;
        trip(&site, soon, 30_000).await;
        trip(&site, late, 90_000).await;
        let key = site.key();

        let (status, headers, _) =
            send(&site.app, post_json(CHAT, Some(key), &chat("alpha"))).await;
        assert_eq!(
            status,
            StatusCode::TOO_MANY_REQUESTS,
            "every candidate cooling down is a wait, answered 429"
        );
        let seconds: u64 = header_of(&headers, "retry-after").parse().unwrap();
        assert!(
            (25..=30).contains(&seconds),
            "Retry-After is the earliest recovery ({seconds}s), not the latest"
        );
        let millis: u64 = header_of(&headers, "retry-after-ms").parse().unwrap();
        assert!(millis <= 30_000 && millis.div_ceil(1_000) == seconds);
        assert_eq!(site.rig.stub.calls.load(Ordering::SeqCst), 0);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn models_list_only_accessible_and_get_hides_existence() {
    bounded(async {
        let mut site = Site::open(
            "http_models",
            Setup {
                key_models: vec!["visible".to_owned(), "mine".to_owned()],
                ..Setup::default()
            },
            100,
        )
        .await;
        let visible = site
            .rig
            .group("visible", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        let narrowed = site
            .rig
            .group("narrowed", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        let ungranted = site.rig.ungranted_group("ungranted").await;
        let org = site.rig.org();
        let mine = site.rig.private_group(org, "mine").await;
        let other = site.rig.other_org().await;
        let foreign = site.rig.private_group(other, "foreign").await;
        for group in [visible, narrowed, ungranted, mine, foreign] {
            let base = if [mine, foreign].contains(&group) {
                public_base()
            } else {
                closed_base()
            };
            site.rig.deployment(group, STUB, base, PRICED_MODEL).await;
        }
        site.rig.bump_org(org).await;
        site.rig.publish().await;
        let key = site.key();

        let (status, headers, body) = send(
            &site.app,
            request("GET", "/v1/models", Some(key), Body::empty()),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(header_of(&headers, "x-request-id").starts_with("req_"));
        let body = json_of(&body);
        assert_eq!(body["object"], "list");
        let ids: BTreeSet<String> = body["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|model| model["id"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(
            ids,
            BTreeSet::from(["visible".to_owned(), "mine".to_owned()]),
            "only groups the key may use are listed"
        );
        assert_eq!(body["data"][0]["object"], "model");
        assert!(body["data"][0]["x_litellm"]["mode"].is_string(), "{body}");

        let get = |id: &'static str| {
            send(
                &site.app,
                request("GET", &format!("/v1/models/{id}"), Some(key), Body::empty()),
            )
        };
        assert_eq!(get("visible").await.0, StatusCode::OK);
        let (denied_status, _, denied) = get("ungranted").await;
        let (narrowed_status, _, narrowed_body) = get("narrowed").await;
        let (foreign_status, _, foreign_body) = get("foreign").await;
        let (missing_status, _, missing) = get("no-such-model").await;
        assert_eq!(missing_status, StatusCode::NOT_FOUND);
        for (status, found) in [
            (denied_status, &denied),
            (narrowed_status, &narrowed_body),
            (foreign_status, &foreign_body),
        ] {
            assert_eq!(
                status,
                StatusCode::NOT_FOUND,
                "a group the key may not use does not exist"
            );
            assert_eq!(found, &missing, "and answers exactly like an unknown name");
        }

        let (status, _, _) =
            send(&site.app, request("GET", "/v1/models", None, Body::empty())).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, _, body) = send(
            &site.app,
            request(
                "GET",
                "/v1/models/visible?expand=model_info",
                Some(key),
                Body::empty(),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(json_of(&body)["model_info"]["provider"].is_string());
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn openapi_document_needs_a_gateway_credential_and_is_the_subcommand_document() {
    bounded(async {
        let site = Site::open("http_openapi_auth", Setup::default(), 100).await;
        let key = site.key();

        let (status, _, _) = send(
            &site.app,
            request("GET", "/v1/openapi.json", None, Body::empty()),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "no credential is refused");
        let (status, _, _) = send(
            &site.app,
            request(
                "GET",
                "/v1/openapi.json",
                Some("sk-not-a-key"),
                Body::empty(),
            ),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::UNAUTHORIZED,
            "an unknown credential is refused"
        );

        let (status, headers, body) = send(
            &site.app,
            request("GET", "/v1/openapi.json", Some(key), Body::empty()),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(header_of(&headers, "content-type"), "application/json");
        let built = litellm_api_http::data_plane_openapi::data_plane_document().unwrap();
        assert_eq!(
            json_of(&body),
            serde_json::from_str::<Value>(&built).unwrap()
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn embeddings_and_count_tokens_routes_answer() {
    bounded(async {
        let mut site = Site::open("http_embeddings", Setup::default(), 100).await;
        let embedder = site
            .rig
            .group("embedder", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        site.rig
            .deployment(
                embedder,
                STUB_EMBED,
                closed_base(),
                "text-embedding-3-small",
            )
            .await;
        let native = site
            .rig
            .group("native", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        site.rig
            .deployment(native, STUB_COUNT, closed_base(), "claude-x")
            .await;
        let estimated = site
            .rig
            .group("estimated", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        site.rig
            .deployment(estimated, TOKENIZING, closed_base(), "mistral-small-latest")
            .await;
        site.rig.publish().await;
        let key = site.key();
        let embed = json!({ "model": "embedder", "input": ["1", "2"] });
        for path in ["/v1/embeddings", "/embeddings"] {
            let (status, headers, body) = send(&site.app, post_json(path, Some(key), &embed)).await;
            assert_eq!(status, StatusCode::OK, "{path}");
            assert_eq!(header_of(&headers, "x-litellm-model-group"), "embedder");
            assert!(header_of(&headers, "x-request-id").starts_with("req_"));
            let body = json_of(&body);
            assert_eq!(body["object"], "list");
            assert_eq!(body["data"].as_array().unwrap().len(), 2);
            assert_eq!(body["data"][1]["index"], 1);
        }
        for path in [
            "/openai/deployments/embedder/embeddings",
            "/engines/embedder/embeddings",
        ] {
            let (status, _, _) = send(
                &site.app,
                post_json(path, Some(key), &json!({ "input": ["1"] })),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{path}");
            let (status, _, body) = send(
                &site.app,
                post_json(
                    path,
                    Some(key),
                    &json!({ "model": "other", "input": ["1"] }),
                ),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{path}");
            assert_eq!(json_of(&body)["error"]["type"], "invalid_request_error");
        }
        let (status, _, _) = send(&site.app, post_json("/v1/embeddings", None, &embed)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, _, body) = send(
            &site.app,
            post_json(
                "/v1/embeddings",
                Some(key),
                &json!({ "model": "embedder", "input": [] }),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(json_of(&body)["error"]["type"], "invalid_request_error");

        let count = |model: &str| {
            post_json(
                "/v1/messages/count_tokens",
                Some(key),
                &json!({ "model": model, "messages": [{ "role": "user", "content": "hello" }] }),
            )
        };
        let (status, headers, body) = send(&site.app, count("native")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json_of(&body)["input_tokens"], 42);
        assert!(
            headers.get("x-litellm-token-count").is_none(),
            "an exact count is not marked"
        );
        let (status, headers, body) = send(&site.app, count("estimated")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(header_of(&headers, "x-litellm-token-count"), "estimated");
        assert!(json_of(&body)["input_tokens"].as_u64().unwrap() > 0);
        let (status, _, body) = send(&site.app, count("nobody")).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(
            json_of(&body)["type"],
            "error",
            "count_tokens speaks the Anthropic error shape"
        );
        let (status, _, _) = send(
            &site.app,
            post_json(
                "/v1/messages/count_tokens",
                None,
                &json!({ "model": "native" }),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(
            site.rig.stack.operations().await,
            4,
            "only the embeddings were billed"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_shutdown_token_cancels_a_stream_in_flight() {
    bounded(async {
        let mut site = Site::open("http_shutdown_token", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        site.rig.stall_next_stream();
        let shutdown = CancellationToken::new();
        let app = router(
            site.rig.services(),
            Edge {
                shutdown: shutdown.clone(),
                ..edge(
                    &site.rig,
                    Arc::clone(&site.gate),
                    Arc::clone(&site.shared),
                    Arc::clone(&site.drain),
                    None,
                    Duration::from_secs(1),
                )
            },
        );
        let mut body = chat("alpha");
        body["stream"] = json!(true);
        let response = app
            .oneshot(post_json(CHAT, Some(site.key()), &body))
            .await
            .unwrap();
        let mut frames = response.into_body().into_data_stream();
        let first = tokio::time::timeout(Duration::from_secs(10), frames.next())
            .await
            .unwrap();
        assert!(first.is_some());
        assert_eq!(site.rig.upstream_streams_dropped(), 0);

        shutdown.cancel();
        let deadline = Instant::now() + Duration::from_secs(10);
        while site.rig.upstream_streams_dropped() == 0 {
            assert!(
                Instant::now() < deadline,
                "the shutdown token did not cancel the call"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        drop(frames);
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_api_version_query_and_the_beta_header_reach_the_provider_call() {
    bounded(async {
        let mut site = Site::open("http_client_headers", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let key = site.key();
        let messages = json!([{"role": "user", "content": "hi"}]);

        let versioned = with_headers(
            post_json(
                "/openai/deployments/alpha/chat/completions?x=1&api-version=2024-10-21",
                Some(key),
                &json!({"messages": messages}),
            ),
            &[("anthropic-beta", "a-1")],
        );
        assert_eq!(send(&site.app, versioned).await.0, StatusCode::OK);
        let plain = post_json(
            "/openai/deployments/alpha/chat/completions",
            Some(key),
            &json!({"messages": messages}),
        );
        assert_eq!(send(&site.app, plain).await.0, StatusCode::OK);

        let seen = site
            .rig
            .stub
            .client_headers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        assert_eq!(
            seen,
            vec![
                litellm_ports::provider::ClientHeaders {
                    api_version: Some("2024-10-21".to_owned()),
                    anthropic_beta: Some("a-1".to_owned()),
                },
                litellm_ports::provider::ClientHeaders::default(),
            ]
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn completions_are_served_on_every_path_and_the_alias_path_names_the_model() {
    bounded(async {
        let mut site = Site::open("http_completions_paths", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let key = site.key();
        let paths = [
            "/v1/completions",
            "/engines/alpha/completions",
            "/openai/deployments/alpha/completions",
        ];
        for path in paths {
            let anonymous = post_json(path, None, &json!({"model": "alpha", "prompt": "hi"}));
            let (status, _, body) = send(&site.app, anonymous).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{path}");
            assert_eq!(json_of(&body)["error"]["code"], "unauthenticated", "{path}");
        }
        assert_eq!(site.rig.stub.calls.load(Ordering::SeqCst), 0);

        for path in paths {
            let body = json!({"model": "alpha", "prompt": "hi", "max_tokens": 5});
            let (status, _, answer) = send(&site.app, post_json(path, Some(key), &body)).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{path}: {}",
                String::from_utf8_lossy(&answer)
            );
            assert!(json_of(&answer)["choices"].is_array(), "{path}");
        }
        let absent = post_json(
            "/engines/alpha/completions",
            Some(key),
            &json!({"prompt": "hi", "max_tokens": 5}),
        );
        assert_eq!(send(&site.app, absent).await.0, StatusCode::OK);
        assert_eq!(site.rig.stub.calls.load(Ordering::SeqCst), 4);

        for path in &paths[1..] {
            let conflict = post_json(
                path,
                Some(key),
                &json!({"model": "beta", "prompt": "hi", "max_tokens": 5}),
            );
            let (status, _, body) = send(&site.app, conflict).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{path}");
            assert_eq!(json_of(&body)["error"]["code"], "invalid_request", "{path}");
        }
        assert_eq!(
            site.rig.stub.calls.load(Ordering::SeqCst),
            4,
            "a model that disagrees with the path never reaches the upstream"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn messages_route_answers_in_the_anthropic_shape_and_refuses_in_it() {
    bounded(async {
        let mut site = Site::open("http_messages_route", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let key = site.key();
        let body = json!({
            "model": "alpha",
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}]
        });

        let (status, _, answer) = send(&site.app, post_json("/v1/messages", None, &body)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(json_of(&answer)["error"]["type"], "authentication_error");
        assert_eq!(site.rig.stub.calls.load(Ordering::SeqCst), 0);

        let (status, headers, answer) =
            send(&site.app, post_json("/v1/messages", Some(key), &body)).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&answer)
        );
        assert!(header_of(&headers, "x-request-id").starts_with("req_"));
        let message = json_of(&answer);
        assert_eq!(message["type"], "message");
        assert_eq!(message["role"], "assistant");
        assert!(message["content"].is_array());
        assert!(message["usage"]["output_tokens"].is_number());
        assert_eq!(site.rig.stub.calls.load(Ordering::SeqCst), 1);

        let unknown = json!({"model": "nobody", "max_tokens": 8, "messages": body["messages"]});
        let (status, _, answer) =
            send(&site.app, post_json("/v1/messages", Some(key), &unknown)).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let refusal = json_of(&answer);
        assert_eq!(refusal["type"], "error");
        assert_eq!(refusal["error"]["type"], "not_found_error");

        let invalid = json!({"model": "alpha", "messages": []});
        let (status, _, answer) =
            send(&site.app, post_json("/v1/messages", Some(key), &invalid)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(json_of(&answer)["error"]["type"], "invalid_request_error");
        assert_eq!(
            site.rig.stub.calls.load(Ordering::SeqCst),
            1,
            "a refused call never reaches the upstream"
        );
        site.close().await;
    })
    .await;
}
