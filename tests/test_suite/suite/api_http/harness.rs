//! The harness routes over HTTP (plan P9 Task 25, design §8.23.6): the session key that works on
//! the `/harness/v1` inference routes and nowhere else, the SSE framing of a turn, and how every
//! refusal of the session service is rendered. Authentication is the real authenticator of the
//! pipeline rig, and the `/harness/v1` routes are the real inference handlers.
//!
//! D2 exception: the service behind `/v1/harness` is a typed stand-in that answers what the test
//! says and records what it was asked. The service itself is covered by `app::sandbox`.

use std::collections::VecDeque;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::ConnectInfo;
use axum::http::{HeaderMap, Request, StatusCode, header};
use futures_util::StreamExt;
use litellm_api_http::client_ip::TrustedProxies;
use litellm_api_http::inference::harness::{HarnessApi, router};
use litellm_app::sandbox::{
    CreateSession, HarnessFlows, SessionCaller, SessionError, StoredHarnessSession, TurnEvents,
    TurnInput,
};
use litellm_domain::ids::{ApiKeyId, HarnessSessionId, OrgId, SandboxProfileId, TeamId};
use litellm_domain::sandbox::harness::{Harness, Permission};
use litellm_domain::sandbox::harness_wire::{HarnessEventWire, StopReason};
use litellm_domain::sandbox::session::HarnessSessionState;
use serde_json::{Value, json};
use tokio_util::task::TaskTracker;
use ulid::Ulid;

use super::agents_list_routes::ViaServices;
use super::inference::{Site, json_of, post_json, request};
use super::send as send_from_peer;
use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::chat;
use crate::support::bounded;

const CANARY: &str = "canary-harness-7c41";

static NEXT_PEER: AtomicU32 = AtomicU32::new(1);

/// Each request comes from an address of its own, so that the refusals of one test never trip the
/// failure throttle of the next request.
async fn send(app: &Router, mut req: Request<Body>) -> (StatusCode, HeaderMap, Bytes) {
    let [_, _, high, low] = NEXT_PEER.fetch_add(1, Ordering::SeqCst).to_be_bytes();
    let peer = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(10, 2, high, low)), 40_000);
    req.extensions_mut().insert(ConnectInfo(peer));
    send_from_peer(app, req).await
}

#[derive(Default)]
struct Dropped(Arc<AtomicBool>);

impl Drop for Dropped {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[derive(Default)]
struct Stub {
    calls: Mutex<Vec<String>>,
    fail: Mutex<Option<SessionError>>,
    events: Mutex<Vec<HarnessEventWire>>,
    hang: AtomicBool,
    dropped: Arc<AtomicBool>,
    created: Mutex<Vec<CreateSession>>,
    paths: Mutex<Vec<String>>,
    turns: Mutex<Vec<TurnInput>>,
}

impl Stub {
    fn note(&self, what: &str) -> Result<(), SessionError> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(what.to_owned());
        match self
            .fail
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
        {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn called(&self) -> Vec<String> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

fn stored() -> StoredHarnessSession {
    let now = jiff::Timestamp::now();
    StoredHarnessSession {
        id: HarnessSessionId::new(Ulid::new()),
        org: OrgId::new(Ulid::new()),
        team: TeamId::new(Ulid::new()),
        owner_principal: format!("user:{CANARY}"),
        parent_key: Some(ApiKeyId::new(Ulid::new())),
        session_key: Some(ApiKeyId::new(Ulid::new())),
        harness: Harness::ClaudeCode,
        profile: SandboxProfileId::new(Ulid::new()),
        status: HarnessSessionState::Ready,
        native_session_id: Some("native-1".to_owned()),
        runner_id: Some(format!("runner-{CANARY}")),
        workspace_ref: Some(format!("volume-{CANARY}")),
        created_at: now,
        expires_at: now,
        last_turn_at: None,
        heartbeat_at: None,
        turn_started_at: None,
        billed_turns: 0,
        billed_seconds: 0,
        billing: None,
    }
}

impl HarnessFlows for Stub {
    async fn create(
        &self,
        _: &SessionCaller,
        request: CreateSession,
    ) -> Result<StoredHarnessSession, SessionError> {
        self.note("create")?;
        self.created
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(request);
        Ok(stored())
    }

    async fn get(
        &self,
        _: &SessionCaller,
        _: HarnessSessionId,
    ) -> Result<StoredHarnessSession, SessionError> {
        self.note("get")?;
        Ok(stored())
    }

    async fn delete(&self, _: &SessionCaller, _: HarnessSessionId) -> Result<(), SessionError> {
        self.note("delete")
    }

    async fn harnesses(&self, _: &SessionCaller) -> Result<Vec<Harness>, SessionError> {
        self.note("harnesses")?;
        Ok(vec![Harness::ToolLoop])
    }

    async fn turn(
        &self,
        _: &SessionCaller,
        _: HarnessSessionId,
        input: TurnInput,
    ) -> Result<TurnEvents, SessionError> {
        self.note("turn")?;
        self.turns
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(input);
        let events = self
            .events
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let state = (
            VecDeque::from(events),
            self.hang.load(Ordering::SeqCst),
            Dropped(Arc::clone(&self.dropped)),
        );
        Ok(Box::pin(futures_util::stream::unfold(
            state,
            |(mut queue, hang, flag)| async move {
                match queue.pop_front() {
                    Some(event) => Some((event, (queue, hang, flag))),
                    None if hang => std::future::pending().await,
                    None => None,
                }
            },
        )))
    }

    async fn answer_approval(
        &self,
        _: &SessionCaller,
        _: HarnessSessionId,
        _: &str,
        _: bool,
        _: Option<String>,
    ) -> Result<(), SessionError> {
        self.note("approval")
    }

    async fn interrupt(
        &self,
        _: &SessionCaller,
        _: HarnessSessionId,
    ) -> Result<StoredHarnessSession, SessionError> {
        self.note("interrupt")?;
        Ok(stored())
    }

    async fn read_file(
        &self,
        _: &SessionCaller,
        _: HarnessSessionId,
        path: &str,
    ) -> Result<Vec<u8>, SessionError> {
        self.note("read_file")?;
        self.paths
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(path.to_owned());
        Ok(b"file".to_vec())
    }
}

fn app(site: &Site, stub: &Arc<Stub>, max_body: usize) -> Router {
    let harness = router(HarnessApi {
        auth: Arc::new(ViaServices(site.rig.services())),
        service: Arc::clone(stub),
        trusted_proxies: TrustedProxies {
            cidrs: Vec::new(),
            xff_hops: 1,
        },
        identity_header_names: Vec::new(),
        webhook_header_names: Vec::new(),
        max_body_bytes: max_body,
        tasks: TaskTracker::new(),
    });
    site.app.clone().merge(harness)
}

fn sessions(id: HarnessSessionId, tail: &str) -> String {
    format!("/v1/harness/sessions/{id}{tail}")
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn session_key_works_on_harness_v1_inference_routes_and_nowhere_else() {
    bounded(async {
        let mut site = Site::open("http_harness_acl", Setup::default(), 100).await;
        site.stub_group("alpha").await;
        let confined = site.rig.session_key("confined", true).await;
        let by_kind = site.rig.session_key("by-kind", false).await;
        let standard = site.key().to_owned();
        let stub = Arc::new(Stub::default());
        let app = app(&site, &stub, 1 << 20);
        let id = stored().id;
        let body = chat("alpha");

        for key in [confined.expose(), by_kind.expose()] {
            let (status, _, bytes) =
                send(&app, post_json("/harness/v1/chat/completions", Some(key), &body)).await;
            assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
            let (status, _, _) = send(
                &app,
                request("GET", "/harness/v1/models", Some(key), Body::empty()),
            )
            .await;
            assert_eq!(status, StatusCode::OK);
            let (status, _, _) = send(
                &app,
                request("GET", "/harness/v1/models/alpha", Some(key), Body::empty()),
            )
            .await;
            assert_eq!(status, StatusCode::OK);
            for path in [
                "/harness/v1/completions",
                "/harness/v1/messages",
                "/harness/v1/messages/count_tokens",
                "/harness/v1/responses",
                "/harness/v1/embeddings",
            ] {
                let (status, _, _) = send(&app, post_json(path, Some(key), &json!({}))).await;
                assert_eq!(
                    status,
                    StatusCode::BAD_REQUEST,
                    "{path}: mounted, authenticated, and refused for its empty body"
                );
            }
        }
        assert_eq!(site.rig.stub.calls.load(Ordering::SeqCst), 2);

        let refused = |status: StatusCode, what: &str| {
            assert_eq!(status, StatusCode::FORBIDDEN, "{what}");
        };
        for key in [confined.expose(), by_kind.expose()] {
            for path in [
                "/v1/chat/completions",
                "/v1/completions",
                "/v1/messages",
                "/v1/messages/count_tokens",
                "/v1/responses",
                "/v1/embeddings",
            ] {
                let (status, _, _) = send(&app, post_json(path, Some(key), &body)).await;
                refused(status, path);
            }
            for path in ["/v1/models", "/v1/models/alpha", "/utils/model_info"] {
                let (status, _, _) =
                    send(&app, request("GET", path, Some(key), Body::empty())).await;
                refused(status, path);
            }
            let (status, _, _) = send(
                &app,
                post_json(
                    "/v1/harness/sessions",
                    Some(key),
                    &json!({"harness": "claude_code", "profile": Ulid::new().to_string(), "model": "alpha"}),
                ),
            )
            .await;
            refused(status, "create a session");
            for (method, path) in [
                ("GET", sessions(id, "")),
                ("DELETE", sessions(id, "")),
                ("POST", sessions(id, "/turns")),
                ("POST", sessions(id, "/interrupt")),
                ("POST", sessions(id, "/approvals/ap-1")),
                ("GET", sessions(id, "/files/a.txt")),
                ("GET", "/v1/harness/capabilities".to_owned()),
            ] {
                let (status, _, _) = send(
                    &app,
                    post_json_or_get(method, &path, key, &json!({"prompt": "x", "allow": true})),
                )
                .await;
                refused(status, &path);
            }
        }
        assert_eq!(site.rig.stub.calls.load(Ordering::SeqCst), 2);
        assert!(stub.called().is_empty(), "{:?}", stub.called());

        for path in HARNESS_ROUTES {
            let (status, _, _) = send(&app, post_json(path, Some(&standard), &body)).await;
            refused(status, path);
        }
        let (status, _, _) = send(
            &app,
            request("GET", "/harness/v1/models", Some(&standard), Body::empty()),
        )
        .await;
        refused(status, "a standard key on /harness/v1/models");
        assert_eq!(site.rig.stub.calls.load(Ordering::SeqCst), 2);

        let (status, _, _) = send(
            &app,
            request(
                "GET",
                "/v1/harness/capabilities",
                Some(&standard),
                Body::empty(),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(stub.called(), ["harnesses"]);
        site.close().await;
    })
    .await;
}

const HARNESS_ROUTES: [&str; 6] = [
    "/harness/v1/chat/completions",
    "/harness/v1/completions",
    "/harness/v1/messages",
    "/harness/v1/messages/count_tokens",
    "/harness/v1/responses",
    "/harness/v1/embeddings",
];

fn post_json_or_get(method: &str, path: &str, key: &str, body: &Value) -> Request<Body> {
    if method == "GET" || method == "DELETE" {
        request(method, path, Some(key), Body::empty())
    } else {
        post_json(path, Some(key), body)
    }
}

fn frames(text: &str) -> Vec<(String, Value)> {
    text.split("\n\n")
        .filter(|frame| !frame.is_empty())
        .map(|frame| {
            let (name, data) = frame.split_once('\n').unwrap();
            (
                name.strip_prefix("event: ").unwrap().to_owned(),
                serde_json::from_str(data.strip_prefix("data: ").unwrap()).unwrap(),
            )
        })
        .collect()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn turns_stream_emits_events_in_order_and_ends_with_a_stop_reason() {
    bounded(async {
        let site = Site::open("http_harness_turns", Setup::default(), 100).await;
        let stub = Arc::new(Stub::default());
        *stub.events.lock().unwrap() = vec![
            HarnessEventWire::Text {
                delta: "he".to_owned(),
            },
            HarnessEventWire::ToolCall {
                id: "t1".to_owned(),
                name: "bash".to_owned(),
                native_name: "Bash".to_owned(),
                input: json!({"cmd": "ls"}),
                builtin: true,
            },
            HarnessEventWire::Done {
                stop_reason: StopReason::MaxTurns,
                text: "he".to_owned(),
                native_session_id: None,
                elapsed_ms: 5,
            },
        ];
        let app = app(&site, &stub, 1 << 20);
        let id = stored().id;
        let turn = json!({"prompt": "list files", "max_turns": 3, "timeout_s": 60});

        let (status, headers, bytes) = send(
            &app,
            post_json(&sessions(id, "/turns"), Some(site.key()), &turn),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CONTENT_TYPE], "text/event-stream");
        let seen = frames(std::str::from_utf8(&bytes).unwrap());
        let names: Vec<&str> = seen.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, ["text", "tool_call", "done"]);
        assert_eq!(seen[0].1["delta"], "he");
        assert_eq!(seen[1].1["name"], "bash");
        assert_eq!(seen[2].1["stop_reason"], "max_turns");
        let asked = stub.turns.lock().unwrap().clone();
        assert_eq!(
            asked,
            [TurnInput {
                prompt: "list files".to_owned(),
                max_turns: Some(3),
                timeout_secs: Some(60),
            }]
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_client_that_drops_the_event_stream_drops_the_runner_stream() {
    bounded(async {
        let site = Site::open("http_harness_disconnect", Setup::default(), 100).await;
        let stub = Arc::new(Stub::default());
        *stub.events.lock().unwrap() = vec![HarnessEventWire::Text {
            delta: "a".to_owned(),
        }];
        stub.hang.store(true, Ordering::SeqCst);
        let app = app(&site, &stub, 1 << 20);
        let id = stored().id;

        let response = tower::ServiceExt::oneshot(
            app.clone(),
            post_json(
                &sessions(id, "/turns"),
                Some(site.key()),
                &json!({"prompt": "go"}),
            ),
        )
        .await
        .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let mut body = response.into_body().into_data_stream();
        let first = body.next().await.unwrap().unwrap();
        assert!(first.starts_with(b"event: text\n"));
        assert!(!stub.dropped.load(Ordering::SeqCst));

        drop(body);

        for _ in 0..100 {
            if stub.dropped.load(Ordering::SeqCst) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(stub.dropped.load(Ordering::SeqCst));
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn every_refusal_of_the_session_service_has_its_own_status_and_code() {
    bounded(async {
        let site = Site::open("http_harness_errors", Setup::default(), 100).await;
        let stub = Arc::new(Stub::default());
        let app = app(&site, &stub, 1 << 20);
        let id = stored().id;
        let cases = [
            (SessionError::NotFound, 404, "not_found"),
            (SessionError::Forbidden, 403, "forbidden"),
            (
                SessionError::Invalid("bad".to_owned()),
                400,
                "invalid_request",
            ),
            (SessionError::SandboxUnavailable, 503, "sandbox_unavailable"),
            (SessionError::Unpriced, 503, "sandbox_unavailable"),
            (SessionError::SessionStateLost, 409, "session_state_lost"),
            (SessionError::BudgetExceeded, 402, "sandbox_budget_exceeded"),
            (SessionError::NoTurnBudget, 402, "sandbox_budget_exceeded"),
            (SessionError::TurnInProgress, 409, "turn_in_progress"),
            (SessionError::Unavailable, 503, "persistence_unavailable"),
        ];
        for (error, status, code) in cases {
            *stub.fail.lock().unwrap() = Some(error.clone());
            let (got, _, bytes) = send(
                &app,
                request("GET", &sessions(id, ""), Some(site.key()), Body::empty()),
            )
            .await;
            assert_eq!(got.as_u16(), status, "{error:?}");
            assert_eq!(json_of(&bytes)["error"]["code"], code, "{error:?}");
        }
        let (got, headers, _) = {
            *stub.fail.lock().unwrap() = Some(SessionError::QuotaExceeded {
                retry_after: Duration::from_secs(7),
            });
            send(
                &app,
                request("GET", &sessions(id, ""), Some(site.key()), Body::empty()),
            )
            .await
        };
        assert_eq!(got, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(headers[header::RETRY_AFTER], "7");
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_session_shows_its_state_and_none_of_its_credentials() {
    bounded(async {
        let site = Site::open("http_harness_state", Setup::default(), 100).await;
        let stub = Arc::new(Stub::default());
        let app = app(&site, &stub, 1 << 20);
        let id = stored().id;

        let (status, _, bytes) = send(
            &app,
            request("GET", &sessions(id, ""), Some(site.key()), Body::empty()),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        let shown = json_of(&bytes);
        assert_eq!(shown["object"], "harness.session");
        assert_eq!(shown["status"], "ready");
        assert_eq!(shown["harness"], "claude_code");
        assert_eq!(shown["native_session_id"], "native-1");
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        for hidden in [CANARY, "session_key", "parent_key", "runner", "billing"] {
            assert!(!text.contains(hidden), "{hidden}: {text}");
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn creating_a_session_reads_a_strict_body_and_a_turn_prompt_is_bounded_by_the_inbound_limit()
{
    bounded(async {
        let site = Site::open("http_harness_bodies", Setup::default(), 100).await;
        let stub = Arc::new(Stub::default());
        let app = app(&site, &stub, 512);
        let key = site.key();
        let id = stored().id;
        let profile = Ulid::new().to_string();
        let valid = json!({"harness": "tool_loop", "profile": profile, "model": "claude"});

        let (status, _, bytes) =
            send(&app, post_json("/v1/harness/sessions", Some(key), &valid)).await;
        assert_eq!(status, StatusCode::CREATED);
        assert_eq!(json_of(&bytes)["object"], "harness.session");
        let created = stub.created.lock().unwrap().clone();
        assert_eq!(created.len(), 1);
        assert_eq!(created[0].request.harness, Harness::ToolLoop);
        assert_eq!(created[0].request.permissions, Permission::ReadOnly);
        assert_eq!(created[0].models, ["claude"]);
        assert_eq!(created[0].profile.to_string(), profile);

        for refused in [
            json!({"harness": "tool_loop", "profile": profile, "model": "claude", "skills": []}),
            json!({"harness": "nonesuch", "profile": profile, "model": "claude"}),
            json!({"harness": "tool_loop", "profile": "not-an-id", "model": "claude"}),
            json!({"harness": "tool_loop", "profile": profile, "model": "  "}),
            json!({"harness": "tool_loop", "profile": profile, "model": "claude", "permissions": "root"}),
            json!({"harness": "tool_loop", "profile": profile}),
        ] {
            let (status, _, _) =
                send(&app, post_json("/v1/harness/sessions", Some(key), &refused)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
        }
        assert_eq!(stub.called(), ["create"]);

        let oversized = json!({"prompt": "x".repeat(2048)});
        let (status, _, _) = send(
            &app,
            post_json(&sessions(id, "/turns"), Some(key), &oversized),
        )
        .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        let (status, _, _) = send(
            &app,
            post_json(&sessions(id, "/turns"), Some(key), &json!({"prompt": " "})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(stub.called(), ["create"]);
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_file_path_reaches_the_service_decoded_so_that_it_is_judged_as_the_runner_will_read_it() {
    bounded(async {
        let site = Site::open("http_harness_files", Setup::default(), 100).await;
        let stub = Arc::new(Stub::default());
        let app = app(&site, &stub, 1 << 20);
        let id = stored().id;

        for path in ["src/main.rs", "..%2F..%2Fetc%2Fpasswd", "a%5Cb"] {
            let (status, _, _) = send(
                &app,
                request(
                    "GET",
                    &sessions(id, &format!("/files/{path}")),
                    Some(site.key()),
                    Body::empty(),
                ),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{path}");
        }

        assert_eq!(
            *stub.paths.lock().unwrap(),
            ["src/main.rs", "../../etc/passwd", "a\\b"]
        );
        site.close().await;
    })
    .await;
}
