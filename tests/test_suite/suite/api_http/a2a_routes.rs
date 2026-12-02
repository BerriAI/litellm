//! The A2A routes over HTTP (plan P9 Task 30, design §8.23.7): authentication through the real
//! authenticator of the pipeline rig, the gateway address in the card, the three invoke paths,
//! the JSON-RPC refusal of an unknown agent, event streams with keepalive comments and the body
//! limit.
//!
//! D2 exception: the service behind the routes is a typed stand-in that answers what the test
//! says and records what it was asked. The service itself is covered by `app::agents::call`.

use std::io;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::body::Body;
use axum::http::StatusCode;
use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use litellm_api_http::a2a::{A2aApi, router};
use litellm_api_http::client_ip::TrustedProxies;
use litellm_api_http::inference::AgentChatEntry;
use litellm_app::agents::{
    AgentBody, AgentCalls, AgentChatBody, AgentChatRequest, AgentChatResponse, AgentRequest,
    AgentResponse,
};
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;
use url::Url;

use super::agents_list_routes::ViaServices;
use super::inference::{Site, header_of, json_of, post_json, request};
use super::send;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

#[derive(Clone)]
enum Next {
    Json(u16, Value),
    NotFound,
    Events {
        frames: Vec<&'static str>,
        stall: Duration,
    },
}

struct Stub {
    agent: litellm_domain::ids::AgentId,
    next: Mutex<Next>,
    cards: Mutex<Vec<(String, String)>>,
    calls: Mutex<Vec<(String, String, Vec<u8>)>>,
    chats: Mutex<Vec<String>>,
}

fn stream_of(
    frames: Vec<&'static str>,
    stall: Duration,
) -> BoxStream<'static, Result<Bytes, io::Error>> {
    stream::iter(frames)
        .map(|frame| Ok(Bytes::from_static(frame.as_bytes())))
        .chain(stream::once(async move {
            tokio::time::sleep(stall).await;
            Ok(Bytes::from_static(b"data: {\"end\":true}\n\n"))
        }))
        .boxed()
}

impl AgentCalls for Stub {
    async fn card(
        &self,
        _: &Principal,
        agent: &str,
        gateway_url: &str,
        _: &[(String, String)],
    ) -> Result<Value, AppError> {
        self.cards
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((agent.to_owned(), gateway_url.to_owned()));
        match self
            .next
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
        {
            Next::NotFound => Err(AppError::NotFound),
            _ => Ok(json!({"name": "planner", "url": gateway_url})),
        }
    }

    async fn chat(
        &self,
        _: &Principal,
        request: AgentChatRequest,
    ) -> Result<AgentChatResponse, AppError> {
        self.chats
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(request.request.model);
        match self
            .next
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
        {
            Next::NotFound => Err(AppError::NotFound),
            _ => Ok(AgentChatResponse {
                agent: self.agent,
                ratelimit: None,
                body: AgentChatBody::Complete(json!({
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "from the agent"}}],
                })),
            }),
        }
    }

    async fn call(
        &self,
        _: &Principal,
        agent: &str,
        request: AgentRequest,
    ) -> Result<AgentResponse, AppError> {
        self.calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((
                agent.to_owned(),
                request.gateway_url.clone(),
                request.body.to_vec(),
            ));
        let next = self
            .next
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let body = match next {
            Next::NotFound => return Err(AppError::NotFound),
            Next::Json(status, value) => AgentBody::Json { status, value },
            Next::Events { frames, stall } => AgentBody::Sse(stream_of(frames, stall)),
        };
        Ok(AgentResponse {
            agent: self.agent,
            ratelimit: None,
            body,
        })
    }
}

fn stub(next: Next) -> Arc<Stub> {
    Arc::new(Stub {
        agent: litellm_domain::ids::AgentId::new(ulid::Ulid::new()),
        next: Mutex::new(next),
        cards: Mutex::new(Vec::new()),
        calls: Mutex::new(Vec::new()),
        chats: Mutex::new(Vec::new()),
    })
}

fn app(
    site: &Site,
    service: &Arc<Stub>,
    keepalive: Option<Duration>,
    max_body: usize,
) -> axum::Router {
    app_logged(site, service, keepalive, max_body, None)
}

fn app_logged(
    site: &Site,
    service: &Arc<Stub>,
    keepalive: Option<Duration>,
    max_body: usize,
    request_log: Option<Arc<litellm_app::request_log::RequestLogHook>>,
) -> axum::Router {
    router(A2aApi {
        auth: Arc::new(ViaServices(site.rig.services())),
        service: Arc::clone(service),
        trusted_proxies: TrustedProxies {
            cidrs: Vec::new(),
            xff_hops: 1,
        },
        identity_header_names: Vec::new(),
        webhook_header_names: Vec::new(),
        public_base_url: Url::parse("https://gw.example.com/").unwrap(),
        max_body_bytes: max_body,
        sse_keepalive: keepalive,
        tasks: TaskTracker::new(),
        shutdown: CancellationToken::new(),
        request_log,
    })
}

const RPC: &str = r#"{"jsonrpc":"2.0","id":1,"method":"message/send","params":{}}"#;

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn every_route_authenticates_and_the_card_names_the_gateway() {
    bounded(async {
        let site = Site::open("http_a2a_routes", Setup::default(), 100).await;
        let service = stub(Next::Json(
            200,
            json!({"jsonrpc": "2.0", "id": 1, "result": {}}),
        ));
        let app = app(&site, &service, None, 1024);
        let key = site.key().to_owned();
        let card_paths = [
            "/a2a/planner/.well-known/agent-card.json",
            "/a2a/planner/.well-known/agent.json",
        ];
        let invoke_paths = [
            "/a2a/planner",
            "/a2a/planner/message/send",
            "/v1/a2a/planner/message/send",
        ];

        for path in card_paths {
            let (status, _, _) = send(&app, request("GET", path, None, Body::empty())).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{path}");
        }
        for path in invoke_paths {
            let (status, _, _) = send(&app, request("POST", path, None, Body::from(RPC))).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{path}");
        }
        assert!(
            service.cards.lock().unwrap().is_empty() && service.calls.lock().unwrap().is_empty()
        );

        for path in card_paths {
            let (status, _, body) =
                send(&app, request("GET", path, Some(&key), Body::empty())).await;
            assert_eq!(status, StatusCode::OK, "{path}");
            assert_eq!(json_of(&body)["url"], "https://gw.example.com/a2a/planner");
        }
        for path in invoke_paths {
            let (status, _, body) =
                send(&app, request("POST", path, Some(&key), Body::from(RPC))).await;
            assert_eq!(status, StatusCode::OK, "{path}");
            assert_eq!(json_of(&body)["jsonrpc"], "2.0");
        }
        let calls = service.calls.lock().unwrap().clone();
        assert_eq!(calls.len(), 3);
        assert!(calls.iter().all(|(agent, url, body)| {
            agent == "planner"
                && url == "https://gw.example.com/a2a/planner"
                && body == RPC.as_bytes()
        }));

        let (status, _, _) = send(
            &app,
            request(
                "GET",
                "/a2a/my%20agent/.well-known/agent.json",
                Some(&key),
                Body::empty(),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let cards = service.cards.lock().unwrap().clone();
        assert_eq!(cards.last().unwrap().0, "my agent");
        assert_eq!(
            cards.last().unwrap().1,
            "https://gw.example.com/a2a/my%20agent"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_unknown_agent_is_a_json_rpc_404_on_the_invoke_routes_and_the_error_envelope_on_the_card()
 {
    bounded(async {
        let site = Site::open("http_a2a_not_found", Setup::default(), 100).await;
        let service = stub(Next::NotFound);
        let app = app(&site, &service, None, 1024);
        let key = site.key().to_owned();
        let (status, _, body) = send(
            &app,
            request("POST", "/a2a/ghost", Some(&key), Body::from(RPC)),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(json_of(&body)["error"]["code"], -32000);
        assert_eq!(json_of(&body)["jsonrpc"], "2.0");
        let (status, _, body) = send(
            &app,
            request(
                "GET",
                "/a2a/ghost/.well-known/agent.json",
                Some(&key),
                Body::empty(),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(json_of(&body).get("error").is_some());
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn event_streams_are_served_as_sse_and_idle_ones_get_keepalive_comments() {
    bounded(async {
        let site = Site::open("http_a2a_sse", Setup::default(), 100).await;
        let frames = vec!["data: {\"first\":true}\n\n"];
        let service = stub(Next::Events {
            frames,
            stall: Duration::from_millis(400),
        });
        let key = site.key().to_owned();

        let plain = app(&site, &service, None, 1024);
        let (status, headers, body) = send(
            &plain,
            request("POST", "/a2a/planner", Some(&key), Body::from(RPC)),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(header_of(&headers, "content-type"), "text/event-stream");
        assert!(headers.get("x-accel-buffering").is_none());
        let text = String::from_utf8(body.to_vec()).unwrap();
        assert!(text.contains("first") && !text.contains(": ping"), "{text}");

        let pinged = app(&site, &service, Some(Duration::from_millis(50)), 1024);
        let (_, headers, body) = send(
            &pinged,
            request("POST", "/a2a/planner", Some(&key), Body::from(RPC)),
        )
        .await;
        assert_eq!(header_of(&headers, "x-accel-buffering"), "no");
        let text = String::from_utf8(body.to_vec()).unwrap();
        assert!(text.contains(": ping"), "{text}");
        let data: Vec<&str> = text
            .lines()
            .filter(|line| line.starts_with("data: "))
            .collect();
        assert_eq!(
            data,
            ["data: {\"first\":true}", "data: {\"end\":true}"],
            "the real events are not lost or reordered: {text}"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_body_over_the_limit_is_413_and_never_reaches_the_service() {
    bounded(async {
        let site = Site::open("http_a2a_limit", Setup::default(), 100).await;
        let service = stub(Next::Json(200, json!({})));
        let app = app(&site, &service, None, 16);
        let key = site.key().to_owned();
        let (status, _, _) = send(
            &app,
            request("POST", "/a2a/planner", Some(&key), Body::from(RPC)),
        )
        .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert!(service.calls.lock().unwrap().is_empty());
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_chat_for_an_agent_model_enters_the_agent_path_on_the_shared_chat_route() {
    bounded(async {
        let site = Site::open("http_a2a_chat_prefix", Setup::default(), 100).await;
        let service = stub(Next::Json(200, json!({})));
        let entry: Arc<dyn AgentChatEntry> = Arc::clone(&service) as Arc<dyn AgentChatEntry>;
        let app = site.app_with_agents(entry);
        let key = site.key().to_owned();
        let agent_chat =
            json!({"model": "a2a/planner", "messages": [{"role": "user", "content": "hi"}]});

        let (status, _, _) = send(&app, post_json("/v1/chat/completions", None, &agent_chat)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert!(
            service.chats.lock().unwrap().is_empty(),
            "never reached unauthenticated"
        );

        let (status, _, body) = send(
            &app,
            post_json("/v1/chat/completions", Some(&key), &agent_chat),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            json_of(&body)["choices"][0]["message"]["content"],
            "from the agent"
        );
        assert_eq!(service.chats.lock().unwrap().clone(), ["a2a/planner"]);

        let other =
            json!({"model": "no-such-group", "messages": [{"role": "user", "content": "hi"}]});
        let (status, _, _) =
            send(&app, post_json("/v1/chat/completions", Some(&key), &other)).await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "an ordinary model is still a model group"
        );
        let (status, _, _) = send(&app, post_json("/v1/messages", Some(&key), &agent_chat)).await;
        assert_ne!(
            status,
            StatusCode::OK,
            "only the chat endpoint carries an agent"
        );
        assert_eq!(
            service.chats.lock().unwrap().len(),
            1,
            "no other call reached the agent"
        );

        let (status, _, _) = send(
            &site.app,
            post_json("/v1/chat/completions", Some(&key), &agent_chat),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "without an agent entry the prefix is a model name"
        );
        assert_eq!(service.chats.lock().unwrap().len(), 1);

        *service.next.lock().unwrap() = Next::NotFound;
        let (status, _, _) = send(
            &app,
            post_json("/v1/chat/completions", Some(&key), &agent_chat),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "an agent the caller cannot reach is not found"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_chat_for_an_agent_is_admitted_as_a_call_to_the_a2a_route() {
    bounded(async {
        let mut site = Site::open("http_a2a_chat_acl", Setup::default(), 100).await;
        let chat_only = site
            .rig
            .routed_key("chat-only", &["/v1/chat/completions"])
            .await;
        let both = site
            .rig
            .routed_key("chat-and-agents", &["/v1/chat/completions", "/a2a"])
            .await;
        let harness = site.rig.session_key("harness", false).await;
        let service = stub(Next::Json(200, json!({})));
        let entry: Arc<dyn AgentChatEntry> = Arc::clone(&service) as Arc<dyn AgentChatEntry>;
        let app = site.app_with_agents(entry);
        let agent_chat =
            json!({"model": "a2a/planner", "messages": [{"role": "user", "content": "hi"}]});

        let (status, _, _) = send(
            &app,
            post_json(
                "/v1/chat/completions",
                Some(chat_only.expose()),
                &agent_chat,
            ),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::FORBIDDEN,
            "a key whose route ACL leaves out /a2a may not call an agent through the chat route"
        );
        let (status, _, _) = send(
            &app,
            post_json("/v1/chat/completions", Some(harness.expose()), &agent_chat),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::FORBIDDEN,
            "a harness session key never reaches an agent"
        );
        assert!(
            service.chats.lock().unwrap().is_empty(),
            "no refused call reached the agent"
        );

        let (status, _, _) = send(
            &app,
            post_json("/v1/chat/completions", Some(both.expose()), &agent_chat),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "a key allowed on both routes still works"
        );
        assert_eq!(service.chats.lock().unwrap().clone(), ["a2a/planner"]);

        let (status, _, _) = send(
            &app,
            post_json("/v1/chat/completions", Some(site.key()), &agent_chat),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "an unrestricted key works");
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_card_and_a_call_are_recorded_on_the_a2a_surface_with_their_principal() {
    use super::request_log_mw::{Recorder, hook, records};
    use litellm_domain::request_log::{Outcome, Surface};
    bounded(async {
        let site = Site::open("http_a2a_log", Setup::default(), 100).await;
        let service = stub(Next::Json(
            200,
            json!({"jsonrpc": "2.0", "id": 1, "result": {}}),
        ));
        let sink = Arc::new(Recorder::default());
        let app = app_logged(&site, &service, None, 1024, Some(hook(sink.clone(), 20)));
        let (status, _, _) = send(
            &app,
            request(
                "POST",
                "/a2a/planner",
                Some("sk-badbadbadbad-and-the-rest"),
                Body::from(RPC),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, _, _) = send(
            &app,
            request("POST", "/a2a/planner", Some(site.key()), Body::from(RPC)),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, _, _) = send(
            &app,
            request(
                "GET",
                "/a2a/planner/.well-known/agent.json",
                Some(site.key()),
                Body::empty(),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let seen = records(&sink, 3).await;
        assert!(
            seen.iter()
                .all(|r| r.surface == Surface::A2a && r.route_family.as_str() == "a2a"),
            "the a2a family is never other"
        );
        let failed = seen
            .iter()
            .find(|r| r.outcome == Outcome::RejectedAuth)
            .unwrap();
        assert_eq!(failed.key_prefix.as_deref(), Some("badbadba"));
        assert!(failed.key_id.is_none() && failed.org_id.is_none());
        let served: Vec<_> = seen
            .iter()
            .filter(|r| r.outcome == Outcome::Success)
            .collect();
        assert_eq!(served.len(), 2);
        assert!(
            served
                .iter()
                .all(|r| r.key_id.is_some() && r.org_id.is_some() && r.team_id.is_some())
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_agent_a_call_and_an_agent_chat_resolved_to_is_recorded() {
    use super::request_log_mw::{Recorder, hook, records};
    bounded(async {
        let site = Site::open("http_a2a_log_agent", Setup::default(), 100).await;
        let service = stub(Next::Json(
            200,
            json!({"jsonrpc": "2.0", "id": 1, "result": {}}),
        ));
        let sink = Arc::new(Recorder::default());
        let app = app_logged(&site, &service, None, 1024, Some(hook(sink.clone(), 20)));
        let (status, _, _) = send(
            &app,
            request("POST", "/a2a/planner", Some(site.key()), Body::from(RPC)),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let seen = records(&sink, 1).await;
        assert_eq!(seen[0].agent_id, Some(service.agent));
        // A call the agent was never found for names no agent.
        *service.next.lock().unwrap() = Next::NotFound;
        let (status, _, _) = send(
            &app,
            request("POST", "/a2a/ghost", Some(site.key()), Body::from(RPC)),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "an unknown agent is a JSON-RPC 404 on the invoke route"
        );
        let seen = records(&sink, 2).await;
        assert!(seen.iter().filter(|r| r.agent_id.is_none()).count() == 1);

        // The same for a chat addressed to an agent by model name.
        let sink = Arc::new(Recorder::default());
        *service.next.lock().unwrap() = Next::Json(200, json!({}));
        let chat_app = site.app_with_agents_logged(service.clone(), hook(sink.clone(), 20));
        let (status, _, _) = send(
            &chat_app,
            post_json(
                "/v1/chat/completions",
                Some(site.key()),
                &json!({"model": "a2a/planner", "messages": [{"role": "user", "content": "hi"}]}),
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let seen = records(&sink, 1).await;
        assert_eq!(seen[0].agent_id, Some(service.agent));
        site.close().await;
    })
    .await;
}
