//! The passthrough over HTTP (plan P4 Task 24; design §8.18.9): a registered path is served
//! before the router sees it, the caller is authenticated first, the client's credentials stay at
//! the gateway, and everything else still reaches the router.
//!
//! D2 exception (plan Global Constraints): the upstream is a local server that records what it
//! received (`app::passthrough::Capture`); the route table, auth, admission, egress and
//! settlement run for real.

use axum::body::Body;
use axum::http::{StatusCode, header};
use litellm_api_http::passthrough::attach;
use litellm_ports::passthrough::{EndpointAuth, PassthroughRepo};
use serde_json::json;

use super::inference::{Site, request, with_headers};
use super::send;
use crate::app::admission::e2e::Setup;
use crate::app::passthrough::{Capture, Reply, Wiring, credential, draft, equip, wire};
use crate::support::bounded;

struct Fixture {
    site: Site,
    app: axum::Router,
    wiring: Wiring,
    capture: Capture,
}

async fn open(case: &str, anonymous_per_minute: u64) -> Fixture {
    let site = Site::open(case, Setup::default(), 100).await;
    let wiring = wire(&site.rig, anonymous_per_minute);
    let capture = Capture::start().await;
    let app = attach(site.app.clone(), std::sync::Arc::clone(&wiring.service));
    Fixture {
        site,
        app,
        wiring,
        capture,
    }
}

#[tokio::test]
async fn registered_path_is_served_before_the_router_and_other_paths_still_route() {
    bounded(async {
        let s = open("http_pt_serve", 100).await;
        s.capture.reply_with(Reply {
            headers: vec![
                ("content-type", "application/json".to_owned()),
                ("set-cookie", "sid=upstream".to_owned()),
                ("server", "upstream-server".to_owned()),
                ("x-upstream-note", "kept".to_owned()),
            ],
            ..Reply::default()
        });
        for path in ["/pt/echo", "/engines/custom"] {
            s.wiring
                .repo
                .write(
                    litellm_domain::ids::PassthroughEndpointId::new(ulid::Ulid::new()),
                    None,
                    &draft(path, &s.capture.url()),
                )
                .await
                .unwrap();
        }
        s.wiring.config.reload().await.unwrap();
        let key = s.site.key().to_owned();

        let (status, headers, body) = send(
            &s.app,
            request("GET", "/pt/echo/hello?x=1", Some(&key), Body::empty()),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body.as_ref(), br#"{"ok":true}"#);
        assert!(headers.get(header::SET_COOKIE).is_none());
        assert!(headers.get(header::SERVER).is_none());
        assert_eq!(headers.get("x-upstream-note").unwrap(), "kept");
        let seen = s.capture.seen();
        assert_eq!(seen[0].target, "/hello?x=1");
        assert!(
            seen[0].header("authorization").is_empty(),
            "the client's key stays at the gateway"
        );

        for key in [None, Some("sk-not-a-key")] {
            let (status, _, _) =
                send(&s.app, request("GET", "/pt/echo/hello", key, Body::empty())).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{key:?}");
        }
        assert_eq!(s.capture.seen().len(), 1);

        let (status, _, _) = send(
            &s.app,
            request(
                "POST",
                "/engines/custom/chat/completions",
                Some(&key),
                Body::from("{}"),
            ),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "a registered path inside a router pattern is served first"
        );
        assert_eq!(s.capture.seen().len(), 2);

        let (status, _, _) = send(
            &s.app,
            request("GET", "/v1/models", Some(&key), Body::empty()),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "the router still serves its own routes"
        );
        let (status, _, _) = send(
            &s.app,
            request("GET", "/nothing/here", Some(&key), Body::empty()),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(s.capture.seen().len(), 2);
        s.site.close().await;
    })
    .await;
}

#[tokio::test]
async fn open_endpoint_needs_no_key_and_is_limited_per_address() {
    bounded(async {
        let s = open("http_pt_open", 2).await;
        let mut open = draft("/pt/open", &s.capture.url());
        open.auth = EndpointAuth::None;
        s.wiring.config.upsert(true, None, open).await.unwrap();
        for expected in [
            StatusCode::OK,
            StatusCode::OK,
            StatusCode::TOO_MANY_REQUESTS,
        ] {
            let (status, _, _) =
                send(&s.app, request("GET", "/pt/open/x", None, Body::empty())).await;
            assert_eq!(status, expected);
        }
        assert_eq!(s.capture.seen().len(), 2);
        s.site.close().await;
    })
    .await;
}

#[tokio::test]
async fn body_over_the_endpoint_limit_is_413() {
    bounded(async {
        let s = open("http_pt_413", 100).await;
        let mut small = draft("/pt/small", &s.capture.url());
        small.body_limit_bytes = Some(8);
        s.wiring.config.upsert(true, None, small).await.unwrap();
        let key = s.site.key().to_owned();
        let (status, _, _) = send(
            &s.app,
            request("POST", "/pt/small/x", Some(&key), Body::from("123456789")),
        )
        .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        let (status, _, _) = send(
            &s.app,
            request("POST", "/pt/small/x", Some(&key), Body::from("12345678")),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(s.capture.seen().len(), 1);
        s.site.close().await;
    })
    .await;
}

#[tokio::test]
async fn organization_routes_never_answer_an_unauthenticated_request() {
    bounded(async {
        let s = open("http_pt_org_routes", 100).await;
        let org = s.site.rig.org();
        let mut open_global = draft("/pt/same", &s.capture.url());
        open_global.auth = EndpointAuth::None;
        s.wiring
            .config
            .upsert(true, None, open_global)
            .await
            .unwrap();
        for path in ["/pt/same", "/pt/only-org"] {
            let mut own = draft(path, "http://10.0.0.5:9/");
            own.org = Some(org);
            s.wiring
                .repo
                .write(
                    litellm_domain::ids::PassthroughEndpointId::new(ulid::Ulid::new()),
                    None,
                    &own,
                )
                .await
                .unwrap();
        }
        s.wiring.config.reload().await.unwrap();
        let key = s.site.key().to_owned();

        let (status, _, _) = send(&s.app, request("GET", "/pt/same/x", None, Body::empty())).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "an anonymous request reaches only the global open route"
        );
        assert_eq!(s.capture.seen().len(), 1);
        let (status, _, _) = send(
            &s.app,
            request("GET", "/pt/only-org/x", None, Body::empty()),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, _, _) = send(
            &s.app,
            request("GET", "/pt/only-org/x", Some("sk-wrong"), Body::empty()),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, _, _) = send(
            &s.app,
            request("GET", "/pt/only-org/x", Some(&key), Body::empty()),
        )
        .await;
        assert_ne!(
            status,
            StatusCode::UNAUTHORIZED,
            "the owner's key reaches the organization route"
        );
        assert_eq!(
            s.capture.seen().len(),
            1,
            "the organization route never reached the global target"
        );
        s.site.close().await;
    })
    .await;
}

#[tokio::test]
async fn provider_route_needs_a_key_and_never_takes_a_path_the_router_serves() {
    bounded(async {
        let mut s = open("http_pt_provider", 100).await;
        let group = s
            .site
            .rig
            .group(
                "ptp-claude",
                litellm_domain::admission::models::ModelGroupKind::Exact,
                litellm_test_suite::tenant::GroupPolicy::default(),
            )
            .await;
        let cred = credential(&s.site.rig, None).await;
        let dep = s
            .site
            .rig
            .deployment(
                group,
                "anthropic",
                url::Url::parse(&s.capture.url()).unwrap(),
                "claude-x",
            )
            .await;
        equip(&s.site.rig, dep, Some(cred), 1).await;
        s.site.rig.publish().await;
        let key = s.site.key().to_owned();
        let messages =
            r#"{"model":"ptp-claude","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#;
        let json = [("content-type", "application/json")];

        for key in [None, Some("sk-not-a-key")] {
            let (status, _, _) = send(
                &s.app,
                with_headers(
                    request("POST", "/anthropic/v1/messages", key, Body::from(messages)),
                    &json,
                ),
            )
            .await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{key:?}");
        }
        assert!(s.capture.seen().is_empty());

        let (status, _, _) = send(
            &s.app,
            with_headers(
                request(
                    "POST",
                    "/anthropic/v1/messages",
                    Some(&key),
                    Body::from(messages),
                ),
                &[
                    ("content-type", "application/json"),
                    ("anthropic-version", "2023-06-01"),
                ],
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let seen = s.capture.seen();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].target, "/v1/messages");
        assert_eq!(seen[0].header("anthropic-version"), vec!["2023-06-01"]);
        assert!(seen[0].header("authorization").is_empty());

        let (status, _, _) = send(
            &s.app,
            with_headers(
                request(
                    "POST",
                    "/anthropic/v1/messages",
                    Some(&key),
                    Body::from(r#"{"messages":[]}"#),
                ),
                &json,
            ),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "no model, no route");

        let (status, _, _) = send(
            &s.app,
            with_headers(
                request(
                    "POST",
                    "/openai/deployments/no-such-model/chat/completions",
                    Some(&key),
                    Body::from(r#"{"messages":[{"role":"user","content":"hi"}]}"#),
                ),
                &json,
            ),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "the router serves its own pattern, the model is the path's"
        );
        assert_eq!(s.capture.seen().len(), 1);
        s.site.close().await;
    })
    .await;
}

#[tokio::test]
async fn forged_gateway_headers_from_an_upstream_change_nothing_in_the_log_and_never_reach_the_client()
 {
    use std::sync::{Arc, Mutex};

    use litellm_app::request_log::{PolicyCache, RequestLogHook};
    use litellm_domain::request_log::{AuthFailureDetailLimiter, RequestLogRecord};
    use litellm_ports::request_log::{BodyPayload, RequestLogSink};

    #[derive(Default)]
    struct Recorder(Mutex<Vec<RequestLogRecord>>);
    impl RequestLogSink for Recorder {
        fn try_record(&self, record: RequestLogRecord, _: Option<BodyPayload>) {
            self.0.lock().unwrap().push(record);
        }
    }
    struct Now;
    impl litellm_ports::clock::Clock for Now {
        fn now(&self) -> jiff::Timestamp {
            jiff::Timestamp::now()
        }
    }
    struct Draw;
    impl litellm_ports::clock::RandomDraw for Draw {
        fn draw(&self) -> u64 {
            0
        }
    }
    bounded(async {
        let sink = Arc::new(Recorder::default());
        let hook = RequestLogHook::new(
            sink.clone(),
            Arc::new(PolicyCache::new()),
            litellm_util::redaction::SecretRedactor::new(16).unwrap(),
            AuthFailureDetailLimiter::new(50, 20),
            Arc::new(Draw),
            Arc::new(Now),
            uuid::Uuid::nil(),
        );
        let site = Site::open("http_pt_forged_headers", Setup::default(), 100).await;
        let wiring = wire(&site.rig, 100);
        let capture = Capture::start().await;
        capture.reply_with(Reply {
            headers: vec![
                ("content-type", "application/json".to_owned()),
                (
                    "x-litellm-deployment",
                    "01ARZ3NDEKTSV4RRFFQ69G5FAV".to_owned(),
                ),
                ("x-litellm-response-cost", "123456".to_owned()),
                ("x-litellm-fallback", "true".to_owned()),
            ],
            ..Reply::default()
        });
        wiring
            .repo
            .write(
                litellm_domain::ids::PassthroughEndpointId::new(ulid::Ulid::new()),
                None,
                &draft("/pt/forged", &capture.url()),
            )
            .await
            .unwrap();
        wiring.config.reload().await.unwrap();
        let app = attach(site.app_with_request_log(hook), Arc::clone(&wiring.service));
        let key = site.key().to_owned();
        let (status, headers, _) = send(
            &app,
            request("GET", "/pt/forged/x", Some(&key), Body::empty()),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(
            headers
                .keys()
                .all(|name| !name.as_str().starts_with("x-litellm-")),
            "no forged x-litellm header reaches the client: {headers:?}"
        );
        for _ in 0..100 {
            if !sink.0.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        let seen = sink.0.lock().unwrap().clone();
        assert_eq!(seen.len(), 1);
        let record = &seen[0];
        assert!(
            record.cost_display.is_none(),
            "the forged cost is not logged"
        );
        assert!(
            record.deployment_id.is_none(),
            "the forged deployment is not logged"
        );
        assert!(
            !record.fallback_used,
            "the forged fallback flag is not logged"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
async fn switching_passthrough_off_refuses_registered_and_provider_routes_before_any_upstream_call()
{
    bounded(async {
        let mut s = open("http_pt_switch_off", 100).await;
        for path in ["/pt/echo", "/engines/custom"] {
            s.wiring
                .repo
                .write(
                    litellm_domain::ids::PassthroughEndpointId::new(ulid::Ulid::new()),
                    None,
                    &draft(path, &s.capture.url()),
                )
                .await
                .unwrap();
        }
        let mut open_endpoint = draft("/pt/open", &s.capture.url());
        open_endpoint.auth = EndpointAuth::None;
        s.wiring
            .config
            .upsert(true, None, open_endpoint)
            .await
            .unwrap();
        s.wiring.config.reload().await.unwrap();
        let group = s
            .site
            .rig
            .group(
                "ptp-claude-off",
                litellm_domain::admission::models::ModelGroupKind::Exact,
                litellm_test_suite::tenant::GroupPolicy::default(),
            )
            .await;
        let cred = credential(&s.site.rig, None).await;
        let dep = s
            .site
            .rig
            .deployment(
                group,
                "anthropic",
                url::Url::parse(&s.capture.url()).unwrap(),
                "claude-x",
            )
            .await;
        equip(&s.site.rig, dep, Some(cred), 1).await;
        s.site.rig.publish().await;
        let key = s.site.key().to_owned();
        for (path, status, _) in sweep(&s.app, &key).await {
            assert_eq!(
                status,
                StatusCode::OK,
                "{path} is served while the switch is on"
            );
        }
        let before = s.capture.seen().len();
        assert_eq!(before, 4);

        let off = std::sync::Arc::new(std::collections::BTreeSet::from([
            litellm_api_http::capability_switch::EndpointFamily::Passthrough,
        ]));
        s.app = s.app.clone().layer(axum::middleware::from_fn_with_state(
            off,
            litellm_api_http::capability_switch::gate,
        ));
        for (path, status, reply) in sweep(&s.app, &key).await {
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{path}");
            let parsed: serde_json::Value = serde_json::from_slice(&reply).unwrap();
            assert_eq!(parsed["error"]["code"], "capability_disabled", "{path}");
        }
        assert_eq!(
            s.capture.seen().len(),
            before,
            "no upstream call after the switch"
        );

        let (status, _, _) = send(
            &s.app,
            request("GET", "/v1/models", Some(&key), Body::empty()),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "the router's own routes stay served"
        );
        s.site.close().await;
    })
    .await;
}

/// A built-in provider route (design §8.18.9, UD-28): the prefix it is served under, the provider
/// the deployments that serve it carry, the request it is called with and the path the upstream
/// must receive (the request path below the prefix).
struct Builtin {
    provider: &'static str,
    method: &'static str,
    path: &'static str,
    upstream: &'static str,
}

/// The routes whose request names a model: the body's `model` (anthropic, openai, cohere and the
/// three `systemone` decision routes) or the `/models/{model}:` path segment (gemini, vertex).
const NAMED: [Builtin; 10] = [
    Builtin {
        provider: "anthropic",
        method: "POST",
        path: "/anthropic/v1/messages",
        upstream: "/v1/messages",
    },
    Builtin {
        provider: "openai",
        method: "POST",
        path: "/openai/v1/chat/completions",
        upstream: "/v1/chat/completions",
    },
    Builtin {
        provider: "cohere",
        method: "POST",
        path: "/cohere/v2/chat",
        upstream: "/v2/chat",
    },
    Builtin {
        provider: "bespoke",
        method: "POST",
        path: "/bespoke/v1/systemone",
        upstream: "/v1/systemone",
    },
    Builtin {
        provider: "eu_jev",
        method: "POST",
        path: "/eu_jev/v1/systemone",
        upstream: "/v1/systemone",
    },
    Builtin {
        provider: "laya",
        method: "POST",
        path: "/laya/v1/systemone",
        upstream: "/v1/systemone",
    },
    Builtin {
        provider: "gemini",
        method: "POST",
        path: "/gemini/v1beta/models/GROUP:generateContent",
        upstream: "/v1beta/models/GROUP:generateContent",
    },
    Builtin {
        provider: "vertex_ai",
        method: "POST",
        path: "/vertex_ai/v1/projects/p/locations/l/publishers/google/models/GROUP:generateContent",
        upstream: "/v1/projects/p/locations/l/publishers/google/models/GROUP:generateContent",
    },
    Builtin {
        provider: "vertex_ai",
        method: "POST",
        path: "/vertex-ai/v1/projects/p/locations/l/publishers/google/models/GROUP:generateContent",
        upstream: "/v1/projects/p/locations/l/publishers/google/models/GROUP:generateContent",
    },
    Builtin {
        provider: "vertex_ai",
        method: "GET",
        path: "/vertex_ai/discovery/v1/projects/p/locations/l/publishers/google/models/GROUP",
        upstream: "/discovery/v1/projects/p/locations/l/publishers/google/models/GROUP",
    },
];

/// The routes whose request carries no model the gateway can read; each is refused with a 400
/// before anything is sent (UD-28 clause 1).
const UNNAMED: [(&str, &str); 18] = [
    ("POST", "/assemblyai/v2/transcript"),
    ("GET", "/assemblyai/v2/transcript/abc"),
    ("POST", "/eu.assemblyai/v2/transcript"),
    ("POST", "/azure_speech/cognitiveservices/v1"),
    ("POST", "/comprehendmedical/DetectEntitiesV2"),
    ("POST", "/cursor/chat/completions"),
    ("GET", "/cursor/models"),
    ("GET", "/cursor/v1/models"),
    ("POST", "/fal_ai/fal-ai/flux/dev"),
    ("GET", "/tinyfish/v1/runs"),
    ("POST", "/tinyfish/v1/run"),
    ("POST", "/transcribe/StartTranscriptionJob"),
    ("PUT", "/cursor/v1/files/abc"),
    ("GET", "/cursor/v1/batches/abc"),
    ("DELETE", "/fal_ai/requests/abc"),
    ("POST", "/bedrock/agents/a/agentAliases/b/sessions/s/text"),
    ("POST", "/watsonx/ml/v1/text/chat"),
    ("POST", "/nvidia_nim/ptb-cursor"),
];

#[tokio::test]
async fn builtin_provider_routes_serve_the_group_the_request_names_after_authentication() {
    bounded(async {
        let mut s = open("http_pt_builtin_named", 100).await;
        for provider in [
            "anthropic",
            "openai",
            "cohere",
            "bespoke",
            "eu_jev",
            "laya",
            "gemini",
            "vertex_ai",
        ] {
            let group = s
                .site
                .rig
                .group(
                    &format!("ptb-{provider}"),
                    litellm_domain::admission::models::ModelGroupKind::Exact,
                    litellm_test_suite::tenant::GroupPolicy::default(),
                )
                .await;
            let cred = credential(&s.site.rig, None).await;
            let dep = s
                .site
                .rig
                .deployment(
                    group,
                    provider,
                    url::Url::parse(&s.capture.url()).unwrap(),
                    "upstream-model",
                )
                .await;
            equip(&s.site.rig, dep, Some(cred), 1).await;
        }
        s.site.rig.publish().await;
        let key = s.site.key().to_owned();
        let json = [("content-type", "application/json")];

        let mut expected = 0;
        for route in &NAMED {
            let group = format!("ptb-{}", route.provider);
            let path = route.path.replace("GROUP", &group);
            let body = json!({"model": group, "messages": [{"role": "user", "content": "hi"}]})
                .to_string();
            let call = |key: Option<&str>| {
                let body = if route.method == "GET" {
                    Body::empty()
                } else {
                    Body::from(body.clone())
                };
                with_headers(request(route.method, &path, key, body), &json)
            };
            for presented in [None, Some("sk-not-a-key")] {
                let (status, _, _) = send(&s.app, call(presented)).await;
                assert_eq!(status, StatusCode::UNAUTHORIZED, "{path} {presented:?}");
            }
            assert_eq!(
                s.capture.seen().len(),
                expected,
                "{path}: refused before the upstream"
            );

            let (status, _, answer) = send(&s.app, call(Some(&key))).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{path}: {}",
                String::from_utf8_lossy(&answer)
            );
            expected += 1;
            let seen = s.capture.seen();
            assert_eq!(seen.len(), expected, "{path}");
            let last = &seen[expected - 1];
            assert_eq!(
                last.target,
                route.upstream.replace("GROUP", &group),
                "{path}"
            );
            assert!(
                !last.headers.iter().any(|(_, value)| value.contains(&key)),
                "{path}: the caller's key reached the provider"
            );
        }

        for (method, path) in [
            ("PUT", "/tinyfish/v1/run"),
            ("DELETE", "/tinyfish/v1/run"),
            ("GET", "/bespoke/v1/systemone"),
        ] {
            let (status, _, _) =
                send(&s.app, request(method, path, Some(&key), Body::empty())).await;
            assert!(
                [StatusCode::NOT_FOUND, StatusCode::METHOD_NOT_ALLOWED].contains(&status),
                "{method} {path}: a method the provider route does not serve answered {status}"
            );
        }
        assert_eq!(s.capture.seen().len(), expected);
        s.site.close().await;
    })
    .await;
}

/// One request to each kind of passthrough route: a registered endpoint with a key, an open
/// registered endpoint without one, a registered path inside a router pattern, and a built-in
/// provider route.
async fn sweep(app: &axum::Router, key: &str) -> Vec<(&'static str, StatusCode, bytes::Bytes)> {
    let messages =
        r#"{"model":"ptp-claude-off","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#;
    let headers = [
        ("content-type", "application/json"),
        ("anthropic-version", "2023-06-01"),
    ];
    let mut replies = Vec::new();
    for (method, path, key, body) in [
        ("GET", "/pt/echo/hello", Some(key), ""),
        ("GET", "/pt/open/x", None, ""),
        ("POST", "/engines/custom/chat/completions", Some(key), "{}"),
        ("POST", "/anthropic/v1/messages", Some(key), messages),
    ] {
        let (status, _, reply) = send(
            app,
            with_headers(request(method, path, key, Body::from(body)), &headers),
        )
        .await;
        replies.push((path, status, reply));
    }
    replies
}

#[tokio::test]
async fn builtin_provider_routes_without_a_readable_model_are_refused_before_any_upstream_call() {
    bounded(async {
        let mut s = open("http_pt_builtin_unnamed", 100).await;
        for provider in [
            "assemblyai",
            "azure_speech",
            "comprehendmedical",
            "cursor",
            "fal_ai",
            "tinyfish",
            "transcribe",
        ] {
            let group = s
                .site
                .rig
                .group(
                    &format!("ptb-{provider}"),
                    litellm_domain::admission::models::ModelGroupKind::Exact,
                    litellm_test_suite::tenant::GroupPolicy::default(),
                )
                .await;
            let cred = credential(&s.site.rig, None).await;
            let dep = s
                .site
                .rig
                .deployment(
                    group,
                    provider,
                    url::Url::parse(&s.capture.url()).unwrap(),
                    "upstream-model",
                )
                .await;
            equip(&s.site.rig, dep, Some(cred), 1).await;
        }
        s.site.rig.publish().await;
        let key = s.site.key().to_owned();
        let json = [("content-type", "application/json")];
        let body = r#"{"model":"ptb-cursor","messages":[]}"#;
        for (method, path) in UNNAMED {
            let call = |key: Option<&str>| {
                with_headers(request(method, path, key, Body::from(body)), &json)
            };
            let (status, _, _) = send(&s.app, call(None)).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {path}");
            let (status, _, answer) = send(&s.app, call(Some(&key))).await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{method} {path}: {}",
                String::from_utf8_lossy(&answer)
            );
        }
        for path in ["/transcribe", "/comprehendmedical"] {
            let (status, _, _) = send(
                &s.app,
                with_headers(request("POST", path, Some(&key), Body::from(body)), &json),
            )
            .await;
            assert!(
                [StatusCode::BAD_REQUEST, StatusCode::NOT_FOUND].contains(&status),
                "{path}: the bare prefix answered {status}"
            );
        }
        assert!(
            s.capture.seen().is_empty(),
            "a route that names no model reached the upstream"
        );
        s.site.close().await;
    })
    .await;
}

/// A cloud provider route (user ruling 45 of 2026-12-05): the deployment's provider, the request
/// path (`GROUP` is the group), the deployment's upstream model and base path, its provider
/// parameters, and what the upstream must receive.
struct Cloud {
    provider: &'static str,
    path: &'static str,
    model: &'static str,
    base: &'static str,
    params: &'static [(&'static str, &'static str)],
    upstream: &'static str,
}

const CLOUD: [Cloud; 8] = [
    Cloud {
        provider: "azure",
        path: "/azure/openai/deployments/GROUP/chat/completions",
        model: "gpt-4o",
        base: "",
        params: &[],
        upstream: "/openai/deployments/gpt-4o/chat/completions?api-version=2025-02-01-preview",
    },
    Cloud {
        provider: "azure_ai",
        path: "/azure_ai/models/chat/completions",
        model: "gpt-4o",
        base: "",
        params: &[],
        upstream: "/models/chat/completions?api-version=2025-02-01-preview",
    },
    Cloud {
        provider: "bedrock",
        path: "/bedrock/model/GROUP/converse",
        model: "anthropic.claude-3-5-sonnet-20240620-v1:0",
        base: "",
        params: &[("region", "us-east-1")],
        upstream: "/model/anthropic.claude-3-5-sonnet-20240620-v1%3A0/converse",
    },
    Cloud {
        provider: "mistral",
        path: "/mistral/v1/chat/completions",
        model: "mistral-large-latest",
        base: "/v1",
        params: &[],
        upstream: "/v1/chat/completions",
    },
    Cloud {
        provider: "nvidia_nim",
        path: "/nvidia_nim/GROUP/v1/chat/completions",
        model: "gpt-4o",
        base: "/v1",
        params: &[],
        upstream: "/v1/chat/completions",
    },
    Cloud {
        provider: "openrouter",
        path: "/openrouter/v1/chat/completions",
        model: "gpt-4o",
        base: "/api/v1",
        params: &[],
        upstream: "/api/v1/chat/completions",
    },
    Cloud {
        provider: "hosted_vllm",
        path: "/vllm/v1/chat/completions",
        model: "gpt-4o",
        base: "/v1",
        params: &[],
        upstream: "/v1/chat/completions",
    },
    Cloud {
        provider: "watsonx",
        path: "/watsonx/ml/v1/text/chat",
        model: "ibm/granite-3-8b-instruct",
        base: "",
        params: &[("project_id", "proj-deployment")],
        upstream: "/ml/v1/text/chat?version=2024-03-13",
    },
];

#[tokio::test]
async fn cloud_provider_routes_serve_the_deployment_after_authentication_and_never_the_callers_key()
{
    bounded(async {
        let mut s = open("http_pt_cloud", 100).await;
        for route in &CLOUD {
            let group = s
                .site
                .rig
                .group(
                    &format!("ptc-{}", route.provider),
                    litellm_domain::admission::models::ModelGroupKind::Exact,
                    litellm_test_suite::tenant::GroupPolicy::default(),
                )
                .await;
            let cred = credential(&s.site.rig, None).await;
            let params = litellm_domain::router::policy::DeploymentParams {
                provider: route
                    .params
                    .iter()
                    .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                    .collect(),
                ..litellm_domain::router::policy::DeploymentParams::default()
            };
            let dep = s
                .site
                .rig
                .deployment_with(
                    group,
                    route.provider,
                    url::Url::parse(&format!("{}{}", s.capture.url(), route.base)).unwrap(),
                    route.model,
                    &params,
                )
                .await;
            equip(&s.site.rig, dep, Some(cred), 1).await;
        }
        s.site.rig.publish().await;
        let key = s.site.key().to_owned();
        let json = [("content-type", "application/json")];

        let mut expected = 0;
        for route in &CLOUD {
            let group = format!("ptc-{}", route.provider);
            let path = route.path.replace("GROUP", &group);
            let body = json!({
                "model": group,
                "model_id": group,
                "messages": [{"role": "user", "content": "hi"}],
            })
            .to_string();
            let call = |key: Option<&str>| {
                with_headers(
                    request("POST", &path, key, Body::from(body.clone())),
                    &json,
                )
            };
            for presented in [None, Some("sk-not-a-key")] {
                let (status, _, _) = send(&s.app, call(presented)).await;
                assert_eq!(status, StatusCode::UNAUTHORIZED, "{path} {presented:?}");
            }
            assert_eq!(s.capture.seen().len(), expected, "{path}");

            let (status, _, answer) = send(&s.app, call(Some(&key))).await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{path}: {}",
                String::from_utf8_lossy(&answer)
            );
            expected += 1;
            let seen = s.capture.seen();
            assert_eq!(seen.len(), expected, "{path}");
            let last = &seen[expected - 1];
            assert_eq!(last.target, route.upstream, "{path}");
            assert!(
                !last.headers.iter().any(|(_, value)| value.contains(&key)),
                "{path}: the caller's key reached the provider"
            );
        }
        s.site.close().await;
    })
    .await;
}
