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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
