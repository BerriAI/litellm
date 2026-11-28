//! The search routes over HTTP (plan P9 Task 32, design §8.23.9): authentication through the real
//! authenticator of the pipeline rig, the tool name taken from the path, the listing shape and
//! the schema refusal.
//!
//! D2 exception: the service behind the routes is a typed stand-in that answers what the test
//! says and records what it was asked. The service itself is covered by
//! `app::inference::search_call`.

use std::sync::{Arc, Mutex, PoisonError};

use axum::body::Body;
use axum::http::StatusCode;
use litellm_api_http::client_ip::TrustedProxies;
use litellm_api_http::search::{SearchApi, router};
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::inference::search::{SearchCalls, SearchReply, SearchRequest, ToolListing};
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

use super::agents_list_routes::ViaServices;
use super::inference::{Site, json_of, request};
use super::send;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

#[derive(Default)]
struct Stub {
    names: Mutex<Vec<Option<String>>>,
}

impl SearchCalls for Stub {
    async fn search(&self, _: &Principal, request: SearchRequest) -> Result<SearchReply, AppError> {
        self.names
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(request.name);
        Ok(SearchReply {
            ratelimit: None,
            response: serde_json::from_value(json!({"id": "s-1", "results": []})).unwrap(),
        })
    }

    async fn tools(&self, _: &Principal) -> Result<Vec<ToolListing>, AppError> {
        Ok(vec![ToolListing {
            name: "web".to_owned(),
            provider: "deepseek".to_owned(),
            info: Map::new(),
        }])
    }
}

fn app(site: &Site, service: &Arc<Stub>, max_body: usize) -> axum::Router {
    router(SearchApi {
        auth: Arc::new(ViaServices(site.rig.services())),
        service: Arc::clone(service),
        trusted_proxies: TrustedProxies {
            cidrs: Vec::new(),
            xff_hops: 1,
        },
        identity_header_names: Vec::new(),
        webhook_header_names: Vec::new(),
        max_body_bytes: max_body,
        tasks: TaskTracker::new(),
        shutdown: CancellationToken::new(),
    })
}

const BODY: &str = r#"{"query":"a"}"#;

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn every_route_authenticates_and_the_path_names_the_tool() {
    bounded(async {
        let site = Site::open("http_search_routes", Setup::default(), 100).await;
        let service = Arc::new(Stub::default());
        let app = app(&site, &service, 1024);
        let key = site.key().to_owned();
        let calls = ["/v1/search", "/search", "/v1/search/web", "/search/web"];

        for path in calls {
            let (status, _, _) = send(&app, request("POST", path, None, Body::from(BODY))).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{path}");
        }
        for path in ["/v1/search/tools", "/search/tools"] {
            let (status, _, _) = send(&app, request("GET", path, None, Body::empty())).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{path}");
        }
        assert!(service.names.lock().unwrap().is_empty());

        for path in calls {
            let (status, _, _) =
                send(&app, request("POST", path, Some(&key), Body::from(BODY))).await;
            assert_eq!(status, StatusCode::OK, "{path}");
        }
        assert_eq!(
            service.names.lock().unwrap().clone(),
            [None, None, Some("web".to_owned()), Some("web".to_owned())]
        );

        let (status, _, body) = send(
            &app,
            request("GET", "/v1/search/tools", Some(&key), Body::empty()),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let listed: Value = json_of(&body);
        assert_eq!(listed["data"][0]["search_tool_name"], "web");
        assert_eq!(listed["data"][0]["search_provider"], "deepseek");

        let (status, _, _) = send(
            &app,
            request("POST", "/v1/search", Some(&key), Body::from("{}")),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let oversized = format!(r#"{{"query":"{}"}}"#, "x".repeat(2048));
        let (status, _, _) = send(
            &app,
            request("POST", "/v1/search", Some(&key), Body::from(oversized)),
        )
        .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        site.close().await;
    })
    .await;
}
