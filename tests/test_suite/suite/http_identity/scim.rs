//! `/scim/v2/*` (plan Task 28; design §8.21.7; A.2-g24; D19, E-T26-1): the legacy routes, the
//! RFC 7644 error shape, the body limit and the throttle of tokens that do not work. The request
//! bodies are the canonical documents of RFC 7644 and the IdP vendors under `fixtures/scim`.

use std::sync::Arc;

use axum::Router;
use http::{Method, StatusCode};
use litellm_api_http::scim::{ScimState, router};
use litellm_app::identity::scim::{Scim, ScimStores, TokenRequest};
use litellm_app::license::{Gate, GateCounters};
use litellm_app::{OsSecretRng, SystemClock, UlidGen};
use litellm_domain::identity::provider::ProviderKind;
use litellm_domain::identity::scim::{GROUP_SCHEMA, PATCH_SCHEMA, USER_SCHEMA};
use litellm_domain::ids::{IdentityProviderId, UserId};
use litellm_infra_postgres::identity::PgIdentityRepo;
use litellm_infra_postgres::license::PgLicenseRepo;
use litellm_infra_postgres::scim::PgScimRepo;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;

use super::{BASE_URL, Base, Req, body_bytes, body_json, edge, header};
use crate::support::bounded;
use crate::support::scim_replay::{self, ScimTransport, batches};

const SCIM_JSON: &str = "application/scim+json";
const ERROR_SCHEMA: &str = "urn:ietf:params:scim:api:messages:2.0:Error";

type TestScim = Scim<PgScimRepo, PgIdentityRepo, PgLicenseRepo, UlidGen, SystemClock, OsSecretRng>;

struct Rig {
    _base: Base,
    app: Router,
    token: SecretValue,
}

impl Rig {
    async fn new(case: &str, config: Value) -> Rig {
        let base = Base::new(case).await;
        base.grant(&["scim"]).await;
        let provider = IdentityProviderId::new(Ulid::new());
        base.provider(provider, None, ProviderKind::Scim, config)
            .await;
        let scim: Arc<TestScim> = Arc::new(Scim::new(
            ScimStores {
                repo: PgScimRepo::new(&base.pools, Arc::new(UlidGen)),
                identity: base.identity.clone(),
                directory: base.directory.clone(),
                gate: Gate::new(
                    base.license.clone(),
                    PgLicenseRepo::new(&base.pools, Arc::new(UlidGen)),
                    UlidGen,
                    Arc::new(GateCounters::default()),
                ),
                license: base.license.clone(),
            },
            UlidGen,
            SystemClock,
            OsSecretRng,
            BASE_URL,
        ));
        let token = scim
            .create_token(&base.root, provider, TokenRequest::default())
            .await
            .unwrap()
            .secret;
        let app = router(ScimState {
            scim,
            throttle: Arc::new(base.gate()),
            edge: edge(&[], true, None),
        });
        Rig {
            _base: base,
            app,
            token,
        }
    }

    fn bearer(&self) -> String {
        format!("Bearer {}", self.token.expose())
    }

    fn request(&self, method: Method, uri: &str, body: Option<&Value>) -> Req {
        let req = Req::new(method, uri).header("authorization", &self.bearer());
        match body {
            Some(body) => req.raw(SCIM_JSON, body.to_string().into_bytes()),
            None => req,
        }
    }

    async fn call(
        &self,
        method: Method,
        uri: &str,
        body: Option<&Value>,
    ) -> axum::response::Response {
        self.request(method, uri, body).send(&self.app).await
    }
}

fn user_body(name: &str) -> Value {
    json!({
        "schemas": [USER_SCHEMA], "userName": name, "displayName": format!("Name of {name}"),
        "externalId": format!("ext-{name}"), "active": true,
    })
}

fn group_body(name: &str) -> Value {
    json!({"schemas": [GROUP_SCHEMA], "displayName": name, "members": []})
}

fn patch_active(active: bool) -> Value {
    json!({"schemas": [PATCH_SCHEMA], "Operations": [{"op": "replace", "path": "active", "value": active}]})
}

async fn created_id(rig: &Rig, path: &str, body: &Value) -> String {
    let resp = rig.call(Method::POST, path, Some(body)).await;
    assert_eq!(resp.status(), StatusCode::CREATED);
    body_json(resp).await["id"].as_str().unwrap().to_owned()
}

fn assert_scim_error(body: &Value, status: &str) {
    assert_eq!(body["schemas"], json!([ERROR_SCHEMA]));
    assert_eq!(body["status"], json!(status), "the status is a string");
    assert!(body["detail"].is_string());
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn content_type_errors_and_retry_after() {
    bounded(async {
        let rig = Rig::new("http_scim_errors", json!({"guard": {"threshold_min": 2}})).await;

        let anonymous = Req::get("/scim/v2/Users").send(&rig.app).await;
        assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            header(&anonymous, "content-type").as_deref(),
            Some(SCIM_JSON)
        );
        assert_scim_error(&body_json(anonymous).await, "401");

        let created = rig
            .call(
                Method::POST,
                "/scim/v2/Users",
                Some(&user_body("a@example.test")),
            )
            .await;
        assert_eq!(created.status(), StatusCode::CREATED);
        assert_eq!(header(&created, "content-type").as_deref(), Some(SCIM_JSON));
        let location = header(&created, "location").unwrap();
        let first = body_json(created).await;
        assert_eq!(first["meta"]["location"], json!(location));

        let missing = rig
            .call(
                Method::GET,
                &format!("/scim/v2/Users/{}", UserId::new(Ulid::new())),
                None,
            )
            .await;
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
        assert_eq!(header(&missing, "content-type").as_deref(), Some(SCIM_JSON));
        assert_scim_error(&body_json(missing).await, "404");

        let broken = rig
            .request(Method::POST, "/scim/v2/Users", None)
            .raw(SCIM_JSON, b"{not json".to_vec())
            .send(&rig.app)
            .await;
        assert_eq!(broken.status(), StatusCode::BAD_REQUEST);
        let body = body_json(broken).await;
        assert_scim_error(&body, "400");
        assert_eq!(body["scimType"], "invalidSyntax");

        let bad_paging = rig
            .call(Method::GET, "/scim/v2/Users?startIndex=abc", None)
            .await;
        assert_eq!(bad_paging.status(), StatusCode::BAD_REQUEST);

        let b = created_id(&rig, "/scim/v2/Users", &user_body("b@example.test")).await;
        let c = created_id(&rig, "/scim/v2/Users", &user_body("c@example.test")).await;
        let a = first["id"].as_str().unwrap().to_owned();
        for id in [&a, &b] {
            let gone = rig
                .call(Method::DELETE, &format!("/scim/v2/Users/{id}"), None)
                .await;
            assert_eq!(gone.status(), StatusCode::NO_CONTENT);
        }
        let tripped = rig
            .call(Method::DELETE, &format!("/scim/v2/Users/{c}"), None)
            .await;
        assert_eq!(tripped.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(
            header(&tripped, "retry-after")
                .unwrap()
                .parse::<u64>()
                .unwrap()
                >= 1
        );
        assert_eq!(header(&tripped, "content-type").as_deref(), Some(SCIM_JSON));
        assert_scim_error(&body_json(tripped).await, "503");
        let still_readable = rig.call(Method::GET, "/scim/v2/Users", None).await;
        assert_eq!(
            still_readable.status(),
            StatusCode::OK,
            "reads are not destructive"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn all_legacy_routes_answer() {
    bounded(async {
        let rig = Rig::new("http_scim_routes", json!({})).await;
        let user = created_id(&rig, "/scim/v2/Users", &user_body("route@example.test")).await;
        let group = created_id(&rig, "/scim/v2/Groups", &group_body("route-group")).await;
        let schema = format!("/scim/v2/Schemas/{USER_SCHEMA}");
        let user_path = format!("/scim/v2/Users/{user}");
        let group_path = format!("/scim/v2/Groups/{group}");
        let put_user = user_body("route@example.test");
        let put_group = group_body("route-group");
        let patch = patch_active(true);
        let patch_group = json!({"schemas": [PATCH_SCHEMA], "Operations": [
            {"op": "replace", "path": "displayName", "value": "renamed-group"}]});

        let routes: Vec<(Method, &str, Option<&Value>)> = vec![
            (Method::GET, "/scim/v2", None),
            (Method::GET, "/scim/v2/", None),
            (Method::GET, "/scim/v2/ServiceProviderConfig", None),
            (Method::GET, "/scim/v2/Schemas", None),
            (Method::GET, schema.as_str(), None),
            (Method::GET, "/scim/v2/ResourceTypes", None),
            (Method::GET, "/scim/v2/ResourceTypes/User", None),
            (Method::GET, "/scim/v2/Users", None),
            (Method::GET, user_path.as_str(), None),
            (Method::PUT, user_path.as_str(), Some(&put_user)),
            (Method::PATCH, user_path.as_str(), Some(&patch)),
            (Method::GET, "/scim/v2/Groups", None),
            (Method::GET, group_path.as_str(), None),
            (Method::PUT, group_path.as_str(), Some(&put_group)),
            (Method::PATCH, group_path.as_str(), Some(&patch_group)),
            (Method::DELETE, group_path.as_str(), None),
            (Method::DELETE, user_path.as_str(), None),
        ];
        for (method, path, body) in routes {
            let resp = rig.call(method.clone(), path, body).await;
            let status = resp.status();
            assert!(
                !matches!(
                    status,
                    StatusCode::NOT_FOUND
                        | StatusCode::METHOD_NOT_ALLOWED
                        | StatusCode::UNAUTHORIZED
                        | StatusCode::FORBIDDEN
                        | StatusCode::INTERNAL_SERVER_ERROR
                ),
                "{method} {path} answered {status}"
            );
        }
        for (method, path, body) in [
            (
                Method::POST,
                "/scim/v2/Users",
                user_body("second@example.test"),
            ),
            (Method::POST, "/scim/v2/Groups", group_body("second-group")),
        ] {
            let resp = rig.call(method.clone(), path, Some(&body)).await;
            assert_eq!(resp.status(), StatusCode::CREATED, "{method} {path}");
        }

        let config = body_json(
            rig.call(Method::GET, "/scim/v2/ServiceProviderConfig", None)
                .await,
        )
        .await;
        assert_eq!(config["patch"]["supported"], true);
        let one = body_json(rig.call(Method::GET, &schema, None).await).await;
        assert_eq!(one["id"], USER_SCHEMA);
        let types = body_json(
            rig.call(Method::GET, "/scim/v2/ResourceTypes/Group", None)
                .await,
        )
        .await;
        assert_eq!(types["endpoint"], "/Groups");
        let unknown = rig
            .call(Method::GET, "/scim/v2/Schemas/urn:nope", None)
            .await;
        assert_eq!(unknown.status(), StatusCode::NOT_FOUND);
        assert_scim_error(&body_json(unknown).await, "404");

        let wrong_method = rig
            .call(Method::PUT, "/scim/v2/Users", Some(&put_user))
            .await;
        assert_eq!(wrong_method.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(header(&wrong_method, "allow").as_deref(), Some("GET, POST"));
        let wrong_item = rig.call(Method::POST, &user_path, Some(&put_user)).await;
        assert_eq!(wrong_item.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(
            header(&wrong_item, "allow").as_deref(),
            Some("GET, PUT, PATCH, DELETE")
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn scim_body_over_one_mebibyte_is_refused_after_authentication() {
    bounded(async {
        let rig = Rig::new("http_scim_body", json!({})).await;
        let big = "x".repeat(1024 * 1024 + 1);
        let body = json!({"schemas": [USER_SCHEMA], "userName": "big@example.test", "displayName": big});

        let anonymous = Req::post("/scim/v2/Users")
            .raw(SCIM_JSON, body.to_string().into_bytes())
            .send(&rig.app)
            .await;
        assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);

        let resp = rig.call(Method::POST, "/scim/v2/Users", Some(&body)).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_scim_error(&body_json(resp).await, "413");

        let fits = json!({"schemas": [USER_SCHEMA], "userName": "fits@example.test", "displayName": "x".repeat(900 * 1024)});
        let resp = rig.call(Method::POST, "/scim/v2/Users", Some(&fits)).await;
        assert_ne!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn tokens_that_do_not_work_throttle_their_source() {
    bounded(async {
        let rig = Rig::new("http_scim_throttle", json!({})).await;
        let guess = |n: usize| {
            Req::get("/scim/v2/Users").header(
                "authorization",
                &format!("Bearer scim-guess{n:03}-{}", "a".repeat(32)),
            )
        };

        for n in 0..10 {
            let resp = guess(n).send(&rig.app).await;
            assert!(
                matches!(
                    resp.status(),
                    StatusCode::UNAUTHORIZED | StatusCode::TOO_MANY_REQUESTS
                ),
                "guess {n}"
            );
        }
        let banned = rig.call(Method::GET, "/scim/v2/Users", None).await;
        assert_eq!(banned.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(header(&banned, "retry-after").is_some());
        assert_eq!(header(&banned, "content-type").as_deref(), Some(SCIM_JSON));
        assert_scim_error(&body_json(banned).await, "429");

        let elsewhere = rig
            .request(Method::GET, "/scim/v2/Users", None)
            .from([203, 0, 113, 77])
            .send(&rig.app)
            .await;
        assert_eq!(elsewhere.status(), StatusCode::OK);
        for _ in 0..12 {
            let ok = rig
                .request(Method::GET, "/scim/v2/Users", None)
                .from([203, 0, 113, 78])
                .send(&rig.app)
                .await;
            assert_eq!(
                ok.status(),
                StatusCode::OK,
                "valid tokens are never counted"
            );
        }
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn token_failures_are_counted_with_the_configured_login_throttle() {
    bounded(async {
        let rig = Rig::new("http_scim_configured_throttle", json!({})).await;
        let guess = |n: usize, source: [u8; 4]| {
            Req::get("/scim/v2/Users").from(source).header(
                "authorization",
                &format!("Bearer scim-guess{n:03}-{}", "a".repeat(32)),
            )
        };

        rig._base.set_max_failures(2).await;
        for n in 0..2 {
            guess(n, [203, 0, 113, 61]).send(&rig.app).await;
        }
        let tight = guess(2, [203, 0, 113, 61]).send(&rig.app).await;
        assert_eq!(
            tight.status(),
            StatusCode::TOO_MANY_REQUESTS,
            "banned at the configured 2, not at the default 10"
        );

        rig._base.set_max_failures(15).await;
        for n in 0..12 {
            let resp = guess(n, [203, 0, 113, 62]).send(&rig.app).await;
            assert_eq!(
                resp.status(),
                StatusCode::UNAUTHORIZED,
                "a relaxed limit is not the default 10 (failure {n})"
            );
        }
    })
    .await;
}

impl ScimTransport for Rig {
    async fn send(&self, method: &str, path: &str, body: Option<&Value>) -> scim_replay::Reply {
        let method = Method::from_bytes(method.as_bytes()).unwrap();
        let resp = self.call(method, &format!("/scim/v2{path}"), body).await;
        let status = resp.status().as_u16();
        let bytes = body_bytes(resp).await;
        scim_replay::Reply {
            status,
            body: (!bytes.is_empty()).then(|| serde_json::from_slice(&bytes).unwrap()),
        }
    }
}

/// Replays the sample and the checked-in recording of `vendor` over HTTP against a platform
/// SCIM provider (plan E-T28-3; live register G12).
async fn replay_over_http(vendor: &str, case: &str) {
    let batches = batches(vendor);
    assert!(!batches.is_empty(), "{vendor} has no batch to replay");
    for (n, batch) in batches.iter().enumerate() {
        let rig = Rig::new(&format!("{case}_{n}"), json!({})).await;
        let replayed = scim_replay::replay(&rig, batch).await;
        assert_eq!(replayed, batch.exchanges.len());
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn recorded_okta_requests_replay() {
    bounded(replay_over_http("okta", "http_rec_okta")).await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn recorded_entra_requests_replay() {
    bounded(replay_over_http("entra", "http_rec_entra")).await;
}
