//! Identity provider diagnostics (plan Task 31; design §8.21.14): `test` (the legacy
//! `/sso/readiness`), `jwks/refresh`, and the debug login with its callback (the legacy
//! `/sso/debug/login` and `/sso/debug/callback`). The identity provider is the real OIDC test
//! server of `support::fake_idp`; the SAML metadata comes from real certificates.

use axum::response::Response;
use http::{Method, StatusCode};
use litellm_domain::authz::Role;
use litellm_domain::identity::provider::ProviderKind;
use litellm_domain::ids::IdentityProviderId;
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use super::admin_identity::{AdminRig, Browser, code};
use super::{BASE_URL, Req, body_bytes, body_json, cookie_named, set_cookies};
use crate::support::bounded;
use crate::support::fake_idp::{FakeClient, FakeIdp, FakeUser, Fault};
use crate::support::saml_idp::{IDP_ENTITY, IdpKey, expired_key, metadata_xml, rsa_key};

const BINDING_COOKIE: &str = "litellm_oidc_debug_binding";
const SECRET: &str = "diagnostics-client-secret";

pub(super) async fn debug_idp() -> FakeIdp {
    FakeIdp::start(FakeClient {
        client_id: "gateway".to_owned(),
        secret: Some(SECRET.to_owned()),
        redirect_uri: Url::parse(&format!("{BASE_URL}auth/v1/oidc/debug/callback")).unwrap(),
        require_pkce: true,
    })
    .await
    .unwrap()
}

pub(super) fn oidc_config(idp: &FakeIdp) -> Value {
    json!({
        "template": "generic", "issuer": idp.issuer().as_str(), "client_id": "gateway",
        "scopes": ["openid", "email"], "email_trust": "verified_claim",
    })
}

fn saml_config(keys: &[&IdpKey]) -> Value {
    json!({
        "idp_metadata_xml": metadata_xml(keys),
        "idp_entity_id": IDP_ENTITY,
        "sp_entity_id": "https://sp.example.test",
    })
}

fn query(pairs: &[(&str, &str)]) -> String {
    url::form_urlencoded::Serializer::new(String::new())
        .extend_pairs(pairs)
        .finish()
}

fn provider_uri(id: IdentityProviderId, tail: &str) -> String {
    format!("/admin/v1/identity-providers/{id}/{tail}")
}

pub(super) async fn add_oidc(rig: &AdminRig, idp: &FakeIdp) -> IdentityProviderId {
    let id = IdentityProviderId::new(Ulid::new());
    rig.base
        .provider(id, None, ProviderKind::Oidc, oidc_config(idp))
        .await;
    id
}

/// A debug login started by the administrator: where the browser goes, and the cookie it holds.
struct Started {
    authorize: Url,
    cookie: String,
}

async fn start(rig: &AdminRig, id: IdentityProviderId) -> Started {
    let resp = rig
        .key(Method::GET, &provider_uri(id, "debug-login"))
        .send(&rig.app)
        .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let binding = cookie_named(&resp, BINDING_COOKIE);
    assert!(binding.has("HttpOnly") && binding.has("Secure"));
    assert!(binding.has("SameSite=Lax"));
    assert_eq!(
        binding.attribute("Path").as_deref(),
        Some("/auth/v1/oidc/debug")
    );
    assert_eq!(binding.attribute("Max-Age").as_deref(), Some("600"));
    let body = body_json(resp).await;
    Started {
        authorize: Url::parse(body["authorize_url"].as_str().unwrap()).unwrap(),
        cookie: format!("{}={}", binding.name, binding.value),
    }
}

fn callback_uri(idp: &FakeIdp, started: &Started, user: &FakeUser) -> String {
    let back = idp.authorize(&started.authorize, user).unwrap();
    format!(
        "/auth/v1/oidc/debug/callback?{}",
        query(&[
            ("state", &FakeIdp::state_of(&back).unwrap()),
            ("code", &FakeIdp::code_of(&back).unwrap()),
        ])
    )
}

/// The browser's whole trip: start, sign in at the provider, the callback's reply.
pub(super) async fn debug_round_trip(
    rig: &AdminRig,
    idp: &FakeIdp,
    id: IdentityProviderId,
    user: &FakeUser,
) -> Response {
    let started = start(rig, id).await;
    let uri = callback_uri(idp, &started, user);
    Req::get(&uri).cookie(&started.cookie).send(&rig.app).await
}

async fn rows(rig: &AdminRig, table: &str) -> i64 {
    let counted = match table {
        "users" => {
            sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM users"#)
                .fetch_one(&rig.base.pool)
                .await
        }
        _ => {
            sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM user_identities"#)
                .fetch_one(&rig.base.pool)
                .await
        }
    };
    counted.unwrap()
}

fn statuses(body: &Value) -> Vec<(String, String)> {
    body["checks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            (
                c["name"].as_str().unwrap().to_owned(),
                c["status"].as_str().unwrap().to_owned(),
            )
        })
        .collect()
}

fn pair(name: &str, status: &str) -> (String, String) {
    (name.to_owned(), status.to_owned())
}

async fn test_checks(rig: &AdminRig, id: IdentityProviderId) -> Vec<(String, String)> {
    let resp = rig
        .key(Method::POST, &provider_uri(id, "test"))
        .send(&rig.app)
        .await;
    assert_eq!(resp.status(), StatusCode::OK);
    statuses(&body_json(resp).await)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn test_route_reports_each_check_per_kind() {
    bounded(async {
        let rig = AdminRig::new("admin_diag_test").await;
        rig.bootstrap().await;
        let idp = debug_idp().await;

        let oidc = add_oidc(&rig, &idp).await;
        assert_eq!(
            test_checks(&rig, oidc).await,
            vec![pair("discovery", "ok"), pair("jwks", "ok")]
        );
        idp.set_discovery_fault(Some(Fault::Status(500)));
        assert_eq!(
            test_checks(&rig, oidc).await,
            vec![pair("discovery", "error:discovery"), pair("jwks", "ok")],
            "a failing step is named by kind and the other steps still run"
        );
        idp.set_discovery_fault(None);

        let jwt = IdentityProviderId::new(Ulid::new());
        rig.base
            .provider(
                jwt,
                None,
                ProviderKind::Jwt,
                json!({
                    "issuer": "https://jwt.example.test", "audience": "gateway",
                    "jwks_uri": format!("{}/jwks", idp.issuer()),
                }),
            )
            .await;
        assert_eq!(test_checks(&rig, jwt).await, vec![pair("jwks", "ok")]);
        idp.set_jwks_fault(Some(Fault::Status(500)));
        assert_eq!(
            test_checks(&rig, jwt).await,
            vec![pair("jwks", "error:jwks")]
        );
        idp.set_jwks_fault(None);

        let introspection = IdentityProviderId::new(Ulid::new());
        rig.base
            .provider(
                introspection,
                None,
                ProviderKind::Oauth2Introspection,
                json!({
                    "endpoint": idp.introspection_url().as_str(), "client_id": "gateway",
                    "user_field": "sub", "team_field": "team_id",
                }),
            )
            .await;
        assert_eq!(
            test_checks(&rig, introspection).await,
            vec![pair("introspection", "ok")],
            "an inactive answer to a random token proves the endpoint is reachable and accepts the client"
        );

        let healthy = IdentityProviderId::new(Ulid::new());
        rig.base
            .provider(healthy, None, ProviderKind::Saml, saml_config(&[rsa_key()]))
            .await;
        assert_eq!(
            test_checks(&rig, healthy).await,
            vec![pair("metadata", "ok")]
        );
        let ended = IdentityProviderId::new(Ulid::new());
        rig.base
            .provider(
                ended,
                None,
                ProviderKind::Saml,
                saml_config(&[expired_key()]),
            )
            .await;
        assert_eq!(
            test_checks(&rig, ended).await,
            vec![pair("metadata", "error:expired")]
        );

        let scim = IdentityProviderId::new(Ulid::new());
        rig.base
            .provider(scim, None, ProviderKind::Scim, json!({}))
            .await;
        assert!(test_checks(&rig, scim).await.is_empty());

        let missing = rig
            .key(
                Method::POST,
                &provider_uri(IdentityProviderId::new(Ulid::new()), "test"),
            )
            .send(&rig.app)
            .await;
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    })
    .await;
}

async fn viewer(rig: &AdminRig) -> Browser {
    rig.browser_with("viewer@example.test", Some(Role::PlatformViewer), false)
        .await
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn jwks_refresh_forces_a_fetch_and_needs_write() {
    bounded(async {
        let rig = AdminRig::new("admin_diag_refresh").await;
        rig.bootstrap().await;
        let idp = debug_idp().await;
        let oidc = add_oidc(&rig, &idp).await;
        let uri = provider_uri(oidc, "jwks/refresh");

        for round in 1..=2 {
            let before = idp.jwks_hits();
            let resp = rig.key(Method::POST, &uri).send(&rig.app).await;
            assert_eq!(resp.status(), StatusCode::OK);
            assert_eq!(
                body_json(resp).await,
                json!({"name": "jwks", "status": "ok"})
            );
            assert_eq!(
                idp.jwks_hits(),
                before + 1,
                "refresh {round} fetched the key set past the cache"
            );
        }

        idp.set_jwks_fault(Some(Fault::Status(500)));
        let failed = rig.key(Method::POST, &uri).send(&rig.app).await;
        assert_eq!(failed.status(), StatusCode::OK);
        assert_eq!(
            body_json(failed).await,
            json!({"name": "jwks", "status": "error:jwks"})
        );
        idp.set_jwks_fault(None);

        let saml = IdentityProviderId::new(Ulid::new());
        rig.base
            .provider(saml, None, ProviderKind::Saml, saml_config(&[rsa_key()]))
            .await;
        let no_keys = rig
            .key(Method::POST, &provider_uri(saml, "jwks/refresh"))
            .send(&rig.app)
            .await;
        assert_eq!(no_keys.status(), StatusCode::BAD_REQUEST);

        let viewer = viewer(&rig).await;
        let refused = viewer.write(Method::POST, &uri).send(&rig.app).await;
        assert_eq!(refused.status(), StatusCode::FORBIDDEN);
        assert_eq!(code(&body_json(refused).await), "forbidden");
        let refused = viewer
            .write(Method::POST, &provider_uri(oidc, "test"))
            .send(&rig.app)
            .await;
        assert_eq!(
            refused.status(),
            StatusCode::FORBIDDEN,
            "a read-only role cannot run the connectivity test either"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn debug_login_is_platform_admin_only_and_redacts_claims() {
    bounded(async {
        let rig = AdminRig::new("admin_diag_debug").await;
        rig.bootstrap().await;
        let idp = debug_idp().await;
        let oidc = add_oidc(&rig, &idp).await;
        let users = rows(&rig, "users").await;
        let identities = rows(&rig, "user_identities").await;

        let user = FakeUser::new("subject-abcdef-123456", "alice.secret@corp.example.test");
        let resp = debug_round_trip(&rig, &idp, oidc, &user).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            set_cookies(&resp).len(),
            1,
            "only the binding cookie is cleared, no session is issued"
        );
        let text = String::from_utf8(body_bytes(resp).await).unwrap();
        assert!(
            !text.contains("alice.secret") && !text.contains("subject-abcdef-123456"),
            "no raw email local part or subject: {text}"
        );
        assert!(!text.contains("eyJ"), "no token is shown");
        let claims: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(claims["claims"]["email"], json!("***@corp.example.test"));
        assert_eq!(
            claims["claims"]["subject"],
            json!({"len": 21, "prefix": "su"})
        );
        assert_eq!(claims["claims"]["email_verified"], json!(true));
        assert_eq!(rows(&rig, "users").await, users, "no user was created");
        assert_eq!(rows(&rig, "user_identities").await, identities);

        let not_oidc = IdentityProviderId::new(Ulid::new());
        rig.base
            .provider(
                not_oidc,
                None,
                ProviderKind::Saml,
                saml_config(&[rsa_key()]),
            )
            .await;
        let refused = rig
            .key(Method::GET, &provider_uri(not_oidc, "debug-login"))
            .send(&rig.app)
            .await;
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST);

        let viewer = viewer(&rig).await;
        let refused = viewer
            .get(&provider_uri(oidc, "debug-login"))
            .send(&rig.app)
            .await;
        assert_eq!(refused.status(), StatusCode::FORBIDDEN);
        let unauthenticated = Req::get(&provider_uri(oidc, "debug-login"))
            .send(&rig.app)
            .await;
        assert_eq!(unauthenticated.status(), StatusCode::UNAUTHORIZED);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn org_admin_cannot_debug_login() {
    bounded(async {
        let rig = AdminRig::new("admin_diag_org_admin").await;
        rig.bootstrap().await;
        let idp = debug_idp().await;
        let oidc = add_oidc(&rig, &idp).await;
        let org_admin = rig.browser_with("org-admin@example.test", None, true).await;
        let refused = org_admin
            .get(&provider_uri(oidc, "debug-login"))
            .send(&rig.app)
            .await;
        assert_eq!(refused.status(), StatusCode::FORBIDDEN);
        assert_eq!(code(&body_json(refused).await), "forbidden");
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn debug_callback_is_one_shot_and_binding_bound() {
    bounded(async {
        let rig = AdminRig::new("admin_diag_callback").await;
        rig.bootstrap().await;
        let idp = debug_idp().await;
        let oidc = add_oidc(&rig, &idp).await;
        let user = FakeUser::new("sub-1", "bob@corp.example.test");

        let started = start(&rig, oidc).await;
        let uri = callback_uri(&idp, &started, &user);
        let without_binding = Req::get(&uri).send(&rig.app).await;
        assert_eq!(without_binding.status(), StatusCode::BAD_REQUEST);
        let right_binding_late = Req::get(&uri).cookie(&started.cookie).send(&rig.app).await;
        assert_eq!(
            right_binding_late.status(),
            StatusCode::BAD_REQUEST,
            "the state was spent by the first attempt, whoever made it"
        );

        let started = start(&rig, oidc).await;
        let uri = callback_uri(&idp, &started, &user);
        let other = Req::get(&uri)
            .cookie(&format!("{BINDING_COOKIE}=not-the-binding-secret"))
            .send(&rig.app)
            .await;
        assert_eq!(other.status(), StatusCode::BAD_REQUEST);

        let started = start(&rig, oidc).await;
        let uri = callback_uri(&idp, &started, &user);
        let first = Req::get(&uri).cookie(&started.cookie).send(&rig.app).await;
        assert_eq!(first.status(), StatusCode::OK);
        let replay = Req::get(&uri).cookie(&started.cookie).send(&rig.app).await;
        assert_eq!(replay.status(), StatusCode::BAD_REQUEST);

        let forged = Req::get("/auth/v1/oidc/debug/callback?state=nope&code=nope")
            .cookie(&started.cookie)
            .send(&rig.app)
            .await;
        assert_eq!(forged.status(), StatusCode::BAD_REQUEST);
    })
    .await;
}
