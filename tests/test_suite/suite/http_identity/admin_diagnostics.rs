//! Identity provider diagnostics (plan Task 31; design §8.21.14): `test` (the legacy
//! `/sso/readiness`), `jwks/refresh`, and the debug login with its callback (the legacy
//! `/sso/debug/login` and `/sso/debug/callback`). The identity provider is the real OIDC test
//! server of `support::fake_idp`; the SAML metadata comes from real certificates.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use axum::response::Response;
use http::{Method, StatusCode};
use litellm_app::identity::diagnostics::{Check, ProviderDiagnostics};
use litellm_app::identity::providers::IdentityError;
use litellm_app::identity::sso::SsoError;
use litellm_domain::authz::Role;
use litellm_domain::identity::provider::ProviderKind;
use litellm_domain::ids::IdentityProviderId;
use litellm_domain::license::feature::FeatureId;
use litellm_infra_identity::{HttpIntrospector, HttpWebhookClient, JwtVerifier, OpenIdClient};
use litellm_infra_postgres::identity::PgIdentityRepo;
use litellm_infra_redis::RedisFlowStore;
use litellm_test_suite::webhook_peer::{Reply, WebhookPeer};
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use super::admin_identity::{AdminRig, Browser, code, diagnostics_with};
use super::{BASE_URL, Req, Secrets, body_bytes, body_json, cookie_named, set_cookies};
use crate::infra_identity::webhook::{
    Redirected, SECRET as WEBHOOK_SECRET, StaticSecrets, loopback_policy,
};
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

fn webhook_provider_config(kind: ProviderKind) -> Value {
    match kind {
        ProviderKind::CustomAuthWebhook => {
            json!({"url": "https://hook.example.test/auth", "timeout_ms": 2000, "mode": "exclusive"})
        }
        _ => json!({"url": "https://hook.example.test/sso", "timeout_ms": 2000}),
    }
}

async fn add_webhooks(rig: &AdminRig) -> (IdentityProviderId, IdentityProviderId) {
    let auth = IdentityProviderId::new(Ulid::new());
    let sso = IdentityProviderId::new(Ulid::new());
    for (id, kind) in [
        (auth, ProviderKind::CustomAuthWebhook),
        (sso, ProviderKind::CustomSsoWebhook),
    ] {
        rig.base
            .provider(id, None, kind, webhook_provider_config(kind))
            .await;
    }
    (auth, sso)
}

type PeerDiagnostics = ProviderDiagnostics<
    PgIdentityRepo,
    OpenIdClient,
    JwtVerifier,
    Secrets,
    HttpIntrospector,
    Redirected<StaticSecrets>,
    RedisFlowStore,
>;

fn peer_client(rig: &AdminRig, peer: &WebhookPeer) -> Redirected<StaticSecrets> {
    let client = HttpWebhookClient::with_policy(
        &rig.base.http,
        loopback_policy(),
        StaticSecrets(WEBHOOK_SECRET),
    );
    Redirected::new(client, peer.url())
}

fn peer_diagnostics(rig: &AdminRig, peer: &WebhookPeer) -> PeerDiagnostics {
    diagnostics_with(
        &rig.base,
        peer_client(rig, peer),
        &Url::parse(BASE_URL).unwrap(),
    )
    .unwrap()
}

fn webhook_check(result: Result<(), &'static str>) -> Vec<Check> {
    vec![Check {
        name: "webhook",
        result,
    }]
}

#[tokio::test]
async fn webhook_checks_without_signing_secrets_report_unavailable() {
    bounded(async {
        let rig = AdminRig::new("admin_diag_webhook_nosecret").await;
        rig.bootstrap().await;
        let (auth, sso) = add_webhooks(&rig).await;
        for id in [auth, sso] {
            assert_eq!(
                test_checks(&rig, id).await,
                vec![pair("webhook", "error:unavailable")]
            );
        }
    })
    .await;
}

#[tokio::test]
async fn webhook_checks_call_the_peer_signed_and_name_each_failure() {
    bounded(async {
        let rig = AdminRig::new("admin_diag_webhook_peer").await;
        let (auth, sso) = add_webhooks(&rig).await;
        let mode = Arc::new(AtomicU8::new(0));
        let peer = WebhookPeer::start(WEBHOOK_SECRET, {
            let mode = Arc::clone(&mode);
            move |call| {
                let body = if call.json["path"].is_string() {
                    json!({"decision": "deny", "ttl_seconds": 30})
                } else {
                    json!({"groups": []})
                };
                match mode.load(Ordering::SeqCst) {
                    0 => Reply::Signed(body.to_string()),
                    1 => Reply::Tampered(body.to_string()),
                    2 => Reply::Signed("not json".to_owned()),
                    _ => Reply::Status(500),
                }
            }
        })
        .await
        .unwrap();
        let diagnostics = peer_diagnostics(&rig, &peer);
        let root = &rig.base.root;

        for (selected, expected) in [
            (0, Ok(())),
            (1, Err("token")),
            (2, Err("token")),
            (3, Err("unavailable")),
        ] {
            mode.store(selected, Ordering::SeqCst);
            for id in [auth, sso] {
                assert_eq!(
                    diagnostics.test(root, id).await.unwrap(),
                    webhook_check(expected),
                    "peer mode {selected}"
                );
            }
        }
        let calls = peer.calls();
        assert_eq!(calls.len(), 8);
        assert!(calls.iter().all(|call| call.signature_valid));
        assert!(
            calls
                .iter()
                .any(|call| call.json["path"] == json!("/diagnostics/test")),
            "the auth webhook probe names its diagnostics path"
        );
        assert!(
            calls
                .iter()
                .any(|call| call.json["subject"] == json!("diagnostics-probe")),
            "the sso webhook probe carries the probe subject"
        );
    })
    .await;
}

#[tokio::test]
async fn jwks_refresh_works_for_jwt_providers_and_saml_without_usable_metadata_is_unusable() {
    bounded(async {
        let rig = AdminRig::new("admin_diag_jwt_refresh").await;
        rig.bootstrap().await;
        let idp = debug_idp().await;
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
        let uri = provider_uri(jwt, "jwks/refresh");
        let before = idp.jwks_hits();
        let resp = rig.key(Method::POST, &uri).send(&rig.app).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            body_json(resp).await,
            json!({"name": "jwks", "status": "ok"})
        );
        assert_eq!(idp.jwks_hits(), before + 1);
        idp.set_jwks_fault(Some(Fault::Status(500)));
        let failed = rig.key(Method::POST, &uri).send(&rig.app).await;
        assert_eq!(
            body_json(failed).await,
            json!({"name": "jwks", "status": "error:jwks"})
        );

        let keyless = IdentityProviderId::new(Ulid::new());
        rig.base
            .provider(keyless, None, ProviderKind::Saml, saml_config(&[]))
            .await;
        assert_eq!(
            test_checks(&rig, keyless).await,
            vec![pair("metadata", "error:unusable")]
        );
    })
    .await;
}

#[tokio::test]
async fn debug_login_refusals_and_provider_failures() {
    bounded(async {
        let rig = AdminRig::new("admin_diag_debug_refusals").await;
        rig.bootstrap().await;
        let idp = debug_idp().await;
        let oidc = add_oidc(&rig, &idp).await;

        let unknown = rig
            .key(
                Method::GET,
                &provider_uri(IdentityProviderId::new(Ulid::new()), "debug-login"),
            )
            .send(&rig.app)
            .await;
        assert_eq!(unknown.status(), StatusCode::NOT_FOUND);

        idp.set_discovery_fault(Some(Fault::Status(500)));
        let failing = rig
            .key(Method::GET, &provider_uri(oidc, "debug-login"))
            .send(&rig.app)
            .await;
        assert_eq!(failing.status(), StatusCode::BAD_REQUEST);
        assert!(
            String::from_utf8(body_bytes(failing).await)
                .unwrap()
                .contains("did not start a login"),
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
        let not_oidc = rig
            .key(Method::GET, &provider_uri(jwt, "debug-login"))
            .send(&rig.app)
            .await;
        assert_eq!(not_oidc.status(), StatusCode::BAD_REQUEST);

        let started = start(&rig, oidc).await;
        let uri = callback_uri(
            &idp,
            &started,
            &FakeUser::new("sub-9", "carol@corp.example.test"),
        );
        sqlx::query!(
            "UPDATE identity_providers SET enabled = false WHERE id = $1",
            litellm_infra_postgres::ids::to_uuid(oidc.ulid())
        )
        .execute(&rig.base.pool)
        .await
        .unwrap();
        rig.base.directory.reload().await.unwrap();
        let late = Req::get(&uri).cookie(&started.cookie).send(&rig.app).await;
        assert_eq!(
            late.status(),
            StatusCode::BAD_REQUEST,
            "a provider disabled after the start no longer completes the login"
        );
        let disabled_start = rig
            .key(Method::GET, &provider_uri(oidc, "debug-login"))
            .send(&rig.app)
            .await;
        assert_eq!(disabled_start.status(), StatusCode::NOT_FOUND);

        let shadow = add_oidc(&rig, &idp).await;
        sqlx::query!(
            "UPDATE identity_providers SET mode = 'shadow' WHERE id = $1",
            litellm_infra_postgres::ids::to_uuid(shadow.ulid())
        )
        .execute(&rig.base.pool)
        .await
        .unwrap();
        rig.base.directory.reload().await.unwrap();
        let inactive = rig
            .key(Method::GET, &provider_uri(shadow, "debug-login"))
            .send(&rig.app)
            .await;
        assert_eq!(inactive.status(), StatusCode::BAD_REQUEST);

        let org_admin = rig
            .browser_with("org-admin2@example.test", None, true)
            .await;
        let hidden = org_admin
            .write(
                Method::POST,
                &provider_uri(IdentityProviderId::new(Ulid::new()), "test"),
            )
            .send(&rig.app)
            .await;
        assert_eq!(
            hidden.status(),
            StatusCode::FORBIDDEN,
            "a provider id that does not exist is not confirmed to an organization administrator"
        );
    })
    .await;
}

#[tokio::test]
async fn an_organization_provider_needs_org_idp_for_the_debug_login() {
    bounded(async {
        let rig = AdminRig::new("admin_diag_org_license").await;
        let id = IdentityProviderId::new(Ulid::new());
        rig.base
            .provider(
                id,
                Some(rig.base.org),
                ProviderKind::Oidc,
                json!({
                    "template": "generic", "issuer": "https://idp.example.test",
                    "client_id": "gateway", "scopes": ["openid", "email"],
                    "email_trust": "verified_claim",
                }),
            )
            .await;
        let peer = WebhookPeer::start(WEBHOOK_SECRET, |_| Reply::Status(500))
            .await
            .unwrap();
        let diagnostics = peer_diagnostics(&rig, &peer);

        let refused = diagnostics.debug_start(&rig.base.root, id).await;
        assert!(
            matches!(
                refused,
                Err(IdentityError::LicenseRequired {
                    feature: FeatureId::OrgIdp
                })
            ),
            "{:?}",
            refused.map(|_| ())
        );
        rig.base.grant(&["org_idp"]).await;
        let licensed = diagnostics.debug_start(&rig.base.root, id).await;
        assert!(
            !matches!(licensed, Err(IdentityError::LicenseRequired { .. })),
            "{:?}",
            licensed.map(|_| ())
        );
    })
    .await;
}

#[tokio::test]
async fn an_email_without_a_domain_is_masked_by_length_and_prefix() {
    bounded(async {
        let rig = AdminRig::new("admin_diag_mask_plain_email").await;
        rig.bootstrap().await;
        let idp = debug_idp().await;
        let oidc = add_oidc(&rig, &idp).await;

        let resp =
            debug_round_trip(&rig, &idp, oidc, &FakeUser::new("sub-77", "not-an-address")).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let claims = body_json(resp).await;
        assert_eq!(
            claims["claims"]["email"],
            json!({"len": 14, "prefix": "no"})
        );
    })
    .await;
}

#[tokio::test]
async fn diagnostics_refuse_a_public_base_url_that_cannot_carry_a_path() {
    bounded(async {
        let rig = AdminRig::new("admin_diag_bad_base").await;
        let peer = WebhookPeer::start(WEBHOOK_SECRET, |_| Reply::Status(500))
            .await
            .unwrap();
        let built = diagnostics_with(
            &rig.base,
            peer_client(&rig, &peer),
            &Url::parse("mailto:ops@example.test").unwrap(),
        );
        assert!(matches!(built, Err(SsoError::Unavailable)));
    })
    .await;
}

#[tokio::test]
async fn a_successful_jwks_refresh_is_recorded_on_the_provider_and_bumps_the_revision() {
    bounded(async {
        let rig = AdminRig::new("admin_diag_refresh_marker").await;
        rig.bootstrap().await;
        let idp = debug_idp().await;
        let oidc = add_oidc(&rig, &idp).await;
        let uri = provider_uri(oidc, "jwks/refresh");
        let provider = litellm_infra_postgres::ids::to_uuid(oidc.ulid());
        let marker = || async {
            sqlx::query_scalar!(
                r#"SELECT (jwks_refreshed_at IS NOT NULL) AS "set!" FROM identity_providers WHERE id = $1"#,
                provider
            )
            .fetch_one(&rig.base.pool)
            .await
            .unwrap()
        };
        let revision = || async {
            sqlx::query_scalar!(
                r#"SELECT revision AS "r!" FROM config_revision WHERE org_id IS NULL"#
            )
            .fetch_one(&rig.base.pool)
            .await
            .unwrap()
        };
        let audits = || async {
            sqlx::query_scalar!(
                r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'identity_provider.jwks_refresh'"#
            )
            .fetch_one(&rig.base.pool)
            .await
            .unwrap()
        };

        idp.set_jwks_fault(Some(Fault::Status(500)));
        let (revision_before, audits_before) = (revision().await, audits().await);
        let failed = rig.key(Method::POST, &uri).send(&rig.app).await;
        assert_eq!(
            body_json(failed).await,
            json!({"name": "jwks", "status": "error:jwks"})
        );
        assert!(!marker().await, "a refresh that failed changes nothing anywhere");
        assert_eq!(revision().await, revision_before);
        assert_eq!(audits().await, audits_before);

        idp.set_jwks_fault(None);
        let refreshed = rig.key(Method::POST, &uri).send(&rig.app).await;
        assert_eq!(
            body_json(refreshed).await,
            json!({"name": "jwks", "status": "ok"})
        );
        assert!(marker().await, "the refresh is on the provider row");
        assert_eq!(
            revision().await,
            revision_before + 1,
            "the revision bump reaches the other instances"
        );
        assert_eq!(audits().await, audits_before + 1);
    })
    .await;
}
