//! `/auth/v1/*` (plan Task 28; design §8.21.14, §8.21.4, §8.21.10; D12, D30, E-T20-1, E-T21-2):
//! cookies and CSRF, local login and its throttle keyed by the client address, the OIDC and SAML
//! browser flows, logout.

use axum::Router;
use http::StatusCode;
use litellm_api_http::auth_v1::{AuthV1State, router};
use litellm_api_http::session::PublicEdge;
use litellm_domain::identity::provider::ProviderKind;
use litellm_domain::ids::IdentityProviderId;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use super::{
    BASE_URL, Base, PASSWORD, Req, SetCookie, body_bytes, body_json, cookie_named, edge, header,
    set_cookies,
};
use crate::support::bounded;
use crate::support::fake_idp::{FakeClient, FakeIdp, FakeUser};
use crate::support::saml_idp::{IDP_ENTITY, SP_ENTITY, Spec, metadata_xml, rsa_key};

const SAML_CASE_ACS_BODY: usize = 400 * 1024;

fn app(base: &Base, edge: PublicEdge) -> Router {
    router(AuthV1State {
        sso: base.sso(),
        local: base.local_login(),
        sessions: std::sync::Arc::clone(&base.sessions),
        edge,
    })
}

fn login_body(email: &str, password: &str) -> Value {
    json!({"email": email, "password": password})
}

fn oidc_config(idp: &FakeIdp) -> Value {
    json!({
        "template": "generic", "issuer": idp.issuer().as_str(), "client_id": "gateway",
        "scopes": ["openid", "email"], "email_trust": "verified_claim",
        "claim_map": {"groups": "groups"},
    })
}

fn saml_config() -> Value {
    json!({
        "idp_metadata_xml": metadata_xml(&[rsa_key()]),
        "idp_entity_id": IDP_ENTITY,
        "sp_entity_id": SP_ENTITY,
        "max_issue_delay_s": 300,
        "attribute_map": {"email": "email", "display_name": "displayName", "groups": "groups"},
    })
}

async fn oidc_idp() -> FakeIdp {
    FakeIdp::start(FakeClient {
        client_id: "gateway".to_owned(),
        secret: None,
        redirect_uri: Url::parse(&format!("{BASE_URL}auth/v1/oidc/callback")).unwrap(),
        require_pkce: true,
    })
    .await
    .unwrap()
}

fn query(pairs: &[(&str, &str)]) -> String {
    url::form_urlencoded::Serializer::new(String::new())
        .extend_pairs(pairs)
        .finish()
}

fn cookie_header(cookie: &SetCookie) -> String {
    format!("{}={}", cookie.name, cookie.value)
}

/// The browser's trip through the sign-in page of the provider and back; the callback's reply.
async fn oidc_round_trip(
    app: &Router,
    idp: &FakeIdp,
    provider: IdentityProviderId,
    return_to: Option<&str>,
    user: &FakeUser,
) -> axum::response::Response {
    let start = match return_to {
        Some(path) => format!(
            "/auth/v1/oidc/{provider}/login?{}",
            query(&[("return_to", path)])
        ),
        None => format!("/auth/v1/oidc/{provider}/login"),
    };
    let login = Req::get(&start).send(app).await;
    assert_eq!(login.status(), StatusCode::FOUND);
    let authorize = Url::parse(&header(&login, "location").unwrap()).unwrap();
    let binding = cookie_named(&login, "litellm_oidc_binding");
    let back = idp.authorize(&authorize, user).unwrap();
    let callback = format!(
        "/auth/v1/oidc/callback?{}",
        query(&[
            ("state", &FakeIdp::state_of(&back).unwrap()),
            ("code", &FakeIdp::code_of(&back).unwrap()),
        ])
    );
    Req::get(&callback)
        .cookie(&cookie_header(&binding))
        .send(app)
        .await
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn local_login_sets_secure_cookies_and_csrf() {
    bounded(async {
        let base = Base::new("http_local_cookies").await;
        base.user_with_password("alice@example.test", PASSWORD)
            .await;
        let body = login_body("alice@example.test", PASSWORD);

        let secure = app(&base, edge(&[], true, None));
        let resp = Req::post("/auth/v1/local/login")
            .json(&body)
            .send(&secure)
            .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(header(&resp, "cache-control").as_deref(), Some("no-store"));
        assert_eq!(set_cookies(&resp).len(), 2);
        let session = cookie_named(&resp, "__Host-litellm_session");
        assert!(session.has("HttpOnly") && session.has("Secure"));
        assert_eq!(session.attribute("SameSite").as_deref(), Some("Strict"));
        assert_eq!(session.attribute("Path").as_deref(), Some("/"));
        assert_eq!(session.attribute("Domain"), None);
        let csrf = cookie_named(&resp, "litellm_csrf");
        assert!(!csrf.has("HttpOnly"), "the page must be able to read it");
        assert!(csrf.has("Secure"));
        assert_eq!(csrf.attribute("SameSite").as_deref(), Some("Strict"));
        assert_eq!(csrf.attribute("Path").as_deref(), Some("/"));
        assert_eq!((session.value.len(), csrf.value.len()), (43, 43));
        assert_ne!(session.value, csrf.value);
        assert!(body_json(resp).await["expires_at"].is_string());

        let plain = app(&base, edge(&[], false, None));
        let resp = Req::post("/auth/v1/local/login")
            .json(&body)
            .send(&plain)
            .await;
        let session = cookie_named(&resp, "litellm_session");
        assert!(session.has("HttpOnly") && !session.has("Secure"));
        assert_eq!(session.attribute("SameSite").as_deref(), Some("Strict"));

        let scoped = app(&base, edge(&[], true, Some("example.test")));
        let resp = Req::post("/auth/v1/local/login")
            .json(&body)
            .send(&scoped)
            .await;
        let session = cookie_named(&resp, "litellm_session");
        assert_eq!(session.attribute("Domain").as_deref(), Some("example.test"));
        assert!(
            set_cookies(&resp).iter().all(|c| !c.starts_with("__Host-")),
            "the __Host- prefix forbids a Domain attribute"
        );

        let wrong = Req::post("/auth/v1/local/login")
            .json(&login_body("alice@example.test", "wrong-password-0123"))
            .send(&secure)
            .await;
        assert_eq!(wrong.status(), StatusCode::UNAUTHORIZED);
        assert!(set_cookies(&wrong).is_empty());
        assert_eq!(
            body_json(wrong).await,
            json!({"code": "invalid_credentials"})
        );

        let form = Req::post("/auth/v1/local/login")
            .raw(
                "application/x-www-form-urlencoded",
                b"email=alice%40example.test&password=x".to_vec(),
            )
            .send(&secure)
            .await;
        assert_eq!(
            form.status(),
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "a forged cross-site form never reaches the login"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn local_login_code_is_exchanged_once_for_the_session() {
    bounded(async {
        let base = Base::new("http_local_exchange").await;
        base.user_with_password("alice@example.test", PASSWORD)
            .await;
        let app = app(&base, edge(&[], true, None));

        let issued = Req::post("/auth/v1/local/login")
            .json(&json!({"email": "alice@example.test", "password": PASSWORD, "response": "code"}))
            .send(&app)
            .await;
        assert_eq!(issued.status(), StatusCode::OK);
        assert!(set_cookies(&issued).is_empty(), "the code is not a session");
        let code = body_json(issued).await["code"].as_str().unwrap().to_owned();

        let exchanged = Req::post("/auth/v1/local/exchange")
            .json(&json!({"code": code}))
            .send(&app)
            .await;
        assert_eq!(exchanged.status(), StatusCode::OK);
        assert_eq!(
            cookie_named(&exchanged, "__Host-litellm_session")
                .value
                .len(),
            43
        );

        let replay = Req::post("/auth/v1/local/exchange")
            .json(&json!({"code": code}))
            .send(&app)
            .await;
        assert_eq!(replay.status(), StatusCode::UNAUTHORIZED);
        assert!(set_cookies(&replay).is_empty());

        let unknown = Req::post("/auth/v1/local/login")
            .json(
                &json!({"email": "alice@example.test", "password": PASSWORD, "response": "token"}),
            )
            .send(&app)
            .await;
        assert_eq!(unknown.status(), StatusCode::BAD_REQUEST);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn xff_from_trusted_proxy_drives_throttle_key() {
    bounded(async {
        let base = Base::new("http_xff_throttle").await;
        base.user_with_password("alice@example.test", PASSWORD)
            .await;
        let app = app(&base, edge(&["10.0.0.0/8"], true, None));
        let from_proxy = |xff: &str, email: &str, password: &str| {
            Req::post("/auth/v1/local/login")
                .from([10, 0, 0, 2])
                .header("x-forwarded-for", xff)
                .json(&login_body(email, password))
        };

        for i in 0..10 {
            let failed = from_proxy(
                "198.51.100.7",
                &format!("nobody{i}@example.test"),
                "bad-password-0123",
            )
            .send(&app)
            .await;
            let limit_reached = i == 9 && failed.status() == StatusCode::TOO_MANY_REQUESTS;
            assert!(
                failed.status() == StatusCode::UNAUTHORIZED || limit_reached,
                "failure {i}"
            );
        }
        let banned = from_proxy("198.51.100.7", "alice@example.test", PASSWORD)
            .send(&app)
            .await;
        assert_eq!(banned.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(
            header(&banned, "retry-after")
                .unwrap()
                .parse::<u64>()
                .unwrap()
                >= 1
        );
        assert_eq!(body_json(banned).await, json!({"code": "throttled"}));

        let other_client = from_proxy("198.51.100.8", "alice@example.test", PASSWORD)
            .send(&app)
            .await;
        assert_eq!(
            other_client.status(),
            StatusCode::OK,
            "another client behind the same proxy is not affected"
        );

        let untrusted = |xff: &str, email: &str, password: &str| {
            Req::post("/auth/v1/local/login")
                .from([203, 0, 113, 50])
                .header("x-forwarded-for", xff)
                .json(&login_body(email, password))
        };
        for i in 0..10 {
            let failed = untrusted(
                "198.51.100.20",
                &format!("ghost{i}@example.test"),
                "bad-password-0123",
            )
            .send(&app)
            .await;
            assert!(matches!(
                failed.status(),
                StatusCode::UNAUTHORIZED | StatusCode::TOO_MANY_REQUESTS
            ));
        }
        let spoofed = untrusted("198.51.100.21", "alice@example.test", PASSWORD)
            .send(&app)
            .await;
        assert_eq!(
            spoofed.status(),
            StatusCode::TOO_MANY_REQUESTS,
            "a peer that is not a trusted proxy cannot choose its own address"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn oidc_callback_never_redirects_off_origin() {
    bounded(async {
        let base = Base::new("http_oidc_return").await;
        let idp = oidc_idp().await;
        let provider = IdentityProviderId::new(Ulid::new());
        base.provider(provider, None, ProviderKind::Oidc, oidc_config(&idp))
            .await;
        let app = app(&base, edge(&[], true, None));
        let alice = FakeUser::new("sub-alice", "alice@example.test");

        let login = Req::get(&format!("/auth/v1/oidc/{provider}/login"))
            .send(&app)
            .await;
        let binding = cookie_named(&login, "litellm_oidc_binding");
        assert!(binding.has("HttpOnly") && binding.has("Secure"));
        assert_eq!(binding.attribute("SameSite").as_deref(), Some("Lax"));
        assert_eq!(binding.attribute("Path").as_deref(), Some("/auth/v1/oidc"));
        assert_eq!(binding.attribute("Max-Age").as_deref(), Some("600"));
        assert_eq!(header(&login, "cache-control").as_deref(), Some("no-store"));

        for (asked, expected) in [
            (Some("//evil.example"), "/"),
            (Some("https://evil.example/x"), "/"),
            (Some("/\\evil.example"), "/"),
            (Some("/ui/keys?tab=1"), "/ui/keys?tab=1"),
            (None, "/"),
        ] {
            let done = oidc_round_trip(&app, &idp, provider, asked, &alice).await;
            assert_eq!(done.status(), StatusCode::FOUND, "{asked:?}");
            assert_eq!(
                header(&done, "location").as_deref(),
                Some(expected),
                "{asked:?}"
            );
            assert_eq!(header(&done, "cache-control").as_deref(), Some("no-store"));
            assert_eq!(
                cookie_named(&done, "__Host-litellm_session").value.len(),
                43
            );
            let cleared = cookie_named(&done, "litellm_oidc_binding");
            assert_eq!(cleared.attribute("Max-Age").as_deref(), Some("0"));
            assert_eq!(cleared.attribute("Path").as_deref(), Some("/auth/v1/oidc"));
        }
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_login_that_names_no_path_ends_at_the_configured_default() {
    bounded(async {
        let base = Base::new("http_oidc_default_return").await;
        let idp = oidc_idp().await;
        let provider = IdentityProviderId::new(Ulid::new());
        base.provider(provider, None, ProviderKind::Oidc, oidc_config(&idp))
            .await;
        let app = router(AuthV1State {
            sso: base.sso_returning_to(None, Some("/ui")),
            local: base.local_login(),
            sessions: std::sync::Arc::clone(&base.sessions),
            edge: edge(&[], true, None),
        });
        let alice = FakeUser::new("sub-alice", "alice@example.test");

        let unnamed = oidc_round_trip(&app, &idp, provider, None, &alice).await;
        assert_eq!(header(&unnamed, "location").as_deref(), Some("/ui"));
        let named = oidc_round_trip(&app, &idp, provider, Some("/ui/keys"), &alice).await;
        assert_eq!(header(&named, "location").as_deref(), Some("/ui/keys"));
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn oidc_callback_without_the_binding_of_this_browser_ends_at_the_login_page() {
    bounded(async {
        let base = Base::new("http_oidc_binding").await;
        let idp = oidc_idp().await;
        let provider = IdentityProviderId::new(Ulid::new());
        base.provider(provider, None, ProviderKind::Oidc, oidc_config(&idp))
            .await;
        let app = app(&base, edge(&[], true, None));
        let alice = FakeUser::new("sub-alice", "alice@example.test");

        let login = Req::get(&format!("/auth/v1/oidc/{provider}/login"))
            .send(&app)
            .await;
        let authorize = Url::parse(&header(&login, "location").unwrap()).unwrap();
        let back = idp.authorize(&authorize, &alice).unwrap();
        let callback = format!(
            "/auth/v1/oidc/callback?{}",
            query(&[
                ("state", &FakeIdp::state_of(&back).unwrap()),
                ("code", &FakeIdp::code_of(&back).unwrap()),
            ])
        );
        let foreign = Req::get(&callback)
            .cookie("litellm_oidc_binding=another-browsers-secret")
            .send(&app)
            .await;
        assert_eq!(foreign.status(), StatusCode::FOUND);
        assert_eq!(
            header(&foreign, "location").as_deref(),
            Some("/ui/login?error=login_failed")
        );
        assert!(
            set_cookies(&foreign)
                .iter()
                .all(|c| !c.contains("litellm_session")),
            "no session without the binding"
        );

        let denied = Req::get("/auth/v1/oidc/callback?error=access_denied&state=x")
            .send(&app)
            .await;
        assert_eq!(
            header(&denied, "location").as_deref(),
            Some("/ui/login?error=login_failed")
        );
        let unknown = Req::get("/auth/v1/oidc/not-an-id/login").send(&app).await;
        assert_eq!(
            header(&unknown, "location").as_deref(),
            Some("/ui/login?error=login_failed")
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn providers_lists_the_licensed_platform_providers_only() {
    bounded(async {
        let base = Base::new("http_providers").await;
        let idp = oidc_idp().await;
        let oidc = IdentityProviderId::new(Ulid::new());
        let saml = IdentityProviderId::new(Ulid::new());
        let org_owned = IdentityProviderId::new(Ulid::new());
        base.provider(oidc, None, ProviderKind::Oidc, oidc_config(&idp))
            .await;
        base.provider(saml, None, ProviderKind::Saml, saml_config())
            .await;
        base.provider(
            org_owned,
            Some(base.org),
            ProviderKind::Oidc,
            json!({
                "template": "generic", "issuer": "https://idp.example.test", "client_id": "cid",
                "scopes": ["openid", "email"], "email_trust": "verified_claim",
            }),
        )
        .await;
        let app = app(&base, edge(&[], true, None));
        let ids = |body: &Value| -> Vec<String> {
            body["providers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| p["id"].as_str().unwrap().to_owned())
                .collect()
        };

        let unlicensed = body_json(Req::get("/auth/v1/providers").send(&app).await).await;
        assert_eq!(ids(&unlicensed), vec![oidc.to_string()]);
        assert_eq!(unlicensed["providers"][0]["kind"], "oidc");
        assert!(unlicensed["providers"][0]["name"].is_string());

        base.grant(&["saml_sso"]).await;
        let licensed = body_json(Req::get("/auth/v1/providers").send(&app).await).await;
        let mut expected = vec![oidc.to_string(), saml.to_string()];
        expected.sort();
        assert_eq!(ids(&licensed), expected);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn saml_acs_body_limit() {
    bounded(async {
        let base = Base::new("http_saml_body").await;
        let provider = IdentityProviderId::new(Ulid::new());
        base.provider(provider, None, ProviderKind::Saml, saml_config())
            .await;
        let app = app(&base, edge(&[], true, None));
        let acs = format!("/auth/v1/saml/{provider}/acs");
        let form = |n: usize| format!("SAMLResponse={}", "A".repeat(n)).into_bytes();
        let type_ = "application/x-www-form-urlencoded";

        let over = Req::post(&acs)
            .raw(type_, form(SAML_CASE_ACS_BODY))
            .send(&app)
            .await;
        assert_eq!(over.status(), StatusCode::PAYLOAD_TOO_LARGE);

        let within = Req::post(&acs)
            .raw(type_, form(300 * 1024))
            .send(&app)
            .await;
        assert_eq!(
            within.status(),
            StatusCode::SEE_OTHER,
            "a body inside the limit is read and refused as a login"
        );

        let wrong_type = Req::post(&acs)
            .raw("application/json", form(10))
            .send(&app)
            .await;
        assert_eq!(wrong_type.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn saml_routes_need_the_license_and_use_the_per_provider_acs() {
    bounded(async {
        let base = Base::new("http_saml_license").await;
        let provider = IdentityProviderId::new(Ulid::new());
        base.provider(provider, None, ProviderKind::Saml, saml_config())
            .await;
        let app = app(&base, edge(&[], true, None));
        let acs = format!("/auth/v1/saml/{provider}/acs");

        let start = Req::get(&format!("/auth/v1/saml/{provider}/login"))
            .send(&app)
            .await;
        assert_eq!(
            header(&start, "location").as_deref(),
            Some("/ui/login?error=license_required")
        );
        let posted = Req::post(&acs)
            .raw(
                "application/x-www-form-urlencoded",
                b"SAMLResponse=AAAA".to_vec(),
            )
            .send(&app)
            .await;
        assert_eq!(posted.status(), StatusCode::SEE_OTHER);
        assert_eq!(
            header(&posted, "location").as_deref(),
            Some("/ui/login?error=license_required")
        );
        let metadata = Req::get(&format!("/auth/v1/saml/{provider}/metadata"))
            .send(&app)
            .await;
        assert_eq!(metadata.status(), StatusCode::FORBIDDEN);

        base.grant(&["saml_sso"]).await;
        let metadata = Req::get(&format!("/auth/v1/saml/{provider}/metadata"))
            .send(&app)
            .await;
        assert_eq!(metadata.status(), StatusCode::OK);
        assert_eq!(
            header(&metadata, "content-type").as_deref(),
            Some("application/samlmetadata+xml")
        );
        let xml = String::from_utf8(body_bytes(metadata).await).unwrap();
        assert!(xml.contains(&format!("{BASE_URL}auth/v1/saml/{provider}/acs")));
        let missing = Req::get(&format!("/auth/v1/saml/{}/metadata", Ulid::new()))
            .send(&app)
            .await;
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);

        let started = Req::get(&format!(
            "/auth/v1/saml/{provider}/login?{}",
            query(&[("return_to", "/ui/keys")])
        ))
        .send(&app)
        .await;
        assert_eq!(started.status(), StatusCode::FOUND);
        let redirect = Url::parse(&header(&started, "location").unwrap()).unwrap();
        let relay = redirect
            .query_pairs()
            .find(|(k, _)| k == "RelayState")
            .unwrap()
            .1
            .into_owned();
        let binding = cookie_named(&started, "litellm_saml_binding");
        assert!(binding.has("HttpOnly") && binding.has("Secure"));
        assert_eq!(
            binding.attribute("SameSite").as_deref(),
            Some("None"),
            "the response arrives by a cross-site POST"
        );
        assert_eq!(binding.attribute("Path").as_deref(), Some("/auth/v1/saml"));
        assert_eq!(binding.attribute("Max-Age").as_deref(), Some("600"));

        let aimed = format!("{BASE_URL}auth/v1/saml/{provider}/acs");
        let spec = Spec {
            in_response_to: Some(relay.clone()),
            destination: Some(aimed.clone()),
            recipient: Some(aimed),
            ..Spec::at(jiff::Timestamp::now())
        };
        let body = query(&[
            ("SAMLResponse", &spec.b64(rsa_key())),
            ("RelayState", &relay),
        ]);
        let without_binding = Req::post(&acs)
            .raw(
                "application/x-www-form-urlencoded",
                body.clone().into_bytes(),
            )
            .send(&app)
            .await;
        assert_eq!(
            header(&without_binding, "location").as_deref(),
            Some("/ui/login?error=login_failed"),
            "the browser that did not start the login cannot finish it"
        );

        let started = Req::get(&format!(
            "/auth/v1/saml/{provider}/login?{}",
            query(&[("return_to", "/ui/keys")])
        ))
        .send(&app)
        .await;
        let redirect = Url::parse(&header(&started, "location").unwrap()).unwrap();
        let relay = redirect
            .query_pairs()
            .find(|(k, _)| k == "RelayState")
            .unwrap()
            .1
            .into_owned();
        let binding = cookie_named(&started, "litellm_saml_binding");
        let aimed = format!("{BASE_URL}auth/v1/saml/{provider}/acs");
        let spec = Spec {
            assertion_id: "_assert-http".to_owned(),
            in_response_to: Some(relay.clone()),
            destination: Some(aimed.clone()),
            recipient: Some(aimed),
            ..Spec::at(jiff::Timestamp::now())
        };
        let body = query(&[
            ("SAMLResponse", &spec.b64(rsa_key())),
            ("RelayState", &relay),
        ]);
        let done = Req::post(&acs)
            .raw("application/x-www-form-urlencoded", body.into_bytes())
            .cookie(&cookie_header(&binding))
            .send(&app)
            .await;
        assert_eq!(done.status(), StatusCode::SEE_OTHER);
        assert_eq!(header(&done, "location").as_deref(), Some("/ui/keys"));
        assert_eq!(
            cookie_named(&done, "__Host-litellm_session").value.len(),
            43
        );
        assert_eq!(
            cookie_named(&done, "litellm_saml_binding")
                .attribute("Max-Age")
                .as_deref(),
            Some("0")
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn logout_clears_cookies_and_session() {
    bounded(async {
        let base = Base::new("http_logout").await;
        base.user_with_password("alice@example.test", PASSWORD)
            .await;
        let app = app(&base, edge(&[], true, None));
        let login = Req::post("/auth/v1/local/login")
            .json(&login_body("alice@example.test", PASSWORD))
            .send(&app)
            .await;
        let session = cookie_named(&login, "__Host-litellm_session");
        let csrf = cookie_named(&login, "litellm_csrf");
        let cookies = format!("{}; {}", cookie_header(&session), cookie_header(&csrf));
        let logout = |cookies: &str, token: Option<&str>| {
            let req = Req::post("/auth/v1/logout").cookie(cookies);
            match token {
                Some(token) => req.header("x-csrf-token", token),
                None => req,
            }
        };

        let missing = logout(&cookies, None).send(&app).await;
        assert_eq!(missing.status(), StatusCode::FORBIDDEN);
        assert_eq!(body_json(missing).await, json!({"code": "csrf_failed"}));
        let wrong = logout(&cookies, Some("not-the-token")).send(&app).await;
        assert_eq!(wrong.status(), StatusCode::FORBIDDEN);
        let cookie_only = logout(&cookie_header(&session), Some(&csrf.value))
            .send(&app)
            .await;
        assert_eq!(
            cookie_only.status(),
            StatusCode::FORBIDDEN,
            "the double submit needs the cookie as well as the header"
        );

        let done = logout(&cookies, Some(&csrf.value)).send(&app).await;
        assert_eq!(done.status(), StatusCode::OK);
        for name in ["__Host-litellm_session", "litellm_csrf"] {
            let cleared = cookie_named(&done, name);
            assert_eq!(cleared.value, "");
            assert_eq!(cleared.attribute("Max-Age").as_deref(), Some("0"));
            assert_eq!(cleared.attribute("Path").as_deref(), Some("/"));
        }
        assert_eq!(body_json(done).await, json!({}));

        let again = logout(&cookies, Some(&csrf.value)).send(&app).await;
        assert_eq!(
            again.status(),
            StatusCode::UNAUTHORIZED,
            "the session is gone"
        );
        assert_eq!(
            cookie_named(&again, "__Host-litellm_session")
                .attribute("Max-Age")
                .as_deref(),
            Some("0")
        );
        let no_cookie = Req::post("/auth/v1/logout").send(&app).await;
        assert_eq!(no_cookie.status(), StatusCode::UNAUTHORIZED);
    })
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn oidc_and_saml_full_browser_flows() {
    use litellm_test_suite::browser::{Browser, saml_post_form};
    use litellm_test_suite::keycloak::{KeycloakAdmin, OidcClientSpec, SamlClientSpec, UserSpec};

    let Some(admin) =
        KeycloakAdmin::connect("http_identity::auth_v1::oidc_and_saml_full_browser_flows").unwrap()
    else {
        return;
    };
    let base = Base::new("http_kc_flows").await;
    let user = |name: &str| UserSpec {
        username: name.to_owned(),
        email: format!("{name}@example.test"),
        email_verified: true,
        password: SecretValue::new("bob-pw-1"),
        groups: Vec::new(),
        attributes: Default::default(),
    };

    let realm = admin.create_realm().await.unwrap();
    let client = realm
        .oidc_client(OidcClientSpec {
            client_id: "lgw".to_owned(),
            redirect_uri: Url::parse(&format!("{BASE_URL}auth/v1/oidc/callback")).unwrap(),
            confidential: true,
            require_pkce: false,
        })
        .await
        .unwrap();
    realm.user(user("bob")).await.unwrap();
    let oidc = IdentityProviderId::new(Ulid::new());
    base.provider(
        oidc,
        None,
        ProviderKind::Oidc,
        json!({
            "template": "generic", "issuer": realm.issuer.as_str(), "client_id": "lgw",
            "scopes": ["openid", "email"], "email_trust": "verified_claim",
        }),
    )
    .await;
    let app = router(AuthV1State {
        sso: base.sso_with(client.secret.clone()),
        local: base.local_login(),
        sessions: std::sync::Arc::clone(&base.sessions),
        edge: edge(&[], true, None),
    });
    let loopback = vec!["127.0.0.0/8".parse().unwrap()];

    let login = Req::get(&format!(
        "/auth/v1/oidc/{oidc}/login?{}",
        query(&[("return_to", "/ui/keys")])
    ))
    .send(&app)
    .await;
    let authorize = Url::parse(&header(&login, "location").unwrap()).unwrap();
    let binding = cookie_named(&login, "litellm_oidc_binding");
    let mut browser = Browser::new(loopback.clone()).unwrap();
    let first = browser.get(&authorize).await.unwrap();
    let page = browser.follow(first, |_| false).await.unwrap();
    let done = browser
        .keycloak_login(&page, "bob", &SecretValue::new("bob-pw-1"))
        .await
        .unwrap();
    let back = done.location.unwrap();
    let callback = format!(
        "/auth/v1/oidc/callback?{}",
        query(&[
            ("state", &FakeIdp::state_of(&back).unwrap()),
            ("code", &FakeIdp::code_of(&back).unwrap()),
        ])
    );
    let finished = Req::get(&callback)
        .cookie(&cookie_header(&binding))
        .send(&app)
        .await;
    assert_eq!(header(&finished, "location").as_deref(), Some("/ui/keys"));
    assert_eq!(
        cookie_named(&finished, "__Host-litellm_session")
            .value
            .len(),
        43
    );
    realm.delete().await.unwrap();

    base.grant(&["saml_sso"]).await;
    let saml_realm = admin.create_realm().await.unwrap();
    let saml = IdentityProviderId::new(Ulid::new());
    let saml_client = saml_realm
        .saml_client(SamlClientSpec {
            entity_id: SP_ENTITY.to_owned(),
            acs_url: Url::parse(&format!("{BASE_URL}auth/v1/saml/{saml}/acs")).unwrap(),
            sign_document: true,
            sign_assertions: true,
            signature_algorithm: "RSA_SHA256",
            encrypt_assertions: false,
        })
        .await
        .unwrap();
    saml_realm.user(user("carol")).await.unwrap();
    base.provider(
        saml,
        None,
        ProviderKind::Saml,
        json!({
            "idp_metadata_xml": saml_client.idp_metadata_xml,
            "idp_entity_id": saml_realm.issuer.as_str(),
            "sp_entity_id": SP_ENTITY,
            "max_issue_delay_s": 300,
        }),
    )
    .await;
    let start = Req::get(&format!(
        "/auth/v1/saml/{saml}/login?{}",
        query(&[("return_to", "/ui/keys")])
    ))
    .send(&app)
    .await;
    let redirect = Url::parse(&header(&start, "location").unwrap()).unwrap();
    let binding = cookie_named(&start, "litellm_saml_binding");
    let mut browser = Browser::new(loopback).unwrap();
    let first = browser.get(&redirect).await.unwrap();
    let page = browser.follow(first, |_| false).await.unwrap();
    let done = browser
        .keycloak_login(&page, "carol", &SecretValue::new("bob-pw-1"))
        .await
        .unwrap();
    let post = saml_post_form(&done).unwrap();
    let mut fields = vec![("SAMLResponse", post.saml_response.as_str())];
    if let Some(relay) = post.relay_state.as_deref() {
        fields.push(("RelayState", relay));
    }
    let finished = Req::post(&format!("/auth/v1/saml/{saml}/acs"))
        .raw(
            "application/x-www-form-urlencoded",
            query(&fields).into_bytes(),
        )
        .cookie(&cookie_header(&binding))
        .send(&app)
        .await;
    assert_eq!(finished.status(), StatusCode::SEE_OTHER);
    assert_eq!(header(&finished, "location").as_deref(), Some("/ui/keys"));
    assert_eq!(
        cookie_named(&finished, "__Host-litellm_session")
            .value
            .len(),
        43
    );
    saml_realm.delete().await.unwrap();
}
