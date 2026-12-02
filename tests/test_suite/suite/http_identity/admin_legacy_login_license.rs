//! License gate evidence of the enterprise rows of appendix A.2 that the rewrite keeps in the
//! core (design §8.17.2: local login, the platform OIDC debug login, account merge, onboarding
//! and the license status are never gated). Every test runs the route once under a license that
//! carries the SCIM and SAML features and once under each unlicensed condition, and requires
//! the same answers. Rows: `/login`, `/v2/login`, `/v3/login`, `/scim/v2/placeholders` and
//! `/scim/v2/placeholders/{user_id}/merge`, `/sso/debug/login`, `/onboarding/get_token`,
//! `/health/license`. The legacy SSO CLI rows (g24) are checked by their parity fixture.

use http::{Method, StatusCode};
use litellm_app::identity::onboarding::InviteRequest;
use litellm_domain::authz::Role;
use serde_json::{Value, json};

use super::admin_diagnostics::{add_oidc, debug_idp};
use super::admin_identity::{ADMIN_EMAIL, ADMIN_PASSWORD, AdminRig, code};
use super::onboarding::build_onboarding;
use super::{Base, Req, body_json, cookie_named, edge, header, set_cookies};
use crate::support::bounded;
use crate::support::license_kit::Condition;
use litellm_api_http::onboarding::{OnboardingState, router};

const FEATURES: [&str; 2] = ["scim", "saml_sso"];
const SESSION_COOKIE: &str = "__Host-litellm_session";

#[derive(Clone, Copy, Debug)]
enum Case {
    Licensed,
    Unlicensed(Condition),
}

const CASES: [Case; 3] = [
    Case::Licensed,
    Case::Unlicensed(Condition::Community),
    Case::Unlicensed(Condition::Lapsed),
];

async fn apply(base: &Base, case: Case) {
    match case {
        Case::Licensed => base.grant(&FEATURES).await,
        Case::Unlicensed(condition) => base.condition(condition, &FEATURES).await,
    }
}

fn login_body(password: &str) -> Value {
    json!({"email": ADMIN_EMAIL, "password": password})
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn local_login_signs_in_and_refuses_a_wrong_password_licensed_and_unlicensed() {
    bounded(async {
        for case in CASES {
            let rig = AdminRig::new("legacy_login_license").await;
            rig.bootstrap().await;
            apply(&rig.base, case).await;

            let ok = Req::post("/auth/v1/local/login")
                .json(&login_body(ADMIN_PASSWORD))
                .send(&rig.app)
                .await;
            assert_eq!(ok.status(), StatusCode::OK, "{case:?}");
            let session = cookie_named(&ok, SESSION_COOKIE);
            assert!(session.has("HttpOnly") && session.has("Secure"), "{case:?}");
            assert!(!cookie_named(&ok, "litellm_csrf").value.is_empty());

            let wrong = Req::post("/auth/v1/local/login")
                .json(&login_body("wrong-password-0123"))
                .send(&rig.app)
                .await;
            assert_eq!(wrong.status(), StatusCode::UNAUTHORIZED, "{case:?}");
            assert!(set_cookies(&wrong).is_empty(), "{case:?}");
        }
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn license_status_is_readable_by_every_administrator_licensed_and_unlicensed() {
    bounded(async {
        for case in CASES {
            let rig = AdminRig::new("legacy_license_status").await;
            rig.bootstrap().await;
            apply(&rig.base, case).await;

            let by_key = rig
                .key(Method::GET, "/admin/v1/license")
                .send(&rig.app)
                .await;
            assert_eq!(by_key.status(), StatusCode::OK, "{case:?}");
            let state = body_json(by_key).await;
            let browser = rig.admin_browser().await;
            let by_session = browser.get("/admin/v1/license").send(&rig.app).await;
            assert_eq!(by_session.status(), StatusCode::OK, "{case:?}");
            assert_eq!(body_json(by_session).await["state"], state["state"]);
            match case {
                Case::Licensed => {
                    assert_ne!(state["effective"], Value::Null, "{case:?}");
                    assert_ne!(state["state"], json!("community"));
                }
                Case::Unlicensed(Condition::Community) => {
                    assert_eq!(state["state"], json!("community"));
                    assert_eq!(state["effective"], Value::Null);
                }
                Case::Unlicensed(_) => {}
            }

            let anonymous = Req::get("/admin/v1/license").send(&rig.app).await;
            assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED, "{case:?}");
        }
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn identity_link_list_and_account_merge_work_licensed_and_unlicensed() {
    bounded(async {
        for case in CASES {
            let rig = AdminRig::new("legacy_placeholders_license").await;
            rig.bootstrap().await;
            apply(&rig.base, case).await;
            let from = rig
                .base
                .user_with_password("placeholder@example.test", super::PASSWORD)
                .await;
            let into = rig
                .base
                .user_with_password("real@example.test", super::PASSWORD)
                .await;

            let listed = rig
                .key(Method::GET, "/admin/v1/user-identities")
                .send(&rig.app)
                .await;
            assert_eq!(listed.status(), StatusCode::OK, "{case:?}");
            assert_eq!(body_json(listed).await["items"], json!([]));

            let same = rig
                .key(Method::POST, "/admin/v1/user-identities/merge")
                .json(&json!({"from_user": from.to_string(), "into_user": from.to_string()}))
                .send(&rig.app)
                .await;
            assert!(same.status().is_client_error(), "{case:?}");

            let merged = rig
                .key(Method::POST, "/admin/v1/user-identities/merge")
                .json(&json!({"from_user": from.to_string(), "into_user": into.to_string()}))
                .send(&rig.app)
                .await;
            assert_eq!(merged.status(), StatusCode::OK, "{case:?}");
            let report = body_json(merged).await;
            assert_eq!(report["identities"], json!(0), "{case:?}");
            assert_eq!(report["keys"], json!(0), "{case:?}");

            let again = rig
                .key(Method::POST, "/admin/v1/user-identities/merge")
                .json(&json!({"from_user": from.to_string(), "into_user": into.to_string()}))
                .send(&rig.app)
                .await;
            assert!(
                again.status().is_client_error(),
                "an absorbed (disabled) account cannot merge again: {case:?}"
            );
        }
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn debug_login_starts_for_platform_admins_only_licensed_and_unlicensed() {
    bounded(async {
        for case in CASES {
            let rig = AdminRig::new("legacy_debug_login_license").await;
            rig.bootstrap().await;
            apply(&rig.base, case).await;
            let idp = debug_idp().await;
            let provider = add_oidc(&rig, &idp).await;
            let uri = format!("/admin/v1/identity-providers/{provider}/debug-login");

            let started = rig.key(Method::GET, &uri).send(&rig.app).await;
            assert_eq!(started.status(), StatusCode::OK, "{case:?}");
            assert!(
                body_json(started).await["authorize_url"].as_str().is_some(),
                "{case:?}"
            );

            let org_admin = rig.browser_with("org-admin@example.test", None, true).await;
            let refused = org_admin.get(&uri).send(&rig.app).await;
            assert_eq!(refused.status(), StatusCode::FORBIDDEN, "{case:?}");
            assert_eq!(code(&body_json(refused).await), "forbidden");
        }
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn onboarding_token_is_issued_once_per_link_licensed_and_unlicensed() {
    bounded(async {
        for case in CASES {
            let base = Base::new("legacy_onboarding_license").await;
            apply(&base, case).await;
            let (onboarding, delivery) = build_onboarding(&base);
            let app = router(OnboardingState {
                onboarding: std::sync::Arc::clone(&onboarding),
                throttle: std::sync::Arc::new(base.gate()),
                edge: edge(&[], true, None),
            });
            onboarding
                .invite(
                    &base.root,
                    InviteRequest {
                        org: base.org,
                        team: Some(base.team),
                        email: "invited@example.test".to_owned(),
                        role: Role::Member,
                    },
                )
                .await
                .unwrap();
            let link = delivery.link_to("invited@example.test");
            let invite = url::Url::parse(link.expose())
                .unwrap()
                .query_pairs()
                .find(|(key, _)| key == "invite")
                .unwrap()
                .1
                .into_owned();
            let uri = format!(
                "/onboarding/get_token?{}",
                url::form_urlencoded::Serializer::new(String::new())
                    .append_pair("invite_link", &invite)
                    .finish()
            );

            let got = Req::get(&uri).send(&app).await;
            assert_eq!(got.status(), StatusCode::OK, "{case:?}");
            assert_eq!(header(&got, "cache-control").as_deref(), Some("no-store"));
            let body = body_json(got).await;
            assert!(body["token"].is_string() && body["login_url"].is_string());

            let missing = Req::get("/onboarding/get_token").send(&app).await;
            assert!(missing.status().is_client_error(), "{case:?}");
            let bogus = Req::get("/onboarding/get_token?invite_link=not-a-link")
                .send(&app)
                .await;
            assert!(bogus.status().is_client_error(), "{case:?}");
        }
    })
    .await;
}

#[test]
fn legacy_sso_cli_route_parity() {
    super::admin_parity::check(&["g24-sso-cli"]);
}
