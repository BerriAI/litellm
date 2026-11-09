//! `/admin/v1/license*`, `/licenses`, `/license-revocations`, `/deployment-identity` (plan Task
//! 29; design §8.17.15, appendix A.2 `/health/license`; D36, D45) over the real license service.

use http::{Method, StatusCode};
use litellm_domain::identity::provider::ProviderKind;
use litellm_domain::ids::{IdentityProviderId, LicenseId, OrgId};
use serde_json::{Value, json};
use ulid::Ulid;

use super::admin_identity::{ADMIN_EMAIL, ADMIN_PASSWORD, AdminRig, code};
use super::{PASSWORD, Req, body_bytes, body_json};
use crate::support::bounded;
use crate::support::license_kit::Condition;

fn idem() -> String {
    Ulid::new().to_string()
}

/// Local password sign-in, a console session reading `GET /admin/v1/license` and the master key
/// reading it, all under `condition` (plan Task 30, §8.17.14); returns the reported state.
pub(crate) async fn core_http_survives(
    case: &str,
    condition: Condition,
    features: &[&str],
) -> String {
    let rig = AdminRig::new(case).await;
    rig.bootstrap().await;
    rig.base.condition(condition, features).await;
    let browser = rig.login(ADMIN_EMAIL, ADMIN_PASSWORD).await;
    let seen = browser.get("/admin/v1/license").send(&rig.app).await;
    assert_eq!(seen.status(), StatusCode::OK, "{condition:?}");
    let by_key = rig
        .key(Method::GET, "/admin/v1/license")
        .send(&rig.app)
        .await;
    assert_eq!(by_key.status(), StatusCode::OK, "{condition:?}");
    let state = body_json(by_key).await["state"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(body_json(seen).await["state"], json!(state));
    state
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn get_license_reports_state() {
    bounded(async {
        let rig = AdminRig::new("admin_license_state").await;
        rig.bootstrap().await;
        let community = body_json(
            rig.key(Method::GET, "/admin/v1/license")
                .send(&rig.app)
                .await,
        )
        .await;
        assert_eq!(community["state"], json!("community"));
        assert_eq!(community["effective"], Value::Null);

        rig.base.grant(&["scim", "saml_sso"]).await;
        let valid = body_json(
            rig.key(Method::GET, "/admin/v1/license")
                .send(&rig.app)
                .await,
        )
        .await;
        assert_eq!(valid["state"], json!("valid"));
        let features: Vec<&str> = valid["features"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f.as_str().unwrap())
            .collect();
        assert!(features.contains(&"scim") && features.contains(&"saml_sso"));
        assert!(valid["usage"].is_object());
        assert!(valid["t_eval"].is_string());
        assert!(valid["expires_at"].is_string());
        assert_eq!(valid["effective"]["status"], json!("effective"));
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn import_requires_idempotency_key_and_platform_admin() {
    bounded(async {
        let rig = AdminRig::new("admin_license_import").await;
        rig.bootstrap().await;
        let envelope = String::from_utf8(rig.base.license_envelope(&["org_idp"]).await).unwrap();
        let body = json!({"envelopes": [envelope]});

        let no_key = rig
            .key(Method::POST, "/admin/v1/licenses")
            .json(&body)
            .send(&rig.app)
            .await;
        assert_eq!(no_key.status(), StatusCode::BAD_REQUEST);
        assert_eq!(code(&body_json(no_key).await), "idempotency_key_required");

        rig.base
            .user_with_password("member@example.test", PASSWORD)
            .await;
        let member = rig.login("member@example.test", PASSWORD).await;
        let refused = member
            .write(Method::POST, "/admin/v1/licenses")
            .header("idempotency-key", &idem())
            .json(&body)
            .send(&rig.app)
            .await;
        assert_eq!(refused.status(), StatusCode::FORBIDDEN);
        assert_eq!(code(&body_json(refused).await), "forbidden");

        let key = idem();
        let imported = rig
            .key(Method::POST, "/admin/v1/licenses")
            .header("idempotency-key", &key)
            .json(&body)
            .send(&rig.app)
            .await;
        assert_eq!(imported.status(), StatusCode::CREATED);
        let imported = body_json(imported).await;
        assert_eq!(imported["licenses"][0]["status"], json!("inserted"));
        let id = imported["licenses"][0]["id"].as_str().unwrap().to_owned();

        let replay = rig
            .key(Method::POST, "/admin/v1/licenses")
            .header("idempotency-key", &key)
            .json(&body)
            .send(&rig.app)
            .await;
        assert_eq!(replay.status(), StatusCode::CREATED);
        assert_eq!(body_json(replay).await["licenses"][0]["id"], json!(id));

        let other = rig.base.license_envelope(&["scim"]).await;
        let mismatch = rig
            .key(Method::POST, "/admin/v1/licenses")
            .header("idempotency-key", &key)
            .json(&json!({"envelopes": [String::from_utf8(other).unwrap()]}))
            .send(&rig.app)
            .await;
        assert_eq!(mismatch.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(code(&body_json(mismatch).await), "idempotency_mismatch");

        let forged = rig
            .key(Method::POST, "/admin/v1/licenses")
            .header("idempotency-key", &idem())
            .json(&json!({"envelopes": ["{\"not\": \"a license\"}"]}))
            .send(&rig.app)
            .await;
        assert_eq!(forged.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(code(&body_json(forged).await), "license_rejected");

        rig.base.evaluate().await;
        let listed = body_json(
            rig.key(Method::GET, "/admin/v1/licenses")
                .send(&rig.app)
                .await,
        )
        .await;
        assert_eq!(listed["items"].as_array().unwrap().len(), 1);
        assert!(!listed.to_string().contains("envelope"));
        let one = body_json(
            rig.key(Method::GET, &format!("/admin/v1/licenses/{id}"))
                .send(&rig.app)
                .await,
        )
        .await;
        assert_eq!(one["id"], json!(id));

        let removed = rig
            .key(Method::DELETE, &format!("/admin/v1/licenses/{id}"))
            .send(&rig.app)
            .await;
        assert_eq!(removed.status(), StatusCode::NO_CONTENT);
        let missing = rig
            .key(Method::DELETE, &format!("/admin/v1/licenses/{id}"))
            .send(&rig.app)
            .await;
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);

        let identity = body_json(
            rig.key(Method::GET, "/admin/v1/deployment-identity")
                .send(&rig.app)
                .await,
        )
        .await;
        assert!(
            identity["install_id"]
                .as_str()
                .is_some_and(|id| id.len() == 36)
        );
        let revocations = body_json(
            rig.key(Method::GET, "/admin/v1/license-revocations")
                .send(&rig.app)
                .await,
        )
        .await;
        assert_eq!(revocations["srl"], Value::Null);
        let refused = member
            .get("/admin/v1/deployment-identity")
            .send(&rig.app)
            .await;
        assert_eq!(refused.status(), StatusCode::FORBIDDEN);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn entitlements_visible_to_any_admin_caller_without_licensee() {
    bounded(async {
        let rig = AdminRig::new("admin_license_entitlements").await;
        rig.bootstrap().await;
        rig.base
            .user_with_password("member@example.test", PASSWORD)
            .await;
        let member = rig.login("member@example.test", PASSWORD).await;

        let before = body_json(
            member
                .get("/admin/v1/license/entitlements")
                .send(&rig.app)
                .await,
        )
        .await;
        assert_eq!(before["saml_sso"], json!(false));

        rig.base.grant(&["saml_sso"]).await;
        let response = member
            .get("/admin/v1/license/entitlements")
            .send(&rig.app)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let text = String::from_utf8(body_bytes(response).await).unwrap();
        assert!(
            !text.contains("Example Licensee"),
            "no licensee name: {text}"
        );
        let after: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(after["saml_sso"], json!(true));
        assert!(after.as_object().unwrap().values().all(Value::is_boolean));
        assert!(after.get("limits").is_none() && after.get("licensee").is_none());

        let denied = member.get("/admin/v1/license").send(&rig.app).await;
        assert_eq!(
            denied.status(),
            StatusCode::FORBIDDEN,
            "the full state is for platform roles"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn gated_configs_lists_p6_sources() {
    bounded(async {
        let rig = AdminRig::new("admin_license_gated").await;
        rig.bootstrap().await;
        rig.base.grant(&["saml_sso", "scoped_ip_allowlist"]).await;
        let saml = IdentityProviderId::new(Ulid::new());
        rig.base
            .provider(
                saml,
                None,
                ProviderKind::Saml,
                json!({
                    "idp_metadata_xml": "<EntityDescriptor/>",
                    "idp_entity_id": "https://idp.example.test",
                    "sp_entity_id": "https://sp.example.test",
                }),
            )
            .await;
        let org: OrgId = rig.base.org;
        sqlx::query!(
            "UPDATE organizations SET allowed_cidrs = ARRAY['10.1.0.0/16']::cidr[] WHERE id = $1",
            litellm_infra_postgres::ids::to_uuid(org.ulid())
        )
        .execute(&rig.base.pool)
        .await
        .unwrap();

        let licensed = body_json(
            rig.key(Method::GET, "/admin/v1/license/gated-configs")
                .send(&rig.app)
                .await,
        )
        .await;
        assert!(licensed["items"].as_array().unwrap().is_empty());

        let listed = body_json(
            rig.key(Method::GET, "/admin/v1/licenses")
                .send(&rig.app)
                .await,
        )
        .await;
        let license = listed["items"][0]["id"].as_str().unwrap().to_owned();
        let removed = rig
            .key(Method::DELETE, &format!("/admin/v1/licenses/{license}"))
            .send(&rig.app)
            .await;
        assert_eq!(removed.status(), StatusCode::NO_CONTENT);
        rig.base.evaluate().await;

        let gated = body_json(
            rig.key(Method::GET, "/admin/v1/license/gated-configs")
                .send(&rig.app)
                .await,
        )
        .await;
        let entries: Vec<(&str, &str, &str)> = gated["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| {
                (
                    e["feature_id"].as_str().unwrap(),
                    e["object_kind"].as_str().unwrap(),
                    e["object_id"].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(entries.len(), 2, "{entries:?}");
        assert!(entries.contains(&("saml_sso", "identity_provider", saml.to_string().as_str())));
        assert!(entries.contains(&(
            "scoped_ip_allowlist",
            "organization",
            org.to_string().as_str()
        )));

        rig.base
            .user_with_password("member@example.test", PASSWORD)
            .await;
        let member = rig.login("member@example.test", PASSWORD).await;
        let denied = member
            .get("/admin/v1/license/gated-configs")
            .send(&rig.app)
            .await;
        assert_eq!(denied.status(), StatusCode::FORBIDDEN);
        let anonymous = Req::get("/admin/v1/license/gated-configs")
            .send(&rig.app)
            .await;
        assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn revocation_list_is_imported_by_platform_admins_and_read_back() {
    bounded(async {
        let rig = AdminRig::new("admin_license_revocations").await;
        rig.bootstrap().await;
        let revoked = LicenseId::new(Ulid::new());
        let envelope = String::from_utf8(rig.base.srl_envelope(3, revoked)).unwrap();
        let body = json!({"envelope": envelope});

        let none = body_json(
            rig.key(Method::GET, "/admin/v1/license-revocations")
                .send(&rig.app)
                .await,
        )
        .await;
        assert_eq!(none["srl"], Value::Null);

        rig.base
            .user_with_password("member@example.test", PASSWORD)
            .await;
        let member = rig.login("member@example.test", PASSWORD).await;
        let refused = member
            .write(Method::POST, "/admin/v1/license-revocations")
            .json(&body)
            .send(&rig.app)
            .await;
        assert_eq!(refused.status(), StatusCode::FORBIDDEN);

        let imported = rig
            .key(Method::POST, "/admin/v1/license-revocations")
            .json(&body)
            .send(&rig.app)
            .await;
        assert_eq!(imported.status(), StatusCode::CREATED);
        assert_eq!(body_json(imported).await["sequence"], json!(3));

        let listed = body_json(
            rig.key(Method::GET, "/admin/v1/license-revocations")
                .send(&rig.app)
                .await,
        )
        .await;
        assert_eq!(listed["srl"]["sequence"], json!(3));
        assert_eq!(
            listed["srl"]["revoked"][0]["license_id"],
            json!(revoked.to_string())
        );
    })
    .await;
}
