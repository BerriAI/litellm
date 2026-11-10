//! `/admin/v1/invitations` (plan Task 29; design §8.23.23, A.2-g25; E-T27-2, E-T27-3): the legacy
//! `/invitation/{new,info,update,delete}` capabilities through the invitation resource.

use http::{Method, StatusCode};
use jiff::{SignedDuration, Timestamp};
use litellm_api_http::admin::InvitationCreation;
use serde_json::{Value, json};

use super::admin_identity::{AdminRig, code};
use super::{PASSWORD, body_bytes, body_json};
use crate::support::bounded;

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn legacy_invitation_routes_parity() {
    bounded(async {
        let rig = AdminRig::new("admin_invitations").await;
        rig.bootstrap().await;
        let org = rig.base.org;
        let team = rig.base.team;

        // /invitation/new
        let created = rig
            .key(Method::POST, "/admin/v1/invitations")
            .json(&json!({
                "org_id": org.to_string(), "team_id": team.to_string(),
                "email": "New.Person@Example.test", "role": "member",
            }))
            .send(&rig.app)
            .await;
        assert_eq!(created.status(), StatusCode::CREATED);
        let created_text = String::from_utf8(body_bytes(created).await).unwrap();
        let created: Value = serde_json::from_str(&created_text).unwrap();
        assert_eq!(created["email"], json!("new.person@example.test"));
        assert_eq!(created["role"], json!("member"));
        let link = rig.delivery.link_to("new.person@example.test");
        assert!(
            !created_text.contains(link.expose()),
            "the claim link goes to the invited address only"
        );
        assert!(created.get("token").is_none() && created.get("url").is_none());
        let id = created["id"].as_str().unwrap().to_owned();

        // /invitation/info
        let listed = body_json(
            rig.key(Method::GET, &format!("/admin/v1/invitations?org_id={org}"))
                .send(&rig.app)
                .await,
        )
        .await;
        let items = listed["items"].as_array().unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["id"], json!(id));
        assert_eq!(items[0]["revoked_at"], Value::Null);
        assert_eq!(items[0]["accepted_at"], Value::Null);
        let without_org = rig
            .key(Method::GET, "/admin/v1/invitations")
            .send(&rig.app)
            .await;
        assert_eq!(without_org.status(), StatusCode::BAD_REQUEST);

        // /invitation/update
        let later = (Timestamp::now() + SignedDuration::from_hours(72)).to_string();
        let updated = rig
            .key(Method::PATCH, &format!("/admin/v1/invitations/{id}"))
            .json(&json!({"expires_at": later, "role": "viewer"}))
            .send(&rig.app)
            .await;
        assert_eq!(updated.status(), StatusCode::NO_CONTENT);
        let listed = body_json(
            rig.key(Method::GET, &format!("/admin/v1/invitations?org_id={org}"))
                .send(&rig.app)
                .await,
        )
        .await;
        assert_eq!(listed["items"][0]["role"], json!("viewer"));
        let past = rig
            .key(Method::PATCH, &format!("/admin/v1/invitations/{id}"))
            .json(&json!({"expires_at": "2020-01-01T00:00:00Z", "role": "viewer"}))
            .send(&rig.app)
            .await;
        assert_eq!(past.status(), StatusCode::BAD_REQUEST);
        let platform_role = rig
            .key(Method::PATCH, &format!("/admin/v1/invitations/{id}"))
            .json(&json!({"expires_at": later, "role": "platform_admin"}))
            .send(&rig.app)
            .await;
        assert_eq!(platform_role.status(), StatusCode::BAD_REQUEST);

        // a member of the organization may not invite
        rig.base
            .user_with_password("member@example.test", PASSWORD)
            .await;
        let member = rig.login("member@example.test", PASSWORD).await;
        let refused = member
            .write(Method::POST, "/admin/v1/invitations")
            .json(&json!({
                "org_id": org.to_string(), "email": "other@example.test", "role": "member",
            }))
            .send(&rig.app)
            .await;
        assert_eq!(refused.status(), StatusCode::FORBIDDEN);
        assert_eq!(code(&body_json(refused).await), "forbidden");

        // /invitation/delete
        let revoked = rig
            .key(Method::DELETE, &format!("/admin/v1/invitations/{id}"))
            .send(&rig.app)
            .await;
        assert_eq!(revoked.status(), StatusCode::NO_CONTENT);
        let listed = body_json(
            rig.key(Method::GET, &format!("/admin/v1/invitations?org_id={org}"))
                .send(&rig.app)
                .await,
        )
        .await;
        assert!(listed["items"][0]["revoked_at"].is_string());
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn withheld_creation_mounts_no_invite_route_and_sends_nothing() {
    bounded(async {
        let rig =
            AdminRig::with_invitations("admin_invitations_withheld", InvitationCreation::Withheld)
                .await;
        rig.bootstrap().await;
        let org = rig.base.org;

        let attempted = rig
            .key(Method::POST, "/admin/v1/invitations")
            .json(&json!({
                "org_id": org.to_string(), "email": "nobody@example.test", "role": "member",
            }))
            .send(&rig.app)
            .await;
        assert_eq!(
            attempted.status(),
            StatusCode::METHOD_NOT_ALLOWED,
            "no handler answers a create while no mail channel can deliver the link"
        );
        assert!(rig.delivery.is_empty(), "nothing reached the delivery port");

        let listed = body_json(
            rig.key(Method::GET, &format!("/admin/v1/invitations?org_id={org}"))
                .send(&rig.app)
                .await,
        )
        .await;
        assert!(
            listed["items"].as_array().unwrap().is_empty(),
            "the refused create left no invitation row"
        );
    })
    .await;
}
