//! The per-principal throttle on the management API and the lockout confirmation of the platform
//! allowlist (plan P10 Task 6), over the in-process router and real Redis.

use http::{Method, StatusCode};
use litellm_app::admin::throttle::AdminThrottleConfig;
use litellm_domain::authz::Role;
use serde_json::{Value, json};

use super::admin_identity::{AdminRig, Browser, code};
use super::body_json;

fn limits(read: u64, write: u64, expensive: u64) -> AdminThrottleConfig {
    AdminThrottleConfig {
        read_per_min: read,
        write_per_min: write,
        expensive_per_min: expensive,
        invitation_per_min: 100,
    }
}

async fn admin(rig: &AdminRig, email: &str) -> Browser {
    rig.browser_with(email, Some(Role::PlatformAdmin), false)
        .await
}

/// A write that is refused by the use case (the team does not exist) but counted by the throttle.
async fn counted_write(rig: &AdminRig, who: &Browser) -> StatusCode {
    who.write(
        Method::POST,
        "/admin/v1/teams/01JZZZZZZZZZZZZZZZZZZZZZZZ/join",
    )
    .json(&json!({}))
    .send(&rig.app)
    .await
    .status()
}

#[tokio::test]
async fn writes_over_the_window_are_429_with_retry_after() {
    let rig = AdminRig::with_throttle("admin_throttle_write", limits(1000, 2, 1000)).await;
    let who = admin(&rig, "a@example.test").await;
    for _ in 0..2 {
        assert_ne!(
            counted_write(&rig, &who).await,
            StatusCode::TOO_MANY_REQUESTS
        );
    }
    let resp = who
        .write(
            Method::POST,
            "/admin/v1/teams/01JZZZZZZZZZZZZZZZZZZZZZZZ/join",
        )
        .json(&json!({}))
        .send(&rig.app)
        .await;
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    let retry: u64 = resp
        .headers()
        .get("retry-after")
        .expect("Retry-After")
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    // The wait is the earliest admission of the sliding window (domain `ratelimit::check`): the
    // rest of the current minute plus the time the previous minute's two hits need to weigh at most
    // one, so it depends on where in the minute the hits fall and stays under two windows.
    assert!((1..120).contains(&retry), "{retry}");
    assert_eq!(code(&body_json(resp).await), "rate_limited");
}

#[tokio::test]
async fn reads_and_writes_have_separate_counters() {
    let rig = AdminRig::with_throttle("admin_throttle_classes", limits(3, 1, 1000)).await;
    let who = admin(&rig, "a@example.test").await;
    assert_ne!(
        counted_write(&rig, &who).await,
        StatusCode::TOO_MANY_REQUESTS
    );
    assert_eq!(
        counted_write(&rig, &who).await,
        StatusCode::TOO_MANY_REQUESTS
    );
    // The exhausted write counter does not touch reads.
    for _ in 0..3 {
        let resp = who.get("/admin/v1/me").send(&rig.app).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }
    let resp = who.get("/admin/v1/me").send(&rig.app).await;
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
}

#[tokio::test]
async fn expensive_routes_use_the_stricter_counter() {
    let rig = AdminRig::with_throttle("admin_throttle_expensive", limits(1000, 1000, 1)).await;
    let who = admin(&rig, "a@example.test").await;
    let bulk = |who: &Browser| {
        who.write(Method::POST, "/admin/v1/keys/bulk-update")
            .json(&json!({"items": []}))
            .send(&rig.app)
    };
    assert_ne!(bulk(&who).await.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        bulk(&who).await.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "the second bulk call in the minute"
    );
    // An ordinary write is counted in its own class and still passes.
    assert_ne!(
        counted_write(&rig, &who).await,
        StatusCode::TOO_MANY_REQUESTS
    );
}

#[tokio::test]
async fn invitation_resend_uses_the_stricter_counter() {
    let rig = AdminRig::with_throttle("admin_throttle_resend", limits(1000, 1000, 1)).await;
    let who = admin(&rig, "a@example.test").await;
    let resend = |who: &Browser| {
        who.write(
            Method::POST,
            "/admin/v1/invitations/01JZZZZZZZZZZZZZZZZZZZZZZZ/resend",
        )
        .json(&json!({}))
        .send(&rig.app)
    };
    assert_ne!(resend(&who).await.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        resend(&who).await.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "the second resend in the minute"
    );
    // An ordinary write is counted in its own class and still passes.
    assert_ne!(
        counted_write(&rig, &who).await,
        StatusCode::TOO_MANY_REQUESTS
    );
}

#[tokio::test]
async fn counters_are_per_principal() {
    let rig = AdminRig::with_throttle("admin_throttle_principal", limits(1000, 1, 1000)).await;
    let first = admin(&rig, "a@example.test").await;
    let second = admin(&rig, "b@example.test").await;
    assert_ne!(
        counted_write(&rig, &first).await,
        StatusCode::TOO_MANY_REQUESTS
    );
    assert_eq!(
        counted_write(&rig, &first).await,
        StatusCode::TOO_MANY_REQUESTS
    );
    assert_ne!(
        counted_write(&rig, &second).await,
        StatusCode::TOO_MANY_REQUESTS,
        "another principal has its own budget"
    );
}

async fn settings_version(rig: &AdminRig, who: &Browser) -> u64 {
    let body: Value = body_json(
        who.get("/admin/v1/platform-settings/auth")
            .send(&rig.app)
            .await,
    )
    .await;
    body["version"].as_u64().unwrap()
}

#[tokio::test]
async fn allowlist_write_excluding_the_caller_needs_confirmation() {
    let rig = AdminRig::new("admin_lockout_confirm").await;
    let who = admin(&rig, "a@example.test").await;
    let version = settings_version(&rig, &who).await;
    let excluding = json!({"ip_allowlist": ["198.51.100.0/24"]});
    // The test client connects from 203.0.113.9: the new list excludes it.
    let warned = who
        .write(Method::PATCH, "/admin/v1/platform-settings/auth")
        .header("if-match", &version.to_string())
        .json(&excluding)
        .send(&rig.app)
        .await;
    assert_eq!(warned.status(), StatusCode::CONFLICT);
    let body = body_json(warned).await;
    assert_eq!(code(&body), "lockout_warning");
    assert_eq!(body["error"]["details"]["client_ip"], "203.0.113.9");
    assert_eq!(
        body["error"]["details"]["allowlist"],
        json!(["198.51.100.0/24"])
    );
    assert_eq!(
        settings_version(&rig, &who).await,
        version,
        "the refused write changed nothing"
    );
    // Any value other than `true` is no confirmation.
    let unconfirmed = who
        .write(Method::PATCH, "/admin/v1/platform-settings/auth")
        .header("if-match", &version.to_string())
        .header("x-confirm-lockout", "yes")
        .json(&excluding)
        .send(&rig.app)
        .await;
    assert_eq!(unconfirmed.status(), StatusCode::CONFLICT);
    let confirmed = who
        .write(Method::PATCH, "/admin/v1/platform-settings/auth")
        .header("if-match", &version.to_string())
        .header("x-confirm-lockout", "true")
        .json(&excluding)
        .send(&rig.app)
        .await;
    assert_eq!(confirmed.status(), StatusCode::OK);
    // Only the write that went through on the confirmation is audited as a confirmed lockout.
    assert_eq!(
        auth_update_details(&rig).await,
        [json!({"confirmed_lockout": true})]
    );
}

#[tokio::test]
async fn allowlist_write_that_still_contains_the_caller_needs_no_confirmation() {
    let rig = AdminRig::new("admin_lockout_contains").await;
    let who = admin(&rig, "a@example.test").await;
    let version = settings_version(&rig, &who).await;
    let still_in = who
        .write(Method::PATCH, "/admin/v1/platform-settings/auth")
        .header("if-match", &version.to_string())
        .json(&json!({"ip_allowlist": ["203.0.113.0/24"]}))
        .send(&rig.app)
        .await;
    assert_eq!(still_in.status(), StatusCode::OK);
}

#[tokio::test]
async fn a_confirmation_the_write_did_not_need_is_not_recorded_as_a_lockout() {
    let rig = AdminRig::new("admin_lockout_unneeded_confirm").await;
    let who = admin(&rig, "a@example.test").await;
    let version = settings_version(&rig, &who).await;
    let still_in = who
        .write(Method::PATCH, "/admin/v1/platform-settings/auth")
        .header("if-match", &version.to_string())
        .header("x-confirm-lockout", "true")
        .json(&json!({"ip_allowlist": ["203.0.113.0/24"]}))
        .send(&rig.app)
        .await;
    assert_eq!(still_in.status(), StatusCode::OK);
    assert_eq!(auth_update_details(&rig).await, [json!({})]);
}

/// The audit details of every update of the platform authentication settings, oldest first.
async fn auth_update_details(rig: &AdminRig) -> Vec<Value> {
    sqlx::query_scalar!(
        "SELECT details FROM audit_log WHERE action = 'platform_settings.auth_update' ORDER BY at, id"
    )
    .fetch_all(&rig.base.pool)
    .await
    .unwrap()
}
