//! The `/admin/v1` alerting management routes (plan Task 69, design §8.22.6) over the real use
//! cases and PostgreSQL store. Callers are authenticated by a token table that only maps a
//! bearer token to an actor; what each actor may see and change is decided by the code under test.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::ConnectInfo;
use axum::http::{Request, StatusCode, header};
use futures_util::future::BoxFuture;
use jiff::{SignedDuration, Timestamp};
use litellm_api_http::alerting::{AlertingApi, router};
use litellm_app::UlidGen;
use litellm_app::alerting::{AlertAdmin, AlertAdminParts, ChannelTester};
use litellm_app::auth::{ApiCredentials, AuthError, Credentials, Principal, RequestContext};
use litellm_app::identity::api_auth::{ApiAuthentication, McpAuthenticated};
use litellm_app::integrations::Actor;
use litellm_app::license::{RuntimeDecision, RuntimeGate};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{ChannelId, OrgId, UserId};
use litellm_domain::integrations::DeliveryError;
use litellm_domain::license::feature::FeatureId;
use litellm_infra_guardrails_local::cel::CelAlertFilter;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::alerting::{ChannelRow, RenderedAlert};
use litellm_test_suite::tenant::TenantFixture;
use serde_json::{Value, json};
use tower::ServiceExt;
use ulid::Ulid;

use crate::app::alerting::router::World;
use crate::support::bounded;

const PLATFORM: &str = "tok-platform";
const ORG_A: &str = "tok-org-a";
const ORG_B: &str = "tok-org-b";

struct TokenAuth(BTreeMap<String, Actor>);

impl ApiAuthentication for TokenAuth {
    async fn authenticate_inference(
        &self,
        _creds: Option<&Credentials>,
        _ctx: &RequestContext,
    ) -> Result<Arc<Principal>, AuthError> {
        Err(AuthError::Unauthenticated)
    }

    async fn authenticate_admin(
        &self,
        creds: Option<&Credentials>,
        _ctx: &RequestContext,
    ) -> Result<Actor, AuthError> {
        creds
            .and_then(|creds| self.0.get(creds.token().expose()))
            .cloned()
            .ok_or(AuthError::Unauthenticated)
    }

    async fn authenticate_mcp(
        &self,
        _: &ApiCredentials,
        _: &RequestContext,
    ) -> Result<McpAuthenticated, AuthError> {
        Err(AuthError::Unauthenticated)
    }
}

fn actor(role: Role, scope: RoleScope) -> Actor {
    let user = UserId::new(Ulid::new());
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![RoleGrant { role, scope }],
        },
        audit_id: user.to_string(),
    }
}

struct Licence(Mutex<RuntimeDecision>);

impl RuntimeGate for Licence {
    fn runtime(&self, _: FeatureId, _: &str) -> RuntimeDecision {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

struct Delivery {
    fail: AtomicBool,
    sent: Mutex<usize>,
}

impl ChannelTester for Delivery {
    fn send_test<'a>(
        &'a self,
        _row: &'a ChannelRow,
        _msg: &'a RenderedAlert,
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(async move {
            *self.sent.lock().unwrap_or_else(PoisonError::into_inner) += 1;
            if self.fail.load(Ordering::SeqCst) {
                return Err(DeliveryError::Retryable { retry_after: None });
            }
            Ok(())
        })
    }
}

/// The alerting routes over the real use cases and store of `pools`, behind the management
/// authentication of the caller (the admin sample rig). The channel test goes through a stand-in
/// for the vendor delivery that always succeeds; the license decisions are `gate`'s.
pub(crate) fn routes<Au: litellm_api_http::admin::extract::AdminAuthority>(
    pools: &litellm_infra_postgres::pools::PgPools,
    gate: Arc<dyn RuntimeGate>,
    auth: Au,
) -> Router {
    let repo = Arc::new(litellm_infra_postgres::alerting::PgAlerts::new(pools));
    let admin = AlertAdmin::new(AlertAdminParts {
        repo: repo.clone(),
        extra: repo.clone(),
        alerts: repo,
        filter: Arc::new(CelAlertFilter::new()),
        gate,
        tester: Arc::new(Delivery {
            fail: AtomicBool::new(false),
            sent: Mutex::new(0),
        }),
        clock: Arc::new(litellm_app::SystemClock),
        ids: Arc::new(UlidGen),
    });
    router(AlertingApi {
        auth,
        admin: Arc::new(admin),
    })
}

struct Site {
    w: World,
    app: Router,
    a: OrgId,
    b: OrgId,
    licence: Arc<Licence>,
    delivery: Arc<Delivery>,
}

impl Site {
    async fn open(case: &str) -> Site {
        let w = World::open(case).await;
        let a = w.org();
        let b = OrgId::new(
            TenantFixture::insert_org_team_key(&w.pool)
                .await
                .unwrap()
                .org,
        );
        let licence = Arc::new(Licence(Mutex::new(RuntimeDecision::Allowed)));
        let delivery = Arc::new(Delivery {
            fail: AtomicBool::new(false),
            sent: Mutex::new(0),
        });
        let admin = AlertAdmin::new(AlertAdminParts {
            repo: w.repo.clone(),
            extra: w.repo.clone(),
            alerts: w.repo.clone(),
            filter: Arc::new(CelAlertFilter::new()),
            gate: licence.clone(),
            tester: delivery.clone(),
            clock: w.clock.clone(),
            ids: Arc::new(UlidGen),
        });
        let tokens = BTreeMap::from([
            (super::NOBODY.to_owned(), super::nobody()),
            (
                PLATFORM.to_owned(),
                actor(Role::PlatformAdmin, RoleScope::Platform),
            ),
            (ORG_A.to_owned(), actor(Role::OrgAdmin, RoleScope::Org(a))),
            (ORG_B.to_owned(), actor(Role::OrgAdmin, RoleScope::Org(b))),
        ]);
        let app = router(AlertingApi {
            auth: super::admin_auth(TokenAuth(tokens.clone()), &tokens),
            admin: Arc::new(admin),
        });
        Site {
            w,
            app,
            a,
            b,
            licence,
            delivery,
        }
    }

    async fn close(self) {
        self.w.close().await;
    }

    async fn call(
        &self,
        token: Option<&str>,
        method: &str,
        path: &str,
        body: Option<Value>,
    ) -> (StatusCode, Value) {
        let mut builder = Request::builder().method(method).uri(path);
        if let Some(token) = token {
            builder = builder.header(header::AUTHORIZATION, format!("Bearer {token}"));
        }
        let body = match body {
            Some(body) => {
                builder = builder.header(header::CONTENT_TYPE, "application/json");
                Body::from(body.to_string())
            }
            None => Body::empty(),
        };
        let mut req = builder.body(body).unwrap();
        req.extensions_mut()
            .insert(ConnectInfo(SocketAddr::from(([127, 0, 0, 1], 40_000))));
        let resp = self.app.clone().oneshot(req).await.unwrap();
        let (parts, body) = resp.into_parts();
        let bytes = to_bytes(body, usize::MAX).await.unwrap();
        (
            parts.status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    async fn get(&self, token: &str, path: &str) -> (StatusCode, Value) {
        self.call(Some(token), "GET", path, None).await
    }

    async fn post(&self, token: &str, path: &str, body: Value) -> (StatusCode, Value) {
        self.call(Some(token), "POST", path, Some(body)).await
    }

    async fn patch(&self, token: &str, path: &str, body: Value) -> (StatusCode, Value) {
        self.call(Some(token), "PATCH", path, Some(body)).await
    }

    async fn delete(&self, token: &str, path: &str) -> StatusCode {
        self.call(Some(token), "DELETE", path, None).await.0
    }

    async fn channel(&self, token: &str, owner: Option<OrgId>) -> String {
        let (status, body) = self
            .post(
                token,
                "/admin/v1/alert-channels",
                json!({ "kind": "slack", "owner_org": owner.map(|o| o.to_string()),
                         "config": { "webhook": "credential" } }),
            )
            .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
        body["id"].as_str().unwrap().to_owned()
    }
}

fn code(body: &Value) -> &str {
    body["error"]["code"].as_str().unwrap_or_default()
}

#[tokio::test]
async fn platform_channel_is_platform_admin_only() {
    bounded(async {
        let s = Site::open("alerting_api_channels").await;
        let (status, _) = s.call(None, "GET", "/admin/v1/alert-channels", None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        for owner in [None, Some(s.b)] {
            let (status, body) = s
                .post(
                    ORG_A,
                    "/admin/v1/alert-channels",
                    json!({ "kind": "slack", "owner_org": owner.map(|o| o.to_string()) }),
                )
                .await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
        }
        let own = s.channel(ORG_A, Some(s.a)).await;
        let platform = s.channel(PLATFORM, None).await;
        let (status, listed) = s.get(ORG_A, "/admin/v1/alert-channels").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(listed["data"].as_array().unwrap().len(), 1);
        assert_eq!(listed["data"][0]["id"], own);
        assert_eq!(
            s.get(PLATFORM, "/admin/v1/alert-channels").await.1["data"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            s.get(ORG_B, &format!("/admin/v1/alert-channels/{own}"))
                .await
                .0,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            s.delete(ORG_A, &format!("/admin/v1/alert-channels/{platform}"))
                .await,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            s.delete(ORG_A, &format!("/admin/v1/alert-channels/{own}"))
                .await,
            StatusCode::NO_CONTENT
        );
        s.close().await;
    })
    .await;
}

#[tokio::test]
async fn org_admin_routes_only_own_scope_and_cannot_touch_platform_types() {
    bounded(async {
        let s = Site::open("alerting_api_routes").await;
        let own = s.channel(ORG_A, Some(s.a)).await;
        let route = |alert_type: &str, scope: Value| {
            json!({ "alert_type": alert_type, "scope": scope, "channel_id": own })
        };
        let org_a = json!({ "type": "org", "org_id": s.a.to_string() });
        for (label, body) in [
            ("wildcard", route("*", org_a.clone())),
            ("platform type", route("db_exceptions", org_a.clone())),
            ("foreign scope", route("budget_alerts", json!({ "type": "org", "org_id": s.b.to_string() }))),
            ("global scope", route("budget_alerts", json!({ "type": "global" }))),
        ] {
            let (status, answer) = s.post(ORG_A, "/admin/v1/alert-routes", body).await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{label}: {answer}");
        }
        let (status, created) = s
            .post(ORG_A, "/admin/v1/alert-routes", route("budget_alerts", org_a))
            .await;
        assert_eq!(status, StatusCode::CREATED, "{created}");
        let id = created["id"].as_str().unwrap().to_owned();
        let (status, answer) = s
            .post(
                ORG_A,
                "/admin/v1/alert-routes",
                json!({ "alert_type": "nonsense", "scope": { "type": "global" }, "channel_id": own }),
            )
            .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{answer}");
        assert_eq!(
            s.get(ORG_B, "/admin/v1/alert-routes").await.1["data"]
                .as_array()
                .unwrap()
                .len(),
            0
        );
        assert_eq!(
            s.delete(ORG_B, &format!("/admin/v1/alert-routes/{id}")).await,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            s.delete(ORG_A, &format!("/admin/v1/alert-routes/{id}")).await,
            StatusCode::NO_CONTENT
        );
        s.close().await;
    })
    .await;
}

#[tokio::test]
async fn silence_roundtrip_and_expiry() {
    bounded(async {
        let s = Site::open("alerting_api_silences").await;
        let now = Timestamp::now();
        let at = |secs: i64| (now + SignedDuration::from_secs(secs)).to_string();
        let silence = |start: i64, end: i64| {
            json!({ "alert_type": "budget_alerts",
                    "scope": { "type": "org", "org_id": s.a.to_string() },
                    "starts_at": at(start), "ends_at": at(end), "reason": "maintenance" })
        };
        let (status, created) = s
            .post(ORG_A, "/admin/v1/alert-silences", silence(-60, 3600))
            .await;
        assert_eq!(status, StatusCode::CREATED, "{created}");
        let (status, answer) = s
            .post(ORG_A, "/admin/v1/alert-silences", silence(100, 100))
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(code(&answer), "invalid_silence_window");
        assert_eq!(
            s.post(ORG_B, "/admin/v1/alert-silences", silence(0, 60))
                .await
                .0,
            StatusCode::FORBIDDEN
        );
        let (_, listed) = s.get(ORG_A, "/admin/v1/alert-silences").await;
        assert_eq!(listed["data"].as_array().unwrap().len(), 1);
        assert_eq!(listed["data"][0]["reason"], "maintenance");
        let id = created["id"].as_str().unwrap();
        assert_eq!(
            s.delete(ORG_B, &format!("/admin/v1/alert-silences/{id}"))
                .await,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            s.delete(ORG_A, &format!("/admin/v1/alert-silences/{id}"))
                .await,
            StatusCode::NO_CONTENT
        );
        assert!(
            s.get(ORG_A, "/admin/v1/alert-silences").await.1["data"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        s.close().await;
    })
    .await;
}

#[tokio::test]
async fn alert_history_joins_state_and_deliveries_without_bodies() {
    bounded(async {
        let s = Site::open("alerting_api_history").await;
        let own = s.channel(ORG_A, Some(s.a)).await;
        let theirs = s.channel(ORG_B, Some(s.b)).await;
        sqlx::query!(
            "INSERT INTO alert_state (alert_type, dedup_key, first_sent_at, last_sent_at, count)
             VALUES ('budget_alerts', 'k1', now(), now(), 7)"
        )
        .execute(&s.w.pool)
        .await
        .unwrap();
        for (channel, key) in [(&own, "k1"), (&theirs, "k1"), (&own, "k2")] {
            let id: ChannelId = channel.parse().unwrap();
            sqlx::query!(
                "INSERT INTO alert_deliveries (id, alert_type, dedup_key, channel_id, template, result)
                 VALUES (gen_random_uuid(), 'budget_alerts', $1, $2, 'budget', 'delivered')",
                key,
                to_uuid(id.ulid())
            )
            .execute(&s.w.pool)
            .await
            .unwrap();
        }
        let (status, mine) = s.get(ORG_A, "/admin/v1/alerts").await;
        assert_eq!(status, StatusCode::OK);
        let rows = mine["data"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        assert!(rows.iter().all(|r| r["channel_id"] == own));
        let k1 = rows.iter().find(|r| r["dedup_key"] == "k1").unwrap();
        assert_eq!(k1["count"], 7);
        for row in rows {
            let keys: Vec<&str> = row.as_object().unwrap().keys().map(String::as_str).collect();
            assert!(!keys.iter().any(|k| k.contains("body") || k.contains("recipient")), "{keys:?}");
        }
        assert_eq!(s.get(PLATFORM, "/admin/v1/alerts").await.1["data"].as_array().unwrap().len(), 3);
        assert_eq!(s.get(PLATFORM, "/admin/v1/alerts?limit=1").await.1["data"].as_array().unwrap().len(), 1);
        assert_eq!(s.get(PLATFORM, "/admin/v1/alerts?bogus=1").await.0, StatusCode::BAD_REQUEST);
        s.close().await;
    })
    .await;
}

#[tokio::test]
async fn detector_patch_validates_ranges_and_scopes_org_budget_thresholds() {
    bounded(async {
        let s = Site::open("alerting_api_detectors").await;
        for (name, settings) in [
            ("outage", json!({ "every_s": 1 })),
            ("hanging", json!({ "every_s": 30 })),
            ("budget_alerts", json!({ "thresholds_pct": [95, 85] })),
        ] {
            let (status, answer) = s
                .patch(
                    PLATFORM,
                    &format!("/admin/v1/alert-detectors/{name}"),
                    json!({ "settings": settings }),
                )
                .await;
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{name}: {answer}");
            assert_eq!(code(&answer), "invalid_detector_setting");
        }
        let (status, answer) = s
            .patch(
                PLATFORM,
                "/admin/v1/alert-detectors/nonsense",
                json!({ "settings": {} }),
            )
            .await;
        assert_eq!(
            (status, code(&answer)),
            (StatusCode::UNPROCESSABLE_ENTITY, "unknown_detector")
        );
        assert_eq!(
            s.patch(
                PLATFORM,
                "/admin/v1/alert-detectors/outage",
                json!({ "settings": { "every_s": 20 } })
            )
            .await
            .0,
            StatusCode::OK
        );
        assert_eq!(
            s.patch(
                ORG_A,
                "/admin/v1/alert-detectors/budget_alerts",
                json!({ "org_id": s.a.to_string(), "settings": { "thresholds_pct": [50, 90] } })
            )
            .await
            .0,
            StatusCode::OK
        );
        for (token, name, org) in [
            (ORG_A, "outage", None),
            (ORG_A, "outage", Some(s.a)),
            (ORG_A, "budget_alerts", Some(s.b)),
        ] {
            let settings = if name == "outage" {
                json!({ "every_s": 20 })
            } else {
                json!({ "thresholds_pct": [50] })
            };
            let (status, _) = s
                .patch(
                    token,
                    &format!("/admin/v1/alert-detectors/{name}"),
                    json!({ "org_id": org.map(|o| o.to_string()), "settings": settings }),
                )
                .await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{name} {org:?}");
        }
        assert_eq!(
            s.get(ORG_A, "/admin/v1/alert-detectors").await.1["data"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            s.get(PLATFORM, "/admin/v1/alert-detectors").await.1["data"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        s.close().await;
    })
    .await;
}

#[tokio::test]
async fn channel_test_endpoint_is_redacted_and_rate_limited() {
    bounded(async {
        let s = Site::open("alerting_api_test_channel").await;
        let own = s.channel(ORG_A, Some(s.a)).await;
        let path = format!("/admin/v1/alert-channels/{own}/test");
        let (status, answer) = s.post(ORG_A, &path, json!({})).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(answer, json!({ "delivered": true, "result": "delivered" }));
        s.delivery.fail.store(true, Ordering::SeqCst);
        let (_, failed) = s.post(ORG_A, &path, json!({})).await;
        assert_eq!(
            failed,
            json!({ "delivered": false, "result": "failed" }),
            "only a fixed code"
        );
        s.post(ORG_A, &path, json!({})).await;
        let (status, limited) = s.post(ORG_A, &path, json!({})).await;
        assert_eq!(
            (status, code(&limited)),
            (StatusCode::TOO_MANY_REQUESTS, "rate_limited")
        );
        assert_eq!(
            *s.delivery
                .sent
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
            3
        );
        assert_eq!(
            s.post(ORG_B, &path, json!({})).await.0,
            StatusCode::NOT_FOUND
        );
        s.close().await;
    })
    .await;
}

#[tokio::test]
async fn secrets_never_appear_in_responses_or_audit_rows() {
    bounded(async {
        let s = Site::open("alerting_api_no_secrets").await;
        let secret = "sk-secret-value-1";
        let (status, answer) = s
            .post(
                ORG_A,
                "/admin/v1/alert-channels",
                json!({ "kind": "slack", "owner_org": s.a.to_string(),
                         "config": { "webhook": "https://example.test", "api_key": secret } }),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(code(&answer), "inline_secret");
        assert!(!answer.to_string().contains(secret), "{answer}");
        let own = s.channel(ORG_A, Some(s.a)).await;
        s.post(
            ORG_A,
            &format!("/admin/v1/alert-channels/{own}/test"),
            json!({}),
        )
        .await;
        let audit: String = sqlx::query_scalar!(
            r#"SELECT COALESCE(string_agg(details::text, ' '), '') AS "all!" FROM audit_log"#
        )
        .fetch_one(&s.w.pool)
        .await
        .unwrap();
        assert!(!audit.contains(secret));
        let created: i64 = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'alert_channel.create'"#
        )
        .fetch_one(&s.w.pool)
        .await
        .unwrap();
        assert_eq!(created, 1, "the refused create left no audit row");
        s.close().await;
    })
    .await;
}

#[tokio::test]
async fn gated_channels_return_license_required_for_new_config() {
    bounded(async {
        let s = Site::open("alerting_api_license").await;
        *s.licence.0.lock().unwrap_or_else(PoisonError::into_inner) = RuntimeDecision::Block;
        let (status, answer) = s
            .post(
                ORG_A,
                "/admin/v1/alert-channels",
                json!({ "kind": "pagerduty", "owner_org": s.a.to_string() }),
            )
            .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{answer}");
        assert_eq!(answer["error"]["code"], "license_required", "{answer}");
        let (status, _) = s
            .post(
                ORG_A,
                "/admin/v1/alert-channels",
                json!({ "kind": "slack", "owner_org": s.a.to_string() }),
            )
            .await;
        assert_eq!(
            status,
            StatusCode::CREATED,
            "a license-free kind needs none"
        );
        *s.licence.0.lock().unwrap_or_else(PoisonError::into_inner) = RuntimeDecision::Allowed;
        let (status, _) = s
            .post(
                ORG_A,
                "/admin/v1/alert-channels",
                json!({ "kind": "pagerduty", "owner_org": s.a.to_string() }),
            )
            .await;
        assert_eq!(status, StatusCode::CREATED);
        s.close().await;
    })
    .await;
}

#[tokio::test]
async fn event_email_settings_reset_restores_defaults() {
    bounded(async {
        let s = Site::open("alerting_api_email_events").await;
        let org = s.a.to_string();
        let (status, row) = s
            .patch(
                ORG_A,
                "/admin/v1/email-event-settings",
                json!({ "org_id": org, "event": "key_created", "enabled": false }),
            )
            .await;
        assert_eq!(status, StatusCode::OK, "{row}");
        let (_, listed) = s.get(ORG_A, &format!("/admin/v1/email-event-settings?org_id={org}")).await;
        assert_eq!(listed["data"][0]["enabled"], false);
        assert_eq!(
            s.get(ORG_B, &format!("/admin/v1/email-event-settings?org_id={org}")).await.0,
            StatusCode::NOT_FOUND
        );
        let (status, answer) = s
            .patch(
                ORG_A,
                "/admin/v1/email-event-settings",
                json!({ "org_id": org, "event": "nonsense", "enabled": true }),
            )
            .await;
        assert_eq!((status, code(&answer)), (StatusCode::UNPROCESSABLE_ENTITY, "unknown_email_event"));
        *s.licence.0.lock().unwrap_or_else(PoisonError::into_inner) = RuntimeDecision::Block;
        let (status, answer) = s
            .patch(
                ORG_A,
                "/admin/v1/email-event-settings",
                json!({ "org_id": org, "event": "key_created", "enabled": true, "template": "branded" }),
            )
            .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{answer}");
        assert_eq!(answer["error"]["code"], "license_required", "{answer}");
        assert_eq!(
            s.post(ORG_A, "/admin/v1/email-event-settings/reset", json!({ "org_id": org })).await.0,
            StatusCode::NO_CONTENT
        );
        let (_, after) = s.get(ORG_A, &format!("/admin/v1/email-event-settings?org_id={org}")).await;
        assert!(after["data"].as_array().unwrap().is_empty(), "reset restores the defaults");
        s.close().await;
    })
    .await;
}

#[tokio::test]
async fn channel_patch_revalidates_and_stays_in_its_owner_scope() {
    bounded(async {
        let s = Site::open("alerting_api_patch").await;
        let own = s.channel(ORG_A, Some(s.a)).await;
        let path = format!("/admin/v1/alert-channels/{own}");
        let (status, answer) = s
            .patch(
                ORG_A,
                &path,
                json!({ "config": { "webhook": "other" }, "active": false }),
            )
            .await;
        assert_eq!(status, StatusCode::OK, "{answer}");
        assert_eq!(answer["active"], false);
        assert_eq!(
            s.get(ORG_A, &path).await.1["config"],
            json!({ "webhook": "other" })
        );
        let (status, answer) = s
            .patch(
                ORG_A,
                &path,
                json!({ "config": { "api_key": "sk-secret-value-1" } }),
            )
            .await;
        assert_eq!(
            (status, code(&answer)),
            (StatusCode::UNPROCESSABLE_ENTITY, "inline_secret")
        );
        assert!(!answer.to_string().contains("sk-secret-value-1"));
        assert_eq!(
            s.patch(ORG_A, &path, json!({ "owner_org": s.b.to_string() }))
                .await
                .0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            s.patch(ORG_B, &path, json!({ "active": true })).await.0,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            s.get(ORG_A, &path).await.1["active"],
            false,
            "another tenant changed nothing"
        );
        s.close().await;
    })
    .await;
}

#[tokio::test]
async fn management_authentication_takes_keys_and_sessions_with_the_csrf_rule() {
    bounded(async {
        let s = Site::open("alerting_api_session_rules").await;
        super::assert_session_rules(
            &s.app,
            super::SessionRules {
                read: "/admin/v1/alert-channels",
                write: "/admin/v1/alert-channels",
                body: json!({ "kind": "slack", "owner_org": null,
                              "config": { "webhook": "credential" } }),
                reader: PLATFORM,
                writer: PLATFORM,
                nobody: super::NOBODY,
                accepted: &[StatusCode::CREATED],
                refused: StatusCode::FORBIDDEN,
            },
        )
        .await;
        s.close().await;
    })
    .await;
}

#[tokio::test]
async fn channel_listing_and_removal_stay_available_when_the_license_lapses() {
    bounded(async {
        let s = Site::open("alerting_api_lapsed_listing").await;
        let (status, created) = s
            .post(
                ORG_A,
                "/admin/v1/alert-channels",
                json!({ "kind": "pagerduty", "owner_org": s.a.to_string() }),
            )
            .await;
        assert_eq!(status, StatusCode::CREATED, "{created}");
        let id = created["id"].as_str().unwrap().to_owned();
        let slack = s.channel(ORG_A, Some(s.a)).await;
        *s.licence.0.lock().unwrap_or_else(PoisonError::into_inner) = RuntimeDecision::Block;
        let (status, listed) = s.get(ORG_A, "/admin/v1/alert-channels").await;
        assert_eq!(
            status,
            StatusCode::OK,
            "reading the settings is never gated"
        );
        let kinds: Vec<&str> = listed["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["kind"].as_str().unwrap())
            .collect();
        assert_eq!(kinds.len(), 2, "{listed}");
        assert!(kinds.contains(&"pagerduty") && kinds.contains(&"slack"));
        assert_eq!(
            s.get(ORG_A, &format!("/admin/v1/alert-channels/{id}"))
                .await
                .0,
            StatusCode::OK
        );
        assert_eq!(
            s.delete(ORG_A, &format!("/admin/v1/alert-channels/{id}"))
                .await,
            StatusCode::NO_CONTENT,
            "a lapsed license never traps a channel the organization wants gone"
        );
        assert_eq!(
            s.delete(ORG_A, &format!("/admin/v1/alert-channels/{slack}"))
                .await,
            StatusCode::NO_CONTENT
        );
        s.close().await;
    })
    .await;
}

#[tokio::test]
async fn email_event_template_needs_the_branding_license_and_switching_does_not() {
    bounded(async {
        let s = Site::open("alerting_api_email_branding").await;
        let org = s.a.to_string();
        let patch = |body: Value| {
            let org = org.clone();
            let s = &s;
            async move {
                let mut body = body;
                body["org_id"] = Value::String(org);
                s.patch(ORG_A, "/admin/v1/email-event-settings", body).await
            }
        };
        let (status, row) =
            patch(json!({ "event": "key_created", "enabled": true, "template": "branded-1" }))
                .await;
        assert_eq!(status, StatusCode::OK, "licensed: {row}");
        assert_eq!(row["template"], "branded-1");
        let (_, listed) = s
            .get(
                ORG_A,
                &format!("/admin/v1/email-event-settings?org_id={org}"),
            )
            .await;
        assert_eq!(listed["data"][0]["template"], "branded-1");
        for bad in ["", "Upper", "has space", "dot.name", &"a".repeat(65)] {
            let (status, answer) =
                patch(json!({ "event": "key_created", "enabled": true, "template": bad })).await;
            assert_eq!(
                (status, code(&answer)),
                (StatusCode::UNPROCESSABLE_ENTITY, "invalid_template"),
                "template {bad:?}"
            );
        }
        *s.licence.0.lock().unwrap_or_else(PoisonError::into_inner) = RuntimeDecision::Block;
        let (status, row) = patch(json!({ "event": "user_invited", "enabled": false })).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "an on/off switch is not branding: {row}"
        );
        assert_eq!(row["enabled"], false);
        let (status, answer) =
            patch(json!({ "event": "user_invited", "enabled": true, "template": "other" })).await;
        assert_eq!(
            (status, code(&answer)),
            (StatusCode::FORBIDDEN, "license_required")
        );
        let (status, listed) = s
            .get(
                ORG_A,
                &format!("/admin/v1/email-event-settings?org_id={org}"),
            )
            .await;
        assert_eq!(status, StatusCode::OK, "reading is never gated");
        let stored: Vec<&Value> = listed["data"].as_array().unwrap().iter().collect();
        assert!(
            stored
                .iter()
                .any(|row| row["event"] == "key_created" && row["template"] == "branded-1"),
            "a lapsed license keeps the stored template: {listed}"
        );
        assert!(
            stored
                .iter()
                .all(|row| !(row["event"] == "user_invited" && row["template"] == "other")),
            "the refused template was not stored: {listed}"
        );
        s.close().await;
    })
    .await;
}

mod settings_read;
