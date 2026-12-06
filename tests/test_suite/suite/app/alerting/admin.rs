//! The alert management use cases on the real alert tables (plan Task 69, design §8.22.6):
//! who may write which channel, route and silence, what a route may point at, the audit record
//! of every write and the license check of the controlled channel kinds.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use jiff::{SignedDuration, Timestamp};
use litellm_app::UlidGen;
use litellm_app::alerting::{
    AlertAdmin, AlertAdminError, AlertAdminParts, AlertInvalidReason, ChannelPatch, ChannelTester,
    NewChannel, NewSilence, TestResult,
};
use litellm_app::license::{RuntimeDecision, RuntimeGate};
use litellm_domain::alerting::{AlertPattern, AlertRoute, AlertType, Level, RouteScope};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{ChannelId, OrgId, UserId};
use litellm_domain::integrations::DeliveryError;
use litellm_domain::license::feature::FeatureId;
use litellm_infra_guardrails_local::cel::CelAlertFilter;
use litellm_ports::alerting::{
    AlertRepo, ChannelKind, ChannelRow, EmailEventSettings, RenderedAlert,
};
use litellm_ports::tenancy::Actor;
use litellm_test_suite::tenant::TenantFixture;
use serde_json::json;
use ulid::Ulid;

use super::router::World;
use crate::support::bounded;

struct Licence(RuntimeDecision);

impl RuntimeGate for Licence {
    fn runtime(&self, _: FeatureId, _: &str) -> RuntimeDecision {
        self.0
    }
}

fn actor(role: Role, scope: RoleScope) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session {
                user: UserId::new(Ulid::new()),
            },
            grants: vec![RoleGrant { role, scope }],
        },
        audit_id: format!("test-{role:?}"),
    }
}

fn platform() -> Actor {
    actor(Role::PlatformAdmin, RoleScope::Platform)
}

fn org_admin(org: OrgId) -> Actor {
    actor(Role::OrgAdmin, RoleScope::Org(org))
}

/// Records what it was asked to send and answers as told; it stands for the delivery path.
struct Probe {
    sent: Mutex<Vec<(ChannelId, serde_json::Value, String)>>,
    fail: AtomicBool,
}

impl Probe {
    fn new() -> Arc<Probe> {
        Arc::new(Probe {
            sent: Mutex::new(Vec::new()),
            fail: AtomicBool::new(false),
        })
    }

    fn sent(&self) -> Vec<(ChannelId, serde_json::Value, String)> {
        self.sent
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl ChannelTester for Probe {
    fn send_test<'a>(
        &'a self,
        row: &'a ChannelRow,
        msg: &'a RenderedAlert,
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(async move {
            self.sent
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((row.id, row.config.clone(), msg.title.clone()));
            if self.fail.load(Ordering::SeqCst) {
                return Err(DeliveryError::Retryable { retry_after: None });
            }
            Ok(())
        })
    }
}

fn service_with(w: &World, gate: RuntimeDecision, probe: Arc<Probe>) -> AlertAdmin {
    AlertAdmin::new(AlertAdminParts {
        repo: w.repo.clone(),
        extra: w.repo.clone(),
        alerts: w.repo.clone(),
        filter: Arc::new(CelAlertFilter::new()),
        gate: Arc::new(Licence(gate)),
        tester: probe,
        clock: w.clock.clone(),
        ids: Arc::new(UlidGen),
    })
}

fn service(w: &World, gate: RuntimeDecision) -> AlertAdmin {
    service_with(w, gate, Probe::new())
}

async fn second_org(w: &World) -> OrgId {
    OrgId::new(
        TenantFixture::insert_org_team_key(&w.pool)
            .await
            .unwrap()
            .org,
    )
}

fn slack(owner: Option<OrgId>) -> NewChannel {
    NewChannel {
        kind: ChannelKind::Slack,
        owner_org: owner,
        config: json!({ "webhook": "credential" }),
        credential: None,
    }
}

fn route(scope: RouteScope, pattern: AlertPattern, channel: ChannelId) -> AlertRoute {
    AlertRoute {
        pattern,
        scope,
        min_level: Level::Low,
        channel,
        filter: None,
        enabled: true,
        digest_interval: None,
    }
}

fn budget() -> AlertPattern {
    AlertPattern::Type(AlertType::BudgetAlerts)
}

async fn audit_actions(w: &World) -> Vec<String> {
    sqlx::query_scalar!(
        "SELECT action FROM audit_log WHERE action LIKE 'alert_%' ORDER BY action, id"
    )
    .fetch_all(&w.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn platform_channel_is_platform_admin_only() {
    bounded(async {
        let w = World::open("alert_admin_channels").await;
        let a = w.org();
        let b = second_org(&w).await;
        let admin = service(&w, RuntimeDecision::Allowed);

        assert_eq!(
            admin
                .create_channel(&org_admin(a), slack(None))
                .await
                .unwrap_err(),
            AlertAdminError::Forbidden,
            "an organization admin cannot create a platform channel"
        );
        assert_eq!(
            admin
                .create_channel(&org_admin(a), slack(Some(b)))
                .await
                .unwrap_err(),
            AlertAdminError::Forbidden,
            "nor a channel of another organization"
        );
        let own = admin
            .create_channel(&org_admin(a), slack(Some(a)))
            .await
            .unwrap();
        let platform_channel = admin
            .create_channel(&platform(), slack(None))
            .await
            .unwrap();

        let seen: Vec<ChannelId> = admin
            .channels(&org_admin(a))
            .await
            .unwrap()
            .into_iter()
            .map(|c| c.id)
            .collect();
        assert_eq!(seen, [own.id], "an organization sees its own channels only");
        assert_eq!(admin.channels(&platform()).await.unwrap().len(), 2);

        assert_eq!(
            admin
                .delete_channel(&org_admin(b), own.id)
                .await
                .unwrap_err(),
            AlertAdminError::NotFound,
            "another tenant's channel does not exist for it"
        );
        assert_eq!(
            admin
                .delete_channel(&org_admin(a), platform_channel.id)
                .await
                .unwrap_err(),
            AlertAdminError::NotFound
        );
        admin.delete_channel(&org_admin(a), own.id).await.unwrap();
        assert!(w.repo.channel(own.id).await.unwrap().is_none());
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn org_admin_routes_only_own_scope_and_cannot_touch_platform_types() {
    bounded(async {
        let w = World::open("alert_admin_routes").await;
        let a = w.org();
        let b = second_org(&w).await;
        let admin = service(&w, RuntimeDecision::Allowed);
        let own = admin
            .create_channel(&org_admin(a), slack(Some(a)))
            .await
            .unwrap();
        let theirs = admin
            .create_channel(&org_admin(b), slack(Some(b)))
            .await
            .unwrap();
        let shared = admin
            .create_channel(&platform(), slack(None))
            .await
            .unwrap();
        let actor_a = org_admin(a);

        let ok = admin
            .create_route(&actor_a, route(RouteScope::Org(a), budget(), own.id))
            .await
            .unwrap();
        for (label, wrong) in [
            (
                "wildcard",
                route(RouteScope::Org(a), AlertPattern::Any, own.id),
            ),
            (
                "platform type",
                route(
                    RouteScope::Org(a),
                    AlertPattern::Type(AlertType::DbExceptions),
                    own.id,
                ),
            ),
            ("foreign scope", route(RouteScope::Org(b), budget(), own.id)),
            ("global scope", route(RouteScope::Global, budget(), own.id)),
        ] {
            assert_eq!(
                admin.create_route(&actor_a, wrong).await.unwrap_err(),
                AlertAdminError::Forbidden,
                "{label}"
            );
        }
        let wrong_channel = AlertAdminError::Invalid {
            field: "channel",
            reason: AlertInvalidReason::Channel,
        };
        assert_eq!(
            admin
                .create_route(&actor_a, route(RouteScope::Org(a), budget(), theirs.id))
                .await
                .unwrap_err(),
            wrong_channel,
            "another tenant's channel is unknown to the caller"
        );
        assert_eq!(
            admin
                .create_route(&platform(), route(RouteScope::Org(a), budget(), theirs.id))
                .await
                .unwrap_err(),
            wrong_channel,
            "not even a platform admin sends one tenant's alerts to another's channel"
        );
        assert_eq!(
            admin
                .create_route(&platform(), route(RouteScope::Global, budget(), own.id))
                .await
                .unwrap_err(),
            wrong_channel,
            "a global route reaches platform channels only"
        );
        admin
            .create_route(
                &platform(),
                route(RouteScope::Global, AlertPattern::Any, shared.id),
            )
            .await
            .unwrap();
        assert_eq!(
            admin
                .create_route(&actor_a, route(RouteScope::Org(a), budget(), shared.id))
                .await
                .unwrap_err(),
            wrong_channel,
            "an organization admin cannot see platform channels, so cannot route to one"
        );
        admin
            .create_route(&platform(), route(RouteScope::Org(a), budget(), shared.id))
            .await
            .unwrap();

        let visible = admin.routes(&actor_a).await.unwrap();
        assert!(visible.iter().all(|r| r.route.scope == RouteScope::Org(a)));
        assert_eq!(visible.len(), 2);
        assert_eq!(admin.routes(&platform()).await.unwrap().len(), 3);
        assert_eq!(
            admin.delete_route(&org_admin(b), ok.id).await.unwrap_err(),
            AlertAdminError::NotFound
        );
        admin.delete_route(&actor_a, ok.id).await.unwrap();
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn route_filters_digests_and_inline_secrets_are_validated() {
    bounded(async {
        let w = World::open("alert_admin_validation").await;
        let a = w.org();
        let admin = service(&w, RuntimeDecision::Allowed);
        let own = admin
            .create_channel(&org_admin(a), slack(Some(a)))
            .await
            .unwrap();
        let mut bad = route(RouteScope::Org(a), budget(), own.id);
        bad.filter = Some("alert_type ==".to_owned());
        assert_eq!(
            admin.create_route(&org_admin(a), bad).await.unwrap_err(),
            AlertAdminError::Invalid {
                field: "filter",
                reason: AlertInvalidReason::Filter
            }
        );
        let mut good = route(RouteScope::Org(a), budget(), own.id);
        good.filter = Some(r#"level == "high""#.to_owned());
        admin.create_route(&org_admin(a), good).await.unwrap();
        let mut zero = route(RouteScope::Org(a), budget(), own.id);
        zero.digest_interval = Some(std::time::Duration::ZERO);
        assert!(matches!(
            admin.create_route(&org_admin(a), zero).await.unwrap_err(),
            AlertAdminError::Invalid {
                field: "digest_interval",
                ..
            }
        ));

        let with_secret = NewChannel {
            config: json!({ "webhook": "https://example.test", "api_key": "sk-live-1" }),
            ..slack(Some(a))
        };
        assert_eq!(
            admin
                .create_channel(&org_admin(a), with_secret)
                .await
                .unwrap_err(),
            AlertAdminError::Invalid {
                field: "config",
                reason: AlertInvalidReason::InlineSecret
            }
        );
        let smtp = NewChannel {
            kind: ChannelKind::Smtp,
            ..slack(Some(a))
        };
        assert_eq!(
            admin.create_channel(&org_admin(a), smtp).await.unwrap_err(),
            AlertAdminError::Invalid {
                field: "kind",
                reason: AlertInvalidReason::SmtpNeedsPlatform
            }
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn silence_roundtrip_and_expiry() {
    bounded(async {
        let w = World::open("alert_admin_silences").await;
        let a = w.org();
        let b = second_org(&w).await;
        let admin = service(&w, RuntimeDecision::Allowed);
        let now = Timestamp::now();
        let new = |start: i64, end: i64| NewSilence {
            pattern: budget(),
            scope: RouteScope::Org(a),
            filter: Some(r#"level == "high""#.to_owned()),
            starts_at: now + SignedDuration::from_secs(start),
            ends_at: now + SignedDuration::from_secs(end),
            reason: Some("maintenance".to_owned()),
        };
        let silence = admin
            .create_silence(&org_admin(a), new(-60, 3600))
            .await
            .unwrap();
        assert_eq!(
            admin
                .create_silence(&org_admin(a), new(100, 100))
                .await
                .unwrap_err(),
            AlertAdminError::Invalid {
                field: "ends_at",
                reason: AlertInvalidReason::Window
            }
        );
        assert_eq!(
            admin
                .create_silence(
                    &org_admin(b),
                    NewSilence {
                        scope: RouteScope::Org(a),
                        ..new(0, 60)
                    }
                )
                .await
                .unwrap_err(),
            AlertAdminError::Forbidden
        );
        let listed = admin.silences(&org_admin(a)).await.unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(
            listed[0].silence.filter.as_deref(),
            Some(r#"level == "high""#)
        );
        assert_eq!(listed[0].reason.as_deref(), Some("maintenance"));
        assert!(admin.silences(&org_admin(b)).await.unwrap().is_empty());

        assert_eq!(
            w.repo.silences(now).await.unwrap().len(),
            1,
            "active inside its window"
        );
        assert!(
            w.repo
                .silences(now + SignedDuration::from_secs(7200))
                .await
                .unwrap()
                .is_empty(),
            "gone after it ends"
        );
        assert_eq!(
            admin
                .delete_silence(&org_admin(b), silence.id)
                .await
                .unwrap_err(),
            AlertAdminError::NotFound
        );
        admin
            .delete_silence(&org_admin(a), silence.id)
            .await
            .unwrap();
        assert!(w.repo.silences(now).await.unwrap().is_empty());
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn gated_channels_return_license_required_for_new_config() {
    bounded(async {
        let w = World::open("alert_admin_license").await;
        let a = w.org();
        let pager = |owner| NewChannel {
            kind: ChannelKind::PagerDuty,
            ..slack(owner)
        };
        for decision in [RuntimeDecision::Block, RuntimeDecision::Skip] {
            let admin = service(&w, decision);
            assert_eq!(
                admin
                    .create_channel(&org_admin(a), pager(Some(a)))
                    .await
                    .unwrap_err(),
                AlertAdminError::LicenseRequired(FeatureId::AlertPagerduty)
            );
        }
        assert!(
            service(&w, RuntimeDecision::Block)
                .create_channel(&org_admin(a), slack(Some(a)))
                .await
                .is_ok(),
            "a license-free kind needs none"
        );
        service(&w, RuntimeDecision::Allowed)
            .create_channel(&org_admin(a), pager(Some(a)))
            .await
            .unwrap();
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn every_write_leaves_an_audit_record_without_secrets() {
    bounded(async {
        let w = World::open("alert_admin_audit").await;
        let a = w.org();
        let admin = service(&w, RuntimeDecision::Allowed);
        let actor_a = org_admin(a);
        let channel = admin
            .create_channel(&actor_a, slack(Some(a)))
            .await
            .unwrap();
        let stored = admin
            .create_route(&actor_a, route(RouteScope::Org(a), budget(), channel.id))
            .await
            .unwrap();
        let now = Timestamp::now();
        let silence = admin
            .create_silence(
                &actor_a,
                NewSilence {
                    pattern: budget(),
                    scope: RouteScope::Org(a),
                    filter: None,
                    starts_at: now,
                    ends_at: now + SignedDuration::from_secs(60),
                    reason: None,
                },
            )
            .await
            .unwrap();
        admin.delete_silence(&actor_a, silence.id).await.unwrap();
        admin.delete_route(&actor_a, stored.id).await.unwrap();
        admin.delete_channel(&actor_a, channel.id).await.unwrap();
        assert_eq!(
            audit_actions(&w).await,
            [
                "alert_channel.create",
                "alert_channel.delete",
                "alert_route.create",
                "alert_route.delete",
                "alert_silence.create",
                "alert_silence.delete"
            ]
        );
        let outbox = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_outbox
                WHERE kind = 'admin_audit' AND metadata->>'action' LIKE 'alert_%'"#
        )
        .fetch_one(&w.pool)
        .await
        .unwrap();
        assert_eq!(outbox, 6, "each audit record is also an admin_audit event");
        w.close().await;
    })
    .await;
}

async fn audit_details(w: &World, action: &str) -> Vec<serde_json::Value> {
    sqlx::query_scalar!(
        r#"SELECT details AS "details!" FROM audit_log WHERE action = $1 ORDER BY id"#,
        action
    )
    .fetch_all(&w.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn channel_test_endpoint_is_redacted_and_rate_limited() {
    bounded(async {
        let w = World::open("alert_admin_channel_test").await;
        let a = w.org();
        let b = second_org(&w).await;
        let probe = Probe::new();
        let admin = service_with(&w, RuntimeDecision::Allowed, probe.clone());
        let own = admin
            .create_channel(&org_admin(a), slack(Some(a)))
            .await
            .unwrap();
        let actor_a = org_admin(a);

        assert_eq!(
            admin.test_channel(&actor_a, own.id).await.unwrap(),
            TestResult::Delivered
        );
        let sent = probe.sent();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].0, own.id);
        assert_eq!(
            sent[0].1, own.config,
            "the stored configuration is what is used"
        );
        assert!(
            sent[0].2.starts_with("[TEST]"),
            "the synthetic alert is marked as a test"
        );

        probe.fail.store(true, Ordering::SeqCst);
        assert_eq!(
            admin.test_channel(&actor_a, own.id).await.unwrap(),
            TestResult::Failed,
            "a refusal or failure shows as a fixed code, never the destination's words"
        );
        assert_eq!(
            admin.test_channel(&actor_a, own.id).await.unwrap(),
            TestResult::Failed
        );
        assert_eq!(
            admin.test_channel(&actor_a, own.id).await.unwrap_err(),
            AlertAdminError::RateLimited,
            "failed attempts count against the limit"
        );
        assert_eq!(
            probe.sent().len(),
            3,
            "a limited call never reaches the channel"
        );
        w.clock.advance(31);
        probe.fail.store(false, Ordering::SeqCst);
        assert_eq!(
            admin.test_channel(&actor_a, own.id).await.unwrap(),
            TestResult::Delivered
        );

        assert_eq!(
            admin.test_channel(&org_admin(b), own.id).await.unwrap_err(),
            AlertAdminError::NotFound,
            "another tenant cannot test the channel nor learn that it exists"
        );
        assert_eq!(probe.sent().len(), 4);

        let results: Vec<String> = audit_details(&w, "alert_channel.test")
            .await
            .iter()
            .map(|d| d["result"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(
            results.len(),
            5,
            "every call is audited, the limited one too"
        );
        for expected in ["delivered", "failed", "rate_limited"] {
            assert!(results.iter().any(|r| r == expected), "{expected}");
        }
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_gated_channel_cannot_be_tested_without_its_license() {
    bounded(async {
        let w = World::open("alert_admin_test_license").await;
        let a = w.org();
        let probe = Probe::new();
        let licensed = service_with(&w, RuntimeDecision::Allowed, probe.clone());
        let pager = licensed
            .create_channel(
                &org_admin(a),
                NewChannel {
                    kind: ChannelKind::PagerDuty,
                    ..slack(Some(a))
                },
            )
            .await
            .unwrap();
        let unlicensed = service_with(&w, RuntimeDecision::Block, probe.clone());
        assert_eq!(
            unlicensed
                .test_channel(&org_admin(a), pager.id)
                .await
                .unwrap_err(),
            AlertAdminError::LicenseRequired(FeatureId::AlertPagerduty)
        );
        assert!(probe.sent().is_empty());
        assert_eq!(audit_details(&w, "alert_channel.test").await.len(), 1);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn channel_patch_revalidates_and_is_audited() {
    bounded(async {
        let w = World::open("alert_admin_patch").await;
        let a = w.org();
        let b = second_org(&w).await;
        let admin = service(&w, RuntimeDecision::Allowed);
        let own = admin
            .create_channel(&org_admin(a), slack(Some(a)))
            .await
            .unwrap();
        let secret = ChannelPatch {
            config: Some(json!({ "webhook": "https://example.test", "token": "sk-live-9" })),
            ..ChannelPatch::default()
        };
        assert_eq!(
            admin
                .update_channel(&org_admin(a), own.id, secret)
                .await
                .unwrap_err(),
            AlertAdminError::Invalid {
                field: "config",
                reason: AlertInvalidReason::InlineSecret
            }
        );
        let off = ChannelPatch {
            config: Some(json!({ "webhook": "other" })),
            active: Some(false),
            ..ChannelPatch::default()
        };
        let updated = admin
            .update_channel(&org_admin(a), own.id, off.clone())
            .await
            .unwrap();
        assert!(!updated.active);
        let stored = w.repo.channel(own.id).await.unwrap().unwrap();
        assert_eq!(stored.config, json!({ "webhook": "other" }));
        assert!(!stored.active);
        assert_eq!(
            admin
                .update_channel(&org_admin(b), own.id, off)
                .await
                .unwrap_err(),
            AlertAdminError::NotFound
        );
        assert_eq!(
            audit_actions(&w)
                .await
                .iter()
                .filter(|a| *a == "alert_channel.update")
                .count(),
            1
        );
        assert!(
            audit_details(&w, "alert_channel.update")
                .await
                .iter()
                .all(|d| !d.to_string().contains("sk-live-9")),
            "a refused secret leaves no trace"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn alert_history_joins_state_and_deliveries_without_bodies() {
    bounded(async {
        let w = World::open("alert_admin_history").await;
        let a = w.org();
        let b = second_org(&w).await;
        let admin = service(&w, RuntimeDecision::Allowed);
        let own = admin.create_channel(&org_admin(a), slack(Some(a))).await.unwrap();
        let theirs = admin.create_channel(&org_admin(b), slack(Some(b))).await.unwrap();
        sqlx::query!(
            "INSERT INTO alert_state (alert_type, dedup_key, first_sent_at, last_sent_at, count)
             VALUES ('budget_alerts', 'k1', now(), now(), 7)"
        )
        .execute(&w.pool)
        .await
        .unwrap();
        for (channel, key, result) in [
            (own.id, "k1", "delivered"),
            (theirs.id, "k1", "failed"),
            (own.id, "k2", "delivered"),
        ] {
            sqlx::query!(
                "INSERT INTO alert_deliveries (id, alert_type, dedup_key, channel_id, template, result)
                 VALUES (gen_random_uuid(), 'budget_alerts', $1, $2, 'budget', $3)",
                key,
                litellm_infra_postgres::ids::to_uuid(channel.ulid()),
                result
            )
            .execute(&w.pool)
            .await
            .unwrap();
        }
        let mine = admin.history(&org_admin(a), None).await.unwrap();
        assert_eq!(mine.len(), 2);
        assert!(mine.iter().all(|row| row.channel == own.id));
        let with_state = mine.iter().find(|row| row.dedup_key == "k1").unwrap();
        assert_eq!((with_state.count, with_state.result.as_str()), (7, "delivered"));
        assert_eq!(mine.iter().find(|row| row.dedup_key == "k2").unwrap().count, 0);
        assert_eq!(admin.history(&platform(), None).await.unwrap().len(), 3);
        assert_eq!(admin.history(&platform(), Some(1)).await.unwrap().len(), 1);
        w.close().await;
    })
    .await;
}

/// Two organizations, each with one channel and two deliveries to it.
async fn two_org_history(
    w: &World,
    admin: &AlertAdmin,
) -> (OrgId, OrgId, ChannelId, ChannelId) {
    let a = w.org();
    let b = second_org(w).await;
    let on_a = admin.create_channel(&org_admin(a), slack(Some(a))).await.unwrap();
    let on_b = admin.create_channel(&org_admin(b), slack(Some(b))).await.unwrap();
    let deliveries = [
        (on_a.id, "a1"),
        (on_a.id, "a2"),
        (on_b.id, "b1"),
        (on_b.id, "b2"),
    ];
    for (channel, key) in deliveries {
        sqlx::query!(
            "INSERT INTO alert_deliveries (id, alert_type, dedup_key, channel_id, template, result)
             VALUES (gen_random_uuid(), 'budget_alerts', $1, $2, 'budget', 'delivered')",
            key,
            litellm_infra_postgres::ids::to_uuid(channel.ulid())
        )
        .execute(&w.pool)
        .await
        .unwrap();
    }
    (a, b, on_a.id, on_b.id)
}

#[tokio::test]
async fn a_platform_viewer_reads_the_whole_alert_history() {
    bounded(async {
        let w = World::open("alert_admin_history_viewer").await;
        let admin = service(&w, RuntimeDecision::Allowed);
        two_org_history(&w, &admin).await;
        let viewer = actor(Role::PlatformViewer, RoleScope::Platform);
        assert_eq!(admin.history(&viewer, None).await.unwrap().len(), 4);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_org_admin_of_two_orgs_reads_the_history_of_both() {
    bounded(async {
        let w = World::open("alert_admin_history_two_orgs").await;
        let admin = service(&w, RuntimeDecision::Allowed);
        let (a, b, _, _) = two_org_history(&w, &admin).await;
        let both = Actor {
            subject: Subject {
                caller: Caller::Session {
                    user: UserId::new(Ulid::new()),
                },
                grants: vec![
                    RoleGrant {
                        role: Role::OrgAdmin,
                        scope: RoleScope::Org(b),
                    },
                    RoleGrant {
                        role: Role::OrgAdmin,
                        scope: RoleScope::Org(a),
                    },
                ],
            },
            audit_id: "two-orgs".to_owned(),
        };
        assert_eq!(admin.history(&both, None).await.unwrap().len(), 4);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn alert_history_never_shows_another_orgs_delivery() {
    bounded(async {
        let w = World::open("alert_admin_history_refusal").await;
        let admin = service(&w, RuntimeDecision::Allowed);
        let (a, _, on_a, _) = two_org_history(&w, &admin).await;
        let mine = admin.history(&org_admin(a), None).await.unwrap();
        assert_eq!(mine.len(), 2);
        assert!(mine.iter().all(|row| row.channel == on_a));
        let team = litellm_domain::ids::TeamId::new(Ulid::new());
        let member = actor(Role::Member, RoleScope::Team(team));
        assert_eq!(
            admin.history(&member, None).await.unwrap_err(),
            AlertAdminError::Forbidden
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_org_admin_never_lists_another_orgs_channel_route_silence_or_detector_setting() {
    bounded(async {
        let w = World::open("alert_admin_lists_scoped").await;
        let admin = service(&w, RuntimeDecision::Allowed);
        let (a, b, on_a, on_b) = two_org_history(&w, &admin).await;
        for (org, channel) in [(a, on_a), (b, on_b)] {
            admin
                .create_route(
                    &org_admin(org),
                    route(RouteScope::Org(org), AlertPattern::Any, channel),
                )
                .await
                .unwrap();
            admin
                .create_silence(
                    &org_admin(org),
                    NewSilence {
                        pattern: AlertPattern::Any,
                        scope: RouteScope::Org(org),
                        filter: None,
                        starts_at: Timestamp::now(),
                        ends_at: Timestamp::now() + SignedDuration::from_hours(1),
                        reason: None,
                    },
                )
                .await
                .unwrap();
            admin
                .set_detector_setting(
                    &org_admin(org),
                    "budget_alerts",
                    Some(org),
                    json!({ "thresholds_pct": [50, 90] }),
                )
                .await
                .unwrap();
        }
        let reader = org_admin(a);
        let channels = admin.channels(&reader).await.unwrap();
        assert_eq!(channels.iter().map(|c| c.id).collect::<Vec<_>>(), [on_a]);
        assert_eq!(
            admin.channel(&reader, on_b).await.unwrap_err(),
            AlertAdminError::NotFound,
            "org B's channel is 404 on get"
        );
        let routes = admin.routes(&reader).await.unwrap();
        assert_eq!(routes.len(), 1);
        assert!(routes.iter().all(|r| r.route.scope == RouteScope::Org(a)));
        let silences = admin.silences(&reader).await.unwrap();
        assert_eq!(silences.len(), 1);
        assert!(silences.iter().all(|s| s.silence.scope == RouteScope::Org(a)));
        let settings = admin.detector_settings(&reader).await.unwrap();
        assert!(settings.iter().all(|s| s.org == Some(a)), "{settings:?}");
        assert!(!settings.is_empty());
        let platform_routes = admin.routes(&platform()).await.unwrap();
        assert_eq!(platform_routes.len(), 2);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn detector_patch_validates_ranges_and_scopes_org_budget_thresholds() {
    bounded(async {
        let w = World::open("alert_admin_detectors").await;
        let a = w.org();
        let b = second_org(&w).await;
        let admin = service(&w, RuntimeDecision::Allowed);
        let invalid = |reason| AlertAdminError::Invalid {
            field: if matches!(reason, AlertInvalidReason::Detector) {
                "detector"
            } else {
                "settings"
            },
            reason,
        };
        for (detector, settings, reason) in [
            (
                "outage",
                json!({ "every_s": 1 }),
                AlertInvalidReason::DetectorSetting,
            ),
            (
                "outage",
                json!({ "every_s": 15, "extra": 1 }),
                AlertInvalidReason::DetectorSetting,
            ),
            (
                "hanging",
                json!({ "every_s": 30 }),
                AlertInvalidReason::DetectorSetting,
            ),
            (
                "hanging",
                json!({ "every_s": 30, "after_s": 5 }),
                AlertInvalidReason::DetectorSetting,
            ),
            (
                "budget_alerts",
                json!({ "thresholds_pct": [95, 85] }),
                AlertInvalidReason::DetectorSetting,
            ),
            (
                "budget_alerts",
                json!({ "thresholds_pct": [0, 50] }),
                AlertInvalidReason::DetectorSetting,
            ),
            ("nonsense", json!({}), AlertInvalidReason::Detector),
        ] {
            assert_eq!(
                admin
                    .set_detector_setting(&platform(), detector, None, settings)
                    .await
                    .unwrap_err(),
                invalid(reason),
                "{detector}"
            );
        }
        admin
            .set_detector_setting(&platform(), "outage", None, json!({ "every_s": 20 }))
            .await
            .unwrap();
        admin
            .set_detector_setting(
                &org_admin(a),
                "budget_alerts",
                Some(a),
                json!({ "thresholds_pct": [50, 90] }),
            )
            .await
            .unwrap();
        assert_eq!(
            admin
                .set_detector_setting(&org_admin(a), "outage", None, json!({ "every_s": 20 }))
                .await
                .unwrap_err(),
            AlertAdminError::Forbidden,
            "an organization admin cannot change a platform detector"
        );
        assert_eq!(
            admin
                .set_detector_setting(&org_admin(a), "outage", Some(a), json!({ "every_s": 20 }))
                .await
                .unwrap_err(),
            AlertAdminError::Forbidden,
            "nor make a platform detector its own"
        );
        assert_eq!(
            admin
                .set_detector_setting(
                    &org_admin(a),
                    "budget_alerts",
                    Some(b),
                    json!({ "thresholds_pct": [50] })
                )
                .await
                .unwrap_err(),
            AlertAdminError::Forbidden
        );
        let mine = admin.detector_settings(&org_admin(a)).await.unwrap();
        assert_eq!(mine.len(), 1);
        assert_eq!(mine[0].org, Some(a));
        assert_eq!(admin.detector_settings(&platform()).await.unwrap().len(), 2);
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn event_email_settings_reset_restores_defaults_and_branding_needs_its_license() {
    bounded(async {
        let w = World::open("alert_admin_email_events").await;
        let a = w.org();
        let b = second_org(&w).await;
        let admin = service(&w, RuntimeDecision::Allowed);
        admin
            .set_email_event(&org_admin(a), Some(a), "key_created", false, None)
            .await
            .unwrap();
        assert!(!w.repo.enabled(Some(a), "key_created").await.unwrap());
        assert!(
            w.repo.enabled(Some(b), "key_created").await.unwrap(),
            "another organization is not affected"
        );
        let listed = admin
            .email_event_settings(&org_admin(a), Some(a))
            .await
            .unwrap();
        assert_eq!(listed.len(), 1);
        assert!(!listed[0].enabled);
        admin
            .reset_email_events(&org_admin(a), Some(a))
            .await
            .unwrap();
        assert!(
            w.repo.enabled(Some(a), "key_created").await.unwrap(),
            "reset restores the default"
        );
        assert!(
            admin
                .email_event_settings(&org_admin(a), Some(a))
                .await
                .unwrap()
                .is_empty()
        );

        assert_eq!(
            admin
                .set_email_event(&org_admin(a), Some(a), "nonsense", true, None)
                .await
                .unwrap_err(),
            AlertAdminError::Invalid {
                field: "event",
                reason: AlertInvalidReason::EmailEvent
            }
        );
        assert_eq!(
            admin
                .set_email_event(&org_admin(a), None, "key_created", false, None)
                .await
                .unwrap_err(),
            AlertAdminError::Forbidden,
            "the platform defaults are the platform admin's"
        );
        assert_eq!(
            admin
                .set_email_event(&org_admin(b), Some(a), "key_created", false, None)
                .await
                .unwrap_err(),
            AlertAdminError::Forbidden
        );
        for bad in ["", "Has Space", "../x", "a/b", "UPPER", &"a".repeat(65)] {
            assert_eq!(
                admin
                    .set_email_event(
                        &org_admin(a),
                        Some(a),
                        "key_created",
                        true,
                        Some(bad.to_owned())
                    )
                    .await
                    .unwrap_err(),
                AlertAdminError::Invalid {
                    field: "template",
                    reason: AlertInvalidReason::Template
                },
                "{bad}"
            );
        }
        admin
            .set_email_event(
                &org_admin(a),
                Some(a),
                "key_created",
                true,
                Some("branded".to_owned()),
            )
            .await
            .unwrap();
        let unlicensed = service(&w, RuntimeDecision::Block);
        assert_eq!(
            unlicensed
                .set_email_event(
                    &org_admin(a),
                    Some(a),
                    "key_created",
                    true,
                    Some("branded".to_owned())
                )
                .await
                .unwrap_err(),
            AlertAdminError::LicenseRequired(FeatureId::EmailBranding),
            "a custom template is branding"
        );
        unlicensed
            .set_email_event(&org_admin(a), Some(a), "key_created", false, None)
            .await
            .unwrap();
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn secrets_never_appear_in_responses_or_audit_rows() {
    bounded(async {
        let w = World::open("alert_admin_no_secrets").await;
        let a = w.org();
        let admin = service(&w, RuntimeDecision::Allowed);
        let refused = NewChannel {
            config: json!({ "webhook": "https://example.test", "api_key": "sk-secret-value-1" }),
            ..slack(Some(a))
        };
        admin
            .create_channel(&org_admin(a), refused)
            .await
            .unwrap_err();
        let kept = admin
            .create_channel(&org_admin(a), slack(Some(a)))
            .await
            .unwrap();
        admin.test_channel(&org_admin(a), kept.id).await.unwrap();
        let all: String = sqlx::query_scalar!(
            r#"SELECT COALESCE(string_agg(details::text || metadata::text, ' '), '') AS "all!"
                 FROM audit_log a, event_outbox o
                WHERE o.event_id = a.id"#
        )
        .fetch_one(&w.pool)
        .await
        .unwrap();
        assert!(!all.contains("sk-secret-value-1"));
        assert_eq!(
            audit_actions(&w).await,
            ["alert_channel.create", "alert_channel.test"]
        );
        let channels = admin.channels(&org_admin(a)).await.unwrap();
        assert!(!format!("{channels:?}").contains("sk-secret-value-1"));
        w.close().await;
    })
    .await;
}

#[tokio::test]
async fn alert_history_refuses_a_limit_of_zero_or_above_the_cap_rather_than_clamping() {
    bounded(async {
        let w = World::open("alert_admin_history_limit").await;
        let admin = service(&w, RuntimeDecision::Allowed);
        for limit in [0, 201, u32::MAX] {
            assert_eq!(
                admin.history(&platform(), Some(limit)).await.unwrap_err(),
                AlertAdminError::Invalid {
                    field: "limit",
                    reason: AlertInvalidReason::Limit,
                },
                "limit {limit}"
            );
        }
        assert!(admin.history(&platform(), Some(200)).await.is_ok());
        w.close().await;
    })
    .await;
}
