//! The alert management use cases on the real alert tables (plan Task 69, design §8.22.6):
//! who may write which channel, route and silence, what a route may point at, the audit record
//! of every write and the license check of the controlled channel kinds.

use std::sync::Arc;

use jiff::{SignedDuration, Timestamp};
use litellm_app::UlidGen;
use litellm_app::alerting::{
    AlertAdmin, AlertAdminError, AlertInvalidReason, NewChannel, NewSilence,
};
use litellm_app::license::{RuntimeDecision, RuntimeGate};
use litellm_domain::alerting::{AlertPattern, AlertRoute, AlertType, Level, RouteScope};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{ChannelId, OrgId, UserId};
use litellm_domain::license::feature::FeatureId;
use litellm_infra_guardrails_local::cel::CelAlertFilter;
use litellm_ports::alerting::{AlertRepo, ChannelKind};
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

fn service(w: &World, gate: RuntimeDecision) -> AlertAdmin {
    AlertAdmin::new(
        w.repo.clone(),
        w.repo.clone(),
        Arc::new(CelAlertFilter::new()),
        Arc::new(Licence(gate)),
        Arc::new(UlidGen),
    )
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
