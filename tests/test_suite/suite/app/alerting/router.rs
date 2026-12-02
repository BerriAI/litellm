//! The alert router and channel sender on the real alert tables (plan Task 62b, design §8.22):
//! dedup, silences, digests, routes, channel breakers and what a delivery may record.

use std::collections::BTreeMap;
use std::collections::HashSet;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use jiff::{SignedDuration, Timestamp};
use litellm_app::alerting::{
    AlertRouter, CIRCUIT_OPEN, ChannelEnv, ChannelResources, ChannelSender, DELIVERED, RetryPolicy,
};
use litellm_app::integrations::InternalConsumer;
use litellm_domain::alerting::{
    AlertPattern, AlertRoute, AlertType, Level, RouteActor, RouteForbidden, RouteScope,
    TokenBucket, may_route,
};
use litellm_domain::ids::{ChannelId, EventId, OrgId};
use litellm_domain::integrations::{DeliveryError, EventBody, EventKind, IntegrationEvent};
use litellm_infra_guardrails_local::cel::CelAlertFilter;
use litellm_infra_postgres::alerting::PgAlerts;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::integrations::PgOpsAlertWriter;
use litellm_infra_postgres::pools::{PgPools, PoolSizes, PoolsConfig};
use litellm_ports::alerting::{
    AlertChannel, AlertFilter, ChannelCx, ChannelKind, ChannelRow, RenderedAlert,
};
use litellm_ports::clock::Clock;
use litellm_ports::egress::{Egress, EgressError, EgressResponse};
use litellm_test_suite::pg::TestDb;
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sqlx::PgPool;
use ulid::Ulid;

use crate::support::bounded;

pub(crate) struct ManualClock(AtomicI64);

impl ManualClock {
    pub(crate) fn new() -> Arc<ManualClock> {
        let start = Timestamp::now() + SignedDuration::from_secs(5);
        Arc::new(ManualClock(AtomicI64::new(start.as_microsecond())))
    }

    pub(crate) fn advance(&self, secs: i64) {
        self.0.fetch_add(secs * 1_000_000, Ordering::SeqCst);
    }
}

impl Clock for ManualClock {
    fn now(&self) -> Timestamp {
        Timestamp::from_microsecond(self.0.load(Ordering::SeqCst)).unwrap()
    }
}

pub(crate) struct Recording {
    sent: Mutex<Vec<(ChannelId, RenderedAlert)>>,
    failing: Mutex<HashSet<ChannelId>>,
}

impl Recording {
    pub(crate) fn new() -> Arc<Recording> {
        Arc::new(Recording {
            sent: Mutex::new(Vec::new()),
            failing: Mutex::new(HashSet::new()),
        })
    }

    fn fail(&self, channel: ChannelId) {
        self.failing
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(channel);
    }

    fn sent(&self) -> Vec<(ChannelId, RenderedAlert)> {
        self.sent
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn to(&self, channel: ChannelId) -> Vec<RenderedAlert> {
        self.sent()
            .into_iter()
            .filter(|(to, _)| *to == channel)
            .map(|(_, msg)| msg)
            .collect()
    }
}

impl AlertChannel for Recording {
    fn kind(&self) -> ChannelKind {
        ChannelKind::Slack
    }

    fn send<'a>(
        &'a self,
        cx: &'a ChannelCx<'a>,
        msg: &'a RenderedAlert,
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(async move {
            if self
                .failing
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .contains(&cx.channel)
            {
                return Err(DeliveryError::Retryable { retry_after: None });
            }
            self.sent
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((cx.channel, msg.clone()));
            Ok(())
        })
    }
}

pub(crate) struct NoEgress;

impl Egress for NoEgress {
    fn send<'a>(
        &'a self,
        _req: http::Request<Bytes>,
    ) -> BoxFuture<'a, Result<EgressResponse, EgressError>> {
        Box::pin(async { Err(EgressError::Policy) })
    }
}

pub(crate) struct Plain;

impl ChannelEnv for Plain {
    fn open<'a>(
        &'a self,
        _row: &'a ChannelRow,
    ) -> BoxFuture<'a, Result<ChannelResources, DeliveryError>> {
        Box::pin(async {
            Ok(ChannelResources {
                egress: Arc::new(NoEgress),
                secrets: BTreeMap::new(),
            })
        })
    }
}

pub(crate) struct World {
    _db: TestDb,
    pub(crate) pool: PgPool,
    pub(crate) pools: PgPools,
    pub(crate) clock: Arc<ManualClock>,
    pub(crate) repo: Arc<PgAlerts>,
    pub(crate) channel: Arc<Recording>,
    router: AlertRouter,
    ids: FixtureIds,
}

impl World {
    pub(crate) fn db(&self) -> &TestDb {
        &self._db
    }

    pub(crate) fn clock_micros(&self) -> i64 {
        use litellm_ports::clock::Clock;
        self.clock.now().as_microsecond()
    }

    pub(crate) fn clock_second(&self) -> i64 {
        use litellm_ports::clock::Clock;
        self.clock.now().as_second()
    }

    pub(crate) async fn open(case: &str) -> World {
        let db = TestDb::fresh(case).unwrap();
        let pool = db.pool().await.unwrap();
        let pools = PgPools::connect(&PoolsConfig {
            url: SecretValue::new(db.url()),
            read_replica_url: None,
            sizes: PoolSizes {
                auth: 1,
                admission: 2,
                admin: 4,
                jobs: 4,
                analytics: 2,
                logging: 1,
            },
            acquire_timeout: Duration::from_secs(10),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: "litellm-test-alerting".to_owned(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        let ids = TenantFixture::insert_org_team_key(&pool).await.unwrap();
        let clock = ManualClock::new();
        let repo = Arc::new(PgAlerts::new(&pools));
        let channel = Recording::new();
        let router = Self::router_over(&pools, &clock, &repo, &channel);
        World {
            _db: db,
            pool,
            pools,
            clock,
            repo,
            channel,
            router,
            ids,
        }
    }

    fn router_over(
        pools: &PgPools,
        clock: &Arc<ManualClock>,
        repo: &Arc<PgAlerts>,
        channel: &Arc<Recording>,
    ) -> AlertRouter {
        let sender = Arc::new(ChannelSender::new(
            repo.clone(),
            vec![channel.clone()],
            Arc::new(Plain),
            Arc::new(PgOpsAlertWriter::new(pools, clock.clone())),
            clock.clone(),
            RetryPolicy {
                retries: 0,
                wait_scale: 0.0,
            },
        ));
        AlertRouter::new(repo.clone(), sender, clock.clone())
    }

    fn router_with_filter(&self, filter: Option<Arc<dyn AlertFilter>>) -> AlertRouter {
        let router = Self::router_over(&self.pools, &self.clock, &self.repo, &self.channel);
        match filter {
            Some(filter) => router.with_filter(filter),
            None => router,
        }
    }

    fn restarted_router(&self) -> AlertRouter {
        Self::router_over(&self.pools, &self.clock, &self.repo, &self.channel)
    }

    pub(crate) async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    pub(crate) fn org(&self) -> OrgId {
        OrgId::new(self.ids.org)
    }

    pub(crate) async fn add_channel(&self, owner: Option<Ulid>) -> ChannelId {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO alert_channels (id, kind, owner_org, config) VALUES ($1, 'slack', $2, '{}')",
            to_uuid(id),
            owner.map(to_uuid)
        )
        .execute(&self.pool)
        .await
        .unwrap();
        ChannelId::new(id)
    }

    pub(crate) async fn add_route(
        &self,
        alert_type: &str,
        scope: (&str, Option<Ulid>),
        channel: ChannelId,
        digest_s: Option<i32>,
    ) {
        sqlx::query!(
            "INSERT INTO alert_routes
               (id, alert_type, scope_type, scope_id, min_level, channel_id, digest_interval_s)
             VALUES (gen_random_uuid(), $1, $2, $3, 'low', $4, $5)",
            alert_type,
            scope.0,
            scope.1.map(to_uuid),
            to_uuid(channel.ulid()),
            digest_s
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    async fn state_count(&self, alert_type: &str, key: &str) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count AS "count!" FROM alert_state WHERE alert_type = $1 AND dedup_key = $2"#,
            alert_type,
            key
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    async fn deliveries(&self, channel: ChannelId) -> Vec<String> {
        sqlx::query_scalar!(
            "SELECT result FROM alert_deliveries WHERE channel_id = $1 ORDER BY attempted_at, id",
            to_uuid(channel.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .unwrap()
    }

    fn alert(&self, kind: EventKind, org: Option<OrgId>, metadata: Value) -> IntegrationEvent {
        IntegrationEvent {
            schema_version: 1,
            seq: 1,
            event_id: EventId::new(Ulid::new()),
            kind,
            org,
            team: None,
            key: None,
            body: EventBody::Other(metadata),
            content: None,
        }
    }

    fn budget(&self, key: &str) -> IntegrationEvent {
        self.alert(
            EventKind::Alert,
            Some(self.org()),
            json!({ "alert_type": "budget_alerts", "dedup_key": key }),
        )
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn burst_of_identical_alerts_yields_one_delivery_with_count() {
    bounded(async {
        let w = World::open("alert_burst").await;
        let channel = w.add_channel(None).await;
        w.add_route("*", ("global", None), channel, None).await;
        let batch: Vec<IntegrationEvent> = (0..1000).map(|_| w.budget("burst")).collect();
        w.router.handle(&batch).await.unwrap();
        assert_eq!(w.state_count("budget_alerts", "burst").await, 1000);
        assert_eq!(w.channel.to(channel).len(), 1);
        assert_eq!(w.deliveries(channel).await, [DELIVERED]);
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn silence_suppresses_delivery_but_keeps_state() {
    bounded(async {
        let w = World::open("alert_silence").await;
        let channel = w.add_channel(None).await;
        w.add_route("*", ("global", None), channel, None).await;
        sqlx::query!(
            "INSERT INTO alert_silences (id, matcher, starts_at, ends_at, created_by)
             VALUES (gen_random_uuid(), $1, now() - interval '1 hour', now() + interval '1 hour', 'tests')",
            json!({ "alert_type": "budget_alerts" })
        )
        .execute(&w.pool)
        .await
        .unwrap();
        w.router.handle(&[w.budget("quiet")]).await.unwrap();
        assert_eq!(w.state_count("budget_alerts", "quiet").await, 1);
        assert!(w.channel.sent().is_empty());
        assert!(w.deliveries(channel).await.is_empty());

        let other = w.alert(
            EventKind::Alert,
            Some(w.org()),
            json!({ "alert_type": "db_exceptions", "dedup_key": "loud" }),
        );
        w.router.handle(&[other]).await.unwrap();
        assert_eq!(w.channel.to(channel).len(), 1, "a silence covers only its type");
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn digest_window_emits_one_summary_with_first_message_and_span() {
    bounded(async {
        let w = World::open("alert_digest").await;
        let channel = w.add_channel(None).await;
        w.add_route("*", ("global", None), channel, Some(60)).await;
        for key in ["a", "b", "c"] {
            w.router.handle(&[w.budget(key)]).await.unwrap();
            w.clock.advance(5);
        }
        assert!(
            w.channel.sent().is_empty(),
            "inside the interval nothing is sent"
        );
        w.clock.advance(60);
        w.router.flush(w.clock.now()).await.unwrap();
        let sent = w.channel.to(channel);
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].count, 3);
        assert!(sent[0].body.contains("budget_alerts"), "{}", sent[0].body);
        assert!(sent[0].body.contains("count: 3"), "{}", sent[0].body);
        assert!(sent[0].body.contains("first:") && sent[0].body.contains("last:"));
        w.router.flush(w.clock.now()).await.unwrap();
        assert_eq!(w.channel.to(channel).len(), 1, "a summary is sent once");
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn open_channel_breaker_reroutes_and_raises_channel_down() {
    bounded(async {
        let w = World::open("alert_breaker").await;
        let broken = w.add_channel(None).await;
        let healthy = w.add_channel(None).await;
        w.add_route("*", ("global", None), broken, None).await;
        w.add_route("*", ("global", None), healthy, None).await;
        w.channel.fail(broken);
        for n in 0..11 {
            w.router
                .handle(&[w.budget(&format!("k{n}"))])
                .await
                .unwrap();
            w.clock.advance(1);
        }
        assert_eq!(
            w.channel.to(healthy).len(),
            11,
            "the healthy channel gets every alert, the broken one never blocks it"
        );
        let broken_results = w.deliveries(broken).await;
        assert_eq!(broken_results.iter().filter(|r| *r == "failed").count(), 10);
        assert_eq!(
            broken_results.last().map(String::as_str),
            Some(CIRCUIT_OPEN)
        );
        let down = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_outbox
                WHERE kind = 'ops' AND metadata->>'alert_type' = 'ops_alert_channel_down'"#
        )
        .fetch_one(&w.pool)
        .await
        .unwrap();
        assert_eq!(down, 1, "one alert each time a breaker opens");
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn dedup_survives_the_sequencer_pass_for_budget_hour_and_day_windows() {
    bounded(async {
        let w = World::open("alert_windows").await;
        let channel = w.add_channel(None).await;
        w.add_route("*", ("global", None), channel, None).await;
        let typed = |alert_type: &str, key: &str| {
            w.alert(
                EventKind::Alert,
                Some(w.org()),
                json!({ "alert_type": alert_type, "dedup_key": key }),
            )
        };
        let hour = |key| typed("failed_tracking_spend", key);
        let day = |key| typed("license_expiring", key);
        let budget = |key| typed("budget_alerts", key);

        for router in [&w.router, &w.restarted_router()] {
            router
                .handle(&[hour("h"), day("d"), budget("b")])
                .await
                .unwrap();
        }
        assert_eq!(
            w.channel.to(channel).len(),
            3,
            "a restart does not alert twice"
        );

        w.clock.advance(3601);
        w.router
            .handle(&[hour("h"), day("d"), budget("b")])
            .await
            .unwrap();
        assert_eq!(
            w.channel.to(channel).len(),
            4,
            "the hourly key alerts again after its hour, the daily and the budget key do not"
        );
        w.clock.advance(86_400);
        w.router
            .handle(&[hour("h"), day("d"), budget("b")])
            .await
            .unwrap();
        assert_eq!(
            w.channel.to(channel).len(),
            6,
            "the daily key alerts again after its day, the budget period key stays quiet"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn org_scoped_route_receives_only_its_org_alerts() {
    bounded(async {
        let w = World::open("alert_org_scope").await;
        let other = TenantFixture::insert_org_team_key(&w.pool).await.unwrap();
        let channel = w.add_channel(Some(w.ids.org)).await;
        w.add_route("*", ("org", Some(w.ids.org)), channel, None)
            .await;
        let foreign = w.alert(
            EventKind::Alert,
            Some(OrgId::new(other.org)),
            json!({ "alert_type": "budget_alerts", "dedup_key": "foreign" }),
        );
        let platform = w.alert(
            EventKind::Alert,
            None,
            json!({ "alert_type": "db_exceptions", "dedup_key": "platform" }),
        );
        w.router
            .handle(&[foreign, platform, w.budget("own")])
            .await
            .unwrap();
        let sent = w.channel.to(channel);
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].dedup_key, "own");
        w.close().await;
    })
    .await;
}

#[test]
fn org_admin_cannot_route_platform_alerts() {
    let org = OrgId::new(Ulid::new());
    let route = |pattern, scope| AlertRoute {
        pattern,
        scope,
        min_level: Level::Low,
        channel: ChannelId::new(Ulid::new()),
        filter: None,
        enabled: true,
        digest_interval: None,
    };
    let admin = RouteActor::OrgAdmin(org);
    let own = RouteScope::Org(org);
    assert_eq!(
        may_route(
            admin,
            &route(AlertPattern::Type(AlertType::DbExceptions), own)
        ),
        Err(RouteForbidden::PlatformAlert(AlertType::DbExceptions))
    );
    assert_eq!(
        may_route(admin, &route(AlertPattern::Any, own)),
        Err(RouteForbidden::WildcardNotAllowed)
    );
    assert_eq!(
        may_route(
            admin,
            &route(
                AlertPattern::Type(AlertType::BudgetAlerts),
                RouteScope::Global
            )
        ),
        Err(RouteForbidden::ForeignScope)
    );
    assert_eq!(
        may_route(
            admin,
            &route(AlertPattern::Type(AlertType::BudgetAlerts), own)
        ),
        Ok(())
    );
    assert_eq!(
        may_route(
            RouteActor::PlatformAdmin,
            &route(
                AlertPattern::Type(AlertType::DbExceptions),
                RouteScope::Global
            )
        ),
        Ok(())
    );
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn two_routes_to_one_channel_deliver_once() {
    bounded(async {
        let w = World::open("alert_two_routes").await;
        let channel = w.add_channel(None).await;
        w.add_route("*", ("global", None), channel, None).await;
        w.add_route("budget_alerts", ("org", Some(w.ids.org)), channel, None)
            .await;
        w.router.handle(&[w.budget("once")]).await.unwrap();
        assert_eq!(w.channel.to(channel).len(), 1);
        assert_eq!(w.deliveries(channel).await, [DELIVERED]);
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn alert_payload_references_request_id_only() {
    bounded(async {
        let w = World::open("alert_payload").await;
        let channel = w.add_channel(None).await;
        w.add_route("*", ("global", None), channel, None).await;
        let event = w.alert(
            EventKind::Alert,
            Some(w.org()),
            json!({
                "alert_type": "llm_exceptions",
                "dedup_key": "payload",
                "request_id": "req-123",
                "prompt": "my secret prompt",
                "response": "my secret answer",
                "api_key": "sk-live-abc"
            }),
        );
        w.router.handle(&[event]).await.unwrap();
        let msg = &w.channel.to(channel)[0];
        let text = format!("{} {}", msg.title, msg.body);
        assert!(text.contains("req-123"), "{text}");
        for leaked in ["secret prompt", "secret answer", "sk-live"] {
            assert!(
                !text.contains(leaked),
                "{leaked} reached the channel: {text}"
            );
        }
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_route_with_a_cel_filter_matches_only_the_alerts_the_filter_names() {
    bounded(async {
        let w = World::open("alert_cel_route").await;
        let channel = w.add_channel(None).await;
        sqlx::query!(
            "INSERT INTO alert_routes
               (id, alert_type, scope_type, min_level, channel_id, filter_cel)
             VALUES (gen_random_uuid(), '*', 'global', 'low', $1, $2)",
            to_uuid(channel.ulid()),
            r#"alert_type == "budget_alerts" && org != """#
        )
        .execute(&w.pool)
        .await
        .unwrap();
        let budget = w.budget("a-budget");
        let other = w.alert(
            EventKind::Alert,
            Some(w.org()),
            json!({ "alert_type": "job_failed", "dedup_key": "a-job" }),
        );

        let bare = w.router_with_filter(None);
        bare.handle(&[budget.clone(), other.clone()]).await.unwrap();
        assert!(
            w.channel.to(channel).is_empty(),
            "a router without an evaluator never routes on a filter"
        );

        let filtered = w.router_with_filter(Some(Arc::new(CelAlertFilter::new())));
        let budget_again = w.budget("a-budget-2");
        let other_again = w.alert(
            EventKind::Alert,
            Some(w.org()),
            json!({ "alert_type": "job_failed", "dedup_key": "a-job-2" }),
        );
        filtered.handle(&[budget_again, other_again]).await.unwrap();
        let sent = w.channel.to(channel);
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].alert_type, AlertType::BudgetAlerts);
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_ops_alert_that_says_it_resolved_is_delivered_as_resolved() {
    bounded(async {
        let w = World::open("alert_resolved").await;
        let channel = w.add_channel(None).await;
        w.add_route("*", ("global", None), channel, None).await;
        let ops = |key: &str, detail: Value| {
            w.alert(
                EventKind::Ops,
                Some(w.org()),
                json!({ "alert_type": "cooldown_deployment", "dedup_key": key, "detail": detail }),
            )
        };
        w.router
            .handle(&[
                ops("opened", json!({ "until_ms": 1 })),
                ops("closed", json!({ "resolved": true })),
            ])
            .await
            .unwrap();
        let sent = w.channel.to(channel);
        assert_eq!(sent.len(), 2);
        let resolved: Vec<bool> = sent.iter().map(|alert| alert.resolved).collect();
        assert_eq!(resolved, [false, true]);
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn each_of_the_45_types_is_delivered_once_at_its_default_level_and_a_repeat_inside_the_window_is_not()
 {
    bounded(async {
        let w = World::open("alert_every_type").await;
        let channel = w.add_channel(None).await;
        w.add_route("*", ("global", None), channel, None).await;
        let router = w.router_with_filter(None).with_bucket(TokenBucket {
            capacity: 100,
            refill_per_s: 1.0,
        });
        let batch: Vec<IntegrationEvent> = AlertType::ALL
            .iter()
            .map(|t| {
                w.alert(
                    EventKind::Alert,
                    Some(w.org()),
                    json!({ "alert_type": t.name(), "dedup_key": format!("every:{}", t.name()) }),
                )
            })
            .collect();
        router.handle(&batch).await.unwrap();
        router.handle(&batch).await.unwrap();
        let sent = w.channel.to(channel);
        assert_eq!(sent.len(), 45, "one delivery per type, none for the repeat");
        for t in AlertType::ALL {
            let mine: Vec<&RenderedAlert> = sent.iter().filter(|m| m.alert_type == t).collect();
            assert_eq!(mine.len(), 1, "{}", t.name());
            assert_eq!(mine[0].level, t.default_level(), "{}", t.name());
            assert!(mine[0].title.contains(t.name()), "{}", mine[0].title);
            assert_eq!(
                w.state_count(t.name(), &format!("every:{}", t.name()))
                    .await,
                2
            );
        }
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn key_team_user_model_and_break_glass_rows_are_delivered_as_their_alerts_and_other_audit_rows_are_not()
 {
    bounded(async {
        let w = World::open("alert_lifecycle_rows").await;
        let channel = w.add_channel(None).await;
        w.add_route("*", ("global", None), channel, None).await;
        let router = w.router_with_filter(None);
        let mut batch: Vec<IntegrationEvent> = ["create", "rotate", "revoke"]
            .iter()
            .map(|event| {
                w.alert(
                    EventKind::KeyLifecycle,
                    Some(w.org()),
                    json!({ "event": event, "secret": "sk-leak", "key_hash": "abc123" }),
                )
            })
            .collect();
        batch.extend(
            [
                "team.create",
                "team.update",
                "team.delete",
                "user.create",
                "user.update",
                "user.delete",
                "deployment.create",
                "master_key.break_glass",
                "team.member_add",
            ]
            .iter()
            .map(|action| {
                w.alert(
                    EventKind::AdminAudit,
                    Some(w.org()),
                    json!({ "action": action, "secret": "sk-leak" }),
                )
            }),
        );
        router.handle(&batch).await.unwrap();
        let sent = w.channel.to(channel);
        let mut got: Vec<&str> = sent.iter().map(|m| m.alert_type.name()).collect();
        got.sort_unstable();
        let mut want = vec![
            "new_virtual_key_created",
            "virtual_key_updated",
            "virtual_key_deleted",
            "new_team_created",
            "team_updated",
            "team_deleted",
            "new_internal_user_created",
            "internal_user_updated",
            "internal_user_deleted",
            "new_model_added",
            "break_glass_used",
        ];
        want.sort_unstable();
        assert_eq!(got, want);
        for m in &sent {
            let text = format!("{} {}", m.title, m.body);
            assert!(
                !text.contains("sk-leak") && !text.contains("abc123"),
                "{text}"
            );
        }
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_org_route_receives_the_org_owned_types_of_its_org_and_a_silence_by_type_mutes_only_that_type()
 {
    bounded(async {
        let w = World::open("alert_org_types").await;
        let channel = w.add_channel(Some(w.ids.org)).await;
        w.add_route("*", ("org", Some(w.ids.org)), channel, None).await;
        sqlx::query!(
            "INSERT INTO alert_silences (id, matcher, starts_at, ends_at, created_by)
             VALUES (gen_random_uuid(), $1, now() - interval '1 hour', now() + interval '1 hour', 'tests')",
            json!({ "alert_type": "team_updated" })
        )
        .execute(&w.pool)
        .await
        .unwrap();
        let router = w.router_with_filter(None);
        let events: Vec<IntegrationEvent> = ["team_updated", "team_deleted"]
            .iter()
            .map(|t| {
                w.alert(
                    EventKind::Alert,
                    Some(w.org()),
                    json!({ "alert_type": t, "dedup_key": format!("silence:{t}") }),
                )
            })
            .collect();
        router.handle(&events).await.unwrap();
        let sent = w.channel.to(channel);
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].alert_type, AlertType::TeamDeleted);
        assert_eq!(w.state_count("team_updated", "silence:team_updated").await, 1);
        w.close().await;
    })
    .await;
}
