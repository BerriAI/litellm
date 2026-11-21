//! The data-plane detectors (plan Task 66, design §8.22.2): outage, region outage and slow
//! alerts read from the per-minute windows, written through the real ops writer so its dedup
//! window decides how many alerts a sustained outage produces.

use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

use jiff::Timestamp;
use litellm_app::alerting::{DetectorSettings, OutageDetector, SlowDetector};
use litellm_domain::ids::DeploymentId;
use litellm_domain::router::policy::RoutingPolicy;
use litellm_infra_postgres::integrations::PgOpsAlertWriter;
use litellm_infra_redis::{KeySpace, RedisAlertWindows};
use litellm_ports::alerting::{AlertWindows, WindowKind};
use litellm_ports::clock::Clock;
use litellm_test_suite::redis::TestRedis;
use serde_json::Value;

use crate::app::router::fixture::World;
use crate::infra_alerting::basic::Db;
use crate::infra_redis::limiter::connect;
use crate::support::bounded;

struct Manual(AtomicI64);

impl Clock for Manual {
    fn now(&self) -> Timestamp {
        Timestamp::from_second(self.0.load(Ordering::SeqCst)).unwrap()
    }
}

struct Rig {
    db: Db,
    _redis: TestRedis,
    windows: Arc<RedisAlertWindows>,
    clock: Arc<Manual>,
    outage: OutageDetector,
    slow: SlowDetector,
    deployments: Vec<DeploymentId>,
}

const T0: i64 = 1_800_000_000;

async fn rig(case: &str, regions: &[Option<&str>]) -> Rig {
    let db = Db::open(case).await;
    let redis = TestRedis::new(case).unwrap();
    let windows = Arc::new(RedisAlertWindows::new(
        connect(&redis).await,
        KeySpace::new(redis.prefix()),
    ));
    let mut world = World::new();
    let group = world.group("g", RoutingPolicy::default());
    let deployments: Vec<DeploymentId> = regions
        .iter()
        .map(|region| {
            let region = region.map(str::to_owned);
            world.deployment_with(group, "openai", move |row| row.region = region)
        })
        .collect();
    let snapshot = world.publish().await;
    let clock = Arc::new(Manual(AtomicI64::new(T0)));
    let dyn_clock: Arc<dyn Clock> = clock.clone();
    let ops = Arc::new(PgOpsAlertWriter::new(&db.pools, dyn_clock.clone()));
    let settings = DetectorSettings::default();
    let outage = OutageDetector::new(
        windows.clone(),
        snapshot.clone(),
        ops.clone(),
        dyn_clock.clone(),
        &settings,
    );
    let slow = SlowDetector::new(windows.clone(), snapshot, ops, dyn_clock, &settings);
    Rig {
        db,
        _redis: redis,
        windows,
        clock,
        outage,
        slow,
        deployments,
    }
}

impl Rig {
    fn minute(&self) -> i64 {
        self.clock.0.load(Ordering::SeqCst).div_euclid(60)
    }

    async fn errors(&self, deployment: usize, count: u64) {
        self.windows
            .incr(
                WindowKind::Err5xx,
                &self.deployments[deployment].to_string(),
                self.minute(),
                count,
                count,
                None,
            )
            .await
            .unwrap();
    }

    async fn alerts(&self, alert_type: &str) -> Vec<Value> {
        sqlx::query_scalar!(
            r#"SELECT metadata AS "metadata!" FROM event_outbox
                WHERE kind = 'ops' AND metadata->>'alert_type' = $1 ORDER BY created_seq"#,
            alert_type
        )
        .fetch_all(&self.db.pool)
        .await
        .unwrap()
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn outage_alert_fires_once_per_window_at_5_and_10() {
    bounded(async {
        let rig = rig("detectors_outage", &[None]).await;
        rig.errors(0, 4).await;
        rig.outage.detect().await;
        assert!(rig.alerts("outage_alerts").await.is_empty());
        rig.errors(0, 1).await;
        for _ in 0..4 {
            rig.outage.detect().await;
        }
        let alerts = rig.alerts("outage_alerts").await;
        assert_eq!(alerts.len(), 1);
        assert_eq!(alerts[0]["level"], "medium");
        assert_eq!(alerts[0]["detail"]["errors"], 5);
        rig.errors(0, 5).await;
        for _ in 0..4 {
            rig.outage.detect().await;
        }
        let alerts = rig.alerts("outage_alerts").await;
        assert_eq!(alerts.len(), 2);
        assert_eq!(alerts[1]["level"], "high");
        rig.clock.0.fetch_add(60, Ordering::SeqCst);
        for _ in 0..4 {
            rig.outage.detect().await;
        }
        assert_eq!(rig.alerts("outage_alerts").await.len(), 3);
        rig.clock.0.fetch_add(120, Ordering::SeqCst);
        rig.outage.detect().await;
        assert_eq!(rig.alerts("outage_alerts").await.len(), 3);
        rig.db.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn region_outage_aggregates_deployments_and_dedups_per_window() {
    bounded(async {
        let rig = rig("detectors_region", &[Some("eu"), Some("eu"), Some("us")]).await;
        for deployment in 0..2 {
            rig.errors(deployment, 3).await;
        }
        rig.windows
            .incr(WindowKind::RegionErr, "openai:eu", rig.minute(), 6, 6, None)
            .await
            .unwrap();
        for _ in 0..3 {
            rig.outage.detect().await;
        }
        let regional = rig.alerts("region_outage_alerts").await;
        assert_eq!(regional.len(), 1);
        assert_eq!(regional[0]["detail"]["region"], "openai:eu");
        let mut listed: Vec<String> = regional[0]["detail"]["deployments"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect();
        listed.sort();
        let mut expected = vec![
            rig.deployments[0].to_string(),
            rig.deployments[1].to_string(),
        ];
        expected.sort();
        assert_eq!(listed, expected);
        assert!(rig.alerts("outage_alerts").await.is_empty());
        rig.db.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn slow_alert_reports_counts_and_the_slowest_never_a_prompt() {
    bounded(async {
        let rig = rig("detectors_slow", &[None]).await;
        let subject = rig.deployments[0].to_string();
        let closed = rig.minute() - 1;
        for ms in [3_100_u64, 4_200, 3_900] {
            rig.windows
                .incr(WindowKind::Slow, &subject, closed, 1, ms, None)
                .await
                .unwrap();
        }
        rig.slow.detect().await;
        rig.slow.detect().await;
        let alerts = rig.alerts("llm_too_slow").await;
        assert_eq!(alerts.len(), 1);
        assert_eq!(alerts[0]["level"], "low");
        assert_eq!(alerts[0]["detail"]["slow_requests"], 3);
        assert_eq!(alerts[0]["detail"]["max_ms"], 4_200);
        let keys: std::collections::BTreeSet<&str> = alerts[0]["detail"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            std::collections::BTreeSet::from(["deployment", "max_ms", "provider", "slow_requests"])
        );
        rig.db.close().await;
    })
    .await;
}
