//! Alert writers on the data plane (plan Task 65, design §8.22.2): a cooldown alerts once per
//! opening the store hands to this instance.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_app::SystemClock;
use litellm_app::router::health::{Failure, HealthView, Outcome};
use litellm_domain::alerting::{AlertType, Level};
use litellm_domain::ids::ModelGroupId;
use litellm_domain::ids::{DeploymentId, OrgId};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::affinity::AffinityKey;
use litellm_domain::router::health::HealthState;
use litellm_domain::router::policy::RoutingPolicy;
use litellm_ports::alerting::{
    AlertWindows, AlertWriteError, OpsAlert, OpsAlertWriter, WindowCell, WindowError, WindowKind,
};
use litellm_ports::clock::Clock;
use litellm_ports::health::{
    BreakerScope, CooldownOpened, HealthError, HealthKey, HealthReport, HealthStore, MinuteUsage,
};
use ulid::Ulid;

use crate::app::router::fixture::World;

#[derive(Default)]
struct OpeningStore {
    opened: Mutex<Vec<CooldownOpened>>,
}

impl HealthStore for OpeningStore {
    fn snapshot<'a>(
        &'a self,
        keys: &'a [HealthKey],
    ) -> BoxFuture<'a, Result<Vec<HealthState>, HealthError>> {
        Box::pin(async move { Ok(vec![HealthState::Healthy; keys.len()]) })
    }

    fn report<'a>(
        &'a self,
        _batch: &'a [HealthReport],
    ) -> BoxFuture<'a, Result<Vec<CooldownOpened>, HealthError>> {
        Box::pin(async move {
            Ok(std::mem::take(
                &mut *self.opened.lock().unwrap_or_else(PoisonError::into_inner),
            ))
        })
    }

    fn usage<'a>(
        &'a self,
        keys: &'a [HealthKey],
    ) -> BoxFuture<'a, Result<Vec<MinuteUsage>, HealthError>> {
        Box::pin(async move { Ok(vec![MinuteUsage::default(); keys.len()]) })
    }

    fn try_probe<'a>(
        &'a self,
        _k: &'a HealthKey,
        _ttl: Duration,
    ) -> BoxFuture<'a, Result<bool, HealthError>> {
        Box::pin(async { Ok(false) })
    }

    fn affinity_get<'a>(
        &'a self,
        _key: &'a AffinityKey,
        _group: ModelGroupId,
    ) -> BoxFuture<'a, Result<Option<DeploymentId>, HealthError>> {
        Box::pin(async { Ok(None) })
    }

    fn affinity_set<'a>(
        &'a self,
        _key: &'a AffinityKey,
        _group: ModelGroupId,
        _deployment: DeploymentId,
        _ttl: Duration,
    ) -> BoxFuture<'a, Result<(), HealthError>> {
        Box::pin(async { Ok(()) })
    }
}

#[derive(Default)]
struct RecordingOps(Mutex<Vec<OpsAlert>>);

impl OpsAlertWriter for RecordingOps {
    fn emit<'a>(&'a self, a: &'a OpsAlert) -> BoxFuture<'a, Result<(), AlertWriteError>> {
        Box::pin(async move {
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(a.clone());
            Ok(())
        })
    }
}

fn key(org: Option<OrgId>) -> HealthKey {
    HealthKey {
        deployment: DeploymentId::new(Ulid::new()),
        captured: None,
        org,
    }
}

fn failure() -> Failure {
    Failure {
        status: 500,
        class: UpstreamErrorClass::Server,
        single: false,
        lone: false,
        allowed_fails: None,
        cooldown_ms: std::num::NonZeroU64::new(30_000).unwrap(),
    }
}

#[tokio::test]
async fn cooldown_alert_is_written_once_per_opening_with_its_scope() {
    let store = Arc::new(OpeningStore::default());
    let ops = Arc::new(RecordingOps::default());
    let clock: Arc<dyn Clock> = Arc::new(SystemClock);
    let view = HealthView::new(store.clone(), clock).with_cooldown_alerts(ops.clone());
    let total = key(None);
    view.record(&total, Outcome::Success { probe: false });
    view.flush().await;
    assert!(ops.0.lock().unwrap().is_empty());

    store.opened.lock().unwrap().push(CooldownOpened {
        key: total.clone(),
        scope: BreakerScope::Total,
        until_ms: 1_234,
    });
    view.record(
        &total,
        Outcome::Failure {
            failure: failure(),
            probe: false,
        },
    );
    view.flush().await;
    view.record(
        &total,
        Outcome::Failure {
            failure: failure(),
            probe: false,
        },
    );
    view.flush().await;
    {
        let alerts = ops.0.lock().unwrap();
        assert_eq!(alerts.len(), 1);
        assert_eq!(alerts[0].alert_type, AlertType::CooldownDeployment);
        assert_eq!(alerts[0].level, Level::Medium);
        assert_eq!(alerts[0].org, None);
        assert_eq!(alerts[0].detail["until_ms"], 1_234);
        assert_eq!(alerts[0].detail["deployment"], total.deployment.to_string());
        assert!(alerts[0].summary.contains(&total.deployment.to_string()));
    }

    let org = OrgId::new(Ulid::new());
    let scoped = key(Some(org));
    store.opened.lock().unwrap().push(CooldownOpened {
        key: scoped.clone(),
        scope: BreakerScope::Org(org),
        until_ms: 9_999,
    });
    view.record(
        &scoped,
        Outcome::Failure {
            failure: failure(),
            probe: false,
        },
    );
    view.flush().await;
    let alerts = ops.0.lock().unwrap();
    assert_eq!(alerts.len(), 2);
    assert_eq!(alerts[1].org, Some(org));
    assert_eq!(alerts[1].detail["scope"], "org");
    assert_ne!(alerts[0].summary, alerts[1].summary);
}

#[derive(Default)]
struct RecordingWindows(Mutex<Vec<(WindowKind, String, u64, u64)>>);

impl AlertWindows for RecordingWindows {
    fn incr<'a>(
        &'a self,
        kind: WindowKind,
        subject: &'a str,
        _minute: i64,
        count: u64,
        max: u64,
        _sample: Option<&'a str>,
    ) -> BoxFuture<'a, Result<(), WindowError>> {
        Box::pin(async move {
            self.0.lock().unwrap_or_else(PoisonError::into_inner).push((
                kind,
                subject.to_owned(),
                count,
                max,
            ));
            Ok(())
        })
    }

    fn read<'a>(
        &'a self,
        _kind: WindowKind,
        _subject: &'a str,
        _from: i64,
        _to: i64,
    ) -> BoxFuture<'a, Result<Vec<(i64, WindowCell)>, WindowError>> {
        Box::pin(async { Ok(Vec::new()) })
    }
}

fn status_failure(status: u16) -> Failure {
    Failure {
        status,
        ..failure()
    }
}

#[tokio::test]
async fn health_view_counts_server_errors_and_slow_attempts_into_the_windows() {
    let mut world = World::new();
    let group = world.group("g", RoutingPolicy::default());
    let deployment =
        world.deployment_with(group, "openai", |row| row.region = Some("eu".to_owned()));
    let snapshot = world.publish().await;
    let windows = Arc::new(RecordingWindows::default());
    let clock: Arc<dyn Clock> = Arc::new(SystemClock);
    let view = HealthView::new(Arc::new(OpeningStore::default()), clock).with_alert_windows(
        windows.clone(),
        snapshot,
        Duration::from_secs(10),
    );
    let k = HealthKey {
        deployment,
        captured: None,
        org: None,
    };
    for status in [500, 502, 408, 404, 429, 400] {
        view.record(
            &k,
            Outcome::Failure {
                failure: status_failure(status),
                probe: false,
            },
        );
    }
    view.record_latency(&k, Duration::from_secs(4));
    view.record_latency(&k, Duration::from_secs(12));
    view.record_latency(&k, Duration::from_secs(30));
    view.flush().await;
    let mut seen = windows.0.lock().unwrap().clone();
    seen.sort_by_key(|(kind, ..)| format!("{kind:?}"));
    assert_eq!(
        seen,
        [
            (WindowKind::Err5xx, deployment.to_string(), 3, 1),
            (WindowKind::RegionErr, "openai:eu".to_owned(), 3, 1),
            (WindowKind::Slow, deployment.to_string(), 2, 30_000),
        ]
    );
}

#[tokio::test]
async fn a_successful_probe_writes_one_resolved_alert_only_when_recovery_notices_are_on() {
    let org = OrgId::new(Ulid::new());
    let scoped = key(Some(org));
    for (enabled, expected) in [(false, 0), (true, 1)] {
        let store = Arc::new(OpeningStore::default());
        let ops = Arc::new(RecordingOps::default());
        let clock: Arc<dyn Clock> = Arc::new(SystemClock);
        let mut view = HealthView::new(store.clone(), clock).with_cooldown_alerts(ops.clone());
        if enabled {
            view = view.with_recovery_alerts();
        }
        view.record(&scoped, Outcome::Success { probe: false });
        view.flush().await;
        assert!(
            ops.0.lock().unwrap().is_empty(),
            "a plain success is no recovery"
        );
        view.record(
            &scoped,
            Outcome::Failure {
                failure: failure(),
                probe: true,
            },
        );
        view.flush().await;
        assert!(
            ops.0.lock().unwrap().is_empty(),
            "a probe that failed is no recovery"
        );
        view.record(&scoped, Outcome::Success { probe: true });
        view.flush().await;
        let alerts = ops.0.lock().unwrap();
        assert_eq!(alerts.len(), expected);
        if enabled {
            assert_eq!(alerts[0].alert_type, AlertType::CooldownDeployment);
            assert_eq!(alerts[0].level, Level::Low);
            assert_eq!(alerts[0].org, Some(org));
            assert_eq!(alerts[0].detail["resolved"], true);
            assert!(alerts[0].summary.contains(&scoped.deployment.to_string()));
        }
    }
}
