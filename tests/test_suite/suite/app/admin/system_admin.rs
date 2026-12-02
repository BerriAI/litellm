//! System resources (plan P10 Task 22; design §8.11.8, §8.26.6, §8.13) over PostgreSQL: the
//! warnings and their acknowledgements, the instances and the KEK rotation. The in-process facts
//! (license, Redis, configuration) come from a probe the test sets.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::{SignedDuration, Timestamp};
use litellm_app::UlidGen;
use litellm_app::admin::failure::AdminFailure;
use litellm_app::admin::system::{
    AckKind, DependencyStatus, KekId, OpsSnapshot, SystemService, compute_warnings,
};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{InstanceId, UserId};
use litellm_infra_postgres::audit::PgAuditSink;
use litellm_infra_postgres::instances::PgInstanceRegistry;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::system_admin::PgSystemRepo;
use litellm_ports::clock::Clock;
use litellm_ports::config::RevisionVector;
use litellm_ports::ops::{InstanceHeartbeat, InstanceRegistry, Role as InstanceRole};
use litellm_ports::secrets::KekStore;
use litellm_ports::system_admin::{DefaultPartitionRows, SystemProbe};
use litellm_ports::tenancy::Actor;
use ulid::Ulid;

use crate::app::keys::{Fx, TestClock, fixture};
use crate::support::bounded;

const NOW_MS: i64 = 1_800_000_000_000;

fn now() -> Timestamp {
    Timestamp::from_millisecond(NOW_MS).unwrap()
}

fn snapshot() -> OpsSnapshot {
    OpsSnapshot {
        now: now(),
        license_expires_at: None,
        redis_degraded: false,
        kek_undistributed: vec![],
        default_partition_rows: vec![],
        dropped_request_logs: None,
        break_glass_enabled: false,
    }
}

fn kinds(s: &OpsSnapshot) -> Vec<&'static str> {
    compute_warnings(s).iter().map(|w| w.kind).collect()
}

#[test]
fn warnings_cover_each_documented_condition() {
    assert!(
        kinds(&snapshot()).is_empty(),
        "a healthy system warns of nothing"
    );
    let expiring = |days: i64| OpsSnapshot {
        license_expires_at: Some(now() + SignedDuration::from_hours(24 * days)),
        ..snapshot()
    };
    assert_eq!(kinds(&expiring(29)), ["license_expires_30d"]);
    assert_eq!(kinds(&expiring(6)), ["license_expires_7d"]);
    assert!(kinds(&expiring(31)).is_empty());
    assert_eq!(
        kinds(&OpsSnapshot {
            redis_degraded: true,
            ..snapshot()
        }),
        ["redis_degraded"]
    );
    assert_eq!(
        kinds(&OpsSnapshot {
            kek_undistributed: vec![KekId("kek-b".to_owned())],
            ..snapshot()
        }),
        ["kek_not_distributed"]
    );
    let partitions = vec![
        DefaultPartitionRows {
            table: "spend_events",
            rows: 3,
        },
        DefaultPartitionRows {
            table: "event_log",
            rows: 0,
        },
    ];
    assert_eq!(
        kinds(&OpsSnapshot {
            default_partition_rows: partitions,
            ..snapshot()
        }),
        ["default_partition_has_rows"]
    );
    assert_eq!(
        kinds(&OpsSnapshot {
            dropped_request_logs: Some(1),
            ..snapshot()
        }),
        ["request_logs_dropping"]
    );
    assert!(
        kinds(&OpsSnapshot {
            dropped_request_logs: Some(0),
            ..snapshot()
        })
        .is_empty()
    );
    assert_eq!(
        kinds(&OpsSnapshot {
            break_glass_enabled: true,
            ..snapshot()
        }),
        ["break_glass_enabled"]
    );
}

#[test]
fn warning_ids_are_stable_and_name_the_condition() {
    let a = compute_warnings(&OpsSnapshot {
        kek_undistributed: vec![KekId("kek-b".to_owned())],
        ..snapshot()
    });
    let b = compute_warnings(&OpsSnapshot {
        kek_undistributed: vec![KekId("kek-b".to_owned())],
        now: now() + SignedDuration::from_hours(5),
        ..snapshot()
    });
    let c = compute_warnings(&OpsSnapshot {
        kek_undistributed: vec![KekId("kek-c".to_owned())],
        ..snapshot()
    });
    assert_eq!(a[0].id, b[0].id);
    assert_ne!(a[0].id, c[0].id);
    assert!(a[0].id.starts_with("kek_not_distributed:"));
}

#[derive(Default)]
struct Facts {
    break_glass: AtomicBool,
    tested_dependencies: AtomicU32,
    tested_backends: AtomicU32,
    loaded: Mutex<Vec<KekId>>,
}

/// The facts of the instance, set by the test.
#[derive(Clone, Default)]
struct Probe(Arc<Facts>);

impl Probe {
    fn set_break_glass(&self, on: bool) {
        self.0.break_glass.store(on, Ordering::SeqCst);
    }

    fn counts(&self) -> (u32, u32) {
        (
            self.0.tested_dependencies.load(Ordering::SeqCst),
            self.0.tested_backends.load(Ordering::SeqCst),
        )
    }
}

impl SystemProbe for Probe {
    fn license_expires_at(&self) -> Option<Timestamp> {
        None
    }

    fn redis_degraded(&self) -> bool {
        false
    }

    fn break_glass_enabled(&self) -> bool {
        self.0.break_glass.load(Ordering::SeqCst)
    }

    fn dropped_request_logs(&self) -> Option<u64> {
        None
    }

    fn loaded_keks(&self) -> Vec<KekId> {
        self.0
            .loaded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn egress_ips(&self) -> Vec<String> {
        vec!["203.0.113.7".to_owned()]
    }

    fn dependencies(&self, test: bool) -> BoxFuture<'_, Vec<DependencyStatus>> {
        if test {
            self.0.tested_dependencies.fetch_add(1, Ordering::SeqCst);
        }
        Box::pin(async move {
            vec![DependencyStatus {
                name: "postgres",
                configured: true,
                reachable: test.then_some(true),
                latency_ms: None,
                error_class: None,
                basis: "configuration_only",
            }]
        })
    }

    fn secret_backends(&self, test: bool) -> BoxFuture<'_, Vec<DependencyStatus>> {
        if test {
            self.0.tested_backends.fetch_add(1, Ordering::SeqCst);
        }
        Box::pin(async move {
            vec![DependencyStatus {
                name: "vault",
                configured: true,
                reachable: test.then_some(true),
                latency_ms: None,
                error_class: None,
                basis: "configuration_only",
            }]
        })
    }

    fn heartbeat_ttl(&self) -> Duration {
        Duration::from_secs(60)
    }
}

type Service = SystemService<
    PgSystemRepo,
    PgKekStore,
    PgInstanceRegistry,
    Probe,
    PgAuditSink,
    TestClock,
    UlidGen,
>;

struct Rig {
    fx: Fx,
    probe: Probe,
    service: Service,
    kek: PgKekStore,
    instances: PgInstanceRegistry,
}

async fn rig(case: &str) -> Rig {
    let fx = fixture(case).await;
    let kek = PgKekStore::new(&fx.h.pools);
    kek.initialize(&KekId("kek-a".to_owned())).await.unwrap();
    let probe = Probe::default();
    *probe.0.loaded.lock().unwrap() = vec![KekId("kek-a".to_owned()), KekId("kek-b".to_owned())];
    let instances = PgInstanceRegistry::new(&fx.h.pools);
    let service = SystemService::new(
        PgSystemRepo::new(&fx.h.pools),
        PgKekStore::new(&fx.h.pools),
        PgInstanceRegistry::new(&fx.h.pools),
        probe.clone(),
        PgAuditSink::new(&fx.h.pools),
        fx.clock.clone(),
        UlidGen,
    );
    Rig {
        fx,
        probe,
        service,
        kek,
        instances,
    }
}

fn platform(user: UserId, role: Role) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![RoleGrant {
                role,
                scope: RoleScope::Platform,
            }],
        },
        audit_id: user.to_string(),
    }
}

async fn viewer(rig: &Rig) -> Actor {
    let user = rig
        .fx
        .h
        .user("pv@example.test", Some(Role::PlatformViewer))
        .await;
    platform(user, Role::PlatformViewer)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn ack_is_capped_at_30_days_and_expired_ack_reappears() {
    bounded(async {
        let rig = rig("system_ack_cap").await;
        rig.probe.set_break_glass(true);
        let root = &rig.fx.h.root;
        let id = rig.service.warnings(root).await.unwrap()[0].id.clone();
        let too_long = rig.fx.clock.now() + SignedDuration::from_hours(31 * 24);
        assert!(matches!(
            rig.service
                .acknowledge(root, &id, AckKind::Snooze, too_long)
                .await,
            Err(AdminFailure::Validation { .. })
        ));
        let past = rig.fx.clock.now() - SignedDuration::from_hours(1);
        assert!(matches!(
            rig.service
                .acknowledge(root, &id, AckKind::Ignore, past)
                .await,
            Err(AdminFailure::Validation { .. })
        ));
        let until = rig.fx.clock.now() + SignedDuration::from_hours(2);
        rig.service
            .acknowledge(root, &id, AckKind::Snooze, until)
            .await
            .unwrap();
        assert!(rig.service.warnings(root).await.unwrap().is_empty());
        rig.fx.clock.advance(SignedDuration::from_hours(3));
        assert_eq!(
            rig.service.warnings(root).await.unwrap()[0].id,
            id,
            "an expired acknowledgement lets the warning back"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn ack_is_per_warning_and_audited() {
    bounded(async {
        let rig = rig("system_ack_audit").await;
        rig.probe.set_break_glass(true);
        let root = &rig.fx.h.root;
        let id = rig.service.warnings(root).await.unwrap()[0].id.clone();
        let until = rig.fx.clock.now() + SignedDuration::from_hours(2);
        assert_eq!(
            rig.service
                .acknowledge(
                    root,
                    "break_glass_enabled:000000000000",
                    AckKind::Ignore,
                    until
                )
                .await,
            Err(AdminFailure::NotFound),
            "only a warning that holds now can be acknowledged"
        );
        rig.service
            .acknowledge(root, &id, AckKind::Ignore, until)
            .await
            .unwrap();
        let audited = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'system.warning_acknowledged'"#
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(audited, 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn dependency_and_secret_backend_tests_use_bootstrap_targets_only() {
    bounded(async {
        let rig = rig("system_tests_targets").await;
        let root = &rig.fx.h.root;
        let deps = rig.service.dependencies(root, true).await.unwrap();
        assert_eq!(deps[0].reachable, Some(true));
        let backends = rig.service.secret_backends(root, true).await.unwrap();
        assert_eq!(backends[0].name, "vault");
        assert_eq!(rig.probe.counts(), (1, 1));
        let status = rig.service.secret_backends(root, false).await.unwrap();
        assert_eq!(status[0].reachable, None, "a status read probes nothing");
        assert_eq!(rig.probe.counts(), (1, 1));
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn kek_post_requires_a_loaded_target_and_platform_admin() {
    bounded(async {
        let rig = rig("system_kek_post").await;
        let root = &rig.fx.h.root;
        assert!(matches!(
            rig.service
                .rotate_kek(root, KekId("kek-z".to_owned()))
                .await,
            Err(AdminFailure::Validation { .. })
        ));
        assert!(matches!(
            rig.service
                .rotate_kek(root, KekId("kek-a".to_owned()))
                .await,
            Err(AdminFailure::StateConflict { .. })
        ));
        assert_eq!(
            rig.service
                .rotate_kek(&viewer(&rig).await, KekId("kek-b".to_owned()))
                .await,
            Err(AdminFailure::Forbidden)
        );
        assert_eq!(
            rig.service
                .rotate_kek(&rig.fx.admin, KekId("kek-b".to_owned()))
                .await,
            Err(AdminFailure::Forbidden)
        );
        let state = rig
            .service
            .rotate_kek(root, KekId("kek-b".to_owned()))
            .await
            .unwrap();
        assert_eq!(state.target, Some(KekId("kek-b".to_owned())));
        assert_eq!(
            rig.kek.state().await.unwrap().phase.name(),
            "waiting_for_instances"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn kek_state_lists_each_instances_loaded_kek_ids() {
    bounded(async {
        let rig = rig("system_kek_state").await;
        let id = InstanceId::new(Ulid::new());
        rig.instances
            .register(&InstanceHeartbeat {
                instance: id,
                role: InstanceRole::All,
                binary_version: "test".to_owned(),
                schema_sha256: "0".repeat(64),
                kek_ids: BTreeSet::from([KekId("kek-a".to_owned())]),
                applied_revisions: RevisionVector::default(),
                ready: true,
                started_at: now(),
                last_seen_at: now(),
            })
            .await
            .unwrap();
        let view = rig.service.kek(&rig.fx.h.root).await.unwrap();
        assert_eq!(view.state.active, KekId("kek-a".to_owned()));
        assert_eq!(
            view.instances,
            vec![(id.to_string(), BTreeSet::from([KekId("kek-a".to_owned())]))]
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn platform_viewer_reads_but_cannot_ack_or_rotate() {
    bounded(async {
        let rig = rig("system_viewer").await;
        rig.probe.set_break_glass(true);
        let viewer = viewer(&rig).await;
        let id = rig.service.warnings(&viewer).await.unwrap()[0].id.clone();
        rig.service.instances(&viewer).await.unwrap();
        rig.service.dependencies(&viewer, false).await.unwrap();
        rig.service.kek(&viewer).await.unwrap();
        rig.service.job_runs(&viewer).await.unwrap();
        let until = rig.fx.clock.now() + SignedDuration::from_hours(1);
        assert_eq!(
            rig.service
                .acknowledge(&viewer, &id, AckKind::Snooze, until)
                .await,
            Err(AdminFailure::Forbidden)
        );
        assert_eq!(
            rig.service.dependencies(&viewer, true).await,
            Err(AdminFailure::Forbidden),
            "a probe that reaches out is a platform administrator's"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn org_admin_gets_403_on_every_system_route() {
    bounded(async {
        let rig = rig("system_org_admin").await;
        let oa = &rig.fx.admin;
        let until = rig.fx.clock.now() + SignedDuration::from_hours(1);
        assert_eq!(rig.service.warnings(oa).await, Err(AdminFailure::Forbidden));
        assert_eq!(
            rig.service
                .acknowledge(oa, "x", AckKind::Ignore, until)
                .await,
            Err(AdminFailure::Forbidden)
        );
        assert_eq!(
            rig.service.instances(oa).await,
            Err(AdminFailure::Forbidden)
        );
        assert_eq!(
            rig.service.dependencies(oa, false).await,
            Err(AdminFailure::Forbidden)
        );
        assert_eq!(
            rig.service.secret_backends(oa, true).await,
            Err(AdminFailure::Forbidden)
        );
        assert!(rig.service.kek(oa).await.is_err());
        assert_eq!(
            rig.service.rotate_kek(oa, KekId("kek-b".to_owned())).await,
            Err(AdminFailure::Forbidden)
        );
        assert_eq!(rig.service.job_runs(oa).await, Err(AdminFailure::Forbidden));
    })
    .await;
}

#[test]
fn drops_inside_the_window_above_the_threshold_raise_the_warning_and_zero_drops_none() {
    use litellm_app::admin::system::DropWindow;
    use std::time::{Duration, Instant};

    let start = Instant::now();
    let at = |secs: u64| start + Duration::from_secs(secs);
    let warnings = |dropped: u64| {
        kinds(&OpsSnapshot {
            dropped_request_logs: Some(dropped),
            ..snapshot()
        })
    };
    // Window of 60 s, threshold 2; the counter was 100 when the window object was made.
    let mut window = DropWindow::new(Duration::from_secs(60), 2, start, 100);
    assert!(
        warnings(window.observe(at(10), 100)).is_empty(),
        "zero drops: no warning"
    );
    assert!(
        warnings(window.observe(at(20), 102)).is_empty(),
        "two drops do not exceed a threshold of two"
    );
    assert_eq!(
        warnings(window.observe(at(30), 103)),
        ["request_logs_dropping"],
        "three drops in the window exceed it"
    );
    // The drops age out: after the window passes with no new ones, the warning is gone.
    assert!(window.observe(at(200), 103).eq(&0));
    assert!(warnings(window.observe(at(260), 103)).is_empty());
    // Drops that happened before the object existed never count.
    let mut late = DropWindow::new(Duration::from_secs(60), 0, at(300), 5_000);
    assert_eq!(late.observe(at(301), 5_000), 0);
    assert_eq!(late.observe(at(302), 5_001), 1);
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn default_partition_data_of_the_request_log_tables_is_visible_to_the_system_warning_input() {
    bounded(async {
        let rig = rig("system_default_partitions").await;
        let root = &rig.fx.h.root;
        assert!(
            rig.service.warnings(root).await.unwrap().is_empty(),
            "empty DEFAULT partitions warn of nothing"
        );
        // A day no partition covers lands in the DEFAULT partition of each table.
        sqlx::query!("INSERT INTO request_rollups (day, requests) VALUES (DATE '2099-01-01', 1)")
            .execute(&rig.fx.h.pool)
            .await
            .unwrap();
        sqlx::query!("INSERT INTO tool_call_rollups (day, calls) VALUES (DATE '2099-01-01', 1)")
            .execute(&rig.fx.h.pool)
            .await
            .unwrap();
        let warnings = rig.service.warnings(root).await.unwrap();
        let mut tables: Vec<&str> = warnings
            .iter()
            .filter(|w| w.kind == "default_partition_has_rows")
            .map(|w| {
                ["request_rollups", "tool_call_rollups"]
                    .into_iter()
                    .find(|table| w.message.contains(&format!("`{table}`")))
                    .unwrap_or("unexpected")
            })
            .collect();
        tables.sort_unstable();
        assert_eq!(tables, ["request_rollups", "tool_call_rollups"]);
    })
    .await;
}

mod secret_backend_probe {
    use std::collections::BTreeMap;
    use std::str::FromStr;
    use std::sync::Mutex;

    use litellm_app::admin::system::{SecretBackendTarget, probe_secret_backends};
    use litellm_domain::secret_ref::SecretRef;
    use litellm_ports::secrets::{SecretError, SecretProbe};

    /// A backend that answers per reference and records what it was asked.
    #[derive(Default)]
    struct FakeBackends {
        answers: BTreeMap<String, Result<(), SecretError>>,
        asked: Mutex<Vec<String>>,
    }

    impl SecretProbe for FakeBackends {
        async fn probe(&self, r: &SecretRef) -> Result<(), SecretError> {
            self.asked.lock().unwrap().push(r.to_string());
            self.answers
                .get(&r.to_string())
                .cloned()
                .unwrap_or(Err(SecretError::NotFound))
        }
    }

    const WORKING: &str = "secret://vault/kv/health#ok";
    const DENIED: &str = "secret://cyberark/acct/safe/health";
    const LEAKING: &str = "secret://aws-sm/health-canary";

    fn target(name: &'static str, canary: Option<&str>) -> SecretBackendTarget {
        SecretBackendTarget {
            name,
            canary: canary.map(|c| SecretRef::from_str(c).unwrap()),
        }
    }

    fn fake() -> FakeBackends {
        FakeBackends {
            answers: BTreeMap::from([
                (WORKING.to_owned(), Ok(())),
                (DENIED.to_owned(), Err(SecretError::Denied)),
                (
                    LEAKING.to_owned(),
                    Err(SecretError::Transport("RESOLVED-VALUE-424242".to_owned())),
                ),
            ]),
            asked: Mutex::default(),
        }
    }

    #[tokio::test]
    async fn a_backend_without_a_canary_reports_its_configuration_only_even_when_tested() {
        let backends = fake();
        let statuses = probe_secret_backends(&backends, &[target("gcp", None)], true).await;
        assert_eq!(statuses.len(), 1);
        let s = &statuses[0];
        assert_eq!(
            (
                s.name,
                s.configured,
                s.reachable,
                s.latency_ms,
                s.error_class,
                s.basis
            ),
            ("gcp", true, None, None, None, "configuration_only")
        );
        assert!(
            backends.asked.lock().unwrap().is_empty(),
            "nothing was asked of the backend"
        );
    }

    #[tokio::test]
    async fn a_working_canary_is_reachable_and_a_failing_one_names_only_its_class() {
        let backends = fake();
        let targets = [
            target("vault", Some(WORKING)),
            target("cyberark", Some(DENIED)),
            target("aws", Some(LEAKING)),
        ];
        let statuses = probe_secret_backends(&backends, &targets, true).await;
        let by_name = |name: &str| statuses.iter().find(|s| s.name == name).unwrap();
        let vault = by_name("vault");
        assert_eq!(
            (vault.reachable, vault.error_class, vault.basis),
            (Some(true), None, "canary")
        );
        assert!(vault.latency_ms.is_some());
        let cyberark = by_name("cyberark");
        assert_eq!(
            (cyberark.reachable, cyberark.error_class, cyberark.basis),
            (Some(false), Some("denied"), "canary")
        );
        let aws = by_name("aws");
        assert_eq!(
            (aws.reachable, aws.error_class),
            (Some(false), Some("transport"))
        );
        assert!(
            !format!("{statuses:?}").contains("RESOLVED-VALUE-424242"),
            "no backend text is part of the answer"
        );
        assert_eq!(
            backends.asked.lock().unwrap().len(),
            3,
            "each canary was asked once"
        );
    }

    #[tokio::test]
    async fn a_status_read_asks_no_backend_and_names_the_basis() {
        let backends = fake();
        let targets = [target("vault", Some(WORKING)), target("gcp", None)];
        let statuses = probe_secret_backends(&backends, &targets, false).await;
        assert!(backends.asked.lock().unwrap().is_empty());
        assert_eq!(
            statuses
                .iter()
                .map(|s| (s.name, s.reachable, s.basis))
                .collect::<Vec<_>>(),
            [
                ("vault", None, "canary"),
                ("gcp", None, "configuration_only")
            ]
        );
    }
}
