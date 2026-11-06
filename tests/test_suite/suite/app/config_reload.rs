use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use litellm_app::SystemClock;
use litellm_app::UlidGen;
use litellm_app::config::{
    InvalidationScope, ReloadConfig, ReloadError, ReloadOutcome, Reloader, ReloaderEvent,
    SnapshotHandle, StaleReason, SyncState,
};
use litellm_app::end_users::{EndUserCache, EndUserResolution};
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::cost::catalog::parse_document;
use litellm_domain::ids::{CatalogVersionId, OrgId};
use litellm_infra_catalog::embedded::EMBEDDED_PRICE_CATALOG;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::end_users::PgEndUserRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::revision::bump;
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_ports::catalog::{CatalogStore, CatalogStoreError, DocKind};
use litellm_ports::config::{
    ConfigNotification, ConfigScope, NOTIFY_CHANNEL, SnapshotSource, SubscriptionEvent,
};
use litellm_ports::end_users::{self, EndUserRow};
use litellm_test_suite::pg::{TestDb, terminate_own_backends, test_pool_sizes};
use litellm_test_suite::spans::SpanCapture;
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use sqlx::postgres::PgListener;
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use crate::support::{bounded, capture_logs, catalog_without, wait_for_lock_waiters};

type TestReloader = Reloader<PgSnapshotSource, PgCatalogStore, SystemClock>;

const DEADLINE: Duration = Duration::from_secs(120);
/// The `application_name` of the reload pools (the backends a case may terminate).
const RELOAD_POOLS: &str = "litellm-test-reload-pools";

struct Env {
    db: TestDb,
    pool: PgPool,
    pools: PgPools,
    source: PgSnapshotSource,
    catalog: PgCatalogStore,
    listen_name: String,
}

async fn env(case: &str) -> Env {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let cfg = PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: RELOAD_POOLS.to_owned(),
        close_timeout: Duration::from_secs(30),
    };
    let pools = PgPools::connect(&cfg).await.unwrap();
    let listen_name = format!("litellm-test-reload-listen-{}", Ulid::new());
    let source = PgSnapshotSource::new(&pools, SecretValue::new(db.url()), listen_name.clone());
    let catalog = PgCatalogStore::new(&pools, Arc::new(UlidGen));
    Env {
        db,
        pool,
        pools,
        source,
        catalog,
        listen_name,
    }
}

impl Env {
    fn reloader(&self, check_interval: Duration) -> (TestReloader, SnapshotHandle) {
        Reloader::new(
            self.source.clone(),
            self.catalog.clone(),
            SystemClock,
            ReloadConfig {
                check_interval,
                deadline: DEADLINE,
            },
        )
    }

    /// A reloader whose periodic check never fires during the test.
    fn reloader_without_check(&self) -> (TestReloader, SnapshotHandle) {
        self.reloader(Duration::from_secs(3600))
    }

    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    async fn insert_org(&self, name: &str) -> OrgId {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO organizations (id, name) VALUES ($1, $2)",
            to_uuid(id),
            name
        )
        .execute(&self.pool)
        .await
        .unwrap();
        OrgId::new(id)
    }

    /// Renames the organization and bumps its revision in one committed transaction.
    async fn rename_org(&self, org: OrgId, name: &str) -> u64 {
        let mut tx = self.pool.begin().await.unwrap();
        sqlx::query!(
            "UPDATE organizations SET name = $2 WHERE id = $1",
            to_uuid(org.ulid()),
            name
        )
        .execute(&mut *tx)
        .await
        .unwrap();
        let rev = bump(&mut tx, &ConfigScope::Org(org)).await.unwrap();
        tx.commit().await.unwrap();
        rev
    }

    async fn bump_global(&self) -> u64 {
        let mut tx = self.pool.begin().await.unwrap();
        let rev = bump(&mut tx, &ConfigScope::Global).await.unwrap();
        tx.commit().await.unwrap();
        rev
    }

    /// Stores `raw` as a catalog version; it becomes active only if none is.
    async fn upsert_catalog(&self, raw: &[u8]) -> CatalogVersionId {
        let doc = parse_document(raw).unwrap();
        self.catalog
            .upsert_embedded(DocKind::PriceCatalog, raw, &doc, &[])
            .await
            .unwrap()
            .id
    }

    /// Makes `to` the active catalog version and bumps the global revision, in one transaction.
    async fn activate_catalog(&self, to: CatalogVersionId) {
        let mut tx = self.pool.begin().await.unwrap();
        sqlx::query!("UPDATE catalog_versions SET is_active = false WHERE is_active")
            .execute(&mut *tx)
            .await
            .unwrap();
        sqlx::query!(
            "UPDATE catalog_versions SET is_active = true WHERE id = $1",
            to_uuid(to.ulid())
        )
        .execute(&mut *tx)
        .await
        .unwrap();
        bump(&mut tx, &ConfigScope::Global).await.unwrap();
        tx.commit().await.unwrap();
    }

    async fn terminate_listener(&self) -> usize {
        sqlx::query_scalar!(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity \
             WHERE datname = current_database() AND application_name = $1",
            self.listen_name
        )
        .fetch_all(&self.pool)
        .await
        .unwrap()
        .len()
    }

    async fn db_revisions(&self) -> litellm_ports::config::RevisionVector {
        self.source.read_revisions().await.unwrap()
    }

    /// The test's own LISTEN connection, used to feed real notifications to `handle`.
    async fn feed(&self) -> Feed {
        let mut listener = PgListener::connect(&self.db.url()).await.unwrap();
        listener.listen(NOTIFY_CHANNEL).await.unwrap();
        Feed { listener }
    }
}

struct Feed {
    listener: PgListener,
}

impl Feed {
    async fn next(&mut self) -> SubscriptionEvent {
        let msg = tokio::time::timeout(Duration::from_secs(5), self.listener.recv())
            .await
            .unwrap()
            .unwrap();
        SubscriptionEvent::Notification(ConfigNotification::from_payload(msg.payload()).unwrap())
    }
}

fn org_name(handle: &SnapshotHandle, org: OrgId) -> Option<String> {
    handle.load().orgs.get(&org).map(|c| c.org.name.clone())
}

async fn wait_for_name(handle: &SnapshotHandle, org: OrgId, name: &str) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while org_name(handle, org).as_deref() != Some(name) {
        assert!(
            tokio::time::Instant::now() < deadline,
            "snapshot never showed org name {name}: {:?}",
            org_name(handle, org)
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

async fn recv_event(rx: &mut broadcast::Receiver<ReloaderEvent>) -> ReloaderEvent {
    tokio::time::timeout(Duration::from_secs(5), rx.recv())
        .await
        .unwrap()
        .unwrap()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn revision_increment_and_rollback_converge() {
    bounded(async {
        let e = env("reload_converge").await;
        let a = e.insert_org("a").await;
        let (mut reloader, handle) = e.reloader_without_check();
        reloader.start().await.unwrap();
        let token = CancellationToken::new();
        let task = tokio::spawn(reloader.run(token.clone()));

        let rev = e.rename_org(a, "committed").await;
        wait_for_name(&handle, a, "committed").await;
        assert_eq!(handle.load().revisions.orgs[&a], rev);

        let mut tx = e.pool.begin().await.unwrap();
        sqlx::query!(
            "UPDATE organizations SET name = 'rolled-back' WHERE id = $1",
            to_uuid(a.ulid())
        )
        .execute(&mut *tx)
        .await
        .unwrap();
        bump(&mut tx, &ConfigScope::Org(a)).await.unwrap();
        tx.rollback().await.unwrap();

        let final_rev = e.rename_org(a, "final").await;
        wait_for_name(&handle, a, "final").await;
        let snap = handle.load();
        assert_eq!(final_rev, rev + 1, "the rolled-back bump must not advance");
        assert_eq!(snap.revisions.orgs[&a], final_rev);
        assert_eq!(snap.revisions, e.db_revisions().await);

        token.cancel();
        task.await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test(flavor = "current_thread")]
#[serial_test::serial(pg_heavy)]
async fn listen_reconnect_resubscribes_then_full_reloads() {
    bounded(async {
        let e = env("reload_reconnect").await;
        let a = e.insert_org("a").await;
        let (mut reloader, handle) = e.reloader_without_check();
        reloader.start().await.unwrap();
        let mut rx = reloader.events();
        let mut inval = handle.subscribe_invalidations();
        inval.mark_unchanged();

        let observer = handle.clone();
        let collector = tokio::spawn(async move {
            let mut seen = Vec::new();
            let mut at_lost = None;
            loop {
                let ev = recv_event(&mut rx).await;
                if ev == ReloaderEvent::Lost {
                    at_lost = Some((
                        observer.sync_state(),
                        observer.is_admissible(jiff::Timestamp::now(), DEADLINE),
                    ));
                }
                let done = matches!(ev, ReloaderEvent::FullLoaded(_));
                seen.push(ev);
                if done {
                    return (seen, at_lost);
                }
            }
        });

        assert_eq!(e.terminate_listener().await, 1);
        let rev = e.rename_org(a, "while-disconnected").await;
        let outcome = reloader.handle(SubscriptionEvent::Lost).await.unwrap();
        assert_eq!(outcome, ReloadOutcome::Full);

        let (seen, at_lost) = collector.await.unwrap();
        let snap = handle.load();
        assert_eq!(
            seen,
            vec![
                ReloaderEvent::Lost,
                ReloaderEvent::Subscribed,
                ReloaderEvent::FullLoaded(snap.revisions.clone())
            ]
        );
        let (state, admissible) = at_lost.unwrap();
        assert!(matches!(
            state,
            SyncState::Stale {
                reason: StaleReason::ListenLost,
                ..
            }
        ));
        assert!(!admissible);

        assert_eq!(org_name(&handle, a).as_deref(), Some("while-disconnected"));
        assert_eq!(snap.revisions.orgs[&a], rev);
        assert_eq!(snap.revisions, e.db_revisions().await);
        assert!(matches!(handle.sync_state(), SyncState::Synced { .. }));
        assert!(handle.is_admissible(jiff::Timestamp::now(), DEADLINE));
        let inv = inval.borrow().clone();
        assert_eq!(inv.scope, InvalidationScope::All);
        assert_eq!(inv.generation, snap.generation);

        drop(reloader);
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn run_loop_reports_lost_when_listener_is_terminated() {
    bounded(async {
        let e = env("reload_run_lost").await;
        let (mut reloader, _handle) = e.reloader_without_check();
        reloader.start().await.unwrap();
        let mut rx = reloader.events();
        let token = CancellationToken::new();
        let task = tokio::spawn(reloader.run(token.clone()));

        assert_eq!(e.terminate_listener().await, 1);
        assert_eq!(recv_event(&mut rx).await, ReloaderEvent::Lost);
        assert_eq!(recv_event(&mut rx).await, ReloaderEvent::Subscribed);
        assert!(matches!(
            recv_event(&mut rx).await,
            ReloaderEvent::FullLoaded(_)
        ));

        token.cancel();
        task.await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn startup_steps_are_ordered_and_guarded() {
    bounded(async {
        let e = env("reload_startup_steps").await;
        let a = e.insert_org("a").await;
        let (mut reloader, handle) = e.reloader_without_check();
        assert_eq!(handle.sync_state(), SyncState::Starting);
        assert!(matches!(
            reloader.load_initial().await,
            Err(litellm_app::config::ReloadError::NotSubscribed)
        ));
        assert!(matches!(
            reloader.drain_backlog().await,
            Err(litellm_app::config::ReloadError::NotSubscribed)
        ));
        assert_eq!(handle.sync_state(), SyncState::Starting);

        reloader.subscribe().await.unwrap();
        reloader.load_initial().await.unwrap();
        assert!(matches!(handle.sync_state(), SyncState::Synced { .. }));
        e.rename_org(a, "after-initial").await;
        assert_eq!(reloader.drain_backlog().await.unwrap(), ReloadOutcome::Full);
        assert_eq!(org_name(&handle, a).as_deref(), Some("after-initial"));
        assert_eq!(
            reloader.drain_backlog().await.unwrap(),
            ReloadOutcome::Ignored
        );
        drop(reloader);
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn change_committed_right_after_resubscribe_is_never_missed() {
    bounded(async {
        let e = env("reload_after_resubscribe").await;
        let a = e.insert_org("a").await;
        let (mut reloader, handle) = e.reloader_without_check();
        reloader.start().await.unwrap();
        let token = CancellationToken::new();
        let events = reloader.events();
        let task = tokio::spawn(reloader.run(token.clone()));

        for round in 0..20 {
            let mut rx = events.resubscribe();
            assert_eq!(e.terminate_listener().await, 1, "round {round}");
            loop {
                if recv_event(&mut rx).await == ReloaderEvent::Subscribed {
                    break;
                }
            }
            let name = format!("round-{round}");
            e.rename_org(a, &name).await;
            wait_for_name(&handle, a, &name).await;
            loop {
                if matches!(recv_event(&mut rx).await, ReloaderEvent::FullLoaded(_)) {
                    break;
                }
            }
        }
        assert_eq!(handle.load().revisions, e.db_revisions().await);

        token.cancel();
        task.await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn partial_reload_does_not_skip_other_orgs() {
    bounded(async {
        let e = env("reload_partial_skips").await;
        let a = e.insert_org("a").await;
        let b = e.insert_org("b").await;
        let (mut reloader, handle) = e.reloader_without_check();
        reloader.start().await.unwrap();
        let mut feed = e.feed().await;

        e.rename_org(b, "b-changed").await;
        let _unfed_b = feed.next().await;
        e.rename_org(a, "a-changed").await;
        let for_a = feed.next().await;

        assert_eq!(reloader.handle(for_a).await.unwrap(), ReloadOutcome::Full);
        assert_eq!(org_name(&handle, a).as_deref(), Some("a-changed"));
        assert_eq!(org_name(&handle, b).as_deref(), Some("b-changed"));
        let db = e.db_revisions().await;
        assert_eq!(handle.load().revisions.orgs[&b], db.orgs[&b]);
        assert_eq!(handle.load().revisions, db);
        drop(reloader);
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn consecutive_org_notification_reloads_only_that_org() {
    bounded(async {
        let e = env("reload_partial_only").await;
        let a = e.insert_org("a").await;
        let b = e.insert_org("b").await;
        let (mut reloader, handle) = e.reloader_without_check();
        reloader.start().await.unwrap();
        let mut feed = e.feed().await;
        let mut inval = handle.subscribe_invalidations();
        inval.mark_unchanged();
        let b_before = Arc::clone(&handle.load().orgs[&b]);
        let global_before = Arc::clone(&handle.load().global);
        let generation_before = handle.load().generation;

        let (logs, _guard) = capture_logs();
        e.rename_org(a, "a-changed").await;
        let n = feed.next().await;
        assert_eq!(
            reloader.handle(n).await.unwrap(),
            ReloadOutcome::Partial(BTreeSet::from([a]))
        );
        assert!(
            logs.text().contains("organization configuration reloaded"),
            "{}",
            logs.text()
        );

        let snap = handle.load();
        assert_eq!(org_name(&handle, a).as_deref(), Some("a-changed"));
        assert!(Arc::ptr_eq(&snap.orgs[&b], &b_before));
        assert!(Arc::ptr_eq(&snap.global, &global_before));
        assert_eq!(snap.generation, generation_before + 1);
        assert_eq!(snap.revisions, e.db_revisions().await);
        let inv = inval.borrow().clone();
        assert_eq!(inv.scope, InvalidationScope::Orgs(BTreeSet::from([a])));
        assert_eq!(inv.generation, snap.generation);
        drop(reloader);
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn gap_or_global_notification_triggers_full_reload() {
    bounded(async {
        let e = env("reload_gap_global").await;
        let a = e.insert_org("a").await;
        let (mut reloader, handle) = e.reloader_without_check();
        reloader.start().await.unwrap();
        let mut feed = e.feed().await;

        e.rename_org(a, "first").await;
        let _skipped = feed.next().await;
        e.rename_org(a, "second").await;
        let gap = feed.next().await;
        assert_eq!(
            gap,
            SubscriptionEvent::Notification(ConfigNotification {
                scope: ConfigScope::Org(a),
                revision: 2
            })
        );
        assert_eq!(reloader.handle(gap).await.unwrap(), ReloadOutcome::Full);
        assert_eq!(handle.load().revisions.orgs[&a], 2);

        let global_rev = e.bump_global().await;
        let global = feed.next().await;
        assert_eq!(
            global,
            SubscriptionEvent::Notification(ConfigNotification {
                scope: ConfigScope::Global,
                revision: global_rev
            })
        );
        assert_eq!(handle.load().revisions.global + 1, global_rev);
        assert_eq!(reloader.handle(global).await.unwrap(), ReloadOutcome::Full);
        assert_eq!(handle.load().revisions, e.db_revisions().await);
        drop(reloader);
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn failed_reload_does_not_advance_applied_revision() {
    bounded(async {
        let e = env("reload_failed").await;
        let a = e.insert_org("a").await;
        let (mut reloader, handle) = e.reloader_without_check();
        reloader.start().await.unwrap();
        let mut feed = e.feed().await;
        let mut rx = reloader.events();
        let before = handle.load();

        let mut tx = e.pool.begin().await.unwrap();
        sqlx::query!(
            "UPDATE organizations SET limit_policy = '{\"budget\":{\"hard_limt\":1}}'::jsonb \
             WHERE id = $1",
            to_uuid(a.ulid())
        )
        .execute(&mut *tx)
        .await
        .unwrap();
        bump(&mut tx, &ConfigScope::Org(a)).await.unwrap();
        tx.commit().await.unwrap();
        let bad = feed.next().await;
        assert!(reloader.handle(bad).await.is_err());

        let after = handle.load();
        assert_eq!(after.revisions, before.revisions);
        assert_eq!(after.generation, before.generation);
        assert!(matches!(
            handle.sync_state(),
            SyncState::Stale {
                reason: StaleReason::ReloadFailed(_),
                ..
            }
        ));
        assert!(!handle.is_admissible(jiff::Timestamp::now(), DEADLINE));
        assert!(matches!(
            recv_event(&mut rx).await,
            ReloaderEvent::ReloadFailed(_)
        ));

        let mut tx = e.pool.begin().await.unwrap();
        sqlx::query!(
            "UPDATE organizations SET limit_policy = NULL WHERE id = $1",
            to_uuid(a.ulid())
        )
        .execute(&mut *tx)
        .await
        .unwrap();
        let fixed = bump(&mut tx, &ConfigScope::Org(a)).await.unwrap();
        tx.commit().await.unwrap();
        let good = feed.next().await;
        assert_eq!(reloader.handle(good).await.unwrap(), ReloadOutcome::Full);
        assert_eq!(handle.load().revisions.orgs[&a], fixed);
        assert!(matches!(handle.sync_state(), SyncState::Synced { .. }));
        drop(reloader);
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn periodic_check_recovers_a_lost_notification() {
    bounded(async {
        let e = env("reload_periodic").await;
        let a = e.insert_org("a").await;
        let (mut reloader, handle) = e.reloader_without_check();
        // Before the subscription exists there is nothing to compare against; the state is
        // not marked stale for it.
        assert_eq!(
            reloader.periodic_check().await.unwrap_err(),
            ReloadError::NotSubscribed
        );
        assert_eq!(handle.sync_state(), SyncState::Starting);
        reloader.start().await.unwrap();

        let (logs, _guard) = capture_logs();
        e.rename_org(a, "unannounced").await;
        assert_eq!(
            reloader.periodic_check().await.unwrap(),
            ReloadOutcome::Full
        );
        assert_eq!(org_name(&handle, a).as_deref(), Some("unannounced"));
        assert!(
            logs.text().contains("configuration fully reloaded"),
            "{}",
            logs.text()
        );

        let SyncState::Synced {
            confirmed_at: first,
        } = handle.sync_state()
        else {
            panic!("expected Synced after the reload");
        };
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(
            reloader.periodic_check().await.unwrap(),
            ReloadOutcome::Ignored
        );
        let SyncState::Synced {
            confirmed_at: second,
        } = handle.sync_state()
        else {
            panic!("expected Synced after an unchanged check");
        };
        assert!(second > first);
        drop(reloader);
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn startup_load_converges_under_concurrent_updates() {
    bounded(async {
        let e = env("reload_concurrent_startup").await;
        let a = e.insert_org("a").await;
        let b = e.insert_org("b").await;
        let (mut reloader, handle) = e.reloader_without_check();

        let writer = async {
            for i in 0..50 {
                let org = if i % 2 == 0 { a } else { b };
                e.rename_org(org, &format!("update-{i}")).await;
            }
        };
        let (started, ()) = tokio::join!(reloader.start(), writer);
        started.unwrap();

        let token = CancellationToken::new();
        let task = tokio::spawn(reloader.run(token.clone()));
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let db = e.db_revisions().await;
            if handle.load().revisions == db {
                assert_eq!(db.orgs[&a], 25);
                assert_eq!(db.orgs[&b], 25);
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "snapshot never converged"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(org_name(&handle, a).as_deref(), Some("update-48"));
        assert_eq!(org_name(&handle, b).as_deref(), Some("update-49"));

        token.cancel();
        task.await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn snapshot_carries_active_catalog_document() {
    bounded(async {
        let e = env("reload_catalog_carried").await;
        let active = e.upsert_catalog(EMBEDDED_PRICE_CATALOG).await;
        let (mut reloader, handle) = e.reloader_without_check();
        reloader.start().await.unwrap();

        let first = handle.load();
        let doc = first.catalog.clone().unwrap();
        let meta = first.global.active_catalog.clone().unwrap();
        assert_eq!(meta.id, active);
        assert_eq!(doc.content_sha256, meta.content_sha256);

        // The active id did not change: the reload must reuse the parsed document.
        e.bump_global().await;
        assert_eq!(
            reloader.periodic_check().await.unwrap(),
            ReloadOutcome::Full
        );
        let second = handle.load();
        assert!(second.generation > first.generation);
        assert!(Arc::ptr_eq(&doc, second.catalog.as_ref().unwrap()));

        drop(reloader);
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn reload_after_catalog_activation_loads_the_new_document() {
    bounded(async {
        let e = env("reload_catalog_activated").await;
        let v1 = e.upsert_catalog(EMBEDDED_PRICE_CATALOG).await;
        let (mut reloader, handle) = e.reloader_without_check();
        reloader.start().await.unwrap();
        let before = handle.load().catalog.clone().unwrap();
        assert!(before.entry("gpt-4o").is_some());

        // Real catalog minus one entry, activated the way a refresh would.
        let v2 = e.upsert_catalog(&catalog_without("gpt-4o")).await;
        assert_ne!(v1, v2);
        e.activate_catalog(v2).await;
        assert_eq!(
            reloader.periodic_check().await.unwrap(),
            ReloadOutcome::Full
        );

        let snap = handle.load();
        let after = snap.catalog.clone().unwrap();
        let meta = snap.global.active_catalog.clone().unwrap();
        assert_eq!(meta.id, v2);
        assert_eq!(after.content_sha256, meta.content_sha256);
        assert_ne!(after.content_sha256, before.content_sha256);
        assert!(after.entry("gpt-4o").is_none());
        assert!(after.entry("claude-haiku-4-5").is_some());
        assert!(matches!(handle.sync_state(), SyncState::Synced { .. }));

        drop(reloader);
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn catalog_load_failure_keeps_the_previous_snapshot_stale() {
    bounded(async {
        let e = env("reload_catalog_corrupt").await;
        let v1 = e.upsert_catalog(EMBEDDED_PRICE_CATALOG).await;
        let (mut reloader, handle) = e.reloader_without_check();
        reloader.start().await.unwrap();
        let before = handle.load();

        // A version whose recorded digest no longer matches its content, then activated.
        let v2 = e.upsert_catalog(&catalog_without("gpt-4o")).await;
        sqlx::query!(
            "UPDATE catalog_versions SET content_sha256 = repeat('0', 64) WHERE id = $1",
            to_uuid(v2.ulid())
        )
        .execute(&e.pool)
        .await
        .unwrap();
        e.activate_catalog(v2).await;

        let err = reloader.periodic_check().await.unwrap_err();
        assert!(
            matches!(
                &err,
                litellm_app::config::ReloadError::Catalog(CatalogStoreError::Corrupt(_))
            ),
            "{err}"
        );
        let after = handle.load();
        assert!(
            Arc::ptr_eq(&before, &after),
            "the previous snapshot stays published"
        );
        assert_eq!(after.global.active_catalog.as_ref().unwrap().id, v1);
        assert!(matches!(
            handle.sync_state(),
            SyncState::Stale {
                reason: StaleReason::ReloadFailed(_),
                ..
            }
        ));
        assert!(!handle.is_admissible(jiff::Timestamp::now(), DEADLINE));

        drop(reloader);
        e.close().await;
    })
    .await;
}

/// Resolves `u1` of the first team of `org` through `cache`.
async fn resolve_u1(
    cache: &EndUserCache<PgEndUserRepo>,
    handle: &SnapshotHandle,
    org: OrgId,
) -> EndUserRow {
    let snap = handle.load();
    let config = &snap.orgs[&org];
    let ids = RequestIdentities {
        header: None,
        body_user: Some("u1".to_owned()),
        anthropic_user_id: None,
        safety_identifier: None,
    };
    match cache
        .resolve(config, &config.teams[0], None, &ids)
        .await
        .unwrap()
    {
        EndUserResolution::Known(row) => Arc::unwrap_or_clone(row),
        EndUserResolution::None => panic!("u1 was not identified"),
    }
}

/// Resolves `u1` until the cache misses once more (one more `end_users.get` span than `seen`).
async fn wait_for_miss(
    cap: &SpanCapture,
    cache: &EndUserCache<PgEndUserRepo>,
    handle: &SnapshotHandle,
    org: OrgId,
    seen: usize,
) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        resolve_u1(cache, handle, org).await;
        if cap.closed("end_users.get").len() > seen {
            assert_eq!(cap.closed("end_users.get").len(), seen + 1);
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the end-user cache entry was never dropped"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// R5: an end-user notification evicts one EndUser cache entry and never reloads; configuration
/// notifications still reload; losing LISTEN clears the EndUser cache and reloads everything.
#[tokio::test(flavor = "current_thread")]
#[serial_test::serial(pg_heavy)]
async fn end_user_notify_does_not_reload() {
    bounded(async {
        let e = env("reload_end_user_notify").await;
        let a = e.insert_org("a").await;
        sqlx::query!(
            "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, 't')",
            to_uuid(Ulid::new()),
            to_uuid(a.ulid())
        )
        .execute(&e.pool)
        .await
        .unwrap();
        let (mut reloader, handle) = e.reloader_without_check();
        reloader.start().await.unwrap();
        let mut rx = reloader.events();
        let cache = Arc::new(EndUserCache::new(
            PgEndUserRepo::new(&e.pools, Arc::new(UlidGen)),
            Duration::from_secs(60),
            1_000,
        ));
        let token = CancellationToken::new();
        let follower = {
            let cache = Arc::clone(&cache);
            let feed = reloader.end_user_invalidations();
            let token = token.clone();
            tokio::spawn(async move { cache.follow(feed, token).await })
        };
        let task = tokio::spawn(reloader.run(token.clone()));
        let cap = SpanCapture::install();

        let created = resolve_u1(&cache, &handle, a).await;
        assert_eq!(cap.closed("end_users.get").len(), 1);
        assert_eq!(resolve_u1(&cache, &handle, a).await, created);
        assert_eq!(cap.closed("end_users.get").len(), 1, "cached");

        let generation = handle.load().generation;
        let mut inval = handle.subscribe_invalidations();
        inval.mark_unchanged();
        let payload = format!(r#"{{"org_id":"{a}","external_id":"u1"}}"#);
        sqlx::query!(
            "SELECT pg_notify($1, $2)",
            end_users::NOTIFY_CHANNEL,
            payload
        )
        .fetch_one(&e.pool)
        .await
        .unwrap();
        wait_for_miss(&cap, &cache, &handle, a, 1).await;
        assert_eq!(handle.load().generation, generation, "no reload");
        assert!(!inval.has_changed().unwrap(), "no snapshot invalidation");

        e.rename_org(a, "renamed").await;
        wait_for_name(&handle, a, "renamed").await;
        assert_eq!(handle.load().generation, generation + 1);
        assert_eq!(cap.closed("end_users.get").len(), 2, "still cached");

        assert_eq!(e.terminate_listener().await, 1);
        loop {
            if matches!(recv_event(&mut rx).await, ReloaderEvent::FullLoaded(_)) {
                break;
            }
        }
        assert!(handle.load().generation > generation + 1, "full reload");
        wait_for_miss(&cap, &cache, &handle, a, 2).await;

        drop(cap);
        token.cancel();
        task.await.unwrap();
        follower.await.unwrap();
        e.close().await;
    })
    .await;
}

/// The run loop's recovery (§8.12): a reload cut by a lost database connection marks the
/// snapshot stale and is retried after the initial backoff with a full reload (the
/// subscription is kept), which applies the change the failed reload missed.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn run_loop_retries_a_failed_reload_with_a_full_reload() {
    bounded(async {
        let e = env("reload_run_retries").await;
        let a = e.insert_org("a").await;
        let (mut reloader, handle) = e.reloader_without_check();
        reloader.start().await.unwrap();
        let mut rx = reloader.events();
        let token = CancellationToken::new();
        let task = tokio::spawn(reloader.run(token.clone()));

        // The organization reload reads `teams`; the rename does not write it.
        let mut holder = e.pool.begin().await.unwrap();
        sqlx::query!("LOCK TABLE teams IN ACCESS EXCLUSIVE MODE")
            .execute(&mut *holder)
            .await
            .unwrap();
        e.rename_org(a, "after-retry").await;
        wait_for_lock_waiters(&e.pool, 1).await;
        terminate_own_backends(&e.db, RELOAD_POOLS).await.unwrap();
        holder.rollback().await.unwrap();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while !matches!(
            handle.sync_state(),
            SyncState::Stale {
                reason: StaleReason::ReloadFailed(_),
                ..
            }
        ) {
            assert!(
                tokio::time::Instant::now() < deadline,
                "{:?}",
                handle.sync_state()
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        loop {
            let event = tokio::time::timeout(Duration::from_secs(10), rx.recv())
                .await
                .unwrap()
                .unwrap();
            if let ReloaderEvent::FullLoaded(_) = event {
                break;
            }
        }
        wait_for_name(&handle, a, "after-retry").await;
        assert!(matches!(handle.sync_state(), SyncState::Synced { .. }));
        token.cancel();
        task.await.unwrap();
        e.close().await;
    })
    .await;
}
