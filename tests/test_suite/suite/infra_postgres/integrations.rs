use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use litellm_domain::alerting::{AlertType, Level};
use litellm_domain::ids::{ApiKeyId, CredentialId, InstanceId, IntegrationId, OrgId, TeamId};
use litellm_domain::integrations::policy::ContentMode;
use litellm_domain::integrations::{
    EventBody, EventKind, IntegrationEvent, IntegrationKind, IntegrationScope,
};
use litellm_domain::resilience::{BreakerSnapshot, BreakerState};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::integrations::{PgIntegrations, PgOpsAlertWriter};
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::alerting::{OpsAlert, OpsAlertWriter};
use litellm_ports::clock::Clock;
use litellm_ports::integration::{
    ClaimedCursor, CursorError, CursorRepo, DlqEntry, DlqRepo, FailureRecord, Gap, GapReason,
    GapRepo, IntegrationRecord, IntegrationRepo, RepoError,
};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::TenantFixture;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sqlx::PgPool;
use tokio::task::JoinSet;
use ulid::Ulid;

use super::bounded;
use super::event_log::{t0, u, usage_event};
use crate::support::capture_logs;

struct Harness {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    repo: PgIntegrations,
}

async fn harness(case: &str) -> Harness {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-integrations".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let repo = PgIntegrations::new(&pools);
    Harness {
        _db: db,
        pool,
        pools,
        repo,
    }
}

impl Harness {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    async fn add(&self, name: &str) -> IntegrationId {
        let rec = record(name);
        self.repo.create(&rec).await.unwrap();
        rec.id
    }

    async fn set_due(&self, id: IntegrationId, at: Timestamp) {
        sqlx::query!(
            "UPDATE integration_cursors
                SET next_attempt_at = timestamptz 'epoch' + $2::bigint * interval '1 microsecond'
              WHERE integration_id = $1",
            to_uuid(id.ulid()),
            at.as_microsecond()
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    async fn set_state(&self, id: IntegrationId, state: &str) {
        sqlx::query!(
            "UPDATE integration_cursors SET state = $2 WHERE integration_id = $1",
            to_uuid(id.ulid()),
            state
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    async fn cursor(&self, id: IntegrationId) -> CursorRow {
        sqlx::query_as!(
            CursorRow,
            r#"SELECT cursor_seq, state, lease_epoch, consecutive_failures, breaker_state, last_error,
                      lease_until IS NOT NULL AS "leased!"
                 FROM integration_cursors WHERE integration_id = $1"#,
            to_uuid(id.ulid())
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    async fn claim(&self, slots: u32, at: Timestamp) -> Vec<ClaimedCursor> {
        self.repo
            .claim(InstanceId::new(Ulid::new()), slots, at)
            .await
            .unwrap()
    }

    async fn set_watermark(&self, high: i64) {
        sqlx::query!("UPDATE event_log_watermark SET high = $1", high)
            .execute(&self.pool)
            .await
            .unwrap();
    }

    async fn log_rows(&self, from: i64, to: i64) {
        sqlx::query!(
            "INSERT INTO event_log (seq, event_day, event_id, kind, metadata)
             SELECT s, current_date, gen_random_uuid(), 'ops', '{}'::jsonb FROM generate_series($1::bigint, $2::bigint) s",
            from,
            to
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }
}

struct CursorRow {
    cursor_seq: i64,
    state: String,
    lease_epoch: i64,
    consecutive_failures: i32,
    breaker_state: String,
    last_error: Option<String>,
    leased: bool,
}

fn record(name: &str) -> IntegrationRecord {
    IntegrationRecord {
        id: IntegrationId::new(Ulid::new()),
        kind: IntegrationKind::GenericApi,
        scope: IntegrationScope::Global,
        name: name.to_owned(),
        enabled: true,
        config: json!({"url": "https://hooks.example.test/ingest"}),
        credential_id: None,
        event_kinds: vec![],
        suppress_inherited: false,
        content: ContentMode::None,
        version: 1,
        created_by: "tests".to_owned(),
    }
}

fn base() -> Timestamp {
    Timestamp::now() + SignedDuration::from_secs(2)
}

fn plus(t: Timestamp, secs: i64) -> Timestamp {
    t + SignedDuration::from_secs(secs)
}

fn ids_of(claims: &[ClaimedCursor]) -> Vec<IntegrationId> {
    claims.iter().map(|c| c.integration_id).collect()
}

#[tokio::test]
async fn claim_gives_one_holder_per_destination() {
    bounded(async {
        let h = harness("integrations_one_holder").await;
        let mut all = BTreeSet::new();
        for n in 0..8 {
            all.insert(h.add(&format!("dest-{n}")).await);
        }
        let at = base();
        let mut tasks = JoinSet::new();
        for _ in 0..16 {
            let repo = h.repo.clone();
            tasks.spawn(async move {
                repo.claim(InstanceId::new(Ulid::new()), 100, at)
                    .await
                    .unwrap()
            });
        }
        let mut holders: BTreeMap<IntegrationId, Vec<u64>> = BTreeMap::new();
        while let Some(done) = tasks.join_next().await {
            for c in done.unwrap() {
                holders
                    .entry(c.integration_id)
                    .or_default()
                    .push(c.lease_epoch);
            }
        }
        assert_eq!(holders.keys().copied().collect::<BTreeSet<_>>(), all);
        for (id, epochs) in &holders {
            assert_eq!(epochs, &vec![1], "{id} has exactly one holder");
        }
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn expired_lease_is_reclaimable_with_higher_epoch() {
    bounded(async {
        let h = harness("integrations_expired_lease").await;
        let id = h.add("only").await;
        let at = base();
        let first = h.claim(1, at).await;
        assert_eq!(ids_of(&first), vec![id]);
        assert_eq!(first[0].lease_epoch, 1);
        assert!(h.claim(1, plus(at, 59)).await.is_empty(), "lease is live");

        let second = h.claim(1, plus(at, 61)).await;
        assert_eq!(ids_of(&second), vec![id]);
        assert_eq!(second[0].lease_epoch, 2);
        assert_eq!(h.cursor(id).await.lease_epoch, 2);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn renewed_lease_keeps_others_out_until_the_new_expiry() {
    bounded(async {
        let h = harness("integrations_renew").await;
        let id = h.add("only").await;
        let at = base();
        let held = h.claim(1, at).await.remove(0);
        h.repo.renew(&held, plus(at, 50)).await.unwrap();
        assert!(h.claim(1, plus(at, 109)).await.is_empty());
        let next = h.claim(1, plus(at, 111)).await;
        assert_eq!(ids_of(&next), vec![id]);

        let stale = h.repo.renew(&held, plus(at, 112)).await;
        assert_eq!(stale, Err(CursorError::LeaseLost));
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn advance_with_stale_epoch_is_lease_lost() {
    bounded(async {
        let h = harness("integrations_stale_advance").await;
        let id = h.add("only").await;
        let at = base();
        let old = h.claim(1, at).await.remove(0);
        let new = h.claim(1, plus(at, 61)).await.remove(0);

        let lost = h.repo.advance(&old, 7, BreakerSnapshot::default()).await;
        assert_eq!(lost, Err(CursorError::LeaseLost));
        let failed = h
            .repo
            .fail(
                &old,
                FailureRecord {
                    next_attempt_at: plus(at, 90),
                    breaker: BreakerSnapshot::default(),
                    error: "late".to_owned(),
                    pause: true,
                },
            )
            .await;
        assert_eq!(failed, Err(CursorError::LeaseLost));
        assert_eq!(h.repo.release(&old).await, Err(CursorError::LeaseLost));
        let row = h.cursor(id).await;
        assert_eq!((row.cursor_seq, row.state.as_str()), (0, "active"));
        assert!(row.leased, "the old holder did not release the new lease");

        h.repo
            .advance(&new, 7, BreakerSnapshot::default())
            .await
            .unwrap();
        assert_eq!(h.cursor(id).await.cursor_seq, 7);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn claim_respects_next_attempt_at_and_fair_order() {
    bounded(async {
        let h = harness("integrations_claim_order").await;
        let a = h.add("a").await;
        let b = h.add("b").await;
        let c = h.add("c").await;
        let at = base();
        h.set_due(a, plus(at, -30)).await;
        h.set_due(b, plus(at, -10)).await;
        h.set_due(c, plus(at, 60)).await;

        let first = h.claim(2, at).await;
        assert_eq!(ids_of(&first), vec![a, b], "oldest due first, c is not due");
        assert!(h.claim(5, at).await.is_empty());

        for held in &first {
            if held.integration_id == a {
                h.repo
                    .advance(held, 1, BreakerSnapshot::default())
                    .await
                    .unwrap();
            }
            h.repo.release(held).await.unwrap();
        }
        let next = h.claim(1, plus(at, 1)).await;
        assert_eq!(ids_of(&next), vec![b], "a went behind b after its advance");
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn new_integration_cursor_starts_at_current_watermark() {
    bounded(async {
        let h = harness("integrations_cursor_start").await;
        h.set_watermark(42).await;
        let id = h.add("late").await;
        assert_eq!(h.cursor(id).await.cursor_seq, 42);
        let claimed = h.claim(1, base()).await;
        assert_eq!(claimed[0].cursor_seq, 42);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn rewind_before_retention_is_refused() {
    bounded(async {
        let h = harness("integrations_rewind").await;
        h.set_watermark(10).await;
        h.log_rows(1, 10).await;
        let id = h.add("rewound").await;
        let old = h.claim(1, base()).await.remove(0);

        assert_eq!(h.repo.rewind(id, 11).await, Err(CursorError::AheadOfCursor));
        sqlx::query!("DELETE FROM event_log WHERE seq <= 3")
            .execute(&h.pool)
            .await
            .unwrap();
        assert_eq!(
            h.repo.rewind(id, 2).await,
            Err(CursorError::BeforeRetention { floor: 3 })
        );
        assert_eq!(
            h.cursor(id).await.cursor_seq,
            10,
            "a refused rewind moves nothing"
        );

        h.repo.rewind(id, 3).await.unwrap();
        let row = h.cursor(id).await;
        assert_eq!((row.cursor_seq, row.lease_epoch, row.leased), (3, 2, false));
        assert_eq!(
            h.repo.advance(&old, 10, BreakerSnapshot::default()).await,
            Err(CursorError::LeaseLost),
            "the holder from before the rewind is fenced"
        );

        sqlx::query!("DELETE FROM event_log")
            .execute(&h.pool)
            .await
            .unwrap();
        assert_eq!(
            h.repo.rewind(id, 2).await,
            Err(CursorError::BeforeRetention { floor: 10 }),
            "an emptied log retains nothing below the watermark"
        );
        let missing = IntegrationId::new(Ulid::new());
        assert_eq!(h.repo.rewind(missing, 0).await, Err(CursorError::NotFound));
        h.close().await;
    })
    .await;
}

fn usage_ie(seq: u64) -> IntegrationEvent {
    let ev = usage_event(seq, u(1), u(2), Some(u(3)));
    IntegrationEvent {
        schema_version: 1,
        seq,
        event_id: ev.event_id,
        kind: EventKind::Usage,
        org: Some(ev.org),
        team: Some(ev.team),
        key: ev.key,
        body: EventBody::Usage(Box::new(ev)),
        content: None,
    }
}

fn alert_ie(seq: u64) -> IntegrationEvent {
    IntegrationEvent {
        schema_version: 1,
        seq,
        event_id: litellm_domain::ids::EventId::new(u(500 + seq)),
        kind: EventKind::Alert,
        org: Some(OrgId::new(u(1))),
        team: None,
        key: None,
        body: EventBody::Other(json!({"alert_type": "llm_exceptions", "n": 3})),
        content: None,
    }
}

fn parked_at() -> Timestamp {
    "2026-03-10T10:30:00.123456Z".parse().unwrap()
}

fn parked(event: IntegrationEvent, reason: &str, attempts: u32) -> DlqEntry {
    DlqEntry {
        event,
        reason: reason.to_owned(),
        attempts,
        parked_at: parked_at(),
        had_content: false,
    }
}

#[tokio::test]
async fn dlq_push_replay_discard_roundtrip() {
    bounded(async {
        let h = harness("integrations_dlq").await;
        let id = h.add("dlq").await;
        let usage = parked(usage_ie(5), "bad request", 3);
        let alert = DlqEntry {
            had_content: true,
            ..parked(alert_ie(9), "payload too large", 1)
        };
        h.repo.push(id, &alert).await.unwrap();
        h.repo.push(id, &usage).await.unwrap();

        assert_eq!(
            DlqRepo::list(&h.repo, id, 10).await.unwrap(),
            vec![usage.clone(), alert.clone()],
            "seq order, stored copy equals the parked event"
        );
        assert_eq!(
            DlqRepo::list(&h.repo, id, 1).await.unwrap(),
            vec![usage.clone()]
        );

        let replayed = h.repo.replay(id, 5).await.unwrap();
        assert_eq!(
            replayed,
            DlqEntry {
                attempts: 0,
                ..usage.clone()
            }
        );
        assert_eq!(DlqRepo::list(&h.repo, id, 1).await.unwrap()[0].attempts, 0);

        h.repo.discard(id, 5).await.unwrap();
        assert_eq!(
            DlqRepo::list(&h.repo, id, 10).await.unwrap(),
            vec![alert.clone()]
        );
        assert_eq!(h.repo.discard(id, 5).await, Err(RepoError::NotFound));
        assert_eq!(h.repo.replay(id, 5).await, Err(RepoError::NotFound));

        h.repo
            .push(
                id,
                &DlqEntry {
                    reason: "again".to_owned(),
                    ..alert
                },
            )
            .await
            .unwrap();
        let listed = DlqRepo::list(&h.repo, id, 10).await.unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].reason, "again");
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn dlq_row_keeps_a_copy_of_the_event_for_replay_after_retention() {
    bounded(async {
        let h = harness("integrations_dlq_retention").await;
        h.set_watermark(5).await;
        h.log_rows(1, 5).await;
        let id = h.add("dlq").await;
        let entry = parked(usage_ie(5), "bad request", 2);
        h.repo.push(id, &entry).await.unwrap();

        sqlx::query!("DELETE FROM event_log")
            .execute(&h.pool)
            .await
            .unwrap();
        let left = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_log"#)
            .fetch_one(&h.pool)
            .await
            .unwrap();
        assert_eq!(left, 0);

        let replayed = h.repo.replay(id, 5).await.unwrap();
        assert_eq!(replayed.event, entry.event);
        assert!(replayed.event.content.is_none());
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn paused_and_misconfigured_are_never_claimed() {
    bounded(async {
        let h = harness("integrations_not_claimable").await;
        let paused = h.add("paused").await;
        let broken = h.add("broken").await;
        let fine = h.add("fine").await;
        let deferred = h.add("deferred").await;
        let mut rec = h.repo.by_id(paused).await.unwrap().unwrap();
        rec.enabled = false;
        h.repo.update(&rec).await.unwrap();
        h.set_state(deferred, "deferred_unlicensed").await;

        let at = base();
        let first = h.claim(10, at).await;
        assert_eq!(
            ids_of(&first).into_iter().collect::<BTreeSet<_>>(),
            BTreeSet::from([broken, fine, deferred]),
            "paused is skipped, deferred_unlicensed is claimable"
        );
        let held_broken = first.iter().find(|c| c.integration_id == broken).unwrap();
        h.repo
            .fail(
                held_broken,
                FailureRecord {
                    next_attempt_at: at,
                    breaker: BreakerSnapshot::default(),
                    error: "bad config".to_owned(),
                    pause: true,
                },
            )
            .await
            .unwrap();
        let row = h.cursor(broken).await;
        assert_eq!(row.state, "misconfigured");
        assert_eq!(row.last_error.as_deref(), Some("bad config"));
        for held in &first {
            h.repo.release(held).await.unwrap();
        }

        let second = h.claim(10, plus(at, 1)).await;
        assert_eq!(
            ids_of(&second).into_iter().collect::<BTreeSet<_>>(),
            BTreeSet::from([fine, deferred])
        );

        h.repo.resume(broken, plus(at, 1)).await.unwrap();
        let row = h.cursor(broken).await;
        assert_eq!((row.state.as_str(), row.last_error), ("active", None));
        assert_eq!(ids_of(&h.claim(10, plus(at, 2)).await), vec![broken]);

        let mut rec = h.repo.by_id(paused).await.unwrap().unwrap();
        rec.enabled = true;
        h.repo.update(&rec).await.unwrap();
        assert_eq!(ids_of(&h.claim(10, plus(at, 3)).await), vec![paused]);

        let ghost = IntegrationId::new(Ulid::new());
        assert_eq!(h.repo.resume(ghost, at).await, Err(CursorError::NotFound));
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn breaker_snapshot_round_trips_through_fail_claim_and_advance() {
    bounded(async {
        let h = harness("integrations_breaker").await;
        let id = h.add("breaker").await;
        let at = base();
        let held = h.claim(1, at).await.remove(0);
        let open = BreakerSnapshot {
            state: BreakerState::Open,
            consecutive_failures: 10,
            window_start: plus(at, -5),
            window_total: 12,
            window_failed: 11,
            open_until: Some(plus(at, 60)),
        };
        h.repo
            .fail(
                &held,
                FailureRecord {
                    next_attempt_at: plus(at, 60),
                    breaker: open,
                    error: "x".repeat(600),
                    pause: false,
                },
            )
            .await
            .unwrap();
        let row = h.cursor(id).await;
        assert_eq!(
            (row.consecutive_failures, row.breaker_state.as_str()),
            (10, "open")
        );
        assert_eq!(
            row.state, "active",
            "a retryable failure keeps the cursor active"
        );
        assert_eq!(row.last_error.map(|e| e.len()), Some(512));
        h.repo.release(&held).await.unwrap();

        assert!(
            h.claim(1, plus(at, 59)).await.is_empty(),
            "the open breaker waits"
        );
        let probe = h.claim(1, plus(at, 60)).await.remove(0);
        assert_eq!(probe.breaker, open);

        h.repo
            .advance(&probe, 3, BreakerSnapshot::default())
            .await
            .unwrap();
        let row = h.cursor(id).await;
        assert_eq!((row.cursor_seq, row.consecutive_failures), (3, 0));
        assert_eq!(
            (row.breaker_state.as_str(), row.last_error),
            ("closed", None)
        );
        h.repo.release(&probe).await.unwrap();
        let closed = h.claim(1, plus(at, 61)).await.remove(0);
        assert_eq!(closed.breaker, BreakerSnapshot::default());
        assert_eq!(closed.cursor_seq, 3);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn integration_crud_roundtrips_every_scope() {
    bounded(async {
        let h = harness("integrations_crud").await;
        let ids = TenantFixture::insert_org_team_key(&h.pool).await.unwrap();
        let (org, team, key) = (
            OrgId::new(ids.org),
            TeamId::new(ids.team),
            ApiKeyId::new(ids.key),
        );
        let scopes = [
            IntegrationScope::Global,
            IntegrationScope::Org(org),
            IntegrationScope::Team { org, team },
            IntegrationScope::Key { org, team, key },
        ];
        let mut created = Vec::new();
        for (i, scope) in scopes.into_iter().enumerate() {
            let rec = IntegrationRecord {
                scope,
                event_kinds: vec![EventKind::Usage, EventKind::Ops],
                content: ContentMode::Redacted,
                suppress_inherited: true,
                ..record(&format!("n{i}"))
            };
            h.repo.create(&rec).await.unwrap();
            assert_eq!(h.repo.by_id(rec.id).await.unwrap(), Some(rec.clone()));
            created.push(rec);
        }
        assert_eq!(IntegrationRepo::list(&h.repo).await.unwrap().len(), 4);

        let taken_global = IntegrationRecord {
            name: "n0".to_owned(),
            ..record("x")
        };
        assert_eq!(h.repo.create(&taken_global).await, Err(RepoError::Conflict));
        let taken_org = IntegrationRecord {
            scope: IntegrationScope::Org(org),
            name: "n1".to_owned(),
            ..record("x")
        };
        assert_eq!(h.repo.create(&taken_org).await, Err(RepoError::Conflict));

        let first = created[0].clone();
        let stale = IntegrationRecord {
            version: 5,
            ..first.clone()
        };
        assert_eq!(h.repo.update(&stale).await, Err(RepoError::Conflict));
        let changed = IntegrationRecord {
            name: "renamed".to_owned(),
            enabled: false,
            config: json!({"url": "https://hooks.example.test/v2"}),
            event_kinds: vec![EventKind::Alert],
            suppress_inherited: false,
            content: ContentMode::Full,
            ..first.clone()
        };
        h.repo.update(&changed).await.unwrap();
        let stored = h.repo.by_id(first.id).await.unwrap().unwrap();
        assert_eq!(
            stored,
            IntegrationRecord {
                version: 2,
                ..changed.clone()
            }
        );
        assert_eq!(
            h.repo.update(&changed).await,
            Err(RepoError::Conflict),
            "the first update consumed version 1"
        );
        let ghost = record("ghost");
        assert_eq!(h.repo.update(&ghost).await, Err(RepoError::NotFound));

        h.repo.delete(first.id).await.unwrap();
        assert_eq!(h.repo.by_id(first.id).await.unwrap(), None);
        let cursors = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM integration_cursors WHERE integration_id = $1"#,
            to_uuid(first.id.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(cursors, 0, "the cursor goes with its destination");
        assert_eq!(h.repo.delete(first.id).await, Err(RepoError::NotFound));
        h.close().await;
    })
    .await;
}

async fn rejected(h: &Harness, config: Value) -> RepoError {
    let rec = IntegrationRecord {
        config,
        ..record("secret")
    };
    h.repo.create(&rec).await.unwrap_err()
}

#[tokio::test]
async fn config_column_never_contains_secret_values() {
    bounded(async {
        let h = harness("integrations_secret_config").await;
        let cases = [
            (
                json!({"url": "https://a.example.test", "token": "hunter2"}),
                "token",
            ),
            (
                json!({"headers": {"Authorization": "Bearer hunter2"}}),
                "headers.Authorization",
            ),
            (
                json!({"targets": [{"name": "a"}, {"api_key": "hunter2"}]}),
                "targets[1].api_key",
            ),
            (json!({"X-Auth-Token": "hunter2"}), "X-Auth-Token"),
        ];
        for (config, path) in cases {
            let err = rejected(&h, config).await;
            assert_eq!(
                err,
                RepoError::SecretInConfig {
                    path: path.to_owned()
                }
            );
            assert!(!err.to_string().contains("hunter2"), "{err}");
        }
        assert!(
            IntegrationRepo::list(&h.repo).await.unwrap().is_empty(),
            "nothing was stored"
        );

        let fine = IntegrationRecord {
            config: json!({"url": "https://a.example.test", "max_tokens": 5,
                           "partition_key": "p", "token": null, "timeout_ms": 1000}),
            ..record("fine")
        };
        h.repo.create(&fine).await.unwrap();

        let leaking = IntegrationRecord {
            config: json!({"password": "hunter2"}),
            ..fine.clone()
        };
        assert_eq!(
            h.repo.update(&leaking).await,
            Err(RepoError::SecretInConfig {
                path: "password".to_owned()
            })
        );
        assert_eq!(h.repo.by_id(fine.id).await.unwrap(), Some(fine));
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn gap_record_keeps_the_widest_range_per_start_in_order() {
    bounded(async {
        let h = harness("integrations_gaps").await;
        let id = h.add("gaps").await;
        let at = parked_at();
        let gap = |from_seq, to_seq, reason| Gap {
            from_seq,
            to_seq,
            reason,
            recorded_at: at,
        };
        h.repo
            .record(id, gap(20, 29, GapReason::DeferredEvicted))
            .await
            .unwrap();
        h.repo
            .record(id, gap(5, 9, GapReason::Retention))
            .await
            .unwrap();
        h.repo
            .record(id, gap(5, 12, GapReason::Retention))
            .await
            .unwrap();
        h.repo
            .record(id, gap(5, 7, GapReason::Retention))
            .await
            .unwrap();
        assert_eq!(
            GapRepo::list(&h.repo, id).await.unwrap(),
            vec![
                gap(5, 12, GapReason::Retention),
                gap(20, 29, GapReason::DeferredEvicted)
            ]
        );
        let inverted = h.repo.record(id, gap(9, 3, GapReason::Retention)).await;
        assert!(matches!(inverted, Err(RepoError::Db(_))), "{inverted:?}");
        h.close().await;
    })
    .await;
}

struct FixedClock(AtomicI64);

impl FixedClock {
    fn at(t: Timestamp) -> Arc<FixedClock> {
        Arc::new(FixedClock(AtomicI64::new(t.as_microsecond())))
    }

    fn set(&self, t: Timestamp) {
        self.0.store(t.as_microsecond(), Ordering::SeqCst);
    }
}

impl Clock for FixedClock {
    fn now(&self) -> Timestamp {
        Timestamp::from_microsecond(self.0.load(Ordering::SeqCst)).unwrap()
    }
}

fn ops_alert(alert_type: AlertType, summary: &str, org: Option<OrgId>) -> OpsAlert {
    OpsAlert {
        alert_type,
        level: Level::High,
        org,
        summary: summary.to_owned(),
        detail: json!({"integration": "dest-1"}),
    }
}

#[tokio::test]
async fn ops_writer_writes_one_outbox_row_per_alert_and_hour() {
    bounded(async {
        let h = harness("integrations_ops_rows").await;
        let clock = FixedClock::at(t0());
        let writer = PgOpsAlertWriter::new(&h.pools, clock.clone());
        let org = OrgId::new(Ulid::new());
        let misconfigured = ops_alert(
            AlertType::IntegrationMisconfigured,
            "destination dest-1 is misconfigured",
            Some(org),
        );
        writer.emit(&misconfigured).await.unwrap();
        writer.emit(&misconfigured).await.unwrap();
        let other = ops_alert(
            AlertType::IntegrationStalled,
            "destination dest-2 is stalled",
            None,
        );
        writer.emit(&other).await.unwrap();
        clock.set(t0() + SignedDuration::from_hours(1));
        writer.emit(&misconfigured).await.unwrap();

        let rows =
            sqlx::query!("SELECT kind, org_id, metadata FROM event_outbox ORDER BY created_seq")
                .fetch_all(&h.pool)
                .await
                .unwrap();
        assert_eq!(rows.len(), 3, "the repeat inside the hour was dropped");
        assert!(rows.iter().all(|r| r.kind == "ops"));
        assert_eq!(rows[0].org_id, Some(to_uuid(org.ulid())));
        assert_eq!(rows[0].metadata["alert_type"], "integration_misconfigured");
        assert_eq!(rows[0].metadata["level"], "high");
        assert_eq!(
            rows[0].metadata["summary"],
            "destination dest-1 is misconfigured"
        );
        assert_eq!(rows[0].metadata["detail"]["integration"], "dest-1");
        assert_eq!(rows[1].org_id, None);
        assert_eq!(rows[1].metadata["alert_type"], "integration_stalled");
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn ops_writer_failure_is_logged_rate_limited_and_never_raised() {
    bounded(async {
        let (logs, _guard) = capture_logs();
        let h = harness("integrations_ops_failure").await;
        let clock = FixedClock::at(t0());
        let writer = PgOpsAlertWriter::new(&h.pools, clock.clone());
        h.pools.close().await.unwrap();

        let misconfigured = ops_alert(
            AlertType::IntegrationMisconfigured,
            "destination dest-1 is misconfigured",
            None,
        );
        let stalled = ops_alert(
            AlertType::IntegrationStalled,
            "destination dest-2 is stalled",
            None,
        );
        let warned = |alert_type: &str| {
            logs.text()
                .lines()
                .filter(|l| l.contains("ops alert was not written") && l.contains(alert_type))
                .count()
        };

        writer.emit(&misconfigured).await.unwrap();
        writer.emit(&misconfigured).await.unwrap();
        writer.emit(&stalled).await.unwrap();
        assert_eq!(
            warned("integration_misconfigured"),
            1,
            "one warning per type per minute"
        );
        assert_eq!(
            warned("integration_stalled"),
            1,
            "each type has its own budget"
        );

        clock.set(t0() + SignedDuration::from_secs(59));
        writer.emit(&misconfigured).await.unwrap();
        assert_eq!(warned("integration_misconfigured"), 1);
        clock.set(t0() + SignedDuration::from_secs(60));
        writer.emit(&misconfigured).await.unwrap();
        assert_eq!(warned("integration_misconfigured"), 2);
        assert!(
            !logs.text().contains("dest-1"),
            "the alert text stays out of the log"
        );
        h.pool.close().await;
    })
    .await;
}

#[tokio::test]
async fn integration_credential_reference_roundtrips() {
    bounded(async {
        let h = harness("integrations_credential_ref").await;
        let credential = CredentialId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO credentials (id, name, credential_kind, ciphertext, wrapped_dek, kek_id)
             VALUES ($1, 'dest-secret', 'integration_secret', $2, $3, 'kek-1')",
            to_uuid(credential.ulid()),
            &b"sealed"[..],
            &b"wrapped"[..]
        )
        .execute(&h.pool)
        .await
        .unwrap();

        let mut rec = record("with-credential");
        rec.credential_id = Some(credential);
        h.repo.create(&rec).await.unwrap();
        let stored = h.repo.by_id(rec.id).await.unwrap().unwrap();
        assert_eq!(stored.credential_id, Some(credential));
        let listed = IntegrationRepo::list(&h.repo).await.unwrap();
        assert_eq!(
            listed
                .iter()
                .find(|r| r.id == rec.id)
                .unwrap()
                .credential_id,
            Some(credential)
        );

        let mut detached = stored.clone();
        detached.credential_id = None;
        h.repo.update(&detached).await.unwrap();
        assert_eq!(
            h.repo.by_id(rec.id).await.unwrap().unwrap().credential_id,
            None
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn consenting_orgs_lists_only_integration_consents_of_that_destination() {
    bounded(async {
        let h = harness("integrations_consents").await;
        let a = TenantFixture::insert_org_team_key(&h.pool).await.unwrap();
        let b = TenantFixture::insert_org_team_key(&h.pool).await.unwrap();
        let c = TenantFixture::insert_org_team_key(&h.pool).await.unwrap();
        let id = h.add("global").await;
        let other = h.add("other").await;
        for (org, kind, target) in [
            (a.org, "integration", id),
            (b.org, "integration", id),
            (c.org, "integration", other),
            (c.org, "guardrail", id),
        ] {
            sqlx::query!(
                "INSERT INTO plugin_consents (org_id, target_kind, target_id, consented_by)
                 VALUES ($1, $2, $3, 'tests')",
                to_uuid(org),
                kind,
                to_uuid(target.ulid())
            )
            .execute(&h.pool)
            .await
            .unwrap();
        }
        assert_eq!(
            h.repo.consenting_orgs(id).await.unwrap(),
            BTreeSet::from([OrgId::new(a.org), OrgId::new(b.org)])
        );
        assert!(
            h.repo
                .consenting_orgs(IntegrationId::new(Ulid::new()))
                .await
                .unwrap()
                .is_empty()
        );
        h.close().await;
    })
    .await;
}
