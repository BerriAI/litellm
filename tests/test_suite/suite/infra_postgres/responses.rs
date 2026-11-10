use std::collections::BTreeSet;
use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use litellm_domain::authz::{Role, RoleGrant, RoleScope};
use litellm_domain::ids::{InstanceId, ModelGroupId, OrgId, ResponseId, TeamId, UserId};
use litellm_domain::responses::{ItemHash, Owner, ResponseProtocol, Viewer};
use litellm_domain::state::response::ResponseState;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::responses::PgResponseRepo;
use litellm_ports::jobs::{JobError, JobName, LeaderEpoch, LeaderLease};
use litellm_ports::responses::{
    DeleteOutcome, PersistOutcome, ResponseRecord, ResponseRepo, ResponseStoreError, SealedBytes,
};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use serde_json::json;
use sqlx::PgPool;
use ulid::Ulid;

use super::bounded;

const GRACE: Duration = Duration::from_secs(24 * 3600);

struct Harness {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    repo: PgResponseRepo,
    a: FixtureIds,
    b: FixtureIds,
    group: ModelGroupId,
}

async fn harness(case: &str) -> Harness {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let cfg = PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-response-repo-pools".to_owned(),
        close_timeout: Duration::from_secs(30),
    };
    let pools = PgPools::connect(&cfg).await.unwrap();
    let repo = PgResponseRepo::new(&pools);
    let a = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let b = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let group = Ulid::new();
    sqlx::query!(
        "INSERT INTO model_groups (id, name) VALUES ($1, $2)",
        to_uuid(group),
        format!("group-{group}")
    )
    .execute(&pool)
    .await
    .unwrap();
    Harness {
        _db: db,
        pool,
        pools,
        repo,
        a,
        b,
        group: ModelGroupId::new(group),
    }
}

impl Harness {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    fn record(&self, t: FixtureIds, status: ResponseState) -> ResponseRecord {
        ResponseRecord {
            id: new_id(),
            team: TeamId::new(t.team),
            user: Some(UserId::new(t.user)),
            service_account: None,
            key: litellm_domain::ids::ApiKeyId::new(t.key),
            model_group: self.group,
            origin_deployment: None,
            previous_response: None,
            depth: 0,
            protocol: ResponseProtocol::Responses,
            background: false,
            status,
            input_snapshot: Vec::new(),
            output_items: Vec::new(),
            envelope: SealedBytes::new(vec![1, 2, 3]),
            usage: Some(json!({"total_tokens": 5})),
            created_at: now(),
            expires_at: later(30 * 24),
        }
    }

    async fn insert_background(&self, id: &ResponseId, t: FixtureIds, status: &str, hours: i32) {
        sqlx::query!(
            "INSERT INTO responses (id, team_id, owner_user_id, key_id, model_group_id, protocol, \
             background, status, expires_at) \
             VALUES ($1, $2, $3, $4, $5, 'responses', true, $6, now() + $7::int * interval '1 hour')",
            id.to_string(),
            to_uuid(t.team),
            to_uuid(t.user),
            to_uuid(t.key),
            to_uuid(self.group.ulid()),
            status,
            hours
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    async fn age_items(&self) {
        sqlx::query!("UPDATE response_items SET created_at = now() - interval '2 days'")
            .execute(&self.pool)
            .await
            .unwrap();
    }

    async fn stored_items(&self) -> BTreeSet<(Ulid, String)> {
        sqlx::query!("SELECT team_id, content_hash FROM response_items")
            .fetch_all(&self.pool)
            .await
            .unwrap()
            .into_iter()
            .map(|r| (Ulid::from(r.team_id), hex::encode(r.content_hash)))
            .collect()
    }

    async fn response_ids(&self) -> BTreeSet<String> {
        sqlx::query!("SELECT id FROM responses")
            .fetch_all(&self.pool)
            .await
            .unwrap()
            .into_iter()
            .map(|r| r.id)
            .collect()
    }
}

fn new_id() -> ResponseId {
    ResponseId::from_ulid(Ulid::new())
}

const JOB: JobName = JobName("responses_cleanup");

/// A lease for a job that was never elected, so its epoch is the 0 the fence expects.
fn lease() -> LeaderLease {
    LeaderLease {
        job: JOB,
        epoch: LeaderEpoch(0),
        instance: InstanceId::new(Ulid::new()),
        last_started: None,
    }
}

fn now() -> Timestamp {
    Timestamp::from_microsecond(Timestamp::now().as_microsecond()).unwrap()
}

fn later(hours: i64) -> Timestamp {
    now()
        .checked_add(SignedDuration::from_hours(hours))
        .unwrap()
}

fn viewer(t: FixtureIds, grants: Vec<RoleGrant>) -> Viewer {
    Viewer {
        org: OrgId::new(t.org),
        team: TeamId::new(t.team),
        user: Some(UserId::new(t.user)),
        service_account: None,
        grants,
    }
}

fn item(content: &str) -> (ItemHash, SealedBytes) {
    (
        ItemHash::of(content.as_bytes()),
        SealedBytes::new(format!("sealed:{content}").into_bytes()),
    )
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn items_dedup_within_team_not_across_teams() {
    bounded(async {
        let h = harness("resp_items_dedup").await;
        let (team_a, team_b) = (TeamId::new(h.a.team), TeamId::new(h.b.team));
        let (hash, body) = item("shared content");

        let batch = [(hash, body.clone()), (hash, body.clone())];
        assert_eq!(h.repo.insert_items(team_a, &batch).await.unwrap(), 1);
        assert_eq!(
            h.repo.insert_items(team_a, &[(hash, body)]).await.unwrap(),
            0
        );

        let other_body = SealedBytes::new(b"sealed under team b".to_vec());
        assert_eq!(
            h.repo
                .insert_items(team_b, &[(hash, other_body.clone())])
                .await
                .unwrap(),
            1
        );
        assert_eq!(h.repo.insert_items(team_a, &[]).await.unwrap(), 0);

        assert_eq!(
            h.repo.load_items(team_a, &[hash]).await.unwrap(),
            vec![item("shared content").1]
        );
        assert_eq!(
            h.repo.load_items(team_b, &[hash]).await.unwrap(),
            vec![other_body]
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn load_items_keeps_order_repeats_and_reports_missing() {
    bounded(async {
        let h = harness("resp_items_load").await;
        let (team_a, team_b) = (TeamId::new(h.a.team), TeamId::new(h.b.team));
        let (x, y, z) = (item("x"), item("y"), item("z"));
        h.repo
            .insert_items(team_a, &[x.clone(), y.clone(), z.clone()])
            .await
            .unwrap();

        let loaded = h.repo.load_items(team_a, &[z.0, x.0, z.0]).await.unwrap();
        assert_eq!(loaded, vec![z.1.clone(), x.1.clone(), z.1]);
        assert!(h.repo.load_items(team_a, &[]).await.unwrap().is_empty());

        let absent = ItemHash::of(b"never stored");
        assert_eq!(
            h.repo.load_items(team_a, &[x.0, absent]).await,
            Err(ResponseStoreError::ItemMissing(absent))
        );
        assert_eq!(
            h.repo.load_items(team_b, &[y.0]).await,
            Err(ResponseStoreError::ItemMissing(y.0)),
            "an item is only readable by the team that stored it"
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn hundred_turn_chain_stores_linear_items() {
    bounded(async {
        let h = harness("resp_chain").await;
        let team = TeamId::new(h.a.team);
        let mut history: Vec<ItemHash> = Vec::new();
        let mut previous: Option<ResponseId> = None;
        let mut last = None;
        for turn in 0..100u32 {
            let user = item(&format!("turn {turn} user"));
            let assistant = item(&format!("turn {turn} assistant"));
            h.repo
                .insert_items(team, &[user.clone(), assistant.clone()])
                .await
                .unwrap();
            let mut record = h.record(h.a, ResponseState::Completed);
            record.previous_response = previous;
            record.depth = turn;
            record.input_snapshot = history.iter().copied().chain([user.0]).collect();
            record.output_items = vec![assistant.0];
            assert_eq!(
                h.repo.persist_terminal(&record).await.unwrap(),
                PersistOutcome::Saved
            );
            history.extend([user.0, assistant.0]);
            previous = Some(record.id);
            last = Some(record);
        }

        let items = sqlx::query!(r#"SELECT count(*) AS "n!" FROM response_items"#)
            .fetch_one(&h.pool)
            .await
            .unwrap()
            .n;
        assert_eq!(items, 200);
        assert_eq!(h.response_ids().await.len(), 100);

        let last = last.unwrap();
        let row = h.repo.get(&last.id).await.unwrap().unwrap();
        assert_eq!(row.input_snapshot.len(), 199);
        assert_eq!(row.depth, 99);
        assert_eq!(row.previous_response, last.previous_response);
        let bodies = h.repo.load_items(team, &row.input_snapshot).await.unwrap();
        assert_eq!(bodies.len(), 199);
        assert_eq!(bodies.first(), Some(&item("turn 0 user").1));
        assert_eq!(bodies.last(), Some(&item("turn 99 user").1));
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn get_returns_what_persist_wrote_and_none_for_unknown_ids() {
    bounded(async {
        let h = harness("resp_get").await;
        assert_eq!(h.repo.get(&new_id()).await.unwrap(), None);

        let mut record = h.record(h.a, ResponseState::Incomplete);
        record.previous_response = Some(new_id());
        record.depth = 3;
        record.protocol = ResponseProtocol::Interactions;
        record.input_snapshot = vec![ItemHash::of(b"in")];
        record.output_items = vec![ItemHash::of(b"out"), ItemHash::of(b"out2")];
        h.repo.persist_terminal(&record).await.unwrap();

        let row = h.repo.get(&record.id).await.unwrap().unwrap();
        assert_eq!(row.id, record.id);
        assert_eq!(
            row.owner,
            Owner {
                org: OrgId::new(h.a.org),
                team: TeamId::new(h.a.team),
                user: Some(UserId::new(h.a.user)),
                service_account: None,
            }
        );
        assert_eq!(row.key.ulid(), h.a.key);
        assert_eq!(row.model_group, h.group);
        assert_eq!(row.previous_response, record.previous_response);
        assert_eq!(row.depth, 3);
        assert_eq!(row.protocol, ResponseProtocol::Interactions);
        assert!(!row.background);
        assert_eq!(row.status, ResponseState::Incomplete);
        assert_eq!(row.cancel_requested_at, None);
        assert_eq!(row.input_snapshot, record.input_snapshot);
        assert_eq!(row.output_items, record.output_items);
        assert_eq!(row.envelope, Some(record.envelope.clone()));
        assert_eq!(row.usage, record.usage);
        assert_eq!(row.created_at, record.created_at);
        assert_eq!(row.expires_at, record.expires_at);
        assert_eq!(row.deleted_at, None);
        assert_eq!(row.version, 1);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn persist_terminal_is_idempotent_and_never_overwrites_saved() {
    bounded(async {
        let h = harness("resp_persist").await;
        let record = h.record(h.a, ResponseState::Completed);
        assert_eq!(
            h.repo.persist_terminal(&record).await.unwrap(),
            PersistOutcome::Saved
        );

        let mut later_write = record.clone();
        later_write.status = ResponseState::Failed;
        later_write.envelope = SealedBytes::new(vec![9, 9]);
        later_write.output_items = vec![ItemHash::of(b"late")];
        assert_eq!(
            h.repo.persist_terminal(&later_write).await.unwrap(),
            PersistOutcome::AlreadySaved
        );
        let row = h.repo.get(&record.id).await.unwrap().unwrap();
        assert_eq!(row.status, ResponseState::Completed);
        assert_eq!(row.envelope, Some(record.envelope.clone()));
        assert_eq!(row.version, 1);

        let creator = viewer(h.a, vec![]);
        assert_eq!(
            h.repo
                .soft_delete(&record.id, &creator, now())
                .await
                .unwrap(),
            DeleteOutcome::Deleted
        );
        assert_eq!(
            h.repo.persist_terminal(&record).await.unwrap(),
            PersistOutcome::AlreadySaved,
            "a late settlement does not resurrect a deleted resource"
        );
        assert!(
            h.repo
                .get(&record.id)
                .await
                .unwrap()
                .unwrap()
                .deleted_at
                .is_some()
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn persist_terminal_completes_a_generating_background_row() {
    bounded(async {
        let h = harness("resp_persist_bg").await;
        for (stored, hours) in [("queued", 1), ("in_progress", 1)] {
            let mut record = h.record(h.a, ResponseState::Cancelled);
            record.background = true;
            h.insert_background(&record.id, h.a, stored, hours).await;
            record.output_items = vec![ItemHash::of(stored.as_bytes())];
            assert_eq!(
                h.repo.persist_terminal(&record).await.unwrap(),
                PersistOutcome::Saved,
                "{stored}"
            );
            let row = h.repo.get(&record.id).await.unwrap().unwrap();
            assert_eq!(row.status, ResponseState::Cancelled);
            assert_eq!(row.output_items, record.output_items);
            assert_eq!(row.envelope, Some(record.envelope.clone()));
            assert_eq!(row.version, 2);
            assert!(row.background);
        }
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn responses_row_debug_hides_encrypted_columns() {
    bounded(async {
        let h = harness("resp_debug").await;
        let mut record = h.record(h.a, ResponseState::Completed);
        record.envelope = SealedBytes::new(vec![222, 173, 190, 239]);
        h.repo.persist_terminal(&record).await.unwrap();
        let row = h.repo.get(&record.id).await.unwrap().unwrap();
        let shown = format!("{row:?} {record:?} {:?}", record.envelope);
        assert!(shown.contains("SealedBytes(<4 bytes>)"), "{shown}");
        assert!(!shown.contains("222, 173, 190, 239"), "{shown}");
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn soft_delete_follows_the_visibility_rule() {
    bounded(async {
        let h = harness("resp_soft_delete").await;
        let record = h.record(h.a, ResponseState::Completed);
        h.repo.persist_terminal(&record).await.unwrap();

        let stranger = Viewer {
            user: Some(UserId::new(Ulid::new())),
            ..viewer(h.a, vec![])
        };
        let other_team = viewer(h.b, vec![]);
        for (name, v) in [("same-team stranger", stranger), ("other team", other_team)] {
            assert_eq!(
                h.repo.soft_delete(&record.id, &v, now()).await.unwrap(),
                DeleteOutcome::NotFound,
                "{name}"
            );
        }
        assert_eq!(
            h.repo
                .soft_delete(&new_id(), &viewer(h.a, vec![]), now())
                .await
                .unwrap(),
            DeleteOutcome::NotFound
        );
        assert_eq!(
            h.repo.get(&record.id).await.unwrap().unwrap().deleted_at,
            None
        );

        let admin = Viewer {
            user: Some(UserId::new(Ulid::new())),
            ..viewer(
                h.a,
                vec![RoleGrant {
                    role: Role::TeamAdmin,
                    scope: RoleScope::Team(TeamId::new(h.a.team)),
                }],
            )
        };
        let stamp = now();
        assert_eq!(
            h.repo.soft_delete(&record.id, &admin, stamp).await.unwrap(),
            DeleteOutcome::Deleted
        );
        let row = h.repo.get(&record.id).await.unwrap().unwrap();
        assert_eq!(row.deleted_at, Some(stamp));
        assert_eq!(row.version, 2);
        assert_eq!(
            h.repo.soft_delete(&record.id, &admin, now()).await.unwrap(),
            DeleteOutcome::NotFound,
            "a deleted resource is gone for its creator too"
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn soft_delete_refuses_expired_and_generating_resources() {
    bounded(async {
        let h = harness("resp_soft_delete_state").await;
        let mut expired = h.record(h.a, ResponseState::Completed);
        expired.expires_at = later(-1);
        h.repo.persist_terminal(&expired).await.unwrap();
        assert_eq!(
            h.repo
                .soft_delete(&expired.id, &viewer(h.a, vec![]), now())
                .await
                .unwrap(),
            DeleteOutcome::NotFound
        );

        let generating = new_id();
        h.insert_background(&generating, h.a, "in_progress", 1)
            .await;
        assert_eq!(
            h.repo
                .soft_delete(&generating, &viewer(h.a, vec![]), now())
                .await
                .unwrap(),
            DeleteOutcome::StillGenerating
        );
        assert_eq!(
            h.repo
                .soft_delete(&generating, &viewer(h.b, vec![]), now())
                .await
                .unwrap(),
            DeleteOutcome::NotFound,
            "an unauthorized caller cannot tell a generating resource from a missing one"
        );
        assert_eq!(
            h.repo.get(&generating).await.unwrap().unwrap().deleted_at,
            None
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn soft_delete_waits_for_a_share_lock_on_the_row() {
    bounded(async {
        let h = harness("resp_delete_lock").await;
        let record = h.record(h.a, ResponseState::Completed);
        h.repo.persist_terminal(&record).await.unwrap();

        let mut tx = h.pool.begin().await.unwrap();
        sqlx::query!(
            "SELECT id FROM responses WHERE id = $1 FOR SHARE",
            record.id.to_string()
        )
        .fetch_one(&mut *tx)
        .await
        .unwrap();

        let repo = h.repo.clone();
        let (id, caller) = (record.id, viewer(h.a, vec![]));
        let delete = tokio::spawn(async move { repo.soft_delete(&id, &caller, now()).await });
        tokio::time::sleep(Duration::from_millis(400)).await;
        assert!(!delete.is_finished(), "the delete ran past a parent lock");

        tx.commit().await.unwrap();
        assert_eq!(delete.await.unwrap().unwrap(), DeleteOutcome::Deleted);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn sweep_expired_removes_only_deleted_or_expired_terminal_rows() {
    bounded(async {
        let h = harness("resp_sweep_expired").await;
        let live = h.record(h.a, ResponseState::Completed);
        let deleted = h.record(h.a, ResponseState::Failed);
        let mut expired = h.record(h.a, ResponseState::Incomplete);
        expired.expires_at = later(-1);
        let mut cancelled = h.record(h.a, ResponseState::Cancelled);
        cancelled.background = true;
        cancelled.expires_at = later(-2);
        for r in [&live, &deleted, &expired, &cancelled] {
            h.repo.persist_terminal(r).await.unwrap();
        }
        h.repo
            .soft_delete(&deleted.id, &viewer(h.a, vec![]), now())
            .await
            .unwrap();
        let generating = new_id();
        h.insert_background(&generating, h.a, "in_progress", -5)
            .await;
        let queued = new_id();
        h.insert_background(&queued, h.b, "queued", -5).await;

        assert_eq!(h.repo.sweep_expired(&lease(), 2, now()).await.unwrap(), 2);
        assert_eq!(h.repo.sweep_expired(&lease(), 100, now()).await.unwrap(), 1);
        assert_eq!(h.repo.sweep_expired(&lease(), 100, now()).await.unwrap(), 0);

        let kept: BTreeSet<String> = [live.id, generating, queued]
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(h.response_ids().await, kept);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn sweep_keeps_items_referenced_by_live_response() {
    bounded(async {
        let h = harness("resp_sweep_items").await;
        let (team_a, team_b) = (TeamId::new(h.a.team), TeamId::new(h.b.team));
        let live_item = item("live");
        let orphan = item("orphan");
        let deleted_ref = item("deleted ref");
        let expired_ref = item("expired ref");
        let generating_ref = item("generating ref");
        h.repo
            .insert_items(
                team_a,
                &[
                    live_item.clone(),
                    orphan.clone(),
                    deleted_ref.clone(),
                    expired_ref.clone(),
                    generating_ref.clone(),
                ],
            )
            .await
            .unwrap();
        h.repo
            .insert_items(team_b, std::slice::from_ref(&live_item))
            .await
            .unwrap();
        h.age_items().await;
        let fresh = item("fresh orphan");
        h.repo
            .insert_items(team_a, std::slice::from_ref(&fresh))
            .await
            .unwrap();

        let mut live = h.record(h.a, ResponseState::Completed);
        live.output_items = vec![live_item.0];
        let mut deleted = h.record(h.a, ResponseState::Completed);
        deleted.input_snapshot = vec![deleted_ref.0];
        let mut expired = h.record(h.a, ResponseState::Completed);
        expired.input_snapshot = vec![expired_ref.0];
        expired.expires_at = later(-1);
        for r in [&live, &deleted, &expired] {
            h.repo.persist_terminal(r).await.unwrap();
        }
        h.repo
            .soft_delete(&deleted.id, &viewer(h.a, vec![]), now())
            .await
            .unwrap();
        let generating = new_id();
        h.insert_background(&generating, h.a, "in_progress", -5)
            .await;
        sqlx::query!(
            "UPDATE responses SET input_snapshot = $2 WHERE id = $1",
            generating.to_string(),
            json!([generating_ref.0.to_string()])
        )
        .execute(&h.pool)
        .await
        .unwrap();

        assert_eq!(
            h.repo.sweep_items(&lease(), 2, GRACE, now()).await.unwrap(),
            2
        );
        assert_eq!(
            h.repo
                .sweep_items(&lease(), 100, GRACE, now())
                .await
                .unwrap(),
            2
        );
        assert_eq!(
            h.repo
                .sweep_items(&lease(), 100, GRACE, now())
                .await
                .unwrap(),
            0
        );

        let key = |t: FixtureIds, i: &(ItemHash, SealedBytes)| (t.team, i.0.to_string());
        let kept: BTreeSet<(Ulid, String)> = [
            key(h.a, &live_item),
            key(h.a, &generating_ref),
            key(h.a, &fresh),
        ]
        .into_iter()
        .collect();
        assert_eq!(
            h.stored_items().await,
            kept,
            "the same hash of another team that nothing references is swept"
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn sweep_keeps_items_inside_grace() {
    bounded(async {
        let h = harness("resp_sweep_grace").await;
        let team = TeamId::new(h.a.team);
        let old = item("old orphan");
        h.repo
            .insert_items(team, std::slice::from_ref(&old))
            .await
            .unwrap();
        h.age_items().await;
        let fresh = item("fresh orphan");
        h.repo
            .insert_items(team, std::slice::from_ref(&fresh))
            .await
            .unwrap();

        assert_eq!(
            h.repo
                .sweep_items(&lease(), 100, GRACE, now())
                .await
                .unwrap(),
            1
        );
        let remaining: BTreeSet<(Ulid, String)> =
            [(h.a.team, fresh.0.to_string())].into_iter().collect();
        assert_eq!(h.stored_items().await, remaining);

        let past_grace = later(1);
        assert_eq!(
            h.repo
                .sweep_items(&lease(), 100, Duration::ZERO, past_grace)
                .await
                .unwrap(),
            1
        );
        assert!(h.stored_items().await.is_empty());
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn delete_terminal_events_leaves_events_of_generating_responses() {
    bounded(async {
        let h = harness("resp_events").await;
        let done = h.record(h.a, ResponseState::Completed);
        h.repo.persist_terminal(&done).await.unwrap();
        let generating = new_id();
        h.insert_background(&generating, h.a, "in_progress", 1)
            .await;
        for id in [done.id, generating] {
            for seq in 0..3i64 {
                sqlx::query!(
                    "INSERT INTO response_events (response_id, seq, event_type, payload_enc) \
                     VALUES ($1, $2, 'response.output_text.delta', $3)",
                    id.to_string(),
                    seq,
                    &[0u8][..]
                )
                .execute(&h.pool)
                .await
                .unwrap();
            }
        }

        assert_eq!(h.repo.delete_terminal_events(&lease(), 2).await.unwrap(), 2);
        assert_eq!(
            h.repo.delete_terminal_events(&lease(), 100).await.unwrap(),
            1
        );
        assert_eq!(
            h.repo.delete_terminal_events(&lease(), 100).await.unwrap(),
            0
        );

        let left = sqlx::query!("SELECT response_id FROM response_events")
            .fetch_all(&h.pool)
            .await
            .unwrap();
        assert_eq!(left.len(), 3);
        assert!(left.iter().all(|r| r.response_id == generating.to_string()));
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn sweeps_are_fenced_by_the_leader_epoch() {
    bounded(async {
        let h = harness("resp_sweep_fenced").await;
        let mut expired = h.record(h.a, ResponseState::Completed);
        expired.expires_at = later(-1);
        h.repo.persist_terminal(&expired).await.unwrap();
        let orphan = item("fenced orphan");
        h.repo
            .insert_items(TeamId::new(h.a.team), std::slice::from_ref(&orphan))
            .await
            .unwrap();
        h.age_items().await;
        let finished = h.record(h.a, ResponseState::Failed);
        h.repo.persist_terminal(&finished).await.unwrap();
        sqlx::query!(
            "INSERT INTO response_events (response_id, seq, event_type, payload_enc) \
             VALUES ($1, 0, 'response.created', $2)",
            finished.id.to_string(),
            &[0u8][..]
        )
        .execute(&h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO job_runs (job_name, leader_epoch) VALUES ($1, 3)",
            JOB.0
        )
        .execute(&h.pool)
        .await
        .unwrap();

        let stale = LeaderLease {
            epoch: LeaderEpoch(2),
            ..lease()
        };
        let fenced = |result: Result<usize, ResponseStoreError>| {
            matches!(
                result,
                Err(ResponseStoreError::Fenced(JobError::Fenced { .. }))
            )
        };
        assert!(fenced(h.repo.sweep_expired(&stale, 10, now()).await));
        assert!(fenced(h.repo.sweep_items(&stale, 10, GRACE, now()).await));
        assert!(fenced(h.repo.delete_terminal_events(&stale, 10).await));
        assert_eq!(
            h.response_ids().await.len(),
            2,
            "a deposed leader deleted a row"
        );
        assert_eq!(
            h.stored_items().await.len(),
            1,
            "a deposed leader deleted an item"
        );
        let events = sqlx::query!(r#"SELECT count(*) AS "n!" FROM response_events"#)
            .fetch_one(&h.pool)
            .await
            .unwrap();
        assert_eq!(events.n, 1, "a deposed leader deleted an event");

        let current = LeaderLease {
            epoch: LeaderEpoch(3),
            ..lease()
        };
        assert_eq!(h.repo.sweep_expired(&current, 10, now()).await.unwrap(), 1);
        assert_eq!(
            h.repo
                .sweep_items(&current, 10, GRACE, now())
                .await
                .unwrap(),
            1
        );
        assert_eq!(
            h.repo.delete_terminal_events(&current, 10).await.unwrap(),
            1
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn storing_an_item_again_renews_its_grace() {
    bounded(async {
        let h = harness("resp_item_touch").await;
        let team = TeamId::new(h.a.team);
        let reused = item("stored by an earlier response");
        let abandoned = item("stored and abandoned");
        h.repo
            .insert_items(team, &[reused.clone(), abandoned.clone()])
            .await
            .unwrap();
        h.age_items().await;

        assert_eq!(
            h.repo
                .insert_items(team, std::slice::from_ref(&reused))
                .await
                .unwrap(),
            0,
            "the item was already stored"
        );
        assert_eq!(
            h.repo
                .sweep_items(&lease(), 10, GRACE, now())
                .await
                .unwrap(),
            1
        );
        let kept: BTreeSet<(Ulid, String)> =
            [(h.a.team, reused.0.to_string())].into_iter().collect();
        assert_eq!(
            h.stored_items().await,
            kept,
            "an item a request has just stored again was swept before its resource committed"
        );
        h.close().await;
    })
    .await;
}
