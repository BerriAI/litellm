//! Deferred crypto-shred of team data keys (design §6.1, §8.16; P4 follow-up to Task 27, E-T27-8)
//! and of the private credentials of deleted organizations.

use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use litellm_app::jobs::Job;
use litellm_app::secrets::shred::DekCryptoShred;
use litellm_app::secrets::{SealError, TeamSealer};
use litellm_domain::credential::{CredentialKind, credential_aad};
use litellm_domain::ids::{CredentialId, InstanceId, OrgId, TeamId, UserId};
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::jobs::PgJobLock;
use litellm_infra_postgres::kek::{PgKekStore, PgWrappedDekRepo};
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::team_deks::{PgDekShredRepo, PgTeamDekRepo};
use litellm_infra_secrets::KeyRing;
use litellm_ports::config::ConfigScope;
use litellm_ports::credentials::{CredentialRepo, NewCredential};
use litellm_ports::jobs::{JobError, JobLock, LeaderLease};
use litellm_ports::secrets::{
    DekRepoError, DekRowId, DekShredRepo, Envelope, KekId, KekState, KekStore, RewrapPhase,
    SealedRecord, ShredBlock, ShredOutcome, TeamDekError, WrappedDekRepo,
};
use litellm_ports::tenancy::{CascadeMode, TenancyError};
use litellm_test_suite::pg::test_pool_sizes;
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use serial_test::serial;
use sqlx::PgPool;
use ulid::Ulid;

use super::cascade::{Owner, insert_key, insert_op};
use super::router::fixture::World;
use super::tenancy::{Harness, harness};
use crate::infra_postgres::billing::activate_embedded_catalog;
use crate::support::bounded;

const AAD: &[u8] = b"response:test";
const PLAIN: &[u8] = b"stored response body";

type Shred = DekCryptoShred<PgDekShredRepo>;

fn kek() -> KekId {
    KekId("k1".to_owned())
}

struct Env {
    h: Harness,
    lock: PgJobLock,
    material: String,
    catalog: sqlx::types::Uuid,
    user: UserId,
    held: std::sync::Mutex<Option<LeaderLease>>,
}

async fn env(case: &str) -> Env {
    let h = harness(case).await;
    PgKekStore::new(&h.pools).initialize(&kek()).await.unwrap();
    let lock = lock_on(&h.db.url(), &h.pools).await;
    let mut raw = [0u8; 32];
    OsRng.fill_bytes(&mut raw);
    let catalog = activate_embedded_catalog(&h.db).await;
    let user = h.user("shred@example.test", None).await;
    Env {
        h,
        lock,
        material: STANDARD.encode(raw),
        catalog,
        user,
        held: std::sync::Mutex::new(None),
    }
}

async fn lock_on(url: &str, pools: &PgPools) -> PgJobLock {
    PgJobLock::connect(
        &SecretValue::new(url.to_owned()),
        InstanceId::new(Ulid::new()),
        pools,
        Duration::from_secs(5),
    )
    .await
    .unwrap()
}

fn job(pools: &PgPools, batch: u32) -> Shred {
    DekCryptoShred {
        repo: PgDekShredRepo::new(pools),
        batch,
    }
}

impl Env {
    async fn close(self) {
        self.lock.close().await;
        self.h.pool.close().await;
        self.h.pools.close().await.unwrap();
    }

    fn ring(&self) -> KeyRing {
        KeyRing::from_material(kek(), SecretValue::new(self.material.clone())).unwrap()
    }

    async fn sealer(&self) -> TeamSealer<KeyRing, PgTeamDekRepo> {
        let mut world = World::new();
        world.kek = Some(KekState {
            active: kek(),
            target: None,
            phase: RewrapPhase::Idle,
        });
        TeamSealer::new(
            self.ring(),
            PgTeamDekRepo::new(&self.h.pools),
            world.publish().await,
            Duration::from_secs(60),
            16,
        )
    }

    async fn lease(&self, job: &Shred) -> LeaderLease {
        let previous = self.held.lock().unwrap().take();
        if let Some(previous) = previous {
            self.lock.release(&previous).await.unwrap();
        }
        let lease = self
            .lock
            .try_acquire(Job::name(job))
            .await
            .unwrap()
            .unwrap();
        *self.held.lock().unwrap() = Some(lease);
        lease
    }

    async fn run(&self, job: &Shred) -> Result<(), JobError> {
        let lease = self.lease(job).await;
        Job::run_once(job, &lease).await
    }

    async fn team(&self) -> (OrgId, TeamId) {
        let org = self.h.org(&format!("org-{}", Ulid::new())).await;
        (org, self.h.team(org, "t").await)
    }

    async fn sealed_team(&self) -> (OrgId, TeamId, Vec<u8>) {
        let (org, team) = self.team().await;
        let sealed = self.sealer().await.seal(team, AAD, PLAIN).await.unwrap();
        (org, team, sealed)
    }

    async fn delete(&self, team: TeamId) {
        self.h
            .tenancy
            .delete_team(&self.h.root, team, CascadeMode::Revoke)
            .await
            .unwrap();
    }

    async fn dek_rows(&self, team: TeamId) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM team_deks WHERE team_id = $1"#,
            to_uuid(team.ulid())
        )
        .fetch_one(&self.h.pool)
        .await
        .unwrap()
    }

    async fn effect(&self, team: TeamId) -> Option<bool> {
        sqlx::query_scalar!(
            r#"SELECT completed_at IS NOT NULL AS "done!" FROM deferred_effects
                WHERE kind = 'dek_crypto_shred' AND team_id = $1"#,
            to_uuid(team.ulid())
        )
        .fetch_optional(&self.h.pool)
        .await
        .unwrap()
    }

    async fn audit_rows(&self, team: TeamId) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log
                WHERE action = 'team.dek_shred' AND target_id = $1"#,
            team.to_string()
        )
        .fetch_one(&self.h.pool)
        .await
        .unwrap()
    }

    async fn resource(&self, org: OrgId, team: TeamId, state: &str) -> String {
        let key = insert_key(&self.h.pool, org, team, Owner::User(self.user)).await;
        insert_resource(&self.h.pool, team, key.ulid(), self.user, state).await
    }

    async fn set_resource_state(&self, id: &str, state: &str) {
        sqlx::query!(
            "UPDATE managed_resources SET state = $2 WHERE id = $1",
            id,
            state
        )
        .execute(&self.h.pool)
        .await
        .unwrap();
    }

    async fn settle_all_operations(&self, team: TeamId) {
        sqlx::query!(
            "UPDATE billing_operations
                SET state = 'settled', settlement_basis = 'authoritative',
                    terminal_at = clock_timestamp()
              WHERE team_id = $1",
            to_uuid(team.ulid())
        )
        .execute(&self.h.pool)
        .await
        .unwrap();
    }

    async fn assert_unreadable(&self, team: TeamId, sealed: &[u8]) {
        let fresh = self.sealer().await;
        assert!(matches!(
            fresh.open(team, AAD, sealed).await,
            Err(SealError::Dek(TeamDekError::TeamDeleted))
        ));
        assert!(matches!(
            fresh.seal(team, AAD, PLAIN).await,
            Err(SealError::Dek(TeamDekError::TeamDeleted))
        ));
    }
}

async fn insert_resource(
    pool: &PgPool,
    team: TeamId,
    key: Ulid,
    user: UserId,
    state: &str,
) -> String {
    let id = format!("file-lgw_{}", Ulid::new());
    sqlx::query!(
        "INSERT INTO managed_resources
           (id, internal_id, kind, team_id, owner_user_id, key_id, state)
         VALUES ($1, gen_random_uuid(), 'file', $2, $3, $4, $5)",
        id,
        to_uuid(team.ulid()),
        to_uuid(user.ulid()),
        to_uuid(key),
        state
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

#[tokio::test]
#[serial(pg_heavy)]
async fn deleted_team_key_is_shredded_and_its_data_is_unreadable() {
    bounded(async {
        let e = env("dek_shred_unreadable").await;
        let (org, team, sealed) = e.sealed_team().await;
        let (_, other, other_sealed) = e.sealed_team().await;
        insert_op(&e.h.pool, e.catalog, org, team, "settled").await;
        let job = job(&e.h.pools, 10);

        assert_eq!(e.effect(team).await, None);
        e.delete(team).await;
        assert_eq!(e.effect(team).await, Some(false));
        assert_eq!(e.dek_rows(team).await, 1);
        assert_eq!(
            e.sealer()
                .await
                .open(team, AAD, &sealed)
                .await
                .unwrap()
                .as_slice(),
            PLAIN,
            "readable until the shred"
        );

        e.run(&job).await.unwrap();

        assert_eq!(e.effect(team).await, Some(true));
        assert_eq!(e.dek_rows(team).await, 0);
        assert_eq!(e.audit_rows(team).await, 1);
        e.assert_unreadable(team, &sealed).await;
        assert_eq!(e.dek_rows(other).await, 1);
        assert_eq!(
            e.sealer()
                .await
                .open(other, AAD, &other_sealed)
                .await
                .unwrap()
                .as_slice(),
            PLAIN
        );
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn organization_deletion_shreds_the_key_of_its_system_team() {
    bounded(async {
        let e = env("dek_shred_org").await;
        let org = e.h.org("doomed").await;
        let system: TeamId = TeamId::new(litellm_infra_postgres::ids::from_uuid(
            sqlx::query_scalar!(
                "SELECT id FROM teams WHERE org_id = $1 AND is_system",
                to_uuid(org.ulid())
            )
            .fetch_one(&e.h.pool)
            .await
            .unwrap(),
        ));
        let sealed = e.sealer().await.seal(system, AAD, PLAIN).await.unwrap();
        let (_, kept, _) = e.sealed_team().await;
        let job = job(&e.h.pools, 10);

        e.h.tenancy.delete_org(&e.h.root, org).await.unwrap();
        assert_eq!(e.effect(system).await, Some(false));
        e.run(&job).await.unwrap();

        assert_eq!(e.effect(system).await, Some(true));
        assert_eq!(e.dek_rows(system).await, 0);
        e.assert_unreadable(system, &sealed).await;
        assert_eq!(e.dek_rows(kept).await, 1);
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn every_open_operation_state_blocks_the_shred_until_it_settles() {
    bounded(async {
        let e = env("dek_shred_open_ops").await;
        let job = job(&e.h.pools, 10);
        for state in ["reserved", "dispatched", "async_pending", "uncertain"] {
            let (org, team, sealed) = e.sealed_team().await;
            e.delete(team).await;
            insert_op(&e.h.pool, e.catalog, org, team, state).await;

            e.run(&job).await.unwrap();
            assert_eq!(e.dek_rows(team).await, 1, "{state} must block the shred");
            assert_eq!(e.effect(team).await, Some(false), "{state}");
            assert_eq!(
                e.sealer()
                    .await
                    .open(team, AAD, &sealed)
                    .await
                    .unwrap()
                    .as_slice(),
                PLAIN,
                "{state}"
            );

            e.settle_all_operations(team).await;
            e.run(&job).await.unwrap();
            assert_eq!(e.dek_rows(team).await, 0, "{state} settled");
            assert_eq!(e.effect(team).await, Some(true), "{state} settled");
        }
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn a_resource_that_is_not_deleted_or_orphaned_blocks_the_shred() {
    bounded(async {
        let e = env("dek_shred_resources").await;
        let job = job(&e.h.pools, 10);
        for state in ["creating", "active", "deleting"] {
            let (org, team, _) = e.sealed_team().await;
            let resource = e.resource(org, team, state).await;
            e.delete(team).await;

            e.run(&job).await.unwrap();
            assert_eq!(e.dek_rows(team).await, 1, "{state} must block the shred");
            assert_eq!(e.effect(team).await, Some(false), "{state}");

            e.set_resource_state(&resource, "deleted").await;
            e.run(&job).await.unwrap();
            assert_eq!(e.dek_rows(team).await, 0, "{state} then deleted");
        }
        let (org, team, _) = e.sealed_team().await;
        e.resource(org, team, "orphaned").await;
        e.resource(org, team, "deleted").await;
        e.delete(team).await;
        e.run(&job).await.unwrap();
        assert_eq!(
            e.dek_rows(team).await,
            0,
            "orphaned and deleted do not block"
        );
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn a_resource_written_concurrently_with_the_job_blocks_the_shred() {
    bounded(async {
        let e = env("dek_shred_concurrent").await;
        let (org, team, sealed) = e.sealed_team().await;
        let key = insert_key(&e.h.pool, org, team, Owner::User(e.user)).await;
        e.delete(team).await;
        let job = job(&e.h.pools, 10);
        let repo = PgDekShredRepo::new(&e.h.pools);
        let lease = e.lease(&job).await;

        let writer_pool = e.h.db.pool().await.unwrap();
        let mut writer = writer_pool.begin().await.unwrap();
        let id = format!("file-lgw_{}", Ulid::new());
        sqlx::query!(
            "INSERT INTO managed_resources
               (id, internal_id, kind, team_id, owner_user_id, key_id, state)
             VALUES ($1, gen_random_uuid(), 'file', $2, $3, $4, 'active')",
            id,
            to_uuid(team.ulid()),
            to_uuid(e.user.ulid()),
            to_uuid(key.ulid())
        )
        .execute(&mut *writer)
        .await
        .unwrap();

        assert_eq!(
            repo.shred(&lease, team).await.unwrap(),
            ShredOutcome::Blocked(ShredBlock::Busy)
        );
        assert_eq!(e.dek_rows(team).await, 1);

        writer.commit().await.unwrap();
        assert_eq!(
            repo.shred(&lease, team).await.unwrap(),
            ShredOutcome::Blocked(ShredBlock::ResourcesRemain(1))
        );
        assert_eq!(
            e.sealer()
                .await
                .open(team, AAD, &sealed)
                .await
                .unwrap()
                .as_slice(),
            PLAIN
        );

        e.set_resource_state(&id, "deleted").await;
        assert_eq!(
            repo.shred(&lease, team).await.unwrap(),
            ShredOutcome::Shredded
        );
        assert_eq!(e.dek_rows(team).await, 0);
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn a_rolled_back_concurrent_write_does_not_block_the_shred() {
    bounded(async {
        let e = env("dek_shred_rollback").await;
        let (org, team, _) = e.sealed_team().await;
        let key = insert_key(&e.h.pool, org, team, Owner::User(e.user)).await;
        e.delete(team).await;
        let job = job(&e.h.pools, 10);
        let repo = PgDekShredRepo::new(&e.h.pools);
        let lease = e.lease(&job).await;

        let writer_pool = e.h.db.pool().await.unwrap();
        let mut writer = writer_pool.begin().await.unwrap();
        insert_resource_in(&mut writer, team, key.ulid(), e.user).await;
        assert_eq!(
            repo.shred(&lease, team).await.unwrap(),
            ShredOutcome::Blocked(ShredBlock::Busy)
        );
        writer.rollback().await.unwrap();

        assert_eq!(
            repo.shred(&lease, team).await.unwrap(),
            ShredOutcome::Shredded
        );
        e.close().await;
    })
    .await;
}

async fn insert_resource_in(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    team: TeamId,
    key: Ulid,
    user: UserId,
) {
    sqlx::query!(
        "INSERT INTO managed_resources
           (id, internal_id, kind, team_id, owner_user_id, key_id, state)
         VALUES ($1, gen_random_uuid(), 'file', $2, $3, $4, 'active')",
        format!("file-lgw_{}", Ulid::new()),
        to_uuid(team.ulid()),
        to_uuid(user.ulid()),
        to_uuid(key)
    )
    .execute(&mut **tx)
    .await
    .unwrap();
}

#[tokio::test]
#[serial(pg_heavy)]
async fn repeated_runs_shred_once() {
    bounded(async {
        let e = env("dek_shred_idempotent").await;
        let (_, team, sealed) = e.sealed_team().await;
        e.delete(team).await;
        let job = job(&e.h.pools, 10);
        let repo = PgDekShredRepo::new(&e.h.pools);

        e.run(&job).await.unwrap();
        let completed = completed_at(&e.h.pool, team).await;
        e.run(&job).await.unwrap();
        e.run(&job).await.unwrap();

        assert_eq!(completed_at(&e.h.pool, team).await, completed);
        assert_eq!(e.audit_rows(team).await, 1);
        assert_eq!(
            repo.shred(&e.lease(&job).await, team).await.unwrap(),
            ShredOutcome::AlreadyDone
        );
        e.assert_unreadable(team, &sealed).await;
        e.close().await;
    })
    .await;
}

async fn completed_at(pool: &PgPool, team: TeamId) -> Option<i64> {
    sqlx::query_scalar!(
        "SELECT (extract(epoch from completed_at) * 1000000)::bigint AS micros
           FROM deferred_effects WHERE kind = 'dek_crypto_shred' AND team_id = $1",
        to_uuid(team.ulid())
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

#[tokio::test]
#[serial(pg_heavy)]
async fn a_failed_completion_rolls_the_key_destruction_back() {
    bounded(async {
        let e = env("dek_shred_atomic").await;
        let (_, team, sealed) = e.sealed_team().await;
        e.delete(team).await;
        let job = job(&e.h.pools, 10);
        sqlx::query!(
            "CREATE FUNCTION refuse_completion() RETURNS trigger LANGUAGE plpgsql AS
               $$ BEGIN RAISE EXCEPTION 'completion refused'; END $$"
        )
        .execute(&e.h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "CREATE TRIGGER refuse_completion BEFORE UPDATE ON deferred_effects
               FOR EACH ROW EXECUTE FUNCTION refuse_completion()"
        )
        .execute(&e.h.pool)
        .await
        .unwrap();

        assert!(e.run(&job).await.is_err());
        assert_eq!(
            e.dek_rows(team).await,
            1,
            "the key outlives a failed completion"
        );
        assert_eq!(e.effect(team).await, Some(false));
        assert_eq!(e.audit_rows(team).await, 0);
        assert_eq!(
            e.sealer()
                .await
                .open(team, AAD, &sealed)
                .await
                .unwrap()
                .as_slice(),
            PLAIN
        );

        sqlx::query!("DROP TRIGGER refuse_completion ON deferred_effects")
            .execute(&e.h.pool)
            .await
            .unwrap();
        e.run(&job).await.unwrap();
        assert_eq!(e.dek_rows(team).await, 0);
        assert_eq!(e.effect(team).await, Some(true));
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn a_recorded_effect_survives_a_restart_and_is_shredded_by_the_next_leader() {
    bounded(async {
        let e = env("dek_shred_restart").await;
        let (_, team, _) = e.sealed_team().await;
        e.delete(team).await;
        let url = e.h.db.url();
        let Env { h, lock, .. } = e;
        let Harness {
            db, pool, pools, ..
        } = h;
        lock.close().await;
        pool.close().await;
        pools.close().await.unwrap();

        let cfg = PoolsConfig {
            url: SecretValue::new(url.clone()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(5),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: "litellm-test-dek-shred-restart".to_owned(),
            close_timeout: Duration::from_secs(30),
        };
        let restarted = PgPools::connect(&cfg).await.unwrap();
        let lock = lock_on(&url, &restarted).await;
        let job = job(&restarted, 10);
        let lease = lock.try_acquire(Job::name(&job)).await.unwrap().unwrap();
        Job::run_once(&job, &lease).await.unwrap();

        let pool = db.pool().await.unwrap();
        let rows = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM team_deks WHERE team_id = $1"#,
            to_uuid(team.ulid())
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(rows, 0);
        lock.close().await;
        pool.close().await;
        restarted.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn a_deposed_leader_shreds_nothing() {
    bounded(async {
        let e = env("dek_shred_fenced").await;
        let (_, team, _) = e.sealed_team().await;
        e.delete(team).await;
        let job = job(&e.h.pools, 10);
        let stale = e.lock.try_acquire(Job::name(&job)).await.unwrap().unwrap();
        e.lock.release(&stale).await.unwrap();
        let _current = e.lock.try_acquire(Job::name(&job)).await.unwrap().unwrap();

        assert!(matches!(
            Job::run_once(&job, &stale).await,
            Err(JobError::Fenced { .. })
        ));
        assert!(matches!(
            PgDekShredRepo::new(&e.h.pools).shred(&stale, team).await,
            Err(DekRepoError::Fenced(_))
        ));
        assert_eq!(e.dek_rows(team).await, 1);
        assert_eq!(e.effect(team).await, Some(false));
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn only_deleted_and_settled_teams_lose_their_keys() {
    bounded(async {
        let e = env("dek_shred_isolation").await;
        let (_, gone, _) = e.sealed_team().await;
        let (_, live, live_sealed) = e.sealed_team().await;
        let (org, busy, busy_sealed) = e.sealed_team().await;
        let (_, forced, forced_sealed) = e.sealed_team().await;
        e.delete(gone).await;
        e.delete(busy).await;
        insert_op(&e.h.pool, e.catalog, org, busy, "reserved").await;
        sqlx::query!(
            "INSERT INTO deferred_effects (kind, team_id) VALUES ('dek_crypto_shred', $1)",
            to_uuid(forced.ulid())
        )
        .execute(&e.h.pool)
        .await
        .unwrap();
        let job = job(&e.h.pools, 10);
        let repo = PgDekShredRepo::new(&e.h.pools);

        e.run(&job).await.unwrap();

        assert_eq!(e.dek_rows(gone).await, 0);
        for (team, sealed) in [
            (live, &live_sealed),
            (busy, &busy_sealed),
            (forced, &forced_sealed),
        ] {
            assert_eq!(e.dek_rows(team).await, 1);
            assert_eq!(
                e.sealer()
                    .await
                    .open(team, AAD, sealed)
                    .await
                    .unwrap()
                    .as_slice(),
                PLAIN
            );
        }
        assert_eq!(e.effect(live).await, None);
        assert_eq!(
            repo.shred(&e.lease(&job).await, forced).await.unwrap(),
            ShredOutcome::Blocked(ShredBlock::TeamLive)
        );
        assert_eq!(
            repo.shred(&e.lease(&job).await, busy).await.unwrap(),
            ShredOutcome::Blocked(ShredBlock::OpenOperations(1))
        );
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn a_deleted_team_gets_no_new_key_and_a_live_team_still_does() {
    bounded(async {
        let e = env("dek_shred_no_new_key").await;
        let (_, gone) = e.team().await;
        let (_, live) = e.team().await;
        e.delete(gone).await;
        let sealer = e.sealer().await;

        assert!(matches!(
            sealer.seal(gone, AAD, PLAIN).await,
            Err(SealError::Dek(TeamDekError::TeamDeleted))
        ));
        assert_eq!(e.dek_rows(gone).await, 0);
        sealer.seal(live, AAD, PLAIN).await.unwrap();
        assert_eq!(e.dek_rows(live).await, 1);
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn a_team_that_never_had_a_key_completes_its_effect() {
    bounded(async {
        let e = env("dek_shred_keyless").await;
        let (_, team) = e.team().await;
        e.delete(team).await;
        let job = job(&e.h.pools, 10);

        e.run(&job).await.unwrap();

        assert_eq!(e.effect(team).await, Some(true));
        assert_eq!(e.audit_rows(team).await, 1);
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn blocked_teams_do_not_starve_later_ones() {
    bounded(async {
        let e = env("dek_shred_paging").await;
        let mut teams = Vec::new();
        for n in 0..4 {
            let (org, team, _) = e.sealed_team().await;
            e.delete(team).await;
            if n < 2 {
                insert_op(&e.h.pool, e.catalog, org, team, "reserved").await;
            }
            teams.push(team);
        }
        let job = job(&e.h.pools, 1);

        e.run(&job).await.unwrap();

        let mut remaining = Vec::new();
        for team in &teams {
            remaining.push(e.dek_rows(*team).await);
        }
        let mut sorted = remaining.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![0, 0, 1, 1], "{remaining:?}");
        for team in &teams {
            let blocked = e.dek_rows(*team).await == 1;
            assert_eq!(e.effect(*team).await, Some(!blocked));
        }
        e.close().await;
    })
    .await;
}

const SECRET: &[u8] = b"sk-org-private";

impl Env {
    /// A credential owned by `org`, sealed under the active KEK the way the credential service
    /// seals one (AAD `credential:<id>`).
    async fn org_credential(&self, org: OrgId, name: &str) -> CredentialId {
        let id = CredentialId::new(Ulid::new());
        let sealed = Envelope::seal(&self.ring(), &kek(), &credential_aad(id), SECRET).unwrap();
        PgCredentialRepo::new(&self.h.pools)
            .insert(&NewCredential {
                id,
                scope: ConfigScope::Org(org),
                owner_user: None,
                name: name.to_owned(),
                kind: CredentialKind::ApiKey,
                allowed_provider: Some("openai".to_owned()),
                allowed_origins: vec!["https://api.openai.com".to_owned()],
                sealed,
            })
            .await
            .unwrap();
        id
    }

    async fn stored_credential(&self, id: CredentialId) -> (SealedRecord, bool) {
        let row = sqlx::query!(
            r#"SELECT kek_id, wrapped_dek, ciphertext, shredded_at IS NOT NULL AS "shredded!"
                 FROM credentials WHERE id = $1"#,
            to_uuid(id.ulid())
        )
        .fetch_one(&self.h.pool)
        .await
        .unwrap();
        let sealed = SealedRecord {
            kek_id: KekId(row.kek_id),
            wrapped_dek: row.wrapped_dek,
            ciphertext: row.ciphertext,
        };
        (sealed, row.shredded)
    }

    async fn assert_credential_readable(&self, id: CredentialId) {
        let (sealed, shredded) = self.stored_credential(id).await;
        assert!(!shredded);
        assert_eq!(
            Envelope::open(&self.ring(), &sealed, &credential_aad(id))
                .unwrap()
                .as_slice(),
            SECRET
        );
    }

    async fn assert_credential_shredded(&self, id: CredentialId) {
        let (sealed, shredded) = self.stored_credential(id).await;
        assert!(shredded);
        assert!(sealed.wrapped_dek.is_empty());
        assert!(sealed.ciphertext.is_empty());
        assert!(Envelope::open(&self.ring(), &sealed, &credential_aad(id)).is_err());
    }

    async fn org_effect(&self, org: OrgId) -> Option<bool> {
        sqlx::query_scalar!(
            r#"SELECT completed_at IS NOT NULL AS "done!" FROM deferred_effects
                WHERE kind = 'org_credential_shred' AND org_id = $1"#,
            to_uuid(org.ulid())
        )
        .fetch_optional(&self.h.pool)
        .await
        .unwrap()
    }

    async fn org_audit_rows(&self, org: OrgId) -> Vec<serde_json::Value> {
        sqlx::query_scalar!(
            "SELECT details FROM audit_log
              WHERE action = 'organization.credential_shred' AND target_id = $1",
            org.to_string()
        )
        .fetch_all(&self.h.pool)
        .await
        .unwrap()
    }

    async fn delete_org(&self, org: OrgId) {
        self.h.tenancy.delete_org(&self.h.root, org).await.unwrap();
    }
}

#[tokio::test]
#[serial(pg_heavy)]
async fn organization_deletion_shreds_its_private_credentials_and_leaves_other_orgs_readable() {
    bounded(async {
        let e = env("dek_shred_org_credentials").await;
        let doomed = e.h.org(&format!("doomed-{}", Ulid::new())).await;
        let kept = e.h.org(&format!("kept-{}", Ulid::new())).await;
        let first = e.org_credential(doomed, "first").await;
        let second = e.org_credential(doomed, "second").await;
        let other = e.org_credential(kept, "other").await;
        let job = job(&e.h.pools, 10);

        assert_eq!(e.org_effect(doomed).await, None);
        e.delete_org(doomed).await;
        assert_eq!(e.org_effect(doomed).await, Some(false));
        e.assert_credential_readable(first).await;

        e.run(&job).await.unwrap();

        assert_eq!(e.org_effect(doomed).await, Some(true));
        e.assert_credential_shredded(first).await;
        e.assert_credential_shredded(second).await;
        assert_eq!(
            e.org_audit_rows(doomed).await,
            vec![serde_json::json!({ "credentials": 2 })]
        );
        assert_eq!(e.org_effect(kept).await, None);
        e.assert_credential_readable(other).await;
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn org_credentials_outlive_a_team_whose_shred_is_blocked_and_go_with_it() {
    bounded(async {
        let e = env("dek_shred_org_credentials_wait").await;
        let (org, team) = e.team().await;
        let credential = e.org_credential(org, "deployment").await;
        let resource = e.resource(org, team, "deleting").await;
        e.delete(team).await;
        e.delete_org(org).await;
        let job = job(&e.h.pools, 10);
        let repo = PgDekShredRepo::new(&e.h.pools);

        e.run(&job).await.unwrap();
        assert_eq!(e.effect(team).await, Some(false));
        assert_eq!(e.org_effect(org).await, Some(false));
        assert_eq!(
            repo.shred_org_credentials(&e.lease(&job).await, org)
                .await
                .unwrap(),
            ShredOutcome::Blocked(ShredBlock::TeamShredsPending(1))
        );
        e.assert_credential_readable(credential).await;
        assert!(e.org_audit_rows(org).await.is_empty());

        e.set_resource_state(&resource, "deleted").await;
        e.run(&job).await.unwrap();

        assert_eq!(e.effect(team).await, Some(true));
        assert_eq!(e.org_effect(org).await, Some(true));
        e.assert_credential_shredded(credential).await;
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn repeated_runs_shred_org_credentials_once() {
    bounded(async {
        let e = env("dek_shred_org_credentials_idempotent").await;
        let org = e.h.org(&format!("org-{}", Ulid::new())).await;
        let credential = e.org_credential(org, "c").await;
        e.delete_org(org).await;
        let job = job(&e.h.pools, 10);
        let repo = PgDekShredRepo::new(&e.h.pools);

        e.run(&job).await.unwrap();
        let version = sqlx::query_scalar!(
            "SELECT version FROM credentials WHERE id = $1",
            to_uuid(credential.ulid())
        )
        .fetch_one(&e.h.pool)
        .await
        .unwrap();
        e.run(&job).await.unwrap();

        assert_eq!(
            repo.shred_org_credentials(&e.lease(&job).await, org)
                .await
                .unwrap(),
            ShredOutcome::AlreadyDone
        );
        assert_eq!(e.org_audit_rows(org).await.len(), 1);
        assert_eq!(
            sqlx::query_scalar!(
                "SELECT version FROM credentials WHERE id = $1",
                to_uuid(credential.ulid())
            )
            .fetch_one(&e.h.pool)
            .await
            .unwrap(),
            version
        );
        e.assert_credential_shredded(credential).await;
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn a_failed_org_completion_rolls_the_credential_shred_back() {
    bounded(async {
        let e = env("dek_shred_org_credentials_atomic").await;
        let org = e.h.org(&format!("org-{}", Ulid::new())).await;
        let credential = e.org_credential(org, "c").await;
        e.delete_org(org).await;
        let job = job(&e.h.pools, 10);
        sqlx::query!(
            "CREATE FUNCTION refuse_org_completion() RETURNS trigger LANGUAGE plpgsql AS
               $$ BEGIN
                    IF NEW.kind = 'org_credential_shred' THEN
                      RAISE EXCEPTION 'completion refused';
                    END IF;
                    RETURN NEW;
                  END $$"
        )
        .execute(&e.h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "CREATE TRIGGER refuse_org_completion BEFORE UPDATE ON deferred_effects
               FOR EACH ROW EXECUTE FUNCTION refuse_org_completion()"
        )
        .execute(&e.h.pool)
        .await
        .unwrap();

        assert!(e.run(&job).await.is_err());
        assert_eq!(e.org_effect(org).await, Some(false));
        assert!(e.org_audit_rows(org).await.is_empty());
        e.assert_credential_readable(credential).await;

        sqlx::query!("DROP TRIGGER refuse_org_completion ON deferred_effects")
            .execute(&e.h.pool)
            .await
            .unwrap();
        e.run(&job).await.unwrap();
        assert_eq!(e.org_effect(org).await, Some(true));
        e.assert_credential_shredded(credential).await;
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn a_locked_or_live_org_keeps_its_credentials() {
    bounded(async {
        let e = env("dek_shred_org_credentials_blocked").await;
        let busy = e.h.org(&format!("busy-{}", Ulid::new())).await;
        let live = e.h.org(&format!("live-{}", Ulid::new())).await;
        let busy_credential = e.org_credential(busy, "c").await;
        let live_credential = e.org_credential(live, "c").await;
        e.delete_org(busy).await;
        sqlx::query!(
            "INSERT INTO deferred_effects (kind, org_id) VALUES ('org_credential_shred', $1)",
            to_uuid(live.ulid())
        )
        .execute(&e.h.pool)
        .await
        .unwrap();
        let job = job(&e.h.pools, 10);
        let repo = PgDekShredRepo::new(&e.h.pools);
        let lease = e.lease(&job).await;

        let writer_pool = e.h.db.pool().await.unwrap();
        let mut writer = writer_pool.begin().await.unwrap();
        sqlx::query!(
            "SELECT id FROM organizations WHERE id = $1 FOR KEY SHARE",
            to_uuid(busy.ulid())
        )
        .fetch_one(&mut *writer)
        .await
        .unwrap();
        assert_eq!(
            repo.shred_org_credentials(&lease, busy).await.unwrap(),
            ShredOutcome::Blocked(ShredBlock::Busy)
        );
        e.assert_credential_readable(busy_credential).await;
        writer.rollback().await.unwrap();

        assert_eq!(
            repo.shred_org_credentials(&lease, live).await.unwrap(),
            ShredOutcome::Blocked(ShredBlock::OrgLive)
        );

        e.run(&job).await.unwrap();
        e.assert_credential_shredded(busy_credential).await;
        assert_eq!(e.org_effect(live).await, Some(false));
        e.assert_credential_readable(live_credential).await;
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn a_deposed_leader_shreds_no_org_credential() {
    bounded(async {
        let e = env("dek_shred_org_credentials_fenced").await;
        let org = e.h.org(&format!("org-{}", Ulid::new())).await;
        let credential = e.org_credential(org, "c").await;
        e.delete_org(org).await;
        let job = job(&e.h.pools, 10);
        let stale = e.lock.try_acquire(Job::name(&job)).await.unwrap().unwrap();
        e.lock.release(&stale).await.unwrap();
        let _current = e.lock.try_acquire(Job::name(&job)).await.unwrap().unwrap();

        assert!(matches!(
            PgDekShredRepo::new(&e.h.pools)
                .shred_org_credentials(&stale, org)
                .await,
            Err(DekRepoError::Fenced(_))
        ));
        assert_eq!(e.org_effect(org).await, Some(false));
        e.assert_credential_readable(credential).await;
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn a_shredded_credential_is_left_out_of_the_kek_rewrap() {
    bounded(async {
        let e = env("dek_shred_org_credentials_rewrap").await;
        let doomed = e.h.org(&format!("doomed-{}", Ulid::new())).await;
        let kept = e.h.org(&format!("kept-{}", Ulid::new())).await;
        let shredded = e.org_credential(doomed, "c").await;
        let live = e.org_credential(kept, "c").await;
        e.delete_org(doomed).await;
        let job = job(&e.h.pools, 10);
        e.run(&job).await.unwrap();

        let lease = e.lease(&job).await;
        let rows = PgWrappedDekRepo::new(&e.h.pools)
            .next_batch(&lease, &KekId("k2".to_owned()), 1000)
            .await
            .unwrap();
        let credentials: Vec<DekRowId> = rows
            .iter()
            .map(|row| row.id)
            .filter(|id| matches!(id, DekRowId::Credential(_)))
            .collect();
        assert!(credentials.contains(&DekRowId::Credential(live)));
        assert!(!credentials.contains(&DekRowId::Credential(shredded)));
        e.close().await;
    })
    .await;
}

impl Env {
    /// A deployment private to `org`, in a model group of `org`.
    async fn private_deployment(&self, org: OrgId) -> sqlx::types::Uuid {
        let group = to_uuid(Ulid::new());
        sqlx::query!(
            "INSERT INTO model_groups (id, owner_org, name) VALUES ($1, $2, $3)",
            group,
            to_uuid(org.ulid()),
            format!("group-{group}")
        )
        .execute(&self.h.pool)
        .await
        .unwrap();
        let deployment = to_uuid(Ulid::new());
        sqlx::query!(
            "INSERT INTO deployments (id, model_group_id, owner_org, provider, endpoint, upstream_model)
             VALUES ($1, $2, $3, 'openai', '{}'::jsonb, 'gpt-test')",
            deployment,
            group,
            to_uuid(org.ulid())
        )
        .execute(&self.h.pool)
        .await
        .unwrap();
        deployment
    }

    async fn bind(&self, resource: &str, deployment: sqlx::types::Uuid, state: &str) {
        sqlx::query!(
            "INSERT INTO managed_resource_bindings
               (resource_id, deployment_id, provider_resource_id_enc, state)
             VALUES ($1, $2, '\\x01', $3)",
            resource,
            deployment,
            state
        )
        .execute(&self.h.pool)
        .await
        .unwrap();
    }

    /// An organization whose deleted team left a `deleting` file bound in `binding` state on a
    /// deployment private to the organization.
    async fn bound_org(&self, binding: &str) -> (OrgId, String) {
        let (org, team) = self.team().await;
        let resource = self.resource(org, team, "deleting").await;
        self.delete(team).await;
        let deployment = self.private_deployment(org).await;
        self.bind(&resource, deployment, binding).await;
        (org, resource)
    }

    async fn org_live(&self, org: OrgId) -> bool {
        sqlx::query_scalar!(
            r#"SELECT deleted_at IS NULL AS "live!" FROM organizations WHERE id = $1"#,
            to_uuid(org.ulid())
        )
        .fetch_one(&self.h.pool)
        .await
        .unwrap()
    }

    async fn org_delete_audits(&self, org: OrgId) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log
                WHERE action = 'organization.delete' AND target_id = $1"#,
            org.to_string()
        )
        .fetch_one(&self.h.pool)
        .await
        .unwrap()
    }
}

#[tokio::test]
#[serial(pg_heavy)]
async fn org_deletion_is_refused_while_a_private_deployment_holds_a_live_binding() {
    bounded(async {
        let e = env("org_delete_bound_deployments").await;
        for state in ["creating", "active", "deleting"] {
            let (org, resource) = e.bound_org(state).await;
            assert_eq!(
                e.h.tenancy.delete_org(&e.h.root, org).await,
                Err(TenancyError::ResourceBindings {
                    count: 1,
                    kinds: vec!["file".to_owned()],
                }),
                "{state}"
            );
            assert!(e.org_live(org).await, "{state}: nothing was written");
            assert_eq!(e.org_delete_audits(org).await, 0, "{state}");
            assert_eq!(e.org_effect(org).await, None, "{state}");

            e.set_resource_state(&resource, "deleted").await;
            e.delete_org(org).await;
            assert!(
                !e.org_live(org).await,
                "{state}: allowed once the resource is deleted"
            );
            assert_eq!(e.org_delete_audits(org).await, 1, "{state}");
        }
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn bindings_that_ended_or_belong_to_other_orgs_do_not_block_an_org_deletion() {
    bounded(async {
        let e = env("org_delete_bound_other").await;
        let (blocked, _) = e.bound_org("active").await;
        for state in ["deleted", "failed"] {
            let (org, _) = e.bound_org(state).await;
            e.delete_org(org).await;
            assert!(!e.org_live(org).await, "{state}");
        }
        let (org, team) = e.team().await;
        let resource = e.resource(org, team, "deleting").await;
        e.delete(team).await;
        let foreign = e.private_deployment(blocked).await;
        e.bind(&resource, foreign, "active").await;
        e.delete_org(org).await;
        assert!(
            !e.org_live(org).await,
            "a copy on another org's deployment is not this org's"
        );
        assert!(matches!(
            e.h.tenancy.delete_org(&e.h.root, blocked).await,
            Err(TenancyError::ResourceBindings { count: 2, .. })
        ));
        assert!(e.org_live(blocked).await);
        e.close().await;
    })
    .await;
}

impl Env {
    /// A `pending` lost provider copy of `resource` (owned by `team`) on `deployment`, reached with
    /// the credentials of `credential_owner`.
    async fn lost_copy(
        &self,
        resource: &str,
        team: TeamId,
        credential_owner: Option<OrgId>,
        deployment: sqlx::types::Uuid,
    ) -> sqlx::types::Uuid {
        let id = to_uuid(Ulid::new());
        sqlx::query!(
            "INSERT INTO lost_provider_copies
               (id, resource_id, kind, team_id, owner_org, deployment_id, provider,
                provider_object_enc, next_attempt_at)
             VALUES ($1, $2, 'file', $3, $4, $5, 'openai', '\\x01', now())",
            id,
            resource,
            to_uuid(team.ulid()),
            credential_owner.map(|org| to_uuid(org.ulid())),
            deployment
        )
        .execute(&self.h.pool)
        .await
        .unwrap();
        id
    }

    async fn end_lost_copy(&self, id: sqlx::types::Uuid) {
        sqlx::query!(
            "UPDATE lost_provider_copies SET state = 'deleted' WHERE id = $1",
            id
        )
        .execute(&self.h.pool)
        .await
        .unwrap();
    }
}

#[tokio::test]
#[serial(pg_heavy)]
async fn a_pending_lost_copy_holds_the_team_key_shred_until_it_ends() {
    bounded(async {
        let e = env("dek_shred_lost_copy_team").await;
        let (org, team, sealed) = e.sealed_team().await;
        let resource = e.resource(org, team, "deleted").await;
        let deployment = e.private_deployment(org).await;
        let lost = e.lost_copy(&resource, team, Some(org), deployment).await;
        e.delete(team).await;
        let job = job(&e.h.pools, 10);
        let repo = PgDekShredRepo::new(&e.h.pools);

        e.run(&job).await.unwrap();
        assert_eq!(e.dek_rows(team).await, 1);
        assert_eq!(
            repo.shred(&e.lease(&job).await, team).await.unwrap(),
            ShredOutcome::Blocked(ShredBlock::LostCopiesPending(1))
        );
        assert_eq!(
            e.sealer()
                .await
                .open(team, AAD, &sealed)
                .await
                .unwrap()
                .as_slice(),
            PLAIN,
            "the lost copy's provider id stays readable for its retry"
        );

        e.end_lost_copy(lost).await;
        e.run(&job).await.unwrap();
        assert_eq!(e.dek_rows(team).await, 0);
        assert_eq!(e.effect(team).await, Some(true));
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn a_pending_lost_copy_on_the_org_credentials_holds_the_org_credential_shred() {
    bounded(async {
        let e = env("dek_shred_lost_copy_org").await;
        let doomed = e.h.org(&format!("doomed-{}", Ulid::new())).await;
        let credential = e.org_credential(doomed, "c").await;
        let deployment = e.private_deployment(doomed).await;
        e.delete_org(doomed).await;
        // A copy made with the deleted organization's credentials by a team of another
        // organization: its team's own shred does not hold the organization's.
        let (other_org, other_team) = e.team().await;
        let resource = e.resource(other_org, other_team, "deleted").await;
        let lost = e
            .lost_copy(&resource, other_team, Some(doomed), deployment)
            .await;
        let job = job(&e.h.pools, 10);
        let repo = PgDekShredRepo::new(&e.h.pools);

        e.run(&job).await.unwrap();
        assert_eq!(e.org_effect(doomed).await, Some(false));
        assert_eq!(
            repo.shred_org_credentials(&e.lease(&job).await, doomed)
                .await
                .unwrap(),
            ShredOutcome::Blocked(ShredBlock::LostCopiesPending(1))
        );
        e.assert_credential_readable(credential).await;

        e.end_lost_copy(lost).await;
        e.run(&job).await.unwrap();
        assert_eq!(e.org_effect(doomed).await, Some(true));
        e.assert_credential_shredded(credential).await;
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial(pg_heavy)]
async fn a_pending_lost_copy_on_a_private_deployment_refuses_the_org_deletion() {
    bounded(async {
        let e = env("org_delete_lost_copy").await;
        let (org, team) = e.team().await;
        let resource = e.resource(org, team, "deleted").await;
        e.delete(team).await;
        let deployment = e.private_deployment(org).await;
        let lost = e.lost_copy(&resource, team, Some(org), deployment).await;

        assert_eq!(
            e.h.tenancy.delete_org(&e.h.root, org).await,
            Err(TenancyError::ResourceBindings {
                count: 1,
                kinds: vec!["file".to_owned()],
            })
        );
        assert!(e.org_live(org).await);
        e.end_lost_copy(lost).await;
        e.delete_org(org).await;
        assert!(!e.org_live(org).await);
        e.close().await;
    })
    .await;
}
