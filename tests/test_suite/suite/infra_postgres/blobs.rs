//! Sealed chunked blobs (plan P9 Task 16, design §8.23.4) on real PostgreSQL and the real team
//! sealer: what is stored, what a swapped, reordered or dropped chunk does, and what a failed
//! upload leaves behind.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use futures_util::stream::{self, BoxStream};
use litellm_app::secrets::TeamSealer;
use litellm_domain::ids::{BlobId, TeamId};
use litellm_infra_postgres::blobs::PgBlobStore;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::team_deks::PgTeamDekRepo;
use litellm_infra_secrets::KeyRing;
use litellm_ports::blob::{BlobError, BlobStore, ChunkSealer, PLAIN_CHUNK_BYTES, SealFailure};
use litellm_ports::secrets::{KekId, KekState, KekStore, RewrapPhase};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::TenantFixture;
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use sha2::{Digest, Sha256};
use sqlx::PgPool;
use ulid::Ulid;

use crate::app::router::fixture::World;
use crate::support::bounded;

const ITEM: usize = 1024 * 1024;

type Real = TeamSealer<KeyRing, PgTeamDekRepo>;

struct Recording {
    inner: Real,
    pulled: Arc<AtomicU64>,
    at_seal: Arc<Mutex<Vec<u64>>>,
}

impl ChunkSealer for Recording {
    fn seal<'a>(
        &'a self,
        team: TeamId,
        aad: &'a [u8],
        plain: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, SealFailure>> {
        self.at_seal
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(self.pulled.load(Ordering::SeqCst));
        ChunkSealer::seal(&self.inner, team, aad, plain)
    }

    fn open<'a>(
        &'a self,
        team: TeamId,
        aad: &'a [u8],
        sealed: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, SealFailure>> {
        ChunkSealer::open(&self.inner, team, aad, sealed)
    }
}

struct Env {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    store: PgBlobStore<Recording>,
    pulled: Arc<AtomicU64>,
    at_seal: Arc<Mutex<Vec<u64>>>,
    team: TeamId,
    other_team: TeamId,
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
        application_name: "litellm-test-blob-pools".to_owned(),
        close_timeout: Duration::from_secs(30),
    };
    let pools = PgPools::connect(&cfg).await.unwrap();
    let kek = KekId("k1".to_owned());
    PgKekStore::new(&pools).initialize(&kek).await.unwrap();
    let first = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let second = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let mut raw = [0u8; 32];
    OsRng.fill_bytes(&mut raw);
    let ring = KeyRing::from_material(kek.clone(), SecretValue::new(STANDARD.encode(raw))).unwrap();
    let mut world = World::new();
    world.kek = Some(KekState {
        active: kek,
        target: None,
        phase: RewrapPhase::Idle,
    });
    let inner = TeamSealer::new(
        ring,
        PgTeamDekRepo::new(&pools),
        world.publish().await,
        Duration::from_secs(60),
        16,
    );
    let pulled = Arc::new(AtomicU64::new(0));
    let at_seal = Arc::new(Mutex::new(Vec::new()));
    let store = PgBlobStore::new(
        &pools,
        Recording {
            inner,
            pulled: Arc::clone(&pulled),
            at_seal: Arc::clone(&at_seal),
        },
    );
    Env {
        _db: db,
        pool,
        pools,
        store,
        pulled,
        at_seal,
        team: TeamId::new(first.team),
        other_team: TeamId::new(second.team),
    }
}

impl Env {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    fn items(&self, count: usize, fill: u8) -> BoxStream<'static, Result<Bytes, BlobError>> {
        let pulled = Arc::clone(&self.pulled);
        stream::unfold(0usize, move |sent| {
            let pulled = Arc::clone(&pulled);
            async move {
                (sent < count).then(|| {
                    pulled.fetch_add(ITEM as u64, Ordering::SeqCst);
                    (Ok(Bytes::from(vec![fill; ITEM])), sent + 1)
                })
            }
        })
        .boxed()
    }

    async fn read(&self, team: TeamId, id: BlobId) -> Result<Vec<u8>, BlobError> {
        let mut out = Vec::new();
        let mut chunks = self.store.open(team, id);
        while let Some(chunk) = chunks.next().await {
            out.extend_from_slice(&chunk?);
        }
        Ok(out)
    }

    async fn chunks(&self, id: BlobId) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM blobs WHERE blob_id = $1"#,
            to_uuid(id.ulid())
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }
}

const MAX: u64 = 1 << 40;

#[tokio::test]
async fn a_multi_chunk_body_round_trips_with_its_hash_and_size() {
    bounded(async {
        let env = env("blob_roundtrip").await;
        let reference = env
            .store
            .put(env.team, env.items(10, 7), MAX)
            .await
            .unwrap();
        assert_eq!(reference.size, 10 * ITEM as u64);
        assert_eq!(
            reference.sha256.as_slice(),
            Sha256::digest(vec![7u8; 10 * ITEM]).as_slice()
        );
        assert_eq!(env.chunks(reference.id).await, 3);
        let back = env.read(env.team, reference.id).await.unwrap();
        assert!(back.len() == 10 * ITEM && back.iter().all(|byte| *byte == 7));

        let empty = env
            .store
            .put(env.team, stream::empty().boxed(), MAX)
            .await
            .unwrap();
        assert_eq!(empty.size, 0);
        assert!(env.read(env.team, empty.id).await.unwrap().is_empty());
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn put_streams_without_buffering_the_whole_body() {
    bounded(async {
        let env = env("blob_streams").await;
        env.store
            .put(env.team, env.items(17, 1), MAX)
            .await
            .unwrap();
        let at_seal = env
            .at_seal
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        assert_eq!(at_seal.len(), 5, "17 MiB is four full chunks and a rest");
        for (index, pulled) in at_seal.iter().enumerate() {
            let bound = ((index + 1) * PLAIN_CHUNK_BYTES + ITEM) as u64;
            assert!(
                *pulled <= bound,
                "chunk {index}: {pulled} bytes pulled, bound {bound}"
            );
        }
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn stored_bytes_do_not_contain_the_plaintext() {
    bounded(async {
        let env = env("blob_sealed").await;
        let marker = b"PLAINTEXT-MARKER-0123456789".repeat(100);
        let body = stream::iter(vec![Ok(Bytes::from(marker.clone()))]).boxed();
        let reference = env.store.put(env.team, body, MAX).await.unwrap();
        let stored = sqlx::query_scalar!(
            "SELECT data FROM blobs WHERE blob_id = $1",
            to_uuid(reference.id.ulid())
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert!(stored.len() > marker.len());
        assert!(!stored.windows(16).any(|window| window == &marker[..16]));
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn blob_of_another_team_cannot_be_opened() {
    bounded(async {
        let env = env("blob_team").await;
        let reference = env.store.put(env.team, env.items(1, 3), MAX).await.unwrap();
        assert_eq!(
            env.read(env.other_team, reference.id).await,
            Err(BlobError::NotFound)
        );
        assert!(env.read(env.team, reference.id).await.is_ok());
        env.store
            .delete(env.other_team, reference.id)
            .await
            .unwrap();
        assert_eq!(
            env.chunks(reference.id).await,
            1,
            "another team cannot delete it"
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn chunk_swapped_between_blobs_fails_authentication() {
    bounded(async {
        let env = env("blob_swap").await;
        let first = env.store.put(env.team, env.items(1, 1), MAX).await.unwrap();
        let second = env.store.put(env.team, env.items(1, 2), MAX).await.unwrap();
        sqlx::query!(
            "UPDATE blobs SET data = (SELECT data FROM blobs WHERE blob_id = $2) WHERE blob_id = $1",
            to_uuid(first.id.ulid()),
            to_uuid(second.id.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        assert_eq!(env.read(env.team, first.id).await, Err(BlobError::Seal));
        assert!(env.read(env.team, second.id).await.is_ok());
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn chunk_reordered_inside_a_blob_fails_authentication() {
    bounded(async {
        let env = env("blob_reorder").await;
        let reference = env.store.put(env.team, env.items(9, 5), MAX).await.unwrap();
        let id = to_uuid(reference.id.ulid());
        sqlx::query!(
            "UPDATE blobs SET chunk_no = chunk_no + 1000 WHERE blob_id = $1 AND chunk_no IN (0, 1)",
            id
        )
        .execute(&env.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE blobs SET chunk_no = CASE chunk_no WHEN 1000 THEN 1 ELSE 0 END
              WHERE blob_id = $1 AND chunk_no >= 1000",
            id
        )
        .execute(&env.pool)
        .await
        .unwrap();
        assert_eq!(env.read(env.team, reference.id).await, Err(BlobError::Seal));
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_chunk_dropped_from_the_end_is_detected() {
    bounded(async {
        let env = env("blob_truncate").await;
        let reference = env.store.put(env.team, env.items(9, 5), MAX).await.unwrap();
        sqlx::query!(
            "DELETE FROM blobs WHERE blob_id = $1 AND chunk_no = 2",
            to_uuid(reference.id.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        assert_eq!(env.read(env.team, reference.id).await, Err(BlobError::Seal));
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn put_over_max_bytes_aborts_and_leaves_no_chunks() {
    bounded(async {
        let env = env("blob_max").await;
        let before = env.pulled.load(Ordering::SeqCst);
        let result = env
            .store
            .put(env.team, env.items(12, 9), 6 * ITEM as u64)
            .await;
        assert_eq!(
            result,
            Err(BlobError::TooLarge {
                max: 6 * ITEM as u64
            })
        );
        assert_eq!(
            env.pulled.load(Ordering::SeqCst) - before,
            7 * ITEM as u64,
            "the read stops at the item that crosses the limit"
        );
        let stored = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM blobs"#)
            .fetch_one(&env.pool)
            .await
            .unwrap();
        assert_eq!(stored, 0);

        let failing = stream::iter(vec![
            Ok(Bytes::from(vec![1u8; 5 * ITEM])),
            Err(BlobError::Source),
        ])
        .boxed();
        assert_eq!(
            env.store.put(env.team, failing, MAX).await,
            Err(BlobError::Source)
        );
        let stored = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM blobs"#)
            .fetch_one(&env.pool)
            .await
            .unwrap();
        assert_eq!(stored, 0, "a body that fails halfway leaves nothing either");
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn delete_removes_every_chunk() {
    bounded(async {
        let env = env("blob_delete").await;
        let reference = env.store.put(env.team, env.items(9, 4), MAX).await.unwrap();
        assert_eq!(env.chunks(reference.id).await, 3);
        env.store.delete(env.team, reference.id).await.unwrap();
        assert_eq!(env.chunks(reference.id).await, 0);
        assert_eq!(
            env.read(env.team, reference.id).await,
            Err(BlobError::NotFound)
        );
        let unknown = BlobId::new(Ulid::new());
        env.store.delete(env.team, unknown).await.unwrap();
        env.close().await;
    })
    .await;
}
