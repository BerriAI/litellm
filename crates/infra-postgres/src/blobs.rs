//! Sealed chunked blobs in PostgreSQL (design §8.23.4): `put` is one transaction, so a body that
//! fails or exceeds its limit leaves no chunk behind.

use bytes::{Bytes, BytesMut};
use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use litellm_domain::ids::{BlobId, TeamId};
use litellm_ports::blob::{BlobError, BlobRef, BlobStore, ChunkSealer, PLAIN_CHUNK_BYTES};
use sha2::{Digest, Sha256};
use sqlx::PgPool;
use ulid::Ulid;

use crate::ids::to_uuid;
use crate::pools::PgPools;

pub struct PgBlobStore<S> {
    pool: PgPool,
    sealer: S,
}

impl<S: ChunkSealer> PgBlobStore<S> {
    pub fn new(pools: &PgPools, sealer: S) -> PgBlobStore<S> {
        PgBlobStore {
            pool: pools.admin().clone(),
            sealer,
        }
    }
}

fn db(error: impl std::fmt::Display) -> BlobError {
    BlobError::Db(error.to_string())
}

/// What a chunk is bound to: its blob, its position and whether it ends the blob.
fn aad(blob: BlobId, chunk_no: u32, last: bool) -> [u8; 21] {
    let mut out = [0u8; 21];
    out[..16].copy_from_slice(&blob.ulid().to_bytes());
    out[16..20].copy_from_slice(&chunk_no.to_be_bytes());
    out[20] = u8::from(last);
    out
}

struct Writer<'a, S> {
    store: &'a PgBlobStore<S>,
    tx: sqlx::Transaction<'a, sqlx::Postgres>,
    team: TeamId,
    blob: BlobId,
    next: u32,
}

impl<S: ChunkSealer> Writer<'_, S> {
    async fn write(&mut self, plain: &[u8], last: bool) -> Result<(), BlobError> {
        let aad = aad(self.blob, self.next, last);
        let sealed = self
            .store
            .sealer
            .seal(self.team, &aad, plain)
            .await
            .map_err(|_| BlobError::Seal)?;
        let chunk_no = i32::try_from(self.next).map_err(db)?;
        sqlx::query!(
            "INSERT INTO blobs (blob_id, chunk_no, data, sealed_by_team) VALUES ($1, $2, $3, $4)",
            to_uuid(self.blob.ulid()),
            chunk_no,
            sealed,
            to_uuid(self.team.ulid())
        )
        .execute(&mut *self.tx)
        .await
        .map_err(db)?;
        self.next += 1;
        Ok(())
    }
}

impl<S: ChunkSealer> BlobStore for PgBlobStore<S> {
    async fn put<'a>(
        &'a self,
        team: TeamId,
        mut body: BoxStream<'a, Result<Bytes, BlobError>>,
        max_bytes: u64,
    ) -> Result<BlobRef, BlobError> {
        let blob = BlobId::new(Ulid::new());
        let tx = self.pool.begin().await.map_err(db)?;
        let mut writer = Writer {
            store: self,
            tx,
            team,
            blob,
            next: 0,
        };
        let mut hasher = Sha256::new();
        let mut size: u64 = 0;
        let mut pending = BytesMut::new();
        while let Some(chunk) = body.next().await {
            let chunk = chunk.map_err(|_| BlobError::Source)?;
            size = size
                .checked_add(u64::try_from(chunk.len()).map_err(db)?)
                .filter(|total| *total <= max_bytes)
                .ok_or(BlobError::TooLarge { max: max_bytes })?;
            hasher.update(&chunk);
            pending.extend_from_slice(&chunk);
            while pending.len() > PLAIN_CHUNK_BYTES {
                let full = pending.split_to(PLAIN_CHUNK_BYTES);
                writer.write(&full, false).await?;
            }
        }
        writer.write(&pending, true).await?;
        writer.tx.commit().await.map_err(db)?;
        Ok(BlobRef {
            id: blob,
            sha256: hasher.finalize().into(),
            size,
        })
    }

    fn open<'a>(&'a self, team: TeamId, id: BlobId) -> BoxStream<'a, Result<Bytes, BlobError>> {
        struct State {
            next: u32,
            ahead: Option<Option<Vec<u8>>>,
            done: bool,
        }
        let state = State {
            next: 0,
            ahead: None,
            done: false,
        };
        Box::pin(stream::try_unfold(state, move |mut state| async move {
            if state.done {
                return Ok(None);
            }
            let current = match state.ahead.take() {
                Some(row) => row,
                None => self.fetch(team, id, state.next).await?,
            };
            let Some(sealed) = current else {
                return if state.next == 0 {
                    Err(BlobError::NotFound)
                } else {
                    Err(BlobError::Seal)
                };
            };
            let following = self.fetch(team, id, state.next + 1).await?;
            let last = following.is_none();
            let plain = self
                .sealer
                .open(team, &aad(id, state.next, last), &sealed)
                .await
                .map_err(|_| BlobError::Seal)?;
            state.next += 1;
            state.done = last;
            state.ahead = Some(following);
            Ok(Some((Bytes::from(plain), state)))
        }))
    }

    async fn delete(&self, team: TeamId, id: BlobId) -> Result<(), BlobError> {
        sqlx::query!(
            "DELETE FROM blobs WHERE blob_id = $1 AND sealed_by_team = $2",
            to_uuid(id.ulid()),
            to_uuid(team.ulid())
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(())
    }
}

impl<S: ChunkSealer> PgBlobStore<S> {
    async fn fetch(
        &self,
        team: TeamId,
        id: BlobId,
        chunk_no: u32,
    ) -> Result<Option<Vec<u8>>, BlobError> {
        let chunk_no = i32::try_from(chunk_no).map_err(db)?;
        sqlx::query_scalar!(
            "SELECT data FROM blobs WHERE blob_id = $1 AND chunk_no = $2 AND sealed_by_team = $3",
            to_uuid(id.ulid()),
            chunk_no,
            to_uuid(team.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)
    }
}
