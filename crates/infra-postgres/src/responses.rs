//! Stored Responses in PostgreSQL (design §8.15): `response_items` (team-scoped dedup, sealed
//! bodies), `responses` rows and `response_events` cleanup.

use std::collections::HashMap;
use std::str::FromStr;
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::ids::{
    ApiKeyId, CredentialId, DeploymentId, ModelGroupId, OrgId, ResponseId, ServiceAccountId,
    TeamId, UserId,
};
use litellm_domain::responses::background::is_generating;
use litellm_domain::responses::{
    Access, ItemHash, Owner, ResponseProtocol, Viewer, can_access, effective_state,
};
use litellm_domain::state::response::{ResponseState, transition};
use litellm_ports::billing::ParentSnapshot;
use litellm_ports::jobs::LeaderLease;
use litellm_ports::responses::{
    CANCEL_CHANNEL, CancelSubscription, ConversationRecord, ConversationRow, DeleteOutcome,
    EventRow, GenerationEnd, NewResponseRow, PersistOutcome, ResponseRecord, ResponseRepo,
    ResponseRow, ResponseStoreError, SealedBytes,
};
use litellm_util::secret::SecretValue;
use sqlx::postgres::{PgConnectOptions, PgListener, PgPoolOptions};
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{duration_to_micros, from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::jobs::fence;
use crate::pool_auth::PgCredential;
use crate::pools::PgPools;

const STORED_STATES: [ResponseState; 6] = [
    ResponseState::Queued,
    ResponseState::InProgress,
    ResponseState::Completed,
    ResponseState::Failed,
    ResponseState::Incomplete,
    ResponseState::Cancelled,
];

/// Responses through the admission pool, the periodic sweeps through the jobs pool.
#[derive(Debug, Clone)]
pub struct PgResponseRepo {
    pool: PgPool,
    jobs: PgPool,
}

impl PgResponseRepo {
    pub fn new(pools: &PgPools) -> PgResponseRepo {
        PgResponseRepo {
            pool: pools.admission().clone(),
            jobs: pools.jobs().clone(),
        }
    }
}

fn db(e: impl std::fmt::Display) -> ResponseStoreError {
    ResponseStoreError::Db(e.to_string())
}

fn corrupt(column: &'static str) -> ResponseStoreError {
    ResponseStoreError::Corrupt(format!("column {column}"))
}

fn limit(batch: usize) -> Result<i64, ResponseStoreError> {
    i64::try_from(batch).map_err(|_| db("batch size is out of range"))
}

fn count(rows: u64) -> Result<usize, ResponseStoreError> {
    usize::try_from(rows).map_err(|_| db("row count is out of range"))
}

fn micros(column: &'static str, us: i64) -> Result<Timestamp, ResponseStoreError> {
    ts_from_micros(us).map_err(|_| corrupt(column))
}

fn status_from_column(value: &str) -> Result<ResponseState, ResponseStoreError> {
    STORED_STATES
        .into_iter()
        .find(|state| state.name() == value)
        .ok_or_else(|| corrupt("status"))
}

fn protocol_from_column(value: &str) -> Result<ResponseProtocol, ResponseStoreError> {
    ResponseProtocol::from_str(value).map_err(|_| corrupt("protocol"))
}

fn hashes_to_json(hashes: &[ItemHash]) -> Result<serde_json::Value, ResponseStoreError> {
    serde_json::to_value(hashes).map_err(db)
}

fn hashes_from_json(
    column: &'static str,
    value: serde_json::Value,
) -> Result<Vec<ItemHash>, ResponseStoreError> {
    serde_json::from_value(value).map_err(|_| corrupt(column))
}

fn response_id(column: &'static str, value: &str) -> Result<ResponseId, ResponseStoreError> {
    ResponseId::from_str(value).map_err(|_| corrupt(column))
}

fn owner_of(org: Uuid, team: Uuid, user: Option<Uuid>, service_account: Option<Uuid>) -> Owner {
    Owner {
        org: OrgId::new(from_uuid(org)),
        team: TeamId::new(from_uuid(team)),
        user: user.map(|u| UserId::new(from_uuid(u))),
        service_account: service_account.map(|u| ServiceAccountId::new(from_uuid(u))),
    }
}

/// What the admission transaction found when it locked a parent response.
pub(crate) enum ParentLock {
    Locked(ParentSnapshot),
    /// Missing, foreign, deleted or expired: one answer for all of them.
    NotFound,
    /// The viewer may address it, but it is not a completed response.
    NotCompleted,
}

/// Locks the parent response `FOR SHARE` on `conn` (inside the admission transaction) and judges
/// the viewer's access at the transaction's time. The soft delete takes `FOR UPDATE` on the same
/// row, so the two serialise: whichever commits first decides.
pub(crate) async fn lock_parent(
    conn: &mut PgConnection,
    id: &ResponseId,
    viewer: &Viewer,
) -> Result<ParentLock, ResponseStoreError> {
    let found = sqlx::query!(
        r#"SELECT r.team_id, t.org_id, r.owner_user_id, r.owner_service_account_id, r.status,
                  r.depth, r.version,
                  (extract(epoch from r.deleted_at) * 1000000)::bigint AS "deleted_us",
                  (extract(epoch from r.expires_at) * 1000000)::bigint AS "expires_us!",
                  (extract(epoch from transaction_timestamp()) * 1000000)::bigint AS "now_us!"
             FROM responses r JOIN teams t ON t.id = r.team_id
            WHERE r.id = $1
            FOR SHARE OF r"#,
        id.to_string()
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(db)?;
    let Some(row) = found else {
        return Ok(ParentLock::NotFound);
    };
    let owner = owner_of(
        row.org_id,
        row.team_id,
        row.owner_user_id,
        row.owner_service_account_id,
    );
    let state = effective_state(
        status_from_column(&row.status)?,
        row.deleted_us
            .map(|us| micros("deleted_at", us))
            .transpose()?,
        micros("expires_at", row.expires_us)?,
        micros("transaction_timestamp", row.now_us)?,
    );
    if can_access(viewer, &owner, state) == Access::NotFound {
        return Ok(ParentLock::NotFound);
    }
    if state != ResponseState::Completed {
        return Ok(ParentLock::NotCompleted);
    }
    Ok(ParentLock::Locked(ParentSnapshot {
        depth: u32::try_from(row.depth).map_err(|_| corrupt("depth"))?,
        version: u64::try_from(row.version).map_err(|_| corrupt("version"))?,
    }))
}

/// Writes the `queued` row of a background response on `conn`; false when the id already exists.
pub(crate) async fn insert_queued(
    conn: &mut PgConnection,
    row: &NewResponseRow,
) -> Result<bool, ResponseStoreError> {
    let done = sqlx::query!(
        "INSERT INTO responses (id, team_id, owner_user_id, owner_service_account_id, key_id, \
             model_group_id, previous_response_id, depth, protocol, background, status, \
             input_snapshot, response_envelope, created_at, expires_at) \
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, true, 'queued', $10, $11, \
             timestamptz 'epoch' + $12::bigint * interval '1 microsecond', \
             timestamptz 'epoch' + $13::bigint * interval '1 microsecond') \
         ON CONFLICT (id) DO NOTHING",
        row.id.to_string(),
        to_uuid(row.team.ulid()),
        row.user.map(|u| to_uuid(u.ulid())),
        row.service_account.map(|u| to_uuid(u.ulid())),
        to_uuid(row.key.ulid()),
        to_uuid(row.model_group.ulid()),
        row.previous_response.map(|p| p.to_string()),
        i32::try_from(row.depth).map_err(|_| db("depth is out of range"))?,
        row.protocol.name(),
        hashes_to_json(&row.input_snapshot)?,
        row.envelope.as_slice(),
        ts_to_micros(row.created_at),
        ts_to_micros(row.expires_at)
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    Ok(done.rows_affected() == 1)
}

/// Records the first use of a conversation on `conn`; an existing record is kept.
pub(crate) async fn record_conversation_in(
    conn: &mut PgConnection,
    record: &ConversationRecord,
) -> Result<(), ResponseStoreError> {
    sqlx::query!(
        "INSERT INTO provider_conversations (conversation_id, team_id, owner_user_id, \
             owner_service_account_id, credential_id) \
         VALUES ($1, $2, $3, $4, $5) ON CONFLICT (conversation_id) DO NOTHING",
        record.id,
        to_uuid(record.team.ulid()),
        record.user.map(|u| to_uuid(u.ulid())),
        record.service_account.map(|u| to_uuid(u.ulid())),
        to_uuid(record.credential.ulid())
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    Ok(())
}

/// Writes a terminal state on `conn` (see [`ResponseRepo::persist_terminal`]).
pub(crate) async fn persist_terminal_in(
    conn: &mut PgConnection,
    record: &ResponseRecord,
) -> Result<PersistOutcome, ResponseStoreError> {
    let done = sqlx::query!(
        "INSERT INTO responses (id, team_id, owner_user_id, owner_service_account_id, key_id, \
             model_group_id, origin_deployment_id, previous_response_id, depth, protocol, \
             background, status, input_snapshot, output_items, response_envelope, usage, \
             created_at, expires_at) \
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, \
             timestamptz 'epoch' + $17::bigint * interval '1 microsecond', \
             timestamptz 'epoch' + $18::bigint * interval '1 microsecond') \
         ON CONFLICT (id) DO UPDATE SET \
             origin_deployment_id = EXCLUDED.origin_deployment_id, \
             status = EXCLUDED.status, input_snapshot = EXCLUDED.input_snapshot, \
             output_items = EXCLUDED.output_items, \
             response_envelope = EXCLUDED.response_envelope, usage = EXCLUDED.usage, \
             version = responses.version + 1 \
         WHERE responses.status IN ('queued', 'in_progress')",
        record.id.to_string(),
        to_uuid(record.team.ulid()),
        record.user.map(|u| to_uuid(u.ulid())),
        record.service_account.map(|u| to_uuid(u.ulid())),
        to_uuid(record.key.ulid()),
        to_uuid(record.model_group.ulid()),
        record.origin_deployment.map(|d| to_uuid(d.ulid())),
        record.previous_response.map(|p| p.to_string()),
        i32::try_from(record.depth).map_err(|_| db("depth is out of range"))?,
        record.protocol.name(),
        record.background,
        record.status.name(),
        hashes_to_json(&record.input_snapshot)?,
        hashes_to_json(&record.output_items)?,
        record.envelope.as_slice(),
        record.usage.as_ref(),
        ts_to_micros(record.created_at),
        ts_to_micros(record.expires_at)
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    if done.rows_affected() != 1 {
        return Ok(PersistOutcome::AlreadySaved);
    }
    if record.background {
        sqlx::query!(
            "DELETE FROM response_events WHERE response_id = $1",
            record.id.to_string()
        )
        .execute(&mut *conn)
        .await
        .map_err(db)?;
    }
    Ok(PersistOutcome::Saved)
}

impl ResponseRepo for PgResponseRepo {
    async fn insert_items(
        &self,
        team: TeamId,
        items: &[(ItemHash, SealedBytes)],
    ) -> Result<u64, ResponseStoreError> {
        if items.is_empty() {
            return Ok(0);
        }
        let hashes: Vec<Vec<u8>> = items.iter().map(|(h, _)| h.as_bytes().to_vec()).collect();
        let bodies: Vec<Vec<u8>> = items.iter().map(|(_, b)| b.as_slice().to_vec()).collect();
        let team = to_uuid(team.ulid());
        let inserted = sqlx::query_scalar!(
            r#"WITH wanted AS (
                   SELECT DISTINCT ON (u.h) u.h, u.b
                     FROM UNNEST($2::bytea[], $3::bytea[]) AS u(h, b)),
               touched AS (
                   UPDATE response_items i SET created_at = now()
                     FROM wanted w WHERE i.team_id = $1 AND i.content_hash = w.h
                   RETURNING 1),
               inserted AS (
                   INSERT INTO response_items (team_id, content_hash, body_enc)
                   SELECT $1, w.h, w.b FROM wanted w ON CONFLICT DO NOTHING RETURNING 1)
               SELECT count(*) AS "inserted!" FROM inserted"#,
            team,
            &hashes,
            &bodies
        )
        .fetch_one(&self.pool)
        .await
        .map_err(db)?;
        u64::try_from(inserted).map_err(|_| db("row count is out of range"))
    }

    async fn load_items(
        &self,
        team: TeamId,
        hashes: &[ItemHash],
    ) -> Result<Vec<SealedBytes>, ResponseStoreError> {
        if hashes.is_empty() {
            return Ok(Vec::new());
        }
        let wanted: Vec<Vec<u8>> = hashes.iter().map(|h| h.as_bytes().to_vec()).collect();
        let rows = sqlx::query!(
            "SELECT content_hash, body_enc FROM response_items \
             WHERE team_id = $1 AND content_hash = ANY($2)",
            to_uuid(team.ulid()),
            &wanted
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        let mut stored: HashMap<ItemHash, SealedBytes> = HashMap::with_capacity(rows.len());
        for row in rows {
            let bytes = <[u8; 32]>::try_from(row.content_hash)
                .map_err(|_| corrupt("response_items.content_hash"))?;
            stored.insert(ItemHash::from_bytes(bytes), SealedBytes::new(row.body_enc));
        }
        hashes
            .iter()
            .map(|h| {
                stored
                    .get(h)
                    .cloned()
                    .ok_or(ResponseStoreError::ItemMissing(*h))
            })
            .collect()
    }

    async fn get(&self, id: &ResponseId) -> Result<Option<ResponseRow>, ResponseStoreError> {
        let row = sqlx::query!(
            r#"SELECT r.team_id, t.org_id, r.owner_user_id, r.owner_service_account_id,
                      r.key_id, r.model_group_id, r.origin_deployment_id, r.previous_response_id,
                      r.depth, r.protocol, r.background, r.status,
                      (extract(epoch from r.cancel_requested_at) * 1000000)::bigint AS "cancel_us",
                      r.input_snapshot, r.output_items, r.response_envelope, r.usage,
                      (extract(epoch from r.created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from r.expires_at) * 1000000)::bigint AS "expires_us!",
                      (extract(epoch from r.deleted_at) * 1000000)::bigint AS "deleted_us",
                      r.version
                 FROM responses r JOIN teams t ON t.id = r.team_id
                WHERE r.id = $1"#,
            id.to_string()
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(|r| {
            Ok(ResponseRow {
                id: *id,
                owner: owner_of(
                    r.org_id,
                    r.team_id,
                    r.owner_user_id,
                    r.owner_service_account_id,
                ),
                key: ApiKeyId::new(from_uuid(r.key_id)),
                model_group: ModelGroupId::new(from_uuid(r.model_group_id)),
                origin_deployment: r
                    .origin_deployment_id
                    .map(|u| DeploymentId::new(from_uuid(u))),
                previous_response: r
                    .previous_response_id
                    .as_deref()
                    .map(|p| response_id("previous_response_id", p))
                    .transpose()?,
                depth: u32::try_from(r.depth).map_err(|_| corrupt("depth"))?,
                protocol: protocol_from_column(&r.protocol)?,
                background: r.background,
                status: status_from_column(&r.status)?,
                cancel_requested_at: r
                    .cancel_us
                    .map(|us| micros("cancel_requested_at", us))
                    .transpose()?,
                input_snapshot: hashes_from_json("input_snapshot", r.input_snapshot)?,
                output_items: hashes_from_json("output_items", r.output_items)?,
                envelope: r.response_envelope.map(SealedBytes::new),
                usage: r.usage,
                created_at: micros("created_at", r.created_us)?,
                expires_at: micros("expires_at", r.expires_us)?,
                deleted_at: r
                    .deleted_us
                    .map(|us| micros("deleted_at", us))
                    .transpose()?,
                version: u64::try_from(r.version).map_err(|_| corrupt("version"))?,
            })
        })
        .transpose()
    }

    async fn persist_terminal(
        &self,
        record: &ResponseRecord,
    ) -> Result<PersistOutcome, ResponseStoreError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        persist_terminal_in(&mut conn, record).await
    }

    async fn soft_delete(
        &self,
        id: &ResponseId,
        viewer: &Viewer,
        now: Timestamp,
    ) -> Result<DeleteOutcome, ResponseStoreError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let found = sqlx::query!(
            r#"SELECT r.team_id, t.org_id, r.owner_user_id, r.owner_service_account_id, r.status,
                      (extract(epoch from r.deleted_at) * 1000000)::bigint AS "deleted_us",
                      (extract(epoch from r.expires_at) * 1000000)::bigint AS "expires_us!"
                 FROM responses r JOIN teams t ON t.id = r.team_id
                WHERE r.id = $1
                FOR UPDATE OF r"#,
            id.to_string()
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        let Some(row) = found else {
            return Ok(DeleteOutcome::NotFound);
        };
        let owner = owner_of(
            row.org_id,
            row.team_id,
            row.owner_user_id,
            row.owner_service_account_id,
        );
        let state = effective_state(
            status_from_column(&row.status)?,
            row.deleted_us
                .map(|us| micros("deleted_at", us))
                .transpose()?,
            micros("expires_at", row.expires_us)?,
            now,
        );
        if can_access(viewer, &owner, state) == Access::NotFound {
            return Ok(DeleteOutcome::NotFound);
        }
        if !state.is_readable() {
            return Ok(DeleteOutcome::StillGenerating);
        }
        sqlx::query!(
            "UPDATE responses SET \
                 deleted_at = timestamptz 'epoch' + $2::bigint * interval '1 microsecond', \
                 version = version + 1 \
             WHERE id = $1",
            id.to_string(),
            ts_to_micros(now)
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(DeleteOutcome::Deleted)
    }

    async fn get_conversation(
        &self,
        id: &str,
    ) -> Result<Option<ConversationRow>, ResponseStoreError> {
        let row = sqlx::query!(
            "SELECT c.team_id, t.org_id, c.owner_user_id, c.owner_service_account_id, \
                    c.credential_id \
               FROM provider_conversations c JOIN teams t ON t.id = c.team_id \
              WHERE c.conversation_id = $1",
            id
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        Ok(row.map(|r| ConversationRow {
            owner: owner_of(
                r.org_id,
                r.team_id,
                r.owner_user_id,
                r.owner_service_account_id,
            ),
            credential: CredentialId::new(from_uuid(r.credential_id)),
        }))
    }

    async fn sweep_expired(
        &self,
        lease: &LeaderLease,
        batch: usize,
        now: Timestamp,
    ) -> Result<usize, ResponseStoreError> {
        let mut tx = self.jobs.begin().await.map_err(db)?;
        fence(&mut tx, lease)
            .await
            .map_err(ResponseStoreError::Fenced)?;
        let done = sqlx::query!(
            "WITH doomed AS ( \
                 SELECT id FROM responses \
                  WHERE status IN ('completed', 'failed', 'incomplete', 'cancelled') \
                    AND (deleted_at IS NOT NULL \
                         OR expires_at <= timestamptz 'epoch' + $2::bigint * interval '1 microsecond') \
                  ORDER BY expires_at, id LIMIT $1 FOR UPDATE SKIP LOCKED) \
             DELETE FROM responses r USING doomed WHERE r.id = doomed.id",
            limit(batch)?,
            ts_to_micros(now)
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        count(done.rows_affected())
    }

    async fn sweep_items(
        &self,
        lease: &LeaderLease,
        batch: usize,
        grace: Duration,
        now: Timestamp,
    ) -> Result<usize, ResponseStoreError> {
        let mut tx = self.jobs.begin().await.map_err(db)?;
        fence(&mut tx, lease)
            .await
            .map_err(ResponseStoreError::Fenced)?;
        let done = sqlx::query!(
            "WITH live AS ( \
                 SELECT DISTINCT r.team_id, h.hash \
                   FROM responses r \
                  CROSS JOIN LATERAL jsonb_array_elements_text(r.input_snapshot || r.output_items) \
                        AS h(hash) \
                  WHERE r.deleted_at IS NULL \
                    AND (r.status IN ('queued', 'in_progress') \
                         OR r.expires_at > timestamptz 'epoch' + $3::bigint * interval '1 microsecond')), \
             doomed AS ( \
                 SELECT i.team_id, i.content_hash FROM response_items i \
                  WHERE i.created_at < timestamptz 'epoch' + $3::bigint * interval '1 microsecond' \
                                       - $2::bigint * interval '1 microsecond' \
                    AND NOT EXISTS (SELECT 1 FROM live WHERE live.team_id = i.team_id \
                                       AND live.hash = encode(i.content_hash, 'hex')) \
                  ORDER BY i.created_at LIMIT $1 FOR UPDATE OF i SKIP LOCKED) \
             DELETE FROM response_items d USING doomed \
              WHERE d.team_id = doomed.team_id AND d.content_hash = doomed.content_hash",
            limit(batch)?,
            duration_to_micros(grace).map_err(db)?,
            ts_to_micros(now)
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        count(done.rows_affected())
    }

    async fn delete_terminal_events(
        &self,
        lease: &LeaderLease,
        batch: usize,
    ) -> Result<usize, ResponseStoreError> {
        let mut tx = self.jobs.begin().await.map_err(db)?;
        fence(&mut tx, lease)
            .await
            .map_err(ResponseStoreError::Fenced)?;
        let done = sqlx::query!(
            "WITH doomed AS ( \
                 SELECT e.response_id, e.seq FROM response_events e \
                   JOIN responses r ON r.id = e.response_id \
                  WHERE r.status IN ('completed', 'failed', 'incomplete', 'cancelled') \
                  ORDER BY e.response_id, e.seq LIMIT $1 FOR UPDATE OF e SKIP LOCKED) \
             DELETE FROM response_events e USING doomed \
              WHERE e.response_id = doomed.response_id AND e.seq = doomed.seq",
            limit(batch)?
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        count(done.rows_affected())
    }
    async fn in_flight_owner(&self, id: &ResponseId) -> Result<Option<Owner>, ResponseStoreError> {
        let found = sqlx::query!(
            "SELECT o.team_id, t.org_id, k.owner_user_id, k.owner_service_account_id \
               FROM billing_operations o \
               JOIN teams t ON t.id = o.team_id \
               JOIN api_keys k ON k.id = o.key_id \
              WHERE o.response_id = $1 AND o.state IN ('reserved', 'dispatched') \
              LIMIT 1",
            id.to_string()
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        Ok(found.map(|r| {
            owner_of(
                r.org_id,
                r.team_id,
                r.owner_user_id,
                r.owner_service_account_id,
            )
        }))
    }

    async fn append_events(
        &self,
        id: &ResponseId,
        events: &[EventRow],
        first_content: bool,
    ) -> Result<u64, ResponseStoreError> {
        if events.is_empty() {
            return Ok(0);
        }
        let seqs = events
            .iter()
            .map(|e| i64::try_from(e.seq).map_err(|_| db("event sequence is out of range")))
            .collect::<Result<Vec<i64>, _>>()?;
        let types: Vec<String> = events.iter().map(|e| e.event_type.clone()).collect();
        let payloads: Vec<Vec<u8>> = events
            .iter()
            .map(|e| e.payload.as_slice().to_vec())
            .collect();
        let id = id.to_string();
        let mut tx = self.pool.begin().await.map_err(db)?;
        let generating = sqlx::query_scalar!(
            "SELECT status FROM responses \
              WHERE id = $1 AND status IN ('queued', 'in_progress') FOR SHARE",
            id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        if generating.is_none() {
            return Ok(0);
        }
        let written = sqlx::query!(
            "INSERT INTO response_events (response_id, seq, event_type, payload_enc) \
             SELECT $1, u.seq, u.event_type, u.payload \
               FROM UNNEST($2::int8[], $3::text[], $4::bytea[]) AS u(seq, event_type, payload) \
             ON CONFLICT (response_id, seq) DO NOTHING",
            id,
            &seqs,
            &types,
            &payloads
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        if first_content {
            sqlx::query!(
                "UPDATE responses SET status = 'in_progress', version = version + 1 \
                  WHERE id = $1 AND status = 'queued'",
                id
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        }
        tx.commit().await.map_err(db)?;
        Ok(written.rows_affected())
    }

    async fn events_after(
        &self,
        id: &ResponseId,
        after: Option<u64>,
        limit: u32,
    ) -> Result<Vec<EventRow>, ResponseStoreError> {
        let after = after
            .map(|seq| i64::try_from(seq).map_err(|_| db("event sequence is out of range")))
            .transpose()?;
        let rows = sqlx::query!(
            "SELECT seq, event_type, payload_enc FROM response_events \
              WHERE response_id = $1 AND ($2::int8 IS NULL OR seq > $2) \
              ORDER BY seq LIMIT $3",
            id.to_string(),
            after,
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|r| {
                Ok(EventRow {
                    seq: u64::try_from(r.seq).map_err(|_| corrupt("seq"))?,
                    event_type: r.event_type,
                    payload: SealedBytes::new(r.payload_enc),
                })
            })
            .collect()
    }

    async fn request_cancel(&self, id: &ResponseId) -> Result<bool, ResponseStoreError> {
        let id = id.to_string();
        let mut tx = self.pool.begin().await.map_err(db)?;
        let marked = sqlx::query!(
            "UPDATE responses SET \
                 version = version + CASE WHEN cancel_requested_at IS NULL THEN 1 ELSE 0 END, \
                 cancel_requested_at = COALESCE(cancel_requested_at, now()) \
              WHERE id = $1 AND background AND status IN ('queued', 'in_progress')",
            id
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        if marked.rows_affected() != 1 {
            return Ok(false);
        }
        sqlx::query!("SELECT pg_notify($1, $2)", CANCEL_CHANNEL, id)
            .fetch_one(&mut *tx)
            .await
            .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(true)
    }

    async fn end_generation(
        &self,
        id: &ResponseId,
        end: GenerationEnd,
    ) -> Result<bool, ResponseStoreError> {
        let id = id.to_string();
        let mut tx = self.pool.begin().await.map_err(db)?;
        let Some(found) = sqlx::query!(
            "SELECT status, version FROM responses WHERE id = $1 FOR UPDATE",
            id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        else {
            return Ok(false);
        };
        let stored = status_from_column(&found.status)?;
        let stale = end
            .expected_version
            .is_some_and(|version| i64::try_from(version).ok() != Some(found.version));
        let target = transition(stored, end.event)
            .ok()
            .filter(|state| is_generating(stored) && state.is_readable());
        let (false, Some(target)) = (stale, target) else {
            return Ok(false);
        };
        sqlx::query!(
            "UPDATE responses SET status = $2, output_items = $3, response_envelope = $4, \
                 version = version + 1 \
              WHERE id = $1",
            id,
            target.name(),
            hashes_to_json(&end.output_items)?,
            end.envelope.as_slice()
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(true)
    }

    async fn cancel_overdue(
        &self,
        older_than: Duration,
        limit: u32,
    ) -> Result<Vec<ResponseRow>, ResponseStoreError> {
        let ids = sqlx::query_scalar!(
            "SELECT id FROM responses \
              WHERE background AND status IN ('queued', 'in_progress') \
                AND cancel_requested_at < now() - $1::bigint * interval '1 microsecond' \
              ORDER BY cancel_requested_at, id LIMIT $2",
            duration_to_micros(older_than).map_err(db)?,
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        let mut rows = Vec::with_capacity(ids.len());
        for raw in ids {
            let id = response_id("id", &raw)?;
            rows.extend(self.get(&id).await?);
        }
        Ok(rows)
    }
}

/// A dedicated connection listening on [`CANCEL_CHANNEL`] (design §8.18.4.1). Like the
/// configuration listener it needs a direct connection: `LISTEN` does not survive a transaction
/// pooler.
#[derive(Debug)]
pub struct PgCancelSubscription {
    listener: PgListener,
}

impl PgCancelSubscription {
    /// Opens a direct connection named `application_name` and issues the `LISTEN` before
    /// returning, so every cancel requested afterwards is delivered.
    pub async fn connect(
        url: &SecretValue,
        credential: &PgCredential,
        application_name: &str,
    ) -> Result<PgCancelSubscription, ResponseStoreError> {
        let options = PgConnectOptions::from_str(url.expose())
            .map_err(|_| db("the listen url is not a valid connection url"))?
            .application_name(application_name);
        // A token is issued per subscription: a lost one is replaced by a new `connect`.
        let options = credential.options(options).await.map_err(db)?;
        let pool = PgPoolOptions::new()
            .max_connections(1)
            .min_connections(0)
            .connect_lazy_with(options);
        let mut listener = PgListener::connect_with(&pool).await.map_err(db)?;
        listener.listen(CANCEL_CHANNEL).await.map_err(db)?;
        Ok(PgCancelSubscription { listener })
    }
}

impl CancelSubscription for PgCancelSubscription {
    async fn next(&mut self) -> Option<ResponseId> {
        loop {
            match self.listener.try_recv().await {
                Ok(Some(notification)) => match ResponseId::from_str(notification.payload()) {
                    Ok(id) => return Some(id),
                    Err(_) => tracing::warn!(
                        event = "cancel_notification_unreadable",
                        payload_len = notification.payload().len()
                    ),
                },
                Ok(None) => {
                    tracing::warn!(event = "cancel_listener_connection_lost");
                    return None;
                }
                Err(error) => {
                    tracing::warn!(event = "cancel_listener_failed", %error);
                    return None;
                }
            }
        }
    }
}
