//! Harness sessions and their callback keys in PostgreSQL (design §8.23.6). A session and its
//! `sandbox_session` key are written in one transaction, and a session that ends revokes its key
//! in the transaction that ends it, so a key never outlives its session and a session never runs
//! without a key.

use std::str::FromStr;

use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    ApiKeyId, CatalogVersionId, HarnessSessionId, OperationId, OrgId, SandboxProfileId, TeamId,
};
use litellm_domain::sandbox::harness::Harness;
use litellm_domain::sandbox::session::{HarnessSessionState, SessionEvent, transition};
use litellm_domain::state::api_key::ApiKeyEvent;
use litellm_ports::keys::{IssuedSecret, KeyError, KeyWrite, NewKey};
use litellm_ports::platform::{
    DueSession, HarnessRepoError, HarnessSessionRepo, HarnessSessionStats, NewHarnessSession,
    ParentGrants, SessionBillingState, StoredHarnessSession,
};
use litellm_ports::tenancy::AuditEntry;
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::keys::{change_in, insert_key};
use crate::pools::PgPools;
use crate::tenancy::{Audited, record};

#[derive(Clone)]
pub struct PgHarnessSessionRepo {
    pool: PgPool,
}

impl PgHarnessSessionRepo {
    pub fn new(pools: &PgPools) -> PgHarnessSessionRepo {
        PgHarnessSessionRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> HarnessRepoError {
    HarnessRepoError::Db(error.to_string())
}

fn key_error(error: KeyError) -> HarnessRepoError {
    match error {
        KeyError::NotFound => HarnessRepoError::DanglingReference,
        other => HarnessRepoError::Key(other.to_string()),
    }
}

struct Row {
    id: Uuid,
    org_id: Uuid,
    team_id: Uuid,
    owner_principal: String,
    parent_key_id: Option<Uuid>,
    session_key_id: Option<Uuid>,
    harness: String,
    profile_id: Uuid,
    status: String,
    native_session_id: Option<String>,
    runner_id: Option<String>,
    workspace_ref: Option<String>,
    created_us: i64,
    expires_us: i64,
    last_turn_us: Option<i64>,
    heartbeat_us: Option<i64>,
    turn_started_us: Option<i64>,
    max_session_seconds: i32,
    billed_turns: i32,
    billed_seconds: i64,
    billing_op: Option<Uuid>,
    billing_event_us: Option<i64>,
    billing_priced_us: Option<i64>,
    billing_catalog: Option<Uuid>,
    billing_overrides: Option<i64>,
}

impl Row {
    fn into_session(self) -> Result<StoredHarnessSession, HarnessRepoError> {
        let ts = |us| ts_from_micros(us).map_err(db);
        let billing = billing_of(&self)?;
        Ok(StoredHarnessSession {
            id: HarnessSessionId::new(from_uuid(self.id)),
            org: OrgId::new(from_uuid(self.org_id)),
            team: TeamId::new(from_uuid(self.team_id)),
            owner_principal: self.owner_principal,
            parent_key: self.parent_key_id.map(|key| ApiKeyId::new(from_uuid(key))),
            session_key: self.session_key_id.map(|key| ApiKeyId::new(from_uuid(key))),
            harness: Harness::from_str(&self.harness)
                .map_err(|()| db("a stored harness is not known"))?,
            profile: SandboxProfileId::new(from_uuid(self.profile_id)),
            status: HarnessSessionState::from_str(&self.status)
                .map_err(|()| db("a stored session status is not known"))?,
            native_session_id: self.native_session_id,
            runner_id: self.runner_id,
            workspace_ref: self.workspace_ref,
            created_at: ts(self.created_us)?,
            expires_at: ts(self.expires_us)?,
            last_turn_at: self.last_turn_us.map(ts).transpose()?,
            heartbeat_at: self.heartbeat_us.map(ts).transpose()?,
            turn_started_at: self.turn_started_us.map(ts).transpose()?,
            max_session_seconds: u32::try_from(self.max_session_seconds).map_err(db)?,
            billed_turns: u32::try_from(self.billed_turns).map_err(db)?,
            billed_seconds: u64::try_from(self.billed_seconds).map_err(db)?,
            billing,
        })
    }
}

fn billing_of(row: &Row) -> Result<Option<SessionBillingState>, HarnessRepoError> {
    let (Some(op), Some(event_us), Some(catalog), Some(overrides)) = (
        row.billing_op,
        row.billing_event_us,
        row.billing_catalog,
        row.billing_overrides,
    ) else {
        return Ok(None);
    };
    Ok(Some(SessionBillingState {
        op: OperationId::new(from_uuid(op)),
        event_at: ts_from_micros(event_us).map_err(db)?,
        priced_at: row
            .billing_priced_us
            .map(ts_from_micros)
            .transpose()
            .map_err(db)?,
        price_version: PriceVersion {
            catalog: CatalogVersionId::new(from_uuid(catalog)),
            overrides: OverridesRevision(u64::try_from(overrides).map_err(db)?),
        },
    }))
}

async fn load(
    conn: &mut PgConnection,
    id: HarnessSessionId,
    lock: bool,
) -> Result<Option<StoredHarnessSession>, HarnessRepoError> {
    let id = to_uuid(id.ulid());
    let row = if lock {
        sqlx::query_as!(
            Row,
            r#"SELECT id, org_id, team_id, owner_principal, parent_key_id, session_key_id,
                      harness, profile_id, status, native_session_id, runner_id, workspace_ref,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from expires_at) * 1000000)::bigint AS "expires_us!",
                      (extract(epoch from last_turn_at) * 1000000)::bigint AS last_turn_us,
                      (extract(epoch from heartbeat_at) * 1000000)::bigint AS heartbeat_us,
                      (extract(epoch from turn_started_at) * 1000000)::bigint AS turn_started_us,
                      max_session_seconds, billed_turns, billed_seconds, billing_op,
                      (extract(epoch from billing_event_at) * 1000000)::bigint AS billing_event_us,
                      (SELECT (extract(epoch from o.priced_at) * 1000000)::bigint
                         FROM billing_operations o WHERE o.id = harness_sessions.billing_op)
                        AS billing_priced_us,
                      billing_catalog, billing_overrides
                 FROM harness_sessions WHERE id = $1 FOR UPDATE"#,
            id
        )
        .fetch_optional(conn)
        .await
    } else {
        sqlx::query_as!(
            Row,
            r#"SELECT id, org_id, team_id, owner_principal, parent_key_id, session_key_id,
                      harness, profile_id, status, native_session_id, runner_id, workspace_ref,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from expires_at) * 1000000)::bigint AS "expires_us!",
                      (extract(epoch from last_turn_at) * 1000000)::bigint AS last_turn_us,
                      (extract(epoch from heartbeat_at) * 1000000)::bigint AS heartbeat_us,
                      (extract(epoch from turn_started_at) * 1000000)::bigint AS turn_started_us,
                      max_session_seconds, billed_turns, billed_seconds, billing_op,
                      (extract(epoch from billing_event_at) * 1000000)::bigint AS billing_event_us,
                      (SELECT (extract(epoch from o.priced_at) * 1000000)::bigint
                         FROM billing_operations o WHERE o.id = harness_sessions.billing_op)
                        AS billing_priced_us,
                      billing_catalog, billing_overrides
                 FROM harness_sessions WHERE id = $1"#,
            id
        )
        .fetch_optional(conn)
        .await
    };
    row.map_err(db)?.map(Row::into_session).transpose()
}

async fn audit(
    conn: &mut PgConnection,
    entry: &AuditEntry,
    action: &str,
    session: &StoredHarnessSession,
) -> Result<(), HarnessRepoError> {
    record(
        conn,
        entry,
        Audited {
            action,
            target_kind: "harness_session",
            target_id: session.id.to_string(),
            org: Some(session.org),
            team: Some(session.team),
        },
    )
    .await
    .map_err(db)
}

impl HarnessSessionRepo for PgHarnessSessionRepo {
    async fn create(
        &self,
        w: &KeyWrite,
        session_audit: &AuditEntry,
        key: &NewKey,
        secret: &IssuedSecret,
        session: &NewHarnessSession,
    ) -> Result<StoredHarnessSession, HarnessRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        insert_key(&mut tx, w, key, secret)
            .await
            .map_err(key_error)?;
        let now = ts_to_micros(w.now);
        sqlx::query!(
            "INSERT INTO harness_sessions
                    (id, org_id, team_id, owner_principal, parent_key_id, session_key_id, harness,
                     profile_id, model_group_id, status, runner_id, created_at, expires_at,
                     heartbeat_at, billing_op, billing_event_at, billing_catalog,
                     billing_overrides, max_session_seconds)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, 'ready', $10,
                     timestamptz 'epoch' + $11::bigint * interval '1 microsecond',
                     timestamptz 'epoch' + $12::bigint * interval '1 microsecond',
                     timestamptz 'epoch' + $11::bigint * interval '1 microsecond',
                     $13, timestamptz 'epoch' + $14::bigint * interval '1 microsecond',
                     $15, $16, $17)",
            to_uuid(session.id.ulid()),
            to_uuid(session.org.ulid()),
            to_uuid(session.team.ulid()),
            session.owner_principal,
            to_uuid(session.parent_key.ulid()),
            to_uuid(key.id.ulid()),
            session.harness.as_str(),
            to_uuid(session.profile.ulid()),
            session.model_group.map(|group| to_uuid(group.ulid())),
            session.runner_id,
            now,
            ts_to_micros(session.expires_at),
            to_uuid(session.billing.op.ulid()),
            ts_to_micros(session.billing.event_at),
            to_uuid(session.billing.price_version.catalog.ulid()),
            i64::try_from(session.billing.price_version.overrides.0).map_err(db)?,
            i32::try_from(session.max_session_seconds).map_err(db)?
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        let stored = load(&mut tx, session.id, false)
            .await?
            .ok_or_else(|| db("the session vanished inside its transaction"))?;
        audit(&mut tx, session_audit, "harness_session.create", &stored).await?;
        tx.commit().await.map_err(db)?;
        Ok(stored)
    }

    async fn get(
        &self,
        id: HarnessSessionId,
    ) -> Result<Option<StoredHarnessSession>, HarnessRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        load(&mut conn, id, false).await
    }

    async fn list_team(&self, team: TeamId) -> Result<Vec<StoredHarnessSession>, HarnessRepoError> {
        let ids = sqlx::query_scalar!(
            "SELECT id FROM harness_sessions WHERE team_id = $1 ORDER BY created_at DESC, id DESC",
            to_uuid(team.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        let mut conn = self.pool.acquire().await.map_err(db)?;
        let mut sessions = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(session) =
                load(&mut conn, HarnessSessionId::new(from_uuid(id)), false).await?
            {
                sessions.push(session);
            }
        }
        Ok(sessions)
    }

    async fn apply(
        &self,
        w: &KeyWrite,
        session_audit: &AuditEntry,
        id: HarnessSessionId,
        event: SessionEvent,
    ) -> Result<StoredHarnessSession, HarnessRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let current = load(&mut tx, id, true)
            .await?
            .ok_or(HarnessRepoError::NotFound)?;
        let to = transition(current.status, event).map_err(HarnessRepoError::InvalidTransition)?;
        let turn_us = matches!(event, SessionEvent::TurnEnded | SessionEvent::Interrupted)
            .then(|| ts_to_micros(w.now));
        let started_us = (event == SessionEvent::TurnStarted).then(|| ts_to_micros(w.now));
        sqlx::query!(
            "UPDATE harness_sessions
                SET status = $2,
                    last_turn_at = COALESCE(timestamptz 'epoch' + $3::bigint * interval '1 microsecond',
                                            last_turn_at),
                    turn_started_at = COALESCE(timestamptz 'epoch' + $4::bigint * interval '1 microsecond',
                                               turn_started_at)
              WHERE id = $1",
            to_uuid(id.ulid()),
            to.name(),
            turn_us,
            started_us
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        if to.is_final()
            && let Some(key) = current.session_key
        {
            match change_in(&mut tx, w, key, "key.revoke", |_| ApiKeyEvent::Revoke).await {
                Ok(()) | Err(KeyError::InvalidTransition(_)) => {}
                Err(error) => return Err(key_error(error)),
            }
        }
        let stored = load(&mut tx, id, false)
            .await?
            .ok_or_else(|| db("the session vanished inside its transaction"))?;
        if to.is_final() {
            audit(&mut tx, session_audit, "harness_session.end", &stored).await?;
        }
        tx.commit().await.map_err(db)?;
        Ok(stored)
    }

    async fn heartbeat(
        &self,
        id: HarnessSessionId,
        at: jiff::Timestamp,
    ) -> Result<(), HarnessRepoError> {
        let updated = sqlx::query!(
            "UPDATE harness_sessions
                SET heartbeat_at = timestamptz 'epoch' + $2::bigint * interval '1 microsecond'
              WHERE id = $1 AND status IN ('creating','ready','idle','running')",
            to_uuid(id.ulid()),
            ts_to_micros(at)
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        if updated.rows_affected() == 0 {
            return Err(HarnessRepoError::NotFound);
        }
        Ok(())
    }

    async fn live_of_parent(
        &self,
        parent: ApiKeyId,
    ) -> Result<Vec<HarnessSessionId>, HarnessRepoError> {
        let ids = sqlx::query_scalar!(
            "SELECT id FROM harness_sessions
              WHERE parent_key_id = $1 AND status IN ('creating','ready','idle','running')
              ORDER BY id",
            to_uuid(parent.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        Ok(ids
            .into_iter()
            .map(|id| HarnessSessionId::new(from_uuid(id)))
            .collect())
    }

    async fn due(
        &self,
        now: jiff::Timestamp,
        heartbeat_before: jiff::Timestamp,
        limit: u32,
    ) -> Result<Vec<DueSession>, HarnessRepoError> {
        let rows = sqlx::query!(
            r#"SELECT id,
                      (COALESCE(heartbeat_at, created_at) <
                       timestamptz 'epoch' + $2::bigint * interval '1 microsecond') AS "stale!"
                 FROM harness_sessions
                WHERE status IN ('creating','ready','idle','running')
                  AND (COALESCE(heartbeat_at, created_at) <
                       timestamptz 'epoch' + $2::bigint * interval '1 microsecond'
                       OR expires_at <= timestamptz 'epoch' + $1::bigint * interval '1 microsecond')
                ORDER BY expires_at, id
                LIMIT $3"#,
            ts_to_micros(now),
            ts_to_micros(heartbeat_before),
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        Ok(rows
            .into_iter()
            .map(|row| DueSession {
                id: HarnessSessionId::new(from_uuid(row.id)),
                event: if row.stale {
                    SessionEvent::HeartbeatTimeout
                } else {
                    SessionEvent::DeadlineReached
                },
            })
            .collect())
    }

    async fn parent_grants(
        &self,
        parent: ApiKeyId,
        team: TeamId,
    ) -> Result<ParentGrants, HarnessRepoError> {
        let key = sqlx::query!(
            r#"SELECT allowed_models, allowed_harnesses, (kind = 'sandbox_session') AS "session_key!"
                 FROM api_keys
                WHERE id = $1 AND deleted_at IS NULL"#,
            to_uuid(parent.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?
        .ok_or(HarnessRepoError::NotFound)?;
        let team_harnesses = sqlx::query_scalar!(
            "SELECT allowed_harnesses FROM teams WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(team.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?
        .ok_or(HarnessRepoError::NotFound)?;
        Ok(ParentGrants {
            key_models: key.allowed_models,
            key_harnesses: key.allowed_harnesses,
            team_harnesses,
            session_key: key.session_key,
        })
    }

    async fn clear_billing(&self, id: HarnessSessionId) -> Result<(), HarnessRepoError> {
        sqlx::query!(
            "UPDATE harness_sessions
                SET billing_op = NULL, billing_event_at = NULL, billing_catalog = NULL,
                    billing_overrides = NULL
              WHERE id = $1",
            to_uuid(id.ulid())
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(())
    }

    async fn note_settlement_attempt(&self, id: HarnessSessionId) -> Result<(), HarnessRepoError> {
        sqlx::query!(
            "UPDATE harness_sessions SET billing_attempted_at = now() WHERE id = $1",
            to_uuid(id.ulid())
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(())
    }

    async fn billing_unsettled(
        &self,
        limit: u32,
    ) -> Result<Vec<StoredHarnessSession>, HarnessRepoError> {
        let ids = sqlx::query_scalar!(
            "SELECT id FROM harness_sessions
              WHERE billing_op IS NOT NULL AND status IN ('terminated','lost','expired')
              ORDER BY billing_attempted_at NULLS FIRST, id
              LIMIT $1",
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        let mut conn = self.pool.acquire().await.map_err(db)?;
        let mut sessions = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(session) =
                load(&mut conn, HarnessSessionId::new(from_uuid(id)), false).await?
            {
                sessions.push(session);
            }
        }
        Ok(sessions)
    }

    async fn record_billing(
        &self,
        id: HarnessSessionId,
        from_turns: u32,
        add_seconds: u64,
        next: Option<SessionBillingState>,
    ) -> Result<bool, HarnessRepoError> {
        let overrides = next
            .map(|state| i64::try_from(state.price_version.overrides.0))
            .transpose()
            .map_err(db)?;
        let updated = sqlx::query!(
            "UPDATE harness_sessions
                SET billed_turns = billed_turns + 1,
                    billed_seconds = billed_seconds + $3,
                    billing_op = $4,
                    billing_event_at = timestamptz 'epoch' + $5::bigint * interval '1 microsecond',
                    billing_catalog = $6,
                    billing_overrides = $7
              WHERE id = $1 AND billed_turns = $2",
            to_uuid(id.ulid()),
            i32::try_from(from_turns).map_err(db)?,
            i64::try_from(add_seconds).map_err(db)?,
            next.map(|state| to_uuid(state.op.ulid())),
            next.map(|state| ts_to_micros(state.event_at)),
            next.map(|state| to_uuid(state.price_version.catalog.ulid())),
            overrides
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(updated.rows_affected() == 1)
    }

    async fn billing_live(
        &self,
        limit: u32,
    ) -> Result<Vec<(HarnessSessionId, OperationId)>, HarnessRepoError> {
        let rows = sqlx::query!(
            r#"SELECT id, billing_op AS "billing_op!" FROM harness_sessions
                WHERE billing_op IS NOT NULL AND status IN ('creating','ready','idle','running')
                ORDER BY id
                LIMIT $1"#,
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        Ok(rows
            .into_iter()
            .map(|row| {
                (
                    HarnessSessionId::new(from_uuid(row.id)),
                    OperationId::new(from_uuid(row.billing_op)),
                )
            })
            .collect())
    }
}

impl HarnessSessionStats for PgHarnessSessionRepo {
    async fn state_counts(&self) -> Result<Vec<(HarnessSessionState, u64)>, HarnessRepoError> {
        sqlx::query!(
            r#"SELECT status AS "status!", count(*) AS "sessions!" FROM harness_sessions GROUP BY status"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?
        .into_iter()
        .map(|row| {
            let state = HarnessSessionState::from_str(&row.status)
                .map_err(|()| db(format!("unknown harness session state `{}`", row.status)))?;
            Ok((state, u64::try_from(row.sessions).map_err(db)?))
        })
        .collect()
    }
}
