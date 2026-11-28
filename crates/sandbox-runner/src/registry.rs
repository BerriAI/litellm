//! The runner's instance registry in the `sandbox` schema. The runner reaches PostgreSQL with its
//! own role and `sqlx` directly; it may not depend on `infra-postgres`.

use litellm_domain::ids::{InstanceId, McpServerId, OrgId, UserId};
use litellm_domain::sandbox::instance::InstanceState;
use litellm_domain::sandbox::quota::{Counts, QuotaExceeded, Quotas, admit};
use litellm_domain::sandbox::spec::InstanceKey;
use sqlx::PgPool;
use ulid::Ulid;
use uuid::Uuid;

const QUOTA_LOCK: i64 = 0x7107_5a4d_0001;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RegistryError {
    #[error("registry database error: {0}")]
    Db(String),
    #[error("registry row is corrupt: {0}")]
    Corrupt(&'static str),
    #[error(transparent)]
    Quota(#[from] QuotaExceeded),
}

fn db(e: sqlx::Error) -> RegistryError {
    RegistryError::Db(e.to_string())
}

fn to_uuid(ulid: Ulid) -> Uuid {
    Uuid::from_u128(u128::from(ulid))
}

fn from_uuid(uuid: Uuid) -> Ulid {
    Ulid::from(uuid.as_u128())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstanceRow {
    pub id: InstanceId,
    pub key: InstanceKey,
    pub org: Option<OrgId>,
    pub user: Option<UserId>,
    pub state: InstanceState,
    pub backend_ref: Option<String>,
    pub last_used_micros: i64,
    pub expires_micros: i64,
    pub version: i64,
}

struct RawRow {
    id: Uuid,
    server_id: Uuid,
    org_id: Option<Uuid>,
    user_id: Option<Uuid>,
    spec_version: i32,
    isolation_key: String,
    env_fingerprint: Vec<u8>,
    state: String,
    backend_ref: Option<String>,
    used_us: i64,
    expires_us: i64,
    version: i64,
}

impl RawRow {
    fn into_row(self) -> Result<InstanceRow, RegistryError> {
        Ok(InstanceRow {
            id: InstanceId::new(from_uuid(self.id)),
            key: InstanceKey {
                server: McpServerId::new(from_uuid(self.server_id)),
                spec_version: u32::try_from(self.spec_version)
                    .map_err(|_| RegistryError::Corrupt("spec_version"))?,
                isolation_key: self.isolation_key,
                env_fingerprint: <[u8; 32]>::try_from(self.env_fingerprint)
                    .map_err(|_| RegistryError::Corrupt("env_fingerprint"))?,
            },
            org: self.org_id.map(|id| OrgId::new(from_uuid(id))),
            user: self.user_id.map(|id| UserId::new(from_uuid(id))),
            state: InstanceState::parse(&self.state).ok_or(RegistryError::Corrupt("state"))?,
            backend_ref: self.backend_ref,
            last_used_micros: self.used_us,
            expires_micros: self.expires_us,
            version: self.version,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnsureOutcome {
    Existing(InstanceRow),
    Created(InstanceRow),
}

#[derive(Debug, Clone)]
pub struct InstanceRegistry {
    pool: PgPool,
    holder: String,
    backend: String,
}

impl InstanceRegistry {
    pub fn new(pool: PgPool, holder: String, backend: String) -> InstanceRegistry {
        InstanceRegistry {
            pool,
            holder,
            backend,
        }
    }

    pub fn holder(&self) -> &str {
        &self.holder
    }

    pub async fn find_live(&self, key: &InstanceKey) -> Result<Option<InstanceRow>, RegistryError> {
        sqlx::query_as!(
            RawRow,
            r#"SELECT id AS "id!", server_id AS "server_id!", org_id, user_id,
                      spec_version AS "spec_version!", isolation_key AS "isolation_key!",
                      env_fingerprint AS "env_fingerprint!", state AS "state!", backend_ref,
                      (extract(epoch from last_used_at) * 1000000)::bigint AS "used_us!",
                      (extract(epoch from expires_at) * 1000000)::bigint AS "expires_us!",
                      version AS "version!"
                 FROM sandbox.instances
                WHERE server_id = $1 AND spec_version = $2 AND isolation_key = $3
                  AND env_fingerprint = $4 AND state <> 'gone'"#,
            to_uuid(key.server.ulid()),
            i32::try_from(key.spec_version).unwrap_or(i32::MAX),
            key.isolation_key,
            key.env_fingerprint.as_slice(),
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?
        .map(RawRow::into_row)
        .transpose()
    }

    pub async fn get(&self, id: InstanceId) -> Result<Option<InstanceRow>, RegistryError> {
        sqlx::query_as!(
            RawRow,
            r#"SELECT id AS "id!", server_id AS "server_id!", org_id, user_id,
                      spec_version AS "spec_version!", isolation_key AS "isolation_key!",
                      env_fingerprint AS "env_fingerprint!", state AS "state!", backend_ref,
                      (extract(epoch from last_used_at) * 1000000)::bigint AS "used_us!",
                      (extract(epoch from expires_at) * 1000000)::bigint AS "expires_us!",
                      version AS "version!"
                 FROM sandbox.instances WHERE id = $1"#,
            to_uuid(id.ulid()),
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?
        .map(RawRow::into_row)
        .transpose()
    }

    pub async fn list(&self, org: Option<OrgId>) -> Result<Vec<InstanceRow>, RegistryError> {
        sqlx::query_as!(
            RawRow,
            r#"SELECT id AS "id!", server_id AS "server_id!", org_id, user_id,
                      spec_version AS "spec_version!", isolation_key AS "isolation_key!",
                      env_fingerprint AS "env_fingerprint!", state AS "state!", backend_ref,
                      (extract(epoch from last_used_at) * 1000000)::bigint AS "used_us!",
                      (extract(epoch from expires_at) * 1000000)::bigint AS "expires_us!",
                      version AS "version!"
                 FROM sandbox.instances
                WHERE state <> 'gone' AND ($1::uuid IS NULL OR org_id = $1)
                ORDER BY created_at DESC, id LIMIT 1000"#,
            org.map(|org| to_uuid(org.ulid())),
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?
        .into_iter()
        .map(RawRow::into_row)
        .collect()
    }

    /// Finds the live row of `key` or creates it in `starting`. The quota is checked and the row
    /// inserted under one transaction-scoped advisory lock, so concurrent calls cannot overshoot.
    pub async fn ensure_row(
        &self,
        key: &InstanceKey,
        org: OrgId,
        user: Option<UserId>,
        quotas: &Quotas,
        expires_micros: i64,
    ) -> Result<EnsureOutcome, RegistryError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query!(
            r#"SELECT (pg_advisory_xact_lock($1))::text AS "locked!""#,
            QUOTA_LOCK
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        if let Some(existing) = self.find_live(key).await? {
            tx.commit().await.map_err(db)?;
            return Ok(EnsureOutcome::Existing(existing));
        }
        let org_uuid = to_uuid(org.ulid());
        let user_uuid = user.map(|user| to_uuid(user.ulid()));
        let counts = sqlx::query!(
            r#"SELECT count(*) FILTER (WHERE org_id = $1) AS "org!",
                      count(*) FILTER (WHERE user_id = $2) AS "user!",
                      count(*) AS "platform!"
                 FROM sandbox.instances WHERE state IN ('starting', 'running')"#,
            org_uuid,
            user_uuid,
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        let to_count = |n: i64| u32::try_from(n).unwrap_or(u32::MAX);
        admit(
            quotas,
            &Counts {
                org: to_count(counts.org),
                user: to_count(counts.user),
                platform: to_count(counts.platform),
            },
        )?;
        let id = InstanceId::new(Ulid::new());
        sqlx::query!(
            r#"INSERT INTO sandbox.instances
                 (id, server_id, org_id, user_id, spec_version, isolation_key, env_fingerprint,
                  state, backend, expires_at)
               VALUES ($1, $2, $3, $4, $5, $6, $7, 'starting', $8,
                       to_timestamp(($9::bigint)::double precision / 1000000.0))"#,
            to_uuid(id.ulid()),
            to_uuid(key.server.ulid()),
            org_uuid,
            user_uuid,
            i32::try_from(key.spec_version).unwrap_or(i32::MAX),
            key.isolation_key,
            key.env_fingerprint.as_slice(),
            self.backend,
            expires_micros,
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        let row = self
            .get(id)
            .await?
            .ok_or(RegistryError::Corrupt("inserted row"))?;
        Ok(EnsureOutcome::Created(row))
    }

    pub async fn set_state(
        &self,
        id: InstanceId,
        state: InstanceState,
        backend_ref: Option<&str>,
    ) -> Result<(), RegistryError> {
        sqlx::query!(
            r#"UPDATE sandbox.instances
                  SET state = $2, backend_ref = COALESCE($3, backend_ref),
                      version = version + 1, last_used_at = now()
                WHERE id = $1 AND state <> 'gone'"#,
            to_uuid(id.ulid()),
            state.name(),
            backend_ref,
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(())
    }

    pub async fn touch(&self, id: InstanceId) -> Result<(), RegistryError> {
        sqlx::query!(
            "UPDATE sandbox.instances SET last_used_at = now() WHERE id = $1 AND state <> 'gone'",
            to_uuid(id.ulid()),
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(())
    }

    pub async fn renew_lease(&self, id: InstanceId, ttl_secs: i64) -> Result<(), RegistryError> {
        sqlx::query!(
            r#"INSERT INTO sandbox.leases (instance_id, holder, expires_at)
               VALUES ($1, $2, now() + make_interval(secs => $3::double precision))
               ON CONFLICT (instance_id)
               DO UPDATE SET holder = EXCLUDED.holder, expires_at = EXCLUDED.expires_at"#,
            to_uuid(id.ulid()),
            self.holder,
            ttl_secs as f64,
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(())
    }

    /// Live rows of this backend that no runner holds: no lease, an expired lease, or a lease
    /// this holder wrote before it restarted.
    pub async fn orphan_candidates(
        &self,
    ) -> Result<Vec<(InstanceId, Option<String>)>, RegistryError> {
        let rows = sqlx::query!(
            r#"SELECT i.id AS "id!", i.backend_ref
                 FROM sandbox.instances i
                 LEFT JOIN sandbox.leases l ON l.instance_id = i.id
                WHERE i.state <> 'gone' AND i.backend = $1
                  AND (l.instance_id IS NULL OR l.holder = $2 OR l.expires_at < now())"#,
            self.backend,
            self.holder,
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        Ok(rows
            .into_iter()
            .map(|row| (InstanceId::new(from_uuid(row.id)), row.backend_ref))
            .collect())
    }

    /// Live instances of the same server and isolation key at an older spec version.
    pub async fn superseded(
        &self,
        key: &InstanceKey,
    ) -> Result<Vec<(InstanceId, Option<String>)>, RegistryError> {
        let rows = sqlx::query!(
            r#"SELECT id AS "id!", backend_ref
                 FROM sandbox.instances
                WHERE server_id = $1 AND isolation_key = $2 AND spec_version < $3
                  AND state IN ('starting', 'running')"#,
            to_uuid(key.server.ulid()),
            key.isolation_key,
            i32::try_from(key.spec_version).unwrap_or(i32::MAX),
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        Ok(rows
            .into_iter()
            .map(|row| (InstanceId::new(from_uuid(row.id)), row.backend_ref))
            .collect())
    }
}

impl InstanceRegistry {
    /// The holder of the lease on `id` and whether that lease has expired.
    pub async fn lease_state(
        &self,
        id: InstanceId,
    ) -> Result<Option<(String, bool)>, RegistryError> {
        let row = sqlx::query!(
            r#"SELECT holder AS "holder!", (expires_at < now()) AS "expired!"
                 FROM sandbox.leases WHERE instance_id = $1"#,
            to_uuid(id.ulid()),
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        Ok(row.map(|row| (row.holder, row.expired)))
    }
}
