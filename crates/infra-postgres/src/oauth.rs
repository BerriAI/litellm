//! The gateway as OAuth authorization server: registered clients and refresh token families
//! (`oauth_clients`, `oauth_grants`; design §8.10.12, plan P7 Task 8).
//!
//! A grant family is a chain of `oauth_grants` rows, one per refresh token generation. The first
//! row's id is the family id, a rotation appends a row and links the previous one through
//! `replaced_by`. Only SHA-256 hashes of refresh tokens are stored.

use std::collections::BTreeSet;

use jiff::{SignedDuration, Timestamp};
use litellm_domain::ids::{ApiKeyId, OAuthClientId, OAuthGrantId, TeamId, UserId};
use litellm_domain::oauth::client::{ClientKind, RegisteredClient};
use litellm_domain::oauth::grant::{
    GrantKind, GrantRow, RefreshOutcome, classify_refresh, refresh_ttl,
};
use litellm_domain::oauth::scope::OAuthScope;
use litellm_ports::oauth::{
    GrantAdminRepo, GrantRecord, GrantRepo, GrantSummary, OAuthClientRepo, OAuthStoreError,
};
use litellm_ports::tenancy::AuditEntry;
use sqlx::PgPool;
use ulid::Ulid;
use url::Url;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit_details};

fn db(e: impl std::fmt::Display) -> OAuthStoreError {
    OAuthStoreError::Db(e.to_string())
}

/// Reads and writes registered clients through the admission pool.
#[derive(Debug, Clone)]
pub struct PgOAuthClients {
    pool: PgPool,
}

impl PgOAuthClients {
    pub fn new(pools: &PgPools) -> PgOAuthClients {
        PgOAuthClients {
            pool: pools.admission().clone(),
        }
    }
}

impl OAuthClientRepo for PgOAuthClients {
    async fn create(&self, client: &RegisteredClient) -> Result<(), OAuthStoreError> {
        sqlx::query!(
            "INSERT INTO oauth_clients (client_id, redirect_uris, client_name, software_id)
             VALUES ($1, $2, $3, $4)",
            client.client_id.to_string(),
            &client.redirect_uris,
            client.client_name.as_deref(),
            client.software_id.as_deref()
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(())
    }

    async fn upsert(&self, client: &RegisteredClient) -> Result<(), OAuthStoreError> {
        sqlx::query!(
            "INSERT INTO oauth_clients (client_id, redirect_uris, client_name, software_id)
             VALUES ($1, $2, $3, $4)
             ON CONFLICT (client_id) DO UPDATE
                SET redirect_uris = EXCLUDED.redirect_uris,
                    client_name = EXCLUDED.client_name,
                    software_id = EXCLUDED.software_id",
            client.client_id.to_string(),
            &client.redirect_uris,
            client.client_name.as_deref(),
            client.software_id.as_deref()
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(())
    }

    async fn get(&self, id: OAuthClientId) -> Result<Option<RegisteredClient>, OAuthStoreError> {
        let row = sqlx::query!(
            "SELECT redirect_uris, client_name, software_id FROM oauth_clients WHERE client_id = $1",
            id.to_string()
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        Ok(row.map(|row| RegisteredClient {
            client_id: id,
            redirect_uris: row.redirect_uris,
            client_name: row.client_name,
            software_id: row.software_id,
            kind: ClientKind::Public,
        }))
    }

    async fn touch_used(&self, id: OAuthClientId, now: Timestamp) -> Result<(), OAuthStoreError> {
        sqlx::query!(
            "UPDATE oauth_clients
                SET last_used_at = timestamptz 'epoch' + $2::bigint * interval '1 microsecond'
              WHERE client_id = $1",
            id.to_string(),
            ts_to_micros(now)
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(())
    }

    async fn delete(&self, id: OAuthClientId) -> Result<bool, OAuthStoreError> {
        let deleted = sqlx::query!(
            "DELETE FROM oauth_clients
              WHERE client_id = $1
                AND NOT EXISTS (SELECT 1 FROM oauth_grants WHERE client_id = $1)",
            id.to_string()
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(deleted.rows_affected() > 0)
    }
}

struct FamilyRow {
    id: Uuid,
    client_id: String,
    user_id: Uuid,
    team_id: Option<Uuid>,
    api_key_id: Option<Uuid>,
    kind: String,
    scopes: Vec<String>,
    resource: String,
    refresh_hash: Vec<u8>,
    replaced_by: Option<Uuid>,
    expires_us: i64,
    revoked: bool,
    created_us: i64,
}

fn hash_of(raw: &[u8]) -> Result<[u8; 32], OAuthStoreError> {
    <[u8; 32]>::try_from(raw).map_err(|_| db("stored refresh hash is not 32 bytes"))
}

fn current_of(rows: &[FamilyRow]) -> Result<&FamilyRow, OAuthStoreError> {
    let mut open = rows.iter().filter(|row| row.replaced_by.is_none());
    match (open.next(), open.next()) {
        (Some(current), None) => Ok(current),
        _ => Err(db("grant family has no single current refresh token")),
    }
}

fn grant_row(rows: &[FamilyRow]) -> Result<GrantRow, OAuthStoreError> {
    let current = current_of(rows)?;
    let retired = rows
        .iter()
        .filter(|row| row.replaced_by.is_some())
        .map(|row| hash_of(&row.refresh_hash))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(GrantRow {
        current_refresh_hash: hash_of(&current.refresh_hash)?,
        retired_refresh_hashes: retired,
        revoked: current.revoked,
        refresh_expires_at: ts_from_micros(current.expires_us).map_err(db)?,
    })
}

fn record_of(family: Uuid, rows: &[FamilyRow]) -> Result<GrantRecord, OAuthStoreError> {
    let first = rows
        .iter()
        .find(|row| row.id == family)
        .ok_or_else(|| db("grant family lost its first row"))?;
    let scopes = first
        .scopes
        .iter()
        .map(|scope| {
            scope
                .parse::<OAuthScope>()
                .map_err(|()| db("stored grant scope does not parse"))
        })
        .collect::<Result<BTreeSet<_>, _>>()?;
    Ok(GrantRecord {
        id: OAuthGrantId::new(from_uuid(family)),
        user: UserId::new(from_uuid(first.user_id)),
        client: first
            .client_id
            .parse()
            .map_err(|_| db("stored grant client id does not parse"))?,
        team: TeamId::new(from_uuid(
            first
                .team_id
                .ok_or_else(|| db("stored grant has no team"))?,
        )),
        key: first.api_key_id.map(|key| ApiKeyId::new(from_uuid(key))),
        kind: first
            .kind
            .parse::<GrantKind>()
            .map_err(|_| db("stored grant kind does not parse"))?,
        scopes,
        audience: Url::parse(&first.resource).map_err(|_| db("stored grant audience"))?,
        row: grant_row(rows)?,
        created_at: ts_from_micros(first.created_us).map_err(db)?,
    })
}

/// Reads and writes grant families through the admission pool.
#[derive(Debug, Clone)]
pub struct PgGrants {
    pool: PgPool,
}

impl PgGrants {
    pub fn new(pools: &PgPools) -> PgGrants {
        PgGrants {
            pool: pools.admission().clone(),
        }
    }
}

impl GrantRepo for PgGrants {
    async fn create(&self, grant: &GrantRecord) -> Result<(), OAuthStoreError> {
        if !grant.row.retired_refresh_hashes.is_empty() {
            return Err(db("a new grant family has no retired refresh tokens"));
        }
        let id = to_uuid(grant.id.ulid());
        sqlx::query!(
            "INSERT INTO oauth_grants
                (id, family_id, client_id, user_id, team_id, api_key_id, kind, scopes, resource,
                 refresh_token_sha256, expires_at, created_at, revoked_at)
             VALUES ($1, $1, $2, $3, $4, $12, $5, $6, $7, $8,
                     timestamptz 'epoch' + $9::bigint * interval '1 microsecond',
                     timestamptz 'epoch' + $10::bigint * interval '1 microsecond',
                     CASE WHEN $11 THEN now() END)",
            id,
            grant.client.to_string(),
            to_uuid(grant.user.ulid()),
            to_uuid(grant.team.ulid()),
            grant.kind.name(),
            &grant
                .scopes
                .iter()
                .map(OAuthScope::wire)
                .collect::<Vec<_>>(),
            grant.audience.as_str(),
            grant.row.current_refresh_hash.as_slice(),
            ts_to_micros(grant.row.refresh_expires_at),
            ts_to_micros(grant.created_at),
            grant.row.revoked,
            grant.key.map(|key| to_uuid(key.ulid()))
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(())
    }

    async fn rotate(
        &self,
        family: OAuthGrantId,
        presented_hash: &[u8; 32],
        new_hash: &[u8; 32],
        now: Timestamp,
    ) -> Result<RefreshOutcome, OAuthStoreError> {
        let family_id = to_uuid(family.ulid());
        let mut tx = self.pool.begin().await.map_err(db)?;
        if !lock_family(&mut tx, family_id).await? {
            return Ok(RefreshOutcome::ReuseDetected);
        }
        let rows = sqlx::query_as!(
            FamilyRow,
            r#"SELECT id, client_id, user_id, team_id, api_key_id, kind, scopes, resource,
                      refresh_token_sha256 AS refresh_hash, replaced_by,
                      (extract(epoch from expires_at) * 1000000)::bigint AS "expires_us!",
                      revoked_at IS NOT NULL AS "revoked!",
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!"
                 FROM oauth_grants WHERE family_id = $1 ORDER BY id"#,
            family_id
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(db)?;
        if rows.is_empty() {
            return Ok(RefreshOutcome::ReuseDetected);
        }
        let outcome = classify_refresh(presented_hash, &grant_row(&rows)?, now);
        match outcome {
            RefreshOutcome::Rotated => {
                let current = current_of(&rows)?;
                let kind = current
                    .kind
                    .parse::<GrantKind>()
                    .map_err(|_| db("stored grant kind does not parse"))?;
                let lifetime = SignedDuration::try_from(refresh_ttl(kind)).map_err(db)?;
                let expires = now.checked_add(lifetime).map_err(db)?;
                let next = Uuid::from(Ulid::new());
                sqlx::query!(
                    "INSERT INTO oauth_grants
                        (id, family_id, client_id, user_id, team_id, api_key_id, kind, scopes, resource,
                         refresh_token_sha256, expires_at, created_at)
                     SELECT $2, family_id, client_id, user_id, team_id, api_key_id, kind, scopes, resource, $3,
                            timestamptz 'epoch' + $4::bigint * interval '1 microsecond', now()
                       FROM oauth_grants WHERE id = $1",
                    current.id,
                    next,
                    new_hash.as_slice(),
                    ts_to_micros(expires)
                )
                .execute(&mut *tx)
                .await
                .map_err(db)?;
                sqlx::query!(
                    "UPDATE oauth_grants
                        SET replaced_by = $2,
                            last_used_at = timestamptz 'epoch' + $3::bigint * interval '1 microsecond'
                      WHERE id = $1",
                    current.id,
                    next,
                    ts_to_micros(now)
                )
                .execute(&mut *tx)
                .await
                .map_err(db)?;
            }
            RefreshOutcome::ReuseDetected => {
                revoke_rows(&mut tx, family_id).await?;
            }
            RefreshOutcome::Expired => {}
        }
        tx.commit().await.map_err(db)?;
        Ok(outcome)
    }

    async fn revoke_family(&self, family: OAuthGrantId) -> Result<bool, OAuthStoreError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let family_id = to_uuid(family.ulid());
        lock_family(&mut tx, family_id).await?;
        let revoked = revoke_rows(&mut tx, family_id).await?;
        tx.commit().await.map_err(db)?;
        Ok(revoked)
    }

    async fn revoke_for_user(&self, user: UserId) -> Result<u64, OAuthStoreError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query_scalar!(
            "SELECT id FROM oauth_grants WHERE user_id = $1 AND id = family_id ORDER BY id FOR UPDATE",
            to_uuid(user.ulid())
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(db)?;
        let families = sqlx::query_scalar!(
            r#"WITH revoked AS (
                 UPDATE oauth_grants SET revoked_at = now()
                  WHERE user_id = $1 AND revoked_at IS NULL RETURNING family_id)
               SELECT count(DISTINCT family_id) AS "families!" FROM revoked"#,
            to_uuid(user.ulid())
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        u64::try_from(families).map_err(|_| db("negative family count"))
    }

    async fn list(&self, user: UserId) -> Result<Vec<GrantSummary>, OAuthStoreError> {
        let rows = sqlx::query!(
            r#"SELECT id, client_id, kind, scopes, revoked_at IS NOT NULL AS "revoked!",
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!"
                 FROM oauth_grants WHERE user_id = $1 AND id = family_id
                ORDER BY created_at, id"#,
            to_uuid(user.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|row| {
                Ok(GrantSummary {
                    id: OAuthGrantId::new(from_uuid(row.id)),
                    client: row
                        .client_id
                        .parse()
                        .map_err(|_| db("stored grant client id does not parse"))?,
                    kind: row
                        .kind
                        .parse::<GrantKind>()
                        .map_err(|_| db("stored grant kind does not parse"))?,
                    scopes: row
                        .scopes
                        .iter()
                        .map(|scope| {
                            scope
                                .parse::<OAuthScope>()
                                .map_err(|()| db("stored grant scope does not parse"))
                        })
                        .collect::<Result<BTreeSet<_>, _>>()?,
                    created_at: ts_from_micros(row.created_us).map_err(db)?,
                    revoked: row.revoked,
                })
            })
            .collect()
    }

    async fn get_by_hash(
        &self,
        refresh_hash: &[u8; 32],
    ) -> Result<Option<GrantRecord>, OAuthStoreError> {
        let family = sqlx::query_scalar!(
            "SELECT family_id FROM oauth_grants WHERE refresh_token_sha256 = $1",
            refresh_hash.as_slice()
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        let Some(family) = family else {
            return Ok(None);
        };
        self.family(family).await
    }

    async fn get(&self, family: OAuthGrantId) -> Result<Option<GrantRecord>, OAuthStoreError> {
        self.family(to_uuid(family.ulid())).await
    }
}

impl GrantAdminRepo for PgGrants {
    async fn revoke_audited(
        &self,
        audit: &AuditEntry,
        family: OAuthGrantId,
        owner: UserId,
    ) -> Result<bool, OAuthStoreError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let family_id = to_uuid(family.ulid());
        lock_family(&mut tx, family_id).await?;
        let revoked = revoke_rows(&mut tx, family_id).await?;
        write_audit_details(
            &mut tx,
            audit,
            Audited {
                action: "oauth_grant.revoke",
                target_kind: "oauth_grant",
                target_id: family.to_string(),
                org: None,
                team: None,
            },
            &serde_json::json!({ "user": owner.to_string() }),
        )
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(revoked)
    }
}

impl PgGrants {
    /// The whole family of `family` as one record, `None` when no such family exists.
    async fn family(&self, family: Uuid) -> Result<Option<GrantRecord>, OAuthStoreError> {
        let rows = sqlx::query_as!(
            FamilyRow,
            r#"SELECT id, client_id, user_id, team_id, api_key_id, kind, scopes, resource,
                      refresh_token_sha256 AS refresh_hash, replaced_by,
                      (extract(epoch from expires_at) * 1000000)::bigint AS "expires_us!",
                      revoked_at IS NOT NULL AS "revoked!",
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!"
                 FROM oauth_grants WHERE family_id = $1 ORDER BY id"#,
            family
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        if rows.is_empty() {
            return Ok(None);
        }
        record_of(family, &rows).map(Some)
    }
}

async fn revoke_rows(tx: &mut sqlx::PgConnection, family: Uuid) -> Result<bool, OAuthStoreError> {
    let revoked = sqlx::query!(
        "UPDATE oauth_grants SET revoked_at = now() WHERE family_id = $1 AND revoked_at IS NULL",
        family
    )
    .execute(tx)
    .await
    .map_err(db)?;
    Ok(revoked.rows_affected() > 0)
}

async fn lock_family(tx: &mut sqlx::PgConnection, family: Uuid) -> Result<bool, OAuthStoreError> {
    let head = sqlx::query_scalar!(
        "SELECT id FROM oauth_grants WHERE id = $1 FOR UPDATE",
        family
    )
    .fetch_optional(tx)
    .await
    .map_err(db)?;
    Ok(head.is_some())
}

/// The teams a user belongs to, for the team an authorization is made for. Reads through the
/// admission pool.
#[derive(Debug, Clone)]
pub struct PgUserTeams {
    pool: PgPool,
}

impl PgUserTeams {
    pub fn new(pools: &PgPools) -> PgUserTeams {
        PgUserTeams {
            pool: pools.admission().clone(),
        }
    }

    /// The live teams `user` is a member of, by name.
    pub async fn teams_of(&self, user: UserId) -> Result<Vec<(TeamId, String)>, OAuthStoreError> {
        let rows = sqlx::query!(
            r#"SELECT DISTINCT t.id AS "id!", t.name AS "name!"
                 FROM memberships m
                 JOIN teams t ON t.id = m.team_id AND t.org_id = m.org_id
                WHERE m.user_id = $1 AND t.deleted_at IS NULL
                ORDER BY t.name, t.id"#,
            to_uuid(user.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        Ok(rows
            .into_iter()
            .map(|row| (TeamId::new(from_uuid(row.id)), row.name))
            .collect())
    }
}
