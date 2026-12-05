//! `user_provider_connections` and the `per_user_oauth` credentials (design §8.11.1; plan P10
//! Task 14): `PersonalConnectionRepo` over PostgreSQL. The token is only ever ciphertext here.

use jiff::Timestamp;
use litellm_domain::ids::{CredentialId, OrgId, TeamId, UserId};
use litellm_ports::provider_connections::{
    CallConnection, ConnectionRepoError, PersonalConnectionRepo, PersonalCredential,
    StoredConnection,
};
use litellm_ports::tenancy::AuditEntry;
use serde_json::json;
use sqlx::PgPool;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit_details};

#[derive(Debug, Clone)]
pub struct PgPersonalConnections {
    pool: PgPool,
}

impl PgPersonalConnections {
    pub fn new(pools: &PgPools) -> PgPersonalConnections {
        PgPersonalConnections {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> ConnectionRepoError {
    ConnectionRepoError::Db(error.to_string())
}

fn credential(
    id: Uuid,
    name: String,
    provider: Option<String>,
    org: Option<Uuid>,
) -> PersonalCredential {
    PersonalCredential {
        id: CredentialId::new(from_uuid(id)),
        name,
        provider: provider.unwrap_or_default(),
        org: org.map(|o| OrgId::new(from_uuid(o))),
    }
}

impl PersonalConnectionRepo for PgPersonalConnections {
    async fn list(
        &self,
        user: UserId,
    ) -> Result<Vec<(PersonalCredential, Option<StoredConnection>)>, ConnectionRepoError> {
        sqlx::query!(
            r#"SELECT c.id, c.name, c.allowed_provider, c.owner_org,
                      u.team_id AS "team_id?", u.ciphertext AS "ciphertext?",
                      (extract(epoch from u.connected_at) * 1000000)::bigint AS "connected_us?",
                      (u.state = 'reauth_required') AS "reauth?"
                 FROM credentials c
                 LEFT JOIN user_provider_connections u
                        ON u.credential_id = c.id AND u.user_id = $1
                WHERE c.per_user_oauth
                  AND (c.owner_org IS NULL
                       OR c.owner_org IN (SELECT m.org_id FROM memberships m WHERE m.user_id = $1))
                ORDER BY c.name, c.id"#,
            to_uuid(user.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?
        .into_iter()
        .map(|r| {
            let stored = match (r.team_id, r.ciphertext, r.connected_us) {
                (Some(team), Some(ciphertext), Some(us)) => Some(StoredConnection {
                    team: TeamId::new(from_uuid(team)),
                    ciphertext,
                    connected_at: ts_from_micros(us).map_err(db)?,
                    reauth_required: r.reauth.unwrap_or(false),
                }),
                _ => None,
            };
            Ok((
                credential(r.id, r.name, r.allowed_provider, r.owner_org),
                stored,
            ))
        })
        .collect()
    }

    async fn credential(
        &self,
        user: UserId,
        name: &str,
    ) -> Result<Option<PersonalCredential>, ConnectionRepoError> {
        Ok(sqlx::query!(
            r#"SELECT c.id, c.name, c.allowed_provider, c.owner_org
                 FROM credentials c
                WHERE c.per_user_oauth AND c.name = $2
                  AND (c.owner_org IS NULL
                       OR c.owner_org IN (SELECT m.org_id FROM memberships m WHERE m.user_id = $1))
                ORDER BY c.owner_org NULLS LAST
                LIMIT 1"#,
            to_uuid(user.ulid()),
            name
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?
        .map(|r| credential(r.id, r.name, r.allowed_provider, r.owner_org)))
    }

    async fn team_of(
        &self,
        user: UserId,
        org: Option<OrgId>,
    ) -> Result<Option<TeamId>, ConnectionRepoError> {
        Ok(sqlx::query_scalar!(
            r#"SELECT m.team_id AS "team_id!"
                 FROM memberships m JOIN teams t ON t.id = m.team_id AND t.deleted_at IS NULL
                WHERE m.user_id = $1 AND m.team_id IS NOT NULL
                  AND ($2::uuid IS NULL OR m.org_id = $2)
                ORDER BY m.team_id
                LIMIT 1"#,
            to_uuid(user.ulid()),
            org.map(|o| to_uuid(o.ulid()))
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?
        .map(|team| TeamId::new(from_uuid(team))))
    }

    async fn put(
        &self,
        audit: &AuditEntry,
        user: UserId,
        credential: &PersonalCredential,
        team: TeamId,
        ciphertext: &[u8],
        at: Timestamp,
    ) -> Result<(), ConnectionRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query!(
            "INSERT INTO user_provider_connections
               (id, user_id, credential_id, team_id, ciphertext, dek_id, state, connected_at)
             VALUES ($1, $2, $3, $4, $5, $6, 'connected',
                     timestamptz 'epoch' + $7::bigint * interval '1 microsecond')
             ON CONFLICT (user_id, credential_id) DO UPDATE
               SET team_id = EXCLUDED.team_id, ciphertext = EXCLUDED.ciphertext,
                   dek_id = EXCLUDED.dek_id, state = 'connected',
                   connected_at = EXCLUDED.connected_at,
                   version = user_provider_connections.version + 1",
            to_uuid(ulid::Ulid::new()),
            to_uuid(user.ulid()),
            to_uuid(credential.id.ulid()),
            to_uuid(team.ulid()),
            ciphertext,
            format!("team:{team}"),
            ts_to_micros(at)
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        write_audit_details(
            &mut tx,
            audit,
            Audited {
                action: "provider_connection.connected",
                target_kind: "provider_connection",
                target_id: credential.id.to_string(),
                org: credential.org,
                team: Some(team),
            },
            &json!({"credential": credential.name}),
        )
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)
    }

    async fn delete(
        &self,
        audit: &AuditEntry,
        user: UserId,
        credential: &PersonalCredential,
    ) -> Result<bool, ConnectionRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let removed = sqlx::query_scalar!(
            "DELETE FROM user_provider_connections WHERE user_id = $1 AND credential_id = $2
             RETURNING team_id",
            to_uuid(user.ulid()),
            to_uuid(credential.id.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        if let Some(team) = removed {
            write_audit_details(
                &mut tx,
                audit,
                Audited {
                    action: "provider_connection.disconnected",
                    target_kind: "provider_connection",
                    target_id: credential.id.to_string(),
                    org: credential.org,
                    team: Some(TeamId::new(from_uuid(team))),
                },
                &json!({"credential": credential.name}),
            )
            .await
            .map_err(db)?;
        }
        tx.commit().await.map_err(db)?;
        Ok(removed.is_some())
    }

    async fn record_start(
        &self,
        audit: &AuditEntry,
        credential: &PersonalCredential,
        team: TeamId,
    ) -> Result<(), ConnectionRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        write_audit_details(
            &mut conn,
            audit,
            Audited {
                action: "provider_connection.start",
                target_kind: "provider_connection",
                target_id: credential.id.to_string(),
                org: credential.org,
                team: Some(team),
            },
            &json!({"credential": credential.name}),
        )
        .await
        .map_err(db)
    }

    async fn connection(
        &self,
        user: UserId,
        credential_id: CredentialId,
    ) -> Result<Option<CallConnection>, ConnectionRepoError> {
        let Some(r) = sqlx::query!(
            r#"SELECT c.id, c.name, c.allowed_provider, c.owner_org,
                      u.team_id, u.ciphertext, u.version
                 FROM user_provider_connections u
                 JOIN credentials c ON c.id = u.credential_id
                WHERE u.user_id = $1 AND u.credential_id = $2
                  AND u.state = 'connected' AND c.per_user_oauth
                  AND (c.owner_org IS NULL
                       OR c.owner_org IN (SELECT m.org_id FROM memberships m WHERE m.user_id = $1))"#,
            to_uuid(user.ulid()),
            to_uuid(credential_id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?
        else {
            return Ok(None);
        };
        Ok(Some(CallConnection {
            credential: credential(r.id, r.name, r.allowed_provider, r.owner_org),
            team: TeamId::new(from_uuid(r.team_id)),
            ciphertext: r.ciphertext,
            version: u64::try_from(r.version).map_err(db)?,
        }))
    }

    async fn rotate(
        &self,
        user: UserId,
        credential: CredentialId,
        expected_version: u64,
        ciphertext: &[u8],
    ) -> Result<bool, ConnectionRepoError> {
        let expected = i64::try_from(expected_version).map_err(db)?;
        let updated = sqlx::query!(
            "UPDATE user_provider_connections
                SET ciphertext = $4, version = version + 1
              WHERE user_id = $1 AND credential_id = $2 AND version = $3
                AND state = 'connected'",
            to_uuid(user.ulid()),
            to_uuid(credential.ulid()),
            expected,
            ciphertext
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(updated.rows_affected() == 1)
    }

    async fn mark_reauth(
        &self,
        user: UserId,
        credential: CredentialId,
        expected_version: u64,
    ) -> Result<bool, ConnectionRepoError> {
        let expected = i64::try_from(expected_version).map_err(db)?;
        let updated = sqlx::query!(
            "UPDATE user_provider_connections
                SET state = 'reauth_required', version = version + 1
              WHERE user_id = $1 AND credential_id = $2 AND version = $3",
            to_uuid(user.ulid()),
            to_uuid(credential.ulid()),
            expected
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(updated.rows_affected() == 1)
    }
}
