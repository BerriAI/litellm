//! Per-user upstream MCP credentials (`mcpuser_credentials`), sealed row by row under the data
//! key of the user's organization (design §8.10.9, plan P7 D7 and OD-5).

use std::collections::BTreeMap;
use std::fmt;

use jiff::Timestamp;
use litellm_domain::ids::{IdentityProviderId, McpServerId, OrgId, UserId};
use litellm_domain::mcp::variable::Resolved;
use litellm_ports::mcp::{
    NewUserCredential, PutOutcome, SsoAssertion, SsoAssertionStore, StoredSsoAssertion,
    StoredUserCredential, StoredUserVariables, UpstreamCredentialStore, UserCredentialError,
    UserCredentialKind, UserCredentialMeta, UserVariableStore,
};
use litellm_ports::secrets::{OrgDekError, OrgRowSealer, OrgSealError, UserSealed};
use litellm_ports::tenancy::AuditEntry;
use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};
use sqlx::PgPool;
use ulid::Ulid;
use uuid::Uuid;
use zeroize::Zeroizing;

use crate::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit_details};

const MAX_PUT_ATTEMPTS: usize = 5;

/// Reads and writes credentials through the admission pool; `sealer` holds the organization keys.
pub struct PgUpstreamCredentials<S> {
    pool: PgPool,
    sealer: S,
}

impl<S> PgUpstreamCredentials<S> {
    pub fn new(pools: &PgPools, sealer: S) -> PgUpstreamCredentials<S> {
        PgUpstreamCredentials {
            pool: pools.admission().clone(),
            sealer,
        }
    }
}

impl<S> fmt::Debug for PgUpstreamCredentials<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PgUpstreamCredentials(..)")
    }
}

fn db(e: impl fmt::Display) -> UserCredentialError {
    UserCredentialError::Db(e.to_string())
}

fn seal_failure(e: OrgSealError) -> UserCredentialError {
    match e {
        OrgSealError::Dek(OrgDekError::Db(message)) => UserCredentialError::Db(message),
        OrgSealError::NoActiveKek | OrgSealError::Dek(OrgDekError::StaleKek) => {
            UserCredentialError::StaleKek
        }
        OrgSealError::Dek(_) | OrgSealError::Envelope(_) => UserCredentialError::Unreadable,
    }
}

fn aad(user: UserId, server: McpServerId, kind: UserCredentialKind, version: u64) -> Vec<u8> {
    format!(
        "lgw-mcp-user-credential-v1|{user}|{server}|{}|{version}",
        kind.name()
    )
    .into_bytes()
}

fn version(raw: i64) -> Result<u64, UserCredentialError> {
    u64::try_from(raw).map_err(|_| db(format!("negative credential version {raw}")))
}

fn kind_of(name: &str) -> Result<UserCredentialKind, UserCredentialError> {
    UserCredentialKind::from_name(name)
        .ok_or_else(|| db(format!("unknown credential kind `{name}`")))
}

fn timestamp(micros: Option<i64>) -> Result<Option<Timestamp>, UserCredentialError> {
    micros.map(ts_from_micros).transpose().map_err(db)
}

impl<S: OrgRowSealer> PgUpstreamCredentials<S> {
    async fn sealed(
        &self,
        credential: &NewUserCredential,
        version: u64,
    ) -> Result<UserSealed, UserCredentialError> {
        let aad = aad(credential.user, credential.server, credential.kind, version);
        self.sealer
            .seal(credential.org, &aad, credential.secret.expose().as_bytes())
            .await
            .map_err(seal_failure)
    }

    async fn current_version(
        &self,
        credential: &NewUserCredential,
    ) -> Result<u64, UserCredentialError> {
        let current = sqlx::query_scalar!(
            "SELECT version FROM mcp_user_credentials
              WHERE user_id = $1 AND server_id = $2 AND kind = $3",
            to_uuid(credential.user.ulid()),
            to_uuid(credential.server.ulid()),
            credential.kind.name()
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        current.map_or(Ok(0), version)
    }

    /// Inserts the first version. With `audit` the audit row is written in the same transaction.
    async fn insert_first(
        &self,
        credential: &NewUserCredential,
        audit: Option<&AuditEntry>,
    ) -> Result<bool, UserCredentialError> {
        let sealed = self.sealed(credential, 1).await?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let inserted = sqlx::query!(
            "INSERT INTO mcp_user_credentials
                (id, user_id, org_id, server_id, kind, ciphertext, dek_wrapped, expires_at,
                 scopes, issuer, subject, binding_proof)
             VALUES ($1, $2, $3, $4, $5, $6, $7,
                     timestamptz 'epoch' + $8::bigint * interval '1 microsecond',
                     $9, $10, $11, $12)
             ON CONFLICT (user_id, server_id, kind) DO NOTHING",
            Uuid::from(Ulid::new()),
            to_uuid(credential.user.ulid()),
            to_uuid(credential.org.ulid()),
            to_uuid(credential.server.ulid()),
            credential.kind.name(),
            sealed.ciphertext,
            sealed.dek_wrapped,
            credential.expires_at.map(ts_to_micros),
            &credential.scopes,
            credential.issuer.as_deref(),
            credential.subject.as_deref(),
            credential.binding_proof.as_deref()
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        if inserted.rows_affected() != 1 {
            return Ok(false);
        }
        if let Some(audit) = audit {
            record_credential(
                &mut tx,
                audit,
                CredentialWrite {
                    action: "mcp_user_credential_write",
                    target_kind: "mcp_user_credential",
                    org: credential.org,
                    user: credential.user,
                    server: credential.server,
                    kind: credential.kind.name(),
                },
            )
            .await?;
        }
        tx.commit().await.map_err(db)?;
        Ok(true)
    }

    /// Replaces the row if it is still at `expected_version`. With `audit` the audit row is
    /// written in the same transaction.
    async fn update_if_version(
        &self,
        credential: &NewUserCredential,
        expected_version: u64,
        audit: Option<&AuditEntry>,
    ) -> Result<PutOutcome, UserCredentialError> {
        let next = expected_version
            .checked_add(1)
            .ok_or_else(|| db("credential version overflow"))?;
        let sealed = self.sealed(credential, next).await?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let updated = sqlx::query!(
            "UPDATE mcp_user_credentials
                SET org_id = $4, ciphertext = $5, dek_wrapped = $6,
                    expires_at = timestamptz 'epoch' + $7::bigint * interval '1 microsecond',
                    scopes = $8, issuer = $9, subject = $10, binding_proof = $11,
                    version = $12, updated_at = now()
              WHERE user_id = $1 AND server_id = $2 AND kind = $3 AND version = $13",
            to_uuid(credential.user.ulid()),
            to_uuid(credential.server.ulid()),
            credential.kind.name(),
            to_uuid(credential.org.ulid()),
            sealed.ciphertext,
            sealed.dek_wrapped,
            credential.expires_at.map(ts_to_micros),
            &credential.scopes,
            credential.issuer.as_deref(),
            credential.subject.as_deref(),
            credential.binding_proof.as_deref(),
            i64::try_from(next).map_err(|_| db("credential version overflow"))?,
            i64::try_from(expected_version).map_err(|_| db("credential version overflow"))?
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        if updated.rows_affected() != 1 {
            return Ok(PutOutcome::Stale);
        }
        if let Some(audit) = audit {
            record_credential(
                &mut tx,
                audit,
                CredentialWrite {
                    action: "mcp_user_credential_write",
                    target_kind: "mcp_user_credential",
                    org: credential.org,
                    user: credential.user,
                    server: credential.server,
                    kind: credential.kind.name(),
                },
            )
            .await?;
        }
        tx.commit().await.map_err(db)?;
        Ok(PutOutcome::Stored { version: next })
    }
}

/// What a credential or variable write is, for its audit row.
struct CredentialWrite<'a> {
    action: &'a str,
    target_kind: &'a str,
    org: OrgId,
    user: UserId,
    server: McpServerId,
    kind: &'a str,
}

/// The `audit_log` row (and its outbox event) of a credential or variable write. It names the user,
/// the server and the credential kind, never a value.
async fn record_credential(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    audit: &AuditEntry,
    write: CredentialWrite<'_>,
) -> Result<(), UserCredentialError> {
    let CredentialWrite {
        action,
        target_kind,
        org,
        user,
        server,
        kind,
    } = write;
    write_audit_details(
        tx,
        audit,
        Audited {
            action,
            target_kind,
            target_id: format!("{user}:{server}"),
            org: Some(org),
            team: None,
        },
        &serde_json::json!({ "user": user.to_string(), "server": server.to_string(), "kind": kind }),
    )
    .await
    .map_err(db)
}

impl<S: OrgRowSealer> UpstreamCredentialStore for PgUpstreamCredentials<S> {
    async fn get(
        &self,
        user: UserId,
        server: McpServerId,
        kind: UserCredentialKind,
    ) -> Result<Option<StoredUserCredential>, UserCredentialError> {
        let row = sqlx::query!(
            r#"SELECT org_id, ciphertext, dek_wrapped, scopes, issuer, subject, binding_proof, version,
                      (extract(epoch from expires_at) * 1000000)::bigint AS expires_us
                 FROM mcp_user_credentials
                WHERE user_id = $1 AND server_id = $2 AND kind = $3"#,
            to_uuid(user.ulid()),
            to_uuid(server.ulid()),
            kind.name()
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        let Some(row) = row else {
            return Ok(None);
        };
        let version = version(row.version)?;
        let org = OrgId::new(from_uuid(row.org_id));
        let plain = self
            .sealer
            .open(
                org,
                &aad(user, server, kind, version),
                &UserSealed {
                    ciphertext: row.ciphertext,
                    dek_wrapped: row.dek_wrapped,
                },
            )
            .await
            .map_err(seal_failure)?;
        let secret =
            String::from_utf8(plain.to_vec()).map_err(|_| UserCredentialError::Unreadable)?;
        Ok(Some(StoredUserCredential {
            user,
            org,
            server,
            kind,
            secret: SecretValue::new(secret),
            expires_at: timestamp(row.expires_us)?,
            scopes: row.scopes,
            issuer: row.issuer,
            subject: row.subject,
            binding_proof: row.binding_proof,
            version,
        }))
    }

    async fn put(
        &self,
        credential: &NewUserCredential,
        audit: &AuditEntry,
    ) -> Result<u64, UserCredentialError> {
        for _ in 0..MAX_PUT_ATTEMPTS {
            let expected = self.current_version(credential).await?;
            if expected == 0 {
                if self.insert_first(credential, Some(audit)).await? {
                    return Ok(1);
                }
                continue;
            }
            if let PutOutcome::Stored { version } = self
                .update_if_version(credential, expected, Some(audit))
                .await?
            {
                return Ok(version);
            }
        }
        Err(db("credential row kept changing under concurrent writers"))
    }

    /// A refresh rotation: a system write that is not an administrative event and carries no audit.
    async fn put_if_version(
        &self,
        credential: &NewUserCredential,
        expected_version: u64,
    ) -> Result<PutOutcome, UserCredentialError> {
        self.update_if_version(credential, expected_version, None)
            .await
    }

    async fn delete(
        &self,
        user: UserId,
        server: McpServerId,
        kind: UserCredentialKind,
        audit: &AuditEntry,
    ) -> Result<bool, UserCredentialError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let deleted = sqlx::query!(
            "DELETE FROM mcp_user_credentials WHERE user_id = $1 AND server_id = $2 AND kind = $3
             RETURNING org_id",
            to_uuid(user.ulid()),
            to_uuid(server.ulid()),
            kind.name()
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        let Some(row) = deleted else {
            return Ok(false);
        };
        record_credential(
            &mut tx,
            audit,
            CredentialWrite {
                action: "mcp_user_credential_delete",
                target_kind: "mcp_user_credential",
                org: OrgId::new(from_uuid(row.org_id)),
                user,
                server,
                kind: kind.name(),
            },
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(true)
    }

    async fn list_for_server(
        &self,
        server: McpServerId,
    ) -> Result<Vec<UserCredentialMeta>, UserCredentialError> {
        let rows = sqlx::query!(
            r#"SELECT user_id, org_id, kind, scopes, version,
                      (extract(epoch from expires_at) * 1000000)::bigint AS expires_us,
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!"
                 FROM mcp_user_credentials WHERE server_id = $1
                ORDER BY user_id, kind"#,
            to_uuid(server.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|row| {
                Ok(UserCredentialMeta {
                    user: UserId::new(from_uuid(row.user_id)),
                    org: OrgId::new(from_uuid(row.org_id)),
                    kind: kind_of(&row.kind)?,
                    expires_at: timestamp(row.expires_us)?,
                    scopes: row.scopes,
                    version: version(row.version)?,
                    updated_at: ts_from_micros(row.updated_us).map_err(db)?,
                })
            })
            .collect()
    }

    async fn delete_for_org(&self, org: OrgId) -> Result<u64, UserCredentialError> {
        let deleted = sqlx::query!(
            "DELETE FROM mcp_user_credentials WHERE org_id = $1",
            to_uuid(org.ulid())
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(deleted.rows_affected())
    }
}

/// Reads and writes per-user variable sets (`mcp_user_variables`), sealed like credentials.
pub struct PgUserVariables<S> {
    pool: PgPool,
    sealer: S,
}

impl<S> PgUserVariables<S> {
    pub fn new(pools: &PgPools, sealer: S) -> PgUserVariables<S> {
        PgUserVariables {
            pool: pools.admission().clone(),
            sealer,
        }
    }
}

impl<S> fmt::Debug for PgUserVariables<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PgUserVariables(..)")
    }
}

fn variables_aad(user: UserId, server: McpServerId, version: u64) -> Vec<u8> {
    format!("lgw-mcp-user-variables-v1|{user}|{server}|{version}").into_bytes()
}

impl<S: OrgRowSealer> PgUserVariables<S> {
    async fn sealed(
        &self,
        user: UserId,
        org: OrgId,
        server: McpServerId,
        values: &Resolved,
        version: u64,
    ) -> Result<UserSealed, UserCredentialError> {
        let exposed: BTreeMap<&str, &str> = values
            .iter()
            .map(|(name, value)| (name.as_str(), value.expose()))
            .collect();
        let plain = Zeroizing::new(serde_json::to_vec(&exposed).map_err(db)?);
        self.sealer
            .seal(org, &variables_aad(user, server, version), &plain)
            .await
            .map_err(seal_failure)
    }

    async fn current_version(
        &self,
        user: UserId,
        server: McpServerId,
    ) -> Result<u64, UserCredentialError> {
        let current = sqlx::query_scalar!(
            "SELECT version FROM mcp_user_variables WHERE user_id = $1 AND server_id = $2",
            to_uuid(user.ulid()),
            to_uuid(server.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        current.map_or(Ok(0), version)
    }

    async fn insert_first(
        &self,
        user: UserId,
        org: OrgId,
        server: McpServerId,
        values: &Resolved,
        audit: &AuditEntry,
    ) -> Result<bool, UserCredentialError> {
        let sealed = self.sealed(user, org, server, values, 1).await?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let inserted = sqlx::query!(
            "INSERT INTO mcp_user_variables (id, user_id, org_id, server_id, ciphertext, dek_wrapped)
             VALUES ($1, $2, $3, $4, $5, $6)
             ON CONFLICT (user_id, server_id) DO NOTHING",
            Uuid::from(Ulid::new()),
            to_uuid(user.ulid()),
            to_uuid(org.ulid()),
            to_uuid(server.ulid()),
            sealed.ciphertext,
            sealed.dek_wrapped
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        if inserted.rows_affected() != 1 {
            return Ok(false);
        }
        record_credential(
            &mut tx,
            audit,
            CredentialWrite {
                action: "mcp_user_variables_write",
                target_kind: "mcp_user_variables",
                org,
                user,
                server,
                kind: "variables",
            },
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(true)
    }

    async fn update_if_version(
        &self,
        user: UserId,
        org: OrgId,
        server: McpServerId,
        values: &Resolved,
        expected: u64,
        audit: &AuditEntry,
    ) -> Result<Option<u64>, UserCredentialError> {
        let next = expected
            .checked_add(1)
            .ok_or_else(|| db("variables version overflow"))?;
        let sealed = self.sealed(user, org, server, values, next).await?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let updated = sqlx::query!(
            "UPDATE mcp_user_variables
                SET org_id = $3, ciphertext = $4, dek_wrapped = $5, version = $6, updated_at = now()
              WHERE user_id = $1 AND server_id = $2 AND version = $7",
            to_uuid(user.ulid()),
            to_uuid(server.ulid()),
            to_uuid(org.ulid()),
            sealed.ciphertext,
            sealed.dek_wrapped,
            i64::try_from(next).map_err(|_| db("variables version overflow"))?,
            i64::try_from(expected).map_err(|_| db("variables version overflow"))?
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        if updated.rows_affected() != 1 {
            return Ok(None);
        }
        record_credential(
            &mut tx,
            audit,
            CredentialWrite {
                action: "mcp_user_variables_write",
                target_kind: "mcp_user_variables",
                org,
                user,
                server,
                kind: "variables",
            },
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(Some(next))
    }
}

impl<S: OrgRowSealer> UserVariableStore for PgUserVariables<S> {
    async fn get(
        &self,
        user: UserId,
        server: McpServerId,
    ) -> Result<Option<StoredUserVariables>, UserCredentialError> {
        let row = sqlx::query!(
            "SELECT org_id, ciphertext, dek_wrapped, version FROM mcp_user_variables
              WHERE user_id = $1 AND server_id = $2",
            to_uuid(user.ulid()),
            to_uuid(server.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        let Some(row) = row else {
            return Ok(None);
        };
        let version = version(row.version)?;
        let plain = self
            .sealer
            .open(
                OrgId::new(from_uuid(row.org_id)),
                &variables_aad(user, server, version),
                &UserSealed {
                    ciphertext: row.ciphertext,
                    dek_wrapped: row.dek_wrapped,
                },
            )
            .await
            .map_err(seal_failure)?;
        let values: BTreeMap<String, String> =
            serde_json::from_slice(&plain).map_err(|_| UserCredentialError::Unreadable)?;
        Ok(Some(StoredUserVariables {
            values: values
                .into_iter()
                .map(|(name, value)| (name, SecretValue::new(value)))
                .collect(),
            version,
        }))
    }

    async fn put(
        &self,
        user: UserId,
        org: OrgId,
        server: McpServerId,
        values: &Resolved,
        audit: &AuditEntry,
    ) -> Result<u64, UserCredentialError> {
        for _ in 0..MAX_PUT_ATTEMPTS {
            let expected = self.current_version(user, server).await?;
            if expected == 0 {
                if self.insert_first(user, org, server, values, audit).await? {
                    return Ok(1);
                }
                continue;
            }
            if let Some(next) = self
                .update_if_version(user, org, server, values, expected, audit)
                .await?
            {
                return Ok(next);
            }
        }
        Err(db("variables row kept changing under concurrent writers"))
    }

    async fn delete(
        &self,
        user: UserId,
        server: McpServerId,
        audit: &AuditEntry,
    ) -> Result<bool, UserCredentialError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let deleted = sqlx::query!(
            "DELETE FROM mcp_user_variables WHERE user_id = $1 AND server_id = $2
             RETURNING org_id",
            to_uuid(user.ulid()),
            to_uuid(server.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        let Some(row) = deleted else {
            return Ok(false);
        };
        record_credential(
            &mut tx,
            audit,
            CredentialWrite {
                action: "mcp_user_variables_delete",
                target_kind: "mcp_user_variables",
                org: OrgId::new(from_uuid(row.org_id)),
                user,
                server,
                kind: "variables",
            },
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(true)
    }
}

/// Reads and writes login assertions (`mcp_sso_assertions`), sealed under the organization key
/// with the user and identity provider bound into the ciphertext.
pub struct PgSsoAssertions<S> {
    pool: PgPool,
    sealer: S,
}

impl<S> PgSsoAssertions<S> {
    pub fn new(pools: &PgPools, sealer: S) -> PgSsoAssertions<S> {
        PgSsoAssertions {
            pool: pools.admission().clone(),
            sealer,
        }
    }
}

impl<S> fmt::Debug for PgSsoAssertions<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PgSsoAssertions(..)")
    }
}

fn assertion_aad(user: UserId, idp: IdentityProviderId) -> Vec<u8> {
    format!("lgw-mcp-sso-assertion-v1|{user}|{idp}").into_bytes()
}

#[derive(Serialize)]
struct AssertionPlain<'a> {
    subject_token: &'a str,
    refresh_token: Option<&'a str>,
}

#[derive(Deserialize)]
struct OpenedAssertion {
    subject_token: String,
    refresh_token: Option<String>,
}

impl<S: OrgRowSealer> SsoAssertionStore for PgSsoAssertions<S> {
    async fn get(
        &self,
        user: UserId,
        idp: IdentityProviderId,
    ) -> Result<Option<StoredSsoAssertion>, UserCredentialError> {
        let row = sqlx::query!(
            r#"SELECT org_id, ciphertext, dek_wrapped,
                      (extract(epoch from expires_at) * 1000000)::bigint AS "expires_us!"
                 FROM mcp_sso_assertions WHERE user_id = $1 AND idp_id = $2"#,
            to_uuid(user.ulid()),
            to_uuid(idp.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        let Some(row) = row else {
            return Ok(None);
        };
        let org = OrgId::new(from_uuid(row.org_id));
        let plain = self
            .sealer
            .open(
                org,
                &assertion_aad(user, idp),
                &UserSealed {
                    ciphertext: row.ciphertext,
                    dek_wrapped: row.dek_wrapped,
                },
            )
            .await
            .map_err(seal_failure)?;
        let opened: OpenedAssertion =
            serde_json::from_slice(&plain).map_err(|_| UserCredentialError::Unreadable)?;
        Ok(Some(StoredSsoAssertion {
            user,
            org,
            idp,
            assertion: SsoAssertion {
                subject_token: SecretValue::new(opened.subject_token),
                refresh_token: opened.refresh_token.map(SecretValue::new),
                expires_at: ts_from_micros(row.expires_us).map_err(db)?,
            },
        }))
    }

    async fn put(&self, stored: &StoredSsoAssertion) -> Result<(), UserCredentialError> {
        let plain = Zeroizing::new(
            serde_json::to_vec(&AssertionPlain {
                subject_token: stored.assertion.subject_token.expose(),
                refresh_token: stored
                    .assertion
                    .refresh_token
                    .as_ref()
                    .map(SecretValue::expose),
            })
            .map_err(db)?,
        );
        let sealed = self
            .sealer
            .seal(stored.org, &assertion_aad(stored.user, stored.idp), &plain)
            .await
            .map_err(seal_failure)?;
        sqlx::query!(
            "INSERT INTO mcp_sso_assertions (id, user_id, org_id, idp_id, ciphertext, dek_wrapped, expires_at)
             VALUES ($1, $2, $3, $4, $5, $6, timestamptz 'epoch' + $7::bigint * interval '1 microsecond')
             ON CONFLICT (user_id, idp_id) DO UPDATE
                SET org_id = EXCLUDED.org_id, ciphertext = EXCLUDED.ciphertext,
                    dek_wrapped = EXCLUDED.dek_wrapped, expires_at = EXCLUDED.expires_at,
                    created_at = now()",
            Uuid::from(Ulid::new()),
            to_uuid(stored.user.ulid()),
            to_uuid(stored.org.ulid()),
            to_uuid(stored.idp.ulid()),
            sealed.ciphertext,
            sealed.dek_wrapped,
            ts_to_micros(stored.assertion.expires_at)
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(())
    }

    async fn delete(
        &self,
        user: UserId,
        idp: IdentityProviderId,
    ) -> Result<bool, UserCredentialError> {
        let deleted = sqlx::query!(
            "DELETE FROM mcp_sso_assertions WHERE user_id = $1 AND idp_id = $2",
            to_uuid(user.ulid()),
            to_uuid(idp.ulid())
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(deleted.rows_affected() > 0)
    }
}
