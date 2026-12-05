//! Credential writes with the scope's configuration revision bumped in the same transaction
//! (design §8.13).

use litellm_domain::credential::CredentialKind;
use litellm_domain::ids::{CredentialId, OrgId, UserId};
use litellm_ports::config::{ConfigScope, CredentialRow};
use litellm_ports::credentials::{
    AuditedCredentialRepo, CredentialOwner, CredentialRepo, CredentialRepoError, NewCredential,
    OauthCredentialRepo, OauthRepoError,
};
use litellm_ports::jobs::LeaderLease;
use litellm_ports::secrets::{KekId, SealedRecord};
use litellm_ports::tenancy::AuditEntry;
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid};
use crate::jobs::fence;
use crate::pools::PgPools;
use crate::revision::bump;
use crate::tenancy::{Audited, write_audit_details};

const OWNER_NAME_INDEX: &str = "credentials_owner_name";

/// Writes credentials through the admin pool.
#[derive(Debug, Clone)]
pub struct PgCredentialRepo {
    pool: PgPool,
}

impl PgCredentialRepo {
    pub fn new(pools: &PgPools) -> PgCredentialRepo {
        PgCredentialRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(e: impl std::fmt::Display) -> CredentialRepoError {
    CredentialRepoError::Db(e.to_string())
}

fn write_error(e: sqlx::Error) -> CredentialRepoError {
    let duplicate = e
        .as_database_error()
        .and_then(|d| d.constraint())
        .is_some_and(|c| c == OWNER_NAME_INDEX);
    if duplicate {
        CredentialRepoError::DuplicateName
    } else {
        db(e)
    }
}

fn owner_org_uuid(scope: &ConfigScope) -> Option<Uuid> {
    match scope {
        ConfigScope::Global => None,
        ConfigScope::Org(id) => Some(to_uuid(id.ulid())),
    }
}

/// The active KEK, read with `kek_state` held `FOR SHARE` until the transaction ends (D42): a
/// KEK transition (which locks the row `FOR UPDATE`) waits for this transaction, and one that
/// starts after a transition sees its result. `None` before initialization.
pub(crate) async fn share_active_kek(
    conn: &mut PgConnection,
) -> Result<Option<KekId>, sqlx::Error> {
    let active = sqlx::query_scalar!("SELECT active_kek_id FROM kek_state WHERE id = 1 FOR SHARE")
        .fetch_optional(conn)
        .await?;
    Ok(active.map(KekId))
}

/// Rejects a record not sealed under the active KEK ([`share_active_kek`], D42).
pub(crate) async fn require_active_kek(
    conn: &mut PgConnection,
    sealed: &SealedRecord,
) -> Result<(), CredentialRepoError> {
    let active = share_active_kek(conn).await.map_err(db)?;
    if active.as_ref() == Some(&sealed.kek_id) {
        Ok(())
    } else {
        Err(CredentialRepoError::StaleKek)
    }
}

fn version(raw: i64) -> Result<u64, CredentialRepoError> {
    u64::try_from(raw).map_err(|_| db(format!("negative credential version {raw}")))
}

/// Writes the row of `c` and returns its version (1). The caller holds the transaction, has
/// checked the active KEK ([`require_active_kek`]) and bumps the revision.
pub(crate) async fn insert_row(
    conn: &mut PgConnection,
    c: &NewCredential,
) -> Result<u64, CredentialRepoError> {
    let row = sqlx::query!(
        "INSERT INTO credentials (id, owner_org, owner_user_id, name, credential_kind, \
         allowed_provider, allowed_origins, ciphertext, wrapped_dek, kek_id) \
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10) RETURNING version",
        to_uuid(c.id.ulid()),
        owner_org_uuid(&c.scope),
        c.owner_user.map(|u| to_uuid(u.ulid())),
        c.name,
        c.kind.name(),
        c.allowed_provider,
        &c.allowed_origins,
        c.sealed.ciphertext,
        c.sealed.wrapped_dek,
        c.sealed.kek_id.0
    )
    .fetch_one(conn)
    .await
    .map_err(write_error)?;
    version(row.version)
}

/// The audit row of a credential write; it names the credential, never its payload.
pub(crate) async fn audit_credential(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    action: &str,
    id: CredentialId,
    org: Option<OrgId>,
) -> Result<(), CredentialRepoError> {
    write_audit_details(
        conn,
        audit,
        Audited {
            action,
            target_kind: "credential",
            target_id: id.to_string(),
            org,
            team: None,
        },
        &serde_json::json!({}),
    )
    .await
    .map_err(db)
}

impl PgCredentialRepo {
    async fn insert_with(
        &self,
        audit: Option<&AuditEntry>,
        c: &NewCredential,
    ) -> Result<u64, CredentialRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        require_active_kek(&mut tx, &c.sealed).await?;
        let version = insert_row(&mut tx, c).await?;
        bump(&mut tx, &c.scope).await.map_err(db)?;
        if let Some(audit) = audit {
            let org = match c.scope {
                ConfigScope::Global => None,
                ConfigScope::Org(org) => Some(org),
            };
            audit_credential(&mut tx, audit, "credential.create", c.id, org).await?;
        }
        tx.commit().await.map_err(db)?;
        Ok(version)
    }
}

impl AuditedCredentialRepo for PgCredentialRepo {
    async fn insert_audited(
        &self,
        audit: &AuditEntry,
        c: &NewCredential,
    ) -> Result<u64, CredentialRepoError> {
        self.insert_with(Some(audit), c).await
    }

    async fn replace_sealed_audited(
        &self,
        audit: &AuditEntry,
        id: CredentialId,
        expected_version: u64,
        owner: &CredentialOwner,
        sealed: &SealedRecord,
    ) -> Result<u64, CredentialRepoError> {
        self.replace_with(Some(audit), id, expected_version, owner, sealed)
            .await
    }
}

impl CredentialRepo for PgCredentialRepo {
    async fn insert(&self, c: &NewCredential) -> Result<u64, CredentialRepoError> {
        self.insert_with(None, c).await
    }

    async fn replace_sealed(
        &self,
        id: CredentialId,
        expected_version: u64,
        owner: &CredentialOwner,
        sealed: &SealedRecord,
    ) -> Result<u64, CredentialRepoError> {
        self.replace_with(None, id, expected_version, owner, sealed)
            .await
    }
}

impl PgCredentialRepo {
    async fn replace_with(
        &self,
        audit: Option<&AuditEntry>,
        id: CredentialId,
        expected_version: u64,
        owner: &CredentialOwner,
        sealed: &SealedRecord,
    ) -> Result<u64, CredentialRepoError> {
        let expected = i64::try_from(expected_version).map_err(|_| db("version out of range"))?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        require_active_kek(&mut tx, sealed).await?;
        let row = sqlx::query!(
            "UPDATE credentials SET ciphertext = $3, wrapped_dek = $4, kek_id = $5, \
             version = version + 1, reauth_required = false, updated_at = now() \
             WHERE id = $1 AND version = $2 \
             AND owner_org IS NOT DISTINCT FROM $6 AND owner_user_id IS NOT DISTINCT FROM $7 \
             AND credential_kind = $8 RETURNING owner_org, version",
            to_uuid(id.ulid()),
            expected,
            sealed.ciphertext,
            sealed.wrapped_dek,
            sealed.kek_id.0,
            owner_org_uuid(&owner.scope),
            owner.owner_user.map(|u| to_uuid(u.ulid())),
            owner.kind.name()
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(CredentialRepoError::VersionConflict)?;
        let scope = match row.owner_org {
            None => ConfigScope::Global,
            Some(org) => ConfigScope::Org(OrgId::new(from_uuid(org))),
        };
        bump(&mut tx, &scope).await.map_err(db)?;
        if let Some(audit) = audit {
            let org = match scope {
                ConfigScope::Global => None,
                ConfigScope::Org(org) => Some(org),
            };
            audit_credential(&mut tx, audit, "credential.update_payload", id, org).await?;
        }
        tx.commit().await.map_err(db)?;
        version(row.version)
    }
}

/// The provider OAuth refresh job's reads and fenced writes, through the admin pool.
#[derive(Debug, Clone)]
pub struct PgOauthCredentialRepo {
    pool: PgPool,
}

impl PgOauthCredentialRepo {
    pub fn new(pools: &PgPools) -> PgOauthCredentialRepo {
        PgOauthCredentialRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn oauth_db(e: impl std::fmt::Display) -> OauthRepoError {
    OauthRepoError::Db(e.to_string())
}

fn scope_of(owner_org: Option<Uuid>) -> ConfigScope {
    match owner_org {
        None => ConfigScope::Global,
        Some(org) => ConfigScope::Org(OrgId::new(from_uuid(org))),
    }
}

impl OauthCredentialRepo for PgOauthCredentialRepo {
    async fn ensure_leader(&self, lease: &LeaderLease) -> Result<(), OauthRepoError> {
        let mut tx = self.pool.begin().await.map_err(oauth_db)?;
        fence(&mut tx, lease)
            .await
            .map_err(OauthRepoError::Fenced)?;
        tx.commit().await.map_err(oauth_db)
    }

    async fn refreshable(&self) -> Result<Vec<CredentialRow>, OauthRepoError> {
        let rows = sqlx::query!(
            "SELECT id, owner_org, owner_user_id, name, allowed_provider, allowed_origins, \
             ciphertext, wrapped_dek, kek_id, version FROM credentials \
             WHERE credential_kind = 'oauth_device' AND NOT reauth_required \
             AND NOT per_user_oauth ORDER BY id"
        )
        .fetch_all(&self.pool)
        .await
        .map_err(oauth_db)?;
        rows.into_iter()
            .map(|r| {
                Ok(CredentialRow {
                    id: CredentialId::new(from_uuid(r.id)),
                    owner_org: r.owner_org.map(|o| OrgId::new(from_uuid(o))),
                    owner_user_id: r.owner_user_id.map(|u| UserId::new(from_uuid(u))),
                    name: r.name,
                    kind: CredentialKind::OauthDevice,
                    allowed_provider: r.allowed_provider,
                    allowed_origins: r.allowed_origins,
                    sealed: SealedRecord {
                        kek_id: KekId(r.kek_id),
                        wrapped_dek: r.wrapped_dek,
                        ciphertext: r.ciphertext,
                    },
                    version: u64::try_from(r.version).map_err(|_| {
                        oauth_db(format!("negative credential version {}", r.version))
                    })?,
                })
            })
            .collect()
    }

    async fn rotate(
        &self,
        lease: &LeaderLease,
        id: CredentialId,
        expected_version: u64,
        sealed: &SealedRecord,
    ) -> Result<u64, OauthRepoError> {
        let expected =
            i64::try_from(expected_version).map_err(|_| oauth_db("version out of range"))?;
        let mut tx = self.pool.begin().await.map_err(oauth_db)?;
        fence(&mut tx, lease)
            .await
            .map_err(OauthRepoError::Fenced)?;
        require_active_kek(&mut tx, sealed)
            .await
            .map_err(|e| match e {
                CredentialRepoError::StaleKek => OauthRepoError::StaleKek,
                other => oauth_db(other),
            })?;
        let row = sqlx::query!(
            "UPDATE credentials SET ciphertext = $3, wrapped_dek = $4, kek_id = $5, \
             version = version + 1, updated_at = now() WHERE id = $1 AND version = $2 \
             AND credential_kind = 'oauth_device' AND NOT reauth_required \
             RETURNING owner_org, version",
            to_uuid(id.ulid()),
            expected,
            sealed.ciphertext,
            sealed.wrapped_dek,
            sealed.kek_id.0
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(oauth_db)?
        .ok_or(OauthRepoError::VersionConflict)?;
        bump(&mut tx, &scope_of(row.owner_org))
            .await
            .map_err(oauth_db)?;
        tx.commit().await.map_err(oauth_db)?;
        u64::try_from(row.version).map_err(|_| oauth_db("negative credential version"))
    }

    async fn require_reauth(
        &self,
        lease: &LeaderLease,
        id: CredentialId,
        expected_version: u64,
    ) -> Result<bool, OauthRepoError> {
        let expected =
            i64::try_from(expected_version).map_err(|_| oauth_db("version out of range"))?;
        let mut tx = self.pool.begin().await.map_err(oauth_db)?;
        fence(&mut tx, lease)
            .await
            .map_err(OauthRepoError::Fenced)?;
        let updated = sqlx::query!(
            "UPDATE credentials SET reauth_required = true, updated_at = now() \
             WHERE id = $1 AND version = $2 AND credential_kind = 'oauth_device' RETURNING id",
            to_uuid(id.ulid()),
            expected
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(oauth_db)?;
        tx.commit().await.map_err(oauth_db)?;
        Ok(updated.is_some())
    }
}
