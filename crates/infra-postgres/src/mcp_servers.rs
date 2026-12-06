//! Management of server rows (design §8.10.15, plan P7 Task 30). Each write bumps the revision of
//! the owner scope and writes its audit entry in the transaction of the write.

use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::ids::{CredentialId, McpServerId, OrgId, UserId};
use litellm_domain::mcp::pin::ToolDef;
use litellm_domain::mcp::price::DEFAULT_PRICE_TOOL;
use litellm_domain::mcp::server::{ApprovalStatus, McpServerDef, ProtocolPin};
use litellm_domain::money::Money;
use litellm_ports::config::{ConfigScope, McpServerRow, ServerSettings};
use litellm_ports::credentials::CredentialRepoError;
use litellm_ports::idempotency::IdempotencyKey;
use litellm_ports::mcp::{
    LinkedClientChange, McpServerRepo, ReferencedCredential, ServerCredentialRefs, ServerRepoError,
    SigningKeyRepo, SigningKeyRow, SigningKeyState,
};
use litellm_ports::mcp_server_ops::{
    HealthErrorClass, HealthStatus, ImportEntry, ImportFailure, PromotedCredential,
    PromotedOAuthClient, ServerHealth, ServerOpsRepo,
};
use litellm_ports::platform::AdminReach;
use litellm_ports::tenancy::AuditEntry;
use serde_json::json;
use sqlx::{PgConnection, PgPool};
use url::Url;
use uuid::Uuid;

use crate::credentials::{
    audit_credential, insert_row as insert_credential_row, require_active_kek,
};
use crate::ids::{duration_to_micros, from_uuid, to_uuid, ts_from_micros};
use crate::mcp::{
    McpRepoError, fetch_scope_servers, fetch_server, fetch_visible_servers, insert_row, scope_of,
};
use crate::mcp_catalog::put_price_row;
use crate::memories::reach_params;
use crate::pools::PgPools;
use crate::revision;
use crate::tenancy::{Audited, write_audit_details};

#[derive(Debug, Clone)]
pub struct PgMcpServerRepo {
    pool: PgPool,
}

impl PgMcpServerRepo {
    pub fn new(pools: &PgPools) -> PgMcpServerRepo {
        PgMcpServerRepo {
            pool: pools.admin().clone(),
        }
    }

    /// The server an earlier request with the same idempotency key made; `None` when there is no
    /// live record.
    async fn replay(&self, key: &IdempotencyKey) -> Result<Option<McpServerId>, ServerRepoError> {
        let live = sqlx::query!(
            r#"SELECT request_sha256 = $3 AS "same!", resource_id
                 FROM idempotency_keys
                WHERE principal_id = $1 AND key = $2 AND expires_at > clock_timestamp()"#,
            key.principal_id,
            key.key,
            hex::encode(key.request_sha256)
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        let Some(record) = live else {
            return Ok(None);
        };
        if !record.same {
            return Err(ServerRepoError::IdempotencyMismatch);
        }
        record
            .resource_id
            .and_then(|text| text.parse().ok())
            .map(Some)
            .ok_or(ServerRepoError::NotFound)
    }
}

fn db(error: impl std::fmt::Display) -> ServerRepoError {
    ServerRepoError::Db(error.to_string())
}

impl From<McpRepoError> for ServerRepoError {
    fn from(error: McpRepoError) -> ServerRepoError {
        match error {
            McpRepoError::NameTaken => ServerRepoError::NameTaken,
            McpRepoError::PrefixTaken => ServerRepoError::PrefixTaken,
            McpRepoError::UnknownServer => ServerRepoError::NotFound,
            McpRepoError::Db(detail) => ServerRepoError::Db(detail),
        }
    }
}

fn unique_violation(error: sqlx::Error) -> ServerRepoError {
    let constraint = error
        .as_database_error()
        .and_then(|d| d.constraint())
        .unwrap_or_default();
    match constraint {
        "mcp_servers_short_prefix_live" => ServerRepoError::PrefixTaken,
        "mcp_servers_owner_name_live" => ServerRepoError::NameTaken,
        _ => db(error),
    }
}

async fn audit(
    tx: &mut PgConnection,
    entry: &AuditEntry,
    action: &'static str,
    id: McpServerId,
    owner: Option<OrgId>,
    details: serde_json::Value,
) -> Result<(), ServerRepoError> {
    write_audit_details(
        tx,
        entry,
        Audited {
            action,
            target_kind: "mcp_server",
            target_id: id.to_string(),
            org: owner,
            team: None,
        },
        &details,
    )
    .await
    .map_err(db)
}

async fn owner_of(
    tx: &mut PgConnection,
    id: McpServerId,
) -> Result<Option<Option<OrgId>>, ServerRepoError> {
    Ok(fetch_server(tx, id)
        .await
        .map_err(db)?
        .map(|row| row.def.owner_org))
}

impl McpServerRepo for PgMcpServerRepo {
    async fn get(&self, id: McpServerId) -> Result<Option<McpServerRow>, ServerRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch_server(&mut conn, id).await.map_err(db)
    }

    async fn credential(
        &self,
        id: CredentialId,
    ) -> Result<Option<ReferencedCredential>, ServerRepoError> {
        let row = sqlx::query!(
            "SELECT credential_kind, owner_org, owner_user_id FROM credentials WHERE id = $1",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(|row| {
            Ok(ReferencedCredential {
                kind: row.credential_kind.parse().map_err(db)?,
                owner_org: row
                    .owner_org
                    .map(|org| OrgId::new(crate::ids::from_uuid(org))),
                owner_user: row
                    .owner_user_id
                    .map(|user| UserId::new(crate::ids::from_uuid(user))),
            })
        })
        .transpose()
    }

    async fn team_org(
        &self,
        team: litellm_domain::ids::TeamId,
    ) -> Result<Option<OrgId>, ServerRepoError> {
        let org = sqlx::query_scalar!(
            "SELECT org_id FROM teams WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(team.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        Ok(org.map(|id| OrgId::new(crate::ids::from_uuid(id))))
    }

    async fn list(&self, owner: Option<OrgId>) -> Result<Vec<McpServerRow>, ServerRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch_scope_servers(&mut conn, owner).await.map_err(db)
    }

    async fn list_visible(
        &self,
        reach: &AdminReach,
        org: Option<OrgId>,
    ) -> Result<Vec<McpServerRow>, ServerRepoError> {
        let (all, orgs) = reach_params(reach);
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch_visible_servers(&mut conn, all, &orgs, org).await.map_err(db)
    }

    async fn create(
        &self,
        entry: &AuditEntry,
        id: McpServerId,
        def: &McpServerDef,
        default_price: Money,
        credentials: &ServerCredentialRefs,
        created_by: UserId,
        client: Option<&PromotedOAuthClient>,
        idempotency: Option<&IdempotencyKey>,
    ) -> Result<McpServerId, ServerRepoError> {
        if let Some(key) = idempotency
            && let Some(replayed) = self.replay(key).await?
        {
            return Ok(replayed);
        }
        let mut tx = self.pool.begin().await.map_err(db)?;
        insert_row(&mut tx, id, def, Some(created_by)).await?;
        put_price_row(&mut tx, id, DEFAULT_PRICE_TOOL, default_price)
            .await
            .map_err(db)?;
        if credentials.credential.is_some() || credentials.variables.is_some() {
            sqlx::query!(
                "UPDATE mcp_servers SET credential_id = $2, variables_credential_id = $3
                  WHERE id = $1",
                to_uuid(id.ulid()),
                credentials.credential.map(|id| to_uuid(id.ulid())),
                credentials.variables.map(|id| to_uuid(id.ulid()))
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        }
        if def.approval_status == ApprovalStatus::PendingReview {
            sqlx::query!(
                "UPDATE mcp_servers SET submitted_by_user_id = $2, submitted_at = now() WHERE id = $1",
                to_uuid(id.ulid()),
                to_uuid(created_by.ulid())
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        }
        if let Some(client) = client {
            link_oauth_client(&mut tx, id, client).await?;
        }
        change_linked_client(&mut tx, id, def, &credentials.client).await?;
        revision::bump(&mut tx, &scope_of(def.owner_org))
            .await
            .map_err(db)?;
        let action = if def.approval_status == ApprovalStatus::PendingReview {
            "mcp_server.submit"
        } else {
            "mcp_server.create"
        };
        audit(
            &mut tx,
            entry,
            action,
            id,
            def.owner_org,
            json!({
                "name": def.name,
                "transport": def.transport.name(),
                "oauth_client_migrated": client.is_some(),
                "credential_id": credentials.credential.map(|id| id.to_string()),
                "variables_credential_id": credentials.variables.map(|id| id.to_string()),
                "linked_client": linked_client_audit(&credentials.client),
                "default_cost_per_query": default_price.amount().to_string(),
            }),
        )
        .await?;
        if let Some(key) = idempotency {
            let recorded = sqlx::query!(
                "INSERT INTO idempotency_keys
                   (principal_id, key, request_sha256, completed, resource_id, expires_at)
                 VALUES ($1, $2, $3, true, $4, clock_timestamp() + interval '24 hours')",
                key.principal_id,
                key.key,
                hex::encode(key.request_sha256),
                id.to_string()
            )
            .execute(&mut *tx)
            .await;
            if let Err(error) = recorded {
                let raced = error
                    .as_database_error()
                    .is_some_and(|d| d.code().as_deref() == Some("23505"));
                drop(tx);
                if raced && let Some(replayed) = self.replay(key).await? {
                    return Ok(replayed);
                }
                return Err(db(error));
            }
        }
        tx.commit().await.map_err(db)?;
        Ok(id)
    }

    async fn update(
        &self,
        entry: &AuditEntry,
        id: McpServerId,
        def: &McpServerDef,
        default_price: Option<Money>,
        credentials: &ServerCredentialRefs,
        settings: &ServerSettings,
        expected_version: u64,
        updated_by: UserId,
    ) -> Result<McpServerRow, ServerRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let timeout_ms = i32::try_from(settings.timeout.as_millis())
            .map_err(|_| ServerRepoError::InvalidSettings)?;
        let rpm = settings
            .rpm
            .map(i32::try_from)
            .transpose()
            .map_err(|_| ServerRepoError::InvalidSettings)?;
        let max_concurrent = settings
            .max_concurrent_requests
            .map(i32::try_from)
            .transpose()
            .map_err(|_| ServerRepoError::InvalidSettings)?;
        let default_group = settings
            .features
            .sampling_default_model_group
            .map(|group| to_uuid(group.ulid()));
        if let Some(group) = default_group {
            // The group must be one the server's owner can use: its own, a global one for a global
            // server, or a global one granted to the owner organization.
            let usable = sqlx::query_scalar!(
                r#"SELECT EXISTS (
                       SELECT 1 FROM model_groups g, mcp_servers s
                        WHERE s.id = $1 AND s.deleted_at IS NULL AND g.id = $2
                          AND g.deleted_at IS NULL
                          AND (g.owner_org = s.owner_org
                               OR (g.owner_org IS NULL
                                   AND (s.owner_org IS NULL
                                        OR EXISTS (SELECT 1 FROM grants gr
                                                    WHERE gr.model_group_id = g.id
                                                      AND gr.org_id = s.owner_org))))
                   ) AS "usable!""#,
                to_uuid(id.ulid()),
                group
            )
            .fetch_one(&mut *tx)
            .await
            .map_err(db)?;
            if !usable {
                return Err(ServerRepoError::InvalidSettings);
            }
        }
        let auth = serde_json::to_value(&def.auth).map_err(db)?;
        let headers = serde_json::to_value(&def.static_headers).map_err(db)?;
        let protocol = match def.protocol {
            ProtocolPin::Auto => "auto",
            ProtocolPin::Fixed(version) => version.name(),
        };
        let expected = i64::try_from(expected_version).map_err(db)?;
        let updated = sqlx::query!(
            "UPDATE mcp_servers
                SET alias = $3, short_prefix = $4, url = $5, protocol_version = $6, auth = $7,
                    static_headers = $8, forward_headers = $9, visibility = $10,
                    network_exposure = $11, timeout_ms = $13, rpm = $14,
                    max_concurrent_requests = $15, allow_sampling = $16,
                    allow_elicitation = $17, sampling_default_model_group_id = $18,
                    retry_read_only = $19, credential_id = $20, variables_credential_id = $21,
                    version = version + 1,
                    config_version = config_version + 1, updated_by_user_id = $12,
                    updated_at = now()
              WHERE id = $1 AND deleted_at IS NULL AND version = $2",
            to_uuid(id.ulid()),
            expected,
            def.alias.as_deref(),
            def.short_prefix.as_deref(),
            def.url.as_ref().map(Url::as_str),
            protocol,
            auth,
            headers,
            &def.forward_headers,
            def.visibility.name(),
            def.network_exposure.name(),
            to_uuid(updated_by.ulid()),
            timeout_ms,
            rpm,
            max_concurrent,
            settings.features.allow_sampling,
            settings.features.allow_elicitation,
            default_group,
            settings.features.retry_read_only,
            credentials.credential.map(|id| to_uuid(id.ulid())),
            credentials.variables.map(|id| to_uuid(id.ulid()))
        )
        .execute(&mut *tx)
        .await
        .map_err(unique_violation)?;
        if updated.rows_affected() == 0 {
            return Err(match owner_of(&mut tx, id).await? {
                Some(_) => ServerRepoError::VersionConflict,
                None => ServerRepoError::NotFound,
            });
        }
        if let Some(price) = default_price {
            put_price_row(&mut tx, id, DEFAULT_PRICE_TOOL, price)
                .await
                .map_err(db)?;
        }
        change_linked_client(&mut tx, id, def, &credentials.client).await?;
        revision::bump(&mut tx, &scope_of(def.owner_org))
            .await
            .map_err(db)?;
        audit(
            &mut tx,
            entry,
            "mcp_server.update",
            id,
            def.owner_org,
            json!({
                "name": def.name,
                "credential_id": credentials.credential.map(|id| id.to_string()),
                "variables_credential_id": credentials.variables.map(|id| id.to_string()),
                "linked_client": linked_client_audit(&credentials.client),
                "default_cost_per_query": default_price.map(|price| price.amount().to_string()),
            }),
        )
        .await?;
        let row = fetch_server(&mut tx, id)
            .await
            .map_err(db)?
            .ok_or(ServerRepoError::NotFound)?;
        tx.commit().await.map_err(db)?;
        Ok(row)
    }

    async fn delete(&self, entry: &AuditEntry, id: McpServerId) -> Result<(), ServerRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let owner = owner_of(&mut tx, id)
            .await?
            .ok_or(ServerRepoError::NotFound)?;
        sqlx::query!(
            "UPDATE mcp_servers SET deleted_at = now(), version = version + 1, updated_at = now()
              WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        revision::bump(&mut tx, &scope_of(owner))
            .await
            .map_err(db)?;
        audit(&mut tx, entry, "mcp_server.delete", id, owner, json!({})).await?;
        tx.commit().await.map_err(db)
    }

    async fn review(
        &self,
        entry: &AuditEntry,
        id: McpServerId,
        reviewer: UserId,
        approve: bool,
        notes: Option<&str>,
    ) -> Result<McpServerRow, ServerRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let owner = owner_of(&mut tx, id)
            .await?
            .ok_or(ServerRepoError::NotFound)?;
        let decided = sqlx::query!(
            "UPDATE mcp_servers
                SET approval_status = CASE WHEN $2 THEN 'active' ELSE 'rejected' END,
                    reviewed_by_user_id = $3, reviewed_at = now(), review_notes = $4,
                    config_version = config_version + CASE WHEN $2 THEN 1 ELSE 0 END,
                    version = version + 1, updated_at = now()
              WHERE id = $1 AND deleted_at IS NULL
                AND (approval_status = 'pending_review' OR ($2 AND approval_status = 'rejected'))",
            to_uuid(id.ulid()),
            approve,
            to_uuid(reviewer.ulid()),
            notes
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        if decided.rows_affected() == 0 {
            return Err(ServerRepoError::NotReviewable);
        }
        revision::bump(&mut tx, &scope_of(owner))
            .await
            .map_err(db)?;
        audit(
            &mut tx,
            entry,
            if approve {
                "mcp_server.approve"
            } else {
                "mcp_server.reject"
            },
            id,
            owner,
            json!({}),
        )
        .await?;
        let row = fetch_server(&mut tx, id)
            .await
            .map_err(db)?
            .ok_or(ServerRepoError::NotFound)?;
        tx.commit().await.map_err(db)?;
        Ok(row)
    }
}

fn credential_failure(error: CredentialRepoError) -> ServerRepoError {
    match error {
        CredentialRepoError::DuplicateName => db("the client credential name is taken"),
        other => db(other),
    }
}

/// Stores the sealed credential row of a promoted client's secret under the active key and
/// audits it, inside the caller's transaction. The server's own write bumps the revision of the
/// same scope.
async fn store_client_credential(
    tx: &mut PgConnection,
    promoted: &PromotedCredential,
) -> Result<CredentialId, ServerRepoError> {
    let credential = &promoted.credential;
    require_active_kek(tx, &credential.sealed)
        .await
        .map_err(credential_failure)?;
    insert_credential_row(tx, credential)
        .await
        .map_err(credential_failure)?;
    let org = match credential.scope {
        ConfigScope::Global => None,
        ConfigScope::Org(org) => Some(org),
    };
    audit_credential(tx, &promoted.audit, "credential.create", credential.id, org)
        .await
        .map_err(credential_failure)?;
    Ok(credential.id)
}

/// Records the OAuth client a draft obtained and makes it the server's client, inside the
/// caller's transaction. A confidential client's secret is stored as a credential row first and
/// the client row points at it, so the secret is readable only through the credential store.
/// Applies a change of a server's linked client in the write's transaction. A replaced or removed
/// row is deleted; the credential it pointed at is kept, since it belongs to the credential store.
/// A new row takes its method and its issuer (the token endpoint) from the server's auth.
async fn change_linked_client(
    tx: &mut PgConnection,
    server: McpServerId,
    def: &McpServerDef,
    change: &LinkedClientChange,
) -> Result<(), ServerRepoError> {
    let write = match change {
        LinkedClientChange::Keep => return Ok(()),
        LinkedClientChange::Remove => None,
        LinkedClientChange::Replace(write) => Some(write),
    };
    let old = sqlx::query_scalar!(
        "SELECT oauth_client_id FROM mcp_servers WHERE id = $1",
        to_uuid(server.ulid())
    )
    .fetch_one(&mut *tx)
    .await
    .map_err(db)?;
    if let Some(old) = old {
        sqlx::query!(
            "UPDATE mcp_servers SET oauth_client_id = NULL WHERE id = $1",
            to_uuid(server.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        sqlx::query!("DELETE FROM mcp_oauth_clients WHERE id = $1", old)
            .execute(&mut *tx)
            .await
            .map_err(db)?;
    }
    let Some(write) = write else {
        return Ok(());
    };
    let (method, token_url) = def
        .auth
        .linked_client()
        .ok_or_else(|| db("the auth takes no linked client"))?;
    let row = to_uuid(ulid::Ulid::new());
    sqlx::query!(
        "INSERT INTO mcp_oauth_clients
           (id, server_id, issuer, client_id, credential_id, token_endpoint_auth_method)
         VALUES ($1, $2, $3, $4, $5, $6)",
        row,
        to_uuid(server.ulid()),
        token_url.as_str(),
        write.client_id,
        write.credential.map(|id| to_uuid(id.ulid())),
        method.name()
    )
    .execute(&mut *tx)
    .await
    .map_err(db)?;
    sqlx::query!(
        "UPDATE mcp_servers SET oauth_client_id = $2 WHERE id = $1",
        to_uuid(server.ulid()),
        row
    )
    .execute(&mut *tx)
    .await
    .map_err(db)?;
    Ok(())
}

/// How an audit entry records a change of the linked client: the new client id, never a key.
fn linked_client_audit(change: &LinkedClientChange) -> serde_json::Value {
    match change {
        LinkedClientChange::Keep => json!("kept"),
        LinkedClientChange::Remove => json!("removed"),
        LinkedClientChange::Replace(write) => json!({
            "client_id": write.client_id,
            "credential_id": write.credential.map(|id| id.to_string()),
        }),
    }
}

async fn link_oauth_client(
    tx: &mut PgConnection,
    server: McpServerId,
    client: &PromotedOAuthClient,
) -> Result<(), ServerRepoError> {
    let client_row = to_uuid(ulid::Ulid::new());
    let expires_micros = client.expires_at.map(|at| at.as_microsecond());
    let auth_method = client
        .auth_method
        .registered_name()
        .ok_or_else(|| db("a registered client cannot authenticate with a key"))?;
    let credential = match &client.credential {
        Some(promoted) => Some(to_uuid(store_client_credential(tx, promoted).await?.ulid())),
        None => None,
    };
    sqlx::query!(
        "INSERT INTO mcp_oauth_clients
           (id, server_id, issuer, client_id, credential_id, redirect_uris, expires_at,
            token_endpoint_auth_method)
         VALUES ($1, $2, $3, $4, $5, $6, to_timestamp($7::bigint::double precision / 1000000.0), $8)",
        client_row,
        to_uuid(server.ulid()),
        client.issuer,
        client.client_id,
        credential,
        &client.redirect_uris,
        expires_micros,
        auth_method
    )
    .execute(&mut *tx)
    .await
    .map_err(db)?;
    sqlx::query!(
        "UPDATE mcp_servers SET oauth_client_id = $2 WHERE id = $1",
        to_uuid(server.ulid()),
        client_row
    )
    .execute(&mut *tx)
    .await
    .map_err(db)?;
    Ok(())
}

impl ServerOpsRepo for PgMcpServerRepo {
    async fn has_oauth_client(&self, server: McpServerId) -> Result<bool, ServerRepoError> {
        sqlx::query_scalar!(
            r#"SELECT oauth_client_id IS NOT NULL AS "held!"
                 FROM mcp_servers WHERE id = $1 AND deleted_at IS NULL"#,
            to_uuid(server.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?
        .ok_or(ServerRepoError::NotFound)
    }

    async fn set_oauth_client(
        &self,
        entry: &AuditEntry,
        server: McpServerId,
        client: &PromotedOAuthClient,
    ) -> Result<(), ServerRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let owner = owner_of(&mut tx, server)
            .await?
            .ok_or(ServerRepoError::NotFound)?;
        let held = sqlx::query_scalar!(
            r#"SELECT oauth_client_id IS NOT NULL AS "held!"
                 FROM mcp_servers WHERE id = $1 AND deleted_at IS NULL FOR UPDATE"#,
            to_uuid(server.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(ServerRepoError::NotFound)?;
        if held {
            return Err(ServerRepoError::OauthClientExists);
        }
        link_oauth_client(&mut tx, server, client).await?;
        sqlx::query!(
            "UPDATE mcp_servers SET config_version = config_version + 1, updated_at = now()
              WHERE id = $1",
            to_uuid(server.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        revision::bump(&mut tx, &scope_of(owner))
            .await
            .map_err(db)?;
        audit(
            &mut tx,
            entry,
            "mcp_server.oauth_client_register",
            server,
            owner,
            json!({"oauth_client_stored_secret": client.credential.is_some()}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn create_many(
        &self,
        entries: &[ImportEntry],
        created_by: UserId,
    ) -> Result<(), ImportFailure> {
        let fail = |index: usize, error: ServerRepoError| ImportFailure { index, error };
        let mut tx = self.pool.begin().await.map_err(|e| fail(0, db(e)))?;
        for (index, entry) in entries.iter().enumerate() {
            insert_row(&mut tx, entry.id, &entry.def, Some(created_by))
                .await
                .map_err(|e| fail(index, e.into()))?;
            put_price_row(&mut tx, entry.id, DEFAULT_PRICE_TOOL, entry.default_price)
                .await
                .map_err(|e| fail(index, db(e)))?;
            revision::bump(&mut tx, &scope_of(entry.def.owner_org))
                .await
                .map_err(|e| fail(index, db(e)))?;
            audit(
                &mut tx,
                &entry.audit,
                "mcp_server.import",
                entry.id,
                entry.def.owner_org,
                json!({
                    "name": entry.def.name,
                    "transport": entry.def.transport.name(),
                    "default_cost_per_query": entry.default_price.amount().to_string(),
                }),
            )
            .await
            .map_err(|e| fail(index, e))?;
        }
        tx.commit().await.map_err(|e| fail(entries.len(), db(e)))
    }

    async fn health(&self, server: McpServerId) -> Result<Option<ServerHealth>, ServerRepoError> {
        let row = sqlx::query!(
            r#"SELECT status, error_class,
                      (extract(epoch from checked_at) * 1000000)::bigint AS "checked_us!",
                      checked_by_instance
                 FROM mcp_server_health WHERE server_id = $1"#,
            to_uuid(server.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(|r| {
            Ok::<ServerHealth, ServerRepoError>(ServerHealth {
                status: HealthStatus::from_name(&r.status)
                    .ok_or_else(|| db("unknown health status"))?,
                error_class: r
                    .error_class
                    .as_deref()
                    .map(|name| {
                        HealthErrorClass::from_name(name)
                            .ok_or_else(|| db("unknown health error class"))
                    })
                    .transpose()?,
                checked_at: crate::ids::ts_from_micros(r.checked_us).map_err(db)?,
                checked_by_instance: r.checked_by_instance,
            })
        })
        .transpose()
    }

    async fn record_health(
        &self,
        server: McpServerId,
        status: HealthStatus,
        error_class: Option<HealthErrorClass>,
        checked_by_instance: &str,
    ) -> Result<(), ServerRepoError> {
        Ok(crate::mcp::record_health_row(
            &self.pool,
            server,
            status,
            error_class,
            checked_by_instance,
        )
        .await?)
    }

    async fn pin(
        &self,
        entry: &AuditEntry,
        server: McpServerId,
        tools: &[ToolDef],
        pinned_by: UserId,
    ) -> Result<(), ServerRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let owner = owner_of(&mut tx, server)
            .await?
            .ok_or(ServerRepoError::NotFound)?;
        sqlx::query!(
            "DELETE FROM mcp_pinned_catalogs WHERE server_id = $1",
            to_uuid(server.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        let names: Vec<String> = tools.iter().map(|t| t.name.clone()).collect();
        let descriptions: Vec<Option<String>> =
            tools.iter().map(|t| t.description.clone()).collect();
        let schemas: Vec<serde_json::Value> =
            tools.iter().map(|t| t.input_schema.clone()).collect();
        sqlx::query!(
            "INSERT INTO mcp_pinned_catalogs (server_id, tool_name, description, input_schema, pinned_by_user_id)
             SELECT $1, t.tool_name, t.description, t.input_schema, $5
               FROM UNNEST($2::text[], $3::text[], $4::jsonb[])
                    AS t(tool_name, description, input_schema)",
            to_uuid(server.ulid()),
            &names,
            &descriptions as &[Option<String>],
            &schemas,
            to_uuid(pinned_by.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        revision::bump(&mut tx, &scope_of(owner))
            .await
            .map_err(db)?;
        audit(
            &mut tx,
            entry,
            if tools.is_empty() {
                "mcp_server.unpin"
            } else {
                "mcp_server.pin"
            },
            server,
            owner,
            json!({"tools": tools.len()}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn set_public_listing(
        &self,
        entry: &AuditEntry,
        server: McpServerId,
        listed: bool,
        expected_version: u64,
    ) -> Result<McpServerRow, ServerRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let expected = i64::try_from(expected_version).map_err(db)?;
        let updated = sqlx::query!(
            "UPDATE mcp_servers
                SET public_listing = $3, version = version + 1, updated_at = now()
              WHERE id = $1 AND deleted_at IS NULL AND version = $2",
            to_uuid(server.ulid()),
            expected,
            listed
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        if updated.rows_affected() == 0 {
            return Err(match owner_of(&mut tx, server).await? {
                Some(_) => ServerRepoError::VersionConflict,
                None => ServerRepoError::NotFound,
            });
        }
        let row = fetch_server(&mut tx, server)
            .await
            .map_err(db)?
            .ok_or(ServerRepoError::NotFound)?;
        audit(
            &mut tx,
            entry,
            "mcp_server.public_listing",
            server,
            row.def.owner_org,
            json!({"public_listing": listed}),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(row)
    }
}

/// A timestamp column read as microseconds since the epoch.
fn micros(us: i64) -> Result<Timestamp, ServerRepoError> {
    ts_from_micros(us).map_err(db)
}

/// One `mcp_signing_keys` row as the port shows it; a state the DDL does not allow is an error.
fn signing_key_row(
    server: Uuid,
    credential: Uuid,
    state: &str,
    created_us: i64,
    retired_us: Option<i64>,
    publish_until_us: Option<i64>,
) -> Result<SigningKeyRow, ServerRepoError> {
    Ok(SigningKeyRow {
        server: McpServerId::new(from_uuid(server)),
        credential: CredentialId::new(from_uuid(credential)),
        state: SigningKeyState::parse(state)
            .ok_or_else(|| db(format!("unknown signing key state {state}")))?,
        created_at: micros(created_us)?,
        retired_at: retired_us.map(micros).transpose()?,
        publish_until: publish_until_us.map(micros).transpose()?,
    })
}

fn signing_key_violation(error: sqlx::Error) -> ServerRepoError {
    let constraint = error
        .as_database_error()
        .and_then(|d| d.constraint())
        .unwrap_or_default();
    match constraint {
        "mcp_signing_keys_one_next" => ServerRepoError::NextKeyExists,
        "mcp_signing_keys_credential_once" => ServerRepoError::SigningKeyTaken,
        _ => db(error),
    }
}

impl SigningKeyRepo for PgMcpServerRepo {
    async fn signing_keys(
        &self,
        server: McpServerId,
    ) -> Result<Vec<SigningKeyRow>, ServerRepoError> {
        let rows = sqlx::query!(
            r#"SELECT server_id, credential_id, state,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from retired_at) * 1000000)::bigint AS "retired_us",
                      (extract(epoch from publish_until) * 1000000)::bigint AS "publish_until_us"
                 FROM mcp_signing_keys
                WHERE server_id = $1
                ORDER BY state = 'retired', retired_at DESC NULLS FIRST, created_at DESC"#,
            to_uuid(server.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|r| {
                signing_key_row(
                    r.server_id,
                    r.credential_id,
                    &r.state,
                    r.created_us,
                    r.retired_us,
                    r.publish_until_us,
                )
            })
            .collect()
    }

    async fn published_signing_keys(
        &self,
        servers: &[McpServerId],
    ) -> Result<Vec<SigningKeyRow>, ServerRepoError> {
        let ids: Vec<Uuid> = servers.iter().map(|id| to_uuid(id.ulid())).collect();
        let rows = sqlx::query!(
            r#"SELECT server_id, credential_id, state,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from retired_at) * 1000000)::bigint AS "retired_us",
                      (extract(epoch from publish_until) * 1000000)::bigint AS "publish_until_us"
                 FROM mcp_signing_keys
                WHERE server_id = ANY($1) AND (state = 'next' OR publish_until > now())
                ORDER BY state = 'retired', created_at"#,
            &ids
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|r| {
                signing_key_row(
                    r.server_id,
                    r.credential_id,
                    &r.state,
                    r.created_us,
                    r.retired_us,
                    r.publish_until_us,
                )
            })
            .collect()
    }

    async fn add_next_signing_key(
        &self,
        entry: &AuditEntry,
        server: McpServerId,
        credential: CredentialId,
        added_by: UserId,
    ) -> Result<SigningKeyRow, ServerRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let owner = sqlx::query_scalar!(
            "SELECT owner_org FROM mcp_servers WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            to_uuid(server.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(ServerRepoError::NotFound)?
        .map(|org| OrgId::new(from_uuid(org)));
        let taken = sqlx::query_scalar!(
            r#"SELECT EXISTS (SELECT 1 FROM mcp_servers WHERE credential_id = $1 AND deleted_at IS NULL)
                   OR EXISTS (SELECT 1 FROM mcp_signing_keys WHERE credential_id = $1) AS "taken!""#,
            to_uuid(credential.ulid())
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        if taken {
            return Err(ServerRepoError::SigningKeyTaken);
        }
        let created_us = sqlx::query_scalar!(
            r#"INSERT INTO mcp_signing_keys (id, server_id, credential_id, state, created_by_user_id)
               VALUES ($1, $2, $3, 'next', $4)
               RETURNING (extract(epoch from created_at) * 1000000)::bigint AS "created_us!""#,
            to_uuid(ulid::Ulid::new()),
            to_uuid(server.ulid()),
            to_uuid(credential.ulid()),
            to_uuid(added_by.ulid())
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(signing_key_violation)?;
        audit(
            &mut tx,
            entry,
            "mcp_server.signing_key_add",
            server,
            owner,
            json!({"credential_id": credential.to_string()}),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(SigningKeyRow {
            server,
            credential,
            state: SigningKeyState::Next,
            created_at: micros(created_us)?,
            retired_at: None,
            publish_until: None,
        })
    }

    async fn promote_signing_key(
        &self,
        entry: &AuditEntry,
        server: McpServerId,
        next: CredentialId,
        promoted_by: UserId,
        overlap: Duration,
    ) -> Result<McpServerRow, ServerRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let locked = sqlx::query!(
            "SELECT owner_org, credential_id FROM mcp_servers
              WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            to_uuid(server.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(ServerRepoError::NotFound)?;
        let owner = locked.owner_org.map(|org| OrgId::new(from_uuid(org)));
        let taken = sqlx::query_scalar!(
            "DELETE FROM mcp_signing_keys
              WHERE server_id = $1 AND state = 'next' AND credential_id = $2
              RETURNING id",
            to_uuid(server.ulid()),
            to_uuid(next.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        if taken.is_none() {
            return Err(ServerRepoError::NoNextKey);
        }
        let replaced = locked
            .credential_id
            .filter(|current| *current != to_uuid(next.ulid()));
        if let Some(current) = replaced {
            sqlx::query!(
                "INSERT INTO mcp_signing_keys
                    (id, server_id, credential_id, state, created_by_user_id, retired_at, publish_until)
                 VALUES ($1, $2, $3, 'retired', $4, now(), now() + $5::bigint * interval '1 microsecond')",
                to_uuid(ulid::Ulid::new()),
                to_uuid(server.ulid()),
                current,
                to_uuid(promoted_by.ulid()),
                duration_to_micros(overlap).map_err(db)?
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        }
        sqlx::query!(
            "UPDATE mcp_servers
                SET credential_id = $2, version = version + 1, config_version = config_version + 1,
                    updated_by_user_id = $3, updated_at = now()
              WHERE id = $1",
            to_uuid(server.ulid()),
            to_uuid(next.ulid()),
            to_uuid(promoted_by.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        revision::bump(&mut tx, &scope_of(owner))
            .await
            .map_err(db)?;
        audit(
            &mut tx,
            entry,
            "mcp_server.signing_key_promote",
            server,
            owner,
            json!({
                "current_credential_id": next.to_string(),
                "retired_credential_id": replaced
                    .map(|id| CredentialId::new(from_uuid(id)).to_string()),
            }),
        )
        .await?;
        let row = fetch_server(&mut tx, server)
            .await
            .map_err(db)?
            .ok_or(ServerRepoError::NotFound)?;
        tx.commit().await.map_err(db)?;
        Ok(row)
    }
}
