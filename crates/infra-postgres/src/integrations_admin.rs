//! Management side of destination storage (design §8.22.6): scope resolution from the rows,
//! tenant-visible lists, audited writes, destination status, the logging policies and the
//! plugin consents.
//!
//! Every write is one transaction that carries its audit record. A scope a writer names is
//! resolved from the organization, team and key rows, never taken from the request, and the
//! visibility filter of a list only narrows the query: the application still authorizes each
//! row it returns.

use std::str::FromStr;

use litellm_domain::ids::{IntegrationId, OrgId, TeamId};
use litellm_domain::integrations::binding::scope_owner;
use litellm_domain::integrations::consent::{ConsentTarget, DataCategory};
use litellm_domain::integrations::policy::LoggingPolicy;
use litellm_domain::integrations::{IntegrationKind, IntegrationScope};
use litellm_ports::config::ConfigScope;
use litellm_ports::idempotency::{IdempotencyKey, RETENTION};
use litellm_ports::integration::{
    Consent, ConsentTargetFacts, CreateOutcome, CursorState, ExportCursor, ExportRun,
    IntegrationAdminRepo, IntegrationRecord, IntegrationStatus, PolicyOwner, PolicyRef, RepoError,
    ScopeRef, Visibility,
};
use litellm_ports::tenancy::AuditEntry;
use serde_json::{Value, json};
use sqlx::PgConnection;
use ulid::Ulid;
use uuid::Uuid;

use crate::error::DbError;
use crate::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::integrations::{
    Boxed, IntegrationRow, PgIntegrations, breaker_state, insert_rows, record_of, replace_rows,
    repo_db, scope_from, to_i64, to_u32, to_u64, write_error,
};
use crate::revision::bump;
use crate::tenancy::{Audited, write_audit_details};

fn org_uuid(org: OrgId) -> Uuid {
    to_uuid(org.ulid())
}

fn uuids<T>(ids: &[T], ulid: impl Fn(&T) -> Ulid) -> Vec<Uuid> {
    ids.iter().map(|id| to_uuid(ulid(id))).collect()
}

fn scope_team(scope: &IntegrationScope) -> Option<TeamId> {
    match scope {
        IntegrationScope::Global | IntegrationScope::Org(_) => None,
        IntegrationScope::Team { team, .. } | IntegrationScope::Key { team, .. } => Some(*team),
    }
}

fn scope_name(scope: &IntegrationScope) -> &'static str {
    match scope {
        IntegrationScope::Global => "global",
        IntegrationScope::Org(_) => "org",
        IntegrationScope::Team { .. } => "team",
        IntegrationScope::Key { .. } => "key",
    }
}

fn integration_audit<'a>(action: &'a str, rec: &IntegrationRecord) -> Audited<'a> {
    Audited {
        action,
        target_kind: "integration",
        target_id: rec.id.to_string(),
        org: scope_owner(&rec.scope),
        team: scope_team(&rec.scope),
    }
}

fn integration_details(rec: &IntegrationRecord) -> Value {
    json!({
        "kind": rec.kind.id(),
        "scope": scope_name(&rec.scope),
        "name": rec.name,
        "version": rec.version,
    })
}

async fn audit(
    conn: &mut PgConnection,
    entry: &AuditEntry,
    what: Audited<'_>,
    details: &Value,
) -> Result<(), RepoError> {
    write_audit_details(conn, entry, what, details)
        .await
        .map_err(repo_db)
}

pub(crate) enum Slot<T> {
    Taken,
    Replayed(T),
}

/// Takes the idempotency record of `idem` for the resource inside the caller's
/// transaction. A concurrent request with the same key waits on the unique index until the
/// first one commits or rolls back.
pub(crate) async fn take_slot<T>(
    conn: &mut PgConnection,
    idem: &IdempotencyKey,
    resource: T,
) -> Result<Slot<T>, RepoError>
where
    T: std::fmt::Display + FromStr,
    T::Err: std::fmt::Display,
{
    let retention = i64::try_from(RETENTION.as_micros()).map_err(repo_db)?;
    let taken = sqlx::query_scalar!(
        r#"INSERT INTO idempotency_keys
                  (principal_id, key, request_sha256, completed, resource_id, expires_at)
           VALUES ($1, $2, encode($3, 'hex'), true, $4,
                   clock_timestamp() + $5::bigint * interval '1 microsecond')
           ON CONFLICT (principal_id, key) DO UPDATE
              SET request_sha256 = EXCLUDED.request_sha256, completed = true,
                  resource_id = EXCLUDED.resource_id, response = NULL,
                  created_at = clock_timestamp(), expires_at = EXCLUDED.expires_at
            WHERE idempotency_keys.expires_at <= clock_timestamp()
           RETURNING true AS "taken!""#,
        idem.principal_id,
        idem.key,
        &idem.request_sha256[..],
        resource.to_string(),
        retention
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(repo_db)?;
    if taken.is_some() {
        return Ok(Slot::Taken);
    }
    let live = sqlx::query!(
        r#"SELECT request_sha256 = encode($3, 'hex') AS "same!", resource_id
             FROM idempotency_keys WHERE principal_id = $1 AND key = $2"#,
        idem.principal_id,
        idem.key,
        &idem.request_sha256[..]
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(repo_db)?
    .ok_or_else(|| repo_db("idempotency record vanished while held"))?;
    if !live.same {
        return Err(RepoError::IdempotencyMismatch);
    }
    let id = live
        .resource_id
        .as_deref()
        .map(T::from_str)
        .transpose()
        .map_err(repo_db)?
        .ok_or_else(|| repo_db("idempotency record without a resource id"))?;
    Ok(Slot::Replayed(id))
}

fn cursor_state(name: &str) -> Result<CursorState, DbError> {
    match name {
        "active" => Ok(CursorState::Active),
        "stalled" => Ok(CursorState::Stalled),
        "misconfigured" => Ok(CursorState::Misconfigured),
        "deferred_unlicensed" => Ok(CursorState::DeferredUnlicensed),
        other => Err(DbError::Unreadable {
            column: "state",
            value: other.to_owned(),
        }),
    }
}

fn policy_of(value: Option<Value>) -> Result<Option<LoggingPolicy>, RepoError> {
    value
        .map(serde_json::from_value::<LoggingPolicy>)
        .transpose()
        .map_err(|_| repo_db("stored logging policy is invalid"))
}

fn policy_target(r: PolicyRef) -> (&'static str, String) {
    match r {
        PolicyRef::Org(id) => ("org", id.to_string()),
        PolicyRef::Team(id) => ("team", id.to_string()),
        PolicyRef::Key(id) => ("api_key", id.to_string()),
    }
}

impl PgIntegrations {
    async fn resolve(&self, r: ScopeRef) -> Result<Option<IntegrationScope>, RepoError> {
        match r {
            ScopeRef::Global => Ok(Some(IntegrationScope::Global)),
            ScopeRef::Org(org) => {
                let found = sqlx::query_scalar!(
                    "SELECT id FROM organizations WHERE id = $1 AND deleted_at IS NULL",
                    org_uuid(org)
                )
                .fetch_optional(&self.admin)
                .await
                .map_err(repo_db)?;
                Ok(found.map(|_| IntegrationScope::Org(org)))
            }
            ScopeRef::Team(team) => {
                let found = sqlx::query_scalar!(
                    "SELECT org_id FROM teams WHERE id = $1 AND deleted_at IS NULL",
                    to_uuid(team.ulid())
                )
                .fetch_optional(&self.admin)
                .await
                .map_err(repo_db)?;
                Ok(found.map(|org| IntegrationScope::Team {
                    org: OrgId::new(from_uuid(org)),
                    team,
                }))
            }
            ScopeRef::Key(key) => {
                let found = sqlx::query!(
                    "SELECT org_id, team_id FROM api_keys WHERE id = $1 AND deleted_at IS NULL",
                    to_uuid(key.ulid())
                )
                .fetch_optional(&self.admin)
                .await
                .map_err(repo_db)?;
                Ok(found.map(|row| IntegrationScope::Key {
                    org: OrgId::new(from_uuid(row.org_id)),
                    team: TeamId::new(from_uuid(row.team_id)),
                    key,
                }))
            }
        }
    }

    async fn list_page(
        &self,
        visible: &Visibility,
        after: Option<IntegrationId>,
        limit: u32,
    ) -> Result<Vec<IntegrationRecord>, RepoError> {
        let orgs = uuids(&visible.orgs, |o| o.ulid());
        let teams = uuids(&visible.teams, |t| t.ulid());
        let rows = sqlx::query_as!(
            IntegrationRow,
            "SELECT id, scope, org_id, team_id, key_id, kind, name, config, credential_id,
                    event_kinds, status, suppress_inherited, content, version, created_by
               FROM integrations
              WHERE ($1::uuid IS NULL OR id > $1)
                AND ($2::boolean OR org_id = ANY($3) OR team_id = ANY($4))
                AND kind <> $6
              ORDER BY id LIMIT $5",
            after.map(|id| to_uuid(id.ulid())),
            visible.platform,
            &orgs,
            &teams,
            i64::from(limit),
            IntegrationKind::Internal.id()
        )
        .fetch_all(&self.admin)
        .await
        .map_err(repo_db)?;
        rows.into_iter().map(record_of).collect()
    }

    async fn create_in_tx(
        &self,
        entry: &AuditEntry,
        rec: &IntegrationRecord,
        idem: Option<&IdempotencyKey>,
    ) -> Result<CreateOutcome, RepoError> {
        let mut tx = self.admin.begin().await.map_err(repo_db)?;
        if let Some(idem) = idem
            && let Slot::Replayed(id) = take_slot(&mut tx, idem, rec.id).await?
        {
            return Ok(CreateOutcome::Replayed(id));
        }
        insert_rows(&mut tx, rec).await?;
        audit(
            &mut tx,
            entry,
            integration_audit("integration.create", rec),
            &integration_details(rec),
        )
        .await?;
        tx.commit().await.map_err(repo_db)?;
        Ok(CreateOutcome::Created)
    }

    async fn update_in_tx(
        &self,
        entry: &AuditEntry,
        rec: &IntegrationRecord,
    ) -> Result<(), RepoError> {
        let mut tx = self.admin.begin().await.map_err(repo_db)?;
        replace_rows(&mut tx, rec).await?;
        audit(
            &mut tx,
            entry,
            integration_audit("integration.update", rec),
            &integration_details(rec),
        )
        .await?;
        tx.commit().await.map_err(repo_db)
    }

    async fn delete_in_tx(
        &self,
        entry: &AuditEntry,
        rec: &IntegrationRecord,
    ) -> Result<(), RepoError> {
        let mut tx = self.admin.begin().await.map_err(repo_db)?;
        let done = sqlx::query!(
            "DELETE FROM integrations WHERE id = $1",
            to_uuid(rec.id.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(repo_db)?;
        if done.rows_affected() == 0 {
            return Err(RepoError::NotFound);
        }
        audit(
            &mut tx,
            entry,
            integration_audit("integration.delete", rec),
            &integration_details(rec),
        )
        .await?;
        tx.commit().await.map_err(repo_db)
    }

    async fn enabled_in_tx(
        &self,
        entry: &AuditEntry,
        rec: &IntegrationRecord,
        enabled: bool,
    ) -> Result<(), RepoError> {
        let mut tx = self.admin.begin().await.map_err(repo_db)?;
        let id = to_uuid(rec.id.ulid());
        let version = to_i64(rec.version, "version").map_err(repo_db)?;
        let done = sqlx::query!(
            "UPDATE integrations SET status = $3, version = version + 1, updated_at = now()
              WHERE id = $1 AND version = $2",
            id,
            version,
            if enabled { "active" } else { "paused" }
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        if done.rows_affected() == 0 {
            let exists = sqlx::query_scalar!(
                r#"SELECT EXISTS (SELECT 1 FROM integrations WHERE id = $1) AS "exists!""#,
                id
            )
            .fetch_one(&mut *tx)
            .await
            .map_err(repo_db)?;
            return Err(if exists {
                RepoError::Conflict
            } else {
                RepoError::NotFound
            });
        }
        let action = if enabled {
            "integration.resume"
        } else {
            "integration.pause"
        };
        audit(
            &mut tx,
            entry,
            integration_audit(action, rec),
            &integration_details(rec),
        )
        .await?;
        tx.commit().await.map_err(repo_db)
    }

    async fn audit_only(
        &self,
        entry: &AuditEntry,
        action: &'static str,
        rec: &IntegrationRecord,
    ) -> Result<(), RepoError> {
        let mut tx = self.admin.begin().await.map_err(repo_db)?;
        audit(
            &mut tx,
            entry,
            integration_audit(action, rec),
            &integration_details(rec),
        )
        .await?;
        tx.commit().await.map_err(repo_db)
    }

    async fn read_status(&self, id: IntegrationId) -> Result<Option<IntegrationStatus>, RepoError> {
        let row = sqlx::query!(
            r#"SELECT i.status, c.state, c.cursor_seq, c.consecutive_failures, c.breaker_state,
                      (extract(epoch FROM c.next_attempt_at) * 1000000)::bigint AS "next_micros!",
                      c.last_error,
                      (SELECT count(*) FROM integration_dlq d
                        WHERE d.integration_id = i.id) AS "dlq!",
                      (SELECT count(*) FROM integration_gaps g
                        WHERE g.integration_id = i.id) AS "gaps!",
                      COALESCE((SELECT high FROM event_log_watermark WHERE singleton), 0)
                          AS "watermark!"
                 FROM integrations i
                 JOIN integration_cursors c ON c.integration_id = i.id
                WHERE i.id = $1"#,
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.admin)
        .await
        .map_err(repo_db)?;
        row.map(|r| {
            Ok(IntegrationStatus {
                enabled: r.status == "active",
                state: cursor_state(&r.state).map_err(repo_db)?,
                cursor_seq: to_u64(r.cursor_seq, "cursor_seq").map_err(repo_db)?,
                watermark: to_u64(r.watermark, "watermark").map_err(repo_db)?,
                consecutive_failures: to_u32(r.consecutive_failures, "consecutive_failures")
                    .map_err(repo_db)?,
                breaker: breaker_state(&r.breaker_state).map_err(repo_db)?,
                next_attempt_at: ts_from_micros(r.next_micros).map_err(repo_db)?,
                last_error: r.last_error,
                dlq_depth: to_u64(r.dlq, "dlq_depth").map_err(repo_db)?,
                gaps: to_u64(r.gaps, "gaps").map_err(repo_db)?,
            })
        })
        .transpose()
    }

    async fn runs(
        &self,
        visible: &Visibility,
        after: Option<ExportCursor>,
        limit: u32,
    ) -> Result<Vec<(ExportRun, IntegrationScope)>, RepoError> {
        let orgs = uuids(&visible.orgs, |o| o.ulid());
        let teams = uuids(&visible.teams, |t| t.ulid());
        let rows = sqlx::query!(
            r#"SELECT r.integration_id, r.status, r.row_count,
                      (extract(epoch FROM r.window_start) * 1000000)::bigint AS "start_micros!",
                      (extract(epoch FROM r.window_end) * 1000000)::bigint AS "end_micros!",
                      (extract(epoch FROM r.started_at) * 1000000)::bigint AS "began_micros!",
                      (extract(epoch FROM r.finished_at) * 1000000)::bigint AS finished_micros,
                      i.scope, i.org_id, i.team_id, i.key_id
                 FROM export_runs r
                 JOIN integrations i ON i.id = r.integration_id
                WHERE ($1::boolean OR i.org_id = ANY($2) OR i.team_id = ANY($3))
                  AND ($4::bigint IS NULL
                       OR (r.window_start, r.integration_id)
                          < (timestamptz 'epoch' + $4::bigint * interval '1 microsecond', $5::uuid))
                ORDER BY r.window_start DESC, r.integration_id DESC
                LIMIT $6"#,
            visible.platform,
            &orgs,
            &teams,
            after.map(|c| ts_to_micros(c.window_start)),
            after.map_or(Uuid::nil(), |c| to_uuid(c.integration_id.ulid())),
            i64::from(limit)
        )
        .fetch_all(&self.admin)
        .await
        .map_err(repo_db)?;
        rows.into_iter()
            .map(|r| {
                let run = ExportRun {
                    integration_id: IntegrationId::new(from_uuid(r.integration_id)),
                    window_start: ts_from_micros(r.start_micros).map_err(repo_db)?,
                    window_end: ts_from_micros(r.end_micros).map_err(repo_db)?,
                    status: r.status,
                    rows: to_u64(r.row_count, "row_count").map_err(repo_db)?,
                    started_at: ts_from_micros(r.began_micros).map_err(repo_db)?,
                    finished_at: r
                        .finished_micros
                        .map(ts_from_micros)
                        .transpose()
                        .map_err(repo_db)?,
                };
                let scope = scope_from(&r.scope, r.org_id, r.team_id, r.key_id)?;
                Ok((run, scope))
            })
            .collect()
    }

    async fn owner_of(&self, r: PolicyRef) -> Result<Option<PolicyOwner>, RepoError> {
        match r {
            PolicyRef::Org(org) => {
                Ok(self
                    .resolve(ScopeRef::Org(org))
                    .await?
                    .map(|_| PolicyOwner {
                        org,
                        team: None,
                        key: None,
                    }))
            }
            PolicyRef::Team(team) => {
                Ok(self
                    .resolve(ScopeRef::Team(team))
                    .await?
                    .and_then(|scope| match scope {
                        IntegrationScope::Team { org, team } => Some(PolicyOwner {
                            org,
                            team: Some(team),
                            key: None,
                        }),
                        IntegrationScope::Global
                        | IntegrationScope::Org(_)
                        | IntegrationScope::Key { .. } => None,
                    }))
            }
            PolicyRef::Key(key) => {
                Ok(self
                    .resolve(ScopeRef::Key(key))
                    .await?
                    .and_then(|scope| match scope {
                        IntegrationScope::Key { org, team, key } => Some(PolicyOwner {
                            org,
                            team: Some(team),
                            key: Some(key),
                        }),
                        IntegrationScope::Global
                        | IntegrationScope::Org(_)
                        | IntegrationScope::Team { .. } => None,
                    }))
            }
        }
    }

    async fn read_policy(&self, r: PolicyRef) -> Result<Option<Option<LoggingPolicy>>, RepoError> {
        let stored: Option<Option<Value>> = match r {
            PolicyRef::Org(org) => sqlx::query_scalar!(
                "SELECT logging_policy FROM organizations WHERE id = $1 AND deleted_at IS NULL",
                org_uuid(org)
            )
            .fetch_optional(&self.admin)
            .await
            .map_err(repo_db)?,
            PolicyRef::Team(team) => sqlx::query_scalar!(
                "SELECT logging_policy FROM teams WHERE id = $1 AND deleted_at IS NULL",
                to_uuid(team.ulid())
            )
            .fetch_optional(&self.admin)
            .await
            .map_err(repo_db)?,
            PolicyRef::Key(key) => sqlx::query_scalar!(
                "SELECT r.logging_policy FROM api_keys k
                   JOIN api_keys r ON r.id = k.lineage_root_id
                  WHERE k.id = $1 AND k.deleted_at IS NULL",
                to_uuid(key.ulid())
            )
            .fetch_optional(&self.admin)
            .await
            .map_err(repo_db)?,
        };
        stored.map(policy_of).transpose()
    }

    async fn write_policy(
        &self,
        entry: &AuditEntry,
        r: PolicyRef,
        owner: PolicyOwner,
        policy: Option<&LoggingPolicy>,
    ) -> Result<(), RepoError> {
        let stored = policy
            .map(serde_json::to_value)
            .transpose()
            .map_err(repo_db)?;
        let mut tx = self.admin.begin().await.map_err(repo_db)?;
        let done = match r {
            PolicyRef::Org(org) => sqlx::query!(
                "UPDATE organizations SET logging_policy = $2, updated_at = now()
                  WHERE id = $1 AND deleted_at IS NULL",
                org_uuid(org),
                stored
            )
            .execute(&mut *tx)
            .await
            .map_err(repo_db)?,
            PolicyRef::Team(team) => sqlx::query!(
                "UPDATE teams SET logging_policy = $2, updated_at = now()
                  WHERE id = $1 AND deleted_at IS NULL",
                to_uuid(team.ulid()),
                stored
            )
            .execute(&mut *tx)
            .await
            .map_err(repo_db)?,
            PolicyRef::Key(key) => sqlx::query!(
                "UPDATE api_keys SET logging_policy = $2, updated_at = now()
                  WHERE id = (SELECT lineage_root_id FROM api_keys
                               WHERE id = $1 AND deleted_at IS NULL)",
                to_uuid(key.ulid()),
                stored
            )
            .execute(&mut *tx)
            .await
            .map_err(repo_db)?,
        };
        if done.rows_affected() == 0 {
            return Err(RepoError::NotFound);
        }
        bump(&mut tx, &ConfigScope::Org(owner.org))
            .await
            .map_err(repo_db)?;
        let (target_kind, target_id) = policy_target(r);
        audit(
            &mut tx,
            entry,
            Audited {
                action: "logging_policy.update",
                target_kind,
                target_id,
                org: Some(owner.org),
                team: owner.team,
            },
            &json!({ "cleared": policy.is_none() }),
        )
        .await?;
        tx.commit().await.map_err(repo_db)
    }

    async fn list_consents(&self, visible: &Visibility) -> Result<Vec<Consent>, RepoError> {
        let orgs = uuids(&visible.orgs, |o| o.ulid());
        let rows = sqlx::query!(
            r#"SELECT org_id, target_kind, target_id, data_categories, consented_by,
                      (extract(epoch FROM consented_at) * 1000000)::bigint AS "at_micros!"
                 FROM plugin_consents
                WHERE $1::boolean OR org_id = ANY($2)
                ORDER BY org_id, target_kind, target_id"#,
            visible.platform,
            &orgs
        )
        .fetch_all(&self.admin)
        .await
        .map_err(repo_db)?;
        rows.into_iter()
            .map(|r| {
                Ok(Consent {
                    org: OrgId::new(from_uuid(r.org_id)),
                    target_kind: ConsentTarget::from_str(&r.target_kind).map_err(repo_db)?,
                    target_id: from_uuid(r.target_id),
                    data_categories: r
                        .data_categories
                        .iter()
                        .map(|c| DataCategory::from_str(c).map_err(repo_db))
                        .collect::<Result<_, _>>()?,
                    consented_at: ts_from_micros(r.at_micros).map_err(repo_db)?,
                    consented_by: r.consented_by,
                })
            })
            .collect()
    }

    async fn target_facts(
        &self,
        kind: ConsentTarget,
        id: Ulid,
    ) -> Result<Option<ConsentTargetFacts>, RepoError> {
        let uuid = to_uuid(id);
        let platform_level: Option<bool> = match kind {
            ConsentTarget::Integration => sqlx::query_scalar!(
                r#"SELECT scope = 'global' AS "platform_level!" FROM integrations WHERE id = $1"#,
                uuid
            )
            .fetch_optional(&self.admin)
            .await
            .map_err(repo_db)?,
            ConsentTarget::Plugin => sqlx::query_scalar!(
                r#"SELECT owner_org IS NULL AS "platform_level!" FROM plugins WHERE id = $1"#,
                uuid
            )
            .fetch_optional(&self.admin)
            .await
            .map_err(repo_db)?,
            ConsentTarget::Guardrail => sqlx::query_scalar!(
                r#"SELECT owner_org IS NULL AS "platform_level!"
                     FROM guardrail_configs WHERE id = $1"#,
                uuid
            )
            .fetch_optional(&self.admin)
            .await
            .map_err(repo_db)?,
        };
        Ok(platform_level.map(|platform_level| ConsentTargetFacts { platform_level }))
    }

    async fn upsert_consent(&self, entry: &AuditEntry, consent: &Consent) -> Result<(), RepoError> {
        let categories: Vec<String> = consent
            .data_categories
            .iter()
            .map(|c| c.as_str().to_owned())
            .collect();
        let mut tx = self.admin.begin().await.map_err(repo_db)?;
        sqlx::query!(
            "INSERT INTO plugin_consents (org_id, target_kind, target_id, data_categories,
                                          consented_by)
             VALUES ($1, $2, $3, $4, $5)
             ON CONFLICT (org_id, target_kind, target_id) DO UPDATE
                SET data_categories = EXCLUDED.data_categories, consented_at = now(),
                    consented_by = EXCLUDED.consented_by",
            org_uuid(consent.org),
            consent.target_kind.as_str(),
            to_uuid(consent.target_id),
            &categories,
            consent.consented_by
        )
        .execute(&mut *tx)
        .await
        .map_err(repo_db)?;
        audit(
            &mut tx,
            entry,
            Audited {
                action: "plugin_consent.put",
                target_kind: "plugin_consent",
                target_id: consent.target_id.to_string(),
                org: Some(consent.org),
                team: None,
            },
            &json!({ "target_kind": consent.target_kind.as_str(), "data_categories": categories }),
        )
        .await?;
        tx.commit().await.map_err(repo_db)
    }

    async fn remove_consent(
        &self,
        entry: &AuditEntry,
        org: OrgId,
        kind: ConsentTarget,
        id: Ulid,
    ) -> Result<(), RepoError> {
        let mut tx = self.admin.begin().await.map_err(repo_db)?;
        let done = sqlx::query!(
            "DELETE FROM plugin_consents
              WHERE org_id = $1 AND target_kind = $2 AND target_id = $3",
            org_uuid(org),
            kind.as_str(),
            to_uuid(id)
        )
        .execute(&mut *tx)
        .await
        .map_err(repo_db)?;
        if done.rows_affected() == 0 {
            return Err(RepoError::NotFound);
        }
        audit(
            &mut tx,
            entry,
            Audited {
                action: "plugin_consent.delete",
                target_kind: "plugin_consent",
                target_id: id.to_string(),
                org: Some(org),
                team: None,
            },
            &json!({ "target_kind": kind.as_str() }),
        )
        .await?;
        tx.commit().await.map_err(repo_db)
    }
}

impl IntegrationAdminRepo for PgIntegrations {
    fn resolve_scope(&self, r: ScopeRef) -> Boxed<'_, Result<Option<IntegrationScope>, RepoError>> {
        Box::pin(self.resolve(r))
    }

    fn page<'a>(
        &'a self,
        visible: &'a Visibility,
        after: Option<IntegrationId>,
        limit: u32,
    ) -> Boxed<'a, Result<Vec<IntegrationRecord>, RepoError>> {
        Box::pin(self.list_page(visible, after, limit))
    }

    fn create_audited<'a>(
        &'a self,
        entry: &'a AuditEntry,
        rec: &'a IntegrationRecord,
        idem: Option<&'a IdempotencyKey>,
    ) -> Boxed<'a, Result<CreateOutcome, RepoError>> {
        Box::pin(self.create_in_tx(entry, rec, idem))
    }

    fn update_audited<'a>(
        &'a self,
        entry: &'a AuditEntry,
        rec: &'a IntegrationRecord,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(self.update_in_tx(entry, rec))
    }

    fn delete_audited<'a>(
        &'a self,
        entry: &'a AuditEntry,
        rec: &'a IntegrationRecord,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(self.delete_in_tx(entry, rec))
    }

    fn set_enabled_audited<'a>(
        &'a self,
        entry: &'a AuditEntry,
        rec: &'a IntegrationRecord,
        enabled: bool,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(self.enabled_in_tx(entry, rec, enabled))
    }

    fn record_audit<'a>(
        &'a self,
        entry: &'a AuditEntry,
        action: &'static str,
        rec: &'a IntegrationRecord,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(self.audit_only(entry, action, rec))
    }

    fn status(&self, id: IntegrationId) -> Boxed<'_, Result<Option<IntegrationStatus>, RepoError>> {
        Box::pin(self.read_status(id))
    }

    fn export_runs<'a>(
        &'a self,
        visible: &'a Visibility,
        after: Option<ExportCursor>,
        limit: u32,
    ) -> Boxed<'a, Result<Vec<(ExportRun, IntegrationScope)>, RepoError>> {
        Box::pin(self.runs(visible, after, limit))
    }

    fn policy_owner(&self, r: PolicyRef) -> Boxed<'_, Result<Option<PolicyOwner>, RepoError>> {
        Box::pin(self.owner_of(r))
    }

    fn policy(&self, r: PolicyRef) -> Boxed<'_, Result<Option<Option<LoggingPolicy>>, RepoError>> {
        Box::pin(self.read_policy(r))
    }

    fn put_policy_audited<'a>(
        &'a self,
        entry: &'a AuditEntry,
        r: PolicyRef,
        owner: PolicyOwner,
        policy: Option<&'a LoggingPolicy>,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(self.write_policy(entry, r, owner, policy))
    }

    fn consents<'a>(
        &'a self,
        visible: &'a Visibility,
    ) -> Boxed<'a, Result<Vec<Consent>, RepoError>> {
        Box::pin(self.list_consents(visible))
    }

    fn consent_target(
        &self,
        kind: ConsentTarget,
        id: Ulid,
    ) -> Boxed<'_, Result<Option<ConsentTargetFacts>, RepoError>> {
        Box::pin(self.target_facts(kind, id))
    }

    fn put_consent_audited<'a>(
        &'a self,
        entry: &'a AuditEntry,
        consent: &'a Consent,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(self.upsert_consent(entry, consent))
    }

    fn delete_consent_audited<'a>(
        &'a self,
        entry: &'a AuditEntry,
        org: OrgId,
        kind: ConsentTarget,
        id: Ulid,
    ) -> Boxed<'a, Result<(), RepoError>> {
        Box::pin(self.remove_consent(entry, org, kind, id))
    }
}
