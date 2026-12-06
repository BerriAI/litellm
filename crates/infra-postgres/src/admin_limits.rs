//! Limit policy templates (design §8.11.2 `limit-policy-templates`; plan P10 Task 9b, D19). A team,
//! an end user or a key lineage refers to a template instead of holding its own policy; the
//! loaders resolve the reference (`COALESCE(own policy, template policy)`), so one edit reaches
//! every referrer. A change of a template raises the version of each referrer (admission adopts a
//! higher policy version) and bumps the revision of each organization they belong to.

use std::collections::BTreeSet;

use litellm_domain::admin::VisibleScope;
use litellm_domain::ids::{ApiKeyId, EndUserId, LimitTemplateId, OrgId, TeamId};
use litellm_domain::limits::LimitPolicy;
use litellm_ports::tenancy::{
    AuditEntry, ConflictKind, LimitTarget, LimitTemplateRepo, TemplateReferrers, TemplateRow,
    TenancyError,
};
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::admin_tenancy::{
    check_violation, expected, nonneg, scope_arrays, stale_or_missing, version_of,
};
use crate::end_users::notify_end_user;
use crate::ids::{from_uuid, to_uuid};
use crate::pools::PgPools;
use crate::tenancy::{
    Audited, blocked_by, bump_org, commit, org_id, persistence, record, write_error,
};

/// Templates through the admin pool.
#[derive(Debug, Clone)]
pub struct PgLimitTemplateRepo {
    pool: PgPool,
}

impl PgLimitTemplateRepo {
    pub fn new(pools: &PgPools) -> PgLimitTemplateRepo {
        PgLimitTemplateRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn template_row(
    id: Uuid,
    owner: Option<Uuid>,
    name: String,
    policy: serde_json::Value,
    version: i64,
) -> Result<TemplateRow, TenancyError> {
    Ok(TemplateRow {
        id: LimitTemplateId::new(from_uuid(id)),
        owner_org: owner.map(org_id),
        name,
        policy: serde_json::from_value::<LimitPolicy>(policy).map_err(persistence)?,
        version: nonneg(version)?,
    })
}

/// The live referrers of a template and the organizations they belong to.
struct Referrers {
    count: u64,
    orgs: BTreeSet<OrgId>,
    end_users: Vec<(OrgId, EndUserId)>,
}

/// Raises the version of every live referrer of `template` (`bump`) or only reads them.
async fn referrers(
    conn: &mut PgConnection,
    template: Uuid,
    bump: bool,
) -> Result<Referrers, TenancyError> {
    let mut found = Referrers {
        count: 0,
        orgs: BTreeSet::new(),
        end_users: Vec::new(),
    };
    let teams = if bump {
        sqlx::query_scalar!(
            "UPDATE teams SET version = version + 1, updated_at = now()
              WHERE limit_template_id = $1 AND deleted_at IS NULL RETURNING org_id",
            template
        )
        .fetch_all(&mut *conn)
        .await
    } else {
        sqlx::query_scalar!(
            "SELECT org_id FROM teams WHERE limit_template_id = $1 AND deleted_at IS NULL",
            template
        )
        .fetch_all(&mut *conn)
        .await
    }
    .map_err(persistence)?;
    let keys = if bump {
        sqlx::query_scalar!(
            "UPDATE api_keys SET limit_version = limit_version + 1, updated_at = now()
              WHERE limit_template_id = $1 AND deleted_at IS NULL RETURNING org_id",
            template
        )
        .fetch_all(&mut *conn)
        .await
    } else {
        sqlx::query_scalar!(
            "SELECT org_id FROM api_keys WHERE limit_template_id = $1 AND deleted_at IS NULL",
            template
        )
        .fetch_all(&mut *conn)
        .await
    }
    .map_err(persistence)?;
    let end_users = if bump {
        sqlx::query!(
            "UPDATE end_users SET version = version + 1
              WHERE limit_template_id = $1 RETURNING id, org_id",
            template
        )
        .fetch_all(&mut *conn)
        .await
        .map(|rows| {
            rows.into_iter()
                .map(|r| (r.id, r.org_id))
                .collect::<Vec<_>>()
        })
    } else {
        sqlx::query!(
            "SELECT id, org_id FROM end_users WHERE limit_template_id = $1",
            template
        )
        .fetch_all(&mut *conn)
        .await
        .map(|rows| {
            rows.into_iter()
                .map(|r| (r.id, r.org_id))
                .collect::<Vec<_>>()
        })
    }
    .map_err(persistence)?;
    found.count = u64::try_from(teams.len() + keys.len() + end_users.len()).map_err(persistence)?;
    found.orgs.extend(teams.into_iter().map(org_id));
    found.orgs.extend(keys.into_iter().map(org_id));
    for (id, org) in end_users {
        found.orgs.insert(org_id(org));
        found
            .end_users
            .push((org_id(org), EndUserId::new(from_uuid(id))));
    }
    Ok(found)
}

impl LimitTemplateRepo for PgLimitTemplateRepo {
    async fn create_template(
        &self,
        audit: &AuditEntry,
        id: LimitTemplateId,
        owner_org: Option<OrgId>,
        name: &str,
        policy: &LimitPolicy,
    ) -> Result<(), TenancyError> {
        let body = serde_json::to_value(policy).map_err(persistence)?;
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        sqlx::query!(
            "INSERT INTO limit_policy_templates (id, owner_org, name, policy) VALUES ($1, $2, $3, $4)",
            to_uuid(id.ulid()),
            owner_org.map(|o| to_uuid(o.ulid())),
            name,
            body
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        record(
            &mut tx,
            audit,
            Audited {
                action: "limit_template.create",
                target_kind: "limit_template",
                target_id: id.to_string(),
                org: owner_org,
                team: None,
            },
        )
        .await?;
        commit(tx).await
    }

    async fn get_template(&self, id: LimitTemplateId) -> Result<TemplateRow, TenancyError> {
        let r = sqlx::query!(
            "SELECT owner_org, name, policy, version FROM limit_policy_templates
              WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        template_row(to_uuid(id.ulid()), r.owner_org, r.name, r.policy, r.version)
    }

    async fn list_templates(
        &self,
        scope: &VisibleScope,
        after: Option<LimitTemplateId>,
        limit: u32,
    ) -> Result<Vec<TemplateRow>, TenancyError> {
        // A template belongs to the gateway or to an organization (design scope `P；O`): a team or
        // project reader reaches the global templates only, exactly as `get_template` reads them,
        // never the private templates of its team's organization.
        let Some((platform, orgs, _teams, _projects)) = scope_arrays(scope) else {
            return Ok(Vec::new());
        };
        let rows = sqlx::query!(
            "SELECT id, owner_org, name, policy, version FROM limit_policy_templates
              WHERE ($1 OR owner_org IS NULL OR owner_org = ANY($2))
                AND deleted_at IS NULL AND ($3::uuid IS NULL OR id > $3)
              ORDER BY id LIMIT $4",
            platform,
            &orgs,
            after.map(|t| to_uuid(t.ulid())),
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        rows.into_iter()
            .map(|r| template_row(r.id, r.owner_org, r.name, r.policy, r.version))
            .collect()
    }

    async fn update_template(
        &self,
        audit: &AuditEntry,
        id: LimitTemplateId,
        expected_version: u64,
        name: Option<&str>,
        policy: Option<&LimitPolicy>,
    ) -> Result<u64, TenancyError> {
        let version = expected(expected_version)?;
        let raw = to_uuid(id.ulid());
        let body = policy
            .map(serde_json::to_value)
            .transpose()
            .map_err(persistence)?;
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let updated = sqlx::query!(
            r#"UPDATE limit_policy_templates
                  SET name = COALESCE($3, name), policy = COALESCE($4::jsonb, policy),
                      version = version + 1, updated_at = now()
                WHERE id = $1 AND version = $2 AND deleted_at IS NULL
            RETURNING owner_org, version"#,
            raw,
            version,
            name,
            body
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(check_violation)?;
        let Some(row) = updated else {
            let exists = sqlx::query_scalar!(
                r#"SELECT true AS "x!" FROM limit_policy_templates WHERE id = $1 AND deleted_at IS NULL"#,
                raw
            )
            .fetch_optional(&mut *tx)
            .await
            .map_err(persistence)?
            .is_some();
            return Err(stale_or_missing(exists, expected_version));
        };
        let referring = referrers(&mut tx, raw, true).await?;
        for (org, end_user) in &referring.end_users {
            notify_end_user(&mut tx, *org, *end_user)
                .await
                .map_err(persistence)?;
        }
        for org in &referring.orgs {
            bump_org(&mut tx, *org).await?;
        }
        record(
            &mut tx,
            audit,
            Audited {
                action: "limit_template.update",
                target_kind: "limit_template",
                target_id: id.to_string(),
                org: row.owner_org.map(org_id),
                team: None,
            },
        )
        .await?;
        commit(tx).await?;
        version_of(row.version)
    }

    async fn template_referrers(
        &self,
        scope: &VisibleScope,
        id: LimitTemplateId,
        per_kind: u32,
    ) -> Result<TemplateReferrers, TenancyError> {
        let Some((platform, orgs, teams, _projects)) = scope_arrays(scope) else {
            return Ok(TemplateReferrers::default());
        };
        let raw = to_uuid(id.ulid());
        let fetch = i64::from(per_kind) + 1;
        let mut found = TemplateReferrers::default();
        let team_rows = sqlx::query!(
            "SELECT id, org_id, name FROM teams
              WHERE limit_template_id = $1 AND deleted_at IS NULL
                AND ($2 OR org_id = ANY($3) OR id = ANY($4))
              ORDER BY id LIMIT $5",
            raw,
            platform,
            &orgs,
            &teams,
            fetch
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        let key_rows = sqlx::query!(
            "SELECT id, org_id, name FROM api_keys
              WHERE limit_template_id = $1 AND deleted_at IS NULL
                AND ($2 OR org_id = ANY($3) OR team_id = ANY($4))
              ORDER BY id LIMIT $5",
            raw,
            platform,
            &orgs,
            &teams,
            fetch
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        // An end user belongs to an organization, never to a team: a team-scoped reader sees none.
        let end_user_rows = sqlx::query!(
            "SELECT id, org_id, external_id FROM end_users
              WHERE limit_template_id = $1 AND ($2 OR org_id = ANY($3))
              ORDER BY id LIMIT $4",
            raw,
            platform,
            &orgs,
            fetch
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        let cap = usize::try_from(per_kind).unwrap_or(usize::MAX);
        found.truncated =
            team_rows.len() > cap || key_rows.len() > cap || end_user_rows.len() > cap;
        found.teams = team_rows
            .into_iter()
            .take(cap)
            .map(|r| (TeamId::new(from_uuid(r.id)), org_id(r.org_id), r.name))
            .collect();
        found.keys = key_rows
            .into_iter()
            .take(cap)
            .map(|r| (ApiKeyId::new(from_uuid(r.id)), org_id(r.org_id), r.name))
            .collect();
        found.end_users = end_user_rows
            .into_iter()
            .take(cap)
            .map(|r| {
                (
                    EndUserId::new(from_uuid(r.id)),
                    org_id(r.org_id),
                    r.external_id,
                )
            })
            .collect();
        Ok(found)
    }

    async fn delete_template(
        &self,
        audit: &AuditEntry,
        id: LimitTemplateId,
    ) -> Result<(), TenancyError> {
        let raw = to_uuid(id.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let owner = sqlx::query_scalar!(
            "SELECT owner_org FROM limit_policy_templates
              WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            raw
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        let referring = referrers(&mut tx, raw, false).await?;
        blocked_by(ConflictKind::TemplateReferenced, referring.count)?;
        sqlx::query!(
            "UPDATE limit_policy_templates SET deleted_at = now(), updated_at = now(),
                    version = version + 1
              WHERE id = $1",
            raw
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?;
        record(
            &mut tx,
            audit,
            Audited {
                action: "limit_template.delete",
                target_kind: "limit_template",
                target_id: id.to_string(),
                org: owner.map(org_id),
                team: None,
            },
        )
        .await?;
        commit(tx).await
    }

    async fn assign_template(
        &self,
        audit: &AuditEntry,
        target: LimitTarget,
        template: Option<LimitTemplateId>,
        expected_version: u64,
    ) -> Result<u64, TenancyError> {
        let version = expected(expected_version)?;
        let tpl = template.map(|t| to_uuid(t.ulid()));
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let owner = match tpl {
            Some(raw) => Some(
                sqlx::query_scalar!(
                    "SELECT owner_org FROM limit_policy_templates
                      WHERE id = $1 AND deleted_at IS NULL FOR KEY SHARE",
                    raw
                )
                .fetch_optional(&mut *tx)
                .await
                .map_err(persistence)?
                .ok_or(TenancyError::NotFound)?,
            ),
            None => None,
        };
        let (org, new_version, kind, entity, end_user) = match target {
            LimitTarget::Team(id) => {
                let r = sqlx::query!(
                    r#"UPDATE teams SET limit_template_id = $3, limit_policy = NULL,
                              version = version + 1, updated_at = now()
                        WHERE id = $1 AND version = $2 AND deleted_at IS NULL
                    RETURNING org_id, version"#,
                    to_uuid(id.ulid()),
                    version,
                    tpl
                )
                .fetch_optional(&mut *tx)
                .await
                .map_err(check_violation)?;
                let exists = r.is_some()
                    || sqlx::query_scalar!(
                        r#"SELECT true AS "x!" FROM teams WHERE id = $1 AND deleted_at IS NULL"#,
                        to_uuid(id.ulid())
                    )
                    .fetch_optional(&mut *tx)
                    .await
                    .map_err(persistence)?
                    .is_some();
                let Some(r) = r else {
                    return Err(stale_or_missing(exists, expected_version));
                };
                (r.org_id, r.version, "team", id.to_string(), None)
            }
            LimitTarget::EndUser(id) => {
                let r = sqlx::query!(
                    r#"UPDATE end_users SET limit_template_id = $3, limit_policy = NULL,
                              version = version + 1
                        WHERE id = $1 AND version = $2
                    RETURNING org_id, version"#,
                    to_uuid(id.ulid()),
                    version,
                    tpl
                )
                .fetch_optional(&mut *tx)
                .await
                .map_err(check_violation)?;
                let exists = r.is_some()
                    || sqlx::query_scalar!(
                        r#"SELECT true AS "x!" FROM end_users WHERE id = $1"#,
                        to_uuid(id.ulid())
                    )
                    .fetch_optional(&mut *tx)
                    .await
                    .map_err(persistence)?
                    .is_some();
                let Some(r) = r else {
                    return Err(stale_or_missing(exists, expected_version));
                };
                (r.org_id, r.version, "end_user", id.to_string(), Some(id))
            }
            LimitTarget::Key(id) => {
                // A key's limit is its lineage's: the root row is locked and versioned.
                let r = sqlx::query!(
                    r#"UPDATE api_keys e SET limit_template_id = $3, limit_policy = NULL,
                              limit_version = e.limit_version + 1, updated_at = now()
                         FROM (SELECT r.id FROM api_keys k JOIN api_keys r ON r.id = k.lineage_root_id
                                WHERE k.id = $1 AND k.deleted_at IS NULL FOR UPDATE OF r) cur
                        WHERE e.id = cur.id AND e.limit_version = $2
                    RETURNING e.org_id, e.limit_version AS "version!""#,
                    to_uuid(id.ulid()),
                    version,
                    tpl
                )
                .fetch_optional(&mut *tx)
                .await
                .map_err(check_violation)?;
                let exists = r.is_some()
                    || sqlx::query_scalar!(
                        r#"SELECT true AS "x!" FROM api_keys WHERE id = $1 AND deleted_at IS NULL"#,
                        to_uuid(id.ulid())
                    )
                    .fetch_optional(&mut *tx)
                    .await
                    .map_err(persistence)?
                    .is_some();
                let Some(r) = r else {
                    return Err(stale_or_missing(exists, expected_version));
                };
                (r.org_id, r.version, "key", id.to_string(), None)
            }
            LimitTarget::Org(_)
            | LimitTarget::Project(_)
            | LimitTarget::Membership(_)
            | LimitTarget::Tag(_) => {
                return Err(TenancyError::Validation(
                    "only teams, end users and keys take a limit policy template".to_owned(),
                ));
            }
        };
        // The template is global or the entity's own organization's (checked after the write so
        // the row lock decides; the transaction rolls back on refusal).
        if let Some(Some(owner)) = owner
            && owner != org
        {
            return Err(TenancyError::Forbidden);
        }
        let org = org_id(org);
        if let Some(end_user) = end_user {
            notify_end_user(&mut tx, org, end_user)
                .await
                .map_err(persistence)?;
        }
        record(
            &mut tx,
            audit,
            Audited {
                action: "limit_template.assign",
                target_kind: kind,
                target_id: entity,
                org: Some(org),
                team: None,
            },
        )
        .await?;
        bump_org(&mut tx, org).await?;
        commit(tx).await?;
        version_of(new_version)
    }
}
