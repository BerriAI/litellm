//! Listing, reading and editing keys for the management API (design §8.11.3; plan P10 Task 13).

use litellm_domain::admin::VisibleScope;
use litellm_domain::ids::{AgentId, ApiKeyId, OrgId, ProjectId, ServiceAccountId, TeamId, UserId};
use litellm_ports::keys::{KeyAdminRepo, KeyError, KeyListFilter, KeyPatch, KeyRow, KeyWrite};
use sqlx::PgPool;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros};
use crate::pools::PgPools;
use crate::tenancy::{Audited, bump_org, record};

/// Key reads and edits through the admin pool.
#[derive(Debug, Clone)]
pub struct PgKeyAdminRepo {
    pool: PgPool,
}

impl PgKeyAdminRepo {
    pub fn new(pools: &PgPools) -> PgKeyAdminRepo {
        PgKeyAdminRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn persistence(e: impl std::fmt::Display) -> KeyError {
    KeyError::Persistence(e.to_string())
}

fn ids(values: impl Iterator<Item = ulid::Ulid>) -> Vec<Uuid> {
    values.map(to_uuid).collect()
}

struct Raw {
    id: Uuid,
    team_id: Uuid,
    project_id: Option<Uuid>,
    owner_user_id: Option<Uuid>,
    owner_service_account_id: Option<Uuid>,
    name: Option<String>,
    state: String,
    key_prefix: Option<String>,
    scopes: Vec<String>,
    allowed_models: Vec<String>,
    allowed_tags: Vec<String>,
    default_tags: Vec<String>,
    allowed_agents: Option<Vec<Uuid>>,
    expires_us: Option<i64>,
    origin: String,
    disable_global_guardrails: bool,
    agent_id: Option<Uuid>,
    version: i64,
    deleted: bool,
}

fn row(raw: Raw) -> Result<KeyRow, KeyError> {
    Ok(KeyRow {
        id: ApiKeyId::new(from_uuid(raw.id)),
        team: TeamId::new(from_uuid(raw.team_id)),
        project: raw.project_id.map(|p| ProjectId::new(from_uuid(p))),
        owner: raw.owner_user_id.map(|u| UserId::new(from_uuid(u))),
        owner_service_account: raw
            .owner_service_account_id
            .map(|s| ServiceAccountId::new(from_uuid(s))),
        name: raw.name,
        state: raw.state,
        prefix: raw.key_prefix,
        scopes: raw.scopes,
        allowed_models: raw.allowed_models,
        allowed_tags: raw.allowed_tags,
        default_tags: raw.default_tags,
        allowed_agents: raw.allowed_agents.map(|ids| {
            ids.into_iter()
                .map(|id| AgentId::new(from_uuid(id)))
                .collect()
        }),
        expires_at: raw
            .expires_us
            .map(ts_from_micros)
            .transpose()
            .map_err(persistence)?,
        origin: raw.origin,
        disable_global_guardrails: raw.disable_global_guardrails,
        agent: raw.agent_id.map(|a| AgentId::new(from_uuid(a))),
        version: u64::try_from(raw.version).map_err(persistence)?,
        deleted: raw.deleted,
    })
}

/// Whether every agent of `list` exists and `org` may reach it: its own or a gateway-wide one. An
/// id of another organization's agent, a deleted agent and an unknown id are the same refusal.
pub(crate) async fn agents_reachable(
    tx: &mut sqlx::PgConnection,
    org: OrgId,
    list: &[Uuid],
) -> Result<bool, sqlx::Error> {
    let distinct: std::collections::BTreeSet<&Uuid> = list.iter().collect();
    let found = sqlx::query_scalar!(
        r#"SELECT count(*) AS "found!" FROM agents
            WHERE id = ANY($1) AND deleted_at IS NULL AND (owner_org IS NULL OR owner_org = $2)"#,
        list,
        to_uuid(org.ulid())
    )
    .fetch_one(tx)
    .await?;
    Ok(usize::try_from(found).ok() == Some(distinct.len()))
}

impl KeyAdminRepo for PgKeyAdminRepo {
    async fn list_keys(
        &self,
        scope: &VisibleScope,
        filter: &KeyListFilter,
        after: Option<ApiKeyId>,
        limit: u32,
    ) -> Result<Vec<KeyRow>, KeyError> {
        let (platform, orgs, teams, own_user, own_teams, projects) = match scope {
            VisibleScope::Platform => (true, vec![], vec![], None, vec![], vec![]),
            VisibleScope::Orgs(orgs) => (
                false,
                ids(orgs.iter().map(|o| o.ulid())),
                vec![],
                None,
                vec![],
                vec![],
            ),
            VisibleScope::Teams(teams) => (
                false,
                vec![],
                ids(teams.iter().map(|t| t.ulid())),
                None,
                vec![],
                vec![],
            ),
            VisibleScope::Projects(projects) => (
                false,
                vec![],
                vec![],
                None,
                vec![],
                ids(projects.iter().map(|p| p.ulid())),
            ),
            VisibleScope::Own { user, teams } => (
                false,
                vec![],
                vec![],
                Some(to_uuid(user.ulid())),
                ids(teams.iter().map(|t| t.ulid())),
                vec![],
            ),
            VisibleScope::Scoped {
                orgs,
                teams,
                projects,
                own,
            } => (
                false,
                ids(orgs.iter().map(|o| o.ulid())),
                ids(teams.iter().map(|t| t.ulid())),
                own.as_ref().map(|(user, _)| to_uuid(user.ulid())),
                own.as_ref()
                    .map(|(_, teams)| ids(teams.iter().map(|t| t.ulid())))
                    .unwrap_or_default(),
                ids(projects.iter().map(|p| p.ulid())),
            ),
            VisibleScope::Nothing => return Ok(Vec::new()),
        };
        let like = filter.q.as_deref().map(|q| {
            let escaped = q
                .replace('\\', "\\\\")
                .replace('%', "\\%")
                .replace('_', "\\_");
            format!("{escaped}%")
        });
        let rows = sqlx::query_as!(
            Raw,
            r#"SELECT id, team_id, project_id, owner_user_id, owner_service_account_id, name, state,
                      key_prefix, scopes, allowed_models, allowed_tags, default_tags, allowed_agents,
                      (extract(epoch from expires_at) * 1000000)::bigint AS "expires_us",
                      origin, disable_global_guardrails, agent_id, version, deleted_at IS NOT NULL AS "deleted!"
                 FROM api_keys
                WHERE ($1 OR org_id = ANY($2) OR team_id = ANY($3)
                       OR project_id = ANY($12)
                       OR (owner_user_id = $4 AND team_id = ANY($5)))
                  AND (deleted_at IS NOT NULL) = $6
                  AND ($7::text IS NULL OR name ILIKE $7 OR key_prefix ILIKE $7)
                  AND ($8::uuid IS NULL OR project_id = $8)
                  AND ($9::uuid IS NULL OR owner_user_id = $9)
                  AND ($13::uuid IS NULL OR team_id = $13)
                  AND ($14::uuid IS NULL OR agent_id = $14)
                  AND ($10::uuid IS NULL OR id > $10)
                  AND state <> 'pending_claim'
                ORDER BY id
                LIMIT $11"#,
            platform,
            &orgs,
            &teams,
            own_user,
            &own_teams,
            filter.deleted,
            like,
            filter.project.map(|p| to_uuid(p.ulid())),
            filter.owner.map(|u| to_uuid(u.ulid())),
            after.map(|a| to_uuid(a.ulid())),
            i64::from(limit),
            &projects,
            filter.team.map(|t| to_uuid(t.ulid())),
            filter.agent.map(|a| to_uuid(a.ulid()))
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        rows.into_iter().map(row).collect()
    }

    async fn get_key(&self, id: ApiKeyId) -> Result<KeyRow, KeyError> {
        let raw = sqlx::query_as!(
            Raw,
            r#"SELECT id, team_id, project_id, owner_user_id, owner_service_account_id, name, state,
                      key_prefix, scopes, allowed_models, allowed_tags, default_tags, allowed_agents,
                      (extract(epoch from expires_at) * 1000000)::bigint AS "expires_us",
                      origin, disable_global_guardrails, agent_id, version, deleted_at IS NOT NULL AS "deleted!"
                 FROM api_keys WHERE id = $1"#,
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .ok_or(KeyError::NotFound)?;
        row(raw)
    }

    async fn passthrough_acl(
        &self,
        id: ApiKeyId,
    ) -> Result<(Option<Vec<String>>, Option<Vec<String>>), KeyError> {
        let row = sqlx::query!(
            "SELECT allowed_passthrough_routes, denied_passthrough_routes FROM api_keys
              WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .ok_or(KeyError::NotFound)?;
        Ok((
            row.allowed_passthrough_routes,
            row.denied_passthrough_routes,
        ))
    }

    async fn update_key(
        &self,
        w: &KeyWrite,
        id: ApiKeyId,
        expected_version: u64,
        patch: &KeyPatch,
    ) -> Result<u64, KeyError> {
        let version = i64::try_from(expected_version)
            .map_err(|_| KeyError::Validation("version is out of range".to_owned()))?;
        let raw = to_uuid(id.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let allowed_agents: Option<Vec<Uuid>> = patch
            .allowed_agents
            .as_ref()
            .and_then(|list| list.as_ref())
            .map(|list| list.iter().map(|id| to_uuid(id.ulid())).collect());
        let updated = sqlx::query!(
            r#"UPDATE api_keys
                  SET name = COALESCE($3, name),
                      allowed_models = COALESCE($4::text[], allowed_models),
                      allowed_tags = COALESCE($5::text[], allowed_tags),
                      default_tags = COALESCE($6::text[], default_tags),
                      policies = COALESCE($7::text[], policies),
                      allowed_prompts = COALESCE($8::text[], allowed_prompts),
                      allowed_search_tools = COALESCE($9::text[], allowed_search_tools),
                      allowed_passthrough_routes = CASE WHEN $10 THEN $11::text[] ELSE allowed_passthrough_routes END,
                      denied_passthrough_routes = CASE WHEN $12 THEN $13::text[] ELSE denied_passthrough_routes END,
                      disable_global_guardrails = COALESCE($14, disable_global_guardrails),
                      allowed_agents = CASE WHEN $15 THEN $16::uuid[] ELSE allowed_agents END,
                      version = version + 1, updated_at = now()
                WHERE id = $1 AND version = $2 AND deleted_at IS NULL
                  AND state IN ('active', 'rotating', 'blocked')
            RETURNING org_id, team_id, version"#,
            raw,
            version,
            patch.name,
            patch.allowed_models.as_deref(),
            patch.allowed_tags.as_deref(),
            patch.default_tags.as_deref(),
            patch.policies.as_deref(),
            patch.allowed_prompts.as_deref(),
            patch.allowed_search_tools.as_deref(),
            patch.allowed_passthrough_routes.is_some(),
            patch.allowed_passthrough_routes.as_ref().and_then(|v| v.as_deref()),
            patch.denied_passthrough_routes.is_some(),
            patch.denied_passthrough_routes.as_ref().and_then(|v| v.as_deref()),
            patch.disable_global_guardrails,
            patch.allowed_agents.is_some(),
            allowed_agents.as_deref()
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?;
        let Some(updated) = updated else {
            let exists = sqlx::query_scalar!(
                r#"SELECT version AS "version!" FROM api_keys WHERE id = $1 AND deleted_at IS NULL"#,
                raw
            )
            .fetch_optional(&mut *tx)
            .await
            .map_err(persistence)?;
            return Err(match exists {
                None => KeyError::NotFound,
                Some(_) => KeyError::VersionConflict,
            });
        };
        let (org, team) = (
            OrgId::new(from_uuid(updated.org_id)),
            TeamId::new(from_uuid(updated.team_id)),
        );
        if let Some(list) = &allowed_agents
            && !agents_reachable(&mut tx, org, list)
                .await
                .map_err(persistence)?
        {
            return Err(KeyError::Validation(
                "`allowed_agents` names an agent that does not exist or is not reachable"
                    .to_owned(),
            ));
        }
        record(
            &mut tx,
            &w.audit,
            Audited {
                action: "key.update",
                target_kind: "key",
                target_id: id.to_string(),
                org: Some(org),
                team: Some(team),
            },
        )
        .await
        .map_err(|e| persistence(e.to_string()))?;
        bump_org(&mut tx, org)
            .await
            .map_err(|e| persistence(e.to_string()))?;
        tx.commit().await.map_err(persistence)?;
        u64::try_from(updated.version).map_err(persistence)
    }
}
