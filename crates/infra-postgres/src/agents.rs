//! The agent registry in PostgreSQL (design §8.23.7): rows, grants and the kill switch audit.
//! Every write bumps the configuration revision of the agent's scope and records its audit entry
//! with the outbox event in the same transaction.

use std::collections::BTreeMap;

use litellm_domain::ids::{
    AgentId, ApiKeyId, CredentialId, GrantId, ModelGroupId, OrgId, ProjectId, TeamId, UserId,
};
use litellm_domain::platform::agent::kill_switch::KillSwitchConfig;
use litellm_domain::platform::agent::price::AgentPrice;
use litellm_domain::platform::agent::record::{
    Agent, AgentDefinition, AgentMcpTool, AgentSpec, CardVersion, ExecutionMode, ModelGroupRef,
    Publicity,
};
use litellm_ports::blob::SealFailure;
use litellm_ports::config::{ConfigScope, Grantee};
use litellm_ports::idempotency::IdempotencyKey;
use litellm_ports::platform::{
    AgentGrant, AgentGrantError, AgentGrantFacts, AgentGrants, AgentRepo, AgentRepoError,
    AgentScope, AgentSealer, Created, SearchModelError, SearchModelSource,
};
use litellm_ports::tenancy::AuditEntry;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros};
use crate::pools::PgPools;
use crate::revision::bump;
use crate::tenancy::{Audited, grantee_columns, lock_live_grantee, write_audit_details};

const NAME_INDEX: &str = "agents_owner_name_live";

#[derive(Clone)]
pub struct PgAgentRepo<S> {
    pool: PgPool,
    sealer: S,
}

impl<S: AgentSealer> PgAgentRepo<S> {
    pub fn new(pools: &PgPools, sealer: S) -> PgAgentRepo<S> {
        PgAgentRepo {
            pool: pools.admin().clone(),
            sealer,
        }
    }

    /// The agent an earlier request with the same idempotency key made, `None` when there is no
    /// live record; a key used with another request is `IdempotencyMismatch`.
    async fn replay(&self, key: &IdempotencyKey) -> Result<Option<Created>, AgentRepoError> {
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
            return Err(AgentRepoError::IdempotencyMismatch);
        }
        let id: AgentId = record
            .resource_id
            .and_then(|text| text.parse().ok())
            .ok_or(AgentRepoError::NotFound)?;
        let agent = self.get(id).await?.ok_or(AgentRepoError::NotFound)?;
        Ok(Some(Created {
            agent,
            replayed: true,
        }))
    }
}

fn db(error: impl std::fmt::Display) -> AgentRepoError {
    AgentRepoError::Db(error.to_string())
}

fn write_error(error: sqlx::Error) -> AgentRepoError {
    let classified =
        error
            .as_database_error()
            .and_then(|d| match (d.code().as_deref(), d.constraint()) {
                (Some("23505"), Some(NAME_INDEX)) => Some(AgentRepoError::DuplicateName),
                (Some("23503"), _) => Some(AgentRepoError::DanglingReference),
                _ => None,
            });
    classified.unwrap_or_else(|| db(error))
}

fn scope_of(owner: Option<OrgId>) -> ConfigScope {
    owner.map_or(ConfigScope::Global, ConfigScope::Org)
}

fn org_uuid(owner: Option<OrgId>) -> Option<Uuid> {
    owner.map(|org| to_uuid(org.ulid()))
}

async fn bump_scope(conn: &mut PgConnection, owner: Option<OrgId>) -> Result<(), AgentRepoError> {
    bump(conn, &scope_of(owner)).await.map(|_| ()).map_err(db)
}

async fn audit(
    conn: &mut PgConnection,
    entry: &AuditEntry,
    action: &str,
    agent: AgentId,
    owner: Option<OrgId>,
    team: Option<TeamId>,
    details: &Value,
) -> Result<(), AgentRepoError> {
    let what = Audited {
        action,
        target_kind: "agent",
        target_id: agent.to_string(),
        org: owner,
        team,
    };
    write_audit_details(conn, entry, what, details)
        .await
        .map_err(db)
}

struct AgentDbRow {
    id: Uuid,
    owner_org: Option<Uuid>,
    name: String,
    card: Value,
    card_version: String,
    backend_kind: String,
    backend_url: Option<String>,
    credential_id: Option<Uuid>,
    secrets: Option<Vec<u8>>,
    passthrough_headers: Vec<String>,
    secrets_team: Option<Uuid>,
    enabled: bool,
    execution_mode: String,
    price: Option<Value>,
    require_trace_id: bool,
    guardrails: Vec<String>,
    limit_policy: Option<Value>,
    bridge_config: Option<Value>,
    model_group_id: Option<Uuid>,
    system_prompt: Option<String>,
    mcp_tools: Value,
    owner_team: Option<Uuid>,
    owner_user: Option<Uuid>,
    visibility: String,
    identity_managed: bool,
    created_by_user_id: Option<Uuid>,
    created_us: i64,
    updated_us: i64,
    version: i64,
}

fn parsed<T: std::str::FromStr>(column: &str, text: &str) -> Result<T, AgentRepoError> {
    text.parse()
        .map_err(|_| db(format!("unreadable {column} value")))
}

fn decoded<T: serde::de::DeserializeOwned>(
    column: &str,
    value: Value,
) -> Result<T, AgentRepoError> {
    serde_json::from_value(value).map_err(|_| db(format!("unreadable {column} value")))
}

/// What an agent holds secret, sealed together in `agents.secrets`.
#[derive(Serialize, Deserialize, Default)]
struct Secrets {
    #[serde(default)]
    static_headers: BTreeMap<String, String>,
    #[serde(default)]
    kill_switch: Option<KillSwitchConfig>,
}

fn secrets_aad(id: AgentId) -> Vec<u8> {
    [b"agent-secrets:".as_slice(), &id.ulid().to_bytes()].concat()
}

impl AgentDbRow {
    async fn into_agent<S: AgentSealer>(self, sealer: &S) -> Result<Agent, AgentRepoError> {
        let id = AgentId::new(from_uuid(self.id));
        let secrets: Secrets = match (&self.secrets, self.secrets_team) {
            (Some(sealed), Some(team)) => {
                let plain = sealer
                    .open(TeamId::new(from_uuid(team)), &secrets_aad(id), sealed)
                    .await
                    .map_err(|_| AgentRepoError::Secrets)?;
                serde_json::from_slice(&plain).map_err(|_| AgentRepoError::Secrets)?
            }
            _ => Secrets::default(),
        };
        let (static_headers, kill_switch) = (secrets.static_headers, secrets.kill_switch);
        let price: Option<AgentPrice> = self
            .price
            .map(|value| decoded("price", value))
            .transpose()?;
        let definition = match self.model_group_id {
            None => None,
            Some(group) => Some(AgentDefinition {
                owner_team: self.owner_team.map(|team| TeamId::new(from_uuid(team))),
                owner_user: self.owner_user.map(|user| UserId::new(from_uuid(user))),
                model_group: ModelGroupRef::Pinned(ModelGroupId::new(from_uuid(group))),
                system_prompt: self.system_prompt,
                mcp_tools: decoded::<Vec<AgentMcpTool>>("mcp_tools", self.mcp_tools)?,
            }),
        };
        Ok(Agent {
            id: AgentId::new(from_uuid(self.id)),
            spec: AgentSpec {
                owner_org: self.owner_org.map(|org| OrgId::new(from_uuid(org))),
                name: self.name,
                card: self.card,
                card_version: parsed::<CardVersion>("card_version", &self.card_version)?,
                backend_kind: self.backend_kind,
                backend_url: self.backend_url,
                credential_id: self
                    .credential_id
                    .map(|id| CredentialId::new(from_uuid(id))),
                static_headers,
                passthrough_headers: self.passthrough_headers,
                kill_switch,
                enabled: self.enabled,
                execution_mode: parsed::<ExecutionMode>("execution_mode", &self.execution_mode)?,
                price,
                require_trace_id: self.require_trace_id,
                guardrails: self.guardrails,
                limit_policy: self.limit_policy,
                bridge_config: self.bridge_config,
                definition,
            },
            visibility: parsed::<Publicity>("visibility", &self.visibility)?,
            identity_managed: self.identity_managed,
            created_by: self.created_by_user_id.map(|id| UserId::new(from_uuid(id))),
            created_at: ts_from_micros(self.created_us).map_err(db)?,
            updated_at: ts_from_micros(self.updated_us).map_err(db)?,
            version: u64::try_from(self.version).map_err(db)?,
        })
    }
}

struct Encoded {
    secrets: Option<Vec<u8>>,
    secrets_team: Option<Uuid>,
    price: Option<Value>,
}

/// A key that is not wrapped by the active KEK is retryable; every other cause is one failure.
fn seal_failure(error: SealFailure) -> AgentRepoError {
    match error {
        SealFailure::StaleKek => AgentRepoError::KekRotating,
        SealFailure::Failed => AgentRepoError::Secrets,
    }
}

async fn encode<S: AgentSealer>(
    sealer: &S,
    id: AgentId,
    spec: &AgentSpec,
) -> Result<Encoded, AgentRepoError> {
    let (secrets, secrets_team) = if spec.static_headers.is_empty() && spec.kill_switch.is_none() {
        (None, None)
    } else {
        let plain = serde_json::to_vec(&Secrets {
            static_headers: spec.static_headers.clone(),
            kill_switch: spec.kill_switch.clone(),
        })
        .map_err(|_| AgentRepoError::Secrets)?;
        let (team, sealed) = sealer
            .seal(spec.owner_org, &secrets_aad(id), &plain)
            .await
            .map_err(seal_failure)?;
        (Some(sealed), Some(to_uuid(team.ulid())))
    };
    Ok(Encoded {
        secrets,
        secrets_team,
        price: spec
            .price
            .as_ref()
            .map(serde_json::to_value)
            .transpose()
            .map_err(db)?,
    })
}

/// The columns of a stored agent definition (§8.23.7.1). Only a group pinned by id is stored: a
/// name that reaches the store was never resolved, and is refused as a dangling reference.
struct DefinitionColumns {
    model_group_id: Option<Uuid>,
    system_prompt: Option<String>,
    mcp_tools: Value,
    owner_team: Option<Uuid>,
    owner_user: Option<Uuid>,
}

fn definition_columns(spec: &AgentSpec) -> Result<DefinitionColumns, AgentRepoError> {
    let Some(definition) = &spec.definition else {
        return Ok(DefinitionColumns {
            model_group_id: None,
            system_prompt: None,
            mcp_tools: json!([]),
            owner_team: None,
            owner_user: None,
        });
    };
    let ModelGroupRef::Pinned(group) = definition.model_group else {
        return Err(AgentRepoError::DanglingReference);
    };
    Ok(DefinitionColumns {
        model_group_id: Some(to_uuid(group.ulid())),
        system_prompt: definition.system_prompt.clone(),
        mcp_tools: serde_json::to_value(&definition.mcp_tools).map_err(db)?,
        owner_team: definition.owner_team.map(|team| to_uuid(team.ulid())),
        owner_user: definition.owner_user.map(|user| to_uuid(user.ulid())),
    })
}

/// What the audit entry of a write records about a definition: its kind, pinned group, servers and
/// owner scope, never the system prompt (§8.23.7.1). An agent of another kind records nothing.
fn definition_details(spec: &AgentSpec) -> Value {
    let Some(definition) = &spec.definition else {
        return json!({});
    };
    let group = match &definition.model_group {
        ModelGroupRef::Pinned(id) => Some(id.to_string()),
        ModelGroupRef::Named(_) => None,
    };
    let servers: Vec<String> = definition
        .server_ids()
        .iter()
        .map(ToString::to_string)
        .collect();
    json!({
        "backend_kind": spec.backend_kind,
        "model_group_id": group,
        "mcp_server_ids": servers,
        "owner_team": definition.owner_team.map(|team| team.to_string()),
        "owner_user": definition.owner_user.map(|user| user.to_string()),
    })
}

fn owner_team_of(spec: &AgentSpec) -> Option<TeamId> {
    spec.definition.as_ref().and_then(|d| d.owner_team)
}

fn version_i64(version: u64) -> Result<i64, AgentRepoError> {
    i64::try_from(version).map_err(db)
}

async fn fetch_agent<S: AgentSealer>(
    sealer: &S,
    conn: &mut PgConnection,
    id: AgentId,
) -> Result<Option<Agent>, AgentRepoError> {
    let row = sqlx::query_as!(
        AgentDbRow,
        r#"SELECT id, owner_org, name, card, card_version, backend_kind, backend_url, credential_id,
                  passthrough_headers, secrets, secrets_team, enabled, execution_mode, price,
                  require_trace_id, guardrails, limit_policy, bridge_config, model_group_id,
                  system_prompt, mcp_tools, owner_team, owner_user, visibility,
                  identity_managed,
                  created_by_user_id,
                  (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                  (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                  version
             FROM agents WHERE id = $1 AND deleted_at IS NULL"#,
        to_uuid(id.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?;
    match row {
        Some(row) => Ok(Some(row.into_agent(sealer).await?)),
        None => Ok(None),
    }
}

async fn conflict_or_missing(
    conn: &mut PgConnection,
    id: AgentId,
) -> Result<AgentRepoError, AgentRepoError> {
    let live = sqlx::query_scalar!(
        "SELECT id FROM agents WHERE id = $1 AND deleted_at IS NULL",
        to_uuid(id.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?;
    Ok(if live.is_some() {
        AgentRepoError::VersionConflict
    } else {
        AgentRepoError::NotFound
    })
}

async fn live_owner(conn: &mut PgConnection, id: AgentId) -> Result<Option<OrgId>, AgentRepoError> {
    sqlx::query_scalar!(
        "SELECT owner_org FROM agents WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
        to_uuid(id.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?
    .map(|owner| owner.map(|org| OrgId::new(from_uuid(org))))
    .ok_or(AgentRepoError::NotFound)
}

impl<S: AgentSealer> AgentRepo for PgAgentRepo<S> {
    async fn create(
        &self,
        entry: &AuditEntry,
        id: AgentId,
        spec: &AgentSpec,
        created_by: Option<UserId>,
        idempotency: Option<&IdempotencyKey>,
    ) -> Result<Created, AgentRepoError> {
        if let Some(key) = idempotency
            && let Some(replay) = self.replay(key).await?
        {
            return Ok(replay);
        }
        let encoded = encode(&self.sealer, id, spec).await?;
        let definition = definition_columns(spec)?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query!(
            "INSERT INTO agents (id, owner_org, name, card, card_version, backend_kind, backend_url,
                                 credential_id, secrets, passthrough_headers, secrets_team,
                                 enabled, execution_mode, price, require_trace_id, guardrails,
                                 limit_policy, bridge_config, created_by_user_id, model_group_id,
                                 system_prompt, mcp_tools, owner_team, owner_user)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18, $19,
                     $20, $21, $22, $23, $24)",
            to_uuid(id.ulid()),
            org_uuid(spec.owner_org),
            spec.name,
            spec.card,
            spec.card_version.as_str(),
            spec.backend_kind,
            spec.backend_url,
            spec.credential_id.map(|c| to_uuid(c.ulid())),
            encoded.secrets,
            &spec.passthrough_headers,
            encoded.secrets_team,
            spec.enabled,
            spec.execution_mode.as_str(),
            encoded.price,
            spec.require_trace_id,
            &spec.guardrails,
            spec.limit_policy,
            spec.bridge_config,
            created_by.map(|u| to_uuid(u.ulid())),
            definition.model_group_id,
            definition.system_prompt,
            definition.mcp_tools,
            definition.owner_team,
            definition.owner_user
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        bump_scope(&mut tx, spec.owner_org).await?;
        audit(
            &mut tx,
            entry,
            "agent.create",
            id,
            spec.owner_org,
            owner_team_of(spec),
            &definition_details(spec),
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
                if raced && let Some(replay) = self.replay(key).await? {
                    return Ok(replay);
                }
                return Err(db(error));
            }
        }
        let agent = fetch_agent(&self.sealer, &mut tx, id)
            .await?
            .ok_or(AgentRepoError::NotFound)?;
        tx.commit().await.map_err(db)?;
        Ok(Created {
            agent,
            replayed: false,
        })
    }

    async fn get(&self, id: AgentId) -> Result<Option<Agent>, AgentRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch_agent(&self.sealer, &mut conn, id).await
    }

    async fn list_all(&self) -> Result<Vec<Agent>, AgentRepoError> {
        let rows = sqlx::query_as!(
            AgentDbRow,
            r#"SELECT id, owner_org, name, card, card_version, backend_kind, backend_url,
                      credential_id, passthrough_headers, secrets, secrets_team, enabled,
                      execution_mode, price, require_trace_id, guardrails, limit_policy, bridge_config,
                      model_group_id, system_prompt, mcp_tools, owner_team, owner_user,
                      visibility, identity_managed, created_by_user_id,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version
                 FROM agents WHERE deleted_at IS NULL ORDER BY id"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        let mut agents = Vec::with_capacity(rows.len());
        for row in rows {
            agents.push(row.into_agent(&self.sealer).await?);
        }
        Ok(agents)
    }

    async fn list_visible(&self, scope: AgentScope) -> Result<Vec<Agent>, AgentRepoError> {
        let rows = sqlx::query_as!(
            AgentDbRow,
            r#"SELECT a.id, a.owner_org, a.name, a.card, a.card_version, a.backend_kind,
                      a.backend_url, a.credential_id, a.passthrough_headers, a.secrets,
                      a.secrets_team, a.enabled, a.execution_mode, a.price, a.require_trace_id,
                      a.guardrails, a.limit_policy, a.bridge_config, a.model_group_id,
                      a.system_prompt, a.mcp_tools, a.owner_team, a.owner_user, a.visibility, a.identity_managed,
                      a.created_by_user_id,
                      (extract(epoch from a.created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from a.updated_at) * 1000000)::bigint AS "updated_us!",
                      a.version
                 FROM agents a
                WHERE a.deleted_at IS NULL
                  AND (a.owner_org = $1
                       OR (a.owner_org IS NULL
                           AND (EXISTS (SELECT 1 FROM grants g
                                         WHERE g.agent_id = a.id
                                           AND (g.org_id = $1 OR g.team_id = $2 OR g.project_id = $3))
                                OR EXISTS (SELECT 1 FROM grants g
                                             JOIN access_group_members m
                                               ON m.access_group_id = g.access_group_id
                                            WHERE m.agent_id = a.id
                                              AND (g.org_id = $1 OR g.team_id = $2
                                                   OR g.project_id = $3)))))
                ORDER BY a.id"#,
            to_uuid(scope.org.ulid()),
            scope.team.map(|t| to_uuid(t.ulid())),
            scope.project.map(|p| to_uuid(p.ulid()))
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        let mut agents = Vec::with_capacity(rows.len());
        for row in rows {
            agents.push(row.into_agent(&self.sealer).await?);
        }
        Ok(agents)
    }

    async fn update(
        &self,
        entry: &AuditEntry,
        id: AgentId,
        expected_version: u64,
        spec: &AgentSpec,
    ) -> Result<u64, AgentRepoError> {
        let encoded = encode(&self.sealer, id, spec).await?;
        let definition = definition_columns(spec)?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let row = sqlx::query_scalar!(
            "UPDATE agents SET name = $4, card = $5, card_version = $6, backend_kind = $7,
                    backend_url = $8, credential_id = $9, secrets = $10,
                    passthrough_headers = $11, secrets_team = $12, enabled = $13,
                    execution_mode = $14, price = $15, require_trace_id = $16, guardrails = $17,
                    limit_policy = $18, bridge_config = $19, model_group_id = $20,
                    system_prompt = $21, mcp_tools = $22, version = version + 1, updated_at = now()
              WHERE id = $1 AND version = $2 AND deleted_at IS NULL
                AND owner_org IS NOT DISTINCT FROM $3
                AND owner_team IS NOT DISTINCT FROM $23
                AND owner_user IS NOT DISTINCT FROM $24
          RETURNING version",
            to_uuid(id.ulid()),
            version_i64(expected_version)?,
            org_uuid(spec.owner_org),
            spec.name,
            spec.card,
            spec.card_version.as_str(),
            spec.backend_kind,
            spec.backend_url,
            spec.credential_id.map(|c| to_uuid(c.ulid())),
            encoded.secrets,
            &spec.passthrough_headers,
            encoded.secrets_team,
            spec.enabled,
            spec.execution_mode.as_str(),
            encoded.price,
            spec.require_trace_id,
            &spec.guardrails,
            spec.limit_policy,
            spec.bridge_config,
            definition.model_group_id,
            definition.system_prompt,
            definition.mcp_tools,
            definition.owner_team,
            definition.owner_user
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(write_error)?;
        let Some(version) = row else {
            return Err(conflict_or_missing(&mut tx, id).await?);
        };
        bump_scope(&mut tx, spec.owner_org).await?;
        audit(
            &mut tx,
            entry,
            "agent.update",
            id,
            spec.owner_org,
            owner_team_of(spec),
            &definition_details(spec),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        u64::try_from(version).map_err(db)
    }

    async fn make_public(
        &self,
        entry: &AuditEntry,
        id: AgentId,
        expected_version: u64,
    ) -> Result<u64, AgentRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let row = sqlx::query_scalar!(
            "UPDATE agents SET visibility = 'public', public = true, version = version + 1,
                    updated_at = now()
              WHERE id = $1 AND version = $2 AND deleted_at IS NULL AND owner_org IS NULL
          RETURNING version",
            to_uuid(id.ulid()),
            version_i64(expected_version)?
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        let Some(version) = row else {
            return Err(conflict_or_missing(&mut tx, id).await?);
        };
        bump_scope(&mut tx, None).await?;
        audit(
            &mut tx,
            entry,
            "agent.make_public",
            id,
            None,
            None,
            &json!({}),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        u64::try_from(version).map_err(db)
    }

    async fn delete(&self, entry: &AuditEntry, id: AgentId) -> Result<(), AgentRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let owner = live_owner(&mut tx, id).await?;
        let uuid = to_uuid(id.ulid());
        sqlx::query!("DELETE FROM grants WHERE agent_id = $1", uuid)
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        sqlx::query!("DELETE FROM access_group_members WHERE agent_id = $1", uuid)
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        sqlx::query!(
            "UPDATE agent_identities SET active = false, revision = revision + 1
              WHERE agent_id = $1",
            uuid
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        sqlx::query!(
            "INSERT INTO retired_agents (original_agent_id) VALUES ($1) ON CONFLICT DO NOTHING",
            uuid
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        let owner_team = sqlx::query_scalar!(
            "UPDATE agents SET deleted_at = now(), updated_at = now(), enabled = false,
                    version = version + 1
              WHERE id = $1
          RETURNING owner_team",
            uuid
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?
        .map(|team| TeamId::new(from_uuid(team)));
        bump_scope(&mut tx, owner).await?;
        audit(
            &mut tx,
            entry,
            "agent.delete",
            id,
            owner,
            owner_team,
            &json!({}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn record_kill_switch(
        &self,
        entry: &AuditEntry,
        id: AgentId,
        details: &Value,
        disable: bool,
    ) -> Result<(), AgentRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let owner = live_owner(&mut tx, id).await?;
        if disable {
            sqlx::query!(
                "UPDATE agents SET enabled = false, version = version + 1, updated_at = now()
                  WHERE id = $1",
                to_uuid(id.ulid())
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?;
            bump_scope(&mut tx, owner).await?;
        }
        audit(
            &mut tx,
            entry,
            "agent.kill_switch_fired",
            id,
            owner,
            None,
            details,
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn record_discovery(
        &self,
        entry: &AuditEntry,
        org: Option<OrgId>,
        origin: &str,
        details: &Value,
    ) -> Result<(), AgentRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        let what = Audited {
            action: "agent.discover",
            target_kind: "agent_card",
            target_id: origin.to_owned(),
            org,
            team: None,
        };
        write_audit_details(&mut conn, entry, what, details)
            .await
            .map_err(db)
    }

    async fn grant(
        &self,
        entry: &AuditEntry,
        id: GrantId,
        agent: AgentId,
        grantee: Grantee,
        created_by: UserId,
    ) -> Result<(), AgentRepoError> {
        let (org, team, project) = grantee_columns(grantee);
        let mut tx = self.pool.begin().await.map_err(db)?;
        let live = lock_live_grantee(&mut tx, grantee).await.map_err(db)?;
        let owner = live_owner(&mut tx, agent).await?;
        if !live {
            return Err(AgentRepoError::NotFound);
        }
        let grantee_org = sqlx::query_scalar!(
            r#"INSERT INTO grants (id, agent_id, org_id, team_id, project_id, created_by_user_id)
               VALUES ($1, $2, $3, $4, $5, $6)
               RETURNING COALESCE(org_id, (SELECT t.org_id FROM teams t WHERE t.id = team_id),
                                  (SELECT p.org_id FROM projects p WHERE p.id = project_id))
                         AS "org!""#,
            to_uuid(id.ulid()),
            to_uuid(agent.ulid()),
            org,
            team,
            project,
            to_uuid(created_by.ulid())
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(write_error)?;
        let grantee_org = OrgId::new(from_uuid(grantee_org));
        if owner.is_some_and(|owner| owner != grantee_org) {
            return Err(AgentRepoError::NotFound);
        }
        bump_scope(&mut tx, Some(grantee_org)).await?;
        audit(
            &mut tx,
            entry,
            "agent.grant",
            agent,
            owner,
            None,
            &json!({"grant": id.to_string()}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn revoke_grant(
        &self,
        entry: &AuditEntry,
        agent: AgentId,
        id: GrantId,
    ) -> Result<(), AgentRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let owner = live_owner(&mut tx, agent).await?;
        let grantee_org = sqlx::query_scalar!(
            r#"DELETE FROM grants WHERE id = $1 AND agent_id = $2
               RETURNING COALESCE(org_id, (SELECT t.org_id FROM teams t WHERE t.id = team_id),
                                  (SELECT p.org_id FROM projects p WHERE p.id = project_id))
                         AS "org!""#,
            to_uuid(id.ulid()),
            to_uuid(agent.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(AgentRepoError::NotFound)?;
        bump_scope(&mut tx, Some(OrgId::new(from_uuid(grantee_org)))).await?;
        audit(
            &mut tx,
            entry,
            "agent.grant_revoke",
            agent,
            owner,
            None,
            &json!({"grant": id.to_string()}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn grants(&self, agent: AgentId) -> Result<Vec<AgentGrant>, AgentRepoError> {
        let rows = sqlx::query!(
            r#"SELECT g.id, g.org_id, g.team_id, g.project_id,
                      COALESCE(g.org_id, t.org_id, p.org_id) AS "grantee_org!"
                 FROM grants g
                 LEFT JOIN teams t ON t.id = g.team_id
                 LEFT JOIN projects p ON p.id = g.project_id
                WHERE g.agent_id = $1 ORDER BY g.id"#,
            to_uuid(agent.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|row| {
                let grantee = match (row.org_id, row.team_id, row.project_id) {
                    (Some(org), _, _) => Grantee::Org(OrgId::new(from_uuid(org))),
                    (None, Some(team), _) => Grantee::Team(TeamId::new(from_uuid(team))),
                    (None, None, Some(project)) => {
                        Grantee::Project(ProjectId::new(from_uuid(project)))
                    }
                    (None, None, None) => return Err(db("a grant has no grantee")),
                };
                Ok(AgentGrant {
                    id: GrantId::new(from_uuid(row.id)),
                    grantee,
                    org: OrgId::new(from_uuid(row.grantee_org)),
                })
            })
            .collect()
    }
}

#[derive(Debug, Clone)]
pub struct PgSearchModels {
    pool: PgPool,
}

impl PgSearchModels {
    pub fn new(pools: &PgPools) -> PgSearchModels {
        PgSearchModels {
            pool: pools.admin().clone(),
        }
    }
}

impl SearchModelSource for PgSearchModels {
    async fn embedding_model(&self, org: OrgId) -> Result<Option<String>, SearchModelError> {
        let row = sqlx::query_scalar!(
            "SELECT skill_search_embedding_model FROM organizations
              WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(org.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(|error| SearchModelError(error.to_string()))?;
        Ok(row.flatten())
    }
}

/// The agent grants of keys and teams (`allowed_agents`), read at call time so a change takes
/// effect on the next call. A grant that cannot be read is an error, which the caller turns into a
/// refusal.
#[derive(Clone)]
pub struct PgAgentGrants {
    pool: PgPool,
}

impl PgAgentGrants {
    pub fn new(pools: &PgPools) -> PgAgentGrants {
        PgAgentGrants {
            pool: pools.admin().clone(),
        }
    }

    async fn read(
        &self,
        key: Option<ApiKeyId>,
        team: TeamId,
    ) -> Result<AgentGrantFacts, AgentGrantError> {
        let db = |error: sqlx::Error| AgentGrantError::Db(error.to_string());
        let ids = |list: Vec<Uuid>| -> Vec<AgentId> {
            list.into_iter()
                .map(|id| AgentId::new(from_uuid(id)))
                .collect()
        };
        let team_row = sqlx::query!(
            "SELECT allowed_agents FROM teams WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(team.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?
        .ok_or(AgentGrantError::Unknown)?;
        let (key_list, actor) = match key {
            None => (None, None),
            Some(key) => {
                let row = sqlx::query!(
                    "SELECT allowed_agents, agent_id FROM api_keys WHERE id = $1",
                    to_uuid(key.ulid())
                )
                .fetch_optional(&self.pool)
                .await
                .map_err(db)?
                .ok_or(AgentGrantError::Unknown)?;
                (
                    row.allowed_agents.map(ids),
                    row.agent_id.map(|id| AgentId::new(from_uuid(id))),
                )
            }
        };
        Ok(AgentGrantFacts {
            key: key_list,
            team: team_row.allowed_agents.map(ids),
            actor,
        })
    }
}

impl AgentGrants for PgAgentGrants {
    fn facts(
        &self,
        key: Option<ApiKeyId>,
        team: TeamId,
    ) -> futures_util::future::BoxFuture<'_, Result<AgentGrantFacts, AgentGrantError>> {
        Box::pin(self.read(key, team))
    }
}
