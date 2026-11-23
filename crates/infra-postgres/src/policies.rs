//! Policy versions and attachments (design §8.23.2). The production version of each policy and the
//! attachments are read into the configuration snapshot, so that collecting the policies of a
//! request costs no database round trip; a draft or published version is read by id.

use std::collections::BTreeMap;
use std::str::FromStr;

use litellm_domain::ids::{OrgId, PolicyId};
use litellm_domain::platform::policy::state::PolicyStatus;
use litellm_domain::platform::policy::wire::{parse_condition, parse_pipeline};
use litellm_ports::config::{PolicyAttachmentRow, PolicyConfigs, PolicyRow, SnapshotError};
use litellm_ports::platform::{PolicyRepo, PolicyRepoError};
use serde_json::Value;
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid};
use crate::pools::PgPools;
use crate::snapshot::{db, decode, org_id, unsigned, version};

const TABLE: &str = "policies";

pub(crate) struct PolicyRows {
    pub(crate) global: PolicyConfigs,
    pub(crate) orgs: BTreeMap<OrgId, PolicyConfigs>,
}

struct PolicyRecord {
    id: Uuid,
    owner_org: Option<Uuid>,
    name: String,
    version_no: i32,
    status: String,
    inherit_policy_name: Option<String>,
    guardrails_add: Vec<String>,
    guardrails_remove: Vec<String>,
    condition: Option<Value>,
    pipeline: Option<Value>,
    version: i64,
}

fn present(value: Option<Value>) -> Option<Value> {
    value.filter(|value| !value.is_null())
}

fn policy_row(r: PolicyRecord) -> Result<PolicyRow, SnapshotError> {
    let id = from_uuid(r.id);
    let status = PolicyStatus::from_str(&r.status)
        .map_err(|_| decode(TABLE, id, format!("status {}", r.status)))?;
    let condition = present(r.condition)
        .map(|value| parse_condition(&value))
        .transpose()
        .map_err(|error| decode(TABLE, id, error.to_string()))?;
    let pipeline = present(r.pipeline)
        .map(|value| parse_pipeline(&value))
        .transpose()
        .map_err(|error| decode(TABLE, id, error.to_string()))?;
    Ok(PolicyRow {
        id: PolicyId::new(id),
        owner_org: r.owner_org.map(org_id),
        name: r.name,
        version_no: unsigned(TABLE, r.id, "version_no", r.version_no)?,
        status,
        inherit: r.inherit_policy_name,
        add: r.guardrails_add,
        remove: r.guardrails_remove,
        condition,
        pipeline,
        version: version(TABLE, r.id, r.version)?,
    })
}

async fn fetch_production(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[Uuid],
) -> Result<Vec<PolicyRow>, SnapshotError> {
    let rows = sqlx::query_as!(
        PolicyRecord,
        "SELECT id, owner_org, name, version_no, status, inherit_policy_name, guardrails_add, \
         guardrails_remove, condition, pipeline, version FROM policies \
         WHERE status = 'production' AND deleted_at IS NULL \
         AND ((owner_org IS NULL AND $1::boolean) OR owner_org = ANY($2)) ORDER BY id",
        want_global,
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    rows.into_iter().map(policy_row).collect()
}

struct AttachmentRecord {
    owner_org: Option<Uuid>,
    policy_name: String,
    is_global: bool,
    team_patterns: Vec<String>,
    key_patterns: Vec<String>,
    model_patterns: Vec<String>,
    tags: Vec<String>,
    priority: Option<i32>,
    is_default: bool,
    scope_orgs: Vec<Uuid>,
}

fn attachment_row(r: AttachmentRecord) -> PolicyAttachmentRow {
    PolicyAttachmentRow {
        owner_org: r.owner_org.map(org_id),
        policy: r.policy_name,
        global: r.is_global,
        teams: r.team_patterns,
        keys: r.key_patterns,
        models: r.model_patterns,
        tags: r.tags,
        priority: r.priority,
        is_default: r.is_default,
        scope_orgs: r.scope_orgs.into_iter().map(org_id).collect(),
    }
}

async fn fetch_attachments(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[Uuid],
) -> Result<Vec<PolicyAttachmentRow>, SnapshotError> {
    let rows = sqlx::query_as!(
        AttachmentRecord,
        "SELECT owner_org, policy_name, is_global, team_patterns, key_patterns, \
         model_patterns, tags, priority, is_default, scope_orgs FROM policy_attachments \
         WHERE (owner_org IS NULL AND $1::boolean) OR owner_org = ANY($2) ORDER BY id",
        want_global,
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    Ok(rows.into_iter().map(attachment_row).collect())
}

pub(crate) async fn fetch_policies(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[Uuid],
) -> Result<PolicyRows, SnapshotError> {
    let mut out = PolicyRows {
        global: PolicyConfigs::default(),
        orgs: BTreeMap::new(),
    };
    for row in fetch_production(conn, want_global, org_ids).await? {
        match row.owner_org {
            None => out.global.production.push(row),
            Some(org) => out.orgs.entry(org).or_default().production.push(row),
        }
    }
    for row in fetch_attachments(conn, want_global, org_ids).await? {
        match row.owner_org {
            None => out.global.attachments.push(row),
            Some(org) => out.orgs.entry(org).or_default().attachments.push(row),
        }
    }
    Ok(out)
}

#[derive(Clone)]
pub struct PgPolicyRepo {
    pool: PgPool,
}

impl PgPolicyRepo {
    pub fn new(pools: &PgPools) -> PgPolicyRepo {
        PgPolicyRepo {
            pool: pools.admin().clone(),
        }
    }
}

impl PolicyRepo for PgPolicyRepo {
    async fn version(&self, id: PolicyId) -> Result<Option<PolicyRow>, PolicyRepoError> {
        let record = sqlx::query_as!(
            PolicyRecord,
            "SELECT id, owner_org, name, version_no, status, inherit_policy_name, \
             guardrails_add, guardrails_remove, condition, pipeline, version FROM policies \
             WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(|error| PolicyRepoError::Db(error.to_string()))?;
        record
            .map(policy_row)
            .transpose()
            .map_err(|error| match error {
                SnapshotError::Decode { .. } => PolicyRepoError::Corrupt,
                other => PolicyRepoError::Db(other.to_string()),
            })
    }
}
