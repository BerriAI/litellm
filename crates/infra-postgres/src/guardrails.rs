//! Guardrail instances, their mounts and the organizations' consents, read into the
//! configuration snapshot (§8.20.3) so that resolving a request never queries the database.

use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;

use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::OnFail;
use litellm_domain::guardrails::mounts::InstanceStatus;
use litellm_domain::ids::{
    ApiKeyId, CredentialId, DeploymentId, GuardrailId, ModelGroupId, OrgId, ProjectId, TeamId,
};
use litellm_domain::integrations::consent::DataCategory;
use litellm_ports::config::{
    GuardrailConfigRow, GuardrailConfigs, GuardrailConsentRow, GuardrailMountRow, MountScope,
    SnapshotError,
};
use sqlx::PgConnection;
use uuid::Uuid;

use crate::ids::from_uuid;
use crate::snapshot::{db, decode, org_id, unsigned, unsigned_opt, version};

pub(crate) struct GuardrailRows {
    pub(crate) global: GuardrailConfigs,
    pub(crate) orgs: BTreeMap<OrgId, GuardrailConfigs>,
}

fn guardrail_id(id: Uuid) -> GuardrailId {
    GuardrailId::new(from_uuid(id))
}

fn mount_scope(guardrail: Uuid, kind: &str, scope_id: Uuid) -> Result<MountScope, SnapshotError> {
    let ulid = from_uuid(scope_id);
    match kind {
        "org" => Ok(MountScope::Org(OrgId::new(ulid))),
        "team" => Ok(MountScope::Team(TeamId::new(ulid))),
        "project" => Ok(MountScope::Project(ProjectId::new(ulid))),
        "key" => Ok(MountScope::Key(ApiKeyId::new(ulid))),
        "model_group" => Ok(MountScope::ModelGroup(ModelGroupId::new(ulid))),
        "deployment" => Ok(MountScope::Deployment(DeploymentId::new(ulid))),
        other => Err(decode(
            "guardrail_mounts",
            from_uuid(guardrail),
            format!("scope_kind {other}"),
        )),
    }
}

fn on_fail(id: Uuid, field: &str, value: Option<String>) -> Result<Option<OnFail>, SnapshotError> {
    value
        .map(|name| {
            OnFail::from_str(&name).map_err(|_| {
                decode(
                    "guardrail_configs",
                    from_uuid(id),
                    format!("{field} {name}"),
                )
            })
        })
        .transpose()
}

pub(crate) struct InstanceRecord {
    pub(crate) id: Uuid,
    pub(crate) name: String,
    pub(crate) driver: String,
    pub(crate) group_name: Option<String>,
    pub(crate) modes: Vec<String>,
    pub(crate) params: serde_json::Value,
    pub(crate) credential_id: Option<Uuid>,
    pub(crate) default_on: bool,
    pub(crate) enforced: bool,
    pub(crate) priority: i32,
    pub(crate) weight: i32,
    pub(crate) run_in_parallel: bool,
    pub(crate) scan_raw_request: bool,
    pub(crate) stream_policy: Option<String>,
    pub(crate) on_unreachable: Option<String>,
    pub(crate) on_error: Option<String>,
    pub(crate) timeout_ms: Option<i32>,
    pub(crate) num_retries: Option<i32>,
    pub(crate) in_spend: Option<bool>,
    pub(crate) logging_only: bool,
    pub(crate) owner_org: Option<Uuid>,
    pub(crate) status: String,
    pub(crate) version: i64,
}

pub(crate) fn instance_row(r: InstanceRecord) -> Result<GuardrailConfigRow, SnapshotError> {
    let table = "guardrail_configs";
    let modes = r
        .modes
        .iter()
        .map(|name| {
            Mode::from_str(name).map_err(|_| decode(table, from_uuid(r.id), format!("mode {name}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let status = InstanceStatus::from_str(&r.status)
        .map_err(|_| decode(table, from_uuid(r.id), format!("status {}", r.status)))?;
    Ok(GuardrailConfigRow {
        id: guardrail_id(r.id),
        name: r.name,
        driver: r.driver,
        group_name: r.group_name,
        modes,
        params: r.params,
        credential_id: r.credential_id.map(|c| CredentialId::new(from_uuid(c))),
        default_on: r.default_on,
        enforced: r.enforced,
        priority: r.priority,
        weight: unsigned(table, r.id, "weight", r.weight)?,
        run_in_parallel: r.run_in_parallel,
        scan_raw_request: r.scan_raw_request,
        stream_policy: r.stream_policy,
        on_unreachable: on_fail(r.id, "on_unreachable", r.on_unreachable)?,
        on_error: on_fail(r.id, "on_error", r.on_error)?,
        timeout_ms: unsigned_opt(table, r.id, "timeout_ms", r.timeout_ms)?,
        num_retries: unsigned_opt(table, r.id, "num_retries", r.num_retries)?,
        in_spend: r.in_spend,
        logging_only: r.logging_only,
        owner_org: r.owner_org.map(org_id),
        status,
        version: version(table, r.id, r.version)?,
    })
}

async fn fetch_instances(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[Uuid],
) -> Result<Vec<GuardrailConfigRow>, SnapshotError> {
    let rows = sqlx::query_as!(
        InstanceRecord,
        "SELECT id, name, driver, group_name, modes, params, credential_id, default_on, enforced, \
         priority, weight, run_in_parallel, scan_raw_request, stream_policy, on_unreachable, \
         on_error, timeout_ms, num_retries, in_spend, logging_only, owner_org, status, version \
         FROM guardrail_configs \
         WHERE (owner_org IS NULL AND $1::boolean) OR owner_org = ANY($2) ORDER BY id",
        want_global,
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    rows.into_iter().map(instance_row).collect()
}

/// Each mount with the organization of the entity it is attached to; a model group or
/// deployment of no organization is gateway-wide. A mount whose entity is gone
/// has no organization and is left out.
async fn fetch_mounts(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[Uuid],
) -> Result<Vec<(Option<Uuid>, GuardrailMountRow)>, SnapshotError> {
    let rows = sqlx::query!(
        r#"SELECT scope_kind AS "scope_kind!", scope_id AS "scope_id!",
                  guardrail_id AS "guardrail_id!", scope_org
           FROM (
             SELECT m.scope_kind, m.scope_id, m.guardrail_id,
                    CASE m.scope_kind
                      WHEN 'org' THEN m.scope_id
                      WHEN 'team' THEN (SELECT t.org_id FROM teams t WHERE t.id = m.scope_id)
                      WHEN 'project' THEN (SELECT p.org_id FROM projects p WHERE p.id = m.scope_id)
                      WHEN 'key' THEN (SELECT k.org_id FROM api_keys k WHERE k.id = m.scope_id)
                      WHEN 'model_group' THEN
                        (SELECT g.owner_org FROM model_groups g WHERE g.id = m.scope_id)
                      WHEN 'deployment' THEN
                        (SELECT d.owner_org FROM deployments d WHERE d.id = m.scope_id)
                    END AS scope_org
             FROM guardrail_mounts m
           ) x
           WHERE scope_org = ANY($1)
              OR ($2::boolean AND scope_org IS NULL AND (
                    (scope_kind = 'model_group'
                       AND EXISTS (SELECT 1 FROM model_groups g WHERE g.id = scope_id))
                 OR (scope_kind = 'deployment'
                       AND EXISTS (SELECT 1 FROM deployments d WHERE d.id = scope_id))))
           ORDER BY scope_kind, scope_id, guardrail_id"#,
        org_ids,
        want_global
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    rows.into_iter()
        .map(|r| {
            let scope = mount_scope(r.guardrail_id, &r.scope_kind, r.scope_id)?;
            Ok((
                r.scope_org,
                GuardrailMountRow {
                    scope,
                    guardrail: guardrail_id(r.guardrail_id),
                },
            ))
        })
        .collect()
}

async fn fetch_consents(
    conn: &mut PgConnection,
    org_ids: &[Uuid],
) -> Result<Vec<(OrgId, GuardrailConsentRow)>, SnapshotError> {
    let rows = sqlx::query!(
        "SELECT org_id, target_id, data_categories FROM plugin_consents \
         WHERE target_kind = 'guardrail' AND org_id = ANY($1) ORDER BY org_id, target_id",
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    rows.into_iter()
        .map(|r| {
            let categories = r
                .data_categories
                .iter()
                .map(|name| {
                    DataCategory::from_str(name).map_err(|_| {
                        decode(
                            "plugin_consents",
                            from_uuid(r.target_id),
                            format!("data category {name}"),
                        )
                    })
                })
                .collect::<Result<BTreeSet<_>, _>>()?;
            Ok((
                org_id(r.org_id),
                GuardrailConsentRow {
                    guardrail: guardrail_id(r.target_id),
                    categories,
                },
            ))
        })
        .collect()
}

pub(crate) async fn fetch_guardrails(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[Uuid],
) -> Result<GuardrailRows, SnapshotError> {
    let mut out = GuardrailRows {
        global: GuardrailConfigs::default(),
        orgs: BTreeMap::new(),
    };
    for row in fetch_instances(conn, want_global, org_ids).await? {
        match row.owner_org {
            None => out.global.instances.push(row),
            Some(org) => out.orgs.entry(org).or_default().instances.push(row),
        }
    }
    for (scope_org, row) in fetch_mounts(conn, want_global, org_ids).await? {
        match scope_org {
            None => out.global.mounts.push(row),
            Some(org) => out.orgs.entry(org_id(org)).or_default().mounts.push(row),
        }
    }
    for (org, row) in fetch_consents(conn, org_ids).await? {
        out.orgs.entry(org).or_default().consents.push(row);
    }
    Ok(out)
}
