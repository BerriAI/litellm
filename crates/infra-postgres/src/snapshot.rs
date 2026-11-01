//! Consistent configuration snapshots (design §8.12, ADR-006).
//!
//! Every `load_*` reads the revision vector and the entities inside one
//! `REPEATABLE READ READ ONLY` transaction, so the vector describes exactly the data returned.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Display;

use litellm_domain::credential::CredentialKind;
use litellm_domain::ids::{
    CatalogVersionId, CredentialId, DeploymentId, ModelGroupId, OrgId, TeamId, UserId,
};
use litellm_domain::limits::LimitPolicy;
use litellm_ports::catalog::{CatalogOrigin, CatalogVersionMeta, DocKind};
use litellm_ports::config::{
    ConfigScope, ConfigSnapshotData, CredentialRow, DeploymentRow, GlobalConfig, ModelGroupRow,
    OrgConfig, OrgRow, PartialSnapshotData, RevisionVector, SnapshotError, SnapshotSource, TeamRow,
};
use litellm_ports::secrets::{KekId, KekState, RewrapPhase, SealedRecord};
use litellm_util::secret::SecretValue;
use sqlx::{PgConnection, PgPool, Postgres, Transaction};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid};
use crate::listener::PgConfigSubscription;
use crate::pools::PgPools;
use crate::revision;

/// Reads configuration through the admin pool and listens on a dedicated direct connection.
#[derive(Debug, Clone)]
pub struct PgSnapshotSource {
    pool: PgPool,
    listen_url: SecretValue,
    application_name: String,
}

impl PgSnapshotSource {
    /// Performs no I/O; `application_name` names the `LISTEN` connection.
    pub fn new(
        pools: &PgPools,
        listen_url: SecretValue,
        application_name: String,
    ) -> PgSnapshotSource {
        PgSnapshotSource {
            pool: pools.admin().clone(),
            listen_url,
            application_name,
        }
    }

    async fn begin(&self) -> Result<Transaction<'static, Postgres>, SnapshotError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query!("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        Ok(tx)
    }
}

impl SnapshotSource for PgSnapshotSource {
    type Subscription = PgConfigSubscription;

    async fn subscribe(&self) -> Result<PgConfigSubscription, SnapshotError> {
        PgConfigSubscription::connect(&self.listen_url, &self.application_name).await
    }

    async fn load_full(&self) -> Result<ConfigSnapshotData, SnapshotError> {
        let mut tx = self.begin().await?;
        let revisions = read_revisions(&mut tx).await?;
        let live = sqlx::query_scalar!("SELECT id FROM organizations WHERE deleted_at IS NULL")
            .fetch_all(&mut *tx)
            .await
            .map_err(db)?;
        let ids: Vec<OrgId> = live.into_iter().map(org_id).collect();
        let loaded = load_entities(&mut tx, true, &ids).await?;
        tx.commit().await.map_err(db)?;
        let global = loaded.global.ok_or_else(|| {
            SnapshotError::Db("global configuration missing from a full load".to_owned())
        })?;
        let orgs = loaded
            .orgs
            .into_iter()
            .filter_map(|(id, config)| config.map(|c| (id, c)))
            .collect();
        Ok(ConfigSnapshotData {
            revisions,
            global,
            orgs,
        })
    }

    async fn load_scopes(
        &self,
        scopes: &BTreeSet<ConfigScope>,
    ) -> Result<PartialSnapshotData, SnapshotError> {
        let want_global = scopes.contains(&ConfigScope::Global);
        let ids: Vec<OrgId> = scopes
            .iter()
            .filter_map(|s| match s {
                ConfigScope::Org(id) => Some(*id),
                ConfigScope::Global => None,
            })
            .collect();
        let mut tx = self.begin().await?;
        let revisions = read_revisions(&mut tx).await?;
        let loaded = load_entities(&mut tx, want_global, &ids).await?;
        tx.commit().await.map_err(db)?;
        Ok(PartialSnapshotData {
            revisions,
            global: loaded.global,
            orgs: loaded.orgs,
        })
    }

    async fn read_revisions(&self) -> Result<RevisionVector, SnapshotError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        revision::read_all(&mut conn).await.map_err(db)
    }
}

fn db(error: impl Display) -> SnapshotError {
    SnapshotError::Db(error.to_string())
}

fn decode(table: &'static str, id: impl Display, reason: impl Display) -> SnapshotError {
    SnapshotError::Decode {
        table,
        id: id.to_string(),
        reason: reason.to_string(),
    }
}

fn org_id(id: Uuid) -> OrgId {
    OrgId::new(from_uuid(id))
}

fn version(table: &'static str, id: Uuid, value: i64) -> Result<u64, SnapshotError> {
    u64::try_from(value).map_err(|_| decode(table, from_uuid(id), format!("version {value}")))
}

fn policy(
    table: &'static str,
    id: Uuid,
    value: Option<serde_json::Value>,
) -> Result<Option<LimitPolicy>, SnapshotError> {
    value
        .map(serde_json::from_value::<LimitPolicy>)
        .transpose()
        .map_err(|e| decode(table, from_uuid(id), format!("limit_policy: {e}")))
}

async fn read_revisions(conn: &mut PgConnection) -> Result<RevisionVector, SnapshotError> {
    revision::read_all(conn).await.map_err(db)
}

struct Loaded {
    global: Option<GlobalConfig>,
    orgs: BTreeMap<OrgId, Option<OrgConfig>>,
}

/// Splits rows into gateway-wide ones and per-organization groups.
fn partition<T>(
    rows: Vec<T>,
    owner: impl Fn(&T) -> Option<OrgId>,
) -> (Vec<T>, BTreeMap<OrgId, Vec<T>>) {
    let mut global = Vec::new();
    let mut by_org: BTreeMap<OrgId, Vec<T>> = BTreeMap::new();
    for row in rows {
        match owner(&row) {
            None => global.push(row),
            Some(id) => by_org.entry(id).or_default().push(row),
        }
    }
    (global, by_org)
}

async fn load_entities(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[OrgId],
) -> Result<Loaded, SnapshotError> {
    let uuids: Vec<Uuid> = org_ids.iter().map(|o| to_uuid(o.ulid())).collect();
    let orgs = fetch_orgs(conn, &uuids).await?;
    let mut teams = fetch_teams(conn, &uuids).await?;
    let (g_groups, mut o_groups) = partition(fetch_groups(conn, want_global, &uuids).await?, |r| {
        r.owner_org
    });
    let (g_deps, mut o_deps) =
        partition(fetch_deployments(conn, want_global, &uuids).await?, |r| {
            r.owner_org
        });
    let (g_creds, mut o_creds) =
        partition(fetch_credentials(conn, want_global, &uuids).await?, |r| {
            r.owner_org
        });
    let global = if want_global {
        Some(GlobalConfig {
            model_groups: g_groups,
            deployments: g_deps,
            credentials: g_creds,
            active_catalog: fetch_active_catalog(conn).await?,
            kek: fetch_kek(conn).await?,
        })
    } else {
        None
    };
    let mut out = BTreeMap::new();
    for id in org_ids {
        let config = orgs.get(id).map(|org| OrgConfig {
            org: org.clone(),
            teams: teams.remove(id).unwrap_or_default(),
            model_groups: o_groups.remove(id).unwrap_or_default(),
            deployments: o_deps.remove(id).unwrap_or_default(),
            credentials: o_creds.remove(id).unwrap_or_default(),
        });
        out.insert(*id, config);
    }
    Ok(Loaded { global, orgs: out })
}

async fn fetch_orgs(
    conn: &mut PgConnection,
    ids: &[Uuid],
) -> Result<BTreeMap<OrgId, OrgRow>, SnapshotError> {
    let rows = sqlx::query!(
        "SELECT id, name, limit_policy, version FROM organizations \
         WHERE deleted_at IS NULL AND id = ANY($1) ORDER BY id",
        ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    let mut out = BTreeMap::new();
    for r in rows {
        let row = OrgRow {
            id: org_id(r.id),
            name: r.name,
            limit_policy: policy("organizations", r.id, r.limit_policy)?,
            version: version("organizations", r.id, r.version)?,
        };
        out.insert(row.id, row);
    }
    Ok(out)
}

async fn fetch_teams(
    conn: &mut PgConnection,
    org_ids: &[Uuid],
) -> Result<BTreeMap<OrgId, Vec<TeamRow>>, SnapshotError> {
    let rows = sqlx::query!(
        "SELECT id, org_id, name, limit_policy, version FROM teams \
         WHERE org_id = ANY($1) AND deleted_at IS NULL ORDER BY id",
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    let mut out: BTreeMap<OrgId, Vec<TeamRow>> = BTreeMap::new();
    for r in rows {
        let org = org_id(r.org_id);
        out.entry(org).or_default().push(TeamRow {
            id: TeamId::new(from_uuid(r.id)),
            org_id: org,
            name: r.name,
            limit_policy: policy("teams", r.id, r.limit_policy)?,
            version: version("teams", r.id, r.version)?,
        });
    }
    Ok(out)
}

async fn fetch_groups(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[Uuid],
) -> Result<Vec<ModelGroupRow>, SnapshotError> {
    let rows = sqlx::query!(
        "SELECT id, owner_org, name, version FROM model_groups \
         WHERE (owner_org IS NULL AND $1::boolean) OR owner_org = ANY($2) ORDER BY id",
        want_global,
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    rows.into_iter()
        .map(|r| {
            Ok(ModelGroupRow {
                id: ModelGroupId::new(from_uuid(r.id)),
                owner_org: r.owner_org.map(org_id),
                name: r.name,
                version: version("model_groups", r.id, r.version)?,
            })
        })
        .collect()
}

async fn fetch_deployments(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[Uuid],
) -> Result<Vec<DeploymentRow>, SnapshotError> {
    let rows = sqlx::query!(
        "SELECT id, model_group_id, owner_org, provider, endpoint, credential_id, admin_state, \
         version FROM deployments \
         WHERE (owner_org IS NULL AND $1::boolean) OR owner_org = ANY($2) ORDER BY id",
        want_global,
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    rows.into_iter()
        .map(|r| {
            let enabled = match r.admin_state.as_str() {
                "enabled" => true,
                "disabled" => false,
                other => {
                    return Err(decode(
                        "deployments",
                        from_uuid(r.id),
                        format!("admin_state `{other}`"),
                    ));
                }
            };
            Ok(DeploymentRow {
                id: DeploymentId::new(from_uuid(r.id)),
                model_group_id: ModelGroupId::new(from_uuid(r.model_group_id)),
                owner_org: r.owner_org.map(org_id),
                provider: r.provider,
                endpoint: r.endpoint,
                credential_id: r.credential_id.map(|c| CredentialId::new(from_uuid(c))),
                enabled,
                version: version("deployments", r.id, r.version)?,
            })
        })
        .collect()
}

async fn fetch_credentials(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[Uuid],
) -> Result<Vec<CredentialRow>, SnapshotError> {
    let rows = sqlx::query!(
        "SELECT id, owner_org, owner_user_id, name, credential_kind, allowed_provider, \
         allowed_origins, ciphertext, wrapped_dek, kek_id, version FROM credentials \
         WHERE (owner_org IS NULL AND $1::boolean) OR owner_org = ANY($2) ORDER BY id",
        want_global,
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    rows.into_iter()
        .map(|r| {
            let kind = r
                .credential_kind
                .parse::<CredentialKind>()
                .map_err(|e| decode("credentials", from_uuid(r.id), e))?;
            Ok(CredentialRow {
                id: CredentialId::new(from_uuid(r.id)),
                owner_org: r.owner_org.map(org_id),
                owner_user_id: r.owner_user_id.map(|u| UserId::new(from_uuid(u))),
                name: r.name,
                kind,
                allowed_provider: r.allowed_provider,
                allowed_origins: r.allowed_origins,
                sealed: SealedRecord {
                    kek_id: KekId(r.kek_id),
                    wrapped_dek: r.wrapped_dek,
                    ciphertext: r.ciphertext,
                },
                version: version("credentials", r.id, r.version)?,
            })
        })
        .collect()
}

async fn fetch_active_catalog(
    conn: &mut PgConnection,
) -> Result<Option<CatalogVersionMeta>, SnapshotError> {
    let row = sqlx::query!(
        "SELECT id, content_sha256, entry_count, source, source_url FROM catalog_versions \
         WHERE is_active AND doc_kind = 'price_catalog'"
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?;
    row.map(|r| {
        let source = match (r.source.as_str(), r.source_url) {
            ("embedded", None) => CatalogOrigin::Embedded,
            ("remote", Some(url)) => CatalogOrigin::Remote { url },
            (other, _) => {
                return Err(decode(
                    "catalog_versions",
                    from_uuid(r.id),
                    format!("source `{other}`"),
                ));
            }
        };
        let entry_count = u32::try_from(r.entry_count).map_err(|_| {
            decode(
                "catalog_versions",
                from_uuid(r.id),
                format!("entry_count {}", r.entry_count),
            )
        })?;
        Ok(CatalogVersionMeta {
            id: CatalogVersionId::new(from_uuid(r.id)),
            doc_kind: DocKind::PriceCatalog,
            content_sha256: r.content_sha256,
            entry_count,
            source,
        })
    })
    .transpose()
}

async fn fetch_kek(conn: &mut PgConnection) -> Result<Option<KekState>, SnapshotError> {
    let row =
        sqlx::query!("SELECT active_kek_id, target_kek_id, phase FROM kek_state WHERE id = 1")
            .fetch_optional(conn)
            .await
            .map_err(db)?;
    row.map(|r| {
        let phase = match r.phase.as_str() {
            "idle" => RewrapPhase::Idle,
            "waiting_for_instances" => RewrapPhase::WaitingForInstances,
            "rewrapping" => RewrapPhase::Rewrapping,
            other => return Err(decode("kek_state", 1, format!("phase `{other}`"))),
        };
        Ok(KekState {
            active: KekId(r.active_kek_id),
            target: r.target_kek_id.map(KekId),
            phase,
        })
    })
    .transpose()
}
