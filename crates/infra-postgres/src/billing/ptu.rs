//! Reads and the failure alert of the PTU fixed-cost accrual job (design §8.16, A.3.10 #8; D30).
//! The accrual itself is `BillingRepo::accrue`.

use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{CatalogVersionId, DeploymentId, EventId, ModelGroupId, OrgId, TeamId};
use litellm_domain::limits::LimitPolicy;
use litellm_ports::billing::{
    FailedPtuAccrual, PtuDeployment, PtuInventory, PtuRepo, SystemTeam, SystemTeamRepo,
};
use litellm_ports::jobs::{JobError, LeaderLease};
use tracing::Instrument;
use tracing::field::Empty;
use uuid::Uuid;

use super::{PgBillingRepo, Statements};
use crate::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::jobs::fence;

fn db(e: impl std::fmt::Display) -> JobError {
    JobError::Db(e.to_string())
}

fn policy(value: Option<serde_json::Value>) -> Result<Option<LimitPolicy>, JobError> {
    value.map(serde_json::from_value).transpose().map_err(db)
}

fn version(v: i64) -> Result<u64, JobError> {
    u64::try_from(v).map_err(db)
}

type StoredOwner = (Uuid, i64, Option<serde_json::Value>);

/// The system team of the `(id, version, limit_policy)` columns of its team and organization.
fn system_team(team: StoredOwner, org: StoredOwner) -> Result<SystemTeam, JobError> {
    Ok(SystemTeam {
        org: OrgId::new(from_uuid(org.0)),
        org_policy: policy(org.2)?,
        org_version: version(org.1)?,
        team: TeamId::new(from_uuid(team.0)),
        team_policy: policy(team.2)?,
        team_version: version(team.1)?,
    })
}

impl SystemTeamRepo for PgBillingRepo {
    async fn system_team(&self, owner: Option<OrgId>) -> Result<Option<SystemTeam>, JobError> {
        let row = sqlx::query!(
            r#"SELECT t.id AS team_id, t.limit_policy AS team_policy, t.version AS team_version,
                      o.id AS org_id, o.limit_policy AS org_policy, o.version AS org_version
                 FROM teams t JOIN organizations o ON o.id = t.org_id
                WHERE t.is_system AND t.deleted_at IS NULL AND o.deleted_at IS NULL
                  AND CASE WHEN $1::uuid IS NULL THEN o.is_system ELSE o.id = $1 END
                ORDER BY t.id LIMIT 1"#,
            owner.map(|owner| to_uuid(owner.ulid()))
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(|r| {
            system_team(
                (r.team_id, r.team_version, r.team_policy),
                (r.org_id, r.org_version, r.org_policy),
            )
        })
        .transpose()
    }
}

impl PtuRepo for PgBillingRepo {
    async fn ptu_inventory(
        &self,
        created_before: jiff::Timestamp,
    ) -> Result<PtuInventory, JobError> {
        let price = sqlx::query!(
            r#"SELECT (SELECT id FROM catalog_versions
                        WHERE doc_kind = 'price_catalog' AND is_active) AS "catalog?",
                      (SELECT max(revision) FROM price_override_versions) AS "overrides?""#
        )
        .fetch_one(&self.pool)
        .await
        .map_err(db)?;
        let price_version = match (price.catalog, price.overrides) {
            (Some(catalog), Some(overrides)) => Some(PriceVersion {
                catalog: CatalogVersionId::new(from_uuid(catalog)),
                overrides: OverridesRevision(version(overrides)?),
            }),
            _ => None,
        };
        // The system team of the owner: `org-system` of a private deployment's organization,
        // `platform-system` of the system organization for a gateway-wide one (both live).
        let rows = sqlx::query!(
            r#"SELECT d.id, d.model_group_id, d.provider,
                      (extract(epoch from d.created_at) * 1000000)::bigint AS "created_us!",
                      d.admin_state = 'enabled' AS "enabled!",
                      d.ptu_count AS "ptu_count!", d.cost_per_ptu_per_hour AS "cost!",
                      s.team_id AS "team_id?", s.team_policy, s.team_version AS "team_version?",
                      s.org_id AS "org_id?", s.org_policy, s.org_version AS "org_version?"
                 FROM deployments d
                 LEFT JOIN LATERAL (
                   SELECT t.id AS team_id, t.limit_policy AS team_policy,
                          t.version AS team_version, o.id AS org_id,
                          o.limit_policy AS org_policy, o.version AS org_version
                     FROM teams t JOIN organizations o ON o.id = t.org_id
                    WHERE t.is_system AND t.deleted_at IS NULL AND o.deleted_at IS NULL
                      AND CASE WHEN d.owner_org IS NULL THEN o.is_system
                               ELSE o.id = d.owner_org END
                    ORDER BY t.id LIMIT 1) s ON true
                WHERE d.deleted_at IS NULL AND d.ptu_count IS NOT NULL
                  AND d.cost_per_ptu_per_hour IS NOT NULL
                  AND d.created_at < timestamptz 'epoch' + $1::bigint * interval '1 microsecond'
                ORDER BY d.id"#,
            ts_to_micros(created_before)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        let mut deployments = Vec::with_capacity(rows.len());
        for r in rows {
            let system_team = match (r.team_id, r.team_version, r.org_id, r.org_version) {
                (Some(team), Some(team_version), Some(org), Some(org_version)) => {
                    Some(system_team(
                        (team, team_version, r.team_policy),
                        (org, org_version, r.org_policy),
                    )?)
                }
                _ => None,
            };
            deployments.push(PtuDeployment {
                id: DeploymentId::new(from_uuid(r.id)),
                model_group: ModelGroupId::new(from_uuid(r.model_group_id)),
                provider: r.provider,
                created_at: ts_from_micros(r.created_us).map_err(db)?,
                enabled: r.enabled,
                ptu_count: u32::try_from(r.ptu_count).map_err(db)?,
                cost_per_ptu_per_hour: r.cost,
                system_team,
            });
        }
        Ok(PtuInventory {
            price_version,
            deployments,
        })
    }

    /// `BEGIN` + fence + one outbox insert (3 statements, no account lock), recorded on the
    /// `billing.ptu_failure_txn` span.
    async fn report_failed_ptu(
        &self,
        lease: &LeaderLease,
        event: EventId,
        failed: &[FailedPtuAccrual],
    ) -> Result<(), JobError> {
        let span = tracing::info_span!(
            "billing.ptu_failure_txn",
            db.statements = Empty,
            db.statements_after_lock = Empty,
            db.lock_held_us = Empty
        );
        let mut n = Statements::default();
        let result = report(&self.pool, lease, event, failed, &mut n)
            .instrument(span.clone())
            .await;
        n.record(&span);
        result
    }
}

async fn report(
    pool: &sqlx::PgPool,
    lease: &LeaderLease,
    event: EventId,
    failed: &[FailedPtuAccrual],
    n: &mut Statements,
) -> Result<(), JobError> {
    let deployments: Vec<String> = failed.iter().map(|f| f.deployment.to_string()).collect();
    let providers: Vec<String> = failed.iter().map(|f| f.provider.clone()).collect();
    let days: Vec<String> = failed.iter().map(|f| f.day.to_string()).collect();
    let reasons: Vec<String> = failed.iter().map(|f| f.reason.clone()).collect();
    n.sent();
    let mut tx = pool.begin().await.map_err(db)?;
    n.sent();
    fence(&mut tx, lease).await?;
    n.sent();
    // One alert per reason and UTC hour (design alert table, failed_tracking_spend): the oldest
    // failed day's age is measured from its UTC start to the database clock.
    sqlx::query!(
        r#"INSERT INTO event_outbox (event_id, kind, metadata, dedup_key)
           SELECT $1, 'failed_tracking_spend',
                  jsonb_build_object(
                    'reason', 'ptu_accrual',
                    'affected', cardinality($2::text[]),
                    'oldest_age_s',
                    floor(extract(epoch FROM now()
                      - (SELECT min(d::date) FROM unnest($4::text[]) AS d)::timestamp
                        AT TIME ZONE 'UTC'))::bigint,
                    'providers',
                    (SELECT to_jsonb(array_agg(DISTINCT p ORDER BY p)) FROM unnest($3::text[]) AS p),
                    'failures',
                    (SELECT jsonb_agg(jsonb_build_object('deployment', f.deployment,
                                                         'provider', f.provider, 'day', f.day,
                                                         'error', f.error) ORDER BY f.ord)
                       FROM unnest($2::text[], $3::text[], $4::text[], $5::text[])
                            WITH ORDINALITY AS f(deployment, provider, day, error, ord))),
                  'failed_tracking_spend:ptu_accrual:'
                    || to_char(now() AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24')
           ON CONFLICT (dedup_key) WHERE dedup_key IS NOT NULL DO NOTHING"#,
        to_uuid(event.ulid()),
        &deployments,
        &providers,
        &days,
        &reasons
    )
    .execute(&mut *tx)
    .await
    .map_err(db)?;
    tx.commit().await.map_err(db)
}
