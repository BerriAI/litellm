//! Management reads and writes of the shadow evaluation jobs (design §8.24.7). A job is written
//! with its funnel rows and its hard budget accounts in one transaction, after the legs that
//! ended or ran out of budget were stopped so that their targets are free again.

use std::collections::BTreeMap;

use jiff::civil::Date;
use litellm_domain::ids::{ApiKeyId, ModelGroupId, OrgId, ShadowEvalJobId, UserId};
use litellm_domain::limits::account::{AccountKey, account_id};
use litellm_domain::limits::{BudgetPeriod, LimitScope, ScopeKind};
use litellm_domain::smart_routing::profile::{ReferenceRole, RouterKind, RouterProfileConfig};
use litellm_ports::jobs::{JobError, LeaderLease};
use litellm_ports::shadow_evals::{
    ActiveLeg, AttemptCell, JobVisibility, LegFunnel, LegOutcomes, LegRow, NewAttempt, NewJob,
    RouterFacts, ShadowEvalAdminRepo, ShadowEvalRunRepo, ShadowEvalStoreError, Target, TargetKind,
};
use litellm_ports::tenancy::AuditEntry;
use sqlx::PgPool;
use ulid::Ulid;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit_details};

const ACTIVE_LEG_INDEX: &str = "shadow_eval_jobs_one_active_leg";
const BUDGET_POLICY_VERSION: i64 = 1;

/// The jobs through the admin pool.
#[derive(Debug, Clone)]
pub struct PgShadowEvalAdminRepo {
    pool: PgPool,
}

impl PgShadowEvalAdminRepo {
    pub fn new(pools: &PgPools) -> PgShadowEvalAdminRepo {
        PgShadowEvalAdminRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> ShadowEvalStoreError {
    ShadowEvalStoreError::Db(error.to_string())
}

fn corrupt(column: &'static str) -> ShadowEvalStoreError {
    ShadowEvalStoreError::Corrupt(format!("column {column}"))
}

fn count(value: i64, column: &'static str) -> Result<u64, ShadowEvalStoreError> {
    u64::try_from(value).map_err(|_| corrupt(column))
}

fn org(id: Uuid) -> OrgId {
    OrgId::new(from_uuid(id))
}

/// The budget account of a leg: one `total` period, never reset.
fn leg_account(leg: ShadowEvalJobId) -> Uuid {
    Uuid::from_bytes(account_id(&AccountKey {
        scope: LimitScope::owner(ScopeKind::ShadowEvalJob, leg.to_string()),
        period: BudgetPeriod::Total,
        period_start: Date::constant(1970, 1, 1),
    }))
}

/// The active legs whose hard budget account has nothing left. The account names its leg by the
/// ULID text every scope id is written with, not by the UUID text of the job row.
async fn spent_legs(tx: &mut sqlx::PgConnection) -> Result<Vec<Uuid>, ShadowEvalStoreError> {
    let active =
        sqlx::query_scalar!(r#"SELECT id AS "id!" FROM shadow_eval_jobs WHERE stopped_at IS NULL"#)
            .fetch_all(&mut *tx)
            .await
            .map_err(db)?;
    let scopes: Vec<String> = active.iter().map(|id| from_uuid(*id).to_string()).collect();
    let spent = sqlx::query_scalar!(
        r#"SELECT scope_id AS "scope_id!" FROM budget_accounts
           WHERE scope_kind = 'shadow_eval_job' AND scope_id = ANY($1)
             AND hard_limit IS NOT NULL AND hard_limit - settled - reserved + adjustments <= 0"#,
        &scopes
    )
    .fetch_all(&mut *tx)
    .await
    .map_err(db)?;
    spent
        .iter()
        .map(|scope| {
            scope
                .parse::<Ulid>()
                .map(to_uuid)
                .map_err(|_| corrupt("budget_accounts.scope_id"))
        })
        .collect()
}

/// A router group that may be chosen for a name.
struct Candidate {
    id: Uuid,
    name: String,
    owner: Option<Uuid>,
    kind: String,
    config: serde_json::Value,
}

fn target_kind(name: &str) -> Result<TargetKind, ShadowEvalStoreError> {
    match name {
        "key" => Ok(TargetKind::Key),
        "team" => Ok(TargetKind::Team),
        "user" => Ok(TargetKind::User),
        _ => Err(corrupt("target_type")),
    }
}

impl ShadowEvalAdminRepo for PgShadowEvalAdminRepo {
    async fn routers(
        &self,
        scope: Option<OrgId>,
        names: &[String],
    ) -> Result<Vec<RouterFacts>, ShadowEvalStoreError> {
        let rows = sqlx::query!(
            r#"SELECT g.id AS "id!", g.name AS "name!", g.owner_org, rp.kind AS "kind!",
                      rp.config AS "config!"
               FROM model_groups g
               JOIN router_profiles rp ON rp.id = g.router_profile_id
               WHERE g.kind = 'smart_router' AND g.deleted_at IS NULL AND rp.deleted_at IS NULL
                 AND g.name = ANY($1) AND (g.owner_org IS NULL OR g.owner_org = $2)"#,
            names,
            scope.map(|o| to_uuid(o.ulid())),
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        // An organization's own group shadows the gateway-wide one of the same name.
        let mut chosen = BTreeMap::new();
        for row in rows {
            let keep = chosen
                .get(&row.name)
                .is_none_or(|held: &Candidate| held.owner.is_none());
            if keep {
                chosen.insert(
                    row.name.clone(),
                    Candidate {
                        id: row.id,
                        name: row.name,
                        owner: row.owner_org,
                        kind: row.kind,
                        config: row.config,
                    },
                );
            }
        }
        chosen
            .into_values()
            .map(|row| {
                let kind: RouterKind = row.kind.parse().map_err(|_| corrupt("kind"))?;
                let config = RouterProfileConfig::from_stored(kind, row.config)
                    .map_err(|_| corrupt("config"))?;
                Ok(RouterFacts {
                    id: ModelGroupId::new(from_uuid(row.id)),
                    name: row.name,
                    owner: row.owner.map(org),
                    tier_targets: config
                        .references()
                        .into_iter()
                        .filter(|reference| reference.role == ReferenceRole::Tier)
                        .map(|reference| reference.name)
                        .collect(),
                })
            })
            .collect()
    }

    async fn target_orgs(&self, target: Target) -> Result<Vec<OrgId>, ShadowEvalStoreError> {
        let id = to_uuid(target.id);
        let orgs: Vec<Uuid> = match target.kind {
            TargetKind::Key => {
                sqlx::query_scalar!(
                    r#"SELECT org_id AS "org_id!" FROM api_keys WHERE id = $1"#,
                    id
                )
                .fetch_all(&self.pool)
                .await
            }
            TargetKind::Team => {
                sqlx::query_scalar!(r#"SELECT org_id AS "org_id!" FROM teams WHERE id = $1"#, id)
                    .fetch_all(&self.pool)
                    .await
            }
            TargetKind::User => {
                sqlx::query_scalar!(
                    r#"SELECT DISTINCT org_id AS "org_id!" FROM memberships WHERE user_id = $1"#,
                    id
                )
                .fetch_all(&self.pool)
                .await
            }
        }
        .map_err(db)?;
        Ok(orgs.into_iter().map(org).collect())
    }

    async fn start(&self, audit: &AuditEntry, job: &NewJob) -> Result<(), ShadowEvalStoreError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let spent = spent_legs(&mut tx).await?;
        sqlx::query!(
            "UPDATE shadow_eval_jobs j SET stopped_at = now()
             WHERE j.stopped_at IS NULL AND (j.ends_at <= now() OR j.id = ANY($1))",
            &spent
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        let routers: Vec<Uuid> = job.routers.iter().map(|r| to_uuid(r.ulid())).collect();
        for leg in &job.legs {
            sqlx::query!(
                "INSERT INTO shadow_eval_jobs
                   (id, group_id, owner_org, target_type, target_id, router_group_ids, models,
                    direction, baseline_model, judge_model, shadow_percentage, max_budget,
                    created_by_user_id, ends_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13,
                         timestamptz 'epoch' + $14::bigint * interval '1 microsecond')",
                to_uuid(leg.id.ulid()),
                to_uuid(job.group_id),
                job.owner.map(|o| to_uuid(o.ulid())),
                leg.target.kind.name(),
                to_uuid(leg.target.id),
                &routers,
                &job.models,
                if job.reverse { "reverse" } else { "forward" },
                job.baseline_model,
                job.judge_model,
                job.shadow_percentage,
                job.max_budget,
                job.created_by.map(|u| to_uuid(u.ulid())),
                ts_to_micros(job.ends_at),
            )
            .execute(&mut *tx)
            .await
            .map_err(|error| match &error {
                sqlx::Error::Database(d) if d.constraint() == Some(ACTIVE_LEG_INDEX) => {
                    ShadowEvalStoreError::ActiveLeg
                }
                _ => db(error),
            })?;
            sqlx::query!(
                "INSERT INTO shadow_eval_funnel (job_id) VALUES ($1)",
                to_uuid(leg.id.ulid())
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?;
            sqlx::query!(
                "INSERT INTO budget_accounts
                   (id, scope_kind, scope_id, period_type, period_start, hard_limit, policy_version)
                 VALUES ($1, 'shadow_eval_job', $2, 'total', DATE '1970-01-01', $3, $4)
                 ON CONFLICT DO NOTHING",
                leg_account(leg.id),
                leg.id.to_string(),
                job.max_budget,
                BUDGET_POLICY_VERSION,
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        }
        write_audit_details(
            &mut tx,
            audit,
            Audited {
                action: "shadow_eval.start",
                target_kind: "shadow_eval",
                target_id: job.group_id.to_string(),
                org: job.owner,
                team: None,
            },
            &serde_json::json!({
                "legs": job.legs.len(),
                "direction": if job.reverse { "reverse" } else { "forward" },
            }),
        )
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)
    }

    async fn list(
        &self,
        visible: &JobVisibility,
        after: Option<Ulid>,
        limit: u32,
    ) -> Result<Vec<LegRow>, ShadowEvalStoreError> {
        let (all, orgs) = match visible {
            JobVisibility::All => (true, Vec::new()),
            JobVisibility::Orgs(orgs) => (false, orgs.iter().map(|o| to_uuid(o.ulid())).collect()),
        };
        let groups = sqlx::query_scalar!(
            r#"SELECT group_id AS "group_id!" FROM shadow_eval_jobs
               WHERE ($1 OR owner_org = ANY($2)) AND ($3::uuid IS NULL OR group_id > $3)
               GROUP BY group_id ORDER BY group_id LIMIT $4"#,
            all,
            &orgs,
            after.map(to_uuid),
            i64::from(limit),
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        self.legs(&groups).await
    }

    async fn get(&self, group_id: Ulid) -> Result<Vec<LegRow>, ShadowEvalStoreError> {
        self.legs(&[to_uuid(group_id)]).await
    }

    async fn judged_cells(&self, group_id: Ulid) -> Result<Vec<AttemptCell>, ShadowEvalStoreError> {
        let rows = sqlx::query!(
            r#"SELECT a.job_id AS "job_id!", a.tier, a.real_model, a.router_group_id,
                      count(*) AS "turns!",
                      count(*) FILTER (WHERE a.outcome = 'real') AS "real_wins!",
                      count(*) FILTER (WHERE a.outcome = 'shadow') AS "shadow_wins!",
                      count(*) FILTER (WHERE a.outcome = 'tie') AS "ties!",
                      COALESCE(sum(a.confidence), 0) AS "confidence_sum!",
                      count(a.confidence) AS "confidences!",
                      COALESCE(sum(a.real_cost + COALESCE(a.real_classifier_cost, 0))
                        FILTER (WHERE a.real_cost IS NOT NULL AND NOT a.real_cache_hit), 0) AS "real_spend!",
                      COALESCE(sum(a.shadow_cost + COALESCE(a.shadow_classifier_cost, 0))
                        FILTER (WHERE a.real_cost IS NOT NULL AND NOT a.real_cache_hit), 0) AS "shadow_spend!",
                      count(*) FILTER (WHERE a.real_cache_hit) AS "cache_hit_turns!",
                      count(*) FILTER (WHERE a.real_classifier_cost IS NULL) AS "unpriced_turns!"
               FROM shadow_eval_attempts a
               JOIN shadow_eval_jobs j ON j.id = a.job_id
               WHERE j.group_id = $1 AND a.outcome <> 'error'
               GROUP BY a.job_id, a.tier, a.real_model, a.router_group_id
               ORDER BY a.job_id, a.tier, a.real_model, a.router_group_id"#,
            to_uuid(group_id),
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|row| {
                Ok(AttemptCell {
                    leg: ShadowEvalJobId::new(from_uuid(row.job_id)),
                    tier: row.tier,
                    real_model: row.real_model,
                    router: row
                        .router_group_id
                        .map(|id| ModelGroupId::new(from_uuid(id))),
                    turns: count(row.turns, "turns")?,
                    real_wins: count(row.real_wins, "real_wins")?,
                    shadow_wins: count(row.shadow_wins, "shadow_wins")?,
                    ties: count(row.ties, "ties")?,
                    confidence_sum: row.confidence_sum,
                    confidences: count(row.confidences, "confidences")?,
                    real_spend: row.real_spend,
                    shadow_spend: row.shadow_spend,
                    cache_hit_turns: count(row.cache_hit_turns, "cache_hit_turns")?,
                    unpriced_turns: count(row.unpriced_turns, "unpriced_turns")?,
                })
            })
            .collect()
    }

    async fn last_error(&self, group_id: Ulid) -> Result<Option<String>, ShadowEvalStoreError> {
        let latest = sqlx::query_scalar!(
            r#"SELECT a.error FROM shadow_eval_attempts a
               JOIN shadow_eval_jobs j ON j.id = a.job_id
               WHERE j.group_id = $1 AND a.outcome = 'error'
               ORDER BY a.created_at DESC, a.id DESC LIMIT 1"#,
            to_uuid(group_id),
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        Ok(latest.flatten())
    }

    async fn target_names(
        &self,
        group_id: Ulid,
    ) -> Result<Vec<(ShadowEvalJobId, String)>, ShadowEvalStoreError> {
        let rows = sqlx::query!(
            r#"SELECT j.id AS "id!", COALESCE(k.name, t.name, u.email) AS "name!"
               FROM shadow_eval_jobs j
               LEFT JOIN api_keys k ON j.target_type = 'key' AND k.id = j.target_id AND k.deleted_at IS NULL
               LEFT JOIN teams t ON j.target_type = 'team' AND t.id = j.target_id AND t.deleted_at IS NULL
               LEFT JOIN users u ON j.target_type = 'user' AND u.id = j.target_id AND u.deleted_at IS NULL
               WHERE j.group_id = $1 AND COALESCE(k.name, t.name, u.email) IS NOT NULL
               ORDER BY j.id"#,
            to_uuid(group_id),
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        Ok(rows
            .into_iter()
            .map(|row| (ShadowEvalJobId::new(from_uuid(row.id)), row.name))
            .collect())
    }

    async fn stop(
        &self,
        audit: &AuditEntry,
        group_id: Ulid,
        by: Option<UserId>,
    ) -> Result<u64, ShadowEvalStoreError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let stopped = sqlx::query!(
            "UPDATE shadow_eval_jobs SET stopped_at = now(), stopped_by_user_id = $2
             WHERE group_id = $1 AND stopped_at IS NULL",
            to_uuid(group_id),
            by.map(|u| to_uuid(u.ulid())),
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?
        .rows_affected();
        let owner = sqlx::query_scalar!(
            "SELECT owner_org FROM shadow_eval_jobs WHERE group_id = $1 LIMIT 1",
            to_uuid(group_id)
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .flatten();
        write_audit_details(
            &mut tx,
            audit,
            Audited {
                action: "shadow_eval.stop",
                target_kind: "shadow_eval",
                target_id: group_id.to_string(),
                org: owner.map(org),
                team: None,
            },
            &serde_json::json!({ "stopped_legs": stopped }),
        )
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(stopped)
    }
}

impl PgShadowEvalAdminRepo {
    async fn legs(&self, groups: &[Uuid]) -> Result<Vec<LegRow>, ShadowEvalStoreError> {
        let rows = sqlx::query!(
            r#"SELECT j.id AS "id!", j.group_id AS "group_id!", j.owner_org, j.target_type AS "target_type!",
                      j.target_id AS "target_id!", j.router_group_ids AS "routers!", j.models AS "models!",
                      j.direction AS "direction!", j.baseline_model, j.judge_model AS "judge_model!",
                      j.shadow_percentage AS "percentage!", j.max_budget,
                      (extract(epoch from j.created_at) * 1000000)::bigint AS "created!",
                      (extract(epoch from j.ends_at) * 1000000)::bigint AS "ends!",
                      (extract(epoch from j.stopped_at) * 1000000)::bigint AS stopped,
                      COALESCE(f.not_sampled, 0) AS "not_sampled!", COALESCE(f.unjudgeable, 0) AS "unjudgeable!",
                      COALESCE(f.shed, 0) AS "shed!", COALESCE(f.withheld, 0) AS "withheld!",
                      COALESCE(a.n_real, 0)::bigint AS "real!", COALESCE(a.n_shadow, 0)::bigint AS "shadow!",
                      COALESCE(a.n_tie, 0)::bigint AS "tie!", COALESCE(a.n_error, 0)::bigint AS "error!",
                      COALESCE(a.judge_cost, 0) AS "judge_cost!", COALESCE(a.shadow_cost, 0) AS "shadow_cost!"
               FROM shadow_eval_jobs j
               LEFT JOIN shadow_eval_funnel f ON f.job_id = j.id
               LEFT JOIN LATERAL (
                 SELECT count(*) FILTER (WHERE outcome = 'real') AS n_real,
                        count(*) FILTER (WHERE outcome = 'shadow') AS n_shadow,
                        count(*) FILTER (WHERE outcome = 'tie') AS n_tie,
                        count(*) FILTER (WHERE outcome = 'error') AS n_error,
                        sum(judge_cost) AS judge_cost, sum(shadow_cost) AS shadow_cost
                 FROM shadow_eval_attempts WHERE job_id = j.id) a ON true
               WHERE j.group_id = ANY($1)
               ORDER BY j.group_id, j.id"#,
            groups,
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|row| {
                let seconds = |micros: i64| ts_from_micros(micros).map_err(db);
                Ok(LegRow {
                    id: ShadowEvalJobId::new(from_uuid(row.id)),
                    group_id: from_uuid(row.group_id),
                    owner: row.owner_org.map(org),
                    target: Target {
                        kind: target_kind(&row.target_type)?,
                        id: from_uuid(row.target_id),
                    },
                    routers: row
                        .routers
                        .into_iter()
                        .map(|id| ModelGroupId::new(from_uuid(id)))
                        .collect(),
                    models: row.models,
                    reverse: row.direction == "reverse",
                    baseline_model: row.baseline_model,
                    judge_model: row.judge_model,
                    shadow_percentage: row.percentage,
                    max_budget: row.max_budget,
                    created_at: seconds(row.created)?,
                    ends_at: seconds(row.ends)?,
                    stopped_at: row.stopped.map(seconds).transpose()?,
                    funnel: LegFunnel {
                        not_sampled: count(row.not_sampled, "not_sampled")?,
                        unjudgeable: count(row.unjudgeable, "unjudgeable")?,
                        shed: count(row.shed, "shed")?,
                        withheld: count(row.withheld, "withheld")?,
                    },
                    outcomes: LegOutcomes {
                        real: count(row.real, "real")?,
                        shadow: count(row.shadow, "shadow")?,
                        tie: count(row.tie, "tie")?,
                        error: count(row.error, "error")?,
                        judge_cost: row.judge_cost,
                        shadow_cost: row.shadow_cost,
                    },
                })
            })
            .collect()
    }
}

/// The runtime of the jobs through the admin pool; the leader's close runs on the jobs pool.
#[derive(Debug, Clone)]
pub struct PgShadowEvalRunRepo {
    pool: PgPool,
    jobs: PgPool,
}

impl PgShadowEvalRunRepo {
    pub fn new(pools: &PgPools) -> PgShadowEvalRunRepo {
        PgShadowEvalRunRepo {
            pool: pools.admin().clone(),
            jobs: pools.jobs().clone(),
        }
    }
}

fn fenced(error: JobError) -> ShadowEvalStoreError {
    match error {
        JobError::Fenced { mine, current } => ShadowEvalStoreError::Fenced { mine, current },
        other => db(other),
    }
}

fn counter(value: u64) -> Result<i64, ShadowEvalStoreError> {
    i64::try_from(value).map_err(|_| corrupt("funnel"))
}

impl ShadowEvalRunRepo for PgShadowEvalRunRepo {
    async fn key_allowed_models(
        &self,
        key: ApiKeyId,
    ) -> Result<Option<Vec<String>>, ShadowEvalStoreError> {
        sqlx::query_scalar!(
            r#"SELECT allowed_models AS "allowed_models!" FROM api_keys
               WHERE id = $1 AND deleted_at IS NULL"#,
            to_uuid(key.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)
    }

    async fn active_legs(&self) -> Result<Vec<ActiveLeg>, ShadowEvalStoreError> {
        let rows = sqlx::query!(
            r#"SELECT j.id AS "id!", j.target_type AS "target_type!", j.target_id AS "target_id!",
                      j.router_group_ids AS "routers!", j.models AS "models!",
                      j.direction AS "direction!", j.baseline_model, j.judge_model AS "judge_model!",
                      j.shadow_percentage AS "percentage!", j.max_budget AS "max_budget!"
               FROM shadow_eval_jobs j
               WHERE j.stopped_at IS NULL AND j.ends_at > now() AND j.max_budget IS NOT NULL
                 AND (SELECT count(*) FROM shadow_eval_attempts a WHERE a.job_id = j.id) < j.max_turns"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|row| {
                Ok(ActiveLeg {
                    id: ShadowEvalJobId::new(from_uuid(row.id)),
                    target: Target {
                        kind: target_kind(&row.target_type)?,
                        id: from_uuid(row.target_id),
                    },
                    routers: row
                        .routers
                        .into_iter()
                        .map(|id| ModelGroupId::new(from_uuid(id)))
                        .collect(),
                    models: row.models,
                    reverse: row.direction == "reverse",
                    baseline_model: row.baseline_model,
                    judge_model: row.judge_model,
                    shadow_percentage: row.percentage,
                    max_budget: row.max_budget,
                })
            })
            .collect()
    }

    async fn attempt_recorded(
        &self,
        leg: ShadowEvalJobId,
        request: Ulid,
        router: ModelGroupId,
    ) -> Result<bool, ShadowEvalStoreError> {
        sqlx::query_scalar!(
            r#"SELECT EXISTS (SELECT 1 FROM shadow_eval_attempts
                              WHERE job_id = $1 AND request_id = $2 AND router_group_id = $3) AS "recorded!""#,
            to_uuid(leg.ulid()),
            to_uuid(request),
            to_uuid(router.ulid()),
        )
        .fetch_one(&self.pool)
        .await
        .map_err(db)
    }

    async fn record_attempt(&self, attempt: &NewAttempt) -> Result<bool, ShadowEvalStoreError> {
        let inserted = sqlx::query!(
            "INSERT INTO shadow_eval_attempts
               (id, job_id, request_id, outcome, router_group_id, tier, real_model, shadow_model,
                confidence, judge_cost, shadow_cost, real_cost, real_classifier_cost,
                shadow_classifier_cost, real_cache_hit, error)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16)
             ON CONFLICT (job_id, request_id, router_group_id) DO NOTHING",
            to_uuid(Ulid::new()),
            to_uuid(attempt.leg.ulid()),
            to_uuid(attempt.request),
            attempt.outcome.name(),
            to_uuid(attempt.router.ulid()),
            attempt.tier,
            attempt.real_model,
            attempt.shadow_model,
            attempt.confidence,
            attempt.judge_cost,
            attempt.shadow_cost,
            attempt.real_cost,
            attempt.real_classifier_cost,
            attempt.shadow_classifier_cost,
            attempt.real_cache_hit,
            attempt.error,
        )
        .execute(&self.pool)
        .await
        .map_err(db)?
        .rows_affected();
        Ok(inserted == 1)
    }

    async fn add_funnel(
        &self,
        deltas: &[(ShadowEvalJobId, LegFunnel)],
    ) -> Result<(), ShadowEvalStoreError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        for (leg, delta) in deltas {
            sqlx::query!(
                "UPDATE shadow_eval_funnel
                 SET not_sampled = not_sampled + $2, unjudgeable = unjudgeable + $3,
                     shed = shed + $4, withheld = withheld + $5
                 WHERE job_id = $1",
                to_uuid(leg.ulid()),
                counter(delta.not_sampled)?,
                counter(delta.unjudgeable)?,
                counter(delta.shed)?,
                counter(delta.withheld)?,
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        }
        tx.commit().await.map_err(db)
    }

    async fn close_due(
        &self,
        lease: &LeaderLease,
    ) -> Result<Vec<ShadowEvalJobId>, ShadowEvalStoreError> {
        let mut tx = self.jobs.begin().await.map_err(db)?;
        crate::jobs::fence(&mut tx, lease).await.map_err(fenced)?;
        let spent = spent_legs(&mut tx).await?;
        let closed = sqlx::query_scalar!(
            r#"UPDATE shadow_eval_jobs j SET stopped_at = now()
               WHERE j.stopped_at IS NULL
                 AND (j.ends_at <= now()
                      OR (SELECT count(*) FROM shadow_eval_attempts a WHERE a.job_id = j.id) >= j.max_turns
                      OR j.id = ANY($1))
               RETURNING j.id AS "id!""#,
            &spent
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(closed
            .into_iter()
            .map(|id| ShadowEvalJobId::new(from_uuid(id)))
            .collect())
    }
}
