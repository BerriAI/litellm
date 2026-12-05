//! Price backfill (plan Task 27, design §8.4.2.3, D37): a call that settled `price_missing` gets a
//! `spend_adjustment` event once an override prices its model, without rewriting the original.
//! Every case settles its unpriced call through the P2 ledger first and makes it a legacy
//! zero-settled event (ruling 41: only those are backfilled, never one settled at its reservation).

use std::collections::BTreeSet;
use std::num::NonZeroU32;
use std::time::Duration;

use litellm_app::UlidGen;
use litellm_app::jobs::{Job, PriceBackfill};
use litellm_domain::billing::{BillingEvent, BillingOpState, SettlementBasis};
use litellm_domain::cost::apply::{CostBreakdown, PricingContext, apply};
use litellm_domain::cost::price::{Adjustments, Prices};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{DeploymentId, EventId, InstanceId, OperationId, OrgId, UserId};
use litellm_domain::limits::ScopeKind;
use litellm_domain::money::Money;
use litellm_domain::usage::Usage;
use litellm_infra_postgres::ids::{from_uuid, to_uuid, ts_from_micros};
use litellm_infra_postgres::pools::{PgPools, PoolSizes, PoolsConfig};
use litellm_infra_postgres::pricing::PgPricingRepo;
use litellm_ports::billing::{
    AdjustmentItem, AppliedAdjustments, BillingRepo, Lease, PricingError, PricingRepo,
    ReservationReason, SettleItem, SettleOutcome,
};
use litellm_ports::jobs::{JobError, JobName, LeaderEpoch, LeaderLease};
use litellm_test_suite::billing::{LEGACY_PRICE_MISSING_BOUND, as_legacy_zero_settled};
use litellm_test_suite::pg::test_pool_sizes;
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use sqlx::types::Uuid;
use ulid::Ulid;

use crate::infra_postgres::billing::{Ledger, dec, llm_detail, monthly, settle_item};
use crate::support::bounded;

const JOB: JobName = JobName("price_backfill");
const MODEL: &str = "acme-custom-1";
const MONTH: Duration = Duration::from_secs(31 * 86_400);

fn both_priced() -> serde_json::Value {
    serde_json::json!({
        "mode": "chat",
        "input_cost_per_token": 0.000002,
        "output_cost_per_token": 0.000004
    })
}

fn input_priced() -> serde_json::Value {
    serde_json::json!({ "mode": "chat", "input_cost_per_token": 0.000002 })
}

/// The cost of the call every case settles: 1000 input and 100 output tokens at the prices of
/// `both_priced`.
/// 1000 input and 100 output tokens.
fn chat_usage() -> Usage {
    Usage {
        input_uncached: 1000,
        output_text: 100,
        ..Usage::default()
    }
}

fn full_cost() -> Decimal {
    dec("0.0024")
}

#[derive(Debug, PartialEq)]
struct Rollup {
    scope: (String, String, String),
    cost: Decimal,
    metered_only: Decimal,
    tokens: (i64, i64),
    requests: i64,
}

#[derive(Debug, PartialEq)]
struct UsageEvent {
    event_id: Uuid,
    cost: Decimal,
    price_missing: bool,
    cost_breakdown: serde_json::Value,
    detail: serde_json::Value,
    overrides_revision: i64,
}

#[derive(Debug, PartialEq)]
struct Adjustment {
    event_id: Uuid,
    operation_id: Uuid,
    adjusts: Uuid,
    cost: Decimal,
    price_missing: bool,
    overrides_revision: i64,
    event_at_us: i64,
}

struct Rig {
    l: Ledger,
    pools: PgPools,
    repo: PgPricingRepo,
    deployment: DeploymentId,
}

impl Rig {
    async fn open(case: &str) -> Rig {
        let l = Ledger::open(case, 2).await;
        let deployment = l.deployment().await;
        sqlx::query!(
            "UPDATE deployments SET upstream_model = $2 WHERE id = $1",
            to_uuid(deployment.ulid()),
            MODEL
        )
        .execute(&l.pool)
        .await
        .unwrap();
        let pools = PgPools::connect(&PoolsConfig {
            url: SecretValue::new(l.db.url()),
            read_replica_url: None,
            sizes: PoolSizes {
                jobs: 4,
                ..test_pool_sizes()
            },
            acquire_timeout: Duration::from_secs(30),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: "litellm-test-pricing".to_owned(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        let repo = PgPricingRepo::new(&pools);
        Rig {
            l,
            pools,
            repo,
            deployment,
        }
    }

    async fn close(self) {
        self.pools.close().await.unwrap();
        self.l.close().await;
    }

    fn job(&self, retention: Duration) -> PriceBackfill<PgPricingRepo, UlidGen> {
        PriceBackfill {
            repo: self.repo.clone(),
            ids: UlidGen,
            retention,
            batch: NonZeroU32::new(2).unwrap(),
        }
    }

    /// Admits and dispatches one call on `deployment` at a reservation of 1, charged to the
    /// budgets of `scopes`.
    async fn dispatched(
        &self,
        deployment: DeploymentId,
        scopes: &[ScopeKind],
    ) -> (OperationId, Lease, jiff::Timestamp) {
        self.dispatched_at(deployment, scopes, "1").await
    }

    /// Admits and dispatches one call on `deployment` at the reservation `bound`, charged to the
    /// budgets of `scopes`.
    async fn dispatched_at(
        &self,
        deployment: DeploymentId,
        scopes: &[ScopeKind],
        bound: &str,
    ) -> (OperationId, Lease, jiff::Timestamp) {
        let budgets = scopes
            .iter()
            .map(|kind| self.l.budget(*kind, monthly("100")))
            .collect();
        let mut batch = self.l.batch(budgets, bound);
        batch.ops[0].deployment = Some(deployment);
        let admitted = self.l.repo.admit(batch).await.unwrap();
        let op = admitted.ops[0].id;
        let dispatched = self
            .l
            .repo
            .dispatch(&[op], InstanceId::new(Ulid::new()))
            .await
            .unwrap();
        (op, dispatched.lease, admitted.ops[0].event_at)
    }

    /// The settlement of `usage` priced with no prices at all: every meter is `price_missing`.
    fn unpriced_item(
        &self,
        op: OperationId,
        deployment: DeploymentId,
        usage: Usage,
        at: jiff::Timestamp,
        explicit_cache: bool,
        basis: SettlementBasis,
    ) -> SettleItem {
        let cost = apply(
            &Prices::default(),
            &Adjustments::default(),
            &usage,
            &PricingContext {
                at,
                explicit_cache,
                price_version: self.l.price,
            },
        )
        .unwrap();
        assert!(!cost.is_complete());
        assert_eq!(cost.total, Money::ZERO);
        SettleItem {
            op,
            event: BillingEvent::Settle { basis },
            usage_detail: llm_detail(&self.l, deployment, usage),
            cost,
            evidence: None,
            meta: Default::default(),
            free_quota: None,
            settle_at_reservation: None,
        }
    }

    /// One legacy call of `usage` on `deployment`: settled by the ledger with no prices at zero,
    /// as before ruling 39 (`as_legacy_zero_settled`), the only kind the backfill prices.
    async fn settle_unpriced(
        &self,
        deployment: DeploymentId,
        scopes: &[ScopeKind],
        usage: Usage,
        explicit_cache: bool,
    ) -> OperationId {
        let (op, lease, at) = self
            .dispatched_at(deployment, scopes, LEGACY_PRICE_MISSING_BOUND)
            .await;
        let item = self.unpriced_item(
            op,
            deployment,
            usage,
            at,
            explicit_cache,
            SettlementBasis::Authoritative,
        );
        let outcome = settle_item(&self.l, Some(lease), item).await.unwrap();
        assert!(matches!(outcome, SettleOutcome::Applied { .. }));
        as_legacy_zero_settled(&self.l.pool, &[op]).await.unwrap();
        op
    }

    /// One call of the unpriced model settled by the ledger, charged to the budgets of `scopes`.
    async fn unpriced_call(&self, scopes: &[ScopeKind]) -> OperationId {
        self.settle_unpriced(self.deployment, scopes, chat_usage(), false)
            .await
    }

    async fn standard_call(&self) -> OperationId {
        self.unpriced_call(&[ScopeKind::Team, ScopeKind::Key]).await
    }

    /// Writes override version `revision` pricing `MODEL` with `prices` (every version is a
    /// complete snapshot).
    async fn publish(&self, revision: i64, prices: serde_json::Value) {
        self.publish_models(revision, &[(MODEL, prices)]).await;
    }

    async fn publish_models(&self, revision: i64, models: &[(&str, serde_json::Value)]) {
        let content = serde_json::json!({
            "model_price_overrides": models
                .iter()
                .map(|(model, prices)| ((*model).to_owned(), prices.clone()))
                .collect::<serde_json::Map<_, _>>()
        });
        sqlx::query!(
            "INSERT INTO price_override_versions (revision, content) VALUES ($1, $2)",
            revision,
            content
        )
        .execute(&self.l.pool)
        .await
        .unwrap();
    }

    /// Makes `epoch` the job's current epoch, as an election would, and returns its lease.
    async fn elect(&self, epoch: i64) -> LeaderLease {
        sqlx::query!(
            "INSERT INTO job_runs (job_name, leader_epoch) VALUES ($1, $2)
             ON CONFLICT (job_name) DO UPDATE SET leader_epoch = EXCLUDED.leader_epoch",
            JOB.0,
            epoch
        )
        .execute(&self.l.pool)
        .await
        .unwrap();
        lease(epoch)
    }

    async fn usage_events(&self) -> Vec<UsageEvent> {
        sqlx::query!(
            r#"SELECT event_id, cost, price_missing, cost_breakdown, detail, overrides_revision
                 FROM spend_events WHERE kind = 'usage' ORDER BY event_id"#
        )
        .fetch_all(&self.l.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|r| UsageEvent {
            event_id: r.event_id,
            cost: r.cost,
            price_missing: r.price_missing,
            cost_breakdown: r.cost_breakdown,
            detail: r.detail,
            overrides_revision: r.overrides_revision,
        })
        .collect()
    }

    async fn adjustments(&self) -> Vec<Adjustment> {
        sqlx::query!(
            r#"SELECT event_id, operation_id, adjusts_event_id AS "adjusts!", cost, price_missing,
                      overrides_revision,
                      (extract(epoch FROM event_at) * 1000000)::bigint AS "event_at_us!"
                 FROM spend_events WHERE kind = 'spend_adjustment'
                ORDER BY overrides_revision, adjusts_event_id"#
        )
        .fetch_all(&self.l.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|r| Adjustment {
            event_id: r.event_id,
            operation_id: r.operation_id,
            adjusts: r.adjusts,
            cost: r.cost,
            price_missing: r.price_missing,
            overrides_revision: r.overrides_revision,
            event_at_us: r.event_at_us,
        })
        .collect()
    }

    async fn rollups(&self) -> Vec<Rollup> {
        sqlx::query!(
            "SELECT scope_type, scope_id, period_type, cost, metered_only_cost, input_tokens,
                    output_tokens, requests
               FROM spend_rollups ORDER BY scope_type, scope_id, period_type, period_start"
        )
        .fetch_all(&self.l.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|r| Rollup {
            scope: (r.scope_type, r.scope_id, r.period_type),
            cost: r.cost,
            metered_only: r.metered_only_cost,
            tokens: (r.input_tokens, r.output_tokens),
            requests: r.requests,
        })
        .collect()
    }

    /// `(scope_kind, settled, reserved)` of every budget account.
    async fn accounts(&self) -> Vec<(String, Decimal, Decimal)> {
        sqlx::query!("SELECT scope_kind, settled, reserved FROM budget_accounts ORDER BY id")
            .fetch_all(&self.l.pool)
            .await
            .unwrap()
            .into_iter()
            .map(|r| (r.scope_kind, r.settled, r.reserved))
            .collect()
    }

    async fn settled_amounts(&self) -> Vec<Option<Decimal>> {
        sqlx::query_scalar!("SELECT settled_amount FROM billing_operations ORDER BY id")
            .fetch_all(&self.l.pool)
            .await
            .unwrap()
    }

    /// A retention between the ages of the events of `old` and `recent`, so each lies at least
    /// half their distance from the window's edge.
    async fn midway_age(&self, old: OperationId, recent: OperationId) -> Duration {
        let age = |op: OperationId| async move {
            sqlx::query_scalar!(
                r#"SELECT (extract(epoch FROM clock_timestamp() - event_at) * 1000000)::bigint
                          AS "age!" FROM spend_events WHERE operation_id = $1"#,
                to_uuid(op.ulid())
            )
            .fetch_one(&self.l.pool)
            .await
            .unwrap()
        };
        let (old, recent) = (age(old).await, age(recent).await);
        assert!(old > recent);
        Duration::from_micros(u64::try_from((old + recent) / 2).unwrap())
    }

    async fn applied(&self) -> i64 {
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM price_backfill_applied"#)
            .fetch_one(&self.l.pool)
            .await
            .unwrap()
    }

    async fn backfilled_revision(&self) -> i64 {
        sqlx::query_scalar!("SELECT overrides_revision FROM price_backfill_state WHERE id = 1")
            .fetch_one(&self.l.pool)
            .await
            .unwrap()
    }

    /// The adjustment item for the usage event of `op`, as the job would build it.
    async fn item(&self, op: OperationId, amount: Decimal, revision: u64) -> AdjustmentItem {
        let row = sqlx::query!(
            r#"SELECT event_id, (extract(epoch FROM event_at) * 1000000)::bigint AS "at!"
                 FROM spend_events WHERE operation_id = $1 AND kind = 'usage'"#,
            to_uuid(op.ulid())
        )
        .fetch_one(&self.l.pool)
        .await
        .unwrap();
        AdjustmentItem {
            event_at: ts_from_micros(row.at).unwrap(),
            adjusts: EventId::new(from_uuid(row.event_id)),
            event_id: EventId::new(Ulid::new()),
            amount: Money::new(amount),
            breakdown: CostBreakdown {
                total: Money::new(amount),
                lines: Vec::new(),
                price_missing: BTreeSet::new(),
                price_tier_fallback: BTreeSet::new(),
                price_version: PriceVersion {
                    catalog: self.l.price.catalog,
                    overrides: OverridesRevision(revision),
                },
            },
        }
    }
}

fn lease(epoch: i64) -> LeaderLease {
    LeaderLease {
        job: JOB,
        epoch: LeaderEpoch(u64::try_from(epoch).unwrap()),
        instance: InstanceId::new(Ulid::new()),
        last_started: None,
    }
}

#[tokio::test]
async fn backfill_creates_adjustment_without_rewriting() {
    bounded(async {
        let rig = Rig::open("pricing_adjusts").await;
        let op = rig.standard_call().await;
        let original = rig.usage_events().await;
        assert_eq!(original.len(), 1);
        assert_eq!(original[0].cost, Decimal::ZERO);
        assert!(original[0].price_missing);
        let rollups_before = rig.rollups().await;
        let accounts_before = rig.accounts().await;
        let operations_before = rig.settled_amounts().await;
        assert!(rollups_before.len() >= 6);
        assert_eq!(accounts_before.len(), 2);

        rig.publish(1, both_priced()).await;
        let lease = rig.elect(1).await;
        rig.job(MONTH).run_once(&lease).await.unwrap();

        assert_eq!(rig.usage_events().await, original);
        let adjustments = rig.adjustments().await;
        assert_eq!(adjustments.len(), 1);
        let adjustment = &adjustments[0];
        assert_eq!(adjustment.cost, full_cost());
        assert_eq!(adjustment.adjusts, original[0].event_id);
        assert_eq!(adjustment.operation_id, to_uuid(op.ulid()));
        assert_eq!(adjustment.overrides_revision, 1);
        assert!(!adjustment.price_missing);
        assert_ne!(adjustment.event_id, original[0].event_id);
        let original_at = sqlx::query_scalar!(
            r#"SELECT (extract(epoch FROM event_at) * 1000000)::bigint AS "at!"
                 FROM spend_events WHERE event_id = $1"#,
            original[0].event_id
        )
        .fetch_one(&rig.l.pool)
        .await
        .unwrap();
        assert_eq!(adjustment.event_at_us, original_at);

        let rollups_after = rig.rollups().await;
        assert_eq!(rollups_after.len(), rollups_before.len());
        for (before, after) in rollups_before.iter().zip(&rollups_after) {
            assert_eq!(
                *after,
                Rollup {
                    cost: before.cost + full_cost(),
                    scope: before.scope.clone(),
                    metered_only: before.metered_only,
                    tokens: before.tokens,
                    requests: before.requests,
                }
            );
        }
        let accounts_after = rig.accounts().await;
        for (before, after) in accounts_before.iter().zip(&accounts_after) {
            assert_eq!(
                *after,
                (before.0.clone(), before.1 + full_cost(), before.2),
                "account {}",
                before.0
            );
        }
        assert_eq!(rig.settled_amounts().await, operations_before);
        assert_eq!(rig.applied().await, 1);
        assert_eq!(rig.backfilled_revision().await, 1);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn backfill_is_idempotent() {
    bounded(async {
        let rig = Rig::open("pricing_idempotent").await;
        let mut ops = Vec::new();
        for _ in 0..3 {
            ops.push(rig.standard_call().await);
        }
        rig.publish(1, both_priced()).await;
        let lease = rig.elect(1).await;
        let (job_a, job_b) = (rig.job(MONTH), rig.job(MONTH));
        let (first, second) = tokio::join!(job_a.run_once(&lease), job_b.run_once(&lease));
        first.unwrap();
        second.unwrap();
        let settled = full_cost() * Decimal::from(3);
        let adjustments = rig.adjustments().await;
        assert_eq!(adjustments.len(), 3);
        assert!(adjustments.iter().all(|a| a.cost == full_cost()));
        assert!(
            rig.accounts()
                .await
                .iter()
                .all(|(_, account_settled, _)| *account_settled == settled)
        );
        assert_eq!(rig.applied().await, 3);

        sqlx::query!("UPDATE price_backfill_state SET overrides_revision = 0 WHERE id = 1")
            .execute(&rig.l.pool)
            .await
            .unwrap();
        let rollups = rig.rollups().await;
        rig.job(MONTH).run_once(&lease).await.unwrap();
        assert_eq!(rig.adjustments().await, adjustments);
        assert_eq!(rig.rollups().await, rollups);
        assert_eq!(rig.backfilled_revision().await, 1);

        let mut items = Vec::new();
        for op in &ops {
            items.push(rig.item(*op, full_cost(), 1).await);
        }
        let again = rig.repo.apply_adjustments(&lease, 1, items).await.unwrap();
        assert_eq!(
            again,
            AppliedAdjustments {
                applied: 0,
                already_applied: 3
            }
        );
        assert_eq!(rig.adjustments().await, adjustments);
        assert_eq!(rig.rollups().await, rollups);
        assert!(
            rig.accounts()
                .await
                .iter()
                .all(|(_, account_settled, _)| *account_settled == settled)
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn backfill_outside_retention_skipped() {
    bounded(async {
        let rig = Rig::open("pricing_retention").await;
        let old = rig.standard_call().await;
        tokio::time::sleep(Duration::from_millis(1500)).await;
        let recent = rig.standard_call().await;
        let retention = rig.midway_age(old, recent).await;
        rig.publish(1, both_priced()).await;
        let lease = rig.elect(1).await;
        rig.job(retention).run_once(&lease).await.unwrap();

        let adjustments = rig.adjustments().await;
        assert_eq!(adjustments.len(), 1);
        assert_eq!(adjustments[0].operation_id, to_uuid(recent.ulid()));
        assert_ne!(adjustments[0].operation_id, to_uuid(old.ulid()));
        assert!(
            rig.accounts()
                .await
                .iter()
                .all(|(_, settled, _)| *settled == full_cost())
        );
        assert_eq!(rig.backfilled_revision().await, 1);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn backfill_fenced_by_leader_epoch() {
    bounded(async {
        let rig = Rig::open("pricing_fenced").await;
        rig.standard_call().await;
        rig.publish(1, both_priced()).await;
        let current = rig.elect(2).await;
        let stale = lease(1);
        let events = rig.usage_events().await;
        let rollups = rig.rollups().await;
        let accounts = rig.accounts().await;

        let error = rig.job(MONTH).run_once(&stale).await.unwrap_err();
        assert!(matches!(
            error,
            JobError::Fenced {
                mine: LeaderEpoch(1),
                current: LeaderEpoch(2)
            }
        ));
        let marked = rig.repo.mark_revision(&stale, 1).await.unwrap_err();
        assert!(matches!(marked, PricingError::Fenced(_)), "{marked:?}");

        assert!(rig.adjustments().await.is_empty());
        assert_eq!(rig.usage_events().await, events);
        assert_eq!(rig.rollups().await, rollups);
        assert_eq!(rig.accounts().await, accounts);
        assert_eq!(rig.applied().await, 0);
        assert_eq!(rig.backfilled_revision().await, 0);

        rig.job(MONTH).run_once(&current).await.unwrap();
        assert_eq!(rig.adjustments().await.len(), 1);
        assert_eq!(rig.backfilled_revision().await, 1);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn backfill_adds_only_the_difference_of_a_later_revision() {
    bounded(async {
        let rig = Rig::open("pricing_difference").await;
        rig.standard_call().await;
        let lease = rig.elect(1).await;

        rig.publish(1, input_priced()).await;
        rig.job(MONTH).run_once(&lease).await.unwrap();
        let first = rig.adjustments().await;
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].cost, dec("0.002"));
        assert!(first[0].price_missing);
        assert_eq!(rig.backfilled_revision().await, 1);

        rig.job(MONTH).run_once(&lease).await.unwrap();
        assert_eq!(rig.adjustments().await, first);

        rig.publish(2, both_priced()).await;
        rig.job(MONTH).run_once(&lease).await.unwrap();
        let both = rig.adjustments().await;
        assert_eq!(both.len(), 2);
        assert_eq!(both[0], first[0]);
        assert_eq!(both[1].cost, dec("0.0004"));
        assert_eq!(both[1].overrides_revision, 2);
        assert!(!both[1].price_missing);
        assert_eq!(rig.backfilled_revision().await, 2);
        assert!(
            rig.accounts()
                .await
                .iter()
                .all(|(_, settled, _)| *settled == full_cost())
        );

        rig.publish(3, both_priced()).await;
        rig.job(MONTH).run_once(&lease).await.unwrap();
        assert_eq!(rig.adjustments().await, both);
        assert_eq!(rig.backfilled_revision().await, 3);
        assert_eq!(rig.applied().await, 2);

        let later = rig.standard_call().await;
        rig.publish(4, input_priced()).await;
        rig.publish(5, both_priced()).await;
        rig.job(MONTH).run_once(&lease).await.unwrap();
        let adjustments = rig.adjustments().await;
        assert_eq!(adjustments.len(), 3);
        assert_eq!(adjustments[2].operation_id, to_uuid(later.ulid()));
        assert_eq!(adjustments[2].cost, full_cost());
        assert_eq!(adjustments[2].overrides_revision, 5);
        assert_eq!(rig.backfilled_revision().await, 5);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn adjustments_of_concurrent_batches_lock_accounts_in_one_order() {
    bounded(async {
        let rig = Rig::open("pricing_lock_order").await;
        let lease = rig.elect(1).await;
        for _ in 0..6 {
            let mut ops = Vec::new();
            for scope in [
                ScopeKind::Key,
                ScopeKind::Team,
                ScopeKind::Team,
                ScopeKind::Key,
            ] {
                ops.push(rig.unpriced_call(&[scope]).await);
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
            let mut forward = Vec::new();
            let mut backward = Vec::new();
            for (index, op) in ops.iter().enumerate() {
                let item = rig.item(*op, full_cost(), 1).await;
                if index < 2 {
                    forward.push(item);
                } else {
                    backward.push(item);
                }
            }
            let (a, b) = tokio::join!(
                rig.repo.apply_adjustments(&lease, 1, forward),
                rig.repo.apply_adjustments(&lease, 1, backward)
            );
            assert_eq!(a.unwrap().applied, 2);
            assert_eq!(b.unwrap().applied, 2);
        }
        let accounts = rig.accounts().await;
        assert_eq!(accounts.len(), 2);
        assert!(
            accounts
                .iter()
                .all(|(_, settled, _)| *settled == full_cost() * Decimal::from(12))
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn backfill_prices_events_settled_after_the_first_pass() {
    bounded(async {
        let rig = Rig::open("pricing_late_settle").await;
        rig.standard_call().await;
        rig.publish(1, both_priced()).await;
        let lease = rig.elect(1).await;
        rig.job(MONTH).run_once(&lease).await.unwrap();
        assert_eq!(rig.adjustments().await.len(), 1);
        assert_eq!(rig.backfilled_revision().await, 1);

        rig.standard_call().await;
        rig.job(MONTH).run_once(&lease).await.unwrap();
        let adjustments = rig.adjustments().await;
        assert_eq!(adjustments.len(), 2);
        assert!(adjustments.iter().all(|a| a.cost == full_cost()));
        assert!(
            rig.accounts()
                .await
                .iter()
                .all(|(_, settled, _)| *settled == full_cost() * Decimal::from(2))
        );

        rig.job(MONTH).run_once(&lease).await.unwrap();
        assert_eq!(rig.adjustments().await, adjustments);
        assert_eq!(rig.applied().await, 2);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn backfill_resolves_the_model_of_wildcard_deployments() {
    bounded(async {
        let rig = Rig::open("pricing_wildcard").await;
        let wildcard = rig.l.deployment().await;
        sqlx::query!(
            "UPDATE deployments SET upstream_model = '{capture}' WHERE id = $1",
            to_uuid(wildcard.ulid())
        )
        .execute(&rig.l.pool)
        .await
        .unwrap();
        let scopes = [ScopeKind::Team, ScopeKind::Key];
        let recorded = rig
            .settle_unpriced(wildcard, &scopes, chat_usage(), false)
            .await;
        let unrecorded = rig
            .settle_unpriced(wildcard, &scopes, chat_usage(), false)
            .await;
        let record = |op: OperationId| {
            sqlx::query!(
                "UPDATE spend_events
                    SET detail = jsonb_set(detail, '{llm,captured_model}', to_jsonb($2::text))
                  WHERE operation_id = $1",
                to_uuid(op.ulid()),
                MODEL
            )
            .execute(&rig.l.pool)
        };
        record(recorded).await.unwrap();
        rig.publish(1, both_priced()).await;
        let lease = rig.elect(1).await;
        rig.job(MONTH).run_once(&lease).await.unwrap();

        let adjustments = rig.adjustments().await;
        assert_eq!(adjustments.len(), 1);
        assert_eq!(adjustments[0].operation_id, to_uuid(recorded.ulid()));
        assert_eq!(adjustments[0].cost, full_cost());

        record(unrecorded).await.unwrap();
        rig.job(MONTH).run_once(&lease).await.unwrap();
        assert_eq!(rig.adjustments().await.len(), 2);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn resolved_events_are_never_price_missing() {
    bounded(async {
        let rig = Rig::open("pricing_resolved").await;
        let (op, dispatch_lease, at) = rig
            .dispatched(rig.deployment, &[ScopeKind::Team, ScopeKind::Key])
            .await;
        let item = rig.unpriced_item(
            op,
            rig.deployment,
            chat_usage(),
            at,
            false,
            SettlementBasis::Unknown,
        );
        let outcome = settle_item(&rig.l, Some(dispatch_lease), item)
            .await
            .unwrap();
        assert!(matches!(
            outcome,
            SettleOutcome::Applied {
                state: BillingOpState::Uncertain,
                ..
            }
        ));
        let lease: Lease = rig
            .l
            .repo
            .take_over(op, InstanceId::new(Ulid::new()))
            .await
            .unwrap();
        rig.l
            .repo
            .resolve(
                op,
                lease,
                Money::new(dec("0.20")),
                serde_json::json!({"invoice": "inv-1"}),
                UserId::new(rig.l.tenant.user),
            )
            .await
            .unwrap();
        let event = sqlx::query!(
            "SELECT status, price_missing FROM spend_events WHERE operation_id = $1",
            to_uuid(op.ulid())
        )
        .fetch_one(&rig.l.pool)
        .await
        .unwrap();
        assert_eq!(
            (event.status.as_str(), event.price_missing),
            ("resolved", false)
        );

        rig.publish(1, both_priced()).await;
        let leader = rig.elect(1).await;
        rig.job(MONTH).run_once(&leader).await.unwrap();
        assert!(rig.adjustments().await.is_empty());
        assert!(
            rig.accounts()
                .await
                .iter()
                .all(|(_, settled, _)| *settled == dec("0.20"))
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn backfill_restores_explicit_cache_pricing() {
    bounded(async {
        let rig = Rig::open("pricing_explicit_cache").await;
        let usage = Usage {
            cache_read: 1000,
            ..Usage::default()
        };
        rig.settle_unpriced(
            rig.deployment,
            &[ScopeKind::Team, ScopeKind::Key],
            usage,
            true,
        )
        .await;
        rig.publish(
            1,
            serde_json::json!({
                "mode": "chat",
                "input_cost_per_token": 0.000002,
                "cache_read_input_token_cost": 0.000009,
                "explicit_cache_read_input_token_cost": 0.000001
            }),
        )
        .await;
        let lease = rig.elect(1).await;
        rig.job(MONTH).run_once(&lease).await.unwrap();
        let adjustments = rig.adjustments().await;
        assert_eq!(adjustments.len(), 1);
        assert_eq!(adjustments[0].cost, dec("0.001"));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn backfill_skips_an_event_it_cannot_price() {
    bounded(async {
        let rig = Rig::open("pricing_unpriceable").await;
        let overflow = rig.l.deployment().await;
        sqlx::query!(
            "UPDATE deployments SET upstream_model = 'acme-overflow' WHERE id = $1",
            to_uuid(overflow.ulid())
        )
        .execute(&rig.l.pool)
        .await
        .unwrap();
        let good = rig.standard_call().await;
        rig.settle_unpriced(
            overflow,
            &[ScopeKind::Team, ScopeKind::Key],
            Usage {
                input_uncached: 1_000_000_000_000_000_000,
                ..Usage::default()
            },
            false,
        )
        .await;
        rig.publish_models(
            1,
            &[
                (MODEL, both_priced()),
                (
                    "acme-overflow",
                    serde_json::json!({ "mode": "chat", "input_cost_per_token": 100_000_000_000_u64 }),
                ),
            ],
        )
        .await;
        let lease = rig.elect(1).await;
        rig.job(MONTH).run_once(&lease).await.unwrap();

        let adjustments = rig.adjustments().await;
        assert_eq!(adjustments.len(), 1);
        assert_eq!(adjustments[0].operation_id, to_uuid(good.ulid()));
        assert_eq!(rig.backfilled_revision().await, 1);
        rig.close().await;
    })
    .await;
}

impl Rig {
    /// A model group and a deployment of the fixture organization alone, serving `MODEL`.
    async fn private_deployment(&self) -> DeploymentId {
        let org = to_uuid(self.l.tenant.org);
        let group = Ulid::new();
        sqlx::query!(
            "INSERT INTO model_groups (id, owner_org, name) VALUES ($1, $2, $3)",
            to_uuid(group),
            org,
            format!("private-group-{group}")
        )
        .execute(&self.l.pool)
        .await
        .unwrap();
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO deployments (id, model_group_id, owner_org, provider, endpoint, upstream_model)
             VALUES ($1, $2, $3, 'openai',
                     '{\"kind\":\"url\",\"base_url\":\"https://api.openai.com\"}'::jsonb, $4)",
            to_uuid(id),
            to_uuid(group),
            org,
            MODEL
        )
        .execute(&self.l.pool)
        .await
        .unwrap();
        DeploymentId::new(id)
    }

    /// One legacy call of `chat_usage` on `deployment`, admitted as priced at `priced_at` and
    /// settled by the ledger with no prices at zero, as before ruling 39.
    async fn settle_unpriced_priced_at(
        &self,
        deployment: DeploymentId,
        priced_at: jiff::Timestamp,
    ) -> OperationId {
        let mut batch = self.l.batch(
            vec![self.l.budget(ScopeKind::Team, monthly("100"))],
            LEGACY_PRICE_MISSING_BOUND,
        );
        batch.ops[0].deployment = Some(deployment);
        batch.ops[0].provider = Some("openai".to_owned());
        batch.ops[0].priced_at = priced_at;
        let admitted = self.l.repo.admit(batch).await.unwrap();
        let op = admitted.ops[0].id;
        let dispatched = self
            .l
            .repo
            .dispatch(&[op], InstanceId::new(Ulid::new()))
            .await
            .unwrap();
        let item = self.unpriced_item(
            op,
            deployment,
            chat_usage(),
            admitted.ops[0].event_at,
            false,
            SettlementBasis::Authoritative,
        );
        settle_item(&self.l, Some(dispatched.lease), item)
            .await
            .unwrap();
        as_legacy_zero_settled(&self.l.pool, &[op]).await.unwrap();
        op
    }

    /// What the adjustment event of `op` came to.
    async fn adjusted_cost(&self, op: OperationId) -> Decimal {
        sqlx::query_scalar!(
            r#"SELECT cost FROM spend_events
                WHERE kind = 'spend_adjustment' AND operation_id = $1"#,
            to_uuid(op.ulid())
        )
        .fetch_one(&self.l.pool)
        .await
        .unwrap()
    }
}

/// The override version both backfill cases publish: the gateway-wide rates of `both_priced`, the
/// fixture organization's own (1e-6 per token both ways) and a margin of 100% on `openai` that
/// ended an hour ago.
fn margin_and_org_prices(rig: &Rig) -> serde_json::Value {
    let now = jiff::Timestamp::now();
    let at = |seconds: i64| {
        now.checked_add(jiff::SignedDuration::from_secs(seconds))
            .unwrap()
            .to_string()
    };
    serde_json::json!({
        "model_price_overrides": { MODEL: both_priced() },
        "org_price_overrides": {
            OrgId::new(rig.l.tenant.org).to_string(): { MODEL: {
                "mode": "chat",
                "input_cost_per_token": 0.000001,
                "output_cost_per_token": 0.000001
            } }
        },
        "cost_adjustments": [{
            "id": "backfill-margin",
            "provider": "openai",
            "margin": "1",
            "discount": "0",
            "effective_from": at(-7200),
            "effective_to": at(-3600)
        }]
    })
}

#[tokio::test]
async fn backfill_charges_what_settlement_would_with_an_org_override_and_the_margin_of_the_pricing_instant()
 {
    bounded(async {
        let rig = Rig::open("pricing_org_margin").await;
        let private = rig.private_deployment().await;
        let ninety_minutes_ago = ts_from_micros(
            (jiff::Timestamp::now() - jiff::SignedDuration::from_secs(5400)).as_microsecond(),
        )
        .unwrap();
        // Priced while the margin was in force; it ended before the event settled.
        let marked = rig
            .settle_unpriced_priced_at(private, ninety_minutes_ago)
            .await;
        // Priced after the margin ended, on the gateway-wide deployment.
        let plain = rig
            .settle_unpriced_priced_at(
                rig.deployment,
                ts_from_micros(jiff::Timestamp::now().as_microsecond()).unwrap(),
            )
            .await;
        let content = margin_and_org_prices(&rig);
        sqlx::query!(
            "INSERT INTO price_override_versions (revision, content) VALUES (1, $1)",
            content
        )
        .execute(&rig.l.pool)
        .await
        .unwrap();
        let lease = rig.elect(1).await;
        rig.job(MONTH).run_once(&lease).await.unwrap();

        assert_eq!(
            rig.adjusted_cost(marked).await,
            dec("0.0022"),
            "the organization's rates (0.0011) with the margin of the instant it was priced at"
        );
        assert_eq!(
            rig.adjusted_cost(plain).await,
            full_cost(),
            "an event priced after the margin ended gets the gateway rates and no markup"
        );
        rig.close().await;
    })
    .await;
}

/// Ruling 41: an event settled at its reservation is never backfilled, for an unpriced meter (ruling
/// 39) or for unreadable usage that also carries unpriced meters (user ruling 2026-12-05), while a
/// legacy zero-settled event of the same model next to them still is.
#[tokio::test]
async fn backfill_skips_an_event_settled_at_the_reservation_and_writes_no_adjustment() {
    bounded(async {
        let rig = Rig::open("pricing_reserved_skipped").await;
        let scopes = [ScopeKind::Team, ScopeKind::Key];
        let (reserved, lease, at) = rig.dispatched(rig.deployment, &scopes).await;
        let item = rig.unpriced_item(
            reserved,
            rig.deployment,
            chat_usage(),
            at,
            false,
            SettlementBasis::Authoritative,
        );
        assert_eq!(
            settle_item(&rig.l, Some(lease), item).await.unwrap(),
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount: Money::new(dec("1"))
            }
        );
        let (unreadable, lease, at) = rig.dispatched(rig.deployment, &scopes).await;
        let mut item = rig.unpriced_item(
            unreadable,
            rig.deployment,
            chat_usage(),
            at,
            false,
            SettlementBasis::Authoritative,
        );
        item.settle_at_reservation = Some(ReservationReason::UnreadableUsage);
        assert_eq!(
            settle_item(&rig.l, Some(lease), item).await.unwrap(),
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount: Money::new(dec("1"))
            }
        );
        let legacy = rig.standard_call().await;
        let events_before = rig.usage_events().await;
        assert_eq!(events_before.len(), 3);
        assert!(events_before.iter().all(|event| event.price_missing));

        rig.publish(1, both_priced()).await;
        let leader = rig.elect(1).await;
        rig.job(MONTH).run_once(&leader).await.unwrap();

        let adjustments = rig.adjustments().await;
        assert_eq!(adjustments.len(), 1, "only the legacy event is backfilled");
        assert_eq!(adjustments[0].operation_id, to_uuid(legacy.ulid()));
        assert_ne!(adjustments[0].operation_id, to_uuid(reserved.ulid()));
        assert_ne!(adjustments[0].operation_id, to_uuid(unreadable.ulid()));
        assert_eq!(adjustments[0].cost, full_cost());
        assert_eq!(rig.usage_events().await, events_before);
        assert!(
            rig.accounts()
                .await
                .iter()
                .all(|(_, settled, _)| *settled == dec("2") + full_cost()),
            "the two reservations and the legacy adjustment, nothing on top of a reservation"
        );
        assert_eq!(rig.applied().await, 1);
        rig.close().await;
    })
    .await;
}
