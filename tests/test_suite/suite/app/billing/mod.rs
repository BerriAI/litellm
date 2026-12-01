//! Billing over the real ledger: the settlement items of the settlement-basis matrix (§8.7.1, §11)
//! and of partial evidence (M1, M7), settled on the ledger and through `AdmissionService::settle`
//! (P3 D4), the price version fixed at admission (roadmap Review Focus 3), manual resolution and
//! its permission (§8.7.1, R10), and budget adjustments (§8.11.3).

pub(crate) mod crash;
mod live;
mod p5_free_quota;
mod recovery;

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use jiff::Timestamp;
use litellm_app::UlidGen;
use litellm_app::admission::AdmissionShape;
use litellm_app::billing::{
    ManualResolution, Pricing, settle_item_for_end, settle_item_partial, settlement_basis_for,
};
use litellm_domain::authz::{Caller, KeyScope, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::billing::{
    BillingEvent, BillingOpState, CallEnd, PartialEvidence, PartialReason, SafetyFactor,
    SettlementBasis,
};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::catalog::CatalogEntry;
use litellm_domain::cost::version::OverridesRevision;
use litellm_domain::ids::{
    ApiKeyId, ContainerId, DeploymentId, InstanceId, McpServerId, McpToolId, OperationId, OrgId,
    TeamId, UserId,
};
use litellm_domain::limits::account::AccountKey;
use litellm_domain::limits::{BudgetPeriod, ScopeKind};
use litellm_domain::money::Money;
use litellm_domain::resource::TargetRef;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::{EndpointFamily, UsageDetail};
use litellm_infra_postgres::billing::{BillingConfig, PgBillingRepo};
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::billing::{AdmitError, BillingError, BillingRepo, Lease, SettleOutcome};
use sqlx::PgPool;
use ulid::Ulid;

use crate::app::admission::e2e::{Setup, Stack};
use crate::infra_postgres::billing::{
    Ledger, Table, counted, dec, gpt4o, llm_detail, money, monthly, settle_item, settlement,
    statement_counts,
};
use crate::support::bounded;
use litellm_test_suite::spans::SpanCapture;

fn resolution(l: &Ledger) -> ManualResolution<PgBillingRepo> {
    ManualResolution::new(l.repo.clone(), InstanceId::new(Ulid::new()))
}

/// The admission-time pricing of `entry` for an operation admitted at `at`.
fn pricing<'a>(l: &Ledger, entry: &'a CatalogEntry, at: Timestamp) -> Pricing<'a> {
    Pricing {
        prices: &entry.lowered.prices,
        adjustments: &entry.lowered.adjustments,
        ctx: PricingContext {
            at,
            explicit_cache: false,
            price_version: l.price,
        },
    }
}

/// An admitted and dispatched operation of `deployment` on a team budget of 10.00.
async fn dispatched(
    l: &Ledger,
    bound: &str,
    deployment: DeploymentId,
) -> (OperationId, Timestamp, Lease) {
    let mut batch = l.batch(vec![l.budget(ScopeKind::Team, monthly("10.00"))], bound);
    batch.ops[0].deployment = Some(deployment);
    let op = l.repo.admit(batch).await.unwrap().ops[0].clone();
    let lease = l
        .repo
        .dispatch(&[op.id], InstanceId::new(Ulid::new()))
        .await
        .unwrap()
        .lease;
    (op.id, op.event_at, lease)
}

/// The settlement of `op` by how its call ended (`settle_item_for_end` on the ledger).
async fn settle_end(
    l: &Ledger,
    lease: Option<Lease>,
    op: OperationId,
    end: CallEnd,
    detail: UsageDetail,
    pricing: &Pricing<'_>,
) -> Result<SettleOutcome, BillingError> {
    settle_item(l, lease, settle_item_for_end(op, end, detail, pricing)?).await
}

/// The settlement of `op` on partial evidence (`settle_item_partial` on the ledger).
async fn settle_partial(
    l: &Ledger,
    lease: Option<Lease>,
    op: OperationId,
    e: PartialEvidence,
    admitted_prompt: u64,
    detail: UsageDetail,
    pricing: &Pricing<'_>,
) -> Result<SettleOutcome, BillingError> {
    let item = settle_item_partial(op, e, admitted_prompt, detail, pricing)?;
    settle_item(l, lease, item).await
}

async fn basis(pool: &PgPool, op: OperationId) -> Option<String> {
    sqlx::query_scalar!(
        "SELECT settlement_basis FROM billing_operations WHERE id = $1",
        to_uuid(op.ulid())
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

/// The `detail` and `evidence` of the spend event of `op`.
async fn spend_event(
    pool: &PgPool,
    op: OperationId,
) -> (serde_json::Value, Option<serde_json::Value>) {
    let row = sqlx::query!(
        "SELECT detail, evidence FROM spend_events WHERE operation_id = $1",
        to_uuid(op.ulid())
    )
    .fetch_one(pool)
    .await
    .unwrap();
    (row.detail, row.evidence)
}

fn applied(state: BillingOpState, amount: Money) -> SettleOutcome {
    SettleOutcome::Applied { state, amount }
}

#[tokio::test]
async fn settlement_matrix_four_outcomes() {
    bounded(async {
        let l = Ledger::open("app_billing_settlement_matrix", 2).await;
        let entry = gpt4o();
        let deployment = l.deployment().await;
        let no_charge = CallEnd::ErrorBeforeCommit {
            no_charge_declared: true,
        };

        // ProvenZero: a 429 and a 529 (overloaded) before the commit point, both declared
        // not billed by the adapter contract (R10).
        for status in [429u16, 529] {
            let (op, at, lease) = dispatched(&l, "0.50", deployment).await;
            assert_eq!(settlement_basis_for(no_charge), SettlementBasis::ProvenZero);
            let outcome = settle_end(
                &l,
                    Some(lease),
                    op,
                    no_charge,
                    llm_detail(&l, deployment, Usage::default()),
                    &pricing(&l, &entry, at),
                )
                .await
                .unwrap();
            assert_eq!(
                outcome,
                applied(BillingOpState::Settled, Money::ZERO),
                "{status}"
            );
            assert_eq!(basis(&l.pool, op).await.as_deref(), Some("proven_zero"), "{status}");
        }

        // PartialEvidence: a Claude Code cancelled stream.
        let cancelled = CallEnd::Partial {
            reason: PartialReason::ClientCancelled,
        };
        assert_eq!(
            settlement_basis_for(cancelled),
            SettlementBasis::PartialEvidence
        );
        let (op, at, lease) = dispatched(&l, "0.50", deployment).await;
        let evidence = PartialEvidence {
            observed_input: Some(1200),
            forwarded_output: 300,
            safety_factor: SafetyFactor::DEFAULT,
            reason: PartialReason::ClientCancelled,
        };
        let outcome = settle_partial(
                &l,
                Some(lease),
                op,
                evidence,
                900,
                llm_detail(&l, deployment, Usage::default()),
                &pricing(&l, &entry, at),
            )
            .await
            .unwrap();
        assert!(matches!(
            outcome,
            SettleOutcome::Applied { state: BillingOpState::Settled, amount } if amount > Money::ZERO
        ));
        assert_eq!(basis(&l.pool, op).await.as_deref(), Some("partial_evidence"));
        let (detail, saved) = spend_event(&l.pool, op).await;
        assert_eq!(detail["llm"]["usage"]["input_uncached"], 1200);
        assert_eq!(detail["llm"]["usage"]["output_text"], 360);
        assert_eq!(detail["llm"]["usage"]["usage_source"], "estimated");
        let saved = saved.unwrap();
        assert_eq!(saved["observed_input"], 1200);
        assert_eq!(saved["forwarded_output"], 300);
        assert_eq!(
            saved["safety_factor"],
            serde_json::to_value(SafetyFactor::DEFAULT).unwrap()
        );

        // ContractEstimated: an estimated usage source (M7).
        assert_eq!(
            settlement_basis_for(CallEnd::CompletedEstimated),
            SettlementBasis::ContractEstimated
        );
        let (op, at, lease) = dispatched(&l, "0.50", deployment).await;
        let estimate = Usage {
            input_uncached: 500,
            output_text: 50,
            ..Usage::estimated()
        };
        settle_end(
                &l,
            Some(lease),
            op,
            CallEnd::CompletedEstimated,
            llm_detail(&l, deployment, estimate),
            &pricing(&l, &entry, at),
        )
        .await
        .unwrap();
        assert_eq!(basis(&l.pool, op).await.as_deref(), Some("contract_estimated"));
        let (detail, _) = spend_event(&l.pool, op).await;
        assert_eq!(detail["llm"]["usage"]["usage_source"], "estimated");
        let (op2, at2, lease2) = dispatched(&l, "0.50", deployment).await;
        assert!(matches!(
            settle_end(
                &l,
                Some(lease2),
                op2,
                CallEnd::CompletedEstimated,
                llm_detail(&l, deployment, Usage::default()),
                &pricing(&l, &entry, at2),
            )
            .await
            .unwrap_err(),
            BillingError::InvalidBatch(_)
        ));
        settle_end(
                &l,
            Some(lease2),
            op2,
            no_charge,
            llm_detail(&l, deployment, Usage::default()),
            &pricing(&l, &entry, at2),
        )
        .await
        .unwrap();

        // Unknown: the only outcome that keeps its reservation.
        assert_eq!(
            settlement_basis_for(CallEnd::NoEvidence),
            SettlementBasis::Unknown
        );
        let (uncertain, at, lease) = dispatched(&l, "0.50", deployment).await;
        assert_eq!(
            settle_end(
                &l,
                Some(lease),
                uncertain,
                CallEnd::NoEvidence,
                llm_detail(&l, deployment, Usage::default()),
                &pricing(&l, &entry, at),
            )
            .await
            .unwrap(),
            applied(BillingOpState::Uncertain, Money::ZERO)
        );
        let held = sqlx::query_scalar!(
            "SELECT operation_id FROM budget_reservations WHERE state = 'held'"
        )
        .fetch_all(&l.pool)
        .await
        .unwrap();
        assert_eq!(held, vec![to_uuid(uncertain.ulid())]);
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("0.50"));
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn partial_without_reported_input_uses_admitted_prompt() {
    bounded(async {
        let l = Ledger::open("app_billing_partial_admitted_prompt", 2).await;
        let entry = gpt4o();
        let deployment = l.deployment().await;
        let (op, at, lease) = dispatched(&l, "0.50", deployment).await;
        settle_partial(
            &l,
            Some(lease),
            op,
            PartialEvidence {
                observed_input: None,
                forwarded_output: 10,
                safety_factor: SafetyFactor::DEFAULT,
                reason: PartialReason::StreamInterrupted,
            },
            900,
            llm_detail(&l, deployment, Usage::default()),
            &pricing(&l, &entry, at),
        )
        .await
        .unwrap();
        let (detail, saved) = spend_event(&l.pool, op).await;
        assert_eq!(detail["llm"]["usage"]["input_uncached"], 900);
        assert_eq!(detail["llm"]["usage"]["output_text"], 12);
        assert_eq!(saved.unwrap()["observed_input"], serde_json::Value::Null);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn price_version_fixed_at_admission() {
    bounded(async {
        let l = Ledger::open("app_billing_price_version", 2).await;
        let entry = gpt4o();
        let deployment = l.deployment().await;
        let (op, at, lease) = dispatched(&l, "0.50", deployment).await;
        // After admission a new override version prices the model at 0.
        sqlx::query!(
            r#"INSERT INTO price_override_versions (revision, content)
               VALUES (1, '{"gpt-4o": {"input_cost_per_token": 0, "output_cost_per_token": 0}}')"#
        )
        .execute(&l.pool)
        .await
        .unwrap();
        let usage = Usage {
            input_uncached: 1000,
            output_text: 100,
            ..Usage::default()
        };
        let mut repriced = pricing(&l, &entry, at);
        repriced.ctx.price_version.overrides = OverridesRevision(1);
        assert!(matches!(
            settle_end(
                &l,
                Some(lease),
                op,
                CallEnd::CompletedWithUsage,
                llm_detail(&l, deployment, usage.clone()),
                &repriced,
            )
            .await
            .unwrap_err(),
            BillingError::InvalidBatch(_)
        ));
        let outcome = settle_end(
            &l,
            Some(lease),
            op,
            CallEnd::CompletedWithUsage,
            llm_detail(&l, deployment, usage),
            &pricing(&l, &entry, at),
        )
        .await
        .unwrap();
        let SettleOutcome::Applied { amount, .. } = outcome else {
            panic!("not applied: {outcome:?}");
        };
        assert!(amount > Money::ZERO);
        let revision = sqlx::query_scalar!(
            "SELECT overrides_revision FROM spend_events WHERE operation_id = $1",
            to_uuid(op.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(revision, 0);
        l.close().await;
    })
    .await;
}

fn subject(user: UserId, role: Role, scope: RoleScope) -> Subject {
    Subject {
        caller: Caller::Session { user },
        grants: vec![RoleGrant { role, scope }],
    }
}

#[tokio::test]
async fn resolve_requires_billing_resolve_permission() {
    bounded(async {
        let l = Ledger::open("app_billing_resolve_permission", 2).await;
        let b = resolution(&l);
        let entry = gpt4o();
        let deployment = l.deployment().await;
        let user = UserId::new(l.tenant.user);
        let org = OrgId::new(l.tenant.org);
        let team = TeamId::new(l.tenant.team);
        let cases = [
            (subject(user, Role::BillingAdmin, RoleScope::Platform), true),
            (
                subject(user, Role::PlatformAdmin, RoleScope::Platform),
                true,
            ),
            (subject(user, Role::OrgAdmin, RoleScope::Org(org)), false),
            (subject(user, Role::Member, RoleScope::Team(team)), false),
        ];
        for (actor, allowed) in cases {
            let (op, at, lease) = dispatched(&l, "0.50", deployment).await;
            settle_end(
                &l,
                Some(lease),
                op,
                CallEnd::NoEvidence,
                llm_detail(&l, deployment, Usage::default()),
                &pricing(&l, &entry, at),
            )
            .await
            .unwrap();
            let evidence = serde_json::json!({"ticket": "BILL-1"});
            let result = b.resolve_as(&actor, op, money("0.20"), evidence).await;
            let resolutions = sqlx::query_scalar!(
                r#"SELECT count(*) AS "n!" FROM billing_resolutions WHERE operation_id = $1"#,
                to_uuid(op.ulid())
            )
            .fetch_one(&l.pool)
            .await
            .unwrap();
            if allowed {
                assert_eq!(
                    result.unwrap(),
                    applied(BillingOpState::Settled, money("0.20")),
                    "{actor:?}"
                );
                assert_eq!(l.state(op).await, "settled");
                assert_eq!(resolutions, 1);
            } else {
                assert_eq!(result.unwrap_err(), BillingError::Forbidden, "{actor:?}");
                assert_eq!(l.state(op).await, "uncertain");
                assert_eq!(resolutions, 0);
                assert_eq!(
                    b.resolve_not_executed_as(&actor, op, serde_json::json!({}))
                        .await
                        .unwrap_err(),
                    BillingError::Forbidden
                );
            }
        }
        // Not executed, by the billing admin: the reservation is released.
        let admin = subject(user, Role::BillingAdmin, RoleScope::Platform);
        let (op, at, lease) = dispatched(&l, "0.50", deployment).await;
        settle_end(
            &l,
            Some(lease),
            op,
            CallEnd::NoEvidence,
            llm_detail(&l, deployment, Usage::default()),
            &pricing(&l, &entry, at),
        )
        .await
        .unwrap();
        assert_eq!(
            b.resolve_not_executed_as(&admin, op, serde_json::json!({"note": "never sent"}))
                .await
                .unwrap(),
            applied(BillingOpState::Cancelled, Money::ZERO)
        );
        // A dispatched (in-flight) operation is never taken over by a resolution: the refusal
        // writes nothing and the owning gateway's settlement still succeeds.
        let (live, at, live_lease) = dispatched(&l, "0.50", deployment).await;
        let generation = || async {
            sqlx::query_scalar!(
                "SELECT lease_generation FROM billing_operations WHERE id = $1",
                to_uuid(live.ulid())
            )
            .fetch_one(&l.pool)
            .await
            .unwrap()
        };
        let before = generation().await;
        assert_eq!(
            b.resolve_as(&admin, live, money("0.20"), serde_json::json!({}))
                .await
                .unwrap_err(),
            BillingError::InvalidTransition {
                from: "dispatched",
                event: "take_over"
            }
        );
        assert_eq!(
            b.resolve_not_executed_as(&admin, live, serde_json::json!({}))
                .await
                .unwrap_err(),
            BillingError::InvalidTransition {
                from: "dispatched",
                event: "take_over"
            }
        );
        assert_eq!(generation().await, before);
        assert_eq!(l.state(live).await, "dispatched");
        let usage = Usage {
            input_uncached: 100,
            output_text: 10,
            ..Usage::default()
        };
        assert!(matches!(
            settle_end(
                &l,
                Some(live_lease),
                live,
                CallEnd::CompletedWithUsage,
                llm_detail(&l, deployment, usage),
                &pricing(&l, &entry, at),
            )
            .await
            .unwrap(),
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                ..
            }
        ));
        // An unknown operation is forbidden to a role without the permission, not found to one
        // with it.
        let unknown = OperationId::new(Ulid::new());
        assert_eq!(
            b.resolve_as(
                &subject(user, Role::OrgAdmin, RoleScope::Org(org)),
                unknown,
                Money::ZERO,
                serde_json::json!({})
            )
            .await
            .unwrap_err(),
            BillingError::Forbidden
        );
        assert_eq!(
            b.resolve_as(&admin, unknown, Money::ZERO, serde_json::json!({}))
                .await
                .unwrap_err(),
            BillingError::NotFound(unknown)
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn budget_adjustment_raises_available() {
    bounded(async {
        let cap = SpanCapture::install();
        let l = Ledger::open("app_billing_budget_adjustment", 2).await;
        let team = || vec![l.budget(ScopeKind::Team, monthly("1.00"))];
        let first = l.repo.admit(l.batch(team(), "1.00")).await.unwrap().ops[0].id;
        let lease = l
            .repo
            .dispatch(&[first], InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;
        settle_item(
            &l,
            Some(lease),
            settlement(&l, first, money("1.00"), SettlementBasis::Authoritative),
        )
        .await
        .unwrap();
        assert_eq!(
            l.repo.admit(l.batch(team(), "0.40")).await.unwrap_err(),
            AdmitError::BudgetExceeded {
                scope: l.scope(ScopeKind::Team),
                available: Money::ZERO,
            }
        );
        let events = l.count(Table::SpendEvents).await;
        let account = AccountKey {
            scope: l.scope(ScopeKind::Team),
            period: BudgetPeriod::Month,
            period_start: l.current_month().await.parse().unwrap(),
        };
        l.repo
            .adjust_budget(
                account,
                money("0.50"),
                "contract renewal".to_owned(),
                UserId::new(l.tenant.user),
                None,
            )
            .await
            .unwrap();
        l.repo.admit(l.batch(team(), "0.40")).await.unwrap();
        let adjustments =
            sqlx::query!("SELECT amount, reason, actor_user_id FROM budget_adjustments")
                .fetch_all(&l.pool)
                .await
                .unwrap();
        assert_eq!(adjustments.len(), 1);
        assert_eq!(adjustments[0].amount, dec("0.50"));
        assert_eq!(adjustments[0].reason, "contract renewal");
        assert_eq!(adjustments[0].actor_user_id, to_uuid(l.tenant.user));
        let row = sqlx::query!(
            "SELECT adjustments, policy_version FROM budget_accounts WHERE scope_kind = 'team'"
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!((row.adjustments, row.policy_version), (dec("0.50"), 1));
        let audit = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_outbox WHERE kind = 'admin_audit'"#
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(audit, 1);
        let logged = sqlx::query!(
            "SELECT a.org_id, a.details, o.team_id, o.metadata
               FROM audit_log a JOIN event_outbox o ON o.event_id = a.id
              WHERE a.action = 'budget.adjust'"
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(logged.org_id, Some(to_uuid(l.tenant.org)));
        assert_eq!(logged.team_id, Some(to_uuid(l.tenant.team)));
        assert_eq!(
            logged.details["amount"],
            serde_json::to_value(money("0.50")).unwrap()
        );
        assert_eq!(logged.details["reason"], "contract renewal");
        assert_eq!(
            logged.metadata["amount"],
            serde_json::to_value(money("0.50")).unwrap()
        );
        assert_eq!(logged.metadata["reason"], "contract renewal");
        assert_eq!(logged.metadata["action"], "budget.adjust");
        assert_eq!(
            statement_counts(&cap, "billing.adjust_txn"),
            vec![counted(4, 2)]
        );
        assert_eq!(l.count(Table::SpendEvents).await, events);
        // A non-positive adjustment is rejected; an account that does not exist is not created.
        let zero = AccountKey {
            scope: l.scope(ScopeKind::Team),
            period: BudgetPeriod::Month,
            period_start: l.current_month().await.parse().unwrap(),
        };
        assert!(matches!(
            l.repo
                .adjust_budget(
                    zero,
                    Money::ZERO,
                    "x".to_owned(),
                    UserId::new(l.tenant.user),
                    None,
                )
                .await
                .unwrap_err(),
            BillingError::InvalidBatch(_)
        ));
        let missing = AccountKey {
            scope: l.scope(ScopeKind::Org),
            period: BudgetPeriod::Month,
            period_start: l.current_month().await.parse().unwrap(),
        };
        assert!(matches!(
            l.repo
                .adjust_budget(
                    missing,
                    money("0.50"),
                    "x".to_owned(),
                    UserId::new(l.tenant.user),
                    None,
                )
                .await
                .unwrap_err(),
            BillingError::AccountNotFound(_)
        ));
        l.close().await;
    })
    .await;
}

/// §8.7.1: `settle_item_for_end` refuses a partial end (it settles with its evidence through
/// `settle_item_partial`), and a call never sent upstream (`NotInvoked`) settles at zero as
/// `proven_zero`.
#[tokio::test]
async fn settle_item_for_end_routes_partial_and_not_invoked_ends() {
    bounded(async {
        let l = Ledger::open("app_billing_end_routes", 2).await;
        let entry = gpt4o();
        let deployment = l.deployment().await;
        let (op, at, lease) = dispatched(&l, "0.50", deployment).await;
        let partial = CallEnd::Partial {
            reason: PartialReason::ClientCancelled,
        };
        assert_eq!(
            settle_end(
                &l,
                Some(lease),
                op,
                partial,
                llm_detail(&l, deployment, Usage::default()),
                &pricing(&l, &entry, at),
            )
            .await
            .unwrap_err(),
            BillingError::InvalidBatch("a partial call end settles with its evidence")
        );
        assert_eq!(l.state(op).await, "dispatched");
        let outcome = settle_end(
            &l,
            Some(lease),
            op,
            CallEnd::NotInvoked,
            llm_detail(&l, deployment, Usage::default()),
            &pricing(&l, &entry, at),
        )
        .await
        .unwrap();
        assert_eq!(outcome, applied(BillingOpState::Settled, Money::ZERO));
        assert_eq!(basis(&l.pool, op).await.as_deref(), Some("proven_zero"));
        l.close().await;
    })
    .await;
}

/// M1 for every metered detail kind: partial evidence replaces the usage of a service call and
/// of a storage accrual as it does for a model call, and is priced; a tool call has no metered
/// usage, so neither its partial end nor a metered settlement can price it.
#[tokio::test]
async fn partial_evidence_and_pricing_by_detail_kind() {
    bounded(async {
        let l = Ledger::open("app_billing_detail_kinds", 2).await;
        let entry = gpt4o();
        let deployment = l.deployment().await;
        let evidence = || PartialEvidence {
            observed_input: Some(1200),
            forwarded_output: 300,
            safety_factor: SafetyFactor::DEFAULT,
            reason: PartialReason::StreamInterrupted,
        };
        let service = UsageDetail::Service {
            family: EndpointFamily::Responses,
            target: TargetRef::ModelGroup(l.group),
            deployment: Some(deployment),
            provider: "openai".to_owned(),
            usage: Usage::default(),
        };
        let storage = UsageDetail::Storage {
            resource: ContainerId::new(Ulid::new()),
            day: jiff::civil::date(2026, 11, 2),
            usage: Usage::default(),
        };
        for (detail, kind) in [(service, "service"), (storage, "storage")] {
            let (op, at, lease) = dispatched(&l, "0.50", deployment).await;
            let outcome = settle_partial(
                &l,
                Some(lease),
                op,
                evidence(),
                900,
                detail,
                &pricing(&l, &entry, at),
            )
            .await
            .unwrap();
            assert!(
                matches!(
                    outcome,
                    SettleOutcome::Applied { state: BillingOpState::Settled, amount }
                        if amount > Money::ZERO
                ),
                "{kind}: {outcome:?}"
            );
            let (saved, _) = spend_event(&l.pool, op).await;
            assert_eq!(saved[kind]["usage"]["input_uncached"], 1200, "{kind}");
            assert_eq!(saved[kind]["usage"]["output_text"], 360, "{kind}");
        }
        let tool = UsageDetail::Tool {
            mcp_server: McpServerId::new(Ulid::new()),
            tool: McpToolId::new(Ulid::new()),
            calls: 1,
        };
        let (op, at, lease) = dispatched(&l, "0.50", deployment).await;
        assert_eq!(
            settle_partial(
                &l,
                Some(lease),
                op,
                evidence(),
                900,
                tool.clone(),
                &pricing(&l, &entry, at),
            )
            .await
            .unwrap_err(),
            BillingError::InvalidBatch("a tool call has no metered usage")
        );
        assert_eq!(
            settle_end(
                &l,
                Some(lease),
                op,
                CallEnd::CompletedWithUsage,
                tool,
                &pricing(&l, &entry, at),
            )
            .await
            .unwrap_err(),
            BillingError::InvalidBatch("a tool call is priced by its price contract")
        );
        assert_eq!(l.state(op).await, "dispatched");
        l.close().await;
    })
    .await;
}

/// R10: a resolution names the user who made it. A key acting for its owner resolves as that
/// user; an ownerless key and the master key are refused even with a platform grant, and nothing
/// is written.
#[tokio::test]
async fn resolution_requires_a_user_behind_the_caller() {
    bounded(async {
        let l = Ledger::open("app_billing_resolve_callers", 2).await;
        let b = resolution(&l);
        let entry = gpt4o();
        let deployment = l.deployment().await;
        let user = UserId::new(l.tenant.user);
        let platform = |role| RoleGrant {
            role,
            scope: RoleScope::Platform,
        };
        let key = |owner_user| Caller::Key {
            key: ApiKeyId::new(Ulid::new()),
            owner_user,
            scopes: BTreeSet::from([KeyScope::AdminWrite]),
        };
        let cases = [
            (key(Some(user)), platform(Role::BillingAdmin), true),
            (key(None), platform(Role::BillingAdmin), false),
            (Caller::MasterKey, platform(Role::PlatformAdmin), false),
        ];
        for (caller, grant, allowed) in cases {
            let actor = Subject {
                caller,
                grants: vec![grant],
            };
            let (op, at, lease) = dispatched(&l, "0.50", deployment).await;
            settle_end(
                &l,
                Some(lease),
                op,
                CallEnd::NoEvidence,
                llm_detail(&l, deployment, Usage::default()),
                &pricing(&l, &entry, at),
            )
            .await
            .unwrap();
            let result = b
                .resolve_as(
                    &actor,
                    op,
                    money("0.20"),
                    serde_json::json!({"ticket": "BILL-2"}),
                )
                .await;
            let resolvers = sqlx::query_scalar!(
                "SELECT actor_user_id FROM billing_resolutions WHERE operation_id = $1",
                to_uuid(op.ulid())
            )
            .fetch_all(&l.pool)
            .await
            .unwrap();
            if allowed {
                assert_eq!(
                    result.unwrap(),
                    applied(BillingOpState::Settled, money("0.20")),
                    "{actor:?}"
                );
                assert_eq!(resolvers, vec![to_uuid(user.ulid())]);
            } else {
                assert_eq!(result.unwrap_err(), BillingError::Forbidden, "{actor:?}");
                assert_eq!(l.state(op).await, "uncertain");
                assert!(resolvers.is_empty());
            }
        }
        l.close().await;
    })
    .await;
}

/// A resolution while PostgreSQL is unreachable fails as a persistence error before any
/// authorization decision is taken on a guessed target.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn resolution_reports_unreachable_storage() {
    bounded(async {
        let l = Ledger::open("app_billing_resolve_down", 2).await;
        let quick = l.quick_pools().await;
        let b = ManualResolution::new(
            PgBillingRepo::new(
                &quick,
                BillingConfig {
                    lease_ttl: Duration::from_secs(600),
                    accrual_lookback_days: 7,
                },
                Arc::new(UlidGen),
            ),
            InstanceId::new(Ulid::new()),
        );
        let user = UserId::new(l.tenant.user);
        let admin = subject(user, Role::BillingAdmin, RoleScope::Platform);
        let (closed, _) = l.db.close_to_new_connections().await.unwrap();
        let result = b
            .resolve_as(
                &admin,
                OperationId::new(Ulid::new()),
                money("0.20"),
                serde_json::json!({}),
            )
            .await;
        closed.reopen().await.unwrap();
        assert!(
            matches!(result, Err(BillingError::Persistence(_))),
            "{result:?}"
        );
        quick.close().await.unwrap();
        l.close().await;
    })
    .await;
}

/// An admitted and dispatched one-operation call of `s`'s key, with the admission-time event time
/// of its operation.
async fn dispatched_call(s: &Stack) -> (litellm_app::admission::Ticket, OperationId, Timestamp) {
    let p = s.principal().await;
    let plan = s.plan(None);
    let key = plan.ops[0].key;
    let mut t = s
        .service
        .admit(&p, AdmissionShape::CALL, plan)
        .await
        .unwrap();
    s.service.dispatch(&mut t, &[key]).await.unwrap();
    let op = t.operation(&key).unwrap();
    let at = t
        .operations()
        .iter()
        .find(|admitted| admitted.id == op)
        .unwrap()
        .event_at;
    (t, op, at)
}

/// The admission-time pricing of `entry` for a call of `s` admitted at `at`.
fn stack_pricing<'a>(s: &Stack, entry: &'a CatalogEntry, at: Timestamp) -> Pricing<'a> {
    Pricing {
        prices: &entry.lowered.prices,
        adjustments: &entry.lowered.adjustments,
        ctx: PricingContext {
            at,
            explicit_cache: false,
            price_version: s.price,
        },
    }
}

/// An LLM usage detail of `s`'s group and deployment.
fn stack_detail(s: &Stack, usage: Usage) -> UsageDetail {
    UsageDetail::Llm {
        requested_group: s.group,
        served_group: s.group,
        deployment: s.deployment,
        provider: "openai".to_owned(),
        captured_model: None,
        usage,
        cache_hit: false,
    }
}

/// D4: the item of a proven-zero end (a declared no-charge error before the commit point, a call
/// never sent upstream) costs nothing and settles at zero as `proven_zero` through
/// `AdmissionService::settle`; a partial end is refused before anything is written.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn settle_item_for_end_proven_zero_is_zero_cost() {
    bounded(async {
        let s = Stack::open("billing_item_proven_zero", Setup::default()).await;
        let entry = gpt4o();
        let cases = [
            (
                CallEnd::ErrorBeforeCommit {
                    no_charge_declared: true,
                },
                BillingEvent::Settle {
                    basis: SettlementBasis::ProvenZero,
                },
            ),
            (CallEnd::NotInvoked, BillingEvent::SettleNotInvoked),
        ];
        for (end, event) in cases {
            let (t, op, at) = dispatched_call(&s).await;
            let partial = CallEnd::Partial {
                reason: PartialReason::ClientCancelled,
            };
            assert_eq!(
                settle_item_for_end(
                    op,
                    partial,
                    stack_detail(&s, Usage::default()),
                    &stack_pricing(&s, &entry, at),
                )
                .unwrap_err(),
                BillingError::InvalidBatch("a partial call end settles with its evidence")
            );
            let item = settle_item_for_end(
                op,
                end,
                stack_detail(&s, Usage::default()),
                &stack_pricing(&s, &entry, at),
            )
            .unwrap();
            assert_eq!((item.op, &item.event), (op, &event), "{end:?}");
            assert_eq!(item.cost.total, Money::ZERO, "{end:?}");
            assert_eq!(item.cost.price_version, s.price, "{end:?}");
            assert!(item.evidence.is_none(), "{end:?}");
            let settled = s.service.settle(t, vec![item], 0).await.unwrap();
            assert_eq!(
                settled.items[0].outcome,
                applied(BillingOpState::Settled, Money::ZERO),
                "{end:?}"
            );
            assert_eq!(
                basis(&s.fx.h.pool, op).await.as_deref(),
                Some("proven_zero"),
                "{end:?}"
            );
        }
        s.close().await;
    })
    .await;
}

/// M1 through `AdmissionService::settle` (D4): the item of a cut stream prices the upstream's
/// reported input (1200) and the forwarded output times the safety factor (300 → 360), records
/// an estimated usage source, and carries its evidence into the spend event; without a reported
/// input the admitted prompt (900) is used.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn settle_item_partial_prices_partial_usage() {
    bounded(async {
        let s = Stack::open("billing_item_partial", Setup::default()).await;
        let entry = gpt4o();
        let cases = [(Some(1200), 300, 1200, 360), (None, 10, 900, 12)];
        for (observed_input, forwarded_output, input, output) in cases {
            let (t, op, at) = dispatched_call(&s).await;
            let evidence = PartialEvidence {
                observed_input,
                forwarded_output,
                safety_factor: SafetyFactor::DEFAULT,
                reason: PartialReason::ClientCancelled,
            };
            let item = settle_item_partial(
                op,
                evidence,
                900,
                stack_detail(&s, Usage::default()),
                &stack_pricing(&s, &entry, at),
            )
            .unwrap();
            assert_eq!(
                item.event,
                BillingEvent::Settle {
                    basis: SettlementBasis::PartialEvidence
                }
            );
            assert!(item.cost.total > Money::ZERO);
            let settled = s.service.settle(t, vec![item], input).await.unwrap();
            assert!(matches!(
                settled.items[0].outcome,
                SettleOutcome::Applied { state: BillingOpState::Settled, amount }
                    if amount > Money::ZERO
            ));
            assert_eq!(
                basis(&s.fx.h.pool, op).await.as_deref(),
                Some("partial_evidence")
            );
            let (detail, saved) = spend_event(&s.fx.h.pool, op).await;
            assert_eq!(detail["llm"]["usage"]["input_uncached"], input);
            assert_eq!(detail["llm"]["usage"]["output_text"], output);
            assert_eq!(detail["llm"]["usage"]["usage_source"], "estimated");
            let saved = saved.unwrap();
            assert_eq!(
                saved["observed_input"],
                serde_json::to_value(observed_input).unwrap()
            );
            assert_eq!(saved["forwarded_output"], forwarded_output);
            assert_eq!(
                saved["safety_factor"],
                serde_json::to_value(SafetyFactor::DEFAULT).unwrap()
            );
        }
        s.close().await;
    })
    .await;
}

#[tokio::test]
async fn idempotent_adjustment_credits_once_and_refuses_another_request_on_the_same_key() {
    use litellm_ports::billing::AdjustOutcome;
    use litellm_ports::idempotency::IdempotencyKey;
    bounded(async {
        let l = Ledger::open("app_billing_adjust_idempotent", 2).await;
        l.repo
            .admit(l.batch(vec![l.budget(ScopeKind::Team, monthly("1.00"))], "0.10"))
            .await
            .unwrap();
        let account = AccountKey {
            scope: l.scope(ScopeKind::Team),
            period: BudgetPeriod::Month,
            period_start: l.current_month().await.parse().unwrap(),
        };
        let user = UserId::new(l.tenant.user);
        let key = |digest: u8| IdempotencyKey {
            principal_id: format!("user:{user}"),
            key: "retry-key".to_owned(),
            request_sha256: [digest; 32],
        };
        let credited = || async {
            sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM budget_adjustments"#)
                .fetch_one(&l.pool)
                .await
                .unwrap()
        };
        let first = l
            .repo
            .adjust_budget(
                account.clone(),
                money("0.50"),
                "renewal".to_owned(),
                user,
                Some(&key(1)),
            )
            .await
            .unwrap();
        let AdjustOutcome::Applied { adjustment_id } = first else {
            panic!("the first call applies: {first:?}");
        };
        // The retry credits nothing and names the first credit.
        let again = l
            .repo
            .adjust_budget(
                account.clone(),
                money("0.50"),
                "renewal".to_owned(),
                user,
                Some(&key(1)),
            )
            .await
            .unwrap();
        assert_eq!(
            again,
            AdjustOutcome::Replayed {
                adjustment_id: Some(adjustment_id)
            }
        );
        assert_eq!(credited().await, 1);
        let total = sqlx::query_scalar!(
            r#"SELECT adjustments AS "a!" FROM budget_accounts WHERE scope_kind = 'team'"#
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(total, money("0.50").amount());
        // The same key with another request is refused and credits nothing.
        assert_eq!(
            l.repo
                .adjust_budget(
                    account.clone(),
                    money("9.00"),
                    "other".to_owned(),
                    user,
                    Some(&key(2))
                )
                .await
                .unwrap_err(),
            BillingError::IdempotencyMismatch
        );
        assert_eq!(credited().await, 1);
        // A failed write leaves no record: a missing account does not burn the key.
        let missing = AccountKey {
            scope: litellm_domain::limits::LimitScope::owner(
                ScopeKind::Team,
                Ulid::new().to_string(),
            ),
            ..account
        };
        let other_key = IdempotencyKey {
            key: "never-committed".to_owned(),
            ..key(3)
        };
        assert!(matches!(
            l.repo
                .adjust_budget(
                    missing,
                    money("1.00"),
                    "x".to_owned(),
                    user,
                    Some(&other_key)
                )
                .await
                .unwrap_err(),
            BillingError::AccountNotFound(_)
        ));
        let records = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM idempotency_keys WHERE key IN ('retry-key', 'never-committed')"#
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(records, 1, "only the committed adjustment holds a key");
    })
    .await;
}
