//! The billing service over the real ledger: the settlement-basis matrix (§8.7.1, §11), partial
//! evidence (M1, M7), the price version fixed at admission (roadmap Review Focus 3), manual
//! resolution and its permission (§8.7.1, R10), and budget adjustments (§8.11.3).

pub(crate) mod crash;
mod live;
mod recovery;

use std::collections::BTreeSet;
use std::time::Duration;

use jiff::Timestamp;
use litellm_app::billing::{Billing, Pricing, settlement_basis_for};
use litellm_domain::authz::{Caller, KeyScope, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::billing::{
    BillingOpState, CallEnd, PartialEvidence, PartialReason, SafetyFactor, SettlementBasis,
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
use ulid::Ulid;

use crate::infra_postgres::billing::{
    Ledger, Table, counted, dec, gpt4o, llm_detail, money, monthly, settlement, statement_counts,
};
use crate::support::bounded;
use litellm_test_suite::spans::SpanCapture;

fn billing(l: &Ledger) -> Billing<PgBillingRepo> {
    Billing::new(l.repo.clone(), InstanceId::new(Ulid::new()))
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
    b: &Billing<PgBillingRepo>,
    bound: &str,
    deployment: DeploymentId,
) -> (OperationId, Timestamp, Lease) {
    let mut batch = l.batch(vec![l.budget(ScopeKind::Team, monthly("10.00"))], bound);
    batch.ops[0].deployment = Some(deployment);
    let op = b.admit(batch).await.unwrap().ops[0].clone();
    let lease = b.dispatch(&[op.id]).await.unwrap().lease;
    (op.id, op.event_at, lease)
}

async fn basis(l: &Ledger, op: OperationId) -> Option<String> {
    sqlx::query_scalar!(
        "SELECT settlement_basis FROM billing_operations WHERE id = $1",
        to_uuid(op.ulid())
    )
    .fetch_one(&l.pool)
    .await
    .unwrap()
}

/// The `detail` and `evidence` of the spend event of `op`.
async fn spend_event(
    l: &Ledger,
    op: OperationId,
) -> (serde_json::Value, Option<serde_json::Value>) {
    let row = sqlx::query!(
        "SELECT detail, evidence FROM spend_events WHERE operation_id = $1",
        to_uuid(op.ulid())
    )
    .fetch_one(&l.pool)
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
        let b = billing(&l);
        let entry = gpt4o();
        let deployment = l.deployment().await;
        let no_charge = CallEnd::ErrorBeforeCommit {
            no_charge_declared: true,
        };

        // ProvenZero: a 429 and a 529 (overloaded) before the commit point, both declared
        // not billed by the adapter contract (R10).
        for status in [429u16, 529] {
            let (op, at, lease) = dispatched(&l, &b, "0.50", deployment).await;
            assert_eq!(settlement_basis_for(no_charge), SettlementBasis::ProvenZero);
            let outcome = b
                .settle_end(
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
            assert_eq!(basis(&l, op).await.as_deref(), Some("proven_zero"), "{status}");
        }

        // PartialEvidence: a Claude Code cancelled stream.
        let cancelled = CallEnd::Partial {
            reason: PartialReason::ClientCancelled,
        };
        assert_eq!(
            settlement_basis_for(cancelled),
            SettlementBasis::PartialEvidence
        );
        let (op, at, lease) = dispatched(&l, &b, "0.50", deployment).await;
        let evidence = PartialEvidence {
            observed_input: Some(1200),
            forwarded_output: 300,
            safety_factor: SafetyFactor::DEFAULT,
            reason: PartialReason::ClientCancelled,
        };
        let outcome = b
            .settle_partial(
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
        assert_eq!(basis(&l, op).await.as_deref(), Some("partial_evidence"));
        let (detail, saved) = spend_event(&l, op).await;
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
        let (op, at, lease) = dispatched(&l, &b, "0.50", deployment).await;
        let estimate = Usage {
            input_uncached: 500,
            output_text: 50,
            ..Usage::estimated()
        };
        b.settle_end(
            Some(lease),
            op,
            CallEnd::CompletedEstimated,
            llm_detail(&l, deployment, estimate),
            &pricing(&l, &entry, at),
        )
        .await
        .unwrap();
        assert_eq!(basis(&l, op).await.as_deref(), Some("contract_estimated"));
        let (detail, _) = spend_event(&l, op).await;
        assert_eq!(detail["llm"]["usage"]["usage_source"], "estimated");
        let (op2, at2, lease2) = dispatched(&l, &b, "0.50", deployment).await;
        assert!(matches!(
            b.settle_end(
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
        b.settle_end(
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
        let (uncertain, at, lease) = dispatched(&l, &b, "0.50", deployment).await;
        assert_eq!(
            b.settle_end(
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
        let b = billing(&l);
        let entry = gpt4o();
        let deployment = l.deployment().await;
        let (op, at, lease) = dispatched(&l, &b, "0.50", deployment).await;
        b.settle_partial(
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
        let (detail, saved) = spend_event(&l, op).await;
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
        let b = billing(&l);
        let entry = gpt4o();
        let deployment = l.deployment().await;
        let (op, at, lease) = dispatched(&l, &b, "0.50", deployment).await;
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
            b.settle_end(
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
        let outcome = b
            .settle_end(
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
        let b = billing(&l);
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
            let (op, at, lease) = dispatched(&l, &b, "0.50", deployment).await;
            b.settle_end(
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
        let (op, at, lease) = dispatched(&l, &b, "0.50", deployment).await;
        b.settle_end(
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
        let (live, at, live_lease) = dispatched(&l, &b, "0.50", deployment).await;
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
            b.settle_end(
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
        let b = billing(&l);
        let team = || vec![l.budget(ScopeKind::Team, monthly("1.00"))];
        let first = b.admit(l.batch(team(), "1.00")).await.unwrap().ops[0].id;
        let lease = b.dispatch(&[first]).await.unwrap().lease;
        b.settle_one(
            Some(lease),
            settlement(&l, first, money("1.00"), SettlementBasis::Authoritative),
        )
        .await
        .unwrap();
        assert_eq!(
            b.admit(l.batch(team(), "0.40")).await.unwrap_err(),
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
            )
            .await
            .unwrap();
        b.admit(l.batch(team(), "0.40")).await.unwrap();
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
                    UserId::new(l.tenant.user)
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
                    UserId::new(l.tenant.user)
                )
                .await
                .unwrap_err(),
            BillingError::AccountNotFound(_)
        ));
        l.close().await;
    })
    .await;
}

/// §8.7.1: `settle_end` refuses a partial end (it settles with its evidence through
/// `settle_partial`), and a call never sent upstream (`NotInvoked`) settles at zero as
/// `proven_zero`.
#[tokio::test]
async fn settle_end_routes_partial_and_not_invoked_ends() {
    bounded(async {
        let l = Ledger::open("app_billing_end_routes", 2).await;
        let b = billing(&l);
        let entry = gpt4o();
        let deployment = l.deployment().await;
        let (op, at, lease) = dispatched(&l, &b, "0.50", deployment).await;
        let partial = CallEnd::Partial {
            reason: PartialReason::ClientCancelled,
        };
        assert_eq!(
            b.settle_end(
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
        let outcome = b
            .settle_end(
                Some(lease),
                op,
                CallEnd::NotInvoked,
                llm_detail(&l, deployment, Usage::default()),
                &pricing(&l, &entry, at),
            )
            .await
            .unwrap();
        assert_eq!(outcome, applied(BillingOpState::Settled, Money::ZERO));
        assert_eq!(basis(&l, op).await.as_deref(), Some("proven_zero"));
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
        let b = billing(&l);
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
            let (op, at, lease) = dispatched(&l, &b, "0.50", deployment).await;
            let outcome = b
                .settle_partial(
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
            let (saved, _) = spend_event(&l, op).await;
            assert_eq!(saved[kind]["usage"]["input_uncached"], 1200, "{kind}");
            assert_eq!(saved[kind]["usage"]["output_text"], 360, "{kind}");
        }
        let tool = UsageDetail::Tool {
            mcp_server: McpServerId::new(Ulid::new()),
            tool: McpToolId::new(Ulid::new()),
            calls: 1,
        };
        let (op, at, lease) = dispatched(&l, &b, "0.50", deployment).await;
        assert_eq!(
            b.settle_partial(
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
            b.settle_end(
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
        let b = billing(&l);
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
            let (op, at, lease) = dispatched(&l, &b, "0.50", deployment).await;
            b.settle_end(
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
        let b = Billing::new(
            PgBillingRepo::new(
                &quick,
                BillingConfig {
                    lease_ttl: Duration::from_secs(600),
                    accrual_lookback_days: 7,
                },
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
