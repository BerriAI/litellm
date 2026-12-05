//! Admission, dispatch and settlement transactions (§8.2, §8.7, D3–D6, D22; adr_007 §1).

use jiff::Timestamp;
use litellm_domain::billing::{
    AttachedRole, BillingEvent, BillingOpState, ChargePolicy, OperationRole, SettlementBasis, Slot,
};
use litellm_domain::cost::version::OverridesRevision;
use litellm_domain::ids::{
    DeploymentId, GuardrailId, InstanceId, MembershipId, OperationId, RequestId, TagId,
};
use litellm_domain::limits::ScopeKind;
use litellm_domain::limits::{Budget, BudgetPeriod, LimitScope, period_start};
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_infra_postgres::billing::{LimitCopy, refresh_limit_copies};
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::billing::{
    AdmitError, BillingError, BillingRepo, BudgetScope, Lease, OperationKey, SettleItem,
    SettleOutcome, SettlementBatch,
};
use litellm_test_suite::spans::SpanCapture;
use litellm_test_suite::tenant::TenantFixture;
use rust_decimal::Decimal;
use ulid::Ulid;

use super::{
    LEASE_TTL, Ledger, Table, bounded, dec, gpt4o_cost, money, monthly, settle_item, settlement,
    statement_counts,
};

/// An authoritative settlement of `gpt-4o` with 1000 uncached input and 100 output tokens,
/// priced by the domain `apply` against the real embedded catalog entry.
fn gpt4o_settlement(l: &Ledger, op: OperationId, event_at: Timestamp) -> SettleItem {
    let usage = Usage {
        input_uncached: 1000,
        output_text: 100,
        ..Usage::default()
    };
    let cost = gpt4o_cost(l, &usage, event_at);
    assert!(cost.total > Money::ZERO);
    SettleItem {
        op,
        event: BillingEvent::Settle {
            basis: SettlementBasis::Authoritative,
        },
        usage_detail: UsageDetail::Llm {
            requested_group: l.group,
            served_group: l.group,
            deployment: DeploymentId::new(Ulid::new()),
            provider: "openai".to_owned(),
            captured_model: None,
            usage,
            cache_hit: false,
        },
        cost,
        evidence: None,
        meta: Default::default(),
        free_quota: None,
        settle_at_reservation: None,
    }
}

#[tokio::test]
async fn admit_creates_reserved_operation_and_reservations() {
    bounded(async {
        let l = Ledger::open("billing_admit_creates", 2).await;
        let batch = l.batch(
            vec![
                l.budget(ScopeKind::Key, monthly("10.00")),
                l.budget(ScopeKind::Team, monthly("10.00")),
            ],
            "0.50",
        );
        let admitted = l.repo.admit(batch).await.unwrap();
        assert_eq!(admitted.ops.len(), 1);
        let op = &admitted.ops[0];
        assert!(!op.replayed);
        let month = l.current_month().await;
        for kind in [ScopeKind::Key, ScopeKind::Team] {
            let accounts = l.accounts(kind, &l.scope(kind).id).await;
            assert_eq!(accounts.len(), 1);
            assert_eq!(accounts[0].0, month);
            assert_eq!(accounts[0].1, dec("0.50"));
            assert_eq!(accounts[0].2, dec("0"));
            assert_eq!(accounts[0].3, Some(dec("10.00")));
        }
        let held = sqlx::query!(
            "SELECT amount, state FROM budget_reservations WHERE operation_id = $1",
            to_uuid(op.id.ulid())
        )
        .fetch_all(&l.pool)
        .await
        .unwrap();
        assert_eq!(held.len(), 2);
        assert!(
            held.iter()
                .all(|r| r.state == "held" && r.amount == dec("0.50"))
        );
        let row = sqlx::query!(
            r#"SELECT state, event_at = period_anchor AS "same!",
                      (extract(epoch FROM event_at) * 1000000)::bigint AS "event_at_us!"
                 FROM billing_operations WHERE id = $1"#,
            to_uuid(op.id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(row.state, "reserved");
        assert!(row.same);
        assert_eq!(row.event_at_us, op.event_at.as_microsecond());
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn admit_statement_counts_match_adr_007() {
    bounded(async {
        let cap = SpanCapture::install();
        let l = Ledger::open("billing_statement_counts", 2).await;
        let budgets = vec![
            l.budget(ScopeKind::Key, monthly("10.00")),
            l.budget(ScopeKind::Team, monthly("10.00")),
        ];
        let admitted = l.repo.admit(l.batch(budgets, "0.50")).await.unwrap();
        l.repo.admit(l.batch(Vec::new(), "0.50")).await.unwrap();
        let op = &admitted.ops[0];
        let dispatched = l
            .repo
            .dispatch(&[op.id], InstanceId::new(Ulid::new()))
            .await
            .unwrap();
        l.repo
            .settle(SettlementBatch {
                effects: Vec::new(),
                release: Vec::new(),
                lease: Some(dispatched.lease),
                items: vec![gpt4o_settlement(&l, op.id, op.event_at)],
            })
            .await
            .unwrap();
        let pair = |a: &str, b: &str| (a.to_owned(), b.to_owned());
        assert_eq!(
            statement_counts(&cap, "billing.admit_txn"),
            vec![pair("5", "1"), pair("2", "0")]
        );
        assert_eq!(
            statement_counts(&cap, "billing.dispatch_txn"),
            vec![pair("2", "0")]
        );
        assert_eq!(
            statement_counts(&cap, "billing.settle_txn"),
            vec![pair("5", "2")]
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn replayed_admission_reserves_nothing() {
    bounded(async {
        let cap = SpanCapture::install();
        let l = Ledger::open("billing_replayed_admission", 2).await;
        let batch = l.batch(
            vec![
                l.budget(ScopeKind::Key, monthly("10.00")),
                l.budget(ScopeKind::Team, monthly("10.00")),
            ],
            "0.50",
        );
        let first = l.repo.admit(batch.clone()).await.unwrap();
        let again = l.repo.admit(batch).await.unwrap();
        assert_eq!(again.ops.len(), 1);
        assert!(again.ops[0].replayed);
        assert_eq!(again.ops[0].id, first.ops[0].id);
        assert_eq!(again.ops[0].event_at, first.ops[0].event_at);
        assert_eq!(l.reserved(ScopeKind::Key).await, dec("0.50"));
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("0.50"));
        assert_eq!(l.count(Table::Operations).await, 1);
        assert_eq!(l.count(Table::Reservations).await, 2);
        assert_eq!(
            statement_counts(&cap, "billing.admit_txn")[1],
            ("2".to_owned(), "0".to_owned())
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn budget_exceeded_rolls_back_everything() {
    bounded(async {
        let l = Ledger::open("billing_budget_exceeded", 2).await;
        l.repo
            .admit(l.batch(vec![l.budget(ScopeKind::Key, monthly("10.00"))], "0.20"))
            .await
            .unwrap();
        let err = l
            .repo
            .admit(l.batch(
                vec![
                    l.budget(ScopeKind::Key, monthly("10.00")),
                    l.budget(ScopeKind::Team, monthly("0.30")),
                ],
                "0.50",
            ))
            .await
            .unwrap_err();
        assert_eq!(
            err,
            AdmitError::BudgetExceeded {
                scope: l.scope(ScopeKind::Team),
                available: money("0.30"),
            }
        );
        assert_eq!(l.count(Table::Operations).await, 1);
        assert_eq!(l.count(Table::Reservations).await, 1);
        assert_eq!(l.reserved(ScopeKind::Key).await, dec("0.20"));
        assert!(
            l.accounts(ScopeKind::Team, &l.scope(ScopeKind::Team).id)
                .await
                .is_empty()
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn metered_only_does_not_touch_accounts() {
    bounded(async {
        let l = Ledger::open("billing_metered_only", 2).await;
        let mut batch = l.batch(
            vec![
                l.budget(ScopeKind::Key, monthly("10.00")),
                l.budget(ScopeKind::Team, monthly("10.00")),
            ],
            "0.50",
        );
        batch.ops[0].charge = ChargePolicy::MeteredOnly;
        let admitted = l.repo.admit(batch).await.unwrap();
        assert!(!admitted.ops[0].replayed);
        assert_eq!(l.count(Table::Reservations).await, 0);
        assert_eq!(l.count(Table::Accounts).await, 0);
        let charge = sqlx::query_scalar!(
            "SELECT charge_policy FROM billing_operations WHERE id = $1",
            to_uuid(admitted.ops[0].id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(charge, "metered_only");
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn refresh_limit_copies_updates_current_period_accounts() {
    bounded(async {
        let l = Ledger::open("billing_refresh_limit_copies", 2).await;
        let team = l.scope(ScopeKind::Team);
        l.repo
            .admit(l.batch(vec![l.budget(ScopeKind::Team, monthly("1.00"))], "0.10"))
            .await
            .unwrap();
        let other = TenantFixture::insert_org_team_key(&l.pool).await.unwrap();
        let other_team = super::scope_of(other, ScopeKind::Team);
        let mut batch = l.batch(Vec::new(), "0.10");
        batch.attribution = l.attribution(other);
        batch.budgets = vec![litellm_ports::billing::BudgetScope {
            scope: other_team.clone(),
            budget: monthly("1.00"),
            policy_version: 1,
        }];
        l.repo.admit(batch).await.unwrap();

        let mut tx = l.pool.begin().await.unwrap();
        let updated = refresh_limit_copies(
            &mut tx,
            &[LimitCopy {
                scope: &team,
                budget: Some(monthly("0.50")),
            }],
            2,
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
        assert_eq!(updated, 1);
        let mine = l.accounts(ScopeKind::Team, &team.id).await;
        assert_eq!((mine[0].3, mine[0].4), (Some(dec("0.50")), 2));
        assert_eq!(mine[0].1, dec("0.10"));
        let theirs = l.accounts(ScopeKind::Team, &other_team.id).await;
        assert_eq!((theirs[0].3, theirs[0].4), (Some(dec("1.00")), 1));
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn dispatch_then_settle_authoritative() {
    bounded(async {
        let l = Ledger::open("billing_dispatch_settle", 2).await;
        let owner = InstanceId::new(Ulid::new());
        let mut batch = l.batch(
            vec![
                l.budget(ScopeKind::Key, monthly("10.00")),
                l.budget(ScopeKind::Team, monthly("10.00")),
            ],
            "0.50",
        );
        let tag = TagId::new(Ulid::new());
        let membership = MembershipId::new(Ulid::new());
        batch.attribution.tags = vec![(tag, "prod".to_owned())];
        batch.attribution.membership = Some(membership);
        let admitted = l.repo.admit(batch).await.unwrap();
        let op = &admitted.ops[0];
        let dispatched = l.repo.dispatch(&[op.id], owner).await.unwrap();
        assert_eq!(
            dispatched.lease,
            Lease {
                owner,
                generation: 1
            }
        );
        let lease = sqlx::query!(
            r#"SELECT state, lease_generation, lease_owner,
                      (extract(epoch FROM lease_until - dispatched_at) * 1000000)::bigint
                        AS "ttl_us!",
                      (extract(epoch FROM lease_until) * 1000000)::bigint AS "until_us!"
                 FROM billing_operations WHERE id = $1"#,
            to_uuid(op.id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(lease.state, "dispatched");
        assert_eq!(lease.lease_generation, 1);
        assert_eq!(lease.lease_owner, Some(to_uuid(owner.ulid())));
        assert_eq!(
            lease.ttl_us,
            i64::try_from(LEASE_TTL.as_micros()).unwrap()
        );
        assert_eq!(lease.until_us, dispatched.lease_until.as_microsecond());

        let item = gpt4o_settlement(&l, op.id, op.event_at);
        let a = item.cost.total;
        let outcome = settle_item(&l, Some(dispatched.lease), item)
            .await
            .unwrap();
        assert_eq!(
            outcome,
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount: a
            }
        );
        for kind in [ScopeKind::Key, ScopeKind::Team] {
            let accounts = l.accounts(kind, &l.scope(kind).id).await;
            assert_eq!((accounts[0].1, accounts[0].2), (dec("0"), a.amount()));
        }
        let ev = sqlx::query!(
            r#"SELECT e.cost, e.status, e.settlement_basis, e.event_at = o.event_at AS "same!",
                      e.event_id = o.event_id AS "same_id!"
                 FROM spend_events e JOIN billing_operations o ON o.id = e.operation_id"#
        )
        .fetch_all(&l.pool)
        .await
        .unwrap();
        assert_eq!(ev.len(), 1);
        assert!(ev[0].same && ev[0].same_id);
        assert_eq!(ev[0].cost, a.amount());
        assert_eq!(ev[0].settlement_basis.as_deref(), Some("authoritative"));
        let op_row = sqlx::query!(
            "SELECT state, settlement_basis, settled_amount FROM billing_operations WHERE id = $1",
            to_uuid(op.id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(op_row.state, "settled");
        assert_eq!(op_row.settled_amount, Some(a.amount()));
        let held = sqlx::query_scalar!(
            "SELECT count(*) FROM budget_reservations WHERE state = 'settled' AND settled_amount = $1",
            a.amount()
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(held, Some(2));

        // key, team, org, org_team + membership, tag; each by day and month.
        assert_eq!(l.count(Table::Rollups).await, (4 + 2) * 2);
        for (scope_type, scope_id) in [
            ("tag", tag.to_string()),
            ("membership", membership.to_string()),
        ] {
            let rows = sqlx::query!(
                "SELECT period_type, cost, requests FROM spend_rollups
                  WHERE scope_type = $1 AND scope_id = $2 ORDER BY period_type",
                scope_type,
                scope_id
            )
            .fetch_all(&l.pool)
            .await
            .unwrap();
            assert_eq!(rows.len(), 2, "{scope_type} rollups");
            assert!(rows.iter().all(|r| r.cost == a.amount() && r.requests == 1));
        }
        let org_month = sqlx::query!(
            "SELECT cost, input_tokens, output_tokens, requests, provider FROM spend_rollups
              WHERE scope_type = 'org' AND scope_id = $1 AND period_type = 'month'",
            l.tenant.org.to_string()
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(org_month.cost, a.amount());
        assert_eq!(org_month.input_tokens, 1000);
        assert_eq!(org_month.output_tokens, 100);
        assert_eq!(org_month.requests, 1);
        assert_eq!(org_month.provider, "openai");
        let outbox = sqlx::query!("SELECT kind, metadata FROM event_outbox")
            .fetch_all(&l.pool)
            .await
            .unwrap();
        assert_eq!(outbox.len(), 1);
        assert_eq!(outbox[0].kind, "usage");
        assert_eq!(
            outbox[0].metadata["operation_id"],
            serde_json::json!(op.id.to_string())
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn duplicate_settle_is_existing() {
    bounded(async {
        let l = Ledger::open("billing_duplicate_settle", 2).await;
        let admitted = l
            .repo
            .admit(l.batch(vec![l.budget(ScopeKind::Team, monthly("10.00"))], "0.50"))
            .await
            .unwrap();
        let op = &admitted.ops[0];
        let lease = l
            .repo
            .dispatch(&[op.id], InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;
        let item = gpt4o_settlement(&l, op.id, op.event_at);
        let a = item.cost.total;
        settle_item(&l, Some(lease), item.clone()).await.unwrap();
        let counts = [
            l.count(Table::SpendEvents).await,
            l.count(Table::Rollups).await,
            l.count(Table::Outbox).await,
        ];
        let again = settle_item(&l, Some(lease), item).await.unwrap();
        assert_eq!(
            again,
            SettleOutcome::Existing {
                state: BillingOpState::Settled,
                amount: Some(a)
            }
        );
        assert_eq!(
            [
                l.count(Table::SpendEvents).await,
                l.count(Table::Rollups).await,
                l.count(Table::Outbox).await,
            ],
            counts
        );
        assert_eq!(counts, [1, 4 * 2, 1]);
        let accounts = l
            .accounts(ScopeKind::Team, &l.scope(ScopeKind::Team).id)
            .await;
        assert_eq!((accounts[0].1, accounts[0].2), (dec("0"), a.amount()));
        let org_month = sqlx::query_scalar!(
            "SELECT cost FROM spend_rollups
              WHERE scope_type = 'org' AND scope_id = $1 AND period_type = 'month'",
            l.tenant.org.to_string()
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(org_month, a.amount());
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn stale_generation_is_rejected() {
    bounded(async {
        let l = Ledger::open("billing_stale_generation", 2).await;
        let admitted = l
            .repo
            .admit(l.batch(vec![l.budget(ScopeKind::Team, monthly("10.00"))], "0.50"))
            .await
            .unwrap();
        let op = &admitted.ops[0];
        let owner = InstanceId::new(Ulid::new());
        l.repo.dispatch(&[op.id], owner).await.unwrap();
        let err = l
            .repo
            .settle(SettlementBatch {
                effects: Vec::new(),
                release: Vec::new(),
                lease: Some(Lease {
                    owner,
                    generation: 0,
                }),
                items: vec![gpt4o_settlement(&l, op.id, op.event_at)],
            })
            .await
            .unwrap_err();
        assert_eq!(
            err,
            BillingError::StaleGeneration {
                presented: 0,
                current: 1
            }
        );
        let state = sqlx::query_scalar!(
            "SELECT state FROM billing_operations WHERE id = $1",
            to_uuid(op.id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(state, "dispatched");
        assert_eq!(l.count(Table::SpendEvents).await, 0);
        assert_eq!(l.count(Table::Outbox).await, 0);
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("0.50"));
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn resource_budgets_reserve_and_settle_only_their_own_operations() {
    bounded(async {
        let l = Ledger::open("billing_resource_budgets", 2).await;
        let guardrail = GuardrailId::new(Ulid::new());
        let key = l.scope(ScopeKind::Key);
        let on_group = key.clone().with_resource(ResourceRef::ModelGroup(l.group));
        let on_guardrail = key.with_resource(ResourceRef::Guardrail(guardrail));
        let budget = |scope: &LimitScope| BudgetScope {
            scope: scope.clone(),
            budget: monthly("10.00"),
            policy_version: 1,
        };
        let mut batch = l.batch(vec![budget(&on_group), budget(&on_guardrail)], "0.50");
        let mut guard = l.op(batch.request_id, 0, "0.10", ChargePolicy::Billable);
        guard.key.slot = Slot(1);
        guard.role = OperationRole::Attached(AttachedRole::GuardrailPre);
        guard.resource = ResourceRef::Guardrail(guardrail);
        batch.ops.push(guard);
        let admitted = l.repo.admit(batch).await.unwrap();
        assert_eq!(l.resource_account(&on_group).await, (dec("0.50"), dec("0")));
        assert_eq!(
            l.resource_account(&on_guardrail).await,
            (dec("0.10"), dec("0"))
        );
        assert_eq!(l.count(Table::Reservations).await, 2);
        let ids = [admitted.ops[0].id, admitted.ops[1].id];
        let lease = l
            .repo
            .dispatch(&ids, InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;
        l.repo
            .settle(SettlementBatch {
                effects: Vec::new(),
                release: Vec::new(),
                lease: Some(lease),
                items: vec![
                    settlement(&l, ids[0], money("0.30"), SettlementBasis::Authoritative),
                    settlement(&l, ids[1], money("0.05"), SettlementBasis::Authoritative),
                ],
            })
            .await
            .unwrap();
        assert_eq!(l.resource_account(&on_group).await, (dec("0"), dec("0.30")));
        assert_eq!(
            l.resource_account(&on_guardrail).await,
            (dec("0"), dec("0.05"))
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_server_budget_counts_the_calls_of_its_server_and_no_other_operation() {
    bounded(async {
        let l = Ledger::open("billing_server_budget", 2).await;
        let (server, other) = (
            litellm_domain::ids::McpServerId::new(Ulid::new()),
            litellm_domain::ids::McpServerId::new(Ulid::new()),
        );
        let on_server = l
            .scope(ScopeKind::Key)
            .with_resource(ResourceRef::McpServer(server));
        let budget = BudgetScope {
            scope: on_server.clone(),
            budget: monthly("10.00"),
            policy_version: 1,
        };
        let mut batch = l.batch(vec![budget], "0.50");
        let tool_call = |l: &Ledger,
                         batch: &litellm_ports::billing::AdmissionBatch,
                         slot: u16,
                         on: litellm_domain::ids::McpServerId,
                         bound| {
            let mut op = l.op(batch.request_id, 0, bound, ChargePolicy::Billable);
            op.key.slot = Slot(slot);
            op.role = OperationRole::Attached(AttachedRole::GuardrailPre);
            op.resource = ResourceRef::McpTool(litellm_domain::ids::McpToolId::new(Ulid::new()));
            op.parent_resource = Some(ResourceRef::McpServer(on));
            op
        };
        let mine = tool_call(&l, &batch, 1, server, "0.10");
        let theirs = tool_call(&l, &batch, 2, other, "0.20");
        batch.ops.push(mine);
        batch.ops.push(theirs);
        let admitted = l.repo.admit(batch).await.unwrap();
        assert_eq!(
            l.resource_account(&on_server).await,
            (dec("0.10"), dec("0")),
            "the model call and the other server's call are not on this server's budget"
        );
        assert_eq!(l.count(Table::Reservations).await, 1);
        let parents = sqlx::query!(
            "SELECT parent_resource_kind, parent_resource_id FROM billing_operations
              WHERE id = ANY($1) ORDER BY slot",
            &admitted
                .ops
                .iter()
                .map(|op| to_uuid(op.id.ulid()))
                .collect::<Vec<_>>()
        )
        .fetch_all(&l.pool)
        .await
        .unwrap();
        assert_eq!(
            parents
                .iter()
                .map(|row| (row.parent_resource_kind.clone(), row.parent_resource_id))
                .collect::<Vec<_>>(),
            vec![
                (None, None),
                (Some("mcp_server".to_owned()), Some(to_uuid(server.ulid()))),
                (Some("mcp_server".to_owned()), Some(to_uuid(other.ulid()))),
            ],
            "each tool call records the server it runs on; the model call has no parent resource"
        );
        let ids = [admitted.ops[1].id];
        let lease = l
            .repo
            .dispatch(&ids, InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;
        l.repo
            .settle(SettlementBatch {
                effects: Vec::new(),
                release: Vec::new(),
                lease: Some(lease),
                items: vec![settlement(
                    &l,
                    ids[0],
                    money("0.05"),
                    SettlementBasis::Authoritative,
                )],
            })
            .await
            .unwrap();
        assert_eq!(
            l.resource_account(&on_server).await,
            (dec("0"), dec("0.05"))
        );
        l.close().await;
    })
    .await;
}
#[tokio::test]
async fn invalid_batches_are_rejected_without_writes() {
    bounded(async {
        let l = Ledger::open("billing_invalid_batches", 2).await;
        let key_budget = || vec![l.budget(ScopeKind::Key, monthly("10.00"))];

        let mut duplicate = l.batch(key_budget(), "0.10");
        duplicate.ops.push(duplicate.ops[0].clone());
        assert_eq!(
            l.repo.admit(duplicate).await.unwrap_err(),
            AdmitError::InvalidBatch("duplicate operation key")
        );

        let mut orphan = l.batch(key_budget(), "0.10");
        orphan.ops[0].parent = Some(OperationKey {
            request_id: RequestId::from_ulid(Ulid::new()),
            attempt_index: 0,
            part_index: 0,
            slot: Slot::PRIMARY,
        });
        assert_eq!(
            l.repo.admit(orphan).await.unwrap_err(),
            AdmitError::InvalidBatch("parent operation not admitted")
        );

        let mut overflow = l.batch(key_budget(), "0");
        overflow.ops[0].bound.amount = Money::new(Decimal::MAX);
        let mut second = overflow.ops[0].clone();
        second.key.part_index = 1;
        overflow.ops.push(second);
        assert_eq!(
            l.repo.admit(overflow).await.unwrap_err(),
            AdmitError::InvalidBatch("upper bound sum overflows")
        );

        let op = OperationId::new(Ulid::new());
        let twice = SettlementBatch {
            effects: Vec::new(),
            release: Vec::new(),
            lease: None,
            items: vec![
                settlement(&l, op, Money::ZERO, SettlementBasis::Authoritative),
                settlement(&l, op, Money::ZERO, SettlementBasis::Authoritative),
            ],
        };
        assert_eq!(
            l.repo.settle(twice).await.unwrap_err(),
            BillingError::InvalidBatch("operation listed twice")
        );
        assert_eq!(l.count(Table::Operations).await, 0);
        assert_eq!(l.count(Table::Accounts).await, 0);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn settlement_amount_must_match_basis_and_price_version() {
    bounded(async {
        let l = Ledger::open("billing_settlement_validation", 2).await;
        let admitted = l
            .repo
            .admit(l.batch(vec![l.budget(ScopeKind::Team, monthly("10.00"))], "0.50"))
            .await
            .unwrap();
        let op = admitted.ops[0].id;
        let lease = l
            .repo
            .dispatch(&[op], InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;
        let settle = |item: SettleItem| {
            l.repo.settle(SettlementBatch {
                effects: Vec::new(),
                release: Vec::new(),
                lease: Some(lease),
                items: vec![item],
            })
        };
        let nonzero = settlement(&l, op, money("0.10"), SettlementBasis::ProvenZero);
        assert!(matches!(
            settle(nonzero).await.unwrap_err(),
            BillingError::InvalidBatch(_)
        ));
        let mut repriced = settlement(&l, op, money("0.10"), SettlementBasis::Authoritative);
        repriced.cost.price_version.overrides = OverridesRevision(1);
        assert!(matches!(
            settle(repriced).await.unwrap_err(),
            BillingError::InvalidBatch(_)
        ));
        assert_eq!(l.count(Table::SpendEvents).await, 0);
        assert_eq!(l.reserved(ScopeKind::Team).await, dec("0.50"));
        let zero = settlement(&l, op, Money::ZERO, SettlementBasis::ProvenZero);
        assert_eq!(
            settle(zero).await.unwrap().items[0].outcome,
            SettleOutcome::Applied {
                state: BillingOpState::Settled,
                amount: Money::ZERO
            }
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn refresh_limit_copies_matches_domain_period_starts() {
    bounded(async {
        let l = Ledger::open("billing_refresh_period_starts", 2).await;
        let periods = [
            BudgetPeriod::Day,
            BudgetPeriod::Week,
            BudgetPeriod::Month,
            BudgetPeriod::Total,
        ];
        let budgets = periods
            .iter()
            .map(|period| {
                l.budget(
                    ScopeKind::Team,
                    Budget {
                        period: *period,
                        ..monthly("10.00")
                    },
                )
            })
            .collect();
        let admitted = l.repo.admit(l.batch(budgets, "0.10")).await.unwrap();
        // Admission derives each account's period start with the domain function.
        let event_at = admitted.ops[0].event_at;
        let mut expected: Vec<String> = periods
            .iter()
            .map(|period| period_start(*period, event_at).to_string())
            .collect();
        let team = l.scope(ScopeKind::Team);
        let mut stored: Vec<String> = l
            .accounts(ScopeKind::Team, &team.id)
            .await
            .into_iter()
            .map(|account| account.0)
            .collect();
        expected.sort();
        stored.sort();
        assert_eq!(stored, expected);
        // The SQL period-start CASE selects exactly those four accounts as current.
        let mut tx = l.pool.begin().await.unwrap();
        let updated = refresh_limit_copies(
            &mut tx,
            &[LimitCopy {
                scope: &team,
                budget: Some(monthly("5.00")),
            }],
            2,
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
        assert_eq!(updated, 4);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn admission_records_the_pricing_instant_and_a_replay_reads_it_back() {
    bounded(async {
        let l = Ledger::open("billing_pricing_instant", 2).await;
        let priced_at = Timestamp::from_second(1_800_000_000).unwrap();
        let mut batch = l.batch(Vec::new(), "0.50");
        batch.ops[0].priced_at = priced_at;
        let first = l.repo.admit(batch.clone()).await.unwrap();
        assert_eq!(first.ops[0].priced_at, Some(priced_at));
        assert_eq!(first.ops[0].pricing_instant(), priced_at);
        // A replay carries a different instant in its batch, and reads the recorded one.
        batch.ops[0].priced_at = Timestamp::from_second(1_900_000_000).unwrap();
        let again = l.repo.admit(batch).await.unwrap();
        assert!(again.ops[0].replayed);
        assert_eq!(again.ops[0].priced_at, Some(priced_at));
    })
    .await;
}

#[test]
fn the_pricing_instant_is_the_recorded_one_and_the_event_time_for_an_unrecorded_operation() {
    let event_at = Timestamp::from_second(1_800_000_100).unwrap();
    let recorded = Timestamp::from_second(1_800_000_000).unwrap();
    let op = |priced_at| litellm_ports::billing::AdmittedOp {
        key: litellm_ports::billing::OperationKey {
            request_id: RequestId::from_ulid(Ulid::new()),
            attempt_index: 0,
            part_index: 0,
            slot: Slot::PRIMARY,
        },
        id: OperationId::new(Ulid::new()),
        event_at,
        priced_at,
        replayed: false,
    };
    assert_eq!(op(Some(recorded)).pricing_instant(), recorded);
    assert_eq!(op(None).pricing_instant(), event_at);
}
