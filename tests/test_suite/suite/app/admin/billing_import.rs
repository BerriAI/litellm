//! The ledger import of a point-in-time restore (plan P10 Task 46b; design §8.7, §13.1) over real
//! PostgreSQL and the real embedded price catalog: idempotent by operation and event id, a
//! conflicting record never overwrites, only a platform administrator imports and only in
//! maintenance mode, and the accounts and rollups receive what the settlement path adds.

use std::collections::{BTreeMap, BTreeSet};

use jiff::{SignedDuration, Timestamp};
use litellm_app::UlidGen;
use litellm_app::admin::billing_import::{
    BillingImport, BillingImportError, ImportItemStatus, ImportedOperation, ImportedScope,
};
use litellm_app::admin::failure::AdminFailure;
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::billing::SettlementBasis;
use litellm_domain::cost::apply::{CostBreakdown, PricingContext, apply};
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    ApiKeyId, DeploymentId, EventId, InstanceId, ModelGroupId, OperationId, OrgId, RequestId,
    TeamId, UserId,
};
use litellm_domain::limits::{LimitScope, ScopeKind};
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_infra_postgres::billing::PgBillingRepo;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_postgres::ids::{to_uuid, ts_from_micros};
use litellm_ports::billing::{BillingRepo, BudgetScope};
use litellm_ports::tenancy::Actor;
use rust_decimal::Decimal;
use ulid::Ulid;

use crate::infra_postgres::billing::{
    Ledger, Table, dec, gpt4o, llm_detail, money, monthly, settle_item, settlement,
};
use crate::support::bounded;

type Import = BillingImport<PgBillingRepo, PgIdempotencyRepo, UlidGen>;

fn actor_with(role: Role, scope: RoleScope) -> Actor {
    let user = UserId::new(Ulid::new());
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![RoleGrant { role, scope }],
        },
        audit_id: user.to_string(),
    }
}

fn platform_admin() -> Actor {
    actor_with(Role::PlatformAdmin, RoleScope::Platform)
}

/// A ledger with the importing use case over it; `maintenance` is the bootstrap switch.
struct Rig {
    l: Ledger,
    import: Import,
}

impl Rig {
    async fn open(case: &str, maintenance: bool) -> Rig {
        let l = Ledger::open(case, 2).await;
        ensure_current_partition(&l.pool).await;
        let import = BillingImport::new(
            l.repo.clone(),
            PgIdempotencyRepo::new(&l.pools),
            UlidGen,
            maintenance,
            10,
        );
        Rig { l, import }
    }

    async fn close(self) {
        drop(self.import);
        self.l.close().await;
    }

    async fn statuses(&self, batch: &[ImportedOperation]) -> Vec<ImportItemStatus> {
        self.import
            .import(&platform_admin(), batch)
            .await
            .unwrap()
            .into_iter()
            .map(|result| result.status)
            .collect()
    }
}

fn usage(input: u64) -> Usage {
    Usage {
        input_uncached: input,
        output_text: 100,
        ..Usage::default()
    }
}

/// A settled operation of the ledger's tenant at `at`, priced by the domain against the real
/// `gpt-4o` entry.
fn record(l: &Ledger, at: Timestamp, input: u64) -> ImportedOperation {
    let entry = gpt4o();
    let cost = apply(
        &entry.lowered.prices,
        &entry.lowered.adjustments,
        &usage(input),
        &PricingContext {
            at,
            explicit_cache: false,
            price_version: l.price,
        },
    )
    .unwrap();
    assert!(cost.is_complete());
    ImportedOperation {
        operation_id: OperationId::new(Ulid::new()),
        event_id: EventId::new(Ulid::new()),
        request_id: RequestId::from_ulid(Ulid::new()),
        attempt_index: 0,
        part_index: 0,
        slot: 0,
        role: "primary".to_owned(),
        attached_role: None,
        parent_operation_id: None,
        origin: "user".to_owned(),
        charge_policy: "billable".to_owned(),
        settlement_contract: "metered".to_owned(),
        settlement_basis: Some("authoritative".to_owned()),
        status: "settled".to_owned(),
        org: OrgId::new(l.tenant.org),
        team: TeamId::new(l.tenant.team),
        project: None,
        key: Some(ApiKeyId::new(l.tenant.key)),
        user: None,
        end_user: None,
        membership: None,
        tags: Vec::new(),
        extra_scopes: Vec::new(),
        resource_kind: "model_group".to_owned(),
        resource_id: l.group.ulid(),
        deployment: None,
        provider: Some("openai".to_owned()),
        price_version: l.price,
        upper_bound: money("1.00"),
        bound_units: UpperBound {
            amount: money("1.00"),
            units: BTreeMap::new(),
            price_version: l.price,
        },
        period_anchor: at,
        event_at: at,
        terminal_at: at.checked_add(SignedDuration::from_secs(1)).unwrap(),
        amount: cost.total,
        detail: llm_detail(l, DeploymentId::new(Ulid::new()), usage(input)),
        cost,
        evidence: None,
    }
}

/// The test database has no `spend_events` partition: the import refuses to write into the
/// DEFAULT one, so the current month gets its own, as startup does.
pub(crate) async fn ensure_current_partition(pool: &sqlx::PgPool) {
    let mut conn = pool.acquire().await.unwrap();
    litellm_infra_postgres::partitions::ensure(
        &mut conn,
        litellm_ports::partitions::PartitionedTable::SpendEvents,
        0,
    )
    .await
    .unwrap();
}

async fn operations(l: &Ledger) -> i64 {
    l.count(Table::Operations).await
}

async fn stored_amount(l: &Ledger, op: OperationId) -> Option<Decimal> {
    sqlx::query_scalar!(
        "SELECT settled_amount FROM billing_operations WHERE id = $1",
        to_uuid(op.ulid())
    )
    .fetch_one(&l.pool)
    .await
    .unwrap()
}

/// `(key, cost, input, output, requests)` of every rollup row, in key order.
async fn rollups(l: &Ledger) -> Vec<(String, Decimal, i64, i64, i64)> {
    sqlx::query!(
        r#"SELECT concat_ws(':', scope_type, scope_id, period_type, period_start::text,
                            resource_kind, provider) AS "key!",
                  cost, input_tokens, output_tokens, requests
             FROM spend_rollups ORDER BY 1"#
    )
    .fetch_all(&l.pool)
    .await
    .unwrap()
    .into_iter()
    .map(|r| (r.key, r.cost, r.input_tokens, r.output_tokens, r.requests))
    .collect()
}

/// `(outcome, actor_id)` of every `billing.import` audit row, oldest first.
async fn audit(l: &Ledger) -> Vec<(String, String)> {
    sqlx::query!(
        r#"SELECT details->>'outcome' AS "outcome!", actor_id
             FROM audit_log WHERE action = 'billing.import' ORDER BY at, id"#
    )
    .fetch_all(&l.pool)
    .await
    .unwrap()
    .into_iter()
    .map(|r| (r.outcome, r.actor_id))
    .collect()
}

#[tokio::test]
async fn import_is_idempotent_by_operation_and_event_id() {
    bounded(async {
        let rig = Rig::open("billing_import_idempotent", true).await;
        let l = &rig.l;
        let first = record(l, Timestamp::now(), 1000);
        assert_eq!(
            rig.statuses(std::slice::from_ref(&first)).await,
            vec![ImportItemStatus::Imported]
        );
        let rollups_after_first = rollups(l).await;
        assert!(!rollups_after_first.is_empty());
        // The same record again, alone and twice in one batch: nothing changes.
        assert_eq!(
            rig.statuses(&[first.clone(), first.clone()]).await,
            vec![ImportItemStatus::AlreadyImported; 2]
        );
        assert_eq!(operations(l).await, 1);
        assert_eq!(l.count(Table::SpendEvents).await, 1);
        assert_eq!(rollups(l).await, rollups_after_first);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn same_id_with_different_content_is_conflict_and_not_overwritten() {
    bounded(async {
        let rig = Rig::open("billing_import_conflict", true).await;
        let l = &rig.l;
        let at = Timestamp::now();
        let first = record(l, at, 1000);
        assert_eq!(
            rig.statuses(std::slice::from_ref(&first)).await,
            vec![ImportItemStatus::Imported]
        );
        let stored = stored_amount(l, first.operation_id).await;
        assert_eq!(stored, Some(first.amount.amount()));
        let rollups_after_first = rollups(l).await;

        // The operation id with another amount.
        let mut other_amount = record(l, at, 9000);
        other_amount.operation_id = first.operation_id;
        other_amount.event_id = first.event_id;
        other_amount.request_id = first.request_id;
        // Another operation claiming the event id, and another claiming the request key.
        let mut event_taken = record(l, at, 1000);
        event_taken.event_id = first.event_id;
        let mut key_taken = record(l, at, 1000);
        key_taken.request_id = first.request_id;
        assert_eq!(
            rig.statuses(&[other_amount, event_taken, key_taken]).await,
            vec![
                ImportItemStatus::Conflict("operation_content_differs"),
                ImportItemStatus::Conflict("event_id_taken"),
                ImportItemStatus::Conflict("request_key_taken"),
            ]
        );
        assert_eq!(stored_amount(l, first.operation_id).await, stored);
        assert_eq!(operations(l).await, 1);
        assert_eq!(l.count(Table::SpendEvents).await, 1);
        assert_eq!(rollups(l).await, rollups_after_first);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn refused_outside_maintenance_mode() {
    bounded(async {
        let rig = Rig::open("billing_import_not_maintenance", false).await;
        let l = &rig.l;
        let result = rig
            .import
            .import(&platform_admin(), &[record(l, Timestamp::now(), 1000)])
            .await;
        assert_eq!(result, Err(BillingImportError::NotInMaintenance));
        assert_eq!(operations(l).await, 0);
        assert!(audit(l).await.is_empty());
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn only_platform_admin_may_import() {
    bounded(async {
        let rig = Rig::open("billing_import_authz", true).await;
        let l = &rig.l;
        let batch = [record(l, Timestamp::now(), 1000)];
        for (role, scope) in [
            (Role::BillingAdmin, RoleScope::Platform),
            (Role::PlatformViewer, RoleScope::Platform),
            (Role::OrgAdmin, RoleScope::Org(OrgId::new(l.tenant.org))),
            (Role::TeamAdmin, RoleScope::Team(TeamId::new(l.tenant.team))),
            (Role::Member, RoleScope::Org(OrgId::new(l.tenant.org))),
        ] {
            let result = rig.import.import(&actor_with(role, scope), &batch).await;
            assert_eq!(
                result,
                Err(BillingImportError::Admin(AdminFailure::Forbidden)),
                "{role:?}"
            );
        }
        assert_eq!(operations(l).await, 0);
        assert_eq!(
            rig.statuses(&batch).await,
            vec![ImportItemStatus::Imported],
            "the platform administrator imports"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn batch_size_is_bounded() {
    bounded(async {
        let rig = Rig::open("billing_import_batch_size", true).await;
        let l = &rig.l;
        let at = Timestamp::now();
        let too_many: Vec<ImportedOperation> = (0..11).map(|_| record(l, at, 1000)).collect();
        let max = Err(BillingImportError::BatchSize { max: 10 });
        for batch in [&[][..], &too_many[..]] {
            assert_eq!(rig.import.import(&platform_admin(), batch).await, max);
        }
        assert_eq!(operations(l).await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn imported_events_update_accounts_and_rollups_consistently() {
    bounded(async {
        let rig = Rig::open("billing_import_consistency", true).await;
        let l = &rig.l;
        let deployment = l.deployment().await;
        // The settlement path: team and key budgets hold the operation, then it settles.
        let batch = l.batch(
            vec![
                l.budget(ScopeKind::Team, monthly("100")),
                l.budget(ScopeKind::Key, monthly("100")),
                BudgetScope {
                    scope: LimitScope::owner(ScopeKind::ModelGroup, l.group.to_string()),
                    budget: monthly("100"),
                    policy_version: 1,
                },
            ],
            "1.00",
        );
        let admitted = l.repo.admit(batch).await.unwrap();
        let (id, event_at) = (admitted.ops[0].id, admitted.ops[0].event_at);
        let lease = l
            .repo
            .dispatch(&[id], InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;
        let template = record(l, event_at, 1000);
        let mut item = settlement(l, id, Money::ZERO, SettlementBasis::Authoritative);
        item.cost = template.cost.clone();
        item.usage_detail = llm_detail(l, deployment, usage(1000));
        settle_item(l, Some(lease), item).await.unwrap();
        let anchor = sqlx::query_scalar!(
            r#"SELECT (extract(epoch FROM period_anchor) * 1000000)::bigint AS "us!"
                 FROM billing_operations WHERE id = $1"#,
            to_uuid(id.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        let team = l.scope(ScopeKind::Team).id;
        let key = l.scope(ScopeKind::Key).id;
        let rollups_before = rollups(l).await;
        let group = l.group.to_string();
        let group_before = l.accounts(ScopeKind::ModelGroup, &group).await;
        assert_eq!(group_before.len(), 1);
        assert_eq!(group_before[0].2, template.amount.amount());
        let team_before = l.accounts(ScopeKind::Team, &team).await;
        let key_before = l.accounts(ScopeKind::Key, &key).await;
        assert_eq!(team_before.len(), 1);
        assert_eq!(team_before[0].2, template.amount.amount());

        // The same operation again, as an import: every figure doubles, nothing else moves.
        let mut imported = template.clone();
        imported.period_anchor = ts_from_micros(anchor).unwrap();
        imported.extra_scopes = vec![ImportedScope {
            kind: "model_group".to_owned(),
            id: group.clone(),
        }];
        assert_eq!(
            rig.statuses(&[imported]).await,
            vec![ImportItemStatus::Imported]
        );
        let rollups_after = rollups(l).await;
        assert_eq!(rollups_after.len(), rollups_before.len());
        for (before, after) in rollups_before.iter().zip(&rollups_after) {
            assert_eq!(after.0, before.0);
            assert_eq!(after.1, before.1 * dec("2"), "{} cost", before.0);
            assert_eq!(after.2, before.2 * 2, "{} input tokens", before.0);
            assert_eq!(after.3, before.3 * 2, "{} output tokens", before.0);
            assert_eq!(after.4, before.4 * 2, "{} requests", before.0);
        }
        for (kind, id, before) in [
            (ScopeKind::Team, &team, &team_before),
            (ScopeKind::Key, &key, &key_before),
        ] {
            let after = l.accounts(kind, id).await;
            assert_eq!(after.len(), 1, "{kind}");
            assert_eq!(after[0].1, before[0].1, "{kind} reserved");
            assert_eq!(after[0].2, before[0].2 * dec("2"), "{kind} settled");
        }
        // The model-group account ends where a second settlement would have put it.
        let group_after = l.accounts(ScopeKind::ModelGroup, &group).await;
        assert_eq!(group_after.len(), 1);
        assert_eq!(group_after[0].1, group_before[0].1, "reserved");
        assert_eq!(group_after[0].2, group_before[0].2 * dec("2"), "settled");
        // An owner without an account then has none now: an import never creates one.
        let org = l.scope(ScopeKind::Org).id;
        assert!(l.accounts(ScopeKind::Org, &org).await.is_empty());
        assert_eq!(operations(l).await, 2);
        assert_eq!(l.count(Table::SpendEvents).await, 2);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn imports_are_checked_against_the_price_rules() {
    bounded(async {
        let rig = Rig::open("billing_import_price_rules", true).await;
        let l = &rig.l;
        let at = Timestamp::now();

        // A metered unit the catalog has no price for.
        let entry = gpt4o();
        let video = Usage {
            video_in: 1000,
            ..Usage::default()
        };
        let unpriced_cost = apply(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &video,
            &PricingContext {
                at,
                explicit_cache: false,
                price_version: l.price,
            },
        )
        .unwrap();
        assert!(
            !unpriced_cost.price_missing.is_empty(),
            "the fixture needs a unit gpt-4o has no price for"
        );
        let mut unpriced = record(l, at, 1000);
        unpriced.amount = unpriced_cost.total;
        unpriced.cost = unpriced_cost;

        let mut wrong_amount = record(l, at, 1000);
        wrong_amount.amount = money("99");

        let mut other_version = record(l, at, 1000);
        other_version.cost.price_version = PriceVersion {
            catalog: l.price.catalog,
            overrides: OverridesRevision(9),
        };

        let mut no_lines = record(l, at, 1000);
        no_lines.cost = CostBreakdown {
            total: money("0.50"),
            lines: Vec::new(),
            price_missing: BTreeSet::new(),
            price_tier_fallback: BTreeSet::new(),
            price_version: l.price,
        };
        no_lines.amount = money("0.50");

        let mut unknown_team = record(l, at, 1000);
        unknown_team.team = TeamId::new(Ulid::new());

        let refused = |reason: &str| ImportItemStatus::Refused(reason.to_owned());
        assert_eq!(
            rig.statuses(&[
                unpriced,
                wrong_amount,
                other_version,
                no_lines,
                unknown_team
            ])
            .await,
            vec![
                refused("a metered unit has no price"),
                refused("the amount differs from the cost total"),
                refused("the cost is priced under another price version than the admission"),
                refused("a metered amount has no priced lines"),
                refused("team, deployment or price version"),
            ]
        );
        assert_eq!(operations(l).await, 0);
        assert_eq!(l.count(Table::SpendEvents).await, 0);
        assert_eq!(l.count(Table::Rollups).await, 0);
        assert!(audit(l).await.is_empty());
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn each_item_is_audited() {
    bounded(async {
        let rig = Rig::open("billing_import_audit", true).await;
        let l = &rig.l;
        let admin = platform_admin();
        let at = Timestamp::now();
        let first = record(l, at, 1000);
        let mut changed = record(l, at, 9000);
        changed.operation_id = first.operation_id;
        changed.event_id = first.event_id;
        changed.request_id = first.request_id;
        let results = rig
            .import
            .import(&admin, &[first.clone(), first, changed])
            .await
            .unwrap();
        assert_eq!(results.len(), 3);
        assert_eq!(
            audit(l).await,
            vec![
                ("imported".to_owned(), admin.audit_id.clone()),
                ("already_imported".to_owned(), admin.audit_id.clone()),
                (
                    "operation_content_differs".to_owned(),
                    admin.audit_id.clone()
                ),
            ]
        );
        rig.close().await;
    })
    .await;
}

async fn insert_user(l: &Ledger, email: &str, status: &str, role: Option<&str>, deleted: bool) {
    sqlx::query!(
        "INSERT INTO users (id, email, status, platform_role, deleted_at)
         VALUES ($1, $2, $3, $4, CASE WHEN $5 THEN now() END)",
        to_uuid(Ulid::new()),
        email,
        status,
        role,
        deleted
    )
    .execute(&l.pool)
    .await
    .unwrap();
}

#[tokio::test]
async fn cli_requires_an_active_platform_admin_actor() {
    bounded(async {
        let rig = Rig::open("billing_import_cli_actor", true).await;
        let l = &rig.l;
        insert_user(
            l,
            "root@example.test",
            "active",
            Some("platform_admin"),
            false,
        )
        .await;
        insert_user(
            l,
            "off@example.test",
            "disabled",
            Some("platform_admin"),
            false,
        )
        .await;
        insert_user(
            l,
            "gone@example.test",
            "active",
            Some("platform_admin"),
            true,
        )
        .await;
        insert_user(
            l,
            "bill@example.test",
            "active",
            Some("billing_admin"),
            false,
        )
        .await;
        insert_user(
            l,
            "view@example.test",
            "active",
            Some("platform_viewer"),
            false,
        )
        .await;
        insert_user(l, "plain@example.test", "active", None, false).await;

        let actor = rig
            .import
            .platform_admin_actor("Root@Example.Test")
            .await
            .unwrap();
        assert_eq!(
            rig.import
                .import(&actor, &[record(l, Timestamp::now(), 1000)])
                .await
                .unwrap()
                .len(),
            1
        );
        for email in [
            "off@example.test",
            "gone@example.test",
            "bill@example.test",
            "view@example.test",
            "plain@example.test",
            "nobody@example.test",
        ] {
            assert_eq!(
                rig.import.platform_admin_actor(email).await,
                Err(BillingImportError::Admin(AdminFailure::Forbidden)),
                "{email}"
            );
        }
        rig.close().await;
    })
    .await;
}

/// A settled price-contract operation of `org` and `team` under `price`, with no usage and no
/// priced lines (a price contract carries its amount without them): the record the HTTP and
/// command line tests send, where no priced usage is needed.
pub(crate) fn contract_record(org: OrgId, team: TeamId, price: PriceVersion) -> ImportedOperation {
    let amount = Money::new(Decimal::new(25, 2));
    let at = Timestamp::now();
    let group = ModelGroupId::new(Ulid::new());
    ImportedOperation {
        operation_id: OperationId::new(Ulid::new()),
        event_id: EventId::new(Ulid::new()),
        request_id: RequestId::from_ulid(Ulid::new()),
        attempt_index: 0,
        part_index: 0,
        slot: 0,
        role: "primary".to_owned(),
        attached_role: None,
        parent_operation_id: None,
        origin: "user".to_owned(),
        charge_policy: "billable".to_owned(),
        settlement_contract: "price_contract".to_owned(),
        settlement_basis: Some("authoritative".to_owned()),
        status: "settled".to_owned(),
        org,
        team,
        project: None,
        key: None,
        user: None,
        end_user: None,
        membership: None,
        tags: Vec::new(),
        extra_scopes: Vec::new(),
        resource_kind: "model_group".to_owned(),
        resource_id: group.ulid(),
        deployment: None,
        provider: None,
        price_version: price,
        upper_bound: amount,
        bound_units: UpperBound {
            amount,
            units: BTreeMap::new(),
            price_version: price,
        },
        period_anchor: at,
        event_at: at,
        terminal_at: at.checked_add(SignedDuration::from_secs(1)).unwrap(),
        amount,
        detail: UsageDetail::Operation {
            resource: ResourceRef::ModelGroup(group),
            deployment: None,
            provider: None,
        },
        cost: CostBreakdown {
            total: amount,
            lines: Vec::new(),
            price_missing: BTreeSet::new(),
            price_tier_fallback: BTreeSet::new(),
            price_version: price,
        },
        evidence: None,
    }
}

#[tokio::test]
async fn a_month_without_a_partition_is_refused_not_written_to_default() {
    bounded(async {
        let rig = Rig::open("billing_import_no_partition", true).await;
        let l = &rig.l;
        let old = Timestamp::now()
            .checked_sub(SignedDuration::from_hours(24 * 400))
            .unwrap();
        let statuses = rig.statuses(&[record(l, old, 1000)]).await;
        assert_eq!(
            statuses,
            vec![ImportItemStatus::Refused(
                "no spend_events partition covers the month of event_at".to_owned()
            )]
        );
        assert_eq!(operations(l).await, 0);
        assert_eq!(l.count(Table::SpendEvents).await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_imported_record_writes_its_usage_outbox_event_once() {
    bounded(async {
        let rig = Rig::open("billing_import_usage_event", true).await;
        let l = &rig.l;
        let item = record(l, Timestamp::now(), 1000);
        rig.statuses(&[item.clone(), item.clone()]).await;
        let rows = sqlx::query!(
            r#"SELECT event_id, metadata->>'operation_id' AS "operation_id!",
                      metadata->>'status' AS "status!",
                      metadata->>'imported' AS "imported!"
                 FROM event_outbox WHERE kind = 'usage'"#
        )
        .fetch_all(&l.pool)
        .await
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].event_id, to_uuid(item.event_id.ulid()));
        assert_eq!(rows[0].operation_id, item.operation_id.to_string());
        assert_eq!(rows[0].status, "settled");
        assert_eq!(
            rows[0].imported, "true",
            "the marker names an imported delivery"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_charged_scope_that_does_not_exist_or_is_not_allowed_is_refused() {
    bounded(async {
        let rig = Rig::open("billing_import_scopes", true).await;
        let l = &rig.l;
        let at = Timestamp::now();
        let with_scope = |kind: &str, id: String| {
            let mut item = record(l, at, 1000);
            item.extra_scopes = vec![ImportedScope {
                kind: kind.to_owned(),
                id,
            }];
            item
        };
        let batch = [
            with_scope("model_group", Ulid::new().to_string()),
            with_scope("mcp_server", Ulid::new().to_string()),
            with_scope("shadow_eval_job", Ulid::new().to_string()),
            with_scope("agent_session", format!("{}:{}", l.tenant.org, Ulid::new())),
            with_scope("team", l.tenant.team.to_string()),
        ];
        let refused = |reason: &str| ImportItemStatus::Refused(reason.to_owned());
        let missing = refused("a charged scope does not exist");
        assert_eq!(
            rig.statuses(&batch).await,
            vec![
                missing.clone(),
                missing.clone(),
                missing.clone(),
                missing,
                refused(
                    "an extra scope is not a model_group, mcp_server, agent_session or shadow_eval_job"
                ),
            ]
        );
        assert_eq!(operations(l).await, 0);
        assert_eq!(l.count(Table::Rollups).await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_repeat_with_different_extra_scopes_is_a_conflict_and_writes_nothing() {
    bounded(async {
        let rig = Rig::open("billing_import_scope_digest", true).await;
        let l = &rig.l;
        l.deployment().await;
        let mut first = record(l, Timestamp::now(), 1000);
        first.extra_scopes = vec![ImportedScope {
            kind: "model_group".to_owned(),
            id: l.group.to_string(),
        }];
        assert_eq!(
            rig.statuses(std::slice::from_ref(&first)).await,
            vec![ImportItemStatus::Imported]
        );
        let rollups_after_first = rollups(l).await;

        let mut without_scopes = first.clone();
        without_scopes.extra_scopes = Vec::new();
        // The identical record is a repeat; the one without its scopes is another record.
        assert_eq!(
            rig.statuses(&[first.clone(), without_scopes]).await,
            vec![
                ImportItemStatus::AlreadyImported,
                ImportItemStatus::Conflict("operation_content_differs"),
            ]
        );
        assert_eq!(operations(l).await, 1);
        assert_eq!(l.count(Table::SpendEvents).await, 1);
        assert_eq!(rollups(l).await, rollups_after_first);
        rig.close().await;
    })
    .await;
}
