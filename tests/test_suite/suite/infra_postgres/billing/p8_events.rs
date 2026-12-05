//! Usage events beyond the ledger columns (plan P8 Task 17; design §8.19.4, §8.7.1): the model a
//! wildcard deployment captured survives lease recovery (D13), the trace context, timeline and
//! error class ride on the event metadata (OD-9), an event that ended in an error is exported as
//! `usage_failed`, and a price backfill exports each adjustment as a `usage` event in its own
//! transaction (D14, D29).
//!
//! The W3C trace ids are the examples of the Trace Context specification
//! (https://www.w3.org/TR/trace-context/, checked 2026-11-07), "doc example, not recorded".

use std::collections::BTreeSet;
use std::num::NonZeroU32;
use std::time::Duration;

use litellm_app::UlidGen;
use litellm_app::jobs::{Job, PriceBackfill};
use litellm_app::pricing::backfill::{BackfillConfig, MAX_ADJUSTMENTS_PER_RUN, run};
use litellm_domain::billing::{BillingEvent, SettlementBasis, SettlementContract};
use litellm_domain::cost::apply::{CostBreakdown, PricingContext, apply};
use litellm_domain::cost::price::{Adjustments, Prices};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{DeploymentId, EventId, InstanceId, IntegrationId, OperationId};
use litellm_domain::limits::ScopeKind;
use litellm_domain::money::Money;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_domain::usage::event::{ErrorClass, EventControls, Timeline, TraceRef, UsageEvent};
use litellm_infra_postgres::ids::{from_uuid, to_uuid, ts_from_micros};
use litellm_infra_postgres::pricing::PgPricingRepo;
use litellm_ports::billing::{
    ADJUSTMENT_OUTBOX_BATCH, AdjustmentItem, AdmitEffect, BillingRepo, EventMeta, ExpireOutcome,
    Lease, PricingError, PricingRepo, SettleItem, SettleOutcome, SettlementBatch,
};
use litellm_ports::jobs::{JobName, LeaderEpoch, LeaderLease};
use litellm_test_suite::billing::{LEGACY_PRICE_MISSING_BOUND, as_legacy_zero_settled};
use rust_decimal::Decimal;
use serde_json::{Value, json};
use ulid::Ulid;

use super::{Ledger, dec, llm_detail, money, monthly, settlement};
use crate::support::bounded;

const CAPTURED: &str = "acme-wildcard-model-7";
const MODEL: &str = "acme-wildcard-model-7";
const TRACE_ID: &str = "4bf92f3577b34da6a3ce929d0e0e4736";
const SPAN_ID: &str = "00f067aa0ba902b7";
const JOB: JobName = JobName("price_backfill");

/// `bounded` with room for 25 000 events: the settlement of the events alone takes tens of seconds.
async fn long<F: std::future::Future>(body: F) -> F::Output {
    match tokio::time::timeout(Duration::from_secs(600), body).await {
        Ok(out) => out,
        Err(_) => panic!("test body exceeded 600s"),
    }
}

fn trace() -> TraceRef {
    TraceRef::from_traceparent(&format!("00-{TRACE_ID}-{SPAN_ID}-01")).unwrap()
}

fn at(text: &str) -> jiff::Timestamp {
    text.parse().unwrap()
}

fn timeline(first_token: Option<jiff::Timestamp>) -> Timeline {
    Timeline {
        received: at("2026-11-07T10:00:00Z"),
        admitted: at("2026-11-07T10:00:00.01Z"),
        dispatched: at("2026-11-07T10:00:00.02Z"),
        first_token,
        completed: at("2026-11-07T10:00:01Z"),
    }
}

/// One operation admitted on a deployment of the wildcard group, dispatched, and the lease it
/// holds.
async fn dispatched(
    l: &Ledger,
    contract: SettlementContract,
    captured: Option<&str>,
) -> (OperationId, Lease) {
    let deployment = l.deployment().await;
    let mut batch = l.batch(vec![l.budget(ScopeKind::Team, monthly("100"))], "0.25");
    batch.ops[0].deployment = Some(deployment);
    batch.ops[0].contract = contract;
    batch.ops[0].captured_model = captured.map(str::to_owned);
    let op = l.repo.admit(batch).await.unwrap().ops[0].id;
    let lease = l
        .repo
        .dispatch(&[op], InstanceId::new(Ulid::new()))
        .await
        .unwrap()
        .lease;
    (op, lease)
}

/// Recovery as another instance: the lease of `op` expired, so its price contract settles.
async fn recover(l: &Ledger, op: OperationId, lease: Lease) {
    sqlx::query!(
        "UPDATE billing_operations SET lease_until = clock_timestamp() - interval '1 hour'
          WHERE id = $1",
        to_uuid(op.ulid())
    )
    .execute(&l.pool)
    .await
    .unwrap();
    let outcome = l
        .repo
        .expire(op, lease.generation, InstanceId::new(Ulid::new()))
        .await
        .unwrap();
    assert_eq!(outcome, ExpireOutcome::SettledByContract);
}

async fn recovered(l: &Ledger, captured: Option<&str>) -> OperationId {
    let (op, lease) = dispatched(l, SettlementContract::PriceContract, captured).await;
    recover(l, op, lease).await;
    op
}

/// The kind, dedup key and metadata of every usage-like outbox row, oldest first.
async fn outbox(l: &Ledger) -> Vec<(String, Option<String>, Value)> {
    sqlx::query!(
        "SELECT kind, dedup_key, metadata FROM event_outbox
          WHERE kind IN ('usage', 'usage_failed') ORDER BY created_seq"
    )
    .fetch_all(&l.pool)
    .await
    .unwrap()
    .into_iter()
    .map(|row| (row.kind, row.dedup_key, row.metadata))
    .collect()
}

/// The outbox row (kind, metadata) of the usage event of `op`.
async fn event_of(l: &Ledger, op: OperationId) -> (String, Value) {
    let row = sqlx::query!(
        "SELECT o.kind, o.metadata FROM event_outbox o
           JOIN billing_operations b ON b.event_id = o.event_id
          WHERE b.id = $1",
        to_uuid(op.ulid())
    )
    .fetch_one(&l.pool)
    .await
    .unwrap();
    (row.kind, row.metadata)
}

fn captured_of(event: &UsageEvent) -> Option<String> {
    match &event.detail {
        UsageDetail::Llm { captured_model, .. } => captured_model.clone(),
        other => panic!("not a model call: {other:?}"),
    }
}

#[tokio::test]
async fn recovered_operation_keeps_captured_model() {
    bounded(async {
        let l = Ledger::open("p8_events_recovered_model", 2).await;
        let op = recovered(&l, Some(CAPTURED)).await;
        let stored = sqlx::query_scalar!(
            "SELECT captured_model FROM billing_operations WHERE id = $1",
            to_uuid(op.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(stored.as_deref(), Some(CAPTURED));
        let (kind, metadata) = event_of(&l, op).await;
        assert_eq!(kind, "usage");
        let event: UsageEvent = serde_json::from_value(metadata).unwrap();
        assert_eq!(captured_of(&event).as_deref(), Some(CAPTURED));
        let in_books = sqlx::query_scalar!(
            r#"SELECT detail #>> '{llm,captured_model}' AS "model?" FROM spend_events
                WHERE operation_id = $1"#,
            to_uuid(op.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(in_books.as_deref(), Some(CAPTURED));
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn legacy_rows_without_captured_model_still_settle() {
    bounded(async {
        let l = Ledger::open("p8_events_legacy_rows", 2).await;
        let (op, lease) = dispatched(&l, SettlementContract::PriceContract, Some(CAPTURED)).await;
        sqlx::query!(
            "UPDATE billing_operations SET captured_model = NULL WHERE id = $1",
            to_uuid(op.ulid())
        )
        .execute(&l.pool)
        .await
        .unwrap();
        recover(&l, op, lease).await;
        assert_eq!(l.state(op).await, "settled");
        let (kind, metadata) = event_of(&l, op).await;
        assert_eq!(kind, "usage");
        assert!(metadata["detail"]["llm"].get("captured_model").is_none());
        let event: UsageEvent = serde_json::from_value(metadata).unwrap();
        assert_eq!(captured_of(&event), None);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn recovered_event_has_no_trace_or_timeline_and_still_serializes() {
    bounded(async {
        let l = Ledger::open("p8_events_recovered_bare", 2).await;
        let op = recovered(&l, None).await;
        let (_, metadata) = event_of(&l, op).await;
        for key in ["trace", "timeline", "error", "adjusts_event_id"] {
            assert!(metadata.get(key).is_none(), "{key} is absent: {metadata}");
        }
        let event: UsageEvent = serde_json::from_value(metadata.clone()).unwrap();
        assert_eq!(
            (
                event.trace,
                event.timeline,
                event.error,
                event.adjusts_event_id
            ),
            (None, None, None, None)
        );
        assert_eq!(serde_json::to_value(&event).unwrap(), metadata);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn usage_event_json_without_new_fields_still_deserializes() {
    bounded(async {
        let l = Ledger::open("p8_events_old_json", 2).await;
        let op = recovered(&l, None).await;
        let (_, metadata) = event_of(&l, op).await;
        let old: UsageEvent = serde_json::from_value(metadata.clone()).unwrap();

        let mut extended = metadata.clone();
        extended["trace"] = json!({ "trace_id": TRACE_ID, "span_id": SPAN_ID });
        extended["timeline"] = json!({
            "received": "2026-11-07T10:00:00Z",
            "admitted": "2026-11-07T10:00:00.01Z",
            "dispatched": "2026-11-07T10:00:00.02Z",
            "first_token": "2026-11-07T10:00:00.5Z",
            "completed": "2026-11-07T10:00:01Z",
        });
        extended["error"] = json!({ "kind": "upstream", "class": "rate_limited" });
        let new: UsageEvent = serde_json::from_value(extended.clone()).unwrap();
        assert_eq!(new.trace, Some(trace()));
        assert_eq!(
            new.timeline,
            Some(timeline(Some(at("2026-11-07T10:00:00.5Z"))))
        );
        assert_eq!(
            new.error,
            Some(ErrorClass::Upstream(UpstreamErrorClass::RateLimited))
        );
        assert_eq!(serde_json::to_value(&new).unwrap(), extended);
        assert_eq!(
            UsageEvent {
                trace: None,
                timeline: None,
                error: None,
                ..new
            },
            old
        );

        let mut unknown = metadata.clone();
        unknown["bogus"] = json!(1);
        assert!(serde_json::from_value::<UsageEvent>(unknown).is_err());
        let mut bad_trace = metadata;
        bad_trace["trace"] = json!({ "trace_id": "zz", "span_id": SPAN_ID });
        assert!(serde_json::from_value::<UsageEvent>(bad_trace).is_err());
        l.close().await;
    })
    .await;
}

#[test]
fn traceparent_is_accepted_only_in_the_w3c_form() {
    let valid = format!("00-{TRACE_ID}-{SPAN_ID}-01");
    let parsed = TraceRef::from_traceparent(&valid).unwrap();
    let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
    assert_eq!(hex(&parsed.trace_id), TRACE_ID);
    assert_eq!(hex(&parsed.span_id), SPAN_ID);
    assert!(TraceRef::from_traceparent(&format!("01-{TRACE_ID}-{SPAN_ID}-01-extra")).is_some());
    for bad in [
        format!("00-{TRACE_ID}-{SPAN_ID}-01-extra"),
        format!("ff-{TRACE_ID}-{SPAN_ID}-01"),
        format!("00-{}-{SPAN_ID}-01", TRACE_ID.to_uppercase()),
        format!("00-{TRACE_ID}-{}-01", SPAN_ID.to_uppercase()),
        format!("00-{}-{SPAN_ID}-01", "0".repeat(32)),
        format!("00-{TRACE_ID}-{}-01", "0".repeat(16)),
        format!("00-{}-{SPAN_ID}-01", &TRACE_ID[..31]),
        format!("00-{TRACE_ID}-{SPAN_ID}"),
        String::new(),
    ] {
        assert_eq!(TraceRef::from_traceparent(&bad), None, "{bad}");
    }
}

/// `op` settled with `meta`, authoritative at `cost`.
async fn settle_with(
    l: &Ledger,
    op: OperationId,
    lease: Lease,
    cost: &str,
    basis: SettlementBasis,
    meta: EventMeta,
) {
    let mut item = settlement(l, op, money(cost), basis);
    item.meta = meta;
    let settled = l
        .repo
        .settle(SettlementBatch {
            release: Vec::new(),
            lease: Some(lease),
            items: vec![item],
            effects: Vec::new(),
        })
        .await
        .unwrap();
    assert!(matches!(
        settled.items[0].outcome,
        SettleOutcome::Applied { .. }
    ));
}

#[tokio::test]
async fn trace_and_timeline_reach_the_usage_metadata() {
    bounded(async {
        let l = Ledger::open("p8_events_trace_timeline", 2).await;
        let (plain, plain_lease) = dispatched(&l, SettlementContract::Metered, None).await;
        let (streamed, streamed_lease) = dispatched(&l, SettlementContract::Metered, None).await;
        let meta = |first_token| EventMeta {
            trace: Some(trace()),
            timeline: Some(timeline(first_token)),
            ..EventMeta::default()
        };
        settle_with(
            &l,
            plain,
            plain_lease,
            "0.10",
            SettlementBasis::Authoritative,
            meta(None),
        )
        .await;
        let first_token = at("2026-11-07T10:00:00.5Z");
        settle_with(
            &l,
            streamed,
            streamed_lease,
            "0.10",
            SettlementBasis::Authoritative,
            meta(Some(first_token)),
        )
        .await;

        let (kind, metadata) = event_of(&l, plain).await;
        assert_eq!(kind, "usage");
        assert_eq!(metadata["trace"]["trace_id"], TRACE_ID);
        assert_eq!(metadata["trace"]["span_id"], SPAN_ID);
        assert!(metadata["timeline"].get("first_token").is_none());
        let event: UsageEvent = serde_json::from_value(metadata).unwrap();
        assert_eq!(event.timeline, Some(timeline(None)));

        let (_, metadata) = event_of(&l, streamed).await;
        let event: UsageEvent = serde_json::from_value(metadata).unwrap();
        assert_eq!(event.trace, Some(trace()));
        assert_eq!(event.timeline, Some(timeline(Some(first_token))));
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn terminal_failure_emits_usage_failed_and_a_served_request_does_not() {
    bounded(async {
        let l = Ledger::open("p8_events_usage_failed", 2).await;
        let (failed, failed_lease) = dispatched(&l, SettlementContract::Metered, None).await;
        let (served, served_lease) = dispatched(&l, SettlementContract::Metered, None).await;
        let error = ErrorClass::Upstream(UpstreamErrorClass::Overloaded);
        settle_with(
            &l,
            failed,
            failed_lease,
            "0",
            SettlementBasis::ProvenZero,
            EventMeta {
                error: Some(error),
                ..EventMeta::default()
            },
        )
        .await;
        settle_with(
            &l,
            served,
            served_lease,
            "0.10",
            SettlementBasis::Authoritative,
            EventMeta::default(),
        )
        .await;

        let (kind, metadata) = event_of(&l, failed).await;
        assert_eq!(kind, "usage_failed");
        let event: UsageEvent = serde_json::from_value(metadata).unwrap();
        assert_eq!(event.error, Some(error));
        let (kind, metadata) = event_of(&l, served).await;
        assert_eq!(kind, "usage");
        assert!(metadata.get("error").is_none());
        l.close().await;
    })
    .await;
}

fn unpriced(
    l: &Ledger,
    op: OperationId,
    deployment: DeploymentId,
    at: jiff::Timestamp,
) -> SettleItem {
    let usage = Usage {
        input_uncached: 1000,
        output_text: 100,
        ..Usage::default()
    };
    let cost = apply(
        &Prices::default(),
        &Adjustments::default(),
        &usage,
        &PricingContext {
            at,
            explicit_cache: false,
            price_version: l.price,
        },
    )
    .unwrap();
    assert!(!cost.is_complete());
    let mut detail = llm_detail(l, deployment, usage);
    if let UsageDetail::Llm { captured_model, .. } = &mut detail {
        *captured_model = Some(CAPTURED.to_owned());
    }
    SettleItem {
        op,
        event: BillingEvent::Settle {
            basis: SettlementBasis::Authoritative,
        },
        usage_detail: detail,
        cost,
        evidence: None,
        meta: EventMeta::default(),
        free_quota: None,
        settle_at_reservation: None,
    }
}

/// One revision pricing `MODEL`, and the leader lease a backfill run needs.
async fn publish_and_elect(l: &Ledger, revision: i64) -> LeaderLease {
    sqlx::query!(
        "INSERT INTO price_override_versions (revision, content) VALUES ($1, $2)",
        revision,
        json!({
            "model_price_overrides": {
                MODEL: {
                    "mode": "chat",
                    "input_cost_per_token": 0.000002,
                    "output_cost_per_token": 0.000004
                }
            }
        })
    )
    .execute(&l.pool)
    .await
    .unwrap();
    sqlx::query!(
        "INSERT INTO job_runs (job_name, leader_epoch) VALUES ($1, 1)
         ON CONFLICT (job_name) DO UPDATE SET leader_epoch = 1",
        JOB.0
    )
    .execute(&l.pool)
    .await
    .unwrap();
    LeaderLease {
        job: JOB,
        epoch: LeaderEpoch(1),
        instance: InstanceId::new(Ulid::new()),
        last_started: None,
    }
}

async fn wildcard_deployment(l: &Ledger) -> DeploymentId {
    let deployment = l.deployment().await;
    sqlx::query!(
        "UPDATE deployments SET upstream_model = '{capture}' WHERE id = $1",
        to_uuid(deployment.ulid())
    )
    .execute(&l.pool)
    .await
    .unwrap();
    deployment
}

/// `count` operations of one request admitted without budgets on `deployment`, dispatched, and
/// settled with no prices (every meter `price_missing`) in three ledger transactions, then made
/// legacy zero-settled events (`as_legacy_zero_settled`), the only kind the backfill prices.
async fn settle_unpriced_calls(l: &Ledger, deployment: DeploymentId, count: u32) {
    let request = litellm_domain::ids::RequestId::from_ulid(Ulid::new());
    let mut batch = l.batch(Vec::new(), LEGACY_PRICE_MISSING_BOUND);
    batch.request_id = request;
    let template = l.op(
        request,
        0,
        LEGACY_PRICE_MISSING_BOUND,
        litellm_domain::billing::ChargePolicy::Billable,
    );
    batch.ops = (0..count)
        .map(|part| {
            let mut op = template.clone();
            op.key.part_index = part;
            op.deployment = Some(deployment);
            op
        })
        .collect();
    let admitted = l.repo.admit(batch).await.unwrap();
    let ids: Vec<OperationId> = admitted.ops.iter().map(|op| op.id).collect();
    let lease = l
        .repo
        .dispatch(&ids, InstanceId::new(Ulid::new()))
        .await
        .unwrap()
        .lease;
    let items = admitted
        .ops
        .iter()
        .map(|op| unpriced(l, op.id, deployment, op.event_at))
        .collect();
    let settled = l
        .repo
        .settle(SettlementBatch {
            release: Vec::new(),
            lease: Some(lease),
            items,
            effects: Vec::new(),
        })
        .await
        .unwrap();
    assert_eq!(settled.items.len(), ids.len());
    as_legacy_zero_settled(&l.pool, &ids).await.unwrap();
}

#[tokio::test]
async fn price_backfill_of_a_recovered_wildcard_event_resolves_its_model() {
    bounded(async {
        let l = Ledger::open("p8_events_backfill_recovered", 2).await;
        let deployment = wildcard_deployment(&l).await;
        let mut batch = l.batch(vec![l.budget(ScopeKind::Team, monthly("100"))], "0.25");
        batch.ops[0].deployment = Some(deployment);
        batch.ops[0].contract = SettlementContract::PriceContract;
        batch.ops[0].captured_model = Some(CAPTURED.to_owned());
        let admitted = l.repo.admit(batch).await.unwrap();
        let op = admitted.ops[0].id;
        let lease = l
            .repo
            .dispatch(&[op], InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;
        recover(&l, op, lease).await;
        let priceless = unpriced(&l, op, deployment, admitted.ops[0].event_at).cost;
        sqlx::query!(
            "UPDATE spend_events
                SET price_missing = true, cost = 0, cost_breakdown = $2,
                    detail = jsonb_set(jsonb_set(detail, '{llm,usage,input_uncached}', '1000'),
                                       '{llm,usage,output_text}', '100')
              WHERE operation_id = $1",
            to_uuid(op.ulid()),
            serde_json::to_value(&priceless).unwrap()
        )
        .execute(&l.pool)
        .await
        .unwrap();

        let leader = publish_and_elect(&l, 1).await;
        let repo = PgPricingRepo::new(&l.pools);
        let report = run(
            &repo,
            &UlidGen,
            &leader,
            BackfillConfig {
                retention: Duration::from_secs(31 * 86_400),
                batch: NonZeroU32::new(10).unwrap(),
            },
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(
            (
                report.applied,
                report.unchanged,
                report.unresolved,
                report.failed
            ),
            (1, 0, 0, 0)
        );
        let adjusted = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM spend_events WHERE kind = 'spend_adjustment'"#
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(adjusted, 1);
        l.close().await;
    })
    .await;
}

/// The adjustment item for the usage event of `op`, adding `amount` under `revision`.
async fn item(l: &Ledger, op: OperationId, amount: &str, revision: u64) -> AdjustmentItem {
    let row = sqlx::query!(
        r#"SELECT event_id, (extract(epoch FROM event_at) * 1000000)::bigint AS "at!"
             FROM spend_events WHERE operation_id = $1 AND kind = 'usage'"#,
        to_uuid(op.ulid())
    )
    .fetch_one(&l.pool)
    .await
    .unwrap();
    AdjustmentItem {
        event_at: ts_from_micros(row.at).unwrap(),
        adjusts: EventId::new(from_uuid(row.event_id)),
        event_id: EventId::new(Ulid::new()),
        amount: Money::new(dec(amount)),
        breakdown: CostBreakdown {
            total: Money::new(dec(amount)),
            lines: Vec::new(),
            price_missing: BTreeSet::new(),
            price_tier_fallback: BTreeSet::new(),
            price_version: PriceVersion {
                catalog: l.price.catalog,
                overrides: OverridesRevision(revision),
            },
        },
    }
}

async fn rows_of_table(l: &Ledger, table: &str) -> i64 {
    match table {
        "adjustments" => sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM spend_events WHERE kind = 'spend_adjustment'"#
        )
        .fetch_one(&l.pool)
        .await
        .unwrap(),
        "applied" => sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM price_backfill_applied"#)
            .fetch_one(&l.pool)
            .await
            .unwrap(),
        other => panic!("unknown table {other}"),
    }
}

#[tokio::test]
async fn adjustment_writes_one_outbox_row_in_the_same_transaction() {
    bounded(async {
        let l = Ledger::open("p8_events_adjustment_outbox", 2).await;
        let deployment = wildcard_deployment(&l).await;
        settle_unpriced_calls(&l, deployment, 1).await;
        let op = sqlx::query_scalar!(r#"SELECT id AS "id!" FROM billing_operations"#)
            .fetch_one(&l.pool)
            .await
            .unwrap();
        let op = OperationId::new(from_uuid(op));
        let leader = publish_and_elect(&l, 1).await;
        let repo = PgPricingRepo::new(&l.pools);
        let original = outbox(&l).await;
        assert_eq!(original.len(), 1);

        let adjustment = item(&l, op, "0.0024", 1).await;
        let applied = repo
            .apply_adjustments(&leader, 1, vec![adjustment.clone()])
            .await
            .unwrap();
        assert_eq!((applied.applied, applied.already_applied), (1, 0));
        let rows = outbox(&l).await;
        assert_eq!(rows.len(), 2);
        let (kind, dedup, metadata) = &rows[1];
        assert_eq!(kind, "usage");
        assert_eq!(
            dedup.as_deref(),
            Some(format!("usage_adjustment:{}:1", adjustment.adjusts).as_str())
        );
        let event: UsageEvent = serde_json::from_value(metadata.clone()).unwrap();
        let source: UsageEvent = serde_json::from_value(original[0].2.clone()).unwrap();
        assert_eq!(event.event_id, adjustment.event_id);
        assert_eq!(event.adjusts_event_id, Some(adjustment.adjusts));
        assert_eq!(event.cost, adjustment.amount);
        assert!(!event.price_missing);
        assert_eq!(event.price_version.overrides, OverridesRevision(1));
        assert_eq!(event.price_version.catalog, source.price_version.catalog);
        assert_eq!(
            UsageEvent {
                event_id: source.event_id,
                cost: source.cost,
                price_missing: source.price_missing,
                price_version: source.price_version,
                adjusts_event_id: None,
                ..event
            },
            source
        );

        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn adjustment_rolls_back_with_its_outbox_row() {
    bounded(async {
        let l = Ledger::open("p8_events_adjustment_rollback", 2).await;
        let deployment = wildcard_deployment(&l).await;
        settle_unpriced_calls(&l, deployment, 1).await;
        let op = sqlx::query_scalar!(r#"SELECT id AS "id!" FROM billing_operations"#)
            .fetch_one(&l.pool)
            .await
            .unwrap();
        let leader = publish_and_elect(&l, 1).await;
        let repo = PgPricingRepo::new(&l.pools);
        let adjustment = item(&l, OperationId::new(from_uuid(op)), "0.0024", 1).await;
        sqlx::query!(
            "INSERT INTO event_outbox (event_id, kind, metadata, dedup_key)
             VALUES ($1, 'usage', '{}'::jsonb, $2)",
            to_uuid(Ulid::new()),
            format!("usage_adjustment:{}:1", adjustment.adjusts)
        )
        .execute(&l.pool)
        .await
        .unwrap();
        let before = outbox(&l).await.len();

        let refused = repo
            .apply_adjustments(&leader, 1, vec![adjustment])
            .await
            .unwrap_err();
        assert!(
            matches!(refused, PricingError::Persistence(_)),
            "{refused:?}"
        );
        assert_eq!(rows_of_table(&l, "adjustments").await, 0);
        assert_eq!(rows_of_table(&l, "applied").await, 0);
        assert_eq!(outbox(&l).await.len(), before);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn adjustment_dedup_key_is_idempotent_across_reruns() {
    bounded(async {
        let l = Ledger::open("p8_events_adjustment_dedup", 2).await;
        let deployment = wildcard_deployment(&l).await;
        settle_unpriced_calls(&l, deployment, 1).await;
        let op = sqlx::query_scalar!(r#"SELECT id AS "id!" FROM billing_operations"#)
            .fetch_one(&l.pool)
            .await
            .unwrap();
        let op = OperationId::new(from_uuid(op));
        let leader = publish_and_elect(&l, 1).await;
        sqlx::query!("INSERT INTO price_override_versions (revision, content) VALUES (2, '{}')")
            .execute(&l.pool)
            .await
            .unwrap();
        let repo = PgPricingRepo::new(&l.pools);

        let first = item(&l, op, "0.0024", 1).await;
        let rerun = AdjustmentItem {
            event_id: EventId::new(Ulid::new()),
            ..first.clone()
        };
        repo.apply_adjustments(&leader, 1, vec![first.clone()])
            .await
            .unwrap();
        let again = repo
            .apply_adjustments(&leader, 1, vec![rerun])
            .await
            .unwrap();
        assert_eq!((again.applied, again.already_applied), (0, 1));
        assert_eq!(
            outbox(&l).await.len(),
            2,
            "the usage event and one adjustment"
        );

        let next = item(&l, op, "0.0010", 2).await;
        repo.apply_adjustments(&leader, 2, vec![next.clone()])
            .await
            .unwrap();
        let keys: Vec<Option<String>> = outbox(&l)
            .await
            .into_iter()
            .skip(1)
            .map(|row| row.1)
            .collect();
        assert_eq!(
            keys,
            vec![
                Some(format!("usage_adjustment:{}:1", first.adjusts)),
                Some(format!("usage_adjustment:{}:2", next.adjusts)),
            ]
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn mass_price_backfill_is_throttled_per_run_and_per_transaction() {
    long(async {
        const EVENTS: u32 = 25_000;
        const PER_CALL: u32 = 1_000;
        let l = Ledger::open("p8_events_mass_backfill", 4).await;
        let deployment = wildcard_deployment(&l).await;
        for _ in 0..EVENTS / PER_CALL {
            settle_unpriced_calls(&l, deployment, PER_CALL).await;
        }
        let leader = publish_and_elect(&l, 1).await;
        let repo = PgPricingRepo::new(&l.pools);
        let refused = repo
            .apply_adjustments(
                &leader,
                1,
                vec![unrelated_item(); ADJUSTMENT_OUTBOX_BATCH + 1],
            )
            .await
            .unwrap_err();
        assert!(
            matches!(refused, PricingError::InvalidBatch(_)),
            "{refused:?}"
        );

        let job = PriceBackfill {
            repo,
            ids: UlidGen,
            retention: Duration::from_secs(31 * 86_400),
            batch: NonZeroU32::new(5_000).unwrap(),
        };
        let per_run = i64::try_from(MAX_ADJUSTMENTS_PER_RUN).unwrap();
        let mut seen = Vec::new();
        for _ in 0..3 {
            job.run_once(&leader).await.unwrap();
            seen.push(rows_of_table(&l, "adjustments").await);
        }
        assert_eq!(seen, [per_run, 2 * per_run, i64::from(EVENTS)]);
        let backfilled =
            sqlx::query_scalar!("SELECT overrides_revision FROM price_backfill_state WHERE id = 1")
                .fetch_one(&l.pool)
                .await
                .unwrap();
        assert_eq!(
            backfilled, 1,
            "recorded as done once the third run finished"
        );

        let exported = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_outbox WHERE dedup_key LIKE 'usage_adjustment:%'"#
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(exported, i64::from(EVENTS));
        let widest = sqlx::query_scalar!(
            r#"SELECT max(n) AS "n!" FROM (SELECT count(*) AS n FROM event_outbox
                                              WHERE dedup_key LIKE 'usage_adjustment:%'
                                              GROUP BY xmin::text) AS per_transaction"#
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert!(
            widest <= i64::try_from(ADJUSTMENT_OUTBOX_BATCH).unwrap(),
            "{widest} outbox rows in one transaction"
        );
        l.close().await;
    })
    .await;
}

fn unrelated_item() -> AdjustmentItem {
    AdjustmentItem {
        event_at: at("2026-11-07T10:00:00Z"),
        adjusts: EventId::new(Ulid::new()),
        event_id: EventId::new(Ulid::new()),
        amount: Money::new(Decimal::ONE),
        breakdown: CostBreakdown {
            total: Money::new(Decimal::ONE),
            lines: Vec::new(),
            price_missing: BTreeSet::new(),
            price_tier_fallback: BTreeSet::new(),
            price_version: PriceVersion {
                catalog: litellm_domain::ids::CatalogVersionId::new(Ulid::new()),
                overrides: OverridesRevision(1),
            },
        },
    }
}

fn asked() -> EventControls {
    EventControls {
        no_log: true,
        disabled: BTreeSet::from([IntegrationId::new(Ulid::from_parts(5, 5))]),
        mask_input: true,
        mask_output: false,
    }
}

/// One operation admitted with the controls the request asked for (none when `controls` is
/// `None`), dispatched, and its lease.
async fn dispatched_with(l: &Ledger, controls: Option<EventControls>) -> (OperationId, Lease) {
    let deployment = l.deployment().await;
    let mut batch = l.batch(vec![l.budget(ScopeKind::Team, monthly("100"))], "0.25");
    batch.ops[0].deployment = Some(deployment);
    batch.ops[0].contract = SettlementContract::PriceContract;
    if let Some(controls) = controls {
        batch
            .effects
            .push(AdmitEffect::StoreEventControls { controls });
    }
    let op = l.repo.admit(batch).await.unwrap().ops[0].id;
    let lease = l
        .repo
        .dispatch(&[op], InstanceId::new(Ulid::new()))
        .await
        .unwrap()
        .lease;
    (op, lease)
}

async fn controls_of(l: &Ledger, op: OperationId) -> Option<EventControls> {
    let (_, metadata) = event_of(l, op).await;
    let event: UsageEvent = serde_json::from_value(metadata).unwrap();
    event.controls
}

#[tokio::test]
async fn a_recovered_operation_keeps_what_the_request_asked_of_the_destinations() {
    bounded(async {
        let l = Ledger::open("p8_events_controls_recovered", 2).await;
        let (op, lease) = dispatched_with(&l, Some(asked())).await;
        recover(&l, op, lease).await;
        assert_eq!(controls_of(&l, op).await, Some(asked()));
        let spend = sqlx::query_scalar!(
            r#"SELECT event_controls AS "controls?" FROM spend_events WHERE operation_id = $1"#,
            to_uuid(op.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(spend, Some(serde_json::to_value(asked()).unwrap()));
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_request_that_asked_nothing_leaves_no_controls_behind() {
    bounded(async {
        let l = Ledger::open("p8_events_controls_none", 2).await;
        let (op, lease) = dispatched_with(&l, None).await;
        recover(&l, op, lease).await;
        assert_eq!(controls_of(&l, op).await, None);
        let stored = sqlx::query_scalar!(
            r#"SELECT event_controls AS "controls?" FROM billing_operations WHERE id = $1"#,
            to_uuid(op.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(stored, None);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn stored_controls_that_cannot_be_read_mean_do_not_log() {
    bounded(async {
        let l = Ledger::open("p8_events_controls_unreadable", 2).await;
        let (op, lease) = dispatched_with(&l, Some(asked())).await;
        sqlx::query!(
            "UPDATE billing_operations SET event_controls = '{\"no_log\": \"yes\"}'::jsonb
              WHERE id = $1",
            to_uuid(op.ulid())
        )
        .execute(&l.pool)
        .await
        .unwrap();
        recover(&l, op, lease).await;
        assert_eq!(
            controls_of(&l, op).await,
            Some(EventControls {
                no_log: true,
                ..EventControls::default()
            }),
            "an unreadable record can only tighten"
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_adjustment_event_carries_the_controls_of_the_event_it_adjusts() {
    bounded(async {
        let l = Ledger::open("p8_events_controls_adjustment", 2).await;
        let (op, lease) = dispatched_with(&l, Some(asked())).await;
        recover(&l, op, lease).await;
        let leader = publish_and_elect(&l, 1).await;
        let repo = PgPricingRepo::new(&l.pools);
        let adjustment = item(&l, op, "0.0024", 1).await;
        repo.apply_adjustments(&leader, 1, vec![adjustment.clone()])
            .await
            .unwrap();
        let rows = outbox(&l).await;
        let event: UsageEvent = serde_json::from_value(rows[1].2.clone()).unwrap();
        assert_eq!(event.adjusts_event_id, Some(adjustment.adjusts));
        assert_eq!(event.controls, Some(asked()));
        let stored = sqlx::query_scalar!(
            r#"SELECT event_controls AS "controls?" FROM spend_events
                WHERE kind = 'spend_adjustment'"#
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(stored, Some(serde_json::to_value(asked()).unwrap()));
        l.close().await;
    })
    .await;
}

/// An operation admitted on `deployment` and dispatched, with its lease.
async fn dispatched_on(l: &Ledger, deployment: DeploymentId) -> (OperationId, Lease) {
    let mut batch = l.batch(vec![l.budget(ScopeKind::Team, monthly("100"))], "0.25");
    batch.ops[0].deployment = Some(deployment);
    let op = l.repo.admit(batch).await.unwrap().ops[0].id;
    let lease = l
        .repo
        .dispatch(&[op], InstanceId::new(Ulid::new()))
        .await
        .unwrap()
        .lease;
    (op, lease)
}

async fn fail_with(l: &Ledger, op: OperationId, lease: Lease, error: ErrorClass) {
    settle_with(
        l,
        op,
        lease,
        "0",
        SettlementBasis::ProvenZero,
        EventMeta {
            error: Some(error),
            ..EventMeta::default()
        },
    )
    .await;
}

async fn llm_exception_rows(l: &Ledger) -> Vec<Value> {
    sqlx::query_scalar!(
        r#"SELECT metadata AS "metadata!" FROM event_outbox WHERE kind = 'alert' ORDER BY created_seq"#
    )
    .fetch_all(&l.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn llm_exceptions_excludes_client_errors_and_aggregates_per_window() {
    bounded(async {
        let l = Ledger::open("p8_events_llm_exceptions", 2).await;
        let paged = [
            UpstreamErrorClass::RateLimited,
            UpstreamErrorClass::PaymentRequired,
            UpstreamErrorClass::NotFound,
            UpstreamErrorClass::Timeout,
            UpstreamErrorClass::Server,
            UpstreamErrorClass::Overloaded,
            UpstreamErrorClass::Connection,
        ];
        let silent = [
            UpstreamErrorClass::Auth,
            UpstreamErrorClass::ContextWindow,
            UpstreamErrorClass::ContentPolicy,
            UpstreamErrorClass::BadRequest,
        ];
        for class in paged.iter().chain(&silent) {
            let (op, lease) = dispatched(&l, SettlementContract::Metered, None).await;
            fail_with(&l, op, lease, ErrorClass::Upstream(*class)).await;
        }
        let (op, lease) = dispatched(&l, SettlementContract::Metered, None).await;
        fail_with(&l, op, lease, ErrorClass::Cancelled).await;
        let rows = llm_exception_rows(&l).await;
        let classes: Vec<&str> = rows
            .iter()
            .map(|row| row["error_class"].as_str().unwrap())
            .collect();
        assert_eq!(
            classes,
            [
                "rate_limited",
                "payment_required",
                "not_found",
                "timeout",
                "server",
                "overloaded",
                "connection"
            ]
        );
        for row in &rows {
            assert_eq!(row["alert_type"], "llm_exceptions");
            let keys: BTreeSet<&str> = row
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            assert_eq!(
                keys,
                BTreeSet::from([
                    "alert_type",
                    "dedup_key",
                    "deployment_id",
                    "error_class",
                    "key_id",
                    "provider",
                    "request_id"
                ])
            );
        }

        let deployment = l.deployment().await;
        let before = llm_exception_rows(&l).await.len();
        for _ in 0..3 {
            let (op, lease) = dispatched_on(&l, deployment).await;
            fail_with(
                &l,
                op,
                lease,
                ErrorClass::Upstream(UpstreamErrorClass::Server),
            )
            .await;
        }
        let added = llm_exception_rows(&l).await.len() - before;
        assert!(
            (1..3).contains(&added),
            "three failures in one window wrote {added} alert rows"
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn hanging_detector_alerts_each_stuck_operation_once() {
    bounded(async {
        let l = Ledger::open("p8_events_hanging", 2).await;
        let deployment = l.deployment().await;
        let (stuck, _) = dispatched_on(&l, deployment).await;
        let (fresh, _) = dispatched_on(&l, deployment).await;
        let (realtime, _) = dispatched_on(&l, deployment).await;
        let (done, done_lease) = dispatched_on(&l, deployment).await;
        settle_with(
            &l,
            done,
            done_lease,
            "0.10",
            SettlementBasis::Authoritative,
            EventMeta::default(),
        )
        .await;
        sqlx::query!(
            "UPDATE billing_operations SET dispatched_at = clock_timestamp() - interval '1 hour'
              WHERE id = ANY($1)",
            &[
                to_uuid(stuck.ulid()),
                to_uuid(done.ulid()),
                to_uuid(realtime.ulid())
            ]
        )
        .execute(&l.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE billing_operations SET realtime = true WHERE id = $1",
            to_uuid(realtime.ulid())
        )
        .execute(&l.pool)
        .await
        .unwrap();
        let clock: std::sync::Arc<dyn litellm_ports::clock::Clock> =
            std::sync::Arc::new(litellm_app::SystemClock);
        let detector = litellm_app::alerting::HangingDetector::new(
            litellm_infra_postgres::alerting::PgAlerts::new(&l.pools),
            std::sync::Arc::new(litellm_infra_postgres::integrations::PgOpsAlertWriter::new(
                &l.pools,
                clock.clone(),
            )),
            clock,
            &litellm_app::alerting::DetectorSettings::default(),
        );
        detector.detect().await.unwrap();
        detector.detect().await.unwrap();
        let rows = sqlx::query_scalar!(
            r#"SELECT metadata AS "metadata!" FROM event_outbox
                WHERE kind = 'ops' AND metadata->>'alert_type' = 'llm_requests_hanging'"#
        )
        .fetch_all(&l.pool)
        .await
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["detail"]["operation"], stuck.to_string());
        assert_ne!(rows[0]["detail"]["operation"], fresh.to_string());
        assert_ne!(rows[0]["detail"]["operation"], realtime.to_string());
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn llm_exceptions_of_two_orgs_on_one_deployment_each_get_a_row() {
    bounded(async {
        let l = Ledger::open("p8_events_llm_exceptions_tenants", 2).await;
        let other = litellm_test_suite::tenant::TenantFixture::insert_org_team_key(&l.pool)
            .await
            .unwrap();
        let deployment = l.deployment().await;
        let error = ErrorClass::Upstream(UpstreamErrorClass::Server);
        let (mine, my_lease) = dispatched_on(&l, deployment).await;
        let mut batch = l.batch(vec![l.budget(ScopeKind::Team, monthly("100"))], "0.25");
        batch.attribution = l.attribution(other);
        batch.budgets = vec![litellm_ports::billing::BudgetScope {
            scope: super::scope_of(other, ScopeKind::Team),
            budget: monthly("100"),
            policy_version: 1,
        }];
        batch.ops[0].deployment = Some(deployment);
        let theirs = l.repo.admit(batch).await.unwrap().ops[0].id;
        let their_lease = l
            .repo
            .dispatch(&[theirs], InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;
        fail_with(&l, mine, my_lease, error).await;
        fail_with(&l, theirs, their_lease, error).await;
        let rows = llm_exception_rows(&l).await;
        assert_eq!(rows.len(), 2, "{rows:?}");
        let keys: BTreeSet<&str> = rows
            .iter()
            .map(|row| row["dedup_key"].as_str().unwrap())
            .collect();
        assert_eq!(keys.len(), 2);
        let owners: BTreeSet<_> = sqlx::query_scalar!(
            r#"SELECT org_id AS "org_id!" FROM event_outbox WHERE kind = 'alert'"#
        )
        .fetch_all(&l.pool)
        .await
        .unwrap()
        .into_iter()
        .collect();
        assert_eq!(
            owners,
            BTreeSet::from([to_uuid(l.tenant.org), to_uuid(other.org)])
        );
        l.close().await;
    })
    .await;
}
