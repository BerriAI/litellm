//! Attached operations (plan Task 23; design §8.18.8): the plan that freezes them, their
//! admission with the main call, their dispatch by phase, their settlement and the rebound of the
//! main call's bound after a `pre_call` rewrite.
//!
//! D2 exception (plan E-T21-1, control-side ruling): the attached operations are scripted by the
//! test through the `AttachedRuntime` seam, and the chat upstream is the typed `StubChat` of the
//! rig. The scripts and the stub's usage serve only to check this repository's admission,
//! dispatch and settlement arithmetic; they imitate no provider or guardrail.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use litellm_app::admission::{AdmissionFailure, PlannedOp};
use litellm_app::billing::{RecoveryConfig, RecoveryLoop};
use litellm_app::error::AppError;
use litellm_app::inference::{
    AttachedCall, AttachedDraft, AttachedError, AttachedItem, AttachedPlan, AttachedRun,
    AttachedRuntime, CallPipeline, ChatEndpoint, Phase, PricedAs, expand,
};
use litellm_app::ops::PgHealthFeed;
use litellm_app::plugins::SettlementLog;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::billing::{
    AttachedRole, CallEnd, ChargePolicy, OperationRole, SettlementContract, Slot, UsageOrigin,
};
use litellm_domain::cost::apply::{PricingContext, apply};
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    CatalogVersionId, DeploymentId, GuardrailId, InstanceId, ModelGroupId, RequestId,
};
use litellm_domain::limits::LimitPolicy;
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::billing::OperationKey;
use litellm_ports::provider::UpstreamError;
use litellm_test_suite::spans::SpanCapture;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use super::rig::{Rig, STUB, STUB_EMBED, chat, closed_base};
use super::success::expected_cost;
use crate::app::admission::e2e::{Setup, policy};
use crate::infra_postgres::billing::monthly;
use crate::support::bounded;

const EMBED_MODEL: &str = "text-embedding-3-small";

type Rewrite = Box<dyn Fn(&Value) -> Value + Send + Sync>;

struct Script {
    role: AttachedRole,
    run: AttachedRun,
    rewrite: Option<Rewrite>,
}

/// The runtime the rig mounts: the plan it freezes and the outcome of each role are set by the
/// test; an operation with no script ends as not invoked.
#[derive(Default)]
pub(crate) struct ScriptedAttached {
    drafts: Mutex<Vec<AttachedDraft>>,
    scripts: Mutex<Vec<Script>>,
    ran: Mutex<Vec<(AttachedRole, Value)>>,
    delegate: Mutex<Option<Arc<dyn AttachedRuntime>>>,
}

impl ScriptedAttached {
    pub(crate) fn delegate(&self, runtime: Arc<dyn AttachedRuntime>) {
        *self.delegate.lock().unwrap_or_else(PoisonError::into_inner) = Some(runtime);
    }

    fn delegated(&self) -> Option<Arc<dyn AttachedRuntime>> {
        self.delegate
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn mount(&self, drafts: Vec<AttachedDraft>) {
        *self.drafts.lock().unwrap_or_else(PoisonError::into_inner) = drafts;
    }

    fn script(&self, role: AttachedRole, run: AttachedRun, rewrite: Option<Rewrite>) {
        self.scripts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(Script { role, run, rewrite });
    }

    fn ran(&self) -> Vec<(AttachedRole, Value)> {
        self.ran
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl AttachedRuntime for ScriptedAttached {
    fn plan<'a>(
        &'a self,
        call: &'a AttachedCall<'a>,
    ) -> BoxFuture<'a, Result<AttachedPlan, AppError>> {
        if let Some(runtime) = self.delegated() {
            return Box::pin(async move { runtime.plan(call).await });
        }
        let drafts = self
            .drafts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        Box::pin(std::future::ready(
            AttachedPlan::freeze(drafts)
                .map_err(|_| AppError::Internal("the scripted attached plan")),
        ))
    }

    fn run<'a>(
        &'a self,
        call: &'a AttachedCall<'a>,
        item: &'a AttachedItem,
    ) -> BoxFuture<'a, AttachedRun> {
        if let Some(runtime) = self.delegated() {
            return Box::pin(async move { runtime.run(call, item).await });
        }
        self.ran
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((item.role, call.request.clone()));
        let scripts = self.scripts.lock().unwrap_or_else(PoisonError::into_inner);
        let run = match scripts.iter().find(|script| script.role == item.role) {
            Some(script) => AttachedRun {
                rewrite: script.rewrite.as_ref().map(|rewrite| rewrite(call.request)),
                ..script.run.clone()
            },
            None => AttachedRun::not_invoked(item.resource),
        };
        Box::pin(std::future::ready(run))
    }

    fn settle(
        &self,
        call: &AttachedCall<'_>,
        item: &AttachedItem,
        log: &SettlementLog,
    ) -> AttachedRun {
        match self.delegated() {
            Some(runtime) => runtime.settle(call, item, log),
            None => AttachedRun::not_invoked(item.resource),
        }
    }
}

fn dec(text: &str) -> Decimal {
    text.parse().unwrap()
}

fn bound(price: PriceVersion, amount: &str) -> UpperBound {
    UpperBound {
        amount: Money::new(dec(amount)),
        units: BTreeMap::new(),
        price_version: price,
    }
}

fn draft(
    role: AttachedRole,
    resource: ResourceRef,
    phase: Phase,
    price: PriceVersion,
    amount: &str,
) -> AttachedDraft {
    AttachedDraft {
        role,
        resource,
        bound: bound(price, amount),
        charge: ChargePolicy::Billable,
        phase,
    }
}

fn some_price() -> PriceVersion {
    PriceVersion {
        catalog: CatalogVersionId::new(Ulid::new()),
        overrides: OverridesRevision(0),
    }
}

fn guardrail() -> ResourceRef {
    ResourceRef::Guardrail(GuardrailId::new(Ulid::new()))
}

fn main_op(price: PriceVersion) -> PlannedOp {
    PlannedOp {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        key: OperationKey {
            request_id: RequestId::from_ulid(Ulid::new()),
            attempt_index: 3,
            part_index: 0,
            slot: Slot::PRIMARY,
        },
        role: OperationRole::Primary,
        parent: None,
        origin: UsageOrigin::User,
        resource: ResourceRef::ModelGroup(ModelGroupId::new(Ulid::new())),
        contract: SettlementContract::Metered,
        charge: ChargePolicy::Billable,
        bound: bound(price, "0.01"),
    }
}

#[test]
fn slots_are_deterministic_across_replays() {
    let price = some_price();
    let (g1, g2, g3) = (guardrail(), guardrail(), guardrail());
    let embedder = ResourceRef::ModelGroup(ModelGroupId::new(Ulid::new()));
    let mounted = vec![
        draft(AttachedRole::GuardrailPost, g2, Phase::Post, price, "0.001"),
        draft(
            AttachedRole::CacheEmbedding,
            embedder,
            Phase::Pre,
            price,
            "0.001",
        ),
        draft(AttachedRole::GuardrailPre, g1, Phase::Pre, price, "0.001"),
        draft(AttachedRole::GuardrailPre, g3, Phase::Pre, price, "0.001"),
        draft(
            AttachedRole::RouterEmbedding,
            embedder,
            Phase::Pre,
            price,
            "0.001",
        ),
    ];
    let plan = AttachedPlan::freeze(mounted.clone()).unwrap();
    let slots: Vec<(AttachedRole, ResourceRef, u16)> = plan
        .items()
        .iter()
        .map(|item| (item.role, item.resource, item.slot.0))
        .collect();
    assert_eq!(
        slots,
        vec![
            (AttachedRole::GuardrailPre, g1, 1),
            (AttachedRole::GuardrailPre, g3, 2),
            (AttachedRole::GuardrailPost, g2, 3),
            (AttachedRole::RouterEmbedding, embedder, 4),
            (AttachedRole::CacheEmbedding, embedder, 5),
        ],
        "the roles in their fixed order, the mounts of one role in the order they were mounted"
    );
    assert_eq!(
        AttachedPlan::freeze(mounted.clone()).unwrap(),
        plan,
        "a replay"
    );
    let reversed_roles: Vec<AttachedDraft> = [4, 3, 2, 1, 0]
        .into_iter()
        .map(|index| mounted[index].clone())
        .collect();
    let replay = AttachedPlan::freeze(reversed_roles).unwrap();
    let slot_of = |plan: &AttachedPlan, role: AttachedRole| {
        plan.items()
            .iter()
            .find(|item| item.role == role)
            .map(|item| item.slot)
    };
    for role in [
        AttachedRole::GuardrailPost,
        AttachedRole::CacheEmbedding,
        AttachedRole::RouterEmbedding,
    ] {
        assert_eq!(
            slot_of(&replay, role),
            slot_of(&plan, role),
            "{role:?} keeps its slot whatever order the roles were mounted in"
        );
    }
}

#[test]
fn a_role_runs_only_in_its_own_phase_and_the_slot_space_is_bounded() {
    let price = some_price();
    let mismatched = vec![draft(
        AttachedRole::GuardrailPre,
        guardrail(),
        Phase::Post,
        price,
        "0",
    )];
    assert_eq!(
        AttachedPlan::freeze(mismatched),
        Err(AttachedError::PhaseMismatch(
            AttachedRole::GuardrailPre,
            Phase::Post
        ))
    );
    let many = |count: usize| {
        (0..count)
            .map(|_| {
                draft(
                    AttachedRole::GuardrailPre,
                    guardrail(),
                    Phase::Pre,
                    price,
                    "0",
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        AttachedPlan::freeze(many(65_535)).unwrap().items().len(),
        65_535
    );
    assert_eq!(
        AttachedPlan::freeze(many(65_536)),
        Err(AttachedError::TooMany)
    );
}

#[test]
fn attached_items_expand_into_plan_ops_with_attached_role() {
    let price = some_price();
    let g = guardrail();
    let embedder = ResourceRef::ModelGroup(ModelGroupId::new(Ulid::new()));
    let mut metered = draft(
        AttachedRole::RouterEmbedding,
        embedder,
        Phase::Pre,
        price,
        "0.002",
    );
    metered.charge = ChargePolicy::MeteredOnly;
    let plan = AttachedPlan::freeze(vec![
        metered,
        draft(AttachedRole::GuardrailPost, g, Phase::Post, price, "0.003"),
    ])
    .unwrap();
    let main = main_op(price);
    let ops = expand(&plan, &main);
    assert_eq!(ops.len(), 2);
    assert_eq!(
        ops.iter().map(|op| op.role).collect::<Vec<_>>(),
        vec![
            OperationRole::Attached(AttachedRole::GuardrailPost),
            OperationRole::Attached(AttachedRole::RouterEmbedding),
        ]
    );
    for (op, slot) in ops.iter().zip([1u16, 2]) {
        assert_eq!(op.key.slot, Slot(slot));
        assert_eq!(op.key.request_id, main.key.request_id);
        assert_eq!(op.key.attempt_index, main.key.attempt_index);
        assert_eq!(op.key.part_index, 0);
        assert_eq!(op.parent, Some(main.key), "a child of the main operation");
        assert_ne!(
            op.origin,
            UsageOrigin::User,
            "only the main call counts as a request"
        );
    }
    assert_eq!(ops[0].resource, g);
    assert_eq!(ops[1].resource, embedder);
    assert_eq!(ops[0].charge, ChargePolicy::Billable);
    assert_eq!(ops[1].charge, ChargePolicy::MeteredOnly);
    assert_eq!(ops[1].origin, UsageOrigin::RouterEmbedding);
}

pub(crate) type OpRow = (
    i32,
    String,
    Option<String>,
    i32,
    String,
    Option<String>,
    String,
    String,
    String,
    uuid::Uuid,
    Option<Decimal>,
    Decimal,
    Option<Value>,
    Option<uuid::Uuid>,
    uuid::Uuid,
);

type Brief<'a> = (i32, i32, Option<&'a str>, &'a str, Option<&'a str>);

fn brief(rows: &[OpRow]) -> Vec<Brief<'_>> {
    rows.iter()
        .map(|row| {
            (
                row.0,
                row.3,
                row.2.as_deref(),
                row.4.as_str(),
                row.5.as_deref(),
            )
        })
        .collect()
}

pub(crate) async fn ops(rig: &Rig, request: RequestId) -> Vec<OpRow> {
    sqlx::query!(
        "SELECT slot, role, attached_role, attempt_index, state, settlement_basis, charge_policy,
                origin, resource_kind, resource_id, settled_amount, upper_bound, evidence,
                parent_operation_id, id
           FROM billing_operations WHERE request_id = $1 ORDER BY attempt_index, part_index, slot",
        to_uuid(request.ulid())
    )
    .fetch_all(rig.pg())
    .await
    .unwrap()
    .into_iter()
    .map(|row| {
        (
            row.slot,
            row.role,
            row.attached_role,
            row.attempt_index,
            row.state,
            row.settlement_basis,
            row.charge_policy,
            row.origin,
            row.resource_kind,
            row.resource_id,
            row.settled_amount,
            row.upper_bound,
            row.evidence,
            row.parent_operation_id,
            row.id,
        )
    })
    .collect()
}

pub(crate) type EventRow = (
    i32,
    String,
    Option<String>,
    String,
    String,
    Option<String>,
    Decimal,
    String,
    uuid::Uuid,
    bool,
);

pub(crate) async fn events(rig: &Rig, request: RequestId) -> Vec<EventRow> {
    sqlx::query!(
        "SELECT slot, role, attached_role, origin, charge_policy, settlement_basis, cost,
                resource_kind, resource_id, cache_hit
           FROM spend_events WHERE request_id = $1 ORDER BY slot",
        to_uuid(request.ulid())
    )
    .fetch_all(rig.pg())
    .await
    .unwrap()
    .into_iter()
    .map(|row| {
        (
            row.slot,
            row.role,
            row.attached_role,
            row.origin,
            row.charge_policy,
            row.settlement_basis,
            row.cost,
            row.resource_kind,
            row.resource_id,
            row.cache_hit,
        )
    })
    .collect()
}

pub(crate) async fn key_account(rig: &Rig) -> (Decimal, Decimal) {
    let row = sqlx::query!(
        r#"SELECT coalesce(sum(settled), 0) AS "settled!", coalesce(sum(reserved), 0) AS "reserved!"
           FROM budget_accounts WHERE scope_kind = 'key' AND resource_kind IS NULL"#
    )
    .fetch_one(rig.pg())
    .await
    .unwrap();
    (row.settled, row.reserved)
}

pub(crate) async fn call(
    rig: &Rig,
    body: Value,
) -> (
    RequestId,
    Result<litellm_app::inference::CallResponse<ChatEndpoint>, AppError>,
) {
    let inbound = rig.inbound(body, &[]);
    let request = inbound.request_id;
    (request, rig.pipe.run(inbound).await)
}

async fn chat_group(rig: &mut Rig, name: &str) -> ModelGroupId {
    let group = rig
        .group(name, ModelGroupKind::Exact, Default::default())
        .await;
    rig.deployment(group, STUB, closed_base(), "gpt-4o").await;
    group
}

async fn embedder(rig: &mut Rig) -> (ModelGroupId, DeploymentId) {
    let group = rig
        .group("embedder", ModelGroupKind::Exact, Default::default())
        .await;
    let deployment = rig
        .deployment(group, STUB_EMBED, closed_base(), EMBED_MODEL)
        .await;
    (group, deployment)
}

fn embedding_run(group: ModelGroupId, deployment: DeploymentId, tokens: u64) -> AttachedRun {
    AttachedRun {
        end: CallEnd::CompletedWithUsage,
        detail: UsageDetail::Llm {
            requested_group: group,
            served_group: group,
            deployment,
            provider: STUB_EMBED.to_owned(),
            captured_model: None,
            usage: Usage {
                input_uncached: tokens,
                requests: 1,
                ..Usage::default()
            },
            cache_hit: false,
        },
        priced_as: Some(PricedAs {
            provider: STUB_EMBED.to_owned(),
            model: EMBED_MODEL.to_owned(),
            unit_prices: Default::default(),
        }),
        rewrite: None,
        reject: None,
        response_headers: Vec::new(),
        carry: None,
    }
}

fn embedding_cost(rig: &Rig, tokens: u64) -> Money {
    let snapshot = rig.stack.running.handle.load();
    let entry = snapshot
        .catalog
        .as_deref()
        .unwrap()
        .entry(EMBED_MODEL)
        .unwrap();
    apply(
        &entry.lowered.prices,
        &entry.lowered.adjustments,
        &Usage {
            input_uncached: tokens,
            requests: 1,
            ..Usage::default()
        },
        &PricingContext {
            at: jiff::Timestamp::now(),
            explicit_cache: false,
            price_version: rig.stack.price,
        },
    )
    .unwrap()
    .total
}

fn zero_cost_run(resource: ResourceRef) -> AttachedRun {
    AttachedRun {
        end: CallEnd::ErrorBeforeCommit {
            no_charge_declared: true,
        },
        ..AttachedRun::not_invoked(resource)
    }
}

fn txns(cap: &SpanCapture) -> (usize, usize, usize) {
    (
        cap.closed("billing.admit_txn").len(),
        cap.closed("billing.dispatch_txn").len(),
        cap.closed("billing.settle_txn").len(),
    )
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn primary_and_attached_admitted_in_one_transaction() {
    bounded(async {
        let mut rig = Rig::open("att_admit", Setup::default()).await;
        chat_group(&mut rig, "main").await;
        let (embedder_group, _) = embedder(&mut rig).await;
        rig.publish().await;
        let price = rig.stack.price;
        let (pre, post) = (guardrail(), guardrail());
        rig.attached.mount(vec![
            draft(
                AttachedRole::GuardrailPost,
                post,
                Phase::Post,
                price,
                "0.001",
            ),
            draft(
                AttachedRole::CacheEmbedding,
                ResourceRef::ModelGroup(embedder_group),
                Phase::Pre,
                price,
                "0.001",
            ),
            draft(AttachedRole::GuardrailPre, pre, Phase::Pre, price, "0.001"),
        ]);
        let cap = SpanCapture::install();
        let (request, outcome) = call(&rig, chat("main")).await;
        outcome.unwrap();
        assert_eq!(
            txns(&cap).0,
            1,
            "one admission transaction for all four operations"
        );
        let plans = rig.plans.lock().unwrap().clone();
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].ops.len(), 4);
        assert_eq!(plans[0].ops[0].role, OperationRole::Primary);
        let rows = ops(&rig, request).await;
        assert_eq!(rows.len(), 4);
        let primary = rows[0].14;
        assert_eq!(rows[0].1, "primary");
        assert_eq!(
            rows[1..]
                .iter()
                .map(|row| (row.0, row.1.as_str(), row.2.as_deref(), row.13))
                .collect::<Vec<_>>(),
            vec![
                (1, "attached", Some("guardrail_pre"), Some(primary)),
                (2, "attached", Some("guardrail_post"), Some(primary)),
                (3, "attached", Some("cache_embedding"), Some(primary)),
            ],
            "slots follow the fixed role order and every attached operation names its parent"
        );
        assert!(
            rows.iter().all(|row| row.4 == "settled"),
            "{:?}",
            brief(&rows)
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn empty_attached_plan_leaves_p3_transaction_counts_unchanged() {
    bounded(async {
        let mut rig = Rig::open("att_empty", Setup::default()).await;
        chat_group(&mut rig, "main").await;
        rig.publish().await;
        let cap = SpanCapture::install();
        let (request, outcome) = call(&rig, chat("main")).await;
        outcome.unwrap();
        assert_eq!(txns(&cap), (1, 1, 1));
        assert_eq!(ops(&rig, request).await.len(), 1);
        assert!(rig.attached.ran().is_empty());
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn pre_phase_dispatch_adds_exactly_one_commit() {
    bounded(async {
        let mut rig = Rig::open("att_pre_commit", Setup::default()).await;
        chat_group(&mut rig, "main").await;
        rig.publish().await;
        let price = rig.stack.price;
        rig.attached.mount(vec![
            draft(
                AttachedRole::GuardrailPre,
                guardrail(),
                Phase::Pre,
                price,
                "0.001",
            ),
            draft(
                AttachedRole::RouterClassifier,
                guardrail(),
                Phase::Pre,
                price,
                "0.001",
            ),
        ]);
        let cap = SpanCapture::install();
        let (_, outcome) = call(&rig, chat("main")).await;
        outcome.unwrap();
        assert_eq!(
            txns(&cap),
            (1, 2, 1),
            "the pre-call operations are dispatched in one transaction of their own, however many"
        );
        let ran: Vec<AttachedRole> = rig
            .attached
            .ran()
            .into_iter()
            .map(|(role, _)| role)
            .collect();
        assert_eq!(
            ran,
            vec![AttachedRole::GuardrailPre, AttachedRole::RouterClassifier],
            "in slot order, before the upstream call"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn during_and_post_dispatch_with_primary_in_same_transaction() {
    bounded(async {
        let mut rig = Rig::open("att_during_post", Setup::default()).await;
        chat_group(&mut rig, "main").await;
        rig.publish().await;
        let price = rig.stack.price;
        rig.attached.mount(vec![
            draft(
                AttachedRole::GuardrailDuring,
                guardrail(),
                Phase::During,
                price,
                "0.001",
            ),
            draft(
                AttachedRole::GuardrailPost,
                guardrail(),
                Phase::Post,
                price,
                "0.001",
            ),
        ]);
        let cap = SpanCapture::install();
        let (request, outcome) = call(&rig, chat("main")).await;
        outcome.unwrap();
        assert_eq!(
            txns(&cap),
            (1, 1, 1),
            "no dispatch transaction of their own"
        );
        assert!(
            rig.attached.ran().is_empty(),
            "nothing before the upstream call to run"
        );
        let rows = ops(&rig, request).await;
        assert!(
            rows[1..]
                .iter()
                .all(|row| row.4 == "settled" && row.5.as_deref() == Some("proven_zero")),
            "dispatched with the main call, so settled rather than cancelled: {:?}",
            brief(&rows)
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn unused_dispatched_attached_settles_not_invoked_with_in_process_evidence() {
    bounded(async {
        let mut rig = Rig::open("att_not_invoked", Setup::default()).await;
        chat_group(&mut rig, "main").await;
        rig.publish().await;
        let price = rig.stack.price;
        rig.attached.mount(vec![
            draft(
                AttachedRole::GuardrailPre,
                guardrail(),
                Phase::Pre,
                price,
                "0.001",
            ),
            draft(
                AttachedRole::GuardrailPost,
                guardrail(),
                Phase::Post,
                price,
                "0.001",
            ),
        ]);
        *rig.stub.fail.lock().unwrap() = Some(UpstreamError {
            class: litellm_domain::router::UpstreamErrorClass::BadRequest,
            status: Some(422),
            provider_code: None,
            retry_after: None,
            sent: true,
        });
        let (request, outcome) = call(&rig, chat("main")).await;
        assert!(outcome.is_err());
        let rows = ops(&rig, request).await;
        let post: Vec<&OpRow> = rows
            .iter()
            .filter(|row| row.2.as_deref() == Some("guardrail_post"))
            .collect();
        assert!(!post.is_empty());
        for row in post {
            assert_eq!(row.4, "settled");
            assert_eq!(row.5.as_deref(), Some("proven_zero"));
            assert_eq!(row.10, Some(Decimal::ZERO));
            let evidence = row.12.as_ref().expect("the evidence says why");
            assert_eq!(evidence["source"], "in_process_confirmation");
            assert_eq!(evidence["reason"], "not_invoked");
        }
        let pre = rows
            .iter()
            .find(|row| row.2.as_deref() == Some("guardrail_pre"))
            .unwrap();
        assert_eq!(
            pre.4, "settled",
            "the pre-call operation ran and is settled too"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn later_attempts_admit_their_own_post_operations_but_not_the_pre_ones() {
    bounded(async {
        let mut rig = Rig::open("att_attempts", Setup::default()).await;
        let mut routing = litellm_domain::router::policy::RoutingPolicy::default();
        routing.retry.base_ms = 1;
        routing.retry.max_ms = 1;
        let group = rig
            .group(
                "main",
                ModelGroupKind::Exact,
                litellm_test_suite::tenant::GroupPolicy {
                    routing,
                    ..Default::default()
                },
            )
            .await;
        for _ in 0..2 {
            rig.deployment(group, STUB, closed_base(), "gpt-4o").await;
        }
        rig.publish().await;
        let price = rig.stack.price;
        rig.attached.mount(vec![
            draft(
                AttachedRole::GuardrailPre,
                guardrail(),
                Phase::Pre,
                price,
                "0.001",
            ),
            draft(
                AttachedRole::GuardrailPost,
                guardrail(),
                Phase::Post,
                price,
                "0.001",
            ),
        ]);
        *rig.stub.fail.lock().unwrap() = Some(UpstreamError {
            class: litellm_domain::router::UpstreamErrorClass::Server,
            status: Some(500),
            provider_code: None,
            retry_after: None,
            sent: true,
        });
        let (request, outcome) = call(&rig, chat("main")).await;
        assert!(outcome.is_err());
        let rows = ops(&rig, request).await;
        let attempts = rows.iter().map(|row| row.3).max().unwrap() + 1;
        assert!(attempts > 1, "the failure is retried");
        let count = |role: &str| {
            rows.iter()
                .filter(|row| row.2.as_deref() == Some(role))
                .count()
        };
        assert_eq!(
            count("guardrail_pre"),
            1,
            "what ran before the first call runs once"
        );
        assert_eq!(
            count("guardrail_post"),
            usize::try_from(attempts).unwrap(),
            "each attempt has its own operation for the check of its response"
        );
        assert!(
            rows.iter()
                .filter(|row| row.2.is_some())
                .all(|row| row.4 == "settled"),
            "{:?}",
            brief(&rows)
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn crash_leaves_attached_and_primary_uncertain_together() {
    bounded(async {
        let lease = Duration::from_secs(3);
        let setup = Setup {
            lease_ttl: lease,
            ..Setup::default()
        };
        let mut rig = Rig::open("att_crash", setup).await;
        chat_group(&mut rig, "main").await;
        rig.publish().await;
        let price = rig.stack.price;
        rig.attached.mount(vec![
            draft(
                AttachedRole::GuardrailDuring,
                guardrail(),
                Phase::During,
                price,
                "0.001",
            ),
            draft(
                AttachedRole::GuardrailPost,
                guardrail(),
                Phase::Post,
                price,
                "0.001",
            ),
        ]);
        rig.stub.pause.store(true, Ordering::SeqCst);
        let inbound = rig.inbound(chat("main"), &[]);
        let request = inbound.request_id;
        let pipeline = CallPipeline::<ChatEndpoint, _>::new(Arc::clone(&rig.svc));
        let task = tokio::spawn(async move { pipeline.run(inbound).await.map(|_| ()) });
        rig.stub.entered.notified().await;
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        let (_feed, health) = PgHealthFeed::channel();
        let stop = CancellationToken::new();
        let recovery = tokio::spawn(RecoveryLoop::run(
            rig.stack.repo.clone(),
            InstanceId::new(Ulid::new()),
            health,
            RecoveryConfig {
                interval: Duration::from_millis(200),
                batch: 100,
                lease_ttl: lease,
                paused: false,
            },
            Arc::from(Vec::new()),
            stop.clone(),
        ));
        let started = Instant::now();
        loop {
            let rows = ops(&rig, request).await;
            if rows.len() == 3 && rows.iter().all(|row| row.4 == "uncertain") {
                break;
            }
            assert!(
                started.elapsed() < Duration::from_secs(15),
                "the three operations did not become uncertain together: {:?}",
                brief(&rows)
            );
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        stop.cancel();
        recovery.await.unwrap();
        rig.close().await;
    })
    .await;
}

fn longer(text: &str) -> Rewrite {
    let text = text.to_owned();
    Box::new(move |request| {
        let mut changed = request.clone();
        changed["messages"][0]["content"] = json!(text);
        changed
    })
}

fn zero_run(rig: &Rig, role: AttachedRole) {
    rig.attached.script(
        role,
        zero_cost_run(guardrail()),
        Some(longer(&"word ".repeat(2_000))),
    );
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn rewrite_growing_bound_triggers_rebound() {
    bounded(async {
        let setup = Setup {
            key_policy: Some(policy(Some(monthly("0.50")), None)),
            ..Setup::default()
        };
        let mut rig = Rig::open("att_rebound", setup).await;
        chat_group(&mut rig, "main").await;
        rig.publish().await;
        let price = rig.stack.price;
        *rig.stub.bound_per_input_token.lock().unwrap() = dec("0.0001");
        rig.attached.mount(vec![draft(
            AttachedRole::GuardrailPre,
            guardrail(),
            Phase::Pre,
            price,
            "0.001",
        )]);
        zero_run(&rig, AttachedRole::GuardrailPre);

        let (request, outcome) = call(&rig, chat("main")).await;
        outcome.unwrap();
        let admitted = rig.plans.lock().unwrap()[0].ops[0].bound.amount;
        let rows = ops(&rig, request).await;
        assert!(
            rows[0].11 > admitted.amount(),
            "the main operation's bound was raised to the rewritten request's: {} vs {admitted:?}",
            rows[0].11
        );
        let sent = rig.stub.seen.lock().unwrap()[0].messages[0].clone();
        assert!(serde_json::to_string(&sent).unwrap().contains("word word"));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn rewrite_refused_by_budget_is_402_and_keeps_executed_attached_settled() {
    bounded(async {
        let setup = Setup {
            key_policy: Some(policy(Some(monthly("0.50")), None)),
            ..Setup::default()
        };
        let mut rig = Rig::open("att_refused", setup).await;
        chat_group(&mut rig, "main").await;
        rig.publish().await;
        let price = rig.stack.price;
        *rig.stub.bound_per_input_token.lock().unwrap() = dec("0.001");
        rig.attached.mount(vec![draft(
            AttachedRole::GuardrailPre,
            guardrail(),
            Phase::Pre,
            price,
            "0.001",
        )]);
        zero_run(&rig, AttachedRole::GuardrailPre);
        let calls = rig.stub.calls.load(Ordering::SeqCst);
        let (refused, outcome) = call(&rig, chat("main")).await;
        assert!(
            matches!(
                outcome,
                Err(AppError::Admission(AdmissionFailure::BudgetExceeded { .. }))
            ),
            "{outcome:?}"
        );
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            calls,
            "nothing was sent"
        );
        let rows = ops(&rig, refused).await;
        let pre = rows
            .iter()
            .find(|row| row.2.as_deref() == Some("guardrail_pre"))
            .unwrap();
        assert_eq!(
            (pre.4.as_str(), pre.5.as_deref()),
            ("settled", Some("proven_zero"))
        );
        assert_eq!(rows[0].4, "cancelled", "the main operation never ran");
        assert_eq!(
            key_account(&rig).await.1,
            Decimal::ZERO,
            "nothing stays reserved"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn metered_only_attached_is_recorded_but_not_added_to_budget_account() {
    bounded(async {
        let setup = Setup {
            key_policy: Some(policy(Some(monthly("100.00")), None)),
            ..Setup::default()
        };
        let mut rig = Rig::open("att_metered", setup).await;
        chat_group(&mut rig, "main").await;
        let (group, deployment) = embedder(&mut rig).await;
        rig.publish().await;
        let price = rig.stack.price;
        let mut metered = draft(
            AttachedRole::RouterEmbedding,
            ResourceRef::ModelGroup(group),
            Phase::Pre,
            price,
            "0.01",
        );
        metered.charge = ChargePolicy::MeteredOnly;
        rig.attached.mount(vec![metered]);
        rig.attached.script(
            AttachedRole::RouterEmbedding,
            embedding_run(group, deployment, 500),
            None,
        );
        let (request, outcome) = call(&rig, chat("main")).await;
        outcome.unwrap();
        let primary = expected_cost(&rig);
        let attached = embedding_cost(&rig, 500);
        assert!(attached > Money::ZERO);
        let recorded = events(&rig, request).await;
        let embedding = recorded.iter().find(|row| row.2.is_some()).unwrap();
        assert_eq!(embedding.4, "metered_only");
        assert_eq!(embedding.6, attached.amount(), "the amount is recorded");
        assert_eq!(
            key_account(&rig).await,
            (primary.amount(), Decimal::ZERO),
            "the budget account holds the main call alone"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn attached_embedding_bills_to_embedding_group_not_primary_group() {
    bounded(async {
        let setup = Setup {
            key_policy: Some(policy(Some(monthly("100.00")), None)),
            ..Setup::default()
        };
        let mut rig = Rig::open("att_group", setup).await;
        let main = chat_group(&mut rig, "main").await;
        let (group, deployment) = embedder(&mut rig).await;
        rig.publish().await;
        let price = rig.stack.price;
        rig.attached.mount(vec![draft(
            AttachedRole::CacheEmbedding,
            ResourceRef::ModelGroup(group),
            Phase::Pre,
            price,
            "0.01",
        )]);
        rig.attached.script(
            AttachedRole::CacheEmbedding,
            embedding_run(group, deployment, 500),
            None,
        );
        let (request, outcome) = call(&rig, chat("main")).await;
        outcome.unwrap();
        let recorded = events(&rig, request).await;
        let by_resource: BTreeMap<uuid::Uuid, Decimal> =
            recorded.iter().map(|row| (row.8, row.6)).collect();
        assert_eq!(
            by_resource[&to_uuid(main.ulid())],
            expected_cost(&rig).amount()
        );
        assert_eq!(
            by_resource[&to_uuid(group.ulid())],
            embedding_cost(&rig, 500).amount()
        );

        let limited = LimitPolicy {
            budget: Some(monthly("100.00")),
            resource_budgets: BTreeMap::from([(ResourceRef::ModelGroup(group), monthly("0.0005"))]),
            ..LimitPolicy::default()
        };
        sqlx::query!(
            "UPDATE api_keys SET limit_policy = $2 WHERE id = $1",
            to_uuid(rig.stack.key.key.ulid()),
            serde_json::to_value(&limited).unwrap()
        )
        .execute(rig.pg())
        .await
        .unwrap();
        rig.publish().await;
        let (refused, outcome) = call(&rig, chat("main")).await;
        let Err(AppError::Admission(AdmissionFailure::BudgetExceeded { scope })) = outcome else {
            panic!("the embedding group's own budget applies to its attached operation");
        };
        assert_eq!(scope.resource, Some(ResourceRef::ModelGroup(group)));
        assert!(
            ops(&rig, refused).await.is_empty(),
            "the whole admission rolled back"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn cache_hit_settles_primary_zero_but_cache_embedding_attached_still_settles() {
    bounded(async {
        let mut rig = Rig::open("att_cache", Setup::default()).await;
        chat_group(&mut rig, "main").await;
        let (group, deployment) = embedder(&mut rig).await;
        rig.publish().await;
        let price = rig.stack.price;
        let (_, first) = call(&rig, chat("main")).await;
        first.unwrap();
        rig.attached.mount(vec![
            draft(
                AttachedRole::CacheEmbedding,
                ResourceRef::ModelGroup(group),
                Phase::Pre,
                price,
                "0.01",
            ),
            draft(
                AttachedRole::GuardrailPost,
                guardrail(),
                Phase::Post,
                price,
                "0.001",
            ),
        ]);
        rig.attached.script(
            AttachedRole::CacheEmbedding,
            embedding_run(group, deployment, 300),
            None,
        );
        rig.cache_reuse.store(true, Ordering::SeqCst);
        let (request, hit) = call(&rig, chat("main")).await;
        hit.unwrap();
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            1,
            "served from the cache"
        );
        let recorded = events(&rig, request).await;
        assert_eq!(
            recorded.len(),
            3,
            "the main call, the post check that was not invoked and the embedding: {recorded:?}"
        );
        assert_eq!(
            (recorded[0].1.as_str(), recorded[0].6, recorded[0].9),
            ("primary", Decimal::ZERO, true)
        );
        assert_eq!(recorded[1].2.as_deref(), Some("guardrail_post"));
        assert_eq!(
            (recorded[1].5.as_deref(), recorded[1].6),
            (Some("proven_zero"), Decimal::ZERO)
        );
        assert_eq!(recorded[2].2.as_deref(), Some("cache_embedding"));
        assert_eq!(recorded[2].6, embedding_cost(&rig, 300).amount());
        let rows = ops(&rig, request).await;
        let post = rows
            .iter()
            .find(|row| row.2.as_deref() == Some("guardrail_post"))
            .unwrap();
        assert_eq!(
            post.4, "settled",
            "a hit still runs the output checks, so the check is dispatched and ends not invoked"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn request_level_aggregate_total_equals_sum_of_events() {
    bounded(async {
        let mut rig = Rig::open("att_total", Setup::default()).await;
        chat_group(&mut rig, "main").await;
        let (group, deployment) = embedder(&mut rig).await;
        rig.publish().await;
        let price = rig.stack.price;
        rig.attached.mount(vec![
            draft(
                AttachedRole::RouterEmbedding,
                ResourceRef::ModelGroup(group),
                Phase::Pre,
                price,
                "0.01",
            ),
            draft(
                AttachedRole::CacheEmbedding,
                ResourceRef::ModelGroup(group),
                Phase::Pre,
                price,
                "0.01",
            ),
        ]);
        rig.attached.script(
            AttachedRole::RouterEmbedding,
            embedding_run(group, deployment, 200),
            None,
        );
        rig.attached.script(
            AttachedRole::CacheEmbedding,
            embedding_run(group, deployment, 300),
            None,
        );
        let (request, outcome) = call(&rig, chat("main")).await;
        outcome.unwrap();
        let recorded = events(&rig, request).await;
        assert_eq!(recorded.len(), 3);
        let total = recorded.iter().fold(Decimal::ZERO, |sum, row| sum + row.6);
        let expected = expected_cost(&rig)
            .checked_add(embedding_cost(&rig, 200))
            .unwrap()
            .checked_add(embedding_cost(&rig, 300))
            .unwrap();
        assert_eq!(total, expected.amount());
        let settled = ops(&rig, request)
            .await
            .iter()
            .fold(Decimal::ZERO, |sum, row| sum + row.10.unwrap_or_default());
        assert_eq!(settled, total, "the ledger and the events agree");
        rig.close().await;
    })
    .await;
}

#[test]
fn no_attached_role_counts_as_a_user_request_and_dedicated_origins_are_kept() {
    let price = some_price();
    let phase_of = |role: AttachedRole| match role {
        AttachedRole::GuardrailDuring => Phase::During,
        AttachedRole::GuardrailPost | AttachedRole::GuardrailLogging => Phase::Post,
        _ => Phase::Pre,
    };
    let roles = [
        AttachedRole::GuardrailPre,
        AttachedRole::GuardrailDuring,
        AttachedRole::GuardrailPost,
        AttachedRole::GuardrailLogging,
        AttachedRole::RouterClassifier,
        AttachedRole::RouterEmbedding,
        AttachedRole::CacheEmbedding,
        AttachedRole::ToolFilterEmbedding,
        AttachedRole::Compaction,
        AttachedRole::RagEmbedding,
        AttachedRole::RagRerank,
        AttachedRole::RagVectorSearch,
    ];
    let drafts = roles
        .iter()
        .map(|role| draft(*role, guardrail(), phase_of(*role), price, "0"))
        .collect();
    let plan = AttachedPlan::freeze(drafts).unwrap();
    let ops = expand(&plan, &main_op(price));
    assert_eq!(ops.len(), roles.len());
    for op in &ops {
        assert_ne!(
            op.origin,
            UsageOrigin::User,
            "{:?} must not count as a request",
            op.role
        );
    }
    let origin_of = |role: AttachedRole| {
        ops.iter()
            .find(|op| op.role == OperationRole::Attached(role))
            .map(|op| op.origin)
    };
    assert_eq!(
        origin_of(AttachedRole::RouterClassifier),
        Some(UsageOrigin::RouterClassifier)
    );
    assert_eq!(
        origin_of(AttachedRole::RouterEmbedding),
        Some(UsageOrigin::RouterEmbedding)
    );
    assert_eq!(
        origin_of(AttachedRole::Compaction),
        Some(UsageOrigin::Compaction)
    );
    for role in [
        AttachedRole::RagEmbedding,
        AttachedRole::RagRerank,
        AttachedRole::RagVectorSearch,
    ] {
        assert_eq!(origin_of(role), Some(UsageOrigin::RagSubcall));
    }
}
