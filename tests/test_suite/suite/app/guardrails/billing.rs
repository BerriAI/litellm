//! The `pre_call` checks of guardrails that cost money, as attached operations of the request
//! (plan Task 43; design §8.20.5, §8.18.8): they are reserved with the main call, run after
//! admission, settle with it, and a blocking one cancels the main call while it settles.
//!
//! The vendor is a typed driver whose answers (units billed, verdict) are supplied by the test:
//! it imitates no real guardrail and serves only to check this repository's admission, dispatch
//! and settlement arithmetic. The prices are the rows of the embedded catalog.

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use litellm_app::admission::AdmissionFailure;
use litellm_app::error::AppError;
use litellm_app::guardrails::billing::GuardrailAttached;
use litellm_app::guardrails::binder::NoModelCalls;
use litellm_app::inference::{CallResponse, ChatEndpoint, ClientStream, ResponseBody};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::cost::apply::{PricingContext, apply};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::verdict::{BlockPresentation, BlockStatus, Blocked, Verdict};
use litellm_domain::ids::{GuardrailId, ModelGroupId, RequestId};
use litellm_domain::money::{Money, Quantity, UnitPrice};
use litellm_domain::router::policy::RoutingPolicy;
use litellm_domain::usage::{GuardrailUnitName, ServiceUnit, Usage};
use litellm_infra_guardrails_core::StaticGuardrailRegistry;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, Metering, ModeSet,
    ResolvedGuardrail, UnitBasis, UnitRule, Unmetered,
};
use litellm_ports::integration::ConfigError;
use litellm_test_suite::tenant::{GroupPolicy, GuardrailFixture, InstanceSpec};
use rust_decimal::Decimal;
use serde_json::{Value, json};
use ulid::Ulid;

use super::OUTPUT_CHARS_PER_TOKEN;
use super::binder::{publish_all, wire};
use crate::app::admission::e2e::{Setup, policy};
use crate::app::inference::attached::{call, events, key_account, ops};
use crate::app::inference::rig::{
    Rig, STUB, Scripted, closed_base, default_script, delta, offset_from_now, price_content,
};
use crate::app::inference::success::{PRICED_MODEL, expected_cost};
use crate::infra_postgres::billing::monthly;
use crate::support::bounded;

const UNIT: &str = "contentPolicyUnits";
const PRICED_ROW: &str = "bedrock/guardrails";
const CHARS_PER_UNIT: u64 = 1000;
const INPUT_CHARS: usize = 2500;
const BOUND_UNITS: u64 = 3;

#[derive(Clone, Copy)]
enum Answer {
    Units(u64),
    Silent,
    Block(u64),
    BlockOnSecond(u64),
    Route,
    Fail,
}

#[derive(Clone, Copy)]
struct Case {
    mounted: &'static [Mode],
    supported: &'static [Mode],
    answer: Answer,
    priced: bool,
    in_spend: bool,
    free_on_failure: bool,
    provider: &'static str,
    row: &'static str,
    stream_policy: Option<&'static str>,
    params: Option<&'static str>,
    output_chars_per_token: u64,
    /// The driver states 0.0 for its unit itself, as a free tier does.
    stated_free: bool,
}

impl Case {
    fn new(answer: Answer) -> Case {
        Case {
            mounted: &[Mode::PreCall],
            supported: &[Mode::PreCall],
            answer,
            priced: true,
            in_spend: true,
            free_on_failure: false,
            provider: "bedrock",
            row: PRICED_ROW,
            stream_policy: None,
            params: None,
            output_chars_per_token: OUTPUT_CHARS_PER_TOKEN,
            stated_free: false,
        }
    }
}

fn refusal() -> Verdict {
    Verdict::Block(Blocked {
        guardrail: "paid_probe".to_owned(),
        reason: "refused".to_owned(),
        categories: Vec::new(),
        detection: None,
        presentation: BlockPresentation::Error {
            status: BlockStatus::BadRequest,
        },
    })
}

struct PaidDriver {
    case: Case,
    calls: Arc<AtomicU64>,
}

impl GuardrailDriver for PaidDriver {
    fn name(&self) -> &'static str {
        "paid_probe"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(self.case.supported)
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            ..Capabilities::default()
        }
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        self.case
            .priced
            .then(|| Metering {
                provider: self.case.provider.to_owned(),
                model: self.case.row.to_owned(),
                units: vec![UnitRule {
                    unit: GuardrailUnitName::new(UNIT),
                    basis: UnitBasis::Chars {
                        per_unit: NonZeroU64::new(CHARS_PER_UNIT).unwrap(),
                    },
                }],
                in_spend: self.case.in_spend,
                free_on_failure: self.case.free_on_failure,
                unit_prices: if self.case.stated_free {
                    BTreeMap::from([(GuardrailUnitName::new(UNIT), UnitPrice::ZERO)])
                } else {
                    BTreeMap::new()
                },
            })
            .map_or(
                DriverMetering::Unmetered(Unmetered::InProcess),
                DriverMetering::Metered,
            )
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            let nth = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            match self.case.answer {
                Answer::Units(count) => {
                    cx.units.report(GuardrailUnitName::new(UNIT), count);
                    Ok(Verdict::Allow)
                }
                Answer::Silent => Ok(Verdict::Allow),
                Answer::Block(count) => {
                    cx.units.report(GuardrailUnitName::new(UNIT), count);
                    Ok(refusal())
                }
                Answer::BlockOnSecond(count) => {
                    cx.units.report(GuardrailUnitName::new(UNIT), count);
                    Ok(if nth < 2 { Verdict::Allow } else { refusal() })
                }
                Answer::Fail => Err(DriverFailure::Error),
                Answer::Route => Ok(Verdict::Route(ModelGroupId::new(Ulid::new()))),
            }
        })
    }

    fn validate<'a>(
        &'a self,
        _cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async { Ok(()) })
    }
}

struct Ran {
    rig: Rig,
    request: RequestId,
    outcome: Result<CallResponse<ChatEndpoint>, AppError>,
    calls: Arc<AtomicU64>,
    guardrail: GuardrailId,
}

fn budgeted() -> Setup {
    Setup {
        key_policy: Some(policy(Some(monthly("100.00")), None)),
        ..Setup::default()
    }
}

async fn prepare(name: &str, case: Case) -> (Rig, Arc<AtomicU64>, GuardrailId) {
    prepare_group(name, case, (GroupPolicy::default(), 1, PRICED_MODEL)).await
}

async fn prepare_group(
    name: &str,
    case: Case,
    (group_policy, deployments, model): (GroupPolicy, usize, &str),
) -> (Rig, Arc<AtomicU64>, GuardrailId) {
    let mut rig = Rig::open(name, budgeted()).await;
    let group = rig.group("main", ModelGroupKind::Exact, group_policy).await;
    for _ in 0..deployments {
        rig.deployment(group, STUB, closed_base(), model).await;
    }
    let calls = Arc::new(AtomicU64::new(0));
    let registry = StaticGuardrailRegistry::new()
        .register(
            &["paid_probe"],
            Arc::new(PaidDriver {
                case,
                calls: Arc::clone(&calls),
            }),
        )
        .unwrap();
    let guardrail = GuardrailFixture::instance(
        rig.pg(),
        &InstanceSpec {
            name: "paid_probe".to_owned(),
            driver: "paid_probe".to_owned(),
            owner_org: Some(rig.stack.fx.org),
            group_name: None,
            default_on: false,
            enforced: false,
            priority: 0,
            weight: 1,
            status: "active".to_owned(),
            modes: case
                .mounted
                .iter()
                .map(|mode| mode.name().to_owned())
                .collect(),
        },
    )
    .await
    .unwrap();
    GuardrailFixture::mount(rig.pg(), "org", rig.stack.fx.org.ulid(), guardrail)
        .await
        .unwrap();
    if let Some(policy) = case.stream_policy {
        GuardrailFixture::set_stream_policy(rig.pg(), guardrail, policy)
            .await
            .unwrap();
    }
    if let Some(params) = case.params {
        let params: Value = serde_json::from_str(params).unwrap();
        GuardrailFixture::set_params(rig.pg(), guardrail, &params)
            .await
            .unwrap();
    }
    publish_all(&mut rig).await;
    wire(&rig, registry, Arc::new(NoModelCalls));
    rig.attached.delegate(Arc::new(GuardrailAttached::new(
        case.output_chars_per_token,
    )));
    (rig, calls, guardrail)
}

async fn run(name: &str, case: Case) -> Ran {
    run_input(name, case, input()).await
}

async fn run_input(name: &str, case: Case, body: Value) -> Ran {
    let (rig, calls, guardrail) = prepare(name, case).await;
    let (request, outcome) = call(&rig, body).await;
    Ran {
        rig,
        request,
        outcome,
        calls,
        guardrail,
    }
}

fn input() -> Value {
    json!({
        "model": "main",
        "messages": [{ "role": "user", "content": "x".repeat(INPUT_CHARS) }],
    })
}

fn guardrail_cost(rig: &Rig, units: u64) -> Money {
    let snapshot = rig.stack.running.handle.load();
    let entry = snapshot
        .catalog
        .as_deref()
        .unwrap()
        .entry(PRICED_ROW)
        .unwrap();
    apply(
        &entry.lowered.prices,
        &entry.lowered.adjustments,
        &Usage {
            service: BTreeMap::from([(
                ServiceUnit::GuardrailUnits {
                    unit: GuardrailUnitName::new(UNIT),
                },
                Quantity::from_u64(units),
            )]),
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

fn amount(settled: Option<Decimal>) -> Decimal {
    settled.expect("the operation settled with an amount")
}

#[tokio::test]
async fn priced_guardrail_is_admitted_and_settled_with_the_primary() {
    bounded(async {
        let ran = run("gr_bill_ok", Case::new(Answer::Units(2))).await;
        ran.outcome.as_ref().unwrap();
        let rows = ops(&ran.rig, ran.request).await;
        assert_eq!(rows.len(), 2, "the main call and the guardrail check");
        let (primary, check) = (&rows[0], &rows[1]);
        assert_eq!((primary.0, primary.1.as_str()), (0, "primary"));
        assert_eq!(
            (check.0, check.1.as_str(), check.2.as_deref()),
            (1, "attached", Some("guardrail_pre"))
        );
        assert_eq!(
            check.13,
            Some(primary.14),
            "the check is a child of the call"
        );
        assert_eq!(check.7, "system", "a check is not a user request");
        assert_eq!(
            (check.8.as_str(), check.9),
            ("guardrail", to_uuid(ran.guardrail.ulid()))
        );
        assert!(rows.iter().all(|row| row.4 == "settled"));
        assert_eq!(check.5.as_deref(), Some("authoritative"));
        assert_eq!(amount(check.10), guardrail_cost(&ran.rig, 2).amount());
        assert_eq!(
            key_account(&ran.rig).await,
            (
                expected_cost(&ran.rig).amount() + guardrail_cost(&ran.rig, 2).amount(),
                Decimal::ZERO
            ),
            "the budget account holds the call and the check, with nothing left reserved"
        );
        ran.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn unpriced_driver_adds_no_operation() {
    bounded(async {
        let ran = run(
            "gr_bill_free",
            Case {
                priced: false,
                ..Case::new(Answer::Silent)
            },
        )
        .await;
        ran.outcome.as_ref().unwrap();
        assert_eq!(ran.calls.load(Ordering::SeqCst), 1);
        assert_eq!(ops(&ran.rig, ran.request).await.len(), 1);
        ran.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn pre_block_cancels_primary_and_settles_attached() {
    bounded(async {
        let ran = run("gr_bill_block", Case::new(Answer::Block(1))).await;
        assert!(
            matches!(ran.outcome, Err(AppError::GuardrailBlocked(_))),
            "{:?}",
            ran.outcome.as_ref().err()
        );
        let rows = ops(&ran.rig, ran.request).await;
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].4, "cancelled", "the main call never ran");
        assert_eq!(rows[1].4, "settled", "the check ran and is paid for");
        assert_eq!(amount(rows[1].10), guardrail_cost(&ran.rig, 1).amount());
        assert_eq!(
            key_account(&ran.rig).await,
            (guardrail_cost(&ran.rig, 1).amount(), Decimal::ZERO),
            "only the check is spent, nothing stays reserved"
        );
        ran.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn unknown_units_settle_at_the_bound() {
    bounded(async {
        let ran = run("gr_bill_bound", Case::new(Answer::Silent)).await;
        ran.outcome.as_ref().unwrap();
        let rows = ops(&ran.rig, ran.request).await;
        let check = &rows[1];
        assert_eq!(check.5.as_deref(), Some("contract_estimated"));
        assert_eq!(
            amount(check.10),
            guardrail_cost(&ran.rig, BOUND_UNITS).amount(),
            "{INPUT_CHARS} characters at {CHARS_PER_UNIT} per unit"
        );
        ran.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn metered_only_is_recorded_but_not_charged_to_the_budget() {
    bounded(async {
        let ran = run(
            "gr_bill_metered",
            Case {
                in_spend: false,
                ..Case::new(Answer::Units(2))
            },
        )
        .await;
        ran.outcome.as_ref().unwrap();
        let rows = ops(&ran.rig, ran.request).await;
        assert_eq!(rows[1].6, "metered_only");
        assert_eq!(amount(rows[1].10), guardrail_cost(&ran.rig, 2).amount());
        assert_eq!(
            key_account(&ran.rig).await,
            (expected_cost(&ran.rig).amount(), Decimal::ZERO),
            "the budget account holds the main call alone"
        );
        ran.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_failed_check_costs_nothing_only_when_the_driver_declares_it_free() {
    bounded(async {
        let free = run(
            "gr_bill_fail_free",
            Case {
                free_on_failure: true,
                ..Case::new(Answer::Fail)
            },
        )
        .await;
        assert!(matches!(
            free.outcome,
            Err(AppError::GuardrailUnavailable { .. })
        ));
        let rows = ops(&free.rig, free.request).await;
        assert_eq!(rows[1].4, "settled");
        assert_eq!(rows[1].10.unwrap_or_default(), Decimal::ZERO);
        free.rig.close().await;

        let billed = run("gr_bill_fail_billed", Case::new(Answer::Fail)).await;
        assert!(matches!(
            billed.outcome,
            Err(AppError::GuardrailUnavailable { .. })
        ));
        let rows = ops(&billed.rig, billed.request).await;
        assert_eq!(
            amount(rows[1].10),
            guardrail_cost(&billed.rig, BOUND_UNITS).amount(),
            "a failure the driver does not declare free is paid at the bound"
        );
        billed.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_guardrail_without_a_catalog_price_refuses_the_request() {
    bounded(async {
        let ran = run(
            "gr_bill_unpriced",
            Case {
                row: "bedrock/not-in-the-catalog",
                ..Case::new(Answer::Units(1))
            },
        )
        .await;
        assert!(
            matches!(
                ran.outcome,
                Err(AppError::Admission(AdmissionFailure::Unboundable(_)))
            ),
            "{:?}",
            ran.outcome.as_ref().err()
        );
        assert_eq!(ran.calls.load(Ordering::SeqCst), 0);
        assert!(ops(&ran.rig, ran.request).await.is_empty());
        ran.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_paid_prompt_shield_without_a_catalog_price_refuses_the_request() {
    bounded(async {
        let ran = run(
            "gr_bill_shield",
            Case {
                provider: "azure",
                row: "prompt_shield",
                in_spend: true,
                ..Case::new(Answer::Units(1))
            },
        )
        .await;
        assert!(
            matches!(
                ran.outcome,
                Err(AppError::Admission(AdmissionFailure::Unboundable(_)))
            ),
            "{:?}",
            ran.outcome.as_ref().err()
        );
        assert_eq!(ran.calls.load(Ordering::SeqCst), 0);
        ran.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_free_check_stating_zero_without_a_catalog_price_is_admitted_and_settles_zero() {
    bounded(async {
        let ran = run(
            "gr_bill_stated_free",
            Case {
                provider: "azure",
                row: "prompt_shield",
                in_spend: true,
                stated_free: true,
                ..Case::new(Answer::Units(2))
            },
        )
        .await;
        ran.outcome.as_ref().unwrap();
        assert_eq!(ran.calls.load(Ordering::SeqCst), 1);
        let rows = ops(&ran.rig, ran.request).await;
        assert_eq!(rows.len(), 2, "the free check is an operation of its own");
        let check = &rows[1];
        assert_eq!(check.4, "settled");
        assert_eq!(check.5.as_deref(), Some("authoritative"));
        assert_eq!(check.11, Decimal::ZERO, "reserved at the stated 0.0");
        assert_eq!(amount(check.10), Decimal::ZERO, "billed at the stated 0.0");
        ran.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_instance_price_override_replaces_the_price_a_driver_states() {
    bounded(async {
        let mut case = Case {
            provider: "azure",
            row: "prompt_shield",
            stated_free: true,
            ..Case::new(Answer::Units(2))
        };
        case.params = Some(r#"{"price_override": {"contentPolicyUnits": 0.5}}"#);
        let ran = run("gr_bill_stated_override", case).await;
        ran.outcome.as_ref().unwrap();
        let rows = ops(&ran.rig, ran.request).await;
        assert_eq!(
            amount(rows[1].10),
            Decimal::ONE,
            "two units at the instance's 0.5, not the driver's 0.0"
        );
        ran.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_route_verdict_of_a_paid_check_refuses_the_request() {
    bounded(async {
        let ran = run("gr_bill_route", Case::new(Answer::Route)).await;
        assert!(
            matches!(ran.outcome, Err(AppError::GuardrailUnavailable { .. })),
            "{:?}",
            ran.outcome.as_ref().err()
        );
        let rows = ops(&ran.rig, ran.request).await;
        assert_eq!(rows[0].4, "cancelled", "the main call never ran");
        assert_eq!(rows[1].4, "settled", "the check ran and is paid for");
        ran.rig.close().await;
    })
    .await;
}

const DURING: &[Mode] = &[Mode::DuringCall];
const POST: &[Mode] = &[Mode::PostCall];

fn at(modes: &'static [Mode], answer: Answer) -> Case {
    Case {
        mounted: modes,
        supported: modes,
        ..Case::new(answer)
    }
}

#[tokio::test]
async fn a_during_check_settles_at_the_units_the_vendor_reported() {
    bounded(async {
        let ran = run("gr_bill_during", at(DURING, Answer::Units(2))).await;
        ran.outcome.as_ref().unwrap();
        assert_eq!(
            ran.calls.load(Ordering::SeqCst),
            1,
            "a guardrail mounted for during_call runs although the gateway has no static plugin"
        );
        let rows = ops(&ran.rig, ran.request).await;
        assert_eq!(rows.len(), 2, "the main call and the check");
        let check = &rows[1];
        assert_eq!(check.2.as_deref(), Some("guardrail_during"));
        assert_eq!(
            check.11,
            guardrail_cost(&ran.rig, BOUND_UNITS).amount(),
            "a during check is bounded by the input, as a pre check is"
        );
        assert_eq!(check.4, "settled");
        assert_eq!(check.5.as_deref(), Some("authoritative"));
        assert_eq!(amount(check.10), guardrail_cost(&ran.rig, 2).amount());
        assert_eq!(
            key_account(&ran.rig).await,
            (
                expected_cost(&ran.rig).amount() + guardrail_cost(&ran.rig, 2).amount(),
                Decimal::ZERO
            ),
            "the budget account holds the call and the check, with nothing left reserved"
        );
        ran.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_post_check_settles_at_the_reported_units_or_at_its_bound() {
    bounded(async {
        let counted = run("gr_bill_post_units", at(POST, Answer::Units(3))).await;
        counted.outcome.as_ref().unwrap();
        let rows = ops(&counted.rig, counted.request).await;
        let check = &rows[1];
        assert_eq!(check.2.as_deref(), Some("guardrail_post"));
        assert_eq!(check.5.as_deref(), Some("authoritative"));
        assert_eq!(amount(check.10), guardrail_cost(&counted.rig, 3).amount());
        counted.rig.close().await;

        let capped = json!({
            "model": "main",
            "max_tokens": 10,
            "messages": [{ "role": "user", "content": "x".repeat(INPUT_CHARS) }],
        });
        let silent = run_input("gr_bill_post_bound", at(POST, Answer::Silent), capped).await;
        silent.outcome.as_ref().unwrap();
        let rows = ops(&silent.rig, silent.request).await;
        let check = &rows[1];
        assert_eq!(check.5.as_deref(), Some("contract_estimated"));
        assert_eq!(
            check.11,
            guardrail_cost(&silent.rig, 1).amount(),
            "10 output tokens at 64 characters each is one unit, not the {INPUT_CHARS} characters of the input"
        );
        assert_eq!(amount(check.10), check.11, "settled at the bound it reserved");
        silent.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_post_check_bound_follows_the_configured_characters_per_token() {
    bounded(async {
        let capped = json!({
            "model": "main",
            "max_tokens": 10,
            "messages": [{ "role": "user", "content": "hi" }],
        });
        let case = Case {
            output_chars_per_token: 3 * CHARS_PER_UNIT,
            ..at(POST, Answer::Silent)
        };
        let ran = run_input("gr_bill_post_chars_per_token", case, capped).await;
        ran.outcome.as_ref().unwrap();
        let rows = ops(&ran.rig, ran.request).await;
        assert_eq!(
            rows[1].11,
            guardrail_cost(&ran.rig, 30).amount(),
            "10 output tokens at three units of characters each"
        );
        ran.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_post_check_that_blocks_the_answer_is_still_paid_for() {
    bounded(async {
        let ran = run("gr_bill_post_block", at(POST, Answer::Block(2))).await;
        assert!(
            matches!(ran.outcome, Err(AppError::GuardrailBlocked(_))),
            "{:?}",
            ran.outcome.as_ref().err()
        );
        let rows = ops(&ran.rig, ran.request).await;
        assert_eq!(
            rows[0].4, "settled",
            "the call ran before the answer was checked"
        );
        assert_eq!(rows[1].4, "settled");
        assert_eq!(amount(rows[1].10), guardrail_cost(&ran.rig, 2).amount());
        ran.rig.close().await;
    })
    .await;
}

async fn hit(name: &str, case: Case) -> (Ran, RequestId) {
    let (rig, calls, guardrail) = prepare(name, case).await;
    let (first, outcome) = call(&rig, input()).await;
    outcome.as_ref().unwrap();
    rig.cache_reuse.store(true, Ordering::SeqCst);
    let (request, outcome) = call(&rig, input()).await;
    (
        Ran {
            rig,
            request,
            outcome,
            calls,
            guardrail,
        },
        first,
    )
}

#[tokio::test]
async fn a_response_cache_hit_runs_the_post_check_and_bills_its_units() {
    bounded(async {
        let (ran, _) = hit("gr_bill_hit", at(POST, Answer::Units(2))).await;
        ran.outcome.as_ref().unwrap();
        assert_eq!(
            ran.calls.load(Ordering::SeqCst),
            2,
            "the check ran on the miss and again on the hit"
        );
        assert_eq!(ran.rig.stub.calls.load(Ordering::SeqCst), 1);
        let rows = ops(&ran.rig, ran.request).await;
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].4, "settled");
        assert_eq!(
            rows[0].5.as_deref(),
            Some("proven_zero"),
            "the hit costs nothing"
        );
        let check = &rows[1];
        assert_eq!(check.2.as_deref(), Some("guardrail_post"));
        assert_eq!(check.4, "settled");
        assert_eq!(check.5.as_deref(), Some("authoritative"));
        assert_eq!(amount(check.10), guardrail_cost(&ran.rig, 2).amount());
        ran.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_response_cache_hit_whose_check_never_reached_the_vendor_settles_not_invoked() {
    bounded(async {
        let (ran, _) = hit(
            "gr_bill_hit_skipped",
            Case {
                mounted: POST,
                supported: &[Mode::PreCall],
                ..Case::new(Answer::Units(2))
            },
        )
        .await;
        ran.outcome.as_ref().unwrap();
        assert_eq!(ran.calls.load(Ordering::SeqCst), 0, "the driver never ran");
        let rows = ops(&ran.rig, ran.request).await;
        let check = &rows[1];
        assert_eq!(check.4, "settled");
        assert_eq!(check.5.as_deref(), Some("proven_zero"));
        assert_eq!(check.10.unwrap_or_default(), Decimal::ZERO);
        assert_eq!(
            check
                .12
                .as_ref()
                .and_then(|evidence| evidence["reason"].as_str()),
            Some("not_invoked")
        );
        ran.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_response_cost_header_is_the_sum_of_the_billable_spend_events() {
    bounded(async {
        let cases = [
            ("pre", Case::new(Answer::Units(2))),
            ("during", at(DURING, Answer::Units(3))),
            ("post", at(POST, Answer::Units(1))),
            (
                "metered",
                Case {
                    in_spend: false,
                    ..Case::new(Answer::Units(2))
                },
            ),
        ];
        for (label, case) in cases {
            let ran = run(&format!("gr_bill_header_{label}"), case).await;
            let header = ran
                .outcome
                .as_ref()
                .unwrap()
                .headers
                .response_cost
                .expect("a complete call reports its cost")
                .amount();
            let rows = events(&ran.rig, ran.request).await;
            assert_eq!(rows.len(), 2, "{label}: the call and the check");
            let billable: Decimal = rows
                .iter()
                .filter(|row| row.4 == "billable")
                .map(|row| row.6)
                .sum();
            assert_eq!(header, billable, "{label}");
            if label == "metered" {
                assert!(
                    rows.iter()
                        .any(|row| row.4 == "metered_only" && row.6 > Decimal::ZERO),
                    "the check is recorded with its cost"
                );
            } else {
                assert!(
                    header > expected_cost(&ran.rig).amount(),
                    "{label}: the header counts the check, not the call alone"
                );
            }
            ran.rig.close().await;
        }
    })
    .await;
}

fn streaming(policy: &'static str, answer: Answer) -> Case {
    Case {
        stream_policy: Some(policy),
        ..at(POST, answer)
    }
}

fn streamed_input() -> Value {
    json!({
        "model": "main",
        "stream": true,
        "messages": [{ "role": "user", "content": "hi" }],
    })
}

fn role() -> Scripted {
    delta(json!({ "role": "assistant", "content": "" }))
}

fn text(text: &str) -> Scripted {
    delta(json!({ "content": text }))
}

fn script(rig: &Rig, steps: Vec<Scripted>) {
    rig.stub.scripts.lock().unwrap().push_back(steps);
}

fn stream_of(outcome: Result<CallResponse<ChatEndpoint>, AppError>) -> ClientStream {
    match outcome.unwrap().body {
        ResponseBody::Stream(body) => body,
        ResponseBody::Complete(_) => panic!("a stream was expected"),
    }
}

async fn next_frame(body: &mut ClientStream) -> Option<String> {
    tokio::time::timeout(Duration::from_secs(20), body.next())
        .await
        .expect("the stream stalled")
        .map(|frame| String::from_utf8_lossy(&frame).into_owned())
}

async fn drain(mut body: ClientStream) -> Vec<String> {
    let mut frames = Vec::new();
    while let Some(frame) = next_frame(&mut body).await {
        frames.push(frame);
    }
    frames
}

async fn settled_ops(rig: &Rig, n: i64) {
    for _ in 0..500 {
        if rig.stack.in_state("settled").await >= n {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("{n} operations were not settled in time");
}

#[tokio::test]
async fn a_client_that_leaves_mid_stream_pays_for_the_checks_that_ran() {
    bounded(async {
        let (rig, calls, _) = prepare(
            "gr_bill_leave",
            streaming("buffer_until_moderated", Answer::Units(2)),
        )
        .await;
        script(
            &rig,
            vec![role(), text("alpha"), text("beta"), Scripted::Stall],
        );
        let (request, outcome) = call(&rig, streamed_input()).await;
        let mut body = stream_of(outcome);
        assert!(next_frame(&mut body).await.is_some());
        assert!(next_frame(&mut body).await.unwrap().contains("alpha"));
        assert!(next_frame(&mut body).await.unwrap().contains("beta"));
        drop(body);
        settled_ops(&rig, 2).await;
        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "one check per piece of text"
        );
        let rows = ops(&rig, request).await;
        assert_eq!(rows.len(), 2, "the main call and the check");
        let check = &rows[1];
        assert_eq!(check.2.as_deref(), Some("guardrail_post"));
        assert_eq!(check.5.as_deref(), Some("authoritative"));
        assert_eq!(
            amount(check.10),
            guardrail_cost(&rig, 4).amount(),
            "two checks of two units, not the bound"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_stream_a_guardrail_blocks_pays_for_the_check_that_blocked() {
    bounded(async {
        let (rig, calls, _) = prepare(
            "gr_bill_stream_block",
            streaming("buffer_until_moderated", Answer::BlockOnSecond(3)),
        )
        .await;
        script(
            &rig,
            vec![
                role(),
                text("alpha"),
                text("beta"),
                text("gamma"),
                Scripted::Stall,
            ],
        );
        let (request, outcome) = call(&rig, streamed_input()).await;
        let frames = drain(stream_of(outcome)).await;
        let last = frames.last().expect("the stream ends with the error");
        assert!(last.contains("guardrail_blocked"), "{frames:?}");
        assert!(
            frames.iter().all(|frame| !frame.contains("beta")),
            "the blocked text never reaches the client"
        );
        settled_ops(&rig, 2).await;
        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "nothing is checked after the block"
        );
        let rows = ops(&rig, request).await;
        let check = &rows[1];
        assert_eq!(check.5.as_deref(), Some("authoritative"));
        assert_eq!(
            amount(check.10),
            guardrail_cost(&rig, 6).amount(),
            "the first check and the one that blocked, three units each"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_guardrail_that_blocks_before_any_frame_fails_the_call_with_its_own_error() {
    bounded(async {
        let (rig, calls, _) = prepare(
            "gr_bill_stream_open_block",
            streaming("incremental_diff", Answer::Block(3)),
        )
        .await;
        script(
            &rig,
            vec![role(), text("alpha"), text("beta"), Scripted::Stall],
        );
        let (request, outcome) = call(&rig, streamed_input()).await;
        assert!(
            matches!(outcome, Err(AppError::GuardrailBlocked(_))),
            "the client gets the refusal as the response, not as a frame of a 200 stream"
        );
        settled_ops(&rig, 2).await;
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "nothing is checked after the block"
        );
        let rows = ops(&rig, request).await;
        assert_eq!(
            amount(rows[1].10),
            guardrail_cost(&rig, 3).amount(),
            "the check that blocked is paid"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_finished_stream_settles_each_check_once() {
    bounded(async {
        let (rig, calls, _) = prepare(
            "gr_bill_stream_done",
            streaming("buffer_until_moderated", Answer::Units(2)),
        )
        .await;
        let mut steps = vec![role(), text("alpha"), text("beta")];
        steps.extend(default_script(&rig.stub.usage).split_off(2));
        script(&rig, steps);
        let (request, outcome) = call(&rig, streamed_input()).await;
        let frames = drain(stream_of(outcome)).await;
        assert!(frames.iter().any(|frame| frame.contains("beta")));
        settled_ops(&rig, 2).await;
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        let rows = ops(&rig, request).await;
        assert_eq!(rows.len(), 2);
        assert_eq!(amount(rows[1].10), guardrail_cost(&rig, 4).amount());
        assert_eq!(
            key_account(&rig).await,
            (
                expected_cost(&rig).amount() + guardrail_cost(&rig, 4).amount(),
                Decimal::ZERO
            ),
            "the budget account holds the call and the two checks once"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_stream_whose_checks_never_reached_the_vendor_settles_at_zero() {
    bounded(async {
        let skipped = Case {
            supported: &[Mode::PreCall],
            ..streaming("buffer_until_moderated", Answer::Units(2))
        };
        let scoped = Case {
            params: Some(r#"{"stream_scope":"non_streaming"}"#),
            ..streaming("buffer_until_moderated", Answer::Units(2))
        };
        for (label, case) in [("unsupported", skipped), ("scoped_out", scoped)] {
            let (rig, calls, _) = prepare(&format!("gr_bill_stream_zero_{label}"), case).await;
            let (request, outcome) = call(&rig, streamed_input()).await;
            drain(stream_of(outcome)).await;
            settled_ops(&rig, 2).await;
            assert_eq!(
                calls.load(Ordering::SeqCst),
                0,
                "{label}: the driver never ran"
            );
            let rows = ops(&rig, request).await;
            let check = &rows[1];
            assert_eq!(check.5.as_deref(), Some("proven_zero"), "{label}");
            assert_eq!(check.10.unwrap_or_default(), Decimal::ZERO, "{label}");
            rig.close().await;
        }
    })
    .await;
}

#[tokio::test]
async fn a_holdback_tail_is_sent_when_the_upstream_ends() {
    bounded(async {
        let case = Case {
            params: Some(r#"{"stream_holdback_chars":3}"#),
            ..streaming("holdback", Answer::Units(1))
        };
        let (rig, _, _) = prepare("gr_bill_stream_tail", case).await;
        script(&rig, vec![role(), text("alpha")]);
        let (_, outcome) = call(&rig, streamed_input()).await;
        let frames = drain(stream_of(outcome)).await.concat();
        assert!(frames.contains("\"al\""), "{frames}");
        assert!(
            frames.contains("\"pha\""),
            "the held tail is released at the end: {frames}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_stream_policy_the_gateway_cannot_run_refuses_only_streams() {
    bounded(async {
        for (label, policy) in [("unknown", "no_such_policy"), ("reversible", "reversible")] {
            let case = Case {
                params: Some(r#"{"stream_holdback_chars":8}"#),
                ..streaming(policy, Answer::Units(1))
            };
            let (rig, calls, _) = prepare(&format!("gr_bill_stream_policy_{label}"), case).await;
            let (_, refused) = call(&rig, streamed_input()).await;
            let Err(AppError::GuardrailBind(bind)) = &refused else {
                panic!("{label}: {:?}", refused.as_ref().err());
            };
            assert_eq!(
                bind.status(),
                503,
                "{label}: the instance cannot serve a stream"
            );
            let (_, served) = call(&rig, input()).await;
            served.as_ref().unwrap();
            assert_eq!(
                calls.load(Ordering::SeqCst),
                1,
                "{label}: the plain call is checked"
            );
            rig.close().await;
        }
    })
    .await;
}

#[tokio::test]
async fn a_post_call_guardrail_keeps_a_cut_stream_from_continuing() {
    bounded(async {
        let mut routing = RoutingPolicy::default();
        routing.retry.base_ms = 1;
        routing.retry.max_ms = 1;
        routing.mid_stream_continuation = true;
        let group = GroupPolicy {
            routing,
            ..GroupPolicy::default()
        };
        let (rig, calls, _) = prepare_group(
            "gr_bill_stream_cut",
            streaming("buffer_until_moderated", Answer::Units(2)),
            (group, 2, "anthropic.claude-3-5-haiku-20241022-v1:0"),
        )
        .await;
        script(
            &rig,
            vec![
                role(),
                text("Hello wor"),
                Scripted::Fail(litellm_ports::provider::UpstreamError {
                    class: litellm_domain::router::UpstreamErrorClass::Overloaded,
                    status: Some(529),
                    provider_code: None,
                    retry_after: None,
                    sent: true,
                }),
            ],
        );
        let (request, outcome) = call(&rig, streamed_input()).await;
        let frames = drain(stream_of(outcome)).await;
        assert!(frames.iter().any(|frame| frame.contains("Hello wor")));
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            1,
            "a blocking post_call guardrail disqualifies the continuation"
        );
        settled_ops(&rig, 2).await;
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let rows = ops(&rig, request).await;
        assert_eq!(rows.len(), 2, "no attempt was added");
        assert_eq!(amount(rows[1].10), guardrail_cost(&rig, 2).amount());
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_guardrail_scoped_to_plain_calls_does_not_check_a_stream() {
    bounded(async {
        let case = Case {
            params: Some(r#"{"stream_scope":"non_streaming"}"#),
            ..streaming("buffer_until_moderated", Answer::Units(1))
        };
        let (rig, calls, _) = prepare("gr_bill_stream_scope", case).await;
        script(&rig, vec![role(), text("alpha"), text("beta")]);
        let (_, outcome) = call(&rig, streamed_input()).await;
        let frames = drain(stream_of(outcome)).await;
        assert!(
            frames.iter().any(|frame| frame.contains("beta")),
            "{frames:?}"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0, "the stream is not checked");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_provider_margin_prices_the_guardrail_bound_and_its_settlement() {
    bounded(async {
        let (rig, _calls, _guardrail) =
            prepare("gr_bill_margin", Case::new(Answer::Units(2))).await;
        rig.publish_price_content(price_content(
            Some(("bedrock", "1", (offset_from_now(3600), None))),
            None,
        ))
        .await;
        let (request, outcome) = call(&rig, input()).await;
        outcome.as_ref().unwrap();
        let rows = ops(&rig, request).await;
        let check = &rows[1];
        let settled = amount(check.10);
        assert_eq!(
            settled,
            guardrail_cost(&rig, 2).amount() * Decimal::TWO,
            "the check settles at the catalog price with the provider's margin"
        );
        assert_eq!(
            check.11,
            guardrail_cost(&rig, BOUND_UNITS).amount() * Decimal::TWO,
            "the bound carries the same margin"
        );
        assert!(
            settled <= check.11,
            "the settlement never exceeds the bound"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_instance_price_override_replaces_the_catalog_price_at_settlement() {
    bounded(async {
        let mut case = Case::new(Answer::Units(2));
        case.params = Some(r#"{"price_override": {"contentPolicyUnits": 0.5}}"#);
        let ran = run("gr_bill_override", case).await;
        ran.outcome.as_ref().unwrap();
        let rows = ops(&ran.rig, ran.request).await;
        let check = &rows[1];
        assert_eq!(check.5.as_deref(), Some("authoritative"));
        assert_eq!(
            amount(check.10),
            Decimal::ONE,
            "two units at the instance's 0.5, not the catalog's rate"
        );
        assert_ne!(amount(check.10), guardrail_cost(&ran.rig, 2).amount());
        ran.rig.close().await;
    })
    .await;
}
