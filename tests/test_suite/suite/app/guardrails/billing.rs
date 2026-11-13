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

use futures_util::future::BoxFuture;
use litellm_app::SystemClock;
use litellm_app::admission::AdmissionFailure;
use litellm_app::error::AppError;
use litellm_app::guardrails::billing::GuardrailAttached;
use litellm_app::guardrails::binder::NoModelCalls;
use litellm_app::inference::{CallResponse, ChatEndpoint};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::cost::apply::{PricingContext, apply};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::verdict::{BlockPresentation, BlockStatus, Blocked, Verdict};
use litellm_domain::ids::{GuardrailId, ModelGroupId, RequestId};
use litellm_domain::money::{Money, Quantity};
use litellm_domain::usage::{GuardrailUnitName, ServiceUnit, Usage};
use litellm_infra_guardrails_core::StaticGuardrailRegistry;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::guardrail::{
    Capabilities, GuardrailCx, GuardrailDriver, Metering, ModeSet, ResolvedGuardrail, UnitBasis,
    UnitRule,
};
use litellm_ports::integration::ConfigError;
use litellm_test_suite::tenant::{GuardrailFixture, InstanceSpec};
use rust_decimal::Decimal;
use serde_json::{Value, json};
use ulid::Ulid;

use super::binder::{publish_all, wire};
use crate::app::admission::e2e::{Setup, policy};
use crate::app::inference::attached::{call, key_account, ops};
use crate::app::inference::rig::{Rig, STUB, closed_base};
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
    Route,
    Fail,
}

#[derive(Clone, Copy)]
struct Case {
    answer: Answer,
    priced: bool,
    in_spend: bool,
    free_on_failure: bool,
    row: &'static str,
}

impl Case {
    fn new(answer: Answer) -> Case {
        Case {
            answer,
            priced: true,
            in_spend: true,
            free_on_failure: false,
            row: PRICED_ROW,
        }
    }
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
        ModeSet::of(&[Mode::PreCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            ..Capabilities::default()
        }
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> Option<Metering> {
        self.case.priced.then(|| Metering {
            provider: "bedrock".to_owned(),
            model: self.case.row.to_owned(),
            units: vec![UnitRule {
                unit: GuardrailUnitName::new(UNIT),
                basis: UnitBasis::Chars {
                    per_unit: NonZeroU64::new(CHARS_PER_UNIT).unwrap(),
                },
            }],
            in_spend: self.case.in_spend,
            free_on_failure: self.case.free_on_failure,
        })
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            match self.case.answer {
                Answer::Units(count) => {
                    cx.units.report(GuardrailUnitName::new(UNIT), count);
                    Ok(Verdict::Allow)
                }
                Answer::Silent => Ok(Verdict::Allow),
                Answer::Block(count) => {
                    cx.units.report(GuardrailUnitName::new(UNIT), count);
                    Ok(Verdict::Block(Blocked {
                        guardrail: "paid_probe".to_owned(),
                        reason: "refused".to_owned(),
                        categories: Vec::new(),
                        detection: None,
                        presentation: BlockPresentation::Error {
                            status: BlockStatus::BadRequest,
                        },
                    }))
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

async fn run(name: &str, case: Case) -> Ran {
    let mut rig = Rig::open(name, budgeted()).await;
    let group = rig
        .group("main", ModelGroupKind::Exact, Default::default())
        .await;
    rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
        .await;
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
            modes: vec!["pre_call".to_owned()],
        },
    )
    .await
    .unwrap();
    GuardrailFixture::mount(rig.pg(), "org", rig.stack.fx.org.ulid(), guardrail)
        .await
        .unwrap();
    publish_all(&mut rig).await;
    wire(&rig, registry, Arc::new(NoModelCalls));
    rig.attached
        .delegate(Arc::new(GuardrailAttached::new(Arc::new(SystemClock))));
    let (request, outcome) = call(&rig, input()).await;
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
#[serial_test::serial(pg_heavy)]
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
