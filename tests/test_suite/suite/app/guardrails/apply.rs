//! The apply use case over the real snapshot, admission stack and ledger (plan Task 44; design
//! §8.20.7): the key scope, visibility, the request rate, billing of a priced guardrail, the
//! verdict envelopes, the input type upgrade and the MCP modes. The vendor is a typed driver whose
//! answers the test supplies.

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_app::auth::{AuthError, Principal};
use litellm_app::error::AppError;
use litellm_app::guardrails::apply::{
    ApplyMessage, ApplyOutcome, ApplyParts, ApplyRequest, ApplyVerdict, GuardrailApplier,
    GuardrailApply, InputType,
};
use litellm_app::guardrails::binder::NoModelCalls;
use litellm_app::guardrails::resolver::{
    DriverFacts, DriverRule, GuardrailResolver, NoPolicySource,
};
use litellm_app::guardrails::runner::GuardrailRunner;
use litellm_app::{OsRandom, SystemClock, UlidGen};
use litellm_domain::authz::KeyScope;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{Direction, McpPayload};
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, DetectionLabel, GuardrailEdits, TextEdit,
    Verdict,
};
use litellm_domain::ids::GuardrailId;
use litellm_domain::usage::GuardrailUnitName;
use litellm_infra_guardrails_core::StaticGuardrailRegistry;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::alerting::{AlertWriteError, OpsAlert, OpsAlertWriter};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, Metering, ModeSet,
    ResolvedGuardrail, UnitBasis, UnitRule, Unmetered,
};
use litellm_ports::integration::ConfigError;
use litellm_ports::telemetry::NoopServiceMetrics;
use litellm_test_suite::fake_guardrail_vendor::LoopbackEgressProvider;
use litellm_test_suite::tenant::{GuardrailFixture, InstanceSpec};

use super::binder::publish_all;
use crate::app::admission::e2e::{Setup, policy, rates};
use crate::app::inference::rig::Rig;
use crate::infra_postgres::billing::monthly;
use crate::support::bounded;

const UNIT: &str = "contentPolicyUnits";
const PRICED_ROW: &str = "bedrock/guardrails";
const NAME: &str = "apply_probe";

struct Seen {
    mode: Mode,
    direction: Direction,
    mcp: Option<bool>,
}

struct Probe {
    priced: bool,
    seen: Arc<Mutex<Vec<Seen>>>,
}

impl GuardrailDriver for Probe {
    fn name(&self) -> &'static str {
        NAME
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[
            Mode::PreCall,
            Mode::PostCall,
            Mode::PreMcpCall,
            Mode::PostMcpCall,
            Mode::LoggingOnly,
        ])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            modify: true,
            flag: true,
            ..Capabilities::default()
        }
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        self.priced
            .then(|| Metering {
                provider: "bedrock".to_owned(),
                model: PRICED_ROW.to_owned(),
                units: vec![UnitRule {
                    unit: GuardrailUnitName::new(UNIT),
                    basis: UnitBasis::Chars {
                        per_unit: NonZeroU64::new(1000).unwrap(),
                    },
                }],
                in_spend: true,
                free_on_failure: false,
                unit_prices: Default::default(),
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
            self.seen
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(Seen {
                    mode: cx.mode,
                    direction: cx.input.direction,
                    mcp: cx
                        .input
                        .mcp
                        .as_ref()
                        .map(|mcp| matches!(mcp.payload, McpPayload::Arguments(_))),
                });
            if self.priced {
                cx.units.report(GuardrailUnitName::new(UNIT), 2);
            }
            let text = cx
                .input
                .texts
                .first()
                .map(|t| (t.path.clone(), t.text.clone()));
            Ok(match text {
                Some((_, text)) if text.contains("block") => Verdict::Block(Blocked {
                    guardrail: NAME.to_owned(),
                    reason: "refused".to_owned(),
                    categories: Vec::new(),
                    detection: None,
                    presentation: BlockPresentation::Error {
                        status: BlockStatus::BadRequest,
                    },
                }),
                Some((path, text)) if text.contains("modify") => Verdict::Modify(GuardrailEdits {
                    texts: vec![TextEdit {
                        path,
                        span: None,
                        replacement: "[masked]".to_owned(),
                    }],
                    ..GuardrailEdits::default()
                }),
                Some((_, text)) if text.contains("flag") => Verdict::Flag(Detection {
                    categories: vec![DetectionLabel::new("pii").unwrap()],
                    score: None,
                    entities: Vec::new(),
                }),
                Some(_) | None => Verdict::Allow,
            })
        })
    }

    fn validate<'a>(
        &'a self,
        _cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async { Ok(()) })
    }
}

struct AnyDriver;

impl DriverFacts for AnyDriver {
    fn rule(&self, _driver: &str) -> Option<DriverRule> {
        Some(DriverRule {
            data_categories: &[],
            request_overridable: &[],
            license_feature: None,
        })
    }
}

struct NoAlerts;

impl OpsAlertWriter for NoAlerts {
    fn emit<'a>(&'a self, _a: &'a OpsAlert) -> BoxFuture<'a, Result<(), AlertWriteError>> {
        Box::pin(async { Ok(()) })
    }
}

struct Fixture {
    rig: Rig,
    applier: GuardrailApplier,
    seen: Arc<Mutex<Vec<Seen>>>,
    id: GuardrailId,
    principal: Principal,
}

fn setup(rpm: Option<u64>) -> Setup {
    Setup {
        key_policy: Some(policy(
            Some(monthly("100.00")),
            rpm.map(|rpm| rates(Some(rpm), None, None)),
        )),
        ..Setup::default()
    }
}

async fn fixture(case: &str, setup: Setup, modes: &[&str], priced: bool) -> Fixture {
    let mut rig = Rig::open(case, setup).await;
    let seen = Arc::new(Mutex::new(Vec::new()));
    let registry = StaticGuardrailRegistry::new()
        .register(
            &[NAME],
            Arc::new(Probe {
                priced,
                seen: Arc::clone(&seen),
            }),
        )
        .unwrap();
    let id = GuardrailFixture::instance(
        rig.pg(),
        &InstanceSpec {
            name: NAME.to_owned(),
            driver: NAME.to_owned(),
            owner_org: Some(rig.stack.fx.org),
            group_name: None,
            default_on: false,
            enforced: false,
            priority: 0,
            weight: 1,
            status: "active".to_owned(),
            modes: modes.iter().map(|m| (*m).to_owned()).collect(),
        },
    )
    .await
    .unwrap();
    publish_all(&mut rig).await;
    let runner = Arc::new(GuardrailRunner::new(
        Arc::new(registry),
        Arc::new(LoopbackEgressProvider::new()),
        Arc::new(NoAlerts),
        Arc::new(NoopServiceMetrics),
        Arc::new(SystemClock),
    ));
    let resolver = Arc::new(GuardrailResolver::new(
        rig.svc.snapshot.clone(),
        Arc::clone(&rig.stack.gate),
        Arc::new(NoPolicySource),
        Arc::new(AnyDriver),
        Arc::new(OsRandom),
        Arc::new(litellm_infra_postgres::audit::PgAuditSink::new(rig.pools())),
    ));
    let applier = GuardrailApplier::new(ApplyParts {
        resolver,
        runner,
        models: Arc::new(NoModelCalls),
        admission: Arc::clone(&rig.svc.admission),
        snapshot: rig.svc.snapshot.clone(),
        clock: Arc::new(SystemClock),
        ids: Arc::new(UlidGen),
        default_timeout: Duration::from_secs(5),
        settle_retries: 1,
    });
    let mut principal = (*rig.stack.principal().await).clone();
    principal.scopes.insert(KeyScope::GuardrailsApply);
    Fixture {
        rig,
        applier,
        seen,
        id,
        principal,
    }
}

fn request(texts: &[&str], input_type: InputType) -> ApplyRequest {
    ApplyRequest {
        guardrail_name: None,
        texts: texts.iter().map(|t| (*t).to_owned()).collect(),
        messages: Vec::new(),
        input_type,
        language: None,
        entities: None,
        metadata: BTreeMap::new(),
    }
}

async fn apply(f: &Fixture, req: ApplyRequest) -> Result<ApplyOutcome, AppError> {
    f.applier.apply(&f.principal, NAME, req).await
}

#[tokio::test]
async fn allow_modify_flag_block_envelopes() {
    bounded(async {
        let f = fixture("apply_env", setup(None), &["pre_call"], false).await;
        let allowed = apply(&f, request(&["hello", "there"], InputType::Request))
            .await
            .unwrap();
        assert_eq!(allowed.verdict, ApplyVerdict::Allow);
        assert_eq!(allowed.texts, ["hello", "there"]);
        assert_eq!(allowed.guardrail.id, f.id);
        let modified = apply(&f, request(&["please modify", "keep"], InputType::Request))
            .await
            .unwrap();
        assert_eq!(modified.verdict, ApplyVerdict::Modify);
        assert_eq!(modified.texts, ["[masked]", "keep"]);
        let flagged = apply(&f, request(&["flag this"], InputType::Request))
            .await
            .unwrap();
        assert_eq!(flagged.verdict, ApplyVerdict::Flag);
        assert_eq!(flagged.texts, ["flag this"]);
        let blocked = apply(&f, request(&["block it"], InputType::Request)).await;
        assert!(
            matches!(blocked, Err(AppError::GuardrailBlocked(_))),
            "{blocked:?}"
        );
        f.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn scope_and_visibility_are_enforced() {
    bounded(async {
        let mut f = fixture("apply_scope", setup(None), &["pre_call"], false).await;
        GuardrailFixture::instance(
            f.rig.pg(),
            &InstanceSpec {
                name: "global_probe".to_owned(),
                driver: NAME.to_owned(),
                owner_org: None,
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
        publish_all(&mut f.rig).await;
        let unscoped = {
            let mut p = f.principal.clone();
            p.scopes.remove(&KeyScope::GuardrailsApply);
            p
        };
        let denied = f
            .applier
            .apply(&unscoped, NAME, request(&["hi"], InputType::Request))
            .await;
        assert!(
            matches!(denied, Err(AppError::Auth(AuthError::Forbidden))),
            "{denied:?}"
        );
        let missing = f
            .applier
            .apply(
                &f.principal,
                "nothing_here",
                request(&["hi"], InputType::Request),
            )
            .await;
        let unconsented = f
            .applier
            .apply(
                &f.principal,
                "global_probe",
                request(&["hi"], InputType::Request),
            )
            .await;
        assert!(matches!(missing, Err(AppError::NotFound)), "{missing:?}");
        assert!(
            matches!(unconsented, Err(AppError::NotFound)),
            "an instance the organization did not consent to is not visible: {unconsented:?}"
        );
        let mut mismatch = request(&["hi"], InputType::Request);
        mismatch.guardrail_name = Some("other".to_owned());
        assert!(matches!(
            apply(&f, mismatch).await,
            Err(AppError::InvalidRequest { .. })
        ));
        let mut settings = request(&["hi"], InputType::Request);
        settings.language = Some("en".to_owned());
        assert!(matches!(
            apply(&f, settings).await,
            Err(AppError::InvalidRequest { .. })
        ));
        assert!(
            f.seen
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_empty(),
            "no refused call reached the driver"
        );
        f.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn counts_against_rpm_and_bills_priced_drivers() {
    bounded(async {
        let f = fixture("apply_bill", setup(Some(2)), &["pre_call"], true).await;
        apply(&f, request(&[&"x".repeat(2500)], InputType::Request))
            .await
            .unwrap();
        let rows = sqlx::query!(
            "SELECT role, state, settlement_basis, charge_policy, origin, settled_amount
               FROM billing_operations WHERE resource_kind = 'guardrail' AND resource_id = $1",
            to_uuid(f.id.ulid())
        )
        .fetch_all(f.rig.pg())
        .await
        .unwrap();
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(
            (
                row.role.as_str(),
                row.state.as_str(),
                row.charge_policy.as_str()
            ),
            ("primary", "settled", "billable")
        );
        assert_eq!(row.settlement_basis.as_deref(), Some("authoritative"));
        assert!(
            row.settled_amount
                .is_some_and(|amount| amount > rust_decimal::Decimal::ZERO)
        );
        apply(&f, request(&["second"], InputType::Request))
            .await
            .unwrap();
        let third = apply(&f, request(&["third"], InputType::Request)).await;
        assert!(
            matches!(
                third,
                Err(AppError::Admission(
                    litellm_app::admission::AdmissionFailure::RateLimited(_)
                ))
            ),
            "{third:?}"
        );
        f.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn unpriced_driver_bills_nothing() {
    bounded(async {
        let f = fixture("apply_free", setup(None), &["pre_call"], false).await;
        apply(&f, request(&["hello"], InputType::Request))
            .await
            .unwrap();
        let rows = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM billing_operations
                WHERE resource_kind = 'guardrail' AND resource_id = $1"#,
            to_uuid(f.id.ulid())
        )
        .fetch_one(f.rig.pg())
        .await
        .unwrap();
        assert_eq!(rows, 0);
        f.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn input_type_upgrades_for_post_call_instances() {
    bounded(async {
        let f = fixture("apply_upgrade", setup(None), &["post_call"], false).await;
        let outcome = apply(&f, request(&["hello"], InputType::Request))
            .await
            .unwrap();
        assert_eq!(outcome.guardrail.mode, Mode::PostCall);
        {
            let seen = f.seen.lock().unwrap_or_else(PoisonError::into_inner);
            assert_eq!(seen.len(), 1);
            assert_eq!(seen[0].mode, Mode::PostCall);
            assert_eq!(seen[0].direction, Direction::Response);
        }
        f.rig.close().await;
        let f = fixture("apply_nomode", setup(None), &["logging_only"], false).await;
        assert!(matches!(
            apply(&f, request(&["hello"], InputType::Request)).await,
            Err(AppError::InvalidRequest { .. })
        ));
        f.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn mcp_modes_execute_with_mcp_input_and_output() {
    bounded(async {
        let f = fixture(
            "apply_mcp",
            setup(None),
            &["pre_mcp_call", "post_mcp_call"],
            false,
        )
        .await;
        apply(&f, request(&["args"], InputType::Request))
            .await
            .unwrap();
        apply(&f, request(&["result"], InputType::Response))
            .await
            .unwrap();
        {
            let seen = f.seen.lock().unwrap_or_else(PoisonError::into_inner);
            let shape: Vec<_> = seen.iter().map(|s| (s.mode, s.mcp)).collect();
            assert_eq!(
                shape,
                [
                    (Mode::PreMcpCall, Some(true)),
                    (Mode::PostMcpCall, Some(false))
                ]
            );
        }
        f.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn messages_are_checked_and_their_text_edited_in_place() {
    bounded(async {
        let f = fixture("apply_messages", setup(None), &["pre_call"], false).await;
        let mut req = request(&[], InputType::Request);
        req.messages = vec![ApplyMessage {
            role: "user".to_owned(),
            content: "modify me".to_owned(),
        }];
        let outcome = apply(&f, req).await.unwrap();
        assert_eq!(outcome.verdict, ApplyVerdict::Modify);
        assert_eq!(outcome.texts, ["[masked]"]);
        f.rig.close().await;
    })
    .await;
}
