//! The `logging_only` consumer over the real snapshot and resolver (design §8.20.2, §8.20.5): a
//! settled request's logged content is checked after the fact, never blocks, is read only through
//! the content rules, and a guardrail that costs money is not run.

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use litellm_app::guardrails::logging::{
    Billee, LOGGING_ONLY_CONSUMER, LedgerPrincipals, LoggedBody, LoggedContent, LoggedPrincipals,
    LoggingBilling, LoggingOnlyChecks, LoggingOnlyServices, protocol_of,
};
use litellm_app::guardrails::resolver::{DriverFacts, DriverRule, NoPolicySource};
use litellm_app::guardrails::runner::GuardrailRunner;
use litellm_app::integrations::{InternalConsumer, PayloadError};
use litellm_app::{OsRandom, SystemClock};
use litellm_domain::billing::OperationRole;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::{DriverFailure, GuardrailStatus};
use litellm_domain::guardrails::input::Direction;
use litellm_domain::guardrails::verdict::{BlockPresentation, BlockStatus, Blocked, Verdict};
use litellm_domain::ids::{GuardrailId, RequestId, TeamId};
use litellm_domain::integrations::policy::ContentMode;
use litellm_domain::integrations::{EventBody, EventContent, EventKind, IntegrationEvent};
use litellm_domain::usage::GuardrailUnitName;
use litellm_domain::usage::event::{EventControls, UsageEvent};
use litellm_infra_guardrails_core::StaticGuardrailRegistry;
use litellm_ports::alerting::{AlertWriteError, OpsAlert, OpsAlertWriter};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, GuardrailVerdict,
    GuardrailVerdictWriter, Metering, ModeSet, ResolvedGuardrail, UnitBasis, UnitRule, Unmetered,
    VerdictWriteError,
};
use litellm_ports::integration::ConfigError;
use litellm_ports::provider::Protocol;
use litellm_ports::request_log::{RequestLogError, RequestRoutes};
use litellm_ports::telemetry::NoopServiceMetrics;
use litellm_test_suite::fake_guardrail_vendor::LoopbackEgressProvider;
use litellm_test_suite::tenant::{GuardrailFixture, InstanceSpec};
use serde_json::{Value, json};

use crate::infra_postgres::event_log::usage_event;
use crate::support::bounded;
use crate::support::guardrail_world::GuardrailWorld;

const DRIVER: &str = "scripted_logging_driver";
const REQUEST_TEXT: &str = "request text to check";
const RESPONSE_TEXT: &str = "response text to check";

/// A catalog row that prices the units of the scripted driver.
const PRICED_ROW: &str = "bedrock/guardrails";
const UNIT: &str = "contentPolicyUnits";

struct Scripted {
    /// The catalog row the driver's units are priced by; `None` for a driver that costs nothing.
    model: Option<&'static str>,
    calls: Arc<AtomicU64>,
    seen: Arc<Mutex<Vec<String>>>,
}

impl GuardrailDriver for Scripted {
    fn name(&self) -> &'static str {
        DRIVER
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::LoggingOnly])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            ..Capabilities::default()
        }
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        self.model
            .map(|model| Metering {
                provider: "bedrock".to_owned(),
                model: model.to_owned(),
                units: vec![UnitRule {
                    unit: GuardrailUnitName::new(UNIT),
                    basis: UnitBasis::Chars {
                        per_unit: NonZeroU64::new(1000).unwrap(),
                    },
                }],
                in_spend: true,
                free_on_failure: false,
                unit_prices: BTreeMap::new(),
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
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.model.is_some() {
                cx.units.report(GuardrailUnitName::new(UNIT), 2);
            }
            self.seen
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .extend(cx.input.texts.iter().map(|text| text.text.clone()));
            Ok(Verdict::Block(Blocked {
                guardrail: DRIVER.to_owned(),
                reason: "found".to_owned(),
                categories: Vec::new(),
                detection: None,
                presentation: BlockPresentation::Error {
                    status: BlockStatus::BadRequest,
                },
            }))
        })
    }

    fn validate<'a>(
        &'a self,
        _cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async { Ok(()) })
    }
}

struct Facts;

impl DriverFacts for Facts {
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

/// The route family the request log recorded for every request (`None`: no row).
struct Routes(Option<&'static str>);

impl RequestRoutes for Routes {
    fn route_family<'a>(
        &'a self,
        _request: RequestId,
    ) -> BoxFuture<'a, Result<Option<String>, RequestLogError>> {
        Box::pin(async move { Ok(self.0.map(str::to_owned)) })
    }
}

enum Stored {
    Absent,
    Withheld,
    Content(EventContent),
}

#[derive(Default)]
struct Content {
    bodies: Mutex<BTreeMap<u64, Stored>>,
    reads: Mutex<Vec<(u64, ContentMode)>>,
}

impl Content {
    fn keep(&self, seq: u64, stored: Stored) {
        self.bodies
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(seq, stored);
    }

    fn reads(&self) -> Vec<(u64, ContentMode)> {
        self.reads
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl LoggedContent for Content {
    fn read<'a>(
        &'a self,
        seq: u64,
        _team: TeamId,
        destination: ContentMode,
    ) -> BoxFuture<'a, Result<LoggedBody, PayloadError>> {
        Box::pin(async move {
            self.reads
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((seq, destination));
            let bodies = self.bodies.lock().unwrap_or_else(PoisonError::into_inner);
            Ok(match bodies.get(&seq) {
                Some(Stored::Content(content)) => LoggedBody::Content(content.clone()),
                Some(Stored::Withheld) => LoggedBody::Withheld,
                Some(Stored::Absent) | None => LoggedBody::Absent,
            })
        })
    }
}

#[derive(Default)]
struct Writer(Mutex<Vec<GuardrailVerdict>>);

impl Writer {
    fn written(&self) -> Vec<GuardrailVerdict> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl GuardrailVerdictWriter for Writer {
    fn write<'a>(
        &'a self,
        verdict: &'a GuardrailVerdict,
    ) -> BoxFuture<'a, Result<(), VerdictWriteError>> {
        Box::pin(async move {
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(verdict.clone());
            Ok(())
        })
    }
}

fn chat_content() -> EventContent {
    EventContent {
        messages: json!({
            "model": "m",
            "messages": [{ "role": "user", "content": REQUEST_TEXT }]
        }),
        response: json!({
            "choices": [{ "message": { "role": "assistant", "content": RESPONSE_TEXT } }]
        }),
        redaction_version: 1,
    }
}

struct Rig {
    world: GuardrailWorld,
    checks: LoggingOnlyChecks,
    content: Arc<Content>,
    writer: Arc<Writer>,
    calls: Arc<AtomicU64>,
    seen: Arc<Mutex<Vec<String>>>,
    runner: Arc<GuardrailRunner>,
}

impl Rig {
    async fn new(case: &str, metered: bool) -> Rig {
        let world = GuardrailWorld::new(case).await;
        let calls = Arc::new(AtomicU64::new(0));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let driver: Arc<dyn GuardrailDriver> = Arc::new(Scripted {
            model: metered.then_some(PRICED_ROW),
            calls: Arc::clone(&calls),
            seen: Arc::clone(&seen),
        });
        let registry = StaticGuardrailRegistry::new()
            .register(&[DRIVER], driver)
            .unwrap();
        let runner = Arc::new(GuardrailRunner::new(
            Arc::new(registry),
            Arc::new(LoopbackEgressProvider::new()),
            Arc::new(NoAlerts),
            Arc::new(NoopServiceMetrics),
            Arc::new(SystemClock),
        ));
        let content = Arc::new(Content::default());
        let writer = Arc::new(Writer::default());
        let checks = LoggingOnlyChecks::new(LoggingOnlyServices {
            resolver: Arc::new(world.resolver_with(
                Arc::new(NoPolicySource),
                Arc::new(Facts),
                Arc::new(OsRandom),
            )),
            runner: Arc::clone(&runner),
            drivers: Arc::new(Facts),
            content: Arc::clone(&content) as Arc<dyn LoggedContent>,
            writer: Arc::clone(&writer) as Arc<dyn GuardrailVerdictWriter>,
            routes: Arc::new(Routes(None)),
            default_timeout: std::time::Duration::from_secs(5),
        });
        Rig {
            world,
            checks,
            content,
            writer,
            calls,
            seen,
            runner,
        }
    }

    /// A guardrail of the first organization, mounted on the organization, that runs after the
    /// request. `declared` lists the extra data categories its configuration declares.
    async fn mount(&mut self, name: &str, owner: bool, declared: &[&str]) -> GuardrailId {
        let spec = InstanceSpec {
            modes: vec!["logging_only".to_owned()],
            ..InstanceSpec::new(name, DRIVER, owner.then_some(self.world.a.org))
        };
        let id = GuardrailFixture::instance(&self.world.pool, &spec)
            .await
            .unwrap();
        GuardrailFixture::set_params(
            &self.world.pool,
            id,
            &json!({ "data_categories": declared }),
        )
        .await
        .unwrap();
        GuardrailFixture::mount(&self.world.pool, "org", self.world.a.org.ulid(), id)
            .await
            .unwrap();
        if !owner {
            GuardrailFixture::consent(&self.world.pool, self.world.a.org, id, declared)
                .await
                .unwrap();
        }
        self.world.publish().await;
        id
    }

    fn usage(&self, n: u64) -> UsageEvent {
        usage_event(
            n,
            self.world.a.org.ulid(),
            self.world.a.team.ulid(),
            Some(self.world.a.key.ulid()),
        )
    }

    async fn handle(&self, seq: u64, usage: UsageEvent) {
        let event = IntegrationEvent {
            schema_version: 1,
            seq,
            event_id: usage.event_id,
            kind: EventKind::Usage,
            org: Some(usage.org),
            team: Some(usage.team),
            key: None,
            body: EventBody::Usage(Box::new(usage)),
            content: None,
        };
        self.checks.handle(&[event]).await.unwrap();
    }

    fn seen(&self) -> Vec<String> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

#[test]
fn the_consumer_has_its_own_name_and_reads_usage_events() {
    assert_eq!(LOGGING_ONLY_CONSUMER, "guardrail_logging_only");
}

#[test]
fn a_logged_body_is_read_as_the_protocol_it_is_shaped_as() {
    let shapes = [
        (
            json!({"messages": []}),
            Direction::Request,
            Some(Protocol::Chat),
        ),
        (
            json!({"messages": [], "system": "s"}),
            Direction::Request,
            Some(Protocol::Messages),
        ),
        (
            json!({"input": "x"}),
            Direction::Request,
            Some(Protocol::Responses),
        ),
        (
            json!({"contents": []}),
            Direction::Request,
            Some(Protocol::GenerateContent),
        ),
        (
            json!({"prompt": "x"}),
            Direction::Request,
            Some(Protocol::TextCompletion),
        ),
        (
            json!({"choices": []}),
            Direction::Response,
            Some(Protocol::Chat),
        ),
        (
            json!({"choices": [], "object": "text_completion"}),
            Direction::Response,
            Some(Protocol::TextCompletion),
        ),
        (
            json!({"candidates": []}),
            Direction::Response,
            Some(Protocol::GenerateContent),
        ),
        (
            json!({"output": []}),
            Direction::Response,
            Some(Protocol::Responses),
        ),
        (
            json!({"type": "message", "content": []}),
            Direction::Response,
            Some(Protocol::Messages),
        ),
        (json!("[REDACTED]"), Direction::Request, None),
        (json!({"unknown": 1}), Direction::Response, None),
    ];
    for (body, direction, expected) in shapes {
        assert_eq!(protocol_of(&body, direction, None), expected, "{body}");
    }
}

#[tokio::test]
async fn never_blocks_and_writes_results_and_verdict_event() {
    bounded(async {
        let mut rig = Rig::new("gr_logging_only_flags", false).await;
        let id = rig.mount("watch", true, &["content"]).await;
        rig.content.keep(7, Stored::Content(chat_content()));
        let usage = rig.usage(7);
        let request = usage.request_id;
        rig.handle(7, usage).await;

        assert_eq!(rig.seen(), [REQUEST_TEXT, RESPONSE_TEXT]);
        let written = rig.writer.written();
        assert_eq!(written.len(), 1);
        let verdict = &written[0];
        assert_eq!(verdict.guardrail, id);
        assert_eq!(verdict.request, request);
        assert_eq!(verdict.mode, Mode::LoggingOnly);
        assert_eq!(
            verdict.status,
            GuardrailStatus::Flagged,
            "a block found after the request is a flag, never an intervention"
        );
        rig.world.close().await;
    })
    .await;
}

#[tokio::test]
async fn reads_payload_only_when_policy_allowed() {
    bounded(async {
        let mut rig = Rig::new("gr_logging_only_policy", false).await;
        rig.mount("mine", true, &["content"]).await;
        rig.mount("wide", false, &["content"]).await;
        rig.mount("silent", true, &[]).await;
        rig.content.keep(1, Stored::Content(chat_content()));
        rig.handle(1, rig.usage(1)).await;

        let written = rig.writer.written();
        let count = |status| written.iter().filter(|v| v.status == status).count();
        assert_eq!(written.len(), 3);
        assert_eq!(
            count(GuardrailStatus::Flagged),
            2,
            "the two guardrails that declare content are run"
        );
        assert_eq!(
            count(GuardrailStatus::NotRun),
            1,
            "the guardrail that does not declare content fails closed"
        );
        let reads = rig.content.reads();
        assert_eq!(
            reads.len(),
            2,
            "no content is read for a guardrail that cannot see it"
        );
        assert!(
            reads.contains(&(1, ContentMode::Full)),
            "an organization's own guardrail sees what its policy kept"
        );
        assert!(
            reads.contains(&(1, ContentMode::Redacted)),
            "a gateway-wide guardrail sees only redacted content"
        );
        rig.world.close().await;
    })
    .await;
}

#[tokio::test]
async fn nothing_is_recorded_for_a_request_that_kept_no_content() {
    bounded(async {
        let mut rig = Rig::new("gr_logging_only_absent", false).await;
        rig.mount("watch", true, &["content"]).await;
        rig.content.keep(4, Stored::Absent);
        rig.handle(4, rig.usage(4)).await;
        assert!(rig.writer.written().is_empty());
        assert_eq!(rig.calls.load(Ordering::SeqCst), 0);
        rig.world.close().await;
    })
    .await;
}

#[tokio::test]
async fn withheld_content_records_not_run_and_calls_no_driver() {
    bounded(async {
        let mut rig = Rig::new("gr_logging_only_withheld", false).await;
        rig.mount("watch", true, &["content"]).await;
        rig.content.keep(5, Stored::Withheld);
        rig.handle(5, rig.usage(5)).await;
        let written = rig.writer.written();
        assert_eq!(written.len(), 1);
        assert_eq!(written[0].status, GuardrailStatus::NotRun);
        assert_eq!(rig.calls.load(Ordering::SeqCst), 0);
        rig.world.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_masks_of_the_request_apply_before_a_driver_sees_the_text() {
    bounded(async {
        let mut rig = Rig::new("gr_logging_only_masks", false).await;
        rig.mount("watch", true, &["content"]).await;
        rig.content.keep(6, Stored::Content(chat_content()));
        let mut usage = rig.usage(6);
        usage.controls = Some(EventControls {
            mask_input: true,
            ..EventControls::default()
        });
        rig.handle(6, usage).await;
        let seen = rig.seen();
        assert!(!seen.iter().any(|text| text == REQUEST_TEXT));
        assert_eq!(seen, [RESPONSE_TEXT]);
        rig.world.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_guardrail_that_costs_money_is_not_run_after_the_request() {
    bounded(async {
        let mut rig = Rig::new("gr_logging_only_metered", true).await;
        rig.mount("watch", true, &["content"]).await;
        rig.content.keep(8, Stored::Content(chat_content()));
        rig.handle(8, rig.usage(8)).await;
        let written = rig.writer.written();
        assert_eq!(written.len(), 1);
        assert_eq!(written[0].status, GuardrailStatus::NotRun);
        assert_eq!(rig.calls.load(Ordering::SeqCst), 0);
        assert!(
            rig.content.reads().is_empty(),
            "the content is not read for a check that will not run"
        );
        rig.world.close().await;
    })
    .await;
}

#[tokio::test]
async fn only_the_primary_call_of_a_user_is_checked() {
    bounded(async {
        let mut rig = Rig::new("gr_logging_only_primary", false).await;
        rig.mount("watch", true, &["content"]).await;
        rig.content.keep(9, Stored::Content(chat_content()));
        let mut attached = rig.usage(9);
        attached.role =
            OperationRole::Attached(litellm_domain::billing::AttachedRole::GuardrailPost);
        rig.handle(9, attached).await;
        let mut later_part = rig.usage(9);
        later_part.part_index = 1;
        rig.handle(9, later_part).await;
        assert!(rig.writer.written().is_empty());
        assert!(rig.content.reads().is_empty());
        rig.world.close().await;
    })
    .await;
}

#[test]
fn a_value_that_is_not_json_text_is_not_a_body() {
    assert_eq!(protocol_of(&Value::Null, Direction::Request, None), None);
}

fn messages_content() -> EventContent {
    EventContent {
        messages: json!({
            "model": "m",
            "max_tokens": 16,
            "system": "system text",
            "messages": [{ "role": "user", "content": REQUEST_TEXT }]
        }),
        response: json!({
            "choices": [{ "message": { "role": "assistant", "content": RESPONSE_TEXT } }]
        }),
        redaction_version: 1,
    }
}

#[test]
fn the_recorded_route_decides_the_protocol_and_the_shape_is_only_the_fallback() {
    let body = messages_content().messages;
    assert_eq!(
        protocol_of(&body, Direction::Request, None),
        Some(Protocol::Messages),
        "without a record the shape of the body decides"
    );
    for (family, protocol) in [
        ("chat", Some(Protocol::Chat)),
        ("messages", Some(Protocol::Messages)),
        ("responses", Some(Protocol::Responses)),
        ("completions", Some(Protocol::TextCompletion)),
        ("gemini", Some(Protocol::GenerateContent)),
        ("embeddings", Some(Protocol::Embeddings)),
        ("other", None),
        ("realtime", None),
    ] {
        assert_eq!(
            protocol_of(&body, Direction::Request, Some(family)),
            protocol,
            "a Messages-shaped body on the {family} route is read as that route says"
        );
    }
}

#[tokio::test]
async fn a_body_on_a_route_no_view_reads_is_not_checked_whatever_its_shape() {
    bounded(async {
        let mut rig = Rig::new("gr_logging_only_route_unread", false).await;
        rig.checks = rig.with_routes(Routes(Some("other")));
        rig.mount("watch", true, &["content"]).await;
        rig.content.keep(21, Stored::Content(chat_content()));
        rig.handle(21, rig.usage(21)).await;
        let written = rig.writer.written();
        assert_eq!(written.len(), 1);
        assert_eq!(
            written[0].status,
            GuardrailStatus::NotRun,
            "the recorded route is not guessed away from its shape"
        );
        assert_eq!(rig.calls.load(Ordering::SeqCst), 0);
        rig.world.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_messages_body_served_on_the_chat_route_is_read_by_its_recorded_route() {
    bounded(async {
        let mut rig = Rig::new("gr_logging_only_route_chat", false).await;
        rig.checks = rig.with_routes(Routes(Some("chat")));
        rig.mount("watch", true, &["content"]).await;
        rig.content.keep(22, Stored::Content(messages_content()));
        rig.handle(22, rig.usage(22)).await;
        let seen = rig.seen();
        assert!(
            seen.iter().any(|text| text == REQUEST_TEXT),
            "the chat view reads the body: {seen:?}"
        );
        assert!(
            !seen.iter().any(|text| text == "system text"),
            "the chat view does not read the top-level `system` of a Messages body: {seen:?}"
        );
        rig.world.close().await;
    })
    .await;
}

impl Rig {
    /// The consumer over the same guardrails and content with another route record.
    fn with_routes(&self, routes: Routes) -> LoggingOnlyChecks {
        LoggingOnlyChecks::new(LoggingOnlyServices {
            resolver: Arc::new(self.world.resolver_with(
                Arc::new(NoPolicySource),
                Arc::new(Facts),
                Arc::new(OsRandom),
            )),
            runner: Arc::clone(&self.runner),
            drivers: Arc::new(Facts),
            content: Arc::clone(&self.content) as Arc<dyn LoggedContent>,
            writer: Arc::clone(&self.writer) as Arc<dyn GuardrailVerdictWriter>,
            routes: Arc::new(routes),
            default_timeout: std::time::Duration::from_secs(5),
        })
    }
}

#[derive(Default)]
struct Alerts(Mutex<Vec<OpsAlert>>);

impl Alerts {
    fn taken(&self) -> Vec<OpsAlert> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl OpsAlertWriter for Alerts {
    fn emit<'a>(&'a self, alert: &'a OpsAlert) -> BoxFuture<'a, Result<(), AlertWriteError>> {
        Box::pin(async move {
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(alert.clone());
            Ok(())
        })
    }
}

/// The principal the logged request ran as, or nobody.
struct Principals(Option<Arc<litellm_app::auth::Principal>>);

impl LoggedPrincipals for Principals {
    fn principal<'a>(&'a self, _usage: &'a UsageEvent) -> BoxFuture<'a, Option<Billee>> {
        Box::pin(async move {
            self.0.clone().map(|principal| Billee {
                principal,
                end_user: None,
            })
        })
    }
}

/// The consumer over the real admission stack and ledger, with one priced guardrail.
struct Billed {
    rig: crate::app::inference::rig::Rig,
    checks: LoggingOnlyChecks,
    content: Arc<Content>,
    writer: Arc<Writer>,
    alerts: Arc<Alerts>,
    calls: Arc<AtomicU64>,
    id: GuardrailId,
    principal: Arc<litellm_app::auth::Principal>,
}

/// `budget` is the monthly hard budget of the key; `model` the catalog row the driver is priced by.
async fn billed(case: &str, budget: &str, model: &'static str, known: bool) -> Billed {
    billed_with(case, budget, model, move |_, principal| {
        Arc::new(Principals(known.then(|| Arc::clone(principal))))
    })
    .await
}

/// [`billed`] with the source of the principal the checks are billed to.
async fn billed_with(
    case: &str,
    budget: &str,
    model: &'static str,
    principals: impl FnOnce(
        &crate::app::inference::rig::Rig,
        &Arc<litellm_app::auth::Principal>,
    ) -> Arc<dyn LoggedPrincipals>,
) -> Billed {
    use crate::app::admission::e2e::{Setup, policy};
    use crate::infra_postgres::billing::monthly;
    let mut rig = crate::app::inference::rig::Rig::open(
        case,
        Setup {
            key_policy: Some(policy(Some(monthly(budget)), None)),
            ..Setup::default()
        },
    )
    .await;
    let calls = Arc::new(AtomicU64::new(0));
    let driver: Arc<dyn GuardrailDriver> = Arc::new(Scripted {
        model: Some(model),
        calls: Arc::clone(&calls),
        seen: Arc::new(Mutex::new(Vec::new())),
    });
    let registry = StaticGuardrailRegistry::new()
        .register(&[DRIVER], driver)
        .unwrap();
    let org = rig.stack.fx.org;
    let spec = InstanceSpec {
        modes: vec!["logging_only".to_owned()],
        ..InstanceSpec::new("billed", DRIVER, Some(org))
    };
    let id = GuardrailFixture::instance(rig.pg(), &spec).await.unwrap();
    GuardrailFixture::set_params(rig.pg(), id, &json!({ "data_categories": ["content"] }))
        .await
        .unwrap();
    GuardrailFixture::mount(rig.pg(), "org", org.ulid(), id)
        .await
        .unwrap();
    super::binder::publish_all(&mut rig).await;
    let runner = Arc::new(GuardrailRunner::new(
        Arc::new(registry),
        Arc::new(LoopbackEgressProvider::new()),
        Arc::new(NoAlerts),
        Arc::new(NoopServiceMetrics),
        Arc::new(SystemClock),
    ));
    let principal = rig.stack.principal().await;
    let content = Arc::new(Content::default());
    let writer = Arc::new(Writer::default());
    let alerts = Arc::new(Alerts::default());
    let principals = principals(&rig, &principal);
    let checks = LoggingOnlyChecks::new(LoggingOnlyServices {
        resolver: Arc::new(litellm_app::guardrails::resolver::GuardrailResolver::new(
            rig.svc.snapshot.clone(),
            Arc::clone(&rig.stack.gate),
            Arc::new(NoPolicySource),
            Arc::new(Facts),
            Arc::new(OsRandom),
            Arc::new(litellm_infra_postgres::audit::PgAuditSink::new(rig.pools())),
        )),
        runner,
        drivers: Arc::new(Facts),
        content: Arc::clone(&content) as Arc<dyn LoggedContent>,
        writer: Arc::clone(&writer) as Arc<dyn GuardrailVerdictWriter>,
        routes: Arc::new(Routes(Some("chat"))),
        default_timeout: std::time::Duration::from_secs(5),
    });
    checks.enable_billing(LoggingBilling {
        admission: Arc::clone(&rig.svc.admission),
        principals,
        snapshot: rig.svc.snapshot.clone(),
        clock: Arc::new(SystemClock),
        ops: Arc::clone(&alerts) as Arc<dyn OpsAlertWriter>,
        settle_retries: 1,
    });
    Billed {
        rig,
        checks,
        content,
        writer,
        alerts,
        calls,
        id,
        principal,
    }
}

impl Billed {
    fn usage(&self, n: u64) -> UsageEvent {
        let mut usage = usage_event(
            n,
            self.principal.org.ulid(),
            self.principal.team.ulid(),
            None,
        );
        usage.key = self.principal.key;
        usage
    }

    async fn handle(&self, seq: u64, usage: UsageEvent) {
        self.content.keep(seq, Stored::Content(chat_content()));
        let event = IntegrationEvent {
            schema_version: 1,
            seq,
            event_id: usage.event_id,
            kind: EventKind::Usage,
            org: Some(usage.org),
            team: Some(usage.team),
            key: None,
            body: EventBody::Usage(Box::new(usage)),
            content: None,
        };
        self.checks.handle(&[event]).await.unwrap();
    }

    async fn operations(&self) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM billing_operations
                WHERE resource_kind = 'guardrail' AND resource_id = $1"#,
            litellm_infra_postgres::ids::to_uuid(self.id.ulid())
        )
        .fetch_one(self.rig.pg())
        .await
        .unwrap()
    }

    /// How many operations the ledger holds for `request`, whatever their resource.
    async fn operations_of(&self, request: RequestId) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM billing_operations WHERE request_id = $1"#,
            litellm_infra_postgres::ids::to_uuid(request.ulid())
        )
        .fetch_one(self.rig.pg())
        .await
        .unwrap()
    }
}

#[tokio::test]
async fn priced_check_is_run_and_settled_on_the_original_request() {
    bounded(async {
        let b = billed("gr_logging_only_billed", "100.00", PRICED_ROW, true).await;
        let request = main_operation(&b, None).await;
        let mut usage = b.usage(31);
        usage.request_id = request;
        b.handle(31, usage).await;
        assert_eq!(b.calls.load(Ordering::SeqCst), 2, "both sides were checked");
        let written = b.writer.written();
        assert_eq!(written.len(), 1);
        assert_eq!(written[0].status, GuardrailStatus::Flagged);
        assert_eq!(written[0].units.get(UNIT), Some(&4));
        let row = sqlx::query!(
            "SELECT role, attached_role, state, settlement_basis, charge_policy, origin, slot,
                    org_id, team_id, key_id, settled_amount
               FROM billing_operations
              WHERE resource_kind = 'guardrail' AND resource_id = $1",
            litellm_infra_postgres::ids::to_uuid(b.id.ulid())
        )
        .fetch_one(b.rig.pg())
        .await
        .unwrap();
        assert_eq!(row.role, "attached");
        assert_eq!(row.attached_role.as_deref(), Some("guardrail_logging"));
        assert_eq!(row.state, "settled");
        assert_eq!(row.settlement_basis.as_deref(), Some("authoritative"));
        assert_eq!(row.charge_policy, "billable");
        assert_eq!(row.origin, "system");
        assert_eq!(row.slot, i32::from(u16::MAX));
        assert_eq!(
            row.org_id,
            litellm_infra_postgres::ids::to_uuid(b.principal.org.ulid()),
            "billed to the organization of the original request"
        );
        assert_eq!(
            row.team_id,
            litellm_infra_postgres::ids::to_uuid(b.principal.team.ulid())
        );
        assert_eq!(
            row.key_id,
            b.principal
                .key
                .map(|key| litellm_infra_postgres::ids::to_uuid(key.ulid()))
        );
        assert!(
            row.settled_amount
                .is_some_and(|amount| amount > rust_decimal::Decimal::ZERO)
        );
        let on_request = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM billing_operations
                WHERE resource_kind = 'guardrail' AND request_id = $1"#,
            litellm_infra_postgres::ids::to_uuid(request.ulid())
        )
        .fetch_one(b.rig.pg())
        .await
        .unwrap();
        assert_eq!(
            on_request, 1,
            "the operation carries the original request id"
        );
        b.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn hard_budget_exceeded_only_alerts_and_blocks_new_admissions() {
    bounded(async {
        let b = billed("gr_logging_only_budget", "0.0000000001", PRICED_ROW, true).await;
        let mut usage = b.usage(32);
        usage.request_id = main_operation(&b, None).await;
        b.handle(32, usage).await;
        let written = b.writer.written();
        assert_eq!(written.len(), 1);
        assert_eq!(written[0].status, GuardrailStatus::NotRun);
        assert!(
            written[0].units.is_empty(),
            "a check that did not run costs nothing"
        );
        assert_eq!(b.calls.load(Ordering::SeqCst), 0, "the check did not run");
        assert_eq!(b.operations().await, 0, "nothing was reserved or settled");
        let alerts = b.alerts.taken();
        assert_eq!(alerts.len(), 1);
        assert_eq!(
            alerts[0].alert_type,
            litellm_domain::alerting::AlertType::BudgetAlerts
        );
        assert_eq!(alerts[0].org, Some(b.principal.org));
        b.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_unit_with_no_price_is_never_run() {
    bounded(async {
        let b = billed(
            "gr_logging_only_unpriced",
            "100.00",
            "bedrock/no_such_price_row",
            true,
        )
        .await;
        b.handle(33, b.usage(33)).await;
        let written = b.writer.written();
        assert_eq!(written.len(), 1);
        assert_eq!(written[0].status, GuardrailStatus::NotRun);
        assert_eq!(b.calls.load(Ordering::SeqCst), 0);
        assert_eq!(b.operations().await, 0);
        assert!(
            b.alerts.taken().is_empty(),
            "an unpriced check is not a budget event"
        );
        b.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_check_with_no_principal_to_bill_is_not_run() {
    bounded(async {
        let b = billed("gr_logging_only_nobody", "100.00", PRICED_ROW, false).await;
        b.handle(34, b.usage(34)).await;
        let written = b.writer.written();
        assert_eq!(written.len(), 1);
        assert_eq!(written[0].status, GuardrailStatus::NotRun);
        assert_eq!(b.calls.load(Ordering::SeqCst), 0);
        assert_eq!(b.operations().await, 0);
        b.rig.close().await;
    })
    .await;
}

/// Writes the main operation of a request into the ledger as admission does (and cancels it, which
/// keeps its row): the request a check is then billed to.
async fn main_operation(b: &Billed, end_user: Option<&str>) -> RequestId {
    use litellm_app::admission::{AdmissionShape, CallPlan, PlannedOp};
    use litellm_domain::admission::end_user::RequestIdentities;
    use litellm_domain::billing::{ChargePolicy, SettlementContract};
    use litellm_domain::cost::bound::UpperBound;
    use litellm_domain::money::Money;
    use litellm_domain::ratelimit::InputTokens;
    use litellm_domain::resource::ResourceRef;
    use litellm_ports::billing::OperationKey;
    let request = RequestId::from_ulid(ulid::Ulid::new());
    let key = OperationKey {
        request_id: request,
        attempt_index: 0,
        part_index: 0,
        slot: litellm_domain::billing::Slot::PRIMARY,
    };
    let op = PlannedOp {
        key,
        role: OperationRole::Primary,
        parent: None,
        origin: litellm_domain::billing::UsageOrigin::User,
        resource: ResourceRef::ModelGroup(litellm_domain::ids::ModelGroupId::new(b.id.ulid())),
        contract: SettlementContract::Metered,
        charge: ChargePolicy::Billable,
        bound: UpperBound {
            amount: Money::ZERO,
            units: BTreeMap::new(),
            price_version: b.rig.stack.price,
        },
        priced_at: jiff::Timestamp::now(),
    };
    let plan = CallPlan {
        captured_model: None,
        served_group: litellm_domain::ids::ModelGroupId::new(b.id.ulid()),
        deployment: None,
        provider: None,
        tags: Vec::new(),
        requested_class: None,
        end_user: RequestIdentities {
            header: end_user.map(str::to_owned),
            body_user: None,
            anthropic_user_id: None,
            safety_identifier: None,
        },
        input: InputTokens {
            uncached: 0,
            cache_read: 0,
        },
        max_output: 0,
        unboundable: None,
        n: 1,
        ops: vec![op],
        admit_effects: Vec::new(),
    };
    let ticket = b
        .rig
        .svc
        .admission
        .admit(&b.principal, AdmissionShape::GUARDRAIL_APPLY, plan)
        .await
        .unwrap();
    b.rig.svc.admission.abandon(ticket).await;
    request
}

fn ledger(rig: &crate::app::inference::rig::Rig) -> Arc<dyn LoggedPrincipals> {
    Arc::new(LedgerPrincipals::new(
        Arc::new(rig.stack.repo.clone()),
        rig.svc.snapshot.clone(),
    ))
}

#[tokio::test]
async fn a_priced_check_settles_on_the_scope_read_from_the_main_operation() {
    bounded(async {
        let b = billed_with("gr_logging_only_ledger", "100.00", PRICED_ROW, |rig, _| {
            ledger(rig)
        })
        .await;
        let request = main_operation(&b, None).await;
        let mut usage = b.usage(41);
        usage.request_id = request;
        b.handle(41, usage).await;
        let written = b.writer.written();
        assert_eq!(written.len(), 1);
        assert_eq!(written[0].status, GuardrailStatus::Flagged);
        let rows = sqlx::query!(
            "SELECT role, attached_role, state, org_id, team_id, key_id, project_id
               FROM billing_operations
              WHERE request_id = $1 ORDER BY role",
            litellm_infra_postgres::ids::to_uuid(request.ulid())
        )
        .fetch_all(b.rig.pg())
        .await
        .unwrap();
        assert_eq!(rows.len(), 2, "the main operation and the check");
        let (check, main) = (&rows[0], &rows[1]);
        assert_eq!(check.role, "attached");
        assert_eq!(check.attached_role.as_deref(), Some("guardrail_logging"));
        assert_eq!(check.state, "settled");
        assert_eq!(main.role, "primary");
        assert_eq!(
            (check.org_id, check.team_id, check.key_id, check.project_id),
            (main.org_id, main.team_id, main.key_id, main.project_id),
            "the check is billed to the scope the main operation recorded"
        );
        b.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_missing_main_operation_records_not_run() {
    bounded(async {
        let b = billed_with("gr_logging_only_no_main", "100.00", PRICED_ROW, |rig, _| {
            ledger(rig)
        })
        .await;
        b.handle(42, b.usage(42)).await;
        let written = b.writer.written();
        assert_eq!(written.len(), 1);
        assert_eq!(written[0].status, GuardrailStatus::NotRun);
        assert_eq!(b.calls.load(Ordering::SeqCst), 0);
        assert_eq!(b.operations().await, 0);
        b.rig.close().await;
    })
    .await;
}

/// The ledger's scope of a request, for a key no repository knows.
struct StoredScope(litellm_ports::billing::BillingScope);

impl litellm_ports::billing::BillingScopes for StoredScope {
    fn scope_of<'a>(
        &'a self,
        _request: RequestId,
    ) -> BoxFuture<
        'a,
        Result<Option<litellm_ports::billing::BillingScope>, litellm_ports::billing::BillingError>,
    > {
        Box::pin(async move { Ok(Some(self.0.clone())) })
    }
}

#[tokio::test]
async fn the_scope_read_never_consults_credentials() {
    bounded(async {
        // The key the ledger names was never issued: no key or authentication repository could
        // find it, so a check that is billed to it was billed from the stored scope alone.
        let unknown = litellm_domain::ids::ApiKeyId::new(ulid::Ulid::new());
        let b = billed_with(
            "gr_logging_only_no_creds",
            "100.00",
            PRICED_ROW,
            move |rig, p| {
                let scope = litellm_ports::billing::BillingScope {
                    org: p.org,
                    team: p.team,
                    project: p.project,
                    key: Some(unknown),
                    key_limits: Some(litellm_ports::billing::KeyLimits {
                        lineage_root: unknown,
                        policy: None,
                        version: 0,
                    }),
                    user: None,
                    end_user: None,
                    end_user_external: None,
                };
                Arc::new(LedgerPrincipals::new(
                    Arc::new(StoredScope(scope)),
                    rig.svc.snapshot.clone(),
                ))
            },
        )
        .await;
        let mut usage = b.usage(43);
        usage.request_id = main_operation(&b, None).await;
        b.handle(43, usage).await;
        let key = sqlx::query_scalar!(
            "SELECT key_id FROM billing_operations
              WHERE resource_kind = 'guardrail' AND resource_id = $1",
            litellm_infra_postgres::ids::to_uuid(b.id.ulid())
        )
        .fetch_one(b.rig.pg())
        .await
        .unwrap();
        assert_eq!(
            key,
            Some(litellm_infra_postgres::ids::to_uuid(unknown.ulid())),
            "billed to the recorded key lineage root without looking the key up"
        );
        b.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_key_over_its_hard_budget_gets_no_check_while_its_org_and_team_are_under_budget() {
    bounded(async {
        // The only budget in the setup is the key's. It is below the cost of any check, and the
        // organization and the team have none, so they cannot be what refuses the check.
        let b = billed_with(
            "gr_logging_only_key_budget",
            "0.0000000001",
            PRICED_ROW,
            |rig, _| ledger(rig),
        )
        .await;
        let request = main_operation(&b, None).await;
        let mut usage = b.usage(44);
        usage.request_id = request;
        b.handle(44, usage).await;
        let written = b.writer.written();
        assert_eq!(written.len(), 1);
        assert_eq!(written[0].status, GuardrailStatus::NotRun);
        assert_eq!(b.calls.load(Ordering::SeqCst), 0, "the check did not run");
        assert_eq!(
            b.operations_of(request).await,
            1,
            "only the main operation is in the ledger"
        );
        let alerts = b.alerts.taken();
        assert_eq!(alerts.len(), 1);
        assert_eq!(
            alerts[0].alert_type,
            litellm_domain::alerting::AlertType::BudgetAlerts
        );
        b.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_end_user_over_its_hard_budget_gets_no_check_while_key_team_and_org_are_under_budget() {
    bounded(async {
        use crate::app::admission::e2e::policy;
        use crate::infra_postgres::billing::monthly;
        // The key's budget is ample, the organization and the team have none; the end user's is
        // below the cost of any check.
        let b = billed_with(
            "gr_logging_only_end_user",
            "100.00",
            PRICED_ROW,
            |rig, _| ledger(rig),
        )
        .await;
        let external = "end-user-over-budget";
        sqlx::query!(
            "INSERT INTO end_users (id, org_id, external_id, limit_policy)
             VALUES ($1, $2, $3, $4)",
            litellm_infra_postgres::ids::to_uuid(ulid::Ulid::new()),
            litellm_infra_postgres::ids::to_uuid(b.principal.org.ulid()),
            external,
            serde_json::to_value(policy(Some(monthly("0.0000000001")), None)).unwrap()
        )
        .execute(b.rig.pg())
        .await
        .unwrap();
        let request = main_operation(&b, Some(external)).await;
        let mut usage = b.usage(45);
        usage.request_id = request;
        b.handle(45, usage).await;
        let written = b.writer.written();
        assert_eq!(written.len(), 1);
        assert_eq!(written[0].status, GuardrailStatus::NotRun);
        assert_eq!(b.calls.load(Ordering::SeqCst), 0, "the check did not run");
        assert_eq!(
            b.operations_of(request).await,
            1,
            "only the main operation is in the ledger"
        );
        let alerts = b.alerts.taken();
        assert_eq!(alerts.len(), 1);
        assert_eq!(
            alerts[0].alert_type,
            litellm_domain::alerting::AlertType::BudgetAlerts
        );
        b.rig.close().await;
    })
    .await;
}
