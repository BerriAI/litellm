//! The `logging_only` consumer over the real snapshot and resolver (design §8.20.2, §8.20.5): a
//! settled request's logged content is checked after the fact, never blocks, is read only through
//! the content rules, and a guardrail that costs money is not run.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use litellm_app::guardrails::logging::{
    LOGGING_ONLY_CONSUMER, LoggedBody, LoggedContent, LoggingOnlyChecks, LoggingOnlyServices,
    protocol_of,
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
use litellm_domain::ids::{GuardrailId, TeamId};
use litellm_domain::integrations::policy::ContentMode;
use litellm_domain::integrations::{EventBody, EventContent, EventKind, IntegrationEvent};
use litellm_domain::usage::event::{EventControls, UsageEvent};
use litellm_infra_guardrails_core::StaticGuardrailRegistry;
use litellm_ports::alerting::{AlertWriteError, OpsAlert, OpsAlertWriter};
use litellm_ports::guardrail::{
    Capabilities, GuardrailCx, GuardrailDriver, GuardrailVerdict, GuardrailVerdictWriter, Metering,
    ModeSet, ResolvedGuardrail, VerdictWriteError,
};
use litellm_ports::integration::ConfigError;
use litellm_ports::provider::Protocol;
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

struct Scripted {
    metered: bool,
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

    fn metering(&self, _cfg: &ResolvedGuardrail) -> Option<Metering> {
        self.metered.then(|| Metering {
            provider: "scripted".to_owned(),
            model: "scripted".to_owned(),
            units: Vec::new(),
            in_spend: true,
            free_on_failure: false,
        })
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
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
}

impl Rig {
    async fn new(case: &str, metered: bool) -> Rig {
        let world = GuardrailWorld::new(case).await;
        let calls = Arc::new(AtomicU64::new(0));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let driver: Arc<dyn GuardrailDriver> = Arc::new(Scripted {
            metered,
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
            runner,
            drivers: Arc::new(Facts),
            content: Arc::clone(&content) as Arc<dyn LoggedContent>,
            writer: Arc::clone(&writer) as Arc<dyn GuardrailVerdictWriter>,
            default_timeout: std::time::Duration::from_secs(5),
        });
        Rig {
            world,
            checks,
            content,
            writer,
            calls,
            seen,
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
        assert_eq!(protocol_of(&body, direction), expected, "{body}");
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
    assert_eq!(protocol_of(&Value::Null, Direction::Request), None);
}
