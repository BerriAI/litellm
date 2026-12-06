//! The per-request binder inside the call pipeline over the real snapshot, admission stack and
//! Redis (plan Task 39b; design §8.20.3, D8): a `Route` verdict is re-authorized and re-bounded
//! before the request freezes, the first one wins after every guardrail ran, a sticky session is
//! pinned per organization, and the guardrail plugins run after the static ones.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_app::OsRandom;
use litellm_app::auth::AuthError;
use litellm_app::error::AppError;
use litellm_app::guardrails::billing::GuardrailAttached;
use litellm_app::guardrails::binder::{
    GuardrailBinder, GuardrailTranscriptionCheck, NoModelCalls, RequestModelsFactory,
    SnapshotGuardrailBinder,
};
use litellm_app::guardrails::model_caller::PipelineModels;
use litellm_app::guardrails::resolver::{
    DriverFacts, DriverRule, GuardrailResolver, NoPolicySource,
};
use litellm_app::guardrails::runner::GuardrailRunner;
use litellm_app::guardrails::stream::StreamLimits;
use litellm_app::guardrails::verdicts::VerdictSink;
use litellm_app::inference::ResponseBody;
use litellm_app::plugins::PluginRejection;
use litellm_app::policy::{DraftCache, PolicyResolver, SnapshotPolicySource};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::{DriverFailure, GuardrailStatus};
use litellm_domain::guardrails::input::RequestFacts;
use litellm_domain::guardrails::mounts::MountSource;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_domain::ids::{GuardrailId, ModelGroupId, OrgId};
use litellm_domain::integrations::IntegrationScope;
use litellm_domain::platform::policy::block::StepResult;
use litellm_domain::platform::policy::condition::NoCel;
use litellm_infra_guardrails_core::StaticGuardrailRegistry;
use litellm_infra_postgres::policies::PgPolicyRepo;
use litellm_infra_postgres::revision::bump;
use litellm_infra_redis::{KeySpace, RedisRoutePins};
use litellm_ports::alerting::{AlertWriteError, OpsAlert, OpsAlertWriter};
use litellm_ports::clock::Clock;
use litellm_ports::config::ConfigScope;
use litellm_ports::egress::{Egress, EgressError, EgressProvider};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, GuardrailVerdict,
    GuardrailVerdictWriter, Metering, ModeSet, ModelCallError, ModelCallReply, ModelCallRequest,
    PolicySource, ResolvedGuardrail, RoutePins, Unmetered, VerdictWriteError,
};
use litellm_ports::integration::ConfigError;
use litellm_ports::telemetry::{DeliveryOutcome, NoopServiceMetrics, ServiceMetrics};
use litellm_test_suite::fake_guardrail_vendor::LoopbackEgressProvider;
use litellm_test_suite::faults::{Fault, FaultProxy};
use litellm_test_suite::tenant::{
    AttachmentSpec, GroupPolicy, GuardrailFixture, InstanceSpec, PolicyFixture, PolicySpec,
};
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use super::OUTPUT_CHARS_PER_TOKEN;
use crate::app::admission::e2e::Setup;
use crate::app::inference::attached::call;
use crate::app::inference::rig::{
    Edit, Rig, STUB, base_of, binding, closed_base, closed_port, delta, finish,
};
use crate::app::inference::success::PRICED_MODEL;
use crate::app::integrations::delivery::Recorder;
use crate::support::bounded;
use litellm_infra_postgres::ids::to_uuid;

const STREAM_BUFFER: usize = 4096;

struct RouteDriver {
    name: &'static str,
    target: ModelGroupId,
    marker: Option<&'static str>,
    calls: Arc<AtomicU64>,
}

impl GuardrailDriver for RouteDriver {
    fn name(&self) -> &'static str {
        self.name
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            route: true,
            ..Capabilities::default()
        }
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::InProcess)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let hit = self
                .marker
                .is_none_or(|marker| cx.input.texts.iter().any(|text| text.text.contains(marker)));
            Ok(if hit {
                Verdict::Route(self.target)
            } else {
                Verdict::Allow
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

struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> Timestamp {
        Timestamp::from_microsecond(1_788_000_000_000_000).unwrap()
    }
}

struct Probe {
    on: ModelGroupId,
    name: &'static str,
    target: ModelGroupId,
    marker: Option<&'static str>,
    priority: i32,
}

struct Installed {
    calls: Vec<Arc<AtomicU64>>,
    ids: Vec<GuardrailId>,
    pins: Arc<RedisRoutePins>,
}

async fn recorder() -> FaultProxy {
    FaultProxy::start(
        format!("127.0.0.1:{}", closed_port()).parse().unwrap(),
        Fault::CaptureThenReset,
    )
    .await
    .unwrap()
}

pub(super) async fn serving(rig: &Rig, name: &str, granted: bool) -> (ModelGroupId, FaultProxy) {
    let group = rig
        .group_granted(name, ModelGroupKind::Exact, GroupPolicy::default(), granted)
        .await;
    let proxy = recorder().await;
    rig.deployment(
        group,
        "mistral",
        base_of(proxy.addr()),
        "mistral-small-latest",
    )
    .await;
    (group, proxy)
}

pub(in crate::app) async fn publish_all(rig: &mut Rig) {
    let mut tx = rig.pg().begin().await.unwrap();
    for scope in [ConfigScope::Global, ConfigScope::Org(rig.stack.fx.org)] {
        bump(&mut tx, &scope).await.unwrap();
    }
    tx.commit().await.unwrap();
    rig.stack.running.caught_up(&rig.stack.fx).await;
}

async fn install(rig: &mut Rig, probes: &[Probe]) -> Installed {
    install_with(rig, probes, None).await
}

async fn install_with(rig: &mut Rig, probes: &[Probe], sink: Option<VerdictSink>) -> Installed {
    let mut registry = StaticGuardrailRegistry::new();
    let mut calls = Vec::new();
    let mut ids = Vec::new();
    for probe in probes {
        let counter = Arc::new(AtomicU64::new(0));
        registry = registry
            .register(
                &[probe.name],
                Arc::new(RouteDriver {
                    name: probe.name,
                    target: probe.target,
                    marker: probe.marker,
                    calls: Arc::clone(&counter),
                }),
            )
            .unwrap();
        let id = GuardrailFixture::instance(
            rig.pg(),
            &InstanceSpec {
                name: probe.name.to_owned(),
                driver: probe.name.to_owned(),
                owner_org: Some(rig.stack.fx.org),
                group_name: None,
                default_on: false,
                enforced: false,
                priority: probe.priority,
                weight: 1,
                status: "active".to_owned(),
                modes: vec!["pre_call".to_owned()],
            },
        )
        .await
        .unwrap();
        GuardrailFixture::mount(rig.pg(), "model_group", probe.on.ulid(), id)
            .await
            .unwrap();
        calls.push(counter);
        ids.push(id);
    }
    publish_all(rig).await;
    let (_, pins) = wire_with(
        rig,
        (registry, Arc::new(LoopbackEgressProvider::new())),
        (Arc::new(NoModelCalls), sink),
    );
    Installed { calls, ids, pins }
}

pub(super) fn wire(
    rig: &Rig,
    registry: StaticGuardrailRegistry,
    models: Arc<dyn RequestModelsFactory>,
) -> Arc<RedisRoutePins> {
    wire_with(
        rig,
        (registry, Arc::new(LoopbackEgressProvider::new())),
        (models, None),
    )
    .1
}

pub(in crate::app) fn wire_with(
    rig: &Rig,
    drivers: (StaticGuardrailRegistry, Arc<dyn EgressProvider>),
    models: (Arc<dyn RequestModelsFactory>, Option<VerdictSink>),
) -> (Arc<SnapshotGuardrailBinder>, Arc<RedisRoutePins>) {
    wire_policies(rig, drivers, Arc::new(NoPolicySource), models)
}

fn wire_policies(
    rig: &Rig,
    (registry, egress): (StaticGuardrailRegistry, Arc<dyn EgressProvider>),
    policies: Arc<dyn PolicySource>,
    (models, sink): (Arc<dyn RequestModelsFactory>, Option<VerdictSink>),
) -> (Arc<SnapshotGuardrailBinder>, Arc<RedisRoutePins>) {
    let runner = GuardrailRunner::new(
        Arc::new(registry),
        egress,
        Arc::new(NoAlerts),
        Arc::new(NoopServiceMetrics),
        Arc::new(FixedClock),
    );
    let resolver = GuardrailResolver::new(
        rig.svc.snapshot.clone(),
        Arc::clone(&rig.stack.gate),
        policies,
        Arc::new(AnyDriver),
        Arc::new(OsRandom),
        Arc::new(litellm_infra_postgres::audit::PgAuditSink::new(rig.pools())),
    );
    let pins = Arc::new(RedisRoutePins::new(
        rig.stack.client.clone(),
        KeySpace::new(rig.stack.redis.prefix()),
    ));
    let binder = SnapshotGuardrailBinder::new(
        Arc::new(resolver),
        Arc::new(runner),
        Arc::clone(&pins) as Arc<dyn RoutePins>,
        Duration::from_secs(3600),
        models,
        StreamLimits {
            max_buffer: STREAM_BUFFER,
        },
    );
    let binder = match sink {
        Some(sink) => binder.with_verdict_sink(sink),
        None => binder,
    };
    let binder = Arc::new(binder);
    rig.guardrails
        .install(Arc::clone(&binder) as Arc<dyn GuardrailBinder>);
    (binder, pins)
}

pub(super) fn body(model: &str, text: &str, session: Option<&str>) -> Value {
    let mut litellm = json!({ "num_retries": 0 });
    if let Some(session) = session {
        litellm["session_id"] = json!(session);
    }
    json!({ "model": model, "max_tokens": 5, "litellm": litellm,
            "messages": [{ "role": "user", "content": text }] })
}

pub(super) fn reached_upstream(outcome: &Result<impl std::fmt::Debug, AppError>) -> bool {
    matches!(outcome, Err(AppError::Upstream(_)))
}

#[tokio::test]
async fn route_verdict_reauthorizes_and_recomputes_the_bound() {
    bounded(async {
        let mut rig = Rig::open("binder_route_auth", Setup::default()).await;
        let (home_open, home_open_proxy) = serving(&rig, "home-open", true).await;
        let (home_shut, home_shut_proxy) = serving(&rig, "home-shut", true).await;
        let (open, open_proxy) = serving(&rig, "open-target", true).await;
        let (shut, shut_proxy) = serving(&rig, "closed-target", false).await;
        install(
            &mut rig,
            &[
                Probe {
                    on: home_open,
                    name: "route_to_open",
                    target: open,
                    marker: None,
                    priority: 0,
                },
                Probe {
                    on: home_shut,
                    name: "route_to_closed",
                    target: shut,
                    marker: None,
                    priority: 0,
                },
            ],
        )
        .await;

        let allowed = rig.call(body("home-open", "hi", None), &[]).await;
        assert!(reached_upstream(&allowed), "{allowed:?}");
        assert_eq!(open_proxy.captured_requests().len(), 1);
        assert!(home_open_proxy.captured_requests().is_empty());
        let plans = rig
            .plans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        assert_eq!(plans.len(), 1);
        assert_eq!(
            plans[0].served_group, open,
            "admitted under the target group"
        );

        let refused = rig.call(body("home-shut", "hi", None), &[]).await;
        let error = refused.expect_err("a target without a grant is refused");
        assert!(
            matches!(error, AppError::Auth(AuthError::Forbidden)),
            "{error:?}"
        );
        assert!(!error.client_message().contains("closed-target"));
        assert!(shut_proxy.captured_requests().is_empty());
        assert!(home_shut_proxy.captured_requests().is_empty());
        assert_eq!(
            rig.plans
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .len(),
            1,
            "nothing was admitted for the refused request"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn route_is_sticky_per_session_and_tenant_isolated() {
    bounded(async {
        let mut rig = Rig::open("binder_route_sticky", Setup::default()).await;
        let (home, home_proxy) = serving(&rig, "home-sticky", true).await;
        let (secure, secure_proxy) = serving(&rig, "secure-target", true).await;
        let installed = install(
            &mut rig,
            &[Probe {
                on: home,
                name: "route_on_marker",
                target: secure,
                marker: Some("ROUTE-ME"),
                priority: 0,
            }],
        )
        .await;

        let first = rig
            .call(body("home-sticky", "ROUTE-ME please", Some("s-1")), &[])
            .await;
        assert!(reached_upstream(&first), "{first:?}");
        assert_eq!(secure_proxy.captured_requests().len(), 1);

        let follow_up = rig
            .call(body("home-sticky", "hello again", Some("s-1")), &[])
            .await;
        assert!(reached_upstream(&follow_up), "{follow_up:?}");
        assert_eq!(
            secure_proxy.captured_requests().len(),
            2,
            "the session stays pinned"
        );
        assert!(home_proxy.captured_requests().is_empty());

        let other_session = rig
            .call(body("home-sticky", "hello again", Some("s-2")), &[])
            .await;
        assert!(reached_upstream(&other_session), "{other_session:?}");
        assert_eq!(
            home_proxy.captured_requests().len(),
            1,
            "another session is not pinned"
        );
        assert_eq!(secure_proxy.captured_requests().len(), 2);

        let org = rig.stack.fx.org;
        assert_eq!(installed.pins.get(org, "s-1").await.unwrap(), Some(secure));
        assert_eq!(installed.pins.get(org, "s-2").await.unwrap(), None);
        let other_org = OrgId::new(Ulid::new());
        assert_eq!(installed.pins.get(other_org, "s-1").await.unwrap(), None);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn first_route_wins_and_applies_after_all_guardrails() {
    bounded(async {
        let mut rig = Rig::open("binder_route_first", Setup::default()).await;
        let (home, home_proxy) = serving(&rig, "home-first", true).await;
        let (first, first_proxy) = serving(&rig, "first-target", true).await;
        let (second, second_proxy) = serving(&rig, "second-target", true).await;
        let installed = install(
            &mut rig,
            &[
                Probe {
                    on: home,
                    name: "route_second",
                    target: second,
                    marker: None,
                    priority: 2,
                },
                Probe {
                    on: home,
                    name: "route_first",
                    target: first,
                    marker: None,
                    priority: 1,
                },
            ],
        )
        .await;

        let outcome = rig.call(body("home-first", "hi", None), &[]).await;
        assert!(reached_upstream(&outcome), "{outcome:?}");
        assert_eq!(first_proxy.captured_requests().len(), 1);
        assert!(second_proxy.captured_requests().is_empty());
        assert!(home_proxy.captured_requests().is_empty());
        for calls in &installed.calls {
            assert_eq!(
                calls.load(Ordering::SeqCst),
                1,
                "every guardrail ran before the route applied"
            );
        }
        assert_eq!(installed.ids.len(), 2);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn bindings_are_appended_after_static_plugins() {
    bounded(async {
        let mut rig = Rig::open_full(
            "binder_order",
            Setup::default(),
            false,
            vec![binding(Edit::Reject)],
        )
        .await;
        let (home, home_proxy) = serving(&rig, "home-order", true).await;
        let (target, _target_proxy) = serving(&rig, "order-target", true).await;
        let installed = install(
            &mut rig,
            &[Probe {
                on: home,
                name: "route_after_static",
                target,
                marker: None,
                priority: 0,
            }],
        )
        .await;

        let outcome = rig.call(body("home-order", "hi", None), &[]).await;
        assert!(
            matches!(
                &outcome,
                Err(AppError::Plugin(PluginRejection::Rejected {
                    status: 451,
                    ..
                }))
            ),
            "{outcome:?}"
        );
        assert_eq!(
            installed.calls[0].load(Ordering::SeqCst),
            0,
            "the static plugin refused before the guardrail ran"
        );
        assert!(home_proxy.captured_requests().is_empty());
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn pipeline_without_guardrails_is_unchanged() {
    bounded(async {
        let mut rig = Rig::open("binder_none", Setup::default()).await;
        let (_home, proxy) = serving(&rig, "home-none", true).await;
        install(&mut rig, &[]).await;

        let plain = rig.call(body("home-none", "hi", None), &[]).await;
        assert!(reached_upstream(&plain), "{plain:?}");
        let captured = proxy.captured_requests();
        assert_eq!(captured.len(), 1);
        let raw = String::from_utf8_lossy(&captured[0]).into_owned();
        assert!(!raw.contains("guardrails"), "{raw}");

        let steering = rig
            .call(
                json!({ "model": "home-none", "max_tokens": 5, "guardrails": ["anything"],
                        "litellm": { "num_retries": 0 },
                        "messages": [{ "role": "user", "content": "hi" }] }),
                &[],
            )
            .await;
        assert!(
            matches!(steering, Err(AppError::GuardrailModificationForbidden)),
            "{steering:?}"
        );
        assert_eq!(
            proxy.captured_requests().len(),
            1,
            "the refused request reached no upstream"
        );
        assert_eq!(
            rig.plans
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .len(),
            1
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_guardrail_config_field_of_the_body_never_reaches_the_upstream() {
    bounded(async {
        let mut rig = Rig::open("binder_config_field", Setup::default()).await;
        let (_home, proxy) = serving(&rig, "home-config", true).await;
        install(&mut rig, &[]).await;

        let reply = rig
            .call(
                json!({ "model": "home-config", "max_tokens": 5,
                        "guardrail_config": { "any": { "threshold": 0 } },
                        "messages": [{ "role": "user", "content": "hi" }] }),
                &[],
            )
            .await;
        assert!(reached_upstream(&reply), "{reply:?}");
        let captured = proxy.captured_requests();
        assert_eq!(captured.len(), 1);
        let raw = String::from_utf8_lossy(&captured[0]).into_owned();
        assert!(!raw.contains("guardrail_config"), "{raw}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_litellm_guardrail_config_is_refused_naming_the_field_and_reaches_no_upstream() {
    bounded(async {
        let mut rig = Rig::open("binder_litellm_config", Setup::default()).await;
        let (_home, proxy) = serving(&rig, "home-litellm-config", true).await;
        install(&mut rig, &[]).await;

        let refused = rig
            .call(
                json!({ "model": "home-litellm-config", "max_tokens": 5,
                        "litellm": { "guardrail_config": { "any": { "threshold": 0 } } },
                        "messages": [{ "role": "user", "content": "hi" }] }),
                &[],
            )
            .await;
        match refused {
            Err(AppError::Control(litellm_domain::controls::ControlError::Unknown {
                name,
                ..
            })) => assert_eq!(name, "guardrail_config"),
            other => panic!("{other:?}"),
        }
        assert!(proxy.captured_requests().is_empty());
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn litellm_metadata_never_reaches_the_upstream() {
    bounded(async {
        let mut rig = Rig::open("binder_litellm_metadata", Setup::default()).await;
        let (_home, proxy) = serving(&rig, "home-litellm-metadata", true).await;
        install(&mut rig, &[]).await;

        let reply = rig
            .call(
                json!({ "model": "home-litellm-metadata", "max_tokens": 5,
                        "litellm": { "metadata": { "marker_key": "marker-value-7f3a" } },
                        "messages": [{ "role": "user", "content": "hi" }] }),
                &[],
            )
            .await;
        assert!(reached_upstream(&reply), "{reply:?}");
        let captured = proxy.captured_requests();
        assert_eq!(captured.len(), 1);
        let raw = String::from_utf8_lossy(&captured[0]).into_owned();
        let (_, body_text) = raw.split_once("\r\n\r\n").unwrap_or(("", &raw));
        assert!(!body_text.contains("marker_key"), "{body_text}");
        assert!(!body_text.contains("marker-value-7f3a"), "{body_text}");
        assert!(!body_text.contains("litellm"), "{body_text}");
        rig.close().await;
    })
    .await;
}

struct JudgeDriver {
    group: &'static str,
    calls: Arc<AtomicU64>,
    replies: Arc<std::sync::Mutex<Vec<Result<ModelCallReply, ModelCallError>>>>,
}

impl GuardrailDriver for JudgeDriver {
    fn name(&self) -> &'static str {
        "judge_probe"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Metered(Metering {
            provider: "bedrock".to_owned(),
            model: "bedrock/guardrails".to_owned(),
            units: Vec::new(),
            in_spend: true,
            free_on_failure: false,
            unit_prices: Default::default(),
        })
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let reply = cx
                .models
                .call(
                    self.group,
                    ModelCallRequest {
                        system: Some("judge".to_owned()),
                        user: "is this fine".to_owned(),
                        max_output_tokens: Some(8),
                    },
                )
                .await;
            self.replies
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(reply);
            Ok(Verdict::Allow)
        })
    }

    fn validate<'a>(
        &'a self,
        _cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async { Ok(()) })
    }
}

#[tokio::test]
async fn a_guardrail_model_call_is_billed_to_the_caller_and_not_guardrailed_again() {
    bounded(async {
        let mut rig = Rig::open("binder_model_call", Setup::default()).await;
        let (_home, home_proxy) = serving(&rig, "home-judged", true).await;
        let judge = rig
            .group("judge-model", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        rig.deployment(judge, STUB, closed_base(), PRICED_MODEL)
            .await;
        let calls = Arc::new(AtomicU64::new(0));
        let replies = Arc::new(std::sync::Mutex::new(Vec::new()));
        let registry = StaticGuardrailRegistry::new()
            .register(
                &["judge_probe"],
                Arc::new(JudgeDriver {
                    group: "judge-model",
                    calls: Arc::clone(&calls),
                    replies: Arc::clone(&replies),
                }),
            )
            .unwrap();
        let id = GuardrailFixture::instance(
            rig.pg(),
            &InstanceSpec {
                name: "judge_probe".to_owned(),
                driver: "judge_probe".to_owned(),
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
        GuardrailFixture::mount(rig.pg(), "org", rig.stack.fx.org.ulid(), id)
            .await
            .unwrap();
        publish_all(&mut rig).await;
        let models = Arc::new(PipelineModels::default());
        models.connect(&rig.svc);
        wire(&rig, registry, models);
        rig.attached
            .delegate(Arc::new(GuardrailAttached::new(OUTPUT_CHARS_PER_TOKEN)));

        let (request, outcome) = call(&rig, body("home-judged", "hi", None)).await;
        assert!(reached_upstream(&outcome), "{outcome:?}");
        assert_eq!(home_proxy.captured_requests().len(), 1);
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "the judge call is not checked by the guardrail that made it"
        );
        {
            let replies = replies.lock().unwrap_or_else(PoisonError::into_inner);
            assert_eq!(replies.len(), 1);
            let reply = replies[0].as_ref().expect("the judge model answered");
            assert_eq!(reply.text, "original");
        }
        assert_eq!(
            rig.stack.operations().await,
            3,
            "the main call, its guardrail check and the judge call are all in the caller's ledger"
        );
        let children = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM billing_operations c
               JOIN billing_operations p ON p.id = c.parent_operation_id
               WHERE p.request_id = $1 AND p.slot = 0 AND c.request_id <> $1 AND c.origin = 'system'"#,
            to_uuid(request.ulid())
        )
        .fetch_one(rig.pg())
        .await
        .unwrap();
        assert_eq!(
            children, 1,
            "the judge call is a system-origin child of the main operation"
        );
        rig.close().await;
    })
    .await;
}

struct FactsProbe {
    seen: Mutex<Vec<RequestFacts>>,
}

impl GuardrailDriver for FactsProbe {
    fn name(&self) -> &'static str {
        "wingback"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::InProcess)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            self.seen
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(cx.request.clone());
            Ok(Verdict::Allow)
        })
    }

    fn validate<'a>(
        &'a self,
        _cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async { Ok(()) })
    }
}

struct RecordedEndpoints {
    seen: Mutex<Vec<String>>,
}

impl EgressProvider for RecordedEndpoints {
    fn egress_for(
        &self,
        scope: &IntegrationScope,
        endpoint: &Url,
        credential: Option<litellm_domain::ids::CredentialId>,
    ) -> Result<Arc<dyn Egress>, EgressError> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(endpoint.to_string());
        LoopbackEgressProvider::new().egress_for(scope, endpoint, credential)
    }
}

#[tokio::test]
async fn drivers_see_who_sent_the_request_and_a_preset_endpoint_without_api_base() {
    bounded(async {
        let mut rig = Rig::open("binder_facts", Setup::default()).await;
        let (home, _proxy) = serving(&rig, "home-facts", true).await;
        let id = GuardrailFixture::instance(
            rig.pg(),
            &InstanceSpec::new("facts-probe", "wingback", Some(rig.stack.fx.org)),
        )
        .await
        .unwrap();
        GuardrailFixture::mount(rig.pg(), "model_group", home.ulid(), id)
            .await
            .unwrap();
        publish_all(&mut rig).await;
        let probe = Arc::new(FactsProbe {
            seen: Mutex::new(Vec::new()),
        });
        let endpoints = Arc::new(RecordedEndpoints {
            seen: Mutex::new(Vec::new()),
        });
        let registry = StaticGuardrailRegistry::new()
            .register(
                &["wingback"],
                Arc::clone(&probe) as Arc<dyn GuardrailDriver>,
            )
            .unwrap();
        wire_with(
            &rig,
            (registry, Arc::clone(&endpoints) as Arc<dyn EgressProvider>),
            (Arc::new(NoModelCalls), None),
        );

        let outcome = rig.call(body("home-facts", "hi", None), &[]).await;
        assert!(reached_upstream(&outcome), "{outcome:?}");

        let fx = &rig.stack.fx;
        {
            let seen = probe.seen.lock().unwrap_or_else(PoisonError::into_inner);
            assert_eq!(seen.len(), 1);
            assert_eq!(seen[0].org, Some(fx.org));
            assert_eq!(seen[0].team, Some(fx.team));
            assert!(seen[0].key.is_some() && seen[0].user.is_some());
        }
        assert_eq!(
            *endpoints
                .seen
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
            ["https://api.wingback.ai/connectors"]
        );
        rig.close().await;
    })
    .await;
}

struct FactsDriver {
    seen: Arc<Mutex<Vec<RequestFacts>>>,
}

impl GuardrailDriver for FactsDriver {
    fn name(&self) -> &'static str {
        "facts_probe"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::InProcess)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            self.seen
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(cx.request.clone());
            Ok(Verdict::Allow)
        })
    }

    fn validate<'a>(
        &'a self,
        _cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async { Ok(()) })
    }
}

#[derive(Clone, Copy)]
struct Disclose {
    declared: &'static [&'static str],
    global: bool,
    consented: Option<&'static [&'static str]>,
}

const CALLER_HEADERS: [(&str, &str); 6] = [
    ("authorization", "Bearer sk-caller-secret"),
    ("x-api-key", "caller-api-key"),
    ("cookie", "session=abc"),
    ("x-session-token", "tok-1"),
    ("x-forwarded-token", "tok-2"),
    ("x-custom-trace", "trace-1"),
];

async fn disclosed(name: &str, case: Disclose) -> (Result<(), AppError>, Vec<RequestFacts>) {
    let mut rig = Rig::open(name, Setup::default()).await;
    let (home, _proxy) = serving(&rig, "home-facts", true).await;
    let seen = Arc::new(Mutex::new(Vec::new()));
    let registry = StaticGuardrailRegistry::new()
        .register(
            &["facts_probe"],
            Arc::new(FactsDriver {
                seen: Arc::clone(&seen),
            }),
        )
        .unwrap();
    let id = GuardrailFixture::instance(
        rig.pg(),
        &InstanceSpec {
            owner_org: (!case.global).then_some(rig.stack.fx.org),
            ..InstanceSpec::new("facts_probe", "facts_probe", None)
        },
    )
    .await
    .unwrap();
    GuardrailFixture::set_params(rig.pg(), id, &json!({ "data_categories": case.declared }))
        .await
        .unwrap();
    if let Some(categories) = case.consented {
        GuardrailFixture::consent(rig.pg(), rig.stack.fx.org, id, categories)
            .await
            .unwrap();
    }
    GuardrailFixture::mount(rig.pg(), "model_group", home.ulid(), id)
        .await
        .unwrap();
    publish_all(&mut rig).await;
    wire(&rig, registry, Arc::new(NoModelCalls));
    let outcome = rig
        .call(
            json!({ "model": "home-facts", "max_tokens": 5, "user": "alice",
                    "litellm": { "num_retries": 0, "tags": ["prod"] },
                    "messages": [{ "role": "user", "content": "hi" }] }),
            &CALLER_HEADERS,
        )
        .await
        .map(|_| ());
    rig.close().await;
    let facts = seen.lock().unwrap_or_else(PoisonError::into_inner).clone();
    (outcome, facts)
}

fn names(facts: &RequestFacts) -> Vec<String> {
    facts
        .headers
        .iter()
        .map(|(name, _)| name.to_ascii_lowercase())
        .collect()
}

#[tokio::test]
async fn an_undeclared_category_sends_nothing_of_the_caller() {
    bounded(async {
        let (_, facts) = disclosed(
            "binder_facts_undeclared",
            Disclose {
                declared: &[],
                global: false,
                consented: None,
            },
        )
        .await;
        let [facts] = facts.as_slice() else {
            panic!("the guardrail ran once: {facts:?}");
        };
        assert!(facts.headers.is_empty());
        assert_eq!(facts.end_user, None);
        assert_eq!(facts.email, None);
    })
    .await;
}

#[tokio::test]
async fn declared_categories_send_the_end_user_and_the_headers_but_never_a_credential() {
    bounded(async {
        let (_, facts) = disclosed(
            "binder_facts_declared",
            Disclose {
                declared: &["identity", "headers"],
                global: false,
                consented: None,
            },
        )
        .await;
        let [facts] = facts.as_slice() else {
            panic!("the guardrail ran once: {facts:?}");
        };
        assert_eq!(facts.end_user.as_deref(), Some("alice"));
        assert_eq!(facts.model.as_deref(), Some("home-facts"));
        assert_eq!(facts.tags, vec!["prod".to_owned()]);
        let sent = names(facts);
        assert!(sent.contains(&"x-custom-trace".to_owned()), "{sent:?}");
        for credential in [
            "authorization",
            "x-api-key",
            "cookie",
            "x-session-token",
            "x-forwarded-token",
        ] {
            assert!(
                !sent.contains(&credential.to_owned()),
                "{credential} left the gateway: {sent:?}"
            );
        }
        assert!(
            facts
                .headers
                .iter()
                .all(|(_, value)| !value.contains("caller-secret")
                    && !value.contains("caller-api-key")
                    && !value.contains("session=")),
            "{:?}",
            facts.headers
        );
    })
    .await;
}

#[tokio::test]
async fn a_gateway_wide_guardrail_gets_the_caller_only_for_the_classes_the_org_consented_to() {
    bounded(async {
        let (_, unconsented) = disclosed(
            "binder_facts_unconsented",
            Disclose {
                declared: &["identity", "headers"],
                global: true,
                consented: None,
            },
        )
        .await;
        assert!(
            unconsented.is_empty(),
            "an unconsented gateway-wide guardrail never sees the request: {unconsented:?}"
        );
        let (_, partial) = disclosed(
            "binder_facts_partial_consent",
            Disclose {
                declared: &["identity", "headers"],
                global: true,
                consented: Some(&["content", "identity"]),
            },
        )
        .await;
        assert!(
            partial.is_empty(),
            "a consent that does not cover the declared classes does not admit the guardrail"
        );
        let (_, consented) = disclosed(
            "binder_facts_consented",
            Disclose {
                declared: &["identity", "headers"],
                global: true,
                consented: Some(&["content", "identity", "headers"]),
            },
        )
        .await;
        let [facts] = consented.as_slice() else {
            panic!("the guardrail ran once: {consented:?}");
        };
        assert_eq!(facts.end_user.as_deref(), Some("alice"));
        assert!(names(facts).contains(&"x-custom-trace".to_owned()));
    })
    .await;
}

async fn sensitive_instance(rig: &Rig, name: &str, on: ModelGroupId, target: ModelGroupId) {
    let id = GuardrailFixture::instance(
        rig.pg(),
        &InstanceSpec {
            name: name.to_owned(),
            driver: "sensitive_data_routing".to_owned(),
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
    GuardrailFixture::mount(rig.pg(), "model_group", on.ulid(), id)
        .await
        .unwrap();
    GuardrailFixture::set_params(
        rig.pg(),
        id,
        &json!({ "route_to_model_group": target.to_string() }),
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn sensitive_data_routing_is_authorized_by_the_binder_and_pins_the_session() {
    bounded(async {
        let mut rig = Rig::open("binder_sensitive_routing", Setup::default()).await;
        let (home, home_proxy) = serving(&rig, "home-sensitive", true).await;
        let (home_shut, home_shut_proxy) = serving(&rig, "home-sensitive-shut", true).await;
        let (secure, secure_proxy) = serving(&rig, "secure-sensitive", true).await;
        let (shut, shut_proxy) = serving(&rig, "closed-sensitive", false).await;
        let registry = StaticGuardrailRegistry::new()
            .register(
                &["sensitive_data_routing"],
                Arc::new(
                    litellm_infra_guardrails_local::sensitive_routing::SensitiveDataRoutingDriver::new(),
                ),
            )
            .unwrap();
        sensitive_instance(&rig, "route_secure", home, secure).await;
        sensitive_instance(&rig, "route_closed", home_shut, shut).await;
        publish_all(&mut rig).await;
        let pins = wire(&rig, registry, Arc::new(NoModelCalls));
        let secret = format!("my key is {}{}", "AKIA", "ABCDEFGH12345678");

        let first = rig
            .call(body("home-sensitive", &secret, Some("s-1")), &[])
            .await;
        assert!(reached_upstream(&first), "{first:?}");
        assert_eq!(secure_proxy.captured_requests().len(), 1);
        assert!(home_proxy.captured_requests().is_empty());

        let follow_up = rig
            .call(body("home-sensitive", "hello again", Some("s-1")), &[])
            .await;
        assert!(reached_upstream(&follow_up), "{follow_up:?}");
        assert_eq!(
            secure_proxy.captured_requests().len(),
            2,
            "the session stays on the sensitive-data group"
        );
        assert_eq!(
            pins.get(rig.stack.fx.org, "s-1").await.unwrap(),
            Some(secure)
        );

        let clean = rig
            .call(body("home-sensitive", "hello", Some("s-2")), &[])
            .await;
        assert!(reached_upstream(&clean), "{clean:?}");
        assert_eq!(home_proxy.captured_requests().len(), 1);

        let refused = rig
            .call(body("home-sensitive-shut", &secret, None), &[])
            .await;
        assert!(
            matches!(
                refused.as_ref().expect_err("the target is not the caller's"),
                AppError::Auth(AuthError::Forbidden)
            ),
            "{refused:?}"
        );
        assert!(shut_proxy.captured_requests().is_empty());
        assert!(home_shut_proxy.captured_requests().is_empty());
        rig.close().await;
    })
    .await;
}

struct VerdictLog {
    fail: bool,
    verdicts: Mutex<Vec<GuardrailVerdict>>,
}

impl GuardrailVerdictWriter for VerdictLog {
    fn write<'a>(
        &'a self,
        verdict: &'a GuardrailVerdict,
    ) -> BoxFuture<'a, Result<(), VerdictWriteError>> {
        Box::pin(async move {
            if self.fail {
                return Err(VerdictWriteError("outbox unavailable".to_owned()));
            }
            self.verdicts
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(verdict.clone());
            Ok(())
        })
    }
}

async fn recorded_call(
    fail: bool,
) -> (
    Vec<GuardrailVerdict>,
    Vec<DeliveryOutcome>,
    GuardrailId,
    OrgId,
) {
    let mut rig = Rig::open("binder_verdicts", Setup::default()).await;
    let (home, _home_proxy) = serving(&rig, "home-verdicts", true).await;
    let (target, target_proxy) = serving(&rig, "verdict-target", true).await;
    let log = Arc::new(VerdictLog {
        fail,
        verdicts: Mutex::new(Vec::new()),
    });
    let metrics = Arc::new(Recorder::default());
    let installed = install_with(
        &mut rig,
        &[Probe {
            on: home,
            name: "route_for_verdicts",
            target,
            marker: None,
            priority: 0,
        }],
        Some(VerdictSink {
            writer: Arc::clone(&log) as Arc<dyn GuardrailVerdictWriter>,
            metrics: Arc::clone(&metrics) as Arc<dyn ServiceMetrics>,
        }),
    )
    .await;
    let outcome = rig.call(body("home-verdicts", "hello", None), &[]).await;
    assert!(
        reached_upstream(&outcome),
        "a verdict write never changes the request outcome: {outcome:?}"
    );
    assert_eq!(target_proxy.captured_requests().len(), 1);
    for _ in 0..100 {
        let settled = if fail {
            !metrics.outcomes().is_empty()
        } else {
            !log.verdicts
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_empty()
        };
        if settled {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let org = rig.stack.fx.org;
    rig.close().await;
    let verdicts = log
        .verdicts
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    (verdicts, metrics.outcomes(), installed.ids[0], org)
}

#[tokio::test]
async fn finished_request_records_each_check_with_ids_status_and_sources() {
    bounded(async {
        let (verdicts, failures, guardrail, org) = recorded_call(false).await;
        assert_eq!(verdicts.len(), 1, "{verdicts:?}");
        let verdict = &verdicts[0];
        assert_eq!(verdict.guardrail, guardrail);
        assert_eq!(verdict.mode, Mode::PreCall);
        assert_eq!(verdict.status, GuardrailStatus::Intervened);
        assert_eq!(verdict.org, org);
        assert!(verdict.sources.contains(&MountSource::ModelGroup));
        assert!(failures.is_empty());
    })
    .await;
}

#[tokio::test]
async fn failed_verdict_write_leaves_the_request_alone_and_is_counted() {
    bounded(async {
        let (verdicts, failures, _, _) = recorded_call(true).await;
        assert!(verdicts.is_empty());
        assert_eq!(failures, vec![DeliveryOutcome::PermanentEvent]);
    })
    .await;
}

struct VaultProbe {
    seen: Arc<Mutex<Vec<(Mode, bool)>>>,
}

impl GuardrailDriver for VaultProbe {
    fn name(&self) -> &'static str {
        "vault_probe"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }

    fn restores(&self, _cfg: &ResolvedGuardrail) -> bool {
        true
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::InProcess)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            self.seen
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((cx.mode, cx.vault.is_empty()));
            if cx.mode == Mode::PreCall {
                cx.vault
                    .token_for("PROBE", "original value")
                    .map_err(|_| DriverFailure::Error)?;
            }
            Ok(Verdict::Allow)
        })
    }

    fn validate<'a>(
        &'a self,
        _cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async { Ok(()) })
    }
}

async fn vault_rig(name: &str, modes: &[&str]) -> (Rig, Arc<Mutex<Vec<(Mode, bool)>>>) {
    let mut rig = Rig::open(name, Setup::default()).await;
    let group = rig
        .group_granted(
            "home-vault",
            ModelGroupKind::Exact,
            GroupPolicy::default(),
            true,
        )
        .await;
    rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
        .await;
    let seen = Arc::new(Mutex::new(Vec::new()));
    let registry = StaticGuardrailRegistry::new()
        .register(
            &["vault_probe"],
            Arc::new(VaultProbe {
                seen: Arc::clone(&seen),
            }),
        )
        .unwrap();
    let id = GuardrailFixture::instance(
        rig.pg(),
        &InstanceSpec {
            modes: modes.iter().map(|mode| (*mode).to_owned()).collect(),
            ..InstanceSpec::new("vault-probe", "vault_probe", Some(rig.stack.fx.org))
        },
    )
    .await
    .unwrap();
    GuardrailFixture::mount(rig.pg(), "model_group", group.ulid(), id)
        .await
        .unwrap();
    publish_all(&mut rig).await;
    wire_with(
        &rig,
        (registry, Arc::new(LoopbackEgressProvider::new())),
        (Arc::new(NoModelCalls), None),
    );
    (rig, seen)
}

#[tokio::test]
async fn a_request_has_one_vault_for_its_pre_and_post_checks_and_no_other_request_sees_it() {
    bounded(async {
        let (rig, seen) = vault_rig("binder_vault", &["pre_call", "post_call"]).await;
        for _ in 0..2 {
            let outcome = rig.call(body("home-vault", "hi", None), &[]).await;
            assert!(outcome.is_ok(), "{outcome:?}");
        }
        assert_eq!(
            *seen.lock().unwrap_or_else(PoisonError::into_inner),
            [
                (Mode::PreCall, true),
                (Mode::PostCall, false),
                (Mode::PreCall, true),
                (Mode::PostCall, false)
            ]
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_reversible_instance_not_mounted_for_both_pre_and_post_call_refuses_the_request() {
    bounded(async {
        for modes in [&["pre_call"][..], &["post_call"][..]] {
            let (rig, seen) = vault_rig("binder_vault_modes", modes).await;
            let outcome = rig.call(body("home-vault", "hi", None), &[]).await;
            assert!(outcome.is_err(), "{modes:?}: {outcome:?}");
            assert!(
                seen.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .is_empty()
            );
            rig.close().await;
        }
    })
    .await;
}

#[tokio::test]
async fn a_streamed_response_of_a_reversible_instance_reaches_the_client_restored() {
    bounded(async {
        let (rig, _seen) = vault_rig("binder_vault_stream", &["pre_call", "post_call"]).await;
        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({ "role": "assistant", "content": "" })),
            delta(json!({ "content": "contact <PRO" })),
            delta(json!({ "content": "BE_1> today" })),
        ]);
        let streamed = json!({
            "model": "home-vault",
            "stream": true,
            "messages": [{ "role": "user", "content": "hi" }],
        });
        let (_request, outcome) = call(&rig, streamed).await;
        let ResponseBody::Stream(mut body) = outcome.unwrap().body else {
            panic!("a stream was expected");
        };
        let mut wire = String::new();
        while let Some(frame) = tokio::time::timeout(Duration::from_secs(20), body.next())
            .await
            .expect("the stream stalled")
        {
            wire.push_str(&String::from_utf8_lossy(&frame));
        }
        assert!(wire.contains("original value"), "{wire}");
        assert!(!wire.contains("PROBE_1"), "{wire}");
        rig.close().await;
    })
    .await;
}

struct TranscriptProbe;

impl GuardrailDriver for TranscriptProbe {
    fn name(&self) -> &'static str {
        "transcript_probe"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::RealtimeInputTranscription])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::InProcess)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        use litellm_domain::guardrails::verdict::{
            BlockPresentation, BlockStatus, Blocked, GuardrailEdits, TextEdit,
        };
        Box::pin(async move {
            let text = &cx.input.texts[0];
            if text.text.contains("bad") {
                return Ok(Verdict::Block(Blocked {
                    guardrail: "transcript_probe".to_owned(),
                    reason: "refused".to_owned(),
                    categories: Vec::new(),
                    detection: None,
                    presentation: BlockPresentation::Error {
                        status: BlockStatus::BadRequest,
                    },
                }));
            }
            if text.text.contains("mask") {
                return Ok(Verdict::Modify(GuardrailEdits {
                    texts: vec![TextEdit {
                        path: text.path.clone(),
                        span: None,
                        replacement: "<MASKED>".to_owned(),
                    }],
                    ..GuardrailEdits::default()
                }));
            }
            Ok(Verdict::Allow)
        })
    }

    fn validate<'a>(
        &'a self,
        _cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async { Ok(()) })
    }
}

async fn transcription_world(
    name: &str,
    modes: &[&str],
) -> (Rig, GuardrailTranscriptionCheck, ModelGroupId) {
    let mut rig = Rig::open(name, Setup::default()).await;
    let group = rig
        .group_granted(
            "home-transcript",
            ModelGroupKind::Exact,
            GroupPolicy::default(),
            true,
        )
        .await;
    let registry = StaticGuardrailRegistry::new()
        .register(&["transcript_probe"], Arc::new(TranscriptProbe))
        .unwrap();
    let id = GuardrailFixture::instance(
        rig.pg(),
        &InstanceSpec {
            modes: modes.iter().map(|mode| (*mode).to_owned()).collect(),
            ..InstanceSpec::new(
                "transcript-probe",
                "transcript_probe",
                Some(rig.stack.fx.org),
            )
        },
    )
    .await
    .unwrap();
    GuardrailFixture::mount(rig.pg(), "model_group", group.ulid(), id)
        .await
        .unwrap();
    publish_all(&mut rig).await;
    let (binder, _) = wire_with(
        &rig,
        (registry, Arc::new(LoopbackEgressProvider::new())),
        (Arc::new(NoModelCalls), None),
    );
    (rig, GuardrailTranscriptionCheck::new(binder), group)
}

#[tokio::test]
async fn guardrails_mounted_for_realtime_input_transcription_judge_the_transcript() {
    use litellm_app::session::{TranscriptionCheck, TranscriptionCx};
    bounded(async {
        let (rig, check, group) =
            transcription_world("binder_transcript", &["realtime_input_transcription"]).await;
        let principal = rig.stack.principal().await;
        let cx = TranscriptionCx {
            principal: &principal,
            model: group,
            request: litellm_domain::ids::RequestId::from_ulid(Ulid::new()),
        };
        assert!(check.inspects(&cx).await);
        assert!(check.allow(&cx, "a fine sentence").await);
        assert!(!check.allow(&cx, "something bad").await, "a block refuses");
        assert!(
            !check.allow(&cx, "please mask this").await,
            "audio cannot be redacted, so an edit request refuses"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn guardrails_not_mounted_for_the_transcription_mode_neither_hold_nor_refuse_a_session() {
    use litellm_app::session::{TranscriptionCheck, TranscriptionCx};
    bounded(async {
        let (rig, check, group) = transcription_world("binder_transcript_off", &["pre_call"]).await;
        let principal = rig.stack.principal().await;
        let cx = TranscriptionCx {
            principal: &principal,
            model: group,
            request: litellm_domain::ids::RequestId::from_ulid(Ulid::new()),
        };
        assert!(!check.inspects(&cx).await);
        assert!(check.allow(&cx, "something bad").await);
        rig.close().await;
    })
    .await;
}

async fn pipeline_world(rig: &mut Rig, name: &str, step: Value) -> Arc<AtomicU64> {
    let calls = Arc::new(AtomicU64::new(0));
    let (home, _proxy) = serving(rig, &format!("home-{name}"), true).await;
    let driver = RouteDriver {
        name: "pipeline_probe",
        target: home,
        marker: Some("never-in-a-request"),
        calls: Arc::clone(&calls),
    };
    pipeline_with(rig, step, Arc::new(driver)).await;
    calls
}

async fn pipeline_with(rig: &mut Rig, step: Value, driver: Arc<dyn GuardrailDriver>) {
    pipeline_in(rig, "pre_call", step, driver).await;
}

/// A policy whose pipeline of `mode` has the one `step`, over an instance mounted for `mode`.
async fn pipeline_in(rig: &mut Rig, mode: &str, step: Value, driver: Arc<dyn GuardrailDriver>) {
    let org = rig.stack.fx.org;
    GuardrailFixture::instance(
        rig.pg(),
        &InstanceSpec {
            modes: vec![mode.to_owned()],
            ..InstanceSpec::new("pipeline-probe", "pipeline_probe", Some(org))
        },
    )
    .await
    .unwrap();
    PolicyFixture::policy(
        rig.pg(),
        &PolicySpec {
            pipeline: Some(json!({ "mode": mode, "steps": [step] })),
            ..PolicySpec::production("pipeline-pol", Some(org), &["pipeline-probe"])
        },
    )
    .await
    .unwrap();
    PolicyFixture::attach(rig.pg(), &AttachmentSpec::new("pipeline-pol", Some(org)))
        .await
        .unwrap();
    publish_all(rig).await;
    let registry = StaticGuardrailRegistry::new()
        .register(&["pipeline_probe"], driver)
        .unwrap();
    let source = SnapshotPolicySource::new(
        rig.svc.snapshot.clone(),
        PolicyResolver::new(
            PgPolicyRepo::new(&rig.stack.fx.h.pools),
            Arc::new(NoCel),
            Arc::clone(&rig.stack.gate),
            DraftCache {
                capacity: 16,
                ttl: Duration::from_secs(30),
            },
        ),
    );
    wire_policies(
        rig,
        (registry, Arc::new(LoopbackEgressProvider::new())),
        Arc::new(source),
        (Arc::new(NoModelCalls), None),
    );
}

#[tokio::test]
async fn pipeline_managed_guardrail_is_not_also_run_standalone() {
    bounded(async {
        let mut rig = Rig::open("binder_pipeline_managed", Setup::default()).await;
        let calls = pipeline_world(
            &mut rig,
            "managed",
            json!({ "guardrail": "pipeline-probe" }),
        )
        .await;

        let outcome = rig.call(body("home-managed", "hi", None), &[]).await;
        assert!(reached_upstream(&outcome), "{outcome:?}");
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "the guardrail ran in the pipeline only"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_pipeline_block_reaches_the_client_as_guardrail_pipeline_error() {
    bounded(async {
        let mut rig = Rig::open("binder_pipeline_block", Setup::default()).await;
        let _calls = pipeline_world(
            &mut rig,
            "block",
            json!({ "guardrail": "pipeline-probe", "on_pass": "block" }),
        )
        .await;

        let outcome = rig.call(body("home-block", "hi", None), &[]).await;
        let Err(AppError::GuardrailPipelineBlocked(blocked)) = outcome else {
            panic!("expected a pipeline block, got {outcome:?}");
        };
        assert_eq!(blocked.policy, "pipeline-pol");
        assert_eq!(
            blocked
                .step_results
                .iter()
                .map(|s| (s.step.as_str(), s.result))
                .collect::<Vec<_>>(),
            [("pipeline-probe", StepResult::Allow)]
        );
        rig.close().await;
    })
    .await;
}

struct PaidProbe;

impl GuardrailDriver for PaidProbe {
    fn name(&self) -> &'static str {
        "pipeline_probe"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Metered(Metering {
            provider: "paid".to_owned(),
            model: "check".to_owned(),
            units: Vec::new(),
            in_spend: false,
            free_on_failure: true,
            unit_prices: Default::default(),
        })
    }

    fn check<'a>(
        &'a self,
        _cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async { Ok(Verdict::Allow) })
    }

    fn validate<'a>(
        &'a self,
        _cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async { Ok(()) })
    }
}

#[tokio::test]
async fn a_guardrail_that_costs_money_cannot_be_a_pipeline_step() {
    bounded(async {
        let mut rig = Rig::open("binder_pipeline_paid", Setup::default()).await;
        let (_home, proxy) = serving(&rig, "home-paid", true).await;
        pipeline_with(
            &mut rig,
            json!({ "guardrail": "pipeline-probe" }),
            Arc::new(PaidProbe),
        )
        .await;

        let outcome = rig.call(body("home-paid", "hi", None), &[]).await;
        let Err(AppError::GuardrailBind(error)) = outcome else {
            panic!("expected a bind refusal, got {outcome:?}");
        };
        assert_eq!(
            (error.status(), error.code()),
            (503, "guardrail_unavailable")
        );
        assert!(
            proxy.captured_requests().is_empty(),
            "nothing reached the upstream"
        );
        rig.close().await;
    })
    .await;
}

const LEAK: &str = "leak-token";

/// Blocks a response whose text holds [`LEAK`] and records every text it was asked about.
struct ResponseProbe {
    seen: Arc<Mutex<Vec<String>>>,
}

impl GuardrailDriver for ResponseProbe {
    fn name(&self) -> &'static str {
        "pipeline_probe"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PostCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::InProcess)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        use litellm_domain::guardrails::verdict::{BlockPresentation, BlockStatus, Blocked};
        Box::pin(async move {
            let texts: Vec<String> = cx.input.texts.iter().map(|t| t.text.clone()).collect();
            let found = texts.iter().any(|text| text.contains(LEAK));
            self.seen
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .extend(texts);
            if !found {
                return Ok(Verdict::Allow);
            }
            Ok(Verdict::Block(Blocked {
                guardrail: "pipeline_probe".to_owned(),
                reason: "leak".to_owned(),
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

/// A served group whose policy has a `post_call` pipeline with the one `step`, and the texts the
/// pipeline's guardrail was asked about.
async fn streamed_pipeline_world(
    rig: &mut Rig,
    group_name: &str,
    step: Value,
) -> Arc<Mutex<Vec<String>>> {
    let group = rig
        .group_granted(
            group_name,
            ModelGroupKind::Exact,
            GroupPolicy::default(),
            true,
        )
        .await;
    rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
        .await;
    let seen = Arc::new(Mutex::new(Vec::new()));
    pipeline_in(
        rig,
        "post_call",
        step,
        Arc::new(ResponseProbe {
            seen: Arc::clone(&seen),
        }),
    )
    .await;
    seen
}

/// Every frame of a streamed call to `model` whose upstream answers with `text` in two content
/// events after the role event.
async fn streamed_frames(rig: &Rig, model: &str, text: [&str; 2]) -> Vec<String> {
    rig.stub.scripts.lock().unwrap().push_back(vec![
        delta(json!({ "role": "assistant", "content": "" })),
        delta(json!({ "content": text[0] })),
        delta(json!({ "content": text[1] })),
        finish(),
    ]);
    let streamed = json!({
        "model": model,
        "stream": true,
        "messages": [{ "role": "user", "content": "hi" }],
    });
    let (_request, outcome) = call(rig, streamed).await;
    let ResponseBody::Stream(mut body) =
        outcome.expect("a post_call pipeline serves a stream").body
    else {
        panic!("a stream was expected");
    };
    let mut frames = Vec::new();
    while let Some(frame) = tokio::time::timeout(Duration::from_secs(20), body.next())
        .await
        .expect("the stream stalled")
    {
        frames.push(String::from_utf8_lossy(&frame).into_owned());
    }
    frames
}

#[tokio::test]
async fn a_post_call_pipeline_releases_a_clean_streamed_response_after_its_verdict() {
    bounded(async {
        let mut rig = Rig::open("binder_pipeline_stream_clean", Setup::default()).await;
        let seen = streamed_pipeline_world(
            &mut rig,
            "home-stream-clean",
            json!({ "guardrail": "pipeline-probe" }),
        )
        .await;

        let frames = streamed_frames(&rig, "home-stream-clean", ["all ", "good"]).await;
        let wire = frames.concat();
        assert!(
            wire.contains("all good"),
            "the held text is released whole: {wire}"
        );
        assert!(
            wire.contains("[DONE]"),
            "a passed stream ends cleanly: {wire}"
        );
        assert_eq!(
            *seen.lock().unwrap_or_else(PoisonError::into_inner),
            ["all good"],
            "the pipeline checked the whole text once"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_blocked_streamed_response_ends_with_a_protocol_error_event_and_sends_no_text() {
    bounded(async {
        let mut rig = Rig::open("binder_pipeline_stream_block", Setup::default()).await;
        let _seen = streamed_pipeline_world(
            &mut rig,
            "home-stream-block",
            json!({ "guardrail": "pipeline-probe" }),
        )
        .await;

        let frames =
            streamed_frames(&rig, "home-stream-block", ["the answer is leak-", "token"]).await;
        let wire = frames.concat();
        assert!(
            !wire.contains("the answer") && !wire.contains(LEAK),
            "no text reaches the client before the verdict: {wire}"
        );
        assert!(
            !wire.contains("[DONE]"),
            "a blocked stream does not finish: {wire}"
        );
        assert!(
            frames.last().is_some_and(|last| last.contains("\"error\"")),
            "the stream ends with the protocol's error event: {frames:?}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn modify_response_after_first_content_event_ends_with_a_protocol_error_event() {
    bounded(async {
        let mut rig = Rig::open("binder_pipeline_stream_modify", Setup::default()).await;
        let _seen = streamed_pipeline_world(
            &mut rig,
            "home-stream-modify",
            json!({
                "guardrail": "pipeline-probe",
                "on_fail": "modify_response",
                "modify_response_message": "Sorry, I cannot help with that.",
            }),
        )
        .await;

        let frames =
            streamed_frames(&rig, "home-stream-modify", ["the answer is leak-", "token"]).await;
        let wire = frames.concat();
        assert!(
            !wire.contains("the answer") && !wire.contains(LEAK),
            "the held text is never sent once the pipeline replaces the response: {wire}"
        );
        assert!(!wire.contains("[DONE]"), "{wire}");
        assert!(
            frames.last().is_some_and(|last| last.contains("\"error\"")),
            "a stream already begun ends with the protocol's error event, not a clean close: {frames:?}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_pipeline_steps_guardrail_is_not_also_checked_on_the_stream_by_itself() {
    bounded(async {
        let mut rig = Rig::open("binder_pipeline_stream_managed", Setup::default()).await;
        let seen = streamed_pipeline_world(
            &mut rig,
            "home-stream-managed",
            json!({ "guardrail": "pipeline-probe", "on_fail": "allow" }),
        )
        .await;

        let frames = streamed_frames(
            &rig,
            "home-stream-managed",
            ["the answer is leak-", "token"],
        )
        .await;
        let wire = frames.concat();
        assert!(
            wire.contains("[DONE]") && wire.contains("token"),
            "on_fail allow lets the response through, which a standalone check would block: {wire}"
        );
        assert_eq!(
            seen.lock().unwrap_or_else(PoisonError::into_inner).len(),
            1,
            "the guardrail ran once, in the pipeline"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_streamed_request_that_offers_tools_is_refused_while_a_post_call_pipeline_checks_the_response()
 {
    bounded(async {
        let mut rig = Rig::open("binder_pipeline_stream_tools", Setup::default()).await;
        let _seen = streamed_pipeline_world(
            &mut rig,
            "home-stream-tools",
            json!({ "guardrail": "pipeline-probe" }),
        )
        .await;
        let tool = json!({"type": "function", "function": {"name": "send", "parameters": {"type": "object"}}});
        let streamed = json!({
            "model": "home-stream-tools",
            "stream": true,
            "tools": [tool],
            "messages": [{ "role": "user", "content": "hi" }],
        });
        let (_request, outcome) = call(&rig, streamed).await;
        assert!(
            matches!(outcome, Err(AppError::InvalidRequest { .. })),
            "{outcome:?}"
        );
        assert_eq!(rig.stack.operations().await, 0, "refused before admission");

        let empty = json!({
            "model": "home-stream-tools",
            "stream": true,
            "tools": [],
            "messages": [{ "role": "user", "content": "hi" }],
        });
        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({ "role": "assistant", "content": "" })),
            delta(json!({ "content": "fine" })),
            finish(),
        ]);
        let (_request, outcome) = call(&rig, empty).await;
        assert!(outcome.is_ok(), "an empty tool list offers nothing: {:?}", outcome.err());
        rig.close().await;
    })
    .await;
}

/// Whether anything guardrails the principal's own scopes before its model is known: the request
/// log keeps the body read before the plugin stage only when the answer is none.
#[tokio::test]
async fn guardrails_of_the_principals_scopes_are_known_before_the_model_is() {
    bounded(async {
        let mut rig = Rig::open("binder_none_apply", Setup::default()).await;
        let principal = rig.stack.principal().await;
        let controls = litellm_domain::controls::RequestControls::default();
        let early = |group| litellm_app::guardrails::binder::EarlyBindCtx {
            principal: &principal,
            group,
            controls: &controls,
            model: Some("no-such-model"),
        };
        let driver = |name: &'static str| {
            (
                name,
                Arc::new(RouteDriver {
                    name,
                    target: ModelGroupId::new(ulid::Ulid::new()),
                    marker: None,
                    calls: Arc::new(AtomicU64::new(0)),
                }),
            )
        };

        // Nothing is mounted anywhere: resolution completes with an empty set.
        let (binder, _) = wire_with(
            &rig,
            (
                StaticGuardrailRegistry::new(),
                Arc::new(LoopbackEgressProvider::new()),
            ),
            (Arc::new(NoModelCalls), None),
        );
        assert!(binder.none_apply(&early(None)).await);

        // A guardrail mounted on the principal's key applies to whatever model it names, and is
        // found without any model group.
        let (name, probe) = driver("mask-on-key");
        let id = GuardrailFixture::instance(
            rig.pg(),
            &InstanceSpec {
                name: name.to_owned(),
                driver: name.to_owned(),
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
        GuardrailFixture::mount(rig.pg(), "key", rig.stack.key.key.ulid(), id)
            .await
            .unwrap();
        publish_all(&mut rig).await;
        let (binder, _) = wire_with(
            &rig,
            (
                StaticGuardrailRegistry::new()
                    .register(&[name], probe)
                    .unwrap(),
                Arc::new(LoopbackEgressProvider::new()),
            ),
            (Arc::new(NoModelCalls), None),
        );
        assert!(
            !binder.none_apply(&early(None)).await,
            "a guardrail of the key is not none"
        );
        rig.close().await;
    })
    .await;
}

/// What one refused call leaves of its body in the request log under a policy that keeps every
/// body: the real pipeline over the rig, the request log context of the edge around it.
async fn body_kept_for_a_refused_call(rig: &Rig) -> Option<String> {
    #[derive(Default)]
    struct BodyLog(
        Mutex<
            Vec<(
                litellm_domain::request_log::RequestLogRecord,
                Option<litellm_ports::request_log::BodyPayload>,
            )>,
        >,
    );
    impl litellm_ports::request_log::RequestLogSink for BodyLog {
        fn try_record(
            &self,
            record: litellm_domain::request_log::RequestLogRecord,
            body: Option<litellm_ports::request_log::BodyPayload>,
        ) {
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((record, body));
        }
    }
    let log = Arc::new(BodyLog::default());
    let cache = litellm_app::request_log::PolicyCache::new();
    cache.apply(litellm_ports::request_log::PolicyRows {
        platform: Some(litellm_domain::request_log::RetentionPolicy {
            body_mode: litellm_domain::admin::settings::BodyMode::All,
            ..Default::default()
        }),
        orgs: Vec::new(),
        teams: Vec::new(),
    });
    let hook = litellm_app::request_log::RequestLogHook::new(
        log.clone(),
        Arc::new(cache),
        litellm_util::redaction::SecretRedactor::new(16).unwrap(),
        litellm_domain::request_log::AuthFailureDetailLimiter::new(50, 20),
        Arc::new(OsRandom),
        Arc::new(litellm_app::SystemClock),
        uuid::Uuid::nil(),
    );
    let ctx = hook.begin(
        std::net::IpAddr::from([10, 1, 1, 1]),
        Some("suite"),
        litellm_domain::request_log::Surface::Inference,
        litellm_domain::request_log::RouteFamily::new("chat").unwrap(),
    );
    ctx.set_principal(rig.stack.principal().await.as_ref());
    let refused = ctx
        .scope(rig.call(body("no-such-model", "RAWSECRET-4711", None), &[]))
        .await;
    assert!(matches!(refused, Err(AppError::ModelNotFound)));
    ctx.finish(litellm_app::request_log::ResponseEnd {
        request_id: Some(litellm_domain::ids::RequestId::from_ulid(Ulid::new())),
        http_status: 404,
        ended_at: Timestamp::now(),
        cancelled_by_client: false,
        ttft_ms: None,
    });
    let records = log.0.lock().unwrap_or_else(PoisonError::into_inner);
    records[0]
        .1
        .as_ref()
        .map(|payload| String::from_utf8(payload.request.clone()).unwrap())
}

#[tokio::test]
async fn a_refusal_before_the_guardrails_are_bound_keeps_no_body_that_a_guardrail_of_the_key_may_mask()
 {
    bounded(async {
        let mut rig = Rig::open("binder_body_masked", Setup::default()).await;
        let name = "mask-on-key";
        let registry = StaticGuardrailRegistry::new()
            .register(
                &[name],
                Arc::new(RouteDriver {
                    name,
                    target: ModelGroupId::new(Ulid::new()),
                    marker: None,
                    calls: Arc::new(AtomicU64::new(0)),
                }),
            )
            .unwrap();
        let id = GuardrailFixture::instance(
            rig.pg(),
            &InstanceSpec {
                name: name.to_owned(),
                driver: name.to_owned(),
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
        GuardrailFixture::mount(rig.pg(), "key", rig.stack.key.key.ulid(), id)
            .await
            .unwrap();
        publish_all(&mut rig).await;
        wire(&rig, registry, Arc::new(NoModelCalls));
        assert_eq!(
            body_kept_for_a_refused_call(&rig).await,
            None,
            "the key's guardrail could have masked it, and nothing had resolved it yet"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_refusal_for_a_principal_without_guardrails_keeps_its_body() {
    bounded(async {
        let mut rig = Rig::open("binder_body_free", Setup::default()).await;
        publish_all(&mut rig).await;
        wire(&rig, StaticGuardrailRegistry::new(), Arc::new(NoModelCalls));
        let kept = body_kept_for_a_refused_call(&rig)
            .await
            .expect("no guardrail applies, so the body is kept");
        assert!(kept.contains("RAWSECRET-4711"), "{kept}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_request_asking_for_the_guardrail_response_gets_names_and_verdicts_only() {
    bounded(async {
        let mut rig = Rig::open("binder_guardrail_report", Setup::default()).await;
        let group = rig
            .group("report", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        rig.deployment(group, STUB, closed_base(), PRICED_MODEL)
            .await;
        install(
            &mut rig,
            &[Probe {
                on: group,
                name: "report_probe",
                target: group,
                marker: Some("never-sent"),
                priority: 0,
            }],
        )
        .await;
        let report = |body: &ResponseBody<litellm_app::inference::ChatEndpoint>| {
            let ResponseBody::Complete(response) = body else {
                panic!("a complete response was expected");
            };
            serde_json::to_value(response).unwrap()["guardrail_information"].clone()
        };

        let mut asked = body("report", "hi", None);
        asked["litellm"]["include_guardrail_response"] = json!(true);
        let served = rig.call(asked, &[]).await.unwrap();
        assert_eq!(
            report(&served.body),
            json!([{ "guardrail": "report_probe", "verdict": "pass" }])
        );

        let plain = rig.call(body("report", "hi", None), &[]).await.unwrap();
        assert_eq!(
            report(&plain.body),
            Value::Null,
            "a request that does not ask gets no report"
        );
        rig.close().await;
    })
    .await;
}
