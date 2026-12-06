use std::collections::BTreeMap;
use std::io::Write;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_app::guardrails::runner::{
    GuardrailInstance, GuardrailRefusal, GuardrailRunner, RequestModels, RunCtx, RunOutcome,
};
use litellm_domain::alerting::{AlertType, Level};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::{
    DriverFailure, FailurePolicy, GuardrailStatus, GuardrailUnavailable, OnFail,
};
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, OnOversize, RequestFacts, ScanScope, TextPath, TextRef,
    UnscannableRef,
};
use litellm_domain::guardrails::mounts::{
    FrozenGuardrailSet, MountCandidate, MountCandidates, MountSource, ResolveOptions, resolve,
};
use litellm_domain::guardrails::stream::StreamScope;
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, GuardrailEdits, TextEdit, Verdict,
};
use litellm_domain::ids::{GuardrailId, ModelGroupId};
use litellm_domain::integrations::IntegrationScope;
use litellm_infra_guardrails_core::StaticGuardrailRegistry;
use litellm_ports::alerting::{AlertWriteError, OpsAlert, OpsAlertWriter};
use litellm_ports::clock::Clock;
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ModelCallError,
    ModelCallReply, ModelCallRequest, ModelCaller, ResolvedGuardrail, Unmetered,
};
use litellm_ports::integration::ConfigError;
use litellm_ports::telemetry::{
    AttemptOutcome, DeliveryOutcome, DeploymentLabel, RequestLabels, ServiceMetrics, ShapeLabel,
    StatusClass, Suppressed,
};
use litellm_test_suite::fake_guardrail_vendor::{
    Behavior, FakeGuardrailVendor, LoopbackEgressProvider, VendorEnvelopeDriver,
};
use litellm_test_suite::spans::set_thread_default;
use litellm_util::secret::SecretValue;
use serde_json::json;
use tracing_subscriber::fmt::MakeWriter;
use ulid::Ulid;

const VENDOR_KEY: &str = "vk-live-9f8e7d6c5b4a";
const PATH: &str = "/p";

fn gid(n: u64) -> GuardrailId {
    GuardrailId::new(Ulid::from_parts(n, u128::from(n)))
}

fn model() -> ModelGroupId {
    ModelGroupId::new(Ulid::from_parts(1, 1))
}

fn input(texts: &[&str]) -> GuardrailInput {
    GuardrailInput {
        direction: Direction::Request,
        texts: texts
            .iter()
            .enumerate()
            .map(|(i, text)| TextRef {
                path: TextPath::new(if i == 0 {
                    PATH.to_owned()
                } else {
                    format!("{PATH}{i}")
                }),
                text: (*text).to_owned(),
            })
            .collect(),
        images: Vec::new(),
        unscannable: Vec::new(),
        tools: Vec::new(),
        tool_calls: Vec::new(),
        structured_messages: None,
        mcp: None,
        model: model(),
        stream_holdback_chars: None,
    }
}

fn policy(
    on_unreachable: OnFail,
    on_error: OnFail,
    timeout: Duration,
    retries: u8,
) -> FailurePolicy {
    FailurePolicy::new(on_unreachable, on_error, timeout, retries).unwrap()
}

fn closed() -> FailurePolicy {
    FailurePolicy::default()
}

struct ManualClock(AtomicI64);

impl ManualClock {
    fn advance(&self, by: Duration) {
        self.0
            .fetch_add(i64::try_from(by.as_micros()).unwrap(), Ordering::SeqCst);
    }
}

impl Clock for ManualClock {
    fn now(&self) -> Timestamp {
        Timestamp::from_microsecond(self.0.load(Ordering::SeqCst)).unwrap()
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
    fn emit<'a>(&'a self, a: &'a OpsAlert) -> BoxFuture<'a, Result<(), AlertWriteError>> {
        Box::pin(async move {
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(a.clone());
            Ok(())
        })
    }
}

#[derive(Default)]
struct Recorder {
    statuses: Mutex<Vec<(&'static str, GuardrailStatus)>>,
    oversize: Mutex<Vec<&'static str>>,
}

impl Recorder {
    fn statuses(&self) -> Vec<(&'static str, GuardrailStatus)> {
        self.statuses
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn oversize(&self) -> usize {
        self.oversize
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }
}

impl ServiceMetrics for Recorder {
    fn guardrail(
        &self,
        driver: &'static str,
        _mode: Mode,
        status: GuardrailStatus,
        _took: Duration,
    ) {
        self.statuses
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((driver, status));
    }

    fn oversize_input(&self, driver: &'static str) {
        self.oversize
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(driver);
    }

    fn integration_delivery(&self, _kind: &'static str, _outcome: DeliveryOutcome) {}

    fn integration_lag(&self, _kind: &'static str, _lag: Duration) {}

    fn integration_dlq(&self, _kind: &'static str) {}

    fn license_deferred_events(&self, _kind: &'static str, _evicted: u64) {}

    fn alert_sent(&self, _t: AlertType, _level: Level) {}

    fn alert_suppressed(&self, _t: AlertType, _why: Suppressed) {}

    fn outbox_depth(&self, _depth: u64) {}

    fn deployment_cooldown_opened(&self, _provider: &str) {}

    fn deployment_attempt(&self, _deployment: &DeploymentLabel, _outcome: AttemptOutcome) {}

    fn fallback_outcome(&self, _ok: bool) {}

    fn k8s_pods(&self, _deployment: &str, _pods: u32) {}

    fn k8s_dns_error(&self) {}

    fn upstream_failure(&self, _l: &RequestLabels, _status_class: StatusClass) {}

    fn latency_per_output_token(&self, _deployment: &DeploymentLabel, _per_token: Duration) {}

    fn zero_cost_request(&self, _deployment: &litellm_ports::telemetry::DeploymentLabel) {}

    fn ratelimit_rejected(&self, _scope_type: &'static str, _shape: ShapeLabel) {}

    fn dependency_latency(&self, _dependency: &'static str, _took: Duration) {}

    fn overhead_with_guardrails(&self, _l: &RequestLabels, _took: Duration) {}

    fn media_units(
        &self,
        _kind: &'static str,
        _deployment: &litellm_ports::telemetry::DeploymentLabel,
        _units: u64,
    ) {
    }

    fn metric_series_folded(&self, _metric: &'static str) {}

    fn session_summary_write_failed(&self) {}
}

struct NoModels;

impl ModelCaller for NoModels {
    fn call<'a>(
        &'a self,
        _group: &'a str,
        _req: ModelCallRequest,
    ) -> BoxFuture<'a, Result<ModelCallReply, ModelCallError>> {
        Box::pin(async { Err(ModelCallError::Unavailable) })
    }
}

type Log = Arc<Mutex<Vec<String>>>;

fn logged(log: &Log) -> Vec<String> {
    log.lock().unwrap_or_else(PoisonError::into_inner).clone()
}

/// A framework-test driver: waits, records what it saw, answers what it was told.
struct ScriptedDriver {
    name: &'static str,
    delay: Duration,
    default_cap: Option<usize>,
    result: Result<Verdict, DriverFailure>,
    log: Log,
}

impl ScriptedDriver {
    fn new(
        name: &'static str,
        result: Result<Verdict, DriverFailure>,
        log: &Log,
    ) -> ScriptedDriver {
        ScriptedDriver {
            name,
            delay: Duration::ZERO,
            default_cap: None,
            result,
            log: Arc::clone(log),
        }
    }

    fn capped(mut self, chars: usize) -> ScriptedDriver {
        self.default_cap = Some(chars);
        self
    }

    fn slow(mut self, delay: Duration) -> ScriptedDriver {
        self.delay = delay;
        self
    }
}

impl GuardrailDriver for ScriptedDriver {
    fn name(&self) -> &'static str {
        self.name
    }

    fn default_max_input_chars(&self) -> Option<usize> {
        self.default_cap
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&Mode::ALL)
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
            let seen = cx
                .input
                .texts
                .first()
                .map(|t| t.text.clone())
                .unwrap_or_default();
            self.log
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(format!("{} start saw={seen}", self.name));
            tokio::time::sleep(self.delay).await;
            self.log
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(format!("{} end", self.name));
            self.result.clone()
        })
    }

    fn validate<'a>(
        &'a self,
        _cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async { Ok(()) })
    }
}

struct Rig {
    runner: GuardrailRunner,
    provider: Arc<LoopbackEgressProvider>,
    alerts: Arc<Alerts>,
    metrics: Arc<Recorder>,
    clock: Arc<ManualClock>,
}

fn rig(drivers: Vec<Arc<dyn GuardrailDriver>>) -> Rig {
    let mut registry = StaticGuardrailRegistry::new();
    for driver in drivers {
        registry = registry.register(&[driver.name()], driver).unwrap();
    }
    let provider = Arc::new(LoopbackEgressProvider::new());
    let alerts = Arc::new(Alerts::default());
    let metrics = Arc::new(Recorder::default());
    let clock = Arc::new(ManualClock(AtomicI64::new(
        "2026-11-06T00:00:00Z"
            .parse::<Timestamp>()
            .unwrap()
            .as_microsecond(),
    )));
    let runner = GuardrailRunner::new(
        Arc::new(registry),
        provider.clone(),
        alerts.clone(),
        metrics.clone(),
        clock.clone(),
    );
    Rig {
        runner,
        provider,
        alerts,
        metrics,
        clock,
    }
}

fn vendor_rig() -> Rig {
    rig(vec![Arc::new(VendorEnvelopeDriver)])
}

fn vendor_instance(
    id: GuardrailId,
    vendor: &FakeGuardrailVendor,
    failure: FailurePolicy,
    scan: ScanScope,
) -> GuardrailInstance {
    let base = vendor.base().unwrap();
    GuardrailInstance {
        cfg: ResolvedGuardrail {
            id,
            driver: VendorEnvelopeDriver.name().to_owned(),
            config: json!({ "api_base": base.as_str() }),
            secrets: BTreeMap::from([("api_key".to_owned(), SecretValue::new(VENDOR_KEY))]),
        },
        scope: IntegrationScope::Global,
        endpoint: Some(base),
        credential: None,
        failure,
        scan,
        models: RequestModels(Arc::new(NoModels)),
        request: RequestFacts::default(),
        vault: litellm_ports::guardrail::PiiVault::default(),
    }
}

fn local_instance(
    id: GuardrailId,
    driver: &'static str,
    failure: FailurePolicy,
) -> GuardrailInstance {
    GuardrailInstance {
        cfg: ResolvedGuardrail {
            id,
            driver: driver.to_owned(),
            config: json!({}),
            secrets: BTreeMap::new(),
        },
        scope: IntegrationScope::Global,
        endpoint: None,
        credential: None,
        failure,
        scan: ScanScope::default(),
        models: RequestModels(Arc::new(NoModels)),
        request: RequestFacts::default(),
        vault: litellm_ports::guardrail::PiiVault::default(),
    }
}

fn candidate(id: GuardrailId, priority: i32, parallel: bool, raw: bool) -> MountCandidate {
    MountCandidate {
        guardrail: id,
        source: MountSource::Org,
        priority,
        run_in_parallel: parallel,
        scan_raw_request: raw,
    }
}

fn set_of(items: Vec<MountCandidate>) -> FrozenGuardrailSet {
    resolve(&MountCandidates { items }, &ResolveOptions::default())
}

fn single(id: GuardrailId) -> FrozenGuardrailSet {
    set_of(vec![candidate(id, 0, false, false)])
}

async fn run_with(
    rig: &Rig,
    set: &FrozenGuardrailSet,
    mode: Mode,
    input: &GuardrailInput,
    instances: Vec<GuardrailInstance>,
    streaming: bool,
) -> RunOutcome {
    let map: BTreeMap<GuardrailId, GuardrailInstance> =
        instances.into_iter().map(|i| (i.cfg.id, i)).collect();
    rig.runner
        .run(
            set,
            mode,
            input,
            &RunCtx {
                instances: &map,
                streaming,
            },
        )
        .await
}

async fn run_one(rig: &Rig, instance: GuardrailInstance, input: &GuardrailInput) -> RunOutcome {
    let set = single(instance.cfg.id);
    run_with(rig, &set, Mode::PreCall, input, vec![instance], false).await
}

fn refusal(outcome: &RunOutcome) -> GuardrailRefusal {
    outcome.verdict.clone().unwrap_err()
}

fn statuses(outcome: &RunOutcome) -> Vec<GuardrailStatus> {
    outcome.results.iter().map(|r| r.status).collect()
}

fn modify(path: &str, replacement: &str) -> Verdict {
    Verdict::Modify(GuardrailEdits {
        texts: vec![TextEdit {
            path: TextPath::new(path),
            span: None,
            replacement: replacement.to_owned(),
        }],
        ..GuardrailEdits::default()
    })
}

#[derive(Clone, Default)]
struct LogBuffer(Arc<Mutex<Vec<u8>>>);

impl Write for LogBuffer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for LogBuffer {
    type Writer = LogBuffer;

    fn make_writer(&'a self) -> LogBuffer {
        self.clone()
    }
}

#[tokio::test]
async fn fail_closed_is_503_and_fail_open_is_counted() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Status(503));
    let rig = vendor_rig();
    let text = input(&["hello"]);

    let outcome = run_one(
        &rig,
        vendor_instance(gid(1), &vendor, closed(), ScanScope::default()),
        &text,
    )
    .await;
    let refused = refusal(&outcome);
    assert_eq!(refused.error.cause, DriverFailure::Unreachable);
    assert_eq!(GuardrailUnavailable::STATUS, 503);
    assert_eq!(statuses(&outcome), vec![GuardrailStatus::FailedClosed]);
    assert_eq!(
        rig.metrics.statuses(),
        vec![("test_vendor_envelope", GuardrailStatus::FailedClosed)],
        "a default instance never counts as failed open"
    );

    let open = policy(OnFail::Open, OnFail::Open, Duration::from_secs(5), 0);
    let outcome = run_one(
        &rig,
        vendor_instance(gid(2), &vendor, open, ScanScope::default()),
        &text,
    )
    .await;
    assert_eq!(outcome.verdict, Ok(Verdict::Allow));
    assert_eq!(statuses(&outcome), vec![GuardrailStatus::FailedOpen]);
    assert!(
        rig.metrics
            .statuses()
            .contains(&("test_vendor_envelope", GuardrailStatus::FailedOpen))
    );
}

#[tokio::test]
async fn unknown_verdict_word_is_not_allow() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({"action": "PROBABLY_FINE"})));
    let rig = vendor_rig();
    let text = input(&["hello"]);

    let outcome = run_one(
        &rig,
        vendor_instance(gid(1), &vendor, closed(), ScanScope::default()),
        &text,
    )
    .await;
    assert_eq!(refusal(&outcome).error.cause, DriverFailure::Error);

    let open = policy(OnFail::Closed, OnFail::Open, Duration::from_secs(5), 0);
    let outcome = run_one(
        &rig,
        vendor_instance(gid(2), &vendor, open, ScanScope::default()),
        &text,
    )
    .await;
    assert_eq!(statuses(&outcome), vec![GuardrailStatus::FailedOpen]);
    assert_ne!(statuses(&outcome), vec![GuardrailStatus::Success]);
}

#[tokio::test]
async fn missing_fields_and_non_json_are_failures_not_allow() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let rig = vendor_rig();
    let text = input(&["one", "two"]);
    let bodies = [
        Behavior::Json(json!({})),
        Behavior::Json(json!({"action": null})),
        Behavior::Json(json!({"action": "none"})),
        Behavior::Json(json!([])),
        Behavior::Json(json!({"action": "GUARDRAIL_INTERVENED"})),
        Behavior::Json(json!({"action": "GUARDRAIL_INTERVENED", "texts": ["only one"]})),
        Behavior::Json(json!({"action": "GUARDRAIL_INTERVENED", "texts": "one"})),
        Behavior::Raw(b"not json".to_vec()),
        Behavior::Raw(Vec::new()),
        Behavior::Truncated,
        Behavior::Status(400),
        Behavior::Status(500),
    ];
    for (n, body) in bodies.into_iter().enumerate() {
        vendor.always(body.clone());
        let outcome = run_one(
            &rig,
            vendor_instance(gid(10 + n as u64), &vendor, closed(), ScanScope::default()),
            &text,
        )
        .await;
        assert!(outcome.verdict.is_err(), "case {n}: {body:?} must not pass");
        assert_eq!(
            statuses(&outcome),
            vec![GuardrailStatus::FailedClosed],
            "case {n}"
        );
    }
}

#[tokio::test]
async fn breaker_open_skips_the_vendor_call() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Status(503));
    let rig = vendor_rig();
    let text = input(&["hello"]);
    let make = || vendor_instance(gid(1), &vendor, closed(), ScanScope::default());

    for _ in 0..20 {
        run_one(&rig, make(), &text).await;
    }
    assert_eq!(vendor.requests().len(), 20);
    assert_eq!(rig.alerts.taken().len(), 1);
    assert_eq!(
        rig.alerts.taken()[0].alert_type,
        AlertType::GuardrailUnavailable
    );

    let before = (vendor.requests().len(), vendor.connections());
    let mut last = None;
    for _ in 0..5 {
        last = Some(run_one(&rig, make(), &text).await);
    }
    assert_eq!((vendor.requests().len(), vendor.connections()), before);
    let refused = refusal(&last.unwrap());
    assert_eq!(refused.error.cause, DriverFailure::Unreachable);
    assert_eq!(refused.retry_after, Some(Duration::from_secs(30)));
    assert_eq!(
        rig.alerts.taken().len(),
        1,
        "the alert fires once per opening"
    );
}

#[tokio::test]
async fn breaker_closes_after_a_probe() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Status(503));
    let rig = vendor_rig();
    let text = input(&["hello"]);
    let make = || vendor_instance(gid(1), &vendor, closed(), ScanScope::default());
    for _ in 0..20 {
        run_one(&rig, make(), &text).await;
    }

    rig.clock.advance(Duration::from_secs(31));
    run_one(&rig, make(), &text).await;
    assert_eq!(vendor.requests().len(), 21, "the probe reaches the vendor");
    let reopened = run_one(&rig, make(), &text).await;
    assert_eq!(
        vendor.requests().len(),
        21,
        "a failed probe opens the breaker again"
    );
    assert!(refusal(&reopened).retry_after.is_some());

    rig.clock.advance(Duration::from_secs(31));
    vendor.always(Behavior::Json(json!({"action": "NONE"})));
    let probe = run_one(&rig, make(), &text).await;
    assert_eq!(statuses(&probe), vec![GuardrailStatus::Success]);
    for _ in 0..3 {
        let outcome = run_one(&rig, make(), &text).await;
        assert_eq!(statuses(&outcome), vec![GuardrailStatus::Success]);
    }
    assert_eq!(vendor.requests().len(), 25);
}

#[tokio::test]
async fn retries_only_transport_errors_with_a_fresh_connection() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Status(503));
    let rig = vendor_rig();
    let text = input(&["hello"]);
    let retrying = policy(OnFail::Closed, OnFail::Closed, Duration::from_secs(5), 2);

    let outcome = run_one(
        &rig,
        vendor_instance(gid(1), &vendor, retrying, ScanScope::default()),
        &text,
    )
    .await;
    assert!(outcome.verdict.is_err());
    assert_eq!(vendor.requests().len(), 3);
    assert_eq!(rig.provider.provided(), 3);
    assert_eq!(vendor.connections(), 3);

    vendor.always(Behavior::Status(400));
    let outcome = run_one(
        &rig,
        vendor_instance(gid(2), &vendor, retrying, ScanScope::default()),
        &text,
    )
    .await;
    assert_eq!(refusal(&outcome).error.cause, DriverFailure::Error);
    assert_eq!(vendor.requests().len(), 4, "an error answer is not retried");
}

#[tokio::test]
async fn timeout_follows_on_unreachable_policy() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Delayed(
        Duration::from_secs(3),
        Box::new(Behavior::Json(json!({"action": "NONE"}))),
    ));
    let rig = vendor_rig();
    let text = input(&["hello"]);
    let quick = Duration::from_millis(150);

    let started = Instant::now();
    let outcome = run_one(
        &rig,
        vendor_instance(
            gid(1),
            &vendor,
            policy(OnFail::Closed, OnFail::Open, quick, 0),
            ScanScope::default(),
        ),
        &text,
    )
    .await;
    assert_eq!(refusal(&outcome).error.cause, DriverFailure::Unreachable);

    let outcome = run_one(
        &rig,
        vendor_instance(
            gid(2),
            &vendor,
            policy(OnFail::Open, OnFail::Closed, quick, 0),
            ScanScope::default(),
        ),
        &text,
    )
    .await;
    assert_eq!(statuses(&outcome), vec![GuardrailStatus::FailedOpen]);
    assert!(started.elapsed() < Duration::from_secs(2));
}

#[tokio::test]
async fn serial_then_parallel_order_and_raw_snapshot_discards_edits() {
    let log: Log = Arc::default();
    let rig = rig(vec![
        Arc::new(ScriptedDriver::new("s1", Ok(modify(PATH, "b")), &log)),
        Arc::new(ScriptedDriver::new("s2", Ok(Verdict::Allow), &log)),
        Arc::new(
            ScriptedDriver::new("p1", Ok(Verdict::Allow), &log).slow(Duration::from_millis(200)),
        ),
        Arc::new(
            ScriptedDriver::new("p2", Ok(Verdict::Allow), &log).slow(Duration::from_millis(200)),
        ),
        Arc::new(ScriptedDriver::new(
            "raw",
            Ok(modify(PATH, "from-raw")),
            &log,
        )),
    ]);
    let names = ["s1", "s2", "p1", "p2", "raw"];
    let instances: Vec<GuardrailInstance> = names
        .iter()
        .enumerate()
        .map(|(i, n)| local_instance(gid(i as u64 + 1), n, closed()))
        .collect();
    let set = set_of(vec![
        candidate(gid(5), 5, false, true),
        candidate(gid(3), 3, true, false),
        candidate(gid(4), 4, true, false),
        candidate(gid(2), 2, false, false),
        candidate(gid(1), 1, false, false),
    ]);
    let started = Instant::now();
    let outcome = run_with(&rig, &set, Mode::PreCall, &input(&["a"]), instances, false).await;
    let took = started.elapsed();

    let events = logged(&log);
    let at = |needle: &str| events.iter().position(|e| e == needle).unwrap();
    assert!(at("s1 end") < at("s2 start saw=b"), "{events:?}");
    assert!(at("s2 end") < at("p1 start saw=b"), "{events:?}");
    assert!(
        at("p1 start saw=b") < at("p2 end"),
        "parallel members overlap: {events:?}"
    );
    assert!(
        at("p2 start saw=b") < at("p1 end"),
        "parallel members overlap: {events:?}"
    );
    assert!(events.contains(&"raw start saw=a".to_owned()), "{events:?}");
    assert!(took < Duration::from_millis(390), "{took:?}");

    let edits = outcome.edits.unwrap();
    assert_eq!(edits.texts.len(), 1);
    assert_eq!(
        edits.texts[0].text, "b",
        "the raw member's edit is discarded"
    );
    assert_eq!(
        outcome
            .results
            .iter()
            .map(|r| r.guardrail)
            .collect::<Vec<_>>(),
        vec![gid(1), gid(2), gid(3), gid(4), gid(5)]
    );
}

#[tokio::test]
async fn forced_closed_driver_failure_ignores_fail_open() {
    let log: Log = Arc::default();
    let rig = rig(vec![Arc::new(ScriptedDriver::new(
        "forced",
        Err(DriverFailure::ForcedClosed),
        &log,
    ))]);
    let open = policy(OnFail::Open, OnFail::Open, Duration::from_secs(5), 0);
    let outcome = run_one(&rig, local_instance(gid(1), "forced", open), &input(&["a"])).await;
    assert_eq!(refusal(&outcome).error.cause, DriverFailure::ForcedClosed);
    assert_eq!(statuses(&outcome), vec![GuardrailStatus::FailedClosed]);
}

#[tokio::test]
async fn driver_error_text_carries_no_vendor_key() {
    let buffer = LogBuffer::default();
    let _guard = set_thread_default(
        tracing_subscriber::fmt()
            .with_ansi(false)
            .with_max_level(tracing::Level::TRACE)
            .with_writer(buffer.clone())
            .finish(),
    );
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let rig = vendor_rig();
    let text = input(&["hello"]);
    for (n, behavior) in [
        Behavior::Status(503),
        Behavior::Status(401),
        Behavior::Raw(format!("echo {VENDOR_KEY}").into_bytes()),
        Behavior::Json(json!({"action": VENDOR_KEY})),
    ]
    .into_iter()
    .enumerate()
    {
        vendor.always(behavior);
        let instance = vendor_instance(gid(20 + n as u64), &vendor, closed(), ScanScope::default());
        let debugged_instance = format!("{instance:?}");
        let outcome = run_one(&rig, instance, &text).await;
        let rendered = format!("{outcome:?} {} {debugged_instance}", refusal(&outcome));
        assert!(!rendered.contains(VENDOR_KEY), "{rendered}");
    }
    let logs = String::from_utf8(buffer.0.lock().unwrap().clone()).unwrap();
    assert!(!logs.contains(VENDOR_KEY), "{logs}");
    assert!(
        vendor
            .requests()
            .iter()
            .all(|r| r.headers.get("x-api-key").is_some()),
        "the key reaches the vendor"
    );
}

#[tokio::test]
async fn oversize_input_follows_on_oversize_for_every_driver() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let log: Log = Arc::default();
    let rig = rig(vec![
        Arc::new(VendorEnvelopeDriver),
        Arc::new(ScriptedDriver::new("local", Ok(Verdict::Allow), &log)),
    ]);
    let long = "x".repeat(50);
    let text = input(&[&long]);
    let scope = |on: OnOversize| ScanScope {
        max_input_chars: Some(10),
        on_oversize: on,
        ..ScanScope::default()
    };

    let outcome = run_one(
        &rig,
        vendor_instance(gid(1), &vendor, closed(), scope(OnOversize::FailClosed)),
        &text,
    )
    .await;
    assert_eq!(refusal(&outcome).error.cause, DriverFailure::ForcedClosed);
    assert_eq!(
        vendor.requests().len(),
        0,
        "a refused input is not sent as a prefix"
    );

    let outcome = run_one(
        &rig,
        vendor_instance(gid(2), &vendor, closed(), scope(OnOversize::EvaluatePrefix)),
        &text,
    )
    .await;
    assert_eq!(statuses(&outcome), vec![GuardrailStatus::Flagged]);
    let sent: serde_json::Value = serde_json::from_slice(&vendor.requests()[0].body).unwrap();
    assert_eq!(sent["texts"][0].as_str().unwrap().chars().count(), 10);

    let outcome = run_one(
        &rig,
        vendor_instance(gid(3), &vendor, closed(), scope(OnOversize::Skip)),
        &text,
    )
    .await;
    assert_eq!(statuses(&outcome), vec![GuardrailStatus::NotRun]);
    assert_eq!(vendor.requests().len(), 1);

    let mut local = local_instance(gid(4), "local", closed());
    local.scan = scope(OnOversize::FailClosed);
    let outcome = run_one(&rig, local, &text).await;
    assert!(outcome.verdict.is_err());
    assert!(logged(&log).is_empty(), "the local driver never ran");
    assert_eq!(rig.metrics.oversize(), 4);
}

#[tokio::test]
async fn detection_never_contains_matched_text() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({
        "action": "BLOCKED",
        "blocked_reason": "personal data",
        "categories": ["pii", "contact@example.com"],
        "entities": [
            {"type": "EMAIL", "count": 2, "text": "alice@example.com"},
            {"type": "alice@example.com", "count": 1}
        ],
        "matches": [{"text": "alice@example.com"}],
        "score": 0.92
    })));
    let rig = vendor_rig();
    let text = input(&["write to alice@example.com please"]);
    let outcome = run_one(
        &rig,
        vendor_instance(gid(1), &vendor, closed(), ScanScope::default()),
        &text,
    )
    .await;

    let Ok(Verdict::Block(blocked)) = &outcome.verdict else {
        panic!("expected a block, got {:?}", outcome.verdict);
    };
    assert_eq!(blocked.reason, "personal data");
    let found = outcome.results[0].detection.as_ref().unwrap();
    assert_eq!(found.entities.len(), 1);
    assert_eq!(found.entities[0].entity_type.as_str(), "EMAIL");
    assert_eq!(found.entities[0].count, 2);
    let rendered = format!("{outcome:?}");
    assert!(!rendered.contains("alice@example.com"), "{rendered}");
    assert!(!rendered.contains("contact@example.com"), "{rendered}");
}

#[tokio::test]
async fn a_block_stops_the_serial_chain_and_carries_a_400() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({"action": "BLOCKED"})));
    let log: Log = Arc::default();
    let rig = rig(vec![
        Arc::new(VendorEnvelopeDriver),
        Arc::new(ScriptedDriver::new("after", Ok(Verdict::Allow), &log)),
    ]);
    let set = set_of(vec![
        candidate(gid(1), 1, false, false),
        candidate(gid(2), 2, false, false),
    ]);
    let outcome = run_with(
        &rig,
        &set,
        Mode::PreCall,
        &input(&["a"]),
        vec![
            vendor_instance(gid(1), &vendor, closed(), ScanScope::default()),
            local_instance(gid(2), "after", closed()),
        ],
        false,
    )
    .await;
    let Ok(Verdict::Block(blocked)) = &outcome.verdict else {
        panic!("expected a block");
    };
    assert_eq!(
        blocked.presentation,
        BlockPresentation::Error {
            status: BlockStatus::BadRequest
        }
    );
    assert_eq!(statuses(&outcome), vec![GuardrailStatus::Intervened]);
    assert!(logged(&log).is_empty());
    assert!(outcome.edits.is_none());
}

#[tokio::test]
async fn unscannable_attachments_block_unless_skipping_is_configured() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let rig = vendor_rig();
    let mut text = input(&["see the recording"]);
    text.unscannable.push(UnscannableRef {
        path: TextPath::new("/messages/0/content/1"),
        kind: "input_audio".to_owned(),
    });

    let outcome = run_one(
        &rig,
        vendor_instance(gid(1), &vendor, closed(), ScanScope::default()),
        &text,
    )
    .await;
    let Ok(Verdict::Block(blocked)) = &outcome.verdict else {
        panic!(
            "unscanned attachments must not pass silently: {:?}",
            outcome.verdict
        );
    };
    assert_eq!(
        blocked.presentation,
        BlockPresentation::Error {
            status: BlockStatus::BadRequest
        }
    );
    assert_eq!(vendor.requests().len(), 0);

    let skipping = ScanScope {
        skip_unscannable_attachments: true,
        ..ScanScope::default()
    };
    let outcome = run_one(
        &rig,
        vendor_instance(gid(2), &vendor, closed(), skipping),
        &text,
    )
    .await;
    assert_eq!(outcome.verdict, Ok(Verdict::Allow));
    assert_eq!(
        statuses(&outcome),
        vec![GuardrailStatus::Flagged],
        "text was scanned, the attachment was not"
    );
    assert_eq!(vendor.requests().len(), 1);
}

#[tokio::test]
async fn logging_only_never_blocks_and_scopes_skip_without_a_call() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    vendor.always(Behavior::Json(json!({"action": "BLOCKED"})));
    let rig = vendor_rig();
    let text = input(&["a"]);

    let set = single(gid(1));
    let outcome = run_with(
        &rig,
        &set,
        Mode::LoggingOnly,
        &text,
        vec![vendor_instance(
            gid(1),
            &vendor,
            closed(),
            ScanScope::default(),
        )],
        false,
    )
    .await;
    assert_eq!(outcome.verdict, Ok(Verdict::Allow));
    assert_eq!(statuses(&outcome), vec![GuardrailStatus::Flagged]);

    let streaming_only = ScanScope {
        stream_scope: StreamScope::Streaming,
        ..ScanScope::default()
    };
    let before = vendor.requests().len();
    let outcome = run_with(
        &rig,
        &set,
        Mode::PreCall,
        &text,
        vec![vendor_instance(gid(1), &vendor, closed(), streaming_only)],
        false,
    )
    .await;
    assert_eq!(statuses(&outcome), vec![GuardrailStatus::NotRun]);
    assert_eq!(vendor.requests().len(), before);
}

#[tokio::test]
async fn first_route_wins_and_only_pre_call_honours_it() {
    let log: Log = Arc::default();
    let first = ModelGroupId::new(Ulid::from_parts(7, 7));
    let second = ModelGroupId::new(Ulid::from_parts(8, 8));
    let rig = rig(vec![
        Arc::new(ScriptedDriver::new("r1", Ok(Verdict::Route(first)), &log)),
        Arc::new(ScriptedDriver::new("r2", Ok(Verdict::Route(second)), &log)),
    ]);
    let set = set_of(vec![
        candidate(gid(1), 1, false, false),
        candidate(gid(2), 2, false, false),
    ]);
    let instances = || {
        vec![
            local_instance(gid(1), "r1", closed()),
            local_instance(gid(2), "r2", closed()),
        ]
    };
    let outcome = run_with(
        &rig,
        &set,
        Mode::PreCall,
        &input(&["a"]),
        instances(),
        false,
    )
    .await;
    assert_eq!(outcome.verdict, Ok(Verdict::Route(first)));

    let outcome = run_with(
        &rig,
        &set,
        Mode::PostCall,
        &input(&["a"]),
        instances(),
        false,
    )
    .await;
    assert_eq!(outcome.verdict, Ok(Verdict::Allow));
    assert_eq!(statuses(&outcome), vec![GuardrailStatus::Flagged; 2]);
}

#[tokio::test]
async fn edits_are_honoured_only_where_a_rewrite_is_possible() {
    let log: Log = Arc::default();
    let rig = rig(vec![Arc::new(ScriptedDriver::new(
        "editor",
        Ok(modify(PATH, "changed")),
        &log,
    ))]);
    let set = single(gid(1));
    let text = input(&["a"]);
    let run = |mode: Mode| {
        run_with(
            &rig,
            &set,
            mode,
            &text,
            vec![local_instance(gid(1), "editor", closed())],
            false,
        )
    };

    let outcome = run(Mode::PreCall).await;
    assert_eq!(outcome.edits.as_ref().unwrap().texts[0].text, "changed");
    assert_eq!(statuses(&outcome), vec![GuardrailStatus::Intervened]);

    let outcome = run(Mode::DuringCall).await;
    assert!(
        outcome.edits.is_none(),
        "an in-flight check cannot rewrite the input"
    );
    assert_eq!(statuses(&outcome), vec![GuardrailStatus::Flagged]);
}

#[tokio::test]
async fn an_edit_outside_the_inspected_positions_is_a_failure() {
    let log: Log = Arc::default();
    let rig = rig(vec![Arc::new(ScriptedDriver::new(
        "wild",
        Ok(modify("/not/inspected", "x")),
        &log,
    ))]);
    let outcome = run_one(
        &rig,
        local_instance(gid(1), "wild", closed()),
        &input(&["a"]),
    )
    .await;
    assert_eq!(refusal(&outcome).error.cause, DriverFailure::Error);
    assert!(outcome.edits.is_none());

    let open = policy(OnFail::Closed, OnFail::Open, Duration::from_secs(5), 0);
    let outcome = run_one(&rig, local_instance(gid(2), "wild", open), &input(&["a"])).await;
    assert_eq!(statuses(&outcome), vec![GuardrailStatus::FailedOpen]);
    assert!(outcome.edits.is_none());
}

#[tokio::test]
async fn a_mounted_guardrail_without_driver_or_instance_fails_closed() {
    let rig = rig(vec![]);
    let outcome = run_one(
        &rig,
        local_instance(gid(1), "unregistered", closed()),
        &input(&["a"]),
    )
    .await;
    assert_eq!(refusal(&outcome).error.cause, DriverFailure::ForcedClosed);

    let set = single(gid(9));
    let outcome = run_with(&rig, &set, Mode::PreCall, &input(&["a"]), Vec::new(), false).await;
    assert_eq!(refusal(&outcome).error.cause, DriverFailure::ForcedClosed);
}

#[tokio::test]
async fn an_unknown_part_type_is_blocked_by_default_and_passes_when_skipping() {
    let vendor = FakeGuardrailVendor::start().await.unwrap();
    let rig = vendor_rig();
    let body = json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "hello"},
        {"type": "brand_new_part", "data": "opaque"}
    ]}]});
    let text = litellm_app::guardrails::view::view_for(litellm_ports::provider::Protocol::Chat)
        .unwrap()
        .extract(&body, Direction::Request, &ScanScope::default(), model());

    let outcome = run_one(
        &rig,
        vendor_instance(gid(1), &vendor, closed(), ScanScope::default()),
        &text,
    )
    .await;
    assert!(matches!(outcome.verdict, Ok(Verdict::Block(_))));
    assert_eq!(vendor.requests().len(), 0);

    let skipping = ScanScope {
        skip_unscannable_attachments: true,
        ..ScanScope::default()
    };
    let outcome = run_one(
        &rig,
        vendor_instance(gid(2), &vendor, closed(), skipping),
        &text,
    )
    .await;
    assert_eq!(outcome.verdict, Ok(Verdict::Allow));
    assert_eq!(vendor.requests().len(), 1);
}

#[tokio::test]
async fn a_driver_default_cap_bounds_an_instance_that_sets_none() {
    let log: Log = Arc::default();
    let rig = rig(vec![Arc::new(
        ScriptedDriver::new("local", Ok(Verdict::Allow), &log).capped(10),
    )]);
    let long = "x".repeat(50);
    let text = input(&[&long]);

    let unset = local_instance(gid(1), "local", closed());
    let outcome = run_one(&rig, unset, &text).await;
    assert_eq!(refusal(&outcome).error.cause, DriverFailure::ForcedClosed);
    assert!(
        logged(&log).is_empty(),
        "the driver never saw the oversize text"
    );

    let mut skipping = local_instance(gid(2), "local", closed());
    skipping.scan.on_oversize = OnOversize::Skip;
    let outcome = run_one(&rig, skipping, &text).await;
    assert_eq!(statuses(&outcome), vec![GuardrailStatus::NotRun]);

    let mut raised = local_instance(gid(3), "local", closed());
    raised.scan.max_input_chars = Some(100);
    let outcome = run_one(&rig, raised, &text).await;
    assert_eq!(statuses(&outcome), vec![GuardrailStatus::Success]);

    let short = input(&["x".repeat(10).as_str()]);
    let outcome = run_one(&rig, local_instance(gid(4), "local", closed()), &short).await;
    assert_eq!(statuses(&outcome), vec![GuardrailStatus::Success]);
}

#[tokio::test]
async fn local_drivers_refuse_an_input_beyond_their_default_cap_unless_the_instance_raises_it() {
    use litellm_infra_guardrails_local::hide_secrets::HideSecretsDriver;
    use litellm_infra_guardrails_local::prompt_injection::PromptInjectionHeuristicDriver;
    let rig = rig(vec![
        Arc::new(HideSecretsDriver::new()),
        Arc::new(PromptInjectionHeuristicDriver::new()),
    ]);
    let refused = |outcome: &RunOutcome| {
        outcome
            .verdict
            .as_ref()
            .err()
            .is_some_and(|r| r.error.cause == DriverFailure::ForcedClosed)
    };

    let big = input(&["x".repeat(4_000_001).as_str()]);
    let outcome = run_one(&rig, local_instance(gid(1), "hide-secrets", closed()), &big).await;
    assert!(
        refused(&outcome),
        "hide-secrets stops at four million characters"
    );
    let fits = input(&["x".repeat(4_000_000).as_str()]);
    let outcome = run_one(
        &rig,
        local_instance(gid(2), "hide-secrets", closed()),
        &fits,
    )
    .await;
    assert_eq!(statuses(&outcome), vec![GuardrailStatus::Success]);

    let heuristic = |n: usize| input(&["x".repeat(n).as_str()]);
    let outcome = run_one(
        &rig,
        local_instance(gid(3), "prompt_injection_heuristic", closed()),
        &heuristic(20_001),
    )
    .await;
    assert!(
        refused(&outcome),
        "the heuristic stops at twenty thousand characters"
    );
    let mut raised = local_instance(gid(4), "prompt_injection_heuristic", closed());
    raised.scan.max_input_chars = Some(30_000);
    let outcome = run_one(&rig, raised, &heuristic(20_001)).await;
    assert_eq!(statuses(&outcome), vec![GuardrailStatus::Success]);
}

#[tokio::test]
async fn the_checks_of_tools_do_not_stop_at_a_text_length_cap() {
    use litellm_domain::guardrails::input::ToolDef;
    use litellm_infra_guardrails_local::mcp_security::McpSecurityDriver;
    use litellm_infra_guardrails_local::tool_permission::ToolPermissionDriver;
    let rig = rig(vec![
        Arc::new(ToolPermissionDriver::new()),
        Arc::new(McpSecurityDriver::new()),
    ]);
    let tool = |name: &str, kind: &str, server: Option<&str>| ToolDef {
        name: name.to_owned(),
        description: None,
        parameters: None,
        kind: Some(kind.to_owned()),
        server: server.map(str::to_owned),
        url: None,
        connector_id: None,
        path: TextPath::new("/tools/0".to_owned()),
    };
    let huge = "x".repeat(4_000_001);
    let with_tool = |tool: ToolDef| GuardrailInput {
        tools: vec![tool],
        ..input(&[&huge])
    };
    for (id, driver, config, tool) in [
        (
            gid(1),
            "tool_permission",
            json!({ "rules": [] }),
            tool("delete_all", "function", None),
        ),
        (
            gid(2),
            "mcp_security",
            json!({ "registered_servers": [{"label": "github", "url": "https://github.test/mcp"}] }),
            tool("mcp", "mcp", Some("evil")),
        ),
    ] {
        let mut skipping = local_instance(id, driver, closed());
        skipping.cfg.config = config;
        skipping.scan.on_oversize = OnOversize::Skip;
        let outcome = run_one(&rig, skipping, &with_tool(tool)).await;
        assert!(
            matches!(outcome.verdict, Ok(Verdict::Block(_))),
            "{driver}: a long text must not skip the check of the tools"
        );
    }
}

mod instance_credentials {
    use litellm_app::guardrails::runner::BoundInstanceSecrets;
    use litellm_app::integrations::{IntegrationSecrets, SecretOpenError};
    use litellm_domain::ids::{CredentialId, OrgId};
    use litellm_domain::integrations::binding::{
        BindingError, CredentialFacts, check_binding, endpoint_of,
    };
    use litellm_ports::integration::IntegrationRecord;
    use url::Url;

    use super::*;

    const HOST: &str = "https://vendor.example.test";

    struct StoredCredential {
        owner_org: Option<OrgId>,
        allowed_origins: Vec<String>,
        token: &'static str,
    }

    /// Opens a credential through the same binding rule the integration opener applies.
    struct BoundStore {
        credentials: BTreeMap<CredentialId, StoredCredential>,
        unavailable: bool,
    }

    impl IntegrationSecrets for BoundStore {
        fn authorize<'a>(
            &'a self,
            rec: &'a IntegrationRecord,
        ) -> BoxFuture<'a, Result<(), SecretOpenError>> {
            Box::pin(async move { self.open(rec).await.map(|_| ()) })
        }

        fn open<'a>(
            &'a self,
            rec: &'a IntegrationRecord,
        ) -> BoxFuture<'a, Result<BTreeMap<String, SecretValue>, SecretOpenError>> {
            Box::pin(async move {
                if self.unavailable {
                    return Err(SecretOpenError::Unavailable);
                }
                let Some(id) = rec.credential_id else {
                    return Ok(BTreeMap::new());
                };
                let stored = self.credentials.get(&id).ok_or(SecretOpenError::NotFound)?;
                check_binding(
                    &rec.scope,
                    endpoint_of(&rec.config).as_ref(),
                    CredentialFacts {
                        owner_org: stored.owner_org,
                        owner_user: None,
                        allowed_origins: &stored.allowed_origins,
                    },
                )
                .map_err(|error| match error {
                    BindingError::NotFound => SecretOpenError::NotFound,
                    BindingError::OriginNotAllowed => SecretOpenError::OriginNotAllowed,
                })?;
                Ok(BTreeMap::from([(
                    "token".to_owned(),
                    SecretValue::new(stored.token),
                )]))
            })
        }
    }

    /// Records the token it was handed.
    struct TokenProbe(Log);

    impl GuardrailDriver for TokenProbe {
        fn name(&self) -> &'static str {
            "token_probe"
        }

        fn supported_modes(&self) -> ModeSet {
            ModeSet::of(&Mode::ALL)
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
                let token = cx
                    .cfg
                    .secrets
                    .get("token")
                    .map(|secret| secret.expose().to_owned())
                    .unwrap_or_default();
                self.0
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(format!("token={token}"));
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

    struct World {
        rig: Rig,
        log: Log,
        org_a: OrgId,
        org_b: OrgId,
        own: CredentialId,
        other_org: CredentialId,
        wrong_origin: CredentialId,
    }

    fn world(unavailable: bool) -> World {
        let log: Log = Arc::default();
        let org_a = OrgId::new(Ulid::new());
        let org_b = OrgId::new(Ulid::new());
        let (own, other_org, wrong_origin) = (
            CredentialId::new(Ulid::new()),
            CredentialId::new(Ulid::new()),
            CredentialId::new(Ulid::new()),
        );
        let credential = |owner, origin: &str, token| StoredCredential {
            owner_org: Some(owner),
            allowed_origins: vec![origin.to_owned()],
            token,
        };
        let credentials = BTreeMap::from([
            (own, credential(org_a, HOST, "org-a-token")),
            (other_org, credential(org_b, HOST, "org-b-token")),
            (
                wrong_origin,
                credential(org_a, "https://elsewhere.example.test", "elsewhere-token"),
            ),
        ]);
        let mut rig = rig(vec![Arc::new(TokenProbe(Arc::clone(&log)))]);
        rig.runner = rig
            .runner
            .with_secrets(Arc::new(BoundInstanceSecrets::new(Arc::new(BoundStore {
                credentials,
                unavailable,
            }))));
        World {
            rig,
            log,
            org_a,
            org_b,
            own,
            other_org,
            wrong_origin,
        }
    }

    fn instance(org: OrgId, credential: CredentialId, failure: FailurePolicy) -> GuardrailInstance {
        GuardrailInstance {
            scope: IntegrationScope::Org(org),
            endpoint: Some(Url::parse(HOST).unwrap()),
            credential: Some(credential),
            ..local_instance(gid(1), "token_probe", failure)
        }
    }

    fn fail_open() -> FailurePolicy {
        policy(OnFail::Open, OnFail::Open, Duration::from_secs(5), 0)
    }

    #[tokio::test]
    async fn an_instance_gets_its_own_credential_opened_for_its_endpoint() {
        let w = world(false);
        let outcome = run_one(
            &w.rig,
            instance(w.org_a, w.own, closed()),
            &input(&["hello"]),
        )
        .await;
        assert!(outcome.verdict.is_ok());
        assert_eq!(logged(&w.log), vec!["token=org-a-token"]);
    }

    #[tokio::test]
    async fn a_credential_of_another_scope_is_refused_whatever_the_failure_policy_says() {
        let w = world(false);
        let outcome = run_one(
            &w.rig,
            instance(w.org_a, w.other_org, fail_open()),
            &input(&["hello"]),
        )
        .await;
        assert_eq!(refusal(&outcome).error.cause, DriverFailure::ForcedClosed);
        assert!(logged(&w.log).is_empty(), "the driver never ran");
        let outcome = run_one(
            &w.rig,
            instance(w.org_b, w.own, fail_open()),
            &input(&["hello"]),
        )
        .await;
        assert_eq!(refusal(&outcome).error.cause, DriverFailure::ForcedClosed);
        assert!(logged(&w.log).is_empty());
    }

    #[tokio::test]
    async fn an_endpoint_outside_the_credentials_origins_is_refused() {
        let w = world(false);
        let outcome = run_one(
            &w.rig,
            instance(w.org_a, w.wrong_origin, fail_open()),
            &input(&["hello"]),
        )
        .await;
        assert_eq!(refusal(&outcome).error.cause, DriverFailure::ForcedClosed);
        assert!(logged(&w.log).is_empty());
    }

    #[tokio::test]
    async fn an_unreachable_secret_backend_follows_the_on_unreachable_policy() {
        let w = world(true);
        let open = run_one(
            &w.rig,
            instance(w.org_a, w.own, fail_open()),
            &input(&["hello"]),
        )
        .await;
        assert!(open.verdict.is_ok(), "fail open lets the request through");
        assert!(logged(&w.log).is_empty(), "without a driver call");
        let closed_outcome = run_one(
            &w.rig,
            instance(w.org_a, w.own, closed()),
            &input(&["hello"]),
        )
        .await;
        assert_eq!(
            refusal(&closed_outcome).error.cause,
            DriverFailure::Unreachable
        );
    }
}
