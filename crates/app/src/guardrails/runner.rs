//! Guardrail execution (§8.20.2 execution order, §8.20.4 failure modes): runs the members of a
//! frozen set for one mode, folds every driver failure through the instance's policy, and
//! reports a verdict plus one result per member for the event and the metrics.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use futures_util::future::{BoxFuture, join, join_all};
use litellm_domain::alerting::AlertType;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::{
    DriverFailure, FailurePolicy, GuardrailStatus, GuardrailUnavailable, fold_failure,
};
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, LoggingScope, OversizeOutcome, RequestFacts, ScanScope, TextPath,
    TextRef, apply_oversize,
};
use litellm_domain::guardrails::mounts::{FrozenGuardrailSet, FrozenMember, order};
use litellm_domain::guardrails::retrieve::RetrieveTool;
use litellm_domain::guardrails::verdict::{
    AppliedEdits, BlockPresentation, BlockStatus, Blocked, Detection, Verdict,
};
use litellm_domain::ids::{CredentialId, GuardrailId, IntegrationId, ModelGroupId};
use litellm_domain::integrations::binding::ENDPOINT_KEY;
use litellm_domain::integrations::policy::ContentMode;
use litellm_domain::integrations::{IntegrationKind, IntegrationScope};
use litellm_domain::resilience::{
    Admit, BreakerSnapshot, BreakerState, GUARDRAIL_BREAKER, admit, begin_probe, record,
};
use litellm_domain::usage::GuardrailUnitName;
use litellm_ports::alerting::{OpsAlert, OpsAlertWriter};
use litellm_ports::clock::Clock;
use litellm_ports::egress::{
    Egress, EgressError, EgressProvider, EgressResponse, GuardrailRegistry,
};
use litellm_ports::guardrail::{
    GuardrailCx, GuardrailDriver, Metering, ModelCaller, PiiVault, ResolvedGuardrail, UnitMeter,
};
use litellm_ports::integration::IntegrationRecord;
use litellm_ports::plugin::VendorCall;
use litellm_ports::telemetry::ServiceMetrics;
use litellm_util::secret::SecretValue;
use tokio::time::Instant;
use url::Url;

use crate::integrations::{IntegrationSecrets, SecretOpenError};

const ATTACHMENTS_REASON: &str = "the request carries attachments this guardrail cannot scan";

/// A mounted guardrail with everything one call needs: its opened configuration, where its
/// vendor lives, and the failure and scan policies the instance was configured with.
#[derive(Debug, Clone)]
pub struct GuardrailInstance {
    pub cfg: ResolvedGuardrail,
    pub scope: IntegrationScope,
    pub endpoint: Option<Url>,
    pub credential: Option<CredentialId>,
    pub failure: FailurePolicy,
    pub scan: ScanScope,
    pub models: RequestModels,
    pub request: RequestFacts,
    /// What the request was masked with, shared by every instance of the request.
    pub vault: PiiVault,
}

/// How the drivers of one request reach a model: a caller that bills to the request's own scope.
#[derive(Clone)]
pub struct RequestModels(pub Arc<dyn ModelCaller>);

impl std::fmt::Debug for RequestModels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RequestModels")
    }
}

pub struct RunCtx<'a> {
    pub instances: &'a BTreeMap<GuardrailId, GuardrailInstance>,
    pub streaming: bool,
}

/// What one check decided, the only fact `include_guardrail_response` gives the caller
/// (A.3.13.5): never what the check found, where, or what the vendor answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CheckVerdict {
    Pass,
    Rewrite,
    Block,
}

impl CheckVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            CheckVerdict::Pass => "pass",
            CheckVerdict::Rewrite => "rewrite",
            CheckVerdict::Block => "block",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GuardrailResult {
    pub guardrail: GuardrailId,
    pub status: GuardrailStatus,
    /// `None` when the check did not run.
    pub verdict: Option<CheckVerdict>,
    pub took: Duration,
    pub detection: Option<Detection>,
    /// The units the driver reported the vendor billed for the check.
    pub units: BTreeMap<GuardrailUnitName, u64>,
    pub vendor: VendorCall,
}

/// A fail-closed refusal: 503 `guardrail_unavailable`, with the breaker's remaining open time
/// as `Retry-After` when the vendor call was skipped.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("guardrail {guardrail} unavailable")]
pub struct GuardrailRefusal {
    pub guardrail: GuardrailId,
    pub error: GuardrailUnavailable,
    pub retry_after: Option<Duration>,
}

/// `verdict` is `Block`, the first `Route`, or `Allow`. `edits` holds the cumulative rewrite of
/// the inspected texts that survived the run.
#[derive(Debug, Clone, PartialEq)]
pub struct RunOutcome {
    pub verdict: Result<Verdict, GuardrailRefusal>,
    pub edits: Option<AppliedEdits>,
    /// The retrieve tool a driver that declares `adds_tools` asked to have offered for the texts
    /// `edits` shortened; `None` when no edit survived the run.
    pub retrieval: Option<RetrieveTool>,
    pub results: Vec<GuardrailResult>,
}

/// Vendor-less drivers still receive an `Egress`; every request through it is refused.
struct NoEgress;

impl Egress for NoEgress {
    fn send<'a>(
        &'a self,
        _req: http::Request<Bytes>,
    ) -> BoxFuture<'a, Result<EgressResponse, EgressError>> {
        Box::pin(async { Err(EgressError::Policy) })
    }
}

enum Step {
    NotRun,
    Done {
        verdict: Verdict,
        floor: Option<GuardrailStatus>,
    },
    Failed {
        result: Result<Verdict, GuardrailUnavailable>,
        status: GuardrailStatus,
        retry_after: Option<Duration>,
    },
}

struct Evaluated {
    guardrail: GuardrailId,
    driver: Option<&'static str>,
    policy: FailurePolicy,
    took: Duration,
    step: Step,
    units: BTreeMap<GuardrailUnitName, u64>,
    called: bool,
}

struct Acc {
    working: GuardrailInput,
    edits: BTreeMap<TextPath, String>,
    dropped: BTreeSet<TextPath>,
    retrieval: Option<RetrieveTool>,
    route: Option<ModelGroupId>,
    results: Vec<GuardrailResult>,
}

enum Flow {
    Continue,
    Stop(Result<Verdict, GuardrailRefusal>),
}

fn may_modify(mode: Mode) -> bool {
    matches!(
        mode,
        Mode::PreCall
            | Mode::PostCall
            | Mode::PreMcpCall
            | Mode::PostMcpCall
            | Mode::RealtimeInputTranscription
    )
}

fn lift(status: GuardrailStatus, floor: Option<GuardrailStatus>) -> GuardrailStatus {
    match (status, floor) {
        (GuardrailStatus::Success, Some(floor)) => floor,
        (status, _) => status,
    }
}

fn org_of(scope: &IntegrationScope) -> Option<litellm_domain::ids::OrgId> {
    match scope {
        IntegrationScope::Global => None,
        IntegrationScope::Org(org)
        | IntegrationScope::Team { org, .. }
        | IntegrationScope::Key { org, .. } => Some(*org),
    }
}

pub struct GuardrailRunner {
    registry: Arc<dyn GuardrailRegistry>,
    egress: Arc<dyn EgressProvider>,
    ops: Arc<dyn OpsAlertWriter>,
    metrics: Arc<dyn ServiceMetrics>,
    clock: Arc<dyn Clock>,
    secrets: Option<Arc<dyn InstanceSecrets>>,
    breakers: Mutex<BTreeMap<GuardrailId, BreakerSnapshot>>,
}

/// Opens the secrets of an instance's credential, bound to the instance's own scope and endpoint.
pub trait InstanceSecrets: Send + Sync {
    fn open<'a>(
        &'a self,
        instance: &'a GuardrailInstance,
    ) -> BoxFuture<'a, Result<BTreeMap<String, SecretValue>, SecretOpenError>>;
}

/// [`InstanceSecrets`] over the secrets of integrations: the credential must belong to the
/// instance's scope and name the instance's endpoint as an allowed origin.
pub struct BoundInstanceSecrets {
    secrets: Arc<dyn IntegrationSecrets>,
}

impl BoundInstanceSecrets {
    pub fn new(secrets: Arc<dyn IntegrationSecrets>) -> BoundInstanceSecrets {
        BoundInstanceSecrets { secrets }
    }
}

impl InstanceSecrets for BoundInstanceSecrets {
    fn open<'a>(
        &'a self,
        instance: &'a GuardrailInstance,
    ) -> BoxFuture<'a, Result<BTreeMap<String, SecretValue>, SecretOpenError>> {
        Box::pin(async move {
            let config = match &instance.endpoint {
                Some(endpoint) => serde_json::json!({ ENDPOINT_KEY: endpoint.as_str() }),
                None => serde_json::Value::Null,
            };
            let record = IntegrationRecord {
                id: IntegrationId::new(instance.cfg.id.ulid()),
                kind: IntegrationKind::GenericApi,
                scope: instance.scope,
                name: String::new(),
                enabled: true,
                config,
                credential_id: instance.credential,
                event_kinds: Vec::new(),
                suppress_inherited: false,
                content: ContentMode::None,
                version: 0,
                created_by: String::new(),
            };
            self.secrets.open(&record).await
        })
    }
}

impl GuardrailRunner {
    pub fn new(
        registry: Arc<dyn GuardrailRegistry>,
        egress: Arc<dyn EgressProvider>,
        ops: Arc<dyn OpsAlertWriter>,
        metrics: Arc<dyn ServiceMetrics>,
        clock: Arc<dyn Clock>,
    ) -> GuardrailRunner {
        GuardrailRunner {
            registry,
            egress,
            ops,
            metrics,
            clock,
            secrets: None,
            breakers: Mutex::new(BTreeMap::new()),
        }
    }

    /// Opens each instance's credential before its driver is called.
    pub fn with_secrets(mut self, secrets: Arc<dyn InstanceSecrets>) -> GuardrailRunner {
        self.secrets = Some(secrets);
        self
    }

    /// Serial members run first in set order and each sees its predecessors' edits. Parallel
    /// members then run concurrently on the result, and `scan_raw_request` members run beside
    /// them on the original input with their edits discarded.
    pub async fn run(
        &self,
        set: &FrozenGuardrailSet,
        mode: Mode,
        input: &GuardrailInput,
        ctx: &RunCtx<'_>,
    ) -> RunOutcome {
        let exec = order(set);
        let mut acc = Acc {
            working: input.clone(),
            edits: BTreeMap::new(),
            dropped: BTreeSet::new(),
            retrieval: None,
            route: None,
            results: Vec::new(),
        };
        for member in &exec.serial {
            let evaluated = self.evaluate(member, mode, &acc.working, ctx).await;
            if let Flow::Stop(verdict) = self.absorb(&mut acc, evaluated, mode, true) {
                return finish(acc, verdict);
            }
        }
        let (parallel, raw) = join(
            join_all(
                exec.parallel
                    .iter()
                    .map(|member| self.evaluate(member, mode, &acc.working, ctx)),
            ),
            join_all(
                exec.raw_snapshot
                    .iter()
                    .map(|member| self.evaluate(member, mode, input, ctx)),
            ),
        )
        .await;
        let mut stop = None;
        let absorbed = parallel
            .into_iter()
            .map(|ev| (ev, true))
            .chain(raw.into_iter().map(|ev| (ev, false)));
        for (evaluated, apply) in absorbed {
            if let Flow::Stop(verdict) = self.absorb(&mut acc, evaluated, mode, apply)
                && stop.is_none()
            {
                stop = Some(verdict);
            }
        }
        let verdict = stop.unwrap_or_else(|| Ok(acc.route.map_or(Verdict::Allow, Verdict::Route)));
        finish(acc, verdict)
    }

    async fn evaluate(
        &self,
        member: &FrozenMember,
        mode: Mode,
        input: &GuardrailInput,
        ctx: &RunCtx<'_>,
    ) -> Evaluated {
        let started = Instant::now();
        let guardrail = member.guardrail;
        let Some(instance) = ctx.instances.get(&guardrail) else {
            tracing::error!(%guardrail, "mounted guardrail has no instance");
            return refused_unconfigured(guardrail, started);
        };
        let Some(driver) = self.registry.driver(&instance.cfg.driver) else {
            tracing::error!(%guardrail, driver = %instance.cfg.driver, "no driver is registered for the instance");
            return refused_unconfigured(guardrail, started);
        };
        let meter = UnitMeter::default();
        let step = if self.skips(driver.as_ref(), instance, mode, input, ctx) {
            Step::NotRun
        } else {
            self.checked(&driver, instance, (mode, &meter), input).await
        };
        Evaluated {
            guardrail,
            driver: Some(driver.name()),
            policy: instance.failure,
            took: started.elapsed(),
            step,
            called: meter.called(),
            units: meter.take(),
        }
    }

    /// The metrics the checks of this runner report to.
    pub fn metrics(&self) -> Arc<dyn ServiceMetrics> {
        Arc::clone(&self.metrics)
    }

    /// How the driver of `instance` is metered, if it costs money.
    pub fn metering(&self, instance: &GuardrailInstance) -> Option<Metering> {
        self.registry
            .driver(&instance.cfg.driver)
            .and_then(|driver| driver.metering(&instance.cfg).metered())
    }

    /// The retrieve tool `instance` asks the gateway to offer for the texts it shortens.
    pub fn retrieve_tool(&self, instance: &GuardrailInstance) -> Option<RetrieveTool> {
        self.registry
            .driver(&instance.cfg.driver)
            .filter(|driver| driver.capabilities().adds_tools)
            .and_then(|driver| driver.retrieve_tool(&instance.cfg))
    }

    /// Whether `instance` masks into the request's vault and restores the response from it.
    pub fn restores(&self, instance: &GuardrailInstance) -> bool {
        self.registry
            .driver(&instance.cfg.driver)
            .is_some_and(|driver| driver.restores(&instance.cfg))
    }

    fn skips(
        &self,
        driver: &dyn GuardrailDriver,
        instance: &GuardrailInstance,
        mode: Mode,
        input: &GuardrailInput,
        ctx: &RunCtx<'_>,
    ) -> bool {
        let logging_mismatch = mode == Mode::LoggingOnly
            && match (instance.scan.logging_only_scope, input.direction) {
                (Some(LoggingScope::Input), Direction::Response)
                | (Some(LoggingScope::Output), Direction::Request) => true,
                (Some(_) | None, _) => false,
            };
        !driver.supported_modes().contains(mode)
            || !instance.scan.stream_scope.applies(ctx.streaming)
            || logging_mismatch
    }

    async fn checked(
        &self,
        driver: &Arc<dyn GuardrailDriver>,
        instance: &GuardrailInstance,
        (mode, meter): (Mode, &UnitMeter),
        input: &GuardrailInput,
    ) -> Step {
        let (scanned, floor) = match self.bounded(
            driver.name(),
            driver.default_max_input_chars(),
            instance,
            input,
        ) {
            Ok(bounded) => bounded,
            Err(step) => return *step,
        };
        let floor = if scanned.unscannable.is_empty() {
            floor
        } else if instance.scan.skip_unscannable_attachments {
            tracing::warn!(
                guardrail = %instance.cfg.id,
                attachments = scanned.unscannable.len(),
                "letting attachments through unscanned"
            );
            floor.or(Some(GuardrailStatus::Flagged))
        } else {
            return Step::Done {
                verdict: Verdict::Block(Blocked {
                    guardrail: driver.name().to_owned(),
                    reason: ATTACHMENTS_REASON.to_owned(),
                    categories: Vec::new(),
                    detection: None,
                    presentation: BlockPresentation::Error {
                        status: BlockStatus::BadRequest,
                    },
                }),
                floor: None,
            };
        };
        match self
            .call_driver(driver, instance, (mode, meter), &scanned)
            .await
        {
            Ok(verdict) => Step::Done { verdict, floor },
            Err((failure, retry_after)) => failed(failure, &instance.failure, retry_after),
        }
    }

    /// Applies `max_input_chars` (D23): an oversize input is refused, cut to its prefix with a
    /// `flagged` floor, or skipped, never passed on with an unscanned tail.
    fn bounded<'a>(
        &self,
        driver: &'static str,
        default_cap: Option<usize>,
        instance: &GuardrailInstance,
        input: &'a GuardrailInput,
    ) -> Result<(Cow<'a, GuardrailInput>, Option<GuardrailStatus>), Box<Step>> {
        let scan = ScanScope {
            max_input_chars: instance.scan.max_input_chars.or(default_cap),
            ..instance.scan.clone()
        };
        if scan
            .max_input_chars
            .is_none_or(|max| input.text_chars() <= max)
        {
            return Ok((Cow::Borrowed(input), None));
        }
        let outcome = apply_oversize(input.clone(), &scan);
        let floor = outcome.status_floor();
        match outcome {
            OversizeOutcome::Within(_) => Ok((Cow::Borrowed(input), None)),
            OversizeOutcome::Prefix { input, .. } => {
                self.metrics.oversize_input(driver);
                Ok((Cow::Owned(input), floor))
            }
            OversizeOutcome::Skipped { .. } => {
                self.metrics.oversize_input(driver);
                Err(Box::new(Step::NotRun))
            }
            OversizeOutcome::Refuse => {
                self.metrics.oversize_input(driver);
                Err(Box::new(failed(
                    DriverFailure::ForcedClosed,
                    &instance.failure,
                    None,
                )))
            }
        }
    }

    /// Calls the driver, retrying transport failures `num_retries` times, each on a freshly
    /// requested egress handle. An open breaker answers without calling the vendor.
    async fn call_driver(
        &self,
        driver: &Arc<dyn GuardrailDriver>,
        instance: &GuardrailInstance,
        (mode, units): (Mode, &UnitMeter),
        input: &GuardrailInput,
    ) -> Result<Verdict, (DriverFailure, Option<Duration>)> {
        let id = instance.cfg.id;
        let attempts = u32::from(instance.failure.num_retries()) + 1;
        let mut last = DriverFailure::Unreachable;
        let opened = self.opened(instance).await.map_err(|f| (f, None))?;
        for _ in 0..attempts {
            if let Admit::No { retry_after } = self.admit(id) {
                return Err((DriverFailure::Unreachable, Some(retry_after)));
            }
            let egress = self
                .egress_for(instance)
                .map_err(|e| (e.driver_failure(), None))?;
            let cx = GuardrailCx {
                cfg: &opened,
                mode,
                input,
                request: &instance.request,
                now: self.clock.now(),
                egress: egress.as_ref(),
                models: instance.models.0.as_ref(),
                units,
                vault: &instance.vault,
            };
            units.mark_called();
            let result = tokio::time::timeout(instance.failure.timeout(), driver.check(&cx))
                .await
                .unwrap_or(Err(DriverFailure::Unreachable));
            let unreachable = matches!(result, Err(DriverFailure::Unreachable));
            self.settle_breaker(instance, driver.name(), !unreachable)
                .await;
            match result {
                Err(DriverFailure::Unreachable) => last = DriverFailure::Unreachable,
                other => return other.map_err(|failure| (failure, None)),
            }
        }
        Err((last, None))
    }

    /// The instance's configuration with its credential opened. An instance whose credential is not
    /// its own, or not usable at its endpoint, is refused whatever its failure policy says.
    async fn opened<'a>(
        &self,
        instance: &'a GuardrailInstance,
    ) -> Result<Cow<'a, ResolvedGuardrail>, DriverFailure> {
        let Some(secrets) = &self.secrets else {
            return Ok(Cow::Borrowed(&instance.cfg));
        };
        match secrets.open(instance).await {
            Ok(opened) => Ok(Cow::Owned(ResolvedGuardrail {
                secrets: opened,
                ..instance.cfg.clone()
            })),
            Err(SecretOpenError::Unavailable) => Err(DriverFailure::Unreachable),
            Err(error) => {
                tracing::error!(guardrail = %instance.cfg.id, %error, "guardrail credential refused");
                Err(DriverFailure::ForcedClosed)
            }
        }
    }

    fn egress_for(&self, instance: &GuardrailInstance) -> Result<Arc<dyn Egress>, EgressError> {
        match &instance.endpoint {
            Some(endpoint) => {
                self.egress
                    .egress_for(&instance.scope, endpoint, instance.credential)
            }
            None => Ok(Arc::new(NoEgress)),
        }
    }

    fn admit(&self, id: GuardrailId) -> Admit {
        let now = self.clock.now();
        let mut breakers = self.breakers.lock().unwrap_or_else(PoisonError::into_inner);
        let snapshot = breakers.get(&id).copied().unwrap_or_default();
        let verdict = admit(&snapshot, now, &GUARDRAIL_BREAKER);
        if verdict == Admit::Probe {
            breakers.insert(id, begin_probe(snapshot, now, &GUARDRAIL_BREAKER));
        }
        verdict
    }

    async fn settle_breaker(&self, instance: &GuardrailInstance, driver: &str, ok: bool) {
        let opened = {
            let now = self.clock.now();
            let mut breakers = self.breakers.lock().unwrap_or_else(PoisonError::into_inner);
            let before = breakers.get(&instance.cfg.id).copied().unwrap_or_default();
            let after = record(before, now, ok, &GUARDRAIL_BREAKER);
            breakers.insert(instance.cfg.id, after);
            before.state != BreakerState::Open && after.state == BreakerState::Open
        };
        if opened {
            self.alert_breaker_open(instance, driver).await;
        }
    }

    async fn alert_breaker_open(&self, instance: &GuardrailInstance, driver: &str) {
        let alert = OpsAlert {
            alert_type: AlertType::GuardrailUnavailable,
            level: AlertType::GuardrailUnavailable.default_level(),
            org: org_of(&instance.scope),
            summary: format!("guardrail circuit breaker opened for driver {driver}"),
            detail: serde_json::json!({
                "guardrail_id": instance.cfg.id.to_string(),
                "driver": driver,
            }),
        };
        if let Err(err) = self.ops.emit(&alert).await {
            tracing::warn!(guardrail = %instance.cfg.id, error = %err, "guardrail ops alert was not written");
        }
    }

    fn absorb(&self, acc: &mut Acc, ev: Evaluated, mode: Mode, apply: bool) -> Flow {
        let Evaluated {
            guardrail,
            driver,
            policy,
            took,
            step,
            units,
            called,
        } = ev;
        let mut detection = None;
        let failed = matches!(step, Step::Failed { .. });
        let may_add_tools = driver.is_some_and(|name| {
            self.registry
                .driver(name)
                .is_some_and(|driver| driver.capabilities().adds_tools)
        });
        let (status, flow) = match step {
            Step::NotRun => (GuardrailStatus::NotRun, Flow::Continue),
            Step::Failed {
                result,
                status,
                retry_after,
            } => {
                tracing::warn!(%guardrail, status = status.as_str(), "guardrail did not complete");
                (status, failure_flow(guardrail, result, retry_after))
            }
            Step::Done { verdict, floor } => {
                let (status, flow) = self.absorb_verdict(
                    acc,
                    (guardrail, &policy, may_add_tools),
                    verdict,
                    (mode, apply),
                    &mut detection,
                );
                (lift(status, floor), flow)
            }
        };
        if let Some(driver) = driver {
            self.metrics.guardrail(driver, mode, status, took);
        }
        // A check that stops the run refused the request (a block, or a fail-closed failure); an
        // intervention that lets the run go on changed the request (edits, or a route).
        let verdict = match (&flow, status) {
            (_, GuardrailStatus::NotRun) => None,
            (Flow::Stop(_), _) => Some(CheckVerdict::Block),
            (Flow::Continue, GuardrailStatus::Intervened) => Some(CheckVerdict::Rewrite),
            (Flow::Continue, _) => Some(CheckVerdict::Pass),
        };
        acc.results.push(GuardrailResult {
            guardrail,
            status,
            verdict,
            took,
            detection,
            units,
            vendor: match (called, failed) {
                (false, _) => VendorCall::NotCalled,
                (true, true) => VendorCall::Failed,
                (true, false) => VendorCall::Completed,
            },
        });
        flow
    }

    fn absorb_verdict(
        &self,
        acc: &mut Acc,
        (guardrail, policy, may_add_tools): (GuardrailId, &FailurePolicy, bool),
        verdict: Verdict,
        (mode, apply): (Mode, bool),
        detection: &mut Option<Detection>,
    ) -> (GuardrailStatus, Flow) {
        match verdict {
            Verdict::Allow => (GuardrailStatus::Success, Flow::Continue),
            Verdict::Flag(found) => {
                *detection = Some(found);
                (GuardrailStatus::Flagged, Flow::Continue)
            }
            Verdict::Block(blocked) if mode == Mode::LoggingOnly => {
                *detection = blocked.detection;
                (GuardrailStatus::Flagged, Flow::Continue)
            }
            Verdict::Block(blocked) => {
                *detection = blocked.detection.clone();
                (
                    GuardrailStatus::Intervened,
                    Flow::Stop(Ok(Verdict::Block(blocked))),
                )
            }
            Verdict::Route(group) if apply && mode == Mode::PreCall => {
                acc.route.get_or_insert(group);
                (GuardrailStatus::Intervened, Flow::Continue)
            }
            Verdict::Route(_) => (GuardrailStatus::Flagged, Flow::Continue),
            Verdict::Modify(_) if !apply => (GuardrailStatus::Flagged, Flow::Continue),
            Verdict::Modify(_) if !may_modify(mode) => {
                tracing::warn!(guardrail = %guardrail, mode = mode.name(), "edits are not honoured in this mode");
                (GuardrailStatus::Flagged, Flow::Continue)
            }
            Verdict::Modify(edits) => match edits.apply_for(&acc.working, may_add_tools) {
                Ok((applied, retrieval)) => {
                    merge_edits(acc, applied);
                    if let Some(tool) = retrieval {
                        acc.retrieval.get_or_insert(tool);
                    }
                    (GuardrailStatus::Intervened, Flow::Continue)
                }
                Err(err) => {
                    tracing::warn!(guardrail = %guardrail, error = %err, "guardrail edits were refused");
                    let (result, status) = fold_failure(DriverFailure::Error, policy);
                    (status, failure_flow(guardrail, result, None))
                }
            },
        }
    }
}

fn refused_unconfigured(guardrail: GuardrailId, started: Instant) -> Evaluated {
    let policy = FailurePolicy::default();
    Evaluated {
        guardrail,
        driver: None,
        policy,
        took: started.elapsed(),
        step: failed(DriverFailure::ForcedClosed, &policy, None),
        units: BTreeMap::new(),
        called: false,
    }
}

fn failed(failure: DriverFailure, policy: &FailurePolicy, retry_after: Option<Duration>) -> Step {
    let (result, status) = fold_failure(failure, policy);
    Step::Failed {
        result,
        status,
        retry_after,
    }
}

fn failure_flow(
    guardrail: GuardrailId,
    result: Result<Verdict, GuardrailUnavailable>,
    retry_after: Option<Duration>,
) -> Flow {
    match result {
        Ok(_) => Flow::Continue,
        Err(error) => Flow::Stop(Err(GuardrailRefusal {
            guardrail,
            error,
            retry_after,
        })),
    }
}

fn merge_edits(acc: &mut Acc, applied: AppliedEdits) {
    acc.working
        .tools
        .retain(|tool| !applied.dropped.contains(&tool.path));
    acc.working
        .tool_calls
        .retain(|call| !applied.dropped.contains(&call.path));
    acc.dropped.extend(applied.dropped);
    for edit in applied.texts {
        if let Some(slot) = acc.working.texts.iter_mut().find(|t| t.path == edit.path) {
            slot.text.clone_from(&edit.text);
        }
        acc.edits.insert(edit.path, edit.text);
    }
}

fn finish(acc: Acc, verdict: Result<Verdict, GuardrailRefusal>) -> RunOutcome {
    let edits =
        ((!acc.edits.is_empty() || !acc.dropped.is_empty()) && verdict.is_ok()).then(|| {
            AppliedEdits {
                texts: acc
                    .edits
                    .into_iter()
                    .map(|(path, text)| TextRef { path, text })
                    .collect(),
                dropped: acc.dropped.into_iter().collect(),
            }
        });
    let retrieval = acc.retrieval.filter(|_| edits.is_some());
    RunOutcome {
        verdict,
        edits,
        retrieval,
        results: acc.results,
    }
}
