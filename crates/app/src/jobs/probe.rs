//! Active probing (design §8.3, §8.16; plan Task 32, D36): a group whose routing policy sets a
//! `probe_interval_s` has its cooling-down deployments probed, once per interval, with the
//! smallest real call the adapter serves. The probe takes the deployment's single probe right
//! (the same one a request would take), so it never races a request for it, and reports its
//! result to the shared health state, which is the only effect it has on routing.
//!
//! A probe is a real call and is billed as one: an operation with `origin = system` attributed
//! to the system team of the deployment's owner (`platform-system` for a gateway-wide deployment,
//! `org-system` for an organization's own), admitted without budget scopes, so no tenant budget
//! constrains it and none pays for it. It goes through the billing ledger directly rather than
//! `AdmissionService`, which is the admission of a key's request: a probe holds no key or team
//! principal and must not take a tenant's rate limit or concurrency permit.
//!
//! A probe never leaves anything open. Everything it needs (adapter, credentials, cost bound,
//! system team) is gathered before the probe right is taken, so a probe that cannot be billed is
//! not sent and does not hold the right. A probe that fails upstream settles as `ProvenZero`: the
//! call is one token, and an uncertain operation would count toward the deployment's backlog and
//! block the tenants that use it (D9).

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use bytes::Bytes;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::billing::{
    CallEnd, ChargePolicy, OperationRole, SettlementContract, Slot, UsageOrigin,
};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{InstanceId, ModelGroupId, OperationId, RequestId};
use litellm_domain::resource::ResourceRef;
use litellm_domain::router::cooldown::{FailureClass, MinuteStats, counts_toward_failure_rate};
use litellm_domain::router::health::HealthState;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_ports::billing::{
    AdmissionBatch, Attribution, BillingRepo, Lease, OperationKey, OperationSpec, PeriodAnchor,
    SettlementBatch, SystemTeam, SystemTeamRepo,
};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::health::{HealthKey, HealthReport, HealthStore, ProbeResult};
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::provider::{
    Call, ChatProvider, DeploymentView, EmbeddingsProvider, FrozenBody, FrozenRequest, Outcome,
    ProviderId, ProviderPorts, ProviderRegistry, ResolvedCredentials, UpstreamError,
    upstream_model_of,
};
use litellm_protocol::{chat, embeddings};
use serde_json::json;
use tokio_util::sync::CancellationToken;
use url::Url;

use super::{Job, RunFailure, Schedule, Target, targets};
use crate::billing::{Pricing, settle_item_for_end};
use crate::catalog::lookup;
use crate::config::{Snapshot, SnapshotHandle};
use crate::inference::{CredentialResolver, completed};

const ACTIVE_PROBE: JobName = JobName("active_probe");
const EVENT: &str = "active_probe_failed";

/// How often the job looks for groups whose probe interval has passed.
pub const PROBE_TICK: Duration = Duration::from_secs(5);
/// Longest one probe call may take.
const PROBE_TIMEOUT: Duration = Duration::from_secs(30);
/// How long a probe holds the probe right: longer than the call and its ledger writes.
const PROBE_RIGHT_TTL: Duration = Duration::from_secs(120);
const PROBE_PROMPT: &str = "ping";
const PROBE_MAX_TOKENS: u64 = 1;

/// The services a probe uses.
pub struct ProbeServices<B, T> {
    pub snapshot: SnapshotHandle,
    pub providers: Arc<ProviderRegistry>,
    pub credentials: Arc<dyn CredentialResolver>,
    pub health: Arc<dyn HealthStore>,
    pub billing: B,
    pub teams: T,
    pub clock: Arc<dyn Clock>,
    pub ids: Arc<dyn IdGen>,
    pub instance: InstanceId,
}

/// Probes the cooling-down deployments of the groups that ask for it (leader-elected, admin
/// only). The time of each group's last probe is kept in memory: a newly elected leader probes
/// at once, which costs at most one extra call.
pub struct ActiveProbe<B, T> {
    services: ProbeServices<B, T>,
    last: Mutex<HashMap<ModelGroupId, jiff::Timestamp>>,
}

impl<B, T> ActiveProbe<B, T> {
    pub fn new(services: ProbeServices<B, T>) -> ActiveProbe<B, T> {
        ActiveProbe {
            services,
            last: Mutex::new(HashMap::new()),
        }
    }

    /// Records that a probe of `group` was made at `now`.
    fn mark(&self, group: ModelGroupId, now: jiff::Timestamp) {
        self.last
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(group, now);
    }

    /// The targets of the groups whose interval has passed since their last probe. Groups that
    /// left the snapshot are forgotten.
    fn due<'a>(&self, all: Vec<Target<'a>>, now: jiff::Timestamp) -> Vec<Target<'a>> {
        let mut last = self.last.lock().unwrap_or_else(PoisonError::into_inner);
        let present: BTreeSet<ModelGroupId> = all.iter().map(|target| target.group.id).collect();
        last.retain(|group, _| present.contains(group));
        all.into_iter()
            .filter(|target| target.group.kind == ModelGroupKind::Exact)
            .filter(|target| {
                let Some(interval) = target.settings.routing.probe_interval_s else {
                    return false;
                };
                last.get(&target.group.id).is_none_or(|at| {
                    now.as_second().saturating_sub(at.as_second()) >= i64::from(interval.get())
                })
            })
            .collect()
    }
}

/// The price version the probes are settled under: the active catalog and the newest override
/// revision of the snapshot (the pipeline's rule).
fn price_version(snapshot: &Snapshot) -> Option<PriceVersion> {
    let catalog = snapshot.global.active_catalog.as_ref()?;
    Some(PriceVersion {
        catalog: catalog.id,
        overrides: OverridesRevision(snapshot.global.overrides_revision),
    })
}

/// The smallest call a provider serves: one token of chat, else a one-word embedding.
enum Ping {
    Chat(Arc<dyn ChatProvider>, Box<chat::Request>),
    Embeddings(Arc<dyn EmbeddingsProvider>, Box<embeddings::Request>),
}

fn frozen(body: FrozenBody) -> FrozenRequest {
    FrozenRequest {
        body,
        raw: Bytes::new(),
        input_tokens: None,
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    }
}

impl Ping {
    fn of(ports: &ProviderPorts, model: &str) -> Option<(Ping, FrozenRequest)> {
        if let Some(port) = &ports.chat {
            let request: chat::Request = serde_json::from_value(json!({
                "model": model,
                "messages": [{ "role": "user", "content": PROBE_PROMPT }],
                "max_tokens": PROBE_MAX_TOKENS,
                "stream": false,
            }))
            .ok()?;
            let body = frozen(FrozenBody::Chat(request.clone()));
            return Some((Ping::Chat(Arc::clone(port), Box::new(request)), body));
        }
        let port = ports.embeddings.as_ref()?;
        let request: embeddings::Request =
            serde_json::from_value(json!({ "model": model, "input": PROBE_PROMPT })).ok()?;
        let body = frozen(FrozenBody::Embeddings(request.clone()));
        Some((Ping::Embeddings(Arc::clone(port), Box::new(request)), body))
    }

    /// Sends the call; the usage the upstream reported.
    async fn send(
        self,
        deployment: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        timeouts: Timeouts,
    ) -> Result<Usage, UpstreamError> {
        let span = tracing::info_span!("active_probe_call", deployment = %deployment.row.id);
        let started = Instant::now();
        let cx = CallCx {
            deployment,
            credentials,
            timeouts,
            request_budget: started.checked_add(PROBE_TIMEOUT).unwrap_or(started),
            span: &span,
        };
        let sent = async {
            match self {
                Ping::Chat(port, request) => match port.chat(cx.call(*request)).await? {
                    Outcome::Complete(_, usage) => Ok(usage),
                    Outcome::Stream(_) => Err(upstream_failure(UpstreamErrorClass::Server)),
                },
                Ping::Embeddings(port, request) => {
                    port.embed(cx.call(*request)).await.map(|(_, usage)| usage)
                }
            }
        };
        tokio::time::timeout(PROBE_TIMEOUT, sent)
            .await
            .unwrap_or_else(|_| Err(upstream_failure(UpstreamErrorClass::Timeout)))
    }
}

/// What every call of one probe shares.
struct CallCx<'a> {
    deployment: &'a DeploymentView<'a>,
    credentials: &'a ResolvedCredentials,
    timeouts: Timeouts,
    request_budget: Instant,
    span: &'a tracing::Span,
}

impl<'a> CallCx<'a> {
    fn call<R>(&self, request: R) -> Call<'a, R> {
        Call {
            request,
            deployment: self.deployment,
            credentials: self.credentials,
            timeouts: self.timeouts,
            request_budget: self.request_budget,
            cancel: CancellationToken::new(),
            span: self.span,
            attempt_index: 0,
            session_id: None,
        }
    }
}

fn upstream_failure(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: true,
    }
}

/// Everything one probe needs, gathered before the probe right is taken.
struct Prepared {
    ping: Ping,
    base: Url,
    bound: UpperBound,
    team: SystemTeam,
    credentials: ResolvedCredentials,
}

/// What a probe sent and settled; `upstream` is `None` when the call was never sent.
struct Ran {
    upstream: Option<Result<(), UpstreamError>>,
    ledger: Result<(), String>,
}

impl Ran {
    fn unsent(reason: impl Into<String>) -> Ran {
        Ran {
            upstream: None,
            ledger: Err(reason.into()),
        }
    }
}

/// The result a probe reports: an error the request itself earns (a 4xx) shows the deployment
/// up.
fn probe_result(error: &UpstreamError, cooldown_ms: u64) -> ProbeResult {
    if counts_toward_failure_rate(FailureClass::from(error.class)) {
        ProbeResult::Failed { cooldown_ms }
    } else {
        ProbeResult::Succeeded
    }
}

/// The dispatched probe operation: what its settlement needs.
struct Dispatch {
    op: OperationId,
    event_at: jiff::Timestamp,
    lease: Lease,
}

impl<B: BillingRepo, T: SystemTeamRepo> ActiveProbe<B, T> {
    /// The adapter, the call, its cost bound, the system team and the credentials of `target`;
    /// the reason when any is missing.
    async fn prepare(&self, target: &Target<'_>, price: PriceVersion) -> Result<Prepared, String> {
        let services = &self.services;
        let row = target.deployment;
        let base = target.base_url().ok_or("the deployment has no URL")?;
        let ports = services
            .providers
            .get(&ProviderId(row.provider.clone()))
            .ok_or("no adapter serves the provider")?;
        let model = upstream_model_of(row, None).into_owned();
        let (ping, request) =
            Ping::of(ports, &model).ok_or("the provider serves neither chat nor embeddings")?;
        let view = DeploymentView {
            row,
            captured_model: None,
            base_url: &base,
            provider_params: &row.params.provider,
        };
        let bound = ports
            .bound
            .bound(&view, &request, &price)
            .map_err(|unboundable| format!("the call cannot be bounded: {unboundable}"))?;
        let team = services
            .teams
            .system_team(row.owner_org)
            .await
            .map_err(|error| format!("system team: {error}"))?
            .ok_or("the owner has no system team")?;
        let credentials = services
            .credentials
            .resolve(row, None)
            .await
            .map_err(|error| format!("credentials: {error}"))?;
        Ok(Prepared {
            ping,
            base,
            bound,
            team,
            credentials,
        })
    }

    /// The admission of one probe: no budget scope, so no tenant limit applies.
    fn batch(&self, p: &Prepared, target: &Target<'_>, key: OperationKey) -> AdmissionBatch {
        AdmissionBatch {
            request_id: key.request_id,
            anchor: PeriodAnchor::Transaction,
            attribution: Attribution {
                org: p.team.org,
                team: p.team.team,
                project: None,
                key: None,
                user: None,
                membership: None,
                end_user: None,
                tags: Vec::new(),
            },
            budgets: Vec::new(),
            ops: vec![OperationSpec {
                key,
                role: OperationRole::Primary,
                parent: None,
                origin: UsageOrigin::System,
                resource: ResourceRef::ModelGroup(target.group.id),
                deployment: Some(target.deployment.id),
                provider: Some(target.deployment.provider.clone()),
                contract: SettlementContract::Metered,
                charge: ChargePolicy::Billable,
                bound: p.bound.clone(),
            }],
        }
    }

    /// Admits and dispatches the probe operation.
    async fn open(&self, p: &Prepared, target: &Target<'_>) -> Result<Dispatch, String> {
        let services = &self.services;
        let key = OperationKey {
            request_id: RequestId::from_ulid(services.ids.ulid()),
            attempt_index: 0,
            part_index: 0,
            slot: Slot::PRIMARY,
        };
        let admitted = services
            .billing
            .admit(self.batch(p, target, key))
            .await
            .map_err(|error| format!("admission: {error}"))?;
        let op = admitted
            .ops
            .into_iter()
            .find(|op| op.key == key)
            .ok_or("the probe operation was not admitted")?;
        let dispatched = services
            .billing
            .dispatch(&[op.id], services.instance)
            .await
            .map_err(|error| format!("dispatch: {error}"))?;
        Ok(Dispatch {
            op: op.id,
            event_at: op.event_at,
            lease: dispatched.lease,
        })
    }

    /// One probe of a deployment that holds its probe right: admission, the call, settlement.
    async fn execute(
        &self,
        snapshot: &Snapshot,
        target: &Target<'_>,
        price: PriceVersion,
        p: Prepared,
    ) -> Ran {
        let dispatch = match self.open(&p, target).await {
            Ok(dispatch) => dispatch,
            Err(reason) => return Ran::unsent(reason),
        };
        let row = target.deployment;
        let view = DeploymentView {
            row,
            captured_model: None,
            base_url: &p.base,
            provider_params: &row.params.provider,
        };
        let timeouts = probe_timeouts(target.settings.routing.timeouts.timeouts);
        let sent = p.ping.send(&view, &p.credentials, timeouts).await;
        let (end, usage) = match &sent {
            Ok(usage) => (completed(usage), usage.clone()),
            Err(_) => (
                CallEnd::ErrorBeforeCommit {
                    no_charge_declared: true,
                },
                Usage::estimated(),
            ),
        };
        let detail = UsageDetail::Llm {
            requested_group: target.group.id,
            served_group: target.group.id,
            deployment: row.id,
            provider: row.provider.clone(),
            captured_model: None,
            usage,
            cache_hit: false,
        };
        let ledger = self
            .settle(snapshot, target, price, dispatch, end, detail)
            .await;
        Ran {
            upstream: Some(sent.map(drop)),
            ledger,
        }
    }

    async fn settle(
        &self,
        snapshot: &Snapshot,
        target: &Target<'_>,
        price: PriceVersion,
        dispatch: Dispatch,
        end: CallEnd,
        detail: UsageDetail,
    ) -> Result<(), String> {
        let row = target.deployment;
        let model = upstream_model_of(row, None);
        let entry = snapshot
            .catalog
            .as_deref()
            .and_then(|catalog| lookup(catalog, &row.provider, &model));
        let (prices, adjustments) = entry
            .map(|entry| {
                (
                    entry.lowered.prices.clone(),
                    entry.lowered.adjustments.clone(),
                )
            })
            .unwrap_or_default();
        let pricing = Pricing {
            prices: &prices,
            adjustments: &adjustments,
            ctx: PricingContext {
                at: dispatch.event_at,
                explicit_cache: false,
                price_version: price,
            },
        };
        let item = settle_item_for_end(dispatch.op, end, detail, &pricing)
            .map_err(|error| format!("settlement item: {error}"))?;
        self.services
            .billing
            .settle(SettlementBatch {
                lease: Some(dispatch.lease),
                items: vec![item],
                release: Vec::new(),
            })
            .await
            .map(drop)
            .map_err(|error| format!("settlement: {error}"))
    }

    /// Whether `key`'s deployment is cooling down with no probe running, without taking the
    /// right.
    async fn is_cooling(&self, key: &HealthKey) -> Result<bool, String> {
        let states = self
            .services
            .health
            .snapshot(std::slice::from_ref(key))
            .await
            .map_err(|error| format!("health state: {error}"))?;
        Ok(matches!(
            states.first(),
            Some(HealthState::CoolingDown { .. })
        ))
    }

    /// Takes the probe right; `false` when its cooldown still runs or another holds it.
    async fn take_right(&self, key: &HealthKey) -> Result<bool, String> {
        self.services
            .health
            .try_probe(key, PROBE_RIGHT_TTL)
            .await
            .map_err(|error| format!("probe right: {error}"))
    }

    /// One deployment: when it is cooling down and can be probed, the probe and its result for
    /// the shared health state. `true` when a probe was made.
    async fn probe(
        &self,
        snapshot: &Snapshot,
        target: &Target<'_>,
        price: PriceVersion,
    ) -> Result<bool, String> {
        let key = HealthKey {
            deployment: target.deployment.id,
            captured: None,
            org: None,
        };
        if !self.is_cooling(&key).await? {
            return Ok(false);
        }
        let prepared = self.prepare(target, price).await?;
        if !self.take_right(&key).await? {
            return Ok(false);
        }
        let ran = self.execute(snapshot, target, price, prepared).await;
        let cooldown_ms = target.settings.routing.cooldown.cooldown_ms.get();
        let result = match &ran.upstream {
            Some(Ok(())) => ProbeResult::Succeeded,
            Some(Err(error)) => probe_result(error, cooldown_ms),
            None => ProbeResult::Failed { cooldown_ms },
        };
        tracing::info!(
            event = "active_probe_result",
            deployment = %target.deployment.id,
            succeeded = matches!(result, ProbeResult::Succeeded),
            ledger_ok = ran.ledger.is_ok()
        );
        let report = HealthReport {
            key,
            delta: MinuteStats {
                requests: 0,
                failures: 0,
            },
            tokens: 0,
            failures: Vec::new(),
            probe: Some(result),
        };
        self.services
            .health
            .report(std::slice::from_ref(&report))
            .await
            .map_err(|error| format!("health report: {error}"))?;
        ran.ledger.map(|()| true)
    }
}

/// The group's timeouts, none longer than a probe may take.
fn probe_timeouts(group: Timeouts) -> Timeouts {
    Timeouts {
        connect: group.connect.min(PROBE_TIMEOUT),
        ttft: group.ttft.min(PROBE_TIMEOUT),
        idle: group.idle.min(PROBE_TIMEOUT),
        total_non_stream: group.total_non_stream.min(PROBE_TIMEOUT),
    }
}

impl<B: BillingRepo, T: SystemTeamRepo> Job for ActiveProbe<B, T> {
    fn name(&self) -> JobName {
        ACTIVE_PROBE
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(PROBE_TICK)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, _lease: &LeaderLease) -> Result<(), JobError> {
        let snapshot = self.services.snapshot.load();
        let Some(price) = price_version(&snapshot) else {
            return Err(RunFailure::failed("no active price catalog").into_job_error(EVENT));
        };
        let now = self.services.clock.now();
        let due = self.due(targets(&snapshot), now);
        let mut failures = 0usize;
        for target in &due {
            match self.probe(&snapshot, target, price).await {
                Ok(true) => self.mark(target.group.id, now),
                Ok(false) => {}
                Err(reason) => {
                    failures += 1;
                    tracing::error!(event = EVENT, deployment = %target.deployment.id, %reason);
                }
            }
        }
        if failures == 0 {
            return Ok(());
        }
        let reason = format!("{failures} of {} probes could not be accounted", due.len());
        Err(RunFailure::failed(reason).into_job_error(EVENT))
    }
}
