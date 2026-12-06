//! The services one call needs (design §8.18.1). `server` assembles them; the pipeline reaches
//! admission and the cache through the object-safe traits below so that [`PipelineServices`]
//! stays generic only over the authentication method.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::controls::rules::Capability;
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::ids::{ModelGroupId, OperationId, UserId};
use litellm_domain::managed::ManagedId;
use litellm_ports::async_jobs::{NewAsyncJob, StreamedRun};
use litellm_ports::billing::{BillingRepo, OperationKey, SettleItem, SettleOutcome, Settled};
use litellm_ports::cache::CacheStore;
use litellm_ports::clock::{Clock, IdGen, RandomDraw};
use litellm_ports::config::DeploymentRow;
use litellm_ports::continuity::ProvenanceSealer;
use litellm_ports::end_users::EndUserRepo;
use litellm_ports::limits::{ConcurrencyLimiter, RateLimiter};
use litellm_ports::provider::{ProviderRegistry, ResolvedCredentials};
use litellm_ports::secrets::{Envelope, TeamDekRepo};
use litellm_ports::telemetry::{Metrics, ServiceMetrics};
use litellm_ports::tokenizer::Tokenizer;
use litellm_util::secret::SecretValue;
use tokio_util::task::TaskTracker;

use super::InferenceConfig;
use super::attached::AttachedRuntime;
use super::prompt::PromptExpander;
use crate::admission::{
    AdmissionFailure, AdmissionService, AdmissionShape, CallPlan, JobBudget, NotArmed,
    SessionLimits, SettleError, Ticket,
};
use crate::auth::Principal;
use crate::cache::{
    CacheControls, CacheDecision, CacheRequest, CachedResponse, MissReason, ResponseCache,
};
use crate::config::SnapshotHandle;
use crate::error::AppError;
use crate::guardrails::binder::GuardrailBinder;
use crate::identity::api_auth::ApiAuthentication;
use crate::integrations::{CallContent, RequestEventControls};
use crate::jobs::async_jobs::AsyncJobService;
use crate::plugins::PluginBinding;
use crate::resources::ManagedResourceService;
use crate::responses::ResponsesService;
use crate::router::Router;
use crate::session_summary::SessionSummaries;
use litellm_ports::integration::RequestEndWriter;

/// Public tokenizers by `Capabilities::tokenizer` name.
pub type Tokenizers = BTreeMap<&'static str, Arc<dyn Tokenizer>>;

/// The RBAC capabilities of a key or its team (§6.2), the input of the `Capability` control
/// rules (§8.4.1.2).
pub trait CapabilitySource: Send + Sync {
    fn capabilities(&self, p: &Principal) -> BTreeSet<Capability>;
}

/// The plaintext credentials of one call (§8.13). `request_key` is the API key of a BYOK request
/// (§8.4.1.3); with it the deployment's own credential is not used.
pub trait CredentialResolver: Send + Sync {
    fn resolve<'a>(
        &'a self,
        deployment: &'a DeploymentRow,
        request_key: Option<&'a SecretValue>,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, AppError>>;

    /// The credentials of a call its principal makes, `user` being the principal's user (`None`
    /// for a ServiceAccount). An adapter whose calls carry the caller's own token (design §7.3.5,
    /// user ruling 28 of 2026-12-04) is served only here; `resolve` refuses it.
    fn resolve_for<'a>(
        &'a self,
        deployment: &'a DeploymentRow,
        request_key: Option<&'a SecretValue>,
        _user: Option<UserId>,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, AppError>> {
        self.resolve(deployment, request_key)
    }
}

/// The admission service as the pipeline uses it (`AdmissionService`'s methods).
pub trait CallAdmission: Send + Sync {
    fn max_output(
        &self,
        p: &Principal,
        served: ModelGroupId,
        max_tokens: Option<u64>,
        context_capacity: Option<u64>,
    ) -> Result<u64, AdmissionFailure>;

    fn gate<'a>(
        &'a self,
        p: &'a Principal,
        shape: AdmissionShape,
    ) -> BoxFuture<'a, Result<(), AdmissionFailure>>;

    fn count_request<'a>(
        &'a self,
        p: &'a Principal,
        shape: AdmissionShape,
    ) -> BoxFuture<'a, Result<(), AdmissionFailure>>;

    fn admit<'a>(
        &'a self,
        p: &'a Principal,
        shape: AdmissionShape,
        plan: CallPlan,
    ) -> BoxFuture<'a, Result<Ticket, AdmissionFailure>>;

    fn admit_session<'a>(
        &'a self,
        p: &'a Principal,
        shape: AdmissionShape,
        plan: CallPlan,
        session: &'a SessionLimits,
    ) -> BoxFuture<'a, Result<Ticket, AdmissionFailure>>;

    fn admit_job<'a>(
        &'a self,
        p: &'a Principal,
        shape: AdmissionShape,
        plan: CallPlan,
        job: &'a JobBudget,
    ) -> BoxFuture<'a, Result<Ticket, AdmissionFailure>>;

    fn dispatch<'a>(
        &'a self,
        t: &'a mut Ticket,
        keys: &'a [OperationKey],
    ) -> BoxFuture<'a, Result<(), AdmissionFailure>>;

    fn settle(
        &self,
        t: Ticket,
        items: Vec<SettleItem>,
        actual_tokens: u64,
    ) -> BoxFuture<'_, Result<Settled, SettleError>>;

    fn rebound<'a>(
        &'a self,
        p: &'a Principal,
        t: &'a Ticket,
        key: &'a OperationKey,
        new_bound: UpperBound,
    ) -> BoxFuture<'a, Result<(), AdmissionFailure>>;

    fn accept_async<'a>(
        &'a self,
        t: Ticket,
        key: &'a OperationKey,
        job: NewAsyncJob,
        actual_tokens: u64,
    ) -> BoxFuture<'a, Result<ManagedId, AdmissionFailure>>;

    fn accept_stopped_run<'a>(
        &'a self,
        t: Ticket,
        key: &'a OperationKey,
        run: StreamedRun,
        abandon_at: jiff::Timestamp,
        observed_usage: Option<serde_json::Value>,
        actual_tokens: u64,
    ) -> BoxFuture<'a, Result<ManagedId, AdmissionFailure>>;

    fn continue_async_job<'a>(
        &'a self,
        p: &'a Principal,
        op: OperationId,
        job: &'a ManagedId,
        phase: UpperBound,
        deadline_at: jiff::Timestamp,
        first_poll_in: std::time::Duration,
    ) -> BoxFuture<'a, Result<u64, AdmissionFailure>>;

    fn abandon(&self, t: Ticket) -> BoxFuture<'_, ()>;

    fn arm<'a>(
        &'a self,
        p: &'a Principal,
        shape: AdmissionShape,
        plan: CallPlan,
    ) -> BoxFuture<'a, Result<Ticket, AdmissionFailure>>;

    fn settle_and_arm<'a>(
        &'a self,
        p: &'a Principal,
        prev: Ticket,
        items: Vec<SettleItem>,
        shape: AdmissionShape,
        next: CallPlan,
        actual_tokens: u64,
    ) -> BoxFuture<'a, Result<Ticket, Box<NotArmed>>>;
}

impl<B, L, E, C, G> CallAdmission for AdmissionService<B, L, E, C, G>
where
    B: BillingRepo + Clone + 'static,
    L: RateLimiter + ConcurrencyLimiter + 'static,
    E: EndUserRepo,
    C: Clock,
    G: IdGen,
{
    fn max_output(
        &self,
        p: &Principal,
        served: ModelGroupId,
        max_tokens: Option<u64>,
        context_capacity: Option<u64>,
    ) -> Result<u64, AdmissionFailure> {
        AdmissionService::max_output(self, p, served, max_tokens, context_capacity)
    }

    fn gate<'a>(
        &'a self,
        p: &'a Principal,
        shape: AdmissionShape,
    ) -> BoxFuture<'a, Result<(), AdmissionFailure>> {
        Box::pin(AdmissionService::gate(self, p, shape))
    }

    fn count_request<'a>(
        &'a self,
        p: &'a Principal,
        shape: AdmissionShape,
    ) -> BoxFuture<'a, Result<(), AdmissionFailure>> {
        Box::pin(AdmissionService::count_request(self, p, shape))
    }

    fn admit<'a>(
        &'a self,
        p: &'a Principal,
        shape: AdmissionShape,
        plan: CallPlan,
    ) -> BoxFuture<'a, Result<Ticket, AdmissionFailure>> {
        Box::pin(AdmissionService::admit(self, p, shape, plan))
    }

    fn admit_session<'a>(
        &'a self,
        p: &'a Principal,
        shape: AdmissionShape,
        plan: CallPlan,
        session: &'a SessionLimits,
    ) -> BoxFuture<'a, Result<Ticket, AdmissionFailure>> {
        Box::pin(AdmissionService::admit_session(
            self, p, shape, plan, session,
        ))
    }

    fn admit_job<'a>(
        &'a self,
        p: &'a Principal,
        shape: AdmissionShape,
        plan: CallPlan,
        job: &'a JobBudget,
    ) -> BoxFuture<'a, Result<Ticket, AdmissionFailure>> {
        Box::pin(AdmissionService::admit_job(self, p, shape, plan, job))
    }

    fn dispatch<'a>(
        &'a self,
        t: &'a mut Ticket,
        keys: &'a [OperationKey],
    ) -> BoxFuture<'a, Result<(), AdmissionFailure>> {
        Box::pin(AdmissionService::dispatch(self, t, keys))
    }

    fn settle(
        &self,
        t: Ticket,
        items: Vec<SettleItem>,
        actual_tokens: u64,
    ) -> BoxFuture<'_, Result<Settled, SettleError>> {
        Box::pin(AdmissionService::settle(self, t, items, actual_tokens))
    }

    fn rebound<'a>(
        &'a self,
        p: &'a Principal,
        t: &'a Ticket,
        key: &'a OperationKey,
        new_bound: UpperBound,
    ) -> BoxFuture<'a, Result<(), AdmissionFailure>> {
        Box::pin(AdmissionService::rebound(self, p, t, key, new_bound))
    }

    fn accept_async<'a>(
        &'a self,
        t: Ticket,
        key: &'a OperationKey,
        job: NewAsyncJob,
        actual_tokens: u64,
    ) -> BoxFuture<'a, Result<ManagedId, AdmissionFailure>> {
        Box::pin(AdmissionService::accept_async(
            self,
            t,
            key,
            job,
            actual_tokens,
        ))
    }

    fn continue_async_job<'a>(
        &'a self,
        p: &'a Principal,
        op: OperationId,
        job: &'a ManagedId,
        phase: UpperBound,
        deadline_at: jiff::Timestamp,
        first_poll_in: std::time::Duration,
    ) -> BoxFuture<'a, Result<u64, AdmissionFailure>> {
        Box::pin(AdmissionService::continue_async_job(
            self,
            p,
            op,
            job,
            phase,
            deadline_at,
            first_poll_in,
        ))
    }

    fn accept_stopped_run<'a>(
        &'a self,
        t: Ticket,
        key: &'a OperationKey,
        run: StreamedRun,
        abandon_at: jiff::Timestamp,
        observed_usage: Option<serde_json::Value>,
        actual_tokens: u64,
    ) -> BoxFuture<'a, Result<ManagedId, AdmissionFailure>> {
        Box::pin(AdmissionService::accept_stopped_run(
            self,
            t,
            key,
            run,
            abandon_at,
            observed_usage,
            actual_tokens,
        ))
    }

    fn abandon(&self, t: Ticket) -> BoxFuture<'_, ()> {
        Box::pin(AdmissionService::abandon(self, t))
    }

    fn arm<'a>(
        &'a self,
        p: &'a Principal,
        shape: AdmissionShape,
        plan: CallPlan,
    ) -> BoxFuture<'a, Result<Ticket, AdmissionFailure>> {
        Box::pin(AdmissionService::arm(self, p, shape, plan))
    }

    fn settle_and_arm<'a>(
        &'a self,
        p: &'a Principal,
        prev: Ticket,
        items: Vec<SettleItem>,
        shape: AdmissionShape,
        next: CallPlan,
        actual_tokens: u64,
    ) -> BoxFuture<'a, Result<Ticket, Box<NotArmed>>> {
        Box::pin(AdmissionService::settle_and_arm(
            self,
            p,
            prev,
            items,
            shape,
            next,
            actual_tokens,
        ))
    }
}

/// The response cache as the pipeline uses it.
pub trait CallCache: Send + Sync {
    fn lookup<'a>(
        &'a self,
        p: &'a Principal,
        req: CacheRequest<'a>,
        controls: &'a CacheControls,
    ) -> BoxFuture<'a, CacheDecision>;

    /// Runs `commit` and writes `response` only when it made the ledger transition (§8.5).
    fn store_after_commit<'a>(
        &'a self,
        p: &'a Principal,
        req: CacheRequest<'a>,
        controls: &'a CacheControls,
        response: &'a CachedResponse,
        commit: BoxFuture<'a, Result<SettleOutcome, AppError>>,
    ) -> BoxFuture<'a, Result<SettleOutcome, AppError>>;
}

impl<L1: CacheStore, L2: CacheStore, E: Envelope, R: TeamDekRepo> CallCache
    for ResponseCache<L1, L2, E, R>
{
    fn lookup<'a>(
        &'a self,
        p: &'a Principal,
        req: CacheRequest<'a>,
        controls: &'a CacheControls,
    ) -> BoxFuture<'a, CacheDecision> {
        Box::pin(async move { ResponseCache::lookup(self, p, &req, controls).await })
    }

    fn store_after_commit<'a>(
        &'a self,
        p: &'a Principal,
        req: CacheRequest<'a>,
        controls: &'a CacheControls,
        response: &'a CachedResponse,
        commit: BoxFuture<'a, Result<SettleOutcome, AppError>>,
    ) -> BoxFuture<'a, Result<SettleOutcome, AppError>> {
        Box::pin(async move {
            ResponseCache::store_after_commit(self, p, &req, controls, response, commit).await
        })
    }
}

/// Everything the four pipeline shapes share that the Call shape uses.
pub struct PipelineServices<A: ApiAuthentication> {
    pub auth: A,
    pub admission: Arc<dyn CallAdmission>,
    pub router: Arc<Router>,
    pub cache: Arc<dyn CallCache>,
    /// The semantic layer behind the exact cache (§8.5): what answers a near-identical question.
    pub semantic: Arc<dyn crate::cache::semantic::SemanticLayer>,
    pub plugins: Arc<[PluginBinding]>,
    /// The guardrails of each request, appended to `plugins` when the request is frozen (D8).
    pub guardrails: Arc<dyn GuardrailBinder>,
    /// Expands a request that names a prompt before the body is read as the endpoint's request
    /// (§8.23.1).
    pub prompts: Arc<dyn PromptExpander>,
    /// The attached operations of a call (§8.18.8): what step 2 freezes and what runs before the
    /// upstream call.
    pub attached: Arc<dyn AttachedRuntime>,
    pub providers: Arc<ProviderRegistry>,
    pub snapshot: SnapshotHandle,
    pub tokenizers: Arc<Tokenizers>,
    pub sealer: Arc<dyn ProvenanceSealer>,
    pub metrics: Arc<dyn Metrics>,
    pub service_metrics: Arc<dyn ServiceMetrics>,
    /// Records the end of a request whose attempts all failed upstream (design §8.19.4).
    pub request_end: Arc<dyn RequestEndWriter>,
    pub clock: Arc<dyn Clock>,
    pub ids: Arc<dyn IdGen>,
    pub rng: Arc<dyn RandomDraw>,
    pub capabilities: Arc<dyn CapabilitySource>,
    pub credentials: Arc<dyn CredentialResolver>,
    pub content: Arc<dyn CallContent>,
    /// What a request asks of the destinations that receive its events (§8.19.5).
    pub event_controls: Arc<dyn RequestEventControls>,
    /// The effort tier to thinking budget table the bridges convert with (§7.1).
    pub effort: Arc<crate::bridge::EffortTable>,
    /// The stored Responses of the Responses endpoint (§8.15).
    pub responses: ResponsesService,
    /// The managed resources the endpoints reference and own (§8.18.7).
    pub resources: Arc<ManagedResourceService>,
    /// The asynchronous provider jobs the endpoints create and read (§8.18.6).
    pub jobs: Arc<AsyncJobService>,
    pub cfg: InferenceConfig,
    /// Where the tasks that outlive a request run (the settlement of a stream, a call whose client
    /// left), so that shutdown can wait for them.
    pub tasks: TaskTracker,
    pub sessions: Arc<SessionSummaries>,
    /// Records the prompt-cache prefix a completed Anthropic call proved (§8.23); `None` without
    /// a key for the fingerprints.
    pub prompt_cache: Option<Arc<super::PromptCacheObservations>>,
    /// Step 0: picks the group a smart router group routes to (§8.24.1).
    pub smart: Arc<dyn crate::router::smart::hook::SmartRouting>,
    /// Stages the replay body of a call of a shadowed target (§8.24.7).
    pub shadow: Arc<dyn crate::router::smart::shadow_stage::ShadowStaging>,
    /// Checks the agent `x-litellm-agent-id` names against the caller's agent grants (A.3.13.1).
    pub agents: Arc<dyn crate::agents::AgentCallGate>,
}

/// A cache whose lookup ends after `lookup_timeout`: a slow store is a miss (`StoreUnavailable`),
/// so that the cache never extends the time a request spends before its dispatch
/// ([`super::pre_dispatch_bound`]).
pub struct BoundedCache<C: CallCache> {
    inner: C,
    lookup_timeout: Duration,
}

impl<C: CallCache> BoundedCache<C> {
    pub fn new(inner: C, lookup_timeout: Duration) -> BoundedCache<C> {
        BoundedCache {
            inner,
            lookup_timeout,
        }
    }
}

/// `lookup` if it answers within `timeout`, otherwise a miss (`StoreUnavailable`).
pub async fn within_lookup_timeout(
    timeout: Duration,
    lookup: impl Future<Output = CacheDecision>,
) -> CacheDecision {
    match tokio::time::timeout(timeout, lookup).await {
        Ok(decision) => decision,
        Err(_) => {
            tracing::warn!(
                event = "cache_lookup_timeout",
                ?timeout,
                "the cache lookup timed out; treated as a miss"
            );
            CacheDecision::Miss(MissReason::StoreUnavailable)
        }
    }
}

impl<C: CallCache> CallCache for BoundedCache<C> {
    fn lookup<'a>(
        &'a self,
        p: &'a Principal,
        req: CacheRequest<'a>,
        controls: &'a CacheControls,
    ) -> BoxFuture<'a, CacheDecision> {
        Box::pin(within_lookup_timeout(
            self.lookup_timeout,
            self.inner.lookup(p, req, controls),
        ))
    }

    fn store_after_commit<'a>(
        &'a self,
        p: &'a Principal,
        req: CacheRequest<'a>,
        controls: &'a CacheControls,
        response: &'a CachedResponse,
        commit: BoxFuture<'a, Result<SettleOutcome, AppError>>,
    ) -> BoxFuture<'a, Result<SettleOutcome, AppError>> {
        self.inner
            .store_after_commit(p, req, controls, response, commit)
    }
}

/// The capabilities of a principal (§6.2, design §8.12): the platform table (`[inference]
/// capabilities`) is the base every principal holds. Capabilities per key and per team enter through
/// `domain::permissions::effective_capabilities` once their storage is decided (plan OD-17); until
/// then a capability the table lacks is refused (fail closed).
#[derive(Debug, Clone, Default)]
pub struct RbacCapabilities {
    granted: BTreeSet<Capability>,
}

impl RbacCapabilities {
    pub fn new(granted: BTreeSet<Capability>) -> RbacCapabilities {
        RbacCapabilities { granted }
    }
}

impl CapabilitySource for RbacCapabilities {
    fn capabilities(&self, _: &Principal) -> BTreeSet<Capability> {
        self.granted.clone()
    }
}
