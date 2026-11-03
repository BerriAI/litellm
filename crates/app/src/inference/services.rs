//! The services one call needs (design §8.18.1). `server` assembles them; the pipeline reaches
//! admission and the cache through the object-safe traits below so that [`PipelineServices`]
//! stays generic only over the authentication method.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_domain::controls::rules::Capability;
use litellm_domain::ids::ModelGroupId;
use litellm_ports::billing::{BillingRepo, OperationKey, SettleItem, SettleOutcome, Settled};
use litellm_ports::cache::CacheStore;
use litellm_ports::clock::{Clock, IdGen, RandomDraw};
use litellm_ports::config::DeploymentRow;
use litellm_ports::continuity::ProvenanceSealer;
use litellm_ports::end_users::EndUserRepo;
use litellm_ports::limits::{ConcurrencyLimiter, RateLimiter};
use litellm_ports::provider::{ProviderRegistry, ResolvedCredentials};
use litellm_ports::secrets::{Envelope, TeamDekRepo};
use litellm_ports::telemetry::Metrics;
use litellm_ports::tokenizer::Tokenizer;
use litellm_util::secret::SecretValue;

use super::InferenceConfig;
use crate::admission::{
    AdmissionFailure, AdmissionService, AdmissionShape, CallPlan, SettleError, Ticket,
};
use crate::auth::Principal;
use crate::cache::{CacheControls, CacheDecision, CacheRequest, CachedResponse, ResponseCache};
use crate::config::SnapshotHandle;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::plugins::PluginBinding;
use crate::router::Router;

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

    fn admit<'a>(
        &'a self,
        p: &'a Principal,
        shape: AdmissionShape,
        plan: CallPlan,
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

    fn abandon(&self, t: Ticket) -> BoxFuture<'_, ()>;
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

    fn admit<'a>(
        &'a self,
        p: &'a Principal,
        shape: AdmissionShape,
        plan: CallPlan,
    ) -> BoxFuture<'a, Result<Ticket, AdmissionFailure>> {
        Box::pin(AdmissionService::admit(self, p, shape, plan))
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

    fn abandon(&self, t: Ticket) -> BoxFuture<'_, ()> {
        Box::pin(AdmissionService::abandon(self, t))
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
    pub plugins: Arc<[PluginBinding]>,
    pub providers: Arc<ProviderRegistry>,
    pub snapshot: SnapshotHandle,
    pub tokenizers: Arc<Tokenizers>,
    pub sealer: Arc<dyn ProvenanceSealer>,
    pub metrics: Arc<dyn Metrics>,
    pub clock: Arc<dyn Clock>,
    pub ids: Arc<dyn IdGen>,
    pub rng: Arc<dyn RandomDraw>,
    pub capabilities: Arc<dyn CapabilitySource>,
    pub credentials: Arc<dyn CredentialResolver>,
    pub cfg: InferenceConfig,
}
