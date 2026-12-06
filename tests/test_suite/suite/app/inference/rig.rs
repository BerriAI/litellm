//! The pipeline's test world: the admission stack of the end-to-end admission cases (real
//! PostgreSQL and Redis, a key issued by the key use cases), groups and deployments written with
//! the model fixtures and published through the real reloader, the router over the real Redis
//! health store, and compat adapters whose upstream is always a closed port or a `FaultProxy`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_app::admission::{
    AdmissionFailure, AdmissionShape, CallPlan, JobBudget, SessionLimits, SettleError, SettleRetry,
    Ticket,
};
use litellm_app::auth::{Credentials, Principal, RequestContext};
use litellm_app::cache::semantic::{
    Embed, NoSemantic, QueryEmbedding, SemanticCache, SemanticConfig, SemanticLayer, SemanticLookup,
};
use litellm_app::cache::{
    Bypass, CacheControls, CacheDecision, CacheRequest, CachedResponse, KeyedControls, MissReason,
};
use litellm_app::catalog::SnapshotPrices;
use litellm_app::config::SnapshotHandle;
use litellm_app::error::AppError;
use litellm_app::guardrails::binder::{
    BindCtx, BoundGuardrails, EarlyBindCtx, GuardrailBinder, NoGuardrails,
};
use litellm_app::guardrails::resolver::GuardrailBindError;
use litellm_app::identity::api_auth::ApiAuthenticator;
use litellm_app::inference::{
    CallAdmission, CallCache, CallPipeline, CapabilitySource, ChatEndpoint, CredentialResolver,
    Inbound, InferenceConfig, PipelineServices, Tokenizers,
};
use litellm_app::license::{RuntimeDecision, RuntimeGate};
use litellm_app::plugins::PluginBinding;
use litellm_app::prompts::RepoPromptExpander;
use litellm_app::responses::{ResponsesConfig, ResponsesService, StoredResponses};
use litellm_app::router::Router;
use litellm_app::router::health::HealthView;
use litellm_app::secrets::TeamSealer;
use litellm_app::session_summary::SessionSummaries;
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::admission::models::{ModelGroupKind, WildcardPolicy};
use litellm_domain::controls::rules::Capability;
use litellm_domain::ids::{DeploymentId, ModelGroupId, RequestId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::router::affinity::AffinityKey;
use litellm_domain::router::health::HealthState;
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::prompts::PgPromptRepo;
use litellm_infra_postgres::responses::PgResponseRepo;
use litellm_infra_postgres::revision::bump;
use litellm_infra_postgres::team_deks::PgTeamDekRepo;
use litellm_infra_prompt_sources::{EngineLimits, MiniJinjaEngine};
use litellm_infra_providers_compat::adapter::{CompatAdapter, CompatDeps};
use litellm_infra_providers_compat::quirks::builtin_registry;
use litellm_infra_providers_compat::validate::SpecSet;
use litellm_infra_providers_native::ollama::{self, OllamaAdapter, OllamaDeps};
use litellm_infra_redis::{KeySpace, RedisHealthStore, RedisLimiter, RedisSessionSummaries};
use litellm_infra_secrets::KeyRing;
use litellm_infra_secrets::provenance::KeyRingSealer;
use litellm_infra_telemetry::mapping::PrometheusConfig;
use litellm_infra_telemetry::metrics::MetricsRegistry;
use litellm_infra_tokenizer::{Encoding, TiktokenTokenizer};
use litellm_ports::billing::{BillingError, OperationKey, SettleItem, SettleOutcome, Settled};
use litellm_ports::catalog::CatalogStore;
use litellm_ports::clock::RandomDraw;
use litellm_ports::config::{ConfigScope, DeploymentRow};
use litellm_ports::health::{
    CooldownOpened, HealthError, HealthKey, HealthReport, HealthStore, MinuteUsage,
};
use litellm_ports::provider::{ProviderRegistry, ResolvedCredentials};
use litellm_ports::secrets::KekId;
use litellm_ports::secrets::KekStore;
use litellm_ports::session_summary::{
    SessionDelta, SessionKey, SessionSummary, SessionSummaryError, SessionSummaryFallback,
    SessionSummaryStore,
};
use litellm_ports::telemetry::ServiceMetrics;
use litellm_test_suite::redis::TestRedis;
use litellm_test_suite::tenant::{GroupPolicy, ModelFixture};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use crate::app::admission::e2e::{Setup, Stack};
use crate::app::auth::CountingRepo;
use crate::app::keys::TestClock;
use crate::infra_redis::limiter::connect;

pub(in crate::app) type Api = ApiAuthenticator<CountingRepo, RedisLimiter, TestClock, UlidGen>;
pub(in crate::app) type Pipe = CallPipeline<ChatEndpoint, Api>;

const PROVIDER_KEY: &str = "upstream-test-key";
const IDS: [&str; 6] = [
    "mistral",
    "deepseek",
    "xai",
    "groq",
    "fireworks_ai",
    "together_ai",
];

/// The interval a call spent inside one service call.
type Window = Arc<Mutex<Option<(Instant, Instant)>>>;

fn spec_set() -> &'static SpecSet {
    static SET: std::sync::OnceLock<SpecSet> = std::sync::OnceLock::new();
    SET.get_or_init(|| {
        SpecSet::builtin(
            &litellm_infra_providers_openai::adapter::TOKENIZERS,
            &litellm_infra_providers_openai::QUIRKS,
        )
        .unwrap()
    })
}

fn adapter(id: &str, snapshot: &SnapshotHandle) -> CompatAdapter {
    CompatAdapter::new(
        CompatDeps {
            http: HttpClients::new(HttpConfig::default()).unwrap(),
            global_policy: UrlPolicy::with_allowed(vec!["127.0.0.0/8".parse().unwrap()]),
            quirks: builtin_registry(),
            prices: Arc::new(SnapshotPrices::new(snapshot.clone())),
            clock: Arc::new(SystemClock),
            estimate_margin_permille: 100,
            ids: Arc::new(litellm_app::UlidGen),
        },
        Arc::clone(spec_set().get(id).unwrap()),
    )
    .unwrap()
}

/// The real ollama adapter; its upstream is a `FakeOllama` or a closed port.
pub(in crate::app) fn ollama_adapter(snapshot: &SnapshotHandle) -> OllamaAdapter {
    OllamaAdapter::new(OllamaDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: UrlPolicy::with_allowed(vec!["127.0.0.0/8".parse().unwrap()]),
        prices: Arc::new(SnapshotPrices::new(snapshot.clone())),
        clock: Arc::new(SystemClock),
        ids: Arc::new(UlidGen),
    })
}

struct Keys(BTreeMap<String, CompatAdapter>);

impl CredentialResolver for Keys {
    fn resolve<'a>(
        &'a self,
        deployment: &'a DeploymentRow,
        request_key: Option<&'a SecretValue>,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, AppError>> {
        let key = request_key.map_or_else(|| SecretValue::new(PROVIDER_KEY), Clone::clone);
        let credentials = if [
            STUB,
            ANTHROPIC_STUB,
            OPENAI_STUB,
            STUB_MESSAGES,
            STUB_EMBED,
            STUB_RESPONSES,
            crate::app::session::STUB_REALTIME,
            STUB_COUNT,
            super::gemini_native::STUB_GEMINI,
            super::images::STUB_MEDIA,
            crate::app::async_jobs::stub_runs::STUB_RUNS,
            ollama::PROVIDER_ID,
        ]
        .contains(&deployment.provider.as_str())
        {
            Some(ResolvedCredentials::None)
        } else {
            self.0
                .get(&deployment.provider)
                .and_then(|adapter| adapter.credentials_for(None, &key))
        };
        Box::pin(std::future::ready(
            credentials.ok_or(AppError::Internal("no test credentials")),
        ))
    }
}

/// The capabilities a test grants the caller.
pub(in crate::app) struct Caps(pub(in crate::app) Mutex<BTreeSet<Capability>>);

impl CapabilitySource for Caps {
    fn capabilities(&self, _: &Principal) -> BTreeSet<Capability> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

struct Zero;

impl RandomDraw for Zero {
    fn draw(&self) -> u64 {
        0
    }
}

/// What the cache saw of the calls: the typed controls, the bypass and the plugin influence the
/// pipeline filled (E-T19-1). The group never caches, so every lookup misses.
#[derive(Debug, Clone)]
pub(in crate::app) struct CacheSeen {
    pub(in crate::app) bypass: Bypass,
    pub(in crate::app) controls: KeyedControls,
    pub(in crate::app) influence: BTreeMap<String, String>,
}

/// A one-slot stand-in for the response cache storage (the real cache is covered by Task 19's
/// cases): what `store_after_commit` is handed after an applied commit is served on the next
/// lookup while `reuse` is set.
struct SeenCache {
    seen: Arc<Mutex<Vec<CacheSeen>>>,
    slot: Arc<Mutex<Option<CachedResponse>>>,
    reuse: Arc<AtomicBool>,
    /// A miss reports that the lookup ran (`NotFound`) instead of that the group does not cache.
    runs: Arc<AtomicBool>,
}

impl CallCache for SeenCache {
    fn lookup<'a>(
        &'a self,
        _: &'a Principal,
        req: CacheRequest<'a>,
        _: &'a CacheControls,
    ) -> BoxFuture<'a, CacheDecision> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(CacheSeen {
                bypass: req.bypass,
                controls: req.controls.clone(),
                influence: req.plugin_influence.clone(),
            });
        let stored = self
            .slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let decision = match stored {
            Some(entry) if self.reuse.load(Ordering::SeqCst) => CacheDecision::Hit {
                served_group: entry.provenance.served_group,
                deployment: entry.provenance.deployment,
                provider: STUB.to_owned(),
                entry: Box::new(entry),
            },
            _ if self.runs.load(Ordering::SeqCst) => CacheDecision::Miss(MissReason::NotFound),
            _ => CacheDecision::Miss(MissReason::NotEnabled),
        };
        Box::pin(std::future::ready(decision))
    }

    fn store_after_commit<'a>(
        &'a self,
        _: &'a Principal,
        _: CacheRequest<'a>,
        _: &'a CacheControls,
        response: &'a CachedResponse,
        commit: BoxFuture<'a, Result<SettleOutcome, AppError>>,
    ) -> BoxFuture<'a, Result<SettleOutcome, AppError>> {
        Box::pin(async move {
            let outcome = commit.await?;
            if matches!(outcome, SettleOutcome::Applied { .. }) {
                *self.slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(response.clone());
            }
            Ok(outcome)
        })
    }
}

/// The real admission service, recording the plans it is asked to admit and how long `admit`
/// took, with an optional delay in front of it.
struct Admission {
    inner: Arc<dyn CallAdmission>,
    plans: Arc<Mutex<Vec<CallPlan>>>,
    delay: Arc<AtomicU64>,
    window: Window,
    /// How many settlements are answered with `Retry` before the real one runs.
    retries: Arc<AtomicU64>,
    /// The items every settlement was asked to write.
    settled: Arc<Mutex<Vec<SettleItem>>>,
    /// How many upstream streams were already dropped when each settlement began.
    dropped: Arc<AtomicUsize>,
    dropped_at_settle: Arc<Mutex<Vec<usize>>>,
}

impl CallAdmission for Admission {
    fn max_output(
        &self,
        p: &Principal,
        served: ModelGroupId,
        max_tokens: Option<u64>,
        context_capacity: Option<u64>,
    ) -> Result<u64, AdmissionFailure> {
        self.inner
            .max_output(p, served, max_tokens, context_capacity)
    }

    fn gate<'a>(
        &'a self,
        p: &'a Principal,
        shape: AdmissionShape,
    ) -> BoxFuture<'a, Result<(), AdmissionFailure>> {
        self.inner.gate(p, shape)
    }

    fn count_request<'a>(
        &'a self,
        p: &'a Principal,
        shape: AdmissionShape,
    ) -> BoxFuture<'a, Result<(), AdmissionFailure>> {
        self.inner.count_request(p, shape)
    }

    fn admit<'a>(
        &'a self,
        p: &'a Principal,
        shape: AdmissionShape,
        plan: CallPlan,
    ) -> BoxFuture<'a, Result<Ticket, AdmissionFailure>> {
        self.plans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(plan.clone());
        Box::pin(async move {
            let started = Instant::now();
            tokio::time::sleep(Duration::from_millis(self.delay.load(Ordering::SeqCst))).await;
            let admitted = self.inner.admit(p, shape, plan).await;
            *self.window.lock().unwrap_or_else(PoisonError::into_inner) =
                Some((started, Instant::now()));
            admitted
        })
    }

    fn admit_session<'a>(
        &'a self,
        p: &'a Principal,
        shape: AdmissionShape,
        plan: CallPlan,
        session: &'a SessionLimits,
    ) -> BoxFuture<'a, Result<Ticket, AdmissionFailure>> {
        self.inner.admit_session(p, shape, plan, session)
    }

    fn admit_job<'a>(
        &'a self,
        p: &'a Principal,
        shape: AdmissionShape,
        plan: CallPlan,
        job: &'a JobBudget,
    ) -> BoxFuture<'a, Result<Ticket, AdmissionFailure>> {
        self.plans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(plan.clone());
        self.inner.admit_job(p, shape, plan, job)
    }

    fn dispatch<'a>(
        &'a self,
        t: &'a mut Ticket,
        keys: &'a [OperationKey],
    ) -> BoxFuture<'a, Result<(), AdmissionFailure>> {
        self.inner.dispatch(t, keys)
    }

    fn arm<'a>(
        &'a self,
        p: &'a Principal,
        shape: AdmissionShape,
        plan: CallPlan,
    ) -> BoxFuture<'a, Result<Ticket, AdmissionFailure>> {
        self.inner.arm(p, shape, plan)
    }

    fn settle_and_arm<'a>(
        &'a self,
        p: &'a Principal,
        prev: Ticket,
        items: Vec<SettleItem>,
        shape: AdmissionShape,
        next: CallPlan,
        actual_tokens: u64,
    ) -> BoxFuture<'a, Result<Ticket, Box<litellm_app::admission::NotArmed>>> {
        self.inner
            .settle_and_arm(p, prev, items, shape, next, actual_tokens)
    }

    fn settle(
        &self,
        t: Ticket,
        items: Vec<SettleItem>,
        actual_tokens: u64,
    ) -> BoxFuture<'_, Result<Settled, SettleError>> {
        let injected = self
            .retries
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
                left.checked_sub(1)
            })
            .is_ok();
        if injected {
            return Box::pin(std::future::ready(Err(SettleError::Retry(Box::new(
                SettleRetry {
                    ticket: t,
                    items,
                    error: BillingError::Persistence("injected".to_owned()),
                },
            )))));
        }
        self.dropped_at_settle
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(self.dropped.load(Ordering::SeqCst));
        self.settled
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(items.iter().cloned());
        self.inner.settle(t, items, actual_tokens)
    }

    fn rebound<'a>(
        &'a self,
        p: &'a Principal,
        t: &'a Ticket,
        key: &'a OperationKey,
        new_bound: litellm_domain::cost::bound::UpperBound,
    ) -> BoxFuture<'a, Result<(), AdmissionFailure>> {
        self.inner.rebound(p, t, key, new_bound)
    }

    fn accept_async<'a>(
        &'a self,
        t: Ticket,
        key: &'a OperationKey,
        job: litellm_ports::async_jobs::NewAsyncJob,
        actual_tokens: u64,
    ) -> BoxFuture<'a, Result<litellm_domain::managed::ManagedId, AdmissionFailure>> {
        self.inner.accept_async(t, key, job, actual_tokens)
    }

    fn continue_async_job<'a>(
        &'a self,
        p: &'a Principal,
        op: litellm_domain::ids::OperationId,
        job: &'a litellm_domain::managed::ManagedId,
        phase: litellm_domain::cost::bound::UpperBound,
        deadline_at: jiff::Timestamp,
        first_poll_in: Duration,
    ) -> BoxFuture<'a, Result<u64, AdmissionFailure>> {
        self.inner
            .continue_async_job(p, op, job, phase, deadline_at, first_poll_in)
    }

    fn accept_stopped_run<'a>(
        &'a self,
        t: Ticket,
        key: &'a OperationKey,
        run: litellm_ports::async_jobs::StreamedRun,
        abandon_at: jiff::Timestamp,
        observed_usage: Option<serde_json::Value>,
        actual_tokens: u64,
    ) -> BoxFuture<'a, Result<litellm_domain::managed::ManagedId, AdmissionFailure>> {
        self.inner
            .accept_stopped_run(t, key, run, abandon_at, observed_usage, actual_tokens)
    }

    fn abandon(&self, t: Ticket) -> BoxFuture<'_, ()> {
        self.inner.abandon(t)
    }
}

/// The fallback port with an answer the test chooses; it counts how often it is asked.
#[derive(Default)]
pub(crate) struct ScriptedFallback {
    answer: Mutex<Option<SessionSummary>>,
    pub(crate) asked: AtomicUsize,
}

impl ScriptedFallback {
    pub(crate) fn answer_with(&self, answer: Option<SessionSummary>) {
        *self.answer.lock().unwrap() = answer;
    }
}

impl SessionSummaryFallback for ScriptedFallback {
    fn rebuild<'a>(
        &'a self,
        _k: &'a SessionKey,
    ) -> futures_util::future::BoxFuture<'a, Option<SessionSummary>> {
        self.asked.fetch_add(1, Ordering::SeqCst);
        Box::pin(std::future::ready(self.answer.lock().unwrap().clone()))
    }
}

/// The real session summary store, which can be made to fail.
pub(in crate::app) struct FlakySessions {
    inner: RedisSessionSummaries,
    pub(in crate::app) down: AtomicBool,
    pub(in crate::app) writes: AtomicU64,
}

impl SessionSummaryStore for FlakySessions {
    fn record<'a>(
        &'a self,
        k: &'a SessionKey,
        d: &'a SessionDelta,
    ) -> futures_util::future::BoxFuture<'a, Result<(), SessionSummaryError>> {
        self.writes.fetch_add(1, Ordering::SeqCst);
        if self.down.load(Ordering::SeqCst) {
            return Box::pin(std::future::ready(Err(SessionSummaryError::Unavailable)));
        }
        self.inner.record(k, d)
    }

    fn get<'a>(
        &'a self,
        k: &'a SessionKey,
    ) -> futures_util::future::BoxFuture<'a, Result<Option<SessionSummary>, SessionSummaryError>>
    {
        if self.down.load(Ordering::SeqCst) {
            return Box::pin(std::future::ready(Err(SessionSummaryError::Unavailable)));
        }
        self.inner.get(k)
    }
}

/// The real health store, holding `affinity_get` back for a settable time and recording how long
/// it took.
struct Store {
    inner: RedisHealthStore,
    delay: Arc<AtomicU64>,
    window: Window,
}

impl HealthStore for Store {
    fn snapshot<'a>(
        &'a self,
        keys: &'a [HealthKey],
    ) -> BoxFuture<'a, Result<Vec<HealthState>, HealthError>> {
        self.inner.snapshot(keys)
    }

    fn report<'a>(
        &'a self,
        batch: &'a [HealthReport],
    ) -> BoxFuture<'a, Result<Vec<CooldownOpened>, HealthError>> {
        self.inner.report(batch)
    }

    fn usage<'a>(
        &'a self,
        keys: &'a [HealthKey],
    ) -> BoxFuture<'a, Result<Vec<MinuteUsage>, HealthError>> {
        self.inner.usage(keys)
    }

    fn try_probe<'a>(
        &'a self,
        k: &'a HealthKey,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<bool, HealthError>> {
        self.inner.try_probe(k, ttl)
    }

    fn affinity_get<'a>(
        &'a self,
        key: &'a AffinityKey,
        group: ModelGroupId,
    ) -> BoxFuture<'a, Result<Option<DeploymentId>, HealthError>> {
        Box::pin(async move {
            let started = Instant::now();
            tokio::time::sleep(Duration::from_millis(self.delay.load(Ordering::SeqCst))).await;
            let found = self.inner.affinity_get(key, group).await;
            *self.window.lock().unwrap_or_else(PoisonError::into_inner) =
                Some((started, Instant::now()));
            found
        })
    }

    fn affinity_set<'a>(
        &'a self,
        key: &'a AffinityKey,
        group: ModelGroupId,
        deployment: DeploymentId,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), HealthError>> {
        self.inner.affinity_set(key, group, deployment, ttl)
    }
}

/// The semantic layer of the rig's services: swappable, so a test installs one after the rig is
/// built. It starts as `NoSemantic`.
pub(crate) struct SemanticSlot(Mutex<Arc<dyn SemanticLayer>>);

impl SemanticSlot {
    fn current(&self) -> Arc<dyn SemanticLayer> {
        Arc::clone(&self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

impl SemanticLayer for SemanticSlot {
    fn lookup<'a>(
        &'a self,
        p: &'a Principal,
        req: CacheRequest<'a>,
        controls: &'a CacheControls,
        embed: Embed<'a>,
    ) -> BoxFuture<'a, SemanticLookup> {
        let inner = self.current();
        Box::pin(async move { inner.lookup(p, req, controls, embed).await })
    }

    fn store<'a>(
        &'a self,
        p: &'a Principal,
        req: CacheRequest<'a>,
        controls: &'a CacheControls,
        query: &'a QueryEmbedding,
        response: &'a CachedResponse,
    ) -> BoxFuture<'a, ()> {
        let inner = self.current();
        Box::pin(async move { inner.store(p, req, controls, query, response).await })
    }
}

/// The smart routing the rig serves with: none until a case sets one.
pub(in crate::app) struct SwitchSmart {
    inner: Mutex<Arc<dyn litellm_app::router::smart::hook::SmartRouting>>,
}

impl Default for SwitchSmart {
    fn default() -> SwitchSmart {
        SwitchSmart {
            inner: Mutex::new(Arc::new(litellm_app::router::smart::hook::NoSmartRouting)),
        }
    }
}

impl SwitchSmart {
    pub(in crate::app) fn set(
        &self,
        smart: Arc<dyn litellm_app::router::smart::hook::SmartRouting>,
    ) {
        *self.inner.lock().unwrap_or_else(PoisonError::into_inner) = smart;
    }

    fn current(&self) -> Arc<dyn litellm_app::router::smart::hook::SmartRouting> {
        Arc::clone(&self.inner.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

impl litellm_app::router::smart::hook::SmartRouting for SwitchSmart {
    fn candidates(
        &self,
        snapshot: &litellm_app::config::Snapshot,
        principal: &litellm_app::auth::Principal,
        router: &litellm_ports::config::ModelGroupRow,
    ) -> Result<Vec<ModelGroupId>, litellm_app::router::smart::hook::SmartFailure> {
        self.current().candidates(snapshot, principal, router)
    }

    fn route<'a>(
        &'a self,
        request: litellm_app::router::smart::hook::SmartRequest<'a>,
    ) -> futures_util::future::BoxFuture<
        'a,
        Result<
            litellm_app::router::smart::hook::SmartOutcome,
            litellm_app::router::smart::hook::SmartFailure,
        >,
    > {
        let inner = self.current();
        Box::pin(async move { inner.route(request).await })
    }

    fn learns(&self, kind: litellm_domain::smart_routing::profile::RouterKind) -> bool {
        self.current().learns(kind)
    }

    fn observe<'a>(
        &'a self,
        turn: litellm_app::router::smart::hook::SmartTurn,
    ) -> futures_util::future::BoxFuture<'a, ()> {
        let inner = self.current();
        Box::pin(async move { inner.observe(turn).await })
    }
}

/// The shadow staging a case plugs into the rig: none until a case sets one.
pub(in crate::app) struct SwitchShadow {
    inner: Mutex<Arc<dyn litellm_app::router::smart::shadow_stage::ShadowStaging>>,
}
impl Default for SwitchShadow {
    fn default() -> SwitchShadow {
        SwitchShadow {
            inner: Mutex::new(Arc::new(
                litellm_app::router::smart::shadow_stage::NoShadowStaging,
            )),
        }
    }
}
impl SwitchShadow {
    pub(in crate::app) fn set(
        &self,
        shadow: Arc<dyn litellm_app::router::smart::shadow_stage::ShadowStaging>,
    ) {
        *self.inner.lock().unwrap_or_else(PoisonError::into_inner) = shadow;
    }

    fn current(&self) -> Arc<dyn litellm_app::router::smart::shadow_stage::ShadowStaging> {
        Arc::clone(&self.inner.lock().unwrap_or_else(PoisonError::into_inner))
    }
}
impl litellm_app::router::smart::shadow_stage::ShadowStaging for SwitchShadow {
    fn wants(&self, principal: &litellm_app::auth::Principal) -> bool {
        self.current().wants(principal)
    }

    fn stage<'a>(
        &'a self,
        turn: litellm_app::router::smart::shadow_stage::ShadowTurn,
    ) -> futures_util::future::BoxFuture<'a, ()> {
        let inner = self.current();
        Box::pin(async move { inner.stage(turn).await })
    }
}

pub(crate) struct Rig {
    pub(crate) stack: Stack,
    pub(in crate::app) pipe: Pipe,
    pub(in crate::app) svc: Arc<PipelineServices<Api>>,
    pub(in crate::app) smart: Arc<SwitchSmart>,
    pub(in crate::app) shadow: Arc<SwitchShadow>,
    pub(in crate::app) attached: Arc<super::attached::ScriptedAttached>,
    pub(in crate::app) event_controls: Arc<EventControlSlot>,
    pub(in crate::app) content: Arc<ContentSlot>,
    pub(crate) stub: Arc<StubChat>,
    /// Chat stubs registered under the provider ids `anthropic` and `openai`, for the cases whose
    /// request depends on who serves it.
    pub(in crate::app) stub_anthropic: Arc<StubChat>,
    pub(in crate::app) stub_openai: Arc<StubChat>,
    pub(in crate::app) stub_messages: Arc<StubMessages>,
    /// A messages-native stub under the provider id `anthropic`; registered in place of the chat
    /// stub of that id by [`Rig::open_messages_native_anthropic`].
    pub(in crate::app) stub_messages_anthropic: Arc<StubMessages>,
    pub(in crate::app) stub_embed: Arc<StubEmbeddings>,
    pub(in crate::app) stub_count: Arc<StubCount>,
    pub(crate) stub_gemini: Arc<super::gemini_native::StubGemini>,
    pub(crate) stub_runs: Arc<crate::app::async_jobs::stub_runs::StubRuns>,
    pub(crate) stub_media: Arc<super::images::StubMedia>,
    pub(in crate::app) stub_responses: Arc<StubResp>,
    pub(crate) stub_realtime: Arc<crate::app::session::StubRealtimeProvider>,
    pub(in crate::app) responses_repo: PgResponseRepo,
    pub(in crate::app) resources_repo: Arc<litellm_infra_postgres::resources::PgResourceRepo>,
    pub(in crate::app) jobs_repo: Arc<litellm_infra_postgres::async_jobs::PgAsyncJobRepo>,
    pub(in crate::app) bindings_sealer: Arc<dyn litellm_app::resources::BindingSealer>,
    pub(in crate::app) store_counts: Arc<StoreCounts>,
    pub(in crate::app) cache_slot: Arc<Mutex<Option<CachedResponse>>>,
    pub(in crate::app) cache_reuse: Arc<AtomicBool>,
    /// The semantic layer the services use; `NoSemantic` until a test installs one.
    pub(in crate::app) semantic: Arc<SemanticSlot>,
    pub(in crate::app) semantic_sealer: Arc<TeamSealer<KeyRing, PgTeamDekRepo>>,
    pub(in crate::app) cache_runs: Arc<AtomicBool>,
    pub(in crate::app) settle_retries: Arc<AtomicU64>,
    pub(in crate::app) settled: Arc<Mutex<Vec<SettleItem>>>,
    pub(in crate::app) dropped_at_settle: Arc<Mutex<Vec<usize>>>,
    pub(in crate::app) health: Arc<HealthView>,
    pub(in crate::app) sealer: Arc<KeyRingSealer>,
    pub(crate) plans: Arc<Mutex<Vec<CallPlan>>>,
    pub(in crate::app) cache_seen: Arc<Mutex<Vec<CacheSeen>>>,
    pub(in crate::app) metrics: Arc<MetricsRegistry>,
    pub(in crate::app) caps: Arc<Caps>,
    pub(in crate::app) admit_delay: Arc<AtomicU64>,
    pub(in crate::app) admit_window: Window,
    pub(in crate::app) affinity_delay: Arc<AtomicU64>,
    pub(in crate::app) affinity_window: Window,
    pub(in crate::app) sessions_store: Arc<FlakySessions>,
    pub(crate) session_fallback: Arc<ScriptedFallback>,
    pub(crate) guardrails: Arc<GuardrailSlot>,
    pub(crate) prompt_gate: Arc<PromptGate>,
    pub(in crate::app) _health: TestRedis,
}

/// The runtime license decision for scoped prompts: allowed until a test sets another.
pub(crate) struct PromptGate(Mutex<RuntimeDecision>);

impl PromptGate {
    pub(crate) fn set(&self, decision: RuntimeDecision) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = decision;
    }
}

impl RuntimeGate for PromptGate {
    fn runtime(&self, _: FeatureId, _: &str) -> RuntimeDecision {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The content store of the rig: keeps nothing until a test installs one.
pub(in crate::app) struct ContentSlot(Mutex<Arc<dyn litellm_app::integrations::CallContent>>);

impl ContentSlot {
    pub(in crate::app) fn install(&self, content: Arc<dyn litellm_app::integrations::CallContent>) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = content;
    }

    fn current(&self) -> Arc<dyn litellm_app::integrations::CallContent> {
        Arc::clone(&self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

impl litellm_app::integrations::CallContent for ContentSlot {
    fn plan(
        &self,
        principal: &litellm_app::auth::Principal,
        request: Option<litellm_domain::integrations::policy::RequestOverride>,
    ) -> Option<litellm_app::integrations::ContentPlan> {
        self.current().plan(principal, request)
    }

    fn seal<'a>(
        &'a self,
        plan: &'a litellm_app::integrations::ContentPlan,
        request: &'a serde_json::Value,
        response: &'a serde_json::Value,
    ) -> BoxFuture<'a, Option<litellm_ports::event_payloads::SealedPayload>> {
        let inner = self.current();
        Box::pin(async move { inner.seal(plan, request, response).await })
    }
}

/// The guardrail binder of the rig: none until a test installs one.
pub(crate) struct GuardrailSlot(Mutex<Arc<dyn GuardrailBinder>>);

impl GuardrailSlot {
    pub(crate) fn install(&self, binder: Arc<dyn GuardrailBinder>) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = binder;
    }
}

impl GuardrailBinder for GuardrailSlot {
    fn bind<'a>(
        &'a self,
        ctx: &'a BindCtx<'a>,
    ) -> BoxFuture<'a, Result<BoundGuardrails, GuardrailBindError>> {
        let inner = Arc::clone(&self.0.lock().unwrap_or_else(PoisonError::into_inner));
        Box::pin(async move { inner.bind(ctx).await })
    }

    fn none_apply<'a>(&'a self, ctx: &'a EarlyBindCtx<'a>) -> BoxFuture<'a, bool> {
        let inner = Arc::clone(&self.0.lock().unwrap_or_else(PoisonError::into_inner));
        Box::pin(async move { inner.none_apply(ctx).await })
    }
}

/// What requests ask of the destinations that receive their events: nothing is honored until a
/// test installs a policy.
pub(crate) struct EventControlSlot(Mutex<Arc<dyn litellm_app::integrations::RequestEventControls>>);

impl EventControlSlot {
    pub(crate) fn install(
        &self,
        controls: Arc<dyn litellm_app::integrations::RequestEventControls>,
    ) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = controls;
    }
}

impl litellm_app::integrations::RequestEventControls for EventControlSlot {
    fn resolve(
        &self,
        principal: &Principal,
        controls: &litellm_domain::controls::RequestControls,
    ) -> litellm_domain::usage::event::EventControls {
        let inner = Arc::clone(&self.0.lock().unwrap_or_else(PoisonError::into_inner));
        inner.resolve(principal, controls)
    }
}

/// A port nothing listens on.
pub(crate) fn closed_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

pub(crate) fn closed_base() -> Url {
    Url::parse(&format!("http://127.0.0.1:{}/v1", closed_port())).unwrap()
}

pub(in crate::app) fn base_of(addr: SocketAddr) -> Url {
    Url::parse(&format!("http://{addr}/v1")).unwrap()
}

impl Rig {
    /// Installs a real semantic cache over `store`, sealed with the rig's team keys, and makes
    /// the exact cache report that its lookups ran, as a cache of a caching group does.
    pub(in crate::app) fn install_semantic(
        &self,
        store: Arc<dyn litellm_ports::semantic_cache::SemanticStore>,
    ) {
        let layer = SemanticCache::new(
            store,
            Arc::clone(&self.semantic_sealer),
            self.stack.running.handle.clone(),
            Arc::new(SystemClock),
            Arc::new(Unlimited),
            SemanticConfig {
                max_query_bytes: 4096,
                max_payload_bytes: 65_536,
                candidates: 3,
                embed_timeout: Duration::from_secs(10),
            },
        );
        *self
            .semantic
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Arc::new(layer);
        self.cache_runs.store(true, Ordering::SeqCst);
    }

    /// A gateway-wide group served by the embeddings stub, granted to the caller.
    pub(in crate::app) async fn semantic_embedder(&self) -> ModelGroupId {
        let group = self
            .group("embedder", ModelGroupKind::Exact, Default::default())
            .await;
        self.deployment(group, STUB_EMBED, closed_base(), "text-embedding-3-small")
            .await;
        group
    }
}

/// Retention that limits nothing.
struct Unlimited;

impl litellm_ports::cache::RetentionSource for Unlimited {
    fn limits<'a>(
        &'a self,
        _: litellm_domain::ids::OrgId,
        _: litellm_domain::ids::TeamId,
    ) -> BoxFuture<
        'a,
        Result<litellm_domain::cache::RetentionLimits, litellm_ports::cache::RetentionError>,
    > {
        Box::pin(async { Ok(litellm_domain::cache::RetentionLimits::default()) })
    }
}

impl Rig {
    pub(crate) async fn open(case: &str, setup: Setup) -> Rig {
        Rig::open_with(case, setup, false).await
    }

    pub(in crate::app) async fn open_with(
        case: &str,
        setup: Setup,
        allow_fault_injection: bool,
    ) -> Rig {
        Rig::open_full(case, setup, allow_fault_injection, Vec::new()).await
    }

    pub(in crate::app) async fn open_full(
        case: &str,
        setup: Setup,
        allow_fault_injection: bool,
        plugins: Vec<PluginBinding>,
    ) -> Rig {
        Rig::open_timed(
            case,
            setup,
            allow_fault_injection,
            plugins,
            Duration::from_secs(30),
        )
        .await
    }

    /// As [`Rig::open_full`], with the time a blocked write to a client stream may take.
    pub(in crate::app) async fn open_timed(
        case: &str,
        setup: Setup,
        allow_fault_injection: bool,
        plugins: Vec<PluginBinding>,
        stream_write_timeout: Duration,
    ) -> Rig {
        Rig::open_tuned(
            case,
            setup,
            allow_fault_injection,
            plugins,
            stream_write_timeout,
            |_| {},
        )
        .await
    }

    /// As [`Rig::open_timed`], with `tune` applied to the pipeline's settings.
    pub(in crate::app) async fn open_tuned(
        case: &str,
        setup: Setup,
        allow_fault_injection: bool,
        plugins: Vec<PluginBinding>,
        stream_write_timeout: Duration,
        tune: impl FnOnce(&mut InferenceConfig),
    ) -> Rig {
        Rig::open_configured(
            case,
            setup,
            allow_fault_injection,
            plugins,
            stream_write_timeout,
            tune,
            &PrometheusConfig::default(),
            false,
        )
        .await
    }

    /// As [`Rig::open_tuned`], with the registry built from `prometheus` and, when
    /// `whitelist_caller`, the caller's organization on the metrics whitelist.
    #[allow(clippy::too_many_arguments)] // the rig's knobs, kept apart rather than boxed
    pub(in crate::app) async fn open_configured(
        case: &str,
        setup: Setup,
        allow_fault_injection: bool,
        plugins: Vec<PluginBinding>,
        stream_write_timeout: Duration,
        tune: impl FnOnce(&mut InferenceConfig),
        prometheus: &PrometheusConfig,
        whitelist_caller: bool,
    ) -> Rig {
        Rig::open_assembled(
            case,
            setup,
            allow_fault_injection,
            plugins,
            stream_write_timeout,
            tune,
            prometheus,
            whitelist_caller,
            None,
            false,
        )
        .await
    }

    /// As [`Rig::open`], with the provider id `anthropic` served by a messages-native stub
    /// ([`Rig::stub_messages_anthropic`]) instead of the chat stub.
    pub(in crate::app) async fn open_messages_native_anthropic(case: &str, setup: Setup) -> Rig {
        Rig::open_assembled(
            case,
            setup,
            false,
            Vec::new(),
            Duration::from_secs(30),
            |_| {},
            &PrometheusConfig::default(),
            false,
            None,
            true,
        )
        .await
    }

    /// As [`Rig::open`], with the router attached to a priority queue of `limits` over the rig's
    /// Redis (design §8.24.8).
    pub(in crate::app) async fn open_queued(
        case: &str,
        setup: Setup,
        limits: litellm_domain::router::priority_queue::QueueLimits,
    ) -> Rig {
        Rig::open_assembled(
            case,
            setup,
            false,
            Vec::new(),
            Duration::from_secs(30),
            |_| {},
            &PrometheusConfig::default(),
            false,
            Some(limits),
            false,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)] // the rig's knobs, kept apart rather than boxed
    async fn open_assembled(
        case: &str,
        setup: Setup,
        allow_fault_injection: bool,
        plugins: Vec<PluginBinding>,
        stream_write_timeout: Duration,
        tune: impl FnOnce(&mut InferenceConfig),
        prometheus: &PrometheusConfig,
        whitelist_caller: bool,
        queue: Option<litellm_domain::router::priority_queue::QueueLimits>,
        anthropic_messages_native: bool,
    ) -> Rig {
        let mut stack = Stack::open(case, setup).await;
        stack.running.caught_up(&stack.fx).await;
        let responses_kek = KekId("responses-kek".to_owned());
        PgKekStore::new(&stack.pools)
            .initialize(&responses_kek)
            .await
            .unwrap();
        {
            let mut tx = stack.fx.h.pool.begin().await.unwrap();
            bump(&mut tx, &ConfigScope::Global).await.unwrap();
            tx.commit().await.unwrap();
        }
        stack.running.caught_up(&stack.fx).await;
        let handle = stack.running.handle.clone();
        let health_redis = TestRedis::new(&format!("{case}-health")).unwrap();
        let affinity_delay = Arc::new(AtomicU64::new(0));
        let sessions_store = Arc::new(FlakySessions {
            inner: RedisSessionSummaries::new(
                connect(&health_redis).await,
                KeySpace::new(health_redis.prefix()),
            ),
            down: AtomicBool::new(false),
            writes: AtomicU64::new(0),
        });
        let session_fallback = Arc::new(ScriptedFallback::default());
        let tasks = tokio_util::task::TaskTracker::new();
        let affinity_window = Window::default();
        let store = Arc::new(Store {
            inner: RedisHealthStore::new(
                connect(&health_redis).await,
                KeySpace::new(health_redis.prefix()),
            ),
            delay: Arc::clone(&affinity_delay),
            window: Arc::clone(&affinity_window),
        });
        let clock = Arc::new(SystemClock);
        let stub = Arc::new(StubChat::default());
        let stub_anthropic = Arc::new(StubChat::named(ANTHROPIC_STUB));
        let stub_openai = Arc::new(StubChat::named(OPENAI_STUB));
        let stub_messages = Arc::new(StubMessages::default());
        let stub_messages_anthropic = Arc::new(StubMessages::named(ANTHROPIC_STUB));
        let anthropic_ports = if anthropic_messages_native {
            stub_messages_anthropic.ports()
        } else {
            stub_anthropic.ports()
        };
        let stub_embed = Arc::new(StubEmbeddings::default());
        let stub_count = Arc::new(StubCount::default());
        let stub_gemini = Arc::new(super::gemini_native::StubGemini::default());
        let stub_runs = Arc::new(crate::app::async_jobs::stub_runs::StubRuns::default());
        let stub_media = Arc::new(super::images::StubMedia::default());
        let stub_responses = Arc::new(StubResp::default());
        let stub_realtime = Arc::new(crate::app::session::StubRealtimeProvider::default());
        let providers = Arc::new(
            ProviderRegistry::new(
                IDS.map(|id| adapter(id, &handle).ports())
                    .into_iter()
                    .chain([
                        stub.ports(),
                        anthropic_ports,
                        stub_openai.ports(),
                        stub_messages.ports(),
                        stub_embed.ports(),
                        stub_count.ports(),
                        stub_gemini.ports(),
                        stub_runs.ports(),
                        stub_media.ports(),
                        stub_responses.ports(),
                        stub_realtime.ports(),
                        tokenizing_adapter(&handle).ports(),
                        ollama_adapter(&handle).ports(),
                    ]),
            )
            .unwrap(),
        );
        let health = Arc::new(HealthView::new(store.clone(), clock.clone()));
        let mut router = Router::new(
            handle.clone(),
            Arc::clone(&providers),
            Arc::clone(&health),
            store,
            clock.clone(),
            Arc::new(Zero),
        );
        if let Some(limits) = queue {
            let queue = litellm_infra_redis::RedisPriorityQueue::new(
                connect(&health_redis).await,
                KeySpace::new(health_redis.prefix()),
            );
            router = router.with_priority_queue(litellm_app::router::queue::QueueRuntime::new(
                Arc::new(queue),
                limits,
                "rig".to_owned(),
            ));
        }
        let router = Arc::new(router);
        let whitelist = if whitelist_caller {
            BTreeSet::from([stack.fx.org])
        } else {
            BTreeSet::new()
        };
        let metrics = Arc::new(MetricsRegistry::with_prometheus(whitelist, prometheus).unwrap());
        let attached = Arc::new(super::attached::ScriptedAttached::default());
        let event_controls = Arc::new(EventControlSlot(Mutex::new(Arc::new(
            litellm_app::integrations::NoEventControls,
        ))));
        let content = Arc::new(ContentSlot(Mutex::new(Arc::new(
            litellm_app::integrations::NoContent,
        ))));
        let guardrails = Arc::new(GuardrailSlot(Mutex::new(Arc::new(NoGuardrails))));
        let prompt_gate = Arc::new(PromptGate(Mutex::new(RuntimeDecision::Allowed)));
        let prompt_creds = Arc::new(crate::app::prompts::peer::Creds::default());
        let plans = Arc::new(Mutex::new(Vec::new()));
        let admit_delay = Arc::new(AtomicU64::new(0));
        let admit_window = Window::default();
        let caps = Arc::new(Caps(Mutex::new(BTreeSet::new())));
        let cache_seen = Arc::new(Mutex::new(Vec::new()));
        let cache_slot = Arc::new(Mutex::new(None));
        let cache_reuse = Arc::new(AtomicBool::new(false));
        let cache_runs = Arc::new(AtomicBool::new(false));
        let semantic = Arc::new(SemanticSlot(Mutex::new(Arc::new(NoSemantic))));
        let settle_retries = Arc::new(AtomicU64::new(0));
        let settled = Arc::new(Mutex::new(Vec::new()));
        let dropped_at_settle = Arc::new(Mutex::new(Vec::new()));
        let sealer = {
            let mut material = [0u8; 32];
            rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut material);
            let id = KekId("inference-kek".to_owned());
            let ring = KeyRing::from_material(
                id.clone(),
                SecretValue::new(base64::Engine::encode(
                    &base64::engine::general_purpose::STANDARD,
                    material,
                )),
            )
            .unwrap();
            Arc::new(KeyRingSealer::new(&ring, id).unwrap())
        };
        let responses_repo = PgResponseRepo::new(&stack.pools);
        let team_sealer = {
            let mut material = [0u8; 32];
            rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut material);
            let ring = KeyRing::from_material(
                responses_kek,
                SecretValue::new(base64::Engine::encode(
                    &base64::engine::general_purpose::STANDARD,
                    material,
                )),
            )
            .unwrap();
            Arc::new(TeamSealer::new(
                ring,
                PgTeamDekRepo::new(&stack.pools),
                handle.clone(),
                Duration::from_secs(60),
                16,
            ))
        };
        let store_counts = Arc::new(StoreCounts::default());
        let responses = ResponsesService {
            store: Arc::new(CountingStore {
                inner: Arc::new(StoredResponses::new(
                    responses_repo.clone(),
                    Arc::clone(&team_sealer),
                )),
                counts: Arc::clone(&store_counts),
            }),
            cfg: ResponsesConfig::default(),
            registry: litellm_app::responses::background::BackgroundRegistry::new(
                ResponsesConfig::default().background.max_executions,
            ),
            wake: Arc::new(litellm_infra_redis::RedisEventWake::new(
                connect(&health_redis).await,
                KeySpace::new(health_redis.prefix()),
            )),
        };
        let semantic_sealer = Arc::clone(&team_sealer);
        let bindings_sealer: Arc<dyn litellm_app::resources::BindingSealer> = team_sealer;
        let resources_repo = Arc::new(litellm_infra_postgres::resources::PgResourceRepo::new(
            &stack.pools,
        ));
        let resources = Arc::new(litellm_app::resources::ManagedResourceService::new(
            Arc::clone(&resources_repo) as Arc<dyn litellm_ports::resources::ResourceRepo>,
            Arc::clone(&bindings_sealer),
            handle.clone(),
            clock.clone(),
            Arc::new(UlidGen),
            litellm_app::resources::Deleters::default(),
            litellm_app::resources::ResourcesConfig::default(),
        ));
        let tokenizers: Tokenizers = BTreeMap::from([
            (
                "o200k_base",
                Arc::new(TiktokenTokenizer::new(Encoding::O200kBase).unwrap()) as Arc<_>,
            ),
            (
                "cl100k_base",
                Arc::new(TiktokenTokenizer::new(Encoding::Cl100kBase).unwrap()) as Arc<_>,
            ),
        ]);
        let mut cfg = InferenceConfig {
            allow_fault_injection,
            estimate_tokenizer: "o200k_base",
            plugin_policy_version: 1,
            stream_write_timeout,
            embeddings_max_inputs: 2048,
            part_concurrency: std::num::NonZeroUsize::new(8).unwrap_or(std::num::NonZeroUsize::MIN),
            part_buffer: std::num::NonZeroUsize::new(256).unwrap_or(std::num::NonZeroUsize::MIN),
            settle_retries: 3,
        };
        tune(&mut cfg);
        let admission: Arc<dyn CallAdmission> = Arc::new(Admission {
            inner: Arc::new(
                stack
                    .service_with(stack.cfg)
                    .with_refusal_metrics(Arc::clone(&metrics) as Arc<dyn ServiceMetrics>),
            ),
            plans: Arc::clone(&plans),
            delay: Arc::clone(&admit_delay),
            window: Arc::clone(&admit_window),
            retries: Arc::clone(&settle_retries),
            settled: Arc::clone(&settled),
            dropped: Arc::clone(&stub.dropped),
            dropped_at_settle: Arc::clone(&dropped_at_settle),
        });
        let credentials: Arc<dyn CredentialResolver> = Arc::new(Keys(
            IDS.iter()
                .map(|id| ((*id).to_owned(), adapter(id, &stack.running.handle)))
                .collect(),
        ));
        let jobs_repo = Arc::new(litellm_infra_postgres::async_jobs::PgAsyncJobRepo::new(
            &stack.pools,
        ));
        let jobs = Arc::new(litellm_app::jobs::async_jobs::AsyncJobService::new(
            litellm_app::jobs::async_jobs::JobServices {
                repo: Arc::clone(&jobs_repo) as Arc<dyn litellm_ports::async_jobs::AsyncJobRepo>,
                resources: Arc::clone(&resources),
                admission: Arc::clone(&admission),
                credentials: Arc::clone(&credentials),
                sealer: Arc::clone(&bindings_sealer),
                snapshot: handle.clone(),
                clock: clock.clone(),
                ids: Arc::new(UlidGen),
            },
            litellm_app::jobs::async_jobs::JobsConfig::default(),
        ));
        let smart = Arc::new(SwitchSmart::default());
        let shadow = Arc::new(SwitchShadow::default());
        let agents = Arc::new(litellm_app::agents::AgentReach {
            repo: Arc::new(litellm_infra_postgres::agents::PgAgentRepo::new(
                &stack.pools,
                litellm_app::agents::SystemTeamSealer::new(
                    Arc::clone(&semantic_sealer),
                    handle.clone(),
                ),
            )),
            grants: Arc::new(litellm_infra_postgres::agents::PgAgentGrants::new(
                &stack.pools,
            )),
        });
        let svc = PipelineServices {
            auth: ApiAuthenticator::new(stack.running.authenticator()),
            admission,
            router,
            cache: Arc::new(SeenCache {
                seen: Arc::clone(&cache_seen),
                slot: Arc::clone(&cache_slot),
                reuse: Arc::clone(&cache_reuse),
                runs: Arc::clone(&cache_runs),
            }),
            semantic: Arc::clone(&semantic) as Arc<dyn SemanticLayer>,
            plugins: Arc::from(plugins),
            guardrails: Arc::clone(&guardrails) as Arc<dyn GuardrailBinder>,
            prompts: Arc::new(RepoPromptExpander::new(
                PgPromptRepo::new(&stack.pools),
                MiniJinjaEngine::new(EngineLimits::default()),
                Arc::clone(&prompt_gate) as Arc<dyn RuntimeGate>,
                Arc::new(crate::app::prompts::peer::test_sources(
                    &stack.pools,
                    Arc::clone(&prompt_creds),
                    litellm_ports::platform::FetchLimits {
                        timeout: Duration::from_secs(5),
                        max_bytes: 256 * 1024,
                    },
                )),
            )),
            attached: Arc::clone(&attached) as Arc<dyn litellm_app::inference::AttachedRuntime>,
            providers,
            snapshot: handle,
            tokenizers: Arc::new(tokenizers),
            sealer: Arc::clone(&sealer) as Arc<_>,
            metrics: metrics.clone(),
            service_metrics: metrics.clone(),
            request_end: Arc::new(
                litellm_infra_postgres::integrations::PgRequestEndWriter::new(&stack.pools),
            ),
            clock,
            ids: Arc::new(UlidGen),
            rng: Arc::new(Zero),
            capabilities: caps.clone(),
            credentials,
            effort: Arc::new(litellm_app::bridge::EffortTable::default()),
            responses,
            resources,
            jobs,
            content: Arc::clone(&content) as Arc<_>,
            event_controls: Arc::clone(&event_controls) as Arc<_>,
            cfg,
            sessions: Arc::new(SessionSummaries::new(
                Arc::clone(&sessions_store) as Arc<_>,
                Arc::clone(&session_fallback) as Arc<_>,
                metrics.clone(),
                tasks.clone(),
            )),
            tasks,
            prompt_cache: Some(Arc::new(
                litellm_app::inference::PromptCacheObservations::with_keys(
                    Arc::new(litellm_infra_redis::prompt_cache::RedisPromptCache::new(
                        connect(&health_redis).await,
                        KeySpace::new(health_redis.prefix()),
                    )),
                    vec![zeroize::Zeroizing::new(PROMPT_CACHE_KEY)],
                ),
            )),
            smart: Arc::clone(&smart) as Arc<dyn litellm_app::router::smart::hook::SmartRouting>,
            shadow: Arc::clone(&shadow)
                as Arc<dyn litellm_app::router::smart::shadow_stage::ShadowStaging>,
            agents,
        };
        let svc = Arc::new(svc);
        Rig {
            pipe: CallPipeline::new(Arc::clone(&svc)),
            smart,
            shadow,
            attached,
            event_controls,
            content,
            svc,
            sealer,
            responses_repo,
            resources_repo,
            jobs_repo,
            bindings_sealer,
            store_counts,
            stub_responses,
            stub_realtime,
            stub,
            stub_anthropic,
            stub_openai,
            stub_messages,
            stub_messages_anthropic,
            stub_embed,
            stub_count,
            stub_gemini,
            stub_runs,
            stub_media,
            cache_slot,
            cache_reuse,
            semantic,
            semantic_sealer,
            cache_runs,
            settle_retries,
            settled,
            dropped_at_settle,
            health,
            stack,
            plans,
            cache_seen,
            metrics,
            caps,
            admit_delay,
            admit_window,
            affinity_delay,
            affinity_window,
            sessions_store,
            session_fallback,
            guardrails,
            prompt_gate,
            _health: health_redis,
        }
    }

    /// A gateway-wide group granted to the caller's organization.
    pub(crate) async fn group(
        &self,
        name: &str,
        kind: ModelGroupKind,
        policy: GroupPolicy,
    ) -> ModelGroupId {
        self.group_granted(name, kind, policy, true).await
    }

    /// A gateway-wide group; `granted` is whether the caller's organization may use it.
    pub(in crate::app) async fn group_granted(
        &self,
        name: &str,
        kind: ModelGroupKind,
        policy: GroupPolicy,
        granted: bool,
    ) -> ModelGroupId {
        let pool = &self.stack.fx.h.pool;
        let id = ModelFixture::group(pool, None, name, kind, &policy)
            .await
            .unwrap();
        if granted {
            sqlx::query!(
                "INSERT INTO grants (id, model_group_id, org_id, team_id, project_id, created_by_user_id) \
             VALUES ($1, $2, $3, $4, $5, $6)",
            to_uuid(Ulid::new()),
            to_uuid(id.ulid()),
            Some(to_uuid(self.stack.fx.org.ulid())),
            None::<uuid::Uuid>,
            None::<uuid::Uuid>,
            to_uuid(self.stack.fx.owner.ulid())
        )
        .execute(pool)
        .await
            .unwrap();
        }
        id
    }

    /// A gateway-wide smart router group granted to the caller's organization.
    pub(in crate::app) async fn smart_router_group(&self, name: &str) -> ModelGroupId {
        self.smart_router_group_of(
            name,
            "quality",
            serde_json::json!({"available_models": ["unused"]}),
        )
        .await
    }

    /// A gateway-wide smart router group over a profile of `kind` stored as `config`.
    pub(in crate::app) async fn smart_router_group_of(
        &self,
        name: &str,
        kind: &str,
        config: serde_json::Value,
    ) -> ModelGroupId {
        self.smart_router_group_in(None, name, kind, config, true)
            .await
    }

    /// A smart router group of `owner` (`None` = gateway-wide) over a profile of `kind` stored as
    /// `config`; `granted` is whether the caller's organization is granted it (a private group of
    /// the caller's own organization needs no grant, one of another organization can never be).
    pub(in crate::app) async fn smart_router_group_in(
        &self,
        owner: Option<litellm_domain::ids::OrgId>,
        name: &str,
        kind: &str,
        config: serde_json::Value,
        granted: bool,
    ) -> ModelGroupId {
        let pool = &self.stack.fx.h.pool;
        let profile = ModelFixture::router_profile(pool, owner, name, kind, config)
            .await
            .unwrap();
        let id = ModelFixture::smart_router_group(pool, owner, name, profile)
            .await
            .unwrap();
        // The router group opts in to the callers' routing hints (`smart_routing_hints`).
        sqlx::query!(
            "UPDATE model_groups SET routing_policy = $2 WHERE id = $1",
            to_uuid(id.ulid()),
            serde_json::json!({ "flags": ["smart_routing_hints"] })
        )
        .execute(pool)
        .await
        .unwrap();
        if granted {
            sqlx::query!(
                "INSERT INTO grants (id, model_group_id, org_id, team_id, project_id, created_by_user_id) \
                 VALUES ($1, $2, $3, $4, $5, $6)",
                to_uuid(Ulid::new()),
                to_uuid(id.ulid()),
                Some(to_uuid(self.stack.fx.org.ulid())),
                None::<uuid::Uuid>,
                None::<uuid::Uuid>,
                to_uuid(self.stack.fx.owner.ulid())
            )
            .execute(pool)
            .await
            .unwrap();
        }
        id
    }

    /// Sets the `default_target` column of the gateway-wide router profile `profile` (the single
    /// source of a profile's default target, design §8.24.1); publish afterwards.
    pub(in crate::app) async fn set_default_target(&self, profile: &str, target: &str) {
        sqlx::query!(
            "UPDATE router_profiles SET default_target = $2 WHERE name = $1 AND owner_org IS NULL",
            profile,
            target
        )
        .execute(&self.stack.fx.h.pool)
        .await
        .unwrap();
    }

    pub(in crate::app) async fn wildcard(
        &self,
        pattern: &str,
        wildcard: WildcardPolicy,
    ) -> ModelGroupId {
        self.group(
            pattern,
            ModelGroupKind::Wildcard,
            GroupPolicy {
                wildcard: Some(wildcard),
                ..GroupPolicy::default()
            },
        )
        .await
    }

    pub(crate) async fn deployment(
        &self,
        group: ModelGroupId,
        provider: &str,
        base_url: Url,
        upstream_model: &str,
    ) -> DeploymentId {
        self.deployment_with(
            group,
            provider,
            base_url,
            upstream_model,
            &DeploymentParams::default(),
        )
        .await
    }

    pub(crate) async fn deployment_with(
        &self,
        group: ModelGroupId,
        provider: &str,
        base_url: Url,
        upstream_model: &str,
        params: &DeploymentParams,
    ) -> DeploymentId {
        ModelFixture::deployment(
            &self.stack.fx.h.pool,
            group,
            provider,
            &Endpoint::Url { base_url },
            upstream_model,
            params,
        )
        .await
        .unwrap()
    }

    /// Publishes the rows written since the last call and waits until the snapshot has them.
    pub(crate) async fn publish(&mut self) {
        let mut tx = self.stack.fx.h.pool.begin().await.unwrap();
        bump(&mut tx, &ConfigScope::Global).await.unwrap();
        tx.commit().await.unwrap();
        self.stack.running.caught_up(&self.stack.fx).await;
    }

    /// The principal the rig's key authenticates as.
    pub(in crate::app) async fn principal(&self) -> Arc<Principal> {
        let inbound = self.inbound(json!({}), &[]);
        litellm_app::identity::api_auth::ApiAuthentication::authenticate_inference(
            &self.svc.auth,
            inbound.creds.as_ref(),
            &inbound.ctx,
        )
        .await
        .unwrap()
    }

    pub(in crate::app) fn inbound(&self, body: Value, headers: &[(&str, &str)]) -> Inbound {
        Inbound {
            creds: Some(Credentials::Bearer(self.stack.key.secret.clone())),
            ctx: RequestContext {
                peer: [127, 0, 0, 1].into(),
                client_ip: [127, 0, 0, 1].into(),
                method: "POST".to_owned(),
                route: "/v1/chat/completions".to_owned(),
                trusted_peer: false,
                identity_headers: BTreeMap::new(),
                webhook_headers: BTreeMap::new(),
            },
            headers: headers
                .iter()
                .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
                .collect(),
            api_version: None,
            body: Bytes::from(body.to_string()),
            request_id: RequestId::from_ulid(Ulid::new()),
            trace: None,
            cancel: tokio_util::sync::CancellationToken::new(),
        }
    }

    pub(in crate::app) fn session_inbound(
        &self,
        query: &[(&str, &str)],
    ) -> litellm_app::session::SessionInbound {
        litellm_app::session::SessionInbound {
            creds: Some(Credentials::Bearer(self.stack.key.secret.clone())),
            ctx: RequestContext {
                peer: [127, 0, 0, 1].into(),
                client_ip: [127, 0, 0, 1].into(),
                route: "/v1/realtime".to_owned(),
                trusted_peer: false,
                identity_headers: BTreeMap::new(),
                method: "POST".to_owned(),
                webhook_headers: BTreeMap::new(),
            },
            query: query
                .iter()
                .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
                .collect(),
            request_id: RequestId::from_ulid(Ulid::new()),
            cancel: tokio_util::sync::CancellationToken::new(),
        }
    }

    pub(crate) fn pg(&self) -> &sqlx::PgPool {
        &self.stack.fx.h.pool
    }

    pub(crate) async fn call(
        &self,
        body: Value,
        headers: &[(&str, &str)],
    ) -> Result<litellm_app::inference::CallResponse<ChatEndpoint>, AppError> {
        self.pipe.run(self.inbound(body, headers)).await
    }

    /// `(operations, last attempt index)` of a request.
    pub(crate) async fn attempts(&self, request: RequestId) -> (i64, i32) {
        let row = sqlx::query!(
            r#"SELECT count(*) AS "ops!", count(DISTINCT period_anchor) AS "anchors!",
                      max(attempt_index) AS "last_attempt!"
                 FROM billing_operations WHERE request_id = $1"#,
            to_uuid(request.ulid())
        )
        .fetch_one(&self.stack.fx.h.pool)
        .await
        .unwrap();
        (row.ops, row.last_attempt)
    }
}

pub(crate) fn chat(model: &str) -> Value {
    json!({ "model": model, "messages": [{ "role": "user", "content": "hi" }] })
}

impl Rig {
    pub(crate) async fn close(self) {
        self.stack.close().await;
    }
}

impl Rig {
    /// A pipeline of another endpoint family over the same services.
    pub(in crate::app) fn pipeline<E: litellm_app::inference::CallEndpoint>(
        &self,
    ) -> CallPipeline<E, Api> {
        CallPipeline::new(Arc::clone(&self.svc))
    }
}

/// What a test plugin does to the call.
#[derive(Clone, Copy)]
pub(in crate::app) enum Edit {
    RewriteAnswer,
    RejectAnswer,
    RejectDuring,
    /// Rejects from `during_call` only after a pause, so that it lands while several attempts run.
    RejectDuringLate,
    SetTemperature,
    Reject,
    ChangeModel,
}

pub(in crate::app) struct Editor(pub(in crate::app) Edit);

impl litellm_ports::plugin::Plugin for Editor {
    fn id(&self) -> &str {
        "editor"
    }

    fn hooks(&self) -> litellm_ports::plugin::HookSet {
        litellm_ports::plugin::HookSet {
            pre_call: true,
            post_call: matches!(self.0, Edit::RewriteAnswer | Edit::RejectAnswer),
            during_call: matches!(self.0, Edit::RejectDuring | Edit::RejectDuringLate),
            ..litellm_ports::plugin::HookSet::default()
        }
    }

    fn during_call<'a>(
        &'a self,
        _: &'a litellm_ports::plugin::CallContextView,
    ) -> BoxFuture<'a, litellm_ports::plugin::PluginResult> {
        let rejects = matches!(self.0, Edit::RejectDuring | Edit::RejectDuringLate);
        let late = matches!(self.0, Edit::RejectDuringLate);
        Box::pin(async move {
            if late {
                tokio::time::sleep(Duration::from_millis(400)).await;
            }
            Ok(if rejects {
                litellm_ports::plugin::PluginOutcome::reject(
                    451,
                    "during_blocked".to_owned(),
                    "no".to_owned(),
                    None,
                )
            } else {
                litellm_ports::plugin::PluginOutcome::CONTINUE
            })
        })
    }

    fn post_call<'a>(
        &'a self,
        _: &'a litellm_ports::plugin::CallContextView,
        out: &'a mut litellm_ports::plugin::ResponseView,
    ) -> BoxFuture<'a, litellm_ports::plugin::PluginResult> {
        if matches!(self.0, Edit::RejectAnswer) {
            return Box::pin(std::future::ready(Ok(
                litellm_ports::plugin::PluginOutcome::reject(
                    451,
                    "answer_blocked".to_owned(),
                    "no".to_owned(),
                    None,
                ),
            )));
        }
        out.body["choices"][0]["message"]["content"] = json!("rewritten");
        Box::pin(std::future::ready(Ok(
            litellm_ports::plugin::PluginOutcome::MODIFY,
        )))
    }

    fn pre_call<'a>(
        &'a self,
        ctx: &'a mut litellm_ports::plugin::CallContextView,
    ) -> BoxFuture<'a, litellm_ports::plugin::PluginResult> {
        use litellm_ports::plugin::PluginOutcome;
        let outcome = match self.0 {
            Edit::SetTemperature => {
                ctx.request["temperature"] = json!(0.25);
                PluginOutcome::MODIFY
            }
            Edit::ChangeModel => {
                ctx.request["model"] = json!("somewhere-else");
                PluginOutcome::MODIFY
            }
            Edit::RewriteAnswer
            | Edit::RejectAnswer
            | Edit::RejectDuring
            | Edit::RejectDuringLate => PluginOutcome::CONTINUE,
            Edit::Reject => {
                PluginOutcome::reject(451, "blocked_by_policy".to_owned(), "no".to_owned(), None)
            }
        };
        Box::pin(std::future::ready(Ok(outcome)))
    }
}

pub(in crate::app) fn binding(edit: Edit) -> PluginBinding {
    PluginBinding {
        plugin: Arc::new(Editor(edit)),
        failure_mode: litellm_app::plugins::FailureMode::FailClosed,
        timeout: Duration::from_secs(5),
        mode: litellm_app::plugins::PluginMode::Blocking,
        requires_full_response: false,
        full_buffer_limit: None,
        during: Default::default(),
    }
}

/// The provider id of [`StubChat`].
pub(crate) const STUB: &str = "stubchat";

/// The key the rig fingerprints prompt-cache prefixes under.
pub(in crate::app) const PROMPT_CACHE_KEY: [u8; 32] = [5; 32];

/// The provider ids a request-shaping gate keys on, answered by a chat stub.
pub(in crate::app) const ANTHROPIC_STUB: &str = "anthropic";
pub(in crate::app) const OPENAI_STUB: &str = "openai";

/// A typed `ChatProvider` injected through the port (plan E-T21-1, the narrow exception to D2):
/// it returns `Outcome::Complete` with a usage the test chooses, only so that the repository's
/// settlement arithmetic, headers, cache write and plugin flow run. It imitates no provider's
/// bytes; real-byte replays belong to Task 33.
pub(crate) struct StubChat {
    /// The provider id the stub answers to (`STUB` unless it stands in for a named provider).
    pub(in crate::app) id: &'static str,
    pub(crate) calls: AtomicUsize,
    pub(in crate::app) usage: litellm_domain::usage::Usage,
    /// The usage the next complete calls report instead of `usage`.
    pub(in crate::app) reported: Mutex<Option<litellm_domain::usage::Usage>>,
    /// The failure the next calls return instead of a response.
    pub(in crate::app) fail: Mutex<Option<litellm_ports::provider::UpstreamError>>,
    /// The requests the provider received.
    pub(in crate::app) seen: Mutex<Vec<litellm_protocol::chat::Request>>,
    /// The frozen request bytes the cost bound was asked about.
    pub(in crate::app) raws: Mutex<Vec<bytes::Bytes>>,
    /// The client headers each call carried.
    pub(crate) client_headers: Mutex<Vec<litellm_ports::provider::ClientHeaders>>,
    /// Return a usage whose prompt total overflows (the call then cannot be priced).
    pub(in crate::app) overflow: AtomicBool,
    /// Hold the next call until `release` (after announcing itself on `entered`).
    pub(in crate::app) pause: AtomicBool,
    pub(in crate::app) entered: tokio::sync::Notify,
    pub(in crate::app) release: tokio::sync::Notify,
    /// The streams the next streaming calls return, one script per call; a call with no script
    /// left gets [`default_script`]. The items are typed chunks the test chooses, only to drive
    /// the repository's commit point, settlement and ending (same D2 exception as above).
    pub(in crate::app) scripts: Mutex<VecDeque<Vec<Scripted>>>,
    /// How many upstream streams were dropped, which is what cancelling the upstream amounts to.
    pub(in crate::app) dropped: Arc<AtomicUsize>,
    /// Whether the deployment declares `stream_options` among its parameters.
    pub(in crate::app) stream_options: AtomicBool,
    /// The deployment's adapter declares no assistant prefill (the catalog may still list it).
    pub(in crate::app) no_prefill: AtomicBool,
    /// What each input token adds to the cost bound the stub reports (zero: a fixed bound).
    pub(in crate::app) bound_per_input_token: Mutex<rust_decimal::Decimal>,
    /// The refusal the cost bound answers instead of a bound (`None`: it bounds the call).
    pub(in crate::app) bound_refusal: Mutex<Option<litellm_domain::cost::bound::Unboundable>>,
    /// The assistant messages the next complete calls answer with, one per call (a message that
    /// carries `tool_calls` makes the call a tool-calling turn); a call with none left answers
    /// with the plain text `original`.
    pub(crate) answers: Mutex<VecDeque<Value>>,
}

/// One step of a scripted upstream stream.
pub(in crate::app) enum Scripted {
    Chunk(Value),
    Usage(litellm_domain::usage::Usage),
    Fail(litellm_ports::provider::UpstreamError),
    /// The upstream goes silent here and stays open.
    Stall,
    /// The next item waits this long before it arrives.
    Pause(std::time::Duration),
    /// Runs when the stream is polled up to the next item, not when it is built.
    Hook(Box<dyn FnOnce() + Send>),
}

/// Counts the stream it lives in once that is dropped.
struct DropCount(Arc<AtomicUsize>);

impl Drop for DropCount {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

/// A chat chunk of the given choice delta.
pub(in crate::app) fn delta(delta: Value) -> Scripted {
    Scripted::Chunk(json!({
        "id": "stub-1", "object": "chat.completion.chunk", "created": 1, "model": "stub",
        "choices": [{"index": 0, "delta": delta}],
    }))
}

pub(in crate::app) fn finish() -> Scripted {
    Scripted::Chunk(json!({
        "id": "stub-1", "object": "chat.completion.chunk", "created": 1, "model": "stub",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }))
}

/// The usage-only chunk an OpenAI-shaped upstream sends when it was asked for usage.
pub(in crate::app) fn usage_chunk(prompt: u64, completion: u64) -> Scripted {
    Scripted::Chunk(json!({
        "id": "stub-1", "object": "chat.completion.chunk", "created": 1, "model": "stub",
        "choices": [],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                  "total_tokens": prompt + completion},
    }))
}

/// A whole answer: the role chunk, one text chunk, the finish chunk, the usage chunk and the
/// usage the adapter reports at the end.
pub(in crate::app) fn default_script(usage: &litellm_domain::usage::Usage) -> Vec<Scripted> {
    vec![
        delta(json!({"role": "assistant", "content": ""})),
        delta(json!({"content": "hello"})),
        finish(),
        usage_chunk(usage.input_uncached, usage.output_text),
        Scripted::Usage(usage.clone()),
    ]
}

impl Default for StubChat {
    fn default() -> StubChat {
        StubChat {
            id: STUB,
            calls: AtomicUsize::new(0),
            usage: litellm_domain::usage::Usage {
                input_uncached: 10,
                output_text: 20,
                ..litellm_domain::usage::Usage::default()
            },
            reported: Mutex::new(None),
            fail: Mutex::new(None),
            seen: Mutex::new(Vec::new()),
            raws: Mutex::new(Vec::new()),
            client_headers: Mutex::new(Vec::new()),
            overflow: AtomicBool::new(false),
            pause: AtomicBool::new(false),
            entered: tokio::sync::Notify::new(),
            release: tokio::sync::Notify::new(),
            scripts: Mutex::new(VecDeque::new()),
            dropped: Arc::new(AtomicUsize::new(0)),
            stream_options: AtomicBool::new(true),
            no_prefill: AtomicBool::new(false),
            bound_per_input_token: Mutex::new(rust_decimal::Decimal::ZERO),
            bound_refusal: Mutex::new(None),
            answers: Mutex::new(VecDeque::new()),
        }
    }
}

impl StubChat {
    /// A stub registered under the provider id `id`.
    fn named(id: &'static str) -> StubChat {
        StubChat {
            id,
            ..StubChat::default()
        }
    }
}

impl StubChat {
    fn ports(self: &Arc<StubChat>) -> litellm_ports::provider::ProviderPorts {
        litellm_ports::provider::ProviderPorts {
            chat: Some(Arc::clone(self) as Arc<dyn litellm_ports::provider::ChatProvider>),
            messages: None,
            responses: None,
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: litellm_ports::provider::FamilyPorts::default(),
            bound: Arc::clone(self) as Arc<dyn litellm_ports::provider::CostBoundProvider>,
        }
    }
}

impl litellm_ports::provider::Provider for StubChat {
    fn id(&self) -> litellm_ports::provider::ProviderId {
        litellm_ports::provider::ProviderId(self.id.to_owned())
    }

    /// The stub declares 422 as a status it does not bill.
    fn proven_zero_statuses(
        &self,
        _: &litellm_ports::provider::DeploymentView<'_>,
    ) -> std::collections::BTreeSet<u16> {
        [422].into_iter().collect()
    }

    /// Like a compat chat spec (user ruling 122): its matrix, and the client's `cache_control`
    /// markers on messages and their parts.
    fn accepted_extra(
        &self,
        protocol: litellm_ports::provider::Protocol,
        d: &litellm_ports::provider::DeploymentView<'_>,
    ) -> std::collections::BTreeSet<String> {
        let mut accepted = self.capabilities(d).params.supported;
        if protocol == litellm_ports::provider::Protocol::Chat {
            accepted.extend(
                ["messages.cache_control", "messages.content.cache_control"]
                    .map(str::to_owned),
            );
        }
        accepted
    }

    fn capabilities(
        &self,
        _: &litellm_ports::provider::DeploymentView<'_>,
    ) -> litellm_ports::provider::Capabilities {
        litellm_ports::provider::Capabilities {
            native: [litellm_ports::provider::Protocol::Chat]
                .into_iter()
                .collect(),
            params: litellm_ports::provider::ParamMatrix {
                supported: self
                    .stream_options
                    .load(Ordering::SeqCst)
                    .then(|| "stream_options".to_owned())
                    .into_iter()
                    .collect(),
            },
            usage_source: BTreeMap::new(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: !self.no_prefill.load(Ordering::SeqCst),
        }
    }
}

impl litellm_ports::provider::CostBoundProvider for StubChat {
    fn bound(
        &self,
        _: &litellm_ports::provider::DeploymentView<'_>,
        frozen: &litellm_ports::provider::FrozenRequest,
        price: &litellm_domain::cost::version::PriceVersion,
    ) -> Result<litellm_domain::cost::bound::UpperBound, litellm_domain::cost::bound::Unboundable>
    {
        self.raws
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(frozen.raw.clone());
        if let Some(refusal) = *self
            .bound_refusal
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
        {
            return Err(refusal);
        }
        let per_token = *self
            .bound_per_input_token
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let tokens = rust_decimal::Decimal::from(frozen.input_tokens.unwrap_or(0));
        Ok(litellm_domain::cost::bound::UpperBound {
            amount: litellm_domain::money::Money::new(
                rust_decimal::Decimal::new(1, 2) + per_token * tokens,
            ),
            units: BTreeMap::new(),
            price_version: *price,
        })
    }
}

impl StubChat {
    /// The next scripted stream.
    fn stream(
        &self,
    ) -> litellm_ports::provider::Outcome<
        litellm_protocol::chat::Response,
        litellm_protocol::chat::Chunk,
    > {
        use futures_util::StreamExt;
        let script = self
            .scripts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front()
            .unwrap_or_else(|| default_script(&self.usage));
        let stalls = script.iter().any(|step| matches!(step, Scripted::Stall));
        let items = timed(
            script
                .into_iter()
                .take_while(|step| !matches!(step, Scripted::Stall)),
        );
        let guard = DropCount(Arc::clone(&self.dropped));
        let tail = if stalls {
            futures_util::stream::pending().boxed()
        } else {
            futures_util::stream::empty().boxed()
        };
        let stream = futures_util::stream::iter(items)
            .then(|(wait, hook, item)| async move {
                if !wait.is_zero() {
                    tokio::time::sleep(wait).await;
                }
                if let Some(hook) = hook {
                    hook();
                }
                item
            })
            .chain(tail)
            .map(move |item| {
                let _alive = &guard;
                item
            });
        litellm_ports::provider::Outcome::Stream(stream.boxed())
    }
}

type Hook = Box<dyn FnOnce() + Send>;

type Timed<C> = (
    std::time::Duration,
    Option<Hook>,
    Result<litellm_ports::provider::StreamItem<C>, litellm_ports::provider::UpstreamError>,
);

/// The steps of a script as stream items, each with the wait a `Pause` put before it.
fn timed<C: serde::de::DeserializeOwned>(
    script: impl IntoIterator<Item = Scripted>,
) -> Vec<Timed<C>> {
    let mut wait = std::time::Duration::ZERO;
    let mut hook: Option<Hook> = None;
    let mut items = Vec::new();
    for step in script {
        let item = match step {
            Scripted::Pause(pause) => {
                wait = pause;
                continue;
            }
            Scripted::Hook(run) => {
                hook = Some(run);
                continue;
            }
            Scripted::Chunk(value) => serde_json::from_value(value)
                .map(litellm_ports::provider::StreamItem::Event)
                .map_err(|_| stub_failure()),
            Scripted::Usage(usage) => Ok(litellm_ports::provider::StreamItem::Usage(usage)),
            Scripted::Fail(error) => Err(error),
            Scripted::Stall => Err(stub_failure()),
        };
        items.push((std::mem::take(&mut wait), hook.take(), item));
    }
    items
}

fn stub_failure() -> litellm_ports::provider::UpstreamError {
    litellm_ports::provider::UpstreamError {
        class: litellm_domain::router::UpstreamErrorClass::Server,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

impl litellm_ports::provider::ChatProvider for StubChat {
    fn chat<'a>(
        &'a self,
        call: litellm_ports::provider::Call<'a, litellm_protocol::chat::Request>,
    ) -> litellm_ports::provider::CallResult<
        'a,
        litellm_protocol::chat::Response,
        litellm_protocol::chat::Chunk,
    > {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(call.request.clone());
        self.client_headers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(call.client_headers.clone());
        let failure = self
            .fail
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        if let Some(failure) = failure {
            return Box::pin(std::future::ready(Err(failure)));
        }
        if call.request.stream == Some(true) {
            return Box::pin(std::future::ready(Ok(self.stream())));
        }
        let message = self
            .answers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front()
            .unwrap_or_else(|| json!({"role": "assistant", "content": "original"}));
        let finish_reason = if message.get("tool_calls").is_some() {
            "tool_calls"
        } else {
            "stop"
        };
        let mut usage = self
            .reported
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
            .unwrap_or_else(|| self.usage.clone());
        let prompt = usage.input_uncached.saturating_add(usage.cache_read);
        let response = serde_json::from_value(json!({
            "id": "stub-1", "object": "chat.completion", "created": 1, "model": call.request.model,
            "choices": [{"index": 0, "message": message,
                         "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": usage.output_text,
                      "total_tokens": prompt.saturating_add(usage.output_text)},
        }));
        if self.overflow.load(Ordering::SeqCst) {
            usage.input_uncached = u64::MAX;
            usage.cache_read = 1;
        }
        let paused = self.pause.swap(false, Ordering::SeqCst);
        Box::pin(async move {
            if paused {
                self.entered.notify_one();
                self.release.notified().await;
            }
            match response {
                Ok(response) => Ok(litellm_ports::provider::Outcome::Complete(response, usage)),
                Err(_) => Err(litellm_ports::provider::UpstreamError {
                    class: litellm_domain::router::UpstreamErrorClass::Server,
                    status: None,
                    provider_code: None,
                    retry_after: None,
                    sent: false,
                }),
            }
        })
    }
}

/// One usage event's recorded columns.
#[derive(Debug)]
pub(in crate::app) struct EventRow {
    pub(in crate::app) mock: bool,
    pub(in crate::app) controls_used: Value,
    pub(in crate::app) credential_source: Option<String>,
    pub(in crate::app) routing_decision: Option<Value>,
}

impl Rig {
    /// The mock, controls, credential source and routing decision of every usage event.
    pub(in crate::app) async fn events(&self) -> Vec<EventRow> {
        sqlx::query!(
            r#"SELECT mock AS "mock!", controls_used AS "controls_used!", credential_source,
                      routing_decision
                 FROM spend_events ORDER BY event_at"#
        )
        .fetch_all(&self.stack.fx.h.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|row| EventRow {
            mock: row.mock,
            controls_used: row.controls_used,
            credential_source: row.credential_source,
            routing_decision: row.routing_decision,
        })
        .collect()
    }
}

impl Rig {
    /// Adds the price-override revision `revision` and publishes it.
    pub(in crate::app) async fn add_overrides_revision(&mut self, revision: i64) {
        sqlx::query!(
            "INSERT INTO price_override_versions (revision, content) VALUES ($1, '{}'::jsonb)",
            revision
        )
        .execute(&self.stack.fx.h.pool)
        .await
        .unwrap();
        let mut tx = self.stack.fx.h.pool.begin().await.unwrap();
        bump(&mut tx, &ConfigScope::Global).await.unwrap();
        tx.commit().await.unwrap();
        self.stack.running.caught_up(&self.stack.fx).await;
    }
}

impl Rig {
    /// Activates the embedded price catalog minus `model` and reloads the snapshot, the way a
    /// catalog refresh does while calls are in flight.
    pub(in crate::app) async fn swap_catalog_without(&self, model: &str) {
        let bytes = crate::support::catalog_without(model);
        let doc = litellm_domain::cost::catalog::parse_document(&bytes).unwrap();
        let outcome = litellm_infra_postgres::catalog::PgCatalogStore::new(
            &self.stack.fx.h.pools,
            Arc::new(UlidGen),
        )
        .upsert_embedded(
            litellm_ports::catalog::DocKind::PriceCatalog,
            &bytes,
            &doc,
            &[],
        )
        .await
        .unwrap();
        let mut tx = self.stack.fx.h.pool.begin().await.unwrap();
        sqlx::query!("UPDATE catalog_versions SET is_active = false WHERE is_active")
            .execute(&mut *tx)
            .await
            .unwrap();
        sqlx::query!(
            "UPDATE catalog_versions SET is_active = true WHERE id = $1",
            to_uuid(outcome.id.ulid())
        )
        .execute(&mut *tx)
        .await
        .unwrap();
        bump(&mut tx, &ConfigScope::Global).await.unwrap();
        tx.commit().await.unwrap();
        let handle = self.stack.running.handle.clone();
        while handle
            .load()
            .catalog
            .as_deref()
            .is_some_and(|catalog| catalog.entry(model).is_some())
        {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

impl Rig {
    /// Publishes a price-override version that sets `field` to `value` on `model` and reloads the
    /// snapshot, the way an operator's override reaches admission.
    pub(in crate::app) async fn publish_price_override(
        &self,
        model: &str,
        field: &str,
        value: serde_json::Value,
    ) {
        self.publish_price_content(
            serde_json::json!({ "model_price_overrides": { model: { field: value } } }),
        )
        .await;
    }

    /// Publishes `content` as the next price-override version (it may also hold
    /// `org_price_overrides` and `cost_adjustments`) and waits for the snapshot to carry it.
    pub(in crate::app) async fn publish_price_content(&self, content: serde_json::Value) {
        let mut tx = self.stack.fx.h.pool.begin().await.unwrap();
        let revision = sqlx::query_scalar!(
            r#"INSERT INTO price_override_versions (revision, content)
               SELECT COALESCE(max(revision), 0) + 1, $1 FROM price_override_versions
               RETURNING revision AS "revision!""#,
            content
        )
        .fetch_one(&mut *tx)
        .await
        .unwrap();
        bump(&mut tx, &ConfigScope::Global).await.unwrap();
        tx.commit().await.unwrap();
        let handle = self.stack.running.handle.clone();
        let revision = u64::try_from(revision).unwrap();
        while handle.load().global.overrides_revision != revision {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

/// `seconds` before (negative: after) now.
pub(in crate::app) fn offset_from_now(seconds: i64) -> jiff::Timestamp {
    let at = jiff::Timestamp::now()
        .checked_sub(jiff::SignedDuration::from_secs(seconds))
        .unwrap();
    // The ledger stores instants in microseconds.
    jiff::Timestamp::from_microsecond(at.as_microsecond()).unwrap()
}

/// An override version holding one margin of `provider` over `window` (start, optional end) and,
/// when given, the price fields `org_prices` of `model` for `org`.
/// A margin: the provider, its percentage and the window it holds over.
pub(in crate::app) type Margin<'a> = (&'a str, &'a str, (jiff::Timestamp, Option<jiff::Timestamp>));

pub(in crate::app) fn price_content(
    margin: Option<Margin<'_>>,
    org_prices: Option<(litellm_domain::ids::OrgId, &str, serde_json::Value)>,
) -> serde_json::Value {
    let mut content = serde_json::Map::new();
    if let Some((provider, margin, (from, to))) = margin {
        content.insert(
            "cost_adjustments".to_owned(),
            serde_json::json!([{
                "id": format!("margin-{provider}"),
                "provider": provider,
                "margin": margin,
                "discount": "0",
                "effective_from": from.to_string(),
                "effective_to": to.map(|end| end.to_string()),
            }]),
        );
    }
    if let Some((org, model, fields)) = org_prices {
        content.insert(
            "org_price_overrides".to_owned(),
            serde_json::json!({ org.to_string(): { model: fields } }),
        );
    }
    serde_json::Value::Object(content)
}

/// The provider id of [`StubMessages`].
pub(in crate::app) const STUB_MESSAGES: &str = "stubmessages";

/// A typed `MessagesProvider` injected through the port (same D2 exception as [`StubChat`]): it
/// yields the stream events a test scripts, only to drive the repository's commit point,
/// settlement and ending for the Messages protocol. It imitates no provider's bytes.
pub(in crate::app) struct StubMessages {
    /// The provider id the stub answers to (`STUB_MESSAGES` unless it stands in for a named one).
    id: &'static str,
    pub(in crate::app) calls: AtomicUsize,
    pub(in crate::app) seen: Mutex<Vec<litellm_protocol::messages::Request>>,
    /// The upstream model of the deployment each call went to, in call order.
    pub(in crate::app) served: Mutex<Vec<String>>,
    pub(in crate::app) scripts: Mutex<VecDeque<Vec<Scripted>>>,
}

impl Default for StubMessages {
    fn default() -> StubMessages {
        StubMessages::named(STUB_MESSAGES)
    }
}

impl StubMessages {
    fn named(id: &'static str) -> StubMessages {
        StubMessages {
            id,
            calls: AtomicUsize::new(0),
            seen: Mutex::default(),
            served: Mutex::default(),
            scripts: Mutex::default(),
        }
    }

    fn ports(self: &Arc<StubMessages>) -> litellm_ports::provider::ProviderPorts {
        litellm_ports::provider::ProviderPorts {
            chat: None,
            messages: Some(Arc::clone(self) as Arc<dyn litellm_ports::provider::MessagesProvider>),
            responses: None,
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: litellm_ports::provider::FamilyPorts::default(),
            bound: Arc::clone(self) as Arc<dyn litellm_ports::provider::CostBoundProvider>,
        }
    }
}

impl litellm_ports::provider::Provider for StubMessages {
    fn id(&self) -> litellm_ports::provider::ProviderId {
        litellm_ports::provider::ProviderId(self.id.to_owned())
    }

    fn capabilities(
        &self,
        _: &litellm_ports::provider::DeploymentView<'_>,
    ) -> litellm_ports::provider::Capabilities {
        litellm_ports::provider::Capabilities {
            native: [litellm_ports::provider::Protocol::Messages]
                .into_iter()
                .collect(),
            params: litellm_ports::provider::ParamMatrix::default(),
            usage_source: BTreeMap::new(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: true,
        }
    }
}

impl litellm_ports::provider::CostBoundProvider for StubMessages {
    fn bound(
        &self,
        _: &litellm_ports::provider::DeploymentView<'_>,
        _: &litellm_ports::provider::FrozenRequest,
        price: &litellm_domain::cost::version::PriceVersion,
    ) -> Result<litellm_domain::cost::bound::UpperBound, litellm_domain::cost::bound::Unboundable>
    {
        Ok(litellm_domain::cost::bound::UpperBound {
            amount: litellm_domain::money::Money::new(rust_decimal::Decimal::new(1, 2)),
            units: BTreeMap::new(),
            price_version: *price,
        })
    }
}

impl litellm_ports::provider::MessagesProvider for StubMessages {
    fn messages<'a>(
        &'a self,
        call: litellm_ports::provider::Call<'a, litellm_protocol::messages::Request>,
    ) -> litellm_ports::provider::CallResult<
        'a,
        litellm_protocol::messages::Response,
        litellm_protocol::messages::StreamEvent,
    > {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(call.request.clone());
        self.served
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(
                litellm_ports::provider::upstream_model_of(
                    call.deployment.row,
                    call.deployment.captured_model,
                )
                .into_owned(),
            );
        let script = self
            .scripts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front()
            .unwrap_or_default();
        let items = timed(script);
        let stream = futures_util::StreamExt::boxed(futures_util::StreamExt::then(
            futures_util::stream::iter(items),
            |(wait, hook, item)| async move {
                if !wait.is_zero() {
                    tokio::time::sleep(wait).await;
                }
                if let Some(hook) = hook {
                    hook();
                }
                item
            },
        ));
        Box::pin(std::future::ready(Ok(
            litellm_ports::provider::Outcome::Stream(stream),
        )))
    }
}

/// What the HTTP-edge and model-listing suites need of this test world, without widening its
/// fields.
impl Rig {
    pub(crate) fn services(&self) -> Arc<PipelineServices<Api>> {
        Arc::clone(&self.svc)
    }

    pub(crate) fn health_view(&self) -> Arc<HealthView> {
        Arc::clone(&self.health)
    }

    pub(crate) fn key_secret(&self) -> &SecretValue {
        &self.stack.key.secret
    }

    pub(crate) fn org(&self) -> litellm_domain::ids::OrgId {
        self.stack.fx.org
    }

    pub(crate) fn pools(&self) -> &litellm_infra_postgres::pools::PgPools {
        &self.stack.pools
    }

    /// A gateway-wide exact group the caller's organization is not granted.
    pub(crate) async fn ungranted_group(&self, name: &str) -> ModelGroupId {
        self.group_granted(name, ModelGroupKind::Exact, GroupPolicy::default(), false)
            .await
    }

    /// A private group of `org`; its deployments are added with [`Rig::deployment`].
    pub(crate) async fn private_group(
        &self,
        org: litellm_domain::ids::OrgId,
        name: &str,
    ) -> ModelGroupId {
        ModelFixture::group(
            &self.stack.fx.h.pool,
            Some(org),
            name,
            ModelGroupKind::Exact,
            &GroupPolicy::default(),
        )
        .await
        .unwrap()
    }

    /// A second organization, not the caller's.
    pub(crate) async fn other_org(&self) -> litellm_domain::ids::OrgId {
        let ids =
            litellm_test_suite::tenant::TenantFixture::insert_org_team_key(&self.stack.fx.h.pool)
                .await
                .unwrap();
        litellm_domain::ids::OrgId::new(ids.org)
    }

    /// Announces a change of `org`'s private configuration; [`Rig::publish`] then waits for it.
    pub(crate) async fn bump_org(&self, org: litellm_domain::ids::OrgId) {
        let mut tx = self.stack.fx.h.pool.begin().await.unwrap();
        bump(&mut tx, &ConfigScope::Org(org)).await.unwrap();
        tx.commit().await.unwrap();
    }

    /// The next streaming call answers two chunks and then goes silent with the stream open.
    pub(crate) fn stall_next_stream(&self) {
        self.stub
            .scripts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push_back(vec![
                delta(json!({"role": "assistant", "content": ""})),
                delta(json!({"content": "hello"})),
                Scripted::Stall,
            ]);
    }

    /// The next streaming call answers two chunks and then fails upstream with an overload.
    pub(crate) fn fail_next_stream_midway(&self) {
        self.stub
            .scripts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push_back(vec![
                delta(json!({"role": "assistant", "content": ""})),
                delta(json!({"content": "hello"})),
                Scripted::Fail(litellm_ports::provider::UpstreamError {
                    class: litellm_domain::router::UpstreamErrorClass::Overloaded,
                    status: Some(529),
                    provider_code: None,
                    retry_after: None,
                    sent: true,
                }),
            ]);
    }

    /// The next non-streaming call is held at the provider until [`Rig::release_call`].
    pub(crate) fn pause_next_call(&self) {
        self.stub.pause.store(true, Ordering::SeqCst);
    }

    pub(crate) async fn call_entered(&self) {
        self.stub.entered.notified().await;
    }

    pub(crate) fn release_call(&self) {
        self.stub.release.notify_one();
    }

    /// How many upstream streams were dropped, which is what cancelling the upstream amounts to.
    pub(crate) fn upstream_streams_dropped(&self) -> usize {
        self.stub.dropped.load(Ordering::SeqCst)
    }
}

/// The base URL of a deployment an organization owns: organization-owned endpoints are checked
/// at load time and may not name a loopback or private address.
pub(crate) fn public_base() -> Url {
    Url::parse("https://private-upstream.example.test/v1").unwrap()
}

impl Rig {
    /// The limiter the authenticator and admission count on.
    pub(crate) fn limiter(&self) -> Arc<RedisLimiter> {
        Arc::clone(&self.stack.limiter)
    }
}

/// A Mistral-shaped compat adapter whose input is counted with a public tokenizer, so that its
/// deployments report `Capabilities::tokenizer`.
fn tokenizing_adapter(snapshot: &SnapshotHandle) -> CompatAdapter {
    let text = litellm_infra_providers_compat::BUILTIN_SPECS
        .iter()
        .find(|(id, _)| *id == "mistral")
        .map(|(_, text)| {
            text.replace("id = \"mistral\"", "id = \"tokmistral\"")
                .replace(
                    "input = \"context_window\"",
                    "input = \"tokenizer:o200k_base\"",
                )
        })
        .unwrap();
    let spec = litellm_infra_providers_compat::validate::validate(
        litellm_infra_providers_compat::spec::ProviderSpec::from_toml(&text).unwrap(),
        &litellm_infra_providers_compat::spec::KnownIds::default(),
        &["o200k_base"],
        builtin_registry(),
    )
    .unwrap();
    CompatAdapter::new(
        CompatDeps {
            http: HttpClients::new(HttpConfig::default()).unwrap(),
            global_policy: UrlPolicy::with_allowed(vec!["127.0.0.0/8".parse().unwrap()]),
            quirks: builtin_registry(),
            prices: Arc::new(SnapshotPrices::new(snapshot.clone())),
            clock: Arc::new(SystemClock),
            estimate_margin_permille: 100,
            ids: Arc::new(litellm_app::UlidGen),
        },
        Arc::new(spec),
    )
    .unwrap()
}

/// The provider id of [`tokenizing_adapter`].
pub(crate) const TOKENIZING: &str = "tokmistral";

/// The provider id of [`StubEmbeddings`].
pub(crate) const STUB_EMBED: &str = "stubembed";

/// A typed `EmbeddingsProvider` injected through the port (same D2 exception as [`StubChat`]):
/// it answers one vector per input, `[n]` for an input that reads as the number `n`, with a
/// usage of three tokens per input, only to drive the repository's batching, settlement and
/// merge arithmetic. It imitates no provider's bytes.
#[derive(Default)]
pub(in crate::app) struct StubEmbeddings {
    pub(in crate::app) calls: AtomicUsize,
    /// What the adapter declares as `max_batch`; zero declares none.
    pub(in crate::app) max_batch: AtomicU32,
    /// The inputs of every call it received.
    pub(in crate::app) seen: Mutex<Vec<Vec<String>>>,
    /// A call that carries this input fails with the given error.
    pub(in crate::app) fail_on: Mutex<Option<(String, litellm_ports::provider::UpstreamError)>>,
    /// Answer every vector as base64 whatever the client asked for.
    pub(in crate::app) base64: AtomicBool,
    /// Answer one embedding too few.
    pub(in crate::app) short: AtomicBool,
    /// How the part numbers its embeddings: 0 in order, 1 reversed, 2 all zero, 3 one repeated.
    pub(in crate::app) index_mode: AtomicU32,
    /// The cost bound of a part cannot be computed.
    pub(in crate::app) unboundable: AtomicBool,
    /// A call carrying this input reports an estimated usage.
    pub(in crate::app) estimated_on: Mutex<Option<String>>,
    /// Report a usage whose prompt total overflows, which cannot be priced.
    pub(in crate::app) overflow: AtomicBool,
    /// How long each call takes; a call whose token is cancelled meanwhile fails.
    pub(in crate::app) delay_ms: AtomicU64,
    /// Runs when the next call arrives.
    pub(in crate::app) on_call: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl StubEmbeddings {
    fn ports(self: &Arc<StubEmbeddings>) -> litellm_ports::provider::ProviderPorts {
        litellm_ports::provider::ProviderPorts {
            chat: None,
            messages: None,
            responses: None,
            completions: None,
            embeddings: Some(
                Arc::clone(self) as Arc<dyn litellm_ports::provider::EmbeddingsProvider>
            ),
            count_tokens: None,
            models: None,
            families: litellm_ports::provider::FamilyPorts::default(),
            bound: Arc::clone(self) as Arc<dyn litellm_ports::provider::CostBoundProvider>,
        }
    }
}

impl litellm_ports::provider::Provider for StubEmbeddings {
    fn id(&self) -> litellm_ports::provider::ProviderId {
        litellm_ports::provider::ProviderId(STUB_EMBED.to_owned())
    }

    /// The stub declares 422 as a status it does not bill, which is what a call it was told to
    /// abandon answers.
    fn proven_zero_statuses(
        &self,
        _: &litellm_ports::provider::DeploymentView<'_>,
    ) -> std::collections::BTreeSet<u16> {
        [422].into_iter().collect()
    }

    fn capabilities(
        &self,
        _: &litellm_ports::provider::DeploymentView<'_>,
    ) -> litellm_ports::provider::Capabilities {
        litellm_ports::provider::Capabilities {
            native: [litellm_ports::provider::Protocol::Embeddings]
                .into_iter()
                .collect(),
            params: litellm_ports::provider::ParamMatrix::default(),
            usage_source: BTreeMap::new(),
            max_batch: Some(self.max_batch.load(Ordering::SeqCst)).filter(|batch| *batch > 0),
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }
}

impl litellm_ports::provider::CostBoundProvider for StubEmbeddings {
    fn bound(
        &self,
        _: &litellm_ports::provider::DeploymentView<'_>,
        _: &litellm_ports::provider::FrozenRequest,
        price: &litellm_domain::cost::version::PriceVersion,
    ) -> Result<litellm_domain::cost::bound::UpperBound, litellm_domain::cost::bound::Unboundable>
    {
        if self.unboundable.load(Ordering::SeqCst) {
            return Err(litellm_domain::cost::bound::Unboundable {
                unit: "tokens",
                reason: "stub",
            });
        }
        Ok(litellm_domain::cost::bound::UpperBound {
            amount: litellm_domain::money::Money::new(rust_decimal::Decimal::new(1, 4)),
            units: BTreeMap::new(),
            price_version: *price,
        })
    }
}

/// The tokens the stub reports for each input.
pub(in crate::app) const TOKENS_PER_INPUT: u64 = 3;

impl litellm_ports::provider::EmbeddingsProvider for StubEmbeddings {
    fn embed<'a>(
        &'a self,
        call: litellm_ports::provider::Call<'a, litellm_protocol::embeddings::Request>,
    ) -> BoxFuture<
        'a,
        Result<
            (
                litellm_protocol::embeddings::Response,
                litellm_domain::usage::Usage,
            ),
            litellm_ports::provider::UpstreamError,
        >,
    > {
        use litellm_protocol::embeddings::{Input, Vector};
        self.calls.fetch_add(1, Ordering::SeqCst);
        let inputs: Vec<String> = match &call.request.input {
            Input::Text(text) => vec![text.clone()],
            Input::Texts(texts) => texts.clone(),
            Input::Tokens(tokens) => vec![format!("{tokens:?}")],
            Input::TokenArrays(arrays) => {
                arrays.iter().map(|tokens| format!("{tokens:?}")).collect()
            }
        };
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(inputs.clone());
        let failure = self
            .fail_on
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
            .filter(|(marker, _)| inputs.contains(marker))
            .map(|(_, error)| error);
        let base64 = self.base64.load(Ordering::SeqCst);
        let short = self.short.load(Ordering::SeqCst);
        let overflow = self.overflow.load(Ordering::SeqCst);
        let index_mode = self.index_mode.load(Ordering::SeqCst);
        let estimated = self
            .estimated_on
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .is_some_and(|marker| inputs.contains(marker));
        let delay = Duration::from_millis(self.delay_ms.load(Ordering::SeqCst));
        let cancel = call.cancel.clone();
        let hook = self
            .on_call
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(hook) = hook {
            hook();
        }
        let model = call.request.model.clone();
        Box::pin(async move {
            if let Some(error) = failure {
                return Err(error);
            }
            if !delay.is_zero() {
                tokio::select! {
                    biased;
                    () = cancel.cancelled() => {
                        return Err(litellm_ports::provider::UpstreamError {
                            class: litellm_domain::router::UpstreamErrorClass::BadRequest,
                            status: Some(422),
                            provider_code: None,
                            retry_after: None,
                            sent: true,
                        });
                    }
                    () = tokio::time::sleep(delay) => {}
                }
            }
            let answered = inputs.len().saturating_sub(usize::from(short));
            let data = inputs
                .iter()
                .take(answered)
                .zip(0u32..)
                .map(|(text, index)| {
                    let floats = vec![text.parse::<f64>().unwrap_or(-1.0)];
                    let vector = if base64 {
                        Vector::Base64(base64::Engine::encode(
                            &base64::engine::general_purpose::STANDARD,
                            floats
                                .iter()
                                .flat_map(|f| (*f as f32).to_le_bytes())
                                .collect::<Vec<u8>>(),
                        ))
                    } else {
                        Vector::Floats(floats)
                    };
                    let last = u32::try_from(answered).unwrap_or(0).saturating_sub(1);
                    let index = match index_mode {
                        1 => last - index,
                        2 => 0,
                        3 if index == 1 => 0,
                        _ => index,
                    };
                    litellm_protocol::embeddings::Embedding {
                        object: "embedding".to_owned(),
                        index,
                        embedding: vector,
                        extra: Default::default(),
                    }
                })
                .collect();
            let tokens = TOKENS_PER_INPUT * u64::try_from(inputs.len()).unwrap_or(0);
            Ok((
                litellm_protocol::embeddings::Response {
                    object: "list".to_owned(),
                    data,
                    model,
                    usage: litellm_protocol::embeddings::Usage {
                        prompt_tokens: Some(tokens),
                        total_tokens: Some(tokens),
                        extra: Default::default(),
                    },
                    extra: Default::default(),
                },
                litellm_domain::usage::Usage {
                    input_uncached: if overflow { u64::MAX } else { tokens },
                    cache_read: u64::from(overflow),
                    requests: 1,
                    usage_source: if estimated {
                        litellm_domain::usage::UsageSource::Estimated
                    } else {
                        litellm_domain::usage::UsageSource::Upstream
                    },
                    ..litellm_domain::usage::Usage::default()
                },
            ))
        })
    }
}

/// The provider id of [`StubCount`].
pub(crate) const STUB_COUNT: &str = "stubcount";

/// A typed `CountTokensProvider` injected through the port (same D2 exception as [`StubChat`]):
/// it answers a count the test chooses, only to check that the pipeline asks it once, without
/// retry or fallback, and returns its answer unmarked. It imitates no provider's bytes.
#[derive(Default)]
pub(in crate::app) struct StubCount {
    /// What the adapter declares as `max_batch` (it does not serve embeddings); zero declares none.
    pub(in crate::app) max_batch: AtomicU32,
    pub(in crate::app) calls: AtomicUsize,
    pub(in crate::app) seen: Mutex<Vec<litellm_protocol::messages::CountTokensRequest>>,
    pub(in crate::app) fail: Mutex<Option<litellm_ports::provider::UpstreamError>>,
}

/// The input tokens [`StubCount`] answers.
pub(in crate::app) const COUNTED: u64 = 42;

impl StubCount {
    fn ports(self: &Arc<StubCount>) -> litellm_ports::provider::ProviderPorts {
        litellm_ports::provider::ProviderPorts {
            chat: None,
            messages: None,
            responses: None,
            completions: None,
            embeddings: None,
            count_tokens: Some(
                Arc::clone(self) as Arc<dyn litellm_ports::provider::CountTokensProvider>
            ),
            models: None,
            families: litellm_ports::provider::FamilyPorts::default(),
            bound: Arc::clone(self) as Arc<dyn litellm_ports::provider::CostBoundProvider>,
        }
    }
}

impl litellm_ports::provider::Provider for StubCount {
    fn id(&self) -> litellm_ports::provider::ProviderId {
        litellm_ports::provider::ProviderId(STUB_COUNT.to_owned())
    }

    fn capabilities(
        &self,
        _: &litellm_ports::provider::DeploymentView<'_>,
    ) -> litellm_ports::provider::Capabilities {
        litellm_ports::provider::Capabilities {
            native: [litellm_ports::provider::Protocol::Messages]
                .into_iter()
                .collect(),
            params: litellm_ports::provider::ParamMatrix::default(),
            usage_source: BTreeMap::new(),
            max_batch: Some(self.max_batch.load(Ordering::SeqCst)).filter(|batch| *batch > 0),
            tokenizer: None,
            count_tokens_native: true,
            assistant_prefill: true,
        }
    }
}

impl litellm_ports::provider::CostBoundProvider for StubCount {
    fn bound(
        &self,
        _: &litellm_ports::provider::DeploymentView<'_>,
        _: &litellm_ports::provider::FrozenRequest,
        price: &litellm_domain::cost::version::PriceVersion,
    ) -> Result<litellm_domain::cost::bound::UpperBound, litellm_domain::cost::bound::Unboundable>
    {
        Ok(litellm_domain::cost::bound::UpperBound {
            amount: litellm_domain::money::Money::ZERO,
            units: BTreeMap::new(),
            price_version: *price,
        })
    }
}

impl litellm_ports::provider::CountTokensProvider for StubCount {
    fn count_tokens<'a>(
        &'a self,
        call: litellm_ports::provider::Call<'a, litellm_protocol::messages::CountTokensRequest>,
    ) -> BoxFuture<
        'a,
        Result<
            litellm_protocol::messages::CountTokensResponse,
            litellm_ports::provider::UpstreamError,
        >,
    > {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(call.request);
        let failure = self
            .fail
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        Box::pin(std::future::ready(match failure {
            Some(error) => Err(error),
            None => Ok(litellm_protocol::messages::CountTokensResponse {
                input_tokens: COUNTED,
                extra: Default::default(),
            }),
        }))
    }
}

/// Who holds a key issued next to the rig's own, relative to the rig's key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Holder {
    SameOwnerSecondKey,
    TeamMate,
    ServiceAccount,
    OtherOrg,
}

impl Rig {
    /// The secret of a new active key held by `holder`; the snapshot has caught up with it.
    pub(crate) async fn key_of(&mut self, holder: Holder, idem: &str) -> SecretValue {
        use litellm_app::admin::keys::OwnerRef;
        use litellm_domain::authz::Role;
        use litellm_ports::tenancy::NewServiceAccount;

        use crate::app::keys::{body, request};

        let fx = &self.stack.fx;
        let issued = match holder {
            Holder::SameOwnerSecondKey => {
                let owner = request(fx.team, OwnerRef::User(fx.owner));
                fx.keys.create(&fx.member, owner, idem, &body(idem)).await
            }
            Holder::TeamMate => {
                let user = fx.h.user(&format!("{idem}@example.test"), None).await;
                let actor = fx.h.member(user, fx.org, Some(fx.team), Role::Member).await;
                let owner = request(fx.team, OwnerRef::User(user));
                fx.keys.create(&actor, owner, idem, &body(idem)).await
            }
            Holder::ServiceAccount => {
                let account =
                    fx.h.tenancy
                        .create_service_account(
                            &fx.admin,
                            NewServiceAccount {
                                team: fx.team,
                                name: idem.to_owned(),
                                role: Role::Member,
                            },
                        )
                        .await
                        .unwrap();
                let owner = request(fx.team, OwnerRef::ServiceAccount(account));
                fx.keys.create(&fx.admin, owner, idem, &body(idem)).await
            }
            Holder::OtherOrg => {
                let org = fx.h.org(&format!("org-{idem}")).await;
                let team = fx.h.team(org, "core").await;
                let user = fx.h.user(&format!("{idem}@example.test"), None).await;
                let actor = fx.h.member(user, org, Some(team), Role::Member).await;
                let owner = request(team, OwnerRef::User(user));
                fx.keys.create(&actor, owner, idem, &body(idem)).await
            }
        }
        .unwrap();
        self.publish().await;
        issued.secret
    }
}

impl Rig {
    /// The secret of a new inference key whose route ACL is exactly `routes`, created through the
    /// key service of a licence that grants `key_route_acl` (the rig's own key service has no
    /// licence, so it refuses a route ACL).
    pub(crate) async fn routed_key(&mut self, idem: &str, routes: &[&str]) -> SecretValue {
        use jiff::{SignedDuration, Timestamp};
        use litellm_app::admin::keys::{KeyRequest, KeyStores, Keys, OwnerRef};
        use litellm_app::license::{
            Gate, GateCounters, LicenseEvaluator, LicenseHandle, LicenseService,
        };
        use litellm_app::{OsSecretRng, UlidGen};
        use litellm_domain::keys::RotationPolicy;
        use litellm_infra_license::Ed25519Verifier;
        use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
        use litellm_infra_postgres::keys::PgKeyRepo;
        use litellm_infra_postgres::license::PgLicenseRepo;
        use litellm_infra_postgres::tenancy::PgTenancyRepo;
        use litellm_license_signer::sign_license;
        use litellm_test_suite::license_keys::TestKeys as LicenseKeys;

        use crate::app::keys::{body, request};

        const DAY: SignedDuration = SignedDuration::from_hours(24);
        let fx = &self.stack.fx;
        let repo = PgLicenseRepo::new(&fx.h.pools, Arc::new(UlidGen));
        let lic_keys = LicenseKeys::load().unwrap();
        let (handle, writer) = LicenseHandle::new();
        let verifier = || Ed25519Verifier::new(lic_keys.trusted().unwrap());
        let counters = Arc::new(GateCounters::default());
        let evaluator = LicenseEvaluator::new(repo.clone(), verifier(), writer);
        let service = LicenseService::new(
            repo.clone(),
            verifier(),
            handle.clone(),
            Arc::clone(&counters),
            UlidGen,
        );
        let now = Timestamp::now();
        let key = lic_keys.key("lic-test-a").unwrap();
        let payload = serde_json::to_vec(&json!({
            "license_id": Ulid::new().to_string(),
            "licensee": {"name": "Example Licensee", "contact": "ops@example.invalid"},
            "issued_at": (now - DAY).to_string(),
            "not_before": (now - DAY * 200).to_string(),
            "expires_at": (now + DAY * 100).to_string(),
            "grace_days": 14,
            "features": ["key_route_acl"],
            "limits": {},
        }))
        .unwrap();
        let envelope = sign_license(&payload, &key.signer(), &key.trusted_key()).unwrap();
        service
            .import(&fx.h.root, &[envelope], &Ulid::new().to_string())
            .await
            .unwrap();
        evaluator.evaluate_once().await.unwrap();
        let keys = Keys::new(
            KeyStores {
                repo: PgKeyRepo::new(&fx.h.pools),
                idempotency: PgIdempotencyRepo::new(&fx.h.pools),
                tenancy: PgTenancyRepo::new(&fx.h.pools),
            },
            OsSecretRng,
            fx.clock.clone(),
            UlidGen,
            RotationPolicy::default(),
            Gate::new(handle, repo, UlidGen, counters),
        );
        let owner = KeyRequest {
            allowed_routes: Some(routes.iter().map(|route| (*route).to_owned()).collect()),
            ..request(fx.team, OwnerRef::User(fx.owner))
        };
        let issued = keys
            .create(&fx.admin, owner, idem, &body(idem))
            .await
            .unwrap();
        self.publish().await;
        issued.secret
    }
}

impl Rig {
    /// The secret of a new key issued with a harness session. With `confined` it carries the route
    /// ACL the session service gives it; without, only its kind says what it may call.
    pub(crate) async fn session_key(&mut self, idem: &str, confined: bool) -> SecretValue {
        use litellm_app::admin::keys::OwnerRef;

        use crate::app::keys::{body, request};

        let fx = &self.stack.fx;
        let owner = request(fx.team, OwnerRef::User(fx.owner));
        let issued = fx
            .keys
            .create(&fx.member, owner, idem, &body(idem))
            .await
            .unwrap();
        let routes: Option<Vec<String>> = confined.then(|| vec!["/harness/v1/*".to_owned()]);
        sqlx::query!(
            "UPDATE api_keys SET kind = 'sandbox_session', allowed_routes = $2 WHERE id = $1",
            to_uuid(issued.key.ulid()),
            routes.as_deref()
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        self.publish().await;
        issued.secret
    }
}

/// The provider id of [`StubResp`].
pub(crate) const STUB_RESPONSES: &str = "stubresponses";

/// A typed `ResponsesProvider` injected through the port (same D2 exception as [`StubChat`]): it
/// answers with the responses and stream events a test scripts, only to drive the repository's
/// stored-Response state, settlement and ending. It imitates no provider's bytes; real-byte
/// replays are the live case `e2e::p4_responses_live`.
pub(in crate::app) struct StubResp {
    pub(in crate::app) calls: AtomicUsize,
    pub(in crate::app) seen: Mutex<Vec<litellm_protocol::responses::Request>>,
    pub(in crate::app) usage: litellm_domain::usage::Usage,
    /// The responses the next non-streaming calls return; a call with none left gets
    /// [`StubResp::answer`].
    pub(in crate::app) replies: Mutex<VecDeque<Value>>,
    /// The streams the next streaming calls return, one script per call.
    pub(in crate::app) scripts: Mutex<VecDeque<Vec<Scripted>>>,
    /// Hold the next non-streaming call until `release` (after announcing itself on `entered`).
    pub(in crate::app) pause: AtomicBool,
    pub(in crate::app) entered: tokio::sync::Notify,
    pub(in crate::app) release: tokio::sync::Notify,
    /// Report an estimated usage instead of the upstream's own figures.
    pub(in crate::app) estimated: AtomicBool,
    /// The compaction requests the stub served.
    pub(in crate::app) compacted: Mutex<Vec<litellm_protocol::responses::CompactRequest>>,
}

impl Default for StubResp {
    fn default() -> StubResp {
        StubResp {
            pause: AtomicBool::new(false),
            entered: tokio::sync::Notify::new(),
            release: tokio::sync::Notify::new(),
            estimated: AtomicBool::new(false),
            compacted: Mutex::new(Vec::new()),
            calls: AtomicUsize::new(0),
            seen: Mutex::new(Vec::new()),
            usage: litellm_domain::usage::Usage {
                input_uncached: 10,
                output_text: 20,
                ..litellm_domain::usage::Usage::default()
            },
            replies: Mutex::new(VecDeque::new()),
            scripts: Mutex::new(VecDeque::new()),
        }
    }
}

impl StubResp {
    /// A completed response whose single message says `text`.
    pub(in crate::app) fn answer(text: &str) -> Value {
        json!({
            "id": "resp_upstream", "object": "response", "created_at": 1, "model": "stub",
            "status": "completed",
            "output": [{
                "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }],
            "usage": {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30},
        })
    }

    pub(in crate::app) fn reply(&self, body: Value) {
        self.replies
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push_back(body);
    }

    pub(in crate::app) fn script(&self, steps: Vec<Scripted>) {
        self.scripts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push_back(steps);
    }

    pub(in crate::app) fn requests(&self) -> Vec<litellm_protocol::responses::Request> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn ports(self: &Arc<StubResp>) -> litellm_ports::provider::ProviderPorts {
        litellm_ports::provider::ProviderPorts {
            chat: None,
            messages: None,
            responses: Some(Arc::clone(self) as Arc<dyn litellm_ports::provider::ResponsesProvider>),
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: litellm_ports::provider::FamilyPorts {
                compact: Some(Arc::clone(self) as Arc<dyn litellm_ports::provider::CompactProvider>),
                ..litellm_ports::provider::FamilyPorts::default()
            },
            bound: Arc::clone(self) as Arc<dyn litellm_ports::provider::CostBoundProvider>,
        }
    }
}

impl litellm_ports::provider::Provider for StubResp {
    fn id(&self) -> litellm_ports::provider::ProviderId {
        litellm_ports::provider::ProviderId(STUB_RESPONSES.to_owned())
    }

    fn capabilities(
        &self,
        _: &litellm_ports::provider::DeploymentView<'_>,
    ) -> litellm_ports::provider::Capabilities {
        litellm_ports::provider::Capabilities {
            native: [litellm_ports::provider::Protocol::Responses]
                .into_iter()
                .collect(),
            params: litellm_ports::provider::ParamMatrix::default(),
            usage_source: BTreeMap::new(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }
}

impl litellm_ports::provider::CostBoundProvider for StubResp {
    fn bound(
        &self,
        _: &litellm_ports::provider::DeploymentView<'_>,
        _: &litellm_ports::provider::FrozenRequest,
        price: &litellm_domain::cost::version::PriceVersion,
    ) -> Result<litellm_domain::cost::bound::UpperBound, litellm_domain::cost::bound::Unboundable>
    {
        Ok(litellm_domain::cost::bound::UpperBound {
            amount: litellm_domain::money::Money::new(rust_decimal::Decimal::new(1, 2)),
            units: BTreeMap::new(),
            price_version: *price,
        })
    }
}

impl litellm_ports::provider::ResponsesProvider for StubResp {
    fn responses<'a>(
        &'a self,
        call: litellm_ports::provider::Call<'a, litellm_protocol::responses::Request>,
    ) -> litellm_ports::provider::CallResult<
        'a,
        litellm_protocol::responses::Response,
        litellm_protocol::responses::StreamEvent,
    > {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(call.request.clone());
        if call.request.stream == Some(true) {
            let script = self
                .scripts
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .pop_front()
                .unwrap_or_default();
            let stalls = script.iter().any(|step| matches!(step, Scripted::Stall));
            let steps = futures_util::StreamExt::then(
                futures_util::stream::iter(timed(
                    script
                        .into_iter()
                        .take_while(|step| !matches!(step, Scripted::Stall)),
                )),
                |(wait, hook, item)| async move {
                    if !wait.is_zero() {
                        tokio::time::sleep(wait).await;
                    }
                    if let Some(hook) = hook {
                        hook();
                    }
                    item
                },
            );
            let tail = if stalls {
                futures_util::StreamExt::boxed(futures_util::stream::pending())
            } else {
                futures_util::StreamExt::boxed(futures_util::stream::empty())
            };
            let stream =
                futures_util::StreamExt::boxed(futures_util::StreamExt::chain(steps, tail));
            return Box::pin(std::future::ready(Ok(
                litellm_ports::provider::Outcome::Stream(stream),
            )));
        }
        let body = self
            .replies
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front()
            .unwrap_or_else(|| StubResp::answer("hello"));
        let usage = if self.estimated.load(Ordering::SeqCst) {
            litellm_domain::usage::Usage::estimated()
        } else {
            self.usage.clone()
        };
        let paused = self.pause.swap(false, Ordering::SeqCst);
        Box::pin(async move {
            if paused {
                self.entered.notify_one();
                self.release.notified().await;
            }
            serde_json::from_value(body)
                .map(|response| litellm_ports::provider::Outcome::Complete(response, usage))
                .map_err(|_| stub_failure())
        })
    }
}

impl litellm_ports::provider::CompactProvider for StubResp {
    fn compact<'a>(
        &'a self,
        call: litellm_ports::provider::Call<'a, litellm_protocol::responses::CompactRequest>,
    ) -> litellm_ports::provider::UnaryResult<'a, litellm_protocol::responses::CompactResponse>
    {
        self.compacted
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(call.request.clone());
        let usage = self.usage.clone();
        Box::pin(async move {
            let response = serde_json::from_value(json!({
                "id": "resp_compact_upstream", "object": "response.compaction",
                "created_at": 1,
                "output": [{
                    "type": "message", "id": "msg_c", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": "compacted", "annotations": []}],
                }],
                "usage": {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30},
            }))
            .map_err(|_| stub_failure())?;
            Ok((response, usage))
        })
    }
}

/// How often the pipeline used the Responses store, and a one-shot step to run right after the
/// next parent read (a delete landing between the read and the admission).
#[derive(Default)]
pub(in crate::app) struct StoreCounts {
    pub(in crate::app) gets: AtomicUsize,
    pub(in crate::app) loads: AtomicUsize,
    /// The sizes of the event batches appended, in order.
    pub(in crate::app) appended: Mutex<Vec<usize>>,
    pub(in crate::app) after_get: Mutex<Option<BoxFuture<'static, ()>>>,
}

/// The real store, counting its calls.
struct CountingStore {
    inner: Arc<dyn litellm_app::responses::ResponseStore>,
    counts: Arc<StoreCounts>,
}

impl litellm_app::responses::ResponseStore for CountingStore {
    fn get<'a>(
        &'a self,
        id: &'a litellm_domain::ids::ResponseId,
    ) -> BoxFuture<
        'a,
        Result<
            Option<litellm_ports::responses::ResponseRow>,
            litellm_ports::responses::ResponseStoreError,
        >,
    > {
        self.counts.gets.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            let found = self.inner.get(id).await;
            let step = self
                .counts
                .after_get
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            if let Some(step) = step {
                step.await;
            }
            found
        })
    }

    fn delete<'a>(
        &'a self,
        id: &'a litellm_domain::ids::ResponseId,
        viewer: &'a litellm_domain::responses::Viewer,
        now: jiff::Timestamp,
    ) -> BoxFuture<
        'a,
        Result<
            litellm_ports::responses::DeleteOutcome,
            litellm_ports::responses::ResponseStoreError,
        >,
    > {
        self.inner.delete(id, viewer, now)
    }

    fn conversation<'a>(
        &'a self,
        id: &'a str,
    ) -> BoxFuture<
        'a,
        Result<
            Option<litellm_ports::responses::ConversationRow>,
            litellm_ports::responses::ResponseStoreError,
        >,
    > {
        self.inner.conversation(id)
    }

    fn load_items<'a>(
        &'a self,
        team: litellm_domain::ids::TeamId,
        hashes: &'a [litellm_domain::responses::ItemHash],
    ) -> BoxFuture<
        'a,
        Result<
            Vec<litellm_protocol::responses::Item>,
            litellm_ports::responses::ResponseStoreError,
        >,
    > {
        self.counts.loads.fetch_add(1, Ordering::SeqCst);
        self.inner.load_items(team, hashes)
    }

    fn put_items<'a>(
        &'a self,
        team: litellm_domain::ids::TeamId,
        items: &'a [litellm_protocol::responses::Item],
    ) -> BoxFuture<
        'a,
        Result<
            Vec<litellm_domain::responses::ItemHash>,
            litellm_ports::responses::ResponseStoreError,
        >,
    > {
        self.inner.put_items(team, items)
    }

    fn seal_envelope<'a>(
        &'a self,
        team: litellm_domain::ids::TeamId,
        id: &'a litellm_domain::ids::ResponseId,
        envelope: &'a Value,
    ) -> BoxFuture<
        'a,
        Result<litellm_ports::responses::SealedBytes, litellm_ports::responses::ResponseStoreError>,
    > {
        self.inner.seal_envelope(team, id, envelope)
    }

    fn persist_terminal<'a>(
        &'a self,
        record: &'a litellm_ports::responses::ResponseRecord,
    ) -> BoxFuture<
        'a,
        Result<
            litellm_ports::responses::PersistOutcome,
            litellm_ports::responses::ResponseStoreError,
        >,
    > {
        self.inner.persist_terminal(record)
    }

    fn open_envelope<'a>(
        &'a self,
        team: litellm_domain::ids::TeamId,
        id: &'a litellm_domain::ids::ResponseId,
        sealed: &'a litellm_ports::responses::SealedBytes,
    ) -> BoxFuture<'a, Result<Value, litellm_ports::responses::ResponseStoreError>> {
        self.inner.open_envelope(team, id, sealed)
    }

    fn in_flight_owner<'a>(
        &'a self,
        id: &'a litellm_domain::ids::ResponseId,
    ) -> BoxFuture<
        'a,
        Result<
            Option<litellm_domain::responses::Owner>,
            litellm_ports::responses::ResponseStoreError,
        >,
    > {
        self.inner.in_flight_owner(id)
    }

    fn append_events<'a>(
        &'a self,
        team: litellm_domain::ids::TeamId,
        id: &'a litellm_domain::ids::ResponseId,
        events: &'a [litellm_app::responses::Event],
        first_content: bool,
    ) -> BoxFuture<'a, Result<u64, litellm_ports::responses::ResponseStoreError>> {
        self.counts
            .appended
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(events.len());
        self.inner.append_events(team, id, events, first_content)
    }

    fn events_after<'a>(
        &'a self,
        team: litellm_domain::ids::TeamId,
        id: &'a litellm_domain::ids::ResponseId,
        after: Option<u64>,
        limit: u32,
    ) -> BoxFuture<
        'a,
        Result<Vec<litellm_app::responses::Event>, litellm_ports::responses::ResponseStoreError>,
    > {
        self.inner.events_after(team, id, after, limit)
    }

    fn request_cancel<'a>(
        &'a self,
        id: &'a litellm_domain::ids::ResponseId,
    ) -> BoxFuture<'a, Result<bool, litellm_ports::responses::ResponseStoreError>> {
        self.inner.request_cancel(id)
    }

    fn end_generation<'a>(
        &'a self,
        team: litellm_domain::ids::TeamId,
        id: &'a litellm_domain::ids::ResponseId,
        end: litellm_app::responses::Ending,
    ) -> BoxFuture<'a, Result<bool, litellm_ports::responses::ResponseStoreError>> {
        self.inner.end_generation(team, id, end)
    }

    fn cancel_overdue(
        &self,
        older_than: std::time::Duration,
        limit: u32,
    ) -> BoxFuture<
        '_,
        Result<
            Vec<litellm_ports::responses::ResponseRow>,
            litellm_ports::responses::ResponseStoreError,
        >,
    > {
        self.inner.cancel_overdue(older_than, limit)
    }
}
