//! The router's test world: configuration rows published through the real reloader, the real
//! Redis health store (behind a wrapper that can refuse calls), adapters that only declare the
//! protocols they serve, and a fixed random sequence.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::num::{NonZeroU16, NonZeroU32};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_app::SystemClock;
use litellm_app::auth::{KeyAdmission, KeyNetwork, Principal};
use litellm_app::config::{ReloadConfig, Reloader, SnapshotHandle};
use litellm_app::router::health::HealthView;
use litellm_app::router::{AttemptOutcome, InFlight, RouteRequest, Router, RoutingControls};
use litellm_domain::admission::models::{ModelGroupKind, ResolvedModel, WildcardPolicy};
use litellm_domain::admission::priority::GroupAdmission;
use litellm_domain::admission::scopes::{AllowedModels, EntityFacts, PrincipalFacts};
use litellm_domain::authz::{AuthMethod, Caller, KeyScope, Subject};
use litellm_domain::cost::bound::Unboundable;
use litellm_domain::cost::catalog::{CatalogDocument, parse_document};
use litellm_domain::credential::CredentialKind;
use litellm_domain::ids::{
    CatalogVersionId, CredentialId, DeploymentId, GrantId, ModelGroupId, OrgId, ProjectId,
    RouterProfileId, TeamId, UserId,
};
use litellm_domain::limits::{LimitScope, ScopeKind};
use litellm_domain::platform::prompt::allowance::PromptAllowance;
use litellm_domain::platform::search::SearchToolAllowance;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::affinity::AffinityKey;
use litellm_domain::router::health::HealthState;
use litellm_domain::router::policy::{
    DeploymentParams, Endpoint, K8sEndpoint, K8sScheme, PodSelection, RoutingPolicy,
};
use litellm_domain::router::timeouts::RequestBudget;
use litellm_infra_redis::{KeySpace, RedisHealthStore};
use litellm_ports::catalog::{
    CatalogOrigin, CatalogStore, CatalogStoreError, CatalogVersionMeta, DocKind, StoredSpec,
    UpsertOutcome,
};
use litellm_ports::clock::{Clock, RandomDraw};
use litellm_ports::config::{
    ConfigScope, ConfigSnapshotData, ConfigSubscription, CredentialRow, DeploymentRow,
    GlobalConfig, GrantRow, Grantee, GroupSettings, McpConfig, ModelGroupRow, OrgConfig, OrgRow,
    PartialSnapshotData, RevisionVector, SnapshotError, SnapshotSource, SubscriptionEvent,
};
use litellm_ports::health::{
    CooldownOpened, HealthError, HealthKey, HealthReport, HealthStore, MinuteUsage,
};
use litellm_ports::provider::{
    Capabilities, CostBoundProvider, DeploymentView, FrozenRequest, ParamMatrix, Protocol,
    ProtocolSet, Provider, ProviderId, ProviderPorts, ProviderRegistry,
};
use litellm_ports::secrets::{KekId, KekState, SealedRecord};
use litellm_test_suite::redis::TestRedis;
use ulid::Ulid;
use url::Url;

use crate::infra_redis::limiter::connect;

pub(crate) fn gid() -> ModelGroupId {
    ModelGroupId::new(Ulid::new())
}

pub(crate) fn url(raw: &str) -> Url {
    Url::parse(raw).unwrap()
}

/// A model group's routing settings.
pub(crate) fn settings(routing: RoutingPolicy) -> GroupSettings {
    GroupSettings {
        admission: GroupAdmission::default(),
        routing,
        cache: Default::default(),
        wildcard: None,
    }
}

pub(crate) fn routing(edit: impl FnOnce(&mut RoutingPolicy)) -> RoutingPolicy {
    let mut routing = RoutingPolicy::default();
    edit(&mut routing);
    routing
}

pub(crate) fn k8s(scheme: K8sScheme, host: &str) -> Endpoint {
    Endpoint::K8sService(K8sEndpoint {
        scheme,
        service_host: host.to_owned(),
        port: NonZeroU16::new(8080).unwrap(),
        path_prefix: "/v1".to_owned(),
        selection: PodSelection::RoundRobin,
        refresh_secs: NonZeroU32::new(5).unwrap(),
        idle_evict_secs: NonZeroU32::new(300).unwrap(),
        dns_timeout_ms: NonZeroU32::new(2000).unwrap(),
        allowed_cidrs: vec!["10.0.0.0/8".parse().unwrap()],
    })
}

/// Adapters that serve what they declare and are never called.
struct Declared {
    id: &'static str,
    native: ProtocolSet,
    seen: Arc<Mutex<Vec<String>>>,
}

impl Provider for Declared {
    fn id(&self) -> ProviderId {
        ProviderId(self.id.to_owned())
    }

    fn capabilities(&self, d: &DeploymentView<'_>) -> Capabilities {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(d.base_url.to_string());
        Capabilities {
            native: self.native,
            params: ParamMatrix::default(),
            usage_source: BTreeMap::new(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }
}

impl CostBoundProvider for Declared {
    fn bound(
        &self,
        _: &DeploymentView<'_>,
        _: &FrozenRequest,
        _: &litellm_domain::cost::version::PriceVersion,
    ) -> Result<litellm_domain::cost::bound::UpperBound, Unboundable> {
        Err(Unboundable {
            unit: "requests",
            reason: "missing_input",
        })
    }
}

/// A fixed sequence of draws, cycled.
pub(crate) struct Draws {
    values: Vec<u64>,
    next: AtomicUsize,
}

impl Draws {
    fn new(values: Vec<u64>) -> Draws {
        Draws {
            values,
            next: AtomicUsize::new(0),
        }
    }
}

impl RandomDraw for Draws {
    fn draw(&self) -> u64 {
        let at = self.next.fetch_add(1, Ordering::SeqCst) % self.values.len();
        self.values[at]
    }
}

/// A clock the test sets.
pub(crate) struct FixedClock(Mutex<Timestamp>);

impl FixedClock {
    pub(crate) fn at_ms(ms: i64) -> Arc<FixedClock> {
        Arc::new(FixedClock(Mutex::new(
            Timestamp::from_millisecond(ms).unwrap(),
        )))
    }
}

impl FixedClock {
    pub(crate) fn set_ms(&self, ms: i64) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) =
            Timestamp::from_millisecond(ms).unwrap();
    }
}

impl Clock for FixedClock {
    fn now(&self) -> Timestamp {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The real health store; the flags make single calls fail.
pub(crate) struct FlakyStore {
    inner: RedisHealthStore,
    pub(crate) fail_probe: AtomicBool,
    pub(crate) fail_affinity_get: AtomicBool,
    pub(crate) fail_affinity_set: AtomicBool,
    pub(crate) probes: AtomicUsize,
    pub(crate) affinity_reads: AtomicUsize,
}

fn refused<'a, T: Send + 'a>() -> BoxFuture<'a, Result<T, HealthError>> {
    Box::pin(async { Err(HealthError::Unavailable) })
}

impl HealthStore for FlakyStore {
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
        self.probes.fetch_add(1, Ordering::SeqCst);
        if self.fail_probe.load(Ordering::SeqCst) {
            return refused();
        }
        self.inner.try_probe(k, ttl)
    }

    fn affinity_get<'a>(
        &'a self,
        key: &'a AffinityKey,
        group: ModelGroupId,
    ) -> BoxFuture<'a, Result<Option<DeploymentId>, HealthError>> {
        self.affinity_reads.fetch_add(1, Ordering::SeqCst);
        if self.fail_affinity_get.load(Ordering::SeqCst) {
            return refused();
        }
        self.inner.affinity_get(key, group)
    }

    fn affinity_set<'a>(
        &'a self,
        key: &'a AffinityKey,
        group: ModelGroupId,
        deployment: DeploymentId,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), HealthError>> {
        if self.fail_affinity_set.load(Ordering::SeqCst) {
            return refused();
        }
        self.inner.affinity_set(key, group, deployment, ttl)
    }
}

struct Idle;

impl ConfigSubscription for Idle {
    fn next(&mut self) -> impl Future<Output = SubscriptionEvent> + Send {
        std::future::pending()
    }
}

/// Serves one fixed set of configuration rows.
struct Rows(ConfigSnapshotData);

impl SnapshotSource for Rows {
    type Subscription = Idle;

    fn subscribe(&self) -> impl Future<Output = Result<Idle, SnapshotError>> + Send {
        std::future::ready(Ok(Idle))
    }

    fn load_full(&self) -> impl Future<Output = Result<ConfigSnapshotData, SnapshotError>> + Send {
        std::future::ready(Ok(self.0.clone()))
    }

    fn load_scopes(
        &self,
        _: &BTreeSet<ConfigScope>,
    ) -> impl Future<Output = Result<PartialSnapshotData, SnapshotError>> + Send {
        std::future::ready(Ok(PartialSnapshotData {
            revisions: self.0.revisions.clone(),
            global: None,
            orgs: BTreeMap::new(),
        }))
    }

    fn read_revisions(&self) -> impl Future<Output = Result<RevisionVector, SnapshotError>> + Send {
        std::future::ready(Ok(self.0.revisions.clone()))
    }
}

/// Holds the one price catalog document of the test world.
struct OneCatalog(Arc<CatalogDocument>);

impl CatalogStore for OneCatalog {
    async fn load_document(
        &self,
        _: CatalogVersionId,
    ) -> Result<Arc<CatalogDocument>, CatalogStoreError> {
        Ok(Arc::clone(&self.0))
    }

    async fn upsert_embedded(
        &self,
        _: DocKind,
        _: &[u8],
        _: &CatalogDocument,
        _: &[StoredSpec],
    ) -> Result<UpsertOutcome, CatalogStoreError> {
        Err(CatalogStoreError::Db("read-only test catalog".to_owned()))
    }

    async fn active(&self, _: DocKind) -> Result<Option<CatalogVersionMeta>, CatalogStoreError> {
        Ok(None)
    }

    async fn insert_and_activate(
        &self,
        _: &litellm_ports::jobs::LeaderLease,
        _: DocKind,
        _: &[u8],
        _: &CatalogDocument,
        _: &str,
        _: &[StoredSpec],
    ) -> Result<CatalogVersionId, CatalogStoreError> {
        Err(CatalogStoreError::Db("read-only test catalog".to_owned()))
    }

    async fn load_raw(&self, _: CatalogVersionId, _: usize) -> Result<Vec<u8>, CatalogStoreError> {
        Err(CatalogStoreError::Db("read-only test catalog".to_owned()))
    }

    async fn upsert_embedded_raw(
        &self,
        _: DocKind,
        _: &[u8],
        _: &litellm_ports::catalog::DocumentSummary,
    ) -> Result<UpsertOutcome, CatalogStoreError> {
        Err(CatalogStoreError::Db("read-only test catalog".to_owned()))
    }

    async fn insert_and_activate_raw(
        &self,
        _: &litellm_ports::jobs::LeaderLease,
        _: DocKind,
        _: &[u8],
        _: &litellm_ports::catalog::DocumentSummary,
        _: &str,
    ) -> Result<CatalogVersionId, CatalogStoreError> {
        Err(CatalogStoreError::Db("read-only test catalog".to_owned()))
    }

    async fn specs_of(&self, _: CatalogVersionId) -> Result<Vec<StoredSpec>, CatalogStoreError> {
        Ok(Vec::new())
    }
}

/// The rows, adapters and caller of one test, before they are published.
pub(crate) struct World {
    pub(crate) org: OrgId,
    pub(crate) team: TeamId,
    pub(crate) project: Option<ProjectId>,
    pub(crate) allowed: AllowedModels,
    pub(crate) groups: Vec<ModelGroupRow>,
    pub(crate) deployments: Vec<DeploymentRow>,
    pub(crate) org_groups: Vec<ModelGroupRow>,
    pub(crate) org_deployments: Vec<DeploymentRow>,
    pub(crate) credentials: Vec<CredentialRow>,
    pub(crate) org_credentials: Vec<CredentialRow>,
    pub(crate) user: Option<UserId>,
    pub(crate) grants: Vec<GrantRow>,
    pub(crate) catalog: Option<Vec<u8>>,
    pub(crate) providers: Vec<(&'static str, Vec<Protocol>)>,
    pub(crate) draws: Vec<u64>,
    pub(crate) clock: Arc<dyn Clock>,
    pub(crate) kek: Option<KekState>,
    pub(crate) mcp_global: McpConfig,
    pub(crate) mcp_org: McpConfig,
    pub(crate) org_tags: Vec<litellm_ports::config::TagRow>,
}

impl World {
    /// Providers `openai` (chat) and `anthropic` (messages) are registered.
    pub(crate) fn new() -> World {
        World {
            org: OrgId::new(Ulid::new()),
            team: TeamId::new(Ulid::new()),
            project: None,
            allowed: AllowedModels::Inherit,
            groups: Vec::new(),
            deployments: Vec::new(),
            org_groups: Vec::new(),
            org_deployments: Vec::new(),
            credentials: Vec::new(),
            org_credentials: Vec::new(),
            user: None,
            grants: Vec::new(),
            catalog: None,
            providers: vec![
                ("openai", vec![Protocol::Chat]),
                ("anthropic", vec![Protocol::Messages]),
            ],
            draws: vec![0],
            clock: Arc::new(SystemClock),
            kek: None,
            mcp_global: McpConfig::default(),
            mcp_org: McpConfig::default(),
            org_tags: Vec::new(),
        }
    }

    fn row(
        owner_org: Option<OrgId>,
        name: &str,
        kind: ModelGroupKind,
        settings: Option<GroupSettings>,
    ) -> ModelGroupRow {
        ModelGroupRow {
            id: gid(),
            owner_org,
            name: name.to_owned(),
            version: 1,
            aliases: Vec::new(),
            kind,
            router_profile_id: None,
            routing_preferences: None,
            settings,
        }
    }

    /// A global group granted to the caller's organization.
    pub(crate) fn group(&mut self, name: &str, routing: RoutingPolicy) -> ModelGroupId {
        let id = self.ungranted_group(name, routing);
        self.grant(id, Grantee::Org(self.org));
        id
    }

    pub(crate) fn ungranted_group(&mut self, name: &str, routing: RoutingPolicy) -> ModelGroupId {
        let row = World::row(None, name, ModelGroupKind::Exact, Some(settings(routing)));
        let id = row.id;
        self.groups.push(row);
        id
    }

    /// A global wildcard group granted to the caller's organization.
    pub(crate) fn wildcard_group(&mut self, name: &str, wildcard: WildcardPolicy) -> ModelGroupId {
        let mut group_settings = settings(RoutingPolicy::default());
        group_settings.wildcard = Some(wildcard);
        let row = World::row(None, name, ModelGroupKind::Wildcard, Some(group_settings));
        let id = row.id;
        self.groups.push(row);
        self.grant(id, Grantee::Org(self.org));
        id
    }

    /// A global smart router group granted to the caller's organization.
    pub(crate) fn smart_router_group(&mut self, name: &str, aliases: &[&str]) -> ModelGroupId {
        let mut row = World::row(
            None,
            name,
            ModelGroupKind::SmartRouter,
            Some(settings(RoutingPolicy::default())),
        );
        row.router_profile_id = Some(RouterProfileId::new(Ulid::new()));
        row.aliases = aliases.iter().map(|alias| (*alias).to_owned()).collect();
        let id = row.id;
        self.groups.push(row);
        self.grant(id, Grantee::Org(self.org));
        id
    }

    /// A global group whose stored settings do not decode.
    pub(crate) fn unavailable_group(&mut self, name: &str) -> ModelGroupId {
        let row = World::row(None, name, ModelGroupKind::Exact, None);
        let id = row.id;
        self.groups.push(row);
        self.grant(id, Grantee::Org(self.org));
        id
    }

    /// A private group of the caller's organization (`org = None`) or of another one.
    pub(crate) fn private_group(&mut self, owner: Option<OrgId>, name: &str) -> ModelGroupId {
        let owner = owner.unwrap_or(self.org);
        let row = World::row(
            Some(owner),
            name,
            ModelGroupKind::Exact,
            Some(settings(RoutingPolicy::default())),
        );
        let id = row.id;
        self.org_groups.push(row);
        id
    }

    pub(crate) fn grant(&mut self, group: ModelGroupId, grantee: Grantee) {
        self.grants.push(GrantRow {
            id: GrantId::new(Ulid::new()),
            model_group_id: group,
            grantee,
        });
    }

    /// An enabled deployment of a global group at `https://{provider}.example/v1`.
    pub(crate) fn deployment(&mut self, group: ModelGroupId, provider: &str) -> DeploymentId {
        self.deployment_with(group, provider, |_| {})
    }

    pub(crate) fn deployment_with(
        &mut self,
        group: ModelGroupId,
        provider: &str,
        edit: impl FnOnce(&mut DeploymentRow),
    ) -> DeploymentId {
        let private = self.org_groups.iter().any(|g| g.id == group);
        let mut row = DeploymentRow {
            id: DeploymentId::new(Ulid::new()),
            model_group_id: group,
            owner_org: private.then_some(self.org),
            provider: provider.to_owned(),
            endpoint: Endpoint::Url {
                base_url: url(&format!("https://{provider}.example/v1")),
            },
            upstream_model: "model".to_owned(),
            protocol: None,
            weight: 1,
            region: None,
            tags: Vec::new(),
            params: DeploymentParams::default(),
            credential_id: None,
            enabled: true,
            version: 1,
            rpm: None,
            tpm: None,
            ptu_count: None,
            cost_per_ptu_per_hour: None,
            subscription_account: None,

            lar1_type: None,
        };
        edit(&mut row);
        let id = row.id;
        if private {
            self.org_deployments.push(row);
        } else {
            self.deployments.push(row);
        }
        id
    }

    /// Publishes the rows and builds the router over a fresh Redis prefix.
    pub(crate) fn stored_credential(&mut self) -> CredentialId {
        let row = credential_row(None, None);
        let id = row.id;
        self.credentials.push(row);
        id
    }

    pub(crate) async fn start(self, case: &str) -> Fx {
        let redis = TestRedis::new(case).unwrap();
        let store = Arc::new(FlakyStore {
            inner: RedisHealthStore::new(connect(&redis).await, KeySpace::new(redis.prefix())),
            fail_probe: AtomicBool::new(false),
            fail_affinity_get: AtomicBool::new(false),
            fail_affinity_set: AtomicBool::new(false),
            probes: AtomicUsize::new(0),
            affinity_reads: AtomicUsize::new(0),
        });
        let snapshot = self.publish().await;
        let seen = Arc::new(Mutex::new(Vec::new()));
        let providers = Arc::new(
            ProviderRegistry::new(self.providers.iter().map(|(id, protocols)| ProviderPorts {
                chat: None,
                messages: None,
                responses: None,
                completions: None,
                embeddings: None,
                count_tokens: None,
                models: None,
                families: litellm_ports::provider::FamilyPorts::default(),
                bound: Arc::new(Declared {
                    id,
                    native: protocols.iter().copied().collect(),
                    seen: Arc::clone(&seen),
                }),
            }))
            .unwrap(),
        );
        let view = Arc::new(HealthView::new(store.clone(), self.clock.clone()));
        let router = Router::new(
            snapshot,
            providers,
            Arc::clone(&view),
            store.clone(),
            self.clock.clone(),
            Arc::new(Draws::new(self.draws.clone())),
        );
        Fx {
            router,
            view,
            store,
            principal: self.principal(),
            org: self.org,
            seen,
            redis,
        }
    }

    pub(crate) async fn publish(&self) -> SnapshotHandle {
        let catalog = self
            .catalog
            .as_deref()
            .map(|bytes| Arc::new(parse_document(bytes).unwrap()));
        let active_catalog = catalog.as_ref().map(|_| CatalogVersionMeta {
            id: CatalogVersionId::new(Ulid::new()),
            doc_kind: DocKind::PriceCatalog,
            content_sha256: String::new(),
            specs_sha256: String::new(),
            entry_count: 0,
            source: CatalogOrigin::Embedded,
        });
        let org = OrgConfig {
            org: OrgRow {
                id: self.org,
                name: "org".to_owned(),
                limit_policy: None,
                version: 1,
                allowed_models: Vec::new(),
                end_user_auto_create: false,
                end_user_cap: 0,
                end_user_default_policy: None,
                blocked_end_users: Default::default(),
                logging_policy: None,
                request_log_retention_days: None,
                search_tool_deny_by_default: false,
                is_system: false,
            },
            teams: Vec::new(),
            model_groups: self.org_groups.clone(),
            deployments: self.org_deployments.clone(),
            credentials: self.org_credentials.clone(),
            projects: Vec::new(),
            tags: self.org_tags.clone(),
            grants: self.grants.clone(),
            mcp: self.mcp_org.clone(),
            guardrails: Default::default(),
            policies: Default::default(),
            router_profiles: Vec::new(),
        };
        let data = ConfigSnapshotData {
            revisions: RevisionVector::default(),
            global: GlobalConfig {
                model_groups: self.groups.clone(),
                deployments: self.deployments.clone(),
                credentials: self.credentials.clone(),
                active_catalog,
                active_beta_headers: None,
                kek: self.kek.clone(),
                overrides_revision: 0,
                price_overrides: None,
                mcp: self.mcp_global.clone(),
                guardrails: Default::default(),
                policies: Default::default(),
                router_profiles: Vec::new(),
            },
            orgs: BTreeMap::from([(self.org, org)]),
        };
        let document = catalog.unwrap_or_else(|| Arc::new(parse_document(b"{}").unwrap()));
        let (mut reloader, handle) = Reloader::new(
            Rows(data),
            OneCatalog(document),
            SystemClock,
            ReloadConfig::default(),
        );
        reloader.start().await.unwrap();
        handle
    }

    pub(crate) fn principal(&self) -> Principal {
        let facts = |kind: ScopeKind, id: &str, allowed_models: AllowedModels| EntityFacts {
            scope: LimitScope::owner(kind, id),
            policy: None,
            policy_version: 1,
            blocked: false,
            expired: false,
            allowed_models,
        };
        Principal {
            key: None,
            agent: None,
            agent_target: None,
            via: AuthMethod::VirtualKey,
            org: self.org,
            team: self.team,
            project: self.project,
            user: self.user,
            service_account: None,
            membership: None,
            scopes: BTreeSet::from([KeyScope::Inference]),
            key_admission: KeyAdmission::default(),
            prompts: PromptAllowance::default(),
            search_tools: SearchToolAllowance::deny_all(),
            policies: Vec::new(),
            key_alias: None,
            network: KeyNetwork::default(),
            facts: PrincipalFacts {
                key: None,
                project: None,
                team: facts(ScopeKind::Team, "team", self.allowed.clone()),
                membership: None,
                org: facts(ScopeKind::Org, "org", AllowedModels::Inherit),
                end_user: None,
                tags: Vec::new(),
            },
            subject: Subject {
                caller: Caller::MasterKey,
                grants: Vec::new(),
            },
            snapshot_generation: 1,
        }
    }
}

/// A started router with its health store and caller.
pub(crate) struct Fx {
    pub(crate) router: Router,
    pub(crate) view: Arc<HealthView>,
    pub(crate) store: Arc<FlakyStore>,
    pub(crate) principal: Principal,
    pub(crate) org: OrgId,
    pub(crate) seen: Arc<Mutex<Vec<String>>>,
    pub(crate) redis: TestRedis,
}

/// What a test asks the router, with the defaults of an unconstrained chat request.
#[derive(Clone)]
pub(crate) struct Ask {
    pub(crate) group: ResolvedModel,
    pub(crate) protocol: Protocol,
    pub(crate) controls: RoutingControls,
    pub(crate) continuity: Option<litellm_domain::router::ContinuityDomain>,
    pub(crate) origin: Option<DeploymentId>,
    pub(crate) affinity: Option<AffinityKey>,
    pub(crate) estimated_tokens: u64,
    pub(crate) budget: RequestBudget,
    pub(crate) tags: Vec<String>,
    pub(crate) user_agent: Option<String>,
    pub(crate) region: Option<String>,
    pub(crate) excluded: BTreeSet<DeploymentId>,
    pub(crate) resources: litellm_app::resources::ResourceRefSet,
    pub(crate) lar1: Option<litellm_domain::router::lar1::Lar1Meta>,
}

pub(crate) fn ask(group: ModelGroupId) -> Ask {
    Ask {
        group: ResolvedModel {
            group,
            captured: None,
        },
        protocol: Protocol::Chat,
        controls: RoutingControls::default(),
        continuity: None,
        origin: None,
        affinity: None,
        estimated_tokens: 1,
        budget: RequestBudget {
            deadline_ms: u64::MAX,
        },
        tags: Vec::new(),
        user_agent: None,
        region: None,
        excluded: BTreeSet::new(),
        resources: litellm_app::resources::ResourceRefSet::default(),
        lar1: None,
    }
}

impl Fx {
    pub(crate) async fn route(
        &self,
        ask: &Ask,
    ) -> Result<litellm_app::router::RouteDecision, litellm_app::router::RouterError> {
        self.router
            .route(&RouteRequest {
                principal: &self.principal,
                group: ask.group.clone(),
                protocol: ask.protocol,
                controls: &ask.controls,
                continuity: ask.continuity.clone(),
                origin: ask.origin,
                affinity: ask.affinity.clone(),
                estimated_tokens: ask.estimated_tokens,
                budget: ask.budget,
                tags: ask.tags.clone(),
                user_agent: ask.user_agent.clone(),
                region: ask.region.clone(),
                excluded: &ask.excluded,
                resources: &ask.resources,
                lar1: ask.lar1.clone(),
            })
            .await
    }

    /// An attempt in flight on exactly `deployment`, for the captured model `captured`.
    pub(crate) async fn flight_captured(
        &self,
        group: ModelGroupId,
        deployment: DeploymentId,
        captured: &str,
    ) -> InFlight {
        let mut pinned = ask(group);
        pinned.group.captured = Some(captured.to_owned());
        pinned.controls.deployment_id = Some(deployment);
        self.route(&pinned).await.unwrap().in_flight
    }

    /// An attempt in flight on exactly `deployment`.
    pub(crate) async fn flight(&self, group: ModelGroupId, deployment: DeploymentId) -> InFlight {
        let mut pinned = ask(group);
        pinned.controls.deployment_id = Some(deployment);
        self.route(&pinned).await.unwrap().in_flight
    }

    /// The deployment a request for `group` is routed to.
    pub(crate) async fn chosen(&self, group: ModelGroupId) -> DeploymentId {
        self.route(&ask(group)).await.unwrap().deployment.id
    }

    pub(crate) fn key(&self, deployment: DeploymentId) -> HealthKey {
        HealthKey {
            deployment,
            captured: None,
            org: Some(self.org),
        }
    }

    /// Cools `deployment` down for `cooldown_ms` through the store, the way a 429 does.
    pub(crate) async fn cool(&self, deployment: DeploymentId, cooldown_ms: u64) {
        use litellm_domain::router::cooldown::{FailureClass, MinuteStats};
        use litellm_ports::health::FailureSample;
        self.store
            .report(&[HealthReport {
                key: self.key(deployment),
                delta: MinuteStats {
                    requests: 1,
                    failures: 1,
                },
                tokens: 0,
                failures: vec![FailureSample {
                    status: 429,
                    class: FailureClass::RateLimited,
                    single: false,
                    lone: false,
                    allowed_fails: None,
                    cooldown_ms,
                }],
                probe: None,
            }])
            .await
            .unwrap();
    }

    pub(crate) async fn state(&self, deployment: DeploymentId) -> HealthState {
        self.store.snapshot(&[self.key(deployment)]).await.unwrap()[0]
    }

    pub(crate) fn outcome(
        &self,
        group: ModelGroupId,
        failure: Option<(Option<u16>, UpstreamErrorClass)>,
        latency_ms: u64,
    ) -> AttemptOutcome {
        AttemptOutcome {
            group,
            captured: None,
            org: self.org,
            probe: false,
            latency: Duration::from_millis(latency_ms),
            tokens: 0,
            failure: failure
                .map(|(status, class)| litellm_app::router::AttemptFailure { status, class }),
        }
    }
}

pub(crate) fn credential() -> CredentialId {
    CredentialId::new(Ulid::new())
}

/// A stored credential row owned by `owner_org` and, when set, by one user of it.
pub(crate) fn credential_row(
    owner_org: Option<OrgId>,
    owner_user: Option<UserId>,
) -> CredentialRow {
    CredentialRow {
        id: credential(),
        owner_org,
        owner_user_id: owner_user,
        name: "credential".to_owned(),
        kind: CredentialKind::OauthDevice,
        allowed_provider: None,
        allowed_origins: Vec::new(),
        sealed: SealedRecord {
            kek_id: KekId("k1".to_owned()),
            wrapped_dek: Vec::new(),
            ciphertext: Vec::new(),
        },
        version: 1,
    }
}

/// A request budget that ends `ms` from now on the system clock.
pub(crate) fn within(ms: u64) -> RequestBudget {
    RequestBudget {
        deadline_ms: now_ms().saturating_add(ms),
    }
}

pub(crate) fn now_ms() -> u64 {
    u64::try_from(Timestamp::now().as_millisecond()).unwrap()
}

/// Waits until the current UTC minute has at least `left_ms` left, so a test that counts a
/// minute's usage does not straddle the reset.
pub(crate) async fn away_from_minute_end(left_ms: u64) {
    while 60_000 - now_ms() % 60_000 < left_ms {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}
