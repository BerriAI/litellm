use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::future::BoxFuture;
use http::HeaderMap;
use jiff::Timestamp;
use litellm_app::UlidGen;
use litellm_app::auth::Principal;
use litellm_app::mcp::catalog::{
    AccessIssue, CatalogConfig, CatalogCredentials, CatalogError, CatalogService, CredentialScope,
    ResolveError, ServerAccess,
};
use litellm_app::mcp::{
    FrozenMcpHooks, McpCallHooks, McpPrincipal, NoFrozenHooks, ScanUnavailable,
};
use litellm_domain::ids::{McpServerId, McpToolsetId, UserId};
use litellm_domain::mcp::cursor::{CursorInvalid, PageCap};
use litellm_domain::mcp::filter::{ScanVerdict, ServerFilter};
use litellm_domain::mcp::name::PrefixSep;
use litellm_domain::mcp::outcome::ServerOutcome;
use litellm_domain::mcp::permission::{Effective, ToolsetDef};
use litellm_domain::mcp::pin::ToolDef;
use litellm_domain::mcp::server::{
    ApprovalStatus, McpServerDef, NetworkExposure, ProtocolPin, UpstreamTransport, Visibility,
};
use litellm_domain::mcp::session::{RouteScope, UpstreamRef};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::mcp::McpRepo;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::clock::Clock;
use litellm_ports::config::{McpServerRow, McpToolsetRow};
use litellm_ports::mcp::{
    CallContext, CatalogAlert, CatalogRepoError, ConnectError, CredentialSource, ItemPage,
    McpCatalogRepo, OutboundHeaders, ResolvedCredential, ToolIdentity, ToolPage, ToolResume,
    UpstreamClient, UpstreamConnector, UpstreamError,
};
use litellm_ports::secrets::{EnvelopeError, SubkeyPurpose, SubkeySource};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use serde_json::{Value, json};
use sqlx::PgPool;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use url::Url;
use zeroize::Zeroizing;

use crate::app::router::fixture::World;

fn tool(name: &str, description: &str) -> ToolDef {
    ToolDef {
        name: name.to_owned(),
        description: Some(description.to_owned()),
        input_schema: json!({"type": "object", "properties": {}}),
        read_only: false,
    }
}

fn tools(names: &[&str]) -> Vec<ToolDef> {
    names
        .iter()
        .map(|name| tool(name, &format!("up {name}")))
        .collect()
}

#[derive(Clone, Default)]
struct Script {
    pages: Vec<Vec<ToolDef>>,
    user_pages: HashMap<String, Vec<Vec<ToolDef>>>,
    prompts: Vec<Vec<Value>>,
    resources: Vec<Vec<Value>>,
    templates: Vec<Vec<Value>>,
    connect_error: Option<ConnectError>,
    list_error: Option<UpstreamError>,
    repeat_cursor: bool,
    endless: bool,
    delay: Duration,
}

type SeenHeaders = Vec<(String, Vec<(String, String)>)>;

#[derive(Default)]
struct Fake {
    scripts: Mutex<HashMap<String, Script>>,
    connects: Mutex<HashMap<String, usize>>,
    seen_headers: Mutex<SeenHeaders>,
    /// The user and gateway session each connect was made for.
    seen_callers: Mutex<Vec<(Option<UserId>, Option<String>)>>,
}

impl Fake {
    fn set(&self, name: &str, script: Script) {
        self.scripts.lock().unwrap().insert(name.to_owned(), script);
    }

    fn edit(&self, name: &str, change: impl FnOnce(&mut Script)) {
        change(self.scripts.lock().unwrap().get_mut(name).unwrap());
    }

    fn connects(&self, name: &str) -> usize {
        self.connects
            .lock()
            .unwrap()
            .get(name)
            .copied()
            .unwrap_or(0)
    }

    fn total_connects(&self) -> usize {
        self.connects.lock().unwrap().values().sum()
    }
}

struct FakeConnector(Arc<Fake>);

impl UpstreamConnector for FakeConnector {
    fn connect<'a>(
        &'a self,
        server: &'a McpServerDef,
        cred: &'a ResolvedCredential,
        _session: Option<&'a UpstreamRef>,
        ctx: &'a CallContext,
    ) -> BoxFuture<'a, Result<Arc<dyn UpstreamClient>, ConnectError>> {
        Box::pin(async move {
            self.0
                .seen_callers
                .lock()
                .unwrap()
                .push((ctx.caller.user, ctx.caller.session.clone()));
            let name = server.name.clone();
            *self
                .0
                .connects
                .lock()
                .unwrap()
                .entry(name.clone())
                .or_default() += 1;
            let headers: Vec<(String, String)> = cred
                .headers
                .iter()
                .map(|(k, v)| (k.to_owned(), v.expose().to_owned()))
                .collect();
            let user = headers
                .iter()
                .find(|(k, _)| k == "x-test-user")
                .map(|(_, v)| v.clone());
            self.0
                .seen_headers
                .lock()
                .unwrap()
                .push((name.clone(), headers));
            let script = self.0.scripts.lock().unwrap().get(&name).cloned().unwrap();
            tokio::time::sleep(script.delay).await;
            if let Some(error) = script.connect_error.clone() {
                return Err(error);
            }
            Ok(Arc::new(FakeClient { script, user }) as Arc<dyn UpstreamClient>)
        })
    }
}

struct FakeClient {
    script: Script,
    user: Option<String>,
}

fn page_of<T: Clone>(
    pages: &[Vec<T>],
    script: &Script,
    cursor: Option<&str>,
) -> Result<(Vec<T>, Option<String>), UpstreamError> {
    if let Some(error) = script.list_error.clone() {
        return Err(error);
    }
    let index = cursor
        .and_then(|c| c.strip_prefix('c'))
        .and_then(|n| n.parse::<usize>().ok())
        .unwrap_or(0);
    if script.repeat_cursor {
        return Ok((
            pages.first().cloned().unwrap_or_default(),
            Some("same".to_owned()),
        ));
    }
    if script.endless {
        return Ok((Vec::new(), Some(format!("c{}", index + 1))));
    }
    let items = pages.get(index).cloned().unwrap_or_default();
    let next = (index + 1 < pages.len()).then(|| format!("c{}", index + 1));
    Ok((items, next))
}

fn unused<T>() -> BoxFuture<'static, Result<T, UpstreamError>> {
    Box::pin(async {
        Err(UpstreamError::Protocol(
            "not used by the catalog".to_owned(),
        ))
    })
}

impl UpstreamClient for FakeClient {
    fn session_id(&self) -> Option<String> {
        None
    }

    fn list_tools<'a>(
        &'a self,
        cursor: Option<&'a str>,
        _cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ToolPage, UpstreamError>> {
        Box::pin(async move {
            let pages = self
                .user
                .as_ref()
                .and_then(|user| self.script.user_pages.get(user))
                .unwrap_or(&self.script.pages);
            let (tools, next_cursor) = page_of(pages, &self.script, cursor)?;
            Ok(ToolPage { tools, next_cursor })
        })
    }

    fn call_tool<'a>(
        &'a self,
        _: &'a str,
        _: Option<Value>,
        _: Option<&'a ToolResume>,
        _: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, UpstreamError>> {
        unused()
    }

    fn list_prompts<'a>(
        &'a self,
        cursor: Option<&'a str>,
        _: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ItemPage, UpstreamError>> {
        Box::pin(async move {
            let (items, next_cursor) = page_of(&self.script.prompts, &self.script, cursor)?;
            Ok(ItemPage { items, next_cursor })
        })
    }

    fn get_prompt<'a>(
        &'a self,
        _: &'a str,
        _: Option<Value>,
        _: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, UpstreamError>> {
        unused()
    }

    fn list_resources<'a>(
        &'a self,
        cursor: Option<&'a str>,
        _: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ItemPage, UpstreamError>> {
        Box::pin(async move {
            let (items, next_cursor) = page_of(&self.script.resources, &self.script, cursor)?;
            Ok(ItemPage { items, next_cursor })
        })
    }

    fn list_resource_templates<'a>(
        &'a self,
        cursor: Option<&'a str>,
        _: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<ItemPage, UpstreamError>> {
        Box::pin(async move {
            let (items, next_cursor) = page_of(&self.script.templates, &self.script, cursor)?;
            Ok(ItemPage { items, next_cursor })
        })
    }

    fn read_resource<'a>(
        &'a self,
        _: &'a str,
        _: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, UpstreamError>> {
        unused()
    }

    fn subscribe<'a>(
        &'a self,
        _: &'a str,
        _: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<(), UpstreamError>> {
        unused()
    }

    fn cancel<'a>(&'a self, _: &'a str) -> BoxFuture<'a, Result<(), UpstreamError>> {
        unused()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Shared,
    PerUser,
    AuthRequired,
    Internal,
}

#[derive(Clone, Default)]
struct FakeCreds(Arc<Mutex<HashMap<String, Mode>>>);

impl FakeCreds {
    fn set(&self, name: &str, mode: Mode) {
        self.0.lock().unwrap().insert(name.to_owned(), mode);
    }
}

impl CatalogCredentials for FakeCreds {
    async fn resolve(
        &self,
        principal: &McpPrincipal,
        server: &McpServerRow,
    ) -> Result<ServerAccess, AccessIssue> {
        let mode = self
            .0
            .lock()
            .unwrap()
            .get(&server.def.name)
            .copied()
            .unwrap_or(Mode::Shared);
        let user = principal.principal.user;
        let (scope, headers, kind) = match (mode, user) {
            (Mode::AuthRequired, _) | (Mode::PerUser, None) => {
                return Err(AccessIssue::AuthRequired);
            }
            (Mode::Internal, _) => return Err(AccessIssue::Internal),
            (Mode::Shared, _) => (
                CredentialScope::Shared,
                BTreeMap::new(),
                CredentialSource::None,
            ),
            (Mode::PerUser, Some(user)) => (
                CredentialScope::User(user),
                BTreeMap::from([("x-test-user".to_owned(), SecretValue::new(user.to_string()))]),
                CredentialSource::User(user),
            ),
        };
        Ok(ServerAccess {
            scope,
            credential: ResolvedCredential {
                headers: OutboundHeaders::new(headers),
                kind,
                signer: None,
            },
        })
    }
}

struct StaticKeys(Vec<[u8; 32]>);

impl StaticKeys {
    fn random() -> StaticKeys {
        let mut key = [0_u8; 32];
        OsRng.fill_bytes(&mut key);
        StaticKeys(vec![key])
    }
}

impl SubkeySource for StaticKeys {
    fn subkeys(&self, _: SubkeyPurpose) -> Result<Vec<Zeroizing<[u8; 32]>>, EnvelopeError> {
        Ok(self.0.iter().map(|key| Zeroizing::new(*key)).collect())
    }
}

#[derive(Default)]
struct ScanState {
    version: Mutex<Option<u64>>,
    block: Mutex<BTreeSet<String>>,
    redact: Mutex<BTreeMap<String, String>>,
    batches: Mutex<Vec<Vec<String>>>,
    seen_descriptions: Mutex<Vec<String>>,
}

#[derive(Clone, Default)]
struct ScanHooks(Arc<ScanState>);

impl McpCallHooks for ScanHooks {
    fn freeze(&self, _: &McpPrincipal, _: McpServerId) -> Arc<dyn FrozenMcpHooks> {
        Arc::new(NoFrozenHooks)
    }

    fn description_scan_version(&self) -> Option<u64> {
        *self.0.version.lock().unwrap()
    }

    async fn scan_descriptions(
        &self,
        _: McpServerId,
        batch: &[ToolDef],
    ) -> Result<BTreeMap<String, ScanVerdict>, ScanUnavailable> {
        self.0
            .batches
            .lock()
            .unwrap()
            .push(batch.iter().map(|t| t.name.clone()).collect());
        self.0
            .seen_descriptions
            .lock()
            .unwrap()
            .extend(batch.iter().filter_map(|t| t.description.clone()));
        let block = self.0.block.lock().unwrap();
        let redact = self.0.redact.lock().unwrap();
        Ok(batch
            .iter()
            .filter_map(|t| {
                if block.contains(&t.name) {
                    Some((t.name.clone(), ScanVerdict::Block))
                } else {
                    redact
                        .get(&t.name)
                        .map(|text| (t.name.clone(), ScanVerdict::Redact(text.clone())))
                }
            })
            .collect())
    }
}

#[derive(Clone)]
struct CountingRepo {
    inner: Arc<McpRepo>,
    record_calls: Arc<AtomicUsize>,
}

impl McpCatalogRepo for CountingRepo {
    async fn pinned(
        &self,
        server: McpServerId,
    ) -> Result<Option<litellm_domain::mcp::pin::PinnedCatalog>, CatalogRepoError> {
        self.inner.pinned(server).await
    }

    async fn record_tools(
        &self,
        server: McpServerId,
        tools: &[ToolIdentity],
    ) -> Result<(), CatalogRepoError> {
        self.record_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.record_tools(server, tools).await
    }

    async fn tool_id(
        &self,
        server: McpServerId,
        tool_name: &str,
    ) -> Result<Option<litellm_domain::ids::McpToolId>, CatalogRepoError> {
        self.inner.tool_id(server, tool_name).await
    }

    async fn record_alert(&self, alert: &CatalogAlert) -> Result<bool, CatalogRepoError> {
        self.inner.record_alert(alert).await
    }
}

struct ManualClock(AtomicI64);

impl ManualClock {
    fn advance(&self, by: Duration) {
        self.0
            .fetch_add(i64::try_from(by.as_millis()).unwrap(), Ordering::SeqCst);
    }
}

impl Clock for ManualClock {
    fn now(&self) -> Timestamp {
        Timestamp::from_millisecond(self.0.load(Ordering::SeqCst)).unwrap()
    }
}

struct Spec {
    name: &'static str,
    alias: Option<&'static str>,
    short_prefix: Option<&'static str>,
    filter: ServerFilter,
    script: Script,
    mode: Mode,
    timeout: Duration,
    prompts_enabled: bool,
    resources_enabled: bool,
}

fn spec(name: &'static str, pages: Vec<Vec<ToolDef>>) -> Spec {
    Spec {
        name,
        alias: None,
        short_prefix: None,
        filter: ServerFilter::default(),
        script: Script {
            pages,
            ..Script::default()
        },
        mode: Mode::Shared,
        timeout: Duration::from_secs(5),
        prompts_enabled: true,
        resources_enabled: true,
    }
}

fn def(name: &str, spec: &Spec) -> McpServerDef {
    McpServerDef {
        owner_org: None,
        name: name.to_owned(),
        alias: spec.alias.map(str::to_owned),
        short_prefix: spec.short_prefix.map(str::to_owned),
        transport: UpstreamTransport::Http,
        url: Some(Url::parse("https://mcp.example.test/rpc").unwrap()),
        protocol: ProtocolPin::Auto,
        stdio_spec: None,
        openapi_spec: None,
        auth: litellm_domain::mcp::auth::UpstreamAuth::None,
        static_headers: BTreeMap::new(),
        forward_headers: Vec::new(),
        visibility: Visibility::Granted,
        network_exposure: NetworkExposure::Public,
        approval_status: ApprovalStatus::Active,
    }
}

type Svc = CatalogService<StaticKeys, FakeCreds, ScanHooks, CountingRepo>;

struct Rig {
    svc: Svc,
    fake: Arc<Fake>,
    hooks: ScanHooks,
    clock: Arc<ManualClock>,
    record_calls: Arc<AtomicUsize>,
    ids: BTreeMap<&'static str, McpServerId>,
    principal: McpPrincipal,
    pool: PgPool,
    pools: PgPools,
    _db: TestDb,
}

fn config() -> CatalogConfig {
    CatalogConfig {
        separator: PrefixSep::DEFAULT,
        use_short_prefix: false,
        cache_ttl: Duration::from_secs(60),
        cache_capacity: 1000,
        scan_cache_ttl: Duration::from_secs(3600),
        page_cap: PageCap::default(),
        cursor_ttl: Duration::from_secs(600),
    }
}

impl Rig {
    async fn new(case: &str, specs: Vec<Spec>) -> Rig {
        Rig::with(case, specs, config(), StaticKeys::random(), vec![]).await
    }

    async fn with(
        case: &str,
        specs: Vec<Spec>,
        config: CatalogConfig,
        keys: StaticKeys,
        toolsets: Vec<(&'static str, Vec<(&'static str, &'static str)>)>,
    ) -> Rig {
        let db = TestDb::fresh(case).unwrap();
        let pool = db.pool().await.unwrap();
        let pools = PgPools::connect(&PoolsConfig {
            url: SecretValue::new(db.url()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(5),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: "litellm-test-catalog".to_owned(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        let repo = McpRepo::new(&pools);
        let fake = Arc::new(Fake::default());
        let creds = FakeCreds::default();
        let mut rows = Vec::new();
        let mut ids = BTreeMap::new();
        for spec in &specs {
            let id = McpServerId::new(Ulid::new());
            let server_def = def(spec.name, spec);
            repo.insert_server(id, &server_def, litellm_domain::money::Money::ZERO, None)
                .await
                .unwrap();
            fake.set(spec.name, spec.script.clone());
            creds.set(spec.name, spec.mode);
            ids.insert(spec.name, id);
            rows.push(McpServerRow {
                id,
                def: server_def,
                credential_id: None,
                variables_credential_id: None,
                oauth_client: None,
                variables: Vec::new(),
                allow_caller_credential_override: false,
                filter: spec.filter.clone(),
                prompts_enabled: spec.prompts_enabled,
                resources_enabled: spec.resources_enabled,
                timeout: spec.timeout,
                rpm: None,
                max_concurrent_requests: None,
                features: Default::default(),
                version: 1,
                default_price: Some(litellm_domain::money::Money::ZERO),
            });
        }
        let mut world = World::new();
        world.mcp_global.servers = rows;
        world.mcp_global.toolsets = toolsets
            .iter()
            .map(|(name, members)| {
                let mut tools: BTreeMap<McpServerId, BTreeSet<String>> = BTreeMap::new();
                for (server, tool) in members {
                    tools
                        .entry(ids[server])
                        .or_default()
                        .insert((*tool).to_owned());
                }
                McpToolsetRow {
                    id: McpToolsetId::new(Ulid::new()),
                    owner_org: None,
                    name: (*name).to_owned(),
                    tools: ToolsetDef { tools },
                    version: 1,
                }
            })
            .collect();
        let toolset_ids: BTreeSet<McpToolsetId> =
            world.mcp_global.toolsets.iter().map(|t| t.id).collect();
        let handle = world.publish().await;
        let hooks = ScanHooks::default();
        let clock = Arc::new(ManualClock(AtomicI64::new(1_700_000_000_000)));
        let record_calls = Arc::new(AtomicUsize::new(0));
        let svc = CatalogService::new(
            handle,
            Arc::new(FakeConnector(Arc::clone(&fake))),
            creds.clone(),
            keys,
            hooks.clone(),
            CountingRepo {
                inner: Arc::new(repo),
                record_calls: Arc::clone(&record_calls),
            },
            clock.clone(),
            Arc::new(UlidGen),
            config,
        );
        let access = Effective {
            servers: ids.values().copied().collect(),
            toolsets: Some(toolset_ids),
            ..Effective::default()
        };
        let principal = McpPrincipal {
            principal: Arc::new(world.principal()),
            access,
            upstream_credential: None,
            consumed: HashSet::new(),
            headers: HeaderMap::new(),
            client_ip: None,
            agent: None,
        };
        Rig {
            svc,
            fake,
            hooks,
            clock,
            record_calls,
            ids,
            principal,
            pool,
            pools,
            _db: db,
        }
    }

    fn id(&self, name: &str) -> McpServerId {
        self.ids[name]
    }

    fn user(&self, user: UserId) -> McpPrincipal {
        let base: &Principal = &self.principal.principal;
        McpPrincipal {
            principal: Arc::new(Principal {
                user: Some(user),
                ..base.clone()
            }),
            access: self.principal.access.clone(),
            upstream_credential: None,
            consumed: HashSet::new(),
            headers: HeaderMap::new(),
            client_ip: None,
            agent: None,
        }
    }

    async fn names(&self) -> Vec<String> {
        self.all_names(&RouteScope::Aggregate).await
    }

    async fn all_names(&self, scope: &RouteScope) -> Vec<String> {
        let mut names = Vec::new();
        let mut cursor: Option<String> = None;
        loop {
            let page = self
                .svc
                .list_tools(&self.principal, scope, cursor.as_deref())
                .await
                .unwrap();
            names.extend(page.items.into_iter().map(|t| t.name));
            match page.next_cursor {
                Some(next) => cursor = Some(next),
                None => return names,
            }
        }
    }

    async fn pin(&self, server: &str, tools: &[ToolDef]) {
        for tool in tools {
            sqlx::query!(
                "INSERT INTO mcp_pinned_catalogs (server_id, tool_name, description, input_schema)
                 VALUES ($1, $2, $3, $4)",
                to_uuid(self.id(server).ulid()),
                tool.name,
                tool.description.as_deref(),
                tool.input_schema,
            )
            .execute(&self.pool)
            .await
            .unwrap();
        }
    }

    async fn alerts(&self, alert_type: &str) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "count!" FROM event_outbox WHERE kind = 'mcp' AND metadata->>'alert_type' = $1"#,
            alert_type,
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    async fn recorded_tools(&self, server: &str) -> Vec<String> {
        sqlx::query_scalar!(
            "SELECT tool_name FROM mcp_tools WHERE server_id = $1 ORDER BY tool_name",
            to_uuid(self.id(server).ulid()),
        )
        .fetch_all(&self.pool)
        .await
        .unwrap()
    }

    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }
}

fn outcome_names(outcomes: &BTreeMap<String, ServerOutcome>) -> BTreeMap<&str, ServerOutcome> {
    outcomes.iter().map(|(k, v)| (k.as_str(), *v)).collect()
}

#[tokio::test]
async fn aggregation_applies_prefix_alias_and_short_prefix() {
    let mut alpha = spec("alpha", vec![tools(&["t1"])]);
    alpha.alias = Some("al");
    alpha.short_prefix = Some("a1");
    let beta = spec("beta", vec![tools(&["t2"])]);
    let rig = Rig::new("catalog_prefix", vec![alpha, beta]).await;
    let mut names = rig.names().await;
    names.sort();
    assert_eq!(names, ["al-t1", "beta-t2"]);

    let mut alpha = spec("alpha", vec![tools(&["t1"])]);
    alpha.alias = Some("al");
    alpha.short_prefix = Some("a1");
    let beta = spec("beta", vec![tools(&["t2"])]);
    let short = Rig::with(
        "catalog_short_prefix",
        vec![alpha, beta],
        CatalogConfig {
            use_short_prefix: true,
            separator: PrefixSep::new('.').unwrap(),
            ..config()
        },
        StaticKeys::random(),
        vec![],
    )
    .await;
    let mut names = short.names().await;
    names.sort();
    assert_eq!(names, ["a1.t1", "beta.t2"]);
    rig.close().await;
    short.close().await;
}

#[tokio::test]
async fn filter_chain_order_is_identical_for_list_and_call() {
    let mut s = spec(
        "srv",
        vec![vec![
            tool("a", "up a"),
            tool("b", "up b"),
            tool("c", "up c"),
            tool("d", "up d"),
            tool("e", "up e"),
            tool("f", "up f"),
        ]],
    );
    s.filter = ServerFilter {
        allowed_tools: ["a", "b", "c", "d", "e"].map(str::to_owned).to_vec(),
        disallowed_tools: vec!["b".to_owned()],
        display_names: BTreeMap::from([("a".to_owned(), "alpha_tool".to_owned())]),
        descriptions: BTreeMap::from([("e".to_owned(), "override".to_owned())]),
        ..ServerFilter::default()
    };
    let mut rig = Rig::new("catalog_chain", vec![s]).await;
    rig.pin(
        "srv",
        &[
            tool("a", "pinned a"),
            tool("d", "pinned d"),
            tool("e", "pinned e"),
        ],
    )
    .await;
    *rig.hooks.0.version.lock().unwrap() = Some(1);
    rig.hooks.0.block.lock().unwrap().insert("d".to_owned());
    let server = rig.id("srv");
    rig.principal
        .access
        .tool_block
        .insert((server, "c".to_owned()));

    let page = rig
        .svc
        .list_tools(&rig.principal, &RouteScope::Aggregate, None)
        .await
        .unwrap();
    let listed: BTreeMap<String, Option<String>> = page
        .items
        .iter()
        .map(|t| (t.name.clone(), t.description.clone()))
        .collect();
    assert_eq!(
        listed,
        BTreeMap::from([
            ("srv-alpha_tool".to_owned(), Some("pinned a".to_owned())),
            ("srv-e".to_owned(), Some("override".to_owned())),
        ])
    );

    for upstream in ["a", "b", "c", "d", "e", "f", "alpha_tool"] {
        let external = format!("srv-{upstream}");
        let resolved = rig
            .svc
            .resolve_tool(&rig.principal, &RouteScope::Aggregate, &external)
            .await;
        assert_eq!(
            resolved.is_ok(),
            listed.contains_key(&external),
            "list and call disagree on {external}"
        );
    }
    let resolved = rig
        .svc
        .resolve_tool(&rig.principal, &RouteScope::Aggregate, "srv-alpha_tool")
        .await
        .unwrap();
    assert_eq!(resolved.tool.original_name, "a");
    assert_eq!(resolved.server, server);
    rig.close().await;
}

#[tokio::test]
async fn per_user_credential_catalogs_are_cached_per_user() {
    let mut s = spec("srv", vec![tools(&["shared"])]);
    s.mode = Mode::PerUser;
    let (alice, bob) = (UserId::new(Ulid::new()), UserId::new(Ulid::new()));
    s.script.user_pages = HashMap::from([
        (alice.to_string(), vec![tools(&["alice_only"])]),
        (bob.to_string(), vec![tools(&["bob_only"])]),
    ]);
    let rig = Rig::new("catalog_per_user", vec![s]).await;
    let (a, b) = (rig.user(alice), rig.user(bob));
    for _ in 0..2 {
        let page = rig
            .svc
            .list_tools(&a, &RouteScope::Aggregate, None)
            .await
            .unwrap();
        assert_eq!(
            page.items
                .iter()
                .map(|t| t.name.as_str())
                .collect::<Vec<_>>(),
            ["srv-alice_only"]
        );
        let page = rig
            .svc
            .list_tools(&b, &RouteScope::Aggregate, None)
            .await
            .unwrap();
        assert_eq!(
            page.items
                .iter()
                .map(|t| t.name.as_str())
                .collect::<Vec<_>>(),
            ["srv-bob_only"]
        );
    }
    assert_eq!(rig.fake.connects("srv"), 2);
    rig.close().await;
}

#[tokio::test]
async fn a_listing_connects_for_the_calling_user_and_session() {
    let rig = Rig::new(
        "catalog_caller_scope",
        vec![spec("srv", vec![tools(&["x"])])],
    )
    .await;
    let alice = UserId::new(Ulid::new());
    let mut principal = rig.user(alice);
    principal.headers.insert(
        http::HeaderName::from_static("mcp-session-id"),
        http::HeaderValue::from_static("sess-4"),
    );
    rig.svc
        .list_tools(&principal, &RouteScope::Aggregate, None)
        .await
        .unwrap();
    assert_eq!(
        *rig.fake.seen_callers.lock().unwrap(),
        [(Some(alice), Some("sess-4".to_owned()))]
    );
}

#[tokio::test]
async fn list_changed_evicts_the_cache() {
    let rig = Rig::new(
        "catalog_list_changed",
        vec![spec("srv", vec![tools(&["one"])])],
    )
    .await;
    assert_eq!(rig.names().await, ["srv-one"]);
    assert_eq!(rig.names().await, ["srv-one"]);
    assert_eq!(rig.fake.connects("srv"), 1);
    rig.fake
        .edit("srv", |s| s.pages = vec![tools(&["one", "two"])]);
    assert_eq!(rig.names().await, ["srv-one"], "still cached");
    rig.svc.list_changed(rig.id("srv"));
    assert_eq!(rig.names().await, ["srv-one", "srv-two"]);
    assert_eq!(rig.fake.connects("srv"), 2);
    rig.close().await;
}

#[tokio::test]
async fn page_cap_and_repeated_cursor_fail_loudly() {
    let mut looping = spec("loop", vec![tools(&["x"])]);
    looping.script.repeat_cursor = true;
    let mut endless = spec("endless", vec![]);
    endless.script.endless = true;
    let good = spec("good", vec![tools(&["ok"])]);
    let rig = Rig::with(
        "catalog_page_cap",
        vec![looping, endless, good],
        CatalogConfig {
            page_cap: PageCap(3),
            ..config()
        },
        StaticKeys::random(),
        vec![],
    )
    .await;
    let page = rig
        .svc
        .list_tools(&rig.principal, &RouteScope::Aggregate, None)
        .await
        .unwrap();
    assert_eq!(page.items.len(), 1);
    assert_eq!(
        outcome_names(&page.outcomes),
        BTreeMap::from([
            ("loop", ServerOutcome::UpstreamError),
            ("endless", ServerOutcome::UpstreamError),
            ("good", ServerOutcome::Ok { tool_count: 1 }),
        ])
    );
    for name in ["loop", "endless"] {
        let error = rig
            .svc
            .list_tools(&rig.principal, &RouteScope::Server(name.to_owned()), None)
            .await
            .unwrap_err();
        assert!(
            matches!(error, CatalogError::AllServersFailed { .. }),
            "{name}"
        );
    }
    rig.close().await;
}

fn page_names(page: &litellm_app::mcp::catalog::ToolPage) -> Vec<&str> {
    page.items.iter().map(|t| t.name.as_str()).collect()
}

#[tokio::test]
async fn upstream_page_boundaries_are_kept_and_a_changed_catalog_is_refused() {
    let rig = Rig::new(
        "catalog_boundaries",
        vec![spec(
            "srv",
            vec![tools(&["a", "b"]), tools(&["c"]), tools(&["d", "e"])],
        )],
    )
    .await;
    let scope = RouteScope::Aggregate;
    let first = rig
        .svc
        .list_tools(&rig.principal, &scope, None)
        .await
        .unwrap();
    assert_eq!(page_names(&first), ["srv-a", "srv-b"]);
    let second = rig
        .svc
        .list_tools(&rig.principal, &scope, first.next_cursor.as_deref())
        .await
        .unwrap();
    assert_eq!(page_names(&second), ["srv-c"]);
    let third = rig
        .svc
        .list_tools(&rig.principal, &scope, second.next_cursor.as_deref())
        .await
        .unwrap();
    assert_eq!(page_names(&third), ["srv-d", "srv-e"]);
    assert_eq!(third.next_cursor, None);

    rig.fake.edit("srv", |s| {
        s.pages = vec![tools(&["a", "b"]), tools(&["c", "x"]), tools(&["d", "e"])]
    });
    rig.svc.list_changed(rig.id("srv"));
    let error = rig
        .svc
        .list_tools(&rig.principal, &scope, first.next_cursor.as_deref())
        .await
        .unwrap_err();
    assert_eq!(error, CatalogError::CatalogChanged);
    rig.close().await;
}

#[tokio::test]
async fn a_server_that_hides_every_tool_of_a_page_does_not_end_the_listing() {
    let mut blocked = spec("srv", vec![tools(&["hide1", "hide2"]), tools(&["show"])]);
    blocked.filter.disallowed_tools = vec!["hide1".to_owned(), "hide2".to_owned()];
    let rig = Rig::new("catalog_empty_page", vec![blocked]).await;
    let page = rig
        .svc
        .list_tools(&rig.principal, &RouteScope::Aggregate, None)
        .await
        .unwrap();
    assert_eq!(page_names(&page), ["srv-show"]);
    assert_eq!(page.next_cursor, None);
    rig.close().await;
}

#[tokio::test]
async fn cursor_is_encrypted_expires_in_10_minutes_and_is_not_extended_by_next_page() {
    let rig = Rig::new(
        "catalog_cursor_ttl",
        vec![spec(
            "srv",
            vec![tools(&["a"]), tools(&["b"]), tools(&["c"])],
        )],
    )
    .await;
    let scope = RouteScope::Aggregate;
    let first = rig
        .svc
        .list_tools(&rig.principal, &scope, None)
        .await
        .unwrap();
    let cursor = first.next_cursor.clone().unwrap();
    assert!(!cursor.contains(&rig.id("srv").to_string()));
    assert!(!cursor.contains("srv"));
    assert!(
        cursor
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    );

    let again = rig
        .svc
        .list_tools(&rig.principal, &scope, None)
        .await
        .unwrap();
    assert_ne!(
        again.next_cursor.as_deref(),
        Some(cursor.as_str()),
        "a fresh nonce per seal"
    );

    let other_key = Rig::with(
        "catalog_cursor_other_key",
        vec![spec("srv", vec![tools(&["a"]), tools(&["b"])])],
        config(),
        StaticKeys::random(),
        vec![],
    )
    .await;
    assert_eq!(
        other_key
            .svc
            .list_tools(&other_key.principal, &scope, Some(&cursor))
            .await
            .unwrap_err(),
        CatalogError::InvalidCursor
    );
    other_key.close().await;

    let mut forged = cursor.clone().into_bytes();
    let last = forged.len() - 1;
    forged[last] = if forged[last] == b'A' { b'B' } else { b'A' };
    assert_eq!(
        rig.svc
            .list_tools(
                &rig.principal,
                &scope,
                Some(&String::from_utf8(forged).unwrap())
            )
            .await
            .unwrap_err(),
        CatalogError::InvalidCursor
    );

    rig.clock.advance(Duration::from_secs(9 * 60));
    let second = rig
        .svc
        .list_tools(&rig.principal, &scope, Some(&cursor))
        .await
        .unwrap();
    assert_eq!(page_names(&second), ["srv-b"]);
    rig.clock.advance(Duration::from_secs(2 * 60));
    let error = rig
        .svc
        .list_tools(&rig.principal, &scope, second.next_cursor.as_deref())
        .await
        .unwrap_err();
    assert_eq!(error, CatalogError::Cursor(CursorInvalid::Expired));
    rig.close().await;
}

#[tokio::test]
async fn cursor_from_other_principal_or_scope_is_rejected() {
    let rig = Rig::new(
        "catalog_cursor_binding",
        vec![
            spec("srv", vec![tools(&["a"]), tools(&["b"])]),
            spec("other", vec![tools(&["z"])]),
        ],
    )
    .await;
    let scope = RouteScope::Aggregate;
    let first = rig
        .svc
        .list_tools(&rig.principal, &scope, None)
        .await
        .unwrap();
    let cursor = first.next_cursor.unwrap();
    let stranger = rig.user(UserId::new(Ulid::new()));
    assert_eq!(
        rig.svc
            .list_tools(&stranger, &scope, Some(&cursor))
            .await
            .unwrap_err(),
        CatalogError::Cursor(CursorInvalid::Principal)
    );
    assert_eq!(
        rig.svc
            .list_tools(
                &rig.principal,
                &RouteScope::Server("srv".to_owned()),
                Some(&cursor)
            )
            .await
            .unwrap_err(),
        CatalogError::Cursor(CursorInvalid::Scope)
    );
    assert_eq!(
        rig.svc
            .list_prompts(&rig.principal, &scope, Some(&cursor))
            .await
            .unwrap_err(),
        CatalogError::Cursor(CursorInvalid::Scope)
    );
    rig.close().await;
}

#[tokio::test]
async fn partial_failure_keeps_successes_and_reports_outcomes() {
    let ok = spec("ok", vec![tools(&["a", "b"])]);
    let mut timeout = spec("timeout", vec![]);
    timeout.script.connect_error = Some(ConnectError::Timeout);
    let mut unreachable = spec("unreachable", vec![]);
    unreachable.script.connect_error = Some(ConnectError::Unavailable);
    let mut rpc = spec("rpc", vec![]);
    rpc.script.list_error = Some(UpstreamError::Rpc {
        code: -32000,
        message: "boom".to_owned(),
        data: None,
    });
    let mut auth = spec("auth", vec![]);
    auth.mode = Mode::AuthRequired;
    let mut internal = spec("internal", vec![]);
    internal.mode = Mode::Internal;
    let mut slow = spec("slow", vec![tools(&["s"])]);
    slow.script.delay = Duration::from_secs(2);
    slow.timeout = Duration::from_millis(100);
    let rig = Rig::new(
        "catalog_outcomes",
        vec![ok, timeout, unreachable, rpc, auth, internal, slow],
    )
    .await;
    let page = rig
        .svc
        .list_tools(&rig.principal, &RouteScope::Aggregate, None)
        .await
        .unwrap();
    assert_eq!(page_names(&page), ["ok-a", "ok-b"]);
    assert_eq!(
        outcome_names(&page.outcomes),
        BTreeMap::from([
            ("ok", ServerOutcome::Ok { tool_count: 2 }),
            ("timeout", ServerOutcome::Timeout),
            ("unreachable", ServerOutcome::Unreachable),
            ("rpc", ServerOutcome::UpstreamError),
            ("auth", ServerOutcome::AuthRequired),
            ("internal", ServerOutcome::Internal),
            ("slow", ServerOutcome::Timeout),
        ])
    );
    assert_eq!(
        page.meta()["litellm.ai/server_outcomes"]["ok"],
        json!({"status": "ok", "tool_count": 2})
    );

    let error = rig
        .svc
        .list_tools(&rig.principal, &RouteScope::Server("auth".to_owned()), None)
        .await
        .unwrap_err();
    assert!(matches!(error, CatalogError::AllServersFailed { .. }));
    rig.close().await;
}

#[tokio::test]
async fn outcomes_carry_no_url_or_body() {
    let mut leaky = spec("leaky", vec![]);
    leaky.script.list_error = Some(UpstreamError::Rpc {
        code: 500,
        message: "secret-body at https://internal.example/path".to_owned(),
        data: Some(json!({"token": "secret-token"})),
    });
    let mut refused = spec("refused", vec![]);
    refused.script.connect_error = Some(ConnectError::Protocol(
        "https://10.0.0.7/mcp said secret-body".to_owned(),
    ));
    let ok = spec("ok", vec![tools(&["a"])]);
    let rig = Rig::new("catalog_no_leak", vec![leaky, refused, ok]).await;
    let page = rig
        .svc
        .list_tools(&rig.principal, &RouteScope::Aggregate, None)
        .await
        .unwrap();
    let rendered = format!("{:?} {}", page.outcomes, page.meta());
    for needle in [
        "secret-body",
        "internal.example",
        "10.0.0.7",
        "secret-token",
    ] {
        assert!(!rendered.contains(needle), "{needle} leaked: {rendered}");
    }
    let error = rig
        .svc
        .list_tools(
            &rig.principal,
            &RouteScope::Server("leaky".to_owned()),
            None,
        )
        .await
        .unwrap_err();
    let rendered = format!("{error:?} {error}");
    for needle in ["secret-body", "internal.example", "secret-token"] {
        assert!(!rendered.contains(needle), "{needle} leaked: {rendered}");
    }
    rig.close().await;
}

#[tokio::test]
async fn incomplete_catalog_does_not_create_bare_name_routes() {
    let mut down = spec("down", vec![]);
    down.script.connect_error = Some(ConnectError::Unavailable);
    let rig = Rig::new(
        "catalog_bare",
        vec![spec("up", vec![tools(&["echo"])]), down],
    )
    .await;
    let aggregate = RouteScope::Aggregate;
    assert_eq!(rig.names().await, ["up-echo"]);
    assert_eq!(
        rig.svc
            .resolve_tool(&rig.principal, &aggregate, "echo")
            .await
            .unwrap_err(),
        ResolveError::UnknownTool
    );
    assert_eq!(
        rig.svc
            .resolve(&rig.principal, &aggregate, "echo")
            .unwrap_err(),
        ResolveError::UnknownTool
    );
    let single = RouteScope::Server("up".to_owned());
    let bare = rig
        .svc
        .resolve_tool(&rig.principal, &single, "echo")
        .await
        .unwrap();
    assert_eq!(bare.tool.original_name, "echo");
    let prefixed = rig.svc.resolve(&rig.principal, &single, "up-echo").unwrap();
    assert_eq!(prefixed.original, "echo");
    rig.close().await;
}

#[tokio::test]
async fn pin_serves_only_pinned_and_alerts_once_per_drift_signature() {
    let rig = Rig::new(
        "catalog_pin",
        vec![spec(
            "srv",
            vec![vec![tool("a", "new a"), tool("c", "up c")]],
        )],
    )
    .await;
    rig.pin("srv", &[tool("a", "old a"), tool("b", "old b")])
        .await;
    let page = rig
        .svc
        .list_tools(&rig.principal, &RouteScope::Aggregate, None)
        .await
        .unwrap();
    assert_eq!(page_names(&page), ["srv-a"]);
    assert_eq!(page.items[0].description.as_deref(), Some("old a"));
    for _ in 0..3 {
        rig.svc.list_changed(rig.id("srv"));
        rig.names().await;
    }
    assert_eq!(rig.alerts("mcp_pinned_tools_changed").await, 1);

    rig.fake.edit("srv", |s| {
        s.pages = vec![vec![tool("a", "new a"), tool("d", "up d")]]
    });
    for _ in 0..2 {
        rig.svc.list_changed(rig.id("srv"));
        assert_eq!(rig.names().await, ["srv-a"]);
    }
    assert_eq!(rig.alerts("mcp_pinned_tools_changed").await, 2);

    rig.fake.edit("srv", |s| {
        s.pages = vec![vec![tool("a", "old a"), tool("b", "old b")]]
    });
    rig.svc.list_changed(rig.id("srv"));
    assert_eq!(rig.names().await, ["srv-a", "srv-b"]);
    assert_eq!(
        rig.alerts("mcp_pinned_tools_changed").await,
        2,
        "no drift, no alert"
    );
    rig.close().await;
}

#[tokio::test]
async fn description_scan_hides_blocked_tools_and_alerts_once() {
    let names: Vec<String> = (0..20).map(|i| format!("t{i:02}")).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let rig = Rig::new("catalog_scan", vec![spec("srv", vec![tools(&refs)])]).await;
    *rig.hooks.0.version.lock().unwrap() = Some(1);
    rig.hooks.0.block.lock().unwrap().insert("t03".to_owned());
    rig.hooks
        .0
        .redact
        .lock()
        .unwrap()
        .insert("t04".to_owned(), "[redacted]".to_owned());
    let page = rig
        .svc
        .list_tools(&rig.principal, &RouteScope::Aggregate, None)
        .await
        .unwrap();
    assert_eq!(page.items.len(), 19);
    assert!(page.items.iter().all(|t| t.name != "srv-t03"));
    let redacted = page.items.iter().find(|t| t.name == "srv-t04").unwrap();
    assert_eq!(redacted.description.as_deref(), Some("[redacted]"));
    let sizes: Vec<usize> = rig
        .hooks
        .0
        .batches
        .lock()
        .unwrap()
        .iter()
        .map(Vec::len)
        .collect();
    assert_eq!(sizes, [8, 8, 4]);

    for _ in 0..3 {
        rig.svc.list_changed(rig.id("srv"));
        assert_eq!(rig.names().await.len(), 19);
    }
    assert_eq!(
        rig.hooks.0.batches.lock().unwrap().len(),
        3,
        "the scan result is cached"
    );
    assert_eq!(rig.alerts("mcp_tool_description_blocked").await, 1);

    *rig.hooks.0.version.lock().unwrap() = Some(2);
    rig.hooks.0.block.lock().unwrap().insert("t05".to_owned());
    rig.svc.list_changed(rig.id("srv"));
    assert_eq!(rig.names().await.len(), 18);
    assert_eq!(
        rig.hooks.0.batches.lock().unwrap().len(),
        6,
        "a new guardrail version rescans"
    );
    assert_eq!(rig.alerts("mcp_tool_description_blocked").await, 2);
    rig.close().await;
}

#[tokio::test]
async fn description_override_applies_after_scan() {
    let mut s = spec("srv", vec![tools(&["x", "y"])]);
    s.filter.descriptions = BTreeMap::from([("x".to_owned(), "custom".to_owned())]);
    s.filter.display_names = BTreeMap::from([("y".to_owned(), "renamed".to_owned())]);
    let rig = Rig::new("catalog_override", vec![s]).await;
    *rig.hooks.0.version.lock().unwrap() = Some(1);
    rig.hooks
        .0
        .redact
        .lock()
        .unwrap()
        .insert("x".to_owned(), "[redacted]".to_owned());
    rig.hooks.0.block.lock().unwrap().insert("y".to_owned());
    let page = rig
        .svc
        .list_tools(&rig.principal, &RouteScope::Aggregate, None)
        .await
        .unwrap();
    assert_eq!(page_names(&page), ["srv-x"]);
    assert_eq!(page.items[0].description.as_deref(), Some("custom"));
    let seen = rig.hooks.0.seen_descriptions.lock().unwrap().clone();
    assert!(
        seen.contains(&"up x".to_owned()),
        "the scan reads the upstream text: {seen:?}"
    );
    assert!(!seen.contains(&"custom".to_owned()));
    rig.close().await;
}

#[tokio::test]
async fn missing_user_variable_marks_server_auth_required_without_sending_literal_placeholder() {
    let mut needs = spec("needs", vec![tools(&["a"])]);
    needs.mode = Mode::AuthRequired;
    let ok = spec("ok", vec![tools(&["b"])]);
    let rig = Rig::new("catalog_auth_required", vec![needs, ok]).await;
    let page = rig
        .svc
        .list_tools(&rig.principal, &RouteScope::Aggregate, None)
        .await
        .unwrap();
    assert_eq!(page_names(&page), ["ok-b"]);
    assert_eq!(page.outcomes["needs"], ServerOutcome::AuthRequired);
    assert_eq!(rig.fake.connects("needs"), 0);
    let seen = rig.fake.seen_headers.lock().unwrap().clone();
    assert!(
        seen.iter()
            .flat_map(|(_, headers)| headers)
            .all(|(_, value)| !value.contains("{{")),
        "{seen:?}"
    );
    rig.close().await;
}

#[tokio::test]
async fn mcp_tools_upsert_happens_on_refresh_not_on_list() {
    let rig = Rig::new(
        "catalog_upsert",
        vec![spec("srv", vec![tools(&["a", "b"])])],
    )
    .await;
    assert!(rig.recorded_tools("srv").await.is_empty());
    for _ in 0..3 {
        rig.names().await;
    }
    assert_eq!(rig.record_calls.load(Ordering::SeqCst), 1);
    assert_eq!(rig.recorded_tools("srv").await, ["a", "b"]);

    rig.svc.list_changed(rig.id("srv"));
    rig.names().await;
    assert_eq!(
        rig.record_calls.load(Ordering::SeqCst),
        1,
        "unchanged catalog is not rewritten"
    );

    rig.fake
        .edit("srv", |s| s.pages = vec![tools(&["a", "b", "c"])]);
    rig.svc.list_changed(rig.id("srv"));
    rig.names().await;
    assert_eq!(rig.record_calls.load(Ordering::SeqCst), 2);
    assert_eq!(rig.recorded_tools("srv").await, ["a", "b", "c"]);
    rig.close().await;
}

#[tokio::test]
async fn prompts_resources_and_templates_get_prefixed_names_and_keep_their_uris() {
    let mut s = spec("srv", vec![]);
    s.script.prompts = vec![
        vec![json!({"name": "greet"})],
        vec![json!({"name": "bye"}), json!({"noname": 1})],
    ];
    s.script.resources = vec![vec![json!({"name": "doc", "uri": "file:///a.txt"})]];
    s.script.templates = vec![vec![json!({"name": "tpl", "uriTemplate": "file:///{p}"})]];
    let mut no_prompts = spec("quiet", vec![]);
    no_prompts.prompts_enabled = false;
    no_prompts.script.prompts = vec![vec![json!({"name": "hidden"})]];
    let rig = Rig::new("catalog_items", vec![s, no_prompts]).await;
    let scope = RouteScope::Aggregate;
    let names = |page: &litellm_app::mcp::catalog::ItemPage| -> Vec<String> {
        page.items
            .iter()
            .map(|i| i["name"].as_str().unwrap().to_owned())
            .collect()
    };
    let first = rig
        .svc
        .list_prompts(&rig.principal, &scope, None)
        .await
        .unwrap();
    assert_eq!(names(&first), ["srv-greet"]);
    let second = rig
        .svc
        .list_prompts(&rig.principal, &scope, first.next_cursor.as_deref())
        .await
        .unwrap();
    assert_eq!(names(&second), ["srv-bye"]);
    assert!(!first.outcomes.contains_key("quiet"));

    let resources = rig
        .svc
        .list_resources(&rig.principal, &scope, None)
        .await
        .unwrap();
    assert_eq!(names(&resources), ["srv-doc"]);
    assert_eq!(resources.items[0]["uri"], "file:///a.txt");
    let templates = rig
        .svc
        .list_resource_templates(&rig.principal, &scope, None)
        .await
        .unwrap();
    assert_eq!(names(&templates), ["srv-tpl"]);
    assert_eq!(templates.items[0]["uriTemplate"], "file:///{p}");
    rig.close().await;
}

#[tokio::test]
async fn toolset_scope_needs_its_grant_and_narrows_to_its_tools() {
    let rig = Rig::with(
        "catalog_toolset",
        vec![
            spec("one", vec![tools(&["a", "b"])]),
            spec("two", vec![tools(&["c"])]),
        ],
        config(),
        StaticKeys::random(),
        vec![("set", vec![("one", "b"), ("two", "c")])],
    )
    .await;
    let scope = RouteScope::Toolset("set".to_owned());
    let mut listed = rig.all_names(&scope).await;
    listed.sort();
    assert_eq!(listed, ["one-b", "two-c"]);

    let ungranted = McpPrincipal {
        access: Effective {
            toolsets: None,
            ..rig.principal.access.clone()
        },
        ..rig.principal.clone()
    };
    assert_eq!(
        rig.svc
            .list_tools(&ungranted, &scope, None)
            .await
            .unwrap_err(),
        CatalogError::UnknownScope
    );
    assert_eq!(
        rig.svc
            .list_tools(
                &rig.principal,
                &RouteScope::Toolset("missing".to_owned()),
                None
            )
            .await
            .unwrap_err(),
        CatalogError::UnknownScope
    );
    rig.close().await;
}

#[tokio::test]
async fn servers_outside_the_grant_are_not_listed_or_resolved() {
    let mut rig = Rig::new(
        "catalog_grant",
        vec![
            spec("granted", vec![tools(&["a"])]),
            spec("denied", vec![tools(&["b"])]),
        ],
    )
    .await;
    let denied = rig.id("denied");
    rig.principal.access.servers.remove(&denied);
    assert_eq!(rig.names().await, ["granted-a"]);
    assert_eq!(rig.fake.connects("denied"), 0);
    assert_eq!(
        rig.svc
            .resolve_tool(&rig.principal, &RouteScope::Aggregate, "denied-b")
            .await
            .unwrap_err(),
        ResolveError::UnknownTool
    );
    assert_eq!(
        rig.svc
            .list_tools(
                &rig.principal,
                &RouteScope::Server("denied".to_owned()),
                None
            )
            .await
            .unwrap_err(),
        CatalogError::UnknownScope
    );
    assert_eq!(rig.fake.total_connects(), 1);
    rig.close().await;
}

/// The tool source of the semantic filter over the real authorizer, catalog service and a PG
/// database: only tools of servers the caller's own access reaches are candidates.
#[tokio::test]
async fn semantic_filter_tool_source_only_names_tools_the_caller_reaches() {
    use litellm_app::guardrails::binder::BoundGuardrails;
    use litellm_app::inference::{AttachedCall, RequestEdge};
    use litellm_app::mcp::authz::{ManagementMode, McpAuthorizer, McpAuthzConfig};
    use litellm_app::mcp::semantic_filter::{CatalogToolSource, McpToolSource};
    use litellm_domain::controls::RequestControls;
    use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
    use litellm_domain::ids::{CatalogVersionId, ModelGroupId, OrgId, TeamId};
    use litellm_domain::mcp::exposure::ClientAllowlist;
    use litellm_ports::config::{Grantee, McpGrantRow, McpGrantTarget};

    let db = TestDb::fresh("catalog_filter_source").unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-catalog-filter".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let repo = McpRepo::new(&pools);
    let fake = Arc::new(Fake::default());
    let mut world = World::new();
    let other_org = OrgId::new(Ulid::new());
    // (name, visibility, owner, granted to the caller's team)
    let servers = [
        ("reach", Visibility::Granted, None, true),
        ("open", Visibility::AllKeys, None, false),
        ("hidden", Visibility::Granted, None, false),
        ("foreign", Visibility::Granted, Some(other_org), true),
    ];
    let mut rows = Vec::new();
    let mut grants = Vec::new();
    for (name, visibility, owner, granted) in servers {
        let id = McpServerId::new(Ulid::new());
        let mut server_def = def(name, &spec(name, vec![]));
        server_def.visibility = visibility;
        server_def.owner_org = owner;
        if owner.is_none() {
            repo.insert_server(id, &server_def, litellm_domain::money::Money::ZERO, None)
                .await
                .unwrap();
        }
        fake.set(
            name,
            Script {
                pages: vec![tools(&["t"])],
                ..Script::default()
            },
        );
        if granted {
            grants.push(McpGrantRow {
                id: litellm_domain::ids::GrantId::new(Ulid::new()),
                target: McpGrantTarget::Server(id),
                grantee: Grantee::Team(world.team),
            });
        }
        rows.push(McpServerRow {
            id,
            def: server_def,
            credential_id: None,
            variables_credential_id: None,
            oauth_client: None,
            variables: Vec::new(),
            allow_caller_credential_override: false,
            filter: ServerFilter::default(),
            prompts_enabled: true,
            resources_enabled: true,
            timeout: Duration::from_secs(5),
            rpm: None,
            max_concurrent_requests: None,
            version: 1,
            default_price: Some(litellm_domain::money::Money::ZERO),
            features: Default::default(),
        });
    }
    world.mcp_global.servers = rows;
    world.mcp_org.grants = grants;
    let handle = world.publish().await;
    let catalog = Arc::new(CatalogService::new(
        handle.clone(),
        Arc::new(FakeConnector(Arc::clone(&fake))),
        FakeCreds::default(),
        StaticKeys::random(),
        ScanHooks::default(),
        CountingRepo {
            inner: Arc::new(McpRepo::new(&pools)),
            record_calls: Arc::new(AtomicUsize::new(0)),
        },
        Arc::new(ManualClock(AtomicI64::new(1_700_000_000_000))),
        Arc::new(UlidGen),
        config(),
    ));
    let authorizer = Arc::new(McpAuthorizer::new(
        handle.clone(),
        McpRepo::new(&pools),
        McpAuthzConfig {
            internal_cidrs: Vec::new(),
            allowlist: ClientAllowlist::default(),
            client_header: http::HeaderName::from_static("x-mcp-client-id"),
            management_mode: ManagementMode::Restricted,
        },
    ));
    let source = CatalogToolSource::new(catalog, authorizer);

    let function = |name: &str| json!({ "type": "function", "function": { "name": name } });
    let request = json!({ "tools": [] });
    let request_tools = vec![
        function("native_clock"),
        function("reach-t"),
        function("open-t"),
        function("hidden-t"),
        function("foreign-t"),
    ];
    let edge = RequestEdge {
        ctx: litellm_app::auth::RequestContext {
            peer: [203, 0, 113, 9].into(),
            client_ip: [203, 0, 113, 9].into(),
            method: "POST".to_owned(),
            route: "/v1/chat/completions".to_owned(),
            trusted_peer: false,
            identity_headers: BTreeMap::new(),
            webhook_headers: BTreeMap::new(),
        },
        headers: Vec::new(),
    };
    let snapshot = handle.load();
    let (guardrails, controls, cancel) = (
        BoundGuardrails::none(),
        RequestControls::default(),
        CancellationToken::new(),
    );
    let names_for = |principal: Principal| {
        let (request, request_tools, edge, snapshot) = (&request, &request_tools, &edge, &snapshot);
        let (guardrails, controls, cancel, source) = (&guardrails, &controls, &cancel, &source);
        async move {
            let call = AttachedCall {
                principal: &principal,
                group: ModelGroupId::new(Ulid::new()),
                request,
                guardrails,
                controls,
                edge: Some(edge),
                cancel,
                deadline: std::time::Instant::now() + Duration::from_secs(60),
                snapshot,
                price: PriceVersion {
                    catalog: CatalogVersionId::new(Ulid::new()),
                    overrides: OverridesRevision(0),
                },
                priced_at: Timestamp::UNIX_EPOCH,
                max_output: 0,
                carried: &[],
            };
            source
                .candidates(&call, request_tools)
                .await
                .into_iter()
                .map(|candidate| (candidate.index, candidate.name))
                .collect::<Vec<_>>()
        }
    };

    let member = Principal {
        key: Some(litellm_domain::ids::ApiKeyId::new(Ulid::new())),
        ..world.principal()
    };
    assert_eq!(
        names_for(member.clone()).await,
        vec![(1, "reach-t".to_owned()), (2, "open-t".to_owned())],
        "the team grant contributes `reach`; `hidden` has no grant and the other organization's \
         `foreign` is never visible, though both names are in the request"
    );
    let outsider = Principal {
        team: TeamId::new(Ulid::new()),
        ..member
    };
    assert_eq!(
        names_for(outsider).await,
        vec![(2, "open-t".to_owned())],
        "another team has no grant on `reach`"
    );
    pool.close().await;
    pools.close().await.unwrap();
}
