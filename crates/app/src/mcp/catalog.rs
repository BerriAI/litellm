//! The aggregated MCP catalog (design §8.10.6): tools, prompts, resources and resource
//! templates of every server in a route scope, filtered for the caller, named with the server
//! prefix and paged along the upstream page boundaries.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use aes_gcm::aead::rand_core::RngCore;
use aes_gcm::aead::{Aead, KeyInit, OsRng, Payload};
use aes_gcm::{Aes256Gcm, Key, Nonce};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use futures_util::future::join_all;
use jiff::Timestamp;
use litellm_domain::ids::{McpServerId, McpToolId, OrgId, UserId};
use litellm_domain::mcp::continuation::check_token_len;
use litellm_domain::mcp::cursor::{CursorBody, CursorExpect, CursorInvalid, PageCap, check};
use litellm_domain::mcp::filter::{FilterInput, ListedTool, apply};
use litellm_domain::mcp::name::{Decoded, Prefix, PrefixSep, decode, encode, resolve_bare};
use litellm_domain::mcp::outcome::{ServerOutcome, Summary, summarize};
use litellm_domain::mcp::permission::{Effective, toolset_scope};
use litellm_domain::mcp::server::{ApprovalStatus, McpServerDef};
use litellm_domain::mcp::session::RouteScope;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::config::McpServerRow;
use litellm_ports::mcp::{
    CallContext, CallerScope, McpCatalogRepo, ResolvedCredential, UpstreamClient, UpstreamConnector,
};
use litellm_ports::mcp_catalog::ToolPolicy;
use litellm_ports::secrets::{SubkeyPurpose, SubkeySource};
use moka::future::Cache;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio_util::sync::CancellationToken;

use super::discovery::{
    Discovery, Entries, ItemKind, Kind, Loaded, UpstreamPage, outcome_of_connect,
};
use super::{McpCallHooks, McpPrincipal};
use crate::auth::Principal;
use crate::config::{Snapshot, SnapshotHandle};

const CURSOR_AAD: &[u8] = b"litellm-mcp-cursor-v1";
const NONCE_LEN: usize = 12;
const OUTCOMES_META_KEY: &str = "litellm.ai/server_outcomes";

#[derive(Debug, Clone, Copy)]
pub struct CatalogConfig {
    pub separator: PrefixSep,
    pub use_short_prefix: bool,
    pub cache_ttl: Duration,
    pub cache_capacity: u64,
    pub scan_cache_ttl: Duration,
    pub page_cap: PageCap,
    pub cursor_ttl: Duration,
}

/// Whose credential an upstream catalog was fetched with. A catalog fetched with anything that
/// is not the same for every caller of the server must be scoped to the user.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum CredentialScope {
    Shared,
    User(UserId),
    Principal([u8; 32]),
}

#[derive(Debug, Clone)]
pub struct ServerAccess {
    pub scope: CredentialScope,
    pub credential: ResolvedCredential,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessIssue {
    /// The caller has no credential for the server or must set a variable first. Nothing is sent
    /// upstream.
    AuthRequired,
    Internal,
}

/// Resolves the upstream credential a catalog request uses (design §8.10.8 step 7).
pub trait CatalogCredentials: Send + Sync {
    fn resolve(
        &self,
        principal: &McpPrincipal,
        server: &McpServerRow,
    ) -> impl std::future::Future<Output = Result<ServerAccess, AccessIssue>> + Send;
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CatalogError {
    #[error("the route scope does not exist or is not granted")]
    UnknownScope,
    #[error("the cursor is not valid")]
    InvalidCursor,
    #[error(transparent)]
    Cursor(#[from] CursorInvalid),
    #[error("the catalog changed since the cursor was issued")]
    CatalogChanged,
    #[error("every server of the scope failed")]
    AllServersFailed {
        outcomes: BTreeMap<String, ServerOutcome>,
    },
    #[error("the cursor key is unavailable")]
    KeyUnavailable,
    #[error("the tool policy is unavailable")]
    PolicyUnavailable,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ResolveError {
    #[error("unknown tool")]
    UnknownTool,
    #[error("the name matches more than one server")]
    Ambiguous,
    #[error("the server of the tool could not be listed")]
    Unavailable(ServerOutcome),
}

/// One page of an aggregated listing. `outcomes` are keyed by the client visible server prefix.
#[derive(Debug, Clone, PartialEq)]
pub struct CatalogPage<T> {
    pub items: Vec<T>,
    pub next_cursor: Option<String>,
    pub outcomes: BTreeMap<String, ServerOutcome>,
}

impl<T> CatalogPage<T> {
    /// The `_meta` object of the list result.
    pub fn meta(&self) -> Value {
        json!({ OUTCOMES_META_KEY: self.outcomes })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CatalogTool {
    pub server: McpServerId,
    pub name: String,
    pub description: Option<String>,
    pub input_schema: Value,
}

pub type ToolPage = CatalogPage<CatalogTool>;
pub type ItemPage = CatalogPage<Value>;

#[derive(Debug, Clone)]
pub struct ResolvedName {
    pub server: McpServerId,
    pub def: McpServerDef,
    pub original: String,
}

#[derive(Debug, Clone)]
pub struct ResolvedTool {
    pub server: McpServerId,
    pub row: McpServerRow,
    pub tool: ListedTool,
}

struct ServerView<'a> {
    row: &'a McpServerRow,
    prefix: Prefix,
}

struct ScopePlan<'a> {
    servers: Vec<ServerView<'a>>,
    effective: Effective,
}

struct Slot<O> {
    server: McpServerId,
    cursor: Option<String>,
    hash: [u8; 32],
    items: Vec<O>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CatalogKey {
    server: McpServerId,
    version: u64,
    scope: CredentialScope,
    kind: Kind,
}

pub struct CatalogService<K, C, H, R> {
    snapshot: SnapshotHandle,
    connector: Arc<dyn UpstreamConnector>,
    credentials: C,
    subkeys: K,
    discovery: Discovery<H, R>,
    clock: Arc<dyn Clock>,
    ids: Arc<dyn IdGen>,
    config: CatalogConfig,
    cache: Cache<CatalogKey, Arc<Loaded>>,
}

impl<K, C, H, R> std::fmt::Debug for CatalogService<K, C, H, R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CatalogService(..)")
    }
}

fn scope_digest(scope: &RouteScope, kind: Kind) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"litellm-mcp-cursor-scope-v1");
    hasher.update(scope.tag().as_bytes());
    hasher.update([0]);
    hasher.update(kind.name().as_bytes());
    hasher.finalize().into()
}

pub(super) fn names_match(row: &McpServerRow, name: &str) -> bool {
    row.def.alias.as_deref() == Some(name) || row.def.name == name || row.id.to_string() == name
}

fn candidates_of(snapshot: &Snapshot, org: OrgId) -> impl Iterator<Item = &McpServerRow> {
    let owned = snapshot
        .orgs
        .get(&org)
        .map(|config| config.mcp.servers.as_slice())
        .unwrap_or_default();
    owned
        .iter()
        .chain(snapshot.global.mcp.servers.iter())
        .filter(|row| row.def.approval_status == ApprovalStatus::Active)
}

fn rewrite_name(item: &Value, view: &ServerView<'_>, sep: PrefixSep) -> Option<Value> {
    let name = item.get("name")?.as_str()?;
    let mut rewritten = item.clone();
    rewritten.as_object_mut()?.insert(
        "name".to_owned(),
        Value::String(encode(&view.prefix, sep, name).to_string()),
    );
    Some(rewritten)
}

impl<K, C, H, R> CatalogService<K, C, H, R>
where
    K: SubkeySource,
    C: CatalogCredentials,
    H: McpCallHooks,
    R: McpCatalogRepo,
{
    #[allow(
        clippy::too_many_arguments,
        reason = "one constructor wires the service once"
    )]
    pub fn new(
        snapshot: SnapshotHandle,
        connector: Arc<dyn UpstreamConnector>,
        credentials: C,
        subkeys: K,
        hooks: H,
        repo: R,
        clock: Arc<dyn Clock>,
        ids: Arc<dyn IdGen>,
        config: CatalogConfig,
    ) -> CatalogService<K, C, H, R> {
        let discovery = Discovery::new(
            hooks,
            repo,
            Arc::clone(&ids),
            config.page_cap,
            config.scan_cache_ttl,
            config.cache_capacity,
        );
        CatalogService {
            snapshot,
            connector,
            credentials,
            subkeys,
            discovery,
            clock,
            ids,
            config,
            cache: Cache::builder()
                .time_to_live(config.cache_ttl)
                .max_capacity(config.cache_capacity)
                .support_invalidation_closures()
                .build(),
        }
    }

    /// The upstream credential of `row` for `principal`, the same resolution a listing uses.
    pub async fn access(
        &self,
        principal: &McpPrincipal,
        row: &McpServerRow,
    ) -> Result<ServerAccess, AccessIssue> {
        self.credentials.resolve(principal, row).await
    }

    /// A connection to one server for a caller that reaches it (subscriptions and log levels): the
    /// server must be live in the caller's own scope or global, the credential is the one a listing
    /// would use, and the connection is the pool's, so nothing is opened for a server the caller
    /// cannot reach.
    pub async fn upstream_client(
        &self,
        principal: &McpPrincipal,
        server: McpServerId,
    ) -> Option<Arc<dyn UpstreamClient>> {
        if !principal.access.servers.contains(&server) {
            return None;
        }
        let snapshot = self.snapshot.load();
        let own = snapshot
            .orgs
            .get(&principal.principal.org)
            .map(|org| org.mcp.servers.as_slice())
            .unwrap_or_default();
        let row = snapshot
            .global
            .mcp
            .servers
            .iter()
            .chain(own)
            .find(|row| row.id == server)?;
        let access = self.credentials.resolve(principal, row).await.ok()?;
        let cancel = CancellationToken::new();
        let ctx = CallContext {
            request_id: self.ids.ulid().to_string(),
            principal_ref: None,
            deadline: row.timeout,
            cancel,
            caller: principal.caller_scope(),
            server_requests: None,
        };
        tokio::time::timeout(
            row.timeout,
            self.connector
                .connect(&row.def, &access.credential, None, &ctx),
        )
        .await
        .ok()?
        .ok()
    }

    pub fn hooks(&self) -> &H {
        self.discovery.hooks()
    }

    /// The identity `mcp_tools` holds for a tool of a server, `None` when it was never recorded.
    pub async fn tool_id(
        &self,
        server: McpServerId,
        tool_name: &str,
    ) -> Result<Option<McpToolId>, litellm_ports::mcp::CatalogRepoError> {
        self.discovery.tool_id(server, tool_name).await
    }

    /// Drops every cached listing of a server, for each credential scope and kind. Called when an
    /// upstream announces `list_changed` and when an administrator pins or unpins the server.
    pub fn list_changed(&self, server: McpServerId) {
        if let Err(error) = self
            .cache
            .invalidate_entries_if(move |key, _| key.server == server)
        {
            tracing::error!(%error, %server, "mcp_catalog_invalidation_failed");
        }
    }

    pub async fn list_tools(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        cursor: Option<&str>,
    ) -> Result<ToolPage, CatalogError> {
        let denied = self.denied_tools(principal, scope)?;
        self.walk(
            principal,
            scope,
            Kind::Tools,
            cursor,
            |view, loaded, page, effective| {
                self.render_tools(view, loaded, page, effective, &denied)
            },
        )
        .await
    }

    /// The tools the caller's tool policy denies on the servers of `scope` (key override, else team
    /// override, else the tool's own policy). An unreadable policy fails the listing: showing every
    /// tool would show the denied ones.
    fn denied_tools(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
    ) -> Result<BTreeSet<(McpServerId, String)>, CatalogError> {
        let snapshot = self.snapshot.load();
        let plan = self.plan(&snapshot, principal, scope)?;
        let mut denied = BTreeSet::new();
        for view in &plan.servers {
            let (server, owner) = (view.row.id, view.row.def.owner_org);
            for tool in policy_tool_names(&snapshot, owner, &principal.principal, server)? {
                let policy = tool_policy(&snapshot, owner, server, &tool, &principal.principal)
                    .map_err(|_| CatalogError::PolicyUnavailable)?;
                if policy == Some(ToolPolicy::Deny) {
                    denied.insert((server, tool));
                }
            }
        }
        Ok(denied)
    }

    pub async fn list_prompts(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        cursor: Option<&str>,
    ) -> Result<ItemPage, CatalogError> {
        self.list_items(principal, scope, ItemKind::Prompts, cursor)
            .await
    }

    pub async fn list_resources(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        cursor: Option<&str>,
    ) -> Result<ItemPage, CatalogError> {
        self.list_items(principal, scope, ItemKind::Resources, cursor)
            .await
    }

    pub async fn list_resource_templates(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        cursor: Option<&str>,
    ) -> Result<ItemPage, CatalogError> {
        self.list_items(principal, scope, ItemKind::ResourceTemplates, cursor)
            .await
    }

    async fn list_items(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        kind: ItemKind,
        cursor: Option<&str>,
    ) -> Result<ItemPage, CatalogError> {
        let sep = self.config.separator;
        self.walk(
            principal,
            scope,
            Kind::Items(kind),
            cursor,
            |view, _, page, _| match &page.entries {
                Entries::Items(items) => items
                    .iter()
                    .filter_map(|item| rewrite_name(item, view, sep))
                    .collect(),
                Entries::Tools(_) => Vec::new(),
            },
        )
        .await
    }

    /// The server a resource uri belongs to, for the uri of a resource the caller is shown in
    /// `scope`: only servers the caller reaches are looked at, and a uri that no listing shows, that
    /// two servers show, or whose server cannot be read is refused alike, so the answer never says
    /// which servers exist beyond the caller's reach.
    pub async fn resource_server(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        uri: &str,
    ) -> Result<McpServerId, ResourceUriError> {
        let sep = self.config.separator;
        let snapshot = self.snapshot.load();
        let plan = self
            .plan(&snapshot, principal, scope)
            .map_err(|_| ResourceUriError::Refused)?;
        let kind = Kind::Items(ItemKind::Resources);
        let views: Vec<&ServerView<'_>> = plan
            .servers
            .iter()
            .filter(|view| kind.enabled(view.row))
            .collect();
        let loaded = join_all(
            views
                .iter()
                .map(|view| self.loaded(principal, view.row, kind)),
        )
        .await;
        let mut owners = views
            .iter()
            .zip(loaded)
            .filter_map(|(view, result)| Some((view, result.ok()?)))
            .filter(|(view, loaded)| {
                loaded
                    .pages
                    .iter()
                    .filter_map(|page| match &page.entries {
                        Entries::Items(items) => Some(items),
                        Entries::Tools(_) => None,
                    })
                    .flatten()
                    .filter_map(|item| rewrite_name(item, view, sep))
                    .any(|item| item.get("uri").and_then(Value::as_str) == Some(uri))
            })
            .map(|(view, _)| view.row.id);
        match (owners.next(), owners.next()) {
            (Some(server), None) => Ok(server),
            _ => Err(ResourceUriError::Refused),
        }
    }

    /// Decodes a client visible name to its server and the name the server knows, over the
    /// servers the caller can reach in `scope`. Prefixed names win over bare ones.
    pub fn resolve(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        external: &str,
    ) -> Result<ResolvedName, ResolveError> {
        let snapshot = self.snapshot.load();
        let plan = self
            .plan(&snapshot, principal, scope)
            .map_err(|_| ResolveError::UnknownTool)?;
        let candidate = self
            .name_candidates(&plan, external)
            .into_iter()
            .next()
            .ok_or(ResolveError::UnknownTool)?;
        let view = Self::view_of(&plan, &candidate)?;
        Ok(ResolvedName {
            server: view.row.id,
            def: view.row.def.clone(),
            original: candidate.original,
        })
    }

    /// Resolves a tool through the same filter chain as [`Self::list_tools`], so a tool that is
    /// not listed cannot be called.
    pub async fn resolve_tool(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        external: &str,
    ) -> Result<ResolvedTool, ResolveError> {
        let snapshot = self.snapshot.load();
        let plan = self
            .plan(&snapshot, principal, scope)
            .map_err(|_| ResolveError::UnknownTool)?;
        for candidate in self.name_candidates(&plan, external) {
            let view = Self::view_of(&plan, &candidate)?;
            let loaded = self
                .loaded(principal, view.row, Kind::Tools)
                .await
                .map_err(ResolveError::Unavailable)?;
            let upstream = loaded.tools();
            let listed = apply(&FilterInput {
                server: view.row.id,
                config: &view.row.filter,
                principal: &plan.effective,
                pinned: loaded.pin.as_ref(),
                scan: &loaded.scan,
                upstream: &upstream,
            });
            if let Some(tool) = listed
                .into_iter()
                .find(|tool| tool.display_name == candidate.original)
            {
                return Ok(ResolvedTool {
                    server: view.row.id,
                    row: view.row.clone(),
                    tool,
                });
            }
        }
        Err(ResolveError::UnknownTool)
    }

    fn name_candidates<'a>(&self, plan: &'a ScopePlan<'_>, external: &str) -> Vec<Decoded<'a>> {
        let prefixes: Vec<&Prefix> = plan.servers.iter().map(|view| &view.prefix).collect();
        let owned: Vec<Prefix> = prefixes.into_iter().cloned().collect();
        let sep = self.config.separator;
        let prefixed = decode(&owned, sep, external).map(|d| (d.prefix.clone(), d.original));
        let bare = resolve_bare(&owned, external).map(|d| (d.prefix.clone(), d.original));
        prefixed
            .into_iter()
            .chain(bare)
            .filter_map(|(prefix, original)| {
                let view = plan.servers.iter().find(|view| view.prefix == prefix)?;
                Some(Decoded {
                    prefix: &view.prefix,
                    original,
                })
            })
            .collect()
    }

    fn view_of<'p, 'a>(
        plan: &'p ScopePlan<'a>,
        candidate: &Decoded<'_>,
    ) -> Result<&'p ServerView<'a>, ResolveError> {
        let mut matching = plan
            .servers
            .iter()
            .filter(|view| &view.prefix == candidate.prefix);
        match (matching.next(), matching.next()) {
            (Some(view), None) => Ok(view),
            (Some(_), Some(_)) => Err(ResolveError::Ambiguous),
            (None, _) => Err(ResolveError::UnknownTool),
        }
    }

    fn plan<'a>(
        &self,
        snapshot: &'a Snapshot,
        principal: &McpPrincipal,
        scope: &RouteScope,
    ) -> Result<ScopePlan<'a>, CatalogError> {
        let org = principal.principal.org;
        let access = &principal.access;
        let (mut rows, effective): (Vec<&McpServerRow>, Effective) = match scope {
            RouteScope::Aggregate | RouteScope::Proxy => (
                candidates_of(snapshot, org)
                    .filter(|row| access.servers.contains(&row.id))
                    .collect(),
                access.clone(),
            ),
            RouteScope::Server(name) => {
                let row = candidates_of(snapshot, org)
                    .find(|row| names_match(row, name))
                    .filter(|row| access.servers.contains(&row.id))
                    .ok_or(CatalogError::UnknownScope)?;
                (vec![row], access.clone())
            }
            RouteScope::Toolset(name) => {
                let owned = snapshot
                    .orgs
                    .get(&org)
                    .map(|config| config.mcp.toolsets.as_slice())
                    .unwrap_or_default();
                let toolset = owned
                    .iter()
                    .chain(snapshot.global.mcp.toolsets.iter())
                    .find(|toolset| &toolset.name == name)
                    .filter(|toolset| {
                        access
                            .toolsets
                            .as_ref()
                            .is_some_and(|granted| granted.contains(&toolset.id))
                    })
                    .ok_or(CatalogError::UnknownScope)?;
                let narrowed = toolset_scope(access, &toolset.tools);
                (
                    candidates_of(snapshot, org)
                        .filter(|row| narrowed.servers.contains(&row.id))
                        .collect(),
                    narrowed,
                )
            }
        };
        rows.sort_by_key(|row| row.id);
        let servers = rows
            .into_iter()
            .filter_map(|row| {
                let prefix = self.prefix_of(row);
                if prefix.is_none() {
                    tracing::error!(server = %row.id, "mcp_server_prefix_invalid");
                }
                prefix.map(|prefix| ServerView { row, prefix })
            })
            .collect();
        Ok(ScopePlan { servers, effective })
    }

    fn prefix_of(&self, row: &McpServerRow) -> Option<Prefix> {
        let def = &row.def;
        let short = self
            .config
            .use_short_prefix
            .then_some(def.short_prefix.as_deref())
            .flatten();
        Prefix::new(short.or(def.alias.as_deref()).unwrap_or(&def.name))
    }

    fn render_tools(
        &self,
        view: &ServerView<'_>,
        loaded: &Loaded,
        page: &UpstreamPage,
        effective: &Effective,
        denied: &BTreeSet<(McpServerId, String)>,
    ) -> Vec<CatalogTool> {
        let Entries::Tools(upstream) = &page.entries else {
            return Vec::new();
        };
        apply(&FilterInput {
            server: view.row.id,
            config: &view.row.filter,
            principal: effective,
            pinned: loaded.pin.as_ref(),
            scan: &loaded.scan,
            upstream,
        })
        .into_iter()
        .filter(|tool| !denied.contains(&(view.row.id, tool.original_name.clone())))
        .map(|tool| CatalogTool {
            server: view.row.id,
            name: encode(&view.prefix, self.config.separator, &tool.display_name).to_string(),
            description: tool.description,
            input_schema: tool.input_schema,
        })
        .collect()
    }

    async fn walk<O>(
        &self,
        principal: &McpPrincipal,
        scope: &RouteScope,
        kind: Kind,
        cursor: Option<&str>,
        render: impl Fn(&ServerView<'_>, &Loaded, &UpstreamPage, &Effective) -> Vec<O>,
    ) -> Result<CatalogPage<O>, CatalogError> {
        let snapshot = self.snapshot.load();
        let plan = self.plan(&snapshot, principal, scope)?;
        let expect = CursorExpect {
            principal_digest: principal.digest(),
            scope_digest: scope_digest(scope, kind),
        };
        let now = self.clock.now();
        let resume = cursor
            .map(|sealed| self.open_cursor(sealed, &expect, now))
            .transpose()?;
        let in_scope: Vec<&ServerView<'_>> = plan
            .servers
            .iter()
            .filter(|view| kind.enabled(view.row))
            .collect();
        let order: Vec<&ServerView<'_>> = match &resume {
            Some(body) => body
                .server_seq
                .iter()
                .filter_map(|id| in_scope.iter().copied().find(|view| view.row.id == *id))
                .collect(),
            None => in_scope,
        };
        let loaded = join_all(
            order
                .iter()
                .map(|view| self.loaded(principal, view.row, kind)),
        )
        .await;

        let mut outcomes = BTreeMap::new();
        let mut summary = Vec::new();
        let mut slots: Vec<Slot<O>> = Vec::new();
        for (view, result) in order.iter().zip(loaded) {
            let outcome = match result {
                Err(outcome) => outcome,
                Ok(loaded) => {
                    let before = slots.len();
                    slots.extend(loaded.pages.iter().map(|page| Slot {
                        server: view.row.id,
                        cursor: page.cursor.clone(),
                        hash: loaded.hash,
                        items: render(view, &loaded, page, &plan.effective),
                    }));
                    let count: usize = slots.iter().skip(before).map(|s| s.items.len()).sum();
                    ServerOutcome::Ok {
                        tool_count: u32::try_from(count).unwrap_or(u32::MAX),
                    }
                }
            };
            summary.push((view.row.id, outcome));
            outcomes.insert(view.prefix.as_str().to_owned(), outcome);
        }
        if summarize(&summary) == Summary::AllFailed {
            return Err(CatalogError::AllServersFailed { outcomes });
        }

        let start = Self::start_slot(&slots, resume.as_ref())?;
        let chosen = slots
            .iter()
            .enumerate()
            .skip(start)
            .find(|(_, slot)| !slot.items.is_empty())
            .map(|(index, _)| index);
        let items = chosen
            .and_then(|index| slots.get_mut(index))
            .map(|slot| std::mem::take(&mut slot.items))
            .unwrap_or_default();
        let next = chosen
            .map(|index| index + 1)
            .and_then(|index| slots.get(index).map(|next| (index, next)));
        let next_cursor = next
            .map(|(index, next)| {
                let seq = Self::servers_from(&slots, index);
                let upstream_cursor = next.cursor.clone();
                let revision = upstream_cursor.as_ref().map(|_| hex::encode(next.hash));
                let body = match &resume {
                    Some(body) => body.next_page(seq, upstream_cursor, revision),
                    None => CursorBody {
                        principal_digest: expect.principal_digest,
                        scope_digest: expect.scope_digest,
                        server_seq: seq,
                        upstream_cursor,
                        upstream_revision: revision,
                        issued_at: now,
                    },
                };
                self.seal_cursor(&body)
            })
            .transpose()?;
        Ok(CatalogPage {
            items,
            next_cursor,
            outcomes,
        })
    }

    fn start_slot<O>(
        slots: &[Slot<O>],
        resume: Option<&CursorBody>,
    ) -> Result<usize, CatalogError> {
        let Some(body) = resume else {
            return Ok(0);
        };
        let front = body.server_seq.first();
        let found = slots
            .iter()
            .position(|slot| Some(&slot.server) == front && slot.cursor == body.upstream_cursor);
        match (found, &body.upstream_cursor) {
            (Some(index), Some(_)) => {
                let current = slots.get(index).map(|slot| hex::encode(slot.hash));
                if current.as_deref() == body.upstream_revision.as_deref() {
                    Ok(index)
                } else {
                    Err(CatalogError::CatalogChanged)
                }
            }
            (Some(index), None) => Ok(index),
            (None, None) => Ok(0),
            (None, Some(_)) => Err(CatalogError::CatalogChanged),
        }
    }

    fn servers_from<O>(slots: &[Slot<O>], index: usize) -> Vec<McpServerId> {
        slots.iter().skip(index).fold(Vec::new(), |mut seq, slot| {
            if seq.last() != Some(&slot.server) {
                seq.push(slot.server);
            }
            seq
        })
    }

    async fn loaded(
        &self,
        principal: &McpPrincipal,
        row: &McpServerRow,
        kind: Kind,
    ) -> Result<Arc<Loaded>, ServerOutcome> {
        let access =
            self.credentials
                .resolve(principal, row)
                .await
                .map_err(|issue| match issue {
                    AccessIssue::AuthRequired => ServerOutcome::AuthRequired,
                    AccessIssue::Internal => ServerOutcome::Internal,
                })?;
        let key = CatalogKey {
            server: row.id,
            version: row.version,
            scope: access.scope,
            kind,
        };
        self.cache
            .try_get_with(
                key,
                self.fetch(row, kind, access.credential, principal.caller_scope()),
            )
            .await
            .map_err(|outcome| *outcome)
    }

    async fn fetch(
        &self,
        row: &McpServerRow,
        kind: Kind,
        credential: ResolvedCredential,
        caller: CallerScope,
    ) -> Result<Arc<Loaded>, ServerOutcome> {
        let cancel = CancellationToken::new();
        let _cancel_on_drop = cancel.clone().drop_guard();
        let ctx = CallContext {
            request_id: self.ids.ulid().to_string(),
            principal_ref: None,
            deadline: row.timeout,
            cancel: cancel.clone(),
            caller,
            server_requests: None,
        };
        let work = async {
            let client = self
                .connector
                .connect(&row.def, &credential, None, &ctx)
                .await
                .map_err(|error| outcome_of_connect(&error))?;
            self.discovery.load(&client, &cancel, row, kind).await
        };
        tokio::time::timeout(row.timeout, work)
            .await
            .map_err(|_| ServerOutcome::Timeout)?
            .map(Arc::new)
    }

    fn cursor_keys(&self) -> Result<Vec<zeroize::Zeroizing<[u8; 32]>>, CatalogError> {
        self.subkeys
            .subkeys(SubkeyPurpose::McpCursor)
            .map_err(|_| CatalogError::KeyUnavailable)
    }

    fn seal_cursor(&self, body: &CursorBody) -> Result<String, CatalogError> {
        let plaintext = serde_json::to_vec(body).map_err(|_| CatalogError::KeyUnavailable)?;
        let keys = self.cursor_keys()?;
        let active = keys.first().ok_or(CatalogError::KeyUnavailable)?;
        let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(active.as_slice()));
        let mut nonce = [0_u8; NONCE_LEN];
        OsRng.fill_bytes(&mut nonce);
        let sealed = cipher
            .encrypt(
                Nonce::from_slice(&nonce),
                Payload {
                    msg: &plaintext,
                    aad: CURSOR_AAD,
                },
            )
            .map_err(|_| CatalogError::KeyUnavailable)?;
        Ok(URL_SAFE_NO_PAD.encode([nonce.as_slice(), &sealed].concat()))
    }

    fn open_cursor(
        &self,
        sealed: &str,
        expect: &CursorExpect,
        now: Timestamp,
    ) -> Result<CursorBody, CatalogError> {
        check_token_len(sealed.len()).map_err(|_| CatalogError::InvalidCursor)?;
        let bytes = URL_SAFE_NO_PAD
            .decode(sealed)
            .map_err(|_| CatalogError::InvalidCursor)?;
        let (nonce, body) = bytes
            .split_at_checked(NONCE_LEN)
            .ok_or(CatalogError::InvalidCursor)?;
        let opened = self
            .cursor_keys()?
            .iter()
            .find_map(|key| {
                Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key.as_slice()))
                    .decrypt(
                        Nonce::from_slice(nonce),
                        Payload {
                            msg: body,
                            aad: CURSOR_AAD,
                        },
                    )
                    .ok()
            })
            .ok_or(CatalogError::InvalidCursor)?;
        let body: CursorBody =
            serde_json::from_slice(&opened).map_err(|_| CatalogError::InvalidCursor)?;
        check(&body, expect, now, self.config.cursor_ttl)?;
        Ok(body)
    }
}

/// The policy of a tool for a caller, read from the configuration snapshot: the caller's key
/// override, else its team's override (both held by the caller's organization), else the policy
/// of the tool (held by the scope that owns its server). `None` when nothing applies. A scope the
/// snapshot does not hold is unreadable, never "no policy".
pub(crate) fn tool_policy(
    snapshot: &Snapshot,
    owner: Option<OrgId>,
    server: McpServerId,
    tool: &str,
    principal: &Principal,
) -> Result<Option<ToolPolicy>, PolicyUnreadable> {
    let caller = &snapshot
        .orgs
        .get(&principal.org)
        .ok_or(PolicyUnreadable)?
        .mcp;
    let own = scope_mcp(snapshot, owner)?;
    let key = (server, tool.to_owned());
    if let Some(overrides) = caller.tool_overrides.get(&key) {
        if let Some(policy) = principal.key.and_then(|id| overrides.keys.get(&id)) {
            return Ok(Some(*policy));
        }
        if let Some(policy) = overrides.teams.get(&principal.team) {
            return Ok(Some(*policy));
        }
    }
    Ok(own.tool_policies.get(&key).copied())
}

/// The tools of `server` that carry any policy or override that can apply to the caller.
fn policy_tool_names(
    snapshot: &Snapshot,
    owner: Option<OrgId>,
    principal: &Principal,
    server: McpServerId,
) -> Result<BTreeSet<String>, CatalogError> {
    let unreadable = |_: PolicyUnreadable| CatalogError::PolicyUnavailable;
    let own = scope_mcp(snapshot, owner).map_err(unreadable)?;
    let caller = &snapshot
        .orgs
        .get(&principal.org)
        .ok_or(CatalogError::PolicyUnavailable)?
        .mcp;
    let first = (server, String::new());
    let policies = own
        .tool_policies
        .range(first.clone()..)
        .take_while(|((id, _), _)| *id == server)
        .map(|((_, name), _)| name.clone());
    let overrides = caller
        .tool_overrides
        .range(first..)
        .take_while(|((id, _), _)| *id == server)
        .map(|((_, name), _)| name.clone());
    Ok(policies.chain(overrides).collect())
}

fn scope_mcp(
    snapshot: &Snapshot,
    owner: Option<OrgId>,
) -> Result<&litellm_ports::config::McpConfig, PolicyUnreadable> {
    match owner {
        None => Ok(&snapshot.global.mcp),
        Some(org) => snapshot
            .orgs
            .get(&org)
            .map(|config| &config.mcp)
            .ok_or(PolicyUnreadable),
    }
}

/// A tool policy could not be read from the snapshot.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PolicyUnreadable;

/// Why a resource uri maps to no server.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ResourceUriError {
    #[error("the resource is unknown or ambiguous")]
    Refused,
}
