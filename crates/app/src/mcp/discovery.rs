//! Upstream catalog discovery (design §8.10.6): walking every page of an upstream listing, the
//! pin drift check, the description scan and the tool identity record. All of it runs when a
//! catalog is refreshed, never per request.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::ids::{EventId, McpServerId, McpToolId};
use litellm_domain::mcp::cursor::{LoopGuard, PageCap};
use litellm_domain::mcp::filter::ScanVerdict;
use litellm_domain::mcp::outcome::ServerOutcome;
use litellm_domain::mcp::pin::{Drift, PinnedCatalog, ToolDef, drift, drift_signature, served};
use litellm_ports::clock::IdGen;
use litellm_ports::config::McpServerRow;
use litellm_ports::mcp::{
    CatalogAlert, ConnectError, ItemPage, McpCatalogRepo, ToolIdentity, ToolPage, UpstreamClient,
    UpstreamError,
};
use moka::future::Cache;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio_util::sync::CancellationToken;

use super::McpCallHooks;

const SCAN_BATCH: usize = 8;

pub(crate) const PINNED_TOOLS_CHANGED: &str = "mcp_pinned_tools_changed";
pub(crate) const TOOL_DESCRIPTION_BLOCKED: &str = "mcp_tool_description_blocked";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ItemKind {
    Prompts,
    Resources,
    ResourceTemplates,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    Tools,
    Items(ItemKind),
}

impl Kind {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Kind::Tools => "tools",
            Kind::Items(ItemKind::Prompts) => "prompts",
            Kind::Items(ItemKind::Resources) => "resources",
            Kind::Items(ItemKind::ResourceTemplates) => "resource_templates",
        }
    }

    pub(crate) fn enabled(self, row: &McpServerRow) -> bool {
        match self {
            Kind::Tools => true,
            Kind::Items(ItemKind::Prompts) => row.prompts_enabled,
            Kind::Items(ItemKind::Resources | ItemKind::ResourceTemplates) => row.resources_enabled,
        }
    }
}

#[derive(Debug)]
pub(crate) enum Entries {
    Tools(Vec<ToolDef>),
    Items(Vec<Value>),
}

/// One upstream page. `cursor` is the cursor the upstream was asked for it with, `None` for the
/// first page.
#[derive(Debug)]
pub(crate) struct UpstreamPage {
    pub cursor: Option<String>,
    pub entries: Entries,
}

/// A complete upstream listing with what the refresh derived from it.
#[derive(Debug)]
pub(crate) struct Loaded {
    pub pages: Vec<UpstreamPage>,
    pub hash: [u8; 32],
    pub pin: Option<PinnedCatalog>,
    pub scan: BTreeMap<String, ScanVerdict>,
}

impl Loaded {
    pub(crate) fn tools(&self) -> Vec<ToolDef> {
        self.pages
            .iter()
            .filter_map(|page| match &page.entries {
                Entries::Tools(tools) => Some(tools.iter().cloned()),
                Entries::Items(_) => None,
            })
            .flatten()
            .collect()
    }
}

pub(crate) fn outcome_of_connect(error: &ConnectError) -> ServerOutcome {
    match error {
        ConnectError::Unavailable
        | ConnectError::Blocked
        | ConnectError::RunnerUnavailable
        | ConnectError::RunnerBusy { .. } => ServerOutcome::Unreachable,
        ConnectError::Timeout => ServerOutcome::Timeout,
        ConnectError::AuthRejected | ConnectError::InsufficientScope { .. } => {
            ServerOutcome::AuthRequired
        }
        ConnectError::Protocol(_) => ServerOutcome::UpstreamError,
    }
}

fn outcome_of_upstream(error: &UpstreamError) -> ServerOutcome {
    match error {
        UpstreamError::Unavailable => ServerOutcome::Unreachable,
        UpstreamError::Timeout => ServerOutcome::Timeout,
        UpstreamError::AuthRejected | UpstreamError::InsufficientScope { .. } => {
            ServerOutcome::AuthRequired
        }
        UpstreamError::Cancelled => ServerOutcome::Internal,
        UpstreamError::SessionExpired | UpstreamError::Rpc { .. } | UpstreamError::Protocol(_) => {
            ServerOutcome::UpstreamError
        }
    }
}

type PageFuture<'a, T> = BoxFuture<'a, Result<(Vec<T>, Option<String>), UpstreamError>>;

/// Walks one upstream listing: a repeated cursor or too many pages is an error, never a
/// silently truncated catalog.
async fn walk_pages<'a, T>(
    cap: PageCap,
    fetch: impl Fn(Option<String>) -> PageFuture<'a, T>,
) -> Result<Vec<(Option<String>, Vec<T>)>, ServerOutcome> {
    let mut guard = LoopGuard::new(cap);
    let mut pages = Vec::new();
    let mut cursor: Option<String> = None;
    loop {
        let (items, next) = fetch(cursor.clone())
            .await
            .map_err(|error| outcome_of_upstream(&error))?;
        guard
            .observe(next.as_deref())
            .map_err(|_| ServerOutcome::UpstreamError)?;
        pages.push((cursor, items));
        match next {
            Some(next) => cursor = Some(next),
            None => return Ok(pages),
        }
    }
}

fn digest_tools(hasher: &mut Sha256, tools: &[ToolDef]) {
    for tool in tools {
        hasher.update(tool.name.as_bytes());
        hasher.update([0]);
        hasher.update(tool.description.as_deref().unwrap_or_default().as_bytes());
        hasher.update([0]);
        hasher.update(tool.input_schema.to_string().as_bytes());
        hasher.update([0]);
    }
}

fn digest_pages(pages: &[UpstreamPage]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for page in pages {
        hasher.update(page.cursor.as_deref().unwrap_or_default().as_bytes());
        hasher.update([1]);
        match &page.entries {
            Entries::Tools(tools) => digest_tools(&mut hasher, tools),
            Entries::Items(items) => {
                for item in items {
                    hasher.update(item.to_string().as_bytes());
                    hasher.update([0]);
                }
            }
        }
        hasher.update([2]);
    }
    hasher.finalize().into()
}

fn digest_served(tools: &[ToolDef]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    digest_tools(&mut hasher, tools);
    hasher.finalize().into()
}

fn description_hash(tool: &ToolDef) -> String {
    hex::encode(Sha256::digest(
        tool.description.as_deref().unwrap_or_default().as_bytes(),
    ))
}

type ScanKey = (McpServerId, u64, [u8; 32], u64);

pub(crate) struct Discovery<H, R> {
    hooks: H,
    repo: R,
    ids: Arc<dyn IdGen>,
    page_cap: PageCap,
    scans: Cache<ScanKey, Arc<BTreeMap<String, ScanVerdict>>>,
    recorded: Mutex<HashMap<McpServerId, [u8; 32]>>,
}

impl<H, R> Discovery<H, R>
where
    H: McpCallHooks,
    R: McpCatalogRepo,
{
    pub(crate) fn new(
        hooks: H,
        repo: R,
        ids: Arc<dyn IdGen>,
        page_cap: PageCap,
        scan_ttl: Duration,
        scan_capacity: u64,
    ) -> Discovery<H, R> {
        Discovery {
            hooks,
            repo,
            ids,
            page_cap,
            scans: Cache::builder()
                .time_to_live(scan_ttl)
                .max_capacity(scan_capacity)
                .build(),
            recorded: Mutex::new(HashMap::new()),
        }
    }

    pub(crate) fn hooks(&self) -> &H {
        &self.hooks
    }

    pub(crate) async fn tool_id(
        &self,
        server: McpServerId,
        tool_name: &str,
    ) -> Result<Option<McpToolId>, litellm_ports::mcp::CatalogRepoError> {
        self.repo.tool_id(server, tool_name).await
    }

    pub(crate) async fn load(
        &self,
        client: &Arc<dyn UpstreamClient>,
        cancel: &CancellationToken,
        row: &McpServerRow,
        kind: Kind,
    ) -> Result<Loaded, ServerOutcome> {
        match kind {
            Kind::Tools => self.load_tools(client, cancel, row).await,
            Kind::Items(items) => self.load_items(client, cancel, items).await,
        }
    }

    async fn load_items(
        &self,
        client: &Arc<dyn UpstreamClient>,
        cancel: &CancellationToken,
        kind: ItemKind,
    ) -> Result<Loaded, ServerOutcome> {
        let walked = walk_pages(self.page_cap, |cursor: Option<String>| {
            Box::pin(async move {
                let cursor = cursor.as_deref();
                let page: ItemPage = match kind {
                    ItemKind::Prompts => client.list_prompts(cursor, cancel).await,
                    ItemKind::Resources => client.list_resources(cursor, cancel).await,
                    ItemKind::ResourceTemplates => {
                        client.list_resource_templates(cursor, cancel).await
                    }
                }?;
                Ok((page.items, page.next_cursor))
            })
        })
        .await?;
        let pages: Vec<UpstreamPage> = walked
            .into_iter()
            .map(|(cursor, items)| UpstreamPage {
                cursor,
                entries: Entries::Items(items),
            })
            .collect();
        Ok(Loaded {
            hash: digest_pages(&pages),
            pages,
            pin: None,
            scan: BTreeMap::new(),
        })
    }

    async fn load_tools(
        &self,
        client: &Arc<dyn UpstreamClient>,
        cancel: &CancellationToken,
        row: &McpServerRow,
    ) -> Result<Loaded, ServerOutcome> {
        let walked = walk_pages(self.page_cap, |cursor: Option<String>| {
            Box::pin(async move {
                let page: ToolPage = client.list_tools(cursor.as_deref(), cancel).await?;
                Ok((page.tools, page.next_cursor))
            })
        })
        .await?;
        let pages: Vec<UpstreamPage> = walked
            .into_iter()
            .map(|(cursor, tools)| UpstreamPage {
                cursor,
                entries: Entries::Tools(tools),
            })
            .collect();
        let hash = digest_pages(&pages);
        let loaded = Loaded {
            pages,
            hash,
            pin: None,
            scan: BTreeMap::new(),
        };
        let upstream = loaded.tools();
        let pin = self.repo.pinned(row.id).await.map_err(|error| {
            tracing::error!(%error, server = %row.id, "mcp_pin_lookup_failed");
            ServerOutcome::Internal
        })?;
        if let Some(pin) = &pin {
            self.alert_drift(row, &drift(pin, &upstream)).await;
        }
        let offered = pin
            .as_ref()
            .map_or_else(|| upstream.clone(), |pin| served(pin, &upstream));
        let scan = self.scan(row, &offered).await?;
        self.alert_blocked(row, &scan).await;
        self.record_tools(row, &upstream, hash).await;
        Ok(Loaded {
            pin,
            scan: Arc::unwrap_or_clone(scan),
            ..loaded
        })
    }

    async fn scan(
        &self,
        row: &McpServerRow,
        offered: &[ToolDef],
    ) -> Result<Arc<BTreeMap<String, ScanVerdict>>, ServerOutcome> {
        let Some(version) = self.hooks.description_scan_version() else {
            return Ok(Arc::new(BTreeMap::new()));
        };
        let key = (row.id, row.version, digest_served(offered), version);
        self.scans
            .try_get_with(key, self.scan_batches(row.id, offered))
            .await
            .map_err(|_| ServerOutcome::Internal)
    }

    async fn scan_batches(
        &self,
        server: McpServerId,
        offered: &[ToolDef],
    ) -> Result<Arc<BTreeMap<String, ScanVerdict>>, ServerOutcome> {
        let mut verdicts = BTreeMap::new();
        for batch in offered.chunks(SCAN_BATCH) {
            let scanned = self
                .hooks
                .scan_descriptions(server, batch)
                .await
                .map_err(|error| {
                    tracing::error!(%error, %server, "mcp_description_scan_failed");
                    ServerOutcome::Internal
                })?;
            verdicts.extend(scanned);
        }
        Ok(Arc::new(verdicts))
    }

    async fn alert_drift(&self, row: &McpServerRow, drift: &Drift) {
        if drift.is_empty() {
            return;
        }
        let signature = hex::encode(drift_signature(drift));
        self.write_alert(
            row,
            PINNED_TOOLS_CHANGED,
            format!("{PINNED_TOOLS_CHANGED}:{}:{signature}", row.id),
            json!({
                "added": drift.added,
                "removed": drift.removed,
                "changed": drift.changed.keys().collect::<BTreeSet<_>>(),
            }),
        )
        .await;
    }

    async fn alert_blocked(&self, row: &McpServerRow, scan: &BTreeMap<String, ScanVerdict>) {
        let blocked: BTreeSet<&String> = scan
            .iter()
            .filter(|(_, verdict)| matches!(verdict, ScanVerdict::Block))
            .map(|(name, _)| name)
            .collect();
        if blocked.is_empty() {
            return;
        }
        let mut hasher = Sha256::new();
        for name in &blocked {
            hasher.update(name.as_bytes());
            hasher.update([0]);
        }
        let signature = hex::encode(hasher.finalize());
        self.write_alert(
            row,
            TOOL_DESCRIPTION_BLOCKED,
            format!("{TOOL_DESCRIPTION_BLOCKED}:{}:{signature}", row.id),
            json!({ "tools": blocked }),
        )
        .await;
    }

    async fn write_alert(
        &self,
        row: &McpServerRow,
        alert_type: &'static str,
        dedup_key: String,
        detail: Value,
    ) {
        let alert = CatalogAlert {
            event_id: EventId::new(self.ids.ulid()),
            alert_type,
            server: row.id,
            org: row.def.owner_org,
            dedup_key,
            metadata: json!({
                "alert_type": alert_type,
                "server_id": row.id.to_string(),
                "detail": detail,
            }),
        };
        if let Err(error) = self.repo.record_alert(&alert).await {
            tracing::error!(%error, server = %row.id, alert_type, "mcp_catalog_alert_failed");
        }
    }

    async fn record_tools(&self, row: &McpServerRow, upstream: &[ToolDef], hash: [u8; 32]) {
        let known = self
            .recorded
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&row.id)
            == Some(&hash);
        if known {
            return;
        }
        let identities: Vec<ToolIdentity> = upstream
            .iter()
            .map(|tool| (tool.name.as_str(), tool))
            .collect::<BTreeMap<_, _>>()
            .into_values()
            .map(|tool| ToolIdentity {
                id: McpToolId::new(self.ids.ulid()),
                name: tool.name.clone(),
                description_hash: description_hash(tool),
            })
            .collect();
        if let Err(error) = self.repo.record_tools(row.id, &identities).await {
            tracing::error!(%error, server = %row.id, "mcp_tools_record_failed");
            return;
        }
        self.recorded
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(row.id, hash);
    }
}
