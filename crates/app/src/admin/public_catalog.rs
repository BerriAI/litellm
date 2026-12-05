//! The reference documents of the public catalog (design §8.23.17): the provider list and create
//! fields, the endpoint support matrix, the agent create fields, the price table, the blog posts,
//! the auto-router presets and the complexity router defaults. They obey the same switch as the
//! model and agent hubs (`enabled_hub_settings`: off until the hub settings turn the catalog on)
//! and carry no secret and no tenant data.
//!
//! The price table is the active price catalog with the gateway-wide overrides laid over the
//! entries it already has. An organization's own overrides are never read, and an override whose
//! key the catalog does not have (a sandbox profile's price, say) is not added, so nothing private
//! reaches the table.

use std::collections::BTreeSet;
use std::future::Future;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use litellm_domain::smart_routing::profile::{
    TierBoundaries, TokenThresholds, default_dimension_weights,
};
use litellm_ports::admin::{
    CostMapVersions, ProviderDirectory, PublicCostMapSource, RemoteDocument,
};
use litellm_ports::settings::SettingsRepo;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::{Mutex, OnceCell};

use super::model_hub::{HubError, enabled_hub_settings};

const PROVIDER_FIELDS: &str = include_str!("../../data/public/provider_create_fields.json");
const AGENT_FIELDS: &str = include_str!("../../data/public/agent_create_fields.json");
const ENDPOINT_SUPPORT: &str = include_str!("../../data/public/endpoints.json");
const BLOG_POSTS: &str = include_str!("../../data/public/blog_posts.json");
const AUTOROUTER_PRESETS: &str = include_str!("../../data/public/autorouter_presets.json");
const FUSE_PRESETS: &str = include_str!("../../data/public/fuse_presets.json");

/// How long the blog posts stay cached, and the most posts a feed contributes.
pub const BLOG_POSTS_TTL: Duration = Duration::from_secs(3600);
const BLOG_POSTS_MAX: usize = 50;

/// The public path of each endpoint key the support matrix names, with its label.
const ENDPOINT_METADATA: [(&str, &str, &str); 35] = [
    ("chat_completions", "Chat Completions", "/chat/completions"),
    ("messages", "Messages", "/messages"),
    ("responses", "Responses", "/responses"),
    ("embeddings", "Embeddings", "/embeddings"),
    (
        "image_generations",
        "Image Generations",
        "/images/generations",
    ),
    (
        "audio_transcriptions",
        "Audio Transcriptions",
        "/audio/transcriptions",
    ),
    ("audio_speech", "Audio Speech", "/audio/speech"),
    ("moderations", "Moderations", "/moderations"),
    ("batches", "Batches", "/batches"),
    ("rerank", "Rerank", "/rerank"),
    ("ocr", "OCR", "/ocr"),
    ("search", "Search", "/search"),
    ("skills", "Skills", "/skills"),
    ("interactions", "Interactions", "/interactions"),
    ("a2a", "A2A (Agent Gateway)", "/a2a/{agent}/message/send"),
    ("container", "Containers", "/containers"),
    (
        "container_files",
        "Container Files",
        "/containers/{id}/files",
    ),
    ("compact", "Compact", "/responses/compact"),
    ("files", "Files", "/files"),
    ("image_edits", "Image Edits", "/images/edits"),
    (
        "vector_stores_create",
        "Vector Stores (Create)",
        "/vector_stores",
    ),
    (
        "vector_stores_search",
        "Vector Stores (Search)",
        "/vector_stores/{id}/search",
    ),
    (
        "vector_store_files",
        "Vector Store Files",
        "/vector_stores/{id}/files",
    ),
    (
        "video_generations",
        "Video Generations",
        "/videos/generations",
    ),
    ("assistants", "Assistants", "/assistants"),
    ("fine_tuning", "Fine Tuning", "/fine_tuning/jobs"),
    ("text_completion", "Text Completion", "/completions"),
    ("realtime", "Realtime", "/realtime"),
    ("count_tokens", "Count Tokens", "/utils/token_counter"),
    ("image_variations", "Image Variations", "/images/variations"),
    ("generateContent", "Generate Content", "/generateContent"),
    ("bedrock_invoke", "Bedrock Invoke", "/bedrock/invoke"),
    ("bedrock_converse", "Bedrock Converse", "/bedrock/converse"),
    ("rag_ingest", "RAG Ingest", "/rag/ingest"),
    ("rag_query", "RAG Query", "/rag/query"),
];

/// Whether a support matrix cell says "supported": anything but null, false, 0 or an empty text.
fn truthy(cell: &Value) -> bool {
    match cell {
        Value::Null => false,
        Value::Bool(supported) => *supported,
        Value::String(text) => !text.is_empty(),
        Value::Number(n) => n.as_f64().is_some_and(|n| n != 0.0),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

fn endpoint_metadata(key: &str) -> Option<(&'static str, &'static str)> {
    ENDPOINT_METADATA
        .iter()
        .find(|(name, _, _)| *name == key)
        .map(|(_, label, path)| (*label, *path))
}

/// A built-in document parsed once; `None` when the embedded text is not JSON (a build defect the
/// tests catch, answered as unavailable).
fn builtin(raw: &'static str, cell: &'static OnceLock<Option<Value>>) -> Option<&'static Value> {
    cell.get_or_init(|| {
        serde_json::from_str(raw)
            .inspect_err(|error| tracing::error!(%error, "public_catalog_builtin_unreadable"))
            .ok()
    })
    .as_ref()
}

static PROVIDER_FIELDS_VALUE: OnceLock<Option<Value>> = OnceLock::new();
static AGENT_FIELDS_VALUE: OnceLock<Option<Value>> = OnceLock::new();
static ENDPOINT_SUPPORT_VALUE: OnceLock<Option<Value>> = OnceLock::new();
static BLOG_POSTS_VALUE: OnceLock<Option<Value>> = OnceLock::new();
static AUTOROUTER_PRESETS_VALUE: OnceLock<Option<Value>> = OnceLock::new();
static FUSE_PRESETS_VALUE: OnceLock<Option<Value>> = OnceLock::new();

/// The `provider_create_fields` document: a list of providers with their credential fields.
pub fn provider_fields() -> Option<&'static Value> {
    builtin(PROVIDER_FIELDS, &PROVIDER_FIELDS_VALUE)
}

/// The agent types with their create fields; an agent that inherits its credentials from a
/// provider gets that provider's credential fields appended, marked as litellm params.
pub fn agent_fields() -> Option<Value> {
    let agents = builtin(AGENT_FIELDS, &AGENT_FIELDS_VALUE)?.as_array()?;
    let providers = provider_fields()?.as_array()?;
    let inherited = |name: &str| -> Vec<Value> {
        providers
            .iter()
            .find(|p| p.get("provider").and_then(Value::as_str) == Some(name))
            .and_then(|p| p.get("credential_fields"))
            .and_then(Value::as_array)
            .map(|fields| {
                fields
                    .iter()
                    .cloned()
                    .map(|mut field| {
                        if let Value::Object(map) = &mut field {
                            map.insert("include_in_litellm_params".to_owned(), Value::Bool(true));
                        }
                        field
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    Some(Value::Array(
        agents
            .iter()
            .cloned()
            .map(|mut agent| {
                let Value::Object(map) = &mut agent else {
                    return agent;
                };
                let from = map
                    .remove("inherit_credentials_from_provider")
                    .and_then(|v| v.as_str().map(str::to_owned));
                if let Some(name) = from {
                    let mut fields = map
                        .get("credential_fields")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default();
                    fields.extend(inherited(&name));
                    map.insert("credential_fields".to_owned(), Value::Array(fields));
                }
                agent
            })
            .collect(),
    ))
}

/// The suffix the support matrix puts on a display name: ` (`slug`)`.
fn clean_display_name(raw: &str) -> String {
    let trimmed = raw.trim_end();
    if let Some(open) = trimmed.rfind(" (`")
        && trimmed.ends_with("`)")
        && !trimmed[open + 3..trimmed.len() - 2].contains('`')
    {
        return trimmed[..open].trim().to_owned();
    }
    raw.trim().to_owned()
}

/// `{"endpoints": [{key, label, endpoint, providers: [{slug, display_name}]}]}`: one entry per
/// endpoint key any provider declares, keys in order, each with the providers that support it.
pub fn endpoints() -> Option<Value> {
    let providers = builtin(ENDPOINT_SUPPORT, &ENDPOINT_SUPPORT_VALUE)?
        .get("providers")?
        .as_object()?;
    let keys: BTreeSet<&str> = providers
        .values()
        .filter_map(|p| p.get("endpoints").and_then(Value::as_object))
        .flat_map(|e| e.keys().map(String::as_str))
        .collect();
    let entries: Vec<Value> = keys
        .into_iter()
        .map(|key| {
            let (label, path) = endpoint_metadata(key).map_or_else(
                || (title_case(key), format!("/{}", key.replace('_', "/"))),
                |(label, path)| (label.to_owned(), path.to_owned()),
            );
            let supporting: Vec<Value> = providers
                .iter()
                .filter(|(_, p)| {
                    p.get("endpoints")
                        .and_then(|e| e.get(key))
                        .is_some_and(truthy)
                })
                .map(|(slug, p)| {
                    let name = p
                        .get("display_name")
                        .and_then(Value::as_str)
                        .map_or_else(|| slug.clone(), clean_display_name);
                    json!({"slug": slug, "display_name": name})
                })
                .collect();
            json!({"key": key, "label": label, "endpoint": path, "providers": supporting})
        })
        .collect();
    Some(json!({"endpoints": entries}))
}

fn title_case(key: &str) -> String {
    key.split('_')
        .map(|word| {
            let mut chars = word.chars();
            chars.next().map_or_else(String::new, |first| {
                first
                    .to_uppercase()
                    .chain(chars.flat_map(char::to_lowercase))
                    .collect()
            })
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// The catalog with the gateway-wide overrides laid over the entries it already has: each price
/// field of an override replaces the entry's own. Keys the catalog lacks are not added.
pub fn overlay_prices(mut catalog: Value, overrides: &Map<String, Value>) -> Value {
    let Some(entries) = catalog.as_object_mut() else {
        return catalog;
    };
    for (model, fields) in overrides {
        let (Some(Value::Object(entry)), Value::Object(fields)) = (entries.get_mut(model), fields)
        else {
            continue;
        };
        for (name, value) in fields {
            entry.insert(name.clone(), value.clone());
        }
    }
    catalog
}

/// A blog post.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlogPost {
    pub title: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub date: String,
    pub url: String,
    #[serde(default)]
    pub tags: Vec<String>,
}

fn decode_entities(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let Some(end) = rest.find(';').filter(|end| *end <= 10) else {
            out.push('&');
            rest = &rest[1..];
            continue;
        };
        let decoded = match &rest[1..end] {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            number => number
                .strip_prefix('#')
                .and_then(|n| match n.strip_prefix(['x', 'X']) {
                    Some(hex) => u32::from_str_radix(hex, 16).ok(),
                    None => n.parse().ok(),
                })
                .and_then(char::from_u32),
        };
        match decoded {
            Some(c) => {
                out.push(c);
                rest = &rest[end + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// The text of an element, with CDATA unwrapped and entities decoded.
pub(crate) fn element_text(inner: &str) -> String {
    let inner = inner.trim();
    match inner
        .strip_prefix("<![CDATA[")
        .and_then(|rest| rest.strip_suffix("]]>"))
    {
        Some(text) => text.to_owned(),
        None => decode_entities(inner),
    }
}

/// The inner text of every `<name>` element of `block`, in order. A `<name` followed by anything
/// but `>`, a space or `/` is another element.
pub(crate) fn elements<'a>(block: &'a str, name: &str) -> Vec<&'a str> {
    let open = format!("<{name}");
    let close = format!("</{name}>");
    let mut found = Vec::new();
    let mut rest = block;
    while let Some(at) = rest.find(&open) {
        let after = &rest[at + open.len()..];
        let boundary = after.chars().next();
        if !matches!(boundary, Some('>' | ' ' | '/' | '\n' | '\t' | '\r')) {
            rest = after;
            continue;
        }
        let Some(tag_end) = after.find('>') else {
            break;
        };
        if after[..tag_end].ends_with('/') {
            rest = &after[tag_end + 1..];
            continue;
        }
        let body = &after[tag_end + 1..];
        let Some(end) = body.find(&close) else { break };
        found.push(&body[..end]);
        rest = &body[end + close.len()..];
    }
    found
}

fn rss_date(raw: &str) -> String {
    jiff::fmt::rfc2822::parse(raw.trim())
        .map(|zoned| zoned.strftime("%Y-%m-%d").to_string())
        .unwrap_or_else(|_| raw.to_owned())
}

/// The posts of an RSS feed: title and link are required of an item, at most [`BLOG_POSTS_MAX`].
/// A feed without a channel is refused.
pub fn parse_rss(xml: &str) -> Result<Vec<BlogPost>, &'static str> {
    let channel = elements(xml, "channel")
        .into_iter()
        .next()
        .ok_or("the feed has no channel")?;
    Ok(elements(channel, "item")
        .into_iter()
        .filter_map(|item| {
            let first = |name: &str| elements(item, name).into_iter().next().map(element_text);
            Some(BlogPost {
                title: first("title")?,
                url: first("link")?,
                description: first("description").unwrap_or_default(),
                date: first("pubDate").map(|d| rss_date(&d)).unwrap_or_default(),
                tags: elements(item, "category")
                    .into_iter()
                    .map(element_text)
                    .filter(|tag| !tag.is_empty())
                    .collect(),
            })
        })
        .take(BLOG_POSTS_MAX)
        .collect())
}

/// The bundled blog posts.
fn builtin_posts() -> Vec<BlogPost> {
    builtin(BLOG_POSTS, &BLOG_POSTS_VALUE)
        .and_then(|doc| doc.get("posts"))
        .and_then(|posts| serde_json::from_value(posts.clone()).ok())
        .unwrap_or_default()
}

/// A preset catalog is a non-empty object of objects.
fn valid_presets(value: &Value) -> bool {
    value
        .as_object()
        .is_some_and(|presets| !presets.is_empty() && presets.values().all(Value::is_object))
}

/// The largest the price table may be, serialized, unless the service is given another limit.
pub const COST_MAP_MAX_BYTES_DEFAULT: usize = 16 << 20;

/// The two forms of the price table, shared by every reader.
struct CostMapDocuments {
    catalog: Arc<Value>,
    merged: Arc<Value>,
}

/// The price table built at `versions`. `documents` is `None` when a form was over the size limit:
/// that refusal is kept for the versions too, so an oversize catalog is not rebuilt per request.
struct CostMapBuilt {
    versions: CostMapVersions,
    documents: Option<CostMapDocuments>,
}

fn serialized_len(document: &Value) -> Option<usize> {
    serde_json::to_vec(document).ok().map(|bytes| bytes.len())
}

pub trait PublicCatalogFlows: Send + Sync + 'static {
    fn providers(&self) -> impl Future<Output = Result<Value, HubError>> + Send;
    fn provider_fields(&self) -> impl Future<Output = Result<Value, HubError>> + Send;
    fn endpoints(&self) -> impl Future<Output = Result<Value, HubError>> + Send;
    fn agent_fields(&self) -> impl Future<Output = Result<Value, HubError>> + Send;
    /// The price table; `catalog_only` leaves the overrides out.
    fn cost_map(
        &self,
        catalog_only: bool,
    ) -> impl Future<Output = Result<Arc<Value>, HubError>> + Send;
    fn blog_posts(&self) -> impl Future<Output = Result<Value, HubError>> + Send;
    fn autorouter_presets(&self) -> impl Future<Output = Result<Value, HubError>> + Send;
    fn scorer_defaults(&self) -> impl Future<Output = Result<Value, HubError>> + Send;
    fn fuse_presets(&self) -> impl Future<Output = Result<Value, HubError>> + Send;
}

/// The service behind the reference routes. `blog` and `presets` are `None` offline or when no URL
/// is configured: the bundled documents are then all that is served.
pub struct PublicCatalog<S, C, D> {
    settings: S,
    providers: Arc<dyn ProviderDirectory>,
    cost: C,
    blog: Option<D>,
    presets: Option<D>,
    blog_ttl: Duration,
    blog_cache: Mutex<Option<(Instant, Value)>>,
    presets_cache: OnceCell<Value>,
    cost_cache: Mutex<Option<CostMapBuilt>>,
    cost_map_max_bytes: usize,
}

impl<S: SettingsRepo, C: PublicCostMapSource, D: RemoteDocument> PublicCatalog<S, C, D> {
    pub fn new(
        settings: S,
        providers: Arc<dyn ProviderDirectory>,
        cost: C,
        blog: Option<D>,
        presets: Option<D>,
        blog_ttl: Duration,
    ) -> PublicCatalog<S, C, D> {
        PublicCatalog {
            settings,
            providers,
            cost,
            blog,
            presets,
            blog_ttl,
            blog_cache: Mutex::new(None),
            presets_cache: OnceCell::new(),
            cost_cache: Mutex::new(None),
            cost_map_max_bytes: COST_MAP_MAX_BYTES_DEFAULT,
        }
    }

    /// Bounds the serialized price table; a table over it is answered as unavailable, never cut.
    pub fn with_cost_map_limit(mut self, max_bytes: usize) -> Self {
        self.cost_map_max_bytes = max_bytes;
        self
    }

    /// Reads the documents and builds both forms of the table. The versions it records are the
    /// ones the documents were read at, which may be newer than the caller's.
    async fn rebuilt_cost_map(&self) -> Result<CostMapBuilt, HubError> {
        let read = self
            .cost
            .documents()
            .await
            .map_err(|error| {
                tracing::error!(%error, "public_cost_map_read_failed");
                HubError::Unavailable
            })?
            .ok_or_else(|| unavailable("price_catalog"))?;
        let merged = overlay_prices(read.catalog.clone(), &read.global_overrides);
        let within = |document: &Value| {
            serialized_len(document).is_some_and(|len| len <= self.cost_map_max_bytes)
        };
        let documents = (within(&read.catalog) && within(&merged)).then(|| CostMapDocuments {
            catalog: Arc::new(read.catalog),
            merged: Arc::new(merged),
        });
        Ok(CostMapBuilt {
            versions: read.versions,
            documents,
        })
    }

    async fn gate(&self) -> Result<(), HubError> {
        enabled_hub_settings(&self.settings).await.map(|_| ())
    }

    async fn fetched_posts(&self, source: &D) -> Option<Vec<BlogPost>> {
        let bytes = source
            .fetch()
            .await
            .inspect_err(|error| tracing::warn!(%error, "public_blog_posts_fetch_failed"))
            .ok()?;
        let text = String::from_utf8(bytes).ok()?;
        parse_rss(&text)
            .inspect_err(|error| tracing::warn!(%error, "public_blog_posts_unreadable"))
            .ok()
            .filter(|posts| !posts.is_empty())
    }

    async fn resolved_presets(&self) -> Option<Value> {
        let Some(source) = &self.presets else {
            return builtin(AUTOROUTER_PRESETS, &AUTOROUTER_PRESETS_VALUE).cloned();
        };
        let fetched = match source.fetch().await {
            Ok(bytes) => serde_json::from_slice::<Value>(&bytes)
                .ok()
                .filter(valid_presets),
            Err(error) => {
                tracing::warn!(%error, "public_autorouter_presets_fetch_failed");
                None
            }
        };
        fetched.or_else(|| builtin(AUTOROUTER_PRESETS, &AUTOROUTER_PRESETS_VALUE).cloned())
    }
}

fn unavailable(what: &'static str) -> HubError {
    tracing::error!(what, "public_catalog_document_unavailable");
    HubError::Unavailable
}

impl<S, C, D> PublicCatalogFlows for PublicCatalog<S, C, D>
where
    S: SettingsRepo + 'static,
    C: PublicCostMapSource + 'static,
    D: RemoteDocument + 'static,
{
    async fn providers(&self) -> Result<Value, HubError> {
        self.gate().await?;
        let mut names: Vec<String> = self
            .providers
            .providers()
            .into_iter()
            .map(|entry| entry.id)
            .collect();
        names.sort();
        names.dedup();
        Ok(json!(names))
    }

    async fn provider_fields(&self) -> Result<Value, HubError> {
        self.gate().await?;
        provider_fields()
            .cloned()
            .ok_or_else(|| unavailable("provider_fields"))
    }

    async fn endpoints(&self) -> Result<Value, HubError> {
        self.gate().await?;
        endpoints().ok_or_else(|| unavailable("endpoints"))
    }

    async fn agent_fields(&self) -> Result<Value, HubError> {
        self.gate().await?;
        agent_fields().ok_or_else(|| unavailable("agent_fields"))
    }

    async fn cost_map(&self, catalog_only: bool) -> Result<Arc<Value>, HubError> {
        self.gate().await?;
        let current = self
            .cost
            .versions()
            .await
            .map_err(|error| {
                tracing::error!(%error, "public_cost_map_versions_read_failed");
                HubError::Unavailable
            })?
            .ok_or_else(|| unavailable("price_catalog"))?;
        // One entry, one lock: a miss rebuilds while the others wait, then they find the document.
        let mut cache = self.cost_cache.lock().await;
        if !matches!(cache.as_ref(), Some(held) if held.versions == current) {
            *cache = Some(self.rebuilt_cost_map().await?);
        }
        let built = cache.as_ref().ok_or_else(|| unavailable("price_catalog"))?;
        let documents = built.documents.as_ref().ok_or_else(|| {
            tracing::error!(
                limit = self.cost_map_max_bytes,
                "public_cost_map_over_the_size_limit"
            );
            HubError::Unavailable
        })?;
        Ok(Arc::clone(if catalog_only {
            &documents.catalog
        } else {
            &documents.merged
        }))
    }

    async fn blog_posts(&self) -> Result<Value, HubError> {
        self.gate().await?;
        let mut cache = self.blog_cache.lock().await;
        if let Some((at, posts)) = cache.as_ref()
            && at.elapsed() < self.blog_ttl
        {
            return Ok(posts.clone());
        }
        let posts = match &self.blog {
            Some(source) => self
                .fetched_posts(source)
                .await
                .unwrap_or_else(builtin_posts),
            None => builtin_posts(),
        };
        let reply = json!({"posts": posts});
        // The bundled answer a failed fetch falls back to is kept for the whole window too: a feed
        // that is down is asked about once an hour, not once a request.
        *cache = Some((Instant::now(), reply.clone()));
        Ok(reply)
    }

    async fn autorouter_presets(&self) -> Result<Value, HubError> {
        self.gate().await?;
        self.presets_cache
            .get_or_try_init(|| async {
                self.resolved_presets()
                    .await
                    .ok_or_else(|| unavailable("autorouter_presets"))
            })
            .await
            .cloned()
    }

    async fn scorer_defaults(&self) -> Result<Value, HubError> {
        self.gate().await?;
        Ok(json!({
            "tier_boundaries": TierBoundaries::default(),
            "token_thresholds": TokenThresholds::default(),
            "dimension_weights": default_dimension_weights(),
        }))
    }

    async fn fuse_presets(&self) -> Result<Value, HubError> {
        self.gate().await?;
        builtin(FUSE_PRESETS, &FUSE_PRESETS_VALUE)
            .cloned()
            .ok_or_else(|| unavailable("fuse_presets"))
    }
}
