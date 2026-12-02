//! The semantic cache layer (design §8.5, plan Task 36, OD-1): after an exact miss, a request
//! whose final question is nearly the same as a cached one is answered from the cache.
//!
//! What keeps it safe: matching happens only inside one namespace (team, group, routing and plugin
//! versions, request controls and the whole request except its final question), the threshold is
//! mandatory per group, the stored value is sealed under the team key and bound to its namespace
//! and id, and a hit passes the same per-request authorization as an exact one. Anything that goes
//! wrong (embedding, backend, decryption, decoding, authorization) is a miss, never an error.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::ids::TeamId;
use litellm_ports::cache::RetentionSource;
use litellm_ports::clock::Clock;
use litellm_ports::provider::Protocol;
use litellm_ports::secrets::{Envelope, TeamDekRepo};
use litellm_ports::semantic_cache::{EntryId, Namespace, SemanticEntry, SemanticStore};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::key::cache_key;
use super::{
    CacheControls, CacheDecision, CacheRequest, CachedResponse, MissReason, authorize_entry,
    entry_ttl,
};
use crate::auth::Principal;
use crate::config::SnapshotHandle;
use crate::router::smart::Embedder;
use crate::router::{group_name, group_semantic_policy};
use crate::secrets::TeamSealer;
use crate::subcall::SubCallParent;

const ENTRY_DOMAIN: &[u8] = b"lgw-semantic-entry-v1";
const AAD_DOMAIN: &[u8] = b"lgw-semantic-aad-v1";
const STORED_AT_LEN: usize = 8;
const ID_LEN: usize = 16;

/// The bounds of the semantic layer (`[cache.semantic]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SemanticConfig {
    /// The longest final question that is embedded; a longer one skips the layer.
    pub max_query_bytes: usize,
    /// The largest entry (plaintext) that is stored.
    pub max_payload_bytes: usize,
    /// How many nearest entries a lookup examines, best first.
    pub candidates: usize,
    /// How long the embedding of the question may take.
    pub embed_timeout: Duration,
}

/// The vector of a request's final question and where its entry would live; kept from the lookup
/// so that the store after the call does not embed (and bill) again.
#[derive(Clone)]
pub struct QueryEmbedding {
    namespace: Namespace,
    id: EntryId,
    vector: Vec<f32>,
}

impl std::fmt::Debug for QueryEmbedding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueryEmbedding")
            .field("dimensions", &self.vector.len())
            .finish_non_exhaustive()
    }
}

/// What embeds the question: the embedder and the request the embedding is a child of.
pub struct Embed<'a> {
    pub embedder: &'a dyn Embedder,
    pub parent: &'a SubCallParent,
}

/// The outcome of a semantic lookup. `embedded` is set whenever the question was embedded, hit
/// or miss.
pub struct SemanticLookup {
    pub decision: CacheDecision,
    pub embedded: Option<QueryEmbedding>,
}

impl SemanticLookup {
    fn miss(reason: MissReason) -> SemanticLookup {
        SemanticLookup {
            decision: CacheDecision::Miss(reason),
            embedded: None,
        }
    }
}

/// The semantic layer as the pipeline uses it.
pub trait SemanticLayer: Send + Sync {
    fn lookup<'a>(
        &'a self,
        p: &'a Principal,
        req: CacheRequest<'a>,
        controls: &'a CacheControls,
        embed: Embed<'a>,
    ) -> BoxFuture<'a, SemanticLookup>;

    /// Stores `response` under the embedding the lookup made. Called only after the call's
    /// settlement committed.
    fn store<'a>(
        &'a self,
        p: &'a Principal,
        req: CacheRequest<'a>,
        controls: &'a CacheControls,
        query: &'a QueryEmbedding,
        response: &'a CachedResponse,
    ) -> BoxFuture<'a, ()>;
}

/// The layer of a gateway without a semantic backend: nothing is read or written.
pub struct NoSemantic;

impl SemanticLayer for NoSemantic {
    fn lookup<'a>(
        &'a self,
        _p: &'a Principal,
        _req: CacheRequest<'a>,
        _controls: &'a CacheControls,
        _embed: Embed<'a>,
    ) -> BoxFuture<'a, SemanticLookup> {
        Box::pin(std::future::ready(SemanticLookup::miss(
            MissReason::NotEnabled,
        )))
    }

    fn store<'a>(
        &'a self,
        _p: &'a Principal,
        _req: CacheRequest<'a>,
        _controls: &'a CacheControls,
        _query: &'a QueryEmbedding,
        _response: &'a CachedResponse,
    ) -> BoxFuture<'a, ()> {
        Box::pin(std::future::ready(()))
    }
}

/// The semantic cache over a [`SemanticStore`].
pub struct SemanticCache<E: Envelope, R: TeamDekRepo> {
    store: Arc<dyn SemanticStore>,
    sealer: Arc<TeamSealer<E, R>>,
    snapshot: SnapshotHandle,
    clock: Arc<dyn Clock>,
    retention: Arc<dyn RetentionSource>,
    cfg: SemanticConfig,
}

impl<E: Envelope, R: TeamDekRepo> SemanticCache<E, R> {
    pub fn new(
        store: Arc<dyn SemanticStore>,
        sealer: Arc<TeamSealer<E, R>>,
        snapshot: SnapshotHandle,
        clock: Arc<dyn Clock>,
        retention: Arc<dyn RetentionSource>,
        cfg: SemanticConfig,
    ) -> SemanticCache<E, R> {
        SemanticCache {
            store,
            sealer,
            snapshot,
            clock,
            retention,
            cfg,
        }
    }

    fn now_ms(&self) -> u64 {
        u64::try_from(self.clock.now().as_millisecond()).unwrap_or(0)
    }

    async fn find(
        &self,
        p: &Principal,
        req: CacheRequest<'_>,
        controls: &CacheControls,
        embed: Embed<'_>,
    ) -> SemanticLookup {
        if req.bypass.any() {
            return SemanticLookup::miss(MissReason::Bypass);
        }
        if controls.no_cache {
            return SemanticLookup::miss(MissReason::NoCache);
        }
        let snapshot = self.snapshot.load();
        let Some(policy) = group_semantic_policy(&snapshot, p, req.group) else {
            return SemanticLookup::miss(MissReason::NotEnabled);
        };
        let Some(model) = group_name(&snapshot, p, policy.embedding_group) else {
            return SemanticLookup::miss(MissReason::NotEnabled);
        };
        let Some(split) = split_query(req.protocol, req.normalized) else {
            return SemanticLookup::miss(MissReason::NotEnabled);
        };
        if split.query.len() > self.cfg.max_query_bytes {
            return SemanticLookup::miss(MissReason::NotEnabled);
        }
        let Some(vector) = self.embed(&model, &split.query, &embed).await else {
            return SemanticLookup::miss(MissReason::StoreUnavailable);
        };
        let namespace = namespace_of(p.team, &req, &split.context);
        let query = QueryEmbedding {
            id: entry_id(&namespace, &split.query),
            namespace,
            vector,
        };
        let threshold = policy.threshold_milli.score();
        let searched = self
            .store
            .search(
                &query.namespace,
                &query.vector,
                self.cfg.candidates,
                threshold,
            )
            .await;
        let hits = match searched {
            Ok(hits) => hits,
            Err(error) => {
                tracing::warn!(team = %p.team, %error, "semantic cache search failed");
                return SemanticLookup {
                    decision: CacheDecision::Miss(MissReason::StoreUnavailable),
                    embedded: Some(query),
                };
            }
        };
        for hit in hits {
            if hit.score < threshold {
                continue;
            }
            let Some((stored_at_ms, response)) =
                self.open(p, &query.namespace, hit.id, &hit.payload).await
            else {
                continue;
            };
            let too_old = controls.max_age.is_some_and(|max_age| {
                self.now_ms().saturating_sub(stored_at_ms) > u64::from(max_age.get()) * 1000
            });
            if too_old {
                continue;
            }
            let decision = authorize_entry(&snapshot, p, &req, response);
            if matches!(decision, CacheDecision::Hit { .. }) {
                return SemanticLookup {
                    decision,
                    embedded: Some(query),
                };
            }
        }
        SemanticLookup {
            decision: CacheDecision::Miss(MissReason::NotFound),
            embedded: Some(query),
        }
    }

    /// The embedding of `text`; `None` when it fails, does not come back as one usable vector, or
    /// is refused (a budget denial included): the request goes on without the layer.
    async fn embed(&self, model: &str, text: &str, embed: &Embed<'_>) -> Option<Vec<f32>> {
        let reply = embed
            .embedder
            .embed(
                embed.parent,
                model,
                vec![text.to_owned()],
                self.cfg.embed_timeout,
            )
            .await;
        let mut vectors = match reply {
            Ok(reply) => reply.vectors,
            Err(error) => {
                tracing::warn!(%error, "semantic cache embedding failed");
                return None;
            }
        };
        let vector = vectors.pop().filter(|_| vectors.is_empty())?;
        let usable = !vector.is_empty() && vector.iter().all(|v| v.is_finite());
        usable.then_some(vector)
    }

    /// The stored instant and response of a payload sealed for `ns` and `id`; `None` when it does
    /// not open with the team key (including a payload moved from another namespace or id) or does
    /// not decode.
    async fn open(
        &self,
        p: &Principal,
        ns: &Namespace,
        id: EntryId,
        payload: &Bytes,
    ) -> Option<(u64, CachedResponse)> {
        let plain = match self.sealer.open(p.team, &aad(ns, id), payload).await {
            Ok(plain) => plain,
            Err(error) => {
                tracing::warn!(team = %p.team, %error, "semantic entry cannot be opened with the team key");
                return None;
            }
        };
        let (stored_at, body) = plain.split_first_chunk::<STORED_AT_LEN>()?;
        match serde_json::from_slice(body) {
            Ok(response) => Some((u64::from_be_bytes(*stored_at), response)),
            Err(_) => {
                tracing::warn!(team = %p.team, "semantic entry does not decode");
                None
            }
        }
    }

    async fn write(
        &self,
        p: &Principal,
        req: CacheRequest<'_>,
        controls: &CacheControls,
        query: &QueryEmbedding,
        response: &CachedResponse,
    ) {
        if req.bypass.any() || controls.no_store || !response.complete {
            return;
        }
        let snapshot = self.snapshot.load();
        if group_semantic_policy(&snapshot, p, req.group).is_none() {
            return;
        }
        let Some(ttl) = entry_ttl(&snapshot, &*self.retention, p, req.group, controls).await else {
            return;
        };
        let mut plain = self.now_ms().to_be_bytes().to_vec();
        match serde_json::to_vec(response) {
            Ok(json) => plain.extend_from_slice(&json),
            Err(error) => {
                tracing::error!(%error, "semantic entry does not encode");
                return;
            }
        }
        if plain.len() > self.cfg.max_payload_bytes {
            tracing::info!(team = %p.team, bytes = plain.len(), "semantic entry over the size cap, not written");
            return;
        }
        let sealed = match self
            .sealer
            .seal(p.team, &aad(&query.namespace, query.id), &plain)
            .await
        {
            Ok(sealed) => sealed,
            Err(error) => {
                tracing::warn!(team = %p.team, %error, "semantic entry cannot be sealed, not written");
                return;
            }
        };
        let entry = SemanticEntry {
            id: query.id,
            vector: query.vector.clone(),
            payload: Bytes::from(sealed),
            ttl,
        };
        if let Err(error) = self.store.put(&query.namespace, entry).await {
            tracing::warn!(team = %p.team, %error, "semantic entry not written");
        }
    }
}

impl<E: Envelope, R: TeamDekRepo> SemanticLayer for SemanticCache<E, R> {
    fn lookup<'a>(
        &'a self,
        p: &'a Principal,
        req: CacheRequest<'a>,
        controls: &'a CacheControls,
        embed: Embed<'a>,
    ) -> BoxFuture<'a, SemanticLookup> {
        Box::pin(self.find(p, req, controls, embed))
    }

    fn store<'a>(
        &'a self,
        p: &'a Principal,
        req: CacheRequest<'a>,
        controls: &'a CacheControls,
        query: &'a QueryEmbedding,
        response: &'a CachedResponse,
    ) -> BoxFuture<'a, ()> {
        Box::pin(self.write(p, req, controls, query, response))
    }
}

/// A request split into its final question and everything around it.
#[derive(Debug, PartialEq)]
pub struct Split {
    /// The request with the final question blanked: it decides the namespace.
    pub context: Value,
    pub query: String,
}

/// The final question of a request: the last turn must be a user turn made of text only. Any
/// other shape (an image, a tool result, an assistant prefill, a protocol without a question)
/// has no semantic form and skips the layer.
pub fn split_query(protocol: Protocol, body: &Value) -> Option<Split> {
    match protocol {
        Protocol::Chat | Protocol::Messages => last_user_turn(body, "messages"),
        Protocol::Responses => match body.get("input")? {
            Value::String(_) => blank_field(body, "input"),
            _ => last_user_turn(body, "input"),
        },
        Protocol::TextCompletion => blank_field(body, "prompt"),
        _ => None,
    }
}

fn blank_field(body: &Value, field: &str) -> Option<Split> {
    let query = text_of(body.get(field)?)?;
    let mut context = body.clone();
    *context.get_mut(field)? = Value::Null;
    Some(Split { context, query })
}

fn last_user_turn(body: &Value, field: &str) -> Option<Split> {
    let last = body.get(field)?.as_array()?.last()?;
    if last.get("role")?.as_str()? != "user" {
        return None;
    }
    let query = text_of(last.get("content")?)?;
    let mut context = body.clone();
    *context
        .get_mut(field)?
        .as_array_mut()?
        .last_mut()?
        .get_mut("content")? = Value::Null;
    Some(Split { context, query })
}

/// The text of a string or of a list of text parts; `None` for anything else or for blank text.
fn text_of(content: &Value) -> Option<String> {
    let text = match content {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts
            .iter()
            .map(|part| {
                let kind = part.get("type")?.as_str()?;
                if !matches!(kind, "text" | "input_text") {
                    return None;
                }
                part.get("text")?.as_str().map(str::to_owned)
            })
            .collect::<Option<Vec<_>>>()?
            .join("\n"),
        _ => return None,
    };
    (!text.trim().is_empty()).then_some(text)
}

/// The namespace of a request: the team and the digest of the exact-cache key computed over the
/// request with its final question blanked, so every input of the exact key but that question
/// partitions the namespace.
fn namespace_of(team: TeamId, req: &CacheRequest<'_>, context: &Value) -> Namespace {
    let blanked = CacheRequest {
        normalized: context,
        ..*req
    };
    Namespace {
        team,
        digest: cache_key(team, &blanked).digest,
    }
}

fn entry_id(ns: &Namespace, query: &str) -> EntryId {
    let digest = Sha256::new()
        .chain_update(ENTRY_DOMAIN)
        .chain_update(ns.digest)
        .chain_update(query.as_bytes())
        .finalize();
    let mut id = [0u8; ID_LEN];
    for (slot, byte) in id.iter_mut().zip(digest.iter()) {
        *slot = *byte;
    }
    EntryId(id)
}

/// What binds a sealed payload to its namespace and id.
fn aad(ns: &Namespace, id: EntryId) -> Vec<u8> {
    [AAD_DOMAIN, ns.digest.as_slice(), id.0.as_slice()].concat()
}
