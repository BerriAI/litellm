//! The plugin: `pre_call` compresses, `post_call` answers the model's retrieval calls.

use std::collections::BTreeMap;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_domain::cache::cache_ttl;
use litellm_domain::ids::TeamId;
use litellm_domain::platform::compression::bm25;
use litellm_domain::platform::compression::select::{
    Msg, Protected, RETRIEVE_TOOL, Role, Scores, hybrid, plan,
};
use litellm_domain::platform::similarity::cosine;
use litellm_ports::blob::ChunkSealer;
use litellm_ports::cache::RetentionSource;
use litellm_ports::clock::IdGen;
use litellm_ports::compression::OriginalsStore;
use litellm_ports::plugin::{
    CallContextView, HookSet, Plugin, PluginOutcome, PluginResult, ResponseView,
};
use litellm_ports::tokenizer::Tokenizer;
use serde_json::{Value, json};

use super::messages::{self, content_to_text};
use super::{
    CompressionConfig, SavingsSink, ScoreEmbedder, is_retrieval_tool, retrieval_call,
    retrieval_tool,
};
use crate::plugins::rerun::{RerunFailure, RerunModel, Shape, proven_shape};

pub const PLUGIN_ID: &str = "compression_interception";
const EMBED_TEXT_MAX_CHARS: usize = 8_000;
const GONE: &str = "gone: the original content expired and can no longer be retrieved";
const UNKNOWN_KEY: &str = "error: this key names no compressed content of this request";

pub struct CompressionDeps {
    pub store: Arc<dyn OriginalsStore>,
    pub sealer: Arc<dyn ChunkSealer>,
    pub retention: Arc<dyn RetentionSource>,
    pub tokenizer: Arc<dyn Tokenizer>,
    pub embedder: Option<Arc<dyn ScoreEmbedder>>,
    pub rerun: Arc<dyn RerunModel>,
    pub savings: Arc<dyn SavingsSink>,
    pub ids: Arc<dyn IdGen>,
}

pub struct CompressionPlugin {
    deps: CompressionDeps,
    config: CompressionConfig,
}

impl CompressionPlugin {
    pub fn new(deps: CompressionDeps, config: CompressionConfig) -> CompressionPlugin {
        CompressionPlugin { deps, config }
    }

    fn aad(ctx: &CallContextView, team: TeamId, call: &str) -> Vec<u8> {
        format!("lgw:cmp:{team}:{}:{call}", ctx.principal.key_id).into_bytes()
    }

    async fn embedding_scores(
        &self,
        ctx: &CallContextView,
        query: &str,
        msgs: &[Msg],
    ) -> Option<Vec<f64>> {
        let embedder = self.deps.embedder.as_ref()?;
        let clip = |text: &str| text.chars().take(EMBED_TEXT_MAX_CHARS).collect::<String>();
        let texts: Vec<String> = std::iter::once(clip(query))
            .chain(msgs.iter().map(|m| clip(&m.text)))
            .collect();
        let vectors = match embedder.embed(ctx, texts).await {
            Ok(vectors) if vectors.len() == msgs.len() + 1 => vectors,
            Ok(_) => {
                tracing::warn!(event = "compression_embedding_mismatch");
                return None;
            }
            Err(error) => {
                tracing::warn!(event = "compression_embedding_failed", %error);
                return None;
            }
        };
        let (query_vector, rest) = vectors.split_first()?;
        Some(
            rest.iter()
                .map(|vector| cosine(query_vector, vector).map_or(0.0, f64::from))
                .collect(),
        )
    }

    async fn compress(&self, ctx: &mut CallContextView) -> PluginOutcome {
        // The retrieval rerun needs the whole response, which a stream does not have.
        if ctx.request.get("stream").and_then(Value::as_bool) == Some(true) {
            return PluginOutcome::CONTINUE;
        }
        if proven_shape(&ctx.request) != Some(Shape::Messages) {
            return PluginOutcome::CONTINUE;
        }
        let request_tools = ctx.request.get("tools").and_then(Value::as_array);
        if request_tools.is_some_and(|tools| tools.iter().any(is_retrieval_tool)) {
            return PluginOutcome::CONTINUE;
        }
        let (Some(team), Some(org)) = (ctx.principal.team_id, ctx.principal.org_id) else {
            return PluginOutcome::CONTINUE;
        };
        let count = |text: &str| self.deps.tokenizer.count(text);
        let msgs = match messages::parse(&ctx.request, count) {
            Some(Ok(msgs)) => msgs,
            Some(Err(error)) => {
                tracing::warn!(event = "compression_tokenizer_failed", %error);
                return PluginOutcome::CONTINUE;
            }
            None => return PluginOutcome::CONTINUE,
        };
        let before: u64 = msgs.iter().map(|m| m.tokens).sum();
        if before <= self.config.trigger() {
            return PluginOutcome::CONTINUE;
        }
        let limits = match self.deps.retention.limits(org, team).await {
            Ok(limits) => limits,
            Err(error) => {
                tracing::warn!(event = "compression_retention_unreadable", %error);
                return PluginOutcome::CONTINUE;
            }
        };
        let Some(ttl) = cache_ttl(self.config.ttl(), &limits) else {
            return PluginOutcome::CONTINUE;
        };
        let query = msgs
            .iter()
            .rev()
            .find(|m| m.role == Role::User)
            .map_or("", |m| m.text.as_str());
        let texts: Vec<String> = msgs.iter().map(|m| m.text.clone()).collect();
        let lexical = bm25::score(query, &texts, bm25::K1, bm25::B);
        let scores = match self.embedding_scores(ctx, query, &msgs).await {
            Some(semantic) => hybrid(&lexical, &semantic),
            None => Scores(lexical),
        };
        let protected = Protected::of(&msgs);
        let Ok(chosen) = plan(
            &msgs,
            self.config.trigger(),
            self.config.target(),
            &protected,
            &scores,
        ) else {
            return PluginOutcome::CONTINUE;
        };
        if chosen.stubs.is_empty() && chosen.dropped.is_empty() && chosen.truncate.is_empty() {
            return PluginOutcome::CONTINUE;
        }
        let originals_json: Vec<Value> = ctx
            .request
            .get("messages")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let compressed = messages::apply(&originals_json, &msgs, &chosen);
        let call = self.deps.ids.ulid().to_string();
        if !compressed.originals.is_empty()
            && !self
                .store_originals(ctx, team, &call, &compressed.originals, ttl)
                .await
        {
            return PluginOutcome::CONTINUE;
        }
        let after: Option<u64> = compressed
            .messages
            .iter()
            .map(|m| {
                self.deps
                    .tokenizer
                    .count(&content_to_text(m.get("content").unwrap_or(&Value::Null)))
                    .ok()
            })
            .sum();
        if let Some(map) = ctx.request.as_object_mut() {
            map.insert("messages".to_owned(), Value::Array(compressed.messages));
            if !compressed.originals.is_empty() {
                let keys: Vec<String> = compressed.originals.keys().cloned().collect();
                let tool = retrieval_tool(&keys, &call);
                match map.get_mut("tools").and_then(Value::as_array_mut) {
                    Some(tools) => tools.push(tool),
                    None => {
                        map.insert("tools".to_owned(), Value::Array(vec![tool]));
                    }
                }
            }
        }
        if let Some(after) = after {
            self.deps
                .savings
                .record(ctx, &call, before.saturating_sub(after));
        }
        PluginOutcome::MODIFY
    }

    /// Seals and stores the originals; `false` when that failed, so the request goes out as it came.
    async fn store_originals(
        &self,
        ctx: &CallContextView,
        team: TeamId,
        call: &str,
        originals: &BTreeMap<String, String>,
        ttl: std::time::Duration,
    ) -> bool {
        let Ok(plain) = serde_json::to_vec(&json!({ "originals": originals })) else {
            return false;
        };
        let sealed = match self
            .deps
            .sealer
            .seal(team, &Self::aad(ctx, team, call), &plain)
            .await
        {
            Ok(sealed) => sealed,
            Err(error) => {
                tracing::warn!(event = "compression_seal_failed", %error);
                return false;
            }
        };
        match self.deps.store.put(team, call, &sealed, ttl).await {
            Ok(()) => true,
            Err(error) => {
                tracing::warn!(event = "compression_store_failed", %error);
                false
            }
        }
    }

    /// The originals of `call`: `Ok(None)` once they expired, an error when they cannot be read.
    async fn load_originals(
        &self,
        ctx: &CallContextView,
        team: TeamId,
        call: &str,
    ) -> Result<Option<BTreeMap<String, String>>, ()> {
        let sealed = match self.deps.store.get(team, call).await {
            Ok(Some(sealed)) => sealed,
            Ok(None) => return Ok(None),
            Err(error) => {
                tracing::warn!(event = "compression_store_failed", %error);
                return Err(());
            }
        };
        let plain = match self
            .deps
            .sealer
            .open(team, &Self::aad(ctx, team, call), &sealed)
            .await
        {
            Ok(plain) => plain,
            // Sealed under another key or call: for this caller it is as good as gone.
            Err(_) => return Ok(None),
        };
        let parsed: Value = serde_json::from_slice(&plain).map_err(|_| ())?;
        let map = parsed
            .get("originals")
            .and_then(Value::as_object)
            .ok_or(())?
            .iter()
            .filter_map(|(key, text)| Some((key.clone(), text.as_str()?.to_owned())))
            .collect();
        Ok(Some(map))
    }

    async fn answer_retrievals(
        &self,
        ctx: &CallContextView,
        out: &mut ResponseView,
    ) -> PluginOutcome {
        let Some(call) = retrieval_call(&ctx.request) else {
            return PluginOutcome::CONTINUE;
        };
        let Some(team) = ctx.principal.team_id else {
            return PluginOutcome::CONTINUE;
        };
        let mut request = ctx.request.clone();
        let mut originals: Option<Option<BTreeMap<String, String>>> = None;
        let mut changed = false;
        for part in 1..=self.config.max_reruns() {
            let Some(asked) = retrievals_of(&out.body) else {
                return if changed {
                    PluginOutcome::MODIFY
                } else {
                    PluginOutcome::CONTINUE
                };
            };
            if originals.is_none() {
                match self.load_originals(ctx, team, &call).await {
                    Ok(loaded) => originals = Some(loaded),
                    Err(()) => {
                        return PluginOutcome::reject(
                            503,
                            "compression_unavailable".to_owned(),
                            "compressed content cannot be retrieved right now".to_owned(),
                            None,
                        );
                    }
                }
            }
            let results: Vec<Value> = asked
                .iter()
                .map(|(id, key)| result_block(id, key, originals.as_ref().and_then(Option::as_ref)))
                .collect();
            let assistant = out.body.get("content").cloned().unwrap_or(Value::Null);
            push_exchange(&mut request, assistant, results);
            match self.deps.rerun.rerun(ctx, request.clone(), part).await {
                Ok(body) => {
                    out.body = body;
                    changed = true;
                }
                Err(failure) => return rerun_rejection(failure),
            }
        }
        if retrievals_of(&out.body).is_some() {
            return PluginOutcome::reject(
                502,
                "compression_retrieval_limit".to_owned(),
                "the model kept asking for compressed content".to_owned(),
                None,
            );
        }
        PluginOutcome::MODIFY
    }
}

/// The `(tool_use id, key)` of every retrieval call in a response, `None` when it has none or
/// asks for any other tool as well (the client cannot answer ours, nor we its).
fn retrievals_of(body: &Value) -> Option<Vec<(String, String)>> {
    let blocks = body.get("content")?.as_array()?;
    let uses: Vec<&Value> = blocks
        .iter()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_use"))
        .collect();
    if uses.is_empty()
        || uses
            .iter()
            .any(|b| b.get("name").and_then(Value::as_str) != Some(RETRIEVE_TOOL))
    {
        return None;
    }
    Some(
        uses.iter()
            .map(|b| {
                (
                    b.get("id")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    b.pointer("/input/key")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                )
            })
            .collect(),
    )
}

fn result_block(
    tool_use_id: &str,
    key: &str,
    originals: Option<&BTreeMap<String, String>>,
) -> Value {
    let (content, is_error) = match originals {
        None => (GONE.to_owned(), true),
        Some(map) => match map.get(key) {
            Some(text) => (text.clone(), false),
            None => (UNKNOWN_KEY.to_owned(), true),
        },
    };
    json!({
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": content,
        "is_error": is_error,
    })
}

fn push_exchange(request: &mut Value, assistant: Value, results: Vec<Value>) {
    if let Some(messages) = request.get_mut("messages").and_then(Value::as_array_mut) {
        messages.push(json!({ "role": "assistant", "content": assistant }));
        messages.push(json!({ "role": "user", "content": results }));
    }
}

fn rerun_rejection(failure: RerunFailure) -> PluginOutcome {
    let (status, code) = match failure {
        RerunFailure::BudgetDenied => (402, "budget_exceeded"),
        RerunFailure::Cancelled => (499, "cancelled"),
        RerunFailure::Failed => (502, "compression_rerun_failed"),
    };
    PluginOutcome::reject(status, code.to_owned(), failure.to_string(), None)
}

impl Plugin for CompressionPlugin {
    fn id(&self) -> &str {
        PLUGIN_ID
    }

    fn hooks(&self) -> HookSet {
        HookSet {
            pre_call: true,
            post_call: true,
            ..HookSet::default()
        }
    }

    fn pre_call<'a>(&'a self, ctx: &'a mut CallContextView) -> BoxFuture<'a, PluginResult> {
        Box::pin(async move { Ok(self.compress(ctx).await) })
    }

    fn post_call<'a>(
        &'a self,
        ctx: &'a CallContextView,
        out: &'a mut ResponseView,
    ) -> BoxFuture<'a, PluginResult> {
        Box::pin(async move { Ok(self.answer_retrievals(ctx, out).await) })
    }
}
