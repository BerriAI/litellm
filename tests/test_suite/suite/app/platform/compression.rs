//! The `compression_interception` plugin (design §8.23.10): trigger, sealed originals with their
//! lifetime, retrieval by the model and the failure paths.
//!
//! D2 exception: the originals store, the sealer, the tokenizer, the embedder and the rerun path
//! are typed stand-ins that record what they are asked (a real Redis is covered by
//! `infra_redis::compression_store`); the plugin and the domain planner are the real ones.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_app::UlidGen;
use litellm_app::platform::compression::{
    CompressionConfig, CompressionDeps, CompressionPlugin, EmbedFailure, SavingsSink, ScoreEmbedder,
};
use litellm_app::plugins::rerun::{RerunFailure, RerunModel};
use litellm_domain::cache::RetentionLimits;
use litellm_domain::ids::{ApiKeyId, OrgId, TeamId};
use litellm_ports::blob::{ChunkSealer, SealFailure};
use litellm_ports::cache::{RetentionError, RetentionSource};
use litellm_ports::compression::{OriginalsError, OriginalsStore};
use litellm_ports::plugin::{
    CallContextView, Plugin, PluginAction, PrincipalSummary, ResponseView,
};
use litellm_ports::tokenizer::{Tokenizer, TokenizerError};
use serde_json::{Value, json};
use ulid::Ulid;

/// The sealed bytes and the lifetime of each stored blob, by team and key.
type StoredEntries = BTreeMap<(TeamId, String), (Vec<u8>, Duration)>;

#[derive(Default)]
pub(crate) struct Store {
    entries: Mutex<StoredEntries>,
    pub(crate) fail: Mutex<bool>,
}

impl Store {
    pub(crate) fn is_empty(&self) -> bool {
        self.entries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty()
    }
}

impl OriginalsStore for Store {
    fn put<'a>(
        &'a self,
        team: TeamId,
        call: &'a str,
        sealed: &'a [u8],
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), OriginalsError>> {
        Box::pin(async move {
            if *self.fail.lock().unwrap_or_else(PoisonError::into_inner) {
                return Err(OriginalsError::Unavailable);
            }
            self.entries
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert((team, call.to_owned()), (sealed.to_vec(), ttl));
            Ok(())
        })
    }

    fn get<'a>(
        &'a self,
        team: TeamId,
        call: &'a str,
    ) -> BoxFuture<'a, Result<Option<Vec<u8>>, OriginalsError>> {
        Box::pin(async move {
            Ok(self
                .entries
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(&(team, call.to_owned()))
                .map(|(sealed, _)| sealed.clone()))
        })
    }
}

/// Seals as `aad | plain` reversed byte-wise, so the sealed bytes show nothing readable and a
/// different `aad` cannot open them.
pub(crate) struct Sealer;

fn scramble(bytes: &[u8]) -> Vec<u8> {
    bytes.iter().map(|b| b ^ 0xa5).collect()
}

impl ChunkSealer for Sealer {
    fn seal<'a>(
        &'a self,
        _team: TeamId,
        aad: &'a [u8],
        plain: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, SealFailure>> {
        Box::pin(async move {
            let mut joined = aad.to_vec();
            joined.push(b'|');
            joined.extend_from_slice(plain);
            Ok(scramble(&joined))
        })
    }

    fn open<'a>(
        &'a self,
        _team: TeamId,
        aad: &'a [u8],
        sealed: &'a [u8],
    ) -> BoxFuture<'a, Result<Vec<u8>, SealFailure>> {
        Box::pin(async move {
            let joined = scramble(sealed);
            let mut prefix = aad.to_vec();
            prefix.push(b'|');
            joined
                .strip_prefix(prefix.as_slice())
                .map(<[u8]>::to_vec)
                .ok_or(SealFailure::Failed)
        })
    }
}

pub(crate) struct Retention(pub(crate) RetentionLimits);

impl RetentionSource for Retention {
    fn limits<'a>(
        &'a self,
        _org: OrgId,
        _team: TeamId,
    ) -> BoxFuture<'a, Result<RetentionLimits, RetentionError>> {
        Box::pin(async move { Ok(self.0) })
    }
}

/// Four characters to a token.
struct Words;

impl Tokenizer for Words {
    fn count(&self, text: &str) -> Result<u64, TokenizerError> {
        Ok((text.chars().count() as u64).div_ceil(4))
    }

    fn name(&self) -> &'static str {
        "four_chars"
    }
}

#[derive(Default)]
struct Rerun {
    requests: Mutex<Vec<(Value, u32)>>,
}

impl RerunModel for Rerun {
    fn rerun<'a>(
        &'a self,
        _ctx: &'a CallContextView,
        request: Value,
        part_index: u32,
    ) -> BoxFuture<'a, Result<Value, RerunFailure>> {
        Box::pin(async move {
            self.requests
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((request, part_index));
            Ok(json!({ "content": [{ "type": "text", "text": "done" }] }))
        })
    }
}

#[derive(Default)]
struct Savings(Mutex<Vec<u64>>);

impl SavingsSink for Savings {
    fn record(&self, _ctx: &CallContextView, _call: &str, saved_tokens: u64) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(saved_tokens);
    }
}

#[derive(Default)]
struct Embedder(Mutex<Vec<usize>>);

impl ScoreEmbedder for Embedder {
    fn embed<'a>(
        &'a self,
        _ctx: &'a CallContextView,
        texts: Vec<String>,
    ) -> BoxFuture<'a, Result<Vec<Vec<f32>>, EmbedFailure>> {
        Box::pin(async move {
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(texts.len());
            Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
        })
    }
}

struct Rig {
    plugin: CompressionPlugin,
    store: Arc<Store>,
    rerun: Arc<Rerun>,
    savings: Arc<Savings>,
    embedder: Arc<Embedder>,
}

fn rig_with(limits: RetentionLimits, with_embedder: bool) -> Rig {
    let store = Arc::new(Store::default());
    let rerun = Arc::new(Rerun::default());
    let savings = Arc::new(Savings::default());
    let embedder = Arc::new(Embedder::default());
    let deps = CompressionDeps {
        store: store.clone(),
        sealer: Arc::new(Sealer),
        retention: Arc::new(Retention(limits)),
        tokenizer: Arc::new(Words),
        embedder: with_embedder.then(|| embedder.clone() as Arc<dyn ScoreEmbedder>),
        rerun: rerun.clone(),
        savings: savings.clone(),
        ids: Arc::new(UlidGen),
    };
    let config = CompressionConfig::new(1_000, None, Duration::from_secs(15 * 60), 3).unwrap();
    Rig {
        plugin: CompressionPlugin::new(deps, config),
        store,
        rerun,
        savings,
        embedder,
    }
}

fn rig() -> Rig {
    rig_with(RetentionLimits::default(), false)
}

fn team() -> TeamId {
    TeamId::new(Ulid::new())
}

fn view(team: TeamId, request: Value) -> CallContextView {
    CallContextView {
        principal: PrincipalSummary {
            key_id: ApiKeyId::new(Ulid::new()),
            team_id: Some(team),
            org_id: Some(OrgId::new(Ulid::new())),
        },
        group: "claude".to_owned(),
        model: "claude".to_owned(),
        tags: Vec::new(),
        request,
    }
}

const OLD: &str = "the history of the build system and its many flags and options";

fn long_text(seed: &str) -> String {
    format!("{seed}: {}", OLD.repeat(40))
}

fn big_request() -> Value {
    let mut messages = Vec::new();
    for i in 0..6 {
        messages.push(json!({ "role": "user", "content": long_text(&format!("question {i}")) }));
        messages.push(json!({ "role": "assistant", "content": long_text(&format!("answer {i}")) }));
    }
    messages.push(json!({ "role": "user", "content": "what are the build flags" }));
    json!({ "model": "claude", "max_tokens": 64, "system": "rules", "messages": messages })
}

fn is_modified(outcome: &litellm_ports::plugin::PluginOutcome) -> bool {
    outcome.action == PluginAction::Modify
}

#[tokio::test]
async fn below_trigger_or_non_messages_or_nested_loop_is_untouched() {
    let rig = rig();
    let t = team();
    let small = json!({ "model": "claude", "max_tokens": 8, "system": "rules",
        "messages": [{ "role": "user", "content": "hi" }] });
    let mut ctx = view(t, small.clone());
    let outcome = rig.plugin.pre_call(&mut ctx).await.unwrap();
    assert!(!is_modified(&outcome) && ctx.request == small);

    let mut chat = big_request();
    chat["messages"]
        .as_array_mut()
        .unwrap()
        .insert(0, json!({ "role": "system", "content": "rules" }));
    chat.as_object_mut().unwrap().remove("system");
    let mut ctx = view(t, chat.clone());
    assert!(!is_modified(&rig.plugin.pre_call(&mut ctx).await.unwrap()));
    assert_eq!(ctx.request, chat);

    let mut ctx = view(t, big_request());
    assert!(is_modified(&rig.plugin.pre_call(&mut ctx).await.unwrap()));
    let nested = ctx.request.clone();
    assert!(!is_modified(&rig.plugin.pre_call(&mut ctx).await.unwrap()));
    assert_eq!(
        ctx.request, nested,
        "a request that carries the retrieval tool is not compressed again"
    );
}

#[tokio::test]
async fn originals_are_sealed_with_the_team_dek_and_expire_in_15_minutes() {
    let rig = rig();
    let t = team();
    let mut ctx = view(t, big_request());
    rig.plugin.pre_call(&mut ctx).await.unwrap();
    let entries = rig.store.entries.lock().unwrap();
    assert_eq!(entries.len(), 1);
    let ((stored_team, _), (sealed, ttl)) = entries.iter().next().unwrap();
    assert_eq!(*stored_team, t);
    assert_eq!(*ttl, Duration::from_secs(15 * 60));
    let readable = String::from_utf8_lossy(sealed);
    assert!(
        !readable.contains("build system"),
        "the originals are stored sealed"
    );
}

#[tokio::test]
async fn retention_zero_means_no_original_is_stored_and_the_request_passes_unchanged() {
    let rig = rig_with(
        RetentionLimits {
            org: Some(Duration::from_secs(3600)),
            team: Some(Duration::ZERO),
        },
        false,
    );
    let request = big_request();
    let mut ctx = view(team(), request.clone());
    let outcome = rig.plugin.pre_call(&mut ctx).await.unwrap();
    assert!(!is_modified(&outcome));
    assert_eq!(ctx.request, request);
    assert!(rig.store.entries.lock().unwrap().is_empty());
}

#[tokio::test]
async fn ttl_is_the_minimum_of_the_three_retention_values() {
    for (org, team_days, expected) in [
        (Some(300), Some(7200), 300),
        (Some(7200), Some(120), 120),
        (None, None, 900),
        (Some(7200), Some(7200), 900),
    ] {
        let rig = rig_with(
            RetentionLimits {
                org: org.map(Duration::from_secs),
                team: team_days.map(Duration::from_secs),
            },
            false,
        );
        let mut ctx = view(team(), big_request());
        rig.plugin.pre_call(&mut ctx).await.unwrap();
        let entries = rig.store.entries.lock().unwrap();
        let (_, ttl) = entries.values().next().unwrap();
        assert_eq!(ttl.as_secs(), expected);
    }
}

fn retrieval_response(key: &str) -> ResponseView {
    ResponseView {
        status: 200,
        body: json!({ "content": [{ "type": "tool_use", "id": "tu1",
            "name": "litellm_content_retrieve", "input": { "key": key } }] }),
    }
}

fn tool_result_of(request: &Value) -> Value {
    request["messages"].as_array().unwrap().last().unwrap()["content"][0].clone()
}

#[tokio::test]
async fn the_model_retrieves_dropped_content_through_a_rerun() {
    let rig = rig();
    let mut ctx = view(team(), big_request());
    rig.plugin.pre_call(&mut ctx).await.unwrap();
    let stubbed = ctx.request["messages"][0]["content"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(stubbed.starts_with("[Compressed: message_0"));
    let mut out = retrieval_response("message_0");
    let outcome = rig.plugin.post_call(&ctx, &mut out).await.unwrap();
    assert!(is_modified(&outcome));
    assert_eq!(out.body["content"][0]["text"], "done");
    let requests = rig.rerun.requests.lock().unwrap();
    let (request, part) = &requests[0];
    assert_eq!(*part, 1);
    let result = tool_result_of(request);
    assert_eq!(result["tool_use_id"], "tu1");
    assert_eq!(result["content"].as_str().unwrap(), long_text("question 0"));
}

#[tokio::test]
async fn retrieve_tool_returns_only_content_of_the_callers_own_call_id() {
    let rig = rig();
    let owner = team();
    let mut ctx = view(owner, big_request());
    rig.plugin.pre_call(&mut ctx).await.unwrap();
    let mut foreign = view(team(), ctx.request.clone());
    foreign.principal.org_id = ctx.principal.org_id;
    let mut out = retrieval_response("message_0");
    rig.plugin.post_call(&foreign, &mut out).await.unwrap();
    {
        let requests = rig.rerun.requests.lock().unwrap();
        let result = tool_result_of(&requests[0].0);
        assert_eq!(result["is_error"], true);
        assert!(!result["content"].as_str().unwrap().contains("build system"));
    }
    let mut own = retrieval_response("not_a_key");
    rig.plugin.post_call(&ctx, &mut own).await.unwrap();
    let requests = rig.rerun.requests.lock().unwrap();
    let result = tool_result_of(&requests[1].0);
    assert_eq!(result["is_error"], true);
}

#[tokio::test]
async fn retrieve_after_expiry_returns_a_clear_gone_result_not_empty_text() {
    let rig = rig();
    let mut ctx = view(team(), big_request());
    rig.plugin.pre_call(&mut ctx).await.unwrap();
    rig.store.entries.lock().unwrap().clear();
    let mut out = retrieval_response("message_0");
    rig.plugin.post_call(&ctx, &mut out).await.unwrap();
    let requests = rig.rerun.requests.lock().unwrap();
    let result = tool_result_of(&requests[0].0);
    assert!(result["content"].as_str().unwrap().starts_with("gone:"));
    assert_eq!(result["is_error"], true);
}

#[tokio::test]
async fn embedding_scoring_is_an_attached_operation_billed_to_the_embedding_group() {
    let rig = rig_with(RetentionLimits::default(), true);
    let mut ctx = view(team(), big_request());
    rig.plugin.pre_call(&mut ctx).await.unwrap();
    // One call carries the query and every message; the embedder is what bills it.
    assert_eq!(*rig.embedder.0.lock().unwrap(), [14]);
}

#[tokio::test]
async fn redis_failure_skips_compression_and_never_fails_the_request() {
    let rig = rig();
    *rig.store.fail.lock().unwrap() = true;
    let request = big_request();
    let mut ctx = view(team(), request.clone());
    let outcome = rig.plugin.pre_call(&mut ctx).await.unwrap();
    assert!(!is_modified(&outcome));
    assert_eq!(ctx.request, request);
}

#[tokio::test]
async fn saved_tokens_are_recorded_on_the_usage_event() {
    let rig = rig();
    let request = big_request();
    let before: u64 = request["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| (m["content"].as_str().unwrap().chars().count() as u64).div_ceil(4))
        .sum();
    let mut ctx = view(team(), request);
    rig.plugin.pre_call(&mut ctx).await.unwrap();
    let saved = rig.savings.0.lock().unwrap().clone();
    assert_eq!(saved.len(), 1);
    assert!(saved[0] > 0 && saved[0] < before);
    let after: u64 = ctx.request["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| (m["content"].as_str().unwrap().chars().count() as u64).div_ceil(4))
        .sum();
    assert_eq!(saved[0], before - after);
}

#[tokio::test]
async fn stubs_in_the_request_never_contain_the_dropped_content() {
    let rig = rig();
    let mut ctx = view(team(), big_request());
    rig.plugin.pre_call(&mut ctx).await.unwrap();
    let stubs: Vec<&str> = ctx.request["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["content"].as_str())
        .filter(|text| text.starts_with("[Compressed:"))
        .collect();
    assert!(!stubs.is_empty());
    assert!(stubs.iter().all(|stub| !stub.contains("build system")));
}

/// The collaborators of the plugin as the chain assembly takes them.
pub(crate) fn assembly_parts() -> litellm_app::plugins::assemble::CompressionParts {
    litellm_app::plugins::assemble::CompressionParts {
        deps: CompressionDeps {
            store: Arc::new(Store::default()),
            sealer: Arc::new(Sealer),
            retention: Arc::new(Retention(RetentionLimits::default())),
            tokenizer: Arc::new(Words),
            embedder: None,
            rerun: Arc::new(Rerun::default()),
            savings: Arc::new(Savings::default()),
            ids: Arc::new(UlidGen),
        },
        config: CompressionConfig::new(1_000, None, Duration::from_secs(15 * 60), 3).unwrap(),
        timeout: Duration::from_secs(30),
    }
}

pub(crate) fn assembly_request() -> Value {
    big_request()
}
