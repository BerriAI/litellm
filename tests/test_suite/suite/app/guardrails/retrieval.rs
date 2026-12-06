//! The retrieve tool of a compressing guardrail (design §8.20.10): the originals of the shortened
//! texts are kept sealed for the caller, the request offers the tool, and the gateway answers the
//! model's calls of it from them.
//!
//! D2 exception: the originals store, the sealer, the retention source and the rerun path are the
//! typed stand-ins of the compression plugin tests (a real Redis is covered by
//! `infra_redis::compression_store`); the plugin, the runner, the vault and the views are real.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_app::UlidGen;
use litellm_app::guardrails::plugin::{GuardrailPlugin, GuardrailPluginSpec};
use litellm_app::guardrails::retrieval::{Retrieval, RetrievalBackend, RetrievalSettings};
use litellm_app::guardrails::runner::{GuardrailInstance, GuardrailRunner, RequestModels};
use litellm_app::plugins::rerun::{RerunFailure, RerunModel};
use litellm_domain::cache::RetentionLimits;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::{DriverFailure, FailurePolicy};
use litellm_domain::guardrails::input::{RequestFacts, ScanScope};
use litellm_domain::guardrails::mounts::{FrozenMember, MountSource};
use litellm_domain::guardrails::retrieve::{RetrieveTool, content_hash, retrieval_id_of};
use litellm_domain::guardrails::verdict::{GuardrailEdits, TextEdit, Verdict};
use litellm_domain::ids::{ApiKeyId, GuardrailId, ModelGroupId, OrgId, TeamId};
use litellm_domain::integrations::IntegrationScope;
use litellm_infra_guardrails_core::StaticGuardrailRegistry;
use litellm_ports::alerting::{AlertWriteError, OpsAlert, OpsAlertWriter};
use litellm_ports::clock::Clock;
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ModelCallError,
    ModelCallReply, ModelCallRequest, ModelCaller, PiiVault, ResolvedGuardrail, Unmetered,
};
use litellm_ports::integration::ConfigError;
use litellm_ports::plugin::{
    CallContextView, Plugin, PluginAction, PrincipalSummary, ResponseView,
};
use litellm_ports::provider::Protocol;
use litellm_ports::telemetry::NoopServiceMetrics;
use litellm_test_suite::fake_guardrail_vendor::LoopbackEgressProvider;
use serde_json::{Value, json};
use ulid::Ulid;

use crate::app::platform::compression::{Retention, Sealer, Store};

const BULK: &str = "the history of the build system and its many flags and options";

fn bulk() -> String {
    BULK.repeat(30)
}

/// Replaces every text that holds `BULK` by a short one with the marker of `RetrieveTool::Headroom`
/// and asks for the tool, the way a compressing driver does.
struct Compressing {
    adds_tools: bool,
    calls: Arc<AtomicUsize>,
}

impl GuardrailDriver for Compressing {
    fn name(&self) -> &'static str {
        "retrieval_probe"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            modify: true,
            adds_tools: self.adds_tools,
            ..Capabilities::default()
        }
    }

    fn retrieve_tool(&self, _cfg: &ResolvedGuardrail) -> Option<RetrieveTool> {
        Some(RetrieveTool::Headroom)
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::InProcess)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let texts: Vec<TextEdit> = cx
                .input
                .texts
                .iter()
                .filter(|t| t.text.contains(BULK))
                .map(|t| TextEdit {
                    path: t.path.clone(),
                    span: None,
                    replacement: format!(
                        "short{}",
                        RetrieveTool::Headroom.marker(&content_hash(&t.text))
                    ),
                })
                .collect();
            if texts.is_empty() {
                return Ok(Verdict::Allow);
            }
            Ok(Verdict::Modify(GuardrailEdits {
                texts,
                retrieval: Some(RetrieveTool::Headroom),
                ..GuardrailEdits::default()
            }))
        })
    }

    fn validate<'a>(
        &'a self,
        _cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async { Ok(()) })
    }
}

struct NoModels;

impl ModelCaller for NoModels {
    fn call<'a>(
        &'a self,
        _group: &'a str,
        _req: ModelCallRequest,
    ) -> BoxFuture<'a, Result<ModelCallReply, ModelCallError>> {
        Box::pin(async { Err(ModelCallError::Unavailable) })
    }
}

struct NoAlerts;

impl OpsAlertWriter for NoAlerts {
    fn emit<'a>(&'a self, _a: &'a OpsAlert) -> BoxFuture<'a, Result<(), AlertWriteError>> {
        Box::pin(async { Ok(()) })
    }
}

struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> Timestamp {
        Timestamp::from_microsecond(1_788_000_000_000_000).unwrap()
    }
}

/// The model of the reruns: the answers it gives in turn, then the last one for ever.
struct Rerun {
    requests: Mutex<Vec<(Value, u32)>>,
    replies: Mutex<VecDeque<Value>>,
    last: Value,
}

impl Rerun {
    fn answering(replies: Vec<Value>, last: Value) -> Arc<Rerun> {
        Arc::new(Rerun {
            requests: Mutex::default(),
            replies: Mutex::new(replies.into()),
            last,
        })
    }

    fn requests(&self) -> Vec<(Value, u32)> {
        self.requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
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
            Ok(self
                .replies
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .pop_front()
                .unwrap_or_else(|| self.last.clone()))
        })
    }
}

fn gid() -> GuardrailId {
    GuardrailId::new(Ulid::from_parts(1, 1))
}

fn principal(key: u64, team: u64) -> PrincipalSummary {
    PrincipalSummary {
        key_id: ApiKeyId::new(Ulid::from_parts(key, 1)),
        team_id: Some(TeamId::new(Ulid::from_parts(team, 2))),
        org_id: Some(OrgId::new(Ulid::from_parts(1, 3))),
    }
}

struct Rig {
    backend: Arc<RetrievalBackend>,
    store: Arc<Store>,
    rerun: Arc<Rerun>,
    calls: Arc<AtomicUsize>,
    runner: Arc<GuardrailRunner>,
}

fn rig_with(adds_tools: bool, rerun: Arc<Rerun>) -> Rig {
    let calls = Arc::new(AtomicUsize::new(0));
    let driver: Arc<dyn GuardrailDriver> = Arc::new(Compressing {
        adds_tools,
        calls: Arc::clone(&calls),
    });
    let registry = StaticGuardrailRegistry::new()
        .register(&["retrieval_probe"], driver)
        .unwrap();
    let runner = Arc::new(GuardrailRunner::new(
        Arc::new(registry),
        Arc::new(LoopbackEgressProvider::new()),
        Arc::new(NoAlerts),
        Arc::new(NoopServiceMetrics),
        Arc::new(FixedClock),
    ));
    let store = Arc::new(Store::default());
    let backend = Arc::new(RetrievalBackend::new(
        (store.clone(), Arc::new(Sealer)),
        Arc::new(Retention(RetentionLimits::default())),
        (Arc::new(UlidGen), rerun.clone()),
        RetrievalSettings {
            ttl: Duration::from_secs(15 * 60),
            max_reruns: 3,
            timeout: Duration::from_secs(60),
        },
    ));
    Rig {
        backend,
        store,
        rerun,
        calls,
        runner,
    }
}

fn rig() -> Rig {
    rig_with(true, Rerun::answering(Vec::new(), final_chat_answer()))
}

fn spec(protocol: Protocol) -> GuardrailPluginSpec {
    GuardrailPluginSpec {
        name: "compress".to_owned(),
        member: FrozenMember {
            guardrail: gid(),
            sources: vec![MountSource::Org],
            priority: 0,
            run_in_parallel: false,
            scan_raw_request: false,
        },
        instance: GuardrailInstance {
            cfg: ResolvedGuardrail {
                id: gid(),
                driver: "retrieval_probe".to_owned(),
                config: json!({}),
                secrets: BTreeMap::new(),
            },
            scope: IntegrationScope::Global,
            endpoint: None,
            credential: None,
            failure: FailurePolicy::default(),
            scan: ScanScope::default(),
            models: RequestModels(Arc::new(NoModels)),
            request: RequestFacts::default(),
            vault: PiiVault::default(),
        },
        modes: BTreeSet::from([Mode::PreCall]),
        protocol,
        model: ModelGroupId::new(Ulid::from_parts(1, 1)),
        streaming: false,
        pre_attached: false,
        metered: false,
    }
}

/// The plugin for `who` that serves the tool, `None` for one that cannot (a stream).
fn plugin_for(
    rig: &Rig,
    protocol: Protocol,
    who: &PrincipalSummary,
    serves: bool,
) -> GuardrailPlugin {
    let plugin = GuardrailPlugin::new(Arc::clone(&rig.runner), spec(protocol)).unwrap();
    if !serves {
        return plugin;
    }
    let retrieval = Retrieval::new(
        Arc::clone(&rig.backend),
        who.clone(),
        (RetrieveTool::Headroom, protocol),
    )
    .unwrap();
    plugin.with_retrieval(retrieval)
}

fn chat_request(text: &str) -> Value {
    json!({
        "model": "gpt-group",
        "messages": [{ "role": "user", "content": text }],
    })
}

fn messages_request(text: &str) -> Value {
    json!({
        "model": "claude-group",
        "max_tokens": 100,
        "messages": [{ "role": "user", "content": text }],
    })
}

fn view(who: &PrincipalSummary, request: Value) -> CallContextView {
    CallContextView {
        principal: who.clone(),
        group: "group".to_owned(),
        model: "model".to_owned(),
        tags: Vec::new(),
        request,
    }
}

fn final_chat_answer() -> Value {
    json!({ "choices": [{ "index": 0, "message": { "role": "assistant", "content": "done" } }] })
}

fn chat_calls(ids_and_hashes: &[(&str, &str)]) -> ResponseView {
    let calls: Vec<Value> = ids_and_hashes
        .iter()
        .map(|(id, hash)| {
            json!({
                "id": id,
                "type": "function",
                "function": {
                    "name": "headroom_retrieve",
                    "arguments": json!({ "hash": hash }).to_string(),
                },
            })
        })
        .collect();
    ResponseView {
        status: 200,
        body: json!({
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": null, "tool_calls": calls },
            }],
        }),
    }
}

fn messages_calls(id: &str, hash: &str) -> ResponseView {
    ResponseView {
        status: 200,
        body: json!({
            "content": [{
                "type": "tool_use",
                "id": id,
                "name": "headroom_retrieve",
                "input": { "hash": hash },
            }],
        }),
    }
}

fn tool_description(request: &Value) -> String {
    request
        .pointer("/tools/0/function/description")
        .or_else(|| request.pointer("/tools/0/description"))
        .and_then(Value::as_str)
        .unwrap()
        .to_owned()
}

fn modified(action: &PluginAction) -> bool {
    matches!(action, PluginAction::Modify)
}

fn rejected_with(action: &PluginAction, wanted: u16) -> bool {
    matches!(action, PluginAction::Reject { status, .. } if *status == wanted)
}

/// Runs `pre_call` for `who` on a chat request and returns the request the model would get.
async fn shortened_chat(rig: &Rig, who: &PrincipalSummary) -> CallContextView {
    let plugin = plugin_for(rig, Protocol::Chat, who, true);
    let mut ctx = view(who, chat_request(&bulk()));
    let out = plugin.pre_call(&mut ctx).await.unwrap();
    assert!(modified(&out.action));
    ctx
}

#[tokio::test]
async fn shortened_chat_request_offers_the_retrieve_tool_with_the_marker_of_its_original() {
    let rig = rig();
    let who = principal(1, 1);
    let ctx = shortened_chat(&rig, &who).await;
    assert_eq!(
        ctx.request.pointer("/tools/0/function/name"),
        Some(&json!("headroom_retrieve"))
    );
    let call = retrieval_id_of(&tool_description(&ctx.request)).map(str::to_owned);
    assert!(call.is_some_and(|id| !id.is_empty()));
    let text = ctx
        .request
        .pointer("/messages/0/content")
        .and_then(Value::as_str)
        .unwrap();
    assert!(text.starts_with("short"));
    assert!(text.contains(&format!("hash={}", content_hash(&bulk()))));
}

#[tokio::test]
async fn shortened_messages_request_offers_the_retrieve_tool_in_its_own_shape() {
    let rig = rig();
    let who = principal(1, 1);
    let plugin = plugin_for(&rig, Protocol::Messages, &who, true);
    let mut ctx = view(&who, messages_request(&bulk()));
    let out = plugin.pre_call(&mut ctx).await.unwrap();
    assert!(modified(&out.action));
    assert_eq!(
        ctx.request.pointer("/tools/0/name"),
        Some(&json!("headroom_retrieve"))
    );
    assert_eq!(
        ctx.request.pointer("/tools/0/input_schema/required"),
        Some(&json!(["hash"]))
    );
}

#[tokio::test]
async fn the_models_call_of_the_tool_is_answered_with_the_original_and_the_client_gets_the_final_answer()
 {
    let rig = rig();
    let who = principal(1, 1);
    let ctx = shortened_chat(&rig, &who).await;
    let plugin = plugin_for(&rig, Protocol::Chat, &who, true);
    let hash = content_hash(&bulk());
    let mut out = chat_calls(&[("call_1", &hash)]);
    let done = plugin.post_call(&ctx, &mut out).await.unwrap();
    assert!(modified(&done.action));
    assert_eq!(out.body, final_chat_answer());
    let requests = rig.rerun.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].1, 1, "the rerun is part 1 of the request");
    let messages = requests[0].0["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[1]["role"], "assistant");
    assert_eq!(messages[2]["role"], "tool");
    assert_eq!(messages[2]["tool_call_id"], "call_1");
    assert_eq!(messages[2]["content"], json!(bulk()));
}

#[tokio::test]
async fn the_models_call_of_the_tool_on_a_messages_request_is_answered_with_a_tool_result() {
    let rerun = Rerun::answering(
        Vec::new(),
        json!({ "content": [{ "type": "text", "text": "done" }] }),
    );
    let rig = rig_with(true, rerun);
    let who = principal(1, 1);
    let plugin = plugin_for(&rig, Protocol::Messages, &who, true);
    let mut ctx = view(&who, messages_request(&bulk()));
    plugin.pre_call(&mut ctx).await.unwrap();
    let mut out = messages_calls("toolu_1", &content_hash(&bulk()));
    let done = plugin.post_call(&ctx, &mut out).await.unwrap();
    assert!(modified(&done.action));
    let requests = rig.rerun.requests();
    let result = &requests[0].0["messages"][2]["content"][0];
    assert_eq!(result["tool_use_id"], "toolu_1");
    assert_eq!(result["content"], json!(bulk()));
    assert_eq!(result["is_error"], json!(false));
}

#[tokio::test]
async fn another_key_of_the_same_team_gets_no_original() {
    let rig = rig();
    let owner = principal(1, 1);
    let ctx = shortened_chat(&rig, &owner).await;
    let other = principal(2, 1);
    let plugin = plugin_for(&rig, Protocol::Chat, &other, true);
    let mut out = chat_calls(&[("call_1", &content_hash(&bulk()))]);
    plugin.post_call(&ctx, &mut out).await.unwrap();
    let requests = rig.rerun.requests();
    let content = requests[0].0["messages"][2]["content"].as_str().unwrap();
    assert!(content.starts_with("gone:"));
    assert!(!content.contains(BULK));
}

#[tokio::test]
async fn another_team_gets_no_original() {
    let rig = rig();
    let owner = principal(1, 1);
    let ctx = shortened_chat(&rig, &owner).await;
    let stranger = principal(1, 2);
    let plugin = plugin_for(&rig, Protocol::Chat, &stranger, true);
    let mut out = chat_calls(&[("call_1", &content_hash(&bulk()))]);
    plugin.post_call(&ctx, &mut out).await.unwrap();
    let requests = rig.rerun.requests();
    let content = requests[0].0["messages"][2]["content"].as_str().unwrap();
    assert!(content.starts_with("gone:"));
    assert!(!content.contains(BULK));
}

#[tokio::test]
async fn a_hash_the_request_never_carried_or_that_is_malformed_is_answered_with_an_error() {
    let rig = rig();
    let who = principal(1, 1);
    let ctx = shortened_chat(&rig, &who).await;
    let plugin = plugin_for(&rig, Protocol::Chat, &who, true);
    let unknown = "0".repeat(24);
    let mut out = chat_calls(&[("a", &unknown), ("b", "../../etc/passwd"), ("c", "")]);
    plugin.post_call(&ctx, &mut out).await.unwrap();
    let requests = rig.rerun.requests();
    let messages = requests[0].0["messages"].as_array().unwrap();
    for message in &messages[2..] {
        let content = message["content"].as_str().unwrap();
        assert!(content.starts_with("error:"), "{content}");
        assert!(!content.contains("passwd"));
    }
}

#[tokio::test]
async fn a_response_that_also_calls_a_tool_of_the_client_is_left_alone() {
    let rig = rig();
    let who = principal(1, 1);
    let ctx = shortened_chat(&rig, &who).await;
    let plugin = plugin_for(&rig, Protocol::Chat, &who, true);
    let mut out = chat_calls(&[("a", &content_hash(&bulk()))]);
    out.body["choices"][0]["message"]["tool_calls"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "b",
            "type": "function",
            "function": { "name": "client_tool", "arguments": "{}" },
        }));
    let before = out.body.clone();
    let done = plugin.post_call(&ctx, &mut out).await.unwrap();
    assert!(matches!(done.action, PluginAction::Continue));
    assert_eq!(out.body, before);
    assert!(rig.rerun.requests().is_empty());
}

#[tokio::test]
async fn a_model_that_keeps_asking_past_the_bound_is_refused() {
    let hash = content_hash(&bulk());
    let again = chat_calls(&[("again", &hash)]).body;
    let rig = rig_with(true, Rerun::answering(Vec::new(), again));
    let who = principal(1, 1);
    let ctx = shortened_chat(&rig, &who).await;
    let plugin = plugin_for(&rig, Protocol::Chat, &who, true);
    let mut out = chat_calls(&[("first", &hash)]);
    let done = plugin.post_call(&ctx, &mut out).await.unwrap();
    assert!(rejected_with(&done.action, 502));
    assert_eq!(rig.rerun.requests().len(), 3);
}

#[tokio::test]
async fn a_request_that_already_offers_the_tool_is_not_shortened_again() {
    let rig = rig();
    let who = principal(1, 1);
    let ctx = shortened_chat(&rig, &who).await;
    assert_eq!(rig.calls.load(Ordering::SeqCst), 1);
    let plugin = plugin_for(&rig, Protocol::Chat, &who, true);
    let mut next = view(&who, ctx.request.clone());
    next.request["messages"]
        .as_array_mut()
        .unwrap()
        .push(json!({ "role": "tool", "tool_call_id": "x", "content": bulk() }));
    let before = next.request.clone();
    let out = plugin.pre_call(&mut next).await.unwrap();
    assert!(matches!(out.action, PluginAction::Continue));
    assert_eq!(next.request, before);
    assert_eq!(
        rig.calls.load(Ordering::SeqCst),
        1,
        "the driver is not asked again"
    );
}

#[tokio::test]
async fn a_plugin_that_cannot_serve_the_tool_sends_the_request_as_it_came() {
    let rig = rig();
    let who = principal(1, 1);
    let plugin = plugin_for(&rig, Protocol::Chat, &who, false);
    let mut ctx = view(&who, chat_request(&bulk()));
    let before = ctx.request.clone();
    let out = plugin.pre_call(&mut ctx).await.unwrap();
    assert!(matches!(out.action, PluginAction::Continue));
    assert_eq!(ctx.request, before);
    assert!(rig.store.is_empty());
}

#[tokio::test]
async fn originals_that_cannot_be_kept_send_the_request_as_it_came() {
    let rig = rig();
    *rig.store
        .fail
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = true;
    let who = principal(1, 1);
    let plugin = plugin_for(&rig, Protocol::Chat, &who, true);
    let mut ctx = view(&who, chat_request(&bulk()));
    let before = ctx.request.clone();
    let out = plugin.pre_call(&mut ctx).await.unwrap();
    assert!(matches!(out.action, PluginAction::Continue));
    assert_eq!(ctx.request, before);
}

#[tokio::test]
async fn a_request_with_a_tool_of_that_name_of_its_own_is_sent_as_it_came() {
    let rig = rig();
    let who = principal(1, 1);
    let plugin = plugin_for(&rig, Protocol::Chat, &who, true);
    let mut request = chat_request(&bulk());
    request["tools"] = json!([{
        "type": "function",
        "function": { "name": "headroom_retrieve", "description": "mine", "parameters": {} },
    }]);
    let mut ctx = view(&who, request);
    let before = ctx.request.clone();
    let out = plugin.pre_call(&mut ctx).await.unwrap();
    assert!(matches!(out.action, PluginAction::Continue));
    assert_eq!(ctx.request, before);
}

#[tokio::test]
async fn a_driver_that_does_not_declare_adds_tools_never_gets_the_tool_into_the_request() {
    let rig = rig_with(false, Rerun::answering(Vec::new(), final_chat_answer()));
    let who = principal(1, 1);
    let plugin = plugin_for(&rig, Protocol::Chat, &who, true);
    let mut ctx = view(&who, chat_request(&bulk()));
    let before = ctx.request.clone();
    let out = plugin.pre_call(&mut ctx).await.unwrap();
    assert!(!modified(&out.action));
    assert_eq!(ctx.request, before, "no tool reaches the request");
    assert!(rig.store.is_empty());
}

/// A model whose every answer calls the retrieve tool again, and whose rerun runs the plugin of
/// the rerun call the way the pipeline does: `pre_call` on the rerun request, then `post_call`
/// on the answer.
struct Nesting {
    upstream: AtomicUsize,
    seat: std::sync::OnceLock<(Arc<RetrievalBackend>, Arc<GuardrailRunner>)>,
}

impl RerunModel for Nesting {
    fn rerun<'a>(
        &'a self,
        ctx: &'a CallContextView,
        request: Value,
        _part_index: u32,
    ) -> BoxFuture<'a, Result<Value, RerunFailure>> {
        Box::pin(async move {
            self.upstream.fetch_add(1, Ordering::SeqCst);
            let (backend, runner) = self.seat.get().ok_or(RerunFailure::Failed)?;
            let plugin = GuardrailPlugin::new(Arc::clone(runner), spec(Protocol::Chat))
                .map_err(|_| RerunFailure::Failed)?
                .with_retrieval(
                    Retrieval::new(
                        Arc::clone(backend),
                        ctx.principal.clone(),
                        (RetrieveTool::Headroom, Protocol::Chat),
                    )
                    .ok_or(RerunFailure::Failed)?,
                );
            let mut inner = view(&ctx.principal, request);
            plugin
                .pre_call(&mut inner)
                .await
                .map_err(|_| RerunFailure::Failed)?;
            let mut out = chat_calls(&[("again", &content_hash(&bulk()))]);
            plugin
                .post_call(&inner, &mut out)
                .await
                .map_err(|_| RerunFailure::Failed)?;
            Ok(out.body)
        })
    }
}

#[tokio::test]
async fn reruns_that_call_the_tool_again_never_exceed_the_bound_in_total_and_are_refused() {
    let nesting = Arc::new(Nesting {
        upstream: AtomicUsize::new(0),
        seat: std::sync::OnceLock::new(),
    });
    let mut rig = rig();
    let backend = Arc::new(RetrievalBackend::new(
        (rig.store.clone(), Arc::new(Sealer)),
        Arc::new(Retention(RetentionLimits::default())),
        (Arc::new(UlidGen), nesting.clone()),
        RetrievalSettings {
            ttl: Duration::from_secs(15 * 60),
            max_reruns: 3,
            timeout: Duration::from_secs(60),
        },
    ));
    rig.backend = Arc::clone(&backend);
    assert!(nesting.seat.set((backend, Arc::clone(&rig.runner))).is_ok());
    let who = principal(1, 1);
    let ctx = shortened_chat(&rig, &who).await;
    let plugin = plugin_for(&rig, Protocol::Chat, &who, true);
    let mut out = chat_calls(&[("first", &content_hash(&bulk()))]);
    let done = plugin.post_call(&ctx, &mut out).await.unwrap();
    assert!(rejected_with(&done.action, 502));
    assert_eq!(nesting.upstream.load(Ordering::SeqCst), 3);
}
