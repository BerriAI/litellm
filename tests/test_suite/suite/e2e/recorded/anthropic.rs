//! `e2e::recorded::anthropic::*`: the recorded cells of the Anthropic adapter (adr_010 section 2,
//! plan Task 35) and its live cases. Each cell reads the samples under
//! `fixtures/replay/anthropic/<family>/<mode>/`, serves their recorded exchanges from a
//! `ReplayUpstream` and compares what the adapter produced with the approved `expect.toml`
//! (adapter level: F3, F5, F6, F9 and the upstream error code; routing, cost, settlement and
//! headers belong to the gateway-level replay). Without samples or credentials a case skips in
//! `local` mode (recorded in `skipped.tsv`) and fails in `release` and `record` mode (E-LIVE-1),
//! except the opportunistic sample, which is registered as skipped in every mode. The cases are
//! registered in `docs/superpowers/live-acceptance-register.md` (G16).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use litellm_domain::cost::catalog::CatalogEntry;
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::{DeploymentId, ModelGroupId};
use litellm_domain::router::Timeouts;
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_domain::usage::Usage;
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_providers_anthropic::{AnthropicAdapter, AnthropicDeps, BetaPolicy, PROVIDER_ID};
use litellm_ports::clock::Clock;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, ChatProvider, CountTokensProvider, DeploymentView, MessagesProvider, Outcome,
    PriceLookup, ProviderId, ResolvedCredentials, StreamItem, UpstreamError,
};
use litellm_protocol::{chat, messages};
use litellm_test_suite::live::{self, TestMode};
use litellm_test_suite::replay::{
    Expect, ExpectedHeaders, Observed, ReplayUpstream, Sample, StreamEvent, compare,
};
use litellm_test_suite::workspace_root;
use litellm_util::secret::SecretValue;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use url::Url;

const REPLAY_KEY: &str = "replay-key";
const DONE: &str = "[DONE]";
const API_BASE: &str = "https://api.anthropic.com";
const KEY_VAR: &str = "LITELLM_TEST_ANTHROPIC_API_KEY";
const MODEL_VAR: &str = "LITELLM_TEST_ANTHROPIC_MODEL";
const THINKING_MODEL_VAR: &str = "LITELLM_TEST_ANTHROPIC_THINKING_MODEL";
const NETWORK_VAR: &str = "LITELLM_TEST_NETWORK";
const NO_OPPORTUNISTIC_SAMPLE: &str = "no opportunistic sample (adr_010 §2)";

#[derive(Debug, Clone, Copy)]
enum Family {
    Msg,
    Chat,
    Ct,
}

impl Family {
    fn dir(self) -> &'static str {
        match self {
            Family::Msg => "msg",
            Family::Chat => "chat",
            Family::Ct => "ct",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    NonStream,
    Stream,
}

impl Mode {
    fn dir(self) -> &'static str {
        match self {
            Mode::NonStream => "non_stream",
            Mode::Stream => "stream",
        }
    }
}

struct NoPrices;

impl PriceLookup for NoPrices {
    fn model(&self, _: &PriceVersion, _: &ProviderId, _: &str) -> Option<Arc<CatalogEntry>> {
        None
    }
}

struct ReplayClock;

impl Clock for ReplayClock {
    fn now(&self) -> jiff::Timestamp {
        jiff::Timestamp::UNIX_EPOCH
    }
}

fn adapter(policy: UrlPolicy) -> AnthropicAdapter {
    AnthropicAdapter::new(AnthropicDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: policy,
        prices: Arc::new(NoPrices),
        clock: Arc::new(ReplayClock),
        betas: BetaPolicy::default(),
        estimate_margin_permille: 100,
    })
}

fn row(base: &Url, model: &str) -> DeploymentRow {
    DeploymentRow {
        id: DeploymentId::new(Ulid::new()),
        model_group_id: ModelGroupId::new(Ulid::new()),
        owner_org: None,
        provider: PROVIDER_ID.to_owned(),
        endpoint: Endpoint::Url {
            base_url: base.clone(),
        },
        upstream_model: model.to_owned(),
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
    }
}

fn typed<T: DeserializeOwned>(request: &Value) -> T {
    serde_json::from_value(request.clone()).unwrap()
}

fn json_of<T: serde::Serialize>(value: &T) -> Value {
    serde_json::to_value(value).unwrap()
}

/// What one adapter call produced.
enum Produced {
    Complete(Value, Usage),
    Stream(Vec<Value>, Option<Usage>, Option<UpstreamError>),
    Failed(UpstreamError),
}

async fn produced<R: serde::Serialize, C: serde::Serialize>(
    outcome: Result<Outcome<R, C>, UpstreamError>,
) -> Produced {
    match outcome {
        Err(error) => Produced::Failed(error),
        Ok(Outcome::Complete(response, usage)) => Produced::Complete(json_of(&response), usage),
        Ok(Outcome::Stream(mut stream)) => {
            let mut events = Vec::new();
            let mut usage = None;
            while let Some(item) = stream.next().await {
                match item {
                    Ok(StreamItem::Event(event)) => events.push(json_of(&event)),
                    Ok(StreamItem::Usage(found)) => usage = Some(found),
                    Err(error) => return Produced::Stream(events, usage, Some(error)),
                }
            }
            Produced::Stream(events, usage, None)
        }
    }
}

async fn drive(
    adapter: &AnthropicAdapter,
    family: Family,
    row: &DeploymentRow,
    base: &Url,
    credentials: &ResolvedCredentials,
    request: &Value,
) -> Produced {
    let view = DeploymentView {
        row,
        captured_model: None,
        base_url: base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let span = tracing::Span::none();
    macro_rules! call {
        ($request:expr) => {
            Call {
                request: $request,
                deployment: &view,
                credentials,
                timeouts: Timeouts::default(),
                request_budget: Instant::now() + Duration::from_secs(60),
                cancel: CancellationToken::new(),
                span: &span,
                attempt_index: 0,
                session_id: None,
                client_headers: litellm_ports::provider::ClientHeaders::default(),
            }
        };
    }
    match family {
        Family::Msg => {
            produced(
                adapter
                    .messages(call!(typed::<messages::Request>(request)))
                    .await,
            )
            .await
        }
        Family::Chat => produced(adapter.chat(call!(typed::<chat::Request>(request))).await).await,
        Family::Ct => match adapter
            .count_tokens(call!(typed::<messages::CountTokensRequest>(request)))
            .await
        {
            Ok(response) => Produced::Complete(json_of(&response), Usage::default()),
            Err(error) => Produced::Failed(error),
        },
    }
}

fn usage_meters(usage: &Usage) -> BTreeMap<String, Value> {
    match json_of(usage) {
        Value::Object(map) => map.into_iter().collect(),
        _ => BTreeMap::new(),
    }
}

fn stream_event(family: Family, value: &Value) -> StreamEvent {
    match family {
        Family::Chat => StreamEvent {
            kind: "chat.completion.chunk".to_owned(),
            index: Some(0),
            delta: value["choices"][0]["delta"]["content"]
                .as_str()
                .filter(|text| !text.is_empty())
                .map(str::to_owned),
            sequence_number: None,
        },
        _ => {
            let delta = &value["delta"];
            let text = ["text", "partial_json", "thinking", "signature"]
                .into_iter()
                .find_map(|key| delta[key].as_str());
            StreamEvent {
                kind: value["type"].as_str().unwrap_or_default().to_owned(),
                index: value["index"].as_u64(),
                delta: text.map(str::to_owned),
                sequence_number: None,
            }
        }
    }
}

fn observed_of(family: Family, produced: Produced) -> Observed {
    let mut observed = Observed::default();
    match produced {
        Produced::Complete(body, usage) => {
            observed.status = 200;
            observed.body = Some(body);
            observed.usage = Some(usage_meters(&usage));
        }
        Produced::Stream(events, usage, failure) => {
            observed.status = failure.as_ref().map_or(200, |e| e.status.unwrap_or(200));
            observed.events = events.iter().map(|e| stream_event(family, e)).collect();
            if matches!(family, Family::Chat) && failure.is_none() {
                observed.events.push(StreamEvent {
                    kind: DONE.to_owned(),
                    index: None,
                    delta: None,
                    sequence_number: None,
                });
            }
            observed.usage = usage.as_ref().map(usage_meters);
        }
        Produced::Failed(error) => observed.status = error.status.unwrap_or_default(),
    }
    observed
}

fn cell_dir(family: Family, mode: Mode) -> PathBuf {
    workspace_root()
        .join("tests/test_suite/fixtures/replay")
        .join(PROVIDER_ID)
        .join(family.dir())
        .join(mode.dir())
}

fn samples(family: Family, mode: Mode) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(cell_dir(family, mode)) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    dirs.sort();
    dirs
}

fn skip(test: &str, missing: &str) {
    live::evaluate(
        live::mode().unwrap(),
        test,
        &[missing],
        live::skip_log().unwrap(),
    )
    .unwrap();
}

async fn run_sample(dir: &Path, family: Family) {
    let sample = Sample::load(dir).unwrap();
    let upstream = ReplayUpstream::start(&sample).await.unwrap();
    let base = Url::parse(&upstream.base_url).unwrap();
    let model = sample.request["model"].as_str().unwrap_or_default();
    let net = "127.0.0.0/8".parse().unwrap();
    let adapter = adapter(UrlPolicy::with_allowed(vec![net]));
    let credentials = adapter
        .credentials_for(&SecretValue::new(REPLAY_KEY))
        .unwrap();
    let row = row(&base, model);
    let produced = drive(&adapter, family, &row, &base, &credentials, &sample.request).await;
    let expect = Expect {
        attempts: Vec::new(),
        model_group: None,
        routing_headers: BTreeMap::new(),
        error: None,
        cost: None,
        price_version: None,
        settlement: None,
        headers: ExpectedHeaders::default(),
        ..sample.expect.clone()
    };
    let observed = observed_of(family, produced);
    let replayed = upstream.finish();
    let mismatches = compare(&expect, &observed);
    assert!(mismatches.is_empty(), "{}: {mismatches:?}", dir.display());
    replayed.unwrap();
}

async fn run_cell(test: &str, family: Family, mode: Mode) {
    let found = samples(family, mode);
    if found.is_empty() {
        skip(
            test,
            &format!(
                "recorded samples: replay/{PROVIDER_ID}/{}/{}",
                family.dir(),
                mode.dir()
            ),
        );
        return;
    }
    for dir in found {
        run_sample(&dir, family).await;
    }
}

#[tokio::test]
async fn msg_non_stream() {
    run_cell(
        "e2e::recorded::anthropic::msg_non_stream",
        Family::Msg,
        Mode::NonStream,
    )
    .await;
}

#[tokio::test]
async fn msg_stream() {
    run_cell(
        "e2e::recorded::anthropic::msg_stream",
        Family::Msg,
        Mode::Stream,
    )
    .await;
}

#[tokio::test]
async fn chat_non_stream() {
    run_cell(
        "e2e::recorded::anthropic::chat_non_stream",
        Family::Chat,
        Mode::NonStream,
    )
    .await;
}

#[tokio::test]
async fn chat_stream() {
    run_cell(
        "e2e::recorded::anthropic::chat_stream",
        Family::Chat,
        Mode::Stream,
    )
    .await;
}

#[tokio::test]
async fn ct_non_stream() {
    run_cell(
        "e2e::recorded::anthropic::ct_non_stream",
        Family::Ct,
        Mode::NonStream,
    )
    .await;
}

/// The overload case needs a recording of a pre-commit `overloaded_error`, which cannot be
/// produced against the real provider without forging responses (adr_010 §2: opportunistic
/// minimum 0). Without a sample the case writes its row to `skipped.tsv` in every mode and
/// returns: a missing opportunistic sample is a listed skip, never a pass and never a failure.
#[tokio::test]
async fn overload_before_commit_retried() {
    const TEST: &str = "e2e::recorded::anthropic::overload_before_commit_retried";
    let found = ["msg", "chat"]
        .into_iter()
        .flat_map(|family| {
            let dir = workspace_root()
                .join("tests/test_suite/fixtures/replay")
                .join(PROVIDER_ID)
                .join(family)
                .join("opportunistic")
                .join("overloaded_before_commit");
            dir.is_dir().then_some(dir)
        })
        .collect::<Vec<_>>();
    if found.is_empty() {
        live::evaluate(
            TestMode::Local,
            TEST,
            &[NO_OPPORTUNISTIC_SAMPLE],
            live::skip_log().unwrap(),
        )
        .unwrap();
        return;
    }
    for dir in found {
        let sample = Sample::load(&dir).unwrap();
        assert!(
            sample.exchanges.iter().any(|e| e
                .record
                .response
                .as_ref()
                .is_some_and(|head| matches!(head.status, 429 | 529))),
            "{}: the sample holds the overload that was retried",
            dir.display()
        );
        let upstream = ReplayUpstream::start(&sample).await.unwrap();
        let base = Url::parse(&upstream.base_url).unwrap();
        let net = "127.0.0.0/8".parse().unwrap();
        let adapter = adapter(UrlPolicy::with_allowed(vec![net]));
        let credentials = adapter
            .credentials_for(&SecretValue::new(REPLAY_KEY))
            .unwrap();
        let row = row(&base, sample.request["model"].as_str().unwrap_or_default());
        let family = if dir.to_string_lossy().contains("/chat/") {
            Family::Chat
        } else {
            Family::Msg
        };
        let first = drive(&adapter, family, &row, &base, &credentials, &sample.request).await;
        let Produced::Failed(error) = first else {
            panic!(
                "{}: the first recorded attempt is the overload",
                dir.display()
            );
        };
        assert!(matches!(error.status, Some(429 | 529)), "{error:?}");
        assert!(
            !error
                .retry_after
                .is_some_and(|d| d > Duration::from_secs(3600))
        );
        let second = drive(&adapter, family, &row, &base, &credentials, &sample.request).await;
        assert!(!matches!(second, Produced::Failed(_)), "the retry succeeds");
        upstream.finish().unwrap();
    }
}

// ---------------------------------------------------------------------------------------------
// Live cases: real credentials, the adapter against api.anthropic.com
// ---------------------------------------------------------------------------------------------

struct Live {
    adapter: AnthropicAdapter,
    credentials: ResolvedCredentials,
    base: Url,
}

impl Live {
    fn new(key: &str) -> Live {
        let adapter = adapter(UrlPolicy::public_only());
        let credentials = adapter
            .credentials_for(&SecretValue::new(key.to_owned()))
            .unwrap();
        Live {
            adapter,
            credentials,
            base: Url::parse(API_BASE).unwrap(),
        }
    }

    async fn run(&self, family: Family, model: &str, request: Value) -> Produced {
        let row = row(&self.base, model);
        drive(
            &self.adapter,
            family,
            &row,
            &self.base,
            &self.credentials,
            &request,
        )
        .await
    }
}

fn live_env(test: &str, vars: &[&str]) -> Option<BTreeMap<String, String>> {
    live::require(test, vars).unwrap()
}

fn user(text: &str) -> Value {
    json!({"role": "user", "content": text})
}

fn complete(produced: Produced) -> (Value, Usage) {
    match produced {
        Produced::Complete(body, usage) => (body, usage),
        Produced::Failed(error) => panic!("the call failed: {error:?}"),
        Produced::Stream(..) => panic!("a stream, not a response"),
    }
}

/// Anthropic caches a prompt of at least a few thousand tokens at the 1h TTL; this is far above
/// every model's minimum.
fn long_system() -> String {
    "The quick brown fox jumps over the lazy dog near the quiet river bank. ".repeat(600)
}

/// A 1h cache write on the first call and a cache read on the second, in the meters of the
/// adapter's usage (design §6.4 Anthropic row).
#[tokio::test]
async fn cache_write_1h_and_read_meters() {
    const TEST: &str = "e2e::recorded::anthropic::cache_write_1h_and_read_meters";
    let Some(env) = live_env(TEST, &[NETWORK_VAR, KEY_VAR, MODEL_VAR]) else {
        return;
    };
    let live = Live::new(&env[KEY_VAR]);
    let nonce = Ulid::new().to_string();
    let request = json!({
        "model": env[MODEL_VAR],
        "max_tokens": 16,
        "system": [{
            "type": "text",
            "text": format!("{nonce} {}", long_system()),
            "cache_control": {"type": "ephemeral", "ttl": "1h"}
        }],
        "messages": [user("Say ok.")]
    });
    let (_, first) = complete(
        live.run(Family::Msg, &env[MODEL_VAR], request.clone())
            .await,
    );
    assert!(
        first.cache_write_1h > 0,
        "the first call writes the 1h cache: {first:?}"
    );
    assert_eq!(first.cache_write_5m, 0);
    let (_, second) = complete(live.run(Family::Msg, &env[MODEL_VAR], request).await);
    assert!(
        second.cache_read > 0,
        "the second call reads it: {second:?}"
    );
    assert_eq!(second.cache_write_1h, 0);
}

/// A signed thinking block returned through Chat goes back unchanged and the API accepts it.
#[tokio::test]
async fn thinking_signature_roundtrip_same_family() {
    const TEST: &str = "e2e::recorded::anthropic::thinking_signature_roundtrip_same_family";
    let Some(env) = live_env(TEST, &[NETWORK_VAR, KEY_VAR, THINKING_MODEL_VAR]) else {
        return;
    };
    let live = Live::new(&env[KEY_VAR]);
    let model = &env[THINKING_MODEL_VAR];
    let first = json!({
        "model": model, "max_tokens": 4096, "reasoning_effort": "low",
        "messages": [user("What is 17 * 23? Think, then answer.")]
    });
    let (body, _) = complete(live.run(Family::Chat, model, first).await);
    let message = body["choices"][0]["message"].clone();
    let blocks = message["thinking_blocks"].as_array().unwrap().clone();
    assert!(
        blocks
            .iter()
            .any(|b| b["signature"].as_str().is_some_and(|s| !s.is_empty())),
        "the thinking block is signed: {blocks:?}"
    );
    let second = json!({
        "model": model, "max_tokens": 4096, "reasoning_effort": "low",
        "messages": [
            user("What is 17 * 23? Think, then answer."),
            {"role": "assistant", "content": message["content"], "thinking_blocks": blocks},
            user("And times 2?")
        ]
    });
    let (body, usage) = complete(live.run(Family::Chat, model, second).await);
    assert!(
        body["choices"][0]["message"]["content"]
            .as_str()
            .is_some_and(|t| !t.is_empty())
    );
    assert!(usage.output_text + usage.output_reasoning > 0 || usage.output_text > 0);
}

/// Every cell and the required error classes against the real API (adr_010 §2).
#[tokio::test]
async fn live_every_cell_and_error_class() {
    const TEST: &str = "e2e::recorded::anthropic::live_every_cell_and_error_class";
    let Some(env) = live_env(TEST, &[NETWORK_VAR, KEY_VAR, MODEL_VAR]) else {
        return;
    };
    let live = Live::new(&env[KEY_VAR]);
    let model = &env[MODEL_VAR];
    let messages_request =
        json!({"model": model, "max_tokens": 32, "messages": [user("Say hello.")]});
    let (body, usage) = complete(live.run(Family::Msg, model, messages_request.clone()).await);
    assert_eq!(body["type"], "message");
    assert!(usage.input_uncached > 0 && usage.output_text > 0);

    let streamed = with_stream(&messages_request);
    let Produced::Stream(events, Some(usage), None) = live.run(Family::Msg, model, streamed).await
    else {
        panic!("a complete stream with usage");
    };
    assert_eq!(
        events.first().map(|e| e["type"].clone()),
        Some(json!("message_start"))
    );
    assert_eq!(
        events.last().map(|e| e["type"].clone()),
        Some(json!("message_stop"))
    );
    assert!(usage.output_text > 0);

    let chat_request = json!({"model": model, "max_tokens": 32, "messages": [user("Say hello.")]});
    let (body, usage) = complete(live.run(Family::Chat, model, chat_request.clone()).await);
    assert!(
        body["choices"][0]["message"]["content"]
            .as_str()
            .is_some_and(|t| !t.is_empty())
    );
    assert!(usage.output_text > 0);
    let Produced::Stream(chunks, Some(_), None) = live
        .run(Family::Chat, model, with_stream(&chat_request))
        .await
    else {
        panic!("a complete chat stream with usage");
    };
    assert!(
        chunks
            .iter()
            .any(|c| c["choices"][0]["finish_reason"].is_string())
    );

    let count = json!({"model": model, "messages": [user("Say hello.")]});
    let (body, _) = complete(live.run(Family::Ct, model, count).await);
    assert!(body["input_tokens"].as_u64().is_some_and(|n| n > 0));

    let Produced::Failed(error) = live
        .run(
            Family::Msg,
            "claude-does-not-exist-0",
            messages_request.clone(),
        )
        .await
    else {
        panic!("an unknown model fails");
    };
    assert_eq!(error.status, Some(404));
    let bad_key = Live::new("sk-ant-api03-invalid-key");
    let Produced::Failed(error) = bad_key
        .run(Family::Msg, model, messages_request.clone())
        .await
    else {
        panic!("an invalid key fails");
    };
    assert_eq!(error.status, Some(401));
    let invalid =
        json!({"model": model, "max_tokens": 32, "temperature": 9.0, "messages": [user("hi")]});
    let Produced::Failed(error) = live.run(Family::Msg, model, invalid).await else {
        panic!("an out-of-range parameter fails");
    };
    assert_eq!(error.status, Some(400));
}

fn with_stream(request: &Value) -> Value {
    let mut streamed = request.clone();
    streamed["stream"] = json!(true);
    streamed
}
