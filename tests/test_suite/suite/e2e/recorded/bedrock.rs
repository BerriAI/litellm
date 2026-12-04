//! `e2e::recorded::bedrock::*`: the recorded cells of the bedrock adapter (adr_010 section 2,
//! plan Task 36). Each case reads the samples of one cell under
//! `fixtures/replay/bedrock/<family>/<mode>/` (`chat` is Converse, `msg` is InvokeModel Claude,
//! `ct` is CountTokens), serves their recorded exchanges from a `ReplayUpstream` and compares what
//! the adapter produced with the approved `expect.toml` (status F3, body F5, usage meters F6, the
//! stream sequence F9, error code F4). The adapter signs with SigV4 on the same code path as live
//! (D23), against the replay upstream's loopback address.
//!
//! With no sample on disk a case skips in `local` mode (recorded in `skipped.tsv`) and fails in
//! `release` and `record` mode (E-LIVE-1); the samples come from the recording batch of plan
//! Task 33 with the Bedrock credentials of G16. Registered in
//! `docs/superpowers/live-acceptance-register.md`.
//!
//! `claude_thinking_continues_on_bedrock` shares its samples with plan Task 41: a sample under
//! `chat/non_stream/claude_thinking_*` holds `request.json` (turn 1), `request-2.json` (the
//! follow-up turn without the assistant message), and the two recorded exchanges. The case sends
//! turn 1, puts the thinking blocks the reply carried into the follow-up, sends it, and the
//! replay's outbound match (F2) fails unless the follow-up body equals the recorded one, which
//! carried the thinking signature of turn 1.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use ipnet::IpNet;
use litellm_domain::cost::catalog::CatalogEntry;
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::{DeploymentId, ModelGroupId};
use litellm_domain::router::Timeouts;
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_domain::usage::Usage;
use litellm_infra_cloud_auth::aws::{AwsAuth, AwsAuthConfig};
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_providers_aws::{BedrockAdapter, BedrockDeps, PROVIDER_ID};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, ChatProvider, CountTokensProvider, DeploymentView, MessagesProvider, Outcome,
    PriceLookup, ProviderId, ResolvedCredentials, StreamItem, UpstreamError,
};
use litellm_protocol::{chat, messages};
use litellm_test_suite::live;
use litellm_test_suite::replay::{Observed, ReplayUpstream, Sample, StreamEvent, compare};
use litellm_test_suite::workspace_root;
use litellm_util::secret::SecretValue;
use serde::Serialize;
use serde_json::Value;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use url::Url;

const DONE: &str = "[DONE]";
const REGION: &str = "us-east-1";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Family {
    Chat,
    Msg,
    Ct,
}

impl Family {
    fn dir(self) -> &'static str {
        match self {
            Family::Chat => "chat",
            Family::Msg => "msg",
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

struct Ulids;

impl IdGen for Ulids {
    fn ulid(&self) -> Ulid {
        Ulid::new()
    }
}

fn adapter() -> BedrockAdapter {
    let net: IpNet = "127.0.0.0/8".parse().unwrap();
    BedrockAdapter::new(BedrockDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: UrlPolicy::with_allowed(vec![net]),
        prices: Arc::new(NoPrices),
        clock: Arc::new(ReplayClock),
        ids: Arc::new(Ulids),
        estimate_margin_permille: 0,
    })
    .unwrap()
}

fn credentials() -> ResolvedCredentials {
    let auth = AwsAuth::new(AwsAuthConfig {
        region: REGION.to_owned(),
        static_keys: Some((
            "AKIDREPLAY".to_owned(),
            SecretValue::new("replay-secret"),
            None,
        )),
        role_arn: None,
        external_id: None,
    })
    .unwrap();
    BedrockAdapter::sigv4_credentials(Arc::new(auth))
}

fn cell_dir(family: Family, mode: Mode) -> PathBuf {
    workspace_root()
        .join("tests/test_suite/fixtures/replay/bedrock")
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

/// `Some(samples)` when the cell has recordings; otherwise the case is skipped (`local`) or
/// fails (`release`, `record`).
fn recorded(test: &str, family: Family, mode: Mode) -> Option<Vec<PathBuf>> {
    let found = samples(family, mode);
    if !found.is_empty() {
        return Some(found);
    }
    let missing = format!(
        "recorded samples: replay/bedrock/{}/{}",
        family.dir(),
        mode.dir()
    );
    live::evaluate(
        live::mode().unwrap(),
        test,
        &[&missing],
        live::skip_log().unwrap(),
    )
    .unwrap();
    None
}

fn row(base: &str, model: &str) -> DeploymentRow {
    DeploymentRow {
        id: DeploymentId::new(Ulid::new()),
        model_group_id: ModelGroupId::new(Ulid::new()),
        owner_org: None,
        provider: PROVIDER_ID.to_owned(),
        endpoint: Endpoint::Url {
            base_url: Url::parse(base).unwrap(),
        },
        upstream_model: model.to_owned(),
        protocol: None,
        weight: 1,
        region: None,
        tags: Vec::new(),
        params: DeploymentParams {
            provider: BTreeMap::from([("region".to_owned(), REGION.to_owned())]),
            ..DeploymentParams::default()
        },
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

/// What one adapter call produced.
enum Produced {
    Complete(Value, Option<Usage>),
    Stream(Vec<Value>, Option<Usage>, Option<UpstreamError>),
    Failed(UpstreamError),
}

fn json_of<T: Serialize>(value: &T) -> Value {
    serde_json::to_value(value).unwrap()
}

async fn collect<R: Serialize, C: Serialize>(
    outcome: Result<Outcome<R, C>, UpstreamError>,
) -> Produced {
    match outcome {
        Err(error) => Produced::Failed(error),
        Ok(Outcome::Complete(response, usage)) => {
            Produced::Complete(json_of(&response), Some(usage))
        }
        Ok(Outcome::Stream(mut stream)) => {
            let mut events = Vec::new();
            let mut usage = None;
            while let Some(item) = stream.next().await {
                match item {
                    Ok(StreamItem::Event(chunk)) => events.push(json_of(&chunk)),
                    Ok(StreamItem::Usage(found)) => usage = Some(found),
                    Err(error) => return Produced::Stream(events, usage, Some(error)),
                }
            }
            Produced::Stream(events, usage, None)
        }
    }
}

fn call<'a, R>(
    request: R,
    view: &'a DeploymentView<'a>,
    creds: &'a ResolvedCredentials,
    span: &'a tracing::Span,
) -> Call<'a, R> {
    Call {
        request,
        deployment: view,
        credentials: creds,
        timeouts: Timeouts::default(),
        request_budget: Instant::now() + Duration::from_secs(60),
        cancel: CancellationToken::new(),
        span,
        attempt_index: 0,
        session_id: None,
        client_headers: litellm_ports::provider::ClientHeaders::default(),
    }
}

async fn produce(family: Family, row: &DeploymentRow, base: &Url, request: &Value) -> Produced {
    let view = DeploymentView {
        row,
        captured_model: None,
        base_url: base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let creds = credentials();
    let span = tracing::Span::none();
    let adapter = adapter();
    match family {
        Family::Chat => {
            let typed: chat::Request = serde_json::from_value(request.clone()).unwrap();
            collect(adapter.chat(call(typed, &view, &creds, &span)).await).await
        }
        Family::Msg => {
            let typed: messages::Request = serde_json::from_value(request.clone()).unwrap();
            collect(adapter.messages(call(typed, &view, &creds, &span)).await).await
        }
        Family::Ct => {
            let typed: messages::CountTokensRequest =
                serde_json::from_value(request.clone()).unwrap();
            match adapter
                .count_tokens(call(typed, &view, &creds, &span))
                .await
            {
                Ok(counted) => Produced::Complete(json_of(&counted), None),
                Err(error) => Produced::Failed(error),
            }
        }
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
        Family::Msg => StreamEvent {
            kind: value["type"].as_str().unwrap_or_default().to_owned(),
            index: value["index"].as_u64(),
            delta: ["text", "thinking", "partial_json"]
                .iter()
                .find_map(|key| value["delta"][key].as_str())
                .filter(|delta| !delta.is_empty())
                .map(str::to_owned),
            sequence_number: None,
        },
        _ => StreamEvent {
            kind: value["object"].as_str().unwrap_or_default().to_owned(),
            index: value["choices"][0]["index"].as_u64(),
            delta: value["choices"][0]["delta"]["content"]
                .as_str()
                .filter(|delta| !delta.is_empty())
                .map(str::to_owned),
            sequence_number: None,
        },
    }
}

fn observe(
    family: Family,
    produced: Produced,
    expect: &mut litellm_test_suite::replay::Expect,
    dir: &Path,
) -> Observed {
    let mut observed = Observed::default();
    match produced {
        Produced::Complete(body, usage) => {
            observed.status = 200;
            observed.body = Some(body);
            observed.usage = usage.as_ref().map(usage_meters);
        }
        Produced::Stream(events, usage, failure) => {
            observed.status = failure.as_ref().map_or(200, |e| e.status.unwrap_or(200));
            observed.events = events.iter().map(|e| stream_event(family, e)).collect();
            if family == Family::Chat && failure.is_none() {
                observed.events.push(StreamEvent {
                    kind: DONE.to_owned(),
                    index: None,
                    delta: None,
                    sequence_number: None,
                });
            }
            observed.usage = usage.as_ref().map(usage_meters);
        }
        Produced::Failed(error) => {
            observed.status = error.status.unwrap_or_default();
            if let Some(wanted) = expect.error.take() {
                assert_eq!(
                    wanted.code,
                    error.provider_code,
                    "{}: upstream error code",
                    dir.display()
                );
            }
        }
    }
    observed
}

async fn run_sample(dir: &Path, family: Family, mode: Mode) {
    let sample = Sample::load(dir).unwrap();
    let upstream = ReplayUpstream::start(&sample).await.unwrap();
    let model = sample.request["model"].as_str().unwrap_or_default();
    let base = Url::parse(&upstream.base_url).unwrap();
    let row = row(&upstream.base_url, model);
    let produced = produce(family, &row, &base, &sample.request).await;
    let mut expect = sample.expect.clone();
    let observed = observe(family, produced, &mut expect, dir);
    let upstream_result = upstream.finish();
    let mismatches: Vec<_> = compare(&expect, &observed)
        .into_iter()
        .filter(|m| !matches!(m.field, "F1" | "F7" | "F8" | "F10"))
        .collect();
    assert!(
        mismatches.is_empty(),
        "{} ({mode:?}): {mismatches:?}",
        dir.display()
    );
    upstream_result.unwrap();
}

async fn run_cell(test: &str, family: Family, mode: Mode) {
    let Some(dirs) = recorded(test, family, mode) else {
        return;
    };
    for dir in dirs {
        run_sample(&dir, family, mode).await;
    }
}

#[tokio::test]
async fn chat_non_stream() {
    run_cell(
        "e2e::recorded::bedrock::chat_non_stream",
        Family::Chat,
        Mode::NonStream,
    )
    .await;
}

#[tokio::test]
async fn chat_stream() {
    run_cell(
        "e2e::recorded::bedrock::chat_stream",
        Family::Chat,
        Mode::Stream,
    )
    .await;
}

#[tokio::test]
async fn msg_non_stream() {
    run_cell(
        "e2e::recorded::bedrock::msg_non_stream",
        Family::Msg,
        Mode::NonStream,
    )
    .await;
}

#[tokio::test]
async fn msg_stream() {
    run_cell(
        "e2e::recorded::bedrock::msg_stream",
        Family::Msg,
        Mode::Stream,
    )
    .await;
}

#[tokio::test]
async fn ct_non_stream() {
    run_cell(
        "e2e::recorded::bedrock::ct_non_stream",
        Family::Ct,
        Mode::NonStream,
    )
    .await;
}

/// The required upstream error samples of adr_010 section 2: auth (403), invalid request (400),
/// model not found (404) and context window (a 400 sample named `context*`), recorded in the
/// chat non-stream cell beside the successes and replayed by `chat_non_stream` too. This case
/// checks that the set exists.
#[tokio::test]
async fn error_samples_403_400_404_context() {
    let test = "e2e::recorded::bedrock::error_samples_403_400_404_context";
    let Some(dirs) = recorded(test, Family::Chat, Mode::NonStream) else {
        return;
    };
    let statuses: Vec<(String, u16)> = dirs
        .iter()
        .map(|dir| {
            let sample = Sample::load(dir).unwrap();
            let name = dir.file_name().unwrap().to_string_lossy().into_owned();
            (name, sample.expect.status)
        })
        .collect();
    for wanted in [403, 400, 404] {
        assert!(
            statuses.iter().any(|(_, status)| *status == wanted),
            "no recorded {wanted} sample in {statuses:?}"
        );
    }
    assert!(
        statuses
            .iter()
            .any(|(name, status)| name.starts_with("context") && *status == 400),
        "no recorded context-window sample in {statuses:?}"
    );
}

#[tokio::test]
async fn claude_thinking_continues_on_bedrock() {
    let test = "e2e::recorded::bedrock::claude_thinking_continues_on_bedrock";
    let Some(dirs) = recorded(test, Family::Chat, Mode::NonStream) else {
        return;
    };
    let thinking: Vec<&PathBuf> = dirs
        .iter()
        .filter(|dir| {
            dir.file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("claude_thinking"))
        })
        .collect();
    assert!(
        !thinking.is_empty(),
        "no claude_thinking sample under chat/non_stream"
    );
    for dir in thinking {
        let sample = Sample::load(dir).unwrap();
        let follow_up: Value = litellm_test_suite::read_json(&dir.join("request-2.json")).unwrap();
        let upstream = ReplayUpstream::start(&sample).await.unwrap();
        let base = Url::parse(&upstream.base_url).unwrap();
        let model = sample.request["model"].as_str().unwrap_or_default();
        let row = row(&upstream.base_url, model);
        let first = produce(Family::Chat, &row, &base, &sample.request).await;
        let Produced::Complete(body, _) = first else {
            upstream.abandon();
            panic!("{}: turn 1 did not complete", dir.display());
        };
        let message = body["choices"][0]["message"].clone();
        assert!(
            message["thinking_blocks"]
                .as_array()
                .is_some_and(|blocks| !blocks.is_empty()),
            "{}: turn 1 carried no thinking block",
            dir.display()
        );
        let mut second = follow_up.clone();
        let user_turn = second["messages"].as_array().cloned().unwrap_or_default();
        let mut messages = sample.request["messages"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        messages.push(message);
        messages.extend(user_turn);
        second["messages"] = Value::Array(messages);
        let next = produce(Family::Chat, &row, &base, &second).await;
        let finished = upstream.finish();
        assert!(
            matches!(next, Produced::Complete(..)),
            "{}: the follow-up turn failed",
            dir.display()
        );
        finished.unwrap();
    }
}
