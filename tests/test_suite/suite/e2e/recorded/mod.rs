//! Replay of the recorded provider samples (adr_010) through the provider adapters (plan Task 34).
//! Each case reads the samples of one cell under `fixtures/replay/<provider>/<family>/<mode>/`,
//! serves their recorded exchanges from a `ReplayUpstream` and compares what the adapter
//! produced with the approved `expect.toml`. With no sample on disk the case skips in `local`
//! mode (recorded in `skipped.tsv`) and fails in `release` and `record` mode (E-LIVE-1); the
//! samples come from the recording batch of plan Task 33.
//!
//! The comparison here is adapter-level: status (F3), body (F5), usage meters (F6), the stream
//! sequence (F9) and the upstream error code. Routing, ledger cost, settlement and headers
//! (F1, F7, F8, F10) need the gateway process and are compared by the gateway-level replay
//! once the server wiring of Task 26 serves these providers.

mod anthropic;
mod azure;
mod azure_ai;
mod bedrock;
mod bridges;
mod cache;
mod cohere;
mod compat;
#[path = "embeddings.rs"]
mod embeddings_cases;
mod gemini;
mod openai;
mod routing;
mod streaming;
mod vertex;

use std::collections::BTreeMap;
use std::path::PathBuf;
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
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_providers_compat::adapter::CompatDeps;
use litellm_infra_providers_compat::quirks::builtin_registry;
use litellm_infra_providers_openai::{AzureOpenAiAdapter, OpenAiAdapter};
use litellm_ports::clock::Clock;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, ChatProvider, CompletionProvider, DeploymentView, EmbeddingsProvider, Outcome,
    PriceLookup, ProviderId, ResolvedCredentials, ResponsesProvider, StreamItem, UpstreamError,
};
use litellm_protocol::{chat, completions, embeddings, responses};
use litellm_test_suite::live;
use litellm_test_suite::replay::{Expect, Observed, ReplayUpstream, Sample, StreamEvent, compare};

use super::replay_all::{self, Replayed, Scenario};
use litellm_test_suite::workspace_root;
use litellm_util::secret::SecretValue;
use serde::de::DeserializeOwned;
use serde_json::Value;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use url::Url;

const KEY: &str = "replay-key";
const DONE: &str = "[DONE]";

#[derive(Debug, Clone, Copy)]
pub(super) enum Provider {
    OpenAi,
    Azure,
}

impl Provider {
    fn dir(self) -> &'static str {
        match self {
            Provider::OpenAi => "openai",
            Provider::Azure => "azure",
        }
    }

    fn base_path(self) -> &'static str {
        match self {
            Provider::OpenAi => "/v1",
            Provider::Azure => "",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Family {
    Chat,
    Resp,
    Tc,
    Emb,
}

impl Family {
    fn dir(self) -> &'static str {
        match self {
            Family::Chat => "chat",
            Family::Resp => "resp",
            Family::Tc => "tc",
            Family::Emb => "emb",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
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

fn deps() -> CompatDeps {
    let net: IpNet = "127.0.0.0/8".parse().unwrap();
    CompatDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: UrlPolicy::with_allowed(vec![net]),
        quirks: builtin_registry(),
        prices: Arc::new(NoPrices),
        clock: Arc::new(ReplayClock),
        estimate_margin_permille: 100,
        ids: Arc::new(litellm_app::UlidGen),
    }
}

fn cell_dir(provider: Provider, family: Family, mode: Mode) -> PathBuf {
    workspace_root()
        .join("tests/test_suite/fixtures/replay")
        .join(provider.dir())
        .join(family.dir())
        .join(mode.dir())
}

/// The sample directories of one cell, sorted; empty when the cell has no recording.
pub(super) fn samples(provider: Provider, family: Family, mode: Mode) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(cell_dir(provider, family, mode)) else {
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
pub(super) fn recorded(
    test: &str,
    provider: Provider,
    family: Family,
    mode: Mode,
) -> Option<Vec<PathBuf>> {
    let found = samples(provider, family, mode);
    if !found.is_empty() {
        return Some(found);
    }
    let missing = format!(
        "recorded samples: replay/{}/{}/{}",
        provider.dir(),
        family.dir(),
        mode.dir()
    );
    let mode = live::mode().unwrap();
    live::evaluate(mode, test, &[&missing], live::skip_log().unwrap()).unwrap();
    None
}

/// The gateway-level cases of plan Tasks 41 and 42 read recorded cells of several providers
/// (`<provider>/<family>/<mode>`). `true` when every cell holds a sample; otherwise the case
/// is skipped (`local`) or fails (`release`, `record`) naming the cells that are missing.
pub(crate) fn cells_recorded(test: &str, cells: &[&str]) -> bool {
    let root = workspace_root().join("tests/test_suite/fixtures/replay");
    let missing: Vec<String> = cells
        .iter()
        .filter(|cell| {
            std::fs::read_dir(root.join(cell))
                .map(|entries| {
                    !entries
                        .filter_map(Result::ok)
                        .any(|entry| entry.path().is_dir())
                })
                .unwrap_or(true)
        })
        .map(|cell| format!("recorded samples: replay/{cell}"))
        .collect();
    let names: Vec<&str> = missing.iter().map(String::as_str).collect();
    live::evaluate(
        live::mode().unwrap(),
        test,
        &names,
        live::skip_log().unwrap(),
    )
    .unwrap()
}

/// Records a case as skipped (`local`) or fails it (`release`, `record`) because the cells it
/// names are recorded but no sample has the shape it needs (E-LIVE-1): an opportunistic sample
/// such as an overloaded attempt, or a continuation exchange.
pub(crate) fn shape_missing(test: &str, what: &str) {
    let missing = format!("recorded samples: {what}");
    drop(
        live::evaluate(
            live::mode().unwrap(),
            test,
            &[&missing],
            live::skip_log().unwrap(),
        )
        .unwrap(),
    );
}

/// Runs every sample of `cell` that `scenarios` gives scenarios for through the gateway, each
/// under each of its scenarios, and fails with every sample's reason when a replay or its
/// `check` fails. A sample that yields no scenario has not the shape the case needs; when none
/// of the cell has it the case is recorded as skipped for `what`, never passed.
pub(crate) async fn per_sample(
    test: &str,
    cell: &str,
    what: &str,
    scenarios: impl Fn(&Sample) -> Vec<Scenario>,
    check: impl Fn(&Replayed) -> Result<(), String>,
) {
    let mut failures = Vec::new();
    let mut ran = false;
    for dir in replay_all::cell_samples(cell) {
        let sample = match replay_all::load_sample(&dir) {
            Ok(sample) => sample,
            Err(err) => {
                failures.push(err);
                continue;
            }
        };
        for scenario in scenarios(&sample) {
            ran = true;
            let outcome = match replay_all::replay_scenario(test, &dir, &scenario).await {
                Ok(replayed) => check(&replayed),
                Err(err) => Err(err),
            };
            if let Err(err) = outcome {
                failures.push(format!("{}: {err}", dir.display()));
            }
        }
    }
    assert!(failures.is_empty(), "{test}: {failures:#?}");
    if !ran {
        shape_missing(test, what);
    }
}

/// The comparison of adr_010 §4 between the sample's approved expectation and what the gateway
/// produced, for a case that changes nothing the expectation covers.
pub(crate) fn matches_expectation(replayed: &Replayed) -> Result<(), String> {
    expectation_diff(&replayed.sample.expect, &replayed.observed)
}

/// The same comparison against `expect`, which a case relaxes for the fields its scenario
/// changes on purpose (the attempts of a retry, the cost of a cut attempt).
pub(crate) fn expectation_diff(expect: &Expect, observed: &Observed) -> Result<(), String> {
    let mismatches: Vec<String> = compare(expect, observed)
        .into_iter()
        .map(|m| format!("{}: {}", m.field, m.detail))
        .collect();
    if mismatches.is_empty() {
        Ok(())
    } else {
        Err(mismatches.join("; "))
    }
}

/// The chunks of the sample's first recorded exchange, which a cut counts in.
pub(crate) fn recorded_chunks(sample: &Sample) -> usize {
    sample.exchanges.first().map_or(0, |e| e.frames.len())
}

/// The text of the delta events of a response body that is a server-sent event stream.
pub(crate) fn streamed_text(body: &str) -> String {
    replay_all::sse_events(body)
        .into_iter()
        .filter_map(|event| event.delta)
        .collect()
}

/// The last reply the client got.
pub(crate) fn last_body(replayed: &Replayed) -> Result<&str, String> {
    replayed
        .replies
        .last()
        .map(|reply| reply.body.as_str())
        .ok_or_else(|| "the client got no reply".to_owned())
}

/// Replays every sample of a recorded cell and compares it with its expectation.
pub(super) async fn run_cell(test: &str, provider: Provider, family: Family, mode: Mode) {
    let Some(dirs) = recorded(test, provider, family, mode) else {
        return;
    };
    for dir in dirs {
        run_sample(&dir, provider, family, mode).await;
    }
}

fn typed<T: DeserializeOwned>(request: &Value) -> T {
    serde_json::from_value(request.clone()).unwrap()
}

fn deployment_row(provider: Provider, base_url: &str, model: &str) -> DeploymentRow {
    DeploymentRow {
        id: DeploymentId::new(Ulid::new()),
        model_group_id: ModelGroupId::new(Ulid::new()),
        owner_org: None,
        provider: provider.dir().to_owned(),
        endpoint: Endpoint::Url {
            base_url: Url::parse(base_url).unwrap(),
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

/// What one adapter call produced.
enum Produced {
    Complete(Value, Usage),
    Stream(Vec<Value>, Option<Usage>, Option<UpstreamError>),
    Failed(UpstreamError),
}

fn json_of<T: serde::Serialize>(value: &T) -> Value {
    serde_json::to_value(value).unwrap()
}

async fn collect_stream<C: serde::Serialize>(
    outcome: Result<Outcome<impl serde::Serialize, C>, UpstreamError>,
) -> Produced {
    match outcome {
        Err(err) => Produced::Failed(err),
        Ok(Outcome::Complete(resp, usage)) => Produced::Complete(json_of(&resp), usage),
        Ok(Outcome::Stream(mut stream)) => {
            let mut events = Vec::new();
            let mut usage = None;
            while let Some(item) = stream.next().await {
                match item {
                    Ok(StreamItem::Event(chunk)) => events.push(json_of(&chunk)),
                    Ok(StreamItem::Usage(u)) => usage = Some(u),
                    Err(err) => return Produced::Stream(events, usage, Some(err)),
                }
            }
            Produced::Stream(events, usage, None)
        }
    }
}

async fn produce(
    provider: Provider,
    family: Family,
    row: &DeploymentRow,
    base: &Url,
    request: &Value,
) -> Produced {
    let view = DeploymentView {
        row,
        captured_model: None,
        base_url: base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let key = SecretValue::new(KEY);
    let creds: ResolvedCredentials = match provider {
        Provider::OpenAi => OpenAiAdapter::openai(&deps())
            .unwrap()
            .credentials_for(&key)
            .unwrap(),
        Provider::Azure => AzureOpenAiAdapter::azure(&deps())
            .unwrap()
            .credentials_for(&key)
            .unwrap(),
    };
    let span = tracing::Span::none();
    macro_rules! call {
        ($req:expr) => {
            Call {
                request: $req,
                deployment: &view,
                credentials: &creds,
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
    macro_rules! on {
        ($adapter:expr) => {{
            let adapter = $adapter;
            match family {
                Family::Chat => {
                    collect_stream(adapter.chat(call!(typed::<chat::Request>(request))).await).await
                }
                Family::Resp => {
                    collect_stream(
                        adapter
                            .responses(call!(typed::<responses::Request>(request)))
                            .await,
                    )
                    .await
                }
                Family::Tc => {
                    collect_stream(
                        adapter
                            .complete(call!(typed::<completions::Request>(request)))
                            .await,
                    )
                    .await
                }
                Family::Emb => {
                    match adapter
                        .embed(call!(typed::<embeddings::Request>(request)))
                        .await
                    {
                        Ok((resp, usage)) => Produced::Complete(json_of(&resp), usage),
                        Err(err) => Produced::Failed(err),
                    }
                }
            }
        }};
    }
    match provider {
        Provider::OpenAi => on!(OpenAiAdapter::openai(&deps()).unwrap()),
        Provider::Azure => on!(AzureOpenAiAdapter::azure(&deps()).unwrap()),
    }
}

fn usage_meters(usage: &Usage) -> BTreeMap<String, Value> {
    match json_of(usage) {
        Value::Object(map) => map.into_iter().collect(),
        _ => BTreeMap::new(),
    }
}

fn stream_event(family: Family, value: &Value) -> StreamEvent {
    let kind = match family {
        Family::Resp => value["type"].as_str().unwrap_or_default().to_owned(),
        _ => value["object"].as_str().unwrap_or_default().to_owned(),
    };
    let (index, delta) = match family {
        Family::Resp => (value["output_index"].as_u64(), value["delta"].as_str()),
        Family::Tc => (
            value["choices"][0]["index"].as_u64(),
            value["choices"][0]["text"].as_str(),
        ),
        _ => (
            value["choices"][0]["index"].as_u64(),
            value["choices"][0]["delta"]["content"].as_str(),
        ),
    };
    StreamEvent {
        kind,
        index,
        delta: delta.filter(|d| !d.is_empty()).map(str::to_owned),
        sequence_number: value["sequence_number"].as_u64(),
    }
}

async fn run_sample(dir: &std::path::Path, provider: Provider, family: Family, mode: Mode) {
    let sample = Sample::load(dir).unwrap();
    let upstream = ReplayUpstream::start(&sample).await.unwrap();
    let model = sample.request["model"].as_str().unwrap_or_default();
    let base = format!("{}{}", upstream.base_url, provider.base_path());
    let row = deployment_row(provider, &base, model);
    let produced = produce(
        provider,
        family,
        &row,
        &Url::parse(&base).unwrap(),
        &sample.request,
    )
    .await;
    let mut expect = sample.expect.clone();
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
            if matches!(family, Family::Chat | Family::Tc) && failure.is_none() {
                observed.events.push(StreamEvent {
                    kind: DONE.to_owned(),
                    index: None,
                    delta: None,
                    sequence_number: None,
                });
            }
            observed.usage = usage.as_ref().map(usage_meters);
        }
        Produced::Failed(err) => {
            observed.status = err.status.unwrap_or_default();
            if let Some(wanted) = expect.error.take() {
                assert_eq!(
                    wanted.code,
                    err.provider_code,
                    "{}: upstream error code",
                    dir.display()
                );
            }
        }
    }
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
