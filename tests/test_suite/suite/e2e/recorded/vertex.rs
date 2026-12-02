//! `e2e::recorded::vertex::*`: the recorded cells of the vertex_ai adapter (adr_010 section 2,
//! plan Task 37) and its live cases. `chat` is Gemini on the `google` publisher, `msg` is Claude
//! through `rawPredict`, `emb` is `predict`, `ct` is Claude's `count-tokens`. Each cell reads the
//! samples under `fixtures/replay/vertex_ai/<family>/<mode>/`, serves their recorded exchanges
//! from a `ReplayUpstream` and compares what the adapter produced with the approved `expect.toml`
//! (status F3, body F5, usage meters F6, the stream sequence F9, error code F4). The project and
//! location of the deployment are those of the recorded request path.
//!
//! With no sample on disk a case skips in `local` mode (recorded in `skipped.tsv`) and fails in
//! `release` and `record` mode (E-LIVE-1); the samples come from the recording batch of plan
//! Task 33 with the credentials of G16 (`LITELLM_TEST_GCP_SA_JSON_PATH`,
//! `LITELLM_TEST_VERTEX_PROJECT`, `LITELLM_TEST_VERTEX_LOCATION`,
//! `LITELLM_TEST_VERTEX_GEMINI_MODEL`, `LITELLM_TEST_VERTEX_CLAUDE_MODEL`,
//! `LITELLM_TEST_VERTEX_EMBEDDINGS_MODEL`). Registered in
//! `docs/superpowers/live-acceptance-register.md`.
//!
//! The runner here also serves `e2e::recorded::gemini` (`Which::Gemini`).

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
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_providers_google::GoogleDeps;
use litellm_infra_providers_google::gemini::GeminiAdapter;
use litellm_infra_providers_google::vertex::VertexAdapter;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, ChatProvider, CountTokensProvider, DeploymentView, EmbeddingsProvider, MessagesProvider,
    Outcome, PriceLookup, ProviderId, ResolvedCredentials, StreamItem, UpstreamError,
};
use litellm_protocol::{chat, embeddings, messages};
use litellm_test_suite::live;
use litellm_test_suite::replay::{Expect, Observed, ReplayUpstream, Sample, StreamEvent, compare};
use litellm_test_suite::workspace_root;
use litellm_util::secret::SecretValue;
use serde::Serialize;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use url::Url;

const DONE: &str = "[DONE]";
const REPLAY_TOKEN: &str = "replay-token";
const REPLAY_KEY: &str = "replay-key";
const REPLAY_HOST: &str = "127.0.0.1";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Which {
    Vertex,
    Gemini,
}

impl Which {
    fn dir(self) -> &'static str {
        match self {
            Which::Vertex => "vertex_ai",
            Which::Gemini => "gemini",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Family {
    Chat,
    Msg,
    Emb,
    Ct,
}

impl Family {
    fn dir(self) -> &'static str {
        match self {
            Family::Chat => "chat",
            Family::Msg => "msg",
            Family::Emb => "emb",
            Family::Ct => "ct",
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

struct Ulids;

impl IdGen for Ulids {
    fn ulid(&self) -> Ulid {
        Ulid::new()
    }
}

fn deps(policy: UrlPolicy, token_hosts: Vec<String>) -> GoogleDeps {
    GoogleDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: policy,
        prices: Arc::new(NoPrices),
        clock: Arc::new(ReplayClock),
        ids: Arc::new(Ulids),
        estimate_margin_permille: 100,
        extra_token_hosts: token_hosts,
    }
}

pub(super) fn replay_deps() -> GoogleDeps {
    let net: ipnet::IpNet = "127.0.0.0/8".parse().unwrap();
    deps(
        UrlPolicy::with_allowed(vec![net]),
        vec![REPLAY_HOST.to_owned()],
    )
}

fn cell_dir(which: Which, family: Family, mode: Mode) -> PathBuf {
    workspace_root()
        .join("tests/test_suite/fixtures/replay")
        .join(which.dir())
        .join(family.dir())
        .join(mode.dir())
}

fn samples(which: Which, family: Family, mode: Mode, prefix: Option<&str>) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(cell_dir(which, family, mode)) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .filter(|path| {
            prefix.is_none_or(|prefix| {
                path.file_name()
                    .is_some_and(|name| name.to_string_lossy().starts_with(prefix))
            })
        })
        .collect();
    dirs.sort();
    dirs
}

/// `Some(samples)` when the cell has recordings; otherwise the case is skipped (`local`) or
/// fails (`release`, `record`).
fn recorded(
    test: &str,
    which: Which,
    family: Family,
    mode: Mode,
    prefix: Option<&str>,
) -> Option<Vec<PathBuf>> {
    let found = samples(which, family, mode, prefix);
    if !found.is_empty() {
        return Some(found);
    }
    let missing = format!(
        "recorded samples: replay/{}/{}/{}{}",
        which.dir(),
        family.dir(),
        mode.dir(),
        prefix.map(|p| format!("/{p}*")).unwrap_or_default()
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

/// The project and location of a recorded Vertex AI path `/v1/projects/P/locations/L/...`.
fn project_and_location(path: &str) -> (String, String) {
    let parts: Vec<&str> = path.split('/').collect();
    let after = |key: &str| {
        parts
            .iter()
            .position(|part| *part == key)
            .and_then(|at| parts.get(at + 1))
            .map(|value| (*value).to_owned())
            .unwrap_or_default()
    };
    (after("projects"), after("locations"))
}

fn row(which: Which, base: &str, model: &str, params: &[(&str, String)]) -> DeploymentRow {
    DeploymentRow {
        id: DeploymentId::new(Ulid::new()),
        model_group_id: ModelGroupId::new(Ulid::new()),
        owner_org: None,
        provider: match which {
            Which::Vertex => "vertex_ai",
            Which::Gemini => "gemini",
        }
        .to_owned(),
        endpoint: Endpoint::Url {
            base_url: Url::parse(base).unwrap(),
        },
        upstream_model: model.to_owned(),
        protocol: None,
        weight: 1,
        region: None,
        tags: Vec::new(),
        params: DeploymentParams {
            provider: params
                .iter()
                .map(|(name, value)| ((*name).to_owned(), value.clone()))
                .collect::<BTreeMap<_, _>>(),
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

async fn produce(
    which: Which,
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
    let span = tracing::Span::none();
    match which {
        Which::Vertex => {
            let adapter = VertexAdapter::new(replay_deps());
            let creds = ResolvedCredentials::GcpToken(SecretValue::new(REPLAY_TOKEN));
            match family {
                Family::Chat => {
                    let typed: chat::Request = serde_json::from_value(request.clone()).unwrap();
                    collect(adapter.chat(call(typed, &view, &creds, &span)).await).await
                }
                Family::Msg => {
                    let typed: messages::Request = serde_json::from_value(request.clone()).unwrap();
                    collect(adapter.messages(call(typed, &view, &creds, &span)).await).await
                }
                Family::Emb => {
                    let typed: embeddings::Request =
                        serde_json::from_value(request.clone()).unwrap();
                    match adapter.embed(call(typed, &view, &creds, &span)).await {
                        Ok((response, usage)) => {
                            Produced::Complete(json_of(&response), Some(usage))
                        }
                        Err(error) => Produced::Failed(error),
                    }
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
        Which::Gemini => {
            let adapter = GeminiAdapter::new(replay_deps());
            let creds = adapter
                .credentials_for(&SecretValue::new(REPLAY_KEY))
                .unwrap();
            match family {
                Family::Chat => {
                    let typed: chat::Request = serde_json::from_value(request.clone()).unwrap();
                    collect(adapter.chat(call(typed, &view, &creds, &span)).await).await
                }
                Family::Emb => {
                    let typed: embeddings::Request =
                        serde_json::from_value(request.clone()).unwrap();
                    match adapter.embed(call(typed, &view, &creds, &span)).await {
                        Ok((response, usage)) => {
                            Produced::Complete(json_of(&response), Some(usage))
                        }
                        Err(error) => Produced::Failed(error),
                    }
                }
                Family::Msg | Family::Ct => Produced::Failed(UpstreamError {
                    class: litellm_domain::router::error_class::UpstreamErrorClass::BadRequest,
                    status: None,
                    provider_code: Some("family_not_served_by_the_gemini_adapter".to_owned()),
                    retry_after: None,
                    sent: false,
                }),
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

fn observe(family: Family, produced: Produced, expect: &mut Expect, dir: &Path) -> Observed {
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

/// Replays one sample and returns the usage meters the adapter reported.
async fn run_sample(
    dir: &Path,
    which: Which,
    family: Family,
    mode: Mode,
) -> Option<BTreeMap<String, Value>> {
    let sample = Sample::load(dir).unwrap();
    let upstream = ReplayUpstream::start(&sample).await.unwrap();
    let model = sample.request["model"].as_str().unwrap_or_default();
    let base = Url::parse(&upstream.base_url).unwrap();
    let recorded_path = sample
        .exchanges
        .first()
        .map(|exchange| exchange.record.request.path.clone())
        .unwrap_or_default();
    let (project, location) = project_and_location(&recorded_path);
    let params: Vec<(&str, String)> = match which {
        Which::Vertex => vec![("project", project), ("location", location)],
        Which::Gemini => Vec::new(),
    };
    let row = row(which, &upstream.base_url, model, &params);
    let produced = produce(which, family, &row, &base, &sample.request).await;
    let mut expect = sample.expect.clone();
    let observed = observe(family, produced, &mut expect, dir);
    let usage = observed.usage.clone();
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
    usage
}

pub(super) async fn run_cell(test: &str, which: Which, family: Family, mode: Mode) {
    let Some(dirs) = recorded(test, which, family, mode, None) else {
        return;
    };
    for dir in dirs {
        run_sample(&dir, which, family, mode).await;
    }
}

/// The samples `chat/non_stream/grounding_*` hold a Google Search grounded answer: the adapter
/// must report its queries as server tool calls.
pub(super) async fn run_grounding(test: &str, which: Which) {
    let Some(dirs) = recorded(
        test,
        which,
        Family::Chat,
        Mode::NonStream,
        Some("grounding_"),
    ) else {
        return;
    };
    for dir in dirs {
        let usage = run_sample(&dir, which, Family::Chat, Mode::NonStream)
            .await
            .unwrap();
        let calls = usage
            .get("server_tool_calls")
            .cloned()
            .unwrap_or(Value::Null);
        assert!(
            calls.as_array().is_some_and(|pairs| !pairs.is_empty()),
            "{}: grounding queries are counted as server tool calls: {calls}",
            dir.display()
        );
    }
}

// ---- Live cases (real upstream) ----

pub(super) struct Live {
    which: Which,
    base: Url,
    row: DeploymentRow,
    creds: ResolvedCredentials,
}

fn vertex_base(location: &str) -> String {
    if location == "global" {
        "https://aiplatform.googleapis.com".to_owned()
    } else {
        format!("https://{location}-aiplatform.googleapis.com")
    }
}

/// The live target of `which` for the model named by `model_var`, or `None` (skipped, recorded in
/// `skipped.tsv`) when the environment lacks the credentials.
pub(super) async fn live_target(test: &str, which: Which, model_var: &str) -> Option<Live> {
    let public = || deps(UrlPolicy::public_only(), Vec::new());
    match which {
        Which::Vertex => {
            let vars = live::require(
                test,
                &[
                    "LITELLM_TEST_GCP_SA_JSON_PATH",
                    "LITELLM_TEST_VERTEX_PROJECT",
                    "LITELLM_TEST_VERTEX_LOCATION",
                    model_var,
                ],
            )
            .unwrap()?;
            let json = std::fs::read_to_string(&vars["LITELLM_TEST_GCP_SA_JSON_PATH"]).unwrap();
            let creds = VertexAdapter::new(public())
                .service_account_credentials(&SecretValue::new(json))
                .await
                .unwrap();
            let location = vars["LITELLM_TEST_VERTEX_LOCATION"].clone();
            let base = vertex_base(&location);
            let row = row(
                which,
                &base,
                &vars[model_var],
                &[
                    ("project", vars["LITELLM_TEST_VERTEX_PROJECT"].clone()),
                    ("location", location),
                ],
            );
            Some(Live {
                which,
                base: Url::parse(&base).unwrap(),
                row,
                creds,
            })
        }
        Which::Gemini => {
            let vars = live::require(test, &["LITELLM_TEST_GEMINI_API_KEY", model_var]).unwrap()?;
            let creds = GeminiAdapter::new(public())
                .credentials_for(&SecretValue::new(&vars["LITELLM_TEST_GEMINI_API_KEY"]))
                .unwrap();
            let base = "https://generativelanguage.googleapis.com";
            Some(Live {
                which,
                base: Url::parse(base).unwrap(),
                row: row(which, base, &vars[model_var], &[]),
                creds,
            })
        }
    }
}

impl Live {
    fn view(&self) -> DeploymentView<'_> {
        DeploymentView {
            row: &self.row,
            captured_model: None,
            base_url: &self.base,
            provider_params: &self.row.params.provider,
            flags: None,
        }
    }

    fn deps(&self) -> GoogleDeps {
        deps(UrlPolicy::public_only(), Vec::new())
    }

    async fn chat(&self, request: Value) -> Result<(chat::Response, Usage), UpstreamError> {
        let view = self.view();
        let span = tracing::Span::none();
        let typed: chat::Request = serde_json::from_value(request).unwrap();
        let outcome = match self.which {
            Which::Vertex => {
                VertexAdapter::new(self.deps())
                    .chat(call(typed, &view, &self.creds, &span))
                    .await
            }
            Which::Gemini => {
                GeminiAdapter::new(self.deps())
                    .chat(call(typed, &view, &self.creds, &span))
                    .await
            }
        };
        match outcome? {
            Outcome::Complete(response, usage) => Ok((response, usage)),
            Outcome::Stream(_) => panic!("a stream, not a response"),
        }
    }

    async fn embed(&self, request: Value) -> Result<(embeddings::Response, Usage), UpstreamError> {
        let view = self.view();
        let span = tracing::Span::none();
        let typed: embeddings::Request = serde_json::from_value(request).unwrap();
        match self.which {
            Which::Vertex => {
                VertexAdapter::new(self.deps())
                    .embed(call(typed, &view, &self.creds, &span))
                    .await
            }
            Which::Gemini => {
                GeminiAdapter::new(self.deps())
                    .embed(call(typed, &view, &self.creds, &span))
                    .await
            }
        }
    }
}

pub(super) async fn live_chat(test: &str, which: Which) {
    let Some(target) =
        live_target(test, which, model_var(which, "GEMINI_MODEL", "CHAT_MODEL")).await
    else {
        return;
    };
    let (response, usage) = target
        .chat(json!({
            "model": "m", "max_tokens": 512,
            "messages": [{ "role": "user", "content": "Reply with the single word: pong" }]
        }))
        .await
        .unwrap();
    assert!(!response.choices.is_empty());
    assert_eq!(usage.usage_source, UsageSource::Upstream);
    assert!(usage.input_uncached > 0 && usage.requests == 1);
}

pub(super) async fn live_embeddings(test: &str, which: Which) {
    let Some(target) = live_target(
        test,
        which,
        model_var(which, "EMBEDDINGS_MODEL", "EMBEDDINGS_MODEL"),
    )
    .await
    else {
        return;
    };
    let (response, usage) = target
        .embed(json!({ "model": "m", "input": ["alpha", "beta"] }))
        .await
        .unwrap();
    assert_eq!(response.data.len(), 2);
    assert_eq!(usage.usage_source, UsageSource::Upstream);
}

pub(super) async fn live_grounding(test: &str, which: Which) {
    let Some(target) =
        live_target(test, which, model_var(which, "GEMINI_MODEL", "CHAT_MODEL")).await
    else {
        return;
    };
    let (_, usage) = target
        .chat(json!({
            "model": "m", "max_tokens": 1024, "web_search_options": {},
            "messages": [{ "role": "user", "content": "What is the latest stable version of Rust? Search the web." }]
        }))
        .await
        .unwrap();
    assert!(
        !usage.server_tool_calls.is_empty(),
        "a grounded answer reports its search queries"
    );
}

/// A thinking model that calls a tool returns a `thoughtSignature`; the follow-up turn that
/// replays the assistant message (with the signature the adapter tagged) is accepted.
pub(super) async fn live_thought_signature(test: &str, which: Which) {
    let Some(target) =
        live_target(test, which, model_var(which, "GEMINI_MODEL", "CHAT_MODEL")).await
    else {
        return;
    };
    let tools = json!([{ "type": "function", "function": {
        "name": "get_weather", "description": "Current weather of a city",
        "parameters": { "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] }
    }}]);
    let first = json!({
        "model": "m", "max_tokens": 2048, "tools": tools, "tool_choice": "required",
        "messages": [{ "role": "user", "content": "What is the weather in Paris?" }]
    });
    let (response, _) = target.chat(first.clone()).await.unwrap();
    let message = serde_json::to_value(&response.choices[0].message).unwrap();
    let call_id = message["tool_calls"][0]["id"].clone();
    let mut second = first;
    second["messages"] = json!([
        { "role": "user", "content": "What is the weather in Paris?" },
        message,
        { "role": "tool", "tool_call_id": call_id, "content": "{\"temp_c\": 18}" }
    ]);
    second["tool_choice"] = json!("none");
    let (answer, _) = target.chat(second).await.unwrap();
    assert!(!answer.choices.is_empty());
}

fn model_var(which: Which, vertex: &'static str, gemini: &'static str) -> &'static str {
    match (which, vertex, gemini) {
        (Which::Vertex, "GEMINI_MODEL", _) => "LITELLM_TEST_VERTEX_GEMINI_MODEL",
        (Which::Vertex, _, _) => "LITELLM_TEST_VERTEX_EMBEDDINGS_MODEL",
        (Which::Gemini, _, "CHAT_MODEL") => "LITELLM_TEST_GEMINI_CHAT_MODEL",
        (Which::Gemini, _, _) => "LITELLM_TEST_GEMINI_EMBEDDINGS_MODEL",
    }
}

async fn live_claude(test: &str) {
    let Some(target) = live_target(test, Which::Vertex, "LITELLM_TEST_VERTEX_CLAUDE_MODEL").await
    else {
        return;
    };
    let adapter = VertexAdapter::new(target.deps());
    let view = target.view();
    let span = tracing::Span::none();
    let request: messages::Request = serde_json::from_value(json!({
        "model": "m", "max_tokens": 64,
        "messages": [{ "role": "user", "content": "Reply with the single word: pong" }]
    }))
    .unwrap();
    let Outcome::Complete(_, usage) = adapter
        .messages(call(request, &view, &target.creds, &span))
        .await
        .unwrap()
    else {
        panic!("a stream, not a response");
    };
    assert_eq!(usage.usage_source, UsageSource::Upstream);
    assert!(usage.input_uncached > 0 && usage.output_text > 0);
    let counted: messages::CountTokensRequest = serde_json::from_value(json!({
        "model": "m", "messages": [{ "role": "user", "content": "Reply with the single word: pong" }]
    }))
    .unwrap();
    let counted = adapter
        .count_tokens(call(counted, &view, &target.creds, &span))
        .await
        .unwrap();
    assert!(counted.input_tokens > 0);
}

// ---- The cells ----

macro_rules! cell {
    ($name:ident, $family:expr, $mode:expr) => {
        #[tokio::test]
        async fn $name() {
            run_cell(
                concat!("e2e::recorded::vertex::", stringify!($name)),
                Which::Vertex,
                $family,
                $mode,
            )
            .await;
        }
    };
}

cell!(chat_non_stream, Family::Chat, Mode::NonStream);
cell!(chat_stream, Family::Chat, Mode::Stream);
cell!(msg_non_stream, Family::Msg, Mode::NonStream);
cell!(msg_stream, Family::Msg, Mode::Stream);
cell!(ct_non_stream, Family::Ct, Mode::NonStream);
cell!(emb_non_stream, Family::Emb, Mode::NonStream);

#[tokio::test]
async fn grounding_server_tool_counted() {
    run_grounding(
        "e2e::recorded::vertex::grounding_server_tool_counted",
        Which::Vertex,
    )
    .await;
}

#[tokio::test]
async fn chat_live() {
    live_chat("e2e::recorded::vertex::chat_live", Which::Vertex).await;
}

#[tokio::test]
async fn claude_live() {
    live_claude("e2e::recorded::vertex::claude_live").await;
}

#[tokio::test]
async fn embeddings_live() {
    live_embeddings("e2e::recorded::vertex::embeddings_live", Which::Vertex).await;
}

#[tokio::test]
async fn grounding_live() {
    live_grounding("e2e::recorded::vertex::grounding_live", Which::Vertex).await;
}

#[tokio::test]
async fn thought_signature_live() {
    live_thought_signature(
        "e2e::recorded::vertex::thought_signature_live",
        Which::Vertex,
    )
    .await;
}

pub(super) fn replay_row(which: Which, base: &str, model: &str) -> DeploymentRow {
    row(which, base, model, &[])
}
