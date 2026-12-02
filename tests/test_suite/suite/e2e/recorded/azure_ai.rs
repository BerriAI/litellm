//! `e2e::recorded::azure_ai::*`: the recorded cells of the azure_ai adapter (adr_010 section 2,
//! plan Task 38) and its live case. Each cell reads the samples under
//! `fixtures/replay/azure_ai/<family>/<mode>/`, serves their recorded exchanges from a
//! `ReplayUpstream` and compares what the adapter produced with the approved `expect.toml`
//! (adapter level: F3, F5, F6, F9 and the upstream error code; routing, cost, settlement and
//! headers belong to the gateway-level replay). Without samples or credentials a case skips in
//! `local` mode (recorded in `skipped.tsv`) and fails in `release` and `record` mode (E-LIVE-1).
//! The cases are registered in `docs/superpowers/live-acceptance-register.md` (G16). The same
//! harness replays the cohere cells (`super::cohere`).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use litellm_domain::router::Timeouts;
use litellm_domain::usage::Usage;
use litellm_infra_providers_azure_ai::AzureAiAdapter;
use litellm_infra_providers_native::cohere::{CohereAdapter, CohereDeps};
use litellm_ports::provider::{
    Call, ChatProvider, CountTokensProvider, DeploymentView, EmbeddingsProvider, MessagesProvider,
    ResolvedCredentials, UpstreamError,
};
use litellm_protocol::{chat, embeddings, messages};
use litellm_test_suite::live;
use litellm_test_suite::replay::{Observed, ReplayUpstream, Sample, StreamEvent, compare};
use litellm_test_suite::workspace_root;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use url::Url;

use super::{Produced, collect_stream, deps, json_of, typed, usage_meters};

const KEY: &str = "replay-key";
const CLAUDE_MODEL_VAR: &str = "LITELLM_TEST_AZURE_AI_CLAUDE_MODEL";
const KEY_VAR: &str = "LITELLM_TEST_AZURE_AI_API_KEY";
const BASE_VAR: &str = "LITELLM_TEST_AZURE_AI_BASE_URL";

#[derive(Debug, Clone, Copy)]
pub(super) enum Target {
    AzureAi,
    Cohere,
}

impl Target {
    fn dir(self) -> &'static str {
        match self {
            Target::AzureAi => "azure_ai",
            Target::Cohere => "cohere",
        }
    }

    /// The path the recorded exchanges were made under, below the replay upstream's base.
    fn base_path(self, family: Family) -> &'static str {
        match (self, family) {
            (Target::AzureAi, Family::Chat | Family::Emb) => "/models",
            _ => "",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Family {
    Chat,
    Msg,
    Ct,
    Emb,
}

impl Family {
    fn dir(self) -> &'static str {
        match self {
            Family::Chat => "chat",
            Family::Msg => "msg",
            Family::Ct => "ct",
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

fn cell_dir(target: Target, family: Family, mode: Mode) -> PathBuf {
    workspace_root()
        .join("tests/test_suite/fixtures/replay")
        .join(target.dir())
        .join(family.dir())
        .join(mode.dir())
}

/// The sample directories of one cell, sorted; empty when the cell has no recording.
pub(super) fn samples(target: Target, family: Family, mode: Mode) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(cell_dir(target, family, mode)) else {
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
    target: Target,
    family: Family,
    mode: Mode,
) -> Option<Vec<PathBuf>> {
    let found = samples(target, family, mode);
    if !found.is_empty() {
        return Some(found);
    }
    let missing = format!(
        "recorded samples: replay/{}/{}/{}",
        target.dir(),
        family.dir(),
        mode.dir()
    );
    let mode = live::mode().unwrap();
    live::evaluate(mode, test, &[&missing], live::skip_log().unwrap()).unwrap();
    None
}

/// Replays every sample of a recorded cell and compares it with its expectation.
pub(super) async fn run_cell(test: &str, target: Target, family: Family, mode: Mode) {
    let Some(dirs) = recorded(test, target, family, mode) else {
        return;
    };
    for dir in dirs {
        run_sample(&dir, target, family, mode).await;
    }
}

pub(super) fn deployment_row(
    target: Target,
    base_url: &str,
    model: &str,
) -> litellm_ports::config::DeploymentRow {
    use litellm_domain::ids::{DeploymentId, ModelGroupId};
    use litellm_domain::router::policy::{DeploymentParams, Endpoint};
    use ulid::Ulid;
    litellm_ports::config::DeploymentRow {
        id: DeploymentId::new(Ulid::new()),
        model_group_id: ModelGroupId::new(Ulid::new()),
        owner_org: None,
        provider: target.dir().to_owned(),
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

fn cohere() -> CohereAdapter {
    let shared = deps();
    CohereAdapter::new(CohereDeps {
        http: shared.http.clone(),
        global_policy: shared.global_policy.clone(),
        prices: Arc::clone(&shared.prices),
        clock: Arc::clone(&shared.clock),
    })
}

async fn produce(
    target: Target,
    family: Family,
    row: &litellm_ports::config::DeploymentRow,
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
    let azure_ai = AzureAiAdapter::new(&deps()).unwrap();
    let cohere = cohere();
    let creds: ResolvedCredentials = match target {
        Target::AzureAi => azure_ai.credentials_for(&key).unwrap(),
        Target::Cohere => cohere.credentials_for(&key).unwrap(),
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
    macro_rules! embed {
        ($adapter:expr) => {
            match $adapter
                .embed(call!(typed::<embeddings::Request>(request)))
                .await
            {
                Ok((resp, usage)) => Produced::Complete(json_of(&resp), usage),
                Err(err) => Produced::Failed(err),
            }
        };
    }
    match (target, family) {
        (Target::AzureAi, Family::Chat) => {
            collect_stream(azure_ai.chat(call!(typed::<chat::Request>(request))).await).await
        }
        (Target::AzureAi, Family::Msg) => {
            collect_stream(
                azure_ai
                    .messages(call!(typed::<messages::Request>(request)))
                    .await,
            )
            .await
        }
        (Target::AzureAi, Family::Ct) => {
            match azure_ai
                .count_tokens(call!(typed::<messages::CountTokensRequest>(request)))
                .await
            {
                Ok(resp) => Produced::Complete(json_of(&resp), Usage::estimated()),
                Err(err) => Produced::Failed(err),
            }
        }
        (Target::AzureAi, Family::Emb) => embed!(azure_ai),
        (Target::Cohere, Family::Chat) => {
            collect_stream(cohere.chat(call!(typed::<chat::Request>(request))).await).await
        }
        (Target::Cohere, Family::Emb) => embed!(cohere),
        (Target::Cohere, Family::Msg | Family::Ct) => Produced::Failed(UpstreamError {
            class: litellm_domain::router::UpstreamErrorClass::BadRequest,
            status: None,
            provider_code: None,
            retry_after: None,
            sent: false,
        }),
    }
}

fn stream_event(family: Family, value: &Value) -> StreamEvent {
    match family {
        Family::Msg => StreamEvent {
            kind: value["type"].as_str().unwrap_or_default().to_owned(),
            index: value["index"].as_u64(),
            delta: value["delta"]["text"]
                .as_str()
                .filter(|d| !d.is_empty())
                .map(str::to_owned),
            sequence_number: None,
        },
        _ => StreamEvent {
            kind: value["object"].as_str().unwrap_or_default().to_owned(),
            index: value["choices"][0]["index"].as_u64(),
            delta: value["choices"][0]["delta"]["content"]
                .as_str()
                .filter(|d| !d.is_empty())
                .map(str::to_owned),
            sequence_number: None,
        },
    }
}

async fn run_sample(dir: &Path, target: Target, family: Family, mode: Mode) {
    let sample = Sample::load(dir).unwrap();
    let upstream = ReplayUpstream::start(&sample).await.unwrap();
    let model = sample.request["model"].as_str().unwrap_or_default();
    let base = format!("{}{}", upstream.base_url, target.base_path(family));
    let row = deployment_row(target, &base, model);
    let produced = produce(
        target,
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
            if family != Family::Ct {
                observed.usage = Some(usage_meters(&usage));
            }
        }
        Produced::Stream(events, usage, failure) => {
            observed.status = failure.as_ref().map_or(200, |e| e.status.unwrap_or(200));
            observed.events = events.iter().map(|e| stream_event(family, e)).collect();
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

macro_rules! cell {
    ($name:ident, $family:expr, $mode:expr) => {
        #[tokio::test]
        async fn $name() {
            run_cell(
                concat!("e2e::recorded::azure_ai::", stringify!($name)),
                Target::AzureAi,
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

/// A real Claude call on Foundry: Messages answers with usage, and `count_tokens` (native and
/// free there) counts the same prompt.
#[tokio::test]
async fn live_claude_messages_and_count_tokens() {
    let test = "e2e::recorded::azure_ai::live_claude_messages_and_count_tokens";
    let Some(env) = live::require(test, &[KEY_VAR, BASE_VAR, CLAUDE_MODEL_VAR]).unwrap() else {
        return;
    };
    let adapter = AzureAiAdapter::new(&deps()).unwrap();
    let creds = adapter
        .credentials_for(&SecretValue::new(env[KEY_VAR].clone()))
        .unwrap();
    let model = &env[CLAUDE_MODEL_VAR];
    let base = Url::parse(&env[BASE_VAR]).unwrap();
    let row = deployment_row(Target::AzureAi, base.as_str(), model);
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let span = tracing::Span::none();
    let prompt = json!([{"role": "user", "content": "Say ok."}]);
    let messages_call = Call {
        request: serde_json::from_value::<messages::Request>(
            json!({"model": model, "max_tokens": 32, "messages": prompt}),
        )
        .unwrap(),
        deployment: &view,
        credentials: &creds,
        timeouts: Timeouts::default(),
        request_budget: Instant::now() + Duration::from_secs(120),
        cancel: CancellationToken::new(),
        span: &span,
        attempt_index: 0,
        session_id: None,
        client_headers: litellm_ports::provider::ClientHeaders::default(),
    };
    let litellm_ports::provider::Outcome::Complete(_, usage) =
        adapter.messages(messages_call).await.unwrap()
    else {
        panic!("a complete response expected");
    };
    assert!(usage.input_uncached > 0 && usage.output_text > 0);
    let count_call = Call {
        request: serde_json::from_value::<messages::CountTokensRequest>(
            json!({"model": model, "messages": prompt}),
        )
        .unwrap(),
        deployment: &view,
        credentials: &creds,
        timeouts: Timeouts::default(),
        request_budget: Instant::now() + Duration::from_secs(120),
        cancel: CancellationToken::new(),
        span: &span,
        attempt_index: 0,
        session_id: None,
        client_headers: litellm_ports::provider::ClientHeaders::default(),
    };
    let counted = adapter.count_tokens(count_call).await.unwrap();
    assert!(counted.input_tokens > 0);
}
