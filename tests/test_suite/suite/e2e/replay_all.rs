//! The generic replay driver of gate 4 (adr_010 section 6). It enumerates every sample under
//! `fixtures/replay/<provider>/<family>/<mode>/<sample_id>/`, starts the gateway process in front
//! of a `ReplayUpstream` serving the sample's recorded exchanges, sends the sample's client
//! request, compares what the client and the ledger show with the approved expectation, and
//! writes `dist/test_suite/replay_results.json`, one `{id, cell, pass, mismatches}` entry per
//! sample, which `xtask replay-gate` reads.
//!
//! The gateway configuration of a sample is `gateway.toml` (design section 11, replay layout):
//! one shared file at the replay root and an optional file next to the sample that replaces the
//! group of the same name. Unknown keys are refused and a credential field may only hold the
//! placeholder; a deployment that declares a credential is not replayed (the gateway cannot
//! decrypt a placeholder credential) and fails by name. With no sample on disk the run passes
//! and writes an empty list, which `replay-gate` reads as every cell missing.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::cache::CachePolicy;
use litellm_domain::router::policy::{DeploymentParams, Endpoint, RoutingPolicy};
use litellm_infra_postgres::ids::to_uuid;
use litellm_test_suite::faults::{Fault, Window};
use litellm_test_suite::replay::{
    Observed, ObservedAttempt, ObservedError, ObservedSettlement, ReplayUpstream, Sample,
    SampleExchange, StreamEvent, compare,
};
use litellm_test_suite::tenant::{GroupPolicy, ModelFixture, TenantFixture};
use litellm_test_suite::workspace_root;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use ulid::Ulid;
use url::Url;
use uuid::Uuid;

use crate::server::p3_wiring::{Reply, post_request, send, test_key};
use crate::server::{Fixture, STARTUP, is_step, set};

const BATCHES_DIR: &str = "batches";
const GATEWAY_FILE: &str = "gateway.toml";
/// The only value a credential field may hold: replay never carries a real credential.
pub(crate) const PLACEHOLDER: &str = "replay-placeholder";
const SETTLE_WITHIN: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct SampleResult {
    id: String,
    cell: String,
    pass: bool,
    mismatches: Vec<String>,
}

// ---- gateway.toml ----

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GatewayFile {
    #[serde(default)]
    pub(crate) group: Vec<GroupConfig>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GroupConfig {
    /// The model group the client request names (`model` of `request.json`).
    pub(crate) name: String,
    /// The provider id stored on the deployment rows.
    pub(crate) provider: String,
    pub(crate) deployment: Vec<DeploymentConfig>,
    /// The groups the gateway falls back to, by name, per failure class.
    #[serde(default)]
    pub(crate) fallbacks: FallbackConfig,
}

/// Fallback chains of a group: the names of groups defined in the same gateway file.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FallbackConfig {
    #[serde(default)]
    pub(crate) generic: Vec<String>,
    #[serde(default)]
    pub(crate) context_window: Vec<String>,
    #[serde(default)]
    pub(crate) content_policy: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeploymentConfig {
    /// The deployment id of the recording; `expect.toml` attempts name deployments by it.
    pub(crate) label: String,
    /// The upstream model name.
    pub(crate) model: String,
    /// Path the recorded upstream URL is served under (for example `/v1`).
    #[serde(default)]
    pub(crate) base_path: String,
    /// A credential; may only be the placeholder.
    pub(crate) api_key: Option<String>,
}

pub(crate) fn parse_gateway(text: &str) -> Result<GatewayFile, String> {
    let file: GatewayFile = toml::from_str(text).map_err(|err| format!("gateway.toml: {err}"))?;
    for group in &file.group {
        if group.deployment.is_empty() {
            return Err(format!("group `{}` has no deployment", group.name));
        }
        for deployment in &group.deployment {
            if let Some(key) = &deployment.api_key
                && key != PLACEHOLDER
            {
                return Err(format!(
                    "group `{}` deployment `{}`: api_key must be `{PLACEHOLDER}`, a real credential is never allowed",
                    group.name, deployment.label
                ));
            }
        }
    }
    Ok(file)
}

fn load_gateway(path: &Path) -> Result<Option<GatewayFile>, String> {
    if !path.is_file() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(path).map_err(|err| format!("{}: {err}", path.display()))?;
    parse_gateway(&text).map(Some)
}

/// The group a sample runs against: the sample's own file wins over the shared one.
pub(crate) fn resolve_group(
    shared: Option<&GatewayFile>,
    own: Option<&GatewayFile>,
    model: &str,
) -> Result<GroupConfig, String> {
    [own, shared]
        .into_iter()
        .flatten()
        .find_map(|file| file.group.iter().find(|group| group.name == model))
        .cloned()
        .ok_or_else(|| format!("no gateway configuration for model group `{model}`"))
}

// ---- the sample tree ----

fn subdirs(dir: &Path) -> std::io::Result<Vec<PathBuf>> {
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            out.push(path);
        }
    }
    out.sort();
    Ok(out)
}

fn name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

struct SampleDir {
    id: String,
    cell: String,
    family: String,
    path: PathBuf,
}

fn enumerate(root: &Path) -> std::io::Result<Vec<SampleDir>> {
    let mut out = Vec::new();
    for provider in subdirs(root)? {
        for family in subdirs(&provider)? {
            if name(&family) == BATCHES_DIR {
                continue;
            }
            for mode in subdirs(&family)? {
                let cell = format!("{}/{}/{}", name(&provider), name(&family), name(&mode));
                for sample in subdirs(&mode)? {
                    out.push(SampleDir {
                        id: format!("{cell}/{}", name(&sample)),
                        cell: cell.clone(),
                        family: client_family(&name(&provider), &name(&family), &name(&mode)),
                        path: sample,
                    });
                }
            }
        }
    }
    Ok(out)
}

// ---- the gateway replay ----

/// The provider directory of the bridge samples: `bridges/<bridge>/<mode>/<sample>`, a request of
/// the bridge's source protocol answered through its target protocol. The directory under it
/// names the bridge, not a family.
pub(crate) const BRIDGES_DIR: &str = "bridges";

/// The family whose client path a sample is sent to: the family directory itself, or for a
/// bridge sample the family of the bridge's source protocol and mode. The model group of a
/// generateContent or a2a sample is the `model` of its `request.json`: it goes in the request
/// path (`/v1beta/models/{model}:generateContent`, `:streamGenerateContent?alt=sse`) or names the
/// agent (`/a2a/{agent}`) and is not sent in the body.
pub(crate) fn client_family(provider: &str, directory: &str, mode: &str) -> String {
    if provider != BRIDGES_DIR {
        return directory.to_owned();
    }
    let streaming = mode == "stream";
    match directory {
        "b1" | "b2" => "chat",
        "b3" | "b4" => "msg",
        "b5" | "b6" => "resp",
        "b7a" | "b7b" | "b7c" => "tc",
        "b9a" | "b9b" | "b9c" => "interactions",
        "b8a" | "b8b" | "b8c" if streaming => "generate_content_stream",
        "b8a" | "b8b" | "b8c" => "generate_content",
        "b10a" | "b10b" | "b10c" if streaming => "a2a_stream",
        "b10a" | "b10b" | "b10c" => "a2a",
        other => other,
    }
    .to_owned()
}

fn client_path(family: &str, request: &Value) -> Option<String> {
    let model = request.get("model").and_then(Value::as_str);
    Some(match family {
        "generate_content" => format!("/v1beta/models/{}:generateContent", model?),
        "generate_content_stream" => {
            format!("/v1beta/models/{}:streamGenerateContent?alt=sse", model?)
        }
        "a2a" | "a2a_stream" => format!("/a2a/{}", model?),
        _ => return client_fixed(family).map(str::to_owned),
    })
}

/// The body a client of `family` sends for the recorded `request`: the request itself, without the
/// model for generateContent, and for a2a a JSON-RPC `message/send` or `message/stream` call whose
/// params are the request without the agent (a request that already is a JSON-RPC call is sent
/// as it is).
fn client_body(family: &str, request: &Value) -> String {
    let without_model = || {
        let mut rest = request.clone();
        if let Some(map) = rest.as_object_mut() {
            map.remove("model");
        }
        rest
    };
    match family {
        "generate_content" | "generate_content_stream" => without_model().to_string(),
        "a2a" | "a2a_stream" if request.get("jsonrpc").is_some() => request.to_string(),
        "a2a" | "a2a_stream" => serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": if family == "a2a_stream" { "message/stream" } else { "message/send" },
            "params": without_model(),
        })
        .to_string(),
        _ => request.to_string(),
    }
}

fn client_fixed(family: &str) -> Option<&'static str> {
    Some(match family {
        "chat" => "/v1/chat/completions",
        "msg" => "/v1/messages",
        "resp" => "/v1/responses",
        "tc" => "/v1/completions",
        "emb" => "/v1/embeddings",
        "interactions" => "/v1beta/interactions",
        _ => return None,
    })
}

fn text(value: &str) -> toml::Value {
    toml::Value::String(value.to_owned())
}

/// Splits an SSE body into the events F9 compares.
pub(crate) fn sse_events(body: &str) -> Vec<StreamEvent> {
    body.split("\n\n")
        .filter_map(|block| {
            let mut event = None;
            let mut data = None;
            for line in block.lines() {
                if let Some(rest) = line.strip_prefix("event:") {
                    event = Some(rest.trim().to_owned());
                } else if let Some(rest) = line.strip_prefix("data:") {
                    data = Some(rest.trim().to_owned());
                }
            }
            let data = data?;
            if data == "[DONE]" {
                return Some(StreamEvent {
                    kind: "[DONE]".to_owned(),
                    index: None,
                    delta: None,
                    sequence_number: None,
                });
            }
            let json: Value = serde_json::from_str(&data).ok()?;
            let kind = event
                .or_else(|| json.get("type").and_then(Value::as_str).map(str::to_owned))
                .unwrap_or_else(|| "chunk".to_owned());
            let choice = json.pointer("/choices/0");
            let index = choice
                .and_then(|c| c.get("index"))
                .or_else(|| json.get("index"))
                .and_then(Value::as_u64);
            let delta = choice
                .and_then(|c| c.pointer("/delta/content").or_else(|| c.get("text")))
                .or_else(|| json.pointer("/delta/text"))
                .or_else(|| json.get("delta"))
                .and_then(Value::as_str)
                .map(str::to_owned);
            Some(StreamEvent {
                kind,
                index,
                delta,
                sequence_number: json.get("sequence_number").and_then(Value::as_u64),
            })
        })
        .collect()
}

struct LedgerRow {
    attempt_index: i32,
    deployment: Option<Uuid>,
    cost: String,
    price_version: String,
    basis: Option<String>,
    detail: Value,
    evidence: Option<Value>,
}

async fn ledger(pool: &sqlx::PgPool) -> Vec<LedgerRow> {
    sqlx::query!(
        r#"SELECT se.attempt_index, se.deployment_id, se.cost::text AS "cost!",
                  cv.content_sha256 || ':' || se.overrides_revision::text AS "price_version!",
                  se.settlement_basis, se.detail, se.evidence
           FROM spend_events se JOIN catalog_versions cv ON cv.id = se.catalog_version_id
           WHERE se.kind = 'usage' ORDER BY se.event_at, se.attempt_index"#
    )
    .fetch_all(pool)
    .await
    .unwrap()
    .into_iter()
    .map(|row| LedgerRow {
        attempt_index: row.attempt_index,
        deployment: row.deployment_id,
        cost: row.cost,
        price_version: row.price_version,
        basis: row.settlement_basis,
        detail: row.detail,
        evidence: row.evidence,
    })
    .collect()
}

async fn open_operations(pool: &sqlx::PgPool) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM billing_operations
           WHERE state IN ('reserved', 'dispatched', 'async_pending')"#
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

fn error_of(body: Option<&Value>) -> Option<ObservedError> {
    let error = body?.get("error")?;
    Some(ObservedError {
        error_type: error.get("type")?.as_str()?.to_owned(),
        code: error.get("code").and_then(Value::as_str).map(str::to_owned),
    })
}

/// How a gateway-level case runs a sample beyond the plain replay of its own exchange: the group
/// it asks the gateway for, the faults between gateway and upstream, the exchanges the upstream
/// serves besides the sample's own, and the requests the client sends. The recorded bytes are
/// never altered: an exchange that is served twice is the same recorded exchange.
#[derive(Default)]
pub(crate) struct Scenario {
    pub(crate) routing: RoutingPolicy,
    pub(crate) cache: CachePolicy,
    pub(crate) params: DeploymentParams,
    /// A fault injected into the connections of the window to the upstream.
    pub(crate) fault: Option<(Fault, Window)>,
    /// How many times each recorded exchange of the sample is served; 0 is once.
    pub(crate) serve_times: usize,
    /// Exchanges of other samples the upstream serves too, after the sample's own.
    pub(crate) also: Vec<SampleExchange>,
    /// The bodies the client sends in turn; empty is the sample's own request once.
    pub(crate) requests: Vec<Value>,
    /// A recorded exchange the gateway never asked for is not a failure: the scenario fails the
    /// request before the exchange is reached. A request with no recorded answer still is.
    pub(crate) tolerate_unused: bool,
}

impl Scenario {
    fn served(&self, sample: &Sample) -> Sample {
        let times = self.serve_times.max(1);
        let mut exchanges: Vec<SampleExchange> = Vec::new();
        for _ in 0..times {
            exchanges.extend(sample.exchanges.iter().cloned());
        }
        exchanges.extend(self.also.iter().cloned());
        for (index, exchange) in exchanges.iter_mut().enumerate() {
            exchange.record.attempt_index = u32::try_from(index).unwrap_or(u32::MAX);
        }
        Sample {
            request: sample.request.clone(),
            exchanges,
            expect: sample.expect.clone(),
        }
    }
}

/// What a gateway-level run produced: the client's replies in order, the observation of the last
/// one against the ledger, and the settlement basis of every ledger row.
pub(crate) struct Replayed {
    pub(crate) sample: Sample,
    pub(crate) replies: Vec<Reply>,
    pub(crate) observed: Observed,
    pub(crate) bases: Vec<String>,
}

async fn replay_through_gateway(
    case: &str,
    sample: &Sample,
    family: &str,
    group: &GroupConfig,
    targets: &[GroupConfig],
    scenario: &Scenario,
) -> Result<Replayed, String> {
    let path = client_path(family, &sample.request)
        .ok_or_else(|| format!("family `{family}` has no client path"))?;
    let served = scenario.served(sample);
    let upstream = match scenario.fault {
        Some((fault, window)) => ReplayUpstream::start_with_fault_in(&served, fault, window).await,
        None => ReplayUpstream::start(&served).await,
    }
    .map_err(|err| format!("replay upstream: {err}"))?;
    let outcome = run_gateway(
        case,
        sample,
        family,
        &path,
        group,
        targets,
        &upstream.base_url,
        scenario,
    )
    .await;
    match &outcome {
        Ok(_) => {
            if let Err(failure) = upstream.finish()
                && !(scenario.tolerate_unused && failure.unmatched.is_empty())
            {
                return Err(format!("F2: {failure}"));
            }
        }
        Err(_) => upstream.abandon(),
    }
    outcome
}

/// Creates `group` with its deployments and a grant to the organization.
async fn create_group(
    pool: &sqlx::PgPool,
    (org, user): (Ulid, Ulid),
    group: &GroupConfig,
    policy: &GroupPolicy,
    upstream_url: &str,
    params: &DeploymentParams,
    labels: &mut HashMap<Uuid, String>,
) -> Result<litellm_domain::ids::ModelGroupId, String> {
    let group_id = ModelFixture::group(pool, None, &group.name, ModelGroupKind::Exact, policy)
        .await
        .map_err(|err| err.to_string())?;
    for deployment in &group.deployment {
        let base = Url::parse(&format!("{upstream_url}{}", deployment.base_path))
            .map_err(|err| err.to_string())?;
        let id = ModelFixture::deployment(
            pool,
            group_id,
            &group.provider,
            &Endpoint::Url { base_url: base },
            &deployment.model,
            params,
        )
        .await
        .map_err(|err| err.to_string())?;
        labels.insert(to_uuid(id.ulid()), deployment.label.clone());
    }
    sqlx::query!(
        "INSERT INTO grants (id, model_group_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
        to_uuid(Ulid::new()),
        to_uuid(group_id.ulid()),
        to_uuid(org),
        to_uuid(user)
    )
    .execute(pool)
    .await
    .map_err(|err| err.to_string())?;
    Ok(group_id)
}

async fn run_gateway(
    case: &str,
    sample: &Sample,
    family: &str,
    path: &str,
    group: &GroupConfig,
    targets: &[GroupConfig],
    upstream_url: &str,
    scenario: &Scenario,
) -> Result<Replayed, String> {
    let fx = Fixture::new(case);
    let pool = fx.db.pool().await.map_err(|err| err.to_string())?;
    let key = test_key();
    let ids = TenantFixture::insert_org_team_key_with_secret(&pool, &key)
        .await
        .map_err(|err| err.to_string())?;
    let mut labels: HashMap<Uuid, String> = HashMap::new();
    let mut fallbacks = litellm_domain::router::fallback::FallbackPolicy::default();
    let mut chains = [
        (&group.fallbacks.generic, &mut fallbacks.generic),
        (
            &group.fallbacks.context_window,
            &mut fallbacks.context_window,
        ),
        (
            &group.fallbacks.content_policy,
            &mut fallbacks.content_policy,
        ),
    ];
    let mut made: HashMap<&str, litellm_domain::ids::ModelGroupId> = HashMap::new();
    for (names, ids_of_chain) in &mut chains {
        for name in names.iter() {
            let target = targets
                .iter()
                .find(|target| target.name == *name)
                .ok_or_else(|| format!("fallback group `{name}` is not defined"))?;
            let id = match made.get(name.as_str()) {
                Some(id) => *id,
                None => {
                    let id = create_group(
                        &pool,
                        (ids.org, ids.user),
                        target,
                        &GroupPolicy::default(),
                        upstream_url,
                        &scenario.params,
                        &mut labels,
                    )
                    .await?;
                    made.insert(name.as_str(), id);
                    id
                }
            };
            ids_of_chain.push(id);
        }
    }
    let mut routing = scenario.routing.clone();
    routing.fallbacks = fallbacks;
    let policy = GroupPolicy {
        routing,
        cache: scenario.cache.clone(),
        ..GroupPolicy::default()
    };
    create_group(
        &pool,
        (ids.org, ids.user),
        group,
        &policy,
        upstream_url,
        &scenario.params,
        &mut labels,
    )
    .await?;
    let mut config = fx.config();
    set(
        &mut config,
        "http.egress.allow_private_cidrs",
        toml::Value::Array(vec![text("127.0.0.0/8")]),
    );
    let server = fx.spawn(case, &config, &[]);
    server
        .wait_for_log(|line| is_step(line, "ready"), STARTUP)
        .await
        .map_err(|err| err.to_string())?;
    let bodies: Vec<String> = if scenario.requests.is_empty() {
        vec![client_body(family, &sample.request)]
    } else {
        scenario
            .requests
            .iter()
            .map(|request| client_body(family, request))
            .collect()
    };
    let mut replies = Vec::new();
    for body in &bodies {
        replies.push(send(server.port(), &post_request(path, Some(&key), &[], body)).await);
        let deadline = Instant::now() + SETTLE_WITHIN;
        while open_operations(&pool).await > 0 {
            if Instant::now() > deadline {
                return Err("an operation stayed open after the settle window".to_owned());
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }
    let rows = ledger(&pool).await;
    let last_request = bodies
        .last()
        .and_then(|b| serde_json::from_str::<Value>(b).ok());
    let streamed = family.ends_with("_stream")
        || last_request
            .as_ref()
            .and_then(|r| r.get("stream"))
            .and_then(Value::as_bool)
            == Some(true);
    let reply = replies
        .last()
        .ok_or_else(|| "the client sent nothing".to_owned())?;
    let parsed: Option<Value> = serde_json::from_str(&reply.body).ok();
    let mut observed = Observed {
        status: reply.status,
        headers: reply
            .headers
            .iter()
            .map(|(n, v)| (n.to_lowercase(), v.clone()))
            .collect::<BTreeMap<_, _>>(),
        ..Observed::default()
    };
    observed.model_group = observed.headers.get("x-litellm-model-group").cloned();
    if streamed && reply.status == 200 {
        observed.events = sse_events(&reply.body);
    } else {
        observed.error = error_of(parsed.as_ref());
        observed.body = parsed;
    }
    let served = scenario.served(sample);
    observed.attempts = rows
        .iter()
        .filter_map(|row| {
            let index = u32::try_from(row.attempt_index).ok()?;
            let label = labels.get(&row.deployment?)?.clone();
            let status = served
                .exchanges
                .iter()
                .find(|e| e.record.attempt_index == index)
                .and_then(|e| e.record.response.as_ref())
                .map(|r| r.status)?;
            Some(ObservedAttempt {
                attempt_index: index,
                deployment: label,
                status,
            })
        })
        .collect();
    if let Some(last) = rows.last() {
        observed.cost = Some(
            rows.iter()
                .map(|r| r.cost.parse::<Decimal>())
                .sum::<Result<Decimal, _>>()
                .map_err(|e| e.to_string())?,
        );
        observed.price_version = Some(last.price_version.clone());
        observed.usage = last
            .detail
            .as_object()
            .and_then(|variants| variants.values().next())
            .and_then(|variant| variant.get("usage"))
            .and_then(Value::as_object)
            .map(|map| map.iter().map(|(k, v)| (k.clone(), v.clone())).collect());
        observed.settlement = last.basis.clone().map(|basis| ObservedSettlement {
            basis,
            evidence: last.evidence.clone(),
        });
    }
    let bases = rows.iter().filter_map(|row| row.basis.clone()).collect();
    Ok(Replayed {
        sample: sample.clone(),
        replies,
        observed,
        bases,
    })
}

/// The sample of `dir` and the group the gateway is configured with for it.
fn prepare(
    root: &Path,
    shared: Option<&GatewayFile>,
    dir: &SampleDir,
) -> Result<(Sample, GroupConfig, Vec<GroupConfig>), String> {
    let sample = Sample::load(&dir.path).map_err(|err| format!("sample does not load: {err}"))?;
    let own = load_gateway(&dir.path.join(GATEWAY_FILE))?;
    let model = sample
        .request
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let group = resolve_group(shared, own.as_ref(), model)?;
    if group.deployment.iter().any(|d| d.api_key.is_some()) {
        return Err(format!(
            "not replayed: group `{}` declares a credential and the gateway cannot decrypt a placeholder credential (root {})",
            group.name,
            root.display()
        ));
    }
    let mut targets: Vec<GroupConfig> = Vec::new();
    let chains = [
        &group.fallbacks.generic,
        &group.fallbacks.context_window,
        &group.fallbacks.content_policy,
    ];
    for name in chains.into_iter().flatten() {
        if !targets.iter().any(|target| target.name == *name) {
            targets.push(resolve_group(shared, own.as_ref(), name)?);
        }
    }
    Ok((sample, group, targets))
}

async fn replay_sample(root: &Path, shared: Option<&GatewayFile>, dir: &SampleDir) -> Vec<String> {
    let (sample, group, targets) = match prepare(root, shared, dir) {
        Ok(prepared) => prepared,
        Err(err) => return vec![err],
    };
    let case = format!("replay_{}", dir.id.replace('/', "_"));
    match replay_through_gateway(
        &case,
        &sample,
        &dir.family,
        &group,
        &targets,
        &Scenario::default(),
    )
    .await
    {
        Ok(replayed) => compare(&sample.expect, &replayed.observed)
            .into_iter()
            .map(|m| format!("{}: {}", m.field, m.detail))
            .collect(),
        Err(err) => vec![err],
    }
}

/// The sample directories of one recorded cell (`<provider>/<family>/<mode>`), sorted.
pub(crate) fn cell_samples(cell: &str) -> Vec<PathBuf> {
    subdirs(
        &workspace_root()
            .join("tests/test_suite/fixtures/replay")
            .join(cell),
    )
    .unwrap_or_default()
}

/// Loads the sample at `dir` (a path from [`cell_samples`]) for a case to read or to pick.
pub(crate) fn load_sample(dir: &Path) -> Result<Sample, String> {
    Sample::load(dir).map_err(|err| format!("{}: {err}", dir.display()))
}

/// Runs the sample at `dir` through the gateway under `scenario`. The sample's own gateway
/// configuration (or the shared one) names the group and its deployments.
pub(crate) async fn replay_scenario(
    test: &str,
    dir: &Path,
    scenario: &Scenario,
) -> Result<Replayed, String> {
    let root = workspace_root().join("tests/test_suite/fixtures/replay");
    let shared = load_gateway(&root.join(GATEWAY_FILE))?;
    let relative = dir.strip_prefix(&root).map_err(|err| err.to_string())?;
    let parts: Vec<String> = relative
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    let [provider, family, mode, id] = parts.as_slice() else {
        return Err(format!("{} is not a sample directory", dir.display()));
    };
    let sample_dir = SampleDir {
        id: format!("{provider}/{family}/{mode}/{id}"),
        cell: format!("{provider}/{family}/{mode}"),
        family: client_family(provider, family, mode),
        path: dir.to_path_buf(),
    };
    let (sample, group, targets) = prepare(&root, shared.as_ref(), &sample_dir)?;
    let case = format!(
        "{}_{}",
        test.replace("::", "_"),
        sample_dir.id.replace('/', "_")
    );
    replay_through_gateway(
        &case,
        &sample,
        &sample_dir.family,
        &group,
        &targets,
        scenario,
    )
    .await
}

async fn run_over(root: &Path) -> Result<Vec<SampleResult>, String> {
    let shared = load_gateway(&root.join(GATEWAY_FILE))?;
    let mut results = Vec::new();
    for dir in enumerate(root).map_err(|err| err.to_string())? {
        let mismatches = replay_sample(root, shared.as_ref(), &dir).await;
        results.push(SampleResult {
            pass: mismatches.is_empty(),
            id: dir.id,
            cell: dir.cell,
            mismatches,
        });
    }
    Ok(results)
}

fn write_results(results: &[SampleResult]) -> std::io::Result<()> {
    let dir = workspace_root().join("dist/test_suite");
    std::fs::create_dir_all(&dir)?;
    std::fs::write(
        dir.join("replay_results.json"),
        serde_json::to_vec_pretty(results)?,
    )
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn every_sample_replays_against_its_expectation() {
    let root = workspace_root().join("tests/test_suite/fixtures/replay");
    let results = run_over(&root).await.unwrap();
    write_results(&results).unwrap();
    let failed: Vec<String> = results
        .iter()
        .filter(|result| !result.pass)
        .map(|result| format!("{}: {}", result.id, result.mismatches.join("; ")))
        .collect();
    assert!(failed.is_empty(), "failing samples: {failed:#?}");
}

#[test]
fn gateway_file_refuses_unknown_keys_and_any_credential_but_the_placeholder() {
    let ok = "[[group]]\nname = \"m\"\nprovider = \"ollama\"\n[[group.deployment]]\nlabel = \"d1\"\nmodel = \"llama3\"\n";
    let parsed = parse_gateway(ok).unwrap();
    assert_eq!(parsed.group[0].deployment[0].base_path, "");
    assert!(parse_gateway(&format!("{ok}surprise = 1\n")).is_err());
    assert!(parse_gateway("[[group]]\nname = \"m\"\nprovider = \"p\"\nflavor = 1\n").is_err());
    let with_key = |key: &str| format!("{ok}api_key = \"{key}\"\n");
    assert!(parse_gateway(&with_key(PLACEHOLDER)).is_ok());
    for real in ["sk-live-1234", "", "REPLAY-PLACEHOLDER"] {
        let err = parse_gateway(&with_key(real)).unwrap_err();
        assert!(err.contains("api_key must be"), "{err}");
        assert!(
            !err.contains(real) || real.is_empty(),
            "the value is not echoed"
        );
    }
    assert!(parse_gateway("[[group]]\nname = \"m\"\nprovider = \"p\"\ndeployment = []\n").is_err());
}

#[test]
fn a_sample_file_replaces_the_shared_group_of_the_same_name() {
    let shared = parse_gateway(
        "[[group]]\nname = \"m\"\nprovider = \"a\"\n[[group.deployment]]\nlabel = \"s\"\nmodel = \"x\"\n[[group]]\nname = \"n\"\nprovider = \"a\"\n[[group.deployment]]\nlabel = \"t\"\nmodel = \"y\"\n",
    )
    .unwrap();
    let own = parse_gateway(
        "[[group]]\nname = \"m\"\nprovider = \"b\"\n[[group.deployment]]\nlabel = \"o\"\nmodel = \"z\"\n",
    )
    .unwrap();
    assert_eq!(
        resolve_group(Some(&shared), Some(&own), "m")
            .unwrap()
            .provider,
        "b"
    );
    assert_eq!(
        resolve_group(Some(&shared), Some(&own), "n")
            .unwrap()
            .provider,
        "a"
    );
    assert_eq!(
        resolve_group(Some(&shared), None, "m").unwrap().provider,
        "a"
    );
    assert!(resolve_group(Some(&shared), Some(&own), "absent").is_err());
    assert!(resolve_group(None, None, "m").is_err());
}

#[test]
fn sse_bodies_become_events_with_deltas_indexes_and_the_done_sentinel() {
    let body = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"he\"}}]}\n\ndata: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"y\"}}]}\n\nevent: response.completed\ndata: {\"sequence_number\":3}\n\ndata: [DONE]\n\n";
    let events = sse_events(body);
    assert_eq!(events.len(), 4);
    assert_eq!(events[0].delta.as_deref(), Some("he"));
    assert_eq!(events[0].index, Some(0));
    assert_eq!(events[2].kind, "response.completed");
    assert_eq!(events[2].sequence_number, Some(3));
    assert_eq!(events[3].kind, "[DONE]");
}

#[tokio::test]
async fn a_sample_that_does_not_load_or_has_no_gateway_group_fails_by_name_and_batches_are_skipped()
{
    let root = litellm_test_suite::dist_dir("replay_all_layout")
        .unwrap()
        .join("replay");
    for sample in ["openai/chat/non_stream/s1", "openai/chat/stream/s2"] {
        let dir = root.join(sample);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("request.json"), "{}").unwrap();
    }
    std::fs::create_dir_all(root.join("openai/batches/b1")).unwrap();
    let results = run_over(&root).await.unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].id, "openai/chat/non_stream/s1");
    assert_eq!(results[0].cell, "openai/chat/non_stream");
    assert_eq!(results[1].cell, "openai/chat/stream");
    assert!(results.iter().all(|r| !r.pass));
    assert!(results[0].mismatches[0].starts_with("sample does not load"));
}

#[tokio::test]
async fn an_unreadable_shared_gateway_file_fails_the_whole_run_and_an_empty_root_is_empty() {
    let root = litellm_test_suite::dist_dir("replay_all_shared").unwrap();
    assert!(run_over(&root).await.unwrap().is_empty());
    assert!(run_over(&root.join("missing")).await.unwrap().is_empty());
    std::fs::write(root.join(GATEWAY_FILE), "[[group]]\nbogus = 1\n").unwrap();
    assert!(run_over(&root).await.is_err());
}

#[test]
fn a_group_names_its_fallback_groups_and_nothing_else() {
    let text = "[[group]]\nname = \"m\"\nprovider = \"a\"\n[group.fallbacks]\ngeneric = [\"n\"]\ncontext_window = [\"n\"]\n[[group.deployment]]\nlabel = \"d\"\nmodel = \"x\"\n[[group]]\nname = \"n\"\nprovider = \"a\"\n[[group.deployment]]\nlabel = \"e\"\nmodel = \"y\"\n";
    let parsed = parse_gateway(text).unwrap();
    assert_eq!(parsed.group[0].fallbacks.generic, ["n"]);
    assert_eq!(parsed.group[0].fallbacks.context_window, ["n"]);
    assert!(parsed.group[0].fallbacks.content_policy.is_empty());
    assert_eq!(parsed.group[1].fallbacks, FallbackConfig::default());
    let unknown = text.replace("generic = [\"n\"]", "generic = [\"n\"]\nsurprise = 1");
    assert!(parse_gateway(&unknown).is_err());
}

#[test]
fn generate_content_and_a2a_clients_take_the_model_from_the_recorded_request() {
    let request =
        serde_json::json!({"model": "planner", "contents": [{"parts": [{"text": "hi"}]}]});
    assert_eq!(
        client_family("bridges", "b8a", "non_stream"),
        "generate_content"
    );
    assert_eq!(
        client_family("bridges", "b8c", "stream"),
        "generate_content_stream"
    );
    assert_eq!(client_family("bridges", "b10b", "stream"), "a2a_stream");
    assert_eq!(client_family("bridges", "b10a", "non_stream"), "a2a");
    assert_eq!(client_family("openai", "chat", "stream"), "chat");
    assert_eq!(
        client_path("generate_content", &request).unwrap(),
        "/v1beta/models/planner:generateContent"
    );
    assert_eq!(
        client_path("generate_content_stream", &request).unwrap(),
        "/v1beta/models/planner:streamGenerateContent?alt=sse"
    );
    assert_eq!(client_path("a2a", &request).unwrap(), "/a2a/planner");
    assert!(client_path("generate_content", &serde_json::json!({})).is_none());
    let body: Value = serde_json::from_str(&client_body("generate_content", &request)).unwrap();
    assert!(body.get("model").is_none() && body.get("contents").is_some());
    let rpc: Value = serde_json::from_str(&client_body("a2a_stream", &request)).unwrap();
    assert_eq!(rpc["method"], "message/stream");
    assert_eq!(rpc["jsonrpc"], "2.0");
    assert!(rpc["params"].get("model").is_none());
    let rpc: Value = serde_json::from_str(&client_body("a2a", &request)).unwrap();
    assert_eq!(rpc["method"], "message/send");
}
