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
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_infra_postgres::ids::to_uuid;
use litellm_test_suite::replay::{
    Observed, ObservedAttempt, ObservedError, ObservedSettlement, ReplayUpstream, Sample,
    StreamEvent, compare,
};
use litellm_test_suite::tenant::{GroupPolicy, ModelFixture, TenantFixture};
use litellm_test_suite::workspace_root;
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use ulid::Ulid;
use url::Url;
use uuid::Uuid;

use crate::server::p3_wiring::{post_request, send, test_key};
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
                        family: name(&family),
                        path: sample,
                    });
                }
            }
        }
    }
    Ok(out)
}

// ---- the gateway replay ----

fn client_path(family: &str) -> Option<&'static str> {
    Some(match family {
        "chat" => "/v1/chat/completions",
        "msg" => "/v1/messages",
        "resp" => "/v1/responses",
        "tc" => "/v1/completions",
        "emb" => "/v1/embeddings",
        _ => return None,
    })
}

fn text(value: &str) -> toml::Value {
    toml::Value::String(value.to_owned())
}

/// Splits an SSE body into the events F9 compares.
fn sse_events(body: &str) -> Vec<StreamEvent> {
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

async fn replay_through_gateway(
    case: &str,
    sample: &Sample,
    family: &str,
    group: &GroupConfig,
) -> Result<Observed, String> {
    let path =
        client_path(family).ok_or_else(|| format!("family `{family}` has no client path"))?;
    let upstream = ReplayUpstream::start(sample)
        .await
        .map_err(|err| format!("replay upstream: {err}"))?;
    let outcome = run_gateway(case, sample, path, group, &upstream.base_url).await;
    match &outcome {
        Ok(_) => {
            if let Err(failure) = upstream.finish() {
                return Err(format!("F2: {failure}"));
            }
        }
        Err(_) => upstream.abandon(),
    }
    outcome
}

async fn run_gateway(
    case: &str,
    sample: &Sample,
    path: &str,
    group: &GroupConfig,
    upstream_url: &str,
) -> Result<Observed, String> {
    let fx = Fixture::new(case);
    let pool = fx.db.pool().await.map_err(|err| err.to_string())?;
    let key = test_key();
    let ids = TenantFixture::insert_org_team_key_with_secret(&pool, &key)
        .await
        .map_err(|err| err.to_string())?;
    let group_id = ModelFixture::group(
        &pool,
        None,
        &group.name,
        ModelGroupKind::Exact,
        &GroupPolicy::default(),
    )
    .await
    .map_err(|err| err.to_string())?;
    let mut labels: HashMap<Uuid, String> = HashMap::new();
    for deployment in &group.deployment {
        let base = Url::parse(&format!("{upstream_url}{}", deployment.base_path))
            .map_err(|err| err.to_string())?;
        let id = ModelFixture::deployment(
            &pool,
            group_id,
            &group.provider,
            &Endpoint::Url { base_url: base },
            &deployment.model,
            &DeploymentParams::default(),
        )
        .await
        .map_err(|err| err.to_string())?;
        labels.insert(to_uuid(id.ulid()), deployment.label.clone());
    }
    sqlx::query!(
        "INSERT INTO grants (id, model_group_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
        to_uuid(Ulid::new()),
        to_uuid(group_id.ulid()),
        to_uuid(ids.org),
        to_uuid(ids.user)
    )
    .execute(&pool)
    .await
    .map_err(|err| err.to_string())?;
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
    let body = sample.request.to_string();
    let reply = send(server.port(), &post_request(path, Some(&key), &[], &body)).await;
    let deadline = Instant::now() + SETTLE_WITHIN;
    while open_operations(&pool).await > 0 {
        if Instant::now() > deadline {
            return Err("an operation stayed open after the settle window".to_owned());
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    let rows = ledger(&pool).await;
    let streamed = sample.request.get("stream").and_then(Value::as_bool) == Some(true);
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
    observed.attempts = rows
        .iter()
        .filter_map(|row| {
            let index = u32::try_from(row.attempt_index).ok()?;
            let label = labels.get(&row.deployment?)?.clone();
            let status = sample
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
    Ok(observed)
}

async fn replay_sample(root: &Path, shared: Option<&GatewayFile>, dir: &SampleDir) -> Vec<String> {
    let sample = match Sample::load(&dir.path) {
        Ok(sample) => sample,
        Err(err) => return vec![format!("sample does not load: {err}")],
    };
    let own = match load_gateway(&dir.path.join(GATEWAY_FILE)) {
        Ok(own) => own,
        Err(err) => return vec![err],
    };
    let model = sample
        .request
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let group = match resolve_group(shared, own.as_ref(), model) {
        Ok(group) => group,
        Err(err) => return vec![err],
    };
    if group.deployment.iter().any(|d| d.api_key.is_some()) {
        return vec![format!(
            "not replayed: group `{}` declares a credential and the gateway cannot decrypt a placeholder credential (root {})",
            group.name,
            root.display()
        )];
    }
    let case = format!("replay_{}", dir.id.replace('/', "_"));
    match replay_through_gateway(&case, &sample, &dir.family, &group).await {
        Ok(observed) => compare(&sample.expect, &observed)
            .into_iter()
            .map(|m| format!("{}: {}", m.field, m.detail))
            .collect(),
        Err(err) => vec![err],
    }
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
