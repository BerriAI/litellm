//! P3 server wiring (plan Task 26): the `[ratelimit]`, `[inference]` and `[cache]` sections and
//! their checks, the `lease_ttl` bound, the pipeline services built by startup, the live
//! instance count, the edge protections of the inference routes and SIGTERM draining.
//!
//! Calls go to a local endpoint (`Upstream`) that exists only for timing and for recording what
//! reached it: the D2 exception of plan E-T21-1 (its usage numbers drive this repository's
//! settlement arithmetic and imitate no provider's bytes). The ledger is read back from the
//! database the server wrote.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, header};
use axum::routing::post;
use litellm_domain::ids::{DeploymentId, OrgId};
use litellm_domain::limits::{LimitPolicy, RateLimits};
use litellm_infra_http::record::{ExchangeRecord, REDACTED, decode_frames};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::revision::bump;
use litellm_ports::config::ConfigScope;
use litellm_test_suite::dist_dir;
use litellm_test_suite::server::{ServerProcess, free_port};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use rand::Rng;
use rand::distributions::Alphanumeric;
use serial_test::serial;
use sqlx::PgPool;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;
use ulid::Ulid;

mod cloud_credentials;

use super::config::check_config;
use super::{Fixture, STARTUP, is_step, set, str_field};

const CHAT: &str = "/v1/chat/completions";
const GROUP: &str = "chat-main";
pub(crate) const DEFAULT_UPSTREAM_MODEL: &str = "mistral-small-latest";
pub(crate) const UPSTREAM_KEY: &str = "sk-upstream-test-credential";
const NATIVE_PROVIDERS: [&str; 43] = [
    "a2a",
    "langgraph",
    "langflow",
    "databricks_agent",
    "microsoft_365_copilot",
    "ollama",
    "manus",
    "anthropic",
    "openai",
    "azure",
    "gemini",
    "vertex_ai",
    "vertex_ai_agent_engine",
    "bedrock",
    "aws_polly",
    "aws_textract",
    "strands_decider",
    "agentcore",
    "azure_ai",
    "azure_ai_agents",
    "cohere",
    "petals",
    "replicate",
    "triton",
    "nlp_cloud",
    "predibase",
    "oci",
    "sagemaker",
    "sap",
    "watsonx",
    "watsonx_text",
    "gigachat",
    "reducto",
    "scaledown",
    "sagemaker_chat",
    "sagemaker_nova",
    "pg_vector",
    "nvidia_riva",
    "s3_vectors",
    "milvus",
    "mongodb",
    "opensearch",
    "valkey",
];
const COMPLETION: &str = r#"{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"mistral-small-latest","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}"#;
const REQUEST_BODY: &str =
    r#"{"model":"chat-main","messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#;

fn text(value: &str) -> toml::Value {
    toml::Value::String(value.to_owned())
}

fn random_alnum(len: usize) -> String {
    rand::thread_rng()
        .sample_iter(&Alphanumeric)
        .take(len)
        .map(char::from)
        .collect()
}

/// A well-formed key string (`sk-<prefix8>-<secret32>`).
pub(crate) fn test_key() -> String {
    format!("sk-{}-{}", random_alnum(8), random_alnum(32))
}

struct Answering {
    seen: Mutex<Vec<HeaderMap>>,
    pub(crate) delay: Duration,
    completion: &'static str,
}

/// A local OpenAI-compatible endpoint: it records the headers of every call, then answers after
/// `delay`: a chat completion at `/v1/chat/completions`, and at `/v1/embeddings` one one-float
/// vector and one token for each input of the call (the cases that use it count inputs and parts,
/// not vector values).
pub(crate) struct Upstream {
    pub(crate) base: String,
    answering: Arc<Answering>,
    task: JoinHandle<()>,
}

async fn answer(State(state): State<Arc<Answering>>, headers: HeaderMap, _body: Bytes) -> String {
    state
        .seen
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(headers);
    tokio::time::sleep(state.delay).await;
    state.completion.to_owned()
}

async fn embed(State(state): State<Arc<Answering>>, headers: HeaderMap, body: Bytes) -> String {
    state
        .seen
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(headers);
    tokio::time::sleep(state.delay).await;
    let inputs = match serde_json::from_slice::<serde_json::Value>(&body) {
        Ok(serde_json::Value::Object(request)) => match request.get("input") {
            Some(serde_json::Value::Array(items)) => items.len(),
            Some(serde_json::Value::String(_)) => 1,
            _ => 0,
        },
        _ => 0,
    };
    let data: Vec<serde_json::Value> = (0..inputs)
        .map(|index| serde_json::json!({"object": "embedding", "index": index, "embedding": [0.5]}))
        .collect();
    serde_json::json!({
        "object": "list",
        "data": data,
        "model": "mistral-embed",
        "usage": {"prompt_tokens": inputs, "total_tokens": inputs},
    })
    .to_string()
}

impl Upstream {
    pub(crate) async fn start(delay: Duration) -> Upstream {
        Upstream::start_answering(delay, COMPLETION).await
    }

    /// As [`Upstream::start`], answering chat calls with `completion`.
    pub(crate) async fn start_answering(delay: Duration, completion: &'static str) -> Upstream {
        let answering = Arc::new(Answering {
            seen: Mutex::new(Vec::new()),
            delay,
            completion,
        });
        let app = Router::new()
            .route("/v1/chat/completions", post(answer))
            .route("/v1/embeddings", post(embed))
            .with_state(Arc::clone(&answering));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Upstream {
            base: format!("http://{addr}/v1"),
            answering,
            task,
        }
    }

    fn headers(&self) -> Vec<HeaderMap> {
        self.answering
            .seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// How many calls reached the endpoint so far.
    pub(crate) fn calls(&self) -> usize {
        self.headers().len()
    }

    pub(crate) async fn wait_for_calls(&self, calls: usize) {
        let deadline = Instant::now() + Duration::from_secs(15);
        while self.headers().len() < calls {
            assert!(
                Instant::now() < deadline,
                "the upstream saw {} calls, expected {calls}",
                self.headers().len()
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}

impl Drop for Upstream {
    fn drop(&mut self) {
        self.task.abort();
    }
}

pub(crate) struct Reply {
    pub(crate) status: u16,
    pub(crate) headers: Vec<(String, String)>,
    pub(crate) body: String,
}

impl Reply {
    pub(crate) fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(candidate, _)| candidate.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }

    pub(crate) fn json(&self) -> serde_json::Value {
        serde_json::from_str(&self.body).unwrap_or_else(|_| panic!("not JSON: {}", self.body))
    }

    fn code(&self) -> Option<String> {
        self.json()["error"]["code"].as_str().map(str::to_owned)
    }
}

fn parse_reply(raw: &[u8]) -> Reply {
    let text = String::from_utf8_lossy(raw).into_owned();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let mut lines = head.lines();
    let status = lines
        .next()
        .and_then(|line| line.split(' ').nth(1))
        .and_then(|code| code.parse().ok())
        .unwrap_or_else(|| panic!("malformed response: {head}"));
    let headers = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(name, value)| (name.trim().to_owned(), value.trim().to_owned()))
        .collect();
    Reply {
        status,
        headers,
        body: body.to_owned(),
    }
}

/// One request over its own connection; the server closes it after the answer.
pub(crate) async fn send(port: u16, raw: &str) -> Reply {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    stream.write_all(raw.as_bytes()).await.unwrap();
    read_reply(&mut stream, Duration::from_secs(30)).await
}

async fn read_reply(stream: &mut TcpStream, within: Duration) -> Reply {
    let mut raw = Vec::new();
    tokio::time::timeout(within, stream.read_to_end(&mut raw))
        .await
        .unwrap_or_else(|_| panic!("no complete answer within {within:?}"))
        .unwrap();
    parse_reply(&raw)
}

pub(crate) fn post_request(
    path: &str,
    key: Option<&str>,
    extra: &[(&str, &str)],
    body: &str,
) -> String {
    let mut head = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
        body.len()
    );
    if let Some(key) = key {
        head.push_str(&format!("Authorization: Bearer {key}\r\n"));
    }
    for (name, value) in extra {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    format!("{head}\r\n{body}")
}

fn get_request(path: &str, extra: &[(&str, &str)]) -> String {
    let mut head = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n");
    for (name, value) in extra {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    format!("{head}\r\n")
}

fn seed_text(upstream: &str, upstream_model: &str) -> String {
    format!(
        r#"
[[credentials]]
name = "mistral-main"
kind = "api_key"
payload = {{ api_key = "{UPSTREAM_KEY}" }}

[[model_groups]]
name = "{GROUP}"

[[deployments]]
model_group = "{GROUP}"
provider = "mistral"
endpoint = {{ kind = "url", base_url = "{upstream}" }}
upstream_model = "{upstream_model}"
credential = "mistral-main"
"#
    )
}

/// A server over a database that holds an organization, a team and a key of the test, with the
/// gateway-wide group `chat-main` granted to the organization and served by the OpenAI-compatible
/// endpoint at `upstream_base`.
pub(crate) struct Gateway {
    fx: Fixture,
    pub(crate) ids: FixtureIds,
    key: String,
    pub(crate) server: ServerProcess,
    pub(crate) pool: PgPool,
}

/// A [`Gateway`] in front of a local [`Upstream`].
pub(crate) struct Live {
    pub(crate) gateway: Gateway,
    pub(crate) upstream: Upstream,
}

impl std::ops::Deref for Live {
    type Target = Gateway;

    fn deref(&self) -> &Gateway {
        &self.gateway
    }
}

impl std::ops::DerefMut for Live {
    fn deref_mut(&mut self) -> &mut Gateway {
        &mut self.gateway
    }
}

/// What differs between the tests of a [`Live`] server.
pub(crate) struct Setup {
    pub(crate) delay: Duration,
    pub(crate) rpm: Option<u64>,
    pub(crate) tune: fn(&mut toml::Table),
}

impl Default for Setup {
    fn default() -> Setup {
        Setup {
            delay: Duration::ZERO,
            rpm: None,
            tune: |_| {},
        }
    }
}

impl Live {
    pub(crate) async fn open(case: &str, setup: Setup) -> Live {
        let upstream = Upstream::start(setup.delay).await;
        let gateway = Gateway::open(case, &upstream.base, setup.rpm, setup.tune).await;
        Live { gateway, upstream }
    }
}

impl Gateway {
    /// Starts a server over a fresh database. `rpm` limits the key; `tune` edits the
    /// configuration before the server starts.
    pub(crate) async fn open(
        case: &str,
        upstream_base: &str,
        rpm: Option<u64>,
        tune: fn(&mut toml::Table),
    ) -> Gateway {
        let policy = rpm.map(|rpm| LimitPolicy {
            rate: Some(RateLimits {
                rpm: Some(rpm),
                ..RateLimits::default()
            }),
            ..LimitPolicy::default()
        });
        Gateway::open_with_policy(case, upstream_base, DEFAULT_UPSTREAM_MODEL, policy, tune).await
    }

    /// Starts a server over a fresh database. `policy` is the limit policy of the key and
    /// `upstream_model` the model the group `chat-main` serves.
    pub(crate) async fn open_with_policy(
        case: &str,
        upstream_base: &str,
        upstream_model: &str,
        policy: Option<LimitPolicy>,
        tune: fn(&mut toml::Table),
    ) -> Gateway {
        let seed = seed_text(upstream_base, upstream_model);
        Gateway::open_seeded(case, &seed, policy, tune).await
    }

    /// Starts a server over a fresh database seeded with `seed`, which must define the group
    /// `chat-main`.
    pub(crate) async fn open_seeded(
        case: &str,
        seed_text: &str,
        policy: Option<LimitPolicy>,
        tune: fn(&mut toml::Table),
    ) -> Gateway {
        Gateway::open_seeded_configured(case, seed_text, policy, |_, config| tune(config)).await
    }

    /// [`Gateway::open_seeded`] where `configure` also sees the ids of the organization, team,
    /// user and key, which exist before the server starts.
    pub(crate) async fn open_configured(
        case: &str,
        upstream_base: &str,
        upstream_model: &str,
        policy: Option<LimitPolicy>,
        configure: impl FnOnce(&FixtureIds, &mut toml::Table),
    ) -> Gateway {
        let seed = seed_text(upstream_base, upstream_model);
        Gateway::open_seeded_configured(case, &seed, policy, configure).await
    }

    pub(crate) async fn open_seeded_configured(
        case: &str,
        seed_text: &str,
        policy: Option<LimitPolicy>,
        configure: impl FnOnce(&FixtureIds, &mut toml::Table),
    ) -> Gateway {
        Gateway::start(case, seed_text, policy, None, configure).await
    }

    /// [`Gateway::open_seeded`] with the price override version `prices` written before the
    /// server starts, so the first snapshot already prices what it names.
    pub(crate) async fn open_seeded_priced(
        case: &str,
        seed_text: &str,
        prices: serde_json::Value,
    ) -> Gateway {
        Gateway::start(case, seed_text, None, Some(prices), |_, _| {}).await
    }

    async fn start(
        case: &str,
        seed_text: &str,
        policy: Option<LimitPolicy>,
        prices: Option<serde_json::Value>,
        configure: impl FnOnce(&FixtureIds, &mut toml::Table),
    ) -> Gateway {
        let fx = Fixture::new(case);
        let pool = fx.db.pool().await.unwrap();
        let key = test_key();
        let ids = TenantFixture::insert_org_team_key_with_secret(&pool, &key)
            .await
            .unwrap();
        if let Some(policy) = policy {
            sqlx::query!(
                "UPDATE api_keys SET limit_policy = $2 WHERE id = $1",
                to_uuid(ids.key),
                serde_json::to_value(&policy).unwrap()
            )
            .execute(&pool)
            .await
            .unwrap();
        }
        if let Some(prices) = prices {
            let mut tx = pool.begin().await.unwrap();
            sqlx::query_scalar!(
                r#"INSERT INTO price_override_versions (revision, content)
               SELECT COALESCE(max(revision), 0) + 1, $1 FROM price_override_versions
               RETURNING revision AS "revision!""#,
                prices
            )
            .fetch_one(&mut *tx)
            .await
            .unwrap();
            bump(&mut tx, &ConfigScope::Global).await.unwrap();
            tx.commit().await.unwrap();
        }
        let seed = dist_dir(&format!("{case}_seed")).unwrap().join("seed.toml");
        std::fs::write(&seed, seed_text).unwrap();
        let mut config = fx.config();
        set(&mut config, "seed.path", text(seed.to_str().unwrap()));
        set(
            &mut config,
            "http.egress.allow_private_cidrs",
            toml::Value::Array(vec![text("127.0.0.0/8")]),
        );
        configure(&ids, &mut config);
        let server = fx.spawn(case, &config, &[]);
        server
            .wait_for_log(|line| is_step(line, "ready"), STARTUP)
            .await
            .unwrap();
        let gateway = Gateway {
            fx,
            ids,
            key,
            server,
            pool,
        };
        gateway.grant().await;
        gateway
    }

    pub(crate) fn port(&self) -> u16 {
        self.server.port()
    }

    /// Starts another server over the same database and Redis namespace (a second instance of the
    /// deployment) with `configure` applied to the configuration. The grant is in the database, so
    /// it serves the same group once `wait_for_group` sees it.
    pub(crate) fn spawn_peer(
        &self,
        case: &str,
        configure: impl FnOnce(&mut toml::Table),
    ) -> ServerProcess {
        self.fx.spawn(case, &self.peer_config(configure), &[])
    }

    fn peer_config(&self, configure: impl FnOnce(&mut toml::Table)) -> toml::Table {
        let mut config = self.fx.config();
        set(
            &mut config,
            "http.egress.allow_private_cidrs",
            toml::Value::Array(vec![text("127.0.0.0/8")]),
        );
        configure(&mut config);
        config
    }

    /// As [`Gateway::spawn_peer`], with the given server binary (a previous release).
    pub(crate) fn spawn_peer_binary(
        &self,
        binary: &std::path::Path,
        case: &str,
        configure: impl FnOnce(&mut toml::Table),
    ) -> ServerProcess {
        self.fx
            .spawn_binary(binary, case, &self.peer_config(configure), &[])
    }

    pub(crate) fn key(&self) -> &str {
        &self.key
    }

    pub(crate) fn ids(&self) -> &FixtureIds {
        &self.ids
    }

    pub(crate) fn pool(&self) -> &PgPool {
        &self.pool
    }

    /// The configuration the gateway's servers start with, edited by `configure`: what a command
    /// line run against the same database needs (its secrets are the fixture's files).
    pub(crate) fn config_with(&self, configure: impl FnOnce(&mut toml::Table)) -> toml::Table {
        self.peer_config(configure)
    }

    /// The base64 key material of the KEK `k1` of this gateway (test only).
    pub(crate) fn kek_material(&self) -> &str {
        self.fx.kek_material()
    }

    /// The per-case database the server runs on.
    pub(crate) fn db(&self) -> &litellm_test_suite::pg::TestDb {
        &self.fx.db
    }

    pub(crate) fn server(&self) -> &ServerProcess {
        &self.server
    }

    /// Stops the server and starts another over the same database with `tune` applied to the
    /// configuration; the seed is not read again.
    pub(crate) async fn restart(&mut self, case: &str, tune: fn(&mut toml::Table)) {
        self.server.sigterm().unwrap();
        let status = self.server.wait_exit(STARTUP).await.unwrap();
        assert_eq!(status.code(), Some(0), "{}", self.server.output_text());
        let mut config = self.fx.config();
        set(
            &mut config,
            "http.egress.allow_private_cidrs",
            toml::Value::Array(vec![text("127.0.0.0/8")]),
        );
        tune(&mut config);
        self.server = self.fx.spawn(case, &config, &[]);
        self.server
            .wait_for_log(|line| is_step(line, "ready"), STARTUP)
            .await
            .unwrap();
    }

    /// Publishes the organization-scope configuration change just written to the database and
    /// waits until the server lists `group` for the key.
    pub(crate) async fn publish_org_config(&self, group: &str) {
        let mut tx = self.pool.begin().await.unwrap();
        bump(&mut tx, &ConfigScope::Org(OrgId::new(self.ids.org)))
            .await
            .unwrap();
        tx.commit().await.unwrap();
        self.wait_for_model(group).await;
    }

    /// Publishes the global-scope configuration change just written to the database; the servers
    /// reload on the notification.
    pub(crate) async fn publish_global_config(&self) {
        let mut tx = self.pool.begin().await.unwrap();
        bump(&mut tx, &ConfigScope::Global).await.unwrap();
        tx.commit().await.unwrap();
    }

    /// A chat call to `model`.
    pub(crate) async fn chat_model(&self, model: &str) -> Reply {
        let body = format!(
            r#"{{"model":"{model}","messages":[{{"role":"user","content":"hi"}}],"max_tokens":16}}"#
        );
        send(
            self.server.port(),
            &post_request(CHAT, Some(&self.key), &[], &body),
        )
        .await
    }

    /// Grants the group to the organization and waits until the server serves it.
    async fn grant(&self) {
        let group = sqlx::query_scalar!(
            "SELECT id FROM model_groups WHERE name = $1 AND owner_org IS NULL",
            GROUP
        )
        .fetch_one(&self.pool)
        .await
        .unwrap();
        let mut tx = self.pool.begin().await.unwrap();
        sqlx::query!(
            "INSERT INTO grants (id, model_group_id, org_id, created_by_user_id) \
             VALUES ($1, $2, $3, $4)",
            to_uuid(Ulid::new()),
            group,
            to_uuid(self.ids.org),
            to_uuid(self.ids.user)
        )
        .execute(&mut *tx)
        .await
        .unwrap();
        bump(&mut tx, &ConfigScope::Global).await.unwrap();
        tx.commit().await.unwrap();
        self.wait_for_group(&self.server).await;
    }

    async fn wait_for_model(&self, model: &str) {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let reply = send(
                self.server.port(),
                &get_request("/v1/models", &[("Authorization", &self.bearer())]),
            )
            .await;
            if reply.status == 200 && reply.body.contains(model) {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "{model} is not served: {} {}",
                reply.status,
                reply.body
            );
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }

    pub(crate) async fn wait_for_group(&self, server: &ServerProcess) {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let reply = send(
                server.port(),
                &get_request("/v1/models", &[("Authorization", &self.bearer())]),
            )
            .await;
            if reply.status == 200 && reply.body.contains(GROUP) {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "the group is not served: {} {}\n{}",
                reply.status,
                reply.body,
                server
                    .output_text()
                    .lines()
                    .filter(|line| line.contains("auth_")
                        || line.contains("ERROR")
                        || line.contains("WARN"))
                    .take(8)
                    .collect::<Vec<_>>()
                    .join("\n")
            );
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }

    fn bearer(&self) -> String {
        format!("Bearer {}", self.key)
    }

    pub(crate) async fn chat(&self) -> Reply {
        send(
            self.server.port(),
            &post_request(CHAT, Some(&self.key), &[], REQUEST_BODY),
        )
        .await
    }

    /// Operations of the ledger by state.
    pub(crate) async fn operations(&self, states: &[&str]) -> i64 {
        let states: Vec<String> = states.iter().map(|state| (*state).to_owned()).collect();
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM billing_operations WHERE state = ANY($1)"#,
            &states
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    async fn held_reservations(&self) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM budget_reservations WHERE state = 'held'"#
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    /// Waits until the ledger has an operation and none of them is open: nothing waits for lease
    /// recovery (`lease_ttl` is ten minutes).
    pub(crate) async fn wait_until_settled(&self, within: Duration) {
        let deadline = Instant::now() + within;
        loop {
            let total = self
                .operations(&[
                    "reserved",
                    "dispatched",
                    "async_pending",
                    "uncertain",
                    "settled",
                    "cancelled",
                ])
                .await;
            let open = self
                .operations(&["reserved", "dispatched", "async_pending"])
                .await;
            let held = self.held_reservations().await;
            if total > 0 && open == 0 && held == 0 {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "{open} of {total} operations open, {held} reservations held after {within:?}: {}",
                self.server.output_text()
            );
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn inference_request_is_served_through_the_real_serve_path() {
    let live = Live::open("server_p3_serve", Setup::default()).await;
    let reply = live.chat().await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert_eq!(
        reply.json()["choices"][0]["message"]["content"],
        "ok",
        "{}",
        reply.body
    );
    assert_eq!(reply.header("x-litellm-model-group"), Some(GROUP));
    assert!(reply.header("x-request-id").is_some());
    let ready = live
        .server
        .log_lines()
        .into_iter()
        .find(|line| line["message"] == "pipeline_services_ready")
        .expect("pipeline_services_ready");
    let config_only = litellm_infra_providers_compat::BUILTIN_SPECS
        .iter()
        .filter(|(_, text)| {
            litellm_infra_providers_compat::spec::ProviderSpec::from_toml(text)
                .unwrap()
                .family
                == litellm_infra_providers_compat::spec::Family::CompatConfig
        })
        .count();
    assert_eq!(ready["fields"]["call_resolver"], true);
    assert_eq!(ready["fields"]["capability_source"], true);
    assert_eq!(
        ready["fields"]["providers"],
        litellm_infra_providers_compat::quirks::builtin_registry().len()
            + config_only
            + NATIVE_PROVIDERS.len(),
        "the compat specs and the native adapters"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn pipeline_services_have_production_resolver_and_capability_source() {
    let live = Live::open("server_p3_services", Setup::default()).await;
    let ready = live
        .server
        .wait_for_log(|line| line["message"] == "pipeline_services_ready", STARTUP)
        .await
        .unwrap();
    assert_eq!(ready["fields"]["call_resolver"], true, "{ready}");
    assert_eq!(ready["fields"]["capability_source"], true, "{ready}");
    // The resolver opened the stored credential: the upstream saw it, not the caller's key.
    assert_eq!(live.chat().await.status, 200);
    let seen = live.upstream.headers();
    let authorization = seen[0].get(header::AUTHORIZATION).unwrap();
    assert_eq!(
        authorization.to_str().unwrap(),
        format!("Bearer {UPSTREAM_KEY}")
    );
    // No capability is granted by default: a `mock` control is refused (fail closed).
    let mock = send(
        live.server.port(),
        &post_request(
            CHAT,
            Some(&live.key),
            &[],
            r#"{"model":"chat-main","messages":[{"role":"user","content":"hi"}],"litellm":{"mock":{"response":"x"}}}"#,
        ),
    )
    .await;
    assert_eq!(mock.status, 400, "{}", mock.body);
    assert_eq!(live.upstream.headers().len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_capability_in_the_platform_table_allows_its_control() {
    let live = Live::open(
        "server_p3_capability",
        Setup {
            tune: |config| {
                set(
                    config,
                    "inference.capabilities",
                    toml::Value::Array(vec![text("mock")]),
                );
            },
            ..Setup::default()
        },
    )
    .await;
    let mock = send(
        live.server.port(),
        &post_request(
            CHAT,
            Some(&live.key),
            &[],
            r#"{"model":"chat-main","messages":[{"role":"user","content":"hi"}],"litellm":{"mock":{"response":"canned"}}}"#,
        ),
    )
    .await;
    assert_eq!(mock.status, 200, "{}", mock.body);
    assert_eq!(mock.json()["choices"][0]["message"]["content"], "canned");
    assert!(
        live.upstream.headers().is_empty(),
        "a mock reaches no upstream"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn the_upstream_receives_only_headers_the_adapter_sets() {
    let live = Live::open("server_p3_headers", Setup::default()).await;
    let reply = send(
        live.server.port(),
        &post_request(
            CHAT,
            Some(&live.key),
            &[
                ("X-Custom-Secret", "leak"),
                ("Cookie", "session=1"),
                ("Proxy-Authorization", "Basic abc"),
                ("X-Forwarded-For", "203.0.113.9"),
                ("Forwarded", "for=203.0.113.9"),
                ("Te", "trailers"),
                ("Upgrade", "websocket"),
            ],
            REQUEST_BODY,
        ),
    )
    .await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    let seen = live.upstream.headers();
    let upstream = &seen[0];
    for name in [
        "x-custom-secret",
        "cookie",
        "proxy-authorization",
        "x-forwarded-for",
        "forwarded",
        "te",
        "upgrade",
    ] {
        assert!(
            upstream.get(name).is_none(),
            "{name} reached the upstream: {upstream:?}"
        );
    }
    let host = upstream.get(header::HOST).unwrap().to_str().unwrap();
    assert_eq!(
        format!("http://{host}/v1"),
        live.upstream.base,
        "the Host header is the upstream's own"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_configured_record_dir_receives_the_tagged_exchange_without_credentials() {
    let dir = dist_dir("server_p3_record").unwrap();
    let upstream = Upstream::start(Duration::ZERO).await;
    let gateway = Gateway::open_configured(
        "server_p3_record_gateway",
        &upstream.base,
        DEFAULT_UPSTREAM_MODEL,
        None,
        |_, config| set(config, "http.record.dir", text(dir.to_str().unwrap())),
    )
    .await;
    let notice = gateway
        .server
        .wait_for_log(
            |line| str_field(line, "event") == Some("exchange_recording_on"),
            STARTUP,
        )
        .await
        .unwrap();
    assert_eq!(notice["level"], "WARN", "{notice}");

    let reply = gateway.chat().await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    let request_id = reply.header("x-request-id").unwrap();

    let record: ExchangeRecord = serde_json::from_str(
        &std::fs::read_to_string(dir.join(format!("exchange-{request_id}-0-000000.json"))).unwrap(),
    )
    .unwrap();
    assert_eq!(record.request_id, request_id);
    assert_eq!(record.attempt_index, 0);
    assert!(record.deployment.parse::<DeploymentId>().is_ok());
    assert_eq!(record.response.map(|response| response.status), Some(200));
    let authorization = record
        .request
        .headers
        .iter()
        .find(|(name, _)| name == "authorization")
        .map(|(_, value)| value.as_str());
    assert_eq!(authorization, Some(REDACTED));

    let frames = decode_frames(
        &std::fs::read(dir.join(format!("exchange-{request_id}-0-000000.frames"))).unwrap(),
    )
    .unwrap();
    let body: Vec<u8> = frames
        .iter()
        .flat_map(|frame| frame.bytes.to_vec())
        .collect();
    assert!(String::from_utf8_lossy(&body).contains("\"content\":\"ok\""));

    for entry in std::fs::read_dir(&dir).unwrap() {
        let bytes = std::fs::read(entry.unwrap().path()).unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert!(
            !text.contains(UPSTREAM_KEY),
            "the upstream credential was recorded"
        );
        assert!(!text.contains(gateway.key()), "the client key was recorded");
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn recording_is_off_by_default_and_the_server_says_nothing_about_it() {
    let live = Live::open("server_p3_record_off", Setup::default()).await;
    let reply = live.chat().await;
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert!(
        live.server
            .log_lines()
            .iter()
            .all(|line| str_field(line, "event") != Some("exchange_recording_on")),
        "{}",
        live.server.output_text()
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_client_that_disconnects_leaves_no_open_reservation() {
    let live = Live::open(
        "server_p3_disconnect",
        Setup {
            delay: Duration::from_secs(4),
            ..Setup::default()
        },
    )
    .await;
    let mut stream = TcpStream::connect(("127.0.0.1", live.server.port()))
        .await
        .unwrap();
    stream
        .write_all(post_request(CHAT, Some(&live.key), &[], REQUEST_BODY).as_bytes())
        .await
        .unwrap();
    live.upstream.wait_for_calls(1).await;
    drop(stream);
    live.wait_until_settled(Duration::from_secs(20)).await;
    assert_eq!(live.operations(&["reserved", "dispatched"]).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn an_unauthenticated_body_is_never_read() {
    let live = Live::open("server_p3_unauth_body", Setup::default()).await;
    let mut stream = TcpStream::connect(("127.0.0.1", live.server.port()))
        .await
        .unwrap();
    let wrong = test_key();
    let head = format!(
        "POST {CHAT} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nAuthorization: Bearer {wrong}\r\nContent-Length: 30000000\r\n\r\n{{\"model\":"
    );
    stream.write_all(head.as_bytes()).await.unwrap();
    // The answer comes while the body is still missing 30 MB.
    let mut raw = vec![0u8; 4096];
    let read = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut raw))
        .await
        .expect("no answer while the body is outstanding")
        .unwrap();
    let reply = parse_reply(&raw[..read]);
    assert_eq!(reply.status, 401, "{}", reply.body);
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_body_that_goes_silent_times_out() {
    let live = Live::open(
        "server_p3_silent_body",
        Setup {
            tune: |config| {
                set(config, "server.inbound.body_idle_timeout", text("1s"));
            },
            ..Setup::default()
        },
    )
    .await;
    let mut stream = TcpStream::connect(("127.0.0.1", live.server.port()))
        .await
        .unwrap();
    let head = format!(
        "POST {CHAT} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nAuthorization: {}\r\nContent-Length: 1000\r\n\r\n{{\"model\":",
        live.bearer()
    );
    stream.write_all(head.as_bytes()).await.unwrap();
    let started = Instant::now();
    let mut raw = vec![0u8; 4096];
    let read = tokio::time::timeout(Duration::from_secs(10), stream.read(&mut raw))
        .await
        .expect("no answer to a body that went silent")
        .unwrap();
    let reply = parse_reply(&raw[..read]);
    assert_eq!(reply.status, 408, "{}", reply.body);
    assert_eq!(reply.code().as_deref(), Some("request_timeout"));
    assert!(started.elapsed() < Duration::from_secs(5));
    assert!(live.upstream.headers().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn event_logging_limit_comes_from_the_configuration() {
    let live = Live::open(
        "server_p3_event_logging",
        Setup {
            tune: |config| {
                set(
                    config,
                    "server.event_logging_per_minute",
                    toml::Value::Integer(3),
                );
            },
            ..Setup::default()
        },
    )
    .await;
    let path = "/api/event_logging/batch";
    for _ in 0..3 {
        let reply = send(live.server.port(), &post_request(path, None, &[], "{}")).await;
        assert_eq!(reply.status, 200, "{}", reply.body);
    }
    let limited = send(live.server.port(), &post_request(path, None, &[], "{}")).await;
    assert_eq!(limited.status, 429, "{}", limited.body);
    assert!(limited.header("retry-after").is_some());
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn sigterm_drains_a_call_in_flight_and_settles_it() {
    let mut live = Live::open(
        "server_p3_sigterm_drain",
        Setup {
            delay: Duration::from_secs(2),
            tune: |config| {
                set(config, "server.shutdown_grace", text("15s"));
            },
            ..Setup::default()
        },
    )
    .await;
    let port = live.server.port();
    let request = post_request(CHAT, Some(&live.key), &[], REQUEST_BODY);
    let in_flight = tokio::spawn(async move { send(port, &request).await });
    live.upstream.wait_for_calls(1).await;
    live.server.sigterm().unwrap();
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        match live.server.get("/health/ready").await {
            Ok((503, _)) | Err(_) => break,
            Ok((200, _)) => assert!(Instant::now() < deadline, "still ready after SIGTERM"),
            Ok((status, body)) => panic!("unexpected /health/ready {status}: {body}"),
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let late = TcpStream::connect(("127.0.0.1", port)).await;
    if let Ok(mut stream) = late {
        drop(
            stream
                .write_all(post_request(CHAT, Some(&live.key), &[], REQUEST_BODY).as_bytes())
                .await,
        );
        let mut raw = Vec::new();
        drop(tokio::time::timeout(Duration::from_secs(3), stream.read_to_end(&mut raw)).await);
        assert!(
            raw.is_empty() || parse_reply(&raw).status == 503,
            "a new call was accepted while draining"
        );
    }
    let reply = in_flight.await.unwrap();
    assert_eq!(reply.status, 200, "{}", reply.body);
    let status = live
        .server
        .wait_exit(Duration::from_secs(20))
        .await
        .unwrap();
    assert_eq!(status.code(), Some(0), "{}", live.server.output_text());
    live.wait_until_settled(Duration::from_secs(5)).await;
    assert_eq!(live.operations(&["settled"]).await, 1);
    assert!(
        live.server.log_lines().iter().any(|line| line["message"]
            .as_str()
            .is_some_and(|m| m.starts_with("calls_drained"))),
        "{}",
        live.server.output_text()
    );
}

/// A non-streaming call is not cancelled when its client leaves, so one that is still waiting for
/// the upstream when the grace period ends cannot be settled by this instance: it is reported and
/// left to the lease recovery of the ledger, and shutdown still completes.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn sigterm_past_the_grace_period_leaves_unfinished_calls_to_recovery() {
    let mut live = Live::open(
        "server_p3_sigterm_cancel",
        Setup {
            delay: Duration::from_secs(60),
            tune: |config| {
                set(config, "server.shutdown_grace", text("2s"));
            },
            ..Setup::default()
        },
    )
    .await;
    let port = live.server.port();
    let request = post_request(CHAT, Some(&live.key), &[], REQUEST_BODY);
    let in_flight = tokio::spawn(async move {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut raw = Vec::new();
        drop(stream.read_to_end(&mut raw).await);
    });
    live.upstream.wait_for_calls(1).await;
    let signalled = Instant::now();
    live.server.sigterm().unwrap();
    let status = live
        .server
        .wait_exit(Duration::from_secs(30))
        .await
        .unwrap();
    assert_eq!(status.code(), Some(0), "{}", live.server.output_text());
    assert!(
        signalled.elapsed() < Duration::from_secs(20),
        "shutdown took {:?}",
        signalled.elapsed()
    );
    let logged = |prefix: &str| {
        live.server.log_lines().iter().any(|line| {
            line["message"]
                .as_str()
                .is_some_and(|message| message.starts_with(prefix))
        })
    };
    assert!(
        logged("call_drain_timeout"),
        "{}",
        live.server.output_text()
    );
    assert!(
        logged("calls_left_to_recovery"),
        "{}",
        live.server.output_text()
    );
    in_flight.abort();
    assert_eq!(
        live.operations(&["dispatched"]).await,
        1,
        "the unfinished call stays dispatched until its lease expires"
    );
}

fn redis_down(config: &mut toml::Table) {
    let closed = free_port().unwrap();
    set(
        config,
        "redis.url",
        text(&format!("redis://127.0.0.1:{closed}")),
    );
}

fn fail_open_down(config: &mut toml::Table) {
    redis_down(config);
    set(config, "ratelimit.fail_open", toml::Value::Boolean(true));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn fail_open_uses_local_limiter_when_redis_down() {
    let live = Live::open(
        "server_p3_fail_open",
        Setup {
            rpm: Some(2),
            tune: fail_open_down,
            ..Setup::default()
        },
    )
    .await;
    assert_eq!(live.chat().await.status, 200);
    assert_eq!(live.chat().await.status, 200);
    let limited = live.chat().await;
    assert_eq!(limited.status, 429, "{}", limited.body);
    live.server
        .wait_for_log(
            |line| str_field(line, "event") == Some("ratelimit_degraded"),
            Duration::from_secs(5),
        )
        .await
        .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn fail_closed_when_redis_is_down_is_the_default() {
    let live = Live::open(
        "server_p3_fail_closed",
        Setup {
            rpm: Some(2),
            tune: redis_down,
            ..Setup::default()
        },
    )
    .await;
    let reply = live.chat().await;
    assert_eq!(reply.status, 503, "{}", reply.body);
    assert_eq!(reply.code().as_deref(), Some("ratelimit_unavailable"));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn live_instances_feed_local_share() {
    let live = Live::open(
        "server_p3_live_instances",
        Setup {
            rpm: Some(10),
            tune: fail_open_down,
            ..Setup::default()
        },
    )
    .await;
    // A second instance over the same database; the first one learns of it with its next read
    // of the live instances (the heartbeat period is one second).
    let mut config = live.fx.config();
    fail_open_down(&mut config);
    let second = live
        .fx
        .spawn("server_p3_live_instances_second", &config, &[]);
    second
        .wait_for_log(|line| is_step(line, "ready"), STARTUP)
        .await
        .unwrap();
    live.wait_for_group(&second).await;
    tokio::time::sleep(Duration::from_secs(4)).await;
    let mut admitted = 0;
    for _ in 0..10 {
        if live.chat().await.status == 200 {
            admitted += 1;
        }
    }
    assert_eq!(admitted, 5, "ceil(10 / 2) calls per instance");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn admin_role_serves_no_inference_routes() {
    let fx = Fixture::new("server_p3_admin_role");
    let server = fx.spawn("server_p3_admin_role", &fx.config(), &["--role", "admin"]);
    server.wait_ready(STARTUP).await.unwrap();
    for path in ["/v1/models", "/health/drain", "/api/event_logging/batch"] {
        let reply = send(server.port(), &get_request(path, &[])).await;
        assert_eq!(reply.status, 404, "{path}: {}", reply.body);
    }
    let reply = send(
        server.port(),
        &post_request(CHAT, Some(&test_key()), &[], REQUEST_BODY),
    )
    .await;
    assert_eq!(reply.status, 404, "{}", reply.body);
    server
        .wait_for_log(|line| is_step(line, "ready"), STARTUP)
        .await
        .unwrap();
    assert!(
        server
            .log_lines()
            .iter()
            .all(|line| line["message"] != "pipeline_services_ready")
    );
}

fn drain_request(token: &str, source: &str) -> String {
    get_request(
        "/health/drain",
        &[("X-Drain-Token", token), ("X-Forwarded-For", source)],
    )
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn wrong_drain_tokens_are_throttled_and_the_right_one_never_is() {
    let fx = Fixture::new("server_p3_drain_throttle");
    let token = format!("drain-{}", random_alnum(24));
    let wrong = "wrong-wrong-wrong-wrong";
    let mut config = fx.config();
    set(&mut config, "server.drain_token", text(&token));
    set(
        &mut config,
        "server.trusted_proxies.cidrs",
        toml::Value::Array(vec![text("127.0.0.0/8")]),
    );
    let server = fx.spawn("server_p3_drain_throttle", &config, &[]);
    server.wait_ready(STARTUP).await.unwrap();
    for _ in 0..5 {
        let reply = send(server.port(), &drain_request(wrong, "10.1.0.1")).await;
        assert_eq!(reply.status, 401, "{}", reply.body);
    }
    let throttled = send(server.port(), &drain_request(wrong, "10.1.0.1")).await;
    assert_eq!(throttled.status, 429, "{}", throttled.body);
    assert!(throttled.header("retry-after").is_some());
    // The right token is never throttled, whatever its address did before.
    let right = send(server.port(), &drain_request(&token, "10.1.0.1")).await;
    assert_eq!(right.status, 200, "{}", right.body);
    assert_eq!(right.json()["status"], "drained");

    // Wrong tokens from many addresses use up the budget of all of them together ...
    let mut refused = 0;
    for n in 0..150 {
        let reply = send(server.port(), &drain_request(wrong, &format!("10.2.0.{n}"))).await;
        assert!(matches!(reply.status, 401 | 429), "{}", reply.status);
        refused += usize::from(reply.status == 429);
    }
    assert!(refused > 0, "the global budget was never used up");
    let fresh_wrong = send(server.port(), &drain_request(wrong, "10.3.0.1")).await;
    assert_eq!(fresh_wrong.status, 429, "{}", fresh_wrong.body);
    // ... and still the right token passes.
    let fresh_right = send(server.port(), &drain_request(&token, "10.3.0.2")).await;
    assert_eq!(fresh_right.status, 200, "{}", fresh_right.body);
    assert!(!server.output_text().contains(&token), "token leaked");
}

fn cidrs(list: &[&str]) -> toml::Value {
    toml::Value::Array(list.iter().map(|net| text(net)).collect())
}

fn config_exit(
    fx: &Fixture,
    case: &str,
    edit: impl FnOnce(&mut toml::Table),
) -> (Option<i32>, String) {
    let mut config = fx.config();
    edit(&mut config);
    check_config(case, &toml::to_string(&config).unwrap())
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn inference_sections_reject_unknown_and_out_of_range_values() {
    let fx = Fixture::new("server_p3_ranges");
    let cases: Vec<(&str, toml::Value, &str)> = vec![
        ("inference.bogus", toml::Value::Integer(1), "bogus"),
        (
            "inference.part_concurrency",
            toml::Value::Integer(0),
            "part_concurrency",
        ),
        (
            "inference.part_concurrency",
            toml::Value::Integer(65),
            "at most 64",
        ),
        (
            "inference.embeddings_max_inputs",
            toml::Value::Integer(0),
            "embeddings_max_inputs",
        ),
        (
            "inference.embeddings_max_inputs",
            toml::Value::Integer(8193),
            "at most 8192",
        ),
        (
            "inference.settle_retries",
            toml::Value::Integer(11),
            "at most 10",
        ),
        (
            "cost_bound.estimate_margin_permille",
            toml::Value::Integer(1001),
            "at most 1000",
        ),
        (
            "inference.estimate_margin_permille",
            toml::Value::Integer(100),
            "estimate_margin_permille",
        ),
        (
            "providers.anthropic.betas",
            toml::Value::Array(vec![text("web-search-2025-03-05,other")]),
            "must be lowercase",
        ),
        (
            "providers.anthropic.betas",
            toml::Value::Array(vec![text("")]),
            "must be lowercase",
        ),
        (
            "providers.anthropic.unknown",
            toml::Value::Boolean(true),
            "unknown",
        ),
        ("http.record.dir", text(""), "must not be empty"),
        ("http.record.bogus", toml::Value::Boolean(true), "bogus"),
        (
            "http.egress.allow_private_cidrs",
            cidrs(&["169.254.0.0/16"]),
            "link-local",
        ),
        (
            "http.egress.allow_private_cidrs",
            cidrs(&["169.254.169.254/32"]),
            "link-local",
        ),
        (
            "http.egress.allow_private_cidrs",
            cidrs(&["100.100.100.200/32"]),
            "metadata",
        ),
        (
            "http.egress.allow_private_cidrs",
            cidrs(&["224.0.0.0/8"]),
            "multicast",
        ),
        (
            "http.egress.allow_private_cidrs",
            cidrs(&["0.0.0.0/0"]),
            "unspecified",
        ),
        (
            "http.egress.allow_private_cidrs",
            cidrs(&["fe80::/64"]),
            "link-local",
        ),
        (
            "http.egress.allow_private_cidrs",
            cidrs(&["fe80::/10"]),
            "link-local",
        ),
        (
            "http.egress.allow_private_cidrs",
            cidrs(&["fd00:ec2::254/128"]),
            "metadata",
        ),
        (
            "http.egress.allow_private_cidrs",
            cidrs(&["ff00::/8"]),
            "multicast",
        ),
        (
            "http.egress.allow_private_cidrs",
            cidrs(&["ffff::1/128"]),
            "multicast",
        ),
        (
            "http.egress.allow_private_cidrs",
            cidrs(&["100.100.100.0/24"]),
            "metadata",
        ),
        (
            "http.egress.allow_private_cidrs",
            cidrs(&["febf::1/128"]),
            "link-local",
        ),
        (
            "http.egress.allow_private_cidrs",
            cidrs(&["239.255.255.250/32"]),
            "multicast",
        ),
        (
            "http.egress.allow_private_cidrs",
            cidrs(&["0.1.2.3/32"]),
            "unspecified",
        ),
        (
            "inference.capabilities",
            toml::Value::Array(vec![text("root")]),
            "unknown capability",
        ),
        (
            "server.event_logging_per_minute",
            toml::Value::Integer(0),
            "event_logging_per_minute",
        ),
        (
            "server.event_logging_per_minute",
            toml::Value::Integer(100_001),
            "at most 100000",
        ),
        (
            "server.drain_token",
            text("short"),
            "at least 16 characters",
        ),
        ("ratelimit.bogus", toml::Value::Boolean(true), "bogus"),
        ("cache.lookup_timeout", text("0s"), "must not be zero"),
        (
            "postgres.admission_statement_timeout",
            text("0s"),
            "must not be zero",
        ),
    ];
    let mut survivors = Vec::new();
    for (index, (key, value, expected)) in cases.into_iter().enumerate() {
        let label = format!("{key} = {value}");
        let (code, stderr) = config_exit(&fx, &format!("server_p3_range_{index}"), |config| {
            set(config, key, value);
        });
        if code != Some(2) || !stderr.contains(expected) {
            survivors.push(format!("{label}: exit {code:?}: {stderr}"));
        }
    }
    assert!(
        survivors.is_empty(),
        "accepted or misreported: {survivors:#?}"
    );
    let (code, stderr) = config_exit(&fx, "server_p3_caps_ok", |config| {
        set(
            config,
            "inference.part_concurrency",
            toml::Value::Integer(64),
        );
        set(
            config,
            "inference.embeddings_max_inputs",
            toml::Value::Integer(8192),
        );
        set(config, "inference.settle_retries", toml::Value::Integer(10));
        set(
            config,
            "server.event_logging_per_minute",
            toml::Value::Integer(100_000),
        );
        set(
            config,
            "inference.capabilities",
            toml::Value::Array(vec![text("mock"), text("byok_request")]),
        );
        set(
            config,
            "cost_bound.estimate_margin_permille",
            toml::Value::Integer(1000),
        );
        set(
            config,
            "providers.anthropic.betas",
            toml::Value::Array(vec![
                text("web-search-2025-03-05"),
                text("context-management-2025-06-27"),
            ]),
        );
        set(
            config,
            "http.egress.allow_private_cidrs",
            cidrs(&["127.0.0.0/8", "10.0.0.0/8"]),
        );
        set(
            config,
            "http.record.dir",
            text("dist/test_suite/recordings"),
        );
    });
    assert_eq!(code, Some(0), "{stderr}");
}

fn lease(ttl: &str) -> impl FnOnce(&mut toml::Table) {
    let ttl = ttl.to_owned();
    move |config| {
        set(config, "billing.lease_ttl", text(&ttl));
        set(config, "billing.pg_failover_rto", text("1s"));
        set(config, "cache.lookup_timeout", text("200ms"));
        set(config, "postgres.admission_statement_timeout", text("2s"));
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn lease_ttl_below_pre_dispatch_bound_exits_2() {
    let fx = Fixture::new("server_p3_lease_startup");
    // The bound is 200ms + 2 x 2s = 4.2s; the lease must be at least ten times it.
    let (code, stderr) = config_exit(&fx, "server_p3_lease_short", lease("3s"));
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("billing.lease_ttl"), "{stderr}");
    assert!(
        stderr.contains("lease_ttl_below_pre_dispatch_bound"),
        "{stderr}"
    );
    let (code, stderr) = config_exit(&fx, "server_p3_lease_edge_below", lease("41999ms"));
    assert_eq!(code, Some(2), "{stderr}");
    let (code, stderr) = config_exit(&fx, "server_p3_lease_edge", lease("42s"));
    assert_eq!(code, Some(0), "{stderr}");

    let mut config = fx.config();
    lease("3s")(&mut config);
    let mut server = fx.spawn("server_p3_lease_startup", &config, &[]);
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(2), "{}", server.output_text());
    let failed = server
        .wait_for_log(|line| line["message"] == "startup_failed", STARTUP)
        .await
        .unwrap();
    assert_eq!(
        str_field(&failed, "error_kind"),
        Some("lease_ttl_below_pre_dispatch_bound"),
        "{failed}"
    );
}

/// [用户裁定 2026-12-06：ruling 92] `[postgres.rds_iam]` and `[postgres.watchdog]` are refused
/// when malformed, and RDS IAM authentication over a URL without TLS refuses to start: the token
/// would travel in clear, and nothing falls back to the URL's own credential.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn rds_iam_and_watchdog_rules_exit_2_and_iam_without_tls_refuses_to_start() {
    let fx = Fixture::new("server_rds_iam_rules");
    let iam = |key: &'static str, value: &'static str| {
        move |config: &mut toml::Table| {
            set(config, "postgres.rds_iam.region", text("us-east-1"));
            set(config, key, text(value));
        }
    };
    for (case, key, value) in [
        (
            "server_rds_iam_region",
            "postgres.rds_iam.region",
            "US_EAST_1",
        ),
        (
            "server_rds_iam_refresh",
            "postgres.rds_iam.refresh_before",
            "15m",
        ),
        (
            "server_rds_iam_external_id",
            "postgres.rds_iam.external_id",
            "ext",
        ),
    ] {
        let (code, stderr) = config_exit(&fx, case, iam(key, value));
        assert_eq!(code, Some(2), "{case}: {stderr}");
        assert!(stderr.contains(key), "{case}: {stderr}");
    }
    let (code, stderr) = config_exit(&fx, "server_watchdog_probe", |config| {
        set(config, "postgres.watchdog.interval", text("5s"));
        set(config, "postgres.watchdog.probe_timeout", text("5s"));
    });
    assert_eq!(code, Some(2), "{stderr}");
    assert!(
        stderr.contains("postgres.watchdog.probe_timeout"),
        "{stderr}"
    );
    let (code, stderr) = config_exit(&fx, "server_rds_iam_valid", |config| {
        set(config, "postgres.rds_iam.region", text("us-east-1"));
        set(config, "postgres.rds_iam.refresh_before", text("3m"));
    });
    assert_eq!(code, Some(0), "{stderr}");

    // The rig's URLs ask for no TLS: with RDS IAM configured the server refuses to start.
    let mut config = fx.config();
    set(&mut config, "postgres.rds_iam.region", text("us-east-1"));
    let mut server = fx.spawn("server_rds_iam_no_tls", &config, &[]);
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(2), "{}", server.output_text());
    let failed = server
        .wait_for_log(|line| line["message"] == "startup_failed", STARTUP)
        .await
        .unwrap();
    assert_eq!(
        str_field(&failed, "error_kind"),
        Some("postgres_rds_iam_invalid"),
        "{failed}"
    );
    // A PostgreSQL configuration error, reported under the postgres step, not the KEK step.
    assert_eq!(str_field(&failed, "step"), Some("postgres"), "{failed}");
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn unknown_inference_key_exits_2() {
    let fx = Fixture::new("server_p3_unknown_key");
    let mut config = fx.config();
    set(&mut config, "inference.bogus", toml::Value::Integer(1));
    let mut server = fx.spawn("server_p3_unknown_key", &config, &[]);
    let status = server.wait_exit(STARTUP).await.unwrap();
    assert_eq!(status.code(), Some(2), "{}", server.output_text());
    assert!(server.output_text().contains("bogus"));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_body_over_the_configured_limit_is_413() {
    let live = Live::open(
        "server_p3_body_limit",
        Setup {
            tune: |config| {
                set(
                    config,
                    "server.inbound.max_body_bytes",
                    toml::Value::Integer(2048),
                );
            },
            ..Setup::default()
        },
    )
    .await;
    let filler = "x".repeat(4096);
    let declared = send(
        live.server.port(),
        &post_request(CHAT, Some(&live.key), &[], &filler),
    )
    .await;
    assert_eq!(declared.status, 413, "{}", declared.body);

    let chunked = format!(
        "POST {CHAT} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\nAuthorization: {}\r\nTransfer-Encoding: chunked\r\n\r\n1000\r\n{filler}\r\n0\r\n\r\n",
        live.bearer()
    );
    let reply = send(live.server.port(), &chunked).await;
    assert_eq!(reply.status, 413, "{}", reply.body);
    assert_eq!(reply.code().as_deref(), Some("payload_too_large"));
    assert!(live.upstream.headers().is_empty());
    let fitting = live.chat().await;
    assert_eq!(fitting.status, 200, "{}", fitting.body);
}

/// Sends the head of a `Content-Length: 1000` request and then one byte every 300 ms; the answer
/// must come from the total read limit although no single pause is long.
async fn drip_feed(port: u16, head: &str) -> (u16, Duration) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    stream.write_all(head.as_bytes()).await.unwrap();
    let started = Instant::now();
    let mut raw = vec![0u8; 4096];
    loop {
        tokio::select! {
            read = stream.read(&mut raw) => {
                let read = read.unwrap();
                return (parse_reply(&raw[..read]).status, started.elapsed());
            }
            () = tokio::time::sleep(Duration::from_millis(300)) => {
                assert!(started.elapsed() < Duration::from_secs(15), "no answer to a dripped body");
                if stream.write_all(b"x").await.is_err() {
                    let read = stream.read(&mut raw).await.unwrap_or(0);
                    return (parse_reply(&raw[..read]).status, started.elapsed());
                }
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn a_body_dripped_byte_by_byte_hits_the_total_read_limit() {
    let live = Live::open(
        "server_p3_drip",
        Setup {
            tune: |config| {
                set(config, "server.inbound.body_read_timeout", text("2s"));
                set(
                    config,
                    "server.inbound.event_logging_body_timeout",
                    text("1s"),
                );
            },
            ..Setup::default()
        },
    )
    .await;
    let authenticated = format!(
        "POST {CHAT} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nAuthorization: {}\r\nContent-Length: 1000\r\n\r\n",
        live.bearer()
    );
    let (status, took) = drip_feed(live.port(), &authenticated).await;
    assert_eq!(status, 408);
    assert!(
        took >= Duration::from_secs(2) && took < Duration::from_secs(6),
        "{took:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn an_event_logging_body_dripped_byte_by_byte_hits_its_own_limit() {
    let live = Live::open(
        "server_p3_drip_events",
        Setup {
            tune: |config| {
                set(config, "server.inbound.body_read_timeout", text("20s"));
                set(
                    config,
                    "server.inbound.event_logging_body_timeout",
                    text("1s"),
                );
            },
            ..Setup::default()
        },
    )
    .await;
    let unauthenticated = "POST /api/event_logging/batch HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 1000\r\n\r\n";
    let (status, took) = drip_feed(live.port(), unauthenticated).await;
    assert_eq!(status, 408);
    assert!(
        took >= Duration::from_secs(1) && took < Duration::from_secs(5),
        "{took:?}"
    );
}

fn redis_down_with_mcp_host(config: &mut toml::Table) {
    redis_down(config);
    set(config, "mcp.allowed_hosts", vec!["127.0.0.1"].into());
}

/// The MCP session store lives in Redis. With it away, a well-formed `initialize` of an
/// authenticated caller on an allowed host is refused as unavailable and opens no session: the
/// gateway fails closed, it never serves a session without its store.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn mcp_session_operations_are_refused_while_redis_is_down() {
    let live = Live::open(
        "server_p3_mcp_redis_down",
        Setup {
            tune: redis_down_with_mcp_host,
            ..Setup::default()
        },
    )
    .await;
    // A key that may use MCP at all: without the scope the gateway refuses it as forbidden, which
    // says nothing about the session store. `Live::open` already authenticated the key (it waits
    // until the group is served), so the gateway holds the principal with its old scopes; the
    // change is published as the product does, an organization invalidation committed with the
    // write, and the first request that matters waits until the gateway has applied it.
    let mut tx = live.pool.begin().await.unwrap();
    sqlx::query!(
        "UPDATE api_keys SET scopes = $2 WHERE id = $1",
        litellm_infra_postgres::ids::to_uuid(live.ids.key),
        &["inference".to_owned(), "mcp".to_owned()]
    )
    .execute(&mut *tx)
    .await
    .unwrap();
    bump(&mut tx, &ConfigScope::Org(OrgId::new(live.ids.org)))
        .await
        .unwrap();
    tx.commit().await.unwrap();
    let initialize = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"suite","version":"1"}}}"#;
    let request = post_request(
        "/mcp",
        Some(live.key()),
        &[("Accept", "application/json, text/event-stream")],
        initialize,
    );
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut reply = send(live.port(), &request).await;
    while reply.status == 403 && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(200)).await;
        reply = send(live.port(), &request).await;
    }
    assert_eq!(reply.status, 503, "{}", reply.body);
    assert!(
        !reply
            .headers
            .iter()
            .any(|(name, _)| name.eq_ignore_ascii_case("mcp-session-id")),
        "a session id was issued: {:?}",
        reply.headers
    );
}
