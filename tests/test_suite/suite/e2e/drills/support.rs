//! What the drill cases share: the live variables, the observation of a drill through the
//! `drill_probe` binary, a harness-owned Redis server and the ledger totals.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use litellm_test_suite::drill_probe::{LedgerCheckArgs, LedgerFinding, run_ledger_check};
use litellm_test_suite::http_fixture::LocalHttp;
use litellm_test_suite::live::{self, require};
use litellm_test_suite::server::free_port;
use litellm_test_suite::sql_checks::backlog;
use litellm_test_suite::{SupportError, dist_dir, workspace_root};
use rust_decimal::Decimal;
use sqlx::PgPool;
use sqlx::postgres::PgPoolOptions;
use url::Url;
use xtask::drill::{Outage, TimelineRow, check_target, rto_from_timeline};

pub(super) const GATEWAY_URL: &str = "LITELLM_TEST_DRILL_GATEWAY_URL";
pub(super) const CANARY_BODY: &str = "LITELLM_TEST_DRILL_CANARY_BODY";
pub(super) const CANARY_KEY_FILE: &str = "LITELLM_TEST_DRILL_CANARY_KEY_FILE";
pub(super) const DB_URL: &str = "LITELLM_TEST_DRILL_DB_URL";
pub(super) const ATTESTATION: &str = "LITELLM_TEST_DRILL_ATTESTATION";
pub(super) const CONFIRM: &str = "LITELLM_TEST_DRILL_CONFIRM";
pub(super) const GATEWAY_CONFIG: &str = "LITELLM_TEST_DRILL_GATEWAY_CONFIG";
/// Optional: a command that generates the background load for the whole drill window. It must
/// `exec` its load tool, because the harness ends the load by killing the shell it started.
pub(super) const LOAD_CMD: &str = "LITELLM_TEST_DRILL_LOAD_CMD";
/// Optional: the frozen RTO in seconds (design 13.1, plan OD-5); the default is the proposal.
pub(super) const RTO_SECS: &str = "LITELLM_TEST_DRILL_RTO_SECS";
/// Optional: how long the ledger may take to settle or take over what was in flight.
pub(super) const SETTLE_SECS: &str = "LITELLM_TEST_DRILL_SETTLE_SECS";

const DRILL_VARS: [&str; 7] = [
    GATEWAY_URL,
    CANARY_BODY,
    CANARY_KEY_FILE,
    DB_URL,
    ATTESTATION,
    CONFIRM,
    GATEWAY_CONFIG,
];
/// Consecutive healthy samples that end an outage (100 ms apart: one second of stability).
const STABLE_ROWS: usize = 10;
const DEFAULT_SETTLE: Duration = Duration::from_secs(60);
/// Healthy time before the hook, so the drill starts from a gateway that works.
pub(super) const WARMUP: Duration = Duration::from_secs(30);

/// The drill variables plus `extra`: all present gives them, otherwise the test is skipped in
/// `local` mode (recorded in `skipped.tsv`) and fails in `release` mode.
pub(super) fn require_drill(test: &str, extra: &[&str]) -> Option<BTreeMap<String, String>> {
    let mut vars = DRILL_VARS.to_vec();
    vars.extend_from_slice(extra);
    require(test, &vars).unwrap()
}

fn seconds(name: &str, default: Duration) -> Duration {
    live::optional(name)
        .and_then(|value| value.parse().ok())
        .map_or(default, Duration::from_secs)
}

/// The RTO bound of a drill: the optional frozen value, otherwise `proposal`.
pub(super) fn frozen_rto(proposal: Duration) -> Duration {
    seconds(RTO_SECS, proposal)
}

/// What one observed drill left behind.
pub(super) struct Observed {
    pub(super) rows: Vec<TimelineRow>,
    pub(super) acked: PathBuf,
}

/// Runs `drill_probe timeline` for `window`, starts the optional load, runs `hook` after
/// `hook_after` (a shell command, with `hook_env` added to its environment) and returns the
/// timeline. Every child the harness starts is killed when it goes out of scope.
pub(super) async fn observe(
    case: &str,
    vars: &BTreeMap<String, String>,
    window: Duration,
    hook_after: Duration,
    hook: &str,
    hook_env: &[(&str, &str)],
) -> Observed {
    let dir = dist_dir(case).unwrap();
    let out = dir.join("timeline.tsv");
    let acked = dir.join("acked.tsv");
    let mut probe = tokio::process::Command::new(env!("CARGO_BIN_EXE_drill_probe"))
        .arg("timeline")
        .arg("--gateway")
        .arg(&vars[GATEWAY_URL])
        .arg("--duration")
        .arg(format!("{}s", window.as_secs()))
        .arg("--out")
        .arg(&out)
        .arg("--acked-out")
        .arg(&acked)
        .arg("--canary-body")
        .arg(&vars[CANARY_BODY])
        .arg("--canary-key-file")
        .arg(&vars[CANARY_KEY_FILE])
        .env_clear()
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let _load = live::optional(LOAD_CMD).map(|command| {
        tokio::process::Command::new("sh")
            .args(["-c", &command])
            .stdin(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .unwrap()
    });
    tokio::time::sleep(hook_after).await;
    let (hook, env): (String, Vec<(String, String)>) = (
        hook.to_owned(),
        hook_env
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect(),
    );
    let status = tokio::task::spawn_blocking(move || {
        std::process::Command::new("sh")
            .args(["-c", &hook])
            .envs(env)
            .status()
    })
    .await
    .unwrap()
    .unwrap();
    assert!(status.success(), "the drill hook failed: {status}");
    let status = tokio::time::timeout(window + Duration::from_secs(60), probe.wait())
        .await
        .expect("the timeline probe did not end")
        .unwrap();
    assert!(status.success(), "drill_probe timeline: {status}");
    let rows = xtask::drill::parse_timeline(&std::fs::read_to_string(&out).unwrap()).unwrap();
    Observed { rows, acked }
}

/// The outage in `rows` as the frozen RTO judges it: the gateway must have been healthy before
/// `hook_after`, must have failed, and must have recovered within `bound`.
pub(super) fn assert_outage_within(rows: &[TimelineRow], hook_after: Duration, bound: Duration) {
    let before = u64::try_from(hook_after.as_millis()).unwrap();
    let unhealthy: Vec<&TimelineRow> = rows
        .iter()
        .take_while(|row| row.at_ms < before)
        .filter(|row| !row.healthy())
        .collect();
    assert!(
        unhealthy.is_empty(),
        "the gateway was not healthy before the hook ran: {unhealthy:?}"
    );
    match rto_from_timeline(rows, STABLE_ROWS) {
        Outage::Recovered(rto) => assert!(
            rto <= bound,
            "RTO {rto:?} is above the bound {bound:?} (frozen: design 13.1, PG 120 s, Redis 30 s)"
        ),
        Outage::None => panic!("the hook did not disturb the gateway: no failed sample"),
        Outage::NotRecovered { since_ms } => {
            panic!("the gateway never recovered after the failure at {since_ms} ms")
        }
    }
}

/// No billed canary succeeded while `/health/ready` was not 200 (design 4.1: new billed calls are
/// refused with 503 during the window and never reach the upstream).
pub(super) fn assert_down_window_refuses_billed_calls(rows: &[TimelineRow]) {
    let served_while_down: Vec<&TimelineRow> = rows
        .iter()
        .filter(|row| row.ready != 200 && (200..300).contains(&row.canary))
        .collect();
    assert!(
        served_while_down.is_empty(),
        "billed calls succeeded while not ready: {served_while_down:?}"
    );
    let refused = rows
        .iter()
        .filter(|row| !row.healthy() && row.canary == 503)
        .count();
    assert!(
        refused > 0 || rows.iter().any(|row| row.canary == 0),
        "the failure window shows neither a 503 nor a refused connection"
    );
}

/// The drill database's pool, once its target policy passed.
pub(super) async fn drill_pool(vars: &BTreeMap<String, String>) -> PgPool {
    let url = Url::parse(&vars[DB_URL]).unwrap();
    check_target(&url, Path::new(&vars[ATTESTATION]), &vars[CONFIRM]).unwrap();
    PgPoolOptions::new()
        .max_connections(2)
        .connect(url.as_str())
        .await
        .unwrap()
}

/// The findings of `drill_probe ledger-check` over the drill database and what the probe saw
/// acknowledged.
pub(super) async fn ledger_findings(
    vars: &BTreeMap<String, String>,
    acked: &Path,
) -> Vec<LedgerFinding> {
    run_ledger_check(&LedgerCheckArgs {
        db_url: Url::parse(&vars[DB_URL]).unwrap(),
        attestation: PathBuf::from(&vars[ATTESTATION]),
        confirm: vars[CONFIRM].clone(),
        acked: acked.to_owned(),
        expected_uncertain: None,
    })
    .await
    .unwrap()
}

/// After recovery nothing is uncertain and everything non-terminal gets settled or taken over
/// within the settle window (adr_007 G9 counts).
pub(super) async fn assert_backlog_settles(pool: &PgPool) {
    let deadline = Instant::now() + seconds(SETTLE_SECS, DEFAULT_SETTLE);
    loop {
        let counts = backlog(pool).await.unwrap();
        if counts.uncertain == 0 && counts.old_non_terminal == 0 {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "the ledger did not settle: {}",
            counts.to_toml()
        );
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}

/// Skips (local) or fails (release) a test whose external binary is not on `PATH`; `true` when
/// the binary can run.
pub(super) fn require_binary(test: &str, binary: &str, probe_arg: &str) -> bool {
    let runs = std::process::Command::new(binary)
        .arg(probe_arg)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success());
    if runs {
        return true;
    }
    let missing = [binary];
    live::evaluate(
        live::mode().unwrap(),
        test,
        &missing,
        live::skip_log().unwrap(),
    )
    .unwrap()
}

/// `redis-server` owned by one test: a loopback port of its own, nothing persisted, so a kill is
/// a total loss. Only this child is ever signalled.
pub(super) struct OwnedRedis {
    child: Option<std::process::Child>,
    port: u16,
    dir: PathBuf,
}

impl OwnedRedis {
    pub(super) async fn start(case: &str) -> Result<OwnedRedis, SupportError> {
        let mut redis = OwnedRedis {
            child: None,
            port: free_port()?,
            dir: dist_dir(case)?,
        };
        redis.spawn().await?;
        Ok(redis)
    }

    pub(super) fn url(&self) -> String {
        format!("redis://127.0.0.1:{}", self.port)
    }

    async fn spawn(&mut self) -> Result<(), SupportError> {
        let child = std::process::Command::new("redis-server")
            .args(["--port", &self.port.to_string(), "--bind", "127.0.0.1"])
            .args(["--save", "", "--appendonly", "no", "--dir"])
            .arg(&self.dir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        self.child = Some(child);
        let client = ::redis::Client::open(self.url())?;
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Ok(mut conn) = client.get_multiplexed_async_connection().await {
                let pong: Result<String, ::redis::RedisError> =
                    ::redis::cmd("PING").query_async(&mut conn).await;
                if pong.is_ok() {
                    return Ok(());
                }
            }
            if Instant::now() >= deadline {
                return Err(SupportError::Timeout(
                    "the owned redis-server did not answer PING".to_owned(),
                ));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// SIGKILL and reap this server: everything it held is gone.
    pub(super) fn kill(&mut self) -> Result<(), SupportError> {
        if let Some(mut child) = self.child.take() {
            child.kill()?;
            child.wait()?;
        }
        Ok(())
    }

    /// Starts an empty server on the same port.
    pub(super) async fn restart_empty(&mut self) -> Result<(), SupportError> {
        self.kill()?;
        self.spawn().await
    }
}

impl Drop for OwnedRedis {
    fn drop(&mut self) {
        if let Err(error) = self.kill() {
            eprintln!("failed to stop the owned redis-server: {error}");
        }
    }
}

/// Money and rows of the ledger: settled and reserved over all budget accounts, rollup cost and
/// the number of spend events.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct LedgerTotals {
    pub(super) settled: Decimal,
    pub(super) reserved: Decimal,
    pub(super) rollup_cost: Decimal,
    pub(super) spend_events: i64,
    pub(super) operations: i64,
}

pub(super) async fn ledger_totals(pool: &PgPool) -> LedgerTotals {
    let accounts = sqlx::query!(
        r#"SELECT COALESCE(sum(settled), 0) AS "settled!", COALESCE(sum(reserved), 0) AS "reserved!"
             FROM budget_accounts"#
    )
    .fetch_one(pool)
    .await
    .unwrap();
    let rollup_cost =
        sqlx::query_scalar!(r#"SELECT COALESCE(sum(cost), 0) AS "cost!" FROM spend_rollups"#)
            .fetch_one(pool)
            .await
            .unwrap();
    let spend_events = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM spend_events"#)
        .fetch_one(pool)
        .await
        .unwrap();
    let operations = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM billing_operations"#)
        .fetch_one(pool)
        .await
        .unwrap();
    LedgerTotals {
        settled: accounts.settled,
        reserved: accounts.reserved,
        rollup_cost,
        spend_events,
        operations,
    }
}
/// Longest one call of the local drills may take before it counts as a failed transport.
const CALL_TIMEOUT: Duration = Duration::from_secs(30);

/// One chat call of `key` to the group `chat-main` of the local gateway on `port`: the status
/// (`0` when the transport failed) and the `x-request-id` header and body.
pub(super) async fn chat(port: u16, key: &str) -> (u16, Option<String>, String) {
    call(
        port,
        key,
        "/v1/chat/completions",
        r#"{"model":"chat-main","messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#,
    )
    .await
}

/// One POST of `body` to `path` of the local gateway on `port` with `key`: the status (`0` when the
/// transport failed), the `x-request-id` header and the body.
pub(super) async fn call(
    port: u16,
    key: &str,
    path: &str,
    body: &str,
) -> (u16, Option<String>, String) {
    let client = LocalHttp::new(CALL_TIMEOUT).unwrap();
    let sent = client
        .post(
            &format!("http://127.0.0.1:{port}{path}"),
            &[
                ("authorization", format!("Bearer {key}").as_str()),
                ("content-type", "application/json"),
            ],
            body.to_owned(),
        )
        .await;
    match sent {
        Ok(reply) => {
            let id = reply.header("x-request-id").map(str::to_owned);
            (reply.status, id, reply.text())
        }
        Err(error) => (0, None, error.to_string()),
    }
}

/// `GET /health/ready` of the local gateway on `port`: the status, `0` when the transport failed.
async fn ready_status(port: u16) -> u16 {
    let client = LocalHttp::new(Duration::from_secs(5)).unwrap();
    client
        .get(&format!("http://127.0.0.1:{port}/health/ready"), &[])
        .await
        .map_or(0, |reply| reply.status)
}

/// The in-process twin of `drill_probe timeline` for a local gateway: every 100 ms one readiness
/// probe and one billed chat call, recorded as timeline rows, with the request id of every call
/// the gateway acknowledged.
pub(super) struct Sampler {
    rows: std::sync::Arc<std::sync::Mutex<Vec<TimelineRow>>>,
    acked: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    served: std::sync::Arc<std::sync::Mutex<Vec<u64>>>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    task: tokio::task::JoinHandle<()>,
}

/// Time between two rounds of the sampler.
const SAMPLE_INTERVAL: Duration = Duration::from_millis(100);

fn locked<T>(shared: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    shared
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl Sampler {
    pub(super) fn start(port: u16, key: &str) -> Sampler {
        let rows = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let acked = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let served = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let task = tokio::spawn({
            let (rows, acked, served, stop) =
                (rows.clone(), acked.clone(), served.clone(), stop.clone());
            let key = key.to_owned();
            async move {
                let started = Instant::now();
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    let at = started.elapsed();
                    let (ready, (canary, id, _)) =
                        tokio::join!(ready_status(port), chat(port, &key));
                    if (200..300).contains(&canary) {
                        locked(&served)
                            .push(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX));
                    }
                    let row = TimelineRow {
                        at_ms: u64::try_from(at.as_millis()).unwrap_or(u64::MAX),
                        ready,
                        canary,
                    };
                    if let (true, Some(id)) = (row.healthy(), id) {
                        locked(&acked).push(id);
                    }
                    locked(&rows).push(row);
                    tokio::time::sleep(SAMPLE_INTERVAL).await;
                }
            }
        });
        Sampler {
            rows,
            acked,
            served,
            stop,
            task,
        }
    }

    /// A copy of the rows recorded so far.
    pub(super) fn rows(&self) -> Vec<TimelineRow> {
        locked(&self.rows).clone()
    }

    /// Ends the sampling; the rows, the acknowledged request ids and the instants (milliseconds
    /// since the sampling started) at which a billed call was answered with a success.
    pub(super) async fn finish(self) -> (Vec<TimelineRow>, Vec<String>, Vec<u64>) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        self.task.await.unwrap();
        let rows = locked(&self.rows).clone();
        let acked = locked(&self.acked).clone();
        let served = locked(&self.served).clone();
        (rows, acked, served)
    }
}

/// Whether `rows` hold an outage that ended in a stable run of healthy samples.
pub(super) fn recovered(rows: &[TimelineRow]) -> bool {
    matches!(rto_from_timeline(rows, STABLE_ROWS), Outage::Recovered(_))
}

/// The PostgreSQL client program `name`: in `[drills] pg_client_bin_dir` of
/// `tests/test_suite/environment.toml` when that is set, otherwise the bare name, found on `PATH`.
pub(super) fn pg_tool(name: &str) -> String {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    let dir = DIR.get_or_init(|| {
        let path = workspace_root().join("tests/test_suite/environment.toml");
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
            Err(e) => panic!("{}: {e}", path.display()),
        };
        let settings: TestSuiteSettings =
            toml::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        settings.drills.pg_client_bin_dir
    });
    match dir {
        Some(dir) => dir.join(name).to_string_lossy().into_owned(),
        None => name.to_owned(),
    }
}

/// `tests/test_suite/environment.toml`: machine settings of the suite, every key optional.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TestSuiteSettings {
    #[serde(default)]
    drills: DrillSettings,
}

#[derive(Default, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct DrillSettings {
    pg_client_bin_dir: Option<PathBuf>,
}

/// Fails unless each of `tools` (PostgreSQL client programs, resolved by [`pg_tool`]) is of the
/// server's major version. A client of another major writes settings the
/// server does not have: pg_restore 18 sets `transaction_timeout`, which PostgreSQL 16 refuses, so
/// a dump and restore round trip would stop half way with an unrelated error.
pub(super) async fn assert_pg_clients_match_the_server(pool: &PgPool, tools: &[&str]) {
    let server =
        sqlx::query_scalar!(r#"SELECT current_setting('server_version_num')::int AS "version!""#)
            .fetch_one(pool)
            .await
            .unwrap()
            / 10_000;
    for tool in tools {
        let program = pg_tool(tool);
        let out = std::process::Command::new(&program)
            .arg("--version")
            .output()
            .unwrap();
        let printed = String::from_utf8_lossy(&out.stdout);
        let client = client_major(&printed)
            .unwrap_or_else(|| panic!("`{program} --version` printed no version: {printed:?}"));
        assert_eq!(
            client,
            server,
            "`{program}` is `{}`, the server is PostgreSQL {server}: the drill needs the \
             PostgreSQL {server} client tools",
            printed.trim()
        );
    }
}

/// The major version in `pg_dump (PostgreSQL) 18.6` or `pg_restore (PostgreSQL) 16.15 (Homebrew)`.
fn client_major(printed: &str) -> Option<i32> {
    printed
        .split_whitespace()
        .find_map(|word| word.split('.').next()?.parse().ok())
}
