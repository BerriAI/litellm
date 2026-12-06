//! SIGTERM of a gateway that has a platform workload in flight (design §3 "SIGTERM 排空", §8.23.8;
//! plan P9 Tasks 54 and 55). The workloads run behind the server process, not beside it:
//!
//! - An agent-harness turn runs in the sandbox runner (the runner rig of `runner_harness`, with
//!   `fake_harness_cli` installed as the `claude` binary, which prints two events and then holds
//!   the turn open). A signalled server interrupts the turn and settles it as partial evidence.
//! - An A2A stream is relayed from a peer that stalls after its first event
//!   (`stalled_sse_peer`). A signalled server cancels the relay once the drain grace is over,
//!   settles the call as partial evidence and the peer sees the stream end.
//! - A RAG ingest of a PDF is parsed by the worker program of `rag.pdf_worker_path`, here a script
//!   that records its pid and sleeps. The caller has gone when the server is signalled; the worker
//!   is killed and reaped before the server leaves, nothing is stored and no operation stays open.
//!
//! Every case needs the server to leave with status 0 within the worst shutdown time.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use litellm_domain::ids::OrgId;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::config::ConfigScope;
use litellm_test_suite::dist_dir;
use litellm_test_suite::runner_harness::{
    LogCapture, RigOptions, RunnerRig, capture_logs, fixture, install_fake_cli, process_alive,
};
use litellm_test_suite::server::ServerProcess;
use litellm_test_suite::stalled_sse_peer::StalledSsePeer;
use serde_json::{Value, json};
use serial_test::serial;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use ulid::Ulid;

use super::rolling::WORST_SHUTDOWN;
use super::rolling_sessions::{exits_cleanly, open_operations, publish_config_change};
use crate::server::p3_wiring::{DEFAULT_UPSTREAM_MODEL, Gateway, Upstream, post_request, send};
use crate::server::p6_wiring::{ADMIN_EMAIL, MASTER, http};
use crate::server::p9_wiring::{PUBLIC_ORIGIN, with_harness_runner, with_public_base_url};
use crate::server::set;

const SETTLE_WAIT: Duration = Duration::from_secs(30);
const STREAM_WAIT: Duration = Duration::from_secs(30);
/// How long a turn script holds the CLI after its last line.
const HOLD_MS: u64 = 300_000;
const STORE: &str = "vs-lgw_01ARZ3NDEKTSV4RRFFQ69G5FAV";

/// A server whose admin plane answers to the master key, over a stub upstream that is never
/// called by these cases.
async fn open_gateway(case: &str, tune: impl FnOnce(&mut toml::Table)) -> (Gateway, Upstream) {
    let upstream = Upstream::start(Duration::ZERO).await;
    let gateway = Gateway::open_configured(
        case,
        &upstream.base,
        DEFAULT_UPSTREAM_MODEL,
        None,
        |_, config| {
            set(config, "auth.master_key", MASTER.into());
            set(config, "auth.break_glass", true.into());
            tune(config);
        },
    )
    .await;
    (gateway, upstream)
}

/// Bootstraps the first admin, which the master key then acts as.
async fn bootstrap(server: &ServerProcess) {
    let (status, body) = admin(
        server,
        "/admin/v1/bootstrap",
        &json!({"email": ADMIN_EMAIL, "password": "initial-admin-password"}),
    )
    .await;
    assert_eq!(status, 201, "{body}");
}

async fn admin(server: &ServerProcess, path: &str, body: &Value) -> (u16, String) {
    let bearer = format!("Bearer {MASTER}");
    http(
        server,
        "POST",
        path,
        &[
            ("Authorization", bearer.as_str()),
            ("Content-Type", "application/json"),
        ],
        &body.to_string(),
    )
    .await
}

/// Sends a POST and leaves the connection open for the caller to read.
async fn open_stream(port: u16, path: &str, key: &str, body: &Value) -> TcpStream {
    let body = body.to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).await.unwrap();
    stream
}

/// Reads until the bytes received hold `needle`, and returns them.
async fn read_until(stream: &mut TcpStream, needle: &str) -> String {
    let mut seen = Vec::new();
    let mut chunk = [0_u8; 4096];
    let deadline = Instant::now() + STREAM_WAIT;
    loop {
        let text = String::from_utf8_lossy(&seen).into_owned();
        if text.contains(needle) {
            return text;
        }
        let left = deadline.saturating_duration_since(Instant::now());
        let read = tokio::time::timeout(left, stream.read(&mut chunk))
            .await
            .unwrap_or_else(|_| panic!("`{needle}` never arrived, got: {text}"));
        match read {
            Ok(0) | Err(_) => panic!("the stream ended before `{needle}`, got: {text}"),
            Ok(n) => seen.extend_from_slice(&chunk[..n]),
        }
    }
}

/// True when the other side ends the stream (EOF or a reset) within `within`.
async fn stream_ends(stream: &mut TcpStream, within: Duration) -> bool {
    let mut chunk = [0_u8; 4096];
    tokio::time::timeout(within, async {
        loop {
            match stream.read(&mut chunk).await {
                Ok(0) | Err(_) => return,
                Ok(_) => {}
            }
        }
    })
    .await
    .is_ok()
}

/// Spend events settled on partial evidence, of agent calls or of the other workloads.
async fn partial_settlements(gateway: &Gateway, agent: bool) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM spend_events
           WHERE settlement_basis = 'partial_evidence' AND (agent_target_id IS NOT NULL) = $1"#,
        agent
    )
    .fetch_one(gateway.pool())
    .await
    .unwrap()
}

/// Every spend event as its settlement basis and whether it belongs to an agent call, and the
/// state of every billing operation.
async fn settlements(gateway: &Gateway) -> (Vec<(String, bool)>, Vec<String>) {
    let events = sqlx::query!(
        r#"SELECT settlement_basis::text AS "basis!", (agent_target_id IS NOT NULL) AS "agent!" FROM spend_events"#
    )
    .fetch_all(gateway.pool())
    .await
    .unwrap()
    .into_iter()
    .map(|row| (row.basis, row.agent))
    .collect();
    let operations =
        sqlx::query_scalar!(r#"SELECT state::text AS "state!" FROM billing_operations"#)
            .fetch_all(gateway.pool())
            .await
            .unwrap();
    (events, operations)
}

/// The reasons the partial settlements of the workload recorded in their evidence.
async fn partial_reasons(gateway: &Gateway) -> Vec<String> {
    sqlx::query_scalar!(
        r#"SELECT COALESCE(evidence ->> 'reason', '') AS "reason!" FROM spend_events
           WHERE settlement_basis = 'partial_evidence'"#
    )
    .fetch_all(gateway.pool())
    .await
    .unwrap()
}

/// The TOML `[harness]` section of the runner: the CLIs are looked up in `root/bin`.
fn harness_section(root: &Path) -> String {
    format!(
        r#"
[harness]
session_root = "{root}/sessions"
bin_dirs = ["{root}/bin"]
helper_path = "{fixture}"
callback_origins = ["{PUBLIC_ORIGIN}"]
allow_unenforced_egress = true
allow_plain_http = true
"#,
        root = root.display(),
        fixture = fixture(),
    )
}

/// A `claude` that prints its init event and one answer, then holds the turn open.
fn install_holding_claude(bin: &Path) {
    std::fs::create_dir_all(bin).unwrap();
    install_fake_cli(
        bin,
        "claude",
        &json!({"turns": [{
            "lines": [
                json!({"type": "system", "subtype": "init", "session_id": "sess-drill"}).to_string(),
                json!({"type": "assistant", "message": {"content": [
                    {"type": "text", "text": "working on it"}
                ]}})
                .to_string(),
            ],
            "hold_ms": HOLD_MS,
        }]}),
    );
}

/// A sandbox profile owned by the organization of the test key, priced per second, that allows
/// the `claude_code` harness. Returns its id.
async fn register_profile(gateway: &Gateway) -> String {
    let (status, body) = admin(
        gateway.server(),
        "/admin/v1/sandbox-profiles",
        &json!({
            "name": "drill-profile",
            "backend": "kubernetes",
            "image": format!("sha256:{}", "ab".repeat(32)),
            "cpu": 1,
            "memory_mib": 512,
            "max_session_seconds": 3600,
            "max_turn_seconds": 600,
            "allowed_harnesses": ["claude_code"],
            "price_per_second": "0.001",
            "price_per_session": "0",
            "owner_org_id": gateway.ids().org.to_string(),
        }),
    )
    .await;
    assert_eq!(status, 201, "{body}");
    serde_json::from_str::<Value>(&body).unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned()
}

/// Creates a harness session. The catalog snapshot that prices the profile is published
/// asynchronously, so a refusal is retried until it has been.
async fn create_session(gateway: &Gateway, profile: &str, runner_log: &LogCapture) -> String {
    let body = json!({
        "harness": "claude_code",
        "profile": profile,
        "model": "chat-main",
    })
    .to_string();
    let deadline = Instant::now() + SETTLE_WAIT;
    loop {
        let reply = send(
            gateway.port(),
            &post_request("/v1/harness/sessions", Some(gateway.key()), &[], &body),
        )
        .await;
        if reply.status == 201 {
            return reply.json()["id"].as_str().unwrap().to_owned();
        }
        assert!(
            Instant::now() < deadline,
            "the session was refused: {} {}; the runner wrote:\n{}\nthe gateway wrote:\n{}",
            reply.status,
            reply.body,
            runner_log.text(),
            gateway.server.output_text()
        );
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}

/// A harness turn (design §3 SIGTERM drain, plan P9 Task 54): the turn is running when the server
/// is signalled. The turn is interrupted and settled as partial evidence of the client having
/// gone, the stream of the caller ends and the server leaves within the worst shutdown time.
#[tokio::test]
#[serial(pg_heavy)]
async fn sigterm_interrupts_a_harness_turn_and_settles_partial_evidence() {
    let (runner_log, _log_guard) = capture_logs();
    let case = "e2e_drills_shutdown_harness";
    let root = dist_dir(&format!("{case}_runner")).unwrap();
    install_holding_claude(&root.join("bin"));
    let rig = RunnerRig::start(
        case,
        RigOptions {
            extra: harness_section(&root),
            ..RigOptions::default()
        },
    )
    .await
    .unwrap();
    let (mut gateway, _upstream) = open_gateway("e2e_drills_shutdown_harness_gateway", |config| {
        with_harness_runner(config, &rig);
    })
    .await;
    bootstrap(gateway.server()).await;
    let profile = register_profile(&gateway).await;
    let session = create_session(&gateway, &profile, &runner_log).await;

    let mut turn = open_stream(
        gateway.port(),
        &format!("/v1/harness/sessions/{session}/turns"),
        gateway.key(),
        &json!({"prompt": "keep working"}),
    )
    .await;
    let seen = read_until(&mut turn, "working on it").await;
    assert!(seen.contains("200"), "the turn was not accepted: {seen}");

    gateway.server.sigterm().unwrap();
    assert!(
        stream_ends(&mut turn, WORST_SHUTDOWN).await,
        "the turn stream was still open after the worst shutdown time"
    );
    let exit = gateway.server.wait_exit(WORST_SHUTDOWN).await.unwrap();
    assert_eq!(exit.code(), Some(0), "{}", gateway.server.output_text());

    assert_eq!(
        partial_settlements(&gateway, false).await,
        1,
        "the interrupted turn is settled once, on partial evidence"
    );
    assert_eq!(partial_reasons(&gateway).await, ["client_disconnected"]);
    let session_row = sqlx::query!(
        r#"SELECT status AS "status!", billed_turns AS "billed_turns!" FROM harness_sessions"#
    )
    .fetch_one(gateway.pool())
    .await
    .unwrap();
    assert_eq!(session_row.billed_turns, 1, "the turn is billed once");
    assert_ne!(
        session_row.status, "running",
        "the session is not left running"
    );
    rig.stop().await;
}

/// An A2A stream (design §3 SIGTERM drain, plan P9 Task 54): the peer agent streams one event and
/// stalls. The signalled server cancels the relay after the drain grace, settles the call as
/// partial evidence, ends the stream of the caller and the peer sees its stream end.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn sigterm_cancels_an_a2a_stream_and_settles_partial_evidence() {
    let peer = StalledSsePeer::start(
        &json!({"jsonrpc": "2.0", "id": 1, "result": {
            "kind": "message", "role": "agent", "messageId": "agent-1",
            "parts": [{"kind": "text", "text": "agent is thinking"}],
        }})
        .to_string(),
    )
    .await
    .unwrap();
    let (mut gateway, _upstream) =
        open_gateway("e2e_drills_shutdown_a2a", with_public_base_url).await;
    bootstrap(gateway.server()).await;
    let (status, body) = admin(
        gateway.server(),
        "/admin/v1/agents",
        &json!({
            "name": "drill-agent",
            "card": {"name": "drill-agent", "url": peer.base_url(), "protocolVersion": "0.3"},
            "card_version": "0.3",
            "backend_kind": "a2a",
            "backend_url": peer.base_url(),
            "price": {"cost_per_query": "0.5"},
        }),
    )
    .await;
    assert_eq!(status, 201, "{body}");
    let agent = serde_json::from_str::<Value>(&body).unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned();
    // A grant records the user who made it (`grants.created_by_user_id` is NOT NULL) and the
    // master key is no user, so the grant is written as the user of the test key and published
    // the way the admin route publishes it.
    let mut tx = gateway.pool().begin().await.unwrap();
    sqlx::query!(
        "INSERT INTO grants (id, agent_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
        to_uuid(Ulid::new()),
        to_uuid(agent.parse::<Ulid>().unwrap()),
        to_uuid(gateway.ids().org),
        to_uuid(gateway.ids().user),
    )
    .execute(&mut *tx)
    .await
    .unwrap();
    publish_config_change(
        &gateway,
        tx,
        &ConfigScope::Org(OrgId::new(gateway.ids().org)),
    )
    .await;

    let mut call = open_stream(
        gateway.port(),
        "/a2a/drill-agent",
        gateway.key(),
        &json!({"jsonrpc": "2.0", "id": 1, "method": "message/stream", "params": {"message": {
            "role": "user", "messageId": "m1",
            "parts": [{"kind": "text", "text": "hello agent"}],
        }}}),
    )
    .await;
    read_until(&mut call, "agent is thinking").await;
    assert_eq!(peer.requests(), 1);

    gateway.server.sigterm().unwrap();
    assert!(
        stream_ends(&mut call, WORST_SHUTDOWN).await,
        "the relayed stream was still open after the worst shutdown time"
    );
    let exit = gateway.server.wait_exit(WORST_SHUTDOWN).await.unwrap();
    assert_eq!(exit.code(), Some(0), "{}", gateway.server.output_text());

    assert_eq!(
        partial_settlements(&gateway, true).await,
        1,
        "the cancelled call is settled once, on partial evidence; the ledger holds {:?}; the gateway wrote:\n{}",
        settlements(&gateway).await,
        gateway.server.output_text()
    );
    assert_eq!(
        open_operations(&gateway).await,
        0,
        "an operation of the call was left open"
    );
    let deadline = Instant::now() + SETTLE_WAIT;
    while peer.ended_streams() == 0 {
        assert!(
            Instant::now() < deadline,
            "the peer never saw its stream end"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// A worker program that records its pid and sleeps, so a parse stays in flight until it is
/// killed. The worker runs with an empty environment, so the path is written into the script.
fn write_hanging_worker(dir: &Path) -> (PathBuf, PathBuf) {
    use std::os::unix::fs::PermissionsExt;
    let (script, pidfile) = (dir.join("hanging-pdf-worker.sh"), dir.join("worker.pid"));
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\necho $$ > '{}'\nexec sleep 300\n",
            pidfile.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    (script, pidfile)
}

/// A store of the test key that ingests are filed into: the ingest checks it before the document
/// is read.
async fn insert_store(gateway: &Gateway) {
    let ids = gateway.ids();
    let group = sqlx::query_scalar!(
        r#"SELECT id AS "id!" FROM model_groups WHERE name = 'chat-main' AND owner_org IS NULL"#
    )
    .fetch_one(gateway.pool())
    .await
    .unwrap();
    sqlx::query!(
        "INSERT INTO managed_resources (id, internal_id, kind, team_id, owner_user_id, key_id, state, placement)
         VALUES ($1, gen_random_uuid(), 'vector_store', $2, $3, $4, 'active', ARRAY[$5]::uuid[])",
        STORE,
        to_uuid(ids.team),
        to_uuid(ids.user),
        to_uuid(ids.key),
        group
    )
    .execute(gateway.pool())
    .await
    .unwrap();
}

/// A RAG ingest (design §8.23.8, plan P9 Task 55): the PDF parse is in flight in the worker and
/// the caller has gone when the server is signalled. The worker is killed and reaped before the
/// server leaves, nothing is stored and no operation stays open.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn sigterm_during_a_rag_pdf_ingest_with_the_client_gone_leaves_no_worker_and_nothing_stored()
{
    let dir = dist_dir("e2e_drills_shutdown_rag_worker").unwrap();
    let (script, pidfile) = write_hanging_worker(&dir);
    let (mut gateway, _upstream) = open_gateway("e2e_drills_shutdown_rag", |config| {
        set(
            config,
            "rag.pdf_worker_path",
            script.to_str().unwrap().into(),
        );
    })
    .await;
    insert_store(&gateway).await;

    let pdf = "%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n";
    let mut client = open_stream(
        gateway.port(),
        "/v1/rag/ingest",
        gateway.key(),
        &json!({
            "ingest_options": {"vector_store": {"vector_store_id": STORE}},
            "file": {
                "filename": "drill.pdf",
                "content_type": "application/pdf",
                "content": base64::Engine::encode(&base64::engine::general_purpose::STANDARD, pdf),
            },
        }),
    )
    .await;
    let deadline = Instant::now() + SETTLE_WAIT;
    let pid = loop {
        if let Some(pid) = std::fs::read_to_string(&pidfile)
            .ok()
            .and_then(|text| text.trim().parse::<u32>().ok())
        {
            break pid;
        }
        if Instant::now() >= deadline {
            let mut head = [0_u8; 2048];
            let read = tokio::time::timeout(Duration::from_millis(200), client.read(&mut head))
                .await
                .ok()
                .and_then(Result::ok)
                .unwrap_or(0);
            panic!(
                "the PDF worker never started; the ingest answered {:?}; the gateway wrote:\n{}",
                String::from_utf8_lossy(&head[..read]),
                gateway.server.output_text()
            );
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    assert!(process_alive(pid), "the worker is not running");
    drop(client);

    exits_cleanly(&mut gateway.server).await;

    assert!(
        !process_alive(pid),
        "the PDF worker {pid} outlived the server"
    );
    assert_eq!(
        open_operations(&gateway).await,
        0,
        "an operation of the ingest was left open"
    );
    let stored = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM managed_resources WHERE kind = 'file'"#
    )
    .fetch_one(gateway.pool())
    .await
    .unwrap();
    assert_eq!(stored, 0, "an abandoned ingest stored a file");
}
