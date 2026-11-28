//! The local backend, the stdio bridge and the instance lifecycle against the real runner and a
//! real stdio MCP process (plan P7 Task 34).

use std::os::unix::fs::PermissionsExt;
use std::time::Duration;

use litellm_domain::ids::InstanceId;
use litellm_domain::mcp::stdio::{EgressTarget, EnvItem, Isolation};
use litellm_domain::sandbox::instance::InstanceState;
use litellm_test_suite::runner_harness::{
    RigOptions, RunnerRig, fixture_spec, instance_key, json_of, process_alive,
};
use serde_json::{Value, json};

async fn started(
    case: &str,
) -> (
    RunnerRig,
    litellm_domain::sandbox::spec::InstanceKey,
    InstanceId,
    String,
) {
    let rig = RunnerRig::start(case, RigOptions::default()).await.unwrap();
    let key = instance_key("shared", 1, 1);
    let id = rig
        .ensure_ok(&fixture_spec(Isolation::Shared, &[], Vec::new()), &key)
        .await;
    let init = rig.initialize(id, &key).await;
    assert_eq!(init.status(), 200);
    let session = init.headers()["mcp-session-id"]
        .to_str()
        .unwrap()
        .to_owned();
    (rig, key, id, session)
}

fn text_of(reply: &Value) -> String {
    reply["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .to_owned()
}

async fn state_of(rig: &RunnerRig, id: InstanceId) -> InstanceState {
    rig.handle
        .as_ref()
        .unwrap()
        .manager()
        .registry()
        .get(id)
        .await
        .unwrap()
        .unwrap()
        .state
}

async fn wait_for_state(rig: &RunnerRig, id: InstanceId, want: InstanceState, secs: u64) -> bool {
    for _ in 0..secs * 10 {
        if state_of(rig, id).await == want {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    false
}

#[tokio::test(flavor = "multi_thread")]
async fn child_environment_is_empty_plus_allowlist() {
    let rig = RunnerRig::start("sbx_env", RigOptions::default())
        .await
        .unwrap();
    let mut spec = fixture_spec(Isolation::Shared, &[], Vec::new());
    spec.env = vec![EnvItem::Literal {
        name: "ALLOWED_FLAG".to_owned(),
        value: "yes".to_owned(),
    }];
    let key = instance_key("shared", 1, 2);
    let id = rig.ensure_ok(&spec, &key).await;
    let init = rig.initialize(id, &key).await;
    let session = init.headers()["mcp-session-id"]
        .to_str()
        .unwrap()
        .to_owned();
    let reply = rig
        .call_tool(id, &key, &session, 2, "dump_env", Value::Null)
        .await;
    let env: serde_json::Map<String, Value> = serde_json::from_str(&text_of(&reply)).unwrap();
    let names: Vec<&str> = env
        .keys()
        .map(String::as_str)
        .filter(|name| !name.starts_with("__CF_"))
        .collect();
    assert_eq!(
        names,
        ["ALLOWED_FLAG"],
        "only the allowlisted variable may exist"
    );
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn argv_is_never_shell_interpreted() {
    let rig = RunnerRig::start("sbx_argv", RigOptions::default())
        .await
        .unwrap();
    let hostile = [
        "; touch dist/pwned",
        "`touch dist/pwned2`",
        "$(touch dist/pwned3)",
    ];
    let spec = fixture_spec(Isolation::Shared, &hostile, Vec::new());
    let key = instance_key("shared", 1, 3);
    let id = rig.ensure_ok(&spec, &key).await;
    let init = rig.initialize(id, &key).await;
    let session = init.headers()["mcp-session-id"]
        .to_str()
        .unwrap()
        .to_owned();
    let reply = rig
        .call_tool(id, &key, &session, 2, "argv", Value::Null)
        .await;
    let argv: Vec<String> = serde_json::from_str(&text_of(&reply)).unwrap();
    assert_eq!(&argv[1..], hostile, "arguments arrive verbatim");
    for marker in ["pwned", "pwned2", "pwned3"] {
        let workdir = std::fs::read_dir(&rig.work_root)
            .unwrap()
            .flatten()
            .next()
            .unwrap()
            .path();
        assert!(!workdir.join("dist").join(marker).exists());
        assert!(
            !litellm_test_suite::workspace_root()
                .join("dist")
                .join(marker)
                .exists()
        );
    }
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn command_outside_allowlist_or_not_installed_is_rejected_at_ensure() {
    let rig = RunnerRig::start("sbx_allowlist", RigOptions::default())
        .await
        .unwrap();
    let mut spec = fixture_spec(Isolation::Shared, &[], Vec::new());
    spec.command = "evilcmd".to_owned();
    let outside = rig.ensure(&spec, &instance_key("shared", 1, 4)).await;
    assert_eq!(outside.status(), 400);
    assert_eq!(json_of(outside).await["error"], "spec_invalid");
    spec.command = "npx".to_owned();
    let missing = rig.ensure(&spec, &instance_key("shared", 1, 5)).await;
    assert_eq!(missing.status(), 400);
    assert_eq!(json_of(missing).await["error"], "unsupported_spec");
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn bridge_roundtrip_initialize_list_call_through_http() {
    let (rig, key, id, session) = started("sbx_bridge_roundtrip").await;
    let notified = rig
        .bridge(
            id,
            &key,
            Some(&session),
            &json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        )
        .await;
    assert_eq!(notified.status(), 202);
    let listed = rig
        .bridge(
            id,
            &key,
            Some(&session),
            &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
        )
        .await;
    let tools = json_of(listed).await;
    assert!(
        tools["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["name"] == "dump_env")
    );
    let echoed = rig
        .call_tool(id, &key, &session, 3, "echo", json!({ "text": "hello" }))
        .await;
    assert_eq!(text_of(&echoed), "hello");
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn bridge_allows_only_one_upstream_session_per_process() {
    let (rig, key, id, session) = started("sbx_bridge_one_session").await;
    let second = rig.initialize(id, &key).await;
    assert_eq!(second.status(), 409);
    let wrong = rig
        .bridge(
            id,
            &key,
            Some("another-session"),
            &json!({ "jsonrpc": "2.0", "id": 9, "method": "tools/list" }),
        )
        .await;
    assert_eq!(wrong.status(), 404);
    let none = rig
        .bridge(
            id,
            &key,
            None,
            &json!({ "jsonrpc": "2.0", "id": 9, "method": "tools/list" }),
        )
        .await;
    assert_eq!(none.status(), 404);
    let still = rig
        .call_tool(id, &key, &session, 10, "echo", json!({ "text": "ok" }))
        .await;
    assert_eq!(text_of(&still), "ok");
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn bridge_refuses_a_token_bound_to_another_instance() {
    let (rig, key, id, session) = started("sbx_bridge_claims").await;
    let other = instance_key("shared", 1, 99);
    let response = rig
        .bridge(
            id,
            &other,
            Some(&session),
            &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
        )
        .await;
    assert_eq!(response.status(), 403);
    let _ = key;
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn sigterm_then_sigkill_kills_grandchildren_via_process_group() {
    let (rig, key, id, session) = started("sbx_group_kill").await;
    let reply = rig
        .call_tool(id, &key, &session, 2, "spawn_child", Value::Null)
        .await;
    let grandchild: u32 = text_of(&reply).parse().unwrap();
    assert!(process_alive(grandchild));
    let deleted = rig
        .http
        .delete(format!("{}/v1/instances/{id}/mcp", rig.base))
        .bearer_auth(rig.fresh_token(rig.org, &key))
        .header("mcp-session-id", &session)
        .send()
        .await
        .unwrap();
    assert_eq!(deleted.status(), 204);
    let mut gone = false;
    for _ in 0..100 {
        if !process_alive(grandchild) {
            gone = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(gone, "the grandchild must die with its process group");
    assert!(wait_for_state(&rig, id, InstanceState::Gone, 10).await);
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn crashed_process_is_marked_failed_and_next_ensure_rebuilds() {
    let (rig, key, id, session) = started("sbx_crash").await;
    let crashed = rig
        .bridge(
            id,
            &key,
            Some(&session),
            &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                     "params": { "name": "crash", "arguments": {} } }),
        )
        .await;
    assert_eq!(
        crashed.status(),
        502,
        "an in-flight call ends with the upstream disconnect"
    );
    assert!(wait_for_state(&rig, id, InstanceState::Failed, 10).await);
    let rebuilt = rig
        .ensure_ok(&fixture_spec(Isolation::Shared, &[], Vec::new()), &key)
        .await;
    assert_ne!(rebuilt, id, "a failed instance is replaced, never revived");
    let init = rig.initialize(rebuilt, &key).await;
    assert_eq!(init.status(), 200);
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn oversized_frame_is_rejected_and_closes_the_session() {
    let rig = RunnerRig::start(
        "sbx_frames",
        RigOptions {
            max_frame_bytes: 64 * 1024,
            ..RigOptions::default()
        },
    )
    .await
    .unwrap();
    let key = instance_key("shared", 1, 6);
    let id = rig
        .ensure_ok(&fixture_spec(Isolation::Shared, &[], Vec::new()), &key)
        .await;
    let init = rig.initialize(id, &key).await;
    let session = init.headers()["mcp-session-id"]
        .to_str()
        .unwrap()
        .to_owned();
    let oversized = rig
        .bridge(
            id,
            &key,
            Some(&session),
            &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                     "params": { "name": "big_output", "arguments": { "bytes": 200_000 } } }),
        )
        .await;
    assert!(
        oversized.status().is_server_error(),
        "a frame over the limit is not delivered"
    );
    assert!(wait_for_state(&rig, id, InstanceState::Gone, 10).await);
    let after = rig
        .bridge(
            id,
            &key,
            Some(&session),
            &json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" }),
        )
        .await;
    assert_eq!(after.status(), 404);

    let key2 = instance_key("shared", 1, 7);
    let id2 = rig
        .ensure_ok(&fixture_spec(Isolation::Shared, &[], Vec::new()), &key2)
        .await;
    let init2 = rig.initialize(id2, &key2).await;
    let session2 = init2.headers()["mcp-session-id"]
        .to_str()
        .unwrap()
        .to_owned();
    let big_request = json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": { "name": "echo", "arguments": { "text": "x".repeat(100_000) } } });
    let refused = rig.bridge(id2, &key2, Some(&session2), &big_request).await;
    assert_eq!(refused.status(), 413);
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn local_backend_refuses_nonempty_egress_unless_explicitly_unenforced() {
    let egress = vec![EgressTarget {
        host: "example.com".to_owned(),
        port: 443,
    }];
    let strict = RunnerRig::start("sbx_egress_strict", RigOptions::default())
        .await
        .unwrap();
    let refused = strict
        .ensure(
            &fixture_spec(Isolation::Shared, &[], egress.clone()),
            &instance_key("shared", 1, 8),
        )
        .await;
    assert_eq!(refused.status(), 400);
    assert_eq!(json_of(refused).await["error"], "unsupported_spec");
    strict.stop().await;

    let lenient = RunnerRig::start(
        "sbx_egress_lenient",
        RigOptions {
            allow_unenforced_egress: true,
            ..RigOptions::default()
        },
    )
    .await
    .unwrap();
    let allowed = lenient
        .ensure(
            &fixture_spec(Isolation::Shared, &[], egress),
            &instance_key("shared", 1, 9),
        )
        .await;
    assert_eq!(allowed.status(), 200);
    lenient.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn working_directory_is_private_and_deleted_on_exit() {
    let (rig, key, id, session) = started("sbx_workdir").await;
    let reply = rig
        .call_tool(id, &key, &session, 2, "cwd", Value::Null)
        .await;
    let cwd = std::path::PathBuf::from(text_of(&reply));
    assert!(cwd.starts_with(std::fs::canonicalize(&rig.work_root).unwrap()));
    assert_eq!(
        std::fs::metadata(&cwd).unwrap().permissions().mode() & 0o777,
        0o700
    );
    let deleted = rig
        .http
        .delete(format!("{}/v1/instances/{id}", rig.base))
        .bearer_auth(rig.fresh_token(rig.org, &key))
        .send()
        .await
        .unwrap();
    assert_eq!(deleted.status(), 204);
    assert!(
        !cwd.exists(),
        "the private directory is removed with the instance"
    );
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn idle_ttl_and_spec_version_change_recycle_the_process_group() {
    let rig = RunnerRig::start("sbx_recycle", RigOptions::default())
        .await
        .unwrap();
    let mut short = fixture_spec(Isolation::Shared, &[], Vec::new());
    short.resources.idle_ttl = Duration::from_secs(1);
    let idle_key = instance_key("shared", 1, 20);
    let idle = rig.ensure_ok(&short, &idle_key).await;
    assert!(
        wait_for_state(&rig, idle, InstanceState::Gone, 15).await,
        "idle instance is recycled"
    );

    let server_key = instance_key("shared", 1, 21);
    let v1 = rig
        .ensure_ok(
            &fixture_spec(Isolation::Shared, &[], Vec::new()),
            &server_key,
        )
        .await;
    let mut v2_spec = fixture_spec(Isolation::Shared, &[], Vec::new());
    v2_spec.version = 2;
    let mut v2_key = server_key.clone();
    v2_key.spec_version = 2;
    let v2 = rig.ensure_ok(&v2_spec, &v2_key).await;
    assert_ne!(v1, v2);
    assert!(
        wait_for_state(&rig, v1, InstanceState::Gone, 10).await,
        "the older spec version is recycled"
    );
    assert_eq!(state_of(&rig, v2).await, InstanceState::Running);
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn reaping_signals_a_live_leader_only_when_its_recorded_start_matches() {
    use litellm_domain::sandbox::egress::EgressPolicy;
    use litellm_sandbox_runner::backend::local::LocalBackend;
    use litellm_sandbox_runner::backend::{ResolvedSpec, SandboxBackend};
    use litellm_sandbox_runner::config::LocalConfig;
    use litellm_test_suite::runner_harness::fixture;

    let dir = litellm_test_suite::dist_dir("sbx_reap_start").unwrap();
    let config = LocalConfig {
        work_root: dir.join("work"),
        command_dirs: vec![
            std::path::Path::new(&fixture())
                .parent()
                .unwrap()
                .to_owned(),
        ],
        helper_path: Some(fixture().into()),
        allow_unenforced_egress: false,
    };
    let owner = LocalBackend::new(&config).unwrap();
    let instance = InstanceId::new(ulid::Ulid::new());
    let spec = ResolvedSpec {
        spec: fixture_spec(Isolation::Shared, &[], Vec::new()),
        egress: EgressPolicy::new(&[], &[]),
    };
    let started = owner.start(instance, &spec, Vec::new()).await.unwrap();
    let pid: u32 = started
        .backend_ref
        .trim_start_matches("local:")
        .split('@')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!(process_alive(pid));

    let restarted = LocalBackend::new(&config).unwrap();
    let forged = format!("local:{pid}@Thu Jan  1 00:00:00 1970");
    let reaped = restarted
        .reap_orphans(&[(instance, forged)], Duration::from_secs(2))
        .await
        .unwrap();
    assert!(reaped.contains(&instance));
    assert!(
        process_alive(pid),
        "a process whose start time differs is not ours and must not be signalled"
    );

    let unrecorded = format!("local:{pid}");
    restarted
        .reap_orphans(&[(instance, unrecorded)], Duration::from_secs(2))
        .await
        .unwrap();
    assert!(
        process_alive(pid),
        "a live leader without a recorded start time is not signalled either"
    );

    restarted
        .reap_orphans(
            &[(instance, started.backend_ref.clone())],
            Duration::from_secs(5),
        )
        .await
        .unwrap();
    let mut gone = false;
    for _ in 0..100 {
        if !process_alive(pid) {
            gone = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(gone, "the recorded start time identifies the group as ours");
}

#[tokio::test(flavor = "multi_thread")]
async fn reaping_kills_a_group_whose_leader_is_already_gone() {
    use litellm_domain::sandbox::egress::EgressPolicy;
    use litellm_sandbox_runner::backend::local::LocalBackend;
    use litellm_sandbox_runner::backend::{ResolvedSpec, SandboxBackend};
    use litellm_sandbox_runner::config::LocalConfig;
    use litellm_test_suite::runner_harness::fixture;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    let dir = litellm_test_suite::dist_dir("sbx_reap_leader_gone").unwrap();
    let config = LocalConfig {
        work_root: dir.join("work"),
        command_dirs: vec![
            std::path::Path::new(&fixture())
                .parent()
                .unwrap()
                .to_owned(),
        ],
        helper_path: Some(fixture().into()),
        allow_unenforced_egress: false,
    };
    let owner = LocalBackend::new(&config).unwrap();
    let instance = InstanceId::new(ulid::Ulid::new());
    let spec = ResolvedSpec {
        spec: fixture_spec(Isolation::Shared, &[], Vec::new()),
        egress: EgressPolicy::new(&[], &[]),
    };
    let mut started = owner.start(instance, &spec, Vec::new()).await.unwrap();
    let leader: u32 = started
        .backend_ref
        .trim_start_matches("local:")
        .split('@')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let call = json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "spawn_child", "arguments": {}}});
    started
        .stdin
        .write_all(format!("{call}\n").as_bytes())
        .await
        .unwrap();
    started.stdin.flush().await.unwrap();
    let mut line = String::new();
    BufReader::new(&mut started.stdout)
        .read_line(&mut line)
        .await
        .unwrap();
    let reply: Value = serde_json::from_str(&line).unwrap();
    let grandchild: u32 = reply["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!(process_alive(grandchild));

    let killed = std::process::Command::new("kill")
        .args(["-KILL", &leader.to_string()])
        .status()
        .unwrap();
    assert!(killed.success());
    let mut leader_gone = false;
    for _ in 0..100 {
        if !process_alive(leader) {
            leader_gone = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(leader_gone);
    assert!(
        process_alive(grandchild),
        "the grandchild outlives its leader"
    );

    let restarted = LocalBackend::new(&config).unwrap();
    restarted
        .reap_orphans(
            &[(instance, started.backend_ref.clone())],
            Duration::from_secs(5),
        )
        .await
        .unwrap();
    let mut gone = false;
    for _ in 0..100 {
        if !process_alive(grandchild) {
            gone = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(
        gone,
        "a live group without its leader is still ours to reap"
    );
}
