//! The runner as a separate process (plan P7 Tasks 33 and 34): the built `sandbox-runner` binary
//! starts from a configuration file, answers mutual TLS health checks, serves an instance to the
//! gateway client, keeps secrets out of its log and stops cleanly on SIGINT.

use std::collections::BTreeMap;
use std::process::Command;
use std::time::Duration;

use litellm_domain::ids::McpStdioSpecId;
use litellm_domain::mcp::stdio::{EnvItem, Isolation};
use litellm_domain::sandbox::wire::WireSpec;
use litellm_ports::sandbox::{BridgeTransport, EnsureRequest, Purpose, SandboxRunner, SpecRef};
use litellm_test_suite::runner_harness::{
    RigOptions, RunnerRig, config_text, fixture_spec, instance_key, process_alive, user_isolation,
};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;

use super::backends::client_for;

pub(super) fn binary() -> std::path::PathBuf {
    let exe = std::env::current_exe().unwrap_or_default();
    exe.parent()
        .and_then(std::path::Path::parent)
        .map(|dir| dir.join("sandbox-runner"))
        .unwrap_or_default()
}

fn free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

struct Reaper(std::process::Child);

impl Drop for Reaper {
    fn drop(&mut self) {
        if self.0.try_wait().is_ok_and(|status| status.is_none())
            && let Err(error) = self.0.kill()
        {
            eprintln!("could not stop the runner binary: {error}");
        }
    }
}

struct Running {
    child: Reaper,
    base: String,
    log: std::path::PathBuf,
}

async fn healthy(rig: &RunnerRig, base: &str) -> bool {
    for _ in 0..200 {
        let answer = rig.http.get(format!("{base}/healthz")).send().await;
        if answer.is_ok_and(|r| r.status() == 200) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    false
}

async fn launch(rig: &RunnerRig) -> Running {
    let binary = binary();
    assert!(
        binary.exists(),
        "build the runner first: cargo build --profile release-fast -p litellm-sandbox-runner --bin sandbox-runner ({})",
        binary.display()
    );
    let port = free_port();
    let text = config_text(
        &RigOptions::default(),
        &rig.dir,
        &rig.db.url(),
        &format!("127.0.0.1:{port}"),
    );
    let config = rig.dir.join("binary-runner.toml");
    std::fs::write(&config, text).unwrap();
    let log = rig.dir.join("binary-runner.log");
    let logfile = std::fs::File::create(&log).unwrap();
    let child = Reaper(
        Command::new(&binary)
            .arg("--config")
            .arg(&config)
            .stdout(logfile.try_clone().unwrap())
            .stderr(logfile)
            .spawn()
            .unwrap(),
    );
    let base = format!("https://127.0.0.1:{port}");
    assert!(
        healthy(rig, &base).await,
        "the runner binary did not come up"
    );
    Running { child, base, log }
}

async fn stop_on_sigint(mut running: Running) {
    let signalled = Command::new("kill")
        .args(["-INT", &running.child.0.id().to_string()])
        .status()
        .unwrap();
    assert!(signalled.success());
    let mut exited = None;
    for _ in 0..150 {
        if let Some(status) = running.child.0.try_wait().unwrap() {
            exited = Some(status);
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(
        exited.is_some_and(|status| status.success()),
        "the runner binary must exit 0 on SIGINT"
    );
}

fn request(
    rig: &RunnerRig,
    key: &litellm_domain::sandbox::spec::InstanceKey,
    sealed: litellm_ports::sandbox::SealedEnvelope,
) -> EnsureRequest {
    EnsureRequest {
        key: key.clone(),
        spec: SpecRef {
            spec_id: McpStdioSpecId::new(Ulid::new()),
            version: 1,
        },
        secrets: sealed,
        org: rig.org,
        purpose: Purpose::ToolCall,
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn runner_binary_serves_health_and_an_instance_over_the_test_ca_and_stops_on_sigint() {
    let rig = RunnerRig::start("sbx_binary", RigOptions::default())
        .await
        .unwrap();
    let running = launch(&rig).await;
    assert!(
        rig.pki
            .client(None)
            .get(format!("{}/healthz", running.base))
            .send()
            .await
            .is_err(),
        "a client without a certificate must be refused"
    );
    let spec = fixture_spec(Isolation::Shared, &[], Vec::new());
    let wire = WireSpec::from_spec(&spec, &BTreeMap::new());
    let client = client_for(&rig, &running.base, wire);
    let key = instance_key("shared", 1, 77);
    let sealed = client.seal(&key, &[]).unwrap();
    let ensured = client.ensure(&request(&rig, &key, sealed)).await.unwrap();
    let listed = client.list_instances(Some(rig.org)).await.unwrap();
    assert!(listed.iter().any(|i| i.instance_id == ensured.instance_id));
    stop_on_sigint(running).await;
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn runner_binary_log_never_contains_a_sealed_secret_or_its_envelope() {
    let rig = RunnerRig::start("sbx_binary_log", RigOptions::default())
        .await
        .unwrap();
    let running = launch(&rig).await;
    let mut spec = fixture_spec(Isolation::PerUser, &[], Vec::new());
    spec.env = vec![EnvItem::Variable {
        name: "USER_SECRET".to_owned(),
        variable: "tok".to_owned(),
    }];
    let wire = WireSpec::from_spec(
        &spec,
        &BTreeMap::from([(
            "tok".to_owned(),
            litellm_domain::mcp::variable::VarScope::User,
        )]),
    );
    let client = client_for(&rig, &running.base, wire);
    let key = instance_key(&user_isolation(), 1, 78);
    let plaintext = "binary-log-secret-4f1c";
    let sealed = client
        .seal(
            &key,
            &[("USER_SECRET".to_owned(), SecretValue::new(plaintext))],
        )
        .unwrap();
    let envelope = String::from_utf8_lossy(&sealed.0).into_owned();
    let ensured = client.ensure(&request(&rig, &key, sealed)).await.unwrap();
    let initialize = json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}});
    let session = client
        .post(
            &ensured.instance_id,
            None,
            initialize.to_string().into_bytes(),
        )
        .await
        .unwrap()
        .session
        .unwrap();
    let dump = json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "dump_env", "arguments": {}}});
    let reply = client
        .post(
            &ensured.instance_id,
            Some(&session),
            dump.to_string().into_bytes(),
        )
        .await
        .unwrap();
    let answer: Value = serde_json::from_slice(&reply.body).unwrap();
    assert!(
        answer.to_string().contains(plaintext),
        "the process env must have received the secret for this test to mean anything"
    );
    let log = running.log.clone();
    stop_on_sigint(running).await;
    let text = std::fs::read_to_string(&log).unwrap();
    assert!(text.contains("sandbox runner listening"));
    assert!(!text.contains(plaintext));
    assert!(!text.contains(&envelope));
    rig.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn runner_restart_reconciles_and_reaps_orphans() {
    let rig = RunnerRig::start("sbx_binary_restart", RigOptions::default())
        .await
        .unwrap();
    let mut first = launch(&rig).await;
    let spec = fixture_spec(Isolation::Shared, &[], Vec::new());
    let wire = WireSpec::from_spec(&spec, &BTreeMap::new());
    let client = client_for(&rig, &first.base, wire);
    let key = instance_key("shared", 1, 79);
    let sealed = client.seal(&key, &[]).unwrap();
    let ensured = client.ensure(&request(&rig, &key, sealed)).await.unwrap();
    let initialize = json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}});
    let session = client
        .post(
            &ensured.instance_id,
            None,
            initialize.to_string().into_bytes(),
        )
        .await
        .unwrap()
        .session
        .unwrap();
    let spawn = json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "spawn_child", "arguments": {}}});
    let reply = client
        .post(
            &ensured.instance_id,
            Some(&session),
            spawn.to_string().into_bytes(),
        )
        .await
        .unwrap();
    let answer: Value = serde_json::from_slice(&reply.body).unwrap();
    let pid: u32 = answer["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!(process_alive(pid));

    let killed = Command::new("kill")
        .args(["-KILL", &first.child.0.id().to_string()])
        .status()
        .unwrap();
    assert!(killed.success());
    first.child.0.wait().unwrap();
    assert!(
        process_alive(pid),
        "a killed runner leaves the grandchild of its instance behind"
    );

    let second = launch(&rig).await;
    let mut reaped = false;
    for _ in 0..300 {
        if !process_alive(pid) {
            reaped = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(reaped, "the restarted runner must reap the orphan");
    stop_on_sigint(second).await;
    rig.stop().await;
}
