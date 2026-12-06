//! The runner's harness workloads (plan P9 Task 23): CLI harness adapters, the turn engine,
//! approvals, workspace diff, session volumes and the RPC routes, against a scripted stand-in for
//! the CLIs (`fake_harness_cli`). What the real CLIs print is covered by the live cases.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use litellm_domain::ids::OrgId;
use litellm_domain::mcp::stdio::Resources;
use litellm_domain::sandbox::harness_wire::{
    FileChangeKind, HarnessCreateBody, HarnessEventWire, HarnessSessionReply, HarnessTurnBody,
    StopReason, TURN_LIMITS_REFUSED,
};
use litellm_domain::sandbox::wire::WireResources;
use litellm_sandbox_runner::harness::events::Decision;
use litellm_sandbox_runner::harness::session::HarnessSessions;
use litellm_sandbox_runner::harness::workspace;
use litellm_sandbox_runner::harness::{HarnessConfig, HarnessError};
use litellm_test_suite::dist_dir;
use litellm_test_suite::runner_harness::{capture_logs, fixture, process_alive};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;

pub(super) const TOKEN: &str = "cb-token-7d41e9a2c5";
pub(super) const ORIGIN: &str = "http://127.0.0.1:1";

pub(super) struct Rig {
    pub dir: PathBuf,
    pub bin: PathBuf,
    pub cfg: HarnessConfig,
    pub sessions: HarnessSessions,
    pub org: OrgId,
}

pub(super) fn max_resources() -> Resources {
    Resources {
        cpu_millis: 4000,
        memory_mib: 2048,
        pids: 8192,
        tmp_disk_mib: 1024,
        max_lifetime: Duration::from_secs(3600),
        idle_ttl: Duration::from_secs(3600),
    }
}

pub(super) fn config(dir: &Path, bin: &Path, origin: &str) -> HarnessConfig {
    HarnessConfig {
        session_root: dir.join("sessions"),
        bin_dirs: vec![bin.to_path_buf()],
        helper_path: Some(PathBuf::from(fixture())),
        callback_origins: vec![origin.to_owned()],
        allow_unenforced_egress: true,
        allow_plain_http: true,
        session_ttl_secs: 3600,
        max_sessions: 16,
        max_line_bytes: 4 * 1024 * 1024,
        approval_timeout_secs: 30,
        kill_grace_secs: 5,
    }
}

pub(super) fn install(bin: &Path, name: &str, script: &Value) {
    litellm_test_suite::runner_harness::install_fake_cli(bin, name, script);
}

pub(super) fn script(bin: &Path, name: &str, script: &Value) {
    std::fs::write(bin.join(format!("{name}.script.json")), script.to_string()).unwrap();
    std::fs::remove_file(bin.join(format!("{name}.count"))).ok();
}

impl Rig {
    pub fn start(case: &str, names: &[&str]) -> Rig {
        Rig::with(case, names, |_| {})
    }

    pub fn with(case: &str, names: &[&str], tweak: impl FnOnce(&mut HarnessConfig)) -> Rig {
        let dir = dist_dir(case).unwrap();
        let bin = dir.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        for name in names {
            install(&bin, name, &json!({"turns": [{}]}));
        }
        let mut cfg = config(&dir, &bin, ORIGIN);
        tweak(&mut cfg);
        let sessions = HarnessSessions::new(cfg.clone(), max_resources()).unwrap();
        Rig {
            dir,
            bin,
            cfg,
            sessions,
            org: OrgId::new(Ulid::new()),
        }
    }

    pub fn body(&self, id: Ulid, harness: &str, permissions: &str) -> HarnessCreateBody {
        HarnessCreateBody {
            session_id: id.to_string(),
            org: self.org,
            harness: harness.to_owned(),
            model: "group-a".to_owned(),
            permissions: permissions.to_owned(),
            instructions: None,
            disable_tools: Vec::new(),
            max_turns: None,
            max_turn_seconds: 30,
            resources: WireResources {
                cpu_millis: 1000,
                memory_mib: 1024,
                pids: 2048,
                tmp_disk_mib: 512,
                max_lifetime_secs: 600,
                idle_ttl_secs: 600,
            },
            egress: Vec::new(),
            callback_base_url: format!("{ORIGIN}/harness"),
            resume: false,
            secrets: String::new(),
        }
    }

    pub async fn create(
        &self,
        id: Ulid,
        harness: &str,
        permissions: &str,
    ) -> Result<HarnessSessionReply, HarnessError> {
        self.sessions
            .create(
                &self.body(id, harness, permissions),
                SecretValue::new(TOKEN),
            )
            .await
    }

    pub async fn run(&self, id: Ulid, prompt: &str) -> Vec<HarnessEventWire> {
        self.run_with(id, prompt, None, None).await
    }

    pub async fn run_with(
        &self,
        id: Ulid,
        prompt: &str,
        timeout_secs: Option<u32>,
        max_turns: Option<u32>,
    ) -> Vec<HarnessEventWire> {
        let body = HarnessTurnBody {
            prompt: prompt.to_owned(),
            max_turns,
            timeout_secs,
        };
        let stream = self
            .sessions
            .start_turn(self.org, id, &body)
            .await
            .unwrap()
            .into_stream();
        stream.collect().await
    }

    pub fn record(&self, name: &str, n: usize) -> Value {
        let path = self.dir.join(format!("rec-{name}-{n}.json"));
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    }

    pub fn rec_pattern(&self, name: &str) -> String {
        self.dir
            .join(format!("rec-{name}-{{n}}.json"))
            .display()
            .to_string()
    }

    pub fn volume(&self, id: Ulid) -> PathBuf {
        self.cfg.session_root.join(id.to_string())
    }
}

pub(super) struct Finished {
    pub stop: StopReason,
    pub text: String,
    pub native: Option<String>,
    pub elapsed_ms: u64,
}

pub(super) fn finished(events: &[HarnessEventWire]) -> Finished {
    match events.last() {
        Some(HarnessEventWire::Done {
            stop_reason,
            text,
            native_session_id,
            elapsed_ms,
        }) => Finished {
            stop: *stop_reason,
            text: text.clone(),
            native: native_session_id.clone(),
            elapsed_ms: *elapsed_ms,
        },
        other => panic!("a turn must end with Done, got {other:?}"),
    }
}

fn claude_turn(record: &str, text: &str) -> Value {
    json!({
        "record": record,
        "lines": [
            {"type": "system", "subtype": "init", "session_id": "sess-1"},
            {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}},
            {"type": "result", "is_error": false, "result": text, "session_id": "sess-1"},
        ],
    })
}

fn env_of(record: &Value) -> Vec<(String, String)> {
    record["env"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_owned()))
        .collect()
}

fn argv_of(record: &Value) -> Vec<String> {
    record["argv"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_owned())
        .collect()
}

fn allowed_env(harness: &str) -> (Vec<&'static str>, &'static str) {
    let mut keys = vec!["PATH", "HOME", "TMPDIR"];
    let token_var = match harness {
        "claude" => {
            keys.extend([
                "DISABLE_TELEMETRY",
                "DISABLE_ERROR_REPORTING",
                "DISABLE_AUTOUPDATER",
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
                "ANTHROPIC_BASE_URL",
                "ANTHROPIC_API_KEY",
                "CLAUDE_CONFIG_DIR",
                "ANTHROPIC_AUTH_TOKEN",
                "ANTHROPIC_MODEL",
                "ANTHROPIC_SMALL_FAST_MODEL",
            ]);
            "ANTHROPIC_AUTH_TOKEN"
        }
        "codex" => {
            keys.extend(["CODEX_HOME", "LITELLM_HARNESS_TOKEN"]);
            "LITELLM_HARNESS_TOKEN"
        }
        "opencode" => {
            keys.extend([
                "OPENCODE_DISABLE_AUTOUPDATE",
                "OPENCODE_DISABLE_MODELS_FETCH",
                "OPENCODE_DISABLE_LSP_DOWNLOAD",
                "OPENCODE_DISABLE_SHARE",
                "OPENCODE_DISABLE_DEFAULT_PLUGINS",
                "OPENCODE_DISABLE_CLAUDE_CODE",
                "OPENCODE_DISABLE_EXTERNAL_SKILLS",
                "OPENCODE_CONFIG",
                "OPENCODE_CONFIG_DIR",
                "OPENCODE_PERMISSION",
                "OPENCODE_AUTH_CONTENT",
                "XDG_CONFIG_HOME",
                "XDG_DATA_HOME",
                "XDG_STATE_HOME",
                "XDG_CACHE_HOME",
                "OPENCODE_CONFIG_CONTENT",
                "LITELLM_HARNESS_TOKEN",
            ]);
            "LITELLM_HARNESS_TOKEN"
        }
        _ => {
            keys.extend([
                "PI_OFFLINE",
                "PI_SKIP_VERSION_CHECK",
                "PI_TELEMETRY",
                "PI_CODING_AGENT_DIR",
                "LITELLM_HARNESS_TOKEN",
            ]);
            "LITELLM_HARNESS_TOKEN"
        }
    };
    (keys, token_var)
}

const CLIS: [(&str, &str); 4] = [
    ("claude", "claude_code"),
    ("codex", "codex"),
    ("opencode", "opencode"),
    ("pi", "pi"),
];

#[tokio::test]
async fn child_env_has_no_gateway_cloud_or_host_credentials_and_only_the_callback_token() {
    let rig = Rig::start("harness_env", &["claude", "codex", "opencode", "pi"]);
    for (binary, harness) in CLIS {
        script(
            &rig.bin,
            binary,
            &json!({"turns": [{"record": rig.rec_pattern(binary), "lines": []}]}),
        );
        let id = Ulid::new();
        rig.create(id, harness, "full").await.unwrap();
        rig.run(id, "hello").await;
        let record = rig.record(binary, 0);
        let (allowed, token_var) = allowed_env(binary);
        let env = env_of(&record);
        for (key, _) in &env {
            assert!(
                key.starts_with("__") || allowed.contains(&key.as_str()),
                "{binary}: unexpected variable {key}"
            );
        }
        for key in &allowed {
            assert!(env.iter().any(|(k, _)| k == key), "{binary}: missing {key}");
        }
        let holders: Vec<&str> = env
            .iter()
            .filter(|(_, v)| v.contains(TOKEN))
            .map(|(k, _)| k.as_str())
            .collect();
        assert_eq!(holders, vec![token_var], "{binary}");
        for (key, _) in &env {
            for prefix in [
                "OPENAI_",
                "AWS_",
                "GOOGLE_",
                "AZURE_",
                "GITHUB_",
                "LITELLM_MASTER",
            ] {
                assert!(!key.starts_with(prefix), "{binary}: {key}");
            }
        }
        assert_eq!(record["stdin"], "hello");
        let cwd = record["cwd"].as_str().unwrap();
        assert!(cwd.ends_with(&format!("{id}/workspace")), "{cwd}");
        assert!(Path::new(cwd).starts_with(std::fs::canonicalize(&rig.dir).unwrap()));
    }
}

fn scan_for(root: &Path, needle: &str, hits: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(root).unwrap().flatten() {
        let path = entry.path();
        let meta = std::fs::symlink_metadata(&path).unwrap();
        if meta.is_dir() {
            scan_for(&path, needle, hits);
        } else if meta.is_file()
            && std::fs::read(&path)
                .unwrap()
                .windows(needle.len())
                .any(|w| w == needle.as_bytes())
        {
            hits.push(path);
        }
    }
}

#[tokio::test]
async fn callback_token_is_absent_from_argv_logs_and_workspace() {
    let (logs, _guard) = capture_logs();
    let rig = Rig::start("harness_token_scan", &["claude", "codex", "opencode", "pi"]);
    for (binary, harness) in CLIS {
        let mut turn = claude_turn(&rig.rec_pattern(binary), "done");
        turn["write_files"] = json!([["notes/out.txt", "result"]]);
        script(&rig.bin, binary, &json!({"turns": [turn]}));
        let id = Ulid::new();
        let reply = rig.create(id, harness, "full").await.unwrap();
        let events = rig.run(id, "write something").await;
        let record = rig.record(binary, 0);
        assert!(
            !argv_of(&record).iter().any(|a| a.contains(TOKEN)),
            "{binary}"
        );
        let mut hits = Vec::new();
        scan_for(&rig.volume(id), TOKEN, &mut hits);
        assert!(hits.is_empty(), "{binary}: {hits:?}");
        assert!(!serde_json::to_string(&events).unwrap().contains(TOKEN));
        assert!(!serde_json::to_string(&reply).unwrap().contains(TOKEN));
        let again = rig.sessions.get(rig.org, id).unwrap();
        assert!(!serde_json::to_string(&again).unwrap().contains(TOKEN));
        assert!(
            events.iter().any(|e| matches!(
                e,
                HarnessEventWire::FileChange { path, kind: FileChangeKind::Created, .. }
                    if path == "notes/out.txt"
            )),
            "{binary}"
        );
    }
    assert!(!logs.text().contains(TOKEN), "{}", logs.text());
    assert!(logs.text().contains("harness session ready"));
}

enum Stop {
    Interrupt,
    Timeout,
}

async fn stubborn_turn(rig: &Rig, how: Stop) -> (Finished, Duration, u32) {
    let pidfile = rig.dir.join(format!("stubborn-{}.pid", Ulid::new()));
    script(
        &rig.bin,
        "claude",
        &json!({"turns": [{"spawn_stubborn": pidfile.display().to_string(), "hold_ms": 300_000}]}),
    );
    let id = Ulid::new();
    rig.create(id, "claude_code", "full").await.unwrap();
    let timeout = matches!(how, Stop::Timeout).then_some(1);
    let body = HarnessTurnBody {
        prompt: "go".to_owned(),
        max_turns: None,
        timeout_secs: timeout,
    };
    let started = Instant::now();
    let stream = rig
        .sessions
        .start_turn(rig.org, id, &body)
        .await
        .unwrap()
        .into_stream();
    let collected = tokio::spawn(async move { stream.collect::<Vec<_>>().await });
    let mut pid = None;
    for _ in 0..200 {
        if let Ok(text) = std::fs::read_to_string(&pidfile)
            && let Ok(parsed) = text.trim().parse::<u32>()
        {
            pid = Some(parsed);
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let pid = pid.expect("the stubborn child must start");
    assert!(process_alive(pid));
    if matches!(how, Stop::Interrupt) {
        rig.sessions.interrupt(rig.org, id).unwrap();
    }
    let events = collected.await.unwrap();
    let elapsed = started.elapsed();
    for _ in 0..60 {
        if !process_alive(pid) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(!process_alive(pid), "the process group left an orphan");
    (finished(&events), elapsed, pid)
}

#[tokio::test]
async fn sigterm_then_sigkill_after_5s_leaves_no_orphan_process_group() {
    let rig = Rig::start("harness_kill", &["claude"]);
    let (done, elapsed, _) = stubborn_turn(&rig, Stop::Interrupt).await;
    assert_eq!(done.stop, StopReason::Cancelled);
    assert!(elapsed >= Duration::from_millis(4500), "{elapsed:?}");
    assert!(elapsed < Duration::from_secs(20), "{elapsed:?}");
    let (done, elapsed, _) = stubborn_turn(&rig, Stop::Timeout).await;
    assert_eq!(done.stop, StopReason::Timeout);
    assert!(elapsed >= Duration::from_millis(5500), "{elapsed:?}");
    assert!(elapsed < Duration::from_secs(20), "{elapsed:?}");
}

fn approval_script(rig: &Rig) -> Value {
    json!({"turns": [{
        "stdin": "line",
        "record": rig.rec_pattern("litellm-deepagents"),
        "approval_request": {"id": "r1", "tool": "bash", "input": {"command": "ls"}},
        "lines_after": [json!({"type": "result", "text": "finished"}).to_string()],
    }]})
}

async fn approval_run(rig: &Rig, answer: Option<(bool, &str)>) -> (Vec<HarnessEventWire>, Value) {
    script(&rig.bin, "litellm-deepagents", &approval_script(rig));
    let id = Ulid::new();
    rig.create(id, "deepagents", "ask").await.unwrap();
    let body = HarnessTurnBody {
        prompt: "do it".to_owned(),
        max_turns: None,
        timeout_secs: None,
    };
    let mut stream = Box::pin(
        rig.sessions
            .start_turn(rig.org, id, &body)
            .await
            .unwrap()
            .into_stream(),
    );
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        if let (HarnessEventWire::Approval { approval_id, .. }, Some((allow, reason))) =
            (&event, answer)
        {
            let delivered = rig
                .sessions
                .answer(
                    rig.org,
                    id,
                    approval_id,
                    Decision {
                        allow,
                        reason: reason.to_owned(),
                    },
                )
                .unwrap();
            assert!(delivered);
        }
        events.push(event);
    }
    assert!(
        !rig.sessions
            .answer(rig.org, id, "no-such-approval", Decision::deny("late"))
            .unwrap()
    );
    (events, rig.record("litellm-deepagents", 0))
}

#[tokio::test]
async fn approval_callback_error_and_no_answer_are_denials() {
    let rig = Rig::with("harness_approval", &["litellm-deepagents"], |cfg| {
        cfg.approval_timeout_secs = 1;
    });
    let started = Instant::now();
    let (events, record) = approval_run(&rig, None).await;
    assert!(started.elapsed() < Duration::from_secs(10));
    assert!(events.iter().any(|e| matches!(
        e,
        HarnessEventWire::Approval { tool, input, .. } if tool == "bash" && input["command"] == "ls"
    )));
    assert_eq!(record["approval_response"]["id"], "r1");
    assert_eq!(record["approval_response"]["allow"], false);
    assert!(
        record["approval_response"]["reason"]
            .as_str()
            .unwrap()
            .contains("not answered")
    );
    assert_eq!(finished(&events).stop, StopReason::Done);
    assert_eq!(finished(&events).text, "finished");

    let (_, record) = approval_run(&rig, Some((true, "go ahead"))).await;
    assert_eq!(record["approval_response"]["allow"], true);
    assert_eq!(record["approval_response"]["reason"], "go ahead");

    let (_, record) = approval_run(&rig, Some((false, "not this one"))).await;
    assert_eq!(record["approval_response"]["allow"], false);
    assert_eq!(record["approval_response"]["reason"], "not this one");
}

#[tokio::test]
async fn approval_is_denied_when_the_turn_is_interrupted_before_the_answer() {
    let rig = Rig::start("harness_approval_interrupt", &["litellm-deepagents"]);
    script(&rig.bin, "litellm-deepagents", &approval_script(&rig));
    let id = Ulid::new();
    rig.create(id, "deepagents", "ask").await.unwrap();
    let body = HarnessTurnBody {
        prompt: "do it".to_owned(),
        max_turns: None,
        timeout_secs: None,
    };
    let mut stream = Box::pin(
        rig.sessions
            .start_turn(rig.org, id, &body)
            .await
            .unwrap()
            .into_stream(),
    );
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        if matches!(event, HarnessEventWire::Approval { .. }) {
            rig.sessions.interrupt(rig.org, id).unwrap();
        }
        events.push(event);
    }
    assert_eq!(finished(&events).stop, StopReason::Cancelled);
}

fn tool_use(id: &str) -> Value {
    json!({"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": id, "name": "Bash", "input": {"command": "ls"}}
    ]}})
}

#[tokio::test]
async fn stop_reasons_map_as_the_reference() {
    let rig = Rig::start("harness_stop", &["claude"]);
    let new_session = || async {
        let id = Ulid::new();
        rig.create(id, "claude_code", "full").await.unwrap();
        id
    };

    script(
        &rig.bin,
        "claude",
        &json!({"turns": [claude_turn(&rig.rec_pattern("claude"), "all good")]}),
    );
    let id = new_session().await;
    let done = finished(&rig.run(id, "go").await);
    assert_eq!(done.stop, StopReason::Done);
    assert_eq!(done.text, "all good");
    assert_eq!(done.native.as_deref(), Some("sess-1"));

    script(
        &rig.bin,
        "claude",
        &json!({"turns": [{"lines": [tool_use("t1"), tool_use("t2"), tool_use("t3")], "hold_ms": 20_000}]}),
    );
    let id = new_session().await;
    let events = rig.run_with(id, "go", None, Some(1)).await;
    let calls: Vec<&HarnessEventWire> = events
        .iter()
        .filter(|e| matches!(e, HarnessEventWire::ToolCall { .. }))
        .collect();
    assert_eq!(calls.len(), 1);
    assert!(matches!(
        calls[0],
        HarnessEventWire::ToolCall { name, native_name, builtin: true, .. }
            if name == "bash" && native_name == "Bash"
    ));
    assert_eq!(finished(&events).stop, StopReason::MaxTurns);

    script(&rig.bin, "claude", &json!({"turns": [{"hold_ms": 60_000}]}));
    let id = new_session().await;
    let started = Instant::now();
    let done = finished(&rig.run_with(id, "go", Some(1), None).await);
    assert_eq!(done.stop, StopReason::Timeout);
    assert!(started.elapsed() >= Duration::from_secs(1));
    assert!(started.elapsed() < Duration::from_secs(12));

    let id = new_session().await;
    let stream = rig
        .sessions
        .start_turn(
            rig.org,
            id,
            &HarnessTurnBody {
                prompt: "go".to_owned(),
                max_turns: None,
                timeout_secs: None,
            },
        )
        .await
        .unwrap()
        .into_stream();
    let collected = tokio::spawn(async move { stream.collect::<Vec<_>>().await });
    tokio::time::sleep(Duration::from_millis(600)).await;
    rig.sessions.interrupt(rig.org, id).unwrap();
    assert_eq!(
        finished(&collected.await.unwrap()).stop,
        StopReason::Cancelled
    );
    assert_eq!(rig.sessions.get(rig.org, id).unwrap().state, "idle");

    script(&rig.bin, "claude", &json!({"turns": [{"exit": 3}]}));
    let id = new_session().await;
    let done = finished(&rig.run(id, "go").await);
    assert_eq!(done.stop, StopReason::RuntimeError);
    assert!(done.text.contains("exited with code 3"), "{}", done.text);
}

fn small_dir(case: &str) -> PathBuf {
    dist_dir(case).unwrap()
}

fn write(dir: &Path, relative: &str, data: &[u8]) {
    let path = dir.join(relative);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, data).unwrap();
}

#[test]
fn workspace_diff_skips_git_node_modules_over_50mib_and_caps_the_diff_at_256kib() {
    let dir = small_dir("harness_snapshot");
    write(&dir, "a.txt", b"one\ntwo\n");
    write(&dir, "sub/keep.txt", b"keep\n");
    write(&dir, ".git/config", b"x");
    write(&dir, "node_modules/x.js", b"x");
    write(&dir, "deep/venv/y", b"keep-deeper-venv");
    write(&dir, "venv/y", b"x");
    write(&dir, ".venv/y", b"x");
    write(&dir, "__pycache__/z.pyc", b"x");
    write(&dir, ".mypy_cache/m", b"x");
    write(&dir, ".pytest_cache/p", b"x");
    write(&dir, ".ruff_cache/r", b"x");
    let over = std::fs::File::create(dir.join("over.bin")).unwrap();
    over.set_len(workspace::MAX_FILE_BYTES + 1).unwrap();
    let exact = std::fs::File::create(dir.join("exact.bin")).unwrap();
    exact.set_len(workspace::MAX_FILE_BYTES).unwrap();
    std::os::unix::fs::symlink(dir.join("a.txt"), dir.join("link")).unwrap();
    let snapshot = workspace::snapshot(&dir).unwrap();
    let names: Vec<&str> = snapshot.keys().map(String::as_str).collect();
    assert_eq!(names, vec!["a.txt", "exact.bin", "sub/keep.txt"]);

    let work = small_dir("harness_diff");
    write(&work, "a.txt", b"one\ntwo\n");
    write(&work, "sub/keep.txt", b"keep\n");
    write(&work, "big.txt", &vec![b'a'; workspace::MAX_DIFF_BYTES + 1]);
    write(&work, "edge.txt", &vec![b'e'; workspace::MAX_DIFF_BYTES]);
    write(&work, "bin.dat", b"a\0b");
    write(&work, "same.txt", b"same\n");
    write(&work, "nonl.txt", b"a");
    let before = workspace::snapshot(&work).unwrap();
    let contents = workspace::capture_text_contents(&work, &before);
    assert!(contents.contains_key("a.txt") && contents.contains_key("edge.txt"));
    assert!(!contents.contains_key("big.txt") && !contents.contains_key("bin.dat"));
    write(&work, "a.txt", b"one\nTWO\nthree\n");
    write(&work, "new.txt", b"n1\nn2\n");
    std::fs::remove_file(work.join("sub/keep.txt")).unwrap();
    write(&work, "big.txt", &vec![b'b'; workspace::MAX_DIFF_BYTES + 1]);
    write(&work, "edge.txt", &vec![b'f'; workspace::MAX_DIFF_BYTES]);
    write(&work, "bin.dat", b"a\0c");
    write(&work, "nonl.txt", b"b");
    write(&work, "created-bin.dat", b"x\0y");
    let after = workspace::snapshot(&work).unwrap();
    let changes = workspace::file_changes(&work, &before, &after, &contents);
    let find = |name: &str| {
        changes
            .iter()
            .find_map(|c| match c {
                HarnessEventWire::FileChange { path, kind, diff } if path == name => {
                    Some((*kind, diff.clone()))
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("no change for {name}"))
    };
    let paths: Vec<&str> = changes
        .iter()
        .map(|c| match c {
            HarnessEventWire::FileChange { path, .. } => path.as_str(),
            _ => "",
        })
        .collect();
    let mut sorted = paths.clone();
    sorted.sort_unstable();
    assert_eq!(paths, sorted);
    assert!(!paths.contains(&"same.txt"));
    assert_eq!(
        find("a.txt"),
        (
            FileChangeKind::Modified,
            Some(
                "--- a/a.txt\n+++ b/a.txt\n@@ -1,2 +1,3 @@\n one\n-two\n+TWO\n+three\n".to_owned()
            )
        )
    );
    assert_eq!(
        find("new.txt"),
        (
            FileChangeKind::Created,
            Some("--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1,2 @@\n+n1\n+n2\n".to_owned())
        )
    );
    assert_eq!(
        find("sub/keep.txt"),
        (
            FileChangeKind::Deleted,
            Some("--- a/sub/keep.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-keep\n".to_owned())
        )
    );
    assert_eq!(find("big.txt"), (FileChangeKind::Modified, None));
    assert_eq!(find("bin.dat"), (FileChangeKind::Modified, None));
    assert_eq!(find("created-bin.dat"), (FileChangeKind::Created, None));
    let (kind, diff) = find("edge.txt");
    assert_eq!(kind, FileChangeKind::Modified);
    assert!(diff.is_some());
    assert_eq!(
        find("nonl.txt").1.unwrap(),
        "--- a/nonl.txt\n+++ b/nonl.txt\n@@ -1 +1 @@\n-a\n\\ No newline at end of file\n+b\n\\ No newline at end of file\n"
    );
}

#[tokio::test]
async fn jsonl_line_over_the_cap_is_a_runtime_error_not_an_oom() {
    let rig = Rig::with("harness_oversize", &["claude"], |cfg| {
        cfg.max_line_bytes = 64 * 1024;
    });
    script(
        &rig.bin,
        "claude",
        &json!({"turns": [{"oversize": 8 * 1024 * 1024, "hold_ms": 30_000}]}),
    );
    let id = Ulid::new();
    rig.create(id, "claude_code", "full").await.unwrap();
    let started = Instant::now();
    let done = finished(&rig.run(id, "go").await);
    assert_eq!(done.stop, StopReason::RuntimeError);
    assert!(done.text.contains("exceeded 65536 bytes"), "{}", done.text);
    assert!(started.elapsed() < Duration::from_secs(15));
}

#[tokio::test]
async fn max_turn_seconds_is_enforced() {
    let rig = Rig::start("harness_max_turn", &["claude"]);
    script(&rig.bin, "claude", &json!({"turns": [{"hold_ms": 60_000}]}));
    let mut body = rig.body(Ulid::new(), "claude_code", "full");
    body.max_turn_seconds = 1;
    let id: Ulid = body.session_id.parse().unwrap();
    rig.sessions
        .create(&body, SecretValue::new(TOKEN))
        .await
        .unwrap();
    let done = finished(&rig.run_with(id, "go", None, None).await);
    assert_eq!(done.stop, StopReason::Timeout);
    assert!(
        done.elapsed_ms >= 1000 && done.elapsed_ms < 10_000,
        "{}",
        done.elapsed_ms
    );
}

fn turn_body(timeout_secs: Option<u32>, max_turns: Option<u32>) -> HarnessTurnBody {
    HarnessTurnBody {
        prompt: "go".to_owned(),
        max_turns,
        timeout_secs,
    }
}

#[tokio::test]
async fn harness_turn_timeout_above_max_turn_seconds_is_refused_and_starts_no_turn() {
    let rig = Rig::start("harness_turn_timeout_cap", &["claude"]);
    let id = Ulid::new();
    rig.create(id, "claude_code", "full").await.unwrap();

    let refused = rig
        .sessions
        .start_turn(rig.org, id, &turn_body(Some(31), None))
        .await
        .err();

    assert_eq!(refused, Some(HarnessError::Invalid(TURN_LIMITS_REFUSED)));
    let reply = rig.sessions.get(rig.org, id).unwrap();
    assert_eq!((reply.state.as_str(), reply.turns), ("ready", 0));
    script(
        &rig.bin,
        "claude",
        &json!({"turns": [claude_turn(&rig.rec_pattern("claude"), "at the cap")]}),
    );
    let done = finished(&rig.run_with(id, "go", Some(30), None).await);
    assert_eq!(done.stop, StopReason::Done);
}

#[tokio::test]
async fn harness_turn_max_turns_above_the_session_cap_is_refused_and_starts_no_turn() {
    let rig = Rig::start("harness_turn_max_turns_cap", &["claude"]);
    let mut body = rig.body(Ulid::new(), "claude_code", "full");
    body.max_turns = Some(3);
    let id: Ulid = body.session_id.parse().unwrap();
    rig.sessions
        .create(&body, SecretValue::new(TOKEN))
        .await
        .unwrap();

    let refused = rig
        .sessions
        .start_turn(rig.org, id, &turn_body(None, Some(4)))
        .await
        .err();

    assert_eq!(refused, Some(HarnessError::Invalid(TURN_LIMITS_REFUSED)));
    let reply = rig.sessions.get(rig.org, id).unwrap();
    assert_eq!((reply.state.as_str(), reply.turns), ("ready", 0));
    script(
        &rig.bin,
        "claude",
        &json!({"turns": [claude_turn(&rig.rec_pattern("claude"), "at the cap")]}),
    );
    let done = finished(&rig.run_with(id, "go", None, Some(3)).await);
    assert_eq!(done.stop, StopReason::Done);
}

#[tokio::test]
async fn missing_cli_is_harness_install_failed() {
    let rig = Rig::start("harness_missing_cli", &["claude"]);
    let error = rig.create(Ulid::new(), "pi", "full").await.unwrap_err();
    assert_eq!(error, HarnessError::InstallFailed("pi".to_owned()));
    assert!(rig.create(Ulid::new(), "claude_code", "full").await.is_ok());
}

#[tokio::test]
async fn resume_uses_the_native_session_directory_on_the_volume() {
    let rig = Rig::start("harness_resume", &["claude", "codex"]);
    let mut first = claude_turn(&rig.rec_pattern("claude"), "one");
    first["native_write"] = json!({"env": "CLAUDE_CONFIG_DIR", "path": "projects/marker.txt", "content": "from-turn-one"});
    let mut second = claude_turn(&rig.rec_pattern("claude"), "two");
    second["native_read"] = json!({"env": "CLAUDE_CONFIG_DIR", "path": "projects/marker.txt"});
    script(
        &rig.bin,
        "claude",
        &json!({"turns": [first, second.clone(), second]}),
    );
    let id = Ulid::new();
    rig.create(id, "claude_code", "full").await.unwrap();
    rig.run(id, "first").await;
    let first_record = rig.record("claude", 0);
    assert!(!argv_of(&first_record).contains(&"--resume".to_owned()));
    let reply = rig.sessions.get(rig.org, id).unwrap();
    assert_eq!(reply.native_session_id.as_deref(), Some("sess-1"));
    assert_eq!(reply.state, "idle");
    rig.run(id, "second").await;
    let second_record = rig.record("claude", 1);
    let argv = argv_of(&second_record);
    let at = argv.iter().position(|a| a == "--resume").unwrap();
    assert_eq!(argv[at + 1], "sess-1");
    assert_eq!(second_record["native_read"], "from-turn-one");
    let config_dir = |record: &Value| {
        record["env"]["CLAUDE_CONFIG_DIR"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    assert_eq!(config_dir(&first_record), config_dir(&second_record));
    assert!(config_dir(&second_record).ends_with(&format!("{id}/native/claude_code")));

    let restarted = HarnessSessions::new(rig.cfg.clone(), max_resources()).unwrap();
    let mut body = rig.body(id, "claude_code", "full");
    body.resume = true;
    let reply = restarted
        .create(&body, SecretValue::new(TOKEN))
        .await
        .unwrap();
    assert_eq!(reply.native_session_id.as_deref(), Some("sess-1"));
    assert_eq!(reply.turns, 2);
    let stream = restarted
        .start_turn(
            rig.org,
            id,
            &HarnessTurnBody {
                prompt: "third".to_owned(),
                max_turns: None,
                timeout_secs: None,
            },
        )
        .await
        .unwrap()
        .into_stream();
    let events: Vec<HarnessEventWire> = stream.collect().await;
    assert_eq!(finished(&events).stop, StopReason::Done);
    let argv = argv_of(&rig.record("claude", 2));
    assert!(argv.windows(2).any(|w| w == ["--resume", "sess-1"]));

    let other_org = OrgId::new(Ulid::new());
    let mut foreign = rig.body(id, "claude_code", "full");
    foreign.org = other_org;
    assert_eq!(
        restarted
            .create(&foreign, SecretValue::new(TOKEN))
            .await
            .unwrap_err(),
        HarnessError::Forbidden
    );

    std::fs::remove_dir_all(rig.volume(id)).unwrap();
    let lost = HarnessSessions::new(rig.cfg.clone(), max_resources()).unwrap();
    assert_eq!(
        lost.create(&body, SecretValue::new(TOKEN))
            .await
            .unwrap_err(),
        HarnessError::StateLost
    );
    body.resume = false;
    let fresh = lost.create(&body, SecretValue::new(TOKEN)).await.unwrap();
    assert_eq!(fresh.native_session_id, None);
    assert_eq!(fresh.turns, 0);

    let codex_turn = |text: &str| {
        json!({
            "record": rig.rec_pattern("codex"),
            "lines": [
                {"type": "thread.started", "thread_id": "th-1"},
                {"type": "item.completed", "item": {"type": "agent_message", "id": "m1", "text": text}},
            ],
        })
    };
    script(
        &rig.bin,
        "codex",
        &json!({"turns": [codex_turn("a"), codex_turn("b")]}),
    );
    let cid = Ulid::new();
    rig.create(cid, "codex", "full").await.unwrap();
    assert_eq!(
        finished(&rig.run(cid, "one").await).native.as_deref(),
        Some("th-1")
    );
    let done = finished(&rig.run(cid, "two").await);
    assert_eq!(done.text, "b");
    let first = argv_of(&rig.record("codex", 0));
    let second = argv_of(&rig.record("codex", 1));
    assert_eq!(&first[..2], ["exec", "--json"]);
    assert!(first.contains(&"--sandbox".to_owned()));
    assert_eq!(&second[..4], ["exec", "resume", "th-1", "--json"]);
    assert!(!second.contains(&"--sandbox".to_owned()));
    assert!(second.contains(&"sandbox_mode=\"workspace-write\"".to_owned()));
}

#[tokio::test]
async fn telemetry_and_auto_update_are_disabled_in_every_cli_invocation() {
    let rig = Rig::start(
        "harness_telemetry",
        &["claude", "codex", "opencode", "pi", "litellm-deepagents"],
    );
    for (binary, harness) in CLIS {
        script(
            &rig.bin,
            binary,
            &json!({"turns": [{"record": rig.rec_pattern(binary)}]}),
        );
        let id = Ulid::new();
        rig.create(id, harness, "full").await.unwrap();
        rig.run(id, "x").await;
    }
    script(
        &rig.bin,
        "litellm-deepagents",
        &json!({"turns": [{"record": rig.rec_pattern("litellm-deepagents"), "stdin": "line"}]}),
    );
    let id = Ulid::new();
    rig.create(id, "deepagents", "full").await.unwrap();
    rig.run(id, "x").await;

    let value = |binary: &str, key: &str| {
        rig.record(binary, 0)["env"][key]
            .as_str()
            .map(str::to_owned)
    };
    for (key, expected) in [
        ("DISABLE_TELEMETRY", "1"),
        ("DISABLE_ERROR_REPORTING", "1"),
        ("DISABLE_AUTOUPDATER", "1"),
        ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"),
    ] {
        assert_eq!(value("claude", key).as_deref(), Some(expected), "{key}");
    }
    let codex = argv_of(&rig.record("codex", 0));
    for flag in [
        "check_for_update_on_startup=false",
        "analytics.enabled=false",
    ] {
        assert!(
            codex.windows(2).any(|w| w[0] == "-c" && w[1] == flag),
            "{flag}"
        );
    }
    for key in [
        "OPENCODE_DISABLE_AUTOUPDATE",
        "OPENCODE_DISABLE_MODELS_FETCH",
        "OPENCODE_DISABLE_SHARE",
        "OPENCODE_DISABLE_DEFAULT_PLUGINS",
    ] {
        assert_eq!(value("opencode", key).as_deref(), Some("1"), "{key}");
    }
    let config: Value =
        serde_json::from_str(&value("opencode", "OPENCODE_CONFIG_CONTENT").unwrap()).unwrap();
    assert_eq!(config["autoupdate"], false);
    assert_eq!(config["share"], "disabled");
    assert_eq!(
        config["provider"]["litellm"]["options"]["apiKey"],
        "{env:LITELLM_HARNESS_TOKEN}"
    );
    assert_eq!(config["permission"], json!({"*": "allow"}));
    let opencode = argv_of(&rig.record("opencode", 0));
    assert!(opencode.contains(&"--pure".to_owned()));
    for (key, expected) in [
        ("PI_OFFLINE", "1"),
        ("PI_SKIP_VERSION_CHECK", "1"),
        ("PI_TELEMETRY", "0"),
    ] {
        assert_eq!(value("pi", key).as_deref(), Some(expected), "{key}");
    }
    assert!(argv_of(&rig.record("pi", 0)).contains(&"--no-approve".to_owned()));
    assert_eq!(
        value("litellm-deepagents", "DO_NOT_TRACK").as_deref(),
        Some("1")
    );
    assert_eq!(
        value("litellm-deepagents", "LANGSMITH_TRACING").as_deref(),
        Some("false")
    );
}

#[tokio::test]
async fn permissions_and_disabled_tools_reach_each_cli_as_that_cli_expects() {
    let rig = Rig::start(
        "harness_permissions",
        &["claude", "codex", "opencode", "pi"],
    );
    for (binary, harness) in CLIS {
        script(
            &rig.bin,
            binary,
            &json!({"turns": [{"record": rig.rec_pattern(binary)}, {"record": rig.rec_pattern(binary)}]}),
        );
        for (permission, instructions) in [("read-only", Some("be careful")), ("full", None)] {
            let id = Ulid::new();
            let mut body = rig.body(id, harness, permission);
            body.disable_tools = vec!["bash".to_owned()];
            body.instructions = instructions.map(str::to_owned);
            rig.sessions
                .create(&body, SecretValue::new(TOKEN))
                .await
                .unwrap();
            rig.run(id, "x").await;
        }
    }
    let claude: Vec<Vec<String>> = (0..2).map(|n| argv_of(&rig.record("claude", n))).collect();
    assert!(
        claude[0]
            .windows(2)
            .any(|w| w == ["--permission-mode", "plan"])
    );
    assert!(
        claude[1]
            .windows(2)
            .any(|w| w == ["--permission-mode", "bypassPermissions"])
    );
    assert!(
        claude[0]
            .windows(2)
            .any(|w| w == ["--disallowedTools", "Bash"])
    );
    assert!(
        claude[0]
            .windows(2)
            .any(|w| w == ["--append-system-prompt", "be careful"])
    );
    assert!(!claude[1].contains(&"--append-system-prompt".to_owned()));
    let codex: Vec<Vec<String>> = (0..2).map(|n| argv_of(&rig.record("codex", n))).collect();
    assert!(codex[0].windows(2).any(|w| w == ["--sandbox", "read-only"]));
    assert!(
        codex[1]
            .windows(2)
            .any(|w| w == ["--sandbox", "workspace-write"])
    );
    assert!(!codex[1].contains(&"--dangerously-bypass-approvals-and-sandbox".to_owned()));
    let permission_of = |n: usize| -> Value {
        let record = rig.record("opencode", n);
        serde_json::from_str::<Value>(record["env"]["OPENCODE_CONFIG_CONTENT"].as_str().unwrap())
            .unwrap()["permission"]
            .clone()
    };
    assert_eq!(
        permission_of(0),
        json!({"edit": "deny", "webfetch": "deny", "bash": "deny"})
    );
    assert_eq!(permission_of(1), json!({"*": "allow", "bash": "deny"}));
    let pi: Vec<Vec<String>> = (0..2).map(|n| argv_of(&rig.record("pi", n))).collect();
    assert!(
        pi[0]
            .windows(2)
            .any(|w| w == ["--tools", "read,grep,find,ls"])
    );
    assert!(
        pi[1]
            .windows(2)
            .any(|w| w == ["--tools", "read,bash,edit,write,grep,find,ls"])
    );
    assert!(
        pi[1]
            .windows(2)
            .any(|w| w == ["--exclude-tools", "bash,powershell"])
    );
}

#[tokio::test]
async fn cli_events_are_mapped_for_tools_text_and_errors() {
    let rig = Rig::start("harness_events", &["claude", "codex", "opencode", "pi"]);
    script(
        &rig.bin,
        "claude",
        &json!({"turns": [{"lines": [
            {"type": "system", "subtype": "init", "session_id": "s9"},
            {"type": "assistant", "message": {"content": [
                {"type": "thinking", "thinking": "hmm"},
                {"type": "text", "text": "step"},
                {"type": "tool_use", "id": "u1", "name": "mcp__srv__lookup", "input": {"q": 1}},
            ]}},
            {"type": "user", "message": {"content": [
                {"type": "tool_result", "tool_use_id": "u1", "content": [{"type": "text", "text": "found"}], "is_error": false}
            ]}},
            {"type": "assistant", "parent_tool_use_id": "u1", "message": {"content": [{"type": "text", "text": "sub"}]}},
            {"type": "result", "is_error": true, "result": "limit reached", "session_id": "s9"},
        ]}]}),
    );
    let id = Ulid::new();
    rig.create(id, "claude_code", "full").await.unwrap();
    let events = rig.run(id, "go").await;
    assert!(events.contains(&HarnessEventWire::Reasoning {
        delta: "hmm".to_owned()
    }));
    assert!(events.contains(&HarnessEventWire::Text {
        delta: "step".to_owned()
    }));
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, HarnessEventWire::Text { delta } if delta == "sub"))
    );
    assert!(events.contains(&HarnessEventWire::ToolCall {
        id: "u1".to_owned(),
        name: "mcp__srv__lookup".to_owned(),
        native_name: "mcp__srv__lookup".to_owned(),
        input: json!({"q": 1}),
        builtin: false,
    }));
    assert!(events.contains(&HarnessEventWire::ToolResult {
        id: "u1".to_owned(),
        output: "found".to_owned(),
        is_error: false,
    }));
    let done = finished(&events);
    assert_eq!(done.stop, StopReason::RuntimeError);
    assert!(done.text.contains("limit reached"));

    script(
        &rig.bin,
        "codex",
        &json!({"turns": [{"lines": [
            {"type": "thread.started", "thread_id": "th"},
            {"type": "item.started", "item": {"type": "command_execution", "id": "c1", "command": "ls"}},
            {"type": "item.completed", "item": {"type": "command_execution", "id": "c1", "command": "ls", "aggregated_output": "a b", "exit_code": 2, "status": "completed"}},
            {"type": "turn.failed", "error": {"message": "quota"}},
        ]}]}),
    );
    let id = Ulid::new();
    rig.create(id, "codex", "full").await.unwrap();
    let events = rig.run(id, "go").await;
    assert!(events.contains(&HarnessEventWire::ToolCall {
        id: "c1".to_owned(),
        name: "bash".to_owned(),
        native_name: "command_execution".to_owned(),
        input: json!({"command": "ls"}),
        builtin: true,
    }));
    assert!(events.contains(&HarnessEventWire::ToolResult {
        id: "c1".to_owned(),
        output: "a b".to_owned(),
        is_error: true,
    }));
    let done = finished(&events);
    assert_eq!(done.stop, StopReason::RuntimeError);
    assert!(done.text.contains("codex turn failed: quota"));

    script(
        &rig.bin,
        "opencode",
        &json!({"turns": [{"lines": [
            {"type": "step_start", "sessionID": "oc1"},
            {"type": "text", "sessionID": "oc1", "part": {"text": "discarded"}},
            {"type": "step_start", "sessionID": "oc1"},
            {"type": "text", "sessionID": "oc1", "part": {"text": "kept"}},
            {"type": "tool_use", "sessionID": "oc1", "part": {"tool": "read", "callID": "k1", "state": {"input": {"path": "a"}, "output": "data", "status": "completed"}}},
        ]}]}),
    );
    let id = Ulid::new();
    rig.create(id, "opencode", "edit").await.unwrap();
    let events = rig.run(id, "go").await;
    let done = finished(&events);
    assert_eq!(done.stop, StopReason::Done);
    assert_eq!(done.text, "kept");
    assert_eq!(done.native.as_deref(), Some("oc1"));
    assert!(events.contains(&HarnessEventWire::ToolResult {
        id: "k1".to_owned(),
        output: "data".to_owned(),
        is_error: false,
    }));

    script(
        &rig.bin,
        "pi",
        &json!({"turns": [{"lines": [
            {"type": "session", "id": "p1", "cwd": "/w"},
            {"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "delta": "hi"}},
            {"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "hi"}], "stopReason": "error", "errorMessage": "model down"}},
        ]}]}),
    );
    let id = Ulid::new();
    rig.create(id, "pi", "full").await.unwrap();
    let events = rig.run(id, "go").await;
    let done = finished(&events);
    assert_eq!(done.stop, StopReason::RuntimeError);
    assert!(done.text.contains("pi turn failed: model down"));
    assert_eq!(done.native.as_deref(), Some("p1@/w"));
}

#[tokio::test]
async fn session_create_refuses_unlisted_callbacks_unenforced_egress_and_oversized_resources() {
    let rig = Rig::start("harness_create_rules", &["claude"]);
    let mut body = rig.body(Ulid::new(), "claude_code", "full");
    for url in [
        "http://127.0.0.1:2/harness",
        "https://127.0.0.1:1/harness",
        "http://user:pass@127.0.0.1:1/harness",
        "http://127.0.0.1:1/harness?x=1",
        "not a url",
    ] {
        body.callback_base_url = url.to_owned();
        assert_eq!(
            rig.sessions
                .create(&body, SecretValue::new(TOKEN))
                .await
                .unwrap_err(),
            HarnessError::CallbackNotAllowed,
            "{url}"
        );
    }
    body.callback_base_url = format!("{ORIGIN}/harness");
    for tweak in [
        |b: &mut HarnessCreateBody| b.resources.memory_mib = 4096,
        |b: &mut HarnessCreateBody| b.resources.memory_mib = 0,
        |b: &mut HarnessCreateBody| b.resources.pids = 100_000,
        |b: &mut HarnessCreateBody| b.resources.tmp_disk_mib = 4096,
        |b: &mut HarnessCreateBody| b.resources.cpu_millis = 9000,
        |b: &mut HarnessCreateBody| b.max_turn_seconds = 601,
        |b: &mut HarnessCreateBody| b.max_turn_seconds = 0,
        |b: &mut HarnessCreateBody| b.max_turns = Some(0),
        |b: &mut HarnessCreateBody| b.permissions = "ask".to_owned(),
        |b: &mut HarnessCreateBody| b.harness = "nope".to_owned(),
        |b: &mut HarnessCreateBody| b.model = "bad\nmodel".to_owned(),
        |b: &mut HarnessCreateBody| b.disable_tools = vec!["Bash;rm".to_owned()],
        |b: &mut HarnessCreateBody| {
            b.egress = vec![litellm_domain::sandbox::wire::WireEgress {
                host: "a b".to_owned(),
                port: 443,
            }]
        },
        |b: &mut HarnessCreateBody| b.session_id = "../escape".to_owned(),
    ] {
        let mut changed = body.clone();
        tweak(&mut changed);
        assert!(matches!(
            rig.sessions
                .create(&changed, SecretValue::new(TOKEN))
                .await
                .unwrap_err(),
            HarnessError::Invalid(_)
        ));
    }
    assert!(
        rig.sessions
            .create(&body, SecretValue::new(TOKEN))
            .await
            .is_ok()
    );

    let strict = Rig::with("harness_unenforced", &["claude"], |cfg| {
        cfg.allow_unenforced_egress = false;
    });
    assert_eq!(
        strict
            .create(Ulid::new(), "claude_code", "full")
            .await
            .unwrap_err(),
        HarnessError::EgressUnenforced
    );

    let small = Rig::with("harness_capacity", &["claude"], |cfg| cfg.max_sessions = 1);
    small
        .create(Ulid::new(), "claude_code", "full")
        .await
        .unwrap();
    assert_eq!(
        small
            .create(Ulid::new(), "claude_code", "full")
            .await
            .unwrap_err(),
        HarnessError::Capacity
    );
}

#[tokio::test]
async fn another_organization_cannot_see_or_drive_a_session_and_turns_do_not_overlap() {
    let rig = Rig::start("harness_isolation", &["claude"]);
    script(&rig.bin, "claude", &json!({"turns": [{"hold_ms": 30_000}]}));
    let id = Ulid::new();
    rig.create(id, "claude_code", "full").await.unwrap();
    let stranger = OrgId::new(Ulid::new());
    assert_eq!(
        rig.sessions.get(stranger, id).unwrap_err(),
        HarnessError::NotFound
    );
    assert_eq!(
        rig.sessions.interrupt(stranger, id).unwrap_err(),
        HarnessError::NotFound
    );
    assert_eq!(
        rig.sessions.delete(stranger, id).await.unwrap_err(),
        HarnessError::NotFound
    );
    assert_eq!(
        rig.sessions
            .read_file(stranger, id, "a.txt")
            .await
            .unwrap_err(),
        HarnessError::NotFound
    );
    assert_eq!(
        rig.sessions
            .answer(stranger, id, "x", Decision::deny("no"))
            .unwrap_err(),
        HarnessError::NotFound
    );
    let body = HarnessTurnBody {
        prompt: "go".to_owned(),
        max_turns: None,
        timeout_secs: None,
    };
    assert_eq!(
        rig.sessions.start_turn(stranger, id, &body).await.err(),
        Some(HarnessError::NotFound)
    );
    let stream = rig.sessions.start_turn(rig.org, id, &body).await.unwrap();
    assert_eq!(rig.sessions.get(rig.org, id).unwrap().state, "running");
    assert_eq!(
        rig.sessions.start_turn(rig.org, id, &body).await.err(),
        Some(HarnessError::TurnRunning)
    );
    drop(stream);
    for _ in 0..200 {
        if rig.sessions.get(rig.org, id).unwrap().state == "idle" {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(
        rig.sessions.get(rig.org, id).unwrap().state,
        "idle",
        "dropping the stream must end the turn"
    );
    rig.sessions.delete(rig.org, id).await.unwrap();
    assert!(!rig.volume(id).exists());
    assert_eq!(
        rig.sessions.get(rig.org, id).unwrap_err(),
        HarnessError::NotFound
    );
}

#[tokio::test]
async fn workspace_file_reads_reject_traversal_symlink_escape_and_absolute_paths() {
    let rig = Rig::start("harness_files", &["claude"]);
    let id = Ulid::new();
    rig.create(id, "claude_code", "full").await.unwrap();
    let workspace = rig.volume(id).join("workspace");
    write(&workspace, "docs/readme.txt", b"hello");
    write(&rig.dir, "outside.txt", b"secret");
    std::os::unix::fs::symlink(rig.dir.join("outside.txt"), workspace.join("escape")).unwrap();
    std::os::unix::fs::symlink(&rig.dir, workspace.join("dir-escape")).unwrap();
    assert_eq!(
        rig.sessions
            .read_file(rig.org, id, "docs/readme.txt")
            .await
            .unwrap(),
        b"hello"
    );
    for path in [
        "../outside.txt",
        "docs/../../outside.txt",
        "/etc/passwd",
        "escape",
        "dir-escape/outside.txt",
        "./docs/readme.txt",
        "",
        "docs\0x",
    ] {
        assert_eq!(
            rig.sessions.read_file(rig.org, id, path).await.unwrap_err(),
            HarnessError::PathRejected,
            "{path:?}"
        );
    }
    assert_eq!(
        rig.sessions
            .read_file(rig.org, id, "docs")
            .await
            .unwrap_err(),
        HarnessError::PathRejected
    );
    assert_eq!(
        rig.sessions
            .read_file(rig.org, id, "docs/missing.txt")
            .await
            .unwrap_err(),
        HarnessError::NotFound
    );
}

#[tokio::test]
async fn expired_session_volume_is_reclaimed_and_resume_is_state_lost() {
    let rig = Rig::with("harness_reap", &["claude"], |cfg| cfg.session_ttl_secs = 2);
    let id = Ulid::new();
    rig.create(id, "claude_code", "full").await.unwrap();
    assert_eq!(rig.sessions.reap_expired().await, 0);
    assert!(rig.volume(id).exists());
    tokio::time::sleep(Duration::from_millis(3200)).await;
    assert_eq!(rig.sessions.reap_expired().await, 1);
    assert!(!rig.volume(id).exists());
    let orphan = Ulid::new();
    write(
        &rig.cfg.session_root.join(orphan.to_string()),
        "workspace/x",
        b"x",
    );
    assert_eq!(rig.sessions.reap_expired().await, 1);
    assert!(!rig.cfg.session_root.join(orphan.to_string()).exists());
    let mut body = rig.body(id, "claude_code", "full");
    body.resume = true;
    assert_eq!(
        rig.sessions
            .create(&body, SecretValue::new(TOKEN))
            .await
            .unwrap_err(),
        HarnessError::StateLost
    );
}

#[tokio::test]
async fn runner_configuration_cannot_carry_inference_credentials_or_run_local_workloads_in_production()
 {
    use litellm_sandbox_runner::config::{ConfigError, RunnerConfig};
    use litellm_test_suite::runner_harness::{RigOptions, config_text};
    let dir = dist_dir("harness_config").unwrap();
    let harness = format!(
        "\n[harness]\nsession_root = \"{d}/s\"\nbin_dirs = [\"{d}\"]\ncallback_origins = [\"https://gw.example.com\"]\n",
        d = dir.display()
    );
    let with = |options: RigOptions, extra: &str| {
        let text = config_text(
            &RigOptions {
                extra: extra.to_owned(),
                ..options
            },
            &dir,
            "postgres://x",
            "127.0.0.1:0",
        );
        RunnerConfig::parse(&text)
    };
    assert!(with(RigOptions::default(), &harness).is_ok());
    for key in [
        "anthropic_api_key",
        "openai_api_key",
        "api_key",
        "aws_secret_access_key",
    ] {
        assert!(
            with(RigOptions::default(), &format!("{harness}{key} = \"x\"\n")).is_err(),
            "{key}"
        );
    }
    let production = RigOptions {
        environment: "production",
        backend: "kubernetes",
        ..RigOptions::default()
    };
    assert_eq!(
        with(production.clone(), &harness).unwrap_err(),
        ConfigError::LocalWorkloadInProduction
    );
    assert!(with(production, "").is_ok());
}

mod rpc {
    use std::collections::BTreeMap;

    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use litellm_domain::mcp::stdio::Isolation;
    use litellm_domain::sandbox::harness::{Harness, Permission};
    use litellm_domain::sandbox::harness_wire::{
        CALLBACK_TOKEN_ENTRY, CODE_EXEC_PATH, CodeExecBody, CodeExecFile, HarnessEventWire,
        PURPOSE_HARNESS, SESSION_PATH_PREFIX, StopReason, session_instance_key,
    };
    use litellm_domain::sandbox::token::instance_key_digest;
    use litellm_domain::sandbox::wire::{WireResources, WireSpec};
    use litellm_ports::sandbox::{
        CodeExecRunner, HarnessCreate, HarnessRunner, HarnessTurnRequest, RunnerError,
    };
    use litellm_test_suite::dist_dir;
    use litellm_test_suite::runner_harness::{
        RigOptions, RunnerRig, fixture, fixture_spec, instance_key, json_of, with_json,
    };
    use litellm_util::envelope::seal;
    use litellm_util::secret::SecretValue;
    use serde_json::json;
    use ulid::Ulid;
    use url::Url;

    use super::{TOKEN, claude_turn, finished, install};

    fn extra(work: &std::path::Path, bin: &std::path::Path) -> String {
        format!(
            r#"
[harness]
session_root = "{w}/sessions"
bin_dirs = ["{bin}"]
helper_path = "{fx}"
callback_origins = ["http://127.0.0.1:1"]
allow_unenforced_egress = true
allow_plain_http = true

[code_exec]
max_file_bytes = 1048576

[code_exec.local]
work_root = "{w}/code"
bin_dirs = ["/bin", "/usr/bin"]
helper_path = "{fx}"
interpreters = {{ sh = ["sh", "-s"] }}
allow_unenforced_egress = true
"#,
            w = work.display(),
            bin = bin.display(),
            fx = fixture(),
        )
    }

    fn create_request(rig: &RunnerRig, id: Ulid) -> HarnessCreate {
        HarnessCreate {
            session_id: id,
            org: rig.org,
            harness: Harness::ClaudeCode,
            model: "group-a".to_owned(),
            permissions: Permission::Full,
            instructions: None,
            disable_tools: Vec::new(),
            max_turns: None,
            max_turn_seconds: 30,
            resources: WireResources {
                cpu_millis: 1000,
                memory_mib: 1024,
                pids: 2048,
                tmp_disk_mib: 512,
                max_lifetime_secs: 600,
                idle_ttl_secs: 600,
            },
            egress: Vec::new(),
            callback_base_url: Url::parse("http://127.0.0.1:1/harness").unwrap(),
            callback_token: SecretValue::new(TOKEN),
            resume: false,
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn rpc_harness_roundtrip_streams_events_and_enforces_claims() {
        let bin = dist_dir("harness_rpc_bin").unwrap();
        let work = dist_dir("harness_rpc_work").unwrap();
        let mut turn = claude_turn("", "rpc says hi");
        turn.as_object_mut().unwrap().remove("record");
        turn["write_files"] = json!([["out/report.txt", "R"]]);
        install(&bin, "claude", &json!({"turns": [turn]}));
        let rig = RunnerRig::start(
            "harness_rpc",
            RigOptions {
                extra: extra(&work, &bin),
                ..RigOptions::default()
            },
        )
        .await
        .unwrap();
        let wire = WireSpec::from_spec(
            &fixture_spec(Isolation::Shared, &[], Vec::new()),
            &BTreeMap::new(),
        );
        let client = super::super::backends::client_for(&rig, &rig.base, wire);
        let id = Ulid::new();
        let reply = client
            .create_session(&create_request(&rig, id))
            .await
            .unwrap();
        assert_eq!(reply.state, "ready");
        assert_eq!(reply.session_id, id.to_string());
        assert!(!serde_json::to_string(&reply).unwrap().contains(TOKEN));

        let mut stream = client
            .run_turn(&HarnessTurnRequest {
                session_id: id,
                org: rig.org,
                prompt: "hello".to_owned(),
                max_turns: None,
                timeout_secs: Some(20),
            })
            .await
            .unwrap();
        let mut events = Vec::new();
        while let Some(item) = futures_util::StreamExt::next(&mut stream).await {
            events.push(item.unwrap());
        }
        let done = finished(&events);
        assert_eq!(done.stop, StopReason::Done);
        assert_eq!(done.text, "rpc says hi");
        assert!(events.iter().any(|e| matches!(
            e,
            HarnessEventWire::FileChange { path, .. } if path == "out/report.txt"
        )));
        let reply = client.get_session(rig.org, id).await.unwrap();
        assert_eq!((reply.state.as_str(), reply.turns), ("idle", 1));
        assert_eq!(reply.native_session_id.as_deref(), Some("sess-1"));
        assert_eq!(
            client
                .read_file(rig.org, id, "out/report.txt")
                .await
                .unwrap(),
            b"R"
        );
        assert!(client.interrupt(rig.org, id).await.is_ok());
        assert_eq!(
            client
                .answer_approval(rig.org, id, "nothing-pending", true, None)
                .await
                .unwrap_err(),
            RunnerError::Rejected("not_found".to_owned())
        );
        assert_eq!(
            client
                .get_session(litellm_domain::ids::OrgId::new(Ulid::new()), id)
                .await
                .unwrap_err(),
            RunnerError::Rejected("not_found".to_owned())
        );

        let other = session_instance_key(Ulid::new());
        let mine = session_instance_key(id);
        let url = format!("{}{SESSION_PATH_PREFIX}/{id}", rig.base);
        let status_with = |token: String| {
            let request = rig.http.get(&url).bearer_auth(token);
            async move { request.send().await.unwrap().status().as_u16() }
        };
        assert_eq!(
            status_with(rig.token(&rig.claims(rig.org, &other, PURPOSE_HARNESS))).await,
            403
        );
        assert_eq!(
            status_with(rig.token(&rig.claims(rig.org, &mine, "tool_call"))).await,
            403
        );
        let foreign_org = rig.claims(
            litellm_domain::ids::OrgId::new(Ulid::new()),
            &mine,
            PURPOSE_HARNESS,
        );
        assert_eq!(status_with(rig.token(&foreign_org)).await, 404);
        let replayed = rig.token(&rig.claims(rig.org, &mine, PURPOSE_HARNESS));
        assert_eq!(status_with(replayed.clone()).await, 200);
        assert_eq!(status_with(replayed).await, 401);
        assert_eq!(
            rig.http.get(&url).send().await.unwrap().status().as_u16(),
            401
        );

        let create_url = format!("{}{SESSION_PATH_PREFIX}", rig.base);
        let post_create = |session: Ulid, entries: Vec<(String, SecretValue)>, aad_for: Ulid| {
            let aad = instance_key_digest(&session_instance_key(aad_for));
            let sealed = seal(&rig.envelope_public_pem, aad.as_bytes(), &entries).unwrap();
            let mut body =
                serde_json::to_value(super::HarnessCreateBodyForTest::of(&rig, session)).unwrap();
            body["secrets"] = json!(STANDARD.encode(sealed));
            let token =
                rig.token(&rig.claims(rig.org, &session_instance_key(session), PURPOSE_HARNESS));
            let request = with_json(rig.http.post(&create_url).bearer_auth(token), &body);
            async move { request.send().await.unwrap() }
        };
        let fresh = Ulid::new();
        let entry = |name: &str| vec![(name.to_owned(), SecretValue::new(TOKEN))];
        let bound_elsewhere = post_create(fresh, entry(CALLBACK_TOKEN_ENTRY), Ulid::new()).await;
        assert_eq!(bound_elsewhere.status(), 400);
        assert_eq!(json_of(bound_elsewhere).await["error"], "envelope_rejected");
        let wrong_name = post_create(fresh, entry("something_else"), fresh).await;
        assert_eq!(wrong_name.status(), 400);
        assert_eq!(
            json_of(wrong_name).await["error"],
            "envelope_names_mismatch"
        );
        let extra_entry = post_create(
            fresh,
            vec![
                (CALLBACK_TOKEN_ENTRY.to_owned(), SecretValue::new(TOKEN)),
                ("ANTHROPIC_API_KEY".to_owned(), SecretValue::new("sk-x")),
            ],
            fresh,
        )
        .await;
        assert_eq!(extra_entry.status(), 400);
        assert_eq!(
            post_create(fresh, entry(CALLBACK_TOKEN_ENTRY), fresh)
                .await
                .status(),
            200
        );

        let spec = fixture_spec(Isolation::Shared, &[], Vec::new());
        let key = instance_key("shared", 1, 7);
        let mut body = rig.ensure_body(&spec, &key, &[]);
        body.purpose = PURPOSE_HARNESS.to_owned();
        let token = rig.token(&rig.claims(rig.org, &key, PURPOSE_HARNESS));
        let refused = rig
            .ensure_with(&rig.http, Some(&token), &body)
            .await
            .unwrap();
        assert_eq!(refused.status(), 400);
        assert_eq!(json_of(refused).await["error"], "purpose_unsupported");

        client.delete_session(rig.org, id).await.unwrap();
        assert_eq!(
            client.get_session(rig.org, id).await.unwrap_err(),
            RunnerError::Rejected("not_found".to_owned())
        );

        let execution = |code: &str, timeout_secs: u32| CodeExecBody {
            execution_id: Ulid::new().to_string(),
            org: rig.org,
            backend: "local".to_owned(),
            language: "sh".to_owned(),
            code: code.to_owned(),
            files: vec![CodeExecFile {
                path: "s.txt".to_owned(),
                content_b64: STANDARD.encode("skill-data"),
            }],
            timeout_secs,
            allow_network: false,
        };
        let reply = client
            .execute(&execution(
                "echo hi; echo err 1>&2; echo data > out.txt; cat ../skills/s.txt; \
                 (echo x > ../skills/s.txt) 2>/dev/null && echo WROTE || echo READONLY; \
                 head -c 2097152 /dev/zero > big.bin",
                20,
            ))
            .await
            .unwrap();
        assert_eq!(reply.stdout, "hi\nskill-dataREADONLY\n");
        assert_eq!(reply.stderr, "err\n");
        assert_eq!(reply.error, None);
        assert_eq!(reply.files.len(), 1);
        assert_eq!(reply.files[0].path, "out.txt");
        assert_eq!(
            STANDARD.decode(&reply.files[0].content_b64).unwrap(),
            b"data\n"
        );
        assert_eq!(reply.files_refused, vec!["big.bin".to_owned()]);
        let started = std::time::Instant::now();
        let slow = client.execute(&execution("sleep 30", 1)).await.unwrap();
        assert_eq!(slow.error.unwrap().name, "Timeout");
        assert!(started.elapsed() < std::time::Duration::from_secs(15));
        let mut other_backend = execution("echo x", 5);
        other_backend.backend = "e2b".to_owned();
        assert_eq!(
            client.execute(&other_backend).await.unwrap_err(),
            RunnerError::Rejected("backend_unavailable".to_owned())
        );
        let wrong_purpose =
            rig.token(&rig.claims(rig.org, &session_instance_key(Ulid::new()), "code_exec"));
        let denied = with_json(
            rig.http
                .post(format!("{}{CODE_EXEC_PATH}", rig.base))
                .bearer_auth(wrong_purpose),
            &execution("echo x", 5),
        )
        .send()
        .await
        .unwrap();
        assert_eq!(denied.status().as_u16(), 403);
        rig.stop().await;
    }
}

pub(super) struct HarnessCreateBodyForTest;

impl HarnessCreateBodyForTest {
    pub(super) fn of(
        rig: &litellm_test_suite::runner_harness::RunnerRig,
        id: Ulid,
    ) -> HarnessCreateBody {
        HarnessCreateBody {
            session_id: id.to_string(),
            org: rig.org,
            harness: "claude_code".to_owned(),
            model: "group-a".to_owned(),
            permissions: "full".to_owned(),
            instructions: None,
            disable_tools: Vec::new(),
            max_turns: None,
            max_turn_seconds: 30,
            resources: WireResources {
                cpu_millis: 1000,
                memory_mib: 1024,
                pids: 2048,
                tmp_disk_mib: 512,
                max_lifetime_secs: 600,
                idle_ttl_secs: 600,
            },
            egress: Vec::new(),
            callback_base_url: format!("{ORIGIN}/harness"),
            resume: false,
            secrets: String::new(),
        }
    }
}

fn native_id_line(binary: &str, id: &str) -> Value {
    match binary {
        "claude" => json!({"type": "system", "subtype": "init", "session_id": id}),
        "codex" => json!({"type": "thread.started", "thread_id": id}),
        "opencode" => json!({"type": "step_start", "sessionID": id}),
        _ => json!({"type": "session", "id": id, "cwd": "/tmp/x"}),
    }
}

fn hostile_native_ids() -> Vec<String> {
    vec![
        "--dangerously-bypass-approvals-and-sandbox".to_owned(),
        "-x".to_owned(),
        "../escape".to_owned(),
        "has space".to_owned(),
        "a".repeat(129),
    ]
}

fn argv_resumes_a_session(argv: &[String]) -> bool {
    argv.iter()
        .any(|a| ["--resume", "--session", "--fork", "resume"].contains(&a.as_str()))
}

#[tokio::test]
async fn native_session_ids_from_cli_output_must_be_plain_identifiers() {
    let rig = Rig::with(
        "harness_native_id_events",
        &["claude", "codex", "opencode", "pi"],
        |cfg| cfg.max_sessions = 64,
    );
    for (binary, harness) in CLIS {
        let turn = |id: &str| json!({"record": rig.rec_pattern(binary), "lines": [native_id_line(binary, id)]});
        script(
            &rig.bin,
            binary,
            &json!({"turns": [turn("sess_1-ok"), turn("sess_1-ok")]}),
        );
        let id = Ulid::new();
        rig.create(id, harness, "full").await.unwrap();
        rig.run(id, "one").await;
        let stored = rig.sessions.get(rig.org, id).unwrap().native_session_id;
        assert_eq!(
            stored.as_deref().and_then(|s| s.split('@').next()),
            Some("sess_1-ok"),
            "{binary}"
        );
        rig.run(id, "two").await;
        assert!(
            argv_of(&rig.record(binary, 1))
                .iter()
                .any(|a| a.contains("sess_1-ok")),
            "{binary}"
        );

        for hostile in hostile_native_ids() {
            script(
                &rig.bin,
                binary,
                &json!({"turns": [turn(&hostile), turn(&hostile)]}),
            );
            let id = Ulid::new();
            rig.create(id, harness, "full").await.unwrap();
            rig.run(id, "one").await;
            assert_eq!(
                rig.sessions.get(rig.org, id).unwrap().native_session_id,
                None,
                "{binary}: {hostile}"
            );
            rig.run(id, "two").await;
            let argv = argv_of(&rig.record(binary, 1));
            assert!(
                !argv.iter().any(|a| a.contains(&hostile)),
                "{binary}: {hostile}"
            );
            assert!(!argv_resumes_a_session(&argv), "{binary}: {hostile}");
        }
    }
}

#[tokio::test]
async fn stored_native_session_ids_that_look_like_flags_never_reach_argv() {
    let rig = Rig::start(
        "harness_native_id_state",
        &["claude", "codex", "opencode", "pi"],
    );
    for (binary, harness) in CLIS {
        let turn = || json!({"record": rig.rec_pattern(binary), "lines": [native_id_line(binary, "sess_1-ok")]});
        script(
            &rig.bin,
            binary,
            &json!({"turns": (0..8).map(|_| turn()).collect::<Vec<_>>()}),
        );
        let id = Ulid::new();
        rig.create(id, harness, "full").await.unwrap();
        rig.run(id, "one").await;

        for (n, hostile) in hostile_native_ids().into_iter().enumerate() {
            let state_path = rig.volume(id).join("state.json");
            let mut state: Value =
                serde_json::from_slice(&std::fs::read(&state_path).unwrap()).unwrap();
            state["native_session_id"] = json!(hostile);
            std::fs::write(&state_path, state.to_string()).unwrap();
            let restarted = HarnessSessions::new(rig.cfg.clone(), max_resources()).unwrap();
            let mut body = rig.body(id, harness, "full");
            body.resume = true;
            restarted
                .create(&body, SecretValue::new(TOKEN))
                .await
                .unwrap();
            let events: Vec<HarnessEventWire> = restarted
                .start_turn(
                    rig.org,
                    id,
                    &HarnessTurnBody {
                        prompt: "again".to_owned(),
                        max_turns: None,
                        timeout_secs: None,
                    },
                )
                .await
                .unwrap()
                .into_stream()
                .collect()
                .await;
            assert!(!events.is_empty());
            let argv = argv_of(&rig.record(binary, n + 1));
            assert!(
                !argv.iter().any(|a| a.contains(&hostile)),
                "{binary}: {hostile}"
            );
            assert!(!argv_resumes_a_session(&argv), "{binary}: {hostile}");
        }
    }
}

#[tokio::test]
async fn a_failed_turn_neither_logs_nor_returns_the_callback_token_from_stderr() {
    let (logs, _guard) = capture_logs();
    let rig = Rig::start("harness_stderr_token", &["claude", "codex"]);
    for (binary, harness) in [("claude", "claude_code"), ("codex", "codex")] {
        let (_, token_var) = allowed_env(binary);
        script(
            &rig.bin,
            binary,
            &json!({"turns": [{"lines": [], "stderr_env": token_var, "exit": 1}]}),
        );
        let id = Ulid::new();
        rig.create(id, harness, "full").await.unwrap();
        let events = rig.run(id, "go").await;
        let done = finished(&events);
        assert_eq!(done.stop, StopReason::RuntimeError, "{binary}");
        assert!(
            done.text.contains("request failed with credential"),
            "{binary}: {}",
            done.text
        );
        assert!(!done.text.contains(TOKEN), "{binary}: {}", done.text);
    }
    assert!(
        logs.text()
            .contains("harness turn ended with a runtime error")
    );
    assert!(!logs.text().contains(TOKEN), "{}", logs.text());
    assert!(
        !logs.text().contains("request failed with credential"),
        "{}",
        logs.text()
    );
}
