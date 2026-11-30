//! The turn engine (design §8.23.6): one process per turn for the CLI harnesses, or the in-runner
//! tool loop, driven into a stream of events that ends with exactly one `Done`. It owns the
//! turn's deadline, the tool call cap, approvals, cancellation with SIGTERM then SIGKILL of the
//! whole process group, and the workspace diff.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use futures_util::Stream;
use futures_util::stream;
use litellm_domain::sandbox::harness_wire::{HarnessEventWire, StopReason};
use litellm_util::secret::SecretValue;
use nix::unistd::Pid;
use serde_json::json;
use tokio::io::AsyncWriteExt;
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use super::HarnessError;
use super::approval::ApprovalBroker;
use super::cli::{CliPlan, Fed, StreamState};
use super::events::{Decision, Line, LineReader, Produced, StderrTail, decode_json_line};
use super::tool_loop::ToolLoopHarness;
use super::workspace;
use crate::backend::limits_helper::{LimitArgs, SUBCOMMAND, limit_flags};
use crate::backend::local::terminate_group;

const EVENT_QUEUE: usize = 1024;
const NOFILE: u64 = 1024;
const MIB: u64 = 1024 * 1024;
const REAP_EXTRA: Duration = Duration::from_secs(5);
const MIN_REDACTED_SECRET_LEN: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LimitSpec {
    pub cpu_secs: u64,
    pub memory_mib: u32,
    pub pids: u32,
    pub tmp_disk_mib: u32,
}

#[derive(Debug)]
pub struct LocalLauncher {
    bin_dirs: Vec<PathBuf>,
    helper: PathBuf,
    path_env: String,
}

impl LocalLauncher {
    pub fn new(
        bin_dirs: &[PathBuf],
        helper: Option<&PathBuf>,
    ) -> Result<LocalLauncher, HarnessError> {
        let helper = match helper {
            Some(path) => path.clone(),
            None => std::env::current_exe().map_err(|e| HarnessError::Io(e.to_string()))?,
        };
        let mut dirs: Vec<String> = bin_dirs.iter().map(|d| d.display().to_string()).collect();
        dirs.extend(["/usr/bin".to_owned(), "/bin".to_owned()]);
        Ok(LocalLauncher {
            bin_dirs: bin_dirs.to_vec(),
            helper,
            path_env: dirs.join(":"),
        })
    }

    pub fn resolve(&self, binary: &str) -> Option<PathBuf> {
        if binary.is_empty() || binary.contains('/') {
            return None;
        }
        self.bin_dirs
            .iter()
            .map(|dir| dir.join(binary))
            .find(|path| path.is_file())
    }

    pub fn is_container(&self) -> bool {
        false
    }

    fn spawn(
        &self,
        plan: &CliPlan,
        limits: &LimitSpec,
        cwd: &Path,
        home: &Path,
        tmp: &Path,
    ) -> Result<Child, HarnessError> {
        let binary = plan.argv.first().ok_or(HarnessError::Invalid("argv"))?;
        let program = self
            .resolve(binary)
            .ok_or_else(|| HarnessError::InstallFailed(binary.clone()))?;
        let limit_args = LimitArgs {
            cpu_secs: limits.cpu_secs.max(1),
            address_space_bytes: u64::from(limits.memory_mib) * MIB,
            nproc: u64::from(limits.pids),
            nofile: NOFILE,
            fsize_bytes: u64::from(limits.tmp_disk_mib) * MIB,
        };
        let mut command = Command::new(&self.helper);
        command
            .arg(SUBCOMMAND)
            .args(limit_flags(&limit_args))
            .arg("--")
            .arg(&program)
            .args(plan.argv.iter().skip(1))
            .env_clear()
            .env("PATH", &self.path_env)
            .env("HOME", home)
            .env("TMPDIR", tmp)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0)
            .kill_on_drop(true);
        for (name, value) in &plan.env {
            command.env(name, value.expose());
        }
        command
            .spawn()
            .map_err(|e| HarnessError::Io(format!("spawn: {}", e.kind())))
    }
}

pub struct ProcessTurn {
    pub launcher: Arc<LocalLauncher>,
    pub cwd: PathBuf,
    pub plan: CliPlan,
    pub state: Box<dyn StreamState>,
    pub limits: LimitSpec,
    pub home: PathBuf,
    pub tmp: PathBuf,
}

pub struct LoopTurn {
    pub engine: Arc<ToolLoopHarness>,
    pub prompt: String,
}

pub enum TurnSource {
    Process(ProcessTurn),
    Loop(LoopTurn),
}

pub struct TurnSpec {
    pub source: TurnSource,
    pub max_turns: Option<u32>,
    pub timeout: Duration,
    pub workspace: PathBuf,
    pub approvals: Arc<ApprovalBroker>,
    pub approval_timeout: Duration,
    pub kill_grace: Duration,
    pub max_line: usize,
}

struct ProducerResult {
    text: Result<String, String>,
    native_session_id: Option<String>,
}

fn failed(message: impl Into<String>) -> ProducerResult {
    ProducerResult {
        text: Err(message.into()),
        native_session_id: None,
    }
}

pub struct HarnessTurn;

impl HarnessTurn {
    pub fn run(
        spec: TurnSpec,
        cancel: CancellationToken,
    ) -> impl Stream<Item = HarnessEventWire> + Send + 'static {
        let (tx, rx) = mpsc::channel(EVENT_QUEUE);
        tokio::spawn(drive(spec, cancel, tx));
        stream::unfold(rx, |mut rx| async move { rx.recv().await.map(|e| (e, rx)) })
    }
}

async fn emit(
    tx: &mpsc::Sender<HarnessEventWire>,
    cancel: &CancellationToken,
    event: HarnessEventWire,
) {
    if tx.send(event).await.is_err() {
        cancel.cancel();
    }
}

async fn snapshot_of(root: PathBuf) -> workspace::Snapshot {
    tokio::task::spawn_blocking(move || workspace::snapshot(&root))
        .await
        .ok()
        .and_then(Result::ok)
        .unwrap_or_default()
}

async fn drive(spec: TurnSpec, cancel: CancellationToken, tx: mpsc::Sender<HarnessEventWire>) {
    let started = Instant::now();
    let root = spec.workspace.clone();
    let before = snapshot_of(root.clone()).await;
    let contents = {
        let (root, before) = (root.clone(), before.clone());
        tokio::task::spawn_blocking(move || workspace::capture_text_contents(&root, &before))
            .await
            .unwrap_or_default()
    };
    let (ptx, mut prx) = mpsc::channel::<Produced>(EVENT_QUEUE);
    let producer_cancel = cancel.child_token();
    let is_loop = matches!(spec.source, TurnSource::Loop(_));
    let mut producer = match spec.source {
        TurnSource::Process(process) => tokio::spawn(run_process(
            process,
            ptx,
            producer_cancel.clone(),
            spec.kill_grace,
            spec.max_line,
        )),
        TurnSource::Loop(turn) => tokio::spawn(async move {
            ProducerResult {
                text: turn.engine.run_turn(&turn.prompt, &ptx).await,
                native_session_id: None,
            }
        }),
    };
    let mut stop = StopReason::Done;
    let mut tool_calls = 0u32;
    let mut text_parts: Vec<String> = Vec::new();
    let deadline = tokio::time::Instant::now() + spec.timeout;
    loop {
        tokio::select! {
            biased;
            () = cancel.cancelled() => {
                stop = StopReason::Cancelled;
                break;
            }
            () = tokio::time::sleep_until(deadline) => {
                stop = StopReason::Timeout;
                break;
            }
            item = prx.recv() => match item {
                None => break,
                Some(Produced::Event(event)) => {
                    if matches!(event, HarnessEventWire::ToolCall { .. }) {
                        tool_calls = tool_calls.saturating_add(1);
                        if spec.max_turns.is_some_and(|max| tool_calls > max) {
                            stop = StopReason::MaxTurns;
                            break;
                        }
                    }
                    if let HarnessEventWire::Text { delta } = &event {
                        text_parts.push(delta.clone());
                    }
                    emit(&tx, &cancel, event).await;
                }
                Some(Produced::Approval { tool, input, reply }) => {
                    let approval_id = Ulid::new().to_string();
                    let pending = spec.approvals.register(approval_id.clone());
                    emit(&tx, &cancel, HarnessEventWire::Approval {
                        approval_id,
                        tool,
                        input,
                    }).await;
                    let timeout = spec.approval_timeout;
                    tokio::spawn(async move {
                        let decision = pending.decision(timeout).await;
                        if reply.send(decision).is_err() {
                            tracing::debug!("the producer stopped waiting for an approval");
                        }
                    });
                }
            },
        }
    }
    producer_cancel.cancel();
    if is_loop && stop != StopReason::Done {
        producer.abort();
    }
    drop(prx);
    let joined = match tokio::time::timeout(spec.kill_grace + REAP_EXTRA, &mut producer).await {
        Ok(joined) => joined.ok(),
        Err(_) => {
            producer.abort();
            None
        }
    };
    spec.approvals.deny_all("the turn ended");
    let mut final_text = String::new();
    let mut native_session_id = None;
    let mut error_text = None;
    match joined {
        Some(result) if stop == StopReason::Done => {
            native_session_id = result.native_session_id;
            match result.text {
                Ok(text) => final_text = text,
                Err(message) => {
                    stop = StopReason::RuntimeError;
                    error_text = Some(message);
                }
            }
        }
        Some(result) => native_session_id = result.native_session_id,
        None if stop == StopReason::Done => {
            stop = StopReason::RuntimeError;
            error_text = Some("the turn producer stopped unexpectedly".to_owned());
        }
        None => {}
    }
    if error_text.is_some() {
        tracing::warn!(stop = ?stop, "harness turn ended with a runtime error");
    }
    let after = snapshot_of(root.clone()).await;
    let changes = {
        let root = root.clone();
        tokio::task::spawn_blocking(move || {
            workspace::file_changes(&root, &before, &after, &contents)
        })
        .await
        .unwrap_or_default()
    };
    for change in changes {
        emit(&tx, &cancel, change).await;
    }
    let mut text = if final_text.is_empty() {
        text_parts.concat()
    } else {
        final_text
    };
    if let Some(message) = error_text {
        text = if text.is_empty() {
            message
        } else {
            format!("{text}\n\n{message}")
        };
    }
    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    emit(
        &tx,
        &cancel,
        HarnessEventWire::Done {
            stop_reason: stop,
            text,
            native_session_id,
            elapsed_ms,
        },
    )
    .await;
}

fn redact_secrets(mut message: String, env: &[(String, SecretValue)]) -> String {
    for (_, value) in env {
        let secret = value.expose();
        if secret.len() >= MIN_REDACTED_SECRET_LEN {
            message = message.replace(secret, "[REDACTED]");
        }
    }
    message
}

type SharedStdin = Arc<tokio::sync::Mutex<Option<ChildStdin>>>;

async fn write_line(stdin: &SharedStdin, line: String) {
    let mut guard = stdin.lock().await;
    if let Some(pipe) = guard.as_mut()
        && (pipe.write_all(line.as_bytes()).await.is_err() || pipe.flush().await.is_err())
    {
        tracing::debug!("the harness process closed its stdin");
    }
}

async fn stop_process(pgid: Option<Pid>, mut child: Child, grace: Duration) {
    if let Some(pgid) = pgid {
        terminate_group(pgid, grace).await;
    }
    if tokio::time::timeout(grace + REAP_EXTRA, child.wait())
        .await
        .is_err()
    {
        tracing::warn!("a harness process did not exit after SIGKILL");
    }
}

fn pgid_of(child: &Child) -> Option<Pid> {
    child
        .id()
        .and_then(|pid| i32::try_from(pid).ok())
        .map(Pid::from_raw)
}

async fn feed_line(
    state: &mut dyn StreamState,
    value: &serde_json::Value,
    tx: &mpsc::Sender<Produced>,
    stdin: &SharedStdin,
) -> bool {
    for fed in state.feed(value) {
        match fed {
            Fed::Event(event) => {
                if tx.send(Produced::Event(event)).await.is_err() {
                    return false;
                }
            }
            Fed::Approval {
                request_id,
                tool,
                input,
            } => {
                let (reply, answer) = tokio::sync::oneshot::channel();
                if tx
                    .send(Produced::Approval { tool, input, reply })
                    .await
                    .is_err()
                {
                    return false;
                }
                let stdin = Arc::clone(stdin);
                tokio::spawn(async move {
                    let decision = answer
                        .await
                        .unwrap_or_else(|_| Decision::deny("approval was not delivered"));
                    let line = json!({
                        "type": "approval_response",
                        "id": request_id,
                        "allow": decision.allow,
                        "reason": decision.reason,
                    });
                    write_line(&stdin, format!("{line}\n")).await;
                });
            }
        }
    }
    true
}

async fn run_process(
    mut turn: ProcessTurn,
    tx: mpsc::Sender<Produced>,
    cancel: CancellationToken,
    grace: Duration,
    max_line: usize,
) -> ProducerResult {
    let mut child =
        match turn
            .launcher
            .spawn(&turn.plan, &turn.limits, &turn.cwd, &turn.home, &turn.tmp)
        {
            Ok(child) => child,
            Err(e) => return failed(e.to_string()),
        };
    let pgid = pgid_of(&child);
    let (Some(stdin), Some(stdout), Some(stderr)) =
        (child.stdin.take(), child.stdout.take(), child.stderr.take())
    else {
        stop_process(pgid, child, grace).await;
        return failed("the harness process has no pipes");
    };
    let stdin: SharedStdin = Arc::new(tokio::sync::Mutex::new(Some(stdin)));
    let tail = Arc::new(Mutex::new(StderrTail::default()));
    let stderr_tail = Arc::clone(&tail);
    let stderr_task = tokio::spawn(async move {
        let mut reader = LineReader::new(stderr, max_line);
        while let Ok(Line::Data(raw)) = reader.next_line().await {
            let text = String::from_utf8_lossy(&raw).into_owned();
            stderr_tail
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(text);
        }
    });
    let initial = std::mem::take(&mut turn.plan.stdin);
    let written = tokio::select! {
        () = cancel.cancelled() => false,
        () = write_line(&stdin, initial) => true,
    };
    if !written {
        stop_process(pgid, child, grace).await;
        return failed("cancelled");
    }
    if !turn.plan.keep_stdin_open {
        stdin.lock().await.take();
    }
    let mut reader = LineReader::new(stdout, max_line);
    loop {
        let next = tokio::select! {
            () = cancel.cancelled() => None,
            line = reader.next_line() => Some(line),
        };
        let Some(line) = next else {
            stop_process(pgid, child, grace).await;
            return failed("cancelled");
        };
        match line {
            Ok(Line::Data(raw)) => {
                let Some(value) = decode_json_line(&raw) else {
                    continue;
                };
                if !feed_line(turn.state.as_mut(), &value, &tx, &stdin).await {
                    stop_process(pgid, child, grace).await;
                    return failed("the turn was abandoned");
                }
            }
            Ok(Line::TooLong) => {
                stop_process(pgid, child, grace).await;
                return failed(format!("a JSONL line exceeded {max_line} bytes"));
            }
            Ok(Line::Eof) => break,
            Err(e) => {
                stop_process(pgid, child, grace).await;
                return failed(format!("reading the harness output failed: {}", e.kind()));
            }
        }
    }
    stdin.lock().await.take();
    let exited = tokio::select! {
        () = cancel.cancelled() => None,
        status = child.wait() => Some(status.ok().and_then(|s| s.code()).unwrap_or(-1)),
    };
    let Some(code) = exited else {
        stop_process(pgid, child, grace).await;
        return failed("cancelled");
    };
    if let Some(pgid) = pgid {
        terminate_group(pgid, grace).await;
    }
    if tokio::time::timeout(REAP_EXTRA, stderr_task).await.is_err() {
        tracing::debug!("stderr reader did not finish");
    }
    let lines = tail.lock().unwrap_or_else(PoisonError::into_inner).lines();
    ProducerResult {
        text: turn
            .state
            .finish(code, &lines)
            .map_err(|message| redact_secrets(message, &turn.plan.env)),
        native_session_id: turn.state.native_session_id(),
    }
}
