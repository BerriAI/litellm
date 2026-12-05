//! Parsing a PDF in a child process (design §8.23.8): the one way to stop a parse that will not
//! end is to kill the process that runs it. A child is started per parse through a shell wrapper
//! that sets what resource limits the platform honors, it gets the document on stdin and answers
//! with one JSON line on stdout.
//!
//! The wrapper is best effort: `ulimit -v` bounds the address space on Linux and is ignored by
//! macOS, `ulimit -t` bounds CPU time on both, the child has an empty environment, no core file
//! and `/` as its working directory. The child leads its own process group, and the whole group
//! is killed when the time is up or the call is dropped.
//!
//! On Linux the worker sandboxes itself with landlock before it reads the document: every file
//! system access is handled with no path allowed (the document comes on stdin, the answer goes to
//! stdout, nothing is opened), and TCP bind and connect are denied where the kernel's landlock ABI
//! has network rights (4 and up). A kernel that cannot apply landlock makes the worker refuse to
//! run ([`SandboxMode::Required`], the default) unless the operator chose
//! [`SandboxMode::BestEffort`]. Other platforms have no sandbox; the gateway logs a WARN at startup.

use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, ExitCode, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use litellm_ports::documents::DocError;
use nix::errno::Errno;
use nix::sys::signal::{Signal, killpg};
use nix::unistd::Pid;
use serde::{Deserialize, Serialize};
use tokio::sync::OwnedSemaphorePermit;

const WRAPPER: &str =
    "ulimit -c 0; ulimit -v \"$1\" 2>/dev/null; ulimit -t \"$2\" 2>/dev/null; shift 2; exec \"$@\"";
const SHELL: &str = "/bin/sh";
const REAP_WAIT: Duration = Duration::from_secs(2);
const POLL: Duration = Duration::from_millis(10);
/// The exit status of a worker that refuses to run without its sandbox (`EX_CONFIG`).
pub const SANDBOX_REFUSED_EXIT: u8 = 78;
/// The address `--check-sandbox` tries to connect to: the loopback discard port, refused or
/// answered when TCP is allowed, denied by landlock otherwise.
const CHECK_CONNECT: ([u8; 4], u16) = ([127, 0, 0, 1], 9);
const CHECK_CONNECT_TIMEOUT: Duration = Duration::from_secs(1);

/// How a parse child is started.
#[derive(Debug, Clone)]
pub struct PdfWorker {
    pub program: PathBuf,
    /// Given to `program` ahead of the fixed `--max-pages`, `--max-chars` and `--sandbox` flags,
    /// which come from the call's limits and the sandbox mode. The worker program fails on a
    /// value flag given twice, so these never stand in for the fixed ones.
    pub args: Vec<String>,
    /// `ulimit -v`, in KiB.
    pub memory_limit_kib: u64,
    /// `ulimit -t`, in seconds of CPU time.
    pub cpu_seconds: u64,
    /// Passed to the worker as `--sandbox <flag>`.
    pub sandbox: SandboxMode,
}

/// Whether the worker may parse when the kernel cannot apply its sandbox
/// (`rag.pdf_worker_require_sandbox`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandboxMode {
    /// The worker refuses to run (exit [`SANDBOX_REFUSED_EXIT`]) when landlock is not enforced.
    Required,
    /// The worker applies what the kernel supports and runs without it otherwise.
    BestEffort,
}

impl SandboxMode {
    /// The value of the worker's `--sandbox` flag.
    pub fn flag(self) -> &'static str {
        match self {
            SandboxMode::Required => "required",
            SandboxMode::BestEffort => "best_effort",
        }
    }

    /// The mode a `--sandbox` value names; an unknown value is `None`.
    pub fn from_flag(flag: &str) -> Option<SandboxMode> {
        match flag {
            "required" => Some(SandboxMode::Required),
            "best_effort" => Some(SandboxMode::BestEffort),
            _ => None,
        }
    }

    /// Whether the worker may go on with what the kernel enforced.
    pub fn admits(self, enforcement: Enforcement) -> bool {
        self == SandboxMode::BestEffort || enforcement != Enforcement::None
    }
}

/// What the kernel enforced of the sandbox the worker asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Enforcement {
    /// Every requested right is handled.
    Full,
    /// The kernel's landlock ABI lacks some rights (TCP below ABI 4); the rest is enforced.
    Partial,
    /// No sandbox: landlock is missing or disabled, or the platform is not Linux.
    None,
}

/// What `--check-sandbox` found once inside the sandbox, printed as one JSON line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxReport {
    pub enforcement: Enforcement,
    /// Listing `/` was denied.
    pub read_denied: bool,
    /// Creating a file in the temporary directory was denied.
    pub write_denied: bool,
    /// A TCP connect to the loopback was denied.
    pub connect_denied: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Answer {
    Ok(String),
    Err(Failure),
}

#[derive(Serialize, Deserialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
enum Failure {
    Malformed,
    TooManyPages,
    TextTooLong,
    Failed,
}

impl From<DocError> for Failure {
    fn from(error: DocError) -> Failure {
        match error {
            DocError::Malformed => Failure::Malformed,
            DocError::TooManyPages => Failure::TooManyPages,
            DocError::TextTooLong => Failure::TextTooLong,
            _ => Failure::Failed,
        }
    }
}

impl From<Failure> for DocError {
    fn from(failure: Failure) -> DocError {
        match failure {
            Failure::Malformed => DocError::Malformed,
            Failure::TooManyPages => DocError::TooManyPages,
            Failure::TextTooLong => DocError::TextTooLong,
            Failure::Failed => DocError::Failed,
        }
    }
}

/// The entry of the worker program: enters the sandbox, reads a PDF from stdin, prints one JSON
/// answer. Without the sandbox `mode` requires, it exits [`SANDBOX_REFUSED_EXIT`] before reading.
pub fn run_worker(max_pages: usize, max_chars: usize, mode: SandboxMode) -> ExitCode {
    if enter_sandbox(mode).is_none() {
        return ExitCode::from(SANDBOX_REFUSED_EXIT);
    }
    let mut bytes = Vec::new();
    if std::io::stdin().read_to_end(&mut bytes).is_err() {
        return ExitCode::FAILURE;
    }
    let answer = match crate::pdf::extract(&bytes, max_pages, max_chars) {
        Ok(text) => Answer::Ok(text),
        Err(error) => Answer::Err(error.into()),
    };
    let Ok(line) = serde_json::to_vec(&answer) else {
        return ExitCode::FAILURE;
    };
    let mut out = std::io::stdout().lock();
    if out.write_all(&line).and_then(|()| out.flush()).is_err() {
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

/// `litellm-pdf-worker --check-sandbox`: enters the sandbox as a parse does, tries to list `/`, to
/// create a file in the temporary directory and to connect to the loopback, and prints what was
/// denied as one [`SandboxReport`] line. Exits [`SANDBOX_REFUSED_EXIT`] when `mode` refuses.
pub fn check_sandbox(mode: SandboxMode) -> ExitCode {
    let Some(enforcement) = enter_sandbox(mode) else {
        return ExitCode::from(SANDBOX_REFUSED_EXIT);
    };
    let read_denied = denied(std::fs::read_dir("/").map(drop));
    let probe =
        std::env::temp_dir().join(format!("litellm-pdf-worker-check-{}", std::process::id()));
    let created = std::fs::File::create(&probe).map(drop);
    if created.is_ok() && std::fs::remove_file(&probe).is_err() {
        return ExitCode::FAILURE;
    }
    let connect =
        TcpStream::connect_timeout(&SocketAddr::from(CHECK_CONNECT), CHECK_CONNECT_TIMEOUT);
    let report = SandboxReport {
        enforcement,
        read_denied,
        write_denied: denied(created),
        connect_denied: denied(connect.map(drop)),
    };
    let Ok(line) = serde_json::to_vec(&report) else {
        return ExitCode::FAILURE;
    };
    let mut out = std::io::stdout().lock();
    if out.write_all(&line).and_then(|()| out.flush()).is_err() {
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn denied(result: std::io::Result<()>) -> bool {
    matches!(result, Err(error) if error.kind() == ErrorKind::PermissionDenied)
}

/// Applies the platform's sandbox to this process and returns what the kernel enforced, or `None`
/// when `mode` refuses to run with that.
#[cfg(target_os = "linux")]
fn enter_sandbox(mode: SandboxMode) -> Option<Enforcement> {
    let enforcement = restrict_self();
    mode.admits(enforcement).then_some(enforcement)
}

/// No sandbox facility outside Linux: the worker runs as it is (development only; the gateway
/// logs `pdf_worker_unsandboxed` at startup).
#[cfg(not(target_os = "linux"))]
fn enter_sandbox(_mode: SandboxMode) -> Option<Enforcement> {
    Some(Enforcement::None)
}

/// Handles every file system right and the TCP rights of the newest ABI this crate knows, with
/// no rule that allows any of them, and restricts this process. Rights the kernel's ABI lacks
/// are dropped (best effort), which the status reports as partial; a kernel without landlock,
/// or an error, is no enforcement.
#[cfg(target_os = "linux")]
fn restrict_self() -> Enforcement {
    use landlock::{ABI, Access, AccessFs, AccessNet, Ruleset, RulesetAttr, RulesetStatus};
    let abi = ABI::V6;
    let status = Ruleset::default()
        .handle_access(AccessFs::from_all(abi))
        .and_then(|ruleset| ruleset.handle_access(AccessNet::from_all(abi)))
        .and_then(|ruleset| ruleset.create())
        .and_then(|ruleset| ruleset.restrict_self());
    match status {
        Ok(status) if matches!(status.ruleset, RulesetStatus::FullyEnforced) => Enforcement::Full,
        Ok(status) if matches!(status.ruleset, RulesetStatus::PartiallyEnforced) => {
            Enforcement::Partial
        }
        _ => Enforcement::None,
    }
}

fn spawn(worker: &PdfWorker, max_pages: usize, max_chars: usize) -> std::io::Result<Child> {
    Command::new(SHELL)
        .arg("-c")
        .arg(WRAPPER)
        .arg("pdf-worker")
        .arg(worker.memory_limit_kib.to_string())
        .arg(worker.cpu_seconds.to_string())
        .arg(&worker.program)
        .args(&worker.args)
        .arg("--max-pages")
        .arg(max_pages.to_string())
        .arg("--max-chars")
        .arg(max_chars.to_string())
        .arg("--sandbox")
        .arg(worker.sandbox.flag())
        .env_clear()
        .current_dir("/")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .process_group(0)
        .spawn()
}

/// Kills the process group `child` leads (it is started with `process_group(0)`), so whatever it
/// started dies with it. Called only while `child` is not reaped, so its pid still names its own
/// group and no other; a group already gone (`ESRCH`) is fine.
fn kill_group(child: &mut Child) {
    let group = i32::try_from(child.id()).map(Pid::from_raw);
    match group.map(|pgid| killpg(pgid, Signal::SIGKILL)) {
        Ok(Ok(()) | Err(Errno::ESRCH)) => {}
        _ => {
            tracing::error!(event = "pdf_worker_group_kill_failed");
            if child.kill().is_err() {
                tracing::error!(event = "pdf_worker_kill_failed");
            }
        }
    }
}

type Permits = (OwnedSemaphorePermit, OwnedSemaphorePermit);

/// Ends `child` and returns its exit status. Unless `kill_now`, the child gets `REAP_WAIT` to
/// exit on its own first (it has closed its output but may not have exited yet). A child that is
/// killed (out of time, dropped, or still running after the grace) is killed with its whole group.
fn end(child: &mut Child, kill_now: bool) -> Option<ExitStatus> {
    let grace = Instant::now() + REAP_WAIT;
    while !kill_now && matches!(child.try_wait(), Ok(None)) && Instant::now() < grace {
        std::thread::sleep(POLL);
    }
    // With `kill_now` nothing has waited on the child yet; otherwise `Ok(None)` says it is not
    // reaped. Either way its pid still names its group.
    if kill_now || matches!(child.try_wait(), Ok(None)) {
        kill_group(child);
    }
    let deadline = Instant::now() + REAP_WAIT;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Some(status),
            Ok(None) if Instant::now() < deadline => std::thread::sleep(POLL),
            _ => {
                tracing::error!(event = "pdf_worker_reap_failed");
                return None;
            }
        }
    }
}

/// A running child and the permits that pay for it. However its owner ends, whether it finishes,
/// runs out of time or is dropped with its future, the child is killed and reaped before the
/// permits are released.
struct Running {
    child: Option<Child>,
    permits: Option<Permits>,
}

impl Running {
    fn finish(mut self, kill_now: bool) -> Option<ExitStatus> {
        let mut child = self.child.take()?;
        let status = end(&mut child, kill_now);
        drop(self.permits.take());
        status
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            end(&mut child, true);
        }
        drop(self.permits.take());
    }
}

/// Runs one parse in a child, which cannot outlive the call: it is killed and reaped when the time
/// is up and when the call is dropped. `permits` come back only after the child is reaped.
pub(crate) async fn parse(
    worker: &PdfWorker,
    bytes: bytes::Bytes,
    max_pages: usize,
    max_chars: usize,
    budget: Duration,
    permits: Permits,
) -> Result<String, DocError> {
    let child = spawn(worker, max_pages, max_chars).map_err(|error| {
        tracing::error!(event = "pdf_worker_spawn_failed", %error);
        DocError::Failed
    })?;
    let mut running = Running {
        child: Some(child),
        permits: Some(permits),
    };
    let pipes = running
        .child
        .as_mut()
        .and_then(|child| Some((child.stdin.take()?, child.stdout.take()?)));
    let Some((stdin, stdout)) = pipes else {
        return Err(DocError::Failed);
    };
    let reply_cap =
        u64::try_from(max_chars.saturating_mul(6).saturating_add(4096)).unwrap_or(u64::MAX);
    let io = tokio::task::spawn_blocking(move || {
        let writer = std::thread::spawn(move || {
            let mut stdin = stdin;
            stdin.write_all(&bytes)
        });
        let mut out = Vec::new();
        let read = stdout.take(reply_cap).read_to_end(&mut out);
        let wrote = writer.join();
        (read, wrote, out)
    });
    let outcome = tokio::time::timeout(budget, io).await;
    let timed_out = outcome.is_err();
    let status = match tokio::task::spawn_blocking(move || running.finish(timed_out)).await {
        Ok(status) => status,
        Err(error) => {
            tracing::error!(event = "pdf_worker_finish_failed", %error);
            None
        }
    };
    let Ok(joined) = outcome else {
        return Err(DocError::Timeout);
    };
    let Ok((read, _, out)) = joined else {
        return Err(DocError::Failed);
    };
    read.map_err(|_| DocError::Failed)?;
    if status.and_then(|status| status.code()) == Some(i32::from(SANDBOX_REFUSED_EXIT)) {
        tracing::error!(
            event = "pdf_worker_sandbox_unavailable",
            "the kernel cannot apply the PDF worker's landlock sandbox and \
             rag.pdf_worker_require_sandbox is on; the parse is refused"
        );
    }
    if !matches!(status, Some(status) if status.success()) {
        return Err(DocError::Failed);
    }
    match serde_json::from_slice::<Answer>(&out) {
        Ok(Answer::Ok(text)) => Ok(text),
        Ok(Answer::Err(failure)) => Err(failure.into()),
        Err(_) => Err(DocError::Failed),
    }
}
