//! Parsing a PDF in a child process (design §8.23.8): the one way to stop a parse that will not
//! end is to kill the process that runs it. A child is started per parse through a shell wrapper
//! that sets what resource limits the platform honors, it gets the document on stdin and answers
//! with one JSON line on stdout.
//!
//! The wrapper is best effort: `ulimit -v` bounds the address space on Linux and is ignored by
//! macOS, `ulimit -t` bounds CPU time on both, the child has an empty environment, no core file
//! and `/` as its working directory. There is no network or file system sandbox: that needs a
//! platform facility (seccomp, landlock, sandbox-exec) that std::process cannot set up.

use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, ExitCode, Stdio};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use litellm_ports::documents::DocError;
use serde::{Deserialize, Serialize};

const WRAPPER: &str =
    "ulimit -c 0; ulimit -v \"$1\" 2>/dev/null; ulimit -t \"$2\" 2>/dev/null; shift 2; exec \"$@\"";
const SHELL: &str = "/bin/sh";
const REAP_WAIT: Duration = Duration::from_secs(2);

/// How a parse child is started.
#[derive(Debug, Clone)]
pub struct PdfWorker {
    pub program: PathBuf,
    pub args: Vec<String>,
    /// `ulimit -v`, in KiB.
    pub memory_limit_kib: u64,
    /// `ulimit -t`, in seconds of CPU time.
    pub cpu_seconds: u64,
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

/// The entry of the worker program: reads a PDF from stdin, prints one JSON answer.
pub fn run_worker(max_pages: usize, max_chars: usize) -> ExitCode {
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
        .env_clear()
        .current_dir("/")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
}

fn kill_and_reap(child: &Mutex<Child>) {
    let mut child = child.lock().unwrap_or_else(PoisonError::into_inner);
    if matches!(child.try_wait(), Ok(None)) && child.kill().is_err() {
        tracing::error!(event = "pdf_worker_kill_failed");
    }
    let deadline = Instant::now() + REAP_WAIT;
    while matches!(child.try_wait(), Ok(None)) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Runs one parse in a child. The child is killed and reaped when the time is up, so the parse
/// cannot outlive the call; the caller holds its permits until this returns.
pub(crate) async fn parse(
    worker: &PdfWorker,
    bytes: bytes::Bytes,
    max_pages: usize,
    max_chars: usize,
    budget: Duration,
) -> Result<String, DocError> {
    let mut child = spawn(worker, max_pages, max_chars).map_err(|error| {
        tracing::error!(event = "pdf_worker_spawn_failed", %error);
        DocError::Failed
    })?;
    let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
        return Err(DocError::Failed);
    };
    let child = Arc::new(Mutex::new(child));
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
    let reaper = Arc::clone(&child);
    if tokio::task::spawn_blocking(move || kill_and_reap(&reaper))
        .await
        .is_err()
    {
        tracing::error!(event = "pdf_worker_reap_failed");
    }
    let Ok(joined) = outcome else {
        return Err(DocError::Timeout);
    };
    let Ok((read, _, out)) = joined else {
        return Err(DocError::Failed);
    };
    read.map_err(|_| DocError::Failed)?;
    let finished = child
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .try_wait();
    if !matches!(finished, Ok(Some(status)) if status.success()) {
        return Err(DocError::Failed);
    }
    match serde_json::from_slice::<Answer>(&out) {
        Ok(Answer::Ok(text)) => Ok(text),
        Ok(Answer::Err(failure)) => Err(failure.into()),
        Err(_) => Err(DocError::Failed),
    }
}
