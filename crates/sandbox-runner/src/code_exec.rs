//! Code execution on the runner (design §8.23.6): the `code_exec` purpose. One request creates a
//! sandbox on a backend the operator configured, runs the code, returns stdout, stderr and the
//! files the code wrote, and deletes the sandbox. The backend is picked by name from the
//! configured set, skill files are mounted read-only, and the local backend, which cannot isolate
//! the network, runs only when the operator accepted that explicitly.

use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use axum::Extension;
use axum::Router;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use axum::routing::post;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use litellm_domain::mcp::stdio::Resources;
use litellm_domain::sandbox::harness_wire::{
    CodeExecBody, CodeExecErrorWire, CodeExecFile, CodeExecReply, PURPOSE_CODE_EXEC,
    session_instance_key,
};
use litellm_domain::sandbox::token::instance_key_digest;
use nix::fcntl::OFlag;
use nix::unistd::Pid;
use serde::Deserialize;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::sync::Semaphore;
use ulid::Ulid;

use crate::api::{ApiError, PeerIdentity, RunnerState, json_response};
use crate::backend::code_sandbox::{
    CodeOutput, CodeRun, CodeSandbox, CodeSandboxError, CodeSandboxSpec, MAX_OUTPUT_BYTES,
    SandboxHandle, TRUNCATION_MARKER, cap_output,
};
use crate::backend::e2b::{E2bBackend, E2bConfig};
use crate::backend::limits_helper::{LimitArgs, SUBCOMMAND, limit_flags};
use crate::backend::local::terminate_group;
use crate::backend::opensandbox::{OpenSandboxBackend, OpenSandboxConfig};

const MIB: u64 = 1024 * 1024;
const MAX_INPUT_BYTES: usize = 16 * 1024 * 1024;
const MAX_PATH_BYTES: usize = 256;
const NOFILE: u64 = 256;
const KILL_GRACE: Duration = Duration::from_secs(2);

fn default_max_files() -> usize {
    64
}

fn default_max_file_bytes() -> u64 {
    10 * MIB
}

fn default_max_timeout() -> u32 {
    300
}

fn default_max_concurrent() -> usize {
    8
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalCodeConfig {
    pub work_root: PathBuf,
    pub bin_dirs: Vec<PathBuf>,
    pub helper_path: Option<PathBuf>,
    pub interpreters: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub allow_unenforced_egress: bool,
}

/// The `[code_exec]` section. Without it the runner refuses every code execution request.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CodeExecConfig {
    #[serde(default = "default_max_files")]
    pub max_files: usize,
    #[serde(default = "default_max_file_bytes")]
    pub max_file_bytes: u64,
    #[serde(default = "default_max_timeout")]
    pub max_timeout_secs: u32,
    #[serde(default = "default_max_concurrent")]
    pub max_concurrent: usize,
    pub local: Option<LocalCodeConfig>,
    pub e2b: Option<E2bConfig>,
    pub opensandbox: Option<OpenSandboxConfig>,
}

pub struct LocalCodeSandbox {
    cfg: LocalCodeConfig,
    helper: PathBuf,
    limits: Resources,
    max_files: usize,
    max_file_bytes: u64,
}

fn new_id() -> String {
    Ulid::new().to_string()
}

fn make_writable(path: &Path) {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return;
    };
    if meta.file_type().is_symlink() {
        return;
    }
    let mode = if meta.is_dir() { 0o700 } else { 0o600 };
    if let Err(e) = std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)) {
        tracing::debug!(error = %e, "could not reset permissions");
    }
    if meta.is_dir()
        && let Ok(entries) = std::fs::read_dir(path)
    {
        for entry in entries.flatten() {
            make_writable(&entry.path());
        }
    }
}

fn make_read_only(path: &Path) -> std::io::Result<()> {
    let meta = std::fs::symlink_metadata(path)?;
    if meta.is_dir() {
        for entry in std::fs::read_dir(path)? {
            make_read_only(&entry?.path())?;
        }
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o555))
    } else {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o444))
    }
}

fn safe_relative(path: &str) -> Option<PathBuf> {
    if path.is_empty() || path.len() > MAX_PATH_BYTES || path.contains('\0') {
        return None;
    }
    let mut out = PathBuf::new();
    for component in Path::new(path).components() {
        match component {
            Component::Normal(part) => out.push(part),
            _ => return None,
        }
    }
    Some(out)
}

fn write_skill_files(root: &Path, files: &[(String, Vec<u8>)]) -> Result<(), CodeSandboxError> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true).mode(0o700);
    builder
        .create(root)
        .map_err(|_| CodeSandboxError::Unavailable)?;
    for (path, data) in files {
        let relative = safe_relative(path)
            .ok_or_else(|| CodeSandboxError::Rejected("file path".to_owned()))?;
        let target = root.join(relative);
        if let Some(parent) = target.parent() {
            builder
                .create(parent)
                .map_err(|_| CodeSandboxError::Unavailable)?;
        }
        std::fs::write(&target, data).map_err(|_| CodeSandboxError::Unavailable)?;
    }
    make_read_only(root).map_err(|_| CodeSandboxError::Unavailable)
}

async fn read_capped<R: tokio::io::AsyncRead + Unpin>(
    mut reader: R,
    cap: usize,
) -> (Vec<u8>, bool) {
    let mut out: Vec<u8> = Vec::new();
    let mut chunk = vec![0u8; 16 * 1024];
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) | Err(_) => return (out, false),
            Ok(read) => {
                out.extend_from_slice(chunk.get(..read).unwrap_or_default());
                if out.len() > cap {
                    out.truncate(cap);
                    return (out, true);
                }
            }
        }
    }
}

impl LocalCodeSandbox {
    pub fn new(
        cfg: LocalCodeConfig,
        limits: Resources,
        max_files: usize,
        max_file_bytes: u64,
    ) -> Result<LocalCodeSandbox, CodeSandboxError> {
        let helper = match &cfg.helper_path {
            Some(path) => path.clone(),
            None => std::env::current_exe().map_err(|_| CodeSandboxError::Unavailable)?,
        };
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true).mode(0o700);
        builder
            .create(&cfg.work_root)
            .map_err(|_| CodeSandboxError::Unavailable)?;
        Ok(LocalCodeSandbox {
            cfg,
            helper,
            limits,
            max_files,
            max_file_bytes,
        })
    }

    fn dir_of(handle: &SandboxHandle) -> Result<PathBuf, CodeSandboxError> {
        handle
            .endpoint
            .as_ref()
            .map(PathBuf::from)
            .ok_or(CodeSandboxError::Unavailable)
    }

    fn resolve(&self, program: &str) -> Option<PathBuf> {
        if program.is_empty() || program.contains('/') {
            return None;
        }
        self.cfg
            .bin_dirs
            .iter()
            .map(|dir| dir.join(program))
            .find(|path| path.is_file())
    }

    fn collect_files(
        work: &Path,
        max_files: usize,
        max_file_bytes: u64,
    ) -> (Vec<(String, Vec<u8>)>, Vec<String>) {
        let mut files = Vec::new();
        let mut refused = Vec::new();
        let mut total = 0usize;
        let mut stack = vec![work.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            paths.sort();
            for path in paths {
                let Ok(meta) = std::fs::symlink_metadata(&path) else {
                    continue;
                };
                if meta.is_dir() {
                    stack.push(path);
                    continue;
                }
                let Some(name) = path
                    .strip_prefix(work)
                    .ok()
                    .and_then(|p| p.to_str())
                    .map(str::to_owned)
                else {
                    continue;
                };
                if !meta.is_file() {
                    continue;
                }
                let fits = meta.len() <= max_file_bytes
                    && files.len() < max_files
                    && total.saturating_add(usize::try_from(meta.len()).unwrap_or(usize::MAX))
                        <= MAX_OUTPUT_BYTES;
                if !fits {
                    refused.push(name);
                    continue;
                }
                match read_regular_capped(&path, max_file_bytes) {
                    Some(data) => {
                        total = total.saturating_add(data.len());
                        files.push((name, data));
                    }
                    None => refused.push(name),
                }
            }
        }
        (files, refused)
    }
}

pub fn read_regular_capped(path: &Path, max_bytes: u64) -> Option<Vec<u8>> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags((OFlag::O_NOFOLLOW | OFlag::O_NONBLOCK).bits())
        .open(path)
        .ok()?;
    if !file.metadata().ok()?.is_file() {
        return None;
    }
    let mut data = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut data)
        .ok()?;
    (u64::try_from(data.len()).ok()? <= max_bytes).then_some(data)
}

#[async_trait]
impl CodeSandbox for LocalCodeSandbox {
    fn name(&self) -> &'static str {
        "local"
    }

    async fn create(&self, spec: &CodeSandboxSpec) -> Result<SandboxHandle, CodeSandboxError> {
        if !self.cfg.allow_unenforced_egress {
            return Err(CodeSandboxError::Unsupported(
                "the local backend cannot isolate the network".to_owned(),
            ));
        }
        let dir = self.cfg.work_root.join(new_id());
        let work = dir.join("work");
        let skills = dir.join("skills");
        let files = spec.files.clone();
        let target = dir.clone();
        tokio::task::spawn_blocking(move || {
            let mut builder = std::fs::DirBuilder::new();
            builder.recursive(true).mode(0o700);
            let made = builder
                .create(&work)
                .map_err(|_| CodeSandboxError::Unavailable)
                .and_then(|()| write_skill_files(&skills, &files));
            if made.is_err() {
                make_writable(&dir);
                if let Err(e) = std::fs::remove_dir_all(&dir) {
                    tracing::debug!(error = %e, "could not clean up a failed code sandbox");
                }
            }
            made
        })
        .await
        .map_err(|_| CodeSandboxError::Unavailable)??;
        Ok(SandboxHandle {
            id: target
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_owned(),
            endpoint: Some(target.display().to_string()),
            access: Vec::new(),
        })
    }

    async fn run(
        &self,
        handle: &SandboxHandle,
        run: &CodeRun,
    ) -> Result<CodeOutput, CodeSandboxError> {
        let dir = Self::dir_of(handle)?;
        let argv = self.cfg.interpreters.get(&run.language).ok_or_else(|| {
            CodeSandboxError::Unsupported(format!("no interpreter for {}", run.language))
        })?;
        let program = argv.first().and_then(|p| self.resolve(p)).ok_or_else(|| {
            CodeSandboxError::Unsupported("interpreter is not installed".to_owned())
        })?;
        let work = dir.join("work");
        let limits = LimitArgs {
            cpu_secs: run.timeout.as_secs().max(1),
            address_space_bytes: u64::from(self.limits.memory_mib) * MIB,
            nproc: u64::from(self.limits.pids),
            nofile: NOFILE,
            fsize_bytes: u64::from(self.limits.tmp_disk_mib) * MIB,
        };
        let mut child = Command::new(&self.helper)
            .arg(SUBCOMMAND)
            .args(limit_flags(&limits))
            .arg("--")
            .arg(&program)
            .args(argv.iter().skip(1))
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("HOME", &work)
            .env("TMPDIR", &work)
            .env("LITELLM_SKILLS_DIR", dir.join("skills"))
            .current_dir(&work)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0)
            .kill_on_drop(true)
            .spawn()
            .map_err(|_| CodeSandboxError::Unavailable)?;
        let pgid = child
            .id()
            .and_then(|pid| i32::try_from(pid).ok())
            .map(Pid::from_raw);
        let (Some(mut stdin), Some(stdout), Some(stderr)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            return Err(CodeSandboxError::Unavailable);
        };
        let code = run.code.clone().into_bytes();
        let writer = tokio::spawn(async move {
            if stdin.write_all(&code).await.is_err() {
                tracing::debug!("the interpreter closed its stdin early");
            }
        });
        let out_task = tokio::spawn(read_capped(stdout, MAX_OUTPUT_BYTES));
        let err_task = tokio::spawn(read_capped(stderr, MAX_OUTPUT_BYTES));
        let started = Instant::now();
        let status = tokio::time::timeout(run.timeout, child.wait()).await;
        let timed_out = status.is_err();
        if let Some(pgid) = pgid {
            terminate_group(pgid, KILL_GRACE).await;
        }
        if timed_out && child.wait().await.is_err() {
            tracing::debug!("could not reap the interpreter");
        }
        writer.abort();
        let (out, out_cut) = out_task.await.unwrap_or_default();
        let (err, err_cut) = err_task.await.unwrap_or_default();
        let (stdout, stderr, capped) = cap_output(
            String::from_utf8_lossy(&out).into_owned(),
            String::from_utf8_lossy(&err).into_owned(),
        );
        let mut stdout = stdout;
        if (out_cut || err_cut) && !capped {
            stdout.push_str(TRUNCATION_MARKER);
        }
        let error = match status {
            Err(_) => Some((
                "Timeout".to_owned(),
                format!("the code ran past {} seconds", run.timeout.as_secs()),
            )),
            Ok(Ok(exit)) if !exit.success() => Some((
                "ExitCode".to_owned(),
                exit.code().map_or_else(
                    || "killed by a signal".to_owned(),
                    |c| format!("exit code {c}"),
                ),
            )),
            Ok(Err(_)) => Some((
                "WaitFailed".to_owned(),
                "could not wait for the code".to_owned(),
            )),
            Ok(Ok(_)) => None,
        };
        tracing::debug!(
            elapsed_ms = started.elapsed().as_millis(),
            "local code run finished"
        );
        let (max_files, max_file_bytes) = (self.max_files, self.max_file_bytes);
        let (files, files_refused) = tokio::task::spawn_blocking(move || {
            LocalCodeSandbox::collect_files(&work, max_files, max_file_bytes)
        })
        .await
        .unwrap_or_default();
        Ok(CodeOutput {
            stdout,
            stderr,
            error,
            truncated: capped || out_cut || err_cut,
            files,
            files_refused,
        })
    }

    async fn delete(&self, handle: &SandboxHandle) -> Result<bool, CodeSandboxError> {
        let dir = Self::dir_of(handle)?;
        if !dir.starts_with(&self.cfg.work_root) || tokio::fs::metadata(&dir).await.is_err() {
            return Ok(false);
        }
        let target = dir.clone();
        tokio::task::spawn_blocking(move || {
            make_writable(&target);
            std::fs::remove_dir_all(&target)
        })
        .await
        .map_err(|_| CodeSandboxError::Unavailable)?
        .map_err(|_| CodeSandboxError::Unavailable)?;
        Ok(true)
    }
}

pub struct CodeExecRuntime {
    backends: HashMap<String, Arc<dyn CodeSandbox>>,
    max_files: usize,
    max_file_bytes: u64,
    max_timeout_secs: u32,
    permits: Semaphore,
}

impl CodeExecRuntime {
    pub fn new(
        cfg: CodeExecConfig,
        limits: Resources,
    ) -> Result<CodeExecRuntime, CodeSandboxError> {
        if cfg.max_files == 0
            || cfg.max_file_bytes == 0
            || cfg.max_timeout_secs == 0
            || cfg.max_concurrent == 0
        {
            return Err(CodeSandboxError::Rejected("code_exec limits".to_owned()));
        }
        let mut backends: HashMap<String, Arc<dyn CodeSandbox>> = HashMap::new();
        if let Some(local) = cfg.local {
            let backend = LocalCodeSandbox::new(local, limits, cfg.max_files, cfg.max_file_bytes)?;
            backends.insert("local".to_owned(), Arc::new(backend));
        }
        if let Some(e2b) = cfg.e2b {
            backends.insert("e2b".to_owned(), Arc::new(E2bBackend::new(e2b)));
        }
        if let Some(opensandbox) = cfg.opensandbox {
            backends.insert(
                "opensandbox".to_owned(),
                Arc::new(OpenSandboxBackend::new(opensandbox)),
            );
        }
        Ok(CodeExecRuntime {
            backends,
            max_files: cfg.max_files,
            max_file_bytes: cfg.max_file_bytes,
            max_timeout_secs: cfg.max_timeout_secs,
            permits: Semaphore::new(cfg.max_concurrent),
        })
    }

    fn decode_files(&self, files: &[CodeExecFile]) -> Result<Vec<(String, Vec<u8>)>, ApiError> {
        if files.len() > self.max_files {
            return Err(ApiError::BadRequest("too_many_files"));
        }
        let mut total = 0usize;
        let mut out = Vec::with_capacity(files.len());
        for file in files {
            safe_relative(&file.path).ok_or(ApiError::BadRequest("file_path"))?;
            let data = STANDARD
                .decode(&file.content_b64)
                .map_err(|_| ApiError::BadRequest("file_content"))?;
            total = total.saturating_add(data.len());
            if u64::try_from(data.len()).unwrap_or(u64::MAX) > self.max_file_bytes
                || total > MAX_INPUT_BYTES
            {
                return Err(ApiError::BadRequest("file_too_large"));
            }
            out.push((file.path.clone(), data));
        }
        Ok(out)
    }

    pub async fn execute(&self, body: &CodeExecBody) -> Result<CodeExecReply, ApiError> {
        let backend = self
            .backends
            .get(&body.backend)
            .ok_or(ApiError::BadRequest("backend_unavailable"))?;
        let language_ok = !body.language.is_empty()
            && body.language.len() <= 16
            && body
                .language
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
        if !language_ok
            || body.code.is_empty()
            || body.code.len() > MAX_INPUT_BYTES
            || body.timeout_secs == 0
            || body.timeout_secs > self.max_timeout_secs
        {
            return Err(ApiError::BadRequest("execution_fields"));
        }
        let files = self.decode_files(&body.files)?;
        let _permit = self
            .permits
            .try_acquire()
            .map_err(|_| ApiError::Unavailable("code_exec_capacity"))?;
        let timeout = Duration::from_secs(u64::from(body.timeout_secs));
        let started = Instant::now();
        let handle = backend
            .create(&CodeSandboxSpec {
                template: None,
                timeout,
                allow_network: body.allow_network,
                files,
            })
            .await
            .map_err(sandbox_failure)?;
        let ran = backend
            .run(
                &handle,
                &CodeRun {
                    language: body.language.clone(),
                    code: body.code.clone(),
                    timeout,
                },
            )
            .await;
        if let Err(e) = backend.delete(&handle).await {
            tracing::warn!(backend = backend.name(), error = %e, "could not delete a code sandbox");
        }
        let output = ran.map_err(sandbox_failure)?;
        Ok(CodeExecReply {
            stdout: output.stdout,
            stderr: output.stderr,
            error: output
                .error
                .map(|(name, value)| CodeExecErrorWire { name, value }),
            truncated: output.truncated,
            files: output
                .files
                .into_iter()
                .map(|(path, data)| CodeExecFile {
                    path,
                    content_b64: STANDARD.encode(data),
                })
                .collect(),
            files_refused: output.files_refused,
            elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        })
    }
}

fn sandbox_failure(error: CodeSandboxError) -> ApiError {
    match error {
        CodeSandboxError::Unavailable => ApiError::Unavailable("sandbox_backend_unavailable"),
        CodeSandboxError::Unsupported(_) => ApiError::BadRequest("unsupported_request"),
        CodeSandboxError::Rejected(_) => ApiError::Gateway("sandbox_backend_rejected"),
    }
}

async fn execute(
    State(state): State<Arc<RunnerState>>,
    Extension(_peer): Extension<PeerIdentity>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let runtime = state
        .code_exec
        .as_ref()
        .ok_or(ApiError::BadRequest("purpose_unsupported"))?;
    let body: CodeExecBody =
        serde_json::from_slice(&body).map_err(|_| ApiError::BadRequest("body_invalid"))?;
    let id = body
        .execution_id
        .parse::<Ulid>()
        .map_err(|_| ApiError::BadRequest("execution_id"))?;
    let claims = state.authorize(&headers)?;
    let key = session_instance_key(id);
    let matches = claims.purpose == PURPOSE_CODE_EXEC
        && claims.org == body.org
        && claims.server_id == key.server
        && claims.spec_version == key.spec_version
        && claims.instance_key == instance_key_digest(&key);
    if !matches {
        return Err(ApiError::Forbidden("claims_mismatch"));
    }
    let reply = runtime.execute(&body).await?;
    Ok(json_response(StatusCode::OK, &reply))
}

pub fn routes() -> Router<Arc<RunnerState>> {
    Router::new().route(
        litellm_domain::sandbox::harness_wire::CODE_EXEC_PATH,
        post(execute),
    )
}
