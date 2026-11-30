//! The local backend (development only, OD-3): an empty environment plus an explicit allowlist,
//! argv executed without a shell, one process group per instance, a private working directory and
//! rlimits applied by the `exec-limited` helper. It promises no filesystem or network isolation,
//! so a spec with egress targets is refused unless the operator accepts that explicitly.

use std::collections::{HashMap, HashSet};
use std::os::unix::fs::DirBuilderExt;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use litellm_domain::ids::InstanceId;
use litellm_domain::mcp::stdio::Runtime;
use nix::errno::Errno;
use nix::sys::signal::{Signal, killpg};
use nix::unistd::Pid;
use tokio::process::Command;
use tokio::sync::oneshot;

use super::limits_helper::{LimitArgs, SUBCOMMAND, limit_flags};
use super::{BackendError, EnvMap, ResolvedSpec, SandboxBackend, StartedProcess};
use crate::config::LocalConfig;

const POLL: Duration = Duration::from_millis(50);
const NOFILE: u64 = 256;
const MIB: u64 = 1024 * 1024;

#[derive(Debug)]
pub struct LocalBackend {
    work_root: PathBuf,
    command_dirs: Vec<PathBuf>,
    helper: PathBuf,
    allow_unenforced_egress: bool,
    held: Arc<Mutex<HashMap<String, InstanceId>>>,
}

impl LocalBackend {
    pub fn new(config: &LocalConfig) -> Result<LocalBackend, BackendError> {
        let helper = match &config.helper_path {
            Some(path) => path.clone(),
            None => std::env::current_exe().map_err(|e| BackendError::Failed(e.to_string()))?,
        };
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true).mode(0o700);
        builder
            .create(&config.work_root)
            .map_err(|e| BackendError::Failed(format!("work_root: {e}")))?;
        Ok(LocalBackend {
            work_root: config.work_root.clone(),
            command_dirs: config.command_dirs.clone(),
            helper,
            allow_unenforced_egress: config.allow_unenforced_egress,
            held: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    fn workdir(&self, instance: InstanceId) -> PathBuf {
        self.work_root.join(instance.to_string())
    }

    fn resolve(&self, command: &str) -> Option<PathBuf> {
        self.command_dirs
            .iter()
            .map(|dir| dir.join(command))
            .find(|path| path.is_file())
    }

    fn remove_workdir(&self, instance: InstanceId) {
        let dir = self.workdir(instance);
        if let Err(e) = std::fs::remove_dir_all(&dir)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!(instance = %instance, "could not remove the instance working directory");
        }
    }

    /// Whether the group `pgid` is the one this runner started. A leader that is gone while its
    /// group lives is ours, since a pid is never reused while it names a process group. A live
    /// leader is ours only when its start time is the recorded one, which guards against pid reuse.
    async fn is_ours(&self, pgid: Pid, backend_ref: &str) -> bool {
        match start_time_of(pgid).await {
            None => true,
            Some(now) => recorded_start(backend_ref) == Some(now.as_str()),
        }
    }

    fn is_held(&self, backend_ref: &str) -> bool {
        self.held
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains_key(backend_ref)
    }
}

fn pgid_of(backend_ref: &str) -> Option<Pid> {
    backend_ref
        .strip_prefix("local:")
        .and_then(|raw| {
            raw.split_once('@')
                .map_or(raw, |(pid, _)| pid)
                .parse::<i32>()
                .ok()
        })
        .filter(|pid| *pid > 1)
        .map(Pid::from_raw)
}

fn recorded_start(backend_ref: &str) -> Option<&str> {
    backend_ref
        .strip_prefix("local:")
        .and_then(|raw| raw.split_once('@'))
        .map(|(_, started)| started)
        .filter(|started| !started.is_empty())
}

fn group_alive(pgid: Pid) -> bool {
    !matches!(killpg(pgid, None), Err(Errno::ESRCH))
}

pub(crate) async fn terminate_group(pgid: Pid, grace: Duration) {
    if killpg(pgid, Signal::SIGTERM).is_err() {
        return;
    }
    let deadline = tokio::time::Instant::now() + grace;
    while group_alive(pgid) && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(POLL).await;
    }
    if group_alive(pgid)
        && let Err(e) = killpg(pgid, Signal::SIGKILL)
        && e != Errno::ESRCH
    {
        tracing::warn!("SIGKILL of a process group failed");
    }
}

async fn start_time_of(pid: Pid) -> Option<String> {
    let out = Command::new("ps")
        .args(["-o", "lstart=", "-p", &pid.as_raw().to_string()])
        .output()
        .await
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    (out.status.success() && !text.is_empty()).then_some(text)
}

#[async_trait]
impl SandboxBackend for LocalBackend {
    fn name(&self) -> &'static str {
        "local"
    }

    async fn start(
        &self,
        instance: InstanceId,
        spec: &ResolvedSpec,
        env: EnvMap,
    ) -> Result<StartedProcess, BackendError> {
        if matches!(spec.spec.runtime, Runtime::Image { .. }) {
            return Err(BackendError::Unsupported(
                "the local backend has no image runtime".to_owned(),
            ));
        }
        if !spec.egress.is_empty() {
            if !self.allow_unenforced_egress {
                return Err(BackendError::Unsupported(
                    "the local backend cannot enforce egress".to_owned(),
                ));
            }
            tracing::warn!(instance = %instance, "starting with egress targets that the local backend does not enforce");
        }
        let program = self.resolve(&spec.spec.command).ok_or_else(|| {
            BackendError::Unsupported(
                "the command is not installed for the local backend".to_owned(),
            )
        })?;
        let dir = self.workdir(instance);
        let mut builder = std::fs::DirBuilder::new();
        builder.mode(0o700);
        builder
            .create(&dir)
            .map_err(|e| BackendError::Start(format!("working directory: {e}")))?;
        let resources = &spec.spec.resources;
        let limits = LimitArgs {
            cpu_secs: resources.max_lifetime.as_secs().max(1),
            address_space_bytes: u64::from(resources.memory_mib) * MIB,
            nproc: u64::from(resources.pids),
            nofile: NOFILE,
            fsize_bytes: u64::from(resources.tmp_disk_mib) * MIB,
        };
        let mut command = Command::new(&self.helper);
        command
            .arg(SUBCOMMAND)
            .args(limit_flags(&limits))
            .arg(format!("--instance={instance}"))
            .arg("--")
            .arg(&program)
            .args(&spec.spec.args)
            .env_clear()
            .current_dir(&dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .process_group(0)
            .kill_on_drop(false);
        for (name, value) in &env {
            command.env(name, value.expose());
        }
        let mut child = command.spawn().map_err(|e| {
            self.remove_workdir(instance);
            BackendError::Start(e.kind().to_string())
        })?;
        let (Some(pid), Some(stdin), Some(stdout)) =
            (child.id(), child.stdin.take(), child.stdout.take())
        else {
            self.remove_workdir(instance);
            return Err(BackendError::Start("the child has no pipes".to_owned()));
        };
        let started = start_time_of(Pid::from_raw(i32::try_from(pid).unwrap_or(0)))
            .await
            .unwrap_or_default();
        let backend_ref = format!("local:{pid}@{started}");
        self.held
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(backend_ref.clone(), instance);
        let (tx, exited) = oneshot::channel();
        let held = Arc::clone(&self.held);
        let watched = backend_ref.clone();
        tokio::spawn(async move {
            let code = child.wait().await.ok().and_then(|status| status.code());
            held.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .remove(&watched);
            tx.send(code).ok();
        });
        Ok(StartedProcess {
            backend_ref,
            stdin: Box::new(stdin),
            stdout: Box::new(stdout),
            exited,
        })
    }

    async fn stop(
        &self,
        instance: InstanceId,
        backend_ref: &str,
        grace: Duration,
    ) -> Result<(), BackendError> {
        if let Some(pgid) = pgid_of(backend_ref) {
            terminate_group(pgid, grace).await;
        }
        self.held
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(backend_ref);
        self.remove_workdir(instance);
        Ok(())
    }

    async fn held(&self) -> Vec<String> {
        self.held
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .keys()
            .cloned()
            .collect()
    }

    async fn reap_orphans(
        &self,
        candidates: &[(InstanceId, String)],
        grace: Duration,
    ) -> Result<HashSet<InstanceId>, BackendError> {
        let mut reaped = HashSet::new();
        for (instance, backend_ref) in candidates {
            if self.is_held(backend_ref) {
                continue;
            }
            if let Some(pgid) = pgid_of(backend_ref)
                && self.is_ours(pgid, backend_ref).await
            {
                terminate_group(pgid, grace).await;
            }
            self.remove_workdir(*instance);
            reaped.insert(*instance);
        }
        Ok(reaped)
    }
}
