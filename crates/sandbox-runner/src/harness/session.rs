//! Harness sessions of the runner (design §8.23.6): one volume per session with the workspace,
//! the CLI's native session directory and a small state file, one turn at a time, and a reaper
//! for volumes past their TTL. The callback token stays in memory and is never written down.

use std::collections::HashMap;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::{Stream, StreamExt};
use litellm_domain::ids::OrgId;
use litellm_domain::mcp::stdio::{EgressTarget, Resources};
use litellm_domain::sandbox::egress::EgressPolicy;
use litellm_domain::sandbox::harness::{Harness, Permission};
use litellm_domain::sandbox::harness_wire::{
    HarnessCreateBody, HarnessEventWire, HarnessSessionReply, HarnessTurnBody, TURN_LIMITS_REFUSED,
};
use litellm_domain::sandbox::session::{HarnessSessionState, SessionEvent, transition};
use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio_util::sync::{CancellationToken, DropGuard};
use ulid::Ulid;
use url::Url;

use super::approval::ApprovalBroker;
use super::cli::{CliAdapter, CliContext, adapter_for};
use super::events::Decision;
use super::tool_loop::{DenyAllTools, HttpChatModel, ToolLoopHarness};
use super::turn::{
    HarnessTurn, LimitSpec, LocalLauncher, LoopTurn, ProcessTurn, TurnSource, TurnSpec,
};
use super::{HarnessConfig, HarnessError};

const STATE_FILE: &str = "state.json";
const MAX_PROMPT_BYTES: usize = 1024 * 1024;
const MAX_INSTRUCTIONS_BYTES: usize = 64 * 1024;
const MAX_FILE_READ: u64 = 8 * 1024 * 1024;
const TURN_QUEUE: usize = 1024;
const DELETE_WAIT: Duration = Duration::from_secs(20);

#[derive(Debug, Serialize, Deserialize)]
struct Persisted {
    org: String,
    harness: String,
    native_session_id: Option<String>,
    turns: u32,
    last_used: i64,
}

struct SessionInner {
    state: HarnessSessionState,
    native_session_id: Option<String>,
    turns: u32,
    cancel: Option<CancellationToken>,
    last_used: i64,
}

struct Session {
    id: Ulid,
    org: OrgId,
    harness: Harness,
    model: String,
    permissions: Permission,
    instructions: Option<String>,
    disable_tools: Vec<String>,
    max_turns: Option<u32>,
    max_turn_secs: u32,
    memory_mib: u32,
    pids: u32,
    tmp_disk_mib: u32,
    callback_base: String,
    token: SecretValue,
    egress: EgressPolicy,
    dir: PathBuf,
    approvals: Arc<ApprovalBroker>,
    engine: Option<Arc<ToolLoopHarness>>,
    inner: Mutex<SessionInner>,
}

impl Session {
    fn lock(&self) -> std::sync::MutexGuard<'_, SessionInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn workspace(&self) -> PathBuf {
        self.dir.join("workspace")
    }

    fn private_dir(&self) -> PathBuf {
        self.dir.join("native").join(self.harness.as_str())
    }

    fn reply(&self) -> HarnessSessionReply {
        let inner = self.lock();
        HarnessSessionReply {
            session_id: self.id.to_string(),
            state: inner.state.name().to_owned(),
            harness: self.harness.as_str().to_owned(),
            model: self.model.clone(),
            native_session_id: inner.native_session_id.clone(),
            turns: inner.turns,
        }
    }

    fn context(&self, container: bool) -> CliContext {
        CliContext {
            harness: self.harness,
            model: self.model.clone(),
            permissions: self.permissions,
            instructions: self.instructions.clone(),
            disable_tools: self.disable_tools.clone(),
            callback_base: self.callback_base.clone(),
            token: self.token.clone(),
            private_dir: self.private_dir(),
            workspace: self.workspace(),
            max_turns: self.max_turns,
            container,
            thread_id: self.id.to_string(),
        }
    }
}

pub struct HarnessSessions {
    cfg: HarnessConfig,
    launcher: Arc<LocalLauncher>,
    max_resources: Resources,
    sessions: Mutex<HashMap<Ulid, Arc<Session>>>,
}

pub struct TurnStream {
    rx: mpsc::Receiver<HarnessEventWire>,
    guard: DropGuard,
}

impl TurnStream {
    pub fn into_stream(self) -> impl Stream<Item = HarnessEventWire> + Send + 'static {
        futures_util::stream::unfold((self.rx, self.guard), |(mut rx, guard)| async move {
            rx.recv().await.map(|event| (event, (rx, guard)))
        })
    }
}

fn now_secs() -> i64 {
    jiff::Timestamp::now().as_second()
}

fn io_error(e: &std::io::Error) -> HarnessError {
    HarnessError::Io(e.kind().to_string())
}

fn plain_text_ok(text: &str, max: usize) -> bool {
    !text.is_empty() && text.len() <= max && !text.chars().any(char::is_control)
}

fn tool_name_ok(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 32
        && name.bytes().all(|b| b.is_ascii_lowercase() || b == b'_')
}

fn host_text_ok(host: &str) -> bool {
    !host.is_empty()
        && host.len() <= 253
        && host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b':' | b'[' | b']'))
}

fn origin_of(url: &Url) -> Option<String> {
    let host = url.host_str()?;
    let port = url.port_or_known_default()?;
    Some(format!("{}://{host}:{port}", url.scheme()))
}

fn prepare_volume(
    dir: &Path,
    private: &Path,
    files: &[(String, Vec<u8>)],
    harness: Harness,
) -> std::io::Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true).mode(0o700);
    let mut dirs = vec![
        dir.join("workspace"),
        dir.join("home"),
        dir.join("tmp"),
        private.to_path_buf(),
    ];
    if harness == Harness::Opencode {
        dirs.extend(
            ["config", "data", "state", "cache"]
                .iter()
                .map(|sub| private.join("xdg").join(sub)),
        );
    }
    if harness == Harness::Deepagents {
        dirs.push(private.join(super::deepagents::CHECKPOINT_DIR));
    }
    for path in dirs {
        builder.create(path)?;
    }
    for (relative, data) in files {
        let target = private.join(relative);
        if let Some(parent) = target.parent() {
            builder.create(parent)?;
        }
        std::fs::write(target, data)?;
    }
    Ok(())
}

async fn read_persisted(dir: &Path) -> Option<Persisted> {
    let bytes = tokio::fs::read(dir.join(STATE_FILE)).await.ok()?;
    serde_json::from_slice(&bytes).ok()
}

async fn write_persisted(dir: &Path, persisted: &Persisted) -> Result<(), HarnessError> {
    let bytes = serde_json::to_vec(persisted).map_err(|_| HarnessError::Io("state".to_owned()))?;
    let target = dir.join(STATE_FILE);
    let staging = dir.join(format!("{STATE_FILE}.tmp"));
    tokio::fs::write(&staging, bytes)
        .await
        .map_err(|e| io_error(&e))?;
    tokio::fs::rename(&staging, &target)
        .await
        .map_err(|e| io_error(&e))
}

impl HarnessSessions {
    pub fn new(
        cfg: HarnessConfig,
        max_resources: Resources,
    ) -> Result<HarnessSessions, HarnessError> {
        if cfg.max_sessions == 0 || cfg.session_ttl_secs == 0 || cfg.max_line_bytes == 0 {
            return Err(HarnessError::Invalid("harness limits"));
        }
        let launcher = Arc::new(LocalLauncher::new(&cfg.bin_dirs, cfg.helper_path.as_ref())?);
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true).mode(0o700);
        builder
            .create(&cfg.session_root)
            .map_err(|e| io_error(&e))?;
        Ok(HarnessSessions {
            cfg,
            launcher,
            max_resources,
            sessions: Mutex::new(HashMap::new()),
        })
    }

    fn lookup(&self, org: OrgId, id: Ulid) -> Result<Arc<Session>, HarnessError> {
        let session = self
            .sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&id)
            .cloned()
            .ok_or(HarnessError::NotFound)?;
        if session.org == org {
            Ok(session)
        } else {
            Err(HarnessError::NotFound)
        }
    }

    fn volume(&self, id: Ulid) -> PathBuf {
        self.cfg.session_root.join(id.to_string())
    }

    fn check_resources(&self, body: &HarnessCreateBody) -> Result<(), HarnessError> {
        let r = &body.resources;
        let max = &self.max_resources;
        let within = r.memory_mib > 0
            && r.memory_mib <= max.memory_mib
            && r.pids > 0
            && r.pids <= max.pids
            && r.tmp_disk_mib > 0
            && r.tmp_disk_mib <= max.tmp_disk_mib
            && r.cpu_millis > 0
            && r.cpu_millis <= max.cpu_millis
            && r.max_lifetime_secs > 0
            && r.max_lifetime_secs <= max.max_lifetime.as_secs()
            && body.max_turn_seconds > 0
            && u64::from(body.max_turn_seconds) <= r.max_lifetime_secs;
        if within {
            Ok(())
        } else {
            Err(HarnessError::Invalid("resources"))
        }
    }

    fn check_callback(&self, raw: &str) -> Result<(Url, String), HarnessError> {
        let url = Url::parse(raw).map_err(|_| HarnessError::CallbackNotAllowed)?;
        let clean = url.username().is_empty()
            && url.password().is_none()
            && url.query().is_none()
            && url.fragment().is_none();
        let origin = origin_of(&url).ok_or(HarnessError::CallbackNotAllowed)?;
        let listed = self
            .cfg
            .callback_origins
            .iter()
            .filter_map(|entry| Url::parse(entry).ok())
            .filter_map(|entry| origin_of(&entry))
            .any(|entry| entry == origin);
        if !clean || !listed {
            return Err(HarnessError::CallbackNotAllowed);
        }
        let base = format!("{origin}{}", url.path().trim_end_matches('/'));
        Ok((url, base))
    }

    pub async fn create(
        &self,
        body: &HarnessCreateBody,
        token: SecretValue,
    ) -> Result<HarnessSessionReply, HarnessError> {
        let id: Ulid = body
            .session_id
            .parse()
            .map_err(|_| HarnessError::Invalid("session_id"))?;
        let harness: Harness = body
            .harness
            .parse()
            .map_err(|()| HarnessError::Invalid("harness"))?;
        let permissions: Permission = body
            .permissions
            .parse()
            .map_err(|()| HarnessError::Invalid("permissions"))?;
        if !harness.capabilities().allows(permissions) {
            return Err(HarnessError::Invalid("permission_unsupported"));
        }
        if body.resume && !harness.capabilities().resume {
            return Err(HarnessError::Invalid("resume_unsupported"));
        }
        let instructions_ok = body
            .instructions
            .as_deref()
            .is_none_or(|i| i.len() <= MAX_INSTRUCTIONS_BYTES && !i.contains('\0'));
        let valid = plain_text_ok(&body.model, 256)
            && instructions_ok
            && body.disable_tools.len() <= 16
            && body.disable_tools.iter().all(|t| tool_name_ok(t))
            && body.max_turns != Some(0)
            && body.egress.iter().all(|t| host_text_ok(&t.host));
        if !valid {
            return Err(HarnessError::Invalid("session fields"));
        }
        self.check_resources(body)?;
        let (callback_url, callback_base) = self.check_callback(&body.callback_base_url)?;
        let gateway = EgressTarget {
            host: callback_url.host_str().unwrap_or_default().to_owned(),
            port: callback_url.port_or_known_default().unwrap_or_default(),
        };
        let listed: Vec<EgressTarget> = body
            .egress
            .iter()
            .map(|t| EgressTarget {
                host: t.host.clone(),
                port: t.port,
            })
            .collect();
        let egress = EgressPolicy::new(&listed, &[gateway]);
        if !self.launcher.is_container() && !self.cfg.allow_unenforced_egress {
            return Err(HarnessError::EgressUnenforced);
        }
        let adapter = adapter_for(harness);
        if let Some(adapter) = &adapter
            && self.launcher.resolve(adapter.binary()).is_none()
        {
            return Err(HarnessError::InstallFailed(adapter.binary().to_owned()));
        }
        self.admit(id, body.org)?;
        let dir = self.volume(id);
        let persisted = read_persisted(&dir).await;
        let had_state = persisted.is_some();
        let (state, native, turns) = match persisted {
            Some(p) => {
                if p.org != body.org.to_string() {
                    return Err(HarnessError::Forbidden);
                }
                if p.harness != harness.as_str() {
                    return Err(HarnessError::Invalid("harness"));
                }
                let state = if p.turns > 0 {
                    HarnessSessionState::Idle
                } else {
                    HarnessSessionState::Ready
                };
                (state, p.native_session_id, p.turns)
            }
            None if body.resume => return Err(HarnessError::StateLost),
            None => (HarnessSessionState::Ready, None, 0),
        };
        let engine = self.engine_for(harness, body, &callback_url, &token, permissions)?;
        let session = Arc::new(Session {
            id,
            org: body.org,
            harness,
            model: body.model.clone(),
            permissions,
            instructions: body.instructions.clone(),
            disable_tools: body.disable_tools.clone(),
            max_turns: body.max_turns,
            max_turn_secs: body.max_turn_seconds,
            memory_mib: body.resources.memory_mib,
            pids: body.resources.pids,
            tmp_disk_mib: body.resources.tmp_disk_mib,
            callback_base,
            token,
            egress,
            dir: dir.clone(),
            approvals: Arc::new(ApprovalBroker::default()),
            engine,
            inner: Mutex::new(SessionInner {
                state,
                native_session_id: native,
                turns,
                cancel: None,
                last_used: now_secs(),
            }),
        });
        if !had_state {
            self.make_volume(&session, adapter.as_deref()).await?;
        }
        self.persist(&session).await?;
        tracing::info!(session = %id, harness = harness.as_str(), egress_targets = session.egress.targets().len(), "harness session ready");
        let reply = session.reply();
        self.sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(id, session);
        Ok(reply)
    }

    fn admit(&self, id: Ulid, org: OrgId) -> Result<(), HarnessError> {
        let sessions = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
        match sessions.get(&id) {
            Some(existing) if existing.org != org => Err(HarnessError::Forbidden),
            Some(existing) if existing.lock().cancel.is_some() => Err(HarnessError::TurnRunning),
            Some(_) => Ok(()),
            None if sessions.len() >= self.cfg.max_sessions => Err(HarnessError::Capacity),
            None => Ok(()),
        }
    }

    fn engine_for(
        &self,
        harness: Harness,
        body: &HarnessCreateBody,
        callback: &Url,
        token: &SecretValue,
        permissions: Permission,
    ) -> Result<Option<Arc<ToolLoopHarness>>, HarnessError> {
        if harness != Harness::ToolLoop {
            return Ok(None);
        }
        let model = HttpChatModel::new(
            callback,
            token.clone(),
            Duration::from_secs(u64::from(body.max_turn_seconds) + 30),
            self.cfg.allow_plain_http,
        )
        .map_err(|_| HarnessError::CallbackNotAllowed)?;
        Ok(Some(Arc::new(ToolLoopHarness::new(
            Arc::new(model),
            Arc::new(DenyAllTools),
            body.model.clone(),
            permissions,
            body.instructions.clone(),
        ))))
    }

    async fn make_volume(
        &self,
        session: &Session,
        adapter: Option<&dyn CliAdapter>,
    ) -> Result<(), HarnessError> {
        let dir = session.dir.clone();
        if tokio::fs::metadata(&dir).await.is_ok() {
            tokio::fs::remove_dir_all(&dir)
                .await
                .map_err(|e| io_error(&e))?;
        }
        let files = adapter
            .map(|a| a.prepare(&session.context(self.launcher.is_container())))
            .unwrap_or_default();
        let private = session.private_dir();
        let harness = session.harness;
        tokio::task::spawn_blocking(move || prepare_volume(&dir, &private, &files, harness))
            .await
            .map_err(|_| HarnessError::Io("volume".to_owned()))?
            .map_err(|e| io_error(&e))
    }

    async fn persist(&self, session: &Session) -> Result<(), HarnessError> {
        let persisted = {
            let inner = session.lock();
            Persisted {
                org: session.org.to_string(),
                harness: session.harness.as_str().to_owned(),
                native_session_id: inner.native_session_id.clone(),
                turns: inner.turns,
                last_used: inner.last_used,
            }
        };
        write_persisted(&session.dir, &persisted).await
    }

    pub fn get(&self, org: OrgId, id: Ulid) -> Result<HarnessSessionReply, HarnessError> {
        Ok(self.lookup(org, id)?.reply())
    }

    pub async fn start_turn(
        &self,
        org: OrgId,
        id: Ulid,
        body: &HarnessTurnBody,
    ) -> Result<TurnStream, HarnessError> {
        let session = self.lookup(org, id)?;
        if body.prompt.is_empty() || body.prompt.len() > MAX_PROMPT_BYTES {
            return Err(HarnessError::Invalid("prompt"));
        }
        let above_cap = matches!(
            (body.max_turns, session.max_turns),
            (Some(asked), Some(cap)) if asked > cap
        ) || body
            .timeout_secs
            .is_some_and(|asked| asked > session.max_turn_secs);
        if body.max_turns == Some(0) || body.timeout_secs == Some(0) || above_cap {
            return Err(HarnessError::Invalid(TURN_LIMITS_REFUSED));
        }
        let max_turns = body.max_turns.or(session.max_turns);
        let timeout_secs = body.timeout_secs.unwrap_or(session.max_turn_secs);
        let cancel = CancellationToken::new();
        let native = {
            let mut inner = session.lock();
            match transition(inner.state, SessionEvent::TurnStarted) {
                Ok(next) => inner.state = next,
                Err(_) if inner.state == HarnessSessionState::Running => {
                    return Err(HarnessError::TurnRunning);
                }
                Err(_) => return Err(HarnessError::Ended),
            }
            inner.cancel = Some(cancel.clone());
            inner.native_session_id.clone()
        };
        let spec = match self.turn_spec(&session, body, max_turns, timeout_secs, native.as_deref())
        {
            Ok(spec) => spec,
            Err(e) => {
                finish(&session, None, false).await;
                return Err(e);
            }
        };
        let (tx, rx) = mpsc::channel(TURN_QUEUE);
        let guard = cancel.clone().drop_guard();
        let supervised = Arc::clone(&session);
        tokio::spawn(async move {
            let mut events = Box::pin(HarnessTurn::run(spec, cancel.clone()));
            let mut native_id = None;
            while let Some(event) = events.next().await {
                if let HarnessEventWire::Done {
                    native_session_id, ..
                } = &event
                {
                    native_id.clone_from(native_session_id);
                }
                if tx.send(event).await.is_err() {
                    cancel.cancel();
                }
            }
            finish(&supervised, native_id, true).await;
        });
        Ok(TurnStream { rx, guard })
    }

    fn turn_spec(
        &self,
        session: &Session,
        body: &HarnessTurnBody,
        max_turns: Option<u32>,
        timeout_secs: u32,
        native: Option<&str>,
    ) -> Result<TurnSpec, HarnessError> {
        let source = match &session.engine {
            Some(engine) => TurnSource::Loop(LoopTurn {
                engine: Arc::clone(engine),
                prompt: body.prompt.clone(),
            }),
            None => {
                let adapter =
                    adapter_for(session.harness).ok_or(HarnessError::Invalid("harness"))?;
                let mut context = session.context(self.launcher.is_container());
                context.max_turns = max_turns;
                TurnSource::Process(ProcessTurn {
                    launcher: Arc::clone(&self.launcher),
                    cwd: session.workspace(),
                    plan: adapter.plan(&context, &body.prompt, native),
                    state: adapter.new_state(),
                    limits: LimitSpec {
                        cpu_secs: u64::from(timeout_secs),
                        memory_mib: session.memory_mib,
                        pids: session.pids,
                        tmp_disk_mib: session.tmp_disk_mib,
                    },
                    home: session.dir.join("home"),
                    tmp: session.dir.join("tmp"),
                })
            }
        };
        Ok(TurnSpec {
            source,
            max_turns,
            timeout: Duration::from_secs(u64::from(timeout_secs)),
            workspace: session.workspace(),
            approvals: Arc::clone(&session.approvals),
            approval_timeout: Duration::from_secs(self.cfg.approval_timeout_secs),
            kill_grace: Duration::from_secs(self.cfg.kill_grace_secs),
            max_line: self.cfg.max_line_bytes,
        })
    }

    pub fn answer(
        &self,
        org: OrgId,
        id: Ulid,
        approval_id: &str,
        decision: Decision,
    ) -> Result<bool, HarnessError> {
        let session = self.lookup(org, id)?;
        Ok(session.approvals.answer(approval_id, decision))
    }

    pub fn interrupt(&self, org: OrgId, id: Ulid) -> Result<(), HarnessError> {
        let session = self.lookup(org, id)?;
        let cancel = session.lock().cancel.clone();
        if let Some(cancel) = cancel {
            cancel.cancel();
        }
        Ok(())
    }

    async fn remove(&self, session: &Arc<Session>) {
        let cancel = session.lock().cancel.clone();
        if let Some(cancel) = cancel {
            cancel.cancel();
        }
        let deadline = tokio::time::Instant::now() + DELETE_WAIT;
        while session.lock().cancel.is_some() && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        self.sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&session.id);
        if let Err(e) = tokio::fs::remove_dir_all(&session.dir).await
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!(session = %session.id, "could not remove the session volume");
        }
    }

    pub async fn delete(&self, org: OrgId, id: Ulid) -> Result<(), HarnessError> {
        let session = self.lookup(org, id)?;
        {
            let mut inner = session.lock();
            inner.state = transition(inner.state, SessionEvent::Closed).unwrap_or(inner.state);
        }
        self.remove(&session).await;
        Ok(())
    }

    pub async fn read_file(
        &self,
        org: OrgId,
        id: Ulid,
        relative: &str,
    ) -> Result<Vec<u8>, HarnessError> {
        let session = self.lookup(org, id)?;
        let root = session.workspace();
        if relative.is_empty() || relative.len() > 1024 || relative.contains('\0') {
            return Err(HarnessError::PathRejected);
        }
        let mut current = root.clone();
        for component in Path::new(relative).components() {
            let Component::Normal(part) = component else {
                return Err(HarnessError::PathRejected);
            };
            current.push(part);
            let meta = tokio::fs::symlink_metadata(&current)
                .await
                .map_err(|e| match e.kind() {
                    std::io::ErrorKind::NotFound => HarnessError::NotFound,
                    _ => io_error(&e),
                })?;
            if meta.file_type().is_symlink() {
                return Err(HarnessError::PathRejected);
            }
        }
        let canonical = tokio::fs::canonicalize(&current)
            .await
            .map_err(|e| io_error(&e))?;
        let canonical_root = tokio::fs::canonicalize(&root)
            .await
            .map_err(|e| io_error(&e))?;
        if !canonical.starts_with(&canonical_root) {
            return Err(HarnessError::PathRejected);
        }
        let meta = tokio::fs::metadata(&canonical)
            .await
            .map_err(|e| io_error(&e))?;
        if !meta.is_file() {
            return Err(HarnessError::PathRejected);
        }
        if meta.len() > MAX_FILE_READ {
            return Err(HarnessError::TooLarge);
        }
        tokio::fs::read(&canonical).await.map_err(|e| io_error(&e))
    }

    /// Removes the volumes whose last use is older than the TTL and that run no turn.
    pub async fn reap_expired(&self) -> usize {
        let ttl = i64::try_from(self.cfg.session_ttl_secs).unwrap_or(i64::MAX);
        let now = now_secs();
        let expired: Vec<Arc<Session>> = self
            .sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
            .filter(|s| {
                let inner = s.lock();
                inner.cancel.is_none() && now.saturating_sub(inner.last_used) >= ttl
            })
            .cloned()
            .collect();
        let mut reaped = expired.len();
        for session in &expired {
            self.remove(session).await;
        }
        reaped += self.reap_orphan_volumes(now, ttl).await;
        reaped
    }

    async fn reap_orphan_volumes(&self, now: i64, ttl: i64) -> usize {
        let Ok(mut entries) = tokio::fs::read_dir(&self.cfg.session_root).await else {
            return 0;
        };
        let mut reaped = 0;
        while let Ok(Some(entry)) = entries.next_entry().await {
            let Some(id) = entry
                .file_name()
                .to_str()
                .and_then(|name| name.parse::<Ulid>().ok())
            else {
                continue;
            };
            let known = self
                .sessions
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .contains_key(&id);
            let stale = read_persisted(&entry.path())
                .await
                .is_none_or(|p| now.saturating_sub(p.last_used) >= ttl);
            if !known && stale && tokio::fs::remove_dir_all(entry.path()).await.is_ok() {
                reaped += 1;
            }
        }
        reaped
    }

    pub async fn shutdown(&self) {
        let sessions: Vec<Arc<Session>> = self
            .sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
            .cloned()
            .collect();
        for session in sessions {
            let cancel = session.lock().cancel.clone();
            if let Some(cancel) = cancel {
                cancel.cancel();
            }
        }
    }
}

async fn finish(session: &Arc<Session>, native: Option<String>, counted: bool) {
    let persisted = {
        let mut inner = session.lock();
        if let Ok(next) = transition(inner.state, SessionEvent::TurnEnded) {
            inner.state = next;
        }
        inner.cancel = None;
        if counted {
            inner.turns = inner.turns.saturating_add(1);
        }
        inner.last_used = now_secs();
        if native.is_some() {
            inner.native_session_id = native;
        }
        Persisted {
            org: session.org.to_string(),
            harness: session.harness.as_str().to_owned(),
            native_session_id: inner.native_session_id.clone(),
            turns: inner.turns,
            last_used: inner.last_used,
        }
    };
    if tokio::fs::metadata(&session.dir).await.is_ok()
        && let Err(e) = write_persisted(&session.dir, &persisted).await
    {
        tracing::warn!(session = %session.id, error = %e, "could not persist the session state");
    }
}
