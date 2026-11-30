//! Pluggable execution backends (design §8.10.13). The runner core talks to one trait; the local
//! backend runs a restricted child process, docker and kubernetes only generate hardened
//! manifests here and are started by their deployment-specific clients.

pub mod code_sandbox;
pub mod docker;
pub mod e2b;
pub mod hosted_http;
pub mod kubernetes;
pub mod limits_helper;
pub mod local;
pub mod opensandbox;

use std::collections::HashSet;
use std::time::Duration;

use async_trait::async_trait;
use litellm_domain::ids::InstanceId;
use litellm_domain::mcp::stdio::StdioSpec;
use litellm_domain::sandbox::egress::EgressPolicy;
use litellm_util::secret::SecretValue;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::oneshot;

pub type EnvMap = Vec<(String, SecretValue)>;

#[derive(Debug, Clone)]
pub struct ResolvedSpec {
    pub spec: StdioSpec,
    pub egress: EgressPolicy,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BackendError {
    #[error("the backend does not support this spec: {0}")]
    Unsupported(String),
    #[error("the backend refused to start the instance: {0}")]
    Start(String),
    #[error("the backend failed: {0}")]
    Failed(String),
}

pub struct StartedProcess {
    pub backend_ref: String,
    pub stdin: Box<dyn AsyncWrite + Send + Unpin>,
    pub stdout: Box<dyn AsyncRead + Send + Unpin>,
    pub exited: oneshot::Receiver<Option<i32>>,
}

#[async_trait]
pub trait SandboxBackend: Send + Sync {
    fn name(&self) -> &'static str;

    async fn start(
        &self,
        instance: InstanceId,
        spec: &ResolvedSpec,
        env: EnvMap,
    ) -> Result<StartedProcess, BackendError>;

    /// SIGTERM to the whole group, SIGKILL after `grace`; also removes the instance's private state.
    async fn stop(
        &self,
        instance: InstanceId,
        backend_ref: &str,
        grace: Duration,
    ) -> Result<(), BackendError>;

    /// The backend refs this runner process started and still holds.
    async fn held(&self) -> Vec<String>;

    /// Reaps what the backend still runs for `candidates` (instance, backend ref) pairs that the
    /// registry marks as orphaned, returning those confirmed gone.
    async fn reap_orphans(
        &self,
        candidates: &[(InstanceId, String)],
        grace: Duration,
    ) -> Result<HashSet<InstanceId>, BackendError>;
}
