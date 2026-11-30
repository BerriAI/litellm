//! Harness workloads of the runner (design §8.23.6): CLI harnesses, Deep Agents and the tool loop,
//! one session volume per session, one process (or loop) per turn.

pub mod api;
pub mod approval;
pub mod cli;
pub mod deepagents;
pub mod events;
pub mod session;
pub mod tool_loop;
pub mod turn;
pub mod workspace;

use std::path::PathBuf;

use serde::Deserialize;

fn default_session_ttl() -> u64 {
    24 * 60 * 60
}

fn default_max_sessions() -> usize {
    64
}

fn default_max_line() -> usize {
    4 * 1024 * 1024
}

fn default_approval_timeout() -> u64 {
    120
}

fn default_kill_grace() -> u64 {
    5
}

/// The `[harness]` section. Without it the runner refuses every harness request.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HarnessConfig {
    pub session_root: PathBuf,
    pub bin_dirs: Vec<PathBuf>,
    pub helper_path: Option<PathBuf>,
    pub callback_origins: Vec<String>,
    #[serde(default)]
    pub allow_unenforced_egress: bool,
    #[serde(default)]
    pub allow_plain_http: bool,
    #[serde(default = "default_session_ttl")]
    pub session_ttl_secs: u64,
    #[serde(default = "default_max_sessions")]
    pub max_sessions: usize,
    #[serde(default = "default_max_line")]
    pub max_line_bytes: usize,
    #[serde(default = "default_approval_timeout")]
    pub approval_timeout_secs: u64,
    #[serde(default = "default_kill_grace")]
    pub kill_grace_secs: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum HarnessError {
    #[error("the request is not valid: {0}")]
    Invalid(&'static str),
    #[error("`{0}` is not installed in the runner image")]
    InstallFailed(String),
    #[error("the session does not exist")]
    NotFound,
    #[error("the session belongs to another organization")]
    Forbidden,
    #[error("the session state is lost")]
    StateLost,
    #[error("a turn is already running")]
    TurnRunning,
    #[error("the session has ended")]
    Ended,
    #[error("the runner holds as many sessions as it may")]
    Capacity,
    #[error("the backend cannot enforce the egress policy")]
    EgressUnenforced,
    #[error("the callback address is not allowed")]
    CallbackNotAllowed,
    #[error("the path is not inside the workspace")]
    PathRejected,
    #[error("the file is too large")]
    TooLarge,
    #[error("i/o failed: {0}")]
    Io(String),
}
