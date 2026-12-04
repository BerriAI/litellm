use litellm_client::ClientError;

use crate::oauth::AuthError;
use crate::store::StoreError;

/// The process exit codes of the `litellm` binary. They are separate from the server's codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CliExit {
    Ok = 0,
    Other = 1,
    Usage = 2,
    NotLoggedIn = 3,
    Forbidden = 4,
    NotFound = 5,
    Conflict = 6,
    Unavailable = 7,
}

/// The one place a gateway error becomes an exit code.
pub fn exit_for(error: &ClientError) -> CliExit {
    match error {
        ClientError::Unauthenticated(_) => CliExit::NotLoggedIn,
        ClientError::Forbidden(_) => CliExit::Forbidden,
        ClientError::NotFound(_) => CliExit::NotFound,
        ClientError::VersionConflict(_) | ClientError::PreconditionFailed(_) => CliExit::Conflict,
        ClientError::Api(api) if matches!(api.status, 409 | 412 | 428) => CliExit::Conflict,
        ClientError::RateLimited { .. }
        | ClientError::Server { .. }
        | ClientError::Transport(_) => CliExit::Unavailable,
        ClientError::InsecureTransport { .. }
        | ClientError::InvalidBaseUrl(_)
        | ClientError::InvalidPath(_)
        | ClientError::InvalidCaBundle => CliExit::Usage,
        ClientError::Api(_) | ClientError::Decode { .. } => CliExit::Other,
    }
}

/// A failed command: what to tell the user and the code to exit with.
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct CliError {
    pub exit: CliExit,
    pub message: String,
    /// The exit code of a child process the command ran, which passes through unchanged.
    pub child_code: Option<u8>,
}

impl CliError {
    pub fn new(exit: CliExit, message: impl Into<String>) -> CliError {
        CliError {
            exit,
            message: message.into(),
            child_code: None,
        }
    }

    pub fn child_exit(code: u8) -> CliError {
        CliError {
            exit: CliExit::Other,
            message: String::new(),
            child_code: Some(code),
        }
    }

    pub fn usage(message: impl Into<String>) -> CliError {
        CliError::new(CliExit::Usage, message)
    }

    pub fn other(message: impl Into<String>) -> CliError {
        CliError::new(CliExit::Other, message)
    }
}

impl From<ClientError> for CliError {
    fn from(error: ClientError) -> CliError {
        CliError::new(exit_for(&error), error.to_string())
    }
}

impl From<StoreError> for CliError {
    fn from(error: StoreError) -> CliError {
        CliError::other(error.to_string())
    }
}

impl From<AuthError> for CliError {
    fn from(error: AuthError) -> CliError {
        match error {
            AuthError::NotLoggedIn => {
                CliError::new(CliExit::NotLoggedIn, "not logged in; run `litellm login`")
            }
            AuthError::Client(client) => client.into(),
            other => CliError::other(other.to_string()),
        }
    }
}

impl From<std::io::Error> for CliError {
    fn from(error: std::io::Error) -> CliError {
        CliError::other(format!("io error: {}", error.kind()))
    }
}
