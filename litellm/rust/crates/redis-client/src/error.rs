use redis::{ErrorKind, RedisError, ServerErrorKind};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Redis did not answer, so the command may or may not have applied")]
    Transport(#[source] RedisError),
    #[error("Redis rejected the command")]
    Server(#[source] RedisError),
    #[error("Redis replied with a value of a different type")]
    Decode(#[source] RedisError),
    #[error("the Redis circuit breaker is open, so the command was not sent")]
    BreakerOpen,
}

#[derive(Debug, thiserror::Error)]
pub enum ConnectError {
    #[error("connecting to Redis")]
    Redis(#[from] RedisError),
    #[error("reading the Redis TLS file {path}")]
    TlsFile {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("reading the Redis TLS key {path}")]
    TlsKey {
        path: String,
        #[source]
        reason: KeyError,
    },
}

#[derive(Debug, thiserror::Error)]
pub enum KeyError {
    #[error("the key is encrypted, so ssl_password is required")]
    MissingPassword,
    #[error("ssl_password does not decrypt the key, or the key uses an unsupported cipher")]
    Decrypt(#[source] pkcs8::Error),
    #[error(
        "the key uses legacy OpenSSL PEM encryption, which Rust cannot read. Convert it to PKCS#8 with `openssl pkcs8 -topk8`"
    )]
    LegacyEncryption,
    #[cfg(feature = "fips")]
    #[error(
        "the key uses {0}, which the FIPS build does not allow. Re-encrypt it with PBKDF2-HMAC-SHA256 and AES-256-CBC: `openssl pkcs8 -topk8 -v2 aes-256-cbc -v2prf hmacWithSHA256`"
    )]
    NotApproved(&'static str),
    #[cfg(feature = "fips")]
    #[error(
        "the key's PBKDF2 settings are below what the FIPS build allows: it needs a salt of at least 16 bytes, at least 1000 iterations and an ssl_password of at least 14 bytes. Re-encrypt it with OpenSSL 3.2 or newer, whose salt is 16 bytes: `openssl pkcs8 -topk8 -v2 aes-256-cbc -v2prf hmacWithSHA256`"
    )]
    WeakPbkdf2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Deployment {
    Standalone,
    Cluster,
    Sentinel,
}

// redis-py 5.3.1 redis/_parsers/base.py EXCEPTION_CLASSES["ERR"] entries that subclass ConnectionError
const CONNECTION_ERR_MESSAGES: &[&str] = &[
    "max number of clients reached",
    "invalid password",
    "Client sent AUTH, but no password is set",
    "AUTH <password> called without any password configured for the default user. Are you sure your configuration is correct?",
];

impl Error {
    /// Whether Redis may have run the command, so sending it again unguarded could apply it twice.
    /// Only a refused connection, a refusal from Redis or an open breaker proves it did not run.
    pub fn may_have_applied(&self) -> bool {
        match self {
            Self::Transport(error) => error.is_io_error() && !error.is_connection_refusal(),
            Self::Decode(_) => true,
            Self::Server(_) | Self::BreakerOpen => false,
        }
    }

    pub(crate) fn classify(error: RedisError, deployment: Deployment) -> Self {
        match (error.kind(), deployment) {
            (ErrorKind::Parse | ErrorKind::UnexpectedReturnType, _) => Self::Decode(error),
            (ErrorKind::Server(kind), _) if is_unavailable(kind, deployment) => {
                Self::Transport(error)
            }
            (ErrorKind::Server(ServerErrorKind::ResponseError), _)
                if error
                    .detail()
                    .is_some_and(|detail| CONNECTION_ERR_MESSAGES.contains(&detail)) =>
            {
                Self::Transport(error)
            }
            (ErrorKind::Extension, _) if matches!(error.code(), Some("NOAUTH" | "WRONGPASS")) => {
                Self::Transport(error)
            }
            (ErrorKind::Server(_) | ErrorKind::Extension | ErrorKind::InvalidClientConfig, _) => {
                Self::Server(error)
            }
            _ => Self::Transport(error),
        }
    }
}

fn is_unavailable(kind: ServerErrorKind, deployment: Deployment) -> bool {
    matches!(
        (kind, deployment),
        (ServerErrorKind::BusyLoading, _)
            | (
                ServerErrorKind::ClusterDown | ServerErrorKind::MasterDown,
                Deployment::Cluster
            )
            | (ServerErrorKind::ReadOnly, Deployment::Sentinel)
    )
}

#[cfg(test)]
mod tests {
    use std::io;

    use redis::{RedisError, Value};
    use rstest::rstest;

    use super::{Deployment, Error};

    fn reply(resp: &str) -> RedisError {
        match redis::parse_redis_value(resp.as_bytes()).unwrap() {
            Value::ServerError(error) => error.into(),
            other => panic!("{resp:?} parsed as {other:?}"),
        }
    }

    fn is_transport(resp: &str, deployment: Deployment) -> bool {
        match Error::classify(reply(resp), deployment) {
            Error::Transport(_) => true,
            Error::Server(_) => false,
            other => panic!("{resp:?} classified as {other:?}"),
        }
    }

    #[rstest]
    #[case::wrong_type("-WRONGTYPE Operation against a key holding the wrong kind of value\r\n")]
    #[case::no_script("-NOSCRIPT No matching script\r\n")]
    #[case::cross_slot("-CROSSSLOT Keys in request don't hash to the same slot\r\n")]
    #[case::generic("-ERR value is not an integer or out of range\r\n")]
    #[case::no_perm("-NOPERM this user has no permissions to access one of the keys\r\n")]
    #[case::try_again("-TRYAGAIN Multiple keys request during rehashing of slot\r\n")]
    #[case::out_of_memory("-OOM command not allowed when used memory > 'maxmemory'.\r\n")]
    #[case::auth_arity("-ERR wrong number of arguments for 'auth' command\r\n")]
    #[case::max_clients_with_suffix("-ERR max number of clients reached, try later\r\n")]
    fn rejections_are_server_errors_on_every_deployment(
        #[case] resp: &str,
        #[values(Deployment::Standalone, Deployment::Cluster, Deployment::Sentinel)]
        deployment: Deployment,
    ) {
        assert!(!is_transport(resp, deployment));
    }

    #[rstest]
    #[case::loading("-LOADING Redis is loading the dataset in memory\r\n")]
    #[case::no_auth("-NOAUTH Authentication required.\r\n")]
    #[case::wrong_pass("-WRONGPASS invalid username-password pair or user is disabled.\r\n")]
    #[case::max_clients("-ERR max number of clients reached\r\n")]
    #[case::invalid_password("-ERR invalid password\r\n")]
    #[case::no_password_set("-ERR Client sent AUTH, but no password is set\r\n")]
    #[case::no_default_password(
        "-ERR AUTH <password> called without any password configured for the default user. Are you sure your configuration is correct?\r\n"
    )]
    fn unavailable_nodes_are_transport_errors_on_every_deployment(
        #[case] resp: &str,
        #[values(Deployment::Standalone, Deployment::Cluster, Deployment::Sentinel)]
        deployment: Deployment,
    ) {
        assert!(is_transport(resp, deployment));
    }

    #[rstest]
    #[case::master_down_on_standalone(
        "-MASTERDOWN Link with MASTER is down\r\n",
        Deployment::Standalone,
        false
    )]
    #[case::master_down_on_cluster(
        "-MASTERDOWN Link with MASTER is down\r\n",
        Deployment::Cluster,
        true
    )]
    #[case::cluster_down_on_standalone(
        "-CLUSTERDOWN The cluster is down\r\n",
        Deployment::Standalone,
        false
    )]
    #[case::cluster_down_on_cluster(
        "-CLUSTERDOWN The cluster is down\r\n",
        Deployment::Cluster,
        true
    )]
    #[case::read_only_on_standalone(
        "-READONLY You can't write against a read only replica.\r\n",
        Deployment::Standalone,
        false
    )]
    #[case::read_only_on_cluster(
        "-READONLY You can't write against a read only replica.\r\n",
        Deployment::Cluster,
        false
    )]
    #[case::master_down_on_sentinel(
        "-MASTERDOWN Link with MASTER is down\r\n",
        Deployment::Sentinel,
        false
    )]
    #[case::cluster_down_on_sentinel(
        "-CLUSTERDOWN The cluster is down\r\n",
        Deployment::Sentinel,
        false
    )]
    #[case::read_only_on_sentinel(
        "-READONLY You can't write against a read only replica.\r\n",
        Deployment::Sentinel,
        true
    )]
    fn topology_decides_like_redis_py(
        #[case] resp: &str,
        #[case] deployment: Deployment,
        #[case] transport: bool,
    ) {
        assert_eq!(is_transport(resp, deployment), transport);
    }

    fn io_error(kind: io::ErrorKind) -> Error {
        Error::Transport(io::Error::from(kind).into())
    }

    #[rstest]
    #[case::timed_out(io_error(io::ErrorKind::TimedOut), true)]
    #[case::reset_after_sending(io_error(io::ErrorKind::ConnectionReset), true)]
    #[case::closed_before_the_reply(io_error(io::ErrorKind::UnexpectedEof), true)]
    #[case::flush_cancelled(io_error(io::ErrorKind::Interrupted), true)]
    #[case::unreadable_reply(Error::Decode((redis::ErrorKind::UnexpectedReturnType, "not a list").into()), true)]
    #[case::refused_connection(io_error(io::ErrorKind::ConnectionRefused), false)]
    #[case::loading_node(
        Error::Transport(reply("-LOADING Redis is loading the dataset in memory\r\n")),
        false
    )]
    #[case::rejected(
        Error::Server(reply("-ERR value is not an integer or out of range\r\n")),
        false
    )]
    #[case::breaker_open(Error::BreakerOpen, false)]
    fn a_command_may_have_run_unless_it_never_left_or_redis_refused_it(
        #[case] error: Error,
        #[case] may_have_applied: bool,
    ) {
        assert_eq!(error.may_have_applied(), may_have_applied);
    }
}
