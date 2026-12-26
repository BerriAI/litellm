use std::fmt;

use litellm_python_compat::repr::str_repr;
use litellm_redis_store::{Error, ErrorKind, rate_limits::Counter};

const NO_REDIS: &str = "the rate limiter has no Redis to run its scripts on";

#[derive(Debug)]
pub enum Failure {
    Store(Error),
    Raised {
        exception: &'static str,
        message: String,
    },
}

impl Failure {
    pub fn no_redis() -> Self {
        Self::raised("RuntimeError", NO_REDIS)
    }

    pub fn raised(exception: &'static str, message: impl Into<String>) -> Self {
        Self::Raised {
            exception,
            message: message.into(),
        }
    }

    pub fn kind(&self) -> Option<ErrorKind> {
        match self {
            Self::Store(error) => Some(error.kind()),
            Self::Raised { .. } => None,
        }
    }

    pub fn redis_unreachable(&self) -> bool {
        match self.kind() {
            Some(ErrorKind::BreakerOpen | ErrorKind::Timeout | ErrorKind::Transport) => true,
            Some(
                ErrorKind::Rejected | ErrorKind::Decode | ErrorKind::Encode | ErrorKind::Memory,
            )
            | None => false,
        }
    }

    pub fn exception(&self) -> &'static str {
        match self {
            Self::Store(_) => "RedisStoreError",
            Self::Raised { exception, .. } => exception,
        }
    }
}

impl From<Error> for Failure {
    fn from(error: Error) -> Self {
        Self::Store(error)
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Store(error) => {
                let kind: &'static str = error.kind().into();
                let report = litellm_error::Report::new(error).to_string();
                write!(formatter, "({}, {})", str_repr(kind), str_repr(&report))
            }
            Self::Raised { message, .. } => formatter.write_str(message),
        }
    }
}

macro_rules! redis_failure {
    ($failure:expr, $message:expr $(,)?) => {{
        let failure: &$crate::failure::Failure = $failure;
        match failure.kind() {
            Some(litellm_redis_store::ErrorKind::BreakerOpen) => {
                tracing::debug!(redis.failure = "breaker_open", "{}: {}", $message, failure)
            }
            kind => tracing::warn!(
                redis.failure = kind.map(<&'static str>::from),
                "{}: {}",
                $message,
                failure
            ),
        }
    }};
}

pub(crate) use redis_failure;

pub fn python_counter(counter: &Counter) -> String {
    let kind: &'static str = counter.kind.into();
    format!(
        "RateLimitCounter(scope=RateLimitScope(descriptor_key={}, descriptor_value={}), kind={})",
        str_repr(&counter.scope.descriptor),
        str_repr(&counter.scope.value),
        str_repr(kind)
    )
}

#[cfg(test)]
mod tests {
    use std::io;

    use litellm_redis_client::{Error as ClientError, RedisError, RedisErrorKind};
    use rstest::rstest;

    use super::*;

    fn io_error(kind: io::ErrorKind) -> RedisError {
        io::Error::from(kind).into()
    }

    fn redis(error: ClientError) -> Failure {
        Failure::from(Error::from(error))
    }

    #[test]
    fn a_missing_redis_reads_as_the_runtime_error_python_raises() {
        let failure = Failure::no_redis();
        assert_eq!(failure.exception(), "RuntimeError");
        assert_eq!(failure.to_string(), NO_REDIS);
    }

    #[rstest]
    #[case::the_breaker_refused_the_call(
        redis(ClientError::BreakerOpen),
        Some(ErrorKind::BreakerOpen),
        true
    )]
    #[case::redis_did_not_answer_in_time(
        redis(ClientError::Transport(io_error(io::ErrorKind::TimedOut))),
        Some(ErrorKind::Timeout),
        true
    )]
    #[case::the_connection_failed(
        redis(ClientError::Transport(io_error(io::ErrorKind::ConnectionRefused))),
        Some(ErrorKind::Transport),
        true
    )]
    #[case::redis_rejected_the_command(
        redis(ClientError::Server((RedisErrorKind::Extension, "WRONGTYPE").into())),
        Some(ErrorKind::Rejected),
        false
    )]
    #[case::the_reply_has_another_type(
        redis(ClientError::Decode((RedisErrorKind::UnexpectedReturnType, "not counts").into())),
        Some(ErrorKind::Decode),
        false
    )]
    #[case::a_value_does_not_encode(
        Failure::from(Error::from(litellm_python_compat::Error::TooDeep)),
        Some(ErrorKind::Encode),
        false
    )]
    #[case::memory_failed(
        Failure::from(Error::from(litellm_cache::Error::UnsupportedOperation)),
        Some(ErrorKind::Memory),
        false
    )]
    #[case::there_is_no_redis(Failure::no_redis(), None, false)]
    fn redis_is_unreachable_after_a_breaker_refusal_a_timeout_or_a_failed_connection(
        #[case] failure: Failure,
        #[case] kind: Option<ErrorKind>,
        #[case] unreachable: bool,
    ) {
        assert_eq!(failure.kind(), kind);
        assert_eq!(failure.redis_unreachable(), unreachable);
    }
}
