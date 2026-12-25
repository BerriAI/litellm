use crate::DecodeError;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Redis(#[from] litellm_redis_client::Error),
    #[error(transparent)]
    Memory(#[from] litellm_cache::Error),
    #[error(transparent)]
    Decode(#[from] DecodeError),
    #[error("the value is not JSON serializable: {0}")]
    Encode(#[from] litellm_python_compat::Error),
}

impl Error {
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::Redis(error) => error.into(),
            Self::Memory(_) => ErrorKind::Memory,
            Self::Decode(_) => ErrorKind::Decode,
            Self::Encode(_) => ErrorKind::Encode,
        }
    }
}

/// The failure class a host reports with a store error, `timeout` and `breaker_open` being the ones a
/// caller may drop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
pub enum ErrorKind {
    #[strum(serialize = "breaker_open")]
    BreakerOpen,
    #[strum(serialize = "timeout")]
    Timeout,
    #[strum(serialize = "transport")]
    Transport,
    #[strum(serialize = "rejected")]
    Rejected,
    #[strum(serialize = "decode")]
    Decode,
    #[strum(serialize = "encode")]
    Encode,
    #[strum(serialize = "memory")]
    Memory,
}

impl ErrorKind {
    pub fn may_have_applied(self) -> bool {
        matches!(self, Self::Timeout | Self::Decode)
    }
}

impl From<&Error> for ErrorKind {
    fn from(error: &Error) -> Self {
        error.kind()
    }
}

impl From<&litellm_redis_client::Error> for ErrorKind {
    fn from(error: &litellm_redis_client::Error) -> Self {
        use litellm_redis_client::Error;
        match error {
            Error::BreakerOpen => Self::BreakerOpen,
            Error::Transport(error) if error.is_timeout() => Self::Timeout,
            Error::Transport(_) => Self::Transport,
            Error::Server(_) => Self::Rejected,
            Error::Decode(_) => Self::Decode,
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::ErrorKind;

    #[rstest]
    #[case::timed_out_after_sending(ErrorKind::Timeout, true)]
    #[case::ran_but_replied_unreadably(ErrorKind::Decode, true)]
    #[case::never_sent_past_the_breaker(ErrorKind::BreakerOpen, false)]
    #[case::refused_or_dropped_connection(ErrorKind::Transport, false)]
    #[case::rejected_by_redis(ErrorKind::Rejected, false)]
    #[case::never_encoded(ErrorKind::Encode, false)]
    #[case::memory_only(ErrorKind::Memory, false)]
    fn only_a_command_redis_may_have_run_counts_as_possibly_applied(
        #[case] kind: ErrorKind,
        #[case] may_have_applied: bool,
    ) {
        assert_eq!(kind.may_have_applied(), may_have_applied);
    }
}
