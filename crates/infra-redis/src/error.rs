/// Failure of a Redis operation; messages never carry connection URLs or credentials.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RedisError {
    /// The keys of one script call do not share a hash tag, so a cluster would reject them.
    #[error("keys do not share one hash tag: {keys:?}")]
    CrossSlot {
        /// The offending keys, in call order.
        keys: Vec<String>,
    },
    /// There is no live connection; the client is reconnecting in the background.
    #[error("redis is down")]
    Down,
    /// Redis did not answer within the response timeout.
    #[error("redis did not answer in time")]
    Timeout,
    /// A connection URL is not one the client accepts; the URL itself is never part of the error.
    #[error("not a valid Redis URL (redis://, rediss://, redis+unix:// or unix://)")]
    InvalidUrl,
    /// Redis rejected the command or replied with an unexpected value.
    #[error("redis command failed: {0}")]
    Command(String),
}
