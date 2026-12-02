use ulid::Ulid;

pub(crate) const IF_MATCH: &str = "If-Match";
pub(crate) const IDEMPOTENCY_KEY: &str = "Idempotency-Key";

/// A client chosen key that makes a create safe to retry: the same key and body is one write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdempotencyKey(String);

impl IdempotencyKey {
    pub fn new_random() -> IdempotencyKey {
        IdempotencyKey(Ulid::new().to_string())
    }

    /// A caller-derived key, for a replay that must repeat the same key (an import by row).
    pub fn from_text(text: impl Into<String>) -> IdempotencyKey {
        IdempotencyKey(text.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// What a write says about itself: the version it read (`If-Match`) and its idempotency key.
#[derive(Debug, Clone, Default)]
pub struct WriteOptions {
    pub if_match: Option<u64>,
    pub idempotency_key: Option<IdempotencyKey>,
}
