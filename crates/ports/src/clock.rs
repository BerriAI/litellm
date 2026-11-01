//! Replaceable sources of time and identifiers (the only fakeable seams, design §11).

/// Wall-clock time source.
pub trait Clock: Send + Sync {
    fn now(&self) -> jiff::Timestamp;
}

/// Source of fresh ULIDs.
pub trait IdGen: Send + Sync {
    fn ulid(&self) -> ulid::Ulid;
}
