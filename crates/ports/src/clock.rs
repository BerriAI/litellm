//! Replaceable sources of time and identifiers (the only fakeable seams, design §11).

/// Wall-clock time source.
pub trait Clock: Send + Sync {
    fn now(&self) -> jiff::Timestamp;
}

/// Source of fresh ULIDs.
pub trait IdGen: Send + Sync {
    fn ulid(&self) -> ulid::Ulid;
}

/// Source of key material (D18): fills `buf` with cryptographically secure random bytes.
/// Not a fakeable seam: tests use the production implementation too.
pub trait SecretRng: Send + Sync {
    fn fill(&self, buf: &mut [u8]);
}

/// Source of the random draws that break ties between equally good deployments (D43). Tests
/// replace it with a fixed sequence so that selection is deterministic.
pub trait RandomDraw: Send + Sync {
    fn draw(&self) -> u64;
}
