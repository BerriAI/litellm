//! Read cache: only successful resolutions are stored, so a failure or a missing secret is
//! always retried against the backend. Time is passed in, which keeps the TTL rule exact.

use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use litellm_util::secret::SecretValue;

#[derive(Clone)]
struct Entry {
    value: SecretValue,
    inserted_at: Timestamp,
}

pub struct ReadCache {
    ttl: SignedDuration,
    entries: moka::sync::Cache<String, Entry>,
}

impl ReadCache {
    pub fn new(ttl: Duration, max_entries: u64) -> Self {
        Self {
            ttl: SignedDuration::try_from(ttl).unwrap_or(SignedDuration::MAX),
            entries: moka::sync::Cache::new(max_entries),
        }
    }

    /// A hit lives while `0 <= now - inserted_at < ttl`; anything else is a miss and evicts.
    pub fn get(&self, key: &str, now: Timestamp) -> Option<SecretValue> {
        let entry = self.entries.get(key)?;
        let age = now.duration_since(entry.inserted_at);
        if age >= SignedDuration::ZERO && age < self.ttl {
            Some(entry.value)
        } else {
            self.entries.invalidate(key);
            None
        }
    }

    pub fn insert(&self, key: &str, v: SecretValue, now: Timestamp) {
        self.entries.insert(
            key.to_owned(),
            Entry {
                value: v,
                inserted_at: now,
            },
        );
        self.entries.run_pending_tasks();
    }
}
