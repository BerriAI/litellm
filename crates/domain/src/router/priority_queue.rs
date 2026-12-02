//! The request priority queue (§8.24.8, scheduling dimension): a request that finds no usable
//! deployment waits in a queue per model group, lower priority number first, earlier arrival
//! first. This module holds the pure rules: the ordering score, the parse of the request's
//! priority and the bounded queue model that the Redis implementation mirrors.
//!
//! The queue is shared by every request of the group by design. What keeps one tenant from
//! starving the others is the cap on the entries one principal may hold (`max_per_principal`),
//! applied before an entry is accepted: a principal at its cap is refused and never queued.

use std::collections::BTreeMap;
use std::time::Duration;

/// Bits of the score that hold the arrival time. Milliseconds since the Unix epoch already need
/// 41 bits, so the priority sits above 42 bits: `255 << 42` plus an arrival stays below 2^50 and
/// is exact as the double a Redis sorted set stores.
pub const ARRIVAL_BITS: u32 = 42;

const MAX_ARRIVAL_MS: u64 = (1 << ARRIVAL_BITS) - 1;

/// The ordering key of a queued request: `priority × 2^42 + arrival_ms`.
pub fn score(priority: u8, arrival_ms: u64) -> u64 {
    (u64::from(priority) << ARRIVAL_BITS) | arrival_ms.min(MAX_ARRIVAL_MS)
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PriorityError {
    #[error("priority `{0}` is not an integer from 0 to 255")]
    Invalid(String),
}

/// The scheduling priority of a request, `0` first (§8.24.8). No value takes `default`. A value
/// outside 0 to 255 takes `default` when `drop_params` is in force and is a 400 otherwise (the
/// order of the legacy `request_priority.py`). A value that starts with a letter is the class
/// label of the admission dimension (the same request field carries both, §8.24.8), not a queue
/// priority, so it takes `default` too.
pub fn parse_priority(
    raw: Option<&str>,
    default: u8,
    drop_params: bool,
) -> Result<u8, PriorityError> {
    let Some(raw) = raw else {
        return Ok(default);
    };
    if raw.chars().next().is_some_and(char::is_alphabetic) {
        return Ok(default);
    }
    match raw.parse::<u8>() {
        Ok(priority) => Ok(priority),
        Err(_) if drop_params => Ok(default),
        Err(_) => Err(PriorityError::Invalid(raw.to_owned())),
    }
}

/// The bounds of one group's queue. All come from configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueueLimits {
    /// Entries a group queue holds.
    pub max_len: usize,
    /// Entries one principal holds in one group queue.
    pub max_per_principal: usize,
    /// How long an entry lives without its owner removing it, so a crashed instance leaves
    /// nothing behind.
    pub member_ttl: Duration,
    /// The poll that backs up the wake-up messages.
    pub poll: Duration,
    /// The priority of a request that names none.
    pub default_priority: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    GroupFull,
    PrincipalFull,
}

/// One entry of the model: who owns it, its ordering score and when it expires.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Entry {
    principal: String,
    score: u64,
    expires_ms: u64,
}

/// The queue of one group as the rules define it; the Redis implementation keeps the same
/// state in sorted sets and a test compares the two on the same operations.
#[derive(Debug, Default)]
pub struct QueueModel {
    entries: BTreeMap<String, Entry>,
}

impl QueueModel {
    fn prune(&mut self, now_ms: u64) {
        self.entries.retain(|_, entry| entry.expires_ms > now_ms);
    }

    /// Accepts `member` unless a bound is reached. A member that is already queued is accepted
    /// again unchanged.
    pub fn enqueue(
        &mut self,
        member: &str,
        principal: &str,
        score: u64,
        now_ms: u64,
        limits: &QueueLimits,
    ) -> Result<(), Refusal> {
        self.prune(now_ms);
        if self.entries.contains_key(member) {
            return Ok(());
        }
        if self.entries.len() >= limits.max_len {
            return Err(Refusal::GroupFull);
        }
        let held = self
            .entries
            .values()
            .filter(|entry| entry.principal == principal)
            .count();
        if held >= limits.max_per_principal {
            return Err(Refusal::PrincipalFull);
        }
        let ttl_ms = u64::try_from(limits.member_ttl.as_millis()).unwrap_or(u64::MAX);
        self.entries.insert(
            member.to_owned(),
            Entry {
                principal: principal.to_owned(),
                score,
                expires_ms: now_ms.saturating_add(ttl_ms),
            },
        );
        Ok(())
    }

    /// The zero-based position of `member` in score order, equal scores in member order (the
    /// order a Redis sorted set keeps); `None` when it is not queued.
    pub fn rank(&mut self, member: &str, now_ms: u64) -> Option<usize> {
        self.prune(now_ms);
        let own = self.entries.get(member)?;
        Some(
            self.entries
                .iter()
                .filter(|(other, entry)| {
                    (entry.score, other.as_str()) < (own.score, member)
                })
                .count(),
        )
    }

    pub fn remove(&mut self, member: &str) {
        self.entries.remove(member);
    }

    pub fn len(&mut self, now_ms: u64) -> usize {
        self.prune(now_ms);
        self.entries.len()
    }

    pub fn is_empty(&mut self, now_ms: u64) -> bool {
        self.len(now_ms) == 0
    }
}
