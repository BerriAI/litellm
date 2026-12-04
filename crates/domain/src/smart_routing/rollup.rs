//! How a user turn updates a router session's cache bookkeeping (§8.24.7), ported from the
//! reference session rollup. A turn is classified against what the session did before: the same
//! model as last turn, a model not seen in the session, or a return to an earlier one. A return
//! that missed the provider's prompt cache is split by whether the model's cache window had
//! already closed when the session came back.

use std::collections::BTreeMap;

pub const CACHE_TTL_5M_SECONDS: u32 = 300;
pub const CACHE_TTL_1H_SECONDS: u32 = 3600;
/// A session id longer than this is stored as `sha256:<hex>`.
pub const SESSION_ID_MAX_CHARS: usize = 256;

/// What a turn did to the provider's cache, from its usage record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheFacts {
    /// The turn has usage telemetry at all.
    pub covered: bool,
    pub read_tokens: u64,
    pub write_ttl_seconds: Option<u32>,
    /// False only when telemetry shows the provider neither read nor wrote the cache; no
    /// telemetry counts as touched, the conservative input for the idle clock.
    pub touched: bool,
}

/// The cache write TTL of a turn: one hour when the 1 h write bucket is non-zero, five minutes
/// when the 5 m bucket is, and five minutes for a write that reports no split.
pub fn write_ttl_seconds(write_1h: u64, write_5m: u64, write_unsplit: u64) -> Option<u32> {
    if write_1h > 0 {
        Some(CACHE_TTL_1H_SECONDS)
    } else if write_5m > 0 || write_unsplit > 0 {
        Some(CACHE_TTL_5M_SECONDS)
    } else {
        None
    }
}

pub fn cache_facts(
    covered: bool,
    read_tokens: u64,
    write_1h: u64,
    write_5m: u64,
    write_unsplit: u64,
) -> CacheFacts {
    let write_ttl_seconds = write_ttl_seconds(write_1h, write_5m, write_unsplit);
    CacheFacts {
        covered,
        read_tokens,
        write_ttl_seconds,
        touched: !covered || read_tokens > 0 || write_ttl_seconds.is_some(),
    }
}

impl CacheFacts {
    /// A cache hit is a read of any cached token.
    pub fn hit(&self) -> bool {
        self.read_tokens > 0
    }
}

/// When a model last touched the cache in this session (epoch seconds) and the TTL of its last
/// write.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelClock {
    pub at: f64,
    pub ttl: Option<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SessionState {
    pub last_turn_at: f64,
    pub last_model: String,
    pub models: BTreeMap<String, ModelClock>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Miss {
    /// The model's cache window had closed when the session came back.
    Expired,
    /// The window was still open and the cache still missed.
    WithinTtl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bucket {
    Same,
    FirstVisit,
    Return(Option<Miss>),
    /// The turn started before the last one the session recorded.
    Unordered,
}

/// The bucket of a turn of `model` starting at `turn_at` (epoch seconds). A session with no
/// state yet starts with a first visit.
pub fn classify_turn(
    state: Option<&SessionState>,
    model: &str,
    turn_at: f64,
    cache: &CacheFacts,
) -> Bucket {
    let Some(state) = state else {
        return Bucket::FirstVisit;
    };
    if turn_at < state.last_turn_at {
        return Bucket::Unordered;
    }
    let Some(clock) = state.models.get(model) else {
        return Bucket::FirstVisit;
    };
    if state.last_model == model {
        return Bucket::Same;
    }
    let miss = match clock.ttl {
        Some(ttl) if cache.covered && !cache.hit() => {
            Some(if turn_at - clock.at > f64::from(ttl) {
                Miss::Expired
            } else {
                Miss::WithinTtl
            })
        }
        _ => None,
    };
    Bucket::Return(miss)
}

/// The state after a turn. A turn that touched the cache moves the model's clock forward (never
/// back); a turn that did not leaves it. The TTL follows the newest write, and an out-of-order
/// turn only fills a TTL that is not known yet.
pub fn apply(
    state: Option<&SessionState>,
    model: &str,
    turn_at: f64,
    cache: &CacheFacts,
) -> SessionState {
    let Some(state) = state else {
        return SessionState {
            last_turn_at: turn_at,
            last_model: model.to_owned(),
            models: BTreeMap::from([(
                model.to_owned(),
                ModelClock {
                    at: turn_at,
                    ttl: cache.write_ttl_seconds,
                },
            )]),
        };
    };
    let in_order = turn_at >= state.last_turn_at;
    let before = state.models.get(model).copied();
    let at = if cache.touched {
        before.map_or(turn_at, |clock| clock.at.max(turn_at))
    } else {
        before.map_or(turn_at, |clock| clock.at)
    };
    let previous_ttl = before.and_then(|clock| clock.ttl);
    let ttl = if in_order {
        cache.write_ttl_seconds.or(previous_ttl)
    } else {
        previous_ttl.or(cache.write_ttl_seconds)
    };
    let mut models = state.models.clone();
    models.insert(model.to_owned(), ModelClock { at, ttl });
    SessionState {
        last_turn_at: state.last_turn_at.max(turn_at),
        last_model: if in_order {
            model.to_owned()
        } else {
            state.last_model.clone()
        },
        models,
    }
}

/// The session id as stored: as is up to 256 characters, else `sha256:` and its hex digest.
pub fn bounded_session_id(session_id: &str) -> String {
    use sha2::{Digest, Sha256};
    if session_id.chars().count() <= SESSION_ID_MAX_CHARS {
        return session_id.to_owned();
    }
    format!(
        "sha256:{}",
        hex::encode(Sha256::digest(session_id.as_bytes()))
    )
}
