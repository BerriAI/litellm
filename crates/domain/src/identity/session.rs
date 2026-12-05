//! Session lifetime and the post-login redirect target (§8.21.10, D13, Review Focus 1).

use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use serde::{Deserialize, Serialize};

use super::{PolicyError, within};

const MIN_IDLE_S: u32 = 300;
const MAX_ABSOLUTE_S: u32 = 30 * 86_400;
const MAX_DECODE_ROUNDS: u8 = 4;
const MAX_RETURN_TO_LEN: usize = 2_048;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SessionPolicy {
    pub idle_s: u32,
    pub absolute_s: u32,
}

impl Default for SessionPolicy {
    fn default() -> SessionPolicy {
        SessionPolicy {
            idle_s: 28_800,
            absolute_s: 86_400,
        }
    }
}

/// `300 ≤ idle_s ≤ absolute_s ≤ 30 days`.
pub fn validate_session_policy(p: &SessionPolicy) -> Result<(), PolicyError> {
    within(p.idle_s >= MIN_IDLE_S, "idle_s")?;
    within(
        p.idle_s <= p.absolute_s && p.absolute_s <= MAX_ABSOLUTE_S,
        "absolute_s",
    )
}

/// A session lives while both its idle and its absolute deadline are still ahead of `now`.
pub fn session_alive(
    created_at: Timestamp,
    last_seen_at: Timestamp,
    now: Timestamp,
    p: &SessionPolicy,
) -> bool {
    !ttl_for(created_at, last_seen_at, now, p).is_zero()
}

/// Time left until the nearer of the idle and the absolute deadline; zero once either passed. A
/// timestamp in the future (clock skew between instances) never extends either limit.
pub fn ttl_for(
    created_at: Timestamp,
    last_seen_at: Timestamp,
    now: Timestamp,
    p: &SessionPolicy,
) -> Duration {
    remaining(last_seen_at, p.idle_s, now).min(remaining(created_at, p.absolute_s, now))
}

fn remaining(since: Timestamp, limit_s: u32, now: Timestamp) -> Duration {
    let limit = SignedDuration::from_secs(i64::from(limit_s));
    match limit.checked_sub(now.duration_since(since)) {
        Some(left) if left.is_positive() => left.min(limit).unsigned_abs(),
        _ => Duration::ZERO,
    }
}

/// `raw` when it is a same-origin relative path, else `/`. The value must be at most 2048 bytes of
/// printable ASCII and its path part, percent-decoded until stable (at most four rounds), must
/// start with a single `/` not followed by `/` or `\`, and carry no backslash, control character or
/// `.`/`..` segment.
pub fn return_to(raw: Option<&str>) -> String {
    raw.filter(|raw| same_origin_path(raw))
        .unwrap_or("/")
        .to_owned()
}

fn same_origin_path(raw: &str) -> bool {
    if raw.is_empty() || raw.len() > MAX_RETURN_TO_LEN || !raw.bytes().all(|b| b.is_ascii_graphic())
    {
        return false;
    }
    let path = raw.split(['?', '#']).next().unwrap_or_default();
    fully_decoded(path, MAX_DECODE_ROUNDS).is_some_and(|decoded| relative_path(&decoded))
}

fn fully_decoded(s: &str, rounds_left: u8) -> Option<String> {
    if !s.contains('%') {
        return Some(s.to_owned());
    }
    fully_decoded(&percent_decode(s)?, rounds_left.checked_sub(1)?)
}

pub(crate) fn percent_decode(s: &str) -> Option<String> {
    let mut bytes = s.bytes();
    let mut out = Vec::with_capacity(s.len());
    while let Some(b) = bytes.next() {
        if b == b'%' {
            let high = hex_digit(bytes.next()?)?;
            let low = hex_digit(bytes.next()?)?;
            out.push(high << 4 | low);
        } else {
            out.push(b);
        }
    }
    String::from_utf8(out).ok()
}

fn hex_digit(b: u8) -> Option<u8> {
    char::from(b)
        .to_digit(16)
        .and_then(|d| u8::try_from(d).ok())
}

fn relative_path(decoded: &str) -> bool {
    decoded.strip_prefix('/').is_some_and(|rest| {
        !rest.starts_with(['/', '\\'])
            && !rest.contains('\\')
            && !rest.chars().any(char::is_control)
            && !rest.split('/').any(|segment| matches!(segment, "." | ".."))
    })
}
