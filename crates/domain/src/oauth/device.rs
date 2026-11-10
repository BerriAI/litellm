//! Device authorization (RFC 8628) rules.

use std::time::Duration;

const USER_CODE_ALPHABET: &str = "BCDFGHJKLMNPQRSTVWXZ";
const USER_CODE_LEN: usize = 8;
const DEVICE_CODE_TTL: Duration = Duration::from_secs(600);
const SLOW_DOWN_STEP: Duration = Duration::from_secs(5);

/// Consonants only (RFC 8628 §6.1): no vowels to spell words, no look-alike digits.
pub fn user_code_alphabet() -> &'static str {
    USER_CODE_ALPHABET
}

pub fn expires_in() -> Duration {
    DEVICE_CODE_TTL
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserCode(String);

impl UserCode {
    /// Accepts the code as typed: case and separators are ignored.
    pub fn parse(raw: &str) -> Option<UserCode> {
        let compact: String = raw
            .chars()
            .filter(|c| !matches!(c, '-' | ' '))
            .map(|c| c.to_ascii_uppercase())
            .collect();
        let valid = compact.chars().count() == USER_CODE_LEN
            && compact.chars().all(|c| USER_CODE_ALPHABET.contains(c));
        valid.then_some(UserCode(compact))
    }

    pub fn from_indices(indices: [usize; USER_CODE_LEN]) -> Option<UserCode> {
        let alphabet = USER_CODE_ALPHABET.as_bytes();
        let chars: Option<String> = indices
            .iter()
            .map(|i| alphabet.get(*i).map(|b| char::from(*b)))
            .collect();
        chars.map(UserCode)
    }

    pub fn display(&self) -> String {
        let (head, tail) = self.0.split_at_checked(4).unwrap_or((self.0.as_str(), ""));
        format!("{head}-{tail}")
    }

    pub fn canonical(&self) -> &str {
        &self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PollVerdict {
    Proceed,
    SlowDown { new_interval: Duration },
}

/// A poll that arrives before `poll_interval` has passed since the previous one is answered with
/// `slow_down` and a larger interval (RFC 8628 §3.5).
pub fn slow_down(
    poll_interval: Duration,
    last_poll: jiff::Timestamp,
    now: jiff::Timestamp,
) -> PollVerdict {
    let elapsed = now.duration_since(last_poll);
    if elapsed.is_negative() || elapsed.unsigned_abs() < poll_interval {
        return PollVerdict::SlowDown {
            new_interval: poll_interval.saturating_add(SLOW_DOWN_STEP),
        };
    }
    PollVerdict::Proceed
}
