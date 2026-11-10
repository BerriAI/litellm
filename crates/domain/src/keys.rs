//! API key format, hashing and lifecycle due-ness (design §8.1, §6.1; D18, D27).
//!
//! Pure rules only: randomness arrives as raw bytes from the caller (the `SecretRng` port),
//! and a key's plaintext is a `SecretValue`. A rotation successor must keep its predecessor's
//! owner and bound role; that invariant is enforced where the successor row is built
//! (Task 16's `KeyRepo`/rotate use case), not by anything in this module.

use std::fmt;

use jiff::{SignedDuration, Timestamp};
use litellm_util::secret::SecretValue;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use zeroize::Zeroizing;

use crate::state::api_key::{ApiKeyEvent, ApiKeyState};

const MARKER: &str = "sk-";
const PREFIX_LEN: usize = 8;
const SECRET_LEN: usize = 32;
const ALPHABET: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
/// Largest multiple of 62 that fits in a byte (62 * 4); bytes at or above it would bias `% 62`.
const REJECT_FROM: u8 = 248;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum KeyFormatError {
    #[error("token does not match sk-<8>-<32> base62")]
    WrongShape,
    #[error("not enough usable random bytes; fetch more")]
    NotEnoughEntropy,
}

/// The 8 base62 characters following `sk-`; safe to log and persist.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KeyPrefix([u8; PREFIX_LEN]);

impl KeyPrefix {
    pub fn parse(text: &str) -> Result<KeyPrefix, KeyFormatError> {
        let bytes: [u8; PREFIX_LEN] = text
            .as_bytes()
            .try_into()
            .map_err(|_| KeyFormatError::WrongShape)?;
        if bytes.iter().all(u8::is_ascii_alphanumeric) {
            Ok(KeyPrefix(bytes))
        } else {
            Err(KeyFormatError::WrongShape)
        }
    }

    pub fn as_bytes(&self) -> &[u8; PREFIX_LEN] {
        &self.0
    }
}

impl fmt::Display for KeyPrefix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0
            .iter()
            .try_for_each(|byte| fmt::Write::write_char(f, char::from(*byte)))
    }
}

/// `sha256` of the full key string; the only form of a key that is persisted.
#[derive(Debug, Clone, Copy)]
pub struct KeyHash(pub [u8; 32]);

#[derive(Debug, Clone, Copy)]
pub struct ParsedKey {
    pub prefix: KeyPrefix,
    pub hash: KeyHash,
}

/// Appends `count` base62 characters mapped from `bytes` by rejection sampling (no modulo bias).
fn sample_into(bytes: &[u8], count: usize, out: &mut String) -> Result<(), KeyFormatError> {
    let mut pushed = 0;
    let chars = bytes
        .iter()
        .filter(|byte| **byte < REJECT_FROM)
        .filter_map(|byte| ALPHABET.get(usize::from(*byte % 62)))
        .take(count);
    for ch in chars {
        out.push(char::from(*ch));
        pushed += 1;
    }
    if pushed == count {
        Ok(())
    } else {
        Err(KeyFormatError::NotEnoughEntropy)
    }
}

/// Renders `sk-<prefix8>-<secret32>` from raw random bytes. `NotEnoughEntropy` means the
/// caller should draw more bytes and retry. The plaintext is built in one zeroizing buffer
/// that is moved, not copied, into the returned `SecretValue`.
pub fn render_key(
    prefix_bytes: &[u8],
    secret_bytes: &[u8],
) -> Result<(SecretValue, KeyPrefix), KeyFormatError> {
    render_marked(MARKER, prefix_bytes, secret_bytes)
}

/// [`render_key`] for a token family with its own `marker` (`scim-`).
pub fn render_marked(
    marker: &str,
    prefix_bytes: &[u8],
    secret_bytes: &[u8],
) -> Result<(SecretValue, KeyPrefix), KeyFormatError> {
    let mut key = Zeroizing::new(String::with_capacity(
        marker.len() + PREFIX_LEN + 1 + SECRET_LEN,
    ));
    key.push_str(marker);
    sample_into(prefix_bytes, PREFIX_LEN, &mut key)?;
    key.push('-');
    sample_into(secret_bytes, SECRET_LEN, &mut key)?;
    let prefix = key
        .get(marker.len()..marker.len() + PREFIX_LEN)
        .ok_or(KeyFormatError::WrongShape)
        .and_then(KeyPrefix::parse)?;
    Ok((SecretValue::new(std::mem::take(&mut *key)), prefix))
}

/// Strict `^sk-[0-9A-Za-z]{8}-[0-9A-Za-z]{32}$`; anything else is never looked up.
pub fn parse_key(token: &str) -> Result<ParsedKey, KeyFormatError> {
    parse_marked(MARKER, token)
}

/// [`parse_key`] for a token family with its own `marker`.
pub fn parse_marked(marker: &str, token: &str) -> Result<ParsedKey, KeyFormatError> {
    let (prefix, secret) = token
        .strip_prefix(marker)
        .and_then(|rest| rest.split_once('-'))
        .ok_or(KeyFormatError::WrongShape)?;
    let secret_ok =
        secret.len() == SECRET_LEN && secret.bytes().all(|byte| byte.is_ascii_alphanumeric());
    if !secret_ok {
        return Err(KeyFormatError::WrongShape);
    }
    Ok(ParsedKey {
        prefix: KeyPrefix::parse(prefix)?,
        hash: hash_token(token),
    })
}

/// `sha256` of a presented token's UTF-8 bytes: the hash of a well-formed key (D18), and the
/// form in which a configured master key is compared (D29).
pub fn hash_token(token: &str) -> KeyHash {
    KeyHash(Sha256::digest(token.as_bytes()).into())
}

pub fn hash_matches(stored: &KeyHash, presented: &KeyHash) -> bool {
    stored.0.ct_eq(&presented.0).into()
}

/// D27 defaults: 24 h rotation grace, 7 d claim window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RotationPolicy {
    pub grace: SignedDuration,
    pub claim_window: SignedDuration,
}

impl Default for RotationPolicy {
    fn default() -> Self {
        Self {
            grace: SignedDuration::from_hours(24),
            claim_window: SignedDuration::from_hours(24 * 7),
        }
    }
}

/// The persisted instants that drive a key's time-based transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyTimes {
    pub expires_at: Option<Timestamp>,
    pub grace_until: Option<Timestamp>,
    pub claim_expires_at: Option<Timestamp>,
    pub next_rotation_at: Option<Timestamp>,
}

/// The time-based event due for a key at `now`, if any (D27, every deadline is `<= now`):
/// rotating past grace, pending claim past its window, active/blocked past `expires_at`.
/// `next_rotation_at` spawns a new pending key rather than transitioning this one, so it is
/// not considered here.
pub fn lifecycle_due(state: &ApiKeyState, facts: &KeyTimes, now: Timestamp) -> Option<ApiKeyEvent> {
    let due = |at: Option<Timestamp>| at.is_some_and(|at| at <= now);
    match state {
        ApiKeyState::Rotating => due(facts.grace_until).then_some(ApiKeyEvent::GraceElapsed),
        ApiKeyState::PendingClaim => {
            due(facts.claim_expires_at).then_some(ApiKeyEvent::ClaimExpired)
        }
        ApiKeyState::Active | ApiKeyState::Blocked(_) => {
            due(facts.expires_at).then_some(ApiKeyEvent::Expire)
        }
        ApiKeyState::Expired | ApiKeyState::Revoked => None,
    }
}

/// Whether periodic rotation (D27) should spawn a pending claim for a key at `now`: an `active`
/// key whose `next_rotation_at` has passed. A time-based transition due at the same instant
/// ([`lifecycle_due`]) takes precedence.
pub fn rotation_due(state: &ApiKeyState, facts: &KeyTimes, now: Timestamp) -> bool {
    matches!(state, ApiKeyState::Active) && facts.next_rotation_at.is_some_and(|at| at <= now)
}
