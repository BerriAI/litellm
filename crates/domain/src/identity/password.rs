//! Local password policy (§8.21.10); hashing and the HIBP lookup live outside the domain.

use serde::{Deserialize, Serialize};

use super::{PolicyError, within};

/// No password may exceed this many characters, whatever the policy.
pub const MAX_PASSWORD_CHARS: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PasswordPolicy {
    pub min_len: u8,
    pub hibp: bool,
}

impl Default for PasswordPolicy {
    fn default() -> PasswordPolicy {
        PasswordPolicy {
            min_len: 12,
            hibp: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum PasswordRejection {
    #[error("password must have at least {min} characters")]
    TooShort { min: u8 },
    #[error("password must have at most 128 characters")]
    TooLong,
}

pub fn validate_policy(p: &PasswordPolicy) -> Result<(), PolicyError> {
    within((8..=128).contains(&p.min_len), "min_len")
}

/// Lengths count characters, not bytes.
pub fn check_password(p: &PasswordPolicy, candidate: &str) -> Result<(), PasswordRejection> {
    let chars = candidate.chars().count();
    if chars < usize::from(p.min_len) {
        return Err(PasswordRejection::TooShort { min: p.min_len });
    }
    if chars > MAX_PASSWORD_CHARS {
        return Err(PasswordRejection::TooLong);
    }
    Ok(())
}
