//! Licensing state (§6.6, §8.17.10). Licensing is time-driven, so the state is
//! evaluated from the license facts and the evaluation time, not event-driven.

use jiff::{SignedDuration, Timestamp};
use serde::{Deserialize, Serialize};

const EXPIRING_WINDOW_HOURS: i64 = 30 * 24;
const OVER_LIMIT_GRACE_HOURS: i64 = 30 * 24;

/// How long a license stays usable after `expires_at`.
pub fn grace_period(grace_days: u32) -> SignedDuration {
    SignedDuration::from_hours(i64::from(grace_days) * 24)
}

/// The end of the grace period, saturating at the end of the representable time range.
pub fn grace_end(expires_at: Timestamp, grace_days: u32) -> Timestamp {
    expires_at
        .checked_add(grace_period(grace_days))
        .unwrap_or(Timestamp::MAX)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LicenseState {
    Community,
    Pending,
    Valid,
    Expiring,
    Grace,
    OverLimitGrace,
    Lapsed,
}

impl LicenseState {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Community => "community",
            Self::Pending => "pending",
            Self::Valid => "valid",
            Self::Expiring => "expiring",
            Self::Grace => "grace",
            Self::OverLimitGrace => "over_limit_grace",
            Self::Lapsed => "lapsed",
        }
    }

    pub fn controlled_features_available(&self) -> bool {
        matches!(
            self,
            Self::Valid | Self::Expiring | Self::Grace | Self::OverLimitGrace
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LicenseFacts {
    pub not_before: Timestamp,
    pub expires_at: Timestamp,
    pub grace_days: u32,
    pub over_limit_since: Option<Timestamp>,
    pub srl_pending: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LicenseInvalidity {
    Revoked,
    SignatureInvalid,
    InstallIdMismatch,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LicenseInput {
    Absent,
    Invalid(LicenseInvalidity),
    Present(LicenseFacts),
}

pub fn evaluate_state(input: &LicenseInput, t_eval: Timestamp) -> LicenseState {
    let facts = match input {
        LicenseInput::Absent | LicenseInput::Invalid(_) => return LicenseState::Community,
        LicenseInput::Present(facts) => facts,
    };
    if t_eval < facts.not_before || facts.srl_pending {
        return LicenseState::Pending;
    }
    // Signed offset of t_eval from expiry; duration arithmetic cannot overflow.
    let since_expiry = t_eval.duration_since(facts.expires_at);
    let grace = grace_period(facts.grace_days);
    let by_expiry = if since_expiry >= grace {
        LicenseState::Lapsed
    } else if since_expiry >= SignedDuration::ZERO {
        LicenseState::Grace
    } else if since_expiry >= -SignedDuration::from_hours(EXPIRING_WINDOW_HOURS) {
        LicenseState::Expiring
    } else {
        LicenseState::Valid
    };
    match (by_expiry, facts.over_limit_since) {
        (LicenseState::Valid | LicenseState::Expiring, Some(since)) => {
            if t_eval.duration_since(since) >= SignedDuration::from_hours(OVER_LIMIT_GRACE_HOURS) {
                LicenseState::Lapsed
            } else {
                LicenseState::OverLimitGrace
            }
        }
        _ => by_expiry,
    }
}
