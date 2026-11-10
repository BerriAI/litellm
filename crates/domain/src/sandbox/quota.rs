//! Admission quotas for runner instances.

use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quotas {
    pub per_org: u32,
    pub per_user: u32,
    pub platform: u32,
    pub retry_after: Duration,
}

/// Live instances already counted for the requesting org, user and the whole platform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Counts {
    pub org: u32,
    pub user: u32,
    pub platform: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuotaLevel {
    Platform,
    Org,
    User,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("instance quota exceeded at the {level:?} level")]
pub struct QuotaExceeded {
    pub level: QuotaLevel,
    pub retry_after: Duration,
}

/// Checks the broadest limit first so a platform-wide saturation is reported as such.
pub fn admit(quotas: &Quotas, current: &Counts) -> Result<(), QuotaExceeded> {
    let levels = [
        (QuotaLevel::Platform, current.platform, quotas.platform),
        (QuotaLevel::Org, current.org, quotas.per_org),
        (QuotaLevel::User, current.user, quotas.per_user),
    ];
    match levels.iter().find(|(_, count, limit)| count >= limit) {
        Some((level, _, _)) => Err(QuotaExceeded {
            level: *level,
            retry_after: quotas.retry_after,
        }),
        None => Ok(()),
    }
}
