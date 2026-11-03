//! Login throttling parameters and keys (§8.21.10, D11); the counters live in Redis.

use std::net::{IpAddr, Ipv6Addr};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::{PolicyError, within};

/// Cross-source failures for one username at which an `identity` alert is raised.
pub const SLOW_ALERT_AT: u32 = 20;

const SLOW_DELAY_BASE_MS: u64 = 250;
const SLOW_DELAY_CAP_MS: u64 = 5_000;
const MAX_PERIOD_S: u32 = 86_400;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ThrottleParams {
    pub max_failures: u32,
    pub window_s: u32,
    pub ban_s: u32,
}

impl Default for ThrottleParams {
    fn default() -> ThrottleParams {
        ThrottleParams {
            max_failures: 10,
            window_s: 60,
            ban_s: 300,
        }
    }
}

/// Adjustable but never off: at most 100 failures per window, periods of at most a day.
pub fn validate_throttle(p: &ThrottleParams) -> Result<(), PolicyError> {
    within((1..=100).contains(&p.max_failures), "max_failures")?;
    within((10..=MAX_PERIOD_S).contains(&p.window_s), "window_s")?;
    within((1..=MAX_PERIOD_S).contains(&p.ban_s), "ban_s")
}

/// The counting source: an IPv4 address (IPv4-mapped IPv6 included) as is, an IPv6 address as its
/// /64 network, since one host commonly holds a whole /64.
pub fn throttle_source(ip: IpAddr) -> String {
    match ip.to_canonical() {
        IpAddr::V4(v4) => v4.to_string(),
        IpAddr::V6(v6) => {
            let [a, b, c, d, ..] = v6.segments();
            let network = Ipv6Addr::new(a, b, c, d, 0, 0, 0, 0);
            format!("{network}/64")
        }
    }
}

/// A [`throttle_source`] value that can only be built from an address, so it is safe inside a Redis
/// hash tag.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ThrottleSource(String);

impl ThrottleSource {
    pub fn of(ip: IpAddr) -> ThrottleSource {
        ThrottleSource(throttle_source(ip))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// The delay before answering a failed login for a username with `failures_for_username`
/// cross-source failures: none for 0, else `min(5 s, 250 ms × 2^(n-1))`.
pub fn slow_delay(failures_for_username: u32) -> Duration {
    let Some(exponent) = failures_for_username.checked_sub(1) else {
        return Duration::ZERO;
    };
    let ms = 2u64
        .checked_pow(exponent)
        .and_then(|factor| factor.checked_mul(SLOW_DELAY_BASE_MS))
        .map_or(SLOW_DELAY_CAP_MS, |ms| ms.min(SLOW_DELAY_CAP_MS));
    Duration::from_millis(ms)
}
