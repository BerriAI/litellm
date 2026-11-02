//! `Retry-After`-style headers: delay seconds or an HTTP-date (RFC 9110 §10.2.3).

use std::time::Duration;

use http::HeaderMap;
use jiff::Timestamp;
use jiff::fmt::rfc2822::DateTimeParser;

/// Longest delay reported; a larger value (or a far-future date) is clamped to it.
pub const MAX_RETRY_AFTER: Duration = Duration::from_secs(3600);

/// The delay of the first header in `names` order whose value parses, within
/// `0..=MAX_RETRY_AFTER`: a negative delay or a past date is zero.
pub fn retry_after(headers: &HeaderMap, names: &[&str], now: Timestamp) -> Option<Duration> {
    names
        .iter()
        .flat_map(|name| headers.get_all(*name))
        .find_map(|value| parse(value.to_str().ok()?.trim(), now))
}

fn parse(value: &str, now: Timestamp) -> Option<Duration> {
    match value.parse::<f64>() {
        Ok(secs) if !secs.is_nan() => {
            Duration::try_from_secs_f64(secs.clamp(0.0, MAX_RETRY_AFTER.as_secs_f64())).ok()
        }
        Ok(_) => None,
        Err(_) => {
            let at = DateTimeParser::new().parse_timestamp(value).ok()?;
            Some(
                Duration::try_from(at.duration_since(now))
                    .unwrap_or(Duration::ZERO)
                    .min(MAX_RETRY_AFTER),
            )
        }
    }
}
