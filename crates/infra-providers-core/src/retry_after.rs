//! `Retry-After`-style headers: delay seconds or an HTTP-date (RFC 9110 §10.2.3).

use std::time::Duration;

use http::HeaderMap;
use jiff::Timestamp;
use jiff::fmt::rfc2822::DateTimeParser;

/// The delay of the first header in `names` order whose value parses; a negative delay or a
/// past date is zero.
pub fn retry_after(headers: &HeaderMap, names: &[&str], now: Timestamp) -> Option<Duration> {
    names
        .iter()
        .flat_map(|name| headers.get_all(*name))
        .find_map(|value| parse(value.to_str().ok()?.trim(), now))
}

fn parse(value: &str, now: Timestamp) -> Option<Duration> {
    match value.parse::<f64>() {
        Ok(secs) if secs.is_finite() => Duration::try_from_secs_f64(secs.max(0.0)).ok(),
        Ok(_) => None,
        Err(_) => {
            let at = DateTimeParser::new().parse_timestamp(value).ok()?;
            Some(Duration::try_from(at.duration_since(now)).unwrap_or(Duration::ZERO))
        }
    }
}
