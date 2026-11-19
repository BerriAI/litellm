//! Outcome of firing an agent's kill switch webhook (§8.23.7): the webhook is called once and the
//! agent's state is not changed here.

pub const RESPONSE_BODY_MAX_CHARS: usize = 2000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KillOutcome {
    Ok200,
    BadGateway502,
    Unconfigured400,
}

impl KillOutcome {
    pub fn status(&self) -> u16 {
        match self {
            KillOutcome::Ok200 => 200,
            KillOutcome::BadGateway502 => 502,
            KillOutcome::Unconfigured400 => 400,
        }
    }
}

/// `status` is `None` when the webhook produced no HTTP response (connection failure, timeout).
pub fn outcome(configured: bool, status: Option<u16>) -> KillOutcome {
    match (configured, status) {
        (false, _) => KillOutcome::Unconfigured400,
        (true, Some(status)) if (200..300).contains(&status) => KillOutcome::Ok200,
        (true, _) => KillOutcome::BadGateway502,
    }
}

/// The first `max_chars` characters of `body`.
pub fn truncate(body: &str, max_chars: usize) -> &str {
    match body.char_indices().nth(max_chars) {
        Some((end, _)) => body.get(..end).unwrap_or(body),
        None => body,
    }
}
