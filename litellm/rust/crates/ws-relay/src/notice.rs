//! What a client is told when its session fails: the protocol's error event, then a close frame whose code and reason
//! name the failure

use std::sync::LazyLock;

use litellm_redaction::SecretRedactor;

use crate::peer::Close;

/// RFC 6455 control frames carry at most 125 bytes, two of which hold the status code
const CLOSE_REASON_MAX_BYTES: usize = 123;
const NORMAL: u16 = 1000;
const POLICY_VIOLATION: u16 = 1008;
const INTERNAL_ERROR: u16 = 1011;
const TRY_AGAIN_LATER: u16 = 1013;
/// The close codes an endpoint may send, RFC 6455 section 7.4.1 and the IANA registry
const SENDABLE: [u16; 12] = [
    1000, 1001, 1002, 1003, 1007, 1008, 1009, 1010, 1011, 1012, 1013, 1014,
];

static REDACTOR: LazyLock<SecretRedactor> = LazyLock::new(|| SecretRedactor::new(16));

/// Secrets in text the relay did not write, such as a host error, are scrubbed before a client sees it
pub(crate) fn scrubbed(message: &str) -> String {
    REDACTOR.redact(message)
}

fn close_reason(message: &str, fallback: &str) -> String {
    if message.is_empty() {
        return fallback.to_owned();
    }
    let end = (0..=message.len().min(CLOSE_REASON_MAX_BYTES))
        .rev()
        .find(|end| message.is_char_boundary(*end))
        .unwrap_or_default();
    message[..end].to_owned()
}

pub(crate) fn handshake_refused(status: u16) -> (String, Close) {
    let message = format!("Upstream realtime handshake rejected with HTTP {status}");
    let code = match status {
        401 | 403 => POLICY_VIOLATION,
        429 => TRY_AGAIN_LATER,
        _ => INTERNAL_ERROR,
    };
    let close = Close {
        code,
        reason: close_reason(&message, "Upstream handshake rejected"),
    };
    (message, close)
}

pub(crate) fn relay_failed(message: &str) -> Close {
    Close {
        code: INTERNAL_ERROR,
        reason: close_reason(message, "Internal server error"),
    }
}

pub(crate) fn session_not_allowed() -> Close {
    Close {
        code: POLICY_VIOLATION,
        reason: "Session not allowed".to_owned(),
    }
}

pub(crate) fn normal() -> Close {
    Close {
        code: NORMAL,
        reason: String::new(),
    }
}

/// The provider's close, as the client may receive it. A code an endpoint may not send, such as 1006 for a dropped
/// connection, becomes 1011
pub(crate) fn from_provider(code: u16, reason: &str) -> Close {
    let sendable = SENDABLE.contains(&code) || (3000..5000).contains(&code);
    Close {
        code: if sendable { code } else { INTERNAL_ERROR },
        reason: close_reason(reason, ""),
    }
}

pub(crate) fn is_normal(code: u16) -> bool {
    code == NORMAL
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::short("bad key", "bad key")]
    #[case::empty("", "fallback")]
    #[case::cut_at_limit(&"a".repeat(200), &"a".repeat(123))]
    #[case::cut_before_a_split_character(&format!("{}é", "a".repeat(122)), &"a".repeat(122))]
    fn close_reasons_fit_a_control_frame(#[case] message: &str, #[case] reason: &str) {
        assert_eq!(close_reason(message, "fallback"), reason);
    }

    #[rstest]
    #[case::unauthorized(401, 1008)]
    #[case::forbidden(403, 1008)]
    #[case::rate_limited(429, 1013)]
    #[case::server_error(500, 1011)]
    fn a_refused_handshake_closes_with_a_code_for_its_status(
        #[case] status: u16,
        #[case] code: u16,
    ) {
        let (message, close) = handshake_refused(status);
        assert_eq!(
            message,
            format!("Upstream realtime handshake rejected with HTTP {status}")
        );
        assert_eq!(close.code, code);
        assert_eq!(close.reason, message);
    }

    #[rstest]
    #[case::normal(1000, 1000)]
    #[case::going_away(1001, 1001)]
    #[case::application(4000, 4000)]
    #[case::no_status(1005, 1011)]
    #[case::dropped(1006, 1011)]
    #[case::reserved(1015, 1011)]
    #[case::out_of_range(5000, 1011)]
    fn a_provider_close_reaches_the_client_with_a_sendable_code(
        #[case] code: u16,
        #[case] sent: u16,
    ) {
        assert_eq!(from_provider(code, "r").code, sent);
    }
}
