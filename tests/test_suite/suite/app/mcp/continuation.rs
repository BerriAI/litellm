//! The sealed continuation of a 2026-07-28 stateless interaction (plan P7 Task 22, design
//! §8.10.5): what binds a token, and that any instance holding the key ring opens it.

use jiff::{SignedDuration, Timestamp};
use litellm_app::mcp::continuation::{
    ContinuationError, ContinuationSealer, fresh_nonce, op_digest, target_digest,
};
use litellm_domain::mcp::continuation::{
    ContinuationInvalid, ContinuationState, Expect, InputResponse, MAX_STATE_TOKEN,
};
use litellm_domain::mcp::session::RouteScope;
use litellm_ports::secrets::{SubkeyPurpose, SubkeySource};
use litellm_util::envelope::EnvelopeError;
use serde_json::{Value, json};
use zeroize::Zeroizing;

/// A key ring: the first key seals, every key opens.
struct Ring(Vec<[u8; 32]>);

impl SubkeySource for Ring {
    fn subkeys(&self, _: SubkeyPurpose) -> Result<Vec<Zeroizing<[u8; 32]>>, EnvelopeError> {
        Ok(self.0.iter().map(|key| Zeroizing::new(*key)).collect())
    }
}

fn ring(keys: &[u8]) -> ContinuationSealer<Ring> {
    ContinuationSealer::new(Ring(keys.iter().map(|k| [*k; 32]).collect()))
}

struct Call {
    principal: &'static str,
    op: [u8; 32],
    target: [u8; 32],
}

fn call() -> Call {
    Call {
        principal: "principal-a",
        op: op_digest(
            "tools/call",
            &json!({"name": "echo", "arguments": {"text": "x"}}),
        ),
        target: target_digest(&RouteScope::Aggregate, "echo"),
    }
}

fn expect(call: &Call) -> Expect<'_> {
    Expect {
        principal: call.principal,
        op_digest: call.op,
        target_digest: call.target,
    }
}

fn issue(call: &Call, upstream: Option<String>, now: Timestamp) -> ContinuationState {
    ContinuationState::first_issue(
        call.principal.to_owned(),
        call.op,
        call.target,
        upstream,
        fresh_nonce(),
        now,
    )
    .unwrap()
}

#[test]
fn mrtr_continuation_resumes_on_any_instance() {
    let (a, b) = (ring(&[1]), ring(&[1]));
    let c = call();
    let now = Timestamp::now();
    let state = issue(&c, Some("upstream-state".to_owned()), now);
    let token = a.seal(&state).unwrap();
    assert!(
        !token.contains("upstream-state"),
        "the upstream state is sealed"
    );
    let opened = b.open(&token, &expect(&c), now).unwrap();
    assert_eq!(
        opened.upstream_request_state.as_deref(),
        Some("upstream-state")
    );
    // An instance with another key cannot open it.
    assert_eq!(
        ring(&[9]).open(&token, &expect(&c), now),
        Err(ContinuationError::Invalid)
    );
}

#[test]
fn continuation_rejects_other_principal_other_op_other_target_and_expired() {
    let sealer = ring(&[1]);
    let c = call();
    let now = Timestamp::now();
    let token = sealer.seal(&issue(&c, None, now)).unwrap();
    let other_principal = Expect {
        principal: "principal-b",
        ..expect(&c)
    };
    assert_eq!(
        sealer.open(&token, &other_principal, now),
        Err(ContinuationError::Mismatch(ContinuationInvalid::Principal))
    );
    let other_op = Expect {
        op_digest: op_digest(
            "tools/call",
            &json!({"name": "echo", "arguments": {"text": "y"}}),
        ),
        ..expect(&c)
    };
    assert_eq!(
        sealer.open(&token, &other_op, now),
        Err(ContinuationError::Mismatch(ContinuationInvalid::Operation))
    );
    for target in [
        target_digest(&RouteScope::Server("alpha".to_owned()), "echo"),
        target_digest(&RouteScope::Aggregate, "other"),
    ] {
        let other_target = Expect {
            target_digest: target,
            ..expect(&c)
        };
        assert_eq!(
            sealer.open(&token, &other_target, now),
            Err(ContinuationError::Mismatch(ContinuationInvalid::Target))
        );
    }
    let later = now.checked_add(SignedDuration::from_mins(11)).unwrap();
    assert_eq!(
        sealer.open(&token, &expect(&c), later),
        Err(ContinuationError::Mismatch(ContinuationInvalid::Expired))
    );
    assert!(sealer.open(&token, &expect(&c), now).is_ok());
}

#[test]
fn continuation_expiry_is_not_extended_on_resume() {
    let sealer = ring(&[1]);
    let c = call();
    let start = Timestamp::now();
    let first = issue(&c, None, start);
    let nine_minutes = start.checked_add(SignedDuration::from_mins(9)).unwrap();
    let resumed = first.resumed(
        Some("next".to_owned()),
        vec![InputResponse {
            key: "ask".to_owned(),
            response: Value::Bool(true),
        }],
        fresh_nonce(),
    );
    assert_eq!(resumed.expires_at, first.expires_at);
    let token = sealer.seal(&resumed).unwrap();
    assert!(sealer.open(&token, &expect(&c), nine_minutes).is_ok());
    let eleven_minutes = start.checked_add(SignedDuration::from_mins(11)).unwrap();
    assert_eq!(
        sealer.open(&token, &expect(&c), eleven_minutes),
        Err(ContinuationError::Mismatch(ContinuationInvalid::Expired)),
        "answering again did not buy time"
    );
}

#[test]
fn continuation_over_64kib_is_rejected() {
    let sealer = ring(&[1]);
    let c = call();
    let now = Timestamp::now();
    let huge = issue(&c, Some("x".repeat(MAX_STATE_TOKEN)), now);
    assert_eq!(sealer.seal(&huge), Err(ContinuationError::TooLarge));
    let oversized = "A".repeat(MAX_STATE_TOKEN + 1);
    assert_eq!(
        sealer.open(&oversized, &expect(&c), now),
        Err(ContinuationError::TooLarge)
    );
    assert_eq!(
        sealer.open("not base64 !!", &expect(&c), now),
        Err(ContinuationError::Invalid)
    );
}

#[test]
fn continuation_key_rotation_keeps_old_kid_decryptable() {
    let c = call();
    let now = Timestamp::now();
    let old = ring(&[1]);
    let token = old.seal(&issue(&c, None, now)).unwrap();
    // After rotation the new key seals and the old one still opens what it sealed.
    let rotated = ring(&[2, 1]);
    assert!(rotated.open(&token, &expect(&c), now).is_ok());
    let fresh = rotated.seal(&issue(&c, None, now)).unwrap();
    assert!(
        old.open(&fresh, &expect(&c), now).is_err(),
        "a token sealed under the new key is not readable by an instance that has not got it"
    );
    // Once the old key is retired its tokens stop opening.
    assert_eq!(
        ring(&[2]).open(&token, &expect(&c), now),
        Err(ContinuationError::Invalid)
    );
}
