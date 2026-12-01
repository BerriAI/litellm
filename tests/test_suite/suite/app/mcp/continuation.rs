//! The sealed continuation of a 2026-07-28 stateless interaction (plan P7 Task 22, design
//! §8.10.5): what binds a token, and that any instance holding the key ring opens it.

use jiff::{SignedDuration, Timestamp};
use litellm_app::mcp::McpPrincipal;
use litellm_app::mcp::call::{CallSource, ToolCallRequest, ToolResume};
use litellm_app::mcp::continuation::{
    CallBinding, ContinuationError, ContinuationSealer, ResumeRefusal, fresh_nonce, op_digest,
    target_digest,
};
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::mcp::continuation::{
    ContinuationInvalid, ContinuationState, Expect, InputResponse, MAX_STATE_TOKEN,
};
use litellm_domain::mcp::permission::TriState;
use litellm_domain::mcp::session::RouteScope;
use litellm_ports::secrets::{SubkeyPurpose, SubkeySource};
use litellm_ports::secrets::EnvelopeError;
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

fn principal() -> McpPrincipal {
    crate::app::mcp::features::mcp_principal(TriState::Off)
}

fn tool_call(resume: Option<ToolResume>) -> ToolCallRequest {
    ToolCallRequest {
        name: "echo".to_owned(),
        arguments: json!({"text": "x"})
            .as_object()
            .cloned()
            .unwrap_or_default(),
        meta: None,
        source: CallSource::JsonRpc,
        tags: Vec::new(),
        resume,
        end_user: RequestIdentities {
            header: None,
            body_user: None,
            anthropic_user_id: None,
            safety_identifier: None,
        },
    }
}

fn input_required(state: &str) -> Value {
    json!({
        "resultType": "input_required",
        "inputRequests": {"ask": {"method": "elicitation/create"}},
        "requestState": state,
    })
}

#[test]
fn gateway_seals_input_required_and_never_shows_the_upstream_state() {
    let sealer = ring(&[1]);
    let p = principal();
    let request = tool_call(None);
    let binding = CallBinding::of(&p, &RouteScope::Aggregate, &request);
    let now = Timestamp::now();
    let sealed = sealer
        .guard_input_required(input_required("upstream-secret"), &binding, None, now)
        .unwrap();
    let token = sealed["requestState"].as_str().unwrap();
    assert!(!token.contains("upstream-secret"));
    assert_eq!(sealed["resultType"], "input_required");
    assert_eq!(
        sealed["inputRequests"],
        input_required("x")["inputRequests"]
    );
    // Opening it again hands the upstream its own state back.
    let mut resumed = tool_call(Some(ToolResume {
        request_state: Some(token.to_owned()),
        input_responses: Some(json!({"ask": {"action": "accept"}})),
    }));
    let opened = sealer.open_resume(&binding, &mut resumed, now).unwrap();
    assert!(opened.is_some());
    let resume = resumed.resume.unwrap();
    assert_eq!(resume.request_state.as_deref(), Some("upstream-secret"));
    assert_eq!(
        resume.input_responses,
        Some(json!({"ask": {"action": "accept"}}))
    );
    // A result that is not an input request passes untouched.
    let plain = json!({"content": [], "isError": false});
    assert_eq!(
        sealer
            .guard_input_required(plain.clone(), &binding, None, now)
            .unwrap(),
        plain
    );
}

#[test]
fn resume_with_forged_foreign_or_missing_token_never_reaches_the_upstream() {
    let sealer = ring(&[1]);
    let p = principal();
    let binding = CallBinding::of(&p, &RouteScope::Aggregate, &tool_call(None));
    let now = Timestamp::now();
    let refuse = |resume: ToolResume, binding: &CallBinding| {
        let mut request = tool_call(Some(resume));
        sealer.open_resume(binding, &mut request, now)
    };
    // Forged token, and the client's own upstream state is never taken as one.
    let forged = ToolResume {
        request_state: Some("upstream-state".to_owned()),
        input_responses: None,
    };
    assert_eq!(
        refuse(forged, &binding).unwrap_err(),
        ResumeRefusal::Invalid
    );
    // Answers without any token.
    let answers_only = ToolResume {
        request_state: None,
        input_responses: Some(json!({"ask": {}})),
    };
    assert_eq!(
        refuse(answers_only, &binding).unwrap_err(),
        ResumeRefusal::Invalid
    );
    // A token sealed for another caller.
    let token = sealer
        .guard_input_required(input_required("s"), &binding, None, now)
        .unwrap()["requestState"]
        .as_str()
        .unwrap()
        .to_owned();
    let mut other = (*p.principal).clone();
    other.user = Some(litellm_domain::ids::UserId::new(ulid::Ulid::new()));
    let other = McpPrincipal {
        principal: std::sync::Arc::new(other),
        ..p.clone()
    };
    let other_binding = CallBinding::of(&other, &RouteScope::Aggregate, &tool_call(None));
    let stolen = ToolResume {
        request_state: Some(token),
        input_responses: None,
    };
    assert_eq!(
        refuse(stolen, &other_binding).unwrap_err(),
        ResumeRefusal::Invalid
    );
}

#[test]
fn a_second_round_keeps_the_lifetime_of_the_first_issue() {
    let sealer = ring(&[1]);
    let p = principal();
    let request = tool_call(None);
    let binding = CallBinding::of(&p, &RouteScope::Aggregate, &request);
    let start = Timestamp::now();
    let first = sealer
        .guard_input_required(input_required("one"), &binding, None, start)
        .unwrap();
    let mut resume = tool_call(Some(ToolResume {
        request_state: first["requestState"].as_str().map(str::to_owned),
        input_responses: Some(json!({"ask": {}})),
    }));
    let nine = start.checked_add(SignedDuration::from_mins(9)).unwrap();
    let opened = sealer.open_resume(&binding, &mut resume, nine).unwrap();
    let second = sealer
        .guard_input_required(input_required("two"), &binding, opened.as_ref(), nine)
        .unwrap();
    let mut late = tool_call(Some(ToolResume {
        request_state: second["requestState"].as_str().map(str::to_owned),
        input_responses: Some(json!({"ask": {}})),
    }));
    let eleven = start.checked_add(SignedDuration::from_mins(11)).unwrap();
    assert_eq!(
        sealer.open_resume(&binding, &mut late, eleven).unwrap_err(),
        ResumeRefusal::Invalid,
        "answering again did not buy time"
    );
}
