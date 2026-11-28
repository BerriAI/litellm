use std::time::Duration;

use hmac::{Hmac, Mac};
use jiff::Timestamp;
use litellm_domain::ids::{InstanceId, McpServerId};
use litellm_domain::mcp::continuation::{
    CONTINUATION_TTL, ContinuationInvalid, ContinuationState, Expect, InputResponse,
    MAX_STATE_TOKEN, check_token_len, open_check,
};
use litellm_domain::mcp::cursor::{
    CURSOR_TTL, CursorBody, CursorExpect, CursorInvalid, LoopGuard, PageCap, PageError, check,
};
use litellm_domain::mcp::event_id::{
    EventId, EventIdError, SessionTag, belongs_to, decode, encode,
};
use litellm_domain::mcp::server::ProtocolVersion;
use litellm_domain::mcp::session::{
    DownstreamTransport, EvictPlan, McpSessionRecord, OwnedSession, OwnerFp, RouteScope,
    SessionCaps, SessionId, SessionMeta, evict_plan, idle_expired, owner_fingerprint,
};
use litellm_domain::state::mcp_session::McpSessionState;
use serde_json::json;
use sha2::{Digest, Sha256};
use ulid::Ulid;

fn at(secs: i64) -> Timestamp {
    Timestamp::from_second(1_793_491_200 + secs).unwrap()
}

fn server(n: u128) -> McpServerId {
    McpServerId::new(Ulid::from_parts(1_793_491_200_000, n))
}

fn sid(raw: &str) -> SessionId {
    SessionId::new(raw).unwrap()
}

const KEY: [u8; 32] = [7; 32];

#[test]
fn owner_fp_prefers_stable_principal_over_credential_digest() {
    let scope_a = RouteScope::Aggregate;
    let scope_b = RouteScope::Server("alpha".into());
    let stable = owner_fingerprint(Some("key_1"), Some([1; 32]), &scope_a, None).unwrap();
    assert_eq!(
        stable,
        owner_fingerprint(Some("key_1"), Some([2; 32]), &scope_b, Some("a,b")).unwrap(),
        "a stable principal id is the whole identity"
    );
    assert_eq!(
        stable,
        owner_fingerprint(Some("key_1"), None, &scope_a, None).unwrap()
    );
    assert_ne!(
        stable,
        owner_fingerprint(Some("key_2"), Some([1; 32]), &scope_a, None).unwrap()
    );

    let anonymous = owner_fingerprint(None, Some([1; 32]), &scope_a, Some("a")).unwrap();
    assert_eq!(
        anonymous,
        owner_fingerprint(Some(""), Some([1; 32]), &scope_a, Some("a")).unwrap(),
        "an empty principal id counts as absent"
    );
    assert_ne!(
        anonymous,
        owner_fingerprint(None, Some([2; 32]), &scope_a, Some("a")).unwrap()
    );
    assert_ne!(
        anonymous,
        owner_fingerprint(None, Some([1; 32]), &scope_b, Some("a")).unwrap()
    );
    assert_ne!(
        anonymous,
        owner_fingerprint(None, Some([1; 32]), &scope_a, Some("b")).unwrap()
    );
    assert_ne!(
        anonymous,
        owner_fingerprint(None, Some([1; 32]), &scope_a, None).unwrap()
    );
    assert_ne!(
        owner_fingerprint(
            None,
            Some([1; 32]),
            &RouteScope::Toolset("alpha".into()),
            None
        ),
        owner_fingerprint(
            None,
            Some([1; 32]),
            &RouteScope::Server("alpha".into()),
            None
        ),
        "a server and a toolset of the same name are different scopes"
    );
    assert_ne!(
        owner_fingerprint(
            None,
            Some([1; 32]),
            &RouteScope::Server("a".into()),
            Some("bc")
        ),
        owner_fingerprint(
            None,
            Some([1; 32]),
            &RouteScope::Server("ab".into()),
            Some("c")
        ),
        "field boundaries are length-prefixed"
    );
    assert_eq!(owner_fingerprint(None, None, &scope_a, Some("a")), None);
    assert_eq!(owner_fingerprint(Some(""), None, &scope_a, None), None);
}

#[test]
fn session_id_accepts_only_visible_ascii_of_bounded_length() {
    assert!(SessionId::new("0123456789abcdef").is_some());
    assert!(SessionId::new("a".repeat(128)).is_some());
    for bad in ["", "a b", "tab\t", "new\nline", "ünï", &"a".repeat(129)] {
        assert!(SessionId::new(bad).is_none(), "`{bad}` must be refused");
    }
}

#[test]
fn event_id_roundtrip_and_session_binding_rejects_foreign_tag() {
    let own = SessionTag::of("session-a", &KEY);
    let foreign = SessionTag::of("session-b", &KEY);
    let id = EventId {
        epoch: 3,
        stream_seq: "1700000000000-5".to_owned(),
        session_tag: own,
    };
    let wire = encode(&id);
    let decoded = decode(&wire).unwrap();
    assert_eq!(decoded, id);
    assert!(belongs_to(&decoded, own));
    assert!(!belongs_to(&decoded, foreign));
    assert!(
        !belongs_to(&decoded, SessionTag::of("session-a", &[8; 32])),
        "a tag made under another key does not match"
    );

    let spliced = format!("{}.{}", wire.rsplit_once('.').unwrap().0, {
        let other = encode(&EventId {
            session_tag: foreign,
            ..id.clone()
        });
        other.rsplit_once('.').unwrap().1.to_owned()
    });
    let spliced = decode(&spliced).unwrap();
    assert!(
        !belongs_to(&spliced, own),
        "a tag spliced from another session's id is rejected"
    );
}

#[test]
fn event_id_decode_rejects_malformed_input() {
    let tag = "0011223344556677".to_owned();
    for bad in [
        "".to_owned(),
        "1-1-1".to_owned(),
        format!("1-1-1.{}", &tag[..14]),
        format!("1-1-1.{}00", tag),
        format!("1-1-1.{}", "zz".repeat(8)),
        format!("x-1-1.{tag}"),
        format!("+1-1-1.{tag}"),
        format!("-1-1.{tag}"),
        format!("1-.{tag}"),
        format!("1-1;DEL x.{tag}"),
        format!("1-{}.{tag}", "1".repeat(42)),
        format!("99999999999999999999-1-1.{tag}"),
        format!("1.{tag}"),
    ] {
        assert_eq!(
            decode(&bad),
            Err(EventIdError::Malformed),
            "`{bad}` must be refused"
        );
    }
    assert!(decode(&format!("0-0-0.{tag}")).is_ok());
    assert!(decode(&format!("1-{}.{tag}", "1".repeat(41))).is_ok());
}

#[test]
fn event_id_tag_is_hmac_not_plain_session_id() {
    let tag = SessionTag::of("session-a", &KEY);
    let wire = encode(&EventId {
        epoch: 1,
        stream_seq: "1-1".into(),
        session_tag: tag,
    });
    let hex_tag = wire.rsplit_once('.').unwrap().1;

    let mut mac = <Hmac<Sha256> as Mac>::new_from_slice(&KEY).unwrap();
    mac.update(b"litellm-mcp-event-tag-v1|");
    mac.update(b"session-a");
    let expected = mac.finalize().into_bytes();
    assert_eq!(hex_tag, hex::encode(&expected[..8]));

    assert_ne!(hex_tag, hex::encode(&Sha256::digest(b"session-a")[..8]));
    assert_ne!(tag, SessionTag::of("session-a", &[9; 32]));
    assert_ne!(tag, SessionTag::of("session-b", &KEY));
}

fn owned(id: &str, last_seen: i64, in_flight: u32) -> OwnedSession {
    OwnedSession {
        id: sid(id),
        last_seen: at(last_seen),
        in_flight,
    }
}

#[test]
fn per_owner_cap_evicts_oldest_idle_or_rejects_when_all_in_flight() {
    let caps = SessionCaps { per_owner: 3 };
    assert_eq!(SessionCaps::default().per_owner, 100);

    assert_eq!(
        evict_plan(&[owned("a", 1, 0), owned("b", 2, 0)], caps),
        EvictPlan::Admit
    );
    let full = [owned("a", 30, 0), owned("b", 10, 0), owned("c", 20, 0)];
    assert_eq!(evict_plan(&full, caps), EvictPlan::Evict(sid("b")));

    let oldest_busy = [owned("a", 30, 0), owned("b", 10, 2), owned("c", 20, 0)];
    assert_eq!(
        evict_plan(&oldest_busy, caps),
        EvictPlan::Evict(sid("c")),
        "an in-flight session is never the victim"
    );

    let all_busy = [owned("a", 30, 1), owned("b", 10, 1), owned("c", 20, 1)];
    assert_eq!(evict_plan(&all_busy, caps), EvictPlan::RejectTooMany);

    let tie = [owned("z", 5, 0), owned("m", 5, 0), owned("q", 9, 0)];
    assert_eq!(
        evict_plan(&tie, caps),
        EvictPlan::Evict(sid("m")),
        "equal ages break ties by id so every instance picks the same victim"
    );

    let over = [
        owned("a", 4, 0),
        owned("b", 1, 0),
        owned("c", 2, 0),
        owned("d", 3, 0),
    ];
    assert_eq!(evict_plan(&over, caps), EvictPlan::Evict(sid("b")));
    assert_eq!(
        evict_plan(&[], SessionCaps { per_owner: 0 }),
        EvictPlan::RejectTooMany
    );
}

fn record(last_seen: i64) -> McpSessionRecord {
    McpSessionRecord {
        owner_fp: owner_fingerprint(Some("key_1"), None, &RouteScope::Aggregate, None).unwrap(),
        principal_ref: "key_1".into(),
        config_generation: 1,
        scope: RouteScope::Aggregate,
        protocol_version: ProtocolVersion::V2025_11_25,
        client_caps: json!({}),
        client_info: json!({"name": "t"}),
        upstream: Default::default(),
        stream_owner: Some(InstanceId::new(Ulid::from_parts(1_793_491_200_000, 9))),
        stream_epoch: 0,
        created_at: at(0),
        last_seen: at(last_seen),
        state: McpSessionState::Active,
        transport: DownstreamTransport::StreamableHttp,
        meta: SessionMeta {
            org: None,
            user: None,
            team: None,
            key_alias: Some("secret-alias".into()),
            client_ip: "192.0.2.1".parse().unwrap(),
        },
    }
}

#[test]
fn idle_timeout_honours_in_flight_and_clock_skew() {
    let idle = Duration::from_secs(1_800);
    let rec = record(100);
    assert!(!idle_expired(&rec, at(100 + 1_799), idle, 0));
    assert!(idle_expired(&rec, at(100 + 1_800), idle, 0));
    assert!(idle_expired(&rec, at(100 + 99_999), idle, 0));
    assert!(
        !idle_expired(&rec, at(100 + 99_999), idle, 1),
        "a session with requests in flight never idles out"
    );
    assert!(
        !idle_expired(&rec, at(50), idle, 0),
        "a last_seen in the future (clock skew) never counts as expired"
    );
    assert!(
        !idle_expired(&record(100_000), at(0), idle, 0),
        "a last_seen further in the future than the idle timeout is still not expired"
    );
}

#[test]
fn downstream_transport_names_roundtrip() {
    for t in [
        DownstreamTransport::StreamableHttp,
        DownstreamTransport::LegacySse,
    ] {
        assert_eq!(t.name().parse::<DownstreamTransport>().unwrap(), t);
    }
    assert!("sse".parse::<DownstreamTransport>().is_err());
}

fn continuation(now: i64) -> ContinuationState {
    ContinuationState::first_issue(
        "user_1".into(),
        [1; 32],
        [2; 32],
        Some("upstream-state".into()),
        [3; 16],
        at(now),
    )
    .unwrap()
}

fn expect<'a>(principal: &'a str, op: u8, target: u8) -> Expect<'a> {
    Expect {
        principal,
        op_digest: [op; 32],
        target_digest: [target; 32],
    }
}

#[test]
fn continuation_rejects_other_principal_op_target_and_expiry() {
    let state = continuation(0);
    assert_eq!(open_check(&state, &expect("user_1", 1, 2), at(1)), Ok(()));
    assert_eq!(
        open_check(&state, &expect("user_2", 1, 2), at(1)),
        Err(ContinuationInvalid::Principal)
    );
    assert_eq!(
        open_check(&state, &expect("user_1", 9, 2), at(1)),
        Err(ContinuationInvalid::Operation)
    );
    assert_eq!(
        open_check(&state, &expect("user_1", 1, 9), at(1)),
        Err(ContinuationInvalid::Target)
    );
    let ttl = i64::try_from(CONTINUATION_TTL.as_secs()).unwrap();
    assert_eq!(CONTINUATION_TTL, Duration::from_secs(600));
    assert_eq!(
        open_check(&state, &expect("user_1", 1, 2), at(ttl - 1)),
        Ok(())
    );
    assert_eq!(
        open_check(&state, &expect("user_1", 1, 2), at(ttl)),
        Err(ContinuationInvalid::Expired)
    );
    assert_eq!(ContinuationInvalid::JSON_RPC_CODE, -32602);
}

#[test]
fn continuation_expiry_is_not_extended_by_resume() {
    let first = continuation(0);
    let resumed = first.resumed(
        Some("next".into()),
        vec![InputResponse {
            key: "elicit-1".into(),
            response: json!({"action": "accept"}),
        }],
        [4; 16],
    );
    assert_eq!(resumed.expires_at, first.expires_at);
    assert_eq!(resumed.principal, first.principal);
    assert_eq!(resumed.op_digest, first.op_digest);
    assert_eq!(resumed.target_digest, first.target_digest);
    assert_eq!(resumed.collected.len(), 1);
    assert_eq!(resumed.nonce, [4; 16]);
    assert_eq!(resumed.upstream_request_state.as_deref(), Some("next"));
    assert_eq!(
        open_check(&resumed, &expect("user_1", 1, 2), at(600)),
        Err(ContinuationInvalid::Expired),
        "a resumed continuation dies at the original deadline"
    );
}

#[test]
fn continuation_survives_a_json_roundtrip() {
    let state = continuation(5);
    let back: ContinuationState =
        serde_json::from_str(&serde_json::to_string(&state).unwrap()).unwrap();
    assert_eq!(back, state);
}

#[test]
fn state_token_over_64kib_is_rejected() {
    assert_eq!(MAX_STATE_TOKEN, 65_536);
    assert!(check_token_len(0).is_ok());
    assert!(check_token_len(MAX_STATE_TOKEN).is_ok());
    assert!(check_token_len(MAX_STATE_TOKEN + 1).is_err());
}

fn cursor(issued: i64) -> CursorBody {
    CursorBody {
        principal_digest: [1; 32],
        scope_digest: [2; 32],
        server_seq: vec![server(1), server(2)],
        upstream_cursor: Some("c1".into()),
        upstream_revision: None,
        issued_at: at(issued),
    }
}

fn cursor_expect(principal: u8, scope: u8) -> CursorExpect {
    CursorExpect {
        principal_digest: [principal; 32],
        scope_digest: [scope; 32],
    }
}

#[test]
fn cursor_expires_after_10_minutes_and_repeat_cursor_fails_loudly() {
    assert_eq!(CURSOR_TTL, Duration::from_secs(600));
    let body = cursor(0);
    assert_eq!(
        check(&body, &cursor_expect(1, 2), at(599), CURSOR_TTL),
        Ok(())
    );
    assert_eq!(
        check(&body, &cursor_expect(1, 2), at(600), CURSOR_TTL),
        Err(CursorInvalid::Expired)
    );
    assert_eq!(
        check(&body, &cursor_expect(9, 2), at(1), CURSOR_TTL),
        Err(CursorInvalid::Principal)
    );
    assert_eq!(
        check(&body, &cursor_expect(1, 9), at(1), CURSOR_TTL),
        Err(CursorInvalid::Scope)
    );

    let second = body.next_page(vec![server(2)], Some("c2".into()), Some("rev".into()));
    assert_eq!(
        second.issued_at, body.issued_at,
        "paging never extends the lifetime"
    );
    assert_eq!(second.principal_digest, body.principal_digest);
    assert_eq!(second.scope_digest, body.scope_digest);
    assert_eq!(second.server_seq, vec![server(2)]);
    assert_eq!(second.upstream_cursor.as_deref(), Some("c2"));
    assert_eq!(second.upstream_revision.as_deref(), Some("rev"));

    let mut guard = LoopGuard::new(PageCap::default());
    assert_eq!(guard.observe(Some("a")), Ok(()));
    assert_eq!(guard.observe(Some("b")), Ok(()));
    assert_eq!(guard.observe(Some("a")), Err(PageError::RepeatedCursor));
    assert_eq!(guard.observe(None), Ok(()));
}

#[test]
fn page_cap_exceeded_is_error_not_truncation() {
    assert_eq!(PageCap::default(), PageCap(100));
    let mut guard = LoopGuard::new(PageCap(3));
    assert_eq!(guard.observe(Some("a")), Ok(()));
    assert_eq!(guard.observe(Some("b")), Ok(()));
    assert_eq!(
        guard.observe(Some("c")),
        Err(PageError::PageCapExceeded),
        "a third page that still has a next cursor exceeds a cap of 3"
    );

    let mut exact = LoopGuard::new(PageCap(3));
    assert_eq!(exact.observe(Some("a")), Ok(()));
    assert_eq!(exact.observe(Some("b")), Ok(()));
    assert_eq!(
        exact.observe(None),
        Ok(()),
        "a listing that ends within the cap is fine"
    );
}

#[test]
fn cursor_survives_a_json_roundtrip() {
    let body = cursor(7);
    let back: CursorBody = serde_json::from_str(&serde_json::to_string(&body).unwrap()).unwrap();
    assert_eq!(back, body);
}

#[test]
fn owner_fp_parse_accepts_only_its_own_output() {
    let fp = owner_fingerprint(Some("key_1"), None, &RouteScope::Aggregate, None).unwrap();
    assert_eq!(OwnerFp::parse(fp.as_str()), Some(fp.clone()));
    assert_eq!(OwnerFp::parse(&fp.as_str().to_uppercase()), None);
    assert_eq!(OwnerFp::parse(&fp.as_str()[1..]), None);
    assert_eq!(OwnerFp::parse(&format!("{}0", fp.as_str())), None);
    assert_eq!(OwnerFp::parse(&"g".repeat(64)), None);
}

#[test]
fn session_record_debug_prints_no_payload_or_identity() {
    let mut rec = record(0);
    rec.client_info = json!({"name": "payload-marker"});
    rec.principal_ref = "principal-marker".into();
    let shown = format!("{rec:?}");
    for marker in [
        "payload-marker",
        "principal-marker",
        "secret-alias",
        "192.0.2.1",
    ] {
        assert!(!shown.contains(marker), "{marker} leaked in {shown}");
    }
}
