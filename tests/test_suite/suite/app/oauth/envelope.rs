use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use litellm_app::oauth::SharedKeys;
use litellm_app::oauth::envelope::{
    BridgeEnvelopes, EnvelopeKind, EnvelopeRefusal, UpstreamTokens, same_principal,
};
use litellm_domain::ids::{McpServerId, TeamId};
use litellm_ports::oauth::EnvelopeJws;
use litellm_ports::secrets::{EnvelopeError, SubkeyPurpose, SubkeySource};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;
use zeroize::Zeroizing;

use super::support::{Rig, rig, shared_keys};

const UPSTREAM_ACCESS: &str = "upstream-access-token-4f9a2c71";
const UPSTREAM_REFRESH: &str = "upstream-refresh-token-9b1d7e03";

/// A subkey ring whose members are named by their seed byte: the first seals, every one opens.
struct Ring(Vec<u8>);

impl SubkeySource for Ring {
    fn subkeys(&self, _: SubkeyPurpose) -> Result<Vec<Zeroizing<[u8; 32]>>, EnvelopeError> {
        Ok(self
            .0
            .iter()
            .map(|seed| Zeroizing::new([*seed; 32]))
            .collect())
    }
}

fn envelopes_with(rig: &Rig, keys: SharedKeys) -> BridgeEnvelopes {
    BridgeEnvelopes::new(
        Arc::clone(&rig.keys) as Arc<dyn EnvelopeJws>,
        keys,
        Arc::new(rig.clock.clone()),
        Arc::clone(&rig.cfg),
    )
}

fn envelopes(rig: &Rig) -> BridgeEnvelopes {
    envelopes_with(rig, shared_keys())
}

fn tokens<'a>(
    server: McpServerId,
    subject: &'a str,
    access: &'a SecretValue,
    refresh: Option<&'a SecretValue>,
    expires_in: Duration,
) -> UpstreamTokens<'a> {
    UpstreamTokens {
        server,
        subject,
        team: None,
        access,
        refresh,
        expires_in,
    }
}

fn payload(envelope: &SecretValue) -> Value {
    let part = envelope.expose().split('.').nth(1).unwrap();
    serde_json::from_slice(&URL_SAFE_NO_PAD.decode(part).unwrap()).unwrap()
}

#[test]
fn bridge_envelope_hides_upstream_token_and_opens_to_it() {
    let rig = rig();
    let envelopes = envelopes(&rig);
    let server = McpServerId::new(Ulid::new());
    let (access, refresh) = (
        SecretValue::new(UPSTREAM_ACCESS),
        SecretValue::new(UPSTREAM_REFRESH),
    );
    let pair = envelopes
        .seal(tokens(
            server,
            "user-1",
            &access,
            Some(&refresh),
            Duration::from_secs(7_200),
        ))
        .unwrap();
    // The access envelope never lives longer than an hour, whatever the upstream says.
    assert_eq!(pair.expires_in, Duration::from_secs(3_600));
    let refresh_envelope = pair.refresh.clone().unwrap();
    for envelope in [&pair.access, &refresh_envelope] {
        let compact = envelope.expose();
        let decoded = payload(envelope).to_string();
        for text in [compact.to_owned(), decoded] {
            assert!(!text.contains(UPSTREAM_ACCESS) && !text.contains(UPSTREAM_REFRESH));
        }
    }
    // The issuer names the bridge of the configured base and the claims name server and subject.
    let claims = payload(&pair.access);
    assert_eq!(claims["iss"], format!("{}#bridge", rig.cfg.issuer()));
    assert_eq!(claims["server_id"], server.to_string());
    assert_eq!(claims["sub"], "user-1");
    let opened = envelopes.open(&pair.access, EnvelopeKind::Access).unwrap();
    assert_eq!(opened.token.expose(), UPSTREAM_ACCESS);
    assert_eq!(opened.server, server);
    let reopened = envelopes
        .open(&refresh_envelope, EnvelopeKind::Refresh)
        .unwrap();
    assert_eq!(reopened.token.expose(), UPSTREAM_REFRESH);
    // The refresh envelope lives at most fourteen days.
    let exp = payload(&refresh_envelope)["exp"].as_i64().unwrap();
    let now = litellm_ports::clock::Clock::now(&rig.clock).as_second();
    assert!(exp - now <= 14 * 86_400);
    // Nothing printable carries the inner token.
    assert!(!format!("{opened:?}").contains(UPSTREAM_ACCESS));
}

#[test]
fn bridge_envelope_rejects_tamper_wrong_kind_wrong_server_and_expired() {
    let rig = rig();
    let envelopes = envelopes(&rig);
    let server = McpServerId::new(Ulid::new());
    let access = SecretValue::new(UPSTREAM_ACCESS);
    let pair = envelopes
        .seal(tokens(
            server,
            "user-1",
            &access,
            None,
            Duration::from_secs(600),
        ))
        .unwrap();
    assert!(pair.refresh.is_none());

    // A changed signature or payload is not an envelope of this gateway.
    let compact = pair.access.expose().to_owned();
    let (head, signature) = compact.rsplit_once('.').unwrap();
    let flipped = if signature.starts_with('A') { 'B' } else { 'A' };
    let tampered = SecretValue::new(format!("{head}.{flipped}{}", &signature[1..]));
    assert_eq!(
        envelopes.open(&tampered, EnvelopeKind::Access).unwrap_err(),
        EnvelopeRefusal::NotAnEnvelope
    );
    assert_eq!(
        envelopes
            .open(&SecretValue::new("a.b.c"), EnvelopeKind::Access)
            .unwrap_err(),
        EnvelopeRefusal::NotAnEnvelope
    );
    // An access envelope is no refresh envelope.
    assert_eq!(
        envelopes
            .open(&pair.access, EnvelopeKind::Refresh)
            .unwrap_err(),
        EnvelopeRefusal::WrongKind
    );

    // Re-signing the same sealed value for another server (a validly signed forgery) fails the
    // AEAD, whose associated data binds the server.
    let mut claims = payload(&pair.access).as_object().unwrap().clone();
    claims.insert(
        "server_id".to_owned(),
        json!(McpServerId::new(Ulid::new()).to_string()),
    );
    let forged = SecretValue::new(rig.keys.sign(&claims).unwrap());
    assert_eq!(
        envelopes.open(&forged, EnvelopeKind::Access).unwrap_err(),
        EnvelopeRefusal::Unreadable
    );
    let mut other_subject = payload(&pair.access).as_object().unwrap().clone();
    other_subject.insert("sub".to_owned(), json!("user-2"));
    let forged = SecretValue::new(rig.keys.sign(&other_subject).unwrap());
    assert_eq!(
        envelopes.open(&forged, EnvelopeKind::Access).unwrap_err(),
        EnvelopeRefusal::Unreadable
    );

    rig.clock.advance(Duration::from_secs(601));
    assert_eq!(
        envelopes
            .open(&pair.access, EnvelopeKind::Access)
            .unwrap_err(),
        EnvelopeRefusal::Expired
    );
}

#[test]
fn bridge_dual_credential_requires_same_principal() {
    let rig = rig();
    let envelopes = envelopes(&rig);
    let access = SecretValue::new(UPSTREAM_ACCESS);
    let pair = envelopes
        .seal(tokens(
            McpServerId::new(Ulid::new()),
            "user-1",
            &access,
            None,
            Duration::from_secs(600),
        ))
        .unwrap();
    let opened = envelopes.open(&pair.access, EnvelopeKind::Access).unwrap();
    assert!(same_principal("user-1", &opened));
    assert!(!same_principal("user-2", &opened));
}

#[test]
fn bridge_envelope_survives_kek_rotation_within_grace() {
    let rig = rig();
    let server = McpServerId::new(Ulid::new());
    let access = SecretValue::new(UPSTREAM_ACCESS);
    let old = envelopes_with(&rig, SharedKeys(Arc::new(Ring(vec![1]))));
    let pair = old
        .seal(tokens(
            server,
            "user-1",
            &access,
            None,
            Duration::from_secs(600),
        ))
        .unwrap();
    // After the rotation the new key seals and the old one stays in the ring for the grace period.
    let during = envelopes_with(&rig, SharedKeys(Arc::new(Ring(vec![2, 1]))));
    assert_eq!(
        during
            .open(&pair.access, EnvelopeKind::Access)
            .unwrap()
            .token
            .expose(),
        UPSTREAM_ACCESS
    );
    // Once the old key is dropped the envelope no longer opens.
    let after = envelopes_with(&rig, SharedKeys(Arc::new(Ring(vec![2]))));
    assert_eq!(
        after.open(&pair.access, EnvelopeKind::Access).unwrap_err(),
        EnvelopeRefusal::Unreadable
    );
}

#[test]
fn a_team_is_bound_into_the_envelope_and_a_changed_team_claim_does_not_open() {
    let rig = rig();
    let envelopes = envelopes(&rig);
    let server = McpServerId::new(Ulid::new());
    let team = TeamId::new(Ulid::new());
    let (access, refresh) = (
        SecretValue::new(UPSTREAM_ACCESS),
        SecretValue::new(UPSTREAM_REFRESH),
    );
    let pair = envelopes
        .seal(UpstreamTokens {
            server,
            subject: "user-1",
            team: Some(team),
            access: &access,
            refresh: Some(&refresh),
            expires_in: Duration::from_secs(600),
        })
        .unwrap();
    assert_eq!(payload(&pair.access)["team_id"], team.to_string());
    let refresh_envelope = pair.refresh.clone().unwrap();
    for (envelope, kind) in [
        (&pair.access, EnvelopeKind::Access),
        (&refresh_envelope, EnvelopeKind::Refresh),
    ] {
        assert_eq!(envelopes.open(envelope, kind).unwrap().team, Some(team));
    }

    // A validly signed forgery with another team, or with the team removed, fails the AEAD,
    // whose associated data binds the team.
    let other = TeamId::new(Ulid::new());
    let mut elsewhere = payload(&pair.access).as_object().unwrap().clone();
    elsewhere.insert("team_id".to_owned(), json!(other.to_string()));
    let mut dropped = payload(&pair.access).as_object().unwrap().clone();
    dropped.remove("team_id");
    for claims in [elsewhere, dropped] {
        let forged = SecretValue::new(rig.keys.sign(&claims).unwrap());
        assert_eq!(
            envelopes.open(&forged, EnvelopeKind::Access).unwrap_err(),
            EnvelopeRefusal::Unreadable
        );
    }

    // An envelope made without a team claims none, and one cannot be added to it.
    let plain = envelopes
        .seal(tokens(
            server,
            "user-1",
            &access,
            None,
            Duration::from_secs(600),
        ))
        .unwrap();
    assert!(payload(&plain.access).get("team_id").is_none());
    assert_eq!(
        envelopes
            .open(&plain.access, EnvelopeKind::Access)
            .unwrap()
            .team,
        None
    );
    let mut added = payload(&plain.access).as_object().unwrap().clone();
    added.insert("team_id".to_owned(), json!(team.to_string()));
    let forged = SecretValue::new(rig.keys.sign(&added).unwrap());
    assert_eq!(
        envelopes.open(&forged, EnvelopeKind::Access).unwrap_err(),
        EnvelopeRefusal::Unreadable
    );
}
