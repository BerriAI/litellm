use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_app::license::{RuntimeDecision, RuntimeGate};
use litellm_app::oauth::OAuthErrorKind;
use litellm_app::oauth::exchange::{
    AssertionRefusal, AssertionVerifier, ClientAuth, ExchangeApp, ExchangeService,
    IdentityExchange, Principal, PrincipalDirectory, VerifiedAssertion, basic_credentials,
};
use litellm_domain::ids::{ApiKeyId, IdentityProviderId, TeamId, UserId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::oauth::client::RegistrationRequest;
use litellm_ports::sessions::{ReplayGuard, SessionStoreError};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};
use ulid::Ulid;

use super::support::{MemGrants, REDIRECT, Registration, Rig, rig};

const SECRET: &str = "app-secret-7f3a";
const ASSERTION: &str = "assertion-token-8c41d9e2";

/// What the identity provider says about each assertion, and which audiences it was asked for.
#[derive(Default)]
struct Verdicts {
    answers: Mutex<HashMap<String, Result<VerifiedAssertion, AssertionRefusal>>>,
    audiences: Mutex<Vec<Option<Vec<String>>>>,
}

impl AssertionVerifier for Verdicts {
    fn verify(
        &self,
        assertion: &SecretValue,
        audiences: Option<&[String]>,
        _: Timestamp,
    ) -> BoxFuture<'_, Result<VerifiedAssertion, AssertionRefusal>> {
        self.audiences
            .lock()
            .unwrap()
            .push(audiences.map(<[String]>::to_vec));
        let answer = self
            .answers
            .lock()
            .unwrap()
            .get(assertion.expose())
            .cloned()
            .unwrap_or(Err(AssertionRefusal::Invalid));
        Box::pin(async move { answer })
    }
}

struct Principals {
    mapped: Option<Principal>,
    by_claims: Option<Principal>,
}

impl PrincipalDirectory for Principals {
    fn mapped(
        &self,
        _: &VerifiedAssertion,
    ) -> BoxFuture<'_, Result<Option<Principal>, litellm_app::oauth::OAuthError>> {
        let answer = self.mapped;
        Box::pin(async move { Ok(answer) })
    }

    fn by_claims(
        &self,
        _: &VerifiedAssertion,
    ) -> BoxFuture<'_, Result<Option<Principal>, litellm_app::oauth::OAuthError>> {
        let answer = self.by_claims;
        Box::pin(async move { Ok(answer) })
    }
}

#[derive(Clone, Default)]
struct Replay {
    seen: Arc<Mutex<HashSet<String>>>,
    down: Arc<Mutex<bool>>,
}

impl ReplayGuard for Replay {
    async fn first_use(&self, id: &str, _: Timestamp) -> Result<bool, SessionStoreError> {
        if *self.down.lock().unwrap() {
            return Err(SessionStoreError::Unavailable);
        }
        Ok(self.seen.lock().unwrap().insert(id.to_owned()))
    }
}

struct Licensed(Mutex<Vec<FeatureId>>);

impl RuntimeGate for Licensed {
    fn runtime(&self, feature: FeatureId, _: &str) -> RuntimeDecision {
        if self.0.lock().unwrap().contains(&feature) {
            RuntimeDecision::Allowed
        } else {
            RuntimeDecision::Block
        }
    }
}

struct Setup {
    rig: Rig,
    client: String,
    verdicts: Arc<Verdicts>,
    replay: Replay,
    gate: Arc<Licensed>,
    service: ExchangeService<Registration, MemGrants, Replay>,
    alice: Principal,
}

fn principal() -> Principal {
    Principal {
        user: UserId::new(Ulid::new()),
        team: TeamId::new(Ulid::new()),
        key: None,
    }
}

async fn setup(mapped: Option<Principal>, licensed: &[FeatureId]) -> Setup {
    let rig = rig();
    let client = rig
        .registration
        .register(RegistrationRequest {
            redirect_uris: vec![REDIRECT.to_owned()],
            client_name: None,
            software_id: None,
        })
        .await
        .unwrap()
        .client_id
        .to_string();
    let alice = principal();
    let verdicts = Arc::new(Verdicts::default());
    let replay = Replay::default();
    let gate = Arc::new(Licensed(Mutex::new(licensed.to_vec())));
    let service = ExchangeService::new(
        Arc::clone(&rig.registration),
        Arc::clone(&rig.grants),
        Arc::clone(&verdicts) as Arc<dyn AssertionVerifier>,
        Arc::new(Principals {
            mapped,
            by_claims: Some(alice),
        }),
        replay.clone(),
        Arc::clone(&gate) as Arc<dyn RuntimeGate>,
        vec![ExchangeApp {
            client_id: client.clone(),
            secret: Some(SecretValue::new(SECRET)),
        }],
        Arc::new(rig.clock.clone()),
        Arc::clone(&rig.cfg),
    );
    Setup {
        rig,
        client,
        verdicts,
        replay,
        gate,
        service,
        alice,
    }
}

fn claims(client: &str, jti: &str) -> Map<String, Value> {
    let Value::Object(map) = json!({
        "iss": "https://idp.example.test",
        "sub": "alice@example.test",
        "aud": "https://gw.example.test",
        "exp": 1_800_000_600_i64,
        "iat": 1_800_000_000_i64,
        "jti": jti,
        "client_id": client,
    }) else {
        unreachable!("an object literal")
    };
    map
}

impl Setup {
    fn teach(&self, assertion: &str, claims: Map<String, Value>) {
        self.answers(assertion, Ok(self.verified(claims)));
    }

    fn answers(&self, assertion: &str, answer: Result<VerifiedAssertion, AssertionRefusal>) {
        self.verdicts
            .answers
            .lock()
            .unwrap()
            .insert(assertion.to_owned(), answer);
    }

    fn verified(&self, claims: Map<String, Value>) -> VerifiedAssertion {
        VerifiedAssertion {
            provider: IdentityProviderId::new(Ulid::new()),
            subject: "alice@example.test".to_owned(),
            claims,
            expires_at: Timestamp::from_second(1_800_000_600).unwrap(),
        }
    }

    fn auth<'a>(&'a self, secret: &'a SecretValue) -> ClientAuth<'a> {
        ClientAuth {
            client_id: &self.client,
            secret: Some(secret),
        }
    }

    async fn bearer(
        &self,
        assertion: &str,
        scope: Option<&str>,
    ) -> Result<litellm_app::oauth::grants::IssuedTokens, litellm_app::oauth::OAuthError> {
        let secret = SecretValue::new(SECRET);
        self.service
            .jwt_bearer(self.auth(&secret), &SecretValue::new(assertion), scope)
            .await
    }
}

const ALL: [FeatureId; 2] = [FeatureId::McpIdpTokenExchange, FeatureId::JwtKeyMapping];

#[tokio::test]
async fn idjag_requires_whitelisted_app_valid_signature_and_required_claims() {
    let s = setup(None, &ALL).await;
    s.teach(ASSERTION, claims(&s.client, "jti-ok"));
    let assertion = SecretValue::new(ASSERTION);

    let stranger = SecretValue::new("x");
    let unknown = ClientAuth {
        client_id: "not-an-app",
        secret: Some(&stranger),
    };
    assert_eq!(
        s.service
            .jwt_bearer(unknown, &assertion, None)
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::InvalidClient
    );
    let wrong_secret = SecretValue::new("wrong");
    assert_eq!(
        s.service
            .jwt_bearer(s.auth(&wrong_secret), &assertion, None)
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::InvalidClient
    );
    let no_secret = ClientAuth {
        client_id: &s.client,
        secret: None,
    };
    assert_eq!(
        s.service
            .jwt_bearer(no_secret, &assertion, None)
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::InvalidClient
    );

    // The identity provider refusing the signature or a time claim is `invalid_grant`.
    s.answers("forged", Err(AssertionRefusal::Invalid));
    assert_eq!(
        s.bearer("forged", None).await.unwrap_err().kind,
        OAuthErrorKind::InvalidGrant
    );

    // Each required claim missing alone refuses the assertion.
    for (n, missing) in ["iss", "sub", "aud", "exp", "iat", "jti", "client_id"]
        .into_iter()
        .enumerate()
    {
        let mut broken = claims(&s.client, &format!("jti-missing-{n}"));
        broken.remove(missing);
        let name = format!("missing-{missing}");
        s.teach(&name, broken);
        let refused = s.bearer(&name, None).await.unwrap_err();
        assert_eq!(refused.kind, OAuthErrorKind::InvalidGrant, "{missing}");
    }
    let issued = s.bearer(ASSERTION, None).await.unwrap();
    assert!(!issued.access_token.expose().is_empty());
}

#[tokio::test]
async fn idjag_rejects_cnf_and_wrong_audience_and_another_clients_assertion() {
    let s = setup(None, &ALL).await;
    let mut with_cnf = claims(&s.client, "jti-cnf");
    with_cnf.insert("cnf".to_owned(), json!({"jkt": "thumbprint"}));
    s.teach("cnf", with_cnf);
    assert_eq!(
        s.bearer("cnf", None).await.unwrap_err().kind,
        OAuthErrorKind::InvalidGrant
    );
    s.teach("other-client", claims("someone-else", "jti-other"));
    assert_eq!(
        s.bearer("other-client", None).await.unwrap_err().kind,
        OAuthErrorKind::InvalidGrant
    );
    // The identity provider is asked for the gateway's base and its MCP resource, nothing else;
    // an assertion for any other audience is refused by it.
    s.answers("wrong-aud", Err(AssertionRefusal::Invalid));
    assert_eq!(
        s.bearer("wrong-aud", None).await.unwrap_err().kind,
        OAuthErrorKind::InvalidGrant
    );
    let asked = s.verdicts.audiences.lock().unwrap().clone();
    let expected = vec![s.rig.cfg.issuer(), s.rig.cfg.url("mcp")];
    assert!(
        asked.iter().all(|a| a.as_ref() == Some(&expected)),
        "{asked:?}"
    );
}

#[tokio::test]
async fn idjag_jti_is_single_use_and_fails_closed_when_store_is_down() {
    let s = setup(None, &ALL).await;
    s.teach("once", claims(&s.client, "jti-once"));
    s.bearer("once", None).await.unwrap();
    assert_eq!(
        s.bearer("once", None).await.unwrap_err().kind,
        OAuthErrorKind::InvalidGrant
    );
    s.teach("down", claims(&s.client, "jti-down"));
    *s.replay.down.lock().unwrap() = true;
    assert_eq!(
        s.bearer("down", None).await.unwrap_err().kind,
        OAuthErrorKind::TemporarilyUnavailable
    );
    // The store coming back does not resurrect a failed attempt as a free pass: the jti was
    // never recorded, so the same assertion works once, and only once.
    *s.replay.down.lock().unwrap() = false;
    s.bearer("down", None).await.unwrap();
    assert_eq!(
        s.bearer("down", None).await.unwrap_err().kind,
        OAuthErrorKind::InvalidGrant
    );
}

#[tokio::test]
async fn issued_credential_scope_narrows_routes() {
    let s = setup(None, &ALL).await;
    for n in 0..4 {
        s.teach(&format!("a{n}"), claims(&s.client, &format!("jti-{n}")));
    }
    let scope_of = |issued: &litellm_app::oauth::grants::IssuedTokens| issued.scope.clone();
    let default = s.bearer("a0", None).await.unwrap();
    assert_eq!(scope_of(&default), "litellm:mcp");
    let grant = s.rig.grants.load(default.grant).await.unwrap().unwrap();
    assert_eq!(grant.audience.as_str(), s.rig.cfg.url("mcp"));
    assert_eq!(grant.user, s.alice.user);

    let llm = s.bearer("a1", Some("litellm:llm")).await.unwrap();
    assert_eq!(scope_of(&llm), "litellm:llm");
    let grant = s.rig.grants.load(llm.grant).await.unwrap().unwrap();
    assert_eq!(
        grant.scopes,
        BTreeSet::from([litellm_domain::oauth::scope::OAuthScope::LitellmLlm])
    );
    assert_eq!(
        grant.audience.as_str().trim_end_matches('/'),
        s.rig.cfg.issuer()
    );

    // Nothing outside the two scopes is ever granted, an admin scope least of all.
    for scope in ["admin:write", "mcp", "litellm:mcp admin:read"] {
        let name = format!("a2-{scope}");
        s.teach(&name, claims(&s.client, &format!("jti-{scope}")));
        assert_eq!(
            s.bearer(&name, Some(scope)).await.unwrap_err().kind,
            OAuthErrorKind::InvalidScope,
            "{scope}"
        );
    }
}

#[tokio::test]
async fn token_exchange_idp_unavailable_is_temporarily_unavailable() {
    let s = setup(None, &ALL).await;
    let secret = SecretValue::new(SECRET);
    let subject = SecretValue::new("subject-jwt");
    s.answers("subject-jwt", Err(AssertionRefusal::Unavailable));
    let unavailable = s
        .service
        .token_exchange(s.auth(&secret), &subject, None, None)
        .await
        .unwrap_err();
    assert_eq!(unavailable.kind, OAuthErrorKind::TemporarilyUnavailable);

    let mut subject_claims = claims(&s.client, "unused");
    for name in ["aud", "iat", "jti", "client_id"] {
        subject_claims.remove(name);
    }
    s.teach("subject-jwt", subject_claims);
    // An unsupported subject token type is refused before the token is looked at.
    let wrong_type = s
        .service
        .token_exchange(
            s.auth(&secret),
            &subject,
            Some("urn:ietf:params:oauth:token-type:saml2"),
            None,
        )
        .await
        .unwrap_err();
    assert_eq!(wrong_type.kind, OAuthErrorKind::InvalidRequest);
    // A subject token needs only issuer, subject and expiry; it is not single use.
    for _ in 0..2 {
        let issued = s
            .service
            .token_exchange(
                s.auth(&secret),
                &subject,
                Some("urn:ietf:params:oauth:token-type:jwt"),
                None,
            )
            .await
            .unwrap();
        assert_eq!(issued.scope, "litellm:mcp");
    }
    // The identity provider is asked with its own audience, not the ID-JAG set.
    assert!(
        s.verdicts
            .audiences
            .lock()
            .unwrap()
            .iter()
            .all(Option::is_none)
    );
}

#[tokio::test]
async fn unlicensed_exchange_is_blocked() {
    let s = setup(None, &[]).await;
    s.teach(ASSERTION, claims(&s.client, "jti-unlicensed"));
    assert_eq!(
        s.bearer(ASSERTION, None).await.unwrap_err().kind,
        OAuthErrorKind::UnauthorizedClient
    );
    let secret = SecretValue::new(SECRET);
    assert_eq!(
        s.service
            .token_exchange(s.auth(&secret), &SecretValue::new(ASSERTION), None, None)
            .await
            .unwrap_err()
            .kind,
        OAuthErrorKind::UnauthorizedClient
    );
    // Licensing the feature opens the grant.
    s.gate
        .0
        .lock()
        .unwrap()
        .push(FeatureId::McpIdpTokenExchange);
    s.bearer(ASSERTION, None).await.unwrap();
}

#[tokio::test]
async fn jwt_key_mapping_hit_uses_the_mapped_principal_and_unlicensed_mapping_is_blocked() {
    let mapped = Principal {
        key: Some(ApiKeyId::new(Ulid::new())),
        ..principal()
    };
    let s = setup(Some(mapped), &ALL).await;
    s.teach("mapped", claims(&s.client, "jti-mapped"));
    let issued = s.bearer("mapped", None).await.unwrap();
    let grant = s.rig.grants.load(issued.grant).await.unwrap().unwrap();
    // The mapping decides over the claim user.
    assert_eq!((grant.user, grant.team), (mapped.user, mapped.team));
    assert_eq!(
        grant.key, mapped.key,
        "the grant carries the mapped key, whose limits apply to its use"
    );
    assert_ne!(grant.user, s.alice.user);

    // A hit on an unlicensed feature is blocked, not silently served by the claim user.
    let unlicensed = setup(Some(mapped), &[FeatureId::McpIdpTokenExchange]).await;
    unlicensed.teach("mapped", claims(&unlicensed.client, "jti-mapped"));
    assert_eq!(
        unlicensed.bearer("mapped", None).await.unwrap_err().kind,
        OAuthErrorKind::UnauthorizedClient
    );

    // Without a mapping the claims select the user; without a user the grant is refused.
    let miss = setup(None, &ALL).await;
    miss.teach("plain", claims(&miss.client, "jti-plain"));
    let issued = miss.bearer("plain", None).await.unwrap();
    let grant = miss.rig.grants.load(issued.grant).await.unwrap().unwrap();
    assert_eq!(grant.user, miss.alice.user);
    assert_eq!(grant.key, None, "a claim user stands for no key");
}

#[tokio::test]
async fn assertion_and_issued_tokens_never_appear_in_errors_or_debug_output() {
    let s = setup(None, &ALL).await;
    s.answers(ASSERTION, Err(AssertionRefusal::Invalid));
    let refused = s.bearer(ASSERTION, None).await.unwrap_err();
    let rendered = format!("{refused} {refused:?}");
    assert!(!rendered.contains(ASSERTION) && !rendered.contains(SECRET));
    s.teach(ASSERTION, claims(&s.client, "jti-debug"));
    let issued = s.bearer(ASSERTION, None).await.unwrap();
    let rendered = format!("{issued:?}");
    assert!(!rendered.contains(issued.access_token.expose()));
    assert!(!rendered.contains(issued.refresh_token.expose()));
    // Only the sha256 of the refresh token is stored.
    assert!(
        s.rig
            .grants_repo
            .stored_hashes()
            .iter()
            .all(|hash| hash.as_slice() != issued.refresh_token.expose().as_bytes())
    );
}

#[test]
fn basic_credentials_decode_the_form_encoded_pair() {
    use base64::Engine;
    let encode = |pair: &str| {
        format!(
            "Basic {}",
            base64::engine::general_purpose::STANDARD.encode(pair)
        )
    };
    let (id, secret) = basic_credentials(&encode("app%3A1:p%40ss+word")).unwrap();
    assert_eq!(id, "app:1");
    assert_eq!(secret.expose(), "p@ss word");
    assert!(basic_credentials("Bearer abc").is_none());
    assert!(basic_credentials("Basic !!!").is_none());
    assert!(basic_credentials(&encode("no-colon")).is_none());
    assert!(basic_credentials(&encode("a:%zz")).is_none());
}
