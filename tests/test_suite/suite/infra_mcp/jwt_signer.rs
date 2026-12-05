use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use http::{HeaderMap, HeaderName, HeaderValue};
use jiff::Timestamp;
use litellm_app::oauth::merge_jwks;
use litellm_domain::ids::AgentId;
use litellm_domain::mcp::auth::{JWT_SIGNER_MAX_TTL_SECS, UpstreamAuth};
use litellm_domain::mcp::server::{
    ApprovalStatus, McpServerDef, NetworkExposure, ProtocolPin, ProtocolVersion, UpstreamTransport,
    Visibility,
};
use litellm_domain::mcp::variable::Resolved;
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_mcp::{
    AuthBuildError, BackendLimits, ConnectorConfig, HeaderBuilder, HeaderSpec, InboundHeaders,
    JwtSigner, McpUpstreamConnector, ResolvedSecret,
};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::mcp::{
    CallContext, CallerScope, ClientKey, CredentialSource, ResolvedCredential, UpstreamConnector,
    UpstreamTokenError,
};
use litellm_test_suite::mcp_fixture::{FakeMcpConfig, FakeMcpUpstream};
use litellm_util::jws::{Jws, KeySet, SigningKey};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use url::Url;

const ISSUER: &str = "https://gateway.example.test";
const AUDIENCE: &str = "https://mcp.example.test";
const NOW: i64 = 1_800_000_000;

struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> Timestamp {
        Timestamp::from_second(NOW).unwrap()
    }
}

struct FreshIds;

impl IdGen for FreshIds {
    fn ulid(&self) -> Ulid {
        Ulid::new()
    }
}

fn signer() -> JwtSigner {
    JwtSigner::new(Arc::new(FixedClock), Arc::new(FreshIds))
}

fn rsa_pem(bits: usize) -> String {
    use rsa::pkcs8::{EncodePrivateKey, LineEnding};
    rsa::RsaPrivateKey::new(&mut rsa::rand_core::OsRng, bits)
        .unwrap()
        .to_pkcs8_pem(LineEnding::LF)
        .unwrap()
        .to_string()
}

fn key_a() -> &'static str {
    static PEM: OnceLock<String> = OnceLock::new();
    PEM.get_or_init(|| rsa_pem(2048))
}

fn key_b() -> &'static str {
    static PEM: OnceLock<String> = OnceLock::new();
    PEM.get_or_init(|| rsa_pem(2048))
}

fn client_key(pem: &str, kid: Option<&str>) -> ClientKey {
    ClientKey {
        pem: SecretValue::new(pem),
        kid: kid.map(str::to_owned),
    }
}

fn auth(ttl_secs: u32) -> UpstreamAuth {
    UpstreamAuth::JwtSigner {
        issuer: ISSUER.to_owned(),
        audience: AUDIENCE.to_owned(),
        ttl_secs,
    }
}

fn server(url: &Url, auth: UpstreamAuth) -> McpServerDef {
    McpServerDef {
        owner_org: None,
        name: "fake".to_owned(),
        alias: Some("docs".to_owned()),
        short_prefix: None,
        transport: UpstreamTransport::Http,
        url: Some(url.clone()),
        protocol: ProtocolPin::Fixed(ProtocolVersion::V2025_11_25),
        stdio_spec: None,
        openapi_spec: None,
        auth,
        static_headers: BTreeMap::new(),
        forward_headers: vec!["Authorization".to_owned()],
        visibility: Visibility::AllKeys,
        network_exposure: NetworkExposure::Public,
        approval_status: ApprovalStatus::Active,
    }
}

fn local() -> Url {
    Url::parse("https://mcp.example.test/mcp").unwrap()
}

/// What the gateway publishes for `pem` under `kid`.
fn public_jwk(pem: &str, kid: &str) -> Value {
    SigningKey::from_pem(pem)
        .unwrap()
        .rsa_public_jwk(kid)
        .unwrap()
}

fn key_set(jwks: &Value) -> KeySet {
    KeySet::parse(jwks.to_string().as_bytes()).unwrap()
}

/// The check an upstream makes: the signature against the published JWKS, then the claims.
fn verified_claims(token: &str, jwks: &Value) -> Result<serde_json::Map<String, Value>, ()> {
    let jws = Jws::parse(token).map_err(|_| ())?;
    jws.verify(&key_set(jwks)).map_err(|_| ())?;
    Ok(jws.claims)
}

fn token(pem: &str, kid: &str, sub: &str) -> String {
    signer()
        .sign(
            &server(&local(), auth(60)),
            &client_key(pem, Some(kid)),
            sub,
            None,
        )
        .unwrap()
        .expose()
        .to_owned()
}

#[test]
fn the_token_verifies_against_the_published_jwks_and_carries_the_configured_claims() {
    let jwks = json!({ "keys": [public_jwk(key_a(), "key-1")] });
    let token = token(key_a(), "key-1", "user-42");
    let jws = Jws::parse(&token).unwrap();
    assert_eq!(jws.kid.as_deref(), Some("key-1"));
    assert_eq!(format!("{:?}", jws.alg), "Rs256");
    let claims = verified_claims(&token, &jwks).unwrap();
    assert_eq!(claims["iss"], ISSUER);
    assert_eq!(claims["aud"], AUDIENCE);
    assert_eq!(claims["sub"], "user-42");
    assert_eq!(claims["act"], json!({ "sub": ISSUER }));
    assert_eq!(claims["iat"], NOW);
    assert_eq!(claims["nbf"], NOW);
    assert_eq!(claims["exp"], NOW + 60);
    assert!(claims["jti"].as_str().is_some_and(|jti| !jti.is_empty()));
    let names: Vec<&str> = claims.keys().map(String::as_str).collect();
    assert_eq!(
        names.len(),
        8,
        "no claim beyond iss, aud, sub, act, iat, nbf, exp, jti: {names:?}"
    );
}

#[test]
fn inside_an_agent_session_act_names_the_agent_with_the_gateway_nested_under_it() {
    let agent = AgentId::new(Ulid::new());
    let signed = signer()
        .sign(
            &server(&local(), auth(60)),
            &client_key(key_a(), Some("key-1")),
            "user-42",
            Some(agent),
        )
        .unwrap();
    let jwks = json!({ "keys": [public_jwk(key_a(), "key-1")] });
    let claims = verified_claims(signed.expose(), &jwks).unwrap();
    assert_eq!(claims["sub"], "user-42", "the subject stays the user");
    assert_eq!(
        claims["act"],
        json!({ "sub": agent.to_string(), "act": { "sub": ISSUER } }),
        "RFC 8693: the outermost actor is the current one, the agent"
    );
    assert_eq!(claims.len(), 8, "the agent adds no claim beside act");
}

#[test]
fn without_an_agent_act_has_the_gateway_layer_only() {
    let claims = Jws::parse(&token(key_a(), "key-1", "user-42"))
        .unwrap()
        .claims;
    assert_eq!(claims["act"], json!({ "sub": ISSUER }));
    assert!(claims["act"].get("act").is_none());
}

#[test]
fn every_token_has_its_own_jti() {
    let (first, second) = (
        token(key_a(), "key-1", "user-42"),
        token(key_a(), "key-1", "user-42"),
    );
    let jti = |token: &str| {
        Jws::parse(token).unwrap().claims["jti"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    assert_ne!(jti(&first), jti(&second));
}

#[test]
fn the_lifetime_comes_from_the_server_configuration() {
    for ttl in [1, 120, JWT_SIGNER_MAX_TTL_SECS] {
        let signed = signer()
            .sign(
                &server(&local(), auth(ttl)),
                &client_key(key_a(), Some("key-1")),
                "user-42",
                None,
            )
            .unwrap();
        let claims = Jws::parse(signed.expose()).unwrap().claims;
        assert_eq!(claims["exp"], NOW + i64::from(ttl));
    }
}

#[test]
fn a_token_does_not_verify_against_another_key_published_under_the_same_kid() {
    let impostor = json!({ "keys": [public_jwk(key_b(), "key-1")] });
    assert!(verified_claims(&token(key_a(), "key-1", "user-42"), &impostor).is_err());
}

#[test]
fn during_the_overlap_both_kids_verify_and_after_it_only_the_new_one_does() {
    let old = token(key_a(), "key-1", "user-42");
    let new = token(key_b(), "key-2", "user-42");
    let only_new = json!({ "keys": [public_jwk(key_b(), "key-2")] });
    assert!(verified_claims(&new, &only_new).is_ok());
    assert!(
        verified_claims(&old, &only_new).is_err(),
        "after its overlap window the retired kid is no longer published"
    );
    // Within the window the JWK Set holds the current key and the retired one (E-JWT-4): a token
    // the retired key signed before the promotion still verifies.
    let both = json!({ "keys": [public_jwk(key_b(), "key-2"), public_jwk(key_a(), "key-1")] });
    assert!(verified_claims(&old, &both).is_ok());
    assert!(verified_claims(&new, &both).is_ok());
}

#[test]
fn signing_refuses_what_is_not_a_complete_rsa_configuration() {
    use p256::pkcs8::{EncodePrivateKey, LineEnding};
    let ec = p256::SecretKey::random(&mut p256::elliptic_curve::rand_core::OsRng)
        .to_pkcs8_pem(LineEnding::LF)
        .unwrap()
        .to_string();
    let weak = rsa_pem(1024);
    let def = server(&local(), auth(60));
    let refused = |def: &McpServerDef, key: &ClientKey, sub: &str| {
        assert_eq!(
            signer().sign(def, key, sub, None).unwrap_err(),
            UpstreamTokenError::Misconfigured
        );
    };
    refused(&def, &client_key(key_a(), None), "user-42");
    refused(&def, &client_key(key_a(), Some("")), "user-42");
    refused(&def, &client_key(&ec, Some("ec")), "user-42");
    refused(&def, &client_key(&weak, Some("weak")), "user-42");
    refused(&def, &client_key("not a pem", Some("k")), "user-42");
    refused(&def, &client_key(key_a(), Some("key-1")), "");
    for ttl in [0, JWT_SIGNER_MAX_TTL_SECS + 1] {
        refused(
            &server(&local(), auth(ttl)),
            &client_key(key_a(), Some("key-1")),
            "user-42",
        );
    }
    for (issuer, audience) in [("", AUDIENCE), (ISSUER, ""), (ISSUER, "  ")] {
        let blank = UpstreamAuth::JwtSigner {
            issuer: issuer.to_owned(),
            audience: audience.to_owned(),
            ttl_secs: 60,
        };
        refused(
            &server(&local(), blank),
            &client_key(key_a(), Some("key-1")),
            "user-42",
        );
    }
    refused(
        &server(&local(), UpstreamAuth::None),
        &client_key(key_a(), Some("key-1")),
        "user-42",
    );
}

#[test]
fn the_public_jwk_exists_only_for_a_usable_rsa_key() {
    use p256::pkcs8::{EncodePrivateKey, LineEnding};
    let jwk = public_jwk(key_a(), "key-1");
    assert_eq!(jwk["kty"], "RSA");
    assert_eq!(jwk["alg"], "RS256");
    assert_eq!(jwk["use"], "sig");
    assert_eq!(jwk["kid"], "key-1");
    assert!(jwk.get("d").is_none() && jwk.get("p").is_none() && jwk.get("q").is_none());
    let ec = p256::SecretKey::random(&mut p256::elliptic_curve::rand_core::OsRng)
        .to_pkcs8_pem(LineEnding::LF)
        .unwrap()
        .to_string();
    assert!(
        SigningKey::from_pem(&ec)
            .unwrap()
            .rsa_public_jwk("ec")
            .is_none()
    );
    assert!(
        SigningKey::from_pem(&rsa_pem(1024))
            .unwrap()
            .rsa_public_jwk("weak")
            .is_none()
    );
}

#[test]
fn merging_never_lets_a_signing_key_shadow_or_replace_a_key_of_the_authorization_server() {
    let base = json!({ "keys": [{ "kty": "OKP", "kid": "as-key", "x": "AAAA" }] });
    let merged = merge_jwks(
        &base,
        vec![
            public_jwk(key_a(), "as-key"),
            public_jwk(key_a(), "key-1"),
            public_jwk(key_b(), "key-1"),
            json!({ "kty": "RSA", "n": "AQAB" }),
        ],
    );
    let kids: Vec<&str> = merged["keys"]
        .as_array()
        .unwrap()
        .iter()
        .map(|key| key["kid"].as_str().unwrap())
        .collect();
    assert_eq!(kids, ["as-key", "key-1"]);
    assert_eq!(merged["keys"][0], base["keys"][0]);
    assert_eq!(merged["keys"][1], public_jwk(key_a(), "key-1"));
    assert_eq!(merge_jwks(&json!({}), Vec::new()), json!({ "keys": [] }));
}

fn spec<'a>(
    def: &'a McpServerDef,
    configured: &'a Url,
    statics: &'a BTreeMap<String, String>,
    vars: &'a Resolved,
) -> HeaderSpec<'a> {
    HeaderSpec {
        auth: &def.auth,
        alias: def.alias.as_deref(),
        configured,
        allow_caller_override: true,
        static_headers: statics,
        forward_headers: &def.forward_headers,
        variables: vars,
    }
}

fn hostile_inbound() -> InboundHeaders {
    let mut headers = HeaderMap::new();
    for (name, value) in [
        ("authorization", "Bearer forged"),
        ("x-mcp-docs-authorization", "Bearer forged-override"),
        ("x-mcp-auth", "Bearer forged-global"),
        ("x-jwt-sub", "admin"),
        ("x-jwt-aud", "https://elsewhere.example.test"),
    ] {
        headers.insert(
            HeaderName::from_bytes(name.as_bytes()).unwrap(),
            HeaderValue::from_str(value).unwrap(),
        );
    }
    InboundHeaders {
        headers,
        consumed: Default::default(),
    }
}

#[test]
fn the_header_builder_sends_only_the_signed_token_even_when_the_caller_override_is_enabled() {
    let url = local();
    let def = server(&url, auth(60));
    let (statics, vars) = (BTreeMap::new(), Resolved::new());
    let signed = token(key_a(), "key-1", "user-42");
    let built = HeaderBuilder::build(
        &spec(&def, &url, &statics, &vars),
        &ResolvedSecret::Value(SecretValue::new(&signed)),
        &url,
        &hostile_inbound(),
    )
    .unwrap();
    let sent: BTreeMap<String, String> = built
        .headers
        .iter()
        .map(|(name, value)| (name.to_owned(), value.expose().to_owned()))
        .collect();
    assert_eq!(
        sent,
        BTreeMap::from([("authorization".to_owned(), format!("Bearer {signed}"))])
    );
}

#[test]
fn a_jwt_signer_server_without_a_signed_token_builds_nothing() {
    let url = local();
    let def = server(&url, auth(60));
    let (statics, vars) = (BTreeMap::new(), Resolved::new());
    let refused = HeaderBuilder::build(
        &spec(&def, &url, &statics, &vars),
        &ResolvedSecret::None,
        &url,
        &hostile_inbound(),
    );
    assert_eq!(refused.unwrap_err(), AuthBuildError::SecretMismatch);
}

fn connector() -> McpUpstreamConnector {
    let net: ipnet::IpNet = "127.0.0.0/8".parse().unwrap();
    McpUpstreamConnector::new(
        HttpClients::new(HttpConfig::default()).unwrap(),
        ConnectorConfig {
            global_policy: UrlPolicy::with_allowed(vec![net]),
            org_policy: UrlPolicy::public_only(),
            limits: BackendLimits {
                max_response_bytes: 1 << 20,
                max_sse_event_bytes: 64 << 10,
                request_timeout: Duration::from_secs(5),
                connect_timeout: Duration::from_secs(2),
            },
            max_pooled: 8,
            idle_ttl: Duration::from_secs(60),
        },
    )
}

#[tokio::test]
async fn the_upstream_receives_a_jwt_that_verifies_against_the_published_jwks() {
    let fake = FakeMcpUpstream::start(FakeMcpConfig {
        stateful: true,
        ..Default::default()
    })
    .await
    .unwrap();
    let url = fake.url().unwrap();
    let def = server(&url, auth(60));
    let signed = signer()
        .sign(&def, &client_key(key_a(), Some("key-1")), "user-42", None)
        .unwrap();
    let (statics, vars) = (BTreeMap::new(), Resolved::new());
    let built = HeaderBuilder::build(
        &spec(&def, &url, &statics, &vars),
        &ResolvedSecret::Value(signed),
        &url,
        &hostile_inbound(),
    )
    .unwrap();
    let credential = ResolvedCredential {
        headers: built.headers,
        kind: CredentialSource::Platform,
        signer: built.signer,
    };
    let ctx = CallContext {
        request_id: "r".to_owned(),
        principal_ref: None,
        deadline: Duration::from_secs(5),
        cancel: CancellationToken::new(),
        caller: CallerScope::default(),
        server_requests: None,
    };
    let client = connector()
        .connect(&def, &credential, None, &ctx)
        .await
        .unwrap();
    client
        .list_tools(None, &CancellationToken::new())
        .await
        .unwrap();
    let seen = fake.authorizations();
    assert!(!seen.is_empty());
    let jwks = json!({ "keys": [public_jwk(key_a(), "key-1")] });
    for presented in seen {
        let presented = presented.expect("every request carries the signed token");
        let token = presented.strip_prefix("Bearer ").unwrap();
        let claims = verified_claims(token, &jwks).unwrap();
        assert_eq!(claims["sub"], "user-42");
        assert_eq!(claims["aud"], AUDIENCE);
        assert_eq!(claims["iss"], ISSUER);
        assert!(!presented.contains("forged"));
    }
}
