//! A scripted OpenID Connect provider on `127.0.0.1` (plan Task 20, D2 narrow exception): it
//! serves discovery, a JWK Set, a token endpoint and the Microsoft Graph and client-credentials
//! calls the way the protocol specifies, enforces what a real provider enforces (registered
//! redirect URI, PKCE S256, one-time codes, client authentication), and can be told to mint
//! malicious id tokens. It is the input of the code under test and stands in for no real
//! provider: the Keycloak and Entra cases keep their live variants.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use base64::Engine;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use hmac::{Hmac, Mac};
use rand::RngCore;
use rand::rngs::OsRng;
use rsa::pkcs1v15;
use rsa::pss;
use rsa::signature::{RandomizedSigner, SignatureEncoding, Signer};
use rsa::traits::PublicKeyParts;
use rsa::{RsaPrivateKey, RsaPublicKey};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256, Sha384, Sha512};
use url::Url;

use litellm_test_suite::SupportError;

const REALM_PATH: &str = "/realms/test";
const RSA_BITS: usize = 2048;

/// The client the provider knows.
#[derive(Debug, Clone)]
pub struct FakeClient {
    pub client_id: String,
    /// `Some` makes the client confidential: the token endpoint demands this secret.
    pub secret: Option<String>,
    pub redirect_uri: Url,
    /// Whether an authorization request without a PKCE challenge is refused.
    pub require_pkce: bool,
}

/// The person who signs in.
#[derive(Debug, Clone)]
pub struct FakeUser {
    pub sub: String,
    pub email: Option<String>,
    pub email_verified: Option<bool>,
    pub name: Option<String>,
    pub groups: Vec<String>,
    pub extra: Map<String, Value>,
}

impl FakeUser {
    pub fn new(sub: &str, email: &str) -> FakeUser {
        FakeUser {
            sub: sub.to_owned(),
            email: Some(email.to_owned()),
            email_verified: Some(true),
            name: Some("Test User".to_owned()),
            groups: Vec::new(),
            extra: Map::new(),
        }
    }
}

/// Which signing key a minted token uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyChoice {
    Rsa1,
    /// Published only after [`FakeIdp::publish`] names it.
    Rsa2,
    /// Never published, but claims the kid of `Rsa1`: a forger's key.
    Rogue,
    Ec,
    Ed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignAlg {
    Rs256,
    Rs384,
    Rs512,
    Ps256,
    Es256,
    EdDsa,
    /// `alg: none` with an empty signature.
    None,
    /// HMAC-SHA256 keyed with the modulus of the published RSA key (algorithm confusion).
    Hs256WithPublicKey,
    /// ES256 with the signature in ASN.1 DER instead of the fixed-width JWS form.
    Es256Der,
    /// `alg: ES384` over a signature made with the P-256 key.
    Es384WithP256Key,
}

/// How the next id tokens are minted.
#[derive(Debug, Clone)]
pub struct Mint {
    pub alg: SignAlg,
    pub key: KeyChoice,
    /// `Some(None)` leaves the `kid` header out; `None` uses the key's own.
    pub kid: Option<Option<String>>,
    /// `Some(value)` sets a claim, `None` removes it.
    pub claims: BTreeMap<String, Option<Value>>,
    /// Extra protected-header entries.
    pub header: BTreeMap<String, Value>,
    pub tamper_signature: bool,
}

impl Default for Mint {
    fn default() -> Mint {
        Mint {
            alg: SignAlg::Rs256,
            key: KeyChoice::Rsa1,
            kid: None,
            claims: BTreeMap::new(),
            header: BTreeMap::new(),
            tamper_signature: false,
        }
    }
}

impl Mint {
    pub fn claim(mut self, name: &str, value: Value) -> Mint {
        self.claims.insert(name.to_owned(), Some(value));
        self
    }

    pub fn header(mut self, name: &str, value: Value) -> Mint {
        self.header.insert(name.to_owned(), value);
        self
    }

    pub fn without(mut self, name: &str) -> Mint {
        self.claims.insert(name.to_owned(), None);
        self
    }
}

/// What a discovery, JWKS or token endpoint answers instead of the normal document.
#[derive(Debug, Clone)]
pub enum Fault {
    Status(u16),
    Redirect(String),
    /// A body larger than any limit.
    Oversize,
    Slow(Duration),
    Garbage,
}

/// One request that reached the token endpoint.
#[derive(Debug, Clone)]
pub struct TokenCall {
    pub basic_auth: bool,
    pub form: BTreeMap<String, String>,
}

/// One request that reached the introspection endpoint.
#[derive(Debug, Clone)]
pub struct IntrospectCall {
    /// The client id and secret of its Basic header, decoded.
    pub basic: Option<(String, String)>,
    pub form: BTreeMap<String, String>,
}

struct Keys {
    rsa1: RsaPrivateKey,
    rsa2: RsaPrivateKey,
    rogue: RsaPrivateKey,
    ec: p256::ecdsa::SigningKey,
    ed: ed25519_dalek::SigningKey,
}

fn keys() -> &'static Keys {
    static KEYS: OnceLock<Keys> = OnceLock::new();
    KEYS.get_or_init(|| {
        let rsa = || RsaPrivateKey::new(&mut OsRng, RSA_BITS).expect("rsa key generation");
        let mut seed = [0_u8; 32];
        OsRng.fill_bytes(&mut seed);
        Keys {
            rsa1: rsa(),
            rsa2: rsa(),
            rogue: rsa(),
            ec: p256::ecdsa::SigningKey::random(&mut OsRng),
            ed: ed25519_dalek::SigningKey::from_bytes(&seed),
        }
    })
}

fn b64(bytes: &[u8]) -> String {
    URL_SAFE_NO_PAD.encode(bytes)
}

fn kid_of(key: KeyChoice) -> &'static str {
    match key {
        KeyChoice::Rsa1 | KeyChoice::Rogue => "rsa1",
        KeyChoice::Rsa2 => "rsa2",
        KeyChoice::Ec => "ec1",
        KeyChoice::Ed => "ed1",
    }
}

fn rsa_jwk(kid: &str, key: &RsaPrivateKey, alg: Option<&str>) -> Value {
    let public = RsaPublicKey::from(key);
    let mut jwk = json!({"kty": "RSA", "use": "sig", "kid": kid,
                         "n": b64(&public.n().to_bytes_be()), "e": b64(&public.e().to_bytes_be())});
    if let (Some(alg), Some(map)) = (alg, jwk.as_object_mut()) {
        map.insert("alg".to_owned(), json!(alg));
    }
    jwk
}

pub fn jwk(choice: KeyChoice) -> Value {
    let k = keys();
    match choice {
        KeyChoice::Rsa1 => rsa_jwk("rsa1", &k.rsa1, None),
        KeyChoice::Rsa2 => rsa_jwk("rsa2", &k.rsa2, Some("RS256")),
        KeyChoice::Rogue => rsa_jwk("rsa1", &k.rogue, None),
        KeyChoice::Ec => {
            let point = k.ec.verifying_key().to_encoded_point(false);
            json!({"kty": "EC", "use": "sig", "kid": "ec1", "crv": "P-256",
                   "x": b64(point.x().map(|x| x.as_slice()).unwrap_or_default()),
                   "y": b64(point.y().map(|y| y.as_slice()).unwrap_or_default())})
        }
        KeyChoice::Ed => json!({"kty": "OKP", "use": "sig", "kid": "ed1", "crv": "Ed25519",
                                "x": b64(k.ed.verifying_key().as_bytes())}),
    }
}

fn rsa_of(choice: KeyChoice) -> &'static RsaPrivateKey {
    let k = keys();
    match choice {
        KeyChoice::Rsa2 => &k.rsa2,
        KeyChoice::Rogue => &k.rogue,
        KeyChoice::Rsa1 | KeyChoice::Ec | KeyChoice::Ed => &k.rsa1,
    }
}

fn sign(mint: &Mint, input: &[u8]) -> Vec<u8> {
    let rsa = rsa_of(mint.key).clone();
    let mut signature = match mint.alg {
        SignAlg::Rs256 => pkcs1v15::SigningKey::<Sha256>::new(rsa)
            .sign(input)
            .to_vec(),
        SignAlg::Rs384 => pkcs1v15::SigningKey::<Sha384>::new(rsa)
            .sign(input)
            .to_vec(),
        SignAlg::Rs512 => pkcs1v15::SigningKey::<Sha512>::new(rsa)
            .sign(input)
            .to_vec(),
        SignAlg::Ps256 => pss::SigningKey::<Sha256>::new(rsa)
            .sign_with_rng(&mut OsRng, input)
            .to_vec(),
        SignAlg::Es256 => {
            let signature: p256::ecdsa::Signature = keys().ec.sign(input);
            signature.to_bytes().to_vec()
        }
        SignAlg::Es256Der => {
            let signature: p256::ecdsa::Signature = keys().ec.sign(input);
            signature.to_der().as_bytes().to_vec()
        }
        SignAlg::Es384WithP256Key => {
            let signature: p256::ecdsa::Signature = keys().ec.sign(input);
            signature.to_bytes().to_vec()
        }
        SignAlg::EdDsa => keys().ed.sign(input).to_bytes().to_vec(),
        SignAlg::None => Vec::new(),
        SignAlg::Hs256WithPublicKey => {
            let secret = RsaPublicKey::from(&keys().rsa1).n().to_bytes_be();
            Hmac::<Sha256>::new_from_slice(&secret)
                .map(|mut mac| {
                    mac.update(input);
                    mac.finalize().into_bytes().to_vec()
                })
                .unwrap_or_default()
        }
    };
    if mint.tamper_signature {
        if let Some(last) = signature.last_mut() {
            *last ^= 0x01;
        } else {
            signature.push(1);
        }
    }
    signature
}

fn alg_name(alg: SignAlg) -> &'static str {
    match alg {
        SignAlg::Rs256 => "RS256",
        SignAlg::Rs384 => "RS384",
        SignAlg::Rs512 => "RS512",
        SignAlg::Ps256 => "PS256",
        SignAlg::Es256 => "ES256",
        SignAlg::Es256Der => "ES256",
        SignAlg::Es384WithP256Key => "ES384",
        SignAlg::EdDsa => "EdDSA",
        SignAlg::None => "none",
        SignAlg::Hs256WithPublicKey => "HS256",
    }
}

pub fn now_s() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| i64::try_from(d.as_secs()).unwrap_or_default())
        .unwrap_or_default()
}

struct Grant {
    user: FakeUser,
    nonce: String,
    challenge: Option<String>,
    redirect_uri: String,
}

struct Idp {
    client: FakeClient,
    base: String,
    issuer: String,
    discovery_issuer: Option<String>,
    mint: Mint,
    published: Vec<KeyChoice>,
    codes: BTreeMap<String, Grant>,
    discovery_fault: Option<Fault>,
    jwks_fault: Option<Fault>,
    token_fault: Option<Fault>,
    advertise_pkce: Option<Vec<String>>,
    token_auth_methods: Option<Vec<String>>,
    discovery_hits: usize,
    jwks_hits: usize,
    jwks_extra: usize,
    introspections: BTreeMap<String, Value>,
    introspect_fault: Option<Fault>,
    introspect_calls: Vec<IntrospectCall>,
    token_calls: Vec<TokenCall>,
    graph_groups: Vec<String>,
    graph_page_size: usize,
    graph_token_calls: usize,
    graph_calls: usize,
    graph_next_link_origin: Option<String>,
    graph_infinite_pages: bool,
}

type Shared = Arc<Mutex<Idp>>;

pub struct FakeIdp {
    base: String,
    state: Shared,
    task: tokio::task::JoinHandle<()>,
}

fn lock(shared: &Shared) -> std::sync::MutexGuard<'_, Idp> {
    shared.lock().unwrap_or_else(PoisonError::into_inner)
}

impl FakeIdp {
    /// Serves on `127.0.0.1:0` until dropped. The issuer is `<base>/realms/test`.
    pub async fn start(client: FakeClient) -> Result<FakeIdp, SupportError> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let base = format!("http://{}", listener.local_addr()?);
        let state: Shared = Arc::new(Mutex::new(Idp {
            client,
            issuer: format!("{base}{REALM_PATH}"),
            base: base.clone(),
            discovery_issuer: None,
            mint: Mint::default(),
            published: vec![KeyChoice::Rsa1, KeyChoice::Ec, KeyChoice::Ed],
            codes: BTreeMap::new(),
            discovery_fault: None,
            jwks_fault: None,
            token_fault: None,
            advertise_pkce: Some(vec!["S256".to_owned()]),
            token_auth_methods: None,
            discovery_hits: 0,
            jwks_hits: 0,
            jwks_extra: 0,
            introspections: BTreeMap::new(),
            introspect_fault: None,
            introspect_calls: Vec::new(),
            token_calls: Vec::new(),
            graph_groups: Vec::new(),
            graph_page_size: 100,
            graph_token_calls: 0,
            graph_calls: 0,
            graph_next_link_origin: None,
            graph_infinite_pages: false,
        }));
        let app = Router::new()
            .fallback(handle)
            .with_state(Arc::clone(&state));
        let task = tokio::spawn(async move {
            if let Err(error) = axum::serve(listener, app).await {
                eprintln!("fake idp stopped: {error}");
            }
        });
        Ok(FakeIdp { base, state, task })
    }

    /// The issuer URL a provider is configured with.
    pub fn issuer(&self) -> Url {
        Url::parse(&format!("{}{REALM_PATH}", self.base)).unwrap()
    }

    /// The address Microsoft Graph and its token endpoint are served under (two bases).
    pub fn graph_bases(&self) -> (String, String) {
        (
            format!("{}/graph-login/", self.base),
            format!("{}/graph/", self.base),
        )
    }

    pub fn set_mint(&self, mint: Mint) {
        lock(&self.state).mint = mint;
    }

    /// The `issuer` the discovery document claims, when it differs from the issuer served.
    pub fn set_discovery_issuer(&self, issuer: &str) {
        lock(&self.state).discovery_issuer = Some(issuer.to_owned());
    }

    pub fn publish(&self, keys: &[KeyChoice]) {
        lock(&self.state).published = keys.to_vec();
    }

    pub fn set_discovery_fault(&self, fault: Option<Fault>) {
        lock(&self.state).discovery_fault = fault;
    }

    pub fn set_jwks_fault(&self, fault: Option<Fault>) {
        lock(&self.state).jwks_fault = fault;
    }

    pub fn set_token_fault(&self, fault: Option<Fault>) {
        lock(&self.state).token_fault = fault;
    }

    /// The `code_challenge_methods_supported` the discovery document lists (`None`: absent).
    pub fn advertise_pkce(&self, methods: Option<&[&str]>) {
        lock(&self.state).advertise_pkce =
            methods.map(|m| m.iter().map(|s| (*s).to_owned()).collect());
    }

    /// The `token_endpoint_auth_methods_supported` the discovery document lists.
    pub fn advertise_token_auth(&self, methods: Option<&[&str]>) {
        lock(&self.state).token_auth_methods =
            methods.map(|m| m.iter().map(|s| (*s).to_owned()).collect());
    }

    pub fn discovery_hits(&self) -> usize {
        lock(&self.state).discovery_hits
    }

    pub fn jwks_hits(&self) -> usize {
        lock(&self.state).jwks_hits
    }

    /// Adds `count` extra signature keys to the published JWK Set.
    pub fn set_jwks_extra(&self, count: usize) {
        lock(&self.state).jwks_extra = count;
    }

    /// The introspection endpoint the platform provider is configured with.
    pub fn introspection_url(&self) -> Url {
        Url::parse(&format!("{}{REALM_PATH}/introspect", self.base)).unwrap()
    }

    /// Makes the endpoint answer `body` for `token`; every other token is inactive.
    pub fn set_introspection(&self, token: &str, body: Value) {
        lock(&self.state)
            .introspections
            .insert(token.to_owned(), body);
    }

    /// Ends the session behind `token`: the endpoint answers inactive from now on.
    pub fn revoke(&self, token: &str) {
        lock(&self.state).introspections.remove(token);
    }

    pub fn set_introspection_fault(&self, fault: Option<Fault>) {
        lock(&self.state).introspect_fault = fault;
    }

    pub fn introspect_calls(&self) -> Vec<IntrospectCall> {
        lock(&self.state).introspect_calls.clone()
    }

    /// A compact JWT over `claims` signed the way `mint` says; `mint`'s claim overrides apply.
    pub fn mint_jwt(&self, claims: Value, mint: &Mint) -> String {
        let claims = claims.as_object().cloned().unwrap_or_default();
        compact(mint, claims)
    }

    pub fn token_calls(&self) -> Vec<TokenCall> {
        lock(&self.state).token_calls.clone()
    }

    pub fn set_graph_groups(&self, groups: Vec<String>, page_size: usize) {
        let mut st = lock(&self.state);
        st.graph_groups = groups;
        st.graph_page_size = page_size;
    }

    /// Makes Graph answer every page with a link to a next page, forever.
    pub fn set_graph_endless(&self) {
        lock(&self.state).graph_infinite_pages = true;
    }

    /// Makes Graph put `origin` (for example `http://203.0.113.5`) into its paging links.
    pub fn set_graph_link_origin(&self, origin: &str) {
        lock(&self.state).graph_next_link_origin = Some(origin.to_owned());
    }

    /// `(client-credentials token requests, Graph page requests)`.
    pub fn graph_hits(&self) -> (usize, usize) {
        let st = lock(&self.state);
        (st.graph_token_calls, st.graph_calls)
    }

    /// Plays the browser side: validates the authorization request the way a provider does and
    /// returns the callback URL the user agent is sent to.
    pub fn authorize(&self, authorize_url: &Url, user: &FakeUser) -> Result<Url, String> {
        let query: BTreeMap<String, String> = authorize_url.query_pairs().into_owned().collect();
        let get = |name: &str| query.get(name).cloned().ok_or(format!("missing {name}"));
        let mut st = lock(&self.state);
        if get("response_type")? != "code" {
            return Err("response_type must be code".to_owned());
        }
        if get("client_id")? != st.client.client_id {
            return Err("unknown client".to_owned());
        }
        let redirect_uri = get("redirect_uri")?;
        if redirect_uri != st.client.redirect_uri.as_str() {
            return Err(format!("redirect_uri {redirect_uri} is not registered"));
        }
        if !get("scope")?.split(' ').any(|s| s == "openid") {
            return Err("scope lacks openid".to_owned());
        }
        let challenge = query.get("code_challenge").cloned();
        match (
            &challenge,
            query.get("code_challenge_method").map(String::as_str),
        ) {
            (Some(_), Some("S256")) => {}
            (Some(_), other) => return Err(format!("code_challenge_method {other:?} is not S256")),
            (None, _) if st.client.require_pkce => return Err("PKCE is required".to_owned()),
            (None, _) => {}
        }
        let state = get("state")?;
        let mut raw = [0_u8; 24];
        OsRng.fill_bytes(&mut raw);
        let code = b64(&raw);
        st.codes.insert(
            code.clone(),
            Grant {
                user: user.clone(),
                nonce: get("nonce")?,
                challenge,
                redirect_uri,
            },
        );
        let mut callback = st.client.redirect_uri.clone();
        callback
            .query_pairs_mut()
            .append_pair("code", &code)
            .append_pair("state", &state);
        Ok(callback)
    }

    /// The `code` of a callback URL.
    pub fn code_of(callback: &Url) -> Option<String> {
        callback
            .query_pairs()
            .find(|(k, _)| k == "code")
            .map(|(_, v)| v.into_owned())
    }

    /// The `state` of a callback URL.
    pub fn state_of(callback: &Url) -> Option<String> {
        callback
            .query_pairs()
            .find(|(k, _)| k == "state")
            .map(|(_, v)| v.into_owned())
    }
}

impl Drop for FakeIdp {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn json_response(status: u16, body: &Value) -> Response {
    let mut response = (
        StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        body.to_string(),
    )
        .into_response();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    response
}

async fn faulted(fault: &Fault, normal: impl FnOnce() -> Response) -> Response {
    match fault {
        Fault::Status(code) => json_response(*code, &json!({"error": "fault"})),
        Fault::Redirect(to) => {
            let mut response = StatusCode::FOUND.into_response();
            if let Ok(value) = HeaderValue::from_str(to) {
                response.headers_mut().insert(header::LOCATION, value);
            }
            response
        }
        Fault::Oversize => (StatusCode::OK, "x".repeat(2 * 1024 * 1024)).into_response(),
        Fault::Garbage => (StatusCode::OK, "<html>not json</html>").into_response(),
        Fault::Slow(delay) => {
            tokio::time::sleep(*delay).await;
            normal()
        }
    }
}

async fn handle(
    State(shared): State<Shared>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let path = uri.path().to_owned();
    match (method.as_str(), path.as_str()) {
        ("GET", p) if p == format!("{REALM_PATH}/.well-known/openid-configuration") => {
            discovery(&shared).await
        }
        ("GET", p) if p == format!("{REALM_PATH}/jwks") => jwks(&shared).await,
        ("POST", p) if p == format!("{REALM_PATH}/token") => token(&shared, &headers, &body).await,
        ("POST", p) if p == format!("{REALM_PATH}/introspect") => {
            introspect(&shared, &headers, &body).await
        }
        ("POST", p) if p.starts_with("/graph-login/") && p.ends_with("/oauth2/v2.0/token") => {
            graph_token(&shared, &body)
        }
        ("GET", p) if p.starts_with("/graph/v1.0/users/") => graph_page(&shared, &headers, &uri),
        _ => json_response(404, &json!({"error": "not found"})),
    }
}

async fn discovery(shared: &Shared) -> Response {
    let (fault, document) = {
        let mut st = lock(shared);
        st.discovery_hits += 1;
        let issuer = st
            .discovery_issuer
            .clone()
            .unwrap_or_else(|| format!("{}{REALM_PATH}", st.base));
        let mut document = json!({
            "issuer": issuer,
            "authorization_endpoint": format!("{}{REALM_PATH}/authorize", st.base),
            "token_endpoint": format!("{}{REALM_PATH}/token", st.base),
            "jwks_uri": format!("{}{REALM_PATH}/jwks", st.base),
        });
        if let (Some(methods), Some(map)) = (&st.advertise_pkce, document.as_object_mut()) {
            map.insert(
                "code_challenge_methods_supported".to_owned(),
                json!(methods),
            );
        }
        if let (Some(methods), Some(map)) = (&st.token_auth_methods, document.as_object_mut()) {
            map.insert(
                "token_endpoint_auth_methods_supported".to_owned(),
                json!(methods),
            );
        }
        (st.discovery_fault.clone(), document)
    };
    match fault {
        Some(fault) => faulted(&fault, || json_response(200, &document)).await,
        None => json_response(200, &document),
    }
}

async fn jwks(shared: &Shared) -> Response {
    let (fault, document) = {
        let mut st = lock(shared);
        st.jwks_hits += 1;
        let mut keys: Vec<Value> = st.published.iter().map(|k| jwk(*k)).collect();
        keys.extend((0..st.jwks_extra).map(|n| {
            let mut extra = jwk(KeyChoice::Ec);
            if let Some(map) = extra.as_object_mut() {
                map.insert("kid".to_owned(), json!(format!("extra-{n}")));
            }
            extra
        }));
        (st.jwks_fault.clone(), json!({ "keys": keys }))
    };
    match fault {
        Some(fault) => faulted(&fault, || json_response(200, &document)).await,
        None => json_response(200, &document),
    }
}

fn form(body: &[u8]) -> BTreeMap<String, String> {
    url::form_urlencoded::parse(body).into_owned().collect()
}

fn basic_credentials(headers: &HeaderMap) -> Option<(String, String)> {
    let value = headers.get(header::AUTHORIZATION)?.to_str().ok()?;
    let decoded = STANDARD.decode(value.strip_prefix("Basic ")?).ok()?;
    let text = String::from_utf8(decoded).ok()?;
    let (id, secret) = text.split_once(':')?;
    let decode = |s: &str| {
        url::form_urlencoded::parse(s.as_bytes())
            .next()
            .map(|(k, v)| {
                if v.is_empty() {
                    k.into_owned()
                } else {
                    format!("{k}={v}")
                }
            })
            .unwrap_or_default()
    };
    Some((decode(id), decode(secret)))
}

fn id_token(st: &Idp, grant: &Grant) -> String {
    let now = now_s();
    let mut claims = Map::new();
    claims.insert("iss".to_owned(), json!(st.issuer));
    claims.insert("sub".to_owned(), json!(grant.user.sub));
    claims.insert("aud".to_owned(), json!(st.client.client_id));
    claims.insert("iat".to_owned(), json!(now));
    claims.insert("exp".to_owned(), json!(now + 300));
    claims.insert("nonce".to_owned(), json!(grant.nonce));
    if let Some(email) = &grant.user.email {
        claims.insert("email".to_owned(), json!(email));
    }
    if let Some(verified) = grant.user.email_verified {
        claims.insert("email_verified".to_owned(), json!(verified));
    }
    if let Some(name) = &grant.user.name {
        claims.insert("name".to_owned(), json!(name));
    }
    if !grant.user.groups.is_empty() {
        claims.insert("groups".to_owned(), json!(grant.user.groups));
    }
    claims.extend(grant.user.extra.clone());
    compact(&st.mint, claims)
}

/// The compact JWS of `claims` as `mint` says to sign it, with its claim overrides applied.
fn compact(mint: &Mint, mut claims: Map<String, Value>) -> String {
    for (name, value) in &mint.claims {
        match value {
            Some(value) => claims.insert(name.clone(), value.clone()),
            None => claims.remove(name),
        };
    }
    let mut header = Map::new();
    header.insert("alg".to_owned(), json!(alg_name(mint.alg)));
    header.insert("typ".to_owned(), json!("JWT"));
    match &mint.kid {
        None => {
            if mint.alg != SignAlg::None {
                header.insert("kid".to_owned(), json!(kid_of(mint.key)));
            }
        }
        Some(Some(kid)) => {
            header.insert("kid".to_owned(), json!(kid));
        }
        Some(None) => {}
    }
    header.extend(mint.header.clone());
    let input = format!(
        "{}.{}",
        b64(Value::Object(header).to_string().as_bytes()),
        b64(Value::Object(claims).to_string().as_bytes())
    );
    let signature = sign(mint, input.as_bytes());
    format!("{input}.{}", b64(&signature))
}

async fn token(shared: &Shared, headers: &HeaderMap, body: &[u8]) -> Response {
    let fault = lock(shared).token_fault.clone();
    let fields = form(body);
    let basic = basic_credentials(headers);
    let reply = || exchange(shared, &fields, basic.as_ref());
    match fault {
        Some(fault) => {
            lock(shared).token_calls.push(TokenCall {
                basic_auth: basic.is_some(),
                form: fields.clone(),
            });
            faulted(&fault, reply).await
        }
        None => {
            lock(shared).token_calls.push(TokenCall {
                basic_auth: basic.is_some(),
                form: fields.clone(),
            });
            reply()
        }
    }
}

fn exchange(
    shared: &Shared,
    fields: &BTreeMap<String, String>,
    basic: Option<&(String, String)>,
) -> Response {
    let invalid = |why: &str| json_response(400, &json!({"error": "invalid_grant", "why": why}));
    let mut st = lock(shared);
    if fields.get("grant_type").map(String::as_str) != Some("authorization_code") {
        return json_response(400, &json!({"error": "unsupported_grant_type"}));
    }
    let presented_secret = match basic {
        Some((id, secret)) if *id == st.client.client_id => Some(secret.clone()),
        Some(_) => return json_response(401, &json!({"error": "invalid_client"})),
        None => fields.get("client_secret").cloned(),
    };
    let presented_id = basic
        .map(|(id, _)| id.clone())
        .or_else(|| fields.get("client_id").cloned());
    if presented_id.as_deref() != Some(st.client.client_id.as_str())
        || presented_secret != st.client.secret
    {
        return json_response(401, &json!({"error": "invalid_client"}));
    }
    let Some(grant) = fields.get("code").and_then(|code| st.codes.remove(code)) else {
        return invalid("unknown or used code");
    };
    if fields.get("redirect_uri") != Some(&grant.redirect_uri) {
        return invalid("redirect_uri differs");
    }
    if let Some(challenge) = &grant.challenge {
        let verified = fields
            .get("code_verifier")
            .is_some_and(|v| b64(&Sha256::digest(v.as_bytes())) == *challenge);
        if !verified {
            return invalid("pkce verification failed");
        }
    }
    json_response(
        200,
        &json!({
            "access_token": "opaque-access-token",
            "token_type": "Bearer",
            "id_token": id_token(&st, &grant),
        }),
    )
}

fn graph_token(shared: &Shared, body: &[u8]) -> Response {
    let fields = form(body);
    let mut st = lock(shared);
    st.graph_token_calls += 1;
    let ok = fields.get("grant_type").map(String::as_str) == Some("client_credentials")
        && fields.get("client_id") == Some(&st.client.client_id)
        && fields.get("client_secret") == st.client.secret.as_ref();
    if ok {
        json_response(
            200,
            &json!({"access_token": "graph-token", "token_type": "Bearer"}),
        )
    } else {
        json_response(401, &json!({"error": "invalid_client"}))
    }
}

fn graph_page(shared: &Shared, headers: &HeaderMap, uri: &Uri) -> Response {
    let mut st = lock(shared);
    st.graph_calls += 1;
    let authorized = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        == Some("Bearer graph-token");
    if !authorized {
        return json_response(401, &json!({"error": "unauthorized"}));
    }
    let query: BTreeMap<String, String> =
        uri.query().map(|q| form(q.as_bytes())).unwrap_or_default();
    let skip: usize = query.get("skip").and_then(|s| s.parse().ok()).unwrap_or(0);
    let size = st.graph_page_size.max(1);
    let page: Vec<Value> = if st.graph_infinite_pages {
        vec![json!({"id": format!("g-{skip}")})]
    } else {
        st.graph_groups
            .iter()
            .skip(skip)
            .take(size)
            .map(|id| json!({"id": id}))
            .collect()
    };
    let more = st.graph_infinite_pages || skip + size < st.graph_groups.len();
    let mut body = json!({ "value": page });
    if more && let Some(map) = body.as_object_mut() {
        let origin = st
            .graph_next_link_origin
            .clone()
            .unwrap_or_else(|| st.base.clone());
        map.insert(
            "@odata.nextLink".to_owned(),
            json!(format!(
                "{origin}{}?%24select=id%2CdisplayName&skip={}",
                uri.path(),
                skip + size
            )),
        );
    }
    json_response(200, &body)
}

async fn introspect(shared: &Shared, headers: &HeaderMap, body: &[u8]) -> Response {
    let fields = form(body);
    let basic = basic_credentials(headers);
    let (fault, reply) = {
        let mut st = lock(shared);
        st.introspect_calls.push(IntrospectCall {
            basic: basic.clone(),
            form: fields.clone(),
        });
        let authenticated = basic.as_ref().is_some_and(|(id, secret)| {
            *id == st.client.client_id && Some(secret) == st.client.secret.as_ref()
        });
        let reply = if authenticated {
            let found = fields
                .get("token")
                .and_then(|token| st.introspections.get(token));
            json_response(200, found.unwrap_or(&json!({"active": false})))
        } else {
            json_response(401, &json!({"error": "invalid_client"}))
        };
        (st.introspect_fault.clone(), reply)
    };
    match fault {
        Some(fault) => faulted(&fault, || reply).await,
        None => reply,
    }
}
