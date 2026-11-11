//! Upstream OAuth outbound (plan P7 Task 12): metadata discovery, client authentication and
//! `client_credentials` tokens against `FakeOAuthServer`, with the real Redis, the real flow store,
//! the real token lock and the real organization sealer.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use futures_util::future::join_all;
use jiff::Timestamp;
use litellm_app::UlidGen;
use litellm_app::secrets::OrgSealer;
use litellm_domain::ids::OrgId;
use litellm_domain::mcp::auth::{ClientAuthMethod, UpstreamAuth};
use litellm_domain::mcp::server::{
    ApprovalStatus, McpServerDef, NetworkExposure, ProtocolPin, UpstreamTransport, Visibility,
};
use litellm_infra_http::{Egress, HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_mcp::oauth::{
    Assertion, ClientAuthError, ClientCreds, Corroboration, DiscoveryError, OAuthHttp,
    OAuthHttpError, OAuthLimits, Purpose, TokenConfig, TokenError, TokenForm, TokenSource, apply,
    discover, protected_resource_servers,
};
use litellm_infra_redis::{KeySpace, RedisClient, RedisFlowStore, RedisTokenLock};
use litellm_infra_secrets::KeyRing;
use litellm_ports::clock::Clock;
use litellm_ports::mcp::{LockHolder, TokenLock, TokenLockError};
use litellm_ports::secrets::{
    EnvelopeError, KekId, KekState, OrgDekError, OrgDekRepo, RewrapPhase, SealedDek, StoredOrgDek,
};
use litellm_test_suite::keycloak::{KeycloakAdmin, OidcClientSpec};
use litellm_test_suite::oauth_fixture::{FakeOAuthConfig, FakeOAuthServer};
use litellm_test_suite::redis::TestRedis;
use litellm_test_suite::spans::set_thread_default;
use litellm_util::jws::{Jws, KeySet, SigningKey, unverified_payload};
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use rsa::traits::PublicKeyParts;
use serde_json::json;
use sha2::{Digest, Sha256};
use tracing_subscriber::fmt::MakeWriter;
use ulid::Ulid;
use url::Url;

use crate::app::router::fixture::World;
use crate::infra_redis::limiter::connect;

const CLIENT_ID: &str = "gateway-client";
const CLIENT_SECRET: &str = "s3cret/with+specials";
const FIRST_TOKEN: &str = "fake-access-token-1";

fn loopback() -> UrlPolicy {
    UrlPolicy::with_allowed(vec!["127.0.0.0/8".parse().unwrap()])
}

fn http_with(policy: UrlPolicy, timeout: Duration) -> OAuthHttp {
    OAuthHttp::new(
        HttpClients::new(HttpConfig::default()).unwrap(),
        policy,
        Egress::Configured,
        OAuthLimits {
            timeout,
            connect_timeout: Duration::from_secs(2),
            max_body_bytes: 64 << 10,
        },
    )
}

fn http(policy: UrlPolicy) -> OAuthHttp {
    http_with(policy, Duration::from_secs(3))
}

fn token_config() -> TokenConfig {
    TokenConfig {
        refresh_lead: Duration::from_secs(60),
        min_ttl: Duration::from_secs(10),
        default_ttl: Duration::from_secs(300),
        lock_ttl: Duration::from_secs(5),
        lock_poll: Duration::from_millis(20),
        capacity: 64,
    }
}

fn apply_test(
    method: ClientAuthMethod,
    creds: &ClientCreds,
    form: &mut TokenForm,
) -> Result<http::HeaderMap, ClientAuthError> {
    let audience = Url::parse("https://idp.example/token").unwrap();
    let assertion = Assertion {
        audience: &audience,
        now: Timestamp::from_second(1_800_000_000).unwrap(),
        jti: "jti-1",
    };
    apply(method, creds, &assertion, form)
}

fn creds() -> ClientCreds {
    ClientCreds::new(CLIENT_ID.to_owned(), Some(SecretValue::new(CLIENT_SECRET)))
}

fn server(
    owner_org: Option<OrgId>,
    name: &str,
    token_url: &Url,
    method: ClientAuthMethod,
) -> McpServerDef {
    McpServerDef {
        owner_org,
        name: name.to_owned(),
        alias: None,
        short_prefix: None,
        transport: UpstreamTransport::Http,
        url: Some(Url::parse("https://mcp.example.com/mcp").unwrap()),
        protocol: ProtocolPin::Auto,
        stdio_spec: None,
        openapi_spec: None,
        auth: UpstreamAuth::Oauth2ClientCredentials {
            token_url: token_url.clone(),
            scopes: vec!["mcp.read".to_owned()],
            audience: None,
            resource: None,
            token_endpoint_auth: method,
        },
        static_headers: BTreeMap::new(),
        forward_headers: Vec::new(),
        visibility: Visibility::AllKeys,
        network_exposure: NetworkExposure::Public,
        approval_status: ApprovalStatus::Active,
    }
}

struct ManualClock(AtomicI64);

impl ManualClock {
    fn now_real() -> ManualClock {
        ManualClock(AtomicI64::new(Timestamp::now().as_millisecond()))
    }

    fn advance(&self, by: Duration) {
        self.0
            .fetch_add(i64::try_from(by.as_millis()).unwrap(), Ordering::SeqCst);
    }
}

impl Clock for ManualClock {
    fn now(&self) -> Timestamp {
        Timestamp::from_millisecond(self.0.load(Ordering::SeqCst)).unwrap()
    }
}

#[derive(Clone, Default)]
struct MemOrgDeks(Arc<Mutex<HashMap<OrgId, StoredOrgDek>>>);

impl OrgDekRepo for MemOrgDeks {
    async fn get(&self, org: OrgId) -> Result<Option<StoredOrgDek>, OrgDekError> {
        Ok(self
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&org)
            .cloned())
    }

    async fn get_or_create<W>(
        &self,
        org: OrgId,
        _kek: &KekId,
        wrap: W,
    ) -> Result<StoredOrgDek, OrgDekError>
    where
        W: FnOnce() -> Result<SealedDek, EnvelopeError> + Send,
    {
        let mut map = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(stored) = map.get(&org) {
            return Ok(stored.clone());
        }
        let sealed = wrap()?;
        let stored = StoredOrgDek {
            kek_id: sealed.kek_id,
            wrapped_dek: sealed.wrapped_dek,
            version: 1,
        };
        map.insert(org, stored.clone());
        Ok(stored)
    }
}

type Sealer = OrgSealer<KeyRing, MemOrgDeks>;

fn kek() -> KekId {
    KekId("k1".to_owned())
}

enum Lock {
    Redis(RedisTokenLock),
    Held,
    Broken,
}

impl TokenLock for Lock {
    async fn try_acquire(
        &self,
        key: &str,
        ttl: Duration,
    ) -> Result<Option<LockHolder>, TokenLockError> {
        match self {
            Lock::Redis(lock) => lock.try_acquire(key, ttl).await,
            Lock::Held => Ok(None),
            Lock::Broken => Err(TokenLockError::Unavailable),
        }
    }

    async fn release(&self, key: &str, holder: &LockHolder) -> Result<bool, TokenLockError> {
        match self {
            Lock::Redis(lock) => lock.release(key, holder).await,
            Lock::Held | Lock::Broken => Ok(false),
        }
    }
}

type Source = TokenSource<RedisFlowStore, Sealer, Lock>;

struct Rig {
    t: TestRedis,
    client: RedisClient,
    deks: MemOrgDeks,
    material: String,
    clock: Arc<ManualClock>,
}

impl Rig {
    async fn new(case: &str) -> Rig {
        let t = TestRedis::new(case).unwrap();
        let client = connect(&t).await;
        let mut raw = [0u8; 32];
        OsRng.fill_bytes(&mut raw);
        Rig {
            t,
            client,
            deks: MemOrgDeks::default(),
            material: STANDARD.encode(raw),
            clock: Arc::new(ManualClock::now_real()),
        }
    }

    fn keys(&self) -> KeySpace {
        KeySpace::new(self.t.prefix())
    }

    fn flows(&self) -> RedisFlowStore {
        RedisFlowStore::new(self.client.clone(), self.keys())
    }

    fn lock(&self) -> RedisTokenLock {
        RedisTokenLock::new(self.client.clone(), self.keys())
    }

    async fn sealer(&self) -> Sealer {
        let mut world = World::new();
        world.kek = Some(KekState {
            active: kek(),
            target: None,
            phase: RewrapPhase::Idle,
        });
        OrgSealer::new(
            KeyRing::from_material(kek(), SecretValue::new(self.material.clone())).unwrap(),
            self.deks.clone(),
            world.publish().await,
            Duration::from_secs(60),
            16,
        )
    }

    async fn source_with(&self, http: OAuthHttp, lock: Lock) -> Source {
        TokenSource::new(
            http,
            self.flows(),
            self.sealer().await,
            lock,
            self.clock.clone(),
            Arc::new(UlidGen),
            token_config(),
        )
    }

    async fn source(&self) -> Source {
        self.source_with(http(loopback()), Lock::Redis(self.lock()))
            .await
    }

    async fn stored_keys(&self) -> Vec<String> {
        let mut conn = self.t.connection().await.unwrap();
        let mut cursor: u64 = 0;
        let mut found = Vec::new();
        loop {
            let (next, keys): (u64, Vec<String>) = redis::cmd("SCAN")
                .arg(cursor)
                .arg("MATCH")
                .arg(format!("{}*", self.t.prefix()))
                .arg("COUNT")
                .arg(1000)
                .query_async(&mut conn)
                .await
                .unwrap();
            found.extend(keys);
            if next == 0 {
                return found;
            }
            cursor = next;
        }
    }

    async fn value_of(&self, key: &str) -> Vec<u8> {
        let mut conn = self.t.connection().await.unwrap();
        redis::cmd("GET")
            .arg(key)
            .query_async(&mut conn)
            .await
            .unwrap()
    }

    async fn pttl_of(&self, key: &str) -> i64 {
        let mut conn = self.t.connection().await.unwrap();
        redis::cmd("PTTL")
            .arg(key)
            .query_async(&mut conn)
            .await
            .unwrap()
    }

    fn flow_key(&self, id: &str) -> String {
        let digest = Sha256::digest(id.as_bytes());
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        self.keys().scoped("mcp_cache", "id", &hex, &[])
    }
}

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle.as_bytes())
}

async fn fake() -> FakeOAuthServer {
    FakeOAuthServer::start(FakeOAuthConfig::default())
        .await
        .unwrap()
}

fn corroborated_by<'a>(url: &'a Url, allowed: &'a [String]) -> Corroboration<'a> {
    Corroboration {
        authorization_url: url,
        allowed_origins: allowed,
    }
}

#[tokio::test]
async fn discovered_token_endpoint_must_corroborate_issuer() {
    let fake = fake().await;
    let rig = Rig::new("oauth_corroborate").await;
    let issuer = fake.base().unwrap();
    let flows = rig.flows();
    let h = http(loopback());
    let authorization_url = fake.base().unwrap().join("authorize").unwrap();

    let honest = discover(
        &h,
        &flows,
        &issuer,
        corroborated_by(&authorization_url, &[]),
    )
    .await
    .unwrap();
    assert_eq!(honest.token_endpoint, fake.token_url().unwrap());
    assert_eq!(honest.code_challenge_methods_supported, ["S256"]);

    let elsewhere = Url::parse("https://login.partner.example/authorize").unwrap();
    assert_eq!(
        discover(&h, &flows, &issuer, corroborated_by(&elsewhere, &[]))
            .await
            .unwrap_err(),
        DiscoveryError::NotCorroborated
    );
    let allowed = [litellm_infra_http::PoolKey::origin_of(&issuer).unwrap()];
    assert!(
        discover(&h, &flows, &issuer, corroborated_by(&elsewhere, &allowed))
            .await
            .is_ok()
    );
    assert_eq!(fake.metadata_requests(), 1);
}

#[tokio::test]
async fn hostile_token_or_registration_endpoint_is_never_adopted() {
    let rig = Rig::new("oauth_hostile").await;
    for (field, value) in [
        ("token_endpoint", "http://169.254.169.254/token"),
        ("registration_endpoint", "https://evil.example/register"),
    ] {
        let fake = fake().await;
        fake.configure(|c| {
            c.metadata_overrides.insert(field.to_owned(), json!(value));
        });
        let issuer = fake.base().unwrap();
        let authorization_url = issuer.join("authorize").unwrap();
        let result = discover(
            &http(loopback()),
            &rig.flows(),
            &issuer,
            corroborated_by(&authorization_url, &[]),
        )
        .await;
        assert_eq!(
            result.unwrap_err(),
            DiscoveryError::NotCorroborated,
            "{field}"
        );
    }
}

#[tokio::test]
async fn metadata_issuer_must_equal_requested_issuer() {
    let rig = Rig::new("oauth_issuer").await;
    let fake = fake().await;
    fake.configure(|c| {
        c.metadata_overrides
            .insert("issuer".to_owned(), json!("http://evil.example"));
        c.resource_overrides
            .insert("resource".to_owned(), json!("http://evil.example/mcp"));
    });
    let issuer = fake.base().unwrap();
    let h = http(loopback());
    assert_eq!(
        discover(&h, &rig.flows(), &issuer, corroborated_by(&issuer, &[]))
            .await
            .unwrap_err(),
        DiscoveryError::IssuerMismatch
    );
    assert_eq!(
        protected_resource_servers(&h, &rig.flows(), &issuer)
            .await
            .unwrap_err(),
        DiscoveryError::IssuerMismatch
    );

    fake.configure(|c| {
        c.resource_overrides.clear();
    });
    let other = Rig::new("oauth_resource").await;
    let servers = protected_resource_servers(&h, &other.flows(), &issuer)
        .await
        .unwrap();
    assert_eq!(servers, [issuer]);
}

#[tokio::test]
async fn discovery_cache_and_negative_cache_ttls_300s_and_60s() {
    let rig = Rig::new("oauth_discovery_ttl").await;
    let fake = fake().await;
    let issuer = fake.base().unwrap();
    let h = http(loopback());
    let flows = rig.flows();
    discover(&h, &flows, &issuer, corroborated_by(&issuer, &[]))
        .await
        .unwrap();
    let pttl = rig.pttl_of(&rig.flow_key(&format!("as:{issuer}"))).await;
    assert!((295_000..=300_000).contains(&pttl), "metadata ttl {pttl}");
    discover(&h, &flows, &issuer, corroborated_by(&issuer, &[]))
        .await
        .unwrap();
    assert_eq!(fake.metadata_requests(), 1);

    let down = Rig::new("oauth_discovery_negative").await;
    let missing = FakeOAuthServer::start(FakeOAuthConfig {
        metadata_missing: true,
        ..FakeOAuthConfig::default()
    })
    .await
    .unwrap();
    let issuer = missing.base().unwrap();
    let flows = down.flows();
    let result = discover(&h, &flows, &issuer, corroborated_by(&issuer, &[])).await;
    assert_eq!(result.unwrap_err(), DiscoveryError::NotFound);
    let hits = missing.metadata_requests();
    assert!(hits >= 1);
    let pttl = down.pttl_of(&down.flow_key(&format!("as:{issuer}"))).await;
    assert!((55_000..=60_000).contains(&pttl), "negative ttl {pttl}");
    missing.configure(|c| c.metadata_missing = false);
    let again = discover(&h, &flows, &issuer, corroborated_by(&issuer, &[])).await;
    assert_eq!(again.unwrap_err(), DiscoveryError::NotFound);
    assert_eq!(missing.metadata_requests(), hits);
}

#[tokio::test]
async fn all_oauth_outbound_calls_pass_url_policy() {
    let rig = Rig::new("oauth_policy").await;
    let fake = fake().await;
    let strict = http(UrlPolicy::public_only());
    let token_url = fake.token_url().unwrap();
    let metadata_url = fake.base().unwrap();
    let form = TokenForm::new();

    let results = [
        strict
            .post_form(Purpose::Token, &token_url, Default::default(), &form)
            .await
            .map(drop),
        strict
            .post_json(
                Purpose::Registration,
                &token_url,
                Default::default(),
                &json!({}),
            )
            .await
            .map(drop),
        strict.get(Purpose::Jwks, &metadata_url).await.map(drop),
        strict
            .get(Purpose::Discovery, &metadata_url)
            .await
            .map(drop),
        strict
            .get(
                Purpose::Discovery,
                &Url::parse("http://169.254.169.254/latest/meta-data").unwrap(),
            )
            .await
            .map(drop),
    ];
    for result in results {
        assert_eq!(result.unwrap_err(), OAuthHttpError::Blocked);
    }
    assert_eq!(
        discover(
            &strict,
            &rig.flows(),
            &metadata_url,
            corroborated_by(&metadata_url, &[])
        )
        .await
        .unwrap_err(),
        DiscoveryError::Blocked
    );
    let source = rig.source_with(strict, Lock::Redis(rig.lock())).await;
    let srv = server(
        None,
        "alpha",
        &token_url,
        ClientAuthMethod::ClientSecretPost,
    );
    assert_eq!(
        source.token(&srv, &creds()).await.unwrap_err(),
        TokenError::Blocked
    );
    assert_eq!(fake.token_requests(), 0);
    assert_eq!(fake.metadata_requests(), 0);
}

#[test]
fn client_auth_methods_build_expected_requests() {
    let mut form = TokenForm::new();
    let headers = apply_test(ClientAuthMethod::ClientSecretBasic, &creds(), &mut form).unwrap();
    let presented = headers.get("authorization").unwrap().to_str().unwrap();
    let decoded = STANDARD
        .decode(presented.strip_prefix("Basic ").unwrap())
        .unwrap();
    assert_eq!(
        String::from_utf8(decoded).unwrap(),
        "gateway-client:s3cret%2Fwith%2Bspecials"
    );
    assert_eq!(form.names().count(), 0);

    let mut form = TokenForm::new();
    let headers = apply_test(ClientAuthMethod::ClientSecretPost, &creds(), &mut form).unwrap();
    assert!(headers.is_empty());
    assert_eq!(
        form.names().collect::<Vec<_>>(),
        ["client_id", "client_secret"]
    );

    let mut form = TokenForm::new();
    let headers = apply_test(ClientAuthMethod::None, &creds(), &mut form).unwrap();
    assert!(headers.is_empty());
    assert_eq!(form.names().collect::<Vec<_>>(), ["client_id"]);

    let no_secret = ClientCreds::new(CLIENT_ID.to_owned(), None);
    for method in [
        ClientAuthMethod::ClientSecretBasic,
        ClientAuthMethod::ClientSecretPost,
    ] {
        assert_eq!(
            apply_test(method, &no_secret, &mut TokenForm::new()).unwrap_err(),
            ClientAuthError::MissingSecret
        );
    }
    assert_eq!(
        apply_test(
            ClientAuthMethod::PrivateKeyJwt,
            &creds(),
            &mut TokenForm::new()
        )
        .unwrap_err(),
        ClientAuthError::MissingKey
    );
}

#[tokio::test]
async fn each_client_auth_method_authenticates_against_the_server() {
    let rig = Rig::new("oauth_methods").await;
    let public = FakeOAuthServer::start(FakeOAuthConfig {
        client_secret: None,
        ..FakeOAuthConfig::default()
    })
    .await
    .unwrap();
    let confidential = fake().await;
    let source = rig.source().await;
    let cases = [
        (&confidential, ClientAuthMethod::ClientSecretBasic, "alpha"),
        (&confidential, ClientAuthMethod::ClientSecretPost, "beta"),
        (&public, ClientAuthMethod::None, "gamma"),
    ];
    for (fake, method, name) in cases {
        let srv = server(None, name, &fake.token_url().unwrap(), method);
        let token = source.token(&srv, &creds_for(method)).await.unwrap();
        let issued = fake.token_requests();
        assert_eq!(
            token.value.expose(),
            format!("fake-access-token-{issued}"),
            "{method:?}"
        );
    }
    let basic = &confidential.requests()[0];
    assert!(
        basic
            .authorization
            .as_deref()
            .unwrap()
            .starts_with("Basic ")
    );
    assert_eq!(basic.field("client_secret"), None);
    assert_eq!(basic.field("grant_type"), Some("client_credentials"));
    assert_eq!(basic.field("scope"), Some("mcp.read"));
    let post = &confidential.requests()[1];
    assert_eq!(post.authorization, None);
    assert_eq!(post.field("client_secret"), Some(CLIENT_SECRET));
    let none = &public.requests()[0];
    assert_eq!(none.field("client_id"), Some(CLIENT_ID));
    assert_eq!(none.field("client_secret"), None);
}

fn creds_for(method: ClientAuthMethod) -> ClientCreds {
    match method {
        ClientAuthMethod::None => ClientCreds::new(CLIENT_ID.to_owned(), None),
        _ => creds(),
    }
}

#[tokio::test]
async fn client_credentials_token_is_cached_encrypted_and_refreshed_early() {
    let rig = Rig::new("oauth_org_cache").await;
    let fake = fake().await;
    let org = OrgId::new(Ulid::new());
    let srv = server(
        Some(org),
        "alpha",
        &fake.token_url().unwrap(),
        ClientAuthMethod::ClientSecretBasic,
    );
    let a = rig.source().await;

    assert_eq!(
        a.token(&srv, &creds()).await.unwrap().value.expose(),
        FIRST_TOKEN
    );
    assert_eq!(
        a.token(&srv, &creds()).await.unwrap().value.expose(),
        FIRST_TOKEN
    );
    assert_eq!(fake.token_requests(), 1);

    let keys = rig.stored_keys().await;
    assert_eq!(
        keys.len(),
        1,
        "only the sealed token, the lock is released: {keys:?}"
    );
    let blob = rig.value_of(&keys[0]).await;
    assert!(!contains(&blob, FIRST_TOKEN));
    assert!(!contains(&blob, "mcp.read"));
    let pttl = rig.pttl_of(&keys[0]).await;
    assert!(
        (3_535_000..=3_540_000).contains(&pttl),
        "ttl is expiry minus the refresh lead: {pttl}"
    );

    let b = rig.source().await;
    assert_eq!(
        b.token(&srv, &creds()).await.unwrap().value.expose(),
        FIRST_TOKEN
    );
    assert_eq!(
        fake.token_requests(),
        1,
        "a second instance reads the sealed copy"
    );

    rig.clock.advance(Duration::from_secs(3541));
    assert_eq!(
        a.token(&srv, &creds()).await.unwrap().value.expose(),
        "fake-access-token-2"
    );
    assert_eq!(fake.token_requests(), 2);
    assert_eq!(
        b.token(&srv, &creds()).await.unwrap().value.expose(),
        "fake-access-token-2"
    );
    assert_eq!(fake.token_requests(), 2);
}

#[tokio::test]
async fn global_server_tokens_never_reach_redis() {
    let rig = Rig::new("oauth_global_cache").await;
    let fake = fake().await;
    let srv = server(
        None,
        "alpha",
        &fake.token_url().unwrap(),
        ClientAuthMethod::ClientSecretBasic,
    );
    let source = rig.source().await;
    assert_eq!(
        source.token(&srv, &creds()).await.unwrap().value.expose(),
        FIRST_TOKEN
    );
    assert_eq!(
        source.token(&srv, &creds()).await.unwrap().value.expose(),
        FIRST_TOKEN
    );
    assert_eq!(fake.token_requests(), 1);
    assert!(rig.stored_keys().await.is_empty());

    let other = rig.source().await;
    assert_eq!(
        other.token(&srv, &creds()).await.unwrap().value.expose(),
        "fake-access-token-2"
    );
    assert_eq!(fake.token_requests(), 2);
}

#[tokio::test]
async fn organizations_never_share_a_cached_token() {
    let rig = Rig::new("oauth_org_isolation").await;
    let fake = fake().await;
    let source = rig.source().await;
    let make = |org: OrgId| {
        server(
            Some(org),
            "alpha",
            &fake.token_url().unwrap(),
            ClientAuthMethod::ClientSecretBasic,
        )
    };
    let (org_a, org_b) = (OrgId::new(Ulid::new()), OrgId::new(Ulid::new()));
    let a = source.token(&make(org_a), &creds()).await.unwrap();
    let b = source.token(&make(org_b), &creds()).await.unwrap();
    assert_ne!(a.value.expose(), b.value.expose());
    assert_eq!(fake.token_requests(), 2);
    assert_eq!(rig.stored_keys().await.len(), 2);
}

#[tokio::test]
async fn unreadable_cached_token_is_replaced_not_served() {
    let rig = Rig::new("oauth_corrupt").await;
    let fake = fake().await;
    let srv = server(
        Some(OrgId::new(Ulid::new())),
        "alpha",
        &fake.token_url().unwrap(),
        ClientAuthMethod::ClientSecretBasic,
    );
    rig.source().await.token(&srv, &creds()).await.unwrap();
    let key = rig.stored_keys().await.remove(0);
    let mut conn = rig.t.connection().await.unwrap();
    let () = redis::cmd("SET")
        .arg(&key)
        .arg(b"\x00\x00\x00\x08garbage-bytes".as_slice())
        .arg("PX")
        .arg(60_000)
        .query_async(&mut conn)
        .await
        .unwrap();
    let token = rig.source().await.token(&srv, &creds()).await.unwrap();
    assert_eq!(token.value.expose(), "fake-access-token-2");
    assert_eq!(fake.token_requests(), 2);
}

#[tokio::test]
async fn concurrent_refresh_is_single_flight() {
    let rig = Rig::new("oauth_single_flight").await;
    let fake = FakeOAuthServer::start(FakeOAuthConfig {
        token_delay: Duration::from_millis(200),
        ..FakeOAuthConfig::default()
    })
    .await
    .unwrap();
    let srv = server(
        None,
        "alpha",
        &fake.token_url().unwrap(),
        ClientAuthMethod::ClientSecretBasic,
    );
    let source = Arc::new(rig.source().await);
    let tokens = join_all((0..32).map(|_| {
        let source = Arc::clone(&source);
        let srv = srv.clone();
        tokio::spawn(async move { source.token(&srv, &creds()).await.unwrap() })
    }))
    .await;
    assert_eq!(fake.token_requests(), 1);
    assert!(
        tokens
            .into_iter()
            .all(|t| t.unwrap().value.expose() == FIRST_TOKEN)
    );
}

#[tokio::test]
async fn instances_refresh_one_at_a_time_and_share_organization_tokens() {
    let rig = Rig::new("oauth_instances").await;
    let fake = FakeOAuthServer::start(FakeOAuthConfig {
        token_delay: Duration::from_millis(300),
        ..FakeOAuthConfig::default()
    })
    .await
    .unwrap();
    let url = fake.token_url().unwrap();
    let (a, b) = (rig.source().await, rig.source().await);

    let global = server(None, "global", &url, ClientAuthMethod::ClientSecretBasic);
    let c = creds();
    let (ta, tb) = tokio::join!(a.token(&global, &c), b.token(&global, &c));
    let mut issued = [
        ta.unwrap().value.expose().to_owned(),
        tb.unwrap().value.expose().to_owned(),
    ];
    issued.sort();
    assert_eq!(issued, ["fake-access-token-1", "fake-access-token-2"]);
    assert_eq!(fake.token_requests(), 2);
    assert_eq!(fake.max_concurrent_token_requests(), 1);

    let org = server(
        Some(OrgId::new(Ulid::new())),
        "org",
        &url,
        ClientAuthMethod::ClientSecretBasic,
    );
    let (ta, tb) = tokio::join!(a.token(&org, &c), b.token(&org, &c));
    assert_eq!(ta.unwrap().value.expose(), tb.unwrap().value.expose());
    assert_eq!(fake.token_requests(), 3);
    assert_eq!(fake.max_concurrent_token_requests(), 1);
}

#[tokio::test]
async fn lock_failures_fail_closed_and_a_failed_refresh_frees_the_lock() {
    let rig = Rig::new("oauth_lock_failures").await;
    let fake = fake().await;
    let srv = server(
        None,
        "alpha",
        &fake.token_url().unwrap(),
        ClientAuthMethod::ClientSecretBasic,
    );
    let held = rig
        .source_with(
            http_with(loopback(), Duration::from_millis(300)),
            Lock::Held,
        )
        .await;
    assert_eq!(
        held.token(&srv, &creds()).await.unwrap_err(),
        TokenError::Busy
    );
    let broken = rig.source_with(http(loopback()), Lock::Broken).await;
    assert_eq!(
        broken.token(&srv, &creds()).await.unwrap_err(),
        TokenError::StoreUnavailable
    );
    assert_eq!(fake.token_requests(), 0);

    let source = rig.source().await;
    fake.configure(|c| c.token_error = Some("temporarily_unavailable".to_owned()));
    assert!(source.token(&srv, &creds()).await.is_err());
    fake.configure(|c| c.token_error = None);
    let started = std::time::Instant::now();
    assert_eq!(
        source.token(&srv, &creds()).await.unwrap().value.expose(),
        "fake-access-token-1"
    );
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "the failed refresh left the lock held"
    );
}

#[tokio::test]
async fn lock_release_checks_holder_token() {
    let rig = Rig::new("oauth_lock_holder").await;
    let lock = rig.lock();
    let first = lock
        .try_acquire("name", Duration::from_millis(300))
        .await
        .unwrap()
        .unwrap();
    assert!(
        lock.try_acquire("name", Duration::from_secs(5))
            .await
            .unwrap()
            .is_none()
    );
    assert!(
        lock.try_acquire("other", Duration::from_secs(5))
            .await
            .unwrap()
            .is_some()
    );

    tokio::time::sleep(Duration::from_millis(400)).await;
    let second = lock
        .try_acquire("name", Duration::from_secs(5))
        .await
        .unwrap()
        .unwrap();
    assert_ne!(first, second);
    assert!(!lock.release("name", &first).await.unwrap());
    assert!(
        lock.try_acquire("name", Duration::from_secs(5))
            .await
            .unwrap()
            .is_none()
    );
    assert!(lock.release("name", &second).await.unwrap());
    assert!(
        lock.try_acquire("name", Duration::from_secs(5))
            .await
            .unwrap()
            .is_some()
    );
}

#[tokio::test]
async fn token_response_failing_validation_is_not_stored() {
    let fake = fake().await;
    let org_server = server(
        Some(OrgId::new(Ulid::new())),
        "alpha",
        &fake.token_url().unwrap(),
        ClientAuthMethod::ClientSecretBasic,
    );
    let rig = Rig::new("oauth_validation").await;
    let source = rig.source().await;
    let broken: [(&str, Box<dyn Fn(&mut FakeOAuthConfig)>); 6] = [
        (
            "token_type",
            Box::new(|c: &mut FakeOAuthConfig| c.token_type = "mac".to_owned()),
        ),
        (
            "empty token",
            Box::new(|c: &mut FakeOAuthConfig| c.access_token = Some(String::new())),
        ),
        (
            "token with space",
            Box::new(|c: &mut FakeOAuthConfig| c.access_token = Some("a b".to_owned())),
        ),
        (
            "expires_in text",
            Box::new(|c: &mut FakeOAuthConfig| c.expires_in = json!("soon")),
        ),
        (
            "expires_in zero",
            Box::new(|c: &mut FakeOAuthConfig| c.expires_in = json!(0)),
        ),
        (
            "expires_in negative",
            Box::new(|c: &mut FakeOAuthConfig| c.expires_in = json!(-5)),
        ),
    ];
    for (label, change) in broken {
        fake.configure(|c| *c = FakeOAuthConfig::default());
        fake.configure(change);
        let before = fake.token_requests();
        assert_eq!(
            source.token(&org_server, &creds()).await.unwrap_err(),
            TokenError::InvalidResponse,
            "{label}"
        );
        assert_eq!(fake.token_requests(), before + 1, "{label}");
        assert!(rig.stored_keys().await.is_empty(), "{label}");
    }
    fake.configure(|c| *c = FakeOAuthConfig::default());
    let ok = source.token(&org_server, &creds()).await.unwrap();
    assert!(!ok.value.expose().is_empty());
}

#[tokio::test]
async fn refusals_are_classified_without_echoing_the_server() {
    let fake = fake().await;
    let rig = Rig::new("oauth_refusals").await;
    let source = rig.source().await;
    let srv = server(
        None,
        "alpha",
        &fake.token_url().unwrap(),
        ClientAuthMethod::ClientSecretBasic,
    );
    fake.configure(|c| c.token_error = Some("invalid_grant".to_owned()));
    assert_eq!(
        source.token(&srv, &creds()).await.unwrap_err(),
        TokenError::Rejected {
            error: Some("invalid_grant".to_owned())
        }
    );
    fake.configure(|c| c.token_error = Some("<script> leak\nthis".to_owned()));
    assert_eq!(
        source.token(&srv, &creds()).await.unwrap_err(),
        TokenError::Rejected { error: None }
    );
    fake.configure(|c| c.token_error = Some("a".repeat(100)));
    assert_eq!(
        source.token(&srv, &creds()).await.unwrap_err(),
        TokenError::Rejected { error: None }
    );
    fake.configure(|c| c.token_error = None);
    let wrong = ClientCreds::new(CLIENT_ID.to_owned(), Some(SecretValue::new("wrong")));
    assert_eq!(
        source.token(&srv, &wrong).await.unwrap_err(),
        TokenError::Rejected {
            error: Some("invalid_client".to_owned())
        }
    );
    let mut not_cc = server(
        None,
        "plain",
        &fake.token_url().unwrap(),
        ClientAuthMethod::None,
    );
    not_cc.auth = UpstreamAuth::None;
    assert_eq!(
        source.token(&not_cc, &creds()).await.unwrap_err(),
        TokenError::NotClientCredentials
    );
}

#[derive(Clone, Default)]
struct LogBuf(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for LogBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for LogBuf {
    type Writer = LogBuf;

    fn make_writer(&'a self) -> LogBuf {
        self.clone()
    }
}

#[tokio::test]
async fn debug_and_logs_carry_no_token_material() {
    let logs = LogBuf::default();
    let _guard = set_thread_default(
        tracing_subscriber::fmt()
            .with_writer(logs.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::TRACE)
            .finish(),
    );
    let rig = Rig::new("oauth_no_material").await;
    let fake = fake().await;
    let srv = server(
        Some(OrgId::new(Ulid::new())),
        "alpha",
        &fake.token_url().unwrap(),
        ClientAuthMethod::ClientSecretPost,
    );
    let source = rig.source().await;
    let token = source.token(&srv, &creds()).await.unwrap();
    fake.configure(|c| c.token_error = Some("invalid_grant".to_owned()));
    rig.clock.advance(Duration::from_secs(4000));
    let failure = source.token(&srv, &creds()).await.unwrap_err();

    let mut form = TokenForm::new();
    apply_test(ClientAuthMethod::ClientSecretPost, &creds(), &mut form).unwrap();
    let rendered = [
        format!("{token:?}"),
        format!("{failure:?} {failure}"),
        format!("{form:?}"),
        format!("{:?}", creds()),
        format!("{:?}", LockHolder::new("holder-token-xyz".to_owned())),
        logs.0
            .lock()
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default(),
    ]
    .join("\n");
    for secret in [FIRST_TOKEN, CLIENT_SECRET, "holder-token-xyz"] {
        assert!(!rendered.contains(secret), "{secret} leaked");
    }
}

#[tokio::test]
async fn keycloak_client_credentials_roundtrip() {
    let Some(admin) = KeycloakAdmin::connect("oauth_keycloak_client_credentials").unwrap() else {
        return;
    };
    let rig = Rig::new("oauth_keycloak").await;
    let realm = admin.create_realm().await.unwrap();
    let client = realm
        .oidc_client(OidcClientSpec {
            client_id: "mcp-upstream".to_owned(),
            redirect_uri: Url::parse("http://127.0.0.1/callback").unwrap(),
            confidential: true,
            require_pkce: false,
        })
        .await
        .unwrap();
    let h = http(loopback());
    let metadata = discover(
        &h,
        &rig.flows(),
        &realm.issuer,
        corroborated_by(&realm.issuer, &[]),
    )
    .await
    .unwrap();
    let srv = server(
        None,
        "keycloak",
        &metadata.token_endpoint,
        ClientAuthMethod::ClientSecretBasic,
    );
    let creds = ClientCreds::new(client.client_id.clone(), client.secret.clone());
    let source = rig.source().await;
    let first = source.token(&srv, &creds).await.unwrap();
    assert!(!first.value.expose().is_empty());
    let again = source.token(&srv, &creds).await.unwrap();
    assert_eq!(first.value.expose(), again.value.expose());
    realm.delete().await.unwrap();
}

#[tokio::test]
async fn token_is_never_served_past_its_expiry() {
    let rig = Rig::new("oauth_short_lived").await;
    let fake = FakeOAuthServer::start(FakeOAuthConfig {
        expires_in: json!(5),
        ..FakeOAuthConfig::default()
    })
    .await
    .unwrap();
    let srv = server(
        None,
        "alpha",
        &fake.token_url().unwrap(),
        ClientAuthMethod::ClientSecretBasic,
    );
    let source = rig.source().await;
    assert_eq!(
        source.token(&srv, &creds()).await.unwrap().value.expose(),
        FIRST_TOKEN
    );
    rig.clock.advance(Duration::from_secs(6));
    assert_eq!(
        source.token(&srv, &creds()).await.unwrap().value.expose(),
        "fake-access-token-2"
    );
    fake.configure(|c| c.expires_in = json!(1));
    let mut one_second = srv.clone();
    one_second.name = "one-second".to_owned();
    assert!(source.token(&one_second, &creds()).await.is_ok());
}

#[tokio::test]
async fn cache_is_keyed_by_client_and_request_parameters() {
    let rig = Rig::new("oauth_cache_key").await;
    let fake = fake().await;
    let source = rig.source().await;
    let url = fake.token_url().unwrap();
    let base = server(None, "alpha", &url, ClientAuthMethod::ClientSecretBasic);
    source.token(&base, &creds()).await.unwrap();
    assert_eq!(fake.token_requests(), 1);

    let with = |change: &dyn Fn(&mut McpServerDef)| {
        let mut varied = base.clone();
        change(&mut varied);
        varied
    };
    let oauth =
        |def: &mut McpServerDef,
         change: &dyn Fn(&mut Vec<String>, &mut Option<String>, &mut Option<String>)| {
            if let UpstreamAuth::Oauth2ClientCredentials {
                scopes,
                audience,
                resource,
                ..
            } = &mut def.auth
            {
                change(scopes, audience, resource);
            }
        };
    let variants = [
        with(&|d| d.name = "beta".to_owned()),
        with(&|d| d.owner_org = Some(OrgId::new(Ulid::new()))),
        with(&|d| oauth(d, &|scopes, _, _| scopes.push("mcp.write".to_owned()))),
        with(&|d| {
            oauth(d, &|_, audience, _| {
                *audience = Some("api://other".to_owned())
            })
        }),
        with(&|d| {
            oauth(d, &|_, _, resource| {
                *resource = Some("https://other.example".to_owned())
            })
        }),
        with(&|d| {
            d.auth = UpstreamAuth::Oauth2ClientCredentials {
                token_url: url.clone(),
                scopes: vec!["mcp.read".to_owned()],
                audience: None,
                resource: None,
                token_endpoint_auth: ClientAuthMethod::ClientSecretPost,
            }
        }),
    ];
    for (index, variant) in variants.iter().enumerate() {
        source.token(variant, &creds()).await.unwrap();
        assert_eq!(
            fake.token_requests(),
            index + 2,
            "variant {index} shared a cached token"
        );
    }

    let other_client = ClientCreds::new(
        "another-client".to_owned(),
        Some(SecretValue::new(CLIENT_SECRET)),
    );
    assert_eq!(
        source.token(&base, &other_client).await.unwrap_err(),
        TokenError::Rejected {
            error: Some("invalid_client".to_owned())
        }
    );
}

#[tokio::test]
async fn sealed_token_cannot_be_replayed_under_another_cache_key() {
    let rig = Rig::new("oauth_aad").await;
    let fake = fake().await;
    let org = Some(OrgId::new(Ulid::new()));
    let url = fake.token_url().unwrap();
    let alpha = server(org, "alpha", &url, ClientAuthMethod::ClientSecretBasic);
    let beta = server(org, "beta", &url, ClientAuthMethod::ClientSecretBasic);
    let writer = rig.source().await;
    writer.token(&alpha, &creds()).await.unwrap();
    writer.token(&beta, &creds()).await.unwrap();
    let keys = rig.stored_keys().await;
    assert_eq!(keys.len(), 2);
    let (first, second) = (rig.value_of(&keys[0]).await, rig.value_of(&keys[1]).await);
    let mut conn = rig.t.connection().await.unwrap();
    for (key, value) in [(&keys[0], &second), (&keys[1], &first)] {
        let () = redis::cmd("SET")
            .arg(key)
            .arg(value.as_slice())
            .arg("PX")
            .arg(60_000)
            .query_async(&mut conn)
            .await
            .unwrap();
    }
    let reader = rig.source().await;
    let a = reader.token(&alpha, &creds()).await.unwrap();
    let b = reader.token(&beta, &creds()).await.unwrap();
    let issued = ["fake-access-token-1", "fake-access-token-2"];
    assert!(
        !issued.contains(&a.value.expose()) && !issued.contains(&b.value.expose()),
        "a swapped blob was opened"
    );
    assert_eq!(fake.token_requests(), 4);
}

#[tokio::test]
async fn oversized_or_slow_token_responses_are_refused_and_not_stored() {
    let rig = Rig::new("oauth_limits").await;
    let fake = FakeOAuthServer::start(FakeOAuthConfig {
        access_token: Some("a".repeat(70_000)),
        ..FakeOAuthConfig::default()
    })
    .await
    .unwrap();
    let srv = server(
        Some(OrgId::new(Ulid::new())),
        "alpha",
        &fake.token_url().unwrap(),
        ClientAuthMethod::ClientSecretBasic,
    );
    let source = rig.source().await;
    assert_eq!(
        source.token(&srv, &creds()).await.unwrap_err(),
        TokenError::Unavailable
    );
    assert!(rig.stored_keys().await.is_empty());

    fake.configure(|c| {
        c.access_token = None;
        c.token_delay = Duration::from_secs(2);
    });
    let impatient = rig
        .source_with(
            http_with(loopback(), Duration::from_millis(400)),
            Lock::Redis(rig.lock()),
        )
        .await;
    assert_eq!(
        impatient.token(&srv, &creds()).await.unwrap_err(),
        TokenError::Timeout
    );
    assert!(rig.stored_keys().await.is_empty());
}

fn b64(bytes: &[u8]) -> String {
    URL_SAFE_NO_PAD.encode(bytes)
}

fn key_families() -> Vec<(&'static str, Arc<SigningKey>)> {
    vec![
        (
            "EdDSA",
            Arc::new(SigningKey::Ed25519(ed25519_dalek::SigningKey::from_bytes(
                &[7; 32],
            ))),
        ),
        (
            "ES256",
            Arc::new(SigningKey::P256(
                p256::ecdsa::SigningKey::from_bytes(&[9; 32].into()).unwrap(),
            )),
        ),
        (
            "RS256",
            Arc::new(SigningKey::Rsa(
                rsa::RsaPrivateKey::new(&mut OsRng, 2048).unwrap(),
            )),
        ),
    ]
}

fn jwks_of(key: &SigningKey, kid: &str) -> String {
    let jwk = match key {
        SigningKey::Ed25519(k) => json!({
            "kty": "OKP", "crv": "Ed25519", "kid": kid,
            "x": b64(k.verifying_key().as_bytes()),
        }),
        SigningKey::P256(k) => {
            let point = k.verifying_key().to_encoded_point(false);
            json!({
                "kty": "EC", "crv": "P-256", "kid": kid,
                "x": b64(point.x().unwrap()), "y": b64(point.y().unwrap()),
            })
        }
        SigningKey::Rsa(k) => json!({
            "kty": "RSA", "kid": kid,
            "n": b64(&k.n().to_bytes_be()), "e": b64(&k.e().to_bytes_be()),
        }),
    };
    json!({ "keys": [jwk] }).to_string()
}

async fn jwt_fake(jwks: String) -> FakeOAuthServer {
    FakeOAuthServer::start(FakeOAuthConfig {
        client_secret: None,
        client_jwks: Some(jwks),
        ..FakeOAuthConfig::default()
    })
    .await
    .unwrap()
}

#[tokio::test]
async fn private_key_jwt_assertion_has_required_claims_and_verifies_for_every_key_family() {
    for (alg, key) in key_families() {
        let jwks = jwks_of(&key, "key-1");
        let fake = jwt_fake(jwks.clone()).await;
        let rig = Rig::new("oauth_pkjwt_claims").await;
        let srv = server(
            None,
            "alpha",
            &fake.token_url().unwrap(),
            ClientAuthMethod::PrivateKeyJwt,
        );
        let creds =
            ClientCreds::with_signing_key(CLIENT_ID.to_owned(), key, Some("key-1".to_owned()));
        let issued_at = rig.clock.now().as_second();
        rig.source().await.token(&srv, &creds).await.unwrap();

        let sent = &fake.requests()[0];
        assert_eq!(
            sent.field("client_assertion_type"),
            Some("urn:ietf:params:oauth:client-assertion-type:jwt-bearer")
        );
        assert_eq!(sent.field("client_secret"), None, "{alg}");
        assert_eq!(sent.authorization, None, "{alg}");
        let assertion = sent.field("client_assertion").unwrap();
        let jws = Jws::parse(assertion).unwrap();
        let claims = unverified_payload(assertion).unwrap();
        let text = |name: &str| claims.get(name).and_then(|v| v.as_str()).map(str::to_owned);
        let verified = jws.verify(&KeySet::parse(jwks.as_bytes()).unwrap()).is_ok();
        let wrong: Vec<&str> = [
            ("alg", jws.alg.name() == alg),
            ("kid", jws.kid.as_deref() == Some("key-1")),
            ("signature", verified),
            ("iss", text("iss").as_deref() == Some(CLIENT_ID)),
            ("sub", text("sub").as_deref() == Some(CLIENT_ID)),
            (
                "aud",
                text("aud") == Some(fake.token_url().unwrap().to_string()),
            ),
            ("jti", text("jti").is_some_and(|jti| !jti.is_empty())),
            ("iat", claims["iat"].as_i64() == Some(issued_at)),
            ("exp", claims["exp"].as_i64() == Some(issued_at + 60)),
        ]
        .into_iter()
        .filter(|(_, ok)| !ok)
        .map(|(name, _)| name)
        .collect();
        assert!(wrong.is_empty(), "{alg}: {wrong:?}");
    }
}

#[tokio::test]
async fn private_key_jwt_jti_is_unique_per_request() {
    let (_, key) = key_families().remove(0);
    let fake = jwt_fake(jwks_of(&key, "key-1")).await;
    let rig = Rig::new("oauth_pkjwt_jti").await;
    let srv = server(
        None,
        "alpha",
        &fake.token_url().unwrap(),
        ClientAuthMethod::PrivateKeyJwt,
    );
    let creds = ClientCreds::with_signing_key(CLIENT_ID.to_owned(), key, None);
    let source = rig.source().await;
    source.token(&srv, &creds).await.unwrap();
    rig.clock.advance(Duration::from_secs(3541));
    source.token(&srv, &creds).await.unwrap();

    let jtis: Vec<_> = fake
        .requests()
        .iter()
        .map(|r| {
            unverified_payload(r.field("client_assertion").unwrap()).unwrap()["jti"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    assert_eq!(jtis.len(), 2);
    assert_ne!(jtis[0], jtis[1]);
}

#[tokio::test]
async fn private_key_jwt_without_or_with_a_foreign_key_is_refused() {
    let mut families = key_families();
    let (_, trusted) = families.remove(0);
    let (_, foreign) = families.remove(0);
    let fake = jwt_fake(jwks_of(&trusted, "key-1")).await;
    let rig = Rig::new("oauth_pkjwt_refused").await;
    let srv = server(
        None,
        "alpha",
        &fake.token_url().unwrap(),
        ClientAuthMethod::PrivateKeyJwt,
    );
    let source = rig.source().await;
    assert_eq!(
        source.token(&srv, &creds()).await.unwrap_err(),
        TokenError::ClientAuth(ClientAuthError::MissingKey)
    );
    assert_eq!(fake.token_requests(), 0);
    let forged = ClientCreds::with_signing_key(CLIENT_ID.to_owned(), foreign, None);
    assert_eq!(
        source.token(&srv, &forged).await.unwrap_err(),
        TokenError::Rejected {
            error: Some("invalid_client".to_owned())
        }
    );
}

#[tokio::test]
async fn private_key_never_in_logs_spans_or_debug() {
    use ed25519_dalek::pkcs8::EncodePrivateKey;
    use rsa::pkcs8::LineEnding;

    let logs = LogBuf::default();
    let _guard = set_thread_default(
        tracing_subscriber::fmt()
            .with_writer(logs.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::TRACE)
            .finish(),
    );
    let seed = ed25519_dalek::SigningKey::from_bytes(&[11; 32]);
    let pem = seed.to_pkcs8_pem(LineEnding::LF).unwrap();
    let pem_body = pem.lines().nth(1).unwrap().to_owned();
    let key = Arc::new(SigningKey::from_pem(&pem).unwrap());
    let fake = jwt_fake(jwks_of(&key, "key-1")).await;
    let rig = Rig::new("oauth_pkjwt_no_material").await;
    let srv = server(
        Some(OrgId::new(Ulid::new())),
        "alpha",
        &fake.token_url().unwrap(),
        ClientAuthMethod::PrivateKeyJwt,
    );
    let creds = ClientCreds::with_signing_key(
        CLIENT_ID.to_owned(),
        Arc::clone(&key),
        Some("key-1".to_owned()),
    );
    let source = rig.source().await;
    source.token(&srv, &creds).await.unwrap();
    fake.configure(|c| c.token_error = Some("invalid_grant".to_owned()));
    rig.clock.advance(Duration::from_secs(4000));
    let failure = source.token(&srv, &creds).await.unwrap_err();

    let assertion = fake.requests()[0]
        .field("client_assertion")
        .unwrap()
        .to_owned();
    let rendered = [
        format!("{creds:?}"),
        format!("{key:?}"),
        format!("{failure:?} {failure}"),
        logs.0
            .lock()
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default(),
    ]
    .join("\n");
    for secret in [pem_body.as_str(), assertion.as_str(), FIRST_TOKEN] {
        assert!(!rendered.contains(secret), "{secret} leaked");
    }
}
