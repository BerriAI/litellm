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
use litellm_app::secrets::OrgSealer;
use litellm_app::{OsSecretRng, UlidGen};
use litellm_domain::ids::{McpServerId, OrgId, UserId};
use litellm_domain::mcp::auth::{
    BindingMode, CallerField, ClientAuthMethod, DcrMode, DiscoveryMode, ExchangeProfile,
    IdentityBinding, ResourceClient, SubjectSource, TokenRule, UpstreamAuth,
};
use litellm_domain::mcp::name::Prefix;
use litellm_domain::mcp::server::{
    ApprovalStatus, McpServerDef, NetworkExposure, ProtocolPin, UpstreamTransport, Visibility,
};
use litellm_infra_http::{Egress, HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_mcp::oauth::{
    Assertion, AuthCodeConfig, AuthorizationCodeClient, ClientAuthError, ClientCreds,
    Corroboration, DiscoveryError, ExchangeError, GatewayUser, IdJagClient, InsufficientScope,
    OAuthHttp, OAuthHttpError, OAuthLimits, Purpose, Sources, SubjectExchangeError, TokenConfig,
    TokenError, TokenExchangeClient, TokenForm, TokenSource, UpstreamOAuth, UserToken, apply,
    discover, protected_resource_servers, user_token_flow_id,
};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::mcp::McpRepo;
use litellm_infra_postgres::mcp_credentials::PgUpstreamCredentials;
use litellm_infra_postgres::org_dek::PgOrgDeks;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_redis::{KeySpace, RedisClient, RedisFlowStore, RedisTokenLock};
use litellm_infra_secrets::KeyRing;
use litellm_ports::clock::Clock;
use litellm_ports::mcp::{
    LockHolder, NewUserCredential, StoredUserCredential, SubjectToken, TOKEN_TYPE_ID_TOKEN,
    TokenLock, TokenLockError, UpstreamCredentialStore, UserCredentialKind,
};
use litellm_ports::secrets::{
    EnvelopeError, KekId, KekState, KekStore, OrgDekError, OrgDekRepo, RewrapPhase, SealedDek,
    StoredOrgDek,
};
use litellm_ports::tenancy::{AuditActorKind, AuditEntry};
use litellm_test_suite::browser::Browser;
use litellm_test_suite::keycloak::{KeycloakAdmin, OidcClientSpec, UserSpec};
use litellm_test_suite::live;
use litellm_test_suite::oauth_fixture::{FakeIdTokenVerifier, FakeOAuthConfig, FakeOAuthServer};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::redis::TestRedis;
use litellm_test_suite::spans::set_thread_default;
use litellm_util::jws::{Jws, KeySet, SigningKey, unverified_payload};
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use rsa::traits::PublicKeyParts;
use serde_json::json;
use sha2::{Digest, Sha256};
use sqlx::PgPool;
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
    Free,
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
            Lock::Free => Ok(Some(LockHolder::new("free".to_owned()))),
            Lock::Held => Ok(None),
            Lock::Broken => Err(TokenLockError::Unavailable),
        }
    }

    async fn release(&self, key: &str, holder: &LockHolder) -> Result<bool, TokenLockError> {
        match self {
            Lock::Redis(lock) => lock.release(key, holder).await,
            Lock::Free => Ok(true),
            Lock::Held | Lock::Broken => Ok(false),
        }
    }
}

type Source = TokenSource<RedisFlowStore, Sealer, Lock>;
type ConfigChange = Box<dyn Fn(&mut FakeOAuthConfig)>;
type ScopeChange = dyn Fn(&mut Vec<String>, &mut Option<String>, &mut Option<String>);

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
    let broken: [(&str, ConfigChange); 6] = [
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
    let Some(admin) = KeycloakAdmin::connect(&litellm_test_suite::test_id!()).unwrap() else {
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
    let oauth = |def: &mut McpServerDef, change: &ScopeChange| {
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

type PgSealer = OrgSealer<KeyRing, PgOrgDeks>;
type Store = PgUpstreamCredentials<PgSealer>;
type CodeClient = AuthorizationCodeClient<RedisFlowStore, FakeIdTokenVerifier, Store, Lock>;

const ALICE: &str = "alice@example.com";
const SECOND_TOKEN: &str = "fake-access-token-2";

fn redirect() -> Url {
    Url::parse("https://gateway.example/oauth/callback").unwrap()
}

fn code_config() -> AuthCodeConfig {
    AuthCodeConfig {
        state_ttl: Duration::from_secs(600),
        refresh_lead: Duration::from_secs(60),
        default_ttl: Duration::from_secs(300),
        lock_ttl: Duration::from_secs(5),
        lock_poll: Duration::from_millis(20),
    }
}

fn binding(mode: BindingMode) -> IdentityBinding {
    IdentityBinding {
        mode,
        ..IdentityBinding::default()
    }
}

fn rule(path: &str, expected: &str) -> TokenRule {
    TokenRule {
        path: path.to_owned(),
        expected: expected.to_owned(),
    }
}

fn param<'a>(pairs: &'a [(String, String)], name: &str) -> Option<&'a str> {
    pairs
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.as_str())
}

fn query_of(url: &Url) -> Vec<(String, String)> {
    url.query_pairs()
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect()
}

struct Target {
    id: McpServerId,
    def: McpServerDef,
    issuer: Url,
    creds: ClientCreds,
    scopes: Vec<String>,
}

impl Target {
    fn up(&self) -> UpstreamOAuth<'_> {
        UpstreamOAuth {
            id: self.id,
            server: &self.def,
            issuer: &self.issuer,
            allowed_origins: &[],
            client: &self.creds,
            client_auth: ClientAuthMethod::ClientSecretBasic,
            scopes: &self.scopes,
        }
    }

    fn elsewhere(&self) -> Target {
        Target {
            id: McpServerId::new(Ulid::new()),
            def: self.def.clone(),
            issuer: self.issuer.clone(),
            creds: self.creds.clone(),
            scopes: self.scopes.clone(),
        }
    }

    fn with_binding(&self, binding: IdentityBinding) -> Target {
        let mut def = self.def.clone();
        if let UpstreamAuth::Oauth2AuthorizationCode {
            identity_binding, ..
        } = &mut def.auth
        {
            *identity_binding = binding;
        }
        Target {
            id: self.id,
            def,
            issuer: self.issuer.clone(),
            creds: self.creds.clone(),
            scopes: self.scopes.clone(),
        }
    }
}

struct Callback {
    code: String,
    state: String,
    iss: Option<String>,
}

struct CodeEnv {
    rig: Rig,
    _db: TestDb,
    pools: PgPools,
    pool: PgPool,
    org: OrgId,
    repo: McpRepo,
    fake: FakeOAuthServer,
    verifier: FakeIdTokenVerifier,
}

impl CodeEnv {
    async fn new(case: &str) -> CodeEnv {
        let rig = Rig::new(case).await;
        let db = TestDb::fresh(case).unwrap();
        let pool = db.pool().await.unwrap();
        let pools = PgPools::connect(&PoolsConfig {
            url: SecretValue::new(db.url()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(5),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: "litellm-test-mcp-oauth".to_owned(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        PgKekStore::new(&pools).initialize(&kek()).await.unwrap();
        let org = OrgId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO organizations (id, name) VALUES ($1, $2)",
            to_uuid(org.ulid()),
            "oauth-org"
        )
        .execute(&pool)
        .await
        .unwrap();
        let fake = fake().await;
        let verifier = FakeIdTokenVerifier::new(&fake.jwks()).unwrap();
        CodeEnv {
            repo: McpRepo::new(&pools),
            rig,
            _db: db,
            pools,
            pool,
            org,
            fake,
            verifier,
        }
    }

    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    async fn store(&self) -> Store {
        let mut world = World::new();
        world.kek = Some(KekState {
            active: kek(),
            target: None,
            phase: RewrapPhase::Idle,
        });
        let sealer = OrgSealer::new(
            KeyRing::from_material(kek(), SecretValue::new(self.rig.material.clone())).unwrap(),
            PgOrgDeks::new(&self.pools),
            world.publish().await,
            Duration::from_secs(60),
            16,
        );
        PgUpstreamCredentials::new(&self.pools, sealer)
    }

    async fn user(&self, email: &str) -> GatewayUser {
        let id = UserId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO users (id, email) VALUES ($1, $2)",
            to_uuid(id.ulid()),
            email
        )
        .execute(&self.pool)
        .await
        .unwrap();
        GatewayUser {
            id,
            org: self.org,
            email: Some(email.to_owned()),
        }
    }

    async fn target(
        &self,
        name: &str,
        identity_binding: IdentityBinding,
        rules: Vec<TokenRule>,
    ) -> Target {
        let issuer = self.fake.base().unwrap();
        let mut def = server(
            None,
            name,
            &self.fake.token_url().unwrap(),
            ClientAuthMethod::ClientSecretBasic,
        );
        def.auth = UpstreamAuth::Oauth2AuthorizationCode {
            discovery: DiscoveryMode::PerServer,
            dcr: DcrMode::None,
            identity_binding,
            token_validation: rules,
        };
        let id = McpServerId::new(Ulid::new());
        self.repo
            .insert_server(id, &def, litellm_domain::money::Money::ZERO, None)
            .await
            .unwrap();
        Target {
            id,
            def,
            issuer,
            creds: creds(),
            scopes: vec!["mcp.read".to_owned()],
        }
    }

    async fn client(&self, lock: Lock) -> CodeClient {
        self.client_with(lock, code_config(), Duration::from_secs(3))
            .await
    }

    async fn client_with(&self, lock: Lock, cfg: AuthCodeConfig, timeout: Duration) -> CodeClient {
        AuthorizationCodeClient::new(
            http_with(loopback(), timeout),
            self.rig.flows(),
            self.verifier.clone(),
            self.store().await,
            lock,
            Sources {
                clock: self.rig.clock.clone(),
                rng: Arc::new(OsSecretRng),
                ids: Arc::new(UlidGen),
            },
            cfg,
        )
    }

    async fn visit(&self, url: &Url) -> Callback {
        let page = http(loopback()).get(Purpose::Discovery, url).await.unwrap();
        let body = page.json().unwrap();
        let text = |name: &str| body.get(name).and_then(|v| v.as_str()).map(str::to_owned);
        Callback {
            code: text("code").unwrap(),
            state: text("state").unwrap(),
            iss: text("iss"),
        }
    }

    async fn authorize(&self, client: &CodeClient, t: &Target, user: &GatewayUser) -> Callback {
        let url = client.start(&t.up(), user, &redirect()).await.unwrap();
        self.visit(&url).await
    }

    async fn redeem(
        &self,
        client: &CodeClient,
        t: &Target,
        user: &GatewayUser,
        cb: &Callback,
    ) -> Result<UserToken, ExchangeError> {
        client
            .exchange(&t.up(), user, &cb.code, &cb.state, cb.iss.as_deref())
            .await
    }

    async fn complete(
        &self,
        client: &CodeClient,
        t: &Target,
        user: &GatewayUser,
    ) -> Result<UserToken, ExchangeError> {
        let callback = self.authorize(client, t, user).await;
        self.redeem(client, t, user, &callback).await
    }

    async fn stored(&self, t: &Target, user: &GatewayUser) -> Option<StoredUserCredential> {
        self.store()
            .await
            .get(user.id, t.id, UserCredentialKind::OAuth)
            .await
            .unwrap()
    }

    fn grant_requests(&self, grant: &str) -> usize {
        self.fake
            .requests()
            .iter()
            .filter(|r| r.field("grant_type") == Some(grant))
            .count()
    }

    fn expire_tokens(&self) {
        self.rig.clock.advance(Duration::from_secs(3600));
    }
}

#[tokio::test]
async fn authorization_code_requires_s256_and_rejects_missing_iss_on_callback() {
    let env = CodeEnv::new("oauth_code_s256").await;
    let t = env
        .target("s256", binding(BindingMode::Disabled), Vec::new())
        .await;
    let client = env.client(Lock::Redis(env.rig.lock())).await;
    let alice = env.user(ALICE).await;

    let url = client.start(&t.up(), &alice, &redirect()).await.unwrap();
    let sent = query_of(&url);
    assert_eq!(param(&sent, "response_type"), Some("code"));
    assert_eq!(param(&sent, "code_challenge_method"), Some("S256"));
    assert_eq!(param(&sent, "client_id"), Some(CLIENT_ID));
    assert_eq!(param(&sent, "redirect_uri"), Some(redirect().as_str()));
    assert_eq!(param(&sent, "scope"), Some("mcp.read"));
    assert_eq!(param(&sent, "nonce"), None);
    assert_eq!(param(&sent, "code_challenge").map(str::len), Some(43));

    let callback = env.visit(&url).await;
    let missing = client
        .exchange(&t.up(), &alice, &callback.code, &callback.state, None)
        .await;
    assert_eq!(missing.unwrap_err(), ExchangeError::MissingIssuer);
    assert_eq!(env.grant_requests("authorization_code"), 0);
    assert!(env.stored(&t, &alice).await.is_none());

    let url = client.start(&t.up(), &alice, &redirect()).await.unwrap();
    let challenge = param(&query_of(&url), "code_challenge").unwrap().to_owned();
    let callback = env.visit(&url).await;
    let token = env.redeem(&client, &t, &alice, &callback).await.unwrap();
    assert_eq!(token.access_token.expose(), FIRST_TOKEN);
    assert_eq!(token.scopes, ["mcp.read"]);
    let request = env.fake.requests().pop().unwrap();
    let verifier = request.field("code_verifier").unwrap();
    assert_eq!(
        URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes())),
        challenge
    );
    assert_eq!(request.field("redirect_uri"), Some(redirect().as_str()));
    assert_eq!(request.field("code"), Some(callback.code.as_str()));
    env.close().await;

    for methods in [json!(["plain"]), json!([])] {
        let weak = CodeEnv::new("oauth_code_no_s256").await;
        weak.fake.configure(|c| {
            c.metadata_overrides
                .insert("code_challenge_methods_supported".to_owned(), methods);
        });
        let target = weak
            .target("weak", binding(BindingMode::Disabled), Vec::new())
            .await;
        let client = weak.client(Lock::Redis(weak.rig.lock())).await;
        let user = weak.user(ALICE).await;
        let refused = client.start(&target.up(), &user, &redirect()).await;
        assert_eq!(refused.unwrap_err(), ExchangeError::PkceUnsupported);
        assert!(weak.fake.authorizations().is_empty());
        weak.close().await;
    }
}

#[tokio::test]
async fn state_is_single_use_and_bound_to_user_and_server() {
    let env = CodeEnv::new("oauth_code_state").await;
    let t = env
        .target("state", binding(BindingMode::Disabled), Vec::new())
        .await;
    let client = env.client(Lock::Redis(env.rig.lock())).await;
    let (alice, bob) = (env.user(ALICE).await, env.user("bob@example.com").await);

    let cb = env.authorize(&client, &t, &alice).await;
    assert_eq!(
        env.redeem(&client, &t, &bob, &cb).await.unwrap_err(),
        ExchangeError::InvalidState
    );
    assert_eq!(
        env.redeem(&client, &t, &alice, &cb).await.unwrap_err(),
        ExchangeError::InvalidState,
        "a refused attempt still consumes the state"
    );

    let other = t.elsewhere();
    let cb = env.authorize(&client, &t, &alice).await;
    assert_eq!(
        env.redeem(&client, &other, &alice, &cb).await.unwrap_err(),
        ExchangeError::InvalidState
    );

    let cb = env.authorize(&client, &t, &alice).await;
    assert!(env.redeem(&client, &t, &alice, &cb).await.is_ok());
    assert_eq!(
        env.redeem(&client, &t, &alice, &cb).await.unwrap_err(),
        ExchangeError::InvalidState
    );
    let unknown = Callback {
        code: cb.code.clone(),
        state: "never-issued".to_owned(),
        iss: cb.iss.clone(),
    };
    assert_eq!(
        env.redeem(&client, &t, &alice, &unknown).await.unwrap_err(),
        ExchangeError::InvalidState
    );
    assert_eq!(env.grant_requests("authorization_code"), 1);
    assert!(env.stored(&t, &bob).await.is_none());

    let short = AuthCodeConfig {
        state_ttl: Duration::from_secs(1),
        ..code_config()
    };
    let hasty = env
        .client_with(Lock::Redis(env.rig.lock()), short, Duration::from_secs(3))
        .await;
    let cb = env.authorize(&hasty, &t, &alice).await;
    tokio::time::sleep(Duration::from_millis(1300)).await;
    assert_eq!(
        env.redeem(&hasty, &t, &alice, &cb).await.unwrap_err(),
        ExchangeError::InvalidState
    );
    assert_eq!(env.grant_requests("authorization_code"), 1);
    env.close().await;
}

#[tokio::test]
async fn callback_issuer_must_equal_recorded_issuer() {
    let env = CodeEnv::new("oauth_code_issuer").await;
    let t = env
        .target("mixup", binding(BindingMode::Disabled), Vec::new())
        .await;
    let client = env.client(Lock::Redis(env.rig.lock())).await;
    let alice = env.user(ALICE).await;
    for wrong in [
        "https://evil.example".to_owned(),
        format!("{}/", env.fake.issuer()),
        env.fake.issuer().to_uppercase(),
    ] {
        env.fake
            .configure(|c| c.authorize_iss = Some(wrong.clone()));
        let refused = env.complete(&client, &t, &alice).await;
        assert_eq!(
            refused.unwrap_err(),
            ExchangeError::IssuerMismatch,
            "{wrong}"
        );
    }
    assert_eq!(env.grant_requests("authorization_code"), 0);
    assert!(env.stored(&t, &alice).await.is_none());
    env.fake.configure(|c| c.authorize_iss = None);
    assert!(env.complete(&client, &t, &alice).await.is_ok());
    env.close().await;
}

#[tokio::test]
async fn identity_binding_enforce_rejects_other_principal() {
    let env = CodeEnv::new("oauth_code_enforce").await;
    let t = env
        .target("enforce", binding(BindingMode::Enforce), Vec::new())
        .await;
    let client = env.client(Lock::Redis(env.rig.lock())).await;
    let alice = env.user(ALICE).await;

    env.fake
        .configure(|c| c.email = Some("bob@example.com".to_owned()));
    let refused = env.complete(&client, &t, &alice).await.unwrap_err();
    assert_eq!(refused, ExchangeError::PrincipalMismatch);
    assert_eq!(refused.code(), "oauth_principal_mismatch");
    assert!(env.stored(&t, &alice).await.is_none());

    env.fake.configure(|c| c.email_verified = false);
    assert_eq!(
        env.complete(&client, &t, &alice).await.unwrap_err(),
        ExchangeError::IdentityUnverified
    );
    env.fake.configure(|c| {
        c.email = Some(ALICE.to_owned());
        c.email_verified = true;
        c.omit_id_token = true;
    });
    assert_eq!(
        env.complete(&client, &t, &alice).await.unwrap_err(),
        ExchangeError::IdentityUnverified
    );
    let forged_key = SigningKey::Ed25519(ed25519_dalek::SigningKey::from_bytes(&[6; 32]));
    let forged = litellm_util::jws::sign_compact(
        &forged_key,
        Some("fake-1"),
        &serde_json::Map::from_iter([
            ("iss".to_owned(), json!(env.fake.issuer())),
            ("sub".to_owned(), json!("upstream-sub-1")),
            ("aud".to_owned(), json!(CLIENT_ID)),
            ("email".to_owned(), json!(ALICE)),
            ("email_verified".to_owned(), json!(true)),
            ("exp".to_owned(), json!(Timestamp::now().as_second() + 3600)),
        ]),
    )
    .unwrap();
    env.fake.configure(|c| {
        c.omit_id_token = false;
        c.token_extra.insert("id_token".to_owned(), json!(forged));
    });
    assert_eq!(
        env.complete(&client, &t, &alice).await.unwrap_err(),
        ExchangeError::IdentityUnverified
    );
    assert!(env.stored(&t, &alice).await.is_none());

    env.fake.configure(|c| {
        c.token_extra.clear();
        c.email = Some("ALICE@Example.COM".to_owned());
    });
    let url = client.start(&t.up(), &alice, &redirect()).await.unwrap();
    let sent = query_of(&url);
    assert_eq!(param(&sent, "scope"), Some("mcp.read openid"));
    let nonce = param(&sent, "nonce").unwrap().to_owned();
    let cb = env.visit(&url).await;
    env.redeem(&client, &t, &alice, &cb).await.unwrap();
    let call = env.verifier.calls().pop().unwrap();
    assert_eq!(call.issuer, env.fake.issuer());
    assert_eq!(call.audiences, [CLIENT_ID]);
    assert_eq!(call.nonce.as_deref(), Some(nonce.as_str()));
    assert_eq!(
        call.jwks_url,
        env.fake.base().unwrap().join("jwks").unwrap()
    );
    let row = env.stored(&t, &alice).await.unwrap();
    assert_eq!(row.issuer.as_deref(), Some(env.fake.issuer().as_str()));
    assert_eq!(row.subject.as_deref(), Some("upstream-sub-1"));
    assert_eq!(row.binding_proof.map(|p| p.len()), Some(32));

    let by_id = env
        .target(
            "enforce_id",
            IdentityBinding {
                mode: BindingMode::Enforce,
                principal_claim: "sub".to_owned(),
                caller_field: CallerField::UserId,
                ..IdentityBinding::default()
            },
            Vec::new(),
        )
        .await;
    env.fake
        .configure(|c| c.subject = "someone-else".to_owned());
    assert_eq!(
        env.complete(&client, &by_id, &alice).await.unwrap_err(),
        ExchangeError::PrincipalMismatch
    );
    env.fake.configure(|c| c.subject = alice.id.to_string());
    assert!(env.complete(&client, &by_id, &alice).await.is_ok());

    let configured = env
        .target(
            "enforce_cfg",
            IdentityBinding {
                mode: BindingMode::Enforce,
                issuer: Some(env.fake.base().unwrap()),
                jwks_url: Some(Url::parse("https://jwks.example/keys").unwrap()),
                audiences: vec![CLIENT_ID.to_owned(), "extra".to_owned()],
                ..IdentityBinding::default()
            },
            Vec::new(),
        )
        .await;
    env.complete(&client, &configured, &alice).await.unwrap();
    let call = env.verifier.calls().pop().unwrap();
    assert_eq!(call.issuer, env.fake.issuer());
    assert_eq!(call.audiences, [CLIENT_ID, "extra"]);
    assert_eq!(call.jwks_url.as_str(), "https://jwks.example/keys");
    env.close().await;
}

#[tokio::test]
async fn identity_binding_audit_mode_records_but_allows() {
    let logs = LogBuf::default();
    let _guard = set_thread_default(
        tracing_subscriber::fmt()
            .with_writer(logs.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::TRACE)
            .finish(),
    );
    let env = CodeEnv::new("oauth_code_audit").await;
    let t = env
        .target("audit", binding(BindingMode::Audit), Vec::new())
        .await;
    let client = env.client(Lock::Redis(env.rig.lock())).await;
    let alice = env.user(ALICE).await;
    let logged = || {
        logs.0
            .lock()
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default()
    };

    env.fake
        .configure(|c| c.email = Some("bob@example.com".to_owned()));
    env.complete(&client, &t, &alice).await.unwrap();
    let row = env.stored(&t, &alice).await.unwrap();
    assert!(row.subject.is_none() && row.binding_proof.is_none());
    assert!(logged().contains("oauth_principal_mismatch"));
    assert!(client.token(&t.up(), &alice).await.is_ok());
    let strict = t.with_binding(binding(BindingMode::Enforce));
    assert_eq!(
        client.token(&strict.up(), &alice).await.unwrap_err(),
        ExchangeError::ReauthorizationRequired,
        "a mismatch kept under audit must not pass once enforce is switched on"
    );

    let quiet = env
        .target("audit_honest", binding(BindingMode::Audit), Vec::new())
        .await;
    env.fake.configure(|c| c.email = Some(ALICE.to_owned()));
    let before = logged().matches("oauth_principal_mismatch").count();
    env.complete(&client, &quiet, &alice).await.unwrap();
    assert_eq!(logged().matches("oauth_principal_mismatch").count(), before);
    assert!(
        env.stored(&quiet, &alice)
            .await
            .unwrap()
            .binding_proof
            .is_some()
    );
    let strict = quiet.with_binding(binding(BindingMode::Enforce));
    assert!(client.token(&strict.up(), &alice).await.is_ok());

    let blind = env
        .target("audit_blind", binding(BindingMode::Audit), Vec::new())
        .await;
    env.fake.configure(|c| c.omit_id_token = true);
    env.complete(&client, &blind, &alice).await.unwrap();
    let row = env.stored(&blind, &alice).await.unwrap();
    assert!(row.subject.is_none() && row.binding_proof.is_none());
    assert!(logged().contains("oauth_identity_unverified"));
    env.close().await;
}

#[tokio::test]
async fn binding_is_rechecked_on_every_use_and_refresh() {
    let env = CodeEnv::new("oauth_code_recheck").await;
    let t = env
        .target("recheck", binding(BindingMode::Enforce), Vec::new())
        .await;
    let client = env.client(Lock::Redis(env.rig.lock())).await;
    let alice = env.user(ALICE).await;
    env.complete(&client, &t, &alice).await.unwrap();
    assert!(client.token(&t.up(), &alice).await.is_ok());
    assert_eq!(env.grant_requests("refresh_token"), 0);

    let renamed = GatewayUser {
        email: Some("carol@example.com".to_owned()),
        ..alice.clone()
    };
    for _ in 0..2 {
        assert_eq!(
            client.token(&t.up(), &renamed).await.unwrap_err(),
            ExchangeError::PrincipalMismatch
        );
        assert_eq!(
            client.refresh(&t.up(), &renamed).await.unwrap_err(),
            ExchangeError::PrincipalMismatch
        );
        env.expire_tokens();
    }
    let no_email = GatewayUser {
        email: None,
        ..alice.clone()
    };
    assert_eq!(
        client.token(&t.up(), &no_email).await.unwrap_err(),
        ExchangeError::ReauthorizationRequired
    );
    assert_eq!(env.grant_requests("refresh_token"), 0);

    let refreshed = client.token(&t.up(), &alice).await.unwrap();
    assert_eq!(refreshed.access_token.expose(), SECOND_TOKEN);
    assert_eq!(env.grant_requests("refresh_token"), 1);

    let unbound = env
        .target("recheck_off", binding(BindingMode::Disabled), Vec::new())
        .await;
    env.complete(&client, &unbound, &alice).await.unwrap();
    let strict = unbound.with_binding(binding(BindingMode::Enforce));
    assert_eq!(
        client.token(&strict.up(), &alice).await.unwrap_err(),
        ExchangeError::ReauthorizationRequired,
        "a credential stored without a proof does not pass under enforce"
    );
    assert!(client.token(&unbound.up(), &alice).await.is_ok());

    let bob = env.user("bob@example.com").await;
    let alice_row = env.stored(&t, &alice).await.unwrap();
    let replayed = NewUserCredential {
        user: bob.id,
        org: bob.org,
        server: t.id,
        kind: UserCredentialKind::OAuth,
        secret: alice_row.secret.clone(),
        expires_at: alice_row.expires_at,
        scopes: alice_row.scopes.clone(),
        issuer: alice_row.issuer.clone(),
        subject: alice_row.subject.clone(),
        binding_proof: alice_row.binding_proof.clone(),
    };
    let audit = AuditEntry {
        id: litellm_domain::ids::EventId::new(Ulid::new()),
        actor_kind: AuditActorKind::System,
        actor_id: "oauth-test".to_owned(),
    };
    env.store().await.put(&replayed, &audit).await.unwrap();
    let bob_with_alices_email = GatewayUser {
        email: Some(ALICE.to_owned()),
        ..bob.clone()
    };
    assert_eq!(
        client
            .token(&t.up(), &bob_with_alices_email)
            .await
            .unwrap_err(),
        ExchangeError::PrincipalMismatch,
        "an authorization copied under another user does not carry over"
    );
    env.close().await;
}

#[tokio::test]
async fn refresh_rotation_uses_row_version_and_only_one_writer_wins() {
    let env = CodeEnv::new("oauth_code_rotation").await;
    let t = env
        .target("rotation", binding(BindingMode::Disabled), Vec::new())
        .await;
    let client = env.client(Lock::Free).await;
    let alice = env.user(ALICE).await;
    let first = env.complete(&client, &t, &alice).await.unwrap();
    assert_eq!(first.version, 1);
    env.expire_tokens();
    env.fake
        .configure(|c| c.token_delay = Duration::from_millis(300));

    let up = t.up();
    let results = join_all((0..8).map(|_| client.refresh(&up, &alice))).await;
    let tokens: Vec<UserToken> = results.into_iter().map(Result::unwrap).collect();
    assert_eq!(env.grant_requests("refresh_token"), 8);
    assert!(tokens.iter().all(|t| t.version == 2));
    assert!(
        tokens
            .iter()
            .all(|t| t.access_token.expose() == tokens[0].access_token.expose()),
        "every caller ends up with the token of the single writer"
    );
    let row = env.stored(&t, &alice).await.unwrap();
    assert_eq!(row.version, 2);
    assert!(
        row.secret
            .expose()
            .contains(tokens[0].access_token.expose())
    );
    assert_eq!(env.fake.refresh_tokens_issued(), 1 + 8);
    env.close().await;
}

#[tokio::test]
async fn single_use_refresh_tokens_survive_concurrent_callers_behind_the_lock() {
    let env = CodeEnv::new("oauth_code_single_flight").await;
    env.fake.configure(|c| c.single_use_refresh = true);
    let t = env
        .target("flight", binding(BindingMode::Disabled), Vec::new())
        .await;
    let client = env.client(Lock::Redis(env.rig.lock())).await;
    let alice = env.user(ALICE).await;
    env.complete(&client, &t, &alice).await.unwrap();
    env.expire_tokens();
    env.fake
        .configure(|c| c.token_delay = Duration::from_millis(200));

    let up = t.up();
    let results = join_all((0..8).map(|_| client.token(&up, &alice))).await;
    let tokens: Vec<UserToken> = results.into_iter().map(Result::unwrap).collect();
    assert_eq!(env.grant_requests("refresh_token"), 1);
    assert!(tokens.iter().all(|t| t.version == 2));
    assert!(
        tokens
            .iter()
            .all(|t| t.access_token.expose() == SECOND_TOKEN)
    );
    assert_eq!(env.fake.max_concurrent_token_requests(), 1);
    assert!(env.stored(&t, &alice).await.is_some());

    env.expire_tokens();
    let held = env
        .client_with(Lock::Held, code_config(), Duration::from_millis(300))
        .await;
    assert_eq!(
        held.token(&t.up(), &alice).await.unwrap_err(),
        ExchangeError::Busy
    );
    let broken = env.client(Lock::Broken).await;
    assert_eq!(
        broken.token(&t.up(), &alice).await.unwrap_err(),
        ExchangeError::StoreUnavailable
    );
    assert_eq!(env.grant_requests("refresh_token"), 1);
    env.close().await;
}

#[tokio::test]
async fn invalid_grant_deletes_credential_and_requires_reauthorization_once() {
    let env = CodeEnv::new("oauth_code_invalid_grant").await;
    let t = env
        .target("grant", binding(BindingMode::Disabled), Vec::new())
        .await;
    let client = env.client(Lock::Redis(env.rig.lock())).await;
    let alice = env.user(ALICE).await;
    env.complete(&client, &t, &alice).await.unwrap();
    env.expire_tokens();

    env.fake
        .configure(|c| c.token_error = Some("temporarily_unavailable".to_owned()));
    assert_eq!(
        client.token(&t.up(), &alice).await.unwrap_err(),
        ExchangeError::Rejected {
            error: Some("temporarily_unavailable".to_owned())
        }
    );
    assert!(
        env.stored(&t, &alice).await.is_some(),
        "only invalid_grant deletes"
    );
    env.fake.configure(|c| c.token_error = None);

    env.fake.revoke_refresh_tokens();
    assert_eq!(
        client.token(&t.up(), &alice).await.unwrap_err(),
        ExchangeError::ReauthorizationRequired
    );
    assert!(env.stored(&t, &alice).await.is_none());
    let requests = env.fake.token_requests();
    for _ in 0..3 {
        assert_eq!(
            client.token(&t.up(), &alice).await.unwrap_err(),
            ExchangeError::ReauthorizationRequired
        );
        assert_eq!(
            client.refresh(&t.up(), &alice).await.unwrap_err(),
            ExchangeError::ReauthorizationRequired
        );
    }
    assert_eq!(
        env.fake.token_requests(),
        requests,
        "no retry against the upstream"
    );

    let again = env.complete(&client, &t, &alice).await.unwrap();
    assert_eq!(again.version, 1);
    assert!(client.token(&t.up(), &alice).await.is_ok());
    env.close().await;
}

#[tokio::test]
async fn malformed_user_token_responses_are_refused_and_not_stored() {
    let env = CodeEnv::new("oauth_code_malformed").await;
    let t = env
        .target("malformed", binding(BindingMode::Disabled), Vec::new())
        .await;
    let client = env.client(Lock::Redis(env.rig.lock())).await;
    let alice = env.user(ALICE).await;
    let cases: [fn(&mut FakeOAuthConfig); 5] = [
        |c| c.token_type = "MAC".to_owned(),
        |c| c.expires_in = json!(0),
        |c| c.expires_in = json!("soon"),
        |c| c.access_token = Some("bad token".to_owned()),
        |c| {
            c.token_extra.insert("refresh_token".to_owned(), json!(""));
        },
    ];
    for change in cases {
        env.fake.configure(|c| {
            *c = FakeOAuthConfig::default();
            change(c);
        });
        assert_eq!(
            env.complete(&client, &t, &alice).await.unwrap_err(),
            ExchangeError::InvalidResponse
        );
        assert!(env.stored(&t, &alice).await.is_none());
    }
    env.fake.configure(|c| *c = FakeOAuthConfig::default());
    assert!(env.complete(&client, &t, &alice).await.is_ok());
    env.close().await;
}

#[tokio::test]
async fn refresh_keeps_the_refresh_token_when_the_response_omits_one() {
    let env = CodeEnv::new("oauth_code_keep_refresh").await;
    let t = env
        .target("keep", binding(BindingMode::Disabled), Vec::new())
        .await;
    let client = env.client(Lock::Redis(env.rig.lock())).await;
    let alice = env.user(ALICE).await;
    env.complete(&client, &t, &alice).await.unwrap();
    env.fake.configure(|c| c.issue_refresh_token = false);

    env.rig.clock.advance(Duration::from_secs(3500));
    assert_eq!(client.token(&t.up(), &alice).await.unwrap().version, 1);
    assert_eq!(env.grant_requests("refresh_token"), 0);
    env.rig.clock.advance(Duration::from_secs(45));
    assert_eq!(client.token(&t.up(), &alice).await.unwrap().version, 2);
    env.expire_tokens();
    assert_eq!(client.token(&t.up(), &alice).await.unwrap().version, 3);
    env.expire_tokens();
    assert_eq!(client.token(&t.up(), &alice).await.unwrap().version, 4);
    assert_eq!(env.grant_requests("refresh_token"), 3);
    let row = env.stored(&t, &alice).await.unwrap();
    assert!(row.secret.expose().contains("fake-refresh-token-1"));
    env.close().await;
}

#[tokio::test]
async fn insufficient_scope_maps_to_challenge_with_upstream_scope_encoding() {
    let header = "Bearer resource_metadata=\"https://mcp.example/.well-known/oauth-protected-resource?a=b\", \
                  error=\"insufficient_scope\", scope=\"tools.write files.read\"";
    let challenge = InsufficientScope::from_www_authenticate(header).unwrap();
    assert_eq!(challenge.scopes(), ["tools.write", "files.read"]);
    let prefix = Prefix::new("github").unwrap();
    assert_eq!(
        challenge.challenge_scopes(DiscoveryMode::PerServer, &prefix),
        ["tools.write", "files.read"]
    );
    assert_eq!(
        challenge.challenge_scopes(DiscoveryMode::Aggregate, &prefix),
        [
            "litellm:mcp_scope:github:tools.write",
            "litellm:mcp_scope:github:files.read"
        ]
    );
    assert_eq!(
        InsufficientScope::from_www_authenticate("Bearer ERROR=insufficient_scope, Scope=read")
            .unwrap()
            .scopes(),
        ["read"]
    );
    let many = (0..40)
        .map(|n| format!("s{n}"))
        .collect::<Vec<_>>()
        .join(" ");
    for refused in [
        "Bearer error=\"invalid_token\", scope=\"read\"".to_owned(),
        "Bearer error=\"insufficient_scope\"".to_owned(),
        "Bearer error=\"insufficient_scope\", scope=\"\"".to_owned(),
        "Bearer resource_metadata=\"https://x/?error=insufficient_scope\", scope=\"read\""
            .to_owned(),
        format!("Bearer error=\"insufficient_scope\", scope=\"{many}\""),
        format!(
            "Bearer error=\"insufficient_scope\", scope=\"{}\"",
            "a".repeat(200)
        ),
        "Bearer error=insufficient_scope, scope=a\"b".to_owned(),
        "Bearer error=insufficient_scope, scope=a\\b".to_owned(),
        String::new(),
    ] {
        assert!(
            InsufficientScope::from_www_authenticate(&refused).is_none(),
            "{refused}"
        );
    }

    let env = CodeEnv::new("oauth_code_incremental").await;
    let t = env
        .target("incremental", binding(BindingMode::Disabled), Vec::new())
        .await;
    let client = env.client(Lock::Redis(env.rig.lock())).await;
    let alice = env.user(ALICE).await;
    let widened = Target {
        scopes: [t.scopes.clone(), challenge.scopes().to_vec()].concat(),
        ..t.elsewhere()
    };
    let url = client
        .start(&widened.up(), &alice, &redirect())
        .await
        .unwrap();
    assert_eq!(
        param(&query_of(&url), "scope"),
        Some("mcp.read tools.write files.read")
    );
    env.close().await;
}

#[tokio::test]
async fn user_token_response_failing_validation_rules_is_not_stored() {
    let env = CodeEnv::new("oauth_code_rules").await;
    let t = env
        .target(
            "rules",
            binding(BindingMode::Disabled),
            vec![rule("team.id", "t-1"), rule("workspace", "w-9")],
        )
        .await;
    let client = env.client(Lock::Redis(env.rig.lock())).await;
    let alice = env.user(ALICE).await;
    for extra in [
        json!({"team": {"id": "t-2"}, "workspace": "w-9"}),
        json!({"team": {"id": "t-1"}}),
        json!({"workspace": "w-9"}),
    ] {
        env.fake.configure(|c| {
            c.token_extra = extra.as_object().cloned().unwrap_or_default();
        });
        assert_eq!(
            env.complete(&client, &t, &alice).await.unwrap_err(),
            ExchangeError::TokenValidation
        );
        assert!(env.stored(&t, &alice).await.is_none());
    }
    env.fake.configure(|c| {
        c.token_extra = json!({"team": {"id": "t-1"}, "workspace": "w-9"})
            .as_object()
            .cloned()
            .unwrap_or_default();
    });
    let token = env.complete(&client, &t, &alice).await.unwrap();
    assert_eq!(token.version, 1);

    env.expire_tokens();
    env.fake.configure(|c| {
        c.token_extra = json!({"team": {"id": "t-evil"}, "workspace": "w-9"})
            .as_object()
            .cloned()
            .unwrap_or_default();
    });
    assert_eq!(
        client.refresh(&t.up(), &alice).await.unwrap_err(),
        ExchangeError::TokenValidation
    );
    let row = env.stored(&t, &alice).await.unwrap();
    assert_eq!(row.version, 1);
    assert!(row.secret.expose().contains(token.access_token.expose()));
    env.close().await;
}

#[tokio::test]
async fn state_code_verifier_and_tokens_never_in_logs_spans_or_debug() {
    let logs = LogBuf::default();
    let _guard = set_thread_default(
        tracing_subscriber::fmt()
            .with_writer(logs.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::TRACE)
            .finish(),
    );
    let env = CodeEnv::new("oauth_code_no_material").await;
    let t = env
        .target("quiet", binding(BindingMode::Audit), Vec::new())
        .await;
    let client = env.client(Lock::Redis(env.rig.lock())).await;
    let alice = env.user(ALICE).await;
    env.fake
        .configure(|c| c.email = Some("bob@example.com".to_owned()));
    let cb = env.authorize(&client, &t, &alice).await;
    let token = env.redeem(&client, &t, &alice, &cb).await.unwrap();
    env.expire_tokens();
    let refreshed = client.token(&t.up(), &alice).await.unwrap();
    env.fake.revoke_refresh_tokens();
    env.expire_tokens();
    let failure = client.token(&t.up(), &alice).await.unwrap_err();
    let replay = env.redeem(&client, &t, &alice, &cb).await.unwrap_err();

    let verifier = env
        .fake
        .requests()
        .iter()
        .find_map(|r| r.field("code_verifier").map(str::to_owned))
        .unwrap();
    let rendered = [
        format!("{token:?} {refreshed:?}"),
        format!("{failure:?} {failure} {replay:?} {replay}"),
        format!("{alice:?}"),
        format!("{:?}", env.stored(&t, &alice).await),
        logs.0
            .lock()
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default(),
    ]
    .join("\n");
    for secret in [
        cb.state.as_str(),
        cb.code.as_str(),
        verifier.as_str(),
        FIRST_TOKEN,
        SECOND_TOKEN,
        "fake-refresh-token-1",
        "fake-refresh-token-2",
        CLIENT_SECRET,
    ] {
        assert!(!rendered.contains(secret), "{secret} leaked");
    }
    env.close().await;
}

#[tokio::test]
async fn keycloak_authorization_code_with_identity_binding() {
    let Some(admin) = KeycloakAdmin::connect(&litellm_test_suite::test_id!()).unwrap() else {
        return;
    };
    let env = CodeEnv::new("oauth_keycloak_code").await;
    let realm = admin.create_realm().await.unwrap();
    let callback_url = Url::parse("http://127.0.0.1/callback").unwrap();
    let client_spec = realm
        .oidc_client(OidcClientSpec {
            client_id: "mcp-upstream-user".to_owned(),
            redirect_uri: callback_url.clone(),
            confidential: true,
            require_pkce: true,
        })
        .await
        .unwrap();
    let password = SecretValue::new("alice-pw-1");
    realm
        .user(UserSpec {
            username: "alice".to_owned(),
            email: ALICE.to_owned(),
            email_verified: true,
            password: password.clone(),
            groups: Vec::new(),
            attributes: BTreeMap::new(),
        })
        .await
        .unwrap();
    let h = http(loopback());
    let metadata = discover(
        &h,
        &env.rig.flows(),
        &realm.issuer,
        corroborated_by(&realm.issuer, &[]),
    )
    .await
    .unwrap();
    let jwks = h
        .get(Purpose::Jwks, metadata.jwks_uri.as_ref().unwrap())
        .await
        .unwrap();
    let verifier = FakeIdTokenVerifier::new(std::str::from_utf8(&jwks.body).unwrap()).unwrap();
    let mut def = server(
        None,
        "keycloak_user",
        &metadata.token_endpoint,
        ClientAuthMethod::ClientSecretBasic,
    );
    def.auth = UpstreamAuth::Oauth2AuthorizationCode {
        discovery: DiscoveryMode::PerServer,
        dcr: DcrMode::None,
        identity_binding: binding(BindingMode::Enforce),
        token_validation: Vec::new(),
    };
    let id = McpServerId::new(Ulid::new());
    env.repo
        .insert_server(id, &def, litellm_domain::money::Money::ZERO, None)
        .await
        .unwrap();
    let target = Target {
        id,
        def,
        issuer: realm.issuer.clone(),
        creds: ClientCreds::new(client_spec.client_id.clone(), client_spec.secret.clone()),
        scopes: vec!["profile".to_owned()],
    };
    let client = AuthorizationCodeClient::new(
        http(loopback()),
        env.rig.flows(),
        verifier,
        env.store().await,
        Lock::Redis(env.rig.lock()),
        Sources {
            clock: Arc::new(litellm_app::SystemClock),
            rng: Arc::new(OsSecretRng),
            ids: Arc::new(UlidGen),
        },
        code_config(),
    );
    let mut browser = Browser::new(vec!["127.0.0.0/8".parse().unwrap()]).unwrap();
    let alice = env.user(ALICE).await;
    let mallory = env.user("mallory@example.com").await;
    for (user, expected_ok) in [(&alice, true), (&mallory, false)] {
        let url = client
            .start(&target.up(), user, &callback_url)
            .await
            .unwrap();
        let mut page = browser.get(&url).await.unwrap();
        if page.location.is_none() {
            page = browser
                .keycloak_login(&page, "alice", &password)
                .await
                .unwrap();
        }
        let pairs = query_of(&page.location.unwrap());
        let outcome = client
            .exchange(
                &target.up(),
                user,
                param(&pairs, "code").unwrap(),
                param(&pairs, "state").unwrap(),
                param(&pairs, "iss"),
            )
            .await;
        if expected_ok {
            assert!(!outcome.unwrap().access_token.expose().is_empty());
        } else {
            assert_eq!(outcome.unwrap_err(), ExchangeError::PrincipalMismatch);
        }
    }
    realm.delete().await.unwrap();
    env.close().await;
}

type Exchange = TokenExchangeClient<RedisFlowStore, Sealer, Lock>;
type IdJag = IdJagClient<RedisFlowStore, Sealer, Lock>;

impl Rig {
    async fn exchange(&self) -> Exchange {
        TokenExchangeClient::new(
            http(loopback()),
            self.flows(),
            self.sealer().await,
            Lock::Redis(self.lock()),
            self.clock.clone(),
            token_config(),
        )
    }

    async fn idjag(&self) -> IdJag {
        IdJagClient::new(
            http(loopback()),
            self.flows(),
            self.sealer().await,
            Lock::Redis(self.lock()),
            self.clock.clone(),
            Arc::new(UlidGen),
            token_config(),
        )
    }
}

const RESOURCE_CLIENT_ID: &str = "resource-client";

fn subject(value: &str) -> SubjectToken {
    SubjectToken {
        value: SecretValue::new(value),
        token_type: TOKEN_TYPE_ID_TOKEN.to_owned(),
    }
}

fn exchange_server(
    owner_org: Option<OrgId>,
    name: &str,
    endpoint: &Url,
    audience: &str,
    profile: ExchangeProfile,
) -> McpServerDef {
    McpServerDef {
        auth: UpstreamAuth::Oauth2TokenExchange {
            endpoint: endpoint.clone(),
            audience: audience.to_owned(),
            subject_token_type: "urn:ietf:params:oauth:token-type:access_token".to_owned(),
            profile,
        },
        ..server(
            owner_org,
            name,
            endpoint,
            ClientAuthMethod::ClientSecretBasic,
        )
    }
}

fn idjag_server(
    owner_org: Option<OrgId>,
    idp: &Url,
    resource_as: &Url,
    method: ClientAuthMethod,
) -> McpServerDef {
    McpServerDef {
        auth: UpstreamAuth::Oauth2IdJag {
            idp_token_endpoint: idp.clone(),
            resource_token_endpoint: resource_as.clone(),
            resource: "https://api.example.test".to_owned(),
            audience: Some("https://as.example.test".to_owned()),
            subject_source: SubjectSource::StoredAssertion,
            resource_client: ResourceClient {
                client_id: RESOURCE_CLIENT_ID.to_owned(),
                token_endpoint_auth: method,
            },
        },
        ..server(owner_org, "jag", idp, method)
    }
}

async fn resource_as() -> FakeOAuthServer {
    FakeOAuthServer::start(FakeOAuthConfig {
        client_id: RESOURCE_CLIENT_ID.to_owned(),
        ..FakeOAuthConfig::default()
    })
    .await
    .unwrap()
}

#[tokio::test]
async fn token_exchange_request_matches_rfc8693_form() {
    let rig = Rig::new("oauth_exchange_form").await;
    let fake = fake().await;
    let url = fake.token_url().unwrap();
    let srv = exchange_server(None, "alpha", &url, "api://mcp", ExchangeProfile::Rfc8693);
    let client = rig.exchange().await;

    let token = client
        .token(&srv, &subject("idp-token-1"), Some(&creds()))
        .await
        .unwrap();
    assert_eq!(token.value.expose(), FIRST_TOKEN);
    let request = &fake.requests()[0];
    assert_eq!(
        request.field("grant_type"),
        Some("urn:ietf:params:oauth:grant-type:token-exchange")
    );
    assert_eq!(request.field("subject_token"), Some("idp-token-1"));
    assert_eq!(
        request.field("subject_token_type"),
        Some("urn:ietf:params:oauth:token-type:access_token")
    );
    assert_eq!(request.field("audience"), Some("api://mcp"));
    assert_eq!(request.field("scope"), None);
    assert_eq!(request.field("client_secret"), None);
    let basic = format!(
        "Basic {}",
        STANDARD.encode(format!("{CLIENT_ID}:s3cret%2Fwith%2Bspecials"))
    );
    assert_eq!(request.authorization.as_deref(), Some(basic.as_str()));

    fake.configure(|c| c.require_client_auth = false);
    let public = ExchangeProfile::Rfc8693;
    let bare = exchange_server(None, "bare", &url, "", public);
    client
        .token(&bare, &subject("idp-token-1"), None)
        .await
        .unwrap();
    let request = &fake.requests()[1];
    assert_eq!(request.authorization, None);
    assert_eq!(request.field("client_id"), None);
    assert_eq!(request.field("audience"), None);

    let id_only = ClientCreds::new(CLIENT_ID.to_owned(), None);
    let named = exchange_server(None, "named", &url, "api://mcp", public);
    client
        .token(&named, &subject("idp-token-1"), Some(&id_only))
        .await
        .unwrap();
    let request = &fake.requests()[2];
    assert_eq!(request.authorization, None);
    assert_eq!(request.field("client_id"), Some(CLIENT_ID));
}

#[tokio::test]
async fn entra_obo_profile_uses_jwt_bearer_on_behalf_of() {
    let rig = Rig::new("oauth_exchange_obo").await;
    let fake = fake().await;
    let url = fake.token_url().unwrap();
    let srv = exchange_server(
        None,
        "obo",
        &url,
        "api://app/.default",
        ExchangeProfile::EntraObo,
    );
    let client = rig.exchange().await;
    client
        .token(&srv, &subject("caller-token"), Some(&creds()))
        .await
        .unwrap();
    let request = &fake.requests()[0];
    assert_eq!(
        request.field("grant_type"),
        Some("urn:ietf:params:oauth:grant-type:jwt-bearer")
    );
    assert_eq!(request.field("assertion"), Some("caller-token"));
    assert_eq!(request.field("scope"), Some("api://app/.default"));
    assert_eq!(request.field("requested_token_use"), Some("on_behalf_of"));
    assert_eq!(request.field("subject_token"), None);
    assert_eq!(request.field("audience"), None);

    let no_scope = exchange_server(None, "noscope", &url, "", ExchangeProfile::EntraObo);
    let refused = client
        .token(&no_scope, &subject("caller-token"), Some(&creds()))
        .await
        .unwrap_err();
    assert_eq!(refused, SubjectExchangeError::Misconfigured { error: None });
    assert_eq!(fake.token_requests(), 1);
}

#[tokio::test]
async fn exchange_result_is_cached_per_server_and_subject_digest_until_expiry() {
    let rig = Rig::new("oauth_exchange_cache").await;
    let fake = fake().await;
    let url = fake.token_url().unwrap();
    let org = Some(OrgId::new(Ulid::new()));
    let alpha = exchange_server(org, "alpha", &url, "api://mcp", ExchangeProfile::Rfc8693);
    let beta = exchange_server(org, "beta", &url, "api://mcp", ExchangeProfile::Rfc8693);
    let a = rig.exchange().await;

    let first = a
        .token(&alpha, &subject("s1"), Some(&creds()))
        .await
        .unwrap();
    assert_eq!(first.value.expose(), FIRST_TOKEN);
    a.token(&alpha, &subject("s1"), Some(&creds()))
        .await
        .unwrap();
    assert_eq!(fake.token_requests(), 1);

    let rotated = a
        .token(&alpha, &subject("s2"), Some(&creds()))
        .await
        .unwrap();
    assert_ne!(rotated.value.expose(), FIRST_TOKEN);
    let other_server = a
        .token(&beta, &subject("s1"), Some(&creds()))
        .await
        .unwrap();
    assert_ne!(other_server.value.expose(), FIRST_TOKEN);
    assert_eq!(fake.token_requests(), 3);

    let keys = rig.stored_keys().await;
    assert_eq!(keys.len(), 3, "one sealed copy per pair: {keys:?}");
    for key in &keys {
        let blob = rig.value_of(key).await;
        assert!(!contains(&blob, FIRST_TOKEN));
    }
    let b = rig.exchange().await;
    let shared = b
        .token(&alpha, &subject("s1"), Some(&creds()))
        .await
        .unwrap();
    assert_eq!(shared.value.expose(), FIRST_TOKEN);
    assert_eq!(
        fake.token_requests(),
        3,
        "another instance reads the sealed copy"
    );

    rig.clock.advance(Duration::from_secs(3541));
    let renewed = a
        .token(&alpha, &subject("s1"), Some(&creds()))
        .await
        .unwrap();
    assert_ne!(renewed.value.expose(), FIRST_TOKEN);
    assert_eq!(fake.token_requests(), 4);
}

#[tokio::test]
async fn global_exchange_results_never_reach_redis_and_non_access_tokens_are_refused() {
    let rig = Rig::new("oauth_exchange_global").await;
    let fake = fake().await;
    let url = fake.token_url().unwrap();
    let srv = exchange_server(None, "alpha", &url, "api://mcp", ExchangeProfile::Rfc8693);
    let client = rig.exchange().await;
    client
        .token(&srv, &subject("s1"), Some(&creds()))
        .await
        .unwrap();
    assert!(rig.stored_keys().await.is_empty());

    fake.configure(|c| {
        c.token_extra.insert(
            "issued_token_type".to_owned(),
            json!("urn:ietf:params:oauth:token-type:refresh_token"),
        );
    });
    let refused = client
        .token(&srv, &subject("s2"), Some(&creds()))
        .await
        .unwrap_err();
    assert_eq!(refused, SubjectExchangeError::InvalidResponse);
}

#[tokio::test]
async fn step_up_insufficient_claims_becomes_downstream_challenge() {
    let rig = Rig::new("oauth_exchange_stepup").await;
    let fake = fake().await;
    let url = fake.token_url().unwrap();
    let srv = exchange_server(None, "alpha", &url, "api://mcp", ExchangeProfile::Rfc8693);
    let client = rig.exchange().await;
    let claims = r#"{"access_token":{"acrs":{"essential":true,"value":"c1"}}}"#;

    fake.configure(|c| {
        c.token_error = Some("insufficient_claims".to_owned());
        c.token_error_extra
            .insert("claims".to_owned(), json!(claims));
        c.token_error_extra
            .insert("error_description".to_owned(), json!("leaks idp internals"));
    });
    let challenge = client
        .token(&srv, &subject("s1"), Some(&creds()))
        .await
        .unwrap_err();
    assert_eq!(
        challenge,
        SubjectExchangeError::StepUp {
            claims: claims.to_owned()
        }
    );
    assert!(!format!("{challenge:?}{challenge}").contains("leaks idp internals"));

    fake.configure(|c| {
        c.token_error = Some("interaction_required".to_owned());
        c.token_error_extra
            .insert("claims".to_owned(), json!("bad\u{7}claims"));
    });
    assert_eq!(
        client
            .token(&srv, &subject("s1"), Some(&creds()))
            .await
            .unwrap_err(),
        SubjectExchangeError::SubjectRejected {
            error: Some("interaction_required".to_owned())
        },
        "a claims challenge with control characters is not forwarded"
    );

    for (code, expected) in [
        (
            "invalid_grant",
            SubjectExchangeError::SubjectRejected {
                error: Some("invalid_grant".to_owned()),
            },
        ),
        (
            "invalid_client",
            SubjectExchangeError::Misconfigured {
                error: Some("invalid_client".to_owned()),
            },
        ),
        (
            "invalid_target",
            SubjectExchangeError::Misconfigured {
                error: Some("invalid_target".to_owned()),
            },
        ),
    ] {
        fake.configure(|c| {
            c.token_error = Some(code.to_owned());
            c.token_error_extra.clear();
        });
        assert_eq!(
            client
                .token(&srv, &subject("s1"), Some(&creds()))
                .await
                .unwrap_err(),
            expected
        );
    }
    let before = fake.token_requests();
    fake.configure(|c| c.token_error = None);
    client
        .token(&srv, &subject("s1"), Some(&creds()))
        .await
        .unwrap();
    assert_eq!(
        fake.token_requests(),
        before + 1,
        "a refusal is never cached"
    );
}

#[tokio::test]
async fn idjag_two_step_exchange_against_fake_idp_and_resource_as() {
    let rig = Rig::new("oauth_idjag").await;
    let idp = fake().await;
    let resource = resource_as().await;
    let org = OrgId::new(Ulid::new());
    let (user, server_id) = (UserId::new(Ulid::new()), McpServerId::new(Ulid::new()));
    let srv = idjag_server(
        Some(org),
        &idp.token_url().unwrap(),
        &resource.token_url().unwrap(),
        ClientAuthMethod::ClientSecretBasic,
    );
    let client = rig.idjag().await;

    let token = client
        .token(user, server_id, &srv, &subject("login-id-token"), &creds())
        .await
        .unwrap();
    assert_eq!(token.value.expose(), FIRST_TOKEN);

    let leg_one = &idp.requests()[0];
    assert_eq!(
        leg_one.field("grant_type"),
        Some("urn:ietf:params:oauth:grant-type:token-exchange")
    );
    assert_eq!(
        leg_one.field("requested_token_type"),
        Some("urn:ietf:params:oauth:token-type:id-jag")
    );
    assert_eq!(leg_one.field("subject_token"), Some("login-id-token"));
    assert_eq!(
        leg_one.field("subject_token_type"),
        Some(TOKEN_TYPE_ID_TOKEN)
    );
    assert_eq!(leg_one.field("resource"), Some("https://api.example.test"));
    assert_eq!(leg_one.field("audience"), Some("https://as.example.test"));
    let idp_basic = format!(
        "Basic {}",
        STANDARD.encode(format!("{CLIENT_ID}:s3cret%2Fwith%2Bspecials"))
    );
    assert_eq!(leg_one.authorization.as_deref(), Some(idp_basic.as_str()));

    let leg_two = &resource.requests()[0];
    assert_eq!(
        leg_two.field("grant_type"),
        Some("urn:ietf:params:oauth:grant-type:jwt-bearer")
    );
    assert_eq!(leg_two.field("assertion"), Some("idjag-1"));
    let resource_basic = format!(
        "Basic {}",
        STANDARD.encode(format!("{RESOURCE_CLIENT_ID}:s3cret%2Fwith%2Bspecials"))
    );
    assert_eq!(
        leg_two.authorization.as_deref(),
        Some(resource_basic.as_str())
    );
    assert_eq!(leg_two.field("subject_token"), None);

    client
        .token(user, server_id, &srv, &subject("login-id-token"), &creds())
        .await
        .unwrap();
    assert_eq!((idp.token_requests(), resource.token_requests()), (1, 1));

    let rotated = client
        .token(
            user,
            server_id,
            &srv,
            &subject("renewed-id-token"),
            &creds(),
        )
        .await
        .unwrap();
    assert_ne!(
        rotated.value.expose(),
        FIRST_TOKEN,
        "a new subject token exchanges again"
    );
    assert_eq!((idp.token_requests(), resource.token_requests()), (2, 2));
}

#[tokio::test]
async fn idjag_tokens_are_per_user_sealed_and_dropped_by_forget() {
    let rig = Rig::new("oauth_idjag_forget").await;
    let (idp, resource) = (fake().await, resource_as().await);
    let org = OrgId::new(Ulid::new());
    let (alice, bob) = (UserId::new(Ulid::new()), UserId::new(Ulid::new()));
    let server_id = McpServerId::new(Ulid::new());
    let srv = idjag_server(
        Some(org),
        &idp.token_url().unwrap(),
        &resource.token_url().unwrap(),
        ClientAuthMethod::ClientSecretBasic,
    );
    let client = rig.idjag().await;

    let a = client
        .token(alice, server_id, &srv, &subject("same"), &creds())
        .await
        .unwrap();
    let b = client
        .token(bob, server_id, &srv, &subject("same"), &creds())
        .await
        .unwrap();
    assert_ne!(
        a.value.expose(),
        b.value.expose(),
        "users never share a token"
    );

    let id = user_token_flow_id(alice, server_id);
    let sealed = rig.value_of(&rig.flow_key(&id)).await;
    assert!(!sealed.is_empty() && !contains(&sealed, a.value.expose()));
    assert_eq!(rig.stored_keys().await.len(), 2);

    client.forget(alice, server_id).await.unwrap();
    assert_eq!(rig.stored_keys().await.len(), 1);
    let after = client
        .token(alice, server_id, &srv, &subject("same"), &creds())
        .await
        .unwrap();
    assert_ne!(after.value.expose(), a.value.expose());
    let still = client
        .token(bob, server_id, &srv, &subject("same"), &creds())
        .await
        .unwrap();
    assert_eq!(still.value.expose(), b.value.expose());
}

#[tokio::test]
async fn idjag_refusals_and_malformed_assertions_are_classified_and_not_cached() {
    let rig = Rig::new("oauth_idjag_refusals").await;
    let (idp, resource) = (fake().await, resource_as().await);
    let (user, server_id) = (UserId::new(Ulid::new()), McpServerId::new(Ulid::new()));
    let srv = idjag_server(
        None,
        &idp.token_url().unwrap(),
        &resource.token_url().unwrap(),
        ClientAuthMethod::ClientSecretBasic,
    );
    let client = rig.idjag().await;

    idp.configure(|c| {
        c.token_extra.insert(
            "issued_token_type".to_owned(),
            json!("urn:ietf:params:oauth:token-type:access_token"),
        );
    });
    assert_eq!(
        client
            .token(user, server_id, &srv, &subject("s"), &creds())
            .await
            .unwrap_err(),
        SubjectExchangeError::InvalidResponse
    );
    assert_eq!(
        resource.token_requests(),
        0,
        "leg two never sees an assertion of the wrong type"
    );

    idp.configure(|c| c.token_extra.clear());
    resource.configure(|c| c.token_error = Some("invalid_client".to_owned()));
    assert_eq!(
        client
            .token(user, server_id, &srv, &subject("s"), &creds())
            .await
            .unwrap_err(),
        SubjectExchangeError::Misconfigured {
            error: Some("invalid_client".to_owned())
        }
    );

    resource.configure(|c| c.token_error = None);
    idp.configure(|c| c.token_error = Some("invalid_grant".to_owned()));
    assert_eq!(
        client
            .token(user, server_id, &srv, &subject("s"), &creds())
            .await
            .unwrap_err(),
        SubjectExchangeError::SubjectRejected {
            error: Some("invalid_grant".to_owned())
        }
    );

    idp.configure(|c| c.token_error = None);
    let ok = client
        .token(user, server_id, &srv, &subject("s"), &creds())
        .await
        .unwrap();
    assert!(!ok.value.expose().is_empty());

    let plain = server(
        None,
        "plain",
        &idp.token_url().unwrap(),
        ClientAuthMethod::ClientSecretBasic,
    );
    assert_eq!(
        client
            .token(user, server_id, &plain, &subject("s"), &creds())
            .await
            .unwrap_err(),
        SubjectExchangeError::NotApplicable
    );
}

#[tokio::test]
async fn live_okta_or_entra_token_exchange() {
    let Some(settings) = live::require(
        "infra_mcp::oauth::live_okta_or_entra_token_exchange",
        &[
            "LITELLM_TEST_IDP_EXCHANGE_URL",
            "LITELLM_TEST_IDP_CLIENT_ID",
            "LITELLM_TEST_IDP_CLIENT_SECRET",
            "LITELLM_TEST_IDP_SUBJECT_TOKEN",
        ],
    )
    .unwrap() else {
        return;
    };
    let endpoint = settings["LITELLM_TEST_IDP_EXCHANGE_URL"].clone();
    let client_id = settings["LITELLM_TEST_IDP_CLIENT_ID"].clone();
    let secret = settings["LITELLM_TEST_IDP_CLIENT_SECRET"].clone();
    let subject_token = settings["LITELLM_TEST_IDP_SUBJECT_TOKEN"].clone();
    let rig = Rig::new("oauth_exchange_live").await;
    let endpoint = Url::parse(&endpoint).unwrap();
    let audience = live::optional("LITELLM_TEST_IDP_AUDIENCE").unwrap_or_default();
    let profile = if live::optional("LITELLM_TEST_IDP_PROFILE").as_deref() == Some("entra_obo") {
        ExchangeProfile::EntraObo
    } else {
        ExchangeProfile::Rfc8693
    };
    let srv = exchange_server(None, "live", &endpoint, &audience, profile);
    let client = TokenExchangeClient::new(
        http_with(UrlPolicy::default(), Duration::from_secs(15)),
        rig.flows(),
        rig.sealer().await,
        Lock::Redis(rig.lock()),
        rig.clock.clone(),
        token_config(),
    );
    let creds = ClientCreds::new(client_id, Some(SecretValue::new(secret)));
    let token = client
        .token(&srv, &subject(&subject_token), Some(&creds))
        .await
        .unwrap();
    assert!(!token.value.expose().is_empty());
}

#[tokio::test]
async fn idjag_concurrent_callers_with_different_subjects_never_share_a_token() {
    let rig = Rig::new("oauth_idjag_concurrent").await;
    let (idp, resource) = (fake().await, resource_as().await);
    idp.configure(|c| c.token_delay = Duration::from_millis(150));
    let (user, server_id) = (UserId::new(Ulid::new()), McpServerId::new(Ulid::new()));
    let srv = idjag_server(
        None,
        &idp.token_url().unwrap(),
        &resource.token_url().unwrap(),
        ClientAuthMethod::ClientSecretBasic,
    );
    let client = rig.idjag().await;
    let (first, second) = (subject("subject-one"), subject("subject-two"));
    let own = creds();

    let (a, b) = tokio::join!(
        client.token(user, server_id, &srv, &first, &own),
        client.token(user, server_id, &srv, &second, &own),
    );
    let (a, b) = (a.unwrap(), b.unwrap());
    assert_ne!(a.value.expose(), b.value.expose());
    let mut presented: Vec<String> = idp
        .requests()
        .iter()
        .filter_map(|r| r.field("subject_token").map(str::to_owned))
        .collect();
    presented.sort();
    assert_eq!(presented, ["subject-one", "subject-two"]);
}

#[tokio::test]
async fn unstored_exchange_returns_the_tokens_checks_state_and_issuer_and_stores_nothing() {
    let env = CodeEnv::new("oauth_code_unstored").await;
    let mut t = env
        .target("bridged", binding(BindingMode::Disabled), Vec::new())
        .await;
    t.def.auth = UpstreamAuth::OauthDelegate { dcr_bridge: true };
    let client = env.client(Lock::Redis(env.rig.lock())).await;
    let alice = env.user(ALICE).await;

    let callback = env.authorize(&client, &t, &alice).await;
    let missing = client
        .exchange_unstored(&t.up(), &alice, &callback.code, &callback.state, None)
        .await;
    assert_eq!(missing.unwrap_err(), ExchangeError::MissingIssuer);
    assert_eq!(env.grant_requests("authorization_code"), 0);

    let callback = env.authorize(&client, &t, &alice).await;
    let grant = client
        .exchange_unstored(
            &t.up(),
            &alice,
            &callback.code,
            &callback.state,
            callback.iss.as_deref(),
        )
        .await
        .unwrap();
    assert_eq!(grant.access_token.expose(), FIRST_TOKEN);
    assert!(grant.refresh_token.is_some());
    assert_eq!(env.grant_requests("authorization_code"), 1);
    let request = env.fake.requests().pop().unwrap();
    assert!(
        request
            .field("code_verifier")
            .is_some_and(|v| v.len() >= 43)
    );
    assert!(
        env.stored(&t, &alice).await.is_none(),
        "nothing of a bridged authorization is stored"
    );

    let replay = client
        .exchange_unstored(
            &t.up(),
            &alice,
            &callback.code,
            &callback.state,
            callback.iss.as_deref(),
        )
        .await;
    assert_eq!(replay.unwrap_err(), ExchangeError::InvalidState);

    let bob = env.user("bob@example.test").await;
    let callback = env.authorize(&client, &t, &alice).await;
    let stolen = client
        .exchange_unstored(
            &t.up(),
            &bob,
            &callback.code,
            &callback.state,
            callback.iss.as_deref(),
        )
        .await;
    assert_eq!(
        stolen.unwrap_err(),
        ExchangeError::InvalidState,
        "the state is bound to the user it started for"
    );
    env.close().await;
}

#[tokio::test]
async fn unstored_refresh_rotates_for_the_holder_and_reports_a_revoked_grant() {
    let env = CodeEnv::new("oauth_code_unstored_refresh").await;
    let mut t = env
        .target("renewed", binding(BindingMode::Disabled), Vec::new())
        .await;
    t.def.auth = UpstreamAuth::OauthDelegate { dcr_bridge: true };
    let client = env.client(Lock::Redis(env.rig.lock())).await;
    let alice = env.user(ALICE).await;
    let callback = env.authorize(&client, &t, &alice).await;
    let first = client
        .exchange_unstored(
            &t.up(),
            &alice,
            &callback.code,
            &callback.state,
            callback.iss.as_deref(),
        )
        .await
        .unwrap();
    let presented = first.refresh_token.clone().unwrap();

    let next = client.refresh_unstored(&t.up(), &presented).await.unwrap();
    assert_eq!(env.grant_requests("refresh_token"), 1);
    assert_ne!(next.access_token.expose(), first.access_token.expose());
    assert_ne!(
        next.refresh_token.as_ref().map(|t| t.expose().to_owned()),
        Some(presented.expose().to_owned()),
        "the upstream rotated the refresh token"
    );
    assert!(env.stored(&t, &alice).await.is_none());

    env.fake.revoke_refresh_tokens();
    let revoked = client.refresh_unstored(&t.up(), &presented).await;
    assert_eq!(
        revoked.unwrap_err(),
        ExchangeError::Rejected {
            error: Some("invalid_grant".to_owned())
        }
    );

    env.close().await;
}

/// The upstream half of a server draft's OAuth flow (design §8.10.15) against the fake
/// authorization server: discovery from the server's own URL, registration forwarded, the S256
/// authorization and a redemption that stores nothing.
mod draft_relay {
    use litellm_infra_mcp::oauth::DraftRelayClient;
    use litellm_ports::mcp_server_ops::{
        DraftUpstream, FlowClient, FlowTarget, RelayFault, UpstreamRegistration,
    };

    use super::*;

    type Relay = DraftRelayClient<RedisFlowStore, FakeIdTokenVerifier, Store, Lock>;

    async fn relay(env: &CodeEnv) -> Relay {
        let client = env.client(Lock::Redis(env.rig.lock())).await;
        DraftRelayClient::new(http(loopback()), env.rig.flows(), client)
    }

    fn draft(env: &CodeEnv, auth: UpstreamAuth) -> McpServerDef {
        let mut def = server(
            None,
            "draft_server",
            &env.fake.token_url().unwrap(),
            ClientAuthMethod::None,
        );
        def.url = Some(env.fake.base().unwrap());
        def.auth = auth;
        def
    }

    fn registration() -> UpstreamRegistration {
        UpstreamRegistration {
            client_name: "Draft".to_owned(),
            redirect_uris: vec![redirect().to_string()],
            grant_types: vec!["authorization_code".to_owned(), "refresh_token".to_owned()],
            response_types: vec!["code".to_owned()],
            token_endpoint_auth_method: "none".to_owned(),
            application_type: Some("native".to_owned()),
        }
    }

    #[tokio::test]
    async fn registration_is_forwarded_to_the_authorization_server_the_server_names() {
        let env = CodeEnv::new("oauth_draft_register").await;
        let relay = relay(&env).await;
        let def = draft(&env, UpstreamAuth::OauthDelegate { dcr_bridge: false });
        let client = relay.register(&def, &registration()).await.unwrap();
        assert_eq!(client.client_id, CLIENT_ID);
        assert_eq!(client.issuer, env.fake.base().unwrap());
        assert!(client.client_secret.is_none());
        assert_eq!(client.token_endpoint_auth_method.as_deref(), Some("none"));
        assert_eq!(client.redirect_uris, [redirect().to_string()]);
        assert_eq!(
            env.fake.registrations(),
            vec![json!({
                "client_name": "Draft",
                "redirect_uris": [redirect().to_string()],
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
                "application_type": "native",
            })],
            "the metadata goes upstream as given, with the gateway's own redirect"
        );
        let shown = format!("{client:?}");
        assert!(
            !shown.contains("registration-access-secret"),
            "the registration management credentials are never kept: {shown}"
        );
        env.close().await;
    }

    #[tokio::test]
    async fn a_confidential_registration_keeps_its_secret_out_of_debug_output() {
        let env = CodeEnv::new("oauth_draft_secret").await;
        env.fake.configure_registration(|behavior| {
            behavior.reply = Some(json!({
                "client_id": "confidential-1",
                "client_secret": "registered-secret-xyz",
                "client_secret_expires_at": 1_900_000_000,
                "token_endpoint_auth_method": "client_secret_basic",
            }));
        });
        let relay = relay(&env).await;
        let def = draft(&env, UpstreamAuth::OauthDelegate { dcr_bridge: false });
        let client = relay.register(&def, &registration()).await.unwrap();
        assert_eq!(
            client.client_secret.as_ref().map(SecretValue::expose),
            Some("registered-secret-xyz")
        );
        assert_eq!(
            client.secret_expires_at,
            Some(Timestamp::from_second(1_900_000_000).unwrap())
        );
        assert!(!format!("{client:?}").contains("registered-secret-xyz"));
        env.close().await;
    }

    #[tokio::test]
    async fn registration_refusals_are_classified_without_the_upstreams_text() {
        let cases: [(u16, serde_json::Value, RelayFault); 6] = [
            (
                400,
                json!({"error": "invalid_redirect_uri", "error_description": "bad uri"}),
                RelayFault::Rejected {
                    code: "invalid_redirect_uri".to_owned(),
                    description: Some("bad uri".to_owned()),
                },
            ),
            (403, json!({}), RelayFault::Refused(403)),
            (401, json!("nope"), RelayFault::Refused(401)),
            (
                500,
                json!({"error": "server_error"}),
                RelayFault::UpstreamFault("server_error".to_owned()),
            ),
            (
                400,
                json!({"error": "invalid_target"}),
                RelayFault::UpstreamFault("invalid_target".to_owned()),
            ),
            (
                201,
                json!({"client_secret": "x"}),
                RelayFault::UpstreamFault("the registration reply has no client_id".to_owned()),
            ),
        ];
        for (status, reply, expected) in cases {
            let env = CodeEnv::new("oauth_draft_refusals").await;
            env.fake.configure_registration(|behavior| {
                behavior.status = status;
                behavior.reply = Some(reply.clone());
            });
            let def = draft(&env, UpstreamAuth::OauthDelegate { dcr_bridge: false });
            let refused = relay(&env).await.register(&def, &registration()).await;
            assert_eq!(refused.unwrap_err(), expected, "status {status}");
            env.close().await;
        }
    }

    #[tokio::test]
    async fn no_registration_endpoint_and_hostile_endpoints_register_nothing() {
        let env = CodeEnv::new("oauth_draft_no_endpoint").await;
        let def = draft(&env, UpstreamAuth::OauthDelegate { dcr_bridge: false });
        env.fake.configure(|c| {
            c.metadata_overrides
                .insert("registration_endpoint".to_owned(), serde_json::Value::Null);
        });
        assert_eq!(
            relay(&env)
                .await
                .register(&def, &registration())
                .await
                .unwrap_err(),
            RelayFault::NoRegistration
        );
        env.close().await;

        let hostile = CodeEnv::new("oauth_draft_hostile").await;
        hostile.fake.configure(|c| {
            c.metadata_overrides.insert(
                "registration_endpoint".to_owned(),
                json!("https://evil.example/register"),
            );
        });
        let def = draft(&hostile, UpstreamAuth::OauthDelegate { dcr_bridge: false });
        assert!(matches!(
            relay(&hostile)
                .await
                .register(&def, &registration())
                .await
                .unwrap_err(),
            RelayFault::UpstreamFault(_)
        ));
        assert!(hostile.fake.registrations().is_empty());
        hostile.close().await;

        let not_oauth = CodeEnv::new("oauth_draft_not_oauth").await;
        let def = draft(&not_oauth, UpstreamAuth::None);
        assert_eq!(
            relay(&not_oauth)
                .await
                .register(&def, &registration())
                .await
                .unwrap_err(),
            RelayFault::NotOAuth
        );
        assert_eq!(not_oauth.fake.metadata_requests(), 0);
        not_oauth.close().await;
    }

    #[tokio::test]
    async fn an_authorization_runs_s256_and_redeems_once_without_storing_anything() {
        let env = CodeEnv::new("oauth_draft_flow").await;
        env.fake.configure(|c| c.require_client_auth = false);
        let relay = relay(&env).await;
        let def = draft(&env, UpstreamAuth::OauthDelegate { dcr_bridge: false });
        let registered = relay.register(&def, &registration()).await.unwrap();
        let alice = env.user(ALICE).await;
        let bob = env.user("bob@example.com").await;
        let draft_id = McpServerId::new(Ulid::new());
        fn flow_target<'a>(
            draft: McpServerId,
            def: &'a McpServerDef,
            user: &'a GatewayUser,
        ) -> FlowTarget<'a> {
            FlowTarget {
                draft,
                user: user.id,
                org: user.org,
                email: user.email.as_deref(),
                def,
            }
        }
        let client = FlowClient {
            issuer: &registered.issuer,
            client_id: &registered.client_id,
            secret: None,
            auth_method: Some("none"),
        };
        let scopes = vec!["mcp.read".to_owned()];
        let url = relay
            .authorize(
                &flow_target(draft_id, &def, &alice),
                &client,
                &redirect(),
                &scopes,
            )
            .await
            .unwrap();
        let sent = query_of(&url);
        assert_eq!(param(&sent, "client_id"), Some(CLIENT_ID));
        assert_eq!(param(&sent, "code_challenge_method"), Some("S256"));
        assert_eq!(param(&sent, "redirect_uri"), Some(redirect().as_str()));
        let callback = env.visit(&url).await;
        // Another user cannot redeem it, and a refused attempt still consumes the state.
        assert!(
            relay
                .redeem(
                    &flow_target(draft_id, &def, &bob),
                    &client,
                    &callback.code,
                    &callback.state,
                    callback.iss.as_deref()
                )
                .await
                .is_err()
        );
        let url = relay
            .authorize(
                &flow_target(draft_id, &def, &alice),
                &client,
                &redirect(),
                &scopes,
            )
            .await
            .unwrap();
        let callback = env.visit(&url).await;
        let grant = relay
            .redeem(
                &flow_target(draft_id, &def, &alice),
                &client,
                &callback.code,
                &callback.state,
                callback.iss.as_deref(),
            )
            .await
            .unwrap();
        assert_eq!(grant.access.expose(), FIRST_TOKEN);
        assert_eq!(grant.scopes, ["mcp.read"]);
        let replay = relay
            .redeem(
                &flow_target(draft_id, &def, &alice),
                &client,
                &callback.code,
                &callback.state,
                callback.iss.as_deref(),
            )
            .await;
        assert!(replay.is_err(), "the state is single use");
        let stored = env
            .store()
            .await
            .get(alice.id, draft_id, UserCredentialKind::OAuth)
            .await
            .unwrap();
        assert!(stored.is_none(), "a draft's flow stores no credential");
        env.close().await;
    }

    /// The console page the draft flow sends (user ruling 2026-12-05): the code exchange sends the
    /// very redirect the authorization sent, which the flow parked with its state and verifier.
    #[tokio::test]
    async fn the_code_exchange_sends_the_console_callback_the_authorization_sent() {
        let env = CodeEnv::new("oauth_draft_console_callback").await;
        env.fake.configure(|c| c.require_client_auth = false);
        let relay = relay(&env).await;
        let def = draft(&env, UpstreamAuth::OauthDelegate { dcr_bridge: false });
        let console = Url::parse("https://gateway.example/ui/mcp/oauth/callback").unwrap();
        let mut request = registration();
        request.redirect_uris = vec![console.to_string()];
        let registered = relay.register(&def, &request).await.unwrap();
        let alice = env.user(ALICE).await;
        let target = FlowTarget {
            draft: McpServerId::new(Ulid::new()),
            user: alice.id,
            org: alice.org,
            email: alice.email.as_deref(),
            def: &def,
        };
        let client = FlowClient {
            issuer: &registered.issuer,
            client_id: &registered.client_id,
            secret: None,
            auth_method: Some("none"),
        };
        let url = relay
            .authorize(&target, &client, &console, &["mcp.read".to_owned()])
            .await
            .unwrap();
        assert_eq!(
            param(&query_of(&url), "redirect_uri"),
            Some(console.as_str())
        );
        let callback = env.visit(&url).await;
        relay
            .redeem(
                &target,
                &client,
                &callback.code,
                &callback.state,
                callback.iss.as_deref(),
            )
            .await
            .unwrap();
        let exchange = env.fake.requests().pop().unwrap();
        assert_eq!(exchange.field("redirect_uri"), Some(console.as_str()));
        assert_eq!(exchange.field("code"), Some(callback.code.as_str()));
        env.close().await;
    }

    #[tokio::test]
    async fn a_missing_issuer_on_the_callback_is_refused_and_s256_is_required() {
        let env = CodeEnv::new("oauth_draft_issuer").await;
        env.fake.configure(|c| c.require_client_auth = false);
        let relay = relay(&env).await;
        let def = draft(&env, UpstreamAuth::TruePassthrough);
        let registered = relay.register(&def, &registration()).await.unwrap();
        let alice = env.user(ALICE).await;
        let target = FlowTarget {
            draft: McpServerId::new(Ulid::new()),
            user: alice.id,
            org: alice.org,
            email: None,
            def: &def,
        };
        let client = FlowClient {
            issuer: &registered.issuer,
            client_id: &registered.client_id,
            secret: None,
            auth_method: None,
        };
        let url = relay
            .authorize(&target, &client, &redirect(), &[])
            .await
            .unwrap();
        let callback = env.visit(&url).await;
        assert!(
            relay
                .redeem(&target, &client, &callback.code, &callback.state, None)
                .await
                .is_err()
        );
        let weak = CodeEnv::new("oauth_draft_weak_pkce").await;
        weak.fake.configure(|c| {
            c.metadata_overrides.insert(
                "code_challenge_methods_supported".to_owned(),
                json!(["plain"]),
            );
        });
        let weak_def = draft(&weak, UpstreamAuth::OauthDelegate { dcr_bridge: false });
        let weak_relay = self::relay(&weak).await;
        let weak_user = weak.user(ALICE).await;
        let weak_target = FlowTarget {
            draft: McpServerId::new(Ulid::new()),
            user: weak_user.id,
            org: weak_user.org,
            email: None,
            def: &weak_def,
        };
        let weak_issuer = weak.fake.base().unwrap();
        let weak_client = FlowClient {
            issuer: &weak_issuer,
            client_id: "any",
            secret: None,
            auth_method: None,
        };
        assert_eq!(
            weak_relay
                .authorize(&weak_target, &weak_client, &redirect(), &[])
                .await
                .unwrap_err(),
            RelayFault::Unsupported("S256 PKCE support")
        );
        assert!(weak.fake.authorizations().is_empty());
        weak.close().await;
        env.close().await;
    }
}
