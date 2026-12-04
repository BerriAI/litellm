use std::collections::{BTreeSet, HashMap};
use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use jiff::Timestamp;
use litellm_app::OsSecretRng;
use litellm_app::oauth::authorize::BridgedGrant;
use litellm_app::oauth::authorize::{
    AuthorizeService, ConnectServer, ResourceAuth, ResourceDirectory, TeamChoice,
    UpstreamAuthError, UpstreamAuthorizer, UserTeams,
};
use litellm_app::oauth::bridge::BridgeService;
use litellm_app::oauth::envelope::BridgeEnvelopes;
use litellm_app::oauth::grants::GrantService;
use litellm_app::oauth::registration::RegistrationService;
use litellm_app::oauth::{OAuthConfig, OAuthError, SharedKeys};
use litellm_domain::ids::{McpServerId, OAuthClientId, OAuthGrantId, TeamId, UserId};
use litellm_domain::mcp::session::RouteScope;
use litellm_domain::oauth::client::RegisteredClient;
use litellm_domain::oauth::grant::{RefreshOutcome, classify_refresh, refresh_ttl};
use litellm_domain::oauth::redirect::{OriginPattern, RedirectPolicy};
use litellm_infra_identity::{GatewayKeys, GatewayTokenSigner, GatewayTokenVerifier};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::media::{DocumentFetcher, FetchError, FetchScope, FetchedDocument};
use litellm_ports::oauth::{
    GrantRecord, GrantRepo, GrantSummary, OAuthClientRepo, OAuthStoreError,
};
use litellm_ports::secrets::{EnvelopeError, SubkeyPurpose, SubkeySource};
use litellm_ports::sessions::{FlowKind, FlowStore, SessionStoreError};
use litellm_util::jws::SigningKey;
use litellm_util::secret::SecretValue;
use ulid::Ulid;
use url::Url;
use zeroize::Zeroizing;

pub const BASE: &str = "https://gw.example.test";
pub const REDIRECT: &str = "http://127.0.0.1:7777/callback";

#[derive(Clone)]
pub struct TestClock(pub Arc<Mutex<Timestamp>>);

impl TestClock {
    pub fn new() -> TestClock {
        TestClock(Arc::new(Mutex::new(
            Timestamp::from_second(1_800_000_000).unwrap(),
        )))
    }

    pub fn advance(&self, by: Duration) {
        let mut now = self.0.lock().unwrap();
        *now = now
            .checked_add(jiff::SignedDuration::try_from(by).unwrap())
            .unwrap();
    }
}

impl Clock for TestClock {
    fn now(&self) -> Timestamp {
        *self.0.lock().unwrap()
    }
}

pub struct Ids;

impl IdGen for Ids {
    fn ulid(&self) -> Ulid {
        Ulid::new()
    }
}

/// A stored value and, when the store has a clock, the instant it stops being served.
type FlowRows = Arc<Mutex<HashMap<(String, String), (Vec<u8>, Option<Timestamp>)>>>;

#[derive(Clone, Default)]
pub struct MemFlows {
    rows: FlowRows,
    clock: Option<TestClock>,
}

fn kind_name(kind: FlowKind) -> String {
    format!("{kind:?}")
}

impl MemFlows {
    /// A store that stops serving a value once its time-to-live has passed on `clock`.
    pub fn with_clock(clock: TestClock) -> MemFlows {
        MemFlows {
            rows: FlowRows::default(),
            clock: Some(clock),
        }
    }

    fn live(&self, expires: Option<Timestamp>) -> bool {
        match (&self.clock, expires) {
            (Some(clock), Some(at)) => clock.now() < at,
            _ => true,
        }
    }

    pub fn holds(&self, kind: FlowKind) -> usize {
        let name = kind_name(kind);
        self.rows
            .lock()
            .unwrap()
            .keys()
            .filter(|(k, _)| *k == name)
            .count()
    }

    /// Every stored value of every kind, for secret-leak scans.
    pub fn dump(&self) -> Vec<Vec<u8>> {
        self.rows
            .lock()
            .unwrap()
            .values()
            .map(|(value, _)| value.clone())
            .collect()
    }
}

impl FlowStore for MemFlows {
    async fn put(
        &self,
        kind: FlowKind,
        id: &str,
        value: &[u8],
        ttl: Duration,
    ) -> Result<(), SessionStoreError> {
        let expires = self.clock.as_ref().and_then(|clock| {
            jiff::SignedDuration::try_from(ttl)
                .ok()
                .and_then(|ttl| clock.now().checked_add(ttl).ok())
        });
        self.rows
            .lock()
            .unwrap()
            .insert((kind_name(kind), id.to_owned()), (value.to_vec(), expires));
        Ok(())
    }

    async fn take(&self, kind: FlowKind, id: &str) -> Result<Option<Vec<u8>>, SessionStoreError> {
        let taken = self
            .rows
            .lock()
            .unwrap()
            .remove(&(kind_name(kind), id.to_owned()));
        Ok(taken.and_then(|(value, expires)| self.live(expires).then_some(value)))
    }

    async fn peek(&self, kind: FlowKind, id: &str) -> Result<Option<Vec<u8>>, SessionStoreError> {
        let found = self
            .rows
            .lock()
            .unwrap()
            .get(&(kind_name(kind), id.to_owned()))
            .cloned();
        Ok(found.and_then(|(value, expires)| self.live(expires).then_some(value)))
    }
}

#[derive(Clone, Default)]
pub struct MemClients(Arc<Mutex<HashMap<OAuthClientId, RegisteredClient>>>);

impl OAuthClientRepo for MemClients {
    async fn create(&self, client: &RegisteredClient) -> Result<(), OAuthStoreError> {
        self.0
            .lock()
            .unwrap()
            .insert(client.client_id, client.clone());
        Ok(())
    }

    async fn upsert(&self, client: &RegisteredClient) -> Result<(), OAuthStoreError> {
        self.create(client).await
    }

    async fn get(&self, id: OAuthClientId) -> Result<Option<RegisteredClient>, OAuthStoreError> {
        Ok(self.0.lock().unwrap().get(&id).cloned())
    }

    async fn touch_used(&self, _: OAuthClientId, _: Timestamp) -> Result<(), OAuthStoreError> {
        Ok(())
    }

    async fn delete(&self, id: OAuthClientId) -> Result<bool, OAuthStoreError> {
        Ok(self.0.lock().unwrap().remove(&id).is_some())
    }
}

#[derive(Clone)]
pub struct MemGrants {
    families: Arc<Mutex<HashMap<OAuthGrantId, GrantRecord>>>,
}

impl MemGrants {
    pub fn new() -> MemGrants {
        MemGrants {
            families: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn stored_hashes(&self) -> Vec<[u8; 32]> {
        self.families
            .lock()
            .unwrap()
            .values()
            .flat_map(|record| {
                std::iter::once(record.row.current_refresh_hash)
                    .chain(record.row.retired_refresh_hashes.iter().copied())
            })
            .collect()
    }
}

impl GrantRepo for MemGrants {
    async fn create(&self, grant: &GrantRecord) -> Result<(), OAuthStoreError> {
        self.families
            .lock()
            .unwrap()
            .insert(grant.id, grant.clone());
        Ok(())
    }

    async fn rotate(
        &self,
        family: OAuthGrantId,
        presented: &[u8; 32],
        new_hash: &[u8; 32],
        now: Timestamp,
    ) -> Result<RefreshOutcome, OAuthStoreError> {
        let mut families = self.families.lock().unwrap();
        let Some(record) = families.get_mut(&family) else {
            return Ok(RefreshOutcome::ReuseDetected);
        };
        let outcome = classify_refresh(presented, &record.row, now);
        match outcome {
            RefreshOutcome::Rotated => {
                let old = record.row.current_refresh_hash;
                record.row.retired_refresh_hashes.push(old);
                record.row.current_refresh_hash = *new_hash;
                record.row.refresh_expires_at = now
                    .checked_add(jiff::SignedDuration::try_from(refresh_ttl(record.kind)).unwrap())
                    .unwrap();
            }
            RefreshOutcome::ReuseDetected => record.row.revoked = true,
            RefreshOutcome::Expired => {}
        }
        Ok(outcome)
    }

    async fn revoke_family(&self, family: OAuthGrantId) -> Result<bool, OAuthStoreError> {
        let mut families = self.families.lock().unwrap();
        Ok(families.get_mut(&family).is_some_and(|record| {
            let was = record.row.revoked;
            record.row.revoked = true;
            !was
        }))
    }

    async fn revoke_for_user(&self, user: UserId) -> Result<u64, OAuthStoreError> {
        let mut count = 0;
        for record in self.families.lock().unwrap().values_mut() {
            if record.user == user && !record.row.revoked {
                record.row.revoked = true;
                count += 1;
            }
        }
        Ok(count)
    }

    async fn list(&self, _: UserId) -> Result<Vec<GrantSummary>, OAuthStoreError> {
        Ok(Vec::new())
    }

    async fn get_by_hash(&self, hash: &[u8; 32]) -> Result<Option<GrantRecord>, OAuthStoreError> {
        Ok(self
            .families
            .lock()
            .unwrap()
            .values()
            .find(|record| {
                record.row.current_refresh_hash == *hash
                    || record.row.retired_refresh_hashes.contains(hash)
            })
            .cloned())
    }

    async fn get(&self, family: OAuthGrantId) -> Result<Option<GrantRecord>, OAuthStoreError> {
        Ok(self.families.lock().unwrap().get(&family).cloned())
    }
}

pub struct FixedKeys;

impl SubkeySource for FixedKeys {
    fn subkeys(&self, purpose: SubkeyPurpose) -> Result<Vec<Zeroizing<[u8; 32]>>, EnvelopeError> {
        let mut key = [7_u8; 32];
        key[0] = u8::try_from(purpose.name().len()).unwrap_or(0);
        Ok(vec![Zeroizing::new(key)])
    }
}

pub fn shared_keys() -> SharedKeys {
    SharedKeys(Arc::new(FixedKeys))
}

#[derive(Clone)]
pub struct Teams(pub Vec<TeamChoice>);

impl UserTeams for Teams {
    fn teams(&self, _: UserId) -> impl Future<Output = Result<Vec<TeamChoice>, OAuthError>> + Send {
        let teams = self.0.clone();
        async move { Ok(teams) }
    }
}

#[derive(Clone)]
pub struct Resources;

impl ResourceDirectory for Resources {
    /// `ops` is a server of the organization the teams belong to: nobody without a team sees it.
    fn exists(&self, scope: &RouteScope, teams: &[TeamId]) -> bool {
        self.public(scope)
            || (matches!(scope, RouteScope::Server(name) if name == "ops") && !teams.is_empty())
    }

    fn public(&self, scope: &RouteScope) -> bool {
        matches!(scope, RouteScope::Aggregate | RouteScope::Proxy)
            || matches!(scope, RouteScope::Server(name) if name == "files")
    }

    fn auth(&self, _: &RouteScope) -> ResourceAuth {
        ResourceAuth::Gateway
    }
}

#[derive(Clone, Default)]
pub struct Upstream {
    pub started: Arc<Mutex<Vec<(McpServerId, String)>>>,
    pub completed: Arc<Mutex<Vec<McpServerId>>>,
    pub needs: Arc<Mutex<Vec<McpServerId>>>,
    /// The name of the one bridged server and its id.
    pub bridge: Arc<Mutex<Option<(String, McpServerId)>>>,
    /// The (code, state) pairs redeemed and the refresh tokens presented for renewal.
    pub redeemed: Arc<Mutex<Vec<(String, String)>>>,
    pub renewed: Arc<Mutex<Vec<String>>>,
    /// When set, redeeming and renewing fail with this.
    pub refuse: Arc<Mutex<Option<UpstreamAuthError>>>,
    /// The names of the servers whose shared upstream client is confidential.
    pub confidential: Arc<Mutex<Vec<String>>>,
}

fn bridged_grant(access: &str, refresh: &str) -> BridgedGrant {
    BridgedGrant {
        access: SecretValue::new(access),
        refresh: Some(SecretValue::new(refresh)),
        expires_at: Timestamp::from_second(1_800_000_000 + 7_200).unwrap(),
        scopes: vec!["read".to_owned()],
    }
}

impl UpstreamAuthorizer for Upstream {
    async fn pending(
        &self,
        _: UserId,
        _: &RouteScope,
    ) -> Result<Vec<ConnectServer>, UpstreamAuthError> {
        Ok(self
            .needs
            .lock()
            .unwrap()
            .iter()
            .map(|id| ConnectServer {
                id: *id,
                name: format!("server-{id}"),
                connected: self.completed.lock().unwrap().contains(id),
            })
            .collect())
    }

    async fn start(
        &self,
        _: UserId,
        server: McpServerId,
        _: &Url,
    ) -> Result<Url, UpstreamAuthError> {
        let state = format!("up-state-{}", self.started.lock().unwrap().len());
        self.started.lock().unwrap().push((server, state.clone()));
        Ok(Url::parse(&format!("https://idp.example.test/authorize?state={state}")).unwrap())
    }

    async fn complete(
        &self,
        _: UserId,
        server: McpServerId,
        _: &str,
        _: &str,
        _: Option<&str>,
    ) -> Result<(), UpstreamAuthError> {
        self.completed.lock().unwrap().push(server);
        Ok(())
    }

    async fn bridged(
        &self,
        _: UserId,
        name: &str,
    ) -> Result<Option<McpServerId>, UpstreamAuthError> {
        Ok(self
            .bridge
            .lock()
            .unwrap()
            .as_ref()
            .filter(|(bridged, _)| bridged == name)
            .map(|(_, id)| *id))
    }

    async fn redeem(
        &self,
        _: UserId,
        _: McpServerId,
        code: &str,
        state: &str,
        _: Option<&str>,
    ) -> Result<BridgedGrant, UpstreamAuthError> {
        self.redeemed
            .lock()
            .unwrap()
            .push((code.to_owned(), state.to_owned()));
        match *self.refuse.lock().unwrap() {
            Some(error) => Err(error),
            None => Ok(bridged_grant("upstream-access-1", "upstream-refresh-1")),
        }
    }

    async fn renew(
        &self,
        _: UserId,
        _: McpServerId,
        refresh: &SecretValue,
    ) -> Result<BridgedGrant, UpstreamAuthError> {
        self.renewed
            .lock()
            .unwrap()
            .push(refresh.expose().to_owned());
        match *self.refuse.lock().unwrap() {
            Some(error) => Err(error),
            None => Ok(bridged_grant("upstream-access-2", "upstream-refresh-2")),
        }
    }

    async fn confidential_client(&self, name: &str) -> Result<bool, UpstreamAuthError> {
        Ok(self.confidential.lock().unwrap().iter().any(|n| n == name))
    }
}

pub struct NoFetch;

impl DocumentFetcher for NoFetch {
    fn fetch<'a>(
        &'a self,
        _: FetchScope,
        _: &'a Url,
        _: u64,
    ) -> futures_util::future::BoxFuture<'a, Result<FetchedDocument, FetchError>> {
        Box::pin(async { Err(FetchError::Failed) })
    }
}

pub type Registration = RegistrationService<MemClients, MemFlows>;
pub type Authorize = AuthorizeService<Registration, MemFlows, Teams, Upstream, Resources>;
pub type Bridge = BridgeService<Registration, MemFlows, Upstream>;

pub struct Rig {
    pub clock: TestClock,
    pub flows: MemFlows,
    pub grants_repo: MemGrants,
    pub registration: Arc<Registration>,
    pub grants: Arc<GrantService<MemGrants>>,
    pub authorize: Authorize,
    pub bridge: Bridge,
    pub envelopes: Arc<BridgeEnvelopes>,
    pub upstream: Upstream,
    pub cfg: Arc<OAuthConfig>,
    pub team: TeamId,
    pub keys: Arc<GatewayKeys>,
}

pub fn rig() -> Rig {
    let clock = TestClock::new();
    let flows = MemFlows::default();
    let base = Url::parse(BASE).unwrap();
    let cfg = Arc::new(OAuthConfig::new(
        base.clone(),
        RedirectPolicy {
            gateway_origin: base,
            trusted_https: vec![OriginPattern::parse("*.trusted.example.test").unwrap()],
            native_callbacks: Vec::new(),
        },
    ));
    let registration = Arc::new(RegistrationService::new(
        MemClients::default(),
        flows.clone(),
        Arc::new(NoFetch),
        Arc::new(Ids),
        Arc::clone(&cfg),
    ));
    let keys = Arc::new(
        GatewayKeys::new(vec![(
            "k1".to_owned(),
            SigningKey::Ed25519(ed25519_dalek::SigningKey::from_bytes(&[5; 32])),
        )])
        .unwrap(),
    );
    let signer = GatewayTokenSigner::new(
        Arc::clone(&keys),
        cfg.issuer(),
        Arc::new(clock.clone()),
        Arc::new(OsSecretRng),
    );
    let verifier = GatewayTokenVerifier::new(Arc::clone(&keys), cfg.issuer());
    let grants_repo = MemGrants::new();
    let grants = Arc::new(GrantService::new(
        grants_repo.clone(),
        Arc::new(signer),
        Arc::new(verifier),
        Arc::new(clock.clone()),
        Arc::new(OsSecretRng),
        Arc::new(Ids),
    ));
    let team = TeamId::new(Ulid::new());
    let upstream = Upstream::default();
    let authorize = AuthorizeService::new(
        Arc::clone(&registration),
        flows.clone(),
        Teams(vec![TeamChoice {
            id: team,
            name: "core".to_owned(),
        }]),
        upstream.clone(),
        Resources,
        shared_keys(),
        Arc::new(OsSecretRng),
        Arc::new(clock.clone()),
        Arc::clone(&cfg),
    );
    let envelopes = Arc::new(BridgeEnvelopes::new(
        Arc::clone(&keys) as Arc<dyn litellm_ports::oauth::EnvelopeJws>,
        shared_keys(),
        Arc::new(clock.clone()),
        Arc::clone(&cfg),
    ));
    let bridge = BridgeService::new(
        Arc::clone(&registration),
        flows.clone(),
        upstream.clone(),
        Arc::clone(&envelopes),
        shared_keys(),
        Arc::new(OsSecretRng),
        Arc::new(clock.clone()),
        Arc::clone(&cfg),
    );
    Rig {
        clock,
        flows,
        grants_repo,
        registration,
        grants,
        authorize,
        bridge,
        envelopes,
        upstream,
        cfg,
        team,
        keys,
    }
}

pub fn scopes_of(raw: &[&str]) -> BTreeSet<litellm_domain::oauth::scope::OAuthScope> {
    raw.iter().map(|s| s.parse().unwrap()).collect()
}
