use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use litellm_app::mcp::credentials::{
    CredError, CredentialConfig, ServerCredentials, SetupLinks, TokenOutcome,
    UserCredentialService,
};
use litellm_domain::ids::{McpServerId, OrgId, UserId};
use litellm_domain::mcp::auth::{DcrMode, DiscoveryMode, StaticScheme, UpstreamAuth};
use litellm_domain::mcp::variable::{McpVariable, Resolved, VarScope};
use litellm_ports::mcp::{
    CredentialInvalidation, CredentialInvalidationError, CredentialUser, NewUserCredential,
    PutOutcome, StoredUserCredential, StoredUserVariables, UpstreamCredentialStore,
    UserCredentialError, UserCredentialKind, UserCredentialMeta, UserOAuth, UserOAuthError,
    UserVariableStore,
};
use litellm_test_suite::spans::set_thread_default;
use litellm_util::secret::SecretValue;
use tokio::sync::Notify;
use tracing_subscriber::fmt::MakeWriter;
use ulid::Ulid;
use url::Url;

type Key = (UserId, McpServerId, &'static str);

#[derive(Clone, Default)]
struct MemCreds(Arc<Mutex<HashMap<Key, StoredUserCredential>>>);

impl MemCreds {
    fn rows(&self) -> usize {
        self.0.lock().unwrap().len()
    }

    fn corrupt(&self) {
        self.0.lock().unwrap().clear();
    }
}

impl UpstreamCredentialStore for MemCreds {
    async fn get(
        &self,
        user: UserId,
        server: McpServerId,
        kind: UserCredentialKind,
    ) -> Result<Option<StoredUserCredential>, UserCredentialError> {
        Ok(self.0.lock().unwrap().get(&(user, server, kind.name())).cloned())
    }

    async fn put(&self, credential: &NewUserCredential) -> Result<u64, UserCredentialError> {
        let key = (credential.user, credential.server, credential.kind.name());
        let mut rows = self.0.lock().unwrap();
        let version = rows.get(&key).map_or(1, |row| row.version + 1);
        rows.insert(
            key,
            StoredUserCredential {
                user: credential.user,
                org: credential.org,
                server: credential.server,
                kind: credential.kind,
                secret: credential.secret.clone(),
                expires_at: credential.expires_at,
                scopes: credential.scopes.clone(),
                issuer: credential.issuer.clone(),
                subject: credential.subject.clone(),
                binding_proof: credential.binding_proof.clone(),
                version,
            },
        );
        Ok(version)
    }

    async fn put_if_version(
        &self,
        _: &NewUserCredential,
        _: u64,
    ) -> Result<PutOutcome, UserCredentialError> {
        Ok(PutOutcome::Stale)
    }

    async fn delete(
        &self,
        user: UserId,
        server: McpServerId,
        kind: UserCredentialKind,
    ) -> Result<bool, UserCredentialError> {
        Ok(self
            .0
            .lock()
            .unwrap()
            .remove(&(user, server, kind.name()))
            .is_some())
    }

    async fn list_for_server(
        &self,
        _: McpServerId,
    ) -> Result<Vec<UserCredentialMeta>, UserCredentialError> {
        Ok(Vec::new())
    }

    async fn delete_for_org(&self, _: OrgId) -> Result<u64, UserCredentialError> {
        Ok(0)
    }
}

#[derive(Clone, Default)]
struct MemVars {
    rows: Arc<Mutex<HashMap<(UserId, McpServerId), StoredUserVariables>>>,
    reads: Arc<AtomicUsize>,
    gate: Arc<Mutex<Option<Arc<Gate>>>>,
}

#[derive(Default)]
struct Gate {
    reached: Notify,
    release: Notify,
}

impl MemVars {
    fn seed(&self, user: UserId, server: McpServerId, values: &[(&str, &str)]) {
        let mut rows = self.rows.lock().unwrap();
        let version = rows.get(&(user, server)).map_or(1, |row| row.version + 1);
        rows.insert(
            (user, server),
            StoredUserVariables {
                values: resolved(values),
                version,
            },
        );
    }

    fn hold_next_read(&self) -> Arc<Gate> {
        let gate = Arc::new(Gate::default());
        *self.gate.lock().unwrap() = Some(Arc::clone(&gate));
        gate
    }
}

impl UserVariableStore for MemVars {
    async fn get(
        &self,
        user: UserId,
        server: McpServerId,
    ) -> Result<Option<StoredUserVariables>, UserCredentialError> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        let read = self.rows.lock().unwrap().get(&(user, server)).cloned();
        let gate = self.gate.lock().unwrap().take();
        if let Some(gate) = gate {
            gate.reached.notify_one();
            gate.release.notified().await;
        }
        Ok(read)
    }

    async fn put(
        &self,
        user: UserId,
        _: OrgId,
        server: McpServerId,
        values: &Resolved,
    ) -> Result<u64, UserCredentialError> {
        let mut rows = self.rows.lock().unwrap();
        let version = rows.get(&(user, server)).map_or(1, |row| row.version + 1);
        rows.insert(
            (user, server),
            StoredUserVariables {
                values: values.clone(),
                version,
            },
        );
        Ok(version)
    }

    async fn delete(&self, user: UserId, server: McpServerId) -> Result<bool, UserCredentialError> {
        Ok(self.rows.lock().unwrap().remove(&(user, server)).is_some())
    }
}

#[derive(Clone, Default)]
struct FakeOAuth {
    result: Arc<Mutex<Option<Result<&'static str, UserOAuthError>>>>,
    calls: Arc<AtomicUsize>,
}

impl FakeOAuth {
    fn answer(&self, result: Result<&'static str, UserOAuthError>) {
        *self.result.lock().unwrap() = Some(result);
    }
}

impl UserOAuth for FakeOAuth {
    async fn token(
        &self,
        _: &CredentialUser,
        _: McpServerId,
    ) -> Result<SecretValue, UserOAuthError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let result = self
            .result
            .lock()
            .unwrap()
            .unwrap_or(Err(UserOAuthError::ReauthorizationRequired));
        result.map(|token| SecretValue::new(token.to_owned()))
    }
}

type Service = UserCredentialService<MemCreds, MemVars, FakeOAuth, Bus>;

#[derive(Clone, Default)]
struct Bus {
    subscribers: Arc<Mutex<Vec<Arc<Service>>>>,
    published: Arc<Mutex<Vec<(UserId, McpServerId)>>>,
    broken: Arc<Mutex<bool>>,
}

impl Bus {
    fn break_channel(&self) {
        *self.broken.lock().unwrap() = true;
    }

    fn published(&self) -> Vec<(UserId, McpServerId)> {
        self.published.lock().unwrap().clone()
    }
}

impl CredentialInvalidation for Bus {
    async fn invalidate(
        &self,
        user: UserId,
        server: McpServerId,
    ) -> Result<(), CredentialInvalidationError> {
        if *self.broken.lock().unwrap() {
            return Err(CredentialInvalidationError::Unavailable);
        }
        self.published.lock().unwrap().push((user, server));
        let subscribers = self.subscribers.lock().unwrap().clone();
        for service in subscribers {
            service.evict(user, server).await;
        }
        Ok(())
    }
}

struct Rig {
    creds: MemCreds,
    vars: MemVars,
    oauth: FakeOAuth,
    bus: Bus,
    service: Arc<Service>,
}

fn links() -> SetupLinks {
    SetupLinks::new(Url::parse("https://gw.example.test/base/").unwrap()).unwrap()
}

fn config() -> CredentialConfig {
    CredentialConfig {
        variable_ttl: Duration::from_secs(300),
        variable_capacity: 1000,
    }
}

impl Rig {
    fn new() -> Rig {
        let (creds, vars, oauth, bus) = (
            MemCreds::default(),
            MemVars::default(),
            FakeOAuth::default(),
            Bus::default(),
        );
        let service = Arc::new(Self::service_on(&creds, &vars, &oauth, &bus));
        bus.subscribers.lock().unwrap().push(Arc::clone(&service));
        Rig {
            creds,
            vars,
            oauth,
            bus,
            service,
        }
    }

    fn service_on(creds: &MemCreds, vars: &MemVars, oauth: &FakeOAuth, bus: &Bus) -> Service {
        UserCredentialService::new(
            creds.clone(),
            vars.clone(),
            oauth.clone(),
            bus.clone(),
            links(),
            config(),
        )
    }

    fn second_instance(&self) -> Arc<Service> {
        let other = Arc::new(Self::service_on(
            &self.creds,
            &self.vars,
            &self.oauth,
            &self.bus,
        ));
        self.bus.subscribers.lock().unwrap().push(Arc::clone(&other));
        other
    }
}

fn user() -> CredentialUser {
    CredentialUser {
        id: UserId::new(Ulid::new()),
        org: OrgId::new(Ulid::new()),
        email: Some("alice@example.test".to_owned()),
    }
}

fn server_id() -> McpServerId {
    McpServerId::new(Ulid::new())
}

fn resolved(values: &[(&str, &str)]) -> Resolved {
    values
        .iter()
        .map(|(name, value)| ((*name).to_owned(), SecretValue::new((*value).to_owned())))
        .collect()
}

fn var(name: &str, scope: VarScope) -> McpVariable {
    McpVariable {
        name: name.to_owned(),
        scope,
        secret: true,
        description: None,
    }
}

fn byok() -> UpstreamAuth {
    UpstreamAuth::Byok {
        scheme: StaticScheme::Bearer,
    }
}

fn auth_code() -> UpstreamAuth {
    UpstreamAuth::Oauth2AuthorizationCode {
        discovery: DiscoveryMode::PerServer,
        dcr: DcrMode::None,
        identity_binding: Default::default(),
        token_validation: Vec::new(),
    }
}

fn spec<'a>(
    id: McpServerId,
    auth: &'a UpstreamAuth,
    variables: &'a [McpVariable],
    global: &'a Resolved,
) -> ServerCredentials<'a> {
    ServerCredentials {
        id,
        auth,
        variables,
        global_values: global,
    }
}

fn query(url: &Url) -> BTreeMap<String, String> {
    url.query_pairs()
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect()
}

#[tokio::test]
async fn byok_missing_returns_setup_required_without_dispatch() {
    let rig = Rig::new();
    let (alice, id, auth, global) = (user(), server_id(), byok(), Resolved::new());
    let server = spec(id, &auth, &[], &global);
    let TokenOutcome::NeedsByok { setup_url } =
        rig.service.get_token(&alice, &server).await.unwrap()
    else {
        panic!("a missing key must ask for setup");
    };
    assert_eq!(setup_url.path(), "/base/connect");
    assert_eq!(query(&setup_url)["server"], id.to_string());
    assert_eq!(rig.oauth.calls.load(Ordering::SeqCst), 0);

    rig.service
        .store_byok(&alice, &server, SecretValue::new("key-1".to_owned()))
        .await
        .unwrap();
    let TokenOutcome::Token(token) = rig.service.get_token(&alice, &server).await.unwrap() else {
        panic!("a stored key must be returned");
    };
    assert_eq!(token.expose(), "key-1");
    let bob = user();
    assert!(matches!(
        rig.service.get_token(&bob, &server).await.unwrap(),
        TokenOutcome::NeedsByok { .. }
    ));
}

#[tokio::test]
async fn unreadable_byok_row_asks_for_setup_again() {
    let rig = Rig::new();
    let (alice, id, auth, global) = (user(), server_id(), byok(), Resolved::new());
    let server = spec(id, &auth, &[], &global);
    rig.service
        .store_byok(&alice, &server, SecretValue::new("key".to_owned()))
        .await
        .unwrap();
    rig.creds.corrupt();
    assert!(matches!(
        rig.service.get_token(&alice, &server).await.unwrap(),
        TokenOutcome::NeedsByok { .. }
    ));
}

#[tokio::test]
async fn byok_is_only_accepted_for_byok_servers_and_sane_keys() {
    let rig = Rig::new();
    let (alice, global) = (user(), Resolved::new());
    let (static_auth, byok_auth) = (UpstreamAuth::None, byok());
    let key = |text: &str| SecretValue::new(text.to_owned());
    assert_eq!(
        rig.service
            .store_byok(&alice, &spec(server_id(), &static_auth, &[], &global), key("k"))
            .await,
        Err(CredError::NotByok)
    );
    let server = spec(server_id(), &byok_auth, &[], &global);
    for bad in ["", "line\nbreak", &"k".repeat(9000)] {
        assert_eq!(
            rig.service.store_byok(&alice, &server, key(bad)).await,
            Err(CredError::InvalidKey)
        );
    }
    assert_eq!(rig.creds.rows(), 0);
}

#[tokio::test]
async fn oauth_server_outcomes_map_to_challenge_token_or_error() {
    let rig = Rig::new();
    let (alice, id, auth, global) = (user(), server_id(), auth_code(), Resolved::new());
    let server = spec(id, &auth, &[], &global);
    let TokenOutcome::NeedsAuthorization { url } =
        rig.service.get_token(&alice, &server).await.unwrap()
    else {
        panic!("no grant must ask for authorization");
    };
    assert_eq!(url.path(), "/base/authorize/flow");
    assert_eq!(query(&url)["server"], id.to_string());

    rig.oauth.answer(Ok("upstream-token"));
    let TokenOutcome::Token(token) = rig.service.get_token(&alice, &server).await.unwrap() else {
        panic!("a grant must yield its token");
    };
    assert_eq!(token.expose(), "upstream-token");

    for (failure, expected) in [
        (UserOAuthError::PrincipalMismatch, CredError::PrincipalMismatch),
        (UserOAuthError::IdentityUnverified, CredError::IdentityUnverified),
        (UserOAuthError::Unavailable, CredError::Unavailable),
    ] {
        rig.oauth.answer(Err(failure));
        assert_eq!(
            rig.service.get_token(&alice, &server).await.unwrap_err(),
            expected
        );
    }
}

#[tokio::test]
async fn servers_without_per_user_credential_need_nothing_and_read_no_variables() {
    let rig = Rig::new();
    let (alice, auth, global) = (user(), UpstreamAuth::None, Resolved::new());
    let declared = [var("REGION", VarScope::Global)];
    let server = spec(server_id(), &auth, &declared, &global);
    assert!(matches!(
        rig.service.get_token(&alice, &server).await.unwrap(),
        TokenOutcome::NoUserCredential
    ));
    assert_eq!(rig.vars.reads.load(Ordering::SeqCst), 0);
    assert_eq!(rig.oauth.calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn user_variable_missing_lists_names_and_setup_url() {
    let rig = Rig::new();
    let (alice, id, auth, global) = (user(), server_id(), UpstreamAuth::None, Resolved::new());
    let declared = [
        var("TEAM", VarScope::User),
        var("REGION", VarScope::Global),
        var("TENANT", VarScope::User),
    ];
    let server = spec(id, &auth, &declared, &global);
    rig.vars.seed(alice.id, id, &[("TEAM", "red")]);
    let TokenOutcome::NeedsVariables { names, setup_url } =
        rig.service.get_token(&alice, &server).await.unwrap()
    else {
        panic!("an unset user variable must be reported");
    };
    assert_eq!(names, ["TENANT"]);
    assert_eq!(query(&setup_url)["server"], id.to_string());
    assert_eq!(setup_url.path(), "/base/connect");

    let status = rig.service.variable_status(&alice, &[server]).await.unwrap();
    assert_eq!(status.len(), 1);
    assert_eq!((status[0].server, status[0].names.clone()), (id, vec!["TENANT".to_owned()]));

    rig.service
        .store_variables(&alice, &server, resolved(&[("TEAM", "red"), ("TENANT", "t1")]))
        .await
        .unwrap();
    assert!(matches!(
        rig.service.get_token(&alice, &server).await.unwrap(),
        TokenOutcome::NoUserCredential
    ));
    assert!(rig.service.variable_status(&alice, &[server]).await.unwrap().is_empty());
}

#[tokio::test]
async fn missing_variables_are_reported_before_the_credential_is_looked_up() {
    let rig = Rig::new();
    let (alice, auth, global) = (user(), auth_code(), Resolved::new());
    let declared = [var("TEAM", VarScope::User)];
    let server = spec(server_id(), &auth, &declared, &global);
    rig.oauth.answer(Ok("token"));
    assert!(matches!(
        rig.service.get_token(&alice, &server).await.unwrap(),
        TokenOutcome::NeedsVariables { .. }
    ));
    assert_eq!(rig.oauth.calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn global_variable_overrides_user_value() {
    let rig = Rig::new();
    let (alice, id, auth) = (user(), server_id(), UpstreamAuth::None);
    let declared = [var("TEAM", VarScope::User), var("REGION", VarScope::User)];
    let global = resolved(&[("TEAM", "admin"), ("REGION", "")]);
    let server = spec(id, &auth, &declared, &global);
    rig.vars
        .seed(alice.id, id, &[("TEAM", "mine"), ("REGION", "eu")]);
    let values = rig.service.resolve_variables(&alice, &server).await.unwrap();
    assert_eq!(values["TEAM"].expose(), "admin");
    assert_eq!(values["REGION"].expose(), "eu");
}

#[tokio::test]
async fn only_currently_declared_user_variables_are_used() {
    let rig = Rig::new();
    let (alice, id, auth, global) = (user(), server_id(), UpstreamAuth::None, Resolved::new());
    let declared = [var("TEAM", VarScope::User), var("REGION", VarScope::Global)];
    let server = spec(id, &auth, &declared, &global);
    rig.vars.seed(
        alice.id,
        id,
        &[("TEAM", "red"), ("REGION", "mine"), ("RETIRED", "x")],
    );
    let values = rig.service.resolve_variables(&alice, &server).await.unwrap();
    assert_eq!(values.keys().collect::<Vec<_>>(), ["TEAM"]);
}

#[tokio::test]
async fn variables_are_replaced_whole_and_undeclared_names_are_refused() {
    let rig = Rig::new();
    let (alice, id, auth, global) = (user(), server_id(), UpstreamAuth::None, Resolved::new());
    let declared = [var("TEAM", VarScope::User), var("REGION", VarScope::Global)];
    let server = spec(id, &auth, &declared, &global);
    for undeclared in ["REGION", "OTHER"] {
        assert_eq!(
            rig.service
                .store_variables(&alice, &server, resolved(&[("TEAM", "a"), (undeclared, "b")]))
                .await,
            Err(CredError::UndeclaredVariable(undeclared.to_owned()))
        );
    }
    assert!(rig.vars.rows.lock().unwrap().is_empty());

    rig.service
        .store_variables(&alice, &server, resolved(&[("TEAM", "a")]))
        .await
        .unwrap();
    rig.service
        .store_variables(&alice, &server, resolved(&[("TEAM", "")]))
        .await
        .unwrap();
    assert!(rig.vars.rows.lock().unwrap().is_empty());
    assert!(rig.service.resolve_variables(&alice, &server).await.unwrap().is_empty());
}

#[tokio::test]
async fn user_variable_cache_is_evicted_on_write_via_revision() {
    let rig = Rig::new();
    let other = rig.second_instance();
    let (alice, id, auth, global) = (user(), server_id(), UpstreamAuth::None, Resolved::new());
    let declared = [var("TEAM", VarScope::User)];
    let server = spec(id, &auth, &declared, &global);
    rig.vars.seed(alice.id, id, &[("TEAM", "red")]);
    assert_eq!(other.resolve_variables(&alice, &server).await.unwrap()["TEAM"].expose(), "red");
    let reads = rig.vars.reads.load(Ordering::SeqCst);
    other.resolve_variables(&alice, &server).await.unwrap();
    assert_eq!(rig.vars.reads.load(Ordering::SeqCst), reads);

    rig.service
        .store_variables(&alice, &server, resolved(&[("TEAM", "blue")]))
        .await
        .unwrap();
    assert_eq!(other.resolve_variables(&alice, &server).await.unwrap()["TEAM"].expose(), "blue");
}

#[tokio::test]
async fn a_read_overtaken_by_a_write_does_not_leave_the_old_value_cached() {
    let rig = Rig::new();
    let other = rig.second_instance();
    let (alice, id, auth, global) = (user(), server_id(), UpstreamAuth::None, Resolved::new());
    let declared = [var("TEAM", VarScope::User)];
    let server = spec(id, &auth, &declared, &global);
    rig.vars.seed(alice.id, id, &[("TEAM", "red")]);
    let gate = rig.vars.hold_next_read();
    let reader = {
        let (other, alice) = (Arc::clone(&other), alice.clone());
        let (auth, global) = (auth.clone(), global.clone());
        tokio::spawn(async move {
            let declared = [var("TEAM", VarScope::User)];
            let server = spec(id, &auth, &declared, &global);
            other.resolve_variables(&alice, &server).await.unwrap()
        })
    };
    gate.reached.notified().await;
    rig.service
        .store_variables(&alice, &server, resolved(&[("TEAM", "blue")]))
        .await
        .unwrap();
    gate.release.notify_one();
    reader.await.unwrap();
    assert_eq!(other.resolve_variables(&alice, &server).await.unwrap()["TEAM"].expose(), "blue");
}

#[tokio::test]
async fn credential_write_revokes_redis_token_cache() {
    let rig = Rig::new();
    let (alice, id, global) = (user(), server_id(), Resolved::new());
    let (byok_auth, none) = (byok(), UpstreamAuth::None);
    let declared = [var("TEAM", VarScope::User)];
    let byok_server = spec(id, &byok_auth, &[], &global);
    let var_server = spec(id, &none, &declared, &global);
    rig.service
        .store_byok(&alice, &byok_server, SecretValue::new("k".to_owned()))
        .await
        .unwrap();
    rig.service
        .store_variables(&alice, &var_server, resolved(&[("TEAM", "a")]))
        .await
        .unwrap();
    rig.service.clear_variables(&alice, id).await.unwrap();
    rig.service.revoke(&alice, id).await.unwrap();
    assert_eq!(rig.bus.published(), vec![(alice.id, id); 4]);
    assert_eq!(rig.creds.rows(), 0);
}

#[tokio::test]
async fn failed_invalidation_is_reported_even_though_the_row_is_gone() {
    let rig = Rig::new();
    let (alice, id, auth, global) = (user(), server_id(), byok(), Resolved::new());
    let server = spec(id, &auth, &[], &global);
    rig.service
        .store_byok(&alice, &server, SecretValue::new("k".to_owned()))
        .await
        .unwrap();
    rig.bus.break_channel();
    assert_eq!(rig.service.revoke(&alice, id).await, Err(CredError::Unavailable));
    assert_eq!(rig.creds.rows(), 0);
    assert_eq!(
        rig.service
            .store_byok(&alice, &server, SecretValue::new("k2".to_owned()))
            .await,
        Err(CredError::Unavailable)
    );
}

#[derive(Clone, Default)]
struct LogBuf(Arc<Mutex<Vec<u8>>>);

impl Write for LogBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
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
async fn byok_key_is_never_returned_logged_or_in_debug() {
    let logs = LogBuf::default();
    let _guard = set_thread_default(
        tracing_subscriber::fmt()
            .with_writer(logs.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::TRACE)
            .finish(),
    );
    let rig = Rig::new();
    let (alice, id, auth, global) = (user(), server_id(), byok(), Resolved::new());
    let declared = [var("TEAM", VarScope::User)];
    let server = spec(id, &auth, &declared, &global);
    let (key, value) = ("byok-secret-7f3a", "variable-secret-91cd");
    rig.vars.seed(alice.id, id, &[("TEAM", value)]);
    rig.service
        .store_byok(&alice, &server, SecretValue::new(key.to_owned()))
        .await
        .unwrap();
    let outcome = rig.service.get_token(&alice, &server).await.unwrap();
    let values = rig.service.resolve_variables(&alice, &server).await.unwrap();
    let invalid = rig
        .service
        .store_byok(&alice, &server, SecretValue::new(format!("{key}\n")))
        .await
        .unwrap_err();
    let undeclared = rig
        .service
        .store_variables(&alice, &server, resolved(&[("OTHER", value)]))
        .await
        .unwrap_err();
    let rendered = [
        format!("{outcome:?}"),
        format!("{values:?}"),
        format!("{invalid:?} {invalid} {undeclared:?} {undeclared}"),
        format!("{alice:?} {:?}", rig.service),
        String::from_utf8_lossy(&logs.0.lock().unwrap()).into_owned(),
    ]
    .join("\n");
    for secret in [key, value, "alice@example.test"] {
        assert!(!rendered.contains(secret), "{secret} leaked");
    }
}
