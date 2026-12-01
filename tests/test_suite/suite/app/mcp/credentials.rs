use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use litellm_app::mcp::credentials::{
    CredError, CredentialConfig, ServerCredentials, SetupLinks, TokenOutcome, UserCredentialService,
};
use litellm_domain::ids::{EventId, McpServerId, OrgId, UserId};
use litellm_domain::mcp::auth::{DcrMode, DiscoveryMode, StaticScheme, UpstreamAuth};
use litellm_domain::mcp::variable::{McpVariable, Resolved, VarScope};
use litellm_ports::mcp::{
    CredentialInvalidation, CredentialInvalidationError, CredentialUser, NewUserCredential,
    PutOutcome, StoredUserCredential, StoredUserVariables, UpstreamCredentialStore,
    UserCredentialError, UserCredentialKind, UserCredentialMeta, UserOAuth, UserOAuthError,
    UserVariableStore,
};
use litellm_ports::tenancy::{AuditActorKind, AuditEntry};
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
        Ok(self
            .0
            .lock()
            .unwrap()
            .get(&(user, server, kind.name()))
            .cloned())
    }

    async fn put(
        &self,
        credential: &NewUserCredential,
        _: &AuditEntry,
    ) -> Result<u64, UserCredentialError> {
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
        _: &AuditEntry,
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
        _: &AuditEntry,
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

    async fn delete(
        &self,
        user: UserId,
        server: McpServerId,
        _: &AuditEntry,
    ) -> Result<bool, UserCredentialError> {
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
        self.bus
            .subscribers
            .lock()
            .unwrap()
            .push(Arc::clone(&other));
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

fn audit() -> AuditEntry {
    AuditEntry {
        id: EventId::new(Ulid::new()),
        actor_kind: AuditActorKind::User,
        actor_id: "credential-test".to_owned(),
    }
}

fn var(name: &str, scope: VarScope) -> McpVariable {
    McpVariable {
        name: name.to_owned(),
        scope,
        secret: true,
        description: None,
        reference: None,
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
        .store_byok(
            &alice,
            &server,
            SecretValue::new("key-1".to_owned()),
            &audit(),
        )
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
        .store_byok(
            &alice,
            &server,
            SecretValue::new("key".to_owned()),
            &audit(),
        )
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
            .store_byok(
                &alice,
                &spec(server_id(), &static_auth, &[], &global),
                key("k"),
                &audit()
            )
            .await,
        Err(CredError::NotByok)
    );
    let server = spec(server_id(), &byok_auth, &[], &global);
    for bad in ["", "line\nbreak", &"k".repeat(9000)] {
        assert_eq!(
            rig.service
                .store_byok(&alice, &server, key(bad), &audit())
                .await,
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
        (
            UserOAuthError::PrincipalMismatch,
            CredError::PrincipalMismatch,
        ),
        (
            UserOAuthError::IdentityUnverified,
            CredError::IdentityUnverified,
        ),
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

    let status = rig
        .service
        .variable_status(&alice, &[server])
        .await
        .unwrap();
    assert_eq!(status.len(), 1);
    assert_eq!(
        (status[0].server, status[0].names.clone()),
        (id, vec!["TENANT".to_owned()])
    );

    rig.service
        .store_variables(
            &alice,
            &server,
            resolved(&[("TEAM", "red"), ("TENANT", "t1")]),
            &audit(),
        )
        .await
        .unwrap();
    assert!(matches!(
        rig.service.get_token(&alice, &server).await.unwrap(),
        TokenOutcome::NoUserCredential
    ));
    assert!(
        rig.service
            .variable_status(&alice, &[server])
            .await
            .unwrap()
            .is_empty()
    );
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
    let values = rig
        .service
        .resolve_variables(&alice, &server)
        .await
        .unwrap();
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
    let values = rig
        .service
        .resolve_variables(&alice, &server)
        .await
        .unwrap();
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
                .store_variables(
                    &alice,
                    &server,
                    resolved(&[("TEAM", "a"), (undeclared, "b")]),
                    &audit()
                )
                .await,
            Err(CredError::UndeclaredVariable(undeclared.to_owned()))
        );
    }
    assert!(rig.vars.rows.lock().unwrap().is_empty());

    rig.service
        .store_variables(&alice, &server, resolved(&[("TEAM", "a")]), &audit())
        .await
        .unwrap();
    rig.service
        .store_variables(&alice, &server, resolved(&[("TEAM", "")]), &audit())
        .await
        .unwrap();
    assert!(rig.vars.rows.lock().unwrap().is_empty());
    assert!(
        rig.service
            .resolve_variables(&alice, &server)
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn user_variable_cache_is_evicted_on_write_via_revision() {
    let rig = Rig::new();
    let other = rig.second_instance();
    let (alice, id, auth, global) = (user(), server_id(), UpstreamAuth::None, Resolved::new());
    let declared = [var("TEAM", VarScope::User)];
    let server = spec(id, &auth, &declared, &global);
    rig.vars.seed(alice.id, id, &[("TEAM", "red")]);
    assert_eq!(
        other.resolve_variables(&alice, &server).await.unwrap()["TEAM"].expose(),
        "red"
    );
    let reads = rig.vars.reads.load(Ordering::SeqCst);
    other.resolve_variables(&alice, &server).await.unwrap();
    assert_eq!(rig.vars.reads.load(Ordering::SeqCst), reads);

    rig.service
        .store_variables(&alice, &server, resolved(&[("TEAM", "blue")]), &audit())
        .await
        .unwrap();
    assert_eq!(
        other.resolve_variables(&alice, &server).await.unwrap()["TEAM"].expose(),
        "blue"
    );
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
        .store_variables(&alice, &server, resolved(&[("TEAM", "blue")]), &audit())
        .await
        .unwrap();
    gate.release.notify_one();
    reader.await.unwrap();
    assert_eq!(
        other.resolve_variables(&alice, &server).await.unwrap()["TEAM"].expose(),
        "blue"
    );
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
        .store_byok(
            &alice,
            &byok_server,
            SecretValue::new("k".to_owned()),
            &audit(),
        )
        .await
        .unwrap();
    rig.service
        .store_variables(&alice, &var_server, resolved(&[("TEAM", "a")]), &audit())
        .await
        .unwrap();
    rig.service
        .clear_variables(&alice, id, &audit())
        .await
        .unwrap();
    rig.service.revoke(&alice, id, &audit).await.unwrap();
    assert_eq!(rig.bus.published(), vec![(alice.id, id); 4]);
    assert_eq!(rig.creds.rows(), 0);
}

#[tokio::test]
async fn failed_invalidation_is_reported_even_though_the_row_is_gone() {
    let rig = Rig::new();
    let (alice, id, auth, global) = (user(), server_id(), byok(), Resolved::new());
    let server = spec(id, &auth, &[], &global);
    rig.service
        .store_byok(&alice, &server, SecretValue::new("k".to_owned()), &audit())
        .await
        .unwrap();
    rig.bus.break_channel();
    assert_eq!(
        rig.service.revoke(&alice, id, &audit).await,
        Err(CredError::Unavailable)
    );
    assert_eq!(rig.creds.rows(), 0);
    assert_eq!(
        rig.service
            .store_byok(&alice, &server, SecretValue::new("k2".to_owned()), &audit())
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
        .store_byok(&alice, &server, SecretValue::new(key.to_owned()), &audit())
        .await
        .unwrap();
    let outcome = rig.service.get_token(&alice, &server).await.unwrap();
    let values = rig
        .service
        .resolve_variables(&alice, &server)
        .await
        .unwrap();
    let invalid = rig
        .service
        .store_byok(
            &alice,
            &server,
            SecretValue::new(format!("{key}\n")),
            &audit(),
        )
        .await
        .unwrap_err();
    let undeclared = rig
        .service
        .store_variables(&alice, &server, resolved(&[("OTHER", value)]), &audit())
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

mod sso {
    use std::collections::{BTreeMap, HashMap};
    use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use futures_util::future::join_all;
    use jiff::Timestamp;
    use litellm_app::license::{RuntimeDecision, RuntimeGate};
    use litellm_app::mcp::credentials::{
        AssertionConfig, AssertionError, LoginAssertionCapture, SsoAssertions, StoreOutcome,
        SubjectError, SubjectRequest, SubjectService,
    };
    use litellm_domain::ids::{IdentityProviderId, McpServerId, OrgId, UserId};
    use litellm_domain::license::feature::FeatureId;
    use litellm_domain::mcp::auth::{
        ClientAuthMethod, ExchangeProfile, ResourceClient, StaticScheme, SubjectSource,
        UpstreamAuth,
    };
    use litellm_domain::mcp::server::{
        ApprovalStatus, McpServerDef, NetworkExposure, ProtocolPin, UpstreamTransport, Visibility,
    };
    use litellm_ports::clock::Clock;
    use litellm_ports::identity::IdpTokens;
    use litellm_ports::mcp::{
        AssertionRenewer, CredentialUser, CredentialUsers, IdJagDirectory, LockHolder,
        LoginCapture, LoginCaptureSink, LoginIdpKinds, RenewError, SsoAssertion, SsoAssertionStore,
        StoredSsoAssertion, TOKEN_TYPE_ID_TOKEN, TOKEN_TYPE_REFRESH_TOKEN, TokenLock,
        TokenLockError, UserCredentialError,
    };
    use litellm_util::secret::SecretValue;
    use ulid::Ulid;
    use url::Url;

    struct ManualClock(AtomicI64);

    impl ManualClock {
        fn new() -> ManualClock {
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
    struct MemAssertions {
        rows: Arc<Mutex<HashMap<(UserId, IdentityProviderId), StoredSsoAssertion>>>,
        reads: Arc<AtomicUsize>,
        down: Arc<AtomicBool>,
    }

    impl MemAssertions {
        fn check(&self) -> Result<(), UserCredentialError> {
            if self.down.load(Ordering::SeqCst) {
                return Err(UserCredentialError::Db("down".to_owned()));
            }
            Ok(())
        }

        fn rows(&self) -> usize {
            self.rows.lock().unwrap().len()
        }
    }

    impl SsoAssertionStore for MemAssertions {
        async fn get(
            &self,
            user: UserId,
            idp: IdentityProviderId,
        ) -> Result<Option<StoredSsoAssertion>, UserCredentialError> {
            self.reads.fetch_add(1, Ordering::SeqCst);
            self.check()?;
            Ok(self.rows.lock().unwrap().get(&(user, idp)).cloned())
        }

        async fn put(&self, stored: &StoredSsoAssertion) -> Result<(), UserCredentialError> {
            self.check()?;
            self.rows
                .lock()
                .unwrap()
                .insert((stored.user, stored.idp), stored.clone());
            Ok(())
        }

        async fn delete(
            &self,
            user: UserId,
            idp: IdentityProviderId,
        ) -> Result<bool, UserCredentialError> {
            self.check()?;
            Ok(self.rows.lock().unwrap().remove(&(user, idp)).is_some())
        }
    }

    #[derive(Clone, Copy)]
    enum Renewal {
        Renews { rotates: bool },
        Rejected,
        Unavailable,
    }

    #[derive(Clone)]
    struct FakeRenewer {
        mode: Arc<Mutex<Renewal>>,
        calls: Arc<AtomicUsize>,
        clock: Arc<ManualClock>,
    }

    impl AssertionRenewer for FakeRenewer {
        async fn renew(
            &self,
            _: IdentityProviderId,
            refresh_token: &SecretValue,
        ) -> Result<SsoAssertion, RenewError> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            tokio::time::sleep(Duration::from_millis(60)).await;
            match *self.mode.lock().unwrap() {
                Renewal::Renews { rotates } => Ok(SsoAssertion {
                    subject_token: SecretValue::new(format!(
                        "renewed-{call}-{}",
                        refresh_token.expose()
                    )),
                    refresh_token: rotates.then(|| SecretValue::new(format!("refresh-{call}"))),
                    expires_at: self.clock.now() + Duration::from_secs(3600),
                }),
                Renewal::Rejected => Err(RenewError::Rejected),
                Renewal::Unavailable => Err(RenewError::Unavailable),
            }
        }
    }

    #[derive(Clone, Default)]
    struct MemLock(Arc<Mutex<HashMap<String, String>>>);

    impl TokenLock for MemLock {
        async fn try_acquire(
            &self,
            key: &str,
            _: Duration,
        ) -> Result<Option<LockHolder>, TokenLockError> {
            let mut held = self.0.lock().unwrap();
            if held.contains_key(key) {
                return Ok(None);
            }
            held.insert(key.to_owned(), "holder".to_owned());
            Ok(Some(LockHolder::new("holder".to_owned())))
        }

        async fn release(&self, key: &str, _: &LockHolder) -> Result<bool, TokenLockError> {
            Ok(self.0.lock().unwrap().remove(key).is_some())
        }
    }

    struct Directory(bool);

    impl IdJagDirectory for Directory {
        fn exists_for(&self, _: OrgId) -> bool {
            self.0
        }
    }

    #[derive(Clone)]
    struct FixedGate {
        decision: RuntimeDecision,
        asked: Arc<Mutex<Vec<(FeatureId, String)>>>,
    }

    impl RuntimeGate for FixedGate {
        fn runtime(&self, f: FeatureId, scope_key: &str) -> RuntimeDecision {
            self.asked.lock().unwrap().push((f, scope_key.to_owned()));
            self.decision
        }
    }

    fn gate(decision: RuntimeDecision) -> FixedGate {
        FixedGate {
            decision,
            asked: Arc::new(Mutex::new(Vec::new())),
        }
    }

    struct Env {
        store: MemAssertions,
        renewer: FakeRenewer,
        clock: Arc<ManualClock>,
        assertions: Arc<SsoAssertions<MemAssertions, FakeRenewer, MemLock, Directory>>,
        user: CredentialUser,
        idp: IdentityProviderId,
    }

    fn env(idjag_exists: bool) -> Env {
        let clock = Arc::new(ManualClock::new());
        let store = MemAssertions::default();
        let renewer = FakeRenewer {
            mode: Arc::new(Mutex::new(Renewal::Renews { rotates: true })),
            calls: Arc::new(AtomicUsize::new(0)),
            clock: Arc::clone(&clock),
        };
        let assertions = Arc::new(SsoAssertions::new(
            store.clone(),
            renewer.clone(),
            MemLock::default(),
            Directory(idjag_exists),
            clock.clone(),
            AssertionConfig {
                renew_lead: Duration::from_secs(60),
                lock_ttl: Duration::from_secs(5),
                lock_poll: Duration::from_millis(10),
                wait: Duration::from_secs(3),
            },
        ));
        Env {
            store,
            renewer,
            clock,
            assertions,
            user: CredentialUser {
                id: UserId::new(Ulid::new()),
                org: OrgId::new(Ulid::new()),
                email: None,
            },
            idp: IdentityProviderId::new(Ulid::new()),
        }
    }

    impl Env {
        fn assertion(
            &self,
            token: &str,
            refresh: Option<&str>,
            lifetime: Duration,
        ) -> SsoAssertion {
            SsoAssertion {
                subject_token: SecretValue::new(token),
                refresh_token: refresh.map(SecretValue::new),
                expires_at: self.clock.now() + lifetime,
            }
        }

        async fn keep(&self, token: &str, refresh: Option<&str>, lifetime: Duration) {
            let stored = self
                .assertions
                .store(
                    &self.user,
                    self.idp,
                    self.assertion(token, refresh, lifetime),
                )
                .await
                .unwrap();
            assert_eq!(stored, StoreOutcome::Stored);
        }
    }

    fn server(auth: UpstreamAuth) -> McpServerDef {
        McpServerDef {
            owner_org: None,
            name: "upstream".to_owned(),
            alias: None,
            short_prefix: None,
            transport: UpstreamTransport::Http,
            url: Some(Url::parse("https://mcp.example.com/mcp").unwrap()),
            protocol: ProtocolPin::Auto,
            stdio_spec: None,
            openapi_spec: None,
            auth,
            static_headers: BTreeMap::new(),
            forward_headers: Vec::new(),
            visibility: Visibility::AllKeys,
            network_exposure: NetworkExposure::Public,
            approval_status: ApprovalStatus::Active,
        }
    }

    fn exchange_auth() -> UpstreamAuth {
        UpstreamAuth::Oauth2TokenExchange {
            endpoint: Url::parse("https://idp.example.com/token").unwrap(),
            audience: "api://mcp".to_owned(),
            subject_token_type: "urn:ietf:params:oauth:token-type:access_token".to_owned(),
            profile: ExchangeProfile::Rfc8693,
        }
    }

    fn idjag_auth(source: SubjectSource) -> UpstreamAuth {
        UpstreamAuth::Oauth2IdJag {
            idp_token_endpoint: Url::parse("https://idp.example.com/token").unwrap(),
            resource_token_endpoint: Url::parse("https://as.example.com/token").unwrap(),
            resource: "https://api.example.com".to_owned(),
            audience: None,
            subject_source: source,
            resource_client: ResourceClient {
                client_id: "resource".to_owned(),
                token_endpoint_auth: ClientAuthMethod::ClientSecretBasic,
            },
        }
    }

    fn req<'a>(
        user: UserId,
        server: &'a McpServerDef,
        idp: Option<IdentityProviderId>,
        downstream: Option<&'a SecretValue>,
    ) -> SubjectRequest<'a> {
        SubjectRequest {
            server_id: McpServerId::new(Ulid::new()),
            server,
            user,
            idp,
            downstream,
        }
    }

    struct SamlIdps(Vec<IdentityProviderId>);

    impl LoginIdpKinds for SamlIdps {
        fn is_saml(&self, idp: IdentityProviderId) -> bool {
            self.0.contains(&idp)
        }
    }

    fn service(
        env: &Env,
        decision: RuntimeDecision,
    ) -> (
        FixedGate,
        SubjectService<FixedGate, MemAssertions, FakeRenewer, MemLock, Directory>,
    ) {
        service_with_saml(env, decision, Vec::new())
    }

    fn service_with_saml(
        env: &Env,
        decision: RuntimeDecision,
        saml: Vec<IdentityProviderId>,
    ) -> (
        FixedGate,
        SubjectService<FixedGate, MemAssertions, FakeRenewer, MemLock, Directory>,
    ) {
        let gate = gate(decision);
        (
            gate.clone(),
            SubjectService::new(gate, Arc::clone(&env.assertions), Arc::new(SamlIdps(saml))),
        )
    }

    #[tokio::test]
    async fn sso_assertion_is_stored_only_when_an_idjag_server_exists() {
        let without = env(false);
        let outcome = without
            .assertions
            .store(
                &without.user,
                without.idp,
                without.assertion("t", None, Duration::from_secs(600)),
            )
            .await
            .unwrap();
        assert_eq!(outcome, StoreOutcome::NoIdJagServer);
        assert_eq!(without.store.rows(), 0);

        let with = env(true);
        with.keep("login-token", Some("refresh"), Duration::from_secs(600))
            .await;
        assert_eq!(with.store.rows(), 1);
        let kept = with.assertions.get(with.user.id, with.idp).await.unwrap();
        assert_eq!(kept.subject_token.expose(), "login-token");
    }

    #[tokio::test]
    async fn sso_assertion_belongs_to_the_logged_in_user_only() {
        let env = env(true);
        env.keep("alice-token", None, Duration::from_secs(600))
            .await;
        let stranger = UserId::new(Ulid::new());
        assert_eq!(
            env.assertions.get(stranger, env.idp).await.unwrap_err(),
            AssertionError::Missing
        );
        let other_idp = IdentityProviderId::new(Ulid::new());
        assert_eq!(
            env.assertions
                .get(env.user.id, other_idp)
                .await
                .unwrap_err(),
            AssertionError::Missing
        );
        assert!(env.assertions.get(env.user.id, env.idp).await.is_ok());
    }

    #[tokio::test]
    async fn expired_assertion_is_renewed_lazily_with_single_flight() {
        let env = env(true);
        env.keep("old", Some("refresh-0"), Duration::from_secs(30))
            .await;

        let reads = join_all((0..8).map(|_| env.assertions.get(env.user.id, env.idp))).await;
        assert_eq!(
            env.renewer.calls.load(Ordering::SeqCst),
            1,
            "one renewal for eight callers"
        );
        for read in reads {
            assert_eq!(read.unwrap().subject_token.expose(), "renewed-1-refresh-0");
        }
        env.assertions.get(env.user.id, env.idp).await.unwrap();
        assert_eq!(
            env.renewer.calls.load(Ordering::SeqCst),
            1,
            "a fresh assertion is not renewed"
        );

        *env.renewer.mode.lock().unwrap() = Renewal::Renews { rotates: false };
        env.clock.advance(Duration::from_secs(3600));
        let kept = env.assertions.get(env.user.id, env.idp).await.unwrap();
        assert_eq!(
            kept.refresh_token.unwrap().expose(),
            "refresh-1",
            "the old refresh token is kept when none is returned"
        );
    }

    #[tokio::test]
    async fn assertion_without_usable_refresh_is_missing_or_unavailable_as_the_idp_decides() {
        let env = env(true);
        env.keep("no-refresh", None, Duration::from_secs(30)).await;
        assert!(
            env.assertions.get(env.user.id, env.idp).await.is_ok(),
            "a token inside the renew lead is still valid"
        );
        env.clock.advance(Duration::from_secs(31));
        assert_eq!(
            env.assertions.get(env.user.id, env.idp).await.unwrap_err(),
            AssertionError::Missing
        );
        assert_eq!(env.renewer.calls.load(Ordering::SeqCst), 0);

        env.keep("with-refresh", Some("r"), Duration::from_secs(30))
            .await;
        *env.renewer.mode.lock().unwrap() = Renewal::Unavailable;
        assert!(
            env.assertions.get(env.user.id, env.idp).await.is_ok(),
            "an unreachable IdP does not hide a token that has not expired"
        );
        env.clock.advance(Duration::from_secs(31));
        assert_eq!(
            env.assertions.get(env.user.id, env.idp).await.unwrap_err(),
            AssertionError::Unavailable
        );
        assert_eq!(env.store.rows(), 1);

        *env.renewer.mode.lock().unwrap() = Renewal::Rejected;
        assert_eq!(
            env.assertions.get(env.user.id, env.idp).await.unwrap_err(),
            AssertionError::Missing
        );
        assert_eq!(
            env.store.rows(),
            0,
            "a refused refresh token deletes the row"
        );
    }

    #[tokio::test]
    async fn missing_subject_is_412_and_storage_down_is_503() {
        let env = env(true);
        let (_, service) = service(&env, RuntimeDecision::Allowed);
        let exchange = server(exchange_auth());
        assert_eq!(
            service
                .subject(&req(env.user.id, &exchange, Some(env.idp), None))
                .await
                .unwrap_err(),
            SubjectError::MissingSubject
        );
        let idjag_downstream = server(idjag_auth(SubjectSource::DownstreamToken));
        assert_eq!(
            service
                .subject(&req(env.user.id, &idjag_downstream, Some(env.idp), None))
                .await
                .unwrap_err(),
            SubjectError::MissingSubject
        );
        let idjag_stored = server(idjag_auth(SubjectSource::StoredAssertion));
        assert_eq!(
            service
                .subject(&req(env.user.id, &idjag_stored, None, None))
                .await
                .unwrap_err(),
            SubjectError::NoLoginProvider,
            "no identity provider, no stored assertion to look for"
        );
        env.keep("login", None, Duration::from_secs(600)).await;
        let idjag_refresh = server(idjag_auth(SubjectSource::RefreshToken));
        assert_eq!(
            service
                .subject(&req(env.user.id, &idjag_refresh, Some(env.idp), None))
                .await
                .unwrap_err(),
            SubjectError::MissingSubject,
            "the stored assertion has no refresh token to present"
        );

        env.store.down.store(true, Ordering::SeqCst);
        assert_eq!(
            service
                .subject(&req(env.user.id, &idjag_stored, Some(env.idp), None))
                .await
                .unwrap_err(),
            SubjectError::Unavailable
        );
        assert_eq!(
            service
                .subject(&req(env.user.id, &exchange, Some(env.idp), None))
                .await
                .unwrap_err(),
            SubjectError::Unavailable
        );
        let token = SecretValue::new("downstream-idp-token");
        let given = service
            .subject(&req(env.user.id, &exchange, Some(env.idp), Some(&token)))
            .await
            .unwrap();
        assert_eq!(
            given.value.expose(),
            "downstream-idp-token",
            "a presented token needs no store"
        );
    }

    #[tokio::test]
    async fn subject_source_decides_the_token_and_its_type() {
        let env = env(true);
        env.keep(
            "login-id-token",
            Some("login-refresh"),
            Duration::from_secs(600),
        )
        .await;
        let (_, service) = service(&env, RuntimeDecision::Allowed);
        let downstream = SecretValue::new("presented");
        let ask = |auth: UpstreamAuth, downstream: Option<&SecretValue>| {
            let server = server(auth);
            let service = &service;
            let (user, idp) = (env.user.id, env.idp);
            let downstream = downstream.cloned();
            async move {
                service
                    .subject(&SubjectRequest {
                        server_id: McpServerId::new(Ulid::new()),
                        server: &server,
                        user,
                        idp: Some(idp),
                        downstream: downstream.as_ref(),
                    })
                    .await
                    .unwrap()
            }
        };
        let exchanged = ask(exchange_auth(), Some(&downstream)).await;
        assert_eq!(
            (exchanged.value.expose(), exchanged.token_type.as_str()),
            ("presented", "urn:ietf:params:oauth:token-type:access_token")
        );
        let stored_exchange = ask(exchange_auth(), None).await;
        assert_eq!(
            (
                stored_exchange.value.expose(),
                stored_exchange.token_type.as_str()
            ),
            ("login-id-token", TOKEN_TYPE_ID_TOKEN)
        );
        let by_source = [
            (
                SubjectSource::DownstreamToken,
                "presented",
                TOKEN_TYPE_ID_TOKEN,
            ),
            (
                SubjectSource::StoredAssertion,
                "login-id-token",
                TOKEN_TYPE_ID_TOKEN,
            ),
            (
                SubjectSource::RefreshToken,
                "login-refresh",
                TOKEN_TYPE_REFRESH_TOKEN,
            ),
        ];
        for (source, value, token_type) in by_source {
            let subject = ask(idjag_auth(source), Some(&downstream)).await;
            assert_eq!(
                (subject.value.expose(), subject.token_type.as_str()),
                (value, token_type)
            );
        }
    }

    #[tokio::test]
    async fn a_saml_login_never_presents_a_refresh_token_and_the_store_is_not_asked() {
        let env = env(true);
        env.keep(
            "login-id-token",
            Some("login-refresh"),
            Duration::from_secs(600),
        )
        .await;
        let (_, saml_service) = service_with_saml(&env, RuntimeDecision::Allowed, vec![env.idp]);
        let ask = |source: SubjectSource| {
            let server = server(idjag_auth(source));
            let service = &saml_service;
            let (user, idp) = (env.user.id, env.idp);
            async move {
                service
                    .subject(&SubjectRequest {
                        server_id: McpServerId::new(Ulid::new()),
                        server: &server,
                        user,
                        idp: Some(idp),
                        downstream: None,
                    })
                    .await
            }
        };
        let reads = env.store.reads.load(Ordering::SeqCst);
        assert_eq!(
            ask(SubjectSource::RefreshToken).await.unwrap_err(),
            SubjectError::SamlLogin
        );
        assert_eq!(
            env.store.reads.load(Ordering::SeqCst),
            reads,
            "the refusal does not depend on what is stored"
        );
        let stored = ask(SubjectSource::StoredAssertion).await.unwrap();
        assert_eq!(stored.value.expose(), "login-id-token");

        let (_, plain) = service(&env, RuntimeDecision::Allowed);
        let refresh_server = server(idjag_auth(SubjectSource::RefreshToken));
        let refresh = plain
            .subject(&req(env.user.id, &refresh_server, Some(env.idp), None))
            .await
            .unwrap();
        assert_eq!(refresh.value.expose(), "login-refresh");
    }

    #[tokio::test]
    async fn unlicensed_token_exchange_is_blocked_not_downgraded() {
        let env = env(true);
        env.keep("login", Some("r"), Duration::from_secs(600)).await;
        let token = SecretValue::new("downstream");
        for decision in [RuntimeDecision::Block, RuntimeDecision::Skip] {
            let (gate, service) = service(&env, decision);
            let reads = env.store.reads.load(Ordering::SeqCst);
            for auth in [exchange_auth(), idjag_auth(SubjectSource::StoredAssertion)] {
                let id = McpServerId::new(Ulid::new());
                let server = server(auth);
                let outcome = service
                    .subject(&SubjectRequest {
                        server_id: id,
                        server: &server,
                        user: env.user.id,
                        idp: Some(env.idp),
                        downstream: Some(&token),
                    })
                    .await;
                assert_eq!(outcome.unwrap_err(), SubjectError::LicenseRequired);
                assert_eq!(
                    service.ensure_licensed(id, &server),
                    Err(SubjectError::LicenseRequired)
                );
            }
            assert_eq!(
                env.store.reads.load(Ordering::SeqCst),
                reads,
                "no credential is looked up"
            );
            let asked = gate.asked.lock().unwrap().clone();
            assert!(asked.iter().all(|(feature, scope)| {
                *feature == FeatureId::McpIdpTokenExchange && scope.starts_with("mcp_server:")
            }));
        }

        let (gate, service) = service(&env, RuntimeDecision::Block);
        let id = McpServerId::new(Ulid::new());
        for auth in [
            UpstreamAuth::None,
            UpstreamAuth::Static {
                scheme: StaticScheme::Bearer,
                header_name: None,
            },
            UpstreamAuth::TruePassthrough,
        ] {
            assert_eq!(service.ensure_licensed(id, &server(auth)), Ok(()));
        }
        assert!(
            gate.asked.lock().unwrap().is_empty(),
            "other servers never consult the gate"
        );
        let (_, allowed) = service_with_allowed(&env);
        assert_eq!(
            allowed.ensure_licensed(id, &server(exchange_auth())),
            Ok(())
        );
    }

    #[derive(Clone)]
    struct Users(Option<CredentialUser>);

    impl CredentialUsers for Users {
        async fn resolve(&self, _: UserId) -> Result<Option<CredentialUser>, UserCredentialError> {
            Ok(self.0.clone())
        }
    }

    fn login(user: UserId, idp: IdentityProviderId, lifetime: Duration) -> LoginCapture {
        LoginCapture {
            user,
            provider: idp,
            tokens: IdpTokens {
                id_token: SecretValue::new("login-id-token"),
                refresh_token: Some(SecretValue::new("login-refresh")),
                expires_at: Timestamp::now() + lifetime,
            },
        }
    }

    #[tokio::test]
    async fn login_capture_keeps_the_tokens_of_the_user_who_logged_in_and_never_fails_the_login() {
        let env = env(true);
        let known =
            LoginAssertionCapture::new(Arc::clone(&env.assertions), Users(Some(env.user.clone())));
        known
            .capture(login(env.user.id, env.idp, Duration::from_secs(600)))
            .await;
        let kept = env.assertions.get(env.user.id, env.idp).await.unwrap();
        assert_eq!(kept.subject_token.expose(), "login-id-token");
        assert_eq!(kept.refresh_token.unwrap().expose(), "login-refresh");

        let strangers = env_with_store(&env, Users(None));
        strangers
            .capture(login(
                UserId::new(Ulid::new()),
                env.idp,
                Duration::from_secs(600),
            ))
            .await;
        assert_eq!(
            env.store.rows(),
            1,
            "a user the gateway cannot resolve keeps nothing"
        );

        env.store.down.store(true, Ordering::SeqCst);
        known
            .capture(login(env.user.id, env.idp, Duration::from_secs(600)))
            .await;
    }

    #[tokio::test]
    async fn login_capture_keeps_nothing_without_an_idjag_server() {
        let env = env(false);
        let capture =
            LoginAssertionCapture::new(Arc::clone(&env.assertions), Users(Some(env.user.clone())));
        capture
            .capture(login(env.user.id, env.idp, Duration::from_secs(600)))
            .await;
        assert_eq!(env.store.rows(), 0);
    }

    fn env_with_store(
        env: &Env,
        users: Users,
    ) -> LoginAssertionCapture<MemAssertions, FakeRenewer, MemLock, Directory, Users> {
        LoginAssertionCapture::new(Arc::clone(&env.assertions), users)
    }

    fn service_with_allowed(
        env: &Env,
    ) -> (
        FixedGate,
        SubjectService<FixedGate, MemAssertions, FakeRenewer, MemLock, Directory>,
    ) {
        service(env, RuntimeDecision::Allowed)
    }
}
