use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use futures_util::future::join_all;
use jiff::Timestamp;
use litellm_app::UlidGen;
use litellm_app::admin::tenancy::Tenancy;
use litellm_app::license::LicenseHandle;
use litellm_app::secrets::OrgSealer;
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::billing::{ChargePolicy, OperationRole, SettlementBasis, Slot, UsageOrigin};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    CatalogVersionId, CredentialId, EventId, IdentityProviderId, InstanceId, McpServerId,
    McpToolId, McpToolsetId, ModelGroupId, OAuthClientId, OAuthGrantId, OperationId, OrgId,
    RequestId, TeamId, UserId,
};
use litellm_domain::mcp::auth::{ClientAuthMethod, UpstreamAuth};
use litellm_domain::mcp::permission::TriState;
use litellm_domain::mcp::price::PriceKey;
use litellm_domain::mcp::server::{
    ApprovalStatus, McpServerDef, NetworkExposure, ProtocolPin, UpstreamTransport, Visibility,
};
use litellm_domain::mcp::variable::VarScope;
use litellm_domain::money::Money;
use litellm_domain::oauth::client::{ClientKind, RegisteredClient};
use litellm_domain::oauth::grant::{GrantKind, GrantRow, RefreshOutcome};
use litellm_domain::oauth::scope::OAuthScope;
use litellm_domain::resource::ResourceRef;
use litellm_domain::sandbox::instance::InstanceState;
use litellm_domain::usage::detail::UsageDetail;
use litellm_domain::usage::event::{UsageEvent, UsageEventStatus};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::jobs::PgJobLock;
use litellm_infra_postgres::kek::{PgKekStore, PgWrappedDekRepo};
use litellm_infra_postgres::mcp::{
    HealthErrorClass, HealthStatus, McpRepo, McpRepoError, McpUsageOutbox,
};
use litellm_infra_postgres::mcp_credentials::{
    PgSsoAssertions, PgUpstreamCredentials, PgUserVariables,
};
use litellm_infra_postgres::oauth::{PgGrants, PgOAuthClients};
use litellm_infra_postgres::org_dek::PgOrgDeks;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::sandbox_view::SandboxInstancesView;
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_infra_secrets::KeyRing;
use litellm_ports::config::{
    ConfigSnapshotData, Grantee, LinkedOAuthClient, McpGrantTarget, McpServerRow, SnapshotSource,
};
use litellm_ports::jobs::{JobLock, JobName};
use litellm_ports::mcp::{
    McpCatalogRepo, NewUserCredential, PutOutcome, SsoAssertion, SsoAssertionStore,
    StoredSsoAssertion, ToolIdentity, ToolUsageEmitter, ToolUsageError, UpstreamCredentialStore,
    UserCredentialError, UserCredentialKind, UserVariableStore,
};
use litellm_ports::oauth::{GrantRecord, GrantRepo, OAuthClientRepo};
use litellm_ports::sandbox::SandboxInstanceView;
use litellm_ports::secrets::{
    KekId, KekState, KekStore, OrgRowSealer, OrgSealError, RewrapPhase, UserSealed, WrappedDekRepo,
};
use litellm_ports::tenancy::{Actor, AuditActorKind, AuditEntry};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use rust_decimal::Decimal;
use sqlx::PgPool;
use ulid::Ulid;
use url::Url;

use super::bounded;
use crate::app::router::fixture::World;

const TTL: Duration = Duration::from_secs(60);

fn k1() -> KekId {
    KekId("k1".to_owned())
}

fn k2() -> KekId {
    KekId("k2".to_owned())
}

fn material() -> String {
    let mut raw = [0u8; 32];
    OsRng.fill_bytes(&mut raw);
    STANDARD.encode(raw)
}

fn ring(keks: &[(&KekId, &str)]) -> KeyRing {
    keks.iter()
        .map(|(id, material)| {
            KeyRing::from_material((*id).clone(), SecretValue::new((*material).to_owned())).unwrap()
        })
        .reduce(|ring, one| ring.merge(one).unwrap())
        .unwrap()
}

type Sealer = OrgSealer<KeyRing, PgOrgDeks>;

struct Env {
    db: TestDb,
    pool: PgPool,
    pools: PgPools,
    material1: String,
    material2: String,
    creds: PgUpstreamCredentials<Sealer>,
    repo: McpRepo,
    source: PgSnapshotSource,
}

async fn sealer(pools: &PgPools, ring: KeyRing, active: &KekId) -> Sealer {
    let mut world = World::new();
    world.kek = Some(KekState {
        active: active.clone(),
        target: None,
        phase: RewrapPhase::Idle,
    });
    OrgSealer::new(ring, PgOrgDeks::new(pools), world.publish().await, TTL, 16)
}

async fn env(case: &str) -> Env {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-mcp".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    PgKekStore::new(&pools).initialize(&k1()).await.unwrap();
    let (material1, material2) = (material(), material());
    let sealer = sealer(&pools, ring(&[(&k1(), &material1)]), &k1()).await;
    let source = PgSnapshotSource::new(
        &pools,
        SecretValue::new(db.url()),
        format!("litellm-test-listen-{}", Ulid::new()),
    );
    Env {
        creds: PgUpstreamCredentials::new(&pools, sealer),
        repo: McpRepo::new(&pools),
        source,
        db,
        pool,
        pools,
        material1,
        material2,
    }
}

impl Env {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    async fn org(&self, name: &str) -> OrgId {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO organizations (id, name) VALUES ($1, $2)",
            to_uuid(id),
            name
        )
        .execute(&self.pool)
        .await
        .unwrap();
        OrgId::new(id)
    }

    async fn user(&self, email: &str) -> UserId {
        let id = UserId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO users (id, email) VALUES ($1, $2)",
            to_uuid(id.ulid()),
            email
        )
        .execute(&self.pool)
        .await
        .unwrap();
        id
    }

    async fn team(&self, org: OrgId, name: &str) -> TeamId {
        let id = TeamId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, $3)",
            to_uuid(id.ulid()),
            to_uuid(org.ulid()),
            name
        )
        .execute(&self.pool)
        .await
        .unwrap();
        id
    }

    async fn server(&self, owner: Option<OrgId>, name: &str) -> McpServerId {
        let id = McpServerId::new(Ulid::new());
        self.repo
            .insert_server(
                id,
                &def(owner, name),
                litellm_domain::money::Money::ZERO,
                None,
            )
            .await
            .unwrap();
        id
    }

    async fn global_revision(&self) -> i64 {
        sqlx::query_scalar!("SELECT revision FROM config_revision WHERE org_id IS NULL")
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }

    async fn org_revision(&self, org: OrgId) -> i64 {
        sqlx::query_scalar!(
            "SELECT revision FROM config_revision WHERE org_id = $1",
            to_uuid(org.ulid())
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }
}

fn def(owner: Option<OrgId>, name: &str) -> McpServerDef {
    McpServerDef {
        owner_org: owner,
        name: name.to_owned(),
        alias: None,
        short_prefix: None,
        transport: UpstreamTransport::Http,
        url: Some(Url::parse("https://mcp.example.test/rpc").unwrap()),
        protocol: ProtocolPin::Auto,
        stdio_spec: None,
        openapi_spec: None,
        auth: UpstreamAuth::None,
        static_headers: BTreeMap::new(),
        forward_headers: Vec::new(),
        visibility: Visibility::Granted,
        network_exposure: NetworkExposure::Public,
        approval_status: ApprovalStatus::Active,
    }
}

fn cred(
    user: UserId,
    org: OrgId,
    server: McpServerId,
    kind: UserCredentialKind,
    secret: &str,
) -> NewUserCredential {
    NewUserCredential {
        user,
        org,
        server,
        kind,
        secret: SecretValue::new(secret.to_owned()),
        expires_at: None,
        scopes: Vec::new(),
        issuer: None,
        subject: None,
        binding_proof: None,
    }
}

const API_KEY: UserCredentialKind = UserCredentialKind::ApiKey;

fn audit() -> AuditEntry {
    AuditEntry {
        id: EventId::new(Ulid::new()),
        actor_kind: AuditActorKind::User,
        actor_id: "credential-test".to_owned(),
    }
}

#[tokio::test]
async fn credential_roundtrips_and_replaces_with_a_new_version() {
    bounded(async {
        let e = env("mcp_cred_roundtrip").await;
        let org = e.org("acme").await;
        let (user, server) = (
            e.user("u@example.test").await,
            e.server(None, "files").await,
        );
        let mut first = cred(user, org, server, UserCredentialKind::OAuth, "tok-1");
        first.expires_at = Some(Timestamp::from_second(2_000_000_000).unwrap());
        first.scopes = vec!["read".to_owned(), "write".to_owned()];
        first.issuer = Some("https://idp.example.test".to_owned());
        first.subject = Some("sub-1".to_owned());
        first.binding_proof = Some(vec![1, 2, 3]);
        assert_eq!(e.creds.put(&first, &audit()).await.unwrap(), 1);
        let stored = e
            .creds
            .get(user, server, UserCredentialKind::OAuth)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(stored.secret.expose(), "tok-1");
        assert_eq!(stored.version, 1);
        assert_eq!(stored.org, org);
        assert_eq!(stored.expires_at, first.expires_at);
        assert_eq!(stored.scopes, first.scopes);
        assert_eq!(stored.issuer, first.issuer);
        assert_eq!(stored.subject, first.subject);
        assert_eq!(stored.binding_proof, first.binding_proof);
        let second = cred(user, org, server, UserCredentialKind::OAuth, "tok-2");
        assert_eq!(e.creds.put(&second, &audit()).await.unwrap(), 2);
        let stored = e
            .creds
            .get(user, server, UserCredentialKind::OAuth)
            .await
            .unwrap()
            .unwrap();
        assert_eq!((stored.secret.expose(), stored.version), ("tok-2", 2));
        assert!(e.creds.get(user, server, API_KEY).await.unwrap().is_none());
        let listed = e.creds.list_for_server(server).await.unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].version, 2);
        assert!(
            e.creds
                .delete(user, server, UserCredentialKind::OAuth, &audit())
                .await
                .unwrap()
        );
        assert!(
            !e.creds
                .delete(user, server, UserCredentialKind::OAuth, &audit())
                .await
                .unwrap()
        );
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn user_credential_ciphertext_is_bound_to_user_server_kind_version() {
    bounded(async {
        let e = env("mcp_cred_binding").await;
        let org = e.org("acme").await;
        let (alice, bob) = (e.user("a@example.test").await, e.user("b@example.test").await);
        let (s1, s2) = (e.server(None, "one").await, e.server(None, "two").await);
        e.creds.put(&cred(alice, org, s1, API_KEY, "alice-secret"), &audit()).await.unwrap();
        e.creds.put(&cred(bob, org, s1, API_KEY, "bob-secret"), &audit()).await.unwrap();
        let move_row = |from: UserId, to: UserId| {
            let pool = e.pool.clone();
            async move {
                sqlx::query!(
                    "UPDATE mcp_user_credentials t SET ciphertext = f.ciphertext, dek_wrapped = f.dek_wrapped
                       FROM mcp_user_credentials f
                      WHERE f.user_id = $1 AND t.user_id = $2",
                    to_uuid(from.ulid()),
                    to_uuid(to.ulid())
                )
                .execute(&pool)
                .await
                .unwrap();
            }
        };
        move_row(alice, bob).await;
        assert_eq!(
            e.creds.get(bob, s1, API_KEY).await.unwrap_err(),
            UserCredentialError::Unreadable,
            "another user's row"
        );
        assert_eq!(
            e.creds.get(alice, s1, API_KEY).await.unwrap().unwrap().secret.expose(),
            "alice-secret"
        );
        sqlx::query!(
            "UPDATE mcp_user_credentials SET server_id = $1 WHERE user_id = $2",
            to_uuid(s2.ulid()),
            to_uuid(alice.ulid())
        )
        .execute(&e.pool)
        .await
        .unwrap();
        assert_eq!(
            e.creds.get(alice, s2, API_KEY).await.unwrap_err(),
            UserCredentialError::Unreadable,
            "another server"
        );
        sqlx::query!(
            "UPDATE mcp_user_credentials SET server_id = $1, kind = 'oauth' WHERE user_id = $2",
            to_uuid(s1.ulid()),
            to_uuid(alice.ulid())
        )
        .execute(&e.pool)
        .await
        .unwrap();
        assert_eq!(
            e.creds.get(alice, s1, UserCredentialKind::OAuth).await.unwrap_err(),
            UserCredentialError::Unreadable,
            "another kind"
        );
        sqlx::query!(
            "UPDATE mcp_user_credentials SET kind = 'api_key', version = version + 1 WHERE user_id = $1",
            to_uuid(alice.ulid())
        )
        .execute(&e.pool)
        .await
        .unwrap();
        assert_eq!(
            e.creds.get(alice, s1, API_KEY).await.unwrap_err(),
            UserCredentialError::Unreadable,
            "another version"
        );
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn credential_and_variable_writes_store_their_audit_row_in_the_same_transaction() {
    bounded(async {
        let e = env("mcp_cred_audit").await;
        let org = e.org("acme").await;
        let (user, server) = (
            e.user("u@example.test").await,
            e.server(None, "files").await,
        );
        let vars = PgUserVariables::new(
            &e.pools,
            sealer(&e.pools, ring(&[(&k1(), &e.material1)]), &k1()).await,
        );
        let secret = "never-in-the-audit-row";
        let (put, replace, removal) = (audit(), audit(), audit());
        e.creds
            .put(&cred(user, org, server, API_KEY, secret), &put)
            .await
            .unwrap();
        e.creds
            .put(&cred(user, org, server, API_KEY, secret), &replace)
            .await
            .unwrap();
        assert!(
            e.creds
                .delete(user, server, API_KEY, &removal)
                .await
                .unwrap()
        );
        // Nothing left to delete: no row, and so no audit row either.
        assert!(
            !e.creds
                .delete(user, server, API_KEY, &audit())
                .await
                .unwrap()
        );
        let values: BTreeMap<String, SecretValue> =
            BTreeMap::from([("TEAM".to_owned(), SecretValue::new(secret.to_owned()))]);
        let (var_put, var_removal) = (audit(), audit());
        vars.put(user, org, server, &values, &var_put)
            .await
            .unwrap();
        assert!(vars.delete(user, server, &var_removal).await.unwrap());
        assert!(!vars.delete(user, server, &audit()).await.unwrap());

        let rows = sqlx::query!(
            r#"SELECT id, action, target_kind, actor_id, org_id, details::text AS "details!"
                 FROM audit_log WHERE action LIKE 'mcp_user_%' ORDER BY at, id"#
        )
        .fetch_all(&e.pool)
        .await
        .unwrap();
        let actions: Vec<&str> = rows.iter().map(|row| row.action.as_str()).collect();
        assert_eq!(
            rows.len(),
            5,
            "two credential writes, one removal, one variable write, one removal: {actions:?}"
        );
        for expected in [&put, &replace, &removal, &var_put, &var_removal] {
            assert!(
                rows.iter().any(|row| row.id == to_uuid(expected.id.ulid())),
                "audit entry {:?} is missing from {actions:?}",
                expected.id
            );
        }
        for row in &rows {
            assert_eq!(row.actor_id, "credential-test");
            assert_eq!(row.org_id, Some(to_uuid(org.ulid())));
            assert!(!row.details.contains(secret), "{}", row.details);
        }
        let write_rows = rows
            .iter()
            .filter(|row| row.action == "mcp_user_credential_write")
            .count();
        assert_eq!(write_rows, 2);
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn user_variables_replace_whole_and_are_bound_to_user_server_version() {
    bounded(async {
        let e = env("mcp_user_variables").await;
        let vars = PgUserVariables::new(&e.pools, sealer(&e.pools, ring(&[(&k1(), &e.material1)]), &k1()).await);
        let org = e.org("acme").await;
        let (alice, bob) = (e.user("a@example.test").await, e.user("b@example.test").await);
        let (s1, s2) = (e.server(None, "one").await, e.server(None, "two").await);
        let set = |pairs: &[(&str, &str)]| -> BTreeMap<String, SecretValue> {
            pairs
                .iter()
                .map(|(k, v)| ((*k).to_owned(), SecretValue::new((*v).to_owned())))
                .collect()
        };
        assert!(vars.get(alice, s1).await.unwrap().is_none());
        assert_eq!(vars.put(alice, org, s1, &set(&[("TEAM", "red"), ("REGION", "eu")]), &audit()).await.unwrap(), 1);
        vars.put(bob, org, s1, &set(&[("TEAM", "bob")]), &audit()).await.unwrap();
        let stored = vars.get(alice, s1).await.unwrap().unwrap();
        assert_eq!(stored.version, 1);
        assert_eq!(stored.values["TEAM"].expose(), "red");
        assert_eq!(stored.values["REGION"].expose(), "eu");
        assert_eq!(vars.put(alice, org, s1, &set(&[("TEAM", "blue")]), &audit()).await.unwrap(), 2);
        let stored = vars.get(alice, s1).await.unwrap().unwrap();
        assert_eq!(stored.version, 2);
        assert_eq!(stored.values.keys().collect::<Vec<_>>(), ["TEAM"]);
        assert_eq!(stored.values["TEAM"].expose(), "blue");

        sqlx::query!(
            "UPDATE mcp_user_variables t SET ciphertext = f.ciphertext, dek_wrapped = f.dek_wrapped
               FROM mcp_user_variables f WHERE f.user_id = $1 AND t.user_id = $2",
            to_uuid(alice.ulid()),
            to_uuid(bob.ulid())
        )
        .execute(&e.pool)
        .await
        .unwrap();
        assert_eq!(vars.get(bob, s1).await.unwrap_err(), UserCredentialError::Unreadable, "another user");
        sqlx::query!(
            "UPDATE mcp_user_variables SET server_id = $1 WHERE user_id = $2",
            to_uuid(s2.ulid()),
            to_uuid(alice.ulid())
        )
        .execute(&e.pool)
        .await
        .unwrap();
        assert_eq!(vars.get(alice, s2).await.unwrap_err(), UserCredentialError::Unreadable, "another server");
        sqlx::query!(
            "UPDATE mcp_user_variables SET server_id = $1, version = version + 1 WHERE user_id = $2",
            to_uuid(s1.ulid()),
            to_uuid(alice.ulid())
        )
        .execute(&e.pool)
        .await
        .unwrap();
        assert_eq!(vars.get(alice, s1).await.unwrap_err(), UserCredentialError::Unreadable, "another version");
        assert!(vars.delete(bob, s1, &audit()).await.unwrap());
        assert!(!vars.delete(bob, s1, &audit()).await.unwrap());
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn row_opens_only_with_its_own_org_key() {
    bounded(async {
        let e = env("mcp_cred_org_key").await;
        let (a, b) = (e.org("a").await, e.org("b").await);
        let sealer = sealer(&e.pools, ring(&[(&k1(), &e.material1)]), &k1()).await;
        let sealed = sealer.seal(a, b"row", b"plain").await.unwrap();
        assert_eq!(&**sealer.open(a, b"row", &sealed).await.unwrap(), b"plain");
        assert!(matches!(
            sealer.open(b, b"row", &sealed).await,
            Err(OrgSealError::Envelope(_))
        ));
        assert!(matches!(
            sealer.open(a, b"other", &sealed).await,
            Err(OrgSealError::Envelope(_))
        ));
        let tampered = UserSealed {
            ciphertext: sealed.ciphertext.clone(),
            dek_wrapped: sealed.ciphertext.clone(),
        };
        assert!(sealer.open(a, b"row", &tampered).await.is_err());
        let org_keys = sqlx::query_scalar!("SELECT count(*) AS \"n!\" FROM org_deks")
            .fetch_one(&e.pool)
            .await
            .unwrap();
        assert_eq!(org_keys, 2);
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn credential_put_if_version_rejects_stale_writer() {
    bounded(async {
        let e = env("mcp_cred_put_if_version").await;
        let org = e.org("acme").await;
        let (user, server) = (
            e.user("u@example.test").await,
            e.server(None, "files").await,
        );
        e.creds
            .put(&cred(user, org, server, API_KEY, "v1"), &audit())
            .await
            .unwrap();
        let writers: Vec<NewUserCredential> = (0..8)
            .map(|i| cred(user, org, server, API_KEY, &format!("writer-{i}")))
            .collect();
        let outcomes = join_all(writers.iter().map(|w| e.creds.put_if_version(w, 1))).await;
        let outcomes: Vec<PutOutcome> = outcomes.into_iter().map(Result::unwrap).collect();
        let winners: Vec<usize> = (0..8)
            .filter(|i| outcomes[*i] == PutOutcome::Stored { version: 2 })
            .collect();
        assert_eq!(winners.len(), 1, "{outcomes:?}");
        assert_eq!(
            outcomes.iter().filter(|o| **o == PutOutcome::Stale).count(),
            7
        );
        let stored = e.creds.get(user, server, API_KEY).await.unwrap().unwrap();
        assert_eq!(stored.version, 2);
        assert_eq!(stored.secret.expose(), format!("writer-{}", winners[0]));
        assert_eq!(
            e.creds
                .put_if_version(&cred(user, org, server, API_KEY, "late"), 1)
                .await
                .unwrap(),
            PutOutcome::Stale
        );
        assert_eq!(
            e.creds
                .get(user, server, API_KEY)
                .await
                .unwrap()
                .unwrap()
                .secret
                .expose(),
            format!("writer-{}", winners[0])
        );
        e.close().await;
    })
    .await;
}

async fn rotate_to_k2(e: &Env) {
    let store = PgKekStore::new(&e.pools);
    let lock = PgJobLock::connect(
        &SecretValue::new(e.db.url()),
        InstanceId::new(Ulid::new()),
        &e.pools,
        Duration::from_secs(5),
    )
    .await
    .unwrap();
    let lease = lock
        .try_acquire(JobName("kek_rewrap"))
        .await
        .unwrap()
        .unwrap();
    store.request_rotation(&k2()).await.unwrap();
    store.activate(&lease, &k2(), TTL).await.unwrap();
    let both = ring(&[(&k1(), &e.material1), (&k2(), &e.material2)]);
    let deks = PgWrappedDekRepo::new(&e.pools);
    let batch = deks.next_batch(&lease, &k2(), 500).await.unwrap();
    for row in &batch {
        let rewrapped =
            litellm_ports::secrets::Envelope::rewrap(&both, &row.kek_id, &row.wrapped_dek, &k2())
                .unwrap();
        assert!(deks.replace(&lease, row, &k2(), &rewrapped).await.unwrap());
    }
    store.finish(&lease).await.unwrap();
    lock.release(&lease).await.unwrap();
    lock.close().await;
}

#[tokio::test]
async fn row_dek_is_wrapped_by_org_dek_and_kek_rotation_leaves_rows_untouched() {
    bounded(async {
        let e = env("mcp_cred_kek_rotation").await;
        let org = e.org("acme").await;
        let (user, server) = (
            e.user("u@example.test").await,
            e.server(None, "files").await,
        );
        e.creds
            .put(&cred(user, org, server, API_KEY, "keep-me"), &audit())
            .await
            .unwrap();
        let before = sqlx::query!("SELECT ciphertext, dek_wrapped FROM mcp_user_credentials")
            .fetch_one(&e.pool)
            .await
            .unwrap();
        let org_before = sqlx::query!("SELECT kek_id, wrapped_dek FROM org_deks")
            .fetch_one(&e.pool)
            .await
            .unwrap();
        assert_eq!(org_before.kek_id, "k1");
        rotate_to_k2(&e).await;
        let after = sqlx::query!("SELECT ciphertext, dek_wrapped FROM mcp_user_credentials")
            .fetch_one(&e.pool)
            .await
            .unwrap();
        assert_eq!(after.ciphertext, before.ciphertext);
        assert_eq!(after.dek_wrapped, before.dek_wrapped);
        let org_after = sqlx::query!("SELECT kek_id, wrapped_dek FROM org_deks")
            .fetch_one(&e.pool)
            .await
            .unwrap();
        assert_eq!(org_after.kek_id, "k2");
        assert_ne!(org_after.wrapped_dek, org_before.wrapped_dek);
        let rotated = PgUpstreamCredentials::new(
            &e.pools,
            sealer(&e.pools, ring(&[(&k2(), &e.material2)]), &k2()).await,
        );
        assert_eq!(
            rotated
                .get(user, server, API_KEY)
                .await
                .unwrap()
                .unwrap()
                .secret
                .expose(),
            "keep-me"
        );
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn deleting_org_shreds_org_dek_and_purges_user_credentials() {
    bounded(async {
        let e = env("mcp_cred_org_delete").await;
        let (doomed, kept) = (e.org("doomed").await, e.org("kept").await);
        let (user, server) = (e.user("u@example.test").await, e.server(None, "files").await);
        e.creds.put(&cred(user, doomed, server, API_KEY, "gone-soon"), &audit()).await.unwrap();
        let other = e.user("o@example.test").await;
        e.creds.put(&cred(other, kept, server, API_KEY, "stays"), &audit()).await.unwrap();
        let root_user = UserId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO users (id, email, platform_role) VALUES ($1, 'root@example.test', 'platform_admin')",
            to_uuid(root_user.ulid())
        )
        .execute(&e.pool)
        .await
        .unwrap();
        let root = Actor {
            subject: Subject {
                caller: Caller::Session { user: root_user },
                grants: vec![RoleGrant {
                    role: Role::PlatformAdmin,
                    scope: RoleScope::Platform,
                }],
            },
            audit_id: root_user.to_string(),
        };
        let tenancy = Tenancy::new(PgTenancyRepo::new(&e.pools), UlidGen, LicenseHandle::new().0);
        tenancy.delete_org(&root, doomed).await.unwrap();
        let remaining = sqlx::query_scalar!("SELECT org_id FROM org_deks")
            .fetch_all(&e.pool)
            .await
            .unwrap();
        assert_eq!(remaining, vec![to_uuid(kept.ulid())]);
        let fresh = PgUpstreamCredentials::new(
            &e.pools,
            sealer(&e.pools, ring(&[(&k1(), &e.material1)]), &k1()).await,
        );
        assert!(
            fresh.get(user, server, API_KEY).await.unwrap().is_none(),
            "the credentials of a deleted organization are purged with it"
        );
        assert_eq!(
            fresh.get(other, server, API_KEY).await.unwrap().unwrap().secret.expose(),
            "stays"
        );
        assert_eq!(
            fresh
                .put(&cred(user, doomed, server, API_KEY, "again"), &audit())
                .await
                .unwrap_err(),
            UserCredentialError::Unreadable
        );
        let key_rows = sqlx::query_scalar!("SELECT count(*) AS \"n!\" FROM org_deks WHERE org_id = $1", to_uuid(doomed.ulid()))
            .fetch_one(&e.pool)
            .await
            .unwrap();
        assert_eq!(key_rows, 0, "a deleted organization gets no new data key");
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn credential_debug_and_errors_carry_no_ciphertext() {
    bounded(async {
        let e = env("mcp_cred_debug").await;
        let org = e.org("acme").await;
        let (user, server) = (
            e.user("u@example.test").await,
            e.server(None, "files").await,
        );
        let new = cred(user, org, server, API_KEY, "super-secret-value");
        e.creds.put(&new, &audit()).await.unwrap();
        let ciphertext = sqlx::query_scalar!("SELECT ciphertext FROM mcp_user_credentials")
            .fetch_one(&e.pool)
            .await
            .unwrap();
        let stored = e.creds.get(user, server, API_KEY).await.unwrap().unwrap();
        let sealed = UserSealed {
            ciphertext: ciphertext.clone(),
            dek_wrapped: vec![9; 60],
        };
        let rendered = [
            format!("{:?}", e.creds),
            format!("{new:?}"),
            format!("{stored:?}"),
            format!("{sealed:?}"),
            format!("{:?}", UserCredentialError::Unreadable),
            UserCredentialError::Unreadable.to_string(),
        ]
        .join("\n");
        assert!(!rendered.contains("super-secret-value"));
        let hex: String = ciphertext.iter().map(|b| format!("{b:02x}")).collect();
        assert!(!rendered.contains(&hex));
        assert!(!rendered.contains(&format!("{ciphertext:?}")));
        e.close().await;
    })
    .await;
}

fn grant(user: UserId, team: TeamId, client: OAuthClientId, hash: [u8; 32]) -> GrantRecord {
    GrantRecord {
        id: OAuthGrantId::new(Ulid::new()),
        user,
        client,
        team,
        key: None,
        kind: GrantKind::Mcp,
        scopes: BTreeSet::from([OAuthScope::Mcp]),
        audience: Url::parse("https://gw.example.test/mcp").unwrap(),
        row: GrantRow {
            current_refresh_hash: hash,
            retired_refresh_hashes: Vec::new(),
            revoked: false,
            refresh_expires_at: Timestamp::from_second(4_000_000_000).unwrap(),
        },
        created_at: Timestamp::from_second(1_800_000_000).unwrap(),
    }
}

async fn family(e: &Env) -> (PgGrants, GrantRecord, UserId) {
    let org = e.org("acme").await;
    let (user, team) = (e.user("u@example.test").await, e.team(org, "t").await);
    let client = OAuthClientId::new(Ulid::new());
    PgOAuthClients::new(&e.pools)
        .create(&RegisteredClient {
            client_id: client,
            redirect_uris: vec!["http://127.0.0.1:7777/cb".to_owned()],
            client_name: Some("tool".to_owned()),
            software_id: None,
            kind: ClientKind::Public,
        })
        .await
        .unwrap();
    let grants = PgGrants::new(&e.pools);
    let record = grant(user, team, client, [1; 32]);
    grants.create(&record).await.unwrap();
    (grants, record, user)
}

const NOW: i64 = 1_900_000_000;

fn now() -> Timestamp {
    Timestamp::from_second(NOW).unwrap()
}

#[tokio::test]
async fn refresh_rotation_reuse_revokes_family_atomically() {
    bounded(async {
        let e = env("mcp_oauth_rotation").await;
        let (grants, record, user) = family(&e).await;
        let id = record.id;
        assert_eq!(
            grants.rotate(id, &[1; 32], &[2; 32], now()).await.unwrap(),
            RefreshOutcome::Rotated
        );
        let current = grants.get_by_hash(&[2; 32]).await.unwrap().unwrap();
        assert_eq!(current.id, id);
        assert_eq!(current.row.current_refresh_hash, [2; 32]);
        assert_eq!(current.row.retired_refresh_hashes, vec![[1; 32]]);
        assert!(!current.row.revoked);
        assert_eq!(current.scopes, record.scopes);
        assert_eq!(current.audience, record.audience);
        assert_eq!(current.created_at, record.created_at);
        let via_retired = grants.get_by_hash(&[1; 32]).await.unwrap().unwrap();
        assert_eq!(via_retired.id, id);
        assert_eq!(
            grants.rotate(id, &[1; 32], &[3; 32], now()).await.unwrap(),
            RefreshOutcome::ReuseDetected
        );
        assert!(
            grants
                .get_by_hash(&[2; 32])
                .await
                .unwrap()
                .unwrap()
                .row
                .revoked
        );
        assert_eq!(
            grants.rotate(id, &[2; 32], &[4; 32], now()).await.unwrap(),
            RefreshOutcome::ReuseDetected,
            "the legitimate holder is cut off with the family"
        );
        assert!(grants.get_by_hash(&[4; 32]).await.unwrap().is_none());
        let listed = grants.list(user).await.unwrap();
        assert_eq!(listed.len(), 1);
        assert!(listed[0].revoked);
        assert!(!grants.revoke_family(id).await.unwrap());
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn concurrent_refresh_with_one_token_rotates_once_and_revokes_the_family() {
    bounded(async {
        let e = env("mcp_oauth_rotation_race").await;
        let (grants, record, _) = family(&e).await;
        let next: Vec<[u8; 32]> = (10..18u8).map(|i| [i; 32]).collect();
        let outcomes = join_all(
            next.iter()
                .map(|hash| grants.rotate(record.id, &[1; 32], hash, now())),
        )
        .await;
        let outcomes: Vec<RefreshOutcome> = outcomes.into_iter().map(Result::unwrap).collect();
        assert_eq!(
            outcomes
                .iter()
                .filter(|o| **o == RefreshOutcome::Rotated)
                .count(),
            1,
            "{outcomes:?}"
        );
        assert_eq!(
            outcomes
                .iter()
                .filter(|o| **o == RefreshOutcome::ReuseDetected)
                .count(),
            7
        );
        let winner = (0..8)
            .find(|i| outcomes[*i] == RefreshOutcome::Rotated)
            .unwrap();
        let state = grants.get_by_hash(&next[winner]).await.unwrap().unwrap();
        assert!(
            state.row.revoked,
            "the losers saw a retired token and revoked the family"
        );
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn expired_refresh_leaves_the_family_untouched() {
    bounded(async {
        let e = env("mcp_oauth_expired").await;
        let (grants, record, _) = family(&e).await;
        let late = Timestamp::from_second(4_100_000_000).unwrap();
        assert_eq!(
            grants
                .rotate(record.id, &[1; 32], &[2; 32], late)
                .await
                .unwrap(),
            RefreshOutcome::Expired
        );
        let state = grants.get_by_hash(&[1; 32]).await.unwrap().unwrap();
        assert!(!state.row.revoked);
        assert_eq!(state.row.current_refresh_hash, [1; 32]);
        assert!(state.row.retired_refresh_hashes.is_empty());
        assert_eq!(
            grants
                .rotate(record.id, &[1; 32], &[2; 32], now())
                .await
                .unwrap(),
            RefreshOutcome::Rotated
        );
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn oauth_client_roundtrips_and_is_kept_while_grants_exist() {
    bounded(async {
        let e = env("mcp_oauth_client").await;
        let (_, record, user) = family(&e).await;
        let clients = PgOAuthClients::new(&e.pools);
        let stored = clients.get(record.client).await.unwrap().unwrap();
        assert_eq!(
            stored.redirect_uris,
            vec!["http://127.0.0.1:7777/cb".to_owned()]
        );
        assert_eq!(stored.client_name.as_deref(), Some("tool"));
        clients.touch_used(record.client, now()).await.unwrap();
        assert!(
            !clients.delete(record.client).await.unwrap(),
            "grants reference it"
        );
        assert!(clients.get(record.client).await.unwrap().is_some());
        let grants = PgGrants::new(&e.pools);
        assert_eq!(grants.revoke_for_user(user).await.unwrap(), 1);
        assert_eq!(grants.revoke_for_user(user).await.unwrap(), 0);
        let unused = OAuthClientId::new(Ulid::new());
        clients
            .create(&RegisteredClient {
                client_id: unused,
                redirect_uris: vec!["http://127.0.0.1:7778/cb".to_owned()],
                client_name: None,
                software_id: None,
                kind: ClientKind::Public,
            })
            .await
            .unwrap();
        assert!(clients.delete(unused).await.unwrap());
        assert!(clients.get(unused).await.unwrap().is_none());
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn server_write_bumps_only_owning_scope_revision() {
    bounded(async {
        let e = env("mcp_revision_scope").await;
        let (a, b) = (e.org("a").await, e.org("b").await);
        let (g0, a0, b0) = (
            e.global_revision().await,
            e.org_revision(a).await,
            e.org_revision(b).await,
        );
        e.server(Some(a), "private").await;
        assert_eq!(
            (
                e.global_revision().await,
                e.org_revision(a).await,
                e.org_revision(b).await
            ),
            (g0, a0 + 1, b0)
        );
        e.server(None, "shared").await;
        assert_eq!(
            (
                e.global_revision().await,
                e.org_revision(a).await,
                e.org_revision(b).await
            ),
            (g0 + 1, a0 + 1, b0)
        );
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn health_write_does_not_bump_config_revision() {
    bounded(async {
        let e = env("mcp_health_revision").await;
        let org = e.org("a").await;
        let server = e.server(Some(org), "private").await;
        let global = e.server(None, "shared").await;
        let before = e.source.read_revisions().await.unwrap();
        e.repo
            .record_health(server, HealthStatus::Healthy, None, "inst-1")
            .await
            .unwrap();
        e.repo
            .record_health(global, HealthStatus::Unhealthy, Some(HealthErrorClass::Timeout), "inst-1")
            .await
            .unwrap();
        e.repo
            .record_health(server, HealthStatus::Unhealthy, Some(HealthErrorClass::AuthRequired), "inst-2")
            .await
            .unwrap();
        assert_eq!(e.source.read_revisions().await.unwrap(), before);
        let row = sqlx::query!(
            "SELECT status, error_class, checked_by_instance FROM mcp_server_health WHERE server_id = $1",
            to_uuid(server.ulid())
        )
        .fetch_one(&e.pool)
        .await
        .unwrap();
        assert_eq!(
            (row.status.as_str(), row.error_class.as_deref(), row.checked_by_instance.as_deref()),
            ("unhealthy", Some("auth_required"), Some("inst-2"))
        );
        assert_eq!(
            e.repo
                .record_health(McpServerId::new(Ulid::new()), HealthStatus::Healthy, None, "x")
                .await
                .unwrap_err(),
            McpRepoError::UnknownServer
        );
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn org_private_server_name_may_repeat_across_orgs() {
    bounded(async {
        let e = env("mcp_server_names").await;
        let (a, b) = (e.org("a").await, e.org("b").await);
        e.server(Some(a), "tools").await;
        e.server(Some(b), "tools").await;
        e.server(None, "tools").await;
        for owner in [Some(a), None] {
            assert_eq!(
                e.repo
                    .insert_server(
                        McpServerId::new(Ulid::new()),
                        &def(owner, "tools"),
                        litellm_domain::money::Money::ZERO,
                        None
                    )
                    .await
                    .unwrap_err(),
                McpRepoError::NameTaken
            );
        }
        let mut prefixed = def(Some(a), "p1");
        prefixed.short_prefix = Some("px".to_owned());
        e.repo
            .insert_server(
                McpServerId::new(Ulid::new()),
                &prefixed,
                litellm_domain::money::Money::ZERO,
                None,
            )
            .await
            .unwrap();
        let mut clash = def(Some(b), "p2");
        clash.short_prefix = Some("px".to_owned());
        assert_eq!(
            e.repo
                .insert_server(
                    McpServerId::new(Ulid::new()),
                    &clash,
                    litellm_domain::money::Money::ZERO,
                    None
                )
                .await
                .unwrap_err(),
            McpRepoError::PrefixTaken
        );
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn sandbox_view_lists_instances_through_the_read_only_view() {
    bounded(async {
        let e = env("mcp_sandbox_view").await;
        let (a, b) = (e.org("a").await, e.org("b").await);
        let server = e.server(None, "stdio_tool").await;
        let user = e.user("u@example.test").await;
        let insert = |org: Option<OrgId>, state: &'static str| {
            let pool = e.pool.clone();
            async move {
                let id = Ulid::new();
                sqlx::query!(
                    "INSERT INTO sandbox.instances
                        (id, server_id, org_id, user_id, spec_version, isolation_key, env_fingerprint,
                         state, backend, expires_at)
                     VALUES ($1, $2, $3, $4, 3, $5, $6, $7, 'process', now() + interval '1 hour')",
                    to_uuid(id),
                    to_uuid(server.ulid()),
                    org.map(|org| to_uuid(org.ulid())),
                    to_uuid(user.ulid()),
                    format!("user:{id}"),
                    vec![7u8; 32],
                    state
                )
                .execute(&pool)
                .await
                .unwrap();
                InstanceId::new(id)
            }
        };
        let in_a = insert(Some(a), "running").await;
        let in_b = insert(Some(b), "gone").await;
        let global = insert(None, "starting").await;
        let view = SandboxInstancesView::new(&e.pools);
        let all = view.list(None).await.unwrap();
        let ids: BTreeSet<InstanceId> = all.iter().map(|row| row.instance_id).collect();
        assert_eq!(ids, BTreeSet::from([in_a, in_b, global]));
        let only_a = view.list(Some(a)).await.unwrap();
        assert_eq!(only_a.len(), 1);
        assert_eq!(only_a[0].instance_id, in_a);
        assert_eq!(only_a[0].state, InstanceState::Running);
        assert_eq!(only_a[0].server, server);
        assert_eq!(only_a[0].org, Some(a));
        assert_eq!(only_a[0].user, Some(user));
        assert_eq!(only_a[0].spec_version, 3);
        assert_eq!(only_a[0].backend, "process");
        assert_eq!(
            all.iter().find(|row| row.instance_id == in_b).unwrap().state,
            InstanceState::Gone
        );
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn snapshot_loads_model_group_grants_and_mcp_grants_separately() {
    bounded(async {
        let e = env("mcp_snapshot").await;
        let (a, b) = (e.org("a").await, e.org("b").await);
        let team = e.team(a, "t").await;
        let user = e.user("u@example.test").await;
        let global = e.server(None, "shared").await;
        let private = e.server(Some(a), "private").await;
        let foreign = e.server(Some(b), "foreign").await;
        let group = litellm_test_suite::tenant::ModelFixture::group(
            &e.pool,
            None,
            "gpt",
            litellm_domain::admission::models::ModelGroupKind::Exact,
            &litellm_test_suite::tenant::GroupPolicy::default(),
        )
        .await
        .unwrap();
        let toolset = McpToolsetId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO mcp_toolsets (id, owner_org, name) VALUES ($1, $2, 'bundle')",
            to_uuid(toolset.ulid()),
            to_uuid(a.ulid())
        )
        .execute(&e.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO mcp_toolset_tools (toolset_id, server_id, tool_name) VALUES ($1, $2, 'read'), ($1, $2, 'write')",
            to_uuid(toolset.ulid()),
            to_uuid(global.ulid())
        )
        .execute(&e.pool)
        .await
        .unwrap();
        for target in [Some(global), Some(private), Some(foreign)] {
            sqlx::query!(
                "INSERT INTO grants (id, mcp_server_id, team_id, created_by_user_id)
                 VALUES ($1, $2, $3, $4)",
                to_uuid(Ulid::new()),
                target.map(|s| to_uuid(s.ulid())),
                to_uuid(team.ulid()),
                to_uuid(user.ulid())
            )
            .execute(&e.pool)
            .await
            .unwrap();
        }
        sqlx::query!(
            "INSERT INTO grants (id, mcp_toolset_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
            to_uuid(Ulid::new()),
            to_uuid(toolset.ulid()),
            to_uuid(a.ulid()),
            to_uuid(user.ulid())
        )
        .execute(&e.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO grants (id, model_group_id, team_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
            to_uuid(Ulid::new()),
            to_uuid(group.ulid()),
            to_uuid(team.ulid()),
            to_uuid(user.ulid())
        )
        .execute(&e.pool)
        .await
        .unwrap();
        sqlx::query!(
            // Each server states its default price when it is inserted (ruling 108): these replace it.
            "INSERT INTO mcp_tool_prices (server_id, tool_name, unit_price) VALUES ($1, '*', 0.25), ($1, 'read', 1.5), ($2, '*', 9)
             ON CONFLICT (server_id, tool_name) DO UPDATE SET unit_price = EXCLUDED.unit_price",
            to_uuid(global.ulid()),
            to_uuid(foreign.ulid())
        )
        .execute(&e.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO mcp_permissions (id, subject_kind, subject_id, servers, tool_allow, tool_block, tool_search_enabled)
             VALUES ($1, 'team', $2, $3, $4, $5, false)",
            to_uuid(Ulid::new()),
            to_uuid(team.ulid()),
            &[to_uuid(global.ulid())][..],
            serde_json::json!({ global.to_string(): ["read"] }),
            serde_json::json!([{ "server": global.to_string(), "tool": "write" }])
        )
        .execute(&e.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO mcp_servers (id, name, transport, url, auth)
             VALUES ($1, 'poisoned', 'http', 'https://x.example.test', $2)",
            to_uuid(Ulid::new()),
            serde_json::json!({ "kind": "none", "client_secret": "leaked" })
        )
        .execute(&e.pool)
        .await
        .unwrap();

        let snapshot = e.source.load_full().await.unwrap();
        let org_a = &snapshot.orgs[&a];
        assert_eq!(org_a.grants.len(), 1, "only the model group grant");
        assert_eq!(org_a.grants[0].grantee, Grantee::Team(team));
        assert_eq!(org_a.grants[0].model_group_id, group);
        let targets: BTreeSet<String> = org_a
            .mcp
            .grants
            .iter()
            .map(|g| match g.target {
                McpGrantTarget::Server(id) => id.to_string(),
                McpGrantTarget::Toolset(id) => id.to_string(),
            })
            .collect();
        assert_eq!(
            targets,
            BTreeSet::from([global.to_string(), private.to_string(), toolset.to_string()]),
            "grants of the org's grantees, including a global server, never another org's server"
        );
        assert!(snapshot.orgs[&b].mcp.grants.is_empty());

        let global_names: Vec<&str> = snapshot
            .global
            .mcp
            .servers
            .iter()
            .map(|s| s.def.name.as_str())
            .collect();
        assert_eq!(global_names, vec!["shared"], "the poisoned row is left out");
        let org_names = |org: OrgId| -> Vec<&str> {
            snapshot.orgs[&org]
                .mcp
                .servers
                .iter()
                .map(|s| s.def.name.as_str())
                .collect()
        };
        assert_eq!(org_names(a), vec!["private"]);
        assert_eq!(org_names(b), vec!["foreign"]);

        assert_eq!(org_a.mcp.toolsets.len(), 1);
        let tools = &org_a.mcp.toolsets[0].tools.tools[&global];
        assert_eq!(tools, &BTreeSet::from(["read".to_owned(), "write".to_owned()]));
        assert_eq!(snapshot.global.mcp.prices.len(), 2);
        assert!(
            snapshot
                .global
                .mcp
                .prices
                .iter()
                .any(|p| p.tool == PriceKey::Star && p.unit.amount().to_string() == "0.25")
        );
        assert_eq!(snapshot.orgs[&b].mcp.prices.len(), 1);
        // The private server states its default price of 0 (ruling 108); no other price is the org's.
        assert_eq!(org_a.mcp.prices.len(), 1);
        assert!(org_a.mcp.prices[0].server == private && org_a.mcp.prices[0].tool == PriceKey::Star);
        assert!(org_a.mcp.prices[0].unit.amount().is_zero());

        assert_eq!(org_a.mcp.permissions.len(), 1);
        let permission = &org_a.mcp.permissions[0];
        assert_eq!(permission.grantee, Grantee::Team(team));
        assert_eq!(permission.permissions.servers, Some(BTreeSet::from([global])));
        assert_eq!(permission.permissions.toolsets, None);
        assert_eq!(
            permission.permissions.tool_allow,
            Some(BTreeMap::from([(global, BTreeSet::from(["read".to_owned()]))]))
        );
        assert_eq!(
            permission.permissions.tool_block,
            BTreeSet::from([(global, "write".to_owned())])
        );
        assert_eq!(permission.permissions.tool_search, TriState::Off);
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn sso_assertions_are_sealed_and_bound_to_user_and_identity_provider() {
    bounded(async {
        let e = env("mcp_sso_assertions").await;
        let store = PgSsoAssertions::new(
            &e.pools,
            sealer(&e.pools, ring(&[(&k1(), &e.material1)]), &k1()).await,
        );
        let org = e.org("acme").await;
        let (alice, bob) = (
            e.user("a@example.test").await,
            e.user("b@example.test").await,
        );
        let mut idps = Vec::new();
        for name in ["one", "two"] {
            let id = IdentityProviderId::new(Ulid::new());
            sqlx::query!(
                "INSERT INTO identity_providers (id, name, kind, config, max_role)
                 VALUES ($1, $2, 'oidc', '{}'::jsonb, 'member')",
                to_uuid(id.ulid()),
                name
            )
            .execute(&e.pool)
            .await
            .unwrap();
            idps.push(id);
        }
        let (idp, other_idp) = (idps[0], idps[1]);
        let expires_at = Timestamp::now() + Duration::from_secs(3600);
        let stored = |user, token: &str, refresh: Option<&str>| StoredSsoAssertion {
            user,
            org,
            idp,
            assertion: SsoAssertion {
                subject_token: SecretValue::new(token.to_owned()),
                refresh_token: refresh.map(|r| SecretValue::new(r.to_owned())),
                expires_at,
            },
        };
        assert!(store.get(alice, idp).await.unwrap().is_none());
        store
            .put(&stored(alice, "alice-id-token", Some("alice-refresh")))
            .await
            .unwrap();
        store.put(&stored(bob, "bob-id-token", None)).await.unwrap();
        let read = store.get(alice, idp).await.unwrap().unwrap();
        assert_eq!(read.org, org);
        assert_eq!(read.assertion.subject_token.expose(), "alice-id-token");
        assert_eq!(
            read.assertion.refresh_token.unwrap().expose(),
            "alice-refresh"
        );
        assert_eq!(
            read.assertion.expires_at.as_second(),
            expires_at.as_second()
        );

        store
            .put(&stored(alice, "alice-renewed", None))
            .await
            .unwrap();
        let renewed = store.get(alice, idp).await.unwrap().unwrap();
        assert_eq!(renewed.assertion.subject_token.expose(), "alice-renewed");
        assert!(renewed.assertion.refresh_token.is_none());
        let rows = sqlx::query_scalar!(
            r#"SELECT count(*) AS "count!" FROM mcp_sso_assertions WHERE user_id = $1"#,
            to_uuid(alice.ulid())
        )
        .fetch_one(&e.pool)
        .await
        .unwrap();
        assert_eq!(rows, 1, "a renewal replaces the row");

        let raw = sqlx::query_scalar!(
            "SELECT ciphertext FROM mcp_sso_assertions WHERE user_id = $1",
            to_uuid(bob.ulid())
        )
        .fetch_one(&e.pool)
        .await
        .unwrap();
        assert!(!raw.windows(12).any(|w| w == b"bob-id-token"));

        sqlx::query!(
            "UPDATE mcp_sso_assertions t SET ciphertext = f.ciphertext, dek_wrapped = f.dek_wrapped
               FROM mcp_sso_assertions f WHERE f.user_id = $1 AND t.user_id = $2",
            to_uuid(alice.ulid()),
            to_uuid(bob.ulid())
        )
        .execute(&e.pool)
        .await
        .unwrap();
        assert_eq!(
            store.get(bob, idp).await.unwrap_err(),
            UserCredentialError::Unreadable,
            "another user"
        );
        sqlx::query!(
            "UPDATE mcp_sso_assertions SET idp_id = $1 WHERE user_id = $2",
            to_uuid(other_idp.ulid()),
            to_uuid(alice.ulid())
        )
        .execute(&e.pool)
        .await
        .unwrap();
        assert_eq!(
            store.get(alice, other_idp).await.unwrap_err(),
            UserCredentialError::Unreadable,
            "another identity provider"
        );
        assert!(store.delete(bob, idp).await.unwrap());
        assert!(!store.delete(bob, idp).await.unwrap());
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn snapshot_carries_the_server_rate_limits() {
    bounded(async {
        let e = env("mcp_server_rates").await;
        let limited = e.server(None, "limited").await;
        let open = e.server(None, "open").await;
        sqlx::query!(
            "UPDATE mcp_servers SET rpm = 120, max_concurrent_requests = 4 WHERE id = $1",
            to_uuid(limited.ulid())
        )
        .execute(&e.pool)
        .await
        .unwrap();
        let snapshot = e.source.load_full().await.unwrap();
        let limits = |id: McpServerId| {
            let row = snapshot
                .global
                .mcp
                .servers
                .iter()
                .find(|s| s.id == id)
                .unwrap();
            (row.rpm, row.max_concurrent_requests)
        };
        assert_eq!(limits(limited), (Some(120), Some(4)));
        assert_eq!(limits(open), (None, None));
        e.close().await;
    })
    .await;
}

struct SecretsSnapshot {
    env: Env,
    snapshot: ConfigSnapshotData,
    configured: McpServerId,
    plain: McpServerId,
    malformed: McpServerId,
    bound: McpServerId,
    named_secret: McpServerId,
    credential: CredentialId,
    variables_credential: CredentialId,
}

impl SecretsSnapshot {
    async fn load(case: &str) -> SecretsSnapshot {
        let env = env(case).await;
        let configured = env.server(None, "configured").await;
        let plain = env.server(None, "plain").await;
        let malformed = env.server(None, "malformed").await;
        let bound = env.server(None, "bound").await;
        let named_secret = env.server(None, "named_secret").await;
        let credential = CredentialId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO credentials (id, name, credential_kind, ciphertext, wrapped_dek, kek_id)
             VALUES ($1, 'server key', 'api_key', '\\x00', '\\x00', 'kek-1')",
            to_uuid(credential.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE mcp_servers SET credential_id = $2, allow_caller_credential_override = true,
                    variables = $3::jsonb WHERE id = $1",
            to_uuid(configured.ulid()),
            to_uuid(credential.ulid()),
            serde_json::json!([
                {"name": "TENANT", "scope": "user", "secret": true, "description": "tenant id"},
                {"name": "REGION", "scope": "global", "secret": false}
            ])
        )
        .execute(&env.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE mcp_servers SET variables = $2::jsonb WHERE id = $1",
            to_uuid(malformed.ulid()),
            serde_json::json!([{"name": "X", "scope": "everyone", "secret": false}])
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let variables_credential = CredentialId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO credentials
               (id, name, credential_kind, allowed_origins, ciphertext, wrapped_dek, kek_id)
             VALUES ($1, 'server variables', 'integration_secret', '{https://mcp.example.com}',
                     '\\x00', '\\x00', 'kek-1')",
            to_uuid(variables_credential.ulid())
        )
        .execute(&env.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE mcp_servers SET variables_credential_id = $2, variables = $3::jsonb
              WHERE id = $1",
            to_uuid(bound.ulid()),
            to_uuid(variables_credential.ulid()),
            serde_json::json!([{"name": "KEY", "scope": "global", "secret": true}])
        )
        .execute(&env.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE mcp_servers SET variables = $2::jsonb WHERE id = $1",
            to_uuid(named_secret.ulid()),
            serde_json::json!([{
                "name": "KEY",
                "scope": "global",
                "secret": true,
                "reference": "secret://env/MCP_KEY"
            }])
        )
        .execute(&env.pool)
        .await
        .unwrap();
        let snapshot = env.source.load_full().await.unwrap();
        SecretsSnapshot {
            env,
            snapshot,
            configured,
            plain,
            malformed,
            bound,
            named_secret,
            credential,
            variables_credential,
        }
    }

    fn row(&self, id: McpServerId) -> Option<&McpServerRow> {
        self.snapshot.global.mcp.servers.iter().find(|s| s.id == id)
    }
}

#[tokio::test]
async fn snapshot_carries_the_credential_a_server_references() {
    bounded(async {
        let s = SecretsSnapshot::load("mcp_server_credential_id").await;
        assert_eq!(
            s.row(s.configured).unwrap().credential_id,
            Some(s.credential)
        );
        assert_eq!(s.row(s.plain).unwrap().credential_id, None);
        s.env.close().await;
    })
    .await;
}

#[tokio::test]
async fn snapshot_carries_the_variables_a_server_declares() {
    bounded(async {
        let s = SecretsSnapshot::load("mcp_server_variables").await;
        let declared: Vec<_> = s
            .row(s.configured)
            .unwrap()
            .variables
            .iter()
            .map(|v| (v.name.as_str(), v.scope, v.secret, v.description.as_deref()))
            .collect();
        assert_eq!(
            declared,
            [
                ("TENANT", VarScope::User, true, Some("tenant id")),
                ("REGION", VarScope::Global, false, None)
            ]
        );
        assert!(s.row(s.plain).unwrap().variables.is_empty());
        s.env.close().await;
    })
    .await;
}

#[tokio::test]
async fn snapshot_isolates_a_server_whose_variables_do_not_decode() {
    bounded(async {
        let s = SecretsSnapshot::load("mcp_server_variables_bad").await;
        assert!(s.row(s.malformed).is_none());
        assert!(s.row(s.plain).is_some());
        s.env.close().await;
    })
    .await;
}

#[tokio::test]
async fn snapshot_carries_the_caller_credential_override_flag() {
    bounded(async {
        let s = SecretsSnapshot::load("mcp_server_override").await;
        assert!(
            s.row(s.configured)
                .unwrap()
                .allow_caller_credential_override
        );
        assert!(!s.row(s.plain).unwrap().allow_caller_credential_override);
        s.env.close().await;
    })
    .await;
}

fn tool_usage(org: OrgId, team: TeamId, cost: Money, resource: ResourceRef) -> UsageEvent {
    UsageEvent {
        event_id: EventId::new(Ulid::new()),
        operation_id: OperationId::new(Ulid::new()),
        request_id: RequestId::from_ulid(Ulid::new()),
        attempt_index: 0,
        part_index: 0,
        slot: Slot::PRIMARY,
        role: OperationRole::Primary,
        origin: UsageOrigin::User,
        parent_operation_id: None,
        parent_request_id: None,
        org,
        team,
        project: None,
        key: None,
        user: None,
        end_user: None,
        tags: Vec::new(),
        resource,
        charge: ChargePolicy::Billable,
        settlement_basis: Some(SettlementBasis::ProvenZero),
        price_version: PriceVersion {
            catalog: CatalogVersionId::new(Ulid::new()),
            overrides: OverridesRevision(0),
        },
        cost,
        price_missing: false,
        status: UsageEventStatus::Settled,
        detail: UsageDetail::Tool {
            mcp_server: McpServerId::new(Ulid::new()),
            tool: McpToolId::new(Ulid::new()),
            calls: 1,
        },
        session_id: None,
        credential_source: None,
        event_at: Timestamp::now(),
        trace: None,
        timeline: None,
        error: None,
        adjusts_event_id: None,
        agent_actor_id: None,
        agent_target_id: None,
        agent_billing_id: None,
        controls: None,
        imported: false,
    }
}

#[tokio::test]
async fn unpriced_tool_usage_goes_to_the_outbox_once_and_priced_usage_is_refused() {
    bounded(async {
        let e = env("mcp_tool_usage_outbox").await;
        let org = e.org("a").await;
        let team = e.team(org, "t").await;
        let outbox = McpUsageOutbox::new(&e.pools);
        let tool = ResourceRef::McpTool(McpToolId::new(Ulid::new()));
        let event = tool_usage(org, team, Money::ZERO, tool);
        outbox.emit(&event).await.unwrap();
        outbox.emit(&event).await.unwrap();
        let rows = sqlx::query!(
            "SELECT kind, org_id, team_id, metadata FROM event_outbox WHERE event_id = $1",
            to_uuid(event.event_id.ulid())
        )
        .fetch_all(&e.pool)
        .await
        .unwrap();
        assert_eq!(rows.len(), 1, "the same event is written once");
        assert_eq!(rows[0].kind, "usage");
        assert_eq!(rows[0].org_id, Some(to_uuid(org.ulid())));
        assert_eq!(rows[0].team_id, Some(to_uuid(team.ulid())));
        let stored: UsageEvent = serde_json::from_value(rows[0].metadata.clone()).unwrap();
        assert_eq!(stored, event);

        let priced = tool_usage(org, team, Money::new(Decimal::new(25, 2)), tool);
        let model = tool_usage(
            org,
            team,
            Money::ZERO,
            ResourceRef::ModelGroup(ModelGroupId::new(Ulid::new())),
        );
        for refused in [priced, model] {
            assert_eq!(
                outbox.emit(&refused).await.unwrap_err(),
                ToolUsageError::NotAFreeToolEvent
            );
            let written = sqlx::query_scalar!(
                r#"SELECT count(*) AS "n!" FROM event_outbox WHERE event_id = $1"#,
                to_uuid(refused.event_id.ulid())
            )
            .fetch_one(&e.pool)
            .await
            .unwrap();
            assert_eq!(written, 0);
        }
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn tool_id_is_the_first_recorded_identity_of_the_tool_on_its_own_server() {
    bounded(async {
        let e = env("mcp_tool_id").await;
        let (one, two) = (e.server(None, "one").await, e.server(None, "two").await);
        let identity = |name: &str| ToolIdentity {
            id: McpToolId::new(Ulid::new()),
            name: name.to_owned(),
            description_hash: "h".to_owned(),
        };
        let first = identity("echo");
        e.repo
            .record_tools(one, &[first.clone(), identity("other")])
            .await
            .unwrap();
        e.repo.record_tools(one, &[identity("echo")]).await.unwrap();
        assert_eq!(e.repo.tool_id(one, "echo").await.unwrap(), Some(first.id));
        assert_eq!(e.repo.tool_id(two, "echo").await.unwrap(), None);
        assert_eq!(e.repo.tool_id(one, "missing").await.unwrap(), None);
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn snapshot_carries_the_variables_credential_and_isolates_a_variable_that_names_a_secret() {
    bounded(async {
        let s = SecretsSnapshot::load("mcp_server_variables_credential").await;
        assert_eq!(
            s.row(s.bound).unwrap().variables_credential_id,
            Some(s.variables_credential)
        );
        assert_eq!(s.row(s.configured).unwrap().variables_credential_id, None);
        assert!(
            s.row(s.named_secret).is_none(),
            "a variable declaration holds no secret reference: the values live in the credential"
        );
        assert!(s.row(s.plain).is_some());
        s.env.close().await;
    })
    .await;
}

/// Gives a server `client_credentials` auth with the method, and links it a client of the method
/// when `client` is set; a `private_key_jwt` client gets an `oauth_private_key` credential.
async fn client_credentials_server(
    e: &Env,
    name: &str,
    method: &str,
    client: Option<&str>,
) -> (McpServerId, Option<CredentialId>) {
    let server = e.server(None, name).await;
    sqlx::query!(
        "UPDATE mcp_servers SET auth = $2::jsonb WHERE id = $1",
        to_uuid(server.ulid()),
        serde_json::json!({
            "kind": "oauth2_client_credentials",
            "token_url": "https://idp.example.com/token",
            "scopes": [],
            "audience": null,
            "resource": null,
            "token_endpoint_auth": method
        })
    )
    .execute(&e.pool)
    .await
    .unwrap();
    let Some(client_method) = client else {
        return (server, None);
    };
    let key = (client_method == "private_key_jwt").then(|| CredentialId::new(Ulid::new()));
    if let Some(key) = key {
        sqlx::query!(
            "INSERT INTO credentials (id, name, credential_kind, ciphertext, wrapped_dek, kek_id)
             VALUES ($1, $2, 'oauth_private_key', '\\x00', '\\x00', 'kek-1')",
            to_uuid(key.ulid()),
            format!("{name} client key")
        )
        .execute(&e.pool)
        .await
        .unwrap();
    }
    let client_id = Ulid::new();
    sqlx::query!(
        "INSERT INTO mcp_oauth_clients
           (id, server_id, issuer, client_id, credential_id, token_endpoint_auth_method)
         VALUES ($1, $2, $3, $4, $5, $6)",
        to_uuid(client_id),
        to_uuid(server.ulid()),
        "https://idp.example.com/token",
        format!("{name}-client"),
        key.map(|k| to_uuid(k.ulid())),
        client_method
    )
    .execute(&e.pool)
    .await
    .unwrap();
    sqlx::query!(
        "UPDATE mcp_servers SET oauth_client_id = $2 WHERE id = $1",
        to_uuid(server.ulid()),
        to_uuid(client_id)
    )
    .execute(&e.pool)
    .await
    .unwrap();
    (server, key)
}

#[tokio::test]
async fn snapshot_carries_the_linked_client_and_isolates_a_server_without_one_of_its_method() {
    bounded(async {
        let e = env("mcp_server_linked_client").await;
        let (signed, key) =
            client_credentials_server(&e, "signed", "private_key_jwt", Some("private_key_jwt"))
                .await;
        let (public, _) = client_credentials_server(&e, "public", "none", Some("none")).await;
        let (unlinked, _) =
            client_credentials_server(&e, "unlinked", "private_key_jwt", None).await;
        let (mismatched, _) =
            client_credentials_server(&e, "mismatched", "private_key_jwt", Some("none")).await;
        let (secret, _) =
            client_credentials_server(&e, "secret", "client_secret_basic", None).await;
        let snapshot = e.source.load_full().await.unwrap();
        let row = |id: McpServerId| snapshot.global.mcp.servers.iter().find(|s| s.id == id);

        assert_eq!(
            row(signed).unwrap().oauth_client,
            Some(LinkedOAuthClient {
                client_id: "signed-client".to_owned(),
                auth_method: ClientAuthMethod::PrivateKeyJwt,
                credential_id: key,
            })
        );
        assert_eq!(
            row(public).unwrap().oauth_client,
            Some(LinkedOAuthClient {
                client_id: "public-client".to_owned(),
                auth_method: ClientAuthMethod::None,
                credential_id: None,
            })
        );
        assert_eq!(row(secret).unwrap().oauth_client, None);
        for id in [unlinked, mismatched] {
            assert!(
                row(id).is_none(),
                "a server whose auth needs a linked client of its method stays unavailable"
            );
        }
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_stale_kek_while_sealing_a_user_credential_is_stale_kek_and_stores_nothing() {
    bounded(async {
        let e = env("mcp_cred_stale_kek").await;
        let org = e.org("acme").await;
        let (user, server) = (
            e.user("u@example.test").await,
            e.server(None, "files").await,
        );
        // This instance believes k2 is the active KEK while the database still has k1: the
        // organization key it must create is not the one the database accepts.
        let behind = PgUpstreamCredentials::new(
            &e.pools,
            sealer(&e.pools, ring(&[(&k2(), &e.material2)]), &k2()).await,
        );
        assert_eq!(
            behind
                .put(&cred(user, org, server, API_KEY, "never-stored"), &audit())
                .await,
            Err(UserCredentialError::StaleKek)
        );
        let stored = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM mcp_user_credentials"#)
            .fetch_one(&e.pool)
            .await
            .unwrap();
        assert_eq!(stored, 0);
        e.close().await;
    })
    .await;
}
