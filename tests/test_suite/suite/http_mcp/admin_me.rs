//! Per-user MCP credentials and variables, other users' credentials, settings sections, the
//! built-in catalogs and the public registry (plan P7 Task 32). The real use cases and routes run
//! over in-memory stores; the public listing query runs over real PostgreSQL.

use std::collections::{BTreeMap, HashMap};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::ConnectInfo;
use http::{Request, StatusCode};
use http_body_util::BodyExt;
use jiff::Timestamp;
use litellm_api_http::admin::mcp_me;
use litellm_api_http::admin::mcp_settings;
use litellm_api_http::client_ip::TrustedProxies;
use litellm_api_http::mcp::public::{IpLimiter, PublicRateLimit, router as public_router};
use litellm_api_http::session::{CookieConfig, PublicEdge};
use litellm_app::UlidGen;
use litellm_app::mcp::credentials::{CredentialConfig, SetupLinks, UserCredentialService};
use litellm_app::mcp::embedded_catalog::EmbeddedCatalogs;
use litellm_app::mcp::me::CredentialAdminService;
use litellm_app::mcp::public_registry::{PublicCatalogSwitch, PublicRegistryService};
use litellm_app::mcp::settings::SettingsService;
use litellm_domain::authz::{Role, RoleGrant, RoleScope};
use litellm_domain::ids::{GrantId, McpServerId, OrgId, TeamId, UserId};
use litellm_domain::mcp::auth::{DcrMode, DiscoveryMode, StaticScheme, UpstreamAuth};
use litellm_domain::mcp::exposure::{
    AllowedClient, ClientAllowlist, ClientAllowlistOverride, ToolSearchOverride, ToolSearchSettings,
};
use litellm_domain::mcp::filter::ServerFilter;
use litellm_domain::mcp::semantic::SettingsInvalid;
use litellm_domain::mcp::server::{
    ApprovalStatus, McpServerDef, NetworkExposure, ProtocolPin, UpstreamTransport, Visibility,
};
use litellm_domain::mcp::variable::{McpVariable, Resolved, VarScope};
use litellm_infra_postgres::mcp_directory::PgMcpDirectory;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::config::{Grantee, McpServerRow};
use litellm_ports::mcp::{
    CredentialInvalidation, CredentialInvalidationError, CredentialUser, CredentialUsers,
    DirectoryError, McpServerRepo, McpSettingsRepo, McpSettingsRepoError, NewUserCredential,
    PublicServer, PublicServers, PutOutcome, ServerRepoError, StoredMcpSettings,
    StoredUserCredential, StoredUserVariables, UpstreamCredentialStore, UserCredentialError,
    UserCredentialKind, UserCredentialMeta, UserOAuth, UserOAuthError, UserRoles,
    UserVariableStore,
};
use litellm_ports::mcp_catalog::{CatalogRepoError, GrantAdminRepo, GrantResource, GrantRow};
use litellm_ports::tenancy::AuditEntry;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tower::ServiceExt;
use ulid::Ulid;
use url::Url;

use super::admin::MasterOnly;

type CredKey = (UserId, McpServerId, &'static str);

#[derive(Clone, Default)]
struct Creds(
    Arc<Mutex<HashMap<CredKey, (StoredUserCredential, Timestamp)>>>,
    Arc<Mutex<Vec<AuditEntry>>>,
);

impl Creds {
    fn seed(&self, user: UserId, org: OrgId, server: McpServerId, kind: UserCredentialKind) {
        let credential = StoredUserCredential {
            user,
            org,
            server,
            kind,
            secret: SecretValue::new("seeded-secret-value-31337"),
            expires_at: None,
            scopes: vec!["read".to_owned()],
            issuer: None,
            subject: None,
            binding_proof: None,
            version: 1,
        };
        self.0
            .lock()
            .unwrap()
            .insert((user, server, kind.name()), (credential, Timestamp::now()));
    }

    fn audits(&self) -> Vec<AuditEntry> {
        self.1.lock().unwrap().clone()
    }

    fn holds(&self, user: UserId, server: McpServerId, kind: UserCredentialKind) -> bool {
        self.0
            .lock()
            .unwrap()
            .contains_key(&(user, server, kind.name()))
    }
}

impl UpstreamCredentialStore for Creds {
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
            .map(|(credential, _)| credential.clone()))
    }

    async fn put(
        &self,
        credential: &NewUserCredential,
        audit: &AuditEntry,
    ) -> Result<u64, UserCredentialError> {
        self.1.lock().unwrap().push(audit.clone());
        let stored = StoredUserCredential {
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
            version: 1,
        };
        self.0.lock().unwrap().insert(
            (credential.user, credential.server, credential.kind.name()),
            (stored, Timestamp::now()),
        );
        Ok(1)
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
        audit: &AuditEntry,
    ) -> Result<bool, UserCredentialError> {
        let removed = self
            .0
            .lock()
            .unwrap()
            .remove(&(user, server, kind.name()))
            .is_some();
        if removed {
            self.1.lock().unwrap().push(audit.clone());
        }
        Ok(removed)
    }

    async fn list_for_server(
        &self,
        server: McpServerId,
    ) -> Result<Vec<UserCredentialMeta>, UserCredentialError> {
        Ok(self
            .0
            .lock()
            .unwrap()
            .values()
            .filter(|(credential, _)| credential.server == server)
            .map(|(credential, updated_at)| UserCredentialMeta {
                user: credential.user,
                org: credential.org,
                kind: credential.kind,
                expires_at: credential.expires_at,
                scopes: credential.scopes.clone(),
                version: credential.version,
                updated_at: *updated_at,
            })
            .collect())
    }

    async fn delete_for_org(&self, _: OrgId) -> Result<u64, UserCredentialError> {
        Ok(0)
    }
}

#[derive(Clone, Default)]
struct Vars(Arc<Mutex<HashMap<(UserId, McpServerId), StoredUserVariables>>>);

impl UserVariableStore for Vars {
    async fn get(
        &self,
        user: UserId,
        server: McpServerId,
    ) -> Result<Option<StoredUserVariables>, UserCredentialError> {
        Ok(self.0.lock().unwrap().get(&(user, server)).cloned())
    }

    async fn put(
        &self,
        user: UserId,
        _: OrgId,
        server: McpServerId,
        values: &Resolved,
        _: &AuditEntry,
    ) -> Result<u64, UserCredentialError> {
        self.0.lock().unwrap().insert(
            (user, server),
            StoredUserVariables {
                values: values.clone(),
                version: 1,
            },
        );
        Ok(1)
    }

    async fn delete(
        &self,
        user: UserId,
        server: McpServerId,
        _: &AuditEntry,
    ) -> Result<bool, UserCredentialError> {
        Ok(self.0.lock().unwrap().remove(&(user, server)).is_some())
    }
}

#[derive(Clone, Default)]
struct Bus(Arc<Mutex<Vec<(UserId, McpServerId)>>>);

impl CredentialInvalidation for Bus {
    async fn invalidate(
        &self,
        user: UserId,
        server: McpServerId,
    ) -> Result<(), CredentialInvalidationError> {
        self.0.lock().unwrap().push((user, server));
        Ok(())
    }
}

#[derive(Clone)]
struct NoOAuth;

impl UserOAuth for NoOAuth {
    async fn token(
        &self,
        _: &CredentialUser,
        _: McpServerId,
    ) -> Result<SecretValue, UserOAuthError> {
        Err(UserOAuthError::ReauthorizationRequired)
    }
}

#[derive(Clone)]
struct Users(Arc<HashMap<UserId, CredentialUser>>);

impl CredentialUsers for Users {
    async fn resolve(&self, user: UserId) -> Result<Option<CredentialUser>, UserCredentialError> {
        Ok(self.0.get(&user).cloned())
    }
}

type RoleRows = HashMap<UserId, Vec<(RoleGrant, Option<OrgId>)>>;

#[derive(Clone)]
struct Roles(Arc<RoleRows>);

impl UserRoles for Roles {
    async fn held(
        &self,
        users: &[UserId],
    ) -> Result<BTreeMap<UserId, Vec<(RoleGrant, Option<OrgId>)>>, DirectoryError> {
        Ok(users
            .iter()
            .filter_map(|user| Some((*user, self.0.get(user)?.clone())))
            .collect())
    }
}

#[derive(Clone)]
struct Servers(Arc<Vec<McpServerRow>>);

impl McpServerRepo for Servers {
    async fn get(&self, id: McpServerId) -> Result<Option<McpServerRow>, ServerRepoError> {
        Ok(self.0.iter().find(|row| row.id == id).cloned())
    }

    async fn list(&self, owner: Option<OrgId>) -> Result<Vec<McpServerRow>, ServerRepoError> {
        Ok(self
            .0
            .iter()
            .filter(|row| row.def.owner_org == owner)
            .cloned()
            .collect())
    }

    async fn list_visible(
        &self,
        reach: &litellm_ports::platform::AdminReach,
        org: Option<OrgId>,
    ) -> Result<Vec<McpServerRow>, ServerRepoError> {
        let reached = |owner: Option<OrgId>| match reach {
            litellm_ports::platform::AdminReach::All => true,
            litellm_ports::platform::AdminReach::Orgs(orgs) => {
                owner.is_some_and(|owner| orgs.contains(&owner))
            }
        };
        Ok(self
            .0
            .iter()
            .filter(|row| reached(row.def.owner_org))
            .filter(|row| org.is_none_or(|org| row.def.owner_org == Some(org)))
            .cloned()
            .collect())
    }

    async fn credential(
        &self,
        _: litellm_domain::ids::CredentialId,
    ) -> Result<Option<litellm_ports::mcp::ReferencedCredential>, ServerRepoError> {
        Ok(None)
    }

    async fn team_org(
        &self,
        _: litellm_domain::ids::TeamId,
    ) -> Result<Option<OrgId>, ServerRepoError> {
        Ok(None)
    }

    async fn create(
        &self,
        _: &AuditEntry,
        _: McpServerId,
        _: &McpServerDef,
        _: litellm_domain::money::Money,
        _: &litellm_ports::mcp::ServerCredentialRefs,
        _: UserId,
        _: Option<&litellm_ports::mcp_server_ops::PromotedOAuthClient>,
        _: Option<&litellm_ports::idempotency::IdempotencyKey>,
    ) -> Result<McpServerId, ServerRepoError> {
        Err(ServerRepoError::Db("not used by these tests".to_owned()))
    }

    async fn update(
        &self,
        _: &AuditEntry,
        _: McpServerId,
        _: &McpServerDef,
        _: Option<litellm_domain::money::Money>,
        _: &litellm_ports::mcp::ServerCredentialRefs,
        _: &litellm_ports::config::ServerSettings,
        _: u64,
        _: UserId,
    ) -> Result<McpServerRow, ServerRepoError> {
        Err(ServerRepoError::Db("not used by these tests".to_owned()))
    }

    async fn delete(&self, _: &AuditEntry, _: McpServerId) -> Result<(), ServerRepoError> {
        Err(ServerRepoError::Db("not used by these tests".to_owned()))
    }

    async fn review(
        &self,
        _: &AuditEntry,
        _: McpServerId,
        _: UserId,
        _: bool,
        _: Option<&str>,
    ) -> Result<McpServerRow, ServerRepoError> {
        Err(ServerRepoError::Db("not used by these tests".to_owned()))
    }
}

fn server_row(name: &str, tweak: impl FnOnce(&mut McpServerRow)) -> McpServerRow {
    let mut row = McpServerRow {
        id: McpServerId::new(Ulid::new()),
        def: McpServerDef {
            owner_org: None,
            name: name.to_owned(),
            alias: None,
            short_prefix: None,
            transport: UpstreamTransport::Http,
            url: Some(Url::parse("https://upstream.internal.example/rpc").unwrap()),
            protocol: ProtocolPin::Auto,
            stdio_spec: None,
            openapi_spec: None,
            auth: UpstreamAuth::None,
            static_headers: BTreeMap::new(),
            forward_headers: Vec::new(),
            visibility: Visibility::AllKeys,
            network_exposure: NetworkExposure::Public,
            approval_status: ApprovalStatus::Active,
        },
        credential_id: None,
        variables_credential_id: None,
        oauth_client: None,
        variables: Vec::new(),
        allow_caller_credential_override: false,
        filter: ServerFilter::default(),
        prompts_enabled: true,
        resources_enabled: true,
        timeout: Duration::from_secs(5),
        rpm: None,
        max_concurrent_requests: None,
        features: Default::default(),
        version: 1,
        default_price: Some(litellm_domain::money::Money::ZERO),
    };
    tweak(&mut row);
    row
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

fn member(org: OrgId) -> (RoleGrant, Option<OrgId>) {
    (
        RoleGrant {
            role: Role::Member,
            scope: RoleScope::Org(org),
        },
        Some(org),
    )
}

fn edge(trusted: &[&str]) -> (TrustedProxies, PublicEdge) {
    let proxies = TrustedProxies {
        cidrs: trusted.iter().map(|c| c.parse().unwrap()).collect(),
        xff_hops: 1,
    };
    let edge = PublicEdge {
        trusted_proxies: proxies.clone(),
        cookies: CookieConfig {
            secure: false,
            domain: None,
        },
    };
    (proxies, edge)
}

async fn send(
    app: &Router,
    method: &str,
    path: &str,
    actor: &str,
    user: Option<UserId>,
    extra: &[(&str, String)],
    body: Option<Value>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder()
        .method(method)
        .uri(path)
        .header("host", "gateway.test")
        .header("x-actor", actor);
    if let Some(user) = user {
        builder = builder.header("x-user", user.to_string());
    }
    for (name, value) in extra {
        builder = builder.header(*name, value);
    }
    let body = match body {
        Some(body) => {
            builder = builder.header("content-type", "application/json");
            Body::from(body.to_string())
        }
        None => Body::empty(),
    };
    let mut request = builder.body(body).unwrap();
    request
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from(([10, 0, 0, 1], 50_000))));
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

#[derive(Clone)]
struct Grants(Arc<Vec<GrantRow>>);

impl GrantAdminRepo for Grants {
    async fn resource_owner(
        &self,
        _: GrantResource,
    ) -> Result<Option<Option<OrgId>>, CatalogRepoError> {
        Ok(None)
    }

    async fn grantee_org(&self, _: Grantee) -> Result<Option<OrgId>, CatalogRepoError> {
        Ok(None)
    }

    async fn get(&self, id: GrantId) -> Result<Option<GrantRow>, CatalogRepoError> {
        Ok(self.0.iter().find(|grant| grant.id == id).copied())
    }

    async fn list(
        &self,
        reach: &litellm_ports::platform::AdminReach,
        resource: Option<GrantResource>,
        grantee_org: Option<OrgId>,
    ) -> Result<Vec<GrantRow>, CatalogRepoError> {
        let reached = |grant: &GrantRow| match reach {
            litellm_ports::platform::AdminReach::All => true,
            litellm_ports::platform::AdminReach::Orgs(orgs) => {
                orgs.contains(&grant.grantee_org)
                    || grant.resource_owner.is_some_and(|owner| orgs.contains(&owner))
            }
        };
        Ok(self
            .0
            .iter()
            .filter(|grant| reached(grant))
            .filter(|grant| resource.is_none_or(|wanted| grant.resource == wanted))
            .filter(|grant| grantee_org.is_none_or(|org| grant.grantee_org == org))
            .copied()
            .collect())
    }

    async fn create(
        &self,
        _: &AuditEntry,
        _: GrantId,
        _: GrantResource,
        _: Grantee,
        _: UserId,
    ) -> Result<(), CatalogRepoError> {
        Err(CatalogRepoError::NotFound)
    }

    async fn delete(&self, _: &AuditEntry, _: GrantId) -> Result<(), CatalogRepoError> {
        Err(CatalogRepoError::NotFound)
    }
}

struct Rig {
    me: Router,
    granted: McpServerId,
    ungranted: McpServerId,
    creds: Creds,
    vars: Vars,
    bus: Bus,
    org_a: OrgId,
    org_b: OrgId,
    alice: UserId,
    bob: UserId,
    carol: UserId,
    dave: UserId,
    byok: McpServerId,
    oauth: McpServerId,
    org_server: McpServerId,
    vars_server: McpServerId,
    pending: McpServerId,
}

fn rig() -> Rig {
    let (org_a, org_b) = (OrgId::new(Ulid::new()), OrgId::new(Ulid::new()));
    let [alice, bob, carol, dave] = [(); 4].map(|()| UserId::new(Ulid::new()));
    let home = |user, org| {
        (
            user,
            CredentialUser {
                id: user,
                org,
                email: None,
            },
        )
    };
    let users = Users(Arc::new(HashMap::from([
        home(alice, org_a),
        home(bob, org_a),
        home(carol, org_b),
        home(dave, org_a),
    ])));
    let roles = Roles(Arc::new(HashMap::from([
        (alice, vec![member(org_a)]),
        (bob, vec![member(org_a)]),
        (carol, vec![member(org_b)]),
        (dave, vec![member(org_a), member(org_b)]),
    ])));
    let byok_row = server_row("byok_server", |row| row.def.auth = byok());
    let oauth_row = server_row("oauth_server", |row| row.def.auth = auth_code());
    let org_row = server_row("org_server", |row| {
        row.def.auth = byok();
        row.def.owner_org = Some(org_a);
    });
    let vars_row = server_row("vars_server", |row| {
        row.variables = vec![McpVariable {
            name: "token_var".to_owned(),
            scope: VarScope::User,
            secret: true,
            description: Some("a token".to_owned()),
        }];
    });
    let pending_row = server_row("pending_server", |row| {
        row.def.auth = byok();
        row.def.approval_status = ApprovalStatus::PendingReview;
    });
    let granted_row = server_row("granted_server", |row| {
        row.def.visibility = Visibility::Granted;
    });
    let ungranted_row = server_row("ungranted_server", |row| {
        row.def.visibility = Visibility::Granted;
    });
    let ids = (
        byok_row.id,
        oauth_row.id,
        org_row.id,
        vars_row.id,
        pending_row.id,
    );
    let (granted, ungranted) = (granted_row.id, ungranted_row.id);
    let grants = Grants(Arc::new(vec![GrantRow {
        id: GrantId::new(Ulid::new()),
        resource: GrantResource::Server(granted),
        grantee: Grantee::Org(org_a),
        grantee_org: org_a,
        resource_owner: None,
    }]));
    let servers = Servers(Arc::new(vec![
        byok_row,
        oauth_row,
        org_row,
        vars_row,
        pending_row,
        granted_row,
        ungranted_row,
    ]));
    let (creds, vars, bus) = (Creds::default(), Vars::default(), Bus::default());
    let service = Arc::new(UserCredentialService::new(
        creds.clone(),
        vars.clone(),
        NoOAuth,
        bus.clone(),
        SetupLinks::new(Url::parse("https://gw.example.test/").unwrap()).unwrap(),
        CredentialConfig {
            variable_ttl: Duration::from_secs(300),
            variable_capacity: 100,
        },
    ));
    let (proxies, edge) = edge(&[]);
    let me = mcp_me::router(
        MasterOnly(proxies),
        Arc::new(CredentialAdminService::new(
            service,
            creds.clone(),
            users,
            roles,
            servers,
            grants,
            UlidGen,
        )),
        edge,
    );
    Rig {
        me,
        granted,
        ungranted,
        creds,
        vars,
        bus,
        org_a,
        org_b,
        alice,
        bob,
        carol,
        dave,
        byok: ids.0,
        oauth: ids.1,
        org_server: ids.2,
        vars_server: ids.3,
        pending: ids.4,
    }
}

impl Rig {
    fn actor_of(&self, user: UserId) -> String {
        let org = if user == self.carol {
            self.org_b
        } else {
            self.org_a
        };
        format!("member:{org}")
    }

    async fn as_user(
        &self,
        user: UserId,
        method: &str,
        path: &str,
        body: Option<Value>,
    ) -> (StatusCode, Value) {
        send(
            &self.me,
            method,
            path,
            &self.actor_of(user),
            Some(user),
            &[],
            body,
        )
        .await
    }

    async fn as_admin(&self, actor: &str, method: &str, path: &str) -> (StatusCode, Value) {
        send(
            &self.me,
            method,
            path,
            actor,
            Some(UserId::new(Ulid::new())),
            &[],
            None,
        )
        .await
    }
}

fn visible_ids(body: &Value) -> Vec<String> {
    body["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["server_id"].as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test]
async fn me_servers_lists_only_the_servers_visible_to_the_user_without_credentials() {
    let r = rig();
    let key = "sk-live-ALICE-VISIBLE-5150";
    let (status, _) = r
        .as_user(
            r.alice,
            "PUT",
            &format!("/admin/v1/me/mcp-servers/{}/credential", r.byok),
            Some(json!({"key": key})),
        )
        .await;
    assert_eq!(status, StatusCode::NO_CONTENT);

    let (status, body) = r
        .as_user(r.alice, "GET", "/admin/v1/me/mcp-servers", None)
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(!body.to_string().contains(key), "{body}");
    let ids = visible_ids(&body);
    for expected in [r.byok, r.oauth, r.org_server, r.vars_server, r.granted] {
        assert!(ids.contains(&expected.to_string()), "{ids:?}");
    }
    // Pending review and a granted-only server without a grant are not visible.
    for hidden in [r.pending, r.ungranted] {
        assert!(!ids.contains(&hidden.to_string()), "{ids:?}");
    }
    let mine = body["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["server_id"] == r.byok.to_string())
        .unwrap();
    assert_eq!(mine["credential"]["kind"], "api_key");

    // A user of another organization sees neither the first organization's own server nor
    // the server granted to that organization.
    let (status, body) = r
        .as_user(r.carol, "GET", "/admin/v1/me/mcp-servers", None)
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let ids = visible_ids(&body);
    for hidden in [r.org_server, r.granted, r.ungranted, r.pending] {
        assert!(!ids.contains(&hidden.to_string()), "{ids:?}");
    }
    assert!(ids.contains(&r.byok.to_string()), "{ids:?}");
}

fn server_ids(body: &Value, field: &str) -> Vec<String> {
    body["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item[field].as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test]
async fn me_mcp_credentials_omits_global_servers_not_granted_to_the_user() {
    let r = rig();
    let (status, body) = r
        .as_user(r.alice, "GET", "/admin/v1/me/mcp-credentials", None)
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let ids = server_ids(&body, "server_id");
    assert!(
        !ids.contains(&r.ungranted.to_string()),
        "a granted-only global server without a grant is not listed: {ids:?}"
    );
    let (status, _) = r
        .as_user(
            r.alice,
            "PUT",
            &format!("/admin/v1/me/mcp-servers/{}/credential", r.ungranted),
            Some(json!({"key": "k"})),
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "and is as absent on write");
}

#[tokio::test]
async fn me_mcp_variable_status_lists_only_reachable_servers() {
    let r = rig();
    let (status, body) = r
        .as_user(r.carol, "GET", "/admin/v1/me/mcp-variables/status", None)
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let ids = server_ids(&body, "server_id");
    for hidden in [r.org_server, r.granted, r.ungranted, r.pending] {
        assert!(!ids.contains(&hidden.to_string()), "{ids:?}");
    }
}

#[tokio::test]
async fn credential_writes_carry_their_own_audit_entry_and_no_secret() {
    let r = rig();
    let key = "sk-live-AUDITED-0451";
    let path = format!("/admin/v1/me/mcp-servers/{}/credential", r.byok);
    let (status, _) = r
        .as_user(r.alice, "PUT", &path, Some(json!({"key": key})))
        .await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (status, _) = r.as_user(r.alice, "DELETE", &path, None).await;
    assert_eq!(status, StatusCode::NO_CONTENT);

    // One entry for the write and one for the removed key; the OAuth kind held no row.
    let audits = r.creds.audits();
    assert_eq!(audits.len(), 2, "{audits:?}");
    assert_ne!(
        audits[0].id, audits[1].id,
        "each write is its own audit row"
    );
    assert!(
        audits
            .iter()
            .all(|entry| !format!("{entry:?}").contains(key)),
        "{audits:?}"
    );
}

#[tokio::test]
async fn me_credentials_never_return_plaintext() {
    let r = rig();
    let key = "sk-live-ALICE-SECRET-4711";
    let (status, _) = r
        .as_user(
            r.alice,
            "PUT",
            &format!("/admin/v1/me/mcp-servers/{}/credential", r.byok),
            Some(json!({"key": key})),
        )
        .await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (status, body) = r
        .as_user(r.alice, "GET", "/admin/v1/me/mcp-credentials", None)
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(!body.to_string().contains(key), "{body}");
    let items = body["items"].as_array().unwrap();
    let mine = items
        .iter()
        .find(|item| item["server_id"] == r.byok.to_string())
        .unwrap();
    assert_eq!(mine["auth"], "byok");
    assert_eq!(mine["credential"]["kind"], "api_key");
    // The pending server and the servers that take no per-user credential are not listed.
    assert!(
        items
            .iter()
            .all(|item| item["server_id"] != r.pending.to_string())
    );
    // Another user sees none of it.
    let (_, other) = r
        .as_user(r.bob, "GET", "/admin/v1/me/mcp-credentials", None)
        .await;
    let theirs = other["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["server_id"] == r.byok.to_string())
        .unwrap();
    assert!(theirs["credential"].is_null(), "{other}");

    let value = "VAR-SECRET-9001";
    let vars_path = format!("/admin/v1/me/mcp-servers/{}/variables", r.vars_server);
    let (status, _) = r
        .as_user(
            r.alice,
            "PUT",
            &vars_path,
            Some(json!({"values": {"token_var": value}})),
        )
        .await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (_, mine) = r.as_user(r.alice, "GET", &vars_path, None).await;
    assert!(!mine.to_string().contains(value), "{mine}");
    assert_eq!(mine["items"][0]["name"], "token_var");
    assert_eq!(mine["items"][0]["set"], true);
    let (_, theirs) = r.as_user(r.bob, "GET", &vars_path, None).await;
    assert_eq!(theirs["items"][0]["set"], false);
    let (status, body) = r
        .as_user(r.alice, "GET", "/admin/v1/me/mcp-variables/status", None)
        .await;
    assert_eq!(status, StatusCode::OK);
    assert!(body["items"].as_array().unwrap().is_empty(), "{body}");
    let (_, body) = r
        .as_user(r.bob, "GET", "/admin/v1/me/mcp-variables/status", None)
        .await;
    assert_eq!(body["items"][0]["missing"], json!(["token_var"]));
}

#[tokio::test]
async fn me_routes_refuse_servers_the_user_cannot_see_and_wrong_auth_kinds() {
    let r = rig();
    let key_path = |id: McpServerId| format!("/admin/v1/me/mcp-servers/{id}/credential");
    // A server of another organization and one still under review are as absent as a missing one.
    let (status, _) = r
        .as_user(
            r.carol,
            "PUT",
            &key_path(r.org_server),
            Some(json!({"key": "k"})),
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = r
        .as_user(
            r.alice,
            "PUT",
            &key_path(r.pending),
            Some(json!({"key": "k"})),
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    // A key for a server that does not take one, an empty key, an undeclared variable.
    let (status, body) = r
        .as_user(
            r.alice,
            "PUT",
            &key_path(r.oauth),
            Some(json!({"key": "k"})),
        )
        .await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(body["error"]["code"], "not_byok");
    let (status, _) = r
        .as_user(r.alice, "PUT", &key_path(r.byok), Some(json!({"key": ""})))
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, body) = r
        .as_user(
            r.alice,
            "PUT",
            &format!("/admin/v1/me/mcp-servers/{}/variables", r.vars_server),
            Some(json!({"values": {"other": "x"}})),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["code"], "undeclared_variable");
    // The authorization status of a server that is not authorized with a code.
    let (status, _) = r
        .as_user(
            r.alice,
            "GET",
            &format!(
                "/admin/v1/me/mcp-servers/{}/oauth-credential/status",
                r.byok
            ),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::CONFLICT);
    let (status, body) = r
        .as_user(
            r.alice,
            "GET",
            &format!(
                "/admin/v1/me/mcp-servers/{}/oauth-credential/status",
                r.oauth
            ),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["authorized"], false);
    // A caller that is no gateway user manages nothing.
    let (status, _) = r
        .as_admin("platform", "GET", "/admin/v1/me/mcp-credentials")
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn credential_write_evicts_caches_and_revokes_redis_token_cache() {
    let r = rig();
    let key_path = format!("/admin/v1/me/mcp-servers/{}/credential", r.byok);
    let vars_path = format!("/admin/v1/me/mcp-servers/{}/variables", r.vars_server);
    let set = |value: &str| Some(json!({"values": {"token_var": value}}));
    r.as_user(r.alice, "PUT", &key_path, Some(json!({"key": "k1"})))
        .await;
    r.as_user(r.alice, "PUT", &vars_path, set("v1")).await;
    assert_eq!(r.bus.0.lock().unwrap().len(), 2);
    // The variables read through the cache see the write that followed: an empty value unsets.
    let (_, body) = r.as_user(r.alice, "GET", &vars_path, None).await;
    assert_eq!(body["items"][0]["set"], true);
    r.as_user(r.alice, "PUT", &vars_path, set("")).await;
    let (_, body) = r.as_user(r.alice, "GET", &vars_path, None).await;
    assert_eq!(body["items"][0]["set"], false, "{body}");
    r.as_user(r.alice, "PUT", &vars_path, set("v2")).await;
    r.as_user(r.alice, "DELETE", &vars_path, None).await;
    let (_, body) = r.as_user(r.alice, "GET", &vars_path, None).await;
    assert_eq!(body["items"][0]["set"], false);
    let (status, _) = r.as_user(r.alice, "DELETE", &key_path, None).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    assert!(!r.creds.holds(r.alice, r.byok, UserCredentialKind::ApiKey));
    assert!(r.vars.0.lock().unwrap().is_empty());
    let published = r.bus.0.lock().unwrap().clone();
    // Key put, variables put, unset, put, delete, key delete: each one invalidated its own pair.
    assert_eq!(published.len(), 6);
    assert!(published.iter().all(|(user, _)| *user == r.alice));
    assert_eq!(published.iter().filter(|(_, s)| *s == r.byok).count(), 2);
    assert_eq!(
        published
            .iter()
            .filter(|(_, s)| *s == r.vars_server)
            .count(),
        4
    );
}

#[tokio::test]
async fn admin_revoke_other_users_credential_is_org_confined() {
    let r = rig();
    let org_a_admin = format!("org:{}", r.org_a);
    let path = |user: UserId| {
        format!(
            "/admin/v1/mcp-servers/{}/user-credentials/{user}",
            r.org_server
        )
    };
    for (user, org) in [(r.alice, r.org_a), (r.carol, r.org_b), (r.dave, r.org_a)] {
        r.creds
            .seed(user, org, r.org_server, UserCredentialKind::ApiKey);
    }
    // A user whose roles also lie in another organization is not the organization admin's to touch.
    let (status, _) = r.as_admin(&org_a_admin, "DELETE", &path(r.dave)).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert!(
        r.creds
            .holds(r.dave, r.org_server, UserCredentialKind::ApiKey)
    );
    // A credential row of another organization on this server is as absent as a missing one.
    let (status, _) = r.as_admin(&org_a_admin, "DELETE", &path(r.carol)).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert!(
        r.creds
            .holds(r.carol, r.org_server, UserCredentialKind::ApiKey)
    );
    // Another organization's admin and a member cannot revoke at all.
    let org_b_admin = format!("org:{}", r.org_b);
    let (status, _) = r.as_admin(&org_b_admin, "DELETE", &path(r.alice)).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _) = r
        .as_admin(&format!("member:{}", r.org_a), "DELETE", &path(r.alice))
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert!(
        r.creds
            .holds(r.alice, r.org_server, UserCredentialKind::ApiKey)
    );
    // The organization admin ends a credential of a user who belongs to the organization only.
    let (status, _) = r.as_admin(&org_a_admin, "DELETE", &path(r.alice)).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    assert!(
        !r.creds
            .holds(r.alice, r.org_server, UserCredentialKind::ApiKey)
    );
    assert_eq!(*r.bus.0.lock().unwrap(), vec![(r.alice, r.org_server)]);
    // A global server's credentials are the platform administrator's.
    r.creds
        .seed(r.alice, r.org_a, r.byok, UserCredentialKind::ApiKey);
    let global = format!(
        "/admin/v1/mcp-servers/{}/user-credentials/{}",
        r.byok, r.alice
    );
    let (status, _) = r.as_admin(&org_a_admin, "DELETE", &global).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _) = r.as_admin("platform", "DELETE", &global).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
}

#[tokio::test]
async fn user_credential_listing_is_metadata_only() {
    let r = rig();
    for (user, org) in [(r.alice, r.org_a), (r.dave, r.org_a), (r.carol, r.org_b)] {
        r.creds
            .seed(user, org, r.org_server, UserCredentialKind::ApiKey);
    }
    let path = format!("/admin/v1/mcp-servers/{}/user-credentials", r.org_server);
    let org_a_admin = format!("org:{}", r.org_a);
    let (status, body) = r.as_admin(&org_a_admin, "GET", &path).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    // Reads reach users who also hold roles elsewhere (dave), not the row of another organization
    // (carol) that sits on this organization's server.
    let items = body["items"].as_array().unwrap();
    let users: Vec<&str> = items
        .iter()
        .map(|i| i["user_id"].as_str().unwrap())
        .collect();
    assert_eq!(items.len(), 2, "{body}");
    assert!(
        users.contains(&r.alice.to_string().as_str())
            && users.contains(&r.dave.to_string().as_str())
    );
    assert_eq!(items[0]["kind"], "api_key");
    assert!(!body.to_string().contains("seeded-secret-value-31337"));
    // The row of another organization on this organization's server is absent for everyone, the
    // platform included (it is shown by neither list).
    let (_, all) = r.as_admin("platform", "GET", &path).await;
    assert_eq!(all["items"].as_array().unwrap().len(), 2);
    // The credentials of a global server are listed to the platform only; members never list.
    let global = format!("/admin/v1/mcp-servers/{}/user-credentials", r.byok);
    assert_eq!(
        r.as_admin(&org_a_admin, "GET", &global).await.0,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        r.as_admin(&format!("member:{}", r.org_a), "GET", &path)
            .await
            .0,
        StatusCode::FORBIDDEN
    );
}

// ---------------------------------------------------------------- settings sections

type StoredSettings = HashMap<Option<OrgId>, (Value, u64)>;

#[derive(Clone, Default)]
struct MemSettings(Arc<Mutex<StoredSettings>>);

impl McpSettingsRepo for MemSettings {
    async fn get(
        &self,
        owner: Option<OrgId>,
    ) -> Result<Option<StoredMcpSettings>, McpSettingsRepoError> {
        Ok(self
            .0
            .lock()
            .unwrap()
            .get(&owner)
            .map(|(value, version)| StoredMcpSettings {
                value: value.clone(),
                version: *version,
            }))
    }

    async fn put(
        &self,
        _: &AuditEntry,
        owner: Option<OrgId>,
        value: &Value,
        expected: Option<u64>,
    ) -> Result<StoredMcpSettings, McpSettingsRepoError> {
        let mut rows = self.0.lock().unwrap();
        let version = match (rows.get(&owner), expected) {
            (None, None) => 1,
            (Some((_, found)), Some(expected)) if *found == expected => found + 1,
            _ => return Err(McpSettingsRepoError::VersionConflict),
        };
        rows.insert(owner, (value.clone(), version));
        Ok(StoredMcpSettings {
            value: value.clone(),
            version,
        })
    }
}

fn settings_app() -> (Router, MemSettings) {
    let repo = MemSettings::default();
    let service = Arc::new(SettingsService::new(repo.clone(), UlidGen));
    let (proxies, edge) = edge(&[]);
    let app =
        mcp_settings::router(MasterOnly(proxies.clone()), service.clone(), edge.clone()).merge(
            mcp_settings::sections_router(MasterOnly(proxies), service, edge),
        );
    (app, repo)
}

async fn settings_call(
    app: &Router,
    method: &str,
    path: &str,
    actor: &str,
    version: Option<u64>,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let extra: Vec<(&str, String)> = version
        .map(|version| vec![("if-match", version.to_string())])
        .unwrap_or_default();
    send(
        app,
        method,
        path,
        actor,
        Some(UserId::new(Ulid::new())),
        &extra,
        body,
    )
    .await
}

#[tokio::test]
async fn settings_org_override_can_only_narrow() {
    let (app, _) = settings_app();
    let org = OrgId::new(Ulid::new());
    let platform_path = |section: &str| format!("/admin/v1/mcp-settings/{section}");
    let org_path = |section: &str| format!("/admin/v1/organizations/{org}/mcp-settings/{section}");
    // Tool search is off for the platform: an organization cannot turn it on.
    let (status, body) = settings_call(
        &app,
        "PUT",
        &org_path("tool-search"),
        "platform",
        None,
        Some(json!({"default_on": true})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let (status, _) = settings_call(
        &app,
        "PUT",
        &platform_path("tool-search"),
        "platform",
        None,
        Some(json!({"default_on": true})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = settings_call(
        &app,
        "PUT",
        &org_path("tool-search"),
        "platform",
        None,
        Some(json!({"default_on": false})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["effective"]["default_on"], false);
    // The client allowlist: an organization may shorten the platform list, never extend it.
    let list = json!({"enabled": true, "allowed": [
        {"alias": "Cursor", "value": "cursor"}, {"alias": "Claude", "value": "claude-ai"}]});
    let (status, _) = settings_call(
        &app,
        "PUT",
        &platform_path("client-allowlist"),
        "platform",
        Some(1),
        Some(list),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = settings_call(
        &app,
        "PUT",
        &org_path("client-allowlist"),
        "platform",
        None,
        Some(json!({"allowed": [{"alias": "Other", "value": "other"}]})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let (status, body) = settings_call(
        &app,
        "PUT",
        &org_path("client-allowlist"),
        "platform",
        Some(1),
        Some(json!({"allowed": [{"alias": "Cursor", "value": "cursor"}]})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["effective"]["allowed"].as_array().unwrap().len(), 1);
    // The public catalog switch is the platform's alone.
    let (status, _) = settings_call(
        &app,
        "PUT",
        &org_path("public-catalog"),
        "platform",
        None,
        Some(json!({"enabled": false})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    // Members change nothing; a malformed section is refused.
    let (status, _) = settings_call(
        &app,
        "PUT",
        &platform_path("public-catalog"),
        &format!("member:{org}"),
        None,
        Some(json!({"enabled": false})),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _) = settings_call(
        &app,
        "PUT",
        &platform_path("public-catalog"),
        "platform",
        None,
        Some(json!({"unknown": 1})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn settings_org_admin_writes_its_own_override_and_is_refused_the_platform_and_other_orgs() {
    let (app, _) = settings_app();
    let org = OrgId::new(Ulid::new());
    let other = OrgId::new(Ulid::new());
    let admin = format!("org:{org}");
    let platform_path = |section: &str| format!("/admin/v1/mcp-settings/{section}");
    let org_path = |org: OrgId, section: &str| {
        format!("/admin/v1/organizations/{org}/mcp-settings/{section}")
    };
    let (status, body) = settings_call(
        &app,
        "PUT",
        &org_path(org, "tool-search"),
        &admin,
        None,
        Some(json!({"default_on": false})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) =
        settings_call(&app, "GET", &org_path(org, "tool-search"), &admin, None, None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["value"]["default_on"], false);
    // The platform document, another organization's override and the platform-only public
    // catalog switch stay out of reach.
    for (method, path, payload) in [
        ("GET", platform_path("tool-search"), None),
        (
            "PUT",
            platform_path("tool-search"),
            Some(json!({"default_on": false})),
        ),
        ("GET", org_path(other, "tool-search"), None),
        (
            "PUT",
            org_path(other, "tool-search"),
            Some(json!({"default_on": false})),
        ),
    ] {
        let (status, _) = settings_call(&app, method, &path, &admin, None, payload).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{method} {path}");
    }
    let (status, _) = settings_call(
        &app,
        "PUT",
        &org_path(org, "public-catalog"),
        &admin,
        None,
        Some(json!({"enabled": false})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    // A team administrator of the organization writes no override.
    let (status, _) = settings_call(
        &app,
        "PUT",
        &org_path(org, "tool-search"),
        &format!("team-admin:{}", TeamId::new(Ulid::new())),
        None,
        Some(json!({"default_on": false})),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn settings_sections_share_one_document_and_one_version() {
    let (app, repo) = settings_app();
    let (status, body) = settings_call(
        &app,
        "PUT",
        "/admin/v1/mcp-settings/tool-search",
        "platform",
        None,
        Some(json!({"default_on": true})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["version"], 1);
    // The semantic filter write keeps the tool search section.
    let semantic = json!({"enabled": false, "embedding_model_group": null, "top_k": 10,
        "similarity_threshold": 0.3, "min_tools": 20});
    let (status, body) = settings_call(
        &app,
        "PUT",
        "/admin/v1/mcp-settings/semantic-filter",
        "platform",
        Some(1),
        Some(semantic),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["version"], 2);
    let stored = repo.0.lock().unwrap().get(&None).cloned().unwrap();
    assert_eq!(stored.0["tool_search"]["default_on"], true);
    assert!(stored.0["semantic_filter"].is_object());
    // A tool search write after a semantic one keeps the semantic section, and a stale version
    // loses.
    let (status, _) = settings_call(
        &app,
        "PUT",
        "/admin/v1/mcp-settings/tool-search",
        "platform",
        Some(1),
        Some(json!({"default_on": false})),
    )
    .await;
    assert_eq!(status, StatusCode::PRECONDITION_FAILED);
    let (status, _) = settings_call(
        &app,
        "PUT",
        "/admin/v1/mcp-settings/tool-search",
        "platform",
        Some(2),
        Some(json!({"default_on": false})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let stored = repo.0.lock().unwrap().get(&None).cloned().unwrap();
    assert!(stored.0["semantic_filter"].is_object());
    // The semantic filter reads back.
    let (status, body) = settings_call(
        &app,
        "GET",
        "/admin/v1/mcp-settings/semantic-filter",
        "platform",
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
}

#[tokio::test]
async fn effective_settings_clamp_an_override_to_the_platform_as_it_stands() {
    let repo = MemSettings::default();
    let org = OrgId::new(Ulid::new());
    repo.0.lock().unwrap().insert(
        None,
        (
            json!({"client_allowlist": {"enabled": true,
                "allowed": [{"alias": "Cursor", "value": "cursor"}]},
                "tool_search": {"default_on": false}}),
            1,
        ),
    );
    repo.0.lock().unwrap().insert(
        Some(org),
        (
            json!({"client_allowlist": {"allowed": [
                {"alias": "Cursor", "value": "cursor"}, {"alias": "Gone", "value": "gone"}]},
                "tool_search": {"default_on": true}}),
            1,
        ),
    );
    let service = SettingsService::new(repo, UlidGen);
    let list = service.effective_client_allowlist(org).await.unwrap();
    assert!(list.enabled);
    assert_eq!(list.allowed.len(), 1);
    assert_eq!(list.allowed[0].value, "cursor");
    assert!(!service.effective_tool_search(org).await.unwrap().default_on);
    // The bootstrap list is the platform list until a document sets one.
    let bootstrap = SettingsService::new(MemSettings::default(), UlidGen).with_bootstrap_allowlist(
        ClientAllowlist {
            enabled: false,
            allowed: vec![AllowedClient {
                alias: "Cursor".to_owned(),
                value: "cursor".to_owned(),
            }],
        },
    );
    assert!(
        bootstrap
            .effective_client_allowlist(org)
            .await
            .unwrap()
            .enabled
    );
    assert!(bootstrap.public_catalog_enabled().await);
}

#[test]
fn allowlist_override_cannot_switch_off_or_extend_an_enabled_platform_list() {
    let client = |alias: &str, value: &str| AllowedClient {
        alias: alias.to_owned(),
        value: value.to_owned(),
    };
    let platform = ClientAllowlist {
        enabled: true,
        allowed: vec![client("Cursor", "cursor"), client("Claude", "claude-ai")],
    };
    let off = ClientAllowlistOverride {
        enabled: Some(false),
        allowed: None,
    };
    assert_eq!(
        platform.narrowed_by(&off),
        Err(SettingsInvalid::WidensGlobal("enabled"))
    );
    let extra = ClientAllowlistOverride {
        enabled: None,
        allowed: Some(vec![client("Other", "other")]),
    };
    assert_eq!(
        platform.narrowed_by(&extra),
        Err(SettingsInvalid::WidensGlobal("allowed"))
    );
    let shorter = ClientAllowlistOverride {
        enabled: None,
        allowed: Some(vec![client("Cursor", "cursor")]),
    };
    assert_eq!(platform.narrowed_by(&shorter).unwrap().allowed.len(), 1);
    // A platform list that is off lets an organization switch one on, but not an empty one.
    let open = ClientAllowlist::default();
    let on = ClientAllowlistOverride {
        enabled: Some(true),
        allowed: Some(vec![client("Cursor", "cursor")]),
    };
    assert!(open.narrowed_by(&on).unwrap().enabled);
    let empty = ClientAllowlistOverride {
        enabled: Some(true),
        allowed: None,
    };
    assert_eq!(
        open.narrowed_by(&empty),
        Err(SettingsInvalid::EmptyAllowlist)
    );
    // A duplicate or blank client is invalid.
    let twice = ClientAllowlist {
        enabled: false,
        allowed: vec![client("A", "x"), client("B", "x")],
    };
    assert_eq!(twice.validate(), Err(SettingsInvalid::AllowedClient));
}

#[test]
fn tool_search_override_cannot_turn_it_on_beyond_the_platform() {
    let off = ToolSearchSettings { default_on: false };
    let on = ToolSearchOverride {
        default_on: Some(true),
    };
    assert_eq!(
        off.narrowed_by(&on),
        Err(SettingsInvalid::WidensGlobal("default_on"))
    );
    assert!(!off.clamped_by(&on).default_on);
    let platform_on = ToolSearchSettings { default_on: true };
    assert!(
        platform_on
            .clamped_by(&ToolSearchOverride::default())
            .default_on
    );
    assert!(
        !platform_on
            .clamped_by(&ToolSearchOverride {
                default_on: Some(false)
            })
            .default_on
    );
}

// ---------------------------------------------------------------- catalogs

#[tokio::test]
async fn catalogs_are_read_only_and_embedded() {
    let (proxies, edge) = edge(&[]);
    let app = mcp_me::catalog_router(MasterOnly(proxies), Arc::new(EmbeddedCatalogs), edge);
    let get = |path: &'static str, actor: &'static str| {
        let app = app.clone();
        async move {
            send(
                &app,
                "GET",
                path,
                actor,
                Some(UserId::new(Ulid::new())),
                &[],
                None,
            )
            .await
        }
    };
    let (status, all) = get("/admin/v1/mcp-catalog/discover", "platform").await;
    assert_eq!(status, StatusCode::OK);
    assert!(all["items"].as_array().unwrap().len() >= 10, "{all}");
    let (_, found) = get("/admin/v1/mcp-catalog/discover?query=GITHUB", "platform").await;
    let items = found["items"].as_array().unwrap();
    assert!(!items.is_empty() && items.iter().all(|e| e["id"].is_string()));
    assert!(items.iter().any(|e| e["id"] == "github"));
    let (_, none) = get(
        "/admin/v1/mcp-catalog/discover?query=no-such-server-zzz",
        "platform",
    )
    .await;
    assert!(none["items"].as_array().unwrap().is_empty());
    let (_, ai) = get("/admin/v1/mcp-catalog/discover?category=ai", "platform").await;
    assert!(
        ai["items"]
            .as_array()
            .unwrap()
            .iter()
            .all(|e| e["category"] == "ai")
    );
    let (status, specs) = get("/admin/v1/mcp-catalog/openapi", "platform").await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        specs["items"]
            .as_array()
            .unwrap()
            .iter()
            .all(|e| e["spec_url"].as_str().unwrap().starts_with("https://"))
    );
    // Nothing writes it, and the catalogs hold no credential.
    let (status, _) = send(
        &app,
        "PUT",
        "/admin/v1/mcp-catalog/discover",
        "platform",
        None,
        &[],
        Some(json!({})),
    )
    .await;
    assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
    assert!(!all.to_string().to_lowercase().contains("secret"));
    assert_eq!(
        get("/admin/v1/mcp-catalog/discover", "member").await.0,
        StatusCode::FORBIDDEN
    );
}

#[tokio::test]
async fn catalogs_are_read_by_platform_viewers_and_org_admins_and_refused_to_team_roles() {
    let (proxies, edge) = edge(&[]);
    let app = mcp_me::catalog_router(MasterOnly(proxies), Arc::new(EmbeddedCatalogs), edge);
    let org = OrgId::new(Ulid::new());
    let team = TeamId::new(Ulid::new());
    let status_of = |path: &'static str, actor: String| {
        let app = app.clone();
        async move {
            send(
                &app,
                "GET",
                path,
                &actor,
                Some(UserId::new(Ulid::new())),
                &[],
                None,
            )
            .await
            .0
        }
    };
    for path in [
        "/admin/v1/mcp-catalog/discover",
        "/admin/v1/mcp-catalog/openapi",
    ] {
        for reader in ["platform-viewer".to_owned(), format!("org:{org}")] {
            assert_eq!(status_of(path, reader.clone()).await, StatusCode::OK, "{reader} {path}");
        }
        for refused in [
            format!("team-admin:{team}"),
            format!("member-team:{team}"),
            format!("member:{org}"),
        ] {
            assert_eq!(
                status_of(path, refused.clone()).await,
                StatusCode::FORBIDDEN,
                "{refused} {path}"
            );
        }
    }
}

// ---------------------------------------------------------------- public registry

#[derive(Clone)]
struct Listed(Vec<PublicServer>);

impl PublicServers for Listed {
    async fn list(&self) -> Result<Vec<PublicServer>, DirectoryError> {
        Ok(self.0.clone())
    }
}

#[derive(Clone)]
struct Switch(Arc<Mutex<bool>>);

impl PublicCatalogSwitch for Switch {
    async fn enabled(&self) -> bool {
        *self.0.lock().unwrap()
    }
}

fn registry_app(bootstrap: bool, platform_on: bool, limit: u32, trusted: &[&str]) -> Router {
    let (_, edge) = edge(trusted);
    let service = PublicRegistryService::new(
        Listed(vec![PublicServer {
            name: "docs".to_owned(),
            description: Some("Documentation".to_owned()),
        }]),
        Switch(Arc::new(Mutex::new(platform_on))),
        bootstrap,
        Url::parse("https://gw.example.test/").unwrap(),
    );
    public_router(
        Arc::new(service),
        Arc::new(IpLimiter::new(
            PublicRateLimit {
                requests: limit,
                window: Duration::from_secs(60),
            },
            100,
        )),
        edge,
    )
}

async fn fetch(app: &Router, path: &str, peer: [u8; 4], xff: Option<&str>) -> (StatusCode, Value) {
    let mut builder = Request::builder().uri(path).header("host", "gateway.test");
    if let Some(xff) = xff {
        builder = builder.header("x-forwarded-for", xff);
    }
    let mut request = builder.body(Body::empty()).unwrap();
    request
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from((peer, 40_000))));
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

#[tokio::test]
async fn public_registry_is_off_by_default_and_gated_by_the_platform_setting() {
    let peer = [203, 0, 113, 9];
    for app in [
        registry_app(false, true, 10, &[]),
        registry_app(true, false, 10, &[]),
    ] {
        for path in ["/registry.json", "/public/mcp_hub"] {
            assert_eq!(fetch(&app, path, peer, None).await.0, StatusCode::NOT_FOUND);
        }
    }
    let app = registry_app(true, true, 10, &[]);
    let (status, body) = fetch(&app, "/registry.json", peer, None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let servers = body["servers"].as_array().unwrap();
    // The aggregate entry first, then the listed servers, each pointing at the gateway's own URL.
    assert_eq!(servers.len(), 2);
    assert_eq!(
        servers[0]["remotes"][0]["url"],
        "https://gw.example.test/mcp"
    );
    assert_eq!(servers[1]["name"], "gateway/docs");
    assert_eq!(
        servers[1]["remotes"][0]["url"],
        "https://gw.example.test/docs/mcp"
    );
    assert!(!body.to_string().contains("upstream.internal.example"));
    let (_, hub) = fetch(&app, "/public/mcp_hub", peer, None).await;
    assert_eq!(hub["items"][1]["url"], "https://gw.example.test/docs/mcp");
}

#[tokio::test]
async fn public_registry_ip_rate_limited_and_no_credentials() {
    let app = registry_app(true, true, 2, &["192.168.0.0/16"]);
    let peer = [203, 0, 113, 9];
    assert_eq!(
        fetch(&app, "/registry.json", peer, None).await.0,
        StatusCode::OK
    );
    // A forwarding header of a peer that is not a trusted proxy does not pick another bucket.
    assert_eq!(
        fetch(&app, "/public/mcp_hub", peer, Some("198.51.100.1"))
            .await
            .0,
        StatusCode::OK
    );
    let (status, body) = fetch(&app, "/registry.json", peer, Some("198.51.100.2")).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{body}");
    // Another client address has its own budget, and a trusted proxy's forwarded client counts.
    assert_eq!(
        fetch(&app, "/registry.json", [203, 0, 113, 10], None)
            .await
            .0,
        StatusCode::OK
    );
    assert_eq!(
        fetch(
            &app,
            "/registry.json",
            [192, 168, 0, 5],
            Some("198.51.100.77")
        )
        .await
        .0,
        StatusCode::OK
    );
    // Neither answer asks for or carries any credential.
    let (_, ok) = fetch(&app, "/registry.json", [203, 0, 113, 11], None).await;
    let text = ok.to_string().to_lowercase();
    for word in ["authorization", "token", "secret", "password", "header"] {
        assert!(!text.contains(word), "{word} in {text}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn public_listing_query_returns_only_active_global_public_listed_servers() {
    let db = TestDb::fresh("http_mcp_public_listing").unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-public-listing".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let org = Ulid::new();
    sqlx::query!(
        "INSERT INTO organizations (id, name) VALUES ($1, 'alpha')",
        litellm_infra_postgres::ids::to_uuid(org)
    )
    .execute(&pool)
    .await
    .unwrap();
    // name, owner is the organization, public_listing, exposure, approval, deleted
    let cases: [(&str, bool, bool, &str, &str, bool); 7] = [
        ("listed", false, true, "public", "active", false),
        ("also_listed", false, true, "public", "active", false),
        ("not_marked", false, false, "public", "active", false),
        ("internal", false, true, "internal_only", "active", false),
        ("org_private", true, true, "public", "active", false),
        ("pending", false, true, "public", "pending_review", false),
        ("removed", false, true, "public", "active", true),
    ];
    for (name, owned, listing, exposure, approval, deleted) in cases {
        sqlx::query!(
            "INSERT INTO mcp_servers (id, owner_org, name, transport, url, auth, description,
                                      public_listing, network_exposure, approval_status, deleted_at)
             VALUES ($1, $2, $3, 'http', 'https://upstream.internal.example/rpc', '{\"kind\":\"none\"}',
                     $4, $5, $6, $7, CASE WHEN $8 THEN now() END)",
            litellm_infra_postgres::ids::to_uuid(Ulid::new()),
            owned.then(|| litellm_infra_postgres::ids::to_uuid(org)),
            name,
            format!("about {name}"),
            listing,
            exposure,
            approval,
            deleted
        )
        .execute(&pool)
        .await
        .unwrap();
    }
    let directory = PgMcpDirectory::new(&pools);
    let listed = directory.list().await.unwrap();
    let names: Vec<&str> = listed.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["also_listed", "listed"]);
    assert_eq!(listed[1].description.as_deref(), Some("about listed"));
    // A user without any role holds none; a user that does not exist is not answered for.
    let user = UserId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO users (id, email) VALUES ($1, 'nobody@example.test')",
        litellm_infra_postgres::ids::to_uuid(user.ulid())
    )
    .execute(&pool)
    .await
    .unwrap();
    let ghost = UserId::new(Ulid::new());
    let held = directory.held(&[user, ghost]).await.unwrap();
    assert_eq!(held.get(&user).map(Vec::len), Some(0));
    assert!(!held.contains_key(&ghost));
    pool.close().await;
    pools.close().await.unwrap();
}

// ---------------------------------------------------------------- legacy route parity

#[tokio::test]
async fn legacy_me_route_parity() {
    let r = rig();
    let (settings, _) = settings_app();
    let (proxies, edge_state) = edge(&[]);
    let catalogs =
        mcp_me::catalog_router(MasterOnly(proxies), Arc::new(EmbeddedCatalogs), edge_state);
    let user_call = |method: &'static str, path: String, body: Option<Value>| {
        let r = &r;
        async move { r.as_user(r.alice, method, &path, body).await.0 }
    };
    let server = |id: McpServerId, tail: &str| format!("/admin/v1/me/mcp-servers/{id}/{tail}");
    // /user-credentials
    assert_eq!(
        user_call("GET", "/admin/v1/me/mcp-credentials".to_owned(), None).await,
        StatusCode::OK
    );
    // /server/{id}/user-credential (set, delete)
    assert_eq!(
        user_call(
            "PUT",
            server(r.byok, "credential"),
            Some(json!({"key": "k"}))
        )
        .await,
        StatusCode::NO_CONTENT
    );
    assert_eq!(
        user_call("DELETE", server(r.byok, "credential"), None).await,
        StatusCode::NO_CONTENT
    );
    // /oauth-user-credential (status, delete)
    assert_eq!(
        user_call("GET", server(r.oauth, "oauth-credential/status"), None).await,
        StatusCode::OK
    );
    assert_eq!(
        user_call("DELETE", server(r.oauth, "oauth-credential"), None).await,
        StatusCode::NO_CONTENT
    );
    // /user-env-vars/* (get, set, clear, status)
    assert_eq!(
        user_call(
            "PUT",
            server(r.vars_server, "variables"),
            Some(json!({"values": {"token_var": "v"}}))
        )
        .await,
        StatusCode::NO_CONTENT
    );
    assert_eq!(
        user_call("GET", server(r.vars_server, "variables"), None).await,
        StatusCode::OK
    );
    assert_eq!(
        user_call("DELETE", server(r.vars_server, "variables"), None).await,
        StatusCode::NO_CONTENT
    );
    assert_eq!(
        user_call("GET", "/admin/v1/me/mcp-variables/status".to_owned(), None).await,
        StatusCode::OK
    );
    // /get|update/mcp_semantic_filter_settings and mcp_tool_search_settings
    for section in ["semantic-filter", "tool-search"] {
        let path = format!("/admin/v1/mcp-settings/{section}");
        let (status, _) = settings_call(&settings, "GET", &path, "platform", None, None).await;
        assert_eq!(status, StatusCode::OK, "{section}");
    }
    // /discover and /openapi-registry
    for path in [
        "/admin/v1/mcp-catalog/discover",
        "/admin/v1/mcp-catalog/openapi",
    ] {
        let (status, _) = send(&catalogs, "GET", path, "platform", Some(r.alice), &[], None).await;
        assert_eq!(status, StatusCode::OK, "{path}");
    }
    // /v1/mcp/registry.json
    let public = registry_app(true, true, 10, &[]);
    assert_eq!(
        fetch(&public, "/registry.json", [203, 0, 113, 9], None)
            .await
            .0,
        StatusCode::OK
    );
    // The administrator's list and revoke of another user's credential (legacy `/server/{id}/user-credentials`).
    let admin_path = format!("/admin/v1/mcp-servers/{}/user-credentials", r.byok);
    assert_eq!(
        r.as_admin("platform", "GET", &admin_path).await.0,
        StatusCode::OK
    );
}

/// A platform administrator with no home organization holds no gateway user to own credentials
/// for: every own-credential route refuses it with 403 (design 8.11, `me/mcp-*` is "本人凭证"), the
/// read of the list and the write of a key alike. Only a path that is not an id at all answers 404,
/// because the id is read before anyone's rights are looked at.
#[tokio::test]
async fn a_platform_administrator_without_a_home_organization_is_refused_alike_on_reads_and_writes()
{
    let r = rig();
    let stranger = UserId::new(Ulid::new());
    let as_platform = |method: &str, path: String, body: Option<Value>| {
        let (me, method) = (r.me.clone(), method.to_owned());
        async move { send(&me, &method, &path, "platform", Some(stranger), &[], body).await }
    };
    let (status, body) = as_platform("GET", "/admin/v1/me/mcp-servers".to_owned(), None).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    let known = format!("/admin/v1/me/mcp-servers/{}/credential", r.byok);
    let (status, body) = as_platform("PUT", known, Some(json!({"key": "k-1"}))).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    let unknown = format!(
        "/admin/v1/me/mcp-servers/{}/credential",
        McpServerId::new(Ulid::new())
    );
    let (status, body) = as_platform("PUT", unknown, Some(json!({"key": "k-1"}))).await;
    assert_eq!(
        status,
        StatusCode::FORBIDDEN,
        "a well-formed id of a server that does not exist tells the caller no more: {body}"
    );
    let (status, _) = as_platform(
        "PUT",
        "/admin/v1/me/mcp-servers/{server_id}/credential".to_owned(),
        Some(json!({"key": "k-1"})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "a template is not an id");
}

/// `CredentialByok` and `UpstreamConnect` (the application side of the upstream OAuth ports) over
/// the real directory, server repository and user lookup of PostgreSQL. Only the credential
/// stores and the exchange with the upstream are doubles.
mod pg_adapters {
    use litellm_app::oauth::adapters::{
        CredentialByok, UpstreamConnect, UpstreamUserOAuth, UserActors,
    };
    use litellm_app::oauth::authorize::{BridgedGrant, UpstreamAuthError, UpstreamAuthorizer};
    use litellm_app::oauth::byok::ByokServers;
    use litellm_domain::mcp::session::RouteScope;
    use litellm_infra_postgres::ids::to_uuid;
    use litellm_infra_postgres::mcp_catalog::PgMcpCatalogRepo;
    use litellm_infra_postgres::mcp_servers::PgMcpServerRepo;
    use litellm_infra_postgres::mcp_user_directory::PgCredentialUsers;
    use litellm_ports::tenancy::AuditActorKind;

    use super::*;

    /// The exchange with the upstream: records what it is asked and answers fixed values.
    #[derive(Default)]
    struct Exchange {
        started: Mutex<Vec<(UserId, McpServerId)>>,
        confidential: Mutex<Vec<String>>,
    }

    impl UpstreamUserOAuth for Exchange {
        async fn start(
            &self,
            user: &CredentialUser,
            server: McpServerId,
            _: &Url,
        ) -> Result<Url, UserOAuthError> {
            self.started.lock().unwrap().push((user.id, server));
            Ok(Url::parse("https://idp.example.test/authorize?state=s").unwrap())
        }

        async fn complete(
            &self,
            _: &CredentialUser,
            _: McpServerId,
            _: &str,
            _: &str,
            _: Option<&str>,
        ) -> Result<(), UserOAuthError> {
            Ok(())
        }

        async fn redeem(
            &self,
            _: &CredentialUser,
            _: McpServerId,
            _: &str,
            _: &str,
            _: Option<&str>,
        ) -> Result<BridgedGrant, UpstreamAuthError> {
            Err(UpstreamAuthError::Failed)
        }

        async fn renew(
            &self,
            _: &CredentialUser,
            _: McpServerId,
            _: &SecretValue,
        ) -> Result<BridgedGrant, UpstreamAuthError> {
            Err(UpstreamAuthError::Failed)
        }

        async fn confidential_client(&self, name: &str) -> Result<bool, UserOAuthError> {
            Ok(self.confidential.lock().unwrap().iter().any(|n| n == name))
        }
    }

    struct Seeded {
        byok_public: McpServerId,
        oauth_public: McpServerId,
        bridge_public: McpServerId,
        byok_alpha: McpServerId,
    }

    async fn insert(
        repo: &PgMcpServerRepo,
        creator: UserId,
        name: &str,
        tweak: impl FnOnce(&mut McpServerRow),
    ) -> McpServerId {
        let row = server_row(name, tweak);
        repo.create(
            &AuditEntry {
                id: litellm_domain::ids::EventId::new(Ulid::new()),
                actor_kind: AuditActorKind::System,
                actor_id: "suite".to_owned(),
            },
            row.id,
            &row.def,
            litellm_domain::money::Money::ZERO,
            &litellm_ports::mcp::ServerCredentialRefs::default(),
            creator,
            None,
            None,
        )
        .await
        .unwrap();
        row.id
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_application_adapters_judge_visibility_and_key_writes_over_real_postgres() {
        let db = TestDb::fresh("http_mcp_pg_adapters").unwrap();
        let pool = db.pool().await.unwrap();
        let pools = PgPools::connect(&PoolsConfig {
            url: SecretValue::new(db.url()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(5),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: "litellm-test-pg-adapters".to_owned(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        let mut orgs = Vec::new();
        for name in ["alpha", "beta"] {
            let id = Ulid::new();
            sqlx::query!(
                "INSERT INTO organizations (id, name) VALUES ($1, $2)",
                to_uuid(id),
                name
            )
            .execute(&pool)
            .await
            .unwrap();
            orgs.push(OrgId::new(id));
        }
        let mut users = Vec::new();
        for (email, org) in [
            ("alice@example.test", orgs[0]),
            ("carol@example.test", orgs[1]),
        ] {
            let id = UserId::new(Ulid::new());
            sqlx::query!(
                "INSERT INTO users (id, email, home_org_id, status) VALUES ($1, $2, $3, 'active')",
                to_uuid(id.ulid()),
                email,
                to_uuid(org.ulid())
            )
            .execute(&pool)
            .await
            .unwrap();
            users.push(id);
        }
        let (alice, carol) = (users[0], users[1]);
        let stranger = UserId::new(Ulid::new());
        let repo = PgMcpServerRepo::new(&pools);
        let ids = Seeded {
            byok_public: insert(&repo, alice, "byok_public", |r| r.def.auth = byok()).await,
            oauth_public: insert(&repo, alice, "oauth_public", |r| r.def.auth = auth_code()).await,
            bridge_public: insert(&repo, alice, "bridge_public", |r| {
                r.def.auth = UpstreamAuth::OauthDelegate { dcr_bridge: true };
            })
            .await,
            byok_alpha: insert(&repo, alice, "byok_alpha", |r| {
                r.def.auth = byok();
                r.def.owner_org = Some(orgs[0]);
                r.def.visibility = Visibility::Granted;
            })
            .await,
        };

        let creds = Creds::default();
        let service = Arc::new(UserCredentialService::new(
            creds.clone(),
            Vars::default(),
            NoOAuth,
            Bus::default(),
            SetupLinks::new(Url::parse("https://gw.example.test/").unwrap()).unwrap(),
            CredentialConfig {
                variable_ttl: Duration::from_secs(300),
                variable_capacity: 100,
            },
        ));
        let admin = Arc::new(CredentialAdminService::new(
            service,
            creds.clone(),
            PgCredentialUsers::new(&pools),
            PgMcpDirectory::new(&pools),
            PgMcpServerRepo::new(&pools),
            PgMcpCatalogRepo::new(&pools),
            UlidGen,
        ));
        let byok_flow = CredentialByok {
            credentials: Arc::clone(&admin),
            actors: UserActors(PgMcpDirectory::new(&pools)),
        };
        let exchange = Arc::new(Exchange::default());
        let connect = UpstreamConnect {
            credentials: admin,
            actors: UserActors(PgMcpDirectory::new(&pools)),
            users: PgCredentialUsers::new(&pools),
            upstream: Arc::clone(&exchange),
        };

        // A key is taken only for a visible server that takes one, and only for the user it is of.
        let target = |user, server| byok_flow.target(user, server);
        assert_eq!(
            target(alice, ids.byok_public)
                .await
                .unwrap()
                .map(|t| t.name),
            Some("byok_public".to_owned())
        );
        assert!(target(alice, ids.oauth_public).await.unwrap().is_none());
        assert_eq!(
            target(alice, ids.byok_alpha).await.unwrap().map(|t| t.name),
            Some("byok_alpha".to_owned())
        );
        assert!(
            target(carol, ids.byok_alpha).await.unwrap().is_none(),
            "another organization's private server is not offered"
        );
        assert!(target(stranger, ids.byok_public).await.is_err());
        byok_flow
            .store_key(alice, ids.byok_public, SecretValue::new("alice-key-1"))
            .await
            .unwrap();
        assert!(creds.holds(alice, ids.byok_public, UserCredentialKind::ApiKey));
        assert!(
            byok_flow
                .store_key(carol, ids.byok_alpha, SecretValue::new("carol-key-1"))
                .await
                .is_err()
        );
        assert!(!creds.holds(carol, ids.byok_alpha, UserCredentialKind::ApiKey));
        assert!(
            byok_flow
                .store_key(alice, ids.oauth_public, SecretValue::new("alice-key-2"))
                .await
                .is_err()
        );

        // The connection page lists the OAuth servers of the scope the user can see.
        let names = |servers: Vec<litellm_app::oauth::authorize::ConnectServer>| {
            servers.into_iter().map(|s| s.name).collect::<Vec<_>>()
        };
        assert_eq!(
            names(
                connect
                    .pending(alice, &RouteScope::Aggregate)
                    .await
                    .unwrap()
            ),
            ["oauth_public"]
        );
        assert_eq!(
            names(
                connect
                    .pending(alice, &RouteScope::Server("oauth_public".to_owned()))
                    .await
                    .unwrap()
            ),
            ["oauth_public"]
        );
        assert!(
            connect
                .pending(alice, &RouteScope::Server("byok_public".to_owned()))
                .await
                .unwrap()
                .is_empty()
        );
        // A bridged server is found by name for a user who may use it, and for nobody else.
        assert_eq!(
            connect.bridged(alice, "bridge_public").await.unwrap(),
            Some(ids.bridge_public)
        );
        assert_eq!(connect.bridged(alice, "oauth_public").await.unwrap(), None);
        assert_eq!(connect.bridged(carol, "byok_alpha").await.unwrap(), None);
        // The upstream is asked only for a user the gateway resolves.
        connect
            .start(
                alice,
                ids.oauth_public,
                &Url::parse("https://gw.example.test/callback").unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            *exchange.started.lock().unwrap(),
            [(alice, ids.oauth_public)]
        );
        let unknown = connect
            .start(
                stranger,
                ids.oauth_public,
                &Url::parse("https://gw.example.test/callback").unwrap(),
            )
            .await;
        assert_eq!(unknown.unwrap_err(), UpstreamAuthError::Unknown);
        assert_eq!(exchange.started.lock().unwrap().len(), 1);
        exchange
            .confidential
            .lock()
            .unwrap()
            .push("oauth_public".to_owned());
        assert!(connect.confidential_client("oauth_public").await.unwrap());
        assert!(!connect.confidential_client("byok_public").await.unwrap());

        pool.close().await;
        pools.close().await.unwrap();
    }
}

// ---------------------------------------------------------------- per user OAuth credential routes

#[tokio::test]
async fn oauth_credential_status_reports_only_the_callers_own_authorization_and_never_the_secret() {
    let r = rig();
    r.creds
        .seed(r.alice, r.org_a, r.oauth, UserCredentialKind::OAuth);
    let status_path = format!(
        "/admin/v1/me/mcp-servers/{}/oauth-credential/status",
        r.oauth
    );
    let (status, body) = r.as_user(r.alice, "GET", &status_path, None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["authorized"], true);
    assert!(
        !body.to_string().contains("seeded-secret-value-31337"),
        "the status never returns the stored token: {body}"
    );
    // Another user of the same organization has stored nothing: alice's token is not theirs.
    let (status, body) = r.as_user(r.bob, "GET", &status_path, None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["authorized"], false);
    // A server that does not authorize with a code has no OAuth credential to report.
    let (status, body) = r
        .as_user(
            r.alice,
            "GET",
            &format!(
                "/admin/v1/me/mcp-servers/{}/oauth-credential/status",
                r.byok
            ),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(body["error"]["code"], "not_oauth");
}

#[tokio::test]
async fn oauth_credential_delete_removes_only_the_callers_token_and_leaves_an_audit_entry() {
    let r = rig();
    r.creds
        .seed(r.alice, r.org_a, r.oauth, UserCredentialKind::OAuth);
    r.creds
        .seed(r.bob, r.org_a, r.oauth, UserCredentialKind::OAuth);
    let path = format!("/admin/v1/me/mcp-servers/{}/oauth-credential", r.oauth);
    let audits_before = r.creds.audits().len();
    let (status, body) = r.as_user(r.alice, "DELETE", &path, None).await;
    assert_eq!(status, StatusCode::NO_CONTENT, "{body}");
    assert!(!r.creds.holds(r.alice, r.oauth, UserCredentialKind::OAuth));
    assert!(
        r.creds.holds(r.bob, r.oauth, UserCredentialKind::OAuth),
        "the revocation reaches the caller's own token only"
    );
    assert_eq!(r.creds.audits().len(), audits_before + 1);
    let (_, body) = r
        .as_user(r.alice, "GET", &format!("{path}/status"), None)
        .await;
    assert_eq!(body["authorized"], false, "{body}");
    // A server that does not authorize with a code is refused, and the caller's other
    // credentials are left alone.
    r.creds
        .seed(r.alice, r.org_a, r.byok, UserCredentialKind::ApiKey);
    let (status, body) = r
        .as_user(
            r.alice,
            "DELETE",
            &format!("/admin/v1/me/mcp-servers/{}/oauth-credential", r.byok),
            None,
        )
        .await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(body["error"]["code"], "not_oauth");
    assert!(r.creds.holds(r.alice, r.byok, UserCredentialKind::ApiKey));
}

#[tokio::test]
async fn oauth_credential_routes_refuse_a_caller_without_a_gateway_user_identity() {
    let r = rig();
    r.creds
        .seed(r.alice, r.org_a, r.oauth, UserCredentialKind::OAuth);
    let path = format!("/admin/v1/me/mcp-servers/{}/oauth-credential", r.oauth);
    let (status, _) = r.as_admin("platform", "DELETE", &path).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _) = r
        .as_admin("platform", "GET", &format!("{path}/status"))
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert!(r.creds.holds(r.alice, r.oauth, UserCredentialKind::OAuth));
}
