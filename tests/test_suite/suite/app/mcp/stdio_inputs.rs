//! The inputs of a stdio launch (plan P7 Task 36, design §8.10.13): which instance a call belongs
//! to, and the environment the spec's whitelist resolves to for that caller and nobody else.

use std::collections::{BTreeMap, HashMap};
use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_app::mcp::server_credentials::{SecretFailure, ServerSecret, ServerSecrets};
use litellm_app::mcp::stdio_inputs::{ServerRows, ServerStdioInputs};
use litellm_domain::ids::{CredentialId, McpServerId, McpStdioSpecId, OrgId, UserId};
use litellm_domain::mcp::auth::UpstreamAuth;
use litellm_domain::mcp::filter::ServerFilter;
use litellm_domain::mcp::server::{
    ApprovalStatus, McpServerDef, NetworkExposure, ProtocolPin, UpstreamTransport, Visibility,
};
use litellm_domain::mcp::variable::{McpVariable, Resolved, VarScope};
use litellm_domain::sandbox::wire::WireSpec;
use litellm_ports::config::McpServerRow;
use litellm_ports::mcp::{
    CallContext, CallerScope, ClientKey, CredentialSource, NewStdioSpec, OutboundHeaders,
    ResolvedCredential, StdioInputError, StdioInputs, StdioSpecRepo, StdioSpecRepoError,
    StoredStdioSpec, StoredUserVariables, UserCredentialError, UserVariableStore,
};
use litellm_ports::tenancy::AuditEntry;
use litellm_test_suite::runner_harness::fixture_spec;
use litellm_util::secret::SecretValue;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use litellm_domain::mcp::stdio::{EnvItem, Isolation};

struct Specs(HashMap<McpStdioSpecId, StoredStdioSpec>);

impl StdioSpecRepo for Specs {
    async fn create(
        &self,
        _: &AuditEntry,
        _: &NewStdioSpec,
    ) -> Result<StoredStdioSpec, StdioSpecRepoError> {
        Err(StdioSpecRepoError::Db("read only".to_owned()))
    }

    async fn get(&self, id: McpStdioSpecId) -> Result<Option<StoredStdioSpec>, StdioSpecRepoError> {
        Ok(self.0.get(&id).cloned())
    }

    async fn list(&self) -> Result<Vec<StoredStdioSpec>, StdioSpecRepoError> {
        Ok(self.0.values().cloned().collect())
    }

    async fn deprecate(
        &self,
        _: &AuditEntry,
        _: McpStdioSpecId,
    ) -> Result<StoredStdioSpec, StdioSpecRepoError> {
        Err(StdioSpecRepoError::Db("read only".to_owned()))
    }
}

struct Vars(HashMap<(UserId, McpServerId), Resolved>);

impl UserVariableStore for Vars {
    async fn get(
        &self,
        user: UserId,
        server: McpServerId,
    ) -> Result<Option<StoredUserVariables>, UserCredentialError> {
        Ok(self
            .0
            .get(&(user, server))
            .cloned()
            .map(|values| StoredUserVariables { values, version: 1 }))
    }

    async fn put(
        &self,
        _: UserId,
        _: OrgId,
        _: McpServerId,
        _: &Resolved,
        _: &AuditEntry,
    ) -> Result<u64, UserCredentialError> {
        Err(UserCredentialError::Db("read only".to_owned()))
    }

    async fn delete(
        &self,
        _: UserId,
        _: McpServerId,
        _: &AuditEntry,
    ) -> Result<bool, UserCredentialError> {
        Err(UserCredentialError::Db("read only".to_owned()))
    }
}

/// The server's own credential is an api key; every declared global variable has a value.
struct Secrets {
    credential: ServerSecret,
}

impl ServerSecrets for Secrets {
    async fn open(&self, _: &McpServerRow) -> Result<ServerSecret, SecretFailure> {
        Ok(match &self.credential {
            ServerSecret::Value(value) => ServerSecret::Value(value.clone()),
            _ => ServerSecret::None,
        })
    }

    async fn open_credential(
        &self,
        _: &McpServerRow,
        _: CredentialId,
    ) -> Result<ServerSecret, SecretFailure> {
        Err(SecretFailure::NotFound)
    }

    async fn global_values(&self, server: &McpServerRow) -> Result<Resolved, SecretFailure> {
        Ok(server
            .variables
            .iter()
            .filter(|variable| variable.scope == VarScope::Global)
            .map(|variable| (variable.name.clone(), SecretValue::new("global-token-1")))
            .collect())
    }

    async fn client_key(&self, _: &McpServerRow) -> Result<ClientKey, SecretFailure> {
        Err(SecretFailure::NotFound)
    }
}

struct Rows(Vec<McpServerRow>);

impl ServerRows for Rows {
    fn row(&self, server: &McpServerDef) -> Option<McpServerRow> {
        self.0
            .iter()
            .find(|row| row.def.name == server.name && row.def.owner_org == server.owner_org)
            .cloned()
    }
}

struct Setup {
    inputs: ServerStdioInputs<Specs, Vars, Secrets, Rows>,
    server: McpServerDef,
    id: McpServerId,
    spec: McpStdioSpecId,
}

fn variable(name: &str, scope: VarScope) -> McpVariable {
    McpVariable {
        name: name.to_owned(),
        scope,
        secret: true,
        description: None,
    }
}

fn setup(
    isolation: Isolation,
    env: impl FnOnce(CredentialId) -> Vec<EnvItem>,
    owner: Option<OrgId>,
    users: &[(UserId, &str, &str)],
) -> Setup {
    let spec_id = McpStdioSpecId::new(Ulid::new());
    let credential = CredentialId::new(Ulid::new());
    let mut spec = fixture_spec(isolation, &[], Vec::new());
    spec.env = env(credential);
    let wire = WireSpec::from_spec(
        &spec,
        &BTreeMap::from([
            ("GLOBAL".to_owned(), VarScope::Global),
            ("MINE".to_owned(), VarScope::User),
        ]),
    );
    let stored = StoredStdioSpec {
        id: spec_id,
        version: 3,
        spec: wire,
        created_by: UserId::new(Ulid::new()),
        created_at: Timestamp::from_second(1_800_000_000).unwrap(),
        deprecated_at: None,
    };
    let server = McpServerDef {
        owner_org: owner,
        name: "fixture".to_owned(),
        alias: None,
        short_prefix: None,
        transport: UpstreamTransport::Stdio,
        url: None,
        protocol: ProtocolPin::Auto,
        stdio_spec: Some(spec_id),
        openapi_spec: None,
        auth: UpstreamAuth::None,
        static_headers: BTreeMap::new(),
        forward_headers: Vec::new(),
        visibility: Visibility::AllKeys,
        network_exposure: NetworkExposure::Public,
        approval_status: ApprovalStatus::Active,
    };
    let id = McpServerId::new(Ulid::new());
    let row = McpServerRow {
        id,
        def: server.clone(),
        credential_id: Some(credential),
        variables_credential_id: None,
        oauth_client: None,
        variables: vec![
            variable("GLOBAL", VarScope::Global),
            variable("MINE", VarScope::User),
        ],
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
    let vars = users
        .iter()
        .map(|(user, name, value)| {
            (
                (*user, id),
                Resolved::from([((*name).to_owned(), SecretValue::new(*value))]),
            )
        })
        .collect();
    Setup {
        inputs: ServerStdioInputs::new(
            Specs(HashMap::from([(spec_id, stored)])),
            Vars(vars),
            Secrets {
                credential: ServerSecret::Value(SecretValue::new("server-api-key")),
            },
            Rows(vec![row]),
        ),
        server,
        id,
        spec: spec_id,
    }
}

fn none(_: CredentialId) -> Vec<EnvItem> {
    Vec::new()
}

fn cred() -> ResolvedCredential {
    ResolvedCredential {
        headers: OutboundHeaders::default(),
        kind: CredentialSource::None,
        signer: None,
    }
}

fn ctx(caller: CallerScope) -> CallContext {
    CallContext {
        request_id: "r".to_owned(),
        principal_ref: None,
        deadline: Duration::from_secs(5),
        cancel: CancellationToken::new(),
        caller,
        server_requests: None,
    }
}

fn caller(user: Option<UserId>, session: Option<&str>, headers: &[(&str, &str)]) -> CallerScope {
    CallerScope {
        org: Some(OrgId::new(Ulid::new())),
        user,
        session: session.map(str::to_owned),
        headers: headers
            .iter()
            .map(|(name, value)| ((*name).to_owned(), SecretValue::new(*value)))
            .collect(),
    }
}

fn resolve<'a>(
    s: &'a Setup,
    cred: &'a ResolvedCredential,
    ctx: &'a CallContext,
) -> BoxFuture<'a, Result<litellm_ports::mcp::StdioLaunch, StdioInputError>> {
    s.inputs.resolve(&s.server, cred, ctx)
}

fn env_of(launch: &litellm_ports::mcp::StdioLaunch) -> BTreeMap<String, String> {
    launch
        .env
        .iter()
        .map(|(name, value)| (name.clone(), value.expose().to_owned()))
        .collect()
}

#[tokio::test]
async fn a_shared_spec_resolves_literals_globals_credential_and_header_for_any_caller() {
    let org = OrgId::new(Ulid::new());
    let s = setup(
        Isolation::Shared,
        |credential| {
            vec![
                EnvItem::Literal {
                    name: "MODE".to_owned(),
                    value: "fast".to_owned(),
                },
                EnvItem::Variable {
                    name: "TOKEN".to_owned(),
                    variable: "GLOBAL".to_owned(),
                },
                EnvItem::CredentialRef {
                    name: "API_KEY".to_owned(),
                    credential,
                },
                EnvItem::RequestHeader {
                    name: "TENANT".to_owned(),
                    header: "X-Tenant".to_owned(),
                },
            ]
        },
        Some(org),
        &[],
    );
    let credential = cred();
    let context = ctx(caller(None, None, &[("x-tenant", "acme")]));
    let launch = resolve(&s, &credential, &context).await.unwrap();
    assert_eq!(launch.isolation_key, "shared");
    assert_eq!(launch.server, s.id);
    assert_eq!((launch.spec.spec_id, launch.spec.version), (s.spec, 3));
    assert_eq!(
        launch.org, org,
        "an organization's server is accounted to it"
    );
    assert_eq!(
        env_of(&launch),
        BTreeMap::from([
            ("MODE".to_owned(), "fast".to_owned()),
            ("TOKEN".to_owned(), "global-token-1".to_owned()),
            ("API_KEY".to_owned(), "server-api-key".to_owned()),
            ("TENANT".to_owned(), "acme".to_owned()),
        ])
    );
}

#[tokio::test]
async fn a_per_user_spec_keys_the_instance_by_user_and_reads_only_that_users_variables() {
    let (alice, bob) = (UserId::new(Ulid::new()), UserId::new(Ulid::new()));
    let s = setup(
        Isolation::PerUser,
        |_| {
            vec![EnvItem::Variable {
                name: "TOKEN".to_owned(),
                variable: "MINE".to_owned(),
            }]
        },
        None,
        &[(alice, "MINE", "alice-secret")],
    );
    let credential = cred();

    let for_alice = ctx(caller(Some(alice), None, &[]));
    let launch = resolve(&s, &credential, &for_alice).await.unwrap();
    assert_eq!(launch.isolation_key, format!("user:{alice}"));
    assert_eq!(env_of(&launch)["TOKEN"], "alice-secret");

    // Another user has no value and gets none of Alice's; without a user nothing resolves.
    let for_bob = ctx(caller(Some(bob), None, &[]));
    assert_eq!(
        resolve(&s, &credential, &for_bob).await.unwrap_err(),
        StdioInputError::Missing
    );
    let anonymous = ctx(caller(None, None, &[]));
    assert_eq!(
        resolve(&s, &credential, &anonymous).await.unwrap_err(),
        StdioInputError::Missing
    );
}

#[tokio::test]
async fn a_per_session_spec_needs_the_gateway_session() {
    let s = setup(Isolation::PerSession, none, None, &[]);
    let credential = cred();
    let without = ctx(caller(Some(UserId::new(Ulid::new())), None, &[]));
    assert_eq!(
        resolve(&s, &credential, &without).await.unwrap_err(),
        StdioInputError::Missing
    );
    let with = ctx(caller(None, Some("sess-1"), &[]));
    let launch = resolve(&s, &credential, &with).await.unwrap();
    assert_eq!(launch.isolation_key, "session:sess-1");
}

#[tokio::test]
async fn a_credential_the_server_does_not_hold_never_reaches_the_environment() {
    let s = setup(
        Isolation::Shared,
        |_| {
            vec![EnvItem::CredentialRef {
                name: "API_KEY".to_owned(),
                credential: CredentialId::new(Ulid::new()),
            }]
        },
        None,
        &[],
    );
    let credential = cred();
    let context = ctx(caller(None, None, &[]));
    assert_eq!(
        resolve(&s, &credential, &context).await.unwrap_err(),
        StdioInputError::Invalid
    );
}

#[tokio::test]
async fn headers_with_line_breaks_missing_variables_and_unknown_servers_fail_the_launch() {
    let credential = cred();
    let with_header = setup(
        Isolation::Shared,
        |_| {
            vec![EnvItem::RequestHeader {
                name: "TENANT".to_owned(),
                header: "X-Tenant".to_owned(),
            }]
        },
        None,
        &[],
    );
    for value in ["a\nb", "a\rb", "a\0b"] {
        let context = ctx(caller(None, None, &[("x-tenant", value)]));
        assert_eq!(
            resolve(&with_header, &credential, &context)
                .await
                .unwrap_err(),
            StdioInputError::Invalid,
            "{value:?}"
        );
    }
    let absent = ctx(caller(None, None, &[]));
    assert_eq!(
        resolve(&with_header, &credential, &absent)
            .await
            .unwrap_err(),
        StdioInputError::Missing
    );

    let undeclared = setup(
        Isolation::Shared,
        |_| {
            vec![EnvItem::Variable {
                name: "X".to_owned(),
                variable: "NOT_DECLARED".to_owned(),
            }]
        },
        None,
        &[],
    );
    assert_eq!(
        resolve(&undeclared, &credential, &absent)
            .await
            .unwrap_err(),
        StdioInputError::Invalid
    );

    let mut stranger = setup(Isolation::Shared, none, None, &[]);
    stranger.server.name = "another".to_owned();
    assert_eq!(
        resolve(&stranger, &credential, &absent).await.unwrap_err(),
        StdioInputError::Missing,
        "a server the snapshot does not hold launches nothing"
    );
    let mut unpinned = setup(Isolation::Shared, none, None, &[]);
    unpinned.server.stdio_spec = None;
    assert_eq!(
        resolve(&unpinned, &credential, &absent).await.unwrap_err(),
        StdioInputError::Missing
    );
}

#[tokio::test]
async fn a_platform_server_is_accounted_to_the_callers_organization() {
    let s = setup(Isolation::Shared, none, None, &[]);
    let credential = cred();
    let scope = caller(None, None, &[]);
    let org = scope.org.unwrap();
    let launch = resolve(&s, &credential, &ctx(scope)).await.unwrap();
    assert_eq!(launch.org, org);
    let nobody = CallerScope {
        org: None,
        ..CallerScope::default()
    };
    assert_eq!(
        resolve(&s, &credential, &ctx(nobody)).await.unwrap_err(),
        StdioInputError::Missing
    );
}
