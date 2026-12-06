use std::collections::{BTreeMap, HashMap, HashSet};
use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine;
use http::{HeaderMap, HeaderName, HeaderValue};
use litellm_app::auth::Principal;
use litellm_app::integrations::CredentialRows;
use litellm_app::mcp::McpPrincipal;
use litellm_app::mcp::catalog::{AccessIssue, CatalogCredentials, CredentialScope, ServerAccess};
use litellm_app::mcp::credentials::{
    CredError, ExchangeSubjects, ServerCredentials, SubjectError, SubjectRequest, TokenOutcome,
    UserUpstream,
};
use litellm_app::mcp::server_credentials::{
    CredentialServerSecrets, SecretFailure, ServerCredentialResolver, ServerSecret, ServerSecrets,
    SignerJwks, published_signing_keys, server_signing_keys, signing_server,
};
use litellm_app::oauth::UpstreamSigningKeys;
use litellm_app::secrets::{CredentialService, PlaintextCache};
use litellm_domain::authz::AuthMethod;
use litellm_domain::credential::{CredentialKind, credential_aad};
use litellm_domain::ids::{
    AgentId, CredentialId, IdentityProviderId, McpServerId, OrgId, ServiceAccountId, UserId,
};
use litellm_domain::mcp::auth::{
    ClientAuthMethod, DcrMode, DiscoveryMode, ExchangeProfile, IdentityBinding, ResourceClient,
    StaticScheme, SubjectSource, UpstreamAuth,
};
use litellm_domain::mcp::filter::ServerFilter;
use litellm_domain::mcp::permission::Effective;
use litellm_domain::mcp::server::{
    ApprovalStatus, McpServerDef, NetworkExposure, ProtocolPin, UpstreamTransport, Visibility,
};
use litellm_domain::mcp::variable::{McpVariable, Resolved, VarScope};
use litellm_domain::secret_ref::SecretRef;
use litellm_infra_mcp::McpUpstreamHeaders;
use litellm_infra_secrets::KeyRing;
use litellm_ports::config::{CredentialRow, LinkedOAuthClient, McpServerRow};
use litellm_ports::credentials::{
    CredentialOwner, CredentialRepo, CredentialRepoError, NewCredential,
};
use litellm_ports::mcp::{
    AwsIdentity, BuiltHeaders, ClientKey, CredentialSource, CredentialUser, CredentialUsers,
    HeaderBuildFailure, HeaderRequest, InboundHeaders, OAuthClientSecret, OutboundHeaders,
    ServerRepoError, SigningKeyRepo, SigningKeyRow, SigningKeyState, SubjectToken, UpstreamHeaders,
    UpstreamSecret, UpstreamTokenError, UpstreamTokens, UserCredentialError,
};
use litellm_ports::secrets::{Envelope, KekId, SealedRecord, SecretError, SecretResolver};
use litellm_ports::tenancy::AuditEntry;
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use ulid::Ulid;
use url::Url;
use zeroize::Zeroizing;

use crate::app::router::fixture::World;
use crate::support::capture_logs;

const SERVER_URL: &str = "https://mcp.example.test/rpc";
const TOKEN_TYPE: &str = "urn:ietf:params:oauth:token-type:access_token";

#[derive(Clone, Default)]
pub(super) struct Secrets {
    servers: Arc<Mutex<HashMap<McpServerId, Result<ServerSecret, SecretFailure>>>>,
    credentials: Arc<Mutex<HashMap<CredentialId, Result<ServerSecret, SecretFailure>>>>,
    credentials_asked: Arc<Mutex<Vec<CredentialId>>>,
    globals: Arc<Mutex<HashMap<McpServerId, Result<Resolved, SecretFailure>>>>,
    keys: Arc<Mutex<HashMap<McpServerId, Result<ClientKey, SecretFailure>>>>,
    asked: Arc<Mutex<Vec<McpServerId>>>,
}

impl Secrets {
    fn give(&self, server: &McpServerRow, secret: Result<ServerSecret, SecretFailure>) {
        self.servers.lock().unwrap().insert(server.id, secret);
    }

    /// A next or retired signing key, opened through `open_credential`.
    fn give_credential(
        &self,
        credential: CredentialId,
        secret: Result<ServerSecret, SecretFailure>,
    ) {
        self.credentials.lock().unwrap().insert(credential, secret);
    }

    fn credentials_asked(&self) -> Vec<CredentialId> {
        self.credentials_asked.lock().unwrap().clone()
    }

    fn give_globals(&self, server: &McpServerRow, values: Result<Resolved, SecretFailure>) {
        self.globals.lock().unwrap().insert(server.id, values);
    }

    fn give_client_key(&self, server: &McpServerRow, key: Result<ClientKey, SecretFailure>) {
        self.keys.lock().unwrap().insert(server.id, key);
    }

    fn globals_asked(&self) -> Vec<McpServerId> {
        self.asked.lock().unwrap().clone()
    }
}

impl ServerSecrets for Secrets {
    async fn global_values(&self, server: &McpServerRow) -> Result<Resolved, SecretFailure> {
        self.asked.lock().unwrap().push(server.id);
        self.globals
            .lock()
            .unwrap()
            .get(&server.id)
            .cloned()
            .unwrap_or(Ok(Resolved::new()))
    }

    async fn open(&self, server: &McpServerRow) -> Result<ServerSecret, SecretFailure> {
        self.servers
            .lock()
            .unwrap()
            .get(&server.id)
            .cloned()
            .unwrap_or(Ok(ServerSecret::None))
    }

    async fn open_credential(
        &self,
        _: &McpServerRow,
        credential: CredentialId,
    ) -> Result<ServerSecret, SecretFailure> {
        self.credentials_asked.lock().unwrap().push(credential);
        self.credentials
            .lock()
            .unwrap()
            .get(&credential)
            .cloned()
            .unwrap_or(Err(SecretFailure::NotFound))
    }

    async fn client_key(&self, server: &McpServerRow) -> Result<ClientKey, SecretFailure> {
        self.keys
            .lock()
            .unwrap()
            .get(&server.id)
            .cloned()
            .unwrap_or(Err(SecretFailure::NotFound))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TokenCall {
    ClientCredentials {
        client_id: String,
        secret: Option<String>,
        has_key: bool,
    },
    Exchange {
        subject: String,
        client_id: Option<String>,
    },
    IdJag {
        user: UserId,
        subject: String,
        client_id: String,
        has_key: bool,
    },
    JwtSigner {
        sub: String,
        kid: Option<String>,
        agent: Option<AgentId>,
    },
}

#[derive(Clone)]
pub(super) struct Tokens {
    result: Arc<Mutex<Result<&'static str, UpstreamTokenError>>>,
    calls: Arc<Mutex<Vec<TokenCall>>>,
}

impl Tokens {
    pub(super) fn new() -> Tokens {
        Tokens {
            result: Arc::new(Mutex::new(Ok("upstream-token"))),
            calls: Arc::default(),
        }
    }

    fn fail(&self, error: UpstreamTokenError) {
        *self.result.lock().unwrap() = Err(error);
    }

    fn calls(&self) -> Vec<TokenCall> {
        self.calls.lock().unwrap().clone()
    }

    fn answer(&self, call: TokenCall) -> Result<SecretValue, UpstreamTokenError> {
        self.calls.lock().unwrap().push(call);
        (*self.result.lock().unwrap()).map(SecretValue::new)
    }
}

impl UpstreamTokens for Tokens {
    async fn client_credentials(
        &self,
        _: &McpServerDef,
        client: &OAuthClientSecret,
    ) -> Result<SecretValue, UpstreamTokenError> {
        self.answer(TokenCall::ClientCredentials {
            client_id: client.client_id.clone(),
            secret: client.secret.as_ref().map(|s| s.expose().to_owned()),
            has_key: client.key.is_some(),
        })
    }

    async fn exchange(
        &self,
        _: &McpServerDef,
        subject: &SubjectToken,
        client: Option<&OAuthClientSecret>,
    ) -> Result<SecretValue, UpstreamTokenError> {
        self.answer(TokenCall::Exchange {
            subject: subject.value.expose().to_owned(),
            client_id: client.map(|c| c.client_id.clone()),
        })
    }

    async fn id_jag(
        &self,
        user: UserId,
        _: McpServerId,
        _: &McpServerDef,
        subject: &SubjectToken,
        client: &OAuthClientSecret,
    ) -> Result<SecretValue, UpstreamTokenError> {
        self.answer(TokenCall::IdJag {
            user,
            subject: subject.value.expose().to_owned(),
            client_id: client.client_id.clone(),
            has_key: client.key.is_some(),
        })
    }

    fn jwt_signer(
        &self,
        _: &McpServerDef,
        key: &ClientKey,
        sub: &str,
        agent: Option<AgentId>,
    ) -> Result<SecretValue, UpstreamTokenError> {
        self.answer(TokenCall::JwtSigner {
            sub: sub.to_owned(),
            kid: key.kid.clone(),
            agent,
        })
    }
}

type TokenAnswer = dyn Fn() -> Result<TokenOutcome, CredError> + Send + Sync;

#[derive(Clone)]
pub(super) struct Users {
    token: Arc<Mutex<Arc<TokenAnswer>>>,
    variables: Arc<Mutex<Resolved>>,
    asked: Arc<Mutex<Vec<UserId>>>,
}

impl Users {
    pub(super) fn new() -> Users {
        Users {
            token: Arc::new(Mutex::new(Arc::new(|| Ok(TokenOutcome::NoUserCredential)))),
            variables: Arc::default(),
            asked: Arc::default(),
        }
    }

    fn token_is(
        &self,
        answer: impl Fn() -> Result<TokenOutcome, CredError> + Send + Sync + 'static,
    ) {
        *self.token.lock().unwrap() = Arc::new(answer);
    }

    fn asked(&self) -> usize {
        self.asked.lock().unwrap().len()
    }
}

impl UserUpstream for Users {
    async fn token(
        &self,
        user: &CredentialUser,
        _: &ServerCredentials<'_>,
    ) -> Result<TokenOutcome, CredError> {
        self.asked.lock().unwrap().push(user.id);
        let answer = Arc::clone(&self.token.lock().unwrap());
        answer()
    }

    async fn variables(
        &self,
        _: &CredentialUser,
        _: &ServerCredentials<'_>,
    ) -> Result<Resolved, CredError> {
        Ok(self.variables.lock().unwrap().clone())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SubjectAsk {
    user: UserId,
    idp: Option<IdentityProviderId>,
    downstream: Option<String>,
}

#[derive(Clone)]
pub(super) struct Subjects {
    result: Arc<Mutex<Result<&'static str, SubjectError>>>,
    asks: Arc<Mutex<Vec<SubjectAsk>>>,
}

impl Subjects {
    pub(super) fn new() -> Subjects {
        Subjects {
            result: Arc::new(Mutex::new(Ok("subject-token"))),
            asks: Arc::default(),
        }
    }

    fn asks(&self) -> Vec<SubjectAsk> {
        self.asks.lock().unwrap().clone()
    }
}

impl ExchangeSubjects for Subjects {
    async fn subject(&self, request: &SubjectRequest<'_>) -> Result<SubjectToken, SubjectError> {
        self.asks.lock().unwrap().push(SubjectAsk {
            user: request.user,
            idp: request.idp,
            downstream: request.downstream.map(|token| token.expose().to_owned()),
        });
        self.result
            .lock()
            .unwrap()
            .clone()
            .map(|value| SubjectToken {
                value: SecretValue::new(value),
                token_type: TOKEN_TYPE.to_owned(),
            })
    }
}

#[derive(Clone, Default)]
pub(super) struct Directory;

impl CredentialUsers for Directory {
    async fn resolve(&self, user: UserId) -> Result<Option<CredentialUser>, UserCredentialError> {
        Ok(Some(CredentialUser {
            id: user,
            org: OrgId::new(Ulid::new()),
            email: None,
        }))
    }
}

type Resolver =
    ServerCredentialResolver<Secrets, McpUpstreamHeaders, Tokens, Users, Subjects, Directory>;

struct Rig {
    resolver: Resolver,
    secrets: Secrets,
    tokens: Tokens,
    users: Users,
    subjects: Subjects,
}

fn rig() -> Rig {
    let (secrets, tokens, users, subjects) = (
        Secrets::default(),
        Tokens::new(),
        Users::new(),
        Subjects::new(),
    );
    Rig {
        resolver: ServerCredentialResolver::new(
            secrets.clone(),
            McpUpstreamHeaders::new(),
            tokens.clone(),
            users.clone(),
            subjects.clone(),
            Directory,
        ),
        secrets,
        tokens,
        users,
        subjects,
    }
}

fn server(owner: Option<OrgId>, auth: UpstreamAuth) -> McpServerRow {
    McpServerRow {
        id: McpServerId::new(Ulid::new()),
        def: McpServerDef {
            owner_org: owner,
            name: "upstream".to_owned(),
            alias: None,
            short_prefix: None,
            transport: UpstreamTransport::Http,
            url: Some(Url::parse(SERVER_URL).unwrap()),
            protocol: ProtocolPin::Auto,
            stdio_spec: None,
            openapi_spec: None,
            auth,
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
    }
}

fn caller(
    user: Option<UserId>,
    via: AuthMethod,
    headers: &[(&str, &str)],
    consumed: &[&str],
) -> McpPrincipal {
    let base = World::new().principal();
    let mut map = HeaderMap::new();
    for (name, value) in headers {
        map.insert(
            HeaderName::from_bytes(name.as_bytes()).unwrap(),
            HeaderValue::from_str(value).unwrap(),
        );
    }
    McpPrincipal {
        principal: Arc::new(Principal { user, via, ..base }),
        access: Effective::default(),
        upstream_credential: None,
        consumed: consumed
            .iter()
            .map(|name| HeaderName::from_bytes(name.as_bytes()).unwrap())
            .collect::<HashSet<_>>(),
        headers: map,
        client_ip: None,
        agent: None,
    }
}

fn member() -> McpPrincipal {
    caller(
        Some(UserId::new(Ulid::new())),
        AuthMethod::VirtualKey,
        &[],
        &[],
    )
}

fn header(access: &ServerAccess, name: &str) -> Option<String> {
    access
        .credential
        .headers
        .iter()
        .find(|(candidate, _)| *candidate == name)
        .map(|(_, value)| value.expose().to_owned())
}

fn static_key() -> UpstreamAuth {
    UpstreamAuth::Static {
        scheme: StaticScheme::ApiKey,
        header_name: None,
    }
}

fn aws_auth() -> UpstreamAuth {
    UpstreamAuth::AwsSigv4 {
        region: "us-east-1".to_owned(),
        service: "bedrock-agentcore".to_owned(),
        role_arn: None,
        session_name: None,
    }
}

fn client_credentials(method: ClientAuthMethod) -> UpstreamAuth {
    UpstreamAuth::Oauth2ClientCredentials {
        token_url: Url::parse("https://idp.example.test/token").unwrap(),
        scopes: Vec::new(),
        audience: None,
        resource: None,
        token_endpoint_auth: method,
    }
}

fn authorization_code() -> UpstreamAuth {
    UpstreamAuth::Oauth2AuthorizationCode {
        discovery: DiscoveryMode::PerServer,
        dcr: DcrMode::None,
        identity_binding: IdentityBinding::default(),
        token_validation: Vec::new(),
    }
}

fn exchange() -> UpstreamAuth {
    UpstreamAuth::Oauth2TokenExchange {
        endpoint: Url::parse("https://idp.example.test/exchange").unwrap(),
        audience: "api://upstream".to_owned(),
        subject_token_type: TOKEN_TYPE.to_owned(),
        profile: ExchangeProfile::Rfc8693,
    }
}

fn id_jag() -> UpstreamAuth {
    UpstreamAuth::Oauth2IdJag {
        idp_token_endpoint: Url::parse("https://idp.example.test/token").unwrap(),
        resource_token_endpoint: Url::parse("https://as.example.test/token").unwrap(),
        resource: "https://mcp.example.test".to_owned(),
        audience: None,
        subject_source: SubjectSource::DownstreamToken,
        resource_client: ResourceClient {
            client_id: "resource-client".to_owned(),
            token_endpoint_auth: ClientAuthMethod::ClientSecretBasic,
        },
    }
}

fn jwt_signer_auth() -> UpstreamAuth {
    UpstreamAuth::JwtSigner {
        issuer: "https://gateway.example.test".to_owned(),
        audience: "https://mcp.example.test".to_owned(),
        ttl_secs: 60,
    }
}

fn signing_key(kid: Option<&str>) -> ServerSecret {
    ServerSecret::Key(ClientKey {
        pem: SecretValue::new("pem"),
        kid: kid.map(str::to_owned),
    })
}

/// A caller that is a service account: no user, so the account is the authenticated principal.
fn service_account_caller(account: ServiceAccountId, headers: &[(&str, &str)]) -> McpPrincipal {
    let mut caller = caller(None, AuthMethod::VirtualKey, headers, &[]);
    let base = Arc::unwrap_or_clone(caller.principal);
    caller.principal = Arc::new(Principal {
        service_account: Some(account),
        ..base
    });
    caller
}

fn user_variable(name: &str) -> McpVariable {
    McpVariable {
        name: name.to_owned(),
        scope: VarScope::User,
        secret: true,
        description: None,
    }
}

#[tokio::test]
async fn an_organization_server_never_borrows_the_host_identity_for_sigv4() {
    let rig = rig();
    let org = OrgId::new(Ulid::new());
    let private = server(Some(org), aws_auth());
    let result = rig.resolver.resolve(&member(), &private).await;
    assert_eq!(result.unwrap_err(), AccessIssue::Internal);

    let platform = server(None, aws_auth());
    let access = rig.resolver.resolve(&member(), &platform).await.unwrap();
    assert!(access.credential.signer.is_some());
    assert_eq!(access.credential.kind, CredentialSource::Platform);
    assert_eq!(access.scope, CredentialScope::Shared);
}

#[tokio::test]
async fn an_organization_sigv4_credential_without_keys_is_refused_whatever_the_secret_source_returns()
 {
    let rig = rig();
    let private = server(Some(OrgId::new(Ulid::new())), aws_auth());
    rig.secrets.give(
        &private,
        Ok(ServerSecret::Aws(AwsIdentity {
            keys: None,
            role_arn: Some("arn:aws:iam::1:role/r".to_owned()),
            external_id: None,
        })),
    );
    let result = rig.resolver.resolve(&member(), &private).await;
    assert_eq!(result.unwrap_err(), AccessIssue::Internal);
}

#[tokio::test]
async fn a_static_server_sends_its_own_key_and_is_shared_across_callers() {
    let rig = rig();
    let org = OrgId::new(Ulid::new());
    let private = server(Some(org), static_key());
    rig.secrets.give(
        &private,
        Ok(ServerSecret::Value(SecretValue::new("org-key"))),
    );
    let access = rig.resolver.resolve(&member(), &private).await.unwrap();
    assert_eq!(header(&access, "x-api-key").as_deref(), Some("org-key"));
    assert_eq!(access.credential.kind, CredentialSource::Org(org));
    assert_eq!(access.scope, CredentialScope::Shared);

    let platform = server(None, static_key());
    rig.secrets.give(
        &platform,
        Ok(ServerSecret::Value(SecretValue::new("platform-key"))),
    );
    let access = rig.resolver.resolve(&member(), &platform).await.unwrap();
    assert_eq!(access.credential.kind, CredentialSource::Platform);
}

#[tokio::test]
async fn a_stdio_catalog_is_never_shared_across_callers() {
    let rig = rig();
    let mut stdio = server(None, UpstreamAuth::None);
    stdio.def.transport = UpstreamTransport::Stdio;
    stdio.def.url = None;
    stdio.def.stdio_spec = Some(litellm_domain::ids::McpStdioSpecId::new(Ulid::new()));

    // The launch depends on the caller (per user and per session specs, request headers), and the
    // catalog cache must not hand one caller the listing of another's instance.
    let alice = member();
    let user = alice.principal.user.unwrap();
    let access = rig.resolver.resolve(&alice, &stdio).await.unwrap();
    assert_eq!(access.scope, CredentialScope::User(user));
    let nobody = caller(None, AuthMethod::VirtualKey, &[], &[]);
    let access = rig.resolver.resolve(&nobody, &stdio).await.unwrap();
    assert_eq!(access.scope, CredentialScope::Principal(nobody.digest()));

    let remote = server(None, UpstreamAuth::None);
    let access = rig.resolver.resolve(&alice, &remote).await.unwrap();
    assert_eq!(access.scope, CredentialScope::Shared);
}

#[tokio::test]
async fn a_static_server_without_a_usable_credential_is_unavailable_and_sends_nothing() {
    let rig = rig();
    let none = server(None, static_key());
    assert_eq!(
        rig.resolver.resolve(&member(), &none).await.unwrap_err(),
        AccessIssue::Internal
    );
    let unavailable = server(Some(OrgId::new(Ulid::new())), static_key());
    rig.secrets.give(&unavailable, Err(SecretFailure::NotFound));
    assert_eq!(
        rig.resolver
            .resolve(&member(), &unavailable)
            .await
            .unwrap_err(),
        AccessIssue::Internal
    );
    let wrong_kind = server(None, static_key());
    rig.secrets.give(
        &wrong_kind,
        Ok(ServerSecret::Aws(AwsIdentity {
            keys: None,
            role_arn: None,
            external_id: None,
        })),
    );
    assert_eq!(
        rig.resolver
            .resolve(&member(), &wrong_kind)
            .await
            .unwrap_err(),
        AccessIssue::Internal
    );
}

#[tokio::test]
async fn client_credentials_use_the_server_client_and_send_the_token_as_bearer() {
    let rig = rig();
    let row = server(
        Some(OrgId::new(Ulid::new())),
        client_credentials(ClientAuthMethod::ClientSecretBasic),
    );
    rig.secrets.give(
        &row,
        Ok(ServerSecret::Client {
            client_id: "client-1".to_owned(),
            secret: SecretValue::new("client-secret"),
        }),
    );
    let access = rig.resolver.resolve(&member(), &row).await.unwrap();
    assert_eq!(
        header(&access, "authorization").as_deref(),
        Some("Bearer upstream-token")
    );
    assert_eq!(access.scope, CredentialScope::Shared);
    assert_eq!(
        rig.tokens.calls(),
        [TokenCall::ClientCredentials {
            client_id: "client-1".to_owned(),
            secret: Some("client-secret".to_owned()),
            has_key: false,
        }]
    );
}

#[tokio::test]
async fn client_credentials_without_a_secret_or_linked_client_never_reach_the_token_endpoint() {
    let rig = rig();
    for method in [ClientAuthMethod::None, ClientAuthMethod::PrivateKeyJwt] {
        let row = server(None, client_credentials(method));
        rig.secrets.give(
            &row,
            Ok(ServerSecret::Key(ClientKey {
                pem: SecretValue::new("pem"),
                kid: None,
            })),
        );
        rig.secrets.give_client_key(&row, Ok(client_key()));
        assert_eq!(
            rig.resolver.resolve(&member(), &row).await.unwrap_err(),
            AccessIssue::Internal
        );
    }
    let basic = server(
        None,
        client_credentials(ClientAuthMethod::ClientSecretBasic),
    );
    assert_eq!(
        rig.resolver.resolve(&member(), &basic).await.unwrap_err(),
        AccessIssue::Internal
    );
    assert!(rig.tokens.calls().is_empty());
}

#[tokio::test]
async fn a_failing_token_endpoint_makes_the_server_unavailable() {
    let rig = rig();
    let row = server(None, client_credentials(ClientAuthMethod::ClientSecretPost));
    rig.secrets.give(
        &row,
        Ok(ServerSecret::Client {
            client_id: "c".to_owned(),
            secret: SecretValue::new("s"),
        }),
    );
    rig.tokens.fail(UpstreamTokenError::Unavailable);
    assert_eq!(
        rig.resolver.resolve(&member(), &row).await.unwrap_err(),
        AccessIssue::Internal
    );
}

#[tokio::test]
async fn a_byok_server_uses_the_callers_own_key_and_a_missing_key_needs_setup() {
    let rig = rig();
    let row = server(
        None,
        UpstreamAuth::Byok {
            scheme: StaticScheme::Bearer,
        },
    );
    let user = UserId::new(Ulid::new());
    let principal = caller(Some(user), AuthMethod::VirtualKey, &[], &[]);
    rig.users
        .token_is(|| Ok(TokenOutcome::Token(SecretValue::new("users-own-key"))));
    let access = rig.resolver.resolve(&principal, &row).await.unwrap();
    assert_eq!(
        header(&access, "authorization").as_deref(),
        Some("Bearer users-own-key")
    );
    assert_eq!(access.scope, CredentialScope::User(user));
    assert_eq!(access.credential.kind, CredentialSource::User(user));

    rig.users.token_is(|| {
        Ok(TokenOutcome::NeedsByok {
            setup_url: Url::parse("https://gw.example.test/connect").unwrap(),
        })
    });
    assert_eq!(
        rig.resolver.resolve(&principal, &row).await.unwrap_err(),
        AccessIssue::AuthRequired
    );
}

#[tokio::test]
async fn an_authorization_code_server_asks_for_authorization_when_the_user_has_no_token() {
    let rig = rig();
    let row = server(Some(OrgId::new(Ulid::new())), authorization_code());
    rig.users.token_is(|| {
        Ok(TokenOutcome::NeedsAuthorization {
            url: Url::parse("https://gw.example.test/authorize").unwrap(),
        })
    });
    assert_eq!(
        rig.resolver.resolve(&member(), &row).await.unwrap_err(),
        AccessIssue::AuthRequired
    );
    rig.users.token_is(|| Err(CredError::PrincipalMismatch));
    assert_eq!(
        rig.resolver.resolve(&member(), &row).await.unwrap_err(),
        AccessIssue::Internal
    );
}

#[tokio::test]
async fn a_caller_without_a_user_has_no_per_user_credential_and_the_store_is_not_asked() {
    let rig = rig();
    let row = server(
        None,
        UpstreamAuth::Byok {
            scheme: StaticScheme::Bearer,
        },
    );
    let service_account = caller(None, AuthMethod::VirtualKey, &[], &[]);
    assert_eq!(
        rig.resolver
            .resolve(&service_account, &row)
            .await
            .unwrap_err(),
        AccessIssue::AuthRequired
    );
    assert_eq!(rig.users.asked(), 0);
}

#[tokio::test]
async fn a_missing_user_variable_marks_the_server_auth_required_without_sending_the_placeholder() {
    let rig = rig();
    let mut row = server(None, UpstreamAuth::None);
    row.def
        .static_headers
        .insert("x-tenant".to_owned(), "${TENANT}".to_owned());
    row.variables = vec![user_variable("TENANT")];
    rig.users.token_is(|| {
        Ok(TokenOutcome::NeedsVariables {
            names: vec!["TENANT".to_owned()],
            setup_url: Url::parse("https://gw.example.test/connect").unwrap(),
        })
    });
    assert_eq!(
        rig.resolver.resolve(&member(), &row).await.unwrap_err(),
        AccessIssue::AuthRequired
    );

    rig.users.token_is(|| Ok(TokenOutcome::NoUserCredential));
    let user = UserId::new(Ulid::new());
    rig.users
        .variables
        .lock()
        .unwrap()
        .insert("TENANT".to_owned(), SecretValue::new("acme"));
    let principal = caller(Some(user), AuthMethod::VirtualKey, &[], &[]);
    let access = rig.resolver.resolve(&principal, &row).await.unwrap();
    assert_eq!(header(&access, "x-tenant").as_deref(), Some("acme"));
    assert_eq!(access.scope, CredentialScope::User(user));
}

#[tokio::test]
async fn an_unresolved_global_variable_is_a_server_fault_not_a_user_action() {
    let rig = rig();
    let mut row = server(None, UpstreamAuth::None);
    row.def
        .static_headers
        .insert("x-region".to_owned(), "${REGION}".to_owned());
    row.variables = vec![McpVariable {
        name: "REGION".to_owned(),
        scope: VarScope::Global,
        secret: false,
        description: None,
    }];
    assert_eq!(
        rig.resolver.resolve(&member(), &row).await.unwrap_err(),
        AccessIssue::Internal
    );
}

#[tokio::test]
async fn token_exchange_presents_the_downstream_token_as_subject() {
    let rig = rig();
    let row = server(None, exchange());
    let user = UserId::new(Ulid::new());
    let provider = IdentityProviderId::new(Ulid::new());
    let mut principal = caller(Some(user), AuthMethod::Jwt { provider }, &[], &[]);
    principal.upstream_credential = Some(SecretValue::new("downstream-idp-token"));
    let access = rig.resolver.resolve(&principal, &row).await.unwrap();
    assert_eq!(
        header(&access, "authorization").as_deref(),
        Some("Bearer upstream-token")
    );
    assert_eq!(access.scope, CredentialScope::User(user));
    assert_eq!(
        rig.subjects.asks(),
        [SubjectAsk {
            user,
            idp: Some(provider),
            downstream: Some("downstream-idp-token".to_owned()),
        }]
    );
    assert_eq!(
        rig.tokens.calls(),
        [TokenCall::Exchange {
            subject: "subject-token".to_owned(),
            client_id: None,
        }]
    );
}

#[tokio::test]
async fn a_virtual_key_has_no_identity_provider_for_the_stored_assertion() {
    let rig = rig();
    let row = server(None, exchange());
    let user = UserId::new(Ulid::new());
    let principal = caller(Some(user), AuthMethod::VirtualKey, &[], &[]);
    rig.resolver.resolve(&principal, &row).await.unwrap();
    assert_eq!(rig.subjects.asks()[0].idp, None);
}

#[tokio::test]
async fn token_exchange_failures_map_to_a_user_action_or_a_server_fault() {
    let rig = rig();
    let row = server(None, exchange());
    let principal = member();
    *rig.subjects.result.lock().unwrap() = Err(SubjectError::MissingSubject);
    assert_eq!(
        rig.resolver.resolve(&principal, &row).await.unwrap_err(),
        AccessIssue::AuthRequired
    );
    *rig.subjects.result.lock().unwrap() = Err(SubjectError::LicenseRequired);
    assert_eq!(
        rig.resolver.resolve(&principal, &row).await.unwrap_err(),
        AccessIssue::Internal
    );
    *rig.subjects.result.lock().unwrap() = Ok("subject-token");
    rig.tokens.fail(UpstreamTokenError::SubjectRejected);
    assert_eq!(
        rig.resolver.resolve(&principal, &row).await.unwrap_err(),
        AccessIssue::AuthRequired
    );
    rig.tokens.fail(UpstreamTokenError::Misconfigured);
    assert_eq!(
        rig.resolver.resolve(&principal, &row).await.unwrap_err(),
        AccessIssue::Internal
    );
    let no_user = caller(None, AuthMethod::VirtualKey, &[], &[]);
    assert_eq!(
        rig.resolver.resolve(&no_user, &row).await.unwrap_err(),
        AccessIssue::AuthRequired
    );
}

#[tokio::test]
async fn id_jag_signs_with_the_resource_client_id_when_the_credential_is_a_key() {
    let rig = rig();
    let row = server(Some(OrgId::new(Ulid::new())), id_jag());
    rig.secrets.give(
        &row,
        Ok(ServerSecret::Key(ClientKey {
            pem: SecretValue::new("pem"),
            kid: Some("k1".to_owned()),
        })),
    );
    let user = UserId::new(Ulid::new());
    let principal = caller(Some(user), AuthMethod::VirtualKey, &[], &[]);
    let access = rig.resolver.resolve(&principal, &row).await.unwrap();
    assert_eq!(access.scope, CredentialScope::User(user));
    assert_eq!(
        rig.tokens.calls(),
        [TokenCall::IdJag {
            user,
            subject: "subject-token".to_owned(),
            client_id: "resource-client".to_owned(),
            has_key: true,
        }]
    );
}

#[tokio::test]
async fn id_jag_refuses_a_credential_of_another_kind() {
    let rig = rig();
    let row = server(None, id_jag());
    rig.secrets
        .give(&row, Ok(ServerSecret::Value(SecretValue::new("api-key"))));
    assert_eq!(
        rig.resolver.resolve(&member(), &row).await.unwrap_err(),
        AccessIssue::Internal
    );
    assert!(rig.tokens.calls().is_empty());
}

#[tokio::test]
async fn passthrough_forwards_the_callers_upstream_authorization_but_never_a_gateway_credential() {
    let rig = rig();
    let row = server(None, UpstreamAuth::OauthDelegate { dcr_bridge: false });
    let user = UserId::new(Ulid::new());
    let delegated = caller(
        Some(user),
        AuthMethod::VirtualKey,
        &[
            ("authorization", "Bearer upstream-user-token"),
            ("x-litellm-api-key", "sk-gw"),
        ],
        &["x-litellm-api-key"],
    );
    let access = rig.resolver.resolve(&delegated, &row).await.unwrap();
    assert_eq!(
        header(&access, "authorization").as_deref(),
        Some("Bearer upstream-user-token")
    );
    assert_eq!(header(&access, "x-litellm-api-key"), None);
    assert_eq!(access.credential.kind, CredentialSource::Passthrough);
    assert!(matches!(access.scope, CredentialScope::Principal(_)));

    let gateway_bearer = caller(
        Some(user),
        AuthMethod::VirtualKey,
        &[("authorization", "Bearer sk-gateway-key")],
        &["authorization"],
    );
    let access = rig.resolver.resolve(&gateway_bearer, &row).await.unwrap();
    assert_eq!(header(&access, "authorization"), None);
}

#[tokio::test]
async fn forwarded_headers_and_caller_overrides_scope_the_catalog_to_the_caller() {
    let rig = rig();
    let mut forwarding = server(None, UpstreamAuth::None);
    forwarding.def.forward_headers = vec!["x-trace".to_owned()];
    let principal = caller(None, AuthMethod::VirtualKey, &[("x-trace", "t-1")], &[]);
    let access = rig.resolver.resolve(&principal, &forwarding).await.unwrap();
    assert_eq!(header(&access, "x-trace").as_deref(), Some("t-1"));
    assert_eq!(access.scope, CredentialScope::Principal(principal.digest()));

    let plain = server(None, UpstreamAuth::None);
    let access = rig.resolver.resolve(&principal, &plain).await.unwrap();
    assert_eq!(access.scope, CredentialScope::Shared);
    assert!(access.credential.headers.is_empty());
}

#[tokio::test]
async fn a_server_without_a_url_carries_no_credential_at_all() {
    let rig = rig();
    let mut stdio = server(None, UpstreamAuth::None);
    stdio.def.url = None;
    let access = rig.resolver.resolve(&member(), &stdio).await.unwrap();
    assert!(access.credential.headers.is_empty());

    let mut keyed = server(None, static_key());
    keyed.def.url = None;
    rig.secrets
        .give(&keyed, Ok(ServerSecret::Value(SecretValue::new("k"))));
    assert_eq!(
        rig.resolver.resolve(&member(), &keyed).await.unwrap_err(),
        AccessIssue::Internal
    );
}

struct UnusedRepo;

impl CredentialRepo for UnusedRepo {
    async fn insert(&self, _: &NewCredential) -> Result<u64, CredentialRepoError> {
        Err(CredentialRepoError::Db("not used".to_owned()))
    }

    async fn replace_sealed(
        &self,
        _: CredentialId,
        _: u64,
        _: &CredentialOwner,
        _: &SealedRecord,
    ) -> Result<u64, CredentialRepoError> {
        Err(CredentialRepoError::Db("not used".to_owned()))
    }
}

struct Rows(Vec<CredentialRow>);

impl CredentialRows for Rows {
    fn row(&self, id: CredentialId) -> Option<CredentialRow> {
        self.0.iter().find(|row| row.id == id).cloned()
    }
}

struct Refs;

impl SecretResolver for Refs {
    fn resolve(
        &self,
        r: &SecretRef,
    ) -> impl Future<Output = Result<SecretValue, SecretError>> + Send {
        let result = match r {
            SecretRef::Env { var } if var == "MCP_SERVER_SECRET_REF" => {
                Ok(SecretValue::new("resolved-value"))
            }
            _ => Err(SecretError::NotFound),
        };
        std::future::ready(result)
    }
}

fn kek() -> KekId {
    KekId("kek-1".to_owned())
}

fn ring() -> Arc<KeyRing> {
    let mut material = Zeroizing::new([0u8; 32]);
    OsRng.fill_bytes(&mut *material);
    let encoded = base64::engine::general_purpose::STANDARD.encode(*material);
    Arc::new(KeyRing::from_material(kek(), SecretValue::new(encoded)).unwrap())
}

struct Store {
    opener: CredentialServerSecrets<UnusedRepo, Arc<KeyRing>, Refs, Rows>,
    ring: Arc<KeyRing>,
    rows: Vec<CredentialRow>,
}

impl Store {
    fn credential(
        &mut self,
        owner_org: Option<OrgId>,
        owner_user: Option<UserId>,
        kind: CredentialKind,
        payload: &str,
    ) -> CredentialId {
        let id = CredentialId::new(Ulid::new());
        self.rows.push(CredentialRow {
            id,
            owner_org,
            owner_user_id: owner_user,
            name: id.to_string(),
            kind,
            allowed_provider: None,
            allowed_origins: Vec::new(),
            sealed: self
                .ring
                .seal(&kek(), &credential_aad(id), payload.as_bytes())
                .unwrap(),
            version: 1,
        });
        id
    }

    fn allow_origins(&mut self, id: CredentialId, origins: &[&str]) {
        let row = self.rows.iter_mut().find(|row| row.id == id).unwrap();
        row.allowed_origins = origins.iter().map(|origin| (*origin).to_owned()).collect();
    }

    fn open(&mut self) {
        let service = Arc::new(CredentialService::new(
            UnusedRepo,
            Arc::clone(&self.ring),
            Arc::new(PlaintextCache::new(Duration::from_secs(60), 16)),
        ));
        self.opener = CredentialServerSecrets::new(service, Refs, Rows(self.rows.clone()));
    }
}

fn store() -> Store {
    let ring = ring();
    let service = Arc::new(CredentialService::new(
        UnusedRepo,
        Arc::clone(&ring),
        Arc::new(PlaintextCache::new(Duration::from_secs(60), 16)),
    ));
    Store {
        opener: CredentialServerSecrets::new(service, Refs, Rows(Vec::new())),
        ring,
        rows: Vec::new(),
    }
}

fn with_credential(mut row: McpServerRow, id: CredentialId) -> McpServerRow {
    row.credential_id = Some(id);
    row
}

const API_KEY: &str = r#"{"api_key":"stored-key"}"#;
const AWS_KEYS: &str = r#"{"access_key_id":"AKIDEXAMPLE","secret_access_key":"aws-secret"}"#;
const AWS_AMBIENT: &str = r#"{"role_arn":"arn:aws:iam::1:role/r"}"#;
const CLIENT: &str = r#"{"token_endpoint":"https://idp.example.test/token","client_id":"client-1","client_secret":"client-secret"}"#;
const REFERENCE_KEY: &str = r#"{"api_key":"secret://env/MCP_SERVER_SECRET_REF"}"#;
const VARIABLES: &str = r#"{"values":{"REGION":"eu-west"}}"#;
const REFERENCE_VARIABLES: &str = r#"{"values":{"REGION":"secret://env/MCP_SERVER_SECRET_REF"}}"#;

#[tokio::test]
async fn a_server_opens_only_a_credential_of_its_own_owner() {
    let mut store = store();
    let (org_a, org_b) = (OrgId::new(Ulid::new()), OrgId::new(Ulid::new()));
    let platform_cred = store.credential(None, None, CredentialKind::ApiKey, API_KEY);
    let a_cred = store.credential(Some(org_a), None, CredentialKind::ApiKey, API_KEY);
    store.open();
    let open = |row: McpServerRow| {
        let opener = &store.opener;
        async move { opener.open(&row).await }
    };

    let opened = open(with_credential(server(Some(org_a), static_key()), a_cred)).await;
    assert!(matches!(opened, Ok(ServerSecret::Value(value)) if value.expose() == "stored-key"));
    let opened = open(with_credential(server(None, static_key()), platform_cred)).await;
    assert!(matches!(opened, Ok(ServerSecret::Value(_))));

    for refused in [
        with_credential(server(Some(org_a), static_key()), platform_cred),
        with_credential(server(Some(org_b), static_key()), a_cred),
        with_credential(server(None, static_key()), a_cred),
        with_credential(server(None, static_key()), CredentialId::new(Ulid::new())),
    ] {
        assert!(matches!(open(refused).await, Err(SecretFailure::NotFound)));
    }
    assert!(matches!(
        open(server(Some(org_a), static_key())).await,
        Ok(ServerSecret::None)
    ));
}

#[tokio::test]
async fn external_references_resolve_for_platform_servers_only() {
    let mut store = store();
    let org = OrgId::new(Ulid::new());
    let platform_ref = store.credential(None, None, CredentialKind::ApiKey, REFERENCE_KEY);
    let org_ref = store.credential(Some(org), None, CredentialKind::ApiKey, REFERENCE_KEY);
    store.open();
    let opened = store
        .opener
        .open(&with_credential(server(None, static_key()), platform_ref))
        .await;
    assert!(matches!(opened, Ok(ServerSecret::Value(value)) if value.expose() == "resolved-value"));
    let refused = store
        .opener
        .open(&with_credential(server(Some(org), static_key()), org_ref))
        .await;
    assert!(matches!(refused, Err(SecretFailure::Invalid)));
}

#[tokio::test]
async fn aws_credentials_open_with_keys_and_an_organization_one_needs_them() {
    let mut store = store();
    let org = OrgId::new(Ulid::new());
    let org_keys = store.credential(Some(org), None, CredentialKind::Aws, AWS_KEYS);
    let org_ambient = store.credential(Some(org), None, CredentialKind::Aws, AWS_AMBIENT);
    let platform_ambient = store.credential(None, None, CredentialKind::Aws, AWS_AMBIENT);
    store.open();
    let opened = store
        .opener
        .open(&with_credential(server(Some(org), aws_auth()), org_keys))
        .await;
    assert!(matches!(
        opened,
        Ok(ServerSecret::Aws(AwsIdentity { keys: Some(keys), .. })) if keys.access_key_id == "AKIDEXAMPLE"
    ));
    let refused = store
        .opener
        .open(&with_credential(server(Some(org), aws_auth()), org_ambient))
        .await;
    assert!(matches!(refused, Err(SecretFailure::Invalid)));
    let platform = store
        .opener
        .open(&with_credential(server(None, aws_auth()), platform_ambient))
        .await;
    assert!(matches!(
        platform,
        Ok(ServerSecret::Aws(AwsIdentity {
            keys: None,
            role_arn: Some(_),
            ..
        }))
    ));
}

#[tokio::test]
async fn client_and_key_credentials_open_and_other_kinds_are_refused() {
    let mut store = store();
    let client = store.credential(None, None, CredentialKind::OauthClientCredentials, CLIENT);
    let key = store.credential(
        None,
        None,
        CredentialKind::OauthPrivateKey,
        r#"{"private_key_pem":"-----BEGIN PRIVATE KEY-----","key_id":"k1"}"#,
    );
    let device = store.credential(
        None,
        None,
        CredentialKind::IntegrationSecret,
        r#"{"values":{"token":"x"}}"#,
    );
    store.open();
    let opened = store
        .opener
        .open(&with_credential(
            server(
                None,
                client_credentials(ClientAuthMethod::ClientSecretBasic),
            ),
            client,
        ))
        .await;
    assert!(matches!(
        opened,
        Ok(ServerSecret::Client { client_id, secret }) if client_id == "client-1" && secret.expose() == "client-secret"
    ));
    let opened = store
        .opener
        .open(&with_credential(server(None, id_jag()), key))
        .await;
    assert!(matches!(
        opened,
        Ok(ServerSecret::Key(key)) if key.kid.as_deref() == Some("k1")
    ));
    let refused = store
        .opener
        .open(&with_credential(server(None, static_key()), device))
        .await;
    assert!(matches!(refused, Err(SecretFailure::Invalid)));
}

#[tokio::test]
async fn a_personal_credential_is_never_a_server_credential() {
    let mut store = store();
    let org = OrgId::new(Ulid::new());
    let personal = store.credential(
        Some(org),
        Some(UserId::new(Ulid::new())),
        CredentialKind::ApiKey,
        API_KEY,
    );
    store.open();
    let refused = store
        .opener
        .open(&with_credential(server(Some(org), static_key()), personal))
        .await;
    assert!(matches!(refused, Err(SecretFailure::NotFound)));
}

#[derive(Clone, Default)]
struct RecordingHeaders(Arc<Mutex<Vec<bool>>>);

impl UpstreamHeaders for RecordingHeaders {
    fn build(
        &self,
        _: &HeaderRequest<'_>,
        secret: &UpstreamSecret,
        _: &InboundHeaders,
    ) -> Result<BuiltHeaders, HeaderBuildFailure> {
        let ambient = matches!(secret, UpstreamSecret::Aws(identity) if identity.keys.is_none());
        self.0.lock().unwrap().push(ambient);
        Ok(BuiltHeaders {
            headers: OutboundHeaders::default(),
            signer: None,
        })
    }
}

#[tokio::test]
async fn an_organization_server_without_a_credential_never_asks_for_the_host_identity() {
    let headers = RecordingHeaders::default();
    let resolver = ServerCredentialResolver::new(
        Secrets::default(),
        headers.clone(),
        Tokens::new(),
        Users::new(),
        Subjects::new(),
        Directory,
    );
    let private = server(Some(OrgId::new(Ulid::new())), aws_auth());
    assert_eq!(
        resolver.resolve(&member(), &private).await.unwrap_err(),
        AccessIssue::Internal
    );
    assert!(headers.0.lock().unwrap().is_empty());

    let platform = server(None, aws_auth());
    resolver.resolve(&member(), &platform).await.unwrap();
    assert_eq!(*headers.0.lock().unwrap(), [true]);
}

#[tokio::test]
async fn a_saml_login_without_a_refresh_token_asks_the_user_to_authenticate_and_says_why() {
    let rig = rig();
    let row = server(None, exchange());
    *rig.subjects.result.lock().unwrap() = Err(SubjectError::SamlLogin);
    let (logs, _guard) = capture_logs();
    assert_eq!(
        rig.resolver.resolve(&member(), &row).await.unwrap_err(),
        AccessIssue::AuthRequired
    );
    let text = logs.text();
    assert!(
        text.contains("mcp_auth_required") && text.contains("SAML"),
        "the reason is stated: {text}"
    );
}

fn linked(mut row: McpServerRow, client_id: &str, key: bool) -> McpServerRow {
    row.oauth_client = Some(LinkedOAuthClient {
        client_id: client_id.to_owned(),
        auth_method: if key {
            ClientAuthMethod::PrivateKeyJwt
        } else {
            ClientAuthMethod::None
        },
        credential_id: key.then(|| CredentialId::new(Ulid::new())),
    });
    row
}

fn client_key() -> ClientKey {
    ClientKey {
        pem: SecretValue::new("pem"),
        kid: None,
    }
}

#[tokio::test]
async fn private_key_jwt_and_none_take_the_client_id_from_the_linked_client() {
    let rig = rig();
    let signed = linked(
        server(
            Some(OrgId::new(Ulid::new())),
            client_credentials(ClientAuthMethod::PrivateKeyJwt),
        ),
        "linked-id",
        true,
    );
    rig.secrets.give_client_key(&signed, Ok(client_key()));
    rig.resolver.resolve(&member(), &signed).await.unwrap();
    let public = linked(
        server(None, client_credentials(ClientAuthMethod::None)),
        "public-id",
        false,
    );
    rig.resolver.resolve(&member(), &public).await.unwrap();
    assert_eq!(
        rig.tokens.calls(),
        [
            TokenCall::ClientCredentials {
                client_id: "linked-id".to_owned(),
                secret: None,
                has_key: true,
            },
            TokenCall::ClientCredentials {
                client_id: "public-id".to_owned(),
                secret: None,
                has_key: false,
            },
        ]
    );
}

#[tokio::test]
async fn a_missing_linked_client_or_key_is_a_configuration_error_and_no_token_is_asked_for() {
    let rig = rig();
    let unlinked = server(
        Some(OrgId::new(Ulid::new())),
        client_credentials(ClientAuthMethod::PrivateKeyJwt),
    );
    rig.secrets.give_client_key(&unlinked, Ok(client_key()));
    let unreadable = linked(
        server(
            Some(OrgId::new(Ulid::new())),
            client_credentials(ClientAuthMethod::PrivateKeyJwt),
        ),
        "linked-id",
        true,
    );
    rig.secrets
        .give_client_key(&unreadable, Err(SecretFailure::Invalid));
    let public = server(None, client_credentials(ClientAuthMethod::None));
    let (logs, _guard) = capture_logs();
    for row in [&unlinked, &unreadable, &public] {
        assert_eq!(
            rig.resolver.resolve(&member(), row).await.unwrap_err(),
            AccessIssue::Internal
        );
    }
    assert!(rig.tokens.calls().is_empty());
    assert!(logs.text().contains("mcp_client_key_unavailable"));
}

fn global_variable(name: &str) -> McpVariable {
    McpVariable {
        name: name.to_owned(),
        scope: VarScope::Global,
        secret: true,
        description: None,
    }
}

fn with_header(mut row: McpServerRow, name: &str, template: &str) -> McpServerRow {
    row.def
        .static_headers
        .insert(name.to_owned(), template.to_owned());
    row
}

fn values(pairs: &[(&str, &str)]) -> Resolved {
    pairs
        .iter()
        .map(|(name, value)| ((*name).to_owned(), SecretValue::new(*value)))
        .collect()
}

#[tokio::test]
async fn a_global_variable_takes_its_value_from_the_servers_variables_credential() {
    let rig = rig();
    let mut row = with_header(
        server(Some(OrgId::new(Ulid::new())), UpstreamAuth::None),
        "x-region",
        "${REGION}",
    );
    row.variables = vec![global_variable("REGION")];
    row.variables_credential_id = Some(CredentialId::new(Ulid::new()));
    rig.secrets.give_globals(
        &row,
        Ok(values(&[("REGION", "eu-west"), ("UNDECLARED", "x")])),
    );
    let access = rig.resolver.resolve(&member(), &row).await.unwrap();
    assert_eq!(header(&access, "x-region").as_deref(), Some("eu-west"));
    assert_eq!(rig.secrets.globals_asked(), [row.id]);
}

#[tokio::test]
async fn an_unset_or_unreadable_global_variable_keeps_the_server_unavailable() {
    let rig = rig();
    let mut unset = with_header(server(None, UpstreamAuth::None), "x-region", "${REGION}");
    unset.variables = vec![global_variable("REGION")];
    assert_eq!(
        rig.resolver.resolve(&member(), &unset).await.unwrap_err(),
        AccessIssue::Internal
    );
    let mut unreadable = unset.clone();
    unreadable.id = McpServerId::new(Ulid::new());
    unreadable.variables_credential_id = Some(CredentialId::new(Ulid::new()));
    for failure in [
        SecretFailure::NotFound,
        SecretFailure::Invalid,
        SecretFailure::Unavailable,
    ] {
        rig.secrets.give_globals(&unreadable, Err(failure));
        assert_eq!(
            rig.resolver
                .resolve(&member(), &unreadable)
                .await
                .unwrap_err(),
            AccessIssue::Internal
        );
    }
}

#[tokio::test]
async fn a_global_value_never_replaces_what_the_user_set() {
    let rig = rig();
    let mut row = with_header(server(None, UpstreamAuth::None), "x-tenant", "${TENANT}");
    row.variables = vec![user_variable("TENANT")];
    row.variables_credential_id = Some(CredentialId::new(Ulid::new()));
    rig.secrets
        .give_globals(&row, Ok(values(&[("TENANT", "platform")])));
    rig.users
        .variables
        .lock()
        .unwrap()
        .insert("TENANT".to_owned(), SecretValue::new("acme"));
    rig.users.token_is(|| Ok(TokenOutcome::NoUserCredential));
    let access = rig.resolver.resolve(&member(), &row).await.unwrap();
    assert_eq!(header(&access, "x-tenant").as_deref(), Some("acme"));
}

#[tokio::test]
async fn a_virtual_key_caller_gets_auth_required_for_a_stored_assertion_and_the_reason_is_stated() {
    let rig = rig();
    let row = server(None, id_jag());
    *rig.subjects.result.lock().unwrap() = Err(SubjectError::NoLoginProvider);
    let (logs, _guard) = capture_logs();
    assert_eq!(
        rig.resolver.resolve(&member(), &row).await.unwrap_err(),
        AccessIssue::AuthRequired
    );
    let text = logs.text();
    assert!(
        text.contains("mcp_auth_required")
            && text.contains("virtual key")
            && text.contains("an IdP login is needed"),
        "the reason is stated: {text}"
    );
    assert!(
        SubjectError::NoLoginProvider
            .to_string()
            .starts_with("an IdP login is needed"),
        "the error itself says what the caller must do"
    );
    assert!(rig.tokens.calls().is_empty(), "nothing is asked of the IdP");
}

#[tokio::test]
async fn a_variables_credential_opens_only_for_its_owner_its_kind_and_an_allowed_origin() {
    let mut store = store();
    let org = OrgId::new(Ulid::new());
    let platform = store.credential(None, None, CredentialKind::IntegrationSecret, VARIABLES);
    let own = store.credential(
        Some(org),
        None,
        CredentialKind::IntegrationSecret,
        VARIABLES,
    );
    let personal = store.credential(
        Some(org),
        Some(UserId::new(Ulid::new())),
        CredentialKind::IntegrationSecret,
        VARIABLES,
    );
    let elsewhere = store.credential(None, None, CredentialKind::IntegrationSecret, VARIABLES);
    let wrong_kind = store.credential(None, None, CredentialKind::ApiKey, API_KEY);
    let referenced = store.credential(
        Some(org),
        None,
        CredentialKind::IntegrationSecret,
        REFERENCE_VARIABLES,
    );
    for id in [platform, own, personal, wrong_kind, referenced] {
        store.allow_origins(id, &["https://mcp.example.test"]);
    }
    store.allow_origins(elsewhere, &["https://hooks.example.org"]);
    store.open();
    let open = |owner: Option<OrgId>, id: Option<CredentialId>| {
        let mut row = server(owner, UpstreamAuth::None);
        row.variables_credential_id = id;
        let opener = &store.opener;
        async move { opener.global_values(&row).await }
    };

    for (owner, id) in [(None, platform), (Some(org), own)] {
        let opened = open(owner, Some(id)).await.unwrap();
        assert_eq!(opened.len(), 1);
        assert_eq!(opened["REGION"].expose(), "eu-west");
    }
    assert!(open(Some(org), None).await.unwrap().is_empty());
    for (owner, id) in [
        (Some(org), platform),
        (None, own),
        (Some(org), personal),
        (None, elsewhere),
        (None, CredentialId::new(Ulid::new())),
    ] {
        assert!(matches!(
            open(owner, Some(id)).await,
            Err(SecretFailure::NotFound)
        ));
    }
    assert!(matches!(
        open(None, Some(wrong_kind)).await,
        Err(SecretFailure::Invalid)
    ));
    assert!(
        matches!(
            open(Some(org), Some(referenced)).await,
            Err(SecretFailure::Invalid)
        ),
        "an organization's variables cannot name an external secret"
    );
}

#[tokio::test]
async fn a_linked_client_key_opens_only_for_the_server_owner_and_the_private_key_kind() {
    const KEY: &str = r#"{"private_key_pem":"-----BEGIN PRIVATE KEY-----","key_id":"k1"}"#;
    let mut store = store();
    let org = OrgId::new(Ulid::new());
    let own = store.credential(Some(org), None, CredentialKind::OauthPrivateKey, KEY);
    let platform = store.credential(None, None, CredentialKind::OauthPrivateKey, KEY);
    let personal = store.credential(
        Some(org),
        Some(UserId::new(Ulid::new())),
        CredentialKind::OauthPrivateKey,
        KEY,
    );
    let client = store.credential(
        Some(org),
        None,
        CredentialKind::OauthClientCredentials,
        CLIENT,
    );
    store.open();
    let open = |owner: Option<OrgId>, id: Option<CredentialId>| {
        let mut row = linked(
            server(owner, client_credentials(ClientAuthMethod::PrivateKeyJwt)),
            "linked-id",
            true,
        );
        if let Some(client) = row.oauth_client.as_mut() {
            client.credential_id = id;
        }
        let opener = &store.opener;
        async move { opener.client_key(&row).await }
    };

    for (owner, id) in [(Some(org), own), (None, platform)] {
        let key = open(owner, Some(id)).await.unwrap();
        assert_eq!(key.kid.as_deref(), Some("k1"));
        assert_eq!(key.pem.expose(), "-----BEGIN PRIVATE KEY-----");
    }
    for (owner, id) in [
        (None, Some(own)),
        (Some(org), Some(platform)),
        (Some(org), Some(personal)),
        (Some(org), Some(CredentialId::new(Ulid::new()))),
        (Some(org), None),
    ] {
        assert!(matches!(
            open(owner, id).await,
            Err(SecretFailure::NotFound)
        ));
    }
    assert!(matches!(
        open(Some(org), Some(client)).await,
        Err(SecretFailure::Invalid)
    ));
}

fn user_of(principal: &McpPrincipal) -> UserId {
    principal.principal.user.unwrap()
}

#[tokio::test]
async fn a_jwt_signer_server_signs_for_the_authenticated_user_and_sends_it_as_bearer() {
    let rig = rig();
    let row = server(None, jwt_signer_auth());
    rig.secrets.give(&row, Ok(signing_key(Some("key-1"))));
    let caller = member();
    let access = rig.resolver.resolve(&caller, &row).await.unwrap();
    assert_eq!(
        header(&access, "authorization").as_deref(),
        Some("Bearer upstream-token")
    );
    assert_eq!(access.credential.kind, CredentialSource::Platform);
    assert_eq!(access.scope, CredentialScope::User(user_of(&caller)));
    assert_eq!(
        rig.tokens.calls(),
        [TokenCall::JwtSigner {
            sub: user_of(&caller).to_string(),
            kid: Some("key-1".to_owned()),
            agent: None,
        }]
    );
}

#[tokio::test]
async fn a_jwt_signer_server_of_an_organization_signs_with_the_organizations_own_credential() {
    let rig = rig();
    let org = OrgId::new(Ulid::new());
    let row = server(Some(org), jwt_signer_auth());
    rig.secrets.give(&row, Ok(signing_key(Some("org-key"))));
    let access = rig.resolver.resolve(&member(), &row).await.unwrap();
    assert_eq!(access.credential.kind, CredentialSource::Org(org));
}

#[tokio::test]
async fn a_service_account_is_the_subject_and_its_catalog_is_not_shared() {
    let rig = rig();
    let row = server(None, jwt_signer_auth());
    rig.secrets.give(&row, Ok(signing_key(Some("key-1"))));
    let account = ServiceAccountId::new(Ulid::new());
    let access = rig
        .resolver
        .resolve(&service_account_caller(account, &[]), &row)
        .await
        .unwrap();
    assert!(matches!(access.scope, CredentialScope::Principal(_)));
    assert_eq!(
        rig.tokens.calls(),
        [TokenCall::JwtSigner {
            sub: account.to_string(),
            kid: Some("key-1".to_owned()),
            agent: None,
        }]
    );
}

#[tokio::test]
async fn in_an_agent_session_the_signer_names_the_agent_and_the_catalog_is_not_the_users() {
    let rig = rig();
    let row = server(None, jwt_signer_auth());
    rig.secrets.give(&row, Ok(signing_key(Some("key-1"))));
    let agent = AgentId::new(Ulid::new());
    let mut in_session = member();
    in_session.agent = Some(agent);
    let access = rig.resolver.resolve(&in_session, &row).await.unwrap();
    assert_eq!(
        header(&access, "authorization").as_deref(),
        Some("Bearer upstream-token")
    );
    assert_eq!(
        access.scope,
        CredentialScope::Principal(in_session.digest())
    );
    assert_ne!(
        access.scope,
        CredentialScope::User(user_of(&in_session)),
        "a token that names the agent is not the user's own"
    );
    assert_eq!(
        rig.tokens.calls(),
        [TokenCall::JwtSigner {
            sub: user_of(&in_session).to_string(),
            kid: Some("key-1".to_owned()),
            agent: Some(agent),
        }]
    );
}

#[tokio::test]
async fn a_client_supplied_agent_never_reaches_the_signer() {
    let rig = rig();
    let mut row = server(None, jwt_signer_auth());
    row.def.forward_headers = vec!["x-litellm-agent-id".to_owned()];
    rig.secrets.give(&row, Ok(signing_key(Some("key-1"))));
    let forged = AgentId::new(Ulid::new()).to_string();
    let hostile = caller(
        Some(UserId::new(Ulid::new())),
        AuthMethod::VirtualKey,
        &[
            ("x-litellm-agent-id", forged.as_str()),
            ("x-agent-id", forged.as_str()),
            ("x-jwt-act", forged.as_str()),
        ],
        &[],
    );
    let access = rig.resolver.resolve(&hostile, &row).await.unwrap();
    assert_eq!(access.scope, CredentialScope::User(user_of(&hostile)));
    assert_eq!(
        rig.tokens.calls(),
        [TokenCall::JwtSigner {
            sub: user_of(&hostile).to_string(),
            kid: Some("key-1".to_owned()),
            agent: None,
        }],
        "only the agent the gateway resolved for the session is signed for"
    );
}

#[tokio::test]
async fn a_caller_with_no_identity_gets_no_token() {
    let rig = rig();
    let row = server(None, jwt_signer_auth());
    rig.secrets.give(&row, Ok(signing_key(Some("key-1"))));
    let nobody = caller(None, AuthMethod::VirtualKey, &[], &[]);
    assert_eq!(
        rig.resolver.resolve(&nobody, &row).await.unwrap_err(),
        AccessIssue::Internal
    );
    assert!(rig.tokens.calls().is_empty());
}

#[tokio::test]
async fn client_headers_cannot_set_the_subject_or_replace_the_signed_token() {
    let rig = rig();
    let mut row = server(None, jwt_signer_auth());
    row.def.alias = Some("up".to_owned());
    row.def.forward_headers = vec!["x-trace".to_owned()];
    row.allow_caller_credential_override = true;
    rig.secrets.give(&row, Ok(signing_key(Some("key-1"))));
    let hostile = caller(
        Some(UserId::new(Ulid::new())),
        AuthMethod::VirtualKey,
        &[
            ("authorization", "Bearer forged"),
            ("x-mcp-up-authorization", "Bearer forged-override"),
            ("x-jwt-sub", "admin"),
            ("x-jwt-act", "someone-else"),
            ("x-jwt-aud", "https://other.example.test"),
            ("x-trace", "t-1"),
        ],
        &[],
    );
    let access = rig.resolver.resolve(&hostile, &row).await.unwrap();
    assert_eq!(
        header(&access, "authorization").as_deref(),
        Some("Bearer upstream-token")
    );
    assert_eq!(header(&access, "x-trace").as_deref(), Some("t-1"));
    assert_eq!(header(&access, "x-jwt-sub"), None);
    assert_eq!(
        rig.tokens.calls(),
        [TokenCall::JwtSigner {
            sub: user_of(&hostile).to_string(),
            kid: Some("key-1".to_owned()),
            agent: None,
        }]
    );
}

#[tokio::test]
async fn a_jwt_signer_server_that_cannot_sign_refuses_and_sends_nothing() {
    let rig = rig();
    let row = server(None, jwt_signer_auth());
    for secret in [
        Ok(ServerSecret::None),
        Ok(ServerSecret::Value(SecretValue::new("api-key"))),
        Err(SecretFailure::NotFound),
        Err(SecretFailure::Unavailable),
    ] {
        rig.secrets.give(&row, secret);
        assert_eq!(
            rig.resolver.resolve(&member(), &row).await.unwrap_err(),
            AccessIssue::Internal
        );
    }
    assert!(rig.tokens.calls().is_empty());

    rig.secrets.give(&row, Ok(signing_key(Some("key-1"))));
    rig.tokens.fail(UpstreamTokenError::Misconfigured);
    assert_eq!(
        rig.resolver.resolve(&member(), &row).await.unwrap_err(),
        AccessIssue::Internal
    );
}

fn rsa_pem() -> String {
    use rsa::pkcs8::{EncodePrivateKey, LineEnding};
    rsa::RsaPrivateKey::new(&mut rsa::rand_core::OsRng, 2048)
        .unwrap()
        .to_pkcs8_pem(LineEnding::LF)
        .unwrap()
        .to_string()
}

fn pem_key(pem: &str, kid: Option<&str>) -> ServerSecret {
    ServerSecret::Key(ClientKey {
        pem: SecretValue::new(pem),
        kid: kid.map(str::to_owned),
    })
}

fn kids(keys: &[serde_json::Value]) -> Vec<&str> {
    keys.iter()
        .map(|key| key["kid"].as_str().unwrap())
        .collect()
}

#[tokio::test]
async fn the_published_keys_are_the_public_halves_of_the_active_platform_signers() {
    let secrets = Secrets::default();
    let (pem_one, pem_two) = (rsa_pem(), rsa_pem());
    let one = server(None, jwt_signer_auth());
    let two = server(None, jwt_signer_auth());
    secrets.give(&one, Ok(pem_key(&pem_one, Some("key-1"))));
    secrets.give(&two, Ok(pem_key(&pem_two, Some("key-2"))));

    let mut disabled = server(None, jwt_signer_auth());
    disabled.def.approval_status = ApprovalStatus::Disabled;
    secrets.give(&disabled, Ok(pem_key(&rsa_pem(), Some("disabled-key"))));
    let organization = server(Some(OrgId::new(Ulid::new())), jwt_signer_auth());
    secrets.give(&organization, Ok(pem_key(&rsa_pem(), Some("org-key"))));
    let static_server = server(None, static_key());
    secrets.give(&static_server, Ok(pem_key(&rsa_pem(), Some("static-key"))));

    let keys = published_signing_keys(
        &secrets,
        &[one, disabled, organization, static_server, two],
        &[],
    )
    .await;
    assert_eq!(kids(&keys), ["key-1", "key-2"]);
    for key in &keys {
        assert_eq!(key["kty"], "RSA");
        assert_eq!(key["alg"], "RS256");
        assert_eq!(key["use"], "sig");
        for private in ["d", "p", "q", "dp", "dq", "qi"] {
            assert!(key.get(private).is_none(), "{private} is private material");
        }
    }
}

#[tokio::test]
async fn a_signer_whose_key_cannot_be_published_is_left_out_and_the_others_stay() {
    use p256::pkcs8::{EncodePrivateKey, LineEnding};
    let secrets = Secrets::default();
    let good = server(None, jwt_signer_auth());
    secrets.give(&good, Ok(pem_key(&rsa_pem(), Some("good"))));
    let ec = p256::SecretKey::random(&mut p256::elliptic_curve::rand_core::OsRng)
        .to_pkcs8_pem(LineEnding::LF)
        .unwrap()
        .to_string();
    let broken: Vec<McpServerRow> = [
        Ok(pem_key(&rsa_pem(), None)),
        Ok(pem_key(&rsa_pem(), Some(""))),
        Ok(pem_key(&ec, Some("ec"))),
        Ok(pem_key("not a pem", Some("garbage"))),
        Ok(ServerSecret::Value(SecretValue::new("api-key"))),
        Ok(ServerSecret::None),
        Err(SecretFailure::Unavailable),
    ]
    .into_iter()
    .map(|secret| {
        let row = server(None, jwt_signer_auth());
        secrets.give(&row, secret);
        row
    })
    .collect();
    let mut all = broken;
    all.push(good);
    let keys = published_signing_keys(&secrets, &all, &[]).await;
    assert_eq!(kids(&keys), ["good"]);
}

#[tokio::test]
async fn one_kid_is_published_once_and_never_for_a_different_key() {
    let secrets = Secrets::default();
    let shared = rsa_pem();
    let (first, again, impostor) = (
        server(None, jwt_signer_auth()),
        server(None, jwt_signer_auth()),
        server(None, jwt_signer_auth()),
    );
    secrets.give(&first, Ok(pem_key(&shared, Some("key-1"))));
    secrets.give(&again, Ok(pem_key(&shared, Some("key-1"))));
    secrets.give(&impostor, Ok(pem_key(&rsa_pem(), Some("key-1"))));
    let keys = published_signing_keys(&secrets, &[first, again, impostor], &[]).await;
    assert_eq!(kids(&keys), ["key-1"]);
    let expected = litellm_util::jws::SigningKey::from_pem(&shared)
        .unwrap()
        .rsa_public_jwk("key-1")
        .unwrap();
    assert_eq!(keys[0], expected);
}

fn rotated(
    server: &McpServerRow,
    credential: CredentialId,
    state: SigningKeyState,
) -> SigningKeyRow {
    let now = jiff::Timestamp::now();
    let retired = state == SigningKeyState::Retired;
    SigningKeyRow {
        server: server.id,
        credential,
        state,
        created_at: now,
        retired_at: retired.then_some(now),
        publish_until: retired.then(|| {
            now.checked_add(jiff::SignedDuration::from_secs(900))
                .unwrap()
        }),
    }
}

#[tokio::test]
async fn the_next_and_open_retired_keys_are_published_after_the_current_key_of_platform_signers_only()
 {
    let secrets = Secrets::default();
    let platform = server(None, jwt_signer_auth());
    secrets.give(&platform, Ok(pem_key(&rsa_pem(), Some("current"))));
    let (next, retired) = (
        CredentialId::new(Ulid::new()),
        CredentialId::new(Ulid::new()),
    );
    secrets.give_credential(next, Ok(pem_key(&rsa_pem(), Some("next"))));
    secrets.give_credential(retired, Ok(pem_key(&rsa_pem(), Some("retired"))));

    let organization = server(Some(OrgId::new(Ulid::new())), jwt_signer_auth());
    secrets.give(&organization, Ok(pem_key(&rsa_pem(), Some("org-current"))));
    let org_next = CredentialId::new(Ulid::new());
    secrets.give_credential(org_next, Ok(pem_key(&rsa_pem(), Some("org-next"))));

    let rows = [
        rotated(&platform, next, SigningKeyState::Next),
        rotated(&platform, retired, SigningKeyState::Retired),
        rotated(&organization, org_next, SigningKeyState::Next),
    ];
    let keys = published_signing_keys(&secrets, &[platform, organization], &rows).await;
    assert_eq!(kids(&keys), ["current", "next", "retired"]);
    assert!(!secrets.credentials_asked().contains(&org_next));
    for key in &keys {
        for private in ["d", "p", "q", "dp", "dq", "qi"] {
            assert!(key.get(private).is_none(), "{private} is private material");
        }
    }
}

#[tokio::test]
async fn a_rotated_key_under_the_current_kid_with_other_material_is_left_out_and_logged() {
    let (logs, _guard) = capture_logs();
    let secrets = Secrets::default();
    let row = server(None, jwt_signer_auth());
    let current = rsa_pem();
    secrets.give(&row, Ok(pem_key(&current, Some("key-1"))));
    let (impostor, unreadable) = (
        CredentialId::new(Ulid::new()),
        CredentialId::new(Ulid::new()),
    );
    secrets.give_credential(impostor, Ok(pem_key(&rsa_pem(), Some("key-1"))));
    let rows = [
        rotated(&row, impostor, SigningKeyState::Next),
        rotated(&row, unreadable, SigningKeyState::Retired),
    ];
    let keys = published_signing_keys(&secrets, &[row], &rows).await;
    assert_eq!(kids(&keys), ["key-1"]);
    let expected = litellm_util::jws::SigningKey::from_pem(&current)
        .unwrap()
        .rsa_public_jwk("key-1")
        .unwrap();
    assert_eq!(keys[0], expected);
    let text = logs.text();
    assert!(text.contains("mcp_jwt_signer_kid_collision"), "{text}");
    assert!(text.contains("mcp_jwt_signer_key_unpublishable"), "{text}");
}

#[tokio::test]
async fn a_jwt_signer_with_next_and_retired_keys_signs_with_its_current_key_only() {
    let rig = rig();
    let row = server(None, jwt_signer_auth());
    rig.secrets.give(&row, Ok(signing_key(Some("current"))));
    let (next, retired) = (
        CredentialId::new(Ulid::new()),
        CredentialId::new(Ulid::new()),
    );
    rig.secrets
        .give_credential(next, Ok(signing_key(Some("next"))));
    rig.secrets
        .give_credential(retired, Ok(signing_key(Some("retired"))));
    let caller = member();
    rig.resolver.resolve(&caller, &row).await.unwrap();
    assert_eq!(
        rig.tokens.calls(),
        [TokenCall::JwtSigner {
            sub: user_of(&caller).to_string(),
            kid: Some("current".to_owned()),
            agent: None,
        }]
    );
    assert!(rig.secrets.credentials_asked().is_empty());
}

#[tokio::test]
async fn an_organization_signer_has_its_own_key_set_with_its_current_next_and_open_retired_keys() {
    let secrets = Secrets::default();
    let organization = server(Some(OrgId::new(Ulid::new())), jwt_signer_auth());
    secrets.give(&organization, Ok(pem_key(&rsa_pem(), Some("org-current"))));
    let (next, retired) = (
        CredentialId::new(Ulid::new()),
        CredentialId::new(Ulid::new()),
    );
    secrets.give_credential(next, Ok(pem_key(&rsa_pem(), Some("org-next"))));
    secrets.give_credential(retired, Ok(pem_key(&rsa_pem(), Some("org-retired"))));
    let platform = server(None, jwt_signer_auth());
    let servers = [platform, organization.clone()];

    let found = signing_server(&servers, organization.id).expect("an active organization signer");
    assert_eq!(found.id, organization.id);
    let rows = [
        rotated(&organization, next, SigningKeyState::Next),
        rotated(&organization, retired, SigningKeyState::Retired),
    ];
    let keys = server_signing_keys(&secrets, found, &rows).await;
    assert_eq!(kids(&keys), ["org-current", "org-next", "org-retired"]);
    for key in &keys {
        assert_eq!(key["kty"], "RSA");
        assert_eq!(key["alg"], "RS256");
        assert_eq!(key["use"], "sig");
        for private in ["d", "p", "q", "dp", "dq", "qi"] {
            assert!(key.get(private).is_none(), "{private} is private material");
        }
    }
    // The shared set still leaves the organization's keys out.
    let shared = published_signing_keys(&secrets, &[organization], &rows).await;
    assert!(shared.is_empty(), "{shared:?}");
}

#[test]
fn only_an_active_jwt_signer_server_has_a_key_set_of_its_own() {
    let org = Some(OrgId::new(Ulid::new()));
    let platform_signer = server(None, jwt_signer_auth());
    let org_signer = server(org, jwt_signer_auth());
    let static_server = server(None, static_key());
    let org_static = server(org, static_key());
    let mut servers = vec![
        platform_signer.clone(),
        org_signer.clone(),
        static_server.clone(),
        org_static.clone(),
    ];
    let mut inactive = Vec::new();
    for status in [
        ApprovalStatus::PendingReview,
        ApprovalStatus::Rejected,
        ApprovalStatus::Disabled,
    ] {
        for owner in [None, org] {
            let mut row = server(owner, jwt_signer_auth());
            row.def.approval_status = status;
            inactive.push(row.id);
            servers.push(row);
        }
    }
    assert!(signing_server(&servers, platform_signer.id).is_some());
    assert!(signing_server(&servers, org_signer.id).is_some());
    let unknown = McpServerId::new(Ulid::new());
    for refused in [static_server.id, org_static.id, unknown]
        .into_iter()
        .chain(inactive)
    {
        assert!(
            signing_server(&servers, refused).is_none(),
            "{refused} is not an active jwt_signer server"
        );
    }
}

#[tokio::test]
async fn a_server_key_set_holds_only_that_servers_keys_and_never_opens_anothers() {
    let secrets = Secrets::default();
    let own = server(Some(OrgId::new(Ulid::new())), jwt_signer_auth());
    let other = server(Some(OrgId::new(Ulid::new())), jwt_signer_auth());
    secrets.give(&own, Ok(pem_key(&rsa_pem(), Some("own-current"))));
    secrets.give(&other, Ok(pem_key(&rsa_pem(), Some("other-current"))));
    let (own_next, other_next) = (
        CredentialId::new(Ulid::new()),
        CredentialId::new(Ulid::new()),
    );
    secrets.give_credential(own_next, Ok(pem_key(&rsa_pem(), Some("own-next"))));
    secrets.give_credential(other_next, Ok(pem_key(&rsa_pem(), Some("other-next"))));
    let rows = [
        rotated(&other, other_next, SigningKeyState::Next),
        rotated(&own, own_next, SigningKeyState::Next),
    ];
    let keys = server_signing_keys(&secrets, &own, &rows).await;
    assert_eq!(kids(&keys), ["own-current", "own-next"]);
    assert_eq!(secrets.credentials_asked(), [own_next]);
}

#[tokio::test]
async fn an_unreadable_current_key_leaves_the_server_set_with_its_other_keys_and_is_logged() {
    let (logs, _guard) = capture_logs();
    let secrets = Secrets::default();
    let row = server(Some(OrgId::new(Ulid::new())), jwt_signer_auth());
    secrets.give(&row, Err(SecretFailure::Unavailable));
    let next = CredentialId::new(Ulid::new());
    secrets.give_credential(next, Ok(pem_key(&rsa_pem(), Some("next"))));
    let keys = server_signing_keys(
        &secrets,
        &row,
        &[rotated(&row, next, SigningKeyState::Next)],
    )
    .await;
    assert_eq!(kids(&keys), ["next"]);
    let text = logs.text();
    assert!(text.contains("mcp_jwt_signer_key_unpublishable"), "{text}");
}

/// The key store a `SignerJwks` reads: the rotated rows it holds, and every list of servers it
/// was asked about.
#[derive(Clone, Default)]
struct RotatedKeys {
    rows: Arc<Mutex<Vec<SigningKeyRow>>>,
    asked: Arc<Mutex<Vec<Vec<McpServerId>>>>,
}

impl SigningKeyRepo for RotatedKeys {
    async fn signing_keys(
        &self,
        server: McpServerId,
    ) -> Result<Vec<SigningKeyRow>, ServerRepoError> {
        let rows = self.rows.lock().unwrap();
        Ok(rows
            .iter()
            .filter(|row| row.server == server)
            .cloned()
            .collect())
    }

    async fn published_signing_keys(
        &self,
        servers: &[McpServerId],
    ) -> Result<Vec<SigningKeyRow>, ServerRepoError> {
        self.asked.lock().unwrap().push(servers.to_vec());
        let rows = self.rows.lock().unwrap();
        Ok(rows
            .iter()
            .filter(|row| servers.contains(&row.server))
            .cloned()
            .collect())
    }

    async fn add_next_signing_key(
        &self,
        _: &AuditEntry,
        _: McpServerId,
        _: CredentialId,
        _: UserId,
    ) -> Result<SigningKeyRow, ServerRepoError> {
        Err(ServerRepoError::Db(
            "the JWKS source never writes".to_owned(),
        ))
    }

    async fn promote_signing_key(
        &self,
        _: &AuditEntry,
        _: McpServerId,
        _: CredentialId,
        _: UserId,
        _: Duration,
    ) -> Result<McpServerRow, ServerRepoError> {
        Err(ServerRepoError::Db(
            "the JWKS source never writes".to_owned(),
        ))
    }
}

/// Ruling 51: `SignerJwks::server_keys` finds an active signer among the platform's and every
/// organization's servers and publishes its current, next and open retired keys. Every other id
/// (a static server, a disabled signer, an unknown id) gets `None` without the key store being
/// asked, and the shared set keeps holding the platform signer's keys only.
#[tokio::test]
async fn server_keys_publish_active_signers_of_any_owner_and_never_ask_the_store_for_another_id() {
    let secrets = Secrets::default();
    let mut world = World::new();
    let platform = server(None, jwt_signer_auth());
    secrets.give(&platform, Ok(pem_key(&rsa_pem(), Some("platform-current"))));
    let organization = server(Some(world.org), jwt_signer_auth());
    secrets.give(&organization, Ok(pem_key(&rsa_pem(), Some("org-current"))));
    let org_next = CredentialId::new(Ulid::new());
    secrets.give_credential(org_next, Ok(pem_key(&rsa_pem(), Some("org-next"))));
    let static_server = server(None, static_key());
    let mut disabled = server(Some(world.org), jwt_signer_auth());
    disabled.def.approval_status = ApprovalStatus::Disabled;
    secrets.give(&disabled, Ok(pem_key(&rsa_pem(), Some("disabled-current"))));
    let store = RotatedKeys::default();
    store
        .rows
        .lock()
        .unwrap()
        .push(rotated(&organization, org_next, SigningKeyState::Next));
    world.mcp_global.servers = vec![platform.clone(), static_server.clone()];
    world.mcp_org.servers = vec![organization.clone(), disabled.clone()];
    let jwks = SignerJwks::new(secrets.clone(), store.clone(), world.publish().await);

    let org_keys = jwks
        .server_keys(organization.id)
        .await
        .expect("an active organization signer");
    assert_eq!(kids(&org_keys), ["org-current", "org-next"]);
    let platform_keys = jwks
        .server_keys(platform.id)
        .await
        .expect("an active platform signer");
    assert_eq!(kids(&platform_keys), ["platform-current"]);
    assert_eq!(
        *store.asked.lock().unwrap(),
        vec![vec![organization.id], vec![platform.id]]
    );
    for refused in [static_server.id, disabled.id, McpServerId::new(Ulid::new())] {
        assert!(jwks.server_keys(refused).await.is_none(), "{refused}");
    }
    assert_eq!(
        store.asked.lock().unwrap().len(),
        2,
        "a refused id never reaches the key store"
    );
    let shared = jwks.keys().await;
    assert_eq!(kids(&shared), ["platform-current"]);
}
