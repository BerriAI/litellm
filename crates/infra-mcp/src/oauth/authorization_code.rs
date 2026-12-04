use std::fmt;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use jiff::Timestamp;
use litellm_domain::ids::{EventId, McpServerId, OrgId, UserId};
use litellm_domain::mcp::auth::{
    BindingMode, CallerField, ClientAuthMethod, DiscoveryMode, IdentityBinding, TokenRule,
    UpstreamAuth, token_response_valid,
};
use litellm_domain::mcp::name::Prefix;
use litellm_domain::mcp::server::McpServerDef;
use litellm_domain::oauth::pkce::challenge_s256;
use litellm_domain::oauth::scope::encode_upstream;
use litellm_ports::clock::{Clock, IdGen, SecretRng};
use litellm_ports::mcp::{
    NewUserCredential, PutOutcome, StoredUserCredential, TokenLock, UpstreamCredentialStore,
    UserCredentialError, UserCredentialKind,
};
use litellm_ports::oauth::{IdClaims, IdTokenVerifier};
use litellm_ports::sessions::{FlowKind, FlowStore};
use litellm_ports::tenancy::{AuditActorKind, AuditEntry};
use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use url::Url;
use zeroize::Zeroizing;

use super::client_auth::{Assertion, ClientAuthError, ClientCreds, apply};
use super::client_credentials::{error_code, is_header_safe, lifetime_of};
use super::discovery::{AsMetadata, Corroboration, DiscoveryError, discover};
use super::{OAuthHttp, OAuthHttpError, Purpose, TokenForm};

const PROOF_DOMAIN: &[u8] = b"litellm-mcp-identity-binding-v1\0";
const LOCK_DOMAIN: &[u8] = b"litellm-mcp-user-token-refresh-v1\0";
const OPENID_SCOPE: &str = "openid";
const MAX_REFRESH_TOKEN_BYTES: usize = 8192;
const MAX_CHALLENGE_SCOPES: usize = 32;
const MAX_SCOPE_BYTES: usize = 128;

#[derive(Debug, Clone, Copy)]
pub struct AuthCodeConfig {
    pub state_ttl: Duration,
    pub refresh_lead: Duration,
    pub default_ttl: Duration,
    pub lock_ttl: Duration,
    pub lock_poll: Duration,
}

#[derive(Clone)]
pub struct Sources {
    pub clock: Arc<dyn Clock>,
    pub rng: Arc<dyn SecretRng>,
    pub ids: Arc<dyn IdGen>,
}

/// The gateway user an upstream authorization is for.
#[derive(Clone)]
pub struct GatewayUser {
    pub id: UserId,
    pub org: OrgId,
    pub email: Option<String>,
}

/// What the flow needs to know about one upstream server beyond its definition.
#[derive(Clone, Copy)]
pub struct UpstreamOAuth<'a> {
    pub id: McpServerId,
    pub server: &'a McpServerDef,
    pub issuer: &'a Url,
    pub allowed_origins: &'a [String],
    pub client: &'a ClientCreds,
    pub client_auth: ClientAuthMethod,
    pub scopes: &'a [String],
}

pub type AuthorizeUrl = Url;

#[derive(Debug, Clone)]
pub struct UserToken {
    pub access_token: SecretValue,
    pub expires_at: Option<Timestamp>,
    pub scopes: Vec<String>,
    pub version: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ExchangeError {
    #[error("the server does not authenticate with an authorization code")]
    NotAuthorizationCode,
    #[error(transparent)]
    Discovery(#[from] DiscoveryError),
    #[error("the authorization server has no authorization endpoint")]
    NoAuthorizationEndpoint,
    #[error("the authorization server does not support S256 PKCE")]
    PkceUnsupported,
    #[error("the authorization state is unknown, used, expired or belongs to another request")]
    InvalidState,
    #[error("the callback carries no issuer")]
    MissingIssuer,
    #[error("the callback issuer is not the one the authorization started with")]
    IssuerMismatch,
    #[error(transparent)]
    ClientAuth(#[from] ClientAuthError),
    #[error("the token endpoint refused the request")]
    Rejected { error: Option<String> },
    #[error("the token response is invalid")]
    InvalidResponse,
    #[error("the token response fails the configured validation rules")]
    TokenValidation,
    #[error("the upstream identity is not the gateway user")]
    PrincipalMismatch,
    #[error("the upstream identity could not be verified")]
    IdentityUnverified,
    #[error("the user has to authorize this server again")]
    ReauthorizationRequired,
    #[error("destination refused by the egress policy")]
    Blocked,
    #[error("the token endpoint timed out")]
    Timeout,
    #[error("the token endpoint is unavailable")]
    Unavailable,
    #[error("another instance holds the refresh lock for too long")]
    Busy,
    #[error("the credential store, flow store or token lock is unavailable")]
    StoreUnavailable,
}

impl ExchangeError {
    /// The public error code of the failure, for the API layer to map.
    pub fn code(&self) -> &'static str {
        match self {
            ExchangeError::PrincipalMismatch => "oauth_principal_mismatch",
            ExchangeError::IdentityUnverified => "oauth_identity_unverified",
            ExchangeError::ReauthorizationRequired => "oauth_reauthorization_required",
            ExchangeError::InvalidState
            | ExchangeError::MissingIssuer
            | ExchangeError::IssuerMismatch => "oauth_invalid_callback",
            ExchangeError::Rejected { .. }
            | ExchangeError::InvalidResponse
            | ExchangeError::TokenValidation => "oauth_upstream_rejected",
            _ => "oauth_unavailable",
        }
    }
}

fn http_error(error: OAuthHttpError) -> ExchangeError {
    match error {
        OAuthHttpError::Blocked => ExchangeError::Blocked,
        OAuthHttpError::Timeout => ExchangeError::Timeout,
        OAuthHttpError::TooLarge | OAuthHttpError::Unavailable => ExchangeError::Unavailable,
    }
}

fn store_error(error: UserCredentialError) -> ExchangeError {
    match error {
        UserCredentialError::Unreadable => ExchangeError::ReauthorizationRequired,
        UserCredentialError::StaleKek | UserCredentialError::Db(_) => {
            ExchangeError::StoreUnavailable
        }
    }
}

#[derive(Serialize, Deserialize)]
struct FlowRecord {
    user: UserId,
    server: McpServerId,
    issuer: String,
    verifier: String,
    nonce: Option<String>,
    redirect_uri: String,
    scopes: Vec<String>,
}

#[derive(Serialize)]
struct PackedRef<'a> {
    access_token: &'a str,
    refresh_token: Option<&'a str>,
}

#[derive(Deserialize)]
struct Packed {
    access_token: String,
    refresh_token: Option<String>,
}

struct Grant {
    access_token: SecretValue,
    refresh_token: Option<SecretValue>,
    expires_at: Timestamp,
    scopes: Option<Vec<String>>,
    id_token: Option<SecretValue>,
}

/// What a redeemed code is: the grant, the scopes it carries and what the binding proved.
struct Redeemed {
    grant: Grant,
    scopes: Vec<String>,
    retained: Retained,
}

/// The tokens an upstream issued to a bridged authorization, for the client to hold.
#[derive(Debug, Clone)]
pub struct UpstreamGrant {
    pub access_token: SecretValue,
    pub refresh_token: Option<SecretValue>,
    pub expires_at: Timestamp,
    pub scopes: Vec<String>,
}

impl UpstreamGrant {
    fn of(grant: Grant, scopes: Vec<String>) -> UpstreamGrant {
        UpstreamGrant {
            access_token: grant.access_token,
            refresh_token: grant.refresh_token,
            expires_at: grant.expires_at,
            scopes: grant.scopes.unwrap_or(scopes),
        }
    }
}

struct Params<'a> {
    binding: &'a IdentityBinding,
    rules: &'a [TokenRule],
}

impl<'a> Params<'a> {
    fn of(server: &'a McpServerDef) -> Result<Params<'a>, ExchangeError> {
        match &server.auth {
            UpstreamAuth::Oauth2AuthorizationCode {
                identity_binding,
                token_validation,
                ..
            } => Ok(Params {
                binding: identity_binding,
                rules: token_validation,
            }),
            _ => Err(ExchangeError::NotAuthorizationCode),
        }
    }

    /// The parameters of a flow nothing is stored for: a server that delegates its authorization
    /// to the gateway's bridge has no identity binding and no token rules of its own.
    fn bridged(server: &'a McpServerDef) -> Result<Params<'a>, ExchangeError> {
        match &server.auth {
            UpstreamAuth::OauthDelegate { dcr_bridge: true } => {
                static UNBOUND: OnceLock<IdentityBinding> = OnceLock::new();
                Ok(Params {
                    binding: UNBOUND.get_or_init(IdentityBinding::default),
                    rules: &[],
                })
            }
            _ => Params::of(server),
        }
    }
}

enum Binding {
    Off,
    Unproven,
    Proven {
        issuer: String,
        subject: String,
        proof: Vec<u8>,
    },
}

/// Per-user OAuth of upstream MCP servers by authorization code. The authorization is bound to
/// the user and server it started for and consumed once, the callback must name the issuer it
/// started with, PKCE is always S256, and the user token is stored sealed through
/// `UpstreamCredentialStore`. Refreshes of one credential take a `TokenLock`, and a rotated
/// refresh token is written only against the row version it was read at.
pub struct AuthorizationCodeClient<F, V, S, L> {
    http: OAuthHttp,
    flows: F,
    verifier: V,
    store: S,
    lock: L,
    clock: Arc<dyn Clock>,
    rng: Arc<dyn SecretRng>,
    ids: Arc<dyn IdGen>,
    cfg: AuthCodeConfig,
}

impl<F: FlowStore, V: IdTokenVerifier, S: UpstreamCredentialStore, L: TokenLock>
    AuthorizationCodeClient<F, V, S, L>
{
    pub fn new(
        http: OAuthHttp,
        flows: F,
        verifier: V,
        store: S,
        lock: L,
        sources: Sources,
        cfg: AuthCodeConfig,
    ) -> AuthorizationCodeClient<F, V, S, L> {
        AuthorizationCodeClient {
            http,
            flows,
            verifier,
            store,
            lock,
            clock: sources.clock,
            rng: sources.rng,
            ids: sources.ids,
            cfg,
        }
    }

    pub async fn start(
        &self,
        up: &UpstreamOAuth<'_>,
        user: &GatewayUser,
        redirect: &Url,
    ) -> Result<AuthorizeUrl, ExchangeError> {
        let params = Params::bridged(up.server)?;
        let metadata = self.metadata(up).await?;
        if !metadata
            .code_challenge_methods_supported
            .iter()
            .any(|method| method == "S256")
        {
            return Err(ExchangeError::PkceUnsupported);
        }
        let mut url = metadata
            .authorization_endpoint
            .clone()
            .ok_or(ExchangeError::NoAuthorizationEndpoint)?;
        let state = self.random_token();
        let verifier = self.random_token();
        let nonce = (params.binding.mode != BindingMode::Disabled).then(|| self.random_token());
        let mut scopes = up.scopes.to_vec();
        if nonce.is_some() && !scopes.iter().any(|scope| scope == OPENID_SCOPE) {
            scopes.push(OPENID_SCOPE.to_owned());
        }
        let record = FlowRecord {
            user: user.id,
            server: up.id,
            issuer: metadata.issuer.clone(),
            verifier,
            nonce: nonce.clone(),
            redirect_uri: redirect.as_str().to_owned(),
            scopes: scopes.clone(),
        };
        let bytes = Zeroizing::new(
            serde_json::to_vec(&record).map_err(|_| ExchangeError::StoreUnavailable)?,
        );
        self.flows
            .put(
                FlowKind::McpUpstreamState,
                &state,
                &bytes,
                self.cfg.state_ttl,
            )
            .await
            .map_err(|_| ExchangeError::StoreUnavailable)?;
        {
            let mut query = url.query_pairs_mut();
            query
                .append_pair("response_type", "code")
                .append_pair("client_id", &up.client.client_id)
                .append_pair("redirect_uri", redirect.as_str())
                .append_pair("state", &state)
                .append_pair("code_challenge", &challenge_s256(&record.verifier))
                .append_pair("code_challenge_method", "S256");
            if !scopes.is_empty() {
                query.append_pair("scope", &scopes.join(" "));
            }
            if let Some(nonce) = &nonce {
                query.append_pair("nonce", nonce);
            }
        }
        Ok(url)
    }

    pub async fn exchange(
        &self,
        up: &UpstreamOAuth<'_>,
        user: &GatewayUser,
        code: &str,
        state: &str,
        iss_param: Option<&str>,
    ) -> Result<UserToken, ExchangeError> {
        let params = Params::of(up.server)?;
        let redeemed = self
            .redeem(up, user, &params, code, state, iss_param)
            .await?;
        let scopes = redeemed.scopes;
        let grant = redeemed.grant;
        let credential = self.credential_of(up, user, &grant, scopes, redeemed.retained)?;
        let audit = self.audit(AuditActorKind::User, user.id);
        let version = self
            .store
            .put(&credential, &audit)
            .await
            .map_err(store_error)?;
        Ok(UserToken {
            access_token: grant.access_token,
            expires_at: Some(grant.expires_at),
            scopes: credential.scopes,
            version,
        })
    }

    /// Redeems the callback's code like [`exchange`](Self::exchange) and hands the tokens to the
    /// caller instead of storing them: the gateway keeps nothing of a bridged authorization, the
    /// client holds it. The state, the issuer and the PKCE verifier are checked the same way.
    pub async fn exchange_unstored(
        &self,
        up: &UpstreamOAuth<'_>,
        user: &GatewayUser,
        code: &str,
        state: &str,
        iss_param: Option<&str>,
    ) -> Result<UpstreamGrant, ExchangeError> {
        let params = Params::bridged(up.server)?;
        let redeemed = self
            .redeem(up, user, &params, code, state, iss_param)
            .await?;
        Ok(UpstreamGrant::of(redeemed.grant, redeemed.scopes))
    }

    /// Renews a bridged authorization with the refresh token its holder presents. The rotated
    /// refresh token, or the presented one when the upstream sends none, goes back to the holder;
    /// an upstream `invalid_grant` is [`ExchangeError::Rejected`] and nothing is deleted.
    pub async fn refresh_unstored(
        &self,
        up: &UpstreamOAuth<'_>,
        refresh: &SecretValue,
    ) -> Result<UpstreamGrant, ExchangeError> {
        let params = Params::bridged(up.server)?;
        let metadata = self.metadata(up).await?;
        let mut form = TokenForm::new();
        form.push("grant_type", "refresh_token");
        form.push("refresh_token", refresh.expose());
        let body = self
            .token_request(up, &metadata.token_endpoint, form)
            .await?;
        let mut grant = self.grant_of(&params, &body)?;
        if grant.refresh_token.is_none() {
            grant.refresh_token = Some(refresh.clone());
        }
        Ok(UpstreamGrant::of(grant, Vec::new()))
    }

    /// The state, issuer and token request of a code redemption, and the identity binding of the
    /// token it returns. Shared by the stored and the unstored exchange.
    async fn redeem(
        &self,
        up: &UpstreamOAuth<'_>,
        user: &GatewayUser,
        params: &Params<'_>,
        code: &str,
        state: &str,
        iss_param: Option<&str>,
    ) -> Result<Redeemed, ExchangeError> {
        let record = self.take_state(up, user, state).await?;
        match iss_param {
            None => return Err(ExchangeError::MissingIssuer),
            Some(issuer) if issuer != record.issuer => return Err(ExchangeError::IssuerMismatch),
            Some(_) => {}
        }
        let metadata = self.metadata(up).await?;
        if metadata.issuer != record.issuer {
            return Err(ExchangeError::IssuerMismatch);
        }
        let mut form = TokenForm::new();
        form.push("grant_type", "authorization_code");
        form.push("code", code);
        form.push("redirect_uri", &record.redirect_uri);
        form.push("code_verifier", &record.verifier);
        let body = self
            .token_request(up, &metadata.token_endpoint, form)
            .await?;
        let grant = self.grant_of(params, &body)?;
        let binding = self
            .bind(up, user, params, &metadata, &record, &grant)
            .await?;
        let (issuer, subject, proof) = match binding {
            Binding::Proven {
                issuer,
                subject,
                proof,
            } => (Some(issuer), Some(subject), Some(proof)),
            Binding::Off | Binding::Unproven => (None, None, None),
        };
        let scopes = grant.scopes.clone().unwrap_or(record.scopes);
        Ok(Redeemed {
            grant,
            scopes,
            retained: Retained {
                issuer,
                subject,
                proof,
            },
        })
    }

    pub async fn token(
        &self,
        up: &UpstreamOAuth<'_>,
        user: &GatewayUser,
    ) -> Result<UserToken, ExchangeError> {
        let params = Params::of(up.server)?;
        let stored = self.load(up, user).await?;
        self.recheck(up, user, &params, &stored)?;
        if self.is_fresh(&stored) {
            return stored_token(&stored);
        }
        self.refresh_single_flight(up, user, &params, stored.version)
            .await
    }

    pub async fn refresh(
        &self,
        up: &UpstreamOAuth<'_>,
        user: &GatewayUser,
    ) -> Result<UserToken, ExchangeError> {
        let params = Params::of(up.server)?;
        let stored = self.load(up, user).await?;
        self.recheck(up, user, &params, &stored)?;
        self.refresh_single_flight(up, user, &params, stored.version)
            .await
    }

    async fn metadata(&self, up: &UpstreamOAuth<'_>) -> Result<AsMetadata, ExchangeError> {
        Ok(discover(
            &self.http,
            &self.flows,
            up.issuer,
            Corroboration {
                authorization_url: up.issuer,
                allowed_origins: up.allowed_origins,
            },
        )
        .await?)
    }

    /// The audit record of a credential write made on behalf of `user`: by the user themselves
    /// when they complete an authorization, by the system when an upstream revokes the grant.
    fn audit(&self, actor_kind: AuditActorKind, user: UserId) -> AuditEntry {
        AuditEntry {
            id: EventId::new(self.ids.ulid()),
            actor_kind,
            actor_id: user.to_string(),
        }
    }

    fn random_token(&self) -> String {
        let mut bytes = [0u8; 32];
        self.rng.fill(&mut bytes);
        URL_SAFE_NO_PAD.encode(bytes)
    }

    async fn take_state(
        &self,
        up: &UpstreamOAuth<'_>,
        user: &GatewayUser,
        state: &str,
    ) -> Result<FlowRecord, ExchangeError> {
        let bytes = self
            .flows
            .take(FlowKind::McpUpstreamState, state)
            .await
            .map_err(|_| ExchangeError::StoreUnavailable)?
            .map(Zeroizing::new)
            .ok_or(ExchangeError::InvalidState)?;
        let record: FlowRecord =
            serde_json::from_slice(&bytes).map_err(|_| ExchangeError::InvalidState)?;
        if record.user == user.id && record.server == up.id {
            Ok(record)
        } else {
            Err(ExchangeError::InvalidState)
        }
    }

    async fn token_request(
        &self,
        up: &UpstreamOAuth<'_>,
        token_endpoint: &Url,
        mut form: TokenForm,
    ) -> Result<Value, ExchangeError> {
        let jti = self.ids.ulid().to_string();
        let assertion = Assertion {
            audience: token_endpoint,
            now: self.clock.now(),
            jti: &jti,
        };
        let headers = apply(up.client_auth, up.client, &assertion, &mut form)?;
        let response = self
            .http
            .post_form(Purpose::Token, token_endpoint, headers, &form)
            .await
            .map_err(http_error)?;
        let status = response.status;
        if status.is_success() {
            return response.json().ok_or(ExchangeError::InvalidResponse);
        }
        if status.as_u16() == 400 || status.as_u16() == 401 {
            return Err(ExchangeError::Rejected {
                error: error_code(&response),
            });
        }
        Err(if status.is_server_error() {
            ExchangeError::Unavailable
        } else {
            ExchangeError::InvalidResponse
        })
    }

    fn grant_of(&self, params: &Params<'_>, body: &Value) -> Result<Grant, ExchangeError> {
        if !token_response_valid(params.rules, body) {
            return Err(ExchangeError::TokenValidation);
        }
        let object = body.as_object().ok_or(ExchangeError::InvalidResponse)?;
        let text = |name: &str| object.get(name).and_then(Value::as_str);
        let access = text("access_token")
            .filter(|token| is_header_safe(token))
            .ok_or(ExchangeError::InvalidResponse)?;
        if !text("token_type").is_some_and(|kind| kind.eq_ignore_ascii_case("bearer")) {
            return Err(ExchangeError::InvalidResponse);
        }
        let ttl = match object.get("expires_in") {
            None => self.cfg.default_ttl,
            Some(raw) => lifetime_of(raw).ok_or(ExchangeError::InvalidResponse)?,
        };
        let expires_at = self
            .clock
            .now()
            .checked_add(ttl)
            .map_err(|_| ExchangeError::InvalidResponse)?;
        let refresh = text("refresh_token")
            .map(|token| {
                (!token.is_empty() && token.len() <= MAX_REFRESH_TOKEN_BYTES)
                    .then(|| SecretValue::new(token))
                    .ok_or(ExchangeError::InvalidResponse)
            })
            .transpose()?;
        Ok(Grant {
            access_token: SecretValue::new(access),
            refresh_token: refresh,
            expires_at,
            scopes: text("scope")
                .map(|scope| scope.split_whitespace().map(str::to_owned).collect()),
            id_token: text("id_token").map(SecretValue::new),
        })
    }

    async fn bind(
        &self,
        up: &UpstreamOAuth<'_>,
        user: &GatewayUser,
        params: &Params<'_>,
        metadata: &AsMetadata,
        record: &FlowRecord,
        grant: &Grant,
    ) -> Result<Binding, ExchangeError> {
        let binding = params.binding;
        if binding.mode == BindingMode::Disabled {
            return Ok(Binding::Off);
        }
        let verified = self
            .verified_claims(up, binding, metadata, record, grant)
            .await;
        let (claims, issuer) = match verified {
            Ok(found) => found,
            Err(_) if binding.mode == BindingMode::Audit => {
                tracing::warn!(
                    event = "oauth_identity_unverified",
                    mode = "audit",
                    server = %up.server.name,
                    "upstream identity could not be verified, the authorization is kept"
                );
                return Ok(Binding::Unproven);
            }
            Err(error) => return Err(error),
        };
        let caller = caller_value(binding.caller_field, user);
        let principal = principal_of(&claims, &binding.principal_claim);
        let matches = match (&caller, &principal) {
            (Some(caller), Some(principal)) => match binding.caller_field {
                CallerField::Email => caller.eq_ignore_ascii_case(principal),
                CallerField::UserId => caller == principal,
            },
            _ => false,
        };
        if !matches {
            if binding.mode == BindingMode::Enforce {
                return Err(ExchangeError::PrincipalMismatch);
            }
            tracing::warn!(
                event = "oauth_principal_mismatch",
                mode = "audit",
                server = %up.server.name,
                user = %user.id,
                "upstream identity differs from the gateway user, the authorization is kept"
            );
            return Ok(Binding::Unproven);
        }
        let Some(caller) = caller else {
            return Ok(Binding::Unproven);
        };
        let proof = binding_proof(user.id, &caller, &issuer, &claims.subject);
        Ok(Binding::Proven {
            issuer,
            subject: claims.subject,
            proof,
        })
    }

    async fn verified_claims(
        &self,
        up: &UpstreamOAuth<'_>,
        binding: &IdentityBinding,
        metadata: &AsMetadata,
        record: &FlowRecord,
        grant: &Grant,
    ) -> Result<(IdClaims, String), ExchangeError> {
        let token = grant
            .id_token
            .as_ref()
            .ok_or(ExchangeError::IdentityUnverified)?;
        let issuer = match &binding.issuer {
            Some(url) if same_issuer(url.as_str(), &record.issuer) => record.issuer.clone(),
            Some(url) => url.as_str().to_owned(),
            None => record.issuer.clone(),
        };
        let jwks_url = binding
            .jwks_url
            .as_ref()
            .or(metadata.jwks_uri.as_ref())
            .ok_or(ExchangeError::IdentityUnverified)?;
        let audiences = if binding.audiences.is_empty() {
            vec![up.client.client_id.clone()]
        } else {
            binding.audiences.clone()
        };
        let claims = self
            .verifier
            .verify(
                token,
                &issuer,
                jwks_url,
                &audiences,
                record.nonce.as_deref(),
                self.clock.now(),
            )
            .await
            .map_err(|_| ExchangeError::IdentityUnverified)?;
        let email_unverified = binding.require_email_verified
            && binding.principal_claim == "email"
            && claims.email_verified != Some(true);
        if email_unverified {
            return Err(ExchangeError::IdentityUnverified);
        }
        Ok((claims, issuer))
    }

    fn recheck(
        &self,
        up: &UpstreamOAuth<'_>,
        user: &GatewayUser,
        params: &Params<'_>,
        stored: &StoredUserCredential,
    ) -> Result<(), ExchangeError> {
        let binding = params.binding;
        if binding.mode == BindingMode::Disabled {
            return Ok(());
        }
        let proven = match (
            caller_value(binding.caller_field, user),
            stored.issuer.as_deref(),
            stored.subject.as_deref(),
            stored.binding_proof.as_deref(),
        ) {
            (Some(caller), Some(issuer), Some(subject), Some(proof)) => {
                Some(binding_proof(user.id, &caller, issuer, subject) == proof)
            }
            _ => None,
        };
        match (proven, binding.mode) {
            (Some(true), _) => Ok(()),
            (_, BindingMode::Audit) => {
                tracing::warn!(
                    event = "oauth_principal_mismatch",
                    mode = "audit",
                    server = %up.server.name,
                    user = %user.id,
                    "stored upstream authorization does not match the gateway user, it is still used"
                );
                Ok(())
            }
            (Some(false), _) => Err(ExchangeError::PrincipalMismatch),
            (None, _) => Err(ExchangeError::ReauthorizationRequired),
        }
    }

    fn is_fresh(&self, stored: &StoredUserCredential) -> bool {
        stored.expires_at.is_none_or(|expires| {
            expires
                .checked_sub(self.cfg.refresh_lead)
                .is_ok_and(|usable| usable > self.clock.now())
        })
    }

    async fn load(
        &self,
        up: &UpstreamOAuth<'_>,
        user: &GatewayUser,
    ) -> Result<StoredUserCredential, ExchangeError> {
        self.store
            .get(user.id, up.id, UserCredentialKind::OAuth)
            .await
            .map_err(store_error)?
            .ok_or(ExchangeError::ReauthorizationRequired)
    }

    async fn refresh_single_flight(
        &self,
        up: &UpstreamOAuth<'_>,
        user: &GatewayUser,
        params: &Params<'_>,
        observed: u64,
    ) -> Result<UserToken, ExchangeError> {
        let name = lock_name(user.id, up.id);
        let deadline = tokio::time::Instant::now() + self.http.limits().timeout;
        loop {
            match self.lock.try_acquire(&name, self.cfg.lock_ttl).await {
                Err(_) => return Err(ExchangeError::StoreUnavailable),
                Ok(Some(holder)) => {
                    let outcome = self.rotate(up, user, params, observed).await;
                    if self.lock.release(&name, &holder).await.is_err() {
                        tracing::warn!(
                            "user token refresh lock could not be released, it expires on its own"
                        );
                    }
                    return outcome;
                }
                Ok(None) if tokio::time::Instant::now() >= deadline => {
                    return Err(ExchangeError::Busy);
                }
                Ok(None) => {
                    tokio::time::sleep(self.cfg.lock_poll).await;
                    let current = self.load(up, user).await?;
                    if current.version != observed && self.is_fresh(&current) {
                        self.recheck(up, user, params, &current)?;
                        return stored_token(&current);
                    }
                }
            }
        }
    }

    async fn rotate(
        &self,
        up: &UpstreamOAuth<'_>,
        user: &GatewayUser,
        params: &Params<'_>,
        observed: u64,
    ) -> Result<UserToken, ExchangeError> {
        let current = self.load(up, user).await?;
        self.recheck(up, user, params, &current)?;
        if current.version != observed && self.is_fresh(&current) {
            return stored_token(&current);
        }
        let refresh = unpack(&current)?
            .refresh_token
            .map(SecretValue::new)
            .ok_or(ExchangeError::ReauthorizationRequired)?;
        let metadata = self.metadata(up).await?;
        let mut form = TokenForm::new();
        form.push("grant_type", "refresh_token");
        form.push("refresh_token", refresh.expose());
        let body = match self.token_request(up, &metadata.token_endpoint, form).await {
            Err(ExchangeError::Rejected { error: Some(code) }) if code == "invalid_grant" => {
                self.store
                    .delete(
                        user.id,
                        up.id,
                        UserCredentialKind::OAuth,
                        &self.audit(AuditActorKind::System, user.id),
                    )
                    .await
                    .map_err(store_error)?;
                return Err(ExchangeError::ReauthorizationRequired);
            }
            other => other?,
        };
        let mut grant = self.grant_of(params, &body)?;
        if grant.refresh_token.is_none() {
            grant.refresh_token = Some(refresh);
        }
        let scopes = grant
            .scopes
            .clone()
            .unwrap_or_else(|| current.scopes.clone());
        let credential = self.credential_of(
            up,
            user,
            &grant,
            scopes,
            Retained {
                issuer: current.issuer.clone(),
                subject: current.subject.clone(),
                proof: current.binding_proof.clone(),
            },
        )?;
        match self
            .store
            .put_if_version(&credential, current.version)
            .await
            .map_err(store_error)?
        {
            PutOutcome::Stored { version } => Ok(UserToken {
                access_token: grant.access_token,
                expires_at: Some(grant.expires_at),
                scopes: credential.scopes,
                version,
            }),
            PutOutcome::Stale => stored_token(&self.load(up, user).await?),
        }
    }

    fn credential_of(
        &self,
        up: &UpstreamOAuth<'_>,
        user: &GatewayUser,
        grant: &Grant,
        scopes: Vec<String>,
        retained: Retained,
    ) -> Result<NewUserCredential, ExchangeError> {
        let packed = Zeroizing::new(
            serde_json::to_string(&PackedRef {
                access_token: grant.access_token.expose(),
                refresh_token: grant.refresh_token.as_ref().map(SecretValue::expose),
            })
            .map_err(|_| ExchangeError::InvalidResponse)?,
        );
        Ok(NewUserCredential {
            user: user.id,
            org: user.org,
            server: up.id,
            kind: UserCredentialKind::OAuth,
            secret: SecretValue::new(packed.as_str()),
            expires_at: Some(grant.expires_at),
            scopes,
            issuer: retained.issuer,
            subject: retained.subject,
            binding_proof: retained.proof,
        })
    }
}

struct Retained {
    issuer: Option<String>,
    subject: Option<String>,
    proof: Option<Vec<u8>>,
}

fn unpack(stored: &StoredUserCredential) -> Result<Packed, ExchangeError> {
    serde_json::from_str(stored.secret.expose()).map_err(|_| ExchangeError::ReauthorizationRequired)
}

fn stored_token(stored: &StoredUserCredential) -> Result<UserToken, ExchangeError> {
    Ok(UserToken {
        access_token: SecretValue::new(unpack(stored)?.access_token),
        expires_at: stored.expires_at,
        scopes: stored.scopes.clone(),
        version: stored.version,
    })
}

fn caller_value(field: CallerField, user: &GatewayUser) -> Option<String> {
    match field {
        CallerField::Email => user.email.clone(),
        CallerField::UserId => Some(user.id.to_string()),
    }
}

fn principal_of(claims: &IdClaims, claim: &str) -> Option<String> {
    match claim {
        "sub" => Some(claims.subject.clone()),
        "email" => claims.email.clone(),
        other => claims
            .extra
            .get(other)
            .and_then(Value::as_str)
            .map(str::to_owned),
    }
}

fn same_issuer(configured: &str, recorded: &str) -> bool {
    configured.trim_end_matches('/') == recorded.trim_end_matches('/')
}

fn digest(domain: &[u8], parts: &[&str]) -> Vec<u8> {
    let mut hasher = Sha256::new();
    hasher.update(domain);
    for part in parts {
        hasher.update((part.len() as u64).to_be_bytes());
        hasher.update(part.as_bytes());
    }
    hasher.finalize().to_vec()
}

fn binding_proof(user: UserId, caller: &str, issuer: &str, subject: &str) -> Vec<u8> {
    digest(PROOF_DOMAIN, &[&user.to_string(), caller, issuer, subject])
}

fn lock_name(user: UserId, server: McpServerId) -> String {
    hex::encode(digest(
        LOCK_DOMAIN,
        &[&user.to_string(), &server.to_string()],
    ))
}

/// An upstream 403 that asks for more scope (RFC 6750 `insufficient_scope`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InsufficientScope {
    scopes: Vec<String>,
}

impl InsufficientScope {
    pub fn from_www_authenticate(header: &str) -> Option<InsufficientScope> {
        let params = auth_params(header);
        let value = |name: &str| {
            params
                .iter()
                .find(|(key, _)| key.eq_ignore_ascii_case(name))
                .map(|(_, value)| value.as_str())
        };
        if value("error") != Some("insufficient_scope") {
            return None;
        }
        let scopes: Vec<String> = value("scope")?
            .split_whitespace()
            .map(str::to_owned)
            .collect();
        let valid = !scopes.is_empty()
            && scopes.len() <= MAX_CHALLENGE_SCOPES
            && scopes.iter().all(|scope| {
                scope.len() <= MAX_SCOPE_BYTES
                    && scope
                        .bytes()
                        .all(|b| b.is_ascii_graphic() && b != b'"' && b != b'\\')
            });
        valid.then_some(InsufficientScope { scopes })
    }

    pub fn scopes(&self) -> &[String] {
        &self.scopes
    }

    /// The scopes to put into the challenge the gateway returns downstream: as they are for a
    /// server of its own route, `litellm:mcp_scope:{server}:{scope}` in the aggregate.
    pub fn challenge_scopes(&self, discovery: DiscoveryMode, prefix: &Prefix) -> Vec<String> {
        match discovery {
            DiscoveryMode::PerServer => self.scopes.clone(),
            DiscoveryMode::Aggregate => self
                .scopes
                .iter()
                .map(|scope| encode_upstream(prefix, scope))
                .collect(),
        }
    }
}

fn auth_params(header: &str) -> Vec<(String, String)> {
    let mut params = Vec::new();
    let mut rest = header;
    while let Some(eq) = rest.find('=') {
        let (head, tail) = rest.split_at(eq);
        let key = head
            .rsplit(|c: char| c == ',' || c.is_whitespace())
            .next()
            .unwrap_or_default()
            .to_owned();
        let tail = tail.trim_start_matches('=');
        let (value, next) = match tail.strip_prefix('"') {
            Some(quoted) => match quoted.find('"') {
                Some(end) => (
                    quoted.get(..end).unwrap_or_default().to_owned(),
                    quoted.get(end + 1..).unwrap_or_default(),
                ),
                None => (quoted.to_owned(), ""),
            },
            None => {
                let end = tail.find(',').unwrap_or(tail.len());
                (
                    tail.get(..end).unwrap_or_default().trim().to_owned(),
                    tail.get(end..).unwrap_or_default(),
                )
            }
        };
        params.push((key, value));
        rest = next;
    }
    params
}

impl fmt::Debug for GatewayUser {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GatewayUser")
            .field("id", &self.id)
            .field("org", &self.org)
            .finish_non_exhaustive()
    }
}
