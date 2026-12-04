use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use litellm_domain::ids::{AgentId, McpServerId, UserId};
use litellm_domain::mcp::auth::UpstreamAuth;
use litellm_domain::mcp::server::McpServerDef;
use litellm_infra_cloud_auth::aws::{AwsAuth, AwsAuthConfig};
use litellm_ports::mcp::{
    AwsIdentity, BuiltHeaders, ClientKey, HeaderBuildFailure, HeaderRequest, InboundHeaders,
    OAuthClientSecret, SubjectToken, TokenLock, UpstreamHeaders, UpstreamSecret,
    UpstreamTokenError, UpstreamTokens,
};
use litellm_ports::secrets::OrgRowSealer;
use litellm_ports::sessions::FlowStore;
use litellm_util::jws::SigningKey;
use litellm_util::secret::SecretValue;
use sha2::{Digest, Sha256};

use super::{AuthBuildError, HeaderBuilder, HeaderSpec, JwtSigner, ResolvedSecret};
use crate::oauth::{
    ClientCreds, IdJagClient, SubjectExchangeError, TokenError, TokenExchangeClient, TokenSource,
};

const MAX_CACHED_IDENTITIES: usize = 256;

fn identity_key(region: &str, identity: &AwsIdentity) -> [u8; 32] {
    let mut hasher = Sha256::new();
    let keys = identity.keys.as_ref();
    for part in [
        region,
        keys.map_or("", |keys| keys.access_key_id.as_str()),
        keys.map_or("", |keys| keys.secret_access_key.expose()),
        keys.and_then(|keys| keys.session_token.as_ref())
            .map_or("", SecretValue::expose),
        identity.role_arn.as_deref().unwrap_or_default(),
        identity.external_id.as_deref().unwrap_or_default(),
    ] {
        hasher.update((part.len() as u64).to_be_bytes());
        hasher.update(part.as_bytes());
    }
    hasher.finalize().into()
}

fn refused(error: &AuthBuildError) -> HeaderBuildFailure {
    match error {
        AuthBuildError::UnresolvedVariable(names) => {
            HeaderBuildFailure::UnresolvedVariables(names.clone())
        }
        AuthBuildError::SecretMismatch
        | AuthBuildError::ReservedHeader
        | AuthBuildError::InvalidHeader
        | AuthBuildError::OriginMismatch => HeaderBuildFailure::Refused,
    }
}

/// [`UpstreamHeaders`] over [`HeaderBuilder`]. The AWS identities it builds are kept per
/// identity, so the credentials an assumed role yields are reused across requests.
#[derive(Default)]
pub struct McpUpstreamHeaders {
    identities: Mutex<HashMap<[u8; 32], Arc<AwsAuth>>>,
}

impl McpUpstreamHeaders {
    pub fn new() -> McpUpstreamHeaders {
        McpUpstreamHeaders::default()
    }

    fn aws(
        &self,
        server: &McpServerDef,
        identity: &AwsIdentity,
    ) -> Result<Arc<AwsAuth>, HeaderBuildFailure> {
        let UpstreamAuth::AwsSigv4 {
            region, role_arn, ..
        } = &server.auth
        else {
            return Err(HeaderBuildFailure::Refused);
        };
        if server.owner_org.is_some() && identity.keys.is_none() {
            return Err(HeaderBuildFailure::Refused);
        }
        let key = identity_key(region, identity);
        let mut cache = self
            .identities
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(hit) = cache.get(&key) {
            return Ok(Arc::clone(hit));
        }
        let aws = AwsAuth::new(AwsAuthConfig {
            region: region.clone(),
            static_keys: identity.keys.as_ref().map(|keys| {
                (
                    keys.access_key_id.clone(),
                    keys.secret_access_key.clone(),
                    keys.session_token.clone(),
                )
            }),
            role_arn: identity.role_arn.clone().or_else(|| role_arn.clone()),
            external_id: identity.external_id.clone(),
        })
        .map(Arc::new)
        .map_err(|_| HeaderBuildFailure::Refused)?;
        if cache.len() >= MAX_CACHED_IDENTITIES {
            cache.clear();
        }
        cache.insert(key, Arc::clone(&aws));
        Ok(aws)
    }
}

impl UpstreamHeaders for McpUpstreamHeaders {
    fn build(
        &self,
        request: &HeaderRequest<'_>,
        secret: &UpstreamSecret,
        inbound: &InboundHeaders,
    ) -> Result<BuiltHeaders, HeaderBuildFailure> {
        let def = request.server;
        let resolved = match secret {
            UpstreamSecret::None => ResolvedSecret::None,
            UpstreamSecret::Value(value) => ResolvedSecret::Value(value.clone()),
            UpstreamSecret::Aws(identity) => ResolvedSecret::Aws(self.aws(def, identity)?),
        };
        let configured = def.url.as_ref().ok_or(HeaderBuildFailure::Refused)?;
        let built = HeaderBuilder::build(
            &HeaderSpec {
                auth: &def.auth,
                alias: def.alias.as_deref(),
                configured,
                allow_caller_override: request.allow_caller_override,
                static_headers: &def.static_headers,
                forward_headers: &def.forward_headers,
                variables: request.variables,
            },
            &resolved,
            request.target,
            inbound,
        )
        .map_err(|error| refused(&error))?;
        Ok(BuiltHeaders {
            headers: built.headers,
            signer: built.signer,
        })
    }
}

fn client_creds(client: &OAuthClientSecret) -> Result<ClientCreds, UpstreamTokenError> {
    match &client.key {
        Some(key) => {
            let signing =
                SigningKey::from_pem(key.pem.expose()).ok_or(UpstreamTokenError::Misconfigured)?;
            Ok(ClientCreds::with_signing_key(
                client.client_id.clone(),
                Arc::new(signing),
                key.kid.clone(),
            ))
        }
        None => Ok(ClientCreds::new(
            client.client_id.clone(),
            client.secret.clone(),
        )),
    }
}

fn token_error(error: &TokenError) -> UpstreamTokenError {
    match error {
        TokenError::NotClientCredentials
        | TokenError::ClientAuth(_)
        | TokenError::Rejected { .. } => UpstreamTokenError::Misconfigured,
        TokenError::InvalidResponse
        | TokenError::Blocked
        | TokenError::Timeout
        | TokenError::Unavailable
        | TokenError::Busy
        | TokenError::StoreUnavailable
        | TokenError::Sealing => UpstreamTokenError::Unavailable,
    }
}

fn exchange_error(error: &SubjectExchangeError) -> UpstreamTokenError {
    match error {
        SubjectExchangeError::SubjectRejected { .. } | SubjectExchangeError::StepUp { .. } => {
            UpstreamTokenError::SubjectRejected
        }
        SubjectExchangeError::NotApplicable
        | SubjectExchangeError::ClientAuth(_)
        | SubjectExchangeError::Misconfigured { .. } => UpstreamTokenError::Misconfigured,
        SubjectExchangeError::InvalidResponse
        | SubjectExchangeError::Blocked
        | SubjectExchangeError::Timeout
        | SubjectExchangeError::Unavailable
        | SubjectExchangeError::Busy
        | SubjectExchangeError::StoreUnavailable
        | SubjectExchangeError::Sealing => UpstreamTokenError::Unavailable,
    }
}

/// [`UpstreamTokens`] over the three token clients of this crate.
pub struct McpUpstreamTokens<F, S, L> {
    client_credentials: TokenSource<F, S, L>,
    exchange: TokenExchangeClient<F, S, L>,
    id_jag: IdJagClient<F, S, L>,
    jwt_signer: JwtSigner,
}

impl<F, S, L> McpUpstreamTokens<F, S, L> {
    pub fn new(
        client_credentials: TokenSource<F, S, L>,
        exchange: TokenExchangeClient<F, S, L>,
        id_jag: IdJagClient<F, S, L>,
        jwt_signer: JwtSigner,
    ) -> McpUpstreamTokens<F, S, L> {
        McpUpstreamTokens {
            client_credentials,
            exchange,
            id_jag,
            jwt_signer,
        }
    }
}

impl<F, S, L> McpUpstreamTokens<F, S, L>
where
    F: FlowStore,
    S: OrgRowSealer,
    L: TokenLock,
{
    /// Drops the cached id-jag token of one (user, server) pair on this instance and the shared
    /// sealed copy, after the pair's credentials changed.
    pub async fn forget(
        &self,
        user: UserId,
        server_id: McpServerId,
    ) -> Result<(), UpstreamTokenError> {
        self.id_jag
            .forget(user, server_id)
            .await
            .map_err(|error| exchange_error(&error))
    }
}

impl<F, S, L> UpstreamTokens for McpUpstreamTokens<F, S, L>
where
    F: FlowStore,
    S: OrgRowSealer,
    L: TokenLock,
{
    async fn client_credentials(
        &self,
        server: &McpServerDef,
        client: &OAuthClientSecret,
    ) -> Result<SecretValue, UpstreamTokenError> {
        let creds = client_creds(client)?;
        self.client_credentials
            .token(server, &creds)
            .await
            .map(|token| token.value)
            .map_err(|error| token_error(&error))
    }

    async fn exchange(
        &self,
        server: &McpServerDef,
        subject: &SubjectToken,
        client: Option<&OAuthClientSecret>,
    ) -> Result<SecretValue, UpstreamTokenError> {
        let creds = client.map(client_creds).transpose()?;
        self.exchange
            .token(server, subject, creds.as_ref())
            .await
            .map(|token| token.value)
            .map_err(|error| exchange_error(&error))
    }

    async fn id_jag(
        &self,
        user: UserId,
        server_id: McpServerId,
        server: &McpServerDef,
        subject: &SubjectToken,
        client: &OAuthClientSecret,
    ) -> Result<SecretValue, UpstreamTokenError> {
        let creds = client_creds(client)?;
        self.id_jag
            .token(user, server_id, server, subject, &creds)
            .await
            .map(|token| token.value)
            .map_err(|error| exchange_error(&error))
    }

    fn jwt_signer(
        &self,
        server: &McpServerDef,
        key: &ClientKey,
        sub: &str,
        agent: Option<AgentId>,
    ) -> Result<SecretValue, UpstreamTokenError> {
        self.jwt_signer.sign(server, key, sub, agent)
    }
}
