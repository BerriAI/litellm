//! The BYOK page flow (design §8.10.12 "BYOK 页面流"): a user types their own upstream API key into
//! a gateway page and the MCP client receives a session token for that one server.
//!
//! The submitted key is sealed in `FlowStore` for five minutes, in `FlowStore` and not in a process
//! dictionary, so the page and the token endpoint may be served by different instances. Redemption
//! is a single atomic take, needs S256 PKCE, and writes the key into the user's credentials only
//! then. The flow serves loopback redirects alone and the token it ends in carries the scope
//! `mcp:byok:{server}` for that server's resource only.

use std::collections::BTreeSet;
use std::future::Future;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use litellm_domain::ids::{McpServerId, TeamId, UserId};
use litellm_domain::oauth::grant::GrantKind;
use litellm_domain::oauth::pkce::{valid_challenge_method, verify_s256};
use litellm_domain::oauth::redirect::{exact_match, is_loopback};
use litellm_domain::oauth::scope::OAuthScope;
use litellm_ports::clock::{Clock, SecretRng};
use litellm_ports::oauth::GrantRepo;
use litellm_ports::secrets::SubkeyPurpose;
use litellm_ports::sessions::{FlowKind, FlowStore};
use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};
use url::Url;

use super::authorize::UserTeams;
use super::grants::{GrantService, IssuedTokens, NewGrant};
use super::registration::ClientResolver;
use super::{
    OAuthConfig, OAuthError, OAuthErrorKind, Sealer, SharedKeys, random_token, sha256_hex,
};

const BYOK_TTL: Duration = Duration::from_secs(300);
const BYOK_AAD_PREFIX: &str = "lgw-oauth-byok-v1|";
const CHALLENGE_LEN: usize = 43;

/// A server that takes a key from the user, as the user may see it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ByokTarget {
    /// The canonical server name the resource URL is built from.
    pub name: String,
}

pub trait ByokServers: Send + Sync {
    /// The server when it is active, visible to `user` and authenticates with a user supplied key;
    /// `None` otherwise, which a caller cannot tell from a missing server.
    fn target(
        &self,
        user: UserId,
        server: McpServerId,
    ) -> impl Future<Output = Result<Option<ByokTarget>, OAuthError>> + Send;

    /// Stores `key` as the user's credential for `server`, audited as the user's own write.
    fn store_key(
        &self,
        user: UserId,
        server: McpServerId,
        key: SecretValue,
    ) -> impl Future<Output = Result<(), OAuthError>> + Send;
}

/// The page's parameters, as the client sent them to `GET /v1/mcp/oauth/authorize`.
#[derive(Debug, Clone)]
pub struct ByokRequest {
    pub server: McpServerId,
    pub client_id: String,
    pub redirect_uri: String,
    pub code_challenge: String,
    pub code_challenge_method: String,
    pub state: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct ByokRecord {
    api_key: String,
    server: String,
    code_challenge: String,
    redirect_uri: String,
    client_wire: String,
    user: String,
    expires_at: i64,
}

pub struct ByokService<C, F, G, T, S> {
    clients: Arc<C>,
    flows: F,
    grants: Arc<GrantService<G>>,
    teams: T,
    servers: S,
    sealer: Sealer<SharedKeys>,
    rng: Arc<dyn SecretRng>,
    clock: Arc<dyn Clock>,
    cfg: Arc<OAuthConfig>,
}

impl<C, F, G, T, S> ByokService<C, F, G, T, S>
where
    C: ClientResolver,
    F: FlowStore,
    G: GrantRepo,
    T: UserTeams,
    S: ByokServers,
{
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        clients: Arc<C>,
        flows: F,
        grants: Arc<GrantService<G>>,
        teams: T,
        servers: S,
        keys: SharedKeys,
        rng: Arc<dyn SecretRng>,
        clock: Arc<dyn Clock>,
        cfg: Arc<OAuthConfig>,
    ) -> ByokService<C, F, G, T, S> {
        ByokService {
            clients,
            flows,
            grants,
            teams,
            servers,
            sealer: Sealer::new(keys, SubkeyPurpose::OAuthFlow),
            rng,
            clock,
            cfg,
        }
    }

    /// Checks the page request: a registered client and exact redirect URI on loopback, S256
    /// PKCE, and a server this user may give a key for. Returns the server's name for the page.
    pub async fn check(&self, user: UserId, req: &ByokRequest) -> Result<ByokTarget, OAuthError> {
        let client = self.clients.resolve(&req.client_id).await?;
        let loopback = Url::parse(&req.redirect_uri).is_ok_and(|url| is_loopback(&url));
        if !loopback || !exact_match(&client.redirect_uris, &req.redirect_uri) {
            return Err(OAuthError::new(
                OAuthErrorKind::InvalidRedirectUri,
                "this flow only serves registered loopback redirect uris",
            ));
        }
        if !valid_challenge_method(&req.code_challenge_method)
            || req.code_challenge.len() != CHALLENGE_LEN
        {
            return Err(OAuthError::invalid_request(
                "a S256 code_challenge is required",
            ));
        }
        self.servers
            .target(user, req.server)
            .await?
            .ok_or_else(|| OAuthError::access_denied("the server does not take a user key"))
    }

    /// Parks the submitted key under a fresh code and returns the redirect back to the client.
    /// The caller has checked the login session and the CSRF token.
    pub async fn submit(
        &self,
        user: UserId,
        req: &ByokRequest,
        api_key: SecretValue,
    ) -> Result<String, OAuthError> {
        self.check(user, req).await?;
        let client = self.clients.resolve(&req.client_id).await?;
        if api_key.expose().is_empty() {
            return Err(OAuthError::invalid_request("the key is empty"));
        }
        let code = random_token(self.rng.as_ref());
        let key = sha256_hex(&code);
        let record = ByokRecord {
            api_key: api_key.expose().to_owned(),
            server: req.server.to_string(),
            code_challenge: req.code_challenge.clone(),
            redirect_uri: req.redirect_uri.clone(),
            client_wire: client.wire_id,
            user: user.to_string(),
            expires_at: self
                .clock
                .now()
                .as_second()
                .saturating_add(i64::try_from(BYOK_TTL.as_secs()).unwrap_or(0)),
        };
        let plain = serde_json::to_vec(&record).map_err(|_| OAuthError::server_error())?;
        let sealed = self
            .sealer
            .seal(format!("{BYOK_AAD_PREFIX}{key}").as_bytes(), &plain)?;
        self.flows
            .put(FlowKind::ByokCode, &key, &sealed, BYOK_TTL)
            .await
            .map_err(|_| OAuthError::unavailable())?;
        let mut url = Url::parse(&req.redirect_uri).map_err(|_| OAuthError::server_error())?;
        {
            let mut query = url.query_pairs_mut();
            query.append_pair("code", &code);
            if let Some(state) = &req.state {
                query.append_pair("state", state);
            }
            query.append_pair("iss", &self.cfg.issuer());
        }
        tracing::info!(event = "oauth_byok_code_issued", %user, server = %req.server);
        Ok(url.to_string())
    }

    /// Redeems the code: PKCE and the redirect URI must match, the key is stored as the user's
    /// credential, and the client gets a session token for that one server.
    pub async fn token(
        &self,
        client_id: &str,
        code: &SecretValue,
        redirect_uri: Option<&str>,
        verifier: Option<&SecretValue>,
    ) -> Result<IssuedTokens, OAuthError> {
        let client = self.clients.resolve(client_id).await?;
        let key = sha256_hex(code.expose());
        let invalid = || OAuthError::invalid_grant("the code is not valid");
        let sealed = self
            .flows
            .take(FlowKind::ByokCode, &key)
            .await
            .map_err(|_| OAuthError::unavailable())?
            .ok_or_else(invalid)?;
        let plain = self
            .sealer
            .open(format!("{BYOK_AAD_PREFIX}{key}").as_bytes(), &sealed)?
            .ok_or_else(invalid)?;
        let record: ByokRecord = serde_json::from_slice(&plain).map_err(|_| invalid())?;
        if record.expires_at <= self.clock.now().as_second()
            || record.client_wire != client.wire_id
            || redirect_uri.map(str::as_bytes) != Some(record.redirect_uri.as_bytes())
        {
            return Err(invalid());
        }
        let verifier =
            verifier.ok_or_else(|| OAuthError::invalid_request("code_verifier is required"))?;
        if !verify_s256(verifier.expose(), &record.code_challenge) {
            return Err(OAuthError::invalid_grant(
                "the code verifier does not match",
            ));
        }
        let user = UserId::from_str(&record.user).map_err(|_| invalid())?;
        let server = McpServerId::from_str(&record.server).map_err(|_| invalid())?;
        let target = self
            .servers
            .target(user, server)
            .await?
            .ok_or_else(|| OAuthError::access_denied("the server does not take a user key"))?;
        let team: TeamId = self
            .teams
            .teams(user)
            .await?
            .first()
            .map(|team| team.id)
            .ok_or_else(|| OAuthError::access_denied("the user belongs to no team"))?;
        self.servers
            .store_key(user, server, SecretValue::new(record.api_key))
            .await?;
        let audience = Url::parse(&self.cfg.url(&format!("{}/mcp", target.name)))
            .map_err(|_| OAuthError::server_error())?;
        self.grants
            .issue(NewGrant {
                user,
                client: &client,
                team,
                key: None,
                kind: GrantKind::Mcp,
                scopes: BTreeSet::from([OAuthScope::McpByok(server)]),
                audience,
            })
            .await
    }
}
