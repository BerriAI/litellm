//! `POST /token` for the `authorization_code` and `refresh_token` grants (design §8.10.12, RFC
//! 6749 §4.1.3 and §6, RFC 7636 §4.6).
//!
//! The code is taken from `FlowStore` with one atomic read-and-delete before anything about it is
//! judged, so of any number of concurrent redemptions exactly one sees it and a wrong verifier or
//! redirect URI burns it. Clients are public: `client_id` identifies and PKCE authenticates.

use std::collections::BTreeSet;
use std::str::FromStr;
use std::sync::Arc;

use litellm_domain::ids::{TeamId, UserId};
use litellm_domain::oauth::grant::GrantKind;
use litellm_domain::oauth::pkce::verify_s256;
use litellm_domain::oauth::scope::OAuthScope;
use litellm_ports::clock::Clock;
use litellm_ports::oauth::GrantRepo;
use litellm_ports::secrets::SubkeyPurpose;
use litellm_ports::sessions::{FlowKind, FlowStore};
use litellm_util::secret::SecretValue;
use url::Url;

use super::authorize::{CODE_AAD_PREFIX, CodeRecord};
use super::grants::{GrantService, IssuedTokens, NewGrant};
use super::registration::ClientResolver;
use super::{OAuthError, Sealer, SharedKeys, sha256_hex};

/// What `POST /token` with `grant_type=authorization_code` presents.
pub struct CodeExchange<'a> {
    pub client_id: &'a str,
    pub code: &'a SecretValue,
    pub redirect_uri: Option<&'a str>,
    pub code_verifier: Option<&'a SecretValue>,
}

pub struct TokenService<C, F, G> {
    clients: Arc<C>,
    flows: F,
    grants: Arc<GrantService<G>>,
    sealer: Sealer<SharedKeys>,
    clock: Arc<dyn Clock>,
}

impl<C, F, G> TokenService<C, F, G>
where
    C: ClientResolver,
    F: FlowStore,
    G: GrantRepo,
{
    pub fn new(
        clients: Arc<C>,
        flows: F,
        grants: Arc<GrantService<G>>,
        keys: SharedKeys,
        clock: Arc<dyn Clock>,
    ) -> TokenService<C, F, G> {
        TokenService {
            clients,
            flows,
            grants,
            sealer: Sealer::new(keys, SubkeyPurpose::OAuthFlow),
            clock,
        }
    }

    pub async fn authorization_code(
        &self,
        req: CodeExchange<'_>,
    ) -> Result<IssuedTokens, OAuthError> {
        let client = self.clients.resolve(req.client_id).await?;
        let key = sha256_hex(req.code.expose());
        let sealed = self
            .flows
            .take(FlowKind::OAuthCode, &key)
            .await
            .map_err(|_| OAuthError::unavailable())?
            .ok_or_else(|| OAuthError::invalid_grant("the authorization code is not valid"))?;
        let invalid = || OAuthError::invalid_grant("the authorization code is not valid");
        let plain = self
            .sealer
            .open(format!("{CODE_AAD_PREFIX}{key}").as_bytes(), &sealed)?
            .ok_or_else(invalid)?;
        let record: CodeRecord = serde_json::from_slice(&plain).map_err(|_| invalid())?;
        if record.expires_at <= self.clock.now().as_second() {
            return Err(invalid());
        }
        if record.client_wire != client.wire_id {
            return Err(invalid());
        }
        // The redirect URI of the request must equal the one the code was issued for, byte for
        // byte, and a request that omits it cannot redeem a code that was issued with one.
        if req.redirect_uri.map(str::as_bytes) != Some(record.redirect_uri.as_bytes()) {
            return Err(invalid());
        }
        let verifier = req
            .code_verifier
            .ok_or_else(|| OAuthError::invalid_request("code_verifier is required"))?;
        if !verify_s256(verifier.expose(), &record.challenge) {
            tracing::warn!(event = "oauth_pkce_verification_failed", client = %client.wire_id);
            return Err(OAuthError::invalid_grant(
                "the code verifier does not match",
            ));
        }
        let user = UserId::from_str(&record.user).map_err(|_| invalid())?;
        let team = TeamId::from_str(&record.team).map_err(|_| invalid())?;
        let scopes = record
            .scopes
            .iter()
            .map(|raw| OAuthScope::from_str(raw).map_err(|()| invalid()))
            .collect::<Result<BTreeSet<_>, _>>()?;
        let audience = Url::parse(&record.audience).map_err(|_| invalid())?;
        let kind = record
            .grant_kind
            .parse::<GrantKind>()
            .map_err(|_| invalid())?;
        self.grants
            .issue(NewGrant {
                user,
                client: &client,
                team,
                key: None,
                kind,
                scopes,
                audience,
            })
            .await
    }

    pub async fn refresh_token(
        &self,
        client_id: &str,
        refresh: &SecretValue,
    ) -> Result<IssuedTokens, OAuthError> {
        let client = self.clients.resolve(client_id).await?;
        self.grants.refresh(refresh, &client).await
    }
}
