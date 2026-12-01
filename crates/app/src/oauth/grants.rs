//! Grant families and the tokens of a grant (design §8.10.12 "网关会话 token", "令牌与撤销").
//!
//! A grant is one authorization of a client by a user for a resource. Its access tokens are short
//! lived EdDSA JWTs that carry identity only; its refresh token is an opaque random value of which
//! only the SHA-256 is stored, rotated on every use. Presenting a retired refresh token is a leak:
//! the whole family is revoked. PostgreSQL is the only truth, so a Redis outage never lets a
//! revoked token through.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::ids::{ApiKeyId, OAuthGrantId, TeamId, UserId};
use litellm_domain::oauth::grant::{GrantKind, GrantRow, RefreshOutcome, access_ttl, refresh_ttl};
use litellm_domain::oauth::scope::OAuthScope;
use litellm_ports::clock::{Clock, IdGen, SecretRng};
use litellm_ports::oauth::{
    AccessClaims, AccessTokenSigner, AccessTokenVerifier, GrantRecord, GrantRepo,
};
use litellm_util::secret::SecretValue;
use url::Url;

use super::registration::ClientRecord;
use super::{OAuthError, random_token, sha256};

/// What a grant is created for.
#[derive(Debug, Clone)]
pub struct NewGrant<'a> {
    pub user: UserId,
    pub client: &'a ClientRecord,
    pub team: TeamId,
    /// The key the grant stands for when a `jwt_key_mappings` row decided the principal.
    pub key: Option<ApiKeyId>,
    pub kind: GrantKind,
    pub scopes: BTreeSet<OAuthScope>,
    pub audience: Url,
}

/// The token response of a grant, before it is rendered.
#[derive(Debug, Clone)]
pub struct IssuedTokens {
    pub access_token: SecretValue,
    pub refresh_token: SecretValue,
    pub expires_in: Duration,
    pub scope: String,
    pub grant: OAuthGrantId,
}

/// What introspection tells about a token. Everything but `active` is absent for an inactive one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Introspection {
    pub active: bool,
    pub sub: Option<UserId>,
    pub client_id: Option<String>,
    pub scope: Option<String>,
    pub exp: Option<Timestamp>,
}

impl Introspection {
    const INACTIVE: Introspection = Introspection {
        active: false,
        sub: None,
        client_id: None,
        scope: None,
        exp: None,
    };
}

pub fn scope_text(scopes: &BTreeSet<OAuthScope>) -> String {
    scopes
        .iter()
        .map(OAuthScope::wire)
        .collect::<Vec<_>>()
        .join(" ")
}

pub struct GrantService<G> {
    grants: G,
    signer: Arc<dyn AccessTokenSigner>,
    verifier: Arc<dyn AccessTokenVerifier>,
    clock: Arc<dyn Clock>,
    rng: Arc<dyn SecretRng>,
    ids: Arc<dyn IdGen>,
}

impl<G: GrantRepo> GrantService<G> {
    pub fn new(
        grants: G,
        signer: Arc<dyn AccessTokenSigner>,
        verifier: Arc<dyn AccessTokenVerifier>,
        clock: Arc<dyn Clock>,
        rng: Arc<dyn SecretRng>,
        ids: Arc<dyn IdGen>,
    ) -> GrantService<G> {
        GrantService {
            grants,
            signer,
            verifier,
            clock,
            rng,
            ids,
        }
    }

    /// Creates the family and returns its first access and refresh token.
    pub async fn issue(&self, new: NewGrant<'_>) -> Result<IssuedTokens, OAuthError> {
        let now = self.clock.now();
        let refresh = SecretValue::new(random_token(self.rng.as_ref()));
        let id = OAuthGrantId::new(self.ids.ulid());
        let lifetime = jiff::SignedDuration::try_from(refresh_ttl(new.kind))
            .map_err(|_| OAuthError::server_error())?;
        let record = GrantRecord {
            id,
            user: new.user,
            client: new.client.id,
            team: new.team,
            key: new.key,
            kind: new.kind,
            scopes: new.scopes,
            audience: new.audience,
            row: GrantRow {
                current_refresh_hash: sha256(refresh.expose()),
                retired_refresh_hashes: Vec::new(),
                revoked: false,
                refresh_expires_at: now
                    .checked_add(lifetime)
                    .map_err(|_| OAuthError::server_error())?,
            },
            created_at: now,
        };
        self.grants.create(&record).await.map_err(|error| {
            tracing::error!(%error, "oauth_grant_create_failed");
            OAuthError::unavailable()
        })?;
        tracing::info!(event = "oauth_grant_issued", grant = %id, user = %record.user, client = %record.client, kind = record.kind.name());
        self.tokens(&record, &new.client.wire_id, refresh)
    }

    /// Rotates the refresh token of the family it belongs to. A token that is retired, unknown to
    /// the client presenting it, revoked or expired is `invalid_grant`; a retired one also
    /// revokes the family.
    pub async fn refresh(
        &self,
        presented: &SecretValue,
        client: &ClientRecord,
    ) -> Result<IssuedTokens, OAuthError> {
        let presented_hash = sha256(presented.expose());
        let record = self
            .grants
            .get_by_hash(&presented_hash)
            .await
            .map_err(|error| {
                tracing::error!(%error, "oauth_grant_lookup_failed");
                OAuthError::unavailable()
            })?
            .ok_or_else(|| OAuthError::invalid_grant("the refresh token is not valid"))?;
        if record.client != client.id || record.row.revoked {
            return Err(OAuthError::invalid_grant("the refresh token is not valid"));
        }
        let next = SecretValue::new(random_token(self.rng.as_ref()));
        let outcome = self
            .grants
            .rotate(
                record.id,
                &presented_hash,
                &sha256(next.expose()),
                self.clock.now(),
            )
            .await
            .map_err(|error| {
                tracing::error!(%error, "oauth_grant_rotate_failed");
                OAuthError::unavailable()
            })?;
        match outcome {
            RefreshOutcome::Rotated => self.tokens(&record, &client.wire_id, next),
            RefreshOutcome::ReuseDetected => {
                tracing::warn!(event = "oauth_refresh_reuse_revoked_family", grant = %record.id, user = %record.user);
                Err(OAuthError::invalid_grant("the refresh token is not valid"))
            }
            RefreshOutcome::Expired => Err(OAuthError::invalid_grant("the refresh token expired")),
        }
    }

    fn tokens(
        &self,
        record: &GrantRecord,
        client_wire_id: &str,
        refresh: SecretValue,
    ) -> Result<IssuedTokens, OAuthError> {
        let ttl = access_ttl(record.kind);
        let access = self
            .signer
            .sign(&AccessClaims {
                sub: record.user,
                client_id: client_wire_id.to_owned(),
                team_id: record.team,
                grant_id: record.id,
                aud: record.audience.clone(),
                scopes: record.scopes.clone(),
                ttl,
            })
            .map_err(|error| {
                tracing::error!(%error, "oauth_access_token_signing_failed");
                OAuthError::server_error()
            })?;
        Ok(IssuedTokens {
            access_token: access,
            refresh_token: refresh,
            expires_in: ttl,
            scope: scope_text(&record.scopes),
            grant: record.id,
        })
    }

    /// Whether the grant still stands: it exists, is not revoked and its refresh lifetime has not
    /// ended. Every request that presents an access token asks this.
    pub async fn is_active(&self, grant: OAuthGrantId) -> Result<bool, OAuthError> {
        let record = self.grants.get(grant).await.map_err(|error| {
            tracing::error!(%error, "oauth_grant_lookup_failed");
            OAuthError::unavailable()
        })?;
        Ok(record.is_some_and(|record| {
            !record.row.revoked && self.clock.now() < record.row.refresh_expires_at
        }))
    }

    pub async fn load(&self, grant: OAuthGrantId) -> Result<Option<GrantRecord>, OAuthError> {
        self.grants.get(grant).await.map_err(|error| {
            tracing::error!(%error, "oauth_grant_lookup_failed");
            OAuthError::unavailable()
        })
    }

    /// RFC 7009: the family of a refresh token is revoked; a token nobody knows is answered as a
    /// success, so the endpoint does not tell whether a token ever existed.
    pub async fn revoke_token(&self, token: &SecretValue) -> Result<(), OAuthError> {
        let hash = sha256(token.expose());
        let record = self.grants.get_by_hash(&hash).await.map_err(|error| {
            tracing::error!(%error, "oauth_grant_lookup_failed");
            OAuthError::unavailable()
        })?;
        if let Some(record) = record {
            self.revoke_family(record.id).await?;
        }
        Ok(())
    }

    pub async fn revoke_family(&self, family: OAuthGrantId) -> Result<bool, OAuthError> {
        let revoked = self.grants.revoke_family(family).await.map_err(|error| {
            tracing::error!(%error, "oauth_grant_revoke_failed");
            OAuthError::unavailable()
        })?;
        tracing::info!(event = "oauth_grant_revoked", grant = %family);
        Ok(revoked)
    }

    /// Revokes every grant of `user`: a disabled or deleted user, a logout.
    pub async fn revoke_for_user(&self, user: UserId) -> Result<u64, OAuthError> {
        let families = self.grants.revoke_for_user(user).await.map_err(|error| {
            tracing::error!(%error, "oauth_grant_revoke_failed");
            OAuthError::unavailable()
        })?;
        tracing::info!(event = "oauth_grants_revoked_for_user", %user, families);
        Ok(families)
    }

    /// RFC 7662 for access tokens and refresh tokens. A caller sees the details of its own
    /// tokens, and of other users' tokens only when `reads_all`; for anyone else's the answer is
    /// `inactive`, so introspection is no oracle on other users.
    pub async fn introspect(
        &self,
        token: &SecretValue,
        caller: Option<UserId>,
        reads_all: bool,
    ) -> Result<Introspection, OAuthError> {
        let now = self.clock.now();
        let found = match self.verifier.verify(token, now) {
            Ok(access) => {
                if !self.is_active(access.grant_id).await? {
                    return Ok(Introspection::INACTIVE);
                }
                Introspection {
                    active: true,
                    sub: Some(access.sub),
                    client_id: Some(access.client_id),
                    scope: Some(scope_text(&access.scopes)),
                    exp: Some(access.exp),
                }
            }
            Err(_) => {
                let record = self
                    .grants
                    .get_by_hash(&sha256(token.expose()))
                    .await
                    .map_err(|error| {
                        tracing::error!(%error, "oauth_grant_lookup_failed");
                        OAuthError::unavailable()
                    })?;
                match record {
                    Some(record)
                        if !record.row.revoked
                            && now < record.row.refresh_expires_at
                            && record.row.current_refresh_hash == sha256(token.expose()) =>
                    {
                        Introspection {
                            active: true,
                            sub: Some(record.user),
                            client_id: Some(record.client.to_string()),
                            scope: Some(scope_text(&record.scopes)),
                            exp: Some(record.row.refresh_expires_at),
                        }
                    }
                    _ => return Ok(Introspection::INACTIVE),
                }
            }
        };
        let own = caller.is_some() && found.sub == caller;
        Ok(if own || reads_all {
            found
        } else {
            Introspection::INACTIVE
        })
    }
}

/// Ends every grant of a user whose login session ended by logout.
pub struct RevokeGrantsOnLogout<G>(pub Arc<GrantService<G>>);

impl<G: GrantRepo + 'static> crate::identity::sessions::LogoutHook for RevokeGrantsOnLogout<G> {
    fn logged_out(&self, user: UserId) -> futures_util::future::BoxFuture<'_, ()> {
        Box::pin(async move {
            if let Err(error) = self.0.revoke_for_user(user).await {
                tracing::error!(%user, error = %error.description, "oauth_grants_not_revoked_on_logout");
            }
        })
    }
}
