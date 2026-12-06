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

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::authz::{
    Action, AdminResource, AuthMethod, KeyScope, Target, gateway_token_key_scopes,
};
use litellm_domain::ids::{ApiKeyId, EventId, McpServerId, OAuthGrantId, TeamId, UserId};
use litellm_domain::mcp::session::RouteScope;
use litellm_domain::oauth::grant::{GrantKind, GrantRow, RefreshOutcome, access_ttl, refresh_ttl};
use litellm_domain::oauth::scope::{OAuthScope, audience_ok};
use litellm_ports::clock::{Clock, IdGen, SecretRng};
pub use litellm_ports::oauth::GrantSummary;
use litellm_ports::oauth::{
    AccessClaims, AccessTokenSigner, AccessTokenVerifier, GrantAdminRepo, GrantRecord, GrantRepo,
    OAuthStoreError, VerifiedAccess, VerifyError,
};
use litellm_ports::tenancy::Actor;
use litellm_util::secret::SecretValue;
use url::Url;

use super::envelope::{BridgeEnvelopes, EnvelopeKind, EnvelopeRefusal, Opened};
use super::registration::ClientRecord;
use super::{OAuthConfig, OAuthError, random_token, sha256};
use crate::admin::failure::AdminFailure;
use crate::admin::scope::permit;
use crate::admin::tenancy::audit_entry;
use crate::auth::{ApiCredentials, AuthError, Credentials, Selected, Selection};
use crate::platform::acting_user;
use crate::identity::api_auth::{AdminTokens, GrantedMcp};
use crate::mcp::session::{Admission, McpAdmission};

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

/// The authorizations given to the gateway's authorization server, as the management API shows
/// them (design §8.11.1 `oauth-clients`, `oauth_clients:read/write` scope P;M, ruling 137): every
/// user lists and revokes its own grant families; a platform administrator any user's. A grant
/// the caller may not revoke is a 404, so the route is no oracle on other users' grants.
pub trait OAuthClientFlows: Send + Sync + 'static {
    /// The grant families of `user`, the caller's own when `None`.
    fn list(
        &self,
        actor: &Actor,
        user: Option<UserId>,
    ) -> impl std::future::Future<Output = Result<Vec<GrantSummary>, AdminFailure>> + Send;

    /// Revokes the whole family `grant`; revoking a family that is already revoked succeeds.
    fn revoke(
        &self,
        actor: &Actor,
        grant: OAuthGrantId,
    ) -> impl std::future::Future<Output = Result<(), AdminFailure>> + Send;
}

pub struct OAuthClientAdmin<G> {
    grants: G,
    ids: Arc<dyn IdGen>,
}

impl<G: GrantRepo + GrantAdminRepo> OAuthClientAdmin<G> {
    pub fn new(grants: G, ids: Arc<dyn IdGen>) -> OAuthClientAdmin<G> {
        OAuthClientAdmin { grants, ids }
    }
}

/// The Target of a grant family: it belongs to its user and to no organization, so a platform
/// administrator or the user itself reaches it.
fn grant_target(owner: UserId) -> Target {
    Target {
        owner_user: Some(owner),
        ..Target::default()
    }
}

fn store_failure(error: OAuthStoreError) -> AdminFailure {
    tracing::error!(%error, "oauth_client_admin_store_failed");
    AdminFailure::Persistence
}

impl<G: GrantRepo + GrantAdminRepo + 'static> OAuthClientFlows for OAuthClientAdmin<G> {
    async fn list(
        &self,
        actor: &Actor,
        user: Option<UserId>,
    ) -> Result<Vec<GrantSummary>, AdminFailure> {
        let owner = user
            .or_else(|| acting_user(actor))
            .ok_or_else(|| AdminFailure::InvalidRequest {
                reason: "`user` is required for a caller without a user".to_owned(),
            })?;
        permit(
            actor,
            &Action::Read(AdminResource::OauthClients),
            &grant_target(owner),
        )?;
        self.grants.list(owner).await.map_err(store_failure)
    }

    async fn revoke(&self, actor: &Actor, grant: OAuthGrantId) -> Result<(), AdminFailure> {
        let record = self
            .grants
            .get(grant)
            .await
            .map_err(store_failure)?
            .ok_or(AdminFailure::NotFound)?;
        permit(
            actor,
            &Action::Write(AdminResource::OauthClients),
            &grant_target(record.user),
        )
        .map_err(|_| AdminFailure::NotFound)?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        let revoked = self
            .grants
            .revoke_audited(&audit, grant, record.user)
            .await
            .map_err(store_failure)?;
        tracing::info!(event = "oauth_grant_revoked", %grant, revoked, by = %actor.audit_id);
        Ok(())
    }
}

/// Admission of the gateway's own credentials at the MCP routes (design §8.10.12): an access token
/// is verified (algorithm, key id, issuer, expiry), must name the resource of the route, and is
/// good only while its grant stands: the family is read on every request, so a revocation applies
/// at once. The grant selects the user, or the key a mapped assertion stands for, and the
/// authenticator loads that entity again, so a revoked key, a disabled user or a changed
/// membership ends the grant's access. A bridge envelope is opened here too.
pub struct GatewayAdmission<G> {
    grants: G,
    verifier: Arc<dyn AccessTokenVerifier>,
    envelopes: Arc<BridgeEnvelopes>,
    clock: Arc<dyn Clock>,
    cfg: Arc<OAuthConfig>,
}

impl<G: GrantRepo> GatewayAdmission<G> {
    pub fn new(
        grants: G,
        verifier: Arc<dyn AccessTokenVerifier>,
        envelopes: Arc<BridgeEnvelopes>,
        clock: Arc<dyn Clock>,
        cfg: Arc<OAuthConfig>,
    ) -> GatewayAdmission<G> {
        GatewayAdmission {
            grants,
            verifier,
            envelopes,
            clock,
            cfg,
        }
    }

    /// The envelope an upstream credential slot holds. `None` is a credential that is not an
    /// envelope of this gateway, which is the upstream's own; an envelope that is expired, of the
    /// wrong kind or altered is refused.
    fn opened(&self, token: &SecretValue) -> Result<Option<Opened>, AuthError> {
        match self.envelopes.open(token, EnvelopeKind::Access) {
            Ok(opened) => Ok(Some(opened)),
            Err(EnvelopeRefusal::NotAnEnvelope) if !self.envelopes.claims_to_be_envelope(token) => {
                Ok(None)
            }
            Err(refusal) => {
                tracing::info!(event = "mcp_envelope_refused", reason = %refusal);
                Err(AuthError::Unauthenticated)
            }
        }
    }

    /// The grant a verified access token stands for, read again on every request: the token must
    /// name the resource of `scope`, and its family must still stand (not revoked, refresh not
    /// expired) for the same user, team, audience and at least the token's scopes. The one check
    /// behind the MCP routes and the management API.
    async fn live_grant(
        &self,
        access: &VerifiedAccess,
        scope: &RouteScope,
    ) -> Result<GrantRecord, AuthError> {
        if !audience_ok(&access.aud, scope, &self.cfg.public_base) {
            tracing::info!(event = "mcp_token_refused", reason = "audience", grant = %access.grant_id);
            return Err(AuthError::Unauthenticated);
        }
        self.grants
            .get(access.grant_id)
            .await
            .map_err(|error| {
                tracing::error!(%error, "oauth_grant_lookup_failed");
                AuthError::Unavailable
            })?
            .filter(|record| {
                !record.row.revoked
                    && self.clock.now() < record.row.refresh_expires_at
                    && record.user == access.sub
                    && record.team == access.team_id
                    && record.audience == access.aud
                    && access.scopes.is_subset(&record.scopes)
            })
            .ok_or_else(|| {
                tracing::info!(event = "mcp_token_refused", reason = "grant", grant = %access.grant_id);
                AuthError::Unauthenticated
            })
    }

    async fn granted(
        &self,
        access: VerifiedAccess,
        creds: &ApiCredentials,
        scope: &RouteScope,
    ) -> Result<Admission, AuthError> {
        let record = self.live_grant(&access, scope).await?;
        let (full, only_server) = mcp_reach(&record.scopes);
        if !full && only_server.is_none() {
            return Err(AuthError::Forbidden);
        }
        let entity = match record.key {
            Some(key) => Selected::Key(key),
            None => Selected::User {
                user: record.user,
                team: Some(record.team),
                email: None,
            },
        };
        let envelope = creds
            .upstream
            .as_ref()
            .map(|token| self.opened(token))
            .transpose()?
            .flatten();
        Ok(Admission {
            granted: Some(GrantedMcp {
                selection: Selection {
                    method: AuthMethod::GatewayOAuth { grant: record.id },
                    entity,
                    scopes: BTreeSet::from([KeyScope::Mcp]),
                    scope_org: None,
                },
                client_id: Some(access.client_id),
                upstream_credential: creds.upstream.clone(),
                consumed: creds.consumed.clone(),
            }),
            envelope,
            only_server: if full { None } else { only_server },
        })
    }

    /// A bridge envelope as the gateway credential: its user, loaded again, is the principal.
    fn alone(&self, opened: Opened, creds: &ApiCredentials) -> Result<Admission, AuthError> {
        let user = opened.subject.parse::<UserId>().map_err(|_| {
            tracing::info!(event = "mcp_envelope_refused", reason = "subject");
            AuthError::Unauthenticated
        })?;
        Ok(Admission {
            granted: Some(GrantedMcp {
                selection: Selection {
                    method: AuthMethod::BridgeEnvelope {
                        server: opened.server,
                    },
                    entity: Selected::User {
                        user,
                        team: opened.team,
                        email: None,
                    },
                    scopes: BTreeSet::from([KeyScope::Mcp]),
                    scope_org: None,
                },
                client_id: None,
                upstream_credential: None,
                consumed: creds.consumed.clone(),
            }),
            only_server: Some(opened.server),
            envelope: Some(opened),
        })
    }

    async fn judge(
        &self,
        creds: &ApiCredentials,
        scope: &RouteScope,
    ) -> Result<Admission, AuthError> {
        let Some(gateway) = &creds.gateway else {
            return Ok(Admission {
                envelope: creds
                    .upstream
                    .as_ref()
                    .map(|token| self.opened(token))
                    .transpose()?
                    .flatten(),
                ..Admission::default()
            });
        };
        match self.verifier.verify(gateway.token(), self.clock.now()) {
            Ok(access) => return self.granted(access, creds, scope).await,
            Err(VerifyError::Expired | VerifyError::NotYetValid | VerifyError::WrongAudience) => {
                tracing::info!(event = "mcp_token_refused", reason = "claims");
                return Err(AuthError::Unauthenticated);
            }
            Err(_) => {}
        }
        if let Some(opened) = self.opened(gateway.token())? {
            if creds.upstream.is_some() {
                return Err(AuthError::Unauthenticated);
            }
            return self.alone(opened, creds);
        }
        Ok(Admission {
            envelope: creds
                .upstream
                .as_ref()
                .map(|token| self.opened(token))
                .transpose()?
                .flatten(),
            ..Admission::default()
        })
    }
}

/// What the scopes of a grant let it reach on the MCP routes: every route (`mcp`, `litellm:mcp`),
/// or only the one server a BYOK scope names.
fn mcp_reach(scopes: &BTreeSet<OAuthScope>) -> (bool, Option<McpServerId>) {
    let full = scopes
        .iter()
        .any(|scope| matches!(scope, OAuthScope::Mcp | OAuthScope::LitellmMcp));
    let only = scopes.iter().find_map(|scope| match scope {
        OAuthScope::McpByok(server) => Some(*server),
        _ => None,
    });
    (full, only)
}

impl<G: GrantRepo> GatewayAdmission<G> {
    /// The management-API selection of a bearer gateway access token (design §8.21.8): the same
    /// verification and grant reload as the MCP routes, for the CLI login grant only, resolving
    /// to its user with the admin scopes of the token (`admin:read`, `admin:write`) and never
    /// `mcp` or `inference`. The user's own roles judge what those scopes may do.
    async fn admin_selection(&self, creds: &Credentials) -> Result<Selection, AuthError> {
        let Credentials::Bearer(token) = creds else {
            return Err(AuthError::Unauthenticated);
        };
        let access = self.verifier.verify(token, self.clock.now()).map_err(|_| {
            tracing::info!(event = "admin_token_refused", reason = "claims");
            AuthError::Unauthenticated
        })?;
        let record = self.live_grant(&access, &RouteScope::Aggregate).await?;
        if record.kind != GrantKind::Cli || record.key.is_some() {
            tracing::info!(event = "admin_token_refused", reason = "not_cli_grant", grant = %record.id);
            return Err(AuthError::Forbidden);
        }
        let scopes: BTreeSet<KeyScope> = gateway_token_key_scopes(&access.scopes)
            .into_iter()
            .filter(|scope| matches!(scope, KeyScope::AdminRead | KeyScope::AdminWrite))
            .collect();
        if scopes.is_empty() {
            tracing::info!(event = "admin_token_refused", reason = "no_admin_scope", grant = %record.id);
            return Err(AuthError::Forbidden);
        }
        Ok(Selection {
            method: AuthMethod::GatewayOAuth { grant: record.id },
            entity: Selected::User {
                user: record.user,
                team: Some(record.team),
                email: None,
            },
            scopes,
            scope_org: None,
        })
    }
}

impl<G: GrantRepo + 'static> AdminTokens for GatewayAdmission<G> {
    fn recognizes(&self, creds: &Credentials) -> bool {
        let Credentials::Bearer(token) = creds else {
            return false;
        };
        matches!(
            self.verifier.verify(token, self.clock.now()),
            Ok(_)
                | Err(VerifyError::Expired | VerifyError::NotYetValid | VerifyError::WrongAudience)
        )
    }

    fn select<'a>(&'a self, creds: &'a Credentials) -> BoxFuture<'a, Result<Selection, AuthError>> {
        Box::pin(self.admin_selection(creds))
    }
}

impl<G: GrantRepo + 'static> McpAdmission for GatewayAdmission<G> {
    fn admit<'a>(
        &'a self,
        creds: &'a ApiCredentials,
        scope: &'a RouteScope,
    ) -> BoxFuture<'a, Result<Admission, AuthError>> {
        Box::pin(self.judge(creds, scope))
    }
}
