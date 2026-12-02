//! Invitations and onboarding (design §8.23.23; plan Task 27, D21): an administrator invites an
//! e-mail address into an organization or team, the invitee trades the link token for a
//! 15-minute AEAD onboarding token and claims it with a new password.
//!
//! The invitation link token is 256 random bits and only its sha256 is stored. The onboarding
//! token is sealed (AES-256-GCM) under a subkey derived from the KEK; what it names is checked
//! again against the database at claim time, and the claim itself is one conditional update, so
//! a token works once however often it is replayed. Every answer to a holder of a malformed,
//! foreign, tampered or mismatched token is `InvalidToken`: it never tells whether a user or an
//! invitation exists.

use std::future::Future;
use std::str::FromStr;
use std::sync::Arc;

use aes_gcm::aead::rand_core::RngCore;
use aes_gcm::aead::{Aead, KeyInit, OsRng, Payload};
use aes_gcm::{Aes256Gcm, Key, Nonce};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use jiff::{SignedDuration, Timestamp};
use litellm_domain::authz::{
    Action, AdminResource, Caller, Decision, Role, Subject, Target, authorize, role_ceiling_allows,
};
use litellm_domain::identity::login::{InviteEmailRejection, invitable_role, invite_email};
use litellm_domain::identity::password::{PasswordRejection, check_password};
use litellm_domain::identity::provider::ProviderKind;
use litellm_domain::ids::{EventId, InvitationId, MembershipId, OrgId, TeamId, UserId};
use litellm_domain::license::limits::LimitPoint;
use litellm_ports::clock::{Clock, IdGen};
pub use litellm_ports::identity::InvitationRow;
use litellm_ports::identity::{
    AcceptError, BreachedPasswords, ClaimError, ExistingAcceptance, IdentityRepo,
    IdentityRepoError, InvitationClaim, InvitationDelivery, InvitationRepo, LoginRepo,
    NewInvitation, PasswordHasher, TokenRotation,
};
use litellm_ports::idempotency::principal_id;
use litellm_ports::license::LimitContext;
use litellm_ports::secrets::{SubkeyPurpose, SubkeySource};
use litellm_ports::sessions::SessionStore;
use litellm_ports::tenancy::{
    Actor, AuditActorKind, AuditEntry, LimitTarget, TenancyError, TenancyRepo,
};
use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};
use url::Url;
use zeroize::Zeroizing;

use super::sessions::{IssuedSession, Sessions, random_token, token_hash, well_formed};
use crate::admin::failure::AdminFailure;
use crate::admin::tenancy::audit_entry;
use crate::admin::throttle::{AdminCallClass, AdminRateGate};
use crate::auth::RequestContext;
use crate::license::LicenseHandle;

/// How long an onboarding token can be claimed.
pub const ONBOARDING_TOKEN_TTL: SignedDuration = SignedDuration::from_mins(15);
/// How long a new invitation stays valid.
pub const INVITATION_TTL: SignedDuration = SignedDuration::from_hours(7 * 24);
const TOKEN_AAD: &[u8] = b"litellm-onboarding-v1";
const NONCE_LEN: usize = 12;
const MAX_TOKEN_CHARS: usize = 1024;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum OnboardingError {
    #[error("not permitted")]
    Forbidden,
    #[error("not found")]
    NotFound,
    #[error("the role is above the actor's role")]
    RoleAboveActor,
    #[error("the role cannot be granted by an invitation")]
    InvalidRole,
    #[error("invalid e-mail address: {0}")]
    InvalidEmail(InviteEmailRejection),
    #[error("the expiry is not in the future")]
    InvalidExpiry,
    #[error("an account already holds this address; sign in and ask an administrator to add you")]
    AccountExists,
    #[error("the organization requires single sign-on but has no active provider")]
    SsoUnavailable,
    #[error("the organization requires single sign-on")]
    PolicyRequiresSso,
    #[error("invalid token")]
    InvalidToken,
    #[error("the invitation has expired")]
    Expired,
    #[error("the invitation was already accepted")]
    AlreadyAccepted,
    #[error("the invitation was revoked")]
    Revoked,
    #[error(transparent)]
    PasswordRejected(#[from] PasswordRejection),
    #[error("password appears in a known breach")]
    Breached,
    #[error("the licensed number of users is exceeded")]
    LicenseLimit,
    #[error("too many invitations; retry after {retry_after} s")]
    RateLimited { retry_after: u64 },
    #[error("the invitation could not be delivered")]
    DeliveryFailed,
    #[error("onboarding is unavailable")]
    Unavailable,
}

fn unavailable(error: impl std::fmt::Display) -> OnboardingError {
    tracing::error!(%error, "onboarding dependency failed");
    OnboardingError::Unavailable
}

impl From<ClaimError> for OnboardingError {
    fn from(e: ClaimError) -> OnboardingError {
        match e {
            ClaimError::AlreadyAccepted => OnboardingError::AlreadyAccepted,
            ClaimError::Expired => OnboardingError::Expired,
            ClaimError::Revoked => OnboardingError::Revoked,
            ClaimError::NotClaimable => OnboardingError::InvalidToken,
            ClaimError::AccountExists => OnboardingError::AccountExists,
            ClaimError::LicenseLimit(_) => OnboardingError::LicenseLimit,
            ClaimError::Persistence(error) => unavailable(error),
        }
    }
}

/// Why an existing account could not accept an invitation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AcceptExistingError {
    /// The caller is not a console session.
    #[error("not permitted")]
    Forbidden,
    /// Unknown, expired, used, foreign or unprovable: one answer for all.
    #[error("invalid token")]
    InvalidToken,
    #[error("the account is already a member")]
    AlreadyMember,
    #[error("onboarding is unavailable")]
    Unavailable,
}

fn accept_unavailable(error: impl std::fmt::Display) -> AcceptExistingError {
    tracing::error!(%error, "invitation acceptance dependency failed");
    AcceptExistingError::Unavailable
}

fn repo_error(e: IdentityRepoError) -> OnboardingError {
    match e {
        IdentityRepoError::NotFound => OnboardingError::NotFound,
        other => unavailable(other),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InviteRequest {
    pub org: OrgId,
    pub team: Option<TeamId>,
    pub email: String,
    pub role: Role,
}

/// What the inviter learns about the invitation just created. The link carrying the claim token
/// is delivered to the invited address only and is never part of this answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvitationCreated {
    pub invitation: InvitationId,
    pub org: OrgId,
    pub team: Option<TeamId>,
    pub role: Role,
    pub email: String,
    pub expires_at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnboardingToken {
    pub token: SecretValue,
    pub login_url: SecretValue,
    pub expires_at: Timestamp,
}

#[derive(Serialize, Deserialize)]
struct TokenPayload {
    invitation: String,
    expires_at_s: i64,
}

fn seal(key: &[u8; 32], plaintext: &[u8]) -> Result<Vec<u8>, OnboardingError> {
    let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key));
    let mut nonce = [0_u8; NONCE_LEN];
    OsRng.fill_bytes(&mut nonce);
    let sealed = cipher
        .encrypt(
            Nonce::from_slice(&nonce),
            Payload {
                msg: plaintext,
                aad: TOKEN_AAD,
            },
        )
        .map_err(unavailable)?;
    Ok([nonce.as_slice(), &sealed].concat())
}

fn open(key: &[u8; 32], sealed: &[u8]) -> Option<Vec<u8>> {
    let (nonce, body) = sealed.split_at_checked(NONCE_LEN)?;
    Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key))
        .decrypt(
            Nonce::from_slice(nonce),
            Payload {
                msg: body,
                aad: TOKEN_AAD,
            },
        )
        .ok()
}

/// Everything onboarding needs; built once at startup.
pub struct Onboarding<R, T, L, H, B, S, C, I, G, K, D> {
    pub invitations: R,
    pub delivery: D,
    pub tenancy: T,
    pub hasher: H,
    pub breached: B,
    pub sessions: Arc<Sessions<L, S, C, I>>,
    pub subkeys: K,
    pub clock: C,
    pub ids: G,
    pub license: LicenseHandle,
    /// Counts the invitations each actor creates (`[admin.rate_limit] invitation_per_min`).
    pub invite_throttle: Arc<dyn AdminRateGate>,
    pub public_base_url: Url,
}

impl<R, T, L, H, B, S, C, I, G, K, D> Onboarding<R, T, L, H, B, S, C, I, G, K, D>
where
    D: InvitationDelivery,
    R: InvitationRepo,
    T: TenancyRepo,
    L: LoginRepo,
    H: PasswordHasher,
    B: BreachedPasswords,
    S: SessionStore,
    C: Clock,
    I: IdentityRepo,
    G: IdGen,
    K: SubkeySource,
{
    /// Invites `req.email` into the organization or team with `req.role`. The organization and
    /// team come from the database, the actor must write invitations there and may grant only
    /// roles up to their own. The link (the onboarding page, or the organization's sign-in when it
    /// enforces single sign-on) goes to the invited address through the delivery port and nowhere
    /// else. When delivery fails the invitation is removed again and the call fails. The removal is a
    /// compensating delete that is equivalent to a rollback: the row was committed but the token
    /// never left the process. An invitation a concurrent revoke already voided counts as removed. The address is
    /// stored as given after lowercasing: a plus-address is a different address.
    /// Whether the address belongs to an account is not looked at.
    pub async fn invite(
        &self,
        actor: &Actor,
        req: InviteRequest,
    ) -> Result<InvitationCreated, OnboardingError> {
        let target = self.write_target(actor, req.org, req.team).await?;
        if !invitable_role(req.role) {
            return Err(OnboardingError::InvalidRole);
        }
        if !role_ceiling_allows(&actor.subject.grants, req.role, &target) {
            return Err(OnboardingError::RoleAboveActor);
        }
        let email = invite_email(&req.email).map_err(OnboardingError::InvalidEmail)?;
        self.admit_invitation(actor).await?;
        let sign_in = self.sign_in_url(req.org)?;
        let token = random_token();
        let now = self.clock.now();
        let new = NewInvitation {
            id: InvitationId::new(self.ids.ulid()),
            org: req.org,
            team: req.team,
            email,
            role: req.role,
            token_sha256: token_hash(&token).0,
            expires_at: now.checked_add(INVITATION_TTL).map_err(unavailable)?,
        };
        let link = match sign_in {
            Some(url) => url,
            None => self.page_url("invite", &token)?,
        };
        let invitation = self
            .invitations
            .create(&audit_entry(actor, EventId::new(self.ids.ulid())), &new)
            .await
            .map_err(repo_error)?;
        if let Err(error) = self.delivery.deliver(&new.email, link).await {
            tracing::error!(%error, invitation = %invitation, "invitation delivery failed; removing the invitation");
            let removed = self
                .invitations
                .discard(
                    &audit_entry(actor, EventId::new(self.ids.ulid())),
                    invitation,
                )
                .await;
            match removed {
                Ok(()) | Err(IdentityRepoError::NotFound) => {}
                Err(other) => return Err(unavailable(other)),
            }
            return Err(OnboardingError::DeliveryFailed);
        }
        Ok(InvitationCreated {
            invitation,
            org: new.org,
            team: new.team,
            role: new.role,
            email: new.email,
            expires_at: new.expires_at,
        })
    }

    /// Counts this invitation against the actor's per-minute limit. It runs after the actor is
    /// authorized and the request is valid, so a refused or malformed call does not use it up, and
    /// before anything is stored or sent. A limiter that cannot answer refuses the call.
    async fn admit_invitation(&self, actor: &Actor) -> Result<(), OnboardingError> {
        match self
            .invite_throttle
            .check(&principal_id(actor), AdminCallClass::Invitation)
            .await
        {
            Ok(()) => Ok(()),
            Err(AdminFailure::RateLimited { retry_after }) => {
                Err(OnboardingError::RateLimited { retry_after })
            }
            Err(other) => Err(unavailable(format!("{other:?}"))),
        }
    }

    /// Trades an invitation link token for an onboarding token valid for 15 minutes. The link
    /// stays usable until the invitation is accepted, revoked or expired.
    pub async fn get_token(&self, link: &SecretValue) -> Result<OnboardingToken, OnboardingError> {
        if !well_formed(link) {
            return Err(OnboardingError::InvalidToken);
        }
        let row = self
            .invitations
            .get_by_token(&token_hash(link).0)
            .await
            .map_err(unavailable)?
            .ok_or(OnboardingError::InvalidToken)?;
        let now = self.clock.now();
        require_pending(&row, now)?;
        self.require_password_onboarding(row.org)?;
        let expires_at = now.checked_add(ONBOARDING_TOKEN_TTL).map_err(unavailable)?;
        let token = self.seal_token(&row, expires_at)?;
        let login_url = self.page_url("token", &token)?;
        Ok(OnboardingToken {
            token,
            login_url,
            expires_at,
        })
    }

    /// Accepts the invitation `token` names: creates the account holding the invited address with
    /// the password (policy and breach check apply), grants the invited membership and starts a
    /// session. An address that already belongs to an account is `AccountExists`; the account
    /// is never touched. The session id and CSRF token are drawn fresh, so nothing a browser
    /// presented before is carried over. Holding the link proves control of the
    /// address only for the one who received it, so the new account has no identity link and its
    /// address counts as unverified for every single sign-on decision. The invitation is judged as it was created: the current rights of
    /// the administrator who issued it are not checked again (accepted by design), but the
    /// organization and team it names must still be live.
    pub async fn claim(
        &self,
        token: SecretValue,
        password: SecretValue,
        ctx: &RequestContext,
    ) -> Result<IssuedSession, OnboardingError> {
        let payload = self.open_token(&token)?;
        let now = self.clock.now();
        if now.as_second() >= payload.expires_at_s {
            return Err(OnboardingError::Expired);
        }
        let invitation = InvitationId::from_str(&payload.invitation)
            .map_err(|_| OnboardingError::InvalidToken)?;
        let row = self
            .invitations
            .get(invitation)
            .await
            .map_err(unavailable)?
            .ok_or(OnboardingError::InvalidToken)?;
        self.require_password_onboarding(row.org)?;
        let settings = self.sessions.directory().auth_settings();
        check_password(&settings.password_policy, password.expose())?;
        if settings.password_policy.hibp {
            self.reject_breached(&password).await?;
        }
        let phc = self.hasher.hash(&password).await.map_err(unavailable)?;
        let user_id = UserId::new(self.ids.ulid());
        let audit = AuditEntry {
            id: EventId::new(self.ids.ulid()),
            actor_kind: AuditActorKind::User,
            actor_id: user_id.to_string(),
        };
        let claim = InvitationClaim {
            invitation,
            user: user_id,
            membership: MembershipId::new(self.ids.ulid()),
        };
        self.invitations
            .claim(
                &audit,
                now,
                &claim,
                &phc,
                &self.limit_context(LimitPoint::InviteUser),
            )
            .await
            .map_err(OnboardingError::from)?;
        tracing::info!(event = "invitation_claimed", user = %user_id, invitation = %invitation);
        self.sessions
            .issue(user_id, None, ctx)
            .await
            .map_err(unavailable)
    }

    /// An existing account accepts an invitation addressed to it (plan P10 Task 15, OD-5). The
    /// caller is a console session whose single sign-on provider asserted the invited address as
    /// verified (`sso_verified_email`, never set for a password session); the invitation must be
    /// pending with a live organization and team, and its issuer must still be allowed to grant
    /// the role. The result is the membership only: no user is created, no password or session
    /// epoch changes, no other membership is touched. Every refusal about the token, the address
    /// or the issuer is the same `InvalidToken`, so nothing says which invitations exist.
    pub async fn accept_existing(
        &self,
        actor: &Actor,
        session_id: &SecretValue,
        link: &SecretValue,
    ) -> Result<(), AcceptExistingError> {
        let Caller::Session { user } = actor.subject.caller else {
            return Err(AcceptExistingError::Forbidden);
        };
        if !well_formed(link) {
            return Err(AcceptExistingError::InvalidToken);
        }
        let row = self
            .invitations
            .get_by_token(&token_hash(link).0)
            .await
            .map_err(accept_unavailable)?
            .ok_or(AcceptExistingError::InvalidToken)?;
        let now = self.clock.now();
        require_pending(&row, now).map_err(|_| AcceptExistingError::InvalidToken)?;
        let verified = self
            .sessions
            .verified_email(session_id)
            .await
            .ok_or(AcceptExistingError::InvalidToken)?;
        if verified != row.email {
            return Err(AcceptExistingError::InvalidToken);
        }
        self.require_issuer_ceiling(&row).await?;
        let audit = AuditEntry {
            id: EventId::new(self.ids.ulid()),
            actor_kind: AuditActorKind::User,
            actor_id: user.to_string(),
        };
        let acceptance = ExistingAcceptance {
            invitation: row.id,
            user,
            membership: MembershipId::new(self.ids.ulid()),
        };
        self.invitations
            .accept_existing(&audit, now, &acceptance)
            .await
            .map_err(|error| match error {
                AcceptError::NotAcceptable => AcceptExistingError::InvalidToken,
                AcceptError::AlreadyMember => AcceptExistingError::AlreadyMember,
                AcceptError::Persistence(text) => accept_unavailable(text),
            })?;
        tracing::info!(event = "invitation_accepted_by_existing_account", user = %user, invitation = %row.id);
        Ok(())
    }

    /// The issuer's roles are read again: the invitation grants a role only while the person who
    /// created it could still grant it and still writes invitations there.
    async fn require_issuer_ceiling(&self, row: &InvitationRow) -> Result<(), AcceptExistingError> {
        let issuer =
            UserId::from_str(&row.created_by).map_err(|_| AcceptExistingError::InvalidToken)?;
        let grants = match self.tenancy.member_grants(issuer, row.org).await {
            Ok(grants) => grants,
            Err(TenancyError::NotFound) => return Err(AcceptExistingError::InvalidToken),
            Err(other) => return Err(accept_unavailable(other)),
        };
        let scope = row
            .team
            .map_or(LimitTarget::Org(row.org), LimitTarget::Team);
        let target = match self.tenancy.load_target(scope).await {
            Ok(target) => target,
            Err(TenancyError::NotFound) => return Err(AcceptExistingError::InvalidToken),
            Err(other) => return Err(accept_unavailable(other)),
        };
        let subject = Subject {
            caller: Caller::Session { user: issuer },
            grants,
        };
        let allowed = authorize(
            &subject,
            &Action::Write(AdminResource::Invitations),
            &target,
        ) == Decision::Allow
            && role_ceiling_allows(&subject.grants, row.role, &target);
        if allowed {
            Ok(())
        } else {
            Err(AcceptExistingError::InvalidToken)
        }
    }

    /// Re-sends a pending invitation: its link token is replaced (the old link stops working at
    /// once) and the new link goes to the invited address through the delivery port. When the
    /// delivery fails the previous token is put back and the call fails, so a failed re-send
    /// leaves the invitation as it was. The link is never returned.
    pub async fn resend(
        &self,
        actor: &Actor,
        id: InvitationId,
    ) -> Result<InvitationRow, OnboardingError> {
        let row = self.writable(actor, id).await?;
        require_pending(&row, self.clock.now())?;
        let sign_in = self.sign_in_url(row.org)?;
        let token = random_token();
        let new_hash = token_hash(&token).0;
        let link = match sign_in {
            Some(url) => url,
            None => self.page_url("invite", &token)?,
        };
        let previous = self
            .invitations
            .rotate_token(
                &audit_entry(actor, EventId::new(self.ids.ulid())),
                row.id,
                None,
                &new_hash,
                TokenRotation::Resend,
            )
            .await
            .map_err(repo_error)?;
        if let Err(error) = self.delivery.deliver(&row.email, link).await {
            tracing::error!(%error, invitation = %row.id, "invitation re-send failed; restoring the previous link");
            let restored = self
                .invitations
                .rotate_token(
                    &audit_entry(actor, EventId::new(self.ids.ulid())),
                    row.id,
                    Some(&new_hash),
                    &previous,
                    TokenRotation::UndoResend,
                )
                .await;
            match restored {
                Ok(_) | Err(IdentityRepoError::NotFound) => {}
                Err(other) => return Err(unavailable(other)),
            }
            return Err(OnboardingError::DeliveryFailed);
        }
        Ok(row)
    }

    /// The invitations of `org` the actor may read, newest first.
    pub async fn list(
        &self,
        actor: &Actor,
        org: OrgId,
    ) -> Result<Vec<InvitationRow>, OnboardingError> {
        let rows = self.invitations.list(org).await.map_err(unavailable)?;
        Ok(rows
            .into_iter()
            .filter(|row| {
                authorize(
                    &actor.subject,
                    &Action::Read(AdminResource::Invitations),
                    &row_target(row),
                ) == Decision::Allow
            })
            .collect())
    }

    pub async fn revoke(&self, actor: &Actor, id: InvitationId) -> Result<(), OnboardingError> {
        let row = self.writable(actor, id).await?;
        self.invitations
            .revoke(&audit_entry(actor, EventId::new(self.ids.ulid())), row.id)
            .await
            .map_err(repo_error)
    }

    /// Moves a pending invitation's expiry and role; the new role is judged like a new
    /// invitation's.
    pub async fn update(
        &self,
        actor: &Actor,
        id: InvitationId,
        expires_at: Timestamp,
        role: Role,
    ) -> Result<(), OnboardingError> {
        let row = self.writable(actor, id).await?;
        if !invitable_role(role) {
            return Err(OnboardingError::InvalidRole);
        }
        if !role_ceiling_allows(&actor.subject.grants, role, &row_target(&row)) {
            return Err(OnboardingError::RoleAboveActor);
        }
        if expires_at <= self.clock.now() {
            return Err(OnboardingError::InvalidExpiry);
        }
        self.invitations
            .update(
                &audit_entry(actor, EventId::new(self.ids.ulid())),
                row.id,
                expires_at,
                role,
            )
            .await
            .map_err(repo_error)
    }

    async fn writable(
        &self,
        actor: &Actor,
        id: InvitationId,
    ) -> Result<InvitationRow, OnboardingError> {
        let row = self.invitations.get(id).await.map_err(unavailable)?;
        match row {
            Some(row) if may_write(actor, &row_target(&row)) => Ok(row),
            Some(_) => Err(OnboardingError::Forbidden),
            None => Err(missing(actor)),
        }
    }

    async fn write_target(
        &self,
        actor: &Actor,
        org: OrgId,
        team: Option<TeamId>,
    ) -> Result<Target, OnboardingError> {
        let scope = team.map_or(LimitTarget::Org(org), LimitTarget::Team);
        let target = match self.tenancy.load_target(scope).await {
            Ok(target) => target,
            Err(TenancyError::NotFound) => return Err(missing(actor)),
            Err(other) => return Err(unavailable(other)),
        };
        if target.org != Some(org) || target.team != team || !may_write(actor, &target) {
            return Err(OnboardingError::Forbidden);
        }
        Ok(target)
    }

    /// The organization's sign-in link when it enforces single sign-on, `None` for a password
    /// account. A missing policy fails closed.
    fn sign_in_url(&self, org: OrgId) -> Result<Option<SecretValue>, OnboardingError> {
        let directory = self.sessions.directory();
        let policy = directory
            .org_policy(org)
            .ok_or(OnboardingError::Unavailable)?;
        if !policy.sso_enforced {
            return Ok(None);
        }
        let provider = directory
            .org_sso_provider(org)
            .ok_or(OnboardingError::SsoUnavailable)?;
        let protocol = match provider.row.kind {
            ProviderKind::Saml => "saml",
            ProviderKind::Oidc
            | ProviderKind::Scim
            | ProviderKind::Jwt
            | ProviderKind::Oauth2Introspection
            | ProviderKind::Oauth2Proxy
            | ProviderKind::CustomAuthWebhook
            | ProviderKind::CustomSsoWebhook => "oidc",
        };
        let id = provider.row.id.to_string();
        self.url_of(&["auth", "v1", protocol, &id, "login"], None)
            .map(Some)
    }

    fn require_password_onboarding(&self, org: OrgId) -> Result<(), OnboardingError> {
        let policy = self
            .sessions
            .directory()
            .org_policy(org)
            .ok_or(OnboardingError::InvalidToken)?;
        if policy.sso_enforced {
            return Err(OnboardingError::PolicyRequiresSso);
        }
        Ok(())
    }

    fn page_url(&self, name: &str, token: &SecretValue) -> Result<SecretValue, OnboardingError> {
        self.url_of(&["ui", "onboarding"], Some((name, token.expose())))
    }

    fn url_of(
        &self,
        segments: &[&str],
        query: Option<(&str, &str)>,
    ) -> Result<SecretValue, OnboardingError> {
        let mut url = self.public_base_url.clone();
        url.path_segments_mut()
            .map_err(|()| unavailable("public base url cannot carry a path"))?
            .pop_if_empty()
            .extend(segments);
        if let Some((key, value)) = query {
            url.query_pairs_mut().append_pair(key, value);
        }
        Ok(SecretValue::new(url.to_string()))
    }

    fn seal_token(
        &self,
        row: &InvitationRow,
        expires_at: Timestamp,
    ) -> Result<SecretValue, OnboardingError> {
        let payload = serde_json::to_vec(&TokenPayload {
            invitation: row.id.to_string(),
            expires_at_s: expires_at.as_second(),
        })
        .map_err(unavailable)?;
        let keys = self.token_keys()?;
        let active = keys.first().ok_or(OnboardingError::Unavailable)?;
        let sealed = seal(active, &payload)?;
        Ok(SecretValue::new(URL_SAFE_NO_PAD.encode(sealed)))
    }

    fn open_token(&self, token: &SecretValue) -> Result<TokenPayload, OnboardingError> {
        let text = token.expose();
        if text.is_empty() || text.len() > MAX_TOKEN_CHARS {
            return Err(OnboardingError::InvalidToken);
        }
        let sealed = URL_SAFE_NO_PAD
            .decode(text)
            .map_err(|_| OnboardingError::InvalidToken)?;
        let opened = self
            .token_keys()?
            .iter()
            .find_map(|key| open(key, &sealed))
            .ok_or(OnboardingError::InvalidToken)?;
        serde_json::from_slice(&opened).map_err(|_| OnboardingError::InvalidToken)
    }

    fn token_keys(&self) -> Result<Vec<Zeroizing<[u8; 32]>>, OnboardingError> {
        self.subkeys
            .subkeys(SubkeyPurpose::Onboarding)
            .map_err(unavailable)
    }

    /// The HIBP check is an extra (D14): a lookup that fails counts as "not breached".
    async fn reject_breached(&self, password: &SecretValue) -> Result<(), OnboardingError> {
        match self.breached.is_breached(password).await {
            Ok(true) => Err(OnboardingError::Breached),
            Ok(false) => Ok(()),
            Err(error) => {
                tracing::warn!(%error, "breached-password lookup failed; the password is accepted");
                Ok(())
            }
        }
    }

    fn limit_context(&self, point: LimitPoint) -> LimitContext {
        let evaluation = self.license.load();
        LimitContext {
            point,
            limits: evaluation.effective_license.map(|_| evaluation.limits),
            auto_router_entitled: false,
            audit_id: EventId::new(self.ids.ulid()),
            alert_id: EventId::new(self.ids.ulid()),
        }
    }
}

fn require_pending(row: &InvitationRow, now: Timestamp) -> Result<(), OnboardingError> {
    if row.revoked_at.is_some() {
        Err(OnboardingError::Revoked)
    } else if row.accepted_at.is_some() {
        Err(OnboardingError::AlreadyAccepted)
    } else if now >= row.expires_at {
        Err(OnboardingError::Expired)
    } else {
        Ok(())
    }
}

fn row_target(row: &InvitationRow) -> Target {
    Target {
        org: Some(row.org),
        team: row.team,
        ..Target::default()
    }
}

fn may_write(actor: &Actor, target: &Target) -> bool {
    authorize(
        &actor.subject,
        &Action::Write(AdminResource::Invitations),
        target,
    ) == Decision::Allow
}

/// A missing row is `NotFound` only to an actor who may write invitations everywhere; to anyone
/// else it is `Forbidden`, so lookups never reveal whether another tenant's id exists.
fn missing(actor: &Actor) -> OnboardingError {
    if may_write(actor, &Target::default()) {
        OnboardingError::NotFound
    } else {
        OnboardingError::Forbidden
    }
}

/// What the HTTP layer needs from the invitation use cases.
pub trait OnboardingFlows: Send + Sync + 'static {
    fn get_token(
        &self,
        link: &SecretValue,
    ) -> impl Future<Output = Result<OnboardingToken, OnboardingError>> + Send;

    fn claim(
        &self,
        token: SecretValue,
        password: SecretValue,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<IssuedSession, OnboardingError>> + Send;
}

impl<R, T, L, H, B, S, C, I, G, K, D> OnboardingFlows
    for Onboarding<R, T, L, H, B, S, C, I, G, K, D>
where
    D: InvitationDelivery,
    R: InvitationRepo,
    T: TenancyRepo,
    L: LoginRepo,
    H: PasswordHasher,
    B: BreachedPasswords,
    S: SessionStore,
    C: Clock,
    I: IdentityRepo,
    G: IdGen,
    K: SubkeySource,
    Onboarding<R, T, L, H, B, S, C, I, G, K, D>: Send + Sync + 'static,
{
    fn get_token(
        &self,
        link: &SecretValue,
    ) -> impl Future<Output = Result<OnboardingToken, OnboardingError>> + Send {
        Onboarding::get_token(self, link)
    }

    fn claim(
        &self,
        token: SecretValue,
        password: SecretValue,
        ctx: &RequestContext,
    ) -> impl Future<Output = Result<IssuedSession, OnboardingError>> + Send {
        Onboarding::claim(self, token, password, ctx)
    }
}

/// What the HTTP layer needs from invitation administration.
pub trait InvitationAdminFlows: Send + Sync + 'static {
    fn invite(
        &self,
        actor: &Actor,
        req: InviteRequest,
    ) -> impl Future<Output = Result<InvitationCreated, OnboardingError>> + Send;

    fn list(
        &self,
        actor: &Actor,
        org: OrgId,
    ) -> impl Future<Output = Result<Vec<InvitationRow>, OnboardingError>> + Send;

    fn revoke(
        &self,
        actor: &Actor,
        id: InvitationId,
    ) -> impl Future<Output = Result<(), OnboardingError>> + Send;

    fn update(
        &self,
        actor: &Actor,
        id: InvitationId,
        expires_at: Timestamp,
        role: Role,
    ) -> impl Future<Output = Result<(), OnboardingError>> + Send;

    fn resend(
        &self,
        actor: &Actor,
        id: InvitationId,
    ) -> impl Future<Output = Result<InvitationRow, OnboardingError>> + Send;

    fn accept_existing(
        &self,
        actor: &Actor,
        session_id: &SecretValue,
        link: &SecretValue,
    ) -> impl Future<Output = Result<(), AcceptExistingError>> + Send;
}

impl<R, T, L, H, B, S, C, I, G, K, D> InvitationAdminFlows
    for Onboarding<R, T, L, H, B, S, C, I, G, K, D>
where
    D: InvitationDelivery,
    R: InvitationRepo,
    T: TenancyRepo,
    L: LoginRepo,
    H: PasswordHasher,
    B: BreachedPasswords,
    S: SessionStore,
    C: Clock,
    I: IdentityRepo,
    G: IdGen,
    K: SubkeySource,
    Onboarding<R, T, L, H, B, S, C, I, G, K, D>: Send + Sync + 'static,
{
    fn invite(
        &self,
        actor: &Actor,
        req: InviteRequest,
    ) -> impl Future<Output = Result<InvitationCreated, OnboardingError>> + Send {
        Onboarding::invite(self, actor, req)
    }

    fn list(
        &self,
        actor: &Actor,
        org: OrgId,
    ) -> impl Future<Output = Result<Vec<InvitationRow>, OnboardingError>> + Send {
        Onboarding::list(self, actor, org)
    }

    fn revoke(
        &self,
        actor: &Actor,
        id: InvitationId,
    ) -> impl Future<Output = Result<(), OnboardingError>> + Send {
        Onboarding::revoke(self, actor, id)
    }

    fn update(
        &self,
        actor: &Actor,
        id: InvitationId,
        expires_at: Timestamp,
        role: Role,
    ) -> impl Future<Output = Result<(), OnboardingError>> + Send {
        Onboarding::update(self, actor, id, expires_at, role)
    }

    fn resend(
        &self,
        actor: &Actor,
        id: InvitationId,
    ) -> impl Future<Output = Result<InvitationRow, OnboardingError>> + Send {
        Onboarding::resend(self, actor, id)
    }

    fn accept_existing(
        &self,
        actor: &Actor,
        session_id: &SecretValue,
        link: &SecretValue,
    ) -> impl Future<Output = Result<(), AcceptExistingError>> + Send {
        Onboarding::accept_existing(self, actor, session_id, link)
    }
}
