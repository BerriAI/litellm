//! Login decision after an IdP assertion or a local password check (§8.21.4 post-callback steps
//! 1, 2 and 5; §8.21.5; §8.21.10 organization auth policy).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{
    authz::Role,
    identity::provider::{EmailTrust, ProviderScope},
    ids::{IdentityProviderId, InvitationId, OrgId, UserId},
};

/// An identity proven by a protocol (OIDC id token, SAML assertion, SCIM push), before any
/// account lookup. `subject` is the OIDC `sub` or the persistent SAML NameID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedAssertion {
    pub provider: IdentityProviderId,
    pub subject: String,
    pub email: Option<String>,
    pub email_verified: Option<bool>,
    pub tenant: Option<String>,
    pub display_name: Option<String>,
    pub groups: Vec<String>,
    pub claims: BTreeMap<String, Vec<String>>,
}

/// Whether the assertion's email may decide JIT ownership or invitation linking (§8.21.4).
/// `pinned_tenant` is the provider's pinned tenant (`OidcConfig::pinned_tenant`); an explicit
/// `email_verified = false` is never trusted.
pub fn email_trusted(
    cfg_trust: EmailTrust,
    a: &VerifiedAssertion,
    pinned_tenant: Option<&str>,
) -> bool {
    if a.email.is_none() {
        return false;
    }
    match cfg_trust {
        EmailTrust::VerifiedClaim => a.email_verified == Some(true),
        EmailTrust::TenantPinned => {
            a.email_verified != Some(false)
                && pinned_tenant
                    .zip(a.tenant.as_deref())
                    .is_some_and(|(pinned, got)| {
                        !pinned.is_empty() && pinned.eq_ignore_ascii_case(got)
                    })
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UserStatus {
    Active,
    Disabled,
    ScimDeactivated,
}

persisted_names!(UserStatus, name, {
    Active => "active",
    Disabled => "disabled",
    ScimDeactivated => "scim_deactivated",
});

/// The user `(provider, subject)` is linked to, or the local account being logged into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinkedUser {
    pub id: UserId,
    pub status: UserStatus,
    pub home_org: Option<OrgId>,
}

/// A pending, unexpired invitation addressed to the assertion's e-mail, with the organization
/// that issued it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvitationMatch {
    pub id: InvitationId,
    pub org: OrgId,
}

/// `organizations.auth_policy` (§8.21.10); the column default `{}` is the open policy.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OrgAuthPolicy {
    pub sso_enforced: bool,
    pub allowed_providers: Vec<IdentityProviderId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoginMethod {
    Sso {
        provider: IdentityProviderId,
        scope: ProviderScope,
    },
    LocalPassword,
}

/// Everything `decide_login` needs, read by the caller in one place. For a local password login
/// the provider lists are empty and `linked_user` is the account the password matched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoginFacts<'a> {
    pub method: LoginMethod,
    pub linked_user: Option<LinkedUser>,
    pub jit_enabled: bool,
    pub email: Option<&'a str>,
    pub email_trusted: bool,
    /// The organization that verified the email's domain (`org_email_domains.status = verified`).
    pub verified_domain_org: Option<OrgId>,
    /// Pending invitations of the assertion's e-mail; consulted only for a login that links no user.
    pub invitations: &'a [InvitationMatch],
    /// The IdP asserted the e-mail verified and it is a plain ASCII address (an invitation names
    /// an ASCII address, and Unicode case folding must not make another address equal to it).
    pub invitable_email: bool,
    pub allowed_email_domains: &'a [String],
    pub required_groups: &'a [String],
    pub groups: &'a [String],
    /// `organizations.auth_policy` of the user's home organization and the provider's organization, which
    /// the caller must load (the column is never NULL); the domain picks the one that applies, and a missing one denies the login
    /// (`PolicyUnavailable`, E-T5-2).
    pub org_policies: &'a BTreeMap<OrgId, OrgAuthPolicy>,
    pub user_is_platform_admin: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoginPlan {
    Existing(UserId),
    /// A new user created from the invitation, which is consumed with it.
    InvitedJit {
        invitation: InvitationId,
        org: OrgId,
    },
    JitPlatform,
    JitOrg(OrgId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum LoginDenied {
    #[error("user is disabled")]
    Disabled,
    #[error("user is not provisioned")]
    NotProvisioned,
    #[error("email is not trusted")]
    EmailUntrusted,
    #[error("email domain is not allowed")]
    DomainNotAllowed,
    #[error("user is missing a required group")]
    MissingRequiredGroup,
    #[error("organization policy requires another identity provider")]
    PolicyRequiresOtherProvider,
    #[error("organization policy disables local login")]
    LocalLoginDisabledByPolicy,
    #[error("organization auth policy was not loaded")]
    PolicyUnavailable,
}

/// Link (step 1), else JIT (step 2), then the provider and organization gates
/// (step 5). Never matches an account by email: only `linked_user` names one.
pub fn decide_login(f: &LoginFacts<'_>) -> Result<LoginPlan, LoginDenied> {
    let plan = plan(f)?;
    admitted(f, &plan)?;
    Ok(plan)
}

fn plan(f: &LoginFacts<'_>) -> Result<LoginPlan, LoginDenied> {
    if let Some(user) = f.linked_user {
        return match user.status {
            UserStatus::Active => Ok(LoginPlan::Existing(user.id)),
            UserStatus::Disabled | UserStatus::ScimDeactivated => Err(LoginDenied::Disabled),
        };
    }
    let LoginMethod::Sso { scope, .. } = f.method else {
        return Err(LoginDenied::NotProvisioned);
    };
    if let Some(invitation) = f
        .invitations
        .iter()
        .find(|i| may_consume_invitation(f, scope, i))
    {
        return Ok(LoginPlan::InvitedJit {
            invitation: invitation.id,
            org: invitation.org,
        });
    }
    match scope {
        // Platform JIT assigns no organization, so it does not depend on the email.
        ProviderScope::Platform if f.jit_enabled => Ok(LoginPlan::JitPlatform),
        ProviderScope::Platform => Err(LoginDenied::NotProvisioned),
        ProviderScope::Org(_) if !f.jit_enabled => Err(LoginDenied::NotProvisioned),
        ProviderScope::Org(_) if !f.email_trusted => Err(LoginDenied::EmailUntrusted),
        ProviderScope::Org(org) if f.verified_domain_org != Some(org) => {
            Err(LoginDenied::NotProvisioned)
        }
        ProviderScope::Org(org) => Ok(LoginPlan::JitOrg(org)),
    }
}

/// An invitation is consumed only on an e-mail the IdP asserted verified and the provider may vouch
/// for: the inviting organization verified the e-mail's domain, and the asserting IdP is either that
/// organization's own or a platform IdP (the same rule as organization JIT, so a tenant cannot claim a
/// third party's address). A placeholder or `.invalid` address never matches. An invitation is the
/// administrator's authorization to create the account, so it works whether or not the provider has
/// `jit_enabled`.
fn may_consume_invitation(f: &LoginFacts<'_>, scope: ProviderScope, i: &InvitationMatch) -> bool {
    f.email_trusted
        && f.invitable_email
        && f.email.is_some_and(matchable_email)
        && f.verified_domain_org == Some(i.org)
        && match scope {
            ProviderScope::Platform => true,
            ProviderScope::Org(org) => org == i.org,
        }
}

/// Whether an SSO e-mail may name an invitation: it has a plain domain outside the reserved
/// `.invalid` top-level domain, which also holds [`JIT_PLACEHOLDER_DOMAIN`].
fn matchable_email(email: &str) -> bool {
    email_domain_of(email).is_some_and(|d| d.rsplit('.').next() != Some("invalid"))
}

/// Existing users answer to their home organization's policy; a new user to the
/// organization it joins (E-T5-1 ⑦).
fn policy_org(f: &LoginFacts<'_>, plan: &LoginPlan) -> Option<OrgId> {
    match plan {
        LoginPlan::Existing(_) => f.linked_user.and_then(|u| u.home_org),
        LoginPlan::InvitedJit { org, .. } => Some(*org),
        LoginPlan::JitPlatform => None,
        LoginPlan::JitOrg(org) => Some(*org),
    }
}

fn admitted(f: &LoginFacts<'_>, plan: &LoginPlan) -> Result<(), LoginDenied> {
    if !f.allowed_email_domains.is_empty() {
        if !f.email_trusted {
            return Err(LoginDenied::EmailUntrusted);
        }
        let domain = f.email.and_then(email_domain);
        let allowed = domain.is_some_and(|d| {
            f.allowed_email_domains
                .iter()
                .any(|a| a.eq_ignore_ascii_case(d))
        });
        if !allowed {
            return Err(LoginDenied::DomainNotAllowed);
        }
    }
    if !f.required_groups.iter().all(|g| f.groups.contains(g)) {
        return Err(LoginDenied::MissingRequiredGroup);
    }
    if f.user_is_platform_admin {
        return Ok(());
    }
    let Some(org) = policy_org(f, plan) else {
        return Ok(());
    };
    let policy = f
        .org_policies
        .get(&org)
        .ok_or(LoginDenied::PolicyUnavailable)?;
    match f.method {
        LoginMethod::LocalPassword if policy.sso_enforced => {
            Err(LoginDenied::LocalLoginDisabledByPolicy)
        }
        LoginMethod::Sso { provider, .. }
            if !policy.allowed_providers.is_empty()
                && !policy.allowed_providers.contains(&provider) =>
        {
            Err(LoginDenied::PolicyRequiresOtherProvider)
        }
        LoginMethod::LocalPassword | LoginMethod::Sso { .. } => Ok(()),
    }
}

fn email_domain(email: &str) -> Option<&str> {
    email
        .rsplit_once('@')
        .filter(|(local, domain)| !local.is_empty() && !domain.is_empty())
        .map(|(_, domain)| domain)
}

/// How a `user_identities` row was created (`user_identities.channel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IdentityChannel {
    PlatformOidc,
    OrgIdp,
    Saml,
    Scim,
    Jwt,
    CustomSso,
    AgentEnrollment,
}

persisted_names!(IdentityChannel, name, {
    PlatformOidc => "platform_oidc",
    OrgIdp => "org_idp",
    Saml => "saml",
    Scim => "scim",
    Jwt => "jwt",
    CustomSso => "custom_sso",
    AgentEnrollment => "agent_enrollment",
});

impl IdentityChannel {
    /// Licensed channels whose users count as `idp_users` (§8.17.9, D41).
    pub fn controlled(&self) -> bool {
        match self {
            IdentityChannel::OrgIdp
            | IdentityChannel::Saml
            | IdentityChannel::Scim
            | IdentityChannel::Jwt
            | IdentityChannel::CustomSso => true,
            IdentityChannel::PlatformOidc | IdentityChannel::AgentEnrollment => false,
        }
    }
}

/// Longest login name considered, in characters: an e-mail address is at most 254.
pub const MAX_LOGIN_NAME_CHARS: usize = 320;

/// The form of a login name used to look up an account and to count failed logins: trimmed,
/// lowercased and cut to [`MAX_LOGIN_NAME_CHARS`].
pub fn normalize_login_name(raw: &str) -> String {
    raw.trim()
        .to_lowercase()
        .chars()
        .take(MAX_LOGIN_NAME_CHARS)
        .collect()
}

/// Domain of the placeholder e-mail a just-in-time user gets when the asserted one is untrusted;
/// no invitation may address it.
pub const JIT_PLACEHOLDER_DOMAIN: &str = "jit.invalid";

/// Roles an invitation can grant: organization and team roles, never a platform role or
/// `billing_admin`.
pub fn invitable_role(role: Role) -> bool {
    matches!(
        role,
        Role::OrgAdmin | Role::TeamAdmin | Role::Member | Role::Viewer
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum InviteEmailRejection {
    #[error("not a plausible e-mail address")]
    Malformed,
    #[error("the address belongs to the reserved placeholder domain")]
    Placeholder,
}

/// The stored form of an invited address ([`normalize_login_name`]), refused when it is not a
/// plain `local@domain` or when its domain is [`JIT_PLACEHOLDER_DOMAIN`]. Only ASCII addresses are accepted
/// (the database folds case with `lower`), and a plus-address is not folded onto its base address.
pub fn invite_email(raw: &str) -> Result<String, InviteEmailRejection> {
    let trimmed = raw.trim();
    let name = normalize_login_name(trimmed);
    let local_ok = name.rsplit_once('@').is_some_and(|(local, _)| {
        !local
            .chars()
            .any(|c| c.is_whitespace() || c.is_control() || c == '@')
    });
    if trimmed.chars().count() > MAX_LOGIN_NAME_CHARS
        || !name.is_ascii()
        || name.ends_with('.')
        || !local_ok
    {
        return Err(InviteEmailRejection::Malformed);
    }
    match email_domain_of(&name) {
        None => Err(InviteEmailRejection::Malformed),
        Some(domain) if domain == JIT_PLACEHOLDER_DOMAIN => Err(InviteEmailRejection::Placeholder),
        Some(_) => Ok(name),
    }
}

/// Longest display name stored, in characters.
pub const MAX_DISPLAY_NAME_CHARS: usize = 128;

/// A display name as stored: control characters removed, trimmed and cut to
/// [`MAX_DISPLAY_NAME_CHARS`]; `None` when nothing is left.
pub fn sanitize_display_name(raw: &str) -> Option<String> {
    let cleaned: String = raw.chars().filter(|c| !c.is_control()).collect();
    let name: String = cleaned
        .trim()
        .chars()
        .take(MAX_DISPLAY_NAME_CHARS)
        .collect();
    let name = name.trim_end().to_owned();
    (!name.is_empty()).then_some(name)
}

/// Where an organization e-mail domain claim stands (`org_email_domains.status`). A domain is
/// held by one organization while its claim is `Pending` or `Verified`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ClaimStatus {
    Pending,
    Verified,
    Revoked,
}

persisted_names!(ClaimStatus, name, {
    Pending => "pending",
    Verified => "verified",
    Revoked => "revoked",
});

const DOMAIN_MAX_LEN: usize = 253;
const LABEL_MAX_LEN: usize = 63;

/// The one form of an e-mail domain that claims, verification and JIT lookups compare: IDNA
/// processed lowercase ASCII (punycode for Unicode labels) without a trailing dot, at least two
/// labels, a letters-only top-level label (the `org_email_domains.domain` CHECK). Anything that
/// is not a plain DNS name (IP literals, ports, percent escapes, empty labels) is `None`.
pub fn normalize_domain(raw: &str) -> Option<String> {
    let name = raw.strip_suffix('.').unwrap_or(raw);
    if !name
        .chars()
        .all(|c| !c.is_ascii() || c.is_ascii_alphanumeric() || c == '.' || c == '-')
    {
        return None;
    }
    let url::Host::Domain(ascii) = url::Host::parse(name).ok()? else {
        return None;
    };
    claimable(&ascii).then_some(ascii)
}

fn claimable(ascii: &str) -> bool {
    let labels: Vec<&str> = ascii.split('.').collect();
    let label_ok = |label: &&str| {
        (1..=LABEL_MAX_LEN).contains(&label.len())
            && !label.starts_with('-')
            && !label.ends_with('-')
            && label
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    };
    let tld_ok = labels
        .last()
        .is_some_and(|tld| tld.len() >= 2 && tld.bytes().all(|b| b.is_ascii_lowercase()));
    ascii.len() <= DOMAIN_MAX_LEN && labels.len() >= 2 && labels.iter().all(label_ok) && tld_ok
}

/// The [`normalize_domain`] form of the part after the last `@`; `None` without a local part.
pub fn email_domain_of(email: &str) -> Option<String> {
    email_domain(email).and_then(normalize_domain)
}

const CHALLENGE_LABEL: &str = "_litellm-verify";
const CHALLENGE_PREFIX: &str = "litellm-verify=";

/// The DNS name whose TXT record proves control of `domain` (a [`normalize_domain`] form).
pub fn domain_challenge_name(domain: &str) -> String {
    format!("{CHALLENGE_LABEL}.{domain}")
}

/// The TXT value that carries `token`.
pub fn domain_challenge_value(token: &str) -> String {
    format!("{CHALLENGE_PREFIX}{token}")
}

/// Whether one of the TXT values at the challenge name is exactly the challenge value of `token`.
pub fn domain_challenge_met(txt_values: &[String], token: &str) -> bool {
    let expected = domain_challenge_value(token);
    !token.is_empty() && txt_values.contains(&expected)
}

/// Pending claims one organization may hold at once.
pub const MAX_PENDING_CLAIMS_PER_ORG: u32 = 20;
/// How long a claim may stay pending before the verification task revokes it.
pub const PENDING_CLAIM_TTL: std::time::Duration = std::time::Duration::from_secs(7 * 24 * 3600);
/// The shortest time between two DNS checks of one claim requested by an administrator.
pub const VERIFY_NOW_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_secs(60);

/// Whether an organization holding `pending` pending claims may open another.
pub fn may_open_claim(pending: u32) -> bool {
    pending < MAX_PENDING_CLAIMS_PER_ORG
}

/// Whether a claim pending for `age` is past its time to live.
pub fn claim_expired(age: std::time::Duration) -> bool {
    age >= PENDING_CLAIM_TTL
}

/// Whether a claim last checked `since_last_check` ago (`None`: never) may be checked on request.
pub fn verify_now_due(since_last_check: Option<std::time::Duration>) -> bool {
    since_last_check.is_none_or(|since| since >= VERIFY_NOW_MIN_INTERVAL)
}
