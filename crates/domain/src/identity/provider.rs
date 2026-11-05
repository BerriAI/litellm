//! Identity provider kinds, the scopes they may live at, and their kind-specific configuration
//! (§8.21.2, §8.21.4, §8.21.8). Secrets never live in a config: they are referenced through the
//! provider row's `credential_id`, so `validate_config` refuses any inline secret key.

use std::{collections::BTreeMap, net::IpAddr};

use rust_decimal::Decimal;
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::Value;
use url::{Host, Url};

use crate::{
    controls::is_never_forwarded,
    credential::CredentialKind,
    ids::{OrgId, TeamId},
    license::feature::FeatureId,
};

pub use crate::authz::ProviderScope;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProviderKind {
    Oidc,
    Saml,
    Scim,
    Jwt,
    Oauth2Introspection,
    Oauth2Proxy,
    CustomAuthWebhook,
    CustomSsoWebhook,
}

persisted_names!(ProviderKind, name, {
    Oidc => "oidc",
    Saml => "saml",
    Scim => "scim",
    Jwt => "jwt",
    Oauth2Introspection => "oauth2_introspection",
    Oauth2Proxy => "oauth2_proxy",
    CustomAuthWebhook => "custom_auth_webhook",
    CustomSsoWebhook => "custom_sso_webhook",
});

/// Whether a provider's logins take effect (`Active`) or are only evaluated and audited
/// (`Shadow`, §8.21.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProviderMode {
    Active,
    Shadow,
}

persisted_names!(ProviderMode, name, {
    Active => "active",
    Shadow => "shadow",
});

/// The credential kinds a provider's two credential references accept (D34). An empty list means
/// the kind has no credential in that slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CredentialSlots {
    pub primary: &'static [CredentialKind],
    pub aux: &'static [CredentialKind],
}

/// OIDC and introspection keep their client secret in `credential_id`; SAML keeps the SP keypair
/// there and the rotation keypair in `aux_credential_id`; webhooks keep the HMAC secret there and
/// an optional mTLS client certificate in `aux_credential_id`.
pub fn credential_slots(kind: ProviderKind) -> CredentialSlots {
    const SECRET: &[CredentialKind] = &[CredentialKind::IdentitySecret];
    const KEYPAIR: &[CredentialKind] = &[CredentialKind::SamlSpKeypair];
    const MTLS: &[CredentialKind] = &[CredentialKind::TlsClient];
    const NONE: &[CredentialKind] = &[];
    let (primary, aux) = match kind {
        ProviderKind::Oidc | ProviderKind::Oauth2Introspection => (SECRET, NONE),
        ProviderKind::Saml => (KEYPAIR, KEYPAIR),
        ProviderKind::CustomAuthWebhook | ProviderKind::CustomSsoWebhook => (SECRET, MTLS),
        ProviderKind::Scim | ProviderKind::Jwt | ProviderKind::Oauth2Proxy => (NONE, NONE),
    };
    CredentialSlots { primary, aux }
}

/// Organizations may only run OIDC, SAML, SCIM and JWT providers (§8.21.2).
pub fn allowed_scope(kind: ProviderKind, scope: ProviderScope) -> bool {
    match scope {
        ProviderScope::Platform => true,
        ProviderScope::Org(_) => matches!(
            kind,
            ProviderKind::Oidc | ProviderKind::Saml | ProviderKind::Scim | ProviderKind::Jwt
        ),
    }
}

/// The features a provider of `kind` needs at `scope` (§8.21.2 table): every organization-scoped
/// provider also needs `org_idp`. Cells `allowed_scope` refuses are never written.
pub fn required_features(kind: ProviderKind, scope: ProviderScope) -> Vec<FeatureId> {
    let own = match kind {
        ProviderKind::Oidc | ProviderKind::Oauth2Proxy | ProviderKind::CustomAuthWebhook => None,
        ProviderKind::Saml => Some(FeatureId::SamlSso),
        ProviderKind::Scim => Some(FeatureId::Scim),
        ProviderKind::Jwt => Some(FeatureId::JwtAuth),
        ProviderKind::Oauth2Introspection => Some(FeatureId::Oauth2Introspection),
        ProviderKind::CustomSsoWebhook => Some(FeatureId::CustomSsoWebhook),
    };
    let org = match scope {
        ProviderScope::Platform => None,
        ProviderScope::Org(_) => Some(FeatureId::OrgIdp),
    };
    own.into_iter().chain(org).collect()
}

/// Signature algorithms a SAML provider may accept (adr_009 item 3). A config can only narrow
/// this table; SHA-1, MD5, HMAC, DSA and `rsa-1_5` are never in it.
pub const SAML_ALLOWED_SIGNATURE_ALGORITHMS: [&str; 6] = [
    "http://www.w3.org/2001/04/xmldsig-more#rsa-sha256",
    "http://www.w3.org/2001/04/xmldsig-more#rsa-sha384",
    "http://www.w3.org/2001/04/xmldsig-more#rsa-sha512",
    "http://www.w3.org/2001/04/xmldsig-more#ecdsa-sha256",
    "http://www.w3.org/2001/04/xmldsig-more#ecdsa-sha384",
    "http://www.w3.org/2001/04/xmldsig-more#ecdsa-sha512",
];

const INLINE_SECRET_KEYS: [&str; 3] = ["client_secret", "private_key", "hmac_secret"];

/// Tenant path segments of multi-tenant Microsoft issuers, lowercase.
const MULTI_TENANT_SEGMENTS: [&str; 5] = [
    "common",
    "organizations",
    "consumers",
    "{tenantid}",
    "%7btenantid%7d",
];

const MAX_WEBHOOK_TIMEOUT_MS: u32 = 5000;

/// The SCIM guard can be tuned but never switched off (§8.21.7, E-T5-1 ⑥).
const MAX_GUARD_THRESHOLD_MIN: u32 = 100;

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum OidcTemplate {
    Google {
        #[serde(default)]
        hd: Option<String>,
    },
    Microsoft {
        tenant_id: String,
        #[serde(default)]
        graph_groups: bool,
    },
    Generic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmailTrust {
    VerifiedClaim,
    TenantPinned,
}

/// Which claim (OIDC) or attribute (SAML) holds each identity field.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ClaimMap {
    pub subject: String,
    pub email: String,
    pub display_name: String,
    pub groups: Option<String>,
}

impl Default for ClaimMap {
    fn default() -> ClaimMap {
        ClaimMap {
            subject: "sub".to_owned(),
            email: "email".to_owned(),
            display_name: "name".to_owned(),
            groups: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OidcConfig {
    pub template: OidcTemplate,
    pub issuer: Url,
    pub client_id: String,
    pub scopes: Vec<String>,
    pub email_trust: EmailTrust,
    #[serde(default)]
    pub claim_map: ClaimMap,
    #[serde(default)]
    pub allowed_email_domains: Vec<String>,
    #[serde(default)]
    pub required_groups: Vec<String>,
    #[serde(default)]
    pub end_session_endpoint: Option<Url>,
}

impl OidcConfig {
    /// The tenant an assertion must carry for `EmailTrust::TenantPinned`: the Microsoft tenant id
    /// or the Google Workspace `hd` domain.
    pub fn pinned_tenant(&self) -> Option<&str> {
        match &self.template {
            OidcTemplate::Microsoft { tenant_id, .. } => Some(tenant_id),
            OidcTemplate::Google { hd } => hd.as_deref(),
            OidcTemplate::Generic => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SamlConfig {
    pub idp_metadata_xml: String,
    pub idp_entity_id: String,
    pub sp_entity_id: String,
    #[serde(default = "default_true")]
    pub want_assertions_signed: bool,
    #[serde(default)]
    pub allow_idp_initiated: bool,
    #[serde(default)]
    pub authn_requests_signed: bool,
    #[serde(default = "default_max_issue_delay_s")]
    pub max_issue_delay_s: u32,
    #[serde(default = "default_saml_algorithms")]
    pub allowed_signature_algorithms: Vec<String>,
    #[serde(default)]
    pub nameid_format: Option<String>,
    #[serde(default)]
    pub attribute_map: ClaimMap,
    #[serde(default)]
    pub allowed_email_domains: Vec<String>,
    #[serde(default)]
    pub required_groups: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScimConfig {
    #[serde(default)]
    pub auto_create_team_org_id: Option<OrgId>,
    #[serde(default)]
    pub guard: GuardConfig,
}

/// SCIM destructive-change guard (§8.21.7, D42).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GuardConfig {
    pub threshold_min: u32,
    pub threshold_pct: Decimal,
    pub window_s: u32,
}

impl Default for GuardConfig {
    fn default() -> GuardConfig {
        GuardConfig {
            threshold_min: 50,
            threshold_pct: Decimal::new(10, 2),
            window_s: 900,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JwtConfig {
    pub issuer: String,
    pub audience: String,
    pub jwks_uri: Url,
    /// `(claim, value)` every token must carry; required for organization providers on a
    /// multi-tenant issuer.
    #[serde(default)]
    pub tenant_claim: Option<(String, String)>,
    #[serde(default)]
    pub claim_map: JwtClaimMap,
    #[serde(default = "default_max_token_lifetime_s")]
    pub max_token_lifetime_s: u32,
    #[serde(default)]
    pub unregistered_behavior: Unregistered,
    #[serde(default)]
    pub user_id_upsert: bool,
    #[serde(default)]
    pub allow_admin_scopes: bool,
    #[serde(default)]
    pub userinfo: Option<Url>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct JwtClaimMap {
    pub user_id: String,
    pub email: Option<String>,
    pub team_id: Option<String>,
    pub team_ids: Option<String>,
    pub org_id: Option<String>,
    pub roles: Option<String>,
    pub scopes: Option<String>,
    pub end_user: Option<String>,
}

impl Default for JwtClaimMap {
    fn default() -> JwtClaimMap {
        JwtClaimMap {
            user_id: "sub".to_owned(),
            email: None,
            team_id: None,
            team_ids: None,
            org_id: None,
            roles: None,
            scopes: None,
            end_user: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Unregistered {
    #[default]
    Reject,
    DefaultTeam(TeamId),
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntrospectionConfig {
    pub endpoint: Url,
    pub client_id: String,
    #[serde(default)]
    pub expected_client_id: Option<String>,
    #[serde(default)]
    pub expected_aud: Option<String>,
    pub user_field: String,
    pub team_field: String,
}

/// oauth2-proxy identity headers; role and scope headers cannot be configured (§8.21.8).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrustedHeaderConfig {
    pub user_id_header: String,
    #[serde(default)]
    pub email_header: Option<String>,
    #[serde(default)]
    pub team_header: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthWebhookConfig {
    pub url: Url,
    #[serde(default)]
    pub header_allowlist: Vec<String>,
    #[serde(default)]
    pub forward_credential: bool,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u32,
    pub mode: WebhookMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WebhookMode {
    Exclusive,
    FallbackAfterKeys,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SsoWebhookConfig {
    pub url: Url,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderConfig {
    Oidc(OidcConfig),
    Saml(SamlConfig),
    Scim(ScimConfig),
    Jwt(JwtConfig),
    Introspection(IntrospectionConfig),
    Oauth2Proxy(TrustedHeaderConfig),
    AuthWebhook(AuthWebhookConfig),
    SsoWebhook(SsoWebhookConfig),
}

impl ProviderConfig {
    /// Teams the config names by id; the caller loads their organizations for `check_team_refs`.
    pub fn team_refs(&self) -> Vec<TeamId> {
        team_fields(self).map(|(_, team)| team).collect()
    }
}

fn team_fields(config: &ProviderConfig) -> impl Iterator<Item = (&'static str, TeamId)> {
    let default_team = match config {
        ProviderConfig::Jwt(JwtConfig {
            unregistered_behavior: Unregistered::DefaultTeam(team),
            ..
        }) => Some(("unregistered_behavior", *team)),
        _ => None,
    };
    default_team.into_iter()
}

/// Binds the config's team references to their organizations (E-T5-1 ②). `loaded_orgs` maps each
/// id of `team_refs()` to the `teams.org_id` the repository loaded by that id, never to an org
/// from the request or the config; a missing entry means no such live team. An organization
/// provider may only name teams of its own organization.
pub fn check_team_refs(
    config: &ProviderConfig,
    scope: ProviderScope,
    loaded_orgs: &BTreeMap<TeamId, OrgId>,
) -> Result<(), ConfigError> {
    team_fields(config).try_for_each(|(field, team)| match (loaded_orgs.get(&team), scope) {
        (None, _) => Err(ConfigError::Invalid {
            field,
            reason: "not_found",
        }),
        (Some(org), ProviderScope::Org(own)) if *org != own => Err(ConfigError::Invalid {
            field,
            reason: "other_org",
        }),
        (Some(_), ProviderScope::Platform | ProviderScope::Org(_)) => Ok(()),
    })
}

/// Why a provider config was refused. No variant carries a value from the config, so an error
/// can never echo a secret pasted into the wrong field.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    #[error("secrets must be referenced through credential_id, found inline `{key}`")]
    InlineSecret { key: &'static str },
    #[error("a {} provider cannot be organization-scoped", kind.name())]
    ScopeNotAllowed { kind: ProviderKind },
    #[error("malformed config at `{path}`")]
    Malformed { path: String },
    #[error("invalid `{field}`: {reason}")]
    Invalid {
        field: &'static str,
        reason: &'static str,
    },
}

/// Validates a provider's `config` JSON for `kind` at `scope` (§8.21.2): no inline secrets,
/// a kind the scope allows, the kind's structure, then its value rules.
pub fn validate_config(
    kind: ProviderKind,
    scope: ProviderScope,
    json: &Value,
) -> Result<ProviderConfig, ConfigError> {
    if let Some(key) = inline_secret(json) {
        return Err(ConfigError::InlineSecret { key });
    }
    if !allowed_scope(kind, scope) {
        return Err(ConfigError::ScopeNotAllowed { kind });
    }
    let config = match kind {
        ProviderKind::Oidc => ProviderConfig::Oidc(decode(json)?),
        ProviderKind::Saml => ProviderConfig::Saml(decode(json)?),
        ProviderKind::Scim => ProviderConfig::Scim(decode(json)?),
        ProviderKind::Jwt => ProviderConfig::Jwt(decode(json)?),
        ProviderKind::Oauth2Introspection => ProviderConfig::Introspection(decode(json)?),
        ProviderKind::Oauth2Proxy => ProviderConfig::Oauth2Proxy(decode(json)?),
        ProviderKind::CustomAuthWebhook => ProviderConfig::AuthWebhook(decode(json)?),
        ProviderKind::CustomSsoWebhook => ProviderConfig::SsoWebhook(decode(json)?),
    };
    match &config {
        ProviderConfig::Oidc(c) => check_oidc(c, scope),
        ProviderConfig::Saml(c) => check_saml(c),
        ProviderConfig::Scim(c) => check_scim(c, scope),
        ProviderConfig::Jwt(c) => check_jwt(c, scope),
        ProviderConfig::Introspection(c) => check_introspection(c),
        ProviderConfig::Oauth2Proxy(c) => check_trusted_headers(c),
        ProviderConfig::AuthWebhook(c) => check_auth_webhook(c),
        ProviderConfig::SsoWebhook(c) => check_sso_webhook(c),
    }?;
    Ok(config)
}

fn inline_secret(json: &Value) -> Option<&'static str> {
    match json {
        Value::Object(map) => map.iter().find_map(|(key, child)| {
            INLINE_SECRET_KEYS
                .into_iter()
                .find(|secret| key.eq_ignore_ascii_case(secret))
                .or_else(|| inline_secret(child))
        }),
        Value::Array(items) => items.iter().find_map(inline_secret),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => None,
    }
}

pub(super) fn decode<T: DeserializeOwned>(json: &Value) -> Result<T, ConfigError> {
    serde_path_to_error::deserialize(json).map_err(|e| ConfigError::Malformed {
        path: e.path().to_string(),
    })
}

fn check_oidc(c: &OidcConfig, scope: ProviderScope) -> Result<(), ConfigError> {
    ensure(
        matches!(c.claim_map.subject.as_str(), "sub" | "oid"),
        "claim_map.subject",
        "not_a_stable_identifier",
    )?;
    outbound_url(&c.issuer, scope, "issuer")?;
    non_empty(&c.client_id, "client_id")?;
    ensure(
        c.scopes.iter().any(|s| s == "openid"),
        "scopes",
        "missing_openid",
    )?;
    claim_map(&c.claim_map, "claim_map")?;
    email_domains(&c.allowed_email_domains, "allowed_email_domains")?;
    entries(&c.required_groups, "required_groups")?;
    if let Some(url) = &c.end_session_endpoint {
        outbound_url(url, scope, "end_session_endpoint")?;
    }
    match (&c.template, c.email_trust) {
        (OidcTemplate::Microsoft { tenant_id, .. }, _) => {
            non_empty(tenant_id, "template.tenant_id")?;
            ensure(
                !multi_tenant_segment(tenant_id),
                "template.tenant_id",
                "multi_tenant",
            )?;
            let pinned = format!("https://login.microsoftonline.com/{tenant_id}/v2.0");
            ensure(c.issuer.as_str() == pinned, "issuer", "tenant_mismatch")
        }
        (OidcTemplate::Google { hd }, trust) => match hd {
            Some(hd) => non_empty(hd, "template.hd"),
            None => ensure(
                trust == EmailTrust::VerifiedClaim,
                "template.hd",
                "required_for_tenant_pinned",
            ),
        },
        (OidcTemplate::Generic, trust) => ensure(
            trust == EmailTrust::VerifiedClaim,
            "email_trust",
            "requires_pinned_template",
        ),
    }
}

fn check_saml(c: &SamlConfig) -> Result<(), ConfigError> {
    non_empty(&c.idp_metadata_xml, "idp_metadata_xml")?;
    non_empty(&c.idp_entity_id, "idp_entity_id")?;
    non_empty(&c.sp_entity_id, "sp_entity_id")?;
    ensure(
        (1..=300).contains(&c.max_issue_delay_s),
        "max_issue_delay_s",
        "out_of_range",
    )?;
    ensure(
        !c.allowed_signature_algorithms.is_empty()
            && c.allowed_signature_algorithms
                .iter()
                .all(|a| SAML_ALLOWED_SIGNATURE_ALGORITHMS.contains(&a.as_str())),
        "allowed_signature_algorithms",
        "not_allowed",
    )?;
    if let Some(format) = &c.nameid_format {
        non_empty(format, "nameid_format")?;
    }
    claim_map(&c.attribute_map, "attribute_map")?;
    email_domains(&c.allowed_email_domains, "allowed_email_domains")?;
    entries(&c.required_groups, "required_groups")
}

fn check_scim(c: &ScimConfig, scope: ProviderScope) -> Result<(), ConfigError> {
    if let (ProviderScope::Org(own), Some(target)) = (scope, c.auto_create_team_org_id) {
        ensure(target == own, "auto_create_team_org_id", "other_org")?;
    }
    let g = &c.guard;
    ensure(
        (1..=MAX_GUARD_THRESHOLD_MIN).contains(&g.threshold_min),
        "guard.threshold_min",
        "out_of_range",
    )?;
    ensure(
        g.threshold_pct > Decimal::ZERO && g.threshold_pct <= Decimal::ONE,
        "guard.threshold_pct",
        "out_of_range",
    )?;
    ensure(
        (60..=900).contains(&g.window_s) && g.window_s.is_multiple_of(60),
        "guard.window_s",
        "out_of_range",
    )
}

fn check_jwt(c: &JwtConfig, scope: ProviderScope) -> Result<(), ConfigError> {
    non_empty(&c.issuer, "issuer")?;
    non_empty(&c.audience, "audience")?;
    outbound_url(&c.jwks_uri, scope, "jwks_uri")?;
    if let Some(url) = &c.userinfo {
        outbound_url(url, scope, "userinfo")?;
    }
    match &c.tenant_claim {
        Some((claim, value)) => {
            non_empty(claim, "tenant_claim")?;
            non_empty(value, "tenant_claim")?;
        }
        None => ensure(
            matches!(scope, ProviderScope::Platform) || !multi_tenant_issuer(&c.issuer),
            "tenant_claim",
            "required_for_multi_tenant_issuer",
        )?,
    }
    non_empty(&c.claim_map.user_id, "claim_map.user_id")?;
    ensure(
        (1..=86_400).contains(&c.max_token_lifetime_s),
        "max_token_lifetime_s",
        "out_of_range",
    )
}

fn check_introspection(c: &IntrospectionConfig) -> Result<(), ConfigError> {
    outbound_url(&c.endpoint, ProviderScope::Platform, "endpoint")?;
    non_empty(&c.client_id, "client_id")?;
    non_empty(&c.user_field, "user_field")?;
    non_empty(&c.team_field, "team_field")
}

fn check_trusted_headers(c: &TrustedHeaderConfig) -> Result<(), ConfigError> {
    identity_header(&c.user_id_header, "user_id_header")?;
    if let Some(h) = &c.email_header {
        identity_header(h, "email_header")?;
    }
    if let Some(h) = &c.team_header {
        identity_header(h, "team_header")?;
    }
    Ok(())
}

fn check_auth_webhook(c: &AuthWebhookConfig) -> Result<(), ConfigError> {
    https_url(&c.url, "url")?;
    webhook_timeout(c.timeout_ms)?;
    c.header_allowlist.iter().try_for_each(|h| {
        ensure(header_name(h), "header_allowlist", "invalid_header_name")?;
        ensure(
            !is_never_forwarded(h),
            "header_allowlist",
            "never_forwarded",
        )
    })
}

fn check_sso_webhook(c: &SsoWebhookConfig) -> Result<(), ConfigError> {
    https_url(&c.url, "url")?;
    webhook_timeout(c.timeout_ms)
}

fn ensure(ok: bool, field: &'static str, reason: &'static str) -> Result<(), ConfigError> {
    if ok {
        Ok(())
    } else {
        Err(ConfigError::Invalid { field, reason })
    }
}

fn non_empty(s: &str, field: &'static str) -> Result<(), ConfigError> {
    ensure(!s.trim().is_empty(), field, "must_not_be_empty")
}

fn entries(list: &[String], field: &'static str) -> Result<(), ConfigError> {
    list.iter().try_for_each(|s| non_empty(s, field))
}

fn email_domains(list: &[String], field: &'static str) -> Result<(), ConfigError> {
    list.iter().try_for_each(|d| {
        ensure(
            !d.is_empty() && !d.contains('@') && !d.contains(char::is_whitespace),
            field,
            "invalid_domain",
        )
    })
}

fn claim_map(m: &ClaimMap, field: &'static str) -> Result<(), ConfigError> {
    let groups = m.groups.as_deref().unwrap_or("groups");
    ensure(
        [
            m.subject.as_str(),
            m.email.as_str(),
            m.display_name.as_str(),
            groups,
        ]
        .iter()
        .all(|s| !s.trim().is_empty()),
        field,
        "must_not_be_empty",
    )
}

/// Outbound IdP URLs are https (§8.21.2 ④). Plain http is allowed only for a platform provider on
/// a loopback host (the local IdP of D18); which hosts are reachable is `UrlPolicy`'s decision.
fn outbound_url(url: &Url, scope: ProviderScope, field: &'static str) -> Result<(), ConfigError> {
    let local_http = url.scheme() == "http" && scope == ProviderScope::Platform && loopback(url);
    if local_http {
        Ok(())
    } else {
        https_url(url, field)
    }
}

fn loopback(url: &Url) -> bool {
    match url.host() {
        Some(Host::Ipv4(ip)) => IpAddr::V4(ip).is_loopback(),
        Some(Host::Ipv6(ip)) => IpAddr::V6(ip).is_loopback(),
        Some(Host::Domain(name)) => name.eq_ignore_ascii_case("localhost"),
        None => false,
    }
}

fn https_url(url: &Url, field: &'static str) -> Result<(), ConfigError> {
    ensure(url.scheme() == "https", field, "https_required")
}

fn webhook_timeout(ms: u32) -> Result<(), ConfigError> {
    ensure(
        (1..=MAX_WEBHOOK_TIMEOUT_MS).contains(&ms),
        "timeout_ms",
        "out_of_range",
    )
}

fn header_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn identity_header(name: &str, field: &'static str) -> Result<(), ConfigError> {
    ensure(header_name(name), field, "invalid_header_name")?;
    let lower = name.to_ascii_lowercase();
    ensure(
        !lower.contains("role") && !lower.contains("scope"),
        field,
        "privilege_header",
    )
}

fn multi_tenant_segment(segment: &str) -> bool {
    MULTI_TENANT_SEGMENTS.contains(&segment.to_ascii_lowercase().as_str())
}

/// Entra `common`/`organizations`/`consumers` (and the `{tenantid}` template) and Google issue
/// tokens for many tenants under one issuer (§8.21.8).
fn multi_tenant_issuer(issuer: &str) -> bool {
    let lower = issuer.to_ascii_lowercase();
    let rest = lower.strip_prefix("https://").unwrap_or(&lower);
    let mut parts = rest.split('/');
    let host = parts.next().unwrap_or_default();
    let tenant = parts.next().unwrap_or_default();
    match host {
        "accounts.google.com" => true,
        "login.microsoftonline.com" | "sts.windows.net" => multi_tenant_segment(tenant),
        _ => false,
    }
}

fn default_true() -> bool {
    true
}

fn default_max_issue_delay_s() -> u32 {
    90
}

fn default_saml_algorithms() -> Vec<String> {
    SAML_ALLOWED_SIGNATURE_ALGORITHMS
        .into_iter()
        .map(str::to_owned)
        .collect()
}

fn default_max_token_lifetime_s() -> u32 {
    86_400
}

fn default_timeout_ms() -> u32 {
    2000
}
