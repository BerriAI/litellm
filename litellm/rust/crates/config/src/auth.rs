use std::sync::LazyLock;

use serde::{Deserialize, Deserializer, de::Error as _};
use spiffe::TrustDomain;

use crate::AdditionalFields;

/// A config value YAML may give as one string or a list of them.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum OneOrMany {
    One(String),
    Many(Box<[String]>),
}

impl OneOrMany {
    pub fn values(&self) -> &[String] {
        match self {
            Self::One(value) => std::slice::from_ref(value),
            Self::Many(values) => values,
        }
    }
}

/// A `*_jwt_field` setting: `get_nested_value`'s key path, split once at config load. Keys are
/// separated by `.`, `\.` is a dot inside a key, and one leading `metadata.` is dropped.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(from = "String")]
pub struct ClaimPath {
    text: String,
    keys: Box<[String]>,
}

impl ClaimPath {
    pub fn as_str(&self) -> &str {
        &self.text
    }

    /// Empty for an empty setting, which names no claim.
    pub fn keys(&self) -> &[String] {
        &self.keys
    }
}

impl From<String> for ClaimPath {
    fn from(text: String) -> Self {
        let keys = match text.as_str() {
            "" => Box::default(),
            path => split_unescaped(path.strip_prefix("metadata.").unwrap_or(path)),
        };
        Self { text, keys }
    }
}

impl From<&str> for ClaimPath {
    fn from(text: &str) -> Self {
        Self::from(text.to_owned())
    }
}

impl std::fmt::Display for ClaimPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

fn split_unescaped(path: &str) -> Box<[String]> {
    path.split('.')
        .fold(Vec::new(), |mut keys: Vec<String>, piece| {
            match keys.last_mut().filter(|key| key.ends_with('\\')) {
                Some(escaped) => {
                    escaped.pop();
                    escaped.push('.');
                    escaped.push_str(piece);
                }
                None => keys.push(piece.to_owned()),
            }
            keys
        })
        .into_boxed_slice()
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, strum::IntoStaticStr)]
pub enum RbacRole {
    #[serde(rename = "proxy_admin")]
    #[strum(serialize = "proxy_admin")]
    ProxyAdmin,
    #[serde(rename = "team")]
    #[strum(serialize = "team")]
    Team,
    #[serde(rename = "internal_user")]
    #[strum(serialize = "internal_user")]
    InternalUser,
}

#[derive(
    Clone, Copy, Debug, Deserialize, PartialEq, Eq, strum::IntoStaticStr, strum::EnumString,
)]
pub enum LitellmRole {
    #[serde(rename = "proxy_admin")]
    #[strum(serialize = "proxy_admin")]
    ProxyAdmin,
    #[serde(rename = "proxy_admin_viewer")]
    #[strum(serialize = "proxy_admin_viewer")]
    ProxyAdminViewOnly,
    #[serde(rename = "org_admin")]
    #[strum(serialize = "org_admin")]
    OrgAdmin,
    #[serde(rename = "internal_user")]
    #[strum(serialize = "internal_user")]
    InternalUser,
    #[serde(rename = "internal_user_viewer")]
    #[strum(serialize = "internal_user_viewer")]
    InternalUserViewOnly,
    #[serde(rename = "team")]
    #[strum(serialize = "team")]
    Team,
    #[serde(rename = "customer")]
    #[strum(serialize = "customer")]
    Customer,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, strum::IntoStaticStr)]
pub enum UnregisteredJwtClientBehavior {
    #[default]
    #[serde(rename = "fallback_team_mapping")]
    #[strum(serialize = "fallback_team_mapping")]
    FallbackTeamMapping,
    #[serde(rename = "reject")]
    #[strum(serialize = "reject")]
    Reject,
    #[serde(rename = "auto_register")]
    #[strum(serialize = "auto_register")]
    AutoRegister,
    #[serde(rename = "link_only")]
    #[strum(serialize = "link_only")]
    LinkOnly,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RoleMapping {
    pub role: String,
    pub internal_role: RbacRole,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct JwtLitellmRoleMap {
    pub jwt_role: String,
    pub litellm_role: LitellmRole,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ScopeMapping {
    pub scope: String,
    #[serde(default)]
    pub models: Option<Box<[String]>>,
    #[serde(default)]
    pub routes: Option<Box<[String]>>,
}

/// One `general_settings.role_permissions` entry (`RoleBasedPermissions`).
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RolePermissions {
    pub role: RbacRole,
    #[serde(default)]
    pub models: Option<Box<[String]>>,
    #[serde(default)]
    pub routes: Option<Box<[String]>>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
pub enum RoutingPath {
    #[default]
    #[serde(rename = "oauth2")]
    OAuth2,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct JwtRoutingOverride {
    pub iss: OneOrMany,
    #[serde(default)]
    pub client_id: Option<OneOrMany>,
    #[serde(default)]
    pub scope: Option<OneOrMany>,
    #[serde(default)]
    pub aud: Option<OneOrMany>,
    #[serde(default)]
    pub path: RoutingPath,
}

pub const AWS_STS_WILDCARD_ISSUER: &str = "https://*.tokens.sts.global.api.aws";
const AWS_STS_ISSUER_PREFIX: &str = "https://";
const AWS_STS_ISSUER_SUFFIX: &str = ".tokens.sts.global.api.aws";

/// Whether `issuer` is a single-label HTTPS AWS STS outbound identity federation issuer URL.
pub fn is_aws_sts_issuer_url(issuer: &str) -> bool {
    let Some(label) = issuer
        .strip_prefix(AWS_STS_ISSUER_PREFIX)
        .and_then(|rest| rest.strip_suffix(AWS_STS_ISSUER_SUFFIX))
    else {
        return false;
    };
    is_valid_dns_label(label)
}

fn is_valid_dns_label(label: &str) -> bool {
    let bytes = label.as_bytes();
    (1..=63).contains(&bytes.len())
        && bytes
            .first()
            .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        && bytes
            .last()
            .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        && bytes
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-')
}

/// Whether `org_id` matches AWS Organizations ID syntax (`o-[a-z0-9]{10,32}`).
pub fn is_valid_aws_org_id(org_id: &str) -> bool {
    let Some(rest) = org_id.strip_prefix("o-") else {
        return false;
    };
    (10..=32).contains(&rest.len())
        && rest
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct JwtIssuerConfig {
    pub issuer: String,
    pub jwks_url: Option<String>,
    pub audience: Option<OneOrMany>,
    pub disable_audience_validation: bool,
    pub user_id_jwt_field: Option<ClaimPath>,
    pub user_email_jwt_field: Option<ClaimPath>,
    pub team_id_jwt_field: Option<ClaimPath>,
    pub team_ids_jwt_field: Option<ClaimPath>,
    pub org_id_jwt_field: Option<ClaimPath>,
    pub end_user_id_jwt_field: Option<ClaimPath>,
    pub customer_org_alias_jwt_field: Option<ClaimPath>,
    pub customer_member_id_jwt_field: Option<ClaimPath>,
    pub customer_team_id_jwt_field: Option<ClaimPath>,
    pub virtual_key_claim_field: Option<ClaimPath>,
    pub unregistered_jwt_client_behavior: Option<UnregisteredJwtClientBehavior>,
    pub agent_identity_provider: Option<AgentIdentityProvider>,
    pub okta_org: Option<String>,
    /// Makes the issuer a SPIFFE trust domain, whose tokens must be JWT-SVIDs for workloads in it.
    #[serde(deserialize_with = "trust_domain_name")]
    pub spiffe_trust_domain: Option<TrustDomain>,
    /// AWS Organization ID required in `claims["https://sts.amazonaws.com/"]["org_id"]`.
    #[serde(deserialize_with = "aws_org_id_value")]
    pub aws_org_id: Option<String>,
}

fn aws_org_id_value<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    let Some(org_id) = Option::<String>::deserialize(deserializer)? else {
        return Err(D::Error::custom(
            "aws_org_id must not be null. An os.environ/ reference to an unset variable resolves to null, \
             so set that variable or remove the key",
        ));
    };
    if is_valid_aws_org_id(&org_id) {
        Ok(Some(org_id))
    } else {
        Err(D::Error::custom(format!(
            "aws_org_id must be an AWS Organization ID matching ^o-[a-z0-9]{{10,32}}$, got {org_id:?}"
        )))
    }
}

/// A trust domain spelled as its bare, lowercase name, so `spiffe://td/path` or `TD` is refused
/// at load instead of being read as some other trust domain. An explicit null is refused too, since an
/// `os.environ/` reference to an unset variable resolves to one and would turn the issuer's SPIFFE checks off.
fn trust_domain_name<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<TrustDomain>, D::Error> {
    let Some(name) = Option::<String>::deserialize(deserializer)? else {
        return Err(D::Error::custom(
            "spiffe_trust_domain must not be null. An os.environ/ reference to an unset variable resolves to null, \
             so set that variable or remove the key",
        ));
    };
    match TrustDomain::new(&name) {
        Ok(trust_domain) if trust_domain.as_str() == name => Ok(Some(trust_domain)),
        _ => Err(D::Error::custom(format!(
            "spiffe_trust_domain must be a lowercase SPIFFE trust domain name, got {name:?}"
        ))),
    }
}

/// `JWTIssuerConfig.validate_spiffe_issuer` and `LiteLLM_JWTAuth.refuse_a_spiffe_issuer_listed_twice`. Without an
/// audience check, a JWT-SVID minted for any other service would be accepted here. The first entry for an issuer wins,
/// so a plain duplicate above the SPIFFE one would drop its checks.
fn trustworthy_issuers<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Box<[JwtIssuerConfig]>>, D::Error> {
    let issuers = Option::<Box<[JwtIssuerConfig]>>::deserialize(deserializer)?;
    if issuers
        .iter()
        .flatten()
        .any(|issuer| issuer.spiffe_trust_domain.is_some() && issuer.disable_audience_validation)
    {
        return Err(D::Error::custom(
            "spiffe_trust_domain needs audience validation",
        ));
    }
    let entries = issuers.as_deref().unwrap_or_default();
    for entry in entries {
        if entry.issuer.contains('*') && !entry.is_aws_sts_wildcard() {
            return Err(D::Error::custom(format!(
                "Wildcard JWT issuer patterns are only supported for {AWS_STS_WILDCARD_ISSUER}, got {:?}",
                entry.issuer
            )));
        }
        if entry.is_aws_sts_wildcard() {
            if entry.aws_org_id.is_none() {
                return Err(D::Error::custom(format!(
                    "Wildcard JWT issuer {AWS_STS_WILDCARD_ISSUER} requires aws_org_id"
                )));
            }
            if entry.jwks_url.as_deref().is_some_and(|url| !url.is_empty()) {
                return Err(D::Error::custom(format!(
                    "Wildcard JWT issuer {AWS_STS_WILDCARD_ISSUER} cannot set a static jwks_url"
                )));
            }
        }
        if (entry.is_aws_sts_wildcard() || entry.aws_org_id.is_some())
            && entry.disable_audience_validation
        {
            return Err(D::Error::custom("aws_org_id needs audience validation"));
        }
    }
    if let Some(repeated) = entries.iter().find(|entry| {
        (entry.spiffe_trust_domain.is_some()
            || entry.is_aws_sts_wildcard()
            || entry.aws_org_id.is_some())
            && entries
                .iter()
                .filter(|other| other.issuer == entry.issuer)
                .count()
                > 1
    }) {
        let setting = if repeated.spiffe_trust_domain.is_some() {
            "spiffe_trust_domain"
        } else {
            "aws_org_id"
        };
        return Err(D::Error::custom(format!(
            "JWT issuer {} sets {setting} and is listed more than once",
            repeated.issuer
        )));
    }
    Ok(issuers)
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AgentIdentityProvider {
    Okta,
}

/// `general_settings.litellm_jwtauth`, with `LiteLLM_JWTAuth`'s defaults. `custom_validate` is
/// the operator's import path: only the host can run it, so the core only learns that it is set.
#[derive(Clone, Deserialize, veil::Redact)]
#[serde(default)]
pub struct JwtAuthSettings {
    pub admin_jwt_scope: String,
    pub admin_allowed_routes: Box<[String]>,
    pub team_id_jwt_field: Option<ClaimPath>,
    pub team_id_upsert: bool,
    pub team_ids_jwt_field: Option<ClaimPath>,
    pub upsert_sso_user_to_team: bool,
    pub team_allowed_routes: Box<[String]>,
    pub team_id_default: Option<String>,
    pub team_alias_jwt_field: Option<ClaimPath>,
    pub org_id_jwt_field: Option<ClaimPath>,
    pub org_alias_jwt_field: Option<ClaimPath>,
    pub user_id_jwt_field: Option<ClaimPath>,
    pub user_email_jwt_field: Option<ClaimPath>,
    pub user_allowed_email_domain: Option<String>,
    pub user_roles_jwt_field: Option<ClaimPath>,
    pub user_allowed_roles: Option<Box<[String]>>,
    pub user_id_upsert: bool,
    pub end_user_id_jwt_field: Option<ClaimPath>,
    pub customer_org_alias_jwt_field: Option<ClaimPath>,
    pub customer_member_id_jwt_field: Option<ClaimPath>,
    pub customer_team_id_jwt_field: Option<ClaimPath>,
    pub agent_id_jwt_field: Option<ClaimPath>,
    pub mcp_client_id_jwt_field: Option<String>,
    pub public_key_url: Option<String>,
    pub audience: Option<String>,
    pub public_key_ttl: f64,
    pub public_key_stale_ttl: f64,
    pub public_allowed_routes: Box<[String]>,
    pub enforce_rbac: bool,
    pub roles_jwt_field: Option<ClaimPath>,
    pub role_mappings: Option<Box<[RoleMapping]>>,
    pub object_id_jwt_field: Option<ClaimPath>,
    pub scope_mappings: Option<Box<[ScopeMapping]>>,
    pub enforce_scope_based_access: bool,
    pub enforce_team_based_model_access: bool,
    pub custom_validate: Option<String>,
    pub jwt_litellm_role_map: Option<Box<[JwtLitellmRoleMap]>>,
    pub sync_user_role_and_teams: bool,
    pub oidc_userinfo_endpoint: Option<String>,
    pub oidc_userinfo_enabled: bool,
    pub oidc_userinfo_cache_ttl: f64,
    #[serde(alias = "jwt_client_id_field")]
    pub virtual_key_claim_field: Option<ClaimPath>,
    pub virtual_key_mapping_cache_ttl: f64,
    pub unregistered_jwt_client_behavior: UnregisteredJwtClientBehavior,
    pub auto_register_map_existing_key: bool,
    pub routing_overrides: Option<Box<[JwtRoutingOverride]>>,
    pub team_claim_fallback: bool,
    pub fallback_to_db_teams: bool,
    #[serde(deserialize_with = "trustworthy_issuers")]
    pub issuers: Option<Box<[JwtIssuerConfig]>>,
    #[serde(flatten)]
    #[redact(with = "[REDACTED]")]
    pub additional_fields: AdditionalFields,
}

fn to_owned_strings(values: &[&str]) -> Box<[String]> {
    values.iter().map(|value| (*value).to_owned()).collect()
}

impl Default for JwtAuthSettings {
    fn default() -> Self {
        Self {
            admin_jwt_scope: "litellm_proxy_admin".to_owned(),
            admin_allowed_routes: to_owned_strings(&[
                "management_routes",
                "spend_tracking_routes",
                "global_spend_tracking_routes",
                "info_routes",
            ]),
            team_id_jwt_field: None,
            team_id_upsert: false,
            team_ids_jwt_field: None,
            upsert_sso_user_to_team: false,
            team_allowed_routes: to_owned_strings(&[
                "openai_routes",
                "info_routes",
                "mcp_routes",
                "/v1/messages",
                "/v1/messages/count_tokens",
                "/rag/ingest",
                "/v1/rag/ingest",
                "/rag/query",
                "/v1/rag/query",
            ]),
            team_id_default: None,
            team_alias_jwt_field: None,
            org_id_jwt_field: None,
            org_alias_jwt_field: None,
            user_id_jwt_field: None,
            user_email_jwt_field: None,
            user_allowed_email_domain: None,
            user_roles_jwt_field: None,
            user_allowed_roles: None,
            user_id_upsert: false,
            end_user_id_jwt_field: None,
            customer_org_alias_jwt_field: None,
            customer_member_id_jwt_field: None,
            customer_team_id_jwt_field: None,
            agent_id_jwt_field: None,
            mcp_client_id_jwt_field: None,
            public_key_url: None,
            audience: None,
            public_key_ttl: 600.0,
            public_key_stale_ttl: 3600.0,
            public_allowed_routes: to_owned_strings(&["public_routes"]),
            enforce_rbac: false,
            roles_jwt_field: None,
            role_mappings: None,
            object_id_jwt_field: None,
            scope_mappings: None,
            enforce_scope_based_access: false,
            enforce_team_based_model_access: false,
            custom_validate: None,
            jwt_litellm_role_map: None,
            sync_user_role_and_teams: false,
            oidc_userinfo_endpoint: None,
            oidc_userinfo_enabled: false,
            oidc_userinfo_cache_ttl: 300.0,
            virtual_key_claim_field: None,
            virtual_key_mapping_cache_ttl: 300.0,
            unregistered_jwt_client_behavior: UnregisteredJwtClientBehavior::FallbackTeamMapping,
            auto_register_map_existing_key: false,
            routing_overrides: None,
            team_claim_fallback: false,
            fallback_to_db_teams: false,
            issuers: None,
            additional_fields: AdditionalFields::default(),
        }
    }
}

static SPIFFE_KEY_CLAIM: LazyLock<ClaimPath> = LazyLock::new(|| "sub".into());

/// A SPIFFE issuer admits only workloads whose SPIFFE ID maps to a key unless its own entry says otherwise. It never
/// inherits the global values, whose defaults admit every workload in the trust domain.
impl JwtIssuerConfig {
    pub fn is_aws_sts_wildcard(&self) -> bool {
        self.issuer == AWS_STS_WILDCARD_ISSUER
    }

    pub fn matches_token_issuer(&self, token_issuer: &str) -> bool {
        if self.is_aws_sts_wildcard() {
            is_aws_sts_issuer_url(token_issuer)
        } else {
            self.issuer == token_issuer
        }
    }

    fn own_virtual_key_claim_field(&self) -> Option<&ClaimPath> {
        self.virtual_key_claim_field.as_ref().or_else(|| {
            self.spiffe_trust_domain
                .is_some()
                .then(|| &*SPIFFE_KEY_CLAIM)
        })
    }

    fn own_unregistered_jwt_client_behavior(&self) -> Option<UnregisteredJwtClientBehavior> {
        self.unregistered_jwt_client_behavior.or_else(|| {
            self.spiffe_trust_domain
                .is_some()
                .then_some(UnregisteredJwtClientBehavior::Reject)
        })
    }
}

impl JwtAuthSettings {
    pub fn issuer(&self, issuer: Option<&str>) -> Option<&JwtIssuerConfig> {
        let issuer = issuer?;
        let issuers = self.issuers.as_deref()?;
        issuers
            .iter()
            .find(|config| config.issuer != AWS_STS_WILDCARD_ISSUER && config.issuer == issuer)
            .or_else(|| {
                issuers
                    .iter()
                    .find(|config| config.matches_token_issuer(issuer))
            })
    }

    pub fn configured_issuer(&self, issuer: Option<&str>) -> Option<&JwtIssuerConfig> {
        let issuer = issuer?;
        let issuers = self.issuers.as_deref()?;
        issuers
            .iter()
            .find(|config| config.issuer == issuer)
            .or_else(|| self.issuer(Some(issuer)))
    }

    pub fn is_virtual_key_mapping_configured(&self) -> bool {
        self.virtual_key_claim_field.is_some()
            || self
                .issuers
                .as_deref()
                .unwrap_or_default()
                .iter()
                .any(|config| config.own_virtual_key_claim_field().is_some())
    }

    pub fn virtual_key_claim_field(&self, issuer: Option<&str>) -> Option<&ClaimPath> {
        self.configured_issuer(issuer)
            .and_then(JwtIssuerConfig::own_virtual_key_claim_field)
            .or(self.virtual_key_claim_field.as_ref())
    }

    pub fn is_user_identity_claim(&self, claim_field: &str, issuer: Option<&str>) -> bool {
        let (user_id, user_email) = match self.configured_issuer(issuer) {
            None => (
                self.user_id_jwt_field.as_ref(),
                self.user_email_jwt_field.as_ref(),
            ),
            Some(config) => (
                config
                    .user_id_jwt_field
                    .as_ref()
                    .or(self.user_id_jwt_field.as_ref()),
                config
                    .user_email_jwt_field
                    .as_ref()
                    .or(self.user_email_jwt_field.as_ref()),
            ),
        };
        [user_id, user_email]
            .into_iter()
            .any(|field| field.map(ClaimPath::as_str) == Some(claim_field))
    }

    pub fn unregistered_jwt_client_behavior(
        &self,
        issuer: Option<&str>,
    ) -> UnregisteredJwtClientBehavior {
        self.configured_issuer(issuer)
            .and_then(JwtIssuerConfig::own_unregistered_jwt_client_behavior)
            .unwrap_or(self.unregistered_jwt_client_behavior)
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::{
        AWS_STS_WILDCARD_ISSUER, JwtAuthSettings, JwtIssuerConfig, UnregisteredJwtClientBehavior,
    };

    fn trust_domain(value: serde_json::Value) -> Result<Option<String>, String> {
        serde_json::from_value::<JwtIssuerConfig>(
            json!({"issuer": "https://spire.example", "spiffe_trust_domain": value}),
        )
        .map(|config| config.spiffe_trust_domain.map(|td| td.as_str().to_owned()))
        .map_err(|error| error.to_string())
    }

    #[rstest]
    #[case::name("example.org")]
    #[case::every_allowed_character("a-b_c.0-9")]
    fn a_bare_lowercase_trust_domain_loads(#[case] name: &str) {
        assert_eq!(trust_domain(json!(name)), Ok(Some(name.to_owned())));
    }

    #[rstest]
    fn an_unset_trust_domain_leaves_the_issuer_outside_spiffe() {
        let config: JwtIssuerConfig =
            serde_json::from_value(json!({"issuer": "https://idp.example"})).unwrap();
        assert_eq!(config.spiffe_trust_domain, None);
    }

    #[rstest]
    fn a_null_trust_domain_fails_to_load_instead_of_turning_the_checks_off() {
        let error = trust_domain(json!(null)).unwrap_err();
        assert!(error.contains("must not be null"), "{error}");
    }

    #[rstest]
    #[case::spiffe_id("spiffe://example.org")]
    #[case::spiffe_id_with_path("spiffe://example.org/workload")]
    #[case::uppercase("Example.org")]
    #[case::empty("")]
    #[case::port("example.org:8443")]
    #[case::percent_encoded("example%2eorg")]
    #[case::space("example org")]
    #[case::unresolved_env_reference("os.environ/SPIFFE_TRUST_DOMAIN")]
    fn a_trust_domain_that_is_not_a_bare_lowercase_name_fails_to_load(#[case] name: &str) {
        let error = trust_domain(json!(name)).unwrap_err();
        assert!(
            error.contains("spiffe_trust_domain must be a lowercase SPIFFE trust domain name"),
            "{error}"
        );
    }

    fn load_issuers(issuer: serde_json::Value) -> Result<usize, String> {
        serde_json::from_value::<JwtAuthSettings>(json!({"issuers": [issuer]}))
            .map(|settings| settings.issuers.map_or(0, |issuers| issuers.len()))
            .map_err(|error| error.to_string())
    }

    #[rstest]
    #[case::spiffe_with_audience(json!({"issuer": "i", "spiffe_trust_domain": "example.org", "audience": "litellm"}))]
    #[case::plain_jwt_without_audience_validation(json!({"issuer": "i", "disable_audience_validation": true}))]
    fn an_issuer_that_validates_what_it_must_loads(#[case] issuer: serde_json::Value) {
        assert_eq!(load_issuers(issuer), Ok(1));
    }

    #[rstest]
    fn a_spiffe_issuer_with_audience_validation_off_fails_to_load() {
        let error = load_issuers(json!({
            "issuer": "i",
            "spiffe_trust_domain": "example.org",
            "disable_audience_validation": true,
        }))
        .unwrap_err();
        assert!(
            error.contains("spiffe_trust_domain needs audience validation"),
            "{error}"
        );
    }

    fn issuer_settings(global: serde_json::Value, issuer: serde_json::Value) -> JwtAuthSettings {
        let merge = |base: serde_json::Value, extra: serde_json::Value| {
            let (serde_json::Value::Object(base), serde_json::Value::Object(extra)) = (base, extra)
            else {
                unreachable!()
            };
            base.into_iter()
                .chain(extra)
                .collect::<serde_json::Map<_, _>>()
        };
        let issuer = merge(json!({"issuer": "i", "audience": "litellm"}), issuer);
        serde_json::from_value(merge(global, json!({"issuers": [issuer]})).into()).unwrap()
    }

    #[rstest]
    #[case::nothing_set(json!({}), json!({"spiffe_trust_domain": "example.org"}), Some("sub"), UnregisteredJwtClientBehavior::Reject)]
    #[case::global_values_are_not_inherited(
        json!({"virtual_key_claim_field": "client_id", "unregistered_jwt_client_behavior": "auto_register"}),
        json!({"spiffe_trust_domain": "example.org"}),
        Some("sub"),
        UnregisteredJwtClientBehavior::Reject
    )]
    #[case::explicit_issuer_values_win(
        json!({}),
        json!({
            "spiffe_trust_domain": "example.org",
            "virtual_key_claim_field": "team",
            "unregistered_jwt_client_behavior": "fallback_team_mapping",
        }),
        Some("team"),
        UnregisteredJwtClientBehavior::FallbackTeamMapping
    )]
    #[case::plain_issuer_keeps_the_defaults(json!({}), json!({}), None, UnregisteredJwtClientBehavior::FallbackTeamMapping)]
    #[case::plain_issuer_inherits_global_values(
        json!({"virtual_key_claim_field": "client_id", "unregistered_jwt_client_behavior": "auto_register"}),
        json!({}),
        Some("client_id"),
        UnregisteredJwtClientBehavior::AutoRegister
    )]
    fn a_spiffe_issuer_maps_sub_and_rejects_unmapped_workloads_unless_it_says_otherwise(
        #[case] global: serde_json::Value,
        #[case] issuer: serde_json::Value,
        #[case] claim_field: Option<&str>,
        #[case] behavior: UnregisteredJwtClientBehavior,
    ) {
        let settings = issuer_settings(global, issuer);
        assert_eq!(
            settings
                .virtual_key_claim_field(Some("i"))
                .map(|field| field.as_str()),
            claim_field
        );
        assert_eq!(
            settings.unregistered_jwt_client_behavior(Some("i")),
            behavior
        );
        assert_eq!(
            settings.is_virtual_key_mapping_configured(),
            claim_field.is_some()
        );
    }

    #[rstest]
    #[case::spiffe_entry_first(json!([{"issuer": "i", "spiffe_trust_domain": "example.org"}, {"issuer": "i"}]), true)]
    #[case::spiffe_entry_last(json!([{"issuer": "i"}, {"issuer": "i", "spiffe_trust_domain": "example.org"}]), true)]
    #[case::spiffe_entry_beside_a_plain_duplicate(
        json!([{"issuer": "i"}, {"issuer": "i"}, {"issuer": "j", "spiffe_trust_domain": "example.org"}]),
        false
    )]
    #[case::two_trust_domains(
        json!([{"issuer": "i", "spiffe_trust_domain": "a.example"}, {"issuer": "j", "spiffe_trust_domain": "b.example"}]),
        false
    )]
    fn a_spiffe_issuer_listed_twice_fails_to_load(
        #[case] issuers: serde_json::Value,
        #[case] refused: bool,
    ) {
        let loaded = serde_json::from_value::<JwtAuthSettings>(json!({"issuers": issuers}));
        assert_eq!(
            loaded
                .err()
                .is_some_and(|error| error.to_string().contains("listed more than once")),
            refused
        );
    }

    #[rstest]
    #[case::valid_aws_wildcard(
        json!([{"issuer": "https://*.tokens.sts.global.api.aws", "audience": "litellm", "aws_org_id": "o-abc1234567"}]),
        true
    )]
    #[case::valid_exact_aws_issuer_with_org_id(
        json!([{"issuer": "https://acct-1.tokens.sts.global.api.aws", "audience": "litellm", "aws_org_id": "o-abc1234567"}]),
        true
    )]
    #[case::arbitrary_wildcard_rejected(
        json!([{"issuer": "https://*.example.com", "audience": "litellm", "aws_org_id": "o-abc1234567"}]),
        false
    )]
    #[case::aws_wildcard_without_org_id_rejected(
        json!([{"issuer": "https://*.tokens.sts.global.api.aws", "audience": "litellm"}]),
        false
    )]
    #[case::aws_wildcard_null_org_id_rejected(
        json!([{"issuer": "https://*.tokens.sts.global.api.aws", "audience": "litellm", "aws_org_id": null}]),
        false
    )]
    #[case::aws_wildcard_static_jwks_url_rejected(
        json!([{"issuer": "https://*.tokens.sts.global.api.aws", "audience": "litellm", "aws_org_id": "o-abc1234567", "jwks_url": "https://evil.example/jwks"}]),
        false
    )]
    #[case::aws_wildcard_disable_audience_rejected(
        json!([{"issuer": "https://*.tokens.sts.global.api.aws", "disable_audience_validation": true, "aws_org_id": "o-abc1234567"}]),
        false
    )]
    #[case::invalid_aws_org_id_format_rejected(
        json!([{"issuer": "https://*.tokens.sts.global.api.aws", "audience": "litellm", "aws_org_id": "not-an-org"}]),
        false
    )]
    #[case::duplicate_aws_wildcard_rejected(
        json!([
            {"issuer": "https://*.tokens.sts.global.api.aws", "audience": "litellm", "aws_org_id": "o-abc1234567"},
            {"issuer": "https://*.tokens.sts.global.api.aws", "audience": "litellm", "aws_org_id": "o-def1234567"}
        ]),
        false
    )]
    #[case::exact_and_wildcard_coexist(
        json!([
            {"issuer": "https://*.tokens.sts.global.api.aws", "audience": "litellm", "aws_org_id": "o-abc1234567"},
            {"issuer": "https://prod-1.tokens.sts.global.api.aws", "audience": "litellm-prod", "aws_org_id": "o-abc1234567"}
        ]),
        true
    )]
    fn aws_sts_wildcard_config_validation(#[case] issuers: serde_json::Value, #[case] ok: bool) {
        let loaded = serde_json::from_value::<JwtAuthSettings>(json!({"issuers": issuers}));
        assert_eq!(loaded.is_ok(), ok, "result: {loaded:?}");
    }

    #[rstest]
    fn exact_issuer_takes_precedence_over_aws_sts_wildcard() {
        let settings: JwtAuthSettings = serde_json::from_value(json!({
            "issuers": [
                {"issuer": "https://*.tokens.sts.global.api.aws", "audience": "litellm-org", "aws_org_id": "o-abc1234567"},
                {"issuer": "https://prod-1.tokens.sts.global.api.aws", "audience": "litellm-prod", "aws_org_id": "o-abc1234567"}
            ]
        }))
        .unwrap();
        assert_eq!(
            settings
                .issuer(Some("https://prod-1.tokens.sts.global.api.aws"))
                .map(|c| c.issuer.as_str()),
            Some("https://prod-1.tokens.sts.global.api.aws")
        );
        assert_eq!(
            settings
                .issuer(Some("https://dev-2.tokens.sts.global.api.aws"))
                .map(|c| c.issuer.as_str()),
            Some("https://*.tokens.sts.global.api.aws")
        );
        assert!(settings.issuer(Some(AWS_STS_WILDCARD_ISSUER)).is_none());
    }

    #[rstest]
    #[case::configured_wildcard(AWS_STS_WILDCARD_ISSUER)]
    #[case::concrete_account("https://dev-2.tokens.sts.global.api.aws")]
    fn aws_sts_wildcard_policy_helpers_resolve_configured_and_concrete_issuers(
        #[case] issuer: &str,
    ) {
        let settings: JwtAuthSettings = serde_json::from_value(json!({
            "issuers": [
                {
                    "issuer": AWS_STS_WILDCARD_ISSUER,
                    "audience": "litellm-org",
                    "aws_org_id": "o-abc1234567",
                    "user_id_jwt_field": "sub",
                    "virtual_key_claim_field": "sub",
                    "unregistered_jwt_client_behavior": "reject"
                }
            ]
        }))
        .unwrap();
        assert_eq!(
            settings
                .virtual_key_claim_field(Some(issuer))
                .map(|field| field.as_str()),
            Some("sub")
        );
        assert!(settings.is_user_identity_claim("sub", Some(issuer)));
        assert_eq!(
            settings.unregistered_jwt_client_behavior(Some(issuer)),
            UnregisteredJwtClientBehavior::Reject
        );
    }

    #[rstest]
    #[case::valid_label("https://a1b2c3d4-e5f6.tokens.sts.global.api.aws", true)]
    #[case::single_char_label("https://a.tokens.sts.global.api.aws", true)]
    #[case::multi_label_rejected("https://a.b.tokens.sts.global.api.aws", false)]
    #[case::userinfo_trick_rejected("https://evil.com@.tokens.sts.global.api.aws", false)]
    #[case::path_rejected("https://acct.tokens.sts.global.api.aws/extra", false)]
    #[case::trailing_slash_rejected("https://acct.tokens.sts.global.api.aws/", false)]
    #[case::port_rejected("https://acct.tokens.sts.global.api.aws:8443", false)]
    #[case::http_rejected("http://acct.tokens.sts.global.api.aws", false)]
    #[case::empty_label_rejected("https://.tokens.sts.global.api.aws", false)]
    #[case::leading_hyphen_rejected("https://-bad.tokens.sts.global.api.aws", false)]
    #[case::trailing_hyphen_rejected("https://bad-.tokens.sts.global.api.aws", false)]
    #[case::uppercase_rejected("https://ACCT.tokens.sts.global.api.aws", false)]
    fn aws_sts_issuer_url_matching(#[case] candidate: &str, #[case] matches: bool) {
        assert_eq!(super::is_aws_sts_issuer_url(candidate), matches);
    }
}
