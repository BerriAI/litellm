//! Upstream authentication variants of an MCP server (design §8.10.9). `mcp_servers.auth` holds
//! only the non-secret parameters; secrets live in `credentials` or the per-user tables.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use url::Url;

use crate::credential::CredentialKind;
use crate::ids::OrgId;
use crate::net::is_internal_host_literal;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StaticScheme {
    ApiKey,
    Bearer,
    Basic,
    Authorization,
    Token,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClientAuthMethod {
    None,
    ClientSecretBasic,
    ClientSecretPost,
    PrivateKeyJwt,
}

impl ClientAuthMethod {
    /// The method a registered client (RFC 7591) can have, by its wire name; a registered client
    /// never authenticates with a key.
    pub fn registered(name: &str) -> Option<ClientAuthMethod> {
        match name {
            "none" => Some(ClientAuthMethod::None),
            "client_secret_basic" => Some(ClientAuthMethod::ClientSecretBasic),
            "client_secret_post" => Some(ClientAuthMethod::ClientSecretPost),
            _ => None,
        }
    }

    /// The wire name of any method, as `mcp_oauth_clients.token_endpoint_auth_method` stores it.
    pub fn name(self) -> &'static str {
        match self {
            ClientAuthMethod::None => "none",
            ClientAuthMethod::ClientSecretBasic => "client_secret_basic",
            ClientAuthMethod::ClientSecretPost => "client_secret_post",
            ClientAuthMethod::PrivateKeyJwt => "private_key_jwt",
        }
    }

    /// Any method by its wire name.
    pub fn named(name: &str) -> Option<ClientAuthMethod> {
        match name {
            "private_key_jwt" => Some(ClientAuthMethod::PrivateKeyJwt),
            other => ClientAuthMethod::registered(other),
        }
    }

    /// The wire name of a method a client can be registered with.
    pub fn registered_name(self) -> Option<&'static str> {
        match self {
            ClientAuthMethod::None => Some("none"),
            ClientAuthMethod::ClientSecretBasic => Some("client_secret_basic"),
            ClientAuthMethod::ClientSecretPost => Some("client_secret_post"),
            ClientAuthMethod::PrivateKeyJwt => Option::None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiscoveryMode {
    PerServer,
    Aggregate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DcrMode {
    Bridge,
    Upstream,
    Ephemeral,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BindingMode {
    #[default]
    Disabled,
    Audit,
    Enforce,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallerField {
    Email,
    UserId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IdentityBinding {
    pub mode: BindingMode,
    pub issuer: Option<Url>,
    pub jwks_url: Option<Url>,
    pub audiences: Vec<String>,
    pub principal_claim: String,
    pub caller_field: CallerField,
    pub require_email_verified: bool,
}

impl Default for IdentityBinding {
    fn default() -> IdentityBinding {
        IdentityBinding {
            mode: BindingMode::Disabled,
            issuer: None,
            jwks_url: None,
            audiences: Vec::new(),
            principal_claim: "email".to_owned(),
            caller_field: CallerField::Email,
            require_email_verified: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenRule {
    pub path: String,
    pub expected: String,
}

impl TokenRule {
    /// `path` is dot separated: object keys, or an index into an array. A missing node fails.
    pub fn holds(&self, response: &Value) -> bool {
        self.path
            .split('.')
            .try_fold(response, |node, key| match node {
                Value::Object(map) => map.get(key),
                Value::Array(items) => key.parse::<usize>().ok().and_then(|i| items.get(i)),
                _ => None,
            })
            .is_some_and(|found| match found {
                Value::String(text) => *text == self.expected,
                Value::Bool(flag) => flag.to_string() == self.expected,
                Value::Number(number) => number.to_string() == self.expected,
                _ => false,
            })
    }
}

pub fn token_response_valid(rules: &[TokenRule], response: &Value) -> bool {
    rules.iter().all(|rule| rule.holds(response))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubjectSource {
    DownstreamToken,
    StoredAssertion,
    RefreshToken,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExchangeProfile {
    Rfc8693,
    EntraObo,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceClient {
    pub client_id: String,
    pub token_endpoint_auth: ClientAuthMethod,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum UpstreamAuth {
    None,
    Static {
        scheme: StaticScheme,
        header_name: Option<String>,
    },
    AwsSigv4 {
        region: String,
        #[serde(default = "default_aws_service")]
        service: String,
        role_arn: Option<String>,
        session_name: Option<String>,
    },
    Oauth2ClientCredentials {
        token_url: Url,
        scopes: Vec<String>,
        audience: Option<String>,
        resource: Option<String>,
        token_endpoint_auth: ClientAuthMethod,
    },
    Oauth2AuthorizationCode {
        discovery: DiscoveryMode,
        dcr: DcrMode,
        #[serde(default)]
        identity_binding: IdentityBinding,
        #[serde(default)]
        token_validation: Vec<TokenRule>,
    },
    Oauth2TokenExchange {
        endpoint: Url,
        audience: String,
        subject_token_type: String,
        profile: ExchangeProfile,
    },
    Oauth2IdJag {
        idp_token_endpoint: Url,
        resource_token_endpoint: Url,
        resource: String,
        #[serde(default)]
        audience: Option<String>,
        subject_source: SubjectSource,
        resource_client: ResourceClient,
    },
    TruePassthrough,
    OauthDelegate {
        dcr_bridge: bool,
    },
    OauthPassthrough,
    Byok {
        scheme: StaticScheme,
    },
    /// The gateway signs an RS256 JWT for the upstream on every request (design §8.10.9): `iss`
    /// and `aud` come from here, `sub` from the authenticated caller, and the signing key is the
    /// server's `oauth_private_key` credential.
    JwtSigner {
        issuer: String,
        audience: String,
        ttl_secs: u32,
    },
}

/// The longest lifetime of a JWT the gateway signs for an upstream.
pub const JWT_SIGNER_MAX_TTL_SECS: u32 = 300;

fn default_aws_service() -> String {
    "bedrock-agentcore".to_owned()
}

impl UpstreamAuth {
    /// Parses `mcp_servers.auth` from a write request: a secret-named key anywhere in the raw
    /// document is refused before the variant is read, so unit variants cannot smuggle one.
    pub fn from_json(value: &Value) -> Result<UpstreamAuth, AuthInvalid> {
        reject_secret_keys(value)?;
        serde_json::from_value(value.clone()).map_err(|_| AuthInvalid::Malformed)
    }

    /// A server using this variant may appear in aggregated catalogs. `TruePassthrough` is served
    /// only on its own route (§8.10.9).
    pub fn aggregatable(&self) -> bool {
        !matches!(self, UpstreamAuth::TruePassthrough)
    }

    /// The variant forwards a credential the downstream caller supplied.
    pub fn forwards_caller_credential(&self) -> bool {
        matches!(
            self,
            UpstreamAuth::TruePassthrough
                | UpstreamAuth::OauthDelegate { .. }
                | UpstreamAuth::OauthPassthrough
        )
    }

    /// The method and token endpoint of a `client_credentials` auth whose client is the server's
    /// linked `mcp_oauth_clients` row: `private_key_jwt` (the row's credential holds the key) and
    /// `none` (no credential). Every other auth has no such client.
    pub fn linked_client(&self) -> Option<(ClientAuthMethod, &Url)> {
        match self {
            UpstreamAuth::Oauth2ClientCredentials {
                token_url,
                token_endpoint_auth:
                    method @ (ClientAuthMethod::PrivateKeyJwt | ClientAuthMethod::None),
                ..
            } => Some((*method, token_url)),
            _ => None,
        }
    }

    fn credential_rule(&self) -> CredentialRule {
        const SECRETS: &[CredentialKind] = &[CredentialKind::OauthClientCredentials];
        match self {
            UpstreamAuth::Static { .. } => CredentialRule::Required(&[CredentialKind::ApiKey]),
            UpstreamAuth::AwsSigv4 { .. } => CredentialRule::Optional(&[CredentialKind::Aws]),
            UpstreamAuth::Oauth2ClientCredentials {
                token_endpoint_auth,
                ..
            } => match token_endpoint_auth {
                // The client of these two is the server's linked `mcp_oauth_clients` row, and the
                // key of `private_key_jwt` is that row's credential (user ruling 2026-12-04).
                ClientAuthMethod::None | ClientAuthMethod::PrivateKeyJwt => {
                    CredentialRule::Forbidden
                }
                ClientAuthMethod::ClientSecretBasic | ClientAuthMethod::ClientSecretPost => {
                    CredentialRule::Required(SECRETS)
                }
            },
            UpstreamAuth::Oauth2AuthorizationCode { .. }
            | UpstreamAuth::Oauth2TokenExchange { .. } => CredentialRule::Optional(SECRETS),
            UpstreamAuth::Oauth2IdJag { .. } => CredentialRule::Optional(&[
                CredentialKind::OauthClientCredentials,
                CredentialKind::OauthPrivateKey,
            ]),
            UpstreamAuth::JwtSigner { .. } => {
                CredentialRule::Required(&[CredentialKind::OauthPrivateKey])
            }
            UpstreamAuth::None
            | UpstreamAuth::TruePassthrough
            | UpstreamAuth::OauthDelegate { .. }
            | UpstreamAuth::OauthPassthrough
            | UpstreamAuth::Byok { .. } => CredentialRule::Forbidden,
        }
    }

    fn urls(&self) -> Vec<(&'static str, &Url)> {
        match self {
            UpstreamAuth::Oauth2ClientCredentials { token_url, .. } => {
                vec![("token_url", token_url)]
            }
            UpstreamAuth::Oauth2TokenExchange { endpoint, .. } => vec![("endpoint", endpoint)],
            UpstreamAuth::Oauth2IdJag {
                idp_token_endpoint,
                resource_token_endpoint,
                ..
            } => vec![
                ("idp_token_endpoint", idp_token_endpoint),
                ("resource_token_endpoint", resource_token_endpoint),
            ],
            UpstreamAuth::Oauth2AuthorizationCode {
                identity_binding, ..
            } => identity_binding
                .issuer
                .iter()
                .map(|u| ("identity_binding.issuer", u))
                .chain(
                    identity_binding
                        .jwks_url
                        .iter()
                        .map(|u| ("identity_binding.jwks_url", u)),
                )
                .collect(),
            _ => Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum CredentialRule {
    Forbidden,
    Optional(&'static [CredentialKind]),
    Required(&'static [CredentialKind]),
}

/// What the write path looked up about the credential the server references.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CredentialFacts {
    pub kind: CredentialKind,
    pub owner_org: Option<OrgId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthWriteContext {
    pub platform_admin: bool,
    pub server_owner_org: Option<OrgId>,
    pub credential: Option<CredentialFacts>,
    /// The organization logs its users in through a SAML identity provider.
    pub login_idp_saml: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AuthInvalid {
    #[error("auth parameters contain the secret field `{0}`")]
    SecretField(String),
    #[error("true passthrough can only be configured by a platform admin")]
    PassthroughNeedsPlatformAdmin,
    #[error("this auth variant requires a credential")]
    CredentialRequired,
    #[error("this auth variant does not take a credential")]
    CredentialNotAllowed,
    #[error("credential kind `{0}` does not match the auth variant")]
    CredentialKindMismatch(&'static str),
    #[error("an organization server may only reference a credential of its own organization")]
    CredentialOrgMismatch,
    #[error("the default AWS credential chain is only available to global servers")]
    AwsDefaultChainNotAllowed,
    #[error("`{field}` must be an https URL without userinfo or fragment")]
    InvalidUrl { field: &'static str },
    #[error("`{field}` points at an internal address")]
    InternalUrl { field: &'static str },
    #[error("`{0}` must not be empty")]
    Empty(&'static str),
    #[error("auth parameters are malformed")]
    Malformed,
    #[error(
        "the JWT signer lifetime must be between 1 and {} seconds",
        JWT_SIGNER_MAX_TTL_SECS
    )]
    TtlOutOfRange,
    #[error(
        "a SAML login issues no refresh token, so `refresh_token` cannot be the subject source"
    )]
    RefreshTokenWithSamlLogin,
}

const SECRET_KEYS: [&str; 9] = [
    "client_secret",
    "private_key",
    "token",
    "password",
    "api_key",
    "secret",
    "access_token",
    "refresh_token",
    "registration_access_token",
];

/// Rejects any object key at any depth that names a secret.
pub fn reject_secret_keys(value: &Value) -> Result<(), AuthInvalid> {
    match value {
        Value::Object(map) => {
            for (key, inner) in map {
                if SECRET_KEYS.contains(&key.to_ascii_lowercase().as_str()) {
                    return Err(AuthInvalid::SecretField(key.clone()));
                }
                reject_secret_keys(inner)?;
            }
            Ok(())
        }
        Value::Array(items) => items.iter().try_for_each(reject_secret_keys),
        _ => Ok(()),
    }
}

pub fn validate_auth(auth: &UpstreamAuth, ctx: &AuthWriteContext) -> Result<(), AuthInvalid> {
    if matches!(auth, UpstreamAuth::TruePassthrough) && !ctx.platform_admin {
        return Err(AuthInvalid::PassthroughNeedsPlatformAdmin);
    }
    let serialized = serde_json::to_value(auth).map_err(|_| AuthInvalid::Empty("auth"))?;
    reject_secret_keys(&serialized)?;
    check_credential(auth, ctx)?;
    check_subject_source(auth, ctx)?;
    check_fields(auth)?;
    for (field, url) in auth.urls() {
        if url.scheme() != "https"
            || !url.username().is_empty()
            || url.password().is_some()
            || url.fragment().is_some()
        {
            return Err(AuthInvalid::InvalidUrl { field });
        }
        if ctx.server_owner_org.is_some() && is_internal_host_literal(url) {
            return Err(AuthInvalid::InternalUrl { field });
        }
    }
    Ok(())
}

fn check_credential(auth: &UpstreamAuth, ctx: &AuthWriteContext) -> Result<(), AuthInvalid> {
    let (allowed, required) = match auth.credential_rule() {
        CredentialRule::Forbidden => (&[][..], false),
        CredentialRule::Optional(kinds) => (kinds, false),
        CredentialRule::Required(kinds) => (kinds, true),
    };
    let Some(credential) = ctx.credential else {
        if required {
            return Err(AuthInvalid::CredentialRequired);
        }
        let default_chain = matches!(auth, UpstreamAuth::AwsSigv4 { .. });
        if default_chain && ctx.server_owner_org.is_some() {
            return Err(AuthInvalid::AwsDefaultChainNotAllowed);
        }
        return Ok(());
    };
    if allowed.is_empty() {
        return Err(AuthInvalid::CredentialNotAllowed);
    }
    if !allowed.contains(&credential.kind) {
        return Err(AuthInvalid::CredentialKindMismatch(credential.kind.name()));
    }
    match (ctx.server_owner_org, credential.owner_org) {
        (Some(server_org), Some(credential_org)) if server_org == credential_org => Ok(()),
        (None, None) => Ok(()),
        _ => Err(AuthInvalid::CredentialOrgMismatch),
    }
}

fn check_subject_source(auth: &UpstreamAuth, ctx: &AuthWriteContext) -> Result<(), AuthInvalid> {
    match auth {
        UpstreamAuth::Oauth2IdJag {
            subject_source: SubjectSource::RefreshToken,
            ..
        } if ctx.login_idp_saml => Err(AuthInvalid::RefreshTokenWithSamlLogin),
        _ => Ok(()),
    }
}

fn check_fields(auth: &UpstreamAuth) -> Result<(), AuthInvalid> {
    match auth {
        UpstreamAuth::AwsSigv4 {
            region, service, ..
        } => {
            if region.is_empty() {
                return Err(AuthInvalid::Empty("region"));
            }
            if service.is_empty() {
                return Err(AuthInvalid::Empty("service"));
            }
            Ok(())
        }
        UpstreamAuth::Static {
            header_name: Some(name),
            ..
        } if name.is_empty() => Err(AuthInvalid::Empty("header_name")),
        UpstreamAuth::JwtSigner {
            issuer,
            audience,
            ttl_secs,
        } => {
            if issuer.trim().is_empty() {
                return Err(AuthInvalid::Empty("issuer"));
            }
            if audience.trim().is_empty() {
                return Err(AuthInvalid::Empty("audience"));
            }
            if !(1..=JWT_SIGNER_MAX_TTL_SECS).contains(ttl_secs) {
                return Err(AuthInvalid::TtlOutOfRange);
            }
            Ok(())
        }
        _ => Ok(()),
    }
}
