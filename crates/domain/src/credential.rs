//! Credential kinds, payload structure validation, scope rules (design §7.3.5, §8.13).

use std::{collections::BTreeMap, net::IpAddr, str::FromStr};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use url::{Host, Url};

use crate::{
    UnknownVariant,
    ids::{CredentialId, UserId},
    net::is_internal_ip,
    scope::ConfigScope,
    secret_ref::SecretField,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CredentialKind {
    ApiKey,
    Aws,
    GcpServiceAccount,
    AzureClientSecret,
    AzureApiKey,
    OauthDevice,
    OauthClientCredentials,
    IbmIam,
    OciApiKey,
    GdchServiceAccount,
    WorkloadIdentity,
    IntegrationSecret,
    TlsClient,
    DatabricksOauth,
    IdentitySecret,
    SamlSpKeypair,
}

impl CredentialKind {
    pub const ALL: [CredentialKind; 16] = [
        Self::ApiKey,
        Self::Aws,
        Self::GcpServiceAccount,
        Self::AzureClientSecret,
        Self::AzureApiKey,
        Self::OauthDevice,
        Self::OauthClientCredentials,
        Self::IbmIam,
        Self::OciApiKey,
        Self::GdchServiceAccount,
        Self::WorkloadIdentity,
        Self::IntegrationSecret,
        Self::TlsClient,
        Self::DatabricksOauth,
        Self::IdentitySecret,
        Self::SamlSpKeypair,
    ];

    pub fn name(&self) -> &'static str {
        match self {
            Self::ApiKey => "api_key",
            Self::Aws => "aws",
            Self::GcpServiceAccount => "gcp_service_account",
            Self::AzureClientSecret => "azure_client_secret",
            Self::AzureApiKey => "azure_api_key",
            Self::OauthDevice => "oauth_device",
            Self::OauthClientCredentials => "oauth_client_credentials",
            Self::IbmIam => "ibm_iam",
            Self::OciApiKey => "oci_api_key",
            Self::GdchServiceAccount => "gdch_service_account",
            Self::WorkloadIdentity => "workload_identity",
            Self::IntegrationSecret => "integration_secret",
            Self::TlsClient => "tls_client",
            Self::DatabricksOauth => "databricks_oauth",
            Self::IdentitySecret => "identity_secret",
            Self::SamlSpKeypair => "saml_sp_keypair",
        }
    }
}

impl FromStr for CredentialKind {
    type Err = UnknownVariant;

    fn from_str(s: &str) -> Result<CredentialKind, UnknownVariant> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.name() == s)
            .ok_or_else(|| UnknownVariant(s.to_owned()))
    }
}

impl Serialize for CredentialKind {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.name())
    }
}

impl<'de> Deserialize<'de> for CredentialKind {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<CredentialKind, D::Error> {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WorkloadProvider {
    Anthropic,
    Openai,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApiKeyPayload {
    pub api_key: SecretField,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AwsPayload {
    pub access_key_id: Option<String>,
    pub secret_access_key: Option<SecretField>,
    pub session_token: Option<SecretField>,
    pub role_arn: Option<String>,
    pub external_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GcpServiceAccountPayload {
    pub service_account_json: Option<SecretField>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AzureClientSecretPayload {
    pub tenant_id: String,
    pub client_id: String,
    pub client_secret: SecretField,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OauthDevicePayload {
    pub client_id: String,
    pub token_endpoint: Url,
    pub refresh_token: SecretField,
    pub scopes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OauthClientCredentialsPayload {
    pub token_endpoint: Url,
    pub client_id: String,
    pub client_secret: SecretField,
    pub scope: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IbmIamPayload {
    pub api_key: SecretField,
    pub iam_endpoint: Option<Url>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OciApiKeyPayload {
    pub tenancy_ocid: String,
    pub user_ocid: String,
    pub fingerprint: String,
    pub private_key_pem: SecretField,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GdchServiceAccountPayload {
    pub service_account_json: SecretField,
    pub audience: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkloadIdentityPayload {
    pub provider: WorkloadProvider,
    pub audience: String,
    pub token_file: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntegrationSecretPayload {
    pub values: BTreeMap<String, SecretField>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TlsClientPayload {
    pub certificate_pem: String,
    pub private_key_pem: SecretField,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatabricksOauthPayload {
    pub host: Url,
    pub client_id: String,
    pub client_secret: SecretField,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IdentitySecretPayload {
    pub secret: SecretField,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SamlSpKeypairPayload {
    pub private_key_pem: SecretField,
    pub certificate_chain_pem: String,
}

/// Decrypted credential content; one variant per [`CredentialKind`]. Deserialize-only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CredentialPayload {
    ApiKey(ApiKeyPayload),
    Aws(AwsPayload),
    GcpServiceAccount(GcpServiceAccountPayload),
    AzureClientSecret(AzureClientSecretPayload),
    AzureApiKey(ApiKeyPayload),
    OauthDevice(OauthDevicePayload),
    OauthClientCredentials(OauthClientCredentialsPayload),
    IbmIam(IbmIamPayload),
    OciApiKey(OciApiKeyPayload),
    GdchServiceAccount(GdchServiceAccountPayload),
    WorkloadIdentity(WorkloadIdentityPayload),
    IntegrationSecret(IntegrationSecretPayload),
    TlsClient(TlsClientPayload),
    DatabricksOauth(DatabricksOauthPayload),
    IdentitySecret(IdentitySecretPayload),
    SamlSpKeypair(SamlSpKeypairPayload),
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CredentialError {
    #[error("invalid credential payload JSON: {0}")]
    Json(String),
    #[error("aws access_key_id and secret_access_key must be set together")]
    AwsKeyPair,
    #[error("integration_secret values must not be empty")]
    EmptyValues,
    #[error("`{field}` must be an https URL")]
    NonHttpsUrl { field: &'static str },
    #[error("external secret references are not allowed in an organization credential")]
    ExternalReferenceNotAllowed,
    #[error("host identity credentials are not allowed in an organization credential")]
    HostIdentityNotAllowed,
    #[error("workload identity credentials are not allowed in an organization credential")]
    WorkloadIdentityNotAllowed,
    #[error("`{field}` URL must not carry userinfo, query or fragment")]
    UrlHasCredentials { field: &'static str },
    #[error("`{field}` points at an internal address")]
    InternalAddress { field: &'static str },
    #[error("owner_user requires an organization scope")]
    OwnerUserRequiresOrg,
    #[error("an integration credential needs at least one allowed origin")]
    OriginsRequired,
    #[error("allowed origins must be https origins or host suffixes")]
    InvalidOrigin,
}

fn from_json<T: serde::de::DeserializeOwned>(json: &[u8]) -> Result<T, CredentialError> {
    // serde_json messages can quote the offending value, which may be a secret.
    serde_json::from_slice(json).map_err(|e| {
        CredentialError::Json(format!(
            "{:?} at line {} column {}",
            e.classify(),
            e.line(),
            e.column()
        ))
    })
}

/// https only, and no userinfo, query or fragment: those parts could carry secrets that would
/// then surface in `Debug` output and logs.
fn require_https(url: &Url, field: &'static str) -> Result<(), CredentialError> {
    if url.scheme() != "https" {
        return Err(CredentialError::NonHttpsUrl { field });
    }
    if !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(CredentialError::UrlHasCredentials { field });
    }
    Ok(())
}

/// `localhost` and `*.localhost` always resolve to loopback (RFC 6761).
fn is_localhost_name(name: &str) -> bool {
    let name = name.trim_end_matches('.').to_ascii_lowercase();
    name == "localhost" || name.ends_with(".localhost")
}

/// The origins a credential of `kind` may be sent to. An integration secret must name at least
/// one, each an https origin or a host suffix, because it is the only thing that stops a tenant
/// from pointing its destination at a host it does not control.
pub fn validate_allowed_origins(
    kind: CredentialKind,
    origins: &[String],
) -> Result<(), CredentialError> {
    let integration = kind == CredentialKind::IntegrationSecret;
    if integration && origins.is_empty() {
        return Err(CredentialError::OriginsRequired);
    }
    let valid = origins.iter().all(|entry| {
        crate::router::policy::is_origin_entry(entry)
            && (!integration || entry.starts_with('.') || entry.starts_with("https://"))
    });
    if valid {
        Ok(())
    } else {
        Err(CredentialError::InvalidOrigin)
    }
}

/// Parses `json` as the payload of `kind` and checks its structure (https URLs, AWS key pair,
/// non-empty integration values). Unknown fields are rejected.
pub fn parse_payload(
    kind: CredentialKind,
    json: &[u8],
) -> Result<CredentialPayload, CredentialError> {
    let payload = match kind {
        CredentialKind::ApiKey => CredentialPayload::ApiKey(from_json(json)?),
        CredentialKind::Aws => {
            let p: AwsPayload = from_json(json)?;
            if p.access_key_id.is_some() != p.secret_access_key.is_some() {
                return Err(CredentialError::AwsKeyPair);
            }
            CredentialPayload::Aws(p)
        }
        CredentialKind::GcpServiceAccount => CredentialPayload::GcpServiceAccount(from_json(json)?),
        CredentialKind::AzureClientSecret => CredentialPayload::AzureClientSecret(from_json(json)?),
        CredentialKind::AzureApiKey => CredentialPayload::AzureApiKey(from_json(json)?),
        CredentialKind::OauthDevice => {
            let p: OauthDevicePayload = from_json(json)?;
            require_https(&p.token_endpoint, "token_endpoint")?;
            CredentialPayload::OauthDevice(p)
        }
        CredentialKind::OauthClientCredentials => {
            let p: OauthClientCredentialsPayload = from_json(json)?;
            require_https(&p.token_endpoint, "token_endpoint")?;
            CredentialPayload::OauthClientCredentials(p)
        }
        CredentialKind::IbmIam => {
            let p: IbmIamPayload = from_json(json)?;
            if let Some(endpoint) = &p.iam_endpoint {
                require_https(endpoint, "iam_endpoint")?;
            }
            CredentialPayload::IbmIam(p)
        }
        CredentialKind::OciApiKey => CredentialPayload::OciApiKey(from_json(json)?),
        CredentialKind::GdchServiceAccount => {
            CredentialPayload::GdchServiceAccount(from_json(json)?)
        }
        CredentialKind::WorkloadIdentity => CredentialPayload::WorkloadIdentity(from_json(json)?),
        CredentialKind::IntegrationSecret => {
            let p: IntegrationSecretPayload = from_json(json)?;
            if p.values.is_empty() {
                return Err(CredentialError::EmptyValues);
            }
            CredentialPayload::IntegrationSecret(p)
        }
        CredentialKind::TlsClient => CredentialPayload::TlsClient(from_json(json)?),
        CredentialKind::DatabricksOauth => {
            let p: DatabricksOauthPayload = from_json(json)?;
            require_https(&p.host, "host")?;
            CredentialPayload::DatabricksOauth(p)
        }
        CredentialKind::IdentitySecret => CredentialPayload::IdentitySecret(from_json(json)?),
        CredentialKind::SamlSpKeypair => CredentialPayload::SamlSpKeypair(from_json(json)?),
    };
    Ok(payload)
}

impl CredentialPayload {
    fn secret_fields(&self) -> Vec<&SecretField> {
        match self {
            Self::ApiKey(p) | Self::AzureApiKey(p) => vec![&p.api_key],
            Self::Aws(p) => p
                .secret_access_key
                .iter()
                .chain(p.session_token.iter())
                .collect(),
            Self::GcpServiceAccount(p) => p.service_account_json.iter().collect(),
            Self::AzureClientSecret(p) => vec![&p.client_secret],
            Self::OauthDevice(p) => vec![&p.refresh_token],
            Self::OauthClientCredentials(p) => vec![&p.client_secret],
            Self::IbmIam(p) => vec![&p.api_key],
            Self::OciApiKey(p) => vec![&p.private_key_pem],
            Self::GdchServiceAccount(p) => vec![&p.service_account_json],
            Self::WorkloadIdentity(_) => Vec::new(),
            Self::IntegrationSecret(p) => p.values.values().collect(),
            Self::TlsClient(p) => vec![&p.private_key_pem],
            Self::DatabricksOauth(p) => vec![&p.client_secret],
            Self::IdentitySecret(p) => vec![&p.secret],
            Self::SamlSpKeypair(p) => vec![&p.private_key_pem],
        }
    }

    fn urls(&self) -> Vec<(&'static str, &Url)> {
        match self {
            Self::OauthDevice(p) => vec![("token_endpoint", &p.token_endpoint)],
            Self::OauthClientCredentials(p) => vec![("token_endpoint", &p.token_endpoint)],
            Self::IbmIam(p) => p.iam_endpoint.iter().map(|u| ("iam_endpoint", u)).collect(),
            Self::DatabricksOauth(p) => vec![("host", &p.host)],
            _ => Vec::new(),
        }
    }

    /// Host identity: the credential carries no secret and relies on the gateway host's
    /// ambient identity (AWS default chain / assume-role, GCP ADC).
    fn uses_host_identity(&self) -> bool {
        match self {
            Self::Aws(p) => p.access_key_id.is_none() || p.secret_access_key.is_none(),
            Self::GcpServiceAccount(p) => p.service_account_json.is_none(),
            _ => false,
        }
    }
}

/// Organization credentials must be self-contained: no external references, no host identity,
/// no workload identity. `owner_user` only makes sense inside an organization.
pub fn validate_scope(
    p: &CredentialPayload,
    scope: &ConfigScope,
    owner_user: Option<UserId>,
) -> Result<(), CredentialError> {
    match scope {
        ConfigScope::Global if owner_user.is_some() => Err(CredentialError::OwnerUserRequiresOrg),
        ConfigScope::Global => Ok(()),
        ConfigScope::Org(_) => {
            if p.uses_host_identity() {
                return Err(CredentialError::HostIdentityNotAllowed);
            }
            if p.secret_fields()
                .into_iter()
                .any(|f| matches!(f, SecretField::Reference(_)))
            {
                return Err(CredentialError::ExternalReferenceNotAllowed);
            }
            // Neither check above applies to a workload identity (no secret, no host identity).
            if matches!(p, CredentialPayload::WorkloadIdentity(_)) {
                return Err(CredentialError::WorkloadIdentityNotAllowed);
            }
            for (field, url) in p.urls() {
                // Every payload URL is https, so it has a host. Names other than `localhost` are
                // not resolved here; connect-time policy enforces them.
                let internal = url.host().is_some_and(|host| match host {
                    Host::Ipv4(ip) => is_internal_ip(IpAddr::V4(ip)),
                    Host::Ipv6(ip) => is_internal_ip(IpAddr::V6(ip)),
                    Host::Domain(name) => is_localhost_name(name),
                });
                if internal {
                    return Err(CredentialError::InternalAddress { field });
                }
            }
            Ok(())
        }
    }
}

/// Associated data binding an encrypted credential record to its id.
pub fn credential_aad(id: CredentialId) -> Vec<u8> {
    format!("credential:{id}").into_bytes()
}
