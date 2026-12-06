//! Credential kinds, payload structure validation, scope rules (design §7.3.5, §8.13).

use std::{collections::BTreeMap, str::FromStr};

use litellm_util::jws::MIN_RSA_BITS;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use url::Url;

use crate::{
    UnknownVariant,
    ids::{CredentialId, UserId},
    net::is_internal_host_literal,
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
    OauthPrivateKey,
}

impl CredentialKind {
    pub const ALL: [CredentialKind; 17] = [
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
        Self::OauthPrivateKey,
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
            Self::OauthPrivateKey => "oauth_private_key",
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

/// The Azure cloud whose Entra ID authority a service principal's secret is sent to. Closed list:
/// any other value is refused when the payload is parsed, and nothing outside the payload (no
/// environment variable) can change it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AzureCloud {
    /// Azure public cloud, `login.microsoftonline.com`.
    #[default]
    Public,
    /// Azure Government, `login.microsoftonline.us`.
    UsGovernment,
    /// Azure operated by 21Vianet, `login.chinacloudapi.cn`.
    China,
}

impl AzureCloud {
    pub fn name(self) -> &'static str {
        match self {
            Self::Public => "public",
            Self::UsGovernment => "us_government",
            Self::China => "china",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AzureClientSecretPayload {
    pub tenant_id: String,
    pub client_id: String,
    pub client_secret: SecretField,
    /// The cloud of the tenant; a payload that names none is the public cloud.
    #[serde(default)]
    pub cloud: AzureCloud,
}

/// The settings of a personal provider connection (`per_user_oauth`, [用户裁定 2026-12-04：ruling
/// 28]): each user's own token is kept with the connection, never in the credential. The
/// deployment-level device credential that held a platform refresh token is removed
/// ([用户裁定 2026-12-05：ruling 47]).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OauthDevicePayload {
    pub client_id: String,
    pub token_endpoint: Url,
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
    pub token_file: String,
    pub federation_rule_id: Option<String>,
    pub organization_id: Option<String>,
    pub workspace_id: Option<String>,
    pub identity_provider_id: Option<String>,
    pub service_account_id: Option<String>,
}

impl WorkloadIdentityPayload {
    fn validate(&self) -> Result<(), CredentialError> {
        type Field<'a> = (&'static str, &'a Option<String>);
        let invalid = |field, reason| CredentialError::InvalidWorkloadIdentity { field, reason };
        if !std::path::Path::new(&self.token_file).is_absolute() {
            return Err(invalid("token_file", "must be an absolute path"));
        }
        let (required, foreign): (Vec<Field>, Vec<Field>) = match self.provider {
            WorkloadProvider::Anthropic => (
                vec![
                    ("federation_rule_id", &self.federation_rule_id),
                    ("organization_id", &self.organization_id),
                    ("service_account_id", &self.service_account_id),
                ],
                vec![("identity_provider_id", &self.identity_provider_id)],
            ),
            WorkloadProvider::Openai => (
                vec![
                    ("identity_provider_id", &self.identity_provider_id),
                    ("service_account_id", &self.service_account_id),
                ],
                vec![
                    ("federation_rule_id", &self.federation_rule_id),
                    ("organization_id", &self.organization_id),
                    ("workspace_id", &self.workspace_id),
                ],
            ),
        };
        if let Some((field, _)) = required
            .iter()
            .find(|(_, v)| v.as_ref().is_none_or(|v| v.trim().is_empty()))
        {
            return Err(invalid(field, "is required for this provider"));
        }
        if let Some((field, _)) = foreign.iter().find(|(_, v)| v.is_some()) {
            return Err(invalid(field, "does not apply to this provider"));
        }
        Ok(())
    }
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

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OauthPrivateKeyPayload {
    pub private_key_pem: SecretField,
    pub key_id: Option<String>,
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
    OauthPrivateKey(OauthPrivateKeyPayload),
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
    #[error("secret://file/ references are allowed only in the bootstrap configuration")]
    HostFileReferenceNotAllowed,
    #[error("host identity credentials are not allowed in an organization credential")]
    HostIdentityNotAllowed,
    #[error("workload identity credentials are not allowed in an organization credential")]
    WorkloadIdentityNotAllowed,
    #[error("`{field}` URL must not carry userinfo, query or fragment")]
    UrlHasCredentials { field: &'static str },
    #[error("`{field}` points at an internal address")]
    InternalAddress { field: &'static str },
    #[error("invalid SAML SP keypair: {reason}")]
    InvalidKeypair { reason: &'static str },
    #[error(
        "a gdch service account file with `ca_cert_path` is not supported, only public CAs are trusted"
    )]
    GdchCustomCa,
    #[error("invalid workload identity: `{field}` {reason}")]
    InvalidWorkloadIdentity {
        field: &'static str,
        reason: &'static str,
    },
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

fn declares_ca_cert_path(service_account_json: &str) -> bool {
    serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(service_account_json)
        .is_ok_and(|file| file.get("ca_cert_path").is_some_and(|path| !path.is_null()))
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
            let p: GdchServiceAccountPayload = from_json(json)?;
            if let SecretField::Inline(file) = &p.service_account_json
                && declares_ca_cert_path(file.expose())
            {
                return Err(CredentialError::GdchCustomCa);
            }
            CredentialPayload::GdchServiceAccount(p)
        }
        CredentialKind::WorkloadIdentity => {
            let p: WorkloadIdentityPayload = from_json(json)?;
            p.validate()?;
            CredentialPayload::WorkloadIdentity(p)
        }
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
        CredentialKind::SamlSpKeypair => {
            let p: SamlSpKeypairPayload = from_json(json)?;
            match &p.private_key_pem {
                SecretField::Inline(key) => {
                    validate_keypair_pem(key.expose(), &p.certificate_chain_pem)?;
                }
                SecretField::Reference(_) => {
                    validate_certificate_chain_pem(&p.certificate_chain_pem)?
                }
            }
            CredentialPayload::SamlSpKeypair(p)
        }
        CredentialKind::OauthPrivateKey => CredentialPayload::OauthPrivateKey(from_json(json)?),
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
            Self::OauthDevice(_) | Self::WorkloadIdentity(_) => Vec::new(),
            Self::OauthClientCredentials(p) => vec![&p.client_secret],
            Self::IbmIam(p) => vec![&p.api_key],
            Self::OciApiKey(p) => vec![&p.private_key_pem],
            Self::GdchServiceAccount(p) => vec![&p.service_account_json],
            Self::IntegrationSecret(p) => p.values.values().collect(),
            Self::TlsClient(p) => vec![&p.private_key_pem],
            Self::DatabricksOauth(p) => vec![&p.client_secret],
            Self::IdentitySecret(p) => vec![&p.secret],
            Self::SamlSpKeypair(p) => vec![&p.private_key_pem],
            Self::OauthPrivateKey(p) => vec![&p.private_key_pem],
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
/// No credential of any scope may reference a file of the gateway host (`secret://file/`): a
/// credential comes from the admin API or the seed import, never from the bootstrap configuration.
pub fn validate_scope(
    p: &CredentialPayload,
    scope: &ConfigScope,
    owner_user: Option<UserId>,
) -> Result<(), CredentialError> {
    if p.secret_fields()
        .into_iter()
        .any(|field| matches!(field, SecretField::Reference(reference) if reference.is_host_file()))
    {
        return Err(CredentialError::HostFileReferenceNotAllowed);
    }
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
                if is_internal_host_literal(url) {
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

const CERTIFICATE_END: &str = "-----END CERTIFICATE-----";
const OID_RSA: &str = "1.2.840.113549.1.1.1";
const OID_EC: &str = "1.2.840.10045.2.1";
const OID_P256: &str = "1.2.840.10045.3.1.7";
const OID_P384: &str = "1.3.132.0.34";

fn bad_keypair(reason: &'static str) -> CredentialError {
    CredentialError::InvalidKeypair { reason }
}

/// Structure check of an SP keypair (§8.21.4, D34): `private_key_pem` is a PKCS#8 `PRIVATE KEY`
/// of RSA with at least 2048 bits or of EC on P-256 or P-384, and `certificate_chain_pem` holds
/// at least one well-formed `CERTIFICATE`. A `secret://` key cannot be inspected at write time, so
/// whoever resolves it must call this on the resolved value. Errors never carry key material.
pub fn validate_keypair_pem(
    private_key_pem: &str,
    certificate_chain_pem: &str,
) -> Result<(), CredentialError> {
    validate_private_key_pem(private_key_pem)?;
    validate_certificate_chain_pem(certificate_chain_pem)
}

/// [`validate_keypair_pem`] for a signer that can only use RSA: an EC key is refused with `rsa_required`.
pub fn validate_rsa_keypair_pem(
    private_key_pem: &str,
    certificate_chain_pem: &str,
) -> Result<(), CredentialError> {
    validate_keypair_pem(private_key_pem, certificate_chain_pem)?;
    let (_, der) = pem_rfc7468::decode_vec(private_key_pem.trim().as_bytes())
        .map_err(|_| bad_keypair("not_pem"))?;
    let der = zeroize::Zeroizing::new(der);
    let info = pkcs8::PrivateKeyInfo::try_from(der.as_slice())
        .map_err(|_| bad_keypair("not_a_private_key"))?;
    if info.algorithm.oid.to_string() == OID_RSA {
        Ok(())
    } else {
        Err(bad_keypair("rsa_required"))
    }
}

fn validate_private_key_pem(pem: &str) -> Result<(), CredentialError> {
    let (label, der) =
        pem_rfc7468::decode_vec(pem.trim().as_bytes()).map_err(|_| bad_keypair("not_pem"))?;
    let der = zeroize::Zeroizing::new(der);
    if label != "PRIVATE KEY" {
        return Err(bad_keypair("not_a_private_key"));
    }
    let info = pkcs8::PrivateKeyInfo::try_from(der.as_slice())
        .map_err(|_| bad_keypair("not_a_private_key"))?;
    match info.algorithm.oid.to_string().as_str() {
        OID_RSA => {
            let rsa = pkcs1::RsaPrivateKey::try_from(info.private_key)
                .map_err(|_| bad_keypair("not_a_private_key"))?;
            if modulus_bits(rsa.modulus.as_bytes()) < MIN_RSA_BITS {
                return Err(bad_keypair("rsa_too_small"));
            }
            Ok(())
        }
        OID_EC => {
            let curve = info
                .algorithm
                .parameters_oid()
                .map_err(|_| bad_keypair("curve_not_allowed"))?;
            match curve.to_string().as_str() {
                OID_P256 | OID_P384 => Ok(()),
                _ => Err(bad_keypair("curve_not_allowed")),
            }
        }
        _ => Err(bad_keypair("unsupported_algorithm")),
    }
}

/// The significant bits of a big-endian integer.
fn modulus_bits(bytes: &[u8]) -> usize {
    let significant: Vec<u8> = bytes.iter().copied().skip_while(|b| *b == 0).collect();
    match significant.first() {
        Some(first) => significant.len() * 8 - first.leading_zeros() as usize,
        None => 0,
    }
}

fn validate_certificate_chain_pem(chain: &str) -> Result<(), CredentialError> {
    let mut blocks = 0_usize;
    let mut rest = chain.trim();
    while let Some(end) = rest.find(CERTIFICATE_END) {
        let (block, tail) = rest.split_at(end + CERTIFICATE_END.len());
        let (label, der) = pem_rfc7468::decode_vec(block.trim().as_bytes())
            .map_err(|_| bad_keypair("bad_certificate"))?;
        // A certificate is a DER SEQUENCE.
        if label != "CERTIFICATE" || der.first() != Some(&0x30) {
            return Err(bad_keypair("bad_certificate"));
        }
        blocks += 1;
        rest = tail.trim_start();
    }
    if blocks == 0 || !rest.is_empty() {
        return Err(bad_keypair(if blocks == 0 {
            "empty_chain"
        } else {
            "bad_certificate"
        }));
    }
    Ok(())
}
