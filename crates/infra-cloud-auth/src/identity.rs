//! Cloud identities of stored credentials, built once and shared across calls.
//!
//! One identity keeps its own token cache (assumed-role credentials, Azure AD tokens), so a
//! credential must map to the same instance on every call. The instance is keyed by a digest of
//! everything that defines it, so a changed secret, role or tenant never reuses a stale one.

use std::sync::Arc;
use std::time::Duration;

use litellm_util::secret::SecretValue;
use moka::sync::Cache;
use sha2::{Digest, Sha256};
use url::Url;

use crate::CloudAuthError;
use crate::aws::{AwsAuth, AwsAuthConfig};
use crate::azure::{AzureAuth, AzureCloud};
use crate::client_credentials::{ClientCredentialsAuth, DatabricksM2mAuth, GigaChatAuth};
use crate::gcp::GcpAuth;
use crate::gdch::GdchAuth;
use crate::ibm_iam::IbmIamAuth;
use crate::oci::OciAuth;
use crate::token_http::TokenEgress;
use crate::workload_identity::{FederationTarget, WorkloadIdentityAuth};

const CAPACITY: u64 = 1024;
const IDLE: Duration = Duration::from_secs(3600);
const NO_OWN_AWS_IDENTITY: &str = "an organization's aws credential carries no keys of its own";

/// The AWS, Azure, GCP, GDCH, Databricks and workload identity federation identities of the
/// stored credentials in use.
#[derive(Clone)]
pub struct CloudIdentities {
    aws: Cache<[u8; 32], Arc<AwsAuth>>,
    azure: Cache<[u8; 32], Arc<AzureAuth>>,
    gcp: Cache<[u8; 32], Arc<GcpAuth>>,
    gdch: Cache<[u8; 32], Arc<GdchAuth>>,
    databricks: Cache<[u8; 32], Arc<DatabricksM2mAuth>>,
    client_credentials: Cache<[u8; 32], Arc<ClientCredentialsAuth>>,
    oci: Cache<[u8; 32], Arc<OciAuth>>,
    ibm_iam: Cache<[u8; 32], Arc<IbmIamAuth>>,
    gigachat: Cache<[u8; 32], Arc<GigaChatAuth>>,
    workload_identity: Cache<[u8; 32], Arc<WorkloadIdentityAuth>>,
}

impl Default for CloudIdentities {
    fn default() -> Self {
        Self::new()
    }
}

fn cache<V: Clone + Send + Sync + 'static>() -> Cache<[u8; 32], V> {
    Cache::builder()
        .max_capacity(CAPACITY)
        .time_to_idle(IDLE)
        .build()
}

fn digest(parts: &[&str]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(part.len().to_be_bytes());
        hasher.update(part.as_bytes());
    }
    hasher.finalize().into()
}

fn aws_key(config: &AwsAuthConfig) -> [u8; 32] {
    let (keys, access_key, secret, token) = match &config.static_keys {
        Some((access_key, secret, token)) => (
            "keys",
            access_key.as_str(),
            secret.expose(),
            token.as_ref().map_or("", SecretValue::expose),
        ),
        None => ("host", "", "", ""),
    };
    let (role, role_arn) = match &config.role_arn {
        Some(arn) => ("role", arn.as_str()),
        None => ("norole", ""),
    };
    digest(&[
        keys,
        &config.region,
        access_key,
        secret,
        token,
        role,
        role_arn,
        config.external_id.as_deref().unwrap_or(""),
    ])
}

impl CloudIdentities {
    pub fn new() -> Self {
        Self {
            aws: cache(),
            azure: cache(),
            gcp: cache(),
            gdch: cache(),
            databricks: cache(),
            client_credentials: cache(),
            oci: cache(),
            ibm_iam: cache(),
            gigachat: cache(),
            workload_identity: cache(),
        }
    }

    /// The identity of a service account key (its JSON) for `scopes`. Only the key the
    /// caller holds is used, never application default credentials.
    pub fn gcp_service_account(
        &self,
        json: &SecretValue,
        scopes: &[&str],
    ) -> Result<Arc<GcpAuth>, CloudAuthError> {
        let key = digest(&[json.expose(), &scopes.join(" ")]);
        self.gcp
            .try_get_with(key, || {
                GcpAuth::from_service_account_json(json, scopes).map(Arc::new)
            })
            .map_err(|error| (*error).clone())
    }

    /// The AWS identity of `config`. An organization's credential must carry its own access
    /// keys: without them the identity would be the host's, which a tenant never borrows.
    pub fn aws(
        &self,
        org_owned: bool,
        config: AwsAuthConfig,
    ) -> Result<Arc<AwsAuth>, CloudAuthError> {
        if org_owned && config.static_keys.is_none() {
            tracing::error!("an organization's aws credential has no keys of its own");
            return Err(CloudAuthError::Credentials(NO_OWN_AWS_IDENTITY.to_owned()));
        }
        let key = aws_key(&config);
        self.aws
            .try_get_with(key, || AwsAuth::new(config).map(Arc::new))
            .map_err(|error| (*error).clone())
    }

    /// The service principal `client_id` of `tenant` in `cloud` with its client secret.
    pub fn azure_client_secret(
        &self,
        tenant: &str,
        client_id: &str,
        secret: &SecretValue,
        cloud: AzureCloud,
    ) -> Result<Arc<AzureAuth>, CloudAuthError> {
        let key = digest(&[cloud.name(), tenant, client_id, secret.expose()]);
        self.azure
            .try_get_with(key, || {
                AzureAuth::client_secret(tenant, client_id, secret, cloud).map(Arc::new)
            })
            .map_err(|error| (*error).clone())
    }

    /// The GDCH service account bound to `audience`.
    pub fn gdch(
        &self,
        egress: &TokenEgress,
        service_account_json: &SecretValue,
        audience: &str,
    ) -> Result<Arc<GdchAuth>, CloudAuthError> {
        let key = digest(&[service_account_json.expose(), audience]);
        self.gdch
            .try_get_with(key, || {
                GdchAuth::new(egress.clone(), service_account_json, audience.to_owned())
                    .map(Arc::new)
            })
            .map_err(|error| (*error).clone())
    }

    /// The Databricks service principal `client_id` of the workspace `host`.
    pub fn databricks_m2m(
        &self,
        egress: &TokenEgress,
        host: &Url,
        client_id: &str,
        client_secret: &SecretValue,
    ) -> Result<Arc<DatabricksM2mAuth>, CloudAuthError> {
        let key = digest(&[host.as_str(), client_id, client_secret.expose()]);
        self.databricks
            .try_get_with(key, || {
                DatabricksM2mAuth::new(
                    egress.clone(),
                    host,
                    client_id.to_owned(),
                    client_secret.clone(),
                )
                .map(Arc::new)
            })
            .map_err(|error| (*error).clone())
    }

    /// The OCI API key signer of `tenancy`, `user` and `fingerprint`.
    pub fn oci(
        &self,
        tenancy: &str,
        user: &str,
        fingerprint: &str,
        private_key: &SecretValue,
    ) -> Result<Arc<OciAuth>, CloudAuthError> {
        let key = digest(&[tenancy, user, fingerprint, private_key.expose()]);
        self.oci
            .try_get_with(key, || {
                OciAuth::new(tenancy, user, fingerprint, private_key).map(Arc::new)
            })
            .map_err(|error| (*error).clone())
    }

    /// The IBM IAM identity of `api_key`.
    pub fn ibm_iam(&self, egress: &TokenEgress, api_key: &SecretValue) -> Arc<IbmIamAuth> {
        self.ibm_iam.get_with(digest(&[api_key.expose()]), || {
            Arc::new(IbmIamAuth::new(egress.clone(), api_key.clone()))
        })
    }

    /// The GigaChat client `client_id` of `endpoint`. `egress` carries the trust roots the endpoint is
    /// verified against, `ca_pem` is their source and keeps identities of different roots apart.
    pub fn gigachat(
        &self,
        egress: &TokenEgress,
        endpoint: &Url,
        client_id: &str,
        client_secret: &SecretValue,
        scope: Option<&str>,
        ca_pem: Option<&str>,
    ) -> Result<Arc<GigaChatAuth>, CloudAuthError> {
        let key = digest(&[
            endpoint.as_str(),
            client_id,
            client_secret.expose(),
            scope.unwrap_or(""),
            ca_pem.unwrap_or(""),
        ]);
        self.gigachat
            .try_get_with(key, || {
                GigaChatAuth::new(
                    egress.clone(),
                    endpoint.clone(),
                    client_id.to_owned(),
                    client_secret.clone(),
                    scope.map(str::to_owned),
                )
                .map(Arc::new)
            })
            .map_err(|error| (*error).clone())
    }

    /// The OAuth client `client_id` of `endpoint`.
    pub fn client_credentials(
        &self,
        egress: &TokenEgress,
        endpoint: &Url,
        client_id: &str,
        client_secret: &SecretValue,
        scope: Option<&str>,
    ) -> Result<Arc<ClientCredentialsAuth>, CloudAuthError> {
        let key = digest(&[
            endpoint.as_str(),
            client_id,
            client_secret.expose(),
            scope.unwrap_or(""),
        ]);
        self.client_credentials
            .try_get_with(key, || {
                ClientCredentialsAuth::new(
                    egress.clone(),
                    endpoint.clone(),
                    client_id.to_owned(),
                    client_secret.clone(),
                    scope.map(str::to_owned),
                )
                .map(Arc::new)
            })
            .map_err(|error| (*error).clone())
    }

    /// The workload identity federation of `target` whose identity JWT is read from
    /// `token_file`. The JWT is the gateway host's own identity: the caller serves it to
    /// gateway-wide credentials only.
    pub fn workload_identity(
        &self,
        egress: &TokenEgress,
        target: FederationTarget,
        token_file: &std::path::Path,
    ) -> Result<Arc<WorkloadIdentityAuth>, CloudAuthError> {
        let file = token_file.to_string_lossy();
        let key = match &target {
            FederationTarget::Anthropic {
                federation_rule_id,
                organization_id,
                service_account_id,
                workspace_id,
            } => digest(&[
                "anthropic",
                &file,
                federation_rule_id,
                organization_id,
                service_account_id,
                workspace_id.as_deref().unwrap_or(""),
                if workspace_id.is_some() { "ws" } else { "nows" },
            ]),
            FederationTarget::Openai {
                identity_provider_id,
                service_account_id,
            } => digest(&["openai", &file, identity_provider_id, service_account_id]),
        };
        self.workload_identity
            .try_get_with(key, || {
                WorkloadIdentityAuth::new(egress.clone(), target, token_file.to_path_buf())
                    .map(Arc::new)
            })
            .map_err(|error| (*error).clone())
    }
}
