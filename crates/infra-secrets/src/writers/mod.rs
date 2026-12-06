//! Writes of issued keys to external secret managers (plan Task 71, OD-12). Every target brings
//! its own credentials: nothing here falls back to the identity of the gateway host.

pub mod aws_sm;
pub mod azure_kv;
pub mod gcp_sm;
pub mod vault;

use std::collections::BTreeMap;

use futures_util::future::BoxFuture;
use http::StatusCode;
use litellm_domain::key_storage::BackendSettings;
use litellm_infra_cloud_auth::aws::{AwsAuth, AwsAuthConfig};
use litellm_infra_cloud_auth::azure::{AzureAuth, AzureCloud};
use litellm_infra_cloud_auth::gcp::GcpAuth;
use litellm_ports::secrets::{SecretError, SecretWriteError, SecretWriter, StorageTarget};
use litellm_util::secret::SecretValue;

use crate::backends::Transport;
use crate::backends::vault::{Vault, VaultCredentials};

const GCP_SCOPE: &str = "https://www.googleapis.com/auth/cloud-platform";
const AZURE_SCOPE: &str = "https://vault.azure.net/.default";

/// The [`SecretWriter`] of the four writable backends.
pub struct ExternalSecretWriter {
    transport: Transport,
}

impl ExternalSecretWriter {
    pub fn new(transport: Transport) -> Self {
        Self { transport }
    }

    async fn dispatch(
        &self,
        target: &StorageTarget,
        path: &str,
        value: &SecretValue,
    ) -> Result<(), SecretWriteError> {
        let t = &self.transport;
        let endpoint = &target.endpoint;
        let credentials = &target.credentials;
        match &target.settings {
            BackendSettings::Vault {
                mount,
                field,
                namespace,
            } => {
                let token = credential(credentials, "token")?.clone();
                let vault = Vault::with_credentials(
                    endpoint.clone(),
                    namespace.as_deref(),
                    VaultCredentials::Token(token),
                )
                .map_err(|_| SecretWriteError::InvalidTarget)?;
                vault::write(t, &vault, mount, field, path, value).await
            }
            BackendSettings::AwsSm { region } => {
                let static_keys = (
                    credential(credentials, "access_key_id")?
                        .expose()
                        .to_owned(),
                    credential(credentials, "secret_access_key")?.clone(),
                    credentials.get("session_token").cloned(),
                );
                let auth = AwsAuth::new(AwsAuthConfig {
                    region: region.clone(),
                    static_keys: Some(static_keys),
                    role_arn: None,
                    external_id: None,
                })
                .map_err(|_| SecretWriteError::InvalidTarget)?;
                aws_sm::write(t, &auth, endpoint, region, path, value).await
            }
            BackendSettings::AzureKv {
                tenant_id,
                client_id,
            } => {
                let secret = credential(credentials, "client_secret")?;
                let auth =
                    AzureAuth::client_secret(tenant_id, client_id, secret, AzureCloud::Public)
                        .map_err(|_| SecretWriteError::InvalidTarget)?;
                let token = auth
                    .token(AZURE_SCOPE)
                    .await
                    .map_err(|_| SecretWriteError::Unavailable)?;
                azure_kv::write(t, endpoint, &token, path, value).await
            }
            BackendSettings::GcpSm { project } => {
                let json = credential(credentials, "service_account_json")?;
                let auth = GcpAuth::from_service_account_json(json, &[GCP_SCOPE])
                    .map_err(|_| SecretWriteError::InvalidTarget)?;
                let token = auth
                    .token()
                    .await
                    .map_err(|_| SecretWriteError::Unavailable)?;
                gcp_sm::write(t, endpoint, &token, project, path, value).await
            }
        }
    }
}

impl SecretWriter for ExternalSecretWriter {
    fn write<'a>(
        &'a self,
        target: &'a StorageTarget,
        path: &'a str,
        value: &'a SecretValue,
    ) -> BoxFuture<'a, Result<(), SecretWriteError>> {
        Box::pin(self.dispatch(target, path, value))
    }
}

fn credential<'a>(
    credentials: &'a BTreeMap<String, SecretValue>,
    name: &str,
) -> Result<&'a SecretValue, SecretWriteError> {
    credentials
        .get(name)
        .filter(|value| !value.expose().is_empty())
        .ok_or(SecretWriteError::InvalidTarget)
}

/// The class of a write's outcome from its HTTP status: a refused credential is `Denied`, a
/// request the service will not take is `Rejected`, anything else (throttling, a server error)
/// is the target being `Unavailable`.
pub(crate) fn write_status(status: StatusCode) -> Result<(), SecretWriteError> {
    match status.as_u16() {
        200..=299 => Ok(()),
        401 | 403 => Err(SecretWriteError::Denied),
        400 | 404 | 409 | 422 => Err(SecretWriteError::Rejected),
        _ => Err(SecretWriteError::Unavailable),
    }
}

pub(crate) fn transport_failure(error: SecretError) -> SecretWriteError {
    match error {
        SecretError::Denied => SecretWriteError::Denied,
        SecretError::Transport(_) => SecretWriteError::Unavailable,
        SecretError::NotFound
        | SecretError::Integrity(_)
        | SecretError::BackendNotConfigured(_)
        | SecretError::Malformed(_) => SecretWriteError::InvalidTarget,
    }
}
