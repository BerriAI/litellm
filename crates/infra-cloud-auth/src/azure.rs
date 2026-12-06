//! Azure access tokens.
//!
//! Every credential is built with an explicit cloud configuration, so the Entra authority a secret
//! or assertion is sent to comes from the caller (the credential's `cloud`, public by default) and
//! never from the SDK's `AZURE_AUTHORITY_HOST` environment variable, which it reads only when no
//! cloud is configured.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use azure_core::cloud::CloudConfiguration;
use azure_core::credentials::{Secret, TokenCredential};
use azure_core::http::{ClientOptions, Transport};
use azure_identity::{
    ClientAssertionCredentialOptions, ClientSecretCredential, ClientSecretCredentialOptions,
    ManagedIdentityCredential, WorkloadIdentityCredential, WorkloadIdentityCredentialOptions,
};
pub use litellm_domain::credential::AzureCloud;
use litellm_util::secret::SecretValue;

use crate::CloudAuthError;
use crate::error::chain_message;

const NO_SOURCE_YET: usize = usize::MAX;

/// Access tokens from a client secret or from the default credential chain; the SDK
/// credentials cache their tokens.
pub struct AzureAuth {
    sources: Vec<(&'static str, Arc<dyn TokenCredential>)>,
    // Index of the source that last produced a token, tried first on later calls.
    working: AtomicUsize,
}

fn credentials_error(e: &azure_core::Error) -> CloudAuthError {
    CloudAuthError::Credentials(chain_message(e))
}

/// The SDK's configuration of `cloud`: one of its named clouds, whose authority hosts are fixed.
pub fn cloud_configuration(cloud: AzureCloud) -> CloudConfiguration {
    match cloud {
        AzureCloud::Public => CloudConfiguration::AzurePublic,
        AzureCloud::UsGovernment => CloudConfiguration::AzureGovernment,
        AzureCloud::China => CloudConfiguration::AzureChina,
    }
}

/// Client options whose authority is `cloud`'s, never the environment's.
fn pinned_options(cloud: AzureCloud) -> ClientOptions {
    ClientOptions {
        cloud: Some(Arc::new(cloud_configuration(cloud))),
        ..ClientOptions::default()
    }
}

impl AzureAuth {
    /// A service principal of `cloud` with a client secret (client credentials flow).
    pub fn client_secret(
        tenant: &str,
        client_id: &str,
        secret: &SecretValue,
        cloud: AzureCloud,
    ) -> Result<Self, CloudAuthError> {
        Self::client_secret_with(tenant, client_id, secret, pinned_options(cloud))
    }

    /// [`AzureAuth::client_secret`] whose token requests are handed to `transport` instead of the
    /// SDK's own HTTP stack; the request and its Entra endpoint are the ones the SDK builds for
    /// `cloud`. No configuration reaches this constructor: it is the seam a fake Entra token
    /// endpoint stands behind in tests.
    pub fn client_secret_over(
        tenant: &str,
        client_id: &str,
        secret: &SecretValue,
        cloud: AzureCloud,
        transport: Transport,
    ) -> Result<Self, CloudAuthError> {
        let client_options = ClientOptions {
            transport: Some(transport),
            ..pinned_options(cloud)
        };
        Self::client_secret_with(tenant, client_id, secret, client_options)
    }

    fn client_secret_with(
        tenant: &str,
        client_id: &str,
        secret: &SecretValue,
        client_options: ClientOptions,
    ) -> Result<Self, CloudAuthError> {
        let credential = ClientSecretCredential::new(
            tenant,
            client_id.to_owned(),
            Secret::new(secret.expose().to_owned()),
            Some(ClientSecretCredentialOptions { client_options }),
        )
        .map_err(|e| credentials_error(&e))?;
        Ok(Self::from_sources(vec![("client_secret", credential)]))
    }

    /// Environment service principal (`AZURE_TENANT_ID`, `AZURE_CLIENT_ID`,
    /// `AZURE_CLIENT_SECRET`), workload identity, then managed identity, tried in this order
    /// until one yields a token. Azure CLI credentials are deliberately not part of it.
    /// Host identity is for operator global-scope configuration only (see the crate docs). The
    /// service principal and workload identity authenticate against the public cloud's authority;
    /// `AZURE_AUTHORITY_HOST` is not read.
    /// The environment is read only as this host credential chain (appendix A.3.5 Azure AD row;
    /// design §8.13: host identity is for platform global credentials only). Listed in the strict
    /// scan's `CRATE_ENV_READS`.
    pub fn default_chain() -> Result<Self, CloudAuthError> {
        let env = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
        let mut sources: Vec<(&'static str, Arc<dyn TokenCredential>)> = Vec::new();
        if let (Some(tenant), Some(client), Some(secret)) = (
            env("AZURE_TENANT_ID"),
            env("AZURE_CLIENT_ID"),
            env("AZURE_CLIENT_SECRET"),
        ) {
            sources.push((
                "environment",
                ClientSecretCredential::new(
                    &tenant,
                    client,
                    Secret::new(secret),
                    Some(ClientSecretCredentialOptions {
                        client_options: pinned_options(AzureCloud::Public),
                    }),
                )
                .map_err(|e| credentials_error(&e))?,
            ));
        }
        if env("AZURE_FEDERATED_TOKEN_FILE").is_some() {
            let options = WorkloadIdentityCredentialOptions {
                credential_options: ClientAssertionCredentialOptions {
                    client_options: pinned_options(AzureCloud::Public),
                },
                ..WorkloadIdentityCredentialOptions::default()
            };
            sources.push((
                "workload_identity",
                WorkloadIdentityCredential::new(Some(options))
                    .map_err(|e| credentials_error(&e))?,
            ));
        }
        sources.push((
            "managed_identity",
            ManagedIdentityCredential::new(None).map_err(|e| credentials_error(&e))?,
        ));
        Ok(Self::from_sources(sources))
    }

    fn from_sources(sources: Vec<(&'static str, Arc<dyn TokenCredential>)>) -> Self {
        Self {
            sources,
            working: AtomicUsize::new(NO_SOURCE_YET),
        }
    }

    /// Names of the credential sources, in the order they are tried.
    pub fn source_names(&self) -> Vec<&'static str> {
        self.sources.iter().map(|(name, _)| *name).collect()
    }

    /// A bearer token for `scope` (for example `https://management.azure.com/.default`).
    pub async fn token(&self, scope: &str) -> Result<SecretValue, CloudAuthError> {
        let preferred = self.working.load(Ordering::Relaxed);
        let order = self
            .sources
            .iter()
            .enumerate()
            .filter(|(i, _)| *i == preferred)
            .chain(
                self.sources
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != preferred),
            );
        let mut last_error = None;
        for (index, (_, source)) in order {
            match source.get_token(&[scope], None).await {
                // The SDK reads an Entra answer with every field defaulted, so an answer without an
                // `access_token` arrives as an empty token: it is no token (fail closed).
                Ok(token) if token.token.secret().is_empty() => {
                    last_error = Some("the token answer carried no access token".to_owned());
                }
                Ok(token) => {
                    self.working.store(index, Ordering::Relaxed);
                    return Ok(SecretValue::new(token.token.secret()));
                }
                Err(e) => last_error = Some(chain_message(&e)),
            }
        }
        Err(CloudAuthError::Token(
            last_error.unwrap_or_else(|| "no azure credential source".to_owned()),
        ))
    }
}
