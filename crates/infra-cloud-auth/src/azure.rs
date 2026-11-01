//! Azure access tokens.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use azure_core::credentials::{Secret, TokenCredential};
use azure_identity::{
    ClientSecretCredential, ManagedIdentityCredential, WorkloadIdentityCredential,
};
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

impl AzureAuth {
    /// A service principal with a client secret (client credentials flow).
    pub fn client_secret(
        tenant: &str,
        client_id: &str,
        secret: &SecretValue,
    ) -> Result<Self, CloudAuthError> {
        let credential = ClientSecretCredential::new(
            tenant,
            client_id.to_owned(),
            Secret::new(secret.expose().to_owned()),
            None,
        )
        .map_err(|e| credentials_error(&e))?;
        Ok(Self::from_sources(vec![("client_secret", credential)]))
    }

    /// Environment service principal (`AZURE_TENANT_ID`, `AZURE_CLIENT_ID`,
    /// `AZURE_CLIENT_SECRET`), workload identity, then managed identity, tried in this order
    /// until one yields a token. Azure CLI credentials are deliberately not part of it.
    /// Host identity is for operator global-scope configuration only (see the crate docs).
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
                ClientSecretCredential::new(&tenant, client, Secret::new(secret), None)
                    .map_err(|e| credentials_error(&e))?,
            ));
        }
        if env("AZURE_FEDERATED_TOKEN_FILE").is_some() {
            sources.push((
                "workload_identity",
                WorkloadIdentityCredential::new(None).map_err(|e| credentials_error(&e))?,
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
