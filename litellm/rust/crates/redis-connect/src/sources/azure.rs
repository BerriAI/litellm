use litellm_auth_azure::{AzureAuthService, AzureIdentity};
use litellm_auth_types::ResolvedCredential;
use litellm_redis_types::AzureAdAuth;

use crate::Error;
use crate::error::CredentialStage;

use crate::{CredentialSource, Expiring, SharedEnvironment, SourceFuture};

const AZURE_REDIS_SCOPE: &str = "https://redis.azure.com/.default";

pub(crate) struct AzureAd {
    service: AzureAuthService,
    identity: AzureIdentity,
    username: Option<String>,
    lookup: SharedEnvironment,
}

impl AzureAd {
    pub(crate) fn new(auth: AzureAdAuth, lookup: SharedEnvironment) -> Self {
        let tenant_id = auth.tenant_id.or_else(|| {
            lookup
                .get("AZURE_TENANT_ID")
                .filter(|value| !value.trim().is_empty())
        });
        let federated_token_file = lookup
            .get("AZURE_FEDERATED_TOKEN_FILE")
            .filter(|value| !value.trim().is_empty());
        // _build_azure_credential in litellm/_redis.py picks the credential class the same way,
        // except native Rust also honours AKS Workload Identity when AZURE_FEDERATED_TOKEN_FILE is set.
        let identity = match (
            auth.client_id,
            tenant_id,
            auth.client_secret,
            federated_token_file,
        ) {
            (Some(client_id), Some(tenant_id), Some(client_secret), _) => {
                AzureIdentity::ClientSecret {
                    tenant_id,
                    client_id,
                    client_secret,
                }
            }
            (Some(client_id), Some(tenant_id), None, Some(token_file_path)) => {
                AzureIdentity::WorkloadIdentity {
                    tenant_id,
                    client_id,
                    token_file_path,
                }
            }
            (Some(client_id), _, _, _) => AzureIdentity::ManagedIdentity { client_id },
            (None, _, _, _) => AzureIdentity::Default,
        };
        Self {
            service: AzureAuthService::default(),
            identity,
            username: auth.username,
            lookup,
        }
    }
}

impl CredentialSource for AzureAd {
    fn fetch(&self) -> SourceFuture<'_> {
        Box::pin(async move {
            let credential = self
                .service
                .identity_token(&self.identity, AZURE_REDIS_SCOPE, &|name| {
                    self.lookup.get(name)
                })
                .await
                .map_err(Error::credential(CredentialStage::Identity))?
                .ok_or(Error::MissingCredential { provider: "Azure" })?;
            let (token, expires_at) = match credential {
                ResolvedCredential::AccessToken { token, expires_on } => (token, expires_on),
                ResolvedCredential::Static(token) => (token, None),
            };
            Ok(Expiring {
                username: self.username.clone(),
                password: token,
                expires_at,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use litellm_redis_resolve::Lookup;
    use litellm_redis_types::AzureAdAuth;

    use super::*;

    struct MapEnv(&'static [(&'static str, &'static str)]);

    impl Lookup for MapEnv {
        fn get(&self, name: &str) -> Option<String> {
            self.0
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned())
        }
    }

    #[test]
    fn selects_workload_identity_when_federated_token_file_is_present() {
        let env: SharedEnvironment = Arc::new(MapEnv(&[
            ("AZURE_TENANT_ID", "tenant-id"),
            (
                "AZURE_FEDERATED_TOKEN_FILE",
                "/var/run/secrets/azure/tokens/azure-identity-token",
            ),
        ]));
        let source = AzureAd::new(
            AzureAdAuth {
                client_id: Some("client-id".to_owned()),
                tenant_id: None,
                client_secret: None,
                username: Some("principal-id".to_owned()),
            },
            env,
        );

        assert!(matches!(
            source.identity,
            AzureIdentity::WorkloadIdentity {
                ref tenant_id,
                ref client_id,
                ref token_file_path,
            } if tenant_id == "tenant-id"
                && client_id == "client-id"
                && token_file_path == "/var/run/secrets/azure/tokens/azure-identity-token"
        ));
    }

    #[test]
    fn selects_managed_identity_when_federated_token_file_is_missing_or_blank() {
        let env: SharedEnvironment = Arc::new(MapEnv(&[
            ("AZURE_TENANT_ID", "tenant-id"),
            ("AZURE_FEDERATED_TOKEN_FILE", "   "),
        ]));
        let source = AzureAd::new(
            AzureAdAuth {
                client_id: Some("client-id".to_owned()),
                tenant_id: Some("tenant-id".to_owned()),
                client_secret: None,
                username: None,
            },
            env,
        );

        assert!(matches!(
            source.identity,
            AzureIdentity::ManagedIdentity { ref client_id } if client_id == "client-id"
        ));
    }
}
