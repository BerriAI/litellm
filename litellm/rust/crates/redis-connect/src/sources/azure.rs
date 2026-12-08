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
    pub(crate) fn new(
        auth: AzureAdAuth,
        lookup: SharedEnvironment,
        deployment: SharedEnvironment,
    ) -> Self {
        // _build_azure_credential in litellm/_redis.py picks the credential class the same way
        let identity = match (auth.client_id, auth.tenant_id, auth.client_secret) {
            (Some(client_id), Some(tenant_id), Some(client_secret)) => {
                AzureIdentity::ClientSecret {
                    tenant_id,
                    client_id,
                    client_secret,
                }
            }
            (Some(client_id), tenant_id, _) => {
                // A bare client id used to pin ManagedIdentity, which asks IMDS. In
                // an AKS workload-identity pod IMDS does not answer for the Redis
                // scope (caller identity failed), while a projected federated token
                // file does.
                //
                // The projected identity is a property of the pod, so the client id,
                // tenant and federated token file are read from the deployment
                // environment, which DB-backed proxy settings (/config/update)
                // cannot override. WorkloadIdentity is only selected when
                // AZURE_FEDERATED_TOKEN_FILE is projected, AZURE_CLIENT_ID matches
                // the configured Redis client id, and AZURE_TENANT_ID matches the
                // configured tenant when one is set (and is present when none is).
                // Every other pod keeps ManagedIdentity pinned to the configured
                // client id.
                let deployment_value = |name: &str| {
                    deployment
                        .get(name)
                        .filter(|value| !value.trim().is_empty())
                };
                let token_file_path = deployment_value("AZURE_FEDERATED_TOKEN_FILE");
                let projected_client_id = deployment_value("AZURE_CLIENT_ID");
                let projected_tenant_id = deployment_value("AZURE_TENANT_ID");
                let projected_matches = token_file_path.is_some()
                    && projected_client_id
                        .as_deref()
                        .map(|value| value.trim() == client_id.trim())
                        .unwrap_or(false);
                let tenant_matches = match tenant_id.as_ref() {
                    Some(configured) => projected_tenant_id
                        .as_deref()
                        .map(|value| value.trim() == configured.trim())
                        .unwrap_or(false),
                    None => projected_tenant_id.is_some(),
                };
                if projected_matches && tenant_matches {
                    AzureIdentity::WorkloadIdentity {
                        tenant_id: projected_tenant_id.expect("checked above"),
                        client_id,
                        token_file_path: token_file_path.expect("checked above"),
                    }
                } else {
                    AzureIdentity::ManagedIdentity { client_id }
                }
            }
            (None, _, _) => AzureIdentity::Default,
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

    use litellm_redis_types::AzureAdAuth;

    use super::*;

    fn bare_client_id_auth() -> AzureAdAuth {
        AzureAdAuth {
            client_id: Some("workload-client-id".to_owned()),
            tenant_id: None,
            client_secret: None,
            username: Some("principal-object-id".to_owned()),
        }
    }

    #[test]
    fn a_projected_identity_matching_the_configured_client_id_selects_workload_identity() {
        let deployment = |name: &str| match name {
            "AZURE_FEDERATED_TOKEN_FILE" => {
                Some("/var/run/secrets/azure/tokens/azure-identity-token".to_owned())
            }
            "AZURE_TENANT_ID" => Some("tenant-id".to_owned()),
            "AZURE_CLIENT_ID" => Some("workload-client-id".to_owned()),
            _ => None,
        };
        let source = AzureAd::new(
            bare_client_id_auth(),
            Arc::new(|_: &str| None),
            Arc::new(deployment),
        );
        match source.identity {
            AzureIdentity::WorkloadIdentity {
                tenant_id,
                client_id,
                token_file_path,
            } => {
                assert_eq!(tenant_id, "tenant-id");
                assert_eq!(client_id, "workload-client-id");
                assert_eq!(
                    token_file_path,
                    "/var/run/secrets/azure/tokens/azure-identity-token"
                );
            }
            other => panic!("expected workload identity, got {other:?}"),
        }
    }

    #[test]
    fn a_projected_identity_for_another_client_id_keeps_managed_identity_pinned() {
        let deployment = |name: &str| match name {
            "AZURE_FEDERATED_TOKEN_FILE" => {
                Some("/var/run/secrets/azure/tokens/azure-identity-token".to_owned())
            }
            "AZURE_TENANT_ID" => Some("tenant-id".to_owned()),
            "AZURE_CLIENT_ID" => Some("other-pod-client-id".to_owned()),
            _ => None,
        };
        let source = AzureAd::new(
            bare_client_id_auth(),
            Arc::new(|_: &str| None),
            Arc::new(deployment),
        );
        match source.identity {
            AzureIdentity::ManagedIdentity { client_id } => {
                assert_eq!(client_id, "workload-client-id");
            }
            other => panic!("expected managed identity, got {other:?}"),
        }
    }

    #[test]
    fn a_configured_tenant_that_differs_from_the_pod_keeps_managed_identity_pinned() {
        let auth = AzureAdAuth {
            client_id: Some("workload-client-id".to_owned()),
            tenant_id: Some("redis-tenant".to_owned()),
            client_secret: None,
            username: Some("principal-object-id".to_owned()),
        };
        let deployment = |name: &str| match name {
            "AZURE_FEDERATED_TOKEN_FILE" => {
                Some("/var/run/secrets/azure/tokens/azure-identity-token".to_owned())
            }
            "AZURE_TENANT_ID" => Some("pod-tenant".to_owned()),
            "AZURE_CLIENT_ID" => Some("workload-client-id".to_owned()),
            _ => None,
        };
        let source = AzureAd::new(auth, Arc::new(|_: &str| None), Arc::new(deployment));
        match source.identity {
            AzureIdentity::ManagedIdentity { client_id } => {
                assert_eq!(client_id, "workload-client-id");
            }
            other => panic!("expected managed identity, got {other:?}"),
        }
    }

    #[test]
    fn a_bare_client_id_without_a_federated_token_file_keeps_managed_identity() {
        let source = AzureAd::new(
            bare_client_id_auth(),
            Arc::new(|_: &str| None),
            Arc::new(|_: &str| None),
        );
        assert!(matches!(
            source.identity,
            AzureIdentity::ManagedIdentity { .. }
        ));
    }
}
