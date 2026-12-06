//! The SDK chains behind [`CloudTokens`]: one credential object per distinct credential, kept
//! so the SDK's own token cache serves later calls. The key is a digest, a secret is never held
//! as text outside its `SecretValue`, and no scope or tenant is part of it.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use litellm_infra_cloud_auth::azure::{AzureAuth, AzureCloud};
use litellm_infra_cloud_auth::gcp::GcpAuth;
use litellm_infra_integrations_core::{CloudTokens, TokenError};
use litellm_util::secret::SecretValue;
use sha2::{Digest, Sha256};

const MAX_CREDENTIALS: usize = 256;

type Key = [u8; 32];

fn key_of(parts: &[&str]) -> Key {
    let mut digest = Sha256::new();
    for part in parts {
        digest.update(u64::try_from(part.len()).unwrap_or(u64::MAX).to_be_bytes());
        digest.update(part.as_bytes());
    }
    digest.finalize().into()
}

fn remember<T>(map: &mut HashMap<Key, Arc<T>>, key: Key, value: Arc<T>) {
    if map.len() >= MAX_CREDENTIALS
        && let Some(evicted) = map.keys().next().copied()
    {
        map.remove(&evicted);
    }
    map.insert(key, value);
}

#[derive(Default)]
pub struct SdkTokens {
    gcp: Mutex<HashMap<Key, Arc<GcpAuth>>>,
    azure: Mutex<HashMap<Key, Arc<AzureAuth>>>,
}

impl std::fmt::Debug for SdkTokens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SdkTokens")
    }
}

impl SdkTokens {
    fn gcp_auth(&self, json: &SecretValue, scope: &str) -> Result<Arc<GcpAuth>, TokenError> {
        let key = key_of(&[json.expose(), scope]);
        let mut map = self.gcp.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(found) = map.get(&key) {
            return Ok(Arc::clone(found));
        }
        let built = Arc::new(
            GcpAuth::from_service_account_json(json, &[scope]).map_err(|_| TokenError::Refused)?,
        );
        remember(&mut map, key, Arc::clone(&built));
        Ok(built)
    }

    fn azure_auth(
        &self,
        tenant: &str,
        client_id: &str,
        secret: &SecretValue,
    ) -> Result<Arc<AzureAuth>, TokenError> {
        let key = key_of(&[tenant, client_id, secret.expose()]);
        let mut map = self.azure.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(found) = map.get(&key) {
            return Ok(Arc::clone(found));
        }
        let built = Arc::new(
            AzureAuth::client_secret(tenant, client_id, secret, AzureCloud::Public)
                .map_err(|_| TokenError::Refused)?,
        );
        remember(&mut map, key, Arc::clone(&built));
        Ok(built)
    }
}

impl CloudTokens for SdkTokens {
    fn gcp<'a>(
        &'a self,
        service_account_json: &'a SecretValue,
        scope: &'a str,
    ) -> BoxFuture<'a, Result<SecretValue, TokenError>> {
        Box::pin(async move {
            let auth = self.gcp_auth(service_account_json, scope)?;
            auth.token().await.map_err(|_| TokenError::Unavailable)
        })
    }

    fn azure<'a>(
        &'a self,
        tenant: &'a str,
        client_id: &'a str,
        client_secret: &'a SecretValue,
        scope: &'a str,
    ) -> BoxFuture<'a, Result<SecretValue, TokenError>> {
        Box::pin(async move {
            let auth = self.azure_auth(tenant, client_id, client_secret)?;
            auth.token(scope).await.map_err(|_| TokenError::Unavailable)
        })
    }
}
