//! The sealed originals of one call: what a plugin or a guardrail cut out of a request is kept
//! under the call's id for the team that made the request, and only that caller can read it back.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use litellm_domain::ids::TeamId;
use litellm_ports::blob::ChunkSealer;
use litellm_ports::compression::OriginalsStore;
use litellm_ports::plugin::PrincipalSummary;
use serde_json::{Value, json};

/// Originals that exist for a call but cannot be read back: the store failed or the record is
/// malformed. The callers fail closed on it.
#[derive(Debug, thiserror::Error)]
#[error("the originals of the call cannot be read")]
pub struct OriginalsUnreadable;

/// Seals originals under the team's key and keeps them in an [`OriginalsStore`]. The associated
/// data of the seal names the purpose, the team, the key and the call, so an original sealed for
/// one call, key or purpose opens for no other: for another caller it is as good as gone.
#[derive(Clone)]
pub struct OriginalsVault {
    store: Arc<dyn OriginalsStore>,
    sealer: Arc<dyn ChunkSealer>,
    purpose: &'static str,
}

impl OriginalsVault {
    pub fn new(
        store: Arc<dyn OriginalsStore>,
        sealer: Arc<dyn ChunkSealer>,
        purpose: &'static str,
    ) -> OriginalsVault {
        OriginalsVault {
            store,
            sealer,
            purpose,
        }
    }

    fn aad(&self, who: &PrincipalSummary, team: TeamId, call: &str) -> Vec<u8> {
        format!("lgw:{}:{team}:{}:{call}", self.purpose, who.key_id).into_bytes()
    }

    /// Seals and stores the originals; `false` when that failed, so the caller goes on without a
    /// way back to them.
    pub async fn put(
        &self,
        who: &PrincipalSummary,
        team: TeamId,
        call: &str,
        originals: &BTreeMap<String, String>,
        ttl: Duration,
    ) -> bool {
        let Ok(plain) = serde_json::to_vec(&json!({ "originals": originals })) else {
            return false;
        };
        let sealed = match self
            .sealer
            .seal(team, &self.aad(who, team, call), &plain)
            .await
        {
            Ok(sealed) => sealed,
            Err(error) => {
                tracing::warn!(event = "originals_seal_failed", purpose = self.purpose, %error);
                return false;
            }
        };
        match self.store.put(team, call, &sealed, ttl).await {
            Ok(()) => true,
            Err(error) => {
                tracing::warn!(event = "originals_store_failed", purpose = self.purpose, %error);
                false
            }
        }
    }

    /// The originals of `call`: `Ok(None)` once they expired or when they belong to another key,
    /// an error when they cannot be read.
    pub async fn get(
        &self,
        who: &PrincipalSummary,
        team: TeamId,
        call: &str,
    ) -> Result<Option<BTreeMap<String, String>>, OriginalsUnreadable> {
        let sealed = match self.store.get(team, call).await {
            Ok(Some(sealed)) => sealed,
            Ok(None) => return Ok(None),
            Err(error) => {
                tracing::warn!(event = "originals_store_failed", purpose = self.purpose, %error);
                return Err(OriginalsUnreadable);
            }
        };
        let plain = match self
            .sealer
            .open(team, &self.aad(who, team, call), &sealed)
            .await
        {
            Ok(plain) => plain,
            // Sealed under another key or call: for this caller it is as good as gone.
            Err(_) => return Ok(None),
        };
        let parsed: Value = serde_json::from_slice(&plain).map_err(|_| OriginalsUnreadable)?;
        let map = parsed
            .get("originals")
            .and_then(Value::as_object)
            .ok_or(OriginalsUnreadable)?
            .iter()
            .filter_map(|(key, text)| Some((key.clone(), text.as_str()?.to_owned())))
            .collect();
        Ok(Some(map))
    }
}
