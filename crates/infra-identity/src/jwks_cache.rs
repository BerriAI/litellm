//! The fetch and cache side of JWK Sets, shared by the OpenID Connect client and the API JWT
//! verifier (design §8.21.8). Parsing and signature checks stay in [`litellm_util::jws`]; this module
//! only decides when a set is fetched and which copy a verification may use.
//!
//! A copy is fresh for `ttl`. A key id the fresh copy lacks, or a copy past `ttl`, asks for a new
//! fetch, but a provider is fetched at most once per `cooldown` whatever tokens arrive, failures
//! included. When the fetch fails or is held back, a copy younger than `max_age` still serves the
//! keys it has; older copies are never used. All times come from the caller's `now`.
//!
//! An administrator's refresh is carried to every instance by the provider row
//! (`jwks_refreshed_at`, reloaded through the configuration invalidation feed): a copy fetched
//! before it is superseded. A superseded copy serves nothing, even when the fetch fails, and the
//! cooldown does not hold back the one fetch per instance that the refresh asks for.

use std::sync::Arc;
use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use litellm_ports::identity::ProviderRow;
use tracing::Instrument;
use url::Url;

use crate::http_bridge::{Bridge, BridgeError};
use litellm_util::jws::{Algorithm, KeySet};

const CACHE_CAPACITY: u64 = 1024;

/// How long a copy is fresh, how long it may still serve after that, and how often a provider
/// may be fetched.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CachePolicy {
    pub(crate) ttl: Duration,
    pub(crate) max_age: Duration,
    pub(crate) cooldown: Duration,
}

/// Why no key set could be offered for a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KeysError {
    /// The provider's keys are known and none carries the token's key id.
    UnknownKid,
    /// The fetch violated the outbound policy; nothing cached is used.
    Policy,
    /// No usable key set could be fetched or kept.
    Unavailable,
}

#[derive(Default)]
struct Slot {
    copy: Option<(Arc<KeySet>, Timestamp)>,
    last_attempt: Option<Timestamp>,
    /// The administrator refresh (`jwks_refreshed_at` of the provider row) this slot has answered.
    honoured: Option<Timestamp>,
}

impl Slot {
    /// The refresh of `p` this slot has not answered yet: one the copy predates and no attempt of
    /// this slot has followed. A clock that runs behind the one that wrote the refresh therefore
    /// costs one fetch, not one per token.
    fn pending_refresh(&self, p: &ProviderRow) -> Option<Timestamp> {
        p.jwks_refreshed_at.filter(|marker| {
            self.honoured != Some(*marker)
                && self
                    .copy
                    .as_ref()
                    .is_none_or(|(_, fetched)| fetched < marker)
        })
    }
}

#[derive(Clone)]
pub(crate) struct JwksCache {
    bridge: Bridge,
    policy: CachePolicy,
    slots: moka::sync::Cache<String, Arc<tokio::sync::Mutex<Slot>>>,
}

fn span(d: Duration) -> SignedDuration {
    SignedDuration::try_from(d).unwrap_or(SignedDuration::MAX)
}

fn age(now: Timestamp, then: Timestamp) -> SignedDuration {
    now.duration_since(then)
}

impl JwksCache {
    pub(crate) fn new(bridge: Bridge, policy: CachePolicy) -> JwksCache {
        JwksCache {
            bridge,
            policy,
            slots: moka::sync::Cache::new(CACHE_CAPACITY),
        }
    }

    /// The key set that holds a key for `alg` and `kid`.
    pub(crate) async fn keys_for(
        &self,
        p: &ProviderRow,
        jwks_uri: &Url,
        alg: Algorithm,
        kid: Option<&str>,
        now: Timestamp,
    ) -> Result<Arc<KeySet>, KeysError> {
        let slot = self.slots.get_with(format!("{}|{jwks_uri}", p.id), || {
            Arc::new(tokio::sync::Mutex::new(Slot::default()))
        });
        let mut slot = slot.lock().await;
        let pending = slot.pending_refresh(p);
        let usable = slot
            .copy
            .clone()
            .filter(|(_, fetched)| age(now, *fetched) <= span(self.policy.max_age))
            .filter(|_| pending.is_none());
        let holds = |keys: &KeySet| keys.has_key_for(alg, kid);
        if let Some((keys, fetched)) = &usable
            && age(now, *fetched) <= span(self.policy.ttl)
            && holds(keys)
        {
            return Ok(Arc::clone(keys));
        }
        let may_fetch = pending.is_some()
            || slot
                .last_attempt
                .is_none_or(|at| age(now, at) >= span(self.policy.cooldown));
        let mut fetch_failed = false;
        if may_fetch {
            slot.last_attempt = Some(now);
            // The refresh is answered by this one attempt, whatever its outcome.
            slot.honoured = pending.or(slot.honoured);
            match self.fetch(p, jwks_uri).await {
                Ok(keys) => {
                    slot.copy = Some((Arc::clone(&keys), now));
                    return if holds(&keys) {
                        Ok(keys)
                    } else {
                        Err(KeysError::UnknownKid)
                    };
                }
                Err(error) => {
                    if pending.is_some() {
                        slot.copy = None;
                    }
                    match error {
                        BridgeError::Policy => return Err(KeysError::Policy),
                        BridgeError::Failed => fetch_failed = true,
                    }
                }
            }
        }
        match usable {
            Some((keys, _)) if holds(&keys) => Ok(keys),
            Some(_) if !fetch_failed => Err(KeysError::UnknownKid),
            Some(_) | None => Err(KeysError::Unavailable),
        }
    }

    /// Fetches the provider's key set now, whatever the copy's age and the cooldown, and keeps it.
    pub(crate) async fn refresh(
        &self,
        p: &ProviderRow,
        jwks_uri: &Url,
        now: Timestamp,
    ) -> Result<(), KeysError> {
        let slot = self.slots.get_with(format!("{}|{jwks_uri}", p.id), || {
            Arc::new(tokio::sync::Mutex::new(Slot::default()))
        });
        let mut slot = slot.lock().await;
        slot.last_attempt = Some(now);
        match self.fetch(p, jwks_uri).await {
            Ok(keys) => {
                slot.copy = Some((keys, now));
                Ok(())
            }
            Err(BridgeError::Policy) => Err(KeysError::Policy),
            Err(BridgeError::Failed) => Err(KeysError::Unavailable),
        }
    }

    async fn fetch(&self, p: &ProviderRow, jwks_uri: &Url) -> Result<Arc<KeySet>, BridgeError> {
        let body = self
            .bridge
            .get(p, jwks_uri, None)
            .instrument(tracing::info_span!("jwks.fetch", provider = %p.id))
            .await?;
        match KeySet::parse_reporting(&body) {
            Ok((keys, refused)) => {
                if !refused.is_empty() {
                    tracing::warn!(
                        provider = %p.id,
                        refused = ?refused.iter().map(|r| r.reason()).collect::<Vec<_>>(),
                        "keys of a JWK Set were refused and will not verify tokens"
                    );
                }
                Ok(Arc::new(keys))
            }
            Err(refused) => {
                tracing::warn!(
                    provider = %p.id,
                    refused = ?refused.iter().map(|r| r.reason()).collect::<Vec<_>>(),
                    "a JWK Set was refused: no usable key, not a key set, or too many keys"
                );
                Err(BridgeError::Failed)
            }
        }
    }
}
