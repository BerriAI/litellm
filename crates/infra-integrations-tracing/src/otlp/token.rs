//! The short-lived JWT some OTLP vendors take instead of the api key (the AgentOps preset): minted
//! once from the key, kept until shortly before it expires and minted again after the collector
//! answers 401. A token is only kept in memory, under a digest of the exchange url and the key.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use bytes::Bytes;
use http::header::CONTENT_TYPE;
use http::{Method, Request};
use jiff::Timestamp;
use litellm_domain::integrations::DeliveryError;
use litellm_infra_integrations_core::classify;
use litellm_ports::egress::{Egress, EgressError};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use url::Url;

const MAX_TOKENS: usize = 256;
const REFRESH_MARGIN_SECONDS: i64 = 60;

pub type TokenKey = [u8; 32];

struct Cached {
    token: SecretValue,
    expires_at: Option<i64>,
}

#[derive(Default)]
pub struct TokenCache {
    tokens: Mutex<HashMap<TokenKey, Cached>>,
}

fn permanent(reason: &'static str) -> DeliveryError {
    DeliveryError::PermanentBatch { reason }
}

pub fn key_of(exchange: &Url, api_key: &SecretValue) -> TokenKey {
    let mut digest = Sha256::new();
    for part in [exchange.as_str().as_bytes(), api_key.expose().as_bytes()] {
        digest.update(u64::try_from(part.len()).unwrap_or(u64::MAX).to_be_bytes());
        digest.update(part);
    }
    digest.finalize().into()
}

fn expiry_of(token: &str) -> Option<i64> {
    let payload = token.split('.').nth(1)?;
    let bytes = URL_SAFE_NO_PAD.decode(payload).ok()?;
    serde_json::from_slice::<Value>(&bytes)
        .ok()?
        .get("exp")?
        .as_i64()
}

impl TokenCache {
    /// The kept token for `key`, unless it expires within the refresh margin.
    pub fn cached(&self, key: &TokenKey, now: Timestamp) -> Option<SecretValue> {
        let tokens = self.tokens.lock().unwrap_or_else(PoisonError::into_inner);
        let kept = tokens.get(key)?;
        let usable = kept
            .expires_at
            .is_none_or(|expires| now.as_second().saturating_add(REFRESH_MARGIN_SECONDS) < expires);
        usable.then(|| kept.token.clone())
    }

    pub fn forget(&self, key: &TokenKey) {
        self.tokens
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(key);
    }

    fn keep(&self, key: TokenKey, token: &SecretValue) {
        let mut tokens = self.tokens.lock().unwrap_or_else(PoisonError::into_inner);
        if tokens.len() >= MAX_TOKENS && !tokens.contains_key(&key) {
            let evicted = tokens.keys().next().copied();
            if let Some(evicted) = evicted {
                tokens.remove(&evicted);
            }
        }
        tokens.insert(
            key,
            Cached {
                token: token.clone(),
                expires_at: expiry_of(token.expose()),
            },
        );
    }

    /// Posts the api key to `exchange` and keeps the token the answer carries. The request goes
    /// through the destination's egress, so it can only reach the origin the destination was
    /// approved for.
    pub async fn mint(
        &self,
        egress: &dyn Egress,
        exchange: &Url,
        api_key: &SecretValue,
        now: Timestamp,
    ) -> Result<SecretValue, DeliveryError> {
        let body = serde_json::to_vec(&json!({ "api_key": api_key.expose() }))
            .map_err(|_| permanent("request_invalid"))?;
        let request = Request::builder()
            .method(Method::POST)
            .uri(exchange.as_str())
            .header(CONTENT_TYPE, "application/json")
            .body(Bytes::from(body))
            .map_err(|_| permanent("request_invalid"))?;
        let answer = egress
            .send(request)
            .await
            .map_err(EgressError::delivery_error)?;
        classify::outcome(&answer, now)?;
        let token = serde_json::from_slice::<Value>(&answer.body)
            .ok()
            .and_then(|body| body.get("token")?.as_str().map(str::to_owned))
            .filter(|token| !token.is_empty())
            .map(SecretValue::new)
            .ok_or_else(|| permanent("auth_token_invalid"))?;
        self.keep(key_of(exchange, api_key), &token);
        Ok(token)
    }
}
