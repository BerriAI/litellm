//! Refresh rule and single-flight cache for short-lived credentials.

use std::future::Future;

use jiff::{SignedDuration, Timestamp};

use crate::CloudAuthError;

/// Minimum remaining validity before a token is refreshed.
const MIN_REFRESH_WINDOW: SignedDuration = SignedDuration::from_secs(60);

/// Whether a token issued at `issued_at` and expiring at `expires_at` must be refreshed at
/// `now`: true once the remaining validity drops below max(60s, 10% of the lifetime).
pub fn needs_refresh(expires_at: Timestamp, issued_at: Timestamp, now: Timestamp) -> bool {
    let lifetime = expires_at.duration_since(issued_at);
    let window = (lifetime / 10).max(MIN_REFRESH_WINDOW);
    expires_at.duration_since(now) < window
}

/// A freshly fetched value with its validity window; no `expires_at` means it never expires.
#[derive(Debug, Clone)]
pub struct Fetched<T> {
    /// The fetched value.
    pub value: T,
    /// When the value was issued.
    pub issued_at: Timestamp,
    /// When the value expires, if it does.
    pub expires_at: Option<Timestamp>,
}

/// Caches one value; concurrent callers share a single refresh.
pub struct TokenCache<T> {
    slot: tokio::sync::Mutex<Option<Fetched<T>>>,
}

impl<T: Clone> Default for TokenCache<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Clone> TokenCache<T> {
    /// An empty cache.
    pub fn new() -> Self {
        Self {
            slot: tokio::sync::Mutex::new(None),
        }
    }

    /// The cached value while it is fresh; otherwise the result of `refresh`, stored on
    /// success. The lock is held across `refresh`, so callers arriving meanwhile wait for it
    /// and reuse its value (single flight); a failed refresh is not cached and the next
    /// caller retries.
    pub async fn get_or_refresh<F, Fut>(&self, refresh: F) -> Result<T, CloudAuthError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Fetched<T>, CloudAuthError>>,
    {
        let mut slot = self.slot.lock().await;
        if let Some(cached) = slot.as_ref() {
            let fresh = cached
                .expires_at
                .is_none_or(|expires| !needs_refresh(expires, cached.issued_at, Timestamp::now()));
            if fresh {
                return Ok(cached.value.clone());
            }
        }
        let fetched = refresh().await?;
        let value = fetched.value.clone();
        *slot = Some(fetched);
        Ok(value)
    }
}
