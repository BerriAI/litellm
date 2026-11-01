//! Refresh rule and single-flight cache for short-lived credentials.

use std::fmt::Display;
use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};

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

struct State<T, E> {
    entry: Option<Fetched<T>>,
    /// Error of the latest failed refresh, shared with callers that waited for it.
    last_error: Option<E>,
}

impl<T: Clone, E: Display> State<T, E> {
    /// The cached value while it has not expired (it may be inside the refresh window).
    fn unexpired(&self) -> Option<T> {
        let entry = self.entry.as_ref()?;
        match entry.expires_at {
            Some(expires) if expires <= Timestamp::now() => None,
            _ => Some(entry.value.clone()),
        }
    }

    /// The cached value while it is outside the refresh window.
    fn fresh(&self) -> Option<T> {
        let entry = self.entry.as_ref()?;
        let fresh = entry
            .expires_at
            .is_none_or(|expires| !needs_refresh(expires, entry.issued_at, Timestamp::now()));
        fresh.then(|| entry.value.clone())
    }

    /// Outcome of a failed refresh: a still-valid cached value, else the error.
    fn failed(&self, err: E) -> Result<T, E> {
        match self.unexpired() {
            Some(value) => {
                tracing::warn!(error = %err, "credential refresh failed; serving the still-valid cached credential");
                Ok(value)
            }
            None => Err(err),
        }
    }
}

/// Caches one value; concurrent callers share a single refresh. `E` is the error of a failed
/// refresh (shared with the callers that waited for it).
pub struct TokenCache<T, E = CloudAuthError> {
    state: tokio::sync::Mutex<State<T, E>>,
    /// Counts finished refresh attempts; lets waiters tell whether one finished while they queued.
    attempts: AtomicU64,
}

impl<T: Clone, E: Clone + Display> Default for TokenCache<T, E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Clone, E: Clone + Display> TokenCache<T, E> {
    /// An empty cache.
    pub fn new() -> Self {
        Self {
            state: tokio::sync::Mutex::new(State {
                entry: None,
                last_error: None,
            }),
            attempts: AtomicU64::new(0),
        }
    }

    /// The cached value while it is fresh; otherwise the result of `refresh`, stored on
    /// success. The lock is held across `refresh`, so callers that arrived meanwhile wait for
    /// it and share its outcome, success or failure (single flight). A failed refresh is not
    /// cached: a caller arriving afterwards retries. When a refresh fails but the cached value
    /// has not expired yet, that value is served (with a WARN log); otherwise the error is
    /// returned.
    pub async fn get_or_refresh<F, Fut>(&self, refresh: F) -> Result<T, E>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Fetched<T>, E>>,
    {
        let seen = self.attempts.load(Ordering::SeqCst);
        let mut state = self.state.lock().await;
        if let Some(value) = state.fresh() {
            return Ok(value);
        }
        if self.attempts.load(Ordering::SeqCst) != seen
            && let Some(err) = state.last_error.clone()
        {
            return state.failed(err);
        }
        let outcome = refresh().await;
        self.attempts.fetch_add(1, Ordering::SeqCst);
        match outcome {
            Ok(fetched) => {
                let value = fetched.value.clone();
                state.entry = Some(fetched);
                state.last_error = None;
                Ok(value)
            }
            Err(err) => {
                state.last_error = Some(err.clone());
                state.failed(err)
            }
        }
    }

    /// Drops the cached value if `is_stale` accepts it. A caller whose credential was rejected
    /// passes a check against that credential, so a fresher one stored since is kept.
    pub async fn invalidate_if(&self, is_stale: impl FnOnce(&T) -> bool) {
        let mut state = self.state.lock().await;
        if state
            .entry
            .as_ref()
            .is_some_and(|entry| is_stale(&entry.value))
        {
            state.entry = None;
        }
    }
}
