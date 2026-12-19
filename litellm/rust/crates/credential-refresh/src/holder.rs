//! The keyed, single-flight holder that applies a [`Policy`] on the request path.

use std::{future::Future, hash::Hash, sync::Arc, time::SystemTime};

use moka::sync::Cache;

use crate::{Error, Expires, Policy, Standing};

pub type Clock = Arc<dyn Fn() -> SystemTime + Send + Sync>;

/// Where a credential comes from. A source only fetches: it never caches, sleeps, or looks at
/// an expiry.
pub trait Source: Sync {
    type Value;
    type Error;

    fn fetch(&self) -> impl Future<Output = Result<Self::Value, Self::Error>> + Send;
}

impl<F, Fut, V, E> Source for F
where
    F: Fn() -> Fut + Sync,
    Fut: Future<Output = Result<V, E>> + Send,
{
    type Value = V;
    type Error = E;

    fn fetch(&self) -> impl Future<Output = Result<V, E>> + Send {
        self()
    }
}

struct Held<V> {
    value: V,
    obtained_at: SystemTime,
    checked_at: SystemTime,
}

struct Slot<V> {
    held: parking_lot::Mutex<Option<Held<V>>>,
    flight: tokio::sync::Mutex<()>,
}

enum Usable<V> {
    Serve(V),
    RefreshDue(V),
    Nothing,
}

/// Credentials held per key and refreshed as the [`Policy`] says.
///
/// `Fresh` serves the held credential. `Stale` asks the source at most once per recheck gap and
/// keeps the held credential when the fetch fails or answers one that has already expired.
/// `Expired`, or nothing held, asks the source and fails only when the fetch fails or answers a
/// credential that has already expired. Any other answer replaces what is held. One caller per key fetches at a time. The others wait for it when
/// they have nothing usable, and are served the held credential when they do.
#[derive(Clone)]
pub struct Holder<K, V> {
    policy: Policy,
    clock: Clock,
    slots: Cache<K, Arc<Slot<V>>>,
}

impl<K, V> std::fmt::Debug for Holder<K, V> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Holder")
            .field("policy", &self.policy)
            .finish_non_exhaustive()
    }
}

impl<K, V> Holder<K, V>
where
    K: Hash + Eq + Clone + Send + Sync + 'static,
    V: Expires + Clone + Send + Sync + 'static,
{
    /// A holder for up to `capacity` keys, on the system clock.
    pub fn new(policy: Policy, capacity: u64) -> Self {
        Self {
            policy,
            clock: Arc::new(SystemTime::now),
            slots: Cache::builder().max_capacity(capacity).build(),
        }
    }

    pub fn with_clock(self, clock: Clock) -> Self {
        Self { clock, ..self }
    }

    /// The holder's clock, for a source that turns a lifetime into an expiry.
    pub fn now(&self) -> SystemTime {
        (self.clock)()
    }

    pub fn invalidate(&self, key: &K) {
        self.slots.invalidate(key);
    }

    pub async fn get<S>(&self, key: &K, source: &S) -> Result<V, Error<S::Error>>
    where
        S: Source<Value = V>,
        S::Error: std::error::Error + 'static,
    {
        let slot = self.slots.get_with_by_ref(key, || {
            Arc::new(Slot {
                held: parking_lot::Mutex::new(None),
                flight: tokio::sync::Mutex::new(()),
            })
        });
        let _flight = match self.usable(&slot) {
            Usable::Serve(value) => return Ok(value),
            Usable::RefreshDue(value) => match slot.flight.try_lock() {
                Ok(flight) => flight,
                Err(_) => return Ok(value),
            },
            Usable::Nothing => slot.flight.lock().await,
        };
        if let Usable::Serve(value) = self.usable(&slot) {
            return Ok(value);
        }
        let fetched = source.fetch().await;
        self.settle(&slot, fetched)
    }

    fn standing(&self, held: &Held<V>, now: SystemTime) -> Standing {
        self.policy
            .standing(held.obtained_at, held.value.expires_at(), now)
    }

    fn usable(&self, slot: &Slot<V>) -> Usable<V> {
        let now = self.now();
        let held = slot.held.lock();
        let Some(held) = held.as_ref() else {
            return Usable::Nothing;
        };
        match self.standing(held, now) {
            Standing::Fresh => Usable::Serve(held.value.clone()),
            Standing::Stale if now < held.checked_at + self.policy.recheck() => {
                Usable::Serve(held.value.clone())
            }
            Standing::Stale => Usable::RefreshDue(held.value.clone()),
            Standing::Expired => Usable::Nothing,
        }
    }

    fn settle<E>(&self, slot: &Slot<V>, fetched: Result<V, E>) -> Result<V, Error<E>>
    where
        E: std::error::Error + 'static,
    {
        let now = self.now();
        let mut held = slot.held.lock();
        let kept = held
            .take()
            .filter(|held| self.standing(held, now) != Standing::Expired)
            .map(|held| Held {
                checked_at: now,
                ..held
            });
        let fetched = fetched.map(|value| Held {
            value,
            obtained_at: now,
            checked_at: now,
        });
        let (next, served) = match (fetched, kept) {
            (Ok(fetched), _) if self.standing(&fetched, now) != Standing::Expired => {
                let value = fetched.value.clone();
                (Some(fetched), Ok(value))
            }
            (Ok(_), Some(kept)) => {
                let value = kept.value.clone();
                (Some(kept), Ok(value))
            }
            (Ok(_), None) => (None, Err(Error::Expired)),
            (Err(error), Some(kept)) => {
                tracing::warn!(
                    error = %litellm_error::Report::new(&error),
                    "refreshing a credential failed, the held one is used until it expires"
                );
                let value = kept.value.clone();
                (Some(kept), Ok(value))
            }
            (Err(error), None) => (None, Err(Error::Source(error))),
        };
        *held = next;
        served
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    type Dated = (u32, Option<SystemTime>);

    #[derive(Debug, PartialEq, thiserror::Error)]
    #[error("the source is down")]
    struct Down;

    #[rstest]
    #[tokio::test]
    async fn an_invalidated_key_is_fetched_again_and_other_keys_are_left_alone() {
        let holder: Holder<&'static str, Dated> = Holder::new(Policy::at_expiry(), 8);
        let fetch = |serial: u32| move || async move { Ok::<Dated, Down>((serial, None)) };
        holder.get(&"a", &fetch(1)).await.unwrap();
        holder.get(&"b", &fetch(2)).await.unwrap();

        holder.invalidate(&"a");

        assert_eq!(holder.get(&"a", &fetch(3)).await, Ok((3, None)));
        assert_eq!(holder.get(&"b", &fetch(4)).await, Ok((2, None)));
    }
}
