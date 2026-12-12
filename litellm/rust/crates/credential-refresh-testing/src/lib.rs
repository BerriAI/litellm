//! The conformance suite every credential holder runs from its own `rstest` suite.
//!
//! An adopter implements [`Subject`] over its real refresh path, fed by the [`Script`] and
//! reading time from the supplied clock, then runs [`check`] once per [`Case`]. A check panics
//! with the violated rule.

use std::{
    collections::VecDeque,
    future::Future,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, SystemTime},
};

use litellm_credential_refresh::{Clock, Error, Expires, Holder, Policy};

/// What the scripted source answers one fetch with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reply {
    Granted {
        serial: u32,
        expires_at: Option<SystemTime>,
    },
    Failed,
}

/// The replies a source hands out, in order, and how many fetches asked for one.
#[derive(Clone, Default)]
pub struct Script {
    replies: Arc<parking_lot::Mutex<VecDeque<Reply>>>,
    fetches: Arc<AtomicUsize>,
}

impl std::fmt::Debug for Script {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Script")
            .field("fetches", &self.fetches())
            .finish_non_exhaustive()
    }
}

impl Script {
    /// A script that answers `replies` in order, for an adopter's own tests.
    pub fn scripted(replies: impl IntoIterator<Item = Reply>) -> Self {
        let script = Self::default();
        script.queue(replies);
        script
    }

    fn queue(&self, replies: impl IntoIterator<Item = Reply>) {
        self.replies.lock().extend(replies);
    }

    /// The next reply, for a source that answers from a synchronous callback.
    pub fn pop(&self) -> Reply {
        self.fetches.fetch_add(1, Ordering::SeqCst);
        self.replies
            .lock()
            .pop_front()
            .expect("the source was asked more often than the case allows")
    }

    /// The next reply, after yielding once so concurrent callers overlap inside the fetch.
    pub async fn fetch(&self) -> Reply {
        tokio::task::yield_now().await;
        self.pop()
    }

    pub fn fetches(&self) -> usize {
        self.fetches.load(Ordering::SeqCst)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// The source answered a credential that had already expired.
    Expired,
    /// The source failed.
    Source,
}

/// A credential holder under test: the serial of the reply it serves, or why it refused.
pub trait Subject {
    fn get(&self) -> impl Future<Output = Result<u32, Refused>>;
}

#[derive(Debug, thiserror::Error)]
#[error("the scripted source failed")]
pub struct ScriptedFailure;

/// The shared [`Holder`] as a [`Subject`], for an adopter that uses the holder directly or
/// declares only a [`Policy`] and a carrier.
pub struct HolderSubject<V> {
    holder: Holder<(), V>,
    script: Script,
    mint: fn(u32, Option<SystemTime>) -> V,
    serial: fn(&V) -> u32,
}

impl<V: Expires + Clone + Send + Sync + 'static> HolderSubject<V> {
    pub fn new(
        policy: Policy,
        script: Script,
        clock: Clock,
        mint: fn(u32, Option<SystemTime>) -> V,
        serial: fn(&V) -> u32,
    ) -> Self {
        Self {
            holder: Holder::new(policy, 1).with_clock(clock),
            script,
            mint,
            serial,
        }
    }
}

impl<V: Expires + Clone + Send + Sync + 'static> Subject for HolderSubject<V> {
    async fn get(&self) -> Result<u32, Refused> {
        let fetch = || async {
            match self.script.fetch().await {
                Reply::Granted { serial, expires_at } => Ok((self.mint)(serial, expires_at)),
                Reply::Failed => Err(ScriptedFailure),
            }
        };
        match self.holder.get(&(), &fetch).await {
            Ok(value) => Ok((self.serial)(&value)),
            Err(Error::Expired) => Err(Refused::Expired),
            Err(Error::Source(ScriptedFailure)) => Err(Refused::Source),
        }
    }
}

/// One rule every credential holder keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::VariantArray)]
pub enum Case {
    /// A fresh credential is served without asking the source.
    Fresh,
    /// A stale credential is replaced by a fresher fetch.
    StaleFresherFetch,
    /// A stale credential is served when the source answers the same one again.
    StaleSameFetch,
    /// A stale credential is served when the source fails.
    StaleFailedFetch,
    /// A stale credential is served when the source answers one that has already expired.
    StaleExpiredFetch,
    /// Requests for a stale credential ask the source at most once per recheck gap.
    StaleBurst,
    /// An expired credential is replaced by a fresh fetch.
    ExpiredFreshFetch,
    /// An expired credential and an expired fetch are refused.
    ExpiredExpiredFetch,
    /// An expired credential and a failed fetch are refused.
    ExpiredFailedFetch,
    /// A credential with no expiry is held until the policy says to refresh it.
    Undated,
    /// Concurrent callers with nothing held share one fetch.
    ConcurrentCold,
}

const LIFETIME: Duration = Duration::from_secs(480);

struct Bench<S> {
    policy: Policy,
    now: Arc<parking_lot::Mutex<SystemTime>>,
    script: Script,
    subject: S,
    issued_at: SystemTime,
}

impl<S: Subject> Bench<S> {
    fn new(policy: Policy, build: impl FnOnce(Script, Clock) -> S) -> Self {
        let issued_at = SystemTime::UNIX_EPOCH + Duration::from_secs(1_800_000_000);
        let now = Arc::new(parking_lot::Mutex::new(issued_at));
        let script = Script::default();
        let reading = now.clone();
        let subject = build(script.clone(), Arc::new(move || *reading.lock()));
        Self {
            policy,
            now,
            script,
            subject,
            issued_at,
        }
    }

    fn expires_at(&self) -> SystemTime {
        self.issued_at + LIFETIME
    }

    fn first(&self) -> Reply {
        Reply::Granted {
            serial: 1,
            expires_at: Some(self.expires_at()),
        }
    }

    fn set_now(&self, now: SystemTime) {
        *self.now.lock() = now;
    }

    fn refresh_at(&self) -> SystemTime {
        self.policy
            .refresh_at(self.issued_at, Some(self.expires_at()))
            .expect("a dated credential has a refresh time")
    }

    /// The middle of the band where the first credential is stale.
    fn stale_time(&self) -> SystemTime {
        let band = self
            .expires_at()
            .duration_since(self.refresh_at())
            .unwrap_or_default();
        assert!(
            band > self.policy.recheck() * 2,
            "the policy never calls a credential stale, so this case does not apply to it"
        );
        self.refresh_at() + band / 2
    }

    async fn hold_the_first(&self) {
        self.script.queue([self.first()]);
        assert_eq!(self.subject.get().await, Ok(1), "the first fetch is served");
    }
}

/// Runs `case` against the holder `build` makes over the script and clock it is given.
pub async fn check<S: Subject>(case: Case, policy: Policy, build: impl FnOnce(Script, Clock) -> S) {
    let bench = Bench::new(policy, build);
    match case {
        Case::Fresh => {
            bench.hold_the_first().await;
            bench.set_now(bench.refresh_at() - Duration::from_secs(1));
            assert_eq!(bench.subject.get().await, Ok(1));
            assert_eq!(bench.subject.get().await, Ok(1));
            assert_eq!(
                bench.script.fetches(),
                1,
                "a fresh credential needs no fetch"
            );
        }
        Case::StaleFresherFetch => {
            bench.hold_the_first().await;
            bench.set_now(bench.stale_time());
            bench.script.queue([Reply::Granted {
                serial: 2,
                expires_at: Some(bench.stale_time() + LIFETIME),
            }]);
            assert_eq!(
                bench.subject.get().await,
                Ok(2),
                "a fresher fetch is served"
            );
            assert_eq!(bench.script.fetches(), 2);
        }
        Case::StaleSameFetch => {
            bench.hold_the_first().await;
            bench.set_now(bench.stale_time());
            bench.script.queue([bench.first()]);
            assert_eq!(
                bench.subject.get().await,
                Ok(1),
                "an unexpired credential is served when the source has nothing fresher"
            );
            assert_eq!(
                bench.script.fetches(),
                2,
                "a stale credential asks the source"
            );
        }
        Case::StaleFailedFetch => {
            bench.hold_the_first().await;
            bench.set_now(bench.stale_time());
            bench.script.queue([Reply::Failed]);
            assert_eq!(
                bench.subject.get().await,
                Ok(1),
                "an unexpired credential outlives a failed refresh"
            );
            assert_eq!(
                bench.script.fetches(),
                2,
                "a stale credential asks the source"
            );
        }
        Case::StaleExpiredFetch => {
            bench.hold_the_first().await;
            bench.set_now(bench.stale_time());
            bench.script.queue([Reply::Granted {
                serial: 2,
                expires_at: Some(bench.stale_time()),
            }]);
            assert_eq!(
                bench.subject.get().await,
                Ok(1),
                "an unexpired credential outlives an expired answer"
            );
            assert_eq!(
                bench.script.fetches(),
                2,
                "a stale credential asks the source"
            );
        }
        Case::StaleBurst => {
            bench.hold_the_first().await;
            bench.set_now(bench.stale_time());
            bench.script.queue([bench.first(), bench.first()]);
            let served = futures_util::future::join_all((0..10).map(|_| bench.subject.get())).await;
            assert_eq!(served, vec![Ok(1); 10]);
            assert_eq!(bench.subject.get().await, Ok(1));
            assert_eq!(
                bench.script.fetches(),
                2,
                "requests inside the recheck gap share one fetch"
            );
            bench.set_now(bench.stale_time() + policy.recheck());
            assert_eq!(bench.subject.get().await, Ok(1));
            assert!(
                bench.script.fetches() <= 3,
                "a request after the gap asks the source at most once more"
            );
        }
        Case::ExpiredFreshFetch => {
            bench.hold_the_first().await;
            bench.set_now(bench.expires_at());
            bench.script.queue([Reply::Granted {
                serial: 2,
                expires_at: Some(bench.expires_at() + LIFETIME),
            }]);
            assert_eq!(bench.subject.get().await, Ok(2));
            assert_eq!(bench.script.fetches(), 2);
        }
        Case::ExpiredExpiredFetch => {
            bench.hold_the_first().await;
            bench.set_now(bench.expires_at());
            bench.script.queue([
                Reply::Granted {
                    serial: 2,
                    expires_at: Some(bench.expires_at()),
                },
                Reply::Granted {
                    serial: 3,
                    expires_at: Some(bench.expires_at() + LIFETIME),
                },
            ]);
            assert_eq!(
                bench.subject.get().await,
                Err(Refused::Expired),
                "an expired fetch is refused"
            );
            assert_eq!(
                bench.subject.get().await,
                Ok(3),
                "a refusal is not held against the next request"
            );
        }
        Case::ExpiredFailedFetch => {
            bench.hold_the_first().await;
            bench.set_now(bench.expires_at());
            bench.script.queue([
                Reply::Failed,
                Reply::Granted {
                    serial: 3,
                    expires_at: Some(bench.expires_at() + LIFETIME),
                },
            ]);
            assert_eq!(
                bench.subject.get().await,
                Err(Refused::Source),
                "an expired credential is never served"
            );
            assert_eq!(
                bench.subject.get().await,
                Ok(3),
                "a failure is not held against the next request"
            );
        }
        Case::Undated => {
            let undated = |serial| Reply::Granted {
                serial,
                expires_at: None,
            };
            bench.script.queue([undated(1)]);
            assert_eq!(bench.subject.get().await, Ok(1));
            match policy.refresh_at(bench.issued_at, None) {
                Some(refresh_at) => {
                    bench.set_now(refresh_at - Duration::from_secs(1));
                    assert_eq!(bench.subject.get().await, Ok(1));
                    assert_eq!(bench.script.fetches(), 1, "held until the policy's refresh");
                    bench.set_now(refresh_at);
                    bench.script.queue([undated(2)]);
                    assert_eq!(
                        bench.subject.get().await,
                        Ok(2),
                        "refreshed at the policy's time"
                    );
                    bench.set_now(refresh_at + policy.recheck());
                    assert_eq!(bench.subject.get().await, Ok(2));
                    assert_eq!(bench.script.fetches(), 2, "the refresh restarts the hold");
                }
                None => {
                    bench.set_now(bench.issued_at + LIFETIME * 24 * 365);
                    assert_eq!(bench.subject.get().await, Ok(1));
                    assert_eq!(bench.script.fetches(), 1, "held for good");
                }
            }
        }
        Case::ConcurrentCold => {
            bench.script.queue([bench.first()]);
            let served = futures_util::future::join_all((0..50).map(|_| bench.subject.get())).await;
            assert_eq!(served, vec![Ok(1); 50]);
            assert_eq!(
                bench.script.fetches(),
                1,
                "concurrent callers share one fetch"
            );
        }
    }
}
