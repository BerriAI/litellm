//! Reading a stream on after its reader left, so the usage the provider reports at its end is still
//! counted. A route asks for it through [`Protocol::detached_drain`](crate::protocol::Protocol::detached_drain).
//! Every host claims a [`DrainSlot`] for each stream it reads on, so one limit covers them all.

use std::{
    future::Future,
    pin::Pin,
    sync::atomic::{AtomicUsize, Ordering},
    task::{Context, Poll},
    time::Duration,
};

use futures_util::{Stream, StreamExt};
use tokio::{
    runtime::Handle,
    sync::{Notify, futures::Notified},
};

use crate::protocol::DetachedDrain;

static RUNNING: AtomicUsize = AtomicUsize::new(0);
static STOP: Notify = Notify::const_new();

/// Closes every stream read on now, so each call ends with what was read of it. A shutdown runs
/// this while it can still wait for those calls to be logged.
pub fn stop_all() {
    STOP.notify_waiters();
}

/// One of the streams read on at once, from when it is claimed until it is dropped.
struct Running;

impl Drop for Running {
    fn drop(&mut self) {
        RUNNING.fetch_sub(1, Ordering::AcqRel);
    }
}

/// The right to read one stream on.
pub struct DrainSlot {
    timeout: Duration,
    running: Running,
    /// Hears [`stop_all`] from when the slot is claimed, polled or not.
    stopped: Notified<'static>,
}

impl DetachedDrain {
    /// `None` when `limit` streams are already read on.
    pub fn claim(self) -> Option<DrainSlot> {
        RUNNING
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |running| {
                (running < self.limit).then_some(running + 1)
            })
            .inspect_err(|running| {
                tracing::warn!(
                    running,
                    limit = self.limit,
                    "no detached drain slot is free, so a stream whose client left is closed"
                );
            })
            .ok()
            .map(|_| DrainSlot {
                timeout: self.timeout,
                running: Running,
                stopped: STOP.notified(),
            })
    }
}

impl DrainSlot {
    /// What `read` ends with, or `None` when the drain's timeout passes or [`stop_all`] runs first
    /// and `read` is dropped.
    pub async fn run<F: Future>(self, read: F) -> Option<F::Output> {
        let Self {
            timeout,
            running: _running,
            stopped,
        } = self;
        let read = tokio::time::timeout(timeout, read);
        tokio::select! {
            biased;
            read = read => read
                .inspect_err(|_| {
                    tracing::warn!(
                        ?timeout,
                        "a stream whose client left was still open at the drain timeout, so it is closed"
                    );
                })
                .ok(),
            () = stopped => None,
        }
    }
}

/// A stream that is read on to its end, as `drain` allows, once its reader drops it. What watches
/// `stream` from inside sees the whole of it, and sees it dropped only where the drain gives up.
pub struct ReadOn<S: Stream + Unpin + Send + 'static> {
    stream: Option<S>,
    drain: Option<DetachedDrain>,
}

impl<S: Stream + Unpin + Send + 'static> ReadOn<S> {
    /// With no `drain`, `stream` is dropped with its reader.
    pub fn new(stream: S, drain: Option<DetachedDrain>) -> Self {
        Self {
            stream: Some(stream),
            drain,
        }
    }
}

impl<S: Stream + Unpin + Send + 'static> Stream for ReadOn<S> {
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<S::Item>> {
        let Some(stream) = self.stream.as_mut() else {
            return Poll::Ready(None);
        };
        let polled = std::task::ready!(stream.poll_next_unpin(cx));
        if polled.is_none() {
            self.stream = None;
        }
        Poll::Ready(polled)
    }
}

impl<S: Stream + Unpin + Send + 'static> Drop for ReadOn<S> {
    fn drop(&mut self) {
        let Some((mut stream, drain)) = self.stream.take().zip(self.drain) else {
            return;
        };
        let Ok(runtime) = Handle::try_current() else {
            return;
        };
        let Some(slot) = drain.claim() else {
            return;
        };
        litellm_call_scope::spawn_in_call_on(
            &runtime,
            slot.run(async move { while stream.next().await.is_some() {} }),
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use futures_util::{FutureExt, stream};
    use parking_lot::Mutex;
    use rstest::rstest;
    use tokio::sync::oneshot;

    use super::*;

    const FOREVER: Duration = Duration::from_secs(3600);

    /// What a stream was read as, told once it is dropped.
    struct Told {
        read: Arc<Mutex<Vec<u8>>>,
        dropped: Option<oneshot::Sender<Vec<u8>>>,
    }

    impl Drop for Told {
        fn drop(&mut self) {
            if let Some(dropped) = self.dropped.take() {
                let _ = dropped.send(self.read.lock().clone());
            }
        }
    }

    /// `chunks`, then nothing more ever when the provider `stalls`.
    fn upstream(
        chunks: &'static [u8],
        stalls: bool,
    ) -> (
        impl Stream<Item = u8> + Unpin + Send + 'static,
        oneshot::Receiver<Vec<u8>>,
    ) {
        let (dropped, read_when_dropped) = oneshot::channel();
        let told = Told {
            read: Arc::default(),
            dropped: Some(dropped),
        };
        let rest = if stalls {
            stream::pending().boxed()
        } else {
            stream::empty().boxed()
        };
        let watched = stream::iter(chunks.iter().copied())
            .chain(rest)
            .inspect(move |chunk| told.read.lock().push(*chunk));
        (watched, read_when_dropped)
    }

    #[rstest]
    #[case::read_on(Some(DetachedDrain { timeout: FOREVER, limit: usize::MAX }), false, vec![1, 2, 3])]
    #[case::a_stalled_provider_is_given_up_on(
        Some(DetachedDrain { timeout: FOREVER, limit: usize::MAX }),
        true,
        vec![1, 2, 3]
    )]
    #[case::no_drain(None, false, vec![1])]
    #[case::no_free_slot(Some(DetachedDrain { timeout: FOREVER, limit: 1 }), false, vec![1])]
    #[tokio::test(start_paused = true)]
    async fn a_stream_its_reader_drops_is_read_on_as_its_drain_allows(
        #[case] drain: Option<DetachedDrain>,
        #[case] stalls: bool,
        #[case] expected: Vec<u8>,
    ) {
        let _another = DetachedDrain {
            timeout: FOREVER,
            limit: usize::MAX,
        }
        .claim();
        let (stream, read_when_dropped) = upstream(&[1, 2, 3], stalls);
        let mut reader = ReadOn::new(stream, drain);
        assert_eq!(reader.next().await, Some(1));

        drop(reader);

        assert_eq!(read_when_dropped.await.unwrap(), expected);
    }

    #[rstest]
    #[tokio::test]
    async fn a_shutdown_closes_the_streams_read_on() {
        let drain = DetachedDrain {
            timeout: FOREVER,
            limit: usize::MAX,
        };
        let (stream, read_when_dropped) = upstream(&[1, 2, 3], true);
        let mut reader = ReadOn::new(stream, Some(drain));
        assert_eq!(reader.next().await, Some(1));
        drop(reader);
        tokio::task::yield_now().await;

        stop_all();

        assert_eq!(read_when_dropped.await.unwrap(), vec![1, 2, 3]);
    }

    #[rstest]
    #[tokio::test]
    async fn a_stream_read_to_its_end_is_dropped_there() {
        let drain = DetachedDrain {
            timeout: FOREVER,
            limit: usize::MAX,
        };
        let (stream, read_when_dropped) = upstream(&[1, 2], false);
        let mut reader = ReadOn::new(stream, Some(drain));

        while reader.next().await.is_some() {}

        assert_eq!(
            read_when_dropped.now_or_never().unwrap().unwrap(),
            vec![1, 2]
        );
    }
}
