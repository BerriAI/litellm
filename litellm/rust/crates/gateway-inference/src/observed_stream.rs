//! One pass over a stream's SSE blocks for everything that watches it. Each watcher is a
//! [`Stage`] on one [`ObservedStream`] instead of a stream adapter of its own, so a block is read
//! into its [`Reading`] once whatever number of stages read it, and a stream that no stage reads
//! is not read at all.
//!
//! A stage hears each block before the block goes on, and what it reports is awaited before then,
//! in the order the stages were added: pushing `a` and then `b` calls `a`, then `b`, and awaits
//! `a`'s report before `b`'s. A stream dropped before its end drops what it reads from first, so
//! a meter inside has settled, and then each stage hears it was dropped.

use std::{
    collections::VecDeque,
    pin::Pin,
    task::{Context, Poll, ready},
};

use futures_util::{
    Stream, StreamExt,
    future::BoxFuture,
    stream::{self, BoxStream},
};
use litellm_framer::sse::SseBlock;

use crate::stream_event::{Read, Reading};

/// What a stage tells once it knows how the stream went, awaited before the stream goes on.
pub(crate) type Report = BoxFuture<'static, ()>;

/// One watcher of a stream.
pub(crate) trait Stage<E>: Send + 'static {
    /// Whether the stage reads the blocks' events, which the stream then reads for it.
    fn reads(&self) -> bool;

    /// A block arrived. `reading` is its event as it arrived, read when the block carries one and
    /// a stage reads. A stage may change the block for the stages after it and the client.
    fn block(&mut self, block: &mut SseBlock, reading: Option<&Reading>) -> Option<Report>;

    /// The stream broke with `error`, which goes on after any report.
    fn broke(&mut self, _error: &E) -> Option<Report> {
        None
    }

    /// The stream ran to its end.
    fn on_end(&mut self) -> Option<Report> {
        None
    }

    /// The stream was dropped, after what it read from was. A report is spawned in the call.
    fn on_drop(&mut self) -> Option<Report> {
        None
    }
}

/// A stage that calls its function on each block that arrives, without reading the events or
/// reporting.
pub(crate) struct BlockWatcher<F>(F);

impl<F: FnMut(&SseBlock) + Send + 'static> BlockWatcher<F> {
    /// The stage that calls `watch` on each block. Taking `watch` here, under its bound, lets a
    /// closure be read as taking a block of any lifetime.
    pub(crate) fn new(watch: F) -> Self {
        Self(watch)
    }
}

impl<E, F: FnMut(&SseBlock) + Send + 'static> Stage<E> for BlockWatcher<F> {
    fn reads(&self) -> bool {
        false
    }

    fn block(&mut self, block: &mut SseBlock, _: Option<&Reading>) -> Option<Report> {
        (self.0)(block);
        None
    }
}

/// `blocks` with the stages that watch them.
pub struct ObservedStream<E: Send + 'static> {
    blocks: BoxStream<'static, Result<SseBlock, E>>,
    read: Read,
    reads: bool,
    stages: Vec<Box<dyn Stage<E>>>,
    /// What the stages reported of the last item, awaited before it goes on.
    reporting: VecDeque<Report>,
    held: Option<Option<Result<SseBlock, E>>>,
    ended: bool,
}

impl<E: Send + 'static> ObservedStream<E> {
    pub(crate) fn new(blocks: BoxStream<'static, Result<SseBlock, E>>, read: Read) -> Self {
        Self {
            blocks,
            read,
            reads: false,
            stages: Vec::new(),
            reporting: VecDeque::new(),
            held: None,
            ended: false,
        }
    }

    #[cfg(test)]
    pub(crate) fn with(mut self, stage: impl Stage<E>) -> Self {
        self.push_stage(stage);
        self
    }

    /// Adds `stage` after the others. It hears the blocks read from here on, so a stage added once
    /// the stream is being read misses what was read before.
    pub(crate) fn push_stage(&mut self, stage: impl Stage<E>) {
        self.reads |= stage.reads();
        self.stages.push(Box::new(stage));
    }

    /// What reads this stream's events.
    pub(crate) fn read(&self) -> Read {
        self.read
    }

    /// This stream, with nothing left in its place.
    pub(crate) fn take(&mut self) -> Self {
        let read = self.read;
        std::mem::replace(self, Self::new(stream::empty().boxed(), read))
    }

    fn process_block(&mut self, item: &mut Option<Result<SseBlock, E>>) {
        let reporting = &mut self.reporting;
        match item {
            Some(Ok(block)) => {
                let reading = self
                    .reads
                    .then(|| block.event.as_ref().map(|event| (self.read)(&event.data)))
                    .flatten();
                reporting.extend(
                    self.stages
                        .iter_mut()
                        .filter_map(|stage| stage.block(block, reading.as_ref())),
                );
            }
            Some(Err(error)) => {
                reporting.extend(
                    self.stages
                        .iter_mut()
                        .filter_map(|stage| stage.broke(error)),
                );
            }
            None => reporting.extend(self.stages.iter_mut().filter_map(|stage| stage.on_end())),
        }
    }
}

/// Nothing of an `ObservedStream` is pinned: it polls what it holds through boxes.
impl<E: Send + 'static> Unpin for ObservedStream<E> {}

impl<E: Send + 'static> Stream for ObservedStream<E> {
    type Item = Result<SseBlock, E>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            while let Some(report) = this.reporting.front_mut() {
                ready!(report.as_mut().poll(cx));
                this.reporting.pop_front();
            }
            if let Some(item) = this.held.take() {
                this.ended = item.is_none();
                return Poll::Ready(item);
            }
            if this.ended {
                return Poll::Ready(None);
            }
            let mut item = ready!(this.blocks.poll_next_unpin(cx));
            this.process_block(&mut item);
            if this.reporting.is_empty() {
                this.ended = item.is_none();
                return Poll::Ready(item);
            }
            this.held = Some(item);
        }
    }
}

impl<E: Send + 'static> Drop for ObservedStream<E> {
    fn drop(&mut self) {
        drop(std::mem::replace(&mut self.blocks, stream::empty().boxed()));
        let reporting = std::mem::take(&mut self.reporting);
        let reports: Vec<Report> = self
            .stages
            .iter_mut()
            .filter_map(|stage| stage.on_drop())
            .collect();
        if reporting.is_empty() && reports.is_empty() {
            return;
        }
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        // A stage that told its report before the drop has nothing left to tell when dropped, so
        // what the stages reported of the last item is still awaited, in order.
        if !reporting.is_empty() {
            litellm_call_scope::spawn_in_call_on(&runtime, async move {
                for report in reporting {
                    report.await;
                }
            });
        }
        for report in reports {
            litellm_call_scope::spawn_in_call_on(&runtime, report);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use futures_util::stream;
    use litellm_framer::sse;
    use parking_lot::Mutex;

    use super::*;
    use crate::messages::read_event;

    struct Logged {
        name: &'static str,
        log: Arc<Mutex<Vec<String>>>,
    }

    impl Stage<()> for Logged {
        fn reads(&self) -> bool {
            true
        }

        fn block(&mut self, _: &mut SseBlock, reading: Option<&Reading>) -> Option<Report> {
            let entry = format!("{} {:?}", self.name, reading.map(|reading| &reading.kind));
            let log = self.log.clone();
            Some(Box::pin(async move { log.lock().push(entry) }))
        }

        fn on_end(&mut self) -> Option<Report> {
            let entry = format!("{} ended", self.name);
            let log = self.log.clone();
            Some(Box::pin(async move { log.lock().push(entry) }))
        }
    }

    fn blocks(events: &[&'static str]) -> BoxStream<'static, Result<SseBlock, ()>> {
        let chunks = events
            .iter()
            .map(|data| Ok(bytes::Bytes::from(format!("data: {data}\n\n"))))
            .collect::<Vec<_>>();
        sse::blocks(stream::iter(chunks)).boxed()
    }

    /// Each stage hears each block in the order the stages were added, and its report is awaited
    /// before the block goes on.
    #[rstest::rstest]
    #[tokio::test]
    async fn stages_hear_each_block_in_order_before_it_goes_on() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let blocks = blocks(&[
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}"#,
        ]);
        let mut observed = ObservedStream::new(blocks, read_event)
            .with(Logged {
                name: "first",
                log: log.clone(),
            })
            .with(Logged {
                name: "second",
                log: log.clone(),
            });

        assert!(observed.next().await.is_some());
        assert_eq!(*log.lock(), ["first Some(Content)", "second Some(Content)"]);
        assert!(observed.next().await.is_none());
        assert!(observed.next().await.is_none());
        assert_eq!(log.lock()[2..], ["first ended", "second ended"]);
    }

    struct Waiting {
        release: Option<tokio::sync::oneshot::Receiver<()>>,
        log: Arc<Mutex<Vec<String>>>,
    }

    impl Stage<()> for Waiting {
        fn reads(&self) -> bool {
            false
        }

        fn block(&mut self, _: &mut SseBlock, _: Option<&Reading>) -> Option<Report> {
            None
        }

        fn on_end(&mut self) -> Option<Report> {
            let release = self.release.take()?;
            let log = self.log.clone();
            Some(Box::pin(async move {
                let _ = release.await;
                log.lock().push("waiting ended".to_owned());
            }))
        }
    }

    /// A stream dropped while a stage's report is awaited still delivers that report and the
    /// ones queued behind it, since those stages have nothing left to tell when dropped.
    #[rstest::rstest]
    #[tokio::test]
    async fn reports_queued_when_the_stream_is_dropped_are_still_delivered() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let (release, released) = tokio::sync::oneshot::channel();
        let mut observed = ObservedStream::new(blocks(&[]), read_event)
            .with(Waiting {
                release: Some(released),
                log: log.clone(),
            })
            .with(Logged {
                name: "behind",
                log: log.clone(),
            });

        let next =
            tokio::time::timeout(std::time::Duration::from_millis(20), observed.next()).await;
        assert!(next.is_err(), "the end waits on the first stage's report");
        drop(observed);
        release.send(()).unwrap();
        for _ in 0..100 {
            if log.lock().len() == 2 {
                break;
            }
            tokio::task::yield_now().await;
        }

        assert_eq!(*log.lock(), ["waiting ended", "behind ended"]);
    }

    /// A stream no stage reads leaves its events unread.
    #[rstest::rstest]
    #[tokio::test]
    async fn a_stream_no_stage_reads_is_not_read() {
        fn unread(_: &str) -> Reading {
            panic!("no stage reads the events")
        }
        let seen = Arc::new(Mutex::new(0));
        let counting = seen.clone();
        let blocks = blocks(&[r#"{"type":"ping"}"#]);
        let mut observed = ObservedStream::new(blocks, unread);
        observed.push_stage(BlockWatcher::new(move |_| *counting.lock() += 1));

        assert_eq!(observed.collect::<Vec<_>>().await.len(), 1);
        assert_eq!(*seen.lock(), 1);
    }
}
