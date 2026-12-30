//! Flushes the sinks that batch what they log, for the life of the process and across configs.
//!
//! A sink is held under the settings it was built from. A config that builds the same settings
//! takes the sink already held, with its queue, so a reload that changes nothing of a sink drops
//! nothing it still holds. A sink no config holds any more is retired: it is flushed until its
//! queue is empty or its `drain_within` passes, so what a failed upload put back is tried again.
//! Shutdown drains every sink, held and retired, under one deadline.

use std::{
    sync::{Arc, Weak},
    time::Duration,
};

use futures_util::future::BoxFuture;
use litellm_callbacks::ErasedCallback;
use parking_lot::Mutex;
use tokio::{
    sync::{oneshot, watch},
    task::JoinHandle,
    time::Instant,
};

use super::registration::Batching;

/// A callback that queues what it logs.
pub trait BatchedSink: Send + Sync + 'static {
    fn flush(&self) -> BoxFuture<'_, ()>;

    /// How much is still queued, which a flush that fails leaves as it was.
    fn queue_len(&self) -> usize;

    fn callback(self: Arc<Self>) -> Arc<dyn ErasedCallback>;
}

/// What a sink was built from. Two configs that build the same key share one sink.
#[derive(Clone, PartialEq, Eq)]
pub struct SinkKey {
    pub name: &'static str,
    /// Never logged, since the settings may hold a credential.
    pub settings: String,
}

/// A sink for as long as a config holds it. Dropping the last one retires the sink.
pub struct Held {
    key: SinkKey,
    sink: Arc<dyn BatchedSink>,
    _retire: oneshot::Sender<()>,
}

impl Held {
    pub fn callback(&self) -> Arc<dyn ErasedCallback> {
        self.sink.clone().callback()
    }
}

#[derive(Default)]
struct State {
    held: Vec<Weak<Held>>,
    /// The flush task of every sink, held or retired, that has not ended.
    flushing: Vec<JoinHandle<()>>,
}

struct Shared {
    state: Mutex<State>,
    closing: watch::Sender<bool>,
}

#[derive(Clone)]
pub struct FlushSupervisor(Arc<Shared>);

impl Default for FlushSupervisor {
    fn default() -> Self {
        Self(Arc::new(Shared {
            state: Mutex::default(),
            closing: watch::Sender::new(false),
        }))
    }
}

impl FlushSupervisor {
    /// The sink a config still holds under `key`.
    pub fn find_held(&self, key: &SinkKey) -> Option<Arc<Held>> {
        self.0
            .state
            .lock()
            .held
            .iter()
            .filter_map(Weak::upgrade)
            .find(|held| held.key == *key)
    }

    /// Holds `sink` under `key` and starts flushing it as `batching` says.
    pub fn hold(&self, key: SinkKey, sink: Arc<dyn BatchedSink>, batching: Batching) -> Arc<Held> {
        let (retire, retired) = oneshot::channel::<()>();
        let flushing = litellm_call_scope::spawn_detached(flush(
            sink.clone(),
            batching,
            retired,
            self.0.closing.subscribe(),
        ));
        let held = Arc::new(Held {
            key,
            sink,
            _retire: retire,
        });
        let mut state = self.0.state.lock();
        state.held.retain(|held| held.strong_count() > 0);
        state.held.push(Arc::downgrade(&held));
        state.flushing.retain(|flushing| !flushing.is_finished());
        state.flushing.push(flushing);
        held
    }

    /// Waits for the tasks calls spawned, as a served call's success log, so each has queued what
    /// it logs, then drains every sink. Gives up at `deadline`, on all of it together.
    pub async fn close(&self, deadline: Instant) {
        if tokio::time::timeout_at(deadline, litellm_call_scope::wait_until_settled())
            .await
            .is_err()
        {
            tracing::error!("shutdown gave up on the calls still logging");
        }
        self.0.closing.send_replace(true);
        let draining = std::mem::take(&mut self.0.state.lock().flushing);
        let pending = draining.len();
        if tokio::time::timeout_at(deadline, futures_util::future::join_all(draining))
            .await
            .is_err()
        {
            tracing::error!(
                pending,
                "shutdown gave up on draining the batched callbacks"
            );
        }
    }
}

/// Flushes `sink` every `batching.every` until it is retired or the gateway closes, then drains it.
async fn flush(
    sink: Arc<dyn BatchedSink>,
    batching: Batching,
    mut retired: oneshot::Receiver<()>,
    mut closing: watch::Receiver<bool>,
) {
    loop {
        tokio::select! {
            () = tokio::time::sleep(batching.every) => sink.flush().await,
            _ = &mut retired => break,
            () = wait_until_closed(&mut closing) => break,
        }
    }
    let drained = async {
        loop {
            sink.flush().await;
            if sink.queue_len() == 0 {
                return;
            }
            tokio::time::sleep(batching.every.min(RETRY_EVERY)).await;
        }
    };
    if tokio::time::timeout(batching.drain_within, drained)
        .await
        .is_err()
    {
        tracing::error!(
            queued = sink.queue_len(),
            "a batched callback was not drained in time, so what it still queued is dropped"
        );
    }
}

async fn wait_until_closed(closing: &mut watch::Receiver<bool>) {
    drop(closing.wait_for(|closing| *closing).await);
}

/// The longest a drain waits before it flushes again what a failed flush left queued.
const RETRY_EVERY: Duration = Duration::from_secs(1);

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use litellm_callbacks::{Callback, HookInput, HookOutput, Manifest, Selection};
    use rstest::{fixture, rstest};

    use super::*;

    /// A sink holding `queued` records, whose next `failing` flushes send nothing.
    struct Sink {
        manifest: Manifest,
        queued: AtomicUsize,
        failing: AtomicUsize,
    }

    impl Sink {
        fn holding(queued: usize, failing: usize) -> Arc<Self> {
            Arc::new(Self {
                manifest: Manifest {
                    selection: Selection::with_name("sink"),
                    subscriptions: Vec::new(),
                    has_request_state: false,
                },
                queued: AtomicUsize::new(queued),
                failing: AtomicUsize::new(failing),
            })
        }
    }

    impl Callback for Sink {
        type State = ();

        fn manifest(&self) -> &Manifest {
            &self.manifest
        }

        fn handle<'a>(
            &'a self,
            _input: &'a HookInput,
            _state: Option<&'a ()>,
        ) -> BoxFuture<'a, HookOutput> {
            Box::pin(async { Ok(None) })
        }
    }

    impl BatchedSink for Sink {
        fn flush(&self) -> BoxFuture<'_, ()> {
            Box::pin(async {
                let failed = self
                    .failing
                    .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |failing| {
                        failing.checked_sub(1)
                    })
                    .is_ok();
                if !failed {
                    self.queued.store(0, Ordering::SeqCst);
                }
            })
        }

        fn queue_len(&self) -> usize {
            self.queued.load(Ordering::SeqCst)
        }

        fn callback(self: Arc<Self>) -> Arc<dyn ErasedCallback> {
            self
        }
    }

    fn key(settings: &str) -> SinkKey {
        SinkKey {
            name: "sink",
            settings: settings.to_owned(),
        }
    }

    #[fixture]
    fn batching() -> Batching {
        Batching {
            every: Duration::from_secs(3600),
            drain_within: Duration::from_secs(30),
        }
    }

    fn soon() -> Instant {
        Instant::now() + Duration::from_secs(60)
    }

    #[rstest]
    #[tokio::test(start_paused = true)]
    async fn a_config_that_builds_the_same_settings_keeps_the_sink_and_its_queue(
        batching: Batching,
    ) {
        let flushes = FlushSupervisor::default();
        let sink = Sink::holding(3, 0);
        let first = flushes.hold(key("a"), sink.clone(), batching);

        let second = flushes.find_held(&key("a")).unwrap();
        drop(first);
        tokio::time::sleep(Duration::from_secs(60)).await;

        assert!(flushes.find_held(&key("b")).is_none());
        assert_eq!(sink.queue_len(), 3);
        drop(second);
    }

    #[rstest]
    #[case::sent_at_once(0, 0)]
    #[case::sent_once_the_upload_works_again(5, 0)]
    #[case::dropped_when_it_never_works(usize::MAX, 3)]
    #[tokio::test(start_paused = true)]
    async fn a_sink_no_config_holds_is_flushed_until_it_is_empty_or_out_of_time(
        batching: Batching,
        #[case] failing: usize,
        #[case] left: usize,
    ) {
        let flushes = FlushSupervisor::default();
        let sink = Sink::holding(3, failing);

        drop(flushes.hold(key("a"), sink.clone(), batching));
        tokio::time::sleep(batching.drain_within + Duration::from_secs(1)).await;

        assert_eq!(sink.queue_len(), left);
    }

    #[rstest]
    #[tokio::test(start_paused = true)]
    async fn shutdown_drains_what_a_call_queues_after_its_answer(batching: Batching) {
        let flushes = FlushSupervisor::default();
        let sink = Sink::holding(0, 0);
        let _held = flushes.hold(key("a"), sink.clone(), batching);
        let logged = Arc::new(AtomicUsize::new(0));
        let logging = litellm_call_scope::spawn_in_call({
            let (sink, logged) = (sink.clone(), logged.clone());
            async move {
                tokio::time::sleep(Duration::from_secs(1)).await;
                sink.queued.store(1, Ordering::SeqCst);
                logged.store(1, Ordering::SeqCst);
            }
        });

        flushes.close(soon()).await;

        assert_eq!((logged.load(Ordering::SeqCst), sink.queue_len()), (1, 0));
        logging.await.unwrap();
    }

    #[rstest]
    #[tokio::test(start_paused = true)]
    async fn shutdown_gives_up_on_every_sink_at_one_deadline(batching: Batching) {
        let flushes = FlushSupervisor::default();
        let (held, retired) = (Sink::holding(1, usize::MAX), Sink::holding(1, usize::MAX));
        let _held = flushes.hold(key("a"), held, batching);
        drop(flushes.hold(key("b"), retired, batching));
        let started = Instant::now();

        flushes.close(started + Duration::from_secs(5)).await;

        assert!(started.elapsed() < Duration::from_secs(6));
    }
}
