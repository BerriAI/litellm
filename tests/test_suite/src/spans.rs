//! Thread-local `tracing` capture for tests: `set_thread_default` installs any capturing
//! subscriber safely under parallel tests, and `SpanCapture` records the fields of closed spans
//! for assertions on span-borne measurements (for example statement counts of a transaction).

use std::collections::BTreeMap;
use std::fmt::Debug;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::subscriber::DefaultGuard;
use tracing::subscriber::NoSubscriber;
use tracing::{Dispatch, Subscriber};
use tracing_subscriber::layer::{Context, SubscriberExt};
use tracing_subscriber::registry::LookupSpan;
use tracing_subscriber::{Layer, Registry};

type Fields = BTreeMap<String, String>;

#[derive(Default)]
struct FieldMap(Fields);

impl Visit for FieldMap {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        self.0.insert(field.name().to_owned(), format!("{value:?}"));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.0.insert(field.name().to_owned(), value.to_owned());
    }
}

type Closed = Arc<Mutex<Vec<(String, Fields, Option<String>)>>>;

struct CaptureLayer(Closed);

impl<S> Layer<S> for CaptureLayer
where
    S: Subscriber + for<'a> LookupSpan<'a>,
{
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        let mut fields = FieldMap::default();
        attrs.record(&mut fields);
        if let Some(span) = ctx.span(id) {
            span.extensions_mut().insert(fields);
        }
    }

    fn on_record(&self, id: &Id, values: &Record<'_>, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(id)
            && let Some(fields) = span.extensions_mut().get_mut::<FieldMap>()
        {
            values.record(fields);
        }
    }

    fn on_close(&self, id: Id, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(&id) {
            let fields = span
                .extensions_mut()
                .remove::<FieldMap>()
                .map(|map| map.0)
                .unwrap_or_default();
            self.0.lock().unwrap_or_else(PoisonError::into_inner).push((
                span.name().to_owned(),
                fields,
                span.parent().map(|parent| parent.name().to_owned()),
            ));
        }
    }
}

/// Thread-local subscriber that records the fields of every span closed on the installing
/// thread, until the value is dropped. Use it on a current-thread runtime or a plain `#[test]`:
/// spans closed on other threads are not seen.
pub struct SpanCapture {
    closed: Closed,
    _guard: DefaultGuard,
}

/// A dispatcher alive for the whole process. tracing-core 0.1 recomputes `has_just_one` (live
/// dispatchers <= 1) on every dispatcher registration; while it holds, a callsite first hit on
/// *any* thread caches the interest of that thread's own default only. A test thread with no
/// subscriber then caches `never` for a callsite another test is capturing on its thread (a
/// shared library `error!`, say), and that test's event or span is silently dropped. With this
/// second live dispatcher every registration sees at least two, so interest is always the union
/// over all live dispatchers.
static PINNED: OnceLock<Dispatch> = OnceLock::new();

/// Installs `subscriber` as the current thread's default until the guard is dropped. Every
/// thread-local capture in the suite must use this instead of `tracing::subscriber::set_default`
/// or `with_default`: it pins the process-wide dispatcher first (see `PINNED`).
pub fn set_thread_default<S>(subscriber: S) -> DefaultGuard
where
    S: Subscriber + Send + Sync + 'static,
{
    PINNED.get_or_init(|| Dispatch::new(NoSubscriber::default()));
    tracing::subscriber::set_default(subscriber)
}

impl SpanCapture {
    /// Installs the capturing subscriber for the current thread.
    pub fn install() -> SpanCapture {
        let closed = Closed::default();
        let subscriber = Registry::default().with(CaptureLayer(Arc::clone(&closed)));
        SpanCapture {
            closed,
            _guard: set_thread_default(subscriber),
        }
    }

    /// Fields (rendered as strings) of every closed span called `name`, in closing order.
    pub fn closed(&self, name: &str) -> Vec<Fields> {
        self.closed
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|(span_name, ..)| span_name == name)
            .map(|(_, fields, _)| fields.clone())
            .collect()
    }

    /// The name of the parent span of every closed span called `name` (`None` for a root), in
    /// closing order.
    pub fn parents_of(&self, name: &str) -> Vec<Option<String>> {
        self.closed
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|(span_name, ..)| span_name == name)
            .map(|(.., parent)| parent.clone())
            .collect()
    }
}

type Events = Arc<Mutex<Vec<Fields>>>;

struct EventLayer(Events);

impl<S: Subscriber> Layer<S> for EventLayer {
    fn on_event(&self, event: &tracing::Event<'_>, _ctx: Context<'_, S>) {
        let mut fields = FieldMap::default();
        event.record(&mut fields);
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(fields.0);
    }
}

/// Thread-local subscriber that records every event emitted on the installing thread, until the
/// value is dropped. Same threading limits as `SpanCapture`.
pub struct EventCapture {
    events: Events,
    _guard: DefaultGuard,
}

impl EventCapture {
    pub fn install() -> EventCapture {
        let events = Events::default();
        let subscriber = Registry::default().with(EventLayer(Arc::clone(&events)));
        EventCapture {
            events,
            _guard: set_thread_default(subscriber),
        }
    }

    /// Fields (rendered as strings, `message` included) of every event whose message is `message`.
    pub fn with_message(&self, message: &str) -> Vec<Fields> {
        self.events
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|fields| fields.get("message").is_some_and(|m| m == message))
            .cloned()
            .collect()
    }
}
