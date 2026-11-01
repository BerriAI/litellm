//! Captures the fields of closed `tracing` spans, for assertions on span-borne measurements
//! (for example statement counts of a transaction).

use std::collections::BTreeMap;
use std::fmt::Debug;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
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

type Closed = Arc<Mutex<Vec<(String, Fields)>>>;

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
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((span.name().to_owned(), fields));
        }
    }
}

/// Thread-local subscriber that records the fields of every span closed on the installing
/// thread, until the value is dropped. Use it on a current-thread runtime or a plain `#[test]`:
/// spans closed on other threads are not seen.
pub struct SpanCapture {
    closed: Closed,
    _guard: tracing::subscriber::DefaultGuard,
}

/// A dispatcher registered for the whole process. While exactly one dispatcher is registered,
/// tracing-core rebuilds callsite interest and the global max level from the *registering
/// thread's* default only; a callsite first hit on another test thread (no-op default) then
/// caches `never` and sets the max level to `OFF`, so the capture's spans are never created.
/// Keeping this second dispatcher alive makes every rebuild consult all live dispatchers.
static PINNED: OnceLock<Dispatch> = OnceLock::new();

impl SpanCapture {
    /// Installs the capturing subscriber for the current thread.
    pub fn install() -> SpanCapture {
        PINNED.get_or_init(|| Dispatch::new(NoSubscriber::default()));
        let closed = Closed::default();
        let subscriber = Registry::default().with(CaptureLayer(Arc::clone(&closed)));
        SpanCapture {
            closed,
            _guard: tracing::dispatcher::set_default(&Dispatch::new(subscriber)),
        }
    }

    /// Fields (rendered as strings) of every closed span called `name`, in closing order.
    pub fn closed(&self, name: &str) -> Vec<Fields> {
        self.closed
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|(span_name, _)| span_name == name)
            .map(|(_, fields)| fields.clone())
            .collect()
    }
}
