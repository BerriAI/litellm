use std::{fmt, io::Write};

use litellm_util::redaction::{REDACTED, SecretRedactor};
use serde_json::{Map, Value};
use tracing::{
    Event, Subscriber,
    field::{Field, Visit},
    span::{Attributes, Id, Record},
};
use tracing_subscriber::{Layer, fmt::MakeWriter, layer::Context, registry::LookupSpan};

pub(crate) struct RedactJsonLayer<W> {
    pub(crate) redactor: SecretRedactor,
    pub(crate) writer: W,
}

/// Redacted fields of one span, kept in its extensions between `on_new_span` and `on_record`.
struct SpanFields(Map<String, Value>);

/// Collects event or span fields; every string passes through the redactor keyed by field name,
/// and a redaction failure becomes `REDACTED` (fail closed).
struct FieldVisitor<'a> {
    redactor: &'a SecretRedactor,
    message: Option<String>,
    fields: Map<String, Value>,
}

impl<'a> FieldVisitor<'a> {
    fn new(redactor: &'a SecretRedactor) -> Self {
        Self {
            redactor,
            message: None,
            fields: Map::new(),
        }
    }

    fn redact(&self, key: &str, text: &str) -> String {
        self.redactor
            .try_redact_structured(Some(key), text)
            .unwrap_or_else(|_| REDACTED.to_owned())
    }

    /// Keeps a number or bool typed unless its key name makes the value a secret.
    fn record_scalar(&mut self, field: &Field, text: String, typed: Value) {
        let redacted = self.redact(field.name(), &text);
        let value = if redacted == text {
            typed
        } else {
            Value::String(redacted)
        };
        self.fields.insert(field.name().to_owned(), value);
    }

    fn record_text(&mut self, field: &Field, text: &str) {
        if field.name() == "message" {
            let redacted = self
                .redactor
                .try_redact(text)
                .unwrap_or_else(|_| REDACTED.to_owned());
            self.message = Some(redacted);
        } else {
            let redacted = self.redact(field.name(), text);
            self.fields
                .insert(field.name().to_owned(), Value::String(redacted));
        }
    }
}

impl Visit for FieldVisitor<'_> {
    fn record_str(&mut self, field: &Field, value: &str) {
        self.record_text(field, value);
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.record_text(field, &format!("{value:?}"));
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.record_scalar(field, value.to_string(), Value::from(value));
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.record_scalar(field, value.to_string(), Value::from(value));
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.record_scalar(field, value.to_string(), Value::from(value));
    }

    fn record_f64(&mut self, field: &Field, value: f64) {
        let typed = serde_json::Number::from_f64(value).map_or(Value::Null, Value::Number);
        self.record_scalar(field, value.to_string(), typed);
    }
}

impl<W> RedactJsonLayer<W> {
    fn write_line(&self, line: &Value)
    where
        W: for<'a> MakeWriter<'a>,
    {
        let mut text = line.to_string();
        text.push('\n');
        if let Err(error) = self.writer.make_writer().write_all(text.as_bytes()) {
            eprintln!("log write failed: {error}");
        }
    }
}

impl<S, W> Layer<S> for RedactJsonLayer<W>
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    W: for<'a> MakeWriter<'a> + 'static,
{
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        let Some(span) = ctx.span(id) else { return };
        let mut visitor = FieldVisitor::new(&self.redactor);
        attrs.record(&mut visitor);
        span.extensions_mut().insert(SpanFields(visitor.fields));
    }

    fn on_record(&self, id: &Id, values: &Record<'_>, ctx: Context<'_, S>) {
        let Some(span) = ctx.span(id) else { return };
        let mut visitor = FieldVisitor::new(&self.redactor);
        values.record(&mut visitor);
        if let Some(stored) = span.extensions_mut().get_mut::<SpanFields>() {
            stored.0.extend(visitor.fields);
        }
    }

    fn on_event(&self, event: &Event<'_>, ctx: Context<'_, S>) {
        let mut visitor = FieldVisitor::new(&self.redactor);
        event.record(&mut visitor);
        let metadata = event.metadata();
        let mut line = Map::new();
        line.insert(
            "timestamp".to_owned(),
            Value::String(jiff::Timestamp::now().to_string()),
        );
        line.insert("level".to_owned(), Value::from(metadata.level().as_str()));
        line.insert("target".to_owned(), Value::from(metadata.target()));
        line.insert(
            "message".to_owned(),
            Value::String(visitor.message.unwrap_or_default()),
        );
        line.insert("fields".to_owned(), Value::Object(visitor.fields));
        if let Some(span) = ctx.event_span(event) {
            let fields = span
                .extensions()
                .get::<SpanFields>()
                .map(|stored| stored.0.clone())
                .unwrap_or_default();
            let mut entry = Map::new();
            entry.insert("name".to_owned(), Value::from(span.name()));
            entry.insert("fields".to_owned(), Value::Object(fields));
            line.insert("span".to_owned(), Value::Object(entry));
        }
        self.write_line(&Value::Object(line));
    }
}
