use std::{fmt, io::Write};

use litellm_util::redaction::{REDACTED, SecretRedactor};
use regex::Regex;
use serde_json::{Map, Value};
use tracing::{
    Event, Subscriber,
    field::{Field, Visit},
    span::{Attributes, Id, Record},
};
use tracing_subscriber::{Layer, fmt::MakeWriter, layer::Context, registry::LookupSpan};

/// Library targets whose session ids (uuid text) are never written whole: the MCP transport library
/// logs the id of every session it opens, which is the bearer handle of the downstream session.
const SESSION_ID_TARGET_PREFIX: &str = "rmcp";

/// A uuid in its canonical text form, the shape of every session id the transport library mints.
pub(crate) const SESSION_ID_PATTERN: &str =
    r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b";

fn is_session_id_target(target: &str) -> bool {
    target == SESSION_ID_TARGET_PREFIX
        || target
            .strip_prefix(SESSION_ID_TARGET_PREFIX)
            .is_some_and(|rest| rest.starts_with("::"))
}

pub(crate) struct RedactJsonLayer<W> {
    pub(crate) redactor: SecretRedactor,
    pub(crate) session_id: Regex,
    pub(crate) writer: W,
}

/// Redacted fields of one span, kept in its extensions between `on_new_span` and `on_record`.
struct SpanFields(Map<String, Value>);

/// Collects event or span fields; every string passes through the redactor keyed by field name,
/// and a redaction failure becomes `REDACTED` (fail closed).
struct FieldVisitor<'a> {
    redactor: &'a SecretRedactor,
    /// Set for records of a target that logs session ids: every uuid in them becomes `REDACTED`.
    session_id: Option<&'a Regex>,
    message: Option<String>,
    fields: Map<String, Value>,
}

impl<'a> FieldVisitor<'a> {
    fn new(redactor: &'a SecretRedactor, session_id: Option<&'a Regex>) -> Self {
        Self {
            redactor,
            session_id,
            message: None,
            fields: Map::new(),
        }
    }

    fn scrub_session_ids(&self, text: String) -> String {
        match self.session_id {
            Some(pattern) => pattern.replace_all(&text, REDACTED).into_owned(),
            None => text,
        }
    }

    fn redact(&self, key: &str, text: &str) -> String {
        let redacted = self
            .redactor
            .try_redact_structured(Some(key), text)
            .unwrap_or_else(|_| REDACTED.to_owned());
        self.scrub_session_ids(redacted)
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
            self.message = Some(self.scrub_session_ids(redacted));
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
    fn session_id_filter(&self, target: &str) -> Option<&Regex> {
        is_session_id_target(target).then_some(&self.session_id)
    }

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
        let mut visitor = FieldVisitor::new(
            &self.redactor,
            self.session_id_filter(attrs.metadata().target()),
        );
        attrs.record(&mut visitor);
        span.extensions_mut().insert(SpanFields(visitor.fields));
    }

    fn on_record(&self, id: &Id, values: &Record<'_>, ctx: Context<'_, S>) {
        let Some(span) = ctx.span(id) else { return };
        let mut visitor = FieldVisitor::new(
            &self.redactor,
            ctx.span(id)
                .and_then(|span| self.session_id_filter(span.metadata().target())),
        );
        values.record(&mut visitor);
        if let Some(stored) = span.extensions_mut().get_mut::<SpanFields>() {
            stored.0.extend(visitor.fields);
        }
    }

    fn on_event(&self, event: &Event<'_>, ctx: Context<'_, S>) {
        let metadata = event.metadata();
        let mut visitor =
            FieldVisitor::new(&self.redactor, self.session_id_filter(metadata.target()));
        event.record(&mut visitor);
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
