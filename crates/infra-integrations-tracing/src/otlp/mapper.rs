//! The attribute vocabularies a rebuilt model call is written in (design §8.19.7, the old V2
//! mappers). The canonical GenAI layer is always written, the selected mapper adds its own
//! vendor layer on top of it. Content attributes exist only when the event carries content.

use litellm_domain::usage::detail::{EndpointFamily, UsageDetail};
use litellm_domain::usage::event::UsageEvent;
use serde_json::Value;

use super::config::Mapper;
use super::span::AttrValue;
use crate::rest::run::Run;

type Attrs = Vec<(String, AttrValue)>;

pub const GENAI_KEYS: [&str; 11] = [
    "gen_ai.operation.name",
    "gen_ai.system",
    "gen_ai.request.model",
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.output_tokens",
    "gen_ai.usage.cache_read_input_tokens",
    "gen_ai.usage.cache_creation_input_tokens",
    "litellm.served_group",
    "litellm.cost.total",
    "litellm.cache_hit",
    "gen_ai.response.time_to_first_chunk",
];

const OPENINFERENCE_KEYS: [&str; 6] = [
    "openinference.span.kind",
    "llm.model_name",
    "llm.provider",
    "llm.token_count.prompt",
    "llm.token_count.completion",
    "llm.token_count.total",
];

const LANGFUSE_KEYS: [&str; 6] = [
    "langfuse.observation.type",
    "langfuse.observation.model.name",
    "langfuse.observation.metadata.provider",
    "langfuse.observation.id",
    "langfuse.observation.usage_details",
    "langfuse.observation.cost_details",
];

const WEAVE_KEYS: [&str; 2] = ["weave.display_name", "weave.call_id"];

const LANGTRACE_KEYS: [&str; 7] = [
    "langtrace.service.name",
    "llm.model",
    "llm.stream",
    "llm.token.counts.prompt",
    "llm.token.counts.completion",
    "llm.token.counts.total",
    "langtrace.service.type",
];

const LEGACY_KEYS: [&str; 4] = [
    "gen_ai.usage.prompt_tokens",
    "gen_ai.usage.completion_tokens",
    "gen_ai.usage.total_tokens",
    "llm.is_streaming",
];

/// The keys of a model call without content that `mapper` writes when the event holds every
/// fact the key is built from.
pub fn declared(mapper: Mapper) -> Vec<&'static str> {
    let layer: &[&'static str] = match mapper {
        Mapper::GenAi => &[],
        Mapper::OpenInference => &OPENINFERENCE_KEYS,
        Mapper::Langfuse => &LANGFUSE_KEYS,
        Mapper::Weave => &WEAVE_KEYS,
        Mapper::Langtrace => &LANGTRACE_KEYS,
        Mapper::Legacy => &LEGACY_KEYS,
    };
    let inherited: &[&'static str] = match mapper {
        Mapper::Weave => &OPENINFERENCE_KEYS,
        _ => &[],
    };
    GENAI_KEYS
        .iter()
        .chain(inherited)
        .chain(layer)
        .copied()
        .collect()
}

struct Call<'a> {
    usage: &'a UsageEvent,
    run: &'a Run,
    group: Option<String>,
}

fn int(count: u64) -> AttrValue {
    AttrValue::Int(i64::try_from(count).unwrap_or(i64::MAX))
}

fn text(value: &str) -> AttrValue {
    AttrValue::Str(value.to_owned())
}

fn json_text(value: &Value) -> AttrValue {
    AttrValue::Str(value.to_string())
}

fn put(attrs: &mut Attrs, key: &str, value: AttrValue) {
    if let Some(slot) = attrs.iter_mut().find(|(own, _)| own == key) {
        slot.1 = value;
    } else {
        attrs.push((key.to_owned(), value));
    }
}

fn put_some(attrs: &mut Attrs, key: &str, value: Option<AttrValue>) {
    if let Some(value) = value {
        put(attrs, key, value);
    }
}

fn non_empty(value: &str) -> Option<AttrValue> {
    (!value.is_empty()).then(|| text(value))
}

impl Call<'_> {
    fn served_group(&self) -> Option<String> {
        match &self.usage.detail {
            UsageDetail::Llm { served_group, .. } => Some(served_group.to_string()),
            _ => None,
        }
    }

    fn operation(&self) -> Option<&'static str> {
        match &self.usage.detail {
            UsageDetail::Llm { .. } => Some("chat"),
            UsageDetail::Service {
                family: EndpointFamily::Embeddings,
                ..
            } => Some("embeddings"),
            _ => None,
        }
    }

    fn is_stream(&self) -> bool {
        self.run.first_token.is_some()
    }

    fn cost(&self) -> Option<AttrValue> {
        match self.run.cost_number() {
            Value::Number(number) => number.as_f64().map(AttrValue::Double),
            _ => None,
        }
    }

    fn cache_write(&self) -> u64 {
        self.usage.detail.usage().map_or(0, |metered| {
            metered
                .cache_write_5m
                .saturating_add(metered.cache_write_1h)
                .saturating_add(metered.cache_write_12h)
        })
    }
}

fn indexed(attrs: &mut Attrs, prefix: &str, messages: &[Value], tail: [&str; 2]) {
    for (index, message) in messages.iter().enumerate() {
        for (field, suffix) in [("role", tail[0]), ("content", tail[1])] {
            if let Some(value) = message.get(field).and_then(Value::as_str) {
                put(attrs, &format!("{prefix}.{index}.{suffix}"), text(value));
            }
        }
    }
}

fn genai(call: &Call<'_>, attrs: &mut Attrs) {
    put_some(attrs, "gen_ai.operation.name", call.operation().map(text));
    put_some(attrs, "gen_ai.system", non_empty(&call.run.provider));
    put_some(
        attrs,
        "gen_ai.request.model",
        call.group.as_deref().and_then(non_empty),
    );
    put_some(
        attrs,
        "litellm.served_group",
        call.served_group().as_deref().and_then(non_empty),
    );
    put(
        attrs,
        "gen_ai.usage.input_tokens",
        int(call.run.prompt_tokens),
    );
    put(
        attrs,
        "gen_ai.usage.output_tokens",
        int(call.run.completion_tokens),
    );
    let metered = call.usage.detail.usage();
    put(
        attrs,
        "gen_ai.usage.cache_read_input_tokens",
        int(metered.map_or(0, |usage| usage.cache_read)),
    );
    put(
        attrs,
        "gen_ai.usage.cache_creation_input_tokens",
        int(call.cache_write()),
    );
    put_some(attrs, "litellm.cost.total", call.cost());
    if let UsageDetail::Llm { cache_hit, .. } = &call.usage.detail {
        put(attrs, "litellm.cache_hit", AttrValue::Bool(*cache_hit));
    }
    put_some(
        attrs,
        "gen_ai.response.time_to_first_chunk",
        call.run
            .time_to_first_token_seconds()
            .map(AttrValue::Double),
    );
    put_some(
        attrs,
        "gen_ai.conversation.id",
        call.run.session_id.as_deref().map(text),
    );
    indexed(
        attrs,
        "gen_ai.prompt",
        &call.run.input_messages(),
        ["role", "content"],
    );
    indexed(
        attrs,
        "gen_ai.completion",
        &call.run.output_messages(),
        ["role", "content"],
    );
}

fn openinference(call: &Call<'_>, attrs: &mut Attrs) {
    put(attrs, "openinference.span.kind", text("LLM"));
    put_some(
        attrs,
        "llm.model_name",
        call.group.as_deref().and_then(non_empty),
    );
    put_some(attrs, "llm.provider", non_empty(&call.run.provider));
    put(attrs, "llm.token_count.prompt", int(call.run.prompt_tokens));
    put(
        attrs,
        "llm.token_count.completion",
        int(call.run.completion_tokens),
    );
    put(attrs, "llm.token_count.total", int(call.run.total_tokens()));
    let inputs = call.run.input_messages();
    let outputs = call.run.output_messages();
    let tail = ["message.role", "message.content"];
    indexed(attrs, "llm.input_messages", &inputs, tail);
    indexed(attrs, "llm.output_messages", &outputs, tail);
    if !inputs.is_empty() {
        put(attrs, "input.value", json_text(&Value::Array(inputs)));
        put(attrs, "input.mime_type", text("application/json"));
    }
    if !outputs.is_empty() {
        put(attrs, "output.value", json_text(&Value::Array(outputs)));
        put(attrs, "output.mime_type", text("application/json"));
    }
}

fn langfuse(call: &Call<'_>, attrs: &mut Attrs) {
    put(attrs, "langfuse.observation.type", text("generation"));
    put_some(
        attrs,
        "langfuse.observation.model.name",
        call.group.as_deref().and_then(non_empty),
    );
    put_some(
        attrs,
        "langfuse.observation.metadata.provider",
        non_empty(&call.run.provider),
    );
    put(
        attrs,
        "langfuse.observation.id",
        text(&call.usage.event_id.to_string()),
    );
    put(
        attrs,
        "langfuse.observation.usage_details",
        json_text(&serde_json::json!({
            "input": call.run.prompt_tokens,
            "output": call.run.completion_tokens,
            "total": call.run.total_tokens(),
        })),
    );
    put(
        attrs,
        "langfuse.observation.cost_details",
        json_text(&serde_json::json!({ "total": call.run.cost_number() })),
    );
    put_some(
        attrs,
        "session.id",
        call.run.session_id.as_deref().map(text),
    );
    let inputs = call.run.input_messages();
    let outputs = call.run.output_messages();
    if !inputs.is_empty() {
        put(
            attrs,
            "langfuse.observation.input",
            json_text(&Value::Array(inputs)),
        );
    }
    if !outputs.is_empty() {
        put(
            attrs,
            "langfuse.observation.output",
            json_text(&Value::Array(outputs)),
        );
    }
}

fn weave(call: &Call<'_>, attrs: &mut Attrs) {
    openinference(call, attrs);
    put_some(
        attrs,
        "weave.display_name",
        call.group
            .as_deref()
            .zip(call.operation())
            .map(|(group, operation)| text(&format!("{operation} {group}"))),
    );
    put(
        attrs,
        "weave.call_id",
        text(&call.usage.request_id.to_string()),
    );
    let outputs = call.run.output_messages();
    if !outputs.is_empty() {
        put(attrs, "weave.output", json_text(&Value::Array(outputs)));
    }
}

fn langtrace(call: &Call<'_>, attrs: &mut Attrs) {
    put(attrs, "gen_ai.operation.name", text("chat"));
    put(attrs, "langtrace.service.type", text("llm"));
    put_some(
        attrs,
        "langtrace.service.name",
        non_empty(&call.run.provider),
    );
    put_some(
        attrs,
        "llm.model",
        call.group.as_deref().and_then(non_empty),
    );
    put(attrs, "llm.stream", AttrValue::Bool(call.is_stream()));
    put(
        attrs,
        "llm.token.counts.prompt",
        int(call.run.prompt_tokens),
    );
    put(
        attrs,
        "llm.token.counts.completion",
        int(call.run.completion_tokens),
    );
    put(
        attrs,
        "llm.token.counts.total",
        int(call.run.total_tokens()),
    );
    let inputs = call.run.input_messages();
    let outputs = call.run.output_messages();
    if !inputs.is_empty() {
        put(attrs, "llm.prompts", json_text(&Value::Array(inputs)));
    }
    if !outputs.is_empty() {
        put(attrs, "llm.completions", json_text(&Value::Array(outputs)));
    }
}

fn legacy(call: &Call<'_>, attrs: &mut Attrs) {
    put(
        attrs,
        "gen_ai.usage.prompt_tokens",
        int(call.run.prompt_tokens),
    );
    put(
        attrs,
        "gen_ai.usage.completion_tokens",
        int(call.run.completion_tokens),
    );
    put(
        attrs,
        "gen_ai.usage.total_tokens",
        int(call.run.total_tokens()),
    );
    put(attrs, "llm.is_streaming", AttrValue::Bool(call.is_stream()));
}

/// The attributes of the model call a usage event describes in the vocabulary of `mapper`.
/// The model attribute is the group the client asked for, never the upstream model a wildcard
/// deployment served.
pub fn attributes(mapper: Mapper, usage: &UsageEvent, run: &Run) -> Attrs {
    let group = match &usage.detail {
        UsageDetail::Llm {
            requested_group, ..
        } => Some(requested_group.to_string()),
        _ => None,
    };
    let call = Call { usage, run, group };
    let mut attrs = Attrs::new();
    genai(&call, &mut attrs);
    match mapper {
        Mapper::GenAi => {}
        Mapper::OpenInference => openinference(&call, &mut attrs),
        Mapper::Langfuse => langfuse(&call, &mut attrs),
        Mapper::Weave => weave(&call, &mut attrs),
        Mapper::Langtrace => langtrace(&call, &mut attrs),
        Mapper::Legacy => legacy(&call, &mut attrs),
    }
    attrs
}
