//! Fireworks AI (https://docs.fireworks.ai/api-reference/post-chatcompletions): chat and
//! completion models are addressed by resource name (`accounts/<account>/models/<id>`, or
//! `…/routers/<id>`; an id with `#` names a deployment and is sent as it is), tools are sent
//! without `strict` and with legacy `definitions` / `components.schemas` references inlined
//! (Fireworks resolves `$defs` only; bounded against schema bombs), `tool_choice = "required"` is
//! spelled `any`, and a response format cannot be combined with tools, so its schema becomes one
//! more tool. The Responses endpoint takes the same resource names.

use http::HeaderMap;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{FrozenBody, Protocol, ProtocolSet};
use litellm_protocol::chat::{self, ToolChoice};
use serde_json::{Map, Value};

use super::{
    ChunkAction, CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamChunk, UpstreamRequest,
    UpstreamResponse, chat_chunk, context_window_class, json_tool, refuse_reserved_tool,
    restore_json_tool, strip_fields, without_strict,
};

const ID: &str = "fireworks_ai";
/// Server timings and prompt token ids Fireworks adds to a response (opt-in upstream, never
/// something the gateway asked for on a tenant's behalf).
const TOP_LEVEL_DEBUG: &[&str] = &["perf_metrics", "prompt_token_ids"];
const CHOICE_DEBUG: &[&str] = &["raw_output", "token_ids"];
const DELTA_DEBUG: &[&str] = &["internal_content"];
const AZURE_FOUNDRY_PREFIX: &str = "FW-";
const FIREROUTER: &str = "firerouter";
const ROUTER_SHORT_NAMES: [&str; 3] = [FIREROUTER, "auto", "auto-instant"];
/// Cumulative JSON size of the definitions one schema may inline (the reference's
/// `DEFS_MAX_INLINED_BYTES`).
pub const MAX_INLINED_DEF_BYTES: usize = 10_000_000;

pub struct FireworksAi;

pub static FIREWORKS_AI: FireworksAi = FireworksAi;

impl CompatQuirks for FireworksAi {
    fn id(&self) -> &'static str {
        ID
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY
            .with(Protocol::Chat)
            .with(Protocol::TextCompletion)
            .with(Protocol::Embeddings)
            .with(Protocol::Responses)
    }

    fn rewrite_request(
        &self,
        _cx: &QuirkCx<'_>,
        req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        let mut report = QuirkReport::default();
        let model = match &mut req.body {
            FrozenBody::Chat(body) => {
                refuse_reserved_tool(ID, body.tools.as_deref())?;
                match response_format_into_tools(body) {
                    Moved::Nothing => {}
                    Moved::Tool => {
                        report.rewritten.push("response_format");
                        if body.stream == Some(true) {
                            body.stream = Some(false);
                            body.stream_options = None;
                            report.rewritten.push("stream");
                        }
                    }
                    Moved::Dropped => {
                        report.rewritten.push("response_format");
                        report.lossy.push("response_format");
                    }
                }
                if without_strict(body.tools.as_deref_mut()) {
                    report.rewritten.push("tools");
                }
                if inline_legacy_defs(body.tools.as_deref_mut())? {
                    report.rewritten.push("tools");
                }
                if matches!(&body.tool_choice, Some(ToolChoice::Mode(mode)) if mode == "required") {
                    body.tool_choice = Some(ToolChoice::Mode("any".to_owned()));
                    report.rewritten.push("tool_choice");
                }
                &mut body.model
            }
            FrozenBody::Completions(body) => &mut body.model,
            FrozenBody::Responses(body) => &mut body.model,
            FrozenBody::Embeddings(_)
            | FrozenBody::Messages(_)
            | FrozenBody::GenerateContent(_)
            | FrozenBody::Interactions(_)
            | FrozenBody::Media(_)
            | FrozenBody::AssistantsRun(_) => {
                return Ok(report);
            }
        };
        let resource = resource_name(model);
        if resource != *model {
            *model = resource;
            report.rewritten.push("model");
        }
        Ok(report)
    }

    fn rewrite_response(
        &self,
        _cx: &QuirkCx<'_>,
        resp: &mut UpstreamResponse,
    ) -> Result<QuirkReport, QuirkError> {
        let mut report = QuirkReport::default();
        let stripped = match resp {
            UpstreamResponse::Chat(resp) => {
                if restore_json_tool(resp) {
                    report.rewritten.push("tool_calls");
                }
                resp.choices.iter_mut().fold(
                    strip_fields(&mut resp.extra, TOP_LEVEL_DEBUG),
                    |found, choice| strip_fields(&mut choice.extra, CHOICE_DEBUG) || found,
                )
            }
            UpstreamResponse::Completions(resp) => resp.choices.iter_mut().fold(
                strip_fields(&mut resp.extra, TOP_LEVEL_DEBUG),
                |found, choice| strip_fields(&mut choice.extra, CHOICE_DEBUG) || found,
            ),
            _ => false,
        };
        if stripped {
            report.rewritten.push("debug_fields");
        }
        Ok(report)
    }

    fn rewrite_chunk(
        &self,
        _cx: &QuirkCx<'_>,
        chunk: &mut UpstreamChunk,
    ) -> Result<ChunkAction, QuirkError> {
        let Some(chunk) = chat_chunk(chunk) else {
            return Ok(ChunkAction::Keep);
        };
        strip_fields(&mut chunk.extra, TOP_LEVEL_DEBUG);
        for choice in &mut chunk.choices {
            strip_fields(&mut choice.extra, CHOICE_DEBUG);
            strip_fields(&mut choice.delta.extra, DELTA_DEBUG);
        }
        Ok(ChunkAction::Keep)
    }

    fn classify_error(
        &self,
        _cx: &QuirkCx<'_>,
        status: u16,
        _headers: &HeaderMap,
        body: &[u8],
    ) -> Option<UpstreamErrorClass> {
        context_window_class(status, body)
    }
}

fn resource_name(model: &str) -> String {
    if model.starts_with("accounts/")
        || model.starts_with(AZURE_FOUNDRY_PREFIX)
        || model.contains('#')
    {
        return model.to_owned();
    }
    if model.starts_with("routers/") || model.starts_with("models/") {
        return format!("accounts/fireworks/{model}");
    }
    let router = model.ends_with("-fast")
        || ROUTER_SHORT_NAMES.contains(&model)
        || model.starts_with(&format!("{FIREROUTER}/"));
    if router {
        format!("accounts/fireworks/routers/{model}")
    } else {
        format!("accounts/fireworks/models/{model}")
    }
}

enum Moved {
    Nothing,
    Tool,
    Dropped,
}

/// With tools set, a `json_schema` response format is sent as one more tool; any other format
/// cannot be sent beside tools and is dropped.
fn response_format_into_tools(body: &mut chat::Request) -> Moved {
    let Some(tools) = body.tools.as_mut() else {
        return Moved::Nothing;
    };
    let Some(format) = body.response_format.take() else {
        return Moved::Nothing;
    };
    match format.json_schema.and_then(|json| json.schema) {
        Some(schema) => {
            tools.push(json_tool(schema));
            Moved::Tool
        }
        None => Moved::Dropped,
    }
}

fn defs_error(reason: String) -> QuirkError {
    QuirkError { quirk: ID, reason }
}

/// Inlines every function schema's legacy definitions.
fn inline_legacy_defs(tools: Option<&mut [chat::Tool]>) -> Result<bool, QuirkError> {
    let mut changed = false;
    for function in tools
        .into_iter()
        .flatten()
        .filter_map(|t| t.function.as_mut())
    {
        let Some(raw) = function.parameters.as_ref() else {
            continue;
        };
        let mut schema: Value = serde_json::from_str(raw.get()).map_err(|e| {
            defs_error(format!(
                "tool `{}` has an unreadable schema: {e}",
                function.name
            ))
        })?;
        if unpack_legacy_defs(&mut schema)? {
            let raw = serde_json::value::to_raw_value(&schema)
                .map_err(|e| defs_error(format!("cannot encode a tool schema: {e}")))?;
            function.parameters = Some(raw);
            changed = true;
        }
    }
    Ok(changed)
}

/// Removes the root's `definitions` and `components.schemas` and inlines the `$ref`s they back
/// (`definitions` wins a name both define); `$defs` stay. Refs are matched by their last path
/// segment against the innermost scope that defines the name; an unknown one is kept as it is and
/// a cycle is refused.
fn unpack_legacy_defs(schema: &mut Value) -> Result<bool, QuirkError> {
    let Value::Object(root) = schema else {
        return Ok(false);
    };
    let has_components = root
        .get("components")
        .and_then(|c| c.get("schemas"))
        .is_some_and(Value::is_object);
    if !root.contains_key("definitions") && !has_components {
        return Ok(false);
    }
    let mut defs = match root.remove("components") {
        Some(Value::Object(mut components)) => match components.remove("schemas") {
            Some(Value::Object(schemas)) => schemas,
            _ => Map::new(),
        },
        _ => Map::new(),
    };
    if let Some(Value::Object(definitions)) = root.remove("definitions") {
        defs.extend(definitions);
    }
    let expanded = {
        let mut expander = Expander {
            scopes: vec![&defs],
            active: Vec::new(),
            budget: MAX_INLINED_DEF_BYTES,
        };
        expander.charge(serde_json::to_vec(&defs).map_or(usize::MAX, |bytes| bytes.len()))?;
        expander.expand(&*schema, 0)?
    };
    *schema = expanded;
    Ok(true)
}

/// Nested `$ref` expansions on one path.
const MAX_REF_DEPTH: usize = 64;
/// Nesting of the produced schema (serde_json's own parse limit).
const MAX_NODE_DEPTH: usize = 128;
/// What a produced container or scalar is charged besides its text.
const NODE_BYTES: usize = 8;

/// Builds the inlined schema from the untouched input. Scopes are borrowed layers searched
/// innermost first, the `$ref` chain of the current path is a stack, and every produced node is
/// charged to one byte budget, so neither depth nor size can exceed the caps.
struct Expander<'s> {
    scopes: Vec<&'s Map<String, Value>>,
    active: Vec<&'s str>,
    budget: usize,
}

impl<'s> Expander<'s> {
    fn charge(&mut self, bytes: usize) -> Result<(), QuirkError> {
        self.budget = self.budget.checked_sub(bytes).ok_or_else(|| {
            defs_error(format!(
                "a tool schema expands past {MAX_INLINED_DEF_BYTES} bytes"
            ))
        })?;
        Ok(())
    }

    fn lookup(&self, name: &str) -> Option<(&'s str, &'s Value)> {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get_key_value(name))
            .map(|(key, value)| (key.as_str(), value))
    }

    fn expand(&mut self, node: &'s Value, depth: usize) -> Result<Value, QuirkError> {
        if depth > MAX_NODE_DEPTH {
            return Err(defs_error(format!(
                "a tool schema nests deeper than {MAX_NODE_DEPTH}"
            )));
        }
        match node {
            Value::Object(map) => {
                if let Some(Value::String(reference)) = map.get("$ref") {
                    return self.reference(map, reference, depth);
                }
                self.object(map, depth)
            }
            Value::Array(items) => {
                self.charge(NODE_BYTES)?;
                items
                    .iter()
                    .map(|item| self.expand(item, depth + 1))
                    .collect::<Result<Vec<_>, _>>()
                    .map(Value::Array)
            }
            Value::String(text) => {
                self.charge(text.len().saturating_add(2))?;
                Ok(node.clone())
            }
            Value::Null | Value::Bool(_) | Value::Number(_) => {
                self.charge(NODE_BYTES)?;
                Ok(node.clone())
            }
        }
    }

    /// An unknown ref keeps its node, charged like any object (its siblings too), with legacy refs
    /// inside the siblings inlined; the reference skips such a node, leaving them dangling.
    fn reference(
        &mut self,
        map: &'s Map<String, Value>,
        reference: &'s str,
        depth: usize,
    ) -> Result<Value, QuirkError> {
        let name = reference.rsplit('/').next().unwrap_or_default();
        let Some((name, target)) = self.lookup(name) else {
            return self.object(map, depth);
        };
        if self.active.contains(&name) {
            return Err(defs_error(format!(
                "a tool schema `$ref` cycles through `{name}`"
            )));
        }
        if self.active.len() >= MAX_REF_DEPTH {
            return Err(defs_error(format!(
                "a tool schema nests `$ref` deeper than {MAX_REF_DEPTH}"
            )));
        }
        self.active.push(name);
        let expanded = self.expand(target, depth + 1);
        self.active.pop();
        expanded
    }

    fn object(&mut self, map: &'s Map<String, Value>, depth: usize) -> Result<Value, QuirkError> {
        self.charge(NODE_BYTES)?;
        let before = self.scopes.len();
        self.scopes.extend(
            ["$defs", "definitions"]
                .iter()
                .filter_map(|key| map.get(*key).and_then(Value::as_object)),
        );
        let expanded = map
            .iter()
            .map(|(key, value)| {
                self.charge(key.len().saturating_add(NODE_BYTES))?;
                Ok((key.clone(), self.expand(value, depth + 1)?))
            })
            .collect::<Result<Map<String, Value>, QuirkError>>();
        self.scopes.truncate(before);
        expanded.map(Value::Object)
    }
}
