//! Fireworks AI (https://docs.fireworks.ai/api-reference/post-chatcompletions): chat and
//! completion models are addressed by resource name (`accounts/<account>/models/<id>`, or
//! `…/routers/<id>`; an id with `#` names a deployment and is sent as it is), tools are sent
//! without `strict` and with legacy `definitions` / `components.schemas` references inlined
//! (Fireworks resolves `$defs` only; bounded against schema bombs), `tool_choice = "required"` is
//! spelled `any`, and a response format cannot be combined with tools, so its schema becomes one
//! more tool.

use litellm_ports::provider::{FrozenBody, Protocol, ProtocolSet};
use litellm_protocol::chat::{self, ToolChoice};
use serde_json::{Map, Value};

use super::{
    CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamRequest, json_tool, without_strict,
};

const ID: &str = "fireworks_ai";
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
    }

    fn rewrite_request(
        &self,
        _cx: &QuirkCx<'_>,
        req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        let mut report = QuirkReport::default();
        let model = match &mut req.body {
            FrozenBody::Chat(body) => {
                match response_format_into_tools(body) {
                    Moved::Nothing => {}
                    Moved::Tool => report.rewritten.push("response_format"),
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
            FrozenBody::Embeddings(_) | FrozenBody::Messages(_) | FrozenBody::Responses(_) => {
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
/// segment, a ref already being expanded is left as it is, and so is an unknown one.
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
    let mut budget = MAX_INLINED_DEF_BYTES;
    inline(schema, &defs, &[], &mut budget)?;
    Ok(true)
}

/// `defs` plus the `$defs` and `definitions` a node declares, when it declares any.
fn scoped(defs: &Map<String, Value>, node: &Map<String, Value>) -> Option<Map<String, Value>> {
    let local: Vec<&Map<String, Value>> = ["$defs", "definitions"]
        .iter()
        .filter_map(|key| node.get(*key).and_then(Value::as_object))
        .collect();
    if local.is_empty() {
        return None;
    }
    let mut merged = defs.clone();
    for map in local {
        merged.extend(map.iter().map(|(k, v)| (k.clone(), v.clone())));
    }
    Some(merged)
}

fn inline(
    node: &mut Value,
    defs: &Map<String, Value>,
    chain: &[String],
    budget: &mut usize,
) -> Result<(), QuirkError> {
    match node {
        Value::Object(map) => {
            if let Some(Value::String(reference)) = map.get("$ref") {
                let name = reference.rsplit('/').next().unwrap_or_default().to_owned();
                let Some(target) = defs.get(&name).filter(|_| !chain.contains(&name)) else {
                    return Ok(());
                };
                let size = serde_json::to_vec(target).map_or(usize::MAX, |bytes| bytes.len());
                *budget = budget.checked_sub(size).ok_or_else(|| {
                    defs_error(format!(
                        "a tool schema inlines more than {MAX_INLINED_DEF_BYTES} bytes of definitions"
                    ))
                })?;
                let mut resolved = target.clone();
                let child = resolved.as_object().and_then(|target| scoped(defs, target));
                let chain: Vec<String> =
                    chain.iter().cloned().chain(std::iter::once(name)).collect();
                inline(
                    &mut resolved,
                    child.as_ref().unwrap_or(defs),
                    &chain,
                    budget,
                )?;
                *node = resolved;
                return Ok(());
            }
            let local = scoped(defs, map);
            let scope = local.as_ref().unwrap_or(defs);
            for child in map.values_mut() {
                inline(child, scope, chain, budget)?;
            }
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                inline(item, defs, chain, budget)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}
