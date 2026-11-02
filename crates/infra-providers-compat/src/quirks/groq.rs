//! Groq (https://console.groq.com/docs/structured-outputs, checked 2026-11-03): only the models
//! listed there take a `json_schema` response format, so for the others the schema becomes a
//! forced function tool; structured output cannot stream, so a streamed request with a response
//! format is sent unstreamed (the adapter streams the complete response back).

use litellm_ports::provider::{Protocol, ProtocolSet};
use litellm_protocol::Extra;
use litellm_protocol::chat::{self, FunctionDef, NamedToolChoice, ToolChoice, ToolChoiceFunction};

use super::{CompatQuirks, QuirkCx, QuirkError, QuirkReport, UpstreamRequest, chat_mut};

const ID: &str = "groq";
/// The tool a non-native model returns its structured output through.
const JSON_TOOL: &str = "json_tool_call";
const NATIVE_JSON_SCHEMA: [&str; 5] = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-safeguard-20b",
    "qwen/qwen3.8-27b",
    "meta-models/muse-spark-open",
];

pub struct Groq;

pub static GROQ: Groq = Groq;

impl CompatQuirks for Groq {
    fn id(&self) -> &'static str {
        ID
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY.with(Protocol::Chat)
    }

    fn rewrite_request(
        &self,
        cx: &QuirkCx<'_>,
        req: &mut UpstreamRequest,
    ) -> Result<QuirkReport, QuirkError> {
        let Some(body) = chat_mut(req) else {
            return Ok(QuirkReport::NONE);
        };
        let mut report = QuirkReport::default();
        if body.response_format.is_none() {
            return Ok(report);
        }
        if body.stream == Some(true) {
            body.stream = Some(false);
            body.stream_options = None;
            report.rewritten.push("stream");
        }
        if !NATIVE_JSON_SCHEMA.contains(&cx.model) && schema_as_tool(body)? {
            report
                .rewritten
                .extend(["response_format", "tools", "tool_choice"]);
        }
        Ok(report)
    }
}

/// A `json_schema` response format becomes the only tool, and the model is made to call it.
fn schema_as_tool(body: &mut chat::Request) -> Result<bool, QuirkError> {
    let Some(schema) = body
        .response_format
        .as_ref()
        .and_then(|format| format.json_schema.as_ref())
        .and_then(|json| json.schema.clone())
    else {
        return Ok(false);
    };
    if body.tools.as_ref().is_some_and(|tools| !tools.is_empty()) {
        return Err(QuirkError {
            quirk: ID,
            reason: "this model takes structured output only through a tool, which cannot be \
                     combined with the request's own tools"
                .to_owned(),
        });
    }
    body.response_format = None;
    body.tools = Some(vec![chat::Tool {
        kind: "function".to_owned(),
        function: Some(FunctionDef {
            name: JSON_TOOL.to_owned(),
            description: None,
            parameters: Some(schema),
            strict: None,
            extra: Extra::new(),
        }),
        extra: Extra::new(),
    }]);
    body.tool_choice = Some(ToolChoice::Named(NamedToolChoice {
        kind: "function".to_owned(),
        function: ToolChoiceFunction {
            name: JSON_TOOL.to_owned(),
            extra: Extra::new(),
        },
        extra: Extra::new(),
    }));
    Ok(true)
}
