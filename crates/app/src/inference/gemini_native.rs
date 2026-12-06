//! Gemini `generateContent` and `streamGenerateContent` (design §8.18.3 A table, appendix A.2
//! g04): the endpoint over the native `GeminiGenerateProvider`, and the gate every Gemini-shaped
//! entry point applies before a request can reach an upstream that carries gateway credentials.

use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::controls::MockControls;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::commit::EventKind;
use litellm_ports::provider::{Call, CallResult, FrozenBody, Protocol, ProviderPorts};
use litellm_protocol::generate_content::{
    self as gc, Candidate, Chunk, Content, GenerationConfig, Invocation, Part, Response, Tool,
};
use litellm_protocol::{chat, messages, responses};
use serde::Deserialize;
use serde_json::json;

use super::media_gate::pointer_free;
use super::mock_stream::pieces;
use super::{CallEndpoint, MOCK_TEXT};
use crate::bridge::b7::{ReplyCx, ResponseError, StreamFault, Streamed};
use crate::bridge::{Bridge, BridgeCx, BridgeError, LossyReport, b8};

/// Tokens one inline media part counts as in an estimate: the smallest image Gemini bills
/// (258 tokens, design §7.3.8 row G3).
pub(crate) const MEDIA_PART_TOKENS: u64 = 258;

/// Part fields besides the data fields the gate handles itself that carry no pointer.
const PART_FIELDS: [&str; 8] = [
    "videoMetadata",
    "video_metadata",
    "executableCode",
    "executable_code",
    "codeExecutionResult",
    "code_execution_result",
    "mediaResolution",
    "media_resolution",
];

/// Built-in tools whose execution needs nothing of the gateway's upstream account.
const TOOL_FIELDS: [&str; 10] = [
    "googleSearch",
    "google_search",
    "googleSearchRetrieval",
    "google_search_retrieval",
    "codeExecution",
    "code_execution",
    "urlContext",
    "url_context",
    "googleMaps",
    "google_maps",
];

/// `generationConfig` keys besides the typed ones that change nothing the bound reads: penalties,
/// log probabilities, a JSON schema for the answer and the media resolution.
const GENERATION_CONFIG_FIELDS: [&str; 12] = [
    "presencePenalty",
    "presence_penalty",
    "frequencyPenalty",
    "frequency_penalty",
    "responseLogprobs",
    "response_logprobs",
    "logprobs",
    "responseJsonSchema",
    "response_json_schema",
    "mediaResolution",
    "media_resolution",
    "enableEnhancedCivicAnswers",
];

pub struct GenerateContentEndpoint;

fn candidates(resp: &Response) -> &[Candidate] {
    resp.candidates.as_deref().unwrap_or_default()
}

fn parts_of(candidate: &Candidate) -> &[Part] {
    candidate
        .content
        .as_ref()
        .and_then(|content| content.parts.as_deref())
        .unwrap_or_default()
}

fn error_status(chunk: &Chunk) -> Option<&str> {
    let error = chunk.extra.get("error")?;
    Some(
        error
            .get("status")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default(),
    )
}

fn contents_of(request: &gc::Request) -> impl Iterator<Item = &Content> {
    request
        .contents
        .iter()
        .chain(request.system_instruction.iter())
}

/// Why `request` may not go upstream: a pointer to something the caller cannot be shown to own
/// (a `fileData` URI, a cached content name) or a part or tool this gate does not recognize.
/// Everything that is not recognized is refused.
pub(crate) fn reject_foreign_pointers(request: &gc::Request) -> Result<(), String> {
    if !request.extra.is_empty() {
        return Err("the request has a field that is not accepted".to_owned());
    }
    let whole = serde_json::to_value(request).map_err(|_| unreadable())?;
    pointer_free(&whole)?;
    reject_content_pointers(contents_of(request))?;
    reject_unknown_generation_config(request.generation_config.as_ref())?;
    reject_tool_pointers(request.tools.as_deref().unwrap_or_default())
}

/// Refuses a `generationConfig` key the type does not name and [`GENERATION_CONFIG_FIELDS`]
/// does not list, and any key `thinkingConfig` does not name (user ruling 122): an output
/// modality or a speech or image configuration changes what is billed beyond what the bound
/// reads.
fn reject_unknown_generation_config(config: Option<&GenerationConfig>) -> Result<(), String> {
    let Some(config) = config else {
        return Ok(());
    };
    if let Some(key) = config
        .extra
        .keys()
        .find(|key| !GENERATION_CONFIG_FIELDS.contains(&key.as_str()))
    {
        return Err(format!("the request field `generationConfig.{key}` is not accepted"));
    }
    if let Some(key) = config
        .thinking_config
        .as_ref()
        .and_then(|thinking| thinking.extra.keys().next())
    {
        return Err(format!(
            "the request field `generationConfig.thinkingConfig.{key}` is not accepted"
        ));
    }
    Ok(())
}

fn reject_content_pointers<'a>(contents: impl Iterator<Item = &'a Content>) -> Result<(), String> {
    let contents: Vec<&Content> = contents.collect();
    let value = serde_json::to_value(&contents).map_err(|_| unreadable())?;
    pointer_free(&value)?;
    let unknown_content = contents.iter().any(|content| {
        let parts = || content.parts.iter().flatten();
        !content.extra.is_empty()
            || parts()
                .filter_map(|part| part.inline_data.as_ref())
                .any(|blob| !blob.extra.is_empty())
            || parts()
                .filter_map(|part| part.function_call.as_ref())
                .any(|call| !call.extra.is_empty())
    });
    if unknown_content {
        return Err("the request has a field that is not accepted".to_owned());
    }
    for part in contents
        .iter()
        .flat_map(|content| content.parts.iter().flatten())
    {
        if part
            .extra
            .keys()
            .any(|key| !PART_FIELDS.contains(&key.as_str()))
        {
            return Err("the request has a part field that is not accepted".to_owned());
        }
    }
    Ok(())
}

fn unreadable() -> String {
    "the request cannot be read".to_owned()
}

/// The messages of a Gemini Live client frame that carry contents and tools.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LiveFrame {
    setup: Option<LiveSetup>,
    client_content: Option<LiveTurns>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LiveSetup {
    system_instruction: Option<Content>,
    tools: Option<Vec<Tool>>,
}

#[derive(Deserialize)]
struct LiveTurns {
    turns: Option<Vec<Content>>,
}

/// The gate of a Gemini Live client frame (user ruling 2026-12-06, ruling 123): the whole frame,
/// the turns and system instruction it carries and its tools are held to the generateContent gate,
/// so a Live session points at nothing a generateContent request could not.
pub(crate) fn reject_live_pointers(frame: &[u8]) -> Result<(), String> {
    let whole: serde_json::Value = serde_json::from_slice(frame).map_err(|_| unreadable())?;
    pointer_free(&whole)?;
    let LiveFrame {
        setup,
        client_content,
    } = serde_json::from_slice(frame).map_err(|_| unreadable())?;
    let turns = client_content
        .and_then(|content| content.turns)
        .unwrap_or_default();
    let instruction = setup
        .as_ref()
        .and_then(|setup| setup.system_instruction.as_ref());
    reject_content_pointers(turns.iter().chain(instruction))?;
    reject_tool_pointers(
        setup
            .as_ref()
            .and_then(|setup| setup.tools.as_deref())
            .unwrap_or_default(),
    )
}

fn reject_tool_pointers(tools: &[Tool]) -> Result<(), String> {
    let unknown = tools
        .iter()
        .flat_map(|tool| tool.extra.keys())
        .any(|key| !TOOL_FIELDS.contains(&key.as_str()));
    if unknown {
        return Err("the request has a tool that is not accepted".to_owned());
    }
    Ok(())
}

/// What an estimate counts of a request: its text and the number of inline media parts.
#[derive(Clone)]
pub(crate) struct Countable {
    pub(crate) text: String,
    pub(crate) media: u64,
}

/// The gate and the countable input of a generateContent request.
pub(crate) fn request_input(request: &gc::Request) -> Result<Countable, String> {
    reject_foreign_pointers(request)?;
    let (text, media) = text_and_media(contents_of(request));
    Ok(Countable {
        text: format!("{text}{}", tools_text(request)),
        media,
    })
}

/// The gate and the countable input of a `countTokens` request: its `contents`, or the whole
/// `generateContentRequest` when it carries one (Gemini then ignores `contents`; both are held
/// to the gate).
pub(crate) fn count_input(request: &gc::CountTokensRequest) -> Result<Countable, String> {
    if !request.extra.is_empty() {
        return Err("the request has a field that is not accepted".to_owned());
    }
    let contents = request.contents.as_deref().unwrap_or_default();
    reject_content_pointers(contents.iter())?;
    let Some(raw) = &request.generate_content_request else {
        let (text, media) = text_and_media(contents.iter());
        return Ok(Countable { text, media });
    };
    let whole: gc::Request = serde_json::from_str(raw.get()).map_err(|_| {
        "`generateContentRequest` is not a valid generateContent request".to_owned()
    })?;
    request_input(&whole)
}

/// The text of `contents` and the count of inline media parts, for an estimate.
pub(crate) fn text_and_media<'a>(contents: impl Iterator<Item = &'a Content>) -> (String, u64) {
    let mut text = String::new();
    let mut media = 0u64;
    for part in contents.flat_map(|content| content.parts.iter().flatten()) {
        if let Some(part_text) = &part.text {
            text.push_str(part_text);
        }
        if let Some(call) = &part.function_call {
            text.push_str(&call.name);
            if let Some(args) = &call.args {
                text.push_str(args.get());
            }
        }
        if let Some(response) = &part.function_response {
            text.push_str(response.get());
        }
        if part.inline_data.is_some() {
            media = media.saturating_add(1);
        }
    }
    (text, media)
}

/// The text of the declared tools, for an estimate.
pub(crate) fn tools_text(request: &gc::Request) -> String {
    request
        .tools
        .iter()
        .flatten()
        .filter_map(|tool| tool.function_declarations.as_ref())
        .map(|declarations| declarations.get())
        .collect()
}

impl CallEndpoint for GenerateContentEndpoint {
    type Req = Invocation;
    type Resp = Response;
    type Chunk = Chunk;
    const PROTOCOL: Protocol = Protocol::GenerateContent;
    const DONE: Option<&'static [u8]> = None;
    const STRICT_BODY: bool = true;

    /// None: `check` refuses every key the request, its contents, parts, tools and generation
    /// config do not name or list (`reject_foreign_pointers`).
    fn unknown_keys(_: &Invocation) -> Vec<String> {
        Vec::new()
    }

    fn model(req: &Invocation) -> &str {
        &req.model
    }

    fn serves_bridge(bridge: Bridge) -> bool {
        matches!(bridge, Bridge::B8a | Bridge::B8b | Bridge::B8c)
    }

    fn asks_for_thoughts(req: &Invocation) -> bool {
        b8::asks_for_thoughts(&req.request)
    }

    fn to_chat(
        req: &Invocation,
        cx: &BridgeCx<'_>,
    ) -> Option<Result<(chat::Request, LossyReport), BridgeError>> {
        Some(b8::to_chat(&req.request, req.stream, cx))
    }

    fn to_messages(
        req: &Invocation,
        cx: &BridgeCx<'_>,
    ) -> Option<Result<(messages::Request, LossyReport), BridgeError>> {
        Some(b8::to_messages(&req.request, req.stream, cx))
    }

    fn to_responses(
        req: &Invocation,
        cx: &BridgeCx<'_>,
    ) -> Option<Result<(responses::Request, LossyReport), BridgeError>> {
        Some(b8::to_responses(&req.request, req.stream, cx))
    }

    fn from_chat_response(
        resp: chat::Response,
        cx: &ReplyCx<'_>,
    ) -> Option<Result<(Response, LossyReport), ResponseError>> {
        Some(b8::from_chat(resp, cx))
    }

    fn from_messages_response(
        resp: messages::Response,
        cx: &ReplyCx<'_>,
    ) -> Option<Result<(Response, LossyReport), ResponseError>> {
        Some(b8::from_messages(resp, cx))
    }

    fn from_responses_response(
        resp: responses::Response,
        cx: &ReplyCx<'_>,
    ) -> Option<Result<(Response, LossyReport), ResponseError>> {
        Some(b8::from_responses(resp, cx))
    }

    fn from_chat_stream(
        stream: BoxStream<'static, Result<chat::Chunk, StreamFault>>,
        cx: &ReplyCx<'_>,
    ) -> Option<BoxStream<'static, Result<Streamed<Chunk>, StreamFault>>> {
        Some(b8::stream_from_chat(stream, cx).boxed())
    }

    fn from_messages_stream(
        stream: BoxStream<'static, Result<messages::StreamEvent, StreamFault>>,
        cx: &ReplyCx<'_>,
    ) -> Option<BoxStream<'static, Result<Streamed<Chunk>, StreamFault>>> {
        Some(b8::stream_from_messages(stream, cx).boxed())
    }

    fn from_responses_stream(
        stream: BoxStream<'static, Result<responses::StreamEvent, StreamFault>>,
        cx: &ReplyCx<'_>,
    ) -> Option<BoxStream<'static, Result<Streamed<Chunk>, StreamFault>>> {
        Some(b8::stream_from_responses(stream, cx).boxed())
    }

    fn max_tokens(req: &Invocation) -> Option<u64> {
        req.request
            .generation_config
            .as_ref()
            .and_then(|config| config.max_output_tokens)
    }

    fn n(req: &Invocation) -> u32 {
        req.request
            .generation_config
            .as_ref()
            .and_then(|config| config.candidate_count)
            .unwrap_or(1)
    }

    fn stream(req: &Invocation) -> bool {
        req.stream
    }

    fn output_cap_param(_: &Invocation) -> &'static str {
        "maxOutputTokens"
    }

    fn set_output_cap(req: &mut Invocation, cap: u64, _: &str) {
        req.request
            .generation_config
            .get_or_insert_with(GenerationConfig::default)
            .max_output_tokens = Some(cap);
    }

    fn frozen_body(req: &Invocation) -> FrozenBody {
        FrozenBody::GenerateContent(req.clone())
    }

    fn identities(_: &Invocation) -> RequestIdentities {
        RequestIdentities {
            header: None,
            body_user: None,
            anthropic_user_id: None,
            safety_identifier: None,
        }
    }

    fn prefix_messages(req: &Invocation) -> Vec<Vec<u8>> {
        req.request
            .contents
            .iter()
            .filter_map(|content| serde_json::to_vec(content).ok())
            .collect()
    }

    fn estimate_text(req: &Invocation) -> String {
        let (text, _) = text_and_media(contents_of(&req.request));
        format!("{text}{}", tools_text(&req.request))
    }

    fn check(req: &Invocation, _: &super::InferenceConfig) -> Result<(), String> {
        reject_foreign_pointers(&req.request)
    }

    fn invoke<'a>(
        ports: &'a ProviderPorts,
        call: Call<'a, Invocation>,
    ) -> Option<CallResult<'a, Response, Chunk>> {
        ports
            .families
            .gemini_generate
            .as_ref()
            .map(|port| port.generate(call))
    }

    fn kind(chunk: &Chunk) -> EventKind {
        if error_status(chunk).is_some() {
            EventKind::Error
        } else if candidates(chunk)
            .iter()
            .any(|candidate| !parts_of(candidate).is_empty())
        {
            EventKind::Content
        } else if candidates(chunk).is_empty() && chunk.usage_metadata.is_some() {
            EventKind::Usage
        } else {
            EventKind::Meta
        }
    }

    fn in_band_error_class(chunk: &Chunk) -> UpstreamErrorClass {
        match error_status(chunk) {
            Some("RESOURCE_EXHAUSTED") => UpstreamErrorClass::RateLimited,
            Some("UNAVAILABLE") => UpstreamErrorClass::Overloaded,
            _ => UpstreamErrorClass::Server,
        }
    }

    fn event_name(_: &Chunk) -> Option<String> {
        None
    }

    fn generated_text(chunk: &Chunk, out: &mut String) {
        for part in candidates(chunk).iter().flat_map(parts_of) {
            if let Some(text) = &part.text {
                out.push_str(text);
            }
            if let Some(call) = &part.function_call {
                out.push_str(&call.name);
                if let Some(args) = &call.args {
                    out.push_str(args.get());
                }
            }
        }
    }

    fn observed_input(chunk: &Chunk) -> Option<u64> {
        chunk
            .usage_metadata
            .as_ref()
            .and_then(|usage| usage.prompt_token_count)
    }

    fn requested_usage(_: &Invocation) -> bool {
        true
    }

    fn inject_usage(_: &mut Invocation) {}

    fn strip_usage(chunk: Chunk) -> Option<Chunk> {
        Some(chunk)
    }

    fn mock_response(
        _: &Invocation,
        model: &str,
        mock: &MockControls,
        id: &str,
        _: u64,
    ) -> Result<Response, serde_json::Error> {
        let text = mock.response.as_deref().unwrap_or(MOCK_TEXT);
        serde_json::from_value(json!({
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": text }] },
                "finishReason": "STOP",
                "index": 0,
            }],
            "usageMetadata": {
                "promptTokenCount": 0, "candidatesTokenCount": 0, "totalTokenCount": 0,
            },
            "modelVersion": model,
            "responseId": id,
        }))
    }

    fn mock_chunks(
        model: &str,
        mock: &MockControls,
        id: &str,
        _: u64,
    ) -> Result<Vec<Chunk>, serde_json::Error> {
        let text = mock.response.as_deref().unwrap_or(MOCK_TEXT);
        let mut pieces = pieces(text);
        if pieces.is_empty() {
            pieces.push(String::new());
        }
        let last = pieces.len().saturating_sub(1);
        pieces
            .iter()
            .enumerate()
            .map(|(index, piece)| {
                let closing = index == last;
                serde_json::from_value(json!({
                    "candidates": [{
                        "content": { "role": "model", "parts": [{ "text": piece }] },
                        "index": 0,
                        "finishReason": closing.then_some("STOP"),
                    }],
                    "usageMetadata": closing.then(|| json!({
                        "promptTokenCount": 0, "candidatesTokenCount": 0, "totalTokenCount": 0,
                    })),
                    "modelVersion": model,
                    "responseId": id,
                }))
            })
            .collect()
    }
}
