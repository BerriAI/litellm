//! B8: generateContent → chat / messages / responses (§7.5.3). The stream flag comes from the
//! endpoint (`streamGenerateContent`), not the body.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use futures_util::Stream;
use litellm_protocol::{Extra, chat, generate_content as gc, messages, responses};
use serde::Deserialize;
use serde_json::Value;
use serde_json::value::RawValue;

use super::{
    BridgeCx, BridgeError, LossyReport, Recorder, SchemaFormat,
    b7::{
        ChatReader, Dialog, Ev, Finish, Format, FunctionTool, Media, MediaData, MessagesReader,
        Named, Out, Piece, Reasoning, Reply, ReplyCx, ResponseError, ResponsesReader, Role,
        StreamFault, Streamed, Tokens, ToolMode, Turn, Writer, chat_request, drive, lose_tier,
        messages_request, reply_from_chat, reply_from_messages, reply_from_responses, respond,
        responses_request,
    },
    from_raw, from_value, is_http_url, malformed, to_raw,
};

/// Files uploaded to the Gemini File API resolve only at Gemini.
const FILE_API_HOST: &str = "https://generativelanguage.googleapis.com/";

/// The `response_format` name a generateContent schema carries on targets that require one.
const SCHEMA_NAME: &str = "response";

/// Whether the request set `thinkingConfig.includeThoughts`, which is what makes Gemini return
/// `thought` parts.
pub fn asks_for_thoughts(src: &gc::Request) -> bool {
    src.generation_config
        .as_ref()
        .and_then(|config| config.thinking_config.as_ref())
        .and_then(|thinking| thinking.include_thoughts)
        == Some(true)
}

pub fn to_chat(
    src: &gc::Request,
    stream: bool,
    cx: &BridgeCx<'_>,
) -> Result<(chat::Request, LossyReport), BridgeError> {
    let mut rec = Recorder::new(cx.unsupported);
    let dialog = dialog(src, stream, cx, &mut rec)?;
    Ok((chat_request(dialog, cx, &mut rec)?, rec.finish()))
}

pub fn to_messages(
    src: &gc::Request,
    stream: bool,
    cx: &BridgeCx<'_>,
) -> Result<(messages::Request, LossyReport), BridgeError> {
    let mut rec = Recorder::new(cx.unsupported);
    let dialog = dialog(src, stream, cx, &mut rec)?;
    Ok((messages_request(dialog, cx, &mut rec)?, rec.finish()))
}

pub fn to_responses(
    src: &gc::Request,
    stream: bool,
    cx: &BridgeCx<'_>,
) -> Result<(responses::Request, LossyReport), BridgeError> {
    let mut rec = Recorder::new(cx.unsupported);
    let dialog = dialog(src, stream, cx, &mut rec)?;
    Ok((responses_request(dialog, cx, &mut rec)?, rec.finish()))
}

fn dialog(
    src: &gc::Request,
    stream: bool,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Dialog, BridgeError> {
    rec.unknown("", &src.extra, &[])?;
    rec.unsupported_if(src.safety_settings.is_some(), "safetySettings")?;
    rec.unsupported_if(src.cached_content.is_some(), "cachedContent")?;
    rec.unsupported_if(src.service_tier.is_some(), "serviceTier")?;
    if src.labels.is_some() {
        rec.lossy("labels");
    }
    if src.store.is_some() {
        rec.lossy("store");
    }
    let (mut tools, web_search) = tools(src.tools.as_deref(), rec)?;
    let tool_choice = match &src.tool_config {
        Some(config) => tool_config(config, &mut tools, rec)?,
        None => None,
    };
    let config = src.generation_config.clone().unwrap_or_default();
    let params = generation(config, rec)?;
    Ok(Dialog {
        model: cx.target_model.to_owned(),
        system: system(src.system_instruction.as_ref(), rec)?,
        turns: turns(&src.contents, rec)?,
        tools,
        web_search,
        tool_choice,
        stream: stream.then_some(true),
        ..params
    })
}

fn system(content: Option<&gc::Content>, rec: &mut Recorder) -> Result<Vec<String>, BridgeError> {
    let Some(content) = content else {
        return Ok(Vec::new());
    };
    rec.unknown("systemInstruction", &content.extra, &[])?;
    rec.mapped("systemInstruction");
    let mut texts = Vec::new();
    for part in content.parts.iter().flatten() {
        match &part.text {
            Some(text) if data_fields(part) == 1 => texts.push(text.clone()),
            _ => rec.unsupported("systemInstruction.parts")?,
        }
    }
    Ok(texts)
}

fn data_fields(part: &gc::Part) -> usize {
    [
        part.text.is_some(),
        part.inline_data.is_some(),
        part.file_data.is_some(),
        part.function_call.is_some(),
        part.function_response.is_some(),
    ]
    .into_iter()
    .filter(|present| *present)
    .count()
}

#[derive(Deserialize)]
struct FunctionResponse {
    id: Option<String>,
    name: String,
    response: Option<Value>,
    #[serde(flatten)]
    extra: Extra,
}

/// Call ids for calls that carry none, and the pairing of each response with its call: by id
/// when the response has one, else the oldest unanswered call of the same name.
struct CallIds {
    used: HashSet<String>,
    next: usize,
    pending: HashMap<String, VecDeque<String>>,
}

impl CallIds {
    fn new(contents: &[gc::Content]) -> CallIds {
        let used = contents
            .iter()
            .flat_map(|content| content.parts.iter().flatten())
            .filter_map(|part| part.function_call.as_ref()?.id.clone())
            .collect();
        CallIds {
            used,
            next: 0,
            pending: HashMap::new(),
        }
    }

    fn call(&mut self, call: &gc::FunctionCall) -> String {
        let id = match &call.id {
            Some(id) => id.clone(),
            None => loop {
                let candidate = format!("call_{}", self.next);
                self.next += 1;
                if self.used.insert(candidate.clone()) {
                    break candidate;
                }
            },
        };
        self.pending
            .entry(call.name.clone())
            .or_default()
            .push_back(id.clone());
        id
    }

    fn response(&mut self, response: &FunctionResponse) -> Result<String, BridgeError> {
        let queue = self.pending.get_mut(&response.name);
        match &response.id {
            Some(id) => {
                if let Some(queue) = queue {
                    queue.retain(|pending| pending != id);
                }
                Ok(id.clone())
            }
            None => queue
                .and_then(VecDeque::pop_front)
                .ok_or_else(|| malformed("contents.parts.functionResponse")),
        }
    }
}

fn turns(contents: &[gc::Content], rec: &mut Recorder) -> Result<Vec<Turn>, BridgeError> {
    let mut ids = CallIds::new(contents);
    let mut turns = Vec::new();
    for content in contents {
        rec.unknown("contents", &content.extra, &[])?;
        let role = match content.role.as_deref() {
            None | Some("user" | "function") => Role::User,
            Some("model") => Role::Assistant,
            Some(_) => {
                rec.unsupported("contents.role")?;
                continue;
            }
        };
        let mut pieces = Vec::new();
        for part in content.parts.iter().flatten() {
            pieces.extend(piece(part, &mut ids, rec)?);
        }
        turns.push(Turn { role, pieces });
    }
    Ok(turns)
}

fn piece(
    part: &gc::Part,
    ids: &mut CallIds,
    rec: &mut Recorder,
) -> Result<Option<Piece>, BridgeError> {
    rec.unknown("contents.parts", &part.extra, &[])?;
    if part.thought_signature.is_some() {
        rec.lossy("contents.parts.thoughtSignature");
    }
    if part.thought == Some(true) {
        rec.lossy("contents.parts.thought");
        return Ok(None);
    }
    if data_fields(part) != 1 {
        return Err(malformed("contents.parts"));
    }
    if let Some(text) = &part.text {
        return Ok(Some(Piece::Text(text.clone())));
    }
    if let Some(blob) = &part.inline_data {
        rec.unknown("contents.parts.inlineData", &blob.extra, &[])?;
        return Ok(Some(Piece::Media(Media {
            field: "contents.parts.inlineData",
            media_type: blob.mime_type.clone(),
            data: MediaData::Base64(blob.data.clone()),
            name: None,
        })));
    }
    if let Some(file) = &part.file_data {
        return file_piece(file, rec);
    }
    if let Some(call) = &part.function_call {
        rec.unknown("contents.parts.functionCall", &call.extra, &[])?;
        return Ok(Some(Piece::ToolCall {
            id: ids.call(call),
            name: call.name.clone(),
            arguments: call
                .args
                .as_ref()
                .map_or_else(|| "{}".to_owned(), |args| args.get().to_owned()),
        }));
    }
    let raw = part
        .function_response
        .as_ref()
        .ok_or_else(|| malformed("contents.parts"))?;
    let response: FunctionResponse = from_raw(raw, "contents.parts.functionResponse")?;
    rec.unknown("contents.parts.functionResponse", &response.extra, &[])?;
    let output = response.response.as_ref().unwrap_or(&Value::Null);
    let output = match output {
        Value::Null => "{}".to_owned(),
        value => to_raw(value, "contents.parts.functionResponse")?
            .get()
            .to_owned(),
    };
    Ok(Some(Piece::ToolResult {
        id: ids.response(&response)?,
        output,
        error: None,
    }))
}

/// An `https` URI is fetched under the URL policy (§8.4); `gs://` and File API URIs only
/// resolve at Gemini.
fn file_piece(file: &gc::FileData, rec: &mut Recorder) -> Result<Option<Piece>, BridgeError> {
    const FIELD: &str = "contents.parts.fileData";
    rec.unknown(FIELD, &file.extra, &[])?;
    let fetchable = is_http_url(&file.file_uri) && !file.file_uri.starts_with(FILE_API_HOST);
    match (&file.mime_type, fetchable) {
        (Some(media_type), true) => Ok(Some(Piece::Media(Media {
            field: FIELD,
            media_type: media_type.clone(),
            data: MediaData::Url(file.file_uri.clone()),
            name: None,
        }))),
        _ => {
            rec.unsupported(FIELD)?;
            Ok(None)
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FunctionDeclaration {
    name: String,
    description: Option<String>,
    parameters: Option<Value>,
    #[serde(alias = "parameters_json_schema")]
    parameters_json_schema: Option<Value>,
    #[serde(flatten)]
    extra: Extra,
}

const GOOGLE_SEARCH: &[&str] = &["googleSearch", "google_search"];

fn tools(
    source: Option<&[gc::Tool]>,
    rec: &mut Recorder,
) -> Result<(Vec<FunctionTool>, Option<&'static str>), BridgeError> {
    let mut functions = Vec::new();
    let mut web_search = None;
    for tool in source.unwrap_or_default() {
        rec.unknown("tools", &tool.extra, GOOGLE_SEARCH)?;
        if GOOGLE_SEARCH
            .iter()
            .any(|key| tool.extra.contains_key(*key))
        {
            web_search = Some("tools.googleSearch");
        }
        let Some(raw) = &tool.function_declarations else {
            continue;
        };
        rec.mapped("tools.functionDeclarations");
        let declarations: Vec<FunctionDeclaration> = from_raw(raw, "tools.functionDeclarations")?;
        for declaration in declarations {
            rec.unknown("tools.functionDeclarations", &declaration.extra, &[])?;
            let parameters = match (declaration.parameters_json_schema, declaration.parameters) {
                (Some(schema), _) => Some(schema),
                (None, Some(schema)) => Some(openapi_schema(schema)),
                (None, None) => None,
            };
            functions.push(FunctionTool {
                name: declaration.name,
                description: declaration.description,
                parameters: parameters
                    .map(|schema| to_raw(&schema, "tools.functionDeclarations.parameters"))
                    .transpose()?,
            });
        }
    }
    Ok((functions, web_search))
}

/// Gemini's OpenAPI-subset schema as JSON Schema: lower-case type names and no
/// `propertyOrdering`, which OpenAI and Anthropic refuse.
fn openapi_schema(schema: Value) -> Value {
    match schema {
        Value::Object(map) => Value::Object(
            map.into_iter()
                .filter(|(key, value)| !(key == "propertyOrdering" && value.is_array()))
                .map(|(key, value)| match (key.as_str(), value) {
                    ("type", Value::String(kind)) => (key, Value::String(kind.to_lowercase())),
                    (_, value) => (key, openapi_schema(value)),
                })
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.into_iter().map(openapi_schema).collect()),
        other => other,
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ToolConfig {
    #[serde(alias = "function_calling_config")]
    function_calling_config: Option<FunctionCallingConfig>,
    #[serde(flatten)]
    extra: Extra,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FunctionCallingConfig {
    mode: Option<String>,
    #[serde(alias = "allowed_function_names")]
    allowed_function_names: Option<Vec<String>>,
    #[serde(flatten)]
    extra: Extra,
}

/// `allowedFunctionNames` narrows the declared tools; `ANY` with one allowed name forces it.
fn tool_config(
    config: &Value,
    tools: &mut Vec<FunctionTool>,
    rec: &mut Recorder,
) -> Result<Option<Named<ToolMode>>, BridgeError> {
    const FIELD: &str = "toolConfig.functionCallingConfig";
    let config: ToolConfig = from_value(config, "toolConfig")?;
    rec.unknown("toolConfig", &config.extra, &[])?;
    let Some(calling) = config.function_calling_config else {
        return Ok(None);
    };
    rec.unknown(FIELD, &calling.extra, &[])?;
    if let Some(allowed) = &calling.allowed_function_names {
        tools.retain(|tool| allowed.contains(&tool.name));
        if tools.is_empty() {
            return Err(malformed(
                "toolConfig.functionCallingConfig.allowedFunctionNames",
            ));
        }
    }
    let mode = match calling.mode.as_deref() {
        None | Some("AUTO" | "MODE_UNSPECIFIED") => ToolMode::Auto,
        Some("VALIDATED") => {
            rec.lossy(FIELD);
            ToolMode::Auto
        }
        Some("NONE") => ToolMode::None,
        Some("ANY") => match tools.as_slice() {
            [only] if calling.allowed_function_names.is_some() => {
                ToolMode::Named(only.name.clone())
            }
            _ => ToolMode::Required,
        },
        Some(_) => return Err(malformed(FIELD)),
    };
    Ok(Some(Named::new(FIELD, mode)))
}

/// `generationConfig` keys this type does not name, in both spellings Google accepts.
const PRESENCE_PENALTY: &[&str] = &["presencePenalty", "presence_penalty"];
const FREQUENCY_PENALTY: &[&str] = &["frequencyPenalty", "frequency_penalty"];
const RESPONSE_JSON_SCHEMA: &[&str] = &["responseJsonSchema", "response_json_schema"];

fn extra_field<'a>(extra: &'a Extra, keys: &[&str]) -> Option<&'a Value> {
    keys.iter().find_map(|key| extra.get(*key))
}

fn number(value: Option<&Value>, field: &str) -> Result<Option<f64>, BridgeError> {
    value
        .map(|value| value.as_f64().ok_or_else(|| malformed(field)))
        .transpose()
}

fn generation(config: gc::GenerationConfig, rec: &mut Recorder) -> Result<Dialog, BridgeError> {
    let known: Vec<&str> = [PRESENCE_PENALTY, FREQUENCY_PENALTY, RESPONSE_JSON_SCHEMA].concat();
    rec.unknown("generationConfig", &config.extra, &known)?;
    let presence = number(
        extra_field(&config.extra, PRESENCE_PENALTY),
        "generationConfig.presencePenalty",
    )?;
    let frequency = number(
        extra_field(&config.extra, FREQUENCY_PENALTY),
        "generationConfig.frequencyPenalty",
    )?;
    let format = format(
        config.response_mime_type.as_deref(),
        extra_field(&config.extra, RESPONSE_JSON_SCHEMA),
        config.response_schema.as_deref(),
        rec,
    )?;
    let reasoning = match config.thinking_config {
        Some(thinking) => reasoning(thinking, rec)?,
        None => None,
    };
    Ok(Dialog {
        temperature: config.temperature,
        top_p: config.top_p,
        top_k: config
            .top_k
            .map(|top_k| Named::new("generationConfig.topK", top_k)),
        n: config
            .candidate_count
            .map(|n| Named::new("generationConfig.candidateCount", n)),
        max_tokens: config
            .max_output_tokens
            .map(|cap| Named::new("generationConfig.maxOutputTokens", cap)),
        stop: config
            .stop_sequences
            .map(|stop| Named::new("generationConfig.stopSequences", stop)),
        seed: config
            .seed
            .map(|seed| Named::new("generationConfig.seed", seed)),
        presence_penalty: presence.map(|p| Named::new("generationConfig.presencePenalty", p)),
        frequency_penalty: frequency.map(|p| Named::new("generationConfig.frequencyPenalty", p)),
        format,
        reasoning,
        ..Dialog::default()
    })
}

/// JSON output needs `application/json`; a JSON Schema is taken as is, Gemini's OpenAPI
/// schema is converted first.
fn format(
    mime: Option<&str>,
    json_schema: Option<&Value>,
    openapi: Option<&serde_json::value::RawValue>,
    rec: &mut Recorder,
) -> Result<Option<Named<Format>>, BridgeError> {
    const SCHEMA_FIELD: &str = "generationConfig.responseSchema";
    const MIME_FIELD: &str = "generationConfig.responseMimeType";
    let schema = match (json_schema, openapi) {
        (Some(schema), _) => Some(schema.clone()),
        (None, Some(raw)) => Some(openapi_schema(from_raw(raw, SCHEMA_FIELD)?)),
        (None, None) => None,
    };
    match (mime, schema) {
        (Some("application/json"), Some(schema)) => Ok(Some(Named::new(
            SCHEMA_FIELD,
            Format::Schema(SchemaFormat {
                name: SCHEMA_NAME.to_owned(),
                description: None,
                schema: Some(to_raw(&schema, SCHEMA_FIELD)?),
                strict: None,
            }),
        ))),
        (Some("application/json"), None) => Ok(Some(Named::new(MIME_FIELD, Format::JsonObject))),
        (None | Some("text/plain"), None) => Ok(None),
        (None | Some("text/plain"), Some(_)) => {
            rec.unsupported(SCHEMA_FIELD)?;
            Ok(None)
        }
        (Some(_), _) => {
            rec.unsupported(MIME_FIELD)?;
            Ok(None)
        }
    }
}

/// `thinkingBudget`: 0 turns thinking off, -1 lets the model choose, a positive value is the
/// budget. `thinkingLevel` is an effort tier.
fn reasoning(
    thinking: gc::ThinkingConfig,
    rec: &mut Recorder,
) -> Result<Option<Named<Reasoning>>, BridgeError> {
    const BUDGET: &str = "generationConfig.thinkingConfig.thinkingBudget";
    const LEVEL: &str = "generationConfig.thinkingConfig.thinkingLevel";
    rec.unknown("generationConfig.thinkingConfig", &thinking.extra, &[])?;
    if thinking.include_thoughts.is_some() {
        rec.lossy("generationConfig.thinkingConfig.includeThoughts");
    }
    match (thinking.thinking_budget, thinking.thinking_level) {
        (Some(_), Some(_)) => Err(malformed("generationConfig.thinkingConfig")),
        (Some(0), None) => Ok(Some(Named::new(BUDGET, Reasoning::Off))),
        (Some(-1), None) => Ok(Some(Named::new(BUDGET, Reasoning::Dynamic))),
        (Some(budget), None) => {
            let budget = u64::try_from(budget).map_err(|_| malformed(BUDGET))?;
            Ok(Some(Named::new(BUDGET, Reasoning::Budget(budget))))
        }
        (None, Some(level)) => Ok(Some(Named::new(
            LEVEL,
            Reasoning::Effort(level.to_lowercase()),
        ))),
        (None, None) => Ok(None),
    }
}

fn gemini_finish(finish: Finish) -> &'static str {
    match finish {
        Finish::Stop | Finish::ToolCalls => "STOP",
        Finish::Length => "MAX_TOKENS",
        Finish::ContentFilter => "SAFETY",
        Finish::Other => "OTHER",
    }
}

/// `candidatesTokenCount` leaves out thoughts, which `thoughtsTokenCount` carries, so the three
/// counts still add up to the total.
fn gemini_usage(tokens: &Tokens, rec: &mut Recorder) -> gc::UsageMetadata {
    lose_tier(tokens, rec);
    if tokens.cache_write > 0 {
        rec.lossy("usageMetadata.cache_creation_input_tokens");
    }
    if tokens.audio_in > 0 || tokens.audio_out > 0 {
        rec.lossy("usageMetadata.audio_tokens");
    }
    gc::UsageMetadata {
        prompt_token_count: Some(tokens.input),
        candidates_token_count: Some(tokens.output.saturating_sub(tokens.reasoning)),
        cached_content_token_count: (tokens.cache_read > 0).then_some(tokens.cache_read),
        thoughts_token_count: (tokens.reasoning > 0).then_some(tokens.reasoning),
        tool_use_prompt_token_count: None,
        total_token_count: Some(tokens.total()),
        extra: Extra::new(),
    }
}

fn call_args(arguments: &str) -> Result<Box<RawValue>, BridgeError> {
    let text = match arguments.trim() {
        "" => "{}",
        text => text,
    };
    let value: Value = serde_json::from_str(text).map_err(|_| malformed("tool_calls.arguments"))?;
    if !value.is_object() {
        return Err(malformed("tool_calls.arguments"));
    }
    to_raw(&value, "tool_calls.arguments")
}

fn text_part(text: String, thought: bool) -> gc::Part {
    gc::Part {
        text: Some(text),
        thought: thought.then_some(true),
        ..gc::Part::default()
    }
}

fn call_part(id: String, name: String, arguments: &str) -> Result<gc::Part, BridgeError> {
    Ok(gc::Part {
        function_call: Some(gc::FunctionCall {
            id: Some(id),
            name,
            args: Some(call_args(arguments)?),
            extra: Extra::new(),
        }),
        ..gc::Part::default()
    })
}

fn gemini_parts(
    parts: Vec<Out>,
    thoughts: bool,
    rec: &mut Recorder,
) -> Result<Vec<gc::Part>, BridgeError> {
    let mut out = Vec::new();
    for part in parts {
        match part {
            Out::Text(text) => out.push(text_part(text, false)),
            Out::Refusal(text) => {
                rec.lossy("refusal");
                out.push(text_part(text, false));
            }
            Out::Thought(text) if text.is_empty() || !thoughts => {}
            Out::Thought(text) => out.push(text_part(text, true)),
            Out::Sealed(state) => rec.lossy(state.lost()),
            Out::Call {
                id,
                name,
                arguments,
            } => out.push(call_part(id, name, &arguments)?),
        }
    }
    Ok(out)
}

fn content_of(parts: Vec<gc::Part>) -> gc::Content {
    gc::Content {
        role: Some("model".to_owned()),
        parts: Some(parts),
        extra: Extra::new(),
    }
}

fn gemini_response(
    reply: Reply,
    cx: &ReplyCx<'_>,
    rec: &mut Recorder,
) -> Result<gc::Response, ResponseError> {
    let usage = reply.usage.as_ref().map(|tokens| gemini_usage(tokens, rec));
    let mut candidates = Vec::new();
    for choice in reply.choices {
        candidates.push(gc::Candidate {
            content: Some(content_of(gemini_parts(
                choice.parts,
                cx.reasoning_requested,
                rec,
            )?)),
            finish_reason: Some(gemini_finish(choice.finish).to_owned()),
            index: Some(choice.index),
            extra: Extra::new(),
        });
    }
    Ok(gc::Response {
        candidates: Some(candidates),
        usage_metadata: usage,
        model_version: Some(reply.model),
        response_id: Some(reply.id),
        extra: Extra::new(),
    })
}

pub fn from_chat(
    dst: chat::Response,
    cx: &ReplyCx<'_>,
) -> Result<(gc::Response, LossyReport), ResponseError> {
    respond(dst, cx, reply_from_chat, gemini_response)
}

pub fn from_messages(
    dst: messages::Response,
    cx: &ReplyCx<'_>,
) -> Result<(gc::Response, LossyReport), ResponseError> {
    respond(dst, cx, reply_from_messages, gemini_response)
}

pub fn from_responses(
    dst: responses::Response,
    cx: &ReplyCx<'_>,
) -> Result<(gc::Response, LossyReport), ResponseError> {
    respond(dst, cx, reply_from_responses, gemini_response)
}

struct PendingCall {
    id: String,
    name: String,
    arguments: String,
}

/// Gemini sends a function call whole, so calls are held until the stream ends.
pub(super) struct GeminiWriter {
    id: String,
    model: String,
    thoughts: bool,
    calls: BTreeMap<(u32, u32), PendingCall>,
    finishes: BTreeMap<u32, Finish>,
    usage: Option<Tokens>,
}

impl GeminiWriter {
    pub(super) fn new(thoughts: bool) -> GeminiWriter {
        GeminiWriter {
            id: String::new(),
            model: String::new(),
            thoughts,
            calls: BTreeMap::new(),
            finishes: BTreeMap::new(),
            usage: None,
        }
    }

    fn chunk(&self, candidates: Vec<gc::Candidate>, usage: Option<gc::UsageMetadata>) -> gc::Chunk {
        gc::Chunk {
            candidates: Some(candidates),
            usage_metadata: usage,
            model_version: Some(self.model.clone()),
            response_id: Some(self.id.clone()),
            extra: Extra::new(),
        }
    }

    fn delta(&self, choice: u32, part: gc::Part) -> gc::Chunk {
        let candidate = gc::Candidate {
            content: Some(content_of(vec![part])),
            finish_reason: None,
            index: Some(choice),
            extra: Extra::new(),
        };
        self.chunk(vec![candidate], None)
    }

    fn last(&mut self, rec: &mut Recorder) -> Result<gc::Chunk, StreamFault> {
        let mut finishes = std::mem::take(&mut self.finishes);
        if finishes.is_empty() {
            finishes.insert(0, Finish::Stop);
        }
        let mut candidates = Vec::new();
        for (choice, finish) in finishes {
            let mut parts = Vec::new();
            for ((_, _), call) in self.calls.iter().filter(|((c, _), _)| *c == choice) {
                let part = call_part(call.id.clone(), call.name.clone(), &call.arguments)
                    .map_err(|_| StreamFault::Malformed)?;
                parts.push(part);
            }
            candidates.push(gc::Candidate {
                content: (!parts.is_empty()).then(|| content_of(parts)),
                finish_reason: Some(gemini_finish(finish).to_owned()),
                index: Some(choice),
                extra: Extra::new(),
            });
        }
        let usage = self.usage.take().map(|tokens| gemini_usage(&tokens, rec));
        Ok(self.chunk(candidates, usage))
    }
}

impl Writer for GeminiWriter {
    type Event = gc::Chunk;

    fn push(&mut self, ev: Ev, rec: &mut Recorder) -> Result<Vec<gc::Chunk>, StreamFault> {
        match ev {
            Ev::Start { id, model } => {
                self.id = id;
                self.model = model;
                Ok(Vec::new())
            }
            Ev::Text { choice, text } => Ok(vec![self.delta(choice, text_part(text, false))]),
            Ev::Refusal { choice, text } => {
                rec.lossy("refusal");
                Ok(vec![self.delta(choice, text_part(text, false))])
            }
            Ev::Thought { text, .. } if text.is_empty() || !self.thoughts => Ok(Vec::new()),
            Ev::Thought { choice, text } => Ok(vec![self.delta(choice, text_part(text, true))]),
            Ev::Sealed { state, .. } => {
                rec.lossy(state.lost());
                Ok(Vec::new())
            }
            Ev::ToolStart {
                choice,
                slot,
                id,
                name,
            } => {
                let call = PendingCall {
                    id,
                    name,
                    arguments: String::new(),
                };
                self.calls.insert((choice, slot), call);
                Ok(Vec::new())
            }
            Ev::ToolArgs { choice, slot, json } => {
                let call = self
                    .calls
                    .get_mut(&(choice, slot))
                    .ok_or(StreamFault::Malformed)?;
                call.arguments.push_str(&json);
                Ok(Vec::new())
            }
            Ev::Finish { choice, finish } => {
                self.finishes.insert(choice, finish);
                Ok(Vec::new())
            }
            Ev::Usage(tokens) => {
                self.usage = Some(tokens);
                Ok(Vec::new())
            }
            Ev::End => Ok(vec![self.last(rec)?]),
        }
    }
}

pub fn stream_from_chat<S>(
    dst: S,
    cx: &ReplyCx<'_>,
) -> impl Stream<Item = Result<Streamed<gc::Chunk>, StreamFault>> + use<S>
where
    S: Stream<Item = Result<chat::Chunk, StreamFault>>,
{
    drive(
        dst,
        ChatReader::new(cx.ids),
        GeminiWriter::new(cx.reasoning_requested),
        cx.bridge.unsupported,
    )
}

pub fn stream_from_messages<S>(
    dst: S,
    cx: &ReplyCx<'_>,
) -> impl Stream<Item = Result<Streamed<gc::Chunk>, StreamFault>> + use<S>
where
    S: Stream<Item = Result<messages::StreamEvent, StreamFault>>,
{
    drive(
        dst,
        MessagesReader::new(cx.ids),
        GeminiWriter::new(cx.reasoning_requested),
        cx.bridge.unsupported,
    )
}

pub fn stream_from_responses<S>(
    dst: S,
    cx: &ReplyCx<'_>,
) -> impl Stream<Item = Result<Streamed<gc::Chunk>, StreamFault>> + use<S>
where
    S: Stream<Item = Result<responses::StreamEvent, StreamFault>>,
{
    drive(
        dst,
        ResponsesReader::new(cx.ids),
        GeminiWriter::new(cx.reasoning_requested),
        cx.bridge.unsupported,
    )
}
