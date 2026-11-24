//! The intermediate representation both wire formats are converted through (plan P9 Task 14).
//! A question or an answer is whatever the format-neutral reading of it is; the two wire modules
//! turn it into and out of their own shape.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use sha2::Digest;

use super::{DecisionsError, invalid};
use crate::usage::{Usage, UsageSource};

pub type Json = Value;

/// An embedded image, audio clip or video. A URL is a data URL, or for images an http(s) URL.
#[derive(Debug, Clone, PartialEq)]
pub enum Media {
    Url(String),
    Base64 {
        content_type: String,
        base64: String,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum Part {
    Text(String),
    Image { url: String, detail: Option<String> },
}

#[derive(Debug, Clone, PartialEq)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<Part>),
}

/// A user message of an OpenAI Decisions input.
#[derive(Debug, Clone, PartialEq)]
pub struct Message {
    pub content: MessageContent,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Input {
    State { state: Json, images: Vec<Media> },
    Messages(Vec<Message>),
}

impl Input {
    /// What the model is asked about: a state as it is, the texts of the messages (image parts
    /// left out) joined by a blank line.
    pub fn state(&self) -> Json {
        match self {
            Input::State { state, .. } => state.clone(),
            Input::Messages(messages) => Value::String(
                messages
                    .iter()
                    .flat_map(|message| match &message.content {
                        MessageContent::Text(content) => vec![content.as_str()],
                        MessageContent::Parts(parts) => parts
                            .iter()
                            .filter_map(|part| match part {
                                Part::Text(content) => Some(content.as_str()),
                                Part::Image { .. } => None,
                            })
                            .collect(),
                    })
                    .collect::<Vec<_>>()
                    .join("\n\n"),
            ),
        }
    }

    /// The images the input carries, in order: those of a state, or the `input_image` parts of the
    /// messages (each as the URL it names).
    pub fn images(&self) -> Vec<Media> {
        match self {
            Input::State { images, .. } => images.clone(),
            Input::Messages(messages) => messages
                .iter()
                .filter_map(|message| match &message.content {
                    MessageContent::Text(_) => None,
                    MessageContent::Parts(parts) => Some(parts),
                })
                .flatten()
                .filter_map(|part| match part {
                    Part::Image { url, .. } => Some(Media::Url(url.clone())),
                    Part::Text(_) => None,
                })
                .collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Asset {
    pub typed: bool,
    pub format: String,
    pub data_base64: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ChoiceValue {
    Text(String),
    Flag(bool),
}

impl ChoiceValue {
    /// The key a SystemOne answer names this value by.
    pub fn key(&self) -> String {
        match self {
            ChoiceValue::Text(text) => text.clone(),
            ChoiceValue::Flag(true) => "true".to_owned(),
            ChoiceValue::Flag(false) => "false".to_owned(),
        }
    }

    pub fn to_json(&self) -> Value {
        match self {
            ChoiceValue::Text(text) => Value::String(text.clone()),
            ChoiceValue::Flag(flag) => Value::Bool(*flag),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChoiceOption {
    pub value: ChoiceValue,
    pub description: Option<Json>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScoreLevel {
    pub label: Json,
    pub description: Option<String>,
}

/// What makes a yes/no question true and what makes it false; a rule may be present and null.
#[derive(Debug, Clone, PartialEq)]
pub struct Criteria(pub Vec<(bool, Option<Json>)>);

#[derive(Debug, Clone, PartialEq)]
pub enum IrQuestion {
    Predicate {
        name: Option<String>,
        instructions: Option<Json>,
        criteria: Option<Criteria>,
        extra: Map<String, Value>,
    },
    Choice {
        name: Option<String>,
        instructions: Option<Json>,
        choices: Vec<ChoiceOption>,
        extra: Map<String, Value>,
    },
    Score {
        name: Option<String>,
        instructions: Option<Json>,
        levels: Vec<ScoreLevel>,
        extra: Map<String, Value>,
    },
    Box {
        name: Option<String>,
        instructions: Json,
        extra: Map<String, Value>,
    },
}

impl IrQuestion {
    pub fn name(&self) -> Option<&str> {
        match self {
            IrQuestion::Predicate { name, .. }
            | IrQuestion::Choice { name, .. }
            | IrQuestion::Score { name, .. }
            | IrQuestion::Box { name, .. } => name.as_deref(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct IrRequest {
    pub input: Input,
    pub questions: Vec<IrQuestion>,
    pub safety_identifier: Option<String>,
    pub assets: BTreeMap<String, Asset>,
    pub audio: Vec<Media>,
    pub videos: Vec<Media>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BoxGeometry {
    pub top: f64,
    pub bottom: f64,
    pub left: f64,
    pub right: f64,
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChoiceProbability {
    pub value: ChoiceValue,
    pub probability: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScoreProbability {
    pub value: i64,
    pub label: Json,
    pub probability: f64,
}

/// What a provider answered to one question. A refusal is an answer that does not exist: nothing
/// is made up for a question the provider did not answer.
#[derive(Debug, Clone, PartialEq)]
pub enum IrAnswer {
    Predicate {
        probability: f64,
        extra: Map<String, Value>,
    },
    Choice {
        choice: ChoiceValue,
        confidence: f64,
        probabilities: Vec<ChoiceProbability>,
        extra: Map<String, Value>,
    },
    Score {
        score: f64,
        confidence: f64,
        probabilities: Vec<ScoreProbability>,
        extra: Map<String, Value>,
    },
    Box {
        geometry: BoxGeometry,
        confidence: Option<f64>,
        extra: Map<String, Value>,
    },
    Refusal,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct IrUsage {
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cached_tokens: i64,
    pub cache_write_tokens: i64,
    pub reasoning_tokens: i64,
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IrResponse {
    pub model: Option<String>,
    pub answers: Vec<IrAnswer>,
    pub usage: Option<IrUsage>,
    pub extra: Map<String, Value>,
}

/// The keys SystemOne names the questions by: their names, or their positions when the names do
/// not name every question exactly once.
pub fn systemone_keys(questions: &[IrQuestion]) -> Vec<String> {
    let names: Vec<&str> = questions.iter().filter_map(IrQuestion::name).collect();
    let mut distinct = names.clone();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct.len() == questions.len() {
        return names.into_iter().map(str::to_owned).collect();
    }
    (0..questions.len())
        .map(|index| index.to_string())
        .collect()
}

/// A value as the text a prompt carries: a string as it is, anything else as JSON text in the
/// separators and escapes of Python's `json.dumps`.
pub fn text(value: &Json) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => {
            let mut out = String::new();
            dump(other, &mut out);
            out
        }
    }
}

fn dump(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
        Value::Number(number) => out.push_str(&number.to_string()),
        Value::String(text) => dump_str(text, out),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                dump(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (index, (key, item)) in map.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                dump_str(key, out);
                out.push_str(": ");
                dump(item, out);
            }
            out.push('}');
        }
    }
}

fn dump_str(text: &str, out: &mut String) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ch if (' '..='~').contains(&ch) => out.push(ch),
            ch => {
                let mut units = [0u16; 2];
                for unit in ch.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
        }
    }
    out.push('"');
}

fn token(text: &str) -> bool {
    !text.is_empty()
        && !text
            .chars()
            .any(|c| c == ';' || c == ',' || c.is_whitespace())
}

fn base64_payload(text: &str) -> bool {
    let body = text.trim_end_matches('=');
    text.len() - body.len() <= 2
        && !body.is_empty()
        && body
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '_' | '-'))
}

fn lower_prefix<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    let head = text.get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix)
        .then(|| text.get(prefix.len()..))?
}

fn image_data_url(text: &str) -> bool {
    let Some(rest) = lower_prefix(text, "data:image/") else {
        return false;
    };
    let Some((header, payload)) = rest.split_once(',') else {
        return false;
    };
    let mut segments = header.split(';');
    let kind_ok = segments.next().is_some_and(token);
    let params: Vec<&str> = segments.collect();
    kind_ok
        && params
            .last()
            .is_some_and(|last| last.eq_ignore_ascii_case("base64"))
        && params.iter().all(|segment| token(segment))
        && base64_payload(payload)
}

fn remote_image_url(text: &str) -> bool {
    lower_prefix(text, "https://")
        .or_else(|| lower_prefix(text, "http://"))
        .is_some_and(|rest| !rest.is_empty() && !rest.chars().any(char::is_whitespace))
}

fn clip_data_url(text: &str, kind: &str) -> bool {
    let Some(rest) = text.strip_prefix(kind) else {
        return false;
    };
    let kind_len = rest
        .find(|c: char| c == ';' || c == ',' || c.is_whitespace())
        .unwrap_or(rest.len());
    let (name, tail) = rest.split_at(kind_len);
    token(name)
        && tail
            .strip_prefix(";base64,")
            .is_some_and(|payload| !payload.is_empty() && !payload.contains('\n'))
}

/// Which medium a [`Media`] is read as; each has its own accepted forms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    Audio,
    Video,
}

impl MediaKind {
    fn media_prefix(self) -> &'static str {
        match self {
            MediaKind::Image => "image/",
            MediaKind::Audio => "audio/",
            MediaKind::Video => "video/",
        }
    }

    fn accepts_url(self, text: &str) -> bool {
        match self {
            MediaKind::Image => image_data_url(text) || remote_image_url(text),
            MediaKind::Audio => clip_data_url(text, "data:audio/"),
            MediaKind::Video => clip_data_url(text, "data:video/"),
        }
    }
}

impl Media {
    pub fn parse(value: &Value, path: &str, kind: MediaKind) -> Result<Media, DecisionsError> {
        match value {
            Value::String(text) if kind.accepts_url(text) => Ok(Media::Url(text.clone())),
            Value::String(_) => Err(invalid(path, "is not an accepted data URL or URL")),
            Value::Object(map) => {
                super::forbid_unknown(map, &["content_type", "base64"], path)?;
                let content_type = super::as_str(
                    super::required(map, "content_type", path)?,
                    &super::join(path, "content_type"),
                )?;
                let base64 = super::as_str(
                    super::required(map, "base64", path)?,
                    &super::join(path, "base64"),
                )?;
                let tail = content_type.strip_prefix(kind.media_prefix());
                if !tail
                    .is_some_and(|tail| !tail.is_empty() && !tail.chars().any(char::is_whitespace))
                {
                    return Err(invalid(
                        &super::join(path, "content_type"),
                        format!("must be a {}* media type", kind.media_prefix()),
                    ));
                }
                if base64.is_empty() {
                    return Err(invalid(&super::join(path, "base64"), "must not be empty"));
                }
                Ok(Media::Base64 {
                    content_type: content_type.to_owned(),
                    base64: base64.to_owned(),
                })
            }
            _ => Err(invalid(path, "must be a string or an object")),
        }
    }

    /// Whether the image is carried in the request itself: a `data:image/...;base64,` URL or an
    /// `image/*` base64 object, not an address.
    pub fn is_inline_image(&self) -> bool {
        match self {
            Media::Url(url) => image_data_url(url),
            Media::Base64 {
                content_type,
                base64,
            } => {
                lower_prefix(content_type, "image/").is_some_and(|rest| !rest.is_empty())
                    && !base64.is_empty()
            }
        }
    }

    /// The form audio and video take on the wire.
    pub fn clip_json(&self) -> Value {
        match self {
            Media::Url(url) => Value::String(url.clone()),
            Media::Base64 {
                content_type,
                base64,
            } => serde_json::json!({ "content_type": content_type, "base64": base64 }),
        }
    }
}

/// The media type of an image: the one of a base64 object, or the one a data URL names, else none.
pub fn image_media_type(image: &Media) -> Option<String> {
    match image {
        Media::Base64 { content_type, .. } => Some(media_type(content_type)),
        Media::Url(url) => lower_prefix(url, "data:").map(media_type),
    }
}

fn media_type(content_type: &str) -> String {
    content_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_lowercase()
}

impl Asset {
    pub fn parse(value: &Value, path: &str) -> Result<Asset, DecisionsError> {
        let map = super::as_object(value, path)?;
        super::forbid_unknown(map, &["type", "format", "data_base64"], path)?;
        let typed = match super::optional(map, "type") {
            None => false,
            Some(Value::String(kind)) if kind == "image" => true,
            Some(_) => return Err(invalid(&super::join(path, "type"), "must be `image`")),
        };
        let format = super::as_str(
            super::required(map, "format", path)?,
            &super::join(path, "format"),
        )?;
        if !matches!(format, "png" | "jpg" | "jpeg") {
            return Err(invalid(
                &super::join(path, "format"),
                "must be png, jpg or jpeg",
            ));
        }
        let data = super::as_str(
            super::required(map, "data_base64", path)?,
            &super::join(path, "data_base64"),
        )?;
        let body = data.trim_end_matches('=');
        let padded_ok = data.len() - body.len() <= 2
            && !body.is_empty()
            && body
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '/'));
        if !padded_ok {
            return Err(invalid(
                &super::join(path, "data_base64"),
                "must be base64 without a data: prefix",
            ));
        }
        Ok(Asset {
            typed,
            format: format.to_owned(),
            data_base64: data.to_owned(),
        })
    }

    pub fn to_json(&self) -> Value {
        let mut map = Map::new();
        if self.typed {
            map.insert("type".to_owned(), Value::String("image".to_owned()));
        }
        map.insert("format".to_owned(), Value::String(self.format.clone()));
        map.insert(
            "data_base64".to_owned(),
            Value::String(self.data_base64.clone()),
        );
        Value::Object(map)
    }
}

/// An asset reference names where an image belongs: not blank, at most 1024 bytes of UTF-8.
pub fn check_asset_reference(reference: &str, path: &str) -> Result<(), DecisionsError> {
    if reference.chars().all(char::is_whitespace) {
        return Err(invalid(path, "an asset reference must not be blank"));
    }
    if reference.len() > 1024 {
        return Err(invalid(
            path,
            "an asset reference can be at most 1024 bytes of UTF-8",
        ));
    }
    Ok(())
}

const OUTPUT_TOKENS_PER_QUESTION: u64 = 64;
const OUTPUT_TOKENS_PER_OPTION: u64 = 16;

impl IrRequest {
    /// The most tokens the answers can take, for a cost bound: a fixed share of every question and
    /// a share of every choice or level it lists (each carries a probability).
    pub fn output_token_bound(&self) -> u64 {
        self.questions.iter().fold(0u64, |total, question| {
            let options = match question {
                IrQuestion::Choice { choices, .. } => choices.len(),
                IrQuestion::Score { levels, .. } => levels.len(),
                IrQuestion::Predicate { .. } | IrQuestion::Box { .. } => 0,
            };
            let options = u64::try_from(options).unwrap_or(u64::MAX);
            total
                .saturating_add(OUTPUT_TOKENS_PER_QUESTION)
                .saturating_add(options.saturating_mul(OUTPUT_TOKENS_PER_OPTION))
        })
    }
}

fn count(value: i64) -> u64 {
    u64::try_from(value).unwrap_or(0)
}

/// The usage a response reports. Tokens read from the cache are not part of the uncached input,
/// reasoning tokens are not part of the plain output; a response with no usage reports nothing
/// and is settled on the endpoint's own estimate.
pub fn usage_of(reported: Option<&IrUsage>) -> Usage {
    let Some(reported) = reported else {
        return Usage {
            requests: 1,
            usage_source: UsageSource::Estimated,
            ..Usage::default()
        };
    };
    let cached = count(reported.cached_tokens);
    let reasoning = count(reported.reasoning_tokens);
    Usage {
        requests: 1,
        input_uncached: count(reported.input_tokens).saturating_sub(cached),
        cache_read: cached,
        cache_write_5m: count(reported.cache_write_tokens),
        output_text: count(reported.output_tokens).saturating_sub(reasoning),
        output_reasoning: reasoning,
        usage_source: UsageSource::Upstream,
        ..Usage::default()
    }
}

const ASSET_FORMATS: [(&str, &str); 3] = [
    ("image/png", "png"),
    ("image/jpeg", "jpg"),
    ("image/jpg", "jpg"),
];

fn image_reference(url: &str) -> String {
    let digest = hex::encode(sha2::Sha256::digest(url.as_bytes()));
    format!("image-{}", &digest[..32])
}

fn image_asset(url: &str) -> Option<Asset> {
    let media = image_media_type(&Media::Url(url.to_owned()))?;
    let format = ASSET_FORMATS
        .iter()
        .find_map(|(kind, format)| (*kind == media).then_some(*format))?;
    let data = url.split_once(',')?.1;
    Some(Asset {
        typed: true,
        format: format.to_owned(),
        data_base64: data.replace('-', "+").replace('_', "/"),
    })
}

fn message_texts(message: &Message) -> Vec<String> {
    match &message.content {
        MessageContent::Text(text) => vec![text.clone()],
        MessageContent::Parts(parts) => parts
            .iter()
            .map(|part| match part {
                Part::Text(text) => text.clone(),
                Part::Image { url, .. } => match image_asset(url) {
                    Some(_) => image_reference(url),
                    None => url.clone(),
                },
            })
            .collect(),
    }
}

/// A messages input as a state with its png and jpeg images moved into assets: the state names
/// each image by a reference (a hash of its URL) where the message held the image. Any other
/// image stays in the text as its URL. A state input is left as it is.
pub fn images_as_assets(request: IrRequest) -> IrRequest {
    let Input::Messages(messages) = &request.input else {
        return request;
    };
    let state = messages
        .iter()
        .flat_map(message_texts)
        .collect::<Vec<_>>()
        .join("\n\n");
    let moved = messages
        .iter()
        .filter_map(|message| match &message.content {
            MessageContent::Parts(parts) => Some(parts),
            MessageContent::Text(_) => None,
        })
        .flatten()
        .filter_map(|part| match part {
            Part::Image { url, .. } => Some((image_reference(url), image_asset(url)?)),
            Part::Text(_) => None,
        });
    let mut assets = request.assets.clone();
    assets.extend(moved);
    IrRequest {
        input: Input::State {
            state: Value::String(state),
            images: Vec::new(),
        },
        assets,
        ..request
    }
}
