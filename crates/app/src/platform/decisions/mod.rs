//! The decisions, SystemOne and extraction endpoints (design §8.23.3): the three calls over the
//! native `DecisionsProvider` and `ExtractionProvider`, and the step before them that makes every
//! image the client named by address inline.
//!
//! The upstream carries the gateway's credentials, so no address a client wrote ever reaches it.
//! An image given by URL is fetched by the gateway through the outbound URL policy (which refuses
//! private and metadata addresses and follows no redirect) and sent inline, under a count limit
//! and a byte budget that are enforced before the next fetch is started. An extraction takes data
//! URLs only. What a deployment cannot take of a request is refused with its reason, never cut
//! out of the request.

mod endpoints;

use std::collections::BTreeMap;
use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use litellm_domain::controls::parse_controls;
use litellm_domain::decisions::extraction::{self, DropPolicy, ExtractionImage, ExtractionRequest};
use litellm_domain::decisions::ir::{Input, IrQuestion, IrRequest, Media, image_media_type, text};
use litellm_domain::decisions::{DecisionsError, openai, systemone};
use litellm_ports::decisions::{DecisionsCaps, ImageLimits};
use litellm_ports::media::{DocumentFetcher, FetchError, FetchScope};
use litellm_protocol::Extra;
use serde_json::{Map, Value};
use url::Url;

pub use endpoints::{DecisionsEndpoint, ExtractionEndpoint, SystemOneEndpoint};

use crate::error::AppError;
use crate::inference::media::refuse_references;
use crate::inference::ocr::{IMAGES, looks_like};
use crate::inference::unique_keys;
use crate::platform::error::PlatformError;

/// The caller's format of a decisions request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionsForm {
    OpenAi,
    SystemOne,
}

/// What a request may name by address, and how much the gateway reads for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageFetchLimits {
    /// The most addresses one request may name.
    pub max_images: usize,
    /// The most bytes one image may have.
    pub max_image_bytes: u64,
    /// The most bytes all the images fetched for one request may have.
    pub max_total_bytes: u64,
}

impl Default for ImageFetchLimits {
    fn default() -> ImageFetchLimits {
        ImageFetchLimits {
            max_images: 8,
            max_image_bytes: 10 * 1024 * 1024,
            max_total_bytes: 20 * 1024 * 1024,
        }
    }
}

/// The keys a body carries for the gateway itself. The pipeline takes the first three out before
/// it reads the request; the others are read by the gateway and never sent upstream.
const CONTROL_KEYS: [&str; 3] = ["litellm", "guardrails", "policies"];
const CONSUMED_KEYS: [&str; 3] = ["stream", "user", "metadata"];
/// The keys that say which unknown keys of an extraction may be dropped.
const DROP_KEYS: [&str; 2] = ["drop_params", "additional_drop_params"];

fn invalid(reason: impl Into<String>) -> AppError {
    AppError::InvalidRequest {
        reason: reason.into(),
    }
}

fn refused(error: DecisionsError) -> AppError {
    invalid(error.to_string())
}

fn is_remote(url: &str) -> bool {
    let lower = url.trim_start().to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

/// Why `body` may not be served as a streaming request: a `stream` that is true. A value that is
/// neither a boolean nor null is not a valid request.
pub(crate) fn require_unary(body: &Map<String, Value>) -> Result<(), AppError> {
    match body.get("stream") {
        None | Some(Value::Null | Value::Bool(false)) => Ok(()),
        Some(Value::Bool(true)) => Err(AppError::Platform(PlatformError::StreamingNotSupported)),
        Some(_) => Err(invalid("`stream` must be a boolean")),
    }
}

fn map_of(body: &Extra) -> Map<String, Value> {
    body.iter()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

fn without(body: &Map<String, Value>, keys: &[&[&str]]) -> Map<String, Value> {
    body.iter()
        .filter(|(key, _)| !keys.iter().any(|set| set.contains(&key.as_str())))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

/// The questions a decisions body asks, in the caller's format.
pub(crate) fn caller_ir(form: DecisionsForm, body: &Extra) -> Result<IrRequest, DecisionsError> {
    let value = Value::Object(map_of(body));
    match form {
        DecisionsForm::OpenAi => openai::parse(&value).map(|request| openai::to_ir(&request)),
        DecisionsForm::SystemOne => {
            systemone::parse(&value).map(|request| systemone::to_ir(&request))
        }
    }
}

fn question_extra(question: &IrQuestion) -> &Map<String, Value> {
    match question {
        IrQuestion::Predicate { extra, .. }
        | IrQuestion::Choice { extra, .. }
        | IrQuestion::Score { extra, .. }
        | IrQuestion::Box { extra, .. } => extra,
    }
}

/// What may not go upstream: an image that is not in the request itself, and a field the
/// adapter forwards as it came that names a resource.
fn gate(ir: &IrRequest) -> Result<(), AppError> {
    if ir
        .input
        .images()
        .iter()
        .any(|image| !image.is_inline_image())
    {
        return Err(invalid(
            "an image must be sent inline as a data URL or an image/* base64 object",
        ));
    }
    ir.questions
        .iter()
        .try_for_each(|question| {
            refuse_references(&Value::Object(question_extra(question).clone()), &[])
        })
        .map_err(invalid)
}

/// The final judgement of a decisions request: the format, the gate and the unary rule.
pub(crate) fn validated(form: DecisionsForm, body: &Extra) -> Result<IrRequest, AppError> {
    require_unary(&map_of(body))?;
    let ir = caller_ir(form, body).map_err(refused)?;
    gate(&ir)?;
    Ok(ir)
}

/// The request an extraction body holds, judged strictly: a key extraction does not define is
/// refused, and nothing that names a resource goes upstream.
pub(crate) fn validated_extraction(body: &Extra) -> Result<ExtractionRequest, AppError> {
    let map = map_of(body);
    require_unary(&map)?;
    let view = Value::Object(without(&map, &[&CONTROL_KEYS[..], &CONSUMED_KEYS[..]]));
    let parsed = extraction::parse(&view, &DropPolicy::default()).map_err(refused)?;
    let request = parsed.request;
    for image in &request.images {
        let inline = match image {
            ExtractionImage::DataUrl(url) => {
                let lower = url.trim_start().to_ascii_lowercase();
                lower.starts_with("data:image/")
            }
            ExtractionImage::Base64 { content_type, .. } => {
                content_type.to_ascii_lowercase().starts_with("image/")
            }
        };
        if !inline {
            return Err(invalid(
                "an extraction image must be an image/* data URL or object",
            ));
        }
    }
    let structured = serde_json::json!({
        "fields": request.fields.iter().map(|(_, field)| Value::Object(field.extra.clone())).collect::<Vec<_>>(),
        "options": request.options.as_ref().map(|options| Value::Object(options.extra.clone())),
        "images": request.images.iter().filter_map(|image| match image {
            ExtractionImage::Base64 { extra, .. } => Some(Value::Object(extra.clone())),
            ExtractionImage::DataUrl(_) => None,
        }).collect::<Vec<_>>(),
    });
    refuse_references(&structured, &[]).map_err(invalid)?;
    Ok(request)
}

/// The bytes an image of the request decodes to, counted from above.
fn image_bytes(image: &Media) -> u64 {
    let payload = match image {
        Media::Base64 { base64, .. } => base64.as_str(),
        Media::Url(url) => url.split_once(',').map_or("", |(_, payload)| payload),
    };
    let padding = payload
        .chars()
        .rev()
        .take_while(|c| *c == '=')
        .count()
        .min(2);
    let groups = u64::try_from(payload.len().div_ceil(4)).unwrap_or(u64::MAX);
    groups
        .saturating_mul(3)
        .saturating_sub(u64::try_from(padding).unwrap_or(0))
}

fn exceeds(images: &[Media], limits: &ImageLimits) -> bool {
    let sizes: Vec<u64> = images.iter().map(image_bytes).collect();
    limits.max_images.is_some_and(|max| images.len() > max)
        || limits
            .max_image_bytes
            .is_some_and(|max| sizes.iter().any(|size| *size > max))
        || limits.max_total_bytes.is_some_and(|max| {
            sizes
                .iter()
                .fold(0u64, |sum, size| sum.saturating_add(*size))
                > max
        })
        || limits.media_types.as_ref().is_some_and(|types| {
            images
                .iter()
                .any(|image| image_media_type(image).is_none_or(|media| !types.contains(&media)))
        })
}

/// What the request asks that the deployment cannot take, by name; empty when it takes it all.
pub(crate) fn unsupported(ir: &IrRequest, caps: &DecisionsCaps) -> Vec<&'static str> {
    let images = ir.input.images();
    let has_box = ir
        .questions
        .iter()
        .any(|question| matches!(question, IrQuestion::Box { .. }));
    let image_refusal = match (&caps.images, images.is_empty()) {
        (_, true) => false,
        (None, false) => true,
        (Some(limits), false) => exceeds(&images, limits),
    };
    [
        (image_refusal, "images"),
        (!ir.assets.is_empty() && !caps.assets, "assets"),
        (has_box && !caps.box_questions, "box questions"),
        (!ir.audio.is_empty() && !caps.audio, "audio"),
        (!ir.videos.is_empty() && !caps.video, "videos"),
        (
            ir.safety_identifier.is_some() && !caps.safety_identifier,
            "safety_identifier",
        ),
    ]
    .into_iter()
    .filter_map(|(refused, name)| refused.then_some(name))
    .collect()
}

/// The words of a request the input estimate counts.
pub(crate) fn ir_text(ir: &IrRequest) -> String {
    let input = match &ir.input {
        Input::State { state, .. } => text(state),
        Input::Messages(_) => text(&ir.input.state()),
    };
    let questions = ir.questions.iter().map(|question| match question {
        IrQuestion::Predicate {
            instructions,
            criteria,
            ..
        } => {
            let rules = criteria
                .iter()
                .flat_map(|criteria| criteria.0.iter())
                .filter_map(|(_, rule)| rule.as_ref().map(text));
            instructions
                .iter()
                .map(text)
                .chain(rules)
                .collect::<Vec<_>>()
                .join("\n")
        }
        IrQuestion::Choice {
            instructions,
            choices,
            ..
        } => instructions
            .iter()
            .map(text)
            .chain(choices.iter().flat_map(|option| {
                std::iter::once(option.value.key()).chain(option.description.iter().map(text))
            }))
            .collect::<Vec<_>>()
            .join("\n"),
        IrQuestion::Score {
            instructions,
            levels,
            ..
        } => instructions
            .iter()
            .map(text)
            .chain(levels.iter().flat_map(|level| {
                std::iter::once(text(&level.label)).chain(level.description.clone())
            }))
            .collect::<Vec<_>>()
            .join("\n"),
        IrQuestion::Box { instructions, .. } => text(instructions),
    });
    std::iter::once(input)
        .chain(questions)
        .collect::<Vec<_>>()
        .join("\n")
}

/// Makes the images of a request inline before the request enters the pipeline, and applies what
/// an extraction body says about the keys it may drop.
pub struct DecisionBodies {
    fetcher: Arc<dyn DocumentFetcher>,
    limits: ImageFetchLimits,
}

fn serialized(body: Map<String, Value>) -> Result<Bytes, AppError> {
    serde_json::to_vec(&body)
        .map(Bytes::from)
        .map_err(|_| AppError::Internal("request encoding"))
}

fn object_of(raw: &[u8]) -> Result<Map<String, Value>, AppError> {
    unique_keys(raw).map_err(invalid)?;
    match serde_json::from_slice(raw) {
        Ok(Value::Object(map)) => Ok(map),
        _ => Err(invalid("the request body must be a JSON object")),
    }
}

/// The media type of a fetched image: the one its first bytes show, which must agree with the
/// type the server declared when it declared one.
fn fetched_media(declared: Option<&str>, data: &[u8]) -> Result<&'static str, AppError> {
    let shown = IMAGES
        .into_iter()
        .find(|media| looks_like(media, data))
        .ok_or_else(|| invalid("the image is not a PNG, JPEG, WebP or GIF"))?;
    let declared = declared
        .and_then(|value| value.split(';').next())
        .map(|value| value.trim().to_ascii_lowercase())
        .filter(|value| !value.is_empty() && value != "application/octet-stream");
    match declared {
        Some(declared) if declared != shown => {
            Err(invalid("the image is not of the type its server declared"))
        }
        _ => Ok(shown),
    }
}

/// The image slots of a body: the strings of `images` in the SystemOne form, the `image_url` of
/// the `input_image` parts of `input` in the OpenAI form.
fn image_slots(form: DecisionsForm, body: &mut Map<String, Value>) -> Vec<&mut Value> {
    match form {
        DecisionsForm::SystemOne => match body.get_mut("images") {
            Some(Value::Array(images)) => images.iter_mut().collect(),
            _ => Vec::new(),
        },
        DecisionsForm::OpenAi => match body.get_mut("input") {
            Some(Value::Array(messages)) => messages
                .iter_mut()
                .filter_map(|message| message.get_mut("content"))
                .filter_map(Value::as_array_mut)
                .flat_map(|parts| parts.iter_mut())
                .filter(|part| part.get("type").and_then(Value::as_str) == Some("input_image"))
                .filter_map(|part| part.get_mut("image_url"))
                .collect(),
            _ => Vec::new(),
        },
    }
}

impl DecisionBodies {
    pub fn new(fetcher: Arc<dyn DocumentFetcher>, limits: ImageFetchLimits) -> DecisionBodies {
        DecisionBodies { fetcher, limits }
    }

    /// `body` of a decisions request with every image named by address replaced by the image
    /// itself, inline. A body that repeats a key, asks for a stream, names more addresses than
    /// the limit or one the URL policy refuses is refused, and none of the addresses after the
    /// first that fails is fetched.
    pub async fn resolve_decisions(
        &self,
        scope: FetchScope,
        form: DecisionsForm,
        body: &[u8],
    ) -> Result<Bytes, AppError> {
        let mut map = object_of(body)?;
        require_unary(&map)?;
        let urls: Vec<String> = image_slots(form, &mut map)
            .into_iter()
            .filter_map(|slot| {
                slot.as_str()
                    .filter(|url| is_remote(url))
                    .map(str::to_owned)
            })
            .fold(Vec::new(), |mut urls, url| {
                if !urls.contains(&url) {
                    urls.push(url);
                }
                urls
            });
        if urls.is_empty() {
            return Ok(Bytes::copy_from_slice(body));
        }
        if urls.len() > self.limits.max_images {
            return Err(invalid(format!(
                "a request may name at most {} remote images",
                self.limits.max_images
            )));
        }
        let inlined = self.inline(scope, &urls).await?;
        for slot in image_slots(form, &mut map) {
            let replacement = slot
                .as_str()
                .and_then(|url| inlined.get(url))
                .map(|data_url| Value::String(data_url.clone()));
            if let Some(replacement) = replacement {
                *slot = replacement;
            }
        }
        serialized(map)
    }

    async fn inline(
        &self,
        scope: FetchScope,
        urls: &[String],
    ) -> Result<BTreeMap<String, String>, AppError> {
        let mut remaining = self.limits.max_total_bytes;
        let mut inlined = BTreeMap::new();
        for url in urls {
            let address = Url::parse(url).map_err(|_| invalid("an image address is not a URL"))?;
            let allowed = self.limits.max_image_bytes.min(remaining);
            let fetched =
                self.fetcher.fetch(scope, &address, allowed).await.map_err(
                    |error| match error {
                        FetchError::TooLarge => AppError::PayloadTooLarge {
                            limit_bytes: usize::try_from(allowed).unwrap_or(usize::MAX),
                        },
                        FetchError::Refused => invalid("an image address may not be fetched"),
                        FetchError::Failed => invalid("an image could not be fetched"),
                    },
                )?;
            let size = u64::try_from(fetched.data.len()).unwrap_or(u64::MAX);
            remaining = remaining.saturating_sub(size);
            let media = fetched_media(fetched.content_type.as_deref(), &fetched.data)?;
            inlined.insert(
                url.clone(),
                format!("data:{media};base64,{}", STANDARD.encode(&fetched.data)),
            );
        }
        Ok(inlined)
    }

    /// `body` of an extraction request as the pipeline takes it: the gateway's own keys left out
    /// of the judgement of what the request holds, the unknown keys the request asked to drop
    /// removed (by `litellm.drop`, `litellm.drop_params`, or the body's own `drop_params` and
    /// `additional_drop_params`, which are never sent on), any other unknown key refused.
    pub fn resolve_extraction(
        &self,
        headers: &[(String, String)],
        body: &[u8],
    ) -> Result<Bytes, AppError> {
        let map = object_of(body)?;
        require_unary(&map)?;
        let controls = parse_controls(headers, map.get("litellm"))?;
        let additional = match map.get("additional_drop_params") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(names)) => names
                .iter()
                .map(|name| name.as_str().map(str::to_owned))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| invalid("`additional_drop_params` must be a list of names"))?,
            Some(_) => return Err(invalid("`additional_drop_params` must be a list of names")),
        };
        let body_drops = match map.get("drop_params") {
            None | Some(Value::Null | Value::Bool(false)) => false,
            Some(Value::Bool(true)) => true,
            Some(_) => return Err(invalid("`drop_params` must be a boolean")),
        };
        let policy = DropPolicy {
            drop_params: controls.drop_params == Some(true) || body_drops,
            additional: controls.drop.iter().cloned().chain(additional).collect(),
        };
        let view = Value::Object(without(
            &map,
            &[&CONTROL_KEYS[..], &CONSUMED_KEYS[..], &DROP_KEYS[..]],
        ));
        let parsed = extraction::parse(&view, &policy).map_err(refused)?;
        let kept: Map<String, Value> = map
            .into_iter()
            .filter(|(key, _)| !DROP_KEYS.contains(&key.as_str()) && !parsed.dropped.contains(key))
            .collect();
        serialized(kept)
    }
}
