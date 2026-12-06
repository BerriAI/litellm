//! `litellm_content_filter` (§8.20.10): the matching engine and the competitor intent checker as
//! one guardrail driver. A BLOCK hit, or a competitor policy of refuse, stops the request with a
//! 400; a reframe answers with the content-filter presentation; a MASK hit rewrites the text
//! where the mode may edit it and is only flagged where it may not.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::{BoxFuture, try_join_all};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{InlineImage, McpPayload};
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, DetectionLabel, EntityCount,
    GuardrailEdits, TextEdit, Verdict,
};
use litellm_domain::ids::GuardrailId;
use litellm_infra_guardrails_core::config::{LOCAL_MAX_INPUT_CHARS, invalid, parse};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ImageCallRequest, ModeSet,
    ResolvedGuardrail, Unmetered,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;
use serde_json::Value;

use crate::llm_judge::{failure_of, model_call_metering};

use super::competitor::{ActionHint, Checker, Intent};
use super::data::Action;
use super::matcher::{BlockedWordSpec, Filter, FilterError, FilterSpec, Finding, Outcome};

const NAME: &str = "litellm_content_filter";
const MAX_CACHED_ENGINES: usize = 256;
const COMPETITOR_LABEL: &str = "competitor_intent";
const BLOCKED_WORD_LABEL: &str = "blocked_word";
const REFUSE_MESSAGE: &str = "Content blocked: competitor comparison or ranking intent detected.";
const REFRAME_MESSAGE: &str = "I can help with questions about our products and services. Would you like to compare specific features or get more information?";
const BANNED_NAME: &str = "banned_keywords";
const BANNED_REASON: &str = "Keyword banned";
const MAX_ARGUMENT_DEPTH: usize = 100;
const NON_REWRITABLE: &str =
    "Content blocked: an argument matched a masking rule on a field that cannot be rewritten";
const TOO_DEEP: &str = "Content blocked: arguments exceed the maximum nesting depth";
const IMAGE_PROMPT: &str = "Describe the image in detail.";
const IMAGE_DESCRIPTION_LABEL: &str = "image_description";
const IMAGE_NON_REWRITABLE: &str =
    "Content blocked: an image description matched a masking rule and an image cannot be rewritten";
const DEFAULT_MAX_IMAGES: usize = 20;
const MAX_IMAGES_RANGE: std::ops::RangeInclusive<usize> = 1..=100;

struct Engine {
    filter: Filter,
    competitor: Option<Checker>,
    describer: Option<ImageDescriber>,
}

fn rejected(path: &str, error: &FilterError) -> ConfigError {
    ConfigError::Rejected {
        path: path.to_owned(),
        reason: error.to_string(),
    }
}

impl Engine {
    fn build(spec: &FilterSpec) -> Result<Engine, ConfigError> {
        let filter = Filter::build(spec).map_err(|e| rejected("filter", &e))?;
        let competitor = spec
            .competitor_intent
            .as_ref()
            .map(Checker::build)
            .transpose()
            .map_err(|e| rejected("competitor_intent", &e))?;
        Ok(Engine {
            filter,
            competitor,
            describer: ImageDescriber::build(spec)?,
        })
    }
}

/// Describes the images of a request with a gateway model (the instance's `image_model`) so that
/// the description is filtered like any other text. The calls go through the request's
/// `ModelCaller`: admitted, billed and limited under the caller's scopes.
struct ImageDescriber {
    model: String,
    max_images: usize,
}

impl ImageDescriber {
    fn build(spec: &FilterSpec) -> Result<Option<ImageDescriber>, ConfigError> {
        let Some(model) = &spec.image_model else {
            return match spec.max_images {
                Some(_) => Err(invalid("max_images")),
                None => Ok(None),
            };
        };
        if model.trim().is_empty() {
            return Err(invalid("image_model"));
        }
        let max_images = spec.max_images.unwrap_or(DEFAULT_MAX_IMAGES);
        if !MAX_IMAGES_RANGE.contains(&max_images) {
            return Err(invalid("max_images"));
        }
        Ok(Some(ImageDescriber {
            model: model.clone(),
            max_images,
        }))
    }

    /// The verdict that stops the request when the description of an image is blocked by the
    /// filter, or matches a masking rule (nothing in an image can be rewritten). An image the
    /// view could not read, more images than `max_images`, a failed description call and an empty
    /// description are failures: an image that was not looked at is never clean.
    async fn rejection(
        &self,
        filter: &Filter,
        cx: &GuardrailCx<'_>,
    ) -> Result<Option<Verdict>, DriverFailure> {
        let images = &cx.input.images;
        if images.is_empty() {
            return Ok(None);
        }
        if images.len() > self.max_images {
            tracing::warn!(
                guardrail = %cx.cfg.id,
                images = images.len(),
                max = self.max_images,
                "content filter refuses a request with more images than it may describe"
            );
            return Err(DriverFailure::Error);
        }
        let contents: Vec<InlineImage> = images
            .iter()
            .map(|image| {
                image.content.clone().ok_or_else(|| {
                    tracing::warn!(
                        guardrail = %cx.cfg.id,
                        path = image.path.as_str(),
                        "content filter cannot read the bytes of an image"
                    );
                    DriverFailure::Error
                })
            })
            .collect::<Result<_, _>>()?;
        let replies = try_join_all(contents.into_iter().map(|image| async move {
            cx.models
                .call_with_images(
                    &self.model,
                    ImageCallRequest {
                        system: Some(IMAGE_PROMPT.to_owned()),
                        images: vec![image],
                        max_output_tokens: None,
                    },
                )
                .await
                .map_err(failure_of)
        }))
        .await?;
        for reply in replies {
            if reply.text.trim().is_empty() {
                tracing::warn!(guardrail = %cx.cfg.id, "an image description came back empty");
                return Err(DriverFailure::Error);
            }
            let outcome = filter.apply(&reply.text).map_err(|error| {
                tracing::warn!(guardrail = %cx.cfg.id, %error, "content filter could not judge an image description");
                DriverFailure::Error
            })?;
            match outcome {
                Outcome::Blocked { reason, findings } => {
                    let label = findings
                        .last()
                        .map_or(IMAGE_DESCRIPTION_LABEL, finding_label);
                    return Ok(Some(block(NAME, reason, &[label], BAD_REQUEST)));
                }
                Outcome::Passed { text, .. } if text != reply.text => {
                    return Ok(Some(block(
                        NAME,
                        IMAGE_NON_REWRITABLE.to_owned(),
                        &[IMAGE_DESCRIPTION_LABEL],
                        BAD_REQUEST,
                    )));
                }
                Outcome::Passed { .. } => {}
            }
        }
        Ok(None)
    }
}

#[derive(Default)]
struct Tally {
    edits: Vec<TextEdit>,
    masked: BTreeMap<String, u32>,
    flagged: Vec<String>,
}

impl Tally {
    fn detection(&self) -> Detection {
        let labels = self
            .masked
            .keys()
            .chain(self.flagged.iter())
            .filter_map(|label| DetectionLabel::new(label).ok());
        let mut categories: Vec<DetectionLabel> = Vec::new();
        for label in labels {
            if !categories.contains(&label) {
                categories.push(label);
            }
        }
        Detection {
            categories,
            score: None,
            entities: self
                .masked
                .iter()
                .filter_map(|(label, count)| {
                    Some(EntityCount {
                        entity_type: DetectionLabel::new(label).ok()?,
                        count: *count,
                    })
                })
                .collect(),
        }
    }

    fn note(&mut self, finding: &Finding) {
        let (label, action) = match finding {
            Finding::Pattern { name, action } => (name.as_str(), *action),
            Finding::CategoryKeyword {
                category, action, ..
            } => (category.as_str(), *action),
            Finding::BlockedWord { action, .. } => (BLOCKED_WORD_LABEL, *action),
        };
        if action == Action::Mask {
            *self.masked.entry(label.to_owned()).or_default() += 1;
        }
    }
}

fn finding_label(finding: &Finding) -> &str {
    match finding {
        Finding::Pattern { name, .. } => name,
        Finding::CategoryKeyword { category, .. } => category,
        Finding::BlockedWord { .. } => BLOCKED_WORD_LABEL,
    }
}

fn block(
    guardrail: &str,
    reason: String,
    labels: &[&str],
    presentation: BlockPresentation,
) -> Verdict {
    let categories: Vec<DetectionLabel> = labels
        .iter()
        .filter_map(|label| DetectionLabel::new(label).ok())
        .collect();
    Verdict::Block(Blocked {
        guardrail: guardrail.to_owned(),
        reason,
        categories: categories.clone(),
        detection: Some(Detection {
            categories,
            score: None,
            entities: Vec::new(),
        }),
        presentation,
    })
}

const BAD_REQUEST: BlockPresentation = BlockPresentation::Error {
    status: BlockStatus::BadRequest,
};

fn label_rejection(filter: &Filter, text: &str) -> Result<Option<String>, FilterError> {
    Ok(match filter.apply(text)? {
        Outcome::Blocked { reason, .. } => Some(reason),
        Outcome::Passed { text: out, .. } if out != text => Some(NON_REWRITABLE.to_owned()),
        Outcome::Passed { .. } => None,
    })
}

/// Why a JSON value has to stop the request: a value, key or number the filter blocks, or one it
/// would mask where nothing can be rewritten. Strings of a tool call are already text of the
/// input and are edited there, so only an MCP payload (`strings`) is read for them here.
fn value_rejection(
    filter: &Filter,
    value: &Value,
    strings: bool,
    depth: usize,
) -> Result<Option<String>, FilterError> {
    if depth > MAX_ARGUMENT_DEPTH {
        return Ok(Some(TOO_DEEP.to_owned()));
    }
    match value {
        Value::String(text) if strings => label_rejection(filter, text),
        Value::Number(number) => label_rejection(filter, &number.to_string()),
        Value::Array(items) => {
            for item in items {
                if let Some(reason) = value_rejection(filter, item, strings, depth + 1)? {
                    return Ok(Some(reason));
                }
            }
            Ok(None)
        }
        Value::Object(map) => {
            for (key, item) in map {
                if let Some(reason) = label_rejection(filter, key)? {
                    return Ok(Some(reason));
                }
                if let Some(reason) = value_rejection(filter, item, strings, depth + 1)? {
                    return Ok(Some(reason));
                }
            }
            Ok(None)
        }
        Value::String(_) | Value::Bool(_) | Value::Null => Ok(None),
    }
}

fn argument_rejection(
    engine: &Engine,
    cx: &GuardrailCx<'_>,
) -> Result<Option<(String, &'static str)>, FilterError> {
    for call in &cx.input.tool_calls {
        if let Some(reason) = value_rejection(&engine.filter, &call.arguments, false, 0)? {
            return Ok(Some((reason, "tool_arguments")));
        }
    }
    let payload = cx
        .input
        .mcp
        .as_ref()
        .and_then(|call| match (&call.payload, cx.mode) {
            (McpPayload::Arguments(value), Mode::PreMcpCall)
            | (McpPayload::Result(value), Mode::PostMcpCall) => Some(value),
            _ => None,
        });
    match payload {
        Some(value) => Ok(value_rejection(&engine.filter, value, true, 0)?
            .map(|reason| (reason, "mcp_arguments"))),
        None => Ok(None),
    }
}

fn judge(engine: &Engine, cx: &GuardrailCx<'_>) -> Result<Verdict, FilterError> {
    let may_edit = matches!(cx.mode, Mode::PreCall | Mode::PostCall);
    let mut tally = Tally::default();
    for text in &cx.input.texts {
        if let Some(checker) = &engine.competitor
            && !text.text.is_empty()
        {
            let result = checker.run(&text.text)?;
            if result.intent != Intent::Other {
                match result.action_hint {
                    ActionHint::Refuse => {
                        let message = checker.refuse_message().unwrap_or(REFUSE_MESSAGE);
                        return Ok(block(
                            NAME,
                            message.to_owned(),
                            &[COMPETITOR_LABEL],
                            BAD_REQUEST,
                        ));
                    }
                    ActionHint::Reframe => {
                        let message = checker.reframe_message().unwrap_or(REFRAME_MESSAGE);
                        return Ok(block(
                            NAME,
                            message.to_owned(),
                            &[COMPETITOR_LABEL],
                            BlockPresentation::ContentFilter,
                        ));
                    }
                    ActionHint::LogOnly | ActionHint::Escalate => {
                        tally.flagged.push(COMPETITOR_LABEL.to_owned());
                    }
                    ActionHint::Allow => {}
                }
            }
        }
        match engine.filter.apply(&text.text)? {
            Outcome::Blocked { reason, findings } => {
                let label = findings.last().map_or(NAME, finding_label);
                return Ok(block(NAME, reason, &[label], BAD_REQUEST));
            }
            Outcome::Passed {
                text: filtered,
                findings,
            } => {
                findings.iter().for_each(|finding| tally.note(finding));
                if filtered != text.text {
                    tally.edits.push(TextEdit {
                        path: text.path.clone(),
                        span: None,
                        replacement: filtered,
                    });
                }
            }
        }
    }
    if let Some((reason, label)) = argument_rejection(engine, cx)? {
        return Ok(block(NAME, reason, &[label], BAD_REQUEST));
    }
    if tally.edits.is_empty() && tally.masked.is_empty() && tally.flagged.is_empty() {
        return Ok(Verdict::Allow);
    }
    if may_edit && !tally.edits.is_empty() {
        tracing::info!(
            masked = tally.masked.values().sum::<u32>(),
            labels = ?tally.masked.keys().collect::<Vec<_>>(),
            "content filter masked matches in the text"
        );
        return Ok(Verdict::Modify(GuardrailEdits {
            texts: tally.edits,
            ..GuardrailEdits::default()
        }));
    }
    Ok(Verdict::Flag(tally.detection()))
}

#[derive(Default)]
pub struct ContentFilterDriver {
    engines: Mutex<HashMap<GuardrailId, (serde_json::Value, Arc<Engine>)>>,
}

impl ContentFilterDriver {
    pub fn new() -> Self {
        Self::default()
    }

    fn engine(&self, cfg: &ResolvedGuardrail) -> Result<Arc<Engine>, ConfigError> {
        self.engine_from(cfg, parse)
    }

    fn engine_from(
        &self,
        cfg: &ResolvedGuardrail,
        spec_of: impl FnOnce(&ResolvedGuardrail) -> Result<FilterSpec, ConfigError>,
    ) -> Result<Arc<Engine>, ConfigError> {
        {
            let engines = self.engines.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some((config, engine)) = engines.get(&cfg.id)
                && *config == cfg.config
            {
                return Ok(Arc::clone(engine));
            }
        }
        let engine = Arc::new(Engine::build(&spec_of(cfg)?)?);
        let mut engines = self.engines.lock().unwrap_or_else(PoisonError::into_inner);
        if engines.len() >= MAX_CACHED_ENGINES {
            engines.clear();
        }
        engines.insert(cfg.id, (cfg.config.clone(), Arc::clone(&engine)));
        Ok(engine)
    }
}

impl GuardrailDriver for ContentFilterDriver {
    fn name(&self) -> &'static str {
        NAME
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[
            Mode::PreCall,
            Mode::PostCall,
            Mode::DuringCall,
            Mode::RealtimeInputTranscription,
            Mode::PreMcpCall,
            Mode::PostMcpCall,
        ])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            mask: true,
            modify: true,
            flag: true,
            ..Capabilities::default()
        }
    }

    fn default_max_input_chars(&self) -> Option<usize> {
        Some(LOCAL_MAX_INPUT_CHARS)
    }

    /// Metered by its image description model calls when it names one; otherwise it runs inside the
    /// gateway.
    fn metering(&self, cfg: &ResolvedGuardrail) -> DriverMetering {
        if cfg.config.get("image_model").is_some_and(Value::is_string) {
            DriverMetering::Metered(model_call_metering())
        } else {
            DriverMetering::Unmetered(Unmetered::InProcess)
        }
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            let engine = self.engine(cx.cfg).map_err(|error| {
                tracing::warn!(guardrail = %cx.cfg.id, %error, "content filter configuration is unusable");
                DriverFailure::Error
            })?;
            if let Some(describer) = &engine.describer
                && let Some(verdict) = describer.rejection(&engine.filter, cx).await?
            {
                return Ok(verdict);
            }
            judge(&engine, cx).map_err(|error| {
                tracing::warn!(guardrail = %cx.cfg.id, %error, "content filter could not judge the text");
                DriverFailure::Error
            })
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { self.engine(cfg).map(|_| ()) })
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BannedConfig {
    keywords: Vec<String>,
}

fn banned_spec(cfg: &ResolvedGuardrail) -> Result<FilterSpec, ConfigError> {
    let wire: BannedConfig = parse(cfg)?;
    if wire.keywords.is_empty()
        || wire
            .keywords
            .iter()
            .any(|keyword| keyword.trim().is_empty() || keyword.contains('*'))
    {
        return Err(invalid("keywords"));
    }
    Ok(FilterSpec {
        blocked_words: wire
            .keywords
            .into_iter()
            .map(|keyword| BlockedWordSpec {
                keyword,
                action: Action::Block,
                description: None,
            })
            .collect(),
        ..FilterSpec::default()
    })
}

/// The `banned_keywords` preset of the content filter (§8.20.11): a keyword list matched as a
/// case-insensitive substring in the request text, the response and the streamed text, a hit
/// answering 400 "Keyword banned". It is its own registered name so that its license feature does
/// not gate the content filter itself.
#[derive(Default)]
pub struct BannedKeywordsDriver {
    inner: ContentFilterDriver,
}

impl BannedKeywordsDriver {
    pub fn new() -> Self {
        Self::default()
    }
}

impl GuardrailDriver for BannedKeywordsDriver {
    fn name(&self) -> &'static str {
        BANNED_NAME
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall, Mode::DuringCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            ..Capabilities::default()
        }
    }

    fn default_max_input_chars(&self) -> Option<usize> {
        Some(LOCAL_MAX_INPUT_CHARS)
    }

    /// Runs inside the gateway; no vendor is called (ruling 120).
    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::InProcess)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            let engine = self.inner.engine_from(cx.cfg, banned_spec).map_err(|error| {
                tracing::warn!(guardrail = %cx.cfg.id, %error, "banned keywords configuration is unusable");
                DriverFailure::Error
            })?;
            let verdict = judge(&engine, cx).map_err(|error| {
                tracing::warn!(guardrail = %cx.cfg.id, %error, "banned keywords could not judge the text");
                DriverFailure::Error
            })?;
            Ok(match verdict {
                Verdict::Block(mut blocked) => {
                    blocked.reason = BANNED_REASON.to_owned();
                    Verdict::Block(blocked)
                }
                other => other,
            })
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { self.inner.engine_from(cfg, banned_spec).map(|_| ()) })
    }
}
