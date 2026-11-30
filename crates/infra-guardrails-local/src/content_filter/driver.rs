//! `litellm_content_filter` (§8.20.10): the matching engine and the competitor intent checker as
//! one guardrail driver. A BLOCK hit, or a competitor policy of refuse, stops the request with a
//! 400; a reframe answers with the content-filter presentation; a MASK hit rewrites the text
//! where the mode may edit it and is only flagged where it may not.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::McpPayload;
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, DetectionLabel, EntityCount,
    GuardrailEdits, TextEdit, Verdict,
};
use litellm_domain::ids::GuardrailId;
use litellm_infra_guardrails_core::config::{LOCAL_MAX_INPUT_CHARS, invalid, parse};
use litellm_ports::guardrail::{
    Capabilities, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;
use serde_json::Value;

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
const IMAGE_MODEL_REASON: &str = "image description is not supported yet, remove image_model";

struct Engine {
    filter: Filter,
    competitor: Option<Checker>,
}

fn rejected(path: &str, error: &FilterError) -> ConfigError {
    ConfigError::Rejected {
        path: path.to_owned(),
        reason: error.to_string(),
    }
}

impl Engine {
    fn build(spec: &FilterSpec) -> Result<Engine, ConfigError> {
        if spec.image_model.is_some() {
            return Err(ConfigError::Rejected {
                path: "image_model".to_owned(),
                reason: IMAGE_MODEL_REASON.to_owned(),
            });
        }
        let filter = Filter::build(spec).map_err(|e| rejected("filter", &e))?;
        let competitor = spec
            .competitor_intent
            .as_ref()
            .map(Checker::build)
            .transpose()
            .map_err(|e| rejected("competitor_intent", &e))?;
        Ok(Engine { filter, competitor })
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

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            let engine = self.engine(cx.cfg).map_err(|error| {
                tracing::warn!(guardrail = %cx.cfg.id, %error, "content filter configuration is unusable");
                DriverFailure::Error
            })?;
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
