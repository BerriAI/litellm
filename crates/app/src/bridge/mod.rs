//! Gateway-level protocol bridges (design §7.5, ADR-002/016): the bridge matrix, target
//! selection, and per bridge a pure request-direction conversion with its lossy-field report.

pub mod audio_speech;
pub mod b1;
pub mod b10;
pub mod b2;
pub mod b3;
pub mod b4;
pub mod b5;
pub mod b6;
pub mod b7;
pub mod b8;
pub mod b9;
mod lossy;
mod select;

use std::collections::BTreeMap;

use litellm_domain::router::policy::UnsupportedPolicy;
use litellm_ports::provider::Protocol;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::value::RawValue;

pub(crate) use lossy::Recorder;
pub use lossy::{BridgeError, Fidelity, LossyReport};
pub use select::select_target;

/// The 18 bridges of the §7.5.2 matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Bridge {
    B1,
    B2,
    B3,
    B4,
    B5,
    B6,
    B7a,
    B7b,
    B7c,
    B8a,
    B8b,
    B8c,
    B9a,
    B9b,
    B9c,
    B10a,
    B10b,
    B10c,
}

impl Bridge {
    /// The matrix cell for `source` → `target`; `None` on the diagonal and for peripheral
    /// targets (R2).
    pub fn between(source: Protocol, target: Protocol) -> Option<Bridge> {
        use Protocol::{
            A2a, Chat, GenerateContent, Interactions, Messages, Responses, TextCompletion,
        };
        match (source, target) {
            (Chat, Messages) => Some(Bridge::B1),
            (Chat, Responses) => Some(Bridge::B2),
            (Messages, Chat) => Some(Bridge::B3),
            (Messages, Responses) => Some(Bridge::B4),
            (Responses, Chat) => Some(Bridge::B5),
            (Responses, Messages) => Some(Bridge::B6),
            (TextCompletion, Chat) => Some(Bridge::B7a),
            (TextCompletion, Messages) => Some(Bridge::B7b),
            (TextCompletion, Responses) => Some(Bridge::B7c),
            (GenerateContent, Chat) => Some(Bridge::B8a),
            (GenerateContent, Messages) => Some(Bridge::B8b),
            (GenerateContent, Responses) => Some(Bridge::B8c),
            (Interactions, Chat) => Some(Bridge::B9a),
            (Interactions, Messages) => Some(Bridge::B9b),
            (Interactions, Responses) => Some(Bridge::B9c),
            (A2a, Chat) => Some(Bridge::B10a),
            (A2a, Messages) => Some(Bridge::B10b),
            (A2a, Responses) => Some(Bridge::B10c),
            _ => None,
        }
    }

    /// The `bridge` label of trace attributes and metrics.
    pub fn name(self) -> &'static str {
        match self {
            Bridge::B1 => "b1",
            Bridge::B2 => "b2",
            Bridge::B3 => "b3",
            Bridge::B4 => "b4",
            Bridge::B5 => "b5",
            Bridge::B6 => "b6",
            Bridge::B7a => "b7a",
            Bridge::B7b => "b7b",
            Bridge::B7c => "b7c",
            Bridge::B8a => "b8a",
            Bridge::B8b => "b8b",
            Bridge::B8c => "b8c",
            Bridge::B9a => "b9a",
            Bridge::B9b => "b9b",
            Bridge::B9c => "b9c",
            Bridge::B10a => "b10a",
            Bridge::B10b => "b10b",
            Bridge::B10c => "b10c",
        }
    }
}

/// What the target model accepts beyond its protocol's baseline, from the catalog capability
/// flags (§8.8) and the adapter's spec (§7.4). A `false` flag makes the dependent field
/// `Unsupported` or `Lossy` as the field tables say.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModelCaps {
    /// Extended thinking / reasoning effort.
    pub reasoning: bool,
    /// Native JSON-schema output; otherwise a schema becomes one forced tool call.
    pub structured_output: bool,
    /// System turns inside the conversation; otherwise they become marked user text.
    pub mid_conversation_system: bool,
    /// Image blocks with an `http(s)` URL source.
    pub image_url_source: bool,
    /// `logprobs` / `top_logprobs` on Responses.
    pub logprobs: bool,
    /// The spec keeps `cache_control` (`content.cache_control = preserve`).
    pub cache_control: bool,
    pub top_k: bool,
    /// File (PDF) content parts.
    pub file_input: bool,
    pub verbosity: bool,
    /// Anthropic's web search server tool.
    pub web_search: bool,
}

impl ModelCaps {
    /// The capabilities the catalog lists for a model (§8.8). A flag the catalog does not list
    /// counts as not accepted, so a field that needs it is `Unsupported` or `Lossy` rather than
    /// sent to a model that may refuse it.
    pub fn of_catalog(caps: &litellm_domain::cost::catalog::Capabilities) -> ModelCaps {
        let has = |flag: &str| caps.supports.contains(flag);
        ModelCaps {
            reasoning: has("reasoning"),
            structured_output: has("response_schema"),
            mid_conversation_system: has("system_messages"),
            image_url_source: has("vision"),
            logprobs: false,
            cache_control: has("prompt_caching"),
            top_k: false,
            file_input: has("pdf_input"),
            verbosity: false,
            web_search: has("web_search"),
        }
    }
}

/// Everything a bridge reads besides the source request.
#[derive(Debug, Clone, Copy)]
pub struct BridgeCx<'a> {
    /// The upstream model id the effort table is looked up with.
    pub target_model: &'a str,
    pub target_model_caps: ModelCaps,
    /// Thinking signatures only replay to the provider family that issued them (§7.1, §8.3).
    pub same_provider_family: bool,
    pub unsupported: UnsupportedPolicy,
    /// Injected when the target requires an output cap the client left out (E-T11-1).
    pub catalog_max_output: Option<u64>,
    pub effort_table: &'a EffortTable,
}

/// Reasoning effort tiers shared by chat `reasoning_effort` and Responses `reasoning.effort`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Effort {
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
}

impl Effort {
    pub fn parse(value: &str) -> Option<Effort> {
        match value {
            "minimal" => Some(Effort::Minimal),
            "low" => Some(Effort::Low),
            "medium" => Some(Effort::Medium),
            "high" => Some(Effort::High),
            "xhigh" => Some(Effort::Xhigh),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Effort::Minimal => "minimal",
            Effort::Low => "low",
            Effort::Medium => "medium",
            Effort::High => "high",
            Effort::Xhigh => "xhigh",
        }
    }
}

/// Thinking budgets of one model, non-decreasing from `minimal` to `xhigh`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EffortBudgets([u32; 5]);

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("effort budgets must be positive and non-decreasing from minimal to xhigh")]
pub struct EffortBudgetsError;

impl EffortBudgets {
    /// Budgets for `[minimal, low, medium, high, xhigh]`.
    pub fn new(budgets: [u32; 5]) -> Result<EffortBudgets, EffortBudgetsError> {
        let positive = budgets.iter().all(|budget| *budget > 0);
        let ordered = budgets.windows(2).all(|pair| pair.first() <= pair.last());
        (positive && ordered)
            .then_some(EffortBudgets(budgets))
            .ok_or(EffortBudgetsError)
    }

    fn budget(&self, effort: Effort) -> u32 {
        let [minimal, low, medium, high, xhigh] = self.0;
        match effort {
            Effort::Minimal => minimal,
            Effort::Low => low,
            Effort::Medium => medium,
            Effort::High => high,
            Effort::Xhigh => xhigh,
        }
    }
}

impl Default for EffortBudgets {
    /// The reference gateway's tiers (`litellm/constants.py`, `DEFAULT_REASONING_EFFORT_*`);
    /// `minimal` is raised to Anthropic's 1024-token thinking minimum.
    fn default() -> EffortBudgets {
        EffortBudgets([1024, 1024, 2048, 4096, 8192])
    }
}

/// Effort tier ↔ thinking budget per target model (§7.1); models without their own entry use
/// the default tiers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EffortTable {
    default: EffortBudgets,
    models: BTreeMap<String, EffortBudgets>,
}

impl EffortTable {
    pub fn new(default: EffortBudgets, models: BTreeMap<String, EffortBudgets>) -> EffortTable {
        EffortTable { default, models }
    }

    pub fn effort_to_budget(&self, model: &str, effort: Effort) -> u32 {
        self.budgets(model).budget(effort)
    }

    /// The highest tier whose budget the given budget reaches; `minimal` below every tier.
    pub fn budget_to_effort(&self, model: &str, budget: u64) -> Effort {
        let budgets = self.budgets(model);
        [Effort::Xhigh, Effort::High, Effort::Medium, Effort::Low]
            .into_iter()
            .find(|tier| budget >= u64::from(budgets.budget(*tier)))
            .unwrap_or(Effort::Minimal)
    }

    fn budgets(&self, model: &str) -> &EffortBudgets {
        self.models.get(model).unwrap_or(&self.default)
    }
}

/// A thinking/effort request after reading it: off, or one tier.
pub(crate) enum EffortRequest {
    Off,
    Tier(Effort),
}

/// Reads a chat `reasoning_effort` / Responses `reasoning.effort`; `None` for an unknown tier.
pub(crate) fn effort_request(value: &str) -> Option<EffortRequest> {
    match value {
        "none" => Some(EffortRequest::Off),
        other => Effort::parse(other).map(EffortRequest::Tier),
    }
}

/// An effort string for a target that takes it as is (chat, Responses): known tiers only, and
/// only for a reasoning model; `none` to a model without reasoning is simply not sent.
pub(crate) fn gated_effort(
    effort: &str,
    field: &str,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Option<String>, BridgeError> {
    match effort_request(effort) {
        Some(EffortRequest::Off) if !cx.target_model_caps.reasoning => {
            rec.mapped(field);
            Ok(None)
        }
        Some(_) if cx.target_model_caps.reasoning => {
            rec.mapped(field);
            Ok(Some(effort.to_owned()))
        }
        _ => {
            rec.unsupported(field)?;
            Ok(None)
        }
    }
}

pub(crate) fn to_raw<T: Serialize + ?Sized>(
    value: &T,
    field: &str,
) -> Result<Box<RawValue>, BridgeError> {
    serde_json::value::to_raw_value(value).map_err(|_| malformed(field))
}

pub(crate) fn from_raw<T: DeserializeOwned>(raw: &RawValue, field: &str) -> Result<T, BridgeError> {
    serde_json::from_str(raw.get()).map_err(|_| malformed(field))
}

pub(crate) fn from_value<T: DeserializeOwned>(
    value: &serde_json::Value,
    field: &str,
) -> Result<T, BridgeError> {
    T::deserialize(value).map_err(|_| malformed(field))
}

pub(crate) fn malformed(field: &str) -> BridgeError {
    BridgeError::Malformed {
        field: field.to_owned(),
    }
}

/// `(media_type, data)` of a `data:<media>;base64,<data>` URL.
pub(crate) fn data_url(url: &str) -> Option<(&str, &str)> {
    let (meta, data) = url.strip_prefix("data:")?.split_once(',')?;
    Some((meta.strip_suffix(";base64")?, data))
}

pub(crate) fn data_url_of(media_type: &str, data: &str) -> String {
    format!("data:{media_type};base64,{data}")
}

pub(crate) fn is_http_url(url: &str) -> bool {
    url.starts_with("https://") || url.starts_with("http://")
}

/// The output cap a target that requires one is sent: the client's, else the catalog's.
pub(crate) fn required_output_cap(
    client: Option<u64>,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<u64, BridgeError> {
    if let Some(cap) = client {
        return Ok(cap);
    }
    let cap = cx
        .catalog_max_output
        .ok_or(BridgeError::OutputCapRequired)?;
    rec.mapped("max_tokens");
    Ok(cap)
}

/// The `type` of a part or item kept as an untyped value, for naming it in a report.
pub(crate) fn type_name(value: &serde_json::Value) -> Option<&str> {
    value.get("type").and_then(serde_json::Value::as_str)
}

/// A Responses message `content`: a string or typed parts (shared by B5 and B6).
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub(crate) enum ResponsesContent {
    Text(String),
    Parts(Vec<ResponsesPart>),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum ResponsesPart {
    InputText {
        text: String,
        #[serde(flatten)]
        extra: litellm_protocol::Extra,
    },
    InputImage {
        image_url: Option<String>,
        file_id: Option<String>,
        detail: Option<String>,
        #[serde(flatten)]
        extra: litellm_protocol::Extra,
    },
    InputFile {
        file_id: Option<String>,
        file_data: Option<String>,
        file_url: Option<String>,
        filename: Option<String>,
        #[serde(flatten)]
        extra: litellm_protocol::Extra,
    },
    /// Assistant history; `annotations` and `logprobs` describe the earlier response only.
    OutputText {
        text: String,
        #[serde(flatten)]
        extra: litellm_protocol::Extra,
    },
    Refusal {
        refusal: String,
        #[serde(flatten)]
        extra: litellm_protocol::Extra,
    },
    #[serde(untagged)]
    Other(serde_json::Value),
}

/// Keys of an `output_text` part that only describe the response it came from.
pub(crate) const OUTPUT_TEXT_ARTIFACTS: &[&str] = &["annotations", "logprobs"];

/// The Responses `text` object (`format`, `verbosity`), shared by B5 and B6.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ResponsesText {
    pub(crate) format: Option<serde_json::Value>,
    pub(crate) verbosity: Option<String>,
    #[serde(flatten)]
    pub(crate) extra: litellm_protocol::Extra,
}

/// A Responses `text.format` / chat `json_schema` structured-output request.
#[derive(Debug, Clone)]
pub(crate) struct SchemaFormat {
    pub(crate) name: String,
    pub(crate) description: Option<String>,
    pub(crate) schema: Option<Box<RawValue>>,
    pub(crate) strict: Option<bool>,
}
