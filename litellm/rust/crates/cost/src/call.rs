use crate::price::{Channel, Prices, Residency, ServiceTier};

/// Facts about the call, never about the row or the provider
#[derive(Clone, Debug, PartialEq)]
pub struct CallContext {
    /// Requested service tier, `"fast"` maps to `Priority` as in Python
    pub tier: ServiceTier,
    /// Online, batch or decisions
    pub channel: Channel,
    /// OpenAI data residency, picks the residency uplift
    pub residency: Option<Residency>,
    /// OpenAI call sent to the FedRAMP endpoint, picks the FedRAMP uplift
    pub fedramp_endpoint: bool,
    /// Vertex call sent to a regional endpoint, picks the regional uplift
    pub non_global_endpoint: bool,
    /// Anthropic `speed: fast`, picks the speed uplift
    pub speed: Option<Speed>,
    /// Anthropic and Bedrock `inference_geo`, picks the geo uplift
    pub inference_geo: Option<InferenceGeo>,
    /// OpenAI background `completion_window`, picks the completion window discount
    pub completion_window: Option<CompletionWindow>,
    /// When the call was billed, for off-peak windows
    pub at: jiff::Timestamp,
    /// Per-call custom pricing, lowered like a row and applied field by field over it
    pub overlay: Option<Prices>,
}

/// The discounted OpenAI background completion windows. The default `soonest` window bills at Standard
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CompletionWindow {
    TwoHours,
    EightHours,
}

impl CompletionWindow {
    /// `background_options.completion_window` as the request wrote it
    pub fn named(window: &str) -> Option<Self> {
        match window {
            "2h" => Some(Self::TwoHours),
            "8h" => Some(Self::EightHours),
            _ => None,
        }
    }
}

/// Anthropic `speed`
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Deserialize),
    serde(rename_all = "lowercase")
)]
pub enum Speed {
    Fast,
}

/// Anthropic and Bedrock `inference_geo`, lowercased as in Python
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(from = "String"))]
pub struct InferenceGeo(Box<str>);

impl From<String> for InferenceGeo {
    fn from(geo: String) -> Self {
        Self::new(&geo)
    }
}

impl InferenceGeo {
    pub fn new(geo: &str) -> Self {
        Self(geo.to_lowercase().into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}
