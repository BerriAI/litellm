pub use litellm_token_usage::{InferenceGeo, Speed};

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
    /// When the call was billed, for off-peak windows
    pub at: jiff::Timestamp,
    /// Per-call custom pricing, lowered like a row and applied field by field over it
    pub overlay: Option<Prices>,
}
