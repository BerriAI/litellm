//! The deployment facts a route prices a finished call with

use serde::{Deserialize, Serialize};

/// The deployment facts Python's `Logging.response_cost_calculator` prices a call with, sent by the host with the call.
/// A host sends none for a call Python prices another way (custom pricing, a pricing provider override), and the route
/// then leaves it `Deferred`
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PricingIdentity {
    /// The router deployment's `model_info.id`, which keys the row the router registered for it
    #[serde(default)]
    pub deployment_id: Option<String>,
    #[serde(default)]
    pub base_model: Option<String>,
    /// The Bedrock Mantle region the call was priced under
    #[serde(default)]
    pub region: Option<String>,
    #[serde(default)]
    pub vertex_location: Option<String>,
    #[serde(default)]
    pub data_residency: Option<String>,
}
