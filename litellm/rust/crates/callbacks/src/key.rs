//! The keys a callback author declares: surfaces of the request and response, records every
//! handler reads without declaring them, and the value of each hook that has one. Each key
//! expands to the [`Field`]s that carry it, and every field has exactly one home among them or
//! is private to a built-in, pinned against `contract.json` on both sides.

use serde::{Deserialize, Serialize};
use strum::VariantArray;

use crate::field::{Field, FieldSet};
use crate::hook::Hook;

#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    strum::VariantArray,
)]
pub enum Surface {
    #[serde(rename = "request.messages")]
    RequestMessages,
    #[serde(rename = "request.params")]
    RequestParams,
    #[serde(rename = "request.headers")]
    RequestHeaders,
    #[serde(rename = "route")]
    Route,
    #[serde(rename = "provider.request")]
    ProviderRequest,
    #[serde(rename = "provider.response")]
    ProviderResponse,
    #[serde(rename = "response.body")]
    ResponseBody,
    #[serde(rename = "response.headers")]
    ResponseHeaders,
    #[serde(rename = "metadata")]
    Metadata,
}

#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    strum::VariantArray,
)]
#[serde(rename_all = "snake_case")]
pub enum Record {
    Model,
    KeyIdentity,
    KeyLimits,
    Outcome,
    Usage,
    Cost,
    AttemptTiming,
    LogId,
    Error,
}

#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    strum::VariantArray,
)]
#[serde(rename_all = "snake_case")]
pub enum HookValue {
    DeploymentResult,
    CallResult,
    StreamChunk,
    LogPayload,
    Event,
    ModelList,
    ToolResult,
}

/// Where a [`Field`] lives for a callback author, or [`Home::Private`] for built-in state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "name", rename_all = "snake_case")]
pub enum Home {
    Surface(Surface),
    Record(Record),
    HookValue(HookValue),
    Private,
}

impl Field {
    pub const fn home(self) -> Home {
        match self {
            Self::Model => Home::Record(Record::Model),
            Self::KeyIdentity => Home::Record(Record::KeyIdentity),
            Self::KeyLimits => Home::Record(Record::KeyLimits),
            Self::Outcome => Home::Record(Record::Outcome),
            Self::Usage => Home::Record(Record::Usage),
            Self::Cost => Home::Record(Record::Cost),
            Self::AttemptTiming => Home::Record(Record::AttemptTiming),
            Self::LogId => Home::Record(Record::LogId),
            Self::Error => Home::Record(Record::Error),
            Self::Messages | Self::Input => Home::Surface(Surface::RequestMessages),
            Self::OptionalParams | Self::Tools | Self::DynamicParams | Self::RequestBody => {
                Home::Surface(Surface::RequestParams)
            }
            Self::RequestHeaders => Home::Surface(Surface::RequestHeaders),
            Self::CandidateDeployments | Self::Deployment => Home::Surface(Surface::Route),
            Self::ProviderRequestBody => Home::Surface(Surface::ProviderRequest),
            Self::ProviderResponseRaw | Self::ProviderResponseHeaders => {
                Home::Surface(Surface::ProviderResponse)
            }
            Self::Response | Self::AssembledStream => Home::Surface(Surface::ResponseBody),
            Self::ResponseHeaders => Home::Surface(Surface::ResponseHeaders),
            Self::Metadata | Self::GuardrailInfo | Self::RequestTags => {
                Home::Surface(Surface::Metadata)
            }
            Self::StreamChunk => Home::HookValue(HookValue::StreamChunk),
            Self::StandardLoggingPayload => Home::HookValue(HookValue::LogPayload),
            Self::ModelList => Home::HookValue(HookValue::ModelList),
            Self::ToolResult => Home::HookValue(HookValue::ToolResult),
            Self::DeprecatedKwargs
            | Self::DeprecatedResponseObj
            | Self::BudgetPlan
            | Self::BudgetReservation
            | Self::RateLimitStatuses
            | Self::OutputCap
            | Self::RateLimitState
            | Self::LoggedRequest
            | Self::McpToolCall
            | Self::ColdStorageObjectKey
            | Self::StandardLoggingPayloadRef
            | Self::LoggedKeyIdentity
            | Self::LoggedModelGroup
            | Self::MetadataLabels
            | Self::InputSequenceLength
            | Self::LimiterRequest
            | Self::SpendLogId
            | Self::BilledRetryAttempts
            | Self::SpendLogInput => Home::Private,
        }
    }
}

fn homed(home: Home) -> FieldSet {
    FieldSet::of(
        &Field::VARIANTS
            .iter()
            .copied()
            .filter(|field| field.home() == home)
            .collect::<Vec<_>>(),
    )
}

impl Surface {
    pub const fn writable(self) -> bool {
        !matches!(self, Self::ProviderResponse)
    }

    pub fn fields(self) -> FieldSet {
        let aliases = match self {
            Self::Route => FieldSet::of(&[Field::Model]),
            _ => FieldSet::EMPTY,
        };
        homed(Home::Surface(self)) | aliases
    }
}

impl Record {
    pub const fn writable(self) -> bool {
        matches!(self, Self::Error)
    }

    pub fn fields(self) -> FieldSet {
        homed(Home::Record(self))
    }
}

impl HookValue {
    pub const fn hook(self) -> Hook {
        match self {
            Self::DeploymentResult => Hook::PostDeploymentCall,
            Self::CallResult => Hook::PostCall,
            Self::StreamChunk => Hook::StreamChunk,
            Self::LogPayload => Hook::LogPrepare,
            Self::Event => Hook::LifecycleEvent,
            Self::ModelList => Hook::ListModels,
            Self::ToolResult => Hook::McpToolResult,
        }
    }

    pub const fn writable(self) -> bool {
        !matches!(
            self,
            Self::DeploymentResult | Self::CallResult | Self::Event
        )
    }

    pub fn fields(self) -> FieldSet {
        let aliases = match self {
            Self::DeploymentResult | Self::CallResult => FieldSet::of(&[Field::Response]),
            _ => FieldSet::EMPTY,
        };
        homed(Home::HookValue(self)) | aliases
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::messages(Surface::RequestMessages, &[Field::Messages, Field::Input])]
    #[case::route_carries_the_model_it_rewrites(
        Surface::Route,
        &[Field::Model, Field::CandidateDeployments, Field::Deployment]
    )]
    #[case::provider_response(
        Surface::ProviderResponse,
        &[Field::ProviderResponseRaw, Field::ProviderResponseHeaders]
    )]
    fn a_surface_expands_to_the_fields_that_carry_it(
        #[case] surface: Surface,
        #[case] fields: &[Field],
    ) {
        assert_eq!(surface.fields(), FieldSet::of(fields));
    }

    #[rstest]
    #[case::call_result(HookValue::CallResult, &[Field::Response])]
    #[case::log_payload(HookValue::LogPayload, &[Field::StandardLoggingPayload])]
    #[case::event_has_no_field_of_its_own(HookValue::Event, &[])]
    fn a_hook_value_expands_to_the_fields_that_carry_it(
        #[case] value: HookValue,
        #[case] fields: &[Field],
    ) {
        assert_eq!(value.fields(), FieldSet::of(fields));
    }
}
