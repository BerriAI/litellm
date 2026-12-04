//! Guardrail framework domain rules (§8.20): the check input, verdicts, failure folding,
//! stream policies, mount resolution and the CEL cost estimator.

pub mod block;
pub mod cel_cost;
pub mod driver_kind;
pub mod failure;
pub mod input;
pub mod mounts;
pub mod retrieve;
pub mod stream;
pub mod verdict;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Mode {
    PreCall,
    PostCall,
    DuringCall,
    LoggingOnly,
    PreMcpCall,
    DuringMcpCall,
    PostMcpCall,
    RealtimeInputTranscription,
}

persisted_names!(Mode, name, {
    PreCall => "pre_call",
    PostCall => "post_call",
    DuringCall => "during_call",
    LoggingOnly => "logging_only",
    PreMcpCall => "pre_mcp_call",
    DuringMcpCall => "during_mcp_call",
    PostMcpCall => "post_mcp_call",
    RealtimeInputTranscription => "realtime_input_transcription",
});

impl Mode {
    pub const ALL: [Mode; 8] = [
        Mode::PreCall,
        Mode::PostCall,
        Mode::DuringCall,
        Mode::LoggingOnly,
        Mode::PreMcpCall,
        Mode::DuringMcpCall,
        Mode::PostMcpCall,
        Mode::RealtimeInputTranscription,
    ];
}

/// A legacy driver name that is retired on purpose: no driver is registered for it and an
/// instance naming it is refused at save time with `code`, which names the replacement when
/// there is one. The list is checked against `not_implemented.toml` by the guardrail manifest
/// test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetiredDriver {
    pub name: &'static str,
    /// The registered driver that took over, when the vendor's own API moved to one.
    pub replacement: Option<&'static str>,
    pub code: &'static str,
}

pub const RETIRED_DRIVERS: [RetiredDriver; 2] = [
    RetiredDriver {
        name: "lakera",
        replacement: Some("lakera_v2"),
        code: "driver_retired_use_lakera_v2",
    },
    RetiredDriver {
        name: "noma",
        replacement: Some("noma_v2"),
        code: "driver_retired_use_noma_v2",
    },
];

pub fn retired_driver(name: &str) -> Option<&'static RetiredDriver> {
    RETIRED_DRIVERS.iter().find(|retired| retired.name == name)
}

/// The unit prices an instance sets in its config as `price_override` (design §8.20.5): an
/// object from the guardrail's own unit name to USD per unit, each at least 0. Absent is no
/// override. A value that is not a number or is negative is refused, so the instance cannot be
/// saved or bound.
pub fn price_override(
    params: &serde_json::Value,
) -> Result<
    std::collections::BTreeMap<crate::usage::GuardrailUnitName, crate::money::UnitPrice>,
    PriceOverrideError,
> {
    let Some(value) = params.get("price_override") else {
        return Ok(Default::default());
    };
    let object = value.as_object().ok_or(PriceOverrideError::NotAnObject)?;
    object
        .iter()
        .map(|(unit, price)| {
            let text = price
                .as_number()
                .ok_or(PriceOverrideError::NotANumber)?
                .to_string();
            let number = text
                .parse::<rust_decimal::Decimal>()
                .or_else(|_| rust_decimal::Decimal::from_scientific(&text))
                .map_err(|_| PriceOverrideError::NotANumber)?;
            let price =
                crate::money::UnitPrice::new(number).map_err(|_| PriceOverrideError::Negative)?;
            Ok((crate::usage::GuardrailUnitName::new(unit), price))
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PriceOverrideError {
    #[error("`price_override` must be an object of unit prices")]
    NotAnObject,
    #[error("a unit price must be a number")]
    NotANumber,
    #[error("a unit price must not be negative")]
    Negative,
}

/// `params` as a driver reads them: `price_override` belongs to billing, not to the driver, whose
/// config rejects unknown keys.
pub fn driver_params(params: &serde_json::Value) -> serde_json::Value {
    let mut params = params.clone();
    if let Some(object) = params.as_object_mut() {
        object.remove("price_override");
    }
    params
}
