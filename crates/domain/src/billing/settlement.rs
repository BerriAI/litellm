//! Settlement-basis matrix (§8.7.1): how a call's end maps to a basis, and
//! how partial evidence becomes billable tokens.

use std::str::FromStr;

use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

use crate::UnknownVariant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BillingRuleError {
    #[error("safety factor below 1")]
    SafetyFactorBelowOne,
    #[error("billable token count overflow")]
    TokenOverflow,
}

/// Persisted on the operation and the spend event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SettlementBasis {
    Authoritative,
    ProvenZero,
    ContractEstimated,
    PartialEvidence,
    Unknown,
}

impl SettlementBasis {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Authoritative => "authoritative",
            Self::ProvenZero => "proven_zero",
            Self::ContractEstimated => "contract_estimated",
            Self::PartialEvidence => "partial_evidence",
            Self::Unknown => "unknown",
        }
    }
}

impl FromStr for SettlementBasis {
    type Err = UnknownVariant;

    fn from_str(s: &str) -> Result<SettlementBasis, UnknownVariant> {
        [
            Self::Authoritative,
            Self::ProvenZero,
            Self::ContractEstimated,
            Self::PartialEvidence,
            Self::Unknown,
        ]
        .into_iter()
        .find(|basis| basis.name() == s)
        .ok_or_else(|| UnknownVariant(s.to_owned()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartialReason {
    ClientCancelled,
    StreamInterrupted,
    PluginAborted,
    /// The attempt lost a hedged call (`fastest_response`) and was cancelled by the gateway.
    HedgeLost,
    /// An active probe failed after it was sent; its cost is an estimate, never proven zero.
    ProbeFailed,
}

/// How an upstream call ended, as observed by the gateway.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallEnd {
    CompletedWithUsage,
    CompletedEstimated,
    /// `no_charge_declared`: the adapter contract declares this provider x
    /// error class as not billed.
    ErrorBeforeCommit {
        no_charge_declared: bool,
    },
    NotInvoked,
    Partial {
        reason: PartialReason,
    },
    NoEvidence,
}

pub fn classify(end: &CallEnd) -> SettlementBasis {
    match end {
        CallEnd::CompletedWithUsage => SettlementBasis::Authoritative,
        CallEnd::CompletedEstimated => SettlementBasis::ContractEstimated,
        CallEnd::ErrorBeforeCommit {
            no_charge_declared: true,
        }
        | CallEnd::NotInvoked => SettlementBasis::ProvenZero,
        // Without a declared no-charge contract, zero cannot be proven.
        CallEnd::ErrorBeforeCommit {
            no_charge_declared: false,
        }
        | CallEnd::NoEvidence => SettlementBasis::Unknown,
        CallEnd::Partial { .. } => SettlementBasis::PartialEvidence,
    }
}

/// Multiplier (>= 1) applied to forwarded output under `PartialEvidence`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "Decimal", into = "Decimal")]
pub struct SafetyFactor(Decimal);

impl SafetyFactor {
    /// 1.2 (§8.7.1).
    pub const DEFAULT: SafetyFactor = SafetyFactor(Decimal::from_parts(12, 0, 0, false, 1));

    pub fn new(value: Decimal) -> Result<SafetyFactor, BillingRuleError> {
        if value < Decimal::ONE {
            return Err(BillingRuleError::SafetyFactorBelowOne);
        }
        Ok(SafetyFactor(value))
    }

    pub fn value(&self) -> Decimal {
        self.0
    }
}

impl TryFrom<Decimal> for SafetyFactor {
    type Error = BillingRuleError;

    fn try_from(value: Decimal) -> Result<Self, Self::Error> {
        SafetyFactor::new(value)
    }
}

impl From<SafetyFactor> for Decimal {
    fn from(value: SafetyFactor) -> Decimal {
        value.0
    }
}

/// Evidence saved with a `PartialEvidence` settlement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartialEvidence {
    /// Input usage reported by the upstream before the cut (not scaled).
    pub observed_input: Option<u64>,
    /// Output tokens already forwarded to the client.
    pub forwarded_output: u64,
    pub safety_factor: SafetyFactor,
    pub reason: PartialReason,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartialTokens {
    pub input: u64,
    pub output: u64,
}

/// `input + ceil(forwarded output x safety_factor)` (§8.7.1). The input is the
/// upstream-reported count, or the prompt count measured at admission
/// (`admitted_prompt`) when the upstream had not reported one yet; it is never
/// scaled. Rounding up keeps the estimate biased toward over-charging. Overflow
/// is an error. The one rule for both (review N3).
pub fn partial_billable_tokens(
    e: &PartialEvidence,
    admitted_prompt: u64,
) -> Result<PartialTokens, BillingRuleError> {
    let scaled = Decimal::from(e.forwarded_output)
        .checked_mul(e.safety_factor.0)
        .ok_or(BillingRuleError::TokenOverflow)?
        .ceil();
    let output = u64::try_from(scaled).map_err(|_| BillingRuleError::TokenOverflow)?;
    Ok(PartialTokens {
        input: e.observed_input.unwrap_or(admitted_prompt),
        output,
    })
}

persisted_names!(PartialReason, name, {
    ClientCancelled => "client_cancelled",
    StreamInterrupted => "stream_interrupted",
    PluginAborted => "plugin_aborted",
    HedgeLost => "hedge_lost",
    ProbeFailed => "probe_failed",
});
