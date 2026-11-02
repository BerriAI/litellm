//! Billing authority rules (§8.7, §8.7.1, §8.18.1): the operation state
//! machine with its reservation effects and fencing, the settlement-basis
//! matrix, and the operation role / charge policy vocabulary.

mod operation;
pub mod ptu;
pub mod roles;
mod settlement;
mod usage_convert;

pub use crate::UnknownVariant;
pub use operation::{
    BillingEvent, BillingOpState, BillingOutcome, BillingStep, Fencing, ReservationEffect,
    SettlementContract, TakeOver, evidence_basis, fenced_generation, fencing, take_over,
    transition,
};
pub use roles::{AttachedRole, ChargePolicy, CredentialSource, OperationRole, Slot, UsageOrigin};
pub use settlement::{
    BillingRuleError, CallEnd, PartialEvidence, PartialReason, PartialTokens, SafetyFactor,
    SettlementBasis, classify, partial_billable_tokens,
};
pub use usage_convert::partial_usage;
