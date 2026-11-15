#![deny(warnings)]
#![forbid(unsafe_code)]
//! Guardrail drivers that post the request to a vendor's HTTP service and read a verdict back
//! (design §8.20.9, §8.20.10). The generic webhook protocol carries every security rule: the
//! outbound data categories, the signature, the header allowlist and the rule that an answer can
//! only rewrite what was inspected. Vendor drivers are presets over it.

pub mod deepkeep;
pub mod generic_api;
pub mod qostodian;
pub mod reco;
pub mod wingback;
