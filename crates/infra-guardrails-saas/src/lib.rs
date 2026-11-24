#![deny(warnings)]
#![forbid(unsafe_code)]
//! Guardrail drivers that post the request to a vendor's HTTP service and read a verdict back
//! (design §8.20.9, §8.20.10). The generic webhook protocol carries every security rule: the
//! outbound data categories, the signature, the header allowlist and the rule that an answer can
//! only rewrite what was inspected. Some vendor drivers are presets over it, the others speak
//! their vendor's own protocol with the shared rules of `litellm_infra_guardrails_core::native`.

pub mod akto;
pub mod aporia;
mod chat;
pub mod cisco;
pub mod conduct;
pub mod compresr;
pub mod deepkeep;
pub mod dynamoai;
pub mod enkryptai;
pub mod generic_api;
pub mod guardrails_ai;
pub mod grayswan;
pub mod headroom;
pub mod ibm;
pub mod lakera_v2;
pub mod llm_guard;
pub mod openai_moderation;
pub mod presidio;
pub mod panw;
pub mod promptguard;
pub mod qualifire;
pub mod qostodian;
pub mod reco;
pub mod repello;
mod shrink;
pub mod typesafe;
pub mod wingback;
