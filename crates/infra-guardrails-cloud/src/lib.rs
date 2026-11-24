#![deny(warnings)]
#![forbid(unsafe_code)]
//! Guardrail drivers of cloud vendors that sign or authenticate their own requests (design
//! §8.20.5, §8.20.10): Bedrock `ApplyGuardrail`, the Azure AI Content Safety text operations,
//! Google Model Armor and text moderation, and Microsoft Purview. A tenant-scoped instance
//! only ever uses the credentials stored in its own secrets, never the host's identity, and a
//! vendor that cannot be reached or does not answer in the documented shape is a failure,
//! never an allow.

pub mod azure;
pub mod azure_prompt_shield;
pub mod azure_text;
pub mod bedrock;
mod common;
mod google;
pub mod google_text;
pub mod model_armor;
pub mod purview;
