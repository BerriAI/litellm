//! The compiled-in implementations of declared services whose upstream is not OpenAI shaped
//! (design §7.4.2). A spec names one in `[services.*] native`.

pub use litellm_infra_providers_core::services::{ServiceImpl, ServiceRegistry};

pub static SERVICE_IMPLS: ServiceRegistry = phf::phf_map! {};
