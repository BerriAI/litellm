//! The compiled-in implementations of declared services whose upstream is not OpenAI shaped
//! (design §7.4.2). A spec names one in `[services.*] native`.

pub use litellm_infra_providers_core::native_services::SERVICE_IMPLS;
pub use litellm_infra_providers_core::services::{ServiceImpl, ServiceRegistry};
