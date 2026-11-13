#![deny(warnings)]
#![forbid(unsafe_code)]
//! Integration drivers that export a request's trace to a tenant's own observability backend
//! (design §8.19.2 A, §8.19.7). Every send goes through the egress the framework hands in.

pub mod otlp;
pub mod rest;

pub use rest::{
    argilla, athina, braintrust, datadog_llm_obs, deepeval, galileo, greenscale, helicone,
    langsmith, literalai, lunary, opik, posthog, promptlayer,
};
