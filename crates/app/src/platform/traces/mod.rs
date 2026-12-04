//! Read-only agent traces over the request log (design §8.23.13, §16.1 #5; plan P9 Task 53b).

mod service;

pub use service::{
    NotConfiguredTraceRepo, TraceConfig, TraceError, TraceFlows, TracePage, TraceService,
};
