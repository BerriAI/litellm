//! The request log on the application side (design §8.26): the bounded queue behind the sink,
//! the per-request context the pipeline fills, the effective policy and the background jobs.

pub mod hook;
pub mod jobs;
pub mod policy;
pub mod queue;

pub use hook::{EndHold, RequestLogContext, RequestLogHook, ResponseEnd, ResponseFacts};
pub use policy::PolicyCache;
pub use queue::{QueueReceiver, QueueSink, RequestLogQueue, ServiceLogMetrics};
