//! Asynchronous provider jobs (design §8.18.6): the kinds, how an upstream job ended, the polling
//! backoff, the deadline and the mapping of an end to a ledger event.

pub mod backoff;
pub mod billing;
pub mod bounds;
pub mod deadline;

/// A kind of asynchronous job, as `async_jobs.kind` persists it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum JobKind {
    Batch,
    GatewayBatch,
    FineTune,
    Video,
    EvalRun,
    AssistantsRun,
    Interaction,
}

persisted_names!(JobKind, name, {
    Batch => "batch",
    GatewayBatch => "gateway_batch",
    FineTune => "fine_tune",
    Video => "video",
    EvalRun => "eval_run",
    AssistantsRun => "assistants_run",
    Interaction => "interaction",
});

impl JobKind {
    pub const ALL: [JobKind; 7] = [
        JobKind::Batch,
        JobKind::GatewayBatch,
        JobKind::FineTune,
        JobKind::Video,
        JobKind::EvalRun,
        JobKind::AssistantsRun,
        JobKind::Interaction,
    ];

    /// The kind of the managed resource that carries the id of a job of this kind.
    pub fn resource_kind(self) -> &'static str {
        match self {
            JobKind::GatewayBatch => JobKind::Batch.name(),
            other => other.name(),
        }
    }
}

/// How an upstream job ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobTerminal {
    Completed,
    Failed,
    Cancelled,
    Expired,
    /// The job paused for its client (an assistants run waiting for tool outputs): the provider
    /// reports no usage for what ran so far, so the phase may settle on partial evidence.
    Stopped,
}
