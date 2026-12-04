//! Durable state of agents and automated workflows (design §8.23.14): runs with an event log and
//! a conversation. There is no execution engine, only storage.

mod service;

pub use litellm_ports::platform::{
    StoredWorkflowEvent as WorkflowEvent, StoredWorkflowMessage as WorkflowMessage,
    StoredWorkflowRun as WorkflowRun,
};
pub use service::{
    NewEventRequest, NewMessageRequest, NewRunRequest, RunDetail, RunListQuery, RunPatch,
    WORKFLOW_EVENTS_DEFAULT, WORKFLOW_EVENTS_MAX, WORKFLOW_MESSAGES_DEFAULT, WORKFLOW_MESSAGES_MAX,
    WORKFLOW_RUNS_DEFAULT, WORKFLOW_RUNS_MAX, WorkflowAdminFlows, WorkflowError, WorkflowFlows,
    WorkflowService,
};
