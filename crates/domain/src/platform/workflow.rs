//! The states of a workflow run and the events that move them (design §8.23.14).

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RunStatus {
    Pending,
    Running,
    Paused,
    Completed,
    Failed,
}

impl RunStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            RunStatus::Pending => "pending",
            RunStatus::Running => "running",
            RunStatus::Paused => "paused",
            RunStatus::Completed => "completed",
            RunStatus::Failed => "failed",
        }
    }

    pub fn parse(text: &str) -> Option<RunStatus> {
        match text {
            "pending" => Some(RunStatus::Pending),
            "running" => Some(RunStatus::Running),
            "paused" => Some(RunStatus::Paused),
            "completed" => Some(RunStatus::Completed),
            "failed" => Some(RunStatus::Failed),
            _ => None,
        }
    }
}

/// The status an event of `event_type` sets on its run. `completed` is never the result of an
/// event, only of a patch of the run.
pub fn event_status(event_type: &str) -> Option<RunStatus> {
    match event_type {
        "step.started" | "hook.received" => Some(RunStatus::Running),
        "step.failed" => Some(RunStatus::Failed),
        "hook.waiting" => Some(RunStatus::Paused),
        _ => None,
    }
}
