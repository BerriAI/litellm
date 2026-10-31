//! Stored Response lifecycle (§6.6, §8.15). Only `Completed` can be continued from.

use serde::{Deserialize, Serialize};

use super::InvalidTransition;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseState {
    Queued,
    InProgress,
    Completed,
    Failed,
    Incomplete,
    Cancelled,
    Deleted,
    Expired,
}

impl ResponseState {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Incomplete => "incomplete",
            Self::Cancelled => "cancelled",
            Self::Deleted => "deleted",
            Self::Expired => "expired",
        }
    }

    pub fn can_continue_from(&self) -> bool {
        matches!(self, Self::Completed)
    }

    /// Generated terminal states can be fetched (a cancelled response keeps its partial output).
    pub fn is_readable(&self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Failed | Self::Incomplete | Self::Cancelled
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseEvent {
    FirstContent,
    Complete,
    Fail,
    MarkIncomplete,
    Cancel,
    ExecutorLost,
    Delete,
    Expire,
}

impl ResponseEvent {
    pub fn name(&self) -> &'static str {
        match self {
            Self::FirstContent => "first_content",
            Self::Complete => "complete",
            Self::Fail => "fail",
            Self::MarkIncomplete => "mark_incomplete",
            Self::Cancel => "cancel",
            Self::ExecutorLost => "executor_lost",
            Self::Delete => "delete",
            Self::Expire => "expire",
        }
    }
}

pub fn transition(
    from: ResponseState,
    event: ResponseEvent,
) -> Result<ResponseState, InvalidTransition> {
    use ResponseEvent as E;
    use ResponseState as S;
    match (from, event) {
        (S::Queued, E::FirstContent) => Ok(S::InProgress),
        (S::Queued, E::Cancel) => Ok(S::Cancelled),
        (S::Queued | S::InProgress, E::Fail | E::ExecutorLost) => Ok(S::Failed),
        (S::InProgress, E::Complete) => Ok(S::Completed),
        (S::InProgress, E::MarkIncomplete) => Ok(S::Incomplete),
        (S::InProgress, E::Cancel) => Ok(S::Cancelled),
        (S::Completed | S::Failed | S::Incomplete | S::Cancelled, E::Delete) => Ok(S::Deleted),
        (S::Completed | S::Failed | S::Incomplete | S::Cancelled, E::Expire) => Ok(S::Expired),
        _ => Err(InvalidTransition {
            from: from.name(),
            event: event.name(),
        }),
    }
}
