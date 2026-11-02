//! The streaming commit point (§8.3): events before the first content event are held back, so
//! an upstream failure there stays retryable; after it, everything (errors included) goes to
//! the client and the stream can only end.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    /// `message_start`, `ping`, `response.created` and the like.
    Meta,
    /// Text, tool call or reasoning delta.
    Content,
    Usage,
    Error,
    Terminal,
}

/// `Drop`: discard this event and everything still buffered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommitAction {
    Buffer,
    FlushAndEmit,
    Emit,
    Drop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Phase {
    #[default]
    Buffering,
    Committed,
    Closed {
        committed: bool,
    },
}

#[derive(Debug, Clone, Default)]
pub struct CommitBuffer {
    phase: Phase,
}

impl CommitBuffer {
    pub fn push(&mut self, kind: EventKind) -> CommitAction {
        let (next, action) = match (self.phase, kind) {
            (Phase::Buffering, EventKind::Meta | EventKind::Usage) => {
                (Phase::Buffering, CommitAction::Buffer)
            }
            (Phase::Buffering, EventKind::Content) => {
                (Phase::Committed, CommitAction::FlushAndEmit)
            }
            (Phase::Buffering, EventKind::Terminal) => (
                Phase::Closed { committed: true },
                CommitAction::FlushAndEmit,
            ),
            (Phase::Buffering, EventKind::Error) => {
                (Phase::Closed { committed: false }, CommitAction::Drop)
            }
            (Phase::Committed, EventKind::Meta | EventKind::Content | EventKind::Usage) => {
                (Phase::Committed, CommitAction::Emit)
            }
            (Phase::Committed, EventKind::Error | EventKind::Terminal) => {
                (Phase::Closed { committed: true }, CommitAction::Emit)
            }
            (closed @ Phase::Closed { .. }, _) => (closed, CommitAction::Drop),
        };
        self.phase = next;
        action
    }

    /// Whether anything reached the client; once it has, the attempt can no longer be retried.
    pub fn committed(&self) -> bool {
        match self.phase {
            Phase::Buffering => false,
            Phase::Committed => true,
            Phase::Closed { committed } => committed,
        }
    }
}
