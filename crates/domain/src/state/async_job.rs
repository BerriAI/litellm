//! Async job lifecycle (§6.6, §8.18.6.2). Terminal states are `Finished` and
//! `FailedToSubmit`; `TimedOut` and `Lost` resolve to `Finished` via evidence.

use serde::{Deserialize, Serialize};

use super::InvalidTransition;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AsyncJobState {
    Submitting,
    Running,
    AwaitingInput,
    Cancelling,
    Finalizing,
    Finished,
    FailedToSubmit,
    TimedOut,
    Lost,
}

impl AsyncJobState {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Submitting => "submitting",
            Self::Running => "running",
            Self::AwaitingInput => "awaiting_input",
            Self::Cancelling => "cancelling",
            Self::Finalizing => "finalizing",
            Self::Finished => "finished",
            Self::FailedToSubmit => "failed_to_submit",
            Self::TimedOut => "timed_out",
            Self::Lost => "lost",
        }
    }

    /// The job runs at the provider, waits there for input, or is being cancelled or finalized:
    /// the provider may still answer about it, and it may not be deleted. The one list of these
    /// states for reads and deletes (ruling 130).
    pub fn in_flight(self) -> bool {
        matches!(
            self,
            Self::Running | Self::AwaitingInput | Self::Cancelling | Self::Finalizing
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsyncJobEvent {
    ProviderAccepted,
    SubmitFailed,
    PollRunning,
    /// The provider reports the job stopped for input only the client can give.
    InputRequired,
    /// The client gave the input and the job goes on.
    InputProvided,
    /// `provider_terminal`: the provider already reports a terminal status, so
    /// there is nothing to cancel and the job goes straight to finalizing.
    CancelRequested {
        provider_terminal: bool,
    },
    PollTerminal,
    FinalizeOk,
    FinalizeFailed,
    DeadlinePassed,
    PollNotFound,
    EvidenceSubmitted,
}

impl AsyncJobEvent {
    pub fn name(&self) -> &'static str {
        match self {
            Self::ProviderAccepted => "provider_accepted",
            Self::SubmitFailed => "submit_failed",
            Self::PollRunning => "poll_running",
            Self::InputRequired => "input_required",
            Self::InputProvided => "input_provided",
            Self::CancelRequested { .. } => "cancel_requested",
            Self::PollTerminal => "poll_terminal",
            Self::FinalizeOk => "finalize_ok",
            Self::FinalizeFailed => "finalize_failed",
            Self::DeadlinePassed => "deadline_passed",
            Self::PollNotFound => "poll_not_found",
            Self::EvidenceSubmitted => "evidence_submitted",
        }
    }
}

pub fn transition(
    from: AsyncJobState,
    event: AsyncJobEvent,
) -> Result<AsyncJobState, InvalidTransition> {
    use AsyncJobEvent as E;
    use AsyncJobState as S;
    match (from, event) {
        (S::Submitting, E::ProviderAccepted) => Ok(S::Running),
        (S::Submitting, E::SubmitFailed) => Ok(S::FailedToSubmit),
        (S::Running, E::PollRunning) => Ok(S::Running),
        (S::Running, E::InputRequired) => Ok(S::AwaitingInput),
        (S::AwaitingInput, E::InputProvided) => Ok(S::Running),
        (
            S::AwaitingInput,
            E::CancelRequested {
                provider_terminal: false,
            },
        ) => Ok(S::Cancelling),
        (
            S::AwaitingInput,
            E::CancelRequested {
                provider_terminal: true,
            },
        ) => Ok(S::Finalizing),
        (S::AwaitingInput, E::PollTerminal) => Ok(S::Finalizing),
        (S::AwaitingInput, E::DeadlinePassed) => Ok(S::TimedOut),
        (
            S::Running,
            E::CancelRequested {
                provider_terminal: false,
            },
        ) => Ok(S::Cancelling),
        (
            S::Running,
            E::CancelRequested {
                provider_terminal: true,
            },
        ) => Ok(S::Finalizing),
        (S::Cancelling, E::PollRunning | E::CancelRequested { .. }) => Ok(S::Cancelling),
        (S::Running | S::Cancelling, E::PollTerminal) => Ok(S::Finalizing),
        (S::Finalizing, E::FinalizeOk) => Ok(S::Finished),
        (S::Finalizing, E::FinalizeFailed) => Ok(S::Finalizing),
        (S::Running | S::Cancelling | S::Finalizing, E::DeadlinePassed) => Ok(S::TimedOut),
        (S::Running | S::Cancelling, E::PollNotFound) => Ok(S::Lost),
        (S::TimedOut | S::Lost, E::EvidenceSubmitted) => Ok(S::Finished),
        _ => Err(InvalidTransition {
            from: from.name(),
            event: event.name(),
        }),
    }
}
