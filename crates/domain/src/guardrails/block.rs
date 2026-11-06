//! The error a blocking guardrail raises (§8.20.6) and what a client may be told about it.

use super::Mode;
use super::verdict::{BlockPresentation, Blocked, Detection, DetectionLabel};
use crate::ids::GuardrailId;
use crate::state::request::RequestEvent;

const MAX_PUBLIC_REASON_CHARS: usize = 512;
const FALLBACK_REASON: &str = "the request was blocked by a guardrail";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardrailRef {
    pub id: GuardrailId,
    pub name: String,
    pub mode: Mode,
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("blocked by guardrail {}", guardrail.name)]
pub struct GuardrailBlocked {
    pub guardrail: GuardrailRef,
    pub reason: String,
    pub categories: Vec<DetectionLabel>,
    pub detection: Option<Detection>,
    pub presentation: BlockPresentation,
}

impl GuardrailBlocked {
    pub fn new(guardrail: GuardrailRef, blocked: Blocked) -> GuardrailBlocked {
        GuardrailBlocked {
            guardrail,
            reason: blocked.reason,
            categories: blocked.categories,
            detection: blocked.detection,
            presentation: blocked.presentation,
        }
    }

    /// The reason without control characters, cut to a bounded length; a blank reason becomes a
    /// fixed sentence.
    pub fn public_reason(&self) -> String {
        let reason: String = self
            .reason
            .chars()
            .filter(|c| !c.is_control())
            .take(MAX_PUBLIC_REASON_CHARS)
            .collect();
        if reason.trim().is_empty() {
            FALLBACK_REASON.to_owned()
        } else {
            reason
        }
    }

    /// Before dispatch the request is blocked by the guardrail; once the call has been
    /// dispatched the stop is a plugin abort (§8.20.6).
    pub fn request_event(&self) -> RequestEvent {
        match self.guardrail.mode {
            Mode::PreCall | Mode::PreMcpCall | Mode::RealtimeInputTranscription => {
                RequestEvent::GuardrailBlock
            }
            Mode::PostCall
            | Mode::DuringCall
            | Mode::LoggingOnly
            | Mode::DuringMcpCall
            | Mode::PostMcpCall => RequestEvent::PluginAbort,
        }
    }
}
