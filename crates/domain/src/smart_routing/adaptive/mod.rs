//! The adaptive router (§8.24.4): a bandit per (request type, model) that learns from how the
//! conversation goes. Pure parts only: request types, the Beta posteriors and Thompson sampling,
//! the conversation signals, and how a turn's feedback is attributed to the model that produced
//! the reply it is about.

pub mod bandit;
pub mod request_type;
pub mod signals;
pub mod turn;

use request_type::RequestType;
use serde::{Deserialize, Serialize};
use signals::{Signals, Turn, detect_response_signals, detect_user_feedback};

/// How long what was said last turn is remembered for the next turn's feedback.
pub const FEEDBACK_CONTEXT_TTL_SECONDS: u64 = 24 * 3600;

/// What the previous turn left behind: who answered it and what was said.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeedbackContext {
    pub model: String,
    pub request_type: RequestType,
    pub user_content: Option<String>,
    pub assistant_content: Option<String>,
    pub turn_count: u32,
    pub clean_credit_awarded: bool,
}

/// Signals that teach one posterior cell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CellUpdate {
    pub request_type: RequestType,
    pub model: String,
    pub signals: Signals,
}

/// Counters of one model's part in a session, for the session snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionUpdate {
    pub model: String,
    pub request_type: RequestType,
    pub signals: Signals,
    pub clean_credit_awarded: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attribution {
    pub effective_request_type: RequestType,
    pub cell_updates: Vec<CellUpdate>,
    pub session_updates: Vec<SessionUpdate>,
    pub combined: Signals,
    pub next: FeedbackContext,
}

fn merge_cell(updates: &mut Vec<CellUpdate>, request_type: RequestType, model: &str, add: Signals) {
    match updates
        .iter_mut()
        .find(|u| u.request_type == request_type && u.model == model)
    {
        Some(existing) => existing.signals = existing.signals.merge(&add),
        None => updates.push(CellUpdate {
            request_type,
            model: model.to_owned(),
            signals: add,
        }),
    }
}

/// Attributes one turn. Feedback in the new user message (misalignment, disengagement,
/// satisfaction, a failed tool) belongs to the model that produced the previous reply; what the
/// new reply shows (stagnation, loop, exhaustion) belongs to `current_model`. Without a previous
/// turn on record only a failed tool result is credited, to the current model. A `general`
/// classification of a follow-up inherits the previous turn's type.
pub fn attribute(
    previous: Option<&FeedbackContext>,
    current_model: &str,
    request_type: RequestType,
    turn: &Turn,
    current_tool_history: &[String],
) -> Attribution {
    let effective = match previous {
        Some(context) if request_type == RequestType::General => context.request_type,
        _ => request_type,
    };
    let allow_satisfaction = previous.is_some_and(|context| {
        !context.clean_credit_awarded
            && context.turn_count + 1 >= signals::MIN_TURNS_FOR_CLEAN_CREDIT
    });
    let feedback = detect_user_feedback(
        previous.and_then(|context| context.user_content.as_deref()),
        turn.user_content.as_deref(),
        &turn.tool_results,
        allow_satisfaction,
    );
    let response = detect_response_signals(
        previous.and_then(|context| context.assistant_content.as_deref()),
        turn.assistant_content.as_deref(),
        current_tool_history,
        turn,
    );
    let mut cell_updates = Vec::new();
    let mut session_updates = Vec::new();
    match previous {
        Some(context) => {
            merge_cell(
                &mut cell_updates,
                context.request_type,
                &context.model,
                feedback,
            );
            session_updates.push(SessionUpdate {
                model: context.model.clone(),
                request_type: context.request_type,
                signals: feedback,
                clean_credit_awarded: feedback.satisfaction > 0,
            });
        }
        None => {
            let initial = Signals {
                failure: feedback.failure,
                ..Signals::default()
            };
            merge_cell(&mut cell_updates, effective, current_model, initial);
            session_updates.push(SessionUpdate {
                model: current_model.to_owned(),
                request_type: effective,
                signals: initial,
                clean_credit_awarded: false,
            });
        }
    }
    merge_cell(&mut cell_updates, effective, current_model, response);
    match session_updates
        .iter_mut()
        .find(|update| update.model == current_model)
    {
        Some(update) => update.signals = update.signals.merge(&response),
        None => session_updates.push(SessionUpdate {
            model: current_model.to_owned(),
            request_type: effective,
            signals: response,
            clean_credit_awarded: false,
        }),
    }
    let combined = cell_updates
        .iter()
        .fold(Signals::default(), |all, update| all.merge(&update.signals));
    Attribution {
        effective_request_type: effective,
        cell_updates,
        session_updates,
        combined,
        next: FeedbackContext {
            model: current_model.to_owned(),
            request_type: effective,
            user_content: turn.user_content.clone(),
            assistant_content: turn.assistant_content.clone(),
            turn_count: previous.map_or(0, |context| context.turn_count) + 1,
            clean_credit_awarded: previous.is_some_and(|context| context.clean_credit_awarded)
                || feedback.satisfaction > 0,
        },
    }
}
