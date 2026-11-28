//! The session limits of an agent call (design §8.23.7, appendix A.3.3.1 D-S1 and D-I1): the
//! session id the request carries and the budget and iteration limits the agent sets for it.

use litellm_domain::money::Money;
use rust_decimal::Decimal;
use serde_json::Value;

use crate::admission::SessionLimits;

pub const SESSION_HEADER: &str = "x-litellm-session-id";
const SESSION_ID_MAX_CHARS: usize = 128;
const BUDGET_KEY: &str = "max_budget_per_session";
const ITERATIONS_KEY: &str = "max_iterations";

/// A session limit the agent configures that is not a non-negative number: the call is refused
/// rather than served without the limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the session limits of the agent are not valid")]
pub struct SessionPolicyInvalid;

fn session_id(headers: &[(String, String)], params: &Value) -> Option<String> {
    let from_header = headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(SESSION_HEADER))
        .map(|(_, value)| value.as_str());
    let from_metadata = params
        .get("metadata")
        .and_then(|metadata| metadata.get("session_id"))
        .and_then(Value::as_str);
    from_header
        .or(from_metadata)
        .map(str::trim)
        .filter(|id| {
            !id.is_empty()
                && id.chars().count() <= SESSION_ID_MAX_CHARS
                && !id.chars().any(char::is_control)
        })
        .map(str::to_owned)
}

fn budget_of(policy: &Value) -> Result<Option<Money>, SessionPolicyInvalid> {
    let Some(value) = policy.get(BUDGET_KEY).filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let amount = match value {
        Value::Number(number) => number.to_string().parse::<Decimal>(),
        Value::String(text) => text.parse::<Decimal>(),
        _ => return Err(SessionPolicyInvalid),
    }
    .map_err(|_| SessionPolicyInvalid)?;
    if amount.is_sign_negative() {
        return Err(SessionPolicyInvalid);
    }
    Ok(Some(Money::new(amount)))
}

fn iterations_of(policy: &Value) -> Result<Option<u64>, SessionPolicyInvalid> {
    match policy.get(ITERATIONS_KEY) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value.as_u64().map(Some).ok_or(SessionPolicyInvalid),
    }
}

/// The limits that apply to a call of an agent with `policy`, `None` when the call names no
/// session or the agent sets no session limit.
pub fn limits(
    policy: Option<&Value>,
    headers: &[(String, String)],
    params: &Value,
) -> Result<Option<SessionLimits>, SessionPolicyInvalid> {
    let Some(policy) = policy else {
        return Ok(None);
    };
    let max_budget = budget_of(policy)?;
    let max_iterations = iterations_of(policy)?;
    if max_budget.is_none() && max_iterations.is_none() {
        return Ok(None);
    }
    Ok(session_id(headers, params).map(|id| SessionLimits {
        id,
        max_budget,
        max_iterations,
    }))
}
