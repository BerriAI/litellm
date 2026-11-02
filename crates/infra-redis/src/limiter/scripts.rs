//! The limiter's Lua scripts and their call protocol: the keys and arguments each script takes
//! and the reply it gives. Every decision a reply carries is re-derived through domain (plan
//! D12): the scripts only package the arithmetic atomically, and `Retry-After` is computed here.

use std::time::Duration;

use jiff::civil::Date;
use jiff::tz::TimeZone;
use litellm_domain::admission::priority::{class_limit, saturation_reached_at};
use litellm_domain::limits::RATE_LIMIT_MAX;
use litellm_domain::ratelimit::{self, LimitCheck, SettleTarget, SlidingCounts, WindowSpec};
use litellm_ports::limits::{
    GrantedClass, LimitKind, LimiterError, PriorityCheck, Rejection, ScopeGrant, ScopeRequest,
    window_usage,
};
use redis::Value;

use crate::limiter::keys::ScopeKeys;
use crate::script::Script;

/// `scope_admit` with its prelude, as sent to Redis.
pub const SCOPE_ADMIT_LUA: &str = concat!(
    include_str!("../lua/window.lua"),
    include_str!("../lua/scope_admit.lua")
);
const SCOPE_COMPENSATE_LUA: &str = concat!(
    include_str!("../lua/window.lua"),
    include_str!("../lua/scope_compensate.lua")
);
const SCOPE_SETTLE_LUA: &str = concat!(
    include_str!("../lua/window.lua"),
    include_str!("../lua/scope_settle.lua")
);
const PERMIT_LUA: &str = concat!(
    include_str!("../lua/window.lua"),
    include_str!("../lua/permit.lua")
);
const ITERATIONS_LUA: &str = concat!(
    include_str!("../lua/window.lua"),
    include_str!("../lua/iterations.lua")
);
/// Redis `TIME` in Unix milliseconds, by the same `now_ms` every other script judges with.
const NOW_LUA: &str = concat!(include_str!("../lua/window.lua"), "return now_ms()\n");

const MINUTE: WindowSpec = WindowSpec::MINUTE;
/// Integers from here on are not all exact Lua doubles.
const LUA_EXACT: u128 = 1 << 53;
/// "No limit" / "never saturated" in script arguments.
const UNSET: &[u8] = b"-1";
/// Upstream failures per minute from which a deployment is under pressure (D39).
const PRESSURE_FAILURES_PER_MINUTE: u128 = 1;

pub(crate) struct Scripts {
    pub(crate) admit: Script,
    pub(crate) compensate: Script,
    pub(crate) settle: Script,
    pub(crate) permit: Script,
    pub(crate) iterations: Script,
    pub(crate) now: Script,
}

impl Scripts {
    pub(crate) fn new() -> Scripts {
        Scripts {
            admit: Script::new(SCOPE_ADMIT_LUA),
            compensate: Script::new(SCOPE_COMPENSATE_LUA),
            settle: Script::new(SCOPE_SETTLE_LUA),
            permit: Script::new(PERMIT_LUA),
            iterations: Script::new(ITERATIONS_LUA),
            now: Script::new(NOW_LUA),
        }
    }
}

/// Keys and arguments of one script call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptCall {
    pub keys: Vec<String>,
    pub args: Vec<Vec<u8>>,
}

/// How `scope_admit` runs for one request.
#[derive(Debug, Clone, Copy)]
pub struct AdmitMode<'a> {
    pub token: &'a str,
    pub precheck: bool,
    pub upstream_pressure: bool,
    pub permit_ttl: Duration,
    /// The caller's clock. It only picks the three candidate `tpd` day keys around it; the script
    /// takes its time from Redis `TIME`.
    pub local_now_ms: u64,
}

/// The outcome of one scope's `scope_admit` call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScopeOutcome {
    Admitted(Box<ScopeGrant>),
    Rejected(Rejection),
}

fn arg(value: impl ToString) -> Vec<u8> {
    value.to_string().into_bytes()
}

fn limit_arg(limit: Option<u64>) -> Vec<u8> {
    limit.map_or_else(|| UNSET.to_vec(), arg)
}

fn flag(on: bool) -> Vec<u8> {
    arg(u8::from(on))
}

fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn reply_error(what: &str) -> LimiterError {
    LimiterError::Command(format!("unexpected limiter reply: {what}"))
}

/// The UTC date of day `index` since the Unix epoch.
pub(crate) fn day_of(index: u64) -> Result<Date, LimiterError> {
    let out_of_range = || LimiterError::Command(format!("day {index} is out of range"));
    let ms = index
        .checked_mul(WindowSpec::DAY.length_ms)
        .and_then(|ms| i64::try_from(ms).ok())
        .ok_or_else(out_of_range)?;
    jiff::Timestamp::from_millisecond(ms)
        .map(|at| at.to_zoned(TimeZone::UTC).date())
        .map_err(|_| out_of_range())
}

/// The saturation bound and class limit of one dimension, or "never" when it is unchecked.
fn priority_args(
    priority: Option<&PriorityCheck>,
    capacity: fn(&PriorityCheck) -> Option<u64>,
) -> (Vec<u8>, Vec<u8>) {
    let Some((check, capacity)) = priority.and_then(|p| capacity(p).map(|c| (p, c))) else {
        return (UNSET.to_vec(), arg(0));
    };
    let bound = saturation_reached_at(capacity, check.saturation_threshold, MINUTE)
        .filter(|bound| *bound < LUA_EXACT);
    (
        bound.map_or_else(|| UNSET.to_vec(), arg),
        arg(class_limit(capacity, check.share)),
    )
}

/// Refuses costs the scripts cannot count as intended: a request counts 0 or 1 in rpm, and a
/// token cost above `RATE_LIMIT_MAX` could leave the exact range of Lua doubles (D12).
fn validate(req: &ScopeRequest) -> Result<(), LimiterError> {
    if req.rpm_cost > 1 {
        return Err(LimiterError::InvalidRequest(format!(
            "rpm cost {} is not 0 or 1",
            req.rpm_cost
        )));
    }
    if req.tpm_cost > RATE_LIMIT_MAX {
        return Err(LimiterError::InvalidRequest(format!(
            "token cost {} exceeds {RATE_LIMIT_MAX}",
            req.tpm_cost
        )));
    }
    Ok(())
}

/// The `scope_admit` call of one scope; an out-of-range cost is refused before anything is sent.
pub fn admit_call(
    keys: &ScopeKeys,
    req: &ScopeRequest,
    mode: &AdmitMode<'_>,
) -> Result<ScriptCall, LimiterError> {
    validate(req)?;
    let day0 = (mode.local_now_ms / WindowSpec::DAY.length_ms).saturating_sub(1);
    let mut names = vec![keys.rpm.clone(), keys.tpm.clone()];
    for offset in 0..3 {
        names.push(keys.tpd(day_of(day0 + offset)?));
    }
    names.push(keys.conc.clone());
    if let Some(priority) = &req.priority {
        names.push(keys.class_rpm(&priority.class));
        names.push(keys.class_tpm(&priority.class));
    }
    let limits = &req.limits;
    let (rpm_bound, class_rpm) = priority_args(req.priority.as_ref(), |p| p.capacity_rpm);
    let (tpm_bound, class_tpm) = priority_args(req.priority.as_ref(), |p| p.capacity_tpm);
    let args = vec![
        flag(mode.precheck),
        flag(limits.enforce.applies(mode.upstream_pressure)),
        limit_arg(limits.rpm),
        arg(req.rpm_cost),
        limit_arg(limits.tpm),
        arg(req.tpm_cost),
        limit_arg(limits.tpd),
        arg(day0),
        limit_arg(limits.max_concurrency.map(u64::from)),
        flag(req.take_permit),
        mode.token.as_bytes().to_vec(),
        arg(millis(mode.permit_ttl)),
        rpm_bound,
        class_rpm,
        tpm_bound,
        class_tpm,
    ];
    Ok(ScriptCall { keys: names, args })
}

/// A `scope_admit` call on one bare windowed counter (no tokens, day, permits or classes).
pub(crate) fn counter_call(
    key: String,
    limit: Option<u64>,
    cost: u64,
    precheck: bool,
) -> ScriptCall {
    let unset = || UNSET.to_vec();
    let args = vec![
        flag(precheck),
        flag(true),
        limit_arg(limit),
        arg(cost),
        unset(),
        arg(0),
        unset(),
        arg(0),
        unset(),
        flag(false),
        Vec::new(),
        arg(0),
        unset(),
        arg(0),
        unset(),
        arg(0),
    ];
    ScriptCall {
        keys: vec![key],
        args,
    }
}

/// The `scope_compensate` call that rolls back one admitted scope.
pub(crate) fn compensate_call(keys: &ScopeKeys, grant: &ScopeGrant, token: &str) -> ScriptCall {
    let mut names = vec![
        keys.rpm.clone(),
        keys.tpm.clone(),
        keys.tpd(grant.day),
        keys.conc.clone(),
    ];
    let permit = if grant.permit {
        token.as_bytes().to_vec()
    } else {
        Vec::new()
    };
    let mut args = vec![
        arg(grant.rpm_window),
        arg(grant.rpm_cost),
        arg(grant.window_index),
        arg(grant.reserved_tokens),
        permit,
    ];
    if let Some(class) = &grant.priority {
        names.push(keys.class_rpm(&class.class));
        names.push(keys.class_tpm(&class.class));
        args.push(arg(class.rpm_window));
        args.push(arg(class.tpm_window));
    }
    ScriptCall { keys: names, args }
}

fn target_args(target: SettleTarget) -> (Vec<u8>, Vec<u8>) {
    match target {
        SettleTarget::ReservationWindow { delta } => (arg(1), arg(delta)),
        SettleTarget::CurrentWindow { add } => (arg(2), arg(add)),
        SettleTarget::Dropped => (arg(0), arg(0)),
    }
}

fn changes_nothing(target: SettleTarget) -> bool {
    matches!(
        target,
        SettleTarget::Dropped
            | SettleTarget::ReservationWindow { delta: 0 }
            | SettleTarget::CurrentWindow { add: 0 }
    )
}

/// The `scope_settle` call of one grant (domain `settle_delta` / `settle_daily` decide the
/// targets); `None` when the settlement changes nothing.
pub(crate) fn settle_call(
    keys: &ScopeKeys,
    grant: &ScopeGrant,
    actual_tokens: u64,
    now_window: u64,
    today: Date,
) -> Result<Option<ScriptCall>, LimiterError> {
    let overflow = |error: ratelimit::RateLimitError| LimiterError::Command(error.to_string());
    let window = ratelimit::settle_delta(
        grant.window_index,
        now_window,
        grant.reserved_tokens,
        actual_tokens,
    )
    .map_err(overflow)?;
    let day = ratelimit::settle_daily(grant.day, today, grant.reserved_tokens, actual_tokens)
        .map_err(overflow)?;
    if changes_nothing(window) && changes_nothing(day) {
        return Ok(None);
    }
    let mut names = vec![keys.tpm.clone(), keys.tpd(grant.day), keys.tpd(today)];
    if let Some(class) = &grant.priority {
        names.push(keys.class_tpm(&class.class));
    }
    let (window_op, window_amount) = target_args(window);
    let (day_op, day_amount) = target_args(day);
    let args = vec![
        window_op,
        arg(grant.window_index),
        window_amount,
        day_op,
        day_amount,
    ];
    Ok(Some(ScriptCall { keys: names, args }))
}

/// What the `permit` script does with a token's permit.
#[derive(Debug, Clone, Copy)]
pub(crate) enum PermitOp {
    Renew(Duration),
    Release,
}

pub(crate) fn permit_call(keys: &ScopeKeys, token: &str, op: PermitOp) -> ScriptCall {
    let (name, ttl) = match op {
        PermitOp::Renew(ttl) => ("renew", millis(ttl)),
        PermitOp::Release => ("release", 0),
    };
    ScriptCall {
        keys: vec![keys.conc.clone()],
        args: vec![arg(name), token.as_bytes().to_vec(), arg(ttl)],
    }
}

pub(crate) fn iterations_call(key: String, max: u64, ttl: Duration) -> ScriptCall {
    ScriptCall {
        keys: vec![key],
        args: vec![arg(max), arg(millis(ttl))],
    }
}

fn ints(value: &Value) -> Result<Vec<u64>, LimiterError> {
    let Value::Array(items) = value else {
        return Err(reply_error("not an array"));
    };
    items.iter().map(int).collect()
}

/// A non-negative integer reply.
pub(crate) fn int(value: &Value) -> Result<u64, LimiterError> {
    match value {
        Value::Int(n) => u64::try_from(*n).map_err(|_| reply_error("negative integer")),
        _ => Err(reply_error("not an integer")),
    }
}

fn counts(previous: u64, current: u64, elapsed_in_current_ms: u64) -> SlidingCounts {
    SlidingCounts {
        previous,
        current,
        elapsed_in_current_ms,
    }
}

/// A decoded `scope_admit` reply.
enum Reply {
    Admitted {
        rpm: (u64, SlidingCounts),
        tpm: (u64, SlidingCounts),
        day: u64,
        permit: bool,
        class_windows: (u64, u64),
    },
    Rejected {
        check: u64,
        counts: SlidingCounts,
    },
}

fn decode(value: &Value) -> Result<Reply, LimiterError> {
    match ints(value)?.as_slice() {
        [
            1,
            rpm_w,
            rpm_prev,
            rpm_cur,
            rpm_el,
            tpm_w,
            tpm_prev,
            tpm_cur,
            tpm_el,
            day,
            permit,
            class_rpm_w,
            class_tpm_w,
        ] => Ok(Reply::Admitted {
            rpm: (*rpm_w, counts(*rpm_prev, *rpm_cur, *rpm_el)),
            tpm: (*tpm_w, counts(*tpm_prev, *tpm_cur, *tpm_el)),
            day: *day,
            permit: *permit == 1,
            class_windows: (*class_rpm_w, *class_tpm_w),
        }),
        [0, check, prev, cur, elapsed] => Ok(Reply::Rejected {
            check: *check,
            counts: counts(*prev, *cur, *elapsed),
        }),
        _ => Err(reply_error("unknown shape")),
    }
}

/// Re-derives a script rejection through domain; a domain admission there is a disagreement.
fn rejection(req: &ScopeRequest, check: u64, c: SlidingCounts) -> Result<Rejection, LimiterError> {
    let limits = &req.limits;
    let unset = || reply_error("rejected by a limit that is not set");
    let class = |capacity: fn(&PriorityCheck) -> Option<u64>| {
        let priority = req.priority.as_ref().ok_or_else(unset)?;
        let capacity = capacity(priority).ok_or_else(unset)?;
        Ok::<u64, LimiterError>(class_limit(capacity, priority.share))
    };
    let (kind, domain) = match check {
        1 => (
            LimitKind::Requests,
            ratelimit::check(limits.rpm.ok_or_else(unset)?, req.rpm_cost, MINUTE, c),
        ),
        2 => (
            LimitKind::Tokens,
            ratelimit::check(limits.tpm.ok_or_else(unset)?, req.tpm_cost, MINUTE, c),
        ),
        3 => (
            LimitKind::DailyTokens,
            ratelimit::check_daily(
                limits.tpd.ok_or_else(unset)?,
                req.tpm_cost,
                c.current,
                c.elapsed_in_current_ms,
            ),
        ),
        4 => (
            LimitKind::PriorityShare,
            ratelimit::check(class(|p| p.capacity_rpm)?, req.rpm_cost, MINUTE, c),
        ),
        5 => (
            LimitKind::PriorityShare,
            ratelimit::check(class(|p| p.capacity_tpm)?, req.tpm_cost, MINUTE, c),
        ),
        6 => {
            let max = limits.max_concurrency.ok_or_else(unset)?;
            return Ok(Rejection {
                kind: LimitKind::Concurrency,
                retry_after: None,
                limit_is_zero: max == 0,
            });
        }
        _ => return Err(reply_error("unknown check")),
    };
    Rejection::from_check(kind, domain)
        .ok_or_else(|| reply_error("domain admits what the script rejected"))
}

/// The outcome of a `scope_admit` reply for `req`.
pub fn outcome(req: &ScopeRequest, reply: &Value) -> Result<ScopeOutcome, LimiterError> {
    match decode(reply)? {
        Reply::Rejected { check, counts } => {
            rejection(req, check, counts).map(ScopeOutcome::Rejected)
        }
        Reply::Admitted {
            rpm,
            tpm,
            day,
            permit,
            class_windows,
        } => {
            let limits = &req.limits;
            let grant = ScopeGrant {
                scope: req.scope.clone(),
                window_index: tpm.0,
                rpm_window: rpm.0,
                day: day_of(day)?,
                rpm_cost: req.rpm_cost,
                reserved_tokens: req.tpm_cost,
                permit,
                priority: req.priority.as_ref().map(|p| GrantedClass {
                    class: p.class.clone(),
                    rpm_window: class_windows.0,
                    tpm_window: class_windows.1,
                }),
                usage: window_usage(req.scope.clone(), limits.rpm, rpm.1, limits.tpm, tpm.1),
            };
            Ok(ScopeOutcome::Admitted(Box::new(grant)))
        }
    }
}

/// A bare counter's decision (`counter_call` with `limit`, cost 1).
pub(crate) fn counter_check(limit: u64, reply: &Value) -> Result<LimitCheck, LimiterError> {
    match decode(reply)? {
        Reply::Admitted { .. } => Ok(LimitCheck::Admit),
        Reply::Rejected { check: 1, counts } => match ratelimit::check(limit, 1, MINUTE, counts) {
            LimitCheck::Admit => Err(reply_error("domain admits what the script rejected")),
            rejected => Ok(rejected),
        },
        Reply::Rejected { .. } => Err(reply_error("unknown check")),
    }
}

/// Whether a failure counter read by a precheck `counter_call` shows upstream pressure (D39).
pub(crate) fn under_pressure(reply: &Value) -> Result<bool, LimiterError> {
    match decode(reply)? {
        Reply::Admitted { rpm, .. } => Ok(ratelimit::estimate_scaled(MINUTE, rpm.1).is_some_and(
            |scaled| scaled >= PRESSURE_FAILURES_PER_MINUTE * u128::from(MINUTE.length_ms),
        )),
        Reply::Rejected { .. } => Err(reply_error("a read was rejected")),
    }
}

/// The `iterations` decision for `max` (domain `check_fixed`).
pub(crate) fn iterations_check(max: u64, reply: &Value) -> Result<LimitCheck, LimiterError> {
    match ints(reply)?.as_slice() {
        [1, _] => Ok(LimitCheck::Admit),
        [0, used] => match ratelimit::check_fixed(max, 1, *used) {
            LimitCheck::Admit => Err(reply_error("domain admits what the script rejected")),
            rejected => Ok(rejected),
        },
        _ => Err(reply_error("unknown shape")),
    }
}
