//! `enforce_model_rate_limits`: an attempt on a deployment past its declared `tpm`, `rpm`, `tpd`,
//! `rpd`, `itpm` or `otpm` is refused, on the counters in the router's cache. `io_token_limits`
//! holds the `itpm`/`otpm` half.

use std::{
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use jiff::civil::Time;
use litellm_router_types::Spelled;
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::{
    cache::{LimitCounter, LimitKind, RouterCache},
    config::Op,
    error::{AttemptError, Error, FailureKind, RaisedBy, Refused},
    health::current_minute,
    registry::Deployment,
};

use super::{Admission, FilterFacts, Settled};

mod io_token_limits;

pub use io_token_limits::{IoReservation, Taken};

use litellm_core_utils::first_seen::FirstSeen;

#[derive(Debug, Default)]
pub(super) struct EnforceModelRateLimits {
    warned_both_limits: FirstSeen<String>,
}

impl EnforceModelRateLimits {
    fn warns_both_limits(&self, deployment: &Deployment) -> bool {
        limits_tokens_both_ways(deployment) && self.warned_both_limits.is_first(&deployment.id)
    }
    /// Whether this endpoint reserves from `deployment`'s `itpm`/`otpm` windows.
    pub(super) fn reserves_io_tokens(&self, op: &Op, deployment: &Deployment) -> bool {
        !matches!(op.as_str(), "amoderation" | "arerank") && deployment.has_io_token_limits()
    }

    /// The `filter` stage: a new Responses websocket goes to a deployment with room in its input
    /// window for its first turn, `turn_tokens` each, and to every candidate when none has room.
    pub(super) async fn filter(
        &self,
        cache: &impl RouterCache,
        candidates: Vec<Arc<Deployment>>,
        facts: &FilterFacts,
        now: SystemTime,
    ) -> Vec<Arc<Deployment>> {
        let Some(turn_tokens) = &facts.turn_tokens else {
            return candidates;
        };
        let mut kept = Vec::with_capacity(candidates.len());
        for (deployment, tokens) in candidates.iter().zip(turn_tokens) {
            if !io_token_limits::misses_turn_room(cache, deployment, *tokens, now).await {
                kept.push(deployment.clone());
            }
        }
        if kept.is_empty() { candidates } else { kept }
    }

    /// The `admit` stage. An attempt reserves its io tokens, a new Responses websocket's first turn
    /// passes its input window instead, then the attempt passes the deployment's
    /// `tpm`/`rpm`/`tpd`/`rpd` windows. A refusal hands back what the attempt reserved. A later turn on
    /// an open websocket passes its input window, then the same windows.
    pub(super) async fn admit(
        &self,
        cache: &impl RouterCache,
        deployment: &Deployment,
        admission: &Admission<'_>,
        now: SystemTime,
    ) -> Result<Admitted, Error> {
        if self.warns_both_limits(deployment) {
            tracing::warn!(
                "Deployment '{}' configures itpm/otpm alongside tpm/rpm; both limit types are enforced on this deployment",
                deployment.id
            );
        }
        let io = match admission {
            Admission::Turn { input_tokens } => {
                io_token_limits::admit_turn(cache, deployment, *input_tokens, now).await?
            }
            Admission::Attempt(Some(facts)) if facts.opens_socket => {
                io_token_limits::admit_turn(cache, deployment, facts.input_tokens, now).await?
            }
            Admission::Attempt(Some(facts)) => {
                io_token_limits::reserve(cache, deployment, facts, now).await?
            }
            Admission::Attempt(None) => None,
        };
        match admit_windows(cache, deployment, now).await {
            Ok(charged) => Ok(Admitted { charged, io }),
            Err(refusal) => {
                if let Some(reservation) = &io {
                    io_token_limits::hand_back(cache, reservation).await;
                }
                Err(refusal)
            }
        }
    }

    /// The `settle` stage: logged tokens count against the deployment's token windows and settle
    /// the io token reservation of the attempt that used them, an attempt billed for nothing hands
    /// its reservation back, and one that never reached the provider hands back everything it took.
    pub(super) async fn settle(
        &self,
        cache: &impl RouterCache,
        settled: &Settled<'_>,
        now: SystemTime,
    ) {
        match settled {
            Settled::LoggedUsage {
                deployment,
                admitted,
                used,
            } => {
                count_tokens(cache, deployment, used.total, now).await;
                if let Some(reservation) = admitted.and_then(|admitted| admitted.io_reservation()) {
                    io_token_limits::settle(cache, reservation, used.split.as_ref(), now).await;
                }
            }
            Settled::Unsent(admitted) => {
                refund(cache, &admitted.rate_limited.charged).await;
                if let Some(reservation) = admitted.io_reservation() {
                    io_token_limits::hand_back(cache, reservation).await;
                }
            }
            Settled::Unbilled(admitted) => {
                if let Some(reservation) = admitted.io_reservation() {
                    io_token_limits::hand_back(cache, reservation).await;
                }
            }
            Settled::StreamEnded { admitted, used } => {
                if let Some(reservation) = admitted.io_reservation() {
                    io_token_limits::settle(cache, reservation, used.split.as_ref(), now).await;
                }
            }
        }
    }
}

/// `RoutingArgs.ttl` and `RoutingArgs.daily_ttl`.
const MINUTE: Duration = Duration::from_secs(60);
const DAY: Duration = Duration::from_secs(86_400);

/// A deployment's declared limits (`_get_deployment_limits`, `_DailyLimitDeployment`).
struct Limits {
    tpm: Option<f64>,
    rpm: Option<f64>,
    tpd: Option<f64>,
    rpd: Option<f64>,
    /// `daily_reset_time`: how far past midnight UTC the daily window starts over.
    reset: Duration,
}

/// One window a deployment's usage is counted in, with the limit the deployment declares on it.
struct Window {
    kind: LimitKind,
    limit: Option<f64>,
    /// The window as its counter names it: the minute, or the day.
    name: String,
    ttl: Duration,
    /// How long until the window starts over.
    resets_in: Duration,
}

/// A deployment's four windows at one moment, each pair per-minute then per-day.
struct Windows {
    tokens: [Window; 2],
    requests: [Window; 2],
}

/// How far past midnight UTC `reset` is, and no way past it when a deployment names no time.
fn past_midnight(reset: Option<Time>) -> Duration {
    reset.map_or(Duration::ZERO, |reset| {
        reset.duration_since(Time::midnight()).unsigned_abs()
    })
}

/// A limit the deployment's own entry or its `model_info` declares under `key`.
fn declared_limit(section: &Map<String, Value>, key: &str) -> Option<Spelled<f64>> {
    section
        .get(key)
        .filter(|value| !value.is_null())
        .and_then(|value| Spelled::deserialize(value).ok())
}

impl Limits {
    fn of(deployment: &Deployment) -> Self {
        let params = &deployment.params;
        let declared = |key: &str, param: &Option<Spelled<f64>>| {
            declared_limit(&deployment.extra, key)
                .or_else(|| param.clone())
                .or_else(|| declared_limit(&deployment.model_info.raw, key))
                .as_ref()
                .and_then(Spelled::lax)
        };
        Self {
            tpm: declared("tpm", &params.tpm),
            rpm: declared("rpm", &params.rpm),
            tpd: params.tpd.as_ref().and_then(Spelled::lax),
            rpd: params.rpd.as_ref().and_then(Spelled::lax),
            reset: past_midnight(params.daily_reset_time),
        }
    }

    fn windows(&self, now: SystemTime) -> Windows {
        let minute = |kind, limit| Window {
            kind,
            limit,
            name: current_minute(now),
            ttl: MINUTE,
            resets_in: MINUTE,
        };
        let day = |kind, limit| Window {
            kind,
            limit,
            name: self.day(now),
            ttl: DAY,
            resets_in: self.until_reset(now),
        };
        Windows {
            tokens: [
                minute(LimitKind::Tpm, self.tpm),
                day(LimitKind::Tpd, self.tpd),
            ],
            requests: [
                minute(LimitKind::Rpm, self.rpm),
                day(LimitKind::Rpd, self.rpd),
            ],
        }
    }

    /// The seconds since the epoch the daily window is measured from.
    fn seconds_since_shifted_epoch(&self, now: SystemTime) -> f64 {
        now.duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64()
            - self.reset.as_secs_f64()
    }

    /// `daily_window_day`: the UTC day the window started on.
    fn day(&self, now: SystemTime) -> String {
        let days = (self.seconds_since_shifted_epoch(now) / 86_400.0).floor() as i64;
        jiff::civil::date(1970, 1, 1)
            .checked_add(jiff::Span::new().days(days))
            .map_or_else(
                |_| String::new(),
                |date| date.strftime("%Y-%m-%d").to_string(),
            )
    }

    /// `seconds_until_daily_reset`.
    fn until_reset(&self, now: SystemTime) -> Duration {
        let into_day = self.seconds_since_shifted_epoch(now).rem_euclid(86_400.0);
        Duration::from_secs(((86_400.0 - into_day) as u64).max(1))
    }
}

/// A count as Python prints the `int` it is.
pub(crate) fn whole(value: f64) -> String {
    match value.fract() == 0.0 && value.abs() < 1e15 {
        true => format!("{}", value as i64),
        false => value.to_string(),
    }
}

impl Window {
    fn counter(&self, deployment: &Deployment) -> LimitCounter {
        LimitCounter {
            deployment_id: deployment.id.clone(),
            model: deployment.params.model.clone(),
            kind: self.kind,
            window: self.name.clone(),
        }
    }

    /// The `RateLimitError` the check raises for `deployment`, with its message, tried again once
    /// the window starts over. It carries the deployment's own `num_retries`, as
    /// `_set_deployment_num_retries_on_exception` stamps it; the call loop decides whether it is
    /// retried.
    fn rate_limit_error(&self, deployment: &Deployment, limit: f64, usage: f64) -> Error {
        let name: &'static str = self.kind.into();
        Error::Attempt {
            failure: AttemptError {
                num_retries: deployment.num_retries(),
                detail: Some(
                    format!(
                        "Model rate limit exceeded. {} limit={}, current usage={}",
                        name.to_uppercase(),
                        whole(limit),
                        whole(usage),
                    )
                    .into(),
                ),
                ..AttemptError::new(FailureKind::RateLimit, Some(429))
            },
            raised_by: RaisedBy::PreCallCheck(Box::new(Refused {
                deployment_id: deployment.id.clone(),
                resets_in: self.resets_in,
                has_room: false,
            })),
        }
    }
}

/// Whether `deployment` limits its tokens both as `itpm`/`otpm` and as `tpm`/`rpm`, each of which is
/// enforced (`_warn_io_token_and_tpm_rpm_coexist_once`).
fn limits_tokens_both_ways(deployment: &Deployment) -> bool {
    let limits = Limits::of(deployment);
    deployment.has_io_token_limits() && (limits.tpm.is_some() || limits.rpm.is_some())
}

/// The request windows an admitted attempt was counted in.
type Charged = Vec<(LimitCounter, Duration)>;

/// What admitting an attempt took from the deployment's windows.
#[derive(Debug, Default)]
pub(crate) struct Admitted {
    charged: Charged,
    pub(crate) io: Option<IoReservation>,
}

impl Admitted {
    pub(crate) fn reserved(reservation: IoReservation) -> Self {
        Self {
            charged: Charged::new(),
            io: Some(reservation),
        }
    }
}

/// The deployment's token windows must have room, then its request windows count this request in
/// one round trip, refunded when that goes past a limit. A cache that fails lets the request
/// through.
async fn admit_windows(
    cache: &impl RouterCache,
    deployment: &Deployment,
    now: SystemTime,
) -> Result<Charged, Error> {
    let Windows { tokens, requests } = Limits::of(deployment).windows(now);
    for window in &tokens {
        let Some(limit) = window.limit else {
            continue;
        };
        let used = cache.limit_usage(&window.counter(deployment), limit).await;
        if let Ok(Some(usage)) = used
            && usage >= limit
        {
            return Err(window.rate_limit_error(deployment, limit, usage));
        }
    }
    let limited: Vec<(&Window, f64)> = requests
        .iter()
        .filter_map(|window| Some((window, window.limit?)))
        .collect();
    if limited.is_empty() {
        return Ok(Charged::new());
    }
    let charged: Charged = limited
        .iter()
        .map(|(window, _)| (window.counter(deployment), window.ttl))
        .collect();
    let Some(counts) = cache
        .add_limit_usages(&by(&charged, 1))
        .await
        .ok()
        .flatten()
        .filter(|counts| counts.len() == limited.len())
    else {
        return Ok(charged);
    };
    let Some(over) = limited
        .iter()
        .zip(&counts)
        .find_map(|((window, limit), count)| {
            let usage = count.trunc();
            (usage > *limit).then(|| window.rate_limit_error(deployment, *limit, usage))
        })
    else {
        return Ok(charged);
    };
    refund(cache, &charged).await;
    Err(over)
}

fn by(charged: &Charged, amount: i64) -> Vec<(LimitCounter, i64, Duration)> {
    charged
        .iter()
        .map(|(counter, ttl)| (counter.clone(), amount, *ttl))
        .collect()
}

/// Hands back the request an attempt was counted in, when it never reached the provider.
async fn refund(cache: &impl RouterCache, charged: &Charged) {
    if charged.is_empty() {
        return;
    }
    if let Err(error) = cache.add_limit_usages(&by(charged, -1)).await {
        tracing::debug!(%error, "the model rate limit refund was not recorded");
    }
}

/// Logged tokens count against the deployment's minute and day, whether or not it declares a limit.
async fn count_tokens(
    cache: &impl RouterCache,
    deployment: &Deployment,
    total_tokens: u64,
    now: SystemTime,
) {
    if total_tokens == 0 || deployment.params.model.is_empty() {
        return;
    }
    let tokens = i64::try_from(total_tokens).unwrap_or(i64::MAX);
    for window in &Limits::of(deployment).windows(now).tokens {
        if let Err(error) = cache
            .add_limit_usage(&window.counter(deployment), tokens, window.ttl)
            .await
        {
            tracing::debug!(%error, "the model rate limit tokens were not counted");
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    fn limits(entry: serde_json::Value) -> (Option<f64>, Option<f64>, Option<f64>, Option<f64>) {
        let spec = serde_json::from_value(entry).unwrap();
        let limits = Limits::of(&Deployment::from_spec(spec).unwrap());
        (limits.tpm, limits.rpm, limits.tpd, limits.rpd)
    }

    #[rstest]
    #[case::the_entrys_own_key_wins(
        serde_json::json!({"model_name": "m", "tpm": 1, "litellm_params": {"model": "a/b", "tpm": 2}, "model_info": {"tpm": 3}}),
        (Some(1.0), None, None, None)
    )]
    #[case::litellm_params_win_over_model_info(
        serde_json::json!({"model_name": "m", "litellm_params": {"model": "a/b", "rpm": 2}, "model_info": {"rpm": 3}}),
        (None, Some(2.0), None, None)
    )]
    #[case::model_info_when_nothing_else_is_set(
        serde_json::json!({"model_name": "m", "tpm": null, "litellm_params": {"model": "a/b"}, "model_info": {"tpm": 3}}),
        (Some(3.0), None, None, None)
    )]
    #[case::text_that_spells_a_number(
        serde_json::json!({"model_name": "m", "litellm_params": {"model": "a/b", "tpm": "10", "tpd": "100", "rpd": 5}}),
        (Some(10.0), None, Some(100.0), Some(5.0))
    )]
    #[case::daily_limits_are_read_from_litellm_params_alone(
        serde_json::json!({"model_name": "m", "tpd": 1, "litellm_params": {"model": "a/b"}, "model_info": {"rpd": 2}}),
        (None, None, None, None)
    )]
    fn a_deployment_declares_its_limits_where_python_looks(
        #[case] entry: serde_json::Value,
        #[case] expected: (Option<f64>, Option<f64>, Option<f64>, Option<f64>),
    ) {
        assert_eq!(limits(entry), expected);
    }

    #[rstest]
    #[case::itpm_beside_tpm(serde_json::json!({"model_name": "m", "litellm_params": {"model": "a/b", "itpm": 1, "tpm": 2}}), true)]
    #[case::otpm_in_model_info_beside_rpm_on_the_entry(serde_json::json!({"model_name": "m", "rpm": 2, "litellm_params": {"model": "a/b"}, "model_info": {"otpm": 1}}), true)]
    #[case::itpm_alone(serde_json::json!({"model_name": "m", "litellm_params": {"model": "a/b", "itpm": 1}}), false)]
    #[case::tpm_alone(serde_json::json!({"model_name": "m", "litellm_params": {"model": "a/b", "tpm": 2}}), false)]
    #[case::itpm_beside_daily_limits(serde_json::json!({"model_name": "m", "litellm_params": {"model": "a/b", "itpm": 1, "tpd": 2, "rpd": 3}}), false)]
    fn a_deployment_limits_tokens_both_ways_when_it_sets_io_and_minute_limits(
        #[case] entry: serde_json::Value,
        #[case] expected: bool,
    ) {
        let spec = serde_json::from_value(entry).unwrap();
        assert_eq!(
            limits_tokens_both_ways(&Deployment::from_spec(spec).unwrap()),
            expected
        );
    }

    /// 2024-03-01 00:30:00 UTC.
    fn half_past_midnight() -> SystemTime {
        UNIX_EPOCH + Duration::from_secs(1_709_253_000)
    }

    #[rstest]
    #[case::midnight(None, "2024-03-01", 86_400 - 1800)]
    #[case::before_the_reset(Some(jiff::civil::time(1, 0, 0, 0)), "2024-02-29", 1800)]
    #[case::after_the_reset(Some(jiff::civil::time(0, 15, 0, 0)), "2024-03-01", 86_400 - 900)]
    fn the_daily_window_starts_over_at_the_reset_time(
        #[case] reset: Option<Time>,
        #[case] day: &str,
        #[case] until_reset: u64,
    ) {
        let limits = Limits {
            tpm: None,
            rpm: None,
            tpd: None,
            rpd: None,
            reset: past_midnight(reset),
        };
        assert_eq!(
            (
                limits.day(half_past_midnight()),
                limits.until_reset(half_past_midnight())
            ),
            (day.to_owned(), Duration::from_secs(until_reset))
        );
    }

    #[rstest]
    fn each_check_warns_once_per_deployment() {
        let spec = serde_json::from_value(serde_json::json!({
            "model_name": "m", "litellm_params": {"model": "a/b", "itpm": 10, "tpm": 100}
        }))
        .unwrap();
        let deployment = Deployment::from_spec(spec).unwrap();
        let check = EnforceModelRateLimits::default();
        assert!(check.warns_both_limits(&deployment));
        assert!(!check.warns_both_limits(&deployment));
        assert!(EnforceModelRateLimits::default().warns_both_limits(&deployment));
    }
}
